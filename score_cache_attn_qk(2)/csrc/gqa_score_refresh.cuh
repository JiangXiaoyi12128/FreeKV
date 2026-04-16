#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include <flashinfer/cp_async.cuh>

namespace score_cache {

__device__ __forceinline__ float warp_sum_score_refresh(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

template <int HEAD_DIM>
struct ScoreRefreshFragTraits {
    static constexpr int kElemsPerLane = HEAD_DIM / 32;
};

template <typename DType, int HEAD_DIM, int BLOCK_T, int STAGES>
__device__ __forceinline__ void LoadKTileAsync(
    DType* __restrict__ sm_k,
    const DType* __restrict__ cache_k,
    int b,
    int kv_h,
    int tile_start,
    int tile_len,
    int stage,
    int64_t cache_batch_stride,
    int64_t cache_seq_stride,
    int64_t cache_kv_stride,
    int linear_tid,
    int num_threads
) {
    constexpr int kTileElems = BLOCK_T * HEAD_DIM;
    constexpr int kVecElems = 16 / sizeof(DType);
    static_assert((kTileElems % kVecElems) == 0, "tile must be divisible by 16 bytes");
    static_assert((HEAD_DIM % kVecElems) == 0, "head_dim must be divisible by 16 bytes");
    constexpr int kTileVecs = kTileElems / kVecElems;

    DType* stage_k = sm_k + stage * kTileElems;

    #pragma unroll 1
    for (int vec_idx = linear_tid; vec_idx < kTileVecs; vec_idx += num_threads) {
        const int elem = vec_idx * kVecElems;
        const int t = elem / HEAD_DIM;
        const int d = elem - t * HEAD_DIM;
        const bool valid = t < tile_len;
        const int safe_t = valid ? t : 0;
        const int64_t global_base = (int64_t)b * cache_batch_stride
                                  + (int64_t)(tile_start + safe_t) * cache_seq_stride
                                  + (int64_t)kv_h * cache_kv_stride
                                  + d;

        flashinfer::cp_async::pred_load<
            128,
            flashinfer::cp_async::PrefetchMode::kPrefetch,
            flashinfer::cp_async::SharedMemFillMode::kNoFill>(
            stage_k + elem,
            cache_k + global_base,
            valid);
    }
}

template <typename DType, int HEAD_DIM, int BLOCK_T>
__global__ void GQAScoreRefreshByGroupKernel(
    const DType* __restrict__ q_cur,
    const DType* __restrict__ cache_k,
    DType* __restrict__ score_out,           // [bsz, n_kv_heads, total_len, n_rep]
    const bool* __restrict__ group_mask,
    int bsz,
    int total_len,
    int n_heads,
    int n_kv_heads,
    int64_t cache_batch_stride,
    int64_t cache_seq_stride,
    int64_t cache_kv_stride,
    int64_t score_batch_stride,
    int64_t score_kv_stride,
    int64_t score_seq_stride,
    float sm_scale
) {
    const int b = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int lane = threadIdx.x;
    const int rep = threadIdx.y;
    const int n_rep = n_heads / n_kv_heads;

    if (b >= bsz || kv_h >= n_kv_heads || rep >= n_rep) return;
    if (group_mask != nullptr && !group_mask[kv_h]) return;

    const int h = kv_h * n_rep + rep;
    const int q_base = (b * n_heads + h) * HEAD_DIM;
    const int64_t score_base = (int64_t)b * score_batch_stride + (int64_t)kv_h * score_kv_stride;
    const int elems_per_lane = ScoreRefreshFragTraits<HEAD_DIM>::kElemsPerLane;
    constexpr int kStages = 2;
    constexpr int kTileElems = BLOCK_T * HEAD_DIM;

    float q_frag[ScoreRefreshFragTraits<HEAD_DIM>::kElemsPerLane];
    #pragma unroll
    for (int i = 0; i < elems_per_lane; ++i) {
        const int d = lane + i * 32;
        q_frag[i] = (float)q_cur[q_base + d];
    }

    extern __shared__ char smem_raw[];
    DType* sm_k = reinterpret_cast<DType*>(smem_raw);

    const int linear_tid = rep * blockDim.x + lane;
    const int num_threads = blockDim.x * blockDim.y;
    const int num_tiles = (total_len + BLOCK_T - 1) / BLOCK_T;
    LoadKTileAsync<DType, HEAD_DIM, BLOCK_T, kStages>(
        sm_k,
        cache_k,
        b,
        kv_h,
        /*tile_start=*/0,
        min(BLOCK_T, total_len),
        /*stage=*/0,
        cache_batch_stride,
        cache_seq_stride,
        cache_kv_stride,
        linear_tid,
        num_threads);
    flashinfer::cp_async::commit_group();

    #pragma unroll 1
    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        flashinfer::cp_async::wait_group<0>();
        __syncthreads();

        const int tile_start = tile_idx * BLOCK_T;
        const int tile_len = min(BLOCK_T, total_len - tile_start);
        const int stage = tile_idx % kStages;

        if (tile_idx + 1 < num_tiles) {
            const int next_tile_start = (tile_idx + 1) * BLOCK_T;
            const int next_tile_len = min(BLOCK_T, total_len - next_tile_start);
            const int next_stage = (tile_idx + 1) % kStages;
            LoadKTileAsync<DType, HEAD_DIM, BLOCK_T, kStages>(
                sm_k,
                cache_k,
                b,
                kv_h,
                next_tile_start,
                next_tile_len,
                next_stage,
                cache_batch_stride,
                cache_seq_stride,
                cache_kv_stride,
                linear_tid,
                num_threads);
            flashinfer::cp_async::commit_group();
        }

        const DType* tile_k = sm_k + stage * kTileElems;

        #pragma unroll 1
        for (int t = 0; t < BLOCK_T; ++t) {
            if (t >= tile_len) break;

            float score = 0.f;
            #pragma unroll
            for (int i = 0; i < elems_per_lane; ++i) {
                const int d = lane + i * 32;
                score += q_frag[i] * (float)tile_k[t * HEAD_DIM + d];
            }
            score = warp_sum_score_refresh(score);
            score = __shfl_sync(0xffffffff, score, 0) * sm_scale;

            if (lane == 0) {
                score_out[score_base + (int64_t)(tile_start + t) * score_seq_stride + rep] = (DType)score;
            }
        }
        __syncthreads();
    }
}

} // namespace score_cache
