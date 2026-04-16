#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <stdint.h>

#include <flashinfer/cp_async.cuh>

namespace score_cache {

__device__ __forceinline__ float warp_sum_reuse(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float warp_max_reuse(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

template <int HEAD_DIM>
struct ReuseFragTraits {
    static constexpr int kElemsPerLane = HEAD_DIM / 32;
};

template <typename DType, int HEAD_DIM, int BLOCK_T, int STAGES>
__device__ __forceinline__ void LoadVTileAsync(
    DType* __restrict__ sm_v,
    const DType* __restrict__ cache_v,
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

    DType* stage_v = sm_v + stage * kTileElems;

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
            stage_v + elem,
            cache_v + global_base,
            valid);
    }
}

template <typename DType, int BLOCK_T, int STAGES>
__device__ __forceinline__ void LoadScoreTileAsync(
    DType* __restrict__ sm_s,
    const DType* __restrict__ score_cache,
    int64_t score_base,
    int64_t score_seq_stride,
    int tile_start,
    int tile_len,
    int stage,
    int n_rep,
    int linear_tid,
    int num_threads
) {
    constexpr int kVecElems = 16 / sizeof(DType);
    DType* stage_s = sm_s + stage * BLOCK_T * n_rep;

    const int valid_elems = tile_len * n_rep;
    const int full_vecs = valid_elems / kVecElems;
    #pragma unroll 1
    for (int vec_idx = linear_tid; vec_idx < full_vecs; vec_idx += num_threads) {
        const int elem = vec_idx * kVecElems;
        flashinfer::cp_async::pred_load<
            128,
            flashinfer::cp_async::PrefetchMode::kPrefetch,
            flashinfer::cp_async::SharedMemFillMode::kNoFill>(
            stage_s + elem,
            score_cache + score_base + (int64_t)tile_start * score_seq_stride + elem,
            /*valid=*/true);
    }

    const int tail_start = full_vecs * kVecElems;
    #pragma unroll 1
    for (int elem = tail_start + linear_tid; elem < valid_elems; elem += num_threads) {
        stage_s[elem] = score_cache[score_base + (int64_t)tile_start * score_seq_stride + elem];
    }
}

// Score-reuse path:
// reuse cached qk/sqrt(d) prefix scores when the query is similar enough,
// then recompute softmax aggregation from score_cache + V_cache and append s_new.
// Both score and value tiles are double-buffered in shared memory.
template <typename DType, int HEAD_DIM, int BLOCK_T>
__global__ void ScoreReuseDecodeByGroupKernel(
    DType* __restrict__ score_cache,     // [bsz, n_kv_heads, max_seq, n_rep], in-place append
    const DType* __restrict__ q_cur,     // [bsz, n_heads, HEAD_DIM]
    const DType* __restrict__ k_new,     // [bsz, n_kv, HEAD_DIM]
    const DType* __restrict__ v_new,     // [bsz, n_kv, HEAD_DIM]
    const DType* __restrict__ cache_v,   // [bsz, prefix_len, n_kv, HEAD_DIM]
    DType* __restrict__ O_out,           // [bsz, n_heads, HEAD_DIM]
    const bool* __restrict__ group_mask, // [n_kv] or nullptr
    int bsz,
    int prefix_len,
    int n_heads,
    int n_kv_heads,
    int64_t score_batch_stride,
    int64_t score_kv_stride,
    int64_t score_seq_stride,
    int64_t cache_batch_stride,
    int64_t cache_seq_stride,
    int64_t cache_kv_stride,
    float sm_scale
) {
    const int b = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int lane = threadIdx.x;
    const int rep = threadIdx.y;
    const int n_rep = n_heads / n_kv_heads;

    if (b >= bsz || kv_h >= n_kv_heads || rep >= n_rep) return;
    if (group_mask != nullptr && !group_mask[kv_h]) return;

    constexpr int kStages = 2;
    constexpr int kTileElems = BLOCK_T * HEAD_DIM;

    extern __shared__ char smem_raw[];
    DType* sm_v = reinterpret_cast<DType*>(smem_raw);
    DType* sm_s = sm_v + kStages * kTileElems;
    DType* sm_k_new = sm_s + kStages * BLOCK_T * n_rep;
    DType* sm_v_new = sm_k_new + HEAD_DIM;
    float* sm_w = reinterpret_cast<float*>(sm_v_new + HEAD_DIM);

    const int kv_base = (b * n_kv_heads + kv_h) * HEAD_DIM;
    const int linear_tid = rep * blockDim.x + lane;
    const int num_threads = blockDim.x * blockDim.y;
    for (int d = linear_tid; d < HEAD_DIM; d += num_threads) {
        sm_k_new[d] = k_new[kv_base + d];
        sm_v_new[d] = v_new[kv_base + d];
    }
    __syncthreads();

    const int h = kv_h * n_rep + rep;
    const int q_base = (b * n_heads + h) * HEAD_DIM;
    const int64_t score_base = (int64_t)b * score_batch_stride + (int64_t)kv_h * score_kv_stride;
    const int elems_per_lane = ReuseFragTraits<HEAD_DIM>::kElemsPerLane;

    float q_frag[ReuseFragTraits<HEAD_DIM>::kElemsPerLane];
    float o_frag[ReuseFragTraits<HEAD_DIM>::kElemsPerLane];

    #pragma unroll
    for (int i = 0; i < elems_per_lane; ++i) {
        const int d = lane + i * 32;
        q_frag[i] = (float)q_cur[q_base + d];
        o_frag[i] = 0.f;
    }

    float dot = 0.f;
    #pragma unroll
    for (int i = 0; i < elems_per_lane; ++i) {
        const int d = lane + i * 32;
        dot += q_frag[i] * (float)sm_k_new[d];
    }
    dot = warp_sum_reuse(dot);
    const float s_new = __shfl_sync(0xffffffff, dot, 0) * sm_scale;

    float m_i = -CUDART_INF_F;
    float l_i = 0.f;

    const int num_tiles = (prefix_len + BLOCK_T - 1) / BLOCK_T;
    if (num_tiles > 0) {
        LoadVTileAsync<DType, HEAD_DIM, BLOCK_T, kStages>(
            sm_v,
            cache_v,
            b,
            kv_h,
            /*tile_start=*/0,
            min(BLOCK_T, prefix_len),
            /*stage=*/0,
            cache_batch_stride,
            cache_seq_stride,
            cache_kv_stride,
            linear_tid,
            num_threads);
        LoadScoreTileAsync<DType, BLOCK_T, kStages>(
            sm_s,
            score_cache,
            score_base,
            score_seq_stride,
            /*tile_start=*/0,
            min(BLOCK_T, prefix_len),
            /*stage=*/0,
            n_rep,
            linear_tid,
            num_threads);
        flashinfer::cp_async::commit_group();
    }

    #pragma unroll 1
    for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
        flashinfer::cp_async::wait_group<0>();
        __syncthreads();

        const int tile_start = tile_idx * BLOCK_T;
        const int tile_len = min(BLOCK_T, prefix_len - tile_start);
        const int stage = tile_idx % kStages;

        if (tile_idx + 1 < num_tiles) {
            const int next_tile_start = (tile_idx + 1) * BLOCK_T;
            const int next_tile_len = min(BLOCK_T, prefix_len - next_tile_start);
            const int next_stage = (tile_idx + 1) % kStages;
            LoadVTileAsync<DType, HEAD_DIM, BLOCK_T, kStages>(
                sm_v,
                cache_v,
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
            LoadScoreTileAsync<DType, BLOCK_T, kStages>(
                sm_s,
                score_cache,
                score_base,
                score_seq_stride,
                next_tile_start,
                next_tile_len,
                next_stage,
                n_rep,
                linear_tid,
                num_threads);
            flashinfer::cp_async::commit_group();
        }

        const DType* tile_v = sm_v + stage * kTileElems;
        const DType* tile_s = sm_s + stage * BLOCK_T * n_rep;
        float* tile_w = sm_w + rep * BLOCK_T;
        const bool full_tile = (tile_len == BLOCK_T);

        // Aggregate softmax per tile, then merge tile summary into the running state.
        const float score_lane = full_tile
            ? (float)tile_s[lane * n_rep + rep]
            : (lane < tile_len ? (float)tile_s[lane * n_rep + rep] : -CUDART_INF_F);
        const float tile_m = warp_max_reuse(score_lane);
        float weight_lane = 0.f;
        if (full_tile || lane < tile_len) {
            weight_lane = __expf(score_lane - tile_m);
            tile_w[lane] = weight_lane;
        }
        const float tile_l = warp_sum_reuse(weight_lane);
        __syncwarp();

        const float m_new = fmaxf(m_i, tile_m);
        const float alpha = (m_i == -CUDART_INF_F) ? 0.f : __expf(m_i - m_new);
        const float beta = __expf(tile_m - m_new);

        float tile_o_frag[ReuseFragTraits<HEAD_DIM>::kElemsPerLane];
        #pragma unroll
        for (int i = 0; i < elems_per_lane; ++i) {
            tile_o_frag[i] = 0.f;
        }

        if (full_tile) {
            #pragma unroll
            for (int t = 0; t < BLOCK_T; ++t) {
                const float w_t = tile_w[t];
                #pragma unroll
                for (int i = 0; i < elems_per_lane; ++i) {
                    const int d = lane + i * 32;
                    tile_o_frag[i] += w_t * (float)tile_v[t * HEAD_DIM + d];
                }
            }
        } else {
            #pragma unroll 1
            for (int t = 0; t < BLOCK_T; ++t) {
                if (t >= tile_len) break;
                const float w_t = tile_w[t];
                #pragma unroll
                for (int i = 0; i < elems_per_lane; ++i) {
                    const int d = lane + i * 32;
                    tile_o_frag[i] += w_t * (float)tile_v[t * HEAD_DIM + d];
                }
            }
        }

        #pragma unroll
        for (int i = 0; i < elems_per_lane; ++i) {
            o_frag[i] = o_frag[i] * alpha + beta * tile_o_frag[i];
        }
        l_i = l_i * alpha + beta * tile_l;
        m_i = m_new;
        __syncthreads();
    }

    const float m_new = fmaxf(m_i, s_new);
    const float alpha = (m_i == -CUDART_INF_F) ? 0.f : __expf(m_i - m_new);
    const float beta = __expf(s_new - m_new);

    #pragma unroll
    for (int i = 0; i < elems_per_lane; ++i) {
        const int d = lane + i * 32;
        const float v = (float)sm_v_new[d];
        o_frag[i] = o_frag[i] * alpha + beta * v;
    }
    l_i = l_i * alpha + beta;
    m_i = m_new;

    if (lane == 0) {
        score_cache[score_base + (int64_t)prefix_len * score_seq_stride + rep] = (DType)s_new;
    }

    const float inv_l = 1.f / l_i;
    #pragma unroll
    for (int i = 0; i < elems_per_lane; ++i) {
        const int d = lane + i * 32;
        O_out[q_base + d] = (DType)(o_frag[i] * inv_l);
    }
}

} // namespace score_cache
