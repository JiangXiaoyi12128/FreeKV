#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace score_cache {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

// CTA: one (batch, kv_group), warps inside CTA handle rep heads.
// Shared memory caches k_new/v_new once per kv_group to avoid repeated HBM reads.
template <typename DType, int HEAD_DIM>
__global__ void PerfectPathMergeByGroupKernel(
    const DType* __restrict__ O_prev,
    const float* __restrict__ lse_prev,
    const DType* __restrict__ q_cur,
    const DType* __restrict__ k_new,
    const DType* __restrict__ v_new,
    DType* __restrict__ score_cache,
    DType* __restrict__ O_out,
    float* __restrict__ lse_out,
    const int32_t* __restrict__ group_mask,
    int bsz,
    int prefix_len,
    int n_heads,
    int n_kv_heads,
    int64_t score_batch_stride,
    int64_t score_head_stride,
    float sm_scale
) {
    const int b = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int lane = threadIdx.x;
    const int rep = threadIdx.y;
    const int n_rep = n_heads / n_kv_heads;

    if (b >= bsz || kv_h >= n_kv_heads || rep >= n_rep) return;
    if (group_mask != nullptr && group_mask[kv_h] == 0) return;

    extern __shared__ char smem_raw[];
    DType* sm_k = reinterpret_cast<DType*>(smem_raw);
    DType* sm_v = sm_k + HEAD_DIM;

    const int kv_base = (b * n_kv_heads + kv_h) * HEAD_DIM;
    const int linear_tid = rep * blockDim.x + lane;
    const int num_threads = blockDim.x * blockDim.y;
    for (int d = linear_tid; d < HEAD_DIM; d += num_threads) {
        sm_k[d] = k_new[kv_base + d];
        sm_v[d] = v_new[kv_base + d];
    }
    __syncthreads();

    const int h = kv_h * n_rep + rep;
    const int q_base = (b * n_heads + h) * HEAD_DIM;
    const int64_t score_base = (int64_t)b * score_batch_stride + (int64_t)h * score_head_stride;

    float dot = 0.f;
    #pragma unroll
    for (int d = lane; d < HEAD_DIM; d += 32) {
        dot += (float)q_cur[q_base + d] * (float)sm_k[d];
    }
    dot = warp_sum(dot);
    const float s_new = __shfl_sync(0xffffffff, dot, 0) * sm_scale;

    const float lse_a = __shfl_sync(0xffffffff, lane == 0 ? lse_prev[b * n_heads + h] : 0.f, 0);
    const float m = fmaxf(lse_a, s_new);
    const float e_a = __expf(lse_a - m);
    const float e_b = __expf(s_new - m);
    const float denom = e_a + e_b;
    const float inv_denom = 1.f / denom;

    if (lane == 0) {
        lse_out[b * n_heads + h] = m + __logf(denom);
        score_cache[score_base + prefix_len] = (DType)s_new;
    }

    #pragma unroll
    for (int d = lane; d < HEAD_DIM; d += 32) {
        const float o_prev = (float)O_prev[q_base + d];
        const float v = (float)sm_v[d];
        const float o = (e_a * o_prev + e_b * v) * inv_denom;
        O_out[q_base + d] = (DType)o;
    }
}

} // namespace score_cache
