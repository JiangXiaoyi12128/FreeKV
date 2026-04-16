#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>

// GQA Group-Consistent Cosine Similarity
// Grid: (bsz, n_kv_heads), Block: (32)
// sim_out: [bsz, n_kv_heads]
template <typename DType, int HEAD_DIM, int N_REP>
__global__ void CosineSimilarityGroupedKernel(
    const DType* __restrict__ q_cur,
    const DType* __restrict__ q_prev,
    float* __restrict__ sim_out,
    int bsz, int n_heads, int n_kv_heads, int64_t sim_batch_stride
) {
    const int b    = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int tx   = threadIdx.x;
    if (b >= bsz || kv_h >= n_kv_heads) return;

    float dot_sum = 0.f;
    float norm_cur_sum = 0.f;
    float norm_prev_sum = 0.f;

    #pragma unroll
    for (int rep = 0; rep < N_REP; ++rep) {
        const int h = kv_h * N_REP + rep;
        if (h >= n_heads) break;
        const int base = b * n_heads * HEAD_DIM + h * HEAD_DIM;
        #pragma unroll
        for (int d = tx; d < HEAD_DIM; d += blockDim.x) {
            float c = (float)q_cur[base + d];
            float p = (float)q_prev[base + d];
            dot_sum += c * p;
            norm_cur_sum += c * c;
            norm_prev_sum += p * p;
        }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        dot_sum += __shfl_xor_sync(0xffffffff, dot_sum, mask);
        norm_cur_sum += __shfl_xor_sync(0xffffffff, norm_cur_sum, mask);
        norm_prev_sum += __shfl_xor_sync(0xffffffff, norm_prev_sum, mask);
    }

    if (tx == 0) {
        float denom = sqrtf(norm_cur_sum) * sqrtf(norm_prev_sum) + 1e-8f;
        sim_out[b * sim_batch_stride + kv_h] = dot_sum / denom;
    }
}
