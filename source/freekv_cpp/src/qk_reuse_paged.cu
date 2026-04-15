#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "flashinfer_ops.h"
#include "pytorch_extension_utils.h"

namespace {

constexpr int kWarpSize = 32;
constexpr float kNegInf = -3.4028234663852886e38f;

__device__ __forceinline__ float warp_sum(float v) {
  #pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffff, v, mask);
  }
  return v;
}

__device__ __forceinline__ int64_t page_id_offset(
    int b,
    int sel_group,
    int page,
    int n_sel_groups,
    int active_pages,
    int page_ids_dim) {
  if (page_ids_dim == 2) {
    return static_cast<int64_t>(b) * active_pages + page;
  }
  return (static_cast<int64_t>(b) * n_sel_groups + sel_group) * active_pages + page;
}

__device__ __forceinline__ int64_t paged_kv_offset(
    int page_id,
    int kv_h,
    int kv_slot,
    int in_page,
    int n_kv_heads,
    int page_size,
    int head_dim,
    unsigned int layout) {
  if (layout == 0) {
    // [num_pages, 2, page_size, n_kv_heads, head_dim]
    return ((((static_cast<int64_t>(page_id) * 2 + kv_slot) * page_size + in_page) *
             n_kv_heads + kv_h) *
            head_dim);
  }
  // [num_pages, n_kv_heads, 2, page_size, head_dim]
  return ((((static_cast<int64_t>(page_id) * n_kv_heads + kv_h) * 2 + kv_slot) *
           page_size + in_page) *
          head_dim);
}

template <typename DType, int HEAD_DIM>
__global__ void PagedQKCosineSimilarityKernel(
    const DType* __restrict__ q_cur,
    const DType* __restrict__ q_prev,
    float* __restrict__ sim_out,
    int bsz,
    int q_len,
    int n_heads,
    int n_kv_heads) {
  const int b = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int lane = threadIdx.x;
  const int n_rep = n_heads / n_kv_heads;
  if (b >= bsz || kv_h >= n_kv_heads) return;

  float cos_sum = 0.f;
  for (int rep = 0; rep < n_rep; ++rep) {
    const int h = kv_h * n_rep + rep;
    const int64_t base =
        ((static_cast<int64_t>(b) * q_len + (q_len - 1)) * n_heads + h) * HEAD_DIM;
    float dot_sum = 0.f;
    float norm_cur_sum = 0.f;
    float norm_prev_sum = 0.f;
    #pragma unroll
    for (int d = lane; d < HEAD_DIM; d += kWarpSize) {
      const float c = static_cast<float>(q_cur[base + d]);
      const float p = static_cast<float>(q_prev[base + d]);
      dot_sum += c * p;
      norm_cur_sum += c * c;
      norm_prev_sum += p * p;
    }
    dot_sum = warp_sum(dot_sum);
    norm_cur_sum = warp_sum(norm_cur_sum);
    norm_prev_sum = warp_sum(norm_prev_sum);
    const float denom = sqrtf(norm_cur_sum) * sqrtf(norm_prev_sum) + 1e-8f;
    cos_sum += dot_sum / denom;
  }

  if (lane == 0) {
    sim_out[static_cast<int64_t>(b) * n_kv_heads + kv_h] = cos_sum / n_rep;
  }
}

template <typename DType, int HEAD_DIM>
__global__ void PagedQKScoreRefreshKernel(
    const DType* __restrict__ q,
    const DType* __restrict__ paged_kv_data,
    const int32_t* __restrict__ page_ids,
    float* __restrict__ scores,
    int bsz,
    int q_len,
    int n_heads,
    int n_kv_heads,
    int n_sel_groups,
    int active_pages,
    int page_size,
    int page_ids_dim,
    unsigned int layout,
    float sm_scale) {
  const int b = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int rep = blockIdx.z;
  const int lane = threadIdx.x;
  const int n_rep = n_heads / n_kv_heads;
  if (b >= bsz || kv_h >= n_kv_heads || rep >= n_rep) return;

  const int h = kv_h * n_rep + rep;
  const int group_size = max(1, n_kv_heads / n_sel_groups);
  const int sel_group = min(kv_h / group_size, n_sel_groups - 1);
  const int active_tokens = active_pages * page_size;
  const int64_t q_base =
      ((static_cast<int64_t>(b) * q_len + (q_len - 1)) * n_heads + h) * HEAD_DIM;
  const int64_t score_base =
      ((static_cast<int64_t>(b) * n_kv_heads + kv_h) * active_tokens) * n_rep + rep;

  for (int token = 0; token < active_tokens; ++token) {
    const int page = token / page_size;
    const int in_page = token - page * page_size;
    const int page_id = page_ids[page_id_offset(
        b, sel_group, page, n_sel_groups, active_pages, page_ids_dim)];
    const int64_t k_base =
        paged_kv_offset(page_id, kv_h, /*kv_slot=*/0, in_page, n_kv_heads, page_size,
                        HEAD_DIM, layout);

    float dot = 0.f;
    #pragma unroll
    for (int d = lane; d < HEAD_DIM; d += kWarpSize) {
      dot += static_cast<float>(q[q_base + d]) *
             static_cast<float>(paged_kv_data[k_base + d]);
    }
    dot = warp_sum(dot);
    if (lane == 0) {
      scores[score_base + static_cast<int64_t>(token) * n_rep] =
          dot * sm_scale;
    }
  }
}

template <typename DType, int HEAD_DIM>
__global__ void PagedQKScoreRefreshSelectiveKernel(
    const DType* __restrict__ q,
    const float* __restrict__ score_cache,
    const DType* __restrict__ paged_kv_data,
    const int32_t* __restrict__ page_ids,
    const bool* __restrict__ reuse_mask,
    float* __restrict__ scores,
    int bsz,
    int q_len,
    int n_heads,
    int n_kv_heads,
    int n_sel_groups,
    int active_pages,
    int page_size,
    int page_ids_dim,
    unsigned int layout,
    float sm_scale) {
  const int b = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int rep = blockIdx.z;
  const int lane = threadIdx.x;
  const int n_rep = n_heads / n_kv_heads;
  if (b >= bsz || kv_h >= n_kv_heads || rep >= n_rep) return;

  const int active_tokens = active_pages * page_size;
  const int64_t score_base =
      ((static_cast<int64_t>(b) * n_kv_heads + kv_h) * active_tokens) * n_rep + rep;
  if (reuse_mask[static_cast<int64_t>(b) * n_kv_heads + kv_h]) {
    for (int token = lane; token < active_tokens; token += kWarpSize) {
      scores[score_base + static_cast<int64_t>(token) * n_rep] =
          score_cache[score_base + static_cast<int64_t>(token) * n_rep];
    }
    return;
  }

  const int h = kv_h * n_rep + rep;
  const int group_size = max(1, n_kv_heads / n_sel_groups);
  const int sel_group = min(kv_h / group_size, n_sel_groups - 1);
  const int64_t q_base =
      ((static_cast<int64_t>(b) * q_len + (q_len - 1)) * n_heads + h) * HEAD_DIM;

  for (int token = 0; token < active_tokens; ++token) {
    const int page = token / page_size;
    const int in_page = token - page * page_size;
    const int page_id = page_ids[page_id_offset(
        b, sel_group, page, n_sel_groups, active_pages, page_ids_dim)];
    const int64_t k_base =
        paged_kv_offset(page_id, kv_h, /*kv_slot=*/0, in_page, n_kv_heads, page_size,
                        HEAD_DIM, layout);

    float dot = 0.f;
    #pragma unroll
    for (int d = lane; d < HEAD_DIM; d += kWarpSize) {
      dot += static_cast<float>(q[q_base + d]) *
             static_cast<float>(paged_kv_data[k_base + d]);
    }
    dot = warp_sum(dot);
    if (lane == 0) {
      scores[score_base + static_cast<int64_t>(token) * n_rep] =
          dot * sm_scale;
    }
  }
}

__global__ void PagedQKScoreReuseKernel(
    const float* __restrict__ score_cache,
    const float* __restrict__ refreshed_score_cache,
    const bool* __restrict__ reuse_mask,
    float* __restrict__ out,
    int64_t numel,
    int n_kv_heads,
    int active_tokens,
    int n_rep) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel) return;
  const int64_t tmp = idx / (static_cast<int64_t>(active_tokens) * n_rep);
  const int kv_h = tmp % n_kv_heads;
  const int b = tmp / n_kv_heads;
  out[idx] = reuse_mask[static_cast<int64_t>(b) * n_kv_heads + kv_h]
                 ? score_cache[idx]
                 : refreshed_score_cache[idx];
}

template <typename DType, int HEAD_DIM>
__global__ void PagedQKScoreCacheDecodeKernel(
    const float* __restrict__ score_cache,
    const DType* __restrict__ paged_kv_data,
    const int32_t* __restrict__ page_ids,
    const int32_t* __restrict__ last_page_lens,
    DType* __restrict__ out,
    int bsz,
    int n_kv_heads,
    int active_tokens,
    int n_rep,
    int n_sel_groups,
    int active_pages,
    int page_size,
    int page_ids_dim,
    int group_size,
    unsigned int layout) {
  const int b = blockIdx.x;
  const int kv_h = blockIdx.y;
  const int rep = blockIdx.z;
  const int lane = threadIdx.x;
  if (b >= bsz || kv_h >= n_kv_heads || rep >= n_rep) return;

  const int n_heads = n_kv_heads * n_rep;
  const int h = kv_h * n_rep + rep;
  const int sel_group = min(kv_h / group_size, n_sel_groups - 1);
  const int last_page_len = last_page_lens[b];
  const int64_t score_base =
      ((static_cast<int64_t>(b) * n_kv_heads + kv_h) * active_tokens) * n_rep + rep;
  const int64_t out_base = ((static_cast<int64_t>(b) * 1) * n_heads + h) * HEAD_DIM;

  float m_i = kNegInf;
  float l_i = 0.f;
  float o_frag[HEAD_DIM / kWarpSize];
  #pragma unroll
  for (int i = 0; i < HEAD_DIM / kWarpSize; ++i) {
    o_frag[i] = 0.f;
  }

  for (int token = 0; token < active_tokens; ++token) {
    const int page = token / page_size;
    const int in_page = token - page * page_size;
    if (page == active_pages - 1 && in_page >= last_page_len) {
      continue;
    }

    const float s = static_cast<float>(
        score_cache[score_base + static_cast<int64_t>(token) * n_rep]);
    const float m_new = fmaxf(m_i, s);
    const float alpha = (m_i == kNegInf) ? 0.f : __expf(m_i - m_new);
    const float beta = __expf(s - m_new);

    const int page_id = page_ids[page_id_offset(
        b, sel_group, page, n_sel_groups, active_pages, page_ids_dim)];
    const int64_t v_base =
        paged_kv_offset(page_id, kv_h, /*kv_slot=*/1, in_page, n_kv_heads, page_size,
                        HEAD_DIM, layout);

    #pragma unroll
    for (int i = 0; i < HEAD_DIM / kWarpSize; ++i) {
      const int d = lane + i * kWarpSize;
      const float v = static_cast<float>(paged_kv_data[v_base + d]);
      o_frag[i] = o_frag[i] * alpha + beta * v;
    }
    l_i = l_i * alpha + beta;
    m_i = m_new;
  }

  const float inv_l = 1.f / l_i;
  #pragma unroll
  for (int i = 0; i < HEAD_DIM / kWarpSize; ++i) {
    const int d = lane + i * kWarpSize;
    out[out_base + d] = static_cast<DType>(o_frag[i] * inv_l);
  }
}

torch::Tensor normalize_page_ids_to_i32(const torch::Tensor& page_ids) {
  torch::Tensor normalized = page_ids.dim() == 2 ? page_ids : page_ids.contiguous();
  if (normalized.scalar_type() != torch::kInt32) {
    normalized = normalized.to(torch::kInt32);
  }
  return normalized.contiguous();
}

template <typename DType>
void launch_cosine_by_head_dim(
    const torch::Tensor& query_states,
    const torch::Tensor& last_query_states,
    torch::Tensor& sim,
    int64_t head_dim,
    int bsz,
    int q_len,
    int n_heads,
    int n_kv_heads,
    cudaStream_t stream) {
  dim3 grid(bsz, n_kv_heads);
  dim3 block(kWarpSize);
  if (head_dim == 64) {
    PagedQKCosineSimilarityKernel<DType, 64>
        <<<grid, block, 0, stream>>>(static_cast<DType*>(query_states.data_ptr()),
                                     static_cast<DType*>(last_query_states.data_ptr()),
                                     static_cast<float*>(sim.data_ptr()), bsz, q_len,
                                     n_heads, n_kv_heads);
  } else if (head_dim == 128) {
    PagedQKCosineSimilarityKernel<DType, 128>
        <<<grid, block, 0, stream>>>(static_cast<DType*>(query_states.data_ptr()),
                                     static_cast<DType*>(last_query_states.data_ptr()),
                                     static_cast<float*>(sim.data_ptr()), bsz, q_len,
                                     n_heads, n_kv_heads);
  } else {
    TORCH_CHECK(false, "paged_qk_cosine_similarity only supports head_dim 64/128");
  }
}

template <typename DType>
void launch_refresh_by_head_dim(
    const torch::Tensor& query_states,
    const torch::Tensor& paged_kv_data,
    const torch::Tensor& page_ids,
    torch::Tensor& scores,
    int64_t head_dim,
    int bsz,
    int q_len,
    int n_heads,
    int n_kv_heads,
    int n_sel_groups,
    int active_pages,
    int page_size,
    int page_ids_dim,
    unsigned int layout,
    float sm_scale,
    cudaStream_t stream) {
  const int n_rep = n_heads / n_kv_heads;
  dim3 grid(bsz, n_kv_heads, n_rep);
  dim3 block(kWarpSize);
  if (head_dim == 64) {
    PagedQKScoreRefreshKernel<DType, 64>
        <<<grid, block, 0, stream>>>(static_cast<DType*>(query_states.data_ptr()),
                                     static_cast<DType*>(paged_kv_data.data_ptr()),
                                     static_cast<int32_t*>(page_ids.data_ptr()),
                                     static_cast<float*>(scores.data_ptr()), bsz, q_len,
                                     n_heads, n_kv_heads, n_sel_groups, active_pages,
                                     page_size, page_ids_dim, layout, sm_scale);
  } else if (head_dim == 128) {
    PagedQKScoreRefreshKernel<DType, 128>
        <<<grid, block, 0, stream>>>(static_cast<DType*>(query_states.data_ptr()),
                                     static_cast<DType*>(paged_kv_data.data_ptr()),
                                     static_cast<int32_t*>(page_ids.data_ptr()),
                                     static_cast<float*>(scores.data_ptr()), bsz, q_len,
                                     n_heads, n_kv_heads, n_sel_groups, active_pages,
                                     page_size, page_ids_dim, layout, sm_scale);
  } else {
    TORCH_CHECK(false, "paged_qk_score_refresh only supports head_dim 64/128");
  }
}

template <typename DType>
void launch_refresh_selective_by_head_dim(
    const torch::Tensor& query_states,
    const torch::Tensor& score_cache,
    const torch::Tensor& paged_kv_data,
    const torch::Tensor& page_ids,
    const torch::Tensor& reuse_mask,
    torch::Tensor& scores,
    int64_t head_dim,
    int bsz,
    int q_len,
    int n_heads,
    int n_kv_heads,
    int n_sel_groups,
    int active_pages,
    int page_size,
    int page_ids_dim,
    unsigned int layout,
    float sm_scale,
    cudaStream_t stream) {
  const int n_rep = n_heads / n_kv_heads;
  dim3 grid(bsz, n_kv_heads, n_rep);
  dim3 block(kWarpSize);
  if (head_dim == 64) {
    PagedQKScoreRefreshSelectiveKernel<DType, 64>
        <<<grid, block, 0, stream>>>(
            static_cast<DType*>(query_states.data_ptr()),
            static_cast<float*>(score_cache.data_ptr()),
            static_cast<DType*>(paged_kv_data.data_ptr()),
            static_cast<int32_t*>(page_ids.data_ptr()),
            static_cast<bool*>(reuse_mask.data_ptr()),
            static_cast<float*>(scores.data_ptr()),
            bsz, q_len, n_heads, n_kv_heads, n_sel_groups, active_pages, page_size,
            page_ids_dim, layout, sm_scale);
  } else if (head_dim == 128) {
    PagedQKScoreRefreshSelectiveKernel<DType, 128>
        <<<grid, block, 0, stream>>>(
            static_cast<DType*>(query_states.data_ptr()),
            static_cast<float*>(score_cache.data_ptr()),
            static_cast<DType*>(paged_kv_data.data_ptr()),
            static_cast<int32_t*>(page_ids.data_ptr()),
            static_cast<bool*>(reuse_mask.data_ptr()),
            static_cast<float*>(scores.data_ptr()),
            bsz, q_len, n_heads, n_kv_heads, n_sel_groups, active_pages, page_size,
            page_ids_dim, layout, sm_scale);
  } else {
    TORCH_CHECK(false, "paged_qk_score_refresh_selective only supports head_dim 64/128");
  }
}

template <typename DType>
void launch_decode_by_head_dim(
    const torch::Tensor& score_cache,
    const torch::Tensor& paged_kv_data,
    const torch::Tensor& page_ids,
    const torch::Tensor& last_page_lens,
    torch::Tensor& out,
    int64_t head_dim,
    int bsz,
    int n_kv_heads,
    int active_tokens,
    int n_rep,
    int n_sel_groups,
    int active_pages,
    int page_size,
    int page_ids_dim,
    int group_size,
    unsigned int layout,
    cudaStream_t stream) {
  dim3 grid(bsz, n_kv_heads, n_rep);
  dim3 block(kWarpSize);
  if (head_dim == 64) {
    PagedQKScoreCacheDecodeKernel<DType, 64>
        <<<grid, block, 0, stream>>>(static_cast<float*>(score_cache.data_ptr()),
                                     static_cast<DType*>(paged_kv_data.data_ptr()),
                                     static_cast<int32_t*>(page_ids.data_ptr()),
                                     static_cast<int32_t*>(last_page_lens.data_ptr()),
                                     static_cast<DType*>(out.data_ptr()), bsz,
                                     n_kv_heads, active_tokens, n_rep, n_sel_groups,
                                     active_pages, page_size, page_ids_dim, group_size,
                                     layout);
  } else if (head_dim == 128) {
    PagedQKScoreCacheDecodeKernel<DType, 128>
        <<<grid, block, 0, stream>>>(static_cast<float*>(score_cache.data_ptr()),
                                     static_cast<DType*>(paged_kv_data.data_ptr()),
                                     static_cast<int32_t*>(page_ids.data_ptr()),
                                     static_cast<int32_t*>(last_page_lens.data_ptr()),
                                     static_cast<DType*>(out.data_ptr()), bsz,
                                     n_kv_heads, active_tokens, n_rep, n_sel_groups,
                                     active_pages, page_size, page_ids_dim, group_size,
                                     layout);
  } else {
    TORCH_CHECK(false, "paged_qk_score_cache_decode only supports head_dim 64/128");
  }
}

}  // namespace

torch::Tensor paged_qk_cosine_similarity(
    const torch::Tensor& query_states,
    const torch::Tensor& last_query_states,
    int64_t n_kv_heads) {
  CHECK_INPUT(query_states);
  CHECK_INPUT(last_query_states);
  CHECK_DIM(4, query_states);
  CHECK_DIM(4, last_query_states);
  TORCH_CHECK(query_states.sizes() == last_query_states.sizes(),
              "query_states and last_query_states must share the same shape");

  const auto bsz = query_states.size(0);
  const auto q_len = query_states.size(1);
  const auto n_heads = query_states.size(2);
  const auto head_dim = query_states.size(3);
  TORCH_CHECK(n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads");
  auto sim = torch::empty({bsz, n_kv_heads},
                          query_states.options().dtype(torch::kFloat32));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  DISPATCH_PYTORCH_DTYPE_TO_CTYPE(query_states.scalar_type(), c_type, [&] {
    launch_cosine_by_head_dim<c_type>(query_states, last_query_states, sim, head_dim, bsz,
                                      q_len, n_heads, n_kv_heads, stream);
    return true;
  });
  return sim;
}

torch::Tensor paged_qk_score_refresh(
    const torch::Tensor& query_states,
    const torch::Tensor& paged_kv_data,
    const torch::Tensor& paged_kv_indices,
    const torch::Tensor& paged_kv_indptr,
    const torch::Tensor& paged_kv_last_page_len,
    unsigned int layout,
    double sm_scale) {
  CHECK_INPUT(query_states);
  CHECK_INPUT(paged_kv_data);
  CHECK_INPUT(paged_kv_indices);
  CHECK_INPUT(paged_kv_indptr);
  CHECK_INPUT(paged_kv_last_page_len);
  CHECK_DIM(4, query_states);
  CHECK_DIM(5, paged_kv_data);
  TORCH_CHECK(paged_kv_indices.dim() == 2 || paged_kv_indices.dim() == 3,
              "paged_kv_indices must be [bsz, pages] or [bsz, n_groups, pages]");

  const auto bsz = query_states.size(0);
  const auto q_len = query_states.size(1);
  const auto n_heads = query_states.size(2);
  const auto head_dim = query_states.size(3);
  const auto n_kv_heads = layout == 0 ? paged_kv_data.size(3) : paged_kv_data.size(1);
  TORCH_CHECK(n_heads % n_kv_heads == 0,
              "query_states heads must be divisible by paged kv heads");
  const auto n_rep = n_heads / n_kv_heads;
  const auto page_size = layout == 0 ? paged_kv_data.size(2) : paged_kv_data.size(3);
  auto page_ids = normalize_page_ids_to_i32(paged_kv_indices);
  const auto page_ids_dim = page_ids.dim();
  const auto n_sel_groups = page_ids_dim == 2 ? 1 : page_ids.size(1);
  const auto active_pages = page_ids.size(page_ids_dim - 1);
  auto scores = torch::empty({bsz, n_kv_heads, active_pages * page_size, n_rep},
                             query_states.options().dtype(torch::kFloat32));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  DISPATCH_PYTORCH_DTYPE_TO_CTYPE(query_states.scalar_type(), c_type, [&] {
    launch_refresh_by_head_dim<c_type>(
        query_states, paged_kv_data, page_ids, scores, head_dim, bsz, q_len, n_heads,
        n_kv_heads, n_sel_groups, active_pages, page_size, page_ids_dim, layout,
        static_cast<float>(sm_scale), stream);
    return true;
  });
  return scores;
}

torch::Tensor paged_qk_score_refresh_selective(
    const torch::Tensor& query_states,
    const torch::Tensor& score_cache,
    const torch::Tensor& paged_kv_data,
    const torch::Tensor& paged_kv_indices,
    const torch::Tensor& paged_kv_indptr,
    const torch::Tensor& paged_kv_last_page_len,
    const torch::Tensor& reuse_mask,
    unsigned int layout,
    double sm_scale) {
  CHECK_INPUT(query_states);
  CHECK_INPUT(score_cache);
  CHECK_INPUT(paged_kv_data);
  CHECK_INPUT(paged_kv_indices);
  CHECK_INPUT(paged_kv_indptr);
  CHECK_INPUT(paged_kv_last_page_len);
  CHECK_INPUT(reuse_mask);
  CHECK_DIM(4, query_states);
  CHECK_DIM(4, score_cache);
  CHECK_DIM(5, paged_kv_data);
  TORCH_CHECK(paged_kv_indices.dim() == 2 || paged_kv_indices.dim() == 3,
              "paged_kv_indices must be [bsz, pages] or [bsz, n_groups, pages]");
  CHECK_DIM(2, reuse_mask);
  TORCH_CHECK(score_cache.scalar_type() == torch::kFloat32,
              "score_cache must be float32");
  TORCH_CHECK(reuse_mask.scalar_type() == torch::kBool, "reuse_mask must be bool");

  const auto bsz = query_states.size(0);
  const auto q_len = query_states.size(1);
  const auto n_heads = query_states.size(2);
  const auto head_dim = query_states.size(3);
  const auto n_kv_heads = layout == 0 ? paged_kv_data.size(3) : paged_kv_data.size(1);
  TORCH_CHECK(n_heads % n_kv_heads == 0,
              "query_states heads must be divisible by paged kv heads");
  TORCH_CHECK(score_cache.size(0) == bsz && score_cache.size(1) == n_kv_heads,
              "score_cache batch/head dims mismatch");
  TORCH_CHECK(reuse_mask.size(0) == bsz && reuse_mask.size(1) == n_kv_heads,
              "reuse_mask shape must be [bsz, n_kv_heads]");

  const auto page_size = layout == 0 ? paged_kv_data.size(2) : paged_kv_data.size(3);
  auto page_ids = normalize_page_ids_to_i32(paged_kv_indices);
  const auto page_ids_dim = page_ids.dim();
  const auto n_sel_groups = page_ids_dim == 2 ? 1 : page_ids.size(1);
  const auto active_pages = page_ids.size(page_ids_dim - 1);
  const auto active_tokens = active_pages * page_size;
  TORCH_CHECK(score_cache.size(2) == active_tokens,
              "score_cache active token dim mismatch");
  const auto n_rep = n_heads / n_kv_heads;
  TORCH_CHECK(score_cache.size(3) == n_rep, "score_cache n_rep dim mismatch");

  auto scores = torch::empty_like(score_cache);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  DISPATCH_PYTORCH_DTYPE_TO_CTYPE(query_states.scalar_type(), c_type, [&] {
    launch_refresh_selective_by_head_dim<c_type>(
        query_states, score_cache, paged_kv_data, page_ids, reuse_mask, scores,
        head_dim, bsz, q_len, n_heads, n_kv_heads, n_sel_groups, active_pages,
        page_size, page_ids_dim, layout, static_cast<float>(sm_scale), stream);
    return true;
  });
  return scores;
}

torch::Tensor paged_qk_score_reuse(
    const torch::Tensor& query_states,
    const torch::Tensor& score_cache,
    const torch::Tensor& refreshed_score_cache,
    const torch::Tensor& reuse_mask) {
  CHECK_INPUT(query_states);
  CHECK_INPUT(score_cache);
  CHECK_INPUT(refreshed_score_cache);
  CHECK_INPUT(reuse_mask);
  CHECK_DIM(4, query_states);
  CHECK_DIM(4, score_cache);
  CHECK_DIM(4, refreshed_score_cache);
  CHECK_DIM(2, reuse_mask);
  TORCH_CHECK(score_cache.sizes() == refreshed_score_cache.sizes(),
              "score_cache and refreshed_score_cache must share the same shape");
  TORCH_CHECK(score_cache.scalar_type() == torch::kFloat32,
              "score_cache must be float32");
  TORCH_CHECK(refreshed_score_cache.scalar_type() == torch::kFloat32,
              "refreshed_score_cache must be float32");
  TORCH_CHECK(reuse_mask.scalar_type() == torch::kBool, "reuse_mask must be bool");

  auto out = torch::empty_like(refreshed_score_cache);
  const int n_kv_heads = score_cache.size(1);
  const int active_tokens = score_cache.size(2);
  const int n_rep = score_cache.size(3);
  const int64_t numel = score_cache.numel();
  const int threads = 256;
  const int blocks = static_cast<int>((numel + threads - 1) / threads);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  PagedQKScoreReuseKernel<<<blocks, threads, 0, stream>>>(
      static_cast<float*>(score_cache.data_ptr()),
      static_cast<float*>(refreshed_score_cache.data_ptr()),
      static_cast<bool*>(reuse_mask.data_ptr()), static_cast<float*>(out.data_ptr()),
      numel, n_kv_heads, active_tokens, n_rep);
  return out;
}

torch::Tensor paged_qk_score_cache_decode(
    const torch::Tensor& score_cache,
    const torch::Tensor& paged_kv_data,
    const torch::Tensor& paged_kv_indices,
    const torch::Tensor& paged_kv_last_page_len,
    unsigned int layout,
    int64_t group_size) {
  CHECK_INPUT(score_cache);
  CHECK_INPUT(paged_kv_data);
  CHECK_INPUT(paged_kv_indices);
  CHECK_INPUT(paged_kv_last_page_len);
  CHECK_DIM(4, score_cache);
  CHECK_DIM(5, paged_kv_data);
  CHECK_DIM(1, paged_kv_last_page_len);
  TORCH_CHECK(score_cache.scalar_type() == torch::kFloat32,
              "score_cache must be float32");

  auto page_ids = normalize_page_ids_to_i32(paged_kv_indices);
  torch::Tensor last_page_lens = paged_kv_last_page_len;
  if (last_page_lens.scalar_type() != torch::kInt32) {
    last_page_lens = last_page_lens.to(torch::kInt32);
  }
  last_page_lens = last_page_lens.contiguous();

  const int bsz = score_cache.size(0);
  const int n_kv_heads = score_cache.size(1);
  const int active_tokens = score_cache.size(2);
  const int n_rep = score_cache.size(3);
  const int head_dim = paged_kv_data.size(4);
  const int page_size = layout == 0 ? paged_kv_data.size(2) : paged_kv_data.size(3);
  const int active_pages = active_tokens / page_size;
  const int page_ids_dim = page_ids.dim();
  const int n_sel_groups = page_ids_dim == 2 ? 1 : page_ids.size(1);
  const int safe_group_size = std::max<int64_t>(1, group_size);
  auto out = torch::empty({bsz, 1, n_kv_heads * n_rep, head_dim},
                          paged_kv_data.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  DISPATCH_PYTORCH_DTYPE_TO_CTYPE(paged_kv_data.scalar_type(), c_type, [&] {
    launch_decode_by_head_dim<c_type>(
        score_cache, paged_kv_data, page_ids, last_page_lens, out, head_dim, bsz,
        n_kv_heads, active_tokens, n_rep, n_sel_groups, active_pages, page_size,
        page_ids_dim, safe_group_size, layout, stream);
    return true;
  });
  return out;
}
