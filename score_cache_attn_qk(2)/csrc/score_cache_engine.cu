#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/scaled_dot_product_attention.h>
#include <c10/cuda/CUDAGuard.h>
#include "cosine_sim.cuh"
#include "gqa_score_refresh.cuh"
#include "score_reuse.cuh"

#define DISPATCH_DTYPE(DTYPE, CTYPE_NAME, ...)                              \
  [&] {                                                                     \
    if (DTYPE == torch::kFloat32) {                                         \
      using CTYPE_NAME = float;                                             \
      return __VA_ARGS__();                                                 \
    } else if (DTYPE == torch::kFloat16) {                                  \
      using CTYPE_NAME = at::Half;                                          \
      return __VA_ARGS__();                                                 \
    } else if (DTYPE == torch::kBFloat16) {                                 \
      using CTYPE_NAME = at::BFloat16;                                      \
      return __VA_ARGS__();                                                 \
    } else {                                                                \
      TORCH_CHECK(false, "Unsupported dtype");                              \
      return false;                                                         \
    }                                                                       \
  }()

namespace {

template <typename DType>
static void launch_routing_impl(
    DType* q_ptr,
    DType* p_ptr,
    float* sim_ptr,
    int bsz,
    int n_heads,
    int n_kv_heads,
    int hd,
    int n_rep,
    int64_t sim_batch_stride,
    dim3 grid,
    dim3 block,
    cudaStream_t stream
) {
#define LAUNCH_ROUTE(HD, NR) \
    CosineSimilarityGroupedKernel<DType, HD, NR><<<grid, block, 0, stream>>>( \
        q_ptr, p_ptr, sim_ptr, bsz, n_heads, n_kv_heads, sim_batch_stride)
    if (hd == 128) {
        switch (n_rep) {
            case 1: LAUNCH_ROUTE(128, 1); break;
            case 2: LAUNCH_ROUTE(128, 2); break;
            case 4: LAUNCH_ROUTE(128, 4); break;
            case 8: LAUNCH_ROUTE(128, 8); break;
            default: TORCH_CHECK(false, "Unsupported n_rep");
        }
    } else if (hd == 64) {
        switch (n_rep) {
            case 1: LAUNCH_ROUTE(64, 1); break;
            case 2: LAUNCH_ROUTE(64, 2); break;
            case 4: LAUNCH_ROUTE(64, 4); break;
            case 8: LAUNCH_ROUTE(64, 8); break;
            default: TORCH_CHECK(false, "Unsupported n_rep");
        }
    } else {
        TORCH_CHECK(false, "Unsupported head_dim");
    }
#undef LAUNCH_ROUTE
}

static torch::Tensor launch_routing(torch::Tensor q_cur, torch::Tensor q_prev, int n_kv_heads) {
    const int bsz = q_cur.size(0);
    const int n_heads = q_cur.size(1);
    const int hd = q_cur.size(2);
    const int n_rep = n_heads / n_kv_heads;

    auto sim = torch::empty({bsz, n_kv_heads}, q_cur.options().dtype(torch::kFloat32));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(bsz, n_kv_heads);
    dim3 block(std::min(hd, 32));
    const int64_t sim_batch_stride = sim.stride(0);

    DISPATCH_DTYPE(q_cur.scalar_type(), DType, [&] {
        launch_routing_impl<DType>(
            q_cur.data_ptr<DType>(),
            q_prev.data_ptr<DType>(),
            sim.data_ptr<float>(),
            bsz,
            n_heads,
            n_kv_heads,
            hd,
            n_rep,
            sim_batch_stride,
            grid,
            block,
            stream);
        return true;
    });
    return sim;
}

template <typename DType>
static void launch_grouped_score_reuse_impl(
    DType* score_cache_ptr,
    DType* q_ptr,
    DType* k_ptr,
    DType* v_ptr,
    DType* cache_v_ptr,
    DType* O_out_ptr,
    const bool* group_mask_ptr,
    int bsz,
    int prefix_len,
    int n_heads,
    int n_kv,
    int hd,
    int64_t score_batch_stride,
    int64_t score_kv_stride,
    int64_t score_seq_stride,
    int64_t cache_batch_stride,
    int64_t cache_seq_stride,
    int64_t cache_kv_stride,
    float sm_scale,
    cudaStream_t stream
) {
    const int n_rep = n_heads / n_kv;
#define LAUNCH_SCORE_REUSE(HD, BLOCK_T) \
    score_cache::ScoreReuseDecodeByGroupKernel<DType, HD, BLOCK_T><<<dim3(bsz, n_kv), dim3(32, n_rep), ((((2 * BLOCK_T * HD) + (2 * n_rep * BLOCK_T) + (2 * HD)) * sizeof(DType)) + (n_rep * BLOCK_T * sizeof(float))), stream>>>( \
        score_cache_ptr, q_ptr, k_ptr, v_ptr, cache_v_ptr, O_out_ptr, group_mask_ptr, bsz, prefix_len, n_heads, n_kv, score_batch_stride, score_kv_stride, score_seq_stride, cache_batch_stride, cache_seq_stride, cache_kv_stride, sm_scale)
    if (hd == 128) {
        LAUNCH_SCORE_REUSE(128, 32);
    } else if (hd == 64) {
        LAUNCH_SCORE_REUSE(64, 32);
    } else {
        TORCH_CHECK(false, "Unsupported head_dim");
    }
#undef LAUNCH_SCORE_REUSE
}

static void launch_grouped_score_reuse(
    torch::Tensor score_cache,
    torch::Tensor q_cur,
    torch::Tensor k_new,
    torch::Tensor v_new,
    torch::Tensor cache_v,
    float sm_scale,
    int prefix_len,
    torch::Tensor O_out,
    c10::optional<torch::Tensor> group_mask
) {
    const int bsz = q_cur.size(0);
    const int n_heads = q_cur.size(1);
    const int hd = q_cur.size(2);
    const int n_kv = k_new.size(1);
    const bool* group_mask_ptr = group_mask.has_value() ? group_mask.value().data_ptr<bool>() : nullptr;
    const int64_t score_batch_stride = score_cache.stride(0);
    const int64_t score_kv_stride = score_cache.stride(1);
    const int64_t score_seq_stride = score_cache.stride(2);
    const int64_t cache_batch_stride = cache_v.stride(0);
    const int64_t cache_seq_stride = cache_v.stride(1);
    const int64_t cache_kv_stride = cache_v.stride(2);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    DISPATCH_DTYPE(q_cur.scalar_type(), DType, [&] {
        launch_grouped_score_reuse_impl<DType>(
            score_cache.data_ptr<DType>(),
            q_cur.data_ptr<DType>(),
            k_new.data_ptr<DType>(),
            v_new.data_ptr<DType>(),
            cache_v.data_ptr<DType>(),
            O_out.data_ptr<DType>(),
            group_mask_ptr,
            bsz,
            prefix_len,
            n_heads,
            n_kv,
            hd,
            score_batch_stride,
            score_kv_stride,
            score_seq_stride,
            cache_batch_stride,
            cache_seq_stride,
            cache_kv_stride,
            sm_scale,
            stream);
        return true;
    });
}

template <typename DType>
static void launch_gqa_score_refresh_impl(
    DType* q_ptr,
    DType* cache_k_ptr,
    DType* score_out_ptr,
    const bool* group_mask_ptr,
    int bsz,
    int total_len,
    int n_heads,
    int n_kv,
    int hd,
    int64_t cache_batch_stride,
    int64_t cache_seq_stride,
    int64_t cache_kv_stride,
    int64_t score_batch_stride,
    int64_t score_kv_stride,
    int64_t score_seq_stride,
    float sm_scale,
    cudaStream_t stream
) {
    const int n_rep = n_heads / n_kv;
    TORCH_CHECK(n_rep <= 8, "n_rep > 8 is not supported in this kernel");
#define LAUNCH_GQA_SCORE_REFRESH(HD, BLOCK_T) \
    score_cache::GQAScoreRefreshByGroupKernel<DType, HD, BLOCK_T><<<dim3(bsz, n_kv), dim3(32, n_rep), (2 * BLOCK_T * HD * sizeof(DType)), stream>>>( \
        q_ptr, cache_k_ptr, score_out_ptr, group_mask_ptr, bsz, total_len, n_heads, n_kv, cache_batch_stride, cache_seq_stride, cache_kv_stride, score_batch_stride, score_kv_stride, score_seq_stride, sm_scale)
    if (hd == 128) {
        LAUNCH_GQA_SCORE_REFRESH(128, 16);
    } else if (hd == 64) {
        LAUNCH_GQA_SCORE_REFRESH(64, 32);
    } else {
        TORCH_CHECK(false, "Unsupported head_dim");
    }
#undef LAUNCH_GQA_SCORE_REFRESH
}

static void launch_gqa_score_refresh(
    torch::Tensor q_cur,
    torch::Tensor cache_k,
    float sm_scale,
    c10::optional<torch::Tensor> group_mask,
    torch::Tensor score_out
) {
    const int bsz = q_cur.size(0);
    const int n_heads = q_cur.size(1);
    const int hd = q_cur.size(2);
    const int total_len = cache_k.size(1);
    const int n_kv = cache_k.size(2);
    const bool* group_mask_ptr = group_mask.has_value() ? group_mask.value().data_ptr<bool>() : nullptr;
    const int64_t cache_batch_stride = cache_k.stride(0);
    const int64_t cache_seq_stride = cache_k.stride(1);
    const int64_t cache_kv_stride = cache_k.stride(2);
    const int64_t score_batch_stride = score_out.stride(0);
    const int64_t score_kv_stride = score_out.stride(1);
    const int64_t score_seq_stride = score_out.stride(2);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    DISPATCH_DTYPE(q_cur.scalar_type(), DType, [&] {
        launch_gqa_score_refresh_impl<DType>(
            q_cur.data_ptr<DType>(),
            cache_k.data_ptr<DType>(),
            score_out.data_ptr<DType>(),
            group_mask_ptr,
            bsz,
            total_len,
            n_heads,
            n_kv,
            hd,
            cache_batch_stride,
            cache_seq_stride,
            cache_kv_stride,
            score_batch_stride,
            score_kv_stride,
            score_seq_stride,
            sm_scale,
            stream);
        return true;
    });
}

static void write_kv_cache(
    torch::Tensor cache_k,
    torch::Tensor cache_v,
    torch::Tensor xk,
    torch::Tensor xv,
    int64_t bsz,
    int64_t start_pos,
    int64_t seqlen
) {
    auto cache_k_view = cache_k.narrow(0, 0, bsz).narrow(1, start_pos, seqlen);
    auto cache_v_view = cache_v.narrow(0, 0, bsz).narrow(1, start_pos, seqlen);
    cache_k_view.copy_(xk);
    cache_v_view.copy_(xv);
}

static void launch_full_sdpa_decode(
    torch::Tensor q_cur,
    torch::Tensor cache_k_active,
    torch::Tensor cache_v_active,
    float sm_scale,
    torch::Tensor O_out
) {
    const int n_heads = q_cur.size(1);
    const int n_kv = cache_k_active.size(2);
    const int n_rep = n_heads / n_kv;

    auto q_all = q_cur.unsqueeze(2);
    auto keys = cache_k_active.transpose(1, 2).contiguous();
    auto values = cache_v_active.transpose(1, 2).contiguous();
    if (n_rep > 1) {
        auto kv_indices = torch::arange(keys.size(1), keys.options().dtype(torch::kLong))
                              .repeat_interleave(n_rep);
        keys = keys.index_select(1, kv_indices).contiguous();
        values = values.index_select(1, kv_indices).contiguous();
    }
    auto output = at::scaled_dot_product_attention(
        q_all,
        keys,
        values,
        c10::nullopt,
        /*dropout_p=*/0.0,
        /*is_causal=*/false,
        /*scale=*/c10::optional<double>((double)sm_scale)).squeeze(2).contiguous();

    O_out.copy_(output);
}

static void launch_selected_sdpa_decode(
    torch::Tensor q_cur,
    torch::Tensor cache_k_active,
    torch::Tensor cache_v_active,
    torch::Tensor kv_indices,
    float sm_scale,
    torch::Tensor O_out
) {
    if (kv_indices.numel() == 0) {
        return;
    }

    const int n_heads = q_cur.size(1);
    const int n_kv = cache_k_active.size(2);
    const int n_rep = n_heads / n_kv;

    auto head_offsets = torch::arange(n_rep, kv_indices.options());
    auto head_indices = (kv_indices.unsqueeze(1) * n_rep + head_offsets.unsqueeze(0)).reshape({-1});

    auto q_selected = q_cur.index_select(1, head_indices).unsqueeze(2);
    auto keys = cache_k_active.transpose(1, 2).index_select(1, kv_indices).contiguous();
    auto values = cache_v_active.transpose(1, 2).index_select(1, kv_indices).contiguous();
    if (n_rep > 1) {
        auto kv_indices_rep = torch::arange(keys.size(1), keys.options().dtype(torch::kLong))
                                  .repeat_interleave(n_rep);
        keys = keys.index_select(1, kv_indices_rep).contiguous();
        values = values.index_select(1, kv_indices_rep).contiguous();
    }

    auto output = at::scaled_dot_product_attention(
        q_selected,
        keys,
        values,
        c10::nullopt,
        /*dropout_p=*/0.0,
        /*is_causal=*/false,
        /*scale=*/c10::optional<double>((double)sm_scale)).squeeze(2).contiguous();

    O_out.index_copy_(1, head_indices, output);
}

} // namespace

torch::Tensor unified_forward(
    torch::Tensor xq,
    torch::Tensor xk,
    torch::Tensor xv,
    torch::Tensor cache_k,
    torch::Tensor cache_v,
    torch::Tensor cache_q_prev,
    torch::Tensor cache_score_prev,
    torch::Tensor ws_O,
    int start_pos,
    float perfect_threshold,
    float sm_scale,
    c10::optional<torch::Tensor> mask
) {
    TORCH_CHECK(xq.is_cuda() && xk.is_cuda() && xv.is_cuda(), "xq/xk/xv must be CUDA tensors");
    c10::cuda::CUDAGuard device_guard(xq.device());

    TORCH_CHECK(xq.dim() == 4, "xq must be [bsz, n_heads, seqlen, head_dim]");
    TORCH_CHECK(xk.dim() == 4 && xv.dim() == 4, "xk/xv must be [bsz, seqlen, n_kv, head_dim]");
    TORCH_CHECK(cache_k.dim() == 4 && cache_v.dim() == 4, "cache_k/cache_v must be 4D");
    TORCH_CHECK(cache_q_prev.dim() == 3, "cache_q_prev must be 3D");
    TORCH_CHECK(cache_score_prev.dim() == 4, "cache_score_prev must be 4D [bsz, n_kv, max_seq, n_rep]");

    const int bsz = xq.size(0);
    const int n_heads = xq.size(1);
    const int seqlen = xq.size(2);
    const int head_dim = xq.size(3);
    const int n_kv = xk.size(2);
    const int n_rep = n_heads / n_kv;
    const int total_len = start_pos + seqlen;

    TORCH_CHECK(n_heads % n_kv == 0, "n_heads must be divisible by n_kv");
    TORCH_CHECK(head_dim == 64 || head_dim == 128, "This implementation supports head_dim 64 or 128 only");
    TORCH_CHECK(n_rep >= 1 && n_rep <= 8, "This implementation supports n_rep in [1, 8]");
    TORCH_CHECK(cache_k.size(1) >= total_len && cache_v.size(1) >= total_len, "KV cache capacity is too small");
    TORCH_CHECK(cache_score_prev.size(1) == n_kv && cache_score_prev.size(2) >= total_len && cache_score_prev.size(3) == n_rep, "score cache shape is incompatible with current GQA layout");

    write_kv_cache(cache_k, cache_v, xk, xv, bsz, start_pos, seqlen);

    auto cache_k_bsz = cache_k.narrow(0, 0, bsz);
    auto cache_v_bsz = cache_v.narrow(0, 0, bsz);
    auto cache_k_active = cache_k_bsz.narrow(1, 0, total_len);
    auto cache_v_active = cache_v_bsz.narrow(1, 0, total_len);

    if (seqlen > 1) {
        auto keys = cache_k_active.transpose(1, 2).contiguous();
        auto values = cache_v_active.transpose(1, 2).contiguous();
        if (n_rep > 1) {
            auto kv_indices = torch::arange(keys.size(1), keys.options().dtype(torch::kLong))
                                  .repeat_interleave(n_rep);
            keys = keys.index_select(1, kv_indices).contiguous();
            values = values.index_select(1, kv_indices).contiguous();
        }

        auto attn_mask = mask.has_value()
            ? c10::optional<at::Tensor>(mask.value().unsqueeze(0).unsqueeze(0))
            : c10::nullopt;

        auto output = at::scaled_dot_product_attention(
            xq,
            keys,
            values,
            attn_mask,
            /*dropout_p=*/0.0,
            /*is_causal=*/!mask.has_value(),
            /*scale=*/c10::optional<double>((double)sm_scale));

        auto q_last = xq.select(2, seqlen - 1).contiguous();
        auto score_prev = cache_score_prev.narrow(0, 0, bsz);
        launch_gqa_score_refresh(q_last, cache_k_active, sm_scale, c10::nullopt, score_prev);

        cache_q_prev.narrow(0, 0, bsz).copy_(q_last);
        return output;
    }

    auto q_cur = xq.squeeze(2).contiguous();
    auto k_new = xk.squeeze(1).contiguous();
    auto v_new = xv.squeeze(1).contiguous();
    auto score_prev = cache_score_prev.narrow(0, 0, bsz);
    auto O_out = ws_O.narrow(0, 0, bsz);

    if (start_pos > 0) {
        auto q_prev = cache_q_prev.narrow(0, 0, bsz);

        if (perfect_threshold > 1.0f) {
            launch_full_sdpa_decode(q_cur, cache_k_active, cache_v_active, sm_scale, O_out);
            launch_gqa_score_refresh(q_cur, cache_k_active, sm_scale, c10::nullopt, score_prev);
        } else {
            auto sim = launch_routing(q_cur, q_prev, n_kv);
            auto reuse_mask = sim.mean(0).ge(perfect_threshold).contiguous();
            auto full_mask = reuse_mask.logical_not().contiguous();
            auto full_kv_indices = at::nonzero(full_mask).reshape({-1});
            const auto full_group_count = full_kv_indices.numel();
            const bool use_full_sdpa = full_group_count > 0 && (full_group_count * 2 >= n_kv);

            if (use_full_sdpa) {
                launch_full_sdpa_decode(q_cur, cache_k_active, cache_v_active, sm_scale, O_out);
            }

            if (!use_full_sdpa || (n_kv - full_group_count) > 0) {
                launch_grouped_score_reuse(
                    score_prev,
                    q_cur,
                    k_new,
                    v_new,
                    cache_v_active,
                    sm_scale,
                    start_pos,
                    O_out,
                    reuse_mask);
            }

            if (full_group_count > 0) {
                launch_gqa_score_refresh(
                    q_cur,
                    cache_k_active,
                    sm_scale,
                    full_mask,
                    score_prev);
            }

            if (!use_full_sdpa && full_group_count > 0) {
                launch_selected_sdpa_decode(
                    q_cur,
                    cache_k_active,
                    cache_v_active,
                    full_kv_indices,
                    sm_scale,
                    O_out);
            }
        }
    } else {
        launch_full_sdpa_decode(q_cur, cache_k_active, cache_v_active, sm_scale, O_out);
        launch_gqa_score_refresh(q_cur, cache_k_active, sm_scale, c10::nullopt, score_prev);
    }

    cache_q_prev.narrow(0, 0, bsz).copy_(q_cur);
    return O_out.unsqueeze(2);
}
