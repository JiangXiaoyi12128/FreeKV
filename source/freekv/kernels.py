import torch
import math
from typing import Optional, Union

import freekv_cpp as _cpp

from .utils import (
    PosEncodingMode,
    TensorLayout,
    expand_5d,
    check_pos_encoding_mode,
    check_kv_layout,
    is_float8,
)


def rms_norm(
    inp: torch.Tensor,
    wgt: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    return _cpp.rms_norm(
        inp,
        wgt,
        epsilon,
    )


def qk_apply_rotary_in_place(
    q: torch.Tensor,
    k: torch.Tensor,
    past_kv_len: int,
    rope_scale: float = 1.0,
    rope_theta: float = 1e4,
):
    _cpp.qk_apply_rotary_in_place(
        q,
        k,
        past_kv_len,
        rope_scale,
        rope_theta,
    )


def qkq_apply_rotary_in_place(
    q: torch.Tensor,
    k: torch.Tensor,
    q1: torch.Tensor,
    past_kv_len: int,
    rope_scale: float = 1.0,
    rope_theta: float = 1e4,
):
    _cpp.qkq_apply_rotary_in_place(
        q,
        k,
        q1,
        past_kv_len,
        rope_scale,
        rope_theta,
    )


def append_paged_kv_cache(
    k: torch.Tensor,  # [bsz, kv_len, n_kv_heads, head_dim]
    v: torch.Tensor,  # [bsz, kv_len, n_kv_heads, head_dim]
    kv_data: torch.Tensor,  # [n_max_pages, 2, page_size, n_kv_heads, head_dim]
    kv_indices: torch.Tensor,  # [bsz, num_pages]
    kv_indptr: torch.Tensor,  # [bsz+1]
    kv_last_page_len: torch.Tensor,  # [bsz]
    layout: str = "NHD",
):
    (
        _cpp.append_paged_kv_cache_prefill
        if k.size(1) > 1
        else _cpp.append_paged_kv_cache_decode
    )(
        k,
        v,
        kv_data,
        kv_indices,
        kv_indptr,
        kv_last_page_len,
        TensorLayout[layout].value,
    )


def estimate_scores(
    q: torch.Tensor,  # [bsz, 1, num_heads, head_dim]
    dg_data: torch.Tensor,  # [n_max_pages, 2, page_size, n_kv_heads, head_dim]
    dg_indices: torch.Tensor,  # [bsz, num_pages]
    dg_indptr: torch.Tensor,  # [bsz+1]
    dg_last_page_len: torch.Tensor,  # [bsz]
    dg_seq_len: int,
    layout: str = "NHD",
    n_groups: int = 1,
) -> torch.Tensor:  # [bsz, n_groups, n_kv_pages - 1]
    return _cpp.estimate_scores(
        q,
        dg_data,
        dg_indices,
        dg_indptr,
        dg_last_page_len,
        dg_seq_len,
        TensorLayout[layout].value,
        n_groups,
    )


def paged_qk_cosine_similarity(
    q: torch.Tensor,
    last_q: torch.Tensor,
    n_kv_heads: int,
) -> torch.Tensor:
    if hasattr(_cpp, "paged_qk_cosine_similarity"):
        return _cpp.paged_qk_cosine_similarity(q, last_q, n_kv_heads)
    return paged_qk_cosine_similarity_torch(q, last_q, n_kv_heads)


def paged_qk_cosine_similarity_torch(
    q: torch.Tensor,
    last_q: torch.Tensor,
    n_kv_heads: int,
) -> torch.Tensor:
    bsz, q_len, n_heads, head_dim = q.shape
    assert n_heads % n_kv_heads == 0
    n_rep = n_heads // n_kv_heads
    qg = q.reshape(bsz, q_len, n_kv_heads, n_rep, head_dim)
    last_qg = last_q.reshape(bsz, q_len, n_kv_heads, n_rep, head_dim)
    sim = torch.nn.functional.cosine_similarity(qg, last_qg, dim=-1)
    return sim.mean(dim=(1, 3))


def paged_qk_score_refresh(
    q: torch.Tensor,
    paged_kv_data: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    layout: str = "NHD",
    sm_scale: Optional[float] = None,
) -> torch.Tensor:
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.size(-1))
    if hasattr(_cpp, "paged_qk_score_refresh"):
        return _cpp.paged_qk_score_refresh(
            q,
            paged_kv_data,
            paged_kv_indices,
            paged_kv_indptr,
            paged_kv_last_page_len,
            TensorLayout[layout].value,
            sm_scale,
        )
    return paged_qk_score_refresh_torch(
        q,
        paged_kv_data,
        paged_kv_indices,
        paged_kv_indptr,
        paged_kv_last_page_len,
        layout,
        sm_scale,
    )


def paged_qk_score_refresh_selective(
    q: torch.Tensor,
    score_cache: torch.Tensor,
    paged_kv_data: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    reuse_mask: torch.Tensor,
    layout: str = "NHD",
    sm_scale: Optional[float] = None,
) -> torch.Tensor:
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.size(-1))
    if hasattr(_cpp, "paged_qk_score_refresh_selective"):
        return _cpp.paged_qk_score_refresh_selective(
            q,
            score_cache,
            paged_kv_data,
            paged_kv_indices,
            paged_kv_indptr,
            paged_kv_last_page_len,
            reuse_mask,
            TensorLayout[layout].value,
            sm_scale,
        )
    return paged_qk_score_refresh_selective_torch(
        q,
        score_cache,
        paged_kv_data,
        paged_kv_indices,
        paged_kv_indptr,
        paged_kv_last_page_len,
        reuse_mask,
        layout,
        sm_scale,
    )


def paged_qk_score_refresh_torch(
    q: torch.Tensor,
    paged_kv_data: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    layout: str = "NHD",
    sm_scale: Optional[float] = None,
) -> torch.Tensor:
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(q.size(-1))
    bsz, _, n_heads, head_dim = q.shape
    n_kv_heads = (
        paged_kv_data.size(3)
        if layout == "NHD"
        else paged_kv_data.size(2)
    )
    n_rep = n_heads // n_kv_heads
    page_size = paged_kv_data.size(2) if layout == "NHD" else paged_kv_data.size(3)
    page_ids = paged_kv_indices
    if page_ids.dim() == 2:
        page_ids = page_ids[:, None, :]
    n_sel_groups = page_ids.size(1)
    active_pages = page_ids.size(-1)
    group_size = max(1, n_kv_heads // n_sel_groups)
    q_grouped = q.reshape(bsz, q.size(1), n_kv_heads, n_rep, head_dim).squeeze(1)
    scores = torch.empty(
        (bsz, n_kv_heads, active_pages * page_size, n_rep),
        dtype=torch.float32,
        device=q.device,
    )

    for kv_h in range(n_kv_heads):
        sel_group = min(kv_h // group_size, n_sel_groups - 1)
        flat_ids = page_ids[:, sel_group, :].reshape(-1).to(torch.int64)
        if layout == "NHD":
            page_keys = paged_kv_data.index_select(0, flat_ids)[:, 0, :, kv_h, :]
        else:
            page_keys = paged_kv_data.index_select(0, flat_ids)[:, kv_h, 0, :, :]
        token_keys = page_keys.reshape(bsz, active_pages * page_size, head_dim)
        scores[:, kv_h] = torch.einsum(
            "brd,btd->btr", q_grouped[:, kv_h], token_keys
        )
    return scores.mul(sm_scale).contiguous()


def paged_qk_score_refresh_selective_torch(
    q: torch.Tensor,
    score_cache: torch.Tensor,
    paged_kv_data: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    reuse_mask: torch.Tensor,
    layout: str = "NHD",
    sm_scale: Optional[float] = None,
) -> torch.Tensor:
    refreshed_score_cache = paged_qk_score_refresh_torch(
        q,
        paged_kv_data,
        paged_kv_indices,
        paged_kv_indptr,
        paged_kv_last_page_len,
        layout,
        sm_scale,
    )
    mask = reuse_mask[:, :, None, None].to(torch.bool)
    return torch.where(mask, score_cache, refreshed_score_cache).contiguous()


def paged_qk_score_reuse(
    q: torch.Tensor,
    score_cache: torch.Tensor,
    refreshed_score_cache: torch.Tensor,
    reuse_mask: torch.Tensor,
) -> torch.Tensor:
    if hasattr(_cpp, "paged_qk_score_reuse"):
        return _cpp.paged_qk_score_reuse(q, score_cache, refreshed_score_cache, reuse_mask)
    return paged_qk_score_reuse_torch(q, score_cache, refreshed_score_cache, reuse_mask)


def paged_qk_score_reuse_torch(
    q: torch.Tensor,
    score_cache: torch.Tensor,
    refreshed_score_cache: torch.Tensor,
    reuse_mask: torch.Tensor,
) -> torch.Tensor:
    mask = reuse_mask[:, :, None, None].to(torch.bool)
    return torch.where(mask, score_cache, refreshed_score_cache).contiguous()


def _gather_paged_values_by_kv_head(
    paged_kv_data: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    kv_h: int,
    group_size: int,
    layout: str,
) -> torch.Tensor:
    return _gather_paged_values_by_kv_head_torch(
        paged_kv_data,
        paged_kv_indices,
        kv_h,
        group_size,
        layout,
    )


def _gather_paged_values_by_kv_head_torch(
    paged_kv_data: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    kv_h: int,
    group_size: int,
    layout: str,
) -> torch.Tensor:
    page_ids = paged_kv_indices
    if page_ids.dim() == 2:
        page_ids = page_ids[:, None, :]
    bsz = page_ids.size(0)
    n_sel_groups = page_ids.size(1)
    active_pages = page_ids.size(-1)
    page_size = paged_kv_data.size(2) if layout == "NHD" else paged_kv_data.size(3)
    head_dim = paged_kv_data.size(-1)
    sel_group = min(kv_h // group_size, n_sel_groups - 1)
    flat_ids = page_ids[:, sel_group, :].reshape(-1).to(torch.int64)
    if layout == "NHD":
        page_vals = paged_kv_data.index_select(0, flat_ids)[:, 1, :, kv_h, :]
    else:
        page_vals = paged_kv_data.index_select(0, flat_ids)[:, kv_h, 1, :, :]
    return page_vals.reshape(bsz, active_pages * page_size, head_dim)


def paged_qk_score_cache_decode(
    score_cache: torch.Tensor,
    paged_kv_data: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    layout: str = "NHD",
    group_size: int = 1,
) -> torch.Tensor:
    if hasattr(_cpp, "paged_qk_score_cache_decode"):
        return _cpp.paged_qk_score_cache_decode(
            score_cache,
            paged_kv_data,
            paged_kv_indices,
            paged_kv_last_page_len,
            TensorLayout[layout].value,
            group_size,
        )
    return paged_qk_score_cache_decode_torch(
        score_cache,
        paged_kv_data,
        paged_kv_indices,
        paged_kv_last_page_len,
        layout,
        group_size,
    )


def paged_qk_score_cache_decode_torch(
    score_cache: torch.Tensor,
    paged_kv_data: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    layout: str = "NHD",
    group_size: int = 1,
) -> torch.Tensor:
    bsz, n_kv_heads, active_tokens, n_rep = score_cache.shape
    head_dim = paged_kv_data.size(-1)
    page_size = paged_kv_data.size(2) if layout == "NHD" else paged_kv_data.size(3)
    active_pages = active_tokens // page_size
    valid_lens = torch.full((bsz, active_pages), page_size, dtype=torch.int64, device=score_cache.device)
    valid_lens[:, -1] = paged_kv_last_page_len.to(torch.int64)
    token_pos = torch.arange(active_tokens, device=score_cache.device).reshape(1, -1)
    page_pos = token_pos // page_size
    in_page_pos = token_pos % page_size
    valid_mask = in_page_pos < valid_lens.gather(1, page_pos.expand(bsz, -1))

    outputs = []
    for kv_h in range(n_kv_heads):
        values = _gather_paged_values_by_kv_head_torch(
            paged_kv_data, paged_kv_indices, kv_h, group_size, layout
        )
        head_scores = score_cache[:, kv_h].float()
        head_scores = head_scores.masked_fill(~valid_mask[:, :, None], float("-inf"))
        attn = torch.softmax(head_scores, dim=1).to(values.dtype)
        outputs.append(torch.einsum("btr,btd->brd", attn, values))
    return torch.stack(outputs, dim=1).reshape(bsz, 1, n_kv_heads * n_rep, head_dim)


def select_topk(
    scores: torch.Tensor,  # [bsz, n_kv_pages - 1]
    out_data: torch.Tensor,  # [bsz, topk]
    out_inds: torch.Tensor,  # [bsz, topk + ns + nw]
    new_in: torch.Tensor,  # [bsz, cap]
    incache: torch.Tensor,  # [bsz, n_kv_pages]
    pos_ids: torch.Tensor,  # [bsz, cap]
    recall_ids: torch.Tensor,  # [bsz, topk + 1]
    buf: torch.Tensor,
    topk: int,
    n_sink_pages: int,
    n_win_pages: int,
):
    _cpp.select_topk(
        scores,
        out_data,
        out_inds,
        new_in,
        incache,
        pos_ids,
        recall_ids,
        buf,
        topk,
        n_sink_pages,
        n_win_pages,
    )


def prefill_select_topk(
    scores: torch.Tensor,  # [bsz, n_kv_pages - 1]
    out_data: torch.Tensor,  # [bsz, topk]
    out_inds: torch.Tensor,  # [bsz, topk + ns + nw = cap]
    incache: torch.Tensor,  # [bsz, n_kv_pages]
    incache1: torch.Tensor,  # [bsz, n_kv_pages]
    pos_ids: torch.Tensor,  # [bsz, cap]
    buf: torch.Tensor,
    topk: int,
    n_sink_pages: int,
    n_win_pages: int,
):
    _cpp.prefill_select_topk(
        scores,
        out_data,
        out_inds,
        incache,
        incache1,
        pos_ids,
        buf,
        topk,
        n_sink_pages,
        n_win_pages,
    )


class BatchPrefillWithPagedKVCacheWrapper:
    def __init__(self, workspace_buffer: torch.Tensor, kv_layout: str = "NHD"):
        check_kv_layout(kv_layout)
        self._kv_layout = kv_layout
        self._workspace_buffer = workspace_buffer
        self._wrapper = _cpp.BatchPrefillWithPagedKVCachePyTorchWrapper(
            TensorLayout[kv_layout].value, False
        )
        self._qo_indptr = None
        self._paged_kv_indptr = None
        # self._paged_kv_indices = None
        self._paged_kv_last_page_len = None

    def reset_workspace_buffer(self, new_workspace_buffer: torch.Tensor):
        self._workspace_buffer = new_workspace_buffer

    def begin_forward(
        self,
        qo_indptr: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        # paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        q_type: torch.dtype,
    ):
        batch_size = len(qo_indptr) - 1
        self._qo_indptr = qo_indptr
        self._paged_kv_indptr = paged_kv_indptr
        # self._paged_kv_indices = paged_kv_indices
        self._paged_kv_last_page_len = paged_kv_last_page_len
        empty_q_data = torch.empty(0, dtype=q_type)
        self._wrapper.begin_forward(
            self._workspace_buffer,
            qo_indptr,
            paged_kv_indptr,
            paged_kv_last_page_len,
            batch_size,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            empty_q_data,
        )

    def end_forward(self):
        r"""Clear the auxiliary data structures created by :meth:`begin_forward`."""
        self._qo_indptr = None
        self._paged_kv_indptr = None
        # self._paged_kv_indices = None
        self._paged_kv_last_page_len = None
        self._wrapper.end_forward()

    def forward(
        self,
        q: torch.Tensor,
        paged_kv_data: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        causal: bool = True,
        pos_encoding_mode: str = "NONE",
        allow_fp16_qk_reduction: bool = False,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
    ):
        check_pos_encoding_mode(pos_encoding_mode)
        if sm_scale is None:
            sm_scale = 1.0 / math.sqrt(q.size(-1))
        if rope_scale is None:
            rope_scale = 1.0
        if rope_theta is None:
            rope_theta = 1e4
        assert not is_float8(q)
        paged_kv_data = expand_5d(paged_kv_data, self._kv_layout)
        return self._wrapper.forward(
            q.reshape(-1, *q.shape[-2:]),
            self._qo_indptr,
            paged_kv_data,
            self._paged_kv_indptr,
            # self._paged_kv_indices,
            paged_kv_indices.reshape(-1),
            self._paged_kv_last_page_len,
            causal,
            PosEncodingMode[pos_encoding_mode].value,
            False,
            allow_fp16_qk_reduction,
            sm_scale,
            rope_scale,
            rope_theta,
            False,
        )[0]


class BatchDecodeWithPagedKVCacheWrapper:
    def __init__(self, workspace_buffer: torch.Tensor, kv_layout: str = "NHD"):
        check_kv_layout(kv_layout)
        self._kv_layout = kv_layout
        self._workspace_buffer = workspace_buffer
        self._wrapper = _cpp.BatchDecodeWithPagedKVCachePyTorchWrapper(
            TensorLayout[kv_layout].value, False, 0
        )
        self._paged_kv_indptr = None
        # self._paged_kv_indices = None
        self._paged_kv_last_page_len = None

    def reset_workspace_buffer(self, new_workspace_buffer: torch.Tensor):
        self._workspace_buffer = new_workspace_buffer

    def begin_forward(
        self,
        paged_kv_indptr: torch.Tensor,
        # paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        pos_encoding_mode: str = "NONE",
        data_type: Union[str, torch.dtype] = "float16",
    ):
        self._paged_kv_indptr = paged_kv_indptr
        # self._paged_kv_indices = paged_kv_indices
        self._paged_kv_last_page_len = paged_kv_last_page_len

        batch_size = len(paged_kv_indptr) - 1
        # NOTE(Zihao): the following tensor acts as placeholder to pass dtype info
        empty_data = torch.empty(
            0,
            dtype=(
                getattr(torch, data_type) if isinstance(data_type, str) else data_type
            ),
        )
        self._wrapper.begin_forward(
            self._workspace_buffer,
            paged_kv_indptr,
            paged_kv_last_page_len,
            batch_size,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            PosEncodingMode[pos_encoding_mode].value,
            False,
            empty_data,
            empty_data,
        )

    def end_forward(self):
        self._paged_kv_indptr = None
        # self._paged_kv_indices = None
        self._paged_kv_last_page_len = None
        self._wrapper.end_forward()

    def forward(
        self,
        q: torch.Tensor,
        paged_kv_data: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        pos_encoding_mode: str = "NONE",
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
    ):
        check_pos_encoding_mode(pos_encoding_mode)
        if sm_scale is None:
            head_dim = q.shape[-1]
            sm_scale = 1.0 / math.sqrt(head_dim)
        if rope_scale is None:
            rope_scale = 1.0
        if rope_theta is None:
            rope_theta = 1e4
        paged_kv_data = expand_5d(paged_kv_data, self._kv_layout)
        return self._wrapper.forward(
            q.reshape(-1, *q.shape[-2:]),
            paged_kv_data,
            self._paged_kv_indptr,
            # self._paged_kv_indices,
            paged_kv_indices.reshape(-1),
            self._paged_kv_last_page_len,
            PosEncodingMode[pos_encoding_mode].value,
            False,
            sm_scale,
            rope_scale,
            rope_theta,
            False,
        )[0]

def recall(
    rids_gpu,
    eids_gpu,
    cpu_c2p,
    cpu_buffer_pinned, 
    kvc_buffer_gpu,
    n_groups,
    gs,
    nw,
    impl,
    cpu_layout,
    recall_buf,
):
    if impl == "cuda_knl":
        recall_impl = _cpp.recall_cuda_knl
    elif impl == "torch_cpy":
        recall_impl = _cpp.recall_torch_cpy
    elif impl == "cuda_cpy":
        recall_impl = _cpp.recall_cuda_cpy
    else:
        assert False and "not supported recall_impl"
    recall_impl(rids_gpu, eids_gpu, cpu_c2p, cpu_buffer_pinned, 
                kvc_buffer_gpu, n_groups, gs, nw, TensorLayout[cpu_layout].value, recall_buf)

def recall_cuda_cpy_cpuhnd_2buf(
    rids_gpu,
    eids_gpu,
    cpu_c2p,
    cpu_buffer_pinned, 
    kvc_buffer_gpu,
    n_groups,
    gs,
    nw,
    recall_buf1,
    recall_buf2,
    stream1,
    stream2,
    need_recall_corr,
):
    _cpp.recall_cuda_cpy_cpuhnd_2buf(rids_gpu, eids_gpu, cpu_c2p, cpu_buffer_pinned, 
                                    kvc_buffer_gpu, n_groups, gs, nw, recall_buf1, recall_buf2,
                                    stream1, stream2, need_recall_corr)

def init_recall_thread_pool(n_threads):
    _cpp.init_recall_thread_pool(n_threads)

def shutdown_recall_thread_pool():
    _cpp.shutdown_recall_thread_pool()

def recall_cuda_cpy_cpuhnd_2buf_pool(
    rids_gpu,
    eids_gpu,
    cpu_c2p,
    cpu_buffer_pinned, 
    kvc_buffer_gpu,
    n_groups,
    gs,
    nw,
    recall_buf1,
    recall_buf2,
    stream1,
    stream2,
    event1,
    event2,
    need_recall_corr,
):
    _cpp.recall_cuda_cpy_cpuhnd_2buf_pool(
        rids_gpu, eids_gpu, cpu_c2p, cpu_buffer_pinned, 
        kvc_buffer_gpu, n_groups, gs, nw, recall_buf1, recall_buf2, 
        stream1, stream2, event1, event2, need_recall_corr)

def estimate_select_recall_pool(
    # for estimate
    query_states,
    dgc_buf, dgc_c2p, dgc_seqlen,
    dg_indptrs, dg_last_page_lens,
    # for topk
    dout, eids, rids, newi, buff,
    cc2gp, gc2cc, topk,
    # for recall
    cpu_c2p, cpu_buffer_pinned, 
    kvc_buffer_gpu,
    n_groups, gs, ns, nw,
    recall_buf1, recall_buf2,
    stream1, stream2,
    event1, event2,
):
    _cpp.estimate_select_recall_pool(
        # for estimate
        query_states,
        dgc_buf, dgc_c2p, dgc_seqlen,
        dg_indptrs, dg_last_page_lens,
        # for topk
        dout, eids, rids, newi, buff,
        cc2gp, gc2cc, topk,
        # for recall
        cpu_c2p,
        cpu_buffer_pinned, 
        kvc_buffer_gpu,
        n_groups, gs, ns, nw,
        recall_buf1, recall_buf2,
        stream1, stream2,
        event1, event2,
    )

def alloc_managed_bool(rows: int, cols: int):
    return _cpp.alloc_managed_bool(rows, cols)


def alloc_managed_bool_scalar():
    return _cpp.alloc_managed_bool_scalar()


def get_corr_managed_cuda(
    query_states,
    last_step_q,
    n_kv_heads,
    corr,
    to_corr_managed,
) -> bool:
    return _cpp.get_corr_managed_cuda(
        query_states,
        last_step_q,
        n_kv_heads,
        corr,
        to_corr_managed,
    )
