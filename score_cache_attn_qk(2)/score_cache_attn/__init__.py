"""Python shim for the QK-score-reuse Score-Cache CUDA extension."""

import torch  # Ensure PyTorch shared libraries are loaded before the extension.

try:
    import score_cache_attn_qk_cpp as _C
except ImportError:
    import score_cache_attn_qk_cuda as _C

__version__ = "1.0.0"
unified_forward = _C.unified_forward

# Legacy helper wrappers are intentionally kept disabled here because the
# checked-in qk extension only binds unified_forward, and cache_O_prev /
# cache_lse_prev are not part of the active qk runtime state.

__all__ = [
    "unified_forward",
]
