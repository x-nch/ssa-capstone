"""Thin wrappers around the compiled CUDA ops (``ssa._C``)."""

from __future__ import annotations


def _ext():
    try:
        from . import _C  # compiled extension
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "ssa._C is not built. Run `pip install -e .` on the sm_86 workstation."
        ) from exc
    return _C


def block_pool(k, v, n_kv_heads: int):
    return _ext().block_pool(k, v, n_kv_heads)


def block_topk(q, k_mean, k_var, topk: int = 32, window: int = 256):
    return _ext().block_topk(q, k_mean, k_var, topk, window)


def sparse_attn(q, k_cache, v_cache, block_idx, block_cnt, topk: int = 32,
                window: int = 256):
    return _ext().sparse_attn(q, k_cache, v_cache, block_idx, block_cnt, topk,
                              window)


def sparse_decode(q, k_cache, v_cache, block_idx, block_cnt, n_splits: int = 8):
    """Single-token decode. q [1, H_q, d]; k/v [nb, B, H_kv, d]."""
    return _ext().sparse_decode(q, k_cache, v_cache, block_idx, block_cnt,
                                n_splits)
