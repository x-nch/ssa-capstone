"""M1 golden reference: pool -> route -> causal mask -> exact softmax.

Target: match torch.nn.functional.scaled_dot_product_attention when
``topk >= n_blocks`` (dense-equivalence gate, PLAN.md section 6 M1).
"""

from __future__ import annotations


def block_pool(k, v, block_size: int = 64):
    """Mean/variance of K and mean of V per block. Shapes: [n, H_kv, d]."""
    raise NotImplementedError("M1: implement the fp64 reference pooling")


def route_scores(q, k_mean, k_var, beta: float = 1.0):
    """Second-cumulant score <q, mu> + (beta/2) q^T diag(var) q."""
    raise NotImplementedError("M1: implement the reference router")


def select_blocks(scores, topk: int, window: int, block_size: int, causal: bool):
    """Causal admissible set, top-k + local window, sorted and de-duplicated."""
    raise NotImplementedError("M1: implement the reference selector")


def sparse_attention(q, k, v, block_idx, block_cnt, scale, causal: bool = True):
    """Exact softmax attention over the selected blocks (fp32/fp64)."""
    raise NotImplementedError("M1: implement the reference attention")
