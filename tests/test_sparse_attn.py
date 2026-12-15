"""M2/M3 acceptance: sparse attention == reference, plus the dense-equivalence gate."""

import pytest
import torch

from conftest import requires_cuda, requires_ext

pytestmark = [requires_cuda, requires_ext]


@pytest.mark.parametrize("topk", [1, 8, 32])
@pytest.mark.parametrize("n", [1024, 4096])
def test_sparse_attn_matches_reference(n, topk):
    from ssa.ops import block_topk, block_pool, sparse_attn
    from ssa.reference import sparse_attention

    torch.manual_seed(0)
    q = torch.randn(n, 14, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(n, 2, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(n, 2, 64, device="cuda", dtype=torch.float16)
    k_mean, k_var, _, _ = block_pool(k, v, 2)
    idx, cnt = block_topk(q, k_mean, k_var, topk=topk, window=256)

    out = sparse_attn(q, k.view(-1, 64, 2, 64), v.view(-1, 64, 2, 64), idx, cnt,
                      topk=topk, window=256)
    ref = sparse_attention(q, k, v, idx, cnt, scale=64**-0.5, causal=True, window=256)
    torch.testing.assert_close(out, ref.half(), atol=1e-2, rtol=1e-2)


def test_dense_equivalence_gate():
    """topk = n_blocks must reproduce dense causal SDPA exactly."""
    from ssa.ops import sparse_attn

    torch.manual_seed(0)
    n, h, d = 2048, 14, 64
    q = torch.randn(n, h, d, device="cuda", dtype=torch.float16)
    k = torch.randn(n, 2, d, device="cuda", dtype=torch.float16)
    v = torch.randn(n, 2, d, device="cuda", dtype=torch.float16)
    nb = n // 64
    idx = torch.arange(nb, device="cuda", dtype=torch.int32).to(torch.uint16)
    idx = idx.expand(n, h, nb).contiguous()
    cnt = torch.full((n, h), nb, device="cuda", dtype=torch.uint16)

    out = sparse_attn(q, k.view(nb, 64, 2, d), v.view(nb, 64, 2, d), idx, cnt,
                      topk=nb, window=0)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1), k.repeat_interleave(h // 2, 1).transpose(0, 1),
        v.repeat_interleave(h // 2, 1).transpose(0, 1), is_causal=True,
    ).transpose(0, 1)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)
