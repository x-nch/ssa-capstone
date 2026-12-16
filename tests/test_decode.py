"""M3 acceptance: split-K decode matches the reference for the last token."""

import pytest
import torch

from conftest import requires_cuda, requires_ext

pytestmark = [requires_cuda, requires_ext]


@pytest.mark.parametrize("n_splits", [1, 4, 8])
@pytest.mark.parametrize("n", [1024, 4096])
def test_decode_matches_reference(n, n_splits):
    from ssa.ops import block_pool, block_topk, sparse_decode
    from ssa.reference import sparse_attention

    torch.manual_seed(0)
    q = torch.randn(n, 14, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(n, 2, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(n, 2, 64, device="cuda", dtype=torch.float16)
    k_mean, k_var, _, _ = block_pool(k, v, 2)
    idx, cnt = block_topk(q, k_mean, k_var, topk=8, window=256)

    out = sparse_decode(q[-1:], k.view(-1, 64, 2, 64), v.view(-1, 64, 2, 64),
                        idx[-1:], cnt[-1:], n_splits=n_splits)
    ref = sparse_attention(q[-1:], k, v, idx[-1:], cnt[-1:], scale=64**-0.5,
                           causal=True, window=256)
    torch.testing.assert_close(out, ref.half(), atol=1e-2, rtol=1e-2)
