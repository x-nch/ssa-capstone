"""M2 acceptance: the warp radix selector is exact (identical to dense top-k)."""

import pytest
import torch

from conftest import requires_cuda, requires_ext

pytestmark = [requires_cuda, requires_ext]


@pytest.mark.parametrize("topk", [1, 8, 32])
@pytest.mark.parametrize("n", [1024, 4096, 16384])
def test_topk_is_exact(n, topk):
    from ssa.ops import block_topk

    torch.manual_seed(0)
    q = torch.randn(n, 14, 64, device="cuda", dtype=torch.float16)
    k_mean = torch.randn(n // 64, 2, 64, device="cuda", dtype=torch.float32)
    k_var = torch.rand(n // 64, 2, 64, device="cuda", dtype=torch.float32) + 1e-3

    idx, cnt = block_topk(q, k_mean, k_var, topk=topk, window=256)

    # Brute-force reference on the same scores.
    qf = q.float()
    scores = torch.einsum("nhd,bhd->nhb", qf, k_mean)
    scores += 0.5 * torch.einsum("nhd,bhd->nhb", qf * qf, k_var)
    nb = k_mean.shape[0]
    pos = torch.arange(n, device="cuda")
    admissible = torch.arange(nb, device="cuda")[None, :] * 64 <= pos[:, None]
    scores = scores.masked_fill(~admissible[None], float("-inf"))
    ref = scores.topk(topk, dim=-1).indices

    got = idx[..., :topk].long()
    assert torch.equal(got.sort(-1).values, ref.sort(-1).values)
