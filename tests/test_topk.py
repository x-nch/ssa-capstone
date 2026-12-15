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
    group = q.shape[1] // k_mean.shape[1]
    scores = torch.einsum("nhd,bhd->nhb", qf, k_mean.repeat_interleave(group, 1))
    scores += 0.5 * torch.einsum("nhd,bhd->nhb", qf * qf, k_var.repeat_interleave(group, 1))
    nb = k_mean.shape[0]
    pos = torch.arange(n, device="cuda")
    admissible = torch.arange(nb, device="cuda")[None, :] * 64 <= pos[:, None]
    scores = scores.masked_fill(~admissible[:, None, :], float("-inf"))
    kk = min(topk, nb)
    ref = scores.topk(kk, dim=-1).indices

    # Compare per (t, h) row, honoring the kernel's count.
    for h in range(q.shape[1]):
        for t in range(0, n, 97):                     # sampled rows
            c = int(cnt[t, h])
            got = sorted(idx[t, h, :c].tolist())
            want = sorted(i for i in ref[t, h].tolist()
                          if torch.isfinite(scores[t, h, i]))
            assert got == want, (t, h, got[:5], want[:5])
