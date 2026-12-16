"""IVF router invariants: probing every list is exact top-k."""

import pytest
import torch

from ssa.router_ivf import ivf_select


@pytest.mark.parametrize("nb", [512, 1024])
def test_ivf_exact_when_probing_all_lists(nb):
    torch.manual_seed(0)
    nq, hq, hkv, d, topk, nlist = 8, 4, 2, 32, 8, 16
    k_mean = torch.randn(nb, hkv, d)
    k_var = torch.rand(nb, hkv, d) + 1e-3
    q = torch.randn(nq, hq, d)

    idx, _ = ivf_select(q, k_mean, k_var, topk, nlist=nlist, nprobe=nlist)

    g = hq // hkv
    mu = k_mean.repeat_interleave(g, 1)
    var = k_var.repeat_interleave(g, 1)
    true = (torch.einsum("nhd,bhd->nhb", q, mu)
            + 0.5 * torch.einsum("nhd,bhd->nhb", q * q, var)).topk(topk, -1).indices
    assert torch.equal(idx.sort(-1).values, true.sort(-1).values)
