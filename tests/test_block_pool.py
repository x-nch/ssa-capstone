"""M2 acceptance: block pooling matches the M1 reference."""

import pytest
import torch

from conftest import requires_cuda, requires_ext

pytestmark = [requires_cuda, requires_ext]


@pytest.mark.parametrize("n", [1024, 4096, 16384])
def test_block_pool_matches_reference(n):
    from ssa.ops import block_pool
    from ssa.reference import block_pool as ref_pool

    torch.manual_seed(0)
    k = torch.randn(n, 2, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(n, 2, 64, device="cuda", dtype=torch.float16)

    k_mean, k_var, v_mean, block_len = block_pool(k, v, 2)
    ref = ref_pool(k, v, 64)
    rk_mean, rk_var, rv_mean = ref["k_mean"], ref["k_var"], ref["v_mean"]

    torch.testing.assert_close(k_mean, rk_mean.float(), atol=2e-3, rtol=0)
    torch.testing.assert_close(k_var, rk_var.float(), atol=5e-3, rtol=0)
    torch.testing.assert_close(v_mean, rv_mean.float(), atol=2e-3, rtol=0)
    assert int(block_len.sum()) == n
