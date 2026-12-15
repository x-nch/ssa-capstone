"""M1 acceptance: reference == SDPA, and YaRN RoPE correctness."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.xfail(reason="M1 not implemented yet", strict=False)


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 1e-5), (torch.float64, 1e-9)])
def test_reference_is_dense_equivalent(dtype, atol):
    from ssa.reference import sparse_attention

    torch.manual_seed(0)
    n, h, d = 1024, 4, 64
    q, k, v = (torch.randn(n, h, d, dtype=dtype) for _ in range(3))
    # topk >= n_blocks -> every admissible block selected -> dense causal.
    out = sparse_attention(q, k, v, block_idx=None, block_cnt=None,
                           scale=d**-0.5, causal=True)
    ref = F.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), is_causal=True
    ).transpose(0, 1)
    torch.testing.assert_close(out, ref, atol=atol, rtol=0)


def test_yarn_identity_at_factor_one():
    from ssa.rope_yarn import yarn_inv_freq

    base = torch.arange(0, 64, 2, dtype=torch.float64)
    native = 1.0 / (1e6 ** (base / 64))
    torch.testing.assert_close(yarn_inv_freq(64, 1e6, 1.0), native)
