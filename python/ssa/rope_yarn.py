"""M1: YaRN RoPE extension (32K native -> 256K / 512K / 1M)."""

from __future__ import annotations

import math


def yarn_find_correction_dim(num_rotations: float, dim: int, base: float,
                             max_position: int) -> float:
    """Dimension index at which `num_rotations` fit in the native context."""
    return (dim * math.log(max_position / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base))


def yarn_inv_freq(dim: int, base: float, factor: float,
                  beta_fast: float = 32.0, beta_slow: float = 1.0,
                  max_position: int = 32768):
    """NTK-by-parts interpolation of the RoPE frequencies (PLAN.md M1).

    Returns [dim/2] frequencies for the half-split rotation.
    """
    import torch

    half = dim // 2
    i = torch.arange(half, dtype=torch.float64)
    inv = base ** (-2.0 * i / dim)
    if factor == 1.0:
        return inv
    lo = yarn_find_correction_dim(beta_fast, dim, base, max_position)
    hi = yarn_find_correction_dim(beta_slow, dim, base, max_position)
    lo, hi = max(lo, 0.0), min(hi, dim - 1)
    ramp = ((i - lo) / max(hi - lo, 1e-9)).clamp(0, 1)
    return inv * (1 - ramp + ramp / factor)


def yarn_mscale(factor: float) -> float:
    """Magnitude scaling: 0.1 * ln(factor) + 1."""
    return 0.1 * math.log(factor) + 1.0


def apply_rotary(x, cos, sin):
    """Half-split rotation: out = x*cos + rotate_half(x)*sin.

    x [..., d]; cos/sin either [..., d] or [..., d/2] (duplicated).
    """
    if cos.shape[-1] * 2 == x.shape[-1]:
        import torch
        cos = torch.cat([cos, cos], dim=-1)     # HF half-split convention
        sin = torch.cat([sin, sin], dim=-1)
    x1, x2 = x.chunk(2, dim=-1)
    rot = torch_cat_neg(x2, x1)
    return x * cos + rot * sin


def torch_cat_neg(a, b):
    import torch
    return torch.cat([-a, b], dim=-1)
