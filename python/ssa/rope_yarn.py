"""M1: YaRN RoPE extension (32K native -> 256K / 512K / 1M)."""

from __future__ import annotations


def yarn_inv_freq(dim: int, base: float, factor: float,
                  beta_fast: float = 32.0, beta_slow: float = 1.0):
    """NTK-by-parts interpolation of the RoPE frequencies (PLAN.md M1)."""
    raise NotImplementedError("M1: implement YaRN inverse frequencies")


def yarn_mscale(factor: float) -> float:
    """Magnitude scaling: 0.1 * ln(factor) + 1."""
    return 0.1 * __import__("math").log(factor) + 1.0


def apply_rotary(x, cos, sin):
    """Rotate half-split pairs: (x_even, x_odd) -> complex multiply."""
    raise NotImplementedError("M1: implement the rotary application")
