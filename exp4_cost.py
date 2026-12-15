"""SSA capstone research experiment 4 (GPU): router vs attention cost.

Measures, at n = 32K..512K on the sm_86 GPU:
  - router score GEMM (chunked, Hq=14, Hkv=2, B=64, diag pool) + top-k
  - dense causal SDPA attention (fp16, same heads)
The ratio tells when the O(n^2/B) router overtakes the O(n*kappa) attention:
crossover n* ~ kappa / ratio_frac.
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

dev = "cuda" if torch.cuda.is_available() else "cpu"
hq, hkv, d, B, topk = 14, 2, 64, 64, 32
g = hq // hkv


def sync():
    if dev == "cuda":
        torch.cuda.synchronize()


def bench_router(n, chunk=1024):
    q = torch.randn(n, hq, d, device=dev)
    k_mean = torch.randn(n // B, hkv, d, device=dev)
    k_var = torch.rand(n // B, hkv, d, device=dev) * 0.5
    mu = k_mean.repeat_interleave(g, 1)
    var = k_var.repeat_interleave(g, 1)
    sync()
    t0 = time.time()
    for start in range(0, n, chunk):
        qc = q[start:start + chunk]
        s = torch.einsum("mhd,bhd->mhb", qc, mu)
        s += 0.5 * torch.einsum("mhd,bhd->mhb", qc * qc, var)
        _ = torch.topk(s, topk, dim=-1).indices
    sync()
    return time.time() - t0


def bench_dense_attn(n):
    q = torch.randn(n, hq, d, device=dev, dtype=torch.float16)
    k = torch.randn(n, hkv, d, device=dev, dtype=torch.float16)
    v = torch.randn(n, hkv, d, device=dev, dtype=torch.float16)
    kr = k.repeat_interleave(g, 1).transpose(0, 1).unsqueeze(0)
    vr = v.repeat_interleave(g, 1).transpose(0, 1).unsqueeze(0)
    qt = q.transpose(0, 1).unsqueeze(0)
    sync()
    t0 = time.time()
    F.scaled_dot_product_attention(qt, kr, vr, is_causal=True)
    sync()
    return time.time() - t0


if __name__ == "__main__":
    print(f"device={dev} hq={hq} hkv={hkv} d={d} B={B} k={topk}")
    print("        n    router(s)   dense_attn(s)   router/dense")
    for n in (32768, 131072, 524288):
        try:
            tr = bench_router(n)
            ta = bench_dense_attn(n)
            print(f"   {n:6d}   {tr:9.4f}   {ta:11.4f}   {tr/ta:10.3f}")
        except RuntimeError as e:
            print(f"   {n:6d}   failed: {str(e)[:80]}")
