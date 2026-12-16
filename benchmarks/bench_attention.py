"""Attention latency and VRAM vs dense SDPA across context length.

Usage (on the sm_86 workstation):
    python benchmarks/bench_attention.py [--ns 32768 131072 262144] [--k 32]

Measures:
  - sparse prefill kernel (ssa.sparse_attn) vs dense flash SDPA (fp16)
  - router cost (score GEMM + top-k, chunked) for the same shape
  - the selected-key fraction kappa / n
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from ssa.config import QWEN2_5_0_5B as CFG
from ssa.ops import sparse_attn


def time_ms(fn, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def dense_sdpa(q, k, v, g):
    q4 = q.transpose(0, 1).unsqueeze(0)
    k4 = k.repeat_interleave(g, 1).transpose(0, 1).unsqueeze(0)
    v4 = v.repeat_interleave(g, 1).transpose(0, 1).unsqueeze(0)
    return F.scaled_dot_product_attention(q4, k4, v4, is_causal=True)


def router_ms(q, k_mean, k_var, topk, chunk=1024):
    g = q.shape[1] // k_mean.shape[1]
    mu = k_mean.repeat_interleave(g, 1)
    var = k_var.repeat_interleave(g, 1)

    def run():
        # chunked: the full [n, Hq, nb] score tensor does not fit in VRAM
        for s in range(0, q.shape[0], chunk):
            qc = q[s:s + chunk]
            torch.topk(torch.einsum("mhd,bhd->mhb", qc, mu)
                       + 0.5 * torch.einsum("mhd,bhd->mhb", qc * qc, var),
                       topk, dim=-1)

    return time_ms(run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=int, nargs="+", default=[32768, 131072, 262144])
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()

    cfg = CFG
    hq, hkv, d, B = cfg.n_q_heads, cfg.n_kv_heads, cfg.head_dim, 64
    g = hq // hkv
    dev = "cuda"
    print(f"{cfg.name}: Hq={hq} Hkv={hkv} d={d} B={B} k={args.k} W={args.window}")
    print(f"{'n':>8} {'sel%':>7} {'sparse ms':>10} {'dense ms':>10} {'speedup':>8} {'router ms':>10}")

    for n in args.ns:
        torch.manual_seed(0)
        q = torch.randn(n, hq, d, device=dev, dtype=torch.float16)
        k = torch.randn(n, hkv, d, device=dev, dtype=torch.float16)
        v = torch.randn(n, hkv, d, device=dev, dtype=torch.float16)
        kc = k.view(-1, B, hkv, d)
        vc = v.view(-1, B, hkv, d)
        nb = n // B
        pos_blocks = (torch.arange(n, device=dev) // B + 1)
        rnd = torch.rand(n, hq, args.k, device=dev)
        idx = (rnd * pos_blocks.view(-1, 1, 1)).long().clamp(max=nb - 1).to(torch.uint16)
        cnt = torch.full((n, hq), args.k, device=dev, dtype=torch.uint16)

        t_sparse = time_ms(lambda: sparse_attn(q, kc, vc, idx, cnt, args.k, args.window),
                           args.iters)
        t_dense = time_ms(lambda: dense_sdpa(q, k, v, g), max(3, args.iters // 2))
        pool = torch.stack([k.view(nb, B, hkv, d).mean(1),
                            k.view(nb, B, hkv, d).var(1)], 0)
        t_router = router_ms(q, pool[0], pool[1], args.k)
        sel = (args.k + args.window // B + 1) / nb
        print(f"{n:>8} {sel*100:>6.2f}% {t_sparse:>10.2f} {t_dense:>10.2f} "
              f"{t_dense/t_sparse:>7.2f}x {t_router:>10.2f}")


if __name__ == "__main__":
    main()
