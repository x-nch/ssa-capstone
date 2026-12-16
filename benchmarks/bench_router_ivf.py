"""IVF router vs flat router: recall@k, candidates scored, wall time.

    python benchmarks/bench_router_ivf.py --nb 8192 --nq 256
"""

from __future__ import annotations

import argparse
import time

import torch

from ssa.router_ivf import ivf_select


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", type=int, nargs="+", default=[2048, 4096, 8192])
    ap.add_argument("--nq", type=int, default=256)
    ap.add_argument("--hq", type=int, default=14)
    ap.add_argument("--hkv", type=int, default=2)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--nlist", type=int, default=64)
    ap.add_argument("--nprobes", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--geometry", choices=["clustered", "random"], default="clustered")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    for nb in args.nb:
        torch.manual_seed(0)
        if args.geometry == "clustered":
            centers = torch.randn(32, args.hkv, args.d, device=dev) * 2
            k_mean = centers[torch.randint(0, 32, (nb,), device=dev)]
            k_mean = k_mean + 0.5 * torch.randn(nb, args.hkv, args.d, device=dev)
            q = centers[torch.randint(0, 32, (args.nq,), device=dev)]
            q = q[:, :1].expand(args.nq, args.hq, args.d) + 0.1 * torch.randn(
                args.nq, args.hq, args.d, device=dev)
        else:
            k_mean = torch.randn(nb, args.hkv, args.d, device=dev)
            q = torch.randn(args.nq, args.hq, args.d, device=dev)
        k_var = torch.rand(nb, args.hkv, args.d, device=dev) + 1e-3

        g = args.hq // args.hkv
        mu = k_mean.repeat_interleave(g, 1)
        var = k_var.repeat_interleave(g, 1)
        true = (torch.einsum("nhd,bhd->nhb", q, mu)
                + 0.5 * torch.einsum("nhd,bhd->nhb", q * q, var)
                ).topk(args.topk, dim=-1).indices

        for nprobe in args.nprobes:
            t0 = time.time()
            idx, cand = ivf_select(q, k_mean, k_var, args.topk,
                                   nlist=args.nlist, nprobe=nprobe)
            dt = time.time() - t0
            recall = (idx.unsqueeze(-1) == true.unsqueeze(-2)).any(-2).float().mean().item()
            print(f"nb={nb:5d} {args.geometry:9s} nprobe={nprobe:2d}  "
                  f"recall={recall:.3f}  cand/query={cand:7.1f}  {dt*1e3:7.1f} ms")


if __name__ == "__main__":
    main()
