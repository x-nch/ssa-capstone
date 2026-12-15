"""SSA capstone research experiment 2: when does the second cumulant help?

  Q3' NIAH needle rank: one query-aligned outlier key in one block among
      noise keys; rank of that block under mean-only vs cumulant, over seeds
      and needle magnitudes. The variance term should be decisive while the
      mean shift is below block-mean noise.
  Q2' benign geometry: block-structured clusters (each block belongs to one
      cluster); mass captured vs oracle.
  Q5  router cost scaling vs attention cost at n = 16K..128K (CPU, node-b).
"""

from __future__ import annotations

import math
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "python")
from ssa.reference import block_pool, route_scores, select_blocks


def needle_rank(n=32768, d=64, B=64, mags=(1.0, 2.0, 3.0, 6.0), n_seeds=20,
                beta=1.0):
    """Rank of the needle block among all blocks, for one query."""
    nb = n // B
    out = {m: {"mean_only": [], "cumulant": []} for m in mags}
    for seed in range(n_seeds):
        torch.manual_seed(seed)
        k = 0.5 * torch.randn(n, 1, d)
        qvec = torch.randn(d)
        qvec /= qvec.norm()
        target = torch.randint(0, nb, (1,)).item()
        for m in mags:
            kk = k.clone()
            kk[target * B + 17, 0] = qvec * m
            pool = block_pool(kk, kk.clone(), B)
            q = qvec.view(1, 1, d)
            for name, b in (("mean_only", 0.0), ("cumulant", beta)):
                s = route_scores(q, pool["k_mean"], pool["k_var"], beta=b)[0, 0]
                order = torch.argsort(-s, stable=True)
                out[m][name].append((order == target).nonzero().item() / nb)
    return out


def benign_mass(n=16384, d=64, B=64, W=256, topk=32, n_blocks=256,
                n_clusters=64, noise=0.6, n_queries=24, betas=(0.0, 0.5, 1.0),
                seed=0):
    """Block-structured clusters: every block belongs to one cluster."""
    torch.manual_seed(seed)
    centers = torch.randn(n_clusters, d) * 2.0
    block_cluster = torch.randint(0, n_clusters, (n_blocks,))
    k = (centers[block_cluster].unsqueeze(1)
         + noise * torch.randn(n_blocks, B, d)).reshape(n, 1, d)
    qc = torch.randint(0, n_clusters, (n_queries,))
    q = centers[qc].view(-1, 1, d) + 0.1 * torch.randn(n_queries, 1, d)
    pool = block_pool(k, k.clone(), B)
    res = {}
    for beta in betas:
        s = route_scores(q, pool["k_mean"], pool["k_var"], beta=beta)  # [nq,1,nb]
        caps = []
        for i in range(n_queries):
            kk = min(topk, n_blocks)
            top = torch.topk(s[i, 0], kk).indices
            local = torch.arange(max(0, n_blocks - W // B), n_blocks)
            sel = torch.unique(torch.cat([top, local]))
            logits = q[i, 0] @ k[:, 0].T * d ** -0.5
            p = torch.softmax(logits, dim=-1)
            in_sel = torch.isin(torch.arange(n) // B, sel)
            caps.append(p[in_sel].sum().item())
        res[f"beta={beta}"] = sum(caps) / len(caps)
    # oracle by exact block LSE
    caps = []
    for i in range(n_queries):
        logits = q[i, 0] @ k[:, 0].T * d ** -0.5
        blse = torch.logsumexp(logits.view(n_blocks, B), dim=-1)
        top = torch.topk(blse, min(topk, n_blocks)).indices
        local = torch.arange(max(0, n_blocks - W // B), n_blocks)
        sel = torch.unique(torch.cat([top, local]))
        p = torch.softmax(logits, dim=-1)
        caps.append(p[torch.isin(torch.arange(n) // B, sel)].sum().item())
    res["oracle_lse_topk"] = sum(caps) / len(caps)
    return res


def router_cost(ns=(16384, 65536, 131072), hq=14, hkv=2, d=64, B=64, W=256,
                topk=32):
    """Time route_scores + select_blocks vs exact attention (one query row)."""
    rows = []
    for n in ns:
        torch.manual_seed(0)
        q = torch.randn(n, hq, d)
        k = torch.randn(n, hkv, d)
        v = torch.randn(n, hkv, d)
        pool = block_pool(k, v, B)
        t0 = time.time()
        s = route_scores(q, pool["k_mean"], pool["k_var"])
        t_route = time.time() - t0
        t0 = time.time()
        bidx, bcnt = select_blocks(s, topk, W, B)
        t_sel = time.time() - t0
        # exact attention cost proxy: one query row, all keys
        t0 = time.time()
        _ = torch.softmax(q[-1] @ k.repeat_interleave(hq // hkv, 1).transpose(0, 1).transpose(1, 2) * d ** -0.5, -1)
        t_attn1 = time.time() - t0
        rows.append((n, t_route, t_sel, t_attn1))
    return rows


if __name__ == "__main__":
    t0 = time.time()
    r = needle_rank()
    print("Q3' needle-block rank percentile (0 = best; median over 20 seeds)")
    print("     mag   mean_only   cumulant(beta=1)")
    for m, v in r.items():
        mo = sorted(v["mean_only"])[len(v["mean_only"]) // 2]
        cu = sorted(v["cumulant"])[len(v["cumulant"]) // 2]
        print(f"   {m:5.1f}   {mo:10.4f}   {cu:15.4f}")
    print(f"   ({time.time()-t0:.1f}s)")

    t0 = time.time()
    b = benign_mass()
    print("Q2' benign block-structured clusters (n=16K, B=64, k=32, W=256):")
    for kk, vv in b.items():
        print(f"   {kk:16s} {vv:.4f}")
    print(f"   ({time.time()-t0:.1f}s)")

    t0 = time.time()
    print("Q5 router cost scaling (Hq=14, Hkv=2, d=64, B=64):")
    print("        n   route(s)   select(s)   attn_1row(s)")
    for n, tr, ts, ta in router_cost():
        print(f"   {n:6d}   {tr:8.3f}   {ts:9.3f}   {ta:12.4f}")
    print(f"   ({time.time()-t0:.1f}s)")
