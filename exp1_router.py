"""SSA capstone research experiment 1: dense-equivalence + router quality.

Runs on CPU with torch. Design questions:
  Q1 (gate): does pool->route->select->exact-softmax reproduce dense causal
     SDPA when topk >= n_blocks?  (PLAN.md M1 acceptance a)
  Q2 (router): does the second-cumulant score (beta=1) beat plain block-mean
     routing in captured attention mass, on clustered synthetic keys?
  Q3 (outlier): does the variance term recover a block holding a single
     query-aligned outlier among noise?  (jonsmirl/ssa section 5.2 claim)
  Q4 (block size): B=64 vs B=128 at fixed selected-key budget.
"""

from __future__ import annotations

import math
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "python")
from ssa.reference import block_pool, route_scores, select_blocks, sparse_attention


def dense_causal(q, k, v, scale):
    hq, hkv = q.shape[1], k.shape[1]
    g = hq // hkv
    return F.scaled_dot_product_attention(
        q.transpose(0, 1), k.repeat_interleave(g, 1).transpose(0, 1),
        v.repeat_interleave(g, 1).transpose(0, 1), is_causal=True,
        scale=scale).transpose(0, 1)


def q1_dense_equivalence(dtype, n=4096, hq=14, hkv=2, d=64, B=64, W=256):
    torch.manual_seed(0)
    q, k, v = (torch.randn(n, h, d, dtype=dtype)
               for h in (hq, hkv, hkv))
    scale = d ** -0.5
    nb = math.ceil(n / B)
    pool = block_pool(k, v, B)
    scores = route_scores(q, pool["k_mean"], pool["k_var"])
    bidx, bcnt = select_blocks(scores, topk=nb, window=W, block_size=B)
    out = sparse_attention(q, k, v, bidx, bcnt, scale)
    ref = dense_causal(q, k, v, scale)
    err = (out - ref).abs().max().item()
    return err


def q2_router_quality(n=16384, d=64, hq=2, hkv=1, B=64, W=256, topk=32,
                      n_clusters=64, noise=0.35, n_queries=32, seed=0):
    """Clustered keys; measure fraction of attention mass captured."""
    torch.manual_seed(seed)
    centers = torch.randn(n_clusters, d) * 2.0
    # assign each block a mix of clusters so blocks are heterogeneous
    key_cluster = torch.randint(0, n_clusters, (n,))
    k = centers[key_cluster].unsqueeze(1) + noise * torch.randn(n, hkv, d)
    v = torch.randn(n, hkv, d)
    qc = torch.randint(0, n_clusters, (n_queries,))
    q = centers[qc].view(-1, 1, d).expand(-1, hq, d) + 0.1 * torch.randn(n_queries, hq, d)
    # place queries at positions spread over the sequence (causal: need pos > keys)
    pos = torch.linspace(n // 2, n - 1, n_queries).long()

    pool = block_pool(k, v, B)
    res = {}
    for name, beta in (("mean_only", 0.0), ("cumulant_diag", 1.0)):
        scores = route_scores(q, pool["k_mean"], pool["k_var"], beta=beta)
        # causal scores at query positions: limit admissible blocks
        mass_cap, mass_tot, recall = [], [], []
        for i in range(n_queries):
            t = pos[i].item()
            n_adm = t // B + 1
            s = scores[i, :, :n_adm]
            kk = min(topk, n_adm)
            top = torch.topk(s, kk, dim=-1).indices
            c_min = max(0, math.floor((t - W + 1 - B) / B) + 1)
            local = torch.arange(c_min, t // B + 1)
            sel = torch.unique(torch.cat([top, local.expand(hq, -1)], dim=-1), dim=-1)
            # exact attention weights for this query vs all causal keys
            logits = torch.einsum('hd,nhd->hn', q[i], k[: t + 1].repeat_interleave(hq // hkv, 1)) * d ** -0.5
            p = torch.softmax(logits, dim=-1)          # [hq, t+1]
            tok_block = torch.arange(t + 1) // B
            cap = torch.zeros(hq)
            for h in range(hq):
                in_sel = torch.isin(tok_block, sel[h])
                cap[h] = p[h][in_sel].sum()
            mass_cap.append(cap.min().item())
        res[name] = sum(mass_cap) / len(mass_cap)
    # oracle: top-k by exact block log-sum-exp
    mass_oracle = []
    for i in range(n_queries):
        t = pos[i].item()
        n_adm = t // B + 1
        kk = min(topk, n_adm)
        logits = torch.einsum('hd,nhd->hn', q[i], k[: t + 1].repeat_interleave(hq // hkv, 1)) * d ** -0.5
        best = 1e9
        for h in range(hq):
            pad = n_adm * B - (t + 1)
            lh = F.pad(logits[h], (0, pad), value=float('-inf')).view(n_adm, B)
            blse = torch.logsumexp(lh, dim=-1)
            top = torch.topk(blse, kk).indices
            p = torch.softmax(logits[h], dim=-1)
            cap = p[torch.isin(torch.arange(t + 1) // B, top)].sum()
            best = min(best, cap.item())
        mass_oracle.append(best)
    res["oracle_lse_topk"] = sum(mass_oracle) / len(mass_oracle)
    return res


def q3_outlier(n=8192, d=64, hkv=1, B=64, W=256, topk=8, seed=0):
    """One block hides a single query-aligned outlier among noise keys."""
    torch.manual_seed(seed)
    k = 0.5 * torch.randn(n, hkv, d)
    nb = n // B
    target_block = nb // 2
    qvec = torch.randn(1, d)
    qvec = qvec / qvec.norm()
    needle = qvec * 6.0
    k[target_block * B + 17, 0] = needle[0]
    q = qvec.view(1, 1, d)
    pool = block_pool(k, k.clone(), B)
    ranks = {}
    for name, beta in (("mean_only", 0.0), ("cumulant_diag", 1.0)):
        s = route_scores(q, pool["k_mean"], pool["k_var"], beta=beta)[0, 0]
        order = torch.argsort(-s, stable=True)
        rank = (order == target_block).nonzero().item()
        ranks[name] = rank            # 0-based rank of needle block
    ranks["topk"] = topk
    return ranks


def q4_block_size(n=16384, d=64, hkv=1, B_list=(64, 128), topk=32, W=256, seed=1):
    out = {}
    for B in B_list:
        r = q2_router_quality(n=n, d=d, hq=2, hkv=hkv, B=B, W=W,
                              topk=topk, seed=seed, n_queries=16)
        out[B] = r
    return out


if __name__ == "__main__":
    t0 = time.time()
    for dt, name in ((torch.float32, "fp32"), (torch.float64, "fp64")):
        err = q1_dense_equivalence(dt)
        print(f"Q1 dense-equivalence ({name}, n=4096, GQA 14:2): max abs err = {err:.3e}")
    print(f"   ({time.time()-t0:.1f}s)")

    t0 = time.time()
    r = q2_router_quality()
    print("Q2 mass captured (clustered keys, n=16K, B=64, k=32, W=256):")
    for kk, vv in r.items():
        print(f"   {kk:16s} {vv:.4f}")
    print(f"   ({time.time()-t0:.1f}s)")

    t0 = time.time()
    o = q3_outlier()
    print(f"Q3 needle-block rank (topk={o['topk']}): "
          f"mean_only={o['mean_only']}  cumulant_diag={o['cumulant_diag']}")
    print(f"   ({time.time()-t0:.1f}s)")

    t0 = time.time()
    b = q4_block_size()
    print("Q4 block size (k=32 fixed, W=256):")
    for B, rr in b.items():
        print(f"   B={B:3d}  mean_only={rr['mean_only']:.4f}  "
              f"cumulant={rr['cumulant_diag']:.4f}  oracle={rr['oracle_lse_topk']:.4f}")
    print(f"   ({time.time()-t0:.1f}s)")
