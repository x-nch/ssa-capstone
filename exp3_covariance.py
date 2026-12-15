"""SSA capstone research experiment 3: covariance fidelity for routing.

The diagonal covariance sees a query-aligned outlier through sum(q_i^4) of
its energy (~3/(d+2) ~ 4.5% at d=64); the full covariance sees all of it.
Compare needle-block rank for diag / lowrank-r / full, B=64 and 128.
"""

from __future__ import annotations

import sys

import torch

sys.path.insert(0, "python")
from ssa.reference import block_pool


def score_variants(q, k_mean, k_var, k=None, B=64, beta=1.0, r=8):
    """diag / lowrank-r / full block scores for one (query, block) pool."""
    nb, hkv, d = k_mean.shape
    mean_term = torch.einsum("bd,d->b", k_mean[:, 0], q)   # [nb]
    out = {"mean_only": mean_term.clone(),
           "cumulant_diag": mean_term + 0.5 * beta * torch.einsum("bd,d->b", k_var[:, 0], q * q)}
    if k is not None:
        kb = k.view(nb, B, d)
        kc = kb - kb.mean(1, keepdim=True)
        cov = torch.einsum("nbd,nbe->nde", kc, kc) / B    # [nb, d, d]
        out["cumulant_full"] = mean_term + 0.5 * beta * (q @ cov @ q)
        # lowrank: top-r eigenvectors of each block covariance (batched)
        evals, evecs = torch.linalg.eigh(cov)               # ascending
        U = evecs[:, :, -r:]                               # [nb, d, r]
        proj = torch.einsum("bdr,d->br", U, q)
        out[f"cumulant_lowrank{r}"] = mean_term + 0.5 * beta * (proj * proj).sum(-1)
    return out


def needle_rank_variants(n=32768, d=64, B=64, mags=(2.0, 3.0, 6.0), n_seeds=20):
    nb = n // B
    names = ["mean_only", "cumulant_diag", "cumulant_lowrank8", "cumulant_full"]
    out = {m: {nm: [] for nm in names} for m in mags}
    for seed in range(n_seeds):
        torch.manual_seed(seed)
        qvec = torch.randn(d)
        qvec /= qvec.norm()
        k = 0.5 * torch.randn(n, 1, d)
        target = torch.randint(0, nb, (1,)).item()
        for m in mags:
            kk = k.clone()
            kk[target * B + 17, 0] = qvec * m
            pool = block_pool(kk, kk.clone(), B)
            sc = score_variants(qvec, pool["k_mean"], pool["k_var"], k=kk, B=B)
            for nm, s in sc.items():
                order = torch.argsort(-s, stable=True)
                out[m][nm].append((order == target).nonzero().item() / nb)
    return out, names


if __name__ == "__main__":
    for B in (64, 128):
        r, names = needle_rank_variants(B=B)
        print(f"needle rank percentile, median over 20 seeds (B={B}, nb={32768//B})")
        print("     mag  " + "  ".join(f"{nm:18s}" for nm in names))
        for m, v in r.items():
            med = [sorted(v[nm])[len(v[nm]) // 2] for nm in names]
            print(f"   {m:5.1f}  " + "  ".join(f"{x:18.4f}" for x in med))
