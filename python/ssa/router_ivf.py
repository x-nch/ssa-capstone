"""IVF router prototype: sub-linear block selection over block summaries.

Flat routing scores every block per query: O(nb * d). IVF clusters the block
means once (k-means), then each query probes only the ``nprobe`` nearest
clusters: O(nlist * d + nb_probed * d). This is the pragmatic router from the
jonsmirl/ssa measurements (faiss-ivf: 0.93-0.97 block agreement, runs where the
flat router OOMs).

Pure torch; runs on CPU or CUDA.
"""

from __future__ import annotations

import torch


def kmeans(x: torch.Tensor, nlist: int, iters: int = 12, seed: int = 0):
    """Cluster [m, d] rows into nlist centroids. Returns [nlist, d]."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(x.shape[0], generator=g)[:nlist]
    cent = x[perm].clone()
    for _ in range(iters):
        # assign
        dist = (x * x).sum(1, keepdim=True) - 2 * x @ cent.T + (cent * cent).sum(1)
        assign = dist.argmin(1)
        # update
        sums = torch.zeros_like(cent).index_add_(0, assign, x)
        counts = torch.zeros(nlist, device=x.device, dtype=x.dtype).index_add_(
            0, assign, torch.ones_like(assign, dtype=x.dtype))
        cent = sums / counts.clamp_min(1).unsqueeze(1)
    return cent


@torch.no_grad()
def ivf_select(q, k_mean, k_var, topk: int, nlist: int = 64, nprobe: int = 8,
               beta: float = 1.0):
    """Approximate top-k blocks per (query, head) via inverted lists.

    q [nq, hq, d]; k_mean/k_var [nb, hkv, d]. Returns indices [nq, hq, topk]
    and the candidate count actually scored.
    """
    nb, hkv, d = k_mean.shape
    hq = q.shape[1]
    g = hq // hkv
    mu = k_mean.repeat_interleave(g, 1)                 # [nb, hq, d]
    var = k_var.repeat_interleave(g, 1)

    # one inverted index per head (centroids over that head's block means)
    cents = torch.stack([kmeans(mu[:, h, :], nlist) for h in range(hq)], 1)
    # [nlist, hq, d]

    out = torch.empty(q.shape[0], hq, topk, device=q.device, dtype=torch.long)
    n_cand = 0
    for h in range(hq):
        # query -> nearest lists
        cdist = (q[:, h, :] * q[:, h, :]).sum(1, keepdim=True) \
            - 2 * q[:, h, :] @ cents[:, h, :].T + (cents[:, h] ** 2).sum(1)
        probe = cdist.topk(min(nprobe, cents.shape[0]), dim=-1, largest=False).indices  # [nq, nprobe]
        # block -> list assignment
        bdist = (mu[:, h, :] * mu[:, h, :]).sum(1, keepdim=True) \
            - 2 * mu[:, h, :] @ cents[:, h, :].T + (cents[:, h] ** 2).sum(1)
        assign = bdist.argmin(1)                                        # [nb]
        order = assign.argsort()                                       # blocks by list
        starts = torch.searchsorted(assign[order], torch.arange(cents.shape[0] + 1,
                                                               device=q.device))
        # score candidates per query (loop over queries keeps memory flat)
        for i in range(q.shape[0]):
            cand = torch.cat([order[starts[c]:starts[c + 1]] for c in probe[i]])
            if cand.numel() == 0:
                continue
            s = (q[i, h] @ mu[cand, h, :].T
                 + 0.5 * beta * ((q[i, h] * q[i, h]) @ var[cand, h, :].T))
            kk = min(topk, cand.numel())
            out[i, h, :kk] = cand[s.topk(kk).indices]
            n_cand += cand.numel()
    return out, n_cand / max(q.shape[0] * hq, 1)
