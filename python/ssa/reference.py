"""M1 golden reference: pool -> route -> causal mask -> exact softmax.

Target: match torch.nn.functional.scaled_dot_product_attention when
``topk >= n_blocks`` (dense-equivalence gate, PLAN.md section 6 M1).

Shapes: q [n, H_q, d], k/v [n, H_kv, d], GQA via h_kv = h_q // G.
Pooling uses pre-RoPE K (content geometry); attention uses whatever K/V it is
given (post-RoPE in the real pipeline).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def block_pool(k, v, block_size: int = 64):
    """Mean/variance of K and mean of V per block. Shapes: [n, H_kv, d].

    Population moments (1/B_c), matching the second-cumulant expansion in
    jonsmirl/ssa eq. (4.1) -- the exact second-order Taylor term.
    Returns dict with k_mean, k_var (diagonal covariance), v_mean [nb,H_kv,d]
    and block_len [nb].
    """
    n, h_kv, d = k.shape
    nb = math.ceil(n / block_size)
    pad = nb * block_size - n
    kp = F.pad(k, (0, 0, 0, 0, 0, pad))      # [nb*B, H_kv, d]
    vp = F.pad(v, (0, 0, 0, 0, 0, pad))
    kb = kp.view(nb, block_size, h_kv, d)
    vb = vp.view(nb, block_size, h_kv, d)
    block_len = torch.full((nb,), block_size, dtype=torch.long, device=k.device)
    if pad:
        block_len[-1] = block_size - pad
    bl = block_len.clamp_min(1).to(k.dtype).view(nb, 1, 1)
    k_mean = kb.sum(dim=1) / bl
    k_var = (kb * kb).sum(dim=1) / bl - k_mean * k_mean
    k_var = k_var.clamp_min(0)
    v_mean = vb.sum(dim=1) / bl
    return {"k_mean": k_mean, "k_var": k_var, "v_mean": v_mean,
            "block_len": block_len}


def route_scores(q, k_mean, k_var, beta: float = 1.0):
    """Second-cumulant score <q, mu> + (beta/2) q^T diag(var) q.

    q [n, H_q, d]; k_mean/k_var [nb, H_kv, d] -> scores [n, H_q, nb].
    """
    n, h_q, d = q.shape
    h_kv = k_mean.shape[1]
    g = h_q // h_kv
    mu = k_mean.repeat_interleave(g, dim=1)                # [nb, H_q, d]
    var = k_var.repeat_interleave(g, dim=1)
    mean_term = torch.einsum("nhd,bhd->nhb", q, mu)
    var_term = torch.einsum("nhd,bhd->nhb", q * q, var)
    return mean_term + 0.5 * beta * var_term


def select_blocks(scores, topk: int, window: int, block_size: int,
                  causal: bool = True):
    """Causal admissible set, top-k + local window, sorted and de-duplicated.

    scores [n, H_q, nb] -> block_idx [n, H_q, topk+local], block_cnt [n, H_q].
    Deterministic: ties broken by block id (stable sort).
    """
    n, h_q, nb = scores.shape
    device = scores.device
    max_sel = topk + window // block_size + 1
    block_idx = torch.zeros(n, h_q, max_sel, dtype=torch.long, device=device)
    block_cnt = torch.zeros(n, h_q, dtype=torch.long, device=device)
    t = torch.arange(n, device=device)
    for i in range(n):
        n_adm = (t[i].item() // block_size + 1) if causal else nb
        n_adm = min(n_adm, nb)
        kk = min(topk, n_adm)
        s = scores[i, :, :n_adm]                           # [H_q, n_adm]
        order = torch.argsort(-s, dim=-1, stable=True)     # ties -> lower id
        top = order[:, :kk]                               # [H_q, kk]
        # local blocks: c*B + B > i - W + 1, c*B <= i
        c_min = max(0, math.floor((i - window + 1 - block_size) / block_size) + 1)
        c_max = i // block_size if causal else nb - 1
        local = torch.arange(c_min, c_max + 1, device=device)
        sel = torch.cat([top, local.expand(h_q, -1)], dim=-1)
        sel, _ = torch.sort(sel, dim=-1)
        for h in range(h_q):
            uniq = torch.unique(sel[h])
            block_cnt[i, h] = uniq.numel()
            block_idx[i, h, :uniq.numel()] = uniq
    return block_idx, block_cnt


def sparse_attention(q, k, v, block_idx, block_cnt, scale, causal: bool = True,
                     window: int = 0, block_size: int = 64,
                     query_chunk: int = 512):
    """Exact softmax attention over the selected blocks (fp32/fp64).

    q [n, H_q, d], k/v [n, H_kv, d]; block_idx/block_cnt from select_blocks or
    the CUDA router (top-k only), or None for dense causal (dense-equivalence
    gate). With ``window > 0`` the local window is merged in, matching the
    kernel's selection assembly.
    """
    n_q, h_q, d = q.shape
    n_kv = k.shape[0]
    # Query row i sits at position q_offset + i: prefill passes one query per
    # token (offset 0), decode passes the last token only (offset n_kv - n_q).
    q_offset = n_kv - n_q
    h_kv = k.shape[1]
    g = h_q // h_kv
    out = torch.empty_like(q)
    tok = torch.arange(n_kv, device=q.device)
    token_block = tok // block_size
    nb = (n_kv + block_size - 1) // block_size
    k_rep = k.repeat_interleave(g, dim=1)
    v_rep = v.repeat_interleave(g, dim=1)
    for start in range(0, n_q, query_chunk):
        end = min(n_q, start + query_chunk)
        qi = q[start:end]                                  # [m, H_q, d]
        m = end - start
        t_vec = torch.arange(start + q_offset, end + q_offset, device=q.device)
        scores = torch.einsum("mhd,nhd->mhn", qi, k_rep) * scale
        mask = torch.zeros(m, h_q, n_kv, dtype=torch.bool, device=q.device)
        if causal:
            mask |= tok.view(1, 1, n_kv) > t_vec.view(m, 1, 1)  # future
        if block_idx is not None:
            max_sel = block_idx.shape[-1]
            c_max = (t_vec // block_size).clamp(max=nb - 1)
            if window > 0:
                c_min = ((t_vec - window + 1 - block_size)
                         .div(block_size, rounding_mode="floor") + 1).clamp(min=0)
            for h in range(h_q):
                allowed = torch.zeros(m, nb, dtype=torch.bool, device=q.device)
                sel_h = block_idx[start:end, h].long()
                cnt_h = block_cnt[start:end, h].long()
                rows = torch.arange(m, device=q.device)
                for slot in range(max_sel):
                    ok = slot < cnt_h
                    allowed[rows[ok], sel_h[ok, slot]] = True
                if window > 0:
                    for i in range(m):
                        allowed[i, c_min[i]:c_max[i] + 1] = True
                in_sel = allowed.gather(1, token_block.unsqueeze(0).expand(m, n_kv))
                mask[:, h, :] |= ~in_sel
        scores = scores.masked_fill(mask, float("-inf"))
        all_masked = scores.isinf().all(dim=-1, keepdim=True)
        scores = scores.masked_fill(all_masked, 0.0)
        idx = torch.softmax(scores, dim=-1)
        out[start:end] = torch.einsum("mhn,nhd->mhd", idx, v_rep)
    return out
