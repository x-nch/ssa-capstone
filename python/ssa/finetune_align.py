"""M4: lightweight attention-alignment fine-tuning (LoRA).

Implements the dual-alignment objective from arXiv:2511.20102 (the ICML 2026
SSA paper) on Qwen2.5-0.5B:

    L = CE + alpha * ( L_sparsity + L_commit )
    L_sparsity = SmoothL1(h_full,  sg(h_sparse))   # full learns to be sparser
    L_commit   = SmoothL1(h_sparse, sg(h_full))    # sparse stays anchored

h_full is the model's own causal attention output; h_sparse is the SSA
block-sparse counterpart computed inside a forward hook on each attention
module with this repo's CUDA kernels (pool -> route -> select -> sparse_attn).
Routing uses pre-RoPE Q/K; scoring uses post-RoPE Q/K (jonsmirl/ssa design).

Usage (on the sm_86 workstation, needs transformers + peft):
    python -m ssa.finetune_align --steps 200 --seq 8192 --topk 8
"""

from __future__ import annotations

import argparse
import math
import os
import time

import torch
import torch.nn.functional as F


def rope_cos_sin(seq: int, dim: int, device, dtype, theta: float = 1e6):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    pos = torch.arange(seq, device=device).float()
    freqs = torch.outer(pos, inv)                       # [seq, dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)             # [seq, dim]
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x, cos, sin):
    # x [seq, heads, dim]; half-split rotate_half convention (Qwen2)
    x1, x2 = x.chunk(2, dim=-1)
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos[:, None, :] + rot * sin[:, None, :]


class AlignState:
    def __init__(self):
        self.loss = None
        self.n = 0

    def add(self, value):
        self.loss = value if self.loss is None else self.loss + value
        self.n += 1


def make_hook(align: AlignState, ssa_ops, topk: int, window: int,
              hq: int, hkv: int, dh: int, block: int = 64):
    def hook(module, args, kwargs, output):
        x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        if x.shape[0] != 1 or not module.training:
            return
        h_full = output[0] if isinstance(output, tuple) else output
        seq = x.shape[1]
        if seq < 2048:
            return
        q_pre = module.q_proj(x)                       # [1, seq, Hq*d]
        k_pre = module.k_proj(x)
        v = module.v_proj(x)
        q_pre = q_pre.view(seq, hq, dh)
        k_pre = k_pre.view(seq, hkv, dh)
        v3 = v.view(seq, hkv, dh)

        cos, sin = rope_cos_sin(seq, dh, x.device, q_pre.dtype)
        q = apply_rope(q_pre, cos, sin)
        k = apply_rope(k_pre, cos, sin)

        # --- SSA: pool -> route -> select -> exact sparse attention ---
        k16 = k.half().contiguous()
        v16 = v3.half().contiguous()
        q_pre16 = q_pre.half().contiguous()
        q16 = q.half().contiguous()
        k_mean, k_var, _, _ = ssa_ops.block_pool(k16, v16, hkv)
        idx, cnt = ssa_ops.block_topk(q_pre16, k_mean, k_var, topk=topk,
                                     window=window)
        nb = (seq + block - 1) // block
        h_sparse = ssa_ops.sparse_attn(q16, k16.view(nb, block, hkv, dh),
                                      v16.view(nb, block, hkv, dh), idx, cnt,
                                      topk, window).float()
        h_sparse = h_sparse.view(1, seq, hq * dh)      # [1, seq, hidden]

        # --- bidirectional alignment (SmoothL1), reduced to a scalar ---
        ls = F.smooth_l1_loss(h_full, h_sparse.detach())
        lc = F.smooth_l1_loss(h_sparse, h_full.detach())
        align.add((ls + lc) * 0.1)

    return hook


def get_corpus(path: str, tokenizer, seq: int, device):
    text = open(path, encoding="utf-8", errors="ignore").read()
    ids = tokenizer(text, return_tensors="pt").input_ids[0]
    n = ids.numel() // (seq + 1)
    if n < 2:
        raise SystemExit(f"corpus too small for seq={seq}")
    chunks = ids[: n * (seq + 1)].view(n, seq + 1)
    split = max(1, n * 4 // 5)
    return (chunks[:split].to(device), chunks[split:].to(device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--corpus", default=None, help="utf-8 text file")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--out", default="artifacts/lora-align")
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ssa import ops

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.to(device)
    model.train()

    align = AlignState()
    hook = make_hook(align, ops, args.topk, args.window,
                     hq=model.config.num_attention_heads,
                     hkv=model.config.num_key_value_heads,
                     dh=model.config.hidden_size // model.config.num_attention_heads)
    handles = [layer.self_attn.register_forward_hook(hook, with_kwargs=True)
               for layer in model.base_model.model.model.layers]

    corpus = args.corpus
    if corpus is None:
        local = os.path.expanduser("~/data/tinyshakespeare.txt")
        corpus = local
    train, heldout = get_corpus(corpus, tok, args.seq, device)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                           lr=args.lr)
    model.eval()
    with torch.no_grad():
        hb = heldout[:2]
        base_loss = F.cross_entropy(
            model(hb[:, :-1]).logits.reshape(-1, model.config.vocab_size),
            hb[:, 1:].reshape(-1)).item()
    model.train()
    print(f"held-out loss before: {base_loss:.4f}")

    t0 = time.time()
    for step in range(args.steps):
        batch = train[torch.randint(0, train.shape[0], (1,)).item()]
        x, y = batch[:-1].unsqueeze(0), batch[1:].unsqueeze(0)
        align.loss = None
        align.n = 0
        out = model(x, labels=y)
        loss = out.loss + (align.loss if align.loss is not None
                           else torch.zeros((), device=device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        if step % 10 == 0:
            a = (align.loss.item() / max(align.n, 1)) if align.loss is not None else 0.0
            print(f"step {step:4d}  ce {out.loss.item():.4f}  align {a:.4f}  "
                  f"({time.time()-t0:.0f}s)", flush=True)

    model.eval()
    with torch.no_grad():
        hb = heldout[:2]
        after = F.cross_entropy(
            model(hb[:, :-1]).logits.reshape(-1, model.config.vocab_size),
            hb[:, 1:].reshape(-1)).item()
    print(f"held-out loss after:  {after:.4f}  (delta {after-base_loss:+.4f})")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save_pretrained(args.out)
    print(f"adapter saved to {args.out}")
    for h in handles:
        h.remove()


if __name__ == "__main__":
    main()
