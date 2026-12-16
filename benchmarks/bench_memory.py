"""Analytic VRAM budget vs measured KV-cache allocation (PLAN.md section 4)."""

from __future__ import annotations

import torch

from ssa.config import MODEL_CONFIGS, estimate_vram_mib


def main():
    if not torch.cuda.is_available():
        raise SystemExit("needs CUDA")
    print(f"{'model':>14} {'n':>8} {'analytic MiB':>13} {'measured MiB':>13}")
    for name, cfg in MODEL_CONFIGS.items():
        for n in (32768, 131072):
            est = estimate_vram_mib(cfg, n)
            kv = torch.empty(n * cfg.kv_bytes_per_token, dtype=torch.uint8,
                             device="cuda")
            measured = torch.cuda.memory_allocated() / (1024 * 1024)
            del kv
            torch.cuda.empty_cache()
            print(f"{name:>14} {n:>8} {est['kv_cache']:>13.0f} {measured:>13.0f}")


if __name__ == "__main__":
    main()
