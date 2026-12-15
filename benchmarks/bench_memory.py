"""Analytic VRAM budget table (PLAN.md section 4). Runs without a GPU.

Usage: python benchmarks/bench_memory.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from ssa.config import MODEL_CONFIGS, estimate_vram_mib  # noqa: E402

LENGTHS = [32 * 1024, 128 * 1024, 256 * 1024, 512 * 1024, 1024 * 1024]


def main() -> None:
    for name, cfg in MODEL_CONFIGS.items():
        print(f"\n{name}  (H_q={cfg.n_q_heads}, H_kv={cfg.n_kv_heads}, "
              f"d={cfg.head_dim}, G={cfg.group_size})")
        header = f"{'component (MiB)':<18}" + "".join(
            f"{n // 1024:>9}K" for n in LENGTHS)
        print(header)
        rows = {}
        for n in LENGTHS:
            parts = estimate_vram_mib(cfg, n)
            for key in ("weights", "kv_cache", "block_pool", "routing_idx",
                        "activations", "overhead", "total"):
                rows.setdefault(key, []).append(parts[key])
        for key, vals in rows.items():
            print(f"{key:<18}" + "".join(f"{v:>10.0f}" for v in vals))


if __name__ == "__main__":
    main()
