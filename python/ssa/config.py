"""Model geometry and analytic VRAM accounting (mirrors PLAN.md section 4).

Pure Python: runs without torch/CUDA, so the budget table can be checked on any
machine.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

MIB = 1024 * 1024


@dataclass(frozen=True)
class ModelConfig:
    name: str
    n_layers: int
    hidden: int
    n_q_heads: int
    n_kv_heads: int
    head_dim: int
    mlp: int
    n_params: int
    rope_theta: float = 1_000_000.0

    @property
    def group_size(self) -> int:
        """Queries per KV head (GQA)."""
        assert self.n_q_heads % self.n_kv_heads == 0
        return self.n_q_heads // self.n_kv_heads

    @property
    def kv_bytes_per_token(self) -> int:
        """K and V, all layers, fp16."""
        return self.n_layers * 2 * self.n_kv_heads * self.head_dim * 2

    @property
    def weight_bytes_fp16(self) -> int:
        return self.n_params * 2


QWEN2_5_0_5B = ModelConfig(
    name="Qwen2.5-0.5B", n_layers=24, hidden=896, n_q_heads=14, n_kv_heads=2,
    head_dim=64, mlp=4864, n_params=494_032_768,
)
QWEN2_5_1_5B = ModelConfig(
    name="Qwen2.5-1.5B", n_layers=28, hidden=1536, n_q_heads=12, n_kv_heads=2,
    head_dim=128, mlp=8960, n_params=1_543_898_112,
)

MODEL_CONFIGS = {c.name: c for c in (QWEN2_5_0_5B, QWEN2_5_1_5B)}


def estimate_vram_mib(
    cfg: ModelConfig,
    n_tokens: int,
    topk: int = 32,
    window: int = 256,
    block: int = 64,
    pool: str = "diag",
    chunk: int = 8192,
) -> dict[str, float]:
    """Return component-wise VRAM use in MiB (PLAN.md 4.1/4.2)."""
    n_blocks = ceil(n_tokens / block)
    local_blocks = window // block + 1

    weights = cfg.weight_bytes_fp16
    kv = n_tokens * cfg.kv_bytes_per_token
    if pool == "diag":
        pool_bytes = n_blocks * cfg.n_kv_heads * (3 * cfg.head_dim * 4)
    elif pool == "full":
        pool_bytes = n_blocks * cfg.n_kv_heads * (cfg.head_dim**2 * 4)
    else:
        raise ValueError(f"unknown pool mode: {pool}")
    # uint16 block ids for the routed blocks (local blocks are implicit).
    idx = n_tokens * cfg.n_q_heads * topk * 2

    # Chunked prefill bounds activations by `chunk`, not by `n_tokens`.
    act = (
        chunk * cfg.hidden * 2 * 3          # x, q, attn-out
        + chunk * cfg.n_kv_heads * cfg.head_dim * 2 * 2  # k, v
        + chunk * cfg.mlp * 2 * 2           # mlp gate + up
    )
    overhead = 50 * MIB

    parts = {
        "weights": weights / MIB,
        "kv_cache": kv / MIB,
        "block_pool": pool_bytes / MIB,
        "routing_idx": idx / MIB,
        "activations": act / MIB,
        "overhead": overhead / MIB,
    }
    parts["total"] = sum(parts.values())
    parts["selected_keys"] = (topk + local_blocks) * block
    parts["selected_frac"] = (topk + local_blocks) / n_blocks
    return parts
