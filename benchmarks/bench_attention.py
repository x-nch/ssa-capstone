"""M5: latency & VRAM scaling of sparse attention vs PyTorch SDPA.

Usage: python benchmarks/bench_attention.py --model Qwen2.5-0.5B \
           --lengths 32768,131072,262144,524288 --topk 32
"""

import argparse


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen2.5-0.5B")
    p.add_argument("--lengths", default="32768,131072,262144,524288")
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--window", type=int, default=256)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=5)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # TODO(M5): build the block-major KV cache, run ssa.sparse_attn and SDPA,
    # record wall time and torch.cuda.max_memory_allocated, then emit a
    # markdown table and a log-log slope.
    raise SystemExit(f"M5 not implemented yet (args: {args})")


if __name__ == "__main__":
    main()
