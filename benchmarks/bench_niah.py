"""M5: Needle-In-A-Haystack retrieval over the sparse-attention path.

Usage: python benchmarks/bench_niah.py --model Qwen2.5-0.5B \
           --length 262144 --depths 0,25,50,75,100 --topk 32
"""

import argparse


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen2.5-0.5B")
    p.add_argument("--length", type=int, default=262144)
    p.add_argument("--depths", default="0,25,50,75,100")
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--needles", type=int, default=1)
    p.add_argument("--yarn-factor", type=float, default=8.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # TODO(M5): build a haystack from WikiText, insert random needles at the
    # requested depths, run the model with SSA attention, score exact match.
    raise SystemExit(f"M5 not implemented yet (args: {args})")


if __name__ == "__main__":
    main()
