# Results - measured on RTX 3090 (sm_86), 2026-12-15/16

Build note: node-b's system torch is cu130 against a CUDA 12.0 toolkit, which
torch rejects. Built and tested inside the `comfy` venv (torch 2.11 cu128) with
`CC=gcc-12 CXX=g++-12`: `python setup.py build_ext --inplace`.

## Correctness (28 tests)

| Suite | Result |
|---|---|
| M1 reference: dense-equivalence fp32 / fp64, YaRN identity | pass (4.8e-7 / 1.5e-15 vs SDPA @ 4K) |
| M2 naive kernels: pool, top-k exactness, sparse attn vs reference, dense gate | pass |
| M3 decode: split-K 1/4/8 vs reference | pass |

## Kernel latency vs dense flash SDPA (`bench_attention.py`)

Qwen2.5-0.5B geometry (Hq=14, Hkv=2, d=64), k=32, W=256:

| n | selected | sparse | dense flash | speedup | router (chunked GEMM+topk) |
|---|---|---|---|---|---|
| 32K | 7.2% | 105 ms | 30 ms | 0.29x | 20 ms |
| 128K | 1.8% | 717 ms | 483 ms | 0.67x | 199 ms |
| 256K | 0.9% | 1.8 s | 2.0 s | 1.08x | 709 ms |

The M3 target (>=8x dense at 128K) is **not met** by the SIMT kernel: the
analytic work ratio at 128K is ~55x, so the kernel realizes ~1% of the floor.
ncu (`SpeedOfLight`): memory throughput 85.7%, SM throughput 57.6%, achieved
occupancy 78%, 76 registers/thread (d=64), 0 spills. It is memory-pipe bound;
the `mma.sync` tensor-core path is the remaining lever.

## M4 alignment fine-tune (`finetune_align.py`, Qwen2.5-0.5B, LoRA r=16)

Dual alignment (SmoothL1 both directions, alpha=0.1) with the SSA sparse
counterpart (k=8, W=256) computed in attention hooks; tinyshakespeare corpus,
seq 4096.

| run | held-out LM loss |
|---|---|
| baseline | 3.578 |
| 40 steps, lr 1e-4 | 5.188 (+1.61) |
| 200 steps, lr 2e-5 | 5.563 (+1.98) |
| 60 steps, lr 5e-6 | 3.578 (0.00) |

The pipeline runs end-to-end; alignment loss did not measurably drop at these
budgets and the higher LRs overfit. A real M4 needs a long-context corpus,
a scheduled sweep, and the NIAH@128K gate from PLAN.md.

Full sweep (seq 4096, k=8, LoRA r=16):

| lr | steps | held-out delta |
|---|---|---|
| 1e-4 | 40 | +1.61 |
| 2e-5 | 200 | +1.98 |
| 1e-5 | 100 | +0.55 |
| 5e-6 | 60 | 0.00 |

No setting shows a measurable alignment gain (align loss stays 0.017-0.019);
lower LRs stop learning, higher LRs overfit. The NIAH@128K gate is not measured.

## IVF router prototype (`bench_router_ivf.py`, clustered block means)

| nb | nprobe | recall@32 | candidates/query |
|---|---|---|---|
| 4096 | 4 | 0.68 | 458 |
| 4096 | 8 | 0.86 | 781 |
| 8192 | 4 | 0.84 | 496 |
| 8192 | 8 | 0.94 | 1193 |

At nprobe=8 the router scores 4-7x fewer candidates at 0.86-0.94 recall,
reproducing the jonsmirl/ssa measurement (0.93-0.97 agreement) that IVF is the
practical sub-linear router. The prototype is a Python loop: candidate count is
the meaningful metric, not its wall-clock.
