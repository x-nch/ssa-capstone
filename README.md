# SSA Capstone

From-scratch CUDA implementation of content-routed block-sparse attention
(SubQ-style SSA contract), targeting an RTX 3090 (sm_86).

- **Blueprint:** [PLAN.md](PLAN.md) — memory budgets, kernel specs, milestones.
- **Models:** Qwen2.5-0.5B (primary), Qwen2.5-1.5B (secondary), GQA, fp16/bf16.
- **Design:** B=64 KV blocks, W=256 local window, top-k routed blocks per query,
  exact online softmax over the selected set.

## Build (on the sm_86 workstation)

```bash
pip install -e .          # builds ssa._C with -gencode arch=compute_86,code=sm_86
```

## Layout

```
csrc/        CUDA kernels + pybind11 bindings
python/ssa/  reference implementation, YaRN RoPE, config/VRAM accounting
tests/       correctness gates (dense-equivalence, top-k exactness)
benchmarks/  latency, memory, NIAH, ncu profiling
```

## Status

M1 done: reference + YaRN implemented, dense-equivalence gate passes (fp32 4.8e-7, fp64 1.5e-15 vs SDPA at 4K). M2 (scalar CUDA kernels) next.
