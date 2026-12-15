#!/usr/bin/env bash
# M5: Nsight Compute profiling of the sparse attention kernel.
# Usage: ./benchmarks/ncu_profile.sh [n_tokens]
set -euo pipefail

N="${1:-131072}"
OUT="${OUT:-ncu_sparse_attn_${N}}"

ncu --target-processes all \
    --kernel-name regex:sparse_flash_attn_kernel \
    --launch-skip 2 --launch-count 1 \
    --set full \
    --section MemoryWorkloadAnalysis \
    --section ComputeWorkloadAnalysis \
    --section Occupancy \
    --import-source yes \
    -o "${OUT}" \
    python benchmarks/bench_attention.py --lengths "${N}"

echo "wrote ${OUT}.ncu-rep"
echo "open with: ncu-ui ${OUT}.ncu-rep"
