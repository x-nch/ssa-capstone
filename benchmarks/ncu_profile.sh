#!/usr/bin/env bash
# Profile the SSA kernels on the sm_86 workstation.
# ncu needs GPU counter permissions: sudo, or NVreg_RestrictProfilingToAdminUsers=0.
set -euo pipefail
NCU="${NCU:-ncu}"
SUDO="${SUDO:-sudo}"
PY="${PY:-python3}"
"$SUDO" env PYTHONPATH=python "$NCU" --target-processes all \
  --kernel-name regex:sa_.*kernel --launch-count 3 \
  --section SpeedOfLight --section Occupancy --section WarpStateStats \
  "$PY" benchmarks/bench_attention.py --ns 32768 --iters 1
