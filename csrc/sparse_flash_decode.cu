// sparse_flash_decode.cu - single-token decode with split-K partials and a
// log-sum-exp combine (PLAN.md 3.4 / 5.4).
#include "ssa_common.h"
#include "utils.cuh"

namespace ssa {

constexpr int kDecodeBlocks = 2;  // 128 keys per chunk

// Grid: (H_q, S). Block: 64 threads (2 warps).
__global__ void sparse_flash_decode_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const uint16_t* __restrict__ block_idx,
    const uint16_t* __restrict__ block_cnt, float* __restrict__ partial_acc,
    float* __restrict__ partial_ml, Params p) {
  // TODO(M3): each CTA handles a chunk of kDecodeBlocks selected blocks and
  // writes (m, l, O) to the split-K workspace.
}

// Grid: (H_q). Block: 32 threads. Merges S partials (PLAN.md 3.4).
__global__ void combine_decode_kernel(const float* __restrict__ partial_acc,
                                     const float* __restrict__ partial_ml,
                                     __half* __restrict__ out, int H_q, int d,
                                     int n_splits) {
  // TODO(M3)
}

void launch_sparse_flash_decode(const __half* q, const __half* k_cache,
                               const __half* v_cache, const uint16_t* block_idx,
                               const uint16_t* block_cnt, __half* out,
                               float* partial_acc, float* partial_ml,
                               const Params& p, int n_splits,
                               cudaStream_t stream) {
  dim3 grid(p.n_q_heads, n_splits);
  sparse_flash_decode_kernel<<<grid, 64, 0, stream>>>(
      q, k_cache, v_cache, block_idx, block_cnt, partial_acc, partial_ml, p);
}

void launch_combine_decode(const float* partial_acc, const float* partial_ml,
                           __half* out, int H_q, int d, int n_splits,
                           cudaStream_t stream) {
  combine_decode_kernel<<<dim3(H_q), dim3(32), 0, stream>>>(
      partial_acc, partial_ml, out, H_q, d, n_splits);
}

}  // namespace ssa
