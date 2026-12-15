// sparse_flash_attn.cu - prefill: fused local window + top-k block-sparse
// online softmax (PLAN.md 3.4 / 5.3).
#include "ssa_common.h"
#include "utils.cuh"

namespace ssa {

constexpr int kBM = 64;  // queries per CTA
constexpr int kBN = 64;  // keys per tile (= block size)

// Grid: (ceil(n/BM), H_q). Block: 128 threads (4 warps).
// Warp w owns query rows [16w, 16w+16).
__global__ void sparse_flash_attn_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const uint16_t* __restrict__ block_idx,
    const uint16_t* __restrict__ block_cnt, __half* __restrict__ out, Params p) {
  // TODO(M3): assemble [topk | local], sort/dedup, causal cut, then run the
  // double-buffered cp.async pipeline with mma.sync m16n8k16 and the online
  // softmax recurrence. See PLAN.md 5.3 for the smem layout.
}

void launch_sparse_flash_attn(const __half* q, const __half* k_cache,
                             const __half* v_cache, const uint16_t* block_idx,
                             const uint16_t* block_cnt, __half* out,
                             const Params& p, cudaStream_t stream) {
  dim3 grid((p.n_tokens + kBM - 1) / kBM, p.n_q_heads);
  dim3 block(kThreads);
  sparse_flash_attn_kernel<<<grid, block, 0, stream>>>(
      q, k_cache, v_cache, block_idx, block_cnt, out, p);
}

}  // namespace ssa
