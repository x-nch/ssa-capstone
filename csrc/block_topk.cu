// block_topk.cu - causal query-to-block routing with exact warp-level top-k
// (PLAN.md 3.3 / 5.2).
#include "ssa_common.h"
#include "utils.cuh"

namespace ssa {

// Grid: (ceil(n/4), H_q). Block: 128 threads = 4 warps, one warp per query.
__global__ void block_topk_kernel(const __half* __restrict__ q,
                                  BlockPoolView pool,
                                  uint16_t* __restrict__ block_idx,
                                  uint16_t* __restrict__ block_cnt,
                                  Params p) {
  // TODO(M2): for each admissible block c (c*B <= t):
  //   score = <q, mu_c> + 0.5 * sum_i q_i^2 * var_c,i
  // then two-pass 8-bit radix select over the ordered float keys.
}

void launch_block_topk(const __half* q, BlockPoolView pool,
                       uint16_t* block_idx, uint16_t* block_cnt, const Params& p,
                       cudaStream_t stream) {
  dim3 grid((p.n_tokens + 3) / 4, p.n_q_heads);
  dim3 block(128);
  block_topk_kernel<<<grid, block, 0, stream>>>(q, pool, block_idx, block_cnt, p);
}

}  // namespace ssa
