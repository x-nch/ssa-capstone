// block_pool.cu - block-level key compression (PLAN.md 3.2 / 5.1).
#include "ssa_common.h"
#include "utils.cuh"

namespace ssa {

// One CTA per (block, kv_head). 4 warps, each warp reduces 16 of the 64 rows.
__global__ void block_pool_kernel(const __half* __restrict__ k_pre_rope,
                                  const __half* __restrict__ v,
                                  BlockPoolView pool, int n_tokens,
                                  int n_kv_heads, int head_dim, int block_size) {
  // TODO(M2): implement the mean / second-moment reduction described in
  // PLAN.md 5.1, including the partial last block (block_len).
}

void launch_block_pool(const __half* k_pre_rope, const __half* v,
                       BlockPoolView pool, int n_tokens, int n_kv_heads,
                       int head_dim, int block_size, cudaStream_t stream) {
  int n_blocks = (n_tokens + block_size - 1) / block_size;
  dim3 grid(n_blocks, n_kv_heads);
  dim3 block(kThreads);
  block_pool_kernel<<<grid, block, 0, stream>>>(k_pre_rope, v, pool, n_tokens,
                                               n_kv_heads, head_dim, block_size);
}

}  // namespace ssa
