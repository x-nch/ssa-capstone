// block_topk.cu - causal query-to-block routing with exact top-k
// (PLAN.md 3.3 / 5.2).
#include "ssa_common.h"
#include "utils.cuh"

namespace ssa {

// M2 naive version: one thread per (query, q_head). The thread scores every
// causally admissible block and keeps the top-k by insertion (O(nb * k)).
// Ties keep the lower block id (blocks are visited in ascending order and only
// a strictly larger score displaces the current minimum).
// Output: block_idx[t][h][0..topk) = routed blocks, best first;
//         block_cnt[t][h] = min(topk, admissible blocks).
// The local window is NOT written here: the attention kernel merges it.
__global__ void block_topk_kernel(const __half* __restrict__ q,
                                  BlockPoolView pool,
                                  uint16_t* __restrict__ block_idx,
                                  uint16_t* __restrict__ block_cnt,
                                  Params p) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = p.n_tokens * p.n_q_heads;
  if (tid >= total) return;
  const int t = tid / p.n_q_heads;
  const int h = tid % p.n_q_heads;
  const int group = p.n_q_heads / p.n_kv_heads;
  const int hkv = h / group;
  const int k = min(p.topk, kMaxTopK);

  float rs[kMaxTopK];
  int32_t rc[kMaxTopK];
  for (int i = 0; i < k; ++i) { rs[i] = -CUDART_INF_F; rc[i] = -1; }

  const int n_adm = min(t / p.block_size + 1, p.n_tokens / p.block_size + (p.n_tokens % p.block_size ? 1 : 0));
  const __half* qh = q + (t * p.n_q_heads + h) * p.head_dim;
  for (int c = 0; c < n_adm; ++c) {
    const float* mu = pool.k_mean + (c * p.n_kv_heads + hkv) * p.head_dim;
    const float* var = pool.k_var + (c * p.n_kv_heads + hkv) * p.head_dim;
    float s = 0.f;
    for (int d = 0; d < p.head_dim; ++d) {
      const float qv = __half2float(qh[d]);
      s += qv * mu[d] + 0.5f * p.beta * qv * qv * var[d];
    }
    if (s > rs[k - 1]) {                      // strict: ties keep lower id
      int i = k - 1;
      while (i > 0 && rs[i - 1] < s) {
        rs[i] = rs[i - 1]; rc[i] = rc[i - 1]; --i;
      }
      rs[i] = s; rc[i] = c;
    }
  }
  uint16_t* out = block_idx + (t * p.n_q_heads + h) * p.topk;
  int cnt = 0;
  for (int i = 0; i < k; ++i) {
    if (rc[i] >= 0) { out[i] = static_cast<uint16_t>(rc[i]); ++cnt; }
    else out[i] = 0;
  }
  block_cnt[t * p.n_q_heads + h] = static_cast<uint16_t>(cnt);
}

void launch_block_topk(const __half* q, BlockPoolView pool,
                       uint16_t* block_idx, uint16_t* block_cnt, const Params& p,
                       cudaStream_t stream) {
  const int total = p.n_tokens * p.n_q_heads;
  const int threads = 128;
  const int blocks = (total + threads - 1) / threads;
  block_topk_kernel<<<blocks, threads, 0, stream>>>(q, pool, block_idx,
                                                   block_cnt, p);
}

}  // namespace ssa
