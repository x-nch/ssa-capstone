// sparse_flash_attn.cu - prefill: fused local window + top-k block-sparse
// online softmax (PLAN.md 3.4 / 5.3).
#include "ssa_common.h"
#include "utils.cuh"

namespace ssa {

constexpr int kBM = 64;  // queries per CTA
constexpr int kBN = 64;  // keys per tile (= block size)

// M2 naive version: one CTA per (query, q head); thread tid owns output dim
// tid (blockDim = head_dim). Scores are block-reduced and broadcast; the
// online softmax state (m, l) is kept in registers per thread (identical
// across threads) and O is per-thread. No tensor cores, no cp.async.
__device__ __forceinline__ float block_allreduce_sum(float x, float* scratch,
                                                    int n_threads) {
  x = warp_allreduce_sum(x);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) scratch[warp] = x;
  __syncthreads();
  float total = 0.f;
  const int n_warps = (n_threads + 31) >> 5;
  for (int w = 0; w < n_warps; ++w) total += scratch[w];
  __syncthreads();
  return total;
}

// Grid: (n_tokens, H_q). Block: (head_dim) threads.
__global__ void sparse_flash_attn_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const uint16_t* __restrict__ block_idx,
    const uint16_t* __restrict__ block_cnt, __half* __restrict__ out, Params p) {
  extern __shared__ char smem_raw[];
  float* red = reinterpret_cast<float*>(smem_raw);          // [8] reduction
  int* n_sel_smem = reinterpret_cast<int*>(red + 8);        // [1] selection count
  int32_t* sel = reinterpret_cast<int32_t*>(n_sel_smem + 1);  // [kMaxSel]

  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int d = p.head_dim;
  const int group = p.n_q_heads / p.n_kv_heads;
  const int hkv = h / group;
  const int nb = (p.n_tokens + p.block_size - 1) / p.block_size;

  // ---- selection assembly: top-k from the router + local window ----------
  if (tid == 0) {
    const uint16_t* idx = block_idx + (t * p.n_q_heads + h) * p.topk;
    const int cnt = min(static_cast<int>(block_cnt[t * p.n_q_heads + h]), p.topk);
    int tmp[kMaxSel + kMaxTopK];
    int m = 0;
    for (int i = 0; i < cnt; ++i) tmp[m++] = idx[i];
    if (p.window > 0) {
      const int c_max = p.causal ? min(t / p.block_size, nb - 1) : nb - 1;
      const int num = t - p.window + 1 - p.block_size;
      const int floordiv = (num >= 0) ? (num / p.block_size)
                                     : -((-num + p.block_size - 1) / p.block_size);
      const int c_min = max(0, floordiv + 1);
      for (int c = c_min; c <= c_max; ++c) tmp[m++] = c;
    }
    // insertion sort ascending, then dedup and drop future blocks
    for (int i = 1; i < m; ++i) {
      int x = tmp[i], j = i - 1;
      while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; --j; }
      tmp[j + 1] = x;
    }
    int prev = -1, cnt_out = 0;
    for (int i = 0; i < m; ++i) {
      const int c = tmp[i];
      if (c == prev) continue;
      prev = c;
      if (p.causal && c * p.block_size > t) continue;
      sel[cnt_out++] = c;
    }
    *n_sel_smem = cnt_out;
  }
  __syncthreads();
  const int n_sel = *n_sel_smem;

  const __half* qh = q + (t * p.n_q_heads + h) * d;
  float m = -CUDART_INF_F, l = 0.f, o = 0.f;
  for (int i = 0; i < n_sel; ++i) {
    const int b = sel[i];
    const int j0 = b * p.block_size;
    const int j1 = min(p.n_tokens, j0 + p.block_size);
    for (int tok = j0; tok < j1; ++tok) {
      if (p.causal && tok > t) break;
      const int off_kv = (tok * p.n_kv_heads + hkv) * d;
      const float partial = __half2float(qh[tid]) * __half2float(k_cache[off_kv + tid]);
      const float s = block_allreduce_sum(partial, red, d) * p.scale;
      const float m_new = fmaxf(m, s);
      const float alpha = __expf(m - m_new);
      const float pj = __expf(s - m_new);
      l = l * alpha + pj;
      o = o * alpha + pj * __half2float(v_cache[off_kv + tid]);
      m = m_new;
    }
  }
  out[(t * p.n_q_heads + h) * d + tid] =
      __float2half(l > 0.f ? o / l : 0.f);
}

void launch_sparse_flash_attn(const __half* q, const __half* k_cache,
                             const __half* v_cache, const uint16_t* block_idx,
                             const uint16_t* block_cnt, __half* out,
                             const Params& p, cudaStream_t stream) {
  dim3 grid(p.n_tokens, p.n_q_heads);
  dim3 block(p.head_dim);
  const size_t smem = (8 * sizeof(float) + sizeof(int) + kMaxSel * sizeof(int));
  sparse_flash_attn_kernel<<<grid, block, smem, stream>>>(
      q, k_cache, v_cache, block_idx, block_cnt, out, p);
}

}  // namespace ssa
