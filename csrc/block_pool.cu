// block_pool.cu - block-level key compression (PLAN.md 3.2 / 5.1).
#include "ssa_common.h"
#include "utils.cuh"

namespace ssa {

// M2 naive version: one thread per (block, kv_head, dim); fp32 accumulation.
__global__ void block_pool_kernel(const __half* __restrict__ k_pre_rope,
                                  const __half* __restrict__ v,
                                  BlockPoolView pool, int n_tokens,
                                  int n_kv_heads, int head_dim, int block_size) {
  const int c = blockIdx.x;             // block id
  const int h = blockIdx.y;             // kv head
  const int d = blockIdx.z * blockDim.x + threadIdx.x;  // dim
  if (d >= head_dim) return;

  const int start = c * block_size;
  const int len = min(block_size, n_tokens - start);
  float sum = 0.f, sumsq = 0.f, vsum = 0.f;
  for (int j = 0; j < len; ++j) {
    const int tok = start + j;
    const int off = (tok * n_kv_heads + h) * head_dim + d;
    const float kv = __half2float(k_pre_rope[off]);
    const float vv = __half2float(v[off]);
    sum += kv;
    sumsq += kv * kv;
    vsum += vv;
  }
  const float inv = 1.f / static_cast<float>(len);
  const float mu = sum * inv;
  const int po = (c * n_kv_heads + h) * head_dim + d;
  pool.k_mean[po] = mu;
  pool.k_var[po] = fmaxf(sumsq * inv - mu * mu, 0.f);
  pool.v_mean[po] = vsum * inv;
  if (h == 0 && d == 0) pool.block_len[c] = len;
}

void launch_block_pool(const __half* k_pre_rope, const __half* v,
                       BlockPoolView pool, int n_tokens, int n_kv_heads,
                       int head_dim, int block_size, cudaStream_t stream) {
  int n_blocks = (n_tokens + block_size - 1) / block_size;
  constexpr int kThreadsD = 128;
  dim3 grid(n_blocks, n_kv_heads, (head_dim + kThreadsD - 1) / kThreadsD);
  dim3 block(kThreadsD);
  block_pool_kernel<<<grid, block, 0, stream>>>(k_pre_rope, v, pool, n_tokens,
                                               n_kv_heads, head_dim, block_size);
}

}  // namespace ssa
