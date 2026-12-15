// ssa_common.h - shared constants and POD views for the SSA kernels.
// See PLAN.md sections 3 and 5.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace ssa {

constexpr int kBlock   = 64;                  // B: KV block size
constexpr int kWindow  = 256;                 // W: local sliding window
constexpr int kMaxTopK = 64;
constexpr int kMaxLocal = kWindow / kBlock + 1;  // 5
constexpr int kMaxSel   = kMaxTopK + kMaxLocal;  // 69

constexpr int kWarpsPerBlock = 4;
constexpr int kThreads      = 32 * kWarpsPerBlock;

// Runtime parameters for one attention call.
struct Params {
  int   n_tokens;    // padded to a multiple of kBlock
  int   n_q_heads;   // 14 (0.5B) / 12 (1.5B)
  int   n_kv_heads;  // 2
  int   head_dim;    // 64 (0.5B) / 128 (1.5B)
  int   block_size;  // kBlock
  int   window;      // kWindow
  int   topk;        // routed blocks per query
  float scale;       // 1/sqrt(head_dim)
  float beta;        // routing temperature (default 1.0)
  bool  causal;
};

// Per-block summary statistics. All arrays are fp32, device memory.
//   k_mean[c][h][d], k_var[c][h][d] (diagonal covariance), v_mean[c][h][d]
struct BlockPoolView {
  float*   k_mean;     // [(n/B) * H_kv * d]
  float*   k_var;      // [(n/B) * H_kv * d]
  float*   v_mean;     // [(n/B) * H_kv * d]
  int32_t* block_len;  // [n/B]
};

// GQA mapping: query head -> KV head (contiguous groups).
__host__ __device__ inline int kv_head_of(int q_head, int group) {
  return q_head / group;
}

}  // namespace ssa
