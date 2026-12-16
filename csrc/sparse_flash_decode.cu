// sparse_flash_decode.cu - single-token decode with split-K partials and a
// log-sum-exp combine (PLAN.md 3.4 / 5.4).
//
// One warp per (head, split). Each warp assembles its selection, then streams
// its share of the selected blocks through a cp.async double-buffered K/V
// tile in shared memory, keeping the online softmax state in registers.
#include "ssa_common.h"
#include "utils.cuh"

namespace ssa {

constexpr int kStageKeys = kBlock;  // one KV block per smem stage
constexpr int kMaxH2_DEC = 2;   // per-lane half2 fragments: d <= 128

__device__ __forceinline__ float warp_max_dec(float x) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
  return x;
}

__device__ __forceinline__ float warp_sum_dec(float x) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, off);
  return x;
}

// q holds ONE query row [1][H_q][d]; p.n_tokens is the KV length.
// Grid: (H_q, S). Block: 32 threads (1 warp).
__global__ void sparse_flash_decode_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const uint16_t* __restrict__ block_idx,
    const uint16_t* __restrict__ block_cnt, float* __restrict__ partial_acc,
    float* __restrict__ partial_ml, Params p, int n_splits) {
  extern __shared__ __align__(16) __half smem_kv[];
  __half* sk = smem_kv;                                   // [2][stage][d]
  __half* sv = smem_kv + 2 * kStageKeys * p.head_dim;     // [2][stage][d]

  const int h = blockIdx.x;
  const int s = blockIdx.y;
  const int lane = threadIdx.x;
  const int d = p.head_dim;
  const int group = p.n_q_heads / p.n_kv_heads;
  const int hkv = h / group;
  const int nb = (p.n_tokens + p.block_size - 1) / p.block_size;
  const int kv_len = p.n_tokens;

  // ---- selection (same as prefill) ----------------------------------------
  __shared__ int sel[kMaxSel];
  __shared__ int n_sel;
  if (lane == 0) {
    const uint16_t* idx = block_idx + h * p.topk;         // row 0
    const int cnt = min(static_cast<int>(block_cnt[h]), p.topk);
    int tmp[kMaxSel];
    int m = 0;
    for (int i = 0; i < cnt; ++i) tmp[m++] = idx[i];
    const int t = kv_len - 1;
    if (p.window > 0) {
      const int c_max = min(t / p.block_size, nb - 1);
      const int num = t - p.window + 1 - p.block_size;
      const int floordiv = (num >= 0)
                               ? (num / p.block_size)
                               : -((-num + p.block_size - 1) / p.block_size);
      for (int c = max(0, floordiv + 1); c <= c_max && m < kMaxSel; ++c) tmp[m++] = c;
    }
    for (int i = 1; i < m; ++i) {
      int x = tmp[i], j = i - 1;
      while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; --j; }
      tmp[j + 1] = x;
    }
    int prev = -1, cnt_out = 0;
    for (int i = 0; i < m; ++i) {
      if (tmp[i] == prev) continue;
      prev = tmp[i];
      sel[cnt_out++] = tmp[i];
    }
    n_sel = cnt_out;
  }
  __syncwarp();
  const int total = n_sel;
  const int per = (total + n_splits - 1) / n_splits;
  const int b_start = s * per;
  const int b_end = min(total, b_start + per);
  if (b_start >= b_end) {
    partial_ml[(h * n_splits + s) * 2 + 0] = -CUDART_INF_F;
    partial_ml[(h * n_splits + s) * 2 + 1] = 0.f;
    for (int dh = lane; dh < d / 2; dh += 32) {
      reinterpret_cast<float2*>(partial_acc + (h * n_splits + s) * d)[dh] =
          make_float2(0.f, 0.f);
    }
    return;
  }

  const __half2* q2 = reinterpret_cast<const __half2*>(q + h * d);
  float m = -CUDART_INF_F, l = 0.f;
  float2 acc[kMaxH2_DEC];
#pragma unroll
  for (int i = 0; i < kMaxH2_DEC; ++i) acc[i] = make_float2(0.f, 0.f);

  // ---- cp.async pipeline over the selected blocks ------------------------
  auto issue = [&](int stage, int bi) {
    const int b = sel[bi];
    for (int r = 0; r < kStageKeys; ++r) {
      const int tok = b * p.block_size + r;          // blocks are kBlock keys
      const bool ok = tok < kv_len;
      const int src = min(tok, kv_len - 1);
      const __half* krow = k_cache + (src * p.n_kv_heads + hkv) * d;
      const __half* vrow = v_cache + (src * p.n_kv_heads + hkv) * d;
      for (int c16 = lane; c16 < d / 8; c16 += 32) {   // 16B = 8 halfs
        cp_async_16_zfill(sk + (stage * kStageKeys + r) * d + c16 * 8,
                         krow + c16 * 8, ok);
        cp_async_16_zfill(sv + (stage * kStageKeys + r) * d + c16 * 8,
                         vrow + c16 * 8, ok);
      }
    }
    cp_async_commit();
  };

  int stage = 0;
  issue(0, b_start);
  for (int bi = b_start; bi < b_end; ++bi) {
    if (bi + 1 < b_end) {
      issue(stage ^ 1, bi + 1);
      cp_async_wait<1>();   // current stage complete, next may still be in flight
    } else {
      cp_async_wait<0>();   // nothing issued after the last block
    }
    __syncwarp();
    const int b = sel[bi];
    const int jend = min(kStageKeys, kv_len - b * p.block_size);
    for (int r = 0; r < jend; ++r) {
      const __half2* kr =
          reinterpret_cast<const __half2*>(sk + (stage * kStageKeys + r) * d);
      const __half2* vr =
          reinterpret_cast<const __half2*>(sv + (stage * kStageKeys + r) * d);
      float dot = 0.f;
      for (int i = 0; i < d / 2; ++i) {
        const float2 qf = __half22float2(q2[i]);
        const float2 kf = __half22float2(kr[i]);
        dot += qf.x * kf.x + qf.y * kf.y;
      }
      const float sc = dot * p.scale;   // identical in every lane
      const float m_new = fmaxf(m, sc);
      const float alpha = __expf(m - m_new);
      const float pj = __expf(sc - m_new);
      l = l * alpha + pj;
      m = m_new;
#pragma unroll
      for (int i = 0; i < kMaxH2_DEC; ++i) {
        acc[i].x *= alpha;
        acc[i].y *= alpha;
        const int dh = lane + 32 * i;
        if (dh < d / 2) {
          const float2 vf = __half22float2(vr[dh]);
          acc[i].x += pj * vf.x;
          acc[i].y += pj * vf.y;
        }
      }
    }
    __syncwarp();   // all lanes done reading the buffer before it is reused
    stage ^= 1;
  }

  partial_ml[(h * n_splits + s) * 2 + 0] = m;
  partial_ml[(h * n_splits + s) * 2 + 1] = l;
  float2* dst = reinterpret_cast<float2*>(partial_acc + (h * n_splits + s) * d);
#pragma unroll
  for (int i = 0; i < kMaxH2_DEC; ++i) {
    const int dh = lane + 32 * i;
    if (dh < d / 2) dst[dh] = acc[i];
  }
}

// Grid: (H_q). Block: 32 threads. Merges S partials (PLAN.md 3.4).
__global__ void combine_decode_kernel(const float* __restrict__ partial_acc,
                                     const float* __restrict__ partial_ml,
                                     __half* __restrict__ out, int H_q, int d,
                                     int n_splits) {
  const int h = blockIdx.x;
  const int lane = threadIdx.x;
  float m = -CUDART_INF_F;
  for (int s = 0; s < n_splits; ++s) m = fmaxf(m, partial_ml[(h * n_splits + s) * 2]);
  if (m == -CUDART_INF_F) {                         // no selected keys at all
    for (int dh = lane; dh < d / 2; dh += 32)
      reinterpret_cast<__half2*>(out + h * d)[dh] = __floats2half2_rn(0.f, 0.f);
    return;
  }
  float l = 0.f;
  for (int s = 0; s < n_splits; ++s) {
    const float ms = partial_ml[(h * n_splits + s) * 2];
    l += partial_ml[(h * n_splits + s) * 2 + 1] * __expf(ms - m);
  }
  const float inv = l > 0.f ? 1.f / l : 0.f;
  for (int dh = lane; dh < d / 2; dh += 32) {
    float2 o = make_float2(0.f, 0.f);
    for (int s = 0; s < n_splits; ++s) {
      const float w = __expf(partial_ml[(h * n_splits + s) * 2] - m) * inv;
      const float2 a =
          reinterpret_cast<const float2*>(partial_acc + (h * n_splits + s) * d)[dh];
      o.x += w * a.x;
      o.y += w * a.y;
    }
    reinterpret_cast<__half2*>(out + h * d)[dh] = __floats2half2_rn(o.x, o.y);
  }
}

void launch_sparse_flash_decode(const __half* q, const __half* k_cache,
                               const __half* v_cache, const uint16_t* block_idx,
                               const uint16_t* block_cnt, __half* out,
                               float* partial_acc, float* partial_ml,
                               const Params& p, int n_splits,
                               cudaStream_t stream) {
  dim3 grid(p.n_q_heads, n_splits);
  dim3 block(32);
  const size_t smem = 2 * 2 * kStageKeys * p.head_dim * sizeof(__half);
  if (smem > 48 * 1024) {
    cudaFuncSetAttribute(sparse_flash_decode_kernel,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem));
  }
  sparse_flash_decode_kernel<<<grid, block, smem, stream>>>(
      q, k_cache, v_cache, block_idx, block_cnt, partial_acc, partial_ml, p,
      n_splits);
}

void launch_combine_decode(const float* partial_acc, const float* partial_ml,
                           __half* out, int H_q, int d, int n_splits,
                           cudaStream_t stream) {
  combine_decode_kernel<<<dim3(H_q), dim3(32), 0, stream>>>(
      partial_acc, partial_ml, out, H_q, d, n_splits);
}

}  // namespace ssa
