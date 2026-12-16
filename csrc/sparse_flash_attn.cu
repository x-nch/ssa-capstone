// sparse_flash_attn.cu - prefill: fused local window + top-k block-sparse
// online softmax (PLAN.md 3.4 / 5.3).
//
// M3 design: one warp per (query, q head); 4 warps per CTA. Each warp streams
// its selected blocks in 32-token batches: every lane owns one token, computes
// the full d-dim dot with Q resident in registers and K read as 16-byte
// vectors, 4-way __hfma2 accumulation flushed to fp32, and P*V accumulates
// into per-lane fp32 output fragments. No __syncthreads on the hot path
// (warp-synchronous). The decode kernel owns the cp.async path.
#include "ssa_common.h"
#include "utils.cuh"

namespace ssa {

constexpr int kWarpsPerCta = 4;
constexpr int kTokIter = 32;         // tokens per warp iteration
constexpr int kSmemPerWarp = 768;    // bytes: sel(69*4) + nsel(4) + pad

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off));
  return x;
}

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, off);
  return x;
}

// DH2 = head_dim / 2 (half2 elements per row), compile-time so Q lives in
// registers. Instantiated for 32 (d=64) and 64 (d=128).
template <int DH2>
__global__ void sparse_flash_attn_kernel(
    const __half* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const uint16_t* __restrict__ block_idx,
    const uint16_t* __restrict__ block_cnt, __half* __restrict__ out, Params p) {
  extern __shared__ __align__(16) char smem_raw[];
  char* my = smem_raw + (threadIdx.x >> 5) * kSmemPerWarp;
  int* sel = reinterpret_cast<int*>(my);                     // kMaxSel ints
  int* nsel = sel + kMaxSel;                                 // 1 int

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int t = blockIdx.x * kWarpsPerCta + warp;
  if (t >= p.n_tokens) return;
  const int h = blockIdx.y;
  constexpr int d = DH2 * 2;
  const int group = p.n_q_heads / p.n_kv_heads;
  const int hkv = h / group;
  const int nb = (p.n_tokens + p.block_size - 1) / p.block_size;

  __half2 qreg[DH2];
  const __half2* qrow =
      reinterpret_cast<const __half2*>(q + (t * p.n_q_heads + h) * d);
#pragma unroll
  for (int i = 0; i < DH2; ++i) qreg[i] = qrow[i];

  // ---- selection assembly: routed top-k + local window, sorted, deduped --
  if (lane == 0) {
    const uint16_t* idx = block_idx + (t * p.n_q_heads + h) * p.topk;
    const int cnt = min(static_cast<int>(block_cnt[t * p.n_q_heads + h]), p.topk);
    int tmp[kMaxSel];
    int m = 0;
    for (int i = 0; i < cnt; ++i) tmp[m++] = idx[i];
    if (p.window > 0) {
      const int c_max = p.causal ? min(t / p.block_size, nb - 1) : nb - 1;
      const int num = t - p.window + 1 - p.block_size;
      const int floordiv = (num >= 0)
                               ? (num / p.block_size)
                               : -((-num + p.block_size - 1) / p.block_size);
      const int c_min = max(0, floordiv + 1);
      for (int c = c_min; c <= c_max && m < kMaxSel; ++c) tmp[m++] = c;
    }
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
    *nsel = cnt_out;
  }
  __syncwarp();
  const int n_sel = *nsel;

  float m = -CUDART_INF_F, l = 0.f;
  // per-lane fp32 output fragments: lane owns half2 elements lane + 32*i
  constexpr int kOutH2 = (DH2 + 31) / 32;
  float2 acc[kOutH2];
#pragma unroll
  for (int i = 0; i < kOutH2; ++i) acc[i] = make_float2(0.f, 0.f);

  for (int bi = 0; bi < n_sel; ++bi) {
    const int b = sel[bi];
    const int j0 = b * p.block_size;
    const int j1 = min(p.n_tokens, j0 + p.block_size);
    const int jend = p.causal ? min(j1, t + 1) : j1;
    for (int base = j0; base < jend; base += kTokIter) {
      const int batch_end = min(base + kTokIter, jend);
      const int j = base + lane;
      const bool valid = j < batch_end;
      float s = -CUDART_INF_F;
      if (valid) {
        const float4* k4 = reinterpret_cast<const float4*>(
            k_cache + (j * p.n_kv_heads + hkv) * d);
        __half2 a0 = __float2half2_rn(0.f), a1 = a0, a2 = a0, a3 = a0;
#pragma unroll
        for (int i4 = 0; i4 < DH2 / 4; ++i4) {
          const float4 hv = k4[i4];
          const __half2* kh = reinterpret_cast<const __half2*>(&hv);
          a0 = __hfma2(qreg[i4 * 4 + 0], kh[0], a0);
          a1 = __hfma2(qreg[i4 * 4 + 1], kh[1], a1);
          a2 = __hfma2(qreg[i4 * 4 + 2], kh[2], a2);
          a3 = __hfma2(qreg[i4 * 4 + 3], kh[3], a3);
        }
        s = (__half2float(a0.x) + __half2float(a0.y)
             + __half2float(a1.x) + __half2float(a1.y)
             + __half2float(a2.x) + __half2float(a2.y)
             + __half2float(a3.x) + __half2float(a3.y)) * p.scale;
      }
      const float m_new = fmaxf(m, warp_max(s));
      const float alpha = __expf(m - m_new);
      const float pj = valid ? __expf(s - m_new) : 0.f;
      l = l * alpha + warp_sum(pj);
      m = m_new;
      __shared__ float pb[kWarpsPerCta][kTokIter];  // P row batch per warp
      pb[warp][lane] = pj;
#pragma unroll
      for (int i = 0; i < kOutH2; ++i) {
        acc[i].x *= alpha;
        acc[i].y *= alpha;
      }
      __syncwarp();
      const int ntok = batch_end - base;
      for (int tt = 0; tt < ntok; ++tt) {
        const float pv = pb[warp][tt];
        const __half2* vrow = reinterpret_cast<const __half2*>(
            v_cache + ((base + tt) * p.n_kv_heads + hkv) * d);
#pragma unroll
        for (int i = 0; i < kOutH2; ++i) {
          const int dh = lane + 32 * i;
          if (dh < DH2) {
            const float2 vf = __half22float2(vrow[dh]);
            acc[i].x += pv * vf.x;
            acc[i].y += pv * vf.y;
          }
        }
      }
      __syncwarp();
    }
  }

  const float inv_l = l > 0.f ? 1.f / l : 0.f;
  __half2* orow = reinterpret_cast<__half2*>(out + (t * p.n_q_heads + h) * d);
#pragma unroll
  for (int i = 0; i < kOutH2; ++i) {
    const int dh = lane + 32 * i;
    if (dh < DH2) orow[dh] = __floats2half2_rn(acc[i].x * inv_l, acc[i].y * inv_l);
  }
}

void launch_sparse_flash_attn(const __half* q, const __half* k_cache,
                             const __half* v_cache, const uint16_t* block_idx,
                             const uint16_t* block_cnt, __half* out,
                             const Params& p, cudaStream_t stream) {
  dim3 grid((p.n_tokens + kWarpsPerCta - 1) / kWarpsPerCta, p.n_q_heads);
  dim3 block(32 * kWarpsPerCta);
  const size_t smem = kWarpsPerCta * kSmemPerWarp;
  if (p.head_dim == 64) {
    sparse_flash_attn_kernel<32><<<grid, block, smem, stream>>>(
        q, k_cache, v_cache, block_idx, block_cnt, out, p);
  } else if (p.head_dim == 128) {
    sparse_flash_attn_kernel<64><<<grid, block, smem, stream>>>(
        q, k_cache, v_cache, block_idx, block_cnt, out, p);
  } else {
    SSA_CHECK(false && "head_dim must be 64 or 128");
  }
}

}  // namespace ssa
