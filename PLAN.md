# PLAN.md — SubQ-Style Sparse Attention (SSA) from Scratch in CUDA

**Project:** CSE capstone. Re-implement content-routed block-sparse attention (the public SSA *contract*) from scratch,
with custom CUDA kernels tuned for **NVIDIA RTX 3090 (GA102, sm_86, 24 GB GDDR6X)**.
**Models:** Qwen2.5-0.5B (primary) and Qwen2.5-1.5B (secondary), FP16/BF16, GQA.
**Target:** 256K–512K tokens resident in VRAM; stretch 1M with pinned-host KV offload.

---

## 0. Scope, honesty, and what "replicate SSA" means

Subquadratic's SSA is proprietary. Their own technical report says the *mechanism* is outside its scope and
describes only the requirements (content-dependent routing, sub-quadratic cost, full-context train + AR decode).
What is public is the **contract**, not the internals:

- attention compute and memory scale ~linearly with context;
- routing is **content-dependent** (not a fixed positional pattern);
- attention is **exact softmax over a selected subset**, plus a local window;
- measured public claims: 64.5× fewer attention FLOPs at 1M, 0.13% of token pairs, 56× speedup over FA2 at 1M.

This plan therefore builds a **documented, from-scratch block-sparse content-routed attention** that satisfies that
contract. It is *not* a reverse-engineering of Subquadratic's kernel, and nothing here should be described as
"SubQ's actual algorithm". The reference math we follow is the public research formulation in `jonsmirl/ssa`
(second-cumulant block score) and the block-sparse/NSA family of mechanisms.

---

## 1. Environment & literature audit

### 1.1 Local environment (measured in this session)

| Check | Observed | Implication |
|---|---|---|
| Platform | Linux 6.1.162-android14, **aarch64**, Termux | Not the target workstation |
| `nvcc` | **not found** | Cannot compile CUDA here |
| `nvidia-smi` | **not found** | No visible NVIDIA GPU |
| `nsys` / `ncu` | **not found** | No profiling here |
| PyTorch | **not installed** (`ModuleNotFoundError`) | Cannot run the reference here |
| Python | 3.14.10 | Usable for pure-Python scaffolding only |
| RAM | 7.1 GiB total, ~2 GiB available | Below the 48 GB workstation |
| CPU | 10 cores | n/a |
| Disk | 145 GB free | Fine |

**Conclusion:** all CUDA build/test/benchmark steps (M2–M5) must run on the RTX 3090 workstation. This session can
produce code, plans, and the Python reference; it cannot validate kernels. Every acceptance criterion below is
written to be executed there.

### 1.2 Target workstation (as specified by the project)

| Item | Value |
|---|---|
| GPU | RTX 3090, 24 GB GDDR6X, GA102, sm_86 |
| SMs | 82 |
| Shared memory | 100 KB / SM, max ~99 KB dynamic / block |
| Registers | 64K × 4 B = 256 KB / SM |
| L2 | 6 MB |
| Tensor cores | `mma.sync` m16n8k16 (fp16 in, fp32 acc); **no wgmma, no TMA** |
| Async copy | `cp.async` (16 B), `__pipeline_*` |
| System RAM | 48 GB (pinned host memory for offload) |
| Toolchain | CUDA 12.x, PyTorch 2.x, `nsys`, `ncu` |

### 1.3 Literature audit

| Source | What it is | What we take from it |
|---|---|---|
| `subq.ai` docs + SubQ-1.1-Small technical report | Public description of SSA; mechanism declared proprietary | The contract (§0), the memory/compute scaling targets, YaRN staged context extension |
| `jonsmirl/ssa` (research reimplementation, MIT-style research artifact) | Content-routed exact attention: per-block summary score, local window, top-k, native GQA; Qwen2.5-0.5B prefill over 10M tokens on one RTX Pro 6000; dense-equivalence gate at 4K; IVF router to close the router gap | The **second-cumulant block score** (§3.2), the **dense-equivalence test methodology**, and the finding that *the router, not the attention kernel, is the scaling bottleneck* |
| `zhenyi4/ssa` (ICML 2026) | Different "SSA" = *Sparse Sparse Attention* training framework built on `fla-org/native-sparse-attention` (NSA); dual full/sparse streams + bidirectional output alignment; 2 KV heads | The **alignment losses** for M4: `L_sparsity = ‖h_full − sg(h_sparse)‖`, `L_commit = ‖h_sparse − sg(h_full)‖` (SmoothL1) |
| NSA (Native Sparse Attention) | Compression + selection + sliding-window branches, block-sparse, hardware-aligned | The three-branch structure our kernel fuses: **pool → top-k → local window** |
| FlashAttention-2 (Dao 2023) | Exact tiled online-softmax attention | Work partitioning, online softmax recurrences, `cp.async` pipeline on Ampere |
| YaRN (Peng et al. 2023) | RoPE extension by NTK-by-parts interpolation + mscale | M1 RoPE extension 32K → 256K/512K |

---

## 2. Definitions and notation

| Symbol | Meaning | Value |
|---|---|---|
| `n` | sequence length | 32K … 1M |
| `B` | KV block size | **64** |
| `nb` | number of KV blocks, `ceil(n/B)` | 512 … 16384 |
| `W` | local sliding window | **256** (= 4 blocks) |
| `k` | routed blocks per query (top-k) | **32** (tunable 8/16/32/64) |
| `L_loc` | local blocks per query | `W/B + 1 = 5` |
| `κ` | selected keys per query | `(k + L_loc)·B = 2368` (before dedup) |
| `H_q`, `H_kv` | query / KV heads | 14/2 (0.5B), 12/2 (1.5B) |
| `G` | GQA group size, `H_q/H_kv` | 7 (0.5B), 6 (1.5B) |
| `d` | head dim | 64 (0.5B), 128 (1.5B) |
| `D` | model hidden | 896 (0.5B), 1536 (1.5B) |
| `L` | layers | 24 (0.5B), 28 (1.5B) |

**GQA head mapping:** `h_kv = h_q / G` (integer division, contiguous groups). All scores for query head
`h_q` use K/V from KV head `h_kv`. One CTA loads a K/V tile once and reuses it across the `G` query heads of
the group (KV traffic amortized by `G`).

**KV cache layout (decision):** block-major,
`K_cache[nb][B][H_kv][d]` and `V_cache[nb][B][H_kv][d]`, contiguous per block. A selected block is one
contiguous 16 KB (0.5B) / 32 KB (1.5B) region → coalesced `cp.async`, cheap host-offload, L2-friendly.

---

## 3. Mathematical formulation

### 3.1 Exact attention and the sparse set

For query `t`, head `h`:

```
S(t,h) = Local(t) ∪ TopK(t,h) ∩ {c : cB ≤ t}         (causal cut)
o_t = softmax_{j ∈ S(t,h)} ( q_t · k_j / sqrt(d) ) v_j   -- exact softmax over S, not an approximation of weights
```

Dropped blocks receive exactly zero mass; there is no renormalization approximation beyond the selection itself.

### 3.2 Block-level key compression (B = 64)

For KV block `c` and KV head `h_kv`, over its `B_c` valid tokens (last block may be partial):

```
μ_c   = (1/B_c) Σ_{j∈c} k_j                       ∈ R^d          (mean key)
Σ_c   = (1/(B_c−1)) Σ_{j∈c} (k_j−μ_c)(k_j−μ_c)^T  ∈ R^{d×d}      (key covariance)
ν_c   = (1/B_c) Σ_{j∈c} v_j                       ∈ R^d          (mean value, for diagnostics)
```

Routing score of query `q` against block `c` (second cumulant / log-MGF expansion):

```
r_c(q) = <q, μ_c> + (β/2) · q^T Σ_c q ,     β = 1
```

`β=1` is the exact second-order term of `log E_{k∈c}[exp(<q,k>)]`. `β` is exposed as a knob for M5.

**Cost control:** full `Σ_c` costs `d²` per block. Two variants:

- `diag`: store only `σ²_c = diag(Σ_c)`, score `= <q,μ_c> + ½ Σ_i q_i² σ²_{c,i}` → `O(d)` per block (default).
- `lowrank-r`: `Σ_c ≈ U_c U_c^T`, `U_c ∈ R^{d×r}` (r = 8) → `q^TΣq = ‖U_c^T q‖²` → `O(r·d)`.

Pooling uses **pre-RoPE K** (content geometry is position-independent); attention uses **post-RoPE K**
(defined in the cache). This split is the one documented in the `jonsmirl/ssa` write-up and is a deliberate design
choice: routing must be translation-invariant over positions, scoring must not be.

### 3.3 Causal query-to-block routing (Top-k)

For query at position `t`:

```
A(t)  = { c : c·B ≤ t }                             admissible (causal) blocks, |A| = floor(t/B)+1
s_c   = r_c(q)            for c ∈ A(t)
T(t)  = argmax_{|T|=k, T⊂A(t)} Σ_{c∈T} s_c       = top-k by score
Local(t) = { c : c·B + B > t − W + 1 } ∩ A(t)   → at most W/B + 1 = 5 blocks
```

Notes:
- The **current block** is in `Local` and is element-wise masked (`j ≤ t`).
- Ties are broken by block id (deterministic, needed for tests).
- `Local` blocks may also be routed → de-duplicated by a 37-element sort before the attention loop.
- With `k ≥ |A(t)|` the selector degenerates to dense causal attention: this is the **dense-equivalence gate**.

### 3.4 Fused local-window + top-k online softmax (FlashAttention recurrence)

Per query row `i`, iterate selected blocks `b_0 < b_1 < … < b_{K_i−1}` (ascending → KV cache locality):

```
m_i ← −∞,  l_i ← 0,  O_i ← 0                          (fp32)
for each block b:
    S_ib = Q_i K_b^T / sqrt(d)                        (fp16 in / fp32 acc via mma)
    S_ib[j] = −∞ if (bB+j) > t_i  or  (bB+j) invalid  (causal + padding mask)
    m̃_i  = max_j S_ib[j]
    m_i' = max(m_i, m̃_i)
    α_i  = exp(m_i − m_i')
    P_ib = exp(S_ib − m_i')
    l_i' = α_i l_i + Σ_j P_ib[j]
    O_i' = α_i O_i + P_ib V_b
    (m_i, l_i, O_i) ← (m_i', l_i', O_i')
o_i = O_i / l_i
```

GQA: `K_b`, `V_b` are indexed by `h_kv = h_q/G`; the `G` query heads of a group share the same tiles in smem.
Numerics: `m`, `l`, `O` in fp32; `exp` via `__expf` (fast-math, ~2 ulp, well inside `atol=1e-2`).

Merge of two partial softmax states (used by decode split-K):

```
m = max(m1, m2)
l = l1·exp(m1−m) + l2·exp(m2−m)
O = (O1·exp(m1−m) + O2·exp(m2−m)) / l
```

### 3.5 Complexity

Per query: `O(k·B·d)` attention + `O(nb·d)` routing. Total attention work `O(n·κ)` with
`κ = (k + L_loc)·B` constant → **linear in n** for fixed `k`. Router work `O(n·nb·d) = O(n²d/B)` is the
remaining quadratic term; at 512K it is ~1.5% of dense attention FLOPs. The IVF/tree router from
`jonsmirl/ssa` is the documented escape hatch (out of scope for the core milestones, noted as stretch).

---

## 4. VRAM & SRAM budget

Formulas (fp16 KV, `bpe = 2`):

```
KV_bytes/token = L · 2(K,V) · H_kv · d · bpe
  Qwen2.5-0.5B : 24 · 2 · 2 · 64 · 2  = 12,288 B/token  (12 KiB)
  Qwen2.5-1.5B : 28 · 2 · 2 · 128 · 2 = 28,672 B/token  (28 KiB)
Indices        = n · H_q · k · 2 B            (uint16 block ids)
Pool (diag)    = nb · H_kv · (2d + d) · 4 B    (μ_K, σ²_K, μ_V)
Pool (full Σ)  = nb · H_kv · d² · 4 B
```

### 4.1 Qwen2.5-0.5B (fp16 weights 942 MiB; H_q=14, H_kv=2, d=64, L=24, G=7)

| Component | 32K | 128K | 256K | 512K |
|---|---:|---:|---:|---:|
| Weights (fp16) | 942 MiB | 942 MiB | 942 MiB | 942 MiB |
| KV cache | 384 MiB | 1,536 MiB | 3,072 MiB | 6,144 MiB |
| Block pool (diag Σ) | 768 KiB | 3 MiB | 6 MiB | 12 MiB |
| Block pool (full Σ, option) | 16 MiB | 64 MiB | 128 MiB | 256 MiB |
| Routing indices (k=32) | 28 MiB | 112 MiB | 224 MiB | 448 MiB |
| Activations (chunked prefill, C=8K) | ~256 MiB | ~256 MiB | ~256 MiB | ~256 MiB |
| CUDA context + workspace | ~50 MiB | ~50 MiB | ~50 MiB | ~50 MiB |
| **Total (diag pool)** | **1,603 MiB** | **2,841 MiB** | **4,492 MiB** | **7,794 MiB** |
| **Total (full Σ pool)** | **1,619 MiB** | **2,902 MiB** | **4,614 MiB** | **8,038 MiB** |

Stretch 1M: KV 12 GiB, indices 896 MiB → **≈ 14 GiB** → *fits* in 24 GB for 0.5B; offload is not required at this size.

### 4.2 Qwen2.5-1.5B (fp16 weights 2,945 MiB; H_q=12, H_kv=2, d=128, L=28, G=6)

| Component | 32K | 128K | 256K | 512K |
|---|---:|---:|---:|---:|
| Weights (fp16) | 2,945 MiB | 2,945 MiB | 2,945 MiB | 2,945 MiB |
| KV cache | 896 MiB | 3,584 MiB | 7,168 MiB | 14,336 MiB |
| Block pool (diag Σ) | 1.5 MiB | 6 MiB | 12 MiB | 24 MiB |
| Block pool (full Σ, option) | 64 MiB | 256 MiB | 512 MiB | 1,024 MiB |
| Routing indices (k=32) | 24 MiB | 96 MiB | 192 MiB | 384 MiB |
| Activations (chunked prefill, C=8K) | ~512 MiB | ~512 MiB | ~512 MiB | ~512 MiB |
| CUDA context + workspace | ~50 MiB | ~50 MiB | ~50 MiB | ~50 MiB |
| **Total (diag pool)** | **4,276 MiB** | **7,041 MiB** | **10,727 MiB** | **18,099 MiB** |

Stretch 1M: KV 28 GiB + weights 2.9 GiB → **≈ 32 GiB > 24 GB** → needs ~8–10 GiB of KV on pinned host RAM
(the offload path is mandatory only for this combination).

**Activation bound:** prefill is chunked (`C` tokens at a time, C=8192) so activations are O(C), not O(n).
Materializing `Q` for 512K would cost 917 MiB (0.5B) by itself.

### 4.3 SRAM / shared-memory budget (sm_86: 100 KB/SM, ≤99 KB dynamic/block)

Prefill tile: `BM=64` queries × `BN=64` keys × `d=64`, 128 threads (4 warps), fp16 operands.

| Buffer | Layout | Bytes |
|---|---|---:|
| `Q` tile | `64×64` fp16 | 8 KiB |
| `K` double-buffered | `2 × 64×(64+8)` fp16 (pad 8) | 18 KiB |
| `V` double-buffered | `2 × 64×(64+8)` fp16, transposed | 18 KiB |
| `S` scores (fp32) → aliased as `P` (fp16) | `64×64×4` | 16 KiB |
| `m`, `l` | `2 × 64` fp32 | 512 B |
| Selected block list | 37 × uint16 | 74 B |
| **Total** | | **≈ 61 KiB** |

→ 1 CTA/SM (could fit 1 CTA + full L1). With `BN=32`: ≈ 33 KiB → 2 CTAs/SM for latency hiding.
Registers: accumulator `64×64 fp32 / 128 threads = 32 regs/thread` + operands ≈ 80–96 regs → no spills at 4 warps/CTA.

Decode tile: chunk = 2 blocks = 128 keys, double-buffered, 64 threads:

| Buffer | Bytes |
|---|---:|
| `K` 2×128×72 fp16 | 36 KiB |
| `V` 2×128×72 fp16 | 36 KiB |
| `Q` (1×d), `acc` (d fp32), `m`, `l` | ~1 KiB |
| **Total** | **≈ 73 KiB** |

Split-K partials workspace at 512K: `19 splits × 14 heads × (64 acc + 2) floats ≈ 70 KiB`.

---

## 5. CUDA kernel specifications

### 5.0 Common header (`csrc/ssa_common.h`)

```c
namespace ssa {
constexpr int kBlock   = 64;   // B
constexpr int kWindow  = 256;  // W
constexpr int kMaxTopK = 64;
constexpr int kMaxLocal = kWindow / kBlock + 1;   // 5
constexpr int kMaxSel   = kMaxTopK + kMaxLocal;   // 69

struct Params {
  int n_tokens;      // padded to multiple of B
  int n_q_heads;     // 14
  int n_kv_heads;    // 2
  int head_dim;      // 64
  int block_size;    // 64
  int window;        // 256
  int topk;          // 32
  float scale;       // 1/sqrt(head_dim)
  float beta;        // 1.0
  bool  causal;      // true
};

struct BlockPoolView {
  float*    k_mean;    // [nb][H_kv][d]
  float*    k_var;     // [nb][H_kv][d]   diagonal covariance
  float*    v_mean;    // [nb][H_kv][d]
  int32_t*  block_len; // [nb]
};
} // namespace ssa
```

### 5.1 `launch_block_pool`

```c
void launch_block_pool(const __half* k_pre_rope,   // [n][H_kv][d]
                       const __half* v,           // [n][H_kv][d]
                       ssa::BlockPoolView pool,
                       int n_tokens, int n_kv_heads, int head_dim,
                       cudaStream_t stream);
```

- **Grid:** `dim3(nb, H_kv)`; **Block:** `128` threads (4 warps).
- Each CTA owns one `(block, kv_head)`. Warp `w` reduces 16 of the 64 rows; each lane owns `d/32 = 2` dims.
- Per-lane partial `Σx`, `Σx²`, `Σv` → `__shfl_down_sync` warp reduction → warp lane 0 → smem `[4][2d]` →
  warp 0 final reduction.
- `μ = Σx/B_c`, `σ² = max(Σx²/B_c − μ², 0)` (clamped, fp32), `B_c = block_len[last]` else 64.
- Vectorized `__half2` loads (128-bit per 4 lanes). No bank conflicts: consecutive lanes read consecutive `half2`.
- Also writes `block_len[c]`.

### 5.2 `launch_block_topk`

```c
void launch_block_topk(const __half* q,               // [n][H_q][d]  (pre-RoPE)
                       const ssa::BlockPoolView pool,
                       uint16_t* block_idx,          // [n][H_q][k]  out
                       uint16_t* block_cnt,          // [n][H_q]     out
                       const ssa::Params& p,
                       cudaStream_t stream);
```

- **Grid:** `dim3(ceil(n_tokens/4), H_q)`; **Block:** `128` threads = 4 warps, **one warp per query token**.
  Each warp loops over `A(t)` (up to `nb`) blocks, strided by 32 lanes.
- Score per block (diag Σ): `dot(q, μ_c)` (2 `half2` FMAs per lane) + `0.5·Σ q_i²σ²_i` → two `__shfl_xor`
  reductions? No: each lane produces a partial over its 2 dims, then a warp allreduce (`__shfl_xor_sync`, 5 steps)
  gives the scalar score.

**Warp-level exact Top-k (two-pass 8-bit radix select):**

```
pass 1: for each block c: s = score(c); key = f32_to_ordered_u32(s)
        hist[ key >> 24 ]++ in shared memory (256 bins per warp, atomicAdd_block)
        prefix-sum 256 bins → find digit d* where cumcount crosses k
        (if bin d* holds > kCap elements, recurse on the next 8 bits)
pass 2: for each block c: if (key >> 24) == d*: stage (key, c) in smem candidate buffer
        sort candidates by key desc (bitonic, one warp), emit first k − before
        write block_idx and block_cnt
```

- Exact for all inputs; `O(nb)` per query per head; 256-bin histogram is 1 KiB/warp in smem.
- Deterministic tie-break by block id.
- Degenerate all-equal input is handled by the recursive digit descent (documented and unit-tested).

### 5.3 `launch_sparse_flash_attn` (prefill)

```c
void launch_sparse_flash_attn(const __half* q,          // [n][H_q][d] post-RoPE
                             const __half* k_cache,    // [nb][B][H_kv][d]
                             const __half* v_cache,    // [nb][B][H_kv][d]
                             const uint16_t* block_idx,
                             const uint16_t* block_cnt,
                             __half* out,              // [n][H_q][d]
                             const ssa::Params& p,
                             cudaStream_t stream);
```

- **Grid:** `dim3(ceil(n/BM), H_q)`, `BM=64`; **Block:** `128` threads (4 warps). `h_kv = blockIdx.y / G`.
- **Warp role:** warp `w` owns query rows `16w … 16w+15`. QK^T via `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
  (4 k-steps × 8 n-steps = 32 mma per warp), PV likewise with `P` as A and `V^T` as B.
- **Pipeline:** 2-stage `cp.async` (`16 B`, `cp.async.cg.shared.global`), `commit_group` /
  `wait_group<1>`; out-of-range blocks use `src-size = 0` (zero fill) and are masked.
- **Selection assembly:** read `block_idx[t][h][0..cnt)`, merge with local blocks, sort 37 ids ascending,
  de-duplicate (bitmap in smem or sort+unique), drop `cB > t`.
- **Masking:** `j > t` → `-inf`; padding rows → `-inf` (whole row → `l=1, O=0` to avoid NaN).
- **Epilogue:** `out = O/l` in fp32 → `__float2half2_rn` → coalesced `float4` stores.

**Shared memory layout & bank conflicts**

```
K  : [BN][d + 8]  __half      row stride 72 halfs = 144 B = 36 words
V  : [d][BN + 8]  __half      transposed for PV (ldmatrix.trans)
Q  : [BM][d]      __half
S/P: union { float s[BM][BN]; __half p[BM][BN]; }
```

- `ldmatrix.x4` reads 16 B per row-address; with stride 36 words the 8 addresses hit bank groups
  `4i mod 32` → all 32 banks covered exactly once → **0-way conflict**.
- `V` transposed so the PV `ldmatrix` is also conflict-free; alternative is an XOR swizzle
  (`col ^ ((row & 7) << 3)`) on a 128 B row.
- Scalar/transposed fallback path uses `+8` padding and documented 4-way conflict (only in the M2 scalar kernel).

### 5.4 `launch_sparse_flash_decode` (single-token decode)

```c
void launch_sparse_flash_decode(const __half* q,        // [1][H_q][d]
                               const __half* k_cache,
                               const __half* v_cache,
                               const uint16_t* block_idx,   // [1][H_q][k]
                               const uint16_t* block_cnt,
                               __half* out,                // [1][H_q][d]
                               float* partial_acc,         // [H_q][S][d]
                               float* partial_ml,          // [H_q][S][2]
                               const ssa::Params& p,
                               cudaStream_t stream);

void launch_combine_decode(const float* partial_acc,
                           const float* partial_ml,
                           __half* out, int H_q, int d, int n_splits,
                           cudaStream_t stream);
```

- **Grid:** `dim3(H_q, S)`, `S = ceil(block_cnt / 2)`; **Block:** `64` threads (2 warps). Chunk = 2 blocks
  (128 keys), double-buffered `cp.async` (73 KiB smem).
- Each CTA writes its partial `(m, l, O)` → combine kernel (`Grid: H_q`, `32` threads) merges `S` partials
  with the §3.4 merge formula. This keeps the launch flat in `n` (fixed `k`).
- Expected: KV bytes touched per step = `κ·H_kv·d·2·2 ≈ 1.2 MB` at 512K → bandwidth-bound (~2 µs) +
  router + launch overhead → target ≤ 60 µs/step at 256K, flat to 512K.

---

## 6. Milestones & acceptance criteria

### M1 — PyTorch golden reference + YaRN RoPE extension
**Deliverables:** `python/ssa/reference.py`, `python/ssa/rope_yarn.py`, `tests/test_reference.py`.
- Dense reference: pool → route → mask → `softmax` over the selected set, fp32 and fp64, fully vectorized.
- `reference(topk=nb)` must equal `torch.nn.functional.scaled_dot_product_attention(is_causal=True)`.
- YaRN: `rope_theta=1e6`, `d=64`, factor `s=8` (32K→256K), `mscale = 0.1·ln(s)+1`.

```
inv_freq_i = θ^(-2i/d)
ramp_i     = clamp((i − i_low)/(i_high − i_low), 0, 1)
inv_freq'_i = inv_freq_i · (1 − ramp_i + ramp_i/s)
q,k ← mscale · RoPE_{inv_freq'}(q,k)
i_low/high from  yarn_find_correction_dim(β_fast=32, β_slow=1, d, θ, L')
```
**Acceptance:** (a) reference == SDPA at 4K, `atol=1e-5` fp32 / `1e-9` fp64; (b) YaRN at the native length with
`s=1` is bit-identical to HF RoPE; (c) at 64K context, NIAH single-needle accuracy with YaRN ≥ 8/10 vs ≤ 2/10
without; (d) no NaN/Inf on 128K synthetic input.

### M2 — Naive scalar CUDA kernels
**Deliverables:** `block_pool.cu`, `block_topk.cu`, `sparse_flash_attn.cu` scalar versions.
- One thread per output element, fp32 accumulation, no smem, no tensor cores.
**Acceptance:** `torch.allclose` vs M1 fp32 with `atol=1e-2, rtol=1e-2` for
`n ∈ {1K, 4K, 16K}`, `k ∈ {1, 8, 32}`, `W=256`, `GQA 7:2`, `d=64`; top-k indices identical to the dense
reference (exact selector); dense-equivalence gate (`k = nb`) passes at `n=4K`.

### M3 — Tiled + `cp.async` + Tensor Core optimization
**Deliverables:** optimized prefill and decode kernels (§5.3, §5.4).
**Acceptance:**
- Same `atol=1e-2` correctness as M2, plus `n=128K` spot checks.
- No register spills (`-Xptxas -v`), 0 shared-memory bank conflicts (ncu), achieved occupancy ≥ 1 CTA/SM.
- Prefill: ≥ 8× FA2-equivalent dense latency at 128K, ≥ 15× at 256K (0.5B, measure against PyTorch SDPA).
- Decode: ≤ 60 µs/token at 256K with `k=32`, and ≤ 1.3× growth from 256K to 512K.

### M4 — Lightweight attention-alignment fine-tuning (LoRA/MSE)
**Deliverables:** `python/ssa/finetune_align.py`.
- LoRA rank 16 on `q,k,v,o` projections; seq 8K; batch 1; grad checkpointing; bf16 weights, fp32 master for LoRA.
- Loss: `L = CE + α·(‖h_sparse − sg(h_dense)‖₁ + ‖h_dense − sg(h_sparse)‖₁)` (SmoothL1), α = 0.1.
- **Acceptance:** peak VRAM < 22 GB; NIAH@128K improves by ≥ 15 points over the untuned sparse model;
  held-out LM loss degrades < 2%.

### M5 — Benchmark suite
**Deliverables:** `benchmarks/bench_attention.py`, `bench_memory.py`, `bench_niah.py`, `ncu_profile.sh`, report.
- Latency & VRAM vs PyTorch SDPA at 32K/128K/256K/512K (0.5B and 1.5B), `k ∈ {8,16,32,64}`.
- NIAH (depth sweep 0–100%, 1 and 3 needles) at 32K–512K, plus the YaRN comparison.
- ncu: DRAM throughput, tensor-pipe utilization, smem throughput/conflicts, occupancy, L2 hit rate.
- **Acceptance:** log-log latency slope ≤ 1.2 (sub-quadratic); NIAH ≥ 90% at 256K; peak VRAM at 512K
  ≤ 8.5 GiB (0.5B) / ≤ 19 GiB (1.5B); 1M stretch demonstrated with pinned-host offload for 1.5B.

---

## 7. Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Routing quality collapses at 256K+ (frozen model, YaRN only) | High | M4 alignment; sweep `k`; NIAH gates per milestone |
| Top-k kernel becomes the bottleneck (documented in `jonsmirl/ssa`) | Medium | Warp radix select is O(nb); optional IVF/tree router as stretch |
| No wgmma/TMA on sm_86 → lower peak than Hopper | Certain | `mma.sync` + `cp.async`; report achieved TFLOPs honestly |
| VRAM overflow at 1M with 1.5B | High | Pinned-host KV offload with `cudaMemcpyAsync` on a copy stream, double-buffered |
| Numerical divergence (fp16 P, large logits) | Medium | fp32 `m,l,O`; `P` clamped to [0,1]; row-max before exp |
| Bank conflicts / spills in the fused kernel | Medium | Padding/swizzle scheme §5.3; `-Xptxas -v` gate in M3 |

---

## 8. Repository layout (scaffolded)

Repo root = the workspace directory:

```
.
├── PLAN.md
├── setup.py                  # CUDAExtension, -arch=sm_86
├── README.md
├── csrc/
│   ├── ssa_common.h          # constants, Params, BlockPoolView
│   ├── utils.cuh             # CUDA_CHECK, cp.async helpers, warp primitives
│   ├── block_pool.cu         # launch_block_pool
│   ├── block_topk.cu         # launch_block_topk (warp radix top-k)
│   ├── sparse_flash_attn.cu   # launch_sparse_flash_attn (prefill)
│   ├── sparse_flash_decode.cu# launch_sparse_flash_decode + combine
│   └── bindings.cpp          # pybind11
├── python/ssa/
│   ├── __init__.py
│   ├── config.py             # model configs + memory estimator
│   ├── reference.py          # M1 dense reference
│   ├── rope_yarn.py          # M1 YaRN
│   ├── kv_cache.py           # block-major cache
│   └── ops.py                # thin wrappers around the CUDA ops
├── tests/
│   ├── test_reference.py
│   ├── test_block_pool.py
│   ├── test_topk.py
│   └── test_sparse_attn.py
└── benchmarks/
    ├── bench_attention.py
    ├── bench_memory.py
    ├── bench_niah.py
    └── ncu_profile.sh
```

---

## 9. References

1. Subquadratic, *How SSA makes long context practical* (2026) and *SubQ-1.1-Small Technical Report*.
2. `github.com/jonsmirl/ssa` — SSA research reimplementation, paper and `FLOOR_PROGRAM.md`.
3. Shen et al., *SSA: Sparse Sparse Attention by Aligning Full and Sparse Attention Outputs in Feature Space*, ICML 2026, arXiv:2511.20102; code `github.com/zhenyi4/ssa`.
4. Yuan et al., *Native Sparse Attention (NSA)*, 2025; `github.com/fla-org/native-sparse-attention`.
5. Dao, *FlashAttention-2*, 2023.
6. Peng et al., *YaRN: Efficient Context Window Extension of LLMs*, 2023.
7. NVIDIA, *CUDA C++ Programming Guide* (Ampere `cp.async`, `mma.sync`, shared-memory layout).
