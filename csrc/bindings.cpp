// bindings.cpp - pybind11 entry points for the SSA CUDA ops.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "ssa_common.h"

// Launch declarations (implemented in the .cu files).
namespace ssa {
void launch_block_pool(const __half*, const __half*, BlockPoolView, int, int,
                       int, int, cudaStream_t);
void launch_block_topk(const __half*, BlockPoolView, uint16_t*, uint16_t*,
                       const Params&, cudaStream_t);
void launch_sparse_flash_attn(const __half*, const __half*, const __half*,
                             const uint16_t*, const uint16_t*, __half*,
                             const Params&, cudaStream_t);
void launch_sparse_flash_decode(const __half*, const __half*, const __half*,
                               const uint16_t*, const uint16_t*, __half*,
                               float*, float*, const Params&, int, cudaStream_t);
void launch_combine_decode(const float*, const float*, __half*, int, int, int,
                           cudaStream_t);
}  // namespace ssa

using ssa::BlockPoolView;
using ssa::Params;

static inline void check_half_cuda(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be CUDA");
  TORCH_CHECK(t.scalar_type() == torch::kHalf, name, " must be fp16");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

static Params make_params(int n_tokens, int n_q_heads, int n_kv_heads,
                          int head_dim, int topk, int window, double scale,
                          bool causal) {
  Params p{};
  p.n_tokens = n_tokens;
  p.n_q_heads = n_q_heads;
  p.n_kv_heads = n_kv_heads;
  p.head_dim = head_dim;
  p.block_size = ssa::kBlock;
  p.window = window;
  p.topk = topk;
  p.scale = static_cast<float>(scale);
  p.beta = 1.0f;
  p.causal = causal;
  return p;
}

// NOTE: the Python-facing ops are intentionally thin. Kernel bodies are
// scaffolded and land in M2/M3; tests are skipped until then.

std::vector<torch::Tensor> block_pool(torch::Tensor k, torch::Tensor v,
                                     int64_t n_kv_heads) {
  check_half_cuda(k, "k");
  check_half_cuda(v, "v");
  const int n_tokens = k.size(0);
  const int head_dim = (k.dim() == 3) ? k.size(2)
                                     : k.size(1) / n_kv_heads;
  const int n_blocks = (n_tokens + ssa::kBlock - 1) / ssa::kBlock;
  auto opts = k.options().dtype(torch::kFloat32);
  auto k_mean = torch::zeros({n_blocks, n_kv_heads, head_dim}, opts);
  auto k_var = torch::zeros({n_blocks, n_kv_heads, head_dim}, opts);
  auto v_mean = torch::zeros({n_blocks, n_kv_heads, head_dim}, opts);
  auto block_len = torch::zeros({n_blocks}, k.options().dtype(torch::kInt32));

  BlockPoolView pool{};
  pool.k_mean = k_mean.data_ptr<float>();
  pool.k_var = k_var.data_ptr<float>();
  pool.v_mean = v_mean.data_ptr<float>();
  pool.block_len = block_len.data_ptr<int32_t>();

  ssa::launch_block_pool(reinterpret_cast<const __half*>(k.data_ptr()),
                         reinterpret_cast<const __half*>(v.data_ptr()), pool,
                         n_tokens, static_cast<int>(n_kv_heads), head_dim,
                         ssa::kBlock, at::cuda::getCurrentCUDAStream());
  return {k_mean, k_var, v_mean, block_len};
}

std::vector<torch::Tensor> block_topk(torch::Tensor q, torch::Tensor k_mean,
                                     torch::Tensor k_var, int64_t topk,
                                     int64_t window) {
  check_half_cuda(q, "q");
  TORCH_CHECK(k_mean.is_cuda() && k_mean.scalar_type() == torch::kFloat,
              "k_mean must be CUDA fp32");
  const int n_tokens = q.size(0);
  const int n_q_heads = q.size(1);
  const int head_dim = q.size(2);
  const int n_kv_heads = k_mean.size(1);

  auto idx = torch::zeros({n_tokens, n_q_heads, topk},
                          q.options().dtype(torch::kUInt16));
  auto cnt = torch::zeros({n_tokens, n_q_heads},
                          q.options().dtype(torch::kUInt16));

  BlockPoolView pool{};
  pool.k_mean = k_mean.data_ptr<float>();
  pool.k_var = k_var.data_ptr<float>();
  pool.v_mean = nullptr;
  pool.block_len = nullptr;

  Params p = make_params(n_tokens, n_q_heads, n_kv_heads, head_dim,
                         static_cast<int>(topk), static_cast<int>(window),
                         1.0 / std::sqrt(static_cast<double>(head_dim)), true);
  ssa::launch_block_topk(reinterpret_cast<const __half*>(q.data_ptr()), pool,
                         reinterpret_cast<uint16_t*>(idx.data_ptr()),
                         reinterpret_cast<uint16_t*>(cnt.data_ptr()), p,
                         at::cuda::getCurrentCUDAStream());
  return {idx, cnt};
}

torch::Tensor sparse_attn(torch::Tensor q, torch::Tensor k_cache,
                         torch::Tensor v_cache, torch::Tensor block_idx,
                         torch::Tensor block_cnt, int64_t topk,
                         int64_t window) {
  check_half_cuda(q, "q");
  check_half_cuda(k_cache, "k_cache");
  check_half_cuda(v_cache, "v_cache");
  const int n_tokens = q.size(0);
  const int n_q_heads = q.size(1);
  const int head_dim = q.size(2);
  const int n_kv_heads = k_cache.size(2);

  auto out = torch::empty_like(q);
  Params p = make_params(n_tokens, n_q_heads, n_kv_heads, head_dim,
                         static_cast<int>(topk), static_cast<int>(window),
                         1.0 / std::sqrt(static_cast<double>(head_dim)), true);
  ssa::launch_sparse_flash_attn(
      reinterpret_cast<const __half*>(q.data_ptr()),
      reinterpret_cast<const __half*>(k_cache.data_ptr()),
      reinterpret_cast<const __half*>(v_cache.data_ptr()),
      reinterpret_cast<const uint16_t*>(block_idx.data_ptr()),
      reinterpret_cast<const uint16_t*>(block_cnt.data_ptr()),
      reinterpret_cast<__half*>(out.data_ptr()), p,
      at::cuda::getCurrentCUDAStream());
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("block_pool", &block_pool, "block-level key compression");
  m.def("block_topk", &block_topk, "causal top-k block routing");
  m.def("sparse_attn", &sparse_attn, "fused sparse flash attention (prefill)");
}
