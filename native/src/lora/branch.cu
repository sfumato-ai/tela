// Add LoRA low-rank products to a linear's output at run time: y += sum_i scale_i * (in(x) * A_i^T) * B_i^T.
// Also provides the shared strided BF16 GEMM and SwiGLU strip helper used by ref_branch.cu.
#include "lora/lora.h"
#include "lora/lora_internal.cuh"

#include "core/check.h"
#include "core/perf.h"
#include "core/config.h"
#include "core/math.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/input.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace h3::lora {

namespace {

constexpr std::size_t kAlign = 256;
constexpr int kSwigluStrip = 2048;  // 2048 x 14336 BF16 = 56 MiB (2 strips per 4096-row MLP chunk)

__global__ void __launch_bounds__(256)
    swiglu_strip_kernel(const __nv_bfloat16* __restrict__ fc1, int row_begin, int row_count, int cols,
                        __nv_bfloat16* __restrict__ out) {
  const std::size_t vecs_per_row = std::size_t(cols) / 8;
  const std::size_t total_vecs = std::size_t(row_count) * vecs_per_row;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_vecs) return;
  const int r = int(idx / vecs_per_row);
  const int c = int((idx % vecs_per_row) * 8);
  float v[8];
  linear::read_input8(linear::Input::swiglu, fc1, row_begin + r, c, cols, v);
  reinterpret_cast<uint4*>(out)[idx] = detail::pack8_bf16(v);
}

// Vectorized rank-1 dot product (e.g. RealismSlider): mid[row] = bf16(dot(x[row], a)), 1 warp per row, 0 spills.
__global__ void __launch_bounds__(256)
    rank1_dot_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ a,
                     __nv_bfloat16* __restrict__ mid, int rows, int cols) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= rows) return;
  const int vecs = cols >> 3;
  const auto* xr = reinterpret_cast<const uint4*>(x + std::size_t(warp) * cols);
  const auto* ar = reinterpret_cast<const uint4*>(a);
  float sum = 0.f;
  for (int v = lane; v < vecs; v += 32) {
    float xv[8], av[8];
    linear::unpack_bf16(xr[v], xv);
    linear::unpack_bf16(ar[v], av);
#pragma unroll
    for (int j = 0; j < 8; ++j) sum = fmaf(xv[j], av[j], sum);
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, mask);
  if (lane == 0) mid[warp] = __float2bfloat16_rn(sum);
}

// Vectorized rank-1 outer product accumulate: y[row, col] += (scale * mid[row]) * b[col] (8 BF16s/thread, 0 spills).
__global__ void __launch_bounds__(256)
    rank1_outer_add_kernel(const __nv_bfloat16* __restrict__ mid, const __nv_bfloat16* __restrict__ b,
                           __nv_bfloat16* __restrict__ y, int rows, int out_rows, float scale) {
  const std::size_t vecs_per_row = std::size_t(out_rows) >> 3;
  const std::size_t total = std::size_t(rows) * vecs_per_row;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = int(idx / vecs_per_row);
  const int vcol = int(idx % vecs_per_row);
  const float m_sc = __bfloat162float(mid[row]) * scale;
  float bv[8], yv[8];
  linear::unpack_bf16(reinterpret_cast<const uint4*>(b)[vcol], bv);
  linear::unpack_bf16(reinterpret_cast<const uint4*>(y)[idx], yv);
#pragma unroll
  for (int j = 0; j < 8; ++j) yv[j] = fmaf(m_sc, bv[j], yv[j]);
  reinterpret_cast<uint4*>(y)[idx] = detail::pack8_bf16(yv);
}

// Fallback strided BF16 GEMM when cuBLASLt returns no heuristic for an unusual small-rank shape.
__global__ void __launch_bounds__(256)
    small_gemm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                           __nv_bfloat16* __restrict__ y, int m, int n, int k, std::int64_t ldx, std::int64_t ldy,
                           float alpha, float beta) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(m) * n;
  if (idx >= total) return;
  const int row = int(idx / std::size_t(n));
  const int col = int(idx % std::size_t(n));
  const __nv_bfloat16* xr = x + std::size_t(row) * std::size_t(ldx);
  const __nv_bfloat16* wr = w + std::size_t(col) * std::size_t(k);
  float acc = 0.f;
  for (int i = 0; i < k; ++i) acc = fmaf(__bfloat162float(xr[i]), __bfloat162float(wr[i]), acc);
  float val = alpha * acc;
  __nv_bfloat16& dst = y[std::size_t(row) * std::size_t(ldy) + col];
  if (beta != 0.f) val += beta * __bfloat162float(dst);
  dst = __float2bfloat16_rn(val);
}

struct GemmKey {
  int dev, m, n, k;
  std::int64_t ldx, ldy;
  bool has_ws;
  bool operator==(const GemmKey&) const = default;
};

struct GemmKeyHash {
  std::size_t operator()(const GemmKey& g) const noexcept {
    std::size_t h = std::hash<int>{}(g.dev);
    auto mix = [&](std::int64_t v) { h ^= std::hash<std::int64_t>{}(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
    mix(g.m);
    mix(g.n);
    mix(g.k);
    mix(g.ldx);
    mix(g.ldy);
    mix(g.has_ws ? 1 : 0);
    return h;
  }
};

struct CachedAlgo {
  bool found = false;
  cublasLtMatmulAlgo_t algo{};
};

std::mutex g_algo_mu;
std::unordered_map<GemmKey, CachedAlgo, GemmKeyHash> g_algo_cache;

struct LtDescs {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  ~LtDescs() {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (c) cublasLtMatrixLayoutDestroy(c);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (op) cublasLtMatmulDescDestroy(op);
  }
};

void apply_factor(const Factors& f, const __nv_bfloat16* x, int m, int cols, int out_rows, __nv_bfloat16* y,
                  __nv_bfloat16* mid_buf, void* blas_ws, cudaStream_t stream) {
  if (f.rank == 1 && (cols % 8 == 0) && (out_rows % 8 == 0)) {
    rank1_dot_kernel<<<blocks_for(std::size_t(m) * 32, 256), 256, 0, stream>>>(x, f.a, mid_buf, m, cols);
    CUDA_CHECK(cudaGetLastError());
    const std::size_t vecs = std::size_t(m) * (out_rows >> 3);
    rank1_outer_add_kernel<<<blocks_for(vecs, 256), 256, 0, stream>>>(mid_buf, f.b, y, m, out_rows, f.scale);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  detail::bf16_gemm(x, f.a, mid_buf, m, f.rank, cols, cols, f.rank, 1.f, 0.f, blas_ws, detail::kBlasWsBytes, stream);
  detail::bf16_gemm(mid_buf, f.b, y, m, out_rows, f.rank, f.rank, out_rows, f.scale, 1.f, blas_ws, detail::kBlasWsBytes,
                    stream);
}

}  // namespace

namespace detail {

void swiglu_strip(const __nv_bfloat16* fc1, int row_begin, int row_count, int cols, __nv_bfloat16* out,
                  cudaStream_t stream) {
  if (row_count <= 0) return;
  const std::size_t total_vecs = std::size_t(row_count) * (std::size_t(cols) / 8);
  swiglu_strip_kernel<<<blocks_for(total_vecs, 256), 256, 0, stream>>>(fc1, row_begin, row_count, cols, out);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_gemm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int m, int n, int k,
               std::int64_t ldx, std::int64_t ldy, float alpha, float beta, void* ws, std::size_t ws_size,
               cudaStream_t stream) {
  if (m == 0 || n == 0 || k == 0) return;

  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));

  LtDescs d;
  linear::check_blas(cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "lora MatmulDescCreate");
  const cublasOperation_t trans = CUBLAS_OP_T;
  linear::check_blas(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)),
                     "lora TRANSA");
  linear::check_blas(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, k), "lora LayoutA");
  linear::check_blas(cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, ldx), "lora LayoutB");
  linear::check_blas(cublasLtMatrixLayoutCreate(&d.c, CUDA_R_16BF, n, m, ldy), "lora LayoutC");

  const GemmKey key{dev, m, n, k, ldx, ldy, ws != nullptr && ws_size > 0};
  CachedAlgo entry{};
  bool cached = false;
  {
    std::lock_guard<std::mutex> lock(g_algo_mu);
    const auto it = g_algo_cache.find(key);
    if (it != g_algo_cache.end()) {
      entry = it->second;
      cached = true;
    }
  }

  if (!cached) {
    linear::check_blas(cublasLtMatmulPreferenceCreate(&d.pref), "lora PrefCreate");
    if (ws && ws_size > 0)
      linear::check_blas(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                              &ws_size, sizeof(ws_size)),
                         "lora PrefWs");
    auto min_align = [](std::int64_t elems) -> std::uint32_t { return (elems * 2) % 16 == 0 ? 16u : 2u; };
    const std::uint32_t align_a = min_align(k), align_b = min_align(ldx), align_c = min_align(ldy);
    linear::check_blas(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                                                            &align_a, sizeof(align_a)),
                       "lora PrefAlignA");
    linear::check_blas(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                                                            &align_b, sizeof(align_b)),
                       "lora PrefAlignB");
    linear::check_blas(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                                                            &align_c, sizeof(align_c)),
                       "lora PrefAlignC");
    linear::check_blas(cublasLtMatmulPreferenceSetAttribute(d.pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
                                                            &align_c, sizeof(align_c)),
                       "lora PrefAlignD");
    cublasLtMatmulHeuristicResult_t pick{};
    int found = 0;
    const cublasStatus_t st =
        cublasLtMatmulAlgoGetHeuristic(linear::blas_handle(), d.op, d.a, d.b, d.c, d.c, d.pref, 1, &pick, &found);
    entry.found = (st == CUBLAS_STATUS_SUCCESS && found > 0);
    if (entry.found) entry.algo = pick.algo;
    std::lock_guard<std::mutex> lock(g_algo_mu);
    g_algo_cache.emplace(key, entry);
  }

  if (entry.found) {
    linear::check_blas(cublasLtMatmul(linear::blas_handle(), d.op, &alpha, w, d.a, x, d.b, &beta, y, d.c, y, d.c,
                                      &entry.algo, ws, ws_size, stream),
                       "lora Matmul");
    return;
  }

  perf::state().note("lora_scalar_gemm", "cublasLt heuristic missed; scalar small_gemm_bf16_kernel");
  const std::size_t total = std::size_t(m) * n;
  small_gemm_bf16_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(x, w, y, m, n, k, ldx, ldy, alpha, beta);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace detail

std::size_t branch_scratch_bytes(std::span<const Factors> factors, int rows) {
  if (factors.empty() || rows <= 0) return 0;
  int max_rank = 0;
  for (const Factors& f : factors) max_rank = std::max(max_rank, f.rank);
  if (max_rank <= 0) return 0;
  const int swiglu_strip = std::min(rows, kSwigluStrip);
  const std::size_t act_bytes = round_up(std::size_t(swiglu_strip) * model::ffn * sizeof(__nv_bfloat16), kAlign);
  const std::size_t mid_bytes = round_up(std::size_t(rows) * max_rank * sizeof(__nv_bfloat16), kAlign);
  return act_bytes + mid_bytes + detail::kBlasWsBytes;
}

void branch(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
            __nv_bfloat16* y, void* scratch, cudaStream_t stream) {
  if (factors.empty() || rows <= 0) return;
  int max_rank = 0;
  for (const Factors& f : factors) max_rank = std::max(max_rank, f.rank);
  if (max_rank <= 0) return;
  if (!scratch) throw std::runtime_error("lora branch: scratch buffer is null");

  const int swiglu_strip_cap = std::min(rows, kSwigluStrip);
  const std::size_t act_bytes = round_up(std::size_t(swiglu_strip_cap) * model::ffn * sizeof(__nv_bfloat16), kAlign);
  const std::size_t mid_bytes = round_up(std::size_t(rows) * max_rank * sizeof(__nv_bfloat16), kAlign);

  auto* base = static_cast<std::byte*>(scratch);
  auto* act_buf = reinterpret_cast<__nv_bfloat16*>(base);
  auto* mid_buf = reinterpret_cast<__nv_bfloat16*>(base + act_bytes);
  void* blas_ws = base + act_bytes + mid_bytes;

  if (input == linear::Input::plain) {
    for (const Factors& f : factors) {
      if (f.rank <= 0 || f.scale == 0.f) continue;
      if (!f.a || !f.b) throw std::runtime_error("lora branch: null factor pointer");
      if (f.out_rows <= 0) throw std::runtime_error("lora branch: factor out_rows must be positive");
      apply_factor(f, x, rows, cols, f.out_rows, y, mid_buf, blas_ws, stream);
    }
    return;
  }

  if (cols % 8 != 0) throw std::runtime_error("lora branch: swiglu cols must be divisible by 8");
  const int max_swiglu_rows = std::max(1, int(act_bytes / (std::size_t(cols) * sizeof(__nv_bfloat16))));
  const int strip = std::min(rows, max_swiglu_rows);
  for (int r0 = 0; r0 < rows; r0 += strip) {
    const int m = std::min(strip, rows - r0);
    detail::swiglu_strip(x, r0, m, cols, act_buf, stream);
    for (const Factors& f : factors) {
      if (f.rank <= 0 || f.scale == 0.f) continue;
      if (!f.a || !f.b) throw std::runtime_error("lora branch: null factor pointer");
      if (f.out_rows <= 0) throw std::runtime_error("lora branch: factor out_rows must be positive");
      apply_factor(f, act_buf, m, cols, f.out_rows, y + std::size_t(r0) * f.out_rows, mid_buf, blas_ws, stream);
    }
  }
}

}  // namespace h3::lora
