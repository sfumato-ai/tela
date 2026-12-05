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
#include <library_types.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::lora {
namespace {

constexpr std::size_t kAlign = 256;
constexpr int kSwigluStrip = 1536;
constexpr int kPlainStrip = 4096;
constexpr int kNormThreads = 256, kWarp = 32, kVec = 8, kMaxNormVecs = 24;

__device__ __forceinline__ int find_mod(const norm::Range* ranges, int count, int row) {
  for (int r = 0; r < count; ++r)
    if (row >= ranges[r].begin && row < ranges[r].end) return ranges[r].mod;
  return 0;
}

__device__ __forceinline__ void load_f8(const float* p, float (&v)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0], b = reinterpret_cast<const float4*>(p)[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

template <bool HasResidual>
__global__ void __launch_bounds__(kNormThreads)
    norm_slice_kernel(uint4* __restrict__ h, const uint4* __restrict__ res_y, const float* __restrict__ res_gate,
                      const uint4* __restrict__ weight, float eps, const float* __restrict__ shift,
                      const float* __restrict__ scale, int stride, const norm::Range* __restrict__ ranges,
                      int range_count, int row_begin, int row_count, int width, uint4* __restrict__ out) {
  const int vectors = width / kVec, lane = threadIdx.x & 31;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, warps = (gridDim.x * blockDim.x) >> 5;
  for (int local = warp; local < row_count; local += warps) {
    const int row = row_begin + local;
    const std::size_t mod_off = std::size_t(find_mod(ranges, range_count, row)) * stride;
    uint4 held[kMaxNormVecs];
    float sum_sq = 0.f;
#pragma unroll
    for (int i = 0; i < kMaxNormVecs; ++i) {
      const int v = lane + i * kWarp;
      if (v >= vectors) continue;
      const std::size_t h_idx = std::size_t(row) * vectors + v;
      held[i] = h[h_idx];
      float a[8];
      linear::unpack_bf16(held[i], a);
      if constexpr (HasResidual) {
        float yv[8], gv[8];
        linear::unpack_bf16(res_y[h_idx], yv);
        load_f8(res_gate + mod_off + v * kVec, gv);
#pragma unroll
        for (int k = 0; k < kVec; ++k) a[k] = fmaf(yv[k], gv[k], a[k]);
        held[i] = detail::pack8_bf16(a);
        h[h_idx] = held[i];
        linear::unpack_bf16(held[i], a);
      }
#pragma unroll
      for (int k = 0; k < kVec; ++k) sum_sq = fmaf(a[k], a[k], sum_sq);
    }
#pragma unroll
    for (int offset = kWarp / 2; offset > 0; offset >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
    const float inv = rsqrtf(sum_sq / float(width) + eps);
#pragma unroll
    for (int i = 0; i < kMaxNormVecs; ++i) {
      const int v = lane + i * kWarp;
      if (v >= vectors) continue;
      float a[8], g[8], sh[8], sc[8], res[8];
      linear::unpack_bf16(held[i], a);
      linear::unpack_bf16(weight[v], g);
      load_f8(shift + mod_off + v * kVec, sh);
      load_f8(scale + mod_off + v * kVec, sc);
#pragma unroll
      for (int k = 0; k < kVec; ++k) res[k] = fmaf(a[k] * inv * g[k], 1.f + sc[k], sh[k]);
      out[std::size_t(local) * vectors + v] = detail::pack8_bf16(res);
    }
  }
}

__global__ void __launch_bounds__(256)
    gate_slice_kernel(uint4* __restrict__ h, const uint4* __restrict__ delta, const float* __restrict__ gate,
                      int stride, const norm::Range* __restrict__ ranges, int range_count, int row_begin,
                      int row_count, int width) {
  const std::size_t vecs = std::size_t(width) >> 3;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(row_count) * vecs) return;
  const int row = row_begin + int(idx / vecs), vcol = int(idx % vecs);
  const std::size_t h_idx = std::size_t(row) * vecs + vcol;
  float hv[8], dv[8], gv[8];
  linear::unpack_bf16(h[h_idx], hv);
  linear::unpack_bf16(delta[idx], dv);
  load_f8(gate + std::size_t(find_mod(ranges, range_count, row)) * stride + vcol * 8, gv);
#pragma unroll
  for (int j = 0; j < 8; ++j) hv[j] = fmaf(dv[j], gv[j], hv[j]);
  h[h_idx] = detail::pack8_bf16(hv);
}

__global__ void __launch_bounds__(256)
    swiglu_strip_kernel(const __nv_bfloat16* __restrict__ fc1, int row_begin, int row_count, int cols,
                        __nv_bfloat16* __restrict__ out) {
  const std::size_t vecs = std::size_t(cols) / 8;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(row_count) * vecs) return;
  float v[8];
  linear::read_input8(linear::Input::swiglu, fc1, row_begin + int(idx / vecs), int((idx % vecs) * 8), cols, v);
  reinterpret_cast<uint4*>(out)[idx] = detail::pack8_bf16(v);
}

__global__ void __launch_bounds__(256)
    rank1_dot_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ a,
                     __nv_bfloat16* __restrict__ mid, int rows, int cols) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= rows) return;
  const auto* xr = reinterpret_cast<const uint4*>(x + std::size_t(warp) * cols);
  const auto* ar = reinterpret_cast<const uint4*>(a);
  float sum = 0.f;
  for (int v = lane; v < (cols >> 3); v += 32) {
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

template <bool Accum, bool Gated>
__global__ void __launch_bounds__(256)
    rank1_outer_kernel(const __nv_bfloat16* __restrict__ mid, const __nv_bfloat16* __restrict__ b,
                       uint4* __restrict__ dst, const float* __restrict__ gate, int stride,
                       const norm::Range* __restrict__ ranges, int range_count, int row_begin, int rows,
                       int out_rows, float scale) {
  const std::size_t vecs = std::size_t(out_rows) >> 3;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * vecs) return;
  const int local = int(idx / vecs), vcol = int(idx % vecs);
  const float m_sc = __bfloat162float(mid[local]) * scale;
  float bv[8], yv[8];
  linear::unpack_bf16(reinterpret_cast<const uint4*>(b)[vcol], bv);
  const std::size_t dst_idx = Gated ? (std::size_t(row_begin + local) * vecs + vcol) : idx;
  if constexpr (Gated) {
    float gv[8];
    linear::unpack_bf16(dst[dst_idx], yv);
    load_f8(gate + std::size_t(find_mod(ranges, range_count, row_begin + local)) * stride + vcol * 8, gv);
#pragma unroll
    for (int j = 0; j < 8; ++j) yv[j] = fmaf(m_sc * bv[j], gv[j], yv[j]);
  } else if constexpr (Accum) {
    linear::unpack_bf16(dst[dst_idx], yv);
#pragma unroll
    for (int j = 0; j < 8; ++j) yv[j] = fmaf(m_sc, bv[j], yv[j]);
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) yv[j] = m_sc * bv[j];
  }
  dst[dst_idx] = detail::pack8_bf16(yv);
}

__global__ void __launch_bounds__(256)
    small_gemm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                           __nv_bfloat16* __restrict__ y, int m, int n, int k, std::int64_t ldx, std::int64_t ldy,
                           float alpha, float beta) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(m) * n) return;
  const int row = int(idx / std::size_t(n)), col = int(idx % std::size_t(n));
  const __nv_bfloat16 *xr = x + std::size_t(row) * ldx, *wr = w + std::size_t(col) * k;
  float acc = 0.f;
  for (int i = 0; i < k; ++i) acc = fmaf(__bfloat162float(xr[i]), __bfloat162float(wr[i]), acc);
  float val = alpha * acc;
  __nv_bfloat16& dst = y[std::size_t(row) * ldy + col];
  if (beta != 0.f) val += beta * __bfloat162float(dst);
  dst = __float2bfloat16_rn(val);
}

void apply_factor(const Factors& f, const __nv_bfloat16* x, int m, int cols, __nv_bfloat16* y, float beta,
                  const linear::Gate* gate, int gate_row, __nv_bfloat16* mid_buf, void* blas_ws, cudaStream_t stream) {
  if (!f.a || !f.b) throw std::runtime_error("lora branch: null factor pointer");
  if (f.out_rows <= 0) throw std::runtime_error("lora branch: factor out_rows must be positive");
  if (f.rank == 1 && (cols % 8 == 0) && (f.out_rows % 8 == 0)) {
    rank1_dot_kernel<<<blocks_for(std::size_t(m) * 32, 256), 256, 0, stream>>>(x, f.a, mid_buf, m, cols);
    CUDA_CHECK(cudaGetLastError());
    const unsigned blocks = blocks_for(std::size_t(m) * (f.out_rows >> 3), 256);
    if (gate)
      rank1_outer_kernel<true, true><<<blocks, 256, 0, stream>>>(
          mid_buf, f.b, reinterpret_cast<uint4*>(gate->h), gate->table, gate->stride, gate->ranges, gate->count,
          gate_row, m, f.out_rows, f.scale);
    else if (beta != 0.f)
      rank1_outer_kernel<true, false><<<blocks, 256, 0, stream>>>(
          mid_buf, f.b, reinterpret_cast<uint4*>(y), nullptr, 0, nullptr, 0, 0, m, f.out_rows, f.scale);
    else
      rank1_outer_kernel<false, false><<<blocks, 256, 0, stream>>>(
          mid_buf, f.b, reinterpret_cast<uint4*>(y), nullptr, 0, nullptr, 0, 0, m, f.out_rows, f.scale);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  detail::bf16_gemm(x, f.a, mid_buf, m, f.rank, cols, cols, f.rank, 1.f, 0.f, blas_ws, detail::kBlasWsBytes, stream);
  detail::bf16_gemm(mid_buf, f.b, y, m, f.out_rows, f.rank, f.rank, f.out_rows, f.scale, beta, blas_ws,
                    detail::kBlasWsBytes, stream);
}

struct BranchLayout {
  int max_rank = 0;
  int out_rows = 0;
  bool all_rank1 = false;
  bool direct_gate_rank1 = false;
  bool need_delta = false;
  std::size_t per_row_elems = 0;
  std::size_t act_bytes = 0;
  std::size_t mid_bytes = 0;
};

BranchLayout plan_branch(std::span<const Factors> factors, int rows, int cols, linear::Input input, bool gated) {
  BranchLayout l{};
  if (factors.empty() || rows <= 0) return l;
  l.all_rank1 = (cols > 0 && cols % 8 == 0);
  for (const Factors& f : factors) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    l.max_rank = std::max(l.max_rank, f.rank);
    l.out_rows = std::max(l.out_rows, f.out_rows);
    if (f.rank != 1 || (f.out_rows % 8 != 0)) l.all_rank1 = false;
  }
  if (l.max_rank <= 0) return l;
  const bool is_swiglu = (input == linear::Input::swiglu);
  l.direct_gate_rank1 = (gated && l.all_rank1);
  l.need_delta = (gated && !l.direct_gate_rank1);
  l.per_row_elems = (is_swiglu ? std::size_t(cols) : 0) + (l.need_delta ? std::size_t(l.out_rows) : 0);
  l.act_bytes = l.per_row_elems > 0
                    ? round_up(std::size_t(std::min(rows, kSwigluStrip)) * l.per_row_elems * sizeof(__nv_bfloat16), kAlign)
                    : 0;
  l.mid_bytes = round_up(std::size_t(std::min(rows, kPlainStrip)) * std::size_t(l.max_rank) * sizeof(__nv_bfloat16), kAlign);
  return l;
}

void run_branch(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
                __nv_bfloat16* y, const linear::Gate* gate, void* scratch, cudaStream_t stream) {
  const BranchLayout l = plan_branch(factors, rows, cols, input, gate != nullptr);
  if (l.max_rank <= 0) return;
  if (!scratch) throw std::runtime_error("lora branch: scratch buffer is null");
  const bool is_swiglu = (input == linear::Input::swiglu);
  if (is_swiglu && cols % 8 != 0) throw std::runtime_error("lora branch: swiglu cols must be divisible by 8");

  auto* base = static_cast<std::byte*>(scratch);
  auto* act = reinterpret_cast<__nv_bfloat16*>(base);
  auto* mid = reinterpret_cast<__nv_bfloat16*>(base + l.act_bytes);
  void* blas_ws = base + l.act_bytes + l.mid_bytes;

  const bool direct_gate_rank1 = l.direct_gate_rank1;
  const bool need_delta = l.need_delta;
  const int out_rows = l.out_rows;
  const int strip = l.per_row_elems > 0
                        ? std::min({rows, kPlainStrip, std::max(1, int(l.act_bytes / (l.per_row_elems * sizeof(__nv_bfloat16))))})
                        : std::min(rows, kPlainStrip);

  for (int r0 = 0; r0 < rows; r0 += strip) {
    const int m = std::min(strip, rows - r0);
    const __nv_bfloat16* in = x + std::size_t(r0) * cols;
    if (is_swiglu) { swiglu_strip(x, r0, m, cols, act, stream); in = act; }
    __nv_bfloat16* delta = is_swiglu ? (act + std::size_t(m) * cols) : act;
    bool first = true;
    for (const Factors& f : factors) {
      if (f.rank <= 0 || f.scale == 0.f) continue;
      if (direct_gate_rank1)
        apply_factor(f, in, m, cols, nullptr, 1.f, gate, gate->begin + r0, mid, blas_ws, stream);
      else if (need_delta)
        apply_factor(f, in, m, cols, delta, first ? 0.f : 1.f, nullptr, 0, mid, blas_ws, stream);
      else
        apply_factor(f, in, m, cols, y + std::size_t(r0) * f.out_rows, 1.f, nullptr, 0, mid, blas_ws, stream);
      first = false;
    }
    if (need_delta && !first) gate_slice(*gate, delta, gate->begin + r0, m, out_rows, stream);
  }
}

}

void norm_slice(const linear::Norm& norm, __nv_bfloat16* h, int row_begin, int row_count, int width,
                __nv_bfloat16* out, cudaStream_t stream) {
  if (row_count <= 0) return;
  const int grid = std::min(1024, std::max(1, div_up(row_count, kNormThreads / kWarp)));
  auto launch = [&]<bool Res>() {
    norm_slice_kernel<Res><<<grid, kNormThreads, 0, stream>>>(
        reinterpret_cast<uint4*>(h), Res ? reinterpret_cast<const uint4*>(norm.residual->y) : nullptr,
        Res ? norm.residual->gate : nullptr, reinterpret_cast<const uint4*>(norm.weight), norm.eps, norm.shift,
        norm.scale, norm.stride, norm.ranges, norm.count, row_begin, row_count, width, reinterpret_cast<uint4*>(out));
  };
  if (norm.residual) launch.template operator()<true>(); else launch.template operator()<false>();
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_strip(const __nv_bfloat16* fc1, int row_begin, int row_count, int cols, __nv_bfloat16* out,
                  cudaStream_t stream) {
  if (row_count <= 0) return;
  swiglu_strip_kernel<<<blocks_for(std::size_t(row_count) * (std::size_t(cols) / 8), 256), 256, 0, stream>>>(
      fc1, row_begin, row_count, cols, out);
  CUDA_CHECK(cudaGetLastError());
}

void gate_slice(const linear::Gate& gate, const __nv_bfloat16* delta, int row_begin, int row_count, int width,
                cudaStream_t stream) {
  if (row_count <= 0) return;
  gate_slice_kernel<<<blocks_for(std::size_t(row_count) * (std::size_t(width) >> 3), 256), 256, 0, stream>>>(
      reinterpret_cast<uint4*>(gate.h), reinterpret_cast<const uint4*>(delta), gate.table, gate.stride, gate.ranges,
      gate.count, row_begin, row_count, width);
  CUDA_CHECK(cudaGetLastError());
}

namespace detail {

void bf16_gemm(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* y, int m, int n, int k,
               std::int64_t ldx, std::int64_t ldy, float alpha, float beta, void* ws, std::size_t ws_bytes,
               cudaStream_t stream) {
  if (m == 0 || n == 0 || k == 0) return;
  const bool aligned16 = ((k * 2) % 16 == 0) && ((ldx * 2) % 16 == 0) && ((ldy * 2) % 16 == 0);
  const linear::DenseGemm g{
      .w = w, .x = x, .y = y, .m = m, .n = n, .k = k,
      .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F,
      .ldx = ldx, .ldy = ldy, .alpha = alpha, .beta = beta,
      .min_align = aligned16 ? 16u : 2u, .workspace = ws, .workspace_bytes = ws_bytes,
  };
  if (linear::try_dense_gemm(g, stream)) return;
  perf::state().note("lora_scalar_gemm", "cublasLt heuristic missed; scalar small_gemm_bf16_kernel");
  small_gemm_bf16_kernel<<<blocks_for(std::size_t(m) * n, 256), 256, 0, stream>>>(x, w, y, m, n, k, ldx, ldy, alpha, beta);
  CUDA_CHECK(cudaGetLastError());
}

}

std::size_t branch_scratch_bytes(std::span<const Factors> factors, int rows, int cols, linear::Input input,
                                 bool gated) {
  const BranchLayout l = plan_branch(factors, rows, cols, input, gated);
  if (l.max_rank <= 0) return 0;
  return l.act_bytes + l.mid_bytes + detail::kBlasWsBytes;
}

std::size_t branch_down_scratch_bytes(std::span<const Factors> factors, int rows) {
  if (factors.empty() || rows <= 0) return 0;
  std::size_t mid_bytes = 0;
  for (const Factors& f : factors) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    mid_bytes += round_up(std::size_t(rows) * std::size_t(f.rank) * sizeof(__nv_bfloat16), kAlign);
  }
  return mid_bytes > 0 ? (mid_bytes + detail::kBlasWsBytes) : 0;
}

int branch_down(std::span<const Factors> factors, const __nv_bfloat16* x, int rows, int cols,
                void* scratch, linear::SwiGLUBranch* out, int max_out, cudaStream_t stream) {
  if (factors.empty() || rows <= 0) return 0;
  std::size_t total_mid = 0;
  for (const Factors& f : factors) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    total_mid += round_up(std::size_t(rows) * std::size_t(f.rank) * sizeof(__nv_bfloat16), kAlign);
  }
  if (total_mid == 0) return 0;
  auto* base = static_cast<std::byte*>(scratch);
  void* blas_ws = base + total_mid;
  std::size_t off = 0;
  int count = 0;
  for (const Factors& f : factors) {
    if (f.rank <= 0 || f.scale == 0.f) continue;
    if (count >= max_out) throw std::runtime_error("lora branch_down: factor count exceeds limit");
    auto* mid = reinterpret_cast<__nv_bfloat16*>(base + off);
    off += round_up(std::size_t(rows) * std::size_t(f.rank) * sizeof(__nv_bfloat16), kAlign);
    detail::bf16_gemm(x, f.a, mid, rows, f.rank, cols, cols, f.rank, f.scale, 0.f, blas_ws, detail::kBlasWsBytes, stream);
    out[count++] = {.mid = mid, .up = f.b, .rank = f.rank};
  }
  return count;
}

void branch(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
            __nv_bfloat16* y, void* scratch, cudaStream_t stream) {
  run_branch(factors, input, x, rows, cols, y, nullptr, scratch, stream);
}

void branch_gate(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
                 const linear::Gate& gate, void* scratch, cudaStream_t stream) {
  run_branch(factors, input, x, rows, cols, nullptr, &gate, scratch, stream);
}

}
