#include "kernels/conv/conv1d.h"

#include "core/check.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace tela::kernels {

namespace {

constexpr std::uint32_t k_gemm_align_bytes = 16;
constexpr int k_max_transpose_stride = 16;

bool aligned16(const void* p) noexcept { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u; }

struct TransposePhase {
  int delta;
  int rem;
};

TransposePhase transpose_phase(int tap, int pad, int stride) noexcept {
  const int v = tap - pad;
  int delta = v / stride;
  int rem = v % stride;
  if (rem < 0) {
    rem += stride;
    --delta;
  }
  return {delta, rem};
}

void validate_seq_pair(const Seq1d& x, const float* weight, const Conv1dParams& p, const Seq1d& y, const char* op) {
  TELA_CHECK(x.data != nullptr && weight != nullptr && y.data != nullptr, std::string(op) + ": null tensor pointer");
  TELA_CHECK(x.rows > 0 && y.rows > 0 && x.streams > 0 && x.streams == y.streams, std::string(op) + ": invalid shape");
  TELA_CHECK(x.pad >= 0 && y.pad >= 0, std::string(op) + ": negative pad");
  TELA_CHECK(p.in_ch > 0 && p.out_ch > 0 && p.taps > 0 && p.stride >= 1 && p.dilation >= 1 && p.pad >= 0 &&
                 p.groups >= 1,
             std::string(op) + ": invalid params");
  TELA_CHECK(x.cols == p.in_ch && y.cols == p.out_ch, std::string(op) + ": channel mismatch");
  TELA_CHECK(p.in_ch % p.groups == 0 && p.out_ch % p.groups == 0, std::string(op) + ": channels not divisible by groups");
}

void run_gemm(const float* w, const float* x, float* y, const float* bias, int m, int n, int k,
              cublasComputeType_t compute, std::int64_t ldx, std::int64_t stride_x, std::int64_t ldy,
              std::int64_t stride_y, int batches, float beta, void* ws, std::size_t ws_bytes, cudaStream_t stream) {
  linear::DenseGemm g{};
  g.w = w;
  g.x = x;
  g.y = y;
  g.bias = bias;
  g.m = m;
  g.n = n;
  g.k = k;
  g.compute = compute;
  g.ldx = ldx;
  g.stride_x = stride_x;
  g.ldy = ldy;
  g.stride_y = stride_y;
  g.batches = batches;
  g.beta = beta;
  g.min_align = k_gemm_align_bytes;
  g.workspace = ws;
  g.workspace_bytes = ws_bytes;
  linear::dense_gemm(g, stream);
}

}

void conv1d(const Seq1d& x, const float* weight, const float* bias, const Conv1dParams& p, const Seq1d& y,
            void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
  validate_seq_pair(x, weight, p, y, "conv1d");

  const int left_need = p.pad;
  const std::int64_t max_row =
      std::int64_t(y.rows - 1) * p.stride + std::int64_t(p.taps - 1) * p.dilation - std::int64_t(p.pad);
  const int right_need = max_row >= x.rows ? int(max_row - x.rows + 1) : 0;

  const bool can_gemm = (p.groups == 1) && ((p.in_ch & 3) == 0) && ((p.out_ch & 3) == 0) && (x.pad >= left_need) &&
                        (x.pad >= right_need) && aligned16(x.at(0)) && aligned16(y.at(0)) && aligned16(weight) &&
                        (!bias || aligned16(bias));
  if (!can_gemm) {
    if (p.groups == 1) perf::state().note("conv1d_fallback", "scalar_non_gemm");
    grouped_conv1d_f32(x, weight, bias, p, y, stream);
    return;
  }

  const cublasComputeType_t compute = p.tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  constexpr std::size_t k_min_blas_ws = std::size_t(4) << 20;
  constexpr std::size_t k_col_cap = std::size_t(16) << 20;
  const std::size_t fused_w_bytes =
      round_up(std::size_t(p.taps) * std::size_t(p.out_ch) * std::size_t(p.in_ch) * sizeof(float), std::size_t(256));
  if (!p.tf32 && p.taps > 1 && workspace != nullptr && aligned16(workspace) &&
      fused_w_bytes + k_min_blas_ws <= workspace_bytes) {
    const int k_fused = p.taps * p.in_ch;
    if (p.dilation == 1 && p.stride >= p.taps) {
      auto* repacked_w = static_cast<float*>(workspace);
      repack_conv1d_taps_f32(weight, repacked_w, p.out_ch, p.in_ch, 0, 1, p.taps, false, stream);
      run_gemm(repacked_w, x.at(0) - std::ptrdiff_t(p.pad) * std::ptrdiff_t(x.cols), y.at(0), bias, y.rows, p.out_ch,
               k_fused, compute, std::int64_t(p.stride) * x.cols, std::int64_t(x.stride()), y.cols,
               std::int64_t(y.stride()), x.streams, p.accumulate ? 1.f : 0.f,
               static_cast<std::byte*>(workspace) + fused_w_bytes, workspace_bytes - fused_w_bytes, stream);
      return;
    }
    const std::size_t col_budget = std::min(workspace_bytes - fused_w_bytes - k_min_blas_ws, k_col_cap);
    const std::size_t row_bytes = std::size_t(x.streams) * std::size_t(k_fused) * sizeof(float);
    const int m_max = int(std::min<std::size_t>(std::size_t(y.rows), col_budget / std::max<std::size_t>(row_bytes, 1)));
    if (m_max >= std::min(y.rows, 64)) {
      auto* repacked_w = static_cast<float*>(workspace);
      repack_conv1d_taps_f32(weight, repacked_w, p.out_ch, p.in_ch, 0, 1, p.taps, false, stream);
      const std::size_t col_bytes = round_up(std::size_t(m_max) * row_bytes, std::size_t(256));
      auto* col_buf = reinterpret_cast<float*>(static_cast<std::byte*>(workspace) + fused_w_bytes);
      void* blas_ws = static_cast<std::byte*>(workspace) + fused_w_bytes + col_bytes;
      const std::size_t blas_ws_bytes = workspace_bytes - fused_w_bytes - col_bytes;
      for (int r0 = 0; r0 < y.rows; r0 += m_max) {
        const int mc = std::min(m_max, y.rows - r0);
        im2col_conv1d_f32(x, r0, mc, p.taps, p.stride, p.dilation, p.pad, col_buf, stream);
        run_gemm(repacked_w, col_buf, y.at(0, r0), bias, mc, p.out_ch, k_fused, compute, k_fused,
                 std::int64_t(mc) * k_fused, y.cols, std::int64_t(y.stride()), x.streams, p.accumulate ? 1.f : 0.f,
                 blas_ws, blas_ws_bytes, stream);
      }
      return;
    }
  }
  for (int tap = 0; tap < p.taps; ++tap) {
    run_gemm(weight + std::size_t(tap) * std::size_t(p.out_ch) * std::size_t(p.in_ch),
             x.at(0) + std::ptrdiff_t(tap * p.dilation - p.pad) * std::ptrdiff_t(x.cols), y.at(0),
             tap == 0 ? bias : nullptr, y.rows, p.out_ch, p.in_ch, compute, std::int64_t(p.stride) * x.cols,
             std::int64_t(x.stride()), y.cols, std::int64_t(y.stride()), x.streams, (tap > 0 || p.accumulate) ? 1.f : 0.f,
             workspace, workspace_bytes, stream);
  }
}

void conv_transpose1d(const Seq1d& x, const float* weight, const float* bias, const Conv1dParams& p, const Seq1d& y,
                      void* workspace, std::size_t workspace_bytes, cudaStream_t stream) {
  validate_seq_pair(x, weight, p, y, "conv_transpose1d");
  TELA_CHECK(p.groups == 1 && p.dilation == 1, "conv_transpose1d: only groups=1 and dilation=1 supported");

  int left_need = 0;
  int right_need = 0;
  for (int tap = 0; tap < p.taps; ++tap) {
    const auto [delta, r] = transpose_phase(tap, p.pad, p.stride);
    if (r >= y.rows) continue;
    const int m_r = div_up(y.rows - r, p.stride);
    if (delta > 0) left_need = std::max(left_need, delta);
    const int max_in = (m_r - 1) - delta;
    if (max_in >= x.rows) right_need = std::max(right_need, max_in - x.rows + 1);
  }

  const bool can_gemm = (p.stride <= k_max_transpose_stride) && (p.taps >= p.stride) && ((p.in_ch & 3) == 0) &&
                        ((p.out_ch & 3) == 0) && (x.pad >= left_need) && (x.pad >= right_need) &&
                        aligned16(x.at(0)) && aligned16(y.at(0)) && aligned16(weight) &&
                        (!bias || aligned16(bias));
  if (!can_gemm) {
    perf::state().note("conv_transpose1d_fallback", "scalar_non_gemm");
    transpose1d_f32(x, weight, bias, p, y, stream);
    return;
  }

  const cublasComputeType_t compute = p.tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
  constexpr std::size_t k_min_blas_ws = std::size_t(4) << 20;
  constexpr std::size_t k_col_cap = std::size_t(16) << 20;
  const std::size_t max_phase_taps = std::size_t(div_up(p.taps, p.stride));
  const std::size_t phase_w_bytes =
      round_up(max_phase_taps * std::size_t(p.out_ch) * std::size_t(p.in_ch) * sizeof(float), std::size_t(256));
  const std::size_t max_row_bytes = std::size_t(x.streams) * max_phase_taps * std::size_t(p.in_ch) * sizeof(float);
  const std::size_t avail_col =
      (phase_w_bytes + k_min_blas_ws < workspace_bytes) ? (workspace_bytes - phase_w_bytes - k_min_blas_ws) : 0;
  const std::size_t col_budget = std::min(avail_col, k_col_cap);
  const std::size_t max_rows_fit = col_budget / std::max<std::size_t>(max_row_bytes, 1);
  const bool fuse_phases = !p.tf32 && (max_phase_taps > 1) && workspace != nullptr && aligned16(workspace) &&
                           max_rows_fit >= std::size_t(std::min(div_up(y.rows, p.stride), 64)) && max_rows_fit >= 1;
  if (fuse_phases) {
    int phase_first[k_max_transpose_stride];
    int phase_count[k_max_transpose_stride] = {};
    int phase_delta_max[k_max_transpose_stride] = {};
    for (int r = 0; r < p.stride; ++r) phase_first[r] = -1;
    for (int tap = 0; tap < p.taps; ++tap) {
      const auto [delta, r] = transpose_phase(tap, p.pad, p.stride);
      if (phase_first[r] < 0) phase_first[r] = tap;
      ++phase_count[r];
      phase_delta_max[r] = delta;
    }
    auto* repacked_w = static_cast<float*>(workspace);
    auto* col_buf = reinterpret_cast<float*>(static_cast<std::byte*>(workspace) + phase_w_bytes);
    for (int r = 0; r < p.stride; ++r) {
      if (r >= y.rows || phase_count[r] == 0) continue;
      const int cnt = phase_count[r];
      const int m_r = div_up(y.rows - r, p.stride);
      if (cnt == 1) {
        run_gemm(weight + std::size_t(phase_first[r]) * std::size_t(p.out_ch) * std::size_t(p.in_ch),
                 x.at(0) - std::ptrdiff_t(phase_delta_max[r]) * std::ptrdiff_t(x.cols),
                 y.at(0) + std::ptrdiff_t(r) * std::ptrdiff_t(p.out_ch), bias, m_r, p.out_ch, p.in_ch, compute,
                 x.cols, std::int64_t(x.stride()), std::int64_t(p.stride) * y.cols, std::int64_t(y.stride()),
                 x.streams, p.accumulate ? 1.f : 0.f, workspace, workspace_bytes, stream);
        continue;
      }
      repack_conv1d_taps_f32(weight, repacked_w, p.out_ch, p.in_ch, phase_first[r], p.stride, cnt, true, stream);
      const int k_fused = cnt * p.in_ch;
      const std::size_t row_bytes = std::size_t(x.streams) * std::size_t(k_fused) * sizeof(float);
      const int m_max = int(std::min<std::size_t>(std::size_t(m_r), col_budget / std::max<std::size_t>(row_bytes, 1)));
      const std::size_t col_bytes = round_up(std::size_t(m_max) * row_bytes, std::size_t(256));
      void* blas_ws = static_cast<std::byte*>(workspace) + phase_w_bytes + col_bytes;
      const std::size_t blas_ws_bytes = workspace_bytes - phase_w_bytes - col_bytes;
      for (int m0 = 0; m0 < m_r; m0 += m_max) {
        const int mc = std::min(m_max, m_r - m0);
        im2col_transpose1d_f32(x, m0, mc, phase_delta_max[r], cnt, col_buf, stream);
        run_gemm(repacked_w, col_buf, y.at(0) + std::ptrdiff_t(r + m0 * p.stride) * std::ptrdiff_t(p.out_ch), bias, mc,
                 p.out_ch, k_fused, compute, k_fused, std::int64_t(mc) * k_fused, std::int64_t(p.stride) * y.cols,
                 std::int64_t(y.stride()), x.streams, p.accumulate ? 1.f : 0.f, blas_ws, blas_ws_bytes, stream);
      }
    }
    return;
  }
  bool phase_seen[k_max_transpose_stride] = {};
  for (int tap = 0; tap < p.taps; ++tap) {
    const auto [delta, r] = transpose_phase(tap, p.pad, p.stride);
    if (r >= y.rows) continue;
    const int m_r = div_up(y.rows - r, p.stride);
    const bool first = !phase_seen[r];
    phase_seen[r] = true;
    run_gemm(weight + std::size_t(tap) * std::size_t(p.out_ch) * std::size_t(p.in_ch),
             x.at(0) - std::ptrdiff_t(delta) * std::ptrdiff_t(x.cols),
             y.at(0) + std::ptrdiff_t(r) * std::ptrdiff_t(p.out_ch), first ? bias : nullptr, m_r, p.out_ch, p.in_ch,
             compute, x.cols, std::int64_t(x.stride()), std::int64_t(p.stride) * y.cols, std::int64_t(y.stride()),
             x.streams, (first && !p.accumulate) ? 0.f : 1.f, workspace, workspace_bytes, stream);
  }
}

void weight_norm_fold(const float* g, const float* v, int dim0, int dim1, int dim2, int norm_dim, float* out) {
  TELA_CHECK(g != nullptr && v != nullptr && out != nullptr, "weight_norm_fold: null pointer");
  TELA_CHECK(dim0 > 0 && dim1 > 0 && dim2 > 0, "weight_norm_fold: dims must be positive");
  TELA_CHECK(norm_dim >= 0 && norm_dim <= 2, "weight_norm_fold: norm_dim must be in [0, 2]");

  const std::size_t dims[3] = {std::size_t(dim0), std::size_t(dim1), std::size_t(dim2)};
  std::size_t outer = 1;
  for (int d = 0; d < norm_dim; ++d) outer *= dims[d];
  const std::size_t axis = dims[norm_dim];
  std::size_t inner = 1;
  for (int d = norm_dim + 1; d < 3; ++d) inner *= dims[d];
  const std::size_t outer_stride = axis * inner;

  for (std::size_t a = 0; a < axis; ++a) {
    double norm_sq = 0.0;
    for (std::size_t o = 0; o < outer; ++o) {
      const float* src = v + o * outer_stride + a * inner;
      for (std::size_t i = 0; i < inner; ++i) {
        const double val = double(src[i]);
        norm_sq += val * val;
      }
    }
    const double scale = norm_sq > 0.0 ? double(g[a]) / std::sqrt(norm_sq) : 0.0;
    for (std::size_t o = 0; o < outer; ++o) {
      const std::size_t base = o * outer_stride + a * inner;
      for (std::size_t i = 0; i < inner; ++i) out[base + i] = float(double(v[base + i]) * scale);
    }
  }
}

void pack_conv1d_weight(const float* src, float* dst, int out_ch, int in_per_group, int taps, bool transposed) {
  TELA_CHECK(src != nullptr && dst != nullptr, "pack_conv1d_weight: null pointer");
  TELA_CHECK(out_ch > 0 && in_per_group > 0 && taps > 0, "pack_conv1d_weight: dims must be positive");
  const std::size_t oc_n = std::size_t(out_ch);
  const std::size_t ic_n = std::size_t(in_per_group);
  const std::size_t t_n = std::size_t(taps);
  for (std::size_t t = 0; t < t_n; ++t) {
    float* dst_tap = dst + t * oc_n * ic_n;
    for (std::size_t o = 0; o < oc_n; ++o) {
      for (std::size_t i = 0; i < ic_n; ++i) {
        const std::size_t src_off = transposed ? ((i * oc_n + o) * t_n + t) : ((o * ic_n + i) * t_n + t);
        dst_tap[o * ic_n + i] = src[src_off];
      }
    }
  }
}

}
