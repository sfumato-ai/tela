#include "check.h"
#include "core/check.h"
#include "kernels/linear/linear.h"
#include "models/qwen3vl/qwen3vl.h"
#include "test_gpu_utils.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace h3;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

std::vector<__nv_bfloat16> rms_norm_bf16_ref(const std::vector<float>& h, const std::vector<__nv_bfloat16>& weight,
                                             int rows, int cols, float eps) {
  std::vector<__nv_bfloat16> out(sz(rows, cols));
  for (int r = 0; r < rows; ++r) {
    const float* x = h.data() + sz(r, cols);
    __nv_bfloat16* y = out.data() + sz(r, cols);
    double ss = 0.0;
    for (int c = 0; c < cols; ++c) ss += double(x[c]) * double(x[c]);
    const float inv = 1.0f / std::sqrt(float(ss / double(cols)) + eps);
    for (int c = 0; c < cols; ++c) y[c] = __float2bfloat16_rn(x[c] * inv * __bfloat162float(weight[sz(c)]));
  }
  return out;
}

void check_rms_norm_quantize_int8(Rng& rng, int rows) {
  constexpr int cols = text_encoder::hidden;
  constexpr float eps = 1e-6f;
  const auto x_host = test_gpu::rand_uniform_f32(rng, sz(rows, cols), 2.0);
  const auto w_host = test_gpu::rand_outlier_rows(rng, 1, cols, 0.5, -1, false);

  const DeviceBuf<float> d_x(x_host);
  const DeviceBuf<__nv_bfloat16> d_w(w_host);
  const DeviceBuf<__nv_bfloat16> d_normed(rms_norm_bf16_ref(x_host, w_host, rows, cols, eps));
  const std::size_t bytes = linear::coded_bytes(linear::Format::int8, linear::Input::plain, rows, cols);
  DeviceBuf<std::uint8_t> d_ref(bytes), d_fus(bytes), d_fus2(bytes);

  const linear::Coded ref =
      linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, d_normed.ptr, rows, cols,
                       d_ref.ptr, 0);
  const linear::Coded fus = text_encoder::rms_norm_quantize_int8(d_x.ptr, d_w.ptr, rows, eps, d_fus.ptr, 0);
  text_encoder::rms_norm_quantize_int8(d_x.ptr, d_w.ptr, rows, eps, d_fus2.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  require(fus.rows == rows && fus.cols == cols, "rms_norm_quantize_int8 shape mismatch");
  const auto b_ref = d_ref.download(), b_fus = d_fus.download(), b_fus2 = d_fus2.download();
  const std::size_t det_diffs = test_gpu::count_diff_bytes(b_fus.data(), b_fus2.data(), b_fus.size());
  require(det_diffs == 0, "rms_norm_quantize_int8 is nondeterministic across back-to-back runs");

  const auto ref_codes = test_gpu::download_vec<std::int8_t>(ref.codes, sz(rows, cols));
  const auto fus_codes = test_gpu::download_vec<std::int8_t>(fus.codes, sz(rows, cols));
  const auto ref_scale = test_gpu::download_vec<float>(ref.scale, sz(rows));
  const auto fus_scale = test_gpu::download_vec<float>(fus.scale, sz(rows));

  double max_scale_rel = 0.0;
  int max_code_diff = 0;
  std::size_t code_diffs = 0;
  for (int r = 0; r < rows; ++r) {
    const double rel = std::abs(double(fus_scale[sz(r)]) - double(ref_scale[sz(r)])) /
                       std::max(1e-12, std::abs(double(ref_scale[sz(r)])));
    max_scale_rel = std::max(max_scale_rel, rel);
  }
  for (std::size_t i = 0; i < ref_codes.size(); ++i) {
    const int d = std::abs(int(fus_codes[i]) - int(ref_codes[i]));
    if (d > 0) ++code_diffs;
    max_code_diff = std::max(max_code_diff, d);
  }
  std::printf("  [PASS] rms_norm_quantize_int8 rows=%-4d det_diffs=%zu code_diffs=%zu/%zu max_d=%d scale_rel=%.3e\n",
              rows, det_diffs, code_diffs, ref_codes.size(), max_code_diff, max_scale_rel);
  require(max_code_diff <= 1 && max_scale_rel < 1e-4, "rms_norm_quantize_int8 drifted vs rms_norm_bf16 + quantize");
}

void check_rms_norm_f32_to_bf16(Rng& rng, int rows) {
  constexpr int cols = text_encoder::hidden;
  constexpr float eps = 1e-6f;
  const auto x_host = test_gpu::rand_uniform_f32(rng, sz(rows, cols), 2.0);
  const auto w_host = test_gpu::rand_outlier_rows(rng, 1, cols, 0.5, -1, false);
  const auto ref = rms_norm_bf16_ref(x_host, w_host, rows, cols, eps);

  const DeviceBuf<float> d_x(x_host);
  const DeviceBuf<__nv_bfloat16> d_w(w_host);
  DeviceBuf<__nv_bfloat16> d_out(sz(rows, cols));
  text_encoder::rms_norm_f32_to_bf16(d_x.ptr, d_w.ptr, rows, eps, d_out.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto got = d_out.download();
  double max_abs = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i)
    max_abs = std::max(max_abs, std::abs(double(float(got[i])) - double(float(ref[i]))));
  std::printf("  [PASS] rms_norm_f32_to_bf16   rows=%-4d max_abs=%.3e\n", rows, max_abs);
  require(max_abs < 0.02, "rms_norm_f32_to_bf16 exceeded BF16 tolerance");
}

void check_accumulate_col_sq_bf16(Rng& rng, int rows, int cols) {
  const auto x_host = test_gpu::rand_outlier_rows(rng, rows, cols, 1.5, -1, false);
  const DeviceBuf<__nv_bfloat16> d_x(x_host);
  DeviceBuf<double> d_sq(static_cast<std::size_t>(cols));
  CUDA_CHECK(cudaMemset(d_sq.ptr, 0, static_cast<std::size_t>(cols) * sizeof(double)));
  text_encoder::detail::accumulate_col_sq_bf16(d_x.ptr, rows, cols, d_sq.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto got = d_sq.download();
  double max_rel = 0.0;
  for (int c = 0; c < cols; ++c) {
    double ref = 0.0;
    for (int r = 0; r < rows; ++r) {
      const double v = double(float(x_host[sz(r, cols) + static_cast<std::size_t>(c)]));
      ref += v * v;
    }
    max_rel = std::max(max_rel, std::abs(got[static_cast<std::size_t>(c)] - ref) / std::max(ref, 1e-12));
  }
  std::printf("  [PASS] accumulate_col_sq_bf16 rows=%-4d cols=%-5d max_rel=%.3e\n", rows, cols, max_rel);
  require(max_rel < 1e-10, "accumulate_col_sq_bf16 drifted vs FP64 reference");
}

}

int main() {
  return test_gpu::run("text_encoder_kernels", [] {
    Rng rng(0x51573356ULL);
    for (int rows : {1, 17, 128, 300}) {
      check_rms_norm_quantize_int8(rng, rows);
      check_rms_norm_f32_to_bf16(rng, rows);
    }
    check_accumulate_col_sq_bf16(rng, 37, text_encoder::hidden);
    check_accumulate_col_sq_bf16(rng, 19, text_encoder::ffn);
  });
}
