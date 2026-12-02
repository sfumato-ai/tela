#include "check.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "int8_oracle.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "kernels/norm/norm.h"
#include "nvfp4_oracle.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::error_of;
using check::require;
using oracle::Buffer;
using oracle::Random;

const char* path_tag(linear::Path path) { return path == linear::Path::w4a8 ? "nvfp4a8" : "nvfp4"; }

std::vector<__nv_bfloat16> rand_bf16(Random& rng, std::size_t n, double scale = 1.0, double bias = 0.0) {
  std::vector<__nv_bfloat16> out(n);
  for (auto& v : out) v = __float2bfloat16_rn(float(bias + scale * rng.gaussian()));
  return out;
}

std::vector<float> rand_f32(Random& rng, std::size_t n, double scale = 1.0, double bias = 0.0) {
  std::vector<float> out(n);
  for (auto& v : out) v = float(bias + scale * rng.gaussian());
  return out;
}

std::vector<float> to_f32(const std::vector<__nv_bfloat16>& src) {
  std::vector<float> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = __bfloat162float(src[i]);
  return out;
}

double rel_l2_bf16(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref) {
  double err2 = 0.0, ref2 = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const float g = __bfloat162float(got[i]);
    require(std::isfinite(g), "non-finite BF16 output at index " + std::to_string(i));
    const double d = double(g) - ref[i];
    err2 += d * d;
    ref2 += ref[i] * ref[i];
  }
  return std::sqrt(err2 / std::max(ref2, 1e-24));
}

double rel_l2_f32(const std::vector<float>& got, const std::vector<float>& ref) {
  double err2 = 0.0, ref2 = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    require(std::isfinite(got[i]), "non-finite FP32 value at index " + std::to_string(i));
    const double d = double(got[i]) - double(ref[i]);
    err2 += d * d;
    ref2 += double(ref[i]) * double(ref[i]);
  }
  return std::sqrt(err2 / std::max(ref2, 1e-24));
}

int find_mod_host(const std::vector<norm::Range>& ranges, int row) {
  int mod = 0;
  for (const norm::Range& r : ranges)
    if (row >= r.begin && row < r.end) mod = r.mod;
  return mod;
}

void require_untouched_rows(const std::vector<__nv_bfloat16>& got, const std::vector<__nv_bfloat16>& init,
                            int total_rows, int skip_begin, int skip_rows, int cols, const char* what) {
  for (int r = 0; r < total_rows; ++r) {
    if (r >= skip_begin && r < skip_begin + skip_rows) continue;
    for (int c = 0; c < cols; ++c) {
      const std::size_t idx = std::size_t(r) * cols + c;
      require(std::memcmp(&got[idx], &init[idx], sizeof(__nv_bfloat16)) == 0,
              std::string(what) + " modified untouched row " + std::to_string(r));
    }
  }
}

struct TestWeight {
  Buffer<std::uint8_t> mem;
  Buffer<__nv_bfloat16> bias_dev;
  linear::Weight dev{};
  std::vector<std::uint8_t> qw, sw;
  float sw2 = 1.0f;
  std::vector<__nv_bfloat16> bias_h;

  TestWeight(Random& rng, int n, int k, int hadamard, float scale, bool has_bias, bool host_oracle)
      : mem(linear::nvfp4::weight_bytes(n, k)),
        bias_dev(has_bias ? std::size_t(n) : std::size_t(1)),
        dev(linear::nvfp4::place_weight(mem.pointer, n, k, hadamard)) {
    const std::vector<float> w_f32 = rand_f32(rng, std::size_t(n) * k, scale);
    if (host_oracle) {
      qw.resize(std::size_t(n) * (k / 2));
      sw.resize(std::size_t(n) * (k / 16));
      linear::nvfp4::quantize_host(w_f32.data(), n, k, qw.data(), sw.data(), &sw2, hadamard == 16, true);
    }
    Buffer<float> w_f32_dev(w_f32);
    linear::nvfp4::quantize_weight(w_f32_dev.pointer, dev, 0, true);
    CUDA_CHECK(cudaStreamSynchronize(0));
    if (has_bias) {
      bias_h = rand_bf16(rng, n, 0.2);
      CUDA_CHECK(cudaMemcpy(bias_dev.pointer, bias_h.data(), bias_h.size() * 2, cudaMemcpyHostToDevice));
      dev.bias = bias_dev.pointer;
    }
  }
};

TestWeight make_test_weight(Random& rng, int n, int k, int hadamard, float scale = 0.1f, bool has_bias = false,
                            bool host_oracle = true) {
  return TestWeight(rng, n, k, hadamard, scale, has_bias, host_oracle);
}

std::vector<__nv_bfloat16> quantize_to_host(linear::Path path, linear::Input input,
                                            const std::vector<__nv_bfloat16>& x_h, const linear::Weight& w, int m,
                                            int k) {
  Buffer<__nv_bfloat16> x_dev(x_h);
  Buffer<std::uint8_t> coded_mem(linear::coded_bytes(linear::Format::nvfp4, input, m, k, path));
  Buffer<__nv_bfloat16> y_dev(std::size_t(m) * w.rows);
  const linear::Coded coded =
      linear::quantize(linear::Format::nvfp4, path, input, x_dev.pointer, m, k, coded_mem.pointer, 0, &w);
  linear::multiply(linear::Format::nvfp4, path, coded, w, y_dev.pointer, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  return y_dev.download();
}

std::vector<double> gemm_ref(linear::Path path, const std::vector<float>& x_f32, const TestWeight& w, int m, int n,
                             int k, bool use_h16) {
  std::vector<double> y_ref(std::size_t(m) * n);
  if (path == linear::Path::w4a8) {
    std::vector<std::uint8_t> qx(std::size_t(m) * k), sx(std::size_t(m) * (k / 32));
    linear::nvfp4::quantize_mxfp8_rows_host(x_f32.data(), m, k, qx.data(), sx.data(), use_h16);
    linear::nvfp4::gemm_a8_reference_host(qx.data(), sx.data(), w.qw.data(), w.sw.data(), w.sw2, m, n, k, y_ref.data());
  } else {
    std::vector<std::uint8_t> qx(std::size_t(m) * (k / 2)), sx(std::size_t(m) * (k / 16));
    std::vector<float> sx2(m);
    linear::nvfp4::quantize_rows_host(x_f32.data(), m, k, qx.data(), sx.data(), sx2.data(), use_h16, true);
    linear::nvfp4::gemm_reference_host(qx.data(), sx.data(), sx2.data(), w.qw.data(), w.sw.data(), w.sw2, m, n, k,
                                       y_ref.data());
  }
  if (!w.bias_h.empty()) {
    for (int mi = 0; mi < m; ++mi)
      for (int ni = 0; ni < n; ++ni) y_ref[std::size_t(mi) * n + ni] += double(__bfloat162float(w.bias_h[ni]));
  }
  return y_ref;
}

std::vector<double> host_swiglu(const std::vector<__nv_bfloat16>& dual, int rows, int half) {
  const int full = half * 2;
  std::vector<double> out(std::size_t(rows) * half);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < half; ++c) {
      const double g = __bfloat162float(dual[std::size_t(r) * full + c]);
      const double u = __bfloat162float(dual[std::size_t(r) * full + half + c]);
      out[std::size_t(r) * half + c] = (g / (1.0 + std::exp(-g))) * u;
    }
  }
  return out;
}

std::vector<float> host_rmsnorm(const std::vector<__nv_bfloat16>& x_init, int begin, int rows, int cols,
                                const std::vector<__nv_bfloat16>& w_norm, float eps, const std::vector<float>& shift_h,
                                const std::vector<float>& scale_h, int stride, const std::vector<norm::Range>& ranges,
                                const std::vector<__nv_bfloat16>* y_res = nullptr,
                                const std::vector<float>* gate_h = nullptr, std::vector<double>* x_res_ref = nullptr) {
  std::vector<float> out(std::size_t(rows) * cols);
  if (x_res_ref) x_res_ref->resize(std::size_t(rows) * cols);
  std::vector<double> hv(cols);
  for (int r = 0; r < rows; ++r) {
    const int row = begin + r;
    const int mod = find_mod_host(ranges, row);
    double sum_sq = 0.0;
    for (int c = 0; c < cols; ++c) {
      double v = double(__bfloat162float(x_init[std::size_t(row) * cols + c]));
      if (y_res && gate_h) {
        const double yv = double(__bfloat162float((*y_res)[std::size_t(row) * cols + c]));
        const double gv = double((*gate_h)[std::size_t(mod) * stride + c]);
        v = double(__bfloat162float(__float2bfloat16_rn(float(v + yv * gv))));
        if (x_res_ref) (*x_res_ref)[std::size_t(r) * cols + c] = v;
      }
      hv[c] = v;
      sum_sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / double(cols) + double(eps));
    for (int c = 0; c < cols; ++c) {
      const double wv = double(__bfloat162float(w_norm[c]));
      const double sh = double(shift_h[std::size_t(mod) * stride + c]);
      const double sc = double(scale_h[std::size_t(mod) * stride + c]);
      out[std::size_t(r) * cols + c] =
          __bfloat162float(__float2bfloat16_rn(float(hv[c] * inv_rms * wv * (1.0 + sc) + sh)));
    }
  }
  return out;
}

void verify_coded_nvfp4(const linear::Coded& coded, const std::vector<float>& ref_f32, int rows, int cols,
                        bool use_h16) {
  std::vector<std::uint8_t> qx_got(std::size_t(rows) * (cols / 2)), sx_got(std::size_t(rows) * (cols / 16));
  std::vector<std::uint8_t> sx_packed(std::size_t(linear::nvfp4::scale_k64_count(cols)) * coded.scale_stride * 4);
  std::vector<float> sx2_got(rows);
  CUDA_CHECK(cudaMemcpy(qx_got.data(), coded.codes, qx_got.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(sx_packed.data(), coded.block_scale, sx_packed.size(), cudaMemcpyDeviceToHost));
  linear::nvfp4::unpack_scales_host(sx_packed.data(), sx_got.data(), rows, cols);
  CUDA_CHECK(cudaMemcpy(sx2_got.data(), coded.scale, sx2_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

  std::vector<std::uint8_t> qx_ref(qx_got.size()), sx_ref(sx_got.size());
  std::vector<float> sx2_ref(rows), deq_got(std::size_t(rows) * cols), deq_ref(std::size_t(rows) * cols);
  linear::nvfp4::quantize_rows_host(ref_f32.data(), rows, cols, qx_ref.data(), sx_ref.data(), sx2_ref.data(), use_h16,
                                    true);
  for (int r = 0; r < rows; ++r) {
    linear::nvfp4::dequantize_host(qx_got.data() + std::size_t(r) * (cols / 2),
                                   sx_got.data() + std::size_t(r) * (cols / 16), sx2_got[r], 1, cols,
                                   deq_got.data() + std::size_t(r) * cols, use_h16);
    linear::nvfp4::dequantize_host(qx_ref.data() + std::size_t(r) * (cols / 2),
                                   sx_ref.data() + std::size_t(r) * (cols / 16), sx2_ref[r], 1, cols,
                                   deq_ref.data() + std::size_t(r) * cols, use_h16);
  }
  const double rel_q = rel_l2_f32(deq_got, deq_ref);
  require(rel_q < 5.0e-3,
          "NVFP4 quantize_norm coded mismatch at cols=" + std::to_string(cols) + ": rel_q=" + std::to_string(rel_q));
}

void test_gemm_shapes() {
  struct Case {
    const char* name;
    int m, n, k;
    bool bias;
  };
  const Case cases[] = {
      {"tiny_k64", 1, 64, 64, false},
      {"odd_m_n_k192", 17, 136, 192, true},
      {"tile_boundary", 128, 128, 256, false},
      {"non_mult_tile", 131, 264, 512, true},
      {"dit_qkv_slice", 145, 512, 5376, false},
  };
  Random rng{42};
  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
    for (const int hadamard : {0, 16}) {
      for (const Case& c : cases) {
        const TestWeight w = make_test_weight(rng, c.n, c.k, hadamard, 0.1f, c.bias);
        const std::vector<__nv_bfloat16> x_bf16 = rand_bf16(rng, std::size_t(c.m) * c.k);
        const std::vector<__nv_bfloat16> y_got = quantize_to_host(path, linear::Input::plain, x_bf16, w.dev, c.m, c.k);
        const std::vector<double> y_ref = gemm_ref(path, to_f32(x_bf16), w, c.m, c.n, c.k, hadamard == 16);
        const double rel = rel_l2_bf16(y_got, y_ref);
        std::printf("  [%-7s h=%-2d %-14s] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", path_tag(path), hadamard, c.name, c.m,
                    c.n, c.k, rel);
        require(rel < 5.0e-3,
                std::string(path_tag(path)) + " GEMM oracle mismatch on " + c.name + ": rel_l2=" + std::to_string(rel));
      }
    }
  }
}

void test_fused_swiglu() {
  Random rng{1337};
  const int m = 133, n_half = 272, n = n_half * 2, k = 512;
  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
    for (const int hadamard : {0, 16}) {
      TestWeight w = make_test_weight(rng, n, k, hadamard, 0.1f, false, false);
      Buffer<__nv_bfloat16> x_dev(rand_bf16(rng, std::size_t(m) * k));
      Buffer<std::uint8_t> cm(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, m, k, path));
      const linear::Coded coded = linear::quantize(linear::Format::nvfp4, path, linear::Input::plain, x_dev.pointer, m,
                                                   k, cm.pointer, 0, &w.dev);

      Buffer<__nv_bfloat16> y_full(std::size_t(m) * n), y_swi(std::size_t(m) * n_half);
      linear::multiply(linear::Format::nvfp4, path, coded, w.dev, y_full.pointer, 0);
      linear::multiply_swiglu(linear::Format::nvfp4, path, coded, w.dev, y_swi.pointer, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      const double rel_swi = rel_l2_bf16(y_swi.download(), host_swiglu(y_full.download(), m, n_half));
      std::printf("  [%-7s h=%-2d DualSwiGLU ] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", path_tag(path), hadamard, m, n, k,
                  rel_swi);
      require(rel_swi < 5.0e-3,
              std::string(path_tag(path)) + " DualSwiGLU mismatch: rel_l2=" + std::to_string(rel_swi));

      if (hadamard == 0) {
        Buffer<__nv_bfloat16> dummy_bias{std::size_t(n)};
        w.dev.bias = dummy_bias.pointer;
        require(!error_of([&] {
                  linear::multiply_swiglu(linear::Format::nvfp4, path, coded, w.dev, y_swi.pointer, 0);
                }).empty(),
                "DualSwiGLU must throw when w.bias != nullptr");
      }
    }
  }
}

void test_multiply_gate() {
  Random rng{2027};
  const int total_rows = 180, begin = 17, m = 133, n = 264, k = 512, stride = n + 8;
  const std::vector<norm::Range> ranges = {{0, 60, 0}, {60, 120, 1}, {120, total_rows, 2}};

  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
    for (const int hadamard : {0, 16}) {
      for (const bool has_bias : {false, true}) {
        const TestWeight w = make_test_weight(rng, n, k, hadamard, 0.1f, has_bias);
        const std::vector<__nv_bfloat16> x_bf16 = rand_bf16(rng, std::size_t(m) * k);
        const std::vector<__nv_bfloat16> h_init = rand_bf16(rng, std::size_t(total_rows) * n, 0.5);
        const std::vector<float> table_h = rand_f32(rng, std::size_t(3) * stride, 0.3, 0.4);

        Buffer<__nv_bfloat16> x_dev(x_bf16), h_dev(h_init);
        Buffer<float> table_dev(table_h);
        Buffer<norm::Range> ranges_dev(ranges);
        Buffer<std::uint8_t> coded_mem(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, m, k, path));
        const linear::Coded coded = linear::quantize(linear::Format::nvfp4, path, linear::Input::plain, x_dev.pointer,
                                                     m, k, coded_mem.pointer, 0, &w.dev);
        const linear::Gate gate{h_dev.pointer, table_dev.pointer, stride, ranges_dev.pointer, int(ranges.size()), begin};
        linear::multiply_gate(linear::Format::nvfp4, path, coded, w.dev, gate, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        const std::vector<__nv_bfloat16> h_got = h_dev.download();
        require_untouched_rows(h_got, h_init, total_rows, begin, m, n, "multiply_gate");

        const std::vector<double> y_ref = gemm_ref(path, to_f32(x_bf16), w, m, n, k, hadamard == 16);
        std::vector<__nv_bfloat16> h_slice(std::size_t(m) * n);
        std::vector<double> h_ref(std::size_t(m) * n);
        for (int r = 0; r < m; ++r) {
          const int h_row = begin + r;
          const int mod = find_mod_host(ranges, h_row);
          for (int c = 0; c < n; ++c) {
            const double yv = y_ref[std::size_t(r) * n + c];
            const double gv = double(table_h[std::size_t(mod) * stride + c]);
            const double hv = double(__bfloat162float(h_init[std::size_t(h_row) * n + c]));
            h_ref[std::size_t(r) * n + c] = hv + yv * gv;
            h_slice[std::size_t(r) * n + c] = h_got[std::size_t(h_row) * n + c];
          }
        }
        const double rel = rel_l2_bf16(h_slice, h_ref);
        std::printf("  [%-7s h=%-2d Gate b=%d ] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", path_tag(path), hadamard,
                    has_bias ? 1 : 0, m, n, k, rel);
        require(rel < 5.0e-3, std::string(path_tag(path)) + " multiply_gate mismatch: rel_l2=" + std::to_string(rel));
      }
    }
  }
}

void test_quantize_norm() {
  Random rng{31415};
  const int widths[] = {3072, 5376, 14336};
  const int total_rows = 40, begin = 7, rows = 25, n_out = 128;
  const float eps = 1e-6f;
  const std::vector<norm::Range> ranges = {{0, 20, 0}, {20, total_rows, 1}};

  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
    for (const int cols : widths) {
      const int stride = cols + 16;
      for (const int hadamard : {0, 16}) {
        const bool use_h16 = (hadamard == 16);
        for (const bool has_residual : {false, true}) {
          const std::vector<__nv_bfloat16> x_init = rand_bf16(rng, std::size_t(total_rows) * cols);
          const std::vector<__nv_bfloat16> w_norm = rand_bf16(rng, cols, 0.2, 0.8);
          const std::vector<float> shift_h = rand_f32(rng, std::size_t(2) * stride, 0.1);
          const std::vector<float> scale_h = rand_f32(rng, std::size_t(2) * stride, 0.2);
          const std::vector<__nv_bfloat16> y_res =
              has_residual ? rand_bf16(rng, std::size_t(total_rows) * cols, 0.5) : std::vector<__nv_bfloat16>(1);
          const std::vector<float> gate_h =
              has_residual ? rand_f32(rng, std::size_t(2) * stride, 0.2, 0.4) : std::vector<float>(1);

          Buffer<__nv_bfloat16> x_dev(x_init), w_norm_dev(w_norm), y_res_dev(y_res), y_dev(std::size_t(rows) * n_out);
          Buffer<float> shift_dev(shift_h), scale_dev(scale_h), gate_dev(gate_h);
          Buffer<norm::Range> ranges_dev(ranges);
          Buffer<std::uint8_t> coded_mem(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, rows, cols, path));

          const linear::Norm norm_cfg{
              w_norm_dev.pointer, eps, shift_dev.pointer, scale_dev.pointer, stride, ranges_dev.pointer,
              int(ranges.size()),
              has_residual ? std::optional<linear::Residual>(linear::Residual{y_res_dev.pointer, gate_dev.pointer})
                           : std::nullopt};
          const TestWeight w = make_test_weight(rng, n_out, cols, hadamard, 0.05f);
          const linear::Coded coded = linear::quantize_norm(linear::Format::nvfp4, path, norm_cfg, x_dev.pointer, begin,
                                                            rows, cols, coded_mem.pointer, 0, &w.dev);
          linear::multiply(linear::Format::nvfp4, path, coded, w.dev, y_dev.pointer, 0);
          CUDA_CHECK(cudaDeviceSynchronize());

          const std::vector<__nv_bfloat16> x_after = x_dev.download();
          const std::vector<__nv_bfloat16> y_got = y_dev.download();
          require_untouched_rows(x_after, x_init, total_rows, begin, has_residual ? rows : 0, cols, "quantize_norm");

          std::vector<double> x_res_ref;
          const std::vector<float> norm_ref_f32 =
              host_rmsnorm(x_init, begin, rows, cols, w_norm, eps, shift_h, scale_h, stride, ranges,
                           has_residual ? &y_res : nullptr, has_residual ? &gate_h : nullptr,
                           has_residual ? &x_res_ref : nullptr);

          if (has_residual) {
            std::vector<__nv_bfloat16> x_res_slice(std::size_t(rows) * cols);
            for (int r = 0; r < rows; ++r)
              std::copy_n(x_after.data() + std::size_t(begin + r) * cols, cols, x_res_slice.data() + std::size_t(r) * cols);
            const double rel_res = rel_l2_bf16(x_res_slice, x_res_ref);
            require(rel_res < 1.0e-4, "quantize_norm residual update mismatch: rel_l2=" + std::to_string(rel_res));
          }
          if (path == linear::Path::base) verify_coded_nvfp4(coded, norm_ref_f32, rows, cols, use_h16);

          const double rel_y = rel_l2_bf16(y_got, gemm_ref(path, norm_ref_f32, w, rows, n_out, cols, use_h16));
          std::printf("  [%-7s h=%-2d Norm r=%d ] rows=%-3d cols=%-5d rel_y=%.3e\n", path_tag(path), hadamard,
                      has_residual ? 1 : 0, rows, cols, rel_y);
          require(rel_y < 5.0e-3, std::string(path_tag(path)) + " quantize_norm GEMM mismatch at cols=" +
                                      std::to_string(cols) + ": rel_y=" + std::to_string(rel_y));
        }
      }
    }
  }
}

void test_quantize_swiglu() {
  Random rng{7777};
  const int m = 67, n = 128, k = 3072;
  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
    for (const int hadamard : {0, 16}) {
      const std::vector<__nv_bfloat16> x_dual = rand_bf16(rng, std::size_t(m) * 2 * k);
      const TestWeight w = make_test_weight(rng, n, k, hadamard, 0.05f);
      const std::vector<__nv_bfloat16> y_got = quantize_to_host(path, linear::Input::swiglu, x_dual, w.dev, m, k);

      const std::vector<double> swi_f64 = host_swiglu(x_dual, m, k);
      const std::vector<float> x_swi(swi_f64.begin(), swi_f64.end());
      const double rel = rel_l2_bf16(y_got, gemm_ref(path, x_swi, w, m, n, k, hadamard == 16));
      std::printf("  [%-7s h=%-2d Input::swiglu] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", path_tag(path), hadamard, m, n, k,
                  rel);
      require(rel < 5.0e-3,
              std::string(path_tag(path)) + " quantize(Input::swiglu) mismatch: rel_l2=" + std::to_string(rel));
    }
  }
}

void test_zero_roundtrip_and_guards() {
  Random rng{9001};
  const int m = 35, n = 128, k = 256;

  {
    Buffer<float> w_f32_dev(std::vector<float>(std::size_t(n) * k, 0.0f));
    Buffer<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k));
    const linear::Weight w_dev = linear::nvfp4::place_weight(w_mem.pointer, n, k);
    linear::nvfp4::quantize_weight(w_f32_dev.pointer, w_dev, 0);
    for (const __nv_bfloat16 b :
         quantize_to_host(linear::Path::base, linear::Input::plain, rand_bf16(rng, std::size_t(m) * k), w_dev, m, k)) {
      const float v = __bfloat162float(b);
      require(std::isfinite(v) && v == 0.0f, "all-zero weight produced non-zero or NaN output");
    }
  }

  const TestWeight w = make_test_weight(rng, n, k, 0);
  Buffer<std::uint8_t> sw_lin_dev(std::size_t(n) * (k / 16));
  Buffer<std::uint8_t> sw_pack_dev(std::size_t(linear::nvfp4::scale_k64_count(k)) * linear::nvfp4::scale_row_stride(n) * 4);
  linear::nvfp4::unpack_weight_scales(w.dev.block_scale, sw_lin_dev.pointer, n, k, 0);
  linear::nvfp4::pack_weight_scales(sw_lin_dev.pointer, sw_pack_dev.pointer, n, k, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  require(sw_lin_dev.download() == w.sw, "unpack_weight_scales disagrees with quantize_host");

  std::vector<__nv_bfloat16> x_h(std::size_t(m) * k, __float2bfloat16_rn(0.0f));
  for (int r = 0; r < m; ++r) {
    if (r == 0 || r == 17 || r == m - 1) continue;
    for (int blk = 0; blk < k / 16; ++blk) {
      if ((blk & 1) == 0) continue;
      for (int j = 0; j < 16; ++j) x_h[std::size_t(r) * k + blk * 16 + j] = __float2bfloat16_rn(float(rng.gaussian()));
    }
  }
  Buffer<__nv_bfloat16> x_dev(x_h), y_dev(std::size_t(m) * n);
  Buffer<std::uint8_t> cm(linear::nvfp4::coded_bytes(linear::Input::plain, m, k));
  const linear::Coded coded = linear::nvfp4::quantize(linear::Input::plain, x_dev.pointer, m, k, cm.pointer, 0, 0);
  linear::nvfp4::multiply(coded, w.dev, y_dev.pointer, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const std::vector<__nv_bfloat16> y_got = y_dev.download();
  for (const int zr : {0, 17, m - 1}) {
    for (int c = 0; c < n; ++c) {
      const float v = __bfloat162float(y_got[std::size_t(zr) * n + c]);
      require(std::isfinite(v) && v == 0.0f, "all-zero activation row produced non-zero or NaN");
    }
  }
  const double rel = rel_l2_bf16(y_got, gemm_ref(linear::Path::base, to_f32(x_h), w, m, n, k, false));
  std::printf("  [nvfp4 zero-blk/row   ] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", m, n, k, rel);
  require(rel < 5.0e-3, "NVFP4 zero-block/zero-row mismatch: rel_l2=" + std::to_string(rel));

  {
    const int zrows = 8, zcols = 3072;
    Buffer<__nv_bfloat16> zx_dev(std::vector<__nv_bfloat16>(std::size_t(zrows) * zcols, __float2bfloat16_rn(0.0f)));
    Buffer<__nv_bfloat16> zw_dev(std::vector<__nv_bfloat16>(zcols, __float2bfloat16_rn(1.0f)));
    Buffer<float> zs_dev(std::vector<float>(zcols, 0.0f)), zsc_dev(std::vector<float>(zcols, 0.0f));
    Buffer<norm::Range> zr_dev(std::vector<norm::Range>{{0, zrows, 0}});
    Buffer<std::uint8_t> zcm(linear::nvfp4::coded_bytes(linear::Input::plain, zrows, zcols));
    linear::Norm zn{zw_dev.pointer, 1e-6f, zs_dev.pointer, zsc_dev.pointer, zcols, zr_dev.pointer, 1, std::nullopt};
    const linear::Coded zc = linear::nvfp4::quantize_norm(zn, zx_dev.pointer, 0, zrows, zcols, zcm.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> zs2(zrows);
    CUDA_CHECK(cudaMemcpy(zs2.data(), zc.scale, zs2.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (float s : zs2) require(std::isfinite(s) && s > 0.0f, "all-zero quantize_norm produced invalid scale");
  }

  require(!error_of([&] { linear::nvfp4::multiply(coded, w.dev, nullptr, 0); }).empty(), "null y must throw");
  require(!error_of([&] { linear::nvfp4::multiply_gate(coded, w.dev, linear::Gate{}, 0); }).empty(),
          "null gate pointers must throw");
  linear::Coded bad_x = coded;
  bad_x.rows = -1;
  require(!error_of([&] { linear::nvfp4::multiply(bad_x, w.dev, y_dev.pointer, 0); }).empty(),
          "negative x.rows must throw");
  linear::Coded bad_h = coded;
  bad_h.hadamard = 16;
  require(!error_of([&] { linear::nvfp4::multiply(bad_h, w.dev, y_dev.pointer, 0); }).empty(),
          "mismatched hadamard must throw");

  Buffer<std::uint8_t> cm_a8(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, m, k, linear::Path::w4a8));
  const linear::Coded coded_a8 = linear::quantize(linear::Format::nvfp4, linear::Path::w4a8, linear::Input::plain,
                                                  x_dev.pointer, m, k, cm_a8.pointer, 0, &w.dev);
  require(!error_of([&] {
            linear::multiply(linear::Format::nvfp4, linear::Path::base, coded_a8, w.dev, y_dev.pointer, 0);
          }).empty(),
          "passing MXFP8 coded to Path::base NVFP4 GEMM must throw");
}

void test_calibrated_smooth_gemm() {
  Random rng{12345};
  const int m = 64, n = 256, k = 512;
  const float eps = 1e-6f;

  const std::size_t plain_bytes = linear::nvfp4::weight_bytes(n, k, false);
  const std::size_t smooth_bytes = linear::nvfp4::weight_bytes(n, k, true);
  require(smooth_bytes >= plain_bytes + std::size_t(k) * sizeof(__nv_bfloat16),
          "weight_bytes(n, k, true) must reserve smooth_scale storage");

  Buffer<std::uint8_t> w_cal_mem(smooth_bytes), w_rtn_mem(plain_bytes);
  const linear::Weight w_cal = linear::nvfp4::place_weight(w_cal_mem.pointer, n, k, 0, true);
  const linear::Weight w_rtn = linear::nvfp4::place_weight(w_rtn_mem.pointer, n, k, 0, false);
  require(w_cal.smooth_scale != nullptr && (reinterpret_cast<std::uintptr_t>(w_cal.smooth_scale) & 15u) == 0,
          "place_weight(..., true) must set 16-byte-aligned smooth_scale");
  require(w_rtn.smooth_scale == nullptr, "place_weight(..., false) must leave smooth_scale null");

  const std::vector<float> w_f32 = rand_f32(rng, std::size_t(n) * k, 0.05);
  const std::vector<__nv_bfloat16> x_in = rand_bf16(rng, std::size_t(m) * k);
  const std::vector<float> shift_h = rand_f32(rng, k, 0.05), scale_h = rand_f32(rng, k, 0.1);
  std::vector<__nv_bfloat16> w_norm(k);
  for (int c = 0; c < k; ++c) w_norm[c] = __float2bfloat16_rn((c % 32) == 0 ? 40.0f : 1.0f);

  const std::vector<norm::Range> ranges = {{0, m, 0}};
  const std::vector<float> x_norm_f32 = host_rmsnorm(x_in, 0, m, k, w_norm, eps, shift_h, scale_h, k, ranges);
  std::vector<__nv_bfloat16> x_norm(x_norm_f32.size());
  for (std::size_t i = 0; i < x_norm_f32.size(); ++i) x_norm[i] = __float2bfloat16_rn(x_norm_f32[i]);

  std::vector<__nv_bfloat16> x_rms(k);
  for (int c = 0; c < k; ++c) {
    double sum_sq = 0.0;
    for (int r = 0; r < m; ++r) sum_sq += double(x_norm_f32[std::size_t(r) * k + c]) * x_norm_f32[std::size_t(r) * k + c];
    x_rms[c] = __float2bfloat16_rn(std::max(float(std::sqrt(sum_sq / double(m))), 1e-5f));
  }

  std::vector<double> y_fp64(std::size_t(m) * n, 0.0);
  for (int mi = 0; mi < m; ++mi)
    for (int ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      for (int c = 0; c < k; ++c) acc += double(x_norm_f32[std::size_t(mi) * k + c]) * double(w_f32[std::size_t(ni) * k + c]);
      y_fp64[std::size_t(mi) * n + ni] = acc;
    }

  Buffer<float> w_f32_dev(w_f32), shift_dev(shift_h), scale_dev(scale_h);
  Buffer<__nv_bfloat16> x_rms_dev(x_rms), x_in_dev(x_in), w_norm_dev(w_norm);
  Buffer<norm::Range> ranges_dev(ranges);
  linear::nvfp4::calibrate_weight(w_f32_dev.pointer, x_rms_dev.pointer, w_cal, 0);
  linear::nvfp4::quantize_weight(w_f32_dev.pointer, w_rtn, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> sm_got(k);
  CUDA_CHECK(cudaMemcpy(sm_got.data(), w_cal.smooth_scale, sm_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  for (int c = 0; c < k; ++c) {
    const float s = __bfloat162float(sm_got[c]);
    require(std::isfinite(s) && s > 0.0f, "smooth_scale must be finite and positive at col " + std::to_string(c));
  }

  linear::Norm norm_cfg{w_norm_dev.pointer, eps, shift_dev.pointer, scale_dev.pointer, k, ranges_dev.pointer,
                        int(ranges.size()), std::nullopt};
  auto run_norm = [&](linear::Path path) {
    Buffer<std::uint8_t> cm(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, m, k, path));
    Buffer<__nv_bfloat16> y_dev(std::size_t(m) * n);
    const linear::Coded c = linear::quantize_norm(linear::Format::nvfp4, path, norm_cfg, x_in_dev.pointer, 0, m, k,
                                                  cm.pointer, 0, &w_cal);
    linear::multiply(linear::Format::nvfp4, path, c, w_cal, y_dev.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    return y_dev.download();
  };

  const std::vector<__nv_bfloat16> y_cal = quantize_to_host(linear::Path::base, linear::Input::plain, x_norm, w_cal, m, k);
  const std::vector<__nv_bfloat16> y_norm = run_norm(linear::Path::base);
  const std::vector<__nv_bfloat16> y_rtn = quantize_to_host(linear::Path::base, linear::Input::plain, x_norm, w_rtn, m, k);

  const double rel_cal = rel_l2_bf16(y_cal, y_fp64);
  const double rel_norm = rel_l2_bf16(y_norm, y_fp64);
  const double rel_rtn = rel_l2_bf16(y_rtn, y_fp64);
  std::vector<double> y_cal_f64(y_cal.size());
  for (std::size_t i = 0; i < y_cal.size(); ++i) y_cal_f64[i] = double(__bfloat162float(y_cal[i]));
  const double rel_norm_vs_plain = rel_l2_bf16(y_norm, y_cal_f64);

  std::printf("  [nvfp4 cal 40x-out   ] m=%-4d n=%-4d k=%-4d rtn=%.4f cal=%.4f norm=%.4f norm_vs_plain=%.3e\n", m, n, k,
              rel_rtn, rel_cal, rel_norm, rel_norm_vs_plain);
  require(rel_cal < 0.08, "calibrated NVFP4 GEMM rel_l2 too high: " + std::to_string(rel_cal));
  require(rel_norm < 0.08, "calibrated NVFP4 quantize_norm GEMM rel_l2 too high: " + std::to_string(rel_norm));
  require(rel_norm_vs_plain < 1.0e-2,
          "calibrated NVFP4 quantize_norm disagrees with plain quantize: " + std::to_string(rel_norm_vs_plain));
  require(rel_cal < rel_rtn && rel_norm < rel_rtn,
          "calibrated NVFP4 must strictly beat uncalibrated RTN on 40x outliers");

  const double rel_a8 = rel_l2_bf16(quantize_to_host(linear::Path::w4a8, linear::Input::plain, x_norm, w_cal, m, k), y_fp64);
  const double rel_a8_norm = rel_l2_bf16(run_norm(linear::Path::w4a8), y_fp64);
  std::printf("  [nvfp4a8 cal 40x-out ] m=%-4d n=%-4d k=%-4d a4=%.4f a8=%.4f a8_norm=%.4f\n", m, n, k, rel_cal, rel_a8,
              rel_a8_norm);
  require(rel_a8 < 0.06 && rel_a8 < rel_rtn,
          "NVFP4A8 must beat RTN and stay <6% on 40x outliers: rel_a8=" + std::to_string(rel_a8));
  require(rel_a8_norm < 0.06 && rel_a8_norm < rel_rtn,
          "NVFP4A8 quantize_norm must beat RTN and stay <6%: rel_a8_norm=" + std::to_string(rel_a8_norm));
}

void test_svd_rank32_gemm() {
  Random rng{202604};
  constexpr int r32 = linear::nvfp4::k_default_rank;
  struct Case {
    const char* name;
    int m, n, k;
    bool bias;
  };
  const Case cases[] = {
      {"odd_r32", 133, 264, 512, true},
      {"h3_qkv_r32", 65, 256, 5376, false},
  };

  for (const linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
    for (const int hadamard : {0, 16}) {
      for (const Case& c : cases) {
        Buffer<std::uint8_t> wm(linear::nvfp4::weight_bytes(c.n, c.k, false, r32));
        linear::Weight w = linear::nvfp4::place_weight(wm.pointer, c.n, c.k, hadamard, false, r32);
        const std::vector<float> w_f32 = rand_f32(rng, std::size_t(c.n) * c.k, 0.08);
        std::vector<std::uint8_t> qw(std::size_t(c.n) * (c.k / 2)), sw(std::size_t(c.n) * (c.k / 16));
        float sw2 = 1.0f;
        linear::nvfp4::quantize_host(w_f32.data(), c.n, c.k, qw.data(), sw.data(), &sw2, hadamard == 16, true);
        Buffer<float> w_f32_dev(w_f32);
        linear::nvfp4::quantize_weight(w_f32_dev.pointer, w, 0, true);

        const std::vector<__nv_bfloat16> lu_h = rand_bf16(rng, std::size_t(c.n) * r32, 0.15);
        const std::vector<__nv_bfloat16> ld_h = rand_bf16(rng, std::size_t(r32) * c.k, 0.15);
        CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(w.lora_up), lu_h.data(), lu_h.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(w.lora_down), ld_h.data(), ld_h.size() * 2, cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> bias_h;
        Buffer<__nv_bfloat16> bias_dev(c.bias ? std::size_t(c.n) : std::size_t(1));
        if (c.bias) {
          bias_h = rand_bf16(rng, c.n, 0.2);
          CUDA_CHECK(cudaMemcpy(bias_dev.pointer, bias_h.data(), bias_h.size() * 2, cudaMemcpyHostToDevice));
          w.bias = bias_dev.pointer;
        }

        const std::vector<__nv_bfloat16> x_bf16 = rand_bf16(rng, std::size_t(c.m) * c.k);
        Buffer<__nv_bfloat16> x_dev(x_bf16), y_dev(std::size_t(c.m) * c.n);
        Buffer<std::uint8_t> cm(linear::nvfp4::coded_bytes(linear::Input::plain, c.m, c.k, path, r32));
        const linear::Coded coded = linear::nvfp4::quantize(linear::Input::plain, x_dev.pointer, c.m, c.k, w, cm.pointer, 0, path);
        linear::nvfp4::multiply(coded, w, y_dev.pointer, 0, path);
        CUDA_CHECK(cudaDeviceSynchronize());

        const std::vector<float> x_f32 = to_f32(x_bf16);
        std::vector<double> y_ref(std::size_t(c.m) * c.n, 0.0);
        if (path == linear::Path::w4a8) {
          std::vector<std::uint8_t> qx(std::size_t(c.m) * c.k), sx(std::size_t(c.m) * (c.k / 32));
          linear::nvfp4::quantize_mxfp8_rows_host(x_f32.data(), c.m, c.k, qx.data(), sx.data(), hadamard == 16);
          linear::nvfp4::gemm_a8_reference_host(qx.data(), sx.data(), qw.data(), sw.data(), sw2, c.m, c.n, c.k, y_ref.data());
        } else {
          std::vector<std::uint8_t> qx(std::size_t(c.m) * (c.k / 2)), sx(std::size_t(c.m) * (c.k / 16));
          std::vector<float> sx2(c.m);
          linear::nvfp4::quantize_rows_host(x_f32.data(), c.m, c.k, qx.data(), sx.data(), sx2.data(), hadamard == 16, true);
          linear::nvfp4::gemm_reference_host(qx.data(), sx.data(), sx2.data(), qw.data(), sw.data(), sw2, c.m, c.n, c.k, y_ref.data());
        }
        const std::vector<float> lu_f = to_f32(lu_h), ld_f = to_f32(ld_h);
        linear::nvfp4::add_low_rank_host(x_f32.data(), ld_f.data(), lu_f.data(), c.m, c.n, c.k, r32, y_ref.data());
        if (c.bias) {
          for (int mi = 0; mi < c.m; ++mi)
            for (int ni = 0; ni < c.n; ++ni) y_ref[std::size_t(mi) * c.n + ni] += double(__bfloat162float(bias_h[ni]));
        }

        const double rel = rel_l2_bf16(y_dev.download(), y_ref);
        std::printf("  [%-7s r=32 h=%-2d %-10s] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", path_tag(path), hadamard, c.name, c.m, c.n, c.k, rel);
        require(rel < 5.0e-3, std::string(path_tag(path)) + " r=32 GEMM mismatch on " + c.name + ": rel_l2=" + std::to_string(rel));

        if (!c.bias && hadamard == 0) {
          Buffer<__nv_bfloat16> y_swi(std::size_t(c.m) * (c.n / 2));
          linear::nvfp4::multiply_swiglu(coded, w, y_swi.pointer, 0, path);
          CUDA_CHECK(cudaDeviceSynchronize());
          const double rel_swi = rel_l2_bf16(y_swi.download(), host_swiglu(y_dev.download(), c.m, c.n / 2));
          require(rel_swi < 5.0e-3, std::string(path_tag(path)) + " r=32 DualSwiGLU mismatch: rel_l2=" + std::to_string(rel_swi));

          linear::Coded bad_r = coded;
          bad_r.rank = 0;
          require(!error_of([&] { linear::nvfp4::multiply(bad_r, w, y_dev.pointer, 0, path); }).empty(),
                  "rank-32 weight with rank-0 coded must throw");
        }
      }
    }
  }
}

void test_fused_swiglu_quantize_a8() {
  Random rng{98765};
  constexpr int r32 = linear::nvfp4::k_default_rank;
  const int m = 135, k_fc1 = 512, k_fc2 = 512, n_fc1 = k_fc2 * 2, n_fc2 = 256;

  for (const int fc1_rank : {0, r32}) {
    for (const int fc2_rank : {0, r32}) {
      for (const int fc2_h : {0, 16}) {
        Buffer<std::uint8_t> w1_mem(linear::nvfp4::weight_bytes(n_fc1, k_fc1, false, fc1_rank));
        Buffer<std::uint8_t> w2_mem(linear::nvfp4::weight_bytes(n_fc2, k_fc2, true, fc2_rank));
        linear::Weight fc1 = linear::nvfp4::place_weight(w1_mem.pointer, n_fc1, k_fc1, 0, false, fc1_rank);
        linear::Weight fc2 = linear::nvfp4::place_weight(w2_mem.pointer, n_fc2, k_fc2, fc2_h, true, fc2_rank);

        Buffer<float> w1_f(rand_f32(rng, std::size_t(n_fc1) * k_fc1, 0.08));
        Buffer<float> w2_f(rand_f32(rng, std::size_t(n_fc2) * k_fc2, 0.08));
        linear::nvfp4::quantize_weight(w1_f.pointer, fc1, 0, true);
        linear::nvfp4::quantize_weight(w2_f.pointer, fc2, 0, true);

        std::vector<__nv_bfloat16> sm2_h(k_fc2);
        for (int c = 0; c < k_fc2; ++c) sm2_h[c] = __float2bfloat16_rn(0.5f + float(c % 7) * 0.4f);
        CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(fc2.smooth_scale), sm2_h.data(), sm2_h.size() * 2, cudaMemcpyHostToDevice));

        if (fc1_rank > 0) {
          const auto lu = rand_bf16(rng, std::size_t(n_fc1) * fc1_rank, 0.1);
          const auto ld = rand_bf16(rng, std::size_t(fc1_rank) * k_fc1, 0.1);
          CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(fc1.lora_up), lu.data(), lu.size() * 2, cudaMemcpyHostToDevice));
          CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(fc1.lora_down), ld.data(), ld.size() * 2, cudaMemcpyHostToDevice));
        }
        if (fc2_rank > 0) {
          const auto lu = rand_bf16(rng, std::size_t(n_fc2) * fc2_rank, 0.1);
          const auto ld = rand_bf16(rng, std::size_t(fc2_rank) * k_fc2, 0.1);
          CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(fc2.lora_up), lu.data(), lu.size() * 2, cudaMemcpyHostToDevice));
          CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(fc2.lora_down), ld.data(), ld.size() * 2, cudaMemcpyHostToDevice));
        }

        Buffer<__nv_bfloat16> x_dev(rand_bf16(rng, std::size_t(m) * k_fc1));
        Buffer<std::uint8_t> cm_x(linear::nvfp4::coded_bytes(linear::Input::plain, m, k_fc1, linear::Path::w4a8, fc1_rank));
        const linear::Coded cx =
            linear::nvfp4::quantize(linear::Input::plain, x_dev.pointer, m, k_fc1, fc1, cm_x.pointer, 0, linear::Path::w4a8);

        Buffer<__nv_bfloat16> mid_bf16(std::size_t(m) * k_fc2);
        Buffer<std::uint8_t> cm_ref(linear::nvfp4::coded_bytes(linear::Input::plain, m, k_fc2, linear::Path::w4a8, fc2_rank));
        linear::nvfp4::multiply_swiglu(cx, fc1, mid_bf16.pointer, 0, linear::Path::w4a8);
        const linear::Coded c_ref =
            linear::nvfp4::quantize(linear::Input::plain, mid_bf16.pointer, m, k_fc2, fc2, cm_ref.pointer, 0, linear::Path::w4a8);

        Buffer<std::uint8_t> cm_fused(linear::nvfp4::coded_bytes(linear::Input::plain, m, k_fc2, linear::Path::w4a8, fc2_rank));
        const std::size_t sc_bytes = linear::nvfp4::swiglu_quantize_a8_scratch_bytes(m, k_fc2, fc2_rank);
        Buffer<std::uint8_t> scratch(std::max<std::size_t>(sc_bytes, 256));
        const linear::Coded c_fused = linear::nvfp4::multiply_swiglu_quantize_a8(
            cx, fc1, fc2, cm_fused.pointer, fc2_rank > 0 ? scratch.pointer : nullptr, 0);

        Buffer<__nv_bfloat16> y_ref(std::size_t(m) * n_fc2), y_fused(std::size_t(m) * n_fc2);
        linear::nvfp4::multiply(c_ref, fc2, y_ref.pointer, 0, linear::Path::w4a8);
        linear::nvfp4::multiply(c_fused, fc2, y_fused.pointer, 0, linear::Path::w4a8);
        CUDA_CHECK(cudaDeviceSynchronize());

        const std::size_t code_bytes = std::size_t(m) * k_fc2;
        const std::size_t sf_bytes = std::size_t(linear::nvfp4::scale_k64_count(k_fc2)) * c_ref.scale_stride * 2;
        std::vector<std::uint8_t> codes_ref(code_bytes), codes_fused(code_bytes), sf_ref(sf_bytes), sf_fused(sf_bytes);
        CUDA_CHECK(cudaMemcpy(codes_ref.data(), c_ref.codes, code_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(codes_fused.data(), c_fused.codes, code_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sf_ref.data(), c_ref.block_scale, sf_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sf_fused.data(), c_fused.block_scale, sf_bytes, cudaMemcpyDeviceToHost));
        require(codes_fused == codes_ref, "multiply_swiglu_quantize_a8 MXFP8 codes must be bit-exact vs unfused");
        require(sf_fused == sf_ref, "multiply_swiglu_quantize_a8 UE8M0 scales must be bit-exact vs unfused");

        const auto y_ref_h = y_ref.download();
        std::vector<double> y_ref_f64(y_ref_h.size());
        for (std::size_t i = 0; i < y_ref_h.size(); ++i) y_ref_f64[i] = double(__bfloat162float(y_ref_h[i]));
        const double rel_y = rel_l2_bf16(y_fused.download(), y_ref_f64);
        std::printf("  [nvfp4a8 fused SwiGLU] r1=%-2d r2=%-2d h2=%-2d bit_exact_mxfp8=1 rel_y=%.3e\n", fc1_rank, fc2_rank,
                    fc2_h, rel_y);
        require(rel_y < 5.0e-3, "multiply_swiglu_quantize_a8 downstream GEMM mismatch: rel_y=" + std::to_string(rel_y));
      }
    }
  }
}

void test_hsvd_calibration_r32() {
  Random rng{54321};
  constexpr int r32 = linear::nvfp4::k_default_rank;
  const int m = 96, n = 256, k = 576;

  std::vector<float> w_f32 = rand_f32(rng, std::size_t(n) * k, 0.04);
  for (int r = 0; r < 16; ++r) {
    const std::vector<float> u = rand_f32(rng, n, 0.35);
    const std::vector<float> v = rand_f32(rng, k, 0.35);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < k; ++j) w_f32[std::size_t(i) * k + j] += u[i] * v[j];
  }

  std::vector<float> x_f32(std::size_t(m) * k);
  std::vector<__nv_bfloat16> x_bf16(std::size_t(m) * k);
  for (int mi = 0; mi < m; ++mi) {
    for (int c = 0; c < k; ++c) {
      const double g = rng.gaussian(), u = rng.gaussian();
      const double scale = (c < 8) ? 0.0 : ((c % 32 == 0) ? 35.0 : 1.0);
      const float val = float(scale * (g / (1.0 + std::exp(-g))) * u);
      x_bf16[std::size_t(mi) * k + c] = __float2bfloat16_rn(val);
      x_f32[std::size_t(mi) * k + c] = __bfloat162float(x_bf16[std::size_t(mi) * k + c]);
    }
  }
  std::vector<__nv_bfloat16> x_rms(k);
  for (int c = 0; c < k; ++c) {
    double s2 = 0.0;
    for (int mi = 0; mi < m; ++mi) s2 += double(x_f32[std::size_t(mi) * k + c]) * x_f32[std::size_t(mi) * k + c];
    x_rms[c] = __float2bfloat16_rn(float(std::sqrt(s2 / double(m))));
  }

  std::vector<double> y_fp64(std::size_t(m) * n, 0.0);
  for (int mi = 0; mi < m; ++mi)
    for (int ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      for (int c = 0; c < k; ++c) acc += double(x_f32[std::size_t(mi) * k + c]) * double(w_f32[std::size_t(ni) * k + c]);
      y_fp64[std::size_t(mi) * n + ni] = acc;
    }

  Buffer<float> w_dev(w_f32);
  Buffer<__nv_bfloat16> x_rms_dev(x_rms), x_dev(x_bf16);

  for (const int hadamard : {0, 16}) {
    Buffer<std::uint8_t> m_v1(linear::nvfp4::weight_bytes(n, k, true, 0));
    Buffer<std::uint8_t> m_v2a(linear::nvfp4::weight_bytes(n, k, true, r32));
    Buffer<std::uint8_t> m_v2b(linear::nvfp4::weight_bytes(n, k, true, r32));
    const linear::Weight w_v1 = linear::nvfp4::place_weight(m_v1.pointer, n, k, hadamard, true, 0);
    const linear::Weight w_v2a = linear::nvfp4::place_weight(m_v2a.pointer, n, k, hadamard, true, r32);
    const linear::Weight w_v2b = linear::nvfp4::place_weight(m_v2b.pointer, n, k, hadamard, true, r32);

    linear::nvfp4::calibrate_weight(w_dev.pointer, x_rms_dev.pointer, w_v1, 0);
    linear::nvfp4::calibrate_weight(w_dev.pointer, x_rms_dev.pointer, w_v2a, 0);
    linear::nvfp4::calibrate_weight(w_dev.pointer, x_rms_dev.pointer, w_v2b, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    require(m_v2a.download() == m_v2b.download(), "HSVD r=32 calibration must be bit-exact deterministic");

    for (const linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
      auto eval = [&](const linear::Weight& w) {
        Buffer<std::uint8_t> cm(linear::nvfp4::coded_bytes(linear::Input::plain, m, k, path, w.rank));
        Buffer<__nv_bfloat16> y_dev(std::size_t(m) * n);
        const linear::Coded c = linear::nvfp4::quantize(linear::Input::plain, x_dev.pointer, m, k, w, cm.pointer, 0, path);
        linear::nvfp4::multiply(c, w, y_dev.pointer, 0, path);
        CUDA_CHECK(cudaDeviceSynchronize());
        return rel_l2_bf16(y_dev.download(), y_fp64);
      };
      const double rel_v1 = eval(w_v1);
      const double rel_v2 = eval(w_v2a);
      const double drop_pct = 100.0 * (1.0 - rel_v2 / rel_v1);
      std::printf("  [%-7s h=%-2d HSVD r=32] v1_rel=%.4f v2_rel=%.4f drop=%.1f%%\n", path_tag(path), hadamard, rel_v1,
                  rel_v2, drop_pct);
      require(rel_v2 < rel_v1 * 0.70,
              std::string(path_tag(path)) + " HSVD r=32 must reduce rel_l2 by >=30% vs v1 (got " + std::to_string(drop_pct) + "%)");
    }
  }
}

void run_bench() {
  constexpr int r32 = linear::nvfp4::k_default_rank;
  struct Shape {
    const char* name;
    int m, n, k;
    bool swiglu;
  };
  const Shape shapes[] = {
      {"qkv_proj", 6144, 21504, 5376, false},
      {"out_proj", 6144, 5376, 7168, false},
      {"mlp_fc1", 6144, 28672, 5376, true},
      {"mlp_fc2", 6144, 5376, 14336, false},
  };
  auto time_ms = [](auto&& fn, int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0, 0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(t1, 0));
    CUDA_CHECK(cudaEventSynchronize(t1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    return double(ms) / iters;
  };

  for (const Shape& s : shapes) {
    Buffer<float> wf_dev(std::vector<float>(std::size_t(s.n) * s.k, 0.05f));
    Buffer<__nv_bfloat16> x_dev(std::vector<__nv_bfloat16>(std::size_t(s.m) * s.k, __float2bfloat16_rn(0.5f)));
    Buffer<__nv_bfloat16> w_norm(std::vector<__nv_bfloat16>(s.k, __float2bfloat16_rn(1.0f)));
    Buffer<float> shift_d(std::vector<float>(s.k, 0.0f)), scale_d(std::vector<float>(s.k, 0.0f));
    Buffer<norm::Range> ranges_d(std::vector<norm::Range>{{0, s.m, 0}});
    const linear::Norm norm_cfg{w_norm.pointer, 1e-6f, shift_d.pointer, scale_d.pointer, s.k, ranges_d.pointer, 1, std::nullopt};
    Buffer<__nv_bfloat16> y_dev(std::size_t(s.m) * (s.swiglu ? (s.n / 2) : s.n));

    Buffer<__nv_bfloat16> sm_one(std::vector<__nv_bfloat16>(std::size_t(s.k), __float2bfloat16_rn(1.0f)));
    for (const int rank : {0, r32}) {
      Buffer<std::uint8_t> wm(linear::nvfp4::weight_bytes(s.n, s.k, true, rank));
      const linear::Weight w = linear::nvfp4::place_weight(wm.pointer, s.n, s.k, 0, true, rank);
      linear::nvfp4::quantize_weight(wf_dev.pointer, w, 0, false);
      CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(w.smooth_scale), sm_one.pointer, std::size_t(s.k) * 2,
                            cudaMemcpyDeviceToDevice));
      if (rank > 0) {
        CUDA_CHECK(cudaMemset(const_cast<__nv_bfloat16*>(w.lora_up), 0, std::size_t(s.n) * rank * 2));
        CUDA_CHECK(cudaMemset(const_cast<__nv_bfloat16*>(w.lora_down), 0, std::size_t(rank) * s.k * 2));
      }
      Buffer<__nv_bfloat16> norm_out(rank > 0 ? std::size_t(s.m) * s.k : std::size_t(1));

      for (const linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
        Buffer<std::uint8_t> cm(linear::nvfp4::coded_bytes(linear::Input::plain, s.m, s.k, path, rank));
        const double q_ms = time_ms([&] {
          linear::nvfp4::quantize(linear::Input::plain, x_dev.pointer, s.m, s.k, w, cm.pointer, 0, path);
        });
        const double qn_ms = time_ms([&] {
          linear::nvfp4::quantize_norm(norm_cfg, x_dev.pointer, 0, s.m, s.k, w, cm.pointer,
                                       rank > 0 ? norm_out.pointer : nullptr, 0, path);
        });
        const linear::Coded c =
            linear::nvfp4::quantize(linear::Input::plain, x_dev.pointer, s.m, s.k, w, cm.pointer, 0, path);
        const double g_ms = time_ms([&] {
          if (s.swiglu) linear::nvfp4::multiply_swiglu(c, w, y_dev.pointer, 0, path);
          else linear::nvfp4::multiply(c, w, y_dev.pointer, 0, path);
        });
        const double tflops = (2.0 * double(s.m) * s.n * s.k) / (g_ms * 1e9);
        std::printf("  [bench %-7s r=%-2d %-8s] m=%-4d n=%-5d k=%-5d q=%.3fms qn=%.3fms gemm=%.3fms (%.1f TFLOP/s)\n",
                    path_tag(path), rank, s.name, s.m, s.n, s.k, q_ms, qn_ms, g_ms, tflops);
      }
    }
  }

  const int m = 6144, k1 = 5376, k2 = 14336, n1 = 28672, n2 = 5376;
  for (const int rank : {0, r32}) {
    const std::size_t wb1 = linear::nvfp4::weight_bytes(n1, k1, false, rank);
    const std::size_t wb2 = linear::nvfp4::weight_bytes(n2, k2, true, rank);
    Buffer<std::uint8_t> wm1(wb1);
    Buffer<std::uint8_t> wm2(wb2);
    const linear::Weight fc1 = linear::nvfp4::place_weight(wm1.pointer, n1, k1, 0, false, rank);
    const linear::Weight fc2 = linear::nvfp4::place_weight(wm2.pointer, n2, k2, 0, true, rank);
    CUDA_CHECK(cudaMemset(wm1.pointer, 0, wb1));
    CUDA_CHECK(cudaMemset(wm2.pointer, 0, wb2));
    const float one = 1.0f;
    CUDA_CHECK(cudaMemcpy(fc1.scale, &one, sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(fc2.scale, &one, sizeof(float), cudaMemcpyHostToDevice));
    Buffer<__nv_bfloat16> sm2_one(std::vector<__nv_bfloat16>(std::size_t(k2), __float2bfloat16_rn(1.0f)));
    CUDA_CHECK(cudaMemcpy(const_cast<__nv_bfloat16*>(fc2.smooth_scale), sm2_one.pointer, std::size_t(k2) * 2,
                          cudaMemcpyDeviceToDevice));
    Buffer<__nv_bfloat16> x1(std::vector<__nv_bfloat16>(std::size_t(m) * k1, __float2bfloat16_rn(0.5f)));
    Buffer<std::uint8_t> cm1(linear::nvfp4::coded_bytes(linear::Input::plain, m, k1, linear::Path::w4a8, rank));
    Buffer<__nv_bfloat16> mid(std::size_t(m) * k2);
    Buffer<std::uint8_t> cm2(linear::nvfp4::coded_bytes(linear::Input::plain, m, k2, linear::Path::w4a8, rank));
    const std::size_t sc_b = linear::nvfp4::swiglu_quantize_a8_scratch_bytes(m, k2, rank);
    Buffer<std::uint8_t> sc(std::max<std::size_t>(sc_b, 256));
    const linear::Coded cx =
        linear::nvfp4::quantize(linear::Input::plain, x1.pointer, m, k1, fc1, cm1.pointer, 0, linear::Path::w4a8);
    const double unfused_ms = time_ms([&] {
      linear::nvfp4::multiply_swiglu(cx, fc1, mid.pointer, 0, linear::Path::w4a8);
      linear::nvfp4::quantize(linear::Input::plain, mid.pointer, m, k2, fc2, cm2.pointer, 0, linear::Path::w4a8);
    });
    const double fused_ms = time_ms([&] {
      linear::nvfp4::multiply_swiglu_quantize_a8(cx, fc1, fc2, cm2.pointer, rank > 0 ? sc.pointer : nullptr, 0);
    });
    std::printf("  [bench nvfp4a8 SwiGLU->MXFP8 r=%-2d] unfused=%.3fms fused=%.3fms speedup=%.2fx (saved=%.3fms)\n", rank,
                unfused_ms, fused_ms, unfused_ms / fused_ms, unfused_ms - fused_ms);
  }
}

}

int main(int argc, char** argv) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    std::printf("kernels_linear_nvfp4: SKIP (no CUDA device)\n");
    return 77;
  }
  const gpu::Facts facts = gpu::read(0);
  if (!gpu::supported(linear::Format::nvfp4, facts)) {
    std::printf("kernels_linear_nvfp4: SKIP (requires Blackwell sm_120/sm_121, got sm_%d)\n", facts.cc);
    return 77;
  }
  bool bench = false;
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--bench") == 0) bench = true;
  return check::run("kernels_linear_nvfp4", [&] {
    test_gemm_shapes();
    test_fused_swiglu();
    test_multiply_gate();
    test_quantize_norm();
    test_quantize_swiglu();
    test_zero_roundtrip_and_guards();
    test_calibrated_smooth_gemm();
    test_svd_rank32_gemm();
    test_fused_swiglu_quantize_a8();
    test_hsvd_calibration_r32();
    if (bench) run_bench();
  });
}
