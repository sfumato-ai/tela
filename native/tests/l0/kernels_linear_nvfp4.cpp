#include "check.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "int8_oracle.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/norm/norm.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::require;
using oracle::Buffer;
using oracle::Random;

double gaussian(Random& rng) {
  return (rng.uniform() + rng.uniform() + rng.uniform() + rng.uniform() - 2.0) * std::sqrt(3.0);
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
  for (const norm::Range& r : ranges) {
    if (row >= r.begin && row < r.end) mod = r.mod;
  }
  return mod;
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
  for (const int hadamard : {0, 16}) {
    const bool use_h16 = (hadamard == 16);
    for (const Case& c : cases) {
      std::vector<float> w_f32(std::size_t(c.n) * c.k);
      for (auto& v : w_f32) v = float(gaussian(rng) * 0.1);
      std::vector<std::uint8_t> qw_h(std::size_t(c.n) * (c.k / 2));
      std::vector<std::uint8_t> sw_h(std::size_t(c.n) * (c.k / 16));
      float sw2_h = 1.0f;
      linear::nvfp4::quantize_host(w_f32.data(), c.n, c.k, qw_h.data(), sw_h.data(), &sw2_h, use_h16, true);

      Buffer<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(c.n, c.k));
      linear::Weight w_dev = linear::nvfp4::place_weight(w_mem.pointer, c.n, c.k, hadamard);
      Buffer<float> w_f32_dev(w_f32);
      linear::nvfp4::quantize_weight(w_f32_dev.pointer, w_dev, 0, true);

      std::vector<__nv_bfloat16> bias_h;
      Buffer<__nv_bfloat16> bias_dev(c.bias ? std::size_t(c.n) : std::size_t(1));
      if (c.bias) {
        bias_h.resize(c.n);
        for (auto& v : bias_h) v = __float2bfloat16_rn(float(gaussian(rng) * 0.2));
        CUDA_CHECK(cudaMemcpy(bias_dev.pointer, bias_h.data(), bias_h.size() * 2, cudaMemcpyHostToDevice));
        w_dev.bias = bias_dev.pointer;
      }

      std::vector<__nv_bfloat16> x_bf16(std::size_t(c.m) * c.k);
      std::vector<float> x_f32(x_bf16.size());
      for (std::size_t i = 0; i < x_bf16.size(); ++i) {
        x_bf16[i] = __float2bfloat16_rn(float(gaussian(rng)));
        x_f32[i] = __bfloat162float(x_bf16[i]);
      }
      Buffer<__nv_bfloat16> x_dev(x_bf16);
      Buffer<std::uint8_t> coded_mem(linear::nvfp4::coded_bytes(linear::Input::plain, c.m, c.k));
      Buffer<__nv_bfloat16> y_dev(std::size_t(c.m) * c.n);

      const linear::Coded coded = linear::quantize(linear::Format::nvfp4, linear::Path::base, linear::Input::plain,
                                                   x_dev.pointer, c.m, c.k, coded_mem.pointer, 0, &w_dev);
      linear::multiply(linear::Format::nvfp4, linear::Path::base, coded, w_dev, y_dev.pointer, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<__nv_bfloat16> y_got(std::size_t(c.m) * c.n);
      CUDA_CHECK(cudaMemcpy(y_got.data(), y_dev.pointer, y_got.size() * 2, cudaMemcpyDeviceToHost));

      std::vector<std::uint8_t> qx_h(std::size_t(c.m) * (c.k / 2));
      std::vector<std::uint8_t> sx_h(std::size_t(c.m) * (c.k / 16));
      std::vector<float> sx2_h(c.m);
      linear::nvfp4::quantize_rows_host(x_f32.data(), c.m, c.k, qx_h.data(), sx_h.data(), sx2_h.data(), use_h16, true);

      std::vector<double> y_ref(std::size_t(c.m) * c.n);
      linear::nvfp4::gemm_reference_host(qx_h.data(), sx_h.data(), sx2_h.data(), qw_h.data(), sw_h.data(), sw2_h, c.m,
                                         c.n, c.k, y_ref.data());
      if (c.bias) {
        for (int mi = 0; mi < c.m; ++mi)
          for (int ni = 0; ni < c.n; ++ni) y_ref[std::size_t(mi) * c.n + ni] += double(__bfloat162float(bias_h[ni]));
      }
      const double rel = rel_l2_bf16(y_got, y_ref);
      std::printf("  [nvfp4 h=%-2d %-14s] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", hadamard, c.name, c.m, c.n, c.k, rel);
      require(rel < 5.0e-3, std::string("NVFP4 GEMM oracle mismatch on ") + c.name + ": rel_l2=" + std::to_string(rel));
    }
  }
}

void test_fused_swiglu() {
  Random rng{1337};
  const int m = 133, n_half = 272, n = n_half * 2, k = 512;
  for (const int hadamard : {0, 16}) {
    std::vector<float> w_f32(std::size_t(n) * k);
    for (auto& v : w_f32) v = float(gaussian(rng) * 0.1);
    Buffer<float> w_f32_dev(w_f32);
    Buffer<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k));
    linear::Weight w_dev = linear::nvfp4::place_weight(w_mem.pointer, n, k, hadamard);
    linear::nvfp4::quantize_weight(w_f32_dev.pointer, w_dev, 0, true);

    std::vector<__nv_bfloat16> x_h(std::size_t(m) * k);
    for (auto& v : x_h) v = __float2bfloat16_rn(float(gaussian(rng)));
    Buffer<__nv_bfloat16> x_dev(x_h);
    Buffer<std::uint8_t> cm(linear::nvfp4::coded_bytes(linear::Input::plain, m, k));
    const linear::Coded coded = linear::quantize(linear::Format::nvfp4, linear::Path::base, linear::Input::plain,
                                                 x_dev.pointer, m, k, cm.pointer, 0, &w_dev);

    Buffer<__nv_bfloat16> y_full(std::size_t(m) * n), y_swi(std::size_t(m) * n_half);
    linear::multiply(linear::Format::nvfp4, linear::Path::base, coded, w_dev, y_full.pointer, 0);
    linear::multiply_swiglu(linear::Format::nvfp4, linear::Path::base, coded, w_dev, y_swi.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> full_h(std::size_t(m) * n), swi_h(std::size_t(m) * n_half);
    CUDA_CHECK(cudaMemcpy(full_h.data(), y_full.pointer, full_h.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(swi_h.data(), y_swi.pointer, swi_h.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<double> swi_ref(std::size_t(m) * n_half);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n_half; ++c) {
        const double g = __bfloat162float(full_h[std::size_t(r) * n + c]);
        const double u = __bfloat162float(full_h[std::size_t(r) * n + n_half + c]);
        swi_ref[std::size_t(r) * n_half + c] = (g / (1.0 + std::exp(-g))) * u;
      }
    }
    const double rel_swi = rel_l2_bf16(swi_h, swi_ref);
    std::printf("  [nvfp4 h=%-2d DualSwiGLU ] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", hadamard, m, n, k, rel_swi);
    require(rel_swi < 5.0e-3, "NVFP4 DualSwiGLU mismatch: rel_l2=" + std::to_string(rel_swi));

    if (hadamard == 0) {
      Buffer<__nv_bfloat16> dummy_bias{std::size_t(n)};
      w_dev.bias = dummy_bias.pointer;
      bool threw_bias = false;
      try {
        linear::nvfp4::multiply_swiglu(coded, w_dev, y_swi.pointer, 0);
      } catch (const std::invalid_argument&) {
        threw_bias = true;
      }
      require(threw_bias, "DualSwiGLU must throw std::invalid_argument when w.bias != nullptr");
    }
  }
}

void test_multiply_gate() {
  Random rng{2027};
  const int total_rows = 180, begin = 17, m = 133, n = 264, k = 512, stride = n + 8;
  const std::vector<norm::Range> ranges = {{0, 60, 0}, {60, 120, 1}, {120, total_rows, 2}};
  const int num_mods = 3;

  for (const bool has_bias : {false, true}) {
    std::vector<float> w_f32(std::size_t(n) * k);
    for (auto& v : w_f32) v = float(gaussian(rng) * 0.1);
    std::vector<std::uint8_t> qw_h(std::size_t(n) * (k / 2));
    std::vector<std::uint8_t> sw_h(std::size_t(n) * (k / 16));
    float sw2_h = 1.0f;
    linear::nvfp4::quantize_host(w_f32.data(), n, k, qw_h.data(), sw_h.data(), &sw2_h, true, true);

    Buffer<float> w_f32_dev(w_f32);
    Buffer<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k));
    linear::Weight w_dev = linear::nvfp4::place_weight(w_mem.pointer, n, k, 16);
    linear::nvfp4::quantize_weight(w_f32_dev.pointer, w_dev, 0, true);

    std::vector<__nv_bfloat16> bias_h;
    Buffer<__nv_bfloat16> bias_dev(has_bias ? std::size_t(n) : std::size_t(1));
    if (has_bias) {
      bias_h.resize(n);
      for (auto& v : bias_h) v = __float2bfloat16_rn(float(gaussian(rng) * 0.2));
      CUDA_CHECK(cudaMemcpy(bias_dev.pointer, bias_h.data(), bias_h.size() * 2, cudaMemcpyHostToDevice));
      w_dev.bias = bias_dev.pointer;
    }

    std::vector<__nv_bfloat16> x_bf16(std::size_t(m) * k);
    std::vector<float> x_f32(x_bf16.size());
    for (std::size_t i = 0; i < x_bf16.size(); ++i) {
      x_bf16[i] = __float2bfloat16_rn(float(gaussian(rng)));
      x_f32[i] = __bfloat162float(x_bf16[i]);
    }
    Buffer<__nv_bfloat16> x_dev(x_bf16);
    Buffer<std::uint8_t> coded_mem(linear::nvfp4::coded_bytes(linear::Input::plain, m, k));
    const linear::Coded coded =
        linear::nvfp4::quantize(linear::Input::plain, x_dev.pointer, m, k, coded_mem.pointer, 0, 16);

    std::vector<__nv_bfloat16> h_init(std::size_t(total_rows) * n);
    for (auto& v : h_init) v = __float2bfloat16_rn(float(gaussian(rng) * 0.5));
    std::vector<float> table_h(std::size_t(num_mods) * stride);
    for (auto& v : table_h) v = float(0.4 + 0.3 * gaussian(rng));

    Buffer<__nv_bfloat16> h_dev(h_init);
    Buffer<float> table_dev(table_h);
    Buffer<norm::Range> ranges_dev(ranges);
    const linear::Gate gate{h_dev.pointer, table_dev.pointer, stride, ranges_dev.pointer, int(ranges.size()), begin};
    linear::nvfp4::multiply_gate(coded, w_dev, gate, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_got(h_init.size());
    CUDA_CHECK(cudaMemcpy(h_got.data(), h_dev.pointer, h_got.size() * 2, cudaMemcpyDeviceToHost));

    for (int r = 0; r < total_rows; ++r) {
      if (r >= begin && r < begin + m) continue;
      for (int c = 0; c < n; ++c) {
        const std::size_t idx = std::size_t(r) * n + c;
        require(std::memcmp(&h_got[idx], &h_init[idx], sizeof(__nv_bfloat16)) == 0,
                "multiply_gate modified untouched row " + std::to_string(r));
      }
    }

    std::vector<std::uint8_t> qx_h(std::size_t(m) * (k / 2));
    std::vector<std::uint8_t> sx_h(std::size_t(m) * (k / 16));
    std::vector<float> sx2_h(m);
    linear::nvfp4::quantize_rows_host(x_f32.data(), m, k, qx_h.data(), sx_h.data(), sx2_h.data(), true, true);
    std::vector<double> y_ref(std::size_t(m) * n);
    linear::nvfp4::gemm_reference_host(qx_h.data(), sx_h.data(), sx2_h.data(), qw_h.data(), sw_h.data(), sw2_h, m, n,
                                       k, y_ref.data());

    std::vector<__nv_bfloat16> h_slice(std::size_t(m) * n);
    std::vector<double> h_ref(std::size_t(m) * n);
    for (int r = 0; r < m; ++r) {
      const int h_row = begin + r;
      const int mod = find_mod_host(ranges, h_row);
      for (int c = 0; c < n; ++c) {
        double yv = y_ref[std::size_t(r) * n + c];
        if (has_bias) yv += double(__bfloat162float(bias_h[c]));
        const double gv = double(table_h[std::size_t(mod) * stride + c]);
        const double hv = double(__bfloat162float(h_init[std::size_t(h_row) * n + c]));
        h_ref[std::size_t(r) * n + c] = hv + yv * gv;
        h_slice[std::size_t(r) * n + c] = h_got[std::size_t(h_row) * n + c];
      }
    }
    const double rel = rel_l2_bf16(h_slice, h_ref);
    std::printf("  [nvfp4 Gate bias=%d    ] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", has_bias ? 1 : 0, m, n, k, rel);
    require(rel < 5.0e-3, "NVFP4 multiply_gate mismatch: rel_l2=" + std::to_string(rel));
  }
}

void test_quantize_norm() {
  Random rng{31415};
  const int widths[] = {3072, 5376, 14336};
  const int total_rows = 40, begin = 7, rows = 25, n_out = 128;
  const float eps = 1e-6f;
  const std::vector<norm::Range> ranges = {{0, 20, 0}, {20, total_rows, 1}};
  const int num_mods = 2;

  for (const int cols : widths) {
    const int stride = cols + 16;
    for (const int hadamard : {0, 16}) {
      const bool use_h16 = (hadamard == 16);
      for (const bool has_residual : {false, true}) {
        std::vector<__nv_bfloat16> x_init(std::size_t(total_rows) * cols);
        std::vector<__nv_bfloat16> w_norm(cols);
        std::vector<float> shift_h(std::size_t(num_mods) * stride);
        std::vector<float> scale_h(std::size_t(num_mods) * stride);
        std::vector<__nv_bfloat16> y_res(has_residual ? std::size_t(total_rows) * cols : std::size_t(1));
        std::vector<float> gate_h(has_residual ? std::size_t(num_mods) * stride : std::size_t(1));

        for (auto& v : x_init) v = __float2bfloat16_rn(float(gaussian(rng)));
        for (auto& v : w_norm) v = __float2bfloat16_rn(float(0.8 + 0.2 * gaussian(rng)));
        for (auto& v : shift_h) v = float(0.1 * gaussian(rng));
        for (auto& v : scale_h) v = float(0.2 * gaussian(rng));
        if (has_residual) {
          for (auto& v : y_res) v = __float2bfloat16_rn(float(0.5 * gaussian(rng)));
          for (auto& v : gate_h) v = float(0.4 + 0.2 * gaussian(rng));
        }

        Buffer<__nv_bfloat16> x_dev(x_init), w_norm_dev(w_norm), y_res_dev(y_res);
        Buffer<float> shift_dev(shift_h), scale_dev(scale_h), gate_dev(gate_h);
        Buffer<norm::Range> ranges_dev(ranges);
        Buffer<std::uint8_t> coded_mem(linear::nvfp4::coded_bytes(linear::Input::plain, rows, cols));

        linear::Norm norm_cfg{};
        norm_cfg.weight = w_norm_dev.pointer;
        norm_cfg.eps = eps;
        norm_cfg.shift = shift_dev.pointer;
        norm_cfg.scale = scale_dev.pointer;
        norm_cfg.stride = stride;
        norm_cfg.ranges = ranges_dev.pointer;
        norm_cfg.count = int(ranges.size());
        if (has_residual) norm_cfg.residual = linear::Residual{y_res_dev.pointer, gate_dev.pointer};

        const linear::Coded coded =
            linear::nvfp4::quantize_norm(norm_cfg, x_dev.pointer, begin, rows, cols, coded_mem.pointer, 0, hadamard);

        std::vector<float> w_f32(std::size_t(n_out) * cols);
        for (auto& v : w_f32) v = float(gaussian(rng) * 0.05);
        std::vector<std::uint8_t> qw_h(std::size_t(n_out) * (cols / 2));
        std::vector<std::uint8_t> sw_h(std::size_t(n_out) * (cols / 16));
        float sw2_h = 1.0f;
        linear::nvfp4::quantize_host(w_f32.data(), n_out, cols, qw_h.data(), sw_h.data(), &sw2_h, use_h16, true);

        Buffer<float> w_f32_dev(w_f32);
        Buffer<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n_out, cols));
        const linear::Weight w_dev = linear::nvfp4::place_weight(w_mem.pointer, n_out, cols, hadamard);
        linear::nvfp4::quantize_weight(w_f32_dev.pointer, w_dev, 0, true);

        Buffer<__nv_bfloat16> y_dev(std::size_t(rows) * n_out);
        linear::nvfp4::multiply(coded, w_dev, y_dev.pointer, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> x_after(x_init.size());
        CUDA_CHECK(cudaMemcpy(x_after.data(), x_dev.pointer, x_after.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<std::uint8_t> qx_got(std::size_t(rows) * (cols / 2));
        std::vector<std::uint8_t> sx_packed(std::size_t(linear::nvfp4::scale_k64_count(cols)) * coded.scale_stride * 4);
        std::vector<std::uint8_t> sx_got(std::size_t(rows) * (cols / 16));
        std::vector<float> sx2_got(rows);
        CUDA_CHECK(cudaMemcpy(qx_got.data(), coded.codes, qx_got.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(sx_packed.data(), coded.block_scale, sx_packed.size(), cudaMemcpyDeviceToHost));
        linear::nvfp4::unpack_scales_host(sx_packed.data(), sx_got.data(), rows, cols);
        CUDA_CHECK(cudaMemcpy(sx2_got.data(), coded.scale, sx2_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<__nv_bfloat16> y_got(std::size_t(rows) * n_out);
        CUDA_CHECK(cudaMemcpy(y_got.data(), y_dev.pointer, y_got.size() * 2, cudaMemcpyDeviceToHost));

        for (int r = 0; r < total_rows; ++r) {
          if (has_residual && r >= begin && r < begin + rows) continue;
          for (int c = 0; c < cols; ++c) {
            const std::size_t idx = std::size_t(r) * cols + c;
            require(std::memcmp(&x_after[idx], &x_init[idx], sizeof(__nv_bfloat16)) == 0,
                    "quantize_norm unexpectedly modified x at row " + std::to_string(r));
          }
        }

        std::vector<float> norm_ref_f32(std::size_t(rows) * cols);
        std::vector<__nv_bfloat16> x_res_slice;
        std::vector<double> x_res_ref;
        if (has_residual) {
          x_res_slice.resize(std::size_t(rows) * cols);
          x_res_ref.resize(std::size_t(rows) * cols);
        }
        for (int r = 0; r < rows; ++r) {
          const int row = begin + r;
          const int mod = find_mod_host(ranges, row);
          double sum_sq = 0.0;
          std::vector<double> hv(cols);
          for (int c = 0; c < cols; ++c) {
            double v = double(__bfloat162float(x_init[std::size_t(row) * cols + c]));
            if (has_residual) {
              const double yv = double(__bfloat162float(y_res[std::size_t(row) * cols + c]));
              const double gv = double(gate_h[std::size_t(mod) * stride + c]);
              const __nv_bfloat16 upd = __float2bfloat16_rn(float(v + yv * gv));
              v = double(__bfloat162float(upd));
              x_res_ref[std::size_t(r) * cols + c] = v;
              x_res_slice[std::size_t(r) * cols + c] = x_after[std::size_t(row) * cols + c];
            }
            hv[c] = v;
            sum_sq += v * v;
          }
          const double inv_rms = 1.0 / std::sqrt(sum_sq / double(cols) + double(eps));
          for (int c = 0; c < cols; ++c) {
            const double wv = double(__bfloat162float(w_norm[c]));
            const double sh = double(shift_h[std::size_t(mod) * stride + c]);
            const double sc = double(scale_h[std::size_t(mod) * stride + c]);
            const __nv_bfloat16 out_bf = __float2bfloat16_rn(float(hv[c] * inv_rms * wv * (1.0 + sc) + sh));
            norm_ref_f32[std::size_t(r) * cols + c] = __bfloat162float(out_bf);
          }
        }

        if (has_residual) {
          const double rel_res = rel_l2_bf16(x_res_slice, x_res_ref);
          require(rel_res < 1.0e-4, "quantize_norm residual update mismatch: rel_l2=" + std::to_string(rel_res));
        }

        std::vector<std::uint8_t> qx_ref(std::size_t(rows) * (cols / 2));
        std::vector<std::uint8_t> sx_ref(std::size_t(rows) * (cols / 16));
        std::vector<float> sx2_ref(rows);
        linear::nvfp4::quantize_rows_host(norm_ref_f32.data(), rows, cols, qx_ref.data(), sx_ref.data(), sx2_ref.data(),
                                          use_h16, true);

        std::vector<float> deq_got(std::size_t(rows) * cols), deq_ref(std::size_t(rows) * cols);
        for (int r = 0; r < rows; ++r) {
          linear::nvfp4::dequantize_host(qx_got.data() + std::size_t(r) * (cols / 2),
                                         sx_got.data() + std::size_t(r) * (cols / 16), sx2_got[r], 1, cols,
                                         deq_got.data() + std::size_t(r) * cols, use_h16);
          linear::nvfp4::dequantize_host(qx_ref.data() + std::size_t(r) * (cols / 2),
                                         sx_ref.data() + std::size_t(r) * (cols / 16), sx2_ref[r], 1, cols,
                                         deq_ref.data() + std::size_t(r) * cols, use_h16);
        }
        const double rel_q = rel_l2_f32(deq_got, deq_ref);

        std::vector<double> y_ref(std::size_t(rows) * n_out);
        linear::nvfp4::gemm_reference_host(qx_ref.data(), sx_ref.data(), sx2_ref.data(), qw_h.data(), sw_h.data(), sw2_h,
                                           rows, n_out, cols, y_ref.data());
        const double rel_y = rel_l2_bf16(y_got, y_ref);
        std::printf("  [nvfp4 h=%-2d Norm res=%d ] rows=%-3d cols=%-5d rel_q=%.3e rel_y=%.3e\n", hadamard,
                    has_residual ? 1 : 0, rows, cols, rel_q, rel_y);
        require(rel_q < 5.0e-3, "NVFP4 quantize_norm coded mismatch at cols=" + std::to_string(cols) +
                                    ": rel_q=" + std::to_string(rel_q));
        require(rel_y < 5.0e-3, "NVFP4 quantize_norm GEMM mismatch at cols=" + std::to_string(cols) +
                                    ": rel_y=" + std::to_string(rel_y));
      }
    }
  }
}

void test_quantize_swiglu() {
  Random rng{7777};
  const int m = 67, n = 128, k = 3072;
  for (const int hadamard : {0, 16}) {
    const bool use_h16 = (hadamard == 16);
    std::vector<__nv_bfloat16> x_dual(std::size_t(m) * 2 * k);
    for (auto& v : x_dual) v = __float2bfloat16_rn(float(gaussian(rng)));

    std::vector<float> w_f32(std::size_t(n) * k);
    for (auto& v : w_f32) v = float(gaussian(rng) * 0.05);
    std::vector<std::uint8_t> qw_h(std::size_t(n) * (k / 2));
    std::vector<std::uint8_t> sw_h(std::size_t(n) * (k / 16));
    float sw2_h = 1.0f;
    linear::nvfp4::quantize_host(w_f32.data(), n, k, qw_h.data(), sw_h.data(), &sw2_h, use_h16, true);

    Buffer<float> w_f32_dev(w_f32);
    Buffer<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k));
    const linear::Weight w_dev = linear::nvfp4::place_weight(w_mem.pointer, n, k, hadamard);
    linear::nvfp4::quantize_weight(w_f32_dev.pointer, w_dev, 0, true);

    Buffer<__nv_bfloat16> x_dev(x_dual);
    Buffer<std::uint8_t> coded_mem(linear::nvfp4::coded_bytes(linear::Input::swiglu, m, k));
    Buffer<__nv_bfloat16> y_dev(std::size_t(m) * n);
    const linear::Coded coded =
        linear::nvfp4::quantize(linear::Input::swiglu, x_dev.pointer, m, k, coded_mem.pointer, 0, hadamard);
    linear::nvfp4::multiply(coded, w_dev, y_dev.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> y_got(std::size_t(m) * n);
    CUDA_CHECK(cudaMemcpy(y_got.data(), y_dev.pointer, y_got.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<float> x_swi(std::size_t(m) * k);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < k; ++c) {
        const double g = __bfloat162float(x_dual[std::size_t(r) * 2 * k + c]);
        const double u = __bfloat162float(x_dual[std::size_t(r) * 2 * k + k + c]);
        x_swi[std::size_t(r) * k + c] = float((g / (1.0 + std::exp(-g))) * u);
      }
    }
    std::vector<std::uint8_t> qx_h(std::size_t(m) * (k / 2));
    std::vector<std::uint8_t> sx_h(std::size_t(m) * (k / 16));
    std::vector<float> sx2_h(m);
    linear::nvfp4::quantize_rows_host(x_swi.data(), m, k, qx_h.data(), sx_h.data(), sx2_h.data(), use_h16, true);

    std::vector<double> y_ref(std::size_t(m) * n);
    linear::nvfp4::gemm_reference_host(qx_h.data(), sx_h.data(), sx2_h.data(), qw_h.data(), sw_h.data(), sw2_h, m, n, k,
                                       y_ref.data());
    const double rel = rel_l2_bf16(y_got, y_ref);
    std::printf("  [nvfp4 h=%-2d Input::swiglu] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", hadamard, m, n, k, rel);
    require(rel < 5.0e-3, "NVFP4 quantize(Input::swiglu) mismatch: rel_l2=" + std::to_string(rel));
  }
}

void test_zero_roundtrip_and_guards() {
  Random rng{9001};
  const int m = 35, n = 128, k = 256;

  {
    std::vector<float> w_zero(std::size_t(n) * k, 0.0f);
    Buffer<float> w_f32_dev(w_zero);
    Buffer<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k));
    const linear::Weight w_dev = linear::nvfp4::place_weight(w_mem.pointer, n, k);
    linear::nvfp4::quantize_weight(w_f32_dev.pointer, w_dev, 0);

    std::vector<__nv_bfloat16> x_h(std::size_t(m) * k);
    for (auto& v : x_h) v = __float2bfloat16_rn(float(gaussian(rng)));
    Buffer<__nv_bfloat16> x_dev(x_h);
    Buffer<std::uint8_t> cm(linear::nvfp4::coded_bytes(linear::Input::plain, m, k));
    Buffer<__nv_bfloat16> y_dev(std::size_t(m) * n);
    const linear::Coded coded = linear::nvfp4::quantize(linear::Input::plain, x_dev.pointer, m, k, cm.pointer, 0);
    linear::nvfp4::multiply(coded, w_dev, y_dev.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> y_got(std::size_t(m) * n);
    CUDA_CHECK(cudaMemcpy(y_got.data(), y_dev.pointer, y_got.size() * 2, cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < y_got.size(); ++i) {
      const float v = __bfloat162float(y_got[i]);
      require(std::isfinite(v) && v == 0.0f, "all-zero weight produced non-zero or NaN output");
    }
  }

  {
    std::vector<float> w_f32(std::size_t(n) * k);
    for (auto& v : w_f32) v = float(gaussian(rng) * 0.1);
    std::vector<std::uint8_t> qw_h(std::size_t(n) * (k / 2));
    std::vector<std::uint8_t> sw_h(std::size_t(n) * (k / 16));
    float sw2_h = 1.0f;
    linear::nvfp4::quantize_host(w_f32.data(), n, k, qw_h.data(), sw_h.data(), &sw2_h, false, true);

    Buffer<float> w_f32_dev(w_f32);
    Buffer<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k));
    const linear::Weight w_dev = linear::nvfp4::place_weight(w_mem.pointer, n, k, 0);
    linear::nvfp4::quantize_weight(w_f32_dev.pointer, w_dev, 0, true);

    Buffer<std::uint8_t> sw_lin_dev(std::size_t(n) * (k / 16));
    Buffer<std::uint8_t> sw_pack_dev(std::size_t(linear::nvfp4::scale_k64_count(k)) *
                                     linear::nvfp4::scale_row_stride(n) * 4);
    linear::nvfp4::unpack_weight_scales(w_dev.block_scale, sw_lin_dev.pointer, n, k, 0);
    linear::nvfp4::pack_weight_scales(sw_lin_dev.pointer, sw_pack_dev.pointer, n, k, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<std::uint8_t> sw_lin_got(sw_h.size());
    CUDA_CHECK(cudaMemcpy(sw_lin_got.data(), sw_lin_dev.pointer, sw_lin_got.size(), cudaMemcpyDeviceToHost));
    require(sw_lin_got == sw_h, "unpack_weight_scales disagrees with quantize_host");

    std::vector<__nv_bfloat16> x_h(std::size_t(m) * k, __float2bfloat16_rn(0.0f));
    std::vector<float> x_f32(x_h.size(), 0.0f);
    for (int r = 0; r < m; ++r) {
      if (r == 0 || r == 17 || r == m - 1) continue;
      for (int blk = 0; blk < k / 16; ++blk) {
        if ((blk & 1) == 0) continue;
        for (int j = 0; j < 16; ++j) {
          const __nv_bfloat16 v = __float2bfloat16_rn(float(gaussian(rng)));
          x_h[std::size_t(r) * k + blk * 16 + j] = v;
          x_f32[std::size_t(r) * k + blk * 16 + j] = __bfloat162float(v);
        }
      }
    }
    Buffer<__nv_bfloat16> x_dev(x_h);
    Buffer<std::uint8_t> cm(linear::nvfp4::coded_bytes(linear::Input::plain, m, k));
    Buffer<__nv_bfloat16> y_dev(std::size_t(m) * n);
    const linear::Coded coded = linear::nvfp4::quantize(linear::Input::plain, x_dev.pointer, m, k, cm.pointer, 0, 0);
    linear::nvfp4::multiply(coded, w_dev, y_dev.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> y_got(std::size_t(m) * n);
    CUDA_CHECK(cudaMemcpy(y_got.data(), y_dev.pointer, y_got.size() * 2, cudaMemcpyDeviceToHost));
    for (const int zr : {0, 17, m - 1}) {
      for (int c = 0; c < n; ++c) {
        const float v = __bfloat162float(y_got[std::size_t(zr) * n + c]);
        require(std::isfinite(v) && v == 0.0f, "all-zero activation row produced non-zero or NaN");
      }
    }
    std::vector<std::uint8_t> qx_h(std::size_t(m) * (k / 2));
    std::vector<std::uint8_t> sx_h(std::size_t(m) * (k / 16));
    std::vector<float> sx2_h(m);
    linear::nvfp4::quantize_rows_host(x_f32.data(), m, k, qx_h.data(), sx_h.data(), sx2_h.data(), false, true);
    std::vector<double> y_ref(std::size_t(m) * n);
    linear::nvfp4::gemm_reference_host(qx_h.data(), sx_h.data(), sx2_h.data(), qw_h.data(), sw_h.data(), sw2_h, m, n,
                                       k, y_ref.data());
    const double rel = rel_l2_bf16(y_got, y_ref);
    std::printf("  [nvfp4 zero-blk/row   ] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", m, n, k, rel);
    require(rel < 5.0e-3, "NVFP4 zero-block/zero-row mismatch: rel_l2=" + std::to_string(rel));

    {
      const int zrows = 8, zcols = 3072;
      std::vector<__nv_bfloat16> zx(std::size_t(zrows) * zcols, __float2bfloat16_rn(0.0f));
      std::vector<__nv_bfloat16> zw(zcols, __float2bfloat16_rn(1.0f));
      std::vector<float> zzero(zcols, 0.0f);
      std::vector<norm::Range> zr = {{0, zrows, 0}};
      Buffer<__nv_bfloat16> zx_dev(zx), zw_dev(zw);
      Buffer<float> zs_dev(zzero), zsc_dev(zzero);
      Buffer<norm::Range> zr_dev(zr);
      Buffer<std::uint8_t> zcm(linear::nvfp4::coded_bytes(linear::Input::plain, zrows, zcols));
      linear::Norm zn{};
      zn.weight = zw_dev.pointer;
      zn.eps = 1e-6f;
      zn.shift = zs_dev.pointer;
      zn.scale = zsc_dev.pointer;
      zn.stride = zcols;
      zn.ranges = zr_dev.pointer;
      zn.count = 1;
      const linear::Coded zc = linear::nvfp4::quantize_norm(zn, zx_dev.pointer, 0, zrows, zcols, zcm.pointer, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> zs2(zrows);
      CUDA_CHECK(cudaMemcpy(zs2.data(), zc.scale, zs2.size() * sizeof(float), cudaMemcpyDeviceToHost));
      for (float s : zs2) require(std::isfinite(s) && s > 0.0f, "all-zero quantize_norm produced invalid scale");
    }

    auto expect_invalid = [](auto fn, const char* msg) {
      bool threw = false;
      try {
        fn();
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      require(threw, msg);
    };
    expect_invalid([&] { linear::nvfp4::multiply(coded, w_dev, nullptr, 0); }, "null y must throw invalid_argument");
    expect_invalid([&] { linear::nvfp4::multiply_gate(coded, w_dev, linear::Gate{}, 0); },
                   "null gate pointers must throw invalid_argument");
    linear::Coded bad_x = coded;
    bad_x.rows = -1;
    expect_invalid([&] { linear::nvfp4::multiply(bad_x, w_dev, y_dev.pointer, 0); },
                   "negative x.rows must throw invalid_argument");
    linear::Coded bad_h = coded;
    bad_h.hadamard = 16;
    expect_invalid([&] { linear::nvfp4::multiply(bad_h, w_dev, y_dev.pointer, 0); },
                   "mismatched hadamard must throw invalid_argument");
  }
}

void test_calibrated_smooth_gemm() {
  Random rng{12345};
  const int m = 64, n = 256, k = 512;
  const float eps = 1e-6f;

  const std::size_t plain_bytes = linear::nvfp4::weight_bytes(n, k, false);
  const std::size_t smooth_bytes = linear::nvfp4::weight_bytes(n, k, true);
  require(smooth_bytes >= plain_bytes + std::size_t(k) * sizeof(__nv_bfloat16),
          "weight_bytes(n, k, true) must reserve smooth_scale storage");

  Buffer<std::uint8_t> w_cal_mem(smooth_bytes);
  Buffer<std::uint8_t> w_rtn_mem(plain_bytes);
  const linear::Weight w_cal = linear::nvfp4::place_weight(w_cal_mem.pointer, n, k, 0, true);
  const linear::Weight w_rtn = linear::nvfp4::place_weight(w_rtn_mem.pointer, n, k, 0, false);
  require(w_cal.smooth_scale != nullptr && (reinterpret_cast<std::uintptr_t>(w_cal.smooth_scale) & 15u) == 0,
          "place_weight(..., true) must set 16-byte-aligned smooth_scale");
  require(w_rtn.smooth_scale == nullptr, "place_weight(..., false) must leave smooth_scale null");

  std::vector<float> w_f32(std::size_t(n) * k);
  for (auto& v : w_f32) v = float(gaussian(rng) * 0.05);

  std::vector<__nv_bfloat16> x_in(std::size_t(m) * k);
  for (auto& v : x_in) v = __float2bfloat16_rn(float(gaussian(rng)));

  std::vector<__nv_bfloat16> w_norm(k);
  std::vector<float> shift_h(k), scale_h(k);
  for (int c = 0; c < k; ++c) {
    w_norm[c] = __float2bfloat16_rn((c % 32) == 0 ? 40.0f : 1.0f);
    shift_h[c] = float(0.05 * gaussian(rng));
    scale_h[c] = float(0.1 * gaussian(rng));
  }

  std::vector<__nv_bfloat16> x_norm(std::size_t(m) * k);
  for (int r = 0; r < m; ++r) {
    double sum_sq = 0.0;
    for (int c = 0; c < k; ++c) {
      const double v = double(__bfloat162float(x_in[std::size_t(r) * k + c]));
      sum_sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / double(k) + double(eps));
    for (int c = 0; c < k; ++c) {
      const double xv = double(__bfloat162float(x_in[std::size_t(r) * k + c]));
      const double wv = double(__bfloat162float(w_norm[c]));
      x_norm[std::size_t(r) * k + c] =
          __float2bfloat16_rn(float(xv * inv_rms * wv * (1.0 + double(scale_h[c])) + double(shift_h[c])));
    }
  }

  std::vector<__nv_bfloat16> x_rms(k);
  for (int c = 0; c < k; ++c) {
    double sum_sq = 0.0;
    for (int r = 0; r < m; ++r) {
      const double v = double(__bfloat162float(x_norm[std::size_t(r) * k + c]));
      sum_sq += v * v;
    }
    x_rms[c] = __float2bfloat16_rn(std::max(float(std::sqrt(sum_sq / double(m))), 1e-5f));
  }

  std::vector<double> y_fp64(std::size_t(m) * n, 0.0);
  for (int mi = 0; mi < m; ++mi) {
    for (int ni = 0; ni < n; ++ni) {
      double acc = 0.0;
      for (int c = 0; c < k; ++c)
        acc += double(__bfloat162float(x_norm[std::size_t(mi) * k + c])) * double(w_f32[std::size_t(ni) * k + c]);
      y_fp64[std::size_t(mi) * n + ni] = acc;
    }
  }

  Buffer<float> w_f32_dev(w_f32);
  Buffer<__nv_bfloat16> x_rms_dev(x_rms), x_norm_dev(x_norm), x_in_dev(x_in), w_norm_dev(w_norm);
  Buffer<float> shift_dev(shift_h), scale_dev(scale_h);
  const std::vector<norm::Range> ranges = {{0, m, 0}};
  Buffer<norm::Range> ranges_dev(ranges);
  Buffer<std::uint8_t> coded_mem(linear::nvfp4::coded_bytes(linear::Input::plain, m, k));
  Buffer<__nv_bfloat16> y_cal_dev(std::size_t(m) * n), y_norm_dev(std::size_t(m) * n), y_rtn_dev(std::size_t(m) * n);

  linear::nvfp4::calibrate_weight(w_f32_dev.pointer, x_rms_dev.pointer, w_cal, 0);
  linear::nvfp4::quantize_weight(w_f32_dev.pointer, w_rtn, 0, false);

  const linear::Coded c_cal = linear::nvfp4::quantize(linear::Input::plain, x_norm_dev.pointer, m, k,
                                                      coded_mem.pointer, 0, 0, w_cal.smooth_scale);
  linear::nvfp4::multiply(c_cal, w_cal, y_cal_dev.pointer, 0);

  linear::Norm norm_cfg{};
  norm_cfg.weight = w_norm_dev.pointer;
  norm_cfg.eps = eps;
  norm_cfg.shift = shift_dev.pointer;
  norm_cfg.scale = scale_dev.pointer;
  norm_cfg.stride = k;
  norm_cfg.ranges = ranges_dev.pointer;
  norm_cfg.count = int(ranges.size());
  const linear::Coded c_norm = linear::nvfp4::quantize_norm(norm_cfg, x_in_dev.pointer, 0, m, k, coded_mem.pointer, 0,
                                                            0, w_cal.smooth_scale);
  linear::nvfp4::multiply(c_norm, w_cal, y_norm_dev.pointer, 0);

  const linear::Coded c_rtn =
      linear::nvfp4::quantize(linear::Input::plain, x_norm_dev.pointer, m, k, coded_mem.pointer, 0, 0, nullptr);
  linear::nvfp4::multiply(c_rtn, w_rtn, y_rtn_dev.pointer, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> sm_got(k);
  CUDA_CHECK(cudaMemcpy(sm_got.data(), w_cal.smooth_scale, sm_got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  for (int c = 0; c < k; ++c) {
    const float s = __bfloat162float(sm_got[c]);
    require(std::isfinite(s) && s > 0.0f, "smooth_scale must be finite and positive at col " + std::to_string(c));
  }

  std::vector<__nv_bfloat16> y_cal(std::size_t(m) * n), y_norm(std::size_t(m) * n), y_rtn(std::size_t(m) * n);
  CUDA_CHECK(cudaMemcpy(y_cal.data(), y_cal_dev.pointer, y_cal.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(y_norm.data(), y_norm_dev.pointer, y_norm.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(y_rtn.data(), y_rtn_dev.pointer, y_rtn.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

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

  Buffer<std::uint8_t> coded_a8_mem(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, m, k,
                                                        linear::Path::w4a8));
  Buffer<__nv_bfloat16> y_a8_dev(std::size_t(m) * n), y_a8_norm_dev(std::size_t(m) * n);
  const linear::Coded c_a8 = linear::quantize(linear::Format::nvfp4, linear::Path::w4a8, linear::Input::plain,
                                              x_norm_dev.pointer, m, k, coded_a8_mem.pointer, 0, &w_cal);
  linear::multiply(linear::Format::nvfp4, linear::Path::w4a8, c_a8, w_cal, y_a8_dev.pointer, 0);
  const linear::Coded c_a8_norm = linear::quantize_norm(linear::Format::nvfp4, linear::Path::w4a8, norm_cfg,
                                                        x_in_dev.pointer, 0, m, k, coded_a8_mem.pointer, 0, &w_cal);
  linear::multiply(linear::Format::nvfp4, linear::Path::w4a8, c_a8_norm, w_cal, y_a8_norm_dev.pointer, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> y_a8(std::size_t(m) * n), y_a8_norm(std::size_t(m) * n);
  CUDA_CHECK(cudaMemcpy(y_a8.data(), y_a8_dev.pointer, y_a8.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(y_a8_norm.data(), y_a8_norm_dev.pointer, y_a8_norm.size() * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToHost));
  const double rel_a8 = rel_l2_bf16(y_a8, y_fp64);
  const double rel_a8_norm = rel_l2_bf16(y_a8_norm, y_fp64);
  std::printf("  [nvfp4a8 cal 40x-out ] m=%-4d n=%-4d k=%-4d a4=%.4f a8=%.4f a8_norm=%.4f\n", m, n, k, rel_cal, rel_a8,
              rel_a8_norm);
  require(rel_a8 < rel_cal && rel_a8 < 0.06,
          "NVFP4A8 must strictly beat NVFP4 W4A4 on 40x outliers: rel_a8=" + std::to_string(rel_a8));
  require(rel_a8_norm < rel_norm && rel_a8_norm < 0.06,
          "NVFP4A8 quantize_norm must strictly beat NVFP4 W4A4: rel_a8_norm=" + std::to_string(rel_a8_norm));
}

void test_nvfp4a8_shapes_and_epilogues() {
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
  Random rng{4242};
  for (const int hadamard : {0, 16}) {
    const bool use_h16 = (hadamard == 16);
    for (const Case& c : cases) {
      std::vector<float> w_f32(std::size_t(c.n) * c.k);
      for (auto& v : w_f32) v = float(gaussian(rng) * 0.1);
      std::vector<std::uint8_t> qw_h(std::size_t(c.n) * (c.k / 2));
      std::vector<std::uint8_t> sw_h(std::size_t(c.n) * (c.k / 16));
      float sw2_h = 1.0f;
      linear::nvfp4::quantize_host(w_f32.data(), c.n, c.k, qw_h.data(), sw_h.data(), &sw2_h, use_h16, true);

      Buffer<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(c.n, c.k));
      linear::Weight w_dev = linear::nvfp4::place_weight(w_mem.pointer, c.n, c.k, hadamard);
      Buffer<float> w_f32_dev(w_f32);
      linear::nvfp4::quantize_weight(w_f32_dev.pointer, w_dev, 0, true);

      std::vector<__nv_bfloat16> bias_h;
      Buffer<__nv_bfloat16> bias_dev(c.bias ? std::size_t(c.n) : std::size_t(1));
      if (c.bias) {
        bias_h.resize(c.n);
        for (auto& v : bias_h) v = __float2bfloat16_rn(float(gaussian(rng) * 0.2));
        CUDA_CHECK(cudaMemcpy(bias_dev.pointer, bias_h.data(), bias_h.size() * 2, cudaMemcpyHostToDevice));
        w_dev.bias = bias_dev.pointer;
      }

      std::vector<__nv_bfloat16> x_bf16(std::size_t(c.m) * c.k);
      std::vector<float> x_f32(x_bf16.size());
      for (std::size_t i = 0; i < x_bf16.size(); ++i) {
        x_bf16[i] = __float2bfloat16_rn(float(gaussian(rng)));
        x_f32[i] = __bfloat162float(x_bf16[i]);
      }
      Buffer<__nv_bfloat16> x_dev(x_bf16);
      Buffer<std::uint8_t> coded_mem(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, c.m, c.k,
                                                         linear::Path::w4a8));
      Buffer<__nv_bfloat16> y_dev(std::size_t(c.m) * c.n);

      const linear::Coded coded = linear::quantize(linear::Format::nvfp4, linear::Path::w4a8, linear::Input::plain,
                                                   x_dev.pointer, c.m, c.k, coded_mem.pointer, 0, &w_dev);
      linear::multiply(linear::Format::nvfp4, linear::Path::w4a8, coded, w_dev, y_dev.pointer, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<__nv_bfloat16> y_got(std::size_t(c.m) * c.n);
      CUDA_CHECK(cudaMemcpy(y_got.data(), y_dev.pointer, y_got.size() * 2, cudaMemcpyDeviceToHost));

      std::vector<std::uint8_t> qx_h(std::size_t(c.m) * c.k);
      std::vector<std::uint8_t> sx_h(std::size_t(c.m) * (c.k / 32));
      linear::nvfp4::quantize_mxfp8_rows_host(x_f32.data(), c.m, c.k, qx_h.data(), sx_h.data(), use_h16);

      std::vector<double> y_ref(std::size_t(c.m) * c.n);
      linear::nvfp4::gemm_a8_reference_host(qx_h.data(), sx_h.data(), qw_h.data(), sw_h.data(), sw2_h, c.m, c.n, c.k,
                                            y_ref.data());
      if (c.bias) {
        for (int mi = 0; mi < c.m; ++mi)
          for (int ni = 0; ni < c.n; ++ni) y_ref[std::size_t(mi) * c.n + ni] += double(__bfloat162float(bias_h[ni]));
      }
      const double rel = rel_l2_bf16(y_got, y_ref);
      std::printf("  [nvfp4a8 h=%-2d %-14s] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", hadamard, c.name, c.m, c.n, c.k, rel);
      require(rel < 8.0e-3,
              std::string("NVFP4A8 GEMM oracle mismatch on ") + c.name + ": rel_l2=" + std::to_string(rel));
    }
  }

  const int m = 133, n_half = 272, n = n_half * 2, k = 512;
  std::vector<float> w_f32(std::size_t(n) * k);
  for (auto& v : w_f32) v = float(gaussian(rng) * 0.1);
  Buffer<float> w_f32_dev(w_f32);
  Buffer<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(n, k));
  linear::Weight w_dev = linear::nvfp4::place_weight(w_mem.pointer, n, k, 0);
  linear::nvfp4::quantize_weight(w_f32_dev.pointer, w_dev, 0, true);

  std::vector<__nv_bfloat16> x_h(std::size_t(m) * k);
  for (auto& v : x_h) v = __float2bfloat16_rn(float(gaussian(rng)));
  Buffer<__nv_bfloat16> x_dev(x_h);
  Buffer<std::uint8_t> cm(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, m, k, linear::Path::w4a8));
  const linear::Coded coded = linear::quantize(linear::Format::nvfp4, linear::Path::w4a8, linear::Input::plain,
                                               x_dev.pointer, m, k, cm.pointer, 0, &w_dev);

  Buffer<__nv_bfloat16> y_full(std::size_t(m) * n), y_swi(std::size_t(m) * n_half);
  linear::multiply(linear::Format::nvfp4, linear::Path::w4a8, coded, w_dev, y_full.pointer, 0);
  linear::multiply_swiglu(linear::Format::nvfp4, linear::Path::w4a8, coded, w_dev, y_swi.pointer, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> full_h(std::size_t(m) * n), swi_h(std::size_t(m) * n_half);
  CUDA_CHECK(cudaMemcpy(full_h.data(), y_full.pointer, full_h.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(swi_h.data(), y_swi.pointer, swi_h.size() * 2, cudaMemcpyDeviceToHost));
  std::vector<double> swi_ref(std::size_t(m) * n_half);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n_half; ++c) {
      const double g = __bfloat162float(full_h[std::size_t(r) * n + c]);
      const double u = __bfloat162float(full_h[std::size_t(r) * n + n_half + c]);
      swi_ref[std::size_t(r) * n_half + c] = (g / (1.0 + std::exp(-g))) * u;
    }
  }
  const double rel_swi = rel_l2_bf16(swi_h, swi_ref);
  std::printf("  [nvfp4a8 DualSwiGLU   ] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", m, n, k, rel_swi);
  require(rel_swi < 5.0e-3, "NVFP4A8 DualSwiGLU mismatch: rel_l2=" + std::to_string(rel_swi));

  const int total_rows = 160, begin = 11, stride = n + 8;
  const std::vector<norm::Range> ranges = {{0, 80, 0}, {80, total_rows, 1}};
  std::vector<__nv_bfloat16> h_init(std::size_t(total_rows) * n);
  for (auto& v : h_init) v = __float2bfloat16_rn(float(gaussian(rng) * 0.5));
  std::vector<float> table_h(std::size_t(2) * stride);
  for (auto& v : table_h) v = float(0.4 + 0.3 * gaussian(rng));
  Buffer<__nv_bfloat16> h_dev(h_init);
  Buffer<float> table_dev(table_h);
  Buffer<norm::Range> ranges_dev(ranges);
  const linear::Gate gate{h_dev.pointer, table_dev.pointer, stride, ranges_dev.pointer, int(ranges.size()), begin};
  linear::multiply_gate(linear::Format::nvfp4, linear::Path::w4a8, coded, w_dev, gate, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<__nv_bfloat16> h_got(h_init.size());
  CUDA_CHECK(cudaMemcpy(h_got.data(), h_dev.pointer, h_got.size() * 2, cudaMemcpyDeviceToHost));
  std::vector<__nv_bfloat16> h_slice(std::size_t(m) * n);
  std::vector<double> h_ref(std::size_t(m) * n);
  for (int r = 0; r < m; ++r) {
    const int h_row = begin + r;
    const int mod = find_mod_host(ranges, h_row);
    for (int c = 0; c < n; ++c) {
      const double yv = double(__bfloat162float(full_h[std::size_t(r) * n + c]));
      const double gv = double(table_h[std::size_t(mod) * stride + c]);
      const double hv = double(__bfloat162float(h_init[std::size_t(h_row) * n + c]));
      h_ref[std::size_t(r) * n + c] = hv + yv * gv;
      h_slice[std::size_t(r) * n + c] = h_got[std::size_t(h_row) * n + c];
    }
  }
  const double rel_gate = rel_l2_bf16(h_slice, h_ref);
  std::printf("  [nvfp4a8 Gate         ] m=%-4d n=%-4d k=%-4d rel_l2=%.3e\n", m, n, k, rel_gate);
  require(rel_gate < 5.0e-3, "NVFP4A8 Gate mismatch: rel_l2=" + std::to_string(rel_gate));

  for (const int cols : {3072, 14336}) {
    const int qrows = 19, qn = 128;
    std::vector<__nv_bfloat16> qx(std::size_t(qrows) * cols), qw_norm(cols);
    std::vector<float> qsh(cols), qsc(cols), qwf(std::size_t(qn) * cols);
    for (auto& v : qx) v = __float2bfloat16_rn(float(gaussian(rng)));
    for (auto& v : qw_norm) v = __float2bfloat16_rn(float(0.9 + 0.1 * gaussian(rng)));
    for (auto& v : qsh) v = float(0.05 * gaussian(rng));
    for (auto& v : qsc) v = float(0.1 * gaussian(rng));
    for (auto& v : qwf) v = float(gaussian(rng) * 0.05);
    std::vector<std::uint8_t> qw_h(std::size_t(qn) * (cols / 2)), sw_h(std::size_t(qn) * (cols / 16));
    float sw2_h = 1.0f;
    linear::nvfp4::quantize_host(qwf.data(), qn, cols, qw_h.data(), sw_h.data(), &sw2_h, false, true);

    Buffer<__nv_bfloat16> qx_dev(qx), qwn_dev(qw_norm);
    Buffer<float> qsh_dev(qsh), qsc_dev(qsc), qwf_dev(qwf);
    const std::vector<norm::Range> qr = {{0, qrows, 0}};
    Buffer<norm::Range> qr_dev(qr);
    Buffer<std::uint8_t> qwm(linear::nvfp4::weight_bytes(qn, cols));
    const linear::Weight qw_dev = linear::nvfp4::place_weight(qwm.pointer, qn, cols, 0);
    linear::nvfp4::quantize_weight(qwf_dev.pointer, qw_dev, 0, true);
    Buffer<std::uint8_t> qcm(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, qrows, cols,
                                                 linear::Path::w4a8));
    Buffer<__nv_bfloat16> qy_dev(std::size_t(qrows) * qn);
    linear::Norm ncfg{.weight = qwn_dev.pointer, .eps = 1e-6f, .shift = qsh_dev.pointer, .scale = qsc_dev.pointer,
                      .stride = cols, .ranges = qr_dev.pointer, .count = 1, .residual = std::nullopt};
    const linear::Coded qc = linear::quantize_norm(linear::Format::nvfp4, linear::Path::w4a8, ncfg, qx_dev.pointer, 0,
                                                   qrows, cols, qcm.pointer, 0, &qw_dev);
    linear::multiply(linear::Format::nvfp4, linear::Path::w4a8, qc, qw_dev, qy_dev.pointer, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> norm_f32(std::size_t(qrows) * cols);
    for (int r = 0; r < qrows; ++r) {
      double s2 = 0.0;
      for (int c = 0; c < cols; ++c) {
        const double v = double(__bfloat162float(qx[std::size_t(r) * cols + c]));
        s2 += v * v;
      }
      const double inv_rms = 1.0 / std::sqrt(s2 / double(cols) + 1e-6);
      for (int c = 0; c < cols; ++c) {
        const double v = double(__bfloat162float(qx[std::size_t(r) * cols + c]));
        const double wv = double(__bfloat162float(qw_norm[c]));
        norm_f32[std::size_t(r) * cols + c] =
            __bfloat162float(__float2bfloat16_rn(float(v * inv_rms * wv * (1.0 + qsc[c]) + qsh[c])));
      }
    }
    std::vector<std::uint8_t> qx_ref(std::size_t(qrows) * cols), sx_ref(std::size_t(qrows) * (cols / 32));
    linear::nvfp4::quantize_mxfp8_rows_host(norm_f32.data(), qrows, cols, qx_ref.data(), sx_ref.data(), false);
    std::vector<double> qy_ref(std::size_t(qrows) * qn);
    linear::nvfp4::gemm_a8_reference_host(qx_ref.data(), sx_ref.data(), qw_h.data(), sw_h.data(), sw2_h, qrows, qn,
                                          cols, qy_ref.data());
    std::vector<__nv_bfloat16> qy_got(std::size_t(qrows) * qn);
    CUDA_CHECK(cudaMemcpy(qy_got.data(), qy_dev.pointer, qy_got.size() * 2, cudaMemcpyDeviceToHost));
    const double rel_n = rel_l2_bf16(qy_got, qy_ref);
    std::printf("  [nvfp4a8 Norm cols=%-5d] rows=%-3d rel_l2=%.3e\n", cols, qrows, rel_n);
    require(rel_n < 8.0e-3, "NVFP4A8 quantize_norm mismatch at cols=" + std::to_string(cols));
  }

  bool threw_mismatch = false;
  try {
    linear::multiply(linear::Format::nvfp4, linear::Path::base, coded, w_dev, y_full.pointer, 0);
  } catch (const std::invalid_argument&) {
    threw_mismatch = true;
  }
  require(threw_mismatch, "passing MXFP8 coded to Path::base NVFP4 GEMM must throw std::invalid_argument");
}

void run_bench() {
  struct Shape {
    const char* name;
    int m, n, k;
    bool swiglu;
  };
  const Shape shapes[] = {
      {"qkv_proj", 8192, 9216, 3072, false},
      {"out_proj", 8192, 3072, 3072, false},
      {"mlp_fc1", 6144, 28672, 3072, true},
      {"mlp_fc2", 6144, 3072, 14336, false},
  };
  for (const Shape& s : shapes) {
    std::vector<float> wf(std::size_t(s.n) * s.k, 0.05f);
    Buffer<float> wf_dev(wf);
    Buffer<std::uint8_t> wm(linear::nvfp4::weight_bytes(s.n, s.k));
    const linear::Weight w = linear::nvfp4::place_weight(wm.pointer, s.n, s.k, 16);
    linear::nvfp4::quantize_weight(wf_dev.pointer, w, 0, true);
    std::vector<__nv_bfloat16> xh(std::size_t(s.m) * s.k, __float2bfloat16_rn(0.5f));
    Buffer<__nv_bfloat16> x_dev(xh);
    const int out_n = s.swiglu ? (s.n / 2) : s.n;
    Buffer<__nv_bfloat16> y_dev(std::size_t(s.m) * out_n);
    for (const linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
      Buffer<std::uint8_t> cm(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, s.m, s.k, path));
      const linear::Coded c = linear::quantize(linear::Format::nvfp4, path, linear::Input::plain, x_dev.pointer, s.m,
                                               s.k, cm.pointer, 0, &w);
      for (int i = 0; i < 5; ++i) {
        if (s.swiglu) linear::multiply_swiglu(linear::Format::nvfp4, path, c, w, y_dev.pointer, 0);
        else linear::multiply(linear::Format::nvfp4, path, c, w, y_dev.pointer, 0);
      }
      CUDA_CHECK(cudaDeviceSynchronize());
      cudaEvent_t t0, t1;
      CUDA_CHECK(cudaEventCreate(&t0));
      CUDA_CHECK(cudaEventCreate(&t1));
      constexpr int iters = 20;
      CUDA_CHECK(cudaEventRecord(t0, 0));
      for (int i = 0; i < iters; ++i) {
        if (s.swiglu) linear::multiply_swiglu(linear::Format::nvfp4, path, c, w, y_dev.pointer, 0);
        else linear::multiply(linear::Format::nvfp4, path, c, w, y_dev.pointer, 0);
      }
      CUDA_CHECK(cudaEventRecord(t1, 0));
      CUDA_CHECK(cudaEventSynchronize(t1));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
      const double per_ms = double(ms) / iters;
      const double tflops = (2.0 * double(s.m) * s.n * s.k) / (per_ms * 1e9);
      std::printf("  [bench %-7s %-10s] m=%-4d n=%-5d k=%-5d %.3f ms  %.1f TFLOP/s\n",
                  path == linear::Path::w4a8 ? "nvfp4a8" : "nvfp4", s.name, s.m, s.n, s.k, per_ms, tflops);
      CUDA_CHECK(cudaEventDestroy(t0));
      CUDA_CHECK(cudaEventDestroy(t1));
    }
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
    test_nvfp4a8_shapes_and_epilogues();
    if (bench) run_bench();
  });
}
