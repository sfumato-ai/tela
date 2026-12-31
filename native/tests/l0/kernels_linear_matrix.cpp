#include "common/gpu_support.h"
#include "common/int8_oracle.h"
#include "common/l0_harness.h"
#include "common/nvfp4_oracle.h"
#include "common/quant_stress.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "gpu/profile.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
using check::error_of;
using check::require;
using tela::test::l0::check_graph_rebind;
using tela::test::l0::fill_wide_range;
using tela::test::l0::fill_zero_rows;
using test_gpu::DeviceBuf;
using test_gpu::Int4DeviceWeight;
using test_gpu::Int4HostWeight;
using test_gpu::Rng;
using test_gpu::sz;

constexpr int k_rows = 32;
constexpr int k_cols = 256;
constexpr int k_out_rows = 128;
constexpr std::size_t k_blas_ws_bytes = 4u << 20;

struct Entry {
  const char* label;
  linear::Format format;
  linear::Path path;
  int nvfp4_rank;
};

constexpr Entry k_formats[] = {
    {"int8/base", linear::Format::int8, linear::Path::base, 0},
    {"int4/base", linear::Format::int4, linear::Path::base, 0},
    {"int4/w4a8", linear::Format::int4, linear::Path::w4a8, 0},
    {"nvfp4/base", linear::Format::nvfp4, linear::Path::base, 0},
    {"nvfp4/w4a8", linear::Format::nvfp4, linear::Path::w4a8, 0},
    {"nvfp4-r32/base", linear::Format::nvfp4, linear::Path::base, 32},
    {"nvfp4-r32/w4a8", linear::Format::nvfp4, linear::Path::w4a8, 32},
    {"bf16/base", linear::Format::bf16, linear::Path::base, 0},
};

constexpr linear::Input k_inputs[] = {
    linear::Input::plain,
    linear::Input::swiglu,
    linear::Input::gelu_tanh,
};

struct Shape {
  int m;
  int k;
  int n;
};

enum class FmtKind : std::uint8_t { bf16, int8, int4_base, int4_w4a8, fp8, nvfp4_base, nvfp4_w4a8 };

bool expect_supported(const gpu::Facts& facts, FmtKind kind) {
  switch (kind) {
    case FmtKind::bf16:
    case FmtKind::int8:
    case FmtKind::int4_w4a8:
      return true;
    case FmtKind::int4_base:
      return facts.cc < 90;
    case FmtKind::fp8:
      return facts.has_fp8;
    case FmtKind::nvfp4_base:
    case FmtKind::nvfp4_w4a8:
      return facts.has_fp4;
  }
  return false;
}

const char* input_name(linear::Input input) {
  switch (input) {
    case linear::Input::plain: return "plain";
    case linear::Input::swiglu: return "swiglu";
    case linear::Input::gelu_tanh: return "gelu_tanh";
  }
  return "unknown";
}

double gelu_tanh_f64(double x) {
  constexpr double k_sqrt_2_over_pi = 0.79788456080286535588;
  return 0.5 * x * (1.0 + std::tanh(k_sqrt_2_over_pi * (x + 0.044715 * x * x * x)));
}

std::vector<double> reference_act_f64(linear::Input input, const std::vector<__nv_bfloat16>& x, int rows, int cols) {
  switch (input) {
    case linear::Input::plain: return test_gpu::to_f64(x.data(), sz(rows, cols));
    case linear::Input::swiglu: return test_gpu::swiglu_host(x.data(), rows, cols);
    case linear::Input::gelu_tanh: {
      std::vector<double> out(sz(rows, cols));
      for (std::size_t i = 0; i < out.size(); ++i) out[i] = gelu_tanh_f64(test_gpu::scalar_f64(x[i]));
      return out;
    }
  }
  throw std::logic_error("unhandled linear::Input");
}

std::vector<float> to_f32_vec(const std::vector<double>& src) {
  std::vector<float> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = static_cast<float>(src[i]);
  return out;
}

std::vector<__nv_bfloat16> to_bf16_vec(const std::vector<double>& src) {
  std::vector<__nv_bfloat16> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = __float2bfloat16_rn(static_cast<float>(src[i]));
  return out;
}

std::vector<int> sample_rows(int m) {
  std::vector<int> out;
  if (m <= 16) {
    for (int r = 0; r < m; ++r) out.push_back(r);
    return out;
  }
  for (int r : {0, 1, 15, 16, m / 2, m - 2, m - 1}) {
    if (r >= 0 && r < m && std::find(out.begin(), out.end(), r) == out.end()) out.push_back(r);
  }
  return out;
}

void check_zero_rows_exact(const std::vector<__nv_bfloat16>& got, int m, int n, const std::string& tag) {
  const int targets[3] = {0, m / 2, m - 1};
  for (int r : targets) {
    for (int c = 0; c < n; ++c) {
      const float v = __bfloat162float(got[sz(r, n) + sz(c)]);
      require(std::isfinite(v) && std::fabs(v) <= 1e-6f,
              tag + ": zero input row " + std::to_string(r) + " produced " + std::to_string(v));
    }
  }
}

struct Result {
  bool ok = false;
  bool rejected = false;
  double rel_l2 = 0.0;
  std::string detail;
};

Result verify_bf16(linear::Input input, const DeviceBuf<__nv_bfloat16>& x_dev, const std::vector<double>& act_ref) {
  const std::size_t bytes = linear::coded_bytes(linear::Format::bf16, input, k_rows, k_cols, linear::Path::base);
  DeviceBuf<std::uint8_t> mem(bytes);
  const linear::Coded coded =
      linear::quantize(linear::Format::bf16, linear::Path::base, input, x_dev.ptr, k_rows, k_cols, mem.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto got = test_gpu::download_vec<__nv_bfloat16>(coded.codes, sz(k_rows, k_cols));
  const double rel = test_gpu::rel_l2(got, act_ref, true);
  return {rel <= 1.0e-2, false, rel, "coded"};
}

Result verify_int8(linear::Input input, const DeviceBuf<__nv_bfloat16>& x_dev, const std::vector<double>& act_ref,
                   Rng& rng) {
  const std::size_t bytes = linear::coded_bytes(linear::Format::int8, input, k_rows, k_cols, linear::Path::base);
  DeviceBuf<std::uint8_t> mem(bytes);
  const linear::Coded coded =
      linear::quantize(linear::Format::int8, linear::Path::base, input, x_dev.ptr, k_rows, k_cols, mem.ptr, 0);
  const auto w_f32 = test_gpu::rand_f32(rng, sz(k_out_rows, k_cols), 0.1);
  const test_gpu::Int8DeviceWeight dw(w_f32, k_out_rows, k_cols);
  DeviceBuf<__nv_bfloat16> y_dev(sz(k_rows, k_out_rows));
  linear::multiply(linear::Format::int8, linear::Path::base, coded, dw.view, y_dev.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto qx = test_gpu::download_vec<std::int8_t>(coded.codes, sz(k_rows, k_cols));
  const auto sx = test_gpu::download_vec<float>(coded.scale, sz(k_rows));
  std::vector<double> deq_x(sz(k_rows, k_cols)), rot_ref(sz(k_rows, k_cols));
  std::vector<std::vector<double>> act_rows;
  act_rows.reserve(sz(k_rows));
  for (int r = 0; r < k_rows; ++r) {
    std::vector<double> row(act_ref.begin() + std::ptrdiff_t(sz(r, k_cols)),
                            act_ref.begin() + std::ptrdiff_t(sz(r + 1, k_cols)));
    const auto rot = oracle::rotate(row);
    for (int c = 0; c < k_cols; ++c) {
      const std::size_t idx = sz(r, k_cols) + sz(c);
      deq_x[idx] = double(qx[idx]) * double(sx[sz(r)]);
      rot_ref[idx] = rot[sz(c)];
    }
    act_rows.push_back(std::move(row));
  }
  const double rel_q = test_gpu::rel_l2(deq_x, rot_ref, true);

  const auto w_codes = test_gpu::download_vec<std::int8_t>(dw.view.codes, sz(k_out_rows, k_cols));
  const auto w_scale = test_gpu::download_vec<float>(dw.view.scale, sz(k_out_rows));
  const auto ref = oracle::products(act_rows, w_codes.data(), w_scale.data(), k_out_rows, k_cols, {});
  const double rel_y = test_gpu::rel_l2(y_dev.download(), ref.exact, true);
  return {rel_q <= 2.0e-2 && rel_y <= 2.0e-2, false, std::max(rel_q, rel_y), "quant+gemm"};
}

Result verify_int4(linear::Path path, linear::Input input, const DeviceBuf<__nv_bfloat16>& x_dev,
                   const std::vector<double>& act_ref, Rng& rng) {
  const Int4HostWeight hw = test_gpu::make_int4_weight(rng, k_out_rows, k_cols, 32, 256, false);
  const Int4DeviceWeight dw(hw);
  const std::size_t bytes = linear::coded_bytes(linear::Format::int4, input, k_rows, k_cols, path);
  DeviceBuf<std::uint8_t> mem(bytes);
  const linear::Coded coded =
      linear::quantize(linear::Format::int4, path, input, x_dev.ptr, k_rows, k_cols, mem.ptr, 0, &dw.view);
  DeviceBuf<__nv_bfloat16> y_dev(sz(k_rows, k_out_rows));
  linear::multiply(linear::Format::int4, path, coded, dw.view, y_dev.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto y_got = y_dev.download();
  const auto act_bf16 = to_bf16_vec(act_ref);
  std::vector<double> y_ref(sz(k_rows, k_out_rows));
  for (int r = 0; r < k_rows; ++r) {
    const auto row_ref = test_gpu::oracle_row_int4(act_bf16.data() + sz(r, k_cols), hw, path);
    for (int c = 0; c < k_out_rows; ++c) y_ref[sz(r, k_out_rows) + sz(c)] = row_ref[sz(c)];
  }
  const double rel = test_gpu::rel_l2(y_got, y_ref, true);
  return {rel <= 1.0e-2, false, rel, "quant+gemm"};
}

Result verify_nvfp4(linear::Path path, int rank, linear::Input input, const DeviceBuf<__nv_bfloat16>& x_dev,
                    const std::vector<double>& act_ref, Rng& rng) {
  const std::size_t w_bytes = linear::nvfp4::weight_bytes(k_out_rows, k_cols, false, rank);
  DeviceBuf<std::uint8_t> w_mem(w_bytes);
  const linear::Weight w = linear::nvfp4::place_weight(w_mem.ptr, k_out_rows, k_cols, 0, false, rank);
  std::vector<__nv_bfloat16> ld_h;
  if (rank > 0) {
    ld_h = test_gpu::rand_bf16(rng, sz(rank, k_cols), 0.2);
    test_gpu::upload_vec(const_cast<__nv_bfloat16*>(w.lora_down), ld_h);
  }
  const std::size_t bytes =
      rank > 0 ? linear::nvfp4::coded_bytes(input, k_rows, k_cols, path, rank)
               : linear::coded_bytes(linear::Format::nvfp4, input, k_rows, k_cols, path);
  DeviceBuf<std::uint8_t> mem(bytes);
  const linear::Coded coded =
      rank > 0 ? linear::nvfp4::quantize(input, x_dev.ptr, k_rows, k_cols, w, mem.ptr, 0, path)
               : linear::quantize(linear::Format::nvfp4, path, input, x_dev.ptr, k_rows, k_cols, mem.ptr, 0, &w);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto act_f32 = to_f32_vec(act_ref);
  double rel_q = 0.0;
  if (path == linear::Path::w4a8) {
    const auto qx = test_gpu::download_vec<std::uint8_t>(coded.codes, sz(k_rows, k_cols));
    const int k64 = linear::nvfp4::scale_k64_count(k_cols);
    const auto sx_p = test_gpu::download_vec<std::uint16_t>(coded.block_scale, sz(k64, coded.scale_stride));
    std::vector<double> deq(sz(k_rows, k_cols));
    for (int r = 0; r < k_rows; ++r) {
      for (int b32 = 0; b32 < k_cols / 32; ++b32) {
        const std::uint16_t pair = sx_p[sz(b32 >> 1, coded.scale_stride) + sz(r)];
        const std::uint8_t sf = static_cast<std::uint8_t>((b32 & 1) ? (pair >> 8) : (pair & 0xFFu));
        const double sc = double(linear::nvfp4::decode_ue8m0(sf));
        for (int j = 0; j < 32; ++j) {
          const std::size_t idx = sz(r, k_cols) + sz(b32 * 32 + j);
          deq[idx] = double(linear::nvfp4::decode_e4m3(qx[idx])) * sc;
        }
      }
    }
    rel_q = test_gpu::rel_l2(deq, act_ref, true);
  } else {
    const auto qx_got = test_gpu::download_vec<std::uint8_t>(coded.codes, sz(k_rows, k_cols / 2));
    const int k64 = linear::nvfp4::scale_k64_count(k_cols);
    const auto sx_p = test_gpu::download_vec<std::uint8_t>(coded.block_scale, sz(k64, coded.scale_stride) * 4u);
    const auto sx2_got = test_gpu::download_vec<float>(coded.scale, sz(k_rows));
    std::vector<std::uint8_t> sx_got(sz(k_rows, k_cols / 16));
    linear::nvfp4::unpack_scales_host(sx_p.data(), sx_got.data(), k_rows, k_cols);
    std::vector<std::uint8_t> qx_ref(sz(k_rows, k_cols / 2)), sx_ref(sz(k_rows, k_cols / 16));
    std::vector<float> sx2_ref(sz(k_rows)), deq_got(sz(k_rows, k_cols)), deq_ref(sz(k_rows, k_cols));
    linear::nvfp4::quantize_rows_host(act_f32.data(), k_rows, k_cols, qx_ref.data(), sx_ref.data(), sx2_ref.data(),
                                      false, true);
    for (int r = 0; r < k_rows; ++r) {
      linear::nvfp4::dequantize_host(qx_got.data() + sz(r, k_cols / 2), sx_got.data() + sz(r, k_cols / 16),
                                     sx2_got[sz(r)], 1, k_cols, deq_got.data() + sz(r, k_cols), false);
      linear::nvfp4::dequantize_host(qx_ref.data() + sz(r, k_cols / 2), sx_ref.data() + sz(r, k_cols / 16),
                                     sx2_ref[sz(r)], 1, k_cols, deq_ref.data() + sz(r, k_cols), false);
    }
    rel_q = test_gpu::rel_l2(deq_got, deq_ref, true);
  }

  double rel_lora = 0.0;
  if (rank > 0) {
    const auto got_t = test_gpu::download_vec<__nv_bfloat16>(coded.lora_t, sz(k_rows, rank));
    const auto ref_t = test_gpu::gemm_ref_f64(act_ref.data(), ld_h.data(), k_rows, rank, k_cols);
    rel_lora = test_gpu::rel_l2(got_t, ref_t, true);
  }
  const double lim_q = (path == linear::Path::w4a8) ? 5.0e-2 : 2.0e-2;
  return {rel_q <= lim_q && (rank == 0 || rel_lora <= 2.0e-2), false, std::max(rel_q, rel_lora),
          rank > 0 ? "coded+lora_t" : "coded"};
}

Result run_cell(const Entry& e, linear::Input input, const DeviceBuf<__nv_bfloat16>& x_dev,
                const std::vector<double>& act_ref, Rng& rng) {
  try {
    switch (e.format) {
      case linear::Format::bf16: return verify_bf16(input, x_dev, act_ref);
      case linear::Format::int8: return verify_int8(input, x_dev, act_ref, rng);
      case linear::Format::int4: return verify_int4(e.path, input, x_dev, act_ref, rng);
      case linear::Format::nvfp4: return verify_nvfp4(e.path, e.nvfp4_rank, input, x_dev, act_ref, rng);
    }
  } catch (const std::invalid_argument& ex) {
    return {true, true, 0.0, std::string("invalid_argument: ") + ex.what()};
  } catch (const std::runtime_error& ex) {
    if (cudaPeekAtLastError() != cudaSuccess) {
      return {false, false, 0.0, std::string("CUDA error: ") + ex.what()};
    }
    return {true, true, 0.0, std::string("runtime_error: ") + ex.what()};
  }
  return {false, false, 0.0, "unhandled format"};
}

int run_prime_shape_matrix(const gpu::Facts& facts, bool fast, cudaStream_t stream, Rng& rng) {
  std::vector<Shape> shapes;
  if (fast) {
    shapes = {{1, 256, 128}, {17, 320, 256}, {65, 256, 384}, {129, 1024, 128}};
  } else {
    for (int m : {1, 3, 7, 15, 17, 63, 65, 127, 129}) {
      for (int k : {256, 320, 1024}) {
        for (int n : {128, 256, 384}) shapes.push_back({m, k, n});
      }
    }
  }

  DeviceBuf<std::uint8_t> fp8_ws(facts.has_fp8 ? k_blas_ws_bytes : 256);
  int cells = 0;

  for (std::size_t si = 0; si < shapes.size(); ++si) {
    const Shape& s = shapes[si];
    const auto rows = sample_rows(s.m);
    const bool wide_case = (si % 3u == 0u);
    const bool zero_case = (si % 3u == 1u);

    std::vector<__nv_bfloat16> x_h(sz(s.m, s.k));
    if (wide_case) {
      fill_wide_range(std::span<__nv_bfloat16>(x_h), 0x1000ull + si);
      for (__nv_bfloat16& v : x_h) v = __float2bfloat16_rn(__bfloat162float(v) * 1e-3f);
    } else {
      x_h = test_gpu::rand_bf16_g4(rng, sz(s.m, s.k), 1.25, -0.15);
      if (zero_case) fill_zero_rows(std::span<__nv_bfloat16>(x_h), s.m, s.k);
    }
    const DeviceBuf<__nv_bfloat16> x_d(x_h);
    const std::string stag =
        "(" + std::to_string(s.m) + "x" + std::to_string(s.k) + "x" + std::to_string(s.n) + ")";

    // 1. BF16
    {
      const auto w_h = test_gpu::rand_bf16_g4(rng, sz(s.n, s.k), 0.25, 0.0);
      const DeviceBuf<__nv_bfloat16> w_d(w_h);
      DeviceBuf<std::uint8_t> mem(linear::coded_bytes(linear::Format::bf16, linear::Input::plain, s.m, s.k,
                                                      linear::Path::base));
      DeviceBuf<__nv_bfloat16> y_d(sz(s.m, s.n));
      y_d.poison_nan(stream);
      const linear::Coded c =
          linear::quantize(linear::Format::bf16, linear::Path::base, linear::Input::plain, x_d.ptr, s.m, s.k, mem.ptr,
                           stream);
      const linear::Weight w{.codes = w_d.ptr, .rows = s.n, .cols = s.k};
      linear::multiply(linear::Format::bf16, linear::Path::base, c, w, y_d.ptr, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto got = y_d.download(stream);
      if (zero_case) check_zero_rows_exact(got, s.m, s.n, "bf16 " + stag);
      double num = 0.0, den = 0.0;
      for (int r : rows) {
        for (int col = 0; col < s.n; ++col) {
          double acc = 0.0;
          for (int i = 0; i < s.k; ++i) {
            acc += double(__bfloat162float(x_h[sz(r, s.k) + sz(i)])) *
                   double(__bfloat162float(w_h[sz(col, s.k) + sz(i)]));
          }
          const double g = double(__bfloat162float(got[sz(r, s.n) + sz(col)]));
          require(std::isfinite(g), "bf16 non-finite " + stag);
          num += (g - acc) * (g - acc);
          den += acc * acc;
        }
      }
      const double rl2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
      require(rl2 <= 2e-2, "bf16 " + stag + " rel_l2=" + std::to_string(rl2));
      ++cells;
    }

    // 2. INT8 (Hadamard requires K % 256 == 0; K=320 must fail fast cleanly)
    {
      if ((s.k % 256) != 0) {
        DeviceBuf<std::uint8_t> mem(256u * 1024u);
        const std::string err = error_of([&] {
          (void)linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, x_d.ptr, s.m, s.k,
                                 mem.ptr, stream);
        });
        require(!err.empty(), "int8 non-256 K=" + std::to_string(s.k) + " must fail fast");
        ++cells;
      } else {
        const auto w_f32 = test_gpu::rand_f32(rng, sz(s.n, s.k), 0.12);
        const test_gpu::Int8DeviceWeight dw(w_f32, s.n, s.k);
        DeviceBuf<std::uint8_t> mem(linear::coded_bytes(linear::Format::int8, linear::Input::plain, s.m, s.k,
                                                        linear::Path::base));
        DeviceBuf<__nv_bfloat16> y_d(sz(s.m, s.n));
        y_d.poison_nan(stream);
        const linear::Coded c =
            linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, x_d.ptr, s.m, s.k, mem.ptr,
                             stream);
        linear::multiply(linear::Format::int8, linear::Path::base, c, dw.view, y_d.ptr, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto got = y_d.download(stream);
        if (zero_case) check_zero_rows_exact(got, s.m, s.n, "int8 " + stag);
        const auto wc = test_gpu::download_vec<std::int8_t>(dw.view.codes, sz(s.n, s.k));
        const auto ws = test_gpu::download_vec<float>(dw.view.scale, sz(s.n));
        double num = 0.0, den = 0.0;
        for (int r : rows) {
          const auto x_rot = oracle::rotate(test_gpu::to_f64(x_h.data() + sz(r, s.k), sz(s.k)));
          for (int col = 0; col < s.n; ++col) {
            double acc = 0.0;
            for (int i = 0; i < s.k; ++i) acc += x_rot[sz(i)] * double(wc[sz(col, s.k) + sz(i)]);
            const double ref_v = acc * double(ws[sz(col)]);
            const double g = double(__bfloat162float(got[sz(r, s.n) + sz(col)]));
            require(std::isfinite(g), "int8 non-finite " + stag);
            num += (g - ref_v) * (g - ref_v);
            den += ref_v * ref_v;
          }
        }
        const double rl2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
        const double tol = wide_case ? 8e-2 : 3.5e-2;
        require(rl2 <= tol, "int8 " + stag + " rel_l2=" + std::to_string(rl2));
        ++cells;
      }
    }

    // 3. INT4 (w4a8 always; base via expect_supported)
    {
      const int grp = (s.k % 256 == 0) ? 256 : 64;
      const Int4HostWeight hw = test_gpu::make_int4_weight(rng, s.n, s.k, 32, grp, false);
      const Int4DeviceWeight dw(hw);
      for (const auto& [kind, path] : {std::pair{FmtKind::int4_w4a8, linear::Path::w4a8},
                                       std::pair{FmtKind::int4_base, linear::Path::base}}) {
        DeviceBuf<std::uint8_t> mem(test_gpu::int4_coded_bytes(path, s.m, s.k, 32, grp));
        DeviceBuf<__nv_bfloat16> y_d(sz(s.m, s.n));
        y_d.poison_nan(stream);
        if (!expect_supported(facts, kind)) {
          const std::string err = error_of([&] {
            const linear::Coded c =
                linear::quantize(linear::Format::int4, path, linear::Input::plain, x_d.ptr, s.m, s.k, mem.ptr, stream,
                                 &dw.view);
            linear::multiply(linear::Format::int4, path, c, dw.view, y_d.ptr, stream);
          });
          require(!err.empty(), "unsupported int4 path must fail fast " + stag);
          ++cells;
          continue;
        }
        const linear::Coded c =
            linear::quantize(linear::Format::int4, path, linear::Input::plain, x_d.ptr, s.m, s.k, mem.ptr, stream,
                             &dw.view);
        linear::multiply(linear::Format::int4, path, c, dw.view, y_d.ptr, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto got = y_d.download(stream);
        if (zero_case) check_zero_rows_exact(got, s.m, s.n, "int4 " + stag);
        double num = 0.0, den = 0.0;
        for (int r : rows) {
          const auto ref_row = test_gpu::oracle_row_int4(x_h.data() + sz(r, s.k), hw, path);
          for (int col = 0; col < s.n; ++col) {
            const double g = double(__bfloat162float(got[sz(r, s.n) + sz(col)]));
            require(std::isfinite(g), "int4 non-finite " + stag);
            num += (g - ref_row[sz(col)]) * (g - ref_row[sz(col)]);
            den += ref_row[sz(col)] * ref_row[sz(col)];
          }
        }
        const double rl2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
        const double tol = wide_case ? 8e-2 : 3e-2;
        require(rl2 <= tol, "int4 " + stag + " rel_l2=" + std::to_string(rl2));
        ++cells;
      }
    }

    // 4. FP8 (sm_89+; fail-fast false on sm_86)
    {
      std::vector<std::uint8_t> x_fp8(sz(s.m, s.k), 0u), w_fp8(sz(s.n, s.k), 0u);
      for (std::size_t i = 0; i < x_fp8.size(); ++i) {
        x_fp8[i] = linear::nvfp4::encode_e4m3(std::clamp(__bfloat162float(x_h[i]), -448.0f, 448.0f));
      }
      for (std::uint8_t& c : w_fp8) c = linear::nvfp4::encode_e4m3(static_cast<float>(rng.uniform() - 0.5));
      const DeviceBuf<std::uint8_t> xf_d(x_fp8), wf_d(w_fp8);
      DeviceBuf<__nv_bfloat16> y_d(sz(s.m, s.n));
      y_d.poison_nan(stream);
      const bool ok = linear::try_dense_gemm(linear::DenseGemm{.w = wf_d.ptr,
                                                               .x = xf_d.ptr,
                                                               .y = y_d.ptr,
                                                               .m = s.m,
                                                               .n = s.n,
                                                               .k = s.k,
                                                               .ab_type = CUDA_R_8F_E4M3,
                                                               .cd_type = CUDA_R_16BF,
                                                               .compute = CUBLAS_COMPUTE_32F,
                                                               .min_align = 16,
                                                               .workspace = fp8_ws.ptr,
                                                               .workspace_bytes = fp8_ws.bytes()},
                                             stream);
      if (!expect_supported(facts, FmtKind::fp8)) {
        require(!ok, "fp8 try_dense_gemm must return false on sm_" + std::to_string(facts.cc));
        ++cells;
      } else {
        require(ok, "fp8 try_dense_gemm failed " + stag);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto got = y_d.download(stream);
        if (zero_case) check_zero_rows_exact(got, s.m, s.n, "fp8 " + stag);
        double num = 0.0, den = 0.0;
        for (int r : rows) {
          for (int col = 0; col < s.n; ++col) {
            double acc = 0.0;
            for (int i = 0; i < s.k; ++i) {
              acc += double(linear::nvfp4::decode_e4m3(x_fp8[sz(r, s.k) + sz(i)])) *
                     double(linear::nvfp4::decode_e4m3(w_fp8[sz(col, s.k) + sz(i)]));
            }
            const double g = double(__bfloat162float(got[sz(r, s.n) + sz(col)]));
            require(std::isfinite(g), "fp8 non-finite " + stag);
            num += (g - acc) * (g - acc);
            den += acc * acc;
          }
        }
        const double rl2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
        require(rl2 <= 3e-2, "fp8 " + stag + " rel_l2=" + std::to_string(rl2));
        ++cells;
      }
    }

    // 5. NVFP4 (base + w4a8; fail-fast on non-sm_120)
    if (si < 4u || !fast) {
      for (const auto& [kind, path] : {std::pair{FmtKind::nvfp4_base, linear::Path::base},
                                       std::pair{FmtKind::nvfp4_w4a8, linear::Path::w4a8}}) {
        DeviceBuf<std::uint8_t> w_mem(linear::nvfp4::weight_bytes(s.n, s.k));
        const linear::Weight w = linear::nvfp4::place_weight(w_mem.ptr, s.n, s.k, 0);
        const auto w_f32 = test_gpu::rand_f32(rng, sz(s.n, s.k), 0.2);
        const DeviceBuf<float> wf_d(w_f32);
        linear::nvfp4::quantize_weight(wf_d.ptr, w, stream, true);
        DeviceBuf<std::uint8_t> mem(linear::coded_bytes(linear::Format::nvfp4, linear::Input::plain, s.m, s.k, path));
        DeviceBuf<__nv_bfloat16> y_d(sz(s.m, s.n));
        y_d.poison_nan(stream);
        const linear::Coded c =
            linear::quantize(linear::Format::nvfp4, path, linear::Input::plain, x_d.ptr, s.m, s.k, mem.ptr, stream, &w);
        if (!expect_supported(facts, kind)) {
          CUDA_CHECK(cudaStreamSynchronize(stream));
          const std::string err = error_of([&] { linear::multiply(linear::Format::nvfp4, path, c, w, y_d.ptr, stream); });
          require(!err.empty(), "nvfp4 multiply must fail fast on sm_" + std::to_string(facts.cc));
          ++cells;
        } else {
          linear::multiply(linear::Format::nvfp4, path, c, w, y_d.ptr, stream);
          CUDA_CHECK(cudaStreamSynchronize(stream));
          const auto got = y_d.download(stream);
          if (zero_case) check_zero_rows_exact(got, s.m, s.n, "nvfp4 " + stag);
          double num = 0.0, den = 0.0;
          for (int r : rows) {
            for (int col = 0; col < s.n; ++col) {
              double acc = 0.0;
              for (int i = 0; i < s.k; ++i) {
                acc += double(__bfloat162float(x_h[sz(r, s.k) + sz(i)])) * double(w_f32[sz(col, s.k) + sz(i)]);
              }
              const double g = double(__bfloat162float(got[sz(r, s.n) + sz(col)]));
              require(std::isfinite(g), "nvfp4 non-finite " + stag);
              num += (g - acc) * (g - acc);
              den += acc * acc;
            }
          }
          const double rl2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
          const double tol = wide_case ? 0.25 : 0.15;
          require(rl2 <= tol, "nvfp4 " + stag + " rel_l2=" + std::to_string(rl2));
          ++cells;
        }
      }
    }
  }
  return cells;
}

void run_guards_and_graph_rebind(const gpu::Facts& facts, cudaStream_t stream, Rng& rng) {
  // Unaligned / bad-dim / null fail-fast guards.
  {
    DeviceBuf<__nv_bfloat16> x_d(sz(17, 256));
    DeviceBuf<std::uint8_t> mem(256u * 1024u);
    require(!error_of([&] {
               (void)linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, x_d.ptr, 17, 250,
                                      mem.ptr, stream);
             }).empty(),
            "int8 unaligned K=250 must fail fast");
    require(!error_of([&] {
               (void)linear::nvfp4::place_weight(mem.ptr + 1, 128, 256, 0);
             }).empty(),
            "nvfp4 unaligned pointer must fail fast");
    require(!error_of([&] {
               (void)linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain, x_d.ptr, 17, 256,
                                      mem.ptr, stream, nullptr);
             }).empty(),
            "int4 quantize with null weight must fail fast");
  }

  // CUDA Graph capture -> replay A -> rebind B -> bitwise parity vs eager.
  constexpr int m = 17, k = 256, n = 128;
  std::vector<__nv_bfloat16> xa_h(sz(m, k)), xb_h(sz(m, k));
  fill_wide_range(std::span<__nv_bfloat16>(xa_h), 0xA11CEull);
  fill_wide_range(std::span<__nv_bfloat16>(xb_h), 0xB0B00ull);
  for (__nv_bfloat16& v : xa_h) v = __float2bfloat16_rn(__bfloat162float(v) * 1e-3f);
  for (__nv_bfloat16& v : xb_h) v = __float2bfloat16_rn(__bfloat162float(v) * 1e-3f);
  const DeviceBuf<__nv_bfloat16> xa_d(xa_h), xb_d(xb_h);
  DeviceBuf<__nv_bfloat16> ya_d(sz(m, n)), yb_d(sz(m, n));

  // BF16 rebind
  {
    const DeviceBuf<__nv_bfloat16> w_d(test_gpu::rand_bf16_g4(rng, sz(n, k), 0.2, 0.0));
    DeviceBuf<std::uint8_t> mem(linear::coded_bytes(linear::Format::bf16, linear::Input::plain, m, k,
                                                    linear::Path::base));
    const linear::Weight w{.codes = w_d.ptr, .rows = n, .cols = k};
    check_graph_rebind(
        stream,
        [&](cudaStream_t st, bool use_b) {
          const linear::Coded c = linear::quantize(linear::Format::bf16, linear::Path::base, linear::Input::plain,
                                                   use_b ? xb_d.ptr : xa_d.ptr, m, k, mem.ptr, st);
          linear::multiply(linear::Format::bf16, linear::Path::base, c, w, use_b ? yb_d.ptr : ya_d.ptr, st);
        },
        ya_d.ptr, yb_d.ptr, sz(m, n), "bf16_rebind");
  }

  // INT8 rebind
  {
    const test_gpu::Int8DeviceWeight dw(test_gpu::rand_f32(rng, sz(n, k), 0.1), n, k);
    DeviceBuf<std::uint8_t> mem(linear::coded_bytes(linear::Format::int8, linear::Input::plain, m, k,
                                                    linear::Path::base));
    check_graph_rebind(
        stream,
        [&](cudaStream_t st, bool use_b) {
          const linear::Coded c = linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain,
                                                   use_b ? xb_d.ptr : xa_d.ptr, m, k, mem.ptr, st);
          linear::multiply(linear::Format::int8, linear::Path::base, c, dw.view, use_b ? yb_d.ptr : ya_d.ptr, st);
        },
        ya_d.ptr, yb_d.ptr, sz(m, n), "int8_rebind");
  }

  // INT4/W4A8 rebind
  {
    const Int4HostWeight hw = test_gpu::make_int4_weight(rng, n, k, 32, 256, false);
    const Int4DeviceWeight dw(hw);
    DeviceBuf<std::uint8_t> mem(linear::coded_bytes(linear::Format::int4, linear::Input::plain, m, k,
                                                    linear::Path::w4a8));
    check_graph_rebind(
        stream,
        [&](cudaStream_t st, bool use_b) {
          const linear::Coded c = linear::quantize(linear::Format::int4, linear::Path::w4a8, linear::Input::plain,
                                                   use_b ? xb_d.ptr : xa_d.ptr, m, k, mem.ptr, st, &dw.view);
          linear::multiply(linear::Format::int4, linear::Path::w4a8, c, dw.view, use_b ? yb_d.ptr : ya_d.ptr, st);
        },
        ya_d.ptr, yb_d.ptr, sz(m, n), "int4_w4a8_rebind");
  }

  // FP8 rebind on sm_89+
  if (expect_supported(facts, FmtKind::fp8)) {
    std::vector<std::uint8_t> xfa(sz(m, k)), xfb(sz(m, k)), wf(sz(n, k));
    for (std::size_t i = 0; i < xfa.size(); ++i) {
      xfa[i] = linear::nvfp4::encode_e4m3(std::clamp(__bfloat162float(xa_h[i]), -448.0f, 448.0f));
      xfb[i] = linear::nvfp4::encode_e4m3(std::clamp(__bfloat162float(xb_h[i]), -448.0f, 448.0f));
    }
    for (std::uint8_t& c : wf) c = linear::nvfp4::encode_e4m3(static_cast<float>(rng.uniform() - 0.5));
    const DeviceBuf<std::uint8_t> xfa_d(xfa), xfb_d(xfb), wf_d(wf);
    DeviceBuf<std::uint8_t> ws(k_blas_ws_bytes);
    check_graph_rebind(
        stream,
        [&](cudaStream_t st, bool use_b) {
          const bool ok = linear::try_dense_gemm(linear::DenseGemm{.w = wf_d.ptr,
                                                                   .x = use_b ? xfb_d.ptr : xfa_d.ptr,
                                                                   .y = use_b ? yb_d.ptr : ya_d.ptr,
                                                                   .m = m,
                                                                   .n = n,
                                                                   .k = k,
                                                                   .ab_type = CUDA_R_8F_E4M3,
                                                                   .cd_type = CUDA_R_16BF,
                                                                   .compute = CUBLAS_COMPUTE_32F,
                                                                   .min_align = 16,
                                                                   .workspace = ws.ptr,
                                                                   .workspace_bytes = ws.bytes()},
                                                 st);
          require(ok, "fp8 graph rebind gemm failed");
        },
        ya_d.ptr, yb_d.ptr, sz(m, n), "fp8_rebind");
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string filter;
  bool fast = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--filter" && i + 1 < argc) filter = argv[++i];
    else if (arg == "--fast") fast = true;
  }

  return test_gpu::run("kernels_linear_matrix", [&] {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const gpu::Facts facts = gpu::read(dev);
    const gpu::Stream stream = gpu::Stream::create(false);
    Rng rng{2026};

    const auto x_plain_h = test_gpu::rand_bf16_g4(rng, sz(k_rows, k_cols), 1.5, -0.3);
    const auto x_swiglu_h = test_gpu::rand_bf16_g4(rng, sz(k_rows, 2 * k_cols), 1.5, -0.3);
    const DeviceBuf<__nv_bfloat16> x_plain_dev(x_plain_h);
    const DeviceBuf<__nv_bfloat16> x_swiglu_dev(x_swiglu_h);

    int passed = 0, rejected = 0, failed = 0;
    for (const Entry& e : k_formats) {
      for (const linear::Input input : k_inputs) {
        const std::string tag = std::string(e.label) + " x " + input_name(input);
        if (!filter.empty() && tag.find(filter) == std::string::npos) continue;
        const auto& x_h = (input == linear::Input::swiglu) ? x_swiglu_h : x_plain_h;
        const auto& x_d = (input == linear::Input::swiglu) ? x_swiglu_dev : x_plain_dev;
        const auto act_ref = reference_act_f64(input, x_h, k_rows, k_cols);
        const Result r = run_cell(e, input, x_d, act_ref, rng);
        if (r.ok) {
          ++passed;
          if (r.rejected) ++rejected;
        } else {
          ++failed;
          std::printf("  FAIL            %-28s  rel_l2=%.3e (%s)\n", tag.c_str(), r.rel_l2, r.detail.c_str());
        }
      }
    }
    require(failed == 0, "linear Format x Input matrix had " + std::to_string(failed) + " failure(s)");

    int shape_cells = 0;
    if (filter.empty()) {
      shape_cells = run_prime_shape_matrix(facts, fast, stream.get(), rng);
      run_guards_and_graph_rebind(facts, stream.get(), rng);
    }
    std::printf("PASS kernels_linear_matrix (fast=%d, sm_%d): %d fmt*in (%d rejected) + %d prime-shape cells + rebind\n",
                fast ? 1 : 0, facts.cc, passed, rejected, shape_cells);
  });
}
