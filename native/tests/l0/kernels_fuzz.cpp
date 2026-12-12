#include "check.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "gpu/profile.h"
#include "int8_oracle.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Int4HostWeight;
using test_gpu::Rng;
using test_gpu::sz;

constexpr std::uint64_t k_default_fuzz_seed = 0x7E1AF022ull;

std::uint64_t resolve_fuzz_seed() {
  const std::string env = os::env_var("TELA_FUZZ_SEED");
  if (env.empty()) return k_default_fuzz_seed;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(env.c_str(), &end, 0);
  if (end == env.c_str() || *end != '\0' || parsed == 0) return k_default_fuzz_seed;
  return static_cast<std::uint64_t>(parsed);
}

double vec_rms(const std::vector<double>& v) noexcept {
  double ss = 0.0;
  for (double x : v) ss += x * x;
  return std::sqrt(ss / static_cast<double>(std::max<std::size_t>(1, v.size())));
}

std::vector<__nv_bfloat16> make_snapped_sparse_bf16(Rng& rng, int m, int cols) {
  std::vector<__nv_bfloat16> x(sz(m, cols), __float2bfloat16_rn(0.0f));
  for (__nv_bfloat16& v : x) {
    if ((rng.next() % 4u) == 0u) {
      const int q = static_cast<int>(rng.next() % 17u) - 8;
      v = __float2bfloat16_rn(static_cast<float>(q) * 0.25f);
    }
  }
  return x;
}

void run_int8_fuzz_case(Rng& rng, int m, int n, int k, cudaStream_t stream) {
  std::vector<std::int8_t> w_codes(sz(n, k), 0);
  std::vector<float> w_scale(sz(n), 0.0f);
  for (int r = 0; r < n; ++r) {
    w_scale[sz(r)] = static_cast<float>(0.015625 * (1 + int(rng.next() % 4u)));
    for (int c = 0; c < k; ++c) {
      if ((rng.next() % 5u) == 0u) {
        w_codes[sz(r, k) + sz(c)] = static_cast<std::int8_t>(int(rng.next() % 33u) - 16);
      }
    }
  }
  const auto x_host = make_snapped_sparse_bf16(rng, m, k);
  const DeviceBuf<std::int8_t> d_codes(w_codes);
  const DeviceBuf<float> d_scale(w_scale);
  const DeviceBuf<__nv_bfloat16> d_x(x_host);
  DeviceBuf<std::uint8_t> mem(linear::coded_bytes(linear::Format::int8, linear::Input::plain, m, k));
  DeviceBuf<__nv_bfloat16> d_y(sz(m, n));
  mem.poison(0xFF, stream);
  d_y.poison_nan(stream);

  const linear::Weight w{.codes = d_codes.ptr, .scale = d_scale.ptr, .rows = n, .cols = k};
  const linear::Coded coded =
      linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, d_x.ptr, m, k, mem.ptr, stream);
  linear::multiply(linear::Format::int8, linear::Path::base, coded, w, d_y.ptr, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const auto y_host = d_y.download(stream);
  std::vector<std::vector<double>> rows;
  rows.reserve(sz(m));
  for (int r = 0; r < m; ++r) rows.push_back(test_gpu::to_f64(x_host.data() + sz(r, k), sz(k)));
  const auto ref = oracle::products(rows, w_codes.data(), w_scale.data(), n, k, {});
  require(vec_rms(ref.exact) > 0.05, "int8 fuzz tautology guard: rms(ref) too small");

  std::vector<double> got(y_host.size());
  for (std::size_t i = 0; i < y_host.size(); ++i) {
    const double v = test_gpu::scalar_f64(y_host[i]);
    require(std::isfinite(v), "int8 fuzz: non-finite output");
    got[i] = v;
  }
  const double rel = check::rel_l2(got, ref.exact);
  const double floor_rel = check::rel_l2(ref.floor, ref.exact);
  require(rel <= std::max(0.02, 1.08 * floor_rel),
          "int8 fuzz mismatch m=" + std::to_string(m) + " n=" + std::to_string(n) + " k=" + std::to_string(k) +
              " rel=" + std::to_string(rel) + " floor=" + std::to_string(floor_rel));
}

void run_quant_fuzz(Rng& rng, cudaStream_t stream) {
  constexpr std::array<int, 11> k_m_pool = {1, 2, 3, 7, 8, 9, 15, 16, 31, 33, 65};
  constexpr std::array<int, 5> k_n_pool = {64, 128, 192, 256, 320};
  constexpr std::array<int, 4> k_k_pool = {256, 512, 768, 1024};

  int cases_checked = 0;
  for (int trial = 0; trial < 36; ++trial) {
    const int m = k_m_pool[static_cast<std::size_t>(rng.next()) % k_m_pool.size()];
    const int n = k_n_pool[static_cast<std::size_t>(rng.next()) % k_n_pool.size()];
    const int k = k_k_pool[static_cast<std::size_t>(rng.next()) % k_k_pool.size()];

    const int kind = trial % 3;
    if (kind == 0) {
      run_int8_fuzz_case(rng, m, n, k, stream);
    } else {
      const linear::Path path = (kind == 1) ? linear::Path::base : linear::Path::w4a8;
      const int grp = ((trial / 3) % 2 == 0) ? 128 : 64;
      const int rank = ((trial / 3) % 3 == 0) ? 32 : 64;
      const Int4HostWeight hw = test_gpu::make_int4_weight(rng, n, k, rank, grp, (trial & 1) != 0);
      const auto x_host = test_gpu::rand_bf16_g4(rng, sz(m, k), 0.5);
      std::vector<int> rows;
      const int n_check = std::min(m, 4);
      for (int ri = 0; ri < n_check; ++ri) rows.push_back((ri * (m - 1)) / std::max(1, n_check - 1));
      const double rel = test_gpu::run_int4_oracle(hw, x_host, m, path, rows, false, false);
      require(std::isfinite(rel) && rel < 8.0e-3,
              "int4/w4a8 fuzz mismatch m=" + std::to_string(m) + " n=" + std::to_string(n) + " k=" + std::to_string(k) +
                  " rel=" + std::to_string(rel));
    }
    ++cases_checked;
  }
  std::printf("PASS kernels_fuzz part A: %d snapped-grid / non-pow2 quant cases verified\n", cases_checked);
}

struct GemmShape {
  const char* tag;
  int m, n, k;
};

void run_cublaslt_sweep(const gpu::Facts& facts, Rng& rng, cudaStream_t stream) {
  constexpr std::array<GemmShape, 18> k_bf16_shapes = {{
      {"h3_qkv_m17", 17, 6144, 5376},
      {"h3_out_m33", 33, 5376, 5376},
      {"h3_fc1_m65", 65, 14336, 5376},
      {"h3_fc2_m129", 129, 5376, 14336},
      {"h3_adaln_m7", 7, 5376, 256},
      {"h3_lora_down_m256", 256, 64, 5376},
      {"h3_lora_up_m256", 256, 5376, 64},
      {"qwen3vl_qkv_m128", 128, 6144, 5120},
      {"qwen3vl_o_m128", 128, 5120, 5120},
      {"qwen3vl_mlp_m64", 64, 25600, 5120},
      {"vae_proj_m256", 256, 1024, 1024},
      {"vae_mlp_m196", 196, 4096, 1024},
      {"relayvsr_qkv_m96", 96, 3072, 1536},
      {"seedvr2_qkv_m144", 144, 7680, 2560},
      {"odd_m1_n128_k512", 1, 128, 512},
      {"odd_m3_n192_k768", 3, 192, 768},
      {"odd_m15_n320_k1024", 15, 320, 1024},
      {"odd_m31_n512_k1536", 31, 512, 1536},
  }};

  constexpr std::size_t k_ws_bytes = std::size_t(32) << 20;
  DeviceBuf<std::uint8_t> ws(k_ws_bytes);

  std::size_t max_x = 0, max_w = 0, max_y = 0;
  for (const GemmShape& s : k_bf16_shapes) {
    max_x = std::max(max_x, sz(s.m, s.k));
    max_w = std::max(max_w, sz(s.n, s.k));
    max_y = std::max(max_y, sz(s.m, s.n));
  }

  const auto x_host = test_gpu::rand_bf16_g4(rng, max_x, 0.25);
  const auto w_host = test_gpu::rand_bf16_g4(rng, max_w, 0.125);
  const DeviceBuf<__nv_bfloat16> x_dev(x_host);
  const DeviceBuf<__nv_bfloat16> w_dev(w_host);
  DeviceBuf<__nv_bfloat16> y_bf16(max_y);

  for (const GemmShape& s : k_bf16_shapes) {
    y_bf16.poison_nan(stream);
    linear::DenseGemm g{};
    g.w = w_dev.ptr;
    g.x = x_dev.ptr;
    g.y = y_bf16.ptr;
    g.m = s.m;
    g.n = s.n;
    g.k = s.k;
    g.ab_type = CUDA_R_16BF;
    g.cd_type = CUDA_R_16BF;
    g.compute = CUBLAS_COMPUTE_32F;
    g.workspace = ws.ptr;
    g.workspace_bytes = ws.bytes();
    require(linear::try_dense_gemm(g, stream), std::string("BF16 try_dense_gemm failed on ") + s.tag);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (const std::pair<int, int> pos : {std::pair{0, 0}, std::pair{s.m - 1, s.n - 1}}) {
      __nv_bfloat16 got_b{};
      const std::size_t idx = sz(pos.first, s.n) + sz(pos.second);
      CUDA_CHECK(cudaMemcpy(&got_b, y_bf16.ptr + idx, sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
      const double got_v = test_gpu::scalar_f64(got_b);
      double ref_v = 0.0;
      const std::size_t x_off = sz(pos.first, s.k);
      const std::size_t w_off = sz(pos.second, s.k);
      for (int ki = 0; ki < s.k; ++ki) {
        ref_v += test_gpu::scalar_f64(x_host[x_off + sz(ki)]) * test_gpu::scalar_f64(w_host[w_off + sz(ki)]);
      }
      require(std::isfinite(got_v), std::string("BF16 non-finite on ") + s.tag);
      require(std::fabs(got_v - ref_v) <= 0.03 * std::fabs(ref_v) + 0.03,
              std::string("BF16 corner mismatch on ") + s.tag);
    }
  }

  constexpr std::array<GemmShape, 4> k_quant_shapes = {{
      {"q_h3_256", 256, 2048, 2048},
      {"q_h3_128", 128, 4096, 2048},
      {"q_qwen_256", 256, 2560, 2560},
      {"q_vae_256", 256, 1024, 4096},
  }};
  std::size_t max_qx = 0, max_qw = 0, max_qy = 0;
  for (const GemmShape& s : k_quant_shapes) {
    max_qx = std::max(max_qx, sz(s.m, s.k));
    max_qw = std::max(max_qw, sz(s.n, s.k));
    max_qy = std::max(max_qy, sz(s.m, s.n));
  }

  int fp8_checked = 0;
  if (facts.has_fp8) {
    std::vector<__nv_fp8_e4m3> x_fp8_h(max_qx);
    std::vector<__nv_fp8_e4m3> w_fp8_h(max_qw);
    for (auto& c : x_fp8_h) c = __nv_fp8_e4m3(static_cast<float>(rng.uniform() * 2.0 - 1.0));
    for (auto& c : w_fp8_h) c = __nv_fp8_e4m3(static_cast<float>(rng.uniform() - 0.5));
    const DeviceBuf<__nv_fp8_e4m3> x_fp8(x_fp8_h);
    const DeviceBuf<__nv_fp8_e4m3> w_fp8(w_fp8_h);
    for (const GemmShape& s : k_quant_shapes) {
      y_bf16.poison_nan(stream);
      linear::DenseGemm g{};
      g.w = w_fp8.ptr;
      g.x = x_fp8.ptr;
      g.y = y_bf16.ptr;
      g.m = s.m;
      g.n = s.n;
      g.k = s.k;
      g.ab_type = CUDA_R_8F_E4M3;
      g.cd_type = CUDA_R_16BF;
      g.compute = CUBLAS_COMPUTE_32F;
      g.workspace = ws.ptr;
      g.workspace_bytes = ws.bytes();
      require(linear::try_dense_gemm(g, stream), std::string("FP8 try_dense_gemm failed on ") + s.tag);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (const std::pair<int, int> pos : {std::pair{0, 0}, std::pair{s.m - 1, s.n - 1}}) {
        __nv_bfloat16 got_b{};
        CUDA_CHECK(cudaMemcpy(&got_b, y_bf16.ptr + sz(pos.first, s.n) + sz(pos.second), sizeof(__nv_bfloat16),
                              cudaMemcpyDeviceToHost));
        const double got_v = test_gpu::scalar_f64(got_b);
        double ref_v = 0.0;
        const std::size_t x_off = sz(pos.first, s.k);
        const std::size_t w_off = sz(pos.second, s.k);
        for (int ki = 0; ki < s.k; ++ki) {
          ref_v += static_cast<double>(static_cast<float>(x_fp8_h[x_off + sz(ki)])) *
                   static_cast<double>(static_cast<float>(w_fp8_h[w_off + sz(ki)]));
        }
        require(std::isfinite(got_v), std::string("FP8 non-finite on ") + s.tag);
        require(std::fabs(got_v - ref_v) <= 0.04 * std::fabs(ref_v) + 0.25,
                std::string("FP8 corner mismatch on ") + s.tag);
      }
      ++fp8_checked;
    }
  }

  int f32_checked = 0;
  {
    std::vector<float> x_f32_h(max_qx);
    std::vector<float> w_f32_h(max_qw);
    for (float& v : x_f32_h) v = static_cast<float>(rng.uniform() * 1.5 - 0.75);
    for (float& v : w_f32_h) v = static_cast<float>(rng.uniform() - 0.5);
    const DeviceBuf<float> x_f32(x_f32_h);
    const DeviceBuf<float> w_f32(w_f32_h);
    DeviceBuf<float> y_f32(max_qy);
    for (const GemmShape& s : k_quant_shapes) {
      y_f32.poison_nan(stream);
      linear::sgemm_rm(false, true, s.m, s.n, s.k, 1.0f, x_f32.ptr, s.k, w_f32.ptr, s.k, 0.0f, y_f32.ptr, s.n,
                       false, ws.ptr, ws.bytes(), stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (const std::pair<int, int> pos : {std::pair{0, 0}, std::pair{s.m - 1, s.n - 1}}) {
        float got_v = 0.0f;
        CUDA_CHECK(cudaMemcpy(&got_v, y_f32.ptr + sz(pos.first, s.n) + sz(pos.second), sizeof(float),
                              cudaMemcpyDeviceToHost));
        double ref_v = 0.0;
        const std::size_t x_off = sz(pos.first, s.k);
        const std::size_t w_off = sz(pos.second, s.k);
        for (int ki = 0; ki < s.k; ++ki) {
          ref_v += static_cast<double>(x_f32_h[x_off + sz(ki)]) * static_cast<double>(w_f32_h[w_off + sz(ki)]);
        }
        require(std::isfinite(got_v), std::string("FP32 non-finite on ") + s.tag);
        require(std::fabs(static_cast<double>(got_v) - ref_v) <= 1e-4 * std::fabs(ref_v) + 1e-3,
                std::string("FP32 corner mismatch on ") + s.tag);
      }
      ++f32_checked;
    }
  }

  std::printf("PASS kernels_fuzz part B: cuBLASLt sweep (bf16=%zu, fp8=%d, f32=%d, sm_%d)\n", k_bf16_shapes.size(),
              fp8_checked, f32_checked, facts.cc);
}

}

int main() {
  const std::uint64_t seed = resolve_fuzz_seed();
  std::printf("INFO kernels_fuzz: seed=0x%016llx (override with TELA_FUZZ_SEED)\n",
              static_cast<unsigned long long>(seed));
  return test_gpu::run("kernels_fuzz", [seed] {
    const gpu::Facts facts = gpu::read(0);
    const gpu::Stream stream = gpu::Stream::create();
    Rng rng{seed};
    run_quant_fuzz(rng, stream.get());
    run_cublaslt_sweep(facts, rng, stream.get());
  });
}
