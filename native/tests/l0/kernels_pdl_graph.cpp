#include "check.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/perf.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Int4DeviceWeight;
using test_gpu::Rng;
using test_gpu::sz;

constexpr int k_waves = 30;

struct PdlForceOffGuard {
  bool prev = false;
  explicit PdlForceOffGuard(bool force_off) noexcept
      : prev(perf::state().pdl.force_off.exchange(force_off, std::memory_order_acq_rel)) {}
  ~PdlForceOffGuard() noexcept { perf::state().pdl.force_off.store(prev, std::memory_order_release); }
  PdlForceOffGuard(const PdlForceOffGuard&) = delete;
  PdlForceOffGuard& operator=(const PdlForceOffGuard&) = delete;
};

void check_all_finite(const std::vector<__nv_bfloat16>& v, const char* label) {
  for (const __nv_bfloat16& x : v) {
    require(std::isfinite(__bfloat162float(x)), std::string(label) + ": non-finite output");
  }
}

void test_attn_dense_chain(const gpu::Facts& facts, cudaStream_t stream, Rng& rng) {
  constexpr int k_rows = 192;
  constexpr int k_heads = 4;
  constexpr int k_head_dim = 128;
  const int qkv_stride = 3 * k_heads * k_head_dim;

  std::vector<attn::Path> paths = {attn::Path::mma_int8};
  if (facts.has_fp8) paths.push_back(attn::Path::mma_fp8);

  const DeviceBuf<__nv_bfloat16> q_norm(test_gpu::rand_vec<__nv_bfloat16>(rng, sz(k_heads * k_head_dim), 0.1, 1.0));
  const DeviceBuf<__nv_bfloat16> k_norm(test_gpu::rand_vec<__nv_bfloat16>(rng, sz(k_heads * k_head_dim), 0.1, 1.0));
  std::vector<__nv_bfloat16> rope_host(sz(k_rows, k_head_dim));
  for (int r = 0; r < k_rows; ++r) {
    for (int d = 0; d < k_head_dim / 2; ++d) {
      const double ang = double(r) * 0.01 * double(d + 1);
      rope_host[sz(r, k_head_dim) + sz(2 * d)] = __float2bfloat16_rn(static_cast<float>(std::cos(ang)));
      rope_host[sz(r, k_head_dim) + sz(2 * d + 1)] = __float2bfloat16_rn(static_cast<float>(std::sin(ang)));
    }
  }
  const DeviceBuf<__nv_bfloat16> rope(rope_host);

  std::vector<DeviceBuf<__nv_bfloat16>> qkv_waves;
  qkv_waves.reserve(k_waves);
  for (int w = 0; w < k_waves; ++w) {
    qkv_waves.emplace_back(test_gpu::rand_bf16_g4(rng, sz(k_rows, qkv_stride), 0.35));
  }

  for (attn::Path path : paths) {
    const std::size_t ws_bytes = attn::workspace_bytes(path, k_rows, k_heads);
    DeviceBuf<std::uint8_t> ws(std::max<std::size_t>(ws_bytes, 256));
    DeviceBuf<__nv_bfloat16> out(sz(k_rows, k_heads * k_head_dim));

    attn::Args args{};
    args.q_norm = q_norm.ptr;
    args.k_norm = k_norm.ptr;
    args.rope = rope.ptr;
    args.eps = 1e-6f;
    args.rows = k_rows;
    args.heads = k_heads;
    args.device = {facts.sms, facts.smem, facts.l2};
    args.path = path;
    args.workspace = ws.ptr;
    args.workspace_bytes = ws.bytes();
    args.out = out.ptr;
    attn::Plan plan{};
    plan.rows.active_rows = k_rows;

    auto run_waves = [&](bool force_pdl_off) {
      PdlForceOffGuard guard(force_pdl_off);
      std::vector<std::vector<__nv_bfloat16>> outs(k_waves);
      for (int w = 0; w < k_waves; ++w) {
        ws.poison(0xFF, stream);
        out.poison_nan(stream);
        args.qkv = qkv_waves[w].ptr;
        attn::attend(args, plan, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        outs[w] = out.download(stream);
        check_all_finite(outs[w], "attn_dense_chain");
      }
      return outs;
    };

    const auto ref_waves = run_waves(true);
    const auto pdl_waves = run_waves(false);
    for (int w = 0; w < k_waves; ++w) {
      require(std::memcmp(ref_waves[w].data(), pdl_waves[w].data(), ref_waves[w].size() * sizeof(__nv_bfloat16)) == 0,
              "attn_dense_chain: PDL on/off mismatch on wave " + std::to_string(w));
    }

    args.qkv = qkv_waves[0].ptr;
    PdlForceOffGuard guard(false);
    test_gpu::verify_graph_capture_parity(
        stream, [&] { attn::attend(args, plan, stream); }, out, [&] { ws.poison(0xFF, stream); },
        "pdl_graph_attn_dense");
  }
  std::printf("PASS pdl_graph attn_dense (%zu paths x %d waves + CUDA graph)\n", paths.size(), k_waves);
}

void test_norm_int8_chain(cudaStream_t stream, Rng& rng) {
  constexpr int k_rows_out = 512;
  constexpr int k_cols = 512;

  std::vector<std::int8_t> w_codes(sz(k_rows_out, k_cols));
  std::vector<float> w_scale(sz(k_rows_out));
  for (std::int8_t& c : w_codes) {
    c = static_cast<std::int8_t>(std::lround(std::clamp(30.0 * test_gpu::gaussian4(rng), -127.0, 127.0)));
  }
  for (float& s : w_scale) s = static_cast<float>((0.5 + rng.uniform()) * 1e-3);
  const DeviceBuf<std::int8_t> d_codes(w_codes);
  const DeviceBuf<float> d_scale(w_scale);
  const linear::Weight w{.codes = d_codes.ptr, .scale = d_scale.ptr, .rows = k_rows_out, .cols = k_cols};
  const DeviceBuf<__nv_bfloat16> norm_w(test_gpu::rand_vec<__nv_bfloat16>(rng, sz(k_cols), 0.1, 1.0));

  for (int m : {17, 128}) {
    std::vector<DeviceBuf<__nv_bfloat16>> x_waves;
    x_waves.reserve(k_waves);
    for (int w_i = 0; w_i < k_waves; ++w_i) {
      x_waves.emplace_back(test_gpu::rand_bf16_g4(rng, sz(m, k_cols), 0.5));
    }
    DeviceBuf<__nv_bfloat16> norm_out(sz(m, k_cols));
    DeviceBuf<std::uint8_t> coded_mem(linear::coded_bytes(linear::Format::int8, linear::Input::plain, m, k_cols));
    DeviceBuf<__nv_bfloat16> y_out(sz(m, k_rows_out));

    auto launch = [&](int wave_idx) {
      norm::rms_norm(x_waves[wave_idx].ptr, norm_w.ptr, m, k_cols, 1e-6f, norm_out.ptr, stream);
      const linear::Coded c =
          linear::quantize(linear::Format::int8, linear::Path::base, linear::Input::plain, norm_out.ptr, m, k_cols,
                           coded_mem.ptr, stream);
      linear::multiply(linear::Format::int8, linear::Path::base, c, w, y_out.ptr, stream);
    };

    auto run_waves = [&](bool force_pdl_off) {
      PdlForceOffGuard guard(force_pdl_off);
      std::vector<std::vector<__nv_bfloat16>> outs(k_waves);
      for (int w_i = 0; w_i < k_waves; ++w_i) {
        norm_out.poison_nan(stream);
        coded_mem.poison(0xFF, stream);
        y_out.poison_nan(stream);
        launch(w_i);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        outs[w_i] = y_out.download(stream);
        check_all_finite(outs[w_i], "norm_int8_chain");
      }
      return outs;
    };

    const auto ref_waves = run_waves(true);
    const auto pdl_waves = run_waves(false);
    for (int w_i = 0; w_i < k_waves; ++w_i) {
      require(std::memcmp(ref_waves[w_i].data(), pdl_waves[w_i].data(), ref_waves[w_i].size() * sizeof(__nv_bfloat16)) == 0,
              "norm_int8_chain: PDL on/off mismatch");
    }

    PdlForceOffGuard guard(false);
    test_gpu::verify_graph_capture_parity(
        stream, [&] { launch(0); }, y_out,
        [&] {
          norm_out.poison_nan(stream);
          coded_mem.poison(0xFF, stream);
        },
        "pdl_graph_norm_int8");
  }
  std::printf("PASS pdl_graph norm+int8 (30 waves x M=17,128 + CUDA graph)\n");
}

void test_int4_swiglu_chain(cudaStream_t stream, Rng& rng) {
  constexpr int k_m = 65;
  constexpr int k_in = 256;
  constexpr int k_half = 256;
  constexpr int k_out = 256;
  constexpr int k_rank = 64;
  constexpr int k_grp = 128;

  const Int4DeviceWeight fc1(test_gpu::make_int4_weight(rng, 2 * k_half, k_in, k_rank, k_grp));
  const Int4DeviceWeight fc2(test_gpu::make_int4_weight(rng, k_out, k_half, k_rank, k_grp));

  for (linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
    std::vector<DeviceBuf<__nv_bfloat16>> x_waves;
    x_waves.reserve(k_waves);
    for (int w_i = 0; w_i < k_waves; ++w_i) {
      x_waves.emplace_back(test_gpu::rand_bf16_g4(rng, sz(k_m, k_in), 0.4));
    }

    DeviceBuf<std::uint8_t> c1_mem(test_gpu::int4_coded_bytes(path, k_m, k_in, k_rank, k_grp));
    DeviceBuf<__nv_bfloat16> mid(sz(k_m, k_half));
    DeviceBuf<std::uint8_t> c2_mem(test_gpu::int4_coded_bytes(path, k_m, k_half, k_rank, k_grp));
    DeviceBuf<__nv_bfloat16> y_out(sz(k_m, k_out));

    auto launch = [&](int wave_idx) {
      const linear::Coded c1 = linear::quantize(linear::Format::int4, path, linear::Input::plain, x_waves[wave_idx].ptr,
                                                k_m, k_in, c1_mem.ptr, stream, &fc1.view);
      linear::multiply_swiglu(linear::Format::int4, path, c1, fc1.view, mid.ptr, stream);
      const linear::Coded c2 = linear::quantize(linear::Format::int4, path, linear::Input::plain, mid.ptr, k_m, k_half,
                                                c2_mem.ptr, stream, &fc2.view);
      linear::multiply(linear::Format::int4, path, c2, fc2.view, y_out.ptr, stream);
    };

    auto run_waves = [&](bool force_pdl_off) {
      PdlForceOffGuard guard(force_pdl_off);
      std::vector<std::vector<__nv_bfloat16>> outs(k_waves);
      for (int w_i = 0; w_i < k_waves; ++w_i) {
        c1_mem.poison(0xFF, stream);
        mid.poison_nan(stream);
        c2_mem.poison(0xFF, stream);
        y_out.poison_nan(stream);
        launch(w_i);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        outs[w_i] = y_out.download(stream);
        check_all_finite(outs[w_i], "int4_swiglu_chain");
      }
      return outs;
    };

    const auto ref_waves = run_waves(true);
    const auto pdl_waves = run_waves(false);
    for (int w_i = 0; w_i < k_waves; ++w_i) {
      require(std::memcmp(ref_waves[w_i].data(), pdl_waves[w_i].data(), ref_waves[w_i].size() * sizeof(__nv_bfloat16)) == 0,
              "int4_swiglu_chain: PDL on/off mismatch");
    }

    PdlForceOffGuard guard(false);
    test_gpu::verify_graph_capture_parity(
        stream, [&] { launch(0); }, y_out,
        [&] {
          c1_mem.poison(0xFF, stream);
          mid.poison_nan(stream);
          c2_mem.poison(0xFF, stream);
        },
        "pdl_graph_int4_swiglu");
  }
  std::printf("PASS pdl_graph int4+w4a8 swiglu chain (30 waves x M=%d + CUDA graph)\n", k_m);
}

}

int main() {
  return test_gpu::run("kernels_pdl_graph", [] {
    const gpu::Facts facts = gpu::read(0);
    const gpu::Stream stream = gpu::Stream::create();
    Rng rng{0x9D16AA9Full};
    test_attn_dense_chain(facts, stream.get(), rng);
    test_norm_int8_chain(stream.get(), rng);
    test_int4_swiglu_chain(stream.get(), rng);
  });
}
