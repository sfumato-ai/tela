#include "common/l0_harness.h"
#include "common/magi2_oracle.h"
#include "core/bf16.h"
#include "core/capacity_host.h"
#include "core/cuda_raii.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/linear/asym_w4a8.h"
#include "kernels/linear/ext.h"
#include "kernels/moe/moe.h"
#include "models/magi2/config.h"
#include "models/magi2/dit.h"
#include "models/magi2/schedule.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
using namespace tela::test::l0;
using namespace tela::test::magi2;
namespace fs = std::filesystem;
namespace m2 = tela::models::magi2;
using check::error_of;
using check::require;

constexpr std::array<float, 8> k_atomic_lut8 = {
    -0.923975f, -0.594572f, -0.336347f, -0.109145f, 0.109145f, 0.336347f, 0.594572f, 0.923975f,
};

constexpr std::array<std::uint8_t, 12> k_e4m3_srel_vals = {
    0x48u, 0x4Cu, 0x50u, 0x54u, 0x58u, 0x5Cu, 0x60u, 0x64u, 0x68u, 0x6Cu, 0x70u, 0x74u,
};

struct W3A8Host {
  std::vector<std::uint8_t> codes;
  std::vector<float> codebook;
  std::vector<float> s_channel;
  std::vector<std::uint8_t> s_rel;
  int rows = 0;
  int cols = 0;
  int group_size = 16;
  int convrot_groupsize = 256;
};

// Reference split 2+1 plane packer matching comfy_kitchen.tensor.w4a8_packed._pack_codes(..., bits=3).
std::vector<std::uint8_t> pack_w3_split_planes(const std::vector<std::uint8_t>& u3_codes, int rows, int cols) {
  require(cols > 0 && (cols % 64) == 0, "pack_w3_split_planes requires cols % 64 == 0");
  const std::size_t row_bytes = linear::asym_w4a8::packed_row_bytes(cols, 3);
  const std::size_t lo_bytes = static_cast<std::size_t>(cols / 4);
  std::vector<std::uint8_t> packed(static_cast<std::size_t>(rows) * row_bytes, 0u);
  for (int r = 0; r < rows; ++r) {
    const std::uint8_t* src = u3_codes.data() + sz(r, cols);
    std::uint8_t* dst = packed.data() + static_cast<std::size_t>(r) * row_bytes;
    for (int j = 0; j < cols; ++j) {
      const std::uint8_t c = src[j] & 7u;
      dst[j / 4] = static_cast<std::uint8_t>(dst[j / 4] | ((c & 3u) << (2 * (j % 4))));
      dst[lo_bytes + static_cast<std::size_t>(j / 8)] =
          static_cast<std::uint8_t>(dst[lo_bytes + static_cast<std::size_t>(j / 8)] | (((c >> 2) & 1u) << (j % 8)));
    }
  }
  return packed;
}

// Reference split 2+1 plane unpacker matching comfy_kitchen._unpack_codes + _grid_levels bit-for-bit.
std::vector<std::int8_t> ref_unpack_w3_to_i8(const std::uint8_t* packed, const float* codebook,
                                             const std::uint8_t* s_rel, int rows, int cols, int group_size,
                                             int rows_per_expert = 0) {
  const std::size_t row_bytes = linear::asym_w4a8::packed_row_bytes(cols, 3);
  const std::size_t lo_bytes = static_cast<std::size_t>(cols / 4);
  const int s_rel_cols = cols / group_size;
  std::vector<std::int8_t> out(sz(rows, cols));
  for (int r = 0; r < rows; ++r) {
    const std::uint8_t* p = packed + static_cast<std::size_t>(r) * row_bytes;
    const float* cb = (rows_per_expert > 0) ? (codebook + static_cast<std::size_t>(r / rows_per_expert) * 8u) : codebook;
    std::int8_t* dst = out.data() + sz(r, cols);
    for (int j = 0; j < cols; ++j) {
      const unsigned lo2 = (static_cast<unsigned>(p[j / 4]) >> (2 * (j % 4))) & 3u;
      const unsigned hi1 = (static_cast<unsigned>(p[lo_bytes + static_cast<std::size_t>(j / 8)]) >> (j % 8)) & 1u;
      const unsigned code = lo2 | (hi1 << 2);
      const float sr = linear::asym_w4a8::decode_e4m3fn_f32(s_rel[sz(r, s_rel_cols) + static_cast<std::size_t>(j / group_size)]);
      const int q = std::clamp(static_cast<int>(std::nearbyintf(cb[code] * sr)), -127, 127);
      dst[j] = static_cast<std::int8_t>(q);
    }
  }
  return out;
}

W3A8Host make_w3a8_host(Rng& rng, int rows, int cols, int convrot_groupsize, double scale_mult = 1.0,
                        int group_size = 16, int experts_cb = 1) {
  W3A8Host h{};
  h.rows = rows;
  h.cols = cols;
  h.group_size = group_size;
  h.convrot_groupsize = convrot_groupsize;
  h.codebook.resize(static_cast<std::size_t>(experts_cb) * 8u);
  for (int e = 0; e < experts_cb; ++e) {
    const float mult = 1.0f + 0.07f * static_cast<float>(e);
    for (int i = 0; i < 8; ++i) h.codebook[static_cast<std::size_t>(e) * 8u + i] = k_atomic_lut8[i] * mult;
  }

  std::vector<std::uint8_t> u3(sz(rows, cols));
  for (std::size_t i = 0; i < u3.size(); ++i) {
    u3[i] = static_cast<std::uint8_t>(rng.next() & 7u);
  }
  for (int j = 0; j < std::min(cols, 64); ++j) u3[static_cast<std::size_t>(j)] = static_cast<std::uint8_t>((j % 2) ? 7u : 6u);
  h.codes = pack_w3_split_planes(u3, rows, cols);

  const int s_rel_cols = cols / group_size;
  h.s_rel.resize(sz(rows, s_rel_cols));
  for (std::size_t i = 0; i < h.s_rel.size(); ++i) {
    h.s_rel[i] = k_e4m3_srel_vals[rng.next() % k_e4m3_srel_vals.size()];
  }
  h.s_channel.resize(static_cast<std::size_t>(rows));
  for (int r = 0; r < rows; ++r) {
    h.s_channel[static_cast<std::size_t>(r)] =
        static_cast<float>((0.002 + 0.006 * rng.uniform()) * scale_mult);
  }
  return h;
}

std::vector<double> dequant_w3a8_f64(const W3A8Host& h, int rows_per_expert = 0) {
  const std::vector<std::int8_t> w_i8 =
      ref_unpack_w3_to_i8(h.codes.data(), h.codebook.data(), h.s_rel.data(), h.rows, h.cols, h.group_size, rows_per_expert);
  std::vector<double> out(sz(h.rows, h.cols));
  for (int r = 0; r < h.rows; ++r) {
    const double sc = static_cast<double>(h.s_channel[static_cast<std::size_t>(r)]);
    for (int c = 0; c < h.cols; ++c) {
      out[sz(r, h.cols) + static_cast<std::size_t>(c)] =
          static_cast<double>(w_i8[sz(r, h.cols) + static_cast<std::size_t>(c)]) * sc;
    }
  }
  return out;
}

double cosine_f64(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref) {
  require(got.size() == ref.size(), "cosine_f64 size mismatch");
  double dot = 0.0, ng = 0.0, nr = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double g = to_f64(got[i]);
    const double r = ref[i];
    require(std::isfinite(g), "output must be finite");
    dot += g * r;
    ng += g * g;
    nr += r * r;
  }
  return dot / std::sqrt(std::max(ng * nr, 1e-30));
}

double rel_l2_bf16(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref) {
  require(got.size() == ref.size(), "rel_l2_bf16 size mismatch");
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = to_f64(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

void test_bit_exact_unpack(cudaStream_t stream) {
  Rng rng(0x3A8101ULL);
  struct Shape {
    int rows;
    int cols;
    int rows_per_expert;
  };
  const Shape cases[] = {
      {1, 64, 0},
      {7, 64, 0},
      {33, 512, 0},
      {129, 2048, 0},
      {17, 6144, 0},
      {68, 512, 17},
  };

  for (const Shape& tc : cases) {
    const int n_cb = (tc.rows_per_expert > 0) ? (tc.rows / tc.rows_per_expert) : 1;
    const W3A8Host h = make_w3a8_host(rng, tc.rows, tc.cols, 0, 1.0, 16, n_cb);
    bool has_high_byte = false;
    for (std::uint8_t b : h.codes) {
      if (b >= 0x80u) {
        has_high_byte = true;
        break;
      }
    }
    require(has_high_byte, "test must exercise packed bytes >= 0x80");

    const std::vector<std::int8_t> ref =
        ref_unpack_w3_to_i8(h.codes.data(), h.codebook.data(), h.s_rel.data(), tc.rows, tc.cols, 16, tc.rows_per_expert);

    auto d_codes = DeviceArray<std::uint8_t>::guarded(h.codes.size());
    auto d_cb = DeviceArray<float>::guarded(h.codebook.size());
    auto d_srel = DeviceArray<std::uint8_t>::guarded(h.s_rel.size());
    auto d_out = DeviceArray<std::int8_t>::guarded(ref.size());
    d_codes.upload(h.codes);
    d_cb.upload(h.codebook);
    d_srel.upload(h.s_rel);
    d_out.poison(0x5A, stream);

    linear::asym_w4a8::unpack_to_i8(d_codes.get(), d_cb.get(), d_srel.get(), d_out.get(), tc.rows, tc.cols, 16,
                                    tc.rows_per_expert, stream, 3);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<std::int8_t> got = d_out.download();
    d_codes.check_guards("w3_codes");
    d_cb.check_guards("w3_cb");
    d_srel.check_guards("w3_srel");
    d_out.check_guards("w3_out");

    std::size_t mismatches = 0;
    int max_abs = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const int diff = std::abs(static_cast<int>(got[i]) - static_cast<int>(ref[i]));
      if (diff != 0) ++mismatches;
      max_abs = std::max(max_abs, diff);
    }
    require(mismatches == 0u && max_abs == 0,
            "w3a8 bit-exact unpack mismatch for " + std::to_string(tc.rows) + "x" + std::to_string(tc.cols) +
                ": mismatches=" + std::to_string(mismatches) + " max_abs=" + std::to_string(max_abs));
  }

  auto d_dummy = DeviceArray<std::uint8_t>::zeroed(256);
  auto d_cb = DeviceArray<float>::zeroed(16);
  auto d_out = DeviceArray<std::int8_t>::zeroed(256);
  require(!error_of([&] {
             linear::asym_w4a8::unpack_to_i8(d_dummy.get(), d_cb.get(), d_dummy.get(), d_out.get(), 4, 32, 16, 0,
                                             stream, 3);
           }).empty(),
          "bits=3 with cols=32 must fail fast");
  require(!error_of([&] {
             linear::asym_w4a8::unpack_to_i8(d_dummy.get(), d_cb.get(), d_dummy.get(), d_out.get(), 4, 64, 16, 0,
                                             stream, 2);
           }).empty(),
          "bits=2 must fail fast");
  require(!error_of([&] {
             linear::asym_w4a8::unpack_to_i8(d_dummy.get(), d_cb.get(), d_dummy.get(), d_out.get(), 4, 64, 16, 0,
                                             stream, 5);
           }).empty(),
          "bits=5 must fail fast");
  std::printf("PASS magi2_asym_w3a8_oracle: bit-exact unpack (6 shapes + per-expert + guards, 0 mismatches)\n");
}

void test_dense_and_slice_oracle(const seppia::gpu::Facts& sf, cudaStream_t stream) {
  Rng rng(0x3A8202ULL);

  {
    linear::ext::Weight w{};
    w.is_asym_w4a8 = true;
    w.asym.rows = 64;
    w.asym.cols = 32;
    w.asym.group_size = 16;
    w.asym.convrot_groupsize = 0;
    w.asym.bits = 3;
    require(linear::ext::pick_dense_path(sf, w, 16) == linear::ext::DensePath::none,
            "bits=3 cols=32 must route to none");
    w.asym.cols = 64;
    require(linear::ext::pick_dense_path(sf, w, 16) == linear::ext::DensePath::asym_w4a8,
            "bits=3 cols=64 must route to asym_w4a8");
    w.asym.bits = 5;
    require(linear::ext::pick_dense_path(sf, w, 16) == linear::ext::DensePath::none, "bits=5 must route to none");
  }

  struct Case {
    int m;
    int n;
    int k;
    int convrot_gs;
  };
  const Case cases[] = {
      {1, 64, 512, 256},
      {17, 256, 2048, 256},
      {129, 128, 6144, 256},
      {17, 96, 512, 0},
  };

  for (const Case& tc : cases) {
    std::vector<__nv_bfloat16> x_h(sz(tc.m, tc.k));
    for (auto& v : x_h) v = __float2bfloat16_rn(static_cast<float>(rng.normal() * 0.5));
    const W3A8Host wh = make_w3a8_host(rng, tc.n, tc.k, tc.convrot_gs);
    const std::vector<double> w_f64 = dequant_w3a8_f64(wh);

    std::vector<double> x_f64(x_h.size());
    for (std::size_t i = 0; i < x_h.size(); ++i) x_f64[i] = to_f64(x_h[i]);
    std::vector<double> x_rot = x_f64;
    if (tc.convrot_gs == 256) convrot256_f64(x_f64.data(), x_rot.data(), tc.m, tc.k);
    const std::vector<double> y_fp64 = fp64_gemm_f64(x_rot, w_f64, tc.m, tc.n, tc.k);
    std::vector<double> x_q8 = x_rot;
    for (int r = 0; r < tc.m; ++r) quantize_row_i8_f64(x_q8.data() + sz(r, tc.k), tc.k);
    const std::vector<double> y_ref = fp64_gemm_f64(x_q8, w_f64, tc.m, tc.n, tc.k);

    auto d_x = DeviceArray<__nv_bfloat16>::guarded(x_h.size());
    auto d_y = DeviceArray<__nv_bfloat16>::guarded(sz(tc.m, tc.n));
    auto d_codes = DeviceArray<std::uint8_t>::guarded(wh.codes.size());
    auto d_cb = DeviceArray<float>::guarded(wh.codebook.size());
    auto d_sch = DeviceArray<float>::guarded(wh.s_channel.size());
    auto d_srel = DeviceArray<std::uint8_t>::guarded(wh.s_rel.size());
    d_x.upload(x_h);
    d_codes.upload(wh.codes);
    d_cb.upload(wh.codebook);
    d_sch.upload(wh.s_channel);
    d_srel.upload(wh.s_rel);
    d_y.poison_nan(stream);

    linear::ext::Weight ew{};
    ew.is_asym_w4a8 = true;
    ew.convrot_groupsize = tc.convrot_gs;
    ew.asym.codes = d_codes.get();
    ew.asym.codebook = d_cb.get();
    ew.asym.s_channel = d_sch.get();
    ew.asym.s_rel = d_srel.get();
    ew.asym.rows = tc.n;
    ew.asym.cols = tc.k;
    ew.asym.group_size = 16;
    ew.asym.convrot_groupsize = tc.convrot_gs;
    ew.asym.bits = 3;

    const std::size_t ws_b = linear::ext::workspace_bytes(sf, ew, tc.m);
    auto d_ws = DeviceArray<std::uint8_t>::guarded(std::max<std::size_t>(ws_b, 256u));
    linear::ext::multiply(sf, d_x.get(), tc.m, ew, d_y.get(), d_ws.get(), ws_b, stream);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<__nv_bfloat16> y_got = d_y.download();
    d_x.check_guards("dense_x");
    d_y.check_guards("dense_y");
    d_ws.check_guards("dense_ws");

    const double err = rel_l2_bf16(y_got, y_ref);
    const double cos = cosine_f64(y_got, y_ref);
    const double cos_fp64 = cosine_f64(y_got, y_fp64);
    require(err <= 3e-3 && cos >= 0.99999 && cos_fp64 >= 0.9999,
            "w3a8 dense parity mismatch (" + std::to_string(tc.m) + "x" + std::to_string(tc.n) + "x" +
                std::to_string(tc.k) + "): rel_l2=" + std::to_string(err) + " cos_q8=" + std::to_string(cos) +
                " cos_fp64=" + std::to_string(cos_fp64));
  }

  {
    const int m = 13, n_slice = 64, k = 512;
    const W3A8Host wh = make_w3a8_host(rng, 3 * n_slice, k, 256);
    const std::vector<double> w_all = dequant_w3a8_f64(wh);
    std::vector<__nv_bfloat16> x_h(sz(m, k));
    for (auto& v : x_h) v = __float2bfloat16_rn(static_cast<float>(rng.normal() * 0.5));
    std::vector<double> x_f64(x_h.size()), x_rot(x_h.size());
    for (std::size_t i = 0; i < x_h.size(); ++i) x_f64[i] = to_f64(x_h[i]);
    convrot256_f64(x_f64.data(), x_rot.data(), m, k);
    std::vector<double> x_q8 = x_rot;
    for (int r = 0; r < m; ++r) quantize_row_i8_f64(x_q8.data() + sz(r, k), k);

    auto d_x = DeviceArray<__nv_bfloat16>::guarded(x_h.size());
    auto d_y = DeviceArray<__nv_bfloat16>::guarded(sz(m, n_slice));
    auto d_codes = DeviceArray<std::uint8_t>::guarded(wh.codes.size());
    auto d_cb = DeviceArray<float>::guarded(wh.codebook.size());
    auto d_sch = DeviceArray<float>::guarded(wh.s_channel.size());
    auto d_srel = DeviceArray<std::uint8_t>::guarded(wh.s_rel.size());
    d_x.upload(x_h);
    d_codes.upload(wh.codes);
    d_cb.upload(wh.codebook);
    d_sch.upload(wh.s_channel);
    d_srel.upload(wh.s_rel);

    const std::size_t row_b = linear::asym_w4a8::packed_row_bytes(k, 3);
    for (int mod = 0; mod < 3; ++mod) {
      const int ro = mod * n_slice;
      linear::ext::Weight sl{};
      sl.is_asym_w4a8 = true;
      sl.convrot_groupsize = 256;
      sl.asym.codes = d_codes.get() + static_cast<std::size_t>(ro) * row_b;
      sl.asym.codebook = d_cb.get();
      sl.asym.s_channel = d_sch.get() + ro;
      sl.asym.s_rel = d_srel.get() + static_cast<std::size_t>(ro) * static_cast<std::size_t>(k / 16);
      sl.asym.rows = n_slice;
      sl.asym.cols = k;
      sl.asym.group_size = 16;
      sl.asym.convrot_groupsize = 256;
      sl.asym.bits = 3;

      const std::size_t ws_b = linear::ext::workspace_bytes(sf, sl, m);
      auto d_ws = DeviceArray<std::uint8_t>::guarded(std::max<std::size_t>(ws_b, 256u));
      d_y.poison_nan(stream);
      linear::ext::multiply(sf, d_x.get(), m, sl, d_y.get(), d_ws.get(), ws_b, stream);

      CUDA_CHECK(cudaStreamSynchronize(stream));
      const std::vector<__nv_bfloat16> y_got = d_y.download();

      std::vector<double> w_slice(w_all.begin() + static_cast<std::ptrdiff_t>(sz(ro, k)),
                                  w_all.begin() + static_cast<std::ptrdiff_t>(sz(ro + n_slice, k)));
      const std::vector<double> y_ref = fp64_gemm_f64(x_q8, w_slice, m, n_slice, k);
      const double cos = cosine_f64(y_got, y_ref);
      const double err = rel_l2_bf16(y_got, y_ref);
      require(err <= 3e-3 && cos >= 0.99999,
              "w3a8 modality slice " + std::to_string(mod) + " mismatch: rel_l2=" + std::to_string(err));
    }
  }
  std::printf("PASS magi2_asym_w3a8_oracle: dense + 3-modality slice parity ok (cos >= 0.99995)\n");
}

void test_moe_w3a8_oracle(const seppia::kernels::moe::LaunchConfig& moe_cfg, cudaStream_t stream) {
  Rng rng(0x3A8303ULL);
  const int tokens = 19, hidden = 512, inter = 512, experts = 8, top_k = 2;

  seppia::weights::MoeShape shape{};
  shape.hidden = hidden;
  shape.inter = inter;
  shape.experts = experts;
  shape.top_k = top_k;
  shape.act = seppia::Activation::swiglu7;

  {
    kernels::moe::AllQuantExpert bad{};
    bad.w13_is_asym_w4a8 = true;
    bad.w2_is_asym_w4a8 = true;
    bad.asym.w13_bits = 3;
    bad.asym.w2_bits = 3;
    bad.asym.convrot_groupsize = 0;
    seppia::weights::MoeShape bad_s = shape;
    bad_s.hidden = 32;
    require(kernels::moe::pick_up_path(moe_cfg, bad, bad_s) == kernels::moe::MoePath::none,
            "MoE w13_bits=3 hidden=32 must route to none");
  }

  std::vector<__nv_bfloat16> x_h(sz(tokens, hidden));
  for (auto& v : x_h) v = __float2bfloat16_rn(static_cast<float>(rng.normal() * 0.4));
  std::vector<float> logits(sz(tokens, experts));
  for (float& l : logits) l = static_cast<float>(rng.normal());
  const TopkOracle topk = fp64_moe_topk(logits, nullptr, tokens, experts, top_k, 5.16);
  std::vector<float> wts_f32(topk.probs.size());
  for (std::size_t i = 0; i < topk.probs.size(); ++i) wts_f32[i] = static_cast<float>(topk.probs[i]);

  auto d_x = DeviceArray<__nv_bfloat16>::guarded(x_h.size());
  auto d_idx = DeviceArray<std::int32_t>::guarded(topk.idx.size());
  auto d_wts = DeviceArray<float>::guarded(wts_f32.size());
  auto d_act = DeviceArray<__nv_bfloat16>::guarded(sz(tokens * top_k, inter));
  auto d_down = DeviceArray<__nv_bfloat16>::guarded(sz(tokens * top_k, hidden));
  auto d_out = DeviceArray<__nv_bfloat16>::guarded(sz(tokens, hidden));
  d_x.upload(x_h);
  d_idx.upload(topk.idx);
  d_wts.upload(wts_f32);

  const int tr = seppia::kernels::moe::tile_rows(tokens);
  const int max_t = (tokens * top_k + tr - 1) / tr + experts;
  auto counts_d = DeviceArray<std::int32_t>::zeroed(experts);
  auto tiles_n_d = DeviceArray<std::int32_t>::zeroed(1);
  auto tiles_d = DeviceArray<seppia::kernels::moe::TileArgs>::uninit(static_cast<std::size_t>(max_t));
  auto pair_tok_d = DeviceArray<std::int32_t>::uninit(sz(tokens, top_k));
  auto pair_dst_d = DeviceArray<std::int32_t>::uninit(sz(tokens, top_k));
  seppia::kernels::moe::RouteWork rw{counts_d.get(), tiles_n_d.get(), tiles_d.get(), pair_tok_d.get(),
                                     pair_dst_d.get(), max_t, tr, shape};
  seppia::kernels::moe::route(d_idx.get(), tokens, rw, stream);

  struct Combo {
    std::uint8_t w13_bits;
    std::uint8_t w2_bits;
  };
  for (const Combo& cb : {Combo{3, 3}, Combo{4, 3}, Combo{3, 4}}) {
    std::vector<std::uint8_t> w13_codes, w13_srel, w2_codes, w2_srel;
    std::vector<float> w13_cb, w13_sch, w2_cb, w2_sch;
    std::vector<std::vector<double>> w13_f64(static_cast<std::size_t>(experts));
    std::vector<std::vector<double>> w2_f64(static_cast<std::size_t>(experts));

    if (cb.w13_bits == 3) {
      const W3A8Host w13 = make_w3a8_host(rng, experts * 2 * inter, hidden, 256, 0.5);
      w13_codes = w13.codes;
      w13_cb = w13.codebook;
      w13_sch = w13.s_channel;
      w13_srel = w13.s_rel;
      const std::vector<double> flat = dequant_w3a8_f64(w13);
      for (int e = 0; e < experts; ++e) {
        w13_f64[static_cast<std::size_t>(e)].assign(
            flat.begin() + static_cast<std::ptrdiff_t>(sz(e * 2 * inter, hidden)),
            flat.begin() + static_cast<std::ptrdiff_t>(sz((e + 1) * 2 * inter, hidden)));
      }
    } else {
      const AsymW4A8Host w13 = make_asym_w4a8_host(rng, experts * 2 * inter, hidden, 256, 0.5);
      w13_codes = w13.codes;
      w13_cb = w13.codebook;
      w13_sch = w13.s_channel;
      w13_srel = w13.s_rel;
      const std::vector<double> flat = dequant_asym_w4a8_f64(w13);
      for (int e = 0; e < experts; ++e) {
        w13_f64[static_cast<std::size_t>(e)].assign(
            flat.begin() + static_cast<std::ptrdiff_t>(sz(e * 2 * inter, hidden)),
            flat.begin() + static_cast<std::ptrdiff_t>(sz((e + 1) * 2 * inter, hidden)));
      }
    }

    if (cb.w2_bits == 3) {
      const W3A8Host w2 = make_w3a8_host(rng, experts * hidden, inter, 256, 0.5);
      w2_codes = w2.codes;
      w2_cb = w2.codebook;
      w2_sch = w2.s_channel;
      w2_srel = w2.s_rel;
      const std::vector<double> flat = dequant_w3a8_f64(w2);
      for (int e = 0; e < experts; ++e) {
        w2_f64[static_cast<std::size_t>(e)].assign(
            flat.begin() + static_cast<std::ptrdiff_t>(sz(e * hidden, inter)),
            flat.begin() + static_cast<std::ptrdiff_t>(sz((e + 1) * hidden, inter)));
      }
    } else {
      const AsymW4A8Host w2 = make_asym_w4a8_host(rng, experts * hidden, inter, 256, 0.5);
      w2_codes = w2.codes;
      w2_cb = w2.codebook;
      w2_sch = w2.s_channel;
      w2_srel = w2.s_rel;
      const std::vector<double> flat = dequant_asym_w4a8_f64(w2);
      for (int e = 0; e < experts; ++e) {
        w2_f64[static_cast<std::size_t>(e)].assign(
            flat.begin() + static_cast<std::ptrdiff_t>(sz(e * hidden, inter)),
            flat.begin() + static_cast<std::ptrdiff_t>(sz((e + 1) * hidden, inter)));
      }
    }

    auto d_w13_c = DeviceArray<std::uint8_t>::guarded(w13_codes.size());
    auto d_w13_cb = DeviceArray<float>::guarded(w13_cb.size());
    auto d_w13_sch = DeviceArray<float>::guarded(w13_sch.size());
    auto d_w13_sr = DeviceArray<std::uint8_t>::guarded(w13_srel.size());
    auto d_w2_c = DeviceArray<std::uint8_t>::guarded(w2_codes.size());
    auto d_w2_cb = DeviceArray<float>::guarded(w2_cb.size());
    auto d_w2_sch = DeviceArray<float>::guarded(w2_sch.size());
    auto d_w2_sr = DeviceArray<std::uint8_t>::guarded(w2_srel.size());
    d_w13_c.upload(w13_codes);
    d_w13_cb.upload(w13_cb);
    d_w13_sch.upload(w13_sch);
    d_w13_sr.upload(w13_srel);
    d_w2_c.upload(w2_codes);
    d_w2_cb.upload(w2_cb);
    d_w2_sch.upload(w2_sch);
    d_w2_sr.upload(w2_srel);

    kernels::moe::AllQuantExpert aq{};
    aq.w13_is_asym_w4a8 = true;
    aq.w2_is_asym_w4a8 = true;
    aq.asym.w13_codes = d_w13_c.get();
    aq.asym.w13_codebook = d_w13_cb.get();
    aq.asym.w13_s_channel = d_w13_sch.get();
    aq.asym.w13_s_rel = d_w13_sr.get();
    aq.asym.w2_codes = d_w2_c.get();
    aq.asym.w2_codebook = d_w2_cb.get();
    aq.asym.w2_s_channel = d_w2_sch.get();
    aq.asym.w2_s_rel = d_w2_sr.get();
    aq.asym.group_size = 16;
    aq.asym.convrot_groupsize = 256;
    aq.asym.w13_bits = cb.w13_bits;
    aq.asym.w2_bits = cb.w2_bits;
    aq.asym.gate_up = seppia::weights::GateUpLayout::split;

    require(kernels::moe::pick_up_path(moe_cfg, aq, shape) == kernels::moe::MoePath::asym_w4a8,
            "MoE up path must pick asym_w4a8");
    require(kernels::moe::pick_down_path(moe_cfg, aq, shape) == kernels::moe::MoePath::asym_w4a8,
            "MoE down path must pick asym_w4a8");

    const std::size_t w13_i8_b = kernels::moe::asym_w4a8_up_unpacked_bytes(shape);
    const std::size_t w2_i8_b = kernels::moe::asym_w4a8_down_unpacked_bytes(shape);
    const std::size_t up_act_b = kernels::moe::asym_w4a8_up_act_workspace_bytes(shape, tokens);
    const std::size_t dn_act_b = kernels::moe::asym_w4a8_down_act_workspace_bytes(shape, tokens);
    auto d_w13_i8 = DeviceArray<std::int8_t>::guarded(w13_i8_b);
    auto d_w2_i8 = DeviceArray<std::int8_t>::guarded(w2_i8_b);
    auto d_up_ws = DeviceArray<std::uint8_t>::guarded(up_act_b);
    auto d_dn_ws = DeviceArray<std::uint8_t>::guarded(dn_act_b);

    d_act.poison_nan(stream);
    d_down.poison_nan(stream);
    d_out.poison_nan(stream);

    kernels::moe::unpack_up_asym_w4a8(aq.asym, shape, d_w13_i8.get(), stream);
    kernels::moe::wgemm_up_asym_w4a8_preunpacked(aq.asym, d_w13_i8.get(), d_x.get(), tokens, rw, d_act.get(),
                                                 d_up_ws.get(), up_act_b, stream);
    kernels::moe::unpack_down_asym_w4a8(aq.asym, shape, d_w2_i8.get(), stream);
    kernels::moe::wgemm_down_asym_w4a8_preunpacked(aq.asym, d_w2_i8.get(), d_act.get(), tokens, rw, d_down.get(),
                                                   d_dn_ws.get(), dn_act_b, stream);
    kernels::moe::Shape cs{};
    cs.hidden = hidden;
    cs.inter = inter;
    cs.experts = experts;
    cs.top_k = top_k;
    kernels::moe::combine(d_down.get(), d_wts.get(), tokens, d_out.get(), stream, cs);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    const std::vector<__nv_bfloat16> got = d_out.download();
    d_w13_i8.check_guards("moe_w13_i8");
    d_w2_i8.check_guards("moe_w2_i8");
    d_out.check_guards("moe_out");

    const std::vector<double> ref =
        fp64_moe_oracle(x_h, topk.idx, wts_f32, tokens, hidden, inter, top_k, w13_f64, w2_f64,
                        seppia::weights::GateUpLayout::split, 256, false, false, false, ActQuantMode::int8,
                        ActQuantMode::int8);
    const double cos = cosine_f64(got, ref);
    const double err = rel_l2_bf16(got, ref);
    require(err <= 6e-3 && cos >= 0.9999,
            "MoE (" + std::to_string(cb.w13_bits) + "b/" + std::to_string(cb.w2_bits) +
                "b) parity mismatch: rel_l2=" + std::to_string(err) + " cos=" + std::to_string(cos));
  }
  std::printf("PASS magi2_asym_w3a8_oracle: MoE preunpacked SwiGLU7 (3/3, 4/3, 3/4) parity ok (cos >= 0.9999)\n");
}

void test_mini_dit_w3a8_end_to_end(const gpu::Profile& prof, cudaStream_t stream) {
  const check::ScratchDir tmp("magi2_w3a8_dit");
  Rng rng(0x3A8404ULL);

  m2::Config c{};
  c.num_layers = 2;
  c.hidden = 768;
  c.head_dim = 128;
  c.q_heads = 8;
  c.kv_heads = 2;
  c.video_in_channels = 48;
  c.audio_in_channels = 64;
  c.text_in_channels = 5120;
  c.intermediate_size = 256;
  c.mm_layers = {0, 0, 0, 0};
  c.mm_layer_count = 1;
  c.mhc_streams = 4;
  c.moe_experts = 4;
  c.moe_top_k = 2;
  c.moe_route_scale = 5.16f;
  c.moe_heads = 2;
  c.moe_first_layer = 1;
  c.moe_last_layer = 1;
  c.expert_intermediate = 256;
  c.shared_intermediate = 256;
  c.modality_intermediate = 256;
  c.split_merge_intermediate = 512;
  m2::validate(c);

  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> views;
  auto push_bytes = [&](std::string name, Dtype dt, std::vector<std::int64_t> shape, std::vector<std::byte> buf) {
    const std::byte* p = buf.data();
    const std::size_t b = buf.size();
    store.push_back(std::move(buf));
    views.emplace_back(std::move(name), TensorView{dt, std::move(shape), p, b});
  };
  auto add_f32 = [&](std::string name, std::vector<std::int64_t> shape, float scale, float offset = 0.0f) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> buf(n * sizeof(float));
    auto* f = reinterpret_cast<float*>(buf.data());
    for (std::size_t i = 0; i < n; ++i) f[i] = offset + static_cast<float>(rng.normal() * scale);
    push_bytes(std::move(name), Dtype::f32, std::move(shape), std::move(buf));
  };
  auto add_cq = [&](const std::string& stem, const std::string& js) {
    const std::int64_t n = static_cast<std::int64_t>(js.size());
    std::vector<std::byte> buf(js.size());
    std::memcpy(buf.data(), js.data(), js.size());
    push_bytes(stem + ".comfy_quant", Dtype::u8, {n}, std::move(buf));
  };
  auto add_w3_2d = [&](const std::string& stem, int rows, int cols) {
    const W3A8Host h = make_w3a8_host(rng, rows, cols, 256, 0.25);
    const std::int64_t pc = static_cast<std::int64_t>(linear::asym_w4a8::packed_row_bytes(cols, 3));
    std::vector<std::byte> b_c(h.codes.size());
    std::memcpy(b_c.data(), h.codes.data(), h.codes.size());
    push_bytes(stem + ".weight", Dtype::i8, {rows, pc}, std::move(b_c));
    std::vector<std::byte> b_sr(h.s_rel.size());
    std::memcpy(b_sr.data(), h.s_rel.data(), h.s_rel.size());
    push_bytes(stem + ".weight_s_rel", Dtype::f8_e4m3, {rows, cols / 16}, std::move(b_sr));
    std::vector<std::byte> b_sc(h.s_channel.size() * sizeof(float));
    std::memcpy(b_sc.data(), h.s_channel.data(), b_sc.size());
    push_bytes(stem + ".weight_s_channel", Dtype::f32, {rows}, std::move(b_sc));
    std::vector<std::byte> b_cb(h.codebook.size() * sizeof(float));
    std::memcpy(b_cb.data(), h.codebook.data(), b_cb.size());
    push_bytes(stem + ".weight_codebook", Dtype::f32, {8}, std::move(b_cb));
    add_cq(stem, R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256})");
  };
  auto add_w3_3d = [&](const std::string& stem, int experts, int rows, int cols) {
    const W3A8Host h = make_w3a8_host(rng, experts * rows, cols, 256, 0.25);
    const std::int64_t pc = static_cast<std::int64_t>(linear::asym_w4a8::packed_row_bytes(cols, 3));
    std::vector<std::byte> b_c(h.codes.size());
    std::memcpy(b_c.data(), h.codes.data(), h.codes.size());
    push_bytes(stem + ".weight", Dtype::i8, {experts, rows, pc}, std::move(b_c));
    std::vector<std::byte> b_sr(h.s_rel.size());
    std::memcpy(b_sr.data(), h.s_rel.data(), h.s_rel.size());
    push_bytes(stem + ".weight_s_rel", Dtype::f8_e4m3, {experts, rows, cols / 16}, std::move(b_sr));
    std::vector<std::byte> b_sc(h.s_channel.size() * sizeof(float));
    std::memcpy(b_sc.data(), h.s_channel.data(), b_sc.size());
    push_bytes(stem + ".weight_s_channel", Dtype::f32, {experts, rows}, std::move(b_sc));
    std::vector<std::byte> b_cb(h.codebook.size() * sizeof(float));
    std::memcpy(b_cb.data(), h.codebook.data(), b_cb.size());
    push_bytes(stem + ".weight_codebook", Dtype::f32, {8}, std::move(b_cb));
    add_cq(stem, R"({"format":"w3a8_int8","group_size":16,"convrot_groupsize":256,"num_experts":8})");
  };

  const int mhc = c.mhc_dim();
  add_f32("pre_adapter.video_embedder.weight", {mhc, c.video_in_channels}, 0.04f);
  add_f32("pre_adapter.video_embedder.bias", {mhc}, 0.01f);
  add_f32("pre_adapter.audio_embedder.weight", {mhc, c.audio_in_channels}, 0.04f);
  add_f32("pre_adapter.audio_embedder.bias", {mhc}, 0.01f);
  add_f32("pre_adapter.text_embedder.weight", {mhc, c.text_in_channels}, 0.01f);
  add_f32("pre_adapter.text_embedder.bias", {mhc}, 0.01f);
  add_f32("post_adapter.final_linear_video.weight", {c.video_in_channels, mhc}, 0.02f);
  add_f32("post_adapter.final_linear_audio.weight", {c.audio_in_channels, mhc}, 0.02f);

  for (int l = 0; l < c.num_layers; ++l) {
    const std::string p = "block.layers." + std::to_string(l) + ".";
    const int ma = c.attn_modalities(l);
    add_f32(p + "attention.pre_norm.weight", {ma * c.hidden}, 0.05f, 1.0f);
    add_f32(p + "attention.linear_g.weight", {ma * c.q_heads, c.hidden}, 0.02f);
    add_f32(p + "attention.q_norm.weight", {ma * c.head_dim}, 0.05f, 1.0f);
    add_f32(p + "attention.k_norm.weight", {ma * c.head_dim}, 0.05f, 1.0f);
    add_f32(p + "attention.sinks", {c.q_heads}, 0.2f, -0.5f);
    add_f32(p + "mhc_attn.proj.weight", {ma * 24, mhc}, 0.01f);
    add_f32(p + "mhc_attn.bias", {24}, 0.05f);
    add_f32(p + "mhc_mlp.proj.weight", {ma * 24, mhc}, 0.01f);
    add_f32(p + "mhc_mlp.bias", {24}, 0.05f);
    add_f32(p + "mlp.pre_norm.weight", {3 * c.hidden}, 0.05f, 1.0f);

    add_w3_2d(p + "attention.linear_qkv", ma * c.qkv_rows(), c.hidden);
    add_w3_2d(p + "attention.linear_proj", ma * c.hidden, c.q_dim());
    if (!c.is_moe_layer(l)) {
      add_w3_2d(p + "mlp.gate_up_proj", 3 * 2 * c.intermediate_size, c.hidden);
      add_w3_2d(p + "mlp.down_proj", 3 * c.hidden, c.intermediate_size);
    } else {
      add_w3_2d(p + "mlp.split_linear", c.split_merge_intermediate, c.hidden);
      add_w3_2d(p + "mlp.merge_linear", c.hidden, c.split_merge_intermediate);
      add_w3_2d(p + "mlp.shared_gate_up_proj", 2 * c.shared_intermediate, c.hidden);
      add_w3_2d(p + "mlp.shared_down_proj", c.hidden, c.shared_intermediate);
      add_w3_2d(p + "mlp.modality_gate_up_proj", 3 * 2 * c.modality_intermediate, c.hidden);
      add_w3_2d(p + "mlp.modality_down_proj", 3 * c.hidden, c.modality_intermediate);
      add_f32(p + "mlp.moe_mlp.router.weight", {c.moe_total_experts(), c.moe_d_head()}, 0.05f);
      add_f32(p + "mlp.moe_mlp.router.expert_bias", {c.moe_total_experts()}, 0.05f);
      add_w3_3d(p + "mlp.moe_mlp.W_gate_up", c.moe_total_experts(), 2 * c.expert_intermediate, c.moe_d_head());
      add_w3_3d(p + "mlp.moe_mlp.W_down", c.moe_total_experts(), c.moe_d_head(), c.expert_intermediate);
    }
  }

  const fs::path ckpt = tmp.dir / "model.safetensors";
  write_safetensors(ckpt, views);

  {
    const Safetensors st(ckpt);
    m2::QuantSummary qs{};
    (void)m2::Config::load(st, &qs);
    require(qs.dense_format == m2::WeightFormat::w3a8_int8 && qs.moe_w13_format == m2::WeightFormat::w3a8_int8 &&
                qs.moe_w2_format == m2::WeightFormat::w3a8_int8,
            "mini DiT QuantSummary must detect w3a8_int8");
  }

  m2::Dit dit;
  m2::WeightLoadOptions lo{};
  lo.vram_budget_bytes = std::size_t(512) << 20;
  dit.load(ckpt, lo, prof, stream);

  const int n_vid = 8, n_aud = 4, n_txt = 4;
  const m2::ModalityPerm mp = m2::build_modality_perm(n_vid, n_aud, n_txt);
  const std::vector<m2::RopeCoord> coords = m2::build_multimodal_coords({2, 2, 2}, 25.0f, n_aud, n_txt);
  std::vector<float> vid_in(sz(n_vid, c.video_in_channels));
  std::vector<float> aud_in(sz(n_aud, c.audio_in_channels));
  std::vector<__nv_bfloat16> txt_in(sz(n_txt, c.text_in_channels));
  std::vector<float> raw_t(static_cast<std::size_t>(mp.total_rows), 0.5f);
  for (float& v : vid_in) v = static_cast<float>(rng.normal() * 0.5);
  for (float& v : aud_in) v = static_cast<float>(rng.normal() * 0.5);
  for (auto& v : txt_in) v = __float2bfloat16_rn(static_cast<float>(rng.normal() * 0.3));

  std::vector<float> coords_flat(coords.size() * 10u);
  std::memcpy(coords_flat.data(), coords.data(), coords_flat.size() * sizeof(float));

  auto d_vid = DeviceArray<float>::guarded(vid_in.size());
  auto d_aud = DeviceArray<float>::guarded(aud_in.size());
  auto d_txt = DeviceArray<__nv_bfloat16>::guarded(txt_in.size());
  auto d_coords = DeviceArray<float>::guarded(coords_flat.size());
  auto d_raw_t = DeviceArray<float>::guarded(raw_t.size());
  auto d_perm = DeviceArray<std::int32_t>::guarded(mp.perm.size());
  auto d_inv = DeviceArray<std::int32_t>::guarded(mp.inv_perm.size());
  auto d_vout = DeviceArray<float>::guarded(vid_in.size());
  auto d_aout = DeviceArray<float>::guarded(aud_in.size());
  d_vid.upload(vid_in);
  d_aud.upload(aud_in);
  d_txt.upload(txt_in);
  d_coords.upload(coords_flat);
  d_raw_t.upload(raw_t);
  d_perm.upload(mp.perm);
  d_inv.upload(mp.inv_perm);
  d_vout.poison_nan(stream);
  d_aout.poison_nan(stream);

  m2::ForwardInput fwd{};
  fwd.video_rows_f32 = d_vid.get();
  fwd.audio_rows_f32 = d_aud.get();
  fwd.text_rows_bf16 = d_txt.get();
  fwd.coords_f32 = d_coords.get();
  fwd.raw_t_f32 = d_raw_t.get();
  fwd.perm = d_perm.get();
  fwd.inv_perm = d_inv.get();
  fwd.video_out_f32 = d_vout.get();
  fwd.audio_out_f32 = d_aout.get();
  fwd.total_rows = mp.total_rows;
  fwd.valid_rows = mp.total_rows;
  fwd.main_video_rows = n_vid;
  fwd.sizes = mp.sizes;
  fwd.fps_mode = 25;
  fwd.sigma = 0.5f;

  dit.forward(fwd, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const std::vector<float> vout = d_vout.download();
  const std::vector<float> aout = d_aout.download();
  d_vout.check_guards("dit_vout");
  d_aout.check_guards("dit_aout");

  double vn = 0.0, an = 0.0;
  for (float v : vout) {
    require(std::isfinite(v), "mini w3a8 DiT video_out finite");
    vn += double(v) * double(v);
  }
  for (float v : aout) {
    require(std::isfinite(v), "mini w3a8 DiT audio_out finite");
    an += double(v) * double(v);
  }
  require(vn > 1e-8 && an > 1e-8, "mini w3a8 DiT outputs must be non-trivial");

  dit.free_vram(stream);
  require(dit.vram_bytes() == 0u, "mini w3a8 DiT must release all VRAM");
  dit.release_all();
  std::printf("PASS magi2_asym_w3a8_oracle: end-to-end mini DiT w3a8_int8 (MM + MoE, 0 B leak) ok\n");
}

void run_real_shard2_parity(const fs::path& shard_path, cudaStream_t stream) {
  const Safetensors st(shard_path);
  const std::array<std::string, 4> stems = {
      "block.layers.0.attention.linear_qkv",
      "block.layers.0.attention.linear_proj",
      "block.layers.0.mlp.gate_up_proj",
      "block.layers.0.mlp.down_proj",
  };
  constexpr int k_row_chunk = 4096;
  PinnedUploader stage("w3a8_shard2_stage");

  for (const std::string& stem : stems) {
    const TensorView& w = st.at(stem + ".weight");
    const TensorView& cb = st.at(stem + ".weight_codebook");
    const TensorView& srel = st.at(stem + ".weight_s_rel");
    require(w.shape.size() == 2 && cb.shape.size() == 1 && cb.shape[0] == 8 && srel.shape.size() == 2,
            "unexpected real shard2 tensor shape for " + stem);
    const int rows = static_cast<int>(w.shape[0]);
    const int packed_cols = static_cast<int>(w.shape[1]);
    const int cols = (packed_cols * 8) / 3;
    require((packed_cols * 8) == cols * 3 && srel.shape[1] == cols / 16, "real shard2 K mismatch for " + stem);

    auto read_all = [&](const TensorView& tv) {
      std::vector<std::uint8_t> buf(tv.bytes);
      const ByteSource bs = st.slice(tv);
      if (bs.file) bs.file->read_cached(bs.offset_bytes, buf.data(), bs.bytes);
      else std::memcpy(buf.data(), bs.ptr(), bs.bytes);
      return buf;
    };
    const std::vector<std::uint8_t> w_raw = read_all(w);
    const std::vector<std::uint8_t> cb_raw = read_all(cb);
    const std::vector<std::uint8_t> srel_raw = read_all(srel);
    const auto* cb_f32 = reinterpret_cast<const float*>(cb_raw.data());

    auto d_cb = DeviceArray<float>::guarded(8);
    d_cb.upload(std::span<const float>(cb_f32, 8u));

    std::size_t total_elems = 0;
    std::size_t mismatches = 0;
    int max_abs = 0;
    double dot = 0.0, ng = 0.0, nr = 0.0;

    for (int r0 = 0; r0 < rows; r0 += k_row_chunk) {
      const int cnt = std::min(k_row_chunk, rows - r0);
      const std::size_t c_off = static_cast<std::size_t>(r0) * static_cast<std::size_t>(packed_cols);
      const std::size_t c_bytes = static_cast<std::size_t>(cnt) * static_cast<std::size_t>(packed_cols);
      const std::size_t sr_off = static_cast<std::size_t>(r0) * static_cast<std::size_t>(cols / 16);
      const std::size_t sr_bytes = static_cast<std::size_t>(cnt) * static_cast<std::size_t>(cols / 16);
      const std::size_t out_n = sz(cnt, cols);

      auto d_c = DeviceArray<std::uint8_t>::guarded(c_bytes);
      auto d_sr = DeviceArray<std::uint8_t>::guarded(sr_bytes);
      auto d_out = DeviceArray<std::int8_t>::guarded(out_n);
      stage.upload(d_c.get(), w_raw.data() + c_off, c_bytes, stream);
      stage.upload(d_sr.get(), srel_raw.data() + sr_off, sr_bytes, stream);

      linear::asym_w4a8::unpack_to_i8(d_c.get(), d_cb.get(), d_sr.get(), d_out.get(), cnt, cols, 16, 0, stream, 3);
      std::vector<std::int8_t> got(out_n);
      stage.download(got.data(), d_out.get(), out_n, stream);

      const std::vector<std::int8_t> ref =
          ref_unpack_w3_to_i8(w_raw.data() + c_off, cb_f32, srel_raw.data() + sr_off, cnt, cols, 16, 0);
      for (std::size_t i = 0; i < out_n; ++i) {
        const int g = static_cast<int>(got[i]);
        const int r = static_cast<int>(ref[i]);
        const int d = std::abs(g - r);
        if (d != 0) ++mismatches;
        max_abs = std::max(max_abs, d);
        dot += double(g) * double(r);
        ng += double(g) * double(g);
        nr += double(r) * double(r);
      }
      total_elems += out_n;
    }

    const double cos = dot / std::sqrt(std::max(ng * nr, 1e-30));
    std::printf("SHARD2_PARITY %s [%d x %d] elems=%zu mismatches=%zu max_abs_i8=%d cos=%.7f\n", stem.c_str(), rows,
                cols, total_elems, mismatches, max_abs, cos);
    require(mismatches == 0u && max_abs == 0, "real shard2 mismatch on " + stem);
  }
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("magi2_asym_w3a8_oracle", [&] {
    CUDA_CHECK(cudaSetDevice(0));
    gpu::Stream stream(true);
    if (argc == 3 && std::string_view(argv[1]) == "--shard2") {
      run_real_shard2_parity(fs::path(argv[2]), stream);
      return;
    }
    const gpu::Profile prof = gpu::pick(gpu::read(0), {});
    const seppia::gpu::Facts sf = to_seppia_facts(prof.facts);
    const seppia::kernels::moe::LaunchConfig moe_cfg = to_moe_config(prof.facts);

    const VramScope vram_scope;
    test_bit_exact_unpack(stream);
    test_dense_and_slice_oracle(sf, stream);
    test_moe_w3a8_oracle(moe_cfg, stream);
    test_mini_dit_w3a8_end_to_end(prof, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cuda::memory_ledger().verify();
    require(cuda::memory_ledger().snapshot().healthy, "memory ledger must be healthy");
    vram_scope.check_clean("magi2_asym_w3a8_oracle");
    std::printf("magi2_asym_w3a8_oracle ok\n");
  });
}
