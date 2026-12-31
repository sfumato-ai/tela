#include "common/l0_harness.h"
#include "common/magi2_oracle.h"
#include "common/quant_stress.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "gpu/profile.h"
#include "kernels/linear/asym_w4a8.h"
#include "kernels/linear/ext.h"
#include "kernels/moe/moe.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
using namespace tela::test::l0;
using namespace tela::test::magi2;
using check::require;

namespace kmoe = tela::kernels::moe;
namespace smoe = seppia::kernels::moe;
namespace sw = seppia::weights;

constexpr std::array<float, 8> k_w3_lut = {
    -0.923975f, -0.594572f, -0.336347f, -0.109145f, 0.109145f, 0.336347f, 0.594572f, 0.923975f,
};
constexpr std::array<std::uint8_t, 8> k_w3_srel = {0x48u, 0x4Cu, 0x50u, 0x54u, 0x58u, 0x5Cu, 0x60u, 0x64u};

DenseQuantBuf make_dense_w3a8(Rng& rng, int rows, int cols, int convrot_groupsize) {
  DenseQuantBuf b;
  const std::size_t row_bytes = linear::asym_w4a8::packed_row_bytes(cols, 3);
  const std::size_t lo_bytes = static_cast<std::size_t>(cols / 4);
  const int group_size = 16;
  const int s_rel_cols = cols / group_size;

  std::vector<std::uint8_t> codes(static_cast<std::size_t>(rows) * row_bytes, 0u);
  std::vector<std::uint8_t> s_rel(sz(rows, s_rel_cols));
  std::vector<float> s_ch(static_cast<std::size_t>(rows));
  std::vector<float> cb(k_w3_lut.begin(), k_w3_lut.end());
  b.dequant_f64.resize(sz(rows, cols));

  const double base_sc = (0.45 / 60.0) / std::sqrt(static_cast<double>(cols));
  for (int r = 0; r < rows; ++r) {
    s_ch[static_cast<std::size_t>(r)] = static_cast<float>((0.5 + 0.7 * rng.uniform()) * base_sc);
    for (int g = 0; g < s_rel_cols; ++g) s_rel[sz(r, s_rel_cols) + sz(g)] = k_w3_srel[rng.next() % k_w3_srel.size()];
    std::uint8_t* dst = codes.data() + static_cast<std::size_t>(r) * row_bytes;
    for (int j = 0; j < cols; ++j) {
      const std::uint8_t c = static_cast<std::uint8_t>(rng.next() & 7u);
      dst[j / 4] = static_cast<std::uint8_t>(dst[j / 4] | ((c & 3u) << (2 * (j % 4))));
      dst[lo_bytes + static_cast<std::size_t>(j / 8)] =
          static_cast<std::uint8_t>(dst[lo_bytes + static_cast<std::size_t>(j / 8)] | (((c >> 2) & 1u) << (j % 8)));
      const float sr = linear::asym_w4a8::decode_e4m3fn_f32(s_rel[sz(r, s_rel_cols) + sz(j / group_size)]);
      const int q = std::clamp(static_cast<int>(std::nearbyintf(cb[c] * sr)), -127, 127);
      b.dequant_f64[sz(r, cols) + sz(j)] = static_cast<double>(q) * static_cast<double>(s_ch[static_cast<std::size_t>(r)]);
    }
  }
  b.asym_codes = DeviceArray<std::uint8_t>(codes);
  b.asym_codebook = DeviceArray<float>(cb);
  b.asym_s_channel = DeviceArray<float>(s_ch);
  b.asym_s_rel = DeviceArray<std::uint8_t>(s_rel);
  b.weight.is_asym_w4a8 = true;
  b.weight.convrot_groupsize = convrot_groupsize;
  b.weight.asym.codes = b.asym_codes.get();
  b.weight.asym.codebook = b.asym_codebook.get();
  b.weight.asym.s_channel = b.asym_s_channel.get();
  b.weight.asym.s_rel = b.asym_s_rel.get();
  b.weight.asym.rows = rows;
  b.weight.asym.cols = cols;
  b.weight.asym.group_size = group_size;
  b.weight.asym.convrot_groupsize = convrot_groupsize;
  b.weight.asym.bits = 3;
  return b;
}

std::vector<int> sample_rows(int m) {
  std::vector<int> rows;
  if (m <= 17) {
    for (int r = 0; r < m; ++r) rows.push_back(r);
    return rows;
  }
  for (int r : {0, 1, 15, 16, m / 2, m - 2, m - 1}) {
    if (r >= 0 && r < m && std::find(rows.begin(), rows.end(), r) == rows.end()) rows.push_back(r);
  }
  return rows;
}

double check_dense_slice(const seppia::gpu::Facts& sf, const DenseQuantBuf& w, const std::vector<__nv_bfloat16>& x_active,
                         int m, int n, int k, int begin, bool check_zeros, double tol, cudaStream_t stream,
                         const std::string& tag) {
  const int pad_after = 3;
  const int total_m = begin + m + pad_after;
  std::vector<__nv_bfloat16> x_full(sz(total_m, k), __float2bfloat16_rn(0.0f));
  std::vector<std::uint8_t> mask(sz(total_m, k), 0u);
  for (int r = 0; r < m; ++r) {
    std::memcpy(x_full.data() + sz(begin + r, k), x_active.data() + sz(r, k), sz(k) * sizeof(__nv_bfloat16));
    std::memset(mask.data() + sz(begin + r, k), 1, sz(k));
  }
  fill_masked_nonfinite(std::span<__nv_bfloat16>(x_full), std::span<const std::uint8_t>(mask));

  auto dx = DeviceArray<__nv_bfloat16>::guarded(x_full.size());
  dx.upload(x_full);
  auto dy = DeviceArray<__nv_bfloat16>::guarded(sz(total_m, n));
  dy.poison_nan();

  const std::size_t ws_bytes = std::max<std::size_t>(256u, linear::ext::workspace_bytes(sf, w.weight, m));
  auto dws = DeviceArray<std::uint8_t>::guarded(ws_bytes);

  linear::ext::multiply(sf, dx.get() + sz(begin, k), m, w.weight, dy.get() + sz(begin, n), dws.get(), ws_bytes, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  dx.check_guards((tag + " dx").c_str());
  dy.check_guards((tag + " dy").c_str());
  dws.check_guards((tag + " dws").c_str());

  const auto y_full = dy.download();
  std::vector<double> x_f64(sz(m, k));
  for (std::size_t i = 0; i < x_f64.size(); ++i) x_f64[i] = to_f64(x_active[i]);
  std::vector<double> x_use = x_f64;
  if (w.weight.convrot_groupsize == 256) convrot256_f64(x_f64.data(), x_use.data(), m, k);

  if (check_zeros) {
    for (int r : {0, m / 2, m - 1}) {
      for (int c = 0; c < n; ++c) {
        const double v = to_f64(y_full[sz(begin + r, n) + sz(c)]);
        require(std::isfinite(v) && std::fabs(v) <= 1e-5,
                tag + ": zero row " + std::to_string(r) + " got " + std::to_string(v));
      }
    }
  }

  double num = 0.0, den = 0.0;
  for (int r : sample_rows(m)) {
    const double* xr = x_use.data() + sz(r, k);
    const __nv_bfloat16* yr = y_full.data() + sz(begin + r, n);
    for (int col = 0; col < n; ++col) {
      const double* wr = w.dequant_f64.data() + sz(col, k);
      double acc = 0.0;
      for (int i = 0; i < k; ++i) acc += xr[i] * wr[i];
      const double g = to_f64(yr[col]);
      require(std::isfinite(g), tag + ": non-finite output");
      num += (g - acc) * (g - acc);
      den += acc * acc;
    }
  }
  const double rl2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
  require(rl2 <= tol, tag + ": rel_l2=" + std::to_string(rl2) + " > " + std::to_string(tol));
  return rl2;
}

int run_dense_boundary_suite(const seppia::gpu::Facts& sf, bool fast, cudaStream_t stream, Rng& rng) {
  constexpr int k_cols = 512;
  constexpr int k_rows = 256;
  const std::vector<int> ms = fast ? std::vector<int>{1, 17, 65} : std::vector<int>{1, 7, 17, 65, 129};

  const DenseQuantBuf w_w4a8 = make_dense_asym_w4a8(rng, k_rows, k_cols, 256);
  const DenseQuantBuf w_w3a8 = make_dense_w3a8(rng, k_rows, k_cols, 256);
  const DenseQuantBuf w_exl3_4 = make_dense_exl3(rng, k_rows, k_cols, 4, stream);
  const DenseQuantBuf w_exl3_3 = make_dense_exl3(rng, k_rows, k_cols, 3, stream);
  const DenseQuantBuf w_nvfp4 = make_dense_nvfp4(rng, k_rows, k_cols, stream);
  const DenseQuantBuf w_i8_rot = make_dense_int8_2s(rng, k_rows, k_cols, 256);
  const DenseQuantBuf w_fp8 = make_dense_fp8(rng, k_rows, k_cols, stream);

  struct Case {
    const char* name;
    const DenseQuantBuf* buf;
    double tol;
  };
  const std::array<Case, 7> cases = {{
      {"w4a8_convrot", &w_w4a8, 3.5e-2},
      {"w3a8_convrot", &w_w3a8, 3.5e-2},
      {"exl3_4b", &w_exl3_4, 2.5e-2},
      {"exl3_3b", &w_exl3_3, 2.5e-2},
      {"nvfp4", &w_nvfp4, 2.5e-2},
      {"int8_convrot", &w_i8_rot, 3.5e-2},
      {"fp8", &w_fp8, 2.5e-2},
  }};

  int cells = 0;
  for (std::size_t mi = 0; mi < ms.size(); ++mi) {
    const int m = ms[mi];
    const int begin = (mi % 2u == 0u) ? 5 : 0;
    const bool wide = (mi % 2u == 0u);
    const bool zeros = !wide;

    std::vector<__nv_bfloat16> x_h(sz(m, k_cols));
    if (wide) {
      fill_wide_range(std::span<__nv_bfloat16>(x_h), 0x4200ull + mi);
      for (__nv_bfloat16& v : x_h) v = __float2bfloat16_rn(__bfloat162float(v) * 1e-3f);
    } else {
      x_h = randn_bf16(rng, sz(m, k_cols), 0.75);
      fill_zero_rows(std::span<__nv_bfloat16>(x_h), m, k_cols);
    }

    for (const Case& c : cases) {
      require(linear::ext::pick_dense_path(sf, c.buf->weight, m) != linear::ext::DensePath::none,
              std::string(c.name) + ": expected supported dense path");
      const double tol = wide ? std::max(c.tol, 7.5e-2) : c.tol;
      check_dense_slice(sf, *c.buf, x_h, m, k_rows, k_cols, begin, zeros, tol, stream,
                        std::string(c.name) + " m=" + std::to_string(m) + " b=" + std::to_string(begin));
      ++cells;
    }
  }

  // CUDA Graph capture -> replay A -> rebind B parity on MAGI-2 dense quant paths.
  constexpr int gm = 17;
  std::vector<__nv_bfloat16> xa_h(sz(gm, k_cols)), xb_h(sz(gm, k_cols));
  fill_wide_range(std::span<__nv_bfloat16>(xa_h), 0x9001ull);
  fill_wide_range(std::span<__nv_bfloat16>(xb_h), 0x9002ull);
  for (__nv_bfloat16& v : xa_h) v = __float2bfloat16_rn(__bfloat162float(v) * 1e-3f);
  for (__nv_bfloat16& v : xb_h) v = __float2bfloat16_rn(__bfloat162float(v) * 1e-3f);
  DeviceArray<__nv_bfloat16> xa_d(xa_h), xb_d(xb_h);
  DeviceArray<__nv_bfloat16> ya_d(sz(gm, k_rows)), yb_d(sz(gm, k_rows));

  for (const Case& c : {cases[0], cases[1], cases[2], cases[5]}) {
    const std::size_t ws_bytes = std::max<std::size_t>(256u, linear::ext::workspace_bytes(sf, c.buf->weight, gm));
    DeviceArray<std::uint8_t> ws_d(ws_bytes);
    check_graph_rebind(
        stream,
        [&](cudaStream_t st, bool use_b) {
          linear::ext::multiply(sf, use_b ? xb_d.get() : xa_d.get(), gm, c.buf->weight, use_b ? yb_d.get() : ya_d.get(),
                                ws_d.get(), ws_bytes, st);
        },
        ya_d.get(), yb_d.get(), sz(gm, k_rows), c.name);
    ++cells;
  }
  return cells;
}

int run_moe_boundary_suite(const smoe::LaunchConfig& cfg, bool fast, cudaStream_t stream, Rng& rng) {
  constexpr int k_h = 512;
  constexpr int k_inter = 512;
  constexpr int k_exp = 16;
  constexpr int k_topk = 4;
  constexpr float k_scale = 2.5f;
  const sw::MoeShape shape{
      .hidden = k_h, .inter = k_inter, .experts = k_exp, .top_k = k_topk, .act = seppia::Activation::swiglu7};
  const std::vector<int> ms = fast ? std::vector<int>{1, 17, 65} : std::vector<int>{1, 7, 17, 65, 129};

  const AsymW4A8Host w13_h = make_asym_w4a8_host(rng, k_exp * 2 * k_inter, k_h, 256, 0.45);
  const AsymW4A8Host w2_h = make_asym_w4a8_host(rng, k_exp * k_h, k_inter, 256, 0.45);
  const auto w13_deq = dequant_asym_w4a8_f64(w13_h);
  const auto w2_deq = dequant_asym_w4a8_f64(w2_h);

  std::vector<std::vector<double>> w13_by_e(k_exp), w2_by_e(k_exp);
  for (int e = 0; e < k_exp; ++e) {
    w13_by_e[sz(e)].assign(w13_deq.begin() + std::ptrdiff_t(sz(e * 2 * k_inter, k_h)),
                           w13_deq.begin() + std::ptrdiff_t(sz((e + 1) * 2 * k_inter, k_h)));
    w2_by_e[sz(e)].assign(w2_deq.begin() + std::ptrdiff_t(sz(e * k_h, k_inter)),
                          w2_deq.begin() + std::ptrdiff_t(sz((e + 1) * k_h, k_inter)));
  }

  DeviceArray<std::uint8_t> d_w13_c(w13_h.codes), d_w13_sr(w13_h.s_rel);
  DeviceArray<float> d_w13_cb(w13_h.codebook), d_w13_sc(w13_h.s_channel);
  DeviceArray<std::uint8_t> d_w2_c(w2_h.codes), d_w2_sr(w2_h.s_rel);
  DeviceArray<float> d_w2_cb(w2_h.codebook), d_w2_sc(w2_h.s_channel);

  kmoe::AllQuantExpert expert{};
  expert.w13_is_asym_w4a8 = true;
  expert.w2_is_asym_w4a8 = true;
  expert.asym.w13_codes = d_w13_c.get();
  expert.asym.w13_codebook = d_w13_cb.get();
  expert.asym.w13_s_channel = d_w13_sc.get();
  expert.asym.w13_s_rel = d_w13_sr.get();
  expert.asym.w2_codes = d_w2_c.get();
  expert.asym.w2_codebook = d_w2_cb.get();
  expert.asym.w2_s_channel = d_w2_sc.get();
  expert.asym.w2_s_rel = d_w2_sr.get();
  expert.asym.group_size = 16;
  expert.asym.convrot_groupsize = 256;
  expert.asym.gate_up = sw::GateUpLayout::split;

  kmoe::validate(cfg, expert, shape);

  const kmoe::Shape tshape{.hidden = k_h,
                           .inter = k_inter,
                           .experts = k_exp,
                           .top_k = k_topk,
                           .fmt = kmoe::Format::w4a8_signmag,
                           .act = kmoe::ActKind::swiglu7};

  int cells = 0;
  for (std::size_t mi = 0; mi < ms.size(); ++mi) {
    const int m = ms[mi];
    const int begin = (mi % 2u == 1u) ? 4 : 0;
    const int total_m = begin + m + 2;

    std::vector<__nv_bfloat16> x_active = randn_bf16(rng, sz(m, k_h), 0.7);
    if (mi % 2u == 0u) fill_zero_rows(std::span<__nv_bfloat16>(x_active), m, k_h);

    std::vector<__nv_bfloat16> x_full(sz(total_m, k_h), __float2bfloat16_rn(0.0f));
    std::vector<std::uint8_t> mask(sz(total_m, k_h), 0u);
    for (int r = 0; r < m; ++r) {
      std::memcpy(x_full.data() + sz(begin + r, k_h), x_active.data() + sz(r, k_h), sz(k_h) * sizeof(__nv_bfloat16));
      std::memset(mask.data() + sz(begin + r, k_h), 1, sz(k_h));
    }
    fill_masked_nonfinite(std::span<__nv_bfloat16>(x_full), std::span<const std::uint8_t>(mask));

    // Force 12 out of 16 experts to be completely empty (0 routed tokens).
    std::vector<float> logits(sz(m, k_exp));
    for (int t = 0; t < m; ++t) {
      for (int e = 0; e < k_exp; ++e) {
        const bool active_e = (e == 0 || e == 3 || e == 7 || e == 13);
        logits[sz(t, k_exp) + sz(e)] = active_e ? static_cast<float>(2.0 + 0.3 * rng.normal()) : -15.0f;
      }
    }
    std::vector<float> bias(k_exp, 0.0f);
    const TopkOracle topk_ref = fp64_moe_topk(logits, &bias, m, k_exp, k_topk, k_scale);
    std::vector<float> wts_f32(topk_ref.probs.size());
    for (std::size_t i = 0; i < wts_f32.size(); ++i) wts_f32[i] = static_cast<float>(topk_ref.probs[i]);

    auto dx = DeviceArray<__nv_bfloat16>::guarded(x_full.size());
    dx.upload(x_full);
    auto d_logits = DeviceArray<float>::guarded(logits.size());
    d_logits.upload(logits);
    auto d_bias = DeviceArray<float>::guarded(bias.size());
    d_bias.upload(bias);
    auto d_idx = DeviceArray<std::int32_t>::guarded(sz(m, k_topk));
    auto d_wts = DeviceArray<float>::guarded(sz(m, k_topk));
    auto d_act = DeviceArray<__nv_bfloat16>::guarded(sz(m * k_topk, k_inter));
    auto d_down = DeviceArray<__nv_bfloat16>::guarded(sz(m * k_topk, k_h));
    auto d_out = DeviceArray<__nv_bfloat16>::guarded(sz(total_m, k_h));
    d_act.poison_nan();
    d_down.poison_nan();
    d_out.poison_nan();

    const int max_t = smoe::tiles_capacity(m, shape);
    auto counts_d = DeviceArray<std::int32_t>::zeroed(k_exp);
    auto tiles_n_d = DeviceArray<std::int32_t>::zeroed(1);
    auto tiles_d = DeviceArray<smoe::TileArgs>::uninit(static_cast<std::size_t>(max_t));
    auto pair_tok_d = DeviceArray<std::int32_t>::uninit(sz(m, k_topk));
    auto pair_dst_d = DeviceArray<std::int32_t>::uninit(sz(m, k_topk));
    smoe::RouteWork rw{};
    rw.counts = counts_d.get();
    rw.tiles_n = tiles_n_d.get();
    rw.tiles = tiles_d.get();
    rw.pair_token = pair_tok_d.get();
    rw.pair_dst = pair_dst_d.get();
    rw.max_tiles = max_t;
    rw.tile_rows = smoe::tile_rows(m);
    rw.shape = shape;

    const std::size_t up_ws = kmoe::all_quant_up_workspace_bytes(cfg, expert, shape, m);
    const std::size_t dn_ws = kmoe::all_quant_down_workspace_bytes(cfg, expert, shape, m);
    auto d_ws = DeviceArray<std::uint8_t>::guarded(std::max<std::size_t>({256u, up_ws, dn_ws}));

    kmoe::topk(d_logits.get(), d_bias.get(), m, d_idx.get(), d_wts.get(), rw.counts, stream, tshape, k_scale);
    smoe::route(d_idx.get(), m, rw, stream);
    kmoe::wgemm_up_all_quant(cfg, expert, dx.get() + sz(begin, k_h), m, rw, d_act.get(), d_ws.get(), d_ws.bytes(),
                             stream);
    kmoe::wgemm_down_all_quant(cfg, expert, d_act.get(), m, rw, d_down.get(), d_ws.get(), d_ws.bytes(), stream);
    smoe::combine(reinterpret_cast<const std::uint16_t*>(d_down.get()), d_wts.get(), m,
                  reinterpret_cast<std::uint16_t*>(d_out.get() + sz(begin, k_h)), stream, shape);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    dx.check_guards("moe dx");
    d_act.check_guards("moe act");
    d_down.check_guards("moe down");
    d_out.check_guards("moe out");
    d_ws.check_guards("moe ws");

    const auto out_full = d_out.download();
    const auto ref = fp64_moe_oracle(x_active, topk_ref.idx, wts_f32, m, k_h, k_inter, k_topk, w13_by_e, w2_by_e,
                                     sw::GateUpLayout::split, 256, false, false, false, ActQuantMode::int8,
                                     ActQuantMode::int8);
    double num = 0.0, den = 0.0;
    for (int r : sample_rows(m)) {
      for (int c = 0; c < k_h; ++c) {
        const double g = to_f64(out_full[sz(begin + r, k_h) + sz(c)]);
        const double rv = ref[sz(r, k_h) + sz(c)];
        require(std::isfinite(g), "moe non-finite output");
        num += (g - rv) * (g - rv);
        den += rv * rv;
      }
    }
    const double rl2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    require(rl2 <= 3.5e-2, "moe empty-expert m=" + std::to_string(m) + " rel_l2=" + std::to_string(rl2));
    ++cells;
  }

  // MoE CUDA Graph capture -> replay A -> rebind B parity (preunpacked w4a8).
  {
    constexpr int gm = 17;
    DeviceArray<__nv_bfloat16> xa_d(randn_bf16(rng, sz(gm, k_h), 0.7));
    DeviceArray<__nv_bfloat16> xb_d(randn_bf16(rng, sz(gm, k_h), 0.7));
    DeviceArray<__nv_bfloat16> ya_d(sz(gm, k_h)), yb_d(sz(gm, k_h));
    DeviceArray<__nv_bfloat16> act_d(sz(gm * k_topk, k_inter)), dn_d(sz(gm * k_topk, k_h));
    std::vector<float> logits(sz(gm, k_exp));
    for (float& v : logits) v = static_cast<float>(rng.normal());
    DeviceArray<float> d_logits(logits), d_bias(std::vector<float>(k_exp, 0.0f));
    DeviceArray<std::int32_t> d_idx(sz(gm, k_topk));
    DeviceArray<float> d_wts(sz(gm, k_topk));

    const int max_t = smoe::tiles_capacity(gm, shape);
    auto counts_d = DeviceArray<std::int32_t>::zeroed(k_exp);
    auto tiles_n_d = DeviceArray<std::int32_t>::zeroed(1);
    auto tiles_d = DeviceArray<smoe::TileArgs>::uninit(static_cast<std::size_t>(max_t));
    auto pair_tok_d = DeviceArray<std::int32_t>::uninit(sz(gm, k_topk));
    auto pair_dst_d = DeviceArray<std::int32_t>::uninit(sz(gm, k_topk));
    smoe::RouteWork rw{};
    rw.counts = counts_d.get();
    rw.tiles_n = tiles_n_d.get();
    rw.tiles = tiles_d.get();
    rw.pair_token = pair_tok_d.get();
    rw.pair_dst = pair_dst_d.get();
    rw.max_tiles = max_t;
    rw.tile_rows = smoe::tile_rows(gm);
    rw.shape = shape;

    DeviceArray<std::int8_t> d_w13_i8(kmoe::asym_w4a8_up_unpacked_bytes(shape));
    DeviceArray<std::int8_t> d_w2_i8(kmoe::asym_w4a8_down_unpacked_bytes(shape));
    kmoe::unpack_up_asym_w4a8(expert.asym, shape, d_w13_i8.get(), stream);
    kmoe::unpack_down_asym_w4a8(expert.asym, shape, d_w2_i8.get(), stream);
    const std::size_t ws_b = std::max(kmoe::asym_w4a8_up_act_workspace_bytes(shape, gm),
                                      kmoe::asym_w4a8_down_act_workspace_bytes(shape, gm));
    DeviceArray<std::uint8_t> d_ws(std::max<std::size_t>(256u, ws_b));

    check_graph_rebind(
        stream,
        [&](cudaStream_t st, bool use_b) {
          kmoe::topk(d_logits.get(), d_bias.get(), gm, d_idx.get(), d_wts.get(), rw.counts, st, tshape, k_scale);
          smoe::route(d_idx.get(), gm, rw, st);
          kmoe::wgemm_up_asym_w4a8_preunpacked(expert.asym, d_w13_i8.get(), use_b ? xb_d.get() : xa_d.get(), gm, rw,
                                               act_d.get(), d_ws.get(), d_ws.bytes(), st);
          kmoe::wgemm_down_asym_w4a8_preunpacked(expert.asym, d_w2_i8.get(), act_d.get(), gm, rw, dn_d.get(),
                                                 d_ws.get(), d_ws.bytes(), st);
          smoe::combine(reinterpret_cast<const std::uint16_t*>(dn_d.get()), d_wts.get(), gm,
                        reinterpret_cast<std::uint16_t*>(use_b ? yb_d.get() : ya_d.get()), st, shape);
        },
        ya_d.get(), yb_d.get(), sz(gm, k_h), "moe_w4a8_rebind");
    ++cells;
  }

  return cells;
}

}  // namespace

int main(int argc, char** argv) {
  bool fast = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--fast") fast = true;
  }
  return test_gpu::run("magi2_quant_boundary", [fast] {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const gpu::Facts facts = gpu::read(dev);
    const seppia::gpu::Facts sf = to_seppia_facts(facts);
    const smoe::LaunchConfig cfg = to_moe_config(facts);
    const gpu::Stream stream = gpu::Stream::create(false);
    Rng rng{0xC0FFEE2026ull};

    const int dense_cells = run_dense_boundary_suite(sf, fast, stream.get(), rng);
    const int moe_cells = run_moe_boundary_suite(cfg, fast, stream.get(), rng);
    std::printf("PASS magi2_quant_boundary (fast=%d, sm_%d): %d dense + %d moe boundary/rebind cells\n",
                fast ? 1 : 0, facts.cc, dense_cells, moe_cells);
  });
}
