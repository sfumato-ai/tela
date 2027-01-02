#include "common/l0_harness.h"
#include "core/admission.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/common/guidance.h"
#include "models/common/sampler.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace tela;
using check::require;
using tela::test::l0::DeviceArray;
using tela::test::l0::VramScope;
using tela::test::l0::verify_graph_capture_parity;

static_assert(std::is_trivially_copyable_v<model::guidance::StreamLayout>);

std::vector<float> make_wave(std::size_t n, float freq, float phase, float scale = 1.0f) {
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = scale * std::sin(float(i % 1021) * freq + phase) + 0.13f * std::cos(float(i % 251) * 0.07f);
  }
  return out;
}

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "size mismatch");
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
  return m;
}

double rel_l2_diff(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "size mismatch");
  double d2 = 0.0, r2 = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = double(a[i]) - double(b[i]);
    d2 += d * d;
    r2 += double(b[i]) * double(b[i]);
  }
  return std::sqrt(d2 / std::max(r2, 1e-30));
}

void test_velocity_to_x0_oracle_and_zero_bleed() {
  VramScope vram;
  auto stream = gpu::Stream::create(true);

  const std::vector<std::size_t> sizes = {0u, 1u, 3u, 7u, 1024u, std::size_t(48) * 17u * 45u * 80u + 3u};
  constexpr float k_sigma = 0.731f;
  for (std::size_t n : sizes) {
    const std::size_t alloc_n = std::max<std::size_t>(n, 16u);
    auto d_x = DeviceArray<float>::guarded(alloc_n);
    auto d_p = DeviceArray<float>::guarded(alloc_n);
    auto d_c = DeviceArray<float>::guarded(alloc_n);
    auto d_m = DeviceArray<float>::guarded(alloc_n);

    const auto h_x = make_wave(alloc_n, 0.031f, 0.2f, 1.4f);
    const auto h_v = make_wave(alloc_n, 0.053f, 1.1f, 0.9f);
    const auto h_c = make_wave(alloc_n, 0.019f, -0.7f, 1.1f);
    std::vector<float> h_m(alloc_n, 1.0f);
    for (std::size_t i = 0; i < n; ++i) {
      if ((i % 7u) == 0u || (i % 13u) == 3u) h_m[i] = 0.0f;
    }

    d_x.upload(h_x);
    d_p.upload(h_v);
    d_c.upload(h_c);
    d_m.upload(h_m);

    model::steps::velocity_to_x0(d_x.get(), d_p.get(), nullptr, nullptr, n, k_sigma, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto got_nomask = d_p.download();
    for (std::size_t i = 0; i < n; ++i) {
      const double ref = double(h_x[i]) - double(k_sigma) * double(h_v[i]);
      require(std::fabs(double(got_nomask[i]) - ref) <= 1e-6, "velocity_to_x0 unmasked oracle mismatch");
    }

    d_p.upload(h_v);
    model::steps::velocity_to_x0(d_x.get(), d_p.get(), d_c.get(), d_m.get(), n, k_sigma, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto got_mask = d_p.download();
    for (std::size_t i = 0; i < n; ++i) {
      const double ref = (h_m[i] == 0.0f) ? double(h_c[i]) : (double(h_x[i]) - double(k_sigma) * double(h_v[i]));
      require(std::fabs(double(got_mask[i]) - ref) <= 1e-6, "velocity_to_x0 masked oracle mismatch");
    }

    if (n >= 3u && n <= 1024u) {
      d_p.upload(h_v);
      model::steps::velocity_to_x0(d_x.get() + 1, d_p.get() + 1, d_c.get() + 1, d_m.get() + 1, n - 1u, k_sigma, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      auto got_unaligned = d_p.download();
      for (std::size_t i = 1; i < n; ++i) {
        const double ref = (h_m[i] == 0.0f) ? double(h_c[i]) : (double(h_x[i]) - double(k_sigma) * double(h_v[i]));
        require(std::fabs(double(got_unaligned[i]) - ref) <= 1e-6, "velocity_to_x0 unaligned +1 float mismatch");
      }
    }

    d_x.check_guards("d_x");
    d_p.check_guards("d_p");
    d_c.check_guards("d_c");
    d_m.check_guards("d_m");
  }

  {
    constexpr std::size_t k_n = 35u;
    auto d_x = DeviceArray<float>::guarded(k_n);
    auto d_p = DeviceArray<float>::guarded(k_n);
    auto d_c = DeviceArray<float>::guarded(k_n);
    auto d_m = DeviceArray<float>::guarded(k_n);
    const auto h_x = make_wave(k_n, 0.1f, 0.3f);
    const auto h_c = make_wave(k_n, 0.2f, -0.5f);
    std::vector<float> h_p(k_n, 0.5f);
    std::vector<float> h_m(k_n, 1.0f);
    const float poisons[3] = {std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::infinity()};
    for (std::size_t i = 0; i < k_n; ++i) {
      if ((i < 8u) || (i % 3u == 0u) || i == k_n - 1u) {
        h_m[i] = 0.0f;
        h_p[i] = poisons[i % 3u];
      }
    }
    d_x.upload(h_x);
    d_c.upload(h_c);
    d_m.upload(h_m);
    d_p.upload(h_p);
    model::steps::velocity_to_x0(d_x.get(), d_p.get(), d_c.get(), d_m.get(), k_n, 0.0f, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got = d_p.download();
    for (std::size_t i = 0; i < k_n; ++i) {
      require(std::isfinite(got[i]), "sigma=0 locked NaN/Inf must never bleed");
      if (h_m[i] == 0.0f) {
        require(std::memcmp(&got[i], &h_c[i], sizeof(float)) == 0, "locked element must equal clean bit-exact");
      } else {
        require(std::fabs(got[i] - h_x[i]) <= 1e-6f, "unlocked sigma=0 element must equal x_t");
      }
    }

    auto d_p2 = DeviceArray<float>::guarded(k_n);
    verify_graph_capture_parity(
        stream.get(),
        [&] {
          CUDA_CHECK(cudaMemcpyAsync(d_p2.get(), d_x.get(), k_n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          model::steps::velocity_to_x0(d_x.get(), d_p2.get(), d_c.get(), d_m.get(), k_n, 0.5f, stream);
        },
        d_p2, [] {});

    require(!check::error_of([&] {
              model::steps::velocity_to_x0(d_x.get(), d_p.get(), nullptr, d_m.get(), k_n, 0.5f, stream);
            }).empty(),
            "mask without clean must fail fast");
    require(!check::error_of([&] {
              model::steps::velocity_to_x0(d_x.get(), d_p.get(), nullptr, nullptr, k_n,
                                           std::numeric_limits<float>::quiet_NaN(), stream);
            }).empty(),
            "NaN sigma must fail fast");
    require(!check::error_of([&] {
              model::steps::velocity_to_x0(d_x.get(), d_p.get(), nullptr, nullptr, k_n, -0.1f, stream);
            }).empty(),
            "negative sigma must fail fast");
    require(!check::error_of([&] {
              model::steps::velocity_to_x0(d_x.get(), d_p.get(), nullptr, nullptr, k_n, 1.1f, stream);
            }).empty(),
            "sigma > 1 must fail fast");
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  vram.check_clean("velocity_to_x0_oracle_and_zero_bleed");
  std::printf("  [PASS] velocity_to_x0 oracle + zero-bleed + unaligned + graph parity\n");
}

void test_guidance_fp64_oracles_and_channels_last() {
  VramScope vram;
  auto stream = gpu::Stream::create(true);

  constexpr int k_vc = 48;
  constexpr std::size_t k_vs = 3u * 4u * 5u;
  constexpr std::size_t k_vn = std::size_t(k_vc) * k_vs;
  constexpr int k_ac = 64;
  constexpr std::size_t k_as = 37u;
  constexpr std::size_t k_an = std::size_t(k_ac) * k_as;

  const auto h_x_v = make_wave(k_vn, 0.017f, 0.1f, 1.3f);
  const auto h_c_v = make_wave(k_vn, 0.029f, 0.7f, 0.9f);
  const auto h_u_v = make_wave(k_vn, 0.023f, -0.4f, 0.8f);
  const auto h_slg_v = make_wave(k_vn, 0.041f, 0.3f, 0.75f);

  const auto h_x_a = make_wave(k_an, 0.019f, 0.4f, 1.1f);
  const auto h_c_a = make_wave(k_an, 0.037f, -0.2f, 0.95f);
  const auto h_u_a = make_wave(k_an, 0.031f, 0.9f, 0.85f);

  auto d_scratch = DeviceArray<double>::guarded(model::guidance::k_scratch_doubles);

  auto run_fp64_tcfg = [](const std::vector<float>& x, const std::vector<float>& c, std::vector<float>& u) {
    double uu = 0.0, cc = 0.0, uc = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double du = double(x[i]) - double(u[i]);
      const double dc = double(x[i]) - double(c[i]);
      uu += du * du;
      cc += dc * dc;
      uc += du * dc;
    }
    const double tr = uu + cc, diff = uu - cc;
    const double lam1 = 0.5 * (tr + std::sqrt(diff * diff + 4.0 * uc * uc));
    double a = 0.0, b = 0.0;
    if (std::fabs(uc) > 1e-12) {
      a = lam1 - cc;
      b = uc;
    } else if (uu >= cc) {
      a = 1.0;
    } else {
      b = 1.0;
    }
    const double vn2 = a * a * uu + 2.0 * a * b * uc + b * b * cc;
    const double ku = vn2 > 1e-24 ? ((a * uu + b * uc) / vn2) * a : 1.0;
    const double kc = vn2 > 1e-24 ? ((a * uu + b * uc) / vn2) * b : 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      const double xi = double(x[i]);
      const double du = xi - double(u[i]);
      const double dc = xi - double(c[i]);
      u[i] = float(xi - (ku * du + kc * dc));
    }
  };

  {
    auto d_x = DeviceArray<float>::guarded(k_vn);
    auto d_c = DeviceArray<float>::guarded(k_vn);
    auto d_u = DeviceArray<float>::guarded(k_vn);
    auto d_saved = DeviceArray<float>::guarded(k_vn);
    d_x.upload(h_x_v);
    d_c.upload(h_c_v);
    d_u.upload(h_u_v);

    model::GuidanceConfig g{};
    g.tcfg = true;
    g.mode = model::CfgMode::zero_star;
    const std::array<model::guidance::StreamLayout, 1> st = {{{0u, k_vn, k_vc, k_vs, false}}};
    model::guidance::Workspace ws{d_scratch.get(), nullptr, false};
    model::guidance::apply_cfg_pipeline(g, d_x.get(), d_c.get(), d_u.get(), d_saved.get(), 4.5f, false, st, ws, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got = d_c.download();

    std::vector<float> ref_u = h_u_v;
    run_fp64_tcfg(h_x_v, h_c_v, ref_u);
    double dot = 0.0, den = 0.0;
    for (std::size_t i = 0; i < k_vn; ++i) {
      const double vc = double(h_x_v[i]) - double(h_c_v[i]);
      const double vu = double(h_x_v[i]) - double(ref_u[i]);
      dot += vc * vu;
      den += vu * vu;
    }
    const double alpha = dot / (den + 1e-8);
    std::vector<float> ref_c(k_vn);
    for (std::size_t i = 0; i < k_vn; ++i) {
      ref_c[i] = float(4.5 * double(h_c_v[i]) + (1.0 - 4.5) * (alpha * double(ref_u[i]) + (1.0 - alpha) * double(h_x_v[i])));
    }
    require(rel_l2_diff(got, ref_c) <= 1e-4 && max_abs_diff(got, ref_c) <= 1e-4, "tcfg + zero_star FP64 oracle");

    std::vector<float> raw_v_bad(k_vn);
    for (std::size_t i = 0; i < k_vn; ++i) raw_v_bad[i] = h_u_v[i] + 4.5f * (h_c_v[i] - h_u_v[i]);
    require(rel_l2_diff(got, raw_v_bad) > 1e-2, "tcfg+zero_star mutation kill-proof vs naive linear");
  }

  {
    auto d_c = DeviceArray<float>::guarded(k_an);
    auto d_u = DeviceArray<float>::guarded(k_an);
    auto d_mom = DeviceArray<float>::guarded(k_an);
    d_c.upload(h_c_a);
    d_u.upload(h_u_a);
    d_mom.poison_nan(stream);

    model::GuidanceConfig g{};
    g.mode = model::CfgMode::apg;
    g.apg_eta = 0.5f;
    g.apg_norm_threshold = 4.0f;
    g.apg_momentum = 0.25f;
    const std::array<model::guidance::StreamLayout, 1> st = {{{0u, k_an, k_ac, k_as, true}}};
    model::guidance::Workspace ws{d_scratch.get(), d_mom.get(), false};
    model::guidance::apply_cfg_pipeline(g, nullptr, d_c.get(), d_u.get(), nullptr, 3.5f, true, st, ws, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got = d_c.download();

    double dd = 0.0, dc = 0.0, cc = 0.0;
    for (std::size_t i = 0; i < k_an; ++i) {
      const double c = double(h_c_a[i]);
      const double d = c - double(h_u_a[i]);
      dd += d * d;
      dc += d * c;
      cc += c * c;
    }
    const double nd = std::sqrt(dd);
    const double sc = nd > 4.0 ? (4.0 / (nd + 1e-8)) : 1.0;
    const double pc = cc > 0.0 ? ((sc * dc) / (cc + 1e-8)) : 0.0;
    std::vector<float> ref(k_an);
    for (std::size_t i = 0; i < k_an; ++i) {
      const double c = double(h_c_a[i]);
      const double d = sc * (c - double(h_u_a[i]));
      const double p_par = pc * c;
      const double p_orth = d - p_par;
      ref[i] = float(c + (3.5 - 1.0) * (0.5 * p_par + p_orth));
    }
    require(rel_l2_diff(got, ref) <= 1e-4 && max_abs_diff(got, ref) <= 1e-4, "apg audio FP64 oracle");
  }

  {
    auto d_c_tc = DeviceArray<float>::guarded(k_an);
    auto d_o_tc = DeviceArray<float>::guarded(k_an);
    d_c_tc.upload(h_c_a);
    d_o_tc.upload(h_u_a);
    model::guidance::cfg_norm(d_c_tc.get(), d_o_tc.get(), 0.75f, true, 0u, k_ac, k_as, stream, true);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_tc = d_o_tc.download();

    std::vector<float> h_c_ct(k_an), h_u_ct(k_an);
    for (std::size_t t = 0; t < k_as; ++t) {
      for (int c = 0; c < k_ac; ++c) {
        h_c_ct[std::size_t(c) * k_as + t] = h_c_a[t * std::size_t(k_ac) + std::size_t(c)];
        h_u_ct[std::size_t(c) * k_as + t] = h_u_a[t * std::size_t(k_ac) + std::size_t(c)];
      }
    }
    auto d_c_ct = DeviceArray<float>::guarded(k_an);
    auto d_o_ct = DeviceArray<float>::guarded(k_an);
    d_c_ct.upload(h_c_ct);
    d_o_ct.upload(h_u_ct);
    model::guidance::cfg_norm(d_c_ct.get(), d_o_ct.get(), 0.75f, true, 0u, k_ac, k_as, stream, false);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got_ct = d_o_ct.download();

    std::vector<float> got_ct_transposed(k_an);
    for (std::size_t t = 0; t < k_as; ++t) {
      for (int c = 0; c < k_ac; ++c) {
        got_ct_transposed[t * std::size_t(k_ac) + std::size_t(c)] = got_ct[std::size_t(c) * k_as + t];
      }
    }
    require(std::memcmp(got_tc.data(), got_ct_transposed.data(), k_an * sizeof(float)) == 0,
            "cfg_norm channels_last=true must be bit-exact vs transposed channels_last=false");

    auto d_o_g = DeviceArray<float>::guarded(k_an);
    verify_graph_capture_parity(
        stream.get(),
        [&] {
          CUDA_CHECK(cudaMemcpyAsync(d_o_g.get(), d_c_tc.get(), k_an * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          model::guidance::cfg_norm(d_c_tc.get(), d_o_g.get(), 0.75f, false, 0u, k_ac, k_as, stream, true);
        },
        d_o_g, [] {});
  }

  {
    auto d_c = DeviceArray<float>::guarded(k_vn);
    auto d_slg = DeviceArray<float>::guarded(k_vn);
    auto d_o = DeviceArray<float>::guarded(k_vn);
    d_c.upload(h_c_v);
    d_slg.upload(h_slg_v);
    d_o.upload(h_u_v);
    model::guidance::slg_combine(d_c.get(), d_slg.get(), d_o.get(), 2.0f, 0.5f, 0u, k_vn, d_scratch.get(), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got = d_o.download();

    std::vector<float> ref(k_vn);
    double sc = 0.0, sc2 = 0.0, so = 0.0, so2 = 0.0;
    for (std::size_t i = 0; i < k_vn; ++i) {
      ref[i] = float(double(h_u_v[i]) + (double(h_c_v[i]) - double(h_slg_v[i])) * 2.0);
      sc += double(h_c_v[i]);
      sc2 += double(h_c_v[i]) * double(h_c_v[i]);
      so += double(ref[i]);
      so2 += double(ref[i]) * double(ref[i]);
    }
    const double inv_n = 1.0 / double(k_vn);
    const double std_c = std::sqrt(std::max(0.0, sc2 * inv_n - (sc * inv_n) * (sc * inv_n)));
    const double std_o = std::sqrt(std::max(0.0, so2 * inv_n - (so * inv_n) * (so * inv_n)));
    const double factor = 0.5 * (std_c / std::max(std_o, 1e-8)) + 0.5;
    for (float& v : ref) v = float(double(v) * factor);
    require(rel_l2_diff(got, ref) <= 1e-4 && max_abs_diff(got, ref) <= 1e-4, "slg_combine FP64 oracle");
  }

  {
    const std::size_t total = k_vn + k_an;
    auto d_x = DeviceArray<float>::guarded(total);
    auto d_c = DeviceArray<float>::guarded(total);
    auto d_u = DeviceArray<float>::guarded(total);
    std::vector<float> hx(total, 0.0f), hc(total, 0.0f), hu(total, 0.0f);
    std::copy(h_x_a.begin(), h_x_a.end(), hx.begin() + std::ptrdiff_t(k_vn));
    std::copy(h_c_a.begin(), h_c_a.end(), hc.begin() + std::ptrdiff_t(k_vn));
    std::copy(h_u_a.begin(), h_u_a.end(), hu.begin() + std::ptrdiff_t(k_vn));
    for (std::size_t i = 0; i < k_vn; ++i) {
      hx[i] = 1.25f;
      hc[i] = 1.25f;
      hu[i] = std::numeric_limits<float>::quiet_NaN();
    }
    d_x.upload(hx);
    d_c.upload(hc);
    d_u.upload(hu);
    model::GuidanceConfig g{};
    g.mode = model::CfgMode::linear;
    const std::array<model::guidance::StreamLayout, 1> audio_only = {{{k_vn, k_an, k_ac, k_as, true}}};
    model::guidance::Workspace ws{d_scratch.get(), nullptr, false};
    model::guidance::apply_cfg_pipeline(g, d_x.get(), d_c.get(), d_u.get(), nullptr, 3.0f, true, audio_only, ws, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got = d_c.download();
    for (std::size_t i = 0; i < k_vn; ++i) {
      require(got[i] == 1.25f, "omitted locked stream must stay untouched");
    }
    for (std::size_t i = 0; i < k_an; ++i) {
      require(std::isfinite(got[k_vn + i]), "active audio stream must stay finite");
    }

    const std::array<model::guidance::StreamLayout, 1> bad_stream = {{{0u, k_an + 1u, k_ac, k_as, true}}};
    require(!check::error_of([&] {
              model::guidance::apply_cfg_pipeline(g, d_x.get(), d_c.get(), d_u.get(), nullptr, 3.0f, true, bad_stream,
                                                  ws, stream);
            }).empty(),
            "count != channels * spatial must fail fast");
  }

  d_scratch.check_guards("d_scratch");
  CUDA_CHECK(cudaStreamSynchronize(stream));
  vram.check_clean("guidance_fp64_oracles_and_channels_last");
  std::printf("  [PASS] guidance FP64 oracles (tcfg, zero_star, apg, cfg_norm channels_last, slg, locked-stream omission)\n");
}

void test_mask_input_patch_pooling_oracle_and_guards() {
  VramScope vram;
  auto stream = gpu::Stream::create(true);

  auto oracle_mask_input = [](const std::vector<float>& x, const std::vector<float>& noise,
                              const std::vector<float>& clean, const std::vector<float>& mask, std::size_t video_floats,
                              float aug, float audio_factor, float diff_threshold, model::steps::MaskPool pool) {
    const std::size_t floats = x.size();
    std::vector<double> out(floats, 0.0);
    const bool use_pool = (pool.patch > 1 && video_floats > 0);
    const std::size_t hw = use_pool ? (std::size_t(pool.h) * std::size_t(pool.w)) : 1u;
    const std::size_t w = std::size_t(pool.w);
    const std::size_t p = std::size_t(pool.patch);
    for (std::size_t i = 0; i < floats; ++i) {
      float raw_m = mask[i];
      if (use_pool && i < video_floats) {
        const std::size_t rem = i % hw;
        const std::size_t y0 = ((rem / w) / p) * p;
        const std::size_t x0 = ((rem % w) / p) * p;
        const std::size_t base = (i - rem) + y0 * w + x0;
        raw_m = mask[base];
        for (std::size_t dy = 0; dy < p; ++dy)
          for (std::size_t dx = 0; dx < p; ++dx) raw_m = std::fmax(raw_m, mask[base + dy * w + dx]);
      }
      double m = double(raw_m);
      if (diff_threshold >= 0.f && i < video_floats) m = (raw_m > 1e-6f && raw_m > diff_threshold) ? 1.0 : 0.0;
      const double injected = (i < video_floats) ? (double(aug) * double(clean[i]) + (1.0 - double(aug)) * double(noise[i]))
                                                 : (double(clean[i]) * double(audio_factor));
      out[i] = double(x[i]) * m + injected * (1.0 - m);
    }
    return out;
  };

  struct Case {
    int c, t, h, w, patch;
    std::size_t audio_tail;
  };
  constexpr float k_aug = 0.999f;
  constexpr float k_afac = 0.73f;

  for (const Case& cfg : std::initializer_list<Case>{{3, 2, 6, 10, 1, 37},
                                                    {3, 2, 6, 10, 2, 37},
                                                    {3, 2, 6, 9, 3, 37},
                                                    {2, 2, 8, 12, 4, 37}}) {
    const std::size_t hw = std::size_t(cfg.h) * std::size_t(cfg.w);
    const std::size_t planes = std::size_t(cfg.c) * std::size_t(cfg.t);
    const std::size_t vf = planes * hw;
    const std::size_t floats = vf + cfg.audio_tail;

    const auto hx = make_wave(floats, 0.031f, 0.2f, 1.3f);
    const auto hn = make_wave(floats, 0.053f, -0.4f, 0.9f);
    const auto hc = make_wave(floats, 0.019f, 0.7f, 1.1f);
    std::vector<float> hm(floats, 0.f);
    for (std::size_t pl = 0; pl < planes; ++pl) {
      for (int y = 0; y < cfg.h; ++y) {
        for (int x = 0; x < cfg.w; ++x) {
          const int py = y / cfg.patch;
          const int px = x / cfg.patch;
          const int dy = y % cfg.patch;
          const int dx = x % cfg.patch;
          const int kind = int((pl * 7u + std::size_t(py) * 5u + std::size_t(px) * 3u) % 6u);
          float val = 0.f;
          if (kind == 0) val = 0.f;
          else if (kind == 1) val = (dx == cfg.patch - 1) ? 1.f : 0.f;
          else if (kind == 2) val = (dy == cfg.patch - 1 && dx == cfg.patch - 1) ? 1.f : 0.f;
          else if (kind == 3) val = 0.1f + 0.15f * float(dy) + 0.12f * float(dx);
          else if (kind == 4) val = (dy == 0 && dx == 1) ? 0.5f : 0.2f;
          else val = (dy == 0 && dx == 0) ? 2e-6f : 1e-6f;
          hm[pl * hw + std::size_t(y) * std::size_t(cfg.w) + std::size_t(x)] = val;
        }
      }
    }
    for (std::size_t a = 0; a < cfg.audio_tail; ++a) hm[vf + a] = float(a % 5u) * 0.25f;

    auto dx = DeviceArray<float>::guarded(floats);
    auto dn = DeviceArray<float>::guarded(floats);
    auto dc = DeviceArray<float>::guarded(floats);
    auto dm = DeviceArray<float>::guarded(floats);
    auto dout = DeviceArray<float>::guarded(floats);
    dx.upload(hx);
    dn.upload(hn);
    dc.upload(hc);
    dm.upload(hm);

    const model::steps::MaskPool pool{cfg.h, cfg.w, cfg.patch};
    for (float tau : {-1.f, 0.5f, 0.0f}) {
      dout.poison_nan(stream);
      model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), dout.get(), vf, floats, k_aug, k_afac, stream,
                               tau, pool);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const auto got = dout.download();
      const auto ref = oracle_mask_input(hx, hn, hc, hm, vf, k_aug, k_afac, tau, pool);
      for (std::size_t i = 0; i < floats; ++i) {
        require(std::fabs(double(got[i]) - ref[i]) <= 1e-6, "mask_input patch pooling FP64 oracle mismatch");
      }

      if (cfg.patch == 2 || cfg.patch == 3) {
        auto dinplace = DeviceArray<float>::guarded(floats);
        dinplace.upload(hx);
        model::steps::mask_input(dinplace.get(), dn.get(), dc.get(), dm.get(), dinplace.get(), vf, floats, k_aug,
                                 k_afac, stream, tau, pool);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto got_ip = dinplace.download();
        require(std::memcmp(got_ip.data(), got.data(), floats * sizeof(float)) == 0,
                "mask_input in-place x==x_in must be bit-exact vs out-of-place");
        dinplace.check_guards("dinplace");
      }
    }

    if (cfg.patch == 1 || cfg.patch == 2 || cfg.patch == 3) {
      for (float tau : {-1.f, 0.5f}) {
        verify_graph_capture_parity(
            stream.get(),
            [&] {
              model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), dout.get(), vf, floats, k_aug, k_afac,
                                       stream, tau, pool);
            },
            dout, [] {});
      }
    }

    dx.check_guards("dx");
    dn.check_guards("dn");
    dc.check_guards("dc");
    dm.check_guards("dm");
    dout.check_guards("dout");
  }

  {
    constexpr int c = 2, t = 2, h = 6, w = 10;
    constexpr std::size_t vf = std::size_t(c) * t * h * w;
    constexpr std::size_t floats = vf + 37u;
    const auto hx = make_wave(floats, 0.023f, 0.1f);
    const auto hn = make_wave(floats, 0.041f, -0.3f);
    const auto hc = make_wave(floats, 0.017f, 0.5f);
    std::vector<float> hm(floats, 0.f);
    for (int pl = 0; pl < c * t; ++pl)
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
          hm[std::size_t(pl) * h * w + std::size_t(y) * w + x] = (((y / 2) + (x / 2) + pl) % 3) * 0.5f;
    for (std::size_t a = 0; a < 37u; ++a) hm[vf + a] = (a & 1u) ? 1.f : 0.f;

    auto dx = DeviceArray<float>::guarded(floats);
    auto dn = DeviceArray<float>::guarded(floats);
    auto dc = DeviceArray<float>::guarded(floats);
    auto dm = DeviceArray<float>::guarded(floats);
    auto d1 = DeviceArray<float>::guarded(floats);
    auto d2 = DeviceArray<float>::guarded(floats);
    dx.upload(hx);
    dn.upload(hn);
    dc.upload(hc);
    dm.upload(hm);

    model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), d1.get(), vf, floats, k_aug, k_afac, stream, -1.f,
                             {h, w, 1});
    model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), d2.get(), vf, floats, k_aug, k_afac, stream, -1.f,
                             {h, w, 2});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto g1 = d1.download(), g2 = d2.download();
    require(std::memcmp(g1.data(), g2.data(), floats * sizeof(float)) == 0,
            "on-grid uniform 2x2 mask must be bit-exact between patch=1 and patch=2");

    auto d_audio = DeviceArray<float>::guarded(37u);
    d_audio.poison_nan(stream);
    model::steps::mask_input(dx.get() + vf, nullptr, dc.get() + vf, dm.get() + vf, d_audio.get(), 0u, 37u, k_aug,
                             k_afac, stream, -1.f, {h, w, 2});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto ga = d_audio.download();
    for (std::size_t a = 0; a < 37u; ++a) {
      const double want = double(hx[vf + a]) * double(hm[vf + a]) +
                          double(hc[vf + a]) * double(k_afac) * (1.0 - double(hm[vf + a]));
      require(std::fabs(double(ga[a]) - want) <= 1e-6, "video_floats=0 audio-only mask_input with null noise");
    }

    model::steps::mask_input(nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 0u, k_aug, k_afac, stream, -1.f,
                             {h, w, 2});

    d1.poison_nan(stream);
    model::steps::mask_input(dx.get(), nullptr, nullptr, nullptr, d1.get(), vf, floats, k_aug, k_afac, stream, -1.f,
                             {h, w, 2});
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(d1.download() == hx, "mask=nullptr copies x verbatim");

    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    require(!check::error_of([&] {
              model::steps::mask_input(dx.get(), dn.get(), dc.get(), nullptr, d1.get(), vf, floats, k_aug, k_afac,
                                       stream, -1.f, {h, w, 0});
            }).empty(),
            "patch=0 with mask=nullptr must fail fast");
    require(!check::error_of([&] {
              model::steps::mask_input(nullptr, nullptr, nullptr, nullptr, nullptr, 0u, 0u, k_aug, k_afac, stream, -1.f,
                                       {h, w, -2});
            }).empty(),
            "negative patch with floats=0 must fail fast");
    require(!check::error_of([&] {
              model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), d1.get(), vf, floats, k_aug, k_afac,
                                       stream, -1.f, {0, w, 2});
            }).empty(),
            "h=0 must fail fast");
    require(!check::error_of([&] {
              model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), d1.get(), vf, floats, k_aug, k_afac,
                                       stream, -1.f, {h, 0, 2});
            }).empty(),
            "w=0 must fail fast");
    require(!check::error_of([&] {
              model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), d1.get(), vf, floats, k_aug, k_afac,
                                       stream, -1.f, {5, w, 2});
            }).empty(),
            "odd h for patch=2 must fail fast");
    require(!check::error_of([&] {
              model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), d1.get(), vf, floats, k_aug, k_afac,
                                       stream, -1.f, {h, 10, 3});
            }).empty(),
            "w % patch != 0 must fail fast");
    require(!check::error_of([&] {
              model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), d1.get(), floats + 1u, floats, k_aug,
                                       k_afac, stream, -1.f, {h, w, 2});
            }).empty(),
            "video_floats > floats must fail fast");
    require(!check::error_of([&] {
              model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), d1.get(), vf - 1u, floats, k_aug, k_afac,
                                       stream, -1.f, {h, w, 2});
            }).empty(),
            "video_floats % (h*w) != 0 must fail fast");
    require(!check::error_of([&] {
              model::steps::mask_input(nullptr, dn.get(), dc.get(), dm.get(), d1.get(), vf, floats, k_aug, k_afac,
                                       stream, -1.f, {h, w, 2});
            }).empty(),
            "null x must fail fast");
    require(!check::error_of([&] {
              model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), nullptr, vf, floats, k_aug, k_afac,
                                       stream, -1.f, {h, w, 2});
            }).empty(),
            "null x_in must fail fast");
    require(!check::error_of([&] {
              model::steps::mask_input(dx.get(), dn.get(), nullptr, dm.get(), d1.get(), vf, floats, k_aug, k_afac,
                                       stream, -1.f, {h, w, 2});
            }).empty(),
            "null clean must fail fast");
    require(!check::error_of([&] {
              model::steps::mask_input(dx.get(), nullptr, dc.get(), dm.get(), d1.get(), vf, floats, k_aug, k_afac,
                                       stream, -1.f, {h, w, 2});
            }).empty(),
            "null noise when video_floats > 0 must fail fast");
    for (float bad : {nan_v, inf_v, -inf_v}) {
      require(!check::error_of([&] {
                model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), d1.get(), vf, floats, bad, k_afac,
                                         stream, -1.f, {h, w, 2});
              }).empty(),
              "non-finite aug must fail fast");
      require(!check::error_of([&] {
                model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), d1.get(), vf, floats, k_aug, bad,
                                         stream, -1.f, {h, w, 2});
              }).empty(),
              "non-finite audio_factor must fail fast");
      require(!check::error_of([&] {
                model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), d1.get(), vf, floats, k_aug, k_afac,
                                         stream, bad, {h, w, 2});
              }).empty(),
              "non-finite diff_threshold must fail fast");
    }
    require(!check::error_of([&] {
              model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), dm.get(), vf, floats, k_aug, k_afac,
                                       stream, -1.f, {h, w, 2});
            }).empty(),
            "x_in == mask overlap must fail fast");
    require(!check::error_of([&] {
              model::steps::mask_input(dx.get(), dn.get(), dc.get(), dm.get(), dm.get() + 1, vf, vf, k_aug, k_afac,
                                       stream, -1.f, {h, w, 2});
            }).empty(),
            "x_in == mask + 1 partial overlap must fail fast");

    d_audio.check_guards("d_audio");
    dx.check_guards("dx");
    dn.check_guards("dn");
    dc.check_guards("dc");
    dm.check_guards("dm");
    d1.check_guards("d1");
    d2.check_guards("d2");
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  vram.check_clean("mask_input_patch_pooling_oracle_and_guards");
  std::printf("  [PASS] mask_input patch pooling FP64 oracle (p=1,2,3,4) + in-place + graph parity + guards\n");
}

}  // namespace

int main() {
  return tela::test::l0::run_gpu("common_sampler_guidance", [] {
    test_velocity_to_x0_oracle_and_zero_bleed();
    test_guidance_fp64_oracles_and_channels_last();
    test_mask_input_patch_pooling_oracle_and_guards();
  });
}
