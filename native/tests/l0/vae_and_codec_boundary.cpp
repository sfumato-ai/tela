#include "common/l0_harness.h"
#include "common/quant_stress.h"
#include "core/bf16.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "gpu/profile.h"
#include "kernels/conv/conv3d_bf16.h"
#include "models/magi2/kernels/ops.h"
#include "models/wan_vae/kernels/ops.h"
#include "seppia_shim/gdn.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
using namespace tela::test::l0;
using check::error_of;
using check::require;

namespace wops = tela::wan_vae::ops;
namespace mops = tela::magi2::ops;
namespace sgd = seppia::kernels::gdn;

double silu_f64(double x) noexcept { return x / (1.0 + std::exp(-x)); }

double softplus_f64(double x) noexcept {
  if (x > 20.0) return x;
  if (x < -20.0) return std::exp(x);
  return std::log1p(std::exp(x));
}

double conv3d_ref_at(const std::vector<__nv_bfloat16>& x, const std::vector<__nv_bfloat16>& w,
                     const std::vector<float>& bias, int t_in, int h_in, int w_in, int c_in, int c_out, int kt,
                     bool near_up_2x, int to, int oh, int ow, int co) {
  double acc = bias.empty() ? 0.0 : static_cast<double>(bias[sz(co)]);
  const int h_lim = near_up_2x ? (h_in * 2) : h_in;
  const int w_lim = near_up_2x ? (w_in * 2) : w_in;
  const int pad_t = kt - 1;
  for (int dt = 0; dt < kt; ++dt) {
    const int st = to - pad_t + dt;
    if (st < 0 || st >= t_in) continue;
    const __nv_bfloat16* fptr = x.data() + sz(st, h_in * w_in * c_in);
    for (int kh = 0; kh < 3; ++kh) {
      const int ih = oh - 1 + kh;
      if (ih < 0 || ih >= h_lim) continue;
      const int ih_s = near_up_2x ? (ih >> 1) : ih;
      for (int kw = 0; kw < 3; ++kw) {
        const int iw = ow - 1 + kw;
        if (iw < 0 || iw >= w_lim) continue;
        const int iw_s = near_up_2x ? (iw >> 1) : iw;
        const std::size_t ib = (sz(ih_s, w_in) + sz(iw_s)) * sz(c_in);
        const std::size_t wb = (((sz(dt, c_out) + sz(co)) * 9u + sz(kh * 3 + kw)) * sz(c_in));
        for (int ci = 0; ci < c_in; ++ci) acc += to_f64(fptr[ib + sz(ci)]) * to_f64(w[wb + sz(ci)]);
      }
    }
  }
  return acc;
}

int run_conv3d_and_turbo_suite(bool fast, cudaStream_t stream, Rng& rng) {
  struct Shape3d {
    int t, h, w, ci, co, kt;
    bool near_up_2x;
    bool all_zero;
    bool wide;
  };
  const std::vector<Shape3d> cases = fast
                                         ? std::vector<Shape3d>{{1, 1, 1, 32, 32, 3, false, false, false},
                                                                {3, 13, 17, 32, 48, 3, false, false, true},
                                                                {1, 13, 17, 32, 32, 1, true, false, false},
                                                                {3, 1, 17, 32, 32, 3, false, true, false}}
                                         : std::vector<Shape3d>{{1, 1, 1, 32, 32, 3, false, false, false},
                                                                {1, 1, 17, 32, 32, 3, false, false, true},
                                                                {1, 13, 1, 32, 48, 3, false, false, false},
                                                                {3, 13, 17, 32, 48, 3, false, false, true},
                                                                {3, 13, 17, 32, 3, 3, false, false, false},
                                                                {1, 13, 17, 32, 32, 1, true, false, false},
                                                                {3, 1, 17, 32, 32, 3, false, true, false}};
  int cells = 0;
  for (std::size_t idx = 0; idx < cases.size(); ++idx) {
    const Shape3d& sc = cases[idx];
    require(conv::supports_bf16_3d(sc.ci, sc.co), "conv3d supports_bf16_3d");
    const int ho = sc.near_up_2x ? (sc.h * 2) : sc.h;
    const int wo = sc.near_up_2x ? (sc.w * 2) : sc.w;
    const std::size_t in_n = sz(sc.t * sc.h * sc.w, sc.ci);
    const std::size_t out_n = sz(sc.t * ho * wo, sc.co);

    std::vector<__nv_bfloat16> x_h(in_n);
    if (sc.all_zero) {
      std::memset(x_h.data(), 0, in_n * sizeof(__nv_bfloat16));
    } else if (sc.wide) {
      fill_wide_range(std::span<__nv_bfloat16>(x_h), 0x3D00ull + idx);
      for (__nv_bfloat16& v : x_h) v = __float2bfloat16_rn(__bfloat162float(v) * 1e-3f);
    } else {
      x_h = randn_bf16(rng, in_n, 0.5);
    }
    const auto w_h = randn_bf16(rng, sz(sc.kt * sc.co * 9, sc.ci), 0.15);
    std::vector<float> b_h(sz(sc.co), 0.0f);
    if (!sc.all_zero) {
      for (float& v : b_h) v = static_cast<float>(rng.uniform(-0.1, 0.1));
    }

    // Append poisoned non-finite tail behind x_h to prove zero OOB read bleed.
    const std::size_t tail = sz(sc.ci);
    std::vector<__nv_bfloat16> x_pad(in_n + tail, __float2bfloat16_rn(0.0f));
    std::vector<std::uint8_t> mask(in_n + tail, 0u);
    std::memcpy(x_pad.data(), x_h.data(), in_n * sizeof(__nv_bfloat16));
    std::memset(mask.data(), 1, in_n);
    fill_masked_nonfinite(std::span<__nv_bfloat16>(x_pad), std::span<const std::uint8_t>(mask));

    auto dx = DeviceArray<__nv_bfloat16>::guarded(x_pad.size());
    auto dw = DeviceArray<__nv_bfloat16>::guarded(w_h.size());
    auto db = DeviceArray<float>::guarded(b_h.size());
    auto dout = DeviceArray<__nv_bfloat16>::guarded(out_n);
    dx.upload(x_pad);
    dw.upload(w_h);
    db.upload(b_h);
    dout.poison_nan();

    conv::Conv3dParams p{};
    p.x = dx.get();
    p.weight = dw.get();
    p.bias = db.get();
    p.out = dout.get();
    p.frames = sc.t;
    p.frames_in = sc.t;
    p.h_in = sc.h;
    p.w_in = sc.w;
    p.h_out = ho;
    p.w_out = wo;
    p.c_in = sc.ci;
    p.c_out = sc.co;
    p.kt = sc.kt;
    p.stride = 1;
    p.pad_top = 1;
    p.pad_left = 1;
    p.nearest_up_2x = sc.near_up_2x;

    conv::conv3d_bf16(p, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    dout.check_guards("conv3d out");
    const auto got = dout.download();

    double num = 0.0, den = 0.0;
    for (int to = 0; to < sc.t; ++to) {
      for (int oh = 0; oh < ho; ++oh) {
        if (ho > 8 && oh > 1 && oh < ho - 2 && (oh % 3 != 0)) continue;
        for (int ow = 0; ow < wo; ++ow) {
          if (wo > 8 && ow > 1 && ow < wo - 2 && (ow % 4 != 0)) continue;
          for (int co = 0; co < sc.co; ++co) {
            const std::size_t oi = ((sz(to, ho) + sz(oh)) * sz(wo) + sz(ow)) * sz(sc.co) + sz(co);
            const double g = to_f64(got[oi]);
            const double rv = conv3d_ref_at(x_h, w_h, b_h, sc.t, sc.h, sc.w, sc.ci, sc.co, sc.kt, sc.near_up_2x, to,
                                            oh, ow, co);
            require(std::isfinite(g), "conv3d non-finite output");
            if (sc.all_zero) require(std::fabs(g) <= 1e-6, "conv3d all-zero must produce 0");
            num += (g - rv) * (g - rv);
            den += rv * rv;
          }
        }
      }
    }
    const double rl2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    require(rl2 <= 2.5e-2, "conv3d rel_l2=" + std::to_string(rl2));
    ++cells;
  }

  // Turbo-VAED RGB f32_tchw_to_u8_thwc odd/prime shapes + overlap fail-fast + graph rebind.
  for (const auto [f, h, w] : {std::array{1, 1, 1}, std::array{3, 13, 17}}) {
    const std::size_t n = sz(f * 3, h * w);
    std::vector<float> src(n);
    fill_wide_range(std::span<float>(src), 0x7000ull + sz(f * h * w));
    for (float& v : src) v = std::clamp(v * 2e-4f, -1.5f, 1.5f);
    auto d_src = DeviceArray<float>::guarded(n);
    auto d_dst = DeviceArray<std::uint8_t>::guarded(n);
    d_src.upload(src);
    mops::f32_tchw_to_u8_thwc(d_src.get(), d_dst.get(), f, h, w, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    d_dst.check_guards("turbo u8");
    const auto got = d_dst.download();
    for (int t = 0; t < f; ++t) {
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          for (int c = 0; c < 3; ++c) {
            const float s = src[((sz(t, 3) + sz(c)) * sz(h) + sz(y)) * sz(w) + sz(x)];
            const float cl = std::clamp(s * 0.5f + 0.5f, 0.0f, 1.0f);
            const int ref_u8 = static_cast<int>(std::lrintf(cl * 255.0f));
            const int g_u8 = got[((sz(t, h) + sz(y)) * sz(w) + sz(x)) * 3u + sz(c)];
            require(std::abs(g_u8 - ref_u8) <= 1, "f32_tchw_to_u8_thwc mismatch");
          }
        }
      }
    }
    ++cells;
  }

  // Overlap / bad-dim fail-fast guards.
  {
    require(!conv::supports_bf16_3d(13, 32), "unaligned c_in=13 must be rejected by supports_bf16_3d");
    auto buf = DeviceArray<float>::guarded(256);
    require(!error_of([&] {
               mops::f32_tchw_to_u8_thwc(buf.get(), reinterpret_cast<std::uint8_t*>(buf.get()), 1, 4, 4, stream);
             }).empty(),
            "f32_tchw_to_u8_thwc overlapping src/dst must throw");
    require(!error_of([&] {
               mops::f32_tchw_to_u8_thwc(buf.get(), reinterpret_cast<std::uint8_t*>(buf.get() + 64), 1, -1, 4, stream);
             }).empty(),
            "f32_tchw_to_u8_thwc negative height must throw");
  }

  // conv3d_bf16 CUDA Graph rebind.
  {
    constexpr int t = 3, h = 13, w = 17, c = 32;
    const std::size_t n = sz(t * h * w, c);
    DeviceArray<__nv_bfloat16> xa(randn_bf16(rng, n, 0.5)), xb(randn_bf16(rng, n, 0.5));
    DeviceArray<__nv_bfloat16> wt(randn_bf16(rng, sz(3 * c * 9, c), 0.15));
    DeviceArray<float> bias(std::vector<float>(c, 0.05f));
    DeviceArray<__nv_bfloat16> oa(n), ob(n);
    check_graph_rebind(
        stream,
        [&](cudaStream_t st, bool use_b) {
          conv::Conv3dParams p{};
          p.x = use_b ? xb.get() : xa.get();
          p.weight = wt.get();
          p.bias = bias.get();
          p.out = use_b ? ob.get() : oa.get();
          p.frames = t;
          p.frames_in = t;
          p.h_in = h;
          p.w_in = w;
          p.h_out = h;
          p.w_out = w;
          p.c_in = c;
          p.c_out = c;
          p.kt = 3;
          p.stride = 1;
          p.pad_top = 1;
          p.pad_left = 1;
          conv::conv3d_bf16(p, st);
        },
        oa.get(), ob.get(), n, "conv3d_rebind");
    ++cells;
  }
  return cells;
}

int run_wan_vae_suite(bool fast, cudaStream_t stream, Rng& rng) {
  int cells = 0;
  const std::vector<std::array<int, 4>> shapes = fast
                                                     ? std::vector<std::array<int, 4>>{{1, 1, 1, 32}, {3, 13, 17, 64}}
                                                     : std::vector<std::array<int, 4>>{
                                                           {1, 1, 1, 32}, {1, 13, 1, 48}, {3, 1, 17, 32}, {3, 13, 17, 64}};

  for (std::size_t si = 0; si < shapes.size(); ++si) {
    const auto [t, h, w, c] = shapes[si];
    const int rows = t * h * w;
    const std::size_t n = sz(rows, c);
    std::vector<__nv_bfloat16> x_h(n);
    if (si == 0u) {
      std::memset(x_h.data(), 0, n * sizeof(__nv_bfloat16));
    } else if (si % 2u == 1u) {
      fill_wide_range(std::span<__nv_bfloat16>(x_h), 0x8A00ull + si);
      for (__nv_bfloat16& v : x_h) v = __float2bfloat16_rn(__bfloat162float(v) * 1e-3f);
    } else {
      x_h = randn_bf16(rng, n, 0.8);
      fill_zero_rows(std::span<__nv_bfloat16>(x_h), rows, c);
    }
    std::vector<float> gamma(sz(c));
    for (int i = 0; i < c; ++i) gamma[sz(i)] = 0.5f + 0.5f * static_cast<float>(i % 5) * 0.25f;

    auto dx = DeviceArray<__nv_bfloat16>::guarded(n);
    auto dg = DeviceArray<float>::guarded(sz(c));
    auto dy = DeviceArray<__nv_bfloat16>::guarded(n);
    auto dy2 = DeviceArray<__nv_bfloat16>::guarded(n);
    dx.upload(x_h);
    dg.upload(gamma);
    dy.poison_nan();
    dy2.poison_nan();

    wops::rms_norm_3d(dx.get(), dg.get(), dy.get(), rows, c, true, stream);
    wops::rms_norm_no_affine_3d(dx.get(), dy2.get(), rows, c, 1e-6f, wops::NormAct::silu, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    dy.check_guards("wan rms_norm_3d");
    dy2.check_guards("wan rms_norm_no_affine_3d");

    const auto got1 = dy.download();
    const auto got2 = dy2.download();
    double n1 = 0.0, d1 = 0.0, n2 = 0.0, d2 = 0.0;
    for (int r = 0; r < rows; ++r) {
      double ssq = 0.0;
      for (int j = 0; j < c; ++j) {
        const double v = to_f64(x_h[sz(r, c) + sz(j)]);
        ssq += v * v;
      }
      const double inv1 = 1.0 / std::sqrt(ssq / double(c) + 1e-12);
      const double inv2 = 1.0 / std::sqrt(ssq / double(c) + 1e-6);
      for (int j = 0; j < c; ++j) {
        const double v = to_f64(x_h[sz(r, c) + sz(j)]);
        const double ref1 = silu_f64(v * inv1 * double(gamma[sz(j)]));
        const double ref2 = silu_f64(v * inv2);
        const double g1 = to_f64(got1[sz(r, c) + sz(j)]);
        const double g2 = to_f64(got2[sz(r, c) + sz(j)]);
        require(std::isfinite(g1) && std::isfinite(g2), "wan_vae rms_norm non-finite");
        n1 += (g1 - ref1) * (g1 - ref1);
        d1 += ref1 * ref1;
        n2 += (g2 - ref2) * (g2 - ref2);
        d2 += ref2 * ref2;
      }
    }
    const double rl1 = d1 > 0.0 ? std::sqrt(n1 / d1) : std::sqrt(n1);
    const double rl2 = d2 > 0.0 ? std::sqrt(n2 / d2) : std::sqrt(n2);
    require(rl1 <= 2e-2 && rl2 <= 2e-2, "wan_vae rms_norm mismatch");
    ++cells;

    // nearest_up_2d on odd (T, H, W, C)
    auto dup = DeviceArray<__nv_bfloat16>::guarded(sz(t * (2 * h) * (2 * w), c));
    dup.poison_nan();
    wops::nearest_up_2d(dx.get(), dup.get(), t, h, w, c, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    dup.check_guards("wan nearest_up_2d");
    const auto gup = dup.download();
    for (int f = 0; f < t; ++f) {
      for (int y = 0; y < 2 * h; ++y) {
        for (int x = 0; x < 2 * w; ++x) {
          const std::size_t src_b = ((sz(f, h) + sz(y / 2)) * sz(w) + sz(x / 2)) * sz(c);
          const std::size_t dst_b = ((sz(f, 2 * h) + sz(y)) * sz(2 * w) + sz(x)) * sz(c);
          require(std::memcmp(gup.data() + dst_b, x_h.data() + src_b, sz(c) * sizeof(__nv_bfloat16)) == 0,
                  "wan nearest_up_2d bitwise mismatch");
        }
      }
    }
    ++cells;
  }

  // wan_vae CUDA Graph rebind
  {
    constexpr int rows = 3 * 13 * 17, c = 64;
    DeviceArray<__nv_bfloat16> xa(randn_bf16(rng, sz(rows, c), 0.7)), xb(randn_bf16(rng, sz(rows, c), 0.7));
    DeviceArray<float> gamma(std::vector<float>(c, 1.1f));
    DeviceArray<__nv_bfloat16> oa(sz(rows, c)), ob(sz(rows, c));
    check_graph_rebind(
        stream,
        [&](cudaStream_t st, bool use_b) {
          wops::rms_norm_3d(use_b ? xb.get() : xa.get(), gamma.get(), use_b ? ob.get() : oa.get(), rows, c, true, st);
        },
        oa.get(), ob.get(), sz(rows, c), "wan_rms_rebind");
    ++cells;
  }
  return cells;
}

int run_ear_vae_suite(bool fast, cudaStream_t stream, Rng& rng) {
  const std::vector<int> lens = fast ? std::vector<int>{1, 13, 65} : std::vector<int>{1, 7, 13, 17, 65};
  constexpr int k_dim = 64;
  constexpr int k_heads = 2;
  constexpr int k_hdim = 32;
  int cells = 0;

  for (std::size_t li = 0; li < lens.size(); ++li) {
    const int s = lens[li];
    const bool all_zero = (li == 0u);
    const bool wide = (li % 2u == 1u);

    // 1. ear_split_mean_norm_f32 with +/-Inf/NaN poisoned into ignored logvar half [k_dim..2*k_dim)
    {
      std::vector<float> raw(sz(s, 2 * k_dim), 0.0f);
      std::vector<std::uint8_t> mask(sz(s, 2 * k_dim), 0u);
      for (int t = 0; t < s; ++t) {
        std::memset(mask.data() + sz(t, 2 * k_dim), 1, k_dim);
        if (!all_zero) {
          if (wide) {
            fill_wide_range(std::span<float>(raw.data() + sz(t, 2 * k_dim), k_dim), 0xEA00ull + sz(t));
          } else {
            for (int c = 0; c < k_dim; ++c) raw[sz(t, 2 * k_dim) + sz(c)] = static_cast<float>(rng.normal());
          }
        }
      }
      fill_masked_nonfinite(std::span<float>(raw), std::span<const std::uint8_t>(mask));
      std::vector<float> mean(k_dim, 0.2f), std_dev(k_dim, 1.5f);

      auto d_raw = DeviceArray<float>::guarded(raw.size());
      auto d_m = DeviceArray<float>::guarded(k_dim);
      auto d_s = DeviceArray<float>::guarded(k_dim);
      auto d_out = DeviceArray<float>::guarded(sz(s, k_dim));
      d_raw.upload(raw);
      d_m.upload(mean);
      d_s.upload(std_dev);
      d_out.poison_nan();

      mops::ear_split_mean_norm_f32(d_raw.get(), d_m.get(), d_s.get(), d_out.get(), s, k_dim, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      d_out.check_guards("ear split");
      const auto got = d_out.download();
      for (int t = 0; t < s; ++t) {
        for (int c = 0; c < k_dim; ++c) {
          const double ref = (double(raw[sz(t, 2 * k_dim) + sz(c)]) - double(mean[sz(c)])) / double(std_dev[sz(c)]);
          const double g = double(got[sz(t, k_dim) + sz(c)]);
          require(std::isfinite(g) && std::fabs(g - ref) <= 1e-4 * std::fabs(ref) + 1e-5,
                  "ear_split_mean_norm_f32 mismatch");
        }
      }
      ++cells;
    }

    // 2. ear_rope32_attn_f32 on prime S + all-zero + FP64 RoPE32 attention oracle
    {
      std::vector<float> qkv(sz(s, 3 * k_heads * k_hdim), 0.0f);
      if (!all_zero) {
        for (float& v : qkv) v = static_cast<float>(rng.normal() * 0.5);
      }
      auto d_qkv = DeviceArray<float>::guarded(qkv.size());
      auto d_out = DeviceArray<float>::guarded(sz(s, k_heads * k_hdim));
      d_qkv.upload(qkv);
      d_out.poison_nan();
      mops::ear_rope32_attn_f32(d_qkv.get(), d_out.get(), s, k_heads, k_hdim, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      d_out.check_guards("ear rope32 attn");
      const auto got = d_out.download();

      constexpr int k_half = k_hdim / 2;
      const int dim = k_heads * k_hdim;
      const int stride = 3 * dim;
      const double scale = 1.0 / std::sqrt(static_cast<double>(k_hdim));
      std::array<double, k_half> inv_freq{};
      for (int b = 0; b < k_half; ++b) {
        inv_freq[sz(b)] = std::pow(10000.0, -static_cast<double>(2 * b) / static_cast<double>(k_hdim));
      }
      auto rot_rope32 = [&](const float* src, int pos) {
        std::array<double, k_hdim> r{};
        for (int b = 0; b < k_half; ++b) {
          const double ang = static_cast<double>(pos) * inv_freq[sz(b)];
          const double c = std::cos(ang), sn = std::sin(ang);
          const double x0 = static_cast<double>(src[b]), x1 = static_cast<double>(src[b + k_half]);
          r[sz(b)] = x0 * c - x1 * sn;
          r[sz(b + k_half)] = x1 * c + x0 * sn;
        }
        return r;
      };

      double num = 0.0, den = 0.0;
      std::vector<double> scores(sz(s));
      for (int h = 0; h < k_heads; ++h) {
        std::vector<std::array<double, k_hdim>> ks(sz(s));
        for (int t = 0; t < s; ++t) ks[sz(t)] = rot_rope32(qkv.data() + sz(t, stride) + sz(dim + h * k_hdim), t);
        for (int qr = 0; qr < s; ++qr) {
          const auto qv = rot_rope32(qkv.data() + sz(qr, stride) + sz(h * k_hdim), qr);
          double mx = -std::numeric_limits<double>::infinity();
          for (int t = 0; t < s; ++t) {
            double dot = 0.0;
            for (int d = 0; d < k_hdim; ++d) dot += qv[sz(d)] * ks[sz(t)][sz(d)];
            scores[sz(t)] = dot * scale;
            mx = std::max(mx, scores[sz(t)]);
          }
          double lsum = 0.0;
          for (int t = 0; t < s; ++t) {
            scores[sz(t)] = std::exp(scores[sz(t)] - mx);
            lsum += scores[sz(t)];
          }
          const double inv_l = (lsum > 0.0) ? (1.0 / lsum) : 0.0;
          for (int d = 0; d < k_hdim; ++d) {
            double acc = 0.0;
            for (int t = 0; t < s; ++t) {
              acc += scores[sz(t)] * static_cast<double>(qkv[sz(t, stride) + sz(2 * dim + h * k_hdim + d)]);
            }
            const double ref = acc * inv_l;
            const double g = static_cast<double>(got[sz(qr, dim) + sz(h * k_hdim + d)]);
            require(std::isfinite(g), "ear_rope32_attn_f32 non-finite");
            if (all_zero) require(std::fabs(g) <= 1e-6, "ear_rope32_attn_f32 all-zero must be 0");
            num += (g - ref) * (g - ref);
            den += ref * ref;
          }
        }
      }
      if (!all_zero) {
        const double rl2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
        require(rl2 <= 5e-3, "ear_rope32_attn_f32 FP64 oracle s=" + std::to_string(s) + " rel_l2=" + std::to_string(rl2));
      }
      ++cells;
    }
  }

  // EAR-VAE graph rebind + negative guard
  {
    constexpr int s = 17;
    std::vector<float> qa(sz(s, 3 * k_heads * k_hdim)), qb(sz(s, 3 * k_heads * k_hdim));
    for (float& v : qa) v = static_cast<float>(rng.normal() * 0.5);
    for (float& v : qb) v = static_cast<float>(rng.normal() * 0.5);
    DeviceArray<float> dqa(qa), dqb(qb), oa(sz(s, k_heads * k_hdim)), ob(sz(s, k_heads * k_hdim));
    check_graph_rebind(
        stream,
        [&](cudaStream_t st, bool use_b) {
          mops::ear_rope32_attn_f32(use_b ? dqb.get() : dqa.get(), use_b ? ob.get() : oa.get(), s, k_heads, k_hdim, st);
        },
        oa.get(), ob.get(), sz(s, k_heads * k_hdim), "ear_rope32_rebind");
    require(!error_of([&] { mops::ear_glu_silu_f32(nullptr, oa.get(), s, k_dim, stream); }).empty(),
            "ear_glu_silu_f32 null input must throw");
    ++cells;
  }
  return cells;
}

int run_gdn_suite(const gpu::Facts& facts, bool fast, cudaStream_t stream, Rng& rng) {
  constexpr int k_kh = 2, k_vh = 4, k_hd = 128, k_ck = 4;
  constexpr float k_eps = 1e-6f;
  const int key_dim = k_kh * k_hd;
  const int val_dim = k_vh * k_hd;
  const int qkv_dim = 2 * key_dim + val_dim;
  const sgd::Shape shape{.k_heads = k_kh,
                         .v_heads = k_vh,
                         .head_dim = k_hd,
                         .conv_k = k_ck,
                         .rms_eps = k_eps,
                         .head_map = sgd::HeadMap::tiled,
                         .persist_state_l2 = false,
                         .gate_act = sgd::GateAct::silu};

  const std::vector<int> lens = fast ? std::vector<int>{1, 13, 65} : std::vector<int>{1, 3, 13, 17, 65};
  int cells = 0;

  for (std::size_t li = 0; li < lens.size(); ++li) {
    const int tokens = lens[li];
    const bool all_zero = (li == 0u);
    const bool wide = (li == 1u);

    std::vector<__nv_bfloat16> qkv(sz(tokens, qkv_dim)), a(sz(tokens, k_vh)), b(sz(tokens, k_vh)),
        z(sz(tokens, val_dim));
    if (all_zero) {
      std::memset(qkv.data(), 0, qkv.size() * sizeof(__nv_bfloat16));
      std::memset(a.data(), 0, a.size() * sizeof(__nv_bfloat16));
      std::memset(b.data(), 0, b.size() * sizeof(__nv_bfloat16));
      std::memset(z.data(), 0, z.size() * sizeof(__nv_bfloat16));
    } else if (wide) {
      fill_wide_range(std::span<__nv_bfloat16>(qkv), 0x6D00ull + li);
      for (__nv_bfloat16& v : qkv) v = __float2bfloat16_rn(__bfloat162float(v) * 1e-4f);
      a = randn_bf16(rng, a.size(), 0.3);
      b = randn_bf16(rng, b.size(), 0.4);
      z = randn_bf16(rng, z.size(), 0.5);
    } else {
      qkv = randn_bf16(rng, qkv.size(), 0.35);
      a = randn_bf16(rng, a.size(), 0.35);
      b = randn_bf16(rng, b.size(), 0.45);
      z = randn_bf16(rng, z.size(), 0.6);
    }
    std::vector<float> conv_w(sz(qkv_dim, k_ck)), a_log(k_vh), dt_bias(k_vh), norm_w(k_hd);
    for (float& v : conv_w) v = static_cast<float>(rng.normal() * 0.25);
    for (float& v : a_log) v = static_cast<float>(rng.uniform(-2.5, -0.6));
    for (float& v : dt_bias) v = static_cast<float>(rng.normal() * 0.3);
    for (float& v : norm_w) v = static_cast<float>(rng.uniform(0.7, 1.3));

    // Poison trailing rows past `tokens` with +/-Inf/NaN to ensure zero OOB read bleed.
    std::vector<__nv_bfloat16> qkv_pad(sz(tokens + 2, qkv_dim), __float2bfloat16_rn(0.0f));
    std::vector<std::uint8_t> mask(qkv_pad.size(), 0u);
    std::memcpy(qkv_pad.data(), qkv.data(), qkv.size() * sizeof(__nv_bfloat16));
    std::memset(mask.data(), 1, qkv.size());
    fill_masked_nonfinite(std::span<__nv_bfloat16>(qkv_pad), std::span<const std::uint8_t>(mask));

    DeviceArray<__nv_bfloat16> d_qkv(qkv_pad), d_a(a), d_b(b), d_z(z);
    DeviceArray<float> d_cw(conv_w), d_al(a_log), d_dt(dt_bias), d_nw(norm_w);
    auto d_raw = DeviceArray<__nv_bfloat16>::guarded(sz(tokens, val_dim));
    auto d_out = DeviceArray<__nv_bfloat16>::guarded(sz(tokens, val_dim));
    const std::size_t ws_b = sgd::prefill_conv_workspace_bytes(shape, tokens);
    auto d_ws = DeviceArray<std::uint8_t>::guarded(ws_b);
    d_raw.poison_nan();
    d_out.poison_nan();

    const sgd::PrefillConvArgs pa{.qkv = d_qkv.get(),
                                  .qkv_stride = qkv_dim,
                                  .conv_w = d_cw.get(),
                                  .a = d_a.get(),
                                  .b = d_b.get(),
                                  .ba_stride = k_vh,
                                  .a_log = d_al.get(),
                                  .dt_bias = d_dt.get(),
                                  .a_is_neg_exp = false,
                                  .out = d_raw.get(),
                                  .tokens = tokens,
                                  .sms = facts.sms,
                                  .workspace = d_ws.get(),
                                  .workspace_bytes = ws_b};
    sgd::prefill_conv(shape, pa, stream);
    sgd::rms_norm_gated_sigmoid_strided(d_raw.get(), d_z.get(), val_dim, d_nw.get(), tokens, k_vh, k_hd, k_eps,
                                        d_out.get(), stream, sgd::GateAct::silu);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    d_raw.check_guards("gdn raw");
    d_out.check_guards("gdn out");
    d_ws.check_guards("gdn ws");

    // FP64 oracle for conv -> norm -> delta rule -> gated RMSNorm
    std::vector<double> conv_out(sz(tokens, qkv_dim), 0.0);
    for (int t = 0; t < tokens; ++t) {
      for (int ch = 0; ch < qkv_dim; ++ch) {
        double acc = 0.0;
        for (int k = 0; k < k_ck; ++k) {
          const int st = t - (k_ck - 1 - k);
          if (st >= 0) acc += double(conv_w[sz(ch, k_ck) + sz(k)]) * to_f64(qkv[sz(st, qkv_dim) + sz(ch)]);
        }
        conv_out[sz(t, qkv_dim) + sz(ch)] = silu_f64(acc);
      }
    }
    const double inv_sd = 1.0 / std::sqrt(double(k_hd));
    std::vector<double> qn(sz(tokens, key_dim), 0.0), kn(sz(tokens, key_dim), 0.0);
    for (int t = 0; t < tokens; ++t) {
      for (int hk = 0; hk < k_kh; ++hk) {
        double sq = 0.0, sk = 0.0;
        for (int d = 0; d < k_hd; ++d) {
          const double qv = conv_out[sz(t, qkv_dim) + sz(hk, k_hd) + sz(d)];
          const double kv = conv_out[sz(t, qkv_dim) + sz(key_dim) + sz(hk, k_hd) + sz(d)];
          sq += qv * qv;
          sk += kv * kv;
        }
        const double iq = (1.0 / std::sqrt(sq + double(k_eps))) * inv_sd;
        const double ik = 1.0 / std::sqrt(sk + double(k_eps));
        for (int d = 0; d < k_hd; ++d) {
          qn[sz(t, key_dim) + sz(hk, k_hd) + sz(d)] = conv_out[sz(t, qkv_dim) + sz(hk, k_hd) + sz(d)] * iq;
          kn[sz(t, key_dim) + sz(hk, k_hd) + sz(d)] =
              conv_out[sz(t, qkv_dim) + sz(key_dim) + sz(hk, k_hd) + sz(d)] * ik;
        }
      }
    }
    std::vector<double> ref_out(sz(tokens, val_dim), 0.0);
    for (int h = 0; h < k_vh; ++h) {
      const int hk = h % k_kh;
      std::vector<double> state(sz(k_hd, k_hd), 0.0);
      for (int t = 0; t < tokens; ++t) {
        const double decay = std::exp(-std::exp(double(a_log[sz(h)])) * softplus_f64(to_f64(a[sz(t, k_vh) + sz(h)]) + double(dt_bias[sz(h)])));
        const double beta = 1.0 / (1.0 + std::exp(-to_f64(b[sz(t, k_vh) + sz(h)])));
        const double* qh = qn.data() + sz(t, key_dim) + sz(hk, k_hd);
        const double* kh = kn.data() + sz(t, key_dim) + sz(hk, k_hd);
        const double* vh = conv_out.data() + sz(t, qkv_dim) + sz(2 * key_dim) + sz(h, k_hd);
        std::vector<double> raw_h(k_hd, 0.0);
        for (int vd = 0; vd < k_hd; ++vd) {
          double pred = 0.0;
          for (int kd = 0; kd < k_hd; ++kd) {
            state[sz(kd, k_hd) + sz(vd)] *= decay;
            pred += state[sz(kd, k_hd) + sz(vd)] * kh[kd];
          }
          const double delta = (vh[vd] - pred) * beta;
          double yv = 0.0;
          for (int kd = 0; kd < k_hd; ++kd) {
            state[sz(kd, k_hd) + sz(vd)] += kh[kd] * delta;
            yv += state[sz(kd, k_hd) + sz(vd)] * qh[kd];
          }
          raw_h[sz(vd)] = yv;
        }
        double ssq = 0.0;
        for (int d = 0; d < k_hd; ++d) ssq += raw_h[sz(d)] * raw_h[sz(d)];
        const double inv_rms = 1.0 / std::sqrt(ssq / double(k_hd) + double(k_eps));
        for (int d = 0; d < k_hd; ++d) {
          const double zv = to_f64(z[sz(t, val_dim) + sz(h, k_hd) + sz(d)]);
          ref_out[sz(t, val_dim) + sz(h, k_hd) + sz(d)] = raw_h[sz(d)] * inv_rms * double(norm_w[sz(d)]) * silu_f64(zv);
        }
      }
    }

    const auto got = d_out.download();
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double g = to_f64(got[i]);
      require(std::isfinite(g), "gdn non-finite output");
      if (all_zero) require(std::fabs(g) <= 1e-6, "gdn all-zero must produce 0");
      num += (g - ref_out[i]) * (g - ref_out[i]);
      den += ref_out[i] * ref_out[i];
    }
    const double rl2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
    require(rl2 <= 3e-2, "gdn t=" + std::to_string(tokens) + " rel_l2=" + std::to_string(rl2));
    ++cells;
  }

  // GDN CUDA Graph rebind
  {
    constexpr int tokens = 17;
    DeviceArray<__nv_bfloat16> qkva(randn_bf16(rng, sz(tokens, qkv_dim), 0.35)),
        qkvb(randn_bf16(rng, sz(tokens, qkv_dim), 0.35));
    DeviceArray<__nv_bfloat16> da(randn_bf16(rng, sz(tokens, k_vh), 0.35)), db(randn_bf16(rng, sz(tokens, k_vh), 0.4)),
        dz(randn_bf16(rng, sz(tokens, val_dim), 0.5));
    DeviceArray<float> dcw(std::vector<float>(sz(qkv_dim, k_ck), 0.1f)), dal(std::vector<float>(k_vh, -1.0f)),
        ddt(std::vector<float>(k_vh, 0.1f)), dnw(std::vector<float>(k_hd, 1.0f));
    DeviceArray<__nv_bfloat16> raw(sz(tokens, val_dim)), oa(sz(tokens, val_dim)), ob(sz(tokens, val_dim));
    const std::size_t ws_b = sgd::prefill_conv_workspace_bytes(shape, tokens);
    DeviceArray<std::uint8_t> dws(ws_b);
    check_graph_rebind(
        stream,
        [&](cudaStream_t st, bool use_b) {
          const sgd::PrefillConvArgs pa{.qkv = use_b ? qkvb.get() : qkva.get(),
                                        .qkv_stride = qkv_dim,
                                        .conv_w = dcw.get(),
                                        .a = da.get(),
                                        .b = db.get(),
                                        .ba_stride = k_vh,
                                        .a_log = dal.get(),
                                        .dt_bias = ddt.get(),
                                        .a_is_neg_exp = false,
                                        .out = raw.get(),
                                        .tokens = tokens,
                                        .sms = facts.sms,
                                        .workspace = dws.get(),
                                        .workspace_bytes = ws_b};
          sgd::prefill_conv(shape, pa, st);
          sgd::rms_norm_gated_sigmoid_strided(raw.get(), dz.get(), val_dim, dnw.get(), tokens, k_vh, k_hd, k_eps,
                                              use_b ? ob.get() : oa.get(), st, sgd::GateAct::silu);
        },
        oa.get(), ob.get(), sz(tokens, val_dim), "gdn_rebind");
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
  return test_gpu::run("vae_and_codec_boundary", [fast] {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const gpu::Facts facts = gpu::read(dev);
    const gpu::Stream stream = gpu::Stream::create(false);
    Rng rng{0x7AE2026ull};

    const int c_conv = run_conv3d_and_turbo_suite(fast, stream.get(), rng);
    const int c_wan = run_wan_vae_suite(fast, stream.get(), rng);
    const int c_ear = run_ear_vae_suite(fast, stream.get(), rng);
    const int c_gdn = run_gdn_suite(facts, fast, stream.get(), rng);
    std::printf("PASS vae_and_codec_boundary (fast=%d, sm_%d): %d conv3d/turbo + %d wan + %d ear + %d gdn cells\n",
                fast ? 1 : 0, facts.cc, c_conv, c_wan, c_ear, c_gdn);
  });
}
