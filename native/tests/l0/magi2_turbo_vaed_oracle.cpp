#include "common/l0_harness.h"

#include "core/admission.h"
#include "core/arena.h"
#include "core/bf16.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "kernels/conv/conv3d_bf16.h"
#include "models/magi2/turbo_vaed.h"
#include "models/wan_vae/kernels/ops.h"
#include "models/wan_vae/wan_vae.h"
#include "nn/ctx.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace tela::test;
using namespace tela::test::l0;
using namespace test_gpu;
using TestRng = tela::test::l0::Rng;

namespace fs = std::filesystem;
namespace wv = tela::wan_vae;

double silu_f64(double x) noexcept { return x / (1.0 + std::exp(-x)); }

double round_bf16(double x) noexcept {
  return static_cast<double>(tela::bf16::to_f32(tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(x))));
}

double rel_l2_f32(const std::vector<float>& got, const std::vector<double>& ref) {
  TELA_TEST_EQ(got.size(), ref.size());
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    TELA_TEST_CHECK(std::isfinite(got[i]));
    const double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

double max_abs_f32(const std::vector<float>& got, const std::vector<double>& ref) {
  TELA_TEST_EQ(got.size(), ref.size());
  double mx = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) mx = std::max(mx, std::abs(static_cast<double>(got[i]) - ref[i]));
  return mx;
}

std::size_t ledger_device_owned_bytes() {
  std::size_t total = 0;
  for (const auto& lim : tela::cuda::memory_ledger().snapshot().limits) {
    if (lim.resource.kind == tela::admission::ResourceKind::device) total += lim.account.owned_bytes;
  }
  return total;
}

std::vector<float> randn_bf16_f32(TestRng& rng, std::size_t n, double scale) {
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = static_cast<float>(round_bf16(rng.normal() * scale));
  }
  return out;
}

struct StoredF32 {
  std::string name;
  std::vector<std::int64_t> shape;
  std::vector<float> vals;
};

struct ConvRef {
  std::vector<float> w;
  std::vector<float> b;
  int co = 0, ci = 0, kt = 1, kh = 1, kw = 1;
};

struct ResRef {
  ConvRef c1, c2, sc;
  int in_c = 0, out_c = 0;
  bool relu1 = false;
  bool has_sc = false;
};

struct StageRef {
  bool has_conv_in = false;
  ResRef conv_in;
  bool has_up = false;
  bool temporal = false;
  ConvRef up_sp;
  ConvRef up_t;
  ResRef resnet;
  int out_c = 0;
};

std::vector<double> rms_norm_no_affine_f64(const std::vector<double>& x, int rows, int c, double eps, int act) {
  std::vector<double> y(x.size(), 0.0);
  for (int r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int i = 0; i < c; ++i) {
      const double v = x[std::size_t(r) * c + static_cast<std::size_t>(i)];
      ss += v * v;
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(c) + eps);
    for (int i = 0; i < c; ++i) {
      double v = x[std::size_t(r) * c + static_cast<std::size_t>(i)] * inv;
      if (act == 1) v = silu_f64(v);
      else if (act == 2) v = std::max(0.0, v);
      y[std::size_t(r) * c + static_cast<std::size_t>(i)] = v;
    }
  }
  return y;
}

std::vector<double> conv3d_sym_f64(const std::vector<double>& x, const ConvRef& cv, int t, int h, int w,
                                   bool zero_back_pad_mut = false, const std::vector<double>* residual = nullptr) {
  std::vector<double> y(std::size_t(t) * h * w * cv.co, 0.0);
  const int pt = cv.kt / 2;
  const int ph = cv.kh / 2;
  const int pw = cv.kw / 2;
  for (int to = 0; to < t; ++to) {
    for (int ho = 0; ho < h; ++ho) {
      for (int wo = 0; wo < w; ++wo) {
        const std::size_t base = ((std::size_t(to) * h + ho) * w + wo) * cv.co;
        double* dst = &y[base];
        for (int co = 0; co < cv.co; ++co) {
          dst[co] = static_cast<double>(cv.b[static_cast<std::size_t>(co)]) +
                    (residual ? (*residual)[base + static_cast<std::size_t>(co)] : 0.0);
        }
        for (int dt = 0; dt < cv.kt; ++dt) {
          const int raw_ti = to + dt - pt;
          if (zero_back_pad_mut && raw_ti >= t) continue;
          const int ti = std::clamp(raw_ti, 0, t - 1);
          for (int dh = 0; dh < cv.kh; ++dh) {
            const int hi = ho + dh - ph;
            if (hi < 0 || hi >= h) continue;
            for (int dw = 0; dw < cv.kw; ++dw) {
              const int wi = wo + dw - pw;
              if (wi < 0 || wi >= w) continue;
              const double* src = &x[((std::size_t(ti) * h + hi) * w + wi) * cv.ci];
              for (int co = 0; co < cv.co; ++co) {
                double acc = 0.0;
                for (int ci = 0; ci < cv.ci; ++ci) {
                  const std::size_t widx =
                      ((((std::size_t(co) * cv.ci + static_cast<std::size_t>(ci)) * cv.kt + dt) * cv.kh + dh) * cv.kw +
                       dw);
                  acc += src[ci] * static_cast<double>(cv.w[widx]);
                }
                dst[co] += acc;
              }
            }
          }
        }
      }
    }
  }
  return y;
}

std::vector<double> nearest_up_2d_f64(const std::vector<double>& x, int t, int h, int w, int c) {
  std::vector<double> y(std::size_t(t) * (2 * h) * (2 * w) * c, 0.0);
  for (int ti = 0; ti < t; ++ti) {
    for (int hi = 0; hi < 2 * h; ++hi) {
      for (int wi = 0; wi < 2 * w; ++wi) {
        const double* src = &x[((std::size_t(ti) * h + (hi / 2)) * w + (wi / 2)) * c];
        double* dst = &y[((std::size_t(ti) * (2 * h) + hi) * (2 * w) + wi) * c];
        std::memcpy(dst, src, std::size_t(c) * sizeof(double));
      }
    }
  }
  return y;
}

std::vector<double> res_block_f64(const std::vector<double>& x, const ResRef& rb, int t, int h, int w,
                                  bool drop_relu_mut, bool zero_back_pad_mut) {
  const int rows = t * h * w;
  const int act1 = (rb.relu1 && !drop_relu_mut) ? 2 : 1;
  auto h1 = rms_norm_no_affine_f64(x, rows, rb.in_c, 1e-8, act1);
  auto m = conv3d_sym_f64(h1, rb.c1, t, h, w, zero_back_pad_mut);
  auto h2 = rms_norm_no_affine_f64(m, rows, rb.out_c, 1e-8, 1);
  if (!rb.has_sc) {
    return conv3d_sym_f64(h2, rb.c2, t, h, w, zero_back_pad_mut, &x);
  }
  auto out = conv3d_sym_f64(h2, rb.c2, t, h, w, zero_back_pad_mut);
  auto s_norm = rms_norm_no_affine_f64(x, rows, rb.in_c, 1e-6, 0);
  return conv3d_sym_f64(s_norm, rb.sc, t, h, w, false, &out);
}

void test_primitives(const GpuContext& ctx) {
  TestRng rng(0x12345678ULL);
  for (int cols : {16, 32}) {
    for (int act_i = 0; act_i < 3; ++act_i) {
      const int rows = 208;
      auto hx_f = randn_bf16_f32(rng, std::size_t(rows) * cols, 1.0);
      std::vector<__nv_bfloat16> hx(hx_f.size());
      std::vector<double> xd(hx_f.size());
      for (std::size_t i = 0; i < hx_f.size(); ++i) {
        hx[i] = tela::bf16::from_f32<__nv_bfloat16>(hx_f[i]);
        xd[i] = hx_f[i];
      }
      auto dx = DeviceArray<__nv_bfloat16>::guarded(hx.size(), 4096);
      auto dy = DeviceArray<__nv_bfloat16>::guarded(hx.size(), 4096);
      dx.upload(hx);
      dy.poison_nan();
      const auto act = act_i == 0 ? wv::ops::NormAct::none
                                  : (act_i == 1 ? wv::ops::NormAct::silu : wv::ops::NormAct::relu);
      wv::ops::rms_norm_no_affine_3d(dx.get(), dy.get(), rows, cols, 1e-8f, act, ctx.stream.get());
      ctx.sync();
      const auto gy_b = dy.download();
      std::vector<float> gy(gy_b.size());
      for (std::size_t i = 0; i < gy_b.size(); ++i) gy[i] = tela::bf16::to_f32(gy_b[i]);
      const auto ref = rms_norm_no_affine_f64(xd, rows, cols, 1e-8, act_i);
      const double rl2 = rel_l2_f32(gy, ref);
      std::printf("prim rms_norm(cols=%d act=%d): rel_l2=%.6f max_abs=%.6f\n", cols, act_i, rl2,
                  max_abs_f32(gy, ref));
      dx.check_guards("prim_rms.x");
      dy.check_guards("prim_rms.y");
      TELA_TEST_CHECK(rl2 <= 3e-3);
    }
  }
  for (int c_in : {16, 32}) {
    const int c_out = c_in, t = 3, h = 13, w = 8;
    auto hx_f = randn_bf16_f32(rng, std::size_t(t) * h * w * c_in, 1.0);
    auto hr_f = randn_bf16_f32(rng, std::size_t(t) * h * w * c_out, 1.0);
    ConvRef cv{};
    cv.co = c_out;
    cv.ci = c_in;
    cv.kt = 3;
    cv.kh = 3;
    cv.kw = 3;
    cv.w = randn_bf16_f32(rng, std::size_t(c_out) * c_in * 27, 0.04);
    cv.b = randn_bf16_f32(rng, static_cast<std::size_t>(c_out), 0.02);
    std::vector<__nv_bfloat16> hx(hx_f.size()), hr(hr_f.size()), hw(cv.w.size());
    std::vector<double> xd(hx_f.size()), rd(hr_f.size());
    for (std::size_t i = 0; i < hx_f.size(); ++i) {
      hx[i] = tela::bf16::from_f32<__nv_bfloat16>(hx_f[i]);
      xd[i] = hx_f[i];
    }
    for (std::size_t i = 0; i < hr_f.size(); ++i) {
      hr[i] = tela::bf16::from_f32<__nv_bfloat16>(hr_f[i]);
      rd[i] = hr_f[i];
    }
    for (int dt = 0; dt < 3; ++dt)
      for (int co = 0; co < c_out; ++co)
        for (int dh = 0; dh < 3; ++dh)
          for (int dw = 0; dw < 3; ++dw)
            for (int ci = 0; ci < c_in; ++ci) {
              const std::size_t dr = ((std::size_t(dt) * c_out + co) * 9 + std::size_t(dh) * 3 + dw) * c_in + ci;
              const std::size_t si = (((std::size_t(co) * c_in + ci) * 3 + dt) * 3 + dh) * 3 + dw;
              hw[dr] = tela::bf16::from_f32<__nv_bfloat16>(cv.w[si]);
            }
    auto dx = DeviceArray<__nv_bfloat16>::guarded(hx.size(), 4096);
    auto dr = DeviceArray<__nv_bfloat16>::guarded(hr.size(), 4096);
    auto dw_d = DeviceArray<__nv_bfloat16>::guarded(hw.size(), 4096);
    auto db_d = DeviceArray<float>::guarded(cv.b.size(), 4096);
    auto dy = DeviceArray<__nv_bfloat16>::guarded(hr.size(), 4096);
    dx.upload(hx);
    dr.upload(hr);
    dw_d.upload(hw);
    db_d.upload(cv.b);
    dy.poison_nan();
    tela::conv::conv3d_bf16({.x = dx.get(),
                             .weight = dw_d.get(),
                             .bias = db_d.get(),
                             .residual = dr.get(),
                             .out = dy.get(),
                             .frames = t,
                             .c_len = 0,
                             .h_in = h,
                             .w_in = w,
                             .h_out = h,
                             .w_out = w,
                             .c_in = c_in,
                             .c_out = c_out,
                             .kt = 3,
                             .stride = 1,
                             .pad_top = 1,
                             .pad_left = 1,
                             .frames_in = t,
                             .replicate_first_frame = true,
                             .pad_t = 1,
                             .pad_t_back = 1,
                             .replicate_last_frame = true},
                            ctx.stream.get());
    ctx.sync();
    const auto gy_b = dy.download();
    std::vector<float> gy(gy_b.size());
    for (std::size_t i = 0; i < gy_b.size(); ++i) gy[i] = tela::bf16::to_f32(gy_b[i]);
    const auto ref = conv3d_sym_f64(xd, cv, t, h, w, false, &rd);
    const double rl2 = rel_l2_f32(gy, ref);
    std::printf("prim conv3d(c=%d t=%d h=%d w=%d): rel_l2=%.6f max_abs=%.6f\n", c_in, t, h, w, rl2,
                max_abs_f32(gy, ref));
    dx.check_guards("prim_c3d.x");
    dy.check_guards("prim_c3d.y");
    TELA_TEST_CHECK(rl2 <= 3e-3);
  }
  {
    const int c_in = 32, c_out = 32, t = 3, h = 13, w = 8;
    auto hx_f = randn_bf16_f32(rng, std::size_t(t) * h * w * c_in, 1.0);
    ConvRef cv{};
    cv.co = c_out;
    cv.ci = c_in;
    cv.kt = 1;
    cv.kh = 3;
    cv.kw = 3;
    cv.w = randn_bf16_f32(rng, std::size_t(c_out) * c_in * 9, 0.06);
    cv.b = randn_bf16_f32(rng, static_cast<std::size_t>(c_out), 0.02);
    std::vector<__nv_bfloat16> hx(hx_f.size()), hw(cv.w.size());
    std::vector<double> xd(hx_f.size());
    for (std::size_t i = 0; i < hx_f.size(); ++i) {
      hx[i] = tela::bf16::from_f32<__nv_bfloat16>(hx_f[i]);
      xd[i] = hx_f[i];
    }
    for (int co = 0; co < c_out; ++co)
      for (int dh = 0; dh < 3; ++dh)
        for (int dw = 0; dw < 3; ++dw)
          for (int ci = 0; ci < c_in; ++ci) {
            const std::size_t dr = (std::size_t(co) * 9 + std::size_t(dh) * 3 + dw) * c_in + ci;
            const std::size_t si = ((std::size_t(co) * c_in + ci) * 3 + dh) * 3 + dw;
            hw[dr] = tela::bf16::from_f32<__nv_bfloat16>(cv.w[si]);
          }
    auto dx = DeviceArray<__nv_bfloat16>::guarded(hx.size(), 4096);
    auto dw_d = DeviceArray<__nv_bfloat16>::guarded(hw.size(), 4096);
    auto db_d = DeviceArray<float>::guarded(cv.b.size(), 4096);
    auto dy = DeviceArray<__nv_bfloat16>::guarded(std::size_t(t) * (2 * h) * (2 * w) * c_out, 4096);
    dx.upload(hx);
    dw_d.upload(hw);
    db_d.upload(cv.b);
    dy.poison_nan();
    tela::conv::conv3d_bf16({.x = dx.get(),
                             .weight = dw_d.get(),
                             .bias = db_d.get(),
                             .out = dy.get(),
                             .frames = t,
                             .h_in = h,
                             .w_in = w,
                             .h_out = h * 2,
                             .w_out = w * 2,
                             .c_in = c_in,
                             .c_out = c_out,
                             .kt = 1,
                             .stride = 1,
                             .pad_top = 1,
                             .pad_left = 1,
                             .nearest_up_2x = true},
                            ctx.stream.get());
    ctx.sync();
    const auto gy_b = dy.download();
    std::vector<float> gy(gy_b.size());
    for (std::size_t i = 0; i < gy_b.size(); ++i) gy[i] = tela::bf16::to_f32(gy_b[i]);
    const auto up2 = nearest_up_2d_f64(xd, t, h, w, c_in);
    const auto ref = conv3d_sym_f64(up2, cv, t, h * 2, w * 2, false);
    const double rl2 = rel_l2_f32(gy, ref);
    std::printf("prim nearest_up_2x(c=32 t=3 h=13 w=8): rel_l2=%.6f max_abs=%.6f\n", rl2, max_abs_f32(gy, ref));
    dx.check_guards("prim_up2.x");
    dy.check_guards("prim_up2.y");
    TELA_TEST_CHECK(rl2 <= 3e-3);
  }
}

void test_turbo_vaed_oracle(const GpuContext& ctx) {
  test_primitives(ctx);
  TestRng rng(0x705B0FADULL);
  constexpr int z_dim = wv::k_default_z_dim;
  constexpr int first_chunk = 2;
  constexpr int step_size = 2;
  const std::array<int, 4> up_c = {16, 16, 16, 16};
  const std::array<bool, 4> has_cin = {false, false, false, false};
  const std::array<bool, 4> has_up = {true, true, true, false};
  const std::array<bool, 4> has_t = {true, true, false, false};

  TempDir tmp("tela_turbo_vaed_mini");
  std::vector<StoredF32> store;
  auto make_conv = [&](const std::string& pfx, int co, int ci, int kt, int kh, int kw, bool is_3d, double sc,
                       double smooth_diag = 0.0) {
    ConvRef cv{};
    cv.co = co;
    cv.ci = ci;
    cv.kt = kt;
    cv.kh = kh;
    cv.kw = kw;
    cv.w = randn_bf16_f32(rng, std::size_t(co) * ci * kt * kh * kw, sc);
    if (smooth_diag != 0.0) {
      const double per_tap = smooth_diag / static_cast<double>(kt * kh * kw);
      for (int i = 0; i < co; ++i) {
        const int j = i % ci;
        for (int dt = 0; dt < kt; ++dt) {
          for (int dh = 0; dh < kh; ++dh) {
            for (int dw = 0; dw < kw; ++dw) {
              const std::size_t idx = ((((std::size_t(i) * ci + j) * kt + dt) * kh + dh) * kw + dw);
              cv.w[idx] = static_cast<float>(round_bf16(cv.w[idx] + per_tap));
            }
          }
        }
      }
    }
    cv.b = randn_bf16_f32(rng, static_cast<std::size_t>(co), 0.02);
    const std::vector<std::int64_t> sh =
        is_3d ? std::vector<std::int64_t>{co, ci, kt, kh, kw} : std::vector<std::int64_t>{co, ci, kh, kw};
    store.push_back({pfx + ".weight", sh, cv.w});
    store.push_back({pfx + ".bias", {co}, cv.b});
    return cv;
  };
  auto make_res = [&](const std::string& pfx, int ic, int oc, bool relu1) {
    ResRef rb{};
    rb.in_c = ic;
    rb.out_c = oc;
    rb.relu1 = relu1;
    rb.has_sc = (ic != oc);
    rb.c1 = make_conv(pfx + ".conv1.conv", oc, ic, 3, 3, 3, true, 0.025, 0.5);
    rb.c2 = make_conv(pfx + ".conv2.conv", oc, oc, 3, 3, 3, true, 0.012, 0.25);
    if (rb.has_sc) rb.sc = make_conv(pfx + ".conv_shortcut.conv", oc, ic, 1, 1, 1, true, 0.08, 0.6);
    return rb;
  };

  // Exercise conv_shortcut too by using 32 -> 16 on stage 1!
  const std::array<int, 4> stage_out = {32, 16, 16, 16};
  const std::array<bool, 4> stage_cin = {false, true, false, false};
  (void)up_c;
  (void)has_cin;

  const ConvRef conv_in = make_conv("decoder.conv_in.conv", stage_out[0], z_dim, 3, 3, 3, true, 0.025, 0.6);
  const ResRef mid0 = make_res("decoder.mid_block.resnets.0", stage_out[0], stage_out[0], false);

  std::array<StageRef, 4> stages{};
  int prev_c = stage_out[0];
  for (int s = 0; s < 4; ++s) {
    const std::string sp = "decoder.up_blocks." + std::to_string(s) + ".";
    StageRef& stg = stages[static_cast<std::size_t>(s)];
    stg.out_c = stage_out[static_cast<std::size_t>(s)];
    stg.has_conv_in = stage_cin[static_cast<std::size_t>(s)];
    stg.has_up = has_up[static_cast<std::size_t>(s)];
    stg.temporal = has_t[static_cast<std::size_t>(s)];
    if (stg.has_conv_in) stg.conv_in = make_res(sp + "conv_in", prev_c, stg.out_c, false);
    if (stg.has_up) {
      stg.up_sp = make_conv(sp + "upsamplers.0.resample.1", stg.out_c, stg.out_c, 1, 3, 3, false, 0.015, 0.7);
      if (stg.temporal) {
        stg.up_t = make_conv(sp + "upsamplers.0.time_conv.conv", stg.out_c * 2, stg.out_c, 3, 1, 1, true, 0.025, 0.6);
      }
    }
    stg.resnet = make_res(sp + "resnets.0", stg.out_c, stg.out_c, stg.has_up);
    prev_c = stg.out_c;
  }
  const ConvRef conv_out = make_conv("decoder.conv_out.conv", 12, prev_c, 3, 3, 3, true, 0.025, 0.6);

  std::vector<std::pair<std::string, tela::TensorView>> views;
  views.reserve(store.size());
  for (const StoredF32& t : store) {
    views.push_back({t.name, tela::TensorView{tela::Dtype::f32, t.shape,
                                              reinterpret_cast<const std::byte*>(t.vals.data()),
                                              t.vals.size() * sizeof(float), 0}});
  }
  const fs::path ckpt_path = tmp.dir / "model.safetensors";
  tela::write_safetensors(ckpt_path, views);
  {
    nlohmann::json cfg_j = {
        {"decoder_causal", false},
        {"first_chunk_size", first_chunk},
        {"step_size", step_size},
        {"resnet_norm_eps", 1e-6},
        {"use_unpatchify", true},
    };
    std::ofstream f(tmp.dir / "config.json");
    f << cfg_j.dump(2);
  }

  auto decode_chunk_f64 = [&](const std::vector<double>& z_thwc, int t_chunk, int lat_h, int lat_w, bool is_first,
                              bool drop_relu_mut, bool zero_back_pad_mut) {
    int t = t_chunk, h = lat_h, w = lat_w;
    auto x = conv3d_sym_f64(z_thwc, conv_in, t, h, w, zero_back_pad_mut);
    x = res_block_f64(x, mid0, t, h, w, drop_relu_mut, zero_back_pad_mut);
    for (int s = 0; s < 4; ++s) {
      const StageRef& stg = stages[static_cast<std::size_t>(s)];
      if (stg.has_conv_in) x = res_block_f64(x, stg.conv_in, t, h, w, drop_relu_mut, zero_back_pad_mut);
      if (stg.has_up) {
        if (stg.temporal) {
          auto tu = conv3d_sym_f64(x, stg.up_t, t, h, w, zero_back_pad_mut);
          const int c = stg.out_c;
          const int t2 = t * 2;
          const int t_start = is_first ? 1 : 0;
          const int new_t = t2 - t_start;
          std::vector<double> inter(std::size_t(new_t) * h * w * c, 0.0);
          for (int to = t_start; to < t2; ++to) {
            const int ti = to / 2;
            const int half = to & 1;
            for (int p = 0; p < h * w; ++p) {
              for (int ch = 0; ch < c; ++ch) {
                inter[(std::size_t(to - t_start) * h * w + p) * c + ch] =
                    tu[(std::size_t(ti) * h * w + p) * (2 * c) + half * c + ch];
              }
            }
          }
          x = std::move(inter);
          t = new_t;
        }
        auto up2 = nearest_up_2d_f64(x, t, h, w, stg.out_c);
        h *= 2;
        w *= 2;
        x = conv3d_sym_f64(up2, stg.up_sp, t, h, w, false);
      }
      x = res_block_f64(x, stg.resnet, t, h, w, drop_relu_mut, zero_back_pad_mut);
    }
    x = rms_norm_no_affine_f64(x, t * h * w, prev_c, 1e-8, 1);
    return conv3d_sym_f64(x, conv_out, t, h, w, zero_back_pad_mut);
  };

  auto decode_full_f64 = [&](const std::vector<float>& lat_cthw, int lat_t, int lat_h, int lat_w, bool drop_relu_mut,
                             bool zero_back_pad_mut) {
    const int ov = 4;
    int pad = 0;
    if (lat_t < first_chunk) pad = first_chunk - lat_t;
    else if ((lat_t - first_chunk) % step_size != 0) pad = step_size - ((lat_t - first_chunk) % step_size);
    const int t_pad = lat_t + pad;
    const int full_h = lat_h * 16;
    const int full_w = lat_w * 16;
    const int ph = full_h / 2;
    const int pw = full_w / 2;
    const int out_frames = 1 + (lat_t - 1) * ov;

    auto extract_z = [&](int z_start, int z_len) {
      std::vector<double> z(std::size_t(z_len) * lat_h * lat_w * z_dim, 0.0);
      for (int k = 0; k < z_len; ++k) {
        const int ti = std::min(z_start + k, lat_t - 1);
        for (int hi = 0; hi < lat_h; ++hi) {
          for (int wi = 0; wi < lat_w; ++wi) {
            for (int c = 0; c < z_dim; ++c) {
              const std::size_t src = ((std::size_t(c) * lat_t + ti) * lat_h + hi) * lat_w + wi;
              const double v = static_cast<double>(lat_cthw[src]) *
                                   static_cast<double>(wv::k_latent_std[static_cast<std::size_t>(c)]) +
                               static_cast<double>(wv::k_latent_mean[static_cast<std::size_t>(c)]);
              z[((std::size_t(k) * lat_h + hi) * lat_w + wi) * z_dim + c] = v;
            }
          }
        }
      }
      return z;
    };

    std::vector<double> patch_all(std::size_t(out_frames) * ph * pw * 12u, 0.0);
    auto copy_patch = [&](const std::vector<double>& chunk_patch, int trim_front, int keep, int out_off) {
      const std::size_t fe = std::size_t(ph) * pw * 12u;
      std::memcpy(patch_all.data() + std::size_t(out_off) * fe, chunk_patch.data() + std::size_t(trim_front) * fe,
                  std::size_t(keep) * fe * sizeof(double));
    };

    if (t_pad == first_chunk) {
      auto cp = decode_chunk_f64(extract_z(0, first_chunk), first_chunk, lat_h, lat_w, true, drop_relu_mut,
                                 zero_back_pad_mut);
      copy_patch(cp, 0, out_frames, 0);
    } else {
      int out_off = 0;
      const int c0_keep = 1 + (first_chunk - 1) * ov;
      auto cp0 = decode_chunk_f64(extract_z(0, first_chunk + 1), first_chunk + 1, lat_h, lat_w, true, drop_relu_mut,
                                  zero_back_pad_mut);
      copy_patch(cp0, 0, c0_keep, out_off);
      out_off += c0_keep;
      for (int i = first_chunk; i < t_pad; i += step_size) {
        const bool is_last = (i + step_size == t_pad);
        const int left = i - 1;
        const int right = is_last ? (i + step_size) : (i + step_size + 1);
        const int z_len = right - left;
        const int keep = z_len * ov - ov - (is_last ? pad * ov : ov);
        auto cpi = decode_chunk_f64(extract_z(left, z_len), z_len, lat_h, lat_w, false, drop_relu_mut,
                                    zero_back_pad_mut);
        copy_patch(cpi, ov, keep, out_off);
        out_off += keep;
      }
    }

    std::vector<double> rgb(std::size_t(out_frames) * 3u * full_h * full_w, 0.0);
    for (int f = 0; f < out_frames; ++f) {
      for (int c = 0; c < 3; ++c) {
        for (int dy = 0; dy < full_h; ++dy) {
          for (int dx = 0; dx < full_w; ++dx) {
            const int in_c = (c << 2) | ((dx & 1) << 1) | (dy & 1);
            const std::size_t src = ((std::size_t(f) * ph + (dy >> 1)) * pw + (dx >> 1)) * 12u + in_c;
            const std::size_t dst = ((std::size_t(f) * 3u + c) * full_h + dy) * full_w + dx;
            rgb[dst] = patch_all[src];
          }
        }
      }
    }
    return rgb;
  };

  const std::size_t owned0 = ledger_device_owned_bytes();
  {
    auto vae = tela::magi2::TurboVAED::load(ckpt_path, ctx.stream.get());
    TELA_TEST_CHECK(vae->is_loaded());
    TELA_TEST_EQ(vae->config().first_chunk_size, first_chunk);
    TELA_TEST_EQ(vae->config().step_size, step_size);

    struct ShapeCase {
      int t, h, w, tile_px;
      bool run_f64;
    };
    const std::array<ShapeCase, 4> cases = {{
        {1, 8, 8, 0, true},
        {2, 13, 8, 0, true},
        {5, 8, 8, 0, true},
        {2, 16, 16, 160, false},
    }};

    for (const ShapeCase& sc : cases) {
      const int out_t = tela::magi2::TurboVAED::output_frames(sc.t);
      const int full_h = sc.h * 16;
      const int full_w = sc.w * 16;
      std::vector<float> h_lat(std::size_t(z_dim) * sc.t * sc.h * sc.w);
      for (int c = 0; c < z_dim; ++c) {
        for (int ti = 0; ti < sc.t; ++ti) {
          for (int hi = 0; hi < sc.h; ++hi) {
            for (int wi = 0; wi < sc.w; ++wi) {
              const double v = 0.8 * std::sin(0.5 * hi + 0.3 * c + 0.7 * ti) +
                               0.6 * std::cos(0.4 * wi - 0.2 * c + 0.5 * ti) + 0.25 * rng.normal();
              h_lat[((std::size_t(c) * sc.t + ti) * sc.h + hi) * sc.w + wi] = static_cast<float>(round_bf16(v));
            }
          }
        }
      }

      tela::Arena scratch;
      scratch.resize(vae->scratch_bytes(sc.t, sc.h, sc.w, sc.tile_px));
      auto d_lat = DeviceArray<float>::guarded(h_lat.size(), 4096);
      auto d_rgb = DeviceArray<float>::guarded(std::size_t(out_t) * 3u * full_h * full_w, 4096);
      d_lat.upload(h_lat);
      d_rgb.poison_nan();

      auto c = tela::nn::Ctx::over(scratch.at(0), scratch.capacity(), ctx.stream.get());
      vae->decode(c, d_lat.get(), sc.t, sc.h, sc.w, d_rgb.get(), ctx.stream.get(), sc.tile_px);
      ctx.sync();
      d_lat.check_guards("turbo.lat");
      d_rgb.check_guards("turbo.rgb");
      const auto g_rgb = d_rgb.download();

      if (sc.run_f64) {
        const auto ref = decode_full_f64(h_lat, sc.t, sc.h, sc.w, false, false);
        const double rl2 = rel_l2_f32(g_rgb, ref);
        const double mabs = max_abs_f32(g_rgb, ref);
        std::printf("turbo_vaed(T=%d H=%d W=%d -> [%d,3,%d,%d]): rel_l2=%.5f max_abs=%.5f\n", sc.t, sc.h, sc.w, out_t,
                    full_h, full_w, rl2, mabs);
        TELA_TEST_CHECK(rl2 <= 5e-3);
        TELA_TEST_CHECK(mabs <= 3e-2);

        if (sc.t == 2 && sc.h == 13) {
          const double mut_relu = rel_l2_f32(g_rgb, decode_full_f64(h_lat, sc.t, sc.h, sc.w, true, false));
          const double mut_pad = rel_l2_f32(g_rgb, decode_full_f64(h_lat, sc.t, sc.h, sc.w, false, true));
          std::printf("mutations: drop_relu=%.4f drop_back_replicate=%.4f (expect > 0.05)\n", mut_relu, mut_pad);
          TELA_TEST_CHECK(mut_relu > 0.05);
          TELA_TEST_CHECK(mut_pad > 0.05);
        }
      } else {
        // Verify tiled decode matches untiled decode cleanly and has zero NaN/Inf.
        tela::Arena scratch_u;
        scratch_u.resize(vae->scratch_bytes(sc.t, sc.h, sc.w, 0));
        auto d_rgbu = DeviceArray<float>::guarded(std::size_t(out_t) * 3u * full_h * full_w, 4096);
        d_rgbu.poison_nan();
        auto cu = tela::nn::Ctx::over(scratch_u.at(0), scratch_u.capacity(), ctx.stream.get());
        vae->decode(cu, d_lat.get(), sc.t, sc.h, sc.w, d_rgbu.get(), ctx.stream.get(), 0);
        ctx.sync();
        const auto g_rgbu = d_rgbu.download();
        std::vector<double> ref_u(g_rgbu.size());
        for (std::size_t i = 0; i < g_rgbu.size(); ++i) ref_u[i] = static_cast<double>(g_rgbu[i]);
        const double tiled_err = rel_l2_f32(g_rgb, ref_u);
        std::printf("turbo_vaed tiled(T=%d H=%d W=%d tile=%d): vs_untiled rel_l2=%.5f\n", sc.t, sc.h, sc.w, sc.tile_px,
                    tiled_err);
        TELA_TEST_CHECK(tiled_err <= 0.12);
      }

      if (sc.t == 1 && sc.h == 8) {
        verify_graph_capture_parity(
            ctx.stream.get(),
            [&] {
              auto cg = tela::nn::Ctx::over(scratch.at(0), scratch.capacity(), ctx.stream.get());
              vae->decode(cg, d_lat.get(), sc.t, sc.h, sc.w, d_rgb.get(), ctx.stream.get(), 0);
            },
            d_rgb, [] {});
      }
    }

    vae->free_vram(ctx.stream.get());
    TELA_TEST_CHECK(!vae->is_loaded());
    TELA_TEST_EQ(vae->vram_bytes(), 0u);
  }
  TELA_TEST_EQ(ledger_device_owned_bytes(), owned0);

  // Warm VRAM eviction cycle (delta_free_vram == 0).
  VramScope vram;
  std::size_t free0 = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total_vram));
  {
    auto vae = tela::magi2::TurboVAED::load(ckpt_path, ctx.stream.get());
    tela::Arena scratch;
    scratch.resize(vae->scratch_bytes(1, 8, 8, 0));
    auto d_lat = DeviceArray<float>::guarded(std::size_t(z_dim) * 8u * 8u, 4096);
    auto d_rgb = DeviceArray<float>::guarded(3u * 128u * 128u, 4096);
    d_lat.upload(std::vector<float>(std::size_t(z_dim) * 8u * 8u, 0.05f));
    auto c = tela::nn::Ctx::over(scratch.at(0), scratch.capacity(), ctx.stream.get());
    vae->decode(c, d_lat.get(), 1, 8, 8, d_rgb.get(), ctx.stream.get(), 0);
    ctx.sync();
    vae->free_vram(ctx.stream.get());
  }
  std::size_t free1 = 0;
  CUDA_CHECK(cudaMemGetInfo(&free1, &total_vram));
  vram.check_clean("turbo_vaed_eviction");
  TELA_TEST_EQ(free1, free0);
  TELA_TEST_EQ(ledger_device_owned_bytes(), owned0);
  tela::cuda::memory_ledger().verify();
  TELA_TEST_CHECK(tela::cuda::memory_ledger().snapshot().healthy);
  std::printf("turbo_vaed eviction: delta_free_vram=0 bytes, ledger verified & healthy!\n");
}

}  // namespace

int main() {
  return run_gpu("magi2_turbo_vaed_oracle", [] {
    GpuContext ctx;
    test_turbo_vaed_oracle(ctx);
  });
}
