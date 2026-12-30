#include "common/l0_harness.h"

#include "core/admission.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/kernels/ops.h"
#include "nn/ctx.h"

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

double silu_f64(double x) noexcept { return x / (1.0 + std::exp(-x)); }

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

std::size_t ledger_device_owned_bytes() {
  std::size_t total = 0;
  for (const auto& lim : tela::cuda::memory_ledger().snapshot().limits) {
    if (lim.resource.kind == tela::admission::ResourceKind::device) total += lim.account.owned_bytes;
  }
  return total;
}

std::vector<float> randn_f32(TestRng& rng, std::size_t n, double scale) {
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<float>(rng.normal() * scale);
  return out;
}

struct StoredF32 {
  std::string name;
  std::vector<std::int64_t> shape;
  std::vector<float> vals;
};

void write_f32_safetensors(const fs::path& path, const std::vector<StoredF32>& tensors) {
  std::vector<std::pair<std::string, tela::TensorView>> views;
  views.reserve(tensors.size());
  for (const StoredF32& t : tensors) {
    views.push_back({t.name, tela::TensorView{tela::Dtype::f32, t.shape,
                                              reinterpret_cast<const std::byte*>(t.vals.data()),
                                              t.vals.size() * sizeof(float), 0}});
  }
  tela::write_safetensors(path, views);
}

std::vector<double> fold_wn_f64(const std::vector<float>& g, const std::vector<float>& v, int d0, int d1, int k) {
  std::vector<double> out(v.size(), 0.0);
  const std::size_t inner = std::size_t(d1) * std::size_t(k);
  for (int i = 0; i < d0; ++i) {
    double nsq = 0.0;
    for (std::size_t j = 0; j < inner; ++j) {
      const double x = static_cast<double>(v[std::size_t(i) * inner + j]);
      nsq += x * x;
    }
    const double sc = nsq > 0.0 ? static_cast<double>(g[static_cast<std::size_t>(i)]) / std::sqrt(nsq) : 0.0;
    for (std::size_t j = 0; j < inner; ++j) {
      out[std::size_t(i) * inner + j] = static_cast<double>(v[std::size_t(i) * inner + j]) * sc;
    }
  }
  return out;
}

std::vector<double> ln_f64(const std::vector<double>& x, const std::vector<float>& gamma, int rows, int cols,
                           double eps, double bias_mut) {
  std::vector<double> y(x.size(), 0.0);
  for (int r = 0; r < rows; ++r) {
    double mean = 0.0;
    for (int c = 0; c < cols; ++c) mean += x[std::size_t(r) * cols + static_cast<std::size_t>(c)];
    mean /= static_cast<double>(cols);
    double var = 0.0;
    for (int c = 0; c < cols; ++c) {
      const double d = x[std::size_t(r) * cols + static_cast<std::size_t>(c)] - mean;
      var += d * d;
    }
    const double inv = 1.0 / std::sqrt(var / static_cast<double>(cols) + eps);
    for (int c = 0; c < cols; ++c) {
      y[std::size_t(r) * cols + static_cast<std::size_t>(c)] =
          (x[std::size_t(r) * cols + static_cast<std::size_t>(c)] - mean) * inv *
              static_cast<double>(gamma[static_cast<std::size_t>(c)]) +
          bias_mut;
    }
  }
  return y;
}

std::vector<double> linear_f64(const std::vector<double>& x, const std::vector<float>& w, const std::vector<float>* b,
                               int rows, int out_c, int in_c) {
  std::vector<double> y(std::size_t(rows) * std::size_t(out_c), 0.0);
  for (int r = 0; r < rows; ++r) {
    for (int o = 0; o < out_c; ++o) {
      double acc = b ? static_cast<double>((*b)[static_cast<std::size_t>(o)]) : 0.0;
      for (int i = 0; i < in_c; ++i) {
        acc += x[std::size_t(r) * in_c + static_cast<std::size_t>(i)] *
               static_cast<double>(w[std::size_t(o) * in_c + static_cast<std::size_t>(i)]);
      }
      y[std::size_t(r) * out_c + static_cast<std::size_t>(o)] = acc;
    }
  }
  return y;
}

std::vector<double> snake_beta_f64(const std::vector<double>& x, const std::vector<float>& alpha,
                                   const std::vector<float>& beta, int len, int ch) {
  std::vector<double> y(x.size(), 0.0);
  std::vector<double> a_exp(static_cast<std::size_t>(ch));
  std::vector<double> inv_b(static_cast<std::size_t>(ch));
  for (int c = 0; c < ch; ++c) {
    a_exp[static_cast<std::size_t>(c)] = std::exp(static_cast<double>(alpha[static_cast<std::size_t>(c)]));
    inv_b[static_cast<std::size_t>(c)] = 1.0 / (std::exp(static_cast<double>(beta[static_cast<std::size_t>(c)])) + 1e-9);
  }
  for (int t = 0; t < len; ++t) {
    for (int c = 0; c < ch; ++c) {
      const double v = x[std::size_t(t) * ch + static_cast<std::size_t>(c)];
      const double s = std::sin(v * a_exp[static_cast<std::size_t>(c)]);
      y[std::size_t(t) * ch + static_cast<std::size_t>(c)] = v + inv_b[static_cast<std::size_t>(c)] * s * s;
    }
  }
  return y;
}

std::vector<double> conv1d_f64(const std::vector<double>& x, const std::vector<double>& w, const std::vector<float>* b,
                               int len, int in_c, int out_c, int k, int dil, int pad) {
  std::vector<double> y(std::size_t(len) * std::size_t(out_c), 0.0);
  for (int t = 0; t < len; ++t) {
    for (int oc = 0; oc < out_c; ++oc) {
      double acc = b ? static_cast<double>((*b)[static_cast<std::size_t>(oc)]) : 0.0;
      for (int tap = 0; tap < k; ++tap) {
        const int src_t = t + tap * dil - pad;
        if (src_t < 0 || src_t >= len) continue;
        const double* xp = &x[std::size_t(src_t) * in_c];
        for (int ic = 0; ic < in_c; ++ic) {
          acc += xp[ic] * w[(std::size_t(oc) * in_c + static_cast<std::size_t>(ic)) * k + static_cast<std::size_t>(tap)];
        }
      }
      y[std::size_t(t) * out_c + static_cast<std::size_t>(oc)] = acc;
    }
  }
  return y;
}

std::vector<double> conv1d_strided_f64(const std::vector<double>& x, const std::vector<double>& w,
                                       const std::vector<float>* b, int len, int in_c, int out_c, int k, int stride,
                                       int dil, int pad) {
  const int eff_k = dil * (k - 1) + 1;
  const int out_len = (len + 2 * pad - eff_k) / stride + 1;
  std::vector<double> y(std::size_t(out_len) * std::size_t(out_c), 0.0);
  for (int t = 0; t < out_len; ++t) {
    for (int oc = 0; oc < out_c; ++oc) {
      double acc = b ? static_cast<double>((*b)[static_cast<std::size_t>(oc)]) : 0.0;
      for (int tap = 0; tap < k; ++tap) {
        const int src_t = t * stride + tap * dil - pad;
        if (src_t < 0 || src_t >= len) continue;
        const double* xp = &x[std::size_t(src_t) * in_c];
        for (int ic = 0; ic < in_c; ++ic) {
          acc += xp[ic] * w[(std::size_t(oc) * in_c + static_cast<std::size_t>(ic)) * k + static_cast<std::size_t>(tap)];
        }
      }
      y[std::size_t(t) * out_c + static_cast<std::size_t>(oc)] = acc;
    }
  }
  return y;
}

std::vector<double> conv_transpose1d_f64(const std::vector<double>& x, const std::vector<double>& w,
                                         const std::vector<float>& b, int in_len, int in_c, int out_c, int k,
                                         int stride, int pad) {
  const int out_len = (in_len - 1) * stride - 2 * pad + k;
  std::vector<double> y(std::size_t(out_len) * std::size_t(out_c), 0.0);
  for (int ot = 0; ot < out_len; ++ot) {
    for (int oc = 0; oc < out_c; ++oc) {
      y[std::size_t(ot) * out_c + static_cast<std::size_t>(oc)] = static_cast<double>(b[static_cast<std::size_t>(oc)]);
    }
  }
  for (int it = 0; it < in_len; ++it) {
    for (int tap = 0; tap < k; ++tap) {
      const int ot = it * stride + tap - pad;
      if (ot < 0 || ot >= out_len) continue;
      for (int oc = 0; oc < out_c; ++oc) {
        double acc = 0.0;
        for (int ic = 0; ic < in_c; ++ic) {
          acc += x[std::size_t(it) * in_c + static_cast<std::size_t>(ic)] *
                 w[(std::size_t(ic) * out_c + static_cast<std::size_t>(oc)) * k + static_cast<std::size_t>(tap)];
        }
        y[std::size_t(ot) * out_c + static_cast<std::size_t>(oc)] += acc;
      }
    }
  }
  return y;
}

void test_reject_pickle_and_bad_stats(const GpuContext& ctx) {
  TempDir tmp("tela_ear_reject");
  const fs::path zip_path = tmp.dir / "fake.pyt";
  {
    std::ofstream f(zip_path, std::ios::binary);
    const unsigned char pk[16] = {'P', 'K', 0x03, 0x04, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    f.write(reinterpret_cast<const char*>(pk), sizeof(pk));
  }
  const fs::path pkl_path = tmp.dir / "fake.pkl";
  {
    std::ofstream f(pkl_path, std::ios::binary);
    const unsigned char pkl[16] = {0x80, 0x02, 0x7d, 0x71, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    f.write(reinterpret_cast<const char*>(pkl), sizeof(pkl));
  }
  const fs::path good_stats = tmp.dir / "stats_ok.safetensors";
  write_f32_safetensors(good_stats, {
                                        {"mean", {64}, std::vector<float>(64, 0.0f)},
                                        {"std", {64}, std::vector<float>(64, 1.0f)},
                                    });
  bool threw_zip = false;
  try {
    (void)tela::magi2::AudioVae::load(zip_path, good_stats, ctx.stream.get());
  } catch (const std::exception&) {
    threw_zip = true;
  }
  TELA_TEST_CHECK(threw_zip);

  bool threw_pkl = false;
  try {
    (void)tela::magi2::AudioVae::load(pkl_path, good_stats, ctx.stream.get());
  } catch (const std::exception&) {
    threw_pkl = true;
  }
  TELA_TEST_CHECK(threw_pkl);
  std::printf("ear_vae reject_pickle: .pyt(PK) and raw pickle rejected fail-fast\n");
}

void test_ear_ops_and_full_decoder(const GpuContext& ctx) {
  TestRng rng(0xEA40AE01ULL);
  constexpr int dim = 64;
  constexpr int ff_dim = 256;
  constexpr int heads = 2;
  constexpr int head_dim = 32;
  constexpr int tr_layers = 2;
  const std::array<int, 6> widths = {6, 6, 8, 12, 16, 24};
  const std::array<int, 5> strides = {8, 4, 4, 4, 2};
  const std::array<int, 3> dils = {1, 3, 9};

  // 1. Standalone denorm + rope32_attn + glu_silu kernel oracle + graph capture parity.
  {
    constexpr int steps = 17;
    const auto h_lat = randn_f32(rng, std::size_t(steps) * dim, 0.8);
    const auto h_mean = randn_f32(rng, dim, 0.5);
    std::vector<float> h_std(dim);
    for (int c = 0; c < dim; ++c) h_std[static_cast<std::size_t>(c)] = static_cast<float>(rng.uniform(0.5, 2.0));
    std::vector<double> denorm_ref(h_lat.size());
    for (int t = 0; t < steps; ++t) {
      for (int c = 0; c < dim; ++c) {
        denorm_ref[std::size_t(t) * dim + static_cast<std::size_t>(c)] =
            static_cast<double>(h_lat[std::size_t(t) * dim + static_cast<std::size_t>(c)]) *
                static_cast<double>(h_std[static_cast<std::size_t>(c)]) +
            static_cast<double>(h_mean[static_cast<std::size_t>(c)]);
      }
    }
    auto d_lat = DeviceArray<float>::guarded(h_lat.size(), 4096);
    auto d_mean = DeviceArray<float>::guarded(dim, 4096);
    auto d_std = DeviceArray<float>::guarded(dim, 4096);
    auto d_out = DeviceArray<float>::guarded(h_lat.size(), 4096);
    d_lat.upload(h_lat);
    d_mean.upload(h_mean);
    d_std.upload(h_std);
    d_out.poison_nan();
    tela::magi2::ops::ear_denorm_f32(d_lat.get(), d_mean.get(), d_std.get(), d_out.get(), steps, dim, ctx.stream.get());
    ctx.sync();
    d_out.check_guards("ear.denorm");
    const double denorm_err = rel_l2_f32(d_out.download(), denorm_ref);
    std::printf("ear_denorm_f32: rel_l2=%.7f\n", denorm_err);
    TELA_TEST_CHECK(denorm_err <= 1e-5);

    verify_graph_capture_parity(
        ctx.stream.get(),
        [&] {
          tela::magi2::ops::ear_denorm_f32(d_lat.get(), d_mean.get(), d_std.get(), d_out.get(), steps, dim,
                                           ctx.stream.get());
        },
        d_out, [] {});
  }

  // 2. Build full 2L ContinuousTransformer + 5-block OobleckDecoder Safetensors fixture.
  TempDir tmp("tela_ear_vae_full");
  std::vector<StoredF32> store;
  auto push = [&](std::string name, std::vector<std::int64_t> shape, std::vector<float> vals) {
    store.push_back({std::move(name), std::move(shape), std::move(vals)});
  };

  struct TrRef {
    std::vector<float> pre_g, to_qkv, to_out, ff_g, ff0_w, ff0_b, ff2_w, ff2_b;
  };
  std::vector<TrRef> tr_refs(tr_layers);
  for (int l = 0; l < tr_layers; ++l) {
    const std::string lp = "transformers.layers." + std::to_string(l) + ".";
    TrRef& r = tr_refs[static_cast<std::size_t>(l)];
    r.pre_g = randn_f32(rng, dim, 0.1);
    for (float& v : r.pre_g) v += 1.0f;
    r.ff_g = randn_f32(rng, dim, 0.1);
    for (float& v : r.ff_g) v += 1.0f;
    r.to_qkv = randn_f32(rng, std::size_t(3 * dim) * dim, 0.1);
    r.to_out = randn_f32(rng, std::size_t(dim) * dim, 0.1);
    r.ff0_w = randn_f32(rng, std::size_t(2 * ff_dim) * dim, 0.25);
    r.ff0_b = randn_f32(rng, 2 * ff_dim, 0.2);
    r.ff2_w = randn_f32(rng, std::size_t(dim) * ff_dim, 0.15);
    r.ff2_b = randn_f32(rng, dim, 0.05);
    push(lp + "pre_norm.gamma", {dim}, r.pre_g);
    push(lp + "pre_norm.beta", {dim}, std::vector<float>(dim, 0.0f));
    push(lp + "self_attn.to_qkv.weight", {3 * dim, dim}, r.to_qkv);
    push(lp + "self_attn.to_out.weight", {dim, dim}, r.to_out);
    push(lp + "ff_norm.gamma", {dim}, r.ff_g);
    push(lp + "ff_norm.beta", {dim}, std::vector<float>(dim, 0.0f));
    push(lp + "ff.ff.0.proj.weight", {2 * ff_dim, dim}, r.ff0_w);
    push(lp + "ff.ff.0.proj.bias", {2 * ff_dim}, r.ff0_b);
    push(lp + "ff.ff.2.weight", {dim, ff_dim}, r.ff2_w);
    push(lp + "ff.ff.2.bias", {dim}, r.ff2_b);
  }

  struct ConvRef {
    std::vector<double> w;
    std::vector<float> b;
  };
  struct SnakeRef {
    std::vector<float> a, b;
  };
  struct RuRef {
    SnakeRef act;
    ConvRef c1, c2;
    int dil = 1;
  };
  struct BlkRef {
    SnakeRef act;
    ConvRef up;
    int stride = 1;
    std::array<RuRef, 3> units;
  };

  auto make_snake = [&](const std::string& pfx, int c) {
    SnakeRef s{};
    s.a = randn_f32(rng, static_cast<std::size_t>(c), 0.2);
    s.b = randn_f32(rng, static_cast<std::size_t>(c), 0.2);
    push(pfx + ".alpha", {c}, s.a);
    push(pfx + ".beta", {c}, s.b);
    return s;
  };

  ConvRef dec_in{};
  {
    std::vector<float> g(static_cast<std::size_t>(widths[5]), 1.0f);
    auto v = randn_f32(rng, std::size_t(widths[5]) * dim * 7u, 1.0);
    dec_in.w = fold_wn_f64(g, v, widths[5], dim, 7);
    dec_in.b = randn_f32(rng, static_cast<std::size_t>(widths[5]), 0.001);
    push("decoder.layers.0.weight_g", {widths[5], 1, 1}, std::move(g));
    push("decoder.layers.0.weight_v", {widths[5], dim, 7}, std::move(v));
    push("decoder.layers.0.bias", {widths[5]}, dec_in.b);
  }

  std::array<BlkRef, 5> blk_refs{};
  for (int b = 0; b < 5; ++b) {
    const std::string bp = "decoder.layers." + std::to_string(b + 1) + ".layers.";
    const int in_c = widths[static_cast<std::size_t>(5 - b)];
    const int out_c = widths[static_cast<std::size_t>(4 - b)];
    const int st_val = strides[static_cast<std::size_t>(b)];
    BlkRef& br = blk_refs[static_cast<std::size_t>(b)];
    br.stride = st_val;
    br.act = make_snake(bp + "0", in_c);
    {
      std::vector<float> g(static_cast<std::size_t>(in_c), 1.0f);
      auto v = randn_f32(rng, std::size_t(in_c) * out_c * std::size_t(2 * st_val), 1.0);
      br.up.w = fold_wn_f64(g, v, in_c, out_c, 2 * st_val);
      br.up.b = randn_f32(rng, static_cast<std::size_t>(out_c), 0.001);
      push(bp + "1.weight_g", {in_c, 1, 1}, std::move(g));
      push(bp + "1.weight_v", {in_c, out_c, 2 * st_val}, std::move(v));
      push(bp + "1.bias", {out_c}, br.up.b);
    }
    for (int u = 0; u < 3; ++u) {
      const std::string up = bp + std::to_string(2 + u) + ".layers.";
      RuRef& rr = br.units[static_cast<std::size_t>(u)];
      rr.dil = dils[static_cast<std::size_t>(u)];
      rr.act = make_snake(up + "0", out_c);
      // Omit .layers.2 intentionally to also verify shared SnakeBeta loading without duplicate keys!
      {
        std::vector<float> g(static_cast<std::size_t>(out_c), 0.35f);
        auto v = randn_f32(rng, std::size_t(out_c) * out_c * 7u, 1.0);
        rr.c1.w = fold_wn_f64(g, v, out_c, out_c, 7);
        rr.c1.b = randn_f32(rng, static_cast<std::size_t>(out_c), 0.001);
        push(up + "1.weight_g", {out_c, 1, 1}, std::move(g));
        push(up + "1.weight_v", {out_c, out_c, 7}, std::move(v));
        push(up + "1.bias", {out_c}, rr.c1.b);
      }
      {
        std::vector<float> g(static_cast<std::size_t>(out_c), 0.35f);
        auto v = randn_f32(rng, std::size_t(out_c) * out_c, 1.0);
        rr.c2.w = fold_wn_f64(g, v, out_c, out_c, 1);
        rr.c2.b = randn_f32(rng, static_cast<std::size_t>(out_c), 0.001);
        push(up + "3.weight_g", {out_c, 1, 1}, std::move(g));
        push(up + "3.weight_v", {out_c, out_c, 1}, std::move(v));
        push(up + "3.bias", {out_c}, rr.c2.b);
      }
    }
  }
  const SnakeRef dec_act = make_snake("decoder.layers.6", widths[0]);
  ConvRef dec_out{};
  {
    std::vector<float> g(2, 0.4f);
    auto v = randn_f32(rng, 2u * std::size_t(widths[0]) * 7u, 1.0);
    dec_out.w = fold_wn_f64(g, v, 2, widths[0], 7);
    push("decoder.layers.7.weight_g", {2, 1, 1}, std::move(g));
    push("decoder.layers.7.weight_v", {2, widths[0], 7}, std::move(v));
  }

  const fs::path weights_path = tmp.dir / "ear_mini.safetensors";
  write_f32_safetensors(weights_path, store);

  const auto stats_mean = randn_f32(rng, dim, 0.5);
  std::vector<float> stats_std(dim);
  for (int c = 0; c < dim; ++c) stats_std[static_cast<std::size_t>(c)] = static_cast<float>(rng.uniform(0.6, 1.8));
  const fs::path stats_path = tmp.dir / "stats.safetensors";
  write_f32_safetensors(stats_path, {{"mean", {dim}, stats_mean}, {"std", {dim}, stats_std}});

  // Reject bad stats (std <= 0) fail-fast.
  {
    std::vector<float> bad_std = stats_std;
    bad_std[7] = 0.0f;
    const fs::path bad_stats = tmp.dir / "bad_stats.safetensors";
    write_f32_safetensors(bad_stats, {{"mean", {dim}, stats_mean}, {"std", {dim}, bad_std}});
    bool threw = false;
    try {
      (void)tela::magi2::AudioVae::load(weights_path, bad_stats, ctx.stream.get());
    } catch (const std::exception&) {
      threw = true;
    }
    TELA_TEST_CHECK(threw);
  }

  auto run_ref = [&](const std::vector<float>& lat, int steps, bool skip_denorm, bool swap_glu, double ln_bias_mut) {
    std::vector<double> x(std::size_t(steps) * dim, 0.0);
    for (int t = 0; t < steps; ++t) {
      for (int c = 0; c < dim; ++c) {
        const double v = static_cast<double>(lat[std::size_t(t) * dim + static_cast<std::size_t>(c)]);
        x[std::size_t(t) * dim + static_cast<std::size_t>(c)] =
            skip_denorm ? v : (v * static_cast<double>(stats_std[static_cast<std::size_t>(c)]) +
                               static_cast<double>(stats_mean[static_cast<std::size_t>(c)]));
      }
    }
    for (int l = 0; l < tr_layers; ++l) {
      const TrRef& tr = tr_refs[static_cast<std::size_t>(l)];
      const auto xn = ln_f64(x, tr.pre_g, steps, dim, 1e-5, ln_bias_mut);
      const auto qkv = linear_f64(xn, tr.to_qkv, nullptr, steps, 3 * dim, dim);
      std::vector<double> q(std::size_t(steps) * dim), k(std::size_t(steps) * dim), v(std::size_t(steps) * dim);
      for (int t = 0; t < steps; ++t) {
        for (int c = 0; c < dim; ++c) {
          q[std::size_t(t) * dim + static_cast<std::size_t>(c)] = qkv[std::size_t(t) * 3 * dim + static_cast<std::size_t>(c)];
          k[std::size_t(t) * dim + static_cast<std::size_t>(c)] = qkv[std::size_t(t) * 3 * dim + dim + static_cast<std::size_t>(c)];
          v[std::size_t(t) * dim + static_cast<std::size_t>(c)] = qkv[std::size_t(t) * 3 * dim + 2 * dim + static_cast<std::size_t>(c)];
        }
      }
      auto rope32 = [&](std::vector<double>& a) {
        for (int t = 0; t < steps; ++t) {
          for (int h = 0; h < heads; ++h) {
            const std::size_t base = std::size_t(t) * dim + std::size_t(h * head_dim);
            for (int d = 0; d < 16; ++d) {
              const double inv = 1.0 / std::pow(10000.0, static_cast<double>(2 * d) / 32.0);
              const double ang = static_cast<double>(t) * inv;
              const double c = std::cos(ang);
              const double s = std::sin(ang);
              const double x1 = a[base + static_cast<std::size_t>(d)];
              const double x2 = a[base + 16u + static_cast<std::size_t>(d)];
              a[base + static_cast<std::size_t>(d)] = x1 * c - x2 * s;
              a[base + 16u + static_cast<std::size_t>(d)] = x2 * c + x1 * s;
            }
          }
        }
      };
      rope32(q);
      rope32(k);
      std::vector<double> attn(std::size_t(steps) * dim, 0.0);
      const double sc = 1.0 / std::sqrt(32.0);
      for (int qi = 0; qi < steps; ++qi) {
        for (int h = 0; h < heads; ++h) {
          std::vector<double> scores(static_cast<std::size_t>(steps), 0.0);
          double mx = -1e300;
          for (int ki = 0; ki < steps; ++ki) {
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
              dot += q[std::size_t(qi) * dim + std::size_t(h * head_dim + d)] *
                     k[std::size_t(ki) * dim + std::size_t(h * head_dim + d)];
            }
            scores[static_cast<std::size_t>(ki)] = dot * sc;
            mx = std::max(mx, scores[static_cast<std::size_t>(ki)]);
          }
          double sum = 0.0;
          for (double& sv : scores) { sv = std::exp(sv - mx); sum += sv; }
          for (int d = 0; d < head_dim; ++d) {
            double acc = 0.0;
            for (int ki = 0; ki < steps; ++ki) {
              acc += (scores[static_cast<std::size_t>(ki)] / sum) *
                     v[std::size_t(ki) * dim + std::size_t(h * head_dim + d)];
            }
            attn[std::size_t(qi) * dim + std::size_t(h * head_dim + d)] = acc;
          }
        }
      }
      const auto aout = linear_f64(attn, tr.to_out, nullptr, steps, dim, dim);
      for (std::size_t i = 0; i < x.size(); ++i) x[i] += aout[i];

      const auto fn = ln_f64(x, tr.ff_g, steps, dim, 1e-5, ln_bias_mut);
      const auto g2 = linear_f64(fn, tr.ff0_w, &tr.ff0_b, steps, 2 * ff_dim, dim);
      std::vector<double> mid(std::size_t(steps) * ff_dim, 0.0);
      for (int t = 0; t < steps; ++t) {
        for (int d = 0; d < ff_dim; ++d) {
          const double a = g2[std::size_t(t) * 2 * ff_dim + static_cast<std::size_t>(d)];
          const double b = g2[std::size_t(t) * 2 * ff_dim + ff_dim + static_cast<std::size_t>(d)];
          mid[std::size_t(t) * ff_dim + static_cast<std::size_t>(d)] = swap_glu ? (b * silu_f64(a)) : (a * silu_f64(b));
        }
      }
      const auto fout = linear_f64(mid, tr.ff2_w, &tr.ff2_b, steps, dim, ff_dim);
      for (std::size_t i = 0; i < x.size(); ++i) x[i] += fout[i];
    }

    int len = steps;
    int ch = widths[5];
    auto y = conv1d_f64(x, dec_in.w, &dec_in.b, len, dim, ch, 7, 1, 3);
    for (int b = 0; b < 5; ++b) {
      const BlkRef& br = blk_refs[static_cast<std::size_t>(b)];
      const int next_c = widths[static_cast<std::size_t>(4 - b)];
      auto h = snake_beta_f64(y, br.act.a, br.act.b, len, ch);
      y = conv_transpose1d_f64(h, br.up.w, br.up.b, len, ch, next_c, 2 * br.stride, br.stride, (br.stride + 1) / 2);
      len *= br.stride;
      ch = next_c;
      for (const RuRef& ru : br.units) {
        auto u1 = snake_beta_f64(y, ru.act.a, ru.act.b, len, ch);
        auto u2 = conv1d_f64(u1, ru.c1.w, &ru.c1.b, len, ch, ch, 7, ru.dil, 3 * ru.dil);
        auto u3 = snake_beta_f64(u2, ru.act.a, ru.act.b, len, ch);
        auto u4 = conv1d_f64(u3, ru.c2.w, &ru.c2.b, len, ch, ch, 1, 1, 0);
        for (std::size_t i = 0; i < y.size(); ++i) y[i] += u4[i];
      }
    }
    auto hf = snake_beta_f64(y, dec_act.a, dec_act.b, len, ch);
    auto out_tc = conv1d_f64(hf, dec_out.w, nullptr, len, ch, 2, 7, 1, 3);
    std::vector<double> stereo(std::size_t(2) * std::size_t(len), 0.0);
    for (int i = 0; i < len; ++i) {
      stereo[static_cast<std::size_t>(i)] = out_tc[std::size_t(i) * 2u + 0u];
      stereo[std::size_t(len) + static_cast<std::size_t>(i)] = out_tc[std::size_t(i) * 2u + 1u];
    }
    return stereo;
  };

  const std::size_t owned0 = ledger_device_owned_bytes();
  {
    auto vae = tela::magi2::AudioVae::load(weights_path, stats_path, ctx.stream.get());
    TELA_TEST_CHECK(vae->is_loaded());
    TELA_TEST_EQ(vae->config().hop_length, 1024);
    TELA_TEST_EQ(tela::magi2::AudioVae::k_sample_rate, 44100);

    // Reject A = 0 fail-fast.
    {
      tela::Arena scratch;
      bool threw_zero = false;
      try {
        (void)vae->scratch_bytes(0);
      } catch (const std::exception&) {
        threw_zero = true;
      }
      TELA_TEST_CHECK(threw_zero);
    }

    for (int steps : {1, 3, 17}) {
      const auto h_lat = randn_f32(rng, std::size_t(steps) * dim, 0.7);
      const std::size_t out_samples = static_cast<std::size_t>(vae->config().output_samples(steps));
      TELA_TEST_EQ(out_samples, std::size_t(steps) * 1024u);

      tela::Arena scratch;
      scratch.resize(vae->scratch_bytes(steps));
      auto d_lat = DeviceArray<float>::guarded(h_lat.size(), 4096);
      auto d_wav = DeviceArray<float>::guarded(2u * out_samples, 4096);
      d_lat.upload(h_lat);
      d_wav.poison_nan();

      auto c = tela::nn::Ctx::over(scratch.at(0), scratch.capacity(), ctx.stream.get());
      vae->decode(c, d_lat.get(), steps, d_wav.get(), ctx.stream.get());
      ctx.sync();
      d_lat.check_guards("ear.lat");
      d_wav.check_guards("ear.wav");

      const auto g_wav = d_wav.download();
      const auto ref = run_ref(h_lat, steps, false, false, 0.0);
      const double rl2 = rel_l2_f32(g_wav, ref);
      std::printf("ear_vae full(A=%2d -> [2, %5zu] @ 44100Hz): rel_l2=%.6f\n", steps, out_samples, rl2);
      TELA_TEST_CHECK(rl2 <= 5e-3);

      if (steps == 3) {
        const double m_denorm = rel_l2_f32(g_wav, run_ref(h_lat, steps, true, false, 0.0));
        const double m_glu = rel_l2_f32(g_wav, run_ref(h_lat, steps, false, true, 0.0));
        const double m_lnbias = rel_l2_f32(g_wav, run_ref(h_lat, steps, false, false, 0.5));
        std::printf("mutations: skip_denorm=%.4f swap_glu=%.4f add_ln_bias=%.4f (all expect > 0.1)\n", m_denorm, m_glu,
                    m_lnbias);
        TELA_TEST_CHECK(m_denorm > 0.1);
        TELA_TEST_CHECK(m_glu > 0.1);
        TELA_TEST_CHECK(m_lnbias > 0.1);
      }
    }

    vae->free_vram(ctx.stream.get());
    TELA_TEST_CHECK(!vae->is_loaded());
    TELA_TEST_EQ(vae->vram_bytes(), 0u);
  }
  TELA_TEST_EQ(ledger_device_owned_bytes(), owned0);

  // Warm VRAM eviction cycle (after cuBLASLt handle init) verifying delta_free_vram == 0.
  VramScope vram;
  std::size_t free0 = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total_vram));
  {
    auto vae = tela::magi2::AudioVae::load(weights_path, stats_path, ctx.stream.get());
    tela::Arena scratch;
    scratch.resize(vae->scratch_bytes(1));
    auto d_lat = DeviceArray<float>::guarded(1u * dim, 4096);
    auto d_wav = DeviceArray<float>::guarded(2u * 1024u, 4096);
    d_lat.upload(std::vector<float>(1u * dim, 0.1f));
    auto c = tela::nn::Ctx::over(scratch.at(0), scratch.capacity(), ctx.stream.get());
    vae->decode(c, d_lat.get(), 1, d_wav.get(), ctx.stream.get());
    ctx.sync();
    vae->free_vram(ctx.stream.get());
  }
  std::size_t free1 = 0;
  CUDA_CHECK(cudaMemGetInfo(&free1, &total_vram));
  vram.check_clean("ear_vae_eviction");
  TELA_TEST_EQ(free1, free0);
  TELA_TEST_EQ(ledger_device_owned_bytes(), owned0);
  tela::cuda::memory_ledger().verify();
  TELA_TEST_CHECK(tela::cuda::memory_ledger().snapshot().healthy);
  std::printf("ear_vae eviction: delta_free_vram=0 bytes, ledger verified & healthy!\n");
}

void test_ear_encoder_oracle(const GpuContext& ctx) {
  TestRng rng(0xEA4E0C01ULL);
  constexpr int dim = 64;
  constexpr std::array<int, 6> widths = {4, 4, 8, 8, 16, 16};
  constexpr std::array<int, 5> enc_strides = {2, 4, 4, 4, 8};
  constexpr std::array<int, 3> dilations = {1, 3, 9};
  constexpr int hop = 1024;

  std::vector<StoredF32> tensors;
  auto add_t = [&](const std::string& name, std::vector<std::int64_t> sh, std::vector<float> vals) {
    tensors.push_back(StoredF32{name, std::move(sh), std::move(vals)});
  };

  struct RefConv {
    std::vector<double> w;
    std::vector<float> b;
    int out_c = 0;
    int in_c = 0;
    int k = 0;
  };
  struct RefSnake {
    std::vector<float> a;
    std::vector<float> b;
  };
  struct RefUnit {
    RefSnake act1;
    RefConv c1;
    RefSnake act2;
    RefConv c2;
    int dil = 1;
  };
  struct RefEncBlock {
    std::array<RefUnit, 3> units;
    RefSnake act_dn;
    RefConv dn;
    int stride = 1;
    int pad = 0;
  };

  auto add_snake = [&](const std::string& pfx, int c) {
    RefSnake s{randn_f32(rng, c, 0.2), randn_f32(rng, c, 0.2)};
    add_t(pfx + ".alpha", {c}, s.a);
    add_t(pfx + ".beta", {c}, s.b);
    return s;
  };
  auto add_wn_conv = [&](const std::string& pfx, int out_c, int in_c, int k) {
    auto g = randn_f32(rng, out_c, 0.15);
    for (float& x : g) x = std::abs(x) + 0.08f;
    auto v = randn_f32(rng, std::size_t(out_c) * in_c * k, 0.25);
    auto b = randn_f32(rng, out_c, 0.05);
    add_t(pfx + ".weight_g", {out_c, 1, 1}, g);
    add_t(pfx + ".weight_v", {out_c, in_c, k}, v);
    add_t(pfx + ".bias", {out_c}, b);
    return RefConv{fold_wn_f64(g, v, out_c, in_c, k), std::move(b), out_c, in_c, k};
  };

  const RefConv enc_in = add_wn_conv("encoder.layers.0", widths[0], 2, 7);
  std::array<RefEncBlock, 5> blocks{};
  for (int b = 0; b < 5; ++b) {
    const std::string bp = "encoder.layers." + std::to_string(b + 1) + ".layers.";
    const int in_c = widths[static_cast<std::size_t>(b)];
    const int out_c = widths[static_cast<std::size_t>(b + 1)];
    const int st = enc_strides[static_cast<std::size_t>(b)];
    blocks[static_cast<std::size_t>(b)].stride = st;
    blocks[static_cast<std::size_t>(b)].pad = (st + 1) / 2;
    for (int u = 0; u < 3; ++u) {
      const std::string up = bp + std::to_string(u) + ".layers.";
      auto& ru = blocks[static_cast<std::size_t>(b)].units[static_cast<std::size_t>(u)];
      ru.dil = dilations[static_cast<std::size_t>(u)];
      ru.act1 = add_snake(up + "0", in_c);
      ru.c1 = add_wn_conv(up + "1", in_c, in_c, 7);
      ru.act2 = add_snake(up + "2", in_c);
      ru.c2 = add_wn_conv(up + "3", in_c, in_c, 1);
    }
    blocks[static_cast<std::size_t>(b)].act_dn = add_snake(bp + "3", in_c);
    blocks[static_cast<std::size_t>(b)].dn = add_wn_conv(bp + "4", out_c, in_c, 2 * st);
  }
  const RefSnake enc_act = add_snake("encoder.layers.6", widths[5]);
  const RefConv enc_out = add_wn_conv("encoder.layers.7", 2 * dim, widths[5], 3);

  auto stats_mean = randn_f32(rng, dim, 0.4);
  auto stats_std = randn_f32(rng, dim, 0.3);
  for (float& s : stats_std) s = std::abs(s) + 0.5f;

  TempDir tmp("tela_ear_enc_oracle");
  const fs::path weights_path = tmp.dir / "ear_enc.safetensors";
  const fs::path stats_path = tmp.dir / "stats.safetensors";
  write_f32_safetensors(weights_path, tensors);
  write_f32_safetensors(stats_path, {{"mean", {dim}, stats_mean}, {"std", {dim}, stats_std}});

  auto run_chunk_ref = [&](const std::vector<float>& wav_s2, int sample_frames, bool skip_norm,
                           bool take_logvar) -> std::vector<double> {
    const int n = sample_frames / hop;
    constexpr int k_chunk = 128;
    constexpr int k_halo = 16;
    std::vector<double> out(std::size_t(n) * dim, 0.0);
    for (int start = 0; start < n; start += k_chunk) {
      const int end = std::min(start + k_chunk, n);
      const int left = std::max(0, start - k_halo);
      const int right_samples = (end + k_halo < n) ? (end + k_halo) * hop : sample_frames;
      const int piece_samples = right_samples - left * hop;
      std::vector<double> x(std::size_t(piece_samples) * 2u);
      for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<double>(wav_s2[std::size_t(left) * hop * 2u + i]);
      }
      int cur_len = piece_samples;
      x = conv1d_strided_f64(x, enc_in.w, &enc_in.b, cur_len, 2, widths[0], 7, 1, 1, 3);
      for (int b = 0; b < 5; ++b) {
        const auto& blk = blocks[static_cast<std::size_t>(b)];
        const int in_c = widths[static_cast<std::size_t>(b)];
        const int out_c = widths[static_cast<std::size_t>(b + 1)];
        for (const auto& ru : blk.units) {
          auto h = snake_beta_f64(x, ru.act1.a, ru.act1.b, cur_len, in_c);
          h = conv1d_strided_f64(h, ru.c1.w, &ru.c1.b, cur_len, in_c, in_c, 7, 1, ru.dil, 3 * ru.dil);
          h = snake_beta_f64(h, ru.act2.a, ru.act2.b, cur_len, in_c);
          h = conv1d_strided_f64(h, ru.c2.w, &ru.c2.b, cur_len, in_c, in_c, 1, 1, 1, 0);
          for (std::size_t i = 0; i < x.size(); ++i) x[i] += h[i];
        }
        x = snake_beta_f64(x, blk.act_dn.a, blk.act_dn.b, cur_len, in_c);
        x = conv1d_strided_f64(x, blk.dn.w, &blk.dn.b, cur_len, in_c, out_c, 2 * blk.stride, blk.stride, 1, blk.pad);
        cur_len = static_cast<int>(x.size() / std::size_t(out_c));
      }
      x = snake_beta_f64(x, enc_act.a, enc_act.b, cur_len, widths[5]);
      x = conv1d_strided_f64(x, enc_out.w, &enc_out.b, cur_len, widths[5], 2 * dim, 3, 1, 1, 1);
      const int ch_off = take_logvar ? dim : 0;
      for (int t = start; t < end; ++t) {
        const int lt = t - left;
        for (int d = 0; d < dim; ++d) {
          double v = x[std::size_t(lt) * (2 * dim) + static_cast<std::size_t>(ch_off + d)];
          if (!skip_norm) {
            v = (v - static_cast<double>(stats_mean[static_cast<std::size_t>(d)])) /
                static_cast<double>(stats_std[static_cast<std::size_t>(d)]);
          }
          out[std::size_t(t) * dim + static_cast<std::size_t>(d)] = v;
        }
      }
    }
    return out;
  };

  const std::size_t owned0 = ledger_device_owned_bytes();
  {
    auto enc = tela::magi2::AudioVae::load_encoder(weights_path, stats_path, ctx.stream.get());
    TELA_TEST_CHECK(enc->is_loaded());
    TELA_TEST_EQ(enc->config().latent_dim, dim);
    TELA_TEST_EQ(enc->config().hop_length, hop);

    for (const int sample_frames : {1024, 3 * 1024 + 333, 135 * 1024 + 511}) {
      const int steps = enc->config().encode_steps(sample_frames);
      const auto h_wav = randn_f32(rng, std::size_t(sample_frames) * 2u, 0.25);

      tela::Arena scratch;
      scratch.resize(enc->encode_scratch_bytes(sample_frames));
      auto d_wav = DeviceArray<float>::guarded(h_wav.size(), 4096);
      auto d_lat = DeviceArray<float>::guarded(std::size_t(steps) * dim, 4096);
      d_wav.upload(h_wav);
      d_lat.poison_nan();

      auto c = tela::nn::Ctx::over(scratch.at(0), scratch.capacity(), ctx.stream.get());
      enc->encode(c, d_wav.get(), sample_frames, d_lat.get(), ctx.stream.get());
      ctx.sync();
      d_wav.check_guards("ear_enc.wav");
      d_lat.check_guards("ear_enc.lat");

      const auto g_lat = d_lat.download();
      const auto ref = run_chunk_ref(h_wav, sample_frames, false, false);
      const double rl2 = rel_l2_f32(g_lat, ref);
      std::printf("ear_vae encoder(samples=%6d -> A=%3d): rel_l2=%.6f\n", sample_frames, steps, rl2);
      TELA_TEST_CHECK(rl2 <= 5e-3);

      if (steps == 3) {
        const double m_norm = rel_l2_f32(g_lat, run_chunk_ref(h_wav, sample_frames, true, false));
        const double m_logvar = rel_l2_f32(g_lat, run_chunk_ref(h_wav, sample_frames, false, true));
        std::printf("encoder mutations: skip_norm=%.4f take_logvar=%.4f (expect > 0.1)\n", m_norm, m_logvar);
        TELA_TEST_CHECK(m_norm > 0.1 && m_logvar > 0.1);
      }
    }
    enc->free_vram(ctx.stream.get());
    TELA_TEST_CHECK(!enc->is_loaded());
    TELA_TEST_EQ(enc->vram_bytes(), 0u);
  }
  TELA_TEST_EQ(ledger_device_owned_bytes(), owned0);

  VramScope vram;
  {
    auto enc = tela::magi2::AudioVae::load_encoder(weights_path, stats_path, ctx.stream.get());
    tela::Arena scratch;
    scratch.resize(enc->encode_scratch_bytes(2048));
    auto d_wav = DeviceArray<float>::guarded(2048u * 2u, 4096);
    auto d_lat = DeviceArray<float>::guarded(2u * dim, 4096);
    d_wav.upload(std::vector<float>(2048u * 2u, 0.05f));
    auto c = tela::nn::Ctx::over(scratch.at(0), scratch.capacity(), ctx.stream.get());
    enc->encode(c, d_wav.get(), 2048, d_lat.get(), ctx.stream.get());
    ctx.sync();
    enc->free_vram(ctx.stream.get());
  }
  vram.check_clean("ear_vae_encoder_eviction");
  TELA_TEST_EQ(ledger_device_owned_bytes(), owned0);
  std::printf("ear_vae encoder eviction: 0 bytes leaked, ledger verified!\n");
}

void run_real_encode_parity(const fs::path& weights_path, const fs::path& stats_path, const fs::path& in_wav_path,
                            const fs::path& out_lat_path) {
  GpuContext ctx;
  const tela::Safetensors wav_st(in_wav_path);
  const tela::TensorView& wv = wav_st.at("waveform_s2");
  TELA_TEST_CHECK(wv.dtype == tela::Dtype::f32 && wv.shape.size() == 2 && wv.shape[1] == 2);
  const int sample_frames = static_cast<int>(wv.shape[0]);
  std::vector<float> h_wav(static_cast<std::size_t>(sample_frames) * 2u);
  tela::read_into(wav_st, "waveform_s2", h_wav.data(), h_wav.size());

  auto enc = tela::magi2::AudioVae::load_encoder(weights_path, stats_path, ctx.stream.get());
  const int steps = enc->config().encode_steps(sample_frames);
  const int dim = enc->config().latent_dim;
  tela::Arena scratch;
  scratch.resize(enc->encode_scratch_bytes(sample_frames));
  auto d_wav = DeviceArray<float>::guarded(h_wav.size(), 4096);
  auto d_lat = DeviceArray<float>::guarded(std::size_t(steps) * dim, 4096);
  d_wav.upload(h_wav);
  auto c = tela::nn::Ctx::over(scratch.at(0), scratch.capacity(), ctx.stream.get());
  enc->encode(c, d_wav.get(), sample_frames, d_lat.get(), ctx.stream.get());
  ctx.sync();
  const auto out = d_lat.download();
  enc->free_vram(ctx.stream.get());

  write_f32_safetensors(out_lat_path, {{"latent", {steps, dim}, out}});
  std::printf("real_encode_parity: encoded %d samples -> [%d, %d] to %s\n", sample_frames, steps, dim,
              out_lat_path.string().c_str());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 6 && std::string_view(argv[1]) == "--real-encode-parity") {
    return run_gpu("magi2_ear_vae_real_encode_parity", [&] {
      run_real_encode_parity(fs::path(argv[2]), fs::path(argv[3]), fs::path(argv[4]), fs::path(argv[5]));
    });
  }
  return run_gpu("magi2_ear_vae_transformer_oracle", [] {
    GpuContext ctx;
    test_reject_pickle_and_bad_stats(ctx);
    test_ear_ops_and_full_decoder(ctx);
    test_ear_encoder_oracle(ctx);
  });
}
