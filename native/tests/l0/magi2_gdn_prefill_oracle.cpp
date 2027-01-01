#include "common/l0_harness.h"

#include "core/bf16.h"
#include "core/admission.h"
#include "core/safetensors.h"
#include "models/qwen35/kernels/ops.h"
#include "models/qwen35/qwen35.h"
#include "models/qwen35/weights.h"
#include "seppia_shim/gdn.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace tela::test::l0;
namespace sgd = seppia::kernels::gdn;
namespace fs = std::filesystem;

double softplus_f64(double x) noexcept {
  if (x > 20.0) return x;
  if (x < -20.0) return std::exp(x);
  return std::log1p(std::exp(x));
}

struct GdnRefOut {
  std::vector<double> raw;
  std::vector<double> gated;
};

GdnRefOut gdn_prefill_f64_oracle(const std::vector<__nv_bfloat16>& qkv, const std::vector<float>& conv_w,
                                 const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b,
                                 const std::vector<float>& a_log, const std::vector<float>& dt_bias,
                                 const std::vector<__nv_bfloat16>& z, const std::vector<float>& norm_w,
                                 int tokens, int k_heads, int v_heads, int head_dim, int conv_k, float eps,
                                 bool tiled, bool a_is_neg_exp, sgd::GateAct gate_act,
                                 bool drop_causal_mask = false) {
  const int key_dim = k_heads * head_dim;
  const int val_dim = v_heads * head_dim;
  const int qkv_dim = 2 * key_dim + val_dim;
  const int v_per_k = v_heads / k_heads;

  std::vector<double> conv_out(sz(tokens, qkv_dim), 0.0);
  for (int t = 0; t < tokens; ++t) {
    for (int ch = 0; ch < qkv_dim; ++ch) {
      double acc = 0.0;
      for (int k = 0; k < conv_k; ++k) {
        const int src_t = t - (conv_k - 1 - k);
        const double x = (src_t >= 0) ? to_f64(qkv[sz(src_t, qkv_dim) + static_cast<std::size_t>(ch)]) : 0.0;
        acc += static_cast<double>(conv_w[sz(ch, conv_k) + static_cast<std::size_t>(k)]) * x;
      }
      conv_out[sz(t, qkv_dim) + static_cast<std::size_t>(ch)] = silu_f64(acc);
    }
  }

  std::vector<double> q_norm(sz(tokens, key_dim), 0.0);
  std::vector<double> k_norm(sz(tokens, key_dim), 0.0);
  const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(head_dim));
  for (int t = 0; t < tokens; ++t) {
    for (int hk = 0; hk < k_heads; ++hk) {
      double sq_q = 0.0;
      double sq_k = 0.0;
      for (int d = 0; d < head_dim; ++d) {
        const double qv = conv_out[sz(t, qkv_dim) + sz(hk, head_dim) + static_cast<std::size_t>(d)];
        const double kv = conv_out[sz(t, qkv_dim) + static_cast<std::size_t>(key_dim) + sz(hk, head_dim) +
                                   static_cast<std::size_t>(d)];
        sq_q += qv * qv;
        sq_k += kv * kv;
      }
      const double inv_q = (1.0 / std::sqrt(sq_q + static_cast<double>(eps))) * inv_sqrt_d;
      const double inv_k = 1.0 / std::sqrt(sq_k + static_cast<double>(eps));
      for (int d = 0; d < head_dim; ++d) {
        const std::size_t idx = sz(t, key_dim) + sz(hk, head_dim) + static_cast<std::size_t>(d);
        q_norm[idx] = conv_out[sz(t, qkv_dim) + sz(hk, head_dim) + static_cast<std::size_t>(d)] * inv_q;
        k_norm[idx] =
            conv_out[sz(t, qkv_dim) + static_cast<std::size_t>(key_dim) + sz(hk, head_dim) +
                     static_cast<std::size_t>(d)] *
            inv_k;
      }
    }
  }

  GdnRefOut res{};
  res.raw.assign(sz(tokens, val_dim), 0.0);
  res.gated.assign(sz(tokens, val_dim), 0.0);

  for (int h = 0; h < v_heads; ++h) {
    const int hk = tiled ? (h % k_heads) : (h / v_per_k);
    const double neg_a = a_is_neg_exp ? static_cast<double>(a_log[static_cast<std::size_t>(h)])
                                      : -std::exp(static_cast<double>(a_log[static_cast<std::size_t>(h)]));
    const double dtb = static_cast<double>(dt_bias[static_cast<std::size_t>(h)]);

    if (!drop_causal_mask) {
      std::vector<double> state(sz(head_dim, head_dim), 0.0);
      std::vector<double> v_pred(static_cast<std::size_t>(head_dim), 0.0);
      for (int t = 0; t < tokens; ++t) {
        const double g_val = neg_a * softplus_f64(to_f64(a[sz(t, v_heads) + static_cast<std::size_t>(h)]) + dtb);
        const double decay = std::exp(g_val);
        const double beta = sigmoid_f64(to_f64(b[sz(t, v_heads) + static_cast<std::size_t>(h)]));
        for (double& s : state) s *= decay;

        const double* kt = &k_norm[sz(t, key_dim) + sz(hk, head_dim)];
        const double* qt = &q_norm[sz(t, key_dim) + sz(hk, head_dim)];
        const double* vt = &conv_out[sz(t, qkv_dim) + static_cast<std::size_t>(2 * key_dim) + sz(h, head_dim)];

        std::fill(v_pred.begin(), v_pred.end(), 0.0);
        for (int i = 0; i < head_dim; ++i) {
          const double ki = kt[i];
          const double* srow = &state[sz(i, head_dim)];
          for (int j = 0; j < head_dim; ++j) v_pred[static_cast<std::size_t>(j)] += ki * srow[j];
        }
        for (int i = 0; i < head_dim; ++i) {
          const double ki = kt[i];
          double* srow = &state[sz(i, head_dim)];
          for (int j = 0; j < head_dim; ++j) {
            srow[j] += ki * beta * (vt[j] - v_pred[static_cast<std::size_t>(j)]);
          }
        }
        double* out_h = &res.raw[sz(t, val_dim) + sz(h, head_dim)];
        for (int j = 0; j < head_dim; ++j) {
          double acc = 0.0;
          for (int i = 0; i < head_dim; ++i) acc += qt[i] * state[sz(i, head_dim) + static_cast<std::size_t>(j)];
          out_h[j] = acc;
        }
      }
    } else {
      // Mutation: drop causal mask by summing full bidirectional q*k^T*v over all tokens.
      for (int t = 0; t < tokens; ++t) {
        const double* qt = &q_norm[sz(t, key_dim) + sz(hk, head_dim)];
        double* out_h = &res.raw[sz(t, val_dim) + sz(h, head_dim)];
        for (int s = 0; s < tokens; ++s) {
          const double* ks = &k_norm[sz(s, key_dim) + sz(hk, head_dim)];
          const double* vs = &conv_out[sz(s, qkv_dim) + static_cast<std::size_t>(2 * key_dim) + sz(h, head_dim)];
          const double beta = sigmoid_f64(to_f64(b[sz(s, v_heads) + static_cast<std::size_t>(h)]));
          double dot = 0.0;
          for (int i = 0; i < head_dim; ++i) dot += qt[i] * ks[i];
          for (int j = 0; j < head_dim; ++j) out_h[j] += dot * beta * vs[j];
        }
      }
    }

    for (int t = 0; t < tokens; ++t) {
      const double* raw_h = &res.raw[sz(t, val_dim) + sz(h, head_dim)];
      double* g_h = &res.gated[sz(t, val_dim) + sz(h, head_dim)];
      double ss = 0.0;
      for (int d = 0; d < head_dim; ++d) ss += raw_h[d] * raw_h[d];
      const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(head_dim) + static_cast<double>(eps));
      for (int d = 0; d < head_dim; ++d) {
        const double zv = to_f64(z[sz(t, val_dim) + sz(h, head_dim) + static_cast<std::size_t>(d)]);
        const double act = (gate_act == sgd::GateAct::silu) ? silu_f64(zv) : sigmoid_f64(zv);
        g_h[d] = raw_h[d] * inv_rms * static_cast<double>(norm_w[static_cast<std::size_t>(d)]) * act;
      }
    }
  }
  return res;
}

void test_gdn_prefill_oracle(const GpuContext& ctx) {
  constexpr int k_heads = 2;
  constexpr int v_heads = 4;
  constexpr int head_dim = 128;
  constexpr int conv_k = 4;
  constexpr float eps = 1e-6f;
  const int qkv_dim = (2 * k_heads + v_heads) * head_dim;
  const int val_dim = v_heads * head_dim;

  Rng rng(0x51A7E123ULL);
  const std::array<int, 6> seq_lens = {1, 15, 16, 17, 33, 129};

  for (bool tiled : {false, true}) {
    const bool a_is_neg_exp = tiled;
    const sgd::Shape shape{
        .k_heads = k_heads,
        .v_heads = v_heads,
        .head_dim = head_dim,
        .conv_k = conv_k,
        .rms_eps = eps,
        .head_map = tiled ? sgd::HeadMap::tiled : sgd::HeadMap::grouped,
        .persist_state_l2 = false,
        .gate_act = sgd::GateAct::silu,
    };

    for (int tokens : seq_lens) {
      const auto h_qkv = randn_bf16(rng, sz(tokens, qkv_dim), 0.35);
      const auto h_conv_w = randn(rng, sz(qkv_dim, conv_k), 0.3);
      const auto h_a = randn_bf16(rng, sz(tokens, v_heads), 0.4);
      const auto h_b = randn_bf16(rng, sz(tokens, v_heads), 0.5);
      std::vector<float> h_a_log(static_cast<std::size_t>(v_heads));
      for (float& v : h_a_log) {
        const float raw = static_cast<float>(rng.uniform(-3.0, -0.5));
        v = a_is_neg_exp ? -std::exp(raw) : raw;
      }
      const auto h_dt_bias = randn(rng, static_cast<std::size_t>(v_heads), 0.5);
      const auto h_z = randn_bf16(rng, sz(tokens, val_dim), 0.7);
      const auto h_norm_w = rand_uniform_vec(rng, static_cast<std::size_t>(head_dim), 0.6, 1.4);

      const GdnRefOut ref =
          gdn_prefill_f64_oracle(h_qkv, h_conv_w, h_a, h_b, h_a_log, h_dt_bias, h_z, h_norm_w, tokens, k_heads,
                                 v_heads, head_dim, conv_k, eps, tiled, a_is_neg_exp, sgd::GateAct::silu);

      DeviceArray<__nv_bfloat16> d_qkv(h_qkv);
      DeviceArray<float> d_conv_w(h_conv_w);
      DeviceArray<__nv_bfloat16> d_a(h_a);
      DeviceArray<__nv_bfloat16> d_b(h_b);
      DeviceArray<float> d_a_log(h_a_log);
      DeviceArray<float> d_dt_bias(h_dt_bias);
      DeviceArray<__nv_bfloat16> d_z(h_z);
      DeviceArray<float> d_norm_w(h_norm_w);

      auto d_raw = DeviceArray<__nv_bfloat16>::guarded(sz(tokens, val_dim));
      auto d_out = DeviceArray<__nv_bfloat16>::guarded(sz(tokens, val_dim));
      const std::size_t ws_bytes = sgd::prefill_conv_workspace_bytes(shape, tokens);
      auto d_ws = DeviceArray<std::uint8_t>::guarded(ws_bytes);

      auto launch = [&]() {
        const sgd::PrefillConvArgs pa{
            .qkv = d_qkv.get(),
            .qkv_stride = qkv_dim,
            .conv_w = d_conv_w.get(),
            .conv_state_in = nullptr,
            .conv_state_out = nullptr,
            .a = d_a.get(),
            .b = d_b.get(),
            .ba_stride = v_heads,
            .a_log = d_a_log.get(),
            .dt_bias = d_dt_bias.get(),
            .a_is_neg_exp = a_is_neg_exp,
            .state_in = nullptr,
            .state_out = nullptr,
            .out = d_raw.get(),
            .tokens = tokens,
            .sms = ctx.facts.sms,
            .workspace = d_ws.get(),
            .workspace_bytes = ws_bytes,
        };
        sgd::prefill_conv(shape, pa, ctx.stream.get());
        sgd::rms_norm_gated_sigmoid_strided(d_raw.get(), d_z.get(), val_dim, d_norm_w.get(), tokens, v_heads, head_dim,
                                            eps, d_out.get(), ctx.stream.get(), sgd::GateAct::silu);
      };

      d_raw.poison_nan(ctx.stream.get());
      d_out.poison_nan(ctx.stream.get());
      d_ws.poison_nan(ctx.stream.get());
      launch();
      ctx.sync();
      d_raw.check_guards("gdn_prefill raw");
      d_out.check_guards("gdn_prefill out");
      d_ws.check_guards("gdn_prefill ws");

      const auto got_raw = d_raw.download();
      const auto got_out = d_out.download();
      const double raw_rl2 = rel_l2(got_raw, ref.raw);
      const double raw_ma = max_abs(got_raw, ref.raw);
      const double out_rl2 = rel_l2(got_out, ref.gated);
      const double out_ma = max_abs(got_out, ref.gated);
      std::printf("gdn_prefill tiled=%d S=%3d: raw rel_l2=%.5f max_abs=%.5f | gated rel_l2=%.5f max_abs=%.5f\n",
                  int(tiled), tokens, raw_rl2, raw_ma, out_rl2, out_ma);
      TELA_TEST_CHECK(raw_rl2 <= 5e-3);
      TELA_TEST_CHECK(raw_ma <= 3e-2);
      TELA_TEST_CHECK(out_rl2 <= 5e-3);
      TELA_TEST_CHECK(out_ma <= 3e-2);

      if (!tiled && tokens == 33) {
        verify_graph_capture_parity(ctx.stream.get(), launch, d_out, [&]() {
          d_raw.poison_nan(ctx.stream.get());
          d_ws.poison_nan(ctx.stream.get());
        });

        // Mutation kill-proof 1: dropping WY16 causal mask must fail rel_l2 > 0.2.
        const GdnRefOut mut_noncausal =
            gdn_prefill_f64_oracle(h_qkv, h_conv_w, h_a, h_b, h_a_log, h_dt_bias, h_z, h_norm_w, tokens, k_heads,
                                   v_heads, head_dim, conv_k, eps, tiled, a_is_neg_exp, sgd::GateAct::silu, true);
        const double noncausal_rl2 = rel_l2(got_raw, mut_noncausal.raw);
        std::printf("mutation(drop_causal_mask): rel_l2=%.4f (expect > 0.2)\n", noncausal_rl2);
        TELA_TEST_CHECK(noncausal_rl2 > 0.2);

        // Mutation kill-proof 2: dropping GateAct::silu (using sigmoid instead) must fail rel_l2 > 0.2.
        const GdnRefOut mut_sigmoid =
            gdn_prefill_f64_oracle(h_qkv, h_conv_w, h_a, h_b, h_a_log, h_dt_bias, h_z, h_norm_w, tokens, k_heads,
                                   v_heads, head_dim, conv_k, eps, tiled, a_is_neg_exp, sgd::GateAct::sigmoid, false);
        const double sigmoid_rl2 = rel_l2(got_out, mut_sigmoid.gated);
        std::printf("mutation(drop_silu_gate): rel_l2=%.4f (expect > 0.2)\n", sigmoid_rl2);
        TELA_TEST_CHECK(sigmoid_rl2 > 0.2);
      }
    }
  }
}

void test_qwen35_ops_oracle(const GpuContext& ctx) {
  Rng rng(0x935095ULL);
  namespace qops = tela::qwen35::ops;

  // 1. split_q_gate (both aligned head_dim=256 and scalar odd head_dim=13)
  for (int hd : {256, 13}) {
    const int tokens = 17;
    const int q_heads = 6;
    const auto h_qg = randn_bf16(rng, sz(tokens, q_heads, 2 * hd), 1.0);
    std::vector<__nv_bfloat16> ref_q(sz(tokens, q_heads, hd));
    std::vector<__nv_bfloat16> ref_g(sz(tokens, q_heads, hd));
    for (int t = 0; t < tokens; ++t) {
      for (int h = 0; h < q_heads; ++h) {
        const std::size_t dst_base = (sz(t, q_heads) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(hd);
        const std::size_t src_base = dst_base * 2u;
        for (int d = 0; d < hd; ++d) {
          ref_q[dst_base + static_cast<std::size_t>(d)] = h_qg[src_base + static_cast<std::size_t>(d)];
          ref_g[dst_base + static_cast<std::size_t>(d)] = h_qg[src_base + static_cast<std::size_t>(hd + d)];
        }
      }
    }
    DeviceArray<__nv_bfloat16> d_qg(h_qg);
    auto d_q = DeviceArray<__nv_bfloat16>::guarded(ref_q.size());
    auto d_g = DeviceArray<__nv_bfloat16>::guarded(ref_g.size());
    auto run_split = [&]() { qops::split_q_gate(d_qg.get(), d_q.get(), d_g.get(), tokens, q_heads, hd, ctx.stream.get()); };
    d_q.poison_nan(ctx.stream.get());
    d_g.poison_nan(ctx.stream.get());
    run_split();
    ctx.sync();
    d_q.check_guards("split_q_gate q");
    d_g.check_guards("split_q_gate g");
    const auto got_q = d_q.download();
    const auto got_g = d_g.download();
    TELA_TEST_CHECK(std::memcmp(got_q.data(), ref_q.data(), ref_q.size() * sizeof(__nv_bfloat16)) == 0);
    TELA_TEST_CHECK(std::memcmp(got_g.data(), ref_g.data(), ref_g.size() * sizeof(__nv_bfloat16)) == 0);
    if (hd == 256) {
      verify_graph_capture_parity(ctx.stream.get(), run_split, d_q, [&]() { d_g.poison_nan(ctx.stream.get()); });
    }
  }

  // 2. mul_sigmoid_inplace (aligned + odd)
  for (std::size_t count : {std::size_t{4096}, std::size_t{137}}) {
    const auto h_x = randn_bf16(rng, count, 1.2);
    const auto h_g = randn_bf16(rng, count, 1.5);
    std::vector<double> ref(count);
    for (std::size_t i = 0; i < count; ++i) ref[i] = to_f64(h_x[i]) * sigmoid_f64(to_f64(h_g[i]));

    auto d_x = DeviceArray<__nv_bfloat16>::guarded(count);
    DeviceArray<__nv_bfloat16> d_g(h_g);
    d_x.upload(h_x);
    qops::mul_sigmoid_inplace(d_x.get(), d_g.get(), count, ctx.stream.get());
    ctx.sync();
    d_x.check_guards("mul_sigmoid_inplace");
    const auto got = d_x.download();
    TELA_TEST_CHECK(rel_l2(got, ref) <= 2e-3);
  }

  // 3. silu_mul (aligned + odd + graph parity)
  for (std::size_t count : {std::size_t{8192}, std::size_t{253}}) {
    const auto h_g = randn_bf16(rng, count, 1.2);
    const auto h_u = randn_bf16(rng, count, 1.1);
    std::vector<double> ref(count);
    for (std::size_t i = 0; i < count; ++i) ref[i] = silu_f64(to_f64(h_g[i])) * to_f64(h_u[i]);

    DeviceArray<__nv_bfloat16> d_g(h_g);
    DeviceArray<__nv_bfloat16> d_u(h_u);
    auto d_out = DeviceArray<__nv_bfloat16>::guarded(count);
    auto run_sm = [&]() { qops::silu_mul(d_g.get(), d_u.get(), d_out.get(), count, ctx.stream.get()); };
    d_out.poison_nan(ctx.stream.get());
    run_sm();
    ctx.sync();
    d_out.check_guards("silu_mul");
    TELA_TEST_CHECK(rel_l2(d_out.download(), ref) <= 2e-3);
    if (count == 8192) verify_graph_capture_parity(ctx.stream.get(), run_sm, d_out, []() {});
  }

  // 4. qk_norm_rope_neox (head_dim=256, rotary_dim=64, check [64:256] unrotated + graph parity)
  {
    const int tokens = 19;
    const int heads = 8;
    const int head_dim = 256;
    const int rotary_dim = 64;
    const float eps = 1e-6f;
    const float theta = 10000000.0f;

    const auto h_x = randn_bf16(rng, sz(tokens, heads, head_dim), 1.0);
    const auto h_w = rand_uniform_vec(rng, static_cast<std::size_t>(head_dim), 0.7, 1.3);

    std::vector<double> ref(h_x.size(), 0.0);
    std::vector<__nv_bfloat16> ref_unrot_tail(h_x.size());
    const int half = rotary_dim / 2;
    for (int t = 0; t < tokens; ++t) {
      for (int h = 0; h < heads; ++h) {
        const std::size_t base = (sz(t, heads) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(head_dim);
        double ss = 0.0;
        for (int d = 0; d < head_dim; ++d) {
          const double v = to_f64(h_x[base + static_cast<std::size_t>(d)]);
          ss += v * v;
        }
        const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(head_dim) + static_cast<double>(eps));
        std::vector<double> normed(static_cast<std::size_t>(head_dim));
        for (int d = 0; d < head_dim; ++d) {
          const double nv =
              to_f64(h_x[base + static_cast<std::size_t>(d)]) * inv_rms * static_cast<double>(h_w[static_cast<std::size_t>(d)]);
          const __nv_bfloat16 nb = __float2bfloat16_rn(static_cast<float>(nv));
          normed[static_cast<std::size_t>(d)] = to_f64(nb);
          ref_unrot_tail[base + static_cast<std::size_t>(d)] = nb;
        }
        for (int i = 0; i < half; ++i) {
          const double freq = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(i) / static_cast<double>(rotary_dim));
          const double ang = static_cast<double>(t) * freq;
          const double c = std::cos(ang);
          const double s = std::sin(ang);
          const double x0 = normed[static_cast<std::size_t>(i)];
          const double x1 = normed[static_cast<std::size_t>(i + half)];
          ref[base + static_cast<std::size_t>(i)] = x0 * c - x1 * s;
          ref[base + static_cast<std::size_t>(i + half)] = x0 * s + x1 * c;
        }
        for (int d = rotary_dim; d < head_dim; ++d) {
          ref[base + static_cast<std::size_t>(d)] = normed[static_cast<std::size_t>(d)];
        }
      }
    }

    auto d_x = DeviceArray<__nv_bfloat16>::guarded(h_x.size());
    DeviceArray<float> d_w(h_w);
    d_x.upload(h_x);
    qops::qk_norm_rope_neox(d_x.get(), d_w.get(), tokens, heads, head_dim, rotary_dim, eps, theta, 0,
                            ctx.stream.get());
    ctx.sync();
    d_x.check_guards("qk_norm_rope_neox");
    const auto got = d_x.download();
    const double rl2 = rel_l2(got, ref);
    std::printf("qk_norm_rope_neox: rel_l2=%.6f\n", rl2);
    TELA_TEST_CHECK(rl2 <= 2e-3);

    // Verify graph capture parity (copy clean input -> run in-place inside graph).
    DeviceArray<__nv_bfloat16> d_src(h_x);
    auto d_dst = DeviceArray<__nv_bfloat16>::guarded(h_x.size());
    auto run_rope_graph = [&]() {
      CUDA_CHECK(cudaMemcpyAsync(d_dst.get(), d_src.get(), h_x.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, ctx.stream.get()));
      qops::qk_norm_rope_neox(d_dst.get(), d_w.get(), tokens, heads, head_dim, rotary_dim, eps, theta, 0,
                              ctx.stream.get());
    };
    verify_graph_capture_parity(ctx.stream.get(), run_rope_graph, d_dst, []() {});

    // 5. qk_norm_rope_neox 3D interleaved M-RoPE (section=[11,11,10], head_dim=256, rotary_dim=64).
    std::vector<std::int32_t> pos_t(static_cast<std::size_t>(tokens));
    std::vector<std::int32_t> pos_h(static_cast<std::size_t>(tokens));
    std::vector<std::int32_t> pos_w(static_cast<std::size_t>(tokens));
    for (int t = 0; t < tokens; ++t) {
      pos_t[static_cast<std::size_t>(t)] = (t < 4) ? t : 4;
      pos_h[static_cast<std::size_t>(t)] = (t < 4) ? t : (4 + (t - 4) / 3);
      pos_w[static_cast<std::size_t>(t)] = (t < 4) ? t : (4 + (t - 4) % 3);
    }
    std::vector<double> ref3d(h_x.size(), 0.0);
    for (int t = 0; t < tokens; ++t) {
      for (int h = 0; h < heads; ++h) {
        const std::size_t base = (std::size_t(t) * heads + h) * head_dim;
        double ss = 0.0;
        for (int d = 0; d < head_dim; ++d) {
          const double v = to_f64(h_x[base + static_cast<std::size_t>(d)]);
          ss += v * v;
        }
        const double inv = 1.0 / std::sqrt(ss / double(head_dim) + double(eps));
        std::vector<double> normed(head_dim);
        for (int d = 0; d < head_dim; ++d) {
          const float nf = static_cast<float>(to_f64(h_x[base + static_cast<std::size_t>(d)]) * inv *
                                              double(h_w[static_cast<std::size_t>(d)]));
          normed[static_cast<std::size_t>(d)] = to_f64(__float2bfloat16_rn(nf));
        }
        const int half = rotary_dim / 2;
        for (int j = 0; j < half; ++j) {
          const int p = (j < 33 && (j % 3) == 1) ? pos_h[static_cast<std::size_t>(t)]
                      : (j < 30 && (j % 3) == 2) ? pos_w[static_cast<std::size_t>(t)]
                                                 : pos_t[static_cast<std::size_t>(t)];
          const double inv_f = std::pow(double(theta), -2.0 * double(j) / double(rotary_dim));
          const double ang = double(p) * inv_f;
          const double c = std::cos(ang);
          const double s = std::sin(ang);
          const double x0 = normed[static_cast<std::size_t>(j)];
          const double x1 = normed[static_cast<std::size_t>(j + half)];
          ref3d[base + static_cast<std::size_t>(j)] = x0 * c - x1 * s;
          ref3d[base + static_cast<std::size_t>(j + half)] = x0 * s + x1 * c;
        }
        for (int d = rotary_dim; d < head_dim; ++d) {
          ref3d[base + static_cast<std::size_t>(d)] = normed[static_cast<std::size_t>(d)];
        }
      }
    }
    DeviceArray<std::int32_t> d_pt(pos_t), d_ph(pos_h), d_pw(pos_w);
    d_x.upload(h_x);
    qops::qk_norm_rope_neox(d_x.get(), d_w.get(), tokens, heads, head_dim, rotary_dim, eps, theta, 0,
                            ctx.stream.get(), d_pt.get(), d_ph.get(), d_pw.get(), {11, 11, 10});
    ctx.sync();
    d_x.check_guards("qk_norm_rope_neox_3d");
    const double rl2_3d = rel_l2(d_x.download(), ref3d);
    std::printf("qk_norm_rope_neox_3d: rel_l2=%.6f\n", rl2_3d);
    TELA_TEST_CHECK(rl2_3d <= 2e-3);
    TELA_TEST_CHECK(!::check::error_of([&] {
                       qops::qk_norm_rope_neox(d_x.get(), d_w.get(), tokens, heads, head_dim, rotary_dim, eps, theta, 0,
                                               ctx.stream.get(), d_pt.get(), d_ph.get(), d_pw.get(), {10, 10, 10});
                     }).empty());
    TELA_TEST_CHECK(!::check::error_of([&] {
                       qops::qk_norm_rope_neox(d_x.get(), d_w.get(), tokens, heads, head_dim, rotary_dim, eps, theta, 0,
                                               ctx.stream.get(), d_pt.get(), d_ph.get(), d_pw.get(), {-1, 16, 17});
                     }).empty());

    // 5b. qk_norm_rope_neox dispatch-tier matrix: SubWarp=8, SubWarp=16, rotary_dim=0, norm_w=nullptr, scalar fallback.
    struct RopeCase {
      int hd;
      int rd;
      bool with_norm;
    };
    const RopeCase rope_cases[] = {
        {48, 32, true},    // SubWarp=8
        {96, 48, true},    // SubWarp=16
        {256, 0, true},    // rotary_dim=0 (norm only)
        {128, 64, false},  // norm_w=nullptr (rope only)
        {64, 8, true},     // scalar fallback (half=4 not divisible by 8)
    };
    for (const RopeCase& rc : rope_cases) {
      const int c_tok = 7, c_h = 4;
      const auto cx = randn_bf16(rng, sz(c_tok, c_h, rc.hd), 1.0);
      const auto cw = rand_uniform_vec(rng, static_cast<std::size_t>(rc.hd), 0.7, 1.3);
      std::vector<double> cref(cx.size(), 0.0);
      const int c_half = rc.rd / 2;
      for (int t = 0; t < c_tok; ++t) {
        for (int h = 0; h < c_h; ++h) {
          const std::size_t base = (sz(t, c_h) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(rc.hd);
          std::vector<double> normed(static_cast<std::size_t>(rc.hd));
          if (rc.with_norm) {
            double ss = 0.0;
            for (int d = 0; d < rc.hd; ++d) {
              const double v = to_f64(cx[base + static_cast<std::size_t>(d)]);
              ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / double(rc.hd) + double(eps));
            for (int d = 0; d < rc.hd; ++d) {
              const float nf = static_cast<float>(to_f64(cx[base + static_cast<std::size_t>(d)]) * inv *
                                                  double(cw[static_cast<std::size_t>(d)]));
              normed[static_cast<std::size_t>(d)] = to_f64(__float2bfloat16_rn(nf));
            }
          } else {
            for (int d = 0; d < rc.hd; ++d) normed[static_cast<std::size_t>(d)] = to_f64(cx[base + static_cast<std::size_t>(d)]);
          }
          for (int i = 0; i < c_half; ++i) {
            const double ang = double(t) * std::pow(double(theta), -2.0 * double(i) / double(rc.rd));
            const double c = std::cos(ang), s = std::sin(ang);
            const double x0 = normed[static_cast<std::size_t>(i)];
            const double x1 = normed[static_cast<std::size_t>(i + c_half)];
            cref[base + static_cast<std::size_t>(i)] = x0 * c - x1 * s;
            cref[base + static_cast<std::size_t>(i + c_half)] = x0 * s + x1 * c;
          }
          for (int d = rc.rd; d < rc.hd; ++d) cref[base + static_cast<std::size_t>(d)] = normed[static_cast<std::size_t>(d)];
        }
      }
      auto d_cx = DeviceArray<__nv_bfloat16>::guarded(cx.size());
      DeviceArray<float> d_cw(cw);
      d_cx.upload(cx);
      qops::qk_norm_rope_neox(d_cx.get(), rc.with_norm ? d_cw.get() : nullptr, c_tok, c_h, rc.hd, rc.rd, eps, theta, 0,
                              ctx.stream.get());
      ctx.sync();
      d_cx.check_guards("qk_norm_rope_neox_matrix");
      const double c_rl2 = rel_l2(d_cx.download(), cref);
      TELA_TEST_CHECK(c_rl2 <= 2e-3);
    }

    // 6. add_bias_inplace (vec8 aligned + unaligned scalar tail).
    for (int cols : {72, 75}) {
      const auto bx_h = randn_bf16(rng, sz(tokens, cols), 1.0);
      const auto bb_h = randn_bf16(rng, static_cast<std::size_t>(cols), 0.5);
      std::vector<double> bref(bx_h.size());
      for (int r = 0; r < tokens; ++r) {
        for (int c = 0; c < cols; ++c) {
          bref[sz(r, cols) + static_cast<std::size_t>(c)] =
              to_f64(bx_h[sz(r, cols) + static_cast<std::size_t>(c)]) + to_f64(bb_h[static_cast<std::size_t>(c)]);
        }
      }
      auto d_bx = DeviceArray<__nv_bfloat16>::guarded(bx_h.size());
      DeviceArray<__nv_bfloat16> d_bb(bb_h);
      d_bx.upload(bx_h);
      qops::add_bias_inplace(d_bx.get(), d_bb.get(), tokens, cols, ctx.stream.get());
      ctx.sync();
      d_bx.check_guards("add_bias_inplace");
      TELA_TEST_CHECK(rel_l2(d_bx.download(), bref) <= 5e-3);
    }
  }
}

std::string make_minimal_tokenizer_json() {
  nlohmann::json vocab = nlohmann::json::object();
  int next_cp = 256;
  int id = 0;
  auto cp_to_utf8 = [](int cp) {
    std::string s;
    if (cp < 0x80) {
      s.push_back(static_cast<char>(cp));
    } else {
      s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
  };
  int b2c[256];
  for (int b = 0; b < 256; ++b) {
    const bool vis = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    b2c[b] = vis ? b : next_cp++;
    vocab[cp_to_utf8(b2c[b])] = id++;
  }
  auto enc = [&](std::string_view raw) {
    std::string out;
    for (unsigned char c : raw) out += cp_to_utf8(b2c[c]);
    return out;
  };
  vocab[enc("\nY")] = id++;
  nlohmann::json merges = nlohmann::json::array({enc("\n") + " " + enc("Y")});
  nlohmann::json added = nlohmann::json::array({
      {{"id", id++}, {"content", "<|im_start|>"}, {"special", true}},
      {{"id", id++}, {"content", "<|im_end|>"}, {"special", true}},
  });
  nlohmann::json root = {
      {"version", "1.0"},
      {"added_tokens", added},
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         nlohmann::json::array({
             {{"type", "Split"},
              {"pattern",
               {{"Regex",
                 "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}"
                 "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}},
              {"behavior", "Isolated"}},
             {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"use_regex", false}},
         })}}},
      {"decoder", {{"type", "ByteLevel"}}},
      {"model", {{"type", "BPE"}, {"vocab", vocab}, {"merges", merges}}},
  };
  return root.dump();
}

std::vector<double> linear_f64(const std::vector<double>& x, const std::vector<__nv_bfloat16>& w, int m, int n, int k) {
  std::vector<double> y(sz(m, n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      double acc = 0.0;
      for (int i = 0; i < k; ++i) {
        acc += x[sz(r, k) + static_cast<std::size_t>(i)] * to_f64(w[sz(c, k) + static_cast<std::size_t>(i)]);
      }
      y[sz(r, n) + static_cast<std::size_t>(c)] = acc;
    }
  }
  return y;
}

std::vector<double> rms_norm_f64(const std::vector<double>& x, const std::vector<float>& w, int rows, int cols,
                                 float eps, bool add_one) {
  std::vector<double> y(sz(rows, cols), 0.0);
  for (int r = 0; r < rows; ++r) {
    double ss = 0.0;
    for (int c = 0; c < cols; ++c) {
      const double v = x[sz(r, cols) + static_cast<std::size_t>(c)];
      ss += v * v;
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(cols) + static_cast<double>(eps));
    for (int c = 0; c < cols; ++c) {
      const double weight = static_cast<double>(w[static_cast<std::size_t>(c)]) + (add_one ? 1.0 : 0.0);
      y[sz(r, cols) + static_cast<std::size_t>(c)] = x[sz(r, cols) + static_cast<std::size_t>(c)] * inv * weight;
    }
  }
  return y;
}

std::vector<__nv_bfloat16> to_bf16_vec(const std::vector<double>& v) {
  std::vector<__nv_bfloat16> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = __float2bfloat16_rn(static_cast<float>(v[i]));
  return out;
}

void test_mini_qwen35_encoder_and_eviction(const GpuContext& ctx) {
  constexpr int num_layers = 4;
  constexpr int hidden = 256;
  constexpr int inter = 512;
  constexpr int vocab = 320;
  constexpr int q_heads = 4;
  constexpr int kv_heads = 2;
  constexpr int head_dim = 256;
  constexpr int rotary_dim = 64;
  constexpr int gdn_k_heads = 2;
  constexpr int gdn_v_heads = 4;
  constexpr int gdn_head_dim = 128;
  constexpr int gdn_conv_k = 4;
  constexpr float eps = 1e-6f;
  constexpr float rope_theta = 10000000.0f;

  const int gdn_qkv_dim = (2 * gdn_k_heads + gdn_v_heads) * gdn_head_dim;
  const int gdn_val_dim = gdn_v_heads * gdn_head_dim;
  const int q_dim = q_heads * head_dim;
  const int kv_dim = kv_heads * head_dim;

  const ::check::ScratchDir tmp("tela_qwen35_mini");
  Rng rng(0x35C0FFEEULL);

  struct StoredTensor {
    std::string name;
    tela::Dtype dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::byte> bytes;
  };
  std::vector<StoredTensor> store;
  auto push_bf16 = [&](std::string name, std::vector<std::int64_t> shape, const std::vector<__nv_bfloat16>& data) {
    std::vector<std::byte> raw(data.size() * sizeof(__nv_bfloat16));
    std::memcpy(raw.data(), data.data(), raw.size());
    store.push_back({std::move(name), tela::Dtype::bf16, std::move(shape), std::move(raw)});
  };
  auto push_f32 = [&](std::string name, std::vector<std::int64_t> shape, const std::vector<float>& data) {
    std::vector<std::byte> raw(data.size() * sizeof(float));
    std::memcpy(raw.data(), data.data(), raw.size());
    store.push_back({std::move(name), tela::Dtype::f32, std::move(shape), std::move(raw)});
  };

  const std::string pfx = "model.language_model.";
  const auto emb_w = randn_bf16(rng, sz(vocab, hidden), 0.25);
  push_bf16(pfx + "embed_tokens.weight", {vocab, hidden}, emb_w);
  // Large final_norm weight (+4.0 -> effective 5.0) so applying it to feature tap fails loudly.
  const std::vector<float> final_norm_w(static_cast<std::size_t>(hidden), 4.0f);
  push_f32(pfx + "norm.weight", {hidden}, final_norm_w);

  struct MiniLayerRef {
    bool is_gdn = true;
    std::vector<float> input_norm, post_norm;
    std::vector<__nv_bfloat16> qkv, z, a, b, gdn_out;
    std::vector<float> conv_w, a_log, dt_bias, gdn_norm;
    std::vector<__nv_bfloat16> q_proj, k_proj, v_proj, o_proj;
    std::vector<float> q_norm, k_norm;
    std::vector<__nv_bfloat16> mlp_gate, mlp_up, mlp_down;
  };
  std::vector<MiniLayerRef> layers(num_layers);

  const double w_scale = 0.05;
  for (int l = 0; l < num_layers; ++l) {
    MiniLayerRef& lr = layers[static_cast<std::size_t>(l)];
    lr.is_gdn = (l != 3);
    const std::string lp = pfx + "layers." + std::to_string(l) + ".";
    lr.input_norm = randn(rng, static_cast<std::size_t>(hidden), 0.08);
    lr.post_norm = randn(rng, static_cast<std::size_t>(hidden), 0.08);
    push_f32(lp + "input_layernorm.weight", {hidden}, lr.input_norm);
    push_f32(lp + "post_attention_layernorm.weight", {hidden}, lr.post_norm);

    if (lr.is_gdn) {
      const std::string gp = lp + "linear_attn.";
      lr.qkv = randn_bf16(rng, sz(gdn_qkv_dim, hidden), w_scale);
      lr.z = randn_bf16(rng, sz(gdn_val_dim, hidden), w_scale);
      lr.a = randn_bf16(rng, sz(gdn_v_heads, hidden), w_scale);
      lr.b = randn_bf16(rng, sz(gdn_v_heads, hidden), w_scale);
      lr.gdn_out = randn_bf16(rng, sz(hidden, gdn_val_dim), w_scale);
      lr.conv_w = randn(rng, sz(gdn_qkv_dim, gdn_conv_k), 0.25);
      lr.a_log = rand_uniform_vec(rng, static_cast<std::size_t>(gdn_v_heads), -2.5, -0.5);
      lr.dt_bias = randn(rng, static_cast<std::size_t>(gdn_v_heads), 0.3);
      lr.gdn_norm = rand_uniform_vec(rng, static_cast<std::size_t>(gdn_head_dim), 0.8, 1.2);
      push_bf16(gp + "in_proj_qkv.weight", {gdn_qkv_dim, hidden}, lr.qkv);
      push_bf16(gp + "in_proj_z.weight", {gdn_val_dim, hidden}, lr.z);
      push_bf16(gp + "in_proj_a.weight", {gdn_v_heads, hidden}, lr.a);
      push_bf16(gp + "in_proj_b.weight", {gdn_v_heads, hidden}, lr.b);
      push_bf16(gp + "out_proj.weight", {hidden, gdn_val_dim}, lr.gdn_out);
      push_f32(gp + "conv1d.weight", {gdn_qkv_dim, 1, gdn_conv_k}, lr.conv_w);
      push_f32(gp + "A_log", {gdn_v_heads}, lr.a_log);
      push_f32(gp + "dt_bias", {gdn_v_heads}, lr.dt_bias);
      push_f32(gp + "norm.weight", {gdn_head_dim}, lr.gdn_norm);
    } else {
      const std::string ap = lp + "self_attn.";
      lr.q_proj = randn_bf16(rng, sz(2 * q_dim, hidden), w_scale);
      lr.k_proj = randn_bf16(rng, sz(kv_dim, hidden), w_scale);
      lr.v_proj = randn_bf16(rng, sz(kv_dim, hidden), w_scale);
      lr.o_proj = randn_bf16(rng, sz(hidden, q_dim), w_scale);
      lr.q_norm = randn(rng, static_cast<std::size_t>(head_dim), 0.08);
      lr.k_norm = randn(rng, static_cast<std::size_t>(head_dim), 0.08);
      push_bf16(ap + "q_proj.weight", {2 * q_dim, hidden}, lr.q_proj);
      push_bf16(ap + "k_proj.weight", {kv_dim, hidden}, lr.k_proj);
      push_bf16(ap + "v_proj.weight", {kv_dim, hidden}, lr.v_proj);
      push_bf16(ap + "o_proj.weight", {hidden, q_dim}, lr.o_proj);
      push_f32(ap + "q_norm.weight", {head_dim}, lr.q_norm);
      push_f32(ap + "k_norm.weight", {head_dim}, lr.k_norm);
    }

    const std::string mp = lp + "mlp.";
    lr.mlp_gate = randn_bf16(rng, sz(inter, hidden), w_scale);
    lr.mlp_up = randn_bf16(rng, sz(inter, hidden), w_scale);
    lr.mlp_down = randn_bf16(rng, sz(hidden, inter), w_scale);
    push_bf16(mp + "gate_proj.weight", {inter, hidden}, lr.mlp_gate);
    push_bf16(mp + "up_proj.weight", {inter, hidden}, lr.mlp_up);
    push_bf16(mp + "down_proj.weight", {hidden, inter}, lr.mlp_down);
  }

  std::vector<std::pair<std::string, tela::TensorView>> views;
  views.reserve(store.size());
  for (const StoredTensor& st : store) {
    views.push_back({st.name, tela::TensorView{st.dtype, st.shape, st.bytes.data(), st.bytes.size(), 0}});
  }
  const fs::path ckpt_path = tmp.dir / "model.safetensors";
  tela::write_safetensors(ckpt_path, views);

  nlohmann::json cfg_json = {
      {"text_config",
       {{"num_hidden_layers", num_layers},
        {"hidden_size", hidden},
        {"intermediate_size", inter},
        {"vocab_size", vocab},
        {"num_attention_heads", q_heads},
        {"num_key_value_heads", kv_heads},
        {"head_dim", head_dim},
        {"full_attention_interval", 4},
        {"attn_output_gate", true},
        {"rms_norm_eps", eps},
        {"linear_num_key_heads", gdn_k_heads},
        {"linear_num_value_heads", gdn_v_heads},
        {"linear_key_head_dim", gdn_head_dim},
        {"linear_conv_kernel_dim", gdn_conv_k},
        {"rope_parameters", {{"rope_theta", rope_theta}, {"partial_rotary_factor", 0.25}}}}}};
  {
    std::ofstream f(tmp.dir / "config.json");
    f << cfg_json.dump(2);
  }
  {
    std::ofstream f(tmp.dir / "tokenizer.json");
    f << make_minimal_tokenizer_json();
  }

  auto ledger_owned_bytes = []() -> std::size_t {
    std::size_t total = 0;
    for (const auto& lim : tela::cuda::memory_ledger().snapshot().limits) {
      if (lim.resource.kind == tela::admission::ResourceKind::device) total += lim.account.owned_bytes;
    }
    return total;
  };
  const std::size_t ledger_live_before = ledger_owned_bytes();
  {
    auto enc = tela::qwen35::Encoder::open(ckpt_path);
    TELA_TEST_CHECK(enc != nullptr);
    TELA_TEST_EQ(enc->config().num_layers, num_layers);
    TELA_TEST_EQ(enc->default_feature_layer(), num_layers - 3);
    TELA_TEST_CHECK(enc->tokenizer() != nullptr);

    // Verify encode_parts keeps "User Prompt:\n" boundary intact without merging "\n" + "Y".
    std::vector<std::int32_t> part_ids;
    const std::array<seppia::text::TextPart, 2> parts = {{
        {"User Prompt:\n", false},
        {"You", false},
    }};
    enc->tokenizer()->encode_parts(parts, part_ids);
    const std::vector<std::int32_t> part0 = enc->tokenizer()->encode("User Prompt:\n", false);
    const std::vector<std::int32_t> part1 = enc->tokenizer()->encode("You", false);
    TELA_TEST_EQ(part_ids.size(), part0.size() + part1.size());
    TELA_TEST_CHECK(std::equal(part0.begin(), part0.end(), part_ids.begin()));
    TELA_TEST_CHECK(std::equal(part1.begin(), part1.end(), part_ids.begin() + static_cast<std::ptrdiff_t>(part0.size())));

    const std::vector<std::int32_t> ids = {1, 5, 17, 42, 63, 7, 19, 100, 211};
    const int tokens = static_cast<int>(ids.size());

    auto round_bf16 = [](std::vector<double> v) {
      for (double& x : v) x = to_f64(__float2bfloat16_rn(static_cast<float>(x)));
      return v;
    };
    auto run_ref = [&](bool quant_intermediates) {
      std::vector<double> h_ref(sz(tokens, hidden), 0.0);
      for (int t = 0; t < tokens; ++t) {
        for (int d = 0; d < hidden; ++d) {
          h_ref[sz(t, hidden) + static_cast<std::size_t>(d)] =
              to_f64(emb_w[sz(ids[static_cast<std::size_t>(t)], hidden) + static_cast<std::size_t>(d)]);
        }
      }
      std::vector<std::vector<double>> out_refs(num_layers);
      for (int l = 0; l < num_layers; ++l) {
        const MiniLayerRef& lr = layers[static_cast<std::size_t>(l)];
        auto xn = rms_norm_f64(h_ref, lr.input_norm, tokens, hidden, eps, true);
        if (quant_intermediates) xn = round_bf16(std::move(xn));
        std::vector<double> attn_delta;
        if (lr.is_gdn) {
          const auto qkv = to_bf16_vec(linear_f64(xn, lr.qkv, tokens, gdn_qkv_dim, hidden));
          const auto z = to_bf16_vec(linear_f64(xn, lr.z, tokens, gdn_val_dim, hidden));
          const auto a = to_bf16_vec(linear_f64(xn, lr.a, tokens, gdn_v_heads, hidden));
          const auto b = to_bf16_vec(linear_f64(xn, lr.b, tokens, gdn_v_heads, hidden));
          const GdnRefOut g = gdn_prefill_f64_oracle(qkv, lr.conv_w, a, b, lr.a_log, lr.dt_bias, z, lr.gdn_norm, tokens,
                                                     gdn_k_heads, gdn_v_heads, gdn_head_dim, gdn_conv_k, eps, false,
                                                     false, sgd::GateAct::silu);
          auto gated = quant_intermediates ? round_bf16(g.gated) : g.gated;
          attn_delta = linear_f64(gated, lr.gdn_out, tokens, hidden, gdn_val_dim);
        } else {
          auto qg = linear_f64(xn, lr.q_proj, tokens, 2 * q_dim, hidden);
          auto k_raw = linear_f64(xn, lr.k_proj, tokens, kv_dim, hidden);
          auto v_raw = linear_f64(xn, lr.v_proj, tokens, kv_dim, hidden);
          if (quant_intermediates) {
            qg = round_bf16(std::move(qg));
            k_raw = round_bf16(std::move(k_raw));
            v_raw = round_bf16(std::move(v_raw));
          }
          std::vector<double> q(sz(tokens, q_dim), 0.0);
          std::vector<double> gate(sz(tokens, q_dim), 0.0);
          for (int t = 0; t < tokens; ++t) {
            for (int hd = 0; hd < q_heads; ++hd) {
              for (int d = 0; d < head_dim; ++d) {
                const std::size_t dst = (sz(t, q_heads) + static_cast<std::size_t>(hd)) * static_cast<std::size_t>(head_dim) + static_cast<std::size_t>(d);
                const std::size_t src = (sz(t, q_heads) + static_cast<std::size_t>(hd)) * static_cast<std::size_t>(2 * head_dim) + static_cast<std::size_t>(d);
                q[dst] = qg[src];
                gate[dst] = qg[src + static_cast<std::size_t>(head_dim)];
              }
            }
          }
          auto norm_and_rope = [&](std::vector<double>& buf, const std::vector<float>& nw, int nheads) {
            const int half = rotary_dim / 2;
            for (int t = 0; t < tokens; ++t) {
              for (int hd = 0; hd < nheads; ++hd) {
                const std::size_t base = (sz(t, nheads) + static_cast<std::size_t>(hd)) * static_cast<std::size_t>(head_dim);
                double ss = 0.0;
                for (int d = 0; d < head_dim; ++d) ss += buf[base + static_cast<std::size_t>(d)] * buf[base + static_cast<std::size_t>(d)];
                const double inv = 1.0 / std::sqrt(ss / static_cast<double>(head_dim) + static_cast<double>(eps));
                for (int d = 0; d < head_dim; ++d) {
                  buf[base + static_cast<std::size_t>(d)] *= inv * (static_cast<double>(nw[static_cast<std::size_t>(d)]) + 1.0);
                }
                for (int i = 0; i < half; ++i) {
                  const double freq = std::pow(static_cast<double>(rope_theta), -2.0 * static_cast<double>(i) / static_cast<double>(rotary_dim));
                  const double ang = static_cast<double>(t) * freq;
                  const double c = std::cos(ang);
                  const double s = std::sin(ang);
                  const double x0 = buf[base + static_cast<std::size_t>(i)];
                  const double x1 = buf[base + static_cast<std::size_t>(i + half)];
                  buf[base + static_cast<std::size_t>(i)] = x0 * c - x1 * s;
                  buf[base + static_cast<std::size_t>(i + half)] = x0 * s + x1 * c;
                }
              }
            }
          };
          norm_and_rope(q, lr.q_norm, q_heads);
          auto k = k_raw;
          norm_and_rope(k, lr.k_norm, kv_heads);
          if (quant_intermediates) {
            q = round_bf16(std::move(q));
            k = round_bf16(std::move(k));
          }

          std::vector<double> attn_out(sz(tokens, q_dim), 0.0);
          const int gqa = q_heads / kv_heads;
          const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
          for (int t = 0; t < tokens; ++t) {
            for (int h = 0; h < q_heads; ++h) {
              const int kh = h / gqa;
              std::vector<double> scores(static_cast<std::size_t>(t + 1), 0.0);
              double mx = -1e30;
              for (int s = 0; s <= t; ++s) {
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                  dot += q[(sz(t, q_heads) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(head_dim) + static_cast<std::size_t>(d)] *
                         k[(sz(s, kv_heads) + static_cast<std::size_t>(kh)) * static_cast<std::size_t>(head_dim) + static_cast<std::size_t>(d)];
                }
                scores[static_cast<std::size_t>(s)] = dot * scale;
                mx = std::max(mx, scores[static_cast<std::size_t>(s)]);
              }
              double sum = 0.0;
              for (double& sc : scores) { sc = std::exp(sc - mx); sum += sc; }
              for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int s = 0; s <= t; ++s) {
                  acc += (scores[static_cast<std::size_t>(s)] / sum) *
                         v_raw[(sz(s, kv_heads) + static_cast<std::size_t>(kh)) * static_cast<std::size_t>(head_dim) + static_cast<std::size_t>(d)];
                }
                const std::size_t oidx = (sz(t, q_heads) + static_cast<std::size_t>(h)) * static_cast<std::size_t>(head_dim) + static_cast<std::size_t>(d);
                attn_out[oidx] = acc * sigmoid_f64(gate[oidx]);
              }
            }
          }
          if (quant_intermediates) attn_out = round_bf16(std::move(attn_out));
          attn_delta = linear_f64(attn_out, lr.o_proj, tokens, hidden, q_dim);
        }
        if (quant_intermediates) attn_delta = round_bf16(std::move(attn_delta));
        for (std::size_t i = 0; i < h_ref.size(); ++i) h_ref[i] += attn_delta[i];
        if (quant_intermediates) h_ref = round_bf16(std::move(h_ref));

        auto pn = rms_norm_f64(h_ref, lr.post_norm, tokens, hidden, eps, true);
        if (quant_intermediates) pn = round_bf16(std::move(pn));
        auto mg = linear_f64(pn, lr.mlp_gate, tokens, inter, hidden);
        auto mu = linear_f64(pn, lr.mlp_up, tokens, inter, hidden);
        if (quant_intermediates) {
          mg = round_bf16(std::move(mg));
          mu = round_bf16(std::move(mu));
        }
        std::vector<double> mid(sz(tokens, inter), 0.0);
        for (std::size_t i = 0; i < mid.size(); ++i) mid[i] = silu_f64(mg[i]) * mu[i];
        if (quant_intermediates) mid = round_bf16(std::move(mid));
        auto md = linear_f64(mid, lr.mlp_down, tokens, hidden, inter);
        if (quant_intermediates) md = round_bf16(std::move(md));
        for (std::size_t i = 0; i < h_ref.size(); ++i) h_ref[i] += md[i];
        if (quant_intermediates) h_ref = round_bf16(std::move(h_ref));
        out_refs[static_cast<std::size_t>(l)] = h_ref;
      }
      return out_refs;
    };
    const auto layer_refs = run_ref(false);
    const auto layer_refs_bf16 = run_ref(true);

    // Encode all 4 layers to inspect layer-by-layer parity against FP64 reference.
    const std::array<int, 4> tap_layers = {0, enc->default_feature_layer(), 2, num_layers - 1};
    const auto out_res = enc->encode({ids, tap_layers, false}, ctx.stream.get());
    TELA_TEST_EQ(out_res.tokens, tokens);
    TELA_TEST_EQ(out_res.hidden, hidden);
    TELA_TEST_EQ(out_res.taps.size(), 4u);
    TELA_TEST_CHECK(!enc->is_streamed());

    for (int l = 0; l < num_layers; ++l) {
      const double f64_err =
          rel_l2(out_res.taps[static_cast<std::size_t>(l)], layer_refs[static_cast<std::size_t>(l)]);
      const double bf16_err =
          rel_l2(out_res.taps[static_cast<std::size_t>(l)], layer_refs_bf16[static_cast<std::size_t>(l)]);
      std::printf("mini_qwen35 resident L%d: vs_f64=%.5f vs_bf16_staged=%.5f\n", l, f64_err, bf16_err);
    }
    const double tap0_rl2 = rel_l2(out_res.taps[0], layer_refs[0]);
    const double tap1_rl2 = rel_l2(out_res.taps[1], layer_refs[1]);
    const double tap3_rl2 = rel_l2(out_res.taps[3], layer_refs[3]);
    TELA_TEST_CHECK(tap0_rl2 <= 1.2e-2);
    TELA_TEST_CHECK(tap1_rl2 <= 2.0e-2);
    TELA_TEST_CHECK(tap3_rl2 <= 3.0e-2);

    // Prove trailing final_norm is NOT applied on default feature tap.
    const std::array<int, 1> feat_only = {enc->default_feature_layer()};
    const auto out_normed = enc->encode({ids, feat_only, true}, ctx.stream.get());
    const double normed_vs_raw = rel_l2(out_normed.taps[0], layer_refs[1]);
    std::printf("mini_qwen35 trailing_norm check: rel_l2=%.4f (expect > 0.5)\n", normed_vs_raw);
    TELA_TEST_CHECK(normed_vs_raw > 0.5);

    // Force layer-streamed mode via tight VRAM budget and verify bit-exact parity with resident mode!
    enc->set_vram_budget(1u);
    const auto out_streamed = enc->encode({ids, tap_layers, false}, ctx.stream.get());
    TELA_TEST_CHECK(enc->is_streamed());
    for (int l = 0; l < num_layers; ++l) {
      TELA_TEST_CHECK(std::memcmp(out_streamed.taps[static_cast<std::size_t>(l)].data(),
                                  out_res.taps[static_cast<std::size_t>(l)].data(),
                                  out_res.taps[static_cast<std::size_t>(l)].size() * sizeof(__nv_bfloat16)) == 0);
    }

    // 100% VRAM eviction check (after one-time process-global cuBLASLt handle init,
    // verify a full reload -> resident -> streamed -> evict cycle leaks 0 bytes!)
    enc->evict();
    TELA_TEST_EQ(enc->vram_bytes(), 0u);
    TELA_TEST_EQ(ledger_owned_bytes(), ledger_live_before);

    VramScope vram;
    std::size_t free_before = 0, total_mem = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total_mem));
    enc->set_vram_budget(0u);
    const auto out_res2 = enc->encode({ids, tap_layers, false}, ctx.stream.get());
    TELA_TEST_CHECK(!enc->is_streamed());
    TELA_TEST_CHECK(std::memcmp(out_res2.taps[1].data(), out_res.taps[1].data(),
                                out_res.taps[1].size() * sizeof(__nv_bfloat16)) == 0);
    enc->set_vram_budget(1u);
    const auto out_str2 = enc->encode({ids, tap_layers, false}, ctx.stream.get());
    TELA_TEST_CHECK(enc->is_streamed());
    TELA_TEST_CHECK(std::memcmp(out_str2.taps[1].data(), out_res.taps[1].data(),
                                out_res.taps[1].size() * sizeof(__nv_bfloat16)) == 0);
    enc->evict();
    TELA_TEST_EQ(enc->vram_bytes(), 0u);
    std::size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total_mem));
    vram.check_clean("mini_qwen35_eviction");
    TELA_TEST_EQ(free_after, free_before);
    TELA_TEST_EQ(ledger_owned_bytes(), ledger_live_before);
    tela::cuda::memory_ledger().verify();
    TELA_TEST_CHECK(tela::cuda::memory_ledger().snapshot().healthy);
    std::printf("mini_qwen35 eviction: delta_free_vram=%lld bytes, owned_bytes=%zu, ledger verified & healthy!\n",
                static_cast<long long>(free_after) - static_cast<long long>(free_before), ledger_owned_bytes());
  }
}

void test_qwen35_nonsquare_exl3_and_scalar_int8_plan() {
  const ::check::ScratchDir tmp("tela_qwen35_exl3_plan");
  constexpr int vocab = 64;
  constexpr int hidden = 256;
  constexpr int inter = 512;  // Non-square: rows(512) != cols(256) catches [kt, nt] swap!
  constexpr int q_heads = 2;
  constexpr int kv_heads = 1;
  constexpr int head_dim = 128;
  constexpr int q_dim = q_heads * head_dim;
  constexpr int kv_dim = kv_heads * head_dim;

  struct T {
    std::string name;
    tela::Dtype dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::byte> bytes;
  };
  std::vector<T> store;
  auto push_f32 = [&](std::string name, std::vector<std::int64_t> shape, float fill = 0.25f) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    std::vector<float> vals(n, fill);
    std::vector<std::byte> raw(n * sizeof(float));
    std::memcpy(raw.data(), vals.data(), raw.size());
    store.push_back({std::move(name), tela::Dtype::f32, std::move(shape), std::move(raw)});
  };
  auto push_bf16 = [&](std::string name, std::vector<std::int64_t> shape) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    store.push_back({std::move(name), tela::Dtype::bf16, std::move(shape), std::vector<std::byte>(n * 2u, std::byte{0})});
  };
  auto push_exl3 = [&](const std::string& stem, int rows, int cols, int bits) {
    const std::int64_t kt = cols / 16;
    const std::int64_t nt = rows / 16;
    const std::int64_t inner = 16 * bits;
    store.push_back({stem + ".trellis", tela::Dtype::i16, {kt, nt, inner},
                     std::vector<std::byte>(static_cast<std::size_t>(kt * nt * inner * 2), std::byte{0})});
    store.push_back({stem + ".suh", tela::Dtype::f16, {cols},
                     std::vector<std::byte>(static_cast<std::size_t>(cols * 2), std::byte{0})});
    store.push_back({stem + ".svh", tela::Dtype::f16, {rows},
                     std::vector<std::byte>(static_cast<std::size_t>(rows * 2), std::byte{0})});
  };
  auto push_scalar_i8 = [&](const std::string& stem, int rows, int cols, float scale) {
    store.push_back({stem + ".weight", tela::Dtype::i8, {rows, cols},
                     std::vector<std::byte>(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols),
                                            std::byte{1})});
    push_f32(stem + ".weight_scale", {1}, scale);
  };

  push_bf16("model.embed_tokens.weight", {vocab, hidden});
  push_f32("model.norm.weight", {hidden});
  const std::string lp = "model.layers.0.";
  push_f32(lp + "input_layernorm.weight", {hidden});
  push_f32(lp + "post_attention_layernorm.weight", {hidden});
  push_f32(lp + "self_attn.q_norm.weight", {head_dim});
  push_f32(lp + "self_attn.k_norm.weight", {head_dim});
  push_exl3(lp + "self_attn.q_proj", 2 * q_dim, hidden, 3);
  push_exl3(lp + "self_attn.k_proj", kv_dim, hidden, 3);
  push_scalar_i8(lp + "self_attn.v_proj", kv_dim, hidden, 0.125f);
  push_exl3(lp + "self_attn.o_proj", hidden, q_dim, 4);
  push_exl3(lp + "mlp.gate_proj", inter, hidden, 2);
  push_exl3(lp + "mlp.up_proj", inter, hidden, 3);
  push_exl3(lp + "mlp.down_proj", hidden, inter, 4);

  std::vector<std::pair<std::string, tela::TensorView>> views;
  views.reserve(store.size());
  for (const T& t : store) views.push_back({t.name, tela::TensorView{t.dtype, t.shape, t.bytes.data(), t.bytes.size()}});
  const fs::path ckpt_p = tmp.dir / "exl3_scalar_i8.safetensors";
  tela::write_safetensors(ckpt_p, views);

  const tela::checkpoint::Meta meta = tela::checkpoint::probe(ckpt_p);
  const tela::qwen35::Config cfg = tela::qwen35::Config::probe(meta);
  TELA_TEST_EQ(cfg.hidden, hidden);
  TELA_TEST_EQ(cfg.inter, inter);
  TELA_TEST_EQ(cfg.q_heads, q_heads);
  TELA_TEST_EQ(cfg.kv_heads, kv_heads);
  TELA_TEST_CHECK(cfg.has_attn_gate);

  const tela::qwen35::detail::ModelPlan plan = tela::qwen35::detail::build_model_plan(meta, cfg, 1);
  const auto& l0 = plan.layers.at(0);
  TELA_TEST_CHECK(l0.mlp_gate.format == seppia::weights::QuantFormat::exl3 && l0.mlp_gate.exl3_bits == 2);
  TELA_TEST_CHECK(l0.mlp_down.format == seppia::weights::QuantFormat::exl3 && l0.mlp_down.exl3_bits == 4);
  TELA_TEST_CHECK(l0.v_proj.format == seppia::weights::QuantFormat::int8 && l0.v_proj.broadcast_scalar_scale);

  std::vector<std::byte> staged(l0.total_bytes, std::byte{0});
  tela::qwen35::detail::stage_layer_host(meta, l0, staged.data());
  const auto* v_scales = reinterpret_cast<const float*>(staged.data() + l0.v_proj.scale_offset);
  for (int r = 0; r < kv_dim; ++r) {
    TELA_TEST_CHECK(v_scales[r] == 0.125f);
  }
  std::printf("qwen35 non-square EXL3 + scalar-INT8 plan & stage verified!\n");
}

void test_mini_qwen35_vision_and_mrope(GpuContext& ctx) {
  const ::check::ScratchDir tmp("tela_qwen35_vision_test");
  Rng rng(0x5151042ULL);
  constexpr int vocab = 64;
  constexpr int hidden = 256;
  constexpr int inter = 512;
  constexpr int q_heads = 2;
  constexpr int kv_heads = 1;
  constexpr int head_dim = 128;
  constexpr int q_dim = q_heads * head_dim;
  constexpr int kv_dim = kv_heads * head_dim;

  constexpr int v_depth = 2;
  constexpr int v_hidden = 576;
  constexpr int v_heads = 8;
  constexpr int v_ffn = 576;
  constexpr int v_patch = 16;
  constexpr int v_tpatch = 2;
  constexpr int v_merge = 2;
  constexpr int v_pos_grid = 4;
  constexpr int v_merged_cols = v_hidden * v_merge * v_merge;

  struct T {
    std::string name;
    tela::Dtype dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::byte> bytes;
  };
  std::vector<T> store;
  auto push_bf16 = [&](std::string name, std::vector<std::int64_t> shape, double scale) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    const auto vals = randn_bf16(rng, n, scale);
    std::vector<std::byte> raw(n * sizeof(__nv_bfloat16));
    std::memcpy(raw.data(), vals.data(), raw.size());
    store.push_back({std::move(name), tela::Dtype::bf16, std::move(shape), std::move(raw)});
  };
  auto push_f32 = [&](std::string name, std::vector<std::int64_t> shape, float fill) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    std::vector<float> vals(n, fill);
    std::vector<std::byte> raw(n * sizeof(float));
    std::memcpy(raw.data(), vals.data(), raw.size());
    store.push_back({std::move(name), tela::Dtype::f32, std::move(shape), std::move(raw)});
  };
  auto push_i8_linear = [&](const std::string& stem, int rows, int cols, float sc) {
    std::vector<std::byte> w(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    for (std::byte& b : w) b = static_cast<std::byte>(static_cast<std::int8_t>((rng.next() % 11) - 5));
    store.push_back({stem + ".weight", tela::Dtype::i8, {rows, cols}, std::move(w)});
    push_f32(stem + ".weight_scale", {rows, 1}, sc);
    push_bf16(stem + ".bias", {rows}, 0.02);
    const std::string cq = R"({"format":"int8_tensorwise","convrot":false})";
    std::vector<std::byte> cqb(cq.size());
    std::memcpy(cqb.data(), cq.data(), cq.size());
    store.push_back({stem + ".comfy_quant", tela::Dtype::u8, {static_cast<std::int64_t>(cq.size())}, std::move(cqb)});
  };
  auto push_asym_w4a8_linear = [&](const std::string& stem, int rows, int cols, float ch_scale) {
    std::vector<std::byte> packed(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 2));
    for (std::byte& b : packed) {
      const std::uint8_t lo = static_cast<std::uint8_t>(rng.next() & 0x0Fu);
      const std::uint8_t hi = static_cast<std::uint8_t>(rng.next() & 0x0Fu);
      b = static_cast<std::byte>(lo | static_cast<std::uint8_t>(hi << 4));
    }
    store.push_back({stem + ".weight", tela::Dtype::i8, {rows, cols / 2}, std::move(packed)});
    std::array<float, 16> cb{};
    for (int i = 0; i < 16; ++i) cb[static_cast<std::size_t>(i)] = -7.5f + static_cast<float>(i);
    std::vector<std::byte> cb_raw(sizeof(cb));
    std::memcpy(cb_raw.data(), cb.data(), sizeof(cb));
    store.push_back({stem + ".weight_codebook", tela::Dtype::f32, {16}, std::move(cb_raw)});
    push_f32(stem + ".weight_s_channel", {rows}, ch_scale);
    std::vector<std::byte> srel(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols / 16), std::byte{0x38});
    store.push_back({stem + ".weight_s_rel", tela::Dtype::f8_e4m3, {rows, cols / 16}, std::move(srel)});
    push_bf16(stem + ".bias", {rows}, 0.02);
    const std::string cq = R"({"format":"asym_w4a8_int8","group_size":16,"convrot_groupsize":256})";
    std::vector<std::byte> cqb(cq.size());
    std::memcpy(cqb.data(), cq.data(), cq.size());
    store.push_back({stem + ".comfy_quant", tela::Dtype::u8, {static_cast<std::int64_t>(cq.size())}, std::move(cqb)});
  };

  push_bf16("model.language_model.embed_tokens.weight", {vocab, hidden}, 0.15);
  push_f32("model.language_model.norm.weight", {hidden}, 0.0f);
  const std::string lp = "model.language_model.layers.0.";
  push_f32(lp + "input_layernorm.weight", {hidden}, 0.0f);
  push_f32(lp + "post_attention_layernorm.weight", {hidden}, 0.0f);
  push_f32(lp + "self_attn.q_norm.weight", {head_dim}, 0.0f);
  push_f32(lp + "self_attn.k_norm.weight", {head_dim}, 0.0f);
  push_bf16(lp + "self_attn.q_proj.weight", {2 * q_dim, hidden}, 0.05);
  push_bf16(lp + "self_attn.k_proj.weight", {kv_dim, hidden}, 0.05);
  push_bf16(lp + "self_attn.v_proj.weight", {kv_dim, hidden}, 0.05);
  push_bf16(lp + "self_attn.o_proj.weight", {hidden, q_dim}, 0.05);
  push_bf16(lp + "mlp.gate_proj.weight", {inter, hidden}, 0.05);
  push_bf16(lp + "mlp.up_proj.weight", {inter, hidden}, 0.05);
  push_bf16(lp + "mlp.down_proj.weight", {hidden, inter}, 0.05);

  const fs::path tok_path = tmp.dir / "tokenizer.json";
  {
    std::ofstream tf(tok_path);
    tf << make_minimal_tokenizer_json();
  }
  const fs::path text_only_p = tmp.dir / "text_only.safetensors";
  {
    std::vector<std::pair<std::string, tela::TensorView>> tv;
    for (const T& t : store) tv.push_back({t.name, tela::TensorView{t.dtype, t.shape, t.bytes.data(), t.bytes.size()}});
    tela::write_safetensors(text_only_p, tv);
  }

  // Append model.visual.* tensors for multimodal checkpoint.
  const std::string vp = "model.visual.";
  push_bf16(vp + "patch_embed.proj.weight", {v_hidden, 3, v_tpatch, v_patch, v_patch}, 0.02);
  push_bf16(vp + "patch_embed.proj.bias", {v_hidden}, 0.01);
  push_bf16(vp + "pos_embed.weight", {v_pos_grid * v_pos_grid, v_hidden}, 0.05);
  for (int b = 0; b < v_depth; ++b) {
    const std::string bp = vp + "blocks." + std::to_string(b) + ".";
    push_bf16(bp + "norm1.weight", {v_hidden}, 0.1);
    push_bf16(bp + "norm1.bias", {v_hidden}, 0.01);
    push_bf16(bp + "norm2.weight", {v_hidden}, 0.1);
    push_bf16(bp + "norm2.bias", {v_hidden}, 0.01);
    push_i8_linear(bp + "attn.qkv", 3 * v_hidden, v_hidden, 0.005f);
    push_i8_linear(bp + "attn.proj", v_hidden, v_hidden, 0.005f);
    push_i8_linear(bp + "mlp.linear_fc1", v_ffn, v_hidden, 0.005f);
    push_i8_linear(bp + "mlp.linear_fc2", v_hidden, v_ffn, 0.005f);
  }
  push_bf16(vp + "merger.norm.weight", {v_hidden}, 0.1);
  push_bf16(vp + "merger.norm.bias", {v_hidden}, 0.01);
  push_asym_w4a8_linear(vp + "merger.linear_fc1", v_merged_cols, v_merged_cols, 0.005f);
  push_asym_w4a8_linear(vp + "merger.linear_fc2", hidden, v_merged_cols, 0.005f);

  const fs::path vis_p = tmp.dir / "with_vision.safetensors";
  {
    std::vector<std::pair<std::string, tela::TensorView>> tv;
    for (const T& t : store) tv.push_back({t.name, tela::TensorView{t.dtype, t.shape, t.bytes.data(), t.bytes.size()}});
    tela::write_safetensors(vis_p, tv);
  }

  const std::vector<std::int32_t> ids = {1, 2, 3, 3, 3, 3, 4, 5};
  const std::vector<std::int32_t> pos_t = {0, 1, 2, 2, 2, 2, 4, 5};
  const std::vector<std::int32_t> pos_h = {0, 1, 2, 2, 3, 3, 4, 5};
  const std::vector<std::int32_t> pos_w = {0, 1, 2, 3, 2, 3, 4, 5};
  const std::array<int, 1> tap0 = {0};
  std::vector<std::uint8_t> img_a(64u * 64u * 3u, 40u);
  std::vector<std::uint8_t> img_b(64u * 64u * 3u, 220u);

  // Fail-fast on text-only checkpoint when image refs are provided.
  {
    auto enc_txt = tela::qwen35::Encoder::open(text_only_p, tok_path);
    TELA_TEST_CHECK(!enc_txt->has_vision());
    const std::array<tela::qwen35::ImageRef, 1> imgs = {{{img_a.data(), 64, 64, 2, 4, 4}}};
    tela::qwen35::EncodeRequest er{};
    er.ids = ids;
    er.tap_layers = tap0;
    er.images = imgs;
    er.pos_t = pos_t;
    er.pos_h = pos_h;
    er.pos_w = pos_w;
    const std::string err = ::check::error_of([&] { (void)enc_txt->encode(er, ctx.stream.get()); });
    TELA_TEST_CHECK(err.find("model.visual") != std::string::npos);
  }

  // Vision + 3D M-RoPE encode & zero-leak eviction check.
  {
    auto enc = tela::qwen35::Encoder::open(vis_p, tok_path);
    TELA_TEST_CHECK(enc->has_vision());
    TELA_TEST_EQ(enc->config().vision.depth, v_depth);
    TELA_TEST_EQ(enc->config().vision.heads, v_heads);
    TELA_TEST_EQ(enc->config().vision.head_dim, 72);
    TELA_TEST_EQ(enc->config().vision.pos_grid, v_pos_grid);

    const std::array<tela::qwen35::ImageRef, 1> imgs_a = {{{img_a.data(), 64, 64, 2, 4, 4, nullptr}}};
    const std::array<tela::qwen35::ImageRef, 1> imgs_b = {{{img_b.data(), 64, 64, 2, 4, 4, nullptr}}};
    const std::array<tela::qwen35::ImageRef, 1> imgs_ab = {{{img_a.data(), 64, 64, 2, 4, 4, img_b.data()}}};
    tela::qwen35::EncodeRequest er_a{ids, tap0, false, imgs_a, pos_t, pos_h, pos_w};
    tela::qwen35::EncodeRequest er_b{ids, tap0, false, imgs_b, pos_t, pos_h, pos_w};
    tela::qwen35::EncodeRequest er_ab{ids, tap0, false, imgs_ab, pos_t, pos_h, pos_w};

    // Warm up once, then measure steady-state zero-leak eviction.
    const auto out_a = enc->encode(er_a, ctx.stream.get());
    enc->evict();
    VramScope vram;
    const auto out_b = enc->encode(er_b, ctx.stream.get());
    enc->evict();
    const auto out_ab = enc->encode(er_ab, ctx.stream.get());
    enc->evict();
    TELA_TEST_EQ(enc->vram_bytes(), 0u);
    vram.check_clean("mini_qwen35_vision_eviction");

    TELA_TEST_EQ(out_a.tokens, static_cast<int>(ids.size()));
    TELA_TEST_EQ(out_b.tokens, static_cast<int>(ids.size()));
    TELA_TEST_EQ(out_ab.tokens, static_cast<int>(ids.size()));
    for (__nv_bfloat16 v : out_a.taps[0]) TELA_TEST_CHECK(std::isfinite(__bfloat162float(v)));
    for (__nv_bfloat16 v : out_b.taps[0]) TELA_TEST_CHECK(std::isfinite(__bfloat162float(v)));
    for (__nv_bfloat16 v : out_ab.taps[0]) TELA_TEST_CHECK(std::isfinite(__bfloat162float(v)));
    std::vector<double> ref_a(out_a.taps[0].size());
    std::vector<double> ref_b(out_b.taps[0].size());
    for (std::size_t i = 0; i < ref_a.size(); ++i) {
      ref_a[i] = to_f64(out_a.taps[0][i]);
      ref_b[i] = to_f64(out_b.taps[0][i]);
    }
    const double diff_ab = rel_l2(out_b.taps[0], ref_a);
    const double diff_pair_a = rel_l2(out_ab.taps[0], ref_a);
    const double diff_pair_b = rel_l2(out_ab.taps[0], ref_b);
    std::printf("mini_qwen35 vision + 3D M-RoPE: img_a vs img_b=%.4f, pair(a,b) vs a=%.4f, vs b=%.4f\n", diff_ab,
                diff_pair_a, diff_pair_b);
    TELA_TEST_CHECK(diff_ab > 0.01 && diff_pair_a > 0.01 && diff_pair_b > 0.01);
  }
}

void test_mini_qwen35_gguf_mmproj_gpu_parity(GpuContext& ctx) {
  const ::check::ScratchDir tmp("tela_qwen35_gguf_mmproj_parity");
  Rng rng(202607ULL);

  constexpr int hidden = 64, inter = 128, vocab = 16;
  constexpr int q_heads = 2, kv_heads = 1, head_dim = 64, rotary_dim = 64;
  constexpr int q_dim = q_heads * head_dim, kv_dim = kv_heads * head_dim;
  constexpr int v_hidden = 144, v_heads = 2, v_ffn = 256;
  constexpr int v_patch = 16, v_tpatch = 2, v_pos_grid = 4;
  constexpr int v_merged = v_hidden * 4;
  constexpr std::size_t p2 = std::size_t(v_patch) * std::size_t(v_patch);

  auto rand_bf16 = [&](std::size_t n, double scale) {
    const auto vals = randn_bf16(rng, n, scale);
    std::vector<std::uint16_t> out(n);
    std::memcpy(out.data(), vals.data(), n * sizeof(std::uint16_t));
    return out;
  };
  auto to_f32 = [](const std::vector<std::uint16_t>& b) {
    std::vector<float> out(b.size());
    for (std::size_t i = 0; i < b.size(); ++i) out[i] = tela::bf16::to_f32(b[i]);
    return out;
  };

  // Shared BF16 vision weights: 5D [v_hidden, 3, 2, 16, 16] split into w0/w1 for GGUF .1 interleave parity.
  const std::vector<std::uint16_t> pe_5d = rand_bf16(std::size_t(v_hidden) * 3u * v_tpatch * p2, 0.02);
  std::vector<float> pe_w0(std::size_t(v_hidden) * 3u * p2);
  std::vector<float> pe_w1(std::size_t(v_hidden) * 3u * p2);
  for (std::size_t o = 0; o < std::size_t(v_hidden); ++o) {
    for (std::size_t c = 0; c < 3u; ++c) {
      for (std::size_t k = 0; k < p2; ++k) {
        pe_w0[(o * 3u + c) * p2 + k] = tela::bf16::to_f32(pe_5d[((o * 3u + c) * 2u + 0u) * p2 + k]);
        pe_w1[(o * 3u + c) * p2 + k] = tela::bf16::to_f32(pe_5d[((o * 3u + c) * 2u + 1u) * p2 + k]);
      }
    }
  }
  const auto pe_b = rand_bf16(v_hidden, 0.01);
  const auto pos = rand_bf16(std::size_t(v_pos_grid) * v_pos_grid * v_hidden, 0.05);
  const auto ln1_w = rand_bf16(v_hidden, 0.1), ln1_b = rand_bf16(v_hidden, 0.01);
  const auto ln2_w = rand_bf16(v_hidden, 0.1), ln2_b = rand_bf16(v_hidden, 0.01);
  const auto qkv_w = rand_bf16(std::size_t(3 * v_hidden) * v_hidden, 0.02), qkv_b = rand_bf16(3 * v_hidden, 0.01);
  const auto proj_w = rand_bf16(std::size_t(v_hidden) * v_hidden, 0.02), proj_b = rand_bf16(v_hidden, 0.01);
  const auto fc1_w = rand_bf16(std::size_t(v_ffn) * v_hidden, 0.02), fc1_b = rand_bf16(v_ffn, 0.01);
  const auto fc2_w = rand_bf16(std::size_t(v_hidden) * v_ffn, 0.02), fc2_b = rand_bf16(v_hidden, 0.01);
  const auto mn_w = rand_bf16(v_hidden, 0.1), mn_b = rand_bf16(v_hidden, 0.01);
  const auto m1_w = rand_bf16(std::size_t(v_merged) * v_merged, 0.01), m1_b = rand_bf16(v_merged, 0.01);
  const auto m2_w = rand_bf16(std::size_t(hidden) * v_merged, 0.01), m2_b = rand_bf16(hidden, 0.01);

  // 1. Reference Safetensors checkpoint with BF16 vision tower.
  struct T {
    std::string name;
    tela::Dtype dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::byte> bytes;
  };
  std::vector<T> st_store;
  auto st_bf16 = [&](std::string name, std::vector<std::int64_t> shape, const std::vector<std::uint16_t>& v) {
    std::vector<std::byte> raw(v.size() * sizeof(std::uint16_t));
    std::memcpy(raw.data(), v.data(), raw.size());
    st_store.push_back({std::move(name), tela::Dtype::bf16, std::move(shape), std::move(raw)});
  };
  auto st_f32_zero = [&](std::string name, std::vector<std::int64_t> shape, std::size_t n) {
    st_store.push_back({std::move(name), tela::Dtype::f32, std::move(shape),
                        std::vector<std::byte>(n * sizeof(float), std::byte{0})});
  };
  st_bf16("model.language_model.embed_tokens.weight", {vocab, hidden}, rand_bf16(vocab * hidden, 0.05));
  st_f32_zero("model.language_model.norm.weight", {hidden}, hidden);
  const std::string lp = "model.language_model.layers.0.";
  st_f32_zero(lp + "input_layernorm.weight", {hidden}, hidden);
  st_f32_zero(lp + "post_attention_layernorm.weight", {hidden}, hidden);
  st_f32_zero(lp + "self_attn.q_norm.weight", {head_dim}, head_dim);
  st_f32_zero(lp + "self_attn.k_norm.weight", {head_dim}, head_dim);
  st_bf16(lp + "self_attn.q_proj.weight", {2 * q_dim, hidden}, rand_bf16(2 * q_dim * hidden, 0.02));
  st_bf16(lp + "self_attn.k_proj.weight", {kv_dim, hidden}, rand_bf16(kv_dim * hidden, 0.02));
  st_bf16(lp + "self_attn.v_proj.weight", {kv_dim, hidden}, rand_bf16(kv_dim * hidden, 0.02));
  st_bf16(lp + "self_attn.o_proj.weight", {hidden, q_dim}, rand_bf16(hidden * q_dim, 0.02));
  st_bf16(lp + "mlp.gate_proj.weight", {inter, hidden}, rand_bf16(inter * hidden, 0.02));
  st_bf16(lp + "mlp.up_proj.weight", {inter, hidden}, rand_bf16(inter * hidden, 0.02));
  st_bf16(lp + "mlp.down_proj.weight", {hidden, inter}, rand_bf16(hidden * inter, 0.02));

  const std::string vp = "model.visual.";
  st_bf16(vp + "patch_embed.proj.weight", {v_hidden, 3, v_tpatch, v_patch, v_patch}, pe_5d);
  st_bf16(vp + "patch_embed.proj.bias", {v_hidden}, pe_b);
  st_bf16(vp + "pos_embed.weight", {v_pos_grid * v_pos_grid, v_hidden}, pos);
  st_bf16(vp + "blocks.0.norm1.weight", {v_hidden}, ln1_w);
  st_bf16(vp + "blocks.0.norm1.bias", {v_hidden}, ln1_b);
  st_bf16(vp + "blocks.0.norm2.weight", {v_hidden}, ln2_w);
  st_bf16(vp + "blocks.0.norm2.bias", {v_hidden}, ln2_b);
  st_bf16(vp + "blocks.0.attn.qkv.weight", {3 * v_hidden, v_hidden}, qkv_w);
  st_bf16(vp + "blocks.0.attn.qkv.bias", {3 * v_hidden}, qkv_b);
  st_bf16(vp + "blocks.0.attn.proj.weight", {v_hidden, v_hidden}, proj_w);
  st_bf16(vp + "blocks.0.attn.proj.bias", {v_hidden}, proj_b);
  st_bf16(vp + "blocks.0.mlp.linear_fc1.weight", {v_ffn, v_hidden}, fc1_w);
  st_bf16(vp + "blocks.0.mlp.linear_fc1.bias", {v_ffn}, fc1_b);
  st_bf16(vp + "blocks.0.mlp.linear_fc2.weight", {v_hidden, v_ffn}, fc2_w);
  st_bf16(vp + "blocks.0.mlp.linear_fc2.bias", {v_hidden}, fc2_b);
  st_bf16(vp + "merger.norm.weight", {v_hidden}, mn_w);
  st_bf16(vp + "merger.norm.bias", {v_hidden}, mn_b);
  st_bf16(vp + "merger.linear_fc1.weight", {v_merged, v_merged}, m1_w);
  st_bf16(vp + "merger.linear_fc1.bias", {v_merged}, m1_b);
  st_bf16(vp + "merger.linear_fc2.weight", {hidden, v_merged}, m2_w);
  st_bf16(vp + "merger.linear_fc2.bias", {hidden}, m2_b);

  const fs::path st_path = tmp.dir / "ref_vis.safetensors";
  {
    std::vector<std::pair<std::string, tela::TensorView>> tv;
    for (const T& t : st_store) tv.push_back({t.name, tela::TensorView{t.dtype, t.shape, t.bytes.data(), t.bytes.size()}});
    tela::write_safetensors(st_path, tv);
  }

  // 2. Identical GGUF text model + sibling mmproj-BF16.gguf (and isolated text-only dir).
  auto write_gguf = [](const fs::path& path,
                       const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& kvs,
                       const std::vector<std::tuple<std::string, std::vector<std::uint64_t>, std::uint32_t,
                                                    std::vector<std::uint8_t>>>& tensors) {
    std::vector<std::uint8_t> buf = {'G', 'G', 'U', 'F'};
    auto le32 = [&](std::uint32_t v) {
      for (int i = 0; i < 4; ++i) buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
    };
    auto le64 = [&](std::uint64_t v) {
      for (int i = 0; i < 8; ++i) buf.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
    };
    auto wstr = [&](std::string_view s) {
      le64(s.size());
      buf.insert(buf.end(), s.begin(), s.end());
    };
    le32(3u);
    le64(tensors.size());
    le64(kvs.size());
    for (const auto& [k, v] : kvs) {
      wstr(k);
      buf.insert(buf.end(), v.begin(), v.end());
    }
    std::uint64_t rel = 0;
    for (const auto& [name, ne, gt, data] : tensors) {
      wstr(name);
      le32(static_cast<std::uint32_t>(ne.size()));
      for (std::uint64_t d : ne) le64(d);
      le32(gt);
      le64(rel);
      rel = ((rel + data.size() + 31u) / 32u) * 32u;
    }
    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    const std::size_t base = buf.size();
    for (const auto& [name, ne, gt, data] : tensors) {
      buf.insert(buf.end(), data.begin(), data.end());
      while (((buf.size() - base) % 32u) != 0u) buf.push_back(0u);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
  };
  auto enc_u32 = [](std::uint32_t v) {
    std::vector<std::uint8_t> e = {4, 0, 0, 0};
    for (int i = 0; i < 4; ++i) e.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
    return e;
  };
  auto enc_f32 = [](float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    std::vector<std::uint8_t> e = {6, 0, 0, 0};
    for (int i = 0; i < 4; ++i) e.push_back(static_cast<std::uint8_t>((bits >> (8 * i)) & 0xFFu));
    return e;
  };
  auto enc_str = [](std::string_view s) {
    std::vector<std::uint8_t> e = {8, 0, 0, 0};
    const std::uint64_t n = s.size();
    for (int i = 0; i < 8; ++i) e.push_back(static_cast<std::uint8_t>((n >> (8 * i)) & 0xFFu));
    e.insert(e.end(), s.begin(), s.end());
    return e;
  };
  auto enc_bool = [](bool b) { return std::vector<std::uint8_t>{7, 0, 0, 0, b ? std::uint8_t(1) : std::uint8_t(0)}; };
  auto raw_f32 = [](const std::vector<float>& v) {
    std::vector<std::uint8_t> out(v.size() * sizeof(float));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
  };
  auto raw_bf16 = [](const std::vector<std::uint16_t>& v) {
    std::vector<std::uint8_t> out(v.size() * sizeof(std::uint16_t));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
  };

  auto write_text_model = [&](const fs::path& dst) {
    const std::vector<std::pair<std::string, std::vector<std::uint8_t>>> kvs = {
        {"general.architecture", enc_str("qwen35")},
        {"qwen35.block_count", enc_u32(1)},
        {"qwen35.embedding_length", enc_u32(hidden)},
        {"qwen35.feed_forward_length", enc_u32(inter)},
        {"qwen35.attention.head_count", enc_u32(q_heads)},
        {"qwen35.attention.head_count_kv", enc_u32(kv_heads)},
        {"qwen35.attention.key_length", enc_u32(head_dim)},
        {"qwen35.rope.dimension_count", enc_u32(rotary_dim)},
        {"qwen35.rope.freq_base", enc_f32(10000000.0f)},
        {"qwen35.attention.layer_norm_rms_epsilon", enc_f32(1e-6f)},
    };
    const std::vector<std::uint16_t> z_emb(vocab * hidden, 0);
    const std::vector<float> f1_h(hidden, 1.0f), f1_hd(head_dim, 1.0f);
    const std::vector<std::uint16_t> z_q(2 * q_dim * hidden, 0), z_kv(kv_dim * hidden, 0), z_o(hidden * q_dim, 0),
        z_m(inter * hidden, 0);
    write_gguf(dst, kvs,
               {
                   {"token_embd.weight", {hidden, vocab}, 30u, raw_bf16(z_emb)},
                   {"output_norm.weight", {hidden}, 0u, raw_f32(f1_h)},
                   {"blk.0.attn_norm.weight", {hidden}, 0u, raw_f32(f1_h)},
                   {"blk.0.post_attention_norm.weight", {hidden}, 0u, raw_f32(f1_h)},
                   {"blk.0.attn_q.weight", {hidden, 2 * q_dim}, 30u, raw_bf16(z_q)},
                   {"blk.0.attn_k.weight", {hidden, kv_dim}, 30u, raw_bf16(z_kv)},
                   {"blk.0.attn_v.weight", {hidden, kv_dim}, 30u, raw_bf16(z_kv)},
                   {"blk.0.attn_output.weight", {q_dim, hidden}, 30u, raw_bf16(z_o)},
                   {"blk.0.attn_q_norm.weight", {head_dim}, 0u, raw_f32(f1_hd)},
                   {"blk.0.attn_k_norm.weight", {head_dim}, 0u, raw_f32(f1_hd)},
                   {"blk.0.ffn_gate.weight", {hidden, inter}, 30u, raw_bf16(z_m)},
                   {"blk.0.ffn_up.weight", {hidden, inter}, 30u, raw_bf16(z_m)},
                   {"blk.0.ffn_down.weight", {inter, hidden}, 30u, raw_bf16(z_m)},
               });
  };

  const fs::path gguf_dir = tmp.dir / "gguf_with_mmproj";
  const fs::path isolated_dir = tmp.dir / "gguf_no_mmproj";
  fs::create_directories(gguf_dir);
  fs::create_directories(isolated_dir);
  const fs::path gguf_path = gguf_dir / "qwen35.gguf";
  const fs::path isolated_path = isolated_dir / "qwen35.gguf";
  write_text_model(gguf_path);
  write_text_model(isolated_path);

  write_gguf(gguf_dir / "mmproj-BF16.gguf",
             {
                 {"general.architecture", enc_str("clip")},
                 {"general.type", enc_str("mmproj")},
                 {"clip.has_vision_encoder", enc_bool(true)},
                 {"clip.vision.projection_dim", enc_u32(hidden)},
                 {"clip.vision.patch_size", enc_u32(v_patch)},
                 {"clip.vision.embedding_length", enc_u32(v_hidden)},
                 {"clip.vision.feed_forward_length", enc_u32(v_ffn)},
                 {"clip.vision.block_count", enc_u32(1)},
                 {"clip.vision.attention.head_count", enc_u32(v_heads)},
                 {"clip.vision.spatial_merge_size", enc_u32(2)},
                 {"clip.projector_type", enc_str("qwen3vl_merger")},
             },
             {
                 {"v.patch_embd.weight", {v_patch, v_patch, 3, v_hidden}, 0u, raw_f32(pe_w0)},
                 {"v.patch_embd.weight.1", {v_patch, v_patch, 3, v_hidden}, 0u, raw_f32(pe_w1)},
                 {"v.patch_embd.bias", {v_hidden}, 0u, raw_f32(to_f32(pe_b))},
                 {"v.position_embd.weight", {v_hidden, v_pos_grid * v_pos_grid}, 0u, raw_f32(to_f32(pos))},
                 {"v.blk.0.ln1.weight", {v_hidden}, 0u, raw_f32(to_f32(ln1_w))},
                 {"v.blk.0.ln1.bias", {v_hidden}, 0u, raw_f32(to_f32(ln1_b))},
                 {"v.blk.0.ln2.weight", {v_hidden}, 0u, raw_f32(to_f32(ln2_w))},
                 {"v.blk.0.ln2.bias", {v_hidden}, 0u, raw_f32(to_f32(ln2_b))},
                 {"v.blk.0.attn_qkv.weight", {v_hidden, 3 * v_hidden}, 30u, raw_bf16(qkv_w)},
                 {"v.blk.0.attn_qkv.bias", {3 * v_hidden}, 0u, raw_f32(to_f32(qkv_b))},
                 {"v.blk.0.attn_out.weight", {v_hidden, v_hidden}, 30u, raw_bf16(proj_w)},
                 {"v.blk.0.attn_out.bias", {v_hidden}, 0u, raw_f32(to_f32(proj_b))},
                 {"v.blk.0.ffn_up.weight", {v_hidden, v_ffn}, 30u, raw_bf16(fc1_w)},
                 {"v.blk.0.ffn_up.bias", {v_ffn}, 0u, raw_f32(to_f32(fc1_b))},
                 {"v.blk.0.ffn_down.weight", {v_ffn, v_hidden}, 30u, raw_bf16(fc2_w)},
                 {"v.blk.0.ffn_down.bias", {v_hidden}, 0u, raw_f32(to_f32(fc2_b))},
                 {"v.post_ln.weight", {v_hidden}, 0u, raw_f32(to_f32(mn_w))},
                 {"v.post_ln.bias", {v_hidden}, 0u, raw_f32(to_f32(mn_b))},
                 {"mm.0.weight", {v_merged, v_merged}, 30u, raw_bf16(m1_w)},
                 {"mm.0.bias", {v_merged}, 0u, raw_f32(to_f32(m1_b))},
                 {"mm.2.weight", {v_merged, hidden}, 30u, raw_bf16(m2_w)},
                 {"mm.2.bias", {hidden}, 0u, raw_f32(to_f32(m2_b))},
             });

  std::vector<std::uint8_t> img_a(64u * 64u * 3u);
  std::vector<std::uint8_t> img_b(64u * 64u * 3u);
  for (std::size_t i = 0; i < img_a.size(); ++i) {
    img_a[i] = static_cast<std::uint8_t>((i * 17u + 13u) & 0xFFu);
    img_b[i] = static_cast<std::uint8_t>((i * 31u + 97u) & 0xFFu);
  }
  const std::array<tela::qwen35::ImageRef, 1> single_img = {{{img_a.data(), 64, 64, 0, 4, 4, nullptr}}};
  const std::array<tela::qwen35::ImageRef, 1> dual_img = {{{img_a.data(), 64, 64, 0, 4, 4, img_b.data()}}};

  // Actionable error on isolated GGUF without mmproj.
  {
    auto enc_no = tela::qwen35::Encoder::open(isolated_path);
    TELA_TEST_CHECK(!enc_no->has_vision());
    const std::string err = ::check::error_of([&] { (void)enc_no->encode_vision(single_img, ctx.stream.get()); });
    TELA_TEST_CHECK(err.find("mmproj-BF16.gguf") != std::string::npos && err.find("64") != std::string::npos);
  }

  // Exact GPU parity between Safetensors model.visual.* and GGUF + auto-discovered mmproj-BF16.gguf.
  auto enc_st = tela::qwen35::Encoder::open(st_path);
  auto enc_gg = tela::qwen35::Encoder::open(gguf_path);
  TELA_TEST_CHECK(enc_st->has_vision() && enc_gg->has_vision());
  TELA_TEST_EQ(enc_gg->config().vision.temporal_patch, 2);

  auto check_parity = [&](std::span<const tela::qwen35::ImageRef> imgs, const char* tag) {
    const auto r_st = enc_st->encode_vision(imgs, ctx.stream.get());
    const auto r_gg = enc_gg->encode_vision(imgs, ctx.stream.get());
    TELA_TEST_EQ(r_st.rows, r_gg.rows);
    TELA_TEST_EQ(r_st.dim, r_gg.dim);
    double dot = 0.0, na = 0.0, nb = 0.0, d2 = 0.0;
    for (std::size_t i = 0; i < r_st.tokens.size(); ++i) {
      const double a = r_st.tokens[i], b = r_gg.tokens[i];
      dot += a * b;
      na += a * a;
      nb += b * b;
      d2 += (a - b) * (a - b);
    }
    const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb));
    const double rl2 = std::sqrt(d2) / std::sqrt(na);
    std::printf("mini_qwen35 gguf_mmproj vs safetensors (%s): cosine=%.6f rel_l2=%.6f\n", tag, cos_sim, rl2);
    TELA_TEST_CHECK(cos_sim >= 0.99999 && rl2 <= 1e-4);
  };
  check_parity(single_img, "single_frame");
  check_parity(dual_img, "dual_frame_t1_interleave");
  enc_st->evict();
  enc_gg->evict();
}

}  // namespace

int main() {
  return run_gpu("magi2_gdn_prefill_oracle", [] {
    GpuContext ctx;
    test_gdn_prefill_oracle(ctx);
    test_qwen35_ops_oracle(ctx);
    test_mini_qwen35_encoder_and_eviction(ctx);
    test_qwen35_nonsquare_exl3_and_scalar_int8_plan();
    test_mini_qwen35_vision_and_mrope(ctx);
    test_mini_qwen35_gguf_mmproj_gpu_parity(ctx);
  });
}
