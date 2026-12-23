#include "core/dtype.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "models/qwen3vl/vk.h"
#include "nn/vk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using tela::BF16;
using tela::host_dtype::bf16_to_float;
using tela::host_dtype::float_to_bf16;

void check_cond(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

std::vector<BF16> rand_bf16(std::mt19937& rng, std::size_t n, float scale) {
  std::normal_distribution<float> dist(0.0f, scale);
  std::vector<BF16> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = float_to_bf16(dist(rng));
  return out;
}

std::vector<double> rmsnorm_ref(const std::vector<double>& x, const std::vector<BF16>& w, int rows, int cols,
                                float eps) {
  std::vector<double> out(x.size(), 0.0);
  for (int r = 0; r < rows; ++r) {
    double sq = 0.0;
    for (int c = 0; c < cols; ++c) {
      const double v = x[std::size_t(r) * cols + c];
      sq += v * v;
    }
    const double inv = 1.0 / std::sqrt(sq / double(cols) + double(eps));
    for (int c = 0; c < cols; ++c) {
      out[std::size_t(r) * cols + c] = x[std::size_t(r) * cols + c] * inv * double(bf16_to_float(w[std::size_t(c)]));
    }
  }
  return out;
}

void rmsnorm_heads_ref(std::vector<double>& x, const std::vector<BF16>& w, int rows, int hd, float eps) {
  auto y = rmsnorm_ref(x, w, rows, hd, eps);
  x = std::move(y);
}

std::vector<double> linear_ref(const std::vector<double>& x, const std::vector<BF16>& w, int m, int n, int k) {
  std::vector<double> out(std::size_t(m) * std::size_t(n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      double acc = 0.0;
      for (int i = 0; i < k; ++i) {
        acc += x[std::size_t(r) * k + i] * double(bf16_to_float(w[std::size_t(c) * k + i]));
      }
      out[std::size_t(r) * n + c] = acc;
    }
  }
  return out;
}

void rope_ref(std::vector<double>& buf, int tokens, int heads, int head_dim, float theta) {
  const int half = head_dim / 2;
  const double log_theta = std::log(double(theta));
  for (int t = 0; t < tokens; ++t) {
    for (int h = 0; h < heads; ++h) {
      const std::size_t base = (std::size_t(t) * heads + h) * head_dim;
      for (int p = 0; p < half; ++p) {
        const double ang = double(t) * std::exp(double(p) * (-2.0 * log_theta / double(head_dim)));
        const double c = std::cos(ang), s = std::sin(ang);
        const double x0 = buf[base + p], x1 = buf[base + p + half];
        buf[base + p] = x0 * c - x1 * s;
        buf[base + p + half] = x0 * s + x1 * c;
      }
    }
  }
}

std::vector<double> attn_causal_ref(const std::vector<double>& q, const std::vector<double>& k,
                                    const std::vector<double>& v, int seq, int q_heads, int kv_heads, int head_dim) {
  const double scale = 1.0 / std::sqrt(double(head_dim));
  const int group = q_heads / kv_heads;
  std::vector<double> out(q.size(), 0.0);
  std::vector<double> scores(std::size_t(seq), 0.0);
  for (int qi = 0; qi < seq; ++qi) {
    for (int qh = 0; qh < q_heads; ++qh) {
      const int kh = qh / group;
      const std::size_t qb = (std::size_t(qi) * q_heads + qh) * head_dim;
      double m = -1e300;
      for (int ki = 0; ki <= qi; ++ki) {
        const std::size_t kb = (std::size_t(ki) * kv_heads + kh) * head_dim;
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) dot += q[qb + d] * k[kb + d];
        scores[std::size_t(ki)] = dot * scale;
        m = std::max(m, scores[std::size_t(ki)]);
      }
      double sum = 0.0;
      for (int ki = 0; ki <= qi; ++ki) {
        scores[std::size_t(ki)] = std::exp(scores[std::size_t(ki)] - m);
        sum += scores[std::size_t(ki)];
      }
      for (int d = 0; d < head_dim; ++d) {
        double acc = 0.0;
        for (int ki = 0; ki <= qi; ++ki) {
          const std::size_t kb = (std::size_t(ki) * kv_heads + kh) * head_dim;
          acc += scores[std::size_t(ki)] * v[kb + d];
        }
        out[qb + d] = sum > 0.0 ? acc / sum : 0.0;
      }
    }
  }
  return out;
}

void test_quantized_block_load(tela::vk::Context& ctx, tela::vk_ops::Kernels& ops, std::mt19937& rng) {
  constexpr int hidden = 64, inter = 128, qh = 2, kvh = 2, hd = 32, seq = 8;
  std::uniform_int_distribution<int> i8d(-100, 100);
  auto mk_i8 = [&](int r, int c) {
    std::vector<std::int8_t> w(std::size_t(r) * c);
    for (auto& x : w) x = static_cast<std::int8_t>(i8d(rng));
    std::vector<float> s(std::size_t(r), 0.01f);
    return std::pair{w, s};
  };
  const auto n1 = std::vector<BF16>(hidden, float_to_bf16(1.0f));
  const auto n2 = std::vector<BF16>(hidden, float_to_bf16(1.0f));
  const auto qn = std::vector<BF16>(hd, float_to_bf16(1.0f));
  const auto kn = std::vector<BF16>(hd, float_to_bf16(1.0f));
  const auto qw = mk_i8(qh * hd, hidden);
  const auto kw = mk_i8(kvh * hd, hidden);
  const auto vw = mk_i8(kvh * hd, hidden);
  const auto ow = mk_i8(hidden, qh * hd);
  const auto guw = mk_i8(inter * 2, hidden);
  const auto dw = mk_i8(hidden, inter);

  std::vector<std::pair<std::string, tela::TensorView>> entries;
  auto p1 = [&](std::string name, const std::vector<BF16>& v) {
    entries.push_back({std::move(name),
                       {tela::Dtype::bf16, {static_cast<std::int64_t>(v.size())},
                        reinterpret_cast<const std::byte*>(v.data()), v.size() * 2, 0}});
  };
  auto pi8 = [&](const std::string& pfx, const std::pair<std::vector<std::int8_t>, std::vector<float>>& p, int r, int c) {
    entries.push_back({pfx + ".weight",
                       {tela::Dtype::i8, {r, c}, reinterpret_cast<const std::byte*>(p.first.data()), p.first.size(), 0}});
    entries.push_back({pfx + ".weight_scale",
                       {tela::Dtype::f32, {r}, reinterpret_cast<const std::byte*>(p.second.data()),
                        p.second.size() * sizeof(float), 0}});
  };
  p1("input_layernorm.weight", n1);
  p1("post_attention_layernorm.weight", n2);
  p1("self_attn.q_norm.weight", qn);
  p1("self_attn.k_norm.weight", kn);
  pi8("self_attn.q_proj", qw, qh * hd, hidden);
  pi8("self_attn.k_proj", kw, kvh * hd, hidden);
  pi8("self_attn.v_proj", vw, kvh * hd, hidden);
  pi8("self_attn.o_proj", ow, hidden, qh * hd);
  pi8("mlp.gate_up_proj", guw, inter * 2, hidden);
  pi8("mlp.down_proj", dw, hidden, inter);

  const auto tmp = std::filesystem::temp_directory_path() /
                   ("tela_vk_qblk_" + std::to_string(tela::os::process_id()) + ".safetensors");
  tela::write_safetensors(tmp, entries);
  tela::vk_nn::BlockConfig cfg{hidden, inter, qh, kvh, hd, 1e-6f, 10000.0f, true, true,
                               tela::vk_nn::WeightFormat::int8, 32};
  tela::vk_nn::TransformerBlock blk;
  {
    tela::Safetensors st(tmp);
    blk = tela::vk_nn::TransformerBlock::load(ctx, st, "", cfg);
  }
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  const auto x = rand_bf16(rng, std::size_t(seq) * hidden, 0.5f);
  tela::vk::Buffer dx(ctx, x.size() * 2, tela::vk::MemoryUsage::device_local);
  dx.upload(ctx, x.data(), x.size() * 2);
  tela::vk::Arena arena(ctx, blk.scratch_bytes(seq, ctx.info().min_storage_buffer_align));
  {
    tela::vk::Batch batch(ctx);
    blk.record(batch, ops, arena, tela::vk_ops::whole(dx), seq, 0);
    batch.submit();
  }
  std::vector<BF16> out(x.size());
  dx.download(ctx, out.data(), out.size() * 2);
  for (BF16 v : out) check_cond(std::isfinite(bf16_to_float(v)), "INT8 TransformerBlock produced non-finite value");
  std::printf("  PASS %-32s finite & verified\n", "INT8 TransformerBlock+QK-norm");
}

}

int main() {
  if (!tela::os::has_vulkan_driver()) {
    std::fprintf(stderr, "vk_qwen3vl: Vulkan loader not available (skip)\n");
    return 77;
  }
  if (tela::vk::enumerate_devices().empty()) {
    std::fprintf(stderr, "vk_qwen3vl: no Vulkan compute devices found (skip)\n");
    return 77;
  }

  tela::vk::Context ctx(0, true);
  tela::vk_ops::Kernels ops(ctx);
  std::mt19937 rng(0x93E32026u);

  constexpr int vocab = 64, hidden = 128, inter = 256, qh = 4, kvh = 2, hd = 32, layers = 2;
  constexpr float eps = 1e-6f, rope_theta = 5e6f;
  const float ih = 1.0f / std::sqrt(float(hidden));
  const float ii = 1.0f / std::sqrt(float(inter));

  const auto emb = rand_bf16(rng, std::size_t(vocab) * hidden, 0.5f);
  const auto final_norm = rand_bf16(rng, std::size_t(hidden), 0.25f);

  struct LayerW {
    std::vector<BF16> n1, n2, qn, kn, q, k, v, o, gu, d;
  };
  std::vector<LayerW> lw(layers);
  std::vector<std::pair<std::string, tela::TensorView>> entries;
  auto push_1d = [&](std::string name, const std::vector<BF16>& vec) {
    entries.push_back({std::move(name),
                       {tela::Dtype::bf16, {static_cast<std::int64_t>(vec.size())},
                        reinterpret_cast<const std::byte*>(vec.data()), vec.size() * 2, 0}});
  };
  auto push_2d = [&](std::string name, const std::vector<BF16>& vec, int r, int c) {
    entries.push_back({std::move(name),
                       {tela::Dtype::bf16, {r, c}, reinterpret_cast<const std::byte*>(vec.data()), vec.size() * 2, 0}});
  };

  const std::string root = "model.language_model.";
  push_2d(root + "embed_tokens.weight", emb, vocab, hidden);
  push_1d(root + "norm.weight", final_norm);
  for (int l = 0; l < layers; ++l) {
    auto& w = lw[std::size_t(l)];
    w.n1.assign(hidden, float_to_bf16(1.0f));
    w.n2.assign(hidden, float_to_bf16(1.0f));
    w.qn.assign(hd, float_to_bf16(1.0f));
    w.kn.assign(hd, float_to_bf16(1.0f));
    w.q = rand_bf16(rng, std::size_t(qh * hd) * hidden, ih);
    w.k = rand_bf16(rng, std::size_t(kvh * hd) * hidden, ih);
    w.v = rand_bf16(rng, std::size_t(kvh * hd) * hidden, ih);
    w.o = rand_bf16(rng, std::size_t(hidden) * (qh * hd), ih);
    w.gu = rand_bf16(rng, std::size_t(inter * 2) * hidden, ih);
    w.d = rand_bf16(rng, std::size_t(hidden) * inter, ii);

    const std::string p = root + "layers." + std::to_string(l) + ".";
    push_1d(p + "input_layernorm.weight", w.n1);
    push_1d(p + "post_attention_layernorm.weight", w.n2);
    push_1d(p + "self_attn.q_norm.weight", w.qn);
    push_1d(p + "self_attn.k_norm.weight", w.kn);
    push_2d(p + "self_attn.q_proj.weight", w.q, qh * hd, hidden);
    push_2d(p + "self_attn.k_proj.weight", w.k, kvh * hd, hidden);
    push_2d(p + "self_attn.v_proj.weight", w.v, kvh * hd, hidden);
    push_2d(p + "self_attn.o_proj.weight", w.o, hidden, qh * hd);
    push_2d(p + "mlp.gate_up_proj.weight", w.gu, inter * 2, hidden);
    push_2d(p + "mlp.down_proj.weight", w.d, hidden, inter);
  }

  const auto tmp = std::filesystem::temp_directory_path() /
                   ("tela_vk_qwen3vl_" + std::to_string(tela::os::process_id()) + ".safetensors");
  tela::write_safetensors(tmp, entries);

  const auto enc = tela::qwen3vl_vk::Encoder::load(ctx, tmp);
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  check_cond(enc.config().hidden == hidden && enc.config().layers == layers && enc.config().q_heads == qh &&
                 enc.config().kv_heads == kvh && enc.config().head_dim == hd && enc.config().has_qk_norm &&
                 enc.config().has_final_norm,
             "Qwen3VL config auto-probe mismatch");

  const std::vector<std::int32_t> ids = {3, 17, 42, 0, 12, 55, 7, 19, 63, 2, 11, 29};
  const int seq = static_cast<int>(ids.size());

  std::vector<double> ref(std::size_t(seq) * hidden);
  for (int t = 0; t < seq; ++t) {
    for (int c = 0; c < hidden; ++c) {
      ref[std::size_t(t) * hidden + c] = double(bf16_to_float(emb[std::size_t(ids[std::size_t(t)]) * hidden + c]));
    }
  }
  for (const auto& w : lw) {
    auto n1 = rmsnorm_ref(ref, w.n1, seq, hidden, eps);
    auto q = linear_ref(n1, w.q, seq, qh * hd, hidden);
    auto k = linear_ref(n1, w.k, seq, kvh * hd, hidden);
    auto v = linear_ref(n1, w.v, seq, kvh * hd, hidden);
    rmsnorm_heads_ref(q, w.qn, seq * qh, hd, eps);
    rmsnorm_heads_ref(k, w.kn, seq * kvh, hd, eps);
    rope_ref(q, seq, qh, hd, rope_theta);
    rope_ref(k, seq, kvh, hd, rope_theta);
    auto ao = attn_causal_ref(q, k, v, seq, qh, kvh, hd);
    auto o = linear_ref(ao, w.o, seq, hidden, qh * hd);
    for (std::size_t i = 0; i < ref.size(); ++i) ref[i] += o[i];

    auto n2 = rmsnorm_ref(ref, w.n2, seq, hidden, eps);
    auto gu = linear_ref(n2, w.gu, seq, inter * 2, hidden);
    std::vector<double> mid(std::size_t(seq) * inter);
    for (int r = 0; r < seq; ++r) {
      for (int c = 0; c < inter; ++c) {
        const double g = gu[std::size_t(r) * inter * 2 + c];
        const double u = gu[std::size_t(r) * inter * 2 + inter + c];
        mid[std::size_t(r) * inter + c] = (g / (1.0 + std::exp(-g))) * u;
      }
    }
    auto d = linear_ref(mid, w.d, seq, hidden, inter);
    for (std::size_t i = 0; i < ref.size(); ++i) ref[i] += d[i];
  }
  ref = rmsnorm_ref(ref, final_norm, seq, hidden, eps);

  const auto full_out = enc.encode(ctx, ops, ids);
  double max_abs = 0.0, num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < full_out.size(); ++i) {
    const double d = std::abs(double(bf16_to_float(full_out[i])) - ref[i]);
    max_abs = std::max(max_abs, d);
    num += d * d;
    den += ref[i] * ref[i];
  }
  const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
  if (rel_l2 > 0.02 || max_abs > 0.1) {
    std::fprintf(stderr, "FAIL qwen3vl_vk full vs fp64: max_abs=%.6g rel_l2=%.6g\n", max_abs, rel_l2);
    return 1;
  }
  std::printf("vk_qwen3vl on %s\n", ctx.info().name.c_str());
  std::printf("  PASS %-32s max_abs=%.5f rel_l2=%.5f\n", "full encode vs fp64 oracle", max_abs, rel_l2);

  tela::vk_nn::KVCache kv(ctx, layers, 32, kvh, hd);
  const std::span<const std::int32_t> id_span(ids);
  const auto prefill_out = enc.encode(ctx, ops, id_span.subspan(0, 7), &kv);
  std::vector<BF16> cached_out = prefill_out;
  for (int t = 7; t < seq; ++t) {
    const auto step = enc.encode(ctx, ops, id_span.subspan(std::size_t(t), 1), &kv);
    cached_out.insert(cached_out.end(), step.begin(), step.end());
  }
  check_cond(kv.cursor() == seq && cached_out.size() == full_out.size(), "KV cache length mismatch");

  double kv_max_abs = 0.0, kv_num = 0.0, kv_den = 0.0;
  for (std::size_t i = 0; i < full_out.size(); ++i) {
    const double a = double(bf16_to_float(full_out[i]));
    const double b = double(bf16_to_float(cached_out[i]));
    const double d = std::abs(a - b);
    kv_max_abs = std::max(kv_max_abs, d);
    kv_num += d * d;
    kv_den += a * a;
  }
  const double kv_rel = std::sqrt(kv_num / std::max(kv_den, 1e-30));
  if (kv_rel > 0.01 || kv_max_abs > 0.05) {
    std::fprintf(stderr, "FAIL qwen3vl_vk kv-cache parity: max_abs=%.6g rel_l2=%.6g\n", kv_max_abs, kv_rel);
    return 1;
  }
  std::printf("  PASS %-32s max_abs=%.5f rel_l2=%.5f\n", "KV-cache prefill+decode parity", kv_max_abs, kv_rel);

  test_quantized_block_load(ctx, ops, rng);

  {
    constexpr int w4_vocab = 16, w4_hidden = 64, w4_inter = 128, w4_qh = 2, w4_kvh = 1, w4_hd = 32, w4_gs = 64,
                  w4_rank = 4;
    const int q_dim = w4_qh * w4_hd, kv_dim = w4_kvh * w4_hd, qkv_dim = q_dim + 2 * kv_dim;
    std::uniform_int_distribution<int> i8d(-100, 100);
    std::uniform_int_distribution<int> u8d(0, 255);
    std::vector<std::int8_t> emb_i8(std::size_t(w4_vocab) * w4_hidden);
    for (auto& x : emb_i8) x = static_cast<std::int8_t>(i8d(rng));
    std::vector<float> emb_sc(w4_vocab, 0.01f);
    std::vector<std::vector<std::byte>> store;
    std::vector<std::pair<std::string, tela::TensorView>> entries;
    auto put_raw = [&](std::string k, tela::Dtype dt, std::vector<std::int64_t> sh, const void* ptr, std::size_t bytes) {
      store.emplace_back(bytes);
      std::memcpy(store.back().data(), ptr, bytes);
      entries.push_back({std::move(k), {dt, std::move(sh), store.back().data(), bytes, 0}});
    };
    auto put_bf16 = [&](std::string k, std::vector<std::int64_t> sh, const std::vector<BF16>& v) {
      put_raw(std::move(k), tela::Dtype::bf16, std::move(sh), v.data(), v.size() * sizeof(BF16));
    };
    auto put_w4 = [&](const std::string& stem, int r, int c) {
      std::vector<std::uint8_t> qw(std::size_t(r) * (c / 2));
      for (auto& b : qw) b = static_cast<std::uint8_t>(u8d(rng));
      std::vector<tela::FP16> ws(std::size_t(r) * (c / w4_gs), tela::host_dtype::float_to_fp16(0.05f));
      std::vector<BF16> sm(c, float_to_bf16(1.0f));
      const auto ld = rand_bf16(rng, std::size_t(w4_rank) * c, 0.05f);
      const auto lu = rand_bf16(rng, std::size_t(r) * w4_rank, 0.05f);
      put_raw(stem + ".q_weight", tela::Dtype::u8, {r, c / 2}, qw.data(), qw.size());
      put_raw(stem + ".w_scale", tela::Dtype::f16, {r, c / w4_gs}, ws.data(), ws.size() * sizeof(tela::FP16));
      put_bf16(stem + ".smooth_scale", {c}, sm);
      put_bf16(stem + ".lora_down", {w4_rank, c}, ld);
      put_bf16(stem + ".lora_up", {r, w4_rank}, lu);
    };
    put_raw("model.embed_tokens.weight", tela::Dtype::i8, {w4_vocab, w4_hidden}, emb_i8.data(), emb_i8.size());
    put_raw("model.embed_tokens.weight_scale", tela::Dtype::f32, {w4_vocab, 1}, emb_sc.data(),
            emb_sc.size() * sizeof(float));
    put_bf16("model.layers.0.input_layernorm.weight", {w4_hidden}, std::vector<BF16>(w4_hidden, float_to_bf16(1.0f)));
    put_bf16("model.layers.0.post_attention_layernorm.weight", {w4_hidden},
             std::vector<BF16>(w4_hidden, float_to_bf16(1.0f)));
    put_bf16("model.layers.0.self_attn.q_norm.weight", {w4_hd}, std::vector<BF16>(w4_hd, float_to_bf16(1.0f)));
    put_bf16("model.layers.0.self_attn.k_norm.weight", {w4_hd}, std::vector<BF16>(w4_hd, float_to_bf16(1.0f)));
    put_w4("model.layers.0.self_attn.qkv_proj", qkv_dim, w4_hidden);
    put_w4("model.layers.0.self_attn.o_proj", w4_hidden, q_dim);
    put_w4("model.layers.0.mlp.gate_up_proj", 2 * w4_inter, w4_hidden);
    put_w4("model.layers.0.mlp.down_proj", w4_hidden, w4_inter);

    const auto tmp_w4 = std::filesystem::temp_directory_path() /
                        ("tela_vk_qwen3vl_w4a8_" + std::to_string(tela::os::process_id()) + ".safetensors");
    const std::vector<std::pair<std::string, std::string>> w4_meta = {
        {"format", "tela_qwen3vl_w4a8_v1"},
        {"group_size", "64"},
        {"minimax_h3_te", R"({"num_hidden_layers": 1, "output": "unnormalized_hidden_after_layer_1"})"},
    };
    tela::write_safetensors(tmp_w4, entries, w4_meta);
    const auto w4_enc = tela::qwen3vl_vk::Encoder::load(ctx, tmp_w4);
    check_cond(w4_enc.config().is_w4a4 && w4_enc.config().embed_i8 && !w4_enc.config().has_final_norm &&
                   w4_enc.config().q_heads == w4_qh && w4_enc.config().kv_heads == w4_kvh &&
                   w4_enc.config().intermediate == w4_inter,
               "qwen3vl_vk w4a8 config probe mismatch");
    const std::vector<std::int32_t> w4_ids = {1, 4, 2, 9};
    const auto w4_o1 = w4_enc.encode(ctx, ops, w4_ids);
    const auto w4_o2 = w4_enc.encode(ctx, ops, w4_ids);
    std::error_code rm_ec;
    std::filesystem::remove(tmp_w4, rm_ec);
    check_cond(w4_o1.size() == w4_ids.size() * w4_hidden &&
                   std::memcmp(w4_o1.data(), w4_o2.data(), w4_o1.size() * sizeof(BF16)) == 0,
               "qwen3vl_vk w4a8 deterministic mismatch");
    double norm_sq = 0.0;
    for (BF16 v : w4_o1) {
      const float f = bf16_to_float(v);
      check_cond(std::isfinite(f), "qwen3vl_vk w4a8 non-finite output");
      norm_sq += double(f) * double(f);
    }
    check_cond(norm_sq > 1e-6, "qwen3vl_vk w4a8 output all zero");
    std::printf("  PASS %-32s l2=%.4f\n", "streamed W4A8 + I8 embed encode", std::sqrt(norm_sq));
  }

  {
    constexpr int d_vocab = 16, d_hidden = 64, d_inter = 128, d_qh = 2, d_kvh = 1, d_hd = 32, d_layers = 32;
    const auto d_emb = rand_bf16(rng, std::size_t(d_vocab) * d_hidden, 0.2f);
    const std::vector<BF16> ones_h(d_hidden, float_to_bf16(1.0f));
    const std::vector<BF16> ones_hd(d_hd, float_to_bf16(1.0f));
    const auto q_w = rand_bf16(rng, std::size_t(d_qh * d_hd) * d_hidden, 0.05f);
    const auto k_w = rand_bf16(rng, std::size_t(d_kvh * d_hd) * d_hidden, 0.05f);
    const auto v_w = rand_bf16(rng, std::size_t(d_kvh * d_hd) * d_hidden, 0.05f);
    const auto o_w = rand_bf16(rng, std::size_t(d_hidden) * (d_qh * d_hd), 0.05f);
    const auto gu_w = rand_bf16(rng, std::size_t(d_inter * 2) * d_hidden, 0.05f);
    const auto dn_w = rand_bf16(rng, std::size_t(d_hidden) * d_inter, 0.05f);

    std::vector<std::pair<std::string, tela::TensorView>> d_entries;
    auto push_v = [&](std::string name, const std::vector<BF16>& v, std::vector<std::int64_t> sh) {
      d_entries.push_back(
          {std::move(name),
           {tela::Dtype::bf16, std::move(sh), reinterpret_cast<const std::byte*>(v.data()), v.size() * 2, 0}});
    };
    push_v("model.embed_tokens.weight", d_emb, {d_vocab, d_hidden});
    push_v("model.norm.weight", ones_h, {d_hidden});
    for (int l = 0; l < d_layers; ++l) {
      const std::string p = "model.layers." + std::to_string(l) + ".";
      push_v(p + "input_layernorm.weight", ones_h, {d_hidden});
      push_v(p + "post_attention_layernorm.weight", ones_h, {d_hidden});
      push_v(p + "self_attn.q_norm.weight", ones_hd, {d_hd});
      push_v(p + "self_attn.k_norm.weight", ones_hd, {d_hd});
      push_v(p + "self_attn.q_proj.weight", q_w, {d_qh * d_hd, d_hidden});
      push_v(p + "self_attn.k_proj.weight", k_w, {d_kvh * d_hd, d_hidden});
      push_v(p + "self_attn.v_proj.weight", v_w, {d_kvh * d_hd, d_hidden});
      push_v(p + "self_attn.o_proj.weight", o_w, {d_hidden, d_qh * d_hd});
      push_v(p + "mlp.gate_up_proj.weight", gu_w, {d_inter * 2, d_hidden});
      push_v(p + "mlp.down_proj.weight", dn_w, {d_hidden, d_inter});
    }
    const auto tmp_deep = std::filesystem::temp_directory_path() /
                          ("tela_vk_qwen3vl_deep_" + std::to_string(tela::os::process_id()) + ".safetensors");
    tela::write_safetensors(tmp_deep, d_entries);
    const auto deep_enc = tela::qwen3vl_vk::Encoder::load(ctx, tmp_deep);
    std::error_code rm_ec;
    std::filesystem::remove(tmp_deep, rm_ec);
    const std::vector<std::int32_t> d_ids = {1, 3, 5, 7};
    const auto d_out = deep_enc.encode(ctx, ops, d_ids);
    check_cond(d_out.size() == d_ids.size() * d_hidden, "32-layer deep encode output size mismatch");
    for (BF16 v : d_out) check_cond(std::isfinite(bf16_to_float(v)), "32-layer deep encode non-finite");
    std::printf("  PASS %-32s layers=%d\n", "32-layer descriptor slab growth", d_layers);
  }

  // Regression: Qwen3VL vision tower + 3D MRoPE + DeepStack multimodal encoding.
  {
    constexpr int vh = 64, vheads = 16, vffn = 128, ps = 16, tp = 2, sm = 2, pgrid = 4;
    constexpr int pcols = 3 * tp * ps * ps;
    constexpr int mcols = vh * sm * sm;
    constexpr int m_hidden = 64, m_qh = 4, m_kvh = 2, m_hd = 16, m_ffn = 128, m_vocab = 260;
    std::vector<std::vector<BF16>> keep;
    std::vector<std::pair<std::string, tela::TensorView>> me;
    auto push_b = [&](std::string name, std::vector<std::int64_t> sh, float s = 0.1f) {
      std::size_t n = 1;
      for (auto dim : sh) n *= std::size_t(dim);
      keep.push_back(rand_bf16(rng, n, s));
      me.push_back({std::move(name),
                    {tela::Dtype::bf16, std::move(sh), reinterpret_cast<const std::byte*>(keep.back().data()), n * 2,
                     0}});
    };

    push_b("model.embed_tokens.weight", {m_vocab, m_hidden}, 0.2f);
    push_b("model.norm.weight", {m_hidden}, 0.5f);
    for (int li = 0; li < 2; ++li) {
      const std::string p = "model.layers." + std::to_string(li) + ".";
      push_b(p + "input_layernorm.weight", {m_hidden}, 0.5f);
      push_b(p + "post_attention_layernorm.weight", {m_hidden}, 0.5f);
      push_b(p + "self_attn.q_norm.weight", {m_hd}, 0.5f);
      push_b(p + "self_attn.k_norm.weight", {m_hd}, 0.5f);
      push_b(p + "self_attn.q_proj.weight", {m_qh * m_hd, m_hidden}, 0.1f);
      push_b(p + "self_attn.k_proj.weight", {m_kvh * m_hd, m_hidden}, 0.1f);
      push_b(p + "self_attn.v_proj.weight", {m_kvh * m_hd, m_hidden}, 0.1f);
      push_b(p + "self_attn.o_proj.weight", {m_hidden, m_qh * m_hd}, 0.1f);
      push_b(p + "mlp.gate_up_proj.weight", {2 * m_ffn, m_hidden}, 0.1f);
      push_b(p + "mlp.down_proj.weight", {m_hidden, m_ffn}, 0.1f);
    }

    push_b("visual.patch_embed.proj.weight", {vh, 3, tp, ps, ps}, 0.1f);
    push_b("visual.patch_embed.proj.bias", {vh}, 0.05f);
    push_b("visual.pos_embed.weight", {pgrid * pgrid, vh}, 0.1f);
    for (int bi = 0; bi < 2; ++bi) {
      const std::string vp = "visual.blocks." + std::to_string(bi) + ".";
      push_b(vp + "norm1.weight", {vh}, 0.5f);
      push_b(vp + "norm1.bias", {vh}, 0.0f);
      push_b(vp + "norm2.weight", {vh}, 0.5f);
      push_b(vp + "norm2.bias", {vh}, 0.0f);
      push_b(vp + "attn.qkv.weight", {3 * vh, vh}, 0.1f);
      push_b(vp + "attn.qkv.bias", {3 * vh}, 0.05f);
      push_b(vp + "attn.proj.weight", {vh, vh}, 0.1f);
      push_b(vp + "attn.proj.bias", {vh}, 0.05f);
      push_b(vp + "mlp.linear_fc1.weight", {vffn, vh}, 0.1f);
      push_b(vp + "mlp.linear_fc1.bias", {vffn}, 0.05f);
      push_b(vp + "mlp.linear_fc2.weight", {vh, vffn}, 0.1f);
      push_b(vp + "mlp.linear_fc2.bias", {vh}, 0.05f);
    }
    push_b("visual.merger.norm.weight", {vh}, 0.5f);
    push_b("visual.merger.norm.bias", {vh}, 0.0f);
    push_b("visual.merger.linear_fc1.weight", {mcols, mcols}, 0.1f);
    push_b("visual.merger.linear_fc1.bias", {mcols}, 0.05f);
    push_b("visual.merger.linear_fc2.weight", {m_hidden, mcols}, 0.1f);
    push_b("visual.merger.linear_fc2.bias", {m_hidden}, 0.05f);
    push_b("visual.deepstack_merger_list.0.norm.weight", {mcols}, 0.5f);
    push_b("visual.deepstack_merger_list.0.norm.bias", {mcols}, 0.0f);
    push_b("visual.deepstack_merger_list.0.linear_fc1.weight", {mcols, mcols}, 0.1f);
    push_b("visual.deepstack_merger_list.0.linear_fc1.bias", {mcols}, 0.05f);
    push_b("visual.deepstack_merger_list.0.linear_fc2.weight", {m_hidden, mcols}, 0.1f);
    push_b("visual.deepstack_merger_list.0.linear_fc2.bias", {m_hidden}, 0.05f);

    const auto pid_str = std::to_string(tela::os::process_id());
    const auto tmp_mm = std::filesystem::temp_directory_path() / ("tela_vk_qwen3vl_mm_" + pid_str + ".safetensors");
    const auto tmp_tok = std::filesystem::temp_directory_path() / ("tela_vk_qwen3vl_tok_" + pid_str);
    std::filesystem::create_directories(tmp_tok);
    {
      auto utf8_of = [](int cp) {
        std::string s;
        if (cp < 0x80) {
          s.push_back(static_cast<char>(cp));
        } else {
          s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
          s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
      };
      std::ofstream vf(tmp_tok / "vocab.json");
      vf << "{";
      int extra = 256;
      for (int b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        const int cp = direct ? b : extra++;
        const std::string tok_s = utf8_of(cp);
        if (b > 0) vf << ",";
        vf << "\"";
        for (char ch : tok_s) {
          if (ch == '"' || ch == '\\') vf << '\\';
          vf << ch;
        }
        vf << "\":" << b;
      }
      vf << "}";
      std::ofstream mf(tmp_tok / "merges.txt");
      mf << "#version: 0.2\n";
      std::ofstream tf(tmp_tok / "tokenizer_config.json");
      tf << "{\"added_tokens_decoder\":{\"256\":{\"content\":\"<|vision_start|>\",\"special\":true},"
            "\"257\":{\"content\":\"<|vision_end|>\",\"special\":true}}}";
    }
    tela::write_safetensors(tmp_mm, me);
    const auto mm_enc = tela::qwen3vl_vk::Encoder::load(ctx, tmp_mm, tela::vk_nn::WeightFormat::bf16, 32, m_hd);
    const tela::text_encoder::Tokenizer tok(tmp_tok);
    std::error_code rm_ec;
    std::filesystem::remove(tmp_mm, rm_ec);
    std::filesystem::remove_all(tmp_tok, rm_ec);

    check_cond(mm_enc.config().has_vision() && mm_enc.config().vision_blocks == 2 &&
                   mm_enc.config().vision_heads == vheads && mm_enc.config().deepstack_count == 1 &&
                   mm_enc.config().patch_cols() == pcols,
               "qwen3vl_vk vision config probe mismatch");

    std::vector<std::uint8_t> img_a(std::size_t(64) * 64 * 3u, 32u);
    std::vector<std::uint8_t> img_b(std::size_t(64) * 64 * 3u, 224u);
    const tela::qwen3vl_vk::Picture pic_a{img_a.data(), 64, 64, 1};
    const tela::qwen3vl_vk::Picture pic_b{img_b.data(), 64, 64, 1};
    const auto out_a1 = mm_enc.encode_multimodal(ctx, ops, tok, std::span(&pic_a, 1), "abc");
    const auto out_a2 = mm_enc.encode_multimodal(ctx, ops, tok, std::span(&pic_a, 1), "abc");
    const auto out_b = mm_enc.encode_multimodal(ctx, ops, tok, std::span(&pic_b, 1), "abc");

    check_cond(!out_a1.tags.empty() && out_a1.states.size() == out_a1.tags.size() * m_hidden,
               "qwen3vl_vk multimodal output size mismatch");
    int vis_tag_count = 0, txt_tag_count = 0;
    for (std::uint8_t tg : out_a1.tags) {
      if (tg == 0u) ++vis_tag_count;
      else ++txt_tag_count;
    }
    check_cond(vis_tag_count == 6 && txt_tag_count > 0, "qwen3vl_vk multimodal tags mismatch (expected 2+4 vision tokens)");
    double det_diff = 0.0, img_diff = 0.0;
    for (std::size_t i = 0; i < out_a1.states.size(); ++i) {
      const float va1 = bf16_to_float(out_a1.states[i]);
      const float va2 = bf16_to_float(out_a2.states[i]);
      const float vb = bf16_to_float(out_b.states[i]);
      check_cond(std::isfinite(va1) && std::isfinite(vb), "qwen3vl_vk multimodal NaN/Inf");
      det_diff = std::max(det_diff, std::abs(double(va1 - va2)));
      img_diff = std::max(img_diff, std::abs(double(va1 - vb)));
    }
    check_cond(det_diff == 0.0, "qwen3vl_vk multimodal non-deterministic");
    check_cond(img_diff > 1e-3, "qwen3vl_vk multimodal output did not respond to input image pixels");
    std::printf("  PASS %-32s seq=%zu vis_tags=%d img_diff=%.5f\n", "qwen3vl_vk vision+MRoPE+DS", out_a1.tags.size(),
                vis_tag_count, img_diff);
  }

  std::printf("vk_qwen3vl OK\n");
  return 0;
}
