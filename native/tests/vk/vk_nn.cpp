#include "core/dtype.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "nn/ctx.h"
#include "nn/tensor.h"
#include "nn/vk.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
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

std::vector<double> attn_ref(const std::vector<double>& q, const std::vector<double>& k, const std::vector<double>& v,
                             int seq, int q_heads, int kv_heads, int head_dim, bool causal) {
  const double scale = 1.0 / std::sqrt(double(head_dim));
  const int group = q_heads / kv_heads;
  std::vector<double> out(q.size(), 0.0);
  std::vector<double> scores(std::size_t(seq), 0.0);
  for (int qi = 0; qi < seq; ++qi) {
    const int limit = causal ? (qi + 1) : seq;
    for (int qh = 0; qh < q_heads; ++qh) {
      const int kh = qh / group;
      const std::size_t qb = (std::size_t(qi) * q_heads + qh) * head_dim;
      double m = -1e300;
      for (int ki = 0; ki < limit; ++ki) {
        const std::size_t kb = (std::size_t(ki) * kv_heads + kh) * head_dim;
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) dot += q[qb + d] * k[kb + d];
        scores[std::size_t(ki)] = dot * scale;
        m = std::max(m, scores[std::size_t(ki)]);
      }
      double sum = 0.0;
      for (int ki = 0; ki < limit; ++ki) {
        scores[std::size_t(ki)] = std::exp(scores[std::size_t(ki)] - m);
        sum += scores[std::size_t(ki)];
      }
      for (int d = 0; d < head_dim; ++d) {
        double acc = 0.0;
        for (int ki = 0; ki < limit; ++ki) {
          const std::size_t kb = (std::size_t(ki) * kv_heads + kh) * head_dim;
          acc += scores[std::size_t(ki)] * v[kb + d];
        }
        out[qb + d] = sum > 0.0 ? acc / sum : 0.0;
      }
    }
  }
  return out;
}

struct HostBlock {
  std::vector<BF16> norm1, q, k, v, o, norm2, gu, down;
};

HostBlock make_block(std::mt19937& rng, const tela::vk_nn::BlockConfig& cfg) {
  HostBlock b;
  const float inv_h = 1.0f / std::sqrt(float(cfg.hidden));
  const float inv_i = 1.0f / std::sqrt(float(cfg.intermediate));
  b.norm1.assign(std::size_t(cfg.hidden), float_to_bf16(1.0f));
  b.norm2.assign(std::size_t(cfg.hidden), float_to_bf16(1.0f));
  b.q = rand_bf16(rng, std::size_t(cfg.q_heads * cfg.head_dim) * cfg.hidden, inv_h);
  b.k = rand_bf16(rng, std::size_t(cfg.kv_heads * cfg.head_dim) * cfg.hidden, inv_h);
  b.v = rand_bf16(rng, std::size_t(cfg.kv_heads * cfg.head_dim) * cfg.hidden, inv_h);
  b.o = rand_bf16(rng, std::size_t(cfg.hidden) * (cfg.q_heads * cfg.head_dim), inv_h);
  b.gu = rand_bf16(rng, std::size_t(cfg.intermediate * 2) * cfg.hidden, inv_h);
  b.down = rand_bf16(rng, std::size_t(cfg.hidden) * cfg.intermediate, inv_i);
  return b;
}

void run_block_ref(std::vector<double>& hidden, const HostBlock& b, const tela::vk_nn::BlockConfig& cfg, int seq) {
  auto n1 = rmsnorm_ref(hidden, b.norm1, seq, cfg.hidden, cfg.rms_eps);
  auto q = linear_ref(n1, b.q, seq, cfg.q_heads * cfg.head_dim, cfg.hidden);
  auto k = linear_ref(n1, b.k, seq, cfg.kv_heads * cfg.head_dim, cfg.hidden);
  auto v = linear_ref(n1, b.v, seq, cfg.kv_heads * cfg.head_dim, cfg.hidden);
  rope_ref(q, seq, cfg.q_heads, cfg.head_dim, cfg.rope_theta);
  rope_ref(k, seq, cfg.kv_heads, cfg.head_dim, cfg.rope_theta);
  auto ao = attn_ref(q, k, v, seq, cfg.q_heads, cfg.kv_heads, cfg.head_dim, cfg.causal);
  auto o = linear_ref(ao, b.o, seq, cfg.hidden, cfg.q_heads * cfg.head_dim);
  for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] += o[i];

  auto n2 = rmsnorm_ref(hidden, b.norm2, seq, cfg.hidden, cfg.rms_eps);
  auto gu = linear_ref(n2, b.gu, seq, cfg.intermediate * 2, cfg.hidden);
  std::vector<double> mid(std::size_t(seq) * std::size_t(cfg.intermediate), 0.0);
  for (int r = 0; r < seq; ++r) {
    for (int c = 0; c < cfg.intermediate; ++c) {
      const double g = gu[std::size_t(r) * cfg.intermediate * 2 + c];
      const double u = gu[std::size_t(r) * cfg.intermediate * 2 + cfg.intermediate + c];
      mid[std::size_t(r) * cfg.intermediate + c] = (g / (1.0 + std::exp(-g))) * u;
    }
  }
  auto d = linear_ref(mid, b.down, seq, cfg.hidden, cfg.intermediate);
  for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] += d[i];
}

void test_nn_headers_cuda_free() {
  auto ctx = tela::nn::Ctx::measure();
  auto scope = ctx.scope();
  const auto t = ctx.alloc<tela::BF16Elem>(4, 8);
  check_cond(t.rows == 4 && t.cols == 8 && ctx.total_bytes() >= 256, "nn::Ctx::measure failed");
}

}

int main() {
  test_nn_headers_cuda_free();

  if (!tela::os::has_vulkan_driver()) {
    std::fprintf(stderr, "vk_nn: Vulkan loader not available (skip)\n");
    return 77;
  }
  if (tela::vk::enumerate_devices().empty()) {
    std::fprintf(stderr, "vk_nn: no Vulkan compute devices found (skip)\n");
    return 77;
  }

  tela::vk::Context ctx(0, true);
  tela::vk_ops::Kernels ops(ctx);
  std::mt19937 rng(0x5A172026u);

  tela::vk_nn::BlockConfig cfg;
  cfg.hidden = 128;
  cfg.intermediate = 256;
  cfg.q_heads = 4;
  cfg.kv_heads = 2;
  cfg.head_dim = 32;
  cfg.rms_eps = 1e-5f;
  cfg.rope_theta = 10000.0f;
  cfg.causal = true;

  constexpr int k_layers = 2;
  constexpr int k_seq = 16;

  std::vector<HostBlock> host_blocks;
  host_blocks.reserve(k_layers);
  std::vector<std::pair<std::string, tela::TensorView>> entries;
  auto push_1d = [&](std::string name, const std::vector<BF16>& vec) {
    entries.push_back({std::move(name),
                       {tela::Dtype::bf16, {static_cast<std::int64_t>(vec.size())},
                        reinterpret_cast<const std::byte*>(vec.data()), vec.size() * sizeof(BF16), 0}});
  };
  auto push_2d = [&](std::string name, const std::vector<BF16>& vec, int rows, int cols) {
    entries.push_back({std::move(name),
                       {tela::Dtype::bf16, {rows, cols}, reinterpret_cast<const std::byte*>(vec.data()),
                        vec.size() * sizeof(BF16), 0}});
  };

  for (int l = 0; l < k_layers; ++l) {
    host_blocks.push_back(make_block(rng, cfg));
    const HostBlock& b = host_blocks.back();
    const std::string p = "layers." + std::to_string(l) + ".";
    push_1d(p + "norm1.weight", b.norm1);
    push_2d(p + "q_proj.weight", b.q, cfg.q_heads * cfg.head_dim, cfg.hidden);
    push_2d(p + "k_proj.weight", b.k, cfg.kv_heads * cfg.head_dim, cfg.hidden);
    push_2d(p + "v_proj.weight", b.v, cfg.kv_heads * cfg.head_dim, cfg.hidden);
    push_2d(p + "o_proj.weight", b.o, cfg.hidden, cfg.q_heads * cfg.head_dim);
    push_1d(p + "norm2.weight", b.norm2);
    push_2d(p + "gate_up_proj.weight", b.gu, cfg.intermediate * 2, cfg.hidden);
    push_2d(p + "down_proj.weight", b.down, cfg.hidden, cfg.intermediate);
  }

  const auto tmp = std::filesystem::temp_directory_path() /
                   ("tela_vk_transformer_" + std::to_string(tela::os::process_id()) + ".safetensors");
  tela::write_safetensors(tmp, entries);

  std::vector<tela::vk_nn::TransformerBlock> gpu_blocks;
  {
    tela::Safetensors st(tmp);
    for (int l = 0; l < k_layers; ++l) {
      gpu_blocks.push_back(tela::vk_nn::TransformerBlock::load_bf16(ctx, st, "layers." + std::to_string(l) + ".", cfg));
    }
  }
  std::error_code ec;
  std::filesystem::remove(tmp, ec);

  const auto x0 = rand_bf16(rng, std::size_t(k_seq) * std::size_t(cfg.hidden), 0.5f);
  std::vector<double> ref(x0.size());
  for (std::size_t i = 0; i < x0.size(); ++i) ref[i] = double(bf16_to_float(x0[i]));
  for (const HostBlock& b : host_blocks) run_block_ref(ref, b, cfg, k_seq);

  std::size_t scratch_need = 0;
  for (const auto& gb : gpu_blocks) {
    scratch_need = std::max(scratch_need, gb.scratch_bytes(k_seq, ctx.info().min_storage_buffer_align));
  }
  tela::vk::Arena arena(ctx, scratch_need, tela::vk::MemoryUsage::device_local);

  tela::vk::Buffer d_hidden(ctx, x0.size() * sizeof(BF16), tela::vk::MemoryUsage::device_local);
  d_hidden.upload(ctx, x0.data(), x0.size() * sizeof(BF16));

  tela::vk::Timer timer(ctx);
  const auto t0 = std::chrono::steady_clock::now();
  {
    tela::vk::Batch batch(ctx, &timer);
    for (const auto& gb : gpu_blocks) {
      gb.record(batch, ops, arena, tela::vk_ops::whole(d_hidden), k_seq, 0);
    }
    batch.submit();
  }
  const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const double gpu_ms = timer.elapsed_ms();

  std::vector<BF16> got(x0.size());
  d_hidden.download(ctx, got.data(), got.size() * sizeof(BF16));

  double max_abs = 0.0, num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = std::abs(double(bf16_to_float(got[i])) - ref[i]);
    max_abs = std::max(max_abs, d);
    num += d * d;
    den += ref[i] * ref[i];
  }
  const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
  if (rel_l2 > 0.02 || max_abs > 0.15) {
    std::fprintf(stderr, "FAIL vk_nn 2-layer transformer: max_abs=%.6g rel_l2=%.6g\n", max_abs, rel_l2);
    return 1;
  }

  std::printf("vk_nn OK: 2-layer Safetensors Transformer on %s (single vk::Batch, arena=%zu B)\n",
              ctx.info().name.c_str(), arena.capacity());
  std::printf("  PASS fp64_oracle max_abs=%.5f rel_l2=%.5f | gpu=%.3f ms wall=%.3f ms\n", max_abs, rel_l2, gpu_ms,
              wall_ms);
  return 0;
}
