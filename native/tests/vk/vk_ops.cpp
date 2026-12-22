#include "core/dtype.h"
#include "core/os.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using tela::vk::Buffer;
using tela::vk::Context;
using tela::vk::MemoryUsage;
using tela::vk_ops::Kernels;
using tela::vk_ops::pack_bf16;
using tela::vk_ops::pack_fp16;
using tela::vk_ops::unpack_bf16;
using tela::vk_ops::unpack_fp16;

float decode_e2m1_ref(std::uint8_t code) {
  const std::uint32_t sign = (std::uint32_t(code) & 0x8u) << 28u;
  const std::uint32_t mag = std::uint32_t(code) & 0x7u;
  const std::uint32_t exp = mag >> 1u;
  const std::uint32_t mant = mag & 1u;
  const std::uint32_t bits = exp == 0u ? (mant ? 0x3F000000u : 0u) : (((exp + 126u) << 23u) | (mant << 22u));
  return tela::host_dtype::bits_f32(sign | bits);
}

void check_cond(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

std::vector<std::uint16_t> rand_bf16(std::mt19937& rng, std::size_t n, float lo = -1.5f, float hi = 1.5f) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<std::uint16_t> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = pack_bf16(dist(rng));
  return out;
}

std::vector<float> rand_f32(std::mt19937& rng, std::size_t n, float lo = -1.0f, float hi = 1.0f) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = dist(rng);
  return out;
}

std::vector<std::int8_t> rand_i8(std::mt19937& rng, std::size_t n) {
  std::uniform_int_distribution<int> dist(-127, 127);
  std::vector<std::int8_t> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<std::int8_t>(dist(rng));
  return out;
}

void check_close_bf16(const char* name, const std::vector<std::uint16_t>& got, const std::vector<double>& ref,
                      double max_abs_tol, double rel_l2_tol) {
  check_cond(got.size() == ref.size(), name);
  double max_abs = 0.0;
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double g = double(unpack_bf16(got[i]));
    const double r = ref[i];
    const double d = std::abs(g - r);
    max_abs = std::max(max_abs, d);
    num += d * d;
    den += r * r;
  }
  const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
  if (max_abs > max_abs_tol || rel_l2 > rel_l2_tol) {
    std::fprintf(stderr, "FAIL %s: max_abs=%.6g (tol %.6g) rel_l2=%.6g (tol %.6g)\n", name, max_abs, max_abs_tol,
                 rel_l2, rel_l2_tol);
    throw std::runtime_error(name);
  }
  std::printf("  PASS %-32s max_abs=%.5f rel_l2=%.5f\n", name, max_abs, rel_l2);
}

void test_gemm_bf16(Context& ctx, Kernels& k, std::mt19937& rng, int m, int n, int cols_k, bool with_bias,
                    const char* label) {
  const auto a = rand_bf16(rng, std::size_t(m) * std::size_t(cols_k), -1.0f, 1.0f);
  const auto b = rand_bf16(rng, std::size_t(n) * std::size_t(cols_k), -1.0f, 1.0f);
  const auto bias = with_bias ? rand_bf16(rng, std::size_t(n), -0.5f, 0.5f) : std::vector<std::uint16_t>{};

  std::vector<double> ref(std::size_t(m) * std::size_t(n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      double acc = with_bias ? double(unpack_bf16(bias[std::size_t(c)])) : 0.0;
      for (int i = 0; i < cols_k; ++i) {
        acc += double(unpack_bf16(a[std::size_t(r) * cols_k + i])) *
               double(unpack_bf16(b[std::size_t(c) * cols_k + i]));
      }
      ref[std::size_t(r) * n + c] = acc;
    }
  }

  Buffer da(ctx, a.size() * 2, MemoryUsage::device_local);
  Buffer db(ctx, b.size() * 2, MemoryUsage::device_local);
  Buffer dc(ctx, ref.size() * 2, MemoryUsage::device_local);
  Buffer dbias;
  da.upload(ctx, a.data(), a.size() * 2);
  db.upload(ctx, b.data(), b.size() * 2);
  if (with_bias) {
    dbias = Buffer(ctx, bias.size() * 2, MemoryUsage::device_local);
    dbias.upload(ctx, bias.data(), bias.size() * 2);
  }

  k.gemm_bf16(ctx, da, db, with_bias ? &dbias : nullptr, dc, m, n, cols_k);
  std::vector<std::uint16_t> got(ref.size());
  dc.download(ctx, got.data(), got.size() * 2);
  check_close_bf16(label, got, ref, 0.12, 0.008);
}

void test_gemm_int8(Context& ctx, Kernels& k, std::mt19937& rng, int m, int n, int cols_k, bool with_bias,
                    const char* label) {
  const auto a = rand_bf16(rng, std::size_t(m) * std::size_t(cols_k), -1.0f, 1.0f);
  const auto b = rand_i8(rng, std::size_t(n) * std::size_t(cols_k));
  const auto scale = rand_f32(rng, std::size_t(n), 0.005f, 0.02f);
  const auto bias = with_bias ? rand_bf16(rng, std::size_t(n), -0.5f, 0.5f) : std::vector<std::uint16_t>{};

  std::vector<double> ref(std::size_t(m) * std::size_t(n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      double acc = 0.0;
      for (int i = 0; i < cols_k; ++i) {
        acc += double(unpack_bf16(a[std::size_t(r) * cols_k + i])) * double(b[std::size_t(c) * cols_k + i]);
      }
      acc *= double(scale[std::size_t(c)]);
      if (with_bias) acc += double(unpack_bf16(bias[std::size_t(c)]));
      ref[std::size_t(r) * n + c] = acc;
    }
  }

  Buffer da(ctx, a.size() * 2, MemoryUsage::device_local);
  Buffer db(ctx, b.size(), MemoryUsage::device_local);
  Buffer ds(ctx, scale.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dc(ctx, ref.size() * 2, MemoryUsage::device_local);
  Buffer dbias;
  da.upload(ctx, a.data(), a.size() * 2);
  db.upload(ctx, b.data(), b.size());
  ds.upload(ctx, scale.data(), scale.size() * sizeof(float));
  if (with_bias) {
    dbias = Buffer(ctx, bias.size() * 2, MemoryUsage::device_local);
    dbias.upload(ctx, bias.data(), bias.size() * 2);
  }

  k.gemm_int8(ctx, da, db, ds, with_bias ? &dbias : nullptr, dc, m, n, cols_k);
  std::vector<std::uint16_t> got(ref.size());
  dc.download(ctx, got.data(), got.size() * 2);
  check_close_bf16(label, got, ref, 0.12, 0.008);
}

void test_rmsnorm(Context& ctx, Kernels& k, std::mt19937& rng, int rows, int cols, bool with_w, bool with_ada,
                  bool with_res, const char* label) {
  constexpr float k_eps = 1e-5f;
  const auto x = rand_bf16(rng, std::size_t(rows) * std::size_t(cols), -2.0f, 2.0f);
  const auto w = with_w ? rand_bf16(rng, std::size_t(cols), 0.25f, 2.0f) : std::vector<std::uint16_t>{};
  const auto shift = with_ada ? rand_f32(rng, std::size_t(cols), -0.5f, 0.5f) : std::vector<float>{};
  const auto scale = with_ada ? rand_f32(rng, std::size_t(cols), -0.5f, 0.5f) : std::vector<float>{};
  const auto res = with_res ? rand_bf16(rng, std::size_t(rows) * std::size_t(cols), -1.0f, 1.0f)
                            : std::vector<std::uint16_t>{};
  const auto gate = with_res ? rand_f32(rng, std::size_t(cols), 0.1f, 1.2f) : std::vector<float>{};

  std::vector<double> ref(x.size(), 0.0);
  for (int r = 0; r < rows; ++r) {
    double sum_sq = 0.0;
    for (int c = 0; c < cols; ++c) {
      double xv = double(unpack_bf16(x[std::size_t(r) * cols + c]));
      if (with_res) xv += double(unpack_bf16(res[std::size_t(r) * cols + c])) * double(gate[std::size_t(c)]);
      sum_sq += xv * xv;
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / double(cols) + double(k_eps));
    for (int c = 0; c < cols; ++c) {
      double xv = double(unpack_bf16(x[std::size_t(r) * cols + c]));
      if (with_res) xv += double(unpack_bf16(res[std::size_t(r) * cols + c])) * double(gate[std::size_t(c)]);
      double y = xv * inv_rms;
      if (with_w) y *= double(unpack_bf16(w[std::size_t(c)]));
      if (with_ada) y = y * (1.0 + double(scale[std::size_t(c)])) + double(shift[std::size_t(c)]);
      ref[std::size_t(r) * cols + c] = y;
    }
  }

  Buffer dx(ctx, x.size() * 2, MemoryUsage::device_local);
  Buffer dout(ctx, x.size() * 2, MemoryUsage::device_local);
  dx.upload(ctx, x.data(), x.size() * 2);
  Buffer dw, dshift, dscale, dres, dgate;
  if (with_w) {
    dw = Buffer(ctx, w.size() * 2, MemoryUsage::device_local);
    dw.upload(ctx, w.data(), w.size() * 2);
  }
  if (with_ada) {
    dshift = Buffer(ctx, shift.size() * sizeof(float), MemoryUsage::device_local);
    dscale = Buffer(ctx, scale.size() * sizeof(float), MemoryUsage::device_local);
    dshift.upload(ctx, shift.data(), shift.size() * sizeof(float));
    dscale.upload(ctx, scale.data(), scale.size() * sizeof(float));
  }
  if (with_res) {
    dres = Buffer(ctx, res.size() * 2, MemoryUsage::device_local);
    dgate = Buffer(ctx, gate.size() * sizeof(float), MemoryUsage::device_local);
    dres.upload(ctx, res.data(), res.size() * 2);
    dgate.upload(ctx, gate.data(), gate.size() * sizeof(float));
  }

  k.rmsnorm_bf16(ctx, dx, with_w ? &dw : nullptr, with_ada ? &dshift : nullptr, with_ada ? &dscale : nullptr,
                 with_res ? &dres : nullptr, with_res ? &dgate : nullptr, dout, rows, cols, k_eps);
  std::vector<std::uint16_t> got(ref.size());
  dout.download(ctx, got.data(), got.size() * 2);
  check_close_bf16(label, got, ref, 0.05, 0.006);
}

void test_swiglu(Context& ctx, Kernels& k, std::mt19937& rng, int rows, int cols) {
  const auto in = rand_bf16(rng, std::size_t(rows) * std::size_t(cols) * 2u, -3.0f, 3.0f);
  std::vector<double> ref(std::size_t(rows) * std::size_t(cols));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const double g = double(unpack_bf16(in[std::size_t(r) * cols * 2 + c]));
      const double u = double(unpack_bf16(in[std::size_t(r) * cols * 2 + cols + c]));
      ref[std::size_t(r) * cols + c] = (g / (1.0 + std::exp(-g))) * u;
    }
  }
  Buffer din(ctx, in.size() * 2, MemoryUsage::device_local);
  Buffer dout(ctx, ref.size() * 2, MemoryUsage::device_local);
  din.upload(ctx, in.data(), in.size() * 2);
  k.swiglu_bf16(ctx, din, dout, rows, cols);
  std::vector<std::uint16_t> got(ref.size());
  dout.download(ctx, got.data(), got.size() * 2);
  check_close_bf16("swiglu_bf16", got, ref, 0.08, 0.006);
}

void test_gelu_tanh(Context& ctx, Kernels& k, std::mt19937& rng, std::size_t count, const char* label) {
  const auto in = rand_bf16(rng, count, -4.0f, 4.0f);
  std::vector<double> ref(count);
  constexpr double k_c = 0.7978845608028654;
  for (std::size_t i = 0; i < count; ++i) {
    const double x = double(unpack_bf16(in[i]));
    ref[i] = 0.5 * x * (1.0 + std::tanh(k_c * (x + 0.044715 * x * x * x)));
  }
  const std::size_t buf_bytes = ((count + 1u) / 2u) * sizeof(std::uint32_t);
  std::vector<std::uint16_t> padded(buf_bytes / 2u, 0u);
  std::copy(in.begin(), in.end(), padded.begin());

  Buffer dx(ctx, buf_bytes, MemoryUsage::device_local);
  dx.upload(ctx, padded.data(), buf_bytes);
  k.gelu_tanh_bf16(ctx, dx, count);
  std::vector<std::uint16_t> got_padded(buf_bytes / 2u, 0u);
  dx.download(ctx, got_padded.data(), buf_bytes);
  std::vector<std::uint16_t> got(got_padded.begin(), got_padded.begin() + std::ptrdiff_t(count));
  check_close_bf16(label, got, ref, 0.04, 0.006);
}

void test_rope(Context& ctx, Kernels& k, std::mt19937& rng) {
  constexpr int k_tokens = 11;
  constexpr int k_q_heads = 4;
  constexpr int k_kv_heads = 2;
  constexpr int k_head_dim = 64;
  constexpr int k_rotary_dim = 48;
  constexpr float k_theta = 10000.0f;
  constexpr int k_pos_offset = 7;

  auto q = rand_bf16(rng, std::size_t(k_tokens) * k_q_heads * k_head_dim, -1.5f, 1.5f);
  auto kv = rand_bf16(rng, std::size_t(k_tokens) * k_kv_heads * k_head_dim, -1.5f, 1.5f);
  std::vector<double> q_ref(q.size()), k_ref(kv.size());
  for (std::size_t i = 0; i < q.size(); ++i) q_ref[i] = double(unpack_bf16(q[i]));
  for (std::size_t i = 0; i < kv.size(); ++i) k_ref[i] = double(unpack_bf16(kv[i]));

  const int half = k_rotary_dim / 2;
  const double log_theta = std::log(double(k_theta));
  auto apply_ref = [&](std::vector<double>& buf, int heads) {
    for (int t = 0; t < k_tokens; ++t) {
      const double pos = double(k_pos_offset + t);
      for (int h = 0; h < heads; ++h) {
        const std::size_t base = (std::size_t(t) * heads + h) * k_head_dim;
        for (int p = 0; p < half; ++p) {
          const double inv_freq = std::exp(double(p) * (-2.0 * log_theta / double(k_rotary_dim)));
          const double ang = pos * inv_freq;
          const double c = std::cos(ang);
          const double s = std::sin(ang);
          const double x0 = buf[base + p];
          const double x1 = buf[base + p + half];
          buf[base + p] = x0 * c - x1 * s;
          buf[base + p + half] = x0 * s + x1 * c;
        }
      }
    }
  };
  apply_ref(q_ref, k_q_heads);
  apply_ref(k_ref, k_kv_heads);

  Buffer dq(ctx, q.size() * 2, MemoryUsage::device_local);
  Buffer dk(ctx, kv.size() * 2, MemoryUsage::device_local);
  dq.upload(ctx, q.data(), q.size() * 2);
  dk.upload(ctx, kv.data(), kv.size() * 2);

  tela::vk_ops::RopeParams rp;
  rp.theta = k_theta;
  rp.head_dim = k_head_dim;
  rp.rotary_dim = k_rotary_dim;
  rp.pos_offset = k_pos_offset;
  k.rope_neox_bf16(ctx, dq, &dk, k_tokens, k_q_heads, k_kv_heads, rp);

  std::vector<std::uint16_t> q_got(q.size()), k_got(kv.size());
  dq.download(ctx, q_got.data(), q_got.size() * 2);
  dk.download(ctx, k_got.data(), k_got.size() * 2);
  check_close_bf16("rope_neox_bf16 (Q partial)", q_got, q_ref, 0.03, 0.005);
  check_close_bf16("rope_neox_bf16 (K partial)", k_got, k_ref, 0.03, 0.005);
}

void test_attn(Context& ctx, Kernels& k, std::mt19937& rng, int q_len, int kv_len, int q_heads, int kv_heads,
               int head_dim, bool causal, const char* label) {
  const auto q = rand_bf16(rng, std::size_t(q_len) * q_heads * head_dim, -1.0f, 1.0f);
  const auto kk = rand_bf16(rng, std::size_t(kv_len) * kv_heads * head_dim, -1.0f, 1.0f);
  const auto v = rand_bf16(rng, std::size_t(kv_len) * kv_heads * head_dim, -1.0f, 1.0f);
  const double scale = 1.0 / std::sqrt(double(head_dim));
  const int group = q_heads / kv_heads;

  std::vector<double> ref(q.size(), 0.0);
  std::vector<double> scores(std::size_t(kv_len), 0.0);
  for (int qi = 0; qi < q_len; ++qi) {
    const int limit = causal ? std::min(kv_len, qi + (kv_len >= q_len ? kv_len - q_len : 0) + 1) : kv_len;
    for (int qh = 0; qh < q_heads; ++qh) {
      const int kh = qh / group;
      const std::size_t q_base = (std::size_t(qi) * q_heads + qh) * head_dim;
      double m = -1e300;
      for (int ki = 0; ki < limit; ++ki) {
        const std::size_t kv_base = (std::size_t(ki) * kv_heads + kh) * head_dim;
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) {
          dot += double(unpack_bf16(q[q_base + d])) * double(unpack_bf16(kk[kv_base + d]));
        }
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
          const std::size_t kv_base = (std::size_t(ki) * kv_heads + kh) * head_dim;
          acc += scores[std::size_t(ki)] * double(unpack_bf16(v[kv_base + d]));
        }
        ref[q_base + d] = sum > 0.0 ? acc / sum : 0.0;
      }
    }
  }

  Buffer dq(ctx, q.size() * 2, MemoryUsage::device_local);
  Buffer dk(ctx, kk.size() * 2, MemoryUsage::device_local);
  Buffer dv(ctx, v.size() * 2, MemoryUsage::device_local);
  Buffer do_buf(ctx, ref.size() * 2, MemoryUsage::device_local);
  dq.upload(ctx, q.data(), q.size() * 2);
  dk.upload(ctx, kk.data(), kk.size() * 2);
  dv.upload(ctx, v.data(), v.size() * 2);

  tela::vk_ops::AttnParams ap;
  ap.q_len = q_len;
  ap.kv_len = kv_len;
  ap.q_heads = q_heads;
  ap.kv_heads = kv_heads;
  ap.head_dim = head_dim;
  ap.causal = causal;
  k.attn_bf16(ctx, dq, dk, dv, do_buf, ap);

  std::vector<std::uint16_t> got(ref.size());
  do_buf.download(ctx, got.data(), got.size() * 2);
  check_close_bf16(label, got, ref, 0.03, 0.006);
}

void test_determinism_and_errors(Context& ctx, Kernels& k, std::mt19937& rng) {
  const auto a = rand_bf16(rng, 17 * 33);
  const auto b = rand_bf16(rng, 64 * 33);
  Buffer da(ctx, a.size() * 2, MemoryUsage::device_local);
  Buffer db(ctx, b.size() * 2, MemoryUsage::device_local);
  Buffer dc(ctx, 17 * 64 * 2, MemoryUsage::device_local);
  da.upload(ctx, a.data(), a.size() * 2);
  db.upload(ctx, b.data(), b.size() * 2);

  std::vector<std::uint16_t> run0(17 * 64), run1(17 * 64);
  k.gemm_bf16(ctx, da, db, nullptr, dc, 17, 64, 33);
  dc.download(ctx, run0.data(), run0.size() * 2);
  k.gemm_bf16(ctx, da, db, nullptr, dc, 17, 64, 33);
  dc.download(ctx, run1.data(), run1.size() * 2);
  check_cond(run0 == run1, "gemm_bf16 must be bit-exact deterministic across repeats");

  bool threw = false;
  try {
    k.gemm_bf16(ctx, da, db, nullptr, dc, 17, 63, 33);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check_cond(threw, "gemm_bf16 must reject odd n");
}

void test_gemm_int4(Context& ctx, Kernels& k, std::mt19937& rng, int m, int n, int cols_k, int group_size,
                    bool with_bias, const char* label) {
  const auto a = rand_bf16(rng, std::size_t(m) * std::size_t(cols_k), -1.0f, 1.0f);
  const int groups_per_row = (cols_k + group_size - 1) / group_size;
  std::uniform_int_distribution<int> qdist(-8, 7);
  std::vector<std::int8_t> b_q(std::size_t(n) * std::size_t(cols_k));
  for (auto& x : b_q) x = static_cast<std::int8_t>(qdist(rng));

  const std::size_t row_words = (std::size_t(cols_k) + 7u) / 8u;
  std::vector<std::uint32_t> b_packed(std::size_t(n) * row_words, 0u);
  for (int row = 0; row < n; ++row) {
    for (int col = 0; col < cols_k; ++col) {
      const std::int8_t v = b_q[std::size_t(row) * cols_k + col];
      b_packed[std::size_t(row) * row_words + (std::size_t(col) >> 3u)] |=
          (std::uint32_t(v) & 0xFu) << ((std::size_t(col) & 7u) * 4u);
    }
  }
  const auto scales = rand_f32(rng, std::size_t(n) * std::size_t(groups_per_row), 0.01f, 0.08f);
  const auto bias = with_bias ? rand_bf16(rng, std::size_t(n), -0.5f, 0.5f) : std::vector<std::uint16_t>{};

  std::vector<double> ref(std::size_t(m) * std::size_t(n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      double acc = with_bias ? double(unpack_bf16(bias[std::size_t(c)])) : 0.0;
      for (int i = 0; i < cols_k; ++i) {
        const int g = i / group_size;
        const double w = double(b_q[std::size_t(c) * cols_k + i]) * double(scales[std::size_t(c) * groups_per_row + g]);
        acc += double(unpack_bf16(a[std::size_t(r) * cols_k + i])) * w;
      }
      ref[std::size_t(r) * n + c] = acc;
    }
  }

  Buffer da(ctx, a.size() * 2, MemoryUsage::device_local);
  Buffer db(ctx, b_packed.size() * sizeof(std::uint32_t), MemoryUsage::device_local);
  Buffer ds(ctx, scales.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dc(ctx, ref.size() * 2, MemoryUsage::device_local);
  Buffer dbias;
  da.upload(ctx, a.data(), a.size() * 2);
  db.upload(ctx, b_packed.data(), b_packed.size() * sizeof(std::uint32_t));
  ds.upload(ctx, scales.data(), scales.size() * sizeof(float));
  if (with_bias) {
    dbias = Buffer(ctx, bias.size() * 2, MemoryUsage::device_local);
    dbias.upload(ctx, bias.data(), bias.size() * 2);
  }
  k.gemm_int4(ctx, da, db, ds, with_bias ? &dbias : nullptr, dc, m, n, cols_k, group_size);
  std::vector<std::uint16_t> got(ref.size());
  dc.download(ctx, got.data(), got.size() * 2);
  check_close_bf16(label, got, ref, 0.08, 0.008);
}

void test_gemm_nvfp4(Context& ctx, Kernels& k, std::mt19937& rng, int m, int n, int cols_k, bool with_bias,
                     const char* label) {
  const auto a = rand_bf16(rng, std::size_t(m) * std::size_t(cols_k), -1.0f, 1.0f);
  const int blocks_per_row = (cols_k + 15) / 16;
  constexpr float k_global_scale = 0.025f;

  std::uniform_int_distribution<int> e2m1_dist(0, 15);
  std::uniform_int_distribution<int> ue4m3_dist(1, 96);
  std::vector<std::uint8_t> codes(std::size_t(n) * std::size_t(cols_k));
  std::vector<std::uint8_t> bscales(std::size_t(n) * std::size_t(blocks_per_row));
  for (auto& x : codes) x = static_cast<std::uint8_t>(e2m1_dist(rng));
  for (auto& x : bscales) x = static_cast<std::uint8_t>(ue4m3_dist(rng));

  const std::size_t row_words = (std::size_t(cols_k) + 7u) / 8u;
  std::vector<std::uint32_t> b_packed(std::size_t(n) * row_words, 0u);
  for (int row = 0; row < n; ++row) {
    for (int col = 0; col < cols_k; ++col) {
      const std::uint8_t v = codes[std::size_t(row) * cols_k + col];
      b_packed[std::size_t(row) * row_words + (std::size_t(col) >> 3u)] |=
          (std::uint32_t(v) & 0xFu) << ((std::size_t(col) & 7u) * 4u);
    }
  }
  const std::size_t bs_words = (bscales.size() + 3u) / 4u;
  std::vector<std::uint32_t> bs_packed(bs_words, 0u);
  for (std::size_t i = 0; i < bscales.size(); ++i) {
    bs_packed[i >> 2u] |= std::uint32_t(bscales[i]) << ((i & 3u) * 8u);
  }
  const auto bias = with_bias ? rand_bf16(rng, std::size_t(n), -0.5f, 0.5f) : std::vector<std::uint16_t>{};

  std::vector<double> ref(std::size_t(m) * std::size_t(n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      double acc = 0.0;
      for (int i = 0; i < cols_k; ++i) {
        const float w_e2m1 = decode_e2m1_ref(codes[std::size_t(c) * cols_k + i]);
        const float bs = tela::host_dtype::e4m3_to_float(bscales[std::size_t(c) * blocks_per_row + (i >> 4)]);
        acc += double(unpack_bf16(a[std::size_t(r) * cols_k + i])) * double(w_e2m1) * double(bs);
      }
      acc *= double(k_global_scale);
      if (with_bias) acc += double(unpack_bf16(bias[std::size_t(c)]));
      ref[std::size_t(r) * n + c] = acc;
    }
  }

  Buffer da(ctx, a.size() * 2, MemoryUsage::device_local);
  Buffer db(ctx, b_packed.size() * sizeof(std::uint32_t), MemoryUsage::device_local);
  Buffer dbs(ctx, bs_packed.size() * sizeof(std::uint32_t), MemoryUsage::device_local);
  Buffer dc(ctx, ref.size() * 2, MemoryUsage::device_local);
  Buffer dbias;
  da.upload(ctx, a.data(), a.size() * 2);
  db.upload(ctx, b_packed.data(), b_packed.size() * sizeof(std::uint32_t));
  dbs.upload(ctx, bs_packed.data(), bs_packed.size() * sizeof(std::uint32_t));
  if (with_bias) {
    dbias = Buffer(ctx, bias.size() * 2, MemoryUsage::device_local);
    dbias.upload(ctx, bias.data(), bias.size() * 2);
  }
  k.gemm_nvfp4(ctx, da, db, dbs, k_global_scale, with_bias ? &dbias : nullptr, dc, m, n, cols_k);
  std::vector<std::uint16_t> got(ref.size());
  dc.download(ctx, got.data(), got.size() * 2);
  check_close_bf16(label, got, ref, 0.12, 0.008);
}

void test_gemm_fp16_and_coop(Context& ctx, Kernels& k, std::mt19937& rng) {
  constexpr int k_m = 64, k_n = 64, k_k = 64;
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<std::uint16_t> a(k_m * k_k), b(k_n * k_k), bias(k_n);
  for (auto& x : a) x = pack_fp16(dist(rng));
  for (auto& x : b) x = pack_fp16(dist(rng));
  for (auto& x : bias) x = pack_fp16(dist(rng) * 0.5f);

  std::vector<double> ref(k_m * k_n, 0.0);
  for (int r = 0; r < k_m; ++r) {
    for (int c = 0; c < k_n; ++c) {
      double acc = double(unpack_fp16(bias[std::size_t(c)]));
      for (int i = 0; i < k_k; ++i) {
        acc += double(unpack_fp16(a[std::size_t(r) * k_k + i])) * double(unpack_fp16(b[std::size_t(c) * k_k + i]));
      }
      ref[std::size_t(r) * k_n + c] = acc;
    }
  }

  Buffer da(ctx, a.size() * 2, MemoryUsage::device_local);
  Buffer db(ctx, b.size() * 2, MemoryUsage::device_local);
  Buffer dbias(ctx, bias.size() * 2, MemoryUsage::device_local);
  Buffer dc(ctx, ref.size() * 2, MemoryUsage::device_local);
  da.upload(ctx, a.data(), a.size() * 2);
  db.upload(ctx, b.data(), b.size() * 2);
  dbias.upload(ctx, bias.data(), bias.size() * 2);

  auto verify = [&](const char* name, bool allow_coop) {
    k.gemm_fp16(ctx, da, db, &dbias, dc, k_m, k_n, k_k, allow_coop);
    std::vector<std::uint16_t> got(ref.size());
    dc.download(ctx, got.data(), got.size() * 2);
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double d = std::abs(double(unpack_fp16(got[i])) - ref[i]);
      max_abs = std::max(max_abs, d);
      num += d * d;
      den += ref[i] * ref[i];
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    if (max_abs > 0.02 || rel > 0.002) {
      std::fprintf(stderr, "FAIL %s: max_abs=%.6g rel_l2=%.6g\n", name, max_abs, rel);
      throw std::runtime_error(name);
    }
    std::printf("  PASS %-32s max_abs=%.5f rel_l2=%.5f\n", name, max_abs, rel);
  };

  verify("gemm_fp16 portable 64x64x64", false);
  if (k.has_coop_mat_fp16()) {
    verify("gemm_fp16 coop_mat 64x64x64", true);
    constexpr int bm = 256, bn = 256, bk = 256;
    std::vector<std::uint16_t> ba(bm * bk), bb(bn * bk);
    for (auto& x : ba) x = pack_fp16(dist(rng));
    for (auto& x : bb) x = pack_fp16(dist(rng));
    Buffer dba(ctx, ba.size() * 2, MemoryUsage::device_local);
    Buffer dbb(ctx, bb.size() * 2, MemoryUsage::device_local);
    Buffer dbc(ctx, bm * bn * 2, MemoryUsage::device_local);
    dba.upload(ctx, ba.data(), ba.size() * 2);
    dbb.upload(ctx, bb.data(), bb.size() * 2);

    k.gemm_fp16(ctx, dba, dbb, nullptr, dbc, bm, bn, bk, false);
    k.gemm_fp16(ctx, dba, dbb, nullptr, dbc, bm, bn, bk, true);

    tela::vk::Timer t_port(ctx), t_coop(ctx);
    {
      tela::vk::Batch batch(ctx, &t_port);
      for (int i = 0; i < 4; ++i) {
        k.record_gemm_fp16(batch, tela::vk_ops::whole(dba), tela::vk_ops::whole(dbb), nullptr,
                           tela::vk_ops::whole(dbc), bm, bn, bk, false);
        if (i < 3) batch.barrier();
      }
      batch.submit();
    }
    {
      tela::vk::Batch batch(ctx, &t_coop);
      for (int i = 0; i < 4; ++i) {
        k.record_gemm_fp16(batch, tela::vk_ops::whole(dba), tela::vk_ops::whole(dbb), nullptr,
                           tela::vk_ops::whole(dbc), bm, bn, bk, true);
        if (i < 3) batch.barrier();
      }
      batch.submit();
    }
    const double ms_port = t_port.elapsed_ms();
    const double ms_coop = t_coop.elapsed_ms();
    std::printf("  BENCH fp16 4x(256x256x256): portable=%.3f ms | coop_mat=%.3f ms | speedup=%.2fx\n",
                ms_port, ms_coop, ms_coop > 0.0 ? (ms_port / ms_coop) : 0.0);
  }
}

void test_add_bf16(Context& ctx, Kernels& k, std::mt19937& rng) {
  constexpr std::size_t k_count = 513;
  const auto a = rand_bf16(rng, k_count, -2.0f, 2.0f);
  const auto b = rand_bf16(rng, k_count, -2.0f, 2.0f);
  std::vector<double> ref(k_count);
  for (std::size_t i = 0; i < k_count; ++i) ref[i] = double(unpack_bf16(a[i])) + double(unpack_bf16(b[i]));

  const std::size_t buf_bytes = ((k_count + 1u) / 2u) * sizeof(std::uint32_t);
  std::vector<std::uint16_t> ap(buf_bytes / 2u, 0u), bp(buf_bytes / 2u, 0u);
  std::copy(a.begin(), a.end(), ap.begin());
  std::copy(b.begin(), b.end(), bp.begin());

  Buffer da(ctx, buf_bytes, MemoryUsage::device_local);
  Buffer db(ctx, buf_bytes, MemoryUsage::device_local);
  da.upload(ctx, ap.data(), buf_bytes);
  db.upload(ctx, bp.data(), buf_bytes);
  k.add_bf16(ctx, da, db, k_count);
  std::vector<std::uint16_t> got_p(buf_bytes / 2u, 0u);
  da.download(ctx, got_p.data(), buf_bytes);
  std::vector<std::uint16_t> got(got_p.begin(), got_p.begin() + std::ptrdiff_t(k_count));
  check_close_bf16("add_bf16 odd 513", got, ref, 0.03, 0.005);
}

void test_batch_parity(Context& ctx, Kernels& k, std::mt19937& rng) {
  constexpr int m = 16, n = 64, cols_k = 64;
  const auto x = rand_bf16(rng, m * cols_k);
  const auto w = rand_bf16(rng, n * cols_k);
  Buffer dx(ctx, x.size() * 2, MemoryUsage::device_local);
  Buffer dw(ctx, w.size() * 2, MemoryUsage::device_local);
  Buffer tmp1(ctx, m * n * 2, MemoryUsage::device_local);
  Buffer tmp2(ctx, m * n * 2, MemoryUsage::device_local);
  dx.upload(ctx, x.data(), x.size() * 2);
  dw.upload(ctx, w.data(), w.size() * 2);

  k.gemm_bf16(ctx, dx, dw, nullptr, tmp1, m, n, cols_k);
  k.gelu_tanh_bf16(ctx, tmp1, m * n);
  std::vector<std::uint16_t> seq(m * n);
  tmp1.download(ctx, seq.data(), seq.size() * 2);

  {
    tela::vk::Batch batch(ctx);
    k.record_gemm_bf16(batch, tela::vk_ops::whole(dx), tela::vk_ops::whole(dw), nullptr, tela::vk_ops::whole(tmp2), m, n,
                       cols_k);
    batch.barrier();
    k.record_gelu_tanh_bf16(batch, tela::vk_ops::whole(tmp2), m * n);
    batch.submit();
  }
  std::vector<std::uint16_t> bat(m * n);
  tmp2.download(ctx, bat.data(), bat.size() * 2);
  check_cond(seq == bat, "batched dispatch must be bit-exact with sequential");
  std::printf("  PASS %-32s bit-exact\n", "batch vs sequential parity");
}

void test_gemm_int8_coop(Context& ctx, Kernels& k, std::mt19937& rng) {
  if (!k.has_coop_mat_int8()) {
    std::printf("  SKIP gemm_int8_coop (not supported on device)\n");
    return;
  }
  constexpr int m = 64, n = 64, cols_k = 64;
  const auto a = rand_i8(rng, std::size_t(m) * cols_k);
  const auto b = rand_i8(rng, std::size_t(n) * cols_k);
  const auto act_s = rand_f32(rng, std::size_t(m), 0.005f, 0.02f);
  const auto w_s = rand_f32(rng, std::size_t(n), 0.005f, 0.02f);
  const auto bias = rand_bf16(rng, std::size_t(n), -0.5f, 0.5f);

  std::vector<double> ref(std::size_t(m) * n, 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      int64_t acc = 0;
      for (int i = 0; i < cols_k; ++i) {
        acc += int64_t(a[std::size_t(r) * cols_k + i]) * int64_t(b[std::size_t(c) * cols_k + i]);
      }
      ref[std::size_t(r) * n + c] = double(acc) * double(act_s[std::size_t(r)]) * double(w_s[std::size_t(c)]) +
                                    double(unpack_bf16(bias[std::size_t(c)]));
    }
  }

  Buffer da(ctx, a.size(), MemoryUsage::device_local);
  Buffer db(ctx, b.size(), MemoryUsage::device_local);
  Buffer das(ctx, act_s.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dws(ctx, w_s.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dbias(ctx, bias.size() * 2, MemoryUsage::device_local);
  Buffer dc(ctx, ref.size() * 2, MemoryUsage::device_local);
  da.upload(ctx, a.data(), a.size());
  db.upload(ctx, b.data(), b.size());
  das.upload(ctx, act_s.data(), act_s.size() * sizeof(float));
  dws.upload(ctx, w_s.data(), w_s.size() * sizeof(float));
  dbias.upload(ctx, bias.data(), bias.size() * 2);

  k.gemm_int8_coop(ctx, da, db, das, dws, &dbias, dc, m, n, cols_k);
  std::vector<std::uint16_t> got(ref.size());
  dc.download(ctx, got.data(), got.size() * 2);
  check_close_bf16("gemm_int8_coop 64x64x64+bias", got, ref, 0.12, 0.006);

  constexpr int bm = 256, bn = 256, bk = 256;
  const auto ba = rand_i8(rng, std::size_t(bm) * bk);
  const auto ba_bf16 = rand_bf16(rng, std::size_t(bm) * bk);
  const auto bb = rand_i8(rng, std::size_t(bn) * bk);
  const auto bas = rand_f32(rng, bm, 0.005f, 0.02f);
  const auto bws = rand_f32(rng, bn, 0.005f, 0.02f);
  Buffer dba(ctx, ba.size(), MemoryUsage::device_local);
  Buffer dba_bf(ctx, ba_bf16.size() * 2, MemoryUsage::device_local);
  Buffer dbb(ctx, bb.size(), MemoryUsage::device_local);
  Buffer dbas(ctx, bas.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dbws(ctx, bws.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dbc(ctx, bm * bn * 2, MemoryUsage::device_local);
  dba.upload(ctx, ba.data(), ba.size());
  dba_bf.upload(ctx, ba_bf16.data(), ba_bf16.size() * 2);
  dbb.upload(ctx, bb.data(), bb.size());
  dbas.upload(ctx, bas.data(), bas.size() * sizeof(float));
  dbws.upload(ctx, bws.data(), bws.size() * sizeof(float));

  k.gemm_int8(ctx, dba_bf, dbb, dbws, nullptr, dbc, bm, bn, bk);
  k.gemm_int8_coop(ctx, dba, dbb, dbas, dbws, nullptr, dbc, bm, bn, bk);

  tela::vk::Timer t_port(ctx), t_coop(ctx);
  {
    tela::vk::Batch batch(ctx, &t_port);
    for (int i = 0; i < 4; ++i) {
      k.record_gemm_int8(batch, tela::vk_ops::whole(dba_bf), tela::vk_ops::whole(dbb), tela::vk_ops::whole(dbws),
                         nullptr, tela::vk_ops::whole(dbc), bm, bn, bk);
      if (i < 3) batch.barrier();
    }
    batch.submit();
  }
  {
    tela::vk::Batch batch(ctx, &t_coop);
    for (int i = 0; i < 4; ++i) {
      k.record_gemm_int8_coop(batch, tela::vk_ops::whole(dba), tela::vk_ops::whole(dbb), tela::vk_ops::whole(dbas),
                              tela::vk_ops::whole(dbws), nullptr, tela::vk_ops::whole(dbc), bm, bn, bk);
      if (i < 3) batch.barrier();
    }
    batch.submit();
  }
  const double ms_port = t_port.elapsed_ms();
  const double ms_coop = t_coop.elapsed_ms();
  std::printf("  BENCH int8 4x(256x256x256): portable=%.3f ms | coop_mat=%.3f ms | speedup=%.2fx\n",
              ms_port, ms_coop, ms_coop > 0.0 ? (ms_port / ms_coop) : 0.0);
}

void test_embed_and_qk_norm(Context& ctx, Kernels& k, std::mt19937& rng) {
  constexpr int vocab = 64, hidden = 128, tokens = 9;
  const auto table = rand_bf16(rng, std::size_t(vocab) * hidden, -1.0f, 1.0f);
  const std::vector<std::int32_t> ids = {0, 7, 63, 12, 12, 5, 31, 42, 3};
  Buffer d_ids(ctx, ids.size() * sizeof(std::int32_t), MemoryUsage::device_local);
  Buffer d_table(ctx, table.size() * 2, MemoryUsage::device_local);
  Buffer d_out(ctx, std::size_t(tokens) * hidden * 2, MemoryUsage::device_local);
  d_ids.upload(ctx, ids.data(), ids.size() * sizeof(std::int32_t));
  d_table.upload(ctx, table.data(), table.size() * 2);
  {
    tela::vk::Batch batch(ctx);
    k.record_embed_bf16(batch, tela::vk_ops::whole(d_ids), tela::vk_ops::whole(d_table), tela::vk_ops::whole(d_out),
                        tokens, hidden, vocab);
    batch.submit();
  }
  std::vector<std::uint16_t> got(std::size_t(tokens) * hidden);
  d_out.download(ctx, got.data(), got.size() * 2);
  for (int t = 0; t < tokens; ++t) {
    for (int c = 0; c < hidden; ++c) {
      check_cond(got[std::size_t(t) * hidden + c] == table[std::size_t(ids[std::size_t(t)]) * hidden + c],
                 "embed_bf16 bit-exact mismatch");
    }
  }
  std::printf("  PASS %-32s bit-exact\n", "embed_bf16 9x128");

  constexpr int rows = 12, hd = 64;
  constexpr float eps = 1e-5f;
  const auto q = rand_bf16(rng, std::size_t(rows) * hd, -2.0f, 2.0f);
  const auto w = rand_bf16(rng, std::size_t(hd), 0.25f, 2.0f);
  std::vector<double> ref(q.size());
  for (int r = 0; r < rows; ++r) {
    double sq = 0.0;
    for (int d = 0; d < hd; ++d) {
      const double v = double(unpack_bf16(q[std::size_t(r) * hd + d]));
      sq += v * v;
    }
    const double inv = 1.0 / std::sqrt(sq / double(hd) + double(eps));
    for (int d = 0; d < hd; ++d) {
      ref[std::size_t(r) * hd + d] =
          double(unpack_bf16(q[std::size_t(r) * hd + d])) * inv * double(unpack_bf16(w[std::size_t(d)]));
    }
  }
  Buffer dq(ctx, q.size() * 2, MemoryUsage::device_local);
  Buffer dw(ctx, w.size() * 2, MemoryUsage::device_local);
  dq.upload(ctx, q.data(), q.size() * 2);
  dw.upload(ctx, w.data(), w.size() * 2);
  {
    tela::vk::Batch batch(ctx);
    k.record_rmsnorm_heads_bf16(batch, tela::vk_ops::whole(dq), tela::vk_ops::whole(dw), rows, hd, eps);
    batch.submit();
  }
  std::vector<std::uint16_t> q_got(q.size());
  dq.download(ctx, q_got.data(), q_got.size() * 2);
  check_close_bf16("rmsnorm_heads_bf16 12x64", q_got, ref, 0.03, 0.006);
}

void test_conv1d_add_out_bias_and_add_row(Context& ctx, Kernels& k, std::mt19937& rng) {
  constexpr int streams = 2, in_c = 4, out_c = 6, len = 11, ks = 3, stride = 1, dil = 1, pad = 1;
  const auto x = rand_f32(rng, std::size_t(streams) * len * in_c, -1.0f, 1.0f);
  const auto w = rand_f32(rng, std::size_t(out_c) * in_c * ks, -0.5f, 0.5f);
  const auto b = rand_f32(rng, std::size_t(out_c), 0.25f, 1.25f);
  const auto y_init = rand_f32(rng, std::size_t(streams) * len * out_c, -0.75f, 0.75f);

  std::vector<double> ref(std::size_t(streams) * len * out_c, 0.0);
  for (int s = 0; s < streams; ++s) {
    for (int t = 0; t < len; ++t) {
      for (int oc = 0; oc < out_c; ++oc) {
        const std::size_t y_idx = (std::size_t(s) * len + t) * out_c + oc;
        double acc = double(y_init[y_idx]) + double(b[std::size_t(oc)]);
        for (int ki = 0; ki < ks; ++ki) {
          const int ti = t * stride + ki * dil - pad;
          if (ti >= 0 && ti < len) {
            for (int ic = 0; ic < in_c; ++ic) {
              const std::size_t x_idx = (std::size_t(s) * len + ti) * in_c + ic;
              const std::size_t w_idx = (std::size_t(oc) * in_c + ic) * ks + ki;
              acc += double(x[x_idx]) * double(w[w_idx]);
            }
          }
        }
        ref[y_idx] = acc;
      }
    }
  }

  Buffer dx(ctx, x.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dw(ctx, w.size() * sizeof(float), MemoryUsage::device_local);
  Buffer db(ctx, b.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dy(ctx, y_init.size() * sizeof(float), MemoryUsage::device_local);
  dx.upload(ctx, x.data(), x.size() * sizeof(float));
  dw.upload(ctx, w.data(), w.size() * sizeof(float));
  db.upload(ctx, b.data(), b.size() * sizeof(float));
  dy.upload(ctx, y_init.data(), y_init.size() * sizeof(float));
  {
    tela::vk::Batch batch(ctx);
    const auto bb = tela::vk_ops::whole(db);
    k.record_conv1d_f32(batch, tela::vk_ops::whole(dx), tela::vk_ops::whole(dw), &bb, tela::vk_ops::whole(dy),
                        {streams, len, in_c, len, out_c, ks, stride, dil, pad, 0, true});
    batch.submit();
  }
  std::vector<float> got_y(ref.size());
  dy.download(ctx, got_y.data(), got_y.size() * sizeof(float));
  double max_abs = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) max_abs = std::max(max_abs, std::abs(double(got_y[i]) - ref[i]));
  check_cond(max_abs < 1e-4, "conv1d_f32 add_out+bias mismatch");
  std::printf("  PASS %-32s max_abs=%.6g\n", "conv1d_f32 add_out+bias", max_abs);

  constexpr int rows = 19, cols = 64;
  const auto dst_h = rand_bf16(rng, std::size_t(rows) * cols, -1.0f, 1.0f);
  const auto row_h = rand_bf16(rng, std::size_t(cols), -0.5f, 0.5f);
  std::vector<double> rref(dst_h.size());
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      rref[std::size_t(r) * cols + c] =
          double(unpack_bf16(dst_h[std::size_t(r) * cols + c])) + double(unpack_bf16(row_h[std::size_t(c)]));
    }
  }
  Buffer dd(ctx, dst_h.size() * 2, MemoryUsage::device_local);
  Buffer dr(ctx, row_h.size() * 2, MemoryUsage::device_local);
  dd.upload(ctx, dst_h.data(), dst_h.size() * 2);
  dr.upload(ctx, row_h.data(), row_h.size() * 2);
  {
    tela::vk::Batch batch(ctx);
    k.record_add_row_bf16(batch, tela::vk_ops::whole(dd), tela::vk_ops::whole(dr), rows, cols);
    batch.submit();
  }
  std::vector<std::uint16_t> got_r(dst_h.size());
  dd.download(ctx, got_r.data(), got_r.size() * 2);
  check_close_bf16("add_row_bf16 19x64", got_r, rref, 0.02, 0.005);

  Buffer d_odd(ctx, 13u, MemoryUsage::device_local);
  const std::vector<std::uint8_t> dirty(13u, 0xA5u);
  d_odd.upload(ctx, dirty.data(), dirty.size());
  d_odd.fill_zero(ctx);
  std::vector<std::uint8_t> cleared(13u, 0xFFu);
  d_odd.download(ctx, cleared.data(), cleared.size());
  for (std::uint8_t byte : cleared) check_cond(byte == 0u, "fill_zero left trailing non-4-byte bytes unzeroed");
  std::printf("  PASS %-32s bytes=13\n", "Buffer::fill_zero unaligned tail");

  constexpr int c2_f = 2, c2_ic = 4, c2_oc = 6, c2_h = 5, c2_w = 5;
  const auto x2 = rand_f32(rng, std::size_t(c2_f) * c2_ic * c2_h * c2_w, -1.0f, 1.0f);
  const auto w2 = rand_bf16(rng, std::size_t(c2_oc) * c2_ic * 3 * 3, -0.5f, 0.5f);
  const auto b2 = rand_bf16(rng, c2_oc, -0.3f, 0.3f);
  const auto y2_init = rand_f32(rng, std::size_t(c2_f) * c2_oc * c2_h * c2_w, -0.5f, 0.5f);
  std::vector<double> ref2(y2_init.size(), 0.0);
  for (int f = 0; f < c2_f; ++f) {
    for (int oc = 0; oc < c2_oc; ++oc) {
      for (int y = 0; y < c2_h; ++y) {
        for (int xx = 0; xx < c2_w; ++xx) {
          const std::size_t oidx = ((std::size_t(f) * c2_oc + oc) * c2_h + y) * c2_w + xx;
          double acc = double(y2_init[oidx]) + double(unpack_bf16(b2[std::size_t(oc)]));
          for (int ic = 0; ic < c2_ic; ++ic) {
            for (int ky = 0; ky < 3; ++ky) {
              const int iy = y + ky - 1;
              if (iy < 0 || iy >= c2_h) continue;
              for (int kx = 0; kx < 3; ++kx) {
                const int ix = xx + kx - 1;
                if (ix < 0 || ix >= c2_w) continue;
                const std::size_t xidx = ((std::size_t(f) * c2_ic + ic) * c2_h + iy) * c2_w + ix;
                const std::size_t widx = ((std::size_t(oc) * c2_ic + ic) * 3 + ky) * 3 + kx;
                acc += double(x2[xidx]) * double(unpack_bf16(w2[widx]));
              }
            }
          }
          ref2[oidx] = std::max(0.0, acc);
        }
      }
    }
  }
  Buffer dx2(ctx, x2.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dw2(ctx, w2.size() * 2, MemoryUsage::device_local);
  Buffer db2(ctx, b2.size() * 2, MemoryUsage::device_local);
  Buffer dy2(ctx, y2_init.size() * sizeof(float), MemoryUsage::device_local);
  dx2.upload(ctx, x2.data(), x2.size() * sizeof(float));
  dw2.upload(ctx, w2.data(), w2.size() * 2);
  db2.upload(ctx, b2.data(), b2.size() * 2);
  dy2.upload(ctx, y2_init.data(), y2_init.size() * sizeof(float));
  {
    tela::vk::Batch batch(ctx);
    const auto bb2 = tela::vk_ops::whole(db2);
    k.record_conv2d(batch, tela::vk_ops::whole(dx2), tela::vk_ops::whole(dw2), &bb2, tela::vk_ops::whole(dy2),
                    {c2_f, c2_ic, c2_h, c2_w, c2_oc, 3, 3, 1, 1, false, true, true});
    batch.submit();
  }
  std::vector<float> got2(ref2.size());
  dy2.download(ctx, got2.data(), got2.size() * sizeof(float));
  double max_abs2 = 0.0;
  for (std::size_t i = 0; i < ref2.size(); ++i) max_abs2 = std::max(max_abs2, std::abs(double(got2[i]) - ref2[i]));
  check_cond(max_abs2 < 1e-4, "conv2d add_out+relu mismatch");
  std::printf("  PASS %-32s max_abs=%.6g\n", "conv2d_bf16 add_out+relu", max_abs2);
}

}

int main() {
  if (!tela::os::has_vulkan_driver()) {
    std::fprintf(stderr, "vk_ops: Vulkan loader not available (skip)\n");
    return 77;
  }
  const auto devices = tela::vk::enumerate_devices();
  if (devices.empty()) {
    std::fprintf(stderr, "vk_ops: no Vulkan compute devices found (skip)\n");
    return 77;
  }

  Context ctx(0, true);
  Kernels kernels(ctx);
  std::mt19937 rng(0x7E1A2026u);

  std::printf("vk_ops on %s (%s) coop_mat_fp16=%s coop_mat_int8=%s\n", ctx.info().name.c_str(),
              ctx.info().driver_name.c_str(), kernels.has_coop_mat_fp16() ? "on" : "off",
              kernels.has_coop_mat_int8() ? "on" : "off");
  test_gemm_bf16(ctx, kernels, rng, 32, 64, 64, false, "gemm_bf16 32x64x64");
  test_gemm_bf16(ctx, kernels, rng, 19, 38, 53, true, "gemm_bf16 19x38x53+bias");
  test_gemm_int8(ctx, kernels, rng, 25, 64, 49, false, "gemm_int8 25x64x49");
  test_gemm_int8(ctx, kernels, rng, 13, 34, 71, true, "gemm_int8 13x34x71+bias");
  test_gemm_int8_coop(ctx, kernels, rng);
  test_gemm_int4(ctx, kernels, rng, 21, 64, 64, 32, false, "gemm_int4 g=32 21x64x64");
  test_gemm_int4(ctx, kernels, rng, 13, 34, 72, 16, true, "gemm_int4 g=16 13x34x72+bias");
  test_gemm_int4(ctx, kernels, rng, 9, 18, 18, 6, true, "gemm_int4 odd-k 9x18x18+bias");
  test_gemm_nvfp4(ctx, kernels, rng, 19, 64, 64, false, "gemm_nvfp4 19x64x64");
  test_gemm_nvfp4(ctx, kernels, rng, 11, 34, 48, true, "gemm_nvfp4 11x34x48+bias");
  test_gemm_nvfp4(ctx, kernels, rng, 7, 16, 18, true, "gemm_nvfp4 odd-k 7x16x18+bias");
  test_gemm_fp16_and_coop(ctx, kernels, rng);
  test_rmsnorm(ctx, kernels, rng, 7, 128, false, false, false, "rmsnorm_bf16 plain");
  test_rmsnorm(ctx, kernels, rng, 9, 514, true, false, false, "rmsnorm_bf16 weighted 514");
  test_rmsnorm(ctx, kernels, rng, 5, 300, true, true, true, "rmsnorm_bf16 w+adaln+res 300");
  test_embed_and_qk_norm(ctx, kernels, rng);
  test_swiglu(ctx, kernels, rng, 11, 258);
  test_gelu_tanh(ctx, kernels, rng, 513, "gelu_tanh_bf16 odd 513");
  test_add_bf16(ctx, kernels, rng);
  test_conv1d_add_out_bias_and_add_row(ctx, kernels, rng);
  test_rope(ctx, kernels, rng);
  test_attn(ctx, kernels, rng, 17, 23, 4, 2, 64, false, "attn_bf16 gqa 17x23 d=64");
  test_attn(ctx, kernels, rng, 19, 19, 4, 4, 128, true, "attn_bf16 causal 19x19 d=128");
  test_attn(ctx, kernels, rng, 5, 13, 2, 1, 256, true, "attn_bf16 gqa causal d=256");
  test_attn(ctx, kernels, rng, 65, 65, 4, 2, 64, true, "attn_bf16 tiled 65x65 d=64");
  test_batch_parity(ctx, kernels, rng);
  test_determinism_and_errors(ctx, kernels, rng);

  std::printf("vk_ops OK (all oracle suites passed)\n");
  return 0;
}
