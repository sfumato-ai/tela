#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/check.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/redistribute.h"
#include "kernels/common/launch.cuh"
#include "models/h3/config.h"
#include "models/h3/kernels/dit_embed.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::error_of;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::rand_bf16;

constexpr int k_dim = 128;
constexpr double k_log2_e = 1.44269504088896340736;

void check_all_finite(const std::vector<__nv_bfloat16>& v, const std::string& label, int rows, long long row_stride,
                      long long active_cols) {
  for (int r = 0; r < rows; ++r) {
    const std::size_t base = std::size_t(r) * std::size_t(row_stride);
    for (long long c = 0; c < active_cols; ++c) {
      require(std::isfinite(__bfloat162float(v[base + std::size_t(c)])),
              label + ": non-finite output at row=" + std::to_string(r) + " col=" + std::to_string(c));
    }
  }
}

struct OracleMetrics {
  double rel_l2 = 0.0;
  double max_abs = 0.0;
};

struct RedistributeOracleInput {
  const std::vector<__nv_bfloat16>& q;
  const std::vector<__nv_bfloat16>& k;
  const std::vector<__nv_bfloat16>& v;
  const std::vector<__nv_bfloat16>& got;
  long long q_row_stride = 0;
  long long kv_row_stride = 0;
  long long head_stride = k_dim;
  long long out_row_stride = 0;
  int q_rows = 0;
  int kv_rows = 0;
  int q_heads = 0;
  int kv_heads = 0;
  float scale = 0.f;
  const std::vector<std::int32_t>& query_bin;
  const std::vector<std::int32_t>& key_bin;
  const std::vector<float>& penalty_log2;
  const std::vector<float>& mass_log2;
  int query_bins = 0;
  int key_bins = 0;
  int key_span_count = 0;
  float default_mass_log2 = 0.f;
  bool verify_guide_mass = false;
  double expected_mass_ratio = 1.0;
};

OracleMetrics verify_redistribute_oracle(const RedistributeOracleInput& in, const std::vector<int>& check_rows,
                                         const char* label) {
  const int gqa = in.q_heads / in.kv_heads;
  const double scale_log2 =
      (in.scale > 0.f ? double(in.scale) : (1.0 / std::sqrt(double(k_dim)))) * k_log2_e;
  const bool plan_active = !in.query_bin.empty() && !in.key_bin.empty() && in.key_span_count > 0;
  const bool has_pen = plan_active && !in.penalty_log2.empty();
  double err_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
  std::vector<double> scores_raw(std::size_t(in.kv_rows));
  std::vector<double> scores_mod(std::size_t(in.kv_rows));

  for (int qr : check_rows) {
    const int qb = plan_active ? in.query_bin[std::size_t(qr)] : -1;
    const double mu =
        (qb >= 0) ? double(in.mass_log2.empty() ? in.default_mass_log2 : in.mass_log2[std::size_t(qr)]) : 0.0;
    for (int h = 0; h < in.q_heads; ++h) {
      const int kh = h / gqa;
      const __nv_bfloat16* qp = in.q.data() + std::size_t(qr) * in.q_row_stride + std::size_t(h) * in.head_stride;
      for (int kr = 0; kr < in.kv_rows; ++kr) {
        const __nv_bfloat16* kp =
            in.k.data() + std::size_t(kr) * in.kv_row_stride + std::size_t(kh) * in.head_stride;
        double dot = 0.0;
        for (int d = 0; d < k_dim; ++d) dot += double(__bfloat162float(qp[d])) * double(__bfloat162float(kp[d]));
        scores_raw[std::size_t(kr)] = dot * scale_log2;
      }

      double delta2 = (qb >= 0) ? mu : 0.0;
      if (qb >= 0 && has_pen) {
        if (!std::isfinite(mu)) {
          delta2 = -std::numeric_limits<double>::infinity();
        } else {
          double mr = -std::numeric_limits<double>::infinity();
          double mb = -std::numeric_limits<double>::infinity();
          for (int kr = 0; kr < in.kv_rows; ++kr) {
            const int kb = in.key_bin[std::size_t(kr)];
            if (kb < 0) continue;
            const double sr = scores_raw[std::size_t(kr)];
            const double sb = sr - double(in.penalty_log2[std::size_t(qb) * in.key_bins + std::size_t(kb)]);
            mr = std::max(mr, sr);
            mb = std::max(mb, sb);
          }
          if (std::isfinite(mr) && std::isfinite(mb)) {
            double lr = 0.0, lb = 0.0;
            for (int kr = 0; kr < in.kv_rows; ++kr) {
              const int kb = in.key_bin[std::size_t(kr)];
              if (kb < 0) continue;
              const double sr = scores_raw[std::size_t(kr)];
              const double sb = sr - double(in.penalty_log2[std::size_t(qb) * in.key_bins + std::size_t(kb)]);
              lr += std::exp2(sr - mr);
              lb += std::exp2(sb - mb);
            }
            delta2 = mu + ((mr + std::log2(lr)) - (mb + std::log2(lb)));
          } else {
            delta2 = 0.0;
          }
        }
      }

      double mx = -std::numeric_limits<double>::infinity();
      for (int kr = 0; kr < in.kv_rows; ++kr) {
        const int kb = plan_active ? in.key_bin[std::size_t(kr)] : -1;
        double sm = scores_raw[std::size_t(kr)];
        if (qb >= 0 && kb >= 0) {
          if (!std::isfinite(delta2)) {
            sm = -std::numeric_limits<double>::infinity();
          } else {
            const double pen = has_pen ? double(in.penalty_log2[std::size_t(qb) * in.key_bins + std::size_t(kb)]) : 0.0;
            sm = sm + delta2 - pen;
          }
        }
        scores_mod[std::size_t(kr)] = sm;
        mx = std::max(mx, sm);
      }

      std::vector<double> acc(k_dim, 0.0);
      double denom = 0.0;
      double guide_prob_mod = 0.0;
      if (std::isfinite(mx)) {
        for (int kr = 0; kr < in.kv_rows; ++kr) {
          const double sm = scores_mod[std::size_t(kr)];
          if (!std::isfinite(sm)) continue;
          const double w = std::exp2(sm - mx);
          denom += w;
          if (plan_active && in.key_bin[std::size_t(kr)] >= 0) guide_prob_mod += w;
          const __nv_bfloat16* vp =
              in.v.data() + std::size_t(kr) * in.kv_row_stride + std::size_t(kh) * in.head_stride;
          for (int d = 0; d < k_dim; ++d) acc[std::size_t(d)] += w * double(__bfloat162float(vp[d]));
        }
      }
      if (in.verify_guide_mass && qb >= 0 && denom > 0.0) {
        double mx_raw = -std::numeric_limits<double>::infinity();
        for (double sr : scores_raw) mx_raw = std::max(mx_raw, sr);
        double d_raw = 0.0, g_raw = 0.0;
        for (int kr = 0; kr < in.kv_rows; ++kr) {
          const double w = std::exp2(scores_raw[std::size_t(kr)] - mx_raw);
          d_raw += w;
          if (plan_active && in.key_bin[std::size_t(kr)] >= 0) g_raw += w;
        }
        const double p_before = g_raw / d_raw;
        const double p_after = guide_prob_mod / denom;
        const double gamma = in.expected_mass_ratio;
        const double want_after = (gamma * p_before) / (1.0 - p_before + gamma * p_before);
        require(std::abs(p_after - want_after) < 1e-6,
                std::string(label) + ": LSE mass conservation formula mismatch (got=" + std::to_string(p_after) +
                    " want=" + std::to_string(want_after) + ")");
      }

      const __nv_bfloat16* gp =
          in.got.data() + std::size_t(qr) * in.out_row_stride + std::size_t(h) * in.head_stride;
      const double inv = denom > 0.0 ? (1.0 / denom) : 0.0;
      for (int d = 0; d < k_dim; ++d) {
        const double ref = acc[std::size_t(d)] * inv;
        const double got = double(__bfloat162float(gp[d]));
        const double diff = std::abs(got - ref);
        err_sq += diff * diff;
        ref_sq += ref * ref;
        max_abs = std::max(max_abs, diff);
      }
    }
  }
  const double rel_l2 = ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
  return {rel_l2, max_abs};
}

void test_norm_rope_qk_oracle(cudaStream_t stream) {
  Rng rng(42u);
  constexpr int q_rows = 137;
  constexpr int k_rows = 91;
  constexpr int heads = 6;
  constexpr int inner = heads * k_dim;
  constexpr long long stride = 3LL * inner;
  constexpr float eps = 1e-6f;

  std::vector<__nv_bfloat16> qkv = rand_bf16(rng, std::size_t(q_rows) * stride, 0.8);
  const std::vector<__nv_bfloat16> qkv_orig = qkv;
  const std::vector<__nv_bfloat16> q_norm = rand_bf16(rng, k_dim, 1.2);
  const std::vector<__nv_bfloat16> k_norm = rand_bf16(rng, k_dim, 1.2);

  std::vector<double> positions(std::size_t(q_rows) * 3);
  for (int r = 0; r < q_rows; ++r) {
    positions[std::size_t(r) * 3 + 0] = double(r) * 0.37;
    positions[std::size_t(r) * 3 + 1] = double((r % 13) - 6) * 0.5;
    positions[std::size_t(r) * 3 + 2] = double((r / 13) - 5) * 0.5;
  }
  std::vector<float> inv_freq(model::rope_freqs);
  for (int i = 0; i < model::rope_freqs; ++i) inv_freq[std::size_t(i)] = 1.0f / std::pow(10000.0f, float(i) / 16.0f);

  DeviceBuf<double> d_pos(positions.size());
  DeviceBuf<float> d_inv(inv_freq.size());
  DeviceBuf<__nv_bfloat16> d_rope(std::size_t(q_rows) * 192);
  DeviceBuf<__nv_bfloat16> d_qkv(qkv.size());
  DeviceBuf<__nv_bfloat16> d_qn(k_dim);
  DeviceBuf<__nv_bfloat16> d_kn(k_dim);
  d_pos.upload(positions, stream);
  d_inv.upload(inv_freq, stream);
  d_qkv.upload(qkv, stream);
  d_qn.upload(q_norm, stream);
  d_kn.upload(k_norm, stream);

  embed::build_rope(d_pos.ptr, q_rows, d_inv.ptr, d_rope.ptr, stream);
  const std::vector<__nv_bfloat16> rope = d_rope.download(stream);

  attn::norm_rope_qk(
      {.q = d_qkv.ptr,
       .k = d_qkv.ptr + inner,
       .q_norm = d_qn.ptr,
       .k_norm = d_kn.ptr,
       .rope = d_rope.ptr,
       .q_row_stride = stride,
       .k_row_stride = stride,
       .head_stride = k_dim,
       .eps = eps,
       .q_rows = q_rows,
       .k_rows = k_rows,
       .heads = heads,
       .head_dim = k_dim},
      stream);
  const std::vector<__nv_bfloat16> got = d_qkv.download(stream);
  check_all_finite(got, "norm_rope_qk", q_rows, stride, stride);

  auto check_part = [&](int offset, int limit, const std::vector<__nv_bfloat16>& norm_w, const char* tag) {
    double err_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
    for (int r = 0; r < q_rows; ++r) {
      for (int h = 0; h < heads; ++h) {
        const std::size_t base = std::size_t(r) * stride + std::size_t(offset) + std::size_t(h) * k_dim;
        if (r >= limit) {
          for (int d = 0; d < k_dim; ++d) {
            require(__bfloat162float(got[base + d]) == __bfloat162float(qkv_orig[base + d]),
                    std::string(tag) + ": out-of-limit row modified");
          }
          continue;
        }
        double ss = 0.0;
        double n[k_dim];
        for (int d = 0; d < k_dim; ++d) {
          const double x = double(__bfloat162float(qkv_orig[base + d]));
          ss += x * x;
        }
        const double inv_rms = 1.0 / std::sqrt(ss / double(k_dim) + double(eps));
        for (int d = 0; d < k_dim; ++d) {
          n[d] = double(__bfloat162float(qkv_orig[base + d])) * inv_rms *
                 double(__bfloat162float(norm_w[std::size_t(d)]));
        }
        double ref[k_dim];
        for (int d = 0; d < 48; ++d) {
          const std::size_t rp = std::size_t(r) * 192 + std::size_t(d) * 4;
          const double r00 = double(__bfloat162float(rope[rp + 0]));
          const double r01 = double(__bfloat162float(rope[rp + 1]));
          const double r10 = double(__bfloat162float(rope[rp + 2]));
          const double r11 = double(__bfloat162float(rope[rp + 3]));
          ref[d] = r00 * n[d] + r01 * n[d + 48];
          ref[d + 48] = r10 * n[d] + r11 * n[d + 48];
        }
        for (int d = 96; d < k_dim; ++d) ref[d] = n[d];
        for (int d = 0; d < k_dim; ++d) {
          const double g = double(__bfloat162float(got[base + d]));
          const double diff = std::abs(g - ref[d]);
          err_sq += diff * diff;
          ref_sq += ref[d] * ref[d];
          max_abs = std::max(max_abs, diff);
        }
      }
    }
    const double rel = std::sqrt(err_sq / std::max(ref_sq, 1e-12));
    require(rel < 6e-3 && max_abs < 5e-2,
            std::string(tag) + ": rel_l2=" + std::to_string(rel) + " max_abs=" + std::to_string(max_abs));
  };

  check_part(0, q_rows, q_norm, "norm_rope_qk(Q)");
  check_part(inner, k_rows, k_norm, "norm_rope_qk(K)");
  for (int r = 0; r < q_rows; ++r) {
    const std::size_t base = std::size_t(r) * stride + std::size_t(2 * inner);
    for (int d = 0; d < inner; ++d) {
      require(__bfloat162float(got[base + d]) == __bfloat162float(qkv_orig[base + d]),
              "norm_rope_qk must leave V untouched");
    }
  }

  require(error_of([&] {
            attn::norm_rope_qk({.q = d_qkv.ptr,
                              .k = d_qkv.ptr,
                              .q_norm = d_qn.ptr,
                              .k_norm = d_kn.ptr,
                              .rope = d_rope.ptr,
                              .q_rows = 8,
                              .k_rows = 8,
                              .heads = heads},
                             stream);
          }).find("overlap") != std::string::npos,
          "norm_rope_qk rejects overlapping q and k");
  require(error_of([&] {
            attn::norm_rope_qk({.q = d_qkv.ptr,
                              .k = d_qkv.ptr + inner,
                              .q_norm = d_qn.ptr,
                              .k_norm = d_kn.ptr,
                              .rope = d_rope.ptr,
                              .eps = -1e-6f,
                              .q_rows = 8,
                              .k_rows = 8,
                              .heads = heads},
                             stream);
          }).find("eps") != std::string::npos,
          "norm_rope_qk rejects negative eps");
  require(error_of([&] {
            attn::norm_rope_qk({.q = d_qkv.ptr,
                              .k = d_qkv.ptr + inner,
                              .q_norm = d_qn.ptr,
                              .k_norm = d_kn.ptr,
                              .rope = d_rope.ptr,
                              .q_rows = -1,
                              .heads = heads},
                             stream);
          }).find("non-negative") != std::string::npos,
          "norm_rope_qk rejects negative row counts");
}

void run_case(const char* label, int q_rows, int kv_rows, int q_heads, int kv_heads, bool packed_qkv,
              long long head_stride, long long out_pad, float custom_scale,
              const std::vector<std::int32_t>& query_bin, const std::vector<std::int32_t>& key_bin,
              const std::vector<float>& penalty_log2, const std::vector<float>& mass_log2, int query_bins, int key_bins,
              std::vector<attn::Span> spans, float default_mass_log2, bool verify_guide_mass, double mass_ratio,
              bool expect_exact_zero, bool test_graph_parity, std::uint32_t seed, cudaStream_t stream) {
  Rng rng(seed);
  const long long q_inner = 1LL * q_heads * head_stride;
  const long long kv_inner = 1LL * kv_heads * head_stride;
  const long long q_stride = packed_qkv ? (3LL * q_inner) : q_inner;
  const long long kv_stride = packed_qkv ? (3LL * kv_inner) : kv_inner;
  const long long out_stride = q_inner + out_pad;

  std::vector<__nv_bfloat16> h_q, h_k, h_v;
  DeviceBuf<__nv_bfloat16> d_qkv_buf(packed_qkv ? std::size_t(std::max(q_rows, kv_rows)) * q_stride : 1);
  DeviceBuf<__nv_bfloat16> d_q(packed_qkv ? 1 : std::size_t(q_rows) * q_stride);
  DeviceBuf<__nv_bfloat16> d_k(packed_qkv ? 1 : std::size_t(kv_rows) * kv_stride);
  DeviceBuf<__nv_bfloat16> d_v(packed_qkv ? 1 : std::size_t(kv_rows) * kv_stride);
  DeviceBuf<__nv_bfloat16> d_out(std::size_t(q_rows) * out_stride);

  const __nv_bfloat16 *q_ptr = nullptr, *k_ptr = nullptr, *v_ptr = nullptr;
  if (packed_qkv) {
    require(q_heads == kv_heads && q_rows == kv_rows, "packed_qkv helper requires square q/kv");
    std::vector<__nv_bfloat16> qkv = rand_bf16(rng, std::size_t(q_rows) * q_stride, 0.7);
    d_qkv_buf.upload(qkv, stream);
    h_q = qkv;
    h_k.assign(qkv.begin() + q_inner, qkv.end());
    h_v.assign(qkv.begin() + 2 * q_inner, qkv.end());
    q_ptr = d_qkv_buf.ptr;
    k_ptr = d_qkv_buf.ptr + q_inner;
    v_ptr = d_qkv_buf.ptr + 2 * q_inner;
  } else {
    h_q = rand_bf16(rng, std::size_t(q_rows) * q_stride, 0.7);
    h_k = rand_bf16(rng, std::size_t(kv_rows) * kv_stride, 0.7);
    h_v = rand_bf16(rng, std::size_t(kv_rows) * kv_stride, 0.7);
    d_q.upload(h_q, stream);
    d_k.upload(h_k, stream);
    d_v.upload(h_v, stream);
    q_ptr = d_q.ptr;
    k_ptr = d_k.ptr;
    v_ptr = d_v.ptr;
  }

  DeviceBuf<std::int32_t> d_qb(std::max<std::size_t>(1, query_bin.size()));
  DeviceBuf<std::int32_t> d_kb(std::max<std::size_t>(1, key_bin.size()));
  DeviceBuf<float> d_pen(std::max<std::size_t>(1, penalty_log2.size()));
  DeviceBuf<float> d_mass(std::max<std::size_t>(1, mass_log2.size()));
  if (!query_bin.empty()) d_qb.upload(query_bin, stream);
  if (!key_bin.empty()) d_kb.upload(key_bin, stream);
  if (!penalty_log2.empty()) d_pen.upload(penalty_log2, stream);
  if (!mass_log2.empty()) d_mass.upload(mass_log2, stream);

  attn::RedistributePlan plan{};
  plan.query_bin = query_bin.empty() ? nullptr : d_qb.ptr;
  plan.key_bin = key_bin.empty() ? nullptr : d_kb.ptr;
  plan.penalty_log2 = penalty_log2.empty() ? nullptr : d_pen.ptr;
  plan.mass_log2 = mass_log2.empty() ? nullptr : d_mass.ptr;
  plan.query_bins = query_bins;
  plan.key_bins = key_bins;
  plan.key_span_count = int(spans.size());
  for (std::size_t i = 0; i < spans.size(); ++i) plan.key_spans[i] = spans[i];
  plan.default_mass_log2 = default_mass_log2;

  const attn::RedistributeArgs args{
      .q = q_ptr,
      .k = k_ptr,
      .v = v_ptr,
      .out = d_out.ptr,
      .q_row_stride = q_stride,
      .kv_row_stride = kv_stride,
      .head_stride = head_stride,
      .out_row_stride = out_stride,
      .q_rows = q_rows,
      .kv_rows = kv_rows,
      .q_heads = q_heads,
      .kv_heads = kv_heads,
      .head_dim = k_dim,
      .scale = custom_scale,
      .plan = plan,
  };

  const __nv_bfloat16 k_sentinel = __float2bfloat16_rn(-77.5f);
  if (out_pad > 0 || head_stride > k_dim) {
    d_out.upload(std::vector<__nv_bfloat16>(std::size_t(q_rows) * out_stride, k_sentinel), stream);
  } else {
    d_out.poison_nan(stream);
  }
  attn::redistribute(args, stream);
  const std::vector<__nv_bfloat16> got = d_out.download(stream);

  for (int r = 0; r < q_rows; ++r) {
    const std::size_t row_base = std::size_t(r) * std::size_t(out_stride);
    for (int h = 0; h < q_heads; ++h) {
      const std::size_t h_base = row_base + std::size_t(h) * std::size_t(head_stride);
      for (int d = 0; d < k_dim; ++d) {
        require(std::isfinite(__bfloat162float(got[h_base + std::size_t(d)])),
                std::string(label) + ": non-finite output");
      }
      for (long long d = k_dim; d < head_stride; ++d) {
        require(__bfloat162float(got[h_base + std::size_t(d)]) == __bfloat162float(k_sentinel),
                std::string(label) + ": head_stride padding clobbered");
      }
    }
    for (long long c = q_inner; c < out_stride; ++c) {
      require(__bfloat162float(got[row_base + std::size_t(c)]) == __bfloat162float(k_sentinel),
              std::string(label) + ": out_row_stride tail padding clobbered");
    }
  }

  std::vector<int> rows;
  for (int r = 0; r < q_rows; ++r) {
    if (q_rows <= 96 || r < 24 || r >= q_rows - 16 || (r % 9) == 0) rows.push_back(r);
  }
  const OracleMetrics m = verify_redistribute_oracle(
      {.q = h_q,
       .k = h_k,
       .v = h_v,
       .got = got,
       .q_row_stride = q_stride,
       .kv_row_stride = kv_stride,
       .head_stride = head_stride,
       .out_row_stride = out_stride,
       .q_rows = q_rows,
       .kv_rows = kv_rows,
       .q_heads = q_heads,
       .kv_heads = kv_heads,
       .scale = custom_scale,
       .query_bin = query_bin,
       .key_bin = key_bin,
       .penalty_log2 = penalty_log2,
       .mass_log2 = mass_log2,
       .query_bins = query_bins,
       .key_bins = key_bins,
       .key_span_count = int(spans.size()),
       .default_mass_log2 = default_mass_log2,
       .verify_guide_mass = verify_guide_mass,
       .expected_mass_ratio = mass_ratio},
      rows, label);
  if (expect_exact_zero) {
    require(m.max_abs == 0.0, std::string(label) + ": expected exact 0.0f, got max_abs=" + std::to_string(m.max_abs));
  } else {
    require(m.rel_l2 < 4e-3 && m.max_abs < 3.5e-2,
            std::string(label) + ": rel_l2=" + std::to_string(m.rel_l2) + " max_abs=" + std::to_string(m.max_abs));
  }

  if (test_graph_parity) {
    test_gpu::verify_graph_capture_parity(stream, [&] { attn::redistribute(args, stream); }, d_out, [] {});
  }
}

std::vector<float> make_quadratic_penalty(int q_bins, int k_bins, double strength, double cap) {
  std::vector<float> pen(std::size_t(q_bins) * std::size_t(k_bins), 0.f);
  for (int q = 0; q < q_bins; ++q) {
    for (int k = 0; k < k_bins; ++k) {
      const double dt = std::abs(double(q) - double(k)) * 0.17;
      const double ex = std::max(0.0, dt - 0.1);
      const double p_nat = std::min(strength * (ex / 0.25) * (ex / 0.25), cap);
      pen[std::size_t(q) * std::size_t(k_bins) + std::size_t(k)] = float(p_nat * k_log2_e);
    }
  }
  return pen;
}

void test_redistribute_cases(cudaStream_t stream) {
  // 1. Identity: no penalty, default_mass_log2 = 0 (mass = 1.0) on packed QKV
  {
    constexpr int n = 149;
    std::vector<std::int32_t> qb(n, -1), kb(n, -1);
    for (int i = 20; i < 80; ++i) kb[std::size_t(i)] = (i - 20) % 5;
    for (int i = 90; i < n; ++i) qb[std::size_t(i)] = (i - 90) % 5;
    run_case("identity_packed", n, n, 4, 4, true, k_dim, 0, 0.f, qb, kb, {}, {}, 5, 5, {{20, 80}}, 0.f, false, 1.0,
             false, false, 101u, stream);
  }

  // 2. Exact LSE redistribution + mass conservation + CUDA Graph capture parity
  {
    constexpr int n = 263;
    std::vector<std::int32_t> qb(n, -1), kb(n, -1);
    for (int i = 35; i < 180; ++i) kb[std::size_t(i)] = (i - 35) % 7;
    for (int i = 185; i < n; ++i) qb[std::size_t(i)] = (i - 185) % 6;
    const std::vector<float> pen = make_quadratic_penalty(6, 7, 2.0, 10.0);
    run_case("exact_lse_mass_0p8", n, n, 6, 6, true, k_dim, 0, 0.f, qb, kb, pen, {}, 6, 7, {{35, 180}},
             std::log2(0.8f), true, 0.8, false, true, 202u, stream);
  }

  // 3. Mixed mask inside a single 64-row CTA tile (-inf masked + finite mass + non-video rows)
  //    plus tile-0-all-masked -> tile-1-unmasked transition ([0, 64) are all guide keys!)
  {
    constexpr int qn = 131, kn = 199;
    std::vector<std::int32_t> qb(qn, -1), kb(kn, -1);
    std::vector<float> mass_log2(qn, std::log2(0.8f));
    for (int i = 0; i < 96; ++i) kb[std::size_t(i)] = i % 5;
    for (int r = 0; r < qn; ++r) {
      if ((r % 3) == 0) {
        qb[std::size_t(r)] = -1;
      } else if ((r % 3) == 1) {
        qb[std::size_t(r)] = r % 4;
        mass_log2[std::size_t(r)] = -std::numeric_limits<float>::infinity();
      } else {
        qb[std::size_t(r)] = r % 4;
        mass_log2[std::size_t(r)] = std::log2(0.25f);
      }
    }
    const std::vector<float> pen = make_quadratic_penalty(4, 5, 2.5, 10.0);
    run_case("mixed_mask_single_cta", qn, kn, 4, 4, false, k_dim, 0, 0.f, qb, kb, pen, mass_log2, 4, 5, {{0, 96}},
             std::log2(0.8f), false, 0.8, false, true, 303u, stream);
  }

  // 4. Multi-span PCRG + all-(-1) 64-row gap + GQA 8/2 + custom scale + head_stride>128 + padded out_row_stride
  {
    constexpr int qn = 313, kn = 407;
    std::vector<std::int32_t> qb(qn, -1), kb(kn, -1);
    for (int i = 13; i < 55; ++i) kb[std::size_t(i)] = (i - 13) % 6;
    for (int i = 140; i < 159; ++i) kb[std::size_t(i)] = (i - 140) % 6;
    for (int i = 289; i < 391; ++i) kb[std::size_t(i)] = (i - 289) % 6;
    for (int i = 200; i < qn; ++i) qb[std::size_t(i)] = (i - 200) % 5;
    const std::vector<float> pen = make_quadratic_penalty(5, 6, 3.0, 8.0);
    run_case("multispan_pcrg_gqa_strided", qn, kn, 8, 2, false, 144, 64, 0.125f, qb, kb, pen, {}, 5, 6,
             {{13, 55}, {140, 159}, {289, 391}}, std::log2(0.6f), true, 0.6, false, false, 404u, stream);
  }

  // 5. No-penalty pure mass scaling (Pass 1 skipped)
  {
    constexpr int qn = 97, kn = 141;
    std::vector<std::int32_t> qb(qn, -1), kb(kn, -1);
    for (int i = 10; i < 77; ++i) kb[std::size_t(i)] = 0;
    for (int i = 0; i < qn; ++i) qb[std::size_t(i)] = 0;
    run_case("no_penalty_mass_0p35", qn, kn, 4, 4, false, k_dim, 0, 0.f, qb, kb, {}, {}, 1, 1, {{10, 77}},
             std::log2(0.35f), true, 0.35, false, false, 505u, stream);
  }

  // 6. All keys are guide keys + mass = 0.0 (-inf everywhere) => exact 0.0f output, zero NaN (from NaN-poisoned out)
  {
    constexpr int n = 73;
    std::vector<std::int32_t> qb(n, 0), kb(n, 0);
    const std::vector<float> pen = make_quadratic_penalty(1, 1, 2.0, 10.0);
    run_case("all_masked_zero_out", n, n, 2, 2, false, k_dim, 0, 0.f, qb, kb, pen, {}, 1, 1, {{0, n}},
             -std::numeric_limits<float>::infinity(), false, 0.0, true, false, 606u, stream);
  }

  // 7. Empty spans (no guide keys) => standard attention
  {
    constexpr int n = 85;
    std::vector<std::int32_t> qb(n, -1), kb(n, -1);
    run_case("empty_spans", n, n, 4, 4, false, k_dim, 0, 0.f, qb, kb, {}, {}, 0, 0, {}, 0.f, false, 1.0, false, false,
             707u, stream);
  }

  // 8. Host validation guards
  {
    DeviceBuf<__nv_bfloat16> buf(64 * 4 * k_dim);
    DeviceBuf<__nv_bfloat16> out(64 * 4 * k_dim);
    DeviceBuf<std::int32_t> bins(64);
    DeviceBuf<float> pen(4);
    require(error_of([&] {
              attn::redistribute({.q = buf.ptr,
                                  .k = buf.ptr,
                                  .v = buf.ptr,
                                  .out = out.ptr,
                                  .q_rows = 64,
                                  .q_heads = 4,
                                  .head_dim = 64},
                                 stream);
            }).find("head_dim") != std::string::npos,
            "rejects unsupported head_dim");
    require(error_of([&] {
              attn::redistribute({.q = buf.ptr,
                                  .k = buf.ptr,
                                  .v = buf.ptr,
                                  .out = buf.ptr,
                                  .q_rows = 64,
                                  .q_heads = 4},
                                 stream);
            }).find("disjoint") != std::string::npos,
            "rejects overlapping out and q");
    require(error_of([&] {
              attn::RedistributePlan bad{};
              bad.key_span_count = 1;
              bad.key_spans[0] = {0, 65};
              attn::redistribute({.q = buf.ptr,
                                  .k = buf.ptr,
                                  .v = buf.ptr,
                                  .out = out.ptr,
                                  .q_rows = 64,
                                  .q_heads = 4,
                                  .plan = bad},
                                 stream);
            }).find("key_span") != std::string::npos,
            "rejects out-of-range key_span");
    require(error_of([&] {
              attn::RedistributePlan bad{};
              bad.key_span_count = 2;
              bad.key_spans[0] = {0, 20};
              bad.key_spans[1] = {15, 30};
              attn::redistribute({.q = buf.ptr,
                                  .k = buf.ptr,
                                  .v = buf.ptr,
                                  .out = out.ptr,
                                  .q_rows = 64,
                                  .q_heads = 4,
                                  .plan = bad},
                                 stream);
            }).find("non-overlapping") != std::string::npos,
            "rejects overlapping key_spans");
    require(error_of([&] {
              attn::RedistributePlan bad{};
              bad.query_bin = bins.ptr;
              bad.key_bin = bins.ptr;
              bad.penalty_log2 = pen.ptr;
              bad.query_bins = 2;
              bad.key_bins = 2;
              bad.key_span_count = 0;
              attn::redistribute({.q = buf.ptr,
                                  .k = buf.ptr,
                                  .v = buf.ptr,
                                  .out = out.ptr,
                                  .q_rows = 64,
                                  .q_heads = 4,
                                  .plan = bad},
                                 stream);
            }).find("key_span_count") != std::string::npos,
            "rejects penalty_log2 with key_span_count == 0");
    require(error_of([&] {
              attn::RedistributePlan bad{};
              bad.default_mass_log2 = std::numeric_limits<float>::infinity();
              attn::redistribute({.q = buf.ptr,
                                  .k = buf.ptr,
                                  .v = buf.ptr,
                                  .out = out.ptr,
                                  .q_rows = 64,
                                  .q_heads = 4,
                                  .plan = bad},
                                 stream);
            }).find("default_mass_log2") != std::string::npos,
            "rejects +inf default_mass_log2");
    require(error_of([&] {
              attn::redistribute({.q = buf.ptr,
                                  .k = buf.ptr,
                                  .v = buf.ptr,
                                  .out = out.ptr,
                                  .q_rows = 64,
                                  .q_heads = 4,
                                  .scale = -1.f},
                                 stream);
            }).find("scale") != std::string::npos,
            "rejects negative scale");
    require(error_of([&] {
              attn::redistribute({.q = buf.ptr + 1,
                                  .k = buf.ptr,
                                  .v = buf.ptr,
                                  .out = out.ptr,
                                  .q_rows = 64,
                                  .q_heads = 4},
                                 stream);
            }).find("16-byte") != std::string::npos,
            "rejects unaligned q pointer");
  }
}

}  // namespace

int main() {
  return test_gpu::run("kernels_temporal_align", [] {
    if (tela::kernels::device_cc() < 80) throw check::Skip{"requires sm_80+ for BF16 MMA"};
    auto stream = gpu::Stream::create(false, true);
    test_norm_rope_qk_oracle(stream);
    test_redistribute_cases(stream);
  });
}
