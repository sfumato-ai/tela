#include "common/attn_oracle.h"
#include "common/test_support.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/attn/chunked.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Parity;

struct Qkv {
  std::vector<__nv_bfloat16> q, k, v;
};

Qkv make_asymmetric_quad_qkv(int heads, int rows) {
  const std::size_t n = std::size_t(heads) * rows * attn::head_dim;
  Qkv qkv{std::vector<__nv_bfloat16>(n), std::vector<__nv_bfloat16>(n), std::vector<__nv_bfloat16>(n)};
  test_gpu::Rng rng{0x14500001ull};
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      const bool lane0_key = (r & 7) < 2;
      const float tile_phase = (r < rows / 2) ? 1.0f : -0.75f;
      const float lane_sign = lane0_key ? 1.0f : -0.6f;
      const std::size_t base = (std::size_t(h) * rows + r) * attn::head_dim;
      for (int d = 0; d < attn::head_dim; ++d) {
        const float qv = (d < 32) ? (1.0f + 0.05f * float(rng.gaussian())) : (0.15f * float(rng.gaussian()));
        const float kv =
            (d < 32) ? ((lane0_key ? 0.72f : 0.12f) + 0.04f * float(rng.gaussian())) : (0.15f * float(rng.gaussian()));
        const float ch = std::cos(0.17f * float(d) + 0.7f * float(h));
        const float vv = (0.7f * tile_phase + 0.4f * lane_sign) * ch + 0.15f * float(rng.gaussian());
        qkv.q[base + d] = __float2bfloat16(qv);
        qkv.k[base + d] = __float2bfloat16(kv);
        qkv.v[base + d] = __float2bfloat16(vv);
      }
    }
  }
  return qkv;
}

Qkv make_long_seq_qkv(int heads, int rows) {
  const std::size_t n = std::size_t(heads) * rows * attn::head_dim;
  Qkv qkv{std::vector<__nv_bfloat16>(n), std::vector<__nv_bfloat16>(n), std::vector<__nv_bfloat16>(n)};
  test_gpu::Rng rng{0x14500002ull};
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      const bool cluster = (r % 2048) < 128;
      const bool hot = cluster && (r & 7) < 2;
      const bool warm = cluster && (r & 7) >= 2;
      const float wave = 0.5f + 0.5f * std::sin(0.0013f * float(r) + 0.9f * float(h));
      const std::size_t base = (std::size_t(h) * rows + r) * attn::head_dim;
      for (int d = 0; d < attn::head_dim; ++d) {
        const float qv = (d < 32 ? 1.0f : 0.0f) + 0.10f * float(rng.gaussian());
        const float k_sig = hot ? 1.25f : (warm ? 0.55f : -1.20f);
        const float kv = (d < 32 ? k_sig : 0.0f) + 0.10f * float(rng.gaussian());
        const float vv =
            (0.7f * wave + (hot ? 0.35f : -0.25f)) * std::cos(0.11f * float(d)) + 0.10f * float(rng.gaussian());
        qkv.q[base + d] = __float2bfloat16(qv);
        qkv.k[base + d] = __float2bfloat16(kv);
        qkv.v[base + d] = __float2bfloat16(vv);
      }
    }
  }
  return qkv;
}

Qkv make_coherent_v_qkv(int heads, int rows, bool split_halves = false) {
  Qkv qkv{std::vector<__nv_bfloat16>(std::size_t(heads) * rows * attn::head_dim),
          std::vector<__nv_bfloat16>(std::size_t(heads) * rows * attn::head_dim),
          std::vector<__nv_bfloat16>(std::size_t(heads) * rows * attn::head_dim)};
  test_gpu::Rng rng{split_halves ? 0x16500003ull : 0x16500001ull};
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      const float half_amp = !split_halves ? 0.60f : (r < rows / 2 ? 0.90f : -0.30f);
      const std::size_t base = (std::size_t(h) * rows + r) * attn::head_dim;
      for (int d = 0; d < attn::head_dim; ++d) {
        const float sign = (d & 1) ? -1.0f : 1.0f;
        qkv.q[base + d] = __float2bfloat16(0.20f * float(rng.gaussian()));
        qkv.k[base + d] = __float2bfloat16(0.20f * float(rng.gaussian()));
        qkv.v[base + d] = __float2bfloat16(sign * half_amp + 0.15f * float(rng.gaussian()));
      }
    }
  }
  return qkv;
}

Qkv make_spike_tail_qkv(int heads, int rows) {
  Qkv qkv{std::vector<__nv_bfloat16>(std::size_t(heads) * rows * attn::head_dim),
          std::vector<__nv_bfloat16>(std::size_t(heads) * rows * attn::head_dim),
          std::vector<__nv_bfloat16>(std::size_t(heads) * rows * attn::head_dim)};
  test_gpu::Rng rng{0x16500005ull};
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      const bool early_spike = r < 64;
      const bool late_spike = r >= rows - 64;
      const float k_amp = late_spike ? 0.55f : (early_spike ? 0.45f : 0.10f);
      const float v_amp = late_spike ? 0.60f : (early_spike ? 0.90f : -0.40f);
      const std::size_t base = (std::size_t(h) * rows + r) * attn::head_dim;
      for (int d = 0; d < attn::head_dim; ++d) {
        const float sign = (d & 1) ? -1.0f : 1.0f;
        const float qv = (d < 32 ? 0.60f : 0.0f) + 0.10f * float(rng.gaussian());
        const float kv = (d < 32 ? k_amp : 0.0f) + 0.10f * float(rng.gaussian());
        qkv.q[base + d] = __float2bfloat16(qv);
        qkv.k[base + d] = __float2bfloat16(kv);
        qkv.v[base + d] = __float2bfloat16(sign * v_amp + 0.10f * float(rng.gaussian()));
      }
    }
  }
  return qkv;
}

std::vector<double> oracle_heads(int heads, int rows, const Qkv& qkv, std::span<const int> q_rows) {
  const double scale = 1.0 / std::sqrt(double(attn::head_dim));
  const std::size_t head_elems = std::size_t(rows) * attn::head_dim;
  std::vector<double> out;
  out.reserve(std::size_t(heads) * q_rows.size() * attn::head_dim);
  for (int h = 0; h < heads; ++h) {
    const std::size_t off = std::size_t(h) * head_elems;
    const auto head = tela::oracle::exact(qkv.q.data() + off, qkv.k.data() + off, qkv.v.data() + off, rows, scale, q_rows);
    out.insert(out.end(), head.begin(), head.end());
  }
  return out;
}

Parity compare_oracle(const std::vector<double>& oracle, const std::vector<__nv_bfloat16>& got, int heads,
                      std::span<const int> q_rows) {
  const std::size_t nq = q_rows.size();
  double diff = 0.0, norm = 0.0, max_abs = 0.0;
  for (int h = 0; h < heads; ++h) {
    for (std::size_t qi = 0; qi < nq; ++qi) {
      const int qr = q_rows[qi];
      for (int d = 0; d < attn::head_dim; ++d) {
        const double w = oracle[(std::size_t(h) * nq + qi) * attn::head_dim + d];
        const double g = check::scalar_f64(got[(std::size_t(qr) * heads + h) * attn::head_dim + d]);
        require(std::isfinite(g), "non-finite attention output");
        const double e = g - w;
        diff += e * e;
        norm += w * w;
        max_abs = std::max(max_abs, std::fabs(e));
      }
    }
  }
  return {max_abs, norm > 0.0 ? std::sqrt(diff / norm) : 0.0};
}

std::vector<__nv_bfloat16> run_dense(attn::Path path, const gpu::Facts& facts, int heads, int rows, const Qkv& qkv) {
  DeviceBuf<__nv_bfloat16> dq(qkv.q), dk(qkv.k), dv(qkv.v), dout(std::size_t(rows) * heads * attn::head_dim);
  std::vector<std::int32_t> order(std::size_t(heads) * rows);
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = std::int32_t(i % rows);
  DeviceBuf<std::int32_t> dorder(order);
  DeviceBuf<char> ws(attn::dense_bytes(path, rows, heads));
  attn::DenseOperands ops = attn::carve_dense(path, ws.ptr, rows, heads);
  attn::Source src{.q = dq.ptr,
                   .k = dk.ptr,
                   .v = dv.ptr,
                   .row_stride = attn::head_dim,
                   .head_stride = 1LL * rows * attn::head_dim,
                   .input = attn::Input::normed,
                   .queries = rows};
  const attn::Shape shape = attn::pick_shape(path, {facts.sms, facts.smem_per_sm, facts.l2});
  attn::prepare_dense(path, src, dorder.ptr, rows, heads, ops, nullptr);
  attn::run_dense(path, src, dorder.ptr, rows, heads, ops, shape, dout.ptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  return dout.download();
}

std::vector<__nv_bfloat16> run_spark(attn::Path path, int heads, int rows, int video_tokens, float topk,
                                     const Qkv& qkv) {
  DeviceBuf<__nv_bfloat16> dq(qkv.q), dk(qkv.k), dv(qkv.v), dout(std::size_t(rows) * heads * attn::head_dim);
  std::vector<std::int32_t> perm(std::size_t(heads) * video_tokens);
  for (int h = 0; h < heads; ++h)
    for (int t = 0; t < video_tokens; ++t) perm[std::size_t(h) * video_tokens + t] = t;
  DeviceBuf<std::int32_t> dperm(perm);
  DeviceBuf<char> ws(attn::spark_bytes(rows, heads));
  attn::Source src{.q = dq.ptr,
                   .k = dk.ptr,
                   .v = dv.ptr,
                   .row_stride = attn::head_dim,
                   .head_stride = 1LL * rows * attn::head_dim,
                   .input = attn::Input::normed,
                   .queries = rows};
  attn::SparkArgs args{.rows = rows,
                       .heads = heads,
                       .video_tokens = video_tokens,
                       .topk = topk,
                       .query_permutation = dperm.ptr,
                       .key_permutation = dperm.ptr};
  attn::spark::run_spark_ordered(src, args, nullptr, ws.ptr, dout.ptr, path, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  return dout.download();
}

std::vector<__nv_bfloat16> run_spark_fp4(attn::Fp4PvMode pv_mode, int heads, int rows, int video_tokens, float topk,
                                         const Qkv& qkv) {
  DeviceBuf<__nv_bfloat16> dq(qkv.q), dk(qkv.k), dv(qkv.v), dout(std::size_t(rows) * heads * attn::head_dim);
  std::vector<std::int32_t> perm(std::size_t(heads) * video_tokens);
  for (int h = 0; h < heads; ++h)
    for (int t = 0; t < video_tokens; ++t) perm[std::size_t(h) * video_tokens + t] = t;
  DeviceBuf<std::int32_t> dperm(perm);
  const attn::spark::Dims dims = attn::spark::make_dims(rows, rows, heads, video_tokens, topk);
  DeviceBuf<char> ws(attn::spark_bytes(rows, heads));
  const attn::spark::Buffers bufs = attn::spark::carve(ws.ptr, dims);
  attn::Source src{.q = dq.ptr,
                   .k = dk.ptr,
                   .v = dv.ptr,
                   .row_stride = attn::head_dim,
                   .head_stride = 1LL * rows * attn::head_dim,
                   .input = attn::Input::normed,
                   .queries = rows};
  attn::spark::run_spark_fp4_120a(src, dims, dperm.ptr, dperm.ptr, nullptr, bufs, dout.ptr, pv_mode, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  return dout.download();
}

void check_bar(const char* name, int rows, Parity st, double rel_bar, double max_bar, int& failed) {
  std::printf("%s (rows=%d): rel L2 %.4e (bar %.2e), max abs %.4e (bar %.2e)\n", name, rows, st.rel_l2, rel_bar,
              st.max_abs, max_bar);
  if (!(st.rel_l2 <= rel_bar && st.max_abs <= max_bar)) ++failed;
}

Qkv make_int8_edge_qkv(int heads, int rows, std::uint64_t seed, int mode) {
  const std::size_t n = std::size_t(heads) * rows * attn::head_dim;
  Qkv qkv{std::vector<__nv_bfloat16>(n), std::vector<__nv_bfloat16>(n), std::vector<__nv_bfloat16>(n)};
  test_gpu::Rng rng{seed};
  const int tiles = rows / attn::tile;
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      const int t = r / attn::tile;
      const int j_rev = tiles - 1 - t;
      const std::size_t base = (std::size_t(h) * rows + r) * attn::head_dim;
      for (int d = 0; d < attn::head_dim; ++d) {
        const float sign = ((d + h) & 1) ? -1.0f : 1.0f;
        float qv = 0.22f * float(rng.gaussian());
        float kv = 0.22f * float(rng.gaussian());
        float vv = sign * 0.60f + 0.15f * float(rng.gaussian());
        if (mode == 1) {
          if (t == tiles - 1) vv *= 1e-3f;
        } else if (mode == 2) {
          const bool outlier = (t == tiles - 1 || t == 3 || t == 7 || t == 11);
          vv = (outlier ? 1.0f : 0.002f) * (sign * 0.65f + 0.15f * float(rng.gaussian()));
        } else if (mode == 6) {
          const bool outlier = (t == 7);
          vv = (outlier ? 1.0f : 0.002f) * (sign * 0.65f + 0.15f * float(rng.gaussian()));
        } else if (mode == 3) {
          const bool hot_key = (r >= rows - attn::tile);
          qv = (d < 32) ? 1.42f : 0.0f;
          kv = (d < 32) ? (hot_key ? 1.42f : 0.0f) : 0.0f;
          vv = hot_key ? (d < 64 ? sign * 0.80f : 0.0f)
                       : (d >= 64 ? (sign * 0.70f + 0.10f * float(rng.gaussian())) : 0.0f);
        } else if (mode == 4) {
          const bool skip_tile = (j_rev & 63) == 63;
          qv = (d < 32) ? 2.0f : 0.0f;
          kv = (d < 32) ? (skip_tile ? -2.5f : 0.2f) : (0.05f * float(rng.gaussian()));
          vv = sign * 0.60f + 0.10f * float(rng.gaussian());
        } else if (mode == 5) {
          if (t > 0) vv *= 0.01f;
          if (d == 0) vv = 1e-37f;
          else if (d == 1) vv = (t == 0) ? 0.80f : 0.0f;
          else if (d == 2) vv = 0.0f;
        }
        qkv.q[base + d] = __float2bfloat16(qv);
        qkv.k[base + d] = __float2bfloat16(kv);
        qkv.v[base + d] = __float2bfloat16(vv);
      }
    }
  }
  return qkv;
}

void run_chunked_int8_reuse_outlier_test(const gpu::Facts& facts, int& failed) {
  constexpr int heads = 2, rows = 1024, inner = heads * attn::head_dim;
  test_gpu::Rng rng{0x18500006ull};
  auto make_interleaved = [&](bool multi_outlier) {
    std::vector<__nv_bfloat16> qkv(std::size_t(rows) * 3 * inner);
    for (int r = 0; r < rows; ++r) {
      const int t = r / attn::tile;
      const bool outlier = multi_outlier && (t == 4 || t == 5 || t == 8 || t == 9 || t == 12 || t == 13 || t == 15);
      const float vs = outlier ? 1.0f : 0.002f;
      __nv_bfloat16* qr = qkv.data() + std::size_t(r) * 3 * inner;
      __nv_bfloat16* kr = qr + inner;
      __nv_bfloat16* vr = kr + inner;
      for (int h = 0; h < heads; ++h) {
        for (int d = 0; d < attn::head_dim; ++d) {
          const float sign = ((d + h) & 1) ? -1.0f : 1.0f;
          qr[h * attn::head_dim + d] = __float2bfloat16(0.25f * float(rng.gaussian()) + 0.1f);
          kr[h * attn::head_dim + d] = __float2bfloat16(0.25f * float(rng.gaussian()) + 0.1f);
          vr[h * attn::head_dim + d] = __float2bfloat16(vs * (sign * 0.65f + 0.15f * float(rng.gaussian())));
        }
      }
    }
    return qkv;
  };
  const auto h_qkv0 = make_interleaved(false);
  const auto h_qkv1 = make_interleaved(true);
  DeviceBuf<__nv_bfloat16> d_qkv0(h_qkv0), d_qkv1(h_qkv1), d_out(std::size_t(rows) * inner);
  const std::vector<__nv_bfloat16> h_ones(attn::head_dim, __float2bfloat16(1.f));
  DeviceBuf<__nv_bfloat16> d_qn(h_ones), d_kn(h_ones);
  std::vector<__nv_bfloat16> h_rope(std::size_t(rows) * 3 * 16 * 4);
  for (std::size_t i = 0; i < h_rope.size(); ++i)
    h_rope[i] = __float2bfloat16(((i % 4) == 0 || (i % 4) == 3) ? 1.f : 0.f);
  DeviceBuf<__nv_bfloat16> d_rope(h_rope);
  std::vector<std::int32_t> h_order(std::size_t(heads) * rows);
  for (int h = 0; h < heads; ++h)
    std::iota(h_order.begin() + std::size_t(h) * rows, h_order.begin() + std::size_t(h + 1) * rows, 0);
  DeviceBuf<std::int32_t> d_order(h_order);
  const attn::Path path = attn::Path::mma_int8;
  const attn::Shape shape = attn::pick_shape(path, {facts.sms, facts.smem_per_sm, facts.l2});
  DeviceBuf<float> d_stats(attn::chunked::stats_floats_per_slot(heads)), d_vnext(std::size_t(heads) * attn::head_dim);
  DeviceBuf<std::byte> d_ws(attn::chunked::dense_workspace_bytes(path, rows, heads, false));

  auto run_step = [&](const DeviceBuf<__nv_bfloat16>& d_qkv, bool has_lagged) {
    constexpr int chunk = 256;
    float* k_mean = d_stats.ptr;
    float* v_peak = d_stats.ptr + std::size_t(heads) * attn::head_dim;
    const auto dctx = attn::chunked::dense_begin(path, rows, rows, heads, has_lagged, d_ws.ptr, d_order.ptr,
                                                 d_order.ptr, d_qn.ptr, d_kn.ptr, d_rope.ptr, 1e-5f, d_out.ptr, k_mean,
                                                 v_peak, d_vnext.ptr, nullptr, false, heads, 0);
    for (int r0 = 0; r0 < rows; r0 += chunk) {
      const auto qv = attn::chunked::QkvChunkView::interleaved(d_qkv.ptr + std::size_t(r0) * 3 * inner, heads);
      attn::chunked::dense_consume_chunk(dctx, qv, r0, std::min(chunk, rows - r0), nullptr);
    }
    attn::chunked::dense_finish_and_run(dctx, shape, d_out.ptr, nullptr, heads);
    CUDA_CHECK(cudaDeviceSynchronize());
  };
  run_step(d_qkv0, false);
  run_step(d_qkv1, true);
  const auto got = d_out.download();

  Qkv normed{std::vector<__nv_bfloat16>(std::size_t(heads) * rows * attn::head_dim),
             std::vector<__nv_bfloat16>(std::size_t(heads) * rows * attn::head_dim),
             std::vector<__nv_bfloat16>(std::size_t(heads) * rows * attn::head_dim)};
  auto rms_norm_copy = [&](const __nv_bfloat16* src_base, int part, std::vector<__nv_bfloat16>& dst) {
    for (int r = 0; r < rows; ++r) {
      for (int h = 0; h < heads; ++h) {
        const __nv_bfloat16* row = src_base + std::size_t(r) * 3 * inner + std::size_t(part) * inner + h * attn::head_dim;
        double ss = 0.0;
        for (int d = 0; d < attn::head_dim; ++d) {
          const double x = double(__bfloat162float(row[d]));
          ss += x * x;
        }
        const double inv = 1.0 / std::sqrt(ss / double(attn::head_dim) + 1e-5);
        for (int d = 0; d < attn::head_dim; ++d) {
          const double x = double(__bfloat162float(row[d]));
          dst[(std::size_t(h) * rows + r) * attn::head_dim + d] =
              __float2bfloat16(part == 2 ? float(x) : float(x * inv));
        }
      }
    }
  };
  rms_norm_copy(h_qkv1.data(), 0, normed.q);
  rms_norm_copy(h_qkv1.data(), 1, normed.k);
  rms_norm_copy(h_qkv1.data(), 2, normed.v);
  std::vector<int> q_rows(32);
  for (int i = 0; i < 32; ++i) q_rows[i] = i * 32;
  const auto oracle = oracle_heads(heads, rows, normed, q_rows);
  check_bar("chunked_int8_reuse_multi_outlier_v", rows, compare_oracle(oracle, got, heads, q_rows), 2.5e-2, 6.0e-2,
            failed);
}

}

int main(int argc, char** argv) {
  const bool fast = argc > 1 && std::string_view(argv[1]) == "--fast";
  return test_gpu::run("kernels_attn_quad_overflow", [fast] {
    const gpu::Facts facts = gpu::read(0);
    int failed = 0;
    constexpr double k_int8_rel = 2.5e-2, k_int8_max = 6.0e-2;
    constexpr double k_fp8_rel = 2.5e-2, k_fp8_max = 6.0e-2;
    constexpr double k_fp4_rel = 7.0e-2, k_fp4_max = 1.0e-1;
    const bool has_fp8 = gpu::supported(attn::Path::mma_fp8, facts);
    const bool has_fp4 = gpu::supported(attn::Path::mma_fp4, facts);

    {
      constexpr int heads = 4, rows = 1024, video_tokens = 896;
      const Qkv qkv = make_asymmetric_quad_qkv(heads, rows);

      std::vector<int> q_rows(64);
      for (int i = 0; i < 64; ++i) q_rows[i] = i * 16;
      const auto oracle = oracle_heads(heads, rows, qkv, q_rows);
      check_bar("dense_int8_quad_asym", rows,
                compare_oracle(oracle, run_dense(attn::Path::mma_int8, facts, heads, rows, qkv), heads, q_rows),
                k_int8_rel, k_int8_max, failed);
      check_bar("dense_int8_f16_quad_asym", rows,
                compare_oracle(oracle, run_dense(attn::Path::mma_int8_f16, facts, heads, rows, qkv), heads, q_rows),
                k_int8_rel, k_int8_max, failed);
      if (has_fp8) {
        check_bar("dense_fp8_quad_asym", rows,
                  compare_oracle(oracle, run_dense(attn::Path::mma_fp8, facts, heads, rows, qkv), heads, q_rows),
                  k_fp8_rel, k_fp8_max, failed);
      }
      if (has_fp4) {
        check_bar("dense_fp4_quad_asym", rows,
                  compare_oracle(oracle, run_dense(attn::Path::mma_fp4, facts, heads, rows, qkv), heads, q_rows),
                  k_fp4_rel, k_fp4_max, failed);
      }

      std::vector<int> suffix_rows(32);
      for (int i = 0; i < 32; ++i) suffix_rows[i] = video_tokens + i * 4;
      const auto suffix_oracle = oracle_heads(heads, rows, qkv, suffix_rows);
      const auto out_int8 = run_spark(attn::Path::mma_int8, heads, rows, video_tokens, 0.9f, qkv);
      check_bar("spark_int8_quad_asym_suffix", rows, compare_oracle(suffix_oracle, out_int8, heads, suffix_rows),
                k_int8_rel, k_int8_max, failed);
      if (has_fp8) {
        const auto out_fp8 = run_spark(attn::Path::mma_fp8, heads, rows, video_tokens, 0.9f, qkv);
        check_bar("spark_fp8_quad_asym_suffix", rows, compare_oracle(suffix_oracle, out_fp8, heads, suffix_rows),
                  k_fp8_rel, k_fp8_max, failed);
        check_bar("spark_fp8_quad_asym_vs_int8", rows,
                  test_gpu::compare_parity(out_fp8.data(), out_int8.data(), out_fp8.size(), true), k_fp8_rel, k_fp8_max,
                  failed);
      }
      if (has_fp4) {
        const auto out_fp4 = run_spark(attn::Path::mma_fp4, heads, rows, video_tokens, 0.9f, qkv);
        check_bar("spark_fp4_quad_asym_suffix", rows, compare_oracle(suffix_oracle, out_fp4, heads, suffix_rows),
                  k_fp4_rel, k_fp4_max, failed);
      }
    }

    if (!fast && has_fp8) {
      constexpr int heads = 2, rows = 24576;
      const Qkv qkv = make_long_seq_qkv(heads, rows);
      std::vector<int> q_rows(16);
      for (int i = 0; i < 16; ++i) q_rows[i] = (i * rows) / 16;
      const auto oracle = oracle_heads(heads, rows, qkv, q_rows);
      check_bar("dense_fp8_long_seq", rows,
                compare_oracle(oracle, run_dense(attn::Path::mma_fp8, facts, heads, rows, qkv), heads, q_rows),
                k_fp8_rel, k_fp8_max, failed);
    }

    {
      const int heads = 2;
      const int rows = fast ? 2048 : 22400;
      const int video_tokens = rows - 256;
      const Qkv qkv = make_coherent_v_qkv(heads, rows);
      std::vector<int> q_rows(16);
      for (int i = 0; i < 16; ++i) q_rows[i] = (i * rows) / 16;
      const auto oracle = oracle_heads(heads, rows, qkv, q_rows);
      std::vector<int> suffix_rows(16);
      for (int i = 0; i < 16; ++i) suffix_rows[i] = video_tokens + i * 16;
      const auto suffix_oracle = oracle_heads(heads, rows, qkv, suffix_rows);

      check_bar("dense_int8_coherent_v", rows,
                compare_oracle(oracle, run_dense(attn::Path::mma_int8, facts, heads, rows, qkv), heads, q_rows),
                1.5e-2, 3.0e-2, failed);
      check_bar("dense_int8_f16_coherent_v", rows,
                compare_oracle(oracle, run_dense(attn::Path::mma_int8_f16, facts, heads, rows, qkv), heads, q_rows),
                1.5e-2, 3.0e-2, failed);
      check_bar("spark_int8_coherent_v", rows,
                compare_oracle(suffix_oracle, run_spark(attn::Path::mma_int8, heads, rows, video_tokens, 0.9f, qkv),
                               heads, suffix_rows),
                1.5e-2, 3.0e-2, failed);
      if (has_fp8) {
        check_bar("dense_fp8_coherent_v", rows,
                  compare_oracle(oracle, run_dense(attn::Path::mma_fp8, facts, heads, rows, qkv), heads, q_rows),
                  5.0e-3, 1.5e-2, failed);
        check_bar("spark_fp8_coherent_v", rows,
                  compare_oracle(suffix_oracle, run_spark(attn::Path::mma_fp8, heads, rows, video_tokens, 0.9f, qkv),
                                 heads, suffix_rows),
                  5.0e-3, 1.5e-2, failed);
      }
      if (has_fp4) {
        check_bar("dense_fp4_coherent_v", rows,
                  compare_oracle(oracle, run_dense(attn::Path::mma_fp4, facts, heads, rows, qkv), heads, q_rows),
                  3.0e-2, 8.0e-2, failed);
        const Qkv split_qkv = make_coherent_v_qkv(heads, rows, true);
        const auto split_sparse_oracle = oracle_heads(heads, rows, split_qkv, q_rows);
        const auto split_suffix_oracle = oracle_heads(heads, rows, split_qkv, suffix_rows);
        const auto out_fp4 = run_spark_fp4(attn::Fp4PvMode::fp4, heads, rows, video_tokens, 0.9f, split_qkv);
        check_bar("spark_fp4_coherent_v_sparse", rows, compare_oracle(split_sparse_oracle, out_fp4, heads, q_rows),
                  5.0e-2, 1.0e-1, failed);
        check_bar("spark_fp4_coherent_v_suffix", rows, compare_oracle(split_suffix_oracle, out_fp4, heads, suffix_rows),
                  5.0e-2, 1.0e-1, failed);
        const auto out_fp4_pv8 = run_spark_fp4(attn::Fp4PvMode::fp8, heads, rows, video_tokens, 0.9f, split_qkv);
        check_bar("spark_fp4_pv_fp8_coherent_v_sparse", rows,
                  compare_oracle(split_sparse_oracle, out_fp4_pv8, heads, q_rows), 5.0e-2, 1.0e-1, failed);
        check_bar("spark_fp4_pv_fp8_coherent_v_suffix", rows,
                  compare_oracle(split_suffix_oracle, out_fp4_pv8, heads, suffix_rows), 5.0e-2, 1.0e-1, failed);
      }
    }

    if (has_fp8) {
      constexpr int heads = 2, rows = 4096, video_tokens = 3840;
      const Qkv qkv = make_spike_tail_qkv(heads, rows);
      std::vector<int> q_rows(16), suffix_rows(16);
      for (int i = 0; i < 16; ++i) {
        q_rows[i] = (i * video_tokens) / 16;
        suffix_rows[i] = video_tokens + i * 16;
      }
      const auto sp_oracle = oracle_heads(heads, rows, qkv, q_rows);
      const auto sf_oracle = oracle_heads(heads, rows, qkv, suffix_rows);
      const auto out = run_spark(attn::Path::mma_fp8, heads, rows, video_tokens, 0.9f, qkv);
      check_bar("spark_fp8_spike_then_tail_sparse", rows, compare_oracle(sp_oracle, out, heads, q_rows), 1.5e-2,
                3.0e-2, failed);
      check_bar("spark_fp8_spike_then_tail_suffix", rows, compare_oracle(sf_oracle, out, heads, suffix_rows), 1.5e-2,
                3.0e-2, failed);
    }

    if (!fast && has_fp8) {
      // > 1045 coherent tiles (1048 tiles = 67,072 rows) exposes FP16 o_sum overflow / swamping.
      constexpr int heads = 1, rows = 67072, video_tokens = rows - 256;
      const Qkv qkv = make_coherent_v_qkv(heads, rows);
      std::vector<int> suffix_rows(8);
      for (int i = 0; i < 8; ++i) suffix_rows[i] = video_tokens + i * 32;
      const auto sf_oracle = oracle_heads(heads, rows, qkv, suffix_rows);
      const auto out = run_spark(attn::Path::mma_fp8, heads, rows, video_tokens, 0.9f, qkv);
      check_bar("spark_fp8_long_coherent_v_suffix", rows, compare_oracle(sf_oracle, out, heads, suffix_rows), 5.0e-3,
                1.5e-2, failed);
    }

    {
      std::vector<int> q_rows(32);
      for (int i = 0; i < 32; ++i) q_rows[i] = i * 32;
      auto run_edge = [&](const char* name, std::uint64_t seed, int mode) {
        constexpr int heads = 2, rows = 1024;
        const Qkv qkv = make_int8_edge_qkv(heads, rows, seed, mode);
        const auto oracle = oracle_heads(heads, rows, qkv, q_rows);
        check_bar(name, rows,
                  compare_oracle(oracle, run_dense(attn::Path::mma_int8, facts, heads, rows, qkv), heads, q_rows),
                  k_int8_rel, k_int8_max, failed);
      };
      run_edge("dense_int8_quiet_last_tile", 0x18500001ull, 1);
      run_edge("dense_int8_multi_outlier_v", 0x18500002ull, 2);
      run_edge("dense_int8_single_interior_outlier_v", 0x18500007ull, 6);
      run_edge("dense_int8_cold_tail_signed_v", 0x18500003ull, 3);
      run_edge("dense_int8_tiny_and_zero_v_channel", 0x18500005ull, 5);
    }

    {
      constexpr int heads = 1;
      const int rows = fast ? 4096 : 40960;
      const Qkv qkv = make_int8_edge_qkv(heads, rows, 0x18500004ull, 4);
      std::vector<int> q_rows(16);
      for (int i = 0; i < 16; ++i) q_rows[i] = (i * rows) / 16;
      const auto oracle = oracle_heads(heads, rows, qkv, q_rows);
      check_bar("dense_int8_long_seq_skip_mod64", rows,
                compare_oracle(oracle, run_dense(attn::Path::mma_int8, facts, heads, rows, qkv), heads, q_rows),
                2.0e-2, 5.0e-2, failed);
    }

    run_chunked_int8_reuse_outlier_test(facts, failed);
    require(failed == 0, std::to_string(failed) + " failing quad-overflow attention case(s)");
  });
}
