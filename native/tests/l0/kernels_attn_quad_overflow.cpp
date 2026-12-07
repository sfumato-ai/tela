#include "check.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::require;
using test_gpu::DeviceBuf;

float bf16_to_f32(std::uint16_t bits) {
  const std::uint32_t u = std::uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct Rng {
  std::uint64_t s = 0xD1B54A32D192ED03ull;
  double uniform() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return (double(s >> 11) + 0.5) * 0x1p-53;
  }
  float gauss() {
    return float(std::sqrt(-2.0 * std::log(uniform())) * std::cos(6.283185307179586 * uniform()));
  }
};

struct ErrStats {
  double rel_l2 = 0.0;
  double max_abs = 0.0;
};

void make_asymmetric_quad_qkv(int heads, int rows, bool row_major_rhd, std::vector<__nv_bfloat16>& q,
                              std::vector<__nv_bfloat16>& k, std::vector<__nv_bfloat16>& v) {
  const std::size_t n = std::size_t(heads) * rows * attn::head_dim;
  q.resize(n);
  k.resize(n);
  v.resize(n);
  auto idx = [&](int h, int r, int d) -> std::size_t {
    return row_major_rhd ? ((std::size_t(r) * heads + h) * attn::head_dim + d)
                         : ((std::size_t(h) * rows + r) * attn::head_dim + d);
  };
  Rng rng{0x14500001ull};
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      const bool lane0_key = (r & 7) < 2;
      const float tile_phase = (r < rows / 2) ? 1.0f : -0.75f;
      const float lane_sign = lane0_key ? 1.0f : -0.6f;
      for (int d = 0; d < attn::head_dim; ++d) {
        const float qv = (d < 32) ? (1.0f + 0.05f * rng.gauss()) : (0.15f * rng.gauss());
        const float kv = (d < 32) ? ((lane0_key ? 0.72f : 0.12f) + 0.04f * rng.gauss()) : (0.15f * rng.gauss());
        const float ch = std::cos(0.17f * float(d) + 0.7f * float(h));
        const float vv = (0.7f * tile_phase + 0.4f * lane_sign) * ch + 0.15f * rng.gauss();
        q[idx(h, r, d)] = __float2bfloat16(qv);
        k[idx(h, r, d)] = __float2bfloat16(kv);
        v[idx(h, r, d)] = __float2bfloat16(vv);
      }
    }
  }
}

void make_long_seq_qkv(int heads, int rows, std::vector<__nv_bfloat16>& q, std::vector<__nv_bfloat16>& k,
                       std::vector<__nv_bfloat16>& v) {
  const std::size_t n = std::size_t(heads) * rows * attn::head_dim;
  q.resize(n);
  k.resize(n);
  v.resize(n);
  Rng rng{0x14500002ull};
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      const bool cluster = (r % 2048) < 128;
      const bool hot = cluster && (r & 7) < 2;
      const bool warm = cluster && (r & 7) >= 2;
      const float wave = 0.5f + 0.5f * std::sin(0.0013f * float(r) + 0.9f * float(h));
      for (int d = 0; d < attn::head_dim; ++d) {
        const std::size_t i = (std::size_t(h) * rows + r) * attn::head_dim + d;
        const float qv = (d < 32 ? 1.0f : 0.0f) + 0.10f * rng.gauss();
        const float k_sig = hot ? 1.25f : (warm ? 0.55f : -1.20f);
        const float kv = (d < 32 ? k_sig : 0.0f) + 0.10f * rng.gauss();
        const float vv = (0.7f * wave + (hot ? 0.35f : -0.25f)) * std::cos(0.11f * float(d)) + 0.10f * rng.gauss();
        q[i] = __float2bfloat16(qv);
        k[i] = __float2bfloat16(kv);
        v[i] = __float2bfloat16(vv);
      }
    }
  }
}

std::vector<double> cpu_oracle(int heads, int rows, bool row_major_rhd, const std::vector<__nv_bfloat16>& q,
                               const std::vector<__nv_bfloat16>& k, const std::vector<__nv_bfloat16>& v,
                               const std::vector<int>& q_rows) {
  const double scale = 1.0 / std::sqrt(double(attn::head_dim));
  const int nq = int(q_rows.size());
  std::vector<double> out(std::size_t(heads) * nq * attn::head_dim, 0.0);
  std::vector<double> scores(rows);
  auto idx = [&](int h, int r, int d) -> std::size_t {
    return row_major_rhd ? ((std::size_t(r) * heads + h) * attn::head_dim + d)
                         : ((std::size_t(h) * rows + r) * attn::head_dim + d);
  };
  for (int h = 0; h < heads; ++h) {
    for (int qi = 0; qi < nq; ++qi) {
      const int qr = q_rows[qi];
      double mx = -1e300;
      for (int kr = 0; kr < rows; ++kr) {
        double dot = 0.0;
        for (int d = 0; d < attn::head_dim; ++d) {
          dot += double(__bfloat162float(q[idx(h, qr, d)])) * double(__bfloat162float(k[idx(h, kr, d)]));
        }
        scores[kr] = dot * scale;
        mx = std::max(mx, scores[kr]);
      }
      double den = 0.0;
      for (int kr = 0; kr < rows; ++kr) {
        scores[kr] = std::exp(scores[kr] - mx);
        den += scores[kr];
      }
      for (int d = 0; d < attn::head_dim; ++d) {
        double acc = 0.0;
        for (int kr = 0; kr < rows; ++kr) acc += scores[kr] * double(__bfloat162float(v[idx(h, kr, d)]));
        out[(std::size_t(h) * nq + qi) * attn::head_dim + d] = acc / den;
      }
    }
  }
  return out;
}

ErrStats compare_oracle(const std::vector<double>& oracle, const std::vector<std::uint16_t>& got, int heads,
                        const std::vector<int>& q_rows) {
  const int nq = int(q_rows.size());
  double diff = 0.0, norm = 0.0, max_abs = 0.0;
  for (int h = 0; h < heads; ++h) {
    for (int qi = 0; qi < nq; ++qi) {
      const int qr = q_rows[qi];
      for (int d = 0; d < attn::head_dim; ++d) {
        const double w = oracle[(std::size_t(h) * nq + qi) * attn::head_dim + d];
        const double g = double(bf16_to_f32(got[(std::size_t(qr) * heads + h) * attn::head_dim + d]));
        require(std::isfinite(g), "non-finite attention output");
        const double e = g - w;
        diff += e * e;
        norm += w * w;
        max_abs = std::max(max_abs, std::fabs(e));
      }
    }
  }
  return {norm > 0.0 ? std::sqrt(diff / norm) : 0.0, max_abs};
}

ErrStats compare_bf16(const std::vector<std::uint16_t>& ref, const std::vector<std::uint16_t>& got) {
  double diff = 0.0, norm = 0.0, max_abs = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double r = double(bf16_to_f32(ref[i]));
    const double g = double(bf16_to_f32(got[i]));
    require(std::isfinite(g), "non-finite attention output");
    const double e = g - r;
    diff += e * e;
    norm += r * r;
    max_abs = std::max(max_abs, std::fabs(e));
  }
  return {norm > 0.0 ? std::sqrt(diff / norm) : 0.0, max_abs};
}

ErrStats run_dense_case(attn::Path path, const gpu::Facts& facts, int heads, int rows,
                        const std::vector<__nv_bfloat16>& hq, const std::vector<__nv_bfloat16>& hk,
                        const std::vector<__nv_bfloat16>& hv, const std::vector<int>& q_rows,
                        const std::vector<double>& oracle) {
  DeviceBuf<__nv_bfloat16> dq(hq), dk(hk), dv(hv), dout(std::size_t(rows) * heads * attn::head_dim);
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
  std::vector<std::uint16_t> got(std::size_t(rows) * heads * attn::head_dim);
  CUDA_CHECK(cudaMemcpy(got.data(), dout.ptr, got.size() * 2, cudaMemcpyDeviceToHost));
  return compare_oracle(oracle, got, heads, q_rows);
}

void run_spark_case(attn::Path path, int heads, int rows, int video_tokens, float topk,
                    const std::vector<__nv_bfloat16>& hq, const std::vector<__nv_bfloat16>& hk,
                    const std::vector<__nv_bfloat16>& hv, std::vector<std::uint16_t>& out) {
  DeviceBuf<__nv_bfloat16> dq(hq), dk(hk), dv(hv), dout(std::size_t(rows) * heads * attn::head_dim);
  std::vector<std::int32_t> perm(std::size_t(heads) * video_tokens);
  for (int h = 0; h < heads; ++h)
    for (int t = 0; t < video_tokens; ++t) perm[std::size_t(h) * video_tokens + t] = t;
  DeviceBuf<std::int32_t> dperm(perm);
  DeviceBuf<char> ws(attn::spark_bytes(rows, heads));
  attn::Source src{.q = dq.ptr,
                   .k = dk.ptr,
                   .v = dv.ptr,
                   .row_stride = 1LL * heads * attn::head_dim,
                   .head_stride = attn::head_dim,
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
  out.resize(std::size_t(rows) * heads * attn::head_dim);
  CUDA_CHECK(cudaMemcpy(out.data(), dout.ptr, out.size() * 2, cudaMemcpyDeviceToHost));
}

}  // namespace

int main() {
  return test_gpu::run("kernels_attn_quad_overflow", [] {
    const gpu::Facts facts = gpu::read(0);
    if (!gpu::supported(attn::Path::mma_fp8, facts)) {
      throw check::Skip{"FP8 attention requires sm_89+ (current cc " + std::to_string(facts.cc) + ")"};
    }

    int failed = 0;
    constexpr double k_rel_bar = 2.5e-2;
    constexpr double k_max_bar = 6.0e-2;

    {
      constexpr int heads = 4, rows = 1024;
      std::vector<__nv_bfloat16> hq, hk, hv;
      make_asymmetric_quad_qkv(heads, rows, false, hq, hk, hv);
      std::vector<int> q_rows(64);
      for (int i = 0; i < 64; ++i) q_rows[i] = i * 16;
      const auto oracle = cpu_oracle(heads, rows, false, hq, hk, hv, q_rows);
      const ErrStats st = run_dense_case(attn::Path::mma_fp8, facts, heads, rows, hq, hk, hv, q_rows, oracle);
      std::printf("dense_fp8_quad_asym (rows=%d): rel L2 %.4e (bar %.2e), max abs %.4e (bar %.2e)\n", rows, st.rel_l2,
                  k_rel_bar, st.max_abs, k_max_bar);
      if (!(st.rel_l2 <= k_rel_bar && st.max_abs <= k_max_bar)) ++failed;

      if (gpu::supported(attn::Path::mma_fp4, facts)) {
        const ErrStats st4 = run_dense_case(attn::Path::mma_fp4, facts, heads, rows, hq, hk, hv, q_rows, oracle);
        std::printf("dense_fp4_quad_asym (rows=%d): rel L2 %.4e (bar %.2e), max abs %.4e (bar %.2e)\n", rows,
                    st4.rel_l2, 4.0e-2, st4.max_abs, 1.0e-1);
        if (!(st4.rel_l2 <= 4.0e-2 && st4.max_abs <= 1.0e-1)) ++failed;
      }
    }

    {
      constexpr int heads = 2, rows = 24576;
      std::vector<__nv_bfloat16> hq, hk, hv;
      make_long_seq_qkv(heads, rows, hq, hk, hv);
      std::vector<int> q_rows(16);
      for (int i = 0; i < 16; ++i) q_rows[i] = (i * rows) / 16;
      const auto oracle = cpu_oracle(heads, rows, false, hq, hk, hv, q_rows);
      const ErrStats st = run_dense_case(attn::Path::mma_fp8, facts, heads, rows, hq, hk, hv, q_rows, oracle);
      std::printf("dense_fp8_long_seq (rows=%d): rel L2 %.4e (bar %.2e), max abs %.4e (bar %.2e)\n", rows, st.rel_l2,
                  k_rel_bar, st.max_abs, k_max_bar);
      if (!(st.rel_l2 <= k_rel_bar && st.max_abs <= k_max_bar)) ++failed;
    }

    {
      constexpr int heads = 4, rows = 1024, video_tokens = 896;
      constexpr float topk = 0.9f;
      std::vector<__nv_bfloat16> hq, hk, hv;
      make_asymmetric_quad_qkv(heads, rows, true, hq, hk, hv);
      std::vector<int> suffix_rows(32);
      for (int i = 0; i < 32; ++i) suffix_rows[i] = video_tokens + i * 4;
      const auto oracle = cpu_oracle(heads, rows, true, hq, hk, hv, suffix_rows);

      std::vector<std::uint16_t> out_fp8, out_int8;
      run_spark_case(attn::Path::mma_fp8, heads, rows, video_tokens, topk, hq, hk, hv, out_fp8);
      run_spark_case(attn::Path::mma_int8, heads, rows, video_tokens, topk, hq, hk, hv, out_int8);

      const ErrStats st_oracle = compare_oracle(oracle, out_fp8, heads, suffix_rows);
      const ErrStats st_int8 = compare_bf16(out_int8, out_fp8);
      std::printf("spark_fp8_quad_asym (rows=%d): suffix_vs_oracle rel L2 %.4e max abs %.4e | all_vs_int8 rel L2 %.4e max abs %.4e\n",
                  rows, st_oracle.rel_l2, st_oracle.max_abs, st_int8.rel_l2, st_int8.max_abs);
      if (!(st_oracle.rel_l2 <= k_rel_bar && st_oracle.max_abs <= k_max_bar && st_int8.rel_l2 <= k_rel_bar &&
            st_int8.max_abs <= k_max_bar))
        ++failed;

      if (gpu::supported(attn::Path::mma_fp4, facts)) {
        std::vector<std::uint16_t> out_fp4;
        run_spark_case(attn::Path::mma_fp4, heads, rows, video_tokens, topk, hq, hk, hv, out_fp4);
        const ErrStats st4 = compare_oracle(oracle, out_fp4, heads, suffix_rows);
        std::printf("spark_fp4_quad_asym (rows=%d): suffix_vs_oracle rel L2 %.4e max abs %.4e\n", rows, st4.rel_l2,
                    st4.max_abs);
        if (!(st4.rel_l2 <= 4.0e-2 && st4.max_abs <= 1.0e-1)) ++failed;
      }
    }

    require(failed == 0, std::to_string(failed) + " failing quad-overflow attention case(s)");
  });
}
