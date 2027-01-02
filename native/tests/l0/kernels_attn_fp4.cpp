#include "common/test_support.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "common/gpu_support.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

using namespace tela;
using check::require;

struct Rng {
  std::uint64_t s = 0x9E3779B97F4A7C15ull;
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

void make_realistic_qkv_gqa(int heads, int kv_heads, int rows, std::vector<__nv_bfloat16>& q,
                            std::vector<__nv_bfloat16>& k, std::vector<__nv_bfloat16>& v, Rng& rng) {
  q.resize(std::size_t(heads) * rows * attn::head_dim);
  k.resize(std::size_t(kv_heads) * rows * attn::head_dim);
  v.resize(std::size_t(kv_heads) * rows * attn::head_dim);
  for (int kh = 0; kh < kv_heads; ++kh) {
    float k_bias[attn::head_dim], v_bias[attn::head_dim], ch_gain[attn::head_dim];
    for (int d = 0; d < attn::head_dim; ++d) {
      k_bias[d] = (d % 17 == 0) ? (3.5f * rng.gauss()) : (0.6f * rng.gauss());
      v_bias[d] = (d % 13 == 0) ? (2.5f * rng.gauss()) : (0.4f * rng.gauss());
      ch_gain[d] = (d % 29 == 0) ? 3.0f : 1.0f;
    }
    for (int r = 0; r < rows; ++r) {
      const float cluster = float((r / 32) % 8) * 0.25f;
      for (int d = 0; d < attn::head_dim; ++d) {
        const std::size_t kv_idx = (std::size_t(kh) * rows + r) * attn::head_dim + d;
        const float kv = (rng.gauss() + ((d < 16) ? cluster : 0.f)) * ch_gain[d] * 1.1f + k_bias[d];
        const float vv = rng.gauss() * (d % 19 == 0 ? 2.2f : 0.8f) + v_bias[d];
        k[kv_idx] = __float2bfloat16(kv);
        v[kv_idx] = __float2bfloat16(vv);
      }
    }
    const int group = heads / kv_heads;
    for (int g = 0; g < group; ++g) {
      const int h = kh * group + g;
      for (int r = 0; r < rows; ++r) {
        const float cluster = float((r / 32) % 8) * 0.25f;
        for (int d = 0; d < attn::head_dim; ++d) {
          const std::size_t q_idx = (std::size_t(h) * rows + r) * attn::head_dim + d;
          const float qv = (rng.gauss() + ((d < 16) ? cluster : 0.f)) * ch_gain[d] * 1.1f;
          q[q_idx] = __float2bfloat16(qv);
        }
      }
    }
  }
}

void make_realistic_qkv(int heads, int rows, std::vector<__nv_bfloat16>& q, std::vector<__nv_bfloat16>& k,
                        std::vector<__nv_bfloat16>& v, Rng& rng) {
  make_realistic_qkv_gqa(heads, heads, rows, q, k, v, rng);
}

std::vector<__nv_bfloat16> to_row_major(const std::vector<__nv_bfloat16>& hmaj, int heads, int rows) {
  std::vector<__nv_bfloat16> rmaj(hmaj.size());
  for (int h = 0; h < heads; ++h)
    for (int r = 0; r < rows; ++r)
      std::memcpy(&rmaj[(std::size_t(r) * heads + h) * attn::head_dim],
                  &hmaj[(std::size_t(h) * rows + r) * attn::head_dim], attn::head_dim * sizeof(__nv_bfloat16));
  return rmaj;
}

std::vector<float> make_test_sinks(int heads, int rows) {
  std::vector<float> sinks(heads);
  const float lse_est = std::log(float(rows));
  for (int h = 0; h < heads; ++h) {
    // Span weak, active-near-LSE, and dominant sinks across the heads.
    sinks[h] = (h % 8 == 0) ? -12.0f : (lse_est - 2.0f + 0.12f * float(h % 24));
  }
  return sinks;
}

using test_gpu::DeviceBuf;

std::vector<double> cpu_oracle_rows(int heads, int kv_heads, int rows, const std::vector<__nv_bfloat16>& q,
                                    const std::vector<__nv_bfloat16>& k, const std::vector<__nv_bfloat16>& v,
                                    const std::vector<int>& q_rows, const std::vector<float>* sinks = nullptr) {
  const double scale = 1.0 / std::sqrt(double(attn::head_dim));
  const int group = heads / kv_heads;
  const int nq = int(q_rows.size());
  std::vector<double> out(std::size_t(heads) * nq * attn::head_dim, 0.0);
  std::vector<double> scores(rows);
  for (int h = 0; h < heads; ++h) {
    const int kvh = h / group;
    const double sink_logit = sinks ? double((*sinks)[h]) : -1e300;
    for (int qi = 0; qi < nq; ++qi) {
      const int qr = q_rows[qi];
      double mx = sinks ? sink_logit : -1e300;
      for (int kr = 0; kr < rows; ++kr) {
        double dot = 0.0;
        for (int d = 0; d < attn::head_dim; ++d) {
          const float qf = __bfloat162float(q[(std::size_t(h) * rows + qr) * attn::head_dim + d]);
          const float kf = __bfloat162float(k[(std::size_t(kvh) * rows + kr) * attn::head_dim + d]);
          dot += double(qf) * double(kf);
        }
        scores[kr] = dot * scale;
        mx = std::max(mx, scores[kr]);
      }
      double den = sinks ? std::exp(sink_logit - mx) : 0.0;
      for (int kr = 0; kr < rows; ++kr) {
        scores[kr] = std::exp(scores[kr] - mx);
        den += scores[kr];
      }
      for (int d = 0; d < attn::head_dim; ++d) {
        double acc = 0.0;
        for (int kr = 0; kr < rows; ++kr) {
          const float vf = __bfloat162float(v[(std::size_t(kvh) * rows + kr) * attn::head_dim + d]);
          acc += scores[kr] * double(vf);
        }
        out[(std::size_t(h) * nq + qi) * attn::head_dim + d] = acc / den;
      }
    }
  }
  return out;
}

test_gpu::Parity parity_vs_oracle_rows(const std::vector<double>& oracle, const std::vector<__nv_bfloat16>& got,
                                       int heads, const std::vector<int>& q_rows) {
  const int nq = int(q_rows.size());
  double diff = 0.0, norm = 0.0, got2 = 0.0, max_abs = 0.0;
  for (int h = 0; h < heads; ++h) {
    for (int qi = 0; qi < nq; ++qi) {
      const int qr = q_rows[qi];
      for (int d = 0; d < attn::head_dim; ++d) {
        const double w = oracle[(std::size_t(h) * nq + qi) * attn::head_dim + d];
        const double g = check::scalar_f64(got[(std::size_t(qr) * heads + h) * attn::head_dim + d]);
        require(std::isfinite(g), "non-finite output element in fp4 attention");
        const double e = g - w;
        diff += e * e;
        norm += w * w;
        got2 += g * g;
        max_abs = std::max(max_abs, std::fabs(e));
      }
    }
  }
  return {max_abs, std::sqrt(diff / std::max(norm, 1e-30)), std::sqrt(got2 / std::max(norm, 1e-30))};
}

void test_dense_accuracy(const gpu::Facts& facts, int heads, int rows) {
  Rng rng;
  std::vector<__nv_bfloat16> hq, hk, hv;
  make_realistic_qkv(heads, rows, hq, hk, hv, rng);
  const int check_rows = std::min(rows, 128);
  std::vector<int> q_rows(check_rows);
  for (int qi = 0; qi < check_rows; ++qi) q_rows[qi] = (qi * rows) / check_rows;
  const std::vector<double> oracle = cpu_oracle_rows(heads, heads, rows, hq, hk, hv, q_rows);

  const DeviceBuf<__nv_bfloat16> dq(hq), dk(hk), dv(hv);
  std::vector<std::int32_t> horder(std::size_t(heads) * rows);
  for (int h = 0; h < heads; ++h)
    for (int r = 0; r < rows; ++r) horder[std::size_t(h) * rows + r] = r;
  const DeviceBuf<std::int32_t> dorder(horder);

  const std::size_t ws_bytes = std::max(attn::dense_bytes(attn::Path::mma_fp8, rows, heads),
                                        attn::dense_bytes(attn::Path::mma_fp4, rows, heads));
  DeviceBuf<char> dws(ws_bytes);
  DeviceBuf<__nv_bfloat16> dout(hq.size());
  const attn::Source src{.q = dq.ptr,
                         .k = dk.ptr,
                         .v = dv.ptr,
                         .row_stride = attn::head_dim,
                         .head_stride = 1LL * rows * attn::head_dim,
                         .input = attn::Input::normed,
                         .queries = rows};
  const attn::Device dev{facts.sms, facts.smem_per_sm, facts.l2};

  std::vector<__nv_bfloat16> out_fp8, out_hyb, out_full;
  {
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp8, dws.ptr, rows, heads);
    attn::prepare_dense(attn::Path::mma_fp8, src, dorder.ptr, rows, heads, ops, nullptr);
    attn::run_dense(attn::Path::mma_fp8, src, dorder.ptr, rows, heads, ops, attn::pick_shape(attn::Path::mma_fp8, dev),
                    dout.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    out_fp8 = dout.download();
  }
  {
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dws.ptr, rows, heads);
    attn::prepare_dense_fp4_120a(src, dorder.ptr, rows, heads, ops, attn::Fp4PvMode::fp8, nullptr);
    attn::run_dense_fp4_120a(src, dorder.ptr, rows, heads, ops, attn::pick_fp4_shape_120a(dev, attn::Fp4PvMode::fp8),
                             attn::Fp4PvMode::fp8, dout.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    out_hyb = dout.download();
  }
  {
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dws.ptr, rows, heads);
    attn::prepare_dense_fp4_120a(src, dorder.ptr, rows, heads, ops, attn::Fp4PvMode::fp4, nullptr);
    attn::run_dense_fp4_120a(src, dorder.ptr, rows, heads, ops, attn::Shape{12, 3}, attn::Fp4PvMode::fp4, dout.ptr,
                             nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    out_full = dout.download();
    for (attn::Shape s : std::vector<attn::Shape>{{4, 3}, {8, 3}, {8, 4}}) {
      attn::run_dense_fp4_120a(src, dorder.ptr, rows, heads, ops, s, attn::Fp4PvMode::fp4, dout.ptr, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto out_alt = dout.download();
      require(test_gpu::count_diff_bytes(out_alt.data(), out_full.data(), out_full.size() * 2) == 0,
              "fp4 dense full shape determinism mismatch");
    }
  }

  const auto p_fp8 = parity_vs_oracle_rows(oracle, out_fp8, heads, q_rows);
  const auto p_hyb = parity_vs_oracle_rows(oracle, out_hyb, heads, q_rows);
  const auto p_full = parity_vs_oracle_rows(oracle, out_full, heads, q_rows);
  const auto hyb_vs_fp8 = test_gpu::compare_parity(out_hyb.data(), out_fp8.data(), out_fp8.size(), true);
  const auto full_vs_fp8 = test_gpu::compare_parity(out_full.data(), out_fp8.data(), out_fp8.size(), true);
  std::printf(
      "dense accuracy (heads=%d rows=%d): fp8=%.4f | fp4_hyb=%.4f (rms=%.4f, vs_fp8=%.4f) | "
      "fp4_full=%.4f (rms=%.4f, vs_fp8=%.4f)\n",
      heads, rows, p_fp8.rel_l2, p_hyb.rel_l2, p_hyb.rms_ratio, hyb_vs_fp8.rel_l2, p_full.rel_l2, p_full.rms_ratio,
      full_vs_fp8.rel_l2);
  require(p_hyb.rel_l2 < 0.08 && p_hyb.rms_ratio >= 0.95 && p_hyb.rms_ratio <= 1.05,
          "fp4 hybrid dense rel_l2/rms_ratio vs FP64 oracle failed");
  require(p_full.rel_l2 < 0.09 && p_full.rms_ratio >= 0.95 && p_full.rms_ratio <= 1.05,
          "fp4 full dense rel_l2/rms_ratio vs FP64 oracle failed");
}

void test_spark_accuracy(int heads, int rows, int video_tokens) {
  Rng rng;
  std::vector<__nv_bfloat16> hq, hk, hv;
  make_realistic_qkv(heads, rows, hq, hk, hv, rng);
  const auto rq = to_row_major(hq, heads, rows);
  const auto rk = to_row_major(hk, heads, rows);
  const auto rv = to_row_major(hv, heads, rows);

  const DeviceBuf<__nv_bfloat16> dq(rq), dk(rk), dv(rv);
  std::vector<std::int32_t> hperm(std::size_t(heads) * video_tokens);
  for (int h = 0; h < heads; ++h)
    for (int i = 0; i < video_tokens; ++i) hperm[std::size_t(h) * video_tokens + i] = i;
  const DeviceBuf<std::int32_t> dperm(hperm);
  DeviceBuf<char> dws(attn::spark_bytes(rows, heads));
  DeviceBuf<__nv_bfloat16> dout(rq.size());

  const attn::Source src{.q = dq.ptr,
                         .k = dk.ptr,
                         .v = dv.ptr,
                         .row_stride = 1LL * heads * attn::head_dim,
                         .head_stride = attn::head_dim,
                         .input = attn::Input::normed,
                         .queries = rows};
  const attn::SparkArgs sa{.rows = rows,
                           .heads = heads,
                           .video_tokens = video_tokens,
                           .topk = 0.2f,
                           .query_permutation = dperm.ptr,
                           .key_permutation = dperm.ptr};
  const attn::spark::Dims dims = attn::spark::make_dims(rows, rows, heads, video_tokens, 0.2f);
  const attn::spark::Buffers bufs = attn::spark::carve(dws.ptr, dims);

  attn::spark::run_spark_ordered(src, sa, nullptr, dws.ptr, dout.ptr, attn::Path::mma_fp8, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out_fp8 = dout.download();

  attn::spark::run_spark_fp4_120a(src, dims, dperm.ptr, dperm.ptr, nullptr, bufs, dout.ptr, attn::Fp4PvMode::fp8,
                                  nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out_hyb = dout.download();

  attn::spark::run_spark_fp4_120a(src, dims, dperm.ptr, dperm.ptr, nullptr, bufs, dout.ptr, attn::Fp4PvMode::fp4,
                                  nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out_full = dout.download();

  std::vector<int> suffix_rows;
  for (int r = video_tokens; r < rows; r += 4) suffix_rows.push_back(r);
  const auto suffix_oracle = cpu_oracle_rows(heads, heads, rows, hq, hk, hv, suffix_rows);
  const auto p_hyb_orc = parity_vs_oracle_rows(suffix_oracle, out_hyb, heads, suffix_rows);
  const auto p_full_orc = parity_vs_oracle_rows(suffix_oracle, out_full, heads, suffix_rows);

  const auto hyb_vs_fp8 = test_gpu::compare_parity(out_hyb.data(), out_fp8.data(), out_fp8.size(), true);
  const auto full_vs_fp8 = test_gpu::compare_parity(out_full.data(), out_fp8.data(), out_fp8.size(), true);
  std::printf(
      "spark accuracy (heads=%d rows=%d vt=%d): hyb_orc=%.4f (vs_fp8=%.4f) | full_orc=%.4f (vs_fp8=%.4f)\n",
      heads, rows, video_tokens, p_hyb_orc.rel_l2, hyb_vs_fp8.rel_l2, p_full_orc.rel_l2, full_vs_fp8.rel_l2);
  require(p_hyb_orc.rel_l2 < 0.08 && p_hyb_orc.rms_ratio >= 0.95 && p_hyb_orc.rms_ratio <= 1.05,
          "fp4 hybrid spark suffix FP64 oracle failed");
  require(p_full_orc.rel_l2 < 0.09 && p_full_orc.rms_ratio >= 0.95 && p_full_orc.rms_ratio <= 1.05,
          "fp4 full spark suffix FP64 oracle failed");
  require(hyb_vs_fp8.rel_l2 < 0.08, "fp4 hybrid spark rel_l2 vs fp8 too high");
  require(full_vs_fp8.rel_l2 < 0.11, "fp4 full spark rel_l2 vs fp8 too high");
}

void test_dense_gqa_sinks_accuracy(const gpu::Facts& facts, int heads, int kv_heads, int rows) {
  Rng rng;
  std::vector<__nv_bfloat16> hq, hk, hv;
  make_realistic_qkv_gqa(heads, kv_heads, rows, hq, hk, hv, rng);
  const std::vector<float> hsinks = make_test_sinks(heads, rows);
  const int check_rows = std::min(rows, 64);
  std::vector<int> q_rows(check_rows);
  for (int qi = 0; qi < check_rows; ++qi) q_rows[qi] = (qi * rows) / check_rows;
  const std::vector<double> oracle = cpu_oracle_rows(heads, kv_heads, rows, hq, hk, hv, q_rows, &hsinks);

  const auto rq = to_row_major(hq, heads, rows);
  const auto rk = to_row_major(hk, kv_heads, rows);
  const auto rv = to_row_major(hv, kv_heads, rows);

  const DeviceBuf<__nv_bfloat16> dq(rq), dk(rk), dv(rv);
  const DeviceBuf<float> dsinks(hsinks);
  const std::size_t ws_bytes = std::max(attn::workspace_bytes(attn::Path::mma_fp8, rows, heads, rows, kv_heads),
                                        attn::workspace_bytes(attn::Path::mma_fp4, rows, heads, rows, kv_heads));
  DeviceBuf<char> dws(ws_bytes);
  DeviceBuf<__nv_bfloat16> dout(rq.size());
  const attn::Source src{.q = dq.ptr,
                         .k = dk.ptr,
                         .v = dv.ptr,
                         .row_stride = 1LL * heads * attn::head_dim,
                         .head_stride = attn::head_dim,
                         .input = attn::Input::normed,
                         .queries = rows,
                         .kv_row_stride = 1LL * kv_heads * attn::head_dim};
  const attn::Device dev = gpu::device(facts);

  std::vector<__nv_bfloat16> out_fp8, out_hyb, out_full, out_attend;
  {
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp8, dws.ptr, rows, kv_heads);
    attn::prepare_dense(attn::Path::mma_fp8, src, nullptr, rows, kv_heads, ops, nullptr, false);
    attn::run_dense(attn::Path::mma_fp8, src, nullptr, rows, heads, ops, attn::pick_shape(attn::Path::mma_fp8, dev),
                    dout.ptr, nullptr, 0, rows, kv_heads, dsinks.ptr, false);
    CUDA_CHECK(cudaDeviceSynchronize());
    out_fp8 = dout.download();
  }
  {
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dws.ptr, rows, kv_heads);
    attn::prepare_dense_fp4_120a(src, nullptr, rows, kv_heads, ops, attn::Fp4PvMode::fp8, nullptr, false);
    attn::run_dense_fp4_120a(src, nullptr, rows, heads, ops, attn::pick_fp4_shape_120a(dev, attn::Fp4PvMode::fp8),
                             attn::Fp4PvMode::fp8, dout.ptr, nullptr, 0, rows, false, kv_heads, dsinks.ptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    out_hyb = dout.download();
  }
  {
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dws.ptr, rows, kv_heads);
    attn::prepare_dense_fp4_120a(src, nullptr, rows, kv_heads, ops, attn::Fp4PvMode::fp4, nullptr, false);
    attn::run_dense_fp4_120a(src, nullptr, rows, heads, ops, attn::Shape{12, 3}, attn::Fp4PvMode::fp4, dout.ptr,
                             nullptr, 0, rows, false, kv_heads, dsinks.ptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    out_full = dout.download();
    for (attn::Shape s : std::vector<attn::Shape>{{4, 3}, {8, 3}, {8, 4}}) {
      attn::run_dense_fp4_120a(src, nullptr, rows, heads, ops, s, attn::Fp4PvMode::fp4, dout.ptr, nullptr, 0, rows,
                               false, kv_heads, dsinks.ptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto out_alt = dout.download();
      require(test_gpu::count_diff_bytes(out_alt.data(), out_full.data(), out_full.size() * 2) == 0,
              "fp4 dense GQA+sinks shape determinism mismatch");
    }
    const std::string err_cv = check::error_of([&] {
      attn::run_dense_fp4_120a(src, nullptr, rows, heads, ops, attn::Shape{12, 3}, attn::Fp4PvMode::fp4, dout.ptr,
                               nullptr, 0, rows, true, kv_heads, dsinks.ptr);
    });
    require(err_cv.find("center_v") != std::string::npos,
            "run_dense_fp4_120a must reject center_v=true with sinks != nullptr fail-closed");
  }
  {
    attn::Args args{};
    args.rows = rows;
    args.heads = heads;
    args.device = dev;
    args.path = attn::Path::mma_fp4;
    args.workspace = dws.ptr;
    args.workspace_bytes = ws_bytes;
    args.out = dout.ptr;
    args.q = dq.ptr;
    args.k = dk.ptr;
    args.v = dv.ptr;
    args.kv_rows = rows;
    args.kv_heads = kv_heads;
    args.sinks = dsinks.ptr;
    args.center_v = false;
    attn::attend(args, attn::Plan{.keys = attn::Keys::all, .rows = {.active_rows = rows}}, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    out_attend = dout.download();
    require(test_gpu::count_diff_bytes(out_attend.data(), out_full.data(), out_full.size() * 2) == 0,
            "fp4 dense attend() dispatch mismatch vs run_dense_fp4_120a");
  }

  const auto p_fp8 = parity_vs_oracle_rows(oracle, out_fp8, heads, q_rows);
  const auto p_hyb = parity_vs_oracle_rows(oracle, out_hyb, heads, q_rows);
  const auto p_full = parity_vs_oracle_rows(oracle, out_full, heads, q_rows);
  const auto hyb_vs_fp8 = test_gpu::compare_parity(out_hyb.data(), out_fp8.data(), out_fp8.size(), true);
  const auto full_vs_fp8 = test_gpu::compare_parity(out_full.data(), out_fp8.data(), out_fp8.size(), true);
  std::printf(
      "dense GQA+sinks (H=%d:%d rows=%d): fp8=%.4f | fp4_hyb=%.4f (rms=%.4f, vs_fp8=%.4f) | "
      "fp4_full=%.4f (rms=%.4f, vs_fp8=%.4f)\n",
      heads, kv_heads, rows, p_fp8.rel_l2, p_hyb.rel_l2, p_hyb.rms_ratio, hyb_vs_fp8.rel_l2, p_full.rel_l2,
      p_full.rms_ratio, full_vs_fp8.rel_l2);
  require(p_hyb.rel_l2 < 0.08 && p_hyb.rms_ratio >= 0.95 && p_hyb.rms_ratio <= 1.05,
          "fp4 hybrid dense GQA+sinks rel_l2/rms_ratio vs FP64 oracle failed");
  require(p_full.rel_l2 < 0.09 && p_full.rms_ratio >= 0.95 && p_full.rms_ratio <= 1.05,
          "fp4 full dense GQA+sinks rel_l2/rms_ratio vs FP64 oracle failed");
}

void test_spark_gqa_sinks_accuracy(int heads, int kv_heads, int rows, int video_tokens) {
  Rng rng;
  std::vector<__nv_bfloat16> hq, hk, hv;
  make_realistic_qkv_gqa(heads, kv_heads, rows, hq, hk, hv, rng);
  const std::vector<float> hsinks = make_test_sinks(heads, rows);
  const auto rq = to_row_major(hq, heads, rows);
  const auto rk = to_row_major(hk, kv_heads, rows);
  const auto rv = to_row_major(hv, kv_heads, rows);

  const DeviceBuf<__nv_bfloat16> dq(rq), dk(rk), dv(rv);
  const DeviceBuf<float> dsinks(hsinks);
  std::vector<std::int32_t> hqperm(std::size_t(heads) * video_tokens);
  for (int h = 0; h < heads; ++h)
    for (int i = 0; i < video_tokens; ++i) hqperm[std::size_t(h) * video_tokens + i] = i;
  std::vector<std::int32_t> hkperm(std::size_t(kv_heads) * video_tokens);
  for (int kh = 0; kh < kv_heads; ++kh)
    for (int i = 0; i < video_tokens; ++i) hkperm[std::size_t(kh) * video_tokens + i] = i;
  const DeviceBuf<std::int32_t> dqperm(hqperm), dkperm(hkperm);
  DeviceBuf<char> dws(attn::spark_bytes(rows, heads, kv_heads));
  DeviceBuf<__nv_bfloat16> dout(rq.size());

  const attn::Source src{.q = dq.ptr,
                         .k = dk.ptr,
                         .v = dv.ptr,
                         .row_stride = 1LL * heads * attn::head_dim,
                         .head_stride = attn::head_dim,
                         .input = attn::Input::normed,
                         .queries = rows,
                         .kv_row_stride = 1LL * kv_heads * attn::head_dim};
  const attn::SparkArgs sa{.rows = rows,
                           .heads = heads,
                           .video_tokens = video_tokens,
                           .topk = 0.25f,
                           .query_permutation = dqperm.ptr,
                           .key_permutation = dkperm.ptr,
                           .kv_heads = kv_heads,
                           .sinks = dsinks.ptr};
  const attn::spark::Dims dims = attn::spark::make_dims(rows, rows, heads, video_tokens, 0.25f, kv_heads);
  const attn::spark::Buffers bufs = attn::spark::carve(dws.ptr, dims);

  attn::spark::run_spark_ordered(src, sa, nullptr, dws.ptr, dout.ptr, attn::Path::mma_fp8, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out_fp8 = dout.download();

  attn::spark::run_spark_fp4_120a(src, dims, dqperm.ptr, dkperm.ptr, nullptr, bufs, dout.ptr, attn::Fp4PvMode::fp8,
                                  nullptr, 0, dsinks.ptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out_hyb = dout.download();

  attn::spark::run_spark_fp4_120a(src, dims, dqperm.ptr, dkperm.ptr, nullptr, bufs, dout.ptr, attn::Fp4PvMode::fp4,
                                  nullptr, 0, dsinks.ptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out_full = dout.download();

  attn::spark::run_spark_ordered(src, sa, nullptr, dws.ptr, dout.ptr, attn::Path::mma_fp4, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto out_ordered = dout.download();
  require(test_gpu::count_diff_bytes(out_ordered.data(), out_full.data(), out_full.size() * 2) == 0,
          "spark run_spark_ordered(mma_fp4) GQA+sinks mismatch vs run_spark_fp4_120a");

  std::vector<int> suffix_rows;
  for (int r = video_tokens; r < rows; r += 4) suffix_rows.push_back(r);
  const auto suffix_oracle = cpu_oracle_rows(heads, kv_heads, rows, hq, hk, hv, suffix_rows, &hsinks);
  const auto p_hyb_orc = parity_vs_oracle_rows(suffix_oracle, out_hyb, heads, suffix_rows);
  const auto p_full_orc = parity_vs_oracle_rows(suffix_oracle, out_full, heads, suffix_rows);

  const auto hyb_vs_fp8 = test_gpu::compare_parity(out_hyb.data(), out_fp8.data(), out_fp8.size(), true);
  const auto full_vs_fp8 = test_gpu::compare_parity(out_full.data(), out_fp8.data(), out_fp8.size(), true);
  std::printf(
      "spark GQA+sinks (H=%d:%d rows=%d vt=%d): hyb_orc=%.4f (vs_fp8=%.4f) | full_orc=%.4f (vs_fp8=%.4f)\n",
      heads, kv_heads, rows, video_tokens, p_hyb_orc.rel_l2, hyb_vs_fp8.rel_l2, p_full_orc.rel_l2, full_vs_fp8.rel_l2);
  require(p_hyb_orc.rel_l2 < 0.08 && p_hyb_orc.rms_ratio >= 0.95 && p_hyb_orc.rms_ratio <= 1.05,
          "fp4 hybrid spark GQA+sinks suffix FP64 oracle failed");
  require(p_full_orc.rel_l2 < 0.09 && p_full_orc.rms_ratio >= 0.95 && p_full_orc.rms_ratio <= 1.05,
          "fp4 full spark GQA+sinks suffix FP64 oracle failed");
  require(hyb_vs_fp8.rel_l2 < 0.08, "fp4 hybrid spark GQA+sinks rel_l2 vs fp8 too high");
  require(full_vs_fp8.rel_l2 < 0.11, "fp4 full spark GQA+sinks rel_l2 vs fp8 too high");
}

bool expect_supported(const gpu::Facts& facts) {
  return gpu::supported(attn::Path::mma_fp4, facts);
}

void test_dense_short_and_tail_rows(const gpu::Facts& facts) {
  constexpr int heads = 4;
  const attn::Device dev = gpu::device(facts);
  for (int rows : {1, 16, 40, 64, 65}) {
    Rng rng;
    std::vector<__nv_bfloat16> hq, hk, hv;
    make_realistic_qkv(heads, rows, hq, hk, hv, rng);
    const std::vector<__nv_bfloat16> rq = to_row_major(hq, heads, rows);
    const std::vector<__nv_bfloat16> rk = to_row_major(hk, heads, rows);
    const std::vector<__nv_bfloat16> rv = to_row_major(hv, heads, rows);
    std::vector<int> q_rows(rows);
    std::iota(q_rows.begin(), q_rows.end(), 0);
    const auto oracle = cpu_oracle_rows(heads, heads, rows, hq, hk, hv, q_rows);
    const DeviceBuf<__nv_bfloat16> dq(rq), dk(rk), dv(rv);
    const std::size_t ws_bytes = attn::dense_bytes(attn::Path::mma_fp4, rows, heads);
    DeviceBuf<char> dws(ws_bytes);
    DeviceBuf<__nv_bfloat16> dout(rq.size());
    const attn::Source src{.q = dq.ptr,
                           .k = dk.ptr,
                           .v = dv.ptr,
                           .row_stride = 1LL * heads * attn::head_dim,
                           .head_stride = attn::head_dim,
                           .input = attn::Input::normed,
                           .queries = rows,
                           .kv_row_stride = 1LL * heads * attn::head_dim};
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dws.ptr, rows, heads);
    attn::prepare_dense_fp4_120a(src, nullptr, rows, heads, ops, attn::Fp4PvMode::fp4, nullptr, true);
    attn::run_dense_fp4_120a(src, nullptr, rows, heads, ops, attn::pick_fp4_shape_120a(dev, attn::Fp4PvMode::fp4),
                             attn::Fp4PvMode::fp4, dout.ptr, nullptr, 0, rows, true, heads, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto p_full = parity_vs_oracle_rows(oracle, dout.download(), heads, q_rows);
    std::printf("  dense short/tail rows=%d: rel_l2=%.4f rms=%.4f\n", rows, p_full.rel_l2, p_full.rms_ratio);
    require(p_full.rel_l2 < 0.14 && p_full.rms_ratio >= 0.90 && p_full.rms_ratio <= 1.10,
            "fp4 full dense short/tail rows failed");
  }
  std::printf("dense short/tail rows (1,16,40,64,65): ok\n");
}

void test_dense_sink_calibration_sweep(const gpu::Facts& facts) {
  constexpr int heads = 8;
  constexpr int rows = 512;
  const attn::Device dev = gpu::device(facts);
  for (float q_scale : {1.0f, 0.5f, 0.25f}) {
    Rng rng;
    std::vector<__nv_bfloat16> hq, hk, hv;
    make_realistic_qkv(heads, rows, hq, hk, hv, rng);
    for (auto& x : hq) x = __float2bfloat16(__bfloat162float(x) * q_scale);
    const std::vector<__nv_bfloat16> rq = to_row_major(hq, heads, rows);
    const std::vector<__nv_bfloat16> rk = to_row_major(hk, heads, rows);
    const std::vector<__nv_bfloat16> rv = to_row_major(hv, heads, rows);
    const float lse_est = std::log(float(rows));
    const float offsets[4] = {-2.0f, 0.0f, 3.0f, 20.0f};
    std::vector<float> hsinks(heads);
    for (int h = 0; h < heads; ++h) hsinks[h] = lse_est + offsets[h % 4];
    std::vector<int> q_rows;
    for (int r = 0; r < rows; r += 8) q_rows.push_back(r);
    const auto oracle = cpu_oracle_rows(heads, heads, rows, hq, hk, hv, q_rows, &hsinks);
    const DeviceBuf<__nv_bfloat16> dq(rq), dk(rk), dv(rv);
    const DeviceBuf<float> dsinks(hsinks);
    const std::size_t ws_bytes = attn::dense_bytes(attn::Path::mma_fp4, rows, heads);
    DeviceBuf<char> dws(ws_bytes);
    DeviceBuf<__nv_bfloat16> dout(rq.size());
    const attn::Source src{.q = dq.ptr,
                           .k = dk.ptr,
                           .v = dv.ptr,
                           .row_stride = 1LL * heads * attn::head_dim,
                           .head_stride = attn::head_dim,
                           .input = attn::Input::normed,
                           .queries = rows,
                           .kv_row_stride = 1LL * heads * attn::head_dim};
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dws.ptr, rows, heads);
    attn::prepare_dense_fp4_120a(src, nullptr, rows, heads, ops, attn::Fp4PvMode::fp4, nullptr, false);
    attn::run_dense_fp4_120a(src, nullptr, rows, heads, ops, attn::pick_fp4_shape_120a(dev, attn::Fp4PvMode::fp4),
                             attn::Fp4PvMode::fp4, dout.ptr, nullptr, 0, rows, false, heads, dsinks.ptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto p = parity_vs_oracle_rows(oracle, dout.download(), heads, q_rows);
    std::printf("dense sink sweep (q_scale=%.2f rows=%d): rel_l2=%.4f rms=%.4f\n", q_scale, rows, p.rel_l2,
                p.rms_ratio);
    require(p.rel_l2 < 0.12 && p.rms_ratio >= 0.88 && p.rms_ratio <= 1.12,
            "fp4 full dense sink calibration sweep failed");
  }
}

void test_dense_zero_q_and_zero_v(const gpu::Facts& facts) {
  constexpr int heads = 4;
  constexpr int rows = 256;
  const std::size_t elems = std::size_t(heads) * rows * attn::head_dim;
  const std::vector<__nv_bfloat16> zeros(elems, __float2bfloat16_rn(0.0f));
  const std::vector<__nv_bfloat16> threes(elems, __float2bfloat16_rn(3.0f));
  const attn::Device dev = gpu::device(facts);
  const std::size_t ws_bytes = attn::dense_bytes(attn::Path::mma_fp4, rows, heads);
  DeviceBuf<char> dws(ws_bytes);
  DeviceBuf<__nv_bfloat16> dout(elems);
  const DeviceBuf<__nv_bfloat16> dq0(zeros), dk0(zeros), dv0(zeros), dv3(threes);
  // Zero Q + constant V -> exact output must be 3.0 everywhere.
  {
    const attn::Source src{.q = dq0.ptr,
                           .k = dk0.ptr,
                           .v = dv3.ptr,
                           .row_stride = 1LL * heads * attn::head_dim,
                           .head_stride = attn::head_dim,
                           .input = attn::Input::normed,
                           .queries = rows,
                           .kv_row_stride = 1LL * heads * attn::head_dim};
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dws.ptr, rows, heads);
    attn::prepare_dense_fp4_120a(src, nullptr, rows, heads, ops, attn::Fp4PvMode::fp4, nullptr, true);
    attn::run_dense_fp4_120a(src, nullptr, rows, heads, ops, attn::pick_fp4_shape_120a(dev, attn::Fp4PvMode::fp4),
                             attn::Fp4PvMode::fp4, dout.ptr, nullptr, 0, rows, true, heads, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (const auto& v : dout.download()) {
      require(std::fabs(check::scalar_f64(v) - 3.0) < 0.05, "zero-Q constant-V mismatch");
    }
  }
  // Zero V -> exact output must be 0.0 everywhere.
  {
    const attn::Source src{.q = dq0.ptr,
                           .k = dk0.ptr,
                           .v = dv0.ptr,
                           .row_stride = 1LL * heads * attn::head_dim,
                           .head_stride = attn::head_dim,
                           .input = attn::Input::normed,
                           .queries = rows,
                           .kv_row_stride = 1LL * heads * attn::head_dim};
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dws.ptr, rows, heads);
    attn::prepare_dense_fp4_120a(src, nullptr, rows, heads, ops, attn::Fp4PvMode::fp4, nullptr, false);
    attn::run_dense_fp4_120a(src, nullptr, rows, heads, ops, attn::pick_fp4_shape_120a(dev, attn::Fp4PvMode::fp4),
                             attn::Fp4PvMode::fp4, dout.ptr, nullptr, 0, rows, false, heads, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (const auto& v : dout.download()) {
      require(std::fabs(check::scalar_f64(v)) < 1e-6, "zero-V output non-zero");
    }
  }
  std::printf("dense zero-Q/constant-V/zero-V: ok\n");
}

void test_unsupported_reject(const gpu::Facts& facts) {
  constexpr int heads = 4;
  constexpr int rows = 128;
  constexpr int video_tokens = 64;
  const std::size_t elems = std::size_t(heads) * rows * attn::head_dim;
  const std::vector<__nv_bfloat16> zeros(elems, __float2bfloat16_rn(0.0f));
  const test_gpu::DeviceBuf<__nv_bfloat16> dq(zeros), dk(zeros), dv(zeros);
  test_gpu::DeviceBuf<__nv_bfloat16> dout(elems);
  const auto ops_bytes = attn::dense_bytes(attn::Path::mma_fp4, rows, heads);
  test_gpu::DeviceBuf<std::uint8_t> dops(ops_bytes);
  const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dops.ptr, rows, heads);
  const attn::Source src{.q = dq.ptr,
                         .k = dk.ptr,
                         .v = dv.ptr,
                         .row_stride = 1LL * heads * attn::head_dim,
                         .head_stride = attn::head_dim,
                         .input = attn::Input::normed,
                         .queries = rows};
  const std::string err_prep = check::error_of([&] {
    attn::prepare_dense_fp4_120a(src, nullptr, rows, heads, ops, attn::Fp4PvMode::fp8, nullptr, true);
  });
  require(!err_prep.empty(), "prepare_dense_fp4_120a must throw on sm_" + std::to_string(facts.cc));

  const std::string err_dense = check::error_of([&] {
    attn::run_dense_fp4_120a(src, nullptr, rows, heads, ops, attn::Shape{8, 2}, attn::Fp4PvMode::fp8, dout.ptr, nullptr,
                             0, 0, true);
  });
  require(!err_dense.empty(), "run_dense_fp4_120a must throw on sm_" + std::to_string(facts.cc));

  const attn::spark::Dims dims = attn::spark::make_dims(rows, rows, heads, video_tokens, 0.2f);
  test_gpu::DeviceBuf<std::uint8_t> dws(attn::spark_bytes(rows, heads));
  const attn::spark::Buffers bufs = attn::spark::carve(dws.ptr, dims);
  std::vector<std::int32_t> perm(std::size_t(heads) * video_tokens);
  for (int h = 0; h < heads; ++h) {
    for (int i = 0; i < video_tokens; ++i) perm[std::size_t(h) * video_tokens + i] = i;
  }
  const test_gpu::DeviceBuf<std::int32_t> dperm(perm);
  const std::string err_spark = check::error_of([&] {
    attn::spark::run_spark_fp4_120a(src, dims, dperm.ptr, dperm.ptr, nullptr, bufs, dout.ptr, attn::Fp4PvMode::fp8,
                                    nullptr);
  });
  require(!err_spark.empty(), "run_spark_fp4_120a must throw on sm_" + std::to_string(facts.cc));
  std::printf("PASS kernels_attn_fp4: verified 3 fail-fast rejections on unsupported sm_%d\n", facts.cc);
}

}

int main() {
  return test_gpu::run("kernels_attn_fp4", [] {
    const gpu::Facts facts = gpu::read(0);
    if (!expect_supported(facts)) {
      test_unsupported_reject(facts);
      return;
    }
    test_dense_accuracy(facts, 8, 1024);
    test_dense_accuracy(facts, 8, 1053);
    test_dense_gqa_sinks_accuracy(facts, 64, 8, 1053);
    test_spark_accuracy(8, 2077, 1920);
    test_spark_gqa_sinks_accuracy(64, 8, 2077, 1920);
    test_dense_short_and_tail_rows(facts);
    test_dense_sink_calibration_sweep(facts);
    test_dense_zero_q_and_zero_v(facts);
  });
}
