#include "check.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

using namespace h3;
using check::require;

float bf16_to_f32(std::uint16_t bits) {
  const std::uint32_t u = std::uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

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

void make_realistic_qkv(int heads, int rows, std::vector<__nv_bfloat16>& q, std::vector<__nv_bfloat16>& k,
                        std::vector<__nv_bfloat16>& v, Rng& rng) {
  const std::size_t n = std::size_t(heads) * rows * attn::head_dim;
  q.resize(n);
  k.resize(n);
  v.resize(n);
  for (int h = 0; h < heads; ++h) {
    float k_bias[attn::head_dim], v_bias[attn::head_dim], ch_gain[attn::head_dim];
    for (int d = 0; d < attn::head_dim; ++d) {
      k_bias[d] = (d % 17 == 0) ? (3.5f * rng.gauss()) : (0.6f * rng.gauss());
      v_bias[d] = (d % 13 == 0) ? (2.5f * rng.gauss()) : (0.4f * rng.gauss());
      ch_gain[d] = (d % 29 == 0) ? 3.0f : 1.0f;
    }
    for (int r = 0; r < rows; ++r) {
      const float cluster = float((r / 32) % 8) * 0.25f;
      for (int d = 0; d < attn::head_dim; ++d) {
        const std::size_t idx = (std::size_t(h) * rows + r) * attn::head_dim + d;
        const float qv = (rng.gauss() + ((d < 16) ? cluster : 0.f)) * ch_gain[d] * 1.1f;
        const float kv = (rng.gauss() + ((d < 16) ? cluster : 0.f)) * ch_gain[d] * 1.1f + k_bias[d];
        const float vv = rng.gauss() * (d % 19 == 0 ? 2.2f : 0.8f) + v_bias[d];
        q[idx] = __float2bfloat16(qv);
        k[idx] = __float2bfloat16(kv);
        v[idx] = __float2bfloat16(vv);
      }
    }
  }
}

std::vector<double> cpu_oracle_dense(int heads, int rows, const std::vector<__nv_bfloat16>& q,
                                     const std::vector<__nv_bfloat16>& k, const std::vector<__nv_bfloat16>& v,
                                     int check_rows) {
  const double scale = 1.0 / std::sqrt(double(attn::head_dim));
  std::vector<double> out(std::size_t(heads) * check_rows * attn::head_dim, 0.0);
  std::vector<double> scores(rows);
  for (int h = 0; h < heads; ++h) {
    for (int qi = 0; qi < check_rows; ++qi) {
      const int qr = (qi * rows) / check_rows;
      double mx = -1e300;
      for (int kr = 0; kr < rows; ++kr) {
        double dot = 0.0;
        for (int d = 0; d < attn::head_dim; ++d) {
          const float qf = __bfloat162float(q[(std::size_t(h) * rows + qr) * attn::head_dim + d]);
          const float kf = __bfloat162float(k[(std::size_t(h) * rows + kr) * attn::head_dim + d]);
          dot += double(qf) * double(kf);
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
        for (int kr = 0; kr < rows; ++kr) {
          const float vf = __bfloat162float(v[(std::size_t(h) * rows + kr) * attn::head_dim + d]);
          acc += scores[kr] * double(vf);
        }
        out[(std::size_t(h) * check_rows + qi) * attn::head_dim + d] = acc / den;
      }
    }
  }
  return out;
}

double rel_l2_vs_oracle(const std::vector<double>& oracle, const std::vector<std::uint16_t>& got, int heads, int rows,
                        int check_rows) {
  double diff = 0.0, norm = 0.0;
  for (int h = 0; h < heads; ++h) {
    for (int qi = 0; qi < check_rows; ++qi) {
      const int qr = (qi * rows) / check_rows;
      for (int d = 0; d < attn::head_dim; ++d) {
        const double w = oracle[(std::size_t(h) * check_rows + qi) * attn::head_dim + d];
        const double g = double(bf16_to_f32(got[(std::size_t(qr) * heads + h) * attn::head_dim + d]));
        require(std::isfinite(g), "non-finite output element in dense attention");
        const double e = g - w;
        diff += e * e;
        norm += w * w;
      }
    }
  }
  return std::sqrt(diff / std::max(norm, 1e-30));
}

double rel_l2_bf16(const std::vector<std::uint16_t>& ref, const std::vector<std::uint16_t>& got) {
  double diff = 0.0, norm = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double r = double(bf16_to_f32(ref[i]));
    const double g = double(bf16_to_f32(got[i]));
    require(std::isfinite(g), "non-finite output element");
    const double e = g - r;
    diff += e * e;
    norm += r * r;
  }
  return std::sqrt(diff / std::max(norm, 1e-30));
}

template <class T>
T* dev_alloc(std::size_t count) {
  void* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
  return static_cast<T*>(p);
}

void test_dense_accuracy(const gpu::Facts& facts, int heads, int rows) {
  Rng rng;
  std::vector<__nv_bfloat16> hq, hk, hv;
  make_realistic_qkv(heads, rows, hq, hk, hv, rng);
  const int check_rows = std::min(rows, 128);
  const std::vector<double> oracle = cpu_oracle_dense(heads, rows, hq, hk, hv, check_rows);

  const std::size_t qkv_elems = hq.size();
  auto* dq = dev_alloc<__nv_bfloat16>(qkv_elems);
  auto* dk = dev_alloc<__nv_bfloat16>(qkv_elems);
  auto* dv = dev_alloc<__nv_bfloat16>(qkv_elems);
  CUDA_CHECK(cudaMemcpy(dq, hq.data(), qkv_elems * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dk, hk.data(), qkv_elems * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dv, hv.data(), qkv_elems * 2, cudaMemcpyHostToDevice));

  std::vector<std::int32_t> horder(std::size_t(heads) * rows);
  for (int h = 0; h < heads; ++h)
    for (int r = 0; r < rows; ++r) horder[std::size_t(h) * rows + r] = r;
  auto* dorder = dev_alloc<std::int32_t>(horder.size());
  CUDA_CHECK(cudaMemcpy(dorder, horder.data(), horder.size() * 4, cudaMemcpyHostToDevice));

  const std::size_t ws_bytes = std::max(attn::dense_bytes(attn::Path::mma_fp8, rows, heads),
                                        attn::dense_bytes(attn::Path::mma_fp4, rows, heads));
  auto* dws = dev_alloc<char>(ws_bytes);
  auto* dout = dev_alloc<__nv_bfloat16>(qkv_elems);
  const attn::Source src{.q = dq,
                         .k = dk,
                         .v = dv,
                         .row_stride = attn::head_dim,
                         .head_stride = 1LL * rows * attn::head_dim,
                         .input = attn::Input::normed,
                         .queries = rows};
  const attn::Device dev{facts.sms, facts.smem_per_sm, facts.l2};

  std::vector<std::uint16_t> out_fp8(qkv_elems), out_hyb(qkv_elems), out_full(qkv_elems), out_alt(qkv_elems);

  {
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp8, dws, rows, heads);
    attn::prepare_dense(attn::Path::mma_fp8, src, dorder, rows, heads, ops, nullptr);
    attn::run_dense(attn::Path::mma_fp8, src, dorder, rows, heads, ops, attn::pick_shape(attn::Path::mma_fp8, dev), dout,
                    nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out_fp8.data(), dout, qkv_elems * 2, cudaMemcpyDeviceToHost));
  }
  {
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dws, rows, heads);
    attn::prepare_dense_fp4_120a(src, dorder, rows, heads, ops, attn::Fp4PvMode::fp8, nullptr);
    attn::run_dense_fp4_120a(src, dorder, rows, heads, ops, attn::pick_fp4_shape_120a(dev, attn::Fp4PvMode::fp8),
                             attn::Fp4PvMode::fp8, dout, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out_hyb.data(), dout, qkv_elems * 2, cudaMemcpyDeviceToHost));
  }
  {
    const attn::DenseOperands ops = attn::carve_dense(attn::Path::mma_fp4, dws, rows, heads);
    attn::prepare_dense_fp4_120a(src, dorder, rows, heads, ops, attn::Fp4PvMode::fp4, nullptr);
    attn::run_dense_fp4_120a(src, dorder, rows, heads, ops, attn::Shape{12, 3}, attn::Fp4PvMode::fp4, dout, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(out_full.data(), dout, qkv_elems * 2, cudaMemcpyDeviceToHost));
    for (attn::Shape s : std::vector<attn::Shape>{{4, 3}, {8, 3}, {8, 4}}) {
      attn::run_dense_fp4_120a(src, dorder, rows, heads, ops, s, attn::Fp4PvMode::fp4, dout, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaMemcpy(out_alt.data(), dout, qkv_elems * 2, cudaMemcpyDeviceToHost));
      require(out_alt == out_full, "fp4 dense full shape determinism mismatch");
    }
  }

  const double e_fp8 = rel_l2_vs_oracle(oracle, out_fp8, heads, rows, check_rows);
  const double e_hyb = rel_l2_vs_oracle(oracle, out_hyb, heads, rows, check_rows);
  const double e_full = rel_l2_vs_oracle(oracle, out_full, heads, rows, check_rows);
  const double hyb_vs_fp8 = rel_l2_bf16(out_fp8, out_hyb);
  const double full_vs_fp8 = rel_l2_bf16(out_fp8, out_full);
  std::printf(
      "dense accuracy (heads=%d rows=%d): fp8_oracle=%.4f | fp4_hybrid(FP4 QK + FP8 PV) oracle=%.4f vs_fp8=%.4f | "
      "fp4_full(FP4 QK + FP4 PV) oracle=%.4f vs_fp8=%.4f\n",
      heads, rows, e_fp8, e_hyb, hyb_vs_fp8, e_full, full_vs_fp8);
  require(e_hyb < 0.09, "fp4 hybrid dense rel_l2 vs oracle too high");
  require(e_full < 0.12, "fp4 full dense rel_l2 vs oracle too high");

  CUDA_CHECK(cudaFree(dq));
  CUDA_CHECK(cudaFree(dk));
  CUDA_CHECK(cudaFree(dv));
  CUDA_CHECK(cudaFree(dorder));
  CUDA_CHECK(cudaFree(dws));
  CUDA_CHECK(cudaFree(dout));
}

void test_spark_accuracy(int heads, int rows, int video_tokens) {
  Rng rng;
  std::vector<__nv_bfloat16> hq, hk, hv;
  make_realistic_qkv(heads, rows, hq, hk, hv, rng);
  std::vector<__nv_bfloat16> rq(hq.size()), rk(hk.size()), rv(hv.size());
  for (int h = 0; h < heads; ++h)
    for (int r = 0; r < rows; ++r) {
      std::memcpy(&rq[(std::size_t(r) * heads + h) * attn::head_dim],
                  &hq[(std::size_t(h) * rows + r) * attn::head_dim], attn::head_dim * 2);
      std::memcpy(&rk[(std::size_t(r) * heads + h) * attn::head_dim],
                  &hk[(std::size_t(h) * rows + r) * attn::head_dim], attn::head_dim * 2);
      std::memcpy(&rv[(std::size_t(r) * heads + h) * attn::head_dim],
                  &hv[(std::size_t(h) * rows + r) * attn::head_dim], attn::head_dim * 2);
    }

  const std::size_t qkv_elems = rq.size();
  auto* dq = dev_alloc<__nv_bfloat16>(qkv_elems);
  auto* dk = dev_alloc<__nv_bfloat16>(qkv_elems);
  auto* dv = dev_alloc<__nv_bfloat16>(qkv_elems);
  CUDA_CHECK(cudaMemcpy(dq, rq.data(), qkv_elems * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dk, rk.data(), qkv_elems * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dv, rv.data(), qkv_elems * 2, cudaMemcpyHostToDevice));

  std::vector<std::int32_t> hperm(std::size_t(heads) * video_tokens);
  for (int h = 0; h < heads; ++h)
    for (int i = 0; i < video_tokens; ++i) hperm[std::size_t(h) * video_tokens + i] = i;
  auto* dperm = dev_alloc<std::int32_t>(hperm.size());
  CUDA_CHECK(cudaMemcpy(dperm, hperm.data(), hperm.size() * 4, cudaMemcpyHostToDevice));

  auto* dws = dev_alloc<char>(attn::spark_bytes(rows, heads));
  auto* dout = dev_alloc<__nv_bfloat16>(qkv_elems);

  const attn::Source src{.q = dq,
                         .k = dk,
                         .v = dv,
                         .row_stride = 1LL * heads * attn::head_dim,
                         .head_stride = attn::head_dim,
                         .input = attn::Input::normed,
                         .queries = rows};
  const attn::SparkArgs sa{.rows = rows,
                           .heads = heads,
                           .video_tokens = video_tokens,
                           .topk = 0.2f,
                           .query_permutation = dperm,
                           .key_permutation = dperm};
  const attn::spark::Dims dims = attn::spark::make_dims(rows, rows, heads, video_tokens, 0.2f);
  const attn::spark::Buffers bufs = attn::spark::carve(dws, dims);

  std::vector<std::uint16_t> out_fp8(qkv_elems), out_hyb(qkv_elems), out_full(qkv_elems);

  attn::spark::run_spark_ordered(src, sa, nullptr, dws, dout, attn::Path::mma_fp8, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(out_fp8.data(), dout, qkv_elems * 2, cudaMemcpyDeviceToHost));

  attn::spark::run_spark_fp4_120a(src, dims, dperm, dperm, nullptr, bufs, dout, attn::Fp4PvMode::fp8, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(out_hyb.data(), dout, qkv_elems * 2, cudaMemcpyDeviceToHost));

  attn::spark::run_spark_fp4_120a(src, dims, dperm, dperm, nullptr, bufs, dout, attn::Fp4PvMode::fp4, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(out_full.data(), dout, qkv_elems * 2, cudaMemcpyDeviceToHost));

  const double hyb_vs_fp8 = rel_l2_bf16(out_fp8, out_hyb);
  const double full_vs_fp8 = rel_l2_bf16(out_fp8, out_full);
  std::printf("spark accuracy (heads=%d rows=%d vt=%d): fp4_hybrid vs_fp8=%.4f | fp4_full vs_fp8=%.4f\n", heads, rows,
              video_tokens, hyb_vs_fp8, full_vs_fp8);
  require(hyb_vs_fp8 < 0.12, "fp4 hybrid spark rel_l2 vs fp8 too high");
  require(full_vs_fp8 < 0.15, "fp4 full spark rel_l2 vs fp8 too high");

  CUDA_CHECK(cudaFree(dq));
  CUDA_CHECK(cudaFree(dk));
  CUDA_CHECK(cudaFree(dv));
  CUDA_CHECK(cudaFree(dperm));
  CUDA_CHECK(cudaFree(dws));
  CUDA_CHECK(cudaFree(dout));
}

void bench_shapes(const gpu::Facts& facts, int heads, int rows, int video_tokens) {
  Rng rng;
  std::vector<__nv_bfloat16> hq, hk, hv;
  make_realistic_qkv(heads, rows, hq, hk, hv, rng);
  const std::size_t qkv_elems = hq.size();
  auto* dq = dev_alloc<__nv_bfloat16>(qkv_elems);
  auto* dk = dev_alloc<__nv_bfloat16>(qkv_elems);
  auto* dv = dev_alloc<__nv_bfloat16>(qkv_elems);
  CUDA_CHECK(cudaMemcpy(dq, hq.data(), qkv_elems * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dk, hk.data(), qkv_elems * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dv, hv.data(), qkv_elems * 2, cudaMemcpyHostToDevice));

  std::vector<std::int32_t> horder(std::size_t(heads) * rows);
  for (int h = 0; h < heads; ++h)
    for (int r = 0; r < rows; ++r) horder[std::size_t(h) * rows + r] = r;
  auto* dorder = dev_alloc<std::int32_t>(horder.size());
  CUDA_CHECK(cudaMemcpy(dorder, horder.data(), horder.size() * 4, cudaMemcpyHostToDevice));

  std::vector<std::int32_t> hperm(std::size_t(heads) * video_tokens);
  for (int h = 0; h < heads; ++h)
    for (int i = 0; i < video_tokens; ++i) hperm[std::size_t(h) * video_tokens + i] = i;
  auto* dperm = dev_alloc<std::int32_t>(hperm.size());
  CUDA_CHECK(cudaMemcpy(dperm, hperm.data(), hperm.size() * 4, cudaMemcpyHostToDevice));

  const std::size_t ws_bytes = std::max(attn::workspace_bytes(attn::Path::mma_fp8, rows, heads),
                                        attn::workspace_bytes(attn::Path::mma_fp4, rows, heads));
  auto* dws = dev_alloc<char>(ws_bytes);
  auto* dout = dev_alloc<__nv_bfloat16>(qkv_elems);
  const attn::Device dev{facts.sms, facts.smem_per_sm, facts.l2};
  const double flops = 4.0 * double(rows) * double(rows) * attn::head_dim * heads;

  cudaEvent_t e0, e1, e2;
  CUDA_CHECK(cudaEventCreate(&e0));
  CUDA_CHECK(cudaEventCreate(&e1));
  CUDA_CHECK(cudaEventCreate(&e2));

  const attn::Source dsrc{.q = dq,
                          .k = dk,
                          .v = dv,
                          .row_stride = attn::head_dim,
                          .head_stride = 1LL * rows * attn::head_dim,
                          .input = attn::Input::normed,
                          .queries = rows};

  auto time_dense = [&](const char* label, auto&& prep_fn, auto&& kern_fn) {
    for (int i = 0; i < 3; ++i) {
      prep_fn();
      kern_fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    constexpr int iters = 10;
    float prep_ms = 0.f, kern_ms = 0.f;
    for (int i = 0; i < iters; ++i) {
      CUDA_CHECK(cudaEventRecord(e0));
      prep_fn();
      CUDA_CHECK(cudaEventRecord(e1));
      kern_fn();
      CUDA_CHECK(cudaEventRecord(e2));
      CUDA_CHECK(cudaEventSynchronize(e2));
      float a = 0.f, b = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&a, e0, e1));
      CUDA_CHECK(cudaEventElapsedTime(&b, e1, e2));
      prep_ms += a;
      kern_ms += b;
    }
    prep_ms /= iters;
    kern_ms /= iters;
    const double tflops = flops / (double(kern_ms) * 1e-3) * 1e-12;
    std::printf("  dense %-26s (heads=%d rows=%d): prep=%6.3f ms  kern=%6.3f ms  total=%6.3f ms  (%6.1f TFLOPS)\n",
                label, heads, rows, prep_ms, kern_ms, prep_ms + kern_ms, tflops);
  };

  const attn::DenseOperands ops_fp8 = attn::carve_dense(attn::Path::mma_fp8, dws, rows, heads);
  const attn::Shape sh_fp8 = attn::pick_shape(attn::Path::mma_fp8, dev);
  time_dense(
      "mma_fp8 (baseline)",
      [&] { attn::prepare_dense(attn::Path::mma_fp8, dsrc, dorder, rows, heads, ops_fp8, nullptr); },
      [&] { attn::run_dense(attn::Path::mma_fp8, dsrc, dorder, rows, heads, ops_fp8, sh_fp8, dout, nullptr); });

  const attn::DenseOperands ops_fp4 = attn::carve_dense(attn::Path::mma_fp4, dws, rows, heads);
  time_dense(
      "mma_fp4_hybrid (8x3)",
      [&] { attn::prepare_dense_fp4_120a(dsrc, dorder, rows, heads, ops_fp4, attn::Fp4PvMode::fp8, nullptr); },
      [&] {
        attn::run_dense_fp4_120a(dsrc, dorder, rows, heads, ops_fp4, attn::Shape{8, 3}, attn::Fp4PvMode::fp8, dout,
                                 nullptr);
      });
  for (attn::Shape sh : std::vector<attn::Shape>{{8, 3}, {12, 3}, {12, 4}}) {
    char name[64];
    std::snprintf(name, sizeof(name), "mma_fp4_full (%dx%d)", sh.warps, sh.stages);
    time_dense(
        name, [&] { attn::prepare_dense_fp4_120a(dsrc, dorder, rows, heads, ops_fp4, attn::Fp4PvMode::fp4, nullptr); },
        [&] { attn::run_dense_fp4_120a(dsrc, dorder, rows, heads, ops_fp4, sh, attn::Fp4PvMode::fp4, dout, nullptr); });
  }

  const attn::Source ssrc{.q = dq,
                          .k = dk,
                          .v = dv,
                          .row_stride = 1LL * heads * attn::head_dim,
                          .head_stride = attn::head_dim,
                          .input = attn::Input::normed,
                          .queries = rows};
  const attn::SparkArgs sa{.rows = rows,
                           .heads = heads,
                           .video_tokens = video_tokens,
                           .topk = 0.2f,
                           .query_permutation = dperm,
                           .key_permutation = dperm};
  const attn::spark::Dims dims = attn::spark::make_dims(rows, rows, heads, video_tokens, 0.2f);
  const attn::spark::Buffers bufs = attn::spark::carve(dws, dims);

  auto time_spark = [&](const char* label, auto&& run_fn) {
    for (int i = 0; i < 3; ++i) run_fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    constexpr int iters = 10;
    float total_ms = 0.f;
    for (int i = 0; i < iters; ++i) {
      CUDA_CHECK(cudaEventRecord(e0));
      run_fn();
      CUDA_CHECK(cudaEventRecord(e1));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float a = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&a, e0, e1));
      total_ms += a;
    }
    total_ms /= iters;
    std::printf("  spark %-26s (heads=%d rows=%d): total=%6.3f ms\n", label, heads, rows, total_ms);
  };

  time_spark("mma_fp8 (baseline)",
             [&] { attn::spark::run_spark_ordered(ssrc, sa, nullptr, dws, dout, attn::Path::mma_fp8, nullptr); });
  time_spark("mma_fp4_hybrid", [&] {
    attn::spark::run_spark_fp4_120a(ssrc, dims, dperm, dperm, nullptr, bufs, dout, attn::Fp4PvMode::fp8, nullptr);
  });
  time_spark("mma_fp4_full", [&] {
    attn::spark::run_spark_fp4_120a(ssrc, dims, dperm, dperm, nullptr, bufs, dout, attn::Fp4PvMode::fp4, nullptr);
  });

  CUDA_CHECK(cudaEventDestroy(e0));
  CUDA_CHECK(cudaEventDestroy(e1));
  CUDA_CHECK(cudaEventDestroy(e2));
  CUDA_CHECK(cudaFree(dq));
  CUDA_CHECK(cudaFree(dk));
  CUDA_CHECK(cudaFree(dv));
  CUDA_CHECK(cudaFree(dorder));
  CUDA_CHECK(cudaFree(dperm));
  CUDA_CHECK(cudaFree(dws));
  CUDA_CHECK(cudaFree(dout));
}

}

int main() {
  const gpu::Facts facts = gpu::read(0);
  if (!gpu::supported(attn::Path::mma_fp4, facts)) {
    std::fprintf(stderr, "skipped: mma_fp4 requires Blackwell sm_120/sm_121 (detected sm_%d)\n", facts.cc);
    return 77;
  }
  return check::run("kernels_attn_fp4", [&] {
    test_dense_accuracy(facts, 8, 1024);
    test_dense_accuracy(facts, 8, 1053);
    test_spark_accuracy(8, 2077, 1920);
    if (std::getenv("H3_BENCH")) {
      bench_shapes(facts, 42, 24576, 20480);
      bench_shapes(facts, 56, 30433, 26880);
    }
  });
}
