#include "common/l0_harness.h"
#include "core/admission.h"
#include "core/bf16.h"
#include "core/capacity_host.h"
#include "core/math.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/reblock.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace tela;
using namespace tela::test::l0;
using check::error_of;
using check::require;

constexpr int k_dim = attn::head_dim;

std::size_t ledger_device_owned_bytes() {
  std::size_t total = 0;
  for (const auto& lim : tela::cuda::memory_ledger().snapshot().limits) {
    if (lim.resource.kind == tela::admission::ResourceKind::device) total += lim.account.owned_bytes;
  }
  return total;
}

std::vector<std::int32_t> make_identity_perm(int heads, int video_tokens) {
  std::vector<std::int32_t> p(sz(heads, video_tokens));
  for (int h = 0; h < heads; ++h) {
    for (int t = 0; t < video_tokens; ++t) p[sz(h, video_tokens) + static_cast<std::size_t>(t)] = t;
  }
  return p;
}

std::vector<std::int32_t> make_permuted_rows(Rng& rng, int heads, int video_tokens) {
  std::vector<std::int32_t> p = make_identity_perm(heads, video_tokens);
  for (int h = 0; h < heads; ++h) {
    std::int32_t* row = p.data() + sz(h, video_tokens);
    for (int i = video_tokens - 1; i > 0; --i) {
      const int j = std::min(i, static_cast<int>(rng.uniform(0.0, static_cast<double>(i + 1))));
      std::swap(row[i], row[j]);
    }
  }
  return p;
}

struct Metrics {
  double rel_l2 = 0.0;
  double max_abs = 0.0;
  double cos_sim = 0.0;
};

Metrics compare_bf16_vs_f64(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref) {
  require(got.size() == ref.size(), "size mismatch");
  double num = 0.0, den_r = 0.0, den_g = 0.0, dot = 0.0, mx = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double g = static_cast<double>(bf16::to_f32(got[i]));
    require(std::isfinite(g), "non-finite GPU output");
    const double r = ref[i];
    const double d = g - r;
    num += d * d;
    den_r += r * r;
    den_g += g * g;
    dot += g * r;
    mx = std::max(mx, std::abs(d));
  }
  return {den_r > 0.0 ? std::sqrt(num / den_r) : std::sqrt(num), mx,
          (den_r > 0.0 && den_g > 0.0) ? (dot / (std::sqrt(den_r) * std::sqrt(den_g))) : 1.0};
}

Metrics compare_bf16_pair(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
  require(a.size() == b.size(), "bf16 pair size mismatch");
  std::vector<double> b_f64(b.size());
  for (std::size_t i = 0; i < b.size(); ++i) b_f64[i] = static_cast<double>(bf16::to_f32(b[i]));
  return compare_bf16_vs_f64(a, b_f64);
}

struct OracleMut {
  bool bad_gqa_map = false;
  bool omit_sinks = false;
  bool flip_sink_sign = false;
  bool drop_kmean_shift = false;
};

// Evaluates exact FP64 Spark attention (routed exact K/V tiles + unrouted anchor-weighted summary tiles) with sinks.
std::vector<double> fp64_spark_gqa_oracle(const std::vector<__nv_bfloat16>& q, const std::vector<__nv_bfloat16>& k,
                                          const std::vector<__nv_bfloat16>& v, const std::vector<std::int32_t>& q_perm,
                                          const std::vector<std::int32_t>& k_perm,
                                          const std::vector<std::uint16_t>& keys,
                                          const std::vector<std::int32_t>& key_count,
                                          const std::vector<std::uint32_t>& unrouted, int rows, int heads, int kv_heads,
                                          int video_tokens, const std::vector<float>* sinks,
                                          const std::vector<int>& sample_q_rows, OracleMut mut = {}) {
  const int group = heads / kv_heads;
  const int tiles = div_up(rows, attn::tile);
  const int words = div_up(tiles, 32);
  const int sink_first = video_tokens / attn::tile;
  const double scale = 1.0 / std::sqrt(double(k_dim));
  const double log2e = 1.4426950408889634;

  auto map_q = [&](int pos, int h) {
    return pos < video_tokens ? q_perm[sz(h, video_tokens) + static_cast<std::size_t>(pos)] : pos;
  };
  auto map_k = [&](int pos, int kvh) {
    return pos < video_tokens ? k_perm[sz(kvh, video_tokens) + static_cast<std::size_t>(pos)] : pos;
  };

  // Group-averaged Q anchor [kv_heads, D] and per-KV-head k_mean [kv_heads, D].
  std::vector<double> anchor(sz(kv_heads, k_dim), 0.0);
  std::vector<double> k_mean(sz(kv_heads, k_dim), 0.0);
  for (int kvh = 0; kvh < kv_heads; ++kvh) {
    for (int g = 0; g < group; ++g) {
      const int h = kvh * group + g;
      for (int pos = 0; pos < video_tokens; ++pos) {
        const int eq = map_q(pos, h);
        const __nv_bfloat16* qp = q.data() + (sz(eq, heads) + sz(h)) * k_dim;
        for (int d = 0; d < k_dim; ++d) anchor[sz(kvh, k_dim) + d] += to_f64(qp[d]);
      }
    }
    const double inv_a = 1.0 / double(std::size_t(video_tokens) * std::size_t(group));
    for (int d = 0; d < k_dim; ++d) anchor[sz(kvh, k_dim) + d] *= inv_a;

    for (int kb = 0; kb < tiles; ++kb) {
      const int t0 = kb * attn::tile;
      const int len = std::min(attn::tile, rows - t0);
      double tile_sum[k_dim] = {};
      for (int i = 0; i < len; ++i) {
        const int ek = map_k(t0 + i, kvh);
        const __nv_bfloat16* kp = k.data() + (sz(ek, kv_heads) + sz(kvh)) * k_dim;
        for (int d = 0; d < k_dim; ++d) tile_sum[d] += to_f64(kp[d]);
      }
      for (int d = 0; d < k_dim; ++d) k_mean[sz(kvh, k_dim) + d] += tile_sum[d] / double(len);
    }
    for (int d = 0; d < k_dim; ++d) k_mean[sz(kvh, k_dim) + d] /= double(tiles);
  }

  // Summary (sk, sv, slm_nat) per (kv_h, tile).
  std::vector<double> sum_k(sz(kv_heads * tiles, k_dim), 0.0);
  std::vector<double> sum_v(sz(kv_heads * tiles, k_dim), 0.0);
  std::vector<double> sum_lm(sz(kv_heads, tiles), 0.0);
  for (int kvh = 0; kvh < kv_heads; ++kvh) {
    const double* anch = anchor.data() + sz(kvh, k_dim);
    for (int kb = 0; kb < tiles; ++kb) {
      const int t0 = kb * attn::tile;
      const int len = std::min(attn::tile, rows - t0);
      double sc[attn::tile];
      double smax = -std::numeric_limits<double>::infinity();
      for (int i = 0; i < len; ++i) {
        const int ek = map_k(t0 + i, kvh);
        const __nv_bfloat16* kp = k.data() + (sz(ek, kv_heads) + sz(kvh)) * k_dim;
        double dot = 0.0;
        for (int d = 0; d < k_dim; ++d) dot += to_f64(kp[d]) * anch[d];
        sc[i] = dot * scale;
        smax = std::max(smax, sc[i]);
      }
      double sden = 0.0;
      double wts[attn::tile];
      for (int i = 0; i < len; ++i) {
        wts[i] = std::exp(sc[i] - smax);
        sden += wts[i];
      }
      double* sk = sum_k.data() + (sz(kvh, tiles) + static_cast<std::size_t>(kb)) * k_dim;
      double* sv = sum_v.data() + (sz(kvh, tiles) + static_cast<std::size_t>(kb)) * k_dim;
      for (int i = 0; i < len; ++i) {
        const int ek = map_k(t0 + i, kvh);
        const __nv_bfloat16* kp = k.data() + (sz(ek, kv_heads) + sz(kvh)) * k_dim;
        const __nv_bfloat16* vp = v.data() + (sz(ek, kv_heads) + sz(kvh)) * k_dim;
        const double w = wts[i] / sden;
        for (int d = 0; d < k_dim; ++d) {
          sk[d] += w * to_f64(kp[d]);
          sv[d] += w * to_f64(vp[d]);
        }
      }
      double dot_a_sk = 0.0;
      for (int d = 0; d < k_dim; ++d) dot_a_sk += anch[d] * sk[d];
      sum_lm[sz(kvh, tiles) + static_cast<std::size_t>(kb)] = smax + std::log(sden) - dot_a_sk * scale;
    }
  }

  const int nq = static_cast<int>(sample_q_rows.size());
  std::vector<double> out(sz(nq, heads * k_dim), 0.0);

  for (int qi_idx = 0; qi_idx < nq; ++qi_idx) {
    const int pos_q = sample_q_rows[static_cast<std::size_t>(qi_idx)];
    const int qb = pos_q / attn::tile;
    const bool is_dense_q = qb >= sink_first;
    for (int h = 0; h < heads; ++h) {
      const int kvh = mut.bad_gqa_map ? (h % kv_heads) : (h / group);
      const int eq = map_q(pos_q, h);
      const __nv_bfloat16* qp = q.data() + (sz(eq, heads) + sz(h)) * k_dim;
      double qf[k_dim];
      for (int d = 0; d < k_dim; ++d) qf[d] = to_f64(qp[d]);

      std::vector<double> logits;
      std::vector<const __nv_bfloat16*> exact_v;
      std::vector<const double*> summ_v;
      logits.reserve(static_cast<std::size_t>(rows));
      exact_v.reserve(static_cast<std::size_t>(rows));
      summ_v.reserve(static_cast<std::size_t>(tiles));

      if (is_dense_q) {
        for (int kb = 0; kb < tiles; ++kb) {
          const int t0 = kb * attn::tile;
          const int len = std::min(attn::tile, rows - t0);
          for (int i = 0; i < len; ++i) {
            const int ek = map_k(t0 + i, kvh);
            const __nv_bfloat16* kp = k.data() + (sz(ek, kv_heads) + sz(kvh)) * k_dim;
            double dot = 0.0;
            for (int d = 0; d < k_dim; ++d) dot += qf[d] * to_f64(kp[d]);
            logits.push_back(dot * scale);
            exact_v.push_back(v.data() + (sz(ek, kv_heads) + sz(kvh)) * k_dim);
            summ_v.push_back(nullptr);
          }
        }
      } else {
        const std::size_t qs = sz(h, tiles) + static_cast<std::size_t>(qb);
        const int n_blocks = key_count[qs];
        const std::uint16_t* my_keys = keys.data() + qs * static_cast<std::size_t>(tiles);
        for (int bi = 0; bi < n_blocks; ++bi) {
          const int kb = static_cast<int>(my_keys[static_cast<std::size_t>(bi)]);
          const int t0 = kb * attn::tile;
          const int len = std::min(attn::tile, rows - t0);
          for (int i = 0; i < len; ++i) {
            const int ek = map_k(t0 + i, kvh);
            const __nv_bfloat16* kp = k.data() + (sz(ek, kv_heads) + sz(kvh)) * k_dim;
            double dot = 0.0;
            for (int d = 0; d < k_dim; ++d) dot += qf[d] * to_f64(kp[d]);
            logits.push_back(dot * scale);
            exact_v.push_back(v.data() + (sz(ek, kv_heads) + sz(kvh)) * k_dim);
            summ_v.push_back(nullptr);
          }
        }
        const std::uint32_t* bits = unrouted.data() + qs * static_cast<std::size_t>(words);
        for (int kb = 0; kb < tiles; ++kb) {
          if ((bits[kb >> 5] & (1u << (kb & 31))) == 0u) continue;
          const double* sk = sum_k.data() + (sz(kvh, tiles) + static_cast<std::size_t>(kb)) * k_dim;
          double dot = 0.0;
          for (int d = 0; d < k_dim; ++d) dot += qf[d] * sk[d];
          logits.push_back(dot * scale + sum_lm[sz(kvh, tiles) + static_cast<std::size_t>(kb)]);
          exact_v.push_back(nullptr);
          summ_v.push_back(sum_v.data() + (sz(kvh, tiles) + static_cast<std::size_t>(kb)) * k_dim);
        }
      }

      double peak = -std::numeric_limits<double>::infinity();
      for (double z : logits) peak = std::max(peak, z);
      double den = 0.0;
      double acc[k_dim] = {};
      for (std::size_t j = 0; j < logits.size(); ++j) {
        const double w = std::exp(logits[j] - peak);
        den += w;
        if (exact_v[j]) {
          for (int d = 0; d < k_dim; ++d) acc[d] += w * to_f64(exact_v[j][d]);
        } else {
          for (int d = 0; d < k_dim; ++d) acc[d] += w * summ_v[j][d];
        }
      }
      double sink_mul = 1.0;
      if (sinks && !mut.omit_sinks) {
        double lse = peak + std::log(den);
        if (mut.drop_kmean_shift) {
          double dot_km = 0.0;
          for (int d = 0; d < k_dim; ++d) dot_km += qf[d] * k_mean[sz(kvh, k_dim) + d];
          lse -= dot_km * scale;
        }
        const double s_val = mut.flip_sink_sign ? -double((*sinks)[static_cast<std::size_t>(h)])
                                                : double((*sinks)[static_cast<std::size_t>(h)]);
        const double diff = lse - s_val;
        (void)log2e;
        sink_mul = diff >= 0.0 ? (1.0 / (1.0 + std::exp(-diff))) : (std::exp(diff) / (1.0 + std::exp(diff)));
      }
      const double inv = (den > 0.0 ? (1.0 / den) : 0.0) * sink_mul;
      double* op = out.data() + (sz(qi_idx, heads) + sz(h)) * k_dim;
      for (int d = 0; d < k_dim; ++d) op[d] = acc[d] * inv;
    }
  }
  return out;
}

void test_router_guards_and_kv_sizing(cudaStream_t stream) {
  const attn::Device ampere{.sms = 82, .smem_per_sm = 100 << 10, .l2 = 6 << 20, .has_fp8 = false, .has_fp4 = false};
  const attn::Device ada{.sms = 128, .smem_per_sm = 100 << 10, .l2 = 72 << 20, .has_fp8 = true, .has_fp4 = false};
  const attn::Device blackwell{.sms = 170, .smem_per_sm = 100 << 10, .l2 = 96 << 20, .has_fp8 = true, .has_fp4 = true};

  float dummy_sink = 0.0f;
  attn::Args base{.rows = 257, .heads = 64, .path = attn::Path::mma_fp8, .kv_heads = 8, .sinks = &dummy_sink};

  require(attn::pick_spark_kernel(ada, attn::Args{.rows = 0, .heads = 64, .path = attn::Path::mma_fp8}) ==
              attn::SparkKernel::none,
          "rows==0 routes to none");
  require(attn::pick_spark_kernel(ada, attn::Args{.rows = 257, .heads = 64, .path = attn::Path::mma_fp8, .kv_heads = 7}) ==
              attn::SparkKernel::none,
          "non-divisible kv_heads routes to none");
  require(attn::pick_spark_kernel(ada, attn::Args{.rows = 257, .heads = 64, .path = attn::Path::mma_fp8, .kv_rows = 128}) ==
              attn::SparkKernel::none,
          "non-square kv_rows routes to none");
  require(attn::pick_spark_kernel(ampere, base) == attn::SparkKernel::none, "Ampere fails closed on mma_fp8");
  attn::Args ampere_i8 = base;
  ampere_i8.path = attn::Path::mma_int8;
  require(attn::pick_spark_kernel(ampere, ampere_i8) == attn::SparkKernel::int8, "Ampere int8 GQA+sinks -> int8");
  require(attn::pick_spark_kernel(ada, base) == attn::SparkKernel::fp8, "Ada fp8 GQA+sinks -> fp8");
  require(attn::pick_spark_kernel(blackwell, base) == attn::SparkKernel::fp8, "Blackwell fp8 GQA+sinks -> fp8");
  require(attn::pick_spark_kernel(ada, attn::Args{.rows = 257, .heads = 64, .path = attn::Path::mma_int8_f16}) ==
              attn::SparkKernel::none,
          "mma_int8_f16 unsupported in spark");
  require(attn::pick_spark_kernel(blackwell, attn::Args{.rows = 257, .heads = 64, .path = attn::Path::mma_fp4}) ==
              attn::SparkKernel::fp4_120a,
          "Blackwell MHA fp4 without sinks -> fp4_120a");
  attn::Args fp4_gqa{.rows = 257, .heads = 64, .path = attn::Path::mma_fp4, .kv_heads = 8};
  require(attn::pick_spark_kernel(blackwell, fp4_gqa) == attn::SparkKernel::fp4_120a,
          "Blackwell fp4 with GQA -> fp4_120a");
  require(attn::pick_spark_kernel(ada, fp4_gqa) == attn::SparkKernel::none,
          "Ada fp4 with GQA fails closed");
  attn::Args fp4_sinks{.rows = 257, .heads = 64, .path = attn::Path::mma_fp4, .sinks = &dummy_sink};
  require(attn::pick_spark_kernel(blackwell, fp4_sinks) == attn::SparkKernel::fp4_120a,
          "Blackwell fp4 with sinks -> fp4_120a");
  attn::Args fp4_both{.rows = 257, .heads = 64, .path = attn::Path::mma_fp4, .kv_heads = 8, .sinks = &dummy_sink};
  require(attn::pick_spark_kernel(blackwell, fp4_both) == attn::SparkKernel::fp4_120a,
          "Blackwell fp4 with GQA+sinks -> fp4_120a");
  require(attn::pick_spark_kernel(ampere, fp4_both) == attn::SparkKernel::none,
          "Ampere fp4 with GQA+sinks fails closed");

  // Verify ZERO 8x KV buffer bloat in spark::carve & spark_bytes!
  constexpr int rows = 1025;
  const attn::spark::Dims d_mha = attn::spark::make_dims(rows, rows, 64, rows, 0.25f, 64);
  const attn::spark::Dims d_gqa = attn::spark::make_dims(rows, rows, 64, rows, 0.25f, 8);
  const attn::spark::Buffers b_mha = attn::spark::carve(nullptr, d_mha);
  const attn::spark::Buffers b_gqa = attn::spark::carve(nullptr, d_gqa);
  auto span = [](const void* a, const void* b) -> std::size_t {
    return static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(b) - reinterpret_cast<std::uintptr_t>(a));
  };
  const std::size_t k_mha = span(b_mha.k, b_mha.k_scale);
  const std::size_t k_gqa = span(b_gqa.k, b_gqa.k_scale);
  const std::size_t ks_mha = span(b_mha.k_scale, b_mha.v_scale);
  const std::size_t ks_gqa = span(b_gqa.k_scale, b_gqa.v_scale);
  const std::size_t vs_mha = span(b_mha.v_scale, b_mha.pool_mean);
  const std::size_t vs_gqa = span(b_gqa.v_scale, b_gqa.pool_mean);
  const std::size_t pm_mha = span(b_mha.pool_mean, b_mha.k_mean);
  const std::size_t pm_gqa = span(b_gqa.pool_mean, b_gqa.k_mean);
  const std::size_t sk_mha = span(b_mha.summary_k, b_mha.summary_scale);
  const std::size_t sk_gqa = span(b_gqa.summary_k, b_gqa.summary_scale);
  const std::size_t sv_mha = span(b_mha.summary_v, b_mha.keys);
  const std::size_t sv_gqa = span(b_gqa.summary_v, b_gqa.keys);
  const std::size_t vt_mha = b_mha.bytes - reinterpret_cast<std::uintptr_t>(b_mha.v_t);
  const std::size_t vt_gqa = b_gqa.bytes - reinterpret_cast<std::uintptr_t>(b_gqa.v_t);

  require(k_gqa * 8u == k_mha, "b.k must be 8x smaller for KV=8 vs KV=64");
  require(ks_gqa * 8u == ks_mha, "b.k_scale must be 8x smaller for KV=8 vs KV=64");
  require(vs_gqa * 8u == vs_mha, "b.v_scale must be 8x smaller for KV=8 vs KV=64");
  require(pm_gqa * 8u == pm_mha, "b.pool_mean must be 8x smaller for KV=8 vs KV=64");
  require(sk_gqa * 8u == sk_mha, "b.summary_k must be 8x smaller for KV=8 vs KV=64");
  require(sv_gqa * 8u == sv_mha, "b.summary_v must be 8x smaller for KV=8 vs KV=64");
  require(vt_gqa * 8u == vt_mha, "b.v_t must be 8x smaller for KV=8 vs KV=64");
  require(attn::spark_bytes(rows, 64, 8) == b_gqa.bytes, "spark_bytes matches carve().bytes");
  require(b_gqa.bytes * 2u < b_mha.bytes, "total GQA spark workspace significantly smaller than MHA");

  std::printf("pick_spark_kernel router + 8x KV sizing: k=%zu vs %zu, v_t=%zu vs %zu, total=%zu vs %zu B (PASS)\n",
              k_gqa, k_mha, vt_gqa, vt_mha, b_gqa.bytes, b_mha.bytes);

  // Runtime fail-closed checks on non-Blackwell mma_fp4 & bad kv_heads.
  auto dummy = DeviceArray<__nv_bfloat16>::zeroed(256);
  auto perm = DeviceArray<std::int32_t>::zeroed(256);
  const attn::Source src{.q = dummy.get(), .k = dummy.get(), .v = dummy.get(), .row_stride = 64 * k_dim,
                         .head_stride = k_dim, .input = attn::Input::normed, .queries = 257,
                         .kv_row_stride = 8 * k_dim};
  const attn::SparkArgs bad_fp4{.rows = 257, .heads = 64, .video_tokens = 257, .topk = 0.5f,
                                .query_permutation = perm.get(), .key_permutation = perm.get(), .kv_heads = 8,
                                .sinks = &dummy_sink};
  if (!gpu::read(0).has_fp4) {
    require(!error_of([&] {
               attn::spark::run_spark_ordered(src, bad_fp4, nullptr, dummy.get(), dummy.get(), attn::Path::mma_fp4,
                                              stream);
             }).empty(),
            "run_spark_ordered rejects mma_fp4 on non-Blackwell fail-closed");
  }
  attn::SparkArgs bad_div = bad_fp4;
  bad_div.kv_heads = 7;
  require(!error_of([&] {
             attn::spark::run_spark_ordered(src, bad_div, nullptr, dummy.get(), dummy.get(), attn::Path::mma_int8,
                                            stream);
           }).empty(),
          "run_spark_ordered rejects non-divisible kv_heads fail-closed");
}

void test_gqa_spark_oracles(Rng& rng, cudaStream_t stream) {
  constexpr int k_heads = 64;
  constexpr int k_kv_heads = 8;

  const gpu::Facts facts = gpu::read(0);
  const attn::Device dev = gpu::device(facts);
  std::vector<attn::Path> paths = {attn::Path::mma_int8};
  if (facts.has_fp8) paths.push_back(attn::Path::mma_fp8);
  if (facts.has_fp4) paths.push_back(attn::Path::mma_fp4);

  const int seq_lens[] = {65, 257, 1025};

  for (int rows : seq_lens) {
    const int tiles = div_up(rows, attn::tile);
    const int words = div_up(tiles, 32);

    // Non-zero mean K & coherent V (with non-zero mean) match real attention SNR while stressing k_mean shift in sinks!
    std::vector<__nv_bfloat16> q_h(sz(rows, k_heads * k_dim));
    std::vector<__nv_bfloat16> k_h(sz(rows, k_kv_heads * k_dim));
    std::vector<__nv_bfloat16> v_h(sz(rows, k_kv_heads * k_dim));
    for (int r = 0; r < rows; ++r) {
      const double phase = 0.03 * double(r);
      for (int h = 0; h < k_heads; ++h) {
        const double hph = 0.17 * double(h);
        for (int d = 0; d < k_dim; ++d) {
          const double val = 0.65 * std::sin(phase + hph + 0.09 * double(d)) + 0.35 * rng.normal();
          q_h[(sz(r, k_heads) + sz(h)) * k_dim + static_cast<std::size_t>(d)] = bf16::from_f32<__nv_bfloat16>(float(val));
        }
      }
      for (int kh = 0; kh < k_kv_heads; ++kh) {
        const double kph = 0.41 * double(kh);
        for (int d = 0; d < k_dim; ++d) {
          const double kv = 1.00 + 0.65 * std::cos(phase + kph + 0.09 * double(d)) + 0.35 * rng.normal();
          const double vv = -0.30 + 0.70 * std::sin(phase * 0.5 + kph + 0.11 * double(d)) + 0.25 * rng.normal();
          k_h[(sz(r, k_kv_heads) + sz(kh)) * k_dim + static_cast<std::size_t>(d)] = bf16::from_f32<__nv_bfloat16>(float(kv));
          v_h[(sz(r, k_kv_heads) + sz(kh)) * k_dim + static_cast<std::size_t>(d)] = bf16::from_f32<__nv_bfloat16>(float(vv));
        }
      }
    }

    const std::vector<std::int32_t> q_perm_h = make_permuted_rows(rng, k_heads, rows);
    const std::vector<std::int32_t> k_perm_h = make_permuted_rows(rng, k_kv_heads, rows);

    const DeviceArray<__nv_bfloat16> q_d(q_h), k_d(k_h), v_d(v_h);
    const DeviceArray<std::int32_t> q_perm_d(q_perm_h), k_perm_d(k_perm_h);
    auto out_spark_d = DeviceArray<__nv_bfloat16>::guarded(sz(rows, k_heads * k_dim), 4096);
    auto out_dense_d = DeviceArray<__nv_bfloat16>::guarded(sz(rows, k_heads * k_dim), 4096);

    // Sample query rows for FP64 oracle (all rows for S<=257; strided covering all tiles + tail row for S=1025).
    std::vector<int> sample_q;
    if (rows <= 257) {
      sample_q.resize(static_cast<std::size_t>(rows));
      for (int i = 0; i < rows; ++i) sample_q[static_cast<std::size_t>(i)] = i;
    } else {
      for (int tb = 0; tb < tiles; ++tb) {
        const int r0 = tb * attn::tile;
        for (int off : {0, 17, 63}) {
          if (r0 + off < rows) sample_q.push_back(r0 + off);
        }
      }
      if (sample_q.back() != rows - 1) sample_q.push_back(rows - 1);
    }

    struct SinkCase {
      const char* name;
      bool enabled;
      float mode;  // -20, 0 (per-head ramp around LSE), +20
    };
    const SinkCase sink_cases[] = {
        {"no_sinks", false, 0.0f},
        {"sinks_-20", true, -20.0f},
        {"sinks_0", true, 0.0f},
        {"sinks_+20", true, 20.0f},
    };

    const std::size_t spark_ws_bytes = attn::spark_bytes(rows, k_heads, k_kv_heads);
    auto spark_ws_d = DeviceArray<std::byte>::uninit(spark_ws_bytes);

    for (const SinkCase& sc : sink_cases) {
      const std::vector<float> sinks_h(k_heads, sc.mode);
      const DeviceArray<float> sinks_d(sinks_h);
      const float* sinks_ptr = sc.enabled ? sinks_d.get() : nullptr;

      for (attn::Path path : paths) {
        const attn::Path dense_path = (path == attn::Path::mma_int8) ? attn::Path::mma_int8_f16 : path;
        const std::size_t dense_ws_bytes = attn::workspace_bytes(dense_path, rows, k_heads, rows, k_kv_heads);
        auto dense_ws_d = DeviceArray<std::byte>::uninit(dense_ws_bytes);

        // 1. Run Dense GQA baseline via attn::attend (mma_int8_f16 high-precision dense ref for int8; fp8 for fp8).
        {
          attn::Args dargs{};
          dargs.rows = rows;
          dargs.heads = k_heads;
          dargs.device = dev;
          dargs.path = dense_path;
          dargs.workspace = dense_ws_d.get();
          dargs.workspace_bytes = dense_ws_bytes;
          dargs.out = out_dense_d.get();
          dargs.q = q_d.get();
          dargs.k = k_d.get();
          dargs.v = v_d.get();
          dargs.kv_rows = rows;
          dargs.kv_heads = k_kv_heads;
          dargs.sinks = sinks_ptr;
          dargs.center_v = false;
          const attn::Plan dplan{.keys = attn::Keys::all, .rows = {.active_rows = rows}};
          out_dense_d.poison_nan(stream);
          attn::attend(dargs, dplan, stream);
          gpu::sync_download(stream);
          out_dense_d.check_guards("dense_gqa");
        }
        const std::vector<__nv_bfloat16> dense_h = out_dense_d.download();

        // 2. Run Spark GQA with 100%-kept mask (topk = 1.0f) via attn::attend (Keys::routed) -> compare vs Dense GQA!
        {
          attn::Args sargs{};
          sargs.rows = rows;
          sargs.heads = k_heads;
          sargs.device = dev;
          sargs.path = path;
          sargs.workspace = spark_ws_d.get();
          sargs.workspace_bytes = spark_ws_bytes;
          sargs.out = out_spark_d.get();
          sargs.q = q_d.get();
          sargs.k = k_d.get();
          sargs.v = v_d.get();
          sargs.kv_rows = rows;
          sargs.kv_heads = k_kv_heads;
          sargs.sinks = sinks_ptr;
          const attn::Plan splan{.keys = attn::Keys::routed,
                                 .sparse_rows = rows,
                                 .topk = 1.0f,
                                 .query_permutation = q_perm_d.get(),
                                 .key_permutation = k_perm_d.get(),
                                 .rows = {.active_rows = rows}};
          out_spark_d.poison_nan(stream);
          attn::attend(sargs, splan, stream);
          gpu::sync_download(stream);
          out_spark_d.check_guards("spark_100pct");
        }
        const std::vector<__nv_bfloat16> spark100_h = out_spark_d.download();
        const Metrics m_vs_dense = compare_bf16_pair(spark100_h, dense_h);
        if (sc.enabled && sc.mode >= 20.0f) {
          // At sinks=+20, output magnitude is ~1e-6; verify both near-zero and finite.
          require(m_vs_dense.max_abs <= 2e-4, "spark 100% sinks=+20 max_abs=" + std::to_string(m_vs_dense.max_abs));
        } else {
          // FP4 uses E2M1 quantization on Q/K/P/V (slightly different V scaling between dense and spark).
          const double dense_bar = (path == attn::Path::mma_fp4) ? 0.08 : ((path == attn::Path::mma_fp8) ? 2.0e-2 : 2.0e-3);
          require(m_vs_dense.rel_l2 <= dense_bar,
                  "spark 100% vs dense S=" + std::to_string(rows) + " " + sc.name + " path=" +
                      std::to_string(int(path)) + " rel_l2=" + std::to_string(m_vs_dense.rel_l2));
        }

        // 3. Sparse top-k blocks vs FP64 masked+summary oracle (for S >= 257 where >= 4 video tiles exist).
        if (rows >= 257) {
          const float topk = (rows >= 1025) ? 0.25f : 0.50f;
          const attn::spark::Dims sdims = attn::spark::make_dims(rows, rows, k_heads, rows, topk, k_kv_heads);
          const attn::spark::Buffers sbufs = attn::spark::carve(spark_ws_d.get(), sdims);
          const attn::Source src{.q = q_d.get(),
                                 .k = k_d.get(),
                                 .v = v_d.get(),
                                 .row_stride = 1LL * k_heads * k_dim,
                                 .head_stride = k_dim,
                                 .input = attn::Input::normed,
                                 .queries = rows,
                                 .kv_row_stride = 1LL * k_kv_heads * k_dim};
          const attn::SparkArgs sa{.rows = rows,
                                   .heads = k_heads,
                                   .video_tokens = rows,
                                   .topk = topk,
                                   .query_permutation = q_perm_d.get(),
                                   .key_permutation = k_perm_d.get(),
                                   .kv_heads = k_kv_heads,
                                   .sinks = sinks_ptr};
          out_spark_d.poison_nan(stream);
          attn::spark::run_spark_ordered(src, sa, nullptr, spark_ws_d.get(), out_spark_d.get(), path, stream);
          gpu::sync_download(stream);
          out_spark_d.check_guards("spark_sparse");

          const std::vector<__nv_bfloat16> sparse_h = out_spark_d.download();
          std::vector<std::uint16_t> keys_h(sz(k_heads * tiles, tiles));
          std::vector<std::int32_t> kcnt_h(sz(k_heads, tiles));
          std::vector<std::uint32_t> unrt_h(sz(k_heads * tiles, words));
          CUDA_CHECK(cudaMemcpy(keys_h.data(), sbufs.keys, keys_h.size() * sizeof(std::uint16_t),
                                cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(kcnt_h.data(), sbufs.key_count, kcnt_h.size() * sizeof(std::int32_t),
                                cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(unrt_h.data(), sbufs.unrouted, unrt_h.size() * sizeof(std::uint32_t),
                                cudaMemcpyDeviceToHost));

          // Gather sampled GPU outputs matching sample_q_rows (in original query row order!).
          std::vector<__nv_bfloat16> got_sample(sz(sample_q.size(), k_heads * k_dim));
          for (std::size_t qi = 0; qi < sample_q.size(); ++qi) {
            const int pos_q = sample_q[qi];
            for (int h = 0; h < k_heads; ++h) {
              const int eq = q_perm_h[sz(h, rows) + static_cast<std::size_t>(pos_q)];
              const __nv_bfloat16* src_p = sparse_h.data() + (sz(eq, k_heads) + sz(h)) * k_dim;
              __nv_bfloat16* dst_p = got_sample.data() + (qi * k_heads + sz(h)) * k_dim;
              std::copy(src_p, src_p + k_dim, dst_p);
            }
          }

          const std::vector<double> ref_sparse = fp64_spark_gqa_oracle(
              q_h, k_h, v_h, q_perm_h, k_perm_h, keys_h, kcnt_h, unrt_h, rows, k_heads, k_kv_heads, rows,
              sc.enabled ? &sinks_h : nullptr, sample_q);
          const Metrics m_sp = compare_bf16_vs_f64(got_sample, ref_sparse);

          if ((path == attn::Path::mma_int8 || path == attn::Path::mma_fp4) && (sc.mode == 0.0f)) {
            std::printf("spark GQA(S=%4d %-10s path=%s topk=%.2f): 100%%_vs_dense=%.5f | sparse_vs_fp64 rel_l2=%.5f cos=%.6f\n",
                        rows, sc.name, path == attn::Path::mma_fp4 ? "fp4 " : "int8", topk, m_vs_dense.rel_l2,
                        m_sp.rel_l2, m_sp.cos_sim);
          }

          if (sc.enabled && sc.mode >= 20.0f) {
            require(m_sp.max_abs <= 2e-4, "sparse sinks=+20 max_abs=" + std::to_string(m_sp.max_abs));
          } else {
            const double sp_rel_bar = (path == attn::Path::mma_fp4) ? 0.09 : ((path == attn::Path::mma_fp8) ? 2.5e-2 : 5.0e-3);
            const double sp_cos_bar = (path == attn::Path::mma_fp4) ? 0.994 : ((path == attn::Path::mma_fp8) ? 0.9995 : 0.9999);
            require(m_sp.rel_l2 <= sp_rel_bar && m_sp.cos_sim >= sp_cos_bar,
                    "spark sparse vs fp64 S=" + std::to_string(rows) + " " + sc.name + " path=" +
                        std::to_string(int(path)) + " rel_l2=" + std::to_string(m_sp.rel_l2) +
                        " cos=" + std::to_string(m_sp.cos_sim));
          }

          // Mutation kill-proofs + CUDA Graph capture parity on S=257 with active per-head sinks near LSE.
          if (rows == 257 && sc.enabled && sc.mode == 0.0f &&
              (path == attn::Path::mma_int8 || path == attn::Path::mma_fp4)) {
            std::vector<float> active_sinks_h(k_heads);
            const float lse_est = std::log(float(rows));
            for (int h = 0; h < k_heads; ++h) {
              active_sinks_h[static_cast<std::size_t>(h)] = lse_est - 1.5f + 0.05f * float(h);
            }
            const DeviceArray<float> active_sinks_d(active_sinks_h);
            attn::SparkArgs sa_act = sa;
            sa_act.sinks = active_sinks_d.get();
            out_spark_d.poison_nan(stream);
            attn::spark::run_spark_ordered(src, sa_act, nullptr, spark_ws_d.get(), out_spark_d.get(), path, stream);
            gpu::sync_download(stream);
            out_spark_d.check_guards("spark_sparse_active_sinks");
            const std::vector<__nv_bfloat16> act_h = out_spark_d.download();
            CUDA_CHECK(cudaMemcpy(keys_h.data(), sbufs.keys, keys_h.size() * sizeof(std::uint16_t),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(kcnt_h.data(), sbufs.key_count, kcnt_h.size() * sizeof(std::int32_t),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(unrt_h.data(), sbufs.unrouted, unrt_h.size() * sizeof(std::uint32_t),
                                  cudaMemcpyDeviceToHost));
            std::vector<__nv_bfloat16> act_sample(sz(sample_q.size(), k_heads * k_dim));
            for (std::size_t qi = 0; qi < sample_q.size(); ++qi) {
              const int pos_q = sample_q[qi];
              for (int h = 0; h < k_heads; ++h) {
                const int eq = q_perm_h[sz(h, rows) + static_cast<std::size_t>(pos_q)];
                const __nv_bfloat16* src_p = act_h.data() + (sz(eq, k_heads) + sz(h)) * k_dim;
                std::copy(src_p, src_p + k_dim, act_sample.data() + (qi * k_heads + sz(h)) * k_dim);
              }
            }
            const Metrics m_act = compare_bf16_vs_f64(
                act_sample, fp64_spark_gqa_oracle(q_h, k_h, v_h, q_perm_h, k_perm_h, keys_h, kcnt_h, unrt_h, rows,
                                                  k_heads, k_kv_heads, rows, &active_sinks_h, sample_q));
            std::printf("spark GQA(S= 257 active_sinks path=%s topk=0.50): vs_fp64 rel_l2=%.5f cos=%.6f\n",
                        path == attn::Path::mma_fp4 ? "fp4 " : "int8", m_act.rel_l2, m_act.cos_sim);
            const double act_rel_bar = (path == attn::Path::mma_fp4) ? 0.09 : 5.0e-3;
            const double act_cos_bar = (path == attn::Path::mma_fp4) ? 0.994 : 0.9999;
            require(m_act.rel_l2 <= act_rel_bar && m_act.cos_sim >= act_cos_bar,
                    "active_sinks vs fp64 rel_l2=" + std::to_string(m_act.rel_l2));

            const double m_gqa = compare_bf16_vs_f64(
                                     act_sample, fp64_spark_gqa_oracle(q_h, k_h, v_h, q_perm_h, k_perm_h, keys_h, kcnt_h,
                                                                       unrt_h, rows, k_heads, k_kv_heads, rows,
                                                                       &active_sinks_h, sample_q, {.bad_gqa_map = true}))
                                     .rel_l2;
            const double m_omit = compare_bf16_vs_f64(
                                      act_sample, fp64_spark_gqa_oracle(q_h, k_h, v_h, q_perm_h, k_perm_h, keys_h,
                                                                        kcnt_h, unrt_h, rows, k_heads, k_kv_heads, rows,
                                                                        &active_sinks_h, sample_q, {.omit_sinks = true}))
                                      .rel_l2;
            const double m_flip = compare_bf16_vs_f64(
                                      act_sample,
                                      fp64_spark_gqa_oracle(q_h, k_h, v_h, q_perm_h, k_perm_h, keys_h, kcnt_h, unrt_h,
                                                            rows, k_heads, k_kv_heads, rows, &active_sinks_h, sample_q,
                                                            {.flip_sink_sign = true}))
                                      .rel_l2;
            const double m_km = compare_bf16_vs_f64(
                                    act_sample,
                                    fp64_spark_gqa_oracle(q_h, k_h, v_h, q_perm_h, k_perm_h, keys_h, kcnt_h, unrt_h,
                                                          rows, k_heads, k_kv_heads, rows, &active_sinks_h, sample_q,
                                                          {.drop_kmean_shift = true}))
                                    .rel_l2;
            std::printf("mutations(S=257 active_sinks): bad_gqa=%.4f omit_sinks=%.4f flip_sign=%.4f drop_kmean=%.4f\n",
                        m_gqa, m_omit, m_flip, m_km);
            require(m_gqa > 0.3, "bad_gqa_map mutation must fail loudly");
            require(m_omit > 0.3, "omit_sinks mutation must fail loudly");
            require(m_flip > 0.3, "flip_sink_sign mutation must fail loudly");
            require(m_km > 0.2, "drop_kmean_shift mutation must fail loudly");

            verify_graph_capture_parity(
                stream,
                [&] {
                  attn::spark::run_spark_ordered(src, sa_act, nullptr, spark_ws_d.get(), out_spark_d.get(), path,
                                                 stream);
                },
                out_spark_d, [&] { out_spark_d.poison_nan(stream); });
            std::printf("graph capture parity(S=257, Q=64, KV=8, active_sinks, sparse): bit-exact PASS\n");
          }
        } else if (path == attn::Path::mma_int8 && (sc.mode == 0.0f)) {
          // Also check S=65 100%-kept against FP64!
          const attn::spark::Dims sdims = attn::spark::make_dims(rows, rows, k_heads, rows, 1.0f, k_kv_heads);
          const attn::spark::Buffers sbufs = attn::spark::carve(spark_ws_d.get(), sdims);
          std::vector<std::uint16_t> keys_h(sz(k_heads * tiles, tiles));
          std::vector<std::int32_t> kcnt_h(sz(k_heads, tiles));
          std::vector<std::uint32_t> unrt_h(sz(k_heads * tiles, words));
          CUDA_CHECK(cudaMemcpy(keys_h.data(), sbufs.keys, keys_h.size() * sizeof(std::uint16_t),
                                cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(kcnt_h.data(), sbufs.key_count, kcnt_h.size() * sizeof(std::int32_t),
                                cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(unrt_h.data(), sbufs.unrouted, unrt_h.size() * sizeof(std::uint32_t),
                                cudaMemcpyDeviceToHost));
          std::vector<__nv_bfloat16> got_sample(sz(sample_q.size(), k_heads * k_dim));
          for (std::size_t qi = 0; qi < sample_q.size(); ++qi) {
            const int pos_q = sample_q[qi];
            for (int h = 0; h < k_heads; ++h) {
              const int eq = q_perm_h[sz(h, rows) + static_cast<std::size_t>(pos_q)];
              const __nv_bfloat16* src_p = spark100_h.data() + (sz(eq, k_heads) + sz(h)) * k_dim;
              std::copy(src_p, src_p + k_dim, got_sample.data() + (qi * k_heads + sz(h)) * k_dim);
            }
          }
          const std::vector<double> ref65 = fp64_spark_gqa_oracle(
              q_h, k_h, v_h, q_perm_h, k_perm_h, keys_h, kcnt_h, unrt_h, rows, k_heads, k_kv_heads, rows,
              sc.enabled ? &sinks_h : nullptr, sample_q);
          const Metrics m65 = compare_bf16_vs_f64(got_sample, ref65);
          std::printf("spark GQA(S=%4d %-10s path=int8 topk=1.00): 100%%_vs_dense=%.5f | vs_fp64 rel_l2=%.5f cos=%.6f\n",
                      rows, sc.name, m_vs_dense.rel_l2, m65.rel_l2, m65.cos_sim);
          require(m65.rel_l2 <= 5.0e-3 && m65.cos_sim >= 0.9999,
                  "spark S=65 vs fp64 rel_l2=" + std::to_string(m65.rel_l2));
        }
      }
    }
  }
}

void verify_active_prefix_and_poison_tail(const std::vector<__nv_bfloat16>& got, const std::vector<__nv_bfloat16>& full,
                                          int active_rows, int rows, int heads, double max_rel_l2, double min_cos,
                                          bool require_bit_exact, const std::string& label) {
  const std::size_t row_elems = sz(heads, k_dim);
  const std::size_t active_elems = sz(active_rows, row_elems);
  const std::size_t total_elems = sz(rows, row_elems);
  require(got.size() == total_elems && full.size() == total_elems, label + ": size mismatch");
  std::vector<__nv_bfloat16> got_head(got.begin(), got.begin() + static_cast<std::ptrdiff_t>(active_elems));
  std::vector<__nv_bfloat16> full_head(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(active_elems));
  const Metrics m = compare_bf16_pair(got_head, full_head);
  if (require_bit_exact) {
    require(m.max_abs == 0.0, label + ": expected bit-exact active rows, max_abs=" + std::to_string(m.max_abs));
  } else {
    require(m.rel_l2 <= max_rel_l2 && m.cos_sim >= min_cos,
            label + ": rel_l2=" + std::to_string(m.rel_l2) + " cos=" + std::to_string(m.cos_sim));
  }
  for (std::size_t i = active_elems; i < total_elems; ++i) {
    require(std::isnan(bf16::to_f32(got[i])),
            label + ": inactive tail row written at elem " + std::to_string(i));
  }
}

void test_gqa_spark_active_queries(Rng& rng, cudaStream_t stream) {
  constexpr int k_heads = 64;
  constexpr int k_kv_heads = 8;

  const gpu::Facts facts = gpu::read(0);
  const attn::Device dev = gpu::device(facts);
  std::vector<attn::Path> paths = {attn::Path::mma_int8};
  if (facts.has_fp8) paths.push_back(attn::Path::mma_fp8);
  if (facts.has_fp4) paths.push_back(attn::Path::mma_fp4);

  auto fill_qkv = [&](int rows) {
    std::vector<__nv_bfloat16> q_h(sz(rows, k_heads * k_dim));
    std::vector<__nv_bfloat16> k_h(sz(rows, k_kv_heads * k_dim));
    std::vector<__nv_bfloat16> v_h(sz(rows, k_kv_heads * k_dim));
    for (int r = 0; r < rows; ++r) {
      const double phase = 0.027 * double(r);
      for (int h = 0; h < k_heads; ++h) {
        const double hph = 0.19 * double(h);
        for (int d = 0; d < k_dim; ++d) {
          const double val = 0.60 * std::sin(phase + hph + 0.08 * double(d)) + 0.35 * rng.normal();
          q_h[(sz(r, k_heads) + sz(h)) * k_dim + static_cast<std::size_t>(d)] =
              bf16::from_f32<__nv_bfloat16>(float(val));
        }
      }
      for (int kh = 0; kh < k_kv_heads; ++kh) {
        const double kph = 0.37 * double(kh);
        for (int d = 0; d < k_dim; ++d) {
          const double kv = 0.90 + 0.60 * std::cos(phase + kph + 0.08 * double(d)) + 0.35 * rng.normal();
          const double vv = -0.25 + 0.70 * std::sin(phase * 0.5 + kph + 0.11 * double(d)) + 0.25 * rng.normal();
          k_h[(sz(r, k_kv_heads) + sz(kh)) * k_dim + static_cast<std::size_t>(d)] =
              bf16::from_f32<__nv_bfloat16>(float(kv));
          v_h[(sz(r, k_kv_heads) + sz(kh)) * k_dim + static_cast<std::size_t>(d)] =
              bf16::from_f32<__nv_bfloat16>(float(vv));
        }
      }
    }
    return std::tuple{std::move(q_h), std::move(k_h), std::move(v_h)};
  };

  // Parity cases: active_queries > video_tokens (reuse/ref-cache), active_queries == video_tokens (dense_rows == 0),
  // active_queries < video_tokens with non-identity permutation, and dense active_q_rows skip.
  {
    constexpr int rows = 1025;
    constexpr int video_tokens = 512;
    auto [q_h, k_h, v_h] = fill_qkv(rows);
    std::vector<float> sinks_h(k_heads);
    const float lse_est = std::log(float(rows));
    for (int h = 0; h < k_heads; ++h) sinks_h[static_cast<std::size_t>(h)] = lse_est - 1.2f + 0.04f * float(h);

    const std::vector<std::int32_t> id_perm_q = make_identity_perm(k_heads, video_tokens);
    const std::vector<std::int32_t> id_perm_k = make_identity_perm(k_kv_heads, video_tokens);
    const std::vector<std::int32_t> perm_q = make_permuted_rows(rng, k_heads, video_tokens);
    const std::vector<std::int32_t> perm_k = make_permuted_rows(rng, k_kv_heads, video_tokens);

    const DeviceArray<__nv_bfloat16> q_d(q_h), k_d(k_h), v_d(v_h);
    const DeviceArray<float> sinks_d(sinks_h);
    const DeviceArray<std::int32_t> id_pq_d(id_perm_q), id_pk_d(id_perm_k), pq_d(perm_q), pk_d(perm_k);
    auto out_d = DeviceArray<__nv_bfloat16>::guarded(sz(rows, k_heads * k_dim), 4096);

    const std::size_t ws_bytes = std::max(attn::workspace_bytes(attn::Path::mma_int8, rows, k_heads, rows, k_kv_heads),
                                          attn::workspace_bytes(attn::Path::mma_fp4, rows, k_heads, rows, k_kv_heads));
    auto ws_d = DeviceArray<std::byte>::uninit(ws_bytes);

    for (attn::Path path : paths) {
      attn::Args a{};
      a.rows = rows;
      a.heads = k_heads;
      a.device = dev;
      a.path = path;
      a.workspace = ws_d.get();
      a.workspace_bytes = ws_bytes;
      a.out = out_d.get();
      a.q = q_d.get();
      a.k = k_d.get();
      a.v = v_d.get();
      a.kv_rows = rows;
      a.kv_heads = k_kv_heads;
      a.sinks = sinks_d.get();
      a.center_v = false;

      // 1. Spark full vs active_queries=640 (video+audio active, refs/text cached) and active_queries=512 (dense_rows=0).
      const attn::Plan sp_full{.keys = attn::Keys::routed,
                               .sparse_rows = video_tokens,
                               .topk = 0.25f,
                               .query_permutation = id_pq_d.get(),
                               .key_permutation = id_pk_d.get(),
                               .rows = {.active_rows = rows}};
      out_d.poison_nan(stream);
      attn::attend(a, sp_full, stream);
      gpu::sync_download(stream);
      out_d.check_guards("spark_active_full");
      const std::vector<__nv_bfloat16> sp_full_h = out_d.download();

      attn::Plan sp_mid = sp_full;
      sp_mid.rows.active_rows = 640;
      out_d.poison_nan(stream);
      attn::attend(a, sp_mid, stream);
      gpu::sync_download(stream);
      out_d.check_guards("spark_active_640");
      verify_active_prefix_and_poison_tail(out_d.download(), sp_full_h, 640, rows, k_heads, 2.0e-3, 0.99999, false,
                                           "spark_active_640");

      if (path == attn::Path::mma_int8) {
        verify_graph_capture_parity(
            stream, [&] { attn::attend(a, sp_mid, stream); }, out_d, [&] {
              CUDA_CHECK(cudaMemsetAsync(out_d.get(), 0, sz(rows, k_heads * k_dim) * sizeof(__nv_bfloat16), stream));
            });
      }

      attn::Plan sp_zero_dense = sp_full;
      sp_zero_dense.rows.active_rows = video_tokens;
      out_d.poison_nan(stream);
      attn::attend(a, sp_zero_dense, stream);
      gpu::sync_download(stream);
      out_d.check_guards("spark_active_512");
      verify_active_prefix_and_poison_tail(out_d.download(), sp_full_h, video_tokens, rows, k_heads, 0.0, 1.0, true,
                                           "spark_active_512");

      // 2. Spark non-identity permutation with active_queries < video_tokens (matches zeroed-tail Q contract).
      {
        std::vector<__nv_bfloat16> q_zero_h = q_h;
        const __nv_bfloat16 zero_bf16 = bf16::from_f32<__nv_bfloat16>(0.0f);
        for (std::size_t i = sz(256, k_heads * k_dim); i < q_zero_h.size(); ++i) q_zero_h[i] = zero_bf16;
        const DeviceArray<__nv_bfloat16> q_zero_d(q_zero_h);
        attn::Args a_zero = a;
        a_zero.q = q_zero_d.get();
        const attn::Plan sp_perm_full{.keys = attn::Keys::routed,
                                      .sparse_rows = video_tokens,
                                      .topk = 0.25f,
                                      .query_permutation = pq_d.get(),
                                      .key_permutation = pk_d.get(),
                                      .rows = {.active_rows = rows}};
        out_d.poison_nan(stream);
        attn::attend(a_zero, sp_perm_full, stream);
        gpu::sync_download(stream);
        const std::vector<__nv_bfloat16> sp_perm_full_h = out_d.download();

        attn::Plan sp_perm_sub = sp_perm_full;
        sp_perm_sub.rows.active_rows = 256;
        out_d.poison_nan(stream);
        attn::attend(a, sp_perm_sub, stream);
        gpu::sync_download(stream);
        out_d.check_guards("spark_active_perm_256");
        verify_active_prefix_and_poison_tail(out_d.download(), sp_perm_full_h, 256, rows, k_heads, 0.0, 1.0, true,
                                             "spark_active_perm_256");
      }

      // 3. Non-multiple-of-64 video_tokens (500 = 7*64 + 52) with active_rows=500 and active_rows=450.
      {
        constexpr int odd_video = 500;
        const std::vector<std::int32_t> odd_pq_h = make_identity_perm(k_heads, odd_video);
        const std::vector<std::int32_t> odd_pk_h = make_identity_perm(k_kv_heads, odd_video);
        const DeviceArray<std::int32_t> odd_pq_d(odd_pq_h), odd_pk_d(odd_pk_h);
        const attn::Plan odd_full{.keys = attn::Keys::routed,
                                  .sparse_rows = odd_video,
                                  .topk = 0.25f,
                                  .query_permutation = odd_pq_d.get(),
                                  .key_permutation = odd_pk_d.get(),
                                  .rows = {.active_rows = rows}};
        out_d.poison_nan(stream);
        attn::attend(a, odd_full, stream);
        gpu::sync_download(stream);
        const std::vector<__nv_bfloat16> odd_full_h = out_d.download();

        const double odd_rel_bar = (path == attn::Path::mma_fp4) ? 1.5e-2 : 5.0e-3;
        const double odd_cos_bar = (path == attn::Path::mma_fp4) ? 0.9998 : 0.99999;

        attn::Plan odd_500 = odd_full;
        odd_500.rows.active_rows = odd_video;
        out_d.poison_nan(stream);
        attn::attend(a, odd_500, stream);
        gpu::sync_download(stream);
        out_d.check_guards("spark_active_odd_500");
        verify_active_prefix_and_poison_tail(out_d.download(), odd_full_h, odd_video, rows, k_heads, odd_rel_bar,
                                             odd_cos_bar, false, "spark_active_odd_500");

        std::vector<__nv_bfloat16> q_z450_h = q_h;
        const __nv_bfloat16 zero_bf16 = bf16::from_f32<__nv_bfloat16>(0.0f);
        for (std::size_t i = sz(450, k_heads * k_dim); i < q_z450_h.size(); ++i) q_z450_h[i] = zero_bf16;
        const DeviceArray<__nv_bfloat16> q_z450_d(q_z450_h);
        attn::Args a_z450 = a;
        a_z450.q = q_z450_d.get();
        out_d.poison_nan(stream);
        attn::attend(a_z450, odd_full, stream);
        gpu::sync_download(stream);
        const std::vector<__nv_bfloat16> odd_z450_h = out_d.download();

        attn::Plan odd_450 = odd_full;
        odd_450.rows.active_rows = 450;
        out_d.poison_nan(stream);
        attn::attend(a, odd_450, stream);
        gpu::sync_download(stream);
        out_d.check_guards("spark_active_odd_450");
        verify_active_prefix_and_poison_tail(out_d.download(), odd_z450_h, 450, rows, k_heads, odd_rel_bar, odd_cos_bar,
                                             false, "spark_active_odd_450");
      }

      // 4. Dense GQA active_dense_rows launch bound parity + poison tail check.
      const attn::Plan dn_full{.keys = attn::Keys::all, .rows = {.active_rows = rows}};
      out_d.poison_nan(stream);
      attn::attend(a, dn_full, stream);
      gpu::sync_download(stream);
      const std::vector<__nv_bfloat16> dn_full_h = out_d.download();

      const attn::Plan dn_sub{.keys = attn::Keys::all, .rows = {.active_rows = 320}};
      out_d.poison_nan(stream);
      attn::attend(a, dn_sub, stream);
      gpu::sync_download(stream);
      out_d.check_guards("dense_active_320");
      verify_active_prefix_and_poison_tail(out_d.download(), dn_full_h, 320, rows, k_heads, 0.0, 1.0, true,
                                           "dense_active_320");
    }
    std::printf("active_queries parity (Spark 640/512/perm256/odd500+450 + Dense 320 + Graph): PASS\n");
  }

  // Measurable speedup check when active_queries << rows (simulating MAGI-2 --spark on --reuse/--ref-cache on).
  {
    constexpr int rows = 8192;
    constexpr int video_tokens = 2048;
    constexpr int active_queries = 2304;
    const attn::Path path = facts.has_fp8 ? attn::Path::mma_fp8 : attn::Path::mma_int8;
    auto [q_h, k_h, v_h] = fill_qkv(rows);
    const std::vector<float> sinks_h(k_heads, 1.0f);
    const std::vector<std::int32_t> id_pq = make_identity_perm(k_heads, video_tokens);
    const std::vector<std::int32_t> id_pk = make_identity_perm(k_kv_heads, video_tokens);

    const DeviceArray<__nv_bfloat16> q_d(q_h), k_d(k_h), v_d(v_h);
    const DeviceArray<float> sinks_d(sinks_h);
    const DeviceArray<std::int32_t> pq_d(id_pq), pk_d(id_pk);
    auto out_d = DeviceArray<__nv_bfloat16>::uninit(sz(rows, k_heads * k_dim));
    const std::size_t ws_bytes = attn::spark_bytes(rows, k_heads, k_kv_heads);
    auto ws_d = DeviceArray<std::byte>::uninit(ws_bytes);

    attn::Args a{};
    a.rows = rows;
    a.heads = k_heads;
    a.device = dev;
    a.path = path;
    a.workspace = ws_d.get();
    a.workspace_bytes = ws_bytes;
    a.out = out_d.get();
    a.q = q_d.get();
    a.k = k_d.get();
    a.v = v_d.get();
    a.kv_rows = rows;
    a.kv_heads = k_kv_heads;
    a.sinks = sinks_d.get();

    const attn::Plan p_full{.keys = attn::Keys::routed,
                            .sparse_rows = video_tokens,
                            .topk = 0.25f,
                            .query_permutation = pq_d.get(),
                            .key_permutation = pk_d.get(),
                            .rows = {.active_rows = rows}};
    attn::Plan p_active = p_full;
    p_active.rows.active_rows = active_queries;

    auto ev0 = gpu::Event::create(0);
    auto ev1 = gpu::Event::create(0);
    auto bench_us = [&](const attn::Plan& p) {
      for (int w = 0; w < 2; ++w) attn::attend(a, p, stream);
      gpu::sync_download(stream);
      constexpr int k_iters = 5;
      return event_elapsed_us(ev0, ev1, stream, [&] {
               for (int i = 0; i < k_iters; ++i) attn::attend(a, p, stream);
             }) /
             float(k_iters);
    };
    const float full_ms = bench_us(p_full) * 1e-3f;
    const float active_ms = bench_us(p_active) * 1e-3f;
    const float speedup = full_ms / std::max(active_ms, 1e-6f);
    std::printf("spark active_queries speedup (S=%d video=%d active=%d): full=%.2f ms active=%.2f ms (%.2fx)\n",
                rows, video_tokens, active_queries, full_ms, active_ms, speedup);
    require(active_ms < full_ms * 0.70f,
            "spark active_queries tail-row skip must measurably speed up execution");
  }
}

void verify_gqa_perm_bijection(const std::vector<std::int32_t>& k_perm, const std::vector<std::int32_t>& q_perm,
                               int q_heads, int kv_heads, int tokens, bool require_non_identity,
                               const std::string& label) {
  const int group = q_heads / kv_heads;
  require(k_perm.size() == sz(kv_heads, tokens) && q_perm.size() == sz(q_heads, tokens), label + ": perm size mismatch");
  std::vector<std::uint8_t> seen(static_cast<std::size_t>(tokens), 0u);
  int non_id_heads = 0;
  for (int kh = 0; kh < kv_heads; ++kh) {
    std::fill(seen.begin(), seen.end(), 0u);
    int moved = 0;
    const std::int32_t* row = k_perm.data() + sz(kh, tokens);
    for (int t = 0; t < tokens; ++t) {
      const std::int32_t v = row[t];
      require(v >= 0 && v < tokens, label + ": out-of-range key_perm entry");
      require(seen[static_cast<std::size_t>(v)] == 0u, label + ": duplicate key_perm entry");
      seen[static_cast<std::size_t>(v)] = 1u;
      if (v != t) ++moved;
    }
    if (moved > tokens / 4) ++non_id_heads;
  }
  if (require_non_identity) {
    require(non_id_heads == kv_heads, label + ": expected non-identity clustering on all KV heads");
  }
  for (int qh = 0; qh < q_heads; ++qh) {
    const std::int32_t* qrow = q_perm.data() + sz(qh, tokens);
    const std::int32_t* krow = k_perm.data() + sz(qh / group, tokens);
    for (int t = 0; t < tokens; ++t) {
      require(qrow[t] == krow[t], label + ": query_perm[qh] != key_perm[qh/group]");
    }
  }
}

void test_gqa_spark_reblock(Rng& rng, cudaStream_t stream) {
  constexpr int k_heads = 64;
  constexpr int k_kv_heads = 8;
  constexpr int k_sparse = 1280;  // 4 * 16 * 20 >= k_spark_min_sparse_rows (1088)
  constexpr int k_rows = 1408;    // 1280 video + 128 dense tail tokens
  constexpr std::array<int, 3> k_grid = {4, 16, 20};

  const gpu::Facts facts = gpu::read(0);
  const attn::Device dev = gpu::device(facts);
  const attn::Path path = facts.has_fp8 ? attn::Path::mma_fp8 : attn::Path::mma_int8;

  // Fail-closed GQA reblock input guards.
  {
    const std::vector<std::int32_t> samples_h = attn::hilbert_samples(k_grid);
    const DeviceArray<std::int32_t> samples_d(samples_h);
    auto dummy_qkv = DeviceArray<__nv_bfloat16>::zeroed(256);
    auto dummy_ws = DeviceArray<std::byte>::uninit(attn::reblock_bytes(k_sparse, k_kv_heads));
    auto dummy_qp = DeviceArray<std::int32_t>::zeroed(sz(k_heads, k_sparse));
    auto dummy_kp = DeviceArray<std::int32_t>::zeroed(sz(k_kv_heads, k_sparse));
    const attn::Source dummy_src{.q = dummy_qkv.get(), .k = dummy_qkv.get(), .v = dummy_qkv.get(),
                                 .row_stride = 1LL * k_heads * k_dim, .head_stride = k_dim,
                                 .input = attn::Input::normed, .queries = k_rows,
                                 .kv_row_stride = 1LL * k_kv_heads * k_dim};
    const attn::Domain bad_div{.rows = nullptr, .samples = samples_d.get(), .video_tokens = k_sparse,
                               .heads = k_kv_heads, .q_heads = 15};
    require(!error_of([&] {
               attn::reblock(dummy_src, bad_div, nullptr, dummy_ws.get(), dummy_qp.get(), dummy_kp.get(), stream);
             }).empty(),
            "reblock must reject non-divisible q_heads");
    const attn::Domain bad_lt{.rows = nullptr, .samples = samples_d.get(), .video_tokens = k_sparse,
                              .heads = k_kv_heads, .q_heads = 4};
    require(!error_of([&] {
               attn::reblock(dummy_src, bad_lt, nullptr, dummy_ws.get(), dummy_qp.get(), dummy_kp.get(), stream);
             }).empty(),
            "reblock must reject q_heads < heads");
    const attn::Domain ok_gqa{.rows = nullptr, .samples = samples_d.get(), .video_tokens = k_sparse,
                              .heads = k_kv_heads, .q_heads = k_heads};
    require(!error_of([&] {
               attn::reblock(dummy_src, ok_gqa, nullptr, dummy_ws.get(), dummy_qp.get(), dummy_qp.get(), stream);
             }).empty(),
            "reblock must reject aliased query_perm and key_perm in GQA mode");
    auto dummy_k8 = DeviceArray<std::int8_t>::zeroed(256);
    auto dummy_ks = DeviceArray<float>::zeroed(64);
    require(!error_of([&] {
               attn::reblock_chunked(dummy_qkv.get(), dummy_k8.get(), dummy_ks.get(), ok_gqa, dummy_ws.get(),
                                     dummy_kp.get(), stream);
             }).empty(),
            "reblock_chunked must reject q_heads != heads");
  }

  // Build shuffled 16-cluster video keys/values + aligned queries so identity tiles mix all 16 clusters
  // while GQA Spark-Reblock groups coherent keys into 64-token leaves.
  constexpr int k_clusters = 16;
  std::vector<int> cluster_of(k_sparse);
  for (int t = 0; t < k_sparse; ++t) cluster_of[static_cast<std::size_t>(t)] = t % k_clusters;
  for (int i = k_sparse - 1; i > 0; --i) {
    const int j = std::min(i, static_cast<int>(rng.uniform(0.0, static_cast<double>(i + 1))));
    std::swap(cluster_of[static_cast<std::size_t>(i)], cluster_of[static_cast<std::size_t>(j)]);
  }

  std::vector<float> k_proto(sz(k_kv_heads * k_clusters, k_dim));
  std::vector<float> v_proto(sz(k_kv_heads * k_clusters, k_dim));
  for (float& x : k_proto) x = static_cast<float>(rng.normal());
  for (float& x : v_proto) x = static_cast<float>(rng.normal());

  std::vector<__nv_bfloat16> q_h(sz(k_rows, k_heads * k_dim));
  std::vector<__nv_bfloat16> k_h(sz(k_rows, k_kv_heads * k_dim));
  std::vector<__nv_bfloat16> v_h(sz(k_rows, k_kv_heads * k_dim));
  for (int r = 0; r < k_rows; ++r) {
    const int c = (r < k_sparse) ? cluster_of[static_cast<std::size_t>(r)] : (r % k_clusters);
    for (int kh = 0; kh < k_kv_heads; ++kh) {
      const float* kp = k_proto.data() + (sz(kh, k_clusters) + static_cast<std::size_t>(c)) * k_dim;
      const float* vp = v_proto.data() + (sz(kh, k_clusters) + static_cast<std::size_t>(c)) * k_dim;
      for (int d = 0; d < k_dim; ++d) {
        const float kv = 0.75f * kp[d] + 0.12f * static_cast<float>(rng.normal());
        const float vv = 1.8f * vp[d] + 0.10f * static_cast<float>(rng.normal());
        k_h[(sz(r, k_kv_heads) + sz(kh)) * k_dim + static_cast<std::size_t>(d)] = bf16::from_f32<__nv_bfloat16>(kv);
        v_h[(sz(r, k_kv_heads) + sz(kh)) * k_dim + static_cast<std::size_t>(d)] = bf16::from_f32<__nv_bfloat16>(vv);
      }
      for (int g = 0; g < k_heads / k_kv_heads; ++g) {
        const int qh = kh * (k_heads / k_kv_heads) + g;
        for (int d = 0; d < k_dim; ++d) {
          const float qv = 0.75f * kp[d] + 0.15f * static_cast<float>(rng.normal());
          q_h[(sz(r, k_heads) + sz(qh)) * k_dim + static_cast<std::size_t>(d)] = bf16::from_f32<__nv_bfloat16>(qv);
        }
      }
    }
  }

  std::vector<float> sinks_h(k_heads, -2.0f);
  const std::vector<std::int32_t> samples_h = attn::hilbert_samples(k_grid);
  const std::vector<std::int32_t> id_q_h = make_identity_perm(k_heads, k_sparse);
  const std::vector<std::int32_t> id_k_h = make_identity_perm(k_kv_heads, k_sparse);

  const DeviceArray<__nv_bfloat16> q_d(q_h), k_d(k_h), v_d(v_h);
  const DeviceArray<float> sinks_d(sinks_h);
  const DeviceArray<std::int32_t> samples_d(samples_h), id_q_d(id_q_h), id_k_d(id_k_h);
  auto reblock_q_d = DeviceArray<std::int32_t>::guarded(sz(k_heads, k_sparse), 1024);
  auto reblock_k_d = DeviceArray<std::int32_t>::guarded(sz(k_kv_heads, k_sparse), 1024);
  auto out_d = DeviceArray<__nv_bfloat16>::guarded(sz(k_rows, k_heads * k_dim), 4096);

  const std::size_t ws_bytes = attn::workspace_bytes(path, k_rows, k_heads, k_rows, k_kv_heads);
  const std::size_t rb_bytes = attn::reblock_bytes(k_sparse, k_kv_heads);
  require(ws_bytes >= rb_bytes, "GQA workspace_bytes must cover reblock_bytes(sparse, kv_heads)");
  auto ws_d = DeviceArray<std::byte>::uninit(ws_bytes);

  attn::Args a{};
  a.rows = k_rows;
  a.heads = k_heads;
  a.device = dev;
  a.path = path;
  a.workspace = ws_d.get();
  a.workspace_bytes = ws_bytes;
  a.out = out_d.get();
  a.q = q_d.get();
  a.k = k_d.get();
  a.v = v_d.get();
  a.kv_rows = k_rows;
  a.kv_heads = k_kv_heads;
  a.sinks = sinks_d.get();
  a.center_v = false;

  // 1. Exact dense reference.
  {
    attn::Args da = a;
    da.path = (path == attn::Path::mma_int8) ? attn::Path::mma_int8_f16 : path;
    const std::size_t dense_ws = attn::workspace_bytes(da.path, k_rows, k_heads, k_rows, k_kv_heads);
    auto dws = DeviceArray<std::byte>::uninit(dense_ws);
    da.workspace = dws.get();
    da.workspace_bytes = dense_ws;
    out_d.poison_nan(stream);
    attn::attend(da, attn::Plan{.keys = attn::Keys::all, .rows = {.active_rows = k_rows}}, stream);
    gpu::sync_download(stream);
  }
  const std::vector<__nv_bfloat16> dense_h = out_d.download();

  // 2. Identity-order Spark (baseline before #709).
  {
    const attn::Plan p_id{.keys = attn::Keys::routed,
                          .sparse_rows = k_sparse,
                          .topk = 0.25f,
                          .query_permutation = id_q_d.get(),
                          .key_permutation = id_k_d.get(),
                          .rows = {.active_rows = k_rows}};
    out_d.poison_nan(stream);
    attn::attend(a, p_id, stream);
    gpu::sync_download(stream);
  }
  const std::vector<__nv_bfloat16> id_spark_h = out_d.download();

  // 3. GQA Spark-Reblock + routed Spark reusing the exact same workspace.
  const attn::Source rb_src = attn::source(a, k_rows);
  const attn::Domain domain{
      .rows = nullptr,
      .samples = samples_d.get(),
      .video_tokens = k_sparse,
      .heads = k_kv_heads,
      .q_heads = k_heads,
  };
  const attn::Plan p_rb{.keys = attn::Keys::routed,
                        .sparse_rows = k_sparse,
                        .topk = 0.25f,
                        .query_permutation = reblock_q_d.get(),
                        .key_permutation = reblock_k_d.get(),
                        .rows = {.active_rows = k_rows}};
  auto run_reblocked_spark = [&] {
    attn::reblock(rb_src, domain, nullptr, ws_d.get(), reblock_q_d.get(), reblock_k_d.get(), stream);
    attn::attend(a, p_rb, stream);
  };
  out_d.poison_nan(stream);
  run_reblocked_spark();
  gpu::sync_download(stream);
  reblock_q_d.check_guards("gqa_reblock_q_perm");
  reblock_k_d.check_guards("gqa_reblock_k_perm");
  out_d.check_guards("gqa_reblock_out");

  const std::vector<std::int32_t> k_perm_h = reblock_k_d.download();
  const std::vector<std::int32_t> q_perm_h = reblock_q_d.download();
  verify_gqa_perm_bijection(k_perm_h, q_perm_h, k_heads, k_kv_heads, k_sparse, true, "gqa_reblock_1280");

  const std::vector<__nv_bfloat16> rb_spark_h = out_d.download();
  const Metrics m_id = compare_bf16_pair(id_spark_h, dense_h);
  const Metrics m_rb = compare_bf16_pair(rb_spark_h, dense_h);
  std::printf("spark GQA reblock (S=%d sparse=%d Q=64:KV=8 topk=0.25): identity rel_l2=%.5f cos=%.6f -> reblock rel_l2=%.5f cos=%.6f\n",
              k_rows, k_sparse, m_id.rel_l2, m_id.cos_sim, m_rb.rel_l2, m_rb.cos_sim);
  require(m_rb.rel_l2 < m_id.rel_l2 * 0.25 && m_rb.cos_sim > m_id.cos_sim,
          "GQA Spark-Reblock must strictly beat identity Spark (id=" + std::to_string(m_id.rel_l2) +
              ", rb=" + std::to_string(m_rb.rel_l2) + ")");

  // 4. Bit-exact CUDA Graph capture parity for reblock + attend combined.
  verify_graph_capture_parity(stream, run_reblocked_spark, out_d, [&] { out_d.poison_nan(stream); });
  std::printf("graph capture parity (GQA reblock + Spark attend): bit-exact PASS\n");

  // 4b. Non-null permuted domain.rows in GQA mode produces valid bijection + GQA expansion.
  {
    const std::vector<std::int32_t> perm_rows_h = make_permuted_rows(rng, 1, k_sparse);
    const DeviceArray<std::int32_t> perm_rows_d(perm_rows_h);
    attn::Domain dom_rows = domain;
    dom_rows.rows = perm_rows_d.get();
    attn::reblock(rb_src, dom_rows, nullptr, ws_d.get(), reblock_q_d.get(), reblock_k_d.get(), stream);
    gpu::sync_download(stream);
    verify_gqa_perm_bijection(reblock_k_d.download(), reblock_q_d.download(), k_heads, k_kv_heads, k_sparse, true,
                              "gqa_reblock_nonnull_rows");
  }

  // 5. Non-multiple-of-64 sparse_rows (rest > 0 aside path) + NaN-input safety (split_record OOB guard).
  {
    constexpr int k_odd_sparse = 1300;  // 20 * 64 + 20
    const std::vector<std::int32_t> odd_samples_h = attn::hilbert_samples({1, 1, k_odd_sparse});
    const DeviceArray<std::int32_t> odd_samples_d(odd_samples_h);
    auto odd_qp = DeviceArray<std::int32_t>::guarded(sz(k_heads, k_odd_sparse), 1024);
    auto odd_kp = DeviceArray<std::int32_t>::guarded(sz(k_kv_heads, k_odd_sparse), 1024);

    std::vector<__nv_bfloat16> q_nan_h = q_h;
    std::vector<__nv_bfloat16> k_nan_h = k_h;
    const __nv_bfloat16 nan_bf16 = bf16::from_f32<__nv_bfloat16>(std::numeric_limits<float>::quiet_NaN());
    // Poison KV-head 0 entirely with NaN and sprinkle NaNs into KV-head 3 & Q-heads 0..7.
    for (int r = 0; r < k_odd_sparse; ++r) {
      for (int d = 0; d < k_dim; ++d) {
        k_nan_h[(sz(r, k_kv_heads) + 0u) * k_dim + static_cast<std::size_t>(d)] = nan_bf16;
        if ((r & 3) == 0) k_nan_h[(sz(r, k_kv_heads) + 3u) * k_dim + static_cast<std::size_t>(d)] = nan_bf16;
      }
      for (int qh = 0; qh < 8; ++qh) {
        q_nan_h[(sz(r, k_heads) + sz(qh)) * k_dim] = nan_bf16;
      }
    }
    const DeviceArray<__nv_bfloat16> q_nan_d(q_nan_h), k_nan_d(k_nan_h);
    const std::size_t odd_ws_bytes = attn::reblock_bytes(k_odd_sparse, k_kv_heads);
    auto odd_ws = DeviceArray<std::byte>::uninit(odd_ws_bytes);
    const attn::Source nan_src{.q = q_nan_d.get(), .k = k_nan_d.get(), .v = v_d.get(),
                               .row_stride = 1LL * k_heads * k_dim, .head_stride = k_dim,
                               .input = attn::Input::normed, .queries = k_rows,
                               .kv_row_stride = 1LL * k_kv_heads * k_dim};
    const attn::Domain odd_dom{.rows = nullptr, .samples = odd_samples_d.get(), .video_tokens = k_odd_sparse,
                               .heads = k_kv_heads, .q_heads = k_heads};
    attn::reblock(nan_src, odd_dom, nullptr, odd_ws.get(), odd_qp.get(), odd_kp.get(), stream);
    gpu::sync_download(stream);
    odd_qp.check_guards("gqa_reblock_nan_qp");
    odd_kp.check_guards("gqa_reblock_nan_kp");
    verify_gqa_perm_bijection(odd_kp.download(), odd_qp.download(), k_heads, k_kv_heads, k_odd_sparse, false,
                              "gqa_reblock_nan_1300");
    std::printf("reblock NaN-safety + rest>0 bijection (sparse=%d, Q=64:KV=8): PASS\n", k_odd_sparse);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool reblock_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--reblock-only") == 0) reblock_only = true;
  }
  return run_gpu("magi2_spark_gqa_oracle", [&] {
    const std::size_t owned0 = ledger_device_owned_bytes();
    GpuContext ctx;
    Rng rng(0x5A2C60A3ULL);

    // Warm up allocator/context before VramScope check.
    if (!reblock_only) {
      test_router_guards_and_kv_sizing(ctx.stream.get());
    }

    for (const attn::Path p : {attn::Path::mma_int8, attn::Path::mma_fp8, attn::Path::mma_fp4}) {
      for (const int rows : {65, 257, 1025, 1408}) {
        const std::size_t ws = attn::workspace_bytes(p, rows, 64, rows, 8);
        const std::size_t sb = attn::spark_bytes(rows, 64, 8);
        require(ws >= sb, "GQA workspace_bytes must cover spark_bytes for rows=" + std::to_string(rows));
        if (rows >= attn::k_spark_min_sparse_rows) {
          const std::size_t rb = attn::reblock_bytes(rows, 8);
          require(ws >= rb, "GQA workspace_bytes must cover reblock_bytes for rows=" + std::to_string(rows));
        }
      }
    }

    // Pre-warm lazy CUDA module load for sm_120a FP4 kernels before VramScope's 4 MiB cudaMemGetInfo check.
    if (const gpu::Facts f = gpu::read(0); f.has_fp4) {
      constexpr int w_rows = 128, w_heads = 8, w_kv = 2;
      auto wq = DeviceArray<__nv_bfloat16>::zeroed(sz(w_rows, w_heads * k_dim));
      auto wk = DeviceArray<__nv_bfloat16>::zeroed(sz(w_rows, w_kv * k_dim));
      auto wv = DeviceArray<__nv_bfloat16>::zeroed(sz(w_rows, w_kv * k_dim));
      auto wo = DeviceArray<__nv_bfloat16>::zeroed(sz(w_rows, w_heads * k_dim));
      auto wsink = DeviceArray<float>::zeroed(w_heads);
      const std::vector<std::int32_t> idq = make_identity_perm(w_heads, w_rows);
      const std::vector<std::int32_t> idk = make_identity_perm(w_kv, w_rows);
      const DeviceArray<std::int32_t> dpq(idq), dpk(idk);
      const std::size_t wws = attn::workspace_bytes(attn::Path::mma_fp4, w_rows, w_heads, w_rows, w_kv);
      auto dws = DeviceArray<std::byte>::uninit(wws);
      attn::Args wa{};
      wa.rows = w_rows;
      wa.heads = w_heads;
      wa.device = gpu::device(f);
      wa.path = attn::Path::mma_fp4;
      wa.workspace = dws.get();
      wa.workspace_bytes = wws;
      wa.out = wo.get();
      wa.q = wq.get();
      wa.k = wk.get();
      wa.v = wv.get();
      wa.kv_rows = w_rows;
      wa.kv_heads = w_kv;
      wa.sinks = wsink.get();
      attn::attend(wa, attn::Plan{.keys = attn::Keys::all, .rows = {.active_rows = w_rows}}, ctx.stream.get());
      attn::attend(wa,
                   attn::Plan{.keys = attn::Keys::routed,
                              .sparse_rows = w_rows,
                              .topk = 0.5f,
                              .query_permutation = dpq.get(),
                              .key_permutation = dpk.get(),
                              .rows = {.active_rows = w_rows}},
                   ctx.stream.get());
      ctx.sync();
    }

    {
      VramScope vram;
      if (!reblock_only) {
        test_gqa_spark_oracles(rng, ctx.stream.get());
        test_gqa_spark_active_queries(rng, ctx.stream.get());
      }
      test_gqa_spark_reblock(rng, ctx.stream.get());
      ctx.sync();
      vram.check_clean("magi2_spark_gqa_oracle");
    }

    require(ledger_device_owned_bytes() == owned0, "device ledger owned bytes leaked");
    tela::cuda::memory_ledger().verify();
    require(tela::cuda::memory_ledger().snapshot().healthy, "memory ledger unhealthy");
    std::printf("magi2_spark_gqa_oracle: VRAM & ledger verified clean!\n");
  });
}
