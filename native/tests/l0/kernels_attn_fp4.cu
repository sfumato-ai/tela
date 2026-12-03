// L0 CUDA test & microbenchmark for Blackwell sm_120a microscaling FP4 dense attention (`attn::Path::mma_fp4`).
// Verifies numerical accuracy (cos, rel_l2, max_abs, 0 NaN/Inf) of Full NVFP4 and Hybrid NVFP4+FP8 against FP64
// reference and mma_fp8 across realistic diffusion distributions, non-tile-multiple lengths, partial queries,
// launch-shape invariance, and chunked dense attention, then benchmarks ms + TFLOP/s across N=1024..32768.
#include "attn_oracle.h"
#include "check.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/attn/chunked.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::require;

constexpr int k_dim = attn::head_dim;

template <class T>
struct DevBuf {
  T* ptr = nullptr;
  std::size_t count = 0;

  DevBuf() = default;
  explicit DevBuf(std::size_t n) : count(n) {
    if (n > 0) CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T)));
  }
  explicit DevBuf(const std::vector<T>& host) : DevBuf(host.size()) {
    if (count > 0) CUDA_CHECK(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~DevBuf() {
    if (ptr) cudaFree(ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;

  std::vector<T> download() const {
    std::vector<T> out(count);
    if (count > 0) CUDA_CHECK(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
  }
};

struct Rng {
  std::uint64_t state = 0x9E3779B97F4A7C15ull;
  double uniform() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (double(state >> 11) + 0.5) * 0x1p-53;
  }
  float gaussian() {
    return float(std::sqrt(-2.0 * std::log(uniform())) * std::cos(6.283185307179586 * uniform()));
  }
};

enum class Dist { rope_dit, outlier_dit, gaussian };

struct HostCase {
  int heads = 0, rows = 0, queries = 0;
  std::vector<__nv_bfloat16> q, k, v;  // [heads, rows, 128]
  std::vector<std::int32_t> order;     // [heads, rows]
};

HostCase make_case(int heads, int rows, int queries, Dist dist, std::uint64_t seed, bool permute_order = false) {
  HostCase c;
  c.heads = heads;
  c.rows = rows;
  c.queries = queries;
  const std::size_t total = std::size_t(heads) * rows * k_dim;
  c.q.resize(total);
  c.k.resize(total);
  c.v.resize(total);
  c.order.resize(std::size_t(heads) * rows);

  Rng rng{seed};
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) c.order[std::size_t(h) * rows + r] = r;
    if (permute_order) {
      for (int r = rows - 1; r > 0; --r) {
        const int j = int(rng.uniform() * double(r + 1));
        std::swap(c.order[std::size_t(h) * rows + r], c.order[std::size_t(h) * rows + j]);
      }
    }

    // Generate structured low-rank + RoPE-like features per head.
    constexpr int k_rank = 16;
    std::vector<float> proj_qk(k_rank * k_dim), proj_v(k_rank * k_dim), k_bias(k_dim), v_bias(k_dim);
    for (float& x : proj_qk) x = rng.gaussian() * 0.4f;
    for (float& x : proj_v) x = rng.gaussian() * 0.35f;
    for (float& x : k_bias) x = rng.gaussian() * (dist == Dist::outlier_dit ? 1.5f : 0.6f);
    for (float& x : v_bias) x = rng.gaussian() * (dist == Dist::outlier_dit ? 1.2f : 0.4f);

    for (int r = 0; r < rows; ++r) {
      float z[k_rank];
      for (int k = 0; k < k_rank; ++k) z[k] = rng.gaussian();

      float qf[k_dim], kf[k_dim], vf[k_dim];
      float q_ss = 0.f, k_ss = 0.f;
      for (int d = 0; d < k_dim; ++d) {
        float dq = 0.f, dv = 0.f;
        if (dist == Dist::rope_dit) {
          const float freq = float(r) / std::pow(10000.f, float(2 * (d % (k_dim / 2))) / float(k_dim));
          const float pos_f = (d < k_dim / 2) ? std::sin(freq) : std::cos(freq);
          qf[d] = pos_f * 1.1f + rng.gaussian() * 0.75f;
          kf[d] = pos_f * 1.1f + rng.gaussian() * 0.75f + k_bias[d];
          vf[d] = pos_f * 0.5f + rng.gaussian() * 0.5f + v_bias[d];
        } else if (dist == Dist::outlier_dit) {
          for (int k = 0; k < k_rank; ++k) {
            dq += z[k] * proj_qk[k * k_dim + d];
            dv += z[k] * proj_v[k * k_dim + d];
          }
          qf[d] = dq + rng.gaussian() * 0.6f;
          kf[d] = dq + rng.gaussian() * 0.6f + k_bias[d];
          vf[d] = dv + rng.gaussian() * 0.5f + v_bias[d];
        } else {
          qf[d] = rng.gaussian();
          kf[d] = rng.gaussian();
          vf[d] = rng.gaussian();
        }
        q_ss += qf[d] * qf[d];
        k_ss += kf[d] * kf[d];
      }
      const float qr = 1.f / std::sqrt(q_ss / float(k_dim) + 1e-6f);
      const float kr = 1.f / std::sqrt(k_ss / float(k_dim) + 1e-6f);
      const std::size_t off = (std::size_t(h) * rows + r) * k_dim;
      for (int d = 0; d < k_dim; ++d) {
        const float qk_mul = (dist == Dist::outlier_dit && d < 4) ? 3.5f : 1.f;
        const float v_mul = (dist == Dist::outlier_dit && d < 4) ? 5.0f : 1.f;
        c.q[off + d] = __float2bfloat16_rn(qf[d] * qr * qk_mul);
        c.k[off + d] = __float2bfloat16_rn(kf[d] * kr * qk_mul);
        c.v[off + d] = __float2bfloat16_rn(vf[d] * v_mul);
      }
    }
  }
  return c;
}

struct Metrics {
  double cos = 0.0;
  double rel_l2 = 0.0;
  double max_abs = 0.0;
  int non_finite = 0;
};

Metrics compare_against_ref(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref, int heads, int rows,
                            int queries, const std::vector<int>& sample_q) {
  double dot = 0.0, n_g = 0.0, n_r = 0.0, err2 = 0.0, max_e = 0.0;
  int bad = 0;
  const int nq = int(sample_q.size());
  for (int h = 0; h < heads; ++h) {
    for (int qi = 0; qi < nq; ++qi) {
      const int e = sample_q[qi];
      require(e >= 0 && e < queries && queries <= rows, "invalid sample query");
      for (int d = 0; d < k_dim; ++d) {
        const float gv = __bfloat162float(got[(std::size_t(e) * heads + h) * k_dim + d]);
        if (!std::isfinite(gv)) {
          ++bad;
          continue;
        }
        const double rv = ref[(std::size_t(h) * nq + qi) * k_dim + d];
        const double diff = double(gv) - rv;
        dot += double(gv) * rv;
        n_g += double(gv) * double(gv);
        n_r += rv * rv;
        err2 += diff * diff;
        max_e = std::max(max_e, std::abs(diff));
      }
    }
  }
  const double cos = dot / std::sqrt(std::max(n_g * n_r, 1e-30));
  const double rl2 = std::sqrt(err2 / std::max(n_r, 1e-30));
  return {cos, rl2, max_e, bad};
}

std::vector<double> compute_oracle(const HostCase& c, const std::vector<int>& sample_q) {
  const double scale = 1.0 / std::sqrt(double(k_dim));
  const int nq = int(sample_q.size());
  std::vector<double> all(std::size_t(c.heads) * nq * k_dim);
  for (int h = 0; h < c.heads; ++h) {
    const std::size_t off = std::size_t(h) * c.rows * k_dim;
    const std::vector<double> oh = oracle::exact(c.q.data() + off, c.k.data() + off, c.v.data() + off, c.rows, scale, sample_q);
    std::memcpy(all.data() + std::size_t(h) * nq * k_dim, oh.data(), oh.size() * sizeof(double));
  }
  return all;
}

std::vector<__nv_bfloat16> run_path_once(attn::Path path, bool full_pv, const HostCase& c, attn::Shape shape,
                                         const DevBuf<__nv_bfloat16>& dq, const DevBuf<__nv_bfloat16>& dk,
                                         const DevBuf<__nv_bfloat16>& dv, const DevBuf<std::int32_t>& dorder) {
  const attn::Source src{
      .q = dq.ptr,
      .k = dk.ptr,
      .v = dv.ptr,
      .row_stride = k_dim,
      .head_stride = 1LL * c.rows * k_dim,
      .input = attn::Input::normed,
      .queries = c.queries,
  };
  DevBuf<char> ws(attn::dense_bytes(path, c.rows, c.heads));
  const attn::DenseOperands ops = attn::carve_dense(path, ws.ptr, c.rows, c.heads);
  DevBuf<__nv_bfloat16> out(std::size_t(c.rows) * c.heads * k_dim);
  CUDA_CHECK(cudaMemset(out.ptr, 0, out.count * sizeof(__nv_bfloat16)));

  if (path == attn::Path::mma_fp4) {
    attn::prepare_dense_fp4(full_pv, src, dorder.ptr, c.rows, c.heads, ops, nullptr);
    attn::run_dense_fp4(full_pv, src, dorder.ptr, c.rows, c.heads, ops, shape, out.ptr, nullptr);
  } else {
    attn::prepare_dense(path, src, dorder.ptr, c.rows, c.heads, ops, nullptr);
    attn::run_dense(path, src, dorder.ptr, c.rows, c.heads, ops, shape, out.ptr, nullptr);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  return out.download();
}

void verify_slot_bijection() {
  bool seen[attn::tile] = {};
  for (int k = 0; k < attn::tile; ++k) {
    const int s = attn::slot_of_fp4(k);
    require(s >= 0 && s < attn::tile, "slot_of_fp4 out of range");
    require(!seen[s], "slot_of_fp4 collision");
    seen[s] = true;
    require(attn::key_of_fp4(s) == k, "slot_of_fp4/key_of_fp4 inverse mismatch");
  }
}

void test_accuracy(const gpu::Facts& facts) {
  const attn::Device dev = gpu::device(facts);
  struct Spec {
    const char* name;
    int heads, rows, queries;
    Dist dist;
    bool permute;
    double min_cos_full;
    double min_cos_hyb;
  };
  const Spec specs[] = {
      {"rope_dit_1024", 8, 1024, 1024, Dist::rope_dit, false, 0.997, 0.9985},
      {"outlier_dit_1337", 8, 1337, 1337, Dist::outlier_dit, false, 0.995, 0.9975},
      {"partial_perm_257", 4, 257, 193, Dist::rope_dit, true, 0.997, 0.9985},
      {"tiny_edge_17", 2, 17, 17, Dist::rope_dit, false, 0.996, 0.998},
      {"gaussian_1024", 4, 1024, 1024, Dist::gaussian, false, 0.975, 0.985},
  };

  std::printf("\n=== Accuracy Verification (vs FP64 exact oracle) ===\n");
  for (int si = 0; si < int(std::size(specs)); ++si) {
    const Spec& s = specs[si];
    const HostCase c = make_case(s.heads, s.rows, s.queries, s.dist, 0x12345678ull + std::uint64_t(si) * 97ull, s.permute);
    std::vector<int> sample_q;
    const int step = std::max(1, s.queries / 32);
    for (int q = 0; q < s.queries && int(sample_q.size()) < 32; q += step) sample_q.push_back(q);
    const std::vector<double> ref = compute_oracle(c, sample_q);

    DevBuf<__nv_bfloat16> dq(c.q), dk(c.k), dv(c.v);
    DevBuf<std::int32_t> dorder(c.order);

    const auto out_fp8 = run_path_once(attn::Path::mma_fp8, false, c, attn::pick_shape(attn::Path::mma_fp8, dev), dq, dk, dv, dorder);
    const auto out_hyb = run_path_once(attn::Path::mma_fp4, false, c, attn::pick_shape_fp4(dev, false), dq, dk, dv, dorder);
    const auto out_full = run_path_once(attn::Path::mma_fp4, true, c, attn::pick_shape_fp4(dev, true), dq, dk, dv, dorder);

    const Metrics m_fp8 = compare_against_ref(out_fp8, ref, s.heads, s.rows, s.queries, sample_q);
    const Metrics m_hyb = compare_against_ref(out_hyb, ref, s.heads, s.rows, s.queries, sample_q);
    const Metrics m_full = compare_against_ref(out_full, ref, s.heads, s.rows, s.queries, sample_q);

    std::printf("  %-18s (H=%d N=%4d Q=%4d):\n", s.name, s.heads, s.rows, s.queries);
    std::printf("    mma_fp8        : cos=%.6f  rel_l2=%.3e  max_abs=%.3e  nan=%d\n", m_fp8.cos, m_fp8.rel_l2, m_fp8.max_abs, m_fp8.non_finite);
    std::printf("    mma_fp4 hybrid : cos=%.6f  rel_l2=%.3e  max_abs=%.3e  nan=%d\n", m_hyb.cos, m_hyb.rel_l2, m_hyb.max_abs, m_hyb.non_finite);
    std::printf("    mma_fp4 full   : cos=%.6f  rel_l2=%.3e  max_abs=%.3e  nan=%d\n", m_full.cos, m_full.rel_l2, m_full.max_abs, m_full.non_finite);

    require(m_fp8.non_finite == 0 && m_hyb.non_finite == 0 && m_full.non_finite == 0,
            std::string(s.name) + ": non-finite output detected");
    require(m_hyb.cos >= s.min_cos_hyb, std::string(s.name) + ": hybrid fp4 cos too low: " + std::to_string(m_hyb.cos));
    require(m_full.cos >= s.min_cos_full, std::string(s.name) + ": full fp4 cos too low: " + std::to_string(m_full.cos));

    // Verify untouched inactive rows remain 0 when queries < rows.
    if (s.queries < s.rows) {
      for (int e = s.queries; e < s.rows; ++e) {
        for (int i = 0; i < s.heads * k_dim; ++i) {
          const std::size_t idx = std::size_t(e) * s.heads * k_dim + i;
          require(__bfloat162float(out_full[idx]) == 0.f && __bfloat162float(out_hyb[idx]) == 0.f,
                  std::string(s.name) + ": wrote beyond active queries");
        }
      }
    }

    // Launch-shape bit-invariance check on first two cases.
    if (si < 2) {
      for (const attn::Shape sh : std::vector<attn::Shape>{{4, 2}, {4, 3}, {8, 3}, {12, 2}, {12, 3}}) {
        const auto other = run_path_once(attn::Path::mma_fp4, true, c, sh, dq, dk, dv, dorder);
        require(std::memcmp(other.data(), out_full.data(), other.size() * sizeof(__nv_bfloat16)) == 0,
                std::string(s.name) + ": full fp4 shape " + std::to_string(sh.warps) + "x" + std::to_string(sh.stages) + " differs");
      }
      for (const attn::Shape sh : std::vector<attn::Shape>{{4, 2}, {4, 3}, {8, 3}}) {
        const auto other = run_path_once(attn::Path::mma_fp4, false, c, sh, dq, dk, dv, dorder);
        require(std::memcmp(other.data(), out_hyb.data(), other.size() * sizeof(__nv_bfloat16)) == 0,
                std::string(s.name) + ": hybrid fp4 shape " + std::to_string(sh.warps) + "x" + std::to_string(sh.stages) + " differs");
      }
    }
  }
}

void test_chunked_fp4(const gpu::Facts& facts) {
  const int heads = 4, rows = 300;
  const HostCase c = make_case(heads, rows, rows, Dist::rope_dit, 0xCAFEBABEull, false);
  // Build interleaved QKV [rows, 3, heads, 128] + identity q_norm/k_norm + identity RoPE (cos=1, sin=0).
  const std::size_t width = std::size_t(heads) * k_dim;
  std::vector<__nv_bfloat16> qkv(std::size_t(rows) * 3 * width);
  for (int r = 0; r < rows; ++r) {
    for (int h = 0; h < heads; ++h) {
      const std::size_t src_off = (std::size_t(h) * rows + r) * k_dim;
      std::memcpy(qkv.data() + (std::size_t(r) * 3 + 0) * width + h * k_dim, c.q.data() + src_off, k_dim * 2);
      std::memcpy(qkv.data() + (std::size_t(r) * 3 + 1) * width + h * k_dim, c.k.data() + src_off, k_dim * 2);
      std::memcpy(qkv.data() + (std::size_t(r) * 3 + 2) * width + h * k_dim, c.v.data() + src_off, k_dim * 2);
    }
  }
  std::vector<__nv_bfloat16> ones(k_dim, __float2bfloat16_rn(1.f));
  std::vector<__nv_bfloat16> rope(std::size_t(rows) * 192, __float2bfloat16_rn(0.f));
  for (int r = 0; r < rows; ++r) {
    for (int i = 0; i < 48; ++i) {
      rope[std::size_t(r) * 192 + i * 4 + 0] = __float2bfloat16_rn(1.f);  // low: a=1, b=0
      rope[std::size_t(r) * 192 + i * 4 + 3] = __float2bfloat16_rn(1.f);  // high: a=0, b=1
    }
  }

  DevBuf<__nv_bfloat16> d_qkv(qkv), d_norm(ones), d_rope(rope);
  DevBuf<std::int32_t> d_order(c.order);
  DevBuf<char> ws_full(attn::dense_bytes(attn::Path::mma_fp4, rows, heads));
  DevBuf<char> ws_chunk(attn::chunked::dense_workspace_bytes(attn::Path::mma_fp4, rows, heads));
  DevBuf<__nv_bfloat16> out_full(std::size_t(rows) * width), out_chunk(std::size_t(rows) * width);
  DevBuf<float> lagged_km(width), lagged_vp(width), v_peak_next(width);

  const attn::Device dev = gpu::device(facts);
  const attn::Args a{
      .qkv = d_qkv.ptr,
      .q_norm = d_norm.ptr,
      .k_norm = d_norm.ptr,
      .rope = d_rope.ptr,
      .eps = 1e-6f,
      .rows = rows,
      .heads = heads,
      .device = dev,
      .path = attn::Path::mma_fp4,
      .workspace = ws_full.ptr,
      .workspace_bytes = ws_full.count,
      .out = out_full.ptr,
  };
  const attn::Plan plan{.keys = attn::Keys::all, .order = d_order.ptr, .rows = {.active_rows = rows}};
  attn::attend(a, plan, nullptr);

  const attn::chunked::DenseCtx dctx = attn::chunked::dense_begin(
      attn::Path::mma_fp4, rows, rows, heads, false, ws_chunk.ptr, d_order.ptr, d_order.ptr, d_norm.ptr, d_norm.ptr,
      d_rope.ptr, 1e-6f, out_chunk.ptr, lagged_km.ptr, lagged_vp.ptr, v_peak_next.ptr, nullptr);
  constexpr int chunk = 128;
  for (int r0 = 0; r0 < rows; r0 += chunk) {
    const int len = std::min(chunk, rows - r0);
    attn::chunked::dense_consume_chunk(dctx, d_qkv.ptr + std::size_t(r0) * 3 * width, r0, len, nullptr);
  }
  attn::chunked::dense_finish_and_run(dctx, attn::pick_shape(attn::Path::mma_fp4, dev), out_chunk.ptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto h_full = out_full.download();
  const auto h_chunk = out_chunk.download();
  double dot = 0.0, nf = 0.0, nc = 0.0;
  for (std::size_t i = 0; i < h_full.size(); ++i) {
    const float a_v = __bfloat162float(h_full[i]), b_v = __bfloat162float(h_chunk[i]);
    require(std::isfinite(a_v) && std::isfinite(b_v), "chunked fp4 non-finite");
    dot += double(a_v) * double(b_v);
    nf += double(a_v) * double(a_v);
    nc += double(b_v) * double(b_v);
  }
  const double cos = dot / std::sqrt(std::max(nf * nc, 1e-30));
  std::printf("\n=== Chunked Dense FP4 Parity ===\n  chunked vs attend(mma_fp4): cos=%.6f\n", cos);
  require(cos >= 0.996, "chunked dense mma_fp4 diverged from attend(mma_fp4): cos=" + std::to_string(cos));
}

struct Timing {
  double prep_ms = 0.0;
  double kern_ms = 0.0;
  double total_ms = 0.0;
  double tflops = 0.0;
};

Timing time_case(attn::Path path, bool full_pv, attn::Shape shape, int heads, int rows, const DevBuf<__nv_bfloat16>& dq,
                 const DevBuf<__nv_bfloat16>& dk, const DevBuf<__nv_bfloat16>& dv,
                 const DevBuf<std::int32_t>& dorder, int warmup, int iters) {
  const attn::Source src{
      .q = dq.ptr,
      .k = dk.ptr,
      .v = dv.ptr,
      .row_stride = k_dim,
      .head_stride = 1LL * rows * k_dim,
      .input = attn::Input::normed,
      .queries = rows,
  };
  DevBuf<char> ws(attn::dense_bytes(path, rows, heads));
  const attn::DenseOperands ops = attn::carve_dense(path, ws.ptr, rows, heads);
  DevBuf<__nv_bfloat16> out(std::size_t(rows) * heads * k_dim);

  auto launch = [&](cudaEvent_t ev_a, cudaEvent_t ev_b, cudaEvent_t ev_e) {
    if (ev_a) CUDA_CHECK(cudaEventRecord(ev_a));
    if (path == attn::Path::mma_fp4) attn::prepare_dense_fp4(full_pv, src, dorder.ptr, rows, heads, ops, nullptr);
    else attn::prepare_dense(path, src, dorder.ptr, rows, heads, ops, nullptr);
    if (ev_b) CUDA_CHECK(cudaEventRecord(ev_b));
    if (path == attn::Path::mma_fp4) attn::run_dense_fp4(full_pv, src, dorder.ptr, rows, heads, ops, shape, out.ptr, nullptr);
    else attn::run_dense(path, src, dorder.ptr, rows, heads, ops, shape, out.ptr, nullptr);
    if (ev_e) CUDA_CHECK(cudaEventRecord(ev_e));
  };

  for (int i = 0; i < warmup; ++i) launch(nullptr, nullptr, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t a, b, e;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  CUDA_CHECK(cudaEventCreate(&e));
  double prep = 0.0, kern = 0.0;
  for (int i = 0; i < iters; ++i) {
    launch(a, b, e);
    CUDA_CHECK(cudaEventSynchronize(e));
    float ma = 0.f, mb = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ma, a, b));
    CUDA_CHECK(cudaEventElapsedTime(&mb, b, e));
    prep += ma;
    kern += mb;
  }
  CUDA_CHECK(cudaEventDestroy(a));
  CUDA_CHECK(cudaEventDestroy(b));
  CUDA_CHECK(cudaEventDestroy(e));

  prep /= iters;
  kern /= iters;
  const double flops = 4.0 * double(rows) * double(rows) * double(k_dim) * double(heads);
  return {prep, kern, prep + kern, flops / (kern * 1e-3) * 1e-12};
}

HostCase make_bench_case(int heads, int rows, std::uint64_t seed) {
  const int tile_rows = std::min(rows, 1024);
  const HostCase base = make_case(1, tile_rows, tile_rows, Dist::rope_dit, seed, false);
  HostCase c;
  c.heads = heads;
  c.rows = rows;
  c.queries = rows;
  const std::size_t total = std::size_t(heads) * rows * k_dim;
  c.q.resize(total);
  c.k.resize(total);
  c.v.resize(total);
  c.order.resize(std::size_t(heads) * rows);
  for (int h = 0; h < heads; ++h) {
    for (int r = 0; r < rows; ++r) {
      c.order[std::size_t(h) * rows + r] = r;
      const int sr = (r + h * 17) % tile_rows;
      const std::size_t dst = (std::size_t(h) * rows + r) * k_dim;
      const std::size_t src = std::size_t(sr) * k_dim;
      std::memcpy(c.q.data() + dst, base.q.data() + src, k_dim * sizeof(__nv_bfloat16));
      std::memcpy(c.k.data() + dst, base.k.data() + src, k_dim * sizeof(__nv_bfloat16));
      std::memcpy(c.v.data() + dst, base.v.data() + src, k_dim * sizeof(__nv_bfloat16));
    }
  }
  return c;
}

void run_benchmarks(const gpu::Facts& facts) {
  const attn::Device dev = gpu::device(facts);
  const attn::Shape sh_fp8 = attn::pick_shape(attn::Path::mma_fp8, dev);
  const attn::Shape sh_hyb = attn::pick_shape_fp4(dev, false);
  const attn::Shape sh_full = attn::pick_shape_fp4(dev, true);

  struct BenchSpec {
    int heads;
    int rows;
    int iters;
  };
  const BenchSpec specs[] = {
      {8, 1024, 15},
      {8, 4096, 10},
      {8, 16384, 5},
      {8, 32768, 3},
      {42, 30310, 3},  // Exact H3 736x1312 73f video dense attention workload
  };

  std::printf("\n=== Performance Benchmark: mma_fp4 vs mma_fp8 (CUDA events, head_dim=128) ===\n");
  std::printf("%-13s | %-18s | %8s | %8s | %8s | %8s | %7s\n",
              "Shape (H x N)", "Path (W x S)", "Prep ms", "Kern ms", "Tot ms", "TFLOP/s", "Speedup");
  std::printf("--------------+--------------------+----------+----------+----------+----------+--------\n");

  for (const BenchSpec& bs : specs) {
    const HostCase c = make_bench_case(bs.heads, bs.rows, 0x7777ull + std::uint64_t(bs.rows));
    DevBuf<__nv_bfloat16> dq(c.q), dk(c.k), dv(c.v);
    DevBuf<std::int32_t> dorder(c.order);

    const Timing t_fp8 = time_case(attn::Path::mma_fp8, false, sh_fp8, bs.heads, bs.rows, dq, dk, dv, dorder, 2, bs.iters);
    const Timing t_hyb = time_case(attn::Path::mma_fp4, false, sh_hyb, bs.heads, bs.rows, dq, dk, dv, dorder, 2, bs.iters);
    const Timing t_full = time_case(attn::Path::mma_fp4, true, sh_full, bs.heads, bs.rows, dq, dk, dv, dorder, 2, bs.iters);

    char tag[32];
    std::snprintf(tag, sizeof(tag), "%dx%d", bs.heads, bs.rows);
    std::printf("%-13s | mma_fp8 (%2dx%d)      | %8.3f | %8.3f | %8.3f | %8.1f | %6.2fx\n",
                tag, sh_fp8.warps, sh_fp8.stages, t_fp8.prep_ms, t_fp8.kern_ms, t_fp8.total_ms, t_fp8.tflops, 1.0);
    std::printf("%-13s | fp4_hyb (%2dx%d)      | %8.3f | %8.3f | %8.3f | %8.1f | %6.2fx\n",
                tag, sh_hyb.warps, sh_hyb.stages, t_hyb.prep_ms, t_hyb.kern_ms, t_hyb.total_ms, t_hyb.tflops,
                t_fp8.kern_ms / t_hyb.kern_ms);
    std::printf("%-13s | fp4_full(%2dx%d)      | %8.3f | %8.3f | %8.3f | %8.1f | %6.2fx\n",
                tag, sh_full.warps, sh_full.stages, t_full.prep_ms, t_full.kern_ms, t_full.total_ms, t_full.tflops,
                t_fp8.kern_ms / t_full.kern_ms);

    if (bs.heads == 8 && bs.rows == 16384) {
      std::printf("  [shape sweep full_fp4 8x16384]\n");
      for (const attn::Shape sh : std::vector<attn::Shape>{{4, 2}, {4, 3}, {8, 3}, {12, 2}, {12, 3}}) {
        const Timing ts = time_case(attn::Path::mma_fp4, true, sh, bs.heads, bs.rows, dq, dk, dv, dorder, 2, bs.iters);
        std::printf("    shape %2dx%d: kern=%.3f ms (%.1f TFLOP/s, %.2fx vs fp8)\n",
                    sh.warps, sh.stages, ts.kern_ms, ts.tflops, t_fp8.kern_ms / ts.kern_ms);
      }
    }
  }
}

}  // namespace

int main() {
  const gpu::Facts facts = gpu::read(0);
  if (!gpu::supported(attn::Path::mma_fp4, facts)) {
    std::fprintf(stderr, "skipped: mma_fp4 requires Blackwell sm_120/sm_121 (got sm_%d)\n", facts.cc);
    return 77;
  }
  return check::run("kernels_attn_fp4", [&] {
    verify_slot_bijection();
    test_accuracy(facts);
    test_chunked_fp4(facts);
    if (std::getenv("H3_RUN_BENCH")) run_benchmarks(facts);
  });
}
