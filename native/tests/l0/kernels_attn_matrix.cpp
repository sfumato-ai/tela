#include "common/l0_harness.h"
#include "common/quant_stress.h"
#include "core/bf16.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/gqa_prefill.h"
#include "kernels/attn/phases.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
using namespace tela::test::l0;
using check::error_of;
using check::require;

constexpr int k_dim = attn::head_dim;

attn::Device to_attn_device(const gpu::Facts& f) {
  return attn::Device{.sms = f.sms,
                      .smem_per_sm = f.smem_per_sm,
                      .l2 = f.l2,
                      .has_fp8 = f.has_fp8,
                      .has_fp4 = f.has_fp4};
}

bool expect_supported_dense(const gpu::Facts& f, attn::Path path, int heads, int kv_heads) {
  attn::Args a{};
  a.rows = 64;
  a.heads = heads;
  a.kv_heads = kv_heads;
  a.path = path;
  return attn::pick_dense_kernel(to_attn_device(f), a) != attn::DenseKernel::none;
}

bool expect_supported_spark(const gpu::Facts& f, attn::Path path, int heads, int kv_heads) {
  attn::Args a{};
  a.rows = 128;
  a.heads = heads;
  a.kv_heads = kv_heads;
  a.path = path;
  return attn::pick_spark_kernel(to_attn_device(f), a) != attn::SparkKernel::none;
}

std::vector<int> sample_rows(int s) {
  std::vector<int> rows;
  if (s <= 17) {
    for (int i = 0; i < s; ++i) rows.push_back(i);
    return rows;
  }
  for (int r : {0, 1, 15, 31, 32, 63, 64, s / 2, s - 2, s - 1}) {
    if (r >= 0 && r < s && std::find(rows.begin(), rows.end(), r) == rows.end()) rows.push_back(r);
  }
  return rows;
}

double check_dense_oracle(const std::vector<__nv_bfloat16>& q, const std::vector<__nv_bfloat16>& k,
                          const std::vector<__nv_bfloat16>& v, const std::vector<__nv_bfloat16>& got,
                          int q_rows, int kv_rows, int q_heads, int kv_heads, int head_dim, int pos0,
                          bool causal, double tol, const std::string& tag) {
  const int gqa = q_heads / kv_heads;
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
  const auto check_r = sample_rows(q_rows);
  double num = 0.0, den = 0.0;
  std::vector<double> scores(static_cast<std::size_t>(kv_rows));

  for (int qr : check_r) {
    const int qpos = pos0 + qr;
    for (int h = 0; h < q_heads; ++h) {
      const int kvh = h / gqa;
      const __nv_bfloat16* qp = q.data() + sz(qr, q_heads * head_dim) + sz(h, head_dim);
      double mx = -std::numeric_limits<double>::infinity();
      for (int kr = 0; kr < kv_rows; ++kr) {
        if (causal && kr > qpos) {
          scores[sz(kr)] = -std::numeric_limits<double>::infinity();
          continue;
        }
        const __nv_bfloat16* kp = k.data() + sz(kr, kv_heads * head_dim) + sz(kvh, head_dim);
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) dot += to_f64(qp[d]) * to_f64(kp[d]);
        const double sc = dot * scale;
        scores[sz(kr)] = sc;
        mx = std::max(mx, sc);
      }
      double sum = 0.0;
      for (int kr = 0; kr < kv_rows; ++kr) {
        if (scores[sz(kr)] == -std::numeric_limits<double>::infinity()) {
          scores[sz(kr)] = 0.0;
        } else {
          const double e = std::exp(scores[sz(kr)] - mx);
          scores[sz(kr)] = e;
          sum += e;
        }
      }
      const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
      const __nv_bfloat16* gp = got.data() + sz(qr, q_heads * head_dim) + sz(h, head_dim);
      for (int d = 0; d < head_dim; ++d) {
        double acc = 0.0;
        for (int kr = 0; kr < kv_rows; ++kr) {
          if (scores[sz(kr)] == 0.0) continue;
          const __nv_bfloat16* vp = v.data() + sz(kr, kv_heads * head_dim) + sz(kvh, head_dim);
          acc += scores[sz(kr)] * to_f64(vp[d]);
        }
        acc *= inv_sum;
        const double g = to_f64(gp[d]);
        require(std::isfinite(g), tag + ": non-finite output");
        num += (g - acc) * (g - acc);
        den += acc * acc;
      }
    }
  }
  const double rl2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
  require(rl2 <= tol, tag + ": rel_l2=" + std::to_string(rl2) + " > " + std::to_string(tol));
  return rl2;
}

std::vector<__nv_bfloat16> pad_with_nonfinite(const std::vector<__nv_bfloat16>& active, int begin, int rows, int width,
                                              int pad_after) {
  const int total = begin + rows + pad_after;
  std::vector<__nv_bfloat16> full(sz(total, width), __float2bfloat16_rn(0.0f));
  std::vector<std::uint8_t> mask(sz(total, width), 0u);
  for (int r = 0; r < rows; ++r) {
    std::memcpy(full.data() + sz(begin + r, width), active.data() + sz(r, width), sz(width) * sizeof(__nv_bfloat16));
    std::memset(mask.data() + sz(begin + r, width), 1, sz(width));
  }
  fill_masked_nonfinite(std::span<__nv_bfloat16>(full), std::span<const std::uint8_t>(mask));
  return full;
}

int run_dense_matrix(const gpu::Facts& facts, bool fast, cudaStream_t stream, Rng& rng) {
  const std::vector<int> seqs = fast ? std::vector<int>{1, 13, 65, 547} : std::vector<int>{1, 13, 63, 65, 547};
  constexpr int k_heads = 4;
  const attn::Device dev = to_attn_device(facts);
  int cells = 0;

  for (std::size_t si = 0; si < seqs.size(); ++si) {
    const int s = seqs[si];
    const int begin = (si % 2u == 0u) ? 3 : 0;
    const bool wide = (si % 3u == 0u);
    const bool all_zero = (si % 3u == 1u);

    for (int kv_heads : {k_heads, 2}) {
      const int q_w = k_heads * k_dim;
      const int kv_w = kv_heads * k_dim;
      std::vector<__nv_bfloat16> q_h(sz(s, q_w)), k_h(sz(s, kv_w)), v_h(sz(s, kv_w));
      if (all_zero) {
        std::memset(q_h.data(), 0, q_h.size() * sizeof(__nv_bfloat16));
        std::memset(k_h.data(), 0, k_h.size() * sizeof(__nv_bfloat16));
        std::memset(v_h.data(), 0, v_h.size() * sizeof(__nv_bfloat16));
      } else if (wide) {
        fill_wide_range(std::span<__nv_bfloat16>(q_h), 0x1100ull + si);
        fill_wide_range(std::span<__nv_bfloat16>(k_h), 0x2200ull + si);
        fill_wide_range(std::span<__nv_bfloat16>(v_h), 0x3300ull + si);
        for (__nv_bfloat16& x : q_h) x = __float2bfloat16_rn(__bfloat162float(x) * 1.5e-4f);
        for (__nv_bfloat16& x : k_h) x = __float2bfloat16_rn(__bfloat162float(x) * 1.5e-4f);
        for (__nv_bfloat16& x : v_h) x = __float2bfloat16_rn(__bfloat162float(x) * 1.5e-4f);
      } else {
        q_h = randn_bf16(rng, q_h.size(), 0.7);
        k_h = randn_bf16(rng, k_h.size(), 0.7);
        v_h = randn_bf16(rng, v_h.size(), 0.7);
      }

      const auto q_pad = pad_with_nonfinite(q_h, begin, s, q_w, 2);
      const auto k_pad = pad_with_nonfinite(k_h, begin, s, kv_w, 2);
      const auto v_pad = pad_with_nonfinite(v_h, begin, s, kv_w, 2);

      auto dq = DeviceArray<__nv_bfloat16>::guarded(q_pad.size());
      auto dk = DeviceArray<__nv_bfloat16>::guarded(k_pad.size());
      auto dv = DeviceArray<__nv_bfloat16>::guarded(v_pad.size());
      dq.upload(q_pad);
      dk.upload(k_pad);
      dv.upload(v_pad);

      for (attn::Path path : {attn::Path::mma_int8, attn::Path::mma_int8_f16, attn::Path::mma_fp8, attn::Path::mma_fp4}) {
        if (path == attn::Path::mma_int8_f16 && kv_heads != k_heads) continue;
        const bool sup = expect_supported_dense(facts, path, k_heads, kv_heads);
        const std::size_t ws_bytes = std::max<std::size_t>(256u, attn::workspace_bytes(path, s, k_heads, s, kv_heads));
        auto dws = DeviceArray<std::uint8_t>::guarded(ws_bytes);
        auto dout = DeviceArray<__nv_bfloat16>::guarded(sz(begin + s + 2, q_w));
        dout.poison_nan();

        attn::Args a{};
        a.q = dq.get() + sz(begin, q_w);
        a.k = dk.get() + sz(begin, kv_w);
        a.v = dv.get() + sz(begin, kv_w);
        a.rows = s;
        a.kv_rows = s;
        a.heads = k_heads;
        a.kv_heads = kv_heads;
        a.device = dev;
        a.path = path;
        a.workspace = dws.get();
        a.workspace_bytes = ws_bytes;
        a.out = dout.get() + sz(begin, q_w);
        attn::Plan p{};
        p.keys = attn::Keys::all;
        p.rows.active_rows = s;

        if (!sup) {
          const std::string err = error_of([&] { attn::attend(a, p, stream); });
          require(!err.empty(), "unsupported dense attn path must fail fast on sm_" + std::to_string(facts.cc));
          ++cells;
          continue;
        }
        attn::attend(a, p, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        dout.check_guards("dense out");
        dws.check_guards("dense ws");

        const auto full_got = dout.download();
        std::vector<__nv_bfloat16> got(full_got.begin() + std::ptrdiff_t(sz(begin, q_w)),
                                       full_got.begin() + std::ptrdiff_t(sz(begin + s, q_w)));
        const double tol = all_zero ? 1e-6 : ((path == attn::Path::mma_fp4) ? (wide ? 0.38 : 0.18) : (wide ? 0.08 : 0.04));
        check_dense_oracle(q_h, k_h, v_h, got, s, s, k_heads, kv_heads, k_dim, 0, false, tol,
                           "dense s=" + std::to_string(s) + " kvh=" + std::to_string(kv_heads));
        ++cells;
      }
    }
  }
  return cells;
}

int run_gqa_prefill_matrix(bool fast, cudaStream_t stream, Rng& rng) {
  const std::vector<int> seqs = fast ? std::vector<int>{1, 13, 65, 547} : std::vector<int>{1, 13, 63, 65, 547};
  constexpr int k_qh = 8;
  constexpr int k_kvh = 2;
  constexpr int hdim = 256;
  int cells = 0;

  // Unsupported head_dim=128 must fail fast cleanly.
  {
    auto d_dummy = DeviceArray<__nv_bfloat16>::zeroed(sz(16, k_qh * 128));
    const std::string err = error_of([&] {
      kernels::gqa_prefill(kernels::GqaPrefill{.q = d_dummy.get(),
                                               .k = d_dummy.get(),
                                               .v = d_dummy.get(),
                                               .out = d_dummy.get(),
                                               .tokens = 16,
                                               .kv_len = 16,
                                               .pos0 = 0,
                                               .q_heads = k_qh,
                                               .kv_heads = k_kvh,
                                               .head_dim = 128,
                                               .causal = true},
                           stream);
    });
    require(!err.empty(), "gqa_prefill head_dim=128 must fail fast");
    ++cells;
  }

  for (std::size_t si = 0; si < seqs.size(); ++si) {
    const int s = seqs[si];
    const int pos0 = (si % 2u == 1u) ? 7 : 0;
    const int kv_len = pos0 + s;
    const bool all_zero = (si == 1u);
    const bool wide = (si == 2u);

      std::vector<__nv_bfloat16> q_h(sz(s, k_qh * hdim));
      std::vector<__nv_bfloat16> k_h(sz(kv_len, k_kvh * hdim));
      std::vector<__nv_bfloat16> v_h(sz(kv_len, k_kvh * hdim));
      if (all_zero) {
        std::memset(q_h.data(), 0, q_h.size() * sizeof(__nv_bfloat16));
        std::memset(k_h.data(), 0, k_h.size() * sizeof(__nv_bfloat16));
        std::memset(v_h.data(), 0, v_h.size() * sizeof(__nv_bfloat16));
      } else if (wide) {
        fill_wide_range(std::span<__nv_bfloat16>(q_h), 0x5500ull + si);
        fill_wide_range(std::span<__nv_bfloat16>(k_h), 0x6600ull + si);
        fill_wide_range(std::span<__nv_bfloat16>(v_h), 0x7700ull + si);
        for (__nv_bfloat16& x : q_h) x = __float2bfloat16_rn(__bfloat162float(x) * 1.5e-4f);
        for (__nv_bfloat16& x : k_h) x = __float2bfloat16_rn(__bfloat162float(x) * 1.5e-4f);
        for (__nv_bfloat16& x : v_h) x = __float2bfloat16_rn(__bfloat162float(x) * 1.5e-4f);
      } else {
        q_h = randn_bf16(rng, q_h.size(), 0.7);
        k_h = randn_bf16(rng, k_h.size(), 0.7);
        v_h = randn_bf16(rng, v_h.size(), 0.7);
      }

      auto dq = DeviceArray<__nv_bfloat16>::guarded(q_h.size());
      auto dk = DeviceArray<__nv_bfloat16>::guarded(k_h.size());
      auto dv = DeviceArray<__nv_bfloat16>::guarded(v_h.size());
      auto dout = DeviceArray<__nv_bfloat16>::guarded(q_h.size());
      dq.upload(q_h);
      dk.upload(k_h);
      dv.upload(v_h);

      for (bool causal : {true, false}) {
        if (!causal && pos0 > 0) continue;
        dout.poison_nan();
        kernels::gqa_prefill(kernels::GqaPrefill{.q = dq.get(),
                                                 .k = dk.get(),
                                                 .v = dv.get(),
                                                 .out = dout.get(),
                                                 .tokens = s,
                                                 .kv_len = kv_len,
                                                 .pos0 = pos0,
                                                 .q_heads = k_qh,
                                                 .kv_heads = k_kvh,
                                                 .head_dim = hdim,
                                                 .causal = causal},
                             stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        dout.check_guards("gqa out");
        const double tol = all_zero ? 1e-6 : 2e-2;
        check_dense_oracle(q_h, k_h, v_h, dout.download(), s, kv_len, k_qh, k_kvh, hdim, pos0, causal, tol,
                           "gqa s=" + std::to_string(s) + " d=" + std::to_string(hdim) +
                               " pos0=" + std::to_string(pos0));
        ++cells;
      }
  }
  return cells;
}

int run_spark_matrix(const gpu::Facts& facts, bool fast, cudaStream_t stream, Rng& rng) {
  struct SparkCase {
    int rows;
    int sparse_rows;
    int heads;
    int kv_heads;
    bool all_zero;
  };
  const std::vector<SparkCase> cases = fast
                                           ? std::vector<SparkCase>{{129, 128, 4, 4, false},
                                                                    {547, 384, 4, 2, false},
                                                                    {129, 128, 4, 2, true}}
                                           : std::vector<SparkCase>{{129, 128, 4, 4, false},
                                                                    {193, 128, 4, 2, false},
                                                                    {547, 384, 4, 4, false},
                                                                    {547, 384, 4, 2, false},
                                                                    {129, 128, 4, 2, true}};
  const attn::Device dev = to_attn_device(facts);
  int cells = 0;

  // < 2 video tiles (sparse_rows=64) must fail fast cleanly.
  {
    const int s = 65, sp = 64, h = 4, w = h * k_dim;
    auto dq = DeviceArray<__nv_bfloat16>::zeroed(sz(s, w));
    auto dk = DeviceArray<__nv_bfloat16>::zeroed(sz(s, w));
    auto dv = DeviceArray<__nv_bfloat16>::zeroed(sz(s, w));
    auto dout = DeviceArray<__nv_bfloat16>::zeroed(sz(s, w));
    std::vector<std::int32_t> perm(sz(h, sp), 0);
    DeviceArray<std::int32_t> dp(perm);
    const std::size_t ws_b = attn::workspace_bytes(attn::Path::mma_int8, s, h, s, h);
    auto dws = DeviceArray<std::uint8_t>::zeroed(ws_b);
    attn::Args a{};
    a.q = dq.get();
    a.k = dk.get();
    a.v = dv.get();
    a.rows = s;
    a.kv_rows = s;
    a.heads = h;
    a.kv_heads = h;
    a.device = dev;
    a.path = attn::Path::mma_int8;
    a.workspace = dws.get();
    a.workspace_bytes = ws_b;
    a.out = dout.get();
    attn::Plan p{};
    p.keys = attn::Keys::routed;
    p.sparse_rows = sp;
    p.topk = 0.5f;
    p.query_permutation = dp.get();
    p.key_permutation = dp.get();
    p.rows.active_rows = s;
    require(!error_of([&] { attn::attend(a, p, stream); }).empty(),
            "spark with fewer than 2 video tiles must fail fast");
    ++cells;
  }

  for (const SparkCase& sc : cases) {
    const int begin = 3;
    const int q_w = sc.heads * k_dim;
    const int kv_w = sc.kv_heads * k_dim;
    std::vector<__nv_bfloat16> q_h(sz(sc.rows, q_w)), k_h(sz(sc.rows, kv_w)), v_h(sz(sc.rows, kv_w));
    if (sc.all_zero) {
      std::memset(q_h.data(), 0, q_h.size() * sizeof(__nv_bfloat16));
      std::memset(k_h.data(), 0, k_h.size() * sizeof(__nv_bfloat16));
      std::memset(v_h.data(), 0, v_h.size() * sizeof(__nv_bfloat16));
    } else {
      q_h = randn_bf16(rng, q_h.size(), 0.7);
      k_h = randn_bf16(rng, k_h.size(), 0.7);
      v_h = randn_bf16(rng, v_h.size(), 0.7);
    }

    auto dq = DeviceArray<__nv_bfloat16>::guarded(sz(begin + sc.rows + 2, q_w));
    auto dk = DeviceArray<__nv_bfloat16>::guarded(sz(begin + sc.rows + 2, kv_w));
    auto dv = DeviceArray<__nv_bfloat16>::guarded(sz(begin + sc.rows + 2, kv_w));
    dq.upload(pad_with_nonfinite(q_h, begin, sc.rows, q_w, 2));
    dk.upload(pad_with_nonfinite(k_h, begin, sc.rows, kv_w, 2));
    dv.upload(pad_with_nonfinite(v_h, begin, sc.rows, kv_w, 2));

    std::vector<std::int32_t> q_perm(sz(sc.heads, sc.sparse_rows));
    std::vector<std::int32_t> k_perm(sz(sc.kv_heads, sc.sparse_rows));
    for (int h = 0; h < sc.heads; ++h) {
      std::iota(q_perm.begin() + std::ptrdiff_t(sz(h, sc.sparse_rows)),
                q_perm.begin() + std::ptrdiff_t(sz(h + 1, sc.sparse_rows)), 0);
    }
    for (int h = 0; h < sc.kv_heads; ++h) {
      std::iota(k_perm.begin() + std::ptrdiff_t(sz(h, sc.sparse_rows)),
                k_perm.begin() + std::ptrdiff_t(sz(h + 1, sc.sparse_rows)), 0);
    }
    DeviceArray<std::int32_t> d_qp(q_perm), d_kp(k_perm);

    std::vector<__nv_bfloat16> ref_int8;
    for (attn::Path path : {attn::Path::mma_int8, attn::Path::mma_fp8, attn::Path::mma_fp4}) {
      const bool sup = expect_supported_spark(facts, path, sc.heads, sc.kv_heads);
      const std::size_t ws_bytes =
          std::max<std::size_t>(256u, attn::workspace_bytes(path, sc.rows, sc.heads, sc.rows, sc.kv_heads));
      auto dws = DeviceArray<std::uint8_t>::guarded(ws_bytes);
      auto dout = DeviceArray<__nv_bfloat16>::guarded(sz(begin + sc.rows + 2, q_w));
      dout.poison_nan();

      attn::Args a{};
      a.q = dq.get() + sz(begin, q_w);
      a.k = dk.get() + sz(begin, kv_w);
      a.v = dv.get() + sz(begin, kv_w);
      a.rows = sc.rows;
      a.kv_rows = sc.rows;
      a.heads = sc.heads;
      a.kv_heads = sc.kv_heads;
      a.device = dev;
      a.path = path;
      a.workspace = dws.get();
      a.workspace_bytes = ws_bytes;
      a.out = dout.get() + sz(begin, q_w);
      attn::Plan p{};
      p.keys = attn::Keys::routed;
      p.sparse_rows = sc.sparse_rows;
      p.topk = 0.5f;
      p.query_permutation = d_qp.get();
      p.key_permutation = d_kp.get();
      p.rows.active_rows = sc.rows;

      if (!sup) {
        const std::string err = error_of([&] { attn::attend(a, p, stream); });
        require(!err.empty(), "unsupported spark path must fail fast on sm_" + std::to_string(facts.cc));
        ++cells;
        continue;
      }
      attn::attend(a, p, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      dout.check_guards("spark out");
      dws.check_guards("spark ws");

      const auto full_got = dout.download();
      std::vector<__nv_bfloat16> got(full_got.begin() + std::ptrdiff_t(sz(begin, q_w)),
                                     full_got.begin() + std::ptrdiff_t(sz(begin + sc.rows, q_w)));
      for (const __nv_bfloat16& v : got) {
        const float f = __bfloat162float(v);
        require(std::isfinite(f), "spark non-finite output");
        if (sc.all_zero) require(std::fabs(f) <= 1e-6f, "spark all-zero must produce 0");
      }
      if (path == attn::Path::mma_int8) {
        ref_int8 = got;
        // Suffix rows [sparse_rows..rows) attend densely over all keys -> exact FP64 dense oracle check!
        if (!sc.all_zero && sc.rows > sc.sparse_rows) {
          const int suf_n = sc.rows - sc.sparse_rows;
          std::vector<__nv_bfloat16> q_suf(q_h.begin() + std::ptrdiff_t(sz(sc.sparse_rows, q_w)), q_h.end());
          std::vector<__nv_bfloat16> g_suf(got.begin() + std::ptrdiff_t(sz(sc.sparse_rows, q_w)), got.end());
          check_dense_oracle(q_suf, k_h, v_h, g_suf, suf_n, sc.rows, sc.heads, sc.kv_heads, k_dim, 0, false, 0.05,
                             "spark suffix s=" + std::to_string(sc.rows));
        }
      } else if (!sc.all_zero && !ref_int8.empty()) {
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
          const double g = to_f64(got[i]), r = to_f64(ref_int8[i]);
          num += (g - r) * (g - r);
          den += r * r;
        }
        const double rl2 = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
        const double tol = (path == attn::Path::mma_fp4) ? 0.22 : 0.08;
        require(rl2 <= tol, "spark cross-path parity failed rel_l2=" + std::to_string(rl2));
      }
      ++cells;
    }
  }
  return cells;
}

int run_graph_rebind_suite(const gpu::Facts& facts, cudaStream_t stream, Rng& rng) {
  const attn::Device dev = to_attn_device(facts);
  int cells = 0;

  // 1. Dense rebind
  {
    constexpr int s = 65, h = 4, w = h * k_dim;
    DeviceArray<__nv_bfloat16> qa(randn_bf16(rng, sz(s, w), 0.7)), qb(randn_bf16(rng, sz(s, w), 0.7));
    DeviceArray<__nv_bfloat16> k(randn_bf16(rng, sz(s, w), 0.7)), v(randn_bf16(rng, sz(s, w), 0.7));
    DeviceArray<__nv_bfloat16> oa(sz(s, w)), ob(sz(s, w));
    const std::size_t ws_b = attn::workspace_bytes(attn::Path::mma_int8, s, h, s, h);
    DeviceArray<std::uint8_t> ws(ws_b);
    attn::Plan p{};
    p.keys = attn::Keys::all;
    p.rows.active_rows = s;
    check_graph_rebind(
        stream,
        [&](cudaStream_t st, bool use_b) {
          attn::Args a{};
          a.q = use_b ? qb.get() : qa.get();
          a.k = k.get();
          a.v = v.get();
          a.rows = s;
          a.kv_rows = s;
          a.heads = h;
          a.kv_heads = h;
          a.device = dev;
          a.path = attn::Path::mma_int8;
          a.workspace = ws.get();
          a.workspace_bytes = ws_b;
          a.out = use_b ? ob.get() : oa.get();
          attn::attend(a, p, st);
        },
        oa.get(), ob.get(), sz(s, w), "dense_attn_rebind");
    ++cells;
  }

  // 2. GQA prefill rebind
  {
    constexpr int s = 65, qh = 8, kvh = 2, d = 256;
    DeviceArray<__nv_bfloat16> qa(randn_bf16(rng, sz(s, qh * d), 0.7)), qb(randn_bf16(rng, sz(s, qh * d), 0.7));
    DeviceArray<__nv_bfloat16> k(randn_bf16(rng, sz(s, kvh * d), 0.7)), v(randn_bf16(rng, sz(s, kvh * d), 0.7));
    DeviceArray<__nv_bfloat16> oa(sz(s, qh * d)), ob(sz(s, qh * d));
    check_graph_rebind(
        stream,
        [&](cudaStream_t st, bool use_b) {
          kernels::gqa_prefill(kernels::GqaPrefill{.q = use_b ? qb.get() : qa.get(),
                                                   .k = k.get(),
                                                   .v = v.get(),
                                                   .out = use_b ? ob.get() : oa.get(),
                                                   .tokens = s,
                                                   .kv_len = s,
                                                   .pos0 = 0,
                                                   .q_heads = qh,
                                                   .kv_heads = kvh,
                                                   .head_dim = d,
                                                   .causal = true},
                               st);
        },
        oa.get(), ob.get(), sz(s, qh * d), "gqa_prefill_rebind");
    ++cells;
  }

  // 3. Spark rebind
  {
    constexpr int s = 129, sp = 128, h = 4, w = h * k_dim;
    DeviceArray<__nv_bfloat16> qa(randn_bf16(rng, sz(s, w), 0.7)), qb(randn_bf16(rng, sz(s, w), 0.7));
    DeviceArray<__nv_bfloat16> k(randn_bf16(rng, sz(s, w), 0.7)), v(randn_bf16(rng, sz(s, w), 0.7));
    DeviceArray<__nv_bfloat16> oa(sz(s, w)), ob(sz(s, w));
    std::vector<std::int32_t> perm(sz(h, sp));
    for (int hi = 0; hi < h; ++hi) {
      std::iota(perm.begin() + std::ptrdiff_t(sz(hi, sp)), perm.begin() + std::ptrdiff_t(sz(hi + 1, sp)), 0);
    }
    DeviceArray<std::int32_t> dp(perm);
    const std::size_t ws_b = attn::workspace_bytes(attn::Path::mma_int8, s, h, s, h);
    DeviceArray<std::uint8_t> ws(ws_b);
    attn::Plan p{};
    p.keys = attn::Keys::routed;
    p.sparse_rows = sp;
    p.topk = 0.5f;
    p.query_permutation = dp.get();
    p.key_permutation = dp.get();
    p.rows.active_rows = s;
    check_graph_rebind(
        stream,
        [&](cudaStream_t st, bool use_b) {
          attn::Args a{};
          a.q = use_b ? qb.get() : qa.get();
          a.k = k.get();
          a.v = v.get();
          a.rows = s;
          a.kv_rows = s;
          a.heads = h;
          a.kv_heads = h;
          a.device = dev;
          a.path = attn::Path::mma_int8;
          a.workspace = ws.get();
          a.workspace_bytes = ws_b;
          a.out = use_b ? ob.get() : oa.get();
          attn::attend(a, p, st);
        },
        oa.get(), ob.get(), sz(s, w), "spark_attn_rebind");
    ++cells;
  }

  return cells;
}

}  // namespace

int main(int argc, char** argv) {
  bool fast = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--fast") fast = true;
  }
  return test_gpu::run("kernels_attn_matrix", [fast] {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const gpu::Facts facts = gpu::read(dev);
    const gpu::Stream stream = gpu::Stream::create(false);
    Rng rng{0xA77E2026ull};

    const int dense_c = run_dense_matrix(facts, fast, stream.get(), rng);
    const int gqa_c = run_gqa_prefill_matrix(fast, stream.get(), rng);
    const int spark_c = run_spark_matrix(facts, fast, stream.get(), rng);
    const int graph_c = run_graph_rebind_suite(facts, stream.get(), rng);
    std::printf("PASS kernels_attn_matrix (fast=%d, sm_%d): %d dense + %d gqa + %d spark + %d rebind cells\n",
                fast ? 1 : 0, facts.cc, dense_c, gqa_c, spark_c, graph_c);
  });
}
