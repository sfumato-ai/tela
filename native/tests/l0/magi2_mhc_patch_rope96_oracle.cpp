#include "common/l0_harness.h"

#include "core/admission.h"
#include "core/bf16.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/norm/norm.h"
#include "models/magi2/kernels/ops.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace tela::test;
using namespace tela::test::l0;
using namespace test_gpu;
using TestRng = tela::test::l0::Rng;

constexpr double k_sinkhorn_eps = 1e-12;
constexpr int k_sinkhorn_iters = 20;

double to_f64(__nv_bfloat16 v) noexcept { return static_cast<double>(tela::bf16::to_f32(v)); }

double sigmoid_f64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }

double rel_l2_bf16(const std::vector<__nv_bfloat16>& got, const std::vector<double>& ref) {
  TELA_TEST_EQ(got.size(), ref.size());
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double g = to_f64(got[i]);
    TELA_TEST_CHECK(std::isfinite(g));
    const double d = g - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

double rel_l2_f32(const std::vector<float>& got, const std::vector<double>& ref) {
  TELA_TEST_EQ(got.size(), ref.size());
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    TELA_TEST_CHECK(std::isfinite(got[i]));
    const double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

std::size_t ledger_device_owned_bytes() {
  std::size_t total = 0;
  for (const auto& lim : tela::cuda::memory_ledger().snapshot().limits) {
    if (lim.resource.kind == tela::admission::ResourceKind::device) total += lim.account.owned_bytes;
  }
  return total;
}

struct MhcRef {
  std::vector<double> h_post;
  std::vector<double> h_res;
  std::vector<double> inp;
  std::vector<double> s_new;
  double max_row_err = 0.0;
  double max_col_err = 0.0;
};

MhcRef mhc_f64_oracle(const std::vector<__nv_bfloat16>& s, const std::vector<float>& h_logits,
                      const std::vector<__nv_bfloat16>& branch_out, int tokens, int width, bool reverse_sinkhorn) {
  MhcRef r{};
  r.h_post.assign(std::size_t(tokens) * 4u, 0.0);
  r.h_res.assign(std::size_t(tokens) * 16u, 0.0);
  r.inp.assign(std::size_t(tokens) * std::size_t(width), 0.0);
  r.s_new.assign(std::size_t(tokens) * 4u * std::size_t(width), 0.0);

  for (int t = 0; t < tokens; ++t) {
    const float* row = h_logits.data() + std::size_t(t) * 24u;
    double w_pre[4];
    double h_post_bf[4];
    for (int i = 0; i < 4; ++i) {
      w_pre[i] = to_f64(tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(sigmoid_f64(row[i]))));
      const double hp = 2.0 * sigmoid_f64(row[4 + i]);
      r.h_post[std::size_t(t) * 4u + static_cast<std::size_t>(i)] = hp;
      h_post_bf[i] = to_f64(tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(hp)));
    }

    double m[4][4];
    for (int i = 0; i < 4; ++i) {
      double mx = -1e300;
      for (int j = 0; j < 4; ++j) mx = std::max(mx, static_cast<double>(row[8 + i * 4 + j]));
      double sum = 0.0;
      for (int j = 0; j < 4; ++j) {
        m[i][j] = std::exp(static_cast<double>(row[8 + i * 4 + j]) - mx);
        sum += m[i][j];
      }
      for (int j = 0; j < 4; ++j) m[i][j] = m[i][j] / sum + k_sinkhorn_eps;
    }

    for (int it = 0; it < k_sinkhorn_iters; ++it) {
      if (!reverse_sinkhorn) {
        for (int j = 0; j < 4; ++j) {
          const double cs = m[0][j] + m[1][j] + m[2][j] + m[3][j] + k_sinkhorn_eps;
          for (int i = 0; i < 4; ++i) m[i][j] /= cs;
        }
        for (int i = 0; i < 4; ++i) {
          const double rs = m[i][0] + m[i][1] + m[i][2] + m[i][3] + k_sinkhorn_eps;
          for (int j = 0; j < 4; ++j) m[i][j] /= rs;
        }
      } else {
        for (int i = 0; i < 4; ++i) {
          const double rs = m[i][0] + m[i][1] + m[i][2] + m[i][3] + k_sinkhorn_eps;
          for (int j = 0; j < 4; ++j) m[i][j] /= rs;
        }
        for (int j = 0; j < 4; ++j) {
          const double cs = m[0][j] + m[1][j] + m[2][j] + m[3][j] + k_sinkhorn_eps;
          for (int i = 0; i < 4; ++i) m[i][j] /= cs;
        }
      }
    }

    double m_bf[4][4];
    for (int i = 0; i < 4; ++i) {
      double rs = 0.0;
      for (int j = 0; j < 4; ++j) {
        rs += m[i][j];
        r.h_res[std::size_t(t) * 16u + static_cast<std::size_t>(i * 4 + j)] = m[i][j];
        m_bf[i][j] = to_f64(tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(m[i][j])));
      }
      r.max_row_err = std::max(r.max_row_err, std::abs(rs - 1.0));
    }
    for (int j = 0; j < 4; ++j) {
      const double cs = m[0][j] + m[1][j] + m[2][j] + m[3][j];
      r.max_col_err = std::max(r.max_col_err, std::abs(cs - 1.0));
    }

    for (int c = 0; c < width; ++c) {
      double acc = 0.0;
      double sv[4];
      for (int k = 0; k < 4; ++k) {
        sv[k] = to_f64(s[(std::size_t(t) * 4u + static_cast<std::size_t>(k)) * std::size_t(width) +
                         static_cast<std::size_t>(c)]);
        acc += w_pre[k] * sv[k];
      }
      r.inp[std::size_t(t) * std::size_t(width) + static_cast<std::size_t>(c)] = acc;
      const double bo = to_f64(branch_out[std::size_t(t) * std::size_t(width) + static_cast<std::size_t>(c)]);
      for (int i = 0; i < 4; ++i) {
        const double sn =
            m_bf[i][0] * sv[0] + m_bf[i][1] * sv[1] + m_bf[i][2] * sv[2] + m_bf[i][3] * sv[3] + h_post_bf[i] * bo;
        r.s_new[(std::size_t(t) * 4u + static_cast<std::size_t>(i)) * std::size_t(width) +
                static_cast<std::size_t>(c)] = sn;
      }
    }
  }
  return r;
}

void test_mhc_oracle(const GpuContext& ctx) {
  TestRng rng(0x4D484330ULL);
  const std::array<int, 4> seq_lens = {1, 31, 65, 257};
  const std::array<int, 2> widths = {64, 67};

  for (int width : widths) {
    for (int tokens : seq_lens) {
      for (float logit_range : {2.0f, 30.0f}) {
        std::vector<__nv_bfloat16> h_s(std::size_t(tokens) * 4u * std::size_t(width));
        std::vector<__nv_bfloat16> h_bo(std::size_t(tokens) * std::size_t(width));
        std::vector<float> h_logits(std::size_t(tokens) * 24u);
        for (auto& v : h_s) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal()));
        for (auto& v : h_bo) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal()));
        for (auto& v : h_logits) v = static_cast<float>(rng.uniform(-logit_range, logit_range));

        const MhcRef ref = mhc_f64_oracle(h_s, h_logits, h_bo, tokens, width, false);
        if (logit_range <= 2.0f) {
          TELA_TEST_CHECK(ref.max_row_err <= 1e-4);
          TELA_TEST_CHECK(ref.max_col_err <= 1e-4);
        }

        auto d_s = DeviceArray<__nv_bfloat16>::guarded(h_s.size(), 4096);
        auto d_logits = DeviceArray<float>::guarded(h_logits.size(), 4096);
        auto d_bo = DeviceArray<__nv_bfloat16>::guarded(h_bo.size(), 4096);
        auto d_hpost = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tokens) * 4u, 4096);
        auto d_hres = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tokens) * 16u, 4096);
        auto d_inp = DeviceArray<__nv_bfloat16>::guarded(h_bo.size(), 4096);
        auto d_sout = DeviceArray<__nv_bfloat16>::guarded(h_s.size(), 4096);
        d_hpost.poison_nan();
        d_hres.poison_nan();
        d_inp.poison_nan();
        d_sout.poison_nan();
        d_s.upload(h_s);
        d_logits.upload(h_logits);
        d_bo.upload(h_bo);

        tela::magi2::ops::mhc_pre(d_s.get(), d_logits.get(), d_hpost.get(), d_hres.get(), d_inp.get(), tokens, width,
                                  ctx.stream.get());
        tela::magi2::ops::mhc_post(d_s.get(), d_bo.get(), d_hpost.get(), d_hres.get(), d_sout.get(), tokens, width,
                                   ctx.stream.get());
        ctx.sync();

        d_s.check_guards("mhc.s");
        d_logits.check_guards("mhc.logits");
        d_bo.check_guards("mhc.bo");
        d_hpost.check_guards("mhc.hpost");
        d_hres.check_guards("mhc.hres");
        d_inp.check_guards("mhc.inp");
        d_sout.check_guards("mhc.sout");

        const auto g_hpost = d_hpost.download();
        const auto g_hres = d_hres.download();
        const auto g_inp = d_inp.download();
        const auto g_sout = d_sout.download();

        const double e_post = rel_l2_bf16(g_hpost, ref.h_post);
        const double e_res = rel_l2_bf16(g_hres, ref.h_res);
        const double e_inp = rel_l2_bf16(g_inp, ref.inp);
        const double e_sout = rel_l2_bf16(g_sout, ref.s_new);
        TELA_TEST_CHECK(e_post <= 2e-3);
        TELA_TEST_CHECK(e_res <= 2e-3);
        TELA_TEST_CHECK(e_inp <= 2e-3);
        TELA_TEST_CHECK(e_sout <= 2e-3);

        // Verify in-place mhc_post (s_out == s_in) is bit-exact with out-of-place.
        auto d_sinplace = DeviceArray<__nv_bfloat16>::guarded(h_s.size(), 4096);
        d_sinplace.upload(h_s);
        tela::magi2::ops::mhc_post(d_sinplace.get(), d_bo.get(), d_hpost.get(), d_hres.get(), d_sinplace.get(), tokens,
                                   width, ctx.stream.get());
        ctx.sync();
        const auto g_sinplace = d_sinplace.download();
        TELA_TEST_CHECK(std::memcmp(g_sinplace.data(), g_sout.data(), g_sout.size() * sizeof(__nv_bfloat16)) == 0);

        if (width == 64 && tokens == 65 && logit_range == 30.0f) {
          std::printf("mhc(S=%d, W=%d, logits=+-%.0f): res=%.5f inp=%.5f sout=%.5f\n", tokens, width, logit_range,
                      e_res, e_inp, e_sout);
          const MhcRef mut = mhc_f64_oracle(h_s, h_logits, h_bo, tokens, width, true);
          const double mut_err = rel_l2_bf16(g_hres, mut.h_res);
          // Also check zero-iter (raw softmax, skipping Sinkhorn) kills > 0.2!
          std::vector<double> no_sinkhorn(std::size_t(tokens) * 16u, 0.0);
          for (int t = 0; t < tokens; ++t) {
            const float* row = h_logits.data() + std::size_t(t) * 24u;
            for (int i = 0; i < 4; ++i) {
              double mx = -1e300;
              for (int j = 0; j < 4; ++j) mx = std::max(mx, static_cast<double>(row[8 + i * 4 + j]));
              double sum = 0.0;
              for (int j = 0; j < 4; ++j) sum += std::exp(static_cast<double>(row[8 + i * 4 + j]) - mx);
              for (int j = 0; j < 4; ++j) {
                no_sinkhorn[std::size_t(t) * 16u + static_cast<std::size_t>(i * 4 + j)] =
                    std::exp(static_cast<double>(row[8 + i * 4 + j]) - mx) / sum;
              }
            }
          }
          const double mut_skip = rel_l2_bf16(g_hres, no_sinkhorn);
          std::printf("mutations: reverse_sinkhorn=%.4f (>0.015) skip_sinkhorn=%.4f (>0.2)\n", mut_err, mut_skip);
          TELA_TEST_CHECK(mut_err > 0.015);
          TELA_TEST_CHECK(mut_skip > 0.2);

          verify_graph_capture_parity(
              ctx.stream.get(),
              [&] {
                tela::magi2::ops::mhc_pre(d_s.get(), d_logits.get(), d_hpost.get(), d_hres.get(), d_inp.get(), tokens,
                                          width, ctx.stream.get());
                tela::magi2::ops::mhc_post(d_s.get(), d_bo.get(), d_hpost.get(), d_hres.get(), d_sout.get(), tokens,
                                           width, ctx.stream.get());
              },
              d_sout, [] {});
        }
      }
    }
  }
}

void test_rope96_oracle(const GpuContext& ctx) {
  TestRng rng(0x524F5045ULL);
  constexpr int rows = 73;
  constexpr int heads = 8;
  constexpr int head_dim = 128;

  std::vector<float> h_coords(std::size_t(rows) * 10u, 0.0f);
  for (int r = 0; r < rows; ++r) {
    float* c = h_coords.data() + std::size_t(r) * 10u;
    c[0] = static_cast<float>(r % 17);
    c[1] = static_cast<float>(r % 5) * 2.5f;
    c[2] = static_cast<float>(r % 7);
    c[3] = static_cast<float>(r % 9);
    c[4] = 5.0f;
    c[5] = 7.0f;
    c[6] = 9.0f;
    c[7] = (r == 0) ? 1.0f : ((r == 1) ? 4.0f : 5.0f);
    c[8] = (r == 0) ? 1.0f : ((r == 1) ? 4.0f : 7.0f);
    c[9] = (r == 0) ? 1.0f : ((r == 1) ? 4.0f : 9.0f);
    if (r == 0 || r == 1) {
      c[4] = 1.0f;
      c[5] = 1.0f;
      c[6] = 1.0f;
    }
  }

  std::vector<double> rope_ref(std::size_t(rows) * 96u, 0.0);
  for (int r = 0; r < rows; ++r) {
    const float* c = h_coords.data() + std::size_t(r) * 10u;
    double pos[4];
    pos[0] = static_cast<double>(c[0]);
    for (int a = 0; a < 3; ++a) {
      const double sz = static_cast<double>(c[4 + a]);
      const double rf = static_cast<double>(c[7 + a]);
      const double sc = (sz == 1.0) ? 1.0 : ((rf - 1.0) / (sz - 1.0));
      const double ctr = (a == 0) ? 0.0 : ((sz - 1.0) * 0.5);
      pos[1 + a] = (static_cast<double>(c[1 + a]) - ctr) * sc;
    }
    for (int axis = 0; axis < 4; ++axis) {
      for (int k = 0; k < 12; ++k) {
        const double freq = 1.0 / std::pow(10000.0, static_cast<double>(k) / 12.0);
        const double ang = pos[axis] * freq;
        rope_ref[std::size_t(r) * 96u + static_cast<std::size_t>(axis * 12 + k)] = std::sin(ang);
        rope_ref[std::size_t(r) * 96u + 48u + static_cast<std::size_t>(axis * 12 + k)] = std::cos(ang);
      }
    }
  }

  auto d_coords = DeviceArray<float>::guarded(h_coords.size(), 4096);
  auto d_rope = DeviceArray<float>::guarded(rope_ref.size(), 4096);
  d_rope.poison_nan();
  d_coords.upload(h_coords);
  tela::magi2::ops::compute_fourier_rope96(d_coords.get(), d_rope.get(), rows, true, ctx.stream.get());
  ctx.sync();
  d_coords.check_guards("rope96.coords");
  d_rope.check_guards("rope96.rope");
  const auto g_rope = d_rope.download();
  const double rope_err = rel_l2_f32(g_rope, rope_ref);
  std::printf("compute_fourier_rope96: rel_l2=%.6f\n", rope_err);
  TELA_TEST_CHECK(rope_err <= 1e-5);

  std::vector<__nv_bfloat16> h_x(std::size_t(rows) * heads * head_dim);
  for (std::size_t i = 0; i < h_x.size(); ++i) {
    const float v = static_cast<float>(rng.normal());
    h_x[i] = tela::bf16::from_f32<__nv_bfloat16>(v);
  }
  // Inject explicit -0.0 (0x8000) and distinct bit patterns into [96:128] to prove bit-exact preservation!
  for (int slot = 0; slot < rows * heads; ++slot) {
    auto* raw = reinterpret_cast<std::uint16_t*>(h_x.data() + std::size_t(slot) * head_dim);
    raw[96] = 0x8000u;
    raw[97] = 0x0000u;
    raw[127] = static_cast<std::uint16_t>(0x3F80u | (slot & 0x7Fu));
  }

  std::vector<double> x_rot_ref(std::size_t(rows) * heads * 96u, 0.0);
  std::vector<double> x_swap_mut(std::size_t(rows) * heads * 96u, 0.0);
  for (int r = 0; r < rows; ++r) {
    for (int h = 0; h < heads; ++h) {
      const std::size_t base = (std::size_t(r) * heads + static_cast<std::size_t>(h)) * head_dim;
      const std::size_t rbase = (std::size_t(r) * heads + static_cast<std::size_t>(h)) * 96u;
      for (int d = 0; d < 48; ++d) {
        const double s = rope_ref[std::size_t(r) * 96u + static_cast<std::size_t>(d)];
        const double c = rope_ref[std::size_t(r) * 96u + 48u + static_cast<std::size_t>(d)];
        const double x1 = to_f64(h_x[base + static_cast<std::size_t>(d)]);
        const double x2 = to_f64(h_x[base + 48u + static_cast<std::size_t>(d)]);
        x_rot_ref[rbase + static_cast<std::size_t>(d)] = x1 * c - x2 * s;
        x_rot_ref[rbase + 48u + static_cast<std::size_t>(d)] = x2 * c + x1 * s;
        x_swap_mut[rbase + static_cast<std::size_t>(d)] = x1 * s - x2 * c;
        x_swap_mut[rbase + 48u + static_cast<std::size_t>(d)] = x2 * s + x1 * c;
      }
    }
  }

  auto d_x = DeviceArray<__nv_bfloat16>::guarded(h_x.size(), 4096);
  auto d_out = DeviceArray<__nv_bfloat16>::guarded(h_x.size(), 4096);
  d_out.poison_nan();
  d_x.upload(h_x);
  tela::magi2::ops::apply_rope96(d_x.get(), d_rope.get(), d_out.get(), rows, heads, head_dim, ctx.stream.get());
  ctx.sync();
  d_x.check_guards("rope96.x");
  d_out.check_guards("rope96.out");
  const auto g_out = d_out.download();

  std::vector<__nv_bfloat16> g_rot(std::size_t(rows) * heads * 96u);
  for (int slot = 0; slot < rows * heads; ++slot) {
    const std::size_t base = std::size_t(slot) * head_dim;
    std::memcpy(g_rot.data() + std::size_t(slot) * 96u, g_out.data() + base, 96u * sizeof(__nv_bfloat16));
    // [96:128] MUST be bit-exact untouched (memcmp == 0), including -0.0!
    TELA_TEST_CHECK(std::memcmp(g_out.data() + base + 96u, h_x.data() + base + 96u, 32u * sizeof(__nv_bfloat16)) == 0);
  }
  const double rot_err = rel_l2_bf16(g_rot, x_rot_ref);
  const double mut_err = rel_l2_bf16(g_rot, x_swap_mut);
  std::printf("apply_rope96: [0:96] rel_l2=%.6f | [96:128] bit-exact=YES | mutation(swap_sin_cos)=%.4f\n", rot_err,
              mut_err);
  TELA_TEST_CHECK(rot_err <= 3e-3);
  TELA_TEST_CHECK(mut_err > 0.5);

  // qkv_rope96_bf16 with non-identity bijection perm vs FP64 oracle (Q, K, and bit-exact V).
  std::vector<std::int32_t> h_rperm(rows);
  for (int i = 0; i < rows; ++i) h_rperm[static_cast<std::size_t>(i)] = (i * 17) % rows;
  const int kv_heads = 2;
  const int total_heads = heads + 2 * kv_heads;
  std::vector<__nv_bfloat16> h_qkv_mod(std::size_t(rows) * total_heads * head_dim);
  std::vector<__nv_bfloat16> h_k_seq(std::size_t(rows) * kv_heads * head_dim);
  std::vector<__nv_bfloat16> h_v_seq(std::size_t(rows) * kv_heads * head_dim);
  for (auto& v : h_k_seq) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal()));
  for (auto& v : h_v_seq) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal()));
  for (int m = 0; m < rows; ++m) {
    const int seq = h_rperm[static_cast<std::size_t>(m)];
    __nv_bfloat16* row_dst = h_qkv_mod.data() + std::size_t(m) * total_heads * head_dim;
    std::memcpy(row_dst, h_x.data() + std::size_t(seq) * heads * head_dim,
                std::size_t(heads) * head_dim * sizeof(__nv_bfloat16));
    std::memcpy(row_dst + std::size_t(heads) * head_dim, h_k_seq.data() + std::size_t(seq) * kv_heads * head_dim,
                std::size_t(kv_heads) * head_dim * sizeof(__nv_bfloat16));
    std::memcpy(row_dst + std::size_t(heads + kv_heads) * head_dim,
                h_v_seq.data() + std::size_t(seq) * kv_heads * head_dim,
                std::size_t(kv_heads) * head_dim * sizeof(__nv_bfloat16));
  }
  std::vector<float> h_nw(head_dim);
  std::vector<float> h_knw(head_dim);
  for (int d = 0; d < head_dim; ++d) {
    h_nw[static_cast<std::size_t>(d)] = static_cast<float>(0.5 + rng.uniform());
    h_knw[static_cast<std::size_t>(d)] = static_cast<float>(0.5 + rng.uniform());
  }

  auto make_norm_rope_ref = [&](const std::vector<__nv_bfloat16>& seq_in, const std::vector<float>& nw, int n_heads) {
    std::vector<double> ref(seq_in.size(), 0.0);
    for (int r = 0; r < rows; ++r) {
      for (int h = 0; h < n_heads; ++h) {
        const std::size_t base = (std::size_t(r) * n_heads + static_cast<std::size_t>(h)) * head_dim;
        double sum_sq = 0.0;
        for (int d = 0; d < head_dim; ++d) {
          const double v = to_f64(seq_in[base + static_cast<std::size_t>(d)]);
          sum_sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(head_dim) + 1e-6);
        for (int d = 0; d < 48; ++d) {
          const double s = rope_ref[std::size_t(r) * 96u + static_cast<std::size_t>(d)];
          const double c = rope_ref[std::size_t(r) * 96u + 48u + static_cast<std::size_t>(d)];
          const double x1 = to_f64(seq_in[base + static_cast<std::size_t>(d)]) * inv * nw[static_cast<std::size_t>(d)];
          const double x2 =
              to_f64(seq_in[base + 48u + static_cast<std::size_t>(d)]) * inv * nw[48u + static_cast<std::size_t>(d)];
          ref[base + static_cast<std::size_t>(d)] = x1 * c - x2 * s;
          ref[base + 48u + static_cast<std::size_t>(d)] = x2 * c + x1 * s;
        }
        for (int d = 96; d < head_dim; ++d) {
          ref[base + static_cast<std::size_t>(d)] =
              to_f64(seq_in[base + static_cast<std::size_t>(d)]) * inv * nw[static_cast<std::size_t>(d)];
        }
      }
    }
    return ref;
  };
  const std::vector<double> q_scat_ref = make_norm_rope_ref(h_x, h_nw, heads);
  const std::vector<double> k_scat_ref = make_norm_rope_ref(h_k_seq, h_knw, kv_heads);

  auto d_rperm = DeviceArray<std::int32_t>::guarded(rows, 4096);
  auto d_nw = DeviceArray<float>::guarded(head_dim, 4096);
  auto d_knw = DeviceArray<float>::guarded(head_dim, 4096);
  auto d_qkv_mod = DeviceArray<__nv_bfloat16>::guarded(h_qkv_mod.size(), 4096);
  auto d_q_scat = DeviceArray<__nv_bfloat16>::guarded(h_x.size(), 4096);
  auto d_k_scat = DeviceArray<__nv_bfloat16>::guarded(h_k_seq.size(), 4096);
  auto d_v_scat = DeviceArray<__nv_bfloat16>::guarded(h_v_seq.size(), 4096);
  d_rperm.upload(h_rperm);
  d_nw.upload(h_nw);
  d_knw.upload(h_knw);
  d_qkv_mod.upload(h_qkv_mod);
  d_q_scat.poison_nan(ctx.stream.get());
  d_k_scat.poison_nan(ctx.stream.get());
  d_v_scat.poison_nan(ctx.stream.get());
  tela::magi2::ops::qkv_rope96_bf16(d_qkv_mod.get(), d_nw.get(), d_knw.get(), d_rope.get(), d_rperm.get(),
                                                 d_q_scat.get(), d_k_scat.get(), d_v_scat.get(), rows, rows, heads,
                                                 kv_heads, head_dim, 1e-6f, ctx.stream.get());
  ctx.sync();
  d_q_scat.check_guards("rope.q_scat");
  d_k_scat.check_guards("rope.k_scat");
  d_v_scat.check_guards("rope.v_scat");
  const auto g_q_scat = d_q_scat.download();
  const auto g_k_scat = d_k_scat.download();
  const auto g_v_scat = d_v_scat.download();
  TELA_TEST_CHECK(rel_l2_bf16(g_q_scat, q_scat_ref) <= 3e-3);
  TELA_TEST_CHECK(rel_l2_bf16(g_k_scat, k_scat_ref) <= 3e-3);
  TELA_TEST_CHECK(std::memcmp(g_v_scat.data(), h_v_seq.data(), h_v_seq.size() * sizeof(__nv_bfloat16)) == 0);

  verify_graph_capture_parity(
      ctx.stream.get(),
      [&] {
        tela::magi2::ops::compute_fourier_rope96(d_coords.get(), d_rope.get(), rows, true, ctx.stream.get());
        tela::magi2::ops::apply_rope96(d_x.get(), d_rope.get(), d_out.get(), rows, heads, head_dim, ctx.stream.get());
      },
      d_out, [] {});
}

void test_time_patch_gate_permute_oracle(const GpuContext& ctx) {
  TestRng rng(0x54494D45ULL);

  // 1. Time overwrite: [0:64] = [cos(32)|sin(32)], pad rows [valid:] = 0, [64:width] bit-exact untouched!
  constexpr int total_rows = 40;
  constexpr int valid_rows = 33;
  constexpr int width = 256;
  std::vector<__nv_bfloat16> h_hidden(std::size_t(total_rows) * width);
  for (std::size_t i = 0; i < h_hidden.size(); ++i) {
    h_hidden[i] = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal() * 2.0));
  }
  for (int r = 0; r < total_rows; ++r) {
    reinterpret_cast<std::uint16_t*>(h_hidden.data() + std::size_t(r) * width)[64] = 0x8000u;
  }
  std::vector<float> h_t(total_rows, 0.0f);
  h_t[0] = 0.0f;
  for (int r = 1; r < total_rows; ++r) h_t[static_cast<std::size_t>(r)] = static_cast<float>(rng.uniform(0.0, 1.0));

  std::vector<double> t_ref(std::size_t(valid_rows) * 64u, 0.0);
  std::vector<double> t_swap_mut(std::size_t(valid_rows) * 64u, 0.0);
  for (int r = 0; r < valid_rows; ++r) {
    const double pos = static_cast<double>(h_t[static_cast<std::size_t>(r)]) * 1000.0;
    for (int k = 0; k < 32; ++k) {
      const double freq = std::exp(-std::log(10000.0) * static_cast<double>(k) / 32.0);
      const double ang = pos * freq;
      t_ref[std::size_t(r) * 64u + static_cast<std::size_t>(k)] = std::cos(ang);
      t_ref[std::size_t(r) * 64u + 32u + static_cast<std::size_t>(k)] = std::sin(ang);
      t_swap_mut[std::size_t(r) * 64u + static_cast<std::size_t>(k)] = std::sin(ang);
      t_swap_mut[std::size_t(r) * 64u + 32u + static_cast<std::size_t>(k)] = std::cos(ang);
    }
  }

  auto d_hidden = DeviceArray<__nv_bfloat16>::guarded(h_hidden.size(), 4096);
  auto d_t = DeviceArray<float>::guarded(h_t.size(), 4096);
  d_hidden.upload(h_hidden);
  d_t.upload(h_t);
  tela::magi2::ops::overwrite_time_embed(d_hidden.get(), d_t.get(), total_rows, valid_rows, width, ctx.stream.get());
  ctx.sync();
  d_hidden.check_guards("time.hidden");
  const auto g_hidden = d_hidden.download();

  std::vector<__nv_bfloat16> g_t64(std::size_t(valid_rows) * 64u);
  for (int r = 0; r < total_rows; ++r) {
    const std::size_t base = std::size_t(r) * width;
    // [64:width] MUST be bit-exact untouched!
    TELA_TEST_CHECK(std::memcmp(g_hidden.data() + base + 64u, h_hidden.data() + base + 64u,
                                std::size_t(width - 64) * sizeof(__nv_bfloat16)) == 0);
    if (r < valid_rows) {
      std::memcpy(g_t64.data() + std::size_t(r) * 64u, g_hidden.data() + base, 64u * sizeof(__nv_bfloat16));
    } else {
      for (int k = 0; k < 64; ++k) {
        TELA_TEST_EQ(reinterpret_cast<const std::uint16_t*>(g_hidden.data() + base)[k], std::uint16_t{0});
      }
    }
  }
  const double t_err = rel_l2_bf16(g_t64, t_ref);
  const double t_mut = rel_l2_bf16(g_t64, t_swap_mut);
  std::printf("overwrite_time_embed: [0:64] rel_l2=%.6f | [64:] bit-exact=YES | pad=0 | mutation(swap_cos_sin)=%.4f\n",
              t_err, t_mut);
  TELA_TEST_CHECK(t_err <= 2e-3);
  TELA_TEST_CHECK(t_mut > 0.5);

  // Permuted in-place overwrite_time_embed MUST be bit-exact with unpermute -> overwrite -> permute.
  std::vector<std::int32_t> h_tperm(total_rows), h_tinv(total_rows);
  for (int i = 0; i < total_rows; ++i) h_tperm[static_cast<std::size_t>(i)] = (i * 13) % total_rows;
  for (int i = 0; i < total_rows; ++i) h_tinv[static_cast<std::size_t>(h_tperm[static_cast<std::size_t>(i)])] = i;
  auto d_tperm = DeviceArray<std::int32_t>::guarded(total_rows, 4096);
  auto d_tinv = DeviceArray<std::int32_t>::guarded(total_rows, 4096);
  auto d_h_ref_a = DeviceArray<__nv_bfloat16>::guarded(h_hidden.size(), 4096);
  auto d_h_ref_b = DeviceArray<__nv_bfloat16>::guarded(h_hidden.size(), 4096);
  auto d_h_dir = DeviceArray<__nv_bfloat16>::guarded(h_hidden.size(), 4096);
  d_tperm.upload(h_tperm);
  d_tinv.upload(h_tinv);
  d_h_ref_a.upload(h_hidden);
  d_h_dir.upload(h_hidden);
  tela::magi2::ops::modality_unpermute_bf16(d_h_ref_a.get(), d_tinv.get(), d_h_ref_b.get(), total_rows, total_rows,
                                            width, ctx.stream.get());
  tela::magi2::ops::overwrite_time_embed(d_h_ref_b.get(), d_t.get(), total_rows, valid_rows, width, ctx.stream.get());
  tela::magi2::ops::modality_permute_bf16(d_h_ref_b.get(), d_tperm.get(), d_h_ref_a.get(), total_rows, total_rows,
                                          width, ctx.stream.get());
  tela::magi2::ops::overwrite_time_embed(d_h_dir.get(), d_t.get(), total_rows, valid_rows, width, ctx.stream.get(),
                                         d_tperm.get());
  ctx.sync();
  d_h_dir.check_guards("time.hidden_permuted");
  const auto g_h_ref_a = d_h_ref_a.download();
  const auto g_h_dir = d_h_dir.download();
  TELA_TEST_CHECK(std::memcmp(g_h_ref_a.data(), g_h_dir.data(), g_h_dir.size() * sizeof(__nv_bfloat16)) == 0);

  // 2. Patchify / unpatchify exact bit-for-bit roundtrip (including padded dst_cols = 64 > C = 48).
  constexpr int C = 48, T = 3, H = 5, W = 7;
  const std::size_t thw = std::size_t(T) * H * W;
  std::vector<float> h_lat(std::size_t(C) * thw);
  for (std::size_t i = 0; i < h_lat.size(); ++i) h_lat[i] = static_cast<float>(rng.normal());
  auto d_lat = DeviceArray<float>::guarded(h_lat.size(), 4096);
  auto d_rows = DeviceArray<float>::guarded(thw * 64u, 4096);
  auto d_back = DeviceArray<float>::guarded(h_lat.size(), 4096);
  d_lat.upload(h_lat);
  d_rows.poison_nan();
  d_back.poison_nan();
  tela::magi2::ops::patchify_video(d_lat.get(), d_rows.get(), C, T, H, W, 64, ctx.stream.get());
  tela::magi2::ops::unpatchify_video(d_rows.get(), d_back.get(), C, T, H, W, 64, ctx.stream.get());
  ctx.sync();
  d_rows.check_guards("patch.rows");
  d_back.check_guards("patch.back");
  const auto g_back = d_back.download();
  TELA_TEST_CHECK(std::memcmp(g_back.data(), h_lat.data(), h_lat.size() * sizeof(float)) == 0);
  std::printf("patchify_video/unpatchify_video: roundtrip rel_l2=0.0 (memcmp==0)\n");

  // 3. mul_attn_gate + modality_permute/unpermute.
  constexpr int rows = 37, heads = 8, hd = 128;
  std::vector<__nv_bfloat16> h_attn(std::size_t(rows) * heads * hd);
  std::vector<float> h_gate(std::size_t(rows) * heads);
  for (auto& v : h_attn) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal()));
  for (auto& v : h_gate) v = static_cast<float>(rng.normal() * 2.0);
  std::vector<double> gate_ref(h_attn.size());
  for (int r = 0; r < rows; ++r) {
    for (int h = 0; h < heads; ++h) {
      const double g = sigmoid_f64(h_gate[std::size_t(r) * heads + static_cast<std::size_t>(h)]);
      for (int d = 0; d < hd; ++d) {
        const std::size_t idx = (std::size_t(r) * heads + static_cast<std::size_t>(h)) * hd + static_cast<std::size_t>(d);
        gate_ref[idx] = to_f64(h_attn[idx]) * g;
      }
    }
  }
  auto d_attn = DeviceArray<__nv_bfloat16>::guarded(h_attn.size(), 4096);
  auto d_gate = DeviceArray<float>::guarded(h_gate.size(), 4096);
  auto d_gated = DeviceArray<__nv_bfloat16>::guarded(h_attn.size(), 4096);
  d_attn.upload(h_attn);
  d_gate.upload(h_gate);
  d_gated.poison_nan();
  tela::magi2::ops::mul_attn_gate(d_attn.get(), d_gate.get(), d_gated.get(), rows, heads, hd, ctx.stream.get());
  ctx.sync();
  const auto g_gated = d_gated.download();
  TELA_TEST_CHECK(rel_l2_bf16(g_gated, gate_ref) <= 2e-3);

  std::vector<std::int32_t> h_perm(rows), h_inv(rows);
  for (int i = 0; i < rows; ++i) h_perm[static_cast<std::size_t>(i)] = (i * 11) % rows;
  for (int i = 0; i < rows; ++i) h_inv[static_cast<std::size_t>(h_perm[static_cast<std::size_t>(i)])] = i;
  auto d_perm = DeviceArray<std::int32_t>::guarded(rows, 4096);
  auto d_inv = DeviceArray<std::int32_t>::guarded(rows, 4096);
  auto d_pbuf = DeviceArray<__nv_bfloat16>::guarded(h_attn.size(), 4096);
  auto d_ubuf = DeviceArray<__nv_bfloat16>::guarded(h_attn.size(), 4096);
  d_perm.upload(h_perm);
  d_inv.upload(h_inv);
  d_pbuf.poison_nan();
  d_ubuf.poison_nan();
  tela::magi2::ops::modality_permute_bf16(d_attn.get(), d_perm.get(), d_pbuf.get(), rows, rows, heads * hd,
                                          ctx.stream.get());
  tela::magi2::ops::modality_unpermute_bf16(d_pbuf.get(), d_inv.get(), d_ubuf.get(), rows, rows, heads * hd,
                                            ctx.stream.get());
  ctx.sync();
  const auto g_ubuf = d_ubuf.download();
  TELA_TEST_CHECK(std::memcmp(g_ubuf.data(), h_attn.data(), h_attn.size() * sizeof(__nv_bfloat16)) == 0);

  auto d_sbuf = DeviceArray<__nv_bfloat16>::guarded(h_attn.size(), 4096);
  d_sbuf.poison_nan();
  tela::magi2::ops::scatter_rows_bf16(d_pbuf.get(), d_perm.get(), d_sbuf.get(), rows, rows, heads * hd,
                                      ctx.stream.get());
  ctx.sync();
  d_sbuf.check_guards("scatter.sbuf");
  const auto g_sbuf = d_sbuf.download();
  TELA_TEST_CHECK(std::memcmp(g_sbuf.data(), h_attn.data(), h_attn.size() * sizeof(__nv_bfloat16)) == 0);

  // Two-chunk partial-slice scatter (rows < dst_rows) MUST reproduce the full scatter bit-identically.
  const int part1 = rows / 2;
  const int part2 = rows - part1;
  auto d_sbuf_chunked = DeviceArray<__nv_bfloat16>::guarded(h_attn.size(), 4096);
  d_sbuf_chunked.poison_nan();
  tela::magi2::ops::scatter_rows_bf16(d_pbuf.get(), d_perm.get(), d_sbuf_chunked.get(), part1, rows, heads * hd,
                                      ctx.stream.get());
  tela::magi2::ops::scatter_rows_bf16(d_pbuf.get() + std::size_t(part1) * heads * hd, d_perm.get() + part1,
                                      d_sbuf_chunked.get(), part2, rows, heads * hd, ctx.stream.get());
  ctx.sync();
  d_sbuf_chunked.check_guards("scatter.sbuf_chunked");
  const auto g_sbuf_chunked = d_sbuf_chunked.download();
  TELA_TEST_CHECK(std::memcmp(g_sbuf_chunked.data(), h_attn.data(), h_attn.size() * sizeof(__nv_bfloat16)) == 0);
  std::printf("mul_attn_gate & modality_permute/unpermute/scatter: PASS (roundtrip memcmp==0)\n");

  verify_graph_capture_parity(
      ctx.stream.get(),
      [&] {
        tela::magi2::ops::patchify_video(d_lat.get(), d_rows.get(), C, T, H, W, 64, ctx.stream.get());
        tela::magi2::ops::unpatchify_video(d_rows.get(), d_back.get(), C, T, H, W, 64, ctx.stream.get());
      },
      d_back, [] {});
}

void test_vec8_bf16_ops_parity(const GpuContext& ctx) {
  TestRng rng(0x56454338ULL);
  const __nv_bfloat16 zero_bf16 = tela::bf16::from_f32<__nv_bfloat16>(0.0f);

  // 1. swiglu7_bf16: aligned vec8 vs unaligned (+1 elem offset) scalar must be bit-exact.
  {
    const int rows = 37;
    const int inter = 256;
    std::vector<__nv_bfloat16> h_in(std::size_t(rows) * std::size_t(2 * inter));
    for (auto& v : h_in) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.uniform(-9.0, 9.0)));
    std::vector<__nv_bfloat16> h_in_off(h_in.size() + 1u, zero_bf16);
    std::memcpy(h_in_off.data() + 1, h_in.data(), h_in.size() * sizeof(__nv_bfloat16));

    auto d_in = DeviceArray<__nv_bfloat16>::guarded(h_in.size(), 4096);
    auto d_in_off = DeviceArray<__nv_bfloat16>::guarded(h_in_off.size(), 4096);
    auto d_out_vec = DeviceArray<__nv_bfloat16>::guarded(std::size_t(rows) * inter, 4096);
    auto d_out_off = DeviceArray<__nv_bfloat16>::guarded(std::size_t(rows) * inter + 1u, 4096);
    d_in.upload(h_in);
    d_in_off.upload(h_in_off);
    d_out_vec.poison_nan();
    d_out_off.poison_nan();

    tela::magi2::ops::swiglu7_bf16(d_in.get(), d_out_vec.get(), rows, inter, ctx.stream.get());
    tela::magi2::ops::swiglu7_bf16(d_in_off.get() + 1, d_out_off.get() + 1, rows, inter, ctx.stream.get());
    ctx.sync();
    d_out_vec.check_guards("swiglu_vec");
    d_out_off.check_guards("swiglu_off");
    const auto g_vec = d_out_vec.download();
    const auto g_off = d_out_off.download();
    TELA_TEST_CHECK(std::memcmp(g_vec.data(), g_off.data() + 1, g_vec.size() * sizeof(__nv_bfloat16)) == 0);
  }

  // 2. transpose_moe_heads_{to_hsd,to_shd}_bf16: aligned vec8 + unaligned scalar exact oracle & roundtrip.
  {
    const int rows = 31;
    const int num_heads = 4;
    const int d_head = 64;
    const std::size_t full_n = std::size_t(rows) * num_heads * d_head;
    std::vector<__nv_bfloat16> h_x(full_n);
    for (auto& v : h_x) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.uniform(-9.0, 9.0)));
    std::vector<__nv_bfloat16> h_hsd_ref(full_n);
    for (int r = 0; r < rows; ++r) {
      for (int h = 0; h < num_heads; ++h) {
        std::memcpy(h_hsd_ref.data() + (std::size_t(h) * rows + std::size_t(r)) * d_head,
                    h_x.data() + (std::size_t(r) * num_heads + std::size_t(h)) * d_head,
                    std::size_t(d_head) * sizeof(__nv_bfloat16));
      }
    }
    std::vector<__nv_bfloat16> h_x_off(full_n + 1u, zero_bf16);
    std::memcpy(h_x_off.data() + 1, h_x.data(), full_n * sizeof(__nv_bfloat16));

    auto d_x = DeviceArray<__nv_bfloat16>::guarded(full_n, 4096);
    auto d_x_off = DeviceArray<__nv_bfloat16>::guarded(full_n + 1u, 4096);
    auto d_hsd = DeviceArray<__nv_bfloat16>::guarded(full_n, 4096);
    auto d_hsd_off = DeviceArray<__nv_bfloat16>::guarded(full_n + 1u, 4096);
    auto d_out = DeviceArray<__nv_bfloat16>::guarded(full_n, 4096);
    auto d_out_off = DeviceArray<__nv_bfloat16>::guarded(full_n + 1u, 4096);
    d_x.upload(h_x);
    d_x_off.upload(h_x_off);
    d_hsd.poison_nan(ctx.stream.get());
    d_hsd_off.poison_nan(ctx.stream.get());
    d_out.poison_nan(ctx.stream.get());
    d_out_off.poison_nan(ctx.stream.get());

    tela::magi2::ops::heads_to_hsd_bf16(d_x.get(), d_hsd.get(), rows, num_heads, d_head,
                                                      ctx.stream.get());
    tela::magi2::ops::heads_to_shd_bf16(d_hsd.get(), d_out.get(), rows, num_heads, d_head,
                                                      ctx.stream.get());
    tela::magi2::ops::heads_to_hsd_bf16(d_x_off.get() + 1, d_hsd_off.get() + 1, rows, num_heads, d_head,
                                                      ctx.stream.get());
    tela::magi2::ops::heads_to_shd_bf16(d_hsd_off.get() + 1, d_out_off.get() + 1, rows, num_heads, d_head,
                                                      ctx.stream.get());
    ctx.sync();
    d_hsd.check_guards("moe_hsd");
    d_out.check_guards("moe_out");
    d_out_off.check_guards("moe_out_off");
    const auto g_hsd = d_hsd.download();
    const auto g_hsd_off = d_hsd_off.download();
    const auto go = d_out.download();
    const auto goo = d_out_off.download();
    TELA_TEST_CHECK(std::memcmp(g_hsd.data(), h_hsd_ref.data(), full_n * sizeof(__nv_bfloat16)) == 0);
    TELA_TEST_CHECK(std::memcmp(g_hsd_off.data() + 1, h_hsd_ref.data(), full_n * sizeof(__nv_bfloat16)) == 0);
    TELA_TEST_CHECK(std::memcmp(go.data(), h_x.data(), full_n * sizeof(__nv_bfloat16)) == 0);
    TELA_TEST_CHECK(std::memcmp(goo.data() + 1, h_x.data(), full_n * sizeof(__nv_bfloat16)) == 0);
  }
  std::printf("vec8 bf16 ops (swiglu7, transpose_moe_heads): PASS (bit-exact vec8==scalar)\n");
}

int max_bf16_ulp_diff(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
  TELA_TEST_EQ(a.size(), b.size());
  int max_ulp = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    std::uint16_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], sizeof(ua));
    std::memcpy(&ub, &b[i], sizeof(ub));
    if (ua == ub) continue;
    const bool a_nan = ((ua & 0x7FFFu) > 0x7F80u);
    const bool b_nan = ((ub & 0x7FFFu) > 0x7F80u);
    if (a_nan && b_nan) continue;
    const auto to_ord = [](std::uint16_t u) -> std::int32_t {
      return (u & 0x8000u) ? -static_cast<std::int32_t>(u & 0x7FFFu) : static_cast<std::int32_t>(u & 0x7FFFu);
    };
    const int d = std::abs(to_ord(ua) - to_ord(ub));
    if (d > max_ulp) max_ulp = d;
  }
  return max_ulp;
}

void test_mhc_fusion_oracle(const GpuContext& ctx) {
  TestRng rng(0x4D484346ULL);
  constexpr float k_eps = 1e-6f;
  cudaStream_t stream = ctx.stream.get();

  // Empty-launch safety.
  tela::magi2::ops::mhc_pre_rms_norm(nullptr, nullptr, nullptr, k_eps, nullptr, nullptr, nullptr, 0, 5120, stream);
  tela::magi2::ops::mhc_post_add(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 5120, stream);
  ctx.sync();

  // 1. mhc_pre_rms_norm across all vec8 regimes (128/1, 256/1, 256/2, 256/3=5120, 256/4=8192) + scalar fallbacks
  //    (odd width=37, wide width=8200, unaligned pre_norm).
  struct Case {
    int tokens;
    int width;
    bool unaligned_pn;
    double scale;
  };
  const std::array<Case, 9> cases{{
      {1, 1024, false, 1.0},
      {7, 2048, false, 1.0},
      {17, 4096, false, 1.0},
      {129, 5120, false, 1.0},
      {31, 5120, false, 1e-3},
      {31, 5120, false, 1e2},
      {5, 8192, false, 1.0},
      {9, 8200, false, 1.0},
      {13, 37, false, 1.0},
  }};

  for (const Case& tc : cases) {
    const std::size_t s_elems = std::size_t(tc.tokens) * 4u * std::size_t(tc.width);
    const std::size_t x_elems = std::size_t(tc.tokens) * std::size_t(tc.width);
    std::vector<__nv_bfloat16> h_s(s_elems);
    std::vector<float> h_logits(std::size_t(tc.tokens) * 24u);
    std::vector<float> h_pn(std::size_t(tc.width) + (tc.unaligned_pn ? 1u : 0u), 0.0f);
    for (auto& v : h_s) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal() * tc.scale));
    for (auto& v : h_logits) v = static_cast<float>(rng.uniform(-3.0, 3.0));
    const std::size_t pn_off = tc.unaligned_pn ? 1u : 0u;
    for (int c = 0; c < tc.width; ++c) h_pn[pn_off + std::size_t(c)] = static_cast<float>(rng.uniform(0.5, 1.5));

    auto d_s = DeviceArray<__nv_bfloat16>::guarded(s_elems, 4096);
    auto d_logits = DeviceArray<float>::guarded(h_logits.size(), 4096);
    auto d_pn = DeviceArray<float>::guarded(h_pn.size(), 4096);
    auto d_hp_ref = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tc.tokens) * 4u, 4096);
    auto d_hr_ref = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tc.tokens) * 16u, 4096);
    auto d_x_ref = DeviceArray<__nv_bfloat16>::guarded(x_elems, 4096);
    auto d_hp_fus = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tc.tokens) * 4u, 4096);
    auto d_hr_fus = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tc.tokens) * 16u, 4096);
    auto d_x_fus = DeviceArray<__nv_bfloat16>::guarded(x_elems, 4096);

    d_s.upload(h_s);
    d_logits.upload(h_logits);
    d_pn.upload(h_pn);
    d_hp_ref.poison_nan(stream);
    d_hr_ref.poison_nan(stream);
    d_x_ref.poison_nan(stream);
    d_hp_fus.poison_nan(stream);
    d_hr_fus.poison_nan(stream);
    d_x_fus.poison_nan(stream);

    const float* pn_ptr = d_pn.get() + pn_off;
    tela::magi2::ops::mhc_pre(d_s.get(), d_logits.get(), d_hp_ref.get(), d_hr_ref.get(), d_x_ref.get(), tc.tokens,
                              tc.width, stream);
    tela::norm::rms_norm(d_x_ref.get(), pn_ptr, tc.tokens, tc.width, k_eps, d_x_ref.get(), stream);
    tela::magi2::ops::mhc_pre_rms_norm(d_s.get(), d_logits.get(), pn_ptr, k_eps, d_hp_fus.get(), d_hr_fus.get(),
                                       d_x_fus.get(), tc.tokens, tc.width, stream);
    ctx.sync();

    d_hp_fus.check_guards("mhc_pre_rms_hp");
    d_hr_fus.check_guards("mhc_pre_rms_hr");
    d_x_fus.check_guards("mhc_pre_rms_x");

    const auto hp_ref = d_hp_ref.download();
    const auto hr_ref = d_hr_ref.download();
    const auto x_ref = d_x_ref.download();
    const auto hp_fus = d_hp_fus.download();
    const auto hr_fus = d_hr_fus.download();
    const auto x_fus = d_x_fus.download();

    // Fused warp4 Sinkhorn must be 100% bit-exact with standalone mhc_sinkhorn_kernel.
    TELA_TEST_CHECK(std::memcmp(hp_ref.data(), hp_fus.data(), hp_ref.size() * sizeof(__nv_bfloat16)) == 0);
    TELA_TEST_CHECK(std::memcmp(hr_ref.data(), hr_fus.data(), hr_ref.size() * sizeof(__nv_bfloat16)) == 0);

    const int max_ulp = max_bf16_ulp_diff(x_ref, x_fus);
    TELA_TEST_CHECK(max_ulp <= 1);

    // Also verify against FP64 oracle directly.
    std::vector<double> x_f64(x_elems, 0.0);
    for (int t = 0; t < tc.tokens; ++t) {
      const float* row = h_logits.data() + std::size_t(t) * 24u;
      double w[4];
      for (int k = 0; k < 4; ++k) {
        w[k] = to_f64(tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(sigmoid_f64(row[k]))));
      }
      double ss = 0.0;
      std::vector<double> y(std::size_t(tc.width));
      for (int c = 0; c < tc.width; ++c) {
        double acc = 0.0;
        for (int k = 0; k < 4; ++k) {
          acc += w[k] * to_f64(h_s[(std::size_t(t) * 4u + std::size_t(k)) * std::size_t(tc.width) + std::size_t(c)]);
        }
        const double y_bf = to_f64(tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(acc)));
        y[std::size_t(c)] = y_bf;
        ss += y_bf * y_bf;
      }
      const double inv = 1.0 / std::sqrt(ss / static_cast<double>(tc.width) + static_cast<double>(k_eps));
      for (int c = 0; c < tc.width; ++c) {
        x_f64[std::size_t(t) * std::size_t(tc.width) + std::size_t(c)] =
            y[std::size_t(c)] * inv * static_cast<double>(h_pn[pn_off + std::size_t(c)]);
      }
    }
    const double rl2 = rel_l2_bf16(x_fus, x_f64);
    TELA_TEST_CHECK(rl2 < 5e-3);

    if (tc.tokens == 129 && tc.width == 5120 && tc.scale == 1.0) {
      verify_graph_capture_parity(
          stream,
          [&] {
            tela::magi2::ops::mhc_pre_rms_norm(d_s.get(), d_logits.get(), pn_ptr, k_eps, d_hp_fus.get(), d_hr_fus.get(),
                                               d_x_fus.get(), tc.tokens, tc.width, stream);
          },
          d_x_fus, [] {});
    }
  }

  // Unaligned pre_norm fallback check (offset +1 float).
  {
    const int tokens = 11, width = 5120;
    std::vector<__nv_bfloat16> h_s(std::size_t(tokens) * 4u * width);
    std::vector<float> h_logits(std::size_t(tokens) * 24u);
    std::vector<float> h_pn(std::size_t(width) + 1u, 1.0f);
    for (auto& v : h_s) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal()));
    for (auto& v : h_logits) v = static_cast<float>(rng.uniform(-2.0, 2.0));
    for (int c = 0; c < width; ++c) h_pn[1u + std::size_t(c)] = static_cast<float>(rng.uniform(0.5, 1.5));
    auto d_s = DeviceArray<__nv_bfloat16>::guarded(h_s.size(), 4096);
    auto d_logits = DeviceArray<float>::guarded(h_logits.size(), 4096);
    auto d_pn = DeviceArray<float>::guarded(h_pn.size(), 4096);
    auto d_hp1 = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tokens) * 4u, 4096);
    auto d_hr1 = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tokens) * 16u, 4096);
    auto d_x1 = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tokens) * width, 4096);
    auto d_hp2 = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tokens) * 4u, 4096);
    auto d_hr2 = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tokens) * 16u, 4096);
    auto d_x2 = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tokens) * width, 4096);
    d_s.upload(h_s);
    d_logits.upload(h_logits);
    d_pn.upload(h_pn);
    tela::magi2::ops::mhc_pre(d_s.get(), d_logits.get(), d_hp1.get(), d_hr1.get(), d_x1.get(), tokens, width, stream);
    tela::norm::rms_norm(d_x1.get(), d_pn.get() + 1, tokens, width, k_eps, d_x1.get(), stream);
    tela::magi2::ops::mhc_pre_rms_norm(d_s.get(), d_logits.get(), d_pn.get() + 1, k_eps, d_hp2.get(), d_hr2.get(),
                                       d_x2.get(), tokens, width, stream);
    ctx.sync();
    TELA_TEST_CHECK(max_bf16_ulp_diff(d_x1.download(), d_x2.download()) <= 1);
  }

  // NaN/Inf propagation edge case: NaN in one row must not poison other rows.
  {
    const int tokens = 4, width = 5120;
    std::vector<__nv_bfloat16> h_s(std::size_t(tokens) * 4u * width, tela::bf16::from_f32<__nv_bfloat16>(1.0f));
    h_s[std::size_t(1) * 4u * width + 17u] = tela::bf16::from_f32<__nv_bfloat16>(std::numeric_limits<float>::quiet_NaN());
    std::vector<float> h_logits(std::size_t(tokens) * 24u, 0.25f);
    std::vector<float> h_pn(width, 1.0f);
    auto d_s = DeviceArray<__nv_bfloat16>::guarded(h_s.size(), 4096);
    auto d_logits = DeviceArray<float>::guarded(h_logits.size(), 4096);
    auto d_pn = DeviceArray<float>::guarded(width, 4096);
    auto d_hp = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tokens) * 4u, 4096);
    auto d_hr = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tokens) * 16u, 4096);
    auto d_x = DeviceArray<__nv_bfloat16>::guarded(std::size_t(tokens) * width, 4096);
    d_s.upload(h_s);
    d_logits.upload(h_logits);
    d_pn.upload(h_pn);
    tela::magi2::ops::mhc_pre_rms_norm(d_s.get(), d_logits.get(), d_pn.get(), k_eps, d_hp.get(), d_hr.get(), d_x.get(),
                                       tokens, width, stream);
    ctx.sync();
    const auto got = d_x.download();
    for (int t : {0, 2, 3}) {
      for (int c = 0; c < width; ++c) {
        TELA_TEST_CHECK(std::isfinite(tela::bf16::to_f32(got[std::size_t(t) * width + std::size_t(c)])));
      }
    }
    TELA_TEST_CHECK(std::isnan(tela::bf16::to_f32(got[std::size_t(1) * width])));
  }

  // 2. mhc_post_add bit-exact vs norm::add_inplace + mhc_post (both vec8 width=5120 and scalar odd width=37,
  //    in-place and out-of-place, plus CUDA Graph parity).
  for (int width : {5120, 37}) {
    const int tokens = (width == 5120) ? 129 : 19;
    const std::size_t s_elems = std::size_t(tokens) * 4u * std::size_t(width);
    const std::size_t b_elems = std::size_t(tokens) * std::size_t(width);
    std::vector<__nv_bfloat16> h_s(s_elems), h_b(b_elems), h_a(b_elems);
    std::vector<__nv_bfloat16> h_hp(std::size_t(tokens) * 4u), h_hr(std::size_t(tokens) * 16u);
    for (auto& v : h_s) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal()));
    for (auto& v : h_b) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal() * 1.5));
    for (auto& v : h_a) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal() * 0.7));
    for (auto& v : h_hp) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.uniform(0.0, 2.0)));
    for (auto& v : h_hr) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.uniform(0.0, 1.0)));

    auto d_s_ref = DeviceArray<__nv_bfloat16>::guarded(s_elems, 4096);
    auto d_s_fus = DeviceArray<__nv_bfloat16>::guarded(s_elems, 4096);
    auto d_b_ref = DeviceArray<__nv_bfloat16>::guarded(b_elems, 4096);
    auto d_b_fus = DeviceArray<__nv_bfloat16>::guarded(b_elems, 4096);
    auto d_a = DeviceArray<__nv_bfloat16>::guarded(b_elems, 4096);
    auto d_hp = DeviceArray<__nv_bfloat16>::guarded(h_hp.size(), 4096);
    auto d_hr = DeviceArray<__nv_bfloat16>::guarded(h_hr.size(), 4096);
    d_s_ref.upload(h_s);
    d_s_fus.upload(h_s);
    d_b_ref.upload(h_b);
    d_b_fus.upload(h_b);
    d_a.upload(h_a);
    d_hp.upload(h_hp);
    d_hr.upload(h_hr);

    tela::norm::add_inplace(d_b_ref.get(), d_a.get(), b_elems, stream);
    tela::magi2::ops::mhc_post(d_s_ref.get(), d_b_ref.get(), d_hp.get(), d_hr.get(), d_s_ref.get(), tokens, width,
                               stream);
    tela::magi2::ops::mhc_post_add(d_s_fus.get(), d_b_fus.get(), d_a.get(), d_hp.get(), d_hr.get(), d_s_fus.get(),
                                   tokens, width, stream);
    ctx.sync();

    d_s_fus.check_guards("mhc_post_add_s");
    const auto s_ref = d_s_ref.download();
    const auto s_fus = d_s_fus.download();
    TELA_TEST_CHECK(std::memcmp(s_ref.data(), s_fus.data(), s_elems * sizeof(__nv_bfloat16)) == 0);

    if (width == 5120) {
      verify_graph_capture_parity(
          stream,
          [&] {
            tela::magi2::ops::mhc_post_add(d_s_fus.get(), d_b_fus.get(), d_a.get(), d_hp.get(), d_hr.get(),
                                           d_s_fus.get(), tokens, width, stream);
          },
          d_s_fus, [&] { d_s_fus.upload(h_s); });
    }
  }

  // 3. CacheHint::l2 and split-K parity in skinny_proj (both out_cols=24 rms_norm and out_cols=40 linear_g).
  {
    const tela::gpu::Facts facts = tela::gpu::read(0);
    for (int mode = 0; mode < 2; ++mode) {
      const bool rms = (mode == 0);
      const int rows = 129;
      const int cols = rms ? 20480 : 5120;
      const int out_cols = rms ? 24 : 40;
      std::vector<__nv_bfloat16> h_x(std::size_t(rows) * cols);
      std::vector<float> h_w(std::size_t(out_cols) * cols);
      std::vector<float> h_b(out_cols);
      for (auto& v : h_x) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal()));
      for (auto& v : h_w) v = static_cast<float>(rng.normal() * 0.02);
      for (auto& v : h_b) v = static_cast<float>(rng.uniform(-0.5, 0.5));
      auto d_x = DeviceArray<__nv_bfloat16>::guarded(h_x.size(), 4096);
      auto d_w = DeviceArray<float>::guarded(h_w.size(), 4096);
      auto d_b = DeviceArray<float>::guarded(h_b.size(), 4096);
      auto d_o1 = DeviceArray<float>::guarded(std::size_t(rows) * out_cols, 4096);
      auto d_o2 = DeviceArray<float>::guarded(std::size_t(rows) * out_cols, 4096);
      auto d_o3 = DeviceArray<float>::guarded(std::size_t(rows) * out_cols, 4096);
      const std::size_t ws_b =
          std::max<std::size_t>(tela::magi2::ops::skinny_proj_workspace_bytes(rows, cols, out_cols, facts.sms, rms), 256u);
      auto d_ws = DeviceArray<std::byte>::guarded(ws_b, 4096);
      d_x.upload(h_x);
      d_w.upload(h_w);
      d_b.upload(h_b);
      if (rms) {
        tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_x.get(), d_w.get(), d_b.get(), d_o1.get(), rows, cols,
                                                           out_cols, k_eps, stream, tela::magi2::ops::CacheHint::stream);
        tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_x.get(), d_w.get(), d_b.get(), d_o2.get(), rows, cols,
                                                           out_cols, k_eps, stream, tela::magi2::ops::CacheHint::l2);
        tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_x.get(), d_w.get(), d_b.get(), d_o3.get(), rows, cols,
                                                           out_cols, k_eps, stream, tela::magi2::ops::CacheHint::l2,
                                                           d_ws.get(), ws_b);
      } else {
        tela::magi2::ops::bf16_skinny_proj_to_f32(d_x.get(), d_w.get(), nullptr, d_o1.get(), rows, cols, out_cols,
                                                  stream, tela::magi2::ops::CacheHint::stream);
        tela::magi2::ops::bf16_skinny_proj_to_f32(d_x.get(), d_w.get(), nullptr, d_o2.get(), rows, cols, out_cols,
                                                  stream, tela::magi2::ops::CacheHint::l2);
        tela::magi2::ops::bf16_skinny_proj_to_f32(d_x.get(), d_w.get(), nullptr, d_o3.get(), rows, cols, out_cols,
                                                  stream, tela::magi2::ops::CacheHint::l2, d_ws.get(), ws_b);
      }
      ctx.sync();
      d_ws.check_guards("skinny_splitk_ws");
      d_o3.check_guards("skinny_splitk_out");
      const auto g1 = d_o1.download();
      const auto g2 = d_o2.download();
      const auto g3 = d_o3.download();
      TELA_TEST_CHECK(std::memcmp(g1.data(), g2.data(), g1.size() * sizeof(float)) == 0);
      std::vector<double> ref1(g1.size());
      for (std::size_t i = 0; i < g1.size(); ++i) ref1[i] = static_cast<double>(g1[i]);
      const double rl2_sk = rel_l2_f32(g3, ref1);
      TELA_TEST_CHECK(rl2_sk < 5e-5);

      verify_graph_capture_parity(
          stream,
          [&] {
            if (rms) {
              tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_x.get(), d_w.get(), d_b.get(), d_o3.get(), rows, cols,
                                                                 out_cols, k_eps, stream,
                                                                 tela::magi2::ops::CacheHint::l2, d_ws.get(), ws_b);
            } else {
              tela::magi2::ops::bf16_skinny_proj_to_f32(d_x.get(), d_w.get(), nullptr, d_o3.get(), rows, cols, out_cols,
                                                        stream, tela::magi2::ops::CacheHint::l2, d_ws.get(), ws_b);
            }
          },
          d_o3, [] {});
    }
  }

  std::printf("mhc_fusion_oracle (mhc_pre_rms_norm, mhc_post_add, CacheHint::l2): PASS (bit-exact sinkhorn/post_add, <=1 ULP pre_rms_norm)\n");
}

void bench_mhc_scene10(const GpuContext& ctx) {
  if (!std::getenv("TELA_BENCH_MHC")) return;
  const tela::gpu::Facts facts = tela::gpu::read(0);
  constexpr int s = 61990;
  constexpr int hidden = 5120;
  constexpr int mhc_dim = 20480;
  constexpr int q_heads = 40;
  constexpr int k_layers = 40;
  constexpr int k_moe_layers = 38;
  constexpr int k_merge_chunk = 2048;
  constexpr float k_eps = 1e-6f;
  cudaStream_t stream = ctx.stream.get();

  auto d_s = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * mhc_dim);
  auto d_x = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * hidden);
  auto d_branch = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * hidden);
  auto d_merge = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(k_merge_chunk) * hidden);
  auto d_hp = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * 4u);
  auto d_hr = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * 16u);
  auto d_hlog = DeviceArray<float>::zeroed(std::size_t(s) * 24u);
  auto d_glog = DeviceArray<float>::zeroed(std::size_t(s) * q_heads);
  auto d_pw = DeviceArray<float>::zeroed(std::size_t(24) * mhc_dim);
  auto d_bias = DeviceArray<float>::zeroed(24);
  auto d_pn = DeviceArray<float>::zeroed(hidden);
  auto d_lg = DeviceArray<float>::zeroed(std::size_t(q_heads) * hidden);
  const std::size_t max_ws_b = std::max<std::size_t>({
      tela::magi2::ops::skinny_proj_workspace_bytes(4096, mhc_dim, 24, facts.sms, true),
      tela::magi2::ops::skinny_proj_workspace_bytes(4096, hidden, q_heads, facts.sms, false),
      std::size_t{4} << 20,
  });
  auto d_ws = DeviceArray<std::byte>::zeroed(max_ws_b);
  const std::size_t flush_bytes = std::max<std::size_t>(facts.l2 * 2u, std::size_t{128} << 20);
  auto d_flush = DeviceArray<std::uint8_t>::zeroed(flush_bytes);

  auto flush_l2 = [&] {
    CUDA_CHECK(cudaMemsetAsync(d_flush.get(), 1, flush_bytes, stream));
    ctx.sync();
  };

  auto time_ms = [&](auto&& fn, int reps = 5) -> double {
    fn();
    ctx.sync();
    std::vector<float> times;
    times.reserve(static_cast<std::size_t>(reps));
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    for (int r = 0; r < reps; ++r) {
      flush_l2();
      CUDA_CHECK(cudaEventRecord(e0, stream));
      fn();
      CUDA_CHECK(cudaEventRecord(e1, stream));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      times.push_back(ms);
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    std::sort(times.begin(), times.end());
    return static_cast<double>(times[times.size() / 2]);
  };

  // BEFORE: Exact unfused Scene 10 layer mHC cost.
  const double before_attn_pre = time_ms([&] {
    tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_s.get(), d_pw.get(), d_bias.get(), d_hlog.get(), s, mhc_dim,
                                                       24, k_eps, stream, tela::magi2::ops::CacheHint::stream);
    tela::magi2::ops::mhc_pre(d_s.get(), d_hlog.get(), d_hp.get(), d_hr.get(), d_x.get(), s, hidden, stream);
    tela::norm::rms_norm(d_x.get(), d_pn.get(), s, hidden, k_eps, d_x.get(), stream);
    tela::magi2::ops::bf16_skinny_proj_to_f32(d_x.get(), d_lg.get(), nullptr, d_glog.get(), s, hidden, q_heads, stream,
                                              tela::magi2::ops::CacheHint::stream);
  });
  const double before_post_mlp_pre = time_ms([&] {
    tela::magi2::ops::mhc_post(d_s.get(), d_x.get(), d_hp.get(), d_hr.get(), d_s.get(), s, hidden, stream);
    tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_s.get(), d_pw.get(), d_bias.get(), d_hlog.get(), s, mhc_dim,
                                                       24, k_eps, stream, tela::magi2::ops::CacheHint::stream);
    tela::magi2::ops::mhc_pre(d_s.get(), d_hlog.get(), d_hp.get(), d_hr.get(), d_x.get(), s, hidden, stream);
    tela::norm::rms_norm(d_x.get(), d_pn.get(), s, hidden, k_eps, d_x.get(), stream);
  });
  const double before_moe_post = time_ms([&] {
    for (int r0 = 0; r0 < s; r0 += k_merge_chunk) {
      const int cnt = std::min(k_merge_chunk, s - r0);
      tela::norm::add_inplace(d_branch.get() + std::size_t(r0) * hidden, d_merge.get(),
                              std::size_t(cnt) * hidden, stream);
    }
    tela::magi2::ops::mhc_post(d_s.get(), d_branch.get(), d_hp.get(), d_hr.get(), d_s.get(), s, hidden, stream);
  });
  const double before_dense_post = time_ms([&] {
    tela::magi2::ops::mhc_post(d_s.get(), d_branch.get(), d_hp.get(), d_hr.get(), d_s.get(), s, hidden, stream);
  });
  const double before_step = k_layers * (before_attn_pre + before_post_mlp_pre) +
                             k_moe_layers * before_moe_post + (k_layers - k_moe_layers) * before_dense_post;

  const double after_moe_post = time_ms([&] {
    for (int r0 = 0; r0 < s; r0 += k_merge_chunk) {
      const int cnt = std::min(k_merge_chunk, s - r0);
      tela::magi2::ops::mhc_post_add(d_s.get() + std::size_t(r0) * mhc_dim,
                                     d_branch.get() + std::size_t(r0) * hidden, d_merge.get(),
                                     d_hp.get() + std::size_t(r0) * 4u, d_hr.get() + std::size_t(r0) * 16u,
                                     d_s.get() + std::size_t(r0) * mhc_dim, cnt, hidden, stream);
    }
  });

  std::printf("\n=== Scene 10 mHC Microbenchmark (s=%d, hidden=%d, mhc_dim=%d, L2=%.1f MiB, SMs=%d) ===\n", s, hidden,
              mhc_dim, double(facts.l2) / double(1 << 20), facts.sms);
  std::printf("BEFORE (chunk=65536, .cs, unfused):\n"
              "  attn_pre=%.3f ms | attn_post+mlp_pre=%.3f ms | moe_post=%.3f ms (after_post_add=%.3f ms) | "
              "40-layer step=%.1f ms\n",
              before_attn_pre, before_post_mlp_pre, before_moe_post, after_moe_post, before_step);

  for (tela::magi2::ops::CacheHint hint : {tela::magi2::ops::CacheHint::l2, tela::magi2::ops::CacheHint::stream}) {
    const char* hname = (hint == tela::magi2::ops::CacheHint::l2) ? "ca(l2)" : "cs(stream)";
    const std::array<int, 10> chunks = (hint == tela::magi2::ops::CacheHint::l2)
                                           ? std::array<int, 10>{512, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 2048, 65536}
                                           : std::array<int, 10>{512, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 2048, 65536};
    for (int chunk : chunks) {
      const double a_pre = time_ms([&] {
        for (int r0 = 0; r0 < s; r0 += chunk) {
          const int cnt = std::min(chunk, s - r0);
          const auto* sc = d_s.get() + std::size_t(r0) * mhc_dim;
          auto* xc = d_x.get() + std::size_t(r0) * hidden;
          tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(sc, d_pw.get(), d_bias.get(), d_hlog.get(), cnt, mhc_dim,
                                                             24, k_eps, stream, hint, d_ws.get(), max_ws_b);
          tela::magi2::ops::mhc_pre_rms_norm(sc, d_hlog.get(), d_pn.get(), k_eps, d_hp.get() + std::size_t(r0) * 4u,
                                             d_hr.get() + std::size_t(r0) * 16u, xc, cnt, hidden, stream);
          tela::magi2::ops::bf16_skinny_proj_to_f32(xc, d_lg.get(), nullptr,
                                                    d_glog.get() + std::size_t(r0) * q_heads, cnt, hidden, q_heads,
                                                    stream, tela::magi2::ops::CacheHint::stream, d_ws.get(), max_ws_b);
        }
      });
      const double p_mpre = time_ms([&] {
        for (int r0 = 0; r0 < s; r0 += chunk) {
          const int cnt = std::min(chunk, s - r0);
          auto* sc = d_s.get() + std::size_t(r0) * mhc_dim;
          auto* xc = d_x.get() + std::size_t(r0) * hidden;
          auto* hp = d_hp.get() + std::size_t(r0) * 4u;
          auto* hr = d_hr.get() + std::size_t(r0) * 16u;
          tela::magi2::ops::mhc_post(sc, xc, hp, hr, sc, cnt, hidden, stream);
          tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(sc, d_pw.get(), d_bias.get(), d_hlog.get(), cnt, mhc_dim,
                                                             24, k_eps, stream, hint, d_ws.get(), max_ws_b);
          tela::magi2::ops::mhc_pre_rms_norm(sc, d_hlog.get(), d_pn.get(), k_eps, hp, hr, xc, cnt, hidden, stream);
        }
      });
      const double step_ms = k_layers * (a_pre + p_mpre) + k_moe_layers * after_moe_post +
                             (k_layers - k_moe_layers) * before_dense_post;
      const double pct = 100.0 * (before_step - step_ms) / before_step;
      std::printf("AFTER %-10s chunk=%5d (s=%.1f MiB): attn_pre=%.3f | post+mpre=%.3f | step=%.1f ms (%+.1f%%, %.2fx)\n",
                  hname, chunk, double(std::size_t(chunk) * mhc_dim * 2u) / double(1 << 20), a_pre, p_mpre, step_ms,
                  -pct, before_step / step_ms);
    }
  }
}

}  // namespace

int main() {
  return run_gpu("magi2_mhc_patch_rope96_oracle", [] {
    GpuContext ctx;
    const std::size_t owned0 = ledger_device_owned_bytes();
    VramScope vram;
    test_mhc_oracle(ctx);
    test_mhc_fusion_oracle(ctx);
    test_rope96_oracle(ctx);
    test_time_patch_gate_permute_oracle(ctx);
    test_vec8_bf16_ops_parity(ctx);
    bench_mhc_scene10(ctx);
    vram.check_clean("magi2_mhc_patch_rope96_oracle");
    TELA_TEST_EQ(ledger_device_owned_bytes(), owned0);
    tela::cuda::memory_ledger().verify();
    TELA_TEST_CHECK(tela::cuda::memory_ledger().snapshot().healthy);
  });
}
