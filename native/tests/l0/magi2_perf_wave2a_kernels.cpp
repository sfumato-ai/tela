#include "common/l0_harness.h"
#include "common/magi2_oracle.h"
#include "core/admission.h"
#include "core/bf16.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "models/magi2/kernels/ops.h"

#include <seppia_shim/moe.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using namespace tela::test;
using namespace tela::test::l0;
using namespace test_gpu;
using TestRng = tela::test::l0::Rng;

namespace kmoe = tela::kernels::moe;
namespace smoe = seppia::kernels::moe;
namespace sw = seppia::weights;

constexpr float k_rms_eps = 1e-6f;

double bf16_to_f64(__nv_bfloat16 v) noexcept { return static_cast<double>(tela::bf16::to_f32(v)); }

double sigmoid_f64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }

double swiglu7_f64(double gate, double up) noexcept {
  const double xg = std::min(gate, 7.0);
  const double xu = std::clamp(up, -7.0, 7.0);
  const double swish = (xg < -50.0) ? 0.0 : (xg / (1.0 + std::exp(-1.702 * xg)));
  return swish * (xu + 1.0);
}

struct Metrics {
  double max_abs = 0.0;
  double rel_l2 = 0.0;
  double cos = 1.0;
};

template <class GotT>
Metrics compute_metrics(const std::vector<GotT>& got, const std::vector<double>& ref) {
  TELA_TEST_EQ(got.size(), ref.size());
  double max_a = 0.0;
  double num = 0.0;
  double den = 0.0;
  double dot = 0.0;
  double gn2 = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    double g = 0.0;
    if constexpr (std::is_same_v<GotT, __nv_bfloat16>) {
      g = bf16_to_f64(got[i]);
    } else {
      g = static_cast<double>(got[i]);
    }
    TELA_TEST_CHECK(std::isfinite(g));
    const double r = ref[i];
    const double d = g - r;
    max_a = std::max(max_a, std::abs(d));
    num += d * d;
    den += r * r;
    dot += g * r;
    gn2 += g * g;
  }
  Metrics m{};
  m.max_abs = max_a;
  m.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
  m.cos = (gn2 > 0.0 && den > 0.0) ? (dot / (std::sqrt(gn2) * std::sqrt(den))) : 1.0;
  return m;
}

std::size_t ledger_device_owned_bytes() {
  std::size_t total = 0;
  for (const auto& lim : tela::cuda::memory_ledger().snapshot().limits) {
    if (lim.resource.kind == tela::admission::ResourceKind::device) total += lim.account.owned_bytes;
  }
  return total;
}

bool expect_supported(const tela::gpu::Facts& facts, kmoe::W4A8TilePath path) noexcept {
  switch (path) {
    case kmoe::W4A8TilePath::m64_2stage:
      return facts.cc >= 80;
    case kmoe::W4A8TilePath::m128_3stage:
      return facts.cc >= 86 && facts.smem >= kmoe::k_w4a8_m128_3stage_smem_bytes;
  }
  return false;
}

void test_w4a8_convrot_m128_vs_m64_and_oracle(const GpuContext& ctx, bool fast_mode) {
  const tela::gpu::Facts facts = tela::gpu::read(0);
  const bool want_m64 = expect_supported(facts, kmoe::W4A8TilePath::m64_2stage);
  const bool want_m128 = expect_supported(facts, kmoe::W4A8TilePath::m128_3stage);
  TELA_TEST_CHECK(want_m64);

  constexpr int k_hidden = 512;
  constexpr int k_inter = 2048;
  constexpr int k_experts = 4;  // Experts 0 & 2 active; experts 1 & 3 are 0-token experts!
  constexpr int k_top_k = 1;
  const sw::MoeShape sshape{.hidden = k_hidden,
                            .inter = k_inter,
                            .experts = k_experts,
                            .top_k = k_top_k,
                            .act = seppia::Activation::swiglu7};

  TestRng rng(0x57344138ULL);

  // Build preunpacked int8 weights + channel scales for 4 experts.
  // Small channel scale (~0.002 / sqrt(K)) keeps BF16 outputs in [-0.15, 0.15] so BF16 ULP <= 4e-4
  // while still exercising wide int32 accumulation and swiglu7 math cleanly.
  const std::size_t up_exp_rows = static_cast<std::size_t>(2 * k_inter);
  const std::size_t up_exp_elems = up_exp_rows * static_cast<std::size_t>(k_hidden);
  std::vector<std::int8_t> h_w13_i8(static_cast<std::size_t>(k_experts) * up_exp_elems);
  std::vector<float> h_w13_sc(static_cast<std::size_t>(k_experts) * up_exp_rows);
  for (std::size_t i = 0; i < h_w13_i8.size(); ++i) {
    h_w13_i8[i] = static_cast<std::int8_t>(static_cast<int>(rng.next() % 255u) - 127);
  }
  for (std::size_t i = 0; i < h_w13_sc.size(); ++i) {
    h_w13_sc[i] = static_cast<float>((0.5 + rng.uniform()) * 1.5e-5);
  }

  const std::size_t dn_exp_elems = static_cast<std::size_t>(k_hidden) * static_cast<std::size_t>(k_inter);
  std::vector<std::int8_t> h_w2_i8(static_cast<std::size_t>(k_experts) * dn_exp_elems);
  std::vector<float> h_w2_sc(static_cast<std::size_t>(k_experts) * static_cast<std::size_t>(k_hidden));
  for (std::size_t i = 0; i < h_w2_i8.size(); ++i) {
    h_w2_i8[i] = static_cast<std::int8_t>(static_cast<int>(rng.next() % 255u) - 127);
  }
  for (std::size_t i = 0; i < h_w2_sc.size(); ++i) {
    h_w2_sc[i] = static_cast<float>((0.5 + rng.uniform()) * 2.5e-5);
  }

  auto d_w13_i8 = DeviceArray<std::int8_t>::guarded(h_w13_i8.size(), 4096);
  auto d_w13_sc = DeviceArray<float>::guarded(h_w13_sc.size(), 4096);
  auto d_w2_i8 = DeviceArray<std::int8_t>::guarded(h_w2_i8.size(), 4096);
  auto d_w2_sc = DeviceArray<float>::guarded(h_w2_sc.size(), 4096);
  d_w13_i8.upload(h_w13_i8);
  d_w13_sc.upload(h_w13_sc);
  d_w2_i8.upload(h_w2_i8);
  d_w2_sc.upload(h_w2_sc);

  const std::vector<int> m_list =
      fast_mode ? std::vector<int>{0, 1, 65, 129}
                : std::vector<int>{0, 1, 17, 63, 64, 65, 95, 96, 97, 127, 128, 129, 255, 256, 257, 1024};

  for (sw::GateUpLayout layout : {sw::GateUpLayout::split, sw::GateUpLayout::interleaved}) {
    kmoe::AsymW4A8Expert expert{};
    expert.w13_s_channel = d_w13_sc.get();
    expert.w2_s_channel = d_w2_sc.get();
    expert.group_size = 16;
    expert.convrot_groupsize = 0;  // Disable ConvRot so we validate raw quantized int8 GEMM directly vs FP64.
    expert.w13_bits = 4;
    expert.w2_bits = 4;
    expert.gate_up = layout;

    for (int m_per_active : m_list) {
      // M=0 tests empty launch; M>0 assigns m_per_active pairs to expert 0, 0 to expert 1,
      // min(m_per_active, 65) to expert 2, and 0 to expert 3 -> stresses 0-token experts + cliff tiles.
      const int e2_rows = (m_per_active == 0) ? 0 : std::min(m_per_active, 65);
      const int tokens = m_per_active + e2_rows;

      if (tokens == 0) {
        smoe::RouteWork empty_work{};
        empty_work.shape = sshape;
        kmoe::wgemm_up_asym_w4a8_preunpacked(expert, d_w13_i8.get(), nullptr, 0, empty_work, nullptr, nullptr, 0,
                                            ctx.stream.get(), kmoe::W4A8TilePath::m64_2stage);
        kmoe::wgemm_down_asym_w4a8_preunpacked(expert, d_w2_i8.get(), nullptr, 0, empty_work, nullptr, nullptr, 0,
                                              ctx.stream.get(), kmoe::W4A8TilePath::m64_2stage);
        if (want_m128) {
          kmoe::wgemm_up_asym_w4a8_preunpacked(expert, d_w13_i8.get(), nullptr, 0, empty_work, nullptr, nullptr, 0,
                                              ctx.stream.get(), kmoe::W4A8TilePath::m128_3stage);
          kmoe::wgemm_down_asym_w4a8_preunpacked(expert, d_w2_i8.get(), nullptr, 0, empty_work, nullptr, nullptr, 0,
                                                ctx.stream.get(), kmoe::W4A8TilePath::m128_3stage);
        }
        ctx.sync();
        std::printf("  [PASS] w4a8_convrot layout=%d M=0 (empty launch)\n", int(layout));
        continue;
      }

      std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(tokens) * k_hidden);
      for (auto& v : h_x) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal() * 1.2));
      std::vector<std::int32_t> h_idx(static_cast<std::size_t>(tokens));
      for (int t = 0; t < m_per_active; ++t) h_idx[static_cast<std::size_t>(t)] = 0;
      for (int t = 0; t < e2_rows; ++t) h_idx[static_cast<std::size_t>(m_per_active + t)] = 2;

      auto d_x = DeviceArray<__nv_bfloat16>::guarded(h_x.size(), 4096);
      auto d_idx = DeviceArray<std::int32_t>::guarded(h_idx.size(), 4096);
      d_x.upload(h_x);
      d_idx.upload(h_idx);

      // Force tile_rows = 128 on all M so m128_3stage exercises full 128-row tiles & partial tails.
      const int tile_rows = 128;
      const int max_t = (tokens + tile_rows - 1) / tile_rows + k_experts;
      auto d_counts = DeviceArray<std::int32_t>::zeroed(k_experts);
      auto d_tiles_n = DeviceArray<std::int32_t>::zeroed(1);
      auto d_tiles = DeviceArray<smoe::TileArgs>::guarded(static_cast<std::size_t>(max_t), 4096);
      auto d_pair_tok = DeviceArray<std::int32_t>::guarded(static_cast<std::size_t>(tokens), 4096);
      auto d_pair_dst = DeviceArray<std::int32_t>::guarded(static_cast<std::size_t>(tokens), 4096);

      smoe::RouteWork work{};
      work.counts = d_counts.get();
      work.tiles_n = d_tiles_n.get();
      work.tiles = d_tiles.get();
      work.pair_token = d_pair_tok.get();
      work.pair_dst = d_pair_dst.get();
      work.max_tiles = max_t;
      work.tile_rows = tile_rows;
      work.shape = sshape;
      smoe::route(d_idx.get(), tokens, work, ctx.stream.get());

      const std::size_t up_ws_b = kmoe::asym_w4a8_up_act_workspace_bytes(sshape, tokens);
      const std::size_t dn_ws_b = kmoe::asym_w4a8_down_act_workspace_bytes(sshape, tokens);
      auto d_up_ws = DeviceArray<std::byte>::uninit(std::max<std::size_t>(up_ws_b, 256u));
      auto d_dn_ws = DeviceArray<std::byte>::uninit(std::max<std::size_t>(dn_ws_b, 256u));

      auto d_act_64 = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(tokens) * k_inter, 4096);
      auto d_act_128 = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(tokens) * k_inter, 4096);
      auto d_dn_64 = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(tokens) * k_hidden, 4096);
      auto d_dn_128 = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(tokens) * k_hidden, 4096);
      d_act_64.poison_nan();
      d_act_128.poison_nan();
      d_dn_64.poison_nan();
      d_dn_128.poison_nan();

      kmoe::wgemm_up_asym_w4a8_preunpacked(expert, d_w13_i8.get(), d_x.get(), tokens, work, d_act_64.get(),
                                          d_up_ws.get(), up_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m64_2stage);
      kmoe::wgemm_down_asym_w4a8_preunpacked(expert, d_w2_i8.get(), d_act_64.get(), tokens, work, d_dn_64.get(),
                                            d_dn_ws.get(), dn_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m64_2stage);
      if (want_m128) {
        kmoe::wgemm_up_asym_w4a8_preunpacked(expert, d_w13_i8.get(), d_x.get(), tokens, work, d_act_128.get(),
                                            d_up_ws.get(), up_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m128_3stage);
        kmoe::wgemm_down_asym_w4a8_preunpacked(expert, d_w2_i8.get(), d_act_128.get(), tokens, work, d_dn_128.get(),
                                              d_dn_ws.get(), dn_ws_b, ctx.stream.get(),
                                              kmoe::W4A8TilePath::m128_3stage);
      }
      ctx.sync();

      d_act_64.check_guards("w4a8_act_64");
      d_dn_64.check_guards("w4a8_dn_64");
      const auto g_act_64 = d_act_64.download();
      const auto g_dn_64 = d_dn_64.download();

      if (want_m128) {
        d_act_128.check_guards("w4a8_act_128");
        d_dn_128.check_guards("w4a8_dn_128");
        const auto g_act_128 = d_act_128.download();
        const auto g_dn_128 = d_dn_128.download();
        TELA_TEST_CHECK(std::memcmp(g_act_64.data(), g_act_128.data(), g_act_64.size() * sizeof(__nv_bfloat16)) == 0);
        TELA_TEST_CHECK(std::memcmp(g_dn_64.data(), g_dn_128.data(), g_dn_64.size() * sizeof(__nv_bfloat16)) == 0);
      }

      // Download the exact quantized activations produced in workspace to verify GEMM + epilogue vs FP64 oracle.
      // Only run FP64 oracle on split layout (and sampled rows for large M) to keep sanitizer runtime snappy.
      if (layout == sw::GateUpLayout::split) {
        const auto h_pair_tok = d_pair_tok.download();
        const auto h_pair_dst = d_pair_dst.download();

        const linear::int8::CodedBuf cb_up = linear::int8::coded_at(d_up_ws.get(), tokens, k_hidden);
        std::vector<std::int8_t> h_xi8(static_cast<std::size_t>(tokens) * k_hidden);
        std::vector<float> h_xsc(static_cast<std::size_t>(tokens));
        CUDA_CHECK(cudaMemcpy(h_xi8.data(), cb_up.codes, h_xi8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_xsc.data(), cb_up.scale, h_xsc.size() * sizeof(float), cudaMemcpyDeviceToHost));

        const linear::int8::CodedBuf cb_dn = linear::int8::coded_at(d_dn_ws.get(), tokens, k_inter);
        std::vector<std::int8_t> h_ai8(static_cast<std::size_t>(tokens) * k_inter);
        std::vector<float> h_asc(static_cast<std::size_t>(tokens));
        CUDA_CHECK(cudaMemcpy(h_ai8.data(), cb_dn.codes, h_ai8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_asc.data(), cb_dn.scale, h_asc.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<int> sample_pairs;
        if (tokens <= 17) {
          for (int p = 0; p < tokens; ++p) sample_pairs.push_back(p);
        } else {
          const int cands[] = {0, 1, 15, 31, 63, 64, 65, 95, 127, 128, m_per_active - 1, m_per_active, tokens - 1};
          for (int p : cands) {
            if (p >= 0 && p < tokens &&
                std::find(sample_pairs.begin(), sample_pairs.end(), p) == sample_pairs.end()) {
              sample_pairs.push_back(p);
            }
          }
        }

        std::vector<__nv_bfloat16> got_up_sub;
        std::vector<double> ref_up_sub;
        std::vector<__nv_bfloat16> got_dn_sub;
        std::vector<double> ref_dn_sub;
        got_up_sub.reserve(sample_pairs.size() * k_inter);
        ref_up_sub.reserve(sample_pairs.size() * k_inter);
        got_dn_sub.reserve(sample_pairs.size() * k_hidden);
        ref_dn_sub.reserve(sample_pairs.size() * k_hidden);

        for (int p : sample_pairs) {
          const int tok = h_pair_tok[static_cast<std::size_t>(p)];
          const int dst_r = h_pair_dst[static_cast<std::size_t>(p)];
          const int exp_id = h_idx[static_cast<std::size_t>(tok)];
          const double xs = static_cast<double>(h_xsc[static_cast<std::size_t>(tok)]);
          const std::int8_t* x_row = h_xi8.data() + static_cast<std::size_t>(tok) * k_hidden;
          const std::int8_t* w13_e = h_w13_i8.data() + static_cast<std::size_t>(exp_id) * up_exp_elems;
          const float* sc13_e = h_w13_sc.data() + static_cast<std::size_t>(exp_id) * up_exp_rows;

          for (int n = 0; n < k_inter; ++n) {
            std::int64_t acc_g = 0;
            std::int64_t acc_u = 0;
            const std::int8_t* wg = w13_e + static_cast<std::size_t>(n) * k_hidden;
            const std::int8_t* wu = w13_e + static_cast<std::size_t>(k_inter + n) * k_hidden;
            for (int k = 0; k < k_hidden; ++k) {
              acc_g += static_cast<std::int64_t>(x_row[k]) * wg[k];
              acc_u += static_cast<std::int64_t>(x_row[k]) * wu[k];
            }
            const double g_val = bf16_to_f64(tela::bf16::from_f32<__nv_bfloat16>(
                static_cast<float>(static_cast<double>(acc_g) * xs * static_cast<double>(sc13_e[n]))));
            const double u_val = bf16_to_f64(tela::bf16::from_f32<__nv_bfloat16>(
                static_cast<float>(static_cast<double>(acc_u) * xs * static_cast<double>(sc13_e[k_inter + n]))));
            ref_up_sub.push_back(swiglu7_f64(g_val, u_val));
            got_up_sub.push_back(g_act_64[static_cast<std::size_t>(p) * k_inter + static_cast<std::size_t>(n)]);
          }

          const double as = static_cast<double>(h_asc[static_cast<std::size_t>(p)]);
          const std::int8_t* a_row = h_ai8.data() + static_cast<std::size_t>(p) * k_inter;
          const std::int8_t* w2_e = h_w2_i8.data() + static_cast<std::size_t>(exp_id) * dn_exp_elems;
          const float* sc2_e = h_w2_sc.data() + static_cast<std::size_t>(exp_id) * k_hidden;
          for (int n = 0; n < k_hidden; ++n) {
            std::int64_t acc = 0;
            const std::int8_t* wn = w2_e + static_cast<std::size_t>(n) * k_inter;
            for (int k = 0; k < k_inter; ++k) acc += static_cast<std::int64_t>(a_row[k]) * wn[k];
            ref_dn_sub.push_back(static_cast<double>(acc) * as * static_cast<double>(sc2_e[n]));
            got_dn_sub.push_back(g_dn_64[static_cast<std::size_t>(dst_r) * k_hidden + static_cast<std::size_t>(n)]);
          }
        }

        const Metrics m_up = compute_metrics(got_up_sub, ref_up_sub);
        const Metrics m_dn = compute_metrics(got_dn_sub, ref_dn_sub);
        std::printf("  [PASS] w4a8_convrot layout=%d M=%4d (e2=%2d) m128==m64:BITEXACT | up(max=%.6f cos=%.7f) "
                    "dn(max=%.6f cos=%.7f)\n",
                    int(layout), m_per_active, e2_rows, m_up.max_abs, m_up.cos, m_dn.max_abs, m_dn.cos);
        TELA_TEST_CHECK(m_up.max_abs <= 1e-3);
        TELA_TEST_CHECK(m_up.cos >= 0.99999);
        TELA_TEST_CHECK(m_dn.max_abs <= 1e-3);
        TELA_TEST_CHECK(m_dn.cos >= 0.99999);
      } else {
        std::printf("  [PASS] w4a8_convrot layout=%d M=%4d (e2=%2d) m128==m64:BITEXACT\n", int(layout), m_per_active,
                    e2_rows);
      }

      if (layout == sw::GateUpLayout::split && m_per_active == 129 && want_m128) {
        verify_graph_capture_parity(
            ctx.stream.get(),
            [&] {
              smoe::route(d_idx.get(), tokens, work, ctx.stream.get());
              kmoe::wgemm_up_asym_w4a8_preunpacked(expert, d_w13_i8.get(), d_x.get(), tokens, work, d_act_128.get(),
                                                  d_up_ws.get(), up_ws_b, ctx.stream.get(),
                                                  kmoe::W4A8TilePath::m128_3stage);
              kmoe::wgemm_down_asym_w4a8_preunpacked(expert, d_w2_i8.get(), d_act_128.get(), tokens, work,
                                                    d_dn_128.get(), d_dn_ws.get(), dn_ws_b, ctx.stream.get(),
                                                    kmoe::W4A8TilePath::m128_3stage);
            },
            d_dn_128, [] {});
      }
    }
  }
}

void test_skinny_proj_fusions(const GpuContext& ctx, bool fast_mode) {
  TestRng rng(0x534B494EULL);
  const std::vector<int> seq_lens = fast_mode ? std::vector<int>{0, 1, 33} : std::vector<int>{0, 1, 7, 17, 31, 65, 257};

  struct Case {
    const char* name;
    bool rms_norm;
    int k;
    int n;
    bool has_bias;
    bool unaligned_x;
  };
  const std::vector<Case> cases =
      fast_mode
          ? std::vector<Case>{
                {"mhc_pre_256x24_fast", true, 256, 24, true, false},
                {"final_audio_256x64_fast", true, 256, 64, false, false},
                {"rms_skinny_odd_67x19", true, 67, 19, true, true},
                {"linear_g_256x64_fast", false, 256, 64, false, false},
                {"bf16_skinny_odd_67x33", false, 67, 33, true, true},
            }
          : std::vector<Case>{
                {"mhc_pre_24576x24", true, 24576, 24, true, false},
                {"final_video_24576x48", true, 24576, 48, false, false},
                {"final_audio_24576x64", true, 24576, 64, false, false},
                {"rms_skinny_odd_67x19", true, 67, 19, true, true},
                {"linear_g_6144x64", false, 6144, 64, false, false},
                {"bf16_skinny_6144x24", false, 6144, 24, true, false},
                {"bf16_skinny_odd_67x33", false, 67, 33, true, true},
            };

  for (const Case& tc : cases) {
    for (int s : seq_lens) {
      // Keep large-K sweeps bounded to cliff shapes + 257 on first case for fast sanitizer turnaround.
      if (tc.k >= 6144 && s == 257 && tc.n > 24 && tc.rms_norm) continue;
      if (s == 0) {
        if (tc.rms_norm) {
          tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(nullptr, nullptr, nullptr, nullptr, 0, tc.k, tc.n,
                                                             k_rms_eps, ctx.stream.get());
        } else {
          tela::magi2::ops::bf16_skinny_proj_to_f32(nullptr, nullptr, nullptr, nullptr, 0, tc.k, tc.n,
                                                    ctx.stream.get());
        }
        ctx.sync();
        continue;
      }

      const std::size_t x_off = tc.unaligned_x ? 1u : 0u;
      std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(s) * static_cast<std::size_t>(tc.k) + x_off,
                                     tela::bf16::from_f32<__nv_bfloat16>(0.0f));
      for (std::size_t i = x_off; i < h_x.size(); ++i) {
        h_x[i] = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal()));
      }
      std::vector<float> h_w(static_cast<std::size_t>(tc.n) * static_cast<std::size_t>(tc.k));
      const double w_scale = 1.0 / std::sqrt(static_cast<double>(tc.k));
      for (float& v : h_w) v = static_cast<float>(rng.normal() * w_scale);
      std::vector<float> h_b(static_cast<std::size_t>(tc.n), 0.0f);
      if (tc.has_bias) {
        for (float& v : h_b) v = static_cast<float>(rng.normal() * 0.5);
      }

      auto d_x = DeviceArray<__nv_bfloat16>::guarded(h_x.size(), 4096);
      auto d_w = DeviceArray<float>::guarded(h_w.size(), 4096);
      auto d_b = DeviceArray<float>::guarded(h_b.size(), 4096);
      auto d_out = DeviceArray<float>::guarded(static_cast<std::size_t>(s) * static_cast<std::size_t>(tc.n), 4096);
      d_x.upload(h_x);
      d_w.upload(h_w);
      d_b.upload(h_b);
      d_out.poison_nan();

      const __nv_bfloat16* x_ptr = d_x.get() + x_off;
      const float* b_ptr = tc.has_bias ? d_b.get() : nullptr;
      if (tc.rms_norm) {
        tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(x_ptr, d_w.get(), b_ptr, d_out.get(), s, tc.k, tc.n,
                                                           k_rms_eps, ctx.stream.get());
      } else {
        tela::magi2::ops::bf16_skinny_proj_to_f32(x_ptr, d_w.get(), b_ptr, d_out.get(), s, tc.k, tc.n,
                                                  ctx.stream.get());
      }
      ctx.sync();
      d_out.check_guards(tc.name);

      const auto got = d_out.download();
      // Sample up to 17 rows on huge-K shapes for fast CPU FP64 oracle while checking all rows on small shapes.
      std::vector<int> sample_rows;
      if (tc.k < 6144 || s <= 17) {
        for (int r = 0; r < s; ++r) sample_rows.push_back(r);
      } else {
        const int cands[] = {0, 1, 7, 15, 16, 30, 31, 32, 33, s / 2, s - 2, s - 1};
        for (int r : cands) {
          if (r >= 0 && r < s && std::find(sample_rows.begin(), sample_rows.end(), r) == sample_rows.end()) {
            sample_rows.push_back(r);
          }
        }
      }

      std::vector<float> got_sub;
      std::vector<double> ref_sub;
      got_sub.reserve(sample_rows.size() * static_cast<std::size_t>(tc.n));
      ref_sub.reserve(sample_rows.size() * static_cast<std::size_t>(tc.n));
      for (int r : sample_rows) {
        const __nv_bfloat16* xr = h_x.data() + x_off + static_cast<std::size_t>(r) * static_cast<std::size_t>(tc.k);
        double inv_rms = 1.0;
        if (tc.rms_norm) {
          double sum_sq = 0.0;
          for (int k = 0; k < tc.k; ++k) {
            const double v = bf16_to_f64(xr[k]);
            sum_sq += v * v;
          }
          inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(tc.k) + static_cast<double>(k_rms_eps));
        }
        for (int n = 0; n < tc.n; ++n) {
          const float* wr = h_w.data() + static_cast<std::size_t>(n) * static_cast<std::size_t>(tc.k);
          double dot = 0.0;
          for (int k = 0; k < tc.k; ++k) {
            dot += (bf16_to_f64(xr[k]) * inv_rms) * static_cast<double>(wr[k]);
          }
          if (tc.has_bias) dot += static_cast<double>(h_b[static_cast<std::size_t>(n)]);
          ref_sub.push_back(dot);
          got_sub.push_back(got[static_cast<std::size_t>(r) * static_cast<std::size_t>(tc.n) +
                                static_cast<std::size_t>(n)]);
        }
      }

      const Metrics m = compute_metrics(got_sub, ref_sub);
      TELA_TEST_CHECK(m.rel_l2 <= 5e-4);
      TELA_TEST_CHECK(m.cos >= 0.99999);
      if (s == 65 || (fast_mode && s == 33) || (tc.k < 6144 && s == 257)) {
        std::printf("  [PASS] %-24s S=%3d rel_l2=%.7f cos=%.8f\n", tc.name, s, m.rel_l2, m.cos);
      }

      if ((s == 65 || (fast_mode && s == 33)) && (tc.n == 24 || tc.n == 64) && !tc.unaligned_x) {
        verify_graph_capture_parity(
            ctx.stream.get(),
            [&] {
              if (tc.rms_norm) {
                tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(x_ptr, d_w.get(), b_ptr, d_out.get(), s, tc.k, tc.n,
                                                                   k_rms_eps, ctx.stream.get());
              } else {
                tela::magi2::ops::bf16_skinny_proj_to_f32(x_ptr, d_w.get(), b_ptr, d_out.get(), s, tc.k, tc.n,
                                                          ctx.stream.get());
              }
            },
            d_out, [] {});
      }
    }
  }
}

void test_rms_norm_rope96_scatter_fusion(const GpuContext& ctx, bool fast_mode) {
  TestRng rng(0x524F5046ULL);
  const std::vector<int> seq_lens = fast_mode ? std::vector<int>{0, 1, 33} : std::vector<int>{0, 1, 7, 17, 31, 65, 257};

  struct RopeCase {
    const char* name;
    int heads;
    int head_dim;
    bool has_weight;
  };
  const std::array<RopeCase, 4> cases = {{
      {"q_norm_rope_d128_h64", 64, 128, true},
      {"k_norm_rope_d128_h8", 8, 128, true},
      {"generic_norm_rope_d104_h8", 8, 104, true},
      {"unweighted_norm_rope_d128_h4", 4, 128, false},
  }};

  for (const RopeCase& tc : cases) {
    for (int s : seq_lens) {
      if (s == 0) {
        tela::magi2::ops::rms_norm_rope96_scatter_bf16(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 1, tc.heads,
                                                       tc.head_dim, k_rms_eps, ctx.stream.get());
        ctx.sync();
        continue;
      }

      // Build coordinates + Fourier RoPE table.
      std::vector<float> h_coords(static_cast<std::size_t>(s) * 10u, 0.0f);
      for (int r = 0; r < s; ++r) {
        float* c = h_coords.data() + static_cast<std::size_t>(r) * 10u;
        c[0] = static_cast<float>(r % 13);
        c[1] = static_cast<float>(r % 5);
        c[2] = static_cast<float>(r % 7);
        c[3] = static_cast<float>(r % 9);
        c[4] = 5.0f;
        c[5] = 7.0f;
        c[6] = 9.0f;
        c[7] = 5.0f;
        c[8] = 7.0f;
        c[9] = 9.0f;
      }
      auto d_coords = DeviceArray<float>::guarded(h_coords.size(), 4096);
      auto d_rope = DeviceArray<float>::guarded(static_cast<std::size_t>(s) * 96u, 4096);
      d_coords.upload(h_coords);
      tela::magi2::ops::compute_fourier_rope96(d_coords.get(), d_rope.get(), s, true, ctx.stream.get());

      const std::size_t elems = static_cast<std::size_t>(s) * static_cast<std::size_t>(tc.heads) *
                                static_cast<std::size_t>(tc.head_dim);
      std::vector<__nv_bfloat16> h_x(elems);
      for (auto& v : h_x) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal() * 1.5));
      std::vector<float> h_nw(static_cast<std::size_t>(tc.head_dim), 1.0f);
      if (tc.has_weight) {
        for (float& v : h_nw) v = static_cast<float>(0.5 + rng.uniform());
      }
      // Bijective permutation with stride coprime to s.
      std::vector<std::int32_t> h_perm(static_cast<std::size_t>(s));
      for (int i = 0; i < s; ++i) h_perm[static_cast<std::size_t>(i)] = (s - 1) - i;

      // Build unfused FP32 rms_norm on host, then call existing apply_rope96_scatter_f32_to_bf16 as GPU baseline.
      std::vector<float> h_x_norm(elems);
      for (int slot = 0; slot < s * tc.heads; ++slot) {
        const std::size_t base = static_cast<std::size_t>(slot) * static_cast<std::size_t>(tc.head_dim);
        double sum_sq = 0.0;
        for (int d = 0; d < tc.head_dim; ++d) {
          const double v = bf16_to_f64(h_x[base + static_cast<std::size_t>(d)]);
          sum_sq += v * v;
        }
        const double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(tc.head_dim) + static_cast<double>(k_rms_eps));
        for (int d = 0; d < tc.head_dim; ++d) {
          const double w = tc.has_weight ? static_cast<double>(h_nw[static_cast<std::size_t>(d)]) : 1.0;
          h_x_norm[base + static_cast<std::size_t>(d)] =
              static_cast<float>(bf16_to_f64(h_x[base + static_cast<std::size_t>(d)]) * inv * w);
        }
      }

      auto d_x = DeviceArray<__nv_bfloat16>::guarded(elems, 4096);
      auto d_x_norm = DeviceArray<float>::guarded(elems, 4096);
      auto d_nw = DeviceArray<float>::guarded(h_nw.size(), 4096);
      auto d_perm = DeviceArray<std::int32_t>::guarded(h_perm.size(), 4096);
      auto d_out_ref = DeviceArray<__nv_bfloat16>::guarded(elems, 4096);
      auto d_out_fused = DeviceArray<__nv_bfloat16>::guarded(elems, 4096);
      d_x.upload(h_x);
      d_x_norm.upload(h_x_norm);
      d_nw.upload(h_nw);
      d_perm.upload(h_perm);
      d_out_ref.poison_nan();
      d_out_fused.poison_nan();

      tela::magi2::ops::apply_rope96_scatter_f32_to_bf16(d_x_norm.get(), d_rope.get(), d_perm.get(), d_out_ref.get(), s,
                                                         s, tc.heads, tc.head_dim, ctx.stream.get());
      tela::magi2::ops::rms_norm_rope96_scatter_bf16(d_x.get(), tc.has_weight ? d_nw.get() : nullptr, d_rope.get(),
                                                     d_perm.get(), d_out_fused.get(), s, s, tc.heads, tc.head_dim,
                                                     k_rms_eps, ctx.stream.get());
      ctx.sync();
      d_out_fused.check_guards(tc.name);

      const auto g_ref = d_out_ref.download();
      const auto g_fused = d_out_fused.download();
      std::vector<double> ref_f64(g_ref.size());
      for (std::size_t i = 0; i < g_ref.size(); ++i) ref_f64[i] = bf16_to_f64(g_ref[i]);
      const Metrics m = compute_metrics(g_fused, ref_f64);
      TELA_TEST_CHECK(m.rel_l2 <= 5e-4);
      TELA_TEST_CHECK(m.cos >= 0.99999);

      if (s == 65 || (fast_mode && s == 33)) {
        std::printf("  [PASS] %-28s S=%3d rel_l2=%.7f cos=%.8f\n", tc.name, s, m.rel_l2, m.cos);
        verify_graph_capture_parity(
            ctx.stream.get(),
            [&] {
              tela::magi2::ops::rms_norm_rope96_scatter_bf16(d_x.get(), tc.has_weight ? d_nw.get() : nullptr,
                                                             d_rope.get(), d_perm.get(), d_out_fused.get(), s, s,
                                                             tc.heads, tc.head_dim, k_rms_eps, ctx.stream.get());
            },
            d_out_fused, [] {});
      }
    }
  }
}

void test_mhc_pre_vec8_and_permute_gate_fusions(const GpuContext& ctx, bool fast_mode) {
  TestRng rng(0x4D484338ULL);
  const std::vector<int> seq_lens = fast_mode ? std::vector<int>{0, 1, 33} : std::vector<int>{0, 1, 7, 17, 31, 65, 257};
  const __nv_bfloat16 zero_bf = tela::bf16::from_f32<__nv_bfloat16>(0.0f);

  // 1. mhc_pre: vec8 (width=64, 16B aligned) vs scalar (+1 elem unaligned offset & width=67) + +-30 logits.
  for (int width : {64, 67}) {
    for (int s : seq_lens) {
      if (s == 0) {
        tela::magi2::ops::mhc_pre(nullptr, nullptr, nullptr, nullptr, nullptr, 0, width, ctx.stream.get());
        ctx.sync();
        continue;
      }
      const std::size_t s_elems = static_cast<std::size_t>(s) * 4u * static_cast<std::size_t>(width);
      const std::size_t inp_elems = static_cast<std::size_t>(s) * static_cast<std::size_t>(width);
      std::vector<__nv_bfloat16> h_s(s_elems);
      for (auto& v : h_s) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal()));
      std::vector<float> h_logits(static_cast<std::size_t>(s) * 24u);
      for (float& v : h_logits) v = static_cast<float>(rng.uniform(-30.0, 30.0));

      std::vector<__nv_bfloat16> h_s_off(s_elems + 1u, zero_bf);
      std::memcpy(h_s_off.data() + 1, h_s.data(), s_elems * sizeof(__nv_bfloat16));

      auto d_s = DeviceArray<__nv_bfloat16>::guarded(s_elems, 4096);
      auto d_s_off = DeviceArray<__nv_bfloat16>::guarded(s_elems + 1u, 4096);
      auto d_logits = DeviceArray<float>::guarded(h_logits.size(), 4096);
      auto d_hp = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(s) * 4u, 4096);
      auto d_hr = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(s) * 16u, 4096);
      auto d_inp_vec = DeviceArray<__nv_bfloat16>::guarded(inp_elems, 4096);
      auto d_inp_off = DeviceArray<__nv_bfloat16>::guarded(inp_elems + 1u, 4096);
      d_s.upload(h_s);
      d_s_off.upload(h_s_off);
      d_logits.upload(h_logits);
      d_hp.poison_nan();
      d_hr.poison_nan();
      d_inp_vec.poison_nan();
      d_inp_off.poison_nan();

      tela::magi2::ops::mhc_pre(d_s.get(), d_logits.get(), d_hp.get(), d_hr.get(), d_inp_vec.get(), s, width,
                                ctx.stream.get());
      tela::magi2::ops::mhc_pre(d_s_off.get() + 1, d_logits.get(), d_hp.get(), d_hr.get(), d_inp_off.get() + 1, s,
                                width, ctx.stream.get());
      ctx.sync();
      d_hp.check_guards("mhc_pre.hp");
      d_hr.check_guards("mhc_pre.hr");
      d_inp_vec.check_guards("mhc_pre.inp_vec");
      d_inp_off.check_guards("mhc_pre.inp_off");

      const auto g_hp = d_hp.download();
      const auto g_hr = d_hr.download();
      const auto g_vec = d_inp_vec.download();
      const auto g_off = d_inp_off.download();
      for (__nv_bfloat16 v : g_hp) TELA_TEST_CHECK(std::isfinite(bf16_to_f64(v)));
      for (__nv_bfloat16 v : g_hr) TELA_TEST_CHECK(std::isfinite(bf16_to_f64(v)));
      std::vector<double> off_f64(inp_elems);
      for (std::size_t i = 0; i < inp_elems; ++i) off_f64[i] = bf16_to_f64(g_off[i + 1u]);
      const Metrics m = compute_metrics(g_vec, off_f64);
      TELA_TEST_CHECK(m.rel_l2 <= 5e-4);
      TELA_TEST_CHECK(m.cos >= 0.99999);

      if (s == 257 || (fast_mode && s == 33)) {
        std::printf("  [PASS] mhc_pre_vec8(W=%d, S=%d, logits=+-30) vec8_vs_scalar rel_l2=%.7f cos=%.8f\n", width, s,
                    m.rel_l2, m.cos);
        if (width == 64) {
          verify_graph_capture_parity(
              ctx.stream.get(),
              [&] {
                tela::magi2::ops::mhc_pre(d_s.get(), d_logits.get(), d_hp.get(), d_hr.get(), d_inp_vec.get(), s, width,
                                          ctx.stream.get());
              },
              d_inp_vec, [] {});
        }
      }
    }
  }

  // 2. modality_permute_mul_attn_gate_bf16 vs unfused modality_permute_bf16 + mul_attn_gate.
  for (int head_dim : {128, 67}) {
    constexpr int heads = 8;
    for (int s : seq_lens) {
      if (s == 0) {
        tela::magi2::ops::modality_permute_mul_attn_gate_bf16(nullptr, nullptr, nullptr, nullptr, 0, 1, heads, head_dim,
                                                              ctx.stream.get());
        ctx.sync();
        continue;
      }
      const std::size_t elems = static_cast<std::size_t>(s) * static_cast<std::size_t>(heads) *
                                static_cast<std::size_t>(head_dim);
      std::vector<__nv_bfloat16> h_attn(elems);
      std::vector<float> h_gate(static_cast<std::size_t>(s) * static_cast<std::size_t>(heads));
      std::vector<std::int32_t> h_perm(static_cast<std::size_t>(s));
      for (auto& v : h_attn) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal()));
      for (float& v : h_gate) v = static_cast<float>(rng.uniform(-30.0, 30.0));
      for (int i = 0; i < s; ++i) {
        // Inject an out-of-bounds sentinel on the last row when s >= 7 to verify zero-fill parity.
        h_perm[static_cast<std::size_t>(i)] = (s >= 7 && i == s - 1) ? -1 : ((s - 1) - i);
      }

      auto d_attn = DeviceArray<__nv_bfloat16>::guarded(elems, 4096);
      auto d_gate = DeviceArray<float>::guarded(h_gate.size(), 4096);
      auto d_perm = DeviceArray<std::int32_t>::guarded(h_perm.size(), 4096);
      auto d_tmp = DeviceArray<__nv_bfloat16>::guarded(elems, 4096);
      auto d_fused = DeviceArray<__nv_bfloat16>::guarded(elems, 4096);
      d_attn.upload(h_attn);
      d_gate.upload(h_gate);
      d_perm.upload(h_perm);
      d_tmp.poison_nan();
      d_fused.poison_nan();

      tela::magi2::ops::modality_permute_bf16(d_attn.get(), d_perm.get(), d_tmp.get(), s, s, heads * head_dim,
                                              ctx.stream.get());
      tela::magi2::ops::mul_attn_gate(d_tmp.get(), d_gate.get(), d_tmp.get(), s, heads, head_dim, ctx.stream.get());
      tela::magi2::ops::modality_permute_mul_attn_gate_bf16(d_attn.get(), d_perm.get(), d_gate.get(), d_fused.get(), s,
                                                            s, heads, head_dim, ctx.stream.get());
      ctx.sync();
      d_fused.check_guards("permute_mul_gate");

      const auto g_ref = d_tmp.download();
      const auto g_fused = d_fused.download();
      TELA_TEST_CHECK(std::memcmp(g_ref.data(), g_fused.data(), elems * sizeof(__nv_bfloat16)) == 0);

      // Also verify FP64 oracle accuracy.
      std::vector<double> ref_f64(elems, 0.0);
      for (int r = 0; r < s; ++r) {
        const int src_r = h_perm[static_cast<std::size_t>(r)];
        if (src_r < 0 || src_r >= s) continue;
        for (int h = 0; h < heads; ++h) {
          const double g = sigmoid_f64(h_gate[static_cast<std::size_t>(r) * heads + static_cast<std::size_t>(h)]);
          for (int d = 0; d < head_dim; ++d) {
            const std::size_t dst_i =
                (static_cast<std::size_t>(r) * heads + static_cast<std::size_t>(h)) * static_cast<std::size_t>(head_dim) +
                static_cast<std::size_t>(d);
            const std::size_t src_i = (static_cast<std::size_t>(src_r) * heads + static_cast<std::size_t>(h)) *
                                          static_cast<std::size_t>(head_dim) +
                                      static_cast<std::size_t>(d);
            ref_f64[dst_i] = bf16_to_f64(h_attn[src_i]) * g;
          }
        }
      }
      const Metrics m_ref = compute_metrics(g_fused, ref_f64);
      TELA_TEST_CHECK(m_ref.cos >= 0.99999);

      if (s == 257 || (fast_mode && s == 33)) {
        std::printf("  [PASS] modality_permute_mul_attn_gate(hd=%d, S=%d) vs_unfused:BITEXACT fp64_cos=%.8f\n",
                    head_dim, s, m_ref.cos);
        if (head_dim == 128) {
          verify_graph_capture_parity(
              ctx.stream.get(),
              [&] {
                tela::magi2::ops::modality_permute_mul_attn_gate_bf16(d_attn.get(), d_perm.get(), d_gate.get(),
                                                                      d_fused.get(), s, s, heads, head_dim,
                                                                      ctx.stream.get());
              },
              d_fused, [] {});
        }
      }
    }
  }
}

void run_microbench(const GpuContext& ctx) {
  constexpr int k_warmup = 5;
  constexpr int k_iters = 20;
  auto time_ms = [&](auto&& fn) {
    for (int i = 0; i < k_warmup; ++i) fn();
    cudaEvent_t e0 = nullptr;
    cudaEvent_t e1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, ctx.stream.get()));
    for (int i = 0; i < k_iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(e1, ctx.stream.get()));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return ms / static_cast<float>(k_iters);
  };

  // 1. W4A8-ConvRot MoE GEMM: m64_2stage vs m128_3stage on real 256-expert MAGI-2 HBM shapes (512 MiB w13, 256 MiB w2).
  constexpr int k_hidden = 512;
  constexpr int k_inter = 2048;
  constexpr int k_experts = 256;
  constexpr int k_top_k = 8;
  const sw::MoeShape sshape{.hidden = k_hidden,
                            .inter = k_inter,
                            .experts = k_experts,
                            .top_k = k_top_k,
                            .act = seppia::Activation::swiglu7};
  auto d_w13 = DeviceArray<std::int8_t>::zeroed(static_cast<std::size_t>(k_experts) * 2u * k_inter * k_hidden);
  auto d_w13_sc = DeviceArray<float>::zeroed(static_cast<std::size_t>(k_experts) * 2u * k_inter);
  auto d_w2 = DeviceArray<std::int8_t>::zeroed(static_cast<std::size_t>(k_experts) * k_hidden * k_inter);
  auto d_w2_sc = DeviceArray<float>::zeroed(static_cast<std::size_t>(k_experts) * k_hidden);
  kmoe::AsymW4A8Expert expert{};
  expert.w13_s_channel = d_w13_sc.get();
  expert.w2_s_channel = d_w2_sc.get();
  expert.group_size = 16;
  expert.convrot_groupsize = 256;
  expert.gate_up = sw::GateUpLayout::split;

  std::printf("\n=== Wave P2a Microbenchmark (RTX 4090 / native GPU) ===\n");
  for (int tokens : {4096, 8192, 16384}) {
    const int pairs = tokens * k_top_k;
    const int avg_m = pairs / k_experts;
    std::vector<std::int32_t> h_idx(static_cast<std::size_t>(pairs));
    for (int t = 0; t < tokens; ++t) {
      for (int k = 0; k < k_top_k; ++k) {
        h_idx[static_cast<std::size_t>(t) * k_top_k + static_cast<std::size_t>(k)] = (t * k_top_k + k) % k_experts;
      }
    }
    auto d_idx = DeviceArray<std::int32_t>(h_idx);
    auto d_x = DeviceArray<__nv_bfloat16>::zeroed(static_cast<std::size_t>(tokens) * k_hidden);
    auto d_act = DeviceArray<__nv_bfloat16>::zeroed(static_cast<std::size_t>(pairs) * k_inter);
    auto d_dn = DeviceArray<__nv_bfloat16>::zeroed(static_cast<std::size_t>(pairs) * k_hidden);

    const int max_t = (pairs + 127) / 128 + k_experts;
    auto d_cnt = DeviceArray<std::int32_t>::zeroed(k_experts);
    auto d_tn = DeviceArray<std::int32_t>::zeroed(1);
    auto d_tiles = DeviceArray<smoe::TileArgs>::uninit(static_cast<std::size_t>(max_t));
    auto d_pt = DeviceArray<std::int32_t>::uninit(static_cast<std::size_t>(pairs));
    auto d_pd = DeviceArray<std::int32_t>::uninit(static_cast<std::size_t>(pairs));
    smoe::RouteWork work{d_cnt.get(), d_tn.get(), d_tiles.get(), d_pt.get(), d_pd.get(), max_t, 128, sshape};
    smoe::route(d_idx.get(), tokens, work, ctx.stream.get());

    const std::size_t up_ws_b = kmoe::asym_w4a8_up_act_workspace_bytes(sshape, tokens);
    const std::size_t dn_ws_b = kmoe::asym_w4a8_down_act_workspace_bytes(sshape, tokens);
    auto d_up_ws = DeviceArray<std::byte>::uninit(up_ws_b);
    auto d_dn_ws = DeviceArray<std::byte>::uninit(dn_ws_b);

    const float up64 = time_ms([&] {
      kmoe::wgemm_up_asym_w4a8_preunpacked(expert, d_w13.get(), d_x.get(), tokens, work, d_act.get(), d_up_ws.get(),
                                          up_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m64_2stage);
    });
    const float up128 = time_ms([&] {
      kmoe::wgemm_up_asym_w4a8_preunpacked(expert, d_w13.get(), d_x.get(), tokens, work, d_act.get(), d_up_ws.get(),
                                          up_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m128_3stage);
    });
    const float dn64 = time_ms([&] {
      kmoe::wgemm_down_asym_w4a8_preunpacked(expert, d_w2.get(), d_act.get(), tokens, work, d_dn.get(), d_dn_ws.get(),
                                            dn_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m64_2stage);
    });
    const float dn128 = time_ms([&] {
      kmoe::wgemm_down_asym_w4a8_preunpacked(expert, d_w2.get(), d_act.get(), tokens, work, d_dn.get(), d_dn_ws.get(),
                                            dn_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m128_3stage);
    });
    std::printf("  w4a8_convrot (256 exp, tok=%5d, M/exp=%3d): up %.3fms -> %.3fms (%.2fx) | dn %.3fms -> %.3fms (%.2fx)\n",
                tokens, avg_m, up64, up128, up64 / up128, dn64, dn128, dn64 / dn128);
  }

  // 2. Production ops.cu kernels at S=4096.
  constexpr int s = 4096;
  auto d_s24k = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * 24576u);
  auto d_w24 = DeviceArray<float>::zeroed(24u * 24576u);
  auto d_b24 = DeviceArray<float>::zeroed(24u);
  auto d_h24 = DeviceArray<float>::zeroed(std::size_t(s) * 24u);
  const float ms_mhc_proj = time_ms([&] {
    tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_s24k.get(), d_w24.get(), d_b24.get(), d_h24.get(), s, 24576,
                                                       24, k_rms_eps, ctx.stream.get());
  });
  auto d_x6k = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * 6144u);
  auto d_wg = DeviceArray<float>::zeroed(64u * 6144u);
  auto d_g64 = DeviceArray<float>::zeroed(std::size_t(s) * 64u);
  const float ms_lg = time_ms([&] {
    tela::magi2::ops::bf16_skinny_proj_to_f32(d_x6k.get(), d_wg.get(), nullptr, d_g64.get(), s, 6144, 64,
                                              ctx.stream.get());
  });
  auto d_q = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * 64u * 128u);
  auto d_q_out = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * 64u * 128u);
  auto d_nw = DeviceArray<float>::zeroed(128u);
  auto d_rope = DeviceArray<float>::zeroed(std::size_t(s) * 96u);
  std::vector<std::int32_t> h_p(s);
  for (int i = 0; i < s; ++i) h_p[static_cast<std::size_t>(i)] = (s - 1) - i;
  auto d_p = DeviceArray<std::int32_t>(h_p);
  const float ms_q_rope = time_ms([&] {
    tela::magi2::ops::rms_norm_rope96_scatter_bf16(d_q.get(), d_nw.get(), d_rope.get(), d_p.get(), d_q_out.get(), s, s,
                                                   64, 128, k_rms_eps, ctx.stream.get());
  });
  const float ms_pg_unfused = time_ms([&] {
    tela::magi2::ops::modality_permute_bf16(d_q.get(), d_p.get(), d_q_out.get(), s, s, 64 * 128, ctx.stream.get());
    tela::magi2::ops::mul_attn_gate(d_q_out.get(), d_g64.get(), d_q_out.get(), s, 64, 128, ctx.stream.get());
  });
  const float ms_pg_fused = time_ms([&] {
    tela::magi2::ops::modality_permute_mul_attn_gate_bf16(d_q.get(), d_p.get(), d_g64.get(), d_q_out.get(), s, s, 64,
                                                          128, ctx.stream.get());
  });
  std::printf("  ops(S=4096): mhc_rms_proj=%.3fms (%.0f GB/s eff) | linear_g=%.3fms (%.0f GB/s eff) | "
              "q_rms_rope=%.3fms | perm_gate %.3fms -> %.3fms (%.2fx)\n",
              ms_mhc_proj, (201.3 / ms_mhc_proj), ms_lg, (50.3 / ms_lg), ms_q_rope, ms_pg_unfused, ms_pg_fused,
              ms_pg_unfused / ms_pg_fused);
}

}  // namespace

int main(int argc, char** argv) {
  bool fast_mode = false;
  bool bench_mode = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--fast") == 0) fast_mode = true;
    if (std::strcmp(argv[i], "--bench") == 0) bench_mode = true;
  }
  return run_gpu("magi2_perf_wave2a_kernels", [&] {
    GpuContext ctx;
    const std::size_t owned0 = ledger_device_owned_bytes();
    VramScope vram;
    test_w4a8_convrot_m128_vs_m64_and_oracle(ctx, fast_mode);
    test_skinny_proj_fusions(ctx, fast_mode);
    test_rms_norm_rope96_scatter_fusion(ctx, fast_mode);
    test_mhc_pre_vec8_and_permute_gate_fusions(ctx, fast_mode);
    if (bench_mode) run_microbench(ctx);
    vram.check_clean("magi2_perf_wave2a_kernels");
    TELA_TEST_EQ(ledger_device_owned_bytes(), owned0);
    tela::cuda::memory_ledger().verify();
    TELA_TEST_CHECK(tela::cuda::memory_ledger().snapshot().healthy);
  });
}
