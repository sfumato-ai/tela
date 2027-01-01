#include "common/l0_harness.h"
#include "common/magi2_oracle.h"
#include "core/admission.h"
#include "core/bf16.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "kernels/norm/norm.h"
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

double sigmoid_f64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }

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
      g = to_f64(got[i]);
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

void test_w4a8_convrot_m128_vs_m64_and_oracle(const GpuContext& ctx, bool fast_mode) {
  const tela::gpu::Facts facts = tela::gpu::read(0);
  TELA_TEST_CHECK(facts.cc >= 80);
  const bool want_m128 =
      kmoe::pick_w4a8_tile_path(kmoe::k_w4a8_m128_tile_rows, 1, 1, kmoe::k_w4a8_m128_min_k, facts.cc, facts.smem) ==
      kmoe::W4A8TilePath::m128_3stage;

  constexpr int k_hidden = 512;
  constexpr int k_inter = 2048;
  constexpr int k_experts = 4;
  constexpr int k_top_k = 1;
  const sw::MoeShape sshape{.hidden = k_hidden,
                            .inter = k_inter,
                            .experts = k_experts,
                            .top_k = k_top_k,
                            .act = seppia::Activation::swiglu7};

  TestRng rng(0x57344138ULL);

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
            const double g_val = static_cast<double>(acc_g) * xs * static_cast<double>(sc13_e[n]);
            const double u_val = static_cast<double>(acc_u) * xs * static_cast<double>(sc13_e[k_inter + n]);
            ref_up_sub.push_back(tela::test::magi2::fp64_swiglu7(g_val, u_val));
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

  // ConvRot-256 live rotation parity: m128_3stage == m64_2stage + FP64 convrot256_f64 oracle.
  {
    kmoe::AsymW4A8Expert rot_expert{};
    rot_expert.w13_s_channel = d_w13_sc.get();
    rot_expert.w2_s_channel = d_w2_sc.get();
    rot_expert.group_size = 16;
    rot_expert.convrot_groupsize = 256;
    rot_expert.w13_bits = 4;
    rot_expert.w2_bits = 4;
    rot_expert.gate_up = sw::GateUpLayout::split;

    const int m_e0 = 129;
    const int m_e2 = 65;
    const int tokens = m_e0 + m_e2;
    std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(tokens) * k_hidden);
    for (auto& v : h_x) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal() * 1.2));
    std::vector<std::int32_t> h_idx(static_cast<std::size_t>(tokens));
    for (int t = 0; t < m_e0; ++t) h_idx[static_cast<std::size_t>(t)] = 0;
    for (int t = 0; t < m_e2; ++t) h_idx[static_cast<std::size_t>(m_e0 + t)] = 2;

    auto d_x = DeviceArray<__nv_bfloat16>::guarded(h_x.size(), 4096);
    auto d_idx = DeviceArray<std::int32_t>::guarded(h_idx.size(), 4096);
    d_x.upload(h_x);
    d_idx.upload(h_idx);

    const int tile_rows = 128;
    const int max_t = (tokens + tile_rows - 1) / tile_rows + k_experts;
    auto d_counts = DeviceArray<std::int32_t>::zeroed(k_experts);
    auto d_tiles_n = DeviceArray<std::int32_t>::zeroed(1);
    auto d_tiles = DeviceArray<smoe::TileArgs>::guarded(static_cast<std::size_t>(max_t), 4096);
    auto d_pair_tok = DeviceArray<std::int32_t>::guarded(static_cast<std::size_t>(tokens), 4096);
    auto d_pair_dst = DeviceArray<std::int32_t>::guarded(static_cast<std::size_t>(tokens), 4096);
    smoe::RouteWork work{d_counts.get(), d_tiles_n.get(), d_tiles.get(), d_pair_tok.get(),
                         d_pair_dst.get(), max_t, tile_rows, sshape};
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

    kmoe::wgemm_up_asym_w4a8_preunpacked(rot_expert, d_w13_i8.get(), d_x.get(), tokens, work, d_act_64.get(),
                                        d_up_ws.get(), up_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m64_2stage);
    kmoe::wgemm_down_asym_w4a8_preunpacked(rot_expert, d_w2_i8.get(), d_act_64.get(), tokens, work, d_dn_64.get(),
                                          d_dn_ws.get(), dn_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m64_2stage);
    if (want_m128) {
      kmoe::wgemm_up_asym_w4a8_preunpacked(rot_expert, d_w13_i8.get(), d_x.get(), tokens, work, d_act_128.get(),
                                          d_up_ws.get(), up_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m128_3stage);
      kmoe::wgemm_down_asym_w4a8_preunpacked(rot_expert, d_w2_i8.get(), d_act_128.get(), tokens, work, d_dn_128.get(),
                                            d_dn_ws.get(), dn_ws_b, ctx.stream.get(),
                                            kmoe::W4A8TilePath::m128_3stage);
    }
    ctx.sync();
    d_act_64.check_guards("w4a8_rot_act_64");
    d_dn_64.check_guards("w4a8_rot_dn_64");
    const auto g_act_64 = d_act_64.download();
    const auto g_dn_64 = d_dn_64.download();
    if (want_m128) {
      d_act_128.check_guards("w4a8_rot_act_128");
      d_dn_128.check_guards("w4a8_rot_dn_128");
      const auto g_act_128 = d_act_128.download();
      const auto g_dn_128 = d_dn_128.download();
      TELA_TEST_CHECK(std::memcmp(g_act_64.data(), g_act_128.data(), g_act_64.size() * sizeof(__nv_bfloat16)) == 0);
      TELA_TEST_CHECK(std::memcmp(g_dn_64.data(), g_dn_128.data(), g_dn_64.size() * sizeof(__nv_bfloat16)) == 0);
    }

    // Verify ConvRot-256 activation rotation + i8 GEMM against FP64 convrot256_f64 oracle on sampled rows.
    const auto h_pair_tok = d_pair_tok.download();
    const auto h_pair_dst = d_pair_dst.download();
    std::vector<double> x_f64(h_x.size());
    for (std::size_t i = 0; i < h_x.size(); ++i) x_f64[i] = to_f64(h_x[i]);
    std::vector<double> x_rot_f64(x_f64.size());
    tela::test::magi2::convrot256_f64(x_f64.data(), x_rot_f64.data(), tokens, k_hidden);
    for (int t = 0; t < tokens; ++t) {
      tela::test::magi2::quantize_row_i8_f64(x_rot_f64.data() + static_cast<std::size_t>(t) * k_hidden, k_hidden);
    }
    const std::array<int, 6> sample_pairs = {0, 1, 64, 128, m_e0, tokens - 1};
    std::vector<__nv_bfloat16> got_dn_sub;
    std::vector<double> ref_dn_sub;
    for (int p : sample_pairs) {
      const int tok = h_pair_tok[static_cast<std::size_t>(p)];
      const int dst_r = h_pair_dst[static_cast<std::size_t>(p)];
      const int exp_id = h_idx[static_cast<std::size_t>(tok)];
      const double* x_row = x_rot_f64.data() + static_cast<std::size_t>(tok) * k_hidden;
      const std::int8_t* w13_e = h_w13_i8.data() + static_cast<std::size_t>(exp_id) * up_exp_elems;
      const float* sc13_e = h_w13_sc.data() + static_cast<std::size_t>(exp_id) * up_exp_rows;
      std::vector<double> act_row(static_cast<std::size_t>(k_inter));
      for (int n = 0; n < k_inter; ++n) {
        double g_acc = 0.0;
        double u_acc = 0.0;
        const std::int8_t* wg = w13_e + static_cast<std::size_t>(n) * k_hidden;
        const std::int8_t* wu = w13_e + static_cast<std::size_t>(k_inter + n) * k_hidden;
        for (int k = 0; k < k_hidden; ++k) {
          g_acc += x_row[k] * static_cast<double>(wg[k]);
          u_acc += x_row[k] * static_cast<double>(wu[k]);
        }
        const double av = tela::test::magi2::fp64_swiglu7(g_acc * sc13_e[n], u_acc * sc13_e[k_inter + n]);
        act_row[static_cast<std::size_t>(n)] = to_f64(tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(av)));
      }
      std::vector<double> act_rot(static_cast<std::size_t>(k_inter));
      tela::test::magi2::convrot256_f64(act_row.data(), act_rot.data(), 1, k_inter);
      tela::test::magi2::quantize_row_i8_f64(act_rot.data(), k_inter);
      const std::int8_t* w2_e = h_w2_i8.data() + static_cast<std::size_t>(exp_id) * dn_exp_elems;
      const float* sc2_e = h_w2_sc.data() + static_cast<std::size_t>(exp_id) * k_hidden;
      for (int n = 0; n < k_hidden; ++n) {
        double acc = 0.0;
        const std::int8_t* wn = w2_e + static_cast<std::size_t>(n) * k_inter;
        for (int k = 0; k < k_inter; ++k) acc += act_rot[static_cast<std::size_t>(k)] * static_cast<double>(wn[k]);
        ref_dn_sub.push_back(acc * static_cast<double>(sc2_e[n]));
        got_dn_sub.push_back(g_dn_64[static_cast<std::size_t>(dst_r) * k_hidden + static_cast<std::size_t>(n)]);
      }
    }
    const Metrics m_rot = compute_metrics(got_dn_sub, ref_dn_sub);
    std::printf("  [PASS] w4a8_convrot256 M=%d (e2=%d) m128==m64:BITEXACT | fp64_oracle(max=%.6f cos=%.7f)\n", m_e0,
                m_e2, m_rot.max_abs, m_rot.cos);
    TELA_TEST_CHECK(m_rot.max_abs <= 1e-3);
    TELA_TEST_CHECK(m_rot.cos >= 0.99999);
  }
}

void test_w4a8_convrot_fused_i8_oracle(const GpuContext& ctx, bool fast_mode) {
  // Single-Router Dispatch Law: exercise every W4A8FusedPath enumerator across physical capability profiles & shapes.
  {
    std::array<int, kmoe::k_w4a8_fused_path_count> hits{};
    constexpr std::size_t k_mib = std::size_t{1024} * 1024u;
    for (int cc : {75, 80, 86, 89, 120}) {
      for (std::size_t smem :
           {std::size_t{32768}, kmoe::k_w4a8_fused_dyn_smem_bytes, kmoe::k_w4a8_fused_smem_bytes, std::size_t{101376}}) {
        for (std::size_t l2 :
             {6u * k_mib, kmoe::k_w4a8_fused_min_l2_bytes - 1u, kmoe::k_w4a8_fused_min_l2_bytes, 72u * k_mib}) {
          for (int inter : {0, 128, 256, 2048}) {
            for (bool hoisted : {false, true}) {
              for (bool sym : {false, true}) {
                for (std::uint8_t bits : {std::uint8_t{3}, std::uint8_t{4}}) {
                  for (int gs : {8, 16, 32, 48, 64}) {
                    const kmoe::W4A8FusedPath p =
                        kmoe::pick_w4a8_fused_path(inter, cc, smem, l2, hoisted, sym, bits, gs);
                    const bool ok_base = (cc >= 80 && smem >= kmoe::k_w4a8_fused_smem_bytes &&
                                          l2 >= kmoe::k_w4a8_fused_min_l2_bytes && inter > 0 && (inter % 256) == 0);
                    const bool ok_direct =
                        (!hoisted && !sym && bits == 4 && gs >= 16 && (gs % 16) == 0 && (inter % gs) == 0);
                    const kmoe::W4A8FusedPath want = !ok_base
                                                         ? kmoe::W4A8FusedPath::none
                                                         : (ok_direct ? kmoe::W4A8FusedPath::direct_w4_down
                                                                      : kmoe::W4A8FusedPath::preunpacked);
                    TELA_TEST_CHECK(p == want);
                    ++hits[static_cast<std::size_t>(p)];
                  }
                }
              }
            }
          }
        }
      }
    }
    for (std::size_t i = 0; i < kmoe::k_w4a8_fused_path_count; ++i) TELA_TEST_CHECK(hits[i] > 0);

    // asym_w4a8_fused_act_bytes boundary & overflow guards.
    const sw::MoeShape ok_sh{.hidden = 512, .inter = 2048, .experts = 4, .top_k = 8, .act = seppia::Activation::swiglu7};
    const sw::MoeShape bad_inter{.hidden = 512, .inter = 128, .experts = 4, .top_k = 8, .act = seppia::Activation::swiglu7};
    TELA_TEST_EQ(kmoe::asym_w4a8_fused_act_bytes(ok_sh, 0), std::size_t{0});
    TELA_TEST_EQ(kmoe::asym_w4a8_fused_act_bytes(bad_inter, 16), std::size_t{0});
    TELA_TEST_EQ(kmoe::asym_w4a8_fused_act_bytes(ok_sh, std::numeric_limits<int>::max()), std::size_t{0});
  }

  constexpr int k_hidden = 512;
  constexpr int k_inter = 2048;
  constexpr int k_experts = 4;
  constexpr int k_top_k = 1;
  constexpr int k_group = 16;
  const sw::MoeShape sshape{.hidden = k_hidden,
                            .inter = k_inter,
                            .experts = k_experts,
                            .top_k = k_top_k,
                            .act = seppia::Activation::swiglu7};

  TestRng rng(0x46555345ULL);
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

  const std::size_t w2_total_rows = static_cast<std::size_t>(k_experts) * static_cast<std::size_t>(k_hidden);
  std::vector<std::uint8_t> h_w2_codes(w2_total_rows * (k_inter / 2));
  std::vector<std::uint8_t> h_w2_sr(w2_total_rows * (k_inter / k_group));
  std::vector<float> h_w2_cb(16);
  for (int i = 0; i < 16; ++i) h_w2_cb[static_cast<std::size_t>(i)] = static_cast<float>(i - 8) * 0.125f;
  for (std::size_t i = 0; i < h_w2_codes.size(); ++i) h_w2_codes[i] = static_cast<std::uint8_t>(rng.next() & 0xFFu);
  for (std::size_t i = 0; i < h_w2_sr.size(); ++i) {
    h_w2_sr[i] = static_cast<std::uint8_t>(0x30u + (rng.next() % 24u));
  }
  std::vector<float> h_w2_sc(w2_total_rows);
  for (std::size_t i = 0; i < h_w2_sc.size(); ++i) {
    h_w2_sc[i] = static_cast<float>((0.5 + rng.uniform()) * 2.5e-5);
  }

  auto d_w13_i8 = DeviceArray<std::int8_t>::guarded(h_w13_i8.size(), 4096);
  auto d_w13_sc = DeviceArray<float>::guarded(h_w13_sc.size(), 4096);
  auto d_w2_codes = DeviceArray<std::uint8_t>::guarded(h_w2_codes.size(), 4096);
  auto d_w2_sr = DeviceArray<std::uint8_t>::guarded(h_w2_sr.size(), 4096);
  auto d_w2_cb = DeviceArray<float>::guarded(h_w2_cb.size(), 4096);
  auto d_w2_sc = DeviceArray<float>::guarded(h_w2_sc.size(), 4096);
  auto d_w2_i8 = DeviceArray<std::int8_t>::guarded(w2_total_rows * static_cast<std::size_t>(k_inter), 4096);
  d_w13_i8.upload(h_w13_i8);
  d_w13_sc.upload(h_w13_sc);
  d_w2_codes.upload(h_w2_codes);
  d_w2_sr.upload(h_w2_sr);
  d_w2_cb.upload(h_w2_cb);
  d_w2_sc.upload(h_w2_sc);

  kmoe::AsymW4A8Expert base_expert{};
  base_expert.w13_s_channel = d_w13_sc.get();
  base_expert.w2_codes = d_w2_codes.get();
  base_expert.w2_codebook = d_w2_cb.get();
  base_expert.w2_s_channel = d_w2_sc.get();
  base_expert.w2_s_rel = d_w2_sr.get();
  base_expert.group_size = k_group;
  base_expert.w13_bits = 4;
  base_expert.w2_bits = 4;
  kmoe::unpack_down_asym_w4a8(base_expert, sshape, d_w2_i8.get(), ctx.stream.get());
  ctx.sync();
  const auto h_w2_i8 = d_w2_i8.download();

  const std::vector<int> m_list = fast_mode ? std::vector<int>{0, 1, 65, 129}
                                            : std::vector<int>{0, 1, 17, 63, 64, 65, 95, 127, 128, 129, 257};

  for (int convrot_gs : {256, 0}) {
    for (sw::GateUpLayout layout : {sw::GateUpLayout::split, sw::GateUpLayout::interleaved}) {
      kmoe::AsymW4A8Expert expert = base_expert;
      expert.convrot_groupsize = convrot_gs;
      expert.gate_up = layout;

      for (int m_e0 : m_list) {
        const int m_e2 = (m_e0 == 0) ? 0 : std::min(m_e0, 65);
        const int tokens = m_e0 + m_e2;
        if (tokens == 0) {
          smoe::RouteWork empty_work{};
          empty_work.shape = sshape;
          kmoe::wgemm_up_asym_w4a8_preunpacked_i8(expert, d_w13_i8.get(), nullptr, 0, empty_work, nullptr, 0, nullptr,
                                                  0, ctx.stream.get());
          kmoe::wgemm_down_asym_w4a8_preunpacked_i8(expert, d_w2_i8.get(), nullptr, 0, 0, empty_work, nullptr,
                                                    ctx.stream.get());
          kmoe::wgemm_down_asym_w4a8_direct_i8(expert, nullptr, 0, 0, empty_work, nullptr, ctx.stream.get());
          ctx.sync();
          continue;
        }

        std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(tokens) * k_hidden);
        for (auto& v : h_x) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal() * 1.2));
        std::vector<std::int32_t> h_idx(static_cast<std::size_t>(tokens));
        for (int t = 0; t < m_e0; ++t) h_idx[static_cast<std::size_t>(t)] = 0;
        for (int t = 0; t < m_e2; ++t) h_idx[static_cast<std::size_t>(m_e0 + t)] = 2;

        auto d_x = DeviceArray<__nv_bfloat16>::guarded(h_x.size(), 4096);
        auto d_idx = DeviceArray<std::int32_t>::guarded(h_idx.size(), 4096);
        d_x.upload(h_x);
        d_idx.upload(h_idx);

        const int tile_rows = 128;
        const int max_t = (tokens + tile_rows - 1) / tile_rows + k_experts;
        auto d_counts = DeviceArray<std::int32_t>::zeroed(k_experts);
        auto d_tiles_n = DeviceArray<std::int32_t>::zeroed(1);
        auto d_tiles = DeviceArray<smoe::TileArgs>::guarded(static_cast<std::size_t>(max_t), 4096);
        auto d_pair_tok = DeviceArray<std::int32_t>::guarded(static_cast<std::size_t>(tokens), 4096);
        auto d_pair_dst = DeviceArray<std::int32_t>::guarded(static_cast<std::size_t>(tokens), 4096);
        smoe::RouteWork work{d_counts.get(), d_tiles_n.get(), d_tiles.get(), d_pair_tok.get(),
                             d_pair_dst.get(), max_t, tile_rows, sshape};
        smoe::route(d_idx.get(), tokens, work, ctx.stream.get());

        const std::size_t up_ws_b = kmoe::asym_w4a8_up_act_workspace_bytes(sshape, tokens);
        const std::size_t dn_ws_b = kmoe::asym_w4a8_down_act_workspace_bytes(sshape, tokens);
        const std::size_t fused_b = kmoe::asym_w4a8_fused_act_bytes(sshape, tokens);
        auto d_up_ws = DeviceArray<std::byte>::uninit(std::max<std::size_t>(up_ws_b, 256u));
        auto d_dn_ws = DeviceArray<std::byte>::uninit(std::max<std::size_t>(dn_ws_b, 256u));
        auto d_act_fused = DeviceArray<std::byte>::guarded(fused_b, 4096);
        auto d_act_ref = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(tokens) * k_inter, 4096);
        auto d_dn_ref = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(tokens) * k_hidden, 4096);
        auto d_dn_fused = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(tokens) * k_hidden, 4096);
        auto d_dn_direct = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(tokens) * k_hidden, 4096);
        d_act_fused.poison(0xCD);
        d_act_ref.poison_nan();
        d_dn_ref.poison_nan();
        d_dn_fused.poison_nan();
        d_dn_direct.poison_nan();

        kmoe::wgemm_up_asym_w4a8_preunpacked(expert, d_w13_i8.get(), d_x.get(), tokens, work, d_act_ref.get(),
                                            d_up_ws.get(), up_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m128_3stage);
        kmoe::wgemm_down_asym_w4a8_preunpacked(expert, d_w2_i8.get(), d_act_ref.get(), tokens, work, d_dn_ref.get(),
                                              d_dn_ws.get(), dn_ws_b, ctx.stream.get(),
                                              kmoe::W4A8TilePath::m128_3stage);
        kmoe::wgemm_up_asym_w4a8_preunpacked_i8(expert, d_w13_i8.get(), d_x.get(), tokens, work, d_act_fused.get(),
                                               fused_b, d_up_ws.get(), up_ws_b, ctx.stream.get());
        kmoe::wgemm_down_asym_w4a8_preunpacked_i8(expert, d_w2_i8.get(), d_act_fused.get(), fused_b, tokens, work,
                                                 d_dn_fused.get(), ctx.stream.get());
        kmoe::wgemm_down_asym_w4a8_direct_i8(expert, d_act_fused.get(), fused_b, tokens, work, d_dn_direct.get(),
                                             ctx.stream.get());
        ctx.sync();

        d_act_fused.check_guards("w4a8_fused_act");
        d_dn_fused.check_guards("w4a8_fused_dn");
        d_dn_direct.check_guards("w4a8_direct_dn");
        const auto g_ref = d_dn_ref.download();
        const auto g_fused = d_dn_fused.download();
        const auto g_direct = d_dn_direct.download();

        // On-the-fly W4->I8 direct kernel must be bit-exact with preunpacked fused kernel.
        TELA_TEST_CHECK(std::memcmp(g_fused.data(), g_direct.data(), g_fused.size() * sizeof(__nv_bfloat16)) == 0);

        std::vector<double> ref_as_f64(g_ref.size());
        for (std::size_t i = 0; i < g_ref.size(); ++i) ref_as_f64[i] = to_f64(g_ref[i]);
        const Metrics m_vs_unfused = compute_metrics(g_fused, ref_as_f64);
        TELA_TEST_CHECK(m_vs_unfused.cos >= 0.9999);

        if (layout == sw::GateUpLayout::split && m_e0 == 129) {
          // Exact FP64 group-256 oracle check + CUDA Graph bit-exact replay check.
          const auto h_pair_tok = d_pair_tok.download();
          const auto h_pair_dst = d_pair_dst.download();
          std::vector<double> x_f64(h_x.size());
          for (std::size_t i = 0; i < h_x.size(); ++i) x_f64[i] = to_f64(h_x[i]);
          std::vector<double> x_q_f64(x_f64.size());
          if (convrot_gs == 256) {
            tela::test::magi2::convrot256_f64(x_f64.data(), x_q_f64.data(), tokens, k_hidden);
          } else {
            x_q_f64 = x_f64;
          }
          for (int t = 0; t < tokens; ++t) {
            tela::test::magi2::quantize_row_i8_f64(x_q_f64.data() + static_cast<std::size_t>(t) * k_hidden, k_hidden);
          }
          const std::array<int, 6> sample_pairs = {0, 1, 64, 128, m_e0, tokens - 1};
          std::vector<__nv_bfloat16> got_sub;
          std::vector<double> ref_sub;
          for (int p : sample_pairs) {
            const int tok = h_pair_tok[static_cast<std::size_t>(p)];
            const int dst_r = h_pair_dst[static_cast<std::size_t>(p)];
            const int exp_id = h_idx[static_cast<std::size_t>(tok)];
            const double* x_row = x_q_f64.data() + static_cast<std::size_t>(tok) * k_hidden;
            const std::int8_t* w13_e = h_w13_i8.data() + static_cast<std::size_t>(exp_id) * up_exp_elems;
            const float* sc13_e = h_w13_sc.data() + static_cast<std::size_t>(exp_id) * up_exp_rows;
            std::vector<double> act_row(static_cast<std::size_t>(k_inter));
            for (int n = 0; n < k_inter; ++n) {
              double g_acc = 0.0;
              double u_acc = 0.0;
              const std::int8_t* wg = w13_e + static_cast<std::size_t>(n) * k_hidden;
              const std::int8_t* wu = w13_e + static_cast<std::size_t>(k_inter + n) * k_hidden;
              for (int k = 0; k < k_hidden; ++k) {
                g_acc += x_row[k] * static_cast<double>(wg[k]);
                u_acc += x_row[k] * static_cast<double>(wu[k]);
              }
              const double av = tela::test::magi2::fp64_swiglu7(g_acc * sc13_e[n], u_acc * sc13_e[k_inter + n]);
              act_row[static_cast<std::size_t>(n)] = to_f64(tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(av)));
            }
            std::vector<double> act_rot(static_cast<std::size_t>(k_inter));
            if (convrot_gs == 256) {
              tela::test::magi2::convrot256_f64(act_row.data(), act_rot.data(), 1, k_inter);
            } else {
              act_rot = act_row;
            }
            for (int g = 0; g < k_inter / 256; ++g) {
              tela::test::magi2::quantize_row_i8_f64(act_rot.data() + static_cast<std::size_t>(g) * 256, 256);
            }
            const std::int8_t* w2_e =
                h_w2_i8.data() + static_cast<std::size_t>(exp_id) * static_cast<std::size_t>(k_hidden) * k_inter;
            const float* sc2_e = h_w2_sc.data() + static_cast<std::size_t>(exp_id) * k_hidden;
            for (int n = 0; n < k_hidden; ++n) {
              double acc = 0.0;
              const std::int8_t* wn = w2_e + static_cast<std::size_t>(n) * k_inter;
              for (int k = 0; k < k_inter; ++k) acc += act_rot[static_cast<std::size_t>(k)] * static_cast<double>(wn[k]);
              ref_sub.push_back(acc * static_cast<double>(sc2_e[n]));
              got_sub.push_back(g_fused[static_cast<std::size_t>(dst_r) * k_hidden + static_cast<std::size_t>(n)]);
            }
          }
          const Metrics m_fp64 = compute_metrics(got_sub, ref_sub);
          TELA_TEST_CHECK(m_fp64.max_abs <= 1e-3);
          TELA_TEST_CHECK(m_fp64.cos >= 0.99999);

          // CUDA Graph capture determinism proof (bit-exact across replays).
          cudaStream_t s = ctx.stream.get();
          cudaGraph_t graph = nullptr;
          cudaGraphExec_t exec = nullptr;
          CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
          kmoe::wgemm_up_asym_w4a8_preunpacked_i8(expert, d_w13_i8.get(), d_x.get(), tokens, work, d_act_fused.get(),
                                                 fused_b, d_up_ws.get(), up_ws_b, s);
          kmoe::wgemm_down_asym_w4a8_direct_i8(expert, d_act_fused.get(), fused_b, tokens, work, d_dn_direct.get(), s);
          CUDA_CHECK(cudaStreamEndCapture(s, &graph));
          CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
          CUDA_CHECK(cudaGraphDestroy(graph));

          d_act_fused.poison(0xAB);
          d_dn_direct.poison_nan();
          CUDA_CHECK(cudaGraphLaunch(exec, s));
          ctx.sync();
          const auto g_rep1 = d_dn_direct.download();

          d_act_fused.poison(0xEF);
          d_dn_direct.poison_nan();
          CUDA_CHECK(cudaGraphLaunch(exec, s));
          ctx.sync();
          const auto g_rep2 = d_dn_direct.download();
          CUDA_CHECK(cudaGraphExecDestroy(exec));

          TELA_TEST_CHECK(std::memcmp(g_rep1.data(), g_fused.data(), g_fused.size() * sizeof(__nv_bfloat16)) == 0);
          TELA_TEST_CHECK(std::memcmp(g_rep1.data(), g_rep2.data(), g_fused.size() * sizeof(__nv_bfloat16)) == 0);
          std::printf("  [PASS] w4a8_fused_i8 rot=%3d layout=%d M=%3d direct==preunpacked==graph:BITEXACT | "
                      "vs_unfused(cos=%.7f) fp64(max=%.6f cos=%.7f)\n",
                      convrot_gs, int(layout), m_e0, m_vs_unfused.cos, m_fp64.max_abs, m_fp64.cos);
        }
      }
    }
  }

  // Exercise all 4 direct-W4 template instantiations (<codebook_per_expert, group_size==16>) against FP64 oracle.
  {
    const int tokens = 130;
    std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(tokens) * k_hidden);
    for (auto& v : h_x) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal() * 1.1));
    std::vector<std::int32_t> h_idx(static_cast<std::size_t>(tokens));
    for (int t = 0; t < tokens; ++t) h_idx[static_cast<std::size_t>(t)] = t % k_experts;
    auto d_x = DeviceArray<__nv_bfloat16>::guarded(h_x.size(), 4096);
    auto d_idx = DeviceArray<std::int32_t>::guarded(h_idx.size(), 4096);
    d_x.upload(h_x);
    d_idx.upload(h_idx);

    const int tile_rows = 128;
    const int max_t = (tokens + tile_rows - 1) / tile_rows + k_experts;
    auto d_counts = DeviceArray<std::int32_t>::zeroed(k_experts);
    auto d_tiles_n = DeviceArray<std::int32_t>::zeroed(1);
    auto d_tiles = DeviceArray<smoe::TileArgs>::guarded(static_cast<std::size_t>(max_t), 4096);
    auto d_pair_tok = DeviceArray<std::int32_t>::guarded(static_cast<std::size_t>(tokens), 4096);
    auto d_pair_dst = DeviceArray<std::int32_t>::guarded(static_cast<std::size_t>(tokens), 4096);
    smoe::RouteWork work{d_counts.get(), d_tiles_n.get(), d_tiles.get(), d_pair_tok.get(),
                         d_pair_dst.get(), max_t, tile_rows, sshape};
    smoe::route(d_idx.get(), tokens, work, ctx.stream.get());

    const std::size_t up_ws_b = kmoe::asym_w4a8_up_act_workspace_bytes(sshape, tokens);
    const std::size_t fused_b = kmoe::asym_w4a8_fused_act_bytes(sshape, tokens);
    auto d_up_ws = DeviceArray<std::byte>::uninit(std::max<std::size_t>(up_ws_b, 256u));
    auto d_act_fused = DeviceArray<std::byte>::guarded(fused_b, 4096);
    auto d_dn_pre = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(tokens) * k_hidden, 4096);
    auto d_dn_dir = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(tokens) * k_hidden, 4096);

    kmoe::AsymW4A8Expert up_exp = base_expert;
    up_exp.convrot_groupsize = 256;
    up_exp.gate_up = sw::GateUpLayout::split;
    kmoe::wgemm_up_asym_w4a8_preunpacked_i8(up_exp, d_w13_i8.get(), d_x.get(), tokens, work, d_act_fused.get(),
                                           fused_b, d_up_ws.get(), up_ws_b, ctx.stream.get());
    ctx.sync();

    const auto h_pair_tok = d_pair_tok.download();
    const auto h_pair_dst = d_pair_dst.download();
    std::vector<double> x_f64(h_x.size());
    for (std::size_t i = 0; i < h_x.size(); ++i) x_f64[i] = to_f64(h_x[i]);
    std::vector<double> x_q_f64(x_f64.size());
    tela::test::magi2::convrot256_f64(x_f64.data(), x_q_f64.data(), tokens, k_hidden);
    for (int t = 0; t < tokens; ++t) {
      tela::test::magi2::quantize_row_i8_f64(x_q_f64.data() + static_cast<std::size_t>(t) * k_hidden, k_hidden);
    }

    const std::array<int, 4> sample_pairs = {0, 33, 66, tokens - 1};
    std::vector<std::vector<double>> sample_act_rot(sample_pairs.size(), std::vector<double>(k_inter));
    for (std::size_t si = 0; si < sample_pairs.size(); ++si) {
      const int tok = h_pair_tok[static_cast<std::size_t>(sample_pairs[si])];
      const int exp_id = h_idx[static_cast<std::size_t>(tok)];
      const double* x_row = x_q_f64.data() + static_cast<std::size_t>(tok) * k_hidden;
      const std::int8_t* w13_e = h_w13_i8.data() + static_cast<std::size_t>(exp_id) * up_exp_elems;
      const float* sc13_e = h_w13_sc.data() + static_cast<std::size_t>(exp_id) * up_exp_rows;
      std::vector<double> act_row(static_cast<std::size_t>(k_inter));
      for (int n = 0; n < k_inter; ++n) {
        double g_acc = 0.0;
        double u_acc = 0.0;
        const std::int8_t* wg = w13_e + static_cast<std::size_t>(n) * k_hidden;
        const std::int8_t* wu = w13_e + static_cast<std::size_t>(k_inter + n) * k_hidden;
        for (int k = 0; k < k_hidden; ++k) {
          g_acc += x_row[k] * static_cast<double>(wg[k]);
          u_acc += x_row[k] * static_cast<double>(wu[k]);
        }
        const double av = tela::test::magi2::fp64_swiglu7(g_acc * sc13_e[n], u_acc * sc13_e[k_inter + n]);
        act_row[static_cast<std::size_t>(n)] = to_f64(tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(av)));
      }
      tela::test::magi2::convrot256_f64(act_row.data(), sample_act_rot[si].data(), 1, k_inter);
      for (int g = 0; g < k_inter / 256; ++g) {
        tela::test::magi2::quantize_row_i8_f64(sample_act_rot[si].data() + static_cast<std::size_t>(g) * 256, 256);
      }
    }

    for (bool per_expert : {false, true}) {
      for (int gs : {16, 32}) {
        std::vector<float> h_cb_var(per_expert ? static_cast<std::size_t>(k_experts) * 16u : 16u);
        for (std::size_t e = 0; e < (per_expert ? static_cast<std::size_t>(k_experts) : 1u); ++e) {
          const float scale_e = 0.10f + 0.03f * static_cast<float>(e);
          const float bias_e = 0.04f * static_cast<float>(e);
          for (int i = 0; i < 16; ++i) {
            h_cb_var[e * 16u + static_cast<std::size_t>(i)] = static_cast<float>(i - 8) * scale_e + bias_e;
          }
        }
        std::vector<std::uint8_t> h_sr_var(w2_total_rows * static_cast<std::size_t>(k_inter / gs));
        for (std::size_t i = 0; i < h_sr_var.size(); ++i) {
          h_sr_var[i] = static_cast<std::uint8_t>(0x30u + (rng.next() % 24u));
        }
        auto d_cb_var = DeviceArray<float>::guarded(h_cb_var.size(), 4096);
        auto d_sr_var = DeviceArray<std::uint8_t>::guarded(h_sr_var.size(), 4096);
        d_cb_var.upload(h_cb_var);
        d_sr_var.upload(h_sr_var);

        kmoe::AsymW4A8Expert var_exp = up_exp;
        var_exp.codebook_per_expert = per_expert;
        var_exp.group_size = gs;
        var_exp.w2_codebook = d_cb_var.get();
        var_exp.w2_s_rel = d_sr_var.get();

        kmoe::unpack_down_asym_w4a8(var_exp, sshape, d_w2_i8.get(), ctx.stream.get());
        d_dn_pre.poison_nan();
        d_dn_dir.poison_nan();
        kmoe::wgemm_down_asym_w4a8_preunpacked_i8(var_exp, d_w2_i8.get(), d_act_fused.get(), fused_b, tokens, work,
                                                 d_dn_pre.get(), ctx.stream.get());
        kmoe::wgemm_down_asym_w4a8_direct_i8(var_exp, d_act_fused.get(), fused_b, tokens, work, d_dn_dir.get(),
                                             ctx.stream.get());
        ctx.sync();
        d_dn_pre.check_guards("w4a8_var_pre");
        d_dn_dir.check_guards("w4a8_var_dir");
        const auto g_pre = d_dn_pre.download();
        const auto g_dir = d_dn_dir.download();
        const auto h_w2_var = d_w2_i8.download();
        TELA_TEST_CHECK(std::memcmp(g_pre.data(), g_dir.data(), g_pre.size() * sizeof(__nv_bfloat16)) == 0);

        std::vector<__nv_bfloat16> got_sub;
        std::vector<double> ref_sub;
        for (std::size_t si = 0; si < sample_pairs.size(); ++si) {
          const int p = sample_pairs[si];
          const int tok = h_pair_tok[static_cast<std::size_t>(p)];
          const int dst_r = h_pair_dst[static_cast<std::size_t>(p)];
          const int exp_id = h_idx[static_cast<std::size_t>(tok)];
          const std::int8_t* w2_e =
              h_w2_var.data() + static_cast<std::size_t>(exp_id) * static_cast<std::size_t>(k_hidden) * k_inter;
          const float* sc2_e = h_w2_sc.data() + static_cast<std::size_t>(exp_id) * k_hidden;
          for (int n = 0; n < k_hidden; ++n) {
            double acc = 0.0;
            const std::int8_t* wn = w2_e + static_cast<std::size_t>(n) * k_inter;
            for (int k = 0; k < k_inter; ++k) acc += sample_act_rot[si][static_cast<std::size_t>(k)] * double(wn[k]);
            ref_sub.push_back(acc * static_cast<double>(sc2_e[n]));
            got_sub.push_back(g_dir[static_cast<std::size_t>(dst_r) * k_hidden + static_cast<std::size_t>(n)]);
          }
        }
        const Metrics m_var = compute_metrics(got_sub, ref_sub);
        TELA_TEST_CHECK(m_var.max_abs <= 1e-3 && m_var.cos >= 0.99999);
        std::printf("  [PASS] w4a8_direct_w4 variant per_expert=%d gs=%2d direct==pre:BITEXACT | fp64(max=%.6f cos=%.7f)\n",
                    int(per_expert), gs, m_var.max_abs, m_var.cos);
      }
    }
  }

  // Wide-dynamic-range outlier row proof: group-256 fused INT8 strictly beats per-row-2048 unfused INT8 vs unquantized FP64.
  {
    const int tokens = 16;
    std::vector<float> h_w13_sc_out(h_w13_sc.size());
    for (int e = 0; e < k_experts; ++e) {
      for (int n = 0; n < k_inter; ++n) {
        const std::size_t base = static_cast<std::size_t>(e) * up_exp_rows;
        h_w13_sc_out[base + static_cast<std::size_t>(n)] = 1.5e-3f;
        h_w13_sc_out[base + static_cast<std::size_t>(k_inter + n)] = (n < 256) ? 1.5e-3f : 7.5e-6f;
      }
    }
    std::vector<std::uint8_t> h_w2_sr_out(w2_total_rows * (k_inter / k_group), 0x38u);
    for (std::size_t r = 0; r < w2_total_rows; ++r) {
      for (int g = 0; g < 256 / k_group; ++g) {
        h_w2_sr_out[r * (k_inter / k_group) + static_cast<std::size_t>(g)] = 0x00u;
      }
    }
    auto d_w13_sc_out = DeviceArray<float>::guarded(h_w13_sc_out.size(), 4096);
    auto d_w2_sr_out = DeviceArray<std::uint8_t>::guarded(h_w2_sr_out.size(), 4096);
    d_w13_sc_out.upload(h_w13_sc_out);
    d_w2_sr_out.upload(h_w2_sr_out);

    kmoe::AsymW4A8Expert out_exp = base_expert;
    out_exp.w13_s_channel = d_w13_sc_out.get();
    out_exp.w2_s_rel = d_w2_sr_out.get();
    out_exp.convrot_groupsize = 256;
    out_exp.gate_up = sw::GateUpLayout::split;
    kmoe::unpack_down_asym_w4a8(out_exp, sshape, d_w2_i8.get(), ctx.stream.get());
    ctx.sync();
    const auto h_w2_out = d_w2_i8.download();

    std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(tokens) * k_hidden);
    for (auto& v : h_x) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal() * 0.6));
    std::vector<std::int32_t> h_idx(static_cast<std::size_t>(tokens), 0);
    auto d_x = DeviceArray<__nv_bfloat16>::guarded(h_x.size(), 4096);
    auto d_idx = DeviceArray<std::int32_t>::guarded(h_idx.size(), 4096);
    d_x.upload(h_x);
    d_idx.upload(h_idx);

    const int max_t = (tokens + 127) / 128 + k_experts;
    auto d_cnt = DeviceArray<std::int32_t>::zeroed(k_experts);
    auto d_tn = DeviceArray<std::int32_t>::zeroed(1);
    auto d_tiles = DeviceArray<smoe::TileArgs>::guarded(static_cast<std::size_t>(max_t), 4096);
    auto d_pt = DeviceArray<std::int32_t>::guarded(static_cast<std::size_t>(tokens), 4096);
    auto d_pd = DeviceArray<std::int32_t>::guarded(static_cast<std::size_t>(tokens), 4096);
    smoe::RouteWork work{d_cnt.get(), d_tn.get(), d_tiles.get(), d_pt.get(), d_pd.get(), max_t, 128, sshape};
    smoe::route(d_idx.get(), tokens, work, ctx.stream.get());

    const std::size_t up_ws_b = kmoe::asym_w4a8_up_act_workspace_bytes(sshape, tokens);
    const std::size_t dn_ws_b = kmoe::asym_w4a8_down_act_workspace_bytes(sshape, tokens);
    const std::size_t fused_b = kmoe::asym_w4a8_fused_act_bytes(sshape, tokens);
    auto d_up_ws = DeviceArray<std::byte>::uninit(std::max<std::size_t>(up_ws_b, 256u));
    auto d_dn_ws = DeviceArray<std::byte>::uninit(std::max<std::size_t>(dn_ws_b, 256u));
    auto d_act_bf16 = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(tokens) * k_inter, 4096);
    auto d_act_fused = DeviceArray<std::byte>::guarded(fused_b, 4096);
    auto d_dn_unfused = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(tokens) * k_hidden, 4096);
    auto d_dn_fused = DeviceArray<__nv_bfloat16>::guarded(static_cast<std::size_t>(tokens) * k_hidden, 4096);

    kmoe::wgemm_up_asym_w4a8_preunpacked(out_exp, d_w13_i8.get(), d_x.get(), tokens, work, d_act_bf16.get(),
                                        d_up_ws.get(), up_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m128_3stage);
    kmoe::wgemm_down_asym_w4a8_preunpacked(out_exp, d_w2_i8.get(), d_act_bf16.get(), tokens, work, d_dn_unfused.get(),
                                          d_dn_ws.get(), dn_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m128_3stage);
    kmoe::wgemm_up_asym_w4a8_preunpacked_i8(out_exp, d_w13_i8.get(), d_x.get(), tokens, work, d_act_fused.get(),
                                           fused_b, d_up_ws.get(), up_ws_b, ctx.stream.get());
    kmoe::wgemm_down_asym_w4a8_direct_i8(out_exp, d_act_fused.get(), fused_b, tokens, work, d_dn_fused.get(),
                                         ctx.stream.get());
    ctx.sync();

    const auto g_unfused = d_dn_unfused.download();
    const auto g_fused = d_dn_fused.download();
    const auto h_pair_tok = d_pt.download();
    const auto h_pair_dst = d_pd.download();

    std::vector<double> x_f64(h_x.size());
    for (std::size_t i = 0; i < h_x.size(); ++i) x_f64[i] = to_f64(h_x[i]);
    std::vector<double> x_q_f64(x_f64.size());
    tela::test::magi2::convrot256_f64(x_f64.data(), x_q_f64.data(), tokens, k_hidden);
    for (int t = 0; t < tokens; ++t) {
      tela::test::magi2::quantize_row_i8_f64(x_q_f64.data() + static_cast<std::size_t>(t) * k_hidden, k_hidden);
    }

    // Unquantized FP64 reference (no intermediate INT8 quantization of SwiGLU7 activation).
    std::vector<double> ref_unquant(static_cast<std::size_t>(tokens) * k_hidden, 0.0);
    for (int p = 0; p < tokens; ++p) {
      const int tok = h_pair_tok[static_cast<std::size_t>(p)];
      const int dst_r = h_pair_dst[static_cast<std::size_t>(p)];
      const double* x_row = x_q_f64.data() + static_cast<std::size_t>(tok) * k_hidden;
      std::vector<double> act_row(static_cast<std::size_t>(k_inter));
      for (int n = 0; n < k_inter; ++n) {
        double g_acc = 0.0;
        double u_acc = 0.0;
        const std::int8_t* wg = h_w13_i8.data() + static_cast<std::size_t>(n) * k_hidden;
        const std::int8_t* wu = h_w13_i8.data() + static_cast<std::size_t>(k_inter + n) * k_hidden;
        for (int k = 0; k < k_hidden; ++k) {
          g_acc += x_row[k] * static_cast<double>(wg[k]);
          u_acc += x_row[k] * static_cast<double>(wu[k]);
        }
        act_row[static_cast<std::size_t>(n)] =
            tela::test::magi2::fp64_swiglu7(g_acc * h_w13_sc_out[n], u_acc * h_w13_sc_out[k_inter + n]);
      }
      std::vector<double> act_rot(static_cast<std::size_t>(k_inter));
      tela::test::magi2::convrot256_f64(act_row.data(), act_rot.data(), 1, k_inter);
      for (int n = 0; n < k_hidden; ++n) {
        double acc = 0.0;
        const std::int8_t* wn = h_w2_out.data() + static_cast<std::size_t>(n) * k_inter;
        for (int k = 0; k < k_inter; ++k) acc += act_rot[static_cast<std::size_t>(k)] * static_cast<double>(wn[k]);
        ref_unquant[static_cast<std::size_t>(dst_r) * k_hidden + static_cast<std::size_t>(n)] =
            acc * static_cast<double>(h_w2_sc[static_cast<std::size_t>(n)]);
      }
    }

    const Metrics m_fused = compute_metrics(g_fused, ref_unquant);
    const Metrics m_unfused = compute_metrics(g_unfused, ref_unquant);
    TELA_TEST_CHECK(m_fused.rel_l2 < m_unfused.rel_l2);
    TELA_TEST_CHECK(m_fused.max_abs < m_unfused.max_abs);
    TELA_TEST_CHECK(m_fused.cos > m_unfused.cos);
    std::printf("  [PASS] w4a8_fused_i8 outlier accuracy: g256(rel=%.5f cos=%.6f) strictly beats "
                "row2048(rel=%.5f cos=%.6f)\n",
                m_fused.rel_l2, m_fused.cos, m_unfused.rel_l2, m_unfused.cos);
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
            const double v = to_f64(xr[k]);
            sum_sq += v * v;
          }
          inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(tc.k) + static_cast<double>(k_rms_eps));
        }
        for (int n = 0; n < tc.n; ++n) {
          const float* wr = h_w.data() + static_cast<std::size_t>(n) * static_cast<std::size_t>(tc.k);
          double dot = 0.0;
          for (int k = 0; k < tc.k; ++k) {
            dot += (to_f64(xr[k]) * inv_rms) * static_cast<double>(wr[k]);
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
    const int kv_heads = std::max(1, tc.heads / 4);
    const int total_heads = tc.heads + 2 * kv_heads;
    for (int s : seq_lens) {
      if (s == 0) {
        tela::magi2::ops::qkv_rope96_bf16(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                       nullptr, 0, 1, tc.heads, kv_heads, tc.head_dim, k_rms_eps,
                                                       ctx.stream.get());
        ctx.sync();
        continue;
      }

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
      ctx.sync();

      const std::size_t q_elems = static_cast<std::size_t>(s) * static_cast<std::size_t>(tc.heads) *
                                  static_cast<std::size_t>(tc.head_dim);
      const std::size_t kv_elems = static_cast<std::size_t>(s) * static_cast<std::size_t>(kv_heads) *
                                   static_cast<std::size_t>(tc.head_dim);
      const std::size_t qkv_elems = static_cast<std::size_t>(s) * static_cast<std::size_t>(total_heads) *
                                    static_cast<std::size_t>(tc.head_dim);
      std::vector<__nv_bfloat16> h_qkv(qkv_elems);
      for (auto& v : h_qkv) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal() * 1.5));
      std::vector<float> h_qnw(static_cast<std::size_t>(tc.head_dim), 1.0f);
      std::vector<float> h_knw(static_cast<std::size_t>(tc.head_dim), 1.0f);
      if (tc.has_weight) {
        for (float& v : h_qnw) v = static_cast<float>(0.5 + rng.uniform());
        for (float& v : h_knw) v = static_cast<float>(0.5 + rng.uniform());
      }
      std::vector<std::int32_t> h_perm(static_cast<std::size_t>(s));
      for (int i = 0; i < s; ++i) h_perm[static_cast<std::size_t>(i)] = (s - 1) - i;

      const auto h_rope = d_rope.download();
      std::vector<double> q_ref_f64(q_elems, 0.0);
      std::vector<double> k_ref_f64(kv_elems, 0.0);
      std::vector<__nv_bfloat16> v_ref(kv_elems);
      for (int r = 0; r < s; ++r) {
        const int dst_r = h_perm[static_cast<std::size_t>(r)];
        const float* rr = h_rope.data() + static_cast<std::size_t>(dst_r) * 96u;
        for (int h = 0; h < total_heads; ++h) {
          const std::size_t src_base =
              (static_cast<std::size_t>(r) * static_cast<std::size_t>(total_heads) + static_cast<std::size_t>(h)) *
              static_cast<std::size_t>(tc.head_dim);
          if (h >= tc.heads + kv_heads) {
            const int vh = h - tc.heads - kv_heads;
            const std::size_t dst_base =
                (static_cast<std::size_t>(dst_r) * static_cast<std::size_t>(kv_heads) + static_cast<std::size_t>(vh)) *
                static_cast<std::size_t>(tc.head_dim);
            std::memcpy(v_ref.data() + dst_base, h_qkv.data() + src_base,
                        static_cast<std::size_t>(tc.head_dim) * sizeof(__nv_bfloat16));
            continue;
          }
          const bool is_q = (h < tc.heads);
          const int oh = is_q ? h : (h - tc.heads);
          const int out_heads = is_q ? tc.heads : kv_heads;
          const std::vector<float>& nw = is_q ? h_qnw : h_knw;
          std::vector<double>& ref_f64 = is_q ? q_ref_f64 : k_ref_f64;
          const std::size_t dst_base =
              (static_cast<std::size_t>(dst_r) * static_cast<std::size_t>(out_heads) + static_cast<std::size_t>(oh)) *
              static_cast<std::size_t>(tc.head_dim);
          double sum_sq = 0.0;
          for (int d = 0; d < tc.head_dim; ++d) {
            const double v = to_f64(h_qkv[src_base + static_cast<std::size_t>(d)]);
            sum_sq += v * v;
          }
          const double inv = 1.0 / std::sqrt(sum_sq / static_cast<double>(tc.head_dim) + static_cast<double>(k_rms_eps));
          auto normed = [&](int d) {
            const double w = tc.has_weight ? static_cast<double>(nw[static_cast<std::size_t>(d)]) : 1.0;
            return to_f64(h_qkv[src_base + static_cast<std::size_t>(d)]) * inv * w;
          };
          for (int lane = 0; lane < 48; ++lane) {
            const double x1 = normed(lane);
            const double x2 = normed(48 + lane);
            const double si = static_cast<double>(rr[lane]);
            const double c = static_cast<double>(rr[48 + lane]);
            ref_f64[dst_base + static_cast<std::size_t>(lane)] = x1 * c - x2 * si;
            ref_f64[dst_base + static_cast<std::size_t>(48 + lane)] = x2 * c + x1 * si;
          }
          for (int d = 96; d < tc.head_dim; ++d) {
            ref_f64[dst_base + static_cast<std::size_t>(d)] = normed(d);
          }
        }
      }

      auto d_qkv = DeviceArray<__nv_bfloat16>::guarded(qkv_elems, 4096);
      auto d_qnw = DeviceArray<float>::guarded(h_qnw.size(), 4096);
      auto d_knw = DeviceArray<float>::guarded(h_knw.size(), 4096);
      auto d_perm = DeviceArray<std::int32_t>::guarded(h_perm.size(), 4096);
      auto d_q_out = DeviceArray<__nv_bfloat16>::guarded(q_elems, 4096);
      auto d_k_out = DeviceArray<__nv_bfloat16>::guarded(kv_elems, 4096);
      auto d_v_out = DeviceArray<__nv_bfloat16>::guarded(kv_elems, 4096);
      d_qkv.upload(h_qkv);
      d_qnw.upload(h_qnw);
      d_knw.upload(h_knw);
      d_perm.upload(h_perm);
      d_q_out.poison_nan(ctx.stream.get());
      d_k_out.poison_nan(ctx.stream.get());
      d_v_out.poison_nan(ctx.stream.get());

      tela::magi2::ops::qkv_rope96_bf16(
          d_qkv.get(), tc.has_weight ? d_qnw.get() : nullptr, tc.has_weight ? d_knw.get() : nullptr, d_rope.get(),
          d_perm.get(), d_q_out.get(), d_k_out.get(), d_v_out.get(), s, s, tc.heads, kv_heads, tc.head_dim, k_rms_eps,
          ctx.stream.get());
      ctx.sync();
      d_q_out.check_guards(tc.name);
      d_k_out.check_guards(tc.name);
      d_v_out.check_guards(tc.name);

      const auto g_q = d_q_out.download();
      const auto g_k = d_k_out.download();
      const auto g_v = d_v_out.download();
      const Metrics m_raw = compute_metrics(g_q, q_ref_f64);
      const Metrics mk_raw = compute_metrics(g_k, k_ref_f64);
      std::vector<double> ref_bf16_f64(q_ref_f64.size());
      for (std::size_t i = 0; i < q_ref_f64.size(); ++i) {
        ref_bf16_f64[i] = to_f64(tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(q_ref_f64[i])));
      }
      const Metrics m = compute_metrics(g_q, ref_bf16_f64);
      TELA_TEST_CHECK(m_raw.rel_l2 <= 2.5e-3 && mk_raw.rel_l2 <= 2.5e-3);
      TELA_TEST_CHECK(m_raw.cos >= 0.99999 && mk_raw.cos >= 0.99999);
      TELA_TEST_CHECK(m.rel_l2 <= 5e-4);
      TELA_TEST_CHECK(m.cos >= 0.99999);
      TELA_TEST_CHECK(std::memcmp(g_v.data(), v_ref.data(), kv_elems * sizeof(__nv_bfloat16)) == 0);

      if (s == 65 || (fast_mode && s == 33)) {
        std::printf("  [PASS] %-28s S=%3d rel_l2=%.7f (fp64=%.6f) cos=%.8f\n", tc.name, s, m.rel_l2, m_raw.rel_l2,
                    m.cos);
        verify_graph_capture_parity(
            ctx.stream.get(),
            [&] {
              tela::magi2::ops::qkv_rope96_bf16(
                  d_qkv.get(), tc.has_weight ? d_qnw.get() : nullptr, tc.has_weight ? d_knw.get() : nullptr,
                  d_rope.get(), d_perm.get(), d_q_out.get(), d_k_out.get(), d_v_out.get(), s, s, tc.heads, kv_heads,
                  tc.head_dim, k_rms_eps, ctx.stream.get());
            },
            d_q_out, [] {});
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
      for (__nv_bfloat16 v : g_hp) TELA_TEST_CHECK(std::isfinite(to_f64(v)));
      for (__nv_bfloat16 v : g_hr) TELA_TEST_CHECK(std::isfinite(to_f64(v)));
      std::vector<double> off_f64(inp_elems);
      for (std::size_t i = 0; i < inp_elems; ++i) off_f64[i] = to_f64(g_off[i + 1u]);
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

  // 2. permute_gate_bf16 vs unfused modality_permute_bf16 + mul_attn_gate.
  for (int head_dim : {128, 67}) {
    constexpr int heads = 8;
    for (int s : seq_lens) {
      if (s == 0) {
        tela::magi2::ops::permute_gate_bf16(nullptr, nullptr, nullptr, nullptr, 0, 1, heads, head_dim,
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
      tela::magi2::ops::permute_gate_bf16(d_attn.get(), d_perm.get(), d_gate.get(), d_fused.get(), s,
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
            ref_f64[dst_i] = to_f64(h_attn[src_i]) * g;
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
                tela::magi2::ops::permute_gate_bf16(d_attn.get(), d_perm.get(), d_gate.get(),
                                                                      d_fused.get(), s, s, heads, head_dim,
                                                                      ctx.stream.get());
              },
              d_fused, [] {});
        }
      }
    }
  }
}

void test_ops_negative_guards(const GpuContext& ctx) {
  auto d_bf16 = DeviceArray<__nv_bfloat16>::zeroed(4096);
  auto d_bf16_b = DeviceArray<__nv_bfloat16>::zeroed(4096);
  auto d_f32 = DeviceArray<float>::zeroed(4096);
  auto d_f32_b = DeviceArray<float>::zeroed(4096);
  auto d_perm = DeviceArray<std::int32_t>::zeroed(64);
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  auto require_throws = [](auto&& fn, const char* what) {
    TELA_TEST_CHECK(!::check::error_of(fn).empty());
    (void)what;
  };

  // rms_norm_skinny_proj_bf16_to_f32 guards.
  require_throws(
      [&] {
        tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_bf16.get(), d_f32.get(), nullptr, d_f32_b.get(), 4, 64, 16,
                                                           0.0f, ctx.stream.get());
      },
      "rms_skinny eps=0");
  require_throws(
      [&] {
        tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_bf16.get(), d_f32.get(), nullptr, d_f32_b.get(), 4, 64, 16,
                                                           nan_f, ctx.stream.get());
      },
      "rms_skinny eps=NaN");
  require_throws(
      [&] {
        tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_bf16.get(), d_f32.get(), nullptr, d_f32.get(), 4, 64, 16,
                                                           k_rms_eps, ctx.stream.get());
      },
      "rms_skinny out overlaps w");
  require_throws(
      [&] {
        tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_bf16.get(), d_f32.get(), nullptr, d_f32_b.get(), 4, 0, 16,
                                                           k_rms_eps, ctx.stream.get());
      },
      "rms_skinny k=0");

  // bf16_skinny_proj_to_f32 guards.
  require_throws(
      [&] {
        tela::magi2::ops::bf16_skinny_proj_to_f32(nullptr, d_f32.get(), nullptr, d_f32_b.get(), 4, 64, 16,
                                                  ctx.stream.get());
      },
      "bf16_skinny null x");
  require_throws(
      [&] {
        tela::magi2::ops::bf16_skinny_proj_to_f32(d_bf16.get(), d_f32.get(), d_f32_b.get(), d_f32_b.get(), 4, 64, 16,
                                                  ctx.stream.get());
      },
      "bf16_skinny out overlaps bias");
  require_throws(
      [&] {
        tela::magi2::ops::bf16_skinny_proj_to_f32(d_bf16.get(), d_f32.get(), nullptr, d_f32_b.get(), 4, 64, 0,
                                                  ctx.stream.get());
      },
      "bf16_skinny n=0");

  // qkv_rope96_bf16 guards.
  auto d_bf16_c = DeviceArray<__nv_bfloat16>::zeroed(4096);
  auto d_bf16_d = DeviceArray<__nv_bfloat16>::zeroed(4096);
  require_throws(
      [&] {
        tela::magi2::ops::qkv_rope96_bf16(d_bf16.get(), d_f32.get(), d_f32.get(), d_f32_b.get(),
                                                       d_perm.get(), d_bf16_b.get(), d_bf16_c.get(), d_bf16_d.get(), 4,
                                                       4, 2, 1, 64, k_rms_eps, ctx.stream.get());
      },
      "rope96 head_dim<96");
  require_throws(
      [&] {
        tela::magi2::ops::qkv_rope96_bf16(d_bf16.get(), d_f32.get(), d_f32.get(), d_f32_b.get(), nullptr,
                                                       d_bf16_b.get(), d_bf16_c.get(), d_bf16_d.get(), 4, 4, 2, 1, 128,
                                                       k_rms_eps, ctx.stream.get());
      },
      "rope96 null perm");
  require_throws(
      [&] {
        tela::magi2::ops::qkv_rope96_bf16(d_bf16.get(), d_f32.get(), d_f32.get(), d_f32_b.get(),
                                                       d_perm.get(), d_bf16_b.get(), d_bf16_c.get(), d_bf16_d.get(), 4,
                                                       4, 2, 1, 128, -1e-6f, ctx.stream.get());
      },
      "rope96 eps<0");
  require_throws(
      [&] {
        tela::magi2::ops::qkv_rope96_bf16(d_bf16.get(), d_f32.get(), d_f32.get(), d_f32_b.get(),
                                                       d_perm.get(), d_bf16_b.get(), d_bf16_c.get(), d_bf16_d.get(), 4,
                                                       4, 2, 1, 128, nan_f, ctx.stream.get());
      },
      "rope96 eps=NaN");
  require_throws(
      [&] {
        tela::magi2::ops::qkv_rope96_bf16(d_bf16.get(), d_f32.get(), d_f32.get(), d_f32_b.get(),
                                                       d_perm.get(), d_bf16.get(), d_bf16_c.get(), d_bf16_d.get(), 4, 4,
                                                       2, 1, 128, k_rms_eps, ctx.stream.get());
      },
      "rope96 out overlaps x");
  require_throws(
      [&] {
        tela::magi2::ops::heads_to_hsd_bf16(d_bf16.get(), d_bf16.get(), 4, 4, 64, ctx.stream.get());
      },
      "transpose_moe_heads overlap");

  // permute_gate_bf16 guards.
  require_throws(
      [&] {
        tela::magi2::ops::permute_gate_bf16(d_bf16.get(), nullptr, d_f32.get(), d_bf16_b.get(), 4, 4,
                                                              2, 128, ctx.stream.get());
      },
      "perm_gate null perm");
  require_throws(
      [&] {
        tela::magi2::ops::permute_gate_bf16(d_bf16.get(), d_perm.get(), nullptr, d_bf16_b.get(), 4, 4,
                                                              2, 128, ctx.stream.get());
      },
      "perm_gate null gate");
  require_throws(
      [&] {
        tela::magi2::ops::permute_gate_bf16(d_bf16.get(), d_perm.get(), d_f32.get(), d_bf16.get(), 4,
                                                              4, 2, 128, ctx.stream.get());
      },
      "perm_gate out overlaps src");
  require_throws(
      [&] {
        tela::magi2::ops::permute_gate_bf16(d_bf16.get(), d_perm.get(), d_f32.get(), d_bf16_b.get(),
                                                              4, 4, 2, 0, ctx.stream.get());
      },
      "perm_gate head_dim=0");

  // Fused W4A8 MoE negative fail-fast guards.
  {
    constexpr int k_tok = 4;
    const sw::MoeShape sh_ok{.hidden = 256, .inter = 512, .experts = 2, .top_k = 1, .act = seppia::Activation::swiglu7};
    const sw::MoeShape sh_bad_inter{
        .hidden = 256, .inter = 128, .experts = 2, .top_k = 1, .act = seppia::Activation::swiglu7};
    auto d_x = DeviceArray<__nv_bfloat16>::zeroed(static_cast<std::size_t>(k_tok) * sh_ok.hidden);
    auto d_dn = DeviceArray<__nv_bfloat16>::zeroed(static_cast<std::size_t>(k_tok) * sh_ok.hidden);
    auto d_w13 = DeviceArray<std::int8_t>::zeroed(kmoe::asym_w4a8_up_unpacked_bytes(sh_ok));
    auto d_w2 = DeviceArray<std::int8_t>::zeroed(kmoe::asym_w4a8_down_unpacked_bytes(sh_ok));
    auto d_w2_codes =
        DeviceArray<std::uint8_t>::zeroed(static_cast<std::size_t>(sh_ok.experts) * sh_ok.hidden * (sh_ok.inter / 2));
    auto d_w2_sr =
        DeviceArray<std::uint8_t>::zeroed(static_cast<std::size_t>(sh_ok.experts) * sh_ok.hidden * (sh_ok.inter / 16));
    auto d_w2_cb = DeviceArray<float>::zeroed(16);
    auto d_w13_sc = DeviceArray<float>::zeroed(static_cast<std::size_t>(sh_ok.experts) * 2u * sh_ok.inter);
    auto d_w2_sc = DeviceArray<float>::zeroed(static_cast<std::size_t>(sh_ok.experts) * sh_ok.hidden);
    const std::size_t up_ws_b = kmoe::asym_w4a8_up_act_workspace_bytes(sh_ok, k_tok);
    const std::size_t fused_b = kmoe::asym_w4a8_fused_act_bytes(sh_ok, k_tok);
    auto d_up_ws = DeviceArray<std::byte>::zeroed(up_ws_b);
    auto d_act_fused = DeviceArray<std::byte>::zeroed(fused_b);

    auto d_cnt = DeviceArray<std::int32_t>::zeroed(sh_ok.experts);
    auto d_tn = DeviceArray<std::int32_t>::zeroed(1);
    auto d_tiles = DeviceArray<smoe::TileArgs>::zeroed(8);
    auto d_pt = DeviceArray<std::int32_t>::zeroed(k_tok);
    auto d_pd = DeviceArray<std::int32_t>::zeroed(k_tok);
    const smoe::RouteWork wk_ok{d_cnt.get(), d_tn.get(), d_tiles.get(), d_pt.get(), d_pd.get(), 8, 128, sh_ok};
    smoe::RouteWork wk_bad = wk_ok;
    wk_bad.shape = sh_bad_inter;

    kmoe::AsymW4A8Expert exp{};
    exp.w13_s_channel = d_w13_sc.get();
    exp.w2_codes = d_w2_codes.get();
    exp.w2_codebook = d_w2_cb.get();
    exp.w2_s_rel = d_w2_sr.get();
    exp.w2_s_channel = d_w2_sc.get();
    exp.group_size = 16;
    exp.convrot_groupsize = 256;
    exp.gate_up = sw::GateUpLayout::split;
    exp.w13_bits = 4;
    exp.w2_bits = 4;

    // wgemm_up_asym_w4a8_preunpacked_i8 guards
    require_throws(
        [&] {
          kmoe::wgemm_up_asym_w4a8_preunpacked_i8(exp, d_w13.get(), d_x.get(), k_tok, wk_bad, d_act_fused.get(), fused_b,
                                                 d_up_ws.get(), up_ws_b, ctx.stream.get());
        },
        "up_i8 inter%256!=0");
    require_throws(
        [&] {
          kmoe::wgemm_up_asym_w4a8_preunpacked_i8(exp, d_w13.get(), d_x.get(), k_tok, wk_ok, d_act_fused.get(),
                                                 fused_b - 1u, d_up_ws.get(), up_ws_b, ctx.stream.get());
        },
        "up_i8 undersized act_i8_bytes");
    require_throws(
        [&] {
          kmoe::wgemm_up_asym_w4a8_preunpacked_i8(exp, d_w13.get(), d_x.get(), k_tok, wk_ok, d_x.get(), fused_b,
                                                 d_up_ws.get(), up_ws_b, ctx.stream.get());
        },
        "up_i8 act_i8 overlaps x");
    require_throws(
        [&] {
          kmoe::wgemm_up_asym_w4a8_preunpacked_i8(exp, d_w13.get(), d_x.get(), k_tok, wk_ok, d_up_ws.get(), fused_b,
                                                 d_up_ws.get(), up_ws_b, ctx.stream.get());
        },
        "up_i8 act_i8 overlaps act_ws");

    // wgemm_down_asym_w4a8_preunpacked_i8 guards
    require_throws(
        [&] {
          kmoe::wgemm_down_asym_w4a8_preunpacked_i8(exp, d_w2.get(), d_act_fused.get(), fused_b, k_tok, wk_bad,
                                                   d_dn.get(), ctx.stream.get());
        },
        "down_i8 inter%256!=0");
    require_throws(
        [&] {
          kmoe::wgemm_down_asym_w4a8_preunpacked_i8(exp, d_w2.get(), d_act_fused.get(), fused_b - 1u, k_tok, wk_ok,
                                                   d_dn.get(), ctx.stream.get());
        },
        "down_i8 undersized act_i8_bytes");
    require_throws(
        [&] {
          kmoe::wgemm_down_asym_w4a8_preunpacked_i8(exp, d_w2.get(), d_act_fused.get(), fused_b, k_tok, wk_ok,
                                                   reinterpret_cast<__nv_bfloat16*>(d_act_fused.get()),
                                                   ctx.stream.get());
        },
        "down_i8 act_i8 overlaps down");
    require_throws(
        [&] {
          kmoe::wgemm_down_asym_w4a8_preunpacked_i8(exp, d_w2.get(), d_w2.get(), fused_b, k_tok, wk_ok, d_dn.get(),
                                                   ctx.stream.get());
        },
        "down_i8 act_i8 overlaps w2_i8");

    // wgemm_down_asym_w4a8_direct_i8 guards
    require_throws(
        [&] {
          kmoe::wgemm_down_asym_w4a8_direct_i8(exp, d_act_fused.get(), fused_b, k_tok, wk_bad, d_dn.get(),
                                               ctx.stream.get());
        },
        "direct_i8 inter%256!=0");
    require_throws(
        [&] {
          kmoe::wgemm_down_asym_w4a8_direct_i8(exp, d_act_fused.get(), fused_b - 1u, k_tok, wk_ok, d_dn.get(),
                                               ctx.stream.get());
        },
        "direct_i8 undersized act_i8_bytes");
    require_throws(
        [&] {
          kmoe::wgemm_down_asym_w4a8_direct_i8(exp, d_act_fused.get(), fused_b, k_tok, wk_ok,
                                               reinterpret_cast<__nv_bfloat16*>(d_act_fused.get()), ctx.stream.get());
        },
        "direct_i8 act_i8 overlaps down");
    require_throws(
        [&] {
          kmoe::wgemm_down_asym_w4a8_direct_i8(exp, d_w2_codes.get(), fused_b, k_tok, wk_ok, d_dn.get(),
                                               ctx.stream.get());
        },
        "direct_i8 act_i8 overlaps w2_codes");
    {
      kmoe::AsymW4A8Expert bad_bits = exp;
      bad_bits.w2_bits = 3;
      require_throws(
          [&] {
            kmoe::wgemm_down_asym_w4a8_direct_i8(bad_bits, d_act_fused.get(), fused_b, k_tok, wk_ok, d_dn.get(),
                                                 ctx.stream.get());
          },
          "direct_i8 w2_bits!=4");
    }
    {
      kmoe::AsymW4A8Expert bad_sym = exp;
      bad_sym.w2_is_sym_int4 = true;
      require_throws(
          [&] {
            kmoe::wgemm_down_asym_w4a8_direct_i8(bad_sym, d_act_fused.get(), fused_b, k_tok, wk_ok, d_dn.get(),
                                                 ctx.stream.get());
          },
          "direct_i8 w2_is_sym_int4");
    }
    {
      kmoe::AsymW4A8Expert bad_gs = exp;
      bad_gs.group_size = 48;
      require_throws(
          [&] {
            kmoe::wgemm_down_asym_w4a8_direct_i8(bad_gs, d_act_fused.get(), fused_b, k_tok, wk_ok, d_dn.get(),
                                                 ctx.stream.get());
          },
          "direct_i8 group_size not dividing inter");
    }
  }

  // Batched MoE router negative fail-fast guards (bf16_to_f32_heads_chunk & kmoe::topk_batched).
  {
    auto d_src = DeviceArray<__nv_bfloat16>::zeroed(4096);
    auto d_dst = DeviceArray<float>::zeroed(4096);
    auto d_idx = DeviceArray<std::int32_t>::zeroed(1024);
    auto d_wts = DeviceArray<float>::zeroed(1024);
    kmoe::Shape sh{};
    sh.experts = 64;
    sh.top_k = 8;

    require_throws(
        [&] { tela::magi2::ops::bf16_to_f32_heads_chunk(nullptr, d_dst.get(), 2, 16, 0, 8, 64, ctx.stream.get()); },
        "bf16_to_f32_heads_chunk null src");
    require_throws(
        [&] { tela::magi2::ops::bf16_to_f32_heads_chunk(d_src.get(), d_dst.get(), 2, 16, 10, 8, 64, ctx.stream.get()); },
        "bf16_to_f32_heads_chunk slice out of range");
    require_throws(
        [&] {
          tela::magi2::ops::bf16_to_f32_heads_chunk(d_src.get(), reinterpret_cast<float*>(d_src.get()), 2, 16, 0, 8, 64,
                                                    ctx.stream.get());
        },
        "bf16_to_f32_heads_chunk overlap");
    require_throws(
        [&] {
          kmoe::topk_batched(d_dst.get(), nullptr, 2, 8, 4, d_idx.get(), d_wts.get(), nullptr, ctx.stream.get(), sh);
        },
        "topk_batched out_token_stride < tokens");
    require_throws(
        [&] {
          kmoe::topk_batched(d_dst.get(), nullptr, 2, 8, 8, reinterpret_cast<std::int32_t*>(d_dst.get()), d_wts.get(),
                             nullptr, ctx.stream.get(), sh);
        },
        "topk_batched idx overlaps logits");
    require_throws(
        [&] {
          kmoe::topk_batched(d_dst.get(), nullptr, -1, 8, 8, d_idx.get(), d_wts.get(), nullptr, ctx.stream.get(), sh);
        },
        "topk_batched negative heads");
  }
  std::printf("  [PASS] ops negative fail-fast guards ok\n");
}

void test_batched_moe_router_oracle(const GpuContext& ctx, bool fast_mode) {
  TestRng rng(0x524F5554ULL);
  struct Case {
    const char* name;
    int heads;
    int eff_s;
    int rt_chunk;
    int d_head;
    int experts;
    int top_k;
    bool with_counts;
  };
  const std::vector<Case> cases =
      fast_mode
          ? std::vector<Case>{
                {"empty_0", 4, 0, 64, 64, 256, 8, false},
                {"warp256_vec8", 16, 515, 256, 512, 256, 8, false},
                {"warp128_scalar", 3, 73, 32, 67, 64, 8, true},
                {"generic_topk", 4, 35, 16, 64, 12, 4, true},
            }
          : std::vector<Case>{
                {"empty_0", 4, 0, 64, 64, 256, 8, false},
                {"single_head_m1", 1, 1, 1, 512, 256, 8, false},
                {"warp256_vec8_multi_chunk", 16, 2051, 1024, 512, 256, 8, false},
                {"warp128_scalar_odd", 4, 137, 64, 67, 64, 8, true},
                {"generic_topk_multi", 4, 65, 32, 64, 12, 4, true},
            };

  auto d_blas_ws = DeviceArray<std::byte>::uninit(std::size_t{32} << 20);
  for (const Case& tc : cases) {
    kmoe::Shape kshape{};
    kshape.hidden = tc.d_head;
    kshape.inter = 2048;
    kshape.experts = tc.experts;
    kshape.top_k = tc.top_k;
    kshape.act = kmoe::ActKind::swiglu7;
    constexpr float k_route_scale = 5.16f;

    if (tc.eff_s == 0) {
      tela::magi2::ops::bf16_to_f32_heads_chunk(nullptr, nullptr, tc.heads, 0, 0, 0, tc.d_head, ctx.stream.get());
      kmoe::topk_batched(nullptr, nullptr, tc.heads, 0, 0, nullptr, nullptr, nullptr, ctx.stream.get(), kshape,
                         k_route_scale);
      ctx.sync();
      continue;
    }

    const std::size_t x_elems = static_cast<std::size_t>(tc.heads) * tc.eff_s * tc.d_head;
    const std::size_t w_elems = static_cast<std::size_t>(tc.heads) * tc.experts * tc.d_head;
    const std::size_t b_elems = static_cast<std::size_t>(tc.heads) * tc.experts;
    const std::size_t out_elems = static_cast<std::size_t>(tc.heads) * tc.eff_s * tc.top_k;

    std::vector<__nv_bfloat16> h_x(x_elems);
    std::vector<float> h_w(w_elems);
    std::vector<float> h_b(b_elems);
    for (auto& v : h_x) v = tela::bf16::from_f32<__nv_bfloat16>(static_cast<float>(rng.normal() * 0.5));
    for (auto& v : h_w) v = static_cast<float>(rng.normal() * 0.2);
    for (auto& v : h_b) v = static_cast<float>(rng.normal() * 0.1);

    auto d_x = DeviceArray<__nv_bfloat16>::guarded(x_elems, 4096);
    auto d_w = DeviceArray<float>::guarded(w_elems, 4096);
    auto d_b = DeviceArray<float>::guarded(b_elems, 4096);
    d_x.upload(h_x);
    d_w.upload(h_w);
    d_b.upload(h_b);

    auto d_idx_ref = DeviceArray<std::int32_t>::guarded(out_elems, 4096);
    auto d_wts_ref = DeviceArray<float>::guarded(out_elems, 4096);
    auto d_idx_bat = DeviceArray<std::int32_t>::guarded(out_elems, 4096);
    auto d_wts_bat = DeviceArray<float>::guarded(out_elems, 4096);
    auto d_cnt_ref = DeviceArray<std::int32_t>::zeroed(b_elems);
    auto d_cnt_bat = DeviceArray<std::int32_t>::zeroed(b_elems);
    auto d_x_f32_ref = DeviceArray<float>::guarded(static_cast<std::size_t>(tc.rt_chunk) * tc.d_head, 4096);
    auto d_log_ref = DeviceArray<float>::guarded(static_cast<std::size_t>(tc.rt_chunk) * tc.experts, 4096);
    auto d_x_f32_bat = DeviceArray<float>::guarded(static_cast<std::size_t>(tc.heads) * tc.rt_chunk * tc.d_head, 4096);
    auto d_log_bat = DeviceArray<float>::guarded(static_cast<std::size_t>(tc.heads) * tc.rt_chunk * tc.experts, 4096);
    auto d_log_full_ref = DeviceArray<float>::guarded(static_cast<std::size_t>(tc.heads) * tc.eff_s * tc.experts, 4096);
    d_idx_ref.poison(0xAA);
    d_wts_ref.poison_nan();
    d_idx_bat.poison(0x55);
    d_wts_bat.poison_nan();

    // Reference: old sequential unbatched router (exact FP32).
    for (int h = 0; h < tc.heads; ++h) {
      for (int r0 = 0; r0 < tc.eff_s; r0 += tc.rt_chunk) {
        const int cnt = std::min(tc.rt_chunk, tc.eff_s - r0);
        const __nv_bfloat16* x_ptr =
            d_x.get() + (static_cast<std::size_t>(h) * tc.eff_s + static_cast<std::size_t>(r0)) * tc.d_head;
        tela::norm::bf16_to_f32(x_ptr, d_x_f32_ref.get(), static_cast<std::size_t>(cnt) * tc.d_head, ctx.stream.get());
        linear::DenseGemm g{};
        g.w = d_w.get() + static_cast<std::size_t>(h) * tc.experts * tc.d_head;
        g.x = d_x_f32_ref.get();
        g.y = d_log_ref.get();
        g.m = cnt;
        g.n = tc.experts;
        g.k = tc.d_head;
        g.ab_type = CUDA_R_32F;
        g.cd_type = CUDA_R_32F;
        g.compute = CUBLAS_COMPUTE_32F;
        g.trans_w = true;
        g.trans_x = false;
        g.ldw = tc.d_head;
        g.ldx = tc.d_head;
        g.ldy = tc.experts;
        g.workspace = d_blas_ws.get();
        g.workspace_bytes = d_blas_ws.bytes();
        linear::dense_gemm(g, ctx.stream.get());
        CUDA_CHECK(cudaMemcpyAsync(
            d_log_full_ref.get() + (static_cast<std::size_t>(h) * tc.eff_s + r0) * tc.experts, d_log_ref.get(),
            static_cast<std::size_t>(cnt) * tc.experts * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream.get()));
        kmoe::topk(d_log_ref.get(), d_b.get() + static_cast<std::size_t>(h) * tc.experts, cnt,
                   d_idx_ref.get() + (static_cast<std::size_t>(h) * tc.eff_s + r0) * tc.top_k,
                   d_wts_ref.get() + (static_cast<std::size_t>(h) * tc.eff_s + r0) * tc.top_k, nullptr,
                   ctx.stream.get(), kshape, k_route_scale);
      }
    }

    // Batched path: 1 cast + 1 batched exact FP32 GEMM + 1 batched topk per chunk.
    auto run_batched = [&](cudaStream_t s) {
      for (int r0 = 0; r0 < tc.eff_s; r0 += tc.rt_chunk) {
        const int cnt = std::min(tc.rt_chunk, tc.eff_s - r0);
        tela::magi2::ops::bf16_to_f32_heads_chunk(d_x.get(), d_x_f32_bat.get(), tc.heads, tc.eff_s, r0, cnt, tc.d_head,
                                                  s);
        linear::DenseGemm g{};
        g.w = d_w.get();
        g.x = d_x_f32_bat.get();
        g.y = d_log_bat.get();
        g.m = cnt;
        g.n = tc.experts;
        g.k = tc.d_head;
        g.ab_type = CUDA_R_32F;
        g.cd_type = CUDA_R_32F;
        g.compute = CUBLAS_COMPUTE_32F;
        g.trans_w = true;
        g.trans_x = false;
        g.ldw = tc.d_head;
        g.ldx = tc.d_head;
        g.ldy = tc.experts;
        g.batches = tc.heads;
        g.stride_w = std::int64_t(tc.experts) * tc.d_head;
        g.stride_x = std::int64_t(cnt) * tc.d_head;
        g.stride_y = std::int64_t(cnt) * tc.experts;
        g.workspace = d_blas_ws.get();
        g.workspace_bytes = d_blas_ws.bytes();
        linear::dense_gemm(g, s);
        kmoe::topk_batched(d_log_bat.get(), d_b.get(), tc.heads, cnt, tc.eff_s,
                           d_idx_bat.get() + static_cast<std::size_t>(r0) * tc.top_k,
                           d_wts_bat.get() + static_cast<std::size_t>(r0) * tc.top_k, nullptr, s, kshape,
                           k_route_scale);
      }
    };
    run_batched(ctx.stream.get());
    ctx.sync();

    d_x_f32_bat.check_guards("router_x_f32");
    d_log_bat.check_guards("router_logits");
    d_idx_bat.check_guards("router_idx");
    d_wts_bat.check_guards("router_wts");

    const auto g_idx_ref = d_idx_ref.download();
    const auto g_wts_ref = d_wts_ref.download();
    const auto g_idx_bat = d_idx_bat.download();
    const auto g_wts_bat = d_wts_bat.download();

    int idx_mismatches = 0;
    double max_wt_diff = 0.0;
    for (std::size_t i = 0; i < out_elems; ++i) {
      if (g_idx_ref[i] != g_idx_bat[i]) ++idx_mismatches;
      max_wt_diff = std::max(max_wt_diff, std::abs(double(g_wts_ref[i]) - double(g_wts_bat[i])));
    }
    TELA_TEST_EQ(idx_mismatches, 0);
    TELA_TEST_CHECK(max_wt_diff <= 1e-5);

    // Bit-exact check on topk_batched vs topk when given identical full logits (plus counts verification).
    if (tc.with_counts) {
      auto d_idx_t1 = DeviceArray<std::int32_t>::guarded(out_elems, 4096);
      auto d_wts_t1 = DeviceArray<float>::guarded(out_elems, 4096);
      auto d_idx_t2 = DeviceArray<std::int32_t>::guarded(out_elems, 4096);
      auto d_wts_t2 = DeviceArray<float>::guarded(out_elems, 4096);
      for (int h = 0; h < tc.heads; ++h) {
        kmoe::topk(d_log_full_ref.get() + static_cast<std::size_t>(h) * tc.eff_s * tc.experts,
                   d_b.get() + static_cast<std::size_t>(h) * tc.experts, tc.eff_s,
                   d_idx_t1.get() + static_cast<std::size_t>(h) * tc.eff_s * tc.top_k,
                   d_wts_t1.get() + static_cast<std::size_t>(h) * tc.eff_s * tc.top_k,
                   d_cnt_ref.get() + static_cast<std::size_t>(h) * tc.experts, ctx.stream.get(), kshape, k_route_scale);
      }
      kmoe::topk_batched(d_log_full_ref.get(), d_b.get(), tc.heads, tc.eff_s, tc.eff_s, d_idx_t2.get(), d_wts_t2.get(),
                         d_cnt_bat.get(), ctx.stream.get(), kshape, k_route_scale);
      ctx.sync();
      const auto a_i = d_idx_t1.download();
      const auto b_i = d_idx_t2.download();
      const auto a_w = d_wts_t1.download();
      const auto b_w = d_wts_t2.download();
      const auto a_c = d_cnt_ref.download();
      const auto b_c = d_cnt_bat.download();
      TELA_TEST_CHECK(std::memcmp(a_i.data(), b_i.data(), a_i.size() * sizeof(std::int32_t)) == 0);
      TELA_TEST_CHECK(std::memcmp(a_w.data(), b_w.data(), a_w.size() * sizeof(float)) == 0);
      TELA_TEST_CHECK(std::memcmp(a_c.data(), b_c.data(), a_c.size() * sizeof(std::int32_t)) == 0);
    }

    // CUDA Graph capture determinism proof.
    if (tc.heads == 16) {
      cudaStream_t s = ctx.stream.get();
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
      run_batched(s);
      CUDA_CHECK(cudaStreamEndCapture(s, &graph));
      CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      CUDA_CHECK(cudaGraphDestroy(graph));

      d_idx_bat.poison(0x77);
      d_wts_bat.poison_nan();
      CUDA_CHECK(cudaGraphLaunch(exec, s));
      ctx.sync();
      const auto g_rep_i = d_idx_bat.download();
      const auto g_rep_w = d_wts_bat.download();
      CUDA_CHECK(cudaGraphExecDestroy(exec));

      TELA_TEST_CHECK(std::memcmp(g_rep_i.data(), g_idx_bat.data(), out_elems * sizeof(std::int32_t)) == 0);
      TELA_TEST_CHECK(std::memcmp(g_rep_w.data(), g_wts_bat.data(), out_elems * sizeof(float)) == 0);
    }

    std::printf("  [PASS] batched_moe_router(%-22s H=%2d S=%4d chunk=%4d D=%3d E=%3d) idx_mismatch=0 max_wt_diff=%.2e\n",
                tc.name, tc.heads, tc.eff_s, tc.rt_chunk, tc.d_head, tc.experts, max_wt_diff);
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
  auto safe_div = [](float num, float den) noexcept { return (den > 0.0f) ? (num / den) : 0.0f; };

  const tela::gpu::Facts facts = tela::gpu::read(0);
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

    const kmoe::W4A8TilePath up_pick =
        kmoe::pick_w4a8_tile_path(tokens, k_top_k, k_experts, k_hidden, facts.cc, facts.smem, work.tile_rows);
    const kmoe::W4A8TilePath dn_pick =
        kmoe::pick_w4a8_tile_path(tokens, k_top_k, k_experts, k_inter, facts.cc, facts.smem, work.tile_rows);

    const float up64 = time_ms([&] {
      kmoe::wgemm_up_asym_w4a8_preunpacked(expert, d_w13.get(), d_x.get(), tokens, work, d_act.get(), d_up_ws.get(),
                                          up_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m64_2stage);
    });
    const float up_auto = time_ms([&] {
      kmoe::wgemm_up_asym_w4a8_preunpacked(expert, d_w13.get(), d_x.get(), tokens, work, d_act.get(), d_up_ws.get(),
                                          up_ws_b, ctx.stream.get(), up_pick);
    });
    const float dn64 = time_ms([&] {
      kmoe::wgemm_down_asym_w4a8_preunpacked(expert, d_w2.get(), d_act.get(), tokens, work, d_dn.get(), d_dn_ws.get(),
                                            dn_ws_b, ctx.stream.get(), kmoe::W4A8TilePath::m64_2stage);
    });
    const float dn_auto = time_ms([&] {
      kmoe::wgemm_down_asym_w4a8_preunpacked(expert, d_w2.get(), d_act.get(), tokens, work, d_dn.get(), d_dn_ws.get(),
                                            dn_ws_b, ctx.stream.get(), dn_pick);
    });
    const float base_tot = up64 + dn64;
    const float pick_tot = up_auto + dn_auto;
    std::printf("  w4a8_convrot (256 exp, tok=%5d, M/exp=%3d): up[m%d] %.3fms -> %.3fms (%.2fx) | "
                "dn[m%d] %.3fms -> %.3fms (%.2fx) | combined %.3fms -> %.3fms (%.2fx)\n",
                tokens, avg_m, up_pick == kmoe::W4A8TilePath::m128_3stage ? 128 : 64, up64, up_auto,
                safe_div(up64, up_auto), dn_pick == kmoe::W4A8TilePath::m128_3stage ? 128 : 64, dn64, dn_auto,
                safe_div(dn64, dn_auto), base_tot, pick_tot, safe_div(base_tot, pick_tot));
  }

  constexpr int s = 4096;
  auto d_s24k = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * 24576u);
  auto d_w24 = DeviceArray<float>::zeroed(24u * 24576u);
  auto d_b24 = DeviceArray<float>::zeroed(24u);
  auto d_h24 = DeviceArray<float>::zeroed(std::size_t(s) * 24u);
  const float ms_mhc_proj = time_ms([&] {
    tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_s24k.get(), d_w24.get(), d_b24.get(), d_h24.get(), s, 24576,
                                                       24, k_rms_eps, ctx.stream.get());
  });
  auto d_w48 = DeviceArray<float>::zeroed(48u * 24576u);
  auto d_h48 = DeviceArray<float>::zeroed(std::size_t(s) * 48u);
  const float ms_final_vid = time_ms([&] {
    tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_s24k.get(), d_w48.get(), nullptr, d_h48.get(), s, 24576, 48,
                                                       k_rms_eps, ctx.stream.get());
  });
  auto d_w64 = DeviceArray<float>::zeroed(64u * 24576u);
  auto d_h64 = DeviceArray<float>::zeroed(std::size_t(s) * 64u);
  const float ms_final_aud = time_ms([&] {
    tela::magi2::ops::rms_norm_skinny_proj_bf16_to_f32(d_s24k.get(), d_w64.get(), nullptr, d_h64.get(), s, 24576, 64,
                                                       k_rms_eps, ctx.stream.get());
  });
  auto d_x6k = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * 6144u);
  auto d_wg = DeviceArray<float>::zeroed(64u * 6144u);
  auto d_g64 = DeviceArray<float>::zeroed(std::size_t(s) * 64u);
  const float ms_lg = time_ms([&] {
    tela::magi2::ops::bf16_skinny_proj_to_f32(d_x6k.get(), d_wg.get(), nullptr, d_g64.get(), s, 6144, 64,
                                              ctx.stream.get());
  });
  auto d_qkv = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * 80u * 128u);
  auto d_q = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * 64u * 128u);
  auto d_q_out = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * 64u * 128u);
  auto d_k_out = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * 8u * 128u);
  auto d_v_out = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(s) * 8u * 128u);
  auto d_nw = DeviceArray<float>::zeroed(128u);
  auto d_rope = DeviceArray<float>::zeroed(std::size_t(s) * 96u);
  std::vector<std::int32_t> h_p(s);
  for (int i = 0; i < s; ++i) h_p[static_cast<std::size_t>(i)] = (s - 1) - i;
  auto d_p = DeviceArray<std::int32_t>(h_p);
  const float ms_q_rope = time_ms([&] {
    tela::magi2::ops::qkv_rope96_bf16(d_qkv.get(), d_nw.get(), d_nw.get(), d_rope.get(), d_p.get(),
                                                   d_q_out.get(), d_k_out.get(), d_v_out.get(), s, s, 64, 8, 128,
                                                   k_rms_eps, ctx.stream.get());
  });
  const float ms_pg_unfused = time_ms([&] {
    tela::magi2::ops::modality_permute_bf16(d_q.get(), d_p.get(), d_q_out.get(), s, s, 64 * 128, ctx.stream.get());
    tela::magi2::ops::mul_attn_gate(d_q_out.get(), d_g64.get(), d_q_out.get(), s, 64, 128, ctx.stream.get());
  });
  const float ms_pg_fused = time_ms([&] {
    tela::magi2::ops::permute_gate_bf16(d_q.get(), d_p.get(), d_g64.get(), d_q_out.get(), s, s, 64,
                                                          128, ctx.stream.get());
  });
  std::printf("  ops(S=4096): mhc_rms_proj=%.3fms (%.0f GB/s) | final_vid=%.3fms (%.0f GB/s) | "
              "final_aud=%.3fms (%.0f GB/s) | linear_g=%.3fms (%.0f GB/s) | q_rms_rope=%.3fms | "
              "perm_gate %.3fms -> %.3fms (%.2fx)\n",
              ms_mhc_proj, safe_div(201.3f, ms_mhc_proj), ms_final_vid, safe_div(201.3f, ms_final_vid), ms_final_aud,
              safe_div(201.3f, ms_final_aud), ms_lg, safe_div(50.3f, ms_lg), ms_q_rope, ms_pg_unfused, ms_pg_fused,
              safe_div(ms_pg_unfused, ms_pg_fused));

  // Batched strided MoE router Cold-L2 CUDA Graph benchmark (full 482B shape: 16 heads, D=512, E=256, S=61990).
  {
    constexpr int k_h = 16;
    constexpr int k_s = 61990;
    constexpr int k_d = 512;
    constexpr int k_e = 256;
    constexpr int k_tk = 8;
    const std::size_t flush_b = std::max<std::size_t>(std::size_t{64} << 20, 2u * static_cast<std::size_t>(facts.l2));
    auto d_flush = DeviceArray<std::uint8_t>::uninit(flush_b);
    auto d_rh = DeviceArray<__nv_bfloat16>::zeroed(std::size_t(k_h) * k_s * k_d);
    auto d_rw = DeviceArray<float>::zeroed(std::size_t(k_h) * k_e * k_d);
    auto d_rb = DeviceArray<float>::zeroed(std::size_t(k_h) * k_e);
    auto d_ri = DeviceArray<std::int32_t>::uninit(std::size_t(k_h) * k_s * k_tk);
    auto d_rwt = DeviceArray<float>::uninit(std::size_t(k_h) * k_s * k_tk);
    auto d_bws = DeviceArray<std::byte>::uninit(std::size_t{32} << 20);
    kmoe::Shape rshape{};
    rshape.hidden = k_d;
    rshape.inter = 2048;
    rshape.experts = k_e;
    rshape.top_k = k_tk;
    rshape.act = kmoe::ActKind::swiglu7;

    auto time_cold_graph = [&](auto&& record_fn, int warmup = 2, int iters = 6) -> float {
      cudaStream_t st = ctx.stream.get();
      cudaGraph_t gr = nullptr;
      cudaGraphExec_t ex = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
      record_fn(st);
      CUDA_CHECK(cudaStreamEndCapture(st, &gr));
      CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
      CUDA_CHECK(cudaGraphDestroy(gr));
      for (int i = 0; i < warmup; ++i) {
        CUDA_CHECK(cudaMemsetAsync(d_flush.get(), i & 0xFF, flush_b, st));
        CUDA_CHECK(cudaGraphLaunch(ex, st));
      }
      CUDA_CHECK(cudaStreamSynchronize(st));
      cudaEvent_t ev0 = nullptr;
      cudaEvent_t ev1 = nullptr;
      CUDA_CHECK(cudaEventCreate(&ev0));
      CUDA_CHECK(cudaEventCreate(&ev1));
      float tot = 0.0f;
      for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaMemsetAsync(d_flush.get(), (i + 3) & 0xFF, flush_b, st));
        CUDA_CHECK(cudaEventRecord(ev0, st));
        CUDA_CHECK(cudaGraphLaunch(ex, st));
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float dt = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&dt, ev0, ev1));
        tot += dt;
      }
      CUDA_CHECK(cudaEventDestroy(ev0));
      CUDA_CHECK(cudaEventDestroy(ev1));
      CUDA_CHECK(cudaGraphExecDestroy(ex));
      return tot / static_cast<float>(iters);
    };

    auto time_eager = [&](auto&& record_fn, int warmup = 2, int iters = 6) -> float {
      cudaStream_t st = ctx.stream.get();
      for (int i = 0; i < warmup; ++i) record_fn(st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      cudaEvent_t ev0 = nullptr;
      cudaEvent_t ev1 = nullptr;
      CUDA_CHECK(cudaEventCreate(&ev0));
      CUDA_CHECK(cudaEventCreate(&ev1));
      float tot = 0.0f;
      for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaMemsetAsync(d_flush.get(), (i + 5) & 0xFF, flush_b, st));
        CUDA_CHECK(cudaEventRecord(ev0, st));
        record_fn(st);
        CUDA_CHECK(cudaEventRecord(ev1, st));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float dt = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&dt, ev0, ev1));
        tot += dt;
      }
      CUDA_CHECK(cudaEventDestroy(ev0));
      CUDA_CHECK(cudaEventDestroy(ev1));
      return tot / static_cast<float>(iters);
    };

    float ms_old_graph = 0.0f;
    float ms_old_eager = 0.0f;
    {
      constexpr int k_old_chunk = 1024;
      auto d_xf = DeviceArray<float>::uninit(std::size_t(k_old_chunk) * k_d);
      auto d_lg = DeviceArray<float>::uninit(std::size_t(k_old_chunk) * k_e);
      auto rec_old = [&](cudaStream_t st) {
        for (int h = 0; h < k_h; ++h) {
          for (int r0 = 0; r0 < k_s; r0 += k_old_chunk) {
            const int cnt = std::min(k_old_chunk, k_s - r0);
            tela::norm::bf16_to_f32(d_rh.get() + (std::size_t(h) * k_s + r0) * k_d, d_xf.get(),
                                    std::size_t(cnt) * k_d, st);
            linear::DenseGemm g{};
            g.w = d_rw.get() + std::size_t(h) * k_e * k_d;
            g.x = d_xf.get();
            g.y = d_lg.get();
            g.m = cnt;
            g.n = k_e;
            g.k = k_d;
            g.ab_type = CUDA_R_32F;
            g.cd_type = CUDA_R_32F;
            g.compute = CUBLAS_COMPUTE_32F;
            g.trans_w = true;
            g.trans_x = false;
            g.ldw = k_d;
            g.ldx = k_d;
            g.ldy = k_e;
            g.workspace = d_bws.get();
            g.workspace_bytes = d_bws.bytes();
            linear::dense_gemm(g, st);
            kmoe::topk(d_lg.get(), d_rb.get() + std::size_t(h) * k_e, cnt,
                       d_ri.get() + (std::size_t(h) * k_s + r0) * k_tk,
                       d_rwt.get() + (std::size_t(h) * k_s + r0) * k_tk, nullptr, st, rshape, 5.16f);
          }
        }
      };
      ms_old_graph = time_cold_graph(rec_old);
      ms_old_eager = time_eager(rec_old);
    }
    const double flops_layer = 2.0 * k_h * k_s * k_e * k_d * 1e-12;
    std::printf("\n=== Wave W6-E Cold-L2 MoE Router Benchmark (H=%d, S=%d, D=%d, E=%d, 36 layers/step) ===\n", k_h, k_s,
                k_d, k_e);
    std::printf("  BEFORE (unbatched 16x61=976 calls/L): graph=%.3fms (%.1fms/step, %.1fT) | eager=%.3fms (%.1fms/step)\n",
                ms_old_graph, ms_old_graph * 36.0f, flops_layer / (ms_old_graph * 1e-3), ms_old_eager,
                ms_old_eager * 36.0f);
    for (int rc : {512, 1024, 2048, 4096, 8192, 16384}) {
      auto d_xf = DeviceArray<float>::uninit(std::size_t(k_h) * rc * k_d);
      auto d_lg = DeviceArray<float>::uninit(std::size_t(k_h) * rc * k_e);
      auto rec_new = [&](cudaStream_t st) {
        for (int r0 = 0; r0 < k_s; r0 += rc) {
          const int cnt = std::min(rc, k_s - r0);
          tela::magi2::ops::bf16_to_f32_heads_chunk(d_rh.get(), d_xf.get(), k_h, k_s, r0, cnt, k_d, st);
          linear::DenseGemm g{};
          g.w = d_rw.get();
          g.x = d_xf.get();
          g.y = d_lg.get();
          g.m = cnt;
          g.n = k_e;
          g.k = k_d;
          g.ab_type = CUDA_R_32F;
          g.cd_type = CUDA_R_32F;
          g.compute = CUBLAS_COMPUTE_32F;
          g.trans_w = true;
          g.trans_x = false;
          g.ldw = k_d;
          g.ldx = k_d;
          g.ldy = k_e;
          g.batches = k_h;
          g.stride_w = std::int64_t(k_e) * k_d;
          g.stride_x = std::int64_t(cnt) * k_d;
          g.stride_y = std::int64_t(cnt) * k_e;
          g.workspace = d_bws.get();
          g.workspace_bytes = d_bws.bytes();
          linear::dense_gemm(g, st);
          kmoe::topk_batched(d_lg.get(), d_rb.get(), k_h, cnt, k_s, d_ri.get() + std::size_t(r0) * k_tk,
                             d_rwt.get() + std::size_t(r0) * k_tk, nullptr, st, rshape, 5.16f);
        }
      };
      const float ms_new_graph = time_cold_graph(rec_new);
      const float ms_new_eager = time_eager(rec_new);
      std::printf("  AFTER  (batched rt_chunk=%5d):      graph=%.3fms (%.1fms/step, %.1fT, %.2fx) | eager=%.3fms (%.1fms/step, %.2fx)\n",
                  rc, ms_new_graph, ms_new_graph * 36.0f, flops_layer / (ms_new_graph * 1e-3),
                  safe_div(ms_old_graph, ms_new_graph), ms_new_eager, ms_new_eager * 36.0f,
                  safe_div(ms_old_eager, ms_new_eager));
    }
    CUDA_CHECK(cudaDeviceGraphMemTrim(0));
  }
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
    // Warm cuBLASLt process-lifetime singleton handle before capturing steady-state VramScope baseline.
    {
      auto d_a = DeviceArray<float>::zeroed(16u * 16u);
      auto d_b = DeviceArray<float>::zeroed(16u * 16u);
      auto d_c = DeviceArray<float>::zeroed(16u * 16u);
      linear::DenseGemm g{};
      g.w = d_a.get();
      g.x = d_b.get();
      g.y = d_c.get();
      g.m = 16;
      g.n = 16;
      g.k = 16;
      g.ab_type = CUDA_R_32F;
      g.cd_type = CUDA_R_32F;
      g.compute = CUBLAS_COMPUTE_32F;
      g.trans_w = true;
      g.trans_x = false;
      linear::dense_gemm(g, ctx.stream.get());
      ctx.sync();
    }
    const std::size_t owned0 = ledger_device_owned_bytes();
    VramScope vram;
    test_w4a8_convrot_m128_vs_m64_and_oracle(ctx, fast_mode);
    test_w4a8_convrot_fused_i8_oracle(ctx, fast_mode);
    test_skinny_proj_fusions(ctx, fast_mode);
    test_rms_norm_rope96_scatter_fusion(ctx, fast_mode);
    test_mhc_pre_vec8_and_permute_gate_fusions(ctx, fast_mode);
    test_batched_moe_router_oracle(ctx, fast_mode);
    test_ops_negative_guards(ctx);
    vram.check_clean("magi2_perf_wave2a_kernels");
    TELA_TEST_EQ(ledger_device_owned_bytes(), owned0);
    tela::cuda::memory_ledger().verify();
    TELA_TEST_CHECK(tela::cuda::memory_ledger().snapshot().healthy);
    if (bench_mode) run_microbench(ctx);
  });
}
