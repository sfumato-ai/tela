#include "check.h"
#include "core/os.h"
#include "gpu/profile.h"
#include "models/common/blob_store.h"
#include "models/common/codec_retain.h"
#include "models/common/vram.h"
#include "models/h3/cache.h"
#include "models/h3/config.h"
#include "models/h3/pack.h"
#include "models/h3/stages.h"
#include "models/ideogram4/config.h"
#include "models/ideogram4/dit.h"
#include "models/ideogram4/vae.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/relayvsr/config.h"
#include "models/seedvr2/config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;

constexpr std::size_t k_mib = std::size_t{1} << 20;
constexpr std::size_t k_gib = std::size_t{1} << 30;

struct CheckLog {
  struct Entry {
    std::string section;
    std::string message;
  };
  std::vector<Entry> failures;
  std::size_t total_checks = 0;

  void check(bool cond, std::string_view section, const std::string& msg) {
    ++total_checks;
    if (!cond) failures.push_back(Entry{std::string(section), msg});
  }
};

struct VramTier {
  std::string_view name;
  std::size_t total_gib;
  std::size_t free_mib;
  int cc;
  int sms;
  std::size_t l2_mib;
  bool is_wddm;
};

constexpr std::array<VramTier, 9> k_vram_tiers{{
    {"4g_sm86", 4, 3600, 86, 28, 3, true},
    {"6g_sm86", 6, 5500, 86, 30, 3, true},
    {"8g_sm89", 8, 7400, 89, 34, 32, false},
    {"12g_sm89", 12, 11200, 89, 46, 36, false},
    {"16g_sm89", 16, 15000, 89, 76, 64, false},
    {"24g_4090", 24, 23244, 89, 128, 72, false},
    {"32g_5090", 32, 31200, 120, 170, 96, false},
    {"48g_sm89", 48, 47000, 89, 142, 96, false},
    {"96g_pro6000", 96, 95000, 120, 188, 128, false},
}};

enum class QuantMode : std::uint8_t { bf16, int8, w4a8, w4a4, nvfp4 };

struct QuantSpec {
  QuantMode mode;
  std::string_view name;
  linear::Format format;
  linear::Path path;
  double bytes_per_param;
};

constexpr std::array<QuantSpec, 5> k_quants{{
    {QuantMode::bf16, "bf16", linear::Format::bf16, linear::Path::base, 2.0},
    {QuantMode::int8, "int8", linear::Format::int8, linear::Path::base, 1.02},
    {QuantMode::w4a8, "w4a8", linear::Format::int4, linear::Path::w4a8, 0.56},
    {QuantMode::w4a4, "w4a4", linear::Format::int4, linear::Path::base, 0.54},
    {QuantMode::nvfp4, "nvfp4", linear::Format::nvfp4, linear::Path::base, 0.58},
}};

struct WorkloadShape {
  std::string_view label;
  int width;
  int height;
  int frames;
  std::size_t ws_base_mib;
  std::size_t ws_chunked_mib;
  std::size_t ws_tight_mib;
};

struct FamilySpec {
  std::string_view id;
  int blocks;
  std::size_t params_per_block;
  std::size_t fixed_mib;
  std::size_t aux_codec_mib;
  double block_compute_ms;
  bool supports_4bit;
  std::array<WorkloadShape, 3> shapes;
};

constexpr std::size_t h3_block_params() noexcept {
  const std::size_t h = model::hidden;
  const std::size_t f = model::ffn;
  return 4 * h * h + 3 * h * f + 6 * h * h / 4;
}

constexpr std::size_t ideogram4_block_params() noexcept {
  constexpr std::size_t d = 3584;
  constexpr std::size_t m = 10752;
  return 4 * d * d + 3 * d * m;
}

constexpr std::size_t seedvr2_7b_block_params() noexcept {
  constexpr std::size_t d = models::seedvr2::k_dim_7b;
  constexpr std::size_t m = 8192;
  return 2 * (4 * d * d + 3 * d * m);
}

constexpr std::size_t relayvsr_block_params() noexcept {
  constexpr std::size_t d = models::relayvsr::k_dit_dim;
  constexpr std::size_t m = models::relayvsr::k_dit_ffn_dim;
  return 4 * d * d + 2 * d * m;
}

constexpr std::array<FamilySpec, 6> k_families{{
    {"h3-ref2va",
     model::block_count,
     h3_block_params(),
     8,
     1800,
     8.0,
     true,
     {{{"480p_22f", 832, 480, 22, 1600, 1100, 820},
       {"720p_45f", 1280, 704, 45, 2900, 1750, 1150},
       {"1080p_73f", 1920, 1088, 73, 4400, 2400, 1500}}}},
    {"h3-fl2va",
     model::block_count,
     h3_block_params(),
     8,
     1800,
     8.0,
     true,
     {{{"480p_22f", 832, 480, 22, 1500, 1050, 780},
       {"720p_45f", 1280, 704, 45, 2750, 1650, 1100},
       {"1080p_73f", 1920, 1088, 73, 4100, 2250, 1450}}}},
    {"h3-image",
     model::block_count,
     h3_block_params(),
     8,
     800,
     5.0,
     true,
     {{{"1024_1f", 1024, 1024, 1, 1400, 950, 700},
       {"1440x2560_1f", 1440, 2560, 1, 2400, 1500, 1050},
       {"2048_1f", 2048, 2048, 1, 2700, 1650, 1150}}}},
    {"ideogram4",
     32,
     ideogram4_block_params(),
     320,
     900,
     3.5,
     false,
     {{{"1024_1f", 1024, 1024, 1, 950, 680, 480},
       {"1536_1f", 1536, 1536, 1, 1600, 1050, 720},
       {"2048_1f", 2048, 2048, 1, 2500, 1550, 980}}}},
    {"seedvr2",
     36,
     seedvr2_7b_block_params(),
     192,
     1200,
     4.5,
     false,
     {{{"720p_5f", 1280, 720, 5, 1100, 760, 520},
       {"1080p_17f", 1920, 1088, 17, 2200, 1450, 920},
       {"4k_1f", 3840, 2160, 1, 2800, 1700, 1080}}}},
    {"relayvsr",
     models::relayvsr::k_dit_depth,
     relayvsr_block_params(),
     256,
     900,
     4.0,
     false,
     {{{"720p_5f", 1280, 720, 5, 1050, 720, 480},
       {"1080p_17f", 1920, 1088, 17, 1950, 1280, 840},
       {"1080p_33f", 1920, 1088, 33, 2600, 1620, 1020}}}},
}};

gpu::Facts make_facts(const VramTier& t) noexcept {
  return {
      .cc = t.cc,
      .sms = t.sms,
      .l2 = t.l2_mib * k_mib,
      .persisting_l2_max = (t.l2_mib / 2) * k_mib,
      .smem_per_sm = std::size_t{100} << 10,
      .smem = std::size_t{99} << 10,
      .vram = t.total_gib * k_gib,
      .has_fp8 = t.cc >= 89,
      .has_fp4 = t.cc == 120 || t.cc == 121,
      .is_integrated = false,
  };
}

std::size_t block_bytes_for(const FamilySpec& fam, const QuantSpec& q) noexcept {
  const double raw = static_cast<double>(fam.params_per_block) * q.bytes_per_param;
  return (static_cast<std::size_t>(raw) + k_mib - 1) / k_mib * k_mib;
}

std::vector<vram::Option> build_options(const FamilySpec& fam, const WorkloadShape& sh,
                                        std::size_t blk_bytes) {
  const std::size_t ring_2slot = vram::sat_add(blk_bytes, blk_bytes);
  const std::size_t ring_1slot = blk_bytes;
  return {
      {.fixed_bytes = fam.fixed_mib * k_mib,
       .workspace_bytes = sh.ws_base_mib * k_mib,
       .ring_bytes = ring_2slot,
       .extra_ms = 0.0,
       .allow_graph = true},
      {.fixed_bytes = fam.fixed_mib * k_mib,
       .workspace_bytes = sh.ws_chunked_mib * k_mib,
       .ring_bytes = ring_2slot,
       .extra_ms = 2.0,
       .allow_graph = true},
      {.fixed_bytes = fam.fixed_mib * k_mib,
       .workspace_bytes = sh.ws_tight_mib * k_mib,
       .ring_bytes = ring_1slot,
       .extra_ms = 6.0,
       .non_overlap_ms = 1.5,
       .allow_graph = false},
  };
}

void test_invariant1_footprint_conservation_and_monotonicity(CheckLog& log) {
  for (const FamilySpec& fam : k_families) {
    for (const WorkloadShape& sh : fam.shapes) {
      std::array<std::array<int, k_vram_tiers.size()>, k_quants.size()> res_grid{};
      std::array<std::array<int, k_vram_tiers.size()>, k_quants.size()> fit_grid{};

      for (std::size_t qi = 0; qi < k_quants.size(); ++qi) {
        const QuantSpec& q = k_quants[qi];
        if (!fam.supports_4bit && q.mode != QuantMode::bf16 && q.mode != QuantMode::int8) continue;

        const std::size_t blk_bytes = block_bytes_for(fam, q);
        const std::vector<std::size_t> blocks(static_cast<std::size_t>(fam.blocks), blk_bytes);
        const std::size_t total_block_bytes = blk_bytes * static_cast<std::size_t>(fam.blocks);
        const std::vector<vram::Option> opts = build_options(fam, sh, blk_bytes);

        int prev_fit = 0;
        for (std::size_t vi = 0; vi < k_vram_tiers.size(); ++vi) {
          const VramTier& vt = k_vram_tiers[vi];
          const std::string tag = std::string(fam.id) + "/" + std::string(sh.label) + "/" +
                                  std::string(q.name) + "/" + std::string(vt.name);

          const std::size_t cuda_free = vt.is_wddm ? (vt.total_gib + 8) * k_gib : vt.free_mib * k_mib;
          const std::size_t nvml_free = vt.free_mib * k_mib;
          const std::size_t usable = vram::usable_from_free(cuda_free, nvml_free, true, 0, 0, 0);
          log.check(usable <= nvml_free, "inv1_vram_clamp", tag + ": usable exceeded nvml_free");
          log.check(usable == vram::budget_from_raw(nvml_free), "inv1_vram_clamp",
                    tag + ": WDDM/NVML clamp mismatch");

          const std::size_t same_opt_avail =
              vram::sat_sub(usable, vram::sat_add(fam.fixed_mib * k_mib, sh.ws_tight_mib * k_mib));
          const int fit_r = vram::fit_resident(same_opt_avail, blocks);
          log.check(fit_r >= prev_fit, "inv1_monotonic_vram",
                    tag + ": fit_resident regressed as VRAM increased");
          prev_fit = fit_r;
          fit_grid[qi][vi] = fit_r;

          const vram::Pick p = vram::pick(usable, blocks, opts, 24.0, fam.block_compute_ms);
          if (p.index >= 0) {
            const vram::Option& chosen = opts[static_cast<std::size_t>(p.index)];
            log.check(p.resident_blocks >= 0 && p.resident_blocks <= fam.blocks, "inv1_conservation",
                      tag + ": resident_blocks out of range");
            log.check(p.peak_bytes <= usable, "inv1_conservation",
                      tag + ": peak_bytes exceeded usable budget");
            const std::size_t expected_peak =
                (p.resident_blocks == fam.blocks)
                    ? vram::sat_add(vram::sat_add(chosen.fixed_bytes, total_block_bytes),
                                    chosen.workspace_bytes)
                    : vram::sat_add(vram::sat_add(chosen.fixed_bytes, chosen.workspace_bytes),
                                    vram::sat_add(chosen.ring_bytes,
                                                  static_cast<std::size_t>(p.resident_blocks) * blk_bytes));
            log.check(p.peak_bytes == expected_peak, "inv1_conservation",
                      tag + ": peak_bytes conservation equation mismatch");
          }
          res_grid[qi][vi] = p.index >= 0 ? p.resident_blocks : -1;

          const std::size_t ring_avail = same_opt_avail;
          const vram::RingPlan rp = vram::pick_ring_plan(ring_avail, blocks, blk_bytes, 24.0, fam.block_compute_ms);
          log.check(rp.resident_layers >= 0 && rp.resident_layers <= fam.blocks, "inv1_ring",
                    tag + ": ring resident_layers out of range");
          if (rp.resident_layers == fam.blocks) {
            log.check(rp.ring_slots == 0, "inv1_ring", tag + ": full resident plan wasted ring_slots");
          } else {
            log.check(rp.ring_slots == 1 || rp.ring_slots == 2, "inv1_ring",
                      tag + ": streamed plan must use 1 or 2 ring_slots");
            if (ring_avail >= blk_bytes) {
              const std::size_t ring_used =
                  (static_cast<std::size_t>(rp.resident_layers) + static_cast<std::size_t>(rp.ring_slots)) *
                  blk_bytes;
              log.check(ring_used <= ring_avail, "inv1_ring",
                        tag + ": ring plan exceeded ring_avail");
            }
          }
        }
      }

      for (std::size_t vi = 0; vi < k_vram_tiers.size(); ++vi) {
        const std::string tag = std::string(fam.id) + "/" + std::string(sh.label) + "/" +
                                std::string(k_vram_tiers[vi].name);
        const int f_bf16 = fit_grid[static_cast<std::size_t>(QuantMode::bf16)][vi];
        const int f_int8 = fit_grid[static_cast<std::size_t>(QuantMode::int8)][vi];
        const int r_bf16 = res_grid[static_cast<std::size_t>(QuantMode::bf16)][vi];
        const int r_int8 = res_grid[static_cast<std::size_t>(QuantMode::int8)][vi];
        log.check(f_int8 >= f_bf16, "inv1_monotonic_quant", tag + ": int8 fit_resident < bf16");
        if (r_bf16 >= 0) log.check(r_int8 >= 0, "inv1_monotonic_quant", tag + ": int8 infeasible when bf16 feasible");
        if (r_bf16 == fam.blocks) {
          log.check(r_int8 == fam.blocks, "inv1_monotonic_quant", tag + ": int8 dropped full residency vs bf16");
        }
        if (fam.supports_4bit) {
          const int f_w4a8 = fit_grid[static_cast<std::size_t>(QuantMode::w4a8)][vi];
          const int f_nvfp4 = fit_grid[static_cast<std::size_t>(QuantMode::nvfp4)][vi];
          const int r_w4a8 = res_grid[static_cast<std::size_t>(QuantMode::w4a8)][vi];
          const int r_nvfp4 = res_grid[static_cast<std::size_t>(QuantMode::nvfp4)][vi];
          log.check(f_w4a8 >= f_int8, "inv1_monotonic_quant", tag + ": w4a8 fit_resident < int8");
          log.check(f_nvfp4 >= f_int8, "inv1_monotonic_quant", tag + ": nvfp4 fit_resident < int8");
          if (r_int8 >= 0) {
            log.check(r_w4a8 >= 0 && r_nvfp4 >= 0, "inv1_monotonic_quant",
                      tag + ": 4-bit infeasible when int8 feasible");
          }
          if (r_int8 == fam.blocks) {
            log.check(r_w4a8 == fam.blocks && r_nvfp4 == fam.blocks, "inv1_monotonic_quant",
                      tag + ": 4-bit dropped full residency vs int8");
          }
        }
      }
    }
  }
}

void test_invariant2_feasibility_floors_and_arch_gates(CheckLog& log) {
  auto find_tier = [](std::string_view name) -> const VramTier& {
    for (const auto& t : k_vram_tiers)
      if (t.name == name) return t;
    return k_vram_tiers.back();
  };
  auto find_fam = [](std::string_view id) -> const FamilySpec& {
    for (const auto& f : k_families)
      if (f.id == id) return f;
    return k_families.front();
  };
  auto eval = [&](const FamilySpec& fam, std::size_t shape_idx, const QuantSpec& q, const VramTier& vt) {
    const std::size_t blk = block_bytes_for(fam, q);
    const std::vector<std::size_t> blocks(static_cast<std::size_t>(fam.blocks), blk);
    const std::vector<vram::Option> opts = build_options(fam, fam.shapes[shape_idx], blk);
    const std::size_t usable = vram::usable_from_free(vt.free_mib * k_mib, vt.free_mib * k_mib, true, 0, 0, 0);
    return std::pair{vram::pick(usable, blocks, opts, 24.0, fam.block_compute_ms), opts};
  };

  for (std::string_view fam_id : {"h3-ref2va", "h3-fl2va", "h3-image"}) {
    const FamilySpec& fam = find_fam(fam_id);
    const auto [p24, o24] = eval(fam, 1, k_quants[static_cast<std::size_t>(QuantMode::int8)], find_tier("24g_4090"));
    log.check(p24.index >= 0 && p24.resident_blocks == model::block_count &&
                  o24[static_cast<std::size_t>(p24.index)].allow_graph,
              "inv2_24g_h3_int8_floor",
              std::string(fam_id) + " INT8 on 24G must stay 50/50 resident with cuda_graph=ON");

    for (std::string_view t48_96 : {"48g_sm89", "96g_pro6000"}) {
      const auto [p_bf, _] = eval(fam, 1, k_quants[static_cast<std::size_t>(QuantMode::bf16)], find_tier(t48_96));
      log.check(p_bf.index >= 0 && p_bf.resident_blocks == model::block_count, "inv2_48g_96g_bf16",
                std::string(fam_id) + " BF16 on " + std::string(t48_96) + " must stay 50/50 resident");
    }

    for (QuantMode qm : {QuantMode::w4a8, QuantMode::w4a4, QuantMode::nvfp4}) {
      const auto [p16, _] = eval(fam, 1, k_quants[static_cast<std::size_t>(qm)], find_tier("16g_sm89"));
      log.check(p16.index >= 0 && p16.resident_blocks == model::block_count, "inv2_16g_4bit_floor",
                std::string(fam_id) + " 4-bit on 16G must stay 50/50 resident");
    }

    const auto [p8, o8] = eval(fam, 0, k_quants[static_cast<std::size_t>(QuantMode::int8)], find_tier("8g_sm89"));
    const auto [p12, o12] = eval(fam, 0, k_quants[static_cast<std::size_t>(QuantMode::int8)], find_tier("12g_sm89"));
    const auto [p16, o16] = eval(fam, 0, k_quants[static_cast<std::size_t>(QuantMode::int8)], find_tier("16g_sm89"));
    (void)o8;
    (void)o12;
    (void)o16;
    log.check(p8.index >= 0 && p12.index >= 0 && p16.index >= 0, "inv2_consumer_feasibility",
              std::string(fam_id) + " INT8 must remain feasible (0 OOM) on 8/12/16G");
    log.check(p16.resident_blocks > p12.resident_blocks && p12.resident_blocks > p8.resident_blocks,
              "inv2_consumer_floors",
              std::string(fam_id) + " INT8 resident blocks must strictly climb 8G < 12G < 16G");
  }

  models::ideogram4::ArchConfig ig_arch{};
  ig_arch.emb_dim = 3584;
  ig_arch.num_layers = 32;
  ig_arch.num_heads = 14;
  ig_arch.head_dim = 256;
  ig_arch.intermediate_size = 10752;
  ig_arch.adaln_dim = 2048;
  ig_arch.in_channels = 128;
  ig_arch.out_channels = 128;
  ig_arch.ref_in_channels = 512;
  ig_arch.llm_features_dim = 3584 * 13;
  const std::size_t ig_i8_1024 =
      models::ideogram4::Ideogram4Dit::estimate_vram_bytes(ig_arch, linear::Format::int8, 4096 + 256);
  const std::size_t ig_bf16_1024 =
      models::ideogram4::Ideogram4Dit::estimate_vram_bytes(ig_arch, linear::Format::bf16, 4096 + 256);
  log.check(ig_i8_1024 > 0 && ig_bf16_1024 > ig_i8_1024, "inv2_ideogram4_est",
            "Ideogram4Dit::estimate_vram_bytes must be positive and bf16 > int8");
  const std::size_t ig_vae_1024 = flux2_vae::AutoEncoder::decode_working_bytes(1024, 1024);
  const std::size_t ig_vae_2048 = flux2_vae::AutoEncoder::decode_working_bytes(2048, 2048);
  log.check(ig_vae_1024 > 0 && ig_vae_2048 >= ig_vae_1024, "inv2_ideogram4_vae",
            "Flux2 VAE decode_working_bytes must scale non-decreasingly with resolution");

  for (const VramTier& vt : k_vram_tiers) {
    const gpu::Facts f = make_facts(vt);
    const gpu::Profile prof = gpu::pick(f, {});
    log.check(prof.support == gpu::Support::tested, "inv2_gpu_pick",
              std::string(vt.name) + ": sm86/sm89/sm120 must be Support::tested");
    log.check(gpu::supported(linear::Format::bf16, linear::Path::base, f), "inv2_gpu_pick",
              std::string(vt.name) + ": bf16 must always be supported");
    log.check(gpu::supported(linear::Format::int8, linear::Path::base, f), "inv2_gpu_pick",
              std::string(vt.name) + ": int8 must always be supported");
    log.check(gpu::supported(linear::Format::int4, linear::Path::w4a8, f), "inv2_gpu_pick",
              std::string(vt.name) + ": w4a8 must always be supported");
    const bool expect_w4a4 = (vt.cc < 90);
    log.check(gpu::supported(linear::Format::int4, linear::Path::base, f) == expect_w4a4, "inv2_gpu_pick",
              std::string(vt.name) + ": w4a4 (s4x4 MMA) gate mismatch");
    const bool expect_nvfp4 = (vt.cc == 120 || vt.cc == 121);
    log.check(gpu::supported(linear::Format::nvfp4, linear::Path::base, f) == expect_nvfp4, "inv2_gpu_pick",
              std::string(vt.name) + ": nvfp4 gate mismatch");
  }
}

void test_invariant3_stage_handoff_and_host_spill(CheckLog& log) {
  struct HostCfg {
    std::string_view name;
    std::size_t total_gib;
    std::size_t avail_gib;
    bool allow_pin;
    std::size_t pin_cap_gib;
  };
  constexpr std::array<HostCfg, 6> k_hosts{{
      {"linux_16g", 16, 13, true, 12},
      {"linux_32g", 32, 27, true, 24},
      {"linux_64g", 64, 54, true, 48},
      {"linux_128g", 128, 108, true, 96},
      {"win_32g", 32, 26, true, 16},
      {"uma_128g", 128, 108, false, 0},
  }};

  text_encoder::Config qwen32{};
  qwen32.layers = 64;
  qwen32.hidden = 5120;
  qwen32.q_heads = 64;
  qwen32.kv_heads = 8;
  qwen32.head_dim = 128;
  qwen32.ffn = 25600;
  qwen32.vocab = 151936;

  constexpr std::array<text_encoder::WeightPrecision, 4> k_te_precs{{
      text_encoder::WeightPrecision::bf16,
      text_encoder::WeightPrecision::int8,
      text_encoder::WeightPrecision::w4a8,
      text_encoder::WeightPrecision::nvfp4,
  }};

  for (const VramTier& vt : k_vram_tiers) {
    const std::size_t cap = vt.total_gib * k_gib;
    const std::size_t usable_vram = vram::usable_from_free(vt.free_mib * k_mib, vt.free_mib * k_mib, true, 0, cap, 0);
    std::array<std::size_t, k_te_precs.size()> te_est{};
    for (std::size_t pi = 0; pi < k_te_precs.size(); ++pi) {
      te_est[pi] = text_encoder::estimate_vram_bytes(k_te_precs[pi], 512, 0, 0, cap, false, qwen32);
      log.check(te_est[pi] > 0, "inv3_stage_handoff", std::string(vt.name) + ": text_encoder estimate_vram_bytes == 0");
    }
    if (vt.total_gib >= 24) {
      log.check(te_est[1] <= te_est[0] && te_est[2] <= te_est[1], "inv3_stage_handoff",
                std::string(vt.name) + ": roomy VRAM text_encoder estimate must order w4a8 <= int8 <= bf16");
    }

    for (const HostCfg& hc : k_hosts) {
      const os::HostBudget hb{
          .total_bytes = hc.total_gib * k_gib,
          .avail_bytes = hc.avail_gib * k_gib,
          .pin_free_bytes = hc.pin_cap_gib * k_gib,
          .allow_pin = hc.allow_pin,
      };
      const std::size_t reserve = os::host_reserve_bytes(hb.total_bytes);
      log.check(reserve <= hb.total_bytes / 4, "inv3_host_spill",
                std::string(hc.name) + ": host reserve exceeded 25% of total RAM");

      for (std::size_t spill_gib : {std::size_t{0}, std::size_t{4}, std::size_t{12}, std::size_t{26}, std::size_t{40}}) {
        const std::size_t need = spill_gib * k_gib;
        const os::HostTier tier = os::plan_host_tier(need, need, hb);
        const bool fits_ram = hb.avail_bytes > reserve && need <= (hb.avail_bytes - reserve);
        log.check((tier != os::HostTier::disk) == fits_ram, "inv3_host_spill",
                  std::string(hc.name) + "/" + std::to_string(spill_gib) + "g: tier/disk mismatch");
        if (!hc.allow_pin) {
          log.check(tier != os::HostTier::host_pinned, "inv3_host_spill",
                    std::string(hc.name) + ": UMA/no-pin host planned host_pinned");
        }
        if (tier == os::HostTier::host_pinned) {
          log.check(need <= hb.pin_free_bytes, "inv3_host_spill",
                    std::string(hc.name) + ": host_pinned exceeded pin_free_bytes");
        }
      }

      for (bool preload : {false, true}) {
        for (bool oneshot : {false, true}) {
          const std::size_t aux_ram = 8 * k_gib;
          const vram::CodecRetain ret = vram::eval_codec_retention(aux_ram, hb, usable_vram, preload, oneshot);
          if (oneshot) {
            log.check(ret == vram::CodecRetain::oneshot, "inv3_codec_retain",
                      "oneshot must always return CodecRetain::oneshot");
          } else if (os::plan_host_tier(aux_ram, 0, hb) == os::HostTier::disk) {
            log.check(ret == vram::CodecRetain::host_ram_insufficient, "inv3_codec_retain",
                      "insufficient RAM must return host_ram_insufficient");
          } else if (!preload && usable_vram < vram::sat_add(vram::k_max_safety_bytes, vram::k_max_safety_bytes)) {
            log.check(ret == vram::CodecRetain::vram_tight, "inv3_codec_retain",
                      "tight VRAM without preload must return vram_tight");
          } else {
            log.check(ret == vram::CodecRetain::keep, "inv3_codec_retain",
                      "ample RAM+VRAM or preload must keep codec");
          }
        }
      }
    }
  }
}

void test_invariant4_h3_geometry_and_windowing(CheckLog& log) {
  struct GeoCase {
    std::string_view name;
    int width;
    int height;
    int frames;
    int win_frames;
    int overlap_frames;
    bool is_image;
  };
  constexpr std::array<GeoCase, 9> k_cases{{
      {"img_1024", 1024, 1024, 1, 0, 0, true},
      {"img_1440x2560", 1440, 2560, 1, 0, 0, true},
      {"vid_480p_22f", 832, 480, 22, 0, 0, false},
      {"vid_720p_45f", 1280, 704, 45, 0, 0, false},
      {"vid_720p_73f_win", 1280, 704, 73, 45, 13, false},
      {"vid_720p_121f_win", 1280, 704, 121, 45, 13, false},
      {"vid_1080p_73f_win", 1920, 1088, 73, 37, 9, false},
      {"vid_720p_241f_win", 1280, 704, 241, 61, 17, false},
      {"vid_auto_mp_73f", 0, 0, 73, 45, 13, false},
  }};

  for (const GeoCase& gc : k_cases) {
    tela_inputs in{};
    in.width = gc.width;
    in.height = gc.height;
    in.frames = gc.frames;
    in.prompt = "matrix geometry probe";
    engine::PackSettings ps;
    ps.is_image_model = gc.is_image;
    ps.audio_mode = gc.is_image ? engine::AudioMode::none : engine::AudioMode::generate;
    const engine::Geometry g = engine::geometry(in, ps);
    const std::string tag = std::string(gc.name);

    log.check(g.width > 0 && g.height > 0 && (g.width % 32) == 0 && (g.height % 32) == 0, "inv4_geometry",
              tag + ": output WxH must be positive multiples of 32");
    log.check(g.video_t >= 1, "inv4_geometry", tag + ": video_t must be >= 1");
    log.check(gc.is_image ? (g.video_t == 1 && g.audio_t == 0) : (g.audio_t > 0), "inv4_geometry",
              tag + ": audio_t / video_t mismatch for modality");

    const engine::WindowPlan wp =
        engine::plan_windows(g.video_t, g.audio_t, 0, gc.win_frames, gc.overlap_frames);
    log.check(!wp.windows.empty(), "inv4_windowing", tag + ": window plan is empty");
    log.check(wp.windows.front().video_begin == 0, "inv4_windowing", tag + ": first window must start at 0");
    log.check(wp.windows.back().video_begin + wp.windows.back().video_len == g.video_t, "inv4_windowing",
              tag + ": last window must cover end of video_t");

    std::vector<double> cov(static_cast<std::size_t>(g.video_t), 0.0);
    for (std::size_t wi = 0; wi < wp.windows.size(); ++wi) {
      const engine::Window& w = wp.windows[wi];
      log.check(w.video_len > 0 && w.video_begin >= 0 && w.video_begin + w.video_len <= g.video_t, "inv4_windowing",
                tag + ": window span out of bounds");
      log.check(w.video_weights.size() == static_cast<std::size_t>(w.video_len), "inv4_windowing",
                tag + ": video_weights size mismatch");
      if (wi > 0) {
        log.check(w.video_begin > wp.windows[wi - 1].video_begin &&
                      w.video_begin <= wp.windows[wi - 1].video_begin + wp.windows[wi - 1].video_len,
                  "inv4_windowing", tag + ": non-monotonic or gapped windows");
      }
      for (int j = 0; j < w.video_len; ++j) {
        const float wt = w.video_weights[static_cast<std::size_t>(j)];
        log.check(std::isfinite(wt) && wt >= 0.f && wt <= 1.0001f, "inv4_windowing",
                  tag + ": invalid pyramid weight");
        cov[static_cast<std::size_t>(w.video_begin + j)] += static_cast<double>(wt);
      }
      const engine::WindowTokenEstimate est = engine::estimate_window_tokens(g, {}, w.video_len);
      log.check(engine::window_tokens_fit_int(est), "inv4_windowing", tag + ": token estimate overflowed int32");
    }
    for (int t = 0; t < g.video_t; ++t) {
      log.check(cov[static_cast<std::size_t>(t)] > 0.0, "inv4_windowing",
                tag + ": uncovered video latent frame " + std::to_string(t));
    }

    const engine::WindowSchedule ws =
        engine::resolve_window_schedule({.mode = engine::WindowBlendMode::auto_}, 6, false);
    const std::vector<engine::WindowPins> pins = engine::plan_window_pins(wp, ws);
    log.check(pins.size() == wp.windows.size(), "inv4_windowing", tag + ": pin count != window count");
  }
}

void test_invariant5_cache_and_blob_eviction(CheckLog& log) {
  int prompt_calls = 0;
  int sheet_calls = 0;
  engine::Encoders enc{};
  enc.prompt = [&](const tela_inputs& in, const engine::Geometry&) {
    ++prompt_calls;
    engine::Prompt p;
    const std::size_t len = std::max<std::size_t>(4, std::string_view(in.prompt ? in.prompt : "").size());
    p.tags.assign(len, 1);
    p.states.resize(len * model::text_dim, __float2bfloat16_rn(0.125f));
    return p;
  };
  enc.sheets = [&](const tela_inputs&, const engine::Geometry& g) {
    ++sheet_calls;
    const int sh = g.sheets[0].height / 16;
    const int sw = g.sheets[0].width / 16;
    return std::vector<engine::Sheet>{{std::vector<float>(std::size_t(24) * sh * sw, 0.25f), sh, sw}};
  };

  engine::Cache cache("ckpt_a|int8", enc);
  std::vector<std::uint8_t> rgb_a(64 * 64 * 3, 42);
  std::vector<std::uint8_t> rgb_b(64 * 64 * 3, 99);
  tela_inputs in{};
  in.width = 128;
  in.height = 128;
  in.frames = 1;
  in.prompt = "first prompt";
  in.sheet = rgb_a.data();
  in.sheet_width = 64;
  in.sheet_height = 64;
  engine::PackSettings ps;
  ps.is_image_model = true;
  ps.audio_mode = engine::AudioMode::none;
  const engine::Geometry g = engine::geometry(in, ps);

  const auto r1 = cache.refresh(in, g);
  log.check(!r1.is_hit && prompt_calls == 1 && sheet_calls == 1, "inv5_cache",
            "cold refresh must miss and run both encoders once");
  const auto r2 = cache.refresh(in, g);
  log.check(r2.is_hit && prompt_calls == 1 && sheet_calls == 1, "inv5_cache",
            "identical repeat must hit with 0 encoder calls");

  in.prompt = "second prompt";
  const auto r3 = cache.refresh(in, g);
  log.check(!r3.is_hit && prompt_calls == 2 && sheet_calls == 1, "inv5_cache",
            "prompt change must invalidate prompt only and preserve sheet");

  in.sheet = rgb_b.data();
  const auto r4 = cache.refresh(in, g);
  log.check(!r4.is_hit && prompt_calls == 3 && sheet_calls == 2, "inv5_cache",
            "sheet change must invalidate sheet and prompt (multimodal VLM)");

  check::ScratchDir scratch("release_matrix_blobs");
  constexpr std::size_t k_blob_cap = 24 * 1024;
  const BlobStore store(scratch.dir, engine::k_prompt_blob_version, k_blob_cap);
  const std::vector<std::byte> payload(10 * 1024, std::byte{0x5A});
  auto hex_key = [](int idx) {
    char buf[65];
    std::snprintf(buf, sizeof(buf), "%064x", idx);
    return std::string(buf);
  };
  for (int i = 1; i <= 6; ++i) {
    store.store(hex_key(i), payload);
  }
  std::size_t total_disk = 0;
  std::size_t file_count = 0;
  for (const auto& entry : fs::directory_iterator(scratch.dir)) {
    if (entry.is_regular_file() && entry.path().extension() == ".blob") {
      total_disk += static_cast<std::size_t>(entry.file_size());
      ++file_count;
    }
  }
  log.check(total_disk <= k_blob_cap, "inv5_blob_eviction",
            "BlobStore exceeded cap (" + std::to_string(total_disk) + " > " + std::to_string(k_blob_cap) + ")");
  log.check(file_count >= 1 && file_count <= 2, "inv5_blob_eviction",
            "BlobStore must evict old blobs to stay within cap while retaining newest");
  std::vector<std::byte> loaded;
  log.check(store.load(hex_key(6), loaded) && loaded.size() == payload.size(), "inv5_blob_eviction",
            "BlobStore newest entry must remain readable after eviction");
}

}

int main() {
  return check::run("release_matrix", [] {
    CheckLog log;
    test_invariant1_footprint_conservation_and_monotonicity(log);
    test_invariant2_feasibility_floors_and_arch_gates(log);
    test_invariant3_stage_handoff_and_host_spill(log);
    test_invariant4_h3_geometry_and_windowing(log);
    test_invariant5_cache_and_blob_eviction(log);

    std::printf("[release_matrix] total_checks=%zu failures=%zu\n", log.total_checks, log.failures.size());
    if (!log.failures.empty()) {
      const std::size_t shown = std::min<std::size_t>(log.failures.size(), 25);
      for (std::size_t i = 0; i < shown; ++i) {
        std::fprintf(stderr, "  FAIL [%s] %s\n", log.failures[i].section.c_str(), log.failures[i].message.c_str());
      }
      check::require(false, "release_matrix recorded " + std::to_string(log.failures.size()) + " invariant failures");
    }
    check::require(log.total_checks >= 2000, "release_matrix must exercise >= 2000 coupled invariant checks");
  });
}
