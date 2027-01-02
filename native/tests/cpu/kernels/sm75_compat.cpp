#include "common/test_support.h"
#include "gpu/profile.h"
#include "gpu/seppia.h"
#include "kernels/common/seppia_caps.h"
#include "kernels/linear/convrot.h"
#include "kernels/linear/ext.h"
#include "kernels/moe/moe.h"
#include "models/magi2/dit.h"

#include <seppia_shim/dense.h>
#include <seppia_shim/gdn.h>
#include <seppia_shim/moe.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace {

using namespace tela;
using check::require;
namespace sw = seppia::weights;
namespace smoe = seppia::kernels::moe;

bool mentions_sm80(const std::string& msg) noexcept {
  return msg.find("sm_80") != std::string::npos || msg.find("Ampere") != std::string::npos;
}

seppia::gpu::Facts make_seppia_facts(int cc, bool has_fp8, bool has_block_scaled) noexcept {
  seppia::gpu::Facts f{};
  f.cc_major = cc / 10;
  f.cc_minor = cc % 10;
  f.sms = (cc == 75) ? 68 : (cc == 86 ? 82 : (cc == 89 ? 128 : 170));
  f.smem_per_sm_bytes = (cc == 75) ? 65536 : 102400;
  f.smem_block_bytes = 49152;
  f.smem_block_optin_bytes = (cc == 75) ? 65536 : 101376;
  f.has_fp8 = has_fp8;
  f.has_block_scaled_mma = has_block_scaled;
  return f;
}

smoe::LaunchConfig make_moe_cfg(int cc, bool has_fp8, bool has_block_scaled) noexcept {
  smoe::LaunchConfig cfg{};
  cfg.cc = cc;
  cfg.sms = (cc == 75) ? 68 : (cc == 86 ? 82 : (cc == 89 ? 128 : 170));
  cfg.smem_block_optin_bytes = (cc == 75) ? 65536 : 101376;
  cfg.has_fp8 = has_fp8;
  cfg.block_scaled_mma = has_block_scaled;
  return cfg;
}

gpu::Profile make_gpu_profile(int cc) noexcept {
  gpu::Profile p{};
  p.facts.cc = cc;
  p.facts.sms = (cc == 75) ? 68 : 82;
  p.facts.l2 = 6u << 20;
  p.facts.smem_per_sm = (cc == 75) ? 65536 : 102400;
  p.facts.smem = (cc == 75) ? 65536 : 101376;
  p.facts.vram = 12ull << 30;
  p.facts.has_fp8 = (cc >= 89);
  p.facts.has_fp4 = (cc >= 120);
  return p;
}

void test_seppia_caps_contract() {
  constexpr bool k_compiled = (TELA_HAVE_SEPPIA_KERNELS != 0);
  require(kernels::seppia_kernels_compiled() == k_compiled,
          "seppia_kernels_compiled() must match TELA_HAVE_SEPPIA_KERNELS");
  require(!kernels::has_seppia_kernels(75), "has_seppia_kernels(75) must be false");
  require(!kernels::has_seppia_kernels(79), "has_seppia_kernels(79) must be false");
  for (const int cc : {80, 86, 89, 120}) {
    require(kernels::has_seppia_kernels(cc) == k_compiled,
            "has_seppia_kernels(" + std::to_string(cc) + ") mismatch");
  }

  const std::string err75 = check::error_of([] { kernels::require_seppia_kernels(75, "probe_op"); });
  require(mentions_sm80(err75) && err75.find("probe_op") != std::string::npos,
          "require_seppia_kernels(75) must name op and Ampere/sm_80+");

  const std::string err86 = check::error_of([] { kernels::require_seppia_kernels(86, "probe_op"); });
  if (k_compiled) {
    require(err86.empty(), "require_seppia_kernels(86) must pass when seppia kernels are compiled");
  } else {
    require(mentions_sm80(err86) && err86.find("probe_op") != std::string::npos,
            "require_seppia_kernels(86) must fail mentioning Ampere/sm_80+ when compiled without seppia kernels");
  }
}

void test_dense_ext_matrix() {
  static constexpr std::uint64_t k_dummy_data = 0;
  static constexpr float k_dummy_scale = 1.0f;
  static constexpr std::uint8_t k_dummy_u8 = 0;
  const bool seppia_on = kernels::seppia_kernels_compiled();

  struct ArchCase {
    const char* name;
    seppia::gpu::Facts facts;
  };
  const std::array<ArchCase, 5> arches{{
      {"sm_75", make_seppia_facts(75, false, false)},
      {"sm_80", make_seppia_facts(80, false, false)},
      {"sm_86", make_seppia_facts(86, false, false)},
      {"sm_89", make_seppia_facts(89, true, false)},
      {"sm_120", make_seppia_facts(120, true, true)},
  }};

  constexpr int k_rows = 256;
  constexpr int k_cols = 512;
  constexpr int k_m = 64;

  for (const ArchCase& arch : arches) {
    const bool expect_seppia = seppia_on && arch.facts.cc() >= kernels::k_seppia_min_cc;

    for (const auto& [fmt_name, fmt] : sw::k_quant_format_names) {
      linear::ext::Weight w{};
      w.dense.data = &k_dummy_data;
      w.dense.rows = k_rows;
      w.dense.cols = k_cols;
      w.dense.format = fmt;
      w.dense.layout = sw::DenseLayout::row_major;
      w.dense.global_scale = 1.0f;
      if (fmt == sw::QuantFormat::int4) {
        w.dense.group_elems = 128;
        w.dense.scales = &k_dummy_scale;
      } else if (fmt == sw::QuantFormat::exl3) {
        w.dense.exl3_bits = 4;
        w.dense.exl3_codebook = static_cast<std::uint8_t>(sw::Exl3Codebook::mcg);
        w.dense.exl3_flags = sw::k_exl3_flag_strips;
        w.dense.scales = &k_dummy_scale;
      } else if (fmt != sw::QuantFormat::bf16) {
        const sw::FormatSpec spec = sw::format_spec(fmt);
        if (spec.needs_scales || fmt == sw::QuantFormat::int8 || fmt == sw::QuantFormat::fp8 ||
            sw::has_cap(spec.caps, sw::QuantCap::dense_tail_cols)) {
          w.dense.scales = &k_dummy_scale;
        }
      }

      const linear::ext::DensePath picked = linear::ext::pick_dense_path(arch.facts, w, k_m);
      const bool sup = linear::ext::supports_dense(arch.facts, w, k_m);
      const std::size_t ws = linear::ext::workspace_bytes(arch.facts, w, k_m);
      require(sup == (picked != linear::ext::DensePath::none),
              std::string("supports_dense disagrees with pick_dense_path on ") + arch.name + "/" +
                  std::string(fmt_name));

      const bool has_dense_role = sw::has_role(fmt, sw::Role::dense);
      if (!has_dense_role) {
        require(picked == linear::ext::DensePath::none && ws == 0u,
                std::string("non-dense format must return none on ") + arch.name + "/" + std::string(fmt_name));
        continue;
      }
      if (fmt == sw::QuantFormat::bf16) {
        require(picked == linear::ext::DensePath::bf16 && ws == 0u,
                std::string("bf16 dense must work on ") + arch.name);
        continue;
      }
      if (fmt == sw::QuantFormat::int8) {
        require(picked == linear::ext::DensePath::int8_w8a16 && ws > 0u,
                std::string("int8_w8a16 dense must work on ") + arch.name);
        w.convrot_groupsize = linear::convrot::k_group_size;
        require(linear::ext::pick_dense_path(arch.facts, w, k_m) == linear::ext::DensePath::int8_convrot &&
                    linear::ext::workspace_bytes(arch.facts, w, k_m) > 0u,
                std::string("int8_convrot dense must work on ") + arch.name);
        continue;
      }

      if (!expect_seppia) {
        require(picked == linear::ext::DensePath::none && ws == 0u,
                std::string("seppia dense format must be rejected on ") + arch.name + "/" + std::string(fmt_name));
      } else if (fmt == sw::QuantFormat::q8_0) {
        require(picked == linear::ext::DensePath::q8_tc && ws > 0u,
                std::string("q8_0 must pick q8_tc on ") + arch.name);
      } else if (fmt == sw::QuantFormat::exl3) {
        require(picked == linear::ext::DensePath::exl3_native || picked == linear::ext::DensePath::none,
                std::string("exl3 dense path check on ") + arch.name);
      } else {
        require(picked == linear::ext::DensePath::dequant_bf16 && ws > 0u,
                std::string("seppia dequant format must pick dequant_bf16 on ") + arch.name + "/" +
                    std::string(fmt_name));
      }
    }

    // asym_w4a8 with convrot=256 (first-party) vs convrot=0 (seppia quantize_int8).
    linear::ext::Weight asym{};
    asym.is_asym_w4a8 = true;
    asym.asym.codes = &k_dummy_u8;
    asym.asym.codebook = &k_dummy_scale;
    asym.asym.s_channel = &k_dummy_scale;
    asym.asym.s_rel = &k_dummy_u8;
    asym.asym.rows = k_rows;
    asym.asym.cols = k_cols;
    asym.asym.group_size = 16;
    asym.asym.bits = 4;

    asym.asym.convrot_groupsize = linear::convrot::k_group_size;
    require(linear::ext::pick_dense_path(arch.facts, asym, k_m) == linear::ext::DensePath::asym_w4a8 &&
                linear::ext::supports_dense(arch.facts, asym, k_m) &&
                linear::ext::workspace_bytes(arch.facts, asym, k_m) > 0u,
            std::string("asym_w4a8(convrot=256) must work on ") + arch.name);

    asym.asym.convrot_groupsize = 0;
    const linear::ext::DensePath asym_plain = linear::ext::pick_dense_path(arch.facts, asym, k_m);
    const std::size_t asym_plain_ws = linear::ext::workspace_bytes(arch.facts, asym, k_m);
    if (expect_seppia) {
      require(asym_plain == linear::ext::DensePath::asym_w4a8 && asym_plain_ws > 0u,
              std::string("asym_w4a8(convrot=0) must work on ") + arch.name);
    } else {
      require(asym_plain == linear::ext::DensePath::none && asym_plain_ws == 0u,
              std::string("asym_w4a8(convrot=0) must be rejected without seppia kernels on ") + arch.name);
    }
  }
}

void test_moe_matrix() {
  static constexpr std::uint64_t k_dummy_data = 0;
  static constexpr float k_dummy_scale = 1.0f;
  static constexpr std::uint8_t k_dummy_u8 = 0;
  const bool seppia_on = kernels::seppia_kernels_compiled();

  struct ArchCase {
    const char* name;
    smoe::LaunchConfig cfg;
  };
  const std::array<ArchCase, 4> arches{{
      {"sm_75", make_moe_cfg(75, false, false)},
      {"sm_86", make_moe_cfg(86, false, false)},
      {"sm_89", make_moe_cfg(89, true, false)},
      {"sm_120", make_moe_cfg(120, true, true)},
  }};

  const sw::MoeShape shape{
      .hidden = 512,
      .inter = 512,
      .experts = 8,
      .top_k = 2,
      .act = seppia::Activation::swiglu,
  };

  const std::array<sw::QuantFormat, 8> seppia_fmts = {
      sw::QuantFormat::bf16,
      sw::QuantFormat::fp8,
      sw::QuantFormat::int8,
      sw::QuantFormat::q8_0,
      sw::QuantFormat::exl3,
      sw::QuantFormat::nvfp4,
      sw::QuantFormat::mxfp4,
      sw::QuantFormat::mxfp8,
  };

  for (const ArchCase& arch : arches) {
    const bool expect_seppia = seppia_on && arch.cfg.cc >= kernels::k_seppia_min_cc;

    // First-party asym_w4a8 convrot=256 works on sm_75 and Ampere+; convrot=0 requires seppia quantize_int8.
    kernels::moe::AllQuantExpert asym{};
    asym.w13_is_asym_w4a8 = true;
    asym.w2_is_asym_w4a8 = true;
    asym.asym.w13_codes = &k_dummy_u8;
    asym.asym.w13_codebook = &k_dummy_scale;
    asym.asym.w13_s_channel = &k_dummy_scale;
    asym.asym.w13_s_rel = &k_dummy_u8;
    asym.asym.w2_codes = &k_dummy_u8;
    asym.asym.w2_codebook = &k_dummy_scale;
    asym.asym.w2_s_channel = &k_dummy_scale;
    asym.asym.w2_s_rel = &k_dummy_u8;
    asym.asym.group_size = 16;
    asym.asym.w13_bits = 4;
    asym.asym.w2_bits = 4;
    asym.asym.gate_up = sw::GateUpLayout::split;

    asym.asym.convrot_groupsize = linear::convrot::k_group_size;
    require(kernels::moe::pick_up_path(arch.cfg, asym, shape) == kernels::moe::MoePath::asym_w4a8 &&
                kernels::moe::pick_down_path(arch.cfg, asym, shape) == kernels::moe::MoePath::asym_w4a8 &&
                kernels::moe::supports_all_quant(arch.cfg, asym, shape),
            std::string("moe asym_w4a8(convrot=256) must work on ") + arch.name);
    kernels::moe::validate(arch.cfg, asym, shape);

    asym.asym.convrot_groupsize = 0;
    const bool asym0_sup = kernels::moe::supports_all_quant(arch.cfg, asym, shape);
    require(asym0_sup == expect_seppia, std::string("moe asym_w4a8(convrot=0) mismatch on ") + arch.name);
    if (!expect_seppia) {
      const std::string err = check::error_of([&] { kernels::moe::validate(arch.cfg, asym, shape); });
      require(mentions_sm80(err), std::string("moe validate(asym convrot=0) error must mention sm_80 on ") + arch.name);
    }

    for (const sw::QuantFormat fmt : seppia_fmts) {
      kernels::moe::AllQuantExpert ex{};
      ex.seppia.w13 = &k_dummy_data;
      ex.seppia.w13_scale = &k_dummy_scale;
      ex.seppia.w2 = &k_dummy_data;
      ex.seppia.w2_scale = &k_dummy_scale;
      ex.seppia.w13_format = fmt;
      ex.seppia.w2_format = fmt;
      ex.seppia.gate_up = sw::GateUpLayout::split;
      ex.seppia.w13_layout = sw::ExpertLayout::row_major;
      ex.seppia.w2_layout = sw::ExpertLayout::row_major;
      if (fmt == sw::QuantFormat::exl3) {
        ex.seppia.exl3_w13_bits = 4;
        ex.seppia.exl3_w2_bits = 4;
        ex.seppia.exl3_codebook = static_cast<std::uint8_t>(sw::Exl3Codebook::mcg);
        ex.seppia.exl3_flags = sw::k_exl3_flag_moe_strips | sw::k_exl3_flag_shared_w13_suh;
        ex.seppia.w13_svh = &k_dummy_scale;
        ex.seppia.w2_svh = &k_dummy_scale;
      }

      const kernels::moe::MoePath up = kernels::moe::pick_up_path(arch.cfg, ex, shape);
      const kernels::moe::MoePath dn = kernels::moe::pick_down_path(arch.cfg, ex, shape);
      const bool sup = kernels::moe::supports_all_quant(arch.cfg, ex, shape);
      require(sup == (up != kernels::moe::MoePath::none && dn != kernels::moe::MoePath::none),
              "supports_all_quant disagrees with pick_up/down_path");

      if (!expect_seppia) {
        require(up == kernels::moe::MoePath::none && dn == kernels::moe::MoePath::none,
                std::string("seppia MoE format must return none on ") + arch.name);
        const std::string err = check::error_of([&] { kernels::moe::validate(arch.cfg, ex, shape); });
        require(mentions_sm80(err), std::string("moe::validate must mention sm_80/Ampere on ") + arch.name);
      } else if (fmt == sw::QuantFormat::bf16 || fmt == sw::QuantFormat::int8 || fmt == sw::QuantFormat::q8_0 ||
                 fmt == sw::QuantFormat::exl3) {
        require(sup, std::string("seppia MoE format must be supported on ") + arch.name);
        kernels::moe::validate(arch.cfg, ex, shape);
      }
    }
  }
}

void test_magi2_dit_prepare_layout_guard_preserves_state() {
  models::magi2::Dit dit;
  dit.set_cuda_graph(plan::CudaGraph::off);
  dit.set_step_context(3, 16);

  const bool before_layout = dit.has_layout();
  const bool before_loaded = dit.is_loaded();
  const std::size_t before_vram = dit.vram_bytes();
  const std::uint64_t before_lora_gen = dit.lora_generation();
  const int before_moe_chunk = dit.moe_token_chunk();
  const int before_captures = dit.graph_captures();
  const int before_replays = dit.graph_replays();

  const models::magi2::WeightLoadOptions opts{};
  const gpu::Profile profile_sm75 = make_gpu_profile(75);
  const std::string err = check::error_of([&] {
    dit.prepare_layout("nonexistent_sm75_probe.safetensors", opts, profile_sm75, {});
  });
  require(mentions_sm80(err), "Dit::prepare_layout on sm_75 must fail mentioning sm_80/Ampere before disk I/O");
  require(err.find("nonexistent_sm75_probe") == std::string::npos,
          "Dit::prepare_layout on sm_75 must fail BEFORE touching checkpoint file");

  require(dit.has_layout() == before_layout, "Dit::prepare_layout rejection must preserve has_layout()");
  require(dit.is_loaded() == before_loaded, "Dit::prepare_layout rejection must preserve is_loaded()");
  require(dit.vram_bytes() == before_vram, "Dit::prepare_layout rejection must preserve vram_bytes()");
  require(dit.lora_generation() == before_lora_gen, "Dit::prepare_layout rejection must preserve lora_generation()");
  require(dit.moe_token_chunk() == before_moe_chunk, "Dit::prepare_layout rejection must preserve moe_token_chunk()");
  require(dit.graph_captures() == before_captures, "Dit::prepare_layout rejection must preserve graph_captures()");
  require(dit.graph_replays() == before_replays, "Dit::prepare_layout rejection must preserve graph_replays()");
}

#if !TELA_HAVE_SEPPIA_KERNELS
void test_stubbed_seppia_symbols() {
  namespace sdn = seppia::kernels::dense;
  namespace sgd = seppia::kernels::gdn;

  const sw::Dense d{};
  const seppia::gpu::Facts f = make_seppia_facts(89, true, false);
  const sw::Expert ex{};
  const sw::MoeShape sh{.hidden = 512, .inter = 512, .experts = 8, .top_k = 2};
  const smoe::LaunchConfig cfg = make_moe_cfg(89, true, false);
  const sgd::Shape gdn_sh{};

  static_assert(noexcept(sdn::exl3_supports_gemv(d, 1)));
  static_assert(noexcept(sdn::exl3_gemv_scratch_bytes(1, d, 82, 0)));
  static_assert(noexcept(sdn::supports_q8_tc_gemm(d, 64, f)));
  static_assert(noexcept(smoe::exl3_prefill_v2_supported(ex, sh)));
  static_assert(noexcept(smoe::wgemm_nvfp4_supported(sw::QuantFormat::nvfp4, sw::GateUpLayout::split, true, cfg, sh)));
  static_assert(noexcept(smoe::wgemm_mxfp4_supported(sw::QuantFormat::mxfp4, sw::GateUpLayout::split, true, cfg, sh)));
  static_assert(
      noexcept(smoe::wgemm_mxfp8_120a_supported(sw::QuantFormat::mxfp8, sw::GateUpLayout::split, true, cfg, sh)));
  static_assert(noexcept(smoe::wgemm_fp8_supported(sw::QuantFormat::fp8, sw::GateUpLayout::split, true, cfg, sh)));
  static_assert(noexcept(smoe::wgemm_int8_supported(sw::QuantFormat::int8, sw::GateUpLayout::split, true, cfg, sh)));
  static_assert(noexcept(smoe::wgemm_q8_supported(sw::QuantFormat::q8_0, sw::GateUpLayout::split, true, cfg, sh)));
  static_assert(noexcept(sgd::prefill_conv_workspace_bytes(gdn_sh, 16)));

  require(!sdn::exl3_supports_gemv(d, 1), "stub exl3_supports_gemv must return false");
  require(sdn::exl3_gemv_scratch_bytes(1, d, 82, 0) == 0u, "stub exl3_gemv_scratch_bytes must return 0");
  require(!sdn::supports_q8_tc_gemm(d, 64, f), "stub supports_q8_tc_gemm must return false");
  require(!smoe::exl3_prefill_v2_supported(ex, sh), "stub exl3_prefill_v2_supported must return false");
  require(!smoe::wgemm_nvfp4_supported(sw::QuantFormat::nvfp4, sw::GateUpLayout::split, true, cfg, sh),
          "stub wgemm_nvfp4_supported must return false");
  require(!smoe::wgemm_mxfp4_supported(sw::QuantFormat::mxfp4, sw::GateUpLayout::split, true, cfg, sh),
          "stub wgemm_mxfp4_supported must return false");
  require(!smoe::wgemm_mxfp8_120a_supported(sw::QuantFormat::mxfp8, sw::GateUpLayout::split, true, cfg, sh),
          "stub wgemm_mxfp8_120a_supported must return false");
  require(!smoe::wgemm_fp8_supported(sw::QuantFormat::fp8, sw::GateUpLayout::split, true, cfg, sh),
          "stub wgemm_fp8_supported must return false");
  require(!smoe::wgemm_int8_supported(sw::QuantFormat::int8, sw::GateUpLayout::split, true, cfg, sh),
          "stub wgemm_int8_supported must return false");
  require(!smoe::wgemm_q8_supported(sw::QuantFormat::q8_0, sw::GateUpLayout::split, true, cfg, sh),
          "stub wgemm_q8_supported must return false");
  require(sgd::prefill_conv_workspace_bytes(gdn_sh, 16) == 0u, "stub prefill_conv_workspace_bytes must return 0");

  auto expect_stub_throw = [](const char* label, auto&& fn) {
    const std::string err = check::error_of(fn);
    require(mentions_sm80(err), std::string("stub ") + label + " must throw mentioning sm_80/Ampere");
  };

  expect_stub_throw("dense::quantize_act_int8",
                    [&] { sdn::quantize_act_int8(nullptr, 1, 1, 1, 16, nullptr, nullptr, nullptr); });
  expect_stub_throw("dense::dequant_rows", [&] { sdn::dequant_rows(d, nullptr, nullptr); });
  expect_stub_throw("dense::exl3_repack_strips_batched",
                    [&] { sdn::exl3_repack_strips_batched(nullptr, nullptr, 1, 128, 128, 4, nullptr); });
  expect_stub_throw("dense::q8_tc_gemm", [&] {
    const sdn::Q8TcGemm args{};
    sdn::q8_tc_gemm(args, f, nullptr);
  });
  expect_stub_throw("moe::route", [&] {
    const smoe::RouteWork rw{};
    smoe::route(nullptr, 1, rw, nullptr);
  });
  expect_stub_throw("moe::combine", [&] { smoe::combine(nullptr, nullptr, 1, nullptr, nullptr, sh); });
  expect_stub_throw("moe::quantize_int8", [&] { smoe::quantize_int8(nullptr, 1, 16, nullptr, nullptr, nullptr); });
  expect_stub_throw("moe::wgemm_gate_up", [&] {
    const smoe::RouteWork rw{};
    smoe::wgemm_gate_up(ex, nullptr, 1, rw, nullptr, cfg, nullptr);
  });
  expect_stub_throw("moe::wgemm_down", [&] {
    const smoe::RouteWork rw{};
    smoe::wgemm_down(ex, nullptr, 1, rw, nullptr, cfg, nullptr);
  });
  expect_stub_throw("gdn::prefill_conv", [&] {
    const sgd::PrefillConvArgs pa{};
    sgd::prefill_conv(gdn_sh, pa, nullptr);
  });
  expect_stub_throw("gdn::rms_norm_gated_sigmoid_strided", [&] {
    sgd::rms_norm_gated_sigmoid_strided(nullptr, nullptr, 0, nullptr, 1, 1, 128, 1e-6f, nullptr, nullptr);
  });
}
#endif

}  // namespace

int main() {
  return check::run("sm75_compat", [] {
    test_seppia_caps_contract();
    test_dense_ext_matrix();
    test_moe_matrix();
    test_magi2_dit_prepare_layout_guard_preserves_state();
#if !TELA_HAVE_SEPPIA_KERNELS
    test_stubbed_seppia_symbols();
#endif
    std::printf("sm75_compat: PASS (TELA_HAVE_SEPPIA_KERNELS=%d)\n", TELA_HAVE_SEPPIA_KERNELS);
  });
}
