#include "check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "gpu/profile.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

using namespace h3;
namespace fs = std::filesystem;

namespace {

gpu::Facts facts(int cc, int sms, std::size_t l2_mib, std::size_t vram_gib) {
  return {.cc = cc, .sms = sms, .l2 = l2_mib << 20, .smem_per_sm = 100 << 10, .smem = 99 << 10, .vram = vram_gib << 30, .has_fp8 = cc >= 89};
}

void write_tiny_st(const fs::path& path, const std::vector<std::string>& names) {
  const std::vector<float> dummy = {1.0f, 2.0f};
  std::vector<std::pair<std::string, TensorView>> views;
  views.reserve(names.size());
  for (const std::string& n : names) {
    views.push_back({n, TensorView{Dtype::f32, {2}, reinterpret_cast<const std::byte*>(dummy.data()),
                                   dummy.size() * sizeof(float)}});
  }
  write_safetensors(path, views);
}

}

int main() {
  return check::run("gpu_pick", [] {
    const gpu::Facts rtx3090 = facts(86, 82, 6, 24);
    const gpu::Facts rtx4090 = facts(89, 128, 72, 24);
    const gpu::Facts h100 = facts(90, 132, 50, 80);
    const gpu::Facts rtx5090 = facts(120, 170, 96, 32);
    const gpu::Facts gb10 = facts(121, 48, 24, 128);

    struct Row {
      const char* gpu;
      gpu::Facts facts;
      gpu::Support support;
      const char* default_precision;
      const char* int4_precision;
    };
    const std::vector<Row> rows = {
        {"3090", rtx3090, gpu::Support::tested, "int8.base.mma_int8.mma_int8", "int4.w4a8.mma_int8.mma_int8"},
        {"4090", rtx4090, gpu::Support::tested, "int8.base.mma_fp8.mma_fp8", "int4.w4a8.mma_fp8.mma_fp8"},
        {"5090", rtx5090, gpu::Support::untested, "int8.base.mma_fp8.mma_fp8", "int4.w4a8.mma_fp8.mma_fp8"},
        {"gb10", gb10, gpu::Support::untested, "int8.base.mma_fp8.mma_fp8", "int4.w4a8.mma_fp8.mma_fp8"},
    };
    for (const Row& row : rows) {
      const gpu::Profile profile = gpu::pick(row.facts, {});
      check::require(profile.support == row.support, std::string(row.gpu) + " support");
      check::require(gpu::name(profile.precision) == row.default_precision,
                     std::string(row.gpu) + " default precision, got " + gpu::name(profile.precision));
      check::require(profile.residency == gpu::Residency::keep, std::string(row.gpu) + " residency");
      check::require(profile.facts.sms == row.facts.sms, std::string(row.gpu) + " keeps its facts");

      const gpu::Profile w4 = gpu::pick(row.facts, {.weights = linear::Format::int4});
      check::require(gpu::name(w4.precision) == row.int4_precision,
                     std::string(row.gpu) + " weights=int4 defaults to w4a8, got " + gpu::name(w4.precision));

      const gpu::Profile w4a8 = gpu::pick(row.facts, {.weights = linear::Format::int4, .linear = linear::Path::w4a8});
      check::require(gpu::name(w4a8.precision) == row.int4_precision,
                     std::string(row.gpu) + " explicit dit=w4a8, got " + gpu::name(w4a8.precision));
    }

    const gpu::Overrides explicit_w4a4{.weights = linear::Format::int4, .linear = linear::Path::base};
    check::require(gpu::name(gpu::pick(rtx3090, explicit_w4a4).precision) == "int4.base.mma_int8.mma_int8",
                   "explicit dit=int4 succeeds on sm_86");
    check::require(gpu::name(gpu::pick(rtx4090, explicit_w4a4).precision) == "int4.base.mma_fp8.mma_fp8",
                   "explicit dit=int4 succeeds on sm_89");
    for (const std::pair<const char*, gpu::Facts>& sm90plus :
         std::vector<std::pair<const char*, gpu::Facts>>{{"9.0", h100}, {"12.0", rtx5090}, {"12.1", gb10}}) {
      const std::string err = check::error_of([&] { gpu::pick(sm90plus.second, explicit_w4a4); });
      check::require(err.find("dit=int4") != std::string::npos && err.find(sm90plus.first) != std::string::npos &&
                         err.find("dit=w4a8") != std::string::npos,
                     std::string("explicit dit=int4 must fail cleanly on ") + sm90plus.first + ", got: " + err);
    }

    gpu::Overrides overrides;
    overrides.dense = attn::Path::mma_int8_f16;
    check::require(gpu::pick(rtx4090, overrides).precision.dense == attn::Path::mma_int8_f16, "dense=mma_int8_f16 wins on a 4090");
    overrides = {};
    overrides.dense = attn::Path::mma_fp8;
    check::require(gpu::pick(rtx5090, overrides).precision.dense == attn::Path::mma_fp8, "dense=mma_fp8 wins on a 5090");
    overrides = {};
    overrides.weights = linear::Format::bf16;
    overrides.sparse = attn::Path::mma_int8_f16;
    overrides.residency = gpu::Residency::park;
    const gpu::Profile forced = gpu::pick(rtx3090, overrides);
    check::require(forced.precision.weights == linear::Format::bf16 && forced.precision.sparse == attn::Path::mma_int8_f16 &&
                       forced.residency == gpu::Residency::park && gpu::name(forced.precision) == "bf16.base.mma_int8.mma_int8_f16",
                   "weights, sparse and residency overrides win on a 3090, got " + gpu::name(forced.precision));

    overrides = {};
    overrides.dense = attn::Path::mma_fp8;
    const std::string message = check::error_of([&] { gpu::pick(rtx3090, overrides); });
    check::require(message.find("dense=mma_fp8") != std::string::npos, "dense=mma_fp8 on 3090 facts throws naming it, got: " + message);

    check::require(!gpu::supported(attn::Path::mma_fp8, rtx3090) && gpu::supported(attn::Path::mma_fp8, rtx4090) &&
                       gpu::supported(attn::Path::mma_int8_f16, rtx3090) && gpu::supported(attn::Path::mma_int8, rtx3090),
                   "supported(attn::Path) follows has_fp8");
    check::require(gpu::supported(linear::Format::int4, linear::Path::base, rtx3090) &&
                       gpu::supported(linear::Format::int4, linear::Path::base, rtx4090) &&
                       !gpu::supported(linear::Format::int4, linear::Path::base, h100) &&
                       !gpu::supported(linear::Format::int4, linear::Path::base, rtx5090) &&
                       !gpu::supported(linear::Format::int4, linear::Path::base, gb10) &&
                       gpu::supported(linear::Format::int4, linear::Path::w4a8, h100) &&
                       gpu::supported(linear::Format::int4, linear::Path::w4a8, rtx5090) &&
                       gpu::supported(linear::Format::int4, linear::Path::w4a8, gb10),
                   "supported(Format, Path) rejects W4A4 on sm_90+ and allows W4A8 everywhere");

    const engine::Options default_opts{};
    check::require(!default_opts.is_vae_decode_int4 && !engine::CodecPaths{}.is_vae_decode_int4,
                   "vae-dec defaults to int8 in Options and CodecPaths");

    engine::Options vae_int4_opts{};
    vae_int4_opts.is_vae_decode_int4 = true;
    check::require(gpu::name(engine::pick_profile(rtx3090, vae_int4_opts).precision) == "int8.base.mma_int8.mma_int8",
                   "vae-dec=int4 allowed on sm_86");
    check::require(gpu::name(engine::pick_profile(rtx4090, vae_int4_opts).precision) == "int8.base.mma_fp8.mma_fp8",
                   "vae-dec=int4 allowed on sm_89");
    for (const std::pair<const char*, gpu::Facts>& sm90plus :
         std::vector<std::pair<const char*, gpu::Facts>>{{"9.0", h100}, {"12.0", rtx5090}, {"12.1", gb10}}) {
      const std::string err = check::error_of([&] { engine::pick_profile(sm90plus.second, vae_int4_opts); });
      check::require(err.find("vae-dec=int4") != std::string::npos && err.find(sm90plus.first) != std::string::npos &&
                         err.find("vae-dec=int8") != std::string::npos,
                     std::string("vae-dec=int4 must fail cleanly on ") + sm90plus.first + ", got: " + err);
    }

    const fs::path scratch = fs::temp_directory_path() / ("tela_gpu_pick_" + std::to_string(os::process_id()));
    fs::create_directories(scratch);
    const auto cleanup = [&] {
      std::error_code ec;
      fs::remove_all(scratch, ec);
    };
    try {
      const fs::path int8_ckpt = scratch / "base_int8.safetensors";
      const fs::path int4_ckpt = scratch / "self_int4.safetensors";
      write_tiny_st(int8_ckpt, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                                "model.diffusion_model.condition_proj.weight"});
      write_tiny_st(int4_ckpt, {"model.diffusion_model.adaln_t_table", "model.diffusion_model.token_refiner.final_norm.weight",
                                "model.diffusion_model.condition_proj.weight", "blocks.0.attn.qkv_proj.q_weight"});

      engine::Options opts_int8{};
      opts_int8.checkpoint = int8_ckpt;
      engine::Options opts_int4{};
      opts_int4.checkpoint = int4_ckpt;

      for (const Row& row : rows) {
        check::require(gpu::name(engine::pick_profile(row.facts, opts_int8).precision) == row.default_precision,
                       std::string(row.gpu) + " INT8 checkpoint stays int8.base");
        check::require(gpu::name(engine::pick_profile(row.facts, opts_int4).precision) == row.int4_precision,
                       std::string(row.gpu) + " self-contained INT4 checkpoint auto-selects int4.w4a8");
      }

      engine::Options opts_int4_w4a4 = opts_int4;
      opts_int4_w4a4.overrides = explicit_w4a4;
      check::require(gpu::name(engine::pick_profile(rtx4090, opts_int4_w4a4).precision) == "int4.base.mma_fp8.mma_fp8",
                     "explicit dit=int4 on INT4 checkpoint works on sm_89");
      check::require(check::error_of([&] { engine::pick_profile(rtx5090, opts_int4_w4a4); }).find("dit=int4") != std::string::npos,
                     "explicit dit=int4 on INT4 checkpoint rejected on sm_120");
      cleanup();
    } catch (...) {
      cleanup();
      throw;
    }
  });
}
