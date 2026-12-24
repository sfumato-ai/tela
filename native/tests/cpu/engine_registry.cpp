#include "check.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "engine/pipeline.h"
#include "tela/engine.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace tela;
using check::require;

namespace {

void write_tensors(const fs::path& path, std::initializer_list<std::string_view> keys) {
  std::vector<std::uint16_t> w(16, 0x3f80);
  const TensorView tv{Dtype::bf16, {4, 4}, reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  std::vector<std::pair<std::string, TensorView>> tensors;
  tensors.reserve(keys.size());
  for (std::string_view k : keys) tensors.emplace_back(std::string(k), tv);
  write_safetensors(path, tensors);
}

// Helper: variable-shape bf16 filler tensors (payload inert -- fingerprint probes
// read shapes/keys only). Storage is reserved upfront so emplace_back never relocates a live view.
void write_shape_tensor(const fs::path& path,
                        std::initializer_list<std::pair<std::string_view, std::vector<int>>> spec) {
  std::vector<std::vector<std::uint16_t>> storage;
  std::vector<std::pair<std::string, TensorView>> tensors;
  storage.reserve(spec.size());
  tensors.reserve(spec.size());
  for (const auto& kv : spec) {
    std::size_t elems = 1;
    for (int dim : kv.second) elems *= static_cast<std::size_t>(dim);
    storage.emplace_back(elems, static_cast<std::uint16_t>(0x3f80));  // bf16 1.0 filler
    const std::vector<std::int64_t> dims(kv.second.begin(), kv.second.end());
    tensors.emplace_back(std::string(kv.first),
                         TensorView{Dtype::bf16, dims, reinterpret_cast<const std::byte*>(storage.back().data()),
                                    elems * sizeof(std::uint16_t)});
  }
  write_safetensors(path, tensors);
}

void write_sharded_dir(const fs::path& dir, std::initializer_list<std::string_view> keys) {
  fs::create_directories(dir);
  const std::string shard_name = "model-00001-of-00001.safetensors";
  write_tensors(dir / shard_name, keys);
  nlohmann::json weight_map = nlohmann::json::object();
  for (std::string_view k : keys) weight_map[std::string(k)] = shard_name;
  nlohmann::json index = {{"metadata", {{"total_size", 64}}}, {"weight_map", weight_map}};
  std::ofstream out(dir / "model.safetensors.index.json");
  out << index.dump(2);
}

struct DirGuard {
  fs::path dir;
  explicit DirGuard(const std::string& tag)
      : dir(fs::temp_directory_path() / (tag + "_" + std::to_string(os::process_id()))) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~DirGuard() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

}

int main() {
  return check::run("engine_registry", [] {
    DirGuard tmp("tela_test_registry");

    const fs::path h3_vid = tmp.dir / "tela_video.safetensors";
    write_tensors(h3_vid, {"blocks.0.attn.qkv_proj.weight", "audio_patch_proj.weight"});
    const auto p_vid = engine::probe_model(h3_vid);
    require(p_vid.has_value() && p_vid->family != nullptr, "H3 video checkpoint probed");
    require(std::string_view(p_vid->family->name) == "h3" && std::string_view(p_vid->spec.family) == "h3" &&
                p_vid->spec.supports_video && p_vid->spec.supports_audio &&
                p_vid->spec.latent_channels == 24 && std::fabs(p_vid->spec.default_fps - 24.f) < 1e-6f &&
                p_vid->total_bytes > 0,
            "H3 video ModelSpec fields");

    const fs::path h3_img = tmp.dir / "h3_image.safetensors";
    write_tensors(h3_img, {"blocks.0.attn.qkv_proj.weight"});
    const auto p_img = engine::probe_model(h3_img);
    require(p_img.has_value() && p_img->family != nullptr, "H3 image-only checkpoint probed");
    require(std::string_view(p_img->family->name) == "h3" && !p_img->spec.supports_video &&
                !p_img->spec.supports_audio && p_img->spec.default_fps == 0.f,
            "H3 image-only ModelSpec reports supports_video=false");

    const fs::path alien = tmp.dir / "flux.safetensors";
    write_tensors(alien, {"flux_double_blocks.0.weight"});
    require(!engine::probe_model(alien).has_value(), "unrecognized Flux checkpoint returns nullopt");

    const fs::path sharded = tmp.dir / "h3_sharded";
    write_sharded_dir(sharded, {"blocks.0.attn.qkv_proj.weight", "audio_patch_proj.weight"});
    const auto p_sharded = engine::probe_model(sharded);
    require(p_sharded.has_value() && std::string_view(p_sharded->family->name) == "h3" &&
                p_sharded->spec.supports_video && p_sharded->spec.supports_audio,
            "sharded index dir probed without error");

    const fs::path hf_pipe = tmp.dir / "h3_hf_pipeline";
    write_sharded_dir(hf_pipe / "transformer", {"blocks.0.attn.qkv_proj.weight"});
    const auto p_hf = engine::probe_model(hf_pipe);
    require(p_hf.has_value() && std::string_view(p_hf->family->name) == "h3" && !p_hf->spec.supports_video,
            "HF pipeline transformer/ subdir probed without error");

    {
      const fs::path h3_int8 = tmp.dir / "h3_int8.safetensors";
      std::vector<std::int8_t> w_i8(16, 1);
      std::vector<float> s_f32(1, 0.5f);
      std::vector<std::uint8_t> cq(2, 0);
      const std::vector<std::pair<std::string, TensorView>> i8_tensors = {
          {"model.diffusion_model.blocks.0.attn.qkv_proj.weight",
           {Dtype::i8, {4, 4}, reinterpret_cast<const std::byte*>(w_i8.data()), w_i8.size()}},
          {"model.diffusion_model.blocks.0.attn.qkv_proj.weight_scale",
           {Dtype::f32, {1}, reinterpret_cast<const std::byte*>(s_f32.data()), sizeof(float)}},
          {"model.diffusion_model.blocks.0.attn.qkv_proj.comfy_quant",
           {Dtype::u8, {2}, reinterpret_cast<const std::byte*>(cq.data()), cq.size()}},
          {"model.diffusion_model.audio_patch_proj.weight",
           {Dtype::f32, {1}, reinterpret_cast<const std::byte*>(s_f32.data()), sizeof(float)}}};
      write_safetensors(h3_int8, i8_tensors);
      const auto p_i8 = engine::probe_model(h3_int8);
      require(p_i8.has_value() && std::string_view(p_i8->family->name) == "h3" && p_i8->spec.supports_video &&
                  p_i8->spec.supports_audio,
              "quantized INT8 H3 checkpoint probed cleanly");

      const fs::path h3_nvfp4 = tmp.dir / "h3_nvfp4.safetensors";
      std::vector<std::uint8_t> w_fp4(16, 0x25u);
      std::vector<std::uint8_t> sf_fp4(4, 0x38u);
      const std::vector<std::pair<std::string, TensorView>> fp4_tensors = {
          {"model.diffusion_model.blocks.0.attn.qkv_proj.weight",
           {Dtype::u8, {2, 8}, reinterpret_cast<const std::byte*>(w_fp4.data()), w_fp4.size()}},
          {"model.diffusion_model.blocks.0.attn.qkv_proj.weight_scale",
           {Dtype::f8_e4m3, {2, 2}, reinterpret_cast<const std::byte*>(sf_fp4.data()), sf_fp4.size()}},
          {"model.diffusion_model.blocks.0.attn.qkv_proj.weight_scale_2",
           {Dtype::f32, {1}, reinterpret_cast<const std::byte*>(s_f32.data()), sizeof(float)}}};
      const std::vector<std::pair<std::string, std::string>> fp4_meta = {
          {"format", "nvfp4"}, {"self_contained", "true"}};
      write_safetensors(h3_nvfp4, fp4_tensors, fp4_meta);
      const auto p_fp4 = engine::probe_model(h3_nvfp4);
      require(p_fp4.has_value() && std::string_view(p_fp4->family->name) == "h3" && !p_fp4->spec.supports_video,
              "quantized NVFP4 image H3 checkpoint probed cleanly");

      const fs::path corrupt = tmp.dir / "corrupt.safetensors";
      {
        std::ofstream bad(corrupt, std::ios::binary);
        bad << "not a valid safetensors header";
      }
      require(!engine::probe_model(corrupt).has_value(),
              "corrupt safetensors header returns nullopt cleanly in probe_model");
    }

    // ---- moss family mount ----------------------------------------------------------------------
    {
      // Positive synthetic sample: five anchors pinned to self-consistent values -- dim=192 divides
      // by the default heads=24 with head_dim=8 (%8==0), freq_dim even, ffn rows even, layer count
      // read off layers.N.norm1.weight names. No sibling config.json exists in this temp dir, so the
      // shape-only branch of probe_arch is what gets exercised.
      const fs::path moss_pos = tmp.dir / "moss_mini.safetensors";
      write_shape_tensor(moss_pos, {{"video_embedder.weight", {192, 128}},
                                    {"text_embedder.proj.weight", {192, 64}},
                                    {"time_embedding.0.weight", {192, 2}},
                                    {"layers.0.norm1.weight", {192}},
                                    {"layers.1.norm1.weight", {192}},
                                    {"layers.0.proj.ffn_up_gate.weight", {64, 192}}});
      const auto p_moss = engine::probe_model(moss_pos);
      require(p_moss.has_value() && p_moss->family != nullptr, "MOSS-image synthetic DiT probed");
      require(std::string_view(p_moss->family->name) == "mossimage" &&
                  std::string_view(p_moss->spec.family) == "mossimage" && p_moss->spec.total_blocks == 2 &&
                  p_moss->spec.latent_channels == 128 && p_moss->spec.spatial_multiple == 16 &&
                  !p_moss->spec.supports_video && p_moss->spec.supports_image,
              "MOSS-image ModelSpec fields round-trip through engine::probe_model");

      // Negative class (contract violation): anchors present but dim=48 leaves head_dim=2, breaking
      // the %8 contract inside MossArch::valid() -- the fingerprint must reject it cleanly.
      const fs::path moss_bad = tmp.dir / "moss_contract_violation.safetensors";
      write_shape_tensor(moss_bad, {{"video_embedder.weight", {48, 32}}, {"layers.0.norm1.weight", {48}}});
      require(!engine::probe_model(moss_bad).has_value(),
              "MOSS-anchor checkpoint violating the divisibility contract returns nullopt");
    }

    require(tela_abi_version() == 5u, "ABI version is 5");
    require(tela_outputs_bytes() == sizeof(tela_outputs), "tela_outputs_bytes matches sizeof(tela_outputs)");
    require(tela_audio_ref_bytes() == sizeof(tela_audio_ref), "tela_audio_ref_bytes matches sizeof(tela_audio_ref)");
    require(tela_output_spec_bytes() == sizeof(tela_output_spec), "tela_output_spec_bytes matches sizeof(tela_output_spec)");
    require(tela_progress_event_bytes() == sizeof(tela_progress_event),
            "tela_progress_event_bytes matches sizeof(tela_progress_event)");
    tela_output_spec spec{};
    require(tela_get_output_spec(nullptr, &spec) == 1, "tela_get_output_spec(NULL, &spec) fails cleanly");

    const auto fams = engine::families();
    require(!fams.empty(), "at least one engine family is registered");
    // F1: unique slugs across the roster -- the moss mount must not shadow an existing family name.
    for (std::size_t i = 0; i < fams.size(); ++i)
      for (std::size_t j = i + 1; j < fams.size(); ++j)
        require(std::string_view(fams[i].name) != std::string_view(fams[j].name),
                "registered family names are unique");
    bool saw_moss = false;
    for (const engine::Family& f : fams) {
      require(f.name && f.name[0] != '\0', "registered family has non-empty name");
      if (std::string_view(f.name) == "mossimage") {
        // Final wiring posture: create/options/validate carry real implementations and
        // join the strict creation leg below; find_default_ckpt HONESTLY STAYS nullptr (released
        // artifact is a sharded HF index layout, production-root naming unverified), likewise
        // quantize/resolve_alias. Pinning the honest-null trio keeps accidental edits loud.
        saw_moss = true;
        require(f.probe != nullptr, "mossimage provides probe()");
        require(f.options != nullptr && f.validate != nullptr && f.create != nullptr,
                "mossimage engine entry slots (options/validate/create) must be wired");
        require(f.find_default_ckpt == nullptr && f.quantize == nullptr && f.resolve_alias == nullptr,
                "mossimage honest-null slots (find_default_ckpt/quantize/resolve_alias) stay pinned");
      }
      require(f.create != nullptr, std::string("family ") + f.name + " provides create()");
      perf::state().reset();
      std::unique_ptr<engine::Pipeline> pipe = f.create();
      require(pipe != nullptr, std::string("family ") + f.name + " creates pipeline");
      pipe->release_vram(nullptr);
      require(pipe->vram_mapped_bytes() == 0, std::string("family ") + f.name + " release_vram leaves 0 mapped bytes");
      require(perf::state().snapshot().heap_parks == 0,
              std::string("family ") + f.name + " release_vram performs 0 heap parks");
    }
    require(saw_moss, "mossimage family visible in families() roster");
  });
}
