#include "check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "engine/pipeline.h"
#include "h3/engine.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;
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

    const fs::path h3_vid = tmp.dir / "h3_video.safetensors";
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

    require(h3_abi_version() == 5u, "ABI version is 5");
    require(h3_outputs_bytes() == sizeof(h3_outputs), "h3_outputs_bytes matches sizeof(h3_outputs)");
    require(h3_audio_ref_bytes() == sizeof(h3_audio_ref), "h3_audio_ref_bytes matches sizeof(h3_audio_ref)");
    require(h3_output_spec_bytes() == sizeof(h3_output_spec), "h3_output_spec_bytes matches sizeof(h3_output_spec)");
    require(h3_progress_event_bytes() == sizeof(h3_progress_event),
            "h3_progress_event_bytes matches sizeof(h3_progress_event)");
    h3_output_spec spec{};
    require(h3_get_output_spec(nullptr, &spec) == 1, "h3_get_output_spec(NULL, &spec) fails cleanly");
  });
}
