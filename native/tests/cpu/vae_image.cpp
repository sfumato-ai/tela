#include "check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/h3/options.h"
#include "models/h3/image_vae.h"
#include "render_spec.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;
using check::require;

model::Options parse_opts(std::vector<std::string_view> pairs, model::Options base = {}) {
  return model::parse(pairs, base);
}

int main() {
  return check::run("vae_image", [] {
    {
      const model::Options def{};
      require(def.image_vae == "auto", "default image_vae must be auto");

      const model::Options off1 = parse_opts({"image_vae=off"});
      require(off1.image_vae.empty(), "image_vae=off clears path");
      const model::Options off2 = parse_opts({"image-vae=none"});
      require(off2.image_vae.empty(), "image-vae=none clears path");
      const model::Options auto1 = parse_opts({"image_vae=auto"}, off1);
      require(auto1.image_vae == "auto", "image_vae=auto restores auto");
      const model::Options custom = parse_opts({"image_vae=custom_image_vae.safetensors"});
      require(custom.image_vae == "custom_image_vae.safetensors", "explicit image_vae filename");
    }

    {
      cli::RenderSpec spec;
      cli::parse_spec_json(
          nlohmann::json::parse(R"({"refs":[],"prompt":"a portrait","frames":1,"image_vae":"off","out":"/tmp/out.png"})"),
          spec, cli::SpecPolicy::local_fs);
      bool found = false;
      for (const std::string& o : spec.options)
        if (o == "image-vae=off") found = true;
      require(found, "local_fs spec JSON must forward image-vae=off");

      const std::string bad = check::error_of([] {
        cli::RenderSpec s2;
        cli::parse_spec_json(nlohmann::json::parse(R"({"refs":[],"prompt":"x","image_vae":123,"out":"/tmp/o.png"})"),
                             s2, cli::SpecPolicy::local_fs);
      });
      require(bad.find("image_vae") != std::string::npos, "non-string image_vae must error: " + bad);
    }

    const fs::path base = fs::temp_directory_path() / ("h3_test_img_vae_" + std::to_string(os::process_id()));
    struct Guard {
      fs::path p;
      ~Guard() {
        std::error_code ec;
        fs::remove_all(p, ec);
      }
    } guard{base};

    const fs::path vae_dir = base / "vae";
    fs::create_directories(vae_dir);
    require(model::find_default_image_vae(base).empty(), "empty vae/ falls back to empty");

    const fs::path official = vae_dir / model::k_minimax_image_vae_file;
    std::ofstream(official) << "x";
    require(model::find_default_image_vae(base) == official, "auto picks official minimax when ostris absent");

    const fs::path ostris = vae_dir / model::k_ostris_image_vae_file;
    std::ofstream(ostris) << "x";
    require(model::find_default_image_vae(base) == ostris, "auto prefers ostris over official minimax");

    const fs::path default_models = check::models_dir();
    const fs::path real_official = default_models.empty() ? fs::path{} : (default_models / "vae" / model::k_minimax_image_vae_file);
    if (fs::is_regular_file(real_official)) {
      require(vae::ImageDecoder::is_image_vae_file(real_official),
              "real minimax_h3_image_vae_fp16.safetensors must match is_image_vae_file");
    }
    const fs::path real_video = default_models / "vae" / model::k_vae_fp16_file;
    if (fs::is_regular_file(real_video)) {
      require(!vae::ImageDecoder::is_image_vae_file(real_video),
              "3D video VAE must NOT match is_image_vae_file");
    }
    require(!vae::ImageDecoder::is_image_vae_file(official), "non-safetensors stub must return false");
  });
}
