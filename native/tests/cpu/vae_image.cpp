#include "check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "doctor.h"
#include "engine/options.h"
#include "models/h3/image_vae.h"
#include "serve.h"

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;
using check::require;

engine::Options parse_opts(std::vector<std::string_view> pairs, engine::Options base = {}) {
  return engine::parse(pairs, base);
}

int main() {
  return check::run("vae_image", [] {
    {
      const engine::Options def{};
      require(def.image_vae == "auto", "default image_vae must be auto");

      const engine::Options off1 = parse_opts({"image_vae=off"});
      require(off1.image_vae.empty(), "image_vae=off clears path");
      const engine::Options off2 = parse_opts({"image-vae=none"});
      require(off2.image_vae.empty(), "image-vae=none clears path");
      const engine::Options auto1 = parse_opts({"image_vae=auto"}, off1);
      require(auto1.image_vae == "auto", "image_vae=auto restores auto");
      const engine::Options custom = parse_opts({"image_vae=custom_image_vae.safetensors"});
      require(custom.image_vae == "custom_image_vae.safetensors", "explicit image_vae filename");
    }

    {
      const cli::RenderJob job = cli::parse_render_json(
          R"({"refs":[],"prompt":"a portrait","frames":1,"image_vae":"off","out":"/tmp/out.png"})");
      bool found = false;
      for (const std::string& o : job.options)
        if (o == "image_vae=off") found = true;
      require(found, "serve JSON must forward image_vae=off");

      const std::string bad = check::error_of([] {
        (void)cli::parse_render_json(R"({"refs":[],"prompt":"x","image_vae":123,"out":"/tmp/o.png"})");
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
    require(engine::find_default_image_vae(base).empty(), "empty vae/ falls back to empty");

    const fs::path official = vae_dir / engine::k_minimax_image_vae_file;
    std::ofstream(official) << "x";
    require(engine::find_default_image_vae(base) == official, "auto picks official minimax when ostris absent");

    const fs::path ostris = vae_dir / engine::k_ostris_image_vae_file;
    std::ofstream(ostris) << "x";
    require(engine::find_default_image_vae(base) == ostris, "auto prefers ostris over official minimax");

    {
      cli::DoctorReport r{};
      r.models_dir = base;
      r.has_video_vae_dec = true;
      r.video_vae_dec_file = "minimax_h3_video_vae_int8_convrot.safetensors";
      r.image_vae_file = "ostris_h3_image_vae_fp16.safetensors";
      const std::string txt = cli::format_doctor_text(r, false);
      require(txt.find("image_vae=ostris_h3_image_vae_fp16.safetensors") != std::string::npos,
              "doctor text must report image_vae file: " + txt);
      const auto j = cli::doctor::to_json(r);
      require(j["models"]["image_vae"] == "ostris_h3_image_vae_fp16.safetensors", "doctor JSON image_vae");
    }

    const fs::path default_models = check::models_dir();
    const fs::path real_official = default_models.empty() ? fs::path{} : (default_models / "vae" / engine::k_minimax_image_vae_file);
    if (fs::is_regular_file(real_official)) {
      require(vae::ImageDecoder::is_image_vae_file(real_official),
              "real minimax_h3_image_vae_fp16.safetensors must match is_image_vae_file");
    }
    const fs::path real_video = default_models / "vae" / engine::k_vae_fp16_file;
    if (fs::is_regular_file(real_video)) {
      require(!vae::ImageDecoder::is_image_vae_file(real_video),
              "3D video VAE must NOT match is_image_vae_file");
    }
    require(!vae::ImageDecoder::is_image_vae_file(official), "non-safetensors stub must return false");
  });
}
