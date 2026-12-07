#include "check.h"
#include "core/os.h"
#include "engine/options.h"
#include "engine/pipeline.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;
using check::require;

namespace {

struct TempFiles {
  fs::path dir;
  explicit TempFiles(const std::string& tag)
      : dir(fs::temp_directory_path() / (tag + "_" + std::to_string(os::process_id()))) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempFiles() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

engine::Options parse_eng(std::initializer_list<std::string_view> pairs, engine::Options base = {}) {
  std::vector<std::string_view> v(pairs);
  return engine::parse(v, std::move(base));
}

const engine::Family* find_h3_family() {
  for (const engine::Family& f : engine::families()) {
    if (std::string_view(f.name) == "h3") return &f;
  }
  return nullptr;
}

}

int main() {
  return check::run("engine_capabilities", [] {
    const engine::Family* h3_fam = find_h3_family();
    require(h3_fam != nullptr && h3_fam->validate != nullptr, "h3 family registered with validate");

    const engine::Options univ = parse_eng({
        "checkpoint=model.safetensors",
        "steps=20",
        "cfg=0.5",
        "prompt-neg=blurry",
        "sampler=flowmatch",
        "vram-budget=12gb",
        "quant=dit=nvfp4",
        "quant=text=bf16",
        "lora=a.safetensors:0.8:branch",
    });
    require(univ.checkpoint == "model.safetensors" && univ.steps == 20, "checkpoint and steps");
    require(std::fabs(univ.cfg_scale - 0.5f) < 1e-6f && univ.has_explicit_cfg, "cfg=0.5 is NOT clamped");
    require(std::fabs(parse_eng({"cfg=1.0"}).cfg_scale - 1.0f) < 1e-6f, "cfg=1.0 is NOT clamped");
    require(univ.prompt_neg == "blurry" && univ.sampler_name == "flowmatch" && univ.has_explicit_sampler,
            "engine::parse accepts arbitrary sampler identifiers");
    require(univ.vram_budget_bytes == (std::size_t(12) << 30), "vram-budget=12gb");
    require(univ.overrides.weights == linear::Format::nvfp4, "quant=dit=nvfp4");
    require(univ.text_quant == "bf16" && univ.has_explicit_text_quant, "quant=text=bf16");
    require(univ.loras.size() == 1 && univ.loras[0].path == "a.safetensors" &&
                std::fabs(univ.loras[0].strength - 0.8f) < 1e-6f && univ.loras[0].apply == lora::Apply::branch,
            "branch lora parsed into opts.loras");
    require(univ.extra.empty(), "universal flags do not spill into opts.extra");

    const std::string bad_sampler = check::error_of([&] { h3_fam->validate(parse_eng({"sampler=flowmatch"})); });
    require(bad_sampler.find("sampler") != std::string::npos,
            "H3 validate rejects sampler=flowmatch: " + bad_sampler);

    const engine::Options with_h3 = parse_eng({
        "canvas=a.png",
        "mask=m.png",
        "denoise=0.7",
        "knots=1,0.5,0",
        "spark=on",
        "quant=vae-video-dec=int8",
        "lora=r.safetensors:0.5:ref",
    });
    const std::vector<std::string> expected_extra = {
        "canvas=a.png",
        "mask=m.png",
        "denoise=0.7",
        "knots=1,0.5,0",
        "spark=on",
        "quant=vae-video-dec=int8",
        "lora=r.safetensors:0.5:ref",
    };
    require(with_h3.extra == expected_extra, "H3-only options forwarded verbatim into opts.extra");

    TempFiles tmp("tela_cap_test");
    const fs::path dummy_ckpt = tmp.dir / "dummy_ckpt.safetensors";
    const fs::path dummy_ref_lora = tmp.dir / "r.safetensors";
    const fs::path dummy_canvas = tmp.dir / "a.png";
    const fs::path dummy_mask = tmp.dir / "m.png";
    { std::ofstream(dummy_ckpt) << "x"; }
    { std::ofstream(dummy_ref_lora) << "x"; }
    { std::ofstream(dummy_canvas) << "x"; }
    { std::ofstream(dummy_mask) << "x"; }
    const std::string ckpt_arg = "checkpoint=" + dummy_ckpt.string();
    const std::string models_arg = "models=" + tmp.dir.string();
    const std::string canvas_arg = "canvas=" + dummy_canvas.string();
    const std::string mask_arg = "mask=" + dummy_mask.string();
    const std::string ref_lora_arg = "lora=" + dummy_ref_lora.string() + ":0.5:ref";
    const engine::Options valid_h3 = parse_eng({
        ckpt_arg,
        models_arg,
        canvas_arg,
        mask_arg,
        "denoise=0.7",
        "knots=1,0.5,0",
        "spark=on",
        "quant=vae-video-dec=int8",
        ref_lora_arg,
    });
    const std::string valid_err = check::error_of([&] { h3_fam->validate(valid_h3); });
    require(valid_err.empty(), "H3 validate accepts all H3 flags, got: " + valid_err);

    const engine::Options bogus = parse_eng({"bogus-flag=1"});
    const std::string bogus_err = check::error_of([&] { h3_fam->validate(bogus); });
    require(bogus_err.find("bogus-flag") != std::string::npos,
            "H3 validate rejects unknown key bogus-flag: " + bogus_err);

    const fs::path preset_file =
        fs::temp_directory_path() / ("tela_cap_preset_" + std::to_string(os::process_id()) + ".txt");
    {
      std::ofstream out(preset_file);
      out << "checkpoint=mixed.safetensors\nsteps=8\ncfg=2.5\nspark=on\nknots=1,0.5,0\n";
    }
    const std::string preset_arg = "preset=" + preset_file.string();
    const engine::Options mixed = parse_eng({preset_arg});
    std::error_code ec;
    fs::remove(preset_file, ec);

    require(mixed.checkpoint == "mixed.safetensors" && mixed.steps == 8 &&
                std::fabs(mixed.cfg_scale - 2.5f) < 1e-6f &&
                mixed.extra == std::vector<std::string>({"spark=on", "knots=1,0.5,0"}),
            "preset splits universal and family options cleanly");

    const engine::Options cleared = parse_eng({"reset=on"}, mixed);
    require(cleared.has_reset && cleared.checkpoint.empty() && cleared.steps == 0 &&
                cleared.cfg_scale == 0.f && cleared.extra.empty(),
            "reset=on clears both universal options and opts.extra");
  });
}
