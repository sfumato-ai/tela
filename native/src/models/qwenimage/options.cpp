#include "models/qwenimage/options.h"

#include "models/common/schedule.h"

#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace tela::models::qwenimage {

namespace {

[[noreturn]] void fail(std::string_view key, std::string_view value, const std::string& wanted) {
  throw std::runtime_error("tela qwen-image: --" + std::string(key) + " " + std::string(value) +
                           " -- expected " + wanted);
}

void apply_extra(Options& opts, std::string_view pair) {
  const std::size_t eq = pair.find('=');
  const std::string_view key = pair.substr(0, eq);
  const std::string_view value = eq == std::string_view::npos ? std::string_view{} : pair.substr(eq + 1);
  if (key == "vae") {
    if (value.empty()) fail(key, value, "a path or a filename under <models>/vae/");
    opts.vae = value;
    return;
  }
  if (key == "knots") {
    opts.knots = schedule::parse_knots(key, value);
    if (opts.knots.back() != 0.f) fail(key, value, "a ladder that ends at zero");
    opts.steps = int(opts.knots.size()) - 1;
    return;
  }
  throw std::runtime_error("tela qwen-image: --" + std::string(key) +
                           " is not an option this family reads");
}

}

std::span<const engine::OptionDef> option_defs() noexcept {
  using K = engine::OptionKind;
  using H = engine::HttpPolicy;
  static constexpr engine::OptionDef k_defs[] = {
      {"vae", K::model_asset, H::deny, engine::OptionRole::none, "vae"},
      {"knots", K::text, H::allow},
  };
  return k_defs;
}

Options resolve(const engine::Options& base) {
  Options out;
  static_cast<engine::Options&>(out) = base;
  out.extra.clear();
  if (!base.has_explicit_sampler || base.sampler_name.empty()) out.sampler_name = "euler";
  if (!base.has_explicit_text_encoder || base.text_encoder.empty()) out.text_encoder = k_text_bf16_file;
  if (!base.has_explicit_cfg && base.cfg_scale <= 0.f) out.cfg_scale = k_default_cfg;
  if (base.megapixels <= 0.0) out.megapixels = k_default_megapixels;
  for (const std::string& pair : base.extra) apply_extra(out, pair);
  if (out.knots.empty() && base.steps <= 0) out.steps = k_default_steps;
  if (!out.canvas.empty()) throw std::runtime_error("tela qwenimage: --canvas is not read by this family; edit with --ref");
  if (!out.mask.empty()) throw std::runtime_error("tela qwenimage: --mask is not read by this family");
  if (out.denoise < 1.f - 1e-6f)
    throw std::runtime_error("tela qwenimage: --denoise needs a --canvas, which this family does not read");
  return out;
}

}
