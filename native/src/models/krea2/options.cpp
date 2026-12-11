#include "models/krea2/options.h"

#include "models/common/schedule.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace tela::models::krea2 {
namespace {

[[noreturn]] void fail(std::string_view key, std::string_view value, const std::string& wanted) {
  throw std::runtime_error("tela krea2: --" + std::string(key) + " " + std::string(value) + " -- expected " +
                           wanted);
}

double read_number(std::string_view key, std::string_view value) {
  try {
    std::size_t used = 0;
    const double v = std::stod(std::string(value), &used);
    if (used != value.size()) fail(key, value, "a number");
    return v;
  } catch (const std::invalid_argument&) {
    fail(key, value, "a number");
  } catch (const std::out_of_range&) {
    fail(key, value, "a number this large");
  }
}

bool read_bool(std::string_view key, std::string_view value) {
  if (value == "on" || value == "true" || value == "1") return true;
  if (value == "off" || value == "false" || value == "0") return false;
  fail(key, value, "on or off");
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
  if (key == "distilled") {
    opts.distilled = read_bool(key, value);
    return;
  }
  if (key == "ref-megapixels") {
    const double mp = read_number(key, value);
    if (!(mp > 0.0 && mp <= 16.0)) fail(key, value, "a megapixel count in (0, 16]");
    opts.ref_megapixels = mp;
    return;
  }
  if (key == "ref-place" || key == "ref-place-a") {
    tela::krea2::Place place{};
    if (value == "aligned") place = tela::krea2::Place::aligned;
    else if (value == "beside") place = tela::krea2::Place::beside;
    else if (value == "bag") place = tela::krea2::Place::bag;
    else fail(key, value, "aligned, beside, or bag");
    (key == "ref-place" ? opts.ref_place : opts.ref_place_a) = place;
    return;
  }
  if (key == "ref-boost" || key == "ref-boost-a") {
    const double w = read_number(key, value);
    if (!(w >= 0.0 && w <= 1000.0)) fail(key, value, "a weight in [0, 1000]");
    (key == "ref-boost" ? opts.ref_boost : opts.ref_boost_a) = float(w);
    return;
  }
  if (key == "ref-kv-cache") {
    opts.ref_kv_cache = read_bool(key, value);
    return;
  }
  if (key == "knots") {
    opts.knots = schedule::parse_knots(key, value);
    if (opts.knots.back() != 0.f) fail(key, value, "a ladder that ends at zero");
    opts.steps = int(opts.knots.size()) - 1;
    return;
  }
  throw std::runtime_error("tela krea2: --" + std::string(key) + " is not an option this family reads");
}

}

std::span<const engine::OptionDef> option_defs() noexcept {
  using K = engine::OptionKind;
  using H = engine::HttpPolicy;
  static constexpr engine::OptionDef k_defs[] = {
      {"vae", K::model_asset, H::deny, engine::OptionRole::none, "vae"},
      {"distilled", K::flag, H::allow},
      {"knots", K::text, H::allow},
      {"ref-megapixels", K::number, H::allow},
      {"ref-kv-cache", K::flag, H::allow},
      {"ref-boost", K::number, H::allow},
      {"ref-boost-a", K::number, H::allow},
      {"ref-place", K::text, H::allow},
      {"ref-place-a", K::text, H::allow},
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
  if (out.denoise < 1.f - 1e-6f && out.canvas.empty())
    throw std::runtime_error("tela krea2: --denoise needs a --canvas to start from");
  if (!out.mask.empty() && out.canvas.empty())
    throw std::runtime_error("tela krea2: --mask says which part of a picture to repaint, so it needs "
                             "a --canvas to repaint part of");
  return out;
}

}
