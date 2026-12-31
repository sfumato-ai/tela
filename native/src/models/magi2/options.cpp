#include "models/magi2/options.h"

#include "core/json.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/magi2/schedule.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::magi2 {
namespace {

using parse::ascii_lower;
using parse::fail;
using parse::number;
using parse::split;
using parse::trim;

struct SizeEntry {
  std::string_view res;
  std::string_view aspect;
  int w;
  int h;
};

constexpr std::array<SizeEntry, 12> k_preset_sizes = {{
    {"540p", "16:9", 896, 512},
    {"540p", "9:16", 512, 896},
    {"540p", "4:3", 832, 624},
    {"540p", "3:4", 624, 832},
    {"540p", "1:1", 720, 720},
    {"540p", "21:9", 1120, 480},
    {"720p", "16:9", 1280, 720},
    {"720p", "9:16", 720, 1280},
    {"720p", "4:3", 1120, 832},
    {"720p", "3:4", 832, 1120},
    {"720p", "1:1", 960, 960},
    {"720p", "21:9", 1472, 640},
}};

bool is_still_image_path(const std::filesystem::path& path) {
  const std::string ext = ascii_lower(parse::utf8_from_path(path.extension()));
  return ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp";
}

std::vector<float> parse_knots_list(std::string_view key, std::string_view value) {
  std::vector<float> out;
  for (const std::string_view piece : split(value, ',')) {
    const float v = number<float>(key, value, trim(piece));
    if (!std::isfinite(v) || v < 0.0f || v > 1.0f) fail(key, value, "every knot must be finite and in [0, 1]");
    out.push_back(v);
  }
  if (out.size() < 2u) fail(key, value, "needs at least 2 values");
  for (std::size_t i = 1; i < out.size(); ++i) {
    if (!(out[i] < out[i - 1])) fail(key, value, "knots must strictly decrease");
  }
  return out;
}

void parse_guidance_spec(model::GuidanceConfig& dst, std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  if (low.empty()) {
    fail(key, value,
         "wanted off, linear, zero-star[:zero-init], apg[:eta[:norm_thresh[:momentum]]], tcfg, or norm=<f>[:pre|:post]");
  }
  model::GuidanceConfig parsed{};
  const std::vector<std::string_view> tokens = split(low, ',');
  bool has_mode = false, has_tcfg = false, has_norm = false;
  for (const std::string_view raw_tok : tokens) {
    const std::string_view tok = trim(raw_tok);
    if (tok.empty()) fail(key, value, "empty stage token");
    if (tok == "off" || tok == "none") {
      if (tokens.size() > 1u) fail(key, value, "'off' cannot be combined with other stages");
      break;
    }
    if (tok == "tcfg") {
      if (has_tcfg) fail(key, value, "duplicate 'tcfg' stage");
      parsed.tcfg = true;
      has_tcfg = true;
    } else if (tok.starts_with("norm=")) {
      if (has_norm) fail(key, value, "duplicate 'norm' stage");
      const std::vector<std::string_view> parts = split(tok.substr(5), ':');
      if (parts.empty() || parts.size() > 2u || parts[0].empty()) {
        fail(key, value, "wanted norm=<strength>[:pre|:post]");
      }
      const float s = number<float>(key, value, parts[0]);
      if (!std::isfinite(s) || s < 0.0f) fail(key, value, "norm strength must be finite and >= 0");
      if (parts.size() == 2u) {
        if (parts[1] == "pre") parsed.cfg_norm_pre = true;
        else if (parts[1] != "post") fail(key, value, "norm modifier must be :pre or :post");
      }
      parsed.cfg_norm_strength = s;
      has_norm = true;
    } else {
      const std::vector<std::string_view> parts = split(tok, ':');
      if (parts[0] == "linear") {
        if (has_mode) fail(key, value, "duplicate CFG combine mode");
        if (parts.size() > 1u) fail(key, value, "linear takes no modifiers");
        parsed.mode = model::CfgMode::linear;
        has_mode = true;
      } else if (parts[0] == "zero-star" || parts[0] == "zero_star") {
        if (has_mode) fail(key, value, "duplicate CFG combine mode");
        if (parts.size() > 2u) fail(key, value, "too many modifiers for zero-star");
        if (parts.size() == 2u && parts[1] != "zero-init" && parts[1] != "zero_init") {
          fail(key, value, "unknown zero-star modifier (wanted :zero-init)");
        }
        parsed.mode = model::CfgMode::zero_star;
        parsed.zero_star_init_zero = (parts.size() == 2u);
        has_mode = true;
      } else if (parts[0] == "apg") {
        if (has_mode) fail(key, value, "duplicate CFG combine mode");
        if (parts.size() > 4u) fail(key, value, "wanted apg[:eta[:norm_thresh[:momentum]]]");
        parsed.mode = model::CfgMode::apg;
        parsed.apg_eta = parts.size() >= 2u ? number<float>(key, value, parts[1]) : 1.0f;
        parsed.apg_norm_threshold = parts.size() >= 3u ? number<float>(key, value, parts[2]) : 5.0f;
        parsed.apg_momentum = parts.size() >= 4u ? number<float>(key, value, parts[3]) : 0.0f;
        if (!std::isfinite(parsed.apg_eta) || !std::isfinite(parsed.apg_norm_threshold) ||
            !std::isfinite(parsed.apg_momentum) || parsed.apg_norm_threshold < 0.0f) {
          fail(key, value, "apg parameters must be finite and norm_threshold >= 0");
        }
        has_mode = true;
      } else {
        fail(key, value, "unknown stage '" + std::string(tok) + "'");
      }
    }
  }
  dst.mode = parsed.mode;
  dst.zero_star_init_zero = parsed.zero_star_init_zero;
  dst.apg_eta = parsed.apg_eta;
  dst.apg_norm_threshold = parsed.apg_norm_threshold;
  dst.apg_momentum = parsed.apg_momentum;
  dst.tcfg = parsed.tcfg;
  dst.cfg_norm_strength = parsed.cfg_norm_strength;
  dst.cfg_norm_pre = parsed.cfg_norm_pre;
}

std::uint64_t parse_slg_blocks(std::string_view key, std::string_view value, std::string_view blocks_sv) {
  if (blocks_sv.empty()) fail(key, value, "missing block indices before ':'");
  if (blocks_sv == "off" || blocks_sv == "none") fail(key, value, "'off' takes no modifiers");
  std::uint64_t mask = 0;
  for (const std::string_view raw_tok : split(blocks_sv, ',')) {
    const std::string_view tok = trim(raw_tok);
    if (tok.empty()) fail(key, value, "empty block index");
    const std::size_t dots = tok.find("..");
    int lo = 0, hi = 0;
    if (dots == std::string_view::npos) {
      lo = hi = number<int>(key, value, tok);
    } else {
      if (tok.find("..", dots + 2u) != std::string_view::npos) fail(key, value, "invalid block range");
      lo = number<int>(key, value, trim(tok.substr(0, dots)));
      hi = number<int>(key, value, trim(tok.substr(dots + 2u)));
      if (lo > hi) fail(key, value, "block range must satisfy start <= end");
    }
    if (lo < 0 || hi >= 64) fail(key, value, "block index must be in [0, 63]");
    for (int b = lo; b <= hi; ++b) mask |= (std::uint64_t(1) << b);
  }
  return mask;
}

void parse_slg_spec(model::GuidanceConfig& dst, std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  if (low.empty()) fail(key, value, "wanted off or <blocks>[:scale=<f>][:range=<a..b>][:rescale=<0..1>]");
  model::GuidanceConfig parsed{};
  if (low != "off" && low != "none") {
    const std::vector<std::string_view> parts = split(low, ':');
    parsed.slg_block_mask = parse_slg_blocks(key, value, trim(parts[0]));
    parsed.slg_scale = 3.0f;
    bool has_scale = false, has_range = false, has_rescale = false;
    for (std::size_t i = 1; i < parts.size(); ++i) {
      const std::string_view mod = trim(parts[i]);
      const std::size_t eq = mod.find('=');
      if (mod.empty() || eq == std::string_view::npos || eq == 0 || eq + 1u == mod.size()) {
        fail(key, value, "wanted key=value modifier (scale, range, rescale)");
      }
      const std::string_view mk = trim(mod.substr(0, eq));
      const std::string_view mv = trim(mod.substr(eq + 1u));
      if (mk == "scale") {
        if (has_scale) fail(key, value, "duplicate 'scale' modifier");
        const float s = number<float>(key, value, mv);
        if (!std::isfinite(s) || s < 0.0f) fail(key, value, "scale must be finite and >= 0");
        parsed.slg_scale = s;
        has_scale = true;
      } else if (mk == "range") {
        if (has_range) fail(key, value, "duplicate 'range' modifier");
        const std::size_t sep = mv.find("..");
        if (sep == std::string_view::npos || mv.find("..", sep + 2u) != std::string_view::npos) {
          fail(key, value, "range must be <start>..<end> in [0, 1]");
        }
        const float a = number<float>(key, value, trim(mv.substr(0, sep)));
        const float b = number<float>(key, value, trim(mv.substr(sep + 2u)));
        if (!std::isfinite(a) || !std::isfinite(b) || !(a >= 0.0f && b <= 1.0f && a <= b)) {
          fail(key, value, "range must satisfy 0 <= start <= end <= 1");
        }
        parsed.slg_start = a;
        parsed.slg_end = b;
        has_range = true;
      } else if (mk == "rescale") {
        if (has_rescale) fail(key, value, "duplicate 'rescale' modifier");
        const float r = number<float>(key, value, mv);
        if (!std::isfinite(r) || !(r >= 0.0f && r <= 1.0f)) fail(key, value, "rescale must be in [0, 1]");
        parsed.slg_rescale = r;
        has_rescale = true;
      } else {
        fail(key, value, "unknown slg modifier '" + std::string(mk) + "' (wanted scale, range, rescale)");
      }
    }
  }
  dst.slg_block_mask = parsed.slg_block_mask;
  dst.slg_scale = parsed.slg_scale;
  dst.slg_start = parsed.slg_start;
  dst.slg_end = parsed.slg_end;
  dst.slg_rescale = parsed.slg_rescale;
}

void parse_pins_list(std::vector<int>& dst, std::string_view key, std::string_view value) {
  dst.clear();
  std::string low = ascii_lower(trim(value));
  if (low.empty() || low == "none" || low == "off") return;
  std::replace(low.begin(), low.end(), ',', ' ');
  for (const std::string_view raw_tok : split(low, ' ')) {
    const std::string_view t = trim(raw_tok);
    if (t.empty()) continue;
    if (t == "none" || t == "off" || t == "-" || t == "x") {
      dst.push_back(-1);
      continue;
    }
    const int p = number<int>(key, value, t);
    if (p < 0) fail(key, value, "pin frame indices must be >= 0 or 'none'");
    if (std::find(dst.begin(), dst.end(), p) != dst.end()) {
      fail(key, value, "duplicate pin frame index " + std::to_string(p));
    }
    dst.push_back(p);
  }
}

void parse_audio_option(FamilyExtras& ex, std::string_view key, std::string_view value) {
  const std::string_view trimmed = trim(value);
  const std::string low = ascii_lower(trimmed);
  if (low.empty()) fail(key, value, "wanted 'none', 'generate', 'forced', or an audio file path");
  if (low == "none" || low == "off") {
    ex.audio_mode = AudioInputMode::none;
    ex.audio_path.clear();
  } else if (low == "generate") {
    ex.audio_mode = AudioInputMode::generate;
    ex.audio_path.clear();
  } else if (low == "forced") {
    ex.audio_mode = AudioInputMode::forced;
    ex.audio_path.clear();
  } else {
    ex.audio_mode = AudioInputMode::forced;
    ex.audio_path = parse::path_from_utf8(trimmed);
  }
}

constexpr double k_max_ref_megapixels = 64.0;
constexpr double k_max_ref_dim = 16384.0;

int snap_quantum_16(double px) {
  if (!std::isfinite(px) || px <= 0.0 || px > k_max_ref_dim) {
    throw parse::ValidationError("magi2: target dimension out of valid range (0, 16384]", "ref");
  }
  const long long q = std::llround(px / double(k_vae_spatial_stride));
  const long long snapped = q * static_cast<long long>(k_vae_spatial_stride);
  if (snapped > static_cast<long long>(k_max_ref_dim)) {
    throw parse::ValidationError("magi2: snapped target dimension exceeds 16384", "ref");
  }
  return static_cast<int>(std::max<long long>(32, snapped));
}

}  // namespace

model::Sampler parse_sampler_kind(std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  if (low == "euler") return model::Sampler::euler;
  if (low == "res_2s" || low == "res-2s") return model::Sampler::res_2s;
  if (low == "dpmpp_2m" || low == "dpmpp-2m") return model::Sampler::dpmpp_2m;
  fail(key, value, "supported samplers for magi2: euler, res_2s, dpmpp_2m");
}

float resolve_effective_cfg(float req_cfg, float extras_cfg, const model::GuidanceConfig& guidance) {
  if (!std::isfinite(req_cfg) || (req_cfg != 0.0f && req_cfg < 1.0f)) {
    throw parse::ValidationError("magi2: cfg_scale must be finite and >= 1.0 (or 0 for default)", "cfg");
  }
  if (!std::isfinite(extras_cfg) || (extras_cfg != 0.0f && extras_cfg < 1.0f)) {
    throw parse::ValidationError("magi2: cfg must be finite and >= 1.0 (or 0 to disable)", "cfg");
  }
  const float eff = (req_cfg > 0.0f) ? req_cfg : ((extras_cfg >= 1.0f) ? extras_cfg : 1.0f);
  if (guidance.needs_cfg() && eff <= 1.0f) {
    throw parse::ValidationError(
        "magi2: --guidance stages (zero-star, apg, tcfg, norm) require --cfg > 1.0", "guidance");
  }
  return eff;
}

RefSpec parse_ref_spec(std::string_view raw) {
  const std::string_view trimmed = trim(raw);
  if (trimmed.empty()) fail("ref", raw, "wanted <path>[:match|:max|<mp>][:w<spec>]");
  const std::size_t base_start = parse::path_modifier_start(trimmed);
  std::string_view path_sv = trimmed;
  RefSpec out{};
  bool has_fit = false;
  bool has_window = false;
  while (true) {
    const std::size_t colon = path_sv.rfind(':');
    if (colon == std::string_view::npos || colon < base_start) break;
    const std::string_view mod_sv = trim(path_sv.substr(colon + 1u));
    const std::string_view head_sv = trim(path_sv.substr(0, colon));
    if (head_sv.empty() || mod_sv.empty()) {
      fail("ref", raw, "wanted <path>[:match|:max|<mp>][:w<spec>]");
    }
    const std::string low_mod = ascii_lower(mod_sv);
    if (!mod_sv.empty() && (mod_sv[0] == 'w' || mod_sv[0] == 'W') && mod_sv.find('.') == std::string_view::npos) {
      if (has_window) fail("ref", raw, "duplicate window scope modifier");
      out.window_mask = window::parse_scope_mask("ref", raw, mod_sv);
      has_window = true;
      path_sv = head_sv;
      continue;
    }
    if (low_mod == "match") {
      if (has_fit) fail("ref", raw, "duplicate fit modifier");
      out.fit_mode = RefFitMode::match;
      has_fit = true;
      path_sv = head_sv;
      continue;
    }
    if (low_mod == "max") {
      if (has_fit) fail("ref", raw, "duplicate fit modifier");
      out.fit_mode = RefFitMode::max;
      has_fit = true;
      path_sv = head_sv;
      continue;
    }
    std::string_view mp_sv = low_mod;
    if (mp_sv.ends_with("mp")) mp_sv.remove_suffix(2);
    const double mp = number<double>("ref", raw, mp_sv);
    if (!std::isfinite(mp) || mp <= 0.0 || mp > k_max_ref_megapixels) {
      fail("ref", raw, "megapixels must be finite and in (0, 64]");
    }
    if (has_fit) fail("ref", raw, "duplicate fit modifier");
    out.fit_mode = RefFitMode::mp;
    out.megapixels = mp;
    has_fit = true;
    path_sv = head_sv;
  }
  out.path = parse::path_from_utf8(path_sv);
  return out;
}

std::pair<int, int> fit_ref_size(int src_w, int src_h, RefFitMode mode, double megapixels, int default_w,
                                 int default_h) {
  if (src_w <= 0 || src_h <= 0) {
    throw parse::ValidationError("magi2: reference image dimensions must be positive", "ref");
  }
  if (default_w < 32 || default_h < 32 || double(default_w) > k_max_ref_dim || double(default_h) > k_max_ref_dim) {
    throw parse::ValidationError("magi2: default target dimensions must be in [32, 16384]", "size");
  }
  const double aspect = double(src_w) / double(src_h);
  switch (mode) {
    case RefFitMode::none:
      return {snap_quantum_16(default_w), snap_quantum_16(default_h)};
    case RefFitMode::match: {
      const double target_area = double(default_w) * double(default_h);
      const double w = std::sqrt(target_area * aspect);
      const double h = w / aspect;
      return {snap_quantum_16(w), snap_quantum_16(h)};
    }
    case RefFitMode::max: {
      constexpr double k_max_area = 1280.0 * 720.0;
      const double src_area = double(src_w) * double(src_h);
      const double scale = (src_area > k_max_area) ? std::sqrt(k_max_area / src_area) : 1.0;
      return {snap_quantum_16(double(src_w) * scale), snap_quantum_16(double(src_h) * scale)};
    }
    case RefFitMode::mp: {
      if (!std::isfinite(megapixels) || megapixels <= 0.0 || megapixels > k_max_ref_megapixels) {
        throw parse::ValidationError("magi2: ref megapixels must be finite and in (0, 64]", "ref");
      }
      const double target_area = megapixels * 1024.0 * 1024.0;
      const double w = std::sqrt(target_area * aspect);
      const double h = w / aspect;
      return {snap_quantum_16(w), snap_quantum_16(h)};
    }
  }
  return {snap_quantum_16(default_w), snap_quantum_16(default_h)};
}

std::vector<std::uint8_t> resolve_pin_mask(std::span<const int> pins, int total_frames, int lat_t,
                                           bool has_first_frame, bool has_last_frame) {
  if (lat_t < 1 || total_frames < 1) {
    throw parse::ValidationError("magi2: invalid frame or latent count for pins", "pins");
  }
  std::vector<std::uint8_t> mask(static_cast<std::size_t>(lat_t), 0u);
  if (has_first_frame) mask[0] = 1u;
  if (has_last_frame) mask[static_cast<std::size_t>(lat_t - 1)] = 1u;
  for (int p : pins) {
    if (p == -1) continue;
    if (p < 0 || p >= total_frames) {
      throw parse::ValidationError(
          "magi2: pin frame " + std::to_string(p) + " out of range [0, " + std::to_string(total_frames - 1) + "]",
          "pins");
    }
    const int lt = pin_frame_to_latent(p, lat_t);
    if (lt < 0 || lt >= lat_t) {
      throw parse::ValidationError("magi2: pin frame " + std::to_string(p) + " maps outside latent length", "pins");
    }
    if (mask[static_cast<std::size_t>(lt)] != 0u) {
      throw parse::ValidationError("magi2: duplicate pin on latent frame " + std::to_string(lt), "pins");
    }
    mask[static_cast<std::size_t>(lt)] = 1u;
  }
  return mask;
}

void validate_pin_sources(std::span<const int> pins, std::size_t ref_count, bool has_first_frame) {
  for (std::size_t pi = 0; pi < pins.size(); ++pi) {
    const int p = pins[pi];
    if (p < 0) continue;
    if (pi >= ref_count && !has_first_frame) {
      throw parse::ValidationError("magi2: --pins slot " + std::to_string(pi) + " (frame " + std::to_string(p) +
                                       ") requires an explicit --ref image (or --first-frame)",
                                   "pins");
    }
  }
}

void validate_conditioning(const FamilyExtras& ex, bool has_input_latent, int num_layers) {
  if (!std::isfinite(ex.denoise) || ex.denoise <= 0.0f || ex.denoise > 1.0f) {
    throw parse::ValidationError("magi2: denoise must be finite and in (0, 1]", "denoise");
  }
  if (ex.denoise < 1.0f && !has_input_latent) {
    throw parse::ValidationError("magi2: --denoise < 1.0 requires an initial video/image latent (--canvas/--first-frame)",
                                 "denoise");
  }
  if (!ex.dub_video.empty()) {
    if (is_still_image_path(ex.dub_video)) {
      throw parse::ValidationError("magi2: --dub requires a video file, not a still image", "dub");
    }
    if (ex.denoise < 1.0f) {
      throw parse::ValidationError("magi2: --dub cannot be combined with --denoise < 1.0", "denoise");
    }
    if (!ex.canvas.empty()) {
      throw parse::ValidationError("magi2: --dub cannot be combined with --canvas", "dub");
    }
    if (!ex.extend.empty()) {
      throw parse::ValidationError("magi2: --dub cannot be combined with --extend", "dub");
    }
    if (ex.audio_mode == AudioInputMode::none) {
      throw parse::ValidationError("magi2: --dub cannot be combined with --audio none", "dub");
    }
    if (ex.audio_mode == AudioInputMode::forced || !ex.audio_path.empty()) {
      throw parse::ValidationError("magi2: --dub cannot be combined with forced --audio <path>", "dub");
    }
  }
  if (ex.window_frames < 0) {
    throw parse::ValidationError("magi2: --window-frames must be >= 0", "window-frames");
  }
  if (ex.window_overlap < 0) {
    throw parse::ValidationError("magi2: --window-overlap must be >= 0", "window-overlap");
  }
  if (ex.window_frames > 0 && ex.window_overlap >= ex.window_frames) {
    throw parse::ValidationError("magi2: --window-overlap must be smaller than --window-frames", "window-overlap");
  }
  if (!std::isfinite(ex.prefix_noise_aug) || ex.prefix_noise_aug < 0.0f || ex.prefix_noise_aug > 0.5f) {
    throw parse::ValidationError("magi2: --prefix-noise-aug must be finite and in [0, 0.5]", "prefix-noise-aug");
  }
  if (num_layers > 0 && ex.guidance.slg_block_mask != 0u) {
    const std::uint64_t valid_mask =
        (num_layers >= 64) ? ~std::uint64_t(0) : ((std::uint64_t(1) << num_layers) - std::uint64_t(1));
    if ((ex.guidance.slg_block_mask & ~valid_mask) != 0u) {
      throw parse::ValidationError("magi2: --slg references block index >= " + std::to_string(num_layers), "slg");
    }
  }
  if (!ex.extend.empty()) {
    // --extend is H3-only
    throw parse::ValidationError("magi2: --extend is not implemented yet (it would render a new clip)", "extend");
  }
}

void reject_pickle_or_zip(const std::filesystem::path& path, const char* label) {
  os::FileReader reader(path);
  const std::size_t file_size = reader.size_bytes();
  if (file_size < 2u) return;
  std::array<std::byte, 4> hdr{};
  const std::size_t n = reader.read_some(hdr);
  const bool is_zip = (n >= 4 && hdr[0] == std::byte{'P'} && hdr[1] == std::byte{'K'} &&
                       hdr[2] == std::byte{0x03} && hdr[3] == std::byte{0x04});
  const bool is_pickle = (n >= 2 && hdr[0] == std::byte{0x80} &&
                          (hdr[1] == std::byte{0x02} || hdr[1] == std::byte{0x03} || hdr[1] == std::byte{0x04} ||
                           hdr[1] == std::byte{0x05}));
  if (is_zip || is_pickle) {
    throw std::runtime_error(std::string(label) + ": pickle/.pyt archive rejected at runtime (convert to safetensors): " +
                             parse::utf8_from_path(path));
  }
}

std::optional<std::pair<int, int>> lookup_preset_size(std::string_view resolution,
                                                      std::string_view aspect_ratio) noexcept {
  for (const SizeEntry& e : k_preset_sizes) {
    if (e.res == resolution && e.aspect == aspect_ratio) {
      return std::pair<int, int>{e.w, e.h};
    }
  }
  return std::nullopt;
}

void validate_request(const RequestOptions& opts) {
  if (opts.width < 32 || opts.height < 32 || (opts.width % 16) != 0 || (opts.height % 16) != 0) {
    throw parse::ValidationError("magi2: width and height must be >= 32 and multiples of 16", "size");
  }
  if (!std::isfinite(opts.seconds) || opts.seconds <= 0.0f) {
    throw parse::ValidationError("magi2: duration seconds must be positive and finite", "seconds");
  }
  if (opts.fps != 12.5f && opts.fps != 25.0f) {
    throw parse::ValidationError("magi2: fps must be 12.5 or 25.0", "fps");
  }
  if (opts.steps < 1) {
    throw parse::ValidationError("magi2: steps must be >= 1", "steps");
  }
  if (!std::isfinite(opts.shift) || opts.shift <= 0.0f) {
    throw parse::ValidationError("magi2: shift must be positive and finite", "shift");
  }
  if (!std::isfinite(opts.audio_shift) || opts.audio_shift <= 0.0f) {
    throw parse::ValidationError("magi2: audio_shift must be positive and finite", "audio-shift");
  }
}

void parse_optional_media_path(std::string_view key, std::string_view value, std::filesystem::path& dst) {
  const std::string_view trimmed = trim(value);
  const std::string low = ascii_lower(trimmed);
  if (low.empty()) {
    fail(key, value, "wanted a file path, 'off', or 'none'");
  }
  if (low == "off" || low == "none") {
    dst.clear();
  } else {
    dst = parse::path_from_utf8(trimmed);
  }
}

AudioLatentStats validate_audio_latent_stats(const std::filesystem::path& path) {
  if (path.empty()) {
    throw std::runtime_error("ear_vae stats: path is empty");
  }
  reject_pickle_or_zip(path, "ear_vae stats");
  const Safetensors st(path);
  if (!st.has("mean") || !st.has("std")) {
    throw std::runtime_error("ear_vae stats: missing required 'mean' and/or 'std' tensors in " +
                             parse::utf8_from_path(path));
  }
  const TensorView& mean_v = expect_tensor(st, "mean", Dtype::f32, {64});
  const TensorView& std_v = expect_tensor(st, "std", Dtype::f32, {64});
  AudioLatentStats out{};
  std::memcpy(out.mean.data(), mean_v.data, sizeof(out.mean));
  std::memcpy(out.std.data(), std_v.data, sizeof(out.std));
  for (std::size_t i = 0; i < 64; ++i) {
    if (!std::isfinite(out.mean[i])) {
      throw std::runtime_error("ear_vae stats: non-finite mean[" + std::to_string(i) + "]");
    }
    if (!std::isfinite(out.std[i]) || out.std[i] <= 0.0f) {
      throw std::runtime_error("ear_vae stats: invalid std[" + std::to_string(i) + "] (must be finite and > 0)");
    }
  }
  return out;
}

window::Quantum window_quantum(double fps) {
  if (!std::isfinite(fps) || fps <= 0.0) {
    throw parse::ValidationError("magi2: fps must be finite and > 0 for window quantum", "fps");
  }
  window::Quantum q{};
  q.base_tokens = 1;
  q.stride_tokens = 1;
  q.base_frames = 1;
  q.stride_frames = k_vae_temporal_stride;
  q.tail_frames = tail_frames(fps);
  q.min_window_tokens = 9;
  q.audio_ticks_per_frame = (static_cast<double>(k_audio_sample_rate) / static_cast<double>(k_audio_hop)) / fps;
  q.rope_origin_per_frame = k_time_pos_fps / fps;
  q.ceil_audio_ticks = true;
  q.default_stride = nullptr;
  q.validate();
  return q;
}

void validate_window_compat(const FamilyExtras& ex, float eff_cfg_scale, const window::Plan& plan,
                            const window::Schedule& sched, int steps) {
  if (!plan.is_windowed()) return;
  if (!ex.resume_path.empty()) {
    throw parse::ValidationError("magi2: --resume is not supported with multi-window sampling", "resume");
  }
  if (!ex.resume_dir.empty()) {
    throw parse::ValidationError("magi2: --resume-dir is not supported with multi-window sampling", "resume-dir");
  }
  if (ex.stop_after_step > 0 || ex.stop_preview) {
    throw parse::ValidationError("magi2: --stop-after-step/--stop-preview is not supported with multi-window sampling",
                                 "stop-after-step");
  }
  const bool has_blended_phase = sched.seq_steps < steps;
  if (!has_blended_phase) return;
  if (eff_cfg_scale > 1.0f) {
    throw parse::ValidationError(
        "magi2: --cfg > 1.0 is not supported on blended MultiDiffusion windows (use --window-blend pin or --cfg 1.0)",
        "cfg");
  }
  if (ex.guidance.has_slg()) {
    throw parse::ValidationError(
        "magi2: --slg is not supported on blended MultiDiffusion windows (use --window-blend pin or --slg off)",
        "slg");
  }
  if (!ex.guidance.is_default()) {
    throw parse::ValidationError(
        "magi2: --guidance is not supported on blended MultiDiffusion windows (use --window-blend pin or --guidance off)",
        "guidance");
  }
  if (model::history_count(ex.sampler) > 0 || model::stage_count(ex.sampler) > 1) {
    throw parse::ValidationError(
        "magi2: stateful/multistage samplers (dpmpp_2m/res_2s) are not supported on blended MultiDiffusion windows "
        "(use --sampler euler or --window-blend pin)",
        "sampler");
  }
}

FamilyExtras parse_extras(const engine::Options& opts, int max_blocks, bool validate_files) {
  FamilyExtras ex{};
  if (opts.has_explicit_sampler || !opts.sampler_name.empty()) {
    ex.sampler = parse_sampler_kind("sampler", opts.sampler_name);
  }
  if (opts.has_explicit_cfg) {
    if (!std::isfinite(opts.cfg_scale) || (opts.cfg_scale != 0.0f && opts.cfg_scale < 1.0f)) {
      throw parse::ValidationError("magi2: cfg must be finite and >= 1.0 (or 0 to disable)", "cfg");
    }
    ex.cfg_scale = (opts.cfg_scale >= 1.0f) ? opts.cfg_scale : 1.0f;
  }
  ex.prompt_neg = opts.prompt_neg;

  for (const std::string& raw : opts.extra) {
    const parse::OptionPair pair = parse::split_pair(raw, true);
    const std::string_view key = trim(pair.key);
    const std::string_view val = trim(pair.value);
    if (key == "video-vae" || key == "vae") {
      ex.video_vae = parse::path_from_utf8(val);
    } else if (key == "turbo-vae" || key == "turbo-vaed") {
      ex.turbo_vae = parse::path_from_utf8(val);
    } else if (key == "audio-vae" || key == "ear-vae") {
      ex.audio_vae = parse::path_from_utf8(val);
    } else if (key == "audio-latent-stats" || key == "audio-stats") {
      ex.audio_latent_stats = parse::path_from_utf8(val);
    } else if (key == "dit-config") {
      ex.dit_config = parse::path_from_utf8(val);
    } else if (key == "first-frame") {
      parse_optional_media_path(key, val, ex.first_frame);
    } else if (key == "last-frame") {
      parse_optional_media_path(key, val, ex.last_frame);
    } else if (key == "dub") {
      parse_optional_media_path(key, val, ex.dub_video);
    } else if (key == "canvas") {
      parse_optional_media_path(key, val, ex.canvas);
    } else if (key == "extend") {
      parse_optional_media_path(key, val, ex.extend);
    } else if (key == "audio") {
      parse_audio_option(ex, key, val);
    } else if (key == "pins") {
      parse_pins_list(ex.pins, key, val);
    } else if (key == "ref") {
      ex.refs.push_back(parse_ref_spec(val));
    } else if (key == "refmod") {
      const std::string low = ascii_lower(val);
      if (low == "none" || low == "off") {
        ex.refmods.clear();
      } else {
        ex.refmods.push_back(refmod::parse_spec(val));
      }
    } else if (key == "knots") {
      ex.knots = parse_knots_list(key, val);
    } else if (key == "denoise") {
      const float d = number<float>(key, val, val);
      if (!std::isfinite(d) || d <= 0.0f || d > 1.0f) fail(key, val, "must be finite and in (0, 1]");
      ex.denoise = d;
    } else if (key == "guidance") {
      parse_guidance_spec(ex.guidance, key, val);
    } else if (key == "slg") {
      parse_slg_spec(ex.guidance, key, val);
    } else if (key == "shift") {
      const std::size_t slash = val.find('/');
      if (slash != std::string_view::npos) {
        const std::vector<std::string_view> parts = split(val, '/');
        if (parts.size() != 2u) fail(key, val, "wanted <float> or <video>/<audio>");
        ex.shift = number<float>("shift", val, trim(parts[0]));
        ex.audio_shift = number<float>("audio-shift", val, trim(parts[1]));
      } else {
        ex.shift = number<float>("shift", val, val);
      }
    } else if (key == "audio-shift") {
      ex.audio_shift = number<float>("audio-shift", val, val);
    } else if (key == "fps") {
      ex.fps = number<float>("fps", val, val);
      ex.has_explicit_fps = true;
    } else if (key == "seconds" || key == "duration") {
      ex.seconds = number<float>("seconds", val, val);
      ex.has_explicit_seconds = true;
    } else if (key == "resolution") {
      ex.resolution = std::string(val);
    } else if (key == "aspect-ratio") {
      ex.aspect_ratio = std::string(val);
    } else if (key == "tier1") {
      ex.enable_tier1 = parse::toggle("tier1", val);
    } else if (key == "window-frames") {
      const std::string low = ascii_lower(val);
      if (low == "auto" || low == "off") {
        ex.window_frames = 0;
      } else {
        ex.window_frames = number<int>("window-frames", val, val);
        if (ex.window_frames < 0) fail(key, val, "must be >= 0");
      }
    } else if (key == "window-overlap") {
      const std::string low = ascii_lower(val);
      if (low == "auto" || low == "off") {
        ex.window_overlap = 0;
      } else {
        ex.window_overlap = number<int>("window-overlap", val, val);
        if (ex.window_overlap < 0) fail(key, val, "must be >= 0");
      }
    } else if (key == "window-rope") {
      ex.is_window_rope_global = window::parse_rope_global(key, val);
    } else if (key == "window-blend") {
      ex.window_blend = window::parse_blend(key, val, 1);
    } else if (key == "prefix-noise-aug") {
      ex.prefix_noise_aug = window::parse_prefix_noise_aug(key, val);
    } else if (key == "stop-after-step") {
      const int k = number<int>(key, val, val);
      if (k < 0) fail(key, val, "must be >= 0");
      ex.stop_after_step = k;
    } else if (key == "stop-preview") {
      ex.stop_preview = parse::toggle("stop-preview", val);
    } else if (key == "resume") {
      parse_optional_media_path(key, val, ex.resume_path);
    } else if (key == "resume-dir") {
      parse_optional_media_path(key, val, ex.resume_dir);
    } else if (key == "spark-tau" || key == "spark-reblock-reuse" || key == "swiglu-quant") {
      throw parse::ValidationError("magi2: --" + std::string(key) + " is not supported on MAGI-2", std::string(key));
    } else if (plan::set(ex.attention, key, val, max_blocks)) {
      continue;
    } else {
      throw parse::ValidationError("magi2: unknown option '" + std::string(key) + "'", std::string(key));
    }
  }
  if (ex.attention.step_cache == plan::StepCache::liteca) {
    throw parse::ValidationError(
        "magi2: --step-cache liteca is not supported on MAGI-2 (uses 4-stream mHC, not AdaLN); "
        "use off, reuse, tea, taylor, reuse+tea, or reuse+taylor",
        "step-cache");
  }
  if (!std::isfinite(ex.shift) || ex.shift <= 0.0f) {
    throw parse::ValidationError("magi2: shift must be positive and finite", "shift");
  }
  if (!std::isfinite(ex.audio_shift) || ex.audio_shift <= 0.0f) {
    throw parse::ValidationError("magi2: audio-shift must be positive and finite", "audio-shift");
  }
  if (ex.fps != 12.5f && ex.fps != 25.0f) {
    throw parse::ValidationError("magi2: fps must be 12.5 or 25.0", "fps");
  }
  if (!std::isfinite(ex.seconds) || ex.seconds <= 0.0f) {
    throw parse::ValidationError("magi2: seconds must be positive and finite", "seconds");
  }
  if (!ex.resolution.empty() || !ex.aspect_ratio.empty()) {
    const std::string res = ex.resolution.empty() ? "540p" : ex.resolution;
    const std::string asp = ex.aspect_ratio.empty() ? "16:9" : ex.aspect_ratio;
    if (!lookup_preset_size(res, asp).has_value()) {
      throw parse::ValidationError("magi2: unsupported resolution/aspect-ratio preset (" + res + ", " + asp + ")",
                                   "resolution");
    }
  }
  if (validate_files && !ex.audio_latent_stats.empty()) {
    (void)validate_audio_latent_stats(ex.audio_latent_stats);
  }
  if (ex.audio_vae.empty() != ex.audio_latent_stats.empty()) {
    throw parse::ValidationError(
        "magi2: --audio-vae and --audio-latent-stats must be provided together",
        ex.audio_vae.empty() ? "audio-vae" : "audio-latent-stats");
  }
  if (ex.stop_preview && ex.stop_after_step <= 0) {
    throw parse::ValidationError("magi2: --stop-preview requires --stop-after-step <k>", "stop-preview");
  }
  if (ex.stop_after_step > 0 && !ex.dub_video.empty()) {
    throw parse::ValidationError("magi2: --stop-after-step cannot be combined with --dub", "stop-after-step");
  }
  const bool has_extra_init = !ex.canvas.empty() || !ex.first_frame.empty() || !ex.dub_video.empty();
  validate_conditioning(ex, has_extra_init, 0);
  return ex;
}

plan::Layout make_plan_layout(int total_rows, int active_rows) {
  plan::Layout lay{};
  if (total_rows <= 0) return lay;
  const int clamped_active = std::clamp(active_rows, 0, total_rows);
  lay.rows = total_rows;
  lay.reusable_begin = clamped_active;
  if (clamped_active > 0 && clamped_active < total_rows) {
    lay.segments.resize(2);
    lay.segments[0] = {0, clamped_active, false};
    lay.segments[1] = {clamped_active, total_rows, false};
  } else {
    lay.segments.resize(1);
    lay.segments[0] = {0, total_rows, false};
  }
  lay.engine_row.resize(static_cast<std::size_t>(total_rows));
  std::iota(lay.engine_row.begin(), lay.engine_row.end(), 0);
  return lay;
}

std::optional<float> read_metadata_fps(const Safetensors& st) {
  if (const auto it = st.metadata().find("fps"); it != st.metadata().end() && !it->second.empty()) {
    try {
      const float v = number<float>("fps", it->second, trim(it->second));
      if (v == 12.5f || v == 25.0f) return v;
    } catch (...) {
    }
  }
  if (const auto it = st.metadata().find("tela"); it != st.metadata().end() && !it->second.empty()) {
    try {
      const nlohmann::json j = parse::json_checked(it->second, std::size_t(4) << 20);
      if (j.is_object()) {
        if (const auto fi = j.find("fps"); fi != j.end() && fi->is_number()) {
          const float v = fi->get<float>();
          if (v == 12.5f || v == 25.0f) return v;
        }
        if (const auto oi = j.find("options"); oi != j.end() && oi->is_array()) {
          std::optional<float> meta_fps;
          for (const auto& item : *oi) {
            if (!item.is_string()) continue;
            try {
              const std::string raw_opt = item.get<std::string>();
              const parse::OptionPair p = parse::split_pair(raw_opt, true);
              if (trim(p.key) != "fps") continue;
              const float v = number<float>("fps", p.value, trim(p.value));
              if (v == 12.5f || v == 25.0f) meta_fps = v;
            } catch (...) {
            }
          }
          if (meta_fps.has_value()) return meta_fps;
        }
      }
    } catch (...) {
    }
  }
  return std::nullopt;
}

float resolve_decode_fps(std::optional<float> explicit_fps, const Safetensors& st, int lat_t, int n_audio) {
  if (explicit_fps.has_value()) return *explicit_fps;
  if (const std::optional<float> meta_fps = read_metadata_fps(st); meta_fps.has_value()) return *meta_fps;
  if (n_audio > 0) {
    const int exp_12 = expected_audio_tokens(lat_t, 12.5);
    const int exp_25 = expected_audio_tokens(lat_t, 25.0);
    return (std::abs(n_audio - exp_12) < std::abs(n_audio - exp_25)) ? 12.5f : 25.0f;
  }
  return 25.0f;
}

}  // namespace tela::models::magi2
