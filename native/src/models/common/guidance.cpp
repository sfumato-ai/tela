#include "models/common/guidance.h"

#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tela::model {
namespace {

using parse::ascii_lower;
using parse::fail;
using parse::number;
using parse::split;
using parse::trim;

std::uint64_t parse_slg_blocks(std::string_view key, std::string_view value, std::string_view blocks_sv,
                               int max_blocks) {
  if (blocks_sv.empty()) fail(key, value, "missing block indices before ':'");
  if (blocks_sv == "off" || blocks_sv == "none") fail(key, value, "'off' takes no modifiers");
  const int limit = std::clamp(max_blocks, 1, 64);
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
    if (lo < 0 || hi >= limit) {
      fail(key, value, "block index must be in [0, " + std::to_string(limit - 1) + "]");
    }
    for (int b = lo; b <= hi; ++b) mask |= (std::uint64_t(1) << b);
  }
  return mask;
}

}  // namespace

void parse_guidance(GuidanceConfig& dst, std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  if (low.empty()) {
    fail(key, value,
         "wanted off, linear, zero-star[:zero-init], apg[:eta[:norm_thresh[:momentum]]], tcfg, or norm=<f>[:pre|:post]");
  }
  GuidanceConfig parsed{};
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
      const float strength = number<float>(key, value, parts[0]);
      if (!std::isfinite(strength) || strength < 0.0f) fail(key, value, "norm strength must be finite and >= 0");
      if (parts.size() == 2u) {
        if (parts[1] == "pre") parsed.cfg_norm_pre = true;
        else if (parts[1] != "post") fail(key, value, "norm modifier must be :pre or :post");
      }
      parsed.cfg_norm_strength = strength;
      has_norm = true;
    } else {
      const std::vector<std::string_view> parts = split(tok, ':');
      if (parts[0] == "linear") {
        if (has_mode) fail(key, value, "duplicate CFG combine mode");
        if (parts.size() > 1u) fail(key, value, "linear takes no modifiers");
        parsed.mode = CfgMode::linear;
        has_mode = true;
      } else if (parts[0] == "zero-star" || parts[0] == "zero_star") {
        if (has_mode) fail(key, value, "duplicate CFG combine mode");
        if (parts.size() > 2u) fail(key, value, "too many modifiers for zero-star");
        if (parts.size() == 2u && parts[1] != "zero-init" && parts[1] != "zero_init") {
          fail(key, value, "unknown zero-star modifier (wanted :zero-init)");
        }
        parsed.mode = CfgMode::zero_star;
        parsed.zero_star_init_zero = (parts.size() == 2u);
        has_mode = true;
      } else if (parts[0] == "apg") {
        if (has_mode) fail(key, value, "duplicate CFG combine mode");
        if (parts.size() > 4u) fail(key, value, "wanted apg[:eta[:norm_thresh[:momentum]]]");
        parsed.mode = CfgMode::apg;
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

void parse_slg(GuidanceConfig& dst, std::string_view key, std::string_view value, int max_blocks) {
  const std::string low = ascii_lower(trim(value));
  if (low.empty()) fail(key, value, "wanted off or <blocks>[:scale=<f>][:range=<a..b>][:rescale=<0..1>]");
  GuidanceConfig parsed{};
  if (low != "off" && low != "none") {
    const std::vector<std::string_view> parts = split(low, ':');
    parsed.slg_block_mask = parse_slg_blocks(key, value, trim(parts[0]), max_blocks);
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
        const float scale = number<float>(key, value, mv);
        if (!std::isfinite(scale) || scale < 0.0f) fail(key, value, "scale must be finite and >= 0");
        parsed.slg_scale = scale;
        has_scale = true;
      } else if (mk == "range") {
        if (has_range) fail(key, value, "duplicate 'range' modifier");
        const std::size_t sep = mv.find("..");
        if (sep == std::string_view::npos || mv.find("..", sep + 2u) != std::string_view::npos) {
          fail(key, value, "range must be <start>..<end> in [0, 1]");
        }
        const float start = number<float>(key, value, trim(mv.substr(0, sep)));
        const float end = number<float>(key, value, trim(mv.substr(sep + 2u)));
        if (!std::isfinite(start) || !std::isfinite(end) || !(start >= 0.0f && end <= 1.0f && start <= end)) {
          fail(key, value, "range must satisfy 0 <= start <= end <= 1");
        }
        parsed.slg_start = start;
        parsed.slg_end = end;
        has_range = true;
      } else if (mk == "rescale") {
        if (has_rescale) fail(key, value, "duplicate 'rescale' modifier");
        const float rescale = number<float>(key, value, mv);
        if (!std::isfinite(rescale) || !(rescale >= 0.0f && rescale <= 1.0f)) {
          fail(key, value, "rescale must be in [0, 1]");
        }
        parsed.slg_rescale = rescale;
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

void parse_audio_cfg(GuidanceConfig& dst, std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim(value));
  if (low.empty()) fail(key, value, "wanted off or <scale>[:<sigma_min>[..<sigma_max>][:<rescale>]]");
  GuidanceConfig parsed{};
  if (low != "off" && low != "none") {
    std::vector<std::string_view> parts;
    bool has_mode = false;
    for (const std::string_view raw_part : split(low, ':')) {
      const std::string_view tok = trim(raw_part);
      if (tok == "time_reversed" || tok == "time-reversed" || tok == "mode=time_reversed" ||
          tok == "mode=time-reversed") {
        if (has_mode) fail(key, value, "duplicate mode token in audio-cfg");
        has_mode = true;
        continue;
      }
      if (tok.starts_with("mode=")) fail(key, value, "audio-cfg only supports mode=time_reversed");
      parts.push_back(tok);
    }
    if (parts.empty() || parts.size() > 3u || parts[0].empty() || (parts.size() >= 2u && parts.back().empty())) {
      fail(key, value, "wanted off or <scale>[:<sigma_min>[..<sigma_max>][:<rescale>]]");
    }
    const float scale = number<float>(key, value, parts[0]);
    if (!std::isfinite(scale) || scale < 0.0f) fail(key, value, "audio-cfg scale must be finite and >= 0");
    parsed.audio_cfg_scale = scale;
    if (parts.size() >= 2u && !parts[1].empty()) {
      const std::string_view sv = parts[1];
      const std::size_t sep = sv.find("..");
      if (sep == std::string_view::npos) {
        parsed.audio_cfg_sigma_min = number<float>(key, value, sv);
        parsed.audio_cfg_sigma_max = 1.0f;
      } else {
        if (sv.find("..", sep + 2u) != std::string_view::npos || sv.find("...") != std::string_view::npos) {
          fail(key, value, "sigma window must be <sigma_min> or <sigma_min>..<sigma_max> in [0, 1]");
        }
        parsed.audio_cfg_sigma_min = number<float>(key, value, trim(sv.substr(0, sep)));
        parsed.audio_cfg_sigma_max = number<float>(key, value, trim(sv.substr(sep + 2u)));
      }
      if (!std::isfinite(parsed.audio_cfg_sigma_min) || !std::isfinite(parsed.audio_cfg_sigma_max) ||
          parsed.audio_cfg_sigma_min < 0.0f || parsed.audio_cfg_sigma_max > 1.0f ||
          parsed.audio_cfg_sigma_min > parsed.audio_cfg_sigma_max) {
        fail(key, value, "sigma window must satisfy 0 <= sigma_min <= sigma_max <= 1");
      }
    }
    if (parts.size() == 3u && !parts[2].empty()) {
      const float rescale = number<float>(key, value, parts[2]);
      if (!std::isfinite(rescale) || rescale < 0.0f || rescale > 1.0f) {
        fail(key, value, "audio-cfg rescale must be in [0, 1]");
      }
      parsed.audio_cfg_rescale = rescale;
    }
  }
  dst.audio_cfg_scale = parsed.audio_cfg_scale;
  dst.audio_cfg_sigma_min = parsed.audio_cfg_sigma_min;
  dst.audio_cfg_sigma_max = parsed.audio_cfg_sigma_max;
  dst.audio_cfg_rescale = parsed.audio_cfg_rescale;
}

}  // namespace tela::model
