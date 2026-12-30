#include "plan/types.h"

#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace tela::plan {
namespace {

using parse::fail;
using parse::number;

bool parse_on_off(std::string_view key, std::string_view value) {
  if (value.empty() || value == "on" || value == "1") return true;
  if (value == "off" || value == "0") return false;
  fail(key, value, "on or off");
}

void parse_ref_cache(Settings& settings, std::string_view key, std::string_view value) {
  const std::string low = parse::ascii_lower(value);
  settings.ref_cache_mask = 0;
  if (low == "off" || low == "false") {
    settings.ref_cache = RefCache::off;
    return;
  }
  if (low.empty() || low == "dna" || low == "on" || low == "true") {
    settings.ref_cache = RefCache::on;
    return;
  }
  if (low == "auto") {
    settings.ref_cache = RefCache::auto_;
    return;
  }
  std::string_view steps_sv = low;
  if (steps_sv.starts_with("dna:")) steps_sv.remove_prefix(4);
  if (steps_sv.empty()) fail(key, value, "off, auto, dna, or dna:<steps> (e.g. dna:0,3)");
  std::uint64_t mask = 1ULL;
  for (std::size_t from = 0;;) {
    const std::size_t comma = steps_sv.find(',', from);
    const std::string_view part = steps_sv.substr(from, comma == std::string_view::npos ? comma : comma - from);
    if (part.empty()) fail(key, value, "off, auto, dna, or dna:<steps> (e.g. dna:0,3)");
    const int step = number<int>(key, value, part);
    if (step < 0 || step >= 64) fail(key, value, "step index must be in [0, 63]");
    mask |= (std::uint64_t(1) << step);
    if (comma == std::string_view::npos) break;
    from = comma + 1;
  }
  settings.ref_cache = RefCache::steps;
  settings.ref_cache_mask = mask;
}

}  // namespace

bool set(Settings& settings, std::string_view key, std::string_view value, int max_blocks) {
  std::string k(key);
  std::replace(k.begin(), k.end(), '_', '-');
  const int default_reuse = max_blocks > 0 ? scaled_blocks(k_default_reuse_ratio, max_blocks) : k_reuse_auto;
  auto set_default_reuse = [&](bool enable_adaptive) {
    if (settings.reuse_explicit) return;
    settings.reuse_blocks = enable_adaptive ? default_reuse : 0;
    settings.reuse_adaptive = enable_adaptive;
  };
  if (k == "spark") {
    settings.variant = parse_on_off(key, value) ? Variant::spark : Variant::dense;
  } else if (k == "spark-warmup") {
    const float v = number<float>(key, value, value);
    if (!(v >= 0.f && v <= 1.f)) fail(key, value, "must be in [0, 1]");
    settings.warmup = v;
    settings.warmup_explicit = true;
  } else if (k == "spark-min-rows") {
    const int v = number<int>(key, value, value);
    if (v < 0) fail(key, value, "must be 0 or more");
    settings.min_rows = v;
  } else if (k == "spark-topk") {
    const float v = number<float>(key, value, value);
    if (!(v > 0.f && v < 1.f)) fail(key, value, "must be in (0, 1)");
    settings.topk = v;
  } else if (k == "spark-tau") {
    const float v = number<float>(key, value, value);
    if (!(v > 0.f && v < std::numeric_limits<float>::infinity())) fail(key, value, "must be positive and finite");
    settings.tau = v;
  } else if (k == "spark-reblock-reuse") {
    settings.reblock_reuse = parse_on_off(key, value);
  } else if (k == "step-cache") {
    if (value == "off") {
      settings.step_cache = StepCache::off;
      settings.reuse_blocks = 0;
      settings.reuse_adaptive = settings.reuse_explicit = false;
    } else if (value == "reuse") {
      settings.step_cache = StepCache::reuse;
      set_default_reuse(true);
    } else if (value == "tea" || value == "reuse+tea") {
      settings.step_cache = StepCache::tea;
      set_default_reuse(value == "reuse+tea");
    } else if (value == "taylor" || value == "reuse+taylor") {
      settings.step_cache = StepCache::taylor;
      set_default_reuse(value == "reuse+taylor");
    } else if (value == "liteca") {
      settings.step_cache = StepCache::liteca;
      settings.reuse_blocks = 0;
      settings.reuse_adaptive = settings.reuse_explicit = false;
    } else {
      fail(key, value, "off, reuse, tea, taylor, reuse+tea, reuse+taylor or liteca");
    }
  } else if (k == "step-cache-thresh") {
    const float v = number<float>(key, value, value);
    if (!(v > 0.f && std::isfinite(v))) fail(key, value, "must be positive and finite");
    settings.tea_threshold = v;
  } else if (k == "step-cache-alpha") {
    const float v = number<float>(key, value, value);
    if (!(std::isfinite(v) && v >= -1.f && v <= 2.f)) fail(key, value, "must be finite and in [-1, 2]");
    settings.taylor_alpha = v;
  } else if (k == "qkv-chunk") {
    if (value == "auto") settings.qkv_chunk = -1;
    else if (value == "off" || value == "0" || value == "false") settings.qkv_chunk = 0;
    else {
      const int n = number<int>(key, value, value);
      if (n < 64 || (n % 64) != 0) fail(key, value, "must be auto, off, or a positive multiple of 64");
      settings.qkv_chunk = n;
    }
  } else if (k == "swiglu-quant") {
    settings.swiglu_quant = parse_on_off(key, value);
  } else if (k == "reuse-schedule") {
    if (value != "adaptive" && value != "flat") fail(key, value, "adaptive or flat");
    const bool adaptive = (value == "adaptive");
    settings.reuse_adaptive = adaptive;
    settings.reuse_explicit = !adaptive;
    settings.reuse_blocks = (!adaptive && settings.reuse_blocks != 0) ? settings.reuse_blocks : default_reuse;
    if (settings.step_cache == StepCache::off) settings.step_cache = StepCache::reuse;
  } else if (k == "reuse") {
    const bool on = parse_on_off(key, value);
    settings.reuse_explicit = on;
    settings.reuse_adaptive = false;
    settings.reuse_blocks = on ? (settings.reuse_blocks != 0 ? settings.reuse_blocks : default_reuse) : 0;
    if (on && settings.step_cache == StepCache::off) settings.step_cache = StepCache::reuse;
    else if (!on && settings.step_cache == StepCache::reuse) settings.step_cache = StepCache::off;
  } else if (k == "reuse-blocks") {
    const int n = number<int>(key, value, value);
    if (n < 0 || (max_blocks > 0 && n > max_blocks))
      fail(key, value, max_blocks > 0 ? ("must be in [0, " + std::to_string(max_blocks) + "]") : "must be 0 or more");
    settings.reuse_blocks = n;
    settings.reuse_adaptive = false;
    settings.reuse_explicit = n > 0;
    if (n > 0 && settings.step_cache == StepCache::off) settings.step_cache = StepCache::reuse;
    else if (n == 0 && settings.step_cache == StepCache::reuse) settings.step_cache = StepCache::off;
  } else if (k == "reuse-anchor") {
    const int n = number<int>(key, value, value);
    if (n < 0) fail(key, value, "must be 0 or more");
    settings.reuse_anchor = n;
  } else if (k == "ref-cache") {
    parse_ref_cache(settings, key, value);
  } else {
    return false;
  }
  return true;
}

}  // namespace tela::plan
