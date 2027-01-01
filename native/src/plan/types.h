#pragma once

#include "core/checked.h"
#include "core/os.h"
#include "core/parse.h"
#include "plan/layout.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

namespace tela::plan {

inline constexpr int k_reuse_auto = -1;
inline constexpr double k_default_reuse_ratio = 0.60;
inline constexpr double k_adaptive_step1_ratio = 0.48;
inline constexpr double k_adaptive_step2_ratio = 0.60;
inline constexpr double k_adaptive_max_ratio = 0.72;
inline constexpr double k_ref_cache_auto_ratio = 0.35;

inline int scaled_blocks(double ratio, int blocks) noexcept {
  return blocks > 0 ? std::clamp(int(std::lround(ratio * double(blocks))), 0, blocks) : 0;
}

enum class Variant : std::uint8_t { dense, spark };
inline constexpr std::size_t k_variant_count = static_cast<std::size_t>(Variant::spark) + 1;
static_assert(k_variant_count == 2 && static_cast<std::size_t>(Variant::dense) == 0);

enum class StepCache : std::uint8_t { off, reuse, tea, taylor, liteca };
inline constexpr std::size_t k_step_cache_count = static_cast<std::size_t>(StepCache::liteca) + 1;
static_assert(k_step_cache_count == 5 && static_cast<std::size_t>(StepCache::off) == 0);

enum class CudaGraph : std::uint8_t { off, on, auto_ };
inline constexpr std::size_t k_cuda_graph_count = static_cast<std::size_t>(CudaGraph::auto_) + 1;
static_assert(k_cuda_graph_count == 3 && static_cast<std::size_t>(CudaGraph::off) == 0);

enum class RefCache : std::uint8_t { off, on, auto_, steps };
inline constexpr std::size_t k_ref_cache_count = static_cast<std::size_t>(RefCache::steps) + 1;
static_assert(k_ref_cache_count == 4 && static_cast<std::size_t>(RefCache::off) == 0);

enum class AudioSkipMode : std::uint8_t { off, long_runs_only, all_runs };
inline constexpr std::size_t k_audio_skip_mode_count = static_cast<std::size_t>(AudioSkipMode::all_runs) + 1;
static_assert(k_audio_skip_mode_count == 3 && static_cast<std::size_t>(AudioSkipMode::off) == 0);

struct Settings {
  Variant variant = Variant::dense;
  float warmup = 0.2f;
  bool warmup_explicit = false;
  int min_rows = 12288;
  float topk = 0.2f;
  float tau = 1.f;
  bool reblock_reuse = true;
  StepCache step_cache = StepCache::off;
  int reuse_blocks = 0;
  int reuse_anchor = 0;
  bool reuse_adaptive = false;
  bool reuse_explicit = false;
  float tea_threshold = 0.22f;
  float taylor_alpha = -0.15f;
  int qkv_chunk = -1;
  bool swiglu_quant = true;
  CudaGraph cuda_graph = CudaGraph::auto_;
  RefCache ref_cache = RefCache::off;
  std::uint64_t ref_cache_mask = 0;
  bool operator==(const Settings&) const = default;
};

struct ModelDims {
  int blocks = 0;
  int heads = 0;
  int head_dim = 0;
  int hidden = 0;
  int kv_heads = 0;
  int boundary_dim = 0;

  constexpr int effective_kv_heads() const noexcept { return kv_heads > 0 ? kv_heads : heads; }
  constexpr int effective_boundary_dim() const noexcept { return boundary_dim > 0 ? boundary_dim : hidden; }
  bool operator==(const ModelDims&) const = default;
};

inline constexpr std::size_t host_pin_budget_bytes(const os::HostBudget& b,
                                                   std::size_t current_owned_bytes) noexcept {
  if (!b.allow_pin) return 0;
  if (b.total_bytes == 0) return std::numeric_limits<std::size_t>::max();
  auto sat_add = [](std::size_t a, std::size_t c) noexcept {
    return c > std::numeric_limits<std::size_t>::max() - a ? std::numeric_limits<std::size_t>::max() : a + c;
  };
  const std::size_t avail_cap =
      b.budget_cap_bytes > 0 ? std::min(b.total_bytes, b.budget_cap_bytes) : b.total_bytes;
  const std::size_t avail = std::min(sat_add(b.avail_bytes, current_owned_bytes), avail_cap);
  const os::HostMemInfo mem{b.total_bytes, avail, avail, 0};
  const std::size_t ram_headroom = os::host_alloc_headroom_bytes(mem, b.budget_cap_bytes);
  const std::size_t pin_rem = sat_add(b.pin_free_bytes, current_owned_bytes);
  return std::min(ram_headroom, pin_rem);
}

bool set(Settings& settings, std::string_view key, std::string_view value, int max_blocks);

namespace detail {

inline std::string format_step_mask(std::uint64_t mask, int limit) {
  std::string out = "0";
  for (int s = 1; s < limit; ++s)
    if ((mask >> s) & 1ULL) out += "," + std::to_string(s);
  return out;
}

}  // namespace detail

inline CudaGraph parse_cuda_graph(std::string_view key, std::string_view value) {
  const std::string v = parse::ascii_lower(value);
  if (v.empty() || v == "on" || v == "1" || v == "true") return CudaGraph::on;
  if (v == "off" || v == "0" || v == "false") return CudaGraph::off;
  if (v == "auto") return CudaGraph::auto_;
  parse::fail(key, value, "off, on, or auto");
}

inline std::string ref_cache_mode_label(const Settings& settings) {
  if (settings.ref_cache == RefCache::off) return "off";
  if (settings.ref_cache == RefCache::on) return "dna";
  if (settings.ref_cache == RefCache::auto_) return "auto";
  return "dna:" + detail::format_step_mask(settings.ref_cache_mask, 64);
}

inline constexpr std::size_t k_reuse_align = 256u;

inline constexpr std::size_t reuse_raw_kv_bytes(int reusable_rows, int heads, int head_dim) noexcept {
  if (reusable_rows <= 0 || heads <= 0 || head_dim <= 0) return 0u;
  const std::size_t row_head_bytes =
      2u * static_cast<std::size_t>(head_dim) * sizeof(std::int8_t) + 2u * sizeof(float);
  return static_cast<std::size_t>(reusable_rows) * static_cast<std::size_t>(heads) * row_head_bytes;
}

inline constexpr std::size_t reuse_slot_bytes(int reusable_rows, int heads, int head_dim) noexcept {
  const std::size_t raw = reuse_raw_kv_bytes(reusable_rows, heads, head_dim);
  if (raw == 0u) return 0u;
  return (raw + k_reuse_align - 1u) & ~(k_reuse_align - 1u);
}

inline std::size_t reuse_pin_bytes(const Settings& settings, const Layout& layout, const ModelDims& dims) {
  if (dims.blocks <= 0 || dims.heads <= 0 || dims.head_dim <= 0 || layout.rows <= 0) return 0u;
  const int reusable = layout.rows - layout.reusable_begin;
  if (reusable <= 0) return 0u;

  const bool ref_active =
      (settings.ref_cache != RefCache::off) &&
      (settings.ref_cache != RefCache::auto_ ||
       (static_cast<double>(reusable) / static_cast<double>(layout.rows)) >= k_ref_cache_auto_ratio);

  int max_blocks = 0;
  if (ref_active) {
    max_blocks = dims.blocks;
  } else if (settings.reuse_blocks != 0) {
    if (settings.reuse_adaptive) {
      max_blocks = scaled_blocks(k_adaptive_max_ratio, dims.blocks);
    } else {
      const int base = (settings.reuse_blocks < 0) ? scaled_blocks(k_default_reuse_ratio, dims.blocks)
                                                   : settings.reuse_blocks;
      max_blocks = std::min(base, dims.blocks);
    }
  }
  if (max_blocks <= 0) return 0u;

  constexpr std::size_t k_bf16_bytes = 2u;
  const std::size_t eff_boundary_dim = static_cast<std::size_t>(dims.effective_boundary_dim());
  const std::size_t slot_b = reuse_slot_bytes(reusable, dims.effective_kv_heads(), dims.head_dim);
  const std::size_t bound_b =
      checked::round_up(checked::mul(checked::mul(static_cast<std::size_t>(reusable), eff_boundary_dim), k_bf16_bytes),
                        k_reuse_align);
  std::size_t total = checked::add(checked::mul(static_cast<std::size_t>(max_blocks), slot_b), bound_b);
  if (!ref_active && settings.reuse_adaptive && max_blocks > scaled_blocks(k_adaptive_step1_ratio, dims.blocks)) {
    total = checked::add(total, checked::mul(std::size_t(2), bound_b));
  }
  return total;
}

}  // namespace tela::plan
