#pragma once

#include "core/checked.h"
#include "gpu/memory_plan.h"
#include "models/common/guidance.h"
#include "models/common/sampler.h"
#include "models/magi2/config.h"
#include "models/magi2/schedule.h"
#include "plan/types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <string>

namespace tela::models::magi2 {

inline constexpr std::size_t k_vram_align_bytes = 256u;
inline constexpr double k_piece_compute_ms = 2.0;

struct WeightBudgetConfig {
  std::size_t vram_cap_bytes = 0;        // 0 = uncapped (core/capacity.h convention)
  bool allow_resident_weights = true;    // false = stream-only (Tier-0 disabled)
  std::optional<std::size_t> host_pin_budget_bytes;
  std::size_t host_pin_reserve_bytes = 0;
  bool enable_tier1 = true;

  bool operator==(const WeightBudgetConfig&) const noexcept = default;
};

inline std::size_t ring_arena_bytes(int slots, std::size_t slot_bytes, std::size_t upload_scratch_bytes = 0,
                                    std::size_t align = k_vram_align_bytes) {
  if (slots <= 0 || slot_bytes == 0u) return 0u;
  const std::size_t slot_total = checked::mul(slot_bytes, static_cast<std::size_t>(slots));
  return checked::add(checked::round_up(slot_total, align), checked::round_up(upload_scratch_bytes, align));
}

struct StepArenaParams {
  std::size_t vid_elems = 0;
  std::size_t vid_all_elems = 0;
  std::size_t aud_elems = 0;
  std::size_t aud_all_elems = 0;
  std::size_t text_bf16_elems = 0;
  std::size_t cond_rows = 0;
  std::size_t max_total_rows = 0;
  std::size_t plan_state_bytes = 0;
  bool is_windowed = false;
  bool need_prefix_aug = false;
  bool need_uncond = false;
  std::size_t uncond_text_bf16_elems = 0;
  std::size_t uncond_rows = 0;
  bool need_v_mask = false;
  bool need_init_clean_vid = false;
  bool need_init_prev_vid = false;
  bool need_a_mask = false;
  bool need_init_prev_aud = false;
};

inline StepArenaSpec build_step_arena_spec(const StepArenaParams& p) noexcept {
  StepArenaSpec s{};
  s.vid_elems = p.vid_elems;
  s.vid_all_elems = p.vid_all_elems;
  s.aud_elems = p.aud_elems;
  s.aud_all_elems = p.aud_all_elems;
  s.v_vid_lat_elems = p.is_windowed ? p.vid_elems : 0u;
  s.v_aud_lat_elems = p.is_windowed ? p.aud_elems : 0u;
  s.prefix_aug_vid_elems = (p.is_windowed && p.need_prefix_aug) ? p.vid_elems : 0u;
  s.text_bf16_elems = p.text_bf16_elems;
  s.coords_rows = p.is_windowed ? p.max_total_rows : p.cond_rows;
  s.max_total_rows = p.max_total_rows;
  s.plan_state_bytes = p.plan_state_bytes;
  s.uncond_text_bf16_elems = p.need_uncond ? p.uncond_text_bf16_elems : 0u;
  s.uncond_rows = p.need_uncond ? (p.is_windowed ? p.max_total_rows : p.uncond_rows) : 0u;
  s.mask_vid_elems = p.need_v_mask ? p.vid_elems : 0u;
  s.init_clean_vid_elems = (!p.is_windowed && p.need_init_clean_vid) ? p.vid_elems : 0u;
  s.init_prev_vid_elems = (!p.is_windowed && p.need_init_prev_vid) ? p.vid_elems : 0u;
  s.mask_aud_elems = p.need_a_mask ? p.aud_elems : 0u;
  s.init_prev_aud_elems = (!p.is_windowed && p.need_init_prev_aud) ? p.aud_elems : 0u;
  return s;
}

struct SamplerArenaSpec {
  std::size_t vid_elems = 0;
  std::size_t aud_elems = 0;
  model::Sampler sampler = model::Sampler::euler;
  float cfg_scale = 1.0f;
  model::GuidanceConfig guidance{};
  plan::StepCache step_cache = plan::StepCache::off;
};

struct SamplerArenaLayout {
  std::size_t x0_v = 0;
  std::size_t x0_a = 0;
  std::size_t uncond_v = 0;
  std::size_t uncond_a = 0;
  std::size_t slg_v = 0;
  std::size_t slg_a = 0;
  std::size_t saved_v = 0;
  std::size_t saved_a = 0;
  std::size_t mom_v = 0;
  std::size_t mom_a = 0;
  std::size_t prev_v = 0;
  std::size_t prev_a = 0;
  std::size_t prev2_v = 0;
  std::size_t prev2_a = 0;
  std::size_t mid_x_v = 0;
  std::size_t mid_x_a = 0;
  std::size_t mid_d_v = 0;
  std::size_t mid_d_a = 0;
  std::size_t g_scratch_v = 0;
  std::size_t g_scratch_a = 0;
  std::size_t sc_prev_v = 0;
  std::size_t sc_prev_a = 0;
  std::size_t sc_prev2_v = 0;
  std::size_t sc_prev2_a = 0;
  std::size_t sc_sums = 0;
  std::size_t sc_bad_flag = 0;
  std::size_t total_bytes = 0;
};

inline SamplerArenaLayout plan_sampler_arena(const SamplerArenaSpec& s) {
  const bool need_cfg = s.cfg_scale > 1.0f;
  const bool need_slg = s.guidance.has_slg();
  const bool need_uncond = need_cfg;
  const bool need_saved = (need_cfg && s.guidance.cfg_norm_strength > 0.0f) || need_slg;
  const bool need_apg_mom = need_cfg && s.guidance.mode == model::CfgMode::apg && s.guidance.apg_momentum != 0.0f;
  const int hist_count = model::history_count(s.sampler);
  const bool need_hist = hist_count > 0;
  const bool need_hist2 = hist_count > 1;
  const bool need_sub = model::stage_count(s.sampler) > 1;
  const bool need_g_scratch = need_cfg || need_slg;
  const bool use_tea = (s.step_cache == plan::StepCache::tea);
  const bool use_taylor = (s.step_cache == plan::StepCache::taylor);
  const bool step_cache_active = use_tea || use_taylor;

  const std::size_t vb = checked::mul(s.vid_elems, sizeof(float));
  const std::size_t ab = checked::mul(s.aud_elems, sizeof(float));

  SamplerArenaLayout out{};
  std::size_t off = 0;
  auto take = [&](std::size_t bytes) -> std::size_t {
    off = checked::round_up(off, k_vram_align_bytes);
    const std::size_t cur = off;
    off = checked::add(off, bytes);
    return cur;
  };
  out.x0_v = take(vb);
  out.x0_a = take(ab);
  out.uncond_v = need_uncond ? take(vb) : 0u;
  out.uncond_a = need_uncond ? take(ab) : 0u;
  out.slg_v = need_slg ? take(vb) : 0u;
  out.slg_a = need_slg ? take(ab) : 0u;
  out.saved_v = need_saved ? take(vb) : 0u;
  out.saved_a = need_saved ? take(ab) : 0u;
  out.mom_v = need_apg_mom ? take(vb) : 0u;
  out.mom_a = need_apg_mom ? take(ab) : 0u;
  out.prev_v = need_hist ? take(vb) : 0u;
  out.prev_a = need_hist ? take(ab) : 0u;
  out.prev2_v = need_hist2 ? take(vb) : 0u;
  out.prev2_a = need_hist2 ? take(ab) : 0u;
  out.mid_x_v = need_sub ? take(vb) : 0u;
  out.mid_x_a = need_sub ? take(ab) : 0u;
  out.mid_d_v = need_sub ? take(vb) : 0u;
  out.mid_d_a = need_sub ? take(ab) : 0u;
  out.g_scratch_v = need_g_scratch ? take(model::guidance::k_scratch_bytes) : 0u;
  out.g_scratch_a = need_g_scratch ? take(model::guidance::k_scratch_bytes) : 0u;
  out.sc_prev_v = step_cache_active ? take(vb) : 0u;
  out.sc_prev_a = step_cache_active ? take(ab) : 0u;
  out.sc_prev2_v = use_taylor ? take(vb) : 0u;
  out.sc_prev2_a = use_taylor ? take(ab) : 0u;
  out.sc_sums = step_cache_active ? take(4u * sizeof(double)) : 0u;
  out.sc_bad_flag = step_cache_active ? take(sizeof(std::int32_t)) : 0u;
  out.total_bytes = checked::round_up(off, k_vram_align_bytes);
  return out;
}

inline std::size_t sampler_arena_bytes(const SamplerArenaSpec& s) {
  return plan_sampler_arena(s).total_bytes;
}

struct WorkspacePlan {
  int moe_token_chunk = 0;
  int ring_slots = 0;
  bool allow_w2_hoist = true;

  bool operator==(const WorkspacePlan&) const noexcept = default;
};

struct VramPlanInput {
  std::size_t total_usable_bytes = 0;
  std::span<const std::size_t> piece_bytes{};
  std::size_t piece_align_bytes = k_vram_align_bytes;
  int min_ring_slots = 2;
  std::size_t ring_slot_bytes = 0;
  std::size_t upload_scratch_bytes = 0;
  std::size_t fixed_work_bytes = 0;
  std::size_t base_dit_scratch_bytes = 0;
  std::size_t streamed_base_dit_scratch_bytes = 0;
  std::size_t compact_base_dit_scratch_bytes = 0;
  std::size_t compact_streamed_base_dit_scratch_bytes = 0;
  int total_rows = 0;
  std::size_t moe_bytes_per_token = 0;
  bool allow_resident_weights = true;
  double pcie_gbps = vram::k_default_pcie_gbps;
  double piece_compute_ms = k_piece_compute_ms;
};

struct VramPlan {
  bool fits = false;
  bool all_resident = false;
  bool allow_w2_hoist = true;
  std::size_t weight_vram_target = 0;
  int ring_slots = 0;
  int moe_token_chunk = k_min_moe_token_chunk;
  std::size_t dit_scratch_bytes = 0;
  std::size_t ring_bytes = 0;
  std::size_t peak_bytes = 0;
  std::size_t min_required_bytes = 0;

  constexpr WorkspacePlan workspace_plan() const noexcept {
    return WorkspacePlan{moe_token_chunk, ring_slots, allow_w2_hoist};
  }
};

struct VramBudgetFailure {
  std::size_t required_bytes = 0;
  std::size_t usable_bytes = 0;
  std::size_t cap_bytes = 0;
  int window_t = 0;
  int window_frames = 0;
  int max_fit_window_frames = 0;
  bool explicit_window = false;
};

inline std::string format_vram_budget_error(const VramBudgetFailure& f) {
  constexpr double k_gib = 1024.0 * 1024.0 * 1024.0;
  std::string msg = std::format("magi2: workspace requires {:.2f} GiB VRAM but only {:.2f} GiB is usable",
                                static_cast<double>(f.required_bytes) / k_gib,
                                static_cast<double>(f.usable_bytes) / k_gib);
  if (f.cap_bytes > 0u) {
    msg += std::format(" under --vram-budget {:.2f} GiB", static_cast<double>(f.cap_bytes) / k_gib);
  }
  if (f.window_t > 0) {
    msg += std::format(" for window_t={}", f.window_t);
    if (f.window_frames > 0) {
      msg += std::format(" ({} frames)", f.window_frames);
    }
  }
  if (f.max_fit_window_frames > 0) {
    msg += std::format("; pass --window-frames {}", f.max_fit_window_frames);
    if (f.explicit_window) {
      msg += " or --window-frames auto";
    }
  } else {
    msg += "; raise --vram-budget or lower --resolution";
  }
  return msg;
}

inline VramPlan plan_vram(const VramPlanInput& in) {
  const std::size_t align = (in.piece_align_bytes > 0u) ? in.piece_align_bytes : k_vram_align_bytes;

  auto moe_scratch = [&](int chunk) -> std::size_t {
    if (in.moe_bytes_per_token == 0u || in.total_rows <= 0 || chunk <= 0) return 0u;
    const std::size_t rows = static_cast<std::size_t>(std::min(in.total_rows, chunk));
    return checked::mul(in.moe_bytes_per_token, rows);
  };

  std::size_t total_piece_bytes = 0;
  std::size_t max_piece_bytes = 0;
  for (std::size_t b : in.piece_bytes) {
    const std::size_t ab = checked::round_up(b, align);
    total_piece_bytes = vram::sat_add(total_piece_bytes, ab);
    max_piece_bytes = std::max(max_piece_bytes, ab);
  }
  const int n_pieces = static_cast<int>(in.piece_bytes.size());
  const std::size_t slot_bytes = (in.ring_slot_bytes > 0u) ? in.ring_slot_bytes : max_piece_bytes;

  auto plan_for_scratch = [&](std::size_t res_base, std::size_t stream_base, bool allow_w2_hoist) -> VramPlan {
    auto dit_scratch = [&](std::size_t base_bytes, int chunk) -> std::size_t {
      return checked::round_up(checked::add(base_bytes, moe_scratch(chunk)), align);
    };
    auto pick_chunk_fitting = [&](std::size_t base_bytes, std::size_t avail_for_dit_scratch) -> int {
      int chunk = pick_moe_token_chunk(in.total_rows, in.moe_bytes_per_token,
                                       vram::sat_sub(avail_for_dit_scratch, base_bytes));
      while (chunk > k_min_moe_token_chunk && dit_scratch(base_bytes, chunk) > avail_for_dit_scratch) {
        chunk = std::max(k_min_moe_token_chunk, chunk - k_moe_token_chunk_align);
      }
      return chunk;
    };

    if (n_pieces == 0) {
      const std::size_t min_s = dit_scratch(res_base, k_min_moe_token_chunk);
      const std::size_t min_req = vram::sat_add(in.fixed_work_bytes, min_s);
      VramPlan out{};
      out.allow_w2_hoist = allow_w2_hoist;
      out.min_required_bytes = min_req;
      if (in.total_usable_bytes == 0u || min_req > in.total_usable_bytes) {
        out.dit_scratch_bytes = min_s;
        return out;
      }
      out.fits = true;
      out.all_resident = true;
      out.moe_token_chunk = pick_chunk_fitting(res_base, vram::sat_sub(in.total_usable_bytes, in.fixed_work_bytes));
      out.dit_scratch_bytes = dit_scratch(res_base, out.moe_token_chunk);
      out.peak_bytes = vram::sat_add(in.fixed_work_bytes, out.dit_scratch_bytes);
      return out;
    }

    const std::size_t min_res_scratch = dit_scratch(res_base, k_min_moe_token_chunk);
    const std::size_t min_stream_scratch = dit_scratch(stream_base, k_min_moe_token_chunk);
    const std::size_t all_res_min =
        vram::sat_add(vram::sat_add(in.fixed_work_bytes, total_piece_bytes), min_res_scratch);
    if (in.allow_resident_weights && in.total_usable_bytes > 0u && all_res_min <= in.total_usable_bytes) {
      const int chunk_0 = pick_chunk_fitting(
          res_base, vram::sat_sub(in.total_usable_bytes, vram::sat_add(in.fixed_work_bytes, total_piece_bytes)));
      const std::size_t s0 = dit_scratch(res_base, chunk_0);
      const std::array<vram::Option, 1> res_opt = {{
          vram::Option{
              .fixed_bytes = in.fixed_work_bytes,
              .workspace_bytes = s0,
              .ring_bytes = 0u,
              .extra_ms = 0.0,
              .non_overlap_ms = 0.0,
              .allow_graph = true,
          },
      }};
      const vram::Pick res_pick =
          vram::pick(in.total_usable_bytes, in.piece_bytes, res_opt, in.pcie_gbps, in.piece_compute_ms);
      if (res_pick.index == 0 && res_pick.resident_blocks >= n_pieces) {
        VramPlan out{};
        out.fits = true;
        out.all_resident = true;
        out.allow_w2_hoist = allow_w2_hoist;
        out.weight_vram_target = total_piece_bytes;
        out.ring_slots = 0;
        out.ring_bytes = 0u;
        out.moe_token_chunk = chunk_0;
        out.dit_scratch_bytes = s0;
        out.peak_bytes = res_pick.peak_bytes;
        out.min_required_bytes = all_res_min;
        return out;
      }
    }

    const int min_s = std::clamp(in.min_ring_slots, 1, n_pieces);
    const int plus_s = std::min(min_s + 1, n_pieces);
    const std::size_t ring_min = ring_arena_bytes(min_s, slot_bytes, in.upload_scratch_bytes, align);
    const std::size_t ring_plus_est =
        (plus_s > min_s) ? ring_arena_bytes(plus_s, slot_bytes, in.upload_scratch_bytes, align) : ring_min;

    int stream_chunk = k_min_moe_token_chunk;
    if (in.allow_resident_weights) {
      const std::size_t avail_for_stream =
          vram::sat_sub(in.total_usable_bytes, vram::sat_add(in.fixed_work_bytes, ring_min));
      const std::size_t headroom_above_base = vram::sat_sub(
          vram::sat_sub(in.total_usable_bytes, vram::sat_add(in.fixed_work_bytes, ring_plus_est)),
          dit_scratch(stream_base, k_stream_moe_chunk));
      stream_chunk = pick_stream_moe_chunk(in.total_rows, in.moe_bytes_per_token,
                                           vram::sat_sub(avail_for_stream, stream_base), headroom_above_base);
      while (stream_chunk > k_min_moe_token_chunk && dit_scratch(stream_base, stream_chunk) > avail_for_stream) {
        stream_chunk = std::max(k_min_moe_token_chunk, stream_chunk - k_moe_token_chunk_align);
      }
    }
    const std::size_t stream_scratch = dit_scratch(stream_base, stream_chunk);

    std::array<vram::Option, 2> options{};
    std::array<int, 2> opt_slots{};
    std::array<std::size_t, 2> opt_ring{};
    std::size_t n_opts = 0;

    if (plus_s > min_s) {
      const std::size_t ring_plus = ring_arena_bytes(plus_s, slot_bytes, in.upload_scratch_bytes, align);
      options[n_opts] = vram::Option{
          .fixed_bytes = in.fixed_work_bytes,
          .workspace_bytes = stream_scratch,
          .ring_bytes = ring_plus,
          .extra_ms = 0.0,
          .non_overlap_ms = 0.0,
          .allow_graph = false,
      };
      opt_slots[n_opts] = plus_s;
      opt_ring[n_opts] = ring_plus;
      ++n_opts;
    }

    options[n_opts] = vram::Option{
        .fixed_bytes = in.fixed_work_bytes,
        .workspace_bytes = stream_scratch,
        .ring_bytes = ring_min,
        .extra_ms = 50.0,
        .non_overlap_ms = 0.0,
        .allow_graph = false,
    };
    opt_slots[n_opts] = min_s;
    opt_ring[n_opts] = ring_min;
    ++n_opts;

    const std::span<const std::size_t> weight_span =
        in.allow_resident_weights ? in.piece_bytes : std::span<const std::size_t>{};
    const vram::Pick picked = vram::pick(in.total_usable_bytes, weight_span,
                                         std::span<const vram::Option>(options.data(), n_opts), in.pcie_gbps,
                                         in.piece_compute_ms);

    const std::size_t stream_min = vram::sat_add(vram::sat_add(in.fixed_work_bytes, min_stream_scratch), ring_min);
    VramPlan out{};
    out.allow_w2_hoist = allow_w2_hoist;
    out.min_required_bytes = in.allow_resident_weights ? std::min(all_res_min, stream_min) : stream_min;
    if (in.total_usable_bytes == 0u || picked.index < 0) {
      out.fits = false;
      out.ring_slots = min_s;
      out.moe_token_chunk = k_min_moe_token_chunk;
      out.dit_scratch_bytes = min_stream_scratch;
      out.ring_bytes = ring_min;
      return out;
    }

    const std::size_t idx = static_cast<std::size_t>(picked.index);
    if (in.allow_resident_weights && picked.resident_blocks >= n_pieces && all_res_min <= in.total_usable_bytes) {
      out.fits = true;
      out.all_resident = true;
      out.weight_vram_target = total_piece_bytes;
      out.ring_slots = 0;
      out.ring_bytes = 0u;
      out.moe_token_chunk = k_min_moe_token_chunk;
      out.dit_scratch_bytes = min_res_scratch;
      out.peak_bytes = vram::sat_add(vram::sat_add(in.fixed_work_bytes, total_piece_bytes), min_res_scratch);
      return out;
    }

    out.fits = true;
    out.all_resident = false;
    out.ring_slots = opt_slots[idx];
    out.ring_bytes = opt_ring[idx];
    if (in.allow_resident_weights) {
      out.moe_token_chunk = stream_chunk;
      out.dit_scratch_bytes = stream_scratch;
      const std::size_t non_weight = vram::sat_add(vram::sat_add(in.fixed_work_bytes, stream_scratch), out.ring_bytes);
      out.weight_vram_target = vram::sat_sub(in.total_usable_bytes, non_weight);
      out.peak_bytes = vram::sat_add(non_weight, std::min(out.weight_vram_target, total_piece_bytes));
    } else {
      const std::size_t avail_stream =
          vram::sat_sub(in.total_usable_bytes, vram::sat_add(in.fixed_work_bytes, out.ring_bytes));
      out.moe_token_chunk = pick_chunk_fitting(stream_base, avail_stream);
      out.dit_scratch_bytes = dit_scratch(stream_base, out.moe_token_chunk);
      out.weight_vram_target = 0u;
      out.peak_bytes = vram::sat_add(vram::sat_add(in.fixed_work_bytes, out.dit_scratch_bytes), out.ring_bytes);
    }
    return out;
  };

  const std::size_t fast_res_base = in.base_dit_scratch_bytes;
  const std::size_t fast_stream_base =
      (in.streamed_base_dit_scratch_bytes > 0u) ? in.streamed_base_dit_scratch_bytes : fast_res_base;
  const VramPlan fast = plan_for_scratch(fast_res_base, fast_stream_base, true);
  if (fast.fits) return fast;

  const std::size_t compact_res_base =
      (in.compact_base_dit_scratch_bytes > 0u) ? std::min(in.compact_base_dit_scratch_bytes, fast_res_base)
                                               : fast_res_base;
  const std::size_t compact_stream_base =
      (in.compact_streamed_base_dit_scratch_bytes > 0u)
          ? std::min(in.compact_streamed_base_dit_scratch_bytes, fast_stream_base)
          : ((in.streamed_base_dit_scratch_bytes == 0u) ? compact_res_base : fast_stream_base);
  if (compact_res_base < fast_res_base || compact_stream_base < fast_stream_base) {
    return plan_for_scratch(compact_res_base, compact_stream_base, false);
  }
  return fast;
}

}  // namespace tela::models::magi2
