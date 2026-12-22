#pragma once

#include "models/common/sampler_vk.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace tela::vk_model {

enum class CfgMode : std::uint8_t { linear, zero_star, apg };

struct GuidanceConfig {
  CfgMode mode = CfgMode::linear;
  bool zero_star_init_zero = false;
  float apg_eta = 1.0f;
  float apg_norm_threshold = 5.0f;
  float apg_momentum = 0.0f;
  bool tcfg = false;
  float cfg_norm_strength = 0.0f;
  bool cfg_norm_pre = false;
  std::uint64_t slg_block_mask = 0;
  float slg_scale = 0.0f;
  float slg_start = 0.01f;
  float slg_end = 0.15f;
  float slg_rescale = 0.0f;

  bool needs_cfg() const noexcept { return mode != CfgMode::linear || tcfg || cfg_norm_strength > 0.0f; }
  bool has_slg() const noexcept { return slg_scale > 0.0f && slg_block_mask != 0; }
  bool is_default() const noexcept { return !needs_cfg() && !has_slg(); }

  bool slg_active(float sigma, float shift_v) const noexcept {
    if (!has_slg()) return false;
    const float sigma_start = shift_sigma_flow(1.0f - slg_start, 1.0f, shift_v);
    const float sigma_end = shift_sigma_flow(1.0f - slg_end, 1.0f, shift_v);
    return sigma >= sigma_end && sigma <= sigma_start;
  }
};

struct GuidanceStream {
  std::size_t offset = 0;
  std::size_t count = 0;
  int channels = 0;
  std::size_t spatial = 0;
};

struct GuidanceState {
  std::vector<float> apg_momentum;
  bool has_momentum = false;
};

void parse_guidance_spec(GuidanceConfig& dst, std::string_view value);
void parse_slg_spec(GuidanceConfig& dst, std::string_view value, int max_blocks = 64);

void apply_cfg_guidance(const GuidanceConfig& cfg, const float* x, float* cond_io, float* uncond_io,
                        float* saved_cond_out, float cfg_scale, bool first_eval,
                        std::span<const GuidanceStream> streams, GuidanceState& state);

void apply_slg_guidance(const float* cond, const float* slg, float* out_io, float slg_scale, float slg_rescale,
                        std::span<const GuidanceStream> streams);

}
