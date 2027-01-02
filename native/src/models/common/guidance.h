#pragma once

#include "models/common/sampler.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>

namespace tela::model {

enum class CfgMode : std::uint8_t { linear, zero_star, apg };
inline constexpr std::size_t k_cfg_mode_count = static_cast<std::size_t>(CfgMode::apg) + 1;
static_assert(k_cfg_mode_count == 3 && static_cast<std::size_t>(CfgMode::linear) == 0);

struct GuidanceConfig {
  CfgMode mode = CfgMode::linear;
  bool zero_star_init_zero = false;
  float apg_eta = 1.f;
  float apg_norm_threshold = 5.f;
  float apg_momentum = 0.f;
  bool tcfg = false;
  float cfg_norm_strength = 0.f;
  bool cfg_norm_pre = false;
  std::uint64_t slg_block_mask = 0;
  float slg_scale = 0.f;
  float slg_start = 0.01f;
  float slg_end = 0.15f;
  float slg_rescale = 0.f;
  float audio_cfg_scale = 1.f;
  float audio_cfg_sigma_min = 0.75f;
  float audio_cfg_sigma_max = 1.f;
  float audio_cfg_rescale = 0.7f;

  bool needs_cfg() const noexcept {
    return mode != CfgMode::linear || tcfg || cfg_norm_strength > 0.f;
  }
  bool has_slg() const noexcept { return slg_scale > 0.f && slg_block_mask != 0; }
  bool has_audio_cfg() const noexcept { return std::fabs(audio_cfg_scale - 1.f) > 1e-6f; }
  bool is_default() const noexcept { return !needs_cfg() && !has_slg() && !has_audio_cfg(); }

  bool slg_active(float sigma, float shift_v) const noexcept {
    if (!has_slg()) return false;
    const float sigma_start = shift_sigma(1.f - slg_start, 1.f, shift_v);
    const float sigma_end = shift_sigma(1.f - slg_end, 1.f, shift_v);
    return sigma >= sigma_end && sigma <= sigma_start;
  }

  bool audio_cfg_active(float sigma) const noexcept {
    constexpr float k_eps = 1e-6f;
    return has_audio_cfg() && sigma >= audio_cfg_sigma_min - k_eps && sigma <= audio_cfg_sigma_max + k_eps;
  }

  bool operator==(const GuidanceConfig&) const = default;
};

void parse_guidance(GuidanceConfig& dst, std::string_view key, std::string_view value);
void parse_slg(GuidanceConfig& dst, std::string_view key, std::string_view value, int max_blocks = 64);
void parse_audio_cfg(GuidanceConfig& dst, std::string_view key, std::string_view value);

namespace guidance {

inline constexpr std::size_t k_scratch_doubles = 16;
inline constexpr std::size_t k_scratch_bytes = k_scratch_doubles * sizeof(double);

inline std::size_t workspace_bytes(const GuidanceConfig& cfg, std::size_t floats, bool has_cfg = false) noexcept {
  if (cfg.is_default()) return 0;
  const auto align256 = [](std::size_t n) noexcept { return (n + 255u) & ~std::size_t(255u); };
  const std::size_t slot = align256(floats * sizeof(float));
  std::size_t bytes = align256(k_scratch_bytes);
  if (cfg.cfg_norm_strength > 0.f || cfg.has_slg() || (cfg.has_audio_cfg() && has_cfg)) bytes += slot;
  if (cfg.mode == CfgMode::apg && cfg.apg_momentum != 0.f) bytes += slot;
  if ((cfg.has_slg() || cfg.has_audio_cfg()) && !has_cfg) bytes += slot;
  return bytes;
}

struct StreamLayout {
  std::size_t offset = 0;
  std::size_t count = 0;
  int channels = 0;
  std::size_t spatial = 0;
  bool channels_last = false;
};
static_assert(std::is_trivially_copyable_v<StreamLayout>);

struct Workspace {
  double* scratch = nullptr;
  float* apg_momentum = nullptr;
  bool has_momentum = false;
};

void tcfg_pre(const float* x, const float* cond, float* uncond_io, std::size_t offset, std::size_t count,
              double* scratch, CudaStream stream);

void cfg_zero_star(const float* x, float* cond_io, const float* uncond, float cfg_scale, bool init_zero,
                   bool first_eval, std::size_t offset, std::size_t count, double* scratch, CudaStream stream);

void apg_combine(float* cond_io, const float* uncond, float cfg_scale, float eta, float norm_threshold, float momentum,
                 float* momentum_buf, bool has_momentum, std::size_t offset, std::size_t count, double* scratch,
                 CudaStream stream);

void cfg_norm(const float* cond, float* out_io, float strength, bool pre_cfg, std::size_t offset, int channels,
              std::size_t spatial, CudaStream stream, bool channels_last = false);

void slg_combine(const float* cond, const float* slg, float* out_io, float slg_scale, float slg_rescale,
                 std::size_t offset, std::size_t count, double* scratch, CudaStream stream);

void audio_cfg_combine(const float* x, const float* cond_ref, const float* uncond, float* out_io,
                       float audio_cfg_scale, float rescale, std::size_t offset, std::size_t count, double* scratch,
                       CudaStream stream);

void apply_cfg_pipeline(const GuidanceConfig& cfg, const float* x, float* cond_io, float* uncond_io,
                        float* saved_cond_out, float cfg_scale, bool first_eval, std::span<const StreamLayout> streams,
                        Workspace& ws, CudaStream stream);

}

}
