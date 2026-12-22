#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::vk_model {

enum class Sampler : std::uint8_t {
  lcm,
  euler,
  piflow,
  res_multistep,
  res_2s,
  er_sde,
  euler_ancestral,
  dpmpp_2m,
  dpmpp_2m_sde,
  dpmpp_3m_sde,
};

inline constexpr std::pair<std::string_view, Sampler> k_sampler_names[] = {
    {"lcm", Sampler::lcm},
    {"euler", Sampler::euler},
    {"piflow", Sampler::piflow},
    {"res_multistep", Sampler::res_multistep},
    {"res_2s", Sampler::res_2s},
    {"er_sde", Sampler::er_sde},
    {"euler_ancestral", Sampler::euler_ancestral},
    {"dpmpp_2m", Sampler::dpmpp_2m},
    {"dpmpp_2m_sde", Sampler::dpmpp_2m_sde},
    {"dpmpp_3m_sde", Sampler::dpmpp_3m_sde},
};

Sampler parse_sampler_name(std::string_view raw);
std::string_view sampler_name(Sampler sampler) noexcept;

constexpr int sampler_history_count(Sampler sampler) noexcept {
  switch (sampler) {
    case Sampler::lcm:
    case Sampler::euler:
    case Sampler::piflow:
    case Sampler::res_2s:
    case Sampler::euler_ancestral: return 0;
    case Sampler::res_multistep:
    case Sampler::dpmpp_2m:
    case Sampler::dpmpp_2m_sde: return 1;
    case Sampler::er_sde:
    case Sampler::dpmpp_3m_sde: return 2;
  }
  return 0;
}

constexpr int sampler_stage_count(Sampler sampler) noexcept {
  return sampler == Sampler::res_2s ? 2 : 1;
}

constexpr bool sampler_needs_noise(Sampler sampler) noexcept {
  switch (sampler) {
    case Sampler::lcm:
    case Sampler::er_sde:
    case Sampler::euler_ancestral:
    case Sampler::dpmpp_2m_sde:
    case Sampler::dpmpp_3m_sde: return true;
    case Sampler::euler:
    case Sampler::piflow:
    case Sampler::res_multistep:
    case Sampler::res_2s:
    case Sampler::dpmpp_2m: return false;
  }
  return false;
}

struct EvalPoint {
  int step = 0;
  int stage = 0;
  float sigma = 0.0f;
  float sigma_next = 0.0f;
};

struct StepCoeffs {
  float c_x = 0.0f;
  float w0 = 0.0f;
  float w1 = 0.0f;
  float w2 = 0.0f;
  float c_eps = 0.0f;
};

inline float shift_sigma_flow(float sigma, float from, float to) noexcept {
  const float base = sigma / (from + sigma * (1.0f - from));
  return to * base / (1.0f + (to - 1.0f) * base);
}

float diff_threshold_for_step(std::span<const float> sigmas, int step, bool diff_diffusion,
                              bool for_output = false) noexcept;

bool has_substep(Sampler sampler, std::span<const float> sigmas, int step);
int nfe_count(Sampler sampler, std::span<const float> sigmas);
float substep_sigma(Sampler sampler, std::span<const float> sigmas, int step);
StepCoeffs substep_coeffs(Sampler sampler, std::span<const float> sigmas, int step);
StepCoeffs compute_step_coeffs(Sampler sampler, std::span<const float> sigmas, int step, float shift = 0.0f);
std::vector<EvalPoint> build_eval_schedule(Sampler sampler, std::span<const float> sigmas);

std::vector<float> build_shifted_schedule(int steps, float shift, float max_raw_t = 1.0f,
                                          float final_step_size_scale = 0.5f, float min_raw_t = 0.0f);

void apply_mask_input(const float* x, const float* noise, const float* clean, const float* mask, float* x_in,
                      std::size_t video_floats, std::size_t total_floats, float aug, float audio_factor,
                      float diff_threshold = -1.0f);

void apply_mask_output(const float* clean, const float* mask, float* denoised, std::size_t total_floats,
                       float diff_threshold = -1.0f, std::size_t video_floats = 0);

void apply_step_linear(float* x, const float* d0, const float* d1, const float* d2, const float* eps,
                       std::size_t floats, StepCoeffs c);

}
