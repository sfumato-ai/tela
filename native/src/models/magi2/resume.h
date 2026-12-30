#pragma once

#include "models/common/sampler.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::magi2 {

struct ResumeMetadata {
  std::string family = "magi2";
  std::string checkpoint_hash;
  int step = 0;
  int total_steps = 0;
  std::string sampler = "euler";
  std::int64_t seed = 0;
  float shift_v = 7.0f;
  float shift_a = 3.0f;
  float fps = 25.0f;
  int width = 0;
  int height = 0;
  float sigma_v = 0.0f;
  float sigma_a = 0.0f;
};

struct ResumeExpectation {
  std::string checkpoint_hash;
  int total_steps = 0;
  model::Sampler sampler = model::Sampler::euler;
  std::int64_t seed = 0;
  float shift_v = 7.0f;
  float shift_a = 3.0f;
  float fps = 25.0f;
  int width = 0;
  int height = 0;
  int vid_channels = 48;
  int lat_t = 0;
  int lat_h = 0;
  int lat_w = 0;
  int n_audio = 0;
  int aud_channels = 64;
  std::vector<float> expected_video_ts;
  std::vector<float> expected_audio_ts;
};

struct ResumeState {
  ResumeMetadata meta{};
  std::vector<float> video_xt;
  std::vector<float> audio_xt;
  std::vector<float> prev_x0_video;
  std::vector<float> prev_x0_audio;
  std::array<std::int64_t, 4> video_shape{};
  std::array<std::int64_t, 2> audio_shape{};
};

std::string_view sampler_tag(model::Sampler sampler) noexcept;
std::string compute_checkpoint_hash(const std::filesystem::path& ckpt_path);

void save_step_checkpoint(const std::filesystem::path& path, const ResumeMetadata& meta,
                          std::span<const float> video_xt, std::array<std::int64_t, 4> video_shape,
                          std::span<const float> audio_xt, std::array<std::int64_t, 2> audio_shape,
                          std::span<const float> prev_x0_video, std::span<const float> prev_x0_audio);

ResumeState load_step_checkpoint(const std::filesystem::path& path, const ResumeExpectation& expected);

}  // namespace tela::models::magi2
