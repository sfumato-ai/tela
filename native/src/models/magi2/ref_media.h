#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace tela::models::magi2 {

inline constexpr int k_max_ref_images = 50;
inline constexpr int k_max_ref_videos = 10;
inline constexpr int k_max_ref_audios = 10;
inline constexpr double k_min_ref_clip_seconds = 2.0;
inline constexpr double k_max_ref_clip_seconds = 30.0;
inline constexpr double k_max_ref_total_seconds = 60.0;
inline constexpr double k_ref_seconds_slack = 0.1;
inline constexpr int k_ref_video_max_pixels = 896 * 512;
inline constexpr int k_ref_audio_sample_rate = 44100;
inline constexpr int k_ref_audio_hop = 1024;
inline constexpr double k_ref_audio_max_db = -31.0;

inline constexpr double k_qwen_video_fps = 2.0;
inline constexpr int k_qwen_max_video_frames = 768;
inline constexpr double k_qwen_video_min_pixels = 4096.0;
inline constexpr double k_qwen_video_max_pixels = 25165824.0;

struct RefLimitsInput {
  int image_count = 0;
  std::span<const double> video_seconds;
  std::span<const double> standalone_audio_seconds;
  std::span<const double> all_audio_seconds;
};

struct PreparedRefVideo {
  std::vector<std::uint8_t> rgb;
  int frames = 0;
  int width = 0;
  int height = 0;
};

struct PreparedQwenVideo {
  std::vector<std::uint8_t> rgb;
  int frames = 0;
  int width = 0;
  int height = 0;
  int grid_t = 0;
  int grid_h = 0;
  int grid_w = 0;
  double fps = 0.0;
  std::vector<float> pair_timestamps;
};

struct PreparedRefAudio {
  std::vector<float> stereo_s2;
  int sample_frames = 0;
  int sample_rate = k_ref_audio_sample_rate;
};

void validate_ref_limits(const RefLimitsInput& in);

std::pair<int, int> area_resize(int width, int height, int max_pixels = k_ref_video_max_pixels, int multiple = 16);

std::vector<int> sample_frame_indices(int num_frames, double src_fps, double target_fps,
                                      double max_seconds = k_max_ref_clip_seconds, int max_frames = 0);

std::pair<int, int> smart_resize_video_pixels(int num_frames, int height, int width, int patch_size = 16,
                                              int temporal_patch = 2, int spatial_merge = 2,
                                              double min_pixels = k_qwen_video_min_pixels,
                                              double max_pixels = k_qwen_video_max_pixels);

PreparedRefVideo prepare_reference_video(const std::uint8_t* frames_rgb, int num_frames, int width, int height,
                                         double src_fps);

PreparedQwenVideo prepare_qwen_video(const std::uint8_t* frames_rgb, int num_frames, int width, int height,
                                     double src_fps, int patch_size = 16, int temporal_patch = 2,
                                     int spatial_merge = 2);

PreparedRefAudio prepare_reference_audio(const float* pcm_interleaved, int sample_frames, int channels,
                                         int sample_rate);

}  // namespace tela::models::magi2
