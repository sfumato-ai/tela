#pragma once

#include "engine/stages.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace h3::engine::inpaint {

struct CanvasMedia {
  std::vector<std::uint8_t> frames;
  int count = 0, width = 0, height = 0;
  std::vector<float> audio;
  int audio_samples = 0, audio_rate = 0;
};

struct CropPlan {
  int x = 0, y = 0, w = 0, h = 0;
  int render_w = 0, render_h = 0;
  int full_w = 0, full_h = 0;
  bool active = false;
};

bool is_image_path(const std::filesystem::path& path);

MaskSpec parse_mask_spec(std::string_view key, std::string_view value);

CanvasMedia load_canvas(const std::filesystem::path& path, int max_frames = 0);

std::vector<float> mask_from_rgb(const std::uint8_t* rgb, int src_frames, int src_h, int src_w,
                                 int dst_frames, int dst_h, int dst_w, const MaskSpec& spec);

std::vector<float> load_mask(const MaskSpec& spec, int dst_frames, int dst_h, int dst_w);

bool has_soft_mask(std::span<const float> mask);

std::vector<float> reduce_mask_to_latent(std::span<const float> pixel_mask, int frames, int h, int w);

std::vector<float> denoise_sigmas(std::span<const float> base_knots, float denoise, float shift_video);

CropPlan plan_facefix_crop(std::span<const float> pixel_mask, int frames, int h, int w, double explicit_mp = 0.0);

std::vector<std::uint8_t> crop_and_resize_rgb(const std::uint8_t* rgb, int frames, const CropPlan& plan);

std::vector<float> crop_and_resize_mask(std::span<const float> mask, int frames, const CropPlan& plan);

std::vector<std::uint8_t> composite_full(const std::uint8_t* orig_rgb, const std::uint8_t* gen_rgb,
                                         std::span<const float> pixel_mask, int frames, int h, int w, int feather_px);

std::vector<std::uint8_t> paste_back_crop(const std::uint8_t* orig_rgb, const std::uint8_t* gen_crop_rgb,
                                          std::span<const float> full_mask, int frames, const CropPlan& plan,
                                          int feather_px);

}
