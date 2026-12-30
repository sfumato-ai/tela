#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tela::vae {

inline constexpr int k_rgb_channels = 3;

std::vector<std::uint8_t> fit_guide(const std::uint8_t* frames, int count, int width, int height, int feed_w, int feed_h,
                                    int w, int h);

std::vector<std::uint8_t> fit_sheet(const std::uint8_t* rgb, int width, int height, int w, int h);

std::vector<std::uint8_t> fit_pad_white(const std::uint8_t* rgb, int width, int height, int w, int h);

std::vector<std::uint8_t> fit_frames(const std::uint8_t* frames, int count, int width, int height, int w, int h);

std::vector<std::uint8_t> fit_cover(const std::uint8_t* rgb, int width, int height, int w, int h);

std::vector<std::uint8_t> fit_cover(const std::uint8_t* frames, int count, int width, int height, int w, int h);

struct PreparedRefImage {
  std::vector<std::uint8_t> rgb;
  int width = 0;
  int height = 0;
  int left = 0;
  int top = 0;
  int content_width = 0;
  int content_height = 0;
};

PreparedRefImage prepare_reference_image(const std::uint8_t* rgb, int width, int height);

inline std::pair<int, int> smart_resize_pixels(int height, int width, int patch = 16, int merge = 2,
                                               double min_pixels = 65536.0, double max_pixels = 16777216.0) {
  if (height <= 0 || width <= 0) throw std::invalid_argument("smart_resize_pixels: dimensions must be positive");
  if (patch <= 0 || merge <= 0) throw std::invalid_argument("smart_resize_pixels: patch and merge must be positive");
  if (!std::isfinite(min_pixels) || !std::isfinite(max_pixels) || min_pixels <= 0.0 || max_pixels < min_pixels) {
    throw std::invalid_argument("smart_resize_pixels: invalid min_pixels/max_pixels bounds");
  }
  const int factor = patch * merge;
  int h_bar = std::max(factor, static_cast<int>(std::nearbyint(double(height) / double(factor))) * factor);
  int w_bar = std::max(factor, static_cast<int>(std::nearbyint(double(width) / double(factor))) * factor);
  if (double(h_bar) * double(w_bar) > max_pixels) {
    const double beta = std::sqrt((double(height) * double(width)) / max_pixels);
    h_bar = std::max(factor, static_cast<int>(std::floor(double(height) / beta / double(factor))) * factor);
    w_bar = std::max(factor, static_cast<int>(std::floor(double(width) / beta / double(factor))) * factor);
  } else if (double(h_bar) * double(w_bar) < min_pixels) {
    const double beta = std::sqrt(min_pixels / (double(height) * double(width)));
    h_bar = static_cast<int>(std::ceil(double(height) * beta / double(factor))) * factor;
    w_bar = static_cast<int>(std::ceil(double(width) * beta / double(factor))) * factor;
  }
  return {h_bar, w_bar};
}

struct Tiles {
  std::vector<int> start;
  std::vector<int> length;
  std::vector<int> overlap;
};

Tiles split_tiles(int input_len, int tile_overlap_min, int tile_px = 256, int spatial_ratio = 16);

}
