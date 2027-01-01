#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tela::test {

inline void rgb_u8_to_nv12_bt709_oracle(const std::uint8_t* src_rgb, int src_pitch_bytes, std::uint8_t* dst_nv12,
                                        int dst_pitch_bytes, int width, int height) {
  constexpr double k_kr = 0.2126;
  constexpr double k_kg = 0.7152;
  constexpr double k_kb = 0.0722;

  auto clamp_u8 = [](double val, int lo, int hi) -> std::uint8_t {
    const int iv = static_cast<int>(std::nearbyint(val));
    return static_cast<std::uint8_t>(std::clamp(iv, lo, hi));
  };

  std::uint8_t* dst_y = dst_nv12;
  std::uint8_t* dst_uv = dst_nv12 + static_cast<std::size_t>(dst_pitch_bytes) * static_cast<std::size_t>(height);

  for (int y = 0; y < height; ++y) {
    const std::uint8_t* row = src_rgb + static_cast<std::size_t>(y) * static_cast<std::size_t>(src_pitch_bytes);
    std::uint8_t* y_row = dst_y + static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_pitch_bytes);
    for (int x = 0; x < width; ++x) {
      const double r = static_cast<double>(row[x * 3 + 0]) / 255.0;
      const double g = static_cast<double>(row[x * 3 + 1]) / 255.0;
      const double b = static_cast<double>(row[x * 3 + 2]) / 255.0;
      const double y_norm = k_kr * r + k_kg * g + k_kb * b;
      y_row[x] = clamp_u8(16.0 + 219.0 * y_norm, 16, 235);
    }
  }

  for (int by = 0; by < height / 2; ++by) {
    const std::uint8_t* row0 = src_rgb + static_cast<std::size_t>(by * 2) * static_cast<std::size_t>(src_pitch_bytes);
    const std::uint8_t* row1 = row0 + static_cast<std::size_t>(src_pitch_bytes);
    std::uint8_t* uv_row = dst_uv + static_cast<std::size_t>(by) * static_cast<std::size_t>(dst_pitch_bytes);
    for (int bx = 0; bx < width / 2; ++bx) {
      const int x0 = bx * 2;
      double r_sum = 0.0, g_sum = 0.0, b_sum = 0.0;
      for (int dx = 0; dx < 2; ++dx) {
        r_sum += static_cast<double>(row0[(x0 + dx) * 3 + 0]) + static_cast<double>(row1[(x0 + dx) * 3 + 0]);
        g_sum += static_cast<double>(row0[(x0 + dx) * 3 + 1]) + static_cast<double>(row1[(x0 + dx) * 3 + 1]);
        b_sum += static_cast<double>(row0[(x0 + dx) * 3 + 2]) + static_cast<double>(row1[(x0 + dx) * 3 + 2]);
      }
      const double r = r_sum / (4.0 * 255.0);
      const double g = g_sum / (4.0 * 255.0);
      const double b = b_sum / (4.0 * 255.0);
      const double y_norm = k_kr * r + k_kg * g + k_kb * b;
      const double cb = (b - y_norm) / (2.0 * (1.0 - k_kb));
      const double cr = (r - y_norm) / (2.0 * (1.0 - k_kr));
      uv_row[x0 + 0] = clamp_u8(128.0 + 224.0 * cb, 16, 240);
      uv_row[x0 + 1] = clamp_u8(128.0 + 224.0 * cr, 16, 240);
    }
  }
}

}  // namespace tela::test
