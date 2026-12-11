#pragma once

#include "kernels/norm/norm.h"
#include "models/qwenimage/config.h"

#include <cstdint>
#include <span>
#include <vector>

namespace tela::qwenimage {

struct Extent {
  int frames = 1;
  int height = 0;
  int width = 0;

  constexpr int tokens() const noexcept { return frames * height * width; }
};

inline constexpr int k_tokens_per_slot = 4;

struct Layout {
  int rows = 0;
  int prefix_rows = 0;
  std::vector<std::int32_t> bounds;      // runs + 1 entries, bounds.front() == 0, bounds.back() == rows
  std::vector<std::uint8_t> text_run;    // one flag per run
  std::vector<std::uint8_t> image_token; // one flag per joint row
  std::vector<std::int32_t> source;
  std::vector<norm::Range> mod_ranges;   // prefix rows read modulation row 1 (t=0), target rows row 0

  int runs() const noexcept { return int(text_run.size()); }
  int target_rows() const noexcept { return rows - prefix_rows; }

  static Layout plan(std::span<const std::uint8_t> image_slot, std::span<const Extent> images);
};

std::vector<float2> rope_table(const Config& cfg, const Layout& layout, std::span<const Extent> images);

}
