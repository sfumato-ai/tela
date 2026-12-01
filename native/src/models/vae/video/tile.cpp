#include "models/vae/video/vae.h"

#include <stdexcept>
#include <string>

namespace h3::vae {

Tiles split_tiles(int input_len, int tile_overlap_min, int tile_px, int spatial_ratio) {
  if (spatial_ratio <= 0 || tile_px <= 0 || tile_overlap_min < 0 || tile_overlap_min >= tile_px ||
      tile_px % spatial_ratio != 0 || tile_overlap_min % spatial_ratio != 0)
    throw std::invalid_argument("split_tiles: invalid tile_px=" + std::to_string(tile_px) +
                                " overlap=" + std::to_string(tile_overlap_min) +
                                " spatial_ratio=" + std::to_string(spatial_ratio));
  if (input_len <= 0 || input_len % spatial_ratio != 0)
    throw std::invalid_argument("split_tiles: input_len " + std::to_string(input_len) +
                                " must be positive and a multiple of " + std::to_string(spatial_ratio));
  if (tile_px >= input_len) return {.start = {0}, .length = {input_len}, .overlap = {}};

  int n = (input_len + tile_px - 1) / tile_px;
  std::vector<int> overlaps;
  int remaining = 0;
  for (;;) {
    overlaps.assign(std::size_t(n - 1), tile_overlap_min);
    remaining = tile_px * n - (n - 1) * tile_overlap_min - input_len;
    if (remaining < 0)
      ++n;
    else
      break;
  }
  const int remaining_units = remaining / spatial_ratio;
  for (int i = 0; i < remaining_units; ++i) overlaps[std::size_t(i % (n - 1))] += spatial_ratio;

  std::vector<int> starts(std::size_t(n), 0);
  for (int i = 0; i < n - 1; ++i)
    starts[std::size_t(i + 1)] = starts[std::size_t(i)] + tile_px - overlaps[std::size_t(i)];
  return {.start = std::move(starts),
          .length = std::vector<int>(std::size_t(n), tile_px),
          .overlap = std::move(overlaps)};
}

}
