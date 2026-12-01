#include "models/vae/video/vae.h"

#include <stdexcept>
#include <string>

namespace h3::vae {

Tiles split_tiles(int input_len, int tile_overlap_min, int tile_size, int vae_ratio) {
  if (vae_ratio <= 0 || tile_size <= 0 || tile_overlap_min < 0 || tile_overlap_min >= tile_size ||
      tile_size % vae_ratio != 0 || tile_overlap_min % vae_ratio != 0)
    throw std::invalid_argument("split_tiles: invalid tile_size=" + std::to_string(tile_size) +
                                " overlap=" + std::to_string(tile_overlap_min) +
                                " vae_ratio=" + std::to_string(vae_ratio));
  if (input_len <= 0 || input_len % vae_ratio != 0)
    throw std::invalid_argument("split_tiles: input_len " + std::to_string(input_len) +
                                " must be positive and a multiple of " + std::to_string(vae_ratio));
  if (tile_size >= input_len) return {.start = {0}, .length = {input_len}, .overlap = {}};

  int n = (input_len + tile_size - 1) / tile_size;
  std::vector<int> overlaps;
  int remaining = 0;
  for (;;) {
    overlaps.assign(std::size_t(n - 1), tile_overlap_min);
    remaining = tile_size * n - (n - 1) * tile_overlap_min - input_len;
    if (remaining < 0)
      ++n;
    else
      break;
  }
  const int remaining_units = remaining / vae_ratio;
  for (int i = 0; i < remaining_units; ++i) overlaps[std::size_t(i % (n - 1))] += vae_ratio;

  std::vector<int> starts(std::size_t(n), 0);
  for (int i = 0; i < n - 1; ++i)
    starts[std::size_t(i + 1)] = starts[std::size_t(i)] + tile_size - overlaps[std::size_t(i)];
  return {.start = std::move(starts),
          .length = std::vector<int>(std::size_t(n), tile_size),
          .overlap = std::move(overlaps)};
}

}
