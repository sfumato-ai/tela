#include "models/qwenimage/layout.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::qwenimage {

namespace {

[[noreturn]] void refuse(const std::string& what) {
  throw std::runtime_error("qwenimage: " + what);
}

std::vector<double> axis_inv_freqs(int dim, float theta) {
  std::vector<double> inv(std::size_t(dim / 2));
  for (std::size_t j = 0; j < inv.size(); ++j) inv[j] = 1.0 / std::pow(double(theta), double(2 * j) / double(dim));
  return inv;
}

}

Layout Layout::plan(std::span<const std::uint8_t> image_slot, std::span<const Extent> images) {
  if (images.empty()) refuse("a request needs at least the target image");

  std::int64_t want = 0;
  for (const Extent& e : images) {
    if (e.frames != 1) refuse("this family is single-frame, got frames=" + std::to_string(e.frames));
    if (e.height <= 0 || e.width <= 0) refuse("every image extent must be positive");
    want += e.tokens();
  }

  std::int64_t slotted = 0;
  for (std::uint8_t slot : image_slot) slotted += slot ? k_tokens_per_slot : 0;
  if (slotted != want)
    refuse("the image slots carry " + std::to_string(slotted) + " latent tokens but the extents need " +
           std::to_string(want));

  Layout out{};
  out.image_token.reserve(image_slot.size() * k_tokens_per_slot);
  out.source.reserve(image_slot.size() * k_tokens_per_slot);
  std::int32_t latent = 0;
  for (std::size_t slot = 0; slot < image_slot.size(); ++slot) {
    const bool is_image = image_slot[slot] != 0;
    out.image_token.insert(out.image_token.end(), is_image ? k_tokens_per_slot : 1, is_image ? 1 : 0);
    if (!is_image) {
      out.source.push_back(std::int32_t(slot));
      continue;
    }
    for (int k = 0; k < k_tokens_per_slot; ++k) out.source.push_back(~latent++);
  }
  out.rows = int(out.image_token.size());

  std::vector<int> row_block(std::size_t(out.rows), -1);
  {
    std::size_t block = 0;
    int left = images[0].tokens();
    for (int r = 0; r < out.rows; ++r) {
      if (!out.image_token[std::size_t(r)]) continue;
      while (left == 0) left = images[++block].tokens();
      row_block[std::size_t(r)] = int(block);
      --left;
    }
  }

  out.bounds.push_back(0);
  for (int r = 1; r <= out.rows; ++r) {
    if (r != out.rows && row_block[std::size_t(r)] == row_block[std::size_t(r - 1)]) continue;
    out.text_run.push_back(row_block[std::size_t(r - 1)] < 0 ? 1 : 0);
    out.bounds.push_back(r);
  }

  const int target_tokens = images.back().tokens();
  out.prefix_rows = out.rows - target_tokens;
  if (out.prefix_rows < 0) refuse("the target image does not fit in the joint sequence");
  for (int r = out.prefix_rows; r < out.rows; ++r)
    if (row_block[std::size_t(r)] != int(images.size()) - 1)
      refuse("the target image's tokens must be the tail of the joint sequence");

  if (out.prefix_rows > 0) out.mod_ranges.push_back({0, out.prefix_rows, 1});
  out.mod_ranges.push_back({out.prefix_rows, out.rows, 0});
  return out;
}

std::vector<float2> rope_table(const Config& cfg, const Layout& layout, std::span<const Extent> images) {
  const int pairs = cfg.head_dim / 2;
  if (pairs <= 0 || layout.rows <= 0) refuse("rope_table needs a non-empty layout");

  std::vector<int> frame(std::size_t(layout.rows));
  std::vector<int> height = frame, width = frame;

  int position = 0, row = 0;
  std::size_t next = 0;
  while (row < layout.rows) {
    while (row < layout.rows && !layout.image_token[std::size_t(row)]) {
      frame[std::size_t(row)] = height[std::size_t(row)] = width[std::size_t(row)] = position++;
      ++row;
    }
    if (row >= layout.rows) break;
    if (next >= images.size()) refuse("more image blocks in the layout than extents given");

    const Extent& e = images[next++];
    const int h = e.height, w = e.width;
    for (int i = 0; i < e.tokens(); ++i) {
      frame[std::size_t(row + i)] = position;
      height[std::size_t(row + i)] = -(h - h / 2) + i / w;
      width[std::size_t(row + i)] = -(w - w / 2) + i % w;
    }
    position += std::max(h, w);
    row += e.tokens();
  }

  std::vector<float2> out(std::size_t(layout.rows) * std::size_t(pairs));
  int base = 0;
  for (int axis = 0; axis < 3; ++axis) {
    const std::vector<int>& pos = (axis == 0) ? frame : (axis == 1 ? height : width);
    const std::vector<double> inv = axis_inv_freqs(cfg.rope_axes[std::size_t(axis)], cfg.rope_theta);
    for (int r = 0; r < layout.rows; ++r) {
      float2* dst = out.data() + std::size_t(r) * std::size_t(pairs) + base;
      for (std::size_t j = 0; j < inv.size(); ++j) {
        const double angle = double(pos[std::size_t(r)]) * inv[j];
        dst[j] = {float(std::cos(angle)), float(std::sin(angle))};
      }
    }
    base += int(inv.size());
  }
  if (base != pairs) refuse("the rope axes do not tile one head");
  return out;
}

}
