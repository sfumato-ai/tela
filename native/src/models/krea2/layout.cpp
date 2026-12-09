#include "models/krea2/layout.h"

#include "models/common/rope.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace tela::krea2 {
namespace {

[[noreturn]] void refuse(const std::string& what) {
  throw std::runtime_error("krea2: " + what);
}

}

Layout Layout::plan(int text_rows, Grid grid, std::vector<Grid> refs) {
  if (text_rows <= 0) refuse("the prompt encodes to no text rows");
  if (grid.height <= 0 || grid.width <= 0)
    refuse("the token grid must be positive, got " + std::to_string(grid.height) + " x " +
           std::to_string(grid.width));
  for (std::size_t i = 0; i < refs.size(); ++i) {
    if (refs[i].height <= 0 || refs[i].width <= 0)
      refuse("reference " + std::to_string(i + 1) + "'s token grid must be positive, got " +
             std::to_string(refs[i].height) + " x " + std::to_string(refs[i].width));
  }
  return {text_rows, grid, std::move(refs)};
}

std::vector<float2> rope_table(const Config& cfg, const Layout& layout) {
  const int pairs = cfg.head_dim / 2;
  if (pairs <= 0) refuse("rope_table needs a configured head_dim");
  if (layout.rows() <= 0) refuse("rope_table needs a non-empty layout");

  int tiled = 0;
  for (int axis : cfg.rope_axes) {
    if (axis <= 0 || axis % 2 != 0) refuse("every rope axis must be positive and even");
    tiled += axis / 2;
  }
  if (tiled != pairs)
    refuse("the rope axes do not tile one head: " + std::to_string(2 * tiled) + " of " +
           std::to_string(cfg.head_dim) + " channels");

  const int rows = layout.rows();
  std::vector<float2> out(std::size_t(rows) * std::size_t(pairs));

  struct Where {
    int frame = 0;
    int row = 0;
    int col = 0;
  };
  std::vector<Where> where(std::size_t(rows), Where{});
  for (int r = layout.text_rows; r < layout.split(); ++r) {
    const int image = r - layout.text_rows;
    where[std::size_t(r)] = {0, image / layout.grid.width, image % layout.grid.width};
  }
  int at = layout.split();
  int beside_at = layout.grid.width;
  for (std::size_t i = 0; i < layout.refs.size(); ++i) {
    const Grid& g = layout.refs[i];
    const int col0 = g.place == Place::beside ? beside_at : 0;
    if (g.place == Place::beside) beside_at += g.width;
    for (int k = 0; k < g.tokens(); ++k) {
      const int row = k / g.width, col = k % g.width;
      where[std::size_t(at + k)] = g.place == Place::bag
                                      ? Where{int(i) + 1, (layout.grid.height - 1) / 2,
                                              (layout.grid.width - 1) / 2}
                                      : Where{int(i) + 1, row, col0 + col};
    }
    at += g.tokens();
  }

  int base = 0;
  for (int axis = 0; axis < 3; ++axis) {
    const std::vector<double> inv = rope::axis_inv_freqs(cfg.rope_axes[std::size_t(axis)], cfg.rope_theta);
    for (int r = 0; r < rows; ++r) {
      const Where& w = where[std::size_t(r)];
      const int position = axis == 0 ? w.frame : (axis == 1 ? w.row : w.col);

      float2* dst = out.data() + std::size_t(r) * std::size_t(pairs) + base;
      for (std::size_t j = 0; j < inv.size(); ++j) {
        const double angle = double(position) * inv[j];
        dst[j] = {float(std::cos(angle)), float(std::sin(angle))};
      }
    }
    base += int(inv.size());
  }
  if (base != pairs) refuse("the rope axes do not tile one head");
  return out;
}


std::vector<float> Layout::boost_weights(float subject, float scene, bool cached) const {
  if (refs.empty() || (subject == 1.0f && scene == 1.0f)) return {};
  std::vector<float> weights(std::size_t(cached ? ref_rows() + split() : rows()), 0.f);
  std::size_t at = cached ? 0 : std::size_t(split());
  for (std::size_t i = 0; i < refs.size(); ++i) {
    const float w = (i + 1 == refs.size()) ? subject : scene;
    const int tokens = refs[i].tokens();
    std::fill_n(weights.begin() + std::ptrdiff_t(at), tokens, std::log(std::max(w, 1e-4f)));
    at += std::size_t(tokens);
  }
  return weights;
}
}
