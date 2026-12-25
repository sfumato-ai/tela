#pragma once

#include "kernels/norm/norm.h"
#include "models/krea2/config.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <vector>

namespace tela::krea2 {

enum class Place : std::uint8_t {
  aligned,
  beside,
  // Every token at the target's centre, so the reference's own layout says nothing and only its
  // content decides what it is worth. Experimental upstream, and kept so here.
  bag,
};

struct Grid {
  int height = 0;
  int width = 0;
  Place place = Place::aligned;

  constexpr int tokens() const noexcept { return height * width; }
};

// How the joint sequence is cut up: the text rows first, then the image rows, attending both ways
// across the whole thing. Nothing here is causal, which is why this family cannot carry a prefix
// KV cache across sampling steps the way Qwen-Image's block-causal mask lets it.
//
// The reference additionally takes a key-padding mask, because it pads a batch of prompts to one
// length. tela encodes a single prompt, so it keeps no padding and needs no mask: a padded row is
// excluded as a key everywhere and its own lane is dropped at the output slice, so leaving those
// rows out entirely is the same arithmetic. `scripts/krea2_parity_fixture.py` pins that down by
// dumping both runs from the reference and asserting they agree.
// Two modulation ranges: the text+image rows read row 0, the reference rows read row 1 (t = 0).
inline constexpr int k_mod_ranges = 2;

struct Layout {
  int text_rows = 0;
  Grid grid{};
  std::vector<Grid> refs;

  constexpr int ref_rows() const noexcept {
    int n = 0;
    for (const Grid& g : refs) n += g.tokens();
    return n;
  }
  constexpr int split() const noexcept { return text_rows + grid.tokens(); }
  constexpr int rows() const noexcept { return split() + ref_rows(); }

  constexpr std::array<norm::Range, k_mod_ranges> mod_ranges() const noexcept {
    return {norm::Range{0, split(), 0}, norm::Range{split(), rows(), 1}};
  }

  static Layout plan(int text_rows, Grid grid, std::vector<Grid> refs = {});

  std::vector<float> boost_weights(float subject, float scene, bool cached) const;
};

std::vector<float2> rope_table(const Config& cfg, const Layout& layout);

}
