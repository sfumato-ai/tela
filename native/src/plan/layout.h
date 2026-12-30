#pragma once

#include <cstdint>
#include <vector>

namespace tela::plan {

struct Segment {
  int begin = 0;
  int end = 0;
  bool is_sparse = false;
};

struct Layout {
  int rows = 0;
  std::vector<Segment> segments;
  std::vector<std::int32_t> engine_row;
  int reusable_begin = 0;
};

inline bool is_identity_engine_row(const Layout& layout) noexcept {
  if (layout.rows < 0 || layout.engine_row.size() != static_cast<std::size_t>(layout.rows)) return false;
  for (int r = 0; r < layout.rows; ++r)
    if (layout.engine_row[static_cast<std::size_t>(r)] != r) return false;
  return true;
}

}
