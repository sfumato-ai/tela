#include "plan/plan.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace tela::plan::dense {

std::vector<std::int32_t> order(const plan::Layout& layout, int heads) {
  const std::size_t rows = layout.rows;
  if (layout.engine_row.size() != rows) throw std::runtime_error("layout: engine_row has " + std::to_string(layout.engine_row.size()) + " rows, the layout " + std::to_string(rows));

  std::vector<std::int32_t> order(layout.engine_row), inverse(rows, -1);
  for (std::size_t r = 0; r < rows; ++r) {
    const std::int32_t engine = order[r];
    if (engine < 0 || std::size_t(engine) >= rows || inverse[engine] >= 0) throw std::runtime_error("layout: engine_row is not a permutation (row " + std::to_string(r) + ")");
    inverse[engine] = std::int32_t(r);
  }
  std::vector<std::int32_t> tables(2 * std::size_t(heads) * rows);
  for (int head = 0; head < heads; ++head) {
    std::copy(order.begin(), order.end(), tables.begin() + std::size_t(head) * rows);
    std::copy(inverse.begin(), inverse.end(), tables.begin() + (std::size_t(heads) + head) * rows);
  }
  return tables;
}

attn::Plan make(const Position& at, const attn::Args& args, void* state) {
  if (args.rows != at.layout->rows)
    throw std::runtime_error("dense plan: attention has " + std::to_string(args.rows) + " rows, the layout " +
                             std::to_string(at.layout->rows));
  if (args.heads <= 0 || args.kv_heads < 0)
    throw std::runtime_error("dense plan: heads must be positive and kv_heads non-negative");
  const int eff_kv_heads = args.kv_heads > 0 ? args.kv_heads : args.heads;
  if ((args.heads % eff_kv_heads) != 0)
    throw std::runtime_error("dense plan: heads must be divisible by kv_heads");
  attn::Plan plan;
  if (eff_kv_heads != args.heads) {
    if (!is_identity_engine_row(*at.layout))
      throw std::runtime_error("dense plan: GQA requires identity layout.engine_row");
    plan.order = nullptr;
    plan.inverse = nullptr;
    return plan;
  }
  plan.order = static_cast<const std::int32_t*>(state);
  plan.inverse = plan.order + std::size_t(args.heads) * args.rows;
  return plan;
}

}
