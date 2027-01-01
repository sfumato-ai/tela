#pragma once

#include "tela/engine.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <numeric>
#include <ostream>
#include <span>
#include <stdexcept>

namespace tela::cli::timings {

inline void write(std::ostream* stream, const tela_outputs& out) {
  if (!stream) return;
  const std::span<const double> steps(out.step_ms, static_cast<std::size_t>(out.steps));
  nlohmann::json record = {{"encode_ms", out.encode_ms}, {"pack_ms", out.pack_ms}, {"restore_ms", out.restore_ms},
                           {"sample_ms", out.sample_ms}, {"step_ms", steps}, {"sample_other_ms", nullptr},
                           {"decode_ms", out.decode_ms}};
  const double other_ms = out.sample_ms - std::accumulate(steps.begin(), steps.end(), 0.0);
  if (!steps.empty() && other_ms >= 0.0) record["sample_other_ms"] = other_ms;
  if (!(*stream << record.dump() << std::endl)) throw std::runtime_error("cannot write render timings");
}

}
