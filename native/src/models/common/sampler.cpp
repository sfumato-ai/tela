#include "models/common/sampler.h"

#include "core/parse.h"

#include <cmath>
#include <cstddef>
#include <string_view>
#include <vector>

namespace tela::model {

std::vector<float> parse_knots(std::string_view key, std::string_view value) {
  std::vector<float> out;
  for (const std::string_view piece : parse::split(value, ',')) {
    const float knot = parse::number<float>(key, value, parse::trim(piece));
    if (!std::isfinite(knot) || knot < 0.0f || knot > 1.0f) {
      parse::fail(key, value, "every knot must be finite and in [0, 1]");
    }
    out.push_back(knot);
  }
  if (out.size() < 2u) parse::fail(key, value, "needs at least 2 values");
  for (std::size_t i = 1; i < out.size(); ++i) {
    if (!(out[i] < out[i - 1])) parse::fail(key, value, "knots must strictly decrease");
  }
  return out;
}

}  // namespace tela::model
