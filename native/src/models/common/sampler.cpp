#include "models/common/sampler.h"

#include "core/parse.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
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

std::vector<float> shifted_schedule(int steps, float shift, float max_raw_t, float final_step_size_scale,
                                    float min_raw_t) {
  if (steps < 1) throw std::runtime_error("shifted_schedule: steps must be at least 1");
  if (!std::isfinite(shift) || !(shift > 0.f))
    throw std::runtime_error("shifted_schedule: shift must be finite and positive");
  if (!std::isfinite(final_step_size_scale) || !(final_step_size_scale > 0.f))
    throw std::runtime_error("shifted_schedule: final_step_size_scale must be finite and positive");
  if (!std::isfinite(min_raw_t) || !std::isfinite(max_raw_t) || min_raw_t < 0.f || max_raw_t > 1.f ||
      min_raw_t >= max_raw_t)
    throw std::runtime_error("shifted_schedule: require 0 <= min_raw_t < max_raw_t <= 1");

  const double min_t = double(min_raw_t);
  const double max_t = double(max_raw_t);
  const double scale = double(final_step_size_scale);
  const double sh = double(shift);
  const double end_t = (max_t - min_t) * scale / (double(steps - 1) + scale) + min_t;
  std::vector<float> sigmas;
  sigmas.reserve(std::size_t(steps) + 1);
  for (int i = 0; i < steps; ++i) {
    const double raw_t = (steps == 1) ? max_t : max_t + (end_t - max_t) * (double(i) / double(steps - 1));
    sigmas.push_back(float((sh * raw_t) / (1.0 + (sh - 1.0) * raw_t)));
  }
  sigmas.push_back(0.f);
  for (std::size_t i = 1; i < sigmas.size(); ++i)
    if (!(sigmas[i] < sigmas[i - 1]))
      throw std::runtime_error("shifted_schedule: parameters produced a non-strictly-decreasing sigma schedule");
  return sigmas;
}

}  // namespace tela::model
