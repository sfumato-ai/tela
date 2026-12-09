#include "models/krea2/schedule.h"

#include "core/check.h"
#include "models/common/schedule.h"

#include <algorithm>
#include <cmath>

namespace tela::krea2 {
namespace {

constexpr schedule::Shift k_shift{.base_tokens = 256.0, .max_tokens = 6400.0, .base = 0.5, .max = 1.15};
constexpr double k_distilled_mu = 1.15;

}

std::vector<float> plan_sigmas(int steps, int image_tokens, bool distilled) {
  const double mu = distilled ? k_distilled_mu : schedule::shift_mu(image_tokens, k_shift);
  return schedule::flow_sigmas(steps, mu, /*terminal=*/0.0);
}

std::vector<float> plan_edit_sigmas(const std::vector<float>& knots, int steps, int image_tokens,
                                    bool distilled, float denoise) {
  TELA_CHECK(denoise > 0.f && denoise <= 1.f,
           "krea2: --denoise " + std::to_string(denoise) + " is outside (0, 1]");
  if (denoise >= 1.f - 1e-6f) return knots.empty() ? plan_sigmas(steps, image_tokens, distilled) : knots;

  if (knots.empty()) {
    const int planned = std::max(steps, int(double(steps) / double(denoise)));
    const std::vector<float> full = plan_sigmas(planned, image_tokens, distilled);
    return {full.end() - (std::size_t(steps) + 1), full.end()};
  }

  const auto at = std::find_if(knots.begin(), knots.end(), [&](float s) { return s <= denoise; });
  TELA_CHECK(at != knots.end() && knots.end() - at >= 2,
           "krea2: --denoise " + std::to_string(denoise) +
               " is below the lowest rung of the given ladder, " + std::to_string(*(knots.end() - 2)) +
               "; a shorter edit needs a ladder with a rung under it");
  return {at, knots.end()};
}

}
