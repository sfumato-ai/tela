#pragma once

#include <string_view>
#include <vector>

namespace tela::schedule {

struct Shift {
  double base_tokens = 0.0;
  double max_tokens = 0.0;
  double base = 0.0;
  double max = 0.0;
};

double shift_mu(int tokens, const Shift& shift);

// `FlowMatchEulerDiscreteScheduler` with dynamic shifting: an even ramp from 1 down to `1 / steps`,
// warped by `exp(mu)`, then -- when `terminal` is positive -- stretched so the last step lands there
// rather than wherever the warp left it. Returns `steps + 1` sigmas, the last of them zero, so a
// step reads `sigma[i]` and `sigma[i + 1]`.
std::vector<float> flow_sigmas(int steps, double mu, double terminal);

std::vector<float> parse_knots(std::string_view key, std::string_view value);

}
