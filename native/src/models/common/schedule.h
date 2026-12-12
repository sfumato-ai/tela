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

std::vector<float> flow_sigmas(int steps, double mu, double terminal);

std::vector<float> parse_knots(std::string_view key, std::string_view value);

}
