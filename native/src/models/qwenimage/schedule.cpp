#include "models/qwenimage/schedule.h"

#include "models/common/schedule.h"

namespace tela::qwenimage {

namespace {

constexpr schedule::Shift k_shift{.base_tokens = 256.0, .max_tokens = 8192.0, .base = 0.5, .max = 0.9};
constexpr double k_terminal = 0.02;

}

std::vector<float> plan_sigmas(int steps, int target_tokens) {
  return schedule::flow_sigmas(steps, schedule::shift_mu(target_tokens, k_shift), k_terminal);
}

}
