#include "common/test_support.h"
#include "core/safetensors.h"
#include "models/qwenimage/schedule.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

// The reference keeps its sigmas in float32, so agreement is to float rounding and no further.
constexpr float k_tolerance = 2e-6f;

template <class T>
std::vector<T> read_raw(const Safetensors& st, const std::string& name) {
  const TensorView& v = st.at(name);
  std::vector<T> out(v.bytes / sizeof(T));
  std::memcpy(out.data(), v.data, v.bytes);
  return out;
}

void test_matches_reference(const std::filesystem::path& fixture) {
  const Safetensors st(fixture);
  const std::vector<std::int32_t> cases = read_raw<std::int32_t>(st, "cases");
  require(cases.size() % 2 == 0 && !cases.empty(), "the fixture lists (steps, tokens) pairs");

  for (std::size_t c = 0; c + 1 < cases.size(); c += 2) {
    const int steps = cases[c], tokens = cases[c + 1];
    const std::string name = "sigmas." + std::to_string(steps) + "." + std::to_string(tokens);
    const std::vector<float> want = read_raw<float>(st, name);
    const std::vector<float> got = tela::qwenimage::plan_sigmas(steps, tokens);

    require(got.size() == want.size(), name + ": " + std::to_string(got.size()) + " sigmas, the reference has " +
                                           std::to_string(want.size()));
    float worst = 0.f;
    std::size_t at = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      // A NaN would slip past the comparison below, and a NaN schedule is exactly what the one-step
      // case produces, so finiteness is checked outright.
      require(std::isfinite(got[i]), name + ": sigma " + std::to_string(i) + " is not a finite number");
      const float off = std::fabs(got[i] - want[i]);
      if (off > worst) worst = off, at = i;
    }
    std::printf("  steps=%3d tokens=%6d sigma[0]=%.6f sigma[%zu]=%.6f worst=%.3e\n", steps, tokens, got[0],
                got.size() - 2, got[got.size() - 2], double(worst));
    require(worst <= k_tolerance, name + ": sigma " + std::to_string(at) + " is " + std::to_string(got[at]) +
                                      ", the reference has " + std::to_string(want[at]));
    require(got.back() == 0.f, name + ": the schedule has to end on zero");
  }
}

}

int main() {
  return check::run("qwenimage_schedule",
                    [] { test_matches_reference(check::repo("native/tests/data/qi21_schedule.safetensors")); });
}
