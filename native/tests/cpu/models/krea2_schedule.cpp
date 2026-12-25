#include "common/test_support.h"
#include "core/safetensors.h"
#include "models/krea2/schedule.h"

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
  require(cases.size() % 3 == 0 && !cases.empty(), "the fixture lists (steps, tokens, distilled) triples");

  for (std::size_t c = 0; c + 2 < cases.size(); c += 3) {
    const int steps = cases[c], tokens = cases[c + 1], distilled = cases[c + 2];
    const std::string name = "sigmas." + std::to_string(steps) + "." + std::to_string(tokens) + "." +
                             std::to_string(distilled);
    const std::vector<float> want = read_raw<float>(st, name);
    const std::vector<float> got = krea2::plan_sigmas(steps, tokens, distilled != 0);

    require(got.size() == want.size(), name + ": " + std::to_string(got.size()) +
                                           " sigmas, the reference has " + std::to_string(want.size()));
    float worst = 0.f;
    std::size_t at = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      require(std::isfinite(got[i]), name + ": sigma " + std::to_string(i) + " is not a finite number");
      const float off = std::fabs(got[i] - want[i]);
      if (off > worst) worst = off, at = i;
    }
    std::printf("  steps=%3d tokens=%6d distilled=%d sigma[0]=%.6f sigma[%zu]=%.6f worst=%.3e\n", steps,
                tokens, distilled, got[0], got.size() - 2, got[got.size() - 2], double(worst));
    require(worst <= k_tolerance, name + ": sigma " + std::to_string(at) + " is " + std::to_string(got[at]) +
                                      ", the reference has " + std::to_string(want[at]));
    require(got.back() == 0.f, name + ": the schedule has to end on zero");
  }
}

// The turbo checkpoint carries one shift for every resolution, which is the whole point of the flag:
// a render that passes it the wrong way gets a schedule meant for 28 steps.
void test_distilled_ignores_resolution() {
  const std::vector<float> small = krea2::plan_sigmas(8, 1024, true);
  const std::vector<float> large = krea2::plan_sigmas(8, 65536, true);
  require(small == large, "the distilled schedule does not move with the image size");

  const std::vector<float> base_small = krea2::plan_sigmas(8, 1024, false);
  const std::vector<float> base_large = krea2::plan_sigmas(8, 65536, false);
  require(base_small != base_large, "the base schedule does move with the image size");
  // The first sigma is 1 on every schedule; the shift shows up in how fast the ramp falls away
  // from it, so the comparison has to be on an interior step.
  require(base_small[1] < small[1], "a smaller shift drops the schedule faster");
}

void test_edit_walks_the_bottom() {
  const std::vector<float> full = krea2::plan_sigmas(8, 4096, false);
  require(krea2::plan_edit_sigmas({}, 8, 4096, false, 1.f) == full,
          "a full denoise is the whole planned ladder");
  const std::vector<float> knots = {1.f, 0.8f, 0.5f, 0.2f, 0.f};
  require(krea2::plan_edit_sigmas(knots, 4, 4096, false, 1.f) == knots,
          "a full denoise is the whole given ladder");

  require(krea2::plan_edit_sigmas({}, 8, 4096, false, 0.9f) == full,
          "a denoise that truncates back to the step count walks the whole ladder");

  float previous = 2.f;
  for (const float denoise : {0.9f, 0.7f, 0.5f, 0.3f, 0.1f}) {
    const std::vector<float> got = krea2::plan_edit_sigmas({}, 8, 4096, false, denoise);
    std::printf("  planned denoise %.2f -> %zu steps, from sigma %.4f\n", double(denoise), got.size() - 1,
                double(got.front()));
    require(got.size() == 9, "a planned ladder keeps the step count the render asked for");
    require(got.back() == 0.f, "the ladder still finishes");
    require(got.front() <= previous, "a shorter denoise starts no higher");
    previous = got.front();
    for (std::size_t i = 1; i < got.size(); ++i)
      require(got[i] < got[i - 1], "the ladder still falls at every step");
  }

  // The given ladder is entered at its highest rung that is at or below the denoise asked for.
  const std::vector<float> at_half = krea2::plan_edit_sigmas(knots, 4, 4096, false, 0.5f);
  require((at_half == std::vector<float>{0.5f, 0.2f, 0.f}), "a given ladder is entered, not re-planned");
  const std::vector<float> between = krea2::plan_edit_sigmas(knots, 4, 4096, false, 0.6f);
  require((between == std::vector<float>{0.5f, 0.2f, 0.f}), "a denoise between rungs takes the lower one");

  // Below the ladder's lowest rung there is no step left to take, which is worth saying rather than
  // rendering nothing.
  const std::string under = check::error_of([&] { (void)krea2::plan_edit_sigmas(knots, 4, 4096, false, 0.1f); });
  require(under.find("0.2") != std::string::npos,
          "a denoise under the given ladder is refused, and the message names the lowest rung, got \"" +
              under + "\"");
  require(!check::error_of([&] { (void)krea2::plan_edit_sigmas({}, 8, 4096, false, 0.f); }).empty(),
          "a zero denoise is refused");
  require(!check::error_of([&] { (void)krea2::plan_edit_sigmas({}, 8, 4096, false, 1.5f); }).empty(),
          "a denoise over one is refused");
}

}

int main() {
  return check::run("krea2_schedule", [] {
    // What needs no fixture runs first, so a machine without the parity file still checks the
    // arithmetic rather than reporting the whole test skipped.
    test_distilled_ignores_resolution();
    test_edit_walks_the_bottom();
    test_matches_reference(check::repo("native/tests/data/krea2_schedule.safetensors"));
  });
}
