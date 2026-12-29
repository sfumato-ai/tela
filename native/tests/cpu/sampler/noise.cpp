#include "common/test_support.h"
#include "core/safetensors.h"
#include "models/common/noise.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

template <class T>
std::vector<T> read_raw(const Safetensors& st, const std::string& name) {
  const TensorView& v = st.at(name);
  std::vector<T> out(v.bytes / sizeof(T));
  std::memcpy(out.data(), v.data, v.bytes);
  return out;
}

// Both sides run the same float32 arithmetic, but `log`, `cos` and `sin` are the platform's own, so
// the draws agree to a few last bits rather than exactly. That is far tighter than anything a
// parity script starting from this noise would notice.
constexpr float k_tolerance = 1e-6f;

void test_matches_reference(const std::filesystem::path& fixture) {
  const Safetensors st(fixture);
  const std::vector<std::int32_t> cases = read_raw<std::int32_t>(st, "cases");
  // Four fields per case: count, stream, and the seed's low and high words -- safetensors here has
  // no 64-bit integer type.
  require(cases.size() % 4 == 0 && !cases.empty(), "the fixture lists four fields per case");

  for (std::size_t c = 0; c < cases.size(); c += 4) {
    const std::int32_t count = cases[c], stream = cases[c + 1];
    const std::uint64_t seed =
        std::uint64_t(std::uint32_t(cases[c + 2])) | (std::uint64_t(std::uint32_t(cases[c + 3])) << 32);
    const std::string name =
        "draw." + std::to_string(count) + "." + std::to_string(seed) + "." + std::to_string(stream);
    const std::vector<float> want = read_raw<float>(st, name);
    const std::vector<float> got = noise::normal(std::size_t(count), seed, std::uint32_t(stream));

    require(got.size() == want.size(), name + ": " + std::to_string(got.size()) + " values, the reference has " +
                                           std::to_string(want.size()));
    float worst = 0.f;
    std::size_t at = 0;
    double sum = 0.0, sq = 0.0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      const float off = std::fabs(got[i] - want[i]) / std::max(1.f, std::fabs(want[i]));
      if (off > worst) worst = off, at = i;
      sum += got[i], sq += double(got[i]) * got[i];
    }
    const double mean = sum / double(got.size());
    std::printf("  count=%6d stream=%d mean=%+.6f std=%.6f worst=%.3e\n", count, stream, mean,
                std::sqrt(sq / double(got.size()) - mean * mean), double(worst));
    require(worst <= k_tolerance, name + ": value " + std::to_string(at) + " is " + std::to_string(got[at]) +
                                      ", the reference has " + std::to_string(want[at]));
  }
}

}

int main() {
  return check::run("noise",
                    [] { test_matches_reference(check::repo("native/tests/data/qi21_noise.safetensors")); });
}
