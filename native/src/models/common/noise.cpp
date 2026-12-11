#include "models/common/noise.h"

#include <array>
#include <cmath>
#include <numbers>

namespace tela::noise {

namespace {

using Words = std::array<std::uint32_t, 4>;

Words philox(std::uint64_t index, std::uint32_t stream, std::uint64_t seed) {
  Words c = {std::uint32_t(index), std::uint32_t(index >> 32), stream, 0};
  std::uint32_t k0 = std::uint32_t(seed), k1 = std::uint32_t(seed >> 32);
  for (int round = 0; round < 10; ++round) {
    const std::uint64_t p0 = std::uint64_t(0xD2511F53u) * c[0], p1 = std::uint64_t(0xCD9E8D57u) * c[2];
    c = {std::uint32_t(p1 >> 32) ^ c[1] ^ k0, std::uint32_t(p1), std::uint32_t(p0 >> 32) ^ c[3] ^ k1,
         std::uint32_t(p0)};
    k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
  }
  return c;
}

void box_muller(std::uint32_t radius_word, std::uint32_t angle_word, float* out) {
  const float u = (float(radius_word >> 9) + 0.5f) * 0x1p-23f;
  const float angle = float(angle_word >> 8) * 0x1p-24f * 2.f * std::numbers::pi_v<float>;
  const float radius = std::sqrt(-2.f * std::log(u));
  out[0] = radius * std::cos(angle), out[1] = radius * std::sin(angle);
}

}

std::vector<float> normal(std::size_t count, std::uint64_t seed, std::uint32_t stream) {
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; i += 4) {
    const Words w = philox(i / 4, stream, seed);
    float z[4];
    box_muller(w[0], w[1], z), box_muller(w[2], w[3], z + 2);
    for (std::size_t j = 0; j < 4 && i + j < count; ++j) out[i + j] = z[j];
  }
  return out;
}

}
