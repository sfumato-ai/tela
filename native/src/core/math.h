#pragma once

#include <cstddef>
#include <cstdint>

namespace h3 {

template <class T, class U>
constexpr T div_up(T value, U divisor) {
  return T((value + divisor - 1) / divisor);
}

template <class T, class U>
constexpr T round_up(T value, U multiple) {
  return div_up(value, multiple) * T(multiple);
}

constexpr unsigned blocks_for(std::size_t items, int per_block) { return unsigned(div_up(items, per_block)); }

inline bool overlaps(const void* a, std::size_t ab, const void* b, std::size_t bb) {
  const auto a0 = reinterpret_cast<std::uintptr_t>(a), b0 = reinterpret_cast<std::uintptr_t>(b);
  return a0 < b0 + bb && b0 < a0 + ab;
}

}
