#pragma once

#ifndef __CPROVER__
#include "core/math.h"
#include <concepts>
#include <stdexcept>
#include <utility>
#endif

#include <cstddef>
#include <limits>

namespace tela {
#ifndef __CPROVER__
namespace checked {

template <std::integral T>
constexpr T narrow(std::integral auto value) {
  if (std::cmp_less(value, 0) || !std::in_range<T>(value)) throw std::overflow_error("count out of range");
  return static_cast<T>(value);
}
constexpr std::size_t add(std::integral auto a, std::integral auto b) {
  const auto x = narrow<std::size_t>(a), y = narrow<std::size_t>(b);
  if (x > std::numeric_limits<std::size_t>::max() - y) throw std::overflow_error("sum overflow");
  return x + y;
}
constexpr std::size_t mul(std::integral auto a, std::integral auto b) {
  const auto x = narrow<std::size_t>(a), y = narrow<std::size_t>(b);
  if (y != 0 && x > std::numeric_limits<std::size_t>::max() / y) throw std::overflow_error("product overflow");
  return x * y;
}
constexpr std::size_t ceil_div(std::integral auto value, std::integral auto divisor) {
  const auto unit = narrow<std::size_t>(divisor);
  if (unit == 0) throw std::invalid_argument("zero divisor");
  return div_up(narrow<std::size_t>(value), unit);
}
constexpr std::size_t round_up(std::integral auto value, std::integral auto unit) {
  return mul(ceil_div(value, unit), unit);
}
constexpr std::size_t align_up(std::integral auto value, std::integral auto alignment) {
  if (!is_pow2(narrow<std::size_t>(alignment))) throw std::invalid_argument("alignment must be a power of two");
  return round_up(value, alignment);
}

}  // namespace checked
#endif

namespace vram {

constexpr std::size_t k_size_max = std::numeric_limits<std::size_t>::max();
constexpr std::size_t sat_add(std::size_t a, std::size_t b) noexcept { return a > k_size_max - b ? k_size_max : a + b; }
constexpr std::size_t sat_sub(std::size_t a, std::size_t b) noexcept { return a > b ? a - b : std::size_t{0}; }
constexpr std::size_t usable_with_floor(std::size_t free_bytes, std::size_t floor_bytes, std::size_t cap_bytes,
                                        std::size_t fixed_bytes = 0, std::size_t owned_bytes = 0) noexcept {
  return sat_sub(cap_bytes && sat_sub(cap_bytes, owned_bytes) < sat_sub(free_bytes, floor_bytes)
                     ? sat_sub(cap_bytes, owned_bytes)
                     : sat_sub(free_bytes, floor_bytes),
                 fixed_bytes);
}
constexpr std::size_t phase_peak(std::size_t transient, std::size_t scratch,  // dead-wiring-ok: wave-e-memory-cost
                                 std::size_t initial_kv) noexcept {
  return transient > sat_add(scratch, initial_kv) ? transient : sat_add(scratch, initial_kv);
}
constexpr bool fits(std::size_t budget, std::size_t weights, std::size_t experts, std::size_t runtime,
                    std::size_t shared_host) noexcept {
  return weights <= budget && experts <= budget - weights && runtime <= budget - weights - experts &&
         shared_host <= budget - weights - experts - runtime;
}

}  // namespace vram
}  // namespace tela
