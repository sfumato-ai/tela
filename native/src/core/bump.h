#pragma once

#include "core/math.h"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace h3 {

struct Bump {
  std::byte* base = nullptr;
  std::size_t offset = 0, limit = 0;

  static Bump measure() { return {}; }
  static Bump over(void* data, std::size_t bytes) {
    if (!data) throw std::invalid_argument("bump: null scratch buffer");
    return {static_cast<std::byte*>(data), 0, bytes};
  }

  template <class T = std::byte>
  T* alloc(std::size_t count, std::size_t align = 256) {
    using Elem = std::conditional_t<std::is_void_v<T>, std::byte, T>;
    const std::size_t at = round_up(offset, align);
    const std::size_t end = at + count * sizeof(Elem);
    if (base != nullptr && end > limit)
      throw std::runtime_error("bump: scratch overflow (need " + std::to_string(end) + " bytes, have " +
                               std::to_string(limit) + ")");
    offset = end;
    return base != nullptr ? reinterpret_cast<T*>(base + at) : nullptr;
  }

  Bump fork() const { return {base, offset, limit}; }
  void take_max(const Bump& branch) {
    if (branch.offset > offset) offset = branch.offset;
  }
  std::size_t bytes(std::size_t align = 256) const { return round_up(offset, align); }
};

}
