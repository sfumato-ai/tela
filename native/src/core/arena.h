#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace h3 {

struct Slot {
  std::size_t bytes = 0;
  int first = 0, last = 0;
};

struct Placement {
  std::vector<std::size_t> offsets;
  std::size_t peak = 0;
};

Placement place(std::span<const Slot> slots, std::size_t align = 256);

class Arena {
 public:
  Arena() = default;
  ~Arena();
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  void resize(std::size_t bytes);
  void release();
  std::byte* at(std::size_t offset) const { return base_ + offset; }
  std::size_t capacity() const { return capacity_; }

 private:
  std::byte* base_ = nullptr;
  std::size_t capacity_ = 0;
};

}
