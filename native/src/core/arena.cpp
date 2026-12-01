#include "core/arena.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <numeric>
#include <stdexcept>

#include "core/check.h"
#include "core/math.h"

namespace h3 {
namespace {

bool is_overlapping(const Slot& a, const Slot& b) { return a.first <= b.last && b.first <= a.last; }

}

Placement place(std::span<const Slot> slots, std::size_t align) {
  if (align == 0 || (align & (align - 1)) != 0) throw std::invalid_argument("place: alignment must be a power of two");
  for (const Slot& slot : slots)
    if (slot.first > slot.last) throw std::invalid_argument("place: a slot ends before it starts");

  std::vector<std::size_t> order(slots.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return slots[a].bytes != slots[b].bytes ? slots[a].bytes > slots[b].bytes : slots[a].first < slots[b].first;
  });

  Placement result;
  result.offsets.assign(slots.size(), 0);
  std::vector<std::size_t> placed;
  for (std::size_t i : order) {

    std::vector<std::size_t> rivals;
    for (std::size_t j : placed)
      if (is_overlapping(slots[i], slots[j])) rivals.push_back(j);
    std::sort(rivals.begin(), rivals.end(), [&](std::size_t a, std::size_t b) { return result.offsets[a] < result.offsets[b]; });
    std::size_t offset = 0;
    for (std::size_t j : rivals) {
      if (round_up(offset, align) + slots[i].bytes <= result.offsets[j]) break;
      offset = std::max(offset, result.offsets[j] + slots[j].bytes);
    }
    offset = round_up(offset, align);
    result.offsets[i] = offset;
    result.peak = std::max(result.peak, offset + slots[i].bytes);
    placed.push_back(i);
  }
  return result;
}

Arena::~Arena() {
  if (base_ != nullptr) cudaFree(base_);
}

void Arena::resize(std::size_t bytes) {
  if (bytes == capacity_) return;
  release();
  if (bytes == 0) return;
  void* memory = nullptr;
  CUDA_CHECK(cudaMalloc(&memory, bytes));
  base_ = static_cast<std::byte*>(memory);
  capacity_ = bytes;
}

void Arena::release() {
  if (base_ != nullptr) CUDA_CHECK(cudaFree(base_));
  base_ = nullptr;
  capacity_ = 0;
}

}
