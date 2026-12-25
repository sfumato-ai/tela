#include "core/arena.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"

namespace tela {
namespace {

bool is_overlapping(const Slot& a, const Slot& b) { return a.first <= b.last && b.first <= a.last; }

}

namespace arena {

Placement pack_slots(std::span<const Slot> slots, std::size_t align_bytes) {
  if (!is_pow2(align_bytes))
    throw std::invalid_argument("arena::pack_slots: alignment must be a power of two");
  for (const Slot& slot : slots) {
    if (slot.first > slot.last) throw std::invalid_argument("arena::pack_slots: a slot ends before it starts");
    if (slot.align_bytes != 0 && !is_pow2(slot.align_bytes))
      throw std::invalid_argument("arena::pack_slots: slot alignment must be a power of two");
  }

  std::vector<std::size_t> order(slots.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return slots[a].bytes != slots[b].bytes ? slots[a].bytes > slots[b].bytes : slots[a].first < slots[b].first;
  });

  Placement result;
  result.offsets.assign(slots.size(), 0);
  std::vector<std::size_t> placed;
  placed.reserve(slots.size());
  std::vector<std::size_t> rivals;
  rivals.reserve(slots.size());
  for (std::size_t i : order) {
    if (slots[i].bytes == 0) continue;
    const std::size_t slot_align = slots[i].align_bytes != 0 ? slots[i].align_bytes : align_bytes;
    rivals.clear();
    for (std::size_t j : placed)
      if (is_overlapping(slots[i], slots[j])) rivals.push_back(j);
    std::sort(rivals.begin(), rivals.end(), [&](std::size_t a, std::size_t b) { return result.offsets[a] < result.offsets[b]; });
    std::size_t offset = 0;
    for (std::size_t j : rivals) {
      const std::size_t aligned = checked::align_up(offset, slot_align);
      if (slots[i].bytes <= result.offsets[j] && aligned <= result.offsets[j] - slots[i].bytes) break;
      offset = std::max(offset, result.offsets[j] + slots[j].bytes);
    }
    offset = checked::align_up(offset, slot_align);
    const std::size_t end = checked::add(offset, slots[i].bytes);
    result.offsets[i] = offset;
    result.peak = std::max(result.peak, end);
    placed.push_back(i);
  }
  return result;
}

}

Arena::~Arena() noexcept { release(); }

void Arena::resize(std::size_t bytes) {
  if (!try_resize(bytes)) CUDA_CHECK(cudaErrorMemoryAllocation);
}

bool Arena::try_resize(std::size_t bytes) {
  if (bytes == capacity_) return true;
  release();
  if (bytes == 0) return true;
  void* memory = nullptr;
  const cudaError_t err = cudaMalloc(&memory, bytes);
  if (err != cudaSuccess) {
    if (err == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      return false;
    }
    CUDA_CHECK(err);
  }
  base_ = static_cast<std::byte*>(memory);
  capacity_ = bytes;
  return true;
}

void Arena::release() noexcept {
  if (base_ != nullptr) (void)cudaFree(base_);
  base_ = nullptr;
  capacity_ = 0;
}

}
