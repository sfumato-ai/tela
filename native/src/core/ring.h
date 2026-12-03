#pragma once

#include "core/os.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3 {

struct Copy {
  const std::byte* host = nullptr;
  std::size_t offset = 0, bytes = 0;
};

class Pinned {
 public:
  explicit Pinned(std::size_t bytes, bool allow_pageable = false);
  ~Pinned();
  Pinned(const Pinned&) = delete;
  Pinned& operator=(const Pinned&) = delete;
  std::byte* data() const { return data_; }
  std::size_t size() const { return size_; }
  bool is_pinned() const { return !ranges_.empty(); }

  // Page-locks [offset, offset+bytes) on demand. A caller that only streams part of the allocation (a DiT
  // host shadow keeps resident blocks on the device) pins just that part, so the untouched head stays
  // pageable and never commits physical memory. Returns false, leaving the range pageable, when the driver
  // refuses; the allocation stays valid either way.
  bool pin_range(std::size_t offset, std::size_t bytes);

  // Replaces every registered range with [offset, offset+bytes). Used when the runtime residency turns out
  // higher than the load-time plan, so the blocks that get restored to the device do not stay page-locked.
  bool repin_range(std::size_t offset, std::size_t bytes);

 private:
  struct Range {
    std::size_t offset = 0, bytes = 0;
  };
  std::byte* data_ = nullptr;
  std::size_t size_ = 0;
  std::vector<Range> ranges_;
};

inline std::unique_ptr<Pinned> try_pin(std::size_t bytes) {
  return bytes > 0 ? std::make_unique<Pinned>(bytes) : nullptr;
}

inline std::unique_ptr<Pinned> pin_checked(std::size_t bytes, const char* label, std::size_t headroom_bytes = 0) {
  const std::size_t avail = os::host_mem_available_bytes();
  if (avail > 0 && (bytes > avail || headroom_bytes > avail - bytes))
    throw std::runtime_error(std::string(label) + ": need " + std::to_string(bytes + headroom_bytes) +
                             " pinned host bytes, only " + std::to_string(avail) + " available");
  return std::make_unique<Pinned>(bytes);
}

struct Pieces {
  std::vector<std::vector<Copy>> copies;
  std::size_t slot_bytes = 0;
};

class Ring {
 public:
  Ring(const Pieces& pieces, int slots, std::byte* device, cudaStream_t compute);
  ~Ring();
  Ring(const Ring&) = delete;
  Ring& operator=(const Ring&) = delete;
  const std::byte* slot(int piece) const { return device_ + std::size_t(piece % slots_) * pieces_.slot_bytes; }
  void prefetch() { issue(); }
  const std::byte* acquire(int piece);
  void release(int piece);

 private:
  const Pieces& pieces_;
  int slots_;
  std::byte* device_;
  cudaStream_t compute_, copy_ = nullptr;
  std::vector<cudaEvent_t> copied_, freed_;
  int issued_ = 0, released_ = 0;
  void issue();
};

}
