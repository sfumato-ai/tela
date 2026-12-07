#pragma once

#include "core/cuda_raii.h"
#include "core/os.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <utility>
#include <vector>

namespace h3 {

class PinnedUploader;

struct PinBudget {
  std::size_t span_bytes = 0, headroom_bytes = 0, pinned_bytes = 0, pin_limit_bytes = 0;
  os::HostMemInfo mem{};
  os::HostRangeResidency residency{};
  bool is_reserved = false;
};

enum class PinPlan : std::uint8_t { ok, trim_ws, low_host_ram, pin_limit };
PinPlan check_pin_budget(const PinBudget& b) noexcept;

struct Copy {
  const std::byte* host = nullptr;
  std::size_t offset = 0, bytes = 0;
  const os::MappedFile* file = nullptr;
};

class Pinned {
 public:
  class UnpinGuard {
   public:
    explicit UnpinGuard(Pinned* buf = nullptr) noexcept : buf_(buf) {}
    ~UnpinGuard() noexcept {
      if (buf_) buf_->unpin();
    }
    UnpinGuard(const UnpinGuard&) = delete;
    UnpinGuard& operator=(const UnpinGuard&) = delete;

   private:
    Pinned* buf_ = nullptr;
  };
  explicit Pinned(std::size_t bytes, std::size_t headroom_bytes = 0);
  ~Pinned() noexcept;
  Pinned(const Pinned&) = delete;
  Pinned& operator=(const Pinned&) = delete;

  static std::unique_ptr<Pinned> unpinned(std::size_t bytes);
  static std::unique_ptr<Pinned> reserved(std::size_t bytes);
  static std::size_t total_pinned_bytes() noexcept;

  void commit(std::size_t offset_bytes, std::size_t bytes);
  void decommit(std::size_t offset_bytes, std::size_t bytes) noexcept;
  bool pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes = 0,
           const char* perf_key = "host_pin_pageable");
  void unpin() noexcept;

  std::byte* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool is_pinned() const noexcept { return is_pinned_; }
  std::size_t pinned_bytes() const noexcept { return pinned_bytes_; }
  std::size_t pinned_offset() const noexcept {
    return pinned_base_ ? std::size_t(pinned_base_ - data_) : 0;
  }

 private:
  struct UnpinnedTag {};
  struct ReservedTag {};
  Pinned(std::size_t bytes, UnpinnedTag);
  Pinned(std::size_t bytes, ReservedTag);

  std::byte* data_ = nullptr;
  std::size_t size_ = 0;
  std::byte* pinned_base_ = nullptr;
  std::size_t pinned_bytes_ = 0;
  bool is_pinned_ = false;
  bool is_reserved_ = false;
};

inline std::unique_ptr<Pinned> try_pin(std::size_t bytes, std::size_t headroom_bytes = 0) {
  return bytes > 0 ? std::make_unique<Pinned>(bytes, headroom_bytes) : nullptr;
}

struct Pieces {
  std::vector<std::vector<Copy>> copies;
  std::size_t slot_bytes = 0;

  static Pieces uniform(const std::byte* base, std::size_t piece_bytes, int count, int passes = 1) {
    Pieces p;
    p.slot_bytes = piece_bytes;
    if (count <= 0 || passes <= 0 || piece_bytes == 0) return p;
    p.copies.reserve(std::size_t(passes) * std::size_t(count));
    for (int pass = 0; pass < passes; ++pass)
      for (int i = 0; i < count; ++i)
        p.copies.push_back({Copy{base + std::size_t(i) * piece_bytes, 0, piece_bytes}});
    return p;
  }
};

class Ring {
 public:
  class Guard {
   public:
    Guard() = default;
    Guard(Ring* ring, int piece, const std::byte* p) noexcept : ptr(p), ring_(ring), piece_(piece) {}
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    Guard(Guard&& o) noexcept
        : ptr(std::exchange(o.ptr, nullptr)), ring_(std::exchange(o.ring_, nullptr)), piece_(o.piece_) {}
    Guard& operator=(Guard&& o) noexcept {
      if (this != &o) {
        if (ring_) ring_->release_nothrow(piece_);
        ptr = std::exchange(o.ptr, nullptr);
        ring_ = std::exchange(o.ring_, nullptr);
        piece_ = o.piece_;
      }
      return *this;
    }
    ~Guard() noexcept {
      if (ring_) ring_->release_nothrow(piece_);
    }

    void release() {
      if (Ring* r = std::exchange(ring_, nullptr)) {
        ptr = nullptr;
        r->release(piece_);
      }
    }

    const std::byte* ptr = nullptr;

   private:
    Ring* ring_ = nullptr;
    int piece_ = -1;
  };

  class DualGuard {
   public:
    DualGuard() = default;
    DualGuard(Ring* ring, int p0, const std::byte* a, int p1, const std::byte* b) noexcept
        : first(a), second(b), ring_(ring), p0_(p0), p1_(p1) {}
    DualGuard(const DualGuard&) = delete;
    DualGuard& operator=(const DualGuard&) = delete;
    DualGuard(DualGuard&& o) noexcept
        : first(std::exchange(o.first, nullptr)),
          second(std::exchange(o.second, nullptr)),
          ring_(std::exchange(o.ring_, nullptr)),
          p0_(o.p0_),
          p1_(o.p1_) {}
    DualGuard& operator=(DualGuard&& o) noexcept {
      if (this != &o) {
        if (ring_) {
          ring_->release_nothrow(p0_);
          ring_->release_nothrow(p1_);
        }
        first = std::exchange(o.first, nullptr);
        second = std::exchange(o.second, nullptr);
        ring_ = std::exchange(o.ring_, nullptr);
        p0_ = o.p0_;
        p1_ = o.p1_;
      }
      return *this;
    }
    ~DualGuard() noexcept {
      if (ring_) {
        ring_->release_nothrow(p0_);
        ring_->release_nothrow(p1_);
      }
    }

    void release() {
      if (Ring* r = std::exchange(ring_, nullptr)) {
        first = second = nullptr;
        r->release(p0_);
        r->release(p1_);
      }
    }

    const std::byte* first = nullptr;
    const std::byte* second = nullptr;

   private:
    Ring* ring_ = nullptr;
    int p0_ = -1;
    int p1_ = -1;
  };

  Ring(const Pieces& pieces, int slots, std::byte* device, cudaStream_t compute, PinnedUploader* uploader = nullptr);
  ~Ring() noexcept;
  Ring(const Ring&) = delete;
  Ring& operator=(const Ring&) = delete;
  const std::byte* slot(int piece) const { return device_ + std::size_t(piece % slots_) * pieces_.slot_bytes; }
  void prefetch() { issue(); }
  const std::byte* acquire(int piece);
  [[nodiscard]] Guard lease(int piece) { return Guard(this, piece, acquire(piece)); }
  [[nodiscard]] DualGuard lease_pair(int p0, int p1) {
    const std::byte* a = acquire(p0);
    try {
      return DualGuard(this, p0, a, p1, acquire(p1));
    } catch (...) {
      release_nothrow(p0);
      throw;
    }
  }
  void release(int piece);
  void release_nothrow(int piece) noexcept;

 private:
  const Pieces& pieces_;
  PinnedUploader* uploader_;
  int slots_;
  std::byte* device_;
  cudaStream_t compute_;
  std::vector<gpu::Event> copied_, freed_;
  gpu::Stream copy_;
  int issued_ = 0, released_ = 0;
  std::exception_ptr issue_error_;
  void issue();

};

}
