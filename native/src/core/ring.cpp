#include "core/ring.h"

#include "core/check.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>

namespace h3 {
namespace {

constexpr std::size_t k_huge_bytes = std::size_t(2) << 20;
std::atomic<std::size_t> g_pinned_bytes{0};

std::size_t align_page_checked(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("Pinned: size must be nonzero");
  const std::size_t page = os::page_size_bytes();
  if (bytes > std::numeric_limits<std::size_t>::max() - (page - 1)) throw std::bad_alloc();
  return (bytes + page - 1) / page * page;
}

}

Pinned::Pinned(std::size_t bytes, UnpinnedTag) {
  size_ = align_page_checked(bytes);
  data_ = static_cast<std::byte*>(size_ >= k_huge_bytes ? os::alloc_host_huge(size_) : os::alloc_host(size_));
}

Pinned::Pinned(std::size_t bytes, ReservedTag) : is_reserved_(true) {
  size_ = align_page_checked(bytes);
#ifdef __linux__
  data_ = static_cast<std::byte*>(size_ >= k_huge_bytes ? os::alloc_host_huge(size_) : os::reserve_host(size_));
#else
  data_ = static_cast<std::byte*>(os::reserve_host(size_));
#endif
}

std::unique_ptr<Pinned> Pinned::unpinned(std::size_t bytes) {
  return std::unique_ptr<Pinned>(new Pinned(bytes, UnpinnedTag{}));
}

std::unique_ptr<Pinned> Pinned::reserved(std::size_t bytes) {
  return std::unique_ptr<Pinned>(new Pinned(bytes, ReservedTag{}));
}

std::size_t Pinned::total_pinned_bytes() noexcept { return g_pinned_bytes.load(std::memory_order_relaxed); }

PinBudgetDecision evaluate_pin_budget(const PinBudgetInput& in) noexcept {
  PinBudgetDecision out{};
  const std::size_t resident = std::min(in.span_bytes, in.residency.resident_bytes);
  const std::size_t committed = std::min(in.span_bytes, in.residency.committed_bytes);
  out.need_phys_bytes = in.span_bytes - resident;
  out.need_commit_bytes = in.is_reserved ? (in.span_bytes - committed) : 0;

  if (in.mem.total_bytes > 0) {
    const std::size_t phys_avail = in.mem.available_bytes;
    if (out.need_phys_bytes > phys_avail || in.headroom_bytes > phys_avail - out.need_phys_bytes) {
      out.reject = PinReject::low_host_ram;
      return out;
    }
    if (in.is_reserved) {
      const std::size_t commit_avail = in.mem.commit_available_bytes;
      if (out.need_commit_bytes > commit_avail || in.headroom_bytes > commit_avail - out.need_commit_bytes) {
        out.reject = PinReject::low_host_ram;
        return out;
      }
    }
  }

  if (in.span_bytes > in.pin_limit_bytes || in.pinned_bytes > in.pin_limit_bytes - in.span_bytes) {
    out.reject = PinReject::pin_limit;
    return out;
  }

  const std::size_t raw_phys =
      in.mem.available_bytes >= in.mem.reclaimable_ws_bytes
          ? (in.mem.available_bytes - in.mem.reclaimable_ws_bytes)
          : 0;
  if (in.mem.reclaimable_ws_bytes > 0 &&
      (out.need_phys_bytes > raw_phys || in.headroom_bytes > raw_phys - out.need_phys_bytes)) {
    out.trim_working_set = true;
  }
  return out;
}

Pinned::Pinned(std::size_t bytes, std::size_t headroom_bytes) : Pinned(bytes, UnpinnedTag{}) {
  (void)pin(0, size_, headroom_bytes, "host_pin_pageable");
}

void Pinned::commit(std::size_t offset_bytes, std::size_t bytes) {
  if (!data_ || !is_reserved_ || bytes == 0 || offset_bytes >= size_) return;
  os::commit_host(data_, offset_bytes, std::min(bytes, size_ - offset_bytes));
}

void Pinned::decommit(std::size_t offset_bytes, std::size_t bytes) noexcept {
  if (!data_ || !is_reserved_ || bytes == 0 || offset_bytes >= size_) return;
  const std::size_t req_end = offset_bytes + std::min(bytes, size_ - offset_bytes);
  if (!is_pinned_ || !pinned_base_ || pinned_bytes_ == 0) {
    os::decommit_host(data_, offset_bytes, req_end - offset_bytes);
    return;
  }
  const std::size_t pin_start = static_cast<std::size_t>(pinned_base_ - data_);
  const std::size_t pin_end = pin_start + pinned_bytes_;
  if (offset_bytes < pin_start) {
    const std::size_t lo_end = std::min(req_end, pin_start);
    os::decommit_host(data_, offset_bytes, lo_end - offset_bytes);
  }
  if (req_end > pin_end) {
    const std::size_t hi_start = std::max(offset_bytes, pin_end);
    os::decommit_host(data_, hi_start, req_end - hi_start);
  }
}

bool Pinned::pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes, const char* perf_key) {
  if (!data_ || bytes == 0 || offset_bytes >= size_) {
    unpin();
    return true;
  }
  const std::size_t clamped_bytes = std::min(bytes, size_ - offset_bytes);
  const std::size_t page = os::page_size_bytes();
  const std::size_t start = (offset_bytes / page) * page;
  const std::size_t end = std::min(size_, ((offset_bytes + clamped_bytes + page - 1) / page) * page);
  const std::size_t span = end - start;
  if (span == 0) {
    unpin();
    return true;
  }
  if (is_pinned_ && pinned_base_ == data_ + start && pinned_bytes_ == span) return true;

  unpin();
  PinBudgetInput budget{
      .span_bytes = span,
      .headroom_bytes = headroom_bytes > 0 ? headroom_bytes : os::host_pin_headroom_bytes(),
      .pinned_bytes = g_pinned_bytes.load(std::memory_order_relaxed),
      .pin_limit_bytes = os::host_pin_limit_bytes(),
      .mem = os::host_mem_info(),
      .residency = os::host_range_residency(data_ + start, span),
      .is_reserved = is_reserved_,
  };
  PinBudgetDecision decision{};
  for (;;) {
    decision = evaluate_pin_budget(budget);
    if (!decision.allowed()) {
      if (perf_key) {
        perf::state().note(perf_key, decision.reject == PinReject::low_host_ram ? "low_host_ram"
                                                                                : "cudaHostRegister_fallback");
      }
      return false;
    }
    if (g_pinned_bytes.compare_exchange_weak(budget.pinned_bytes, budget.pinned_bytes + span,
                                             std::memory_order_acq_rel, std::memory_order_relaxed))
      break;
  }

  if (decision.trim_working_set) {
    os::trim_working_set(std::size_t(256) << 20);
  }
  if (is_reserved_) {
    try {
      os::commit_host(data_, start, span);
    } catch (...) {
      g_pinned_bytes.fetch_sub(span, std::memory_order_acq_rel);
      throw;
    }
  }
  const cudaError_t error = cudaHostRegister(data_ + start, span, cudaHostRegisterPortable);
  if (error == cudaSuccess) {
    pinned_base_ = data_ + start;
    pinned_bytes_ = span;
    is_pinned_ = true;
    return true;
  }
  g_pinned_bytes.fetch_sub(span, std::memory_order_acq_rel);
  (void)cudaGetLastError();
  if (perf_key) perf::state().note(perf_key, "cudaHostRegister_fallback");
  return false;
}

void Pinned::unpin() noexcept {
  if (is_pinned_ && pinned_base_) {
    (void)cudaHostUnregister(pinned_base_);
    g_pinned_bytes.fetch_sub(pinned_bytes_, std::memory_order_acq_rel);
  }
  pinned_base_ = nullptr;
  pinned_bytes_ = 0;
  is_pinned_ = false;
}

Pinned::~Pinned() noexcept {
  unpin();
  if (data_) {
    if (is_reserved_) os::release_host(data_, size_);
    else os::free_host(data_, size_);
  }
}

Ring::Ring(const Pieces& pieces, int slots, std::byte* device, cudaStream_t compute, PinnedUploader* uploader)
    : pieces_(pieces), uploader_(uploader), slots_(slots), device_(device), compute_(compute) {
  if (slots < 1 || pieces.copies.empty() || pieces.slot_bytes == 0)
    throw std::invalid_argument("Ring: needs slots, pieces and a slot size");
  for (const auto& copies : pieces.copies)
    for (const Copy& copy : copies) {
      if (copy.file && !uploader_) throw std::invalid_argument("Ring: file-backed copy needs an uploader");
      if (copy.offset > pieces.slot_bytes || copy.bytes > pieces.slot_bytes - copy.offset)
        throw std::invalid_argument("Ring: a copy does not fit its slot");
    }
  copy_ = gpu::Stream::create(true, true);
  copied_.reserve(pieces.copies.size());
  freed_.reserve(pieces.copies.size());
  for (std::size_t i = 0; i < pieces.copies.size(); ++i) {
    copied_.push_back(gpu::Event::create());
    freed_.push_back(gpu::Event::create());
  }
  const gpu::Event start = gpu::Event::create();
  start.record(compute_);
  start.wait_on(copy_);
}

Ring::~Ring() noexcept = default;

void Ring::issue() try {
  if (issue_error_) std::rethrow_exception(issue_error_);
  const int count = static_cast<int>(pieces_.copies.size());
  for (; issued_ < count && issued_ < released_ + slots_; ++issued_) {
    const int piece = issued_;
    if (piece >= slots_) freed_[static_cast<std::size_t>(piece - slots_)].wait_on(copy_);
    std::byte* dst = device_ + static_cast<std::size_t>(piece % slots_) * pieces_.slot_bytes;
    for (const Copy& copy : pieces_.copies[static_cast<std::size_t>(piece)]) {
      if (copy.file) uploader_->upload_streamed(dst + copy.offset, copy, copy_);
      else CUDA_CHECK(cudaMemcpyAsync(dst + copy.offset, copy.host, copy.bytes, cudaMemcpyHostToDevice, copy_));
    }
    copied_[static_cast<std::size_t>(piece)].record(copy_);
  }
} catch (...) {
  if (uploader_) {
    gpu::drain_teardown(copy_);
    uploader_->release_staging();
  }
  throw;
}

const std::byte* Ring::acquire(int piece) {
  if (piece < 0 || piece >= static_cast<int>(pieces_.copies.size()))
    throw std::out_of_range("Ring::acquire: no piece " + std::to_string(piece));
  issue();
  if (piece >= issued_)
    throw std::logic_error("Ring::acquire: piece " + std::to_string(piece) + " waits for piece " +
                           std::to_string(piece - slots_) + " to be released");
  copied_[static_cast<std::size_t>(piece)].wait_on(compute_);
  return slot(piece);
}

void Ring::release(int piece) {
  if (piece != released_)
    throw std::logic_error("Ring::release: pieces are released in order, expected " + std::to_string(released_));
  freed_[static_cast<std::size_t>(piece)].record(compute_);
  ++released_;
  issue();
}

void Ring::release_nothrow(int piece) noexcept {
  if (piece != released_) return;
  if (cudaEventRecord(freed_[static_cast<std::size_t>(piece)], compute_) != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  ++released_;
  try { issue(); } catch (...) { issue_error_ = std::current_exception(); }
}

}
