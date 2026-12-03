#include "core/ring.h"

#include "core/check.h"
#include "core/os.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace h3 {
namespace {
constexpr std::size_t huge_page = std::size_t(2) << 20;

bool within_pin_limit(std::size_t bytes) {
  const std::string env = os::env_var("H3_HOST_PIN_LIMIT_MB");
  if (env.empty()) return true;
  char* end = nullptr;
  const long long mb = std::strtoll(env.c_str(), &end, 10);
  if (end == env.c_str()) return true;
  return mb > 0 && bytes <= (std::size_t(mb) << 20);
}
}

Pinned::Pinned(std::size_t bytes, bool allow_pageable) {
  if (bytes == 0) throw std::invalid_argument("Pinned: size must be nonzero");
  size_ = (bytes + huge_page - 1) / huge_page * huge_page;
  data_ = static_cast<std::byte*>(os::alloc_hugepage(size_));
  if (allow_pageable) return;  // the owner pins the ranges it actually streams, through pin_range
  const cudaError_t error = cudaHostRegister(data_, size_, cudaHostRegisterPortable);
  if (error == cudaSuccess) {
    ranges_.push_back({0, size_});
    return;
  }
  os::free_hugepage(data_, size_);
  data_ = nullptr;
  throw std::runtime_error(std::string("Pinned: cudaHostRegister of ") + std::to_string(size_) + " bytes: " + cudaGetErrorString(error));
}

bool Pinned::pin_range(std::size_t offset, std::size_t bytes) {
  if (!data_ || bytes == 0 || offset >= size_) return false;
  bytes = (bytes + huge_page - 1) / huge_page * huge_page;
  bytes = std::min(bytes, size_ - offset);
  if (bytes == 0 || !within_pin_limit(bytes)) return false;
  const cudaError_t error = cudaHostRegister(data_ + offset, bytes, cudaHostRegisterPortable);
  if (error != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  ranges_.push_back({offset, bytes});
  return true;
}

bool Pinned::repin_range(std::size_t offset, std::size_t bytes) {
  for (const Range& range : ranges_) cudaHostUnregister(data_ + range.offset);
  ranges_.clear();
  return pin_range(offset, bytes);
}

Pinned::~Pinned() {
  if (data_) {
    for (const Range& range : ranges_) cudaHostUnregister(data_ + range.offset);
    os::free_hugepage(data_, size_);
  }
}

Ring::Ring(const Pieces& pieces, int slots, std::byte* device, cudaStream_t compute)
    : pieces_(pieces), slots_(slots), device_(device), compute_(compute), copy_(nullptr) {
  if (slots < 1 || pieces.copies.empty() || pieces.slot_bytes == 0) throw std::invalid_argument("Ring: needs slots, pieces and a slot size");
  for (const auto& copies : pieces.copies)
    for (const Copy& copy : copies)
      if (copy.offset > pieces.slot_bytes || copy.bytes > pieces.slot_bytes - copy.offset)
        throw std::invalid_argument("Ring: a copy does not fit its slot");
  cudaEvent_t start = nullptr;
  try {
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));
    copied_.assign(pieces.copies.size(), nullptr);
    freed_.assign(pieces.copies.size(), nullptr);
    for (auto* events : {&copied_, &freed_})
      for (cudaEvent_t& event : *events) CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    CUDA_CHECK(cudaEventCreateWithFlags(&start, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(start, compute_));
    CUDA_CHECK(cudaStreamWaitEvent(copy_, start));
    const cudaError_t err = cudaEventDestroy(start);
    start = nullptr;
    CUDA_CHECK(err);
  } catch (...) {
    if (start) cudaEventDestroy(start);
    for (auto* events : {&copied_, &freed_})
      for (cudaEvent_t event : *events)
        if (event) cudaEventDestroy(event);
    if (copy_) cudaStreamDestroy(copy_);
    throw;
  }
}

Ring::~Ring() {
  gpu::drain_teardown(copy_);
  for (auto* events : {&copied_, &freed_})
    for (cudaEvent_t event : *events) cudaEventDestroy(event);
  cudaStreamDestroy(copy_);
}

void Ring::issue() {
  const int count = int(pieces_.copies.size());
  for (; issued_ < count && issued_ < released_ + slots_; ++issued_) {
    const int piece = issued_;
    if (piece >= slots_) CUDA_CHECK(cudaStreamWaitEvent(copy_, freed_[piece - slots_]));
    std::byte* slot = device_ + std::size_t(piece % slots_) * pieces_.slot_bytes;
    for (const Copy& copy : pieces_.copies[piece])
      CUDA_CHECK(cudaMemcpyAsync(slot + copy.offset, copy.host, copy.bytes, cudaMemcpyHostToDevice, copy_));
    CUDA_CHECK(cudaEventRecord(copied_[piece], copy_));
  }
}

const std::byte* Ring::acquire(int piece) {
  if (piece < 0 || piece >= int(pieces_.copies.size())) throw std::out_of_range("Ring::acquire: no piece " + std::to_string(piece));
  issue();
  if (piece >= issued_)
    throw std::logic_error("Ring::acquire: piece " + std::to_string(piece) + " waits for piece " + std::to_string(piece - slots_) + " to be released");
  CUDA_CHECK(cudaStreamWaitEvent(compute_, copied_[piece]));
  return slot(piece);
}

void Ring::release(int piece) {
  if (piece != released_) throw std::logic_error("Ring::release: pieces are released in order, expected " + std::to_string(released_));
  CUDA_CHECK(cudaEventRecord(freed_[piece], compute_));
  ++released_;
  issue();
}

}
