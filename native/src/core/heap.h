#pragma once

#include "core/ring.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace h3 {

class Heap {
 public:
  Heap() = default;
  ~Heap();
  Heap(const Heap&) = delete;
  Heap& operator=(const Heap&) = delete;

  void* alloc(std::size_t bytes, std::size_t align = 256);
  void* alloc_unmapped(std::size_t bytes, std::size_t align = 256);
  void reserve_host(std::size_t bytes);
  // Shrinks the page-locked tail so it starts at `from`: blocks below it are resident on the device after
  // the runtime re-plan, so their host bytes only need to be pageable for the restore copy.
  void shrink_host_pin(std::size_t from);
  void align_granularity();
  void reset();
  void set_resident(std::size_t keep_bytes, cudaStream_t stream);
  void park(cudaStream_t stream);
  void restore(cudaStream_t stream);
  std::size_t used() const { return used_; }
  std::size_t mapped() const { return mapped_; }
  std::size_t granularity() const { return granularity_; }
  std::uintptr_t base_address() const { return base_; }
  const std::byte* host_at(std::size_t offset) const;
  std::byte* host_mut_at(std::size_t offset);
  bool is_parked() const { return is_parked_; }

 private:
  static constexpr std::size_t k_no_tail = std::numeric_limits<std::size_t>::max();
  void ensure_reserved();
  void ensure_host(std::size_t bytes);

  std::uintptr_t base_ = 0;
  std::size_t reserved_ = 0, mapped_ = 0, virtual_mapped_ = 0, used_ = 0, granularity_ = 0;
  std::size_t tail_start_ = k_no_tail;
  int device_ = 0;
  std::vector<unsigned long long> handles_;
  std::vector<std::size_t> sizes_;
  std::unique_ptr<Pinned> host_;
  std::size_t host_pin_from_ = 0, host_pin_bytes_ = 0;
  bool is_parked_ = false;
  bool host_valid_ = false;
};

}
