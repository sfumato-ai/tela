#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <vector>

namespace h3 {

struct Copy {
  const std::byte* host = nullptr;
  std::size_t offset = 0, bytes = 0;
};

class Pinned {
 public:
  explicit Pinned(std::size_t bytes);
  ~Pinned();
  Pinned(const Pinned&) = delete;
  Pinned& operator=(const Pinned&) = delete;
  std::byte* data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  std::byte* data_ = nullptr;
  std::size_t size_ = 0;
};

inline std::unique_ptr<Pinned> try_pin(std::size_t bytes) {
  return bytes > 0 ? std::make_unique<Pinned>(bytes) : nullptr;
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
