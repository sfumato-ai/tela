#pragma once

#include "core/heap.h"
#include "core/safetensors.h"
#include "nn/linear.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace tela::stage {

inline constexpr std::size_t k_align_bytes = 256;

constexpr std::size_t align_up(std::size_t bytes) {
  return (bytes + k_align_bytes - 1) / k_align_bytes * k_align_bytes;
}

constexpr std::size_t plane_bytes(std::int64_t rows, std::int64_t cols) {
  return align_up(std::size_t(rows) * std::size_t(cols) * sizeof(__nv_bfloat16));
}

struct Stacked {
  nn::Linear both;    // the whole [2 * rows, cols] plane, which is what the GEMM reads
  nn::Linear first;   // rows [0, rows), addressable on its own because an adapter names it
  nn::Linear second;  // rows [rows, 2 * rows)
};

struct Staging {
  const Safetensors& st;
  Heap& heap;
  std::vector<DevCopy> batch;
  std::vector<std::vector<__nv_bfloat16>> owned;

  Staging(const Safetensors& file, Heap& h) : st(file), heap(h) {}

  void* carve(const std::string& name, std::initializer_list<std::int64_t> shape);
  nn::Linear linear(const std::string& name, std::int64_t rows, std::int64_t cols);
  nn::Linear rope_linear(const std::string& name, std::int64_t rows, std::int64_t cols, int head_dim);
  const __nv_bfloat16* vector(const std::string& name, std::int64_t elems);
  const __nv_bfloat16* table(const std::string& name, std::int64_t rows, std::int64_t cols);
  const __nv_bfloat16* rope_paired(const std::string& name, std::int64_t rows, std::int64_t cols,
                                   int head_dim);
  const __nv_bfloat16* zero_centered(const std::string& name, std::int64_t elems);
  const __nv_bfloat16* zero_centered_paired(const std::string& name, std::int64_t head_dim);
  Stacked stacked(const std::string& first, const std::string& second, std::int64_t rows, std::int64_t cols);

  static Stacked halves(const nn::Linear& both);

 private:
  std::vector<__nv_bfloat16> fold_zero_centered(const std::string& name, std::int64_t elems);
  std::vector<__nv_bfloat16> narrow(const std::string& name, const TensorView& view);
  const __nv_bfloat16* adopt(std::vector<__nv_bfloat16>&& host);
};

}
