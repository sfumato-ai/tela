#pragma once

#include <cuda_bf16.h>

#include <cstddef>

namespace tela::kv {

struct Cache {
  __nv_bfloat16* kv = nullptr;
  int rows = 0;        // rows per head the buffer holds
  int prefix_rows = 0; // the leading rows a reader attends to, which may be fewer

  constexpr bool empty() const noexcept { return prefix_rows <= 0; }
};

constexpr std::size_t run(int kv_heads, int head_dim, int rows) noexcept {
  return 2 * std::size_t(kv_heads) * std::size_t(rows) * std::size_t(head_dim);
}

constexpr std::size_t bytes(int blocks, int kv_heads, int head_dim, int rows) noexcept {
  return std::size_t(blocks) * run(kv_heads, head_dim, rows) * sizeof(__nv_bfloat16);
}

constexpr __nv_bfloat16* block(const Cache& c, int kv_heads, int head_dim, int index) noexcept {
  return c.kv + std::size_t(index) * run(kv_heads, head_dim, c.rows);
}

}
