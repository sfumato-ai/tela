#pragma once

#include <cuda_bf16.h>

#include <cstddef>

namespace tela::kv {

// Keys and values held across attention calls, one run per transformer block, in the layout
// `flash::Args::write_kv` writes and `prefix_kv` reads:
// [k head][row][head_dim] then [v head][row][head_dim].
//
// The keys are already normed and rotated when they land here, so a reader attends to them as they
// are and passes no rotary table of its own for them. What a family caches differs -- Qwen-Image
// holds the block-causal prefix it reuses from one sampling step to the next, Krea 2 holds the
// reference pictures it encodes once before the first step -- but the arithmetic is the same.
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
