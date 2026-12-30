#pragma once

#include "kernels/attn/phases.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::attn {

enum class ReuseLayout : std::uint8_t {
  packed_qkv,
  split_kv,
};

struct ReuseDst {
  ReuseLayout layout = ReuseLayout::packed_qkv;
  __nv_bfloat16* qkv = nullptr;
  __nv_bfloat16* k = nullptr;
  __nv_bfloat16* v = nullptr;
  long long kv_row_stride = 0;
  int head_dim = k_head_dim;
};

void extract_reuse_kv(const Source& src, int active_rows, int rows, int kv_heads, __nv_bfloat16* reuse_kv,
                      cudaStream_t stream);

void fill_reuse_kv(const ReuseDst& dst, int active_rows, int rows, int kv_heads, const __nv_bfloat16* reuse_kv,
                   cudaStream_t stream);

void compact_query_permutation(const std::int32_t* key_permutation, const std::int32_t* order, int rows,
                               int sparse_rows, int heads, int active_rows, std::int32_t* query_permutation,
                               cudaStream_t stream);

}  // namespace tela::attn
