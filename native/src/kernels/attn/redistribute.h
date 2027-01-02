#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::attn {

struct Span {
  int begin = 0;
  int end = 0;
  bool operator==(const Span&) const = default;
};

inline constexpr int k_max_redistribute_spans = 8;

struct RedistributePlan {
  const std::int32_t* query_bin = nullptr;  // [q_rows], < 0 => standard attention
  const std::int32_t* key_bin = nullptr;    // [kv_rows], < 0 => non-target key
  const float* penalty_log2 = nullptr;      // [query_bins * key_bins], nullptr => no penalty (skips Pass 1)
  const float* mass_log2 = nullptr;         // [q_rows], nullptr => uniform default_mass_log2
  int query_bins = 0;
  int key_bins = 0;
  Span key_spans[k_max_redistribute_spans] = {};  // sorted disjoint [begin, end) covering all key_bin[c] >= 0
  int key_span_count = 0;
  float default_mass_log2 = 0.0f;

  bool active() const noexcept { return query_bin != nullptr && key_bin != nullptr && key_span_count > 0; }
};

struct RedistributeArgs {
  const __nv_bfloat16* q = nullptr;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  __nv_bfloat16* out = nullptr;
  long long q_row_stride = 0;    // elements; 0 => q_heads * head_stride
  long long kv_row_stride = 0;   // elements; 0 => kv_heads * head_stride
  long long head_stride = 0;     // elements; 0 => head_dim
  long long out_row_stride = 0;  // elements; 0 => q_heads * head_stride
  int q_rows = 0;
  int kv_rows = 0;               // 0 => q_rows
  int q_heads = 0;
  int kv_heads = 0;              // 0 => q_heads
  int head_dim = 128;            // validated == 128 at host boundary
  float scale = 0.0f;            // 0 => 1 / sqrt(head_dim)
  RedistributePlan plan;
};

void redistribute(const RedistributeArgs& args, cudaStream_t stream);

}  // namespace tela::attn
