#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::attn {

struct RegionBiasPlan {
  int text_rows = 0;
  int video_begin = 0;
  int video_rows = 0;
  const float* text_bias_log2 = nullptr;
  const std::int32_t* text_col_to_slot = nullptr;
  const float* bias_table_log2 = nullptr;
  int active_text_count = 0;
  float* record_mass = nullptr;
  const std::int32_t* record_col_to_rec = nullptr;
  int num_records = 0;

  bool has_bias() const noexcept {
    return text_rows > 0 && video_rows > 0 &&
           (text_bias_log2 != nullptr ||
            (active_text_count > 0 && text_col_to_slot != nullptr && bias_table_log2 != nullptr));
  }
  bool has_record() const noexcept {
    return text_rows > 0 && video_rows > 0 && num_records > 0 && record_mass != nullptr &&
           record_col_to_rec != nullptr;
  }
  bool active() const noexcept { return has_bias() || has_record(); }
};

struct RegionBiasArgs {
  const __nv_bfloat16* q = nullptr;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  __nv_bfloat16* out = nullptr;
  long long q_row_stride = 0;
  long long kv_row_stride = 0;
  long long head_stride = 0;
  long long out_row_stride = 0;
  int q_rows = 0;
  int kv_rows = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 128;
  float scale = 0.f;
  RegionBiasPlan plan{};
};

void region_bias(const RegionBiasArgs& args, cudaStream_t stream);

}  // namespace tela::attn
