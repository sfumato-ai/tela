#pragma once

#include "models/text/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::text_encoder {

inline constexpr int mlp_chunk = 4096;

struct Rows {
  int rows = 0;
  int prefix_rows = 0;
  int cached_rows = 0;
  const std::int32_t* segments = nullptr;
  int clips = 0;
  const float2* rope = nullptr;
};

struct AttnCapture {
  int prompt_begin = 0;
  int clip_rows = 0;
  float* l24 = nullptr;
  float* l40 = nullptr;
};

struct Scratch {

  float* h;
  __nv_bfloat16 *normed, *qkv, *attn, *out, *gate_up;
  void* coded;
  __nv_bfloat16* prefix_kv;
  std::int8_t* w_unpack = nullptr;
  __nv_bfloat16* w_unpack_bf16 = nullptr;
  __nv_bfloat16* up = nullptr;
  const AttnCapture* capture = nullptr;
};

enum class Scatter : std::uint8_t { copy, add };
void scatter(Scatter op, float* h, const __nv_bfloat16* features, const std::int32_t* rows, int count,
             cudaStream_t stream);
void rms_norm_bf16(const float* h, const __nv_bfloat16* weight, int rows, float eps, __nv_bfloat16* out,
                   cudaStream_t stream);
void add_residual(float* h, const __nv_bfloat16* delta, std::size_t count, cudaStream_t stream);
void to_bf16(const float* h, __nv_bfloat16* out, std::size_t count, cudaStream_t stream);
void unpack_w4_to_i8(const std::uint8_t* codes, const std::uint16_t* params, int rows, int cols, std::int8_t* out,
                     cudaStream_t stream);
void unpack_nvfp4_to_bf16(const std::uint8_t* codes, const std::uint8_t* block_scale, const float* scale_2,
                          int rows, int cols, __nv_bfloat16* out, cudaStream_t stream);
void scale_rows_bf16(__nv_bfloat16* x, const __nv_bfloat16* scale, int rows, int cols, cudaStream_t stream);
void swiglu_bf16(__nv_bfloat16* gate, const __nv_bfloat16* up, const __nv_bfloat16* pre_quant_scale,
                 int rows, int cols, cudaStream_t stream);
void reduce_prompt_attn(const __nv_bfloat16* clip_qkv, const __nv_bfloat16* prefix_k, int cached_rows, int clip_rows,
                        int prompt_begin, float* out_attn, cudaStream_t stream);
void run_layer(int index, const Layer& w, const Rows& rows, const Scratch& s, cudaStream_t stream);
void run_layer_budgeted(int index, const Layer& w, const Rows& r, const Scratch& attn_s, const Scratch& gate_s,
                        const Scratch& down_s, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot,
                        cudaStream_t stream);
void run_layer_w4_budgeted(int index, const LayerW4& w, const Rows& r, const Scratch& attn_s, const Scratch& gate_s,
                           const Scratch& down_s, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot,
                           cudaStream_t stream);
void run_layer_nvfp4_budgeted(int index, const LayerNvfp4& w, const Rows& r, const Scratch& attn_s,
                              const Scratch& mlp_s, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot,
                              cudaStream_t stream);

}
