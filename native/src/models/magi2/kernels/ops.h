#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::magi2::ops {

enum class CacheHint : std::uint8_t { stream, l2 };

std::size_t skinny_proj_workspace_bytes(int max_rows, int cols, int out_cols, int sms, bool rms_norm) noexcept;

void rms_norm_skinny_proj_bf16_to_f32(const __nv_bfloat16* x, const float* weight, const float* bias, float* out,
                                      int rows, int cols, int out_cols, float eps, cudaStream_t stream,
                                      CacheHint cache_x = CacheHint::stream, void* workspace = nullptr,
                                      std::size_t workspace_bytes = 0);

void bf16_skinny_proj_to_f32(const __nv_bfloat16* x, const float* weight, const float* bias, float* out, int rows,
                             int cols, int out_cols, cudaStream_t stream, CacheHint cache_x = CacheHint::stream,
                             void* workspace = nullptr, std::size_t workspace_bytes = 0);

void mhc_pre(const __nv_bfloat16* s, const float* h_logits, __nv_bfloat16* h_post, __nv_bfloat16* h_res,
             __nv_bfloat16* inp, int tokens, int width, cudaStream_t stream);

void mhc_pre_rms_norm(const __nv_bfloat16* s, const float* h_logits, const float* pre_norm, float eps,
                      __nv_bfloat16* h_post, __nv_bfloat16* h_res, __nv_bfloat16* inp, int tokens, int width,
                      cudaStream_t stream);

void mhc_post(const __nv_bfloat16* s_in, const __nv_bfloat16* branch_out, const __nv_bfloat16* h_post,
              const __nv_bfloat16* h_res, __nv_bfloat16* s_out, int tokens, int width, cudaStream_t stream);

void mhc_post_add(const __nv_bfloat16* s_in, const __nv_bfloat16* branch_out, const __nv_bfloat16* branch_add,
                  const __nv_bfloat16* h_post, const __nv_bfloat16* h_res, __nv_bfloat16* s_out, int tokens,
                  int width, cudaStream_t stream);

void compute_fourier_rope96(const float* coords, float* rope, int rows, bool multimodal, cudaStream_t stream);

void apply_rope96(const __nv_bfloat16* x, const float* rope, __nv_bfloat16* out, int rows, int heads, int head_dim,
                  cudaStream_t stream);

void qkv_rope96_bf16(const __nv_bfloat16* qkv, const float* q_norm_weight, const float* k_norm_weight,
                                  const float* rope, const std::int32_t* perm, __nv_bfloat16* q_out,
                                  __nv_bfloat16* k_out, __nv_bfloat16* v_out, int rows, int total_rows, int q_heads,
                                  int kv_heads, int head_dim, float eps, cudaStream_t stream);

void overwrite_time_embed(__nv_bfloat16* hidden, const float* raw_t, int total_rows, int valid_rows, int width,
                          cudaStream_t stream, const std::int32_t* perm = nullptr);

void patchify_video(const float* latent_cthw, float* dst_rows, int channels, int t, int h, int w, int dst_cols,
                    cudaStream_t stream);

void unpatchify_video(const float* src_rows, float* latent_cthw, int channels, int t, int h, int w, int src_cols,
                      cudaStream_t stream);

void mul_attn_gate(const __nv_bfloat16* attn_out, const float* gate_logits, __nv_bfloat16* out, int rows, int heads,
                   int head_dim, cudaStream_t stream);

void permute_gate_bf16(const __nv_bfloat16* attn_out, const std::int32_t* perm,
                                         const float* gate_logits, __nv_bfloat16* out, int rows, int src_rows,
                                         int heads, int head_dim, cudaStream_t stream);

void modality_permute_bf16(const __nv_bfloat16* src, const std::int32_t* perm, __nv_bfloat16* dst, int rows,
                           int src_rows, int cols, cudaStream_t stream);

void modality_unpermute_bf16(const __nv_bfloat16* src, const std::int32_t* inv_perm, __nv_bfloat16* dst, int rows,
                             int src_rows, int cols, cudaStream_t stream);

void scatter_rows_bf16(const __nv_bfloat16* src, const std::int32_t* perm, __nv_bfloat16* dst, int rows, int dst_rows,
                       int cols, cudaStream_t stream);

void ear_denorm_f32(const float* latents, const float* mean, const float* std_dev, float* out, int steps, int dim,
                    cudaStream_t stream);

void ear_split_mean_norm_f32(const float* src_t2c, const float* mean, const float* std_dev, float* out_tc, int steps,
                             int dim, cudaStream_t stream);

void ear_rope32_attn_f32(const float* qkv, float* out, int steps, int heads, int head_dim, cudaStream_t stream);

void ear_glu_silu_f32(const float* in, float* out, int rows, int dim, cudaStream_t stream);

void ear_interleaved_to_planar_f32(const float* src_tc, float* dst_ct, int frames, int channels, cudaStream_t stream);

void swiglu7_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int rows, int inter, cudaStream_t stream);

void add_bias_f32_to_bf16(const float* src, const float* bias, __nv_bfloat16* dst, int rows, int cols,
                          cudaStream_t stream);

void heads_to_hsd_bf16(const __nv_bfloat16* src_shd, __nv_bfloat16* dst_hsd, int rows, int num_heads,
                                     int d_head, cudaStream_t stream);

void heads_to_shd_bf16(const __nv_bfloat16* src_hsd, __nv_bfloat16* dst_shd, int rows, int num_heads,
                                     int d_head, cudaStream_t stream);

void bf16_to_f32_heads_chunk(const __nv_bfloat16* src_hsd, float* dst_hcd, int heads, int src_rows, int row_begin,
                             int chunk_rows, int d_head, cudaStream_t stream);

void nvfp4_swap_nibbles_inplace(std::uint8_t* data, std::size_t bytes, cudaStream_t stream);

void nvfp4_unswizzle_128x4(const std::uint8_t* src, std::uint8_t* dst, int planes, int rows, int scale_cols,
                           cudaStream_t stream);

void check_all_finite_bf16(const __nv_bfloat16* x, std::size_t elems, std::int32_t* bad_flag_dev,
                           cudaStream_t stream);

void check_all_finite_f32(const float* x, std::size_t elems, std::int32_t* bad_flag_dev, cudaStream_t stream);

void f32_tchw_to_u8_thwc(const float* src_tchw, std::uint8_t* dst_thwc, int frames, int height, int width,
                         cudaStream_t stream);

void interleave_gate_up_rows_u8(const std::uint8_t* src, std::uint8_t* dst, int planes, int inter, int row_bytes,
                                cudaStream_t stream);

}  // namespace tela::magi2::ops
