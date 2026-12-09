#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::models::seedvr2::vae_ops {

void rgb_u8_to_bf16_pad(const std::uint8_t* rgb_u8, __nv_bfloat16* out_bf16, int t_in, int h_in, int w_in, int t_pad,
                        int h_pad, int w_pad, cudaStream_t stream);

void rgb_u8_to_f32_norm(const std::uint8_t* rgb_u8, float* out_f32, std::size_t count, cudaStream_t stream);

void bf16_to_f32_crop(const __nv_bfloat16* in_bf16, float* out_f32, int t_out, int h_pad, int w_pad, int h_out,
                      int w_out, cudaStream_t stream);

void f32_to_rgb_u8(const float* in_f32, std::uint8_t* out_u8, int t, int h_in, int w_in, int h_out, int w_out,
                   cudaStream_t stream);

void split_latent_mean_scale(const __nv_bfloat16* enc_out_ndhwc, float* lat_cthw, int t_lat, int h_lat, int w_lat,
                             float scale, cudaStream_t stream);

void unscale_latent_to_ndhwc(const float* lat_cthw, __nv_bfloat16* dst_ndhwc, int t_lat, int h_lat, int w_lat,
                             float inv_scale, cudaStream_t stream);

void pixel_shuffle_3d(const __nv_bfloat16* src, __nv_bfloat16* dst, int frames, int h, int w, int channels,
                      int temporal_ratio, bool drop_head, cudaStream_t stream);

void collapse_temporal_weights_t1(const __nv_bfloat16* w_3d, __nv_bfloat16* w_2d, std::size_t elems_per_dt,
                                  cudaStream_t stream);

void f32_bias_to_bf16(const float* src, const float* bias, const __nv_bfloat16* residual, __nv_bfloat16* dst, int rows,
                      int cols, cudaStream_t stream);

void softmax_rows_f32_to_bf16(const float* scores, __nv_bfloat16* probs, int rows, int cols, float scale,
                              cudaStream_t stream);

void online_softmax_block_f32_to_bf16(const float* scores, __nv_bfloat16* probs, float* row_max, float* row_sum,
                                      float* row_alpha, int rows, int cols, float scale, bool first_block,
                                      bool single_block, cudaStream_t stream);

void online_attn_accum_f32(float* acc, const float* pv_tile, const float* row_alpha, int rows, int cols,
                           bool first_block, cudaStream_t stream);

void online_attn_finalize_bf16(const float* acc, const float* row_sum, __nv_bfloat16* out, int rows, int cols,
                               cudaStream_t stream);

}
