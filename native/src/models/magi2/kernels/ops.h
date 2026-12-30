#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::magi2::ops {

void mhc_pre(const __nv_bfloat16* s, const float* h_logits, __nv_bfloat16* h_post, __nv_bfloat16* h_res,
             __nv_bfloat16* inp, int tokens, int width, cudaStream_t stream);

void mhc_post(const __nv_bfloat16* s_in, const __nv_bfloat16* branch_out, const __nv_bfloat16* h_post,
              const __nv_bfloat16* h_res, __nv_bfloat16* s_out, int tokens, int width, cudaStream_t stream);

void compute_fourier_rope96(const float* coords, float* rope, int rows, bool multimodal, cudaStream_t stream);

void apply_rope96(const __nv_bfloat16* x, const float* rope, __nv_bfloat16* out, int rows, int heads, int head_dim,
                  cudaStream_t stream);

void apply_rope96_f32_to_bf16(const float* x, const float* rope, __nv_bfloat16* out, int rows, int heads, int head_dim,
                              cudaStream_t stream);

void overwrite_time_embed(__nv_bfloat16* hidden, const float* raw_t, int total_rows, int valid_rows, int width,
                          cudaStream_t stream);

void patchify_video(const float* latent_cthw, float* dst_rows, int channels, int t, int h, int w, int dst_cols,
                    cudaStream_t stream);

void unpatchify_video(const float* src_rows, float* latent_cthw, int channels, int t, int h, int w, int src_cols,
                      cudaStream_t stream);

void mul_attn_gate(const __nv_bfloat16* attn_out, const float* gate_logits, __nv_bfloat16* out, int rows, int heads,
                   int head_dim, cudaStream_t stream);

void modality_permute_bf16(const __nv_bfloat16* src, const std::int32_t* perm, __nv_bfloat16* dst, int rows,
                           int src_rows, int cols, cudaStream_t stream);

void modality_unpermute_bf16(const __nv_bfloat16* src, const std::int32_t* inv_perm, __nv_bfloat16* dst, int rows,
                             int src_rows, int cols, cudaStream_t stream);

void modality_permute_f32(const float* src, const std::int32_t* perm, float* dst, int rows, int src_rows, int cols,
                          cudaStream_t stream);

void modality_unpermute_f32(const float* src, const std::int32_t* inv_perm, float* dst, int rows, int src_rows,
                            int cols, cudaStream_t stream);

void ear_denorm_f32(const float* latents, const float* mean, const float* std_dev, float* out, int steps, int dim,
                    cudaStream_t stream);

void ear_rope32_attn_f32(const float* qkv, float* out, int steps, int heads, int head_dim, cudaStream_t stream);

void ear_glu_silu_f32(const float* in, float* out, int rows, int dim, cudaStream_t stream);

void ear_interleaved_to_planar_f32(const float* src_tc, float* dst_ct, int frames, int channels, cudaStream_t stream);

}  // namespace tela::magi2::ops
