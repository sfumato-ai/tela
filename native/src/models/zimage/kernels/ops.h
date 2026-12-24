#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace tela::models::zimage::ops {

void patchify_2x2_bf16(const float* z_chw, __nv_bfloat16* tokens, int latent_h, int latent_w, cudaStream_t stream);

void unpatchify_2x2_f32(const __nv_bfloat16* tokens, float* out_chw, int token_h, int token_w, cudaStream_t stream);

void timestep_sinusoid_upload(float value, __nv_bfloat16* out_dev, std::size_t count, cudaStream_t stream);

void rope_urpe_inplace(__nv_bfloat16* q, __nv_bfloat16* k, const std::int32_t* coords, const float* freqs, int rows,
                       int heads, int head_dim, cudaStream_t stream);

void qk_rmsnorm_headed(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* qw, const __nv_bfloat16* kw, int rows,
                       int heads, int head_dim, float eps, cudaStream_t stream);

void mod_split_scale_gate(const __nv_bfloat16* mod, float* scale_msa, float* gate_msa, float* scale_mlp,
                          float* gate_mlp, int dim, cudaStream_t stream);

void final_scale_prep(const __nv_bfloat16* lin_out, float* scale_out, int dim, cudaStream_t stream);

void rms_norm_global_scale(__nv_bfloat16* out, const __nv_bfloat16* x, const __nv_bfloat16* w, const float* scale,
                           int rows, int cols, float eps, cudaStream_t stream);

void gated_rms_norm_add(__nv_bfloat16* h, const __nv_bfloat16* y, const __nv_bfloat16* w, const float* gate, int rows,
                        int cols, float eps, cudaStream_t stream);

void silu_mul_bf16(__nv_bfloat16* out, const __nv_bfloat16* a, const __nv_bfloat16* b, std::size_t count,
                   cudaStream_t stream);

void silu_bf16(__nv_bfloat16* out, const __nv_bfloat16* in, std::size_t count, cudaStream_t stream);

// q_off / k_off / v_off select which contiguous segments of the fused [row, 3*dim] buffer feed
// q, k and v. The knob exists purely as a diagnostic bisect for the fusion-order hypothesis
// (the released checkpoint stores one fused attention.qkv weight whose column-block order was
// adjudicated [q|k|v]); production code pins the verified order via dit.h's qkv_order_.
// All three outputs are DENSE [rows, dim] buffers: flash::attend applies ONE kv_row_stride to
// both its k and v pointers, so k and v must share a stride — reading k dense but v packed at
// 3*dim silently feeds OOB garbage into every attention layer.
void split_qkv_bf16(const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v, int rows, int dim,
                    int q_off, int k_off, int v_off, cudaStream_t stream);

void fill_rows_from_vector(__nv_bfloat16* dst, const __nv_bfloat16* vector, int row_begin, int rows, int cols,
                           cudaStream_t stream);

void layer_norm_mod_scale_bf16(__nv_bfloat16* out, const __nv_bfloat16* x, const float* scale, int rows, int cols,
                               float eps, cudaStream_t stream);

void euler_step_f32(float* z, const float* v, float delta, std::size_t count, cudaStream_t stream);

void fill_normal_philox(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream);

}