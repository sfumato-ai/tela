#pragma once

// QI-VAE decode face -- three micro kernels only.
//
// Everything heavy in the QwenImage-2.1 decoder path reuses the exported wan_vae detail runners
// (run_conv1x1 / run_conv2d / run_attn_block) and ops (rms_norm_3d / dup_up_3d); this family adds
// exactly the glue those runners cannot express with kt==1 image degeneration:
//   qi_denorm_hwc : raw latent CHW f32 -> affine (z*std+mean) -> bf16 HWC rows x z
//   qi_add_bf16   : elementwise bf16 residual accumulation (resnet skip fusion)
//   qi_head_chw   : final conv output bf16 HWC rows x c -> user-visible f32 CHW planes
// No wan_vae file is modified; these live in the qwenimage write domain per ticket lease.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace tela::models::qwenimage::qi_ops {

// dst[(y*w + x)*z + c] = src[c*h*w + y*w + x] * std[c] + mean[c]
void denorm_hwc(const float* z_chw, const float* mean, const float* std_dev, __nv_bfloat16* dst_hwc, int h, int w,
                int z_dim, cudaStream_t stream);

// dst[i] = bf16(f32(a[i]) + f32(b[i])), n elements, no aliasing between operands and dst.
void add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* a, const __nv_bfloat16* b, std::size_t n, cudaStream_t stream);

// dst[c*h*w + y*w + x] = f32(src[(y*w + x)*c + ch...]) full HWC->CHW plane transpose.
void head_chw(float* dst_chw, const __nv_bfloat16* src_hwc, int h, int w, int channels, cudaStream_t stream);

// --------------------------------------------------------------------------------------------
// DiT glue kernels. Carrier contract: activations ride __nv_bfloat16; every op computes
// in fp32 opmath and rounds once at its materialization boundary, mirroring torch CUDA semantics
// for bf16 tensors operand-by-operand (source-of-truth transcription: transformer_qwenimage21.py,
// see dit.cpp header notes). "text_rows" selects modulation semantics: tokens r < text_rows read
// modulation row 1 (the causal_condition t==0 row), tokens r >= text_rows read row 0 (real timestep).
// --------------------------------------------------------------------------------------------

// Token-layout latents <-> CHW state carriers. Both sides round onto the bf16 grid exactly where the
// reference pipeline holds a bf16 tensor (latents / noise_pred).
//   dst[(r*w + c)*z + ch] = bf16(z_chw[ch*h*w + r*w + c]); token order is row-major (h slowest).
void chw_to_tokens_bf16(__nv_bfloat16* dst_tok, const float* z_chw, int h, int w, int z_dim, cudaStream_t stream);
//   v_tok[t, c] arrives already-rounded (upstream kernel emitted bf16); widen losslessly to f32 CHW.
void tokens_to_chw_f32(float* dst_chw, const __nv_bfloat16* v_tok, int h, int w, int c_dim, cudaStream_t stream);

// ZeroCenterRMSNorm (transformer :170-185): fp32 stats over dim, rrms = rsqrt(mean(x^2)+eps),
// x *= rrms in fp32 -> bf16 rounding, then multiply by (weight + 1) computed elementwise
// (fp32 add/mul opmath, bf16 result). No aliasing between io and w.
void zero_center_rmsnorm_bf16(__nv_bfloat16* dst, const __nv_bfloat16* io, const __nv_bfloat16* w, int rows,
                              int dim, float eps, cudaStream_t stream);

// img_norm1/img_norm2 (LayerNorm affine-free, eps passed in) fused with adaLN scale selection:
//   sel = (r < text_rows) ? 1 : 0 ; scale = mod[sel][quarter*dim + col] ; out = bf16(LN(h)) * (1+scale)
// The (1+scale) product mirrors torch's two chained bf16 ops: xn*(1+s) with fp32 opmath per op.
// quarter indexes the modulation row quarters [scale_a|gate_a|scale_f|gate_f], dim wide each.
void ln_modulate_bf16(__nv_bfloat16* dst, const __nv_bfloat16* h, const __nv_bfloat16* mod, int rows, int dim,
                      int quarter, int text_rows, float eps, cudaStream_t stream);

// Same LayerNorm but scale-only head leg (norm_out.norm, transformer :215-235 target rows only):
// scale vector is one dim-wide row (already selected), no text/real split inside this call.
void ln_scale_only_bf16(__nv_bfloat16* dst, const __nv_bfloat16* h, const __nv_bfloat16* scale, int rows, int dim,
                        float eps, cudaStream_t stream);

// Gated residual (block forward :640/:645): h += bf16(tanh(g_sel)) * y with per-op bf16 rounding:
//   g = mod[sel][gate_quarter*dim + col]; t1 = bf16(tanh(f32(g))); t2 = bf16(f32(t1)*f32(y)); h = bf16(f32(h)+f32(t2)).
void gated_residual_tanh_bf16(__nv_bfloat16* h_io, const __nv_bfloat16* y, const __nv_bfloat16* mod, int rows,
                              int dim, int gate_quarter, int text_rows, cudaStream_t stream);

// SwiGLU on the fused gate_up output (swiglu ref computes silu(gate)*proj with both halves bf16):
//   dst[r, j] = bf16( f32(bf16(silu(f32(raw[r,j])))) * f32(raw[r, F+j]) ), raw row stride 2F, gate half first.
void swiglu_gate_mul_bf16(__nv_bfloat16* dst, const __nv_bfloat16* raw, int rows, int ffn, cudaStream_t stream);

// Elementwise activations, fp32 opmath -> bf16 rounding per element, n elements:
//   silu(x)  = x * sigmoid(x)          (block MLP feedforward activation_fn)
//   gelu_tanh = 0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3)))  (txt_in act, approximate='tanh')
void silu_bf16_inplace(__nv_bfloat16* io, std::size_t n, cudaStream_t stream);
void gelu_tanh_bf16_inplace(__nv_bfloat16* io, std::size_t n, cudaStream_t stream);

// Head-wise RMSNorm on q/k before RoPE (diffusers RMSNorm, normalization.py): variance in fp32 over
// the last head_dim, x *= rsqrt(var+eps) fp32 -> bf16 rounding, then * weight in bf16 semantics.
// Layout: every row holds `heads` consecutive head_dim windows; applied in place to q and k alike.
void qk_head_norm_bf16(__nv_bfloat16* q_io, __nv_bfloat16* k_io, const __nv_bfloat16* qw, const __nv_bfloat16* kw,
                       int rows, int heads, float eps, cudaStream_t stream);

// Interleaved-pair rotary (apply_rotary_emb_qwen use_real=False / view_as_complex path): pair p of a
// head window rotates elements (2p, 2p+1) as complex mult against table[row][p] = (cos, sin) fp32;
// phases computed host-side. In-place fp32 math, single bf16 rounding at write.
void rope_interleaved_bf16(__nv_bfloat16* qk_io, const float2* angles, int rows, int row_stride, int heads,
                           int pairs, cudaStream_t stream);

// Dequant staging bridge: dst[i] = bf16(src[i]) round-to-nearest-even, n elements.
void convert_f32_to_bf16(__nv_bfloat16* dst, const float* src, std::size_t n, cudaStream_t stream);

// Euler update (scheduler step :519 prev_sample = sample + dt*model_output, terminal cast to the
// model dtype): state rides f32 but each step result lands on the bf16 grid:
//   x[i] = bf16( f32(x[i]) + dt * f32(v[i]) ) -- v arrives rounded upstream; dt is an fp32 scalar.
void euler_update_bf16_round(float* x_io, const __nv_bfloat16* v, float dt, std::size_t n, cudaStream_t stream);

} // namespace tela::models::qwenimage::qi_ops