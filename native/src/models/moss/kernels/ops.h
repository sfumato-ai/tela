#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// MOSS-Image elementwise / norm / rope kernels.
// Every routine mirrors a line-referenced segment of the vendored reference
// (.scratch/T2A/moss/pipeline_moss_image.py); bf16 intermediates are rounded at exactly the
// points where the torch graph materializes a bf16 tensor (per-op rounding discipline), while
// fp32-promoted regions stay in fp32. Divergences from torch kernel internals (gemm/sdpa
// accumulation order) are disclosed under J4 rather than chased bitwise.
namespace tela::models::moss::ops {

// norm1/norm2 fusion (:140/:146): out_bf16[r,:] = ((rmsnorm(x_f32[r,:]) * w) modulated by
// per-vector (scale, shift)) cast to bf16. rmsnorm computes mean-square over cols in fp32 with
// eps=1e-6 (:62). round_pre_mod=true reproduces the block-0-only path where the residual input
// was bf16-quantized: the reference rounds y to the input dtype BEFORE multiplying by the
// bf16 weight (:63), so the intermediate is rounded twice there and once elsewhere.
void rms_modulate(__nv_bfloat16* out, const float* x, const __nv_bfloat16* w,
                  const __nv_bfloat16* scale, const __nv_bfloat16* shift, int rows, int cols, bool round_pre_mod,
                  cudaStream_t stream);

// Per-head RMSNorm over the last head_dim dims of q and k buffers ([rows, heads*head_dim]),
// mirroring q_norm/k_norm applied after unflatten(-1,(heads,-1)) (:143-144) with the
// bf16-rounding norm contract (:63). Weights are head_dim-long vectors shared by all heads.
void qk_norm_headed(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* qw, const __nv_bfloat16* kw, int rows,
                    int heads, int head_dim, cudaStream_t stream);

// Half-split rotary application (_rotate :77-82 with table built per :185-186):
// table[row, j] for j < half holds sin(phase), table[row, half + j] holds cos(phase); dimension
// pair (j, j+half) shares frequency index j % num_bands through the coord outer product.
// Applied in-place to q and k against the SAME table (branch-specific rows). Elementwise math
// runs in fp32 from bf16 inputs with one final bf16 rounding (torch does the same promotion
// internally for its bf16 mul/add chain; single-rounding approximation disclosed under J4).
void rope_apply_half_split(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* table, int rows, int heads,
                           int head_dim, cudaStream_t stream);

// Fused chunk(2,-1) + _situ activation (:66-67, :147): raw[r, :half]=hidden, raw[r, half:]=gate.
// situ(h,g) = 4*tanh(g/4)*sigmoid(g) * 25*tanh(h/25), each torch op materializing a bf16 tensor
// for bf16 inputs, mirrored here op-by-op with explicit bf16 roundings.
void situ_gated(__nv_bfloat16* out, const __nv_bfloat16* raw, int rows, int half, cudaStream_t stream);

// Gated residual add (:145 attention leg, :148 ffn leg): h_f32[r,j] += bf16(delta[r,j] * gate[j]).
// The torch expression multiplies the bf16 projection output by the bf16 modulation vector first
// (one bf16 rounding) and only then adds into the fp32-carried residual stream.
void gated_residual_add(float* h, const __nv_bfloat16* delta, const __nv_bfloat16* gate, int rows, int cols,
                        cudaStream_t stream);

// Final-head normalization leg (:256): input rows are explicitly cast to the norm weight dtype
// (bf16) BEFORE the norm runs; variance therefore sees the rounded values. out = bf16(norm*w).
void final_rmsnorm_round_in(__nv_bfloat16* out, const float* x, const __nv_bfloat16* w, int rows, int cols,
                            cudaStream_t stream);

// Head modulation (:257): o = bf16(bf16(xn * bf16(1 + scale)) + shift) -- mirrors the exact
// torch op sequence where every intermediate materializes as bf16 (no fp32 promotion here:
// the reference state entering this line is bf16 throughout).
void head_modulate_bf16(__nv_bfloat16* out, const __nv_bfloat16* xn, const __nv_bfloat16* scale,
                        const __nv_bfloat16* shift, int rows, int cols, cudaStream_t stream);

// Latent <-> token-layout converters around video_embedder / final_linear_video.
// Token row n maps to spatial index (n / W, n % W) matching meshgrid(indexing='ij') ordering
// (:179) and the transpose(1,2).reshape at :259 / flatten(2).transpose at :247.
//chw_to_tokens rounds fp32 latents to bf16 (the embedder consumes weight dtype, :248).
void chw_to_tokens_bf16(__nv_bfloat16* tok, const float* z_chw, int height, int width, int channels,
                        cudaStream_t stream);
void tokens_to_chw_f32(float* z_chw, const __nv_bfloat16* tok, int height, int width, int channels,
                       cudaStream_t stream);

// Plain elementwise SiLU over a flat bf16 span (time_embedding middle activation, :204).
void silu_bf16_inplace(__nv_bfloat16* io, std::size_t count, cudaStream_t stream);

// _TextBlock path helpers (:93-110): plain RMSNorm consuming BF16 rows directly (variance sees
// the exact bf16 values; y rounds to bf16 before the weight multiply, mirroring :63) and an
// all-bf16 residual add h += delta with one final rounding.
void rmsnorm_bf16_in(__nv_bfloat16* out, const __nv_bfloat16* x, const __nv_bfloat16* w, int rows, int cols,
                     cudaStream_t stream);
void bf16_add_inplace(__nv_bfloat16* io, const __nv_bfloat16* add, std::size_t count, cudaStream_t stream);

// _situ with SEPARATE hidden/gate input buffers (the _TextBlock FFN keeps ffn_up / ffn_gate as
// distinct Linears, unlike the main blocks' fused ffn_up_gate chunking). Same op-for-op chain.
void situ_two_bf16(__nv_bfloat16* out, const __nv_bfloat16* hidden, const __nv_bfloat16* gate, std::size_t count,
                   cudaStream_t stream);

// Row-wise dtype bridge kernels for the fp32 residual stream <-> bf16 matmul boundary.
void bf16_to_fp32(float* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream);

// ---- Sampling-loop elementwise ops ------------------------------------------------------

// Euler update leg of the official FlowMatchEulerDiscreteScheduler.step (vendored copy
// .scratch/T1B/scheduler_flow_match_euler_official.py ~:500/:526): prev = sample + dt*v in fp32
// with stochastic_sampling off. round_bf16 mirrors the reference's terminal cast
// `prev_sample.to(model_output.dtype)` (:526 -- model output is bf16, so every stored latent is
// requantized onto the bf16 grid before re-entering the DiT); false keeps pure-fp32 integration
// (the unrounded-carrier behavior, retained for the A/B differential).
void euler_step_f32(float* z, const float* v, float delta, std::size_t count, bool round_bf16,
                    cudaStream_t stream);

// CFG combine (:411-418), evaluated in fp32 over the two velocity fields: out = neg +
// g*(pos - neg), one fp32 rounding per torch-mirrored op ((pos-neg), g*x, neg+t). The
// reference comment is explicit that combining must happen pre-rounding-conversion in fp32
// ("converting only the combined velocity would preserve rounding errors").
void cfg_combine_f32(float* out, const float* pos, const float* neg, float guidance_scale, std::size_t count,
                     cudaStream_t stream);

// Initial-latent leg (:401-402): randn fp32 straight from philox ("promoting bf16 noise
// afterward cannot restore precision" -- sampling stays fp32 end-to-end). Thin facade over
// kernels/common/philox.cuh following the seedvr2/zimage precedent so the host-side pipeline
// TU never pulls CUDA headers directly.
void fill_normal_f32(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream);

}