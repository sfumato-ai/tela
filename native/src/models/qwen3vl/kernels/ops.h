#pragma once

#include "models/qwen3vl/qwen3vl.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::text_encoder::vision_ops {

void patchify_span(const std::uint8_t* rgb0, int h0, int w0, const std::uint8_t* rgb1, int h1, int w1, int grid_h,
                   int grid_w, int patch_size, int temporal_patch, int spatial_merge, float* out, cudaStream_t stream);
void build_rope(const std::int32_t* segs, const int2* grids, int span_count, int patches, int vision_head_dim,
                int spatial_merge, float2* rope, cudaStream_t stream);
void add_pos_embed(const float* patch_out, const __nv_bfloat16* pos_table, const std::int32_t* segs, const int2* grids,
                   int span_count, int patches, int vision_hidden, int pos_grid, int spatial_merge, float* x,
                   cudaStream_t stream);
void add_residual(float* x, const float* y, std::size_t n, cudaStream_t stream);
void widen_bf16(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream);

}

// MOSS Qwen3_5 hybrid surfaces. Kept separate from the legacy dense path so every
// existing kernel stays byte-for-byte untouched; MOSS forwards opt in explicitly.
namespace tela::text_encoder::moss_ops {

// Zero-centered RMSNorm weight fold: out[i] = bf16(f32(w[i]) + 1). The fp32 add happens BEFORE
// the bf16 store (never in the bf16 domain), so w near zero keeps full
// relative precision on (1+w).
void zc_add_one(const __nv_bfloat16* w, __nv_bfloat16* out, std::size_t n, cudaStream_t stream);

// Attention output gate: attn[i] *= sigmoid(fp32(gate[i])), applied in-place just before o_proj.
void sigmoid_gate_mul(__nv_bfloat16* attn, const __nv_bfloat16* gate_logits, std::size_t n, cudaStream_t stream);

// MOSS d256 attention pre-pass. flash dispatch tops out at head_dim 128, so MOSS
// full-attn layers (head_dim 256) run their fused prepare work here first — in-place over a packed
// [rows, q_dim+2*kv_dim] bf16 buffer: qk-RMSNorm on q/k heads, partial rotary over the first
// 2*pairs dims with pairing (j, j+pairs) and identity beyond (flash.cu rope_elem convention).
// qw/kw MUST arrive already zero-centered-folded (caller ran zc_add_one); this kernel multiplies
// them plainly — adding another +1 here would double-fold (the 2+w defect, now fixed).
// qw==nullptr skips norms; rope==nullptr or pairs<=0 skips rotary. Legacy configs never reach
// this surface.
void prep_qkv_d256(__nv_bfloat16* qkv, const __nv_bfloat16* qw, const __nv_bfloat16* kw, float eps,
                   const float2* rope, int pairs, int rows, int qd, int kvd, int hd, cudaStream_t stream);

// MOSS causal softmax attention core for head_dim > k_head_dim. flash.cu's dispatch
// switch only knows D in {64,72,128}, so d256 cannot ride its pipeline even after the prep pass;
// this core reads the same packed nn::packed_qkv layout ([rows,(qh+2·kvh)·hd], already normed and
// rotated in place by prep_qkv_d256) and writes out=[rows,qh·hd] row-major bf16. Causal mask,
// scale=hd^-0.5, grouped repeat_kv (q-head hh attends kv-head hh/(qh/kvh), HF :781-790 contiguous
// groups), fp32 accumulation domain. One block per (token, q-head); dynamic smem holds the row's
// scores (throw above ~48KB/row cap). Correctness-first single-block reference kernel —
// tiling/flash-style perf work is out of scope.
void attn_d256_causal(__nv_bfloat16* qkv, __nv_bfloat16* out, int q_heads, int kv_heads, int head_dim, int rows,
                      cudaStream_t stream);

// ---- MOSS gated-delta-net (linear_attention) surfaces ------------------------------
// Three correctness-first kernels composing the GDN layer forward on a single text stream. Channel
// layout everywhere pre/post conv is [q | k | v] = [kh*hd | kh*hd | vh*hd]; grouped-value heads
// follow HF repeat_interleave (:500-503): expanded v-head s serves q/k head s/group, group=vh/kh.

// Depthwise CAUSAL conv1d over [rows, conv_dim] bf16 with left zero-pad, fused SiLU, k taps fixed
// at cfg.gdn_conv_k. Weight row-major [conv_dim, 1, k] flattened. Accumulates fp32 (conv inputs are
// bf16 gemm outputs), stores bf16. Grid spans channels x tokens; one thread per output element.
void gdn_conv_silu(const __nv_bfloat16* qkv, const __nv_bfloat16* w, __nv_bfloat16* out, int rows, int conv_dim,
                   int conv_k, cudaStream_t stream);

// Sequential delta-rule scan (HF torch_recurrent_gated_delta_rule :475-539 transcription). Per
// value-head one block walks all tokens in order, state S[hd,hd] held fp32 IN REGISTERS per column
// owner (thread i owns column i; the j-walk is compile-time unrolled). The caller must supply a
// ZEROED-free state buffer -- the kernel zeroes its own [vh,hd,hd] region before the token loop.
// Gates per (t, head): beta=sigmoid(b), decay=-exp(A_log)*softplus(a+dt_bias) (>20 linear branch);
// q/k L2-norm eps inside rsqrt guard, q scaled hd^-0.5. Recurrence per token, EXACTLY hf order:
// S*=eg -> kv_mem=S^T k_hat -> S += outer(k_hat, beta*(v-kv_mem)) -> o=S^T q_scaled. bf16 I/O
// domain, fp32 accumulate throughout (ticket R dtype contract / config mamba_ssm_dtype=float32).
void gdn_delta_scan(const __nv_bfloat16* conved, const __nv_bfloat16* a_logits, const __nv_bfloat16* b_logits,
                    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias, float* state,
                    __nv_bfloat16* o_core, int k_heads, int v_heads, int head_dim, int rows, float eps,
                    cudaStream_t stream);

// RMSNormGated tail (hf :194-210 semantics, BARE non-zero-centered weight): per (token, v-head)
// o=head slice, var fp32, y = bf16-domain chain norm(o,w) * silu_f32(z) stored bf16 into
// gated_out=[rows, vh*hd]. Grid (rows, vh), strided dims within one block; no cross-thread sync.
void gdn_norm_gated(const __nv_bfloat16* o_core, const __nv_bfloat16* norm_w, const __nv_bfloat16* z,
                    __nv_bfloat16* gated_out, int v_heads, int head_dim, int rows, float eps, cudaStream_t stream);

}
