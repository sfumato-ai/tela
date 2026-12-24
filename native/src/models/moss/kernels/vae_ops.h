#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

// FLUX.2 VAE decode leg · fp32 elementwise / norm / conv kernels.
// Numeric ground truth (three-source cross-check): the reference MOSS pipeline source :431-438
// (denorm+shuffle + clamp + postprocess line order), HF diffusers raw sources (Upsample2D nearest x2 -> conv3x3
// pad1; ResnetBlock2D GroupNorm(32 groups, eps=1e-6)+SiLU chain; UpDecoderBlock2D resnets-before-
// upsamplers), and unispace autoencoder_flux2.py component transcription. Everything stays fp32
// (the released config carries force_upcast=true and the reference pipeline pins vae_dtype=float32);
// every torch-mirrored op rounds once in fp32, matching torch's fp32 tensors op-for-op.
// Internal decoder layout is NCHW throughout (matches the torch reference graph; GN stats read
// channel-contiguous planes).
namespace tela::models::moss::vae_ops {

// ---- Latent frontend (:431-436) ---------------------------------------------------------------

// BatchNorm denorm on the packed latent followed by the patch shuffle, both mirrored op-by-op:
//   z = z * sqrt(running_var + eps) + running_mean        (:434, two fp32 ops, one rounding each)
//   out[b,c2,y',x'] gathers from the packed plane per    (:436 reshape(c//4,2,2,h,w)
//     .permute(0,1,4,2,5,3).reshape(b,c//4,2h,2w)):
//       c = c2*4 + (y'%2)*2 + (x'%2),  y = y'/2,  x = x'/2
// Inputs/outputs are single-sample CHW fp32: z_packed [c_packed, h, w] -> out [c_packed/4, 2h, 2w].
void denorm_shuffle_f32(float* out, const float* z_packed, const float* bn_mean, const float* bn_var, float bn_eps,
                        int c_packed, int h, int w, cudaStream_t stream);

// clamp(-1,1) then the PIL uint8 path: (v*0.5+0.5).clamp(0,1)*255 rounded (.round() semantics)
// to uint8 (:437-438 via VaeImageProcessor.denormalize + numpy_to_pil `(images*255).round()`).
// Reads interleaved RGB planar-agnostic HWC source [h*w*3] fp32 already clamped upstream or not
// (defensive clamp here), writes HWC uint8. Elementwise.
void clamp_scale_u8(std::uint8_t* rgb, const float* nhwc_f32, std::size_t count, cudaStream_t stream);

// ---- GroupNorm --------------------------------------------------------------------------------

// Two-stage NCHW GroupNorm over one sample: channels split into `groups` equal chunks of
// c_per_g channels each; stats reduce over (channels-in-group) x hw elements in fp32.
// apply may fuse SiLU (resnet blocks) or stay linear (attention pre-norm). weight/bias are
// affine parameters of length channels (may be null for affine=false -- unused in this family).
// Shared chunk geometry: partial reductions split the pixel axis into chunks of this length.
// Host and kernels must agree -- it is the single source of truth for workspace sizing.
inline constexpr int k_group_norm_chunk = 1 << 16;
inline long group_norm_chunk_count(int hw) noexcept {
  return (static_cast<long>(hw > 0 ? hw : 1) + k_group_norm_chunk - 1) / k_group_norm_chunk;
}

std::size_t group_norm_stats_workspace_bytes(int hw, int groups) noexcept;
void bias_add_plane_nchw(float* io, const float* bias, long plane_elems, int cout, cudaStream_t stream);
void group_norm_partial_f32(float* partial_sumsq, float* partial_sum, void* workspace, const float* x, int hw,
                            int c_per_g, int groups, int chunk, cudaStream_t stream);
void group_norm_combine_f32(float* stats_mean_rstd, const float* partial_sumsq, const float* partial_sum, int hw,
                            int c_per_g, int groups, float eps, cudaStream_t stream);
void group_norm_apply_f32(float* out, const float* x, const float* stats_mean_rstd, const float* weight,
                          const float* bias, int hw, int c_per_g, int groups, bool silu, cudaStream_t stream);

// The host assembler (vae.cpp run_gn) sequences partial/combine/apply directly with a shared
// workspace; eps folds inside combine (rstd = rsqrt(var + eps)).

// ---- Convolutions ------------------------------------------------------------------------------

// conv3x3 rides the proven im2col + cuBLAS SGEMM route (see progress-notes S3 decision register):
// the gather kernel below materializes one row-band of the im2col matrix, and the host assembler
// pairs it with a dense_gemm(CUDA_R_32F) call. Column order inside each row is [i][ky][kx]
// (channel-major flatten, matching the loader-side weight pack w[o][i*9+ky*3+kx]).
//
// Padding 1 / stride 1 semantics: the pre-interpolate coordinate for offset (ky,kx) of output
// pixel (y,x) is (sy,sx) = (y+ky-1, x+kx-1). Plain mode: read x[sy][sx] when 0<=sy<h_in and
// 0<=sx<w_in, else zero. Nearest mode: the bounds test runs on the INTERMEDIATE (upsampled)
// extent -- when 0<=sy<2*h_in and 0<=sx<2*w_in read x[sy>>1][sx>>1], else zero -- reproducing
// interpolate-then-conv with its all-zero pad ring exactly.
// Rows [y0,y1) of the OUTPUT band are gathered into col[(y-y0)*w_in + x][ 9*cin ]; halos of the
// band edges are re-gathered per band (overlap recomputation mirrors independent tile decode).
void im2col_band_f32(float* col, const float* x, int h_in, int w_in, int cin, int y0, int y1, bool nearest_up_2x_out,
                     cudaStream_t stream);

// Scatter one contiguous GEMM strip [band_px][cout] (row-major) back into an NCHW plane whose
// band rows start at output row `dst_row0`: plane[o*plane_stride + (dst_row0+y)*w_out + x] =
// strip[(y*w_out+x)*cout + o]. Used by the banded conv3x3 assembly.
void scatter_strip_f32(float* plane_nchw, const float* strip, int w_out, int plane_stride, int dst_row0, int band_px,
                       int cout, cudaStream_t stream);

// Per-row bias broadcast add: y[r,c] += bias[c] over a contiguous row-major [rows,cols] matrix
// (the post-gemm bias leg for linear projections; torch Conv2d/Linear materialize bias as its
// own op, so a separate fp32 rounding here matches that structure).
void bias_add_rowwise_f32(float* y, const float* bias, long rows, int cols, cudaStream_t stream);

// 1x1 conv with bias, channel-direction mixing on an NCHW plane: out[o,p] = b[o] + sum_i w[o,i]*x[i,p].
// Weight stays OIHW ([cout][cin], k=1). Used for post_quant_conv (32->32).
struct Conv1x1W {
  const float* w;  // [cout][cin]
  const float* b;  // [cout]
};
void conv1x1_f32(float* out, const float* x, const Conv1x1W& w, int pixels, int cin, int cout, cudaStream_t stream);

// ---- Attention helpers (mid block, single head d = channels) -----------------------------------

// Row-wise softmax with the SDPA prescale applied first: per row of S [rows, cols],
// s' = s * scale; m = max(s'); p = exp(s'-m)/sum(exp(s'-m)). Mirrors torch.nn.functional.scaled_dot_product_attention
// math-backend numerics closely enough for fp32 single-head attention (disclosed under J4).
void row_softmax_scaled_f32(float* s, int rows, int cols, float scale, cudaStream_t stream);

// Blocked NCHW -> [pixels, channels] row-major transpose (and its inverse via swap roles), shared
// memory tile standard. Used around the mid-attention linear projections only.
void transpose_nchw_to_pxc_f32(float* out_pxc, const float* x_nchw, int pixels, int channels, cudaStream_t stream);
void transpose_pxc_to_nchw_f32(float* out_nchw, const float* x_pxc, int pixels, int channels, cudaStream_t stream);

// Residual add out[i] += delta[i] elementwise fp32 (attn to_out leg merges into the residual stream).
void add_f32_inplace(float* io, const float* delta, std::size_t count, cudaStream_t stream);

}