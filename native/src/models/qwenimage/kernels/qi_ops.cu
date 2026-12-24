#include "models/qwenimage/kernels/qi_ops.h"

#include "core/check.h"

#include <algorithm>
#include <cstddef>

namespace tela::models::qwenimage::qi_ops {
namespace {

constexpr int k_block_threads = 256;

inline std::size_t blocks_for(std::size_t total) noexcept {
  return (total + k_block_threads - 1) / k_block_threads;
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

__global__ void denorm_hwc_kernel(const float* __restrict__ src, const float* __restrict__ mean,
                                  const float* __restrict__ std_dev, __nv_bfloat16* __restrict__ dst, int hw,
                                  int z_dim) {
  const std::size_t total = std::size_t(hw) * z_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % z_dim);
  const std::size_t pix = idx / z_dim; // y*w + x
  const float v = src[std::size_t(c) * hw + pix];
  dst[idx] = __float2bfloat16_rn(v * std_dev[c] + mean[c]);
}

__global__ void add_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ a,
                                const __nv_bfloat16* __restrict__ b, std::size_t n) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    dst[i] = __float2bfloat16_rn(bf16_to_f32(a[i]) + bf16_to_f32(b[i]));
  }
}

__global__ void head_chw_kernel(float* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int hw, int channels) {
  const std::size_t total = std::size_t(hw) * channels;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx / hw);       // destination plane
  const std::size_t pix = idx % hw;  // y*w + x
  dst[idx] = bf16_to_f32(src[pix * channels + c]);
}

} // namespace

void denorm_hwc(const float* z_chw, const float* mean, const float* std_dev, __nv_bfloat16* dst_hwc, int h, int w,
                int z_dim, cudaStream_t stream) {
  TELA_CHECK(z_chw != nullptr && mean != nullptr && std_dev != nullptr && dst_hwc != nullptr, "qi_denorm_hwc: null ptr");
  TELA_CHECK(h > 0 && w > 0 && z_dim > 0, "qi_denorm_hwc: invalid dims");
  const int hw = h * w;
  const std::size_t total = std::size_t(hw) * z_dim;
  denorm_hwc_kernel<<<blocks_for(total), k_block_threads, 0, stream>>>(z_chw, mean, std_dev, dst_hwc, hw, z_dim);
  CUDA_CHECK(cudaGetLastError());
}

void add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* a, const __nv_bfloat16* b, std::size_t n,
              cudaStream_t stream) {
  TELA_CHECK(dst != nullptr && a != nullptr && b != nullptr, "qi_add_bf16: null ptr");
  TELA_CHECK(n > 0, "qi_add_bf16: empty");
  const std::size_t grid = std::min<std::size_t>(blocks_for(n), 4096);
  add_bf16_kernel<<<grid, k_block_threads, 0, stream>>>(dst, a, b, n);
  CUDA_CHECK(cudaGetLastError());
}

void head_chw(float* dst_chw, const __nv_bfloat16* src_hwc, int h, int w, int channels, cudaStream_t stream) {
  TELA_CHECK(dst_chw != nullptr && src_hwc != nullptr, "qi_head_chw: null ptr");
  TELA_CHECK(h > 0 && w > 0 && channels > 0, "qi_head_chw: invalid dims");
  const int hw = h * w;
  const std::size_t total = std::size_t(hw) * channels;
  head_chw_kernel<<<blocks_for(total), k_block_threads, 0, stream>>>(dst_chw, src_hwc, hw, channels);
  CUDA_CHECK(cudaGetLastError());
}

// ============================================================================================
// DiT glue kernels -- implementation. Rounding boundaries mirror the reference tensor
// materializations one-for-one (line refs into transformer_qwenimage21.py at each site below).
// Carrier contract: bf16 activations, fp32 opmath, rnd() at every written tensor.
// Determinism note: every reduction uses fixed-order loops so repeated runs are bit-identical.
// ============================================================================================
namespace {

__device__ __forceinline__ __nv_bfloat16 rnd(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float bf(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

// ---- layout conversions -------------------------------------------------------------------------
// Token order r*w + c matches the joint-slot fill (`joint[:, image_pad_mask] = hidden_states`,
// transformer :932) and the proj_out tail slice (`noise_pred[:, -T:]`, pipeline :798).
__global__ void chw_to_tokens_kernel(__nv_bfloat16* __restrict__ dst, const float* __restrict__ z, int hw,
                                     int z_dim) {
  const std::size_t total = std::size_t(hw) * z_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx % z_dim);
  const std::size_t tok = idx / z_dim;
  dst[idx] = rnd(z[std::size_t(ch) * hw + tok]);
}

__global__ void tokens_to_chw_kernel(float* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int hw,
                                     int c_dim) {
  const std::size_t total = std::size_t(hw) * c_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx / hw);      // destination plane
  const std::size_t tok = idx % hw;  // r*w + c
  dst[idx] = bf(src[tok * c_dim + ch]);  // upstream value already sits on the bf16 grid
}

// ---- ZeroCenterRMSNorm (txt_in.text_norm; transformer :170-185) ----------------------------------
// Block per row: fp32 squares -> rrms -> x*rrms fp32 -> round -> *(weight+1), the last multiply a
// torch bf16 binary op with its own rounding (:183-185).
__global__ void zero_center_rmsnorm_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ io,
                                           const __nv_bfloat16* __restrict__ w, int dim, float eps) {
  const __nv_bfloat16* __restrict__ row = io + std::size_t(blockIdx.x) * dim;
  __nv_bfloat16* __restrict__ out = dst + std::size_t(blockIdx.x) * dim;
  float q = 0.f;
  for (int j = threadIdx.x; j < dim; j += blockDim.x) {
    const float x = bf(row[j]);
    q += x * x;
  }
  q = warp_sum(q);
  __shared__ float sh_part[k_block_threads / 32];
  __shared__ float sh_rrms;
  const int wid = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) sh_part[wid] = q;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.f;
    for (int i = 0; i < k_block_threads / 32; ++i) tot += sh_part[i];
    sh_rrms = rsqrtf(tot / float(dim) + eps);
  }
  __syncthreads();
  const float rrms = sh_rrms;
  for (int j = threadIdx.x; j < dim; j += blockDim.x) {
    const float scaled = bf(rnd(bf(row[j]) * rrms));
    out[j] = rnd(scaled * (1.0f + bf(w[j])));
  }
}

// ---- LayerNorm (affine-free) family ---------------------------------------------------------------
// img_norm1/img_norm2/norm_out.norm are nn.LayerNorm(eps) over bf16 rows: fp32 mean/var (biased),
// fp32 normalize, one rounding at materialization. The adaLN scale then applies as two chained
// torch bf16 ops (_modulate :607-616): op1 = bf16(1+s) tensor, op2 = bf16(xn * op1).
struct RowStats {
  float mean, rstd;
};

__device__ RowStats ln_stats(const __nv_bfloat16* h_row, int dim, float eps) {
  float s = 0.f, q = 0.f;
  for (int j = threadIdx.x; j < dim; j += blockDim.x) {
    const float x = bf(h_row[j]);
    s += x;
    q += x * x;
  }
  s = warp_sum(s);
  q = warp_sum(q);
  __shared__ float sh_s[k_block_threads / 32], sh_q[k_block_threads / 32];
  __shared__ float sh_mean, sh_rstd;
  const int wid = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) { sh_s[wid] = s; sh_q[wid] = q; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float ts = 0.f, tq = 0.f;
    for (int i = 0; i < k_block_threads / 32; ++i) { ts += sh_s[i]; tq += sh_q[i]; }
    const float mean = ts / float(dim);
    sh_mean = mean;
    sh_rstd = rsqrtf(tq / float(dim) - mean * mean + eps);
  }
  __syncthreads();
  return {sh_mean, sh_rstd};
}

// modulation rows are [scale_a | gate_a | scale_f | gate_f], each dim wide; the causal_condition
// selector puts text tokens (r < text_rows) on row 1 (t==0) and target tokens on row 0 (:947 cat
// order real-then-zero; selection semantics :238-256 where-mask).
__global__ void ln_modulate_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ h,
                                   const __nv_bfloat16* __restrict__ mod, int dim, int quarter, int text_rows,
                                   float eps) {
  const int r = blockIdx.x;
  const __nv_bfloat16* h_row = h + std::size_t(r) * dim;
  const RowStats st = ln_stats(h_row, dim, eps);
  const int sel = r < text_rows ? 1 : 0;
  const __nv_bfloat16* scale = mod + std::size_t(sel) * (4 * std::size_t(dim)) + std::size_t(quarter) * dim;
  __nv_bfloat16* out = dst + std::size_t(r) * dim;
  for (int j = threadIdx.x; j < dim; j += blockDim.x) {
    const float xn = bf(rnd((bf(h_row[j]) - st.mean) * st.rstd));
    const float a = bf(rnd(1.0f + bf(scale[j])));
    out[j] = rnd(xn * a);
  }
}

__global__ void ln_scale_only_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ h,
                                     const __nv_bfloat16* __restrict__ scale, int dim, float eps) {
  const int r = blockIdx.x;
  const __nv_bfloat16* h_row = h + std::size_t(r) * dim;
  const RowStats st = ln_stats(h_row, dim, eps);
  __nv_bfloat16* out = dst + std::size_t(r) * dim;
  for (int j = threadIdx.x; j < dim; j += blockDim.x) {
    const float xn = bf(rnd((bf(h_row[j]) - st.mean) * st.rstd));
    const float a = bf(rnd(1.0f + bf(scale[j])));
    out[j] = rnd(xn * a);
  }
}

// ---- gated residual (:640/:645 h = h + gate.tanh() * y) -------------------------------------------
// Three torch bf16 materializations per element: tanh(g), product, sum. Per-row in-place is safe:
// each thread's loads precede its own stores and threads own disjoint columns.
__global__ void gated_residual_kernel(__nv_bfloat16* __restrict__ h_io, const __nv_bfloat16* __restrict__ y,
                                      const __nv_bfloat16* __restrict__ mod, int dim, int gate_quarter,
                                      int text_rows) {
  const int r = blockIdx.x;
  const int sel = r < text_rows ? 1 : 0;
  const __nv_bfloat16* g = mod + std::size_t(sel) * (4 * std::size_t(dim)) + std::size_t(gate_quarter) * dim;
  __nv_bfloat16* h_row = h_io + std::size_t(r) * dim;
  const __nv_bfloat16* y_row = y + std::size_t(r) * dim;
  for (int j = threadIdx.x; j < dim; j += blockDim.x) {
    const float t1 = bf(rnd(tanhf(bf(g[j]))));
    const float t2 = bf(rnd(t1 * bf(y_row[j])));
    h_row[j] = rnd(bf(h_row[j]) + t2);
  }
}

// ---- SwiGLU over fused gate_up output (:211 silu(gate)*proj, both halves materialized bf16) ------
// Empirically verified layout contract lands here: raw[0:F] == gate branch, raw[F:2F] == proj branch.
__global__ void swiglu_flat_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ raw,
                                   std::size_t total, int ffn) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  const std::size_t F = std::size_t(ffn);
  for (std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const std::size_t r = idx / F;
    const std::size_t j = idx % F;
    const std::size_t base = r * (2 * F);
    const float gx = bf(raw[base + j]);                  // gate half first (verified order)
    const float act = bf(rnd(gx / (1.0f + expf(-gx))));  // SiLU materializes before the product
    dst[idx] = rnd(act * bf(raw[base + F + j]));
  }
}

// ---- elementwise activations -----------------------------------------------------------------------
__global__ void silu_inplace_kernel(__nv_bfloat16* io, std::size_t n) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float x = bf(io[i]);
    io[i] = rnd(x / (1.0f + expf(-x)));
  }
}

// GELU(approximate='tanh') for txt_in.act (:199).
__global__ void gelu_tanh_inplace_kernel(__nv_bfloat16* io, std::size_t n) {
  constexpr float k_c = 0.7978845608028654f;  // sqrt(2/pi)
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float x = bf(io[i]);
    const float inner = k_c * (x + 0.044715f * x * x * x);
    io[i] = rnd(0.5f * x * (1.0f + tanhf(inner)));
  }
}

// ---- head-wise RMSNorm pre-RoPE (diffusers normalization.py RMSNorm; eps passed by caller) --------
// One warp per head window of head_dim=128 (4 elements per lane). Order per normalization.py:
// fp32 variance -> x*rsqrt(var+eps) in fp32 -> cast to input dtype -> multiply by weight (bf16 op).
__global__ void rmsnorm_windows_kernel(__nv_bfloat16* __restrict__ io, const __nv_bfloat16* __restrict__ w,
                                       int windows) {
  const int wid_g = blockIdx.x * (k_block_threads / 32) + (threadIdx.x >> 5);
  if (wid_g >= windows) return;
  const int lane = threadIdx.x & 31;
  __nv_bfloat16* row = io + std::size_t(wid_g) * 128;
  float vals[4];
  float partial = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    vals[k] = bf(row[lane * 4 + k]);
    partial += vals[k] * vals[k];
  }
  const float rrms = rsqrtf(warp_sum(partial) / 128.0f);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int off = lane * 4 + k;
    const float scaled = bf(rnd(vals[k] * rrms));
    row[off] = rnd(scaled * bf(w[off]));
  }
}

// ---- interleaved rotary (apply_rotary_emb_qwen use_real=False complex path, transformer :129-133) -
// Pair p of a head window rotates elements (2p, 2p+1) against angles[row][p]=(cos,sin) built
// host-side. fp32 math, one rounding at write-back (.type_as(x)). FMA-contracted vs torch's complex
// mul differ only at ULP level -- registered deviation; stability is the governing criterion.
__global__ void rope_flat_kernel(__nv_bfloat16* __restrict__ qk_io, const float2* __restrict__ angles,
                                 long long row_stride, int heads, int pairs, int rows) {
  const std::size_t total = std::size_t(rows) * std::size_t(heads) * std::size_t(pairs);
  const std::size_t units = std::size_t(heads) * std::size_t(pairs);
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t u = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; u < total; u += stride) {
    const std::size_t row = u / units;
    const std::size_t rem = u % units;
    const int head = int(rem / std::size_t(pairs));
    const int p = int(rem % std::size_t(pairs));
    __nv_bfloat16* base = qk_io + row * std::size_t(row_stride) + std::size_t(head) * (2 * std::size_t(pairs));
    const float2 cs = angles[row * std::size_t(pairs) + p];
    const float a = bf(base[2 * p]);
    const float b = bf(base[2 * p + 1]);
    base[2 * p] = rnd(a * cs.x - b * cs.y);
    base[2 * p + 1] = rnd(a * cs.y + b * cs.x);
  }
}

// ---- dequant staging bridge + euler update ------------------------------------------------------------
__global__ void convert_f32_to_bf16_kernel(__nv_bfloat16* __restrict__ dst, const float* __restrict__ src,
                                           std::size_t n) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
    dst[i] = rnd(src[i]);
}

// Euler step (scheduler :519 prev_sample = sample + dt*model_output, terminal cast to model dtype):
// state rides f32 but every step result lands on the bf16 grid exactly once.
__global__ void euler_update_kernel(float* __restrict__ x_io, const __nv_bfloat16* __restrict__ v, float dt,
                                    std::size_t n) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
    x_io[i] = bf(rnd(bf(x_io[i]) + dt * bf(v[i])));
}

} // namespace

void chw_to_tokens_bf16(__nv_bfloat16* dst_tok, const float* z_chw, int h, int w, int z_dim, cudaStream_t stream) {
  TELA_CHECK(dst_tok != nullptr && z_chw != nullptr, "qi_chw_to_tokens: null ptr");
  TELA_CHECK(h > 0 && w > 0 && z_dim > 0, "qi_chw_to_tokens: invalid dims");
  const std::size_t total = std::size_t(h) * w * z_dim;
  chw_to_tokens_kernel<<<blocks_for(total), k_block_threads, 0, stream>>>(dst_tok, z_chw, h * w, z_dim);
  CUDA_CHECK(cudaGetLastError());
}

void tokens_to_chw_f32(float* dst_chw, const __nv_bfloat16* v_tok, int h, int w, int c_dim, cudaStream_t stream) {
  TELA_CHECK(dst_chw != nullptr && v_tok != nullptr, "qi_tokens_to_chw: null ptr");
  TELA_CHECK(h > 0 && w > 0 && c_dim > 0, "qi_tokens_to_chw: invalid dims");
  const std::size_t total = std::size_t(h) * w * c_dim;
  tokens_to_chw_kernel<<<blocks_for(total), k_block_threads, 0, stream>>>(dst_chw, v_tok, h * w, c_dim);
  CUDA_CHECK(cudaGetLastError());
}

void zero_center_rmsnorm_bf16(__nv_bfloat16* dst, const __nv_bfloat16* io, const __nv_bfloat16* w, int rows,
                              int dim, float eps, cudaStream_t stream) {
  TELA_CHECK(dst != nullptr && io != nullptr && w != nullptr && dst != io, "qi_zcrms: alias/null");
  TELA_CHECK(rows > 0 && dim > 0 && eps >= 0.f, "qi_zcrms: invalid args");
  zero_center_rmsnorm_kernel<<<rows, k_block_threads, 0, stream>>>(dst, io, w, dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void ln_modulate_bf16(__nv_bfloat16* dst, const __nv_bfloat16* h, const __nv_bfloat16* mod, int rows, int dim,
                      int quarter, int text_rows, float eps, cudaStream_t stream) {
  TELA_CHECK(dst != nullptr && h != nullptr && mod != nullptr && dst != h, "qi_ln_modulate: alias/null");
  TELA_CHECK(rows > 0 && dim > 0 && quarter >= 0 && quarter < 4 && text_rows >= 0 && text_rows <= rows,
             "qi_ln_modulate: invalid args");
  ln_modulate_kernel<<<rows, k_block_threads, 0, stream>>>(dst, h, mod, dim, quarter, text_rows, eps);
  CUDA_CHECK(cudaGetLastError());
}

void ln_scale_only_bf16(__nv_bfloat16* dst, const __nv_bfloat16* h, const __nv_bfloat16* scale, int rows, int dim,
                        float eps, cudaStream_t stream) {
  TELA_CHECK(dst != nullptr && h != nullptr && scale != nullptr && dst != h, "qi_ln_scale: alias/null");
  TELA_CHECK(rows > 0 && dim > 0, "qi_ln_scale: invalid args");
  ln_scale_only_kernel<<<rows, k_block_threads, 0, stream>>>(dst, h, scale, dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void gated_residual_tanh_bf16(__nv_bfloat16* h_io, const __nv_bfloat16* y, const __nv_bfloat16* mod, int rows,
                              int dim, int gate_quarter, int text_rows, cudaStream_t stream) {
  TELA_CHECK(h_io != nullptr && y != nullptr && mod != nullptr, "qi_gated_res: null ptr");
  TELA_CHECK(rows > 0 && dim > 0 && gate_quarter >= 0 && gate_quarter < 4 && text_rows >= 0 && text_rows <= rows,
             "qi_gated_res: invalid args");
  gated_residual_kernel<<<rows, k_block_threads, 0, stream>>>(h_io, y, mod, dim, gate_quarter, text_rows);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_gate_mul_bf16(__nv_bfloat16* dst, const __nv_bfloat16* raw, int rows, int ffn, cudaStream_t stream) {
  TELA_CHECK(dst != nullptr && raw != nullptr, "qi_swiglu: null ptr");
  TELA_CHECK(rows > 0 && ffn > 0, "qi_swiglu: invalid dims");
  const std::size_t total = std::size_t(rows) * std::size_t(ffn);
  const std::size_t grid = std::min<std::size_t>(blocks_for(total), 8192);
  swiglu_flat_kernel<<<grid, k_block_threads, 0, stream>>>(dst, raw, total, ffn);
  CUDA_CHECK(cudaGetLastError());
}

void silu_bf16_inplace(__nv_bfloat16* io, std::size_t n, cudaStream_t stream) {
  TELA_CHECK(io != nullptr && n > 0, "qi_silu: null/empty");
  const std::size_t grid = std::min<std::size_t>(blocks_for(n), 8192);
  silu_inplace_kernel<<<grid, k_block_threads, 0, stream>>>(io, n);
  CUDA_CHECK(cudaGetLastError());
}

void gelu_tanh_bf16_inplace(__nv_bfloat16* io, std::size_t n, cudaStream_t stream) {
  TELA_CHECK(io != nullptr && n > 0, "qi_gelu: null/empty");
  const std::size_t grid = std::min<std::size_t>(blocks_for(n), 8192);
  gelu_tanh_inplace_kernel<<<grid, k_block_threads, 0, stream>>>(io, n);
  CUDA_CHECK(cudaGetLastError());
}

void qk_head_norm_bf16(__nv_bfloat16* q_io, __nv_bfloat16* k_io, const __nv_bfloat16* qw, const __nv_bfloat16* kw,
                       int rows, int heads, float eps, cudaStream_t stream) {
  TELA_CHECK(q_io != nullptr && k_io != nullptr && qw != nullptr && kw != nullptr, "qi_qknorm: null ptr");
  TELA_CHECK(rows > 0 && heads > 0, "qi_qknorm: invalid dims");
  const int windows = rows * heads;
  const std::size_t grid = (std::size_t(windows) + (k_block_threads / 32) - 1) / (k_block_threads / 32);
  rmsnorm_windows_kernel<<<grid, k_block_threads, 0, stream>>>(q_io, qw, windows);
  rmsnorm_windows_kernel<<<grid, k_block_threads, 0, stream>>>(k_io, kw, windows);
  CUDA_CHECK(cudaGetLastError());
}

void rope_interleaved_bf16(__nv_bfloat16* qk_io, const float2* angles, int rows, int row_stride, int heads,
                           int pairs, cudaStream_t stream) {
  TELA_CHECK(qk_io != nullptr && angles != nullptr, "qi_rope: null ptr");
  TELA_CHECK(rows > 0 && row_stride > 0 && heads > 0 && pairs > 0, "qi_rope: invalid dims");
  const std::size_t total = std::size_t(rows) * std::size_t(heads) * std::size_t(pairs);
  const std::size_t grid = std::min<std::size_t>(blocks_for(total), 8192);
  rope_flat_kernel<<<grid, k_block_threads, 0, stream>>>(qk_io, angles, row_stride, heads, pairs, rows);
  CUDA_CHECK(cudaGetLastError());
}

void convert_f32_to_bf16(__nv_bfloat16* dst, const float* src, std::size_t n, cudaStream_t stream) {
  TELA_CHECK(dst != nullptr && src != nullptr && n > 0, "qi_cvt: null/empty");
  const std::size_t grid = std::min<std::size_t>(blocks_for(n), 8192);
  convert_f32_to_bf16_kernel<<<grid, k_block_threads, 0, stream>>>(dst, src, n);
  CUDA_CHECK(cudaGetLastError());
}

void euler_update_bf16_round(float* x_io, const __nv_bfloat16* v, float dt, std::size_t n, cudaStream_t stream) {
  TELA_CHECK(x_io != nullptr && v != nullptr && n > 0, "qi_euler: null/empty");
  const std::size_t grid = std::min<std::size_t>(blocks_for(n), 8192);
  euler_update_kernel<<<grid, k_block_threads, 0, stream>>>(x_io, v, dt, n);
  CUDA_CHECK(cudaGetLastError());
}

} // namespace tela::models::qwenimage::qi_ops

