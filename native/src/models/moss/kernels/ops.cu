#include "models/moss/kernels/ops.h"

#include "kernels/common/philox.cuh"

#include <cuda_runtime.h>

namespace tela::models::moss::ops {
namespace {

constexpr float k_eps = 1e-6f;  // _RMSNorm eps (pipeline :62)

__device__ __forceinline__ float bf(const __nv_bfloat16 v) noexcept { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 fb(float v) noexcept { return __float2bfloat16(v); }

// Block-wide sum reduction (blockDim.x multiple of 32, <= 1024). Every thread must receive
// the FULL sum: warp0 keeps the lane-0-only property of shfl_down, so the second stage is a
// uniform serial read of the per-warp partials (nw <= 32 entries) instead of another shuffle
// tree that would silently hand partial sums to every non-leader thread. Callers must
// __syncthreads() between successive block_sum invocations sharing the same smem window.
__device__ float block_sum(float v, float* smem) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  const int nw = (int)(blockDim.x + 31) >> 5;
  float tot = 0.0f;
  for (int i = 0; i < nw; ++i) tot += smem[i];
  return tot;
}

__global__ void k_rms_modulate(__nv_bfloat16* __restrict__ out, const float* __restrict__ x,
                               const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ scale,
                               const __nv_bfloat16* __restrict__ shift, int cols, bool round_pre_mod) {
  extern __shared__ float smem[];
  const int r = blockIdx.x;
  const float* xr = x + std::size_t(r) * cols;
  __nv_bfloat16* orow = out + std::size_t(r) * cols;
  float acc = 0.0f;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) acc += xr[j] * xr[j];
  const float total = block_sum(acc, smem);
  const float inv = rsqrtf(total / float(cols) + k_eps);
  __syncthreads();
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    float base;
    if (round_pre_mod) {
      // Block-0-only torch path: y rounded to bf16 BEFORE the weight multiply (:63), then that
      // product materializes as bf16 again before the fp32-promoted modulation chain.
      const float y = bf(fb(xr[j] * inv));
      base = bf(fb(y * bf(w[j])));
    } else {
      base = xr[j] * inv * bf(w[j]);
    }
    const float s1 = bf(fb(1.0f + bf(scale[j])));  // (1+scale) materializes bf16 in torch
    const float m = base * s1;                     // fp32 promotion region
    orow[j] = fb(m + bf(shift[j]));
  }
}

__global__ void k_qk_norm_headed(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ qw, const __nv_bfloat16* __restrict__ kw,
                                 int heads, int hd) {
  extern __shared__ float smem[];
  const int g = blockIdx.x;          // one CTA per (row, head) group
  const int row = g / heads;
  const int head = g % heads;
  const int off = row * heads * hd + head * hd;
  float sq_q = 0.0f, sq_k = 0.0f;
  for (int j = threadIdx.x; j < hd; j += blockDim.x) {
    const float a = bf(q[off + j]);
    const float b = bf(k[off + j]);
    sq_q += a * a;
    sq_k += b * b;
  }
  __syncthreads();
  const float tot_q = block_sum(sq_q, smem);
  __syncthreads();
  const float tot_k = block_sum(sq_k, smem);
  const float inv_q = rsqrtf(tot_q / float(hd) + k_eps);
  const float inv_k = rsqrtf(tot_k / float(hd) + k_eps);
  __syncthreads();
  for (int j = threadIdx.x; j < hd; j += blockDim.x) {
    // Norm contract (:63): normalized value rounds to the input dtype first, then multiplies
    // by the bf16 weight with one final rounding.
    q[off + j] = fb(bf(fb(bf(q[off + j]) * inv_q)) * bf(qw[j]));
    k[off + j] = fb(bf(fb(bf(k[off + j]) * inv_k)) * bf(kw[j]));
  }
}

__global__ void k_rope_apply_half_split(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ table, std::size_t total, int heads,
                                        int hd) {
  const int half = hd >> 1;
  const std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = int(idx / (heads * half));
  const int rem = int(idx % (heads * half));
  const int head = rem / half;
  const int j = rem % half;
  const float s = bf(table[std::size_t(row) * hd + j]);
  const float c = bf(table[std::size_t(row) * hd + half + j]);
  const int off = row * heads * hd + head * hd;
  for (int buf = 0; buf < 2; ++buf) {
    __nv_bfloat16* t = buf == 0 ? q : k;
    const float a = bf(t[off + j]);
    const float b = bf(t[off + j + half]);
    t[off + j] = fb(a * c - b * s);
    t[off + j + half] = fb(b * c + a * s);
  }
}

__global__ void k_situ_gated(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ raw,
                             std::size_t total, int half) {
  const std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = int(idx / half);
  const int j = int(idx % half);
  const __nv_bfloat16 h_raw = raw[std::size_t(r) * 2 * half + j];
  const __nv_bfloat16 g_raw = raw[std::size_t(r) * 2 * half + half + j];
  // _situ (:67) op-by-op: every torch op on bf16 tensors materializes bf16.
  const float g = bf(g_raw);
  const float t1 = bf(tanhf(g / 4.0f));
  const float t2 = bf(1.0f / (1.0f + expf(-g)));
  const float lhs = bf(4.0f * t1);
  const float lhs2 = bf(lhs * t2);
  const float t3 = bf(tanhf(bf(h_raw) / 25.0f));
  const float rhs = bf(25.0f * t3);
  out[idx] = fb(lhs2 * rhs);
}

__global__ void k_gated_residual_add(float* __restrict__ h, const __nv_bfloat16* __restrict__ delta,
                                     const __nv_bfloat16* __restrict__ gate, int cols) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int j = idx % cols;
  h[idx] += bf(fb(bf(delta[idx]) * bf(gate[j])));
}

__global__ void k_final_rmsnorm_round_in(__nv_bfloat16* __restrict__ out, const float* __restrict__ x,
                                         const __nv_bfloat16* __restrict__ w, int cols) {
  extern __shared__ float smem[];
  const int r = blockIdx.x;
  const float* xr = x + std::size_t(r) * cols;
  __nv_bfloat16* orow = out + std::size_t(r) * cols;
  float acc = 0.0f;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    const float v = bf(fb(xr[j]));  // explicit cast-to-weight-dtype before norm (:256)
    acc += v * v;
  }
  const float total = block_sum(acc, smem);
  const float inv = rsqrtf(total / float(cols) + k_eps);
  __syncthreads();
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    orow[j] = fb(bf(fb(bf(fb(xr[j])) * inv)) * bf(w[j]));
  }
}

__global__ void k_head_modulate_bf16(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ xn,
                                     const __nv_bfloat16* __restrict__ scale, const __nv_bfloat16* __restrict__ shift,
                                     int cols) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int j = idx % cols;
  // Exact torch op chain (:257): all-bf16 materializations, no fp32 promotion.
  const float s1 = bf(fb(1.0f + bf(scale[j])));
  const float m = bf(fb(bf(xn[idx]) * s1));
  out[idx] = fb(m + bf(shift[j]));
}

__global__ void k_chw_to_tokens_bf16(__nv_bfloat16* __restrict__ tok, const float* __restrict__ z, int height,
                                     int width, int channels) {
  const int n_tok = height * width;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = idx / channels;
  const int c = idx % channels;
  if (n >= n_tok) return;
  const int spatial = (n / width) * width + (n % width);
  tok[idx] = fb(z[std::size_t(c) * n_tok + spatial]);
}

__global__ void k_tokens_to_chw_f32(float* __restrict__ z, const __nv_bfloat16* __restrict__ tok, int height,
                                    int width, int channels) {
  const int n_tok = height * width;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int n = idx / channels;
  const int c = idx % channels;
  if (n >= n_tok) return;
  const int spatial = (n / width) * width + (n % width);
  z[std::size_t(c) * n_tok + spatial] = bf(tok[idx]);
}

__global__ void k_silu_bf16_inplace(__nv_bfloat16* __restrict__ io, std::size_t count) {
  const std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float x = bf(io[idx]);
  // torch SiLU on bf16: internal fp32 sigmoid, single rounding to bf16 (:204 middle activation).
  io[idx] = fb(x / (1.0f + expf(-x)));
}

__global__ void k_bf16_to_fp32(float* __restrict__ dst, const __nv_bfloat16* __restrict__ src,
                               std::size_t count) {
  const std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  dst[idx] = bf(src[idx]);
}

__global__ void k_rmsnorm_bf16_in(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
                                  const __nv_bfloat16* __restrict__ w, int cols) {
  extern __shared__ float smem[];
  const int r = blockIdx.x;
  const __nv_bfloat16* xr = x + std::size_t(r) * cols;
  __nv_bfloat16* orow = out + std::size_t(r) * cols;
  float acc = 0.0f;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    const float v = bf(xr[j]);
    acc += v * v;
  }
  const float total = block_sum(acc, smem);
  const float inv = rsqrtf(total / float(cols) + k_eps);
  __syncthreads();
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    // :63 contract on a bf16-quantized input: round y first, then multiply by w.
    orow[j] = fb(bf(fb(bf(xr[j]) * inv)) * bf(w[j]));
  }
}

__global__ void k_bf16_add_inplace(__nv_bfloat16* __restrict__ io, const __nv_bfloat16* __restrict__ add,
                                   std::size_t count) {
  const std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  io[idx] = fb(bf(io[idx]) + bf(add[idx]));
}

__device__ __forceinline__ __nv_bfloat16 situ_one(float h_raw, float g_raw) {
  // _situ (:67) op-by-op with explicit bf16 materializations per torch op.
  const float t1 = bf(tanhf(g_raw / 4.0f));
  const float t2 = bf(1.0f / (1.0f + expf(-g_raw)));
  const float lhs = bf(4.0f * t1);
  const float lhs2 = bf(lhs * t2);
  const float t3 = bf(tanhf(h_raw / 25.0f));
  const float rhs = bf(25.0f * t3);
  return fb(lhs2 * rhs);
}

__global__ void k_situ_two_bf16(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ hidden,
                                const __nv_bfloat16* __restrict__ gate, std::size_t count) {
  const std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  out[idx] = situ_one(bf(hidden[idx]), bf(gate[idx]));
}

inline int grid_for(std::size_t n, int block) noexcept {
  return int((n + block - 1) / block);
}

}  // namespace

void rms_modulate(__nv_bfloat16* out, const float* x, const __nv_bfloat16* w, const __nv_bfloat16* scale,
                  const __nv_bfloat16* shift, int rows, int cols, bool round_pre_mod, cudaStream_t stream) {
  constexpr int k_block = 256;
  const std::size_t smem = (k_block / 32) * sizeof(float);
  k_rms_modulate<<<rows, k_block, smem, stream>>>(out, x, w, scale, shift, cols, round_pre_mod);
}

void qk_norm_headed(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* qw, const __nv_bfloat16* kw, int rows,
                    int heads, int head_dim, cudaStream_t stream) {
  constexpr int k_block = 128;
  const std::size_t groups = std::size_t(rows) * heads;
  const std::size_t smem = (k_block / 32) * sizeof(float);
  k_qk_norm_headed<<<grid_for(groups, 1), k_block, smem, stream>>>(q, k, qw, kw, heads, head_dim);
}

void rope_apply_half_split(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* table, int rows, int heads,
                           int head_dim, cudaStream_t stream) {
  constexpr int k_block = 256;
  const std::size_t total = std::size_t(rows) * heads * (head_dim / 2);
  k_rope_apply_half_split<<<grid_for(total, k_block), k_block, 0, stream>>>(q, k, table, total, heads, head_dim);
}

void situ_gated(__nv_bfloat16* out, const __nv_bfloat16* raw, int rows, int half, cudaStream_t stream) {
  constexpr int k_block = 256;
  const std::size_t total = std::size_t(rows) * half;
  k_situ_gated<<<grid_for(total, k_block), k_block, 0, stream>>>(out, raw, total, half);
}

void gated_residual_add(float* h, const __nv_bfloat16* delta, const __nv_bfloat16* gate, int rows, int cols,
                        cudaStream_t stream) {
  constexpr int k_block = 256;
  const std::size_t total = std::size_t(rows) * cols;
  k_gated_residual_add<<<grid_for(total, k_block), k_block, 0, stream>>>(h, delta, gate, cols);
}

void final_rmsnorm_round_in(__nv_bfloat16* out, const float* x, const __nv_bfloat16* w, int rows, int cols,
                            cudaStream_t stream) {
  constexpr int k_block = 256;
  const std::size_t smem = (k_block / 32) * sizeof(float);
  k_final_rmsnorm_round_in<<<rows, k_block, smem, stream>>>(out, x, w, cols);
}

void head_modulate_bf16(__nv_bfloat16* out, const __nv_bfloat16* xn, const __nv_bfloat16* scale,
                        const __nv_bfloat16* shift, int rows, int cols, cudaStream_t stream) {
  constexpr int k_block = 256;
  const std::size_t total = std::size_t(rows) * cols;
  k_head_modulate_bf16<<<grid_for(total, k_block), k_block, 0, stream>>>(out, xn, scale, shift, cols);
}

void chw_to_tokens_bf16(__nv_bfloat16* tok, const float* z_chw, int height, int width, int channels,
                        cudaStream_t stream) {
  constexpr int k_block = 256;
  const std::size_t total = std::size_t(height) * width * channels;
  k_chw_to_tokens_bf16<<<grid_for(total, k_block), k_block, 0, stream>>>(tok, z_chw, height, width, channels);
}

void tokens_to_chw_f32(float* z_chw, const __nv_bfloat16* tok, int height, int width, int channels,
                       cudaStream_t stream) {
  constexpr int k_block = 256;
  const std::size_t total = std::size_t(height) * width * channels;
  k_tokens_to_chw_f32<<<grid_for(total, k_block), k_block, 0, stream>>>(z_chw, tok, height, width, channels);
}

void silu_bf16_inplace(__nv_bfloat16* io, std::size_t count, cudaStream_t stream) {
  constexpr int k_block = 256;
  k_silu_bf16_inplace<<<grid_for(count, k_block), k_block, 0, stream>>>(io, count);
}

void bf16_to_fp32(float* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream) {
  constexpr int k_block = 256;
  k_bf16_to_fp32<<<grid_for(count, k_block), k_block, 0, stream>>>(dst, src, count);
}

void rmsnorm_bf16_in(__nv_bfloat16* out, const __nv_bfloat16* x, const __nv_bfloat16* w, int rows, int cols,
                     cudaStream_t stream) {
  constexpr int k_block = 256;
  const std::size_t smem = (k_block / 32) * sizeof(float);
  k_rmsnorm_bf16_in<<<rows, k_block, smem, stream>>>(out, x, w, cols);
}

void bf16_add_inplace(__nv_bfloat16* io, const __nv_bfloat16* add, std::size_t count, cudaStream_t stream) {
  constexpr int k_block = 256;
  k_bf16_add_inplace<<<grid_for(count, k_block), k_block, 0, stream>>>(io, add, count);
}

void situ_two_bf16(__nv_bfloat16* out, const __nv_bfloat16* hidden, const __nv_bfloat16* gate, std::size_t count,
                   cudaStream_t stream) {
  constexpr int k_block = 256;
  k_situ_two_bf16<<<grid_for(count, k_block), k_block, 0, stream>>>(out, hidden, gate, count);
}

// ---- Sampling-loop elementwise ops ------------------------------------------------------

__global__ void k_euler_step_f32(float* __restrict__ z, const float* __restrict__ v, float delta,
                                 std::size_t count, int round_bf16) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  // HF official step (:526): prev_sample = (sample + dt*v) cast BACK to model dtype -- the reference
  // model output is bf16, so every stored latent sits on the bf16 grid before re-entering the DiT.
  // round_bf16=1 mirrors that per-step requantization; 0 keeps the pure-fp32 integration.
  const float updated = z[idx] + delta * v[idx];
  z[idx] = round_bf16 ? bf(fb(updated)) : updated;
}

__global__ void k_cfg_combine_f32(float* __restrict__ out, const float* __restrict__ pos,
                                  const float* __restrict__ neg, float g, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  // :418 uncond + guidance_scale * (prediction - uncond): one fp32 rounding per torch op.
  const float diff = pos[idx] - neg[idx];
  out[idx] = neg[idx] + g * diff;
}

void euler_step_f32(float* z, const float* v, float delta, std::size_t count, bool round_bf16,
                    cudaStream_t stream) {
  constexpr int k_block = 256;
  k_euler_step_f32<<<grid_for(count, k_block), k_block, 0, stream>>>(z, v, delta, count, round_bf16 ? 1 : 0);
}

void cfg_combine_f32(float* out, const float* pos, const float* neg, float guidance_scale, std::size_t count,
                     cudaStream_t stream) {
  constexpr int k_block = 256;
  k_cfg_combine_f32<<<grid_for(count, k_block), k_block, 0, stream>>>(out, pos, neg, guidance_scale, count);
}

void fill_normal_f32(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream) {
  tela::kernels::fill_normal_philox(out, count, seed, 0ull, stream);
}

}