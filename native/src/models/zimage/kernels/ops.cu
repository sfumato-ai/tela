#include "models/zimage/kernels/ops.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/philox.cuh"
#include "kernels/common/reduce.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace tela::models::zimage::ops {
namespace {

constexpr int k_threads = 256;
constexpr int k_channels = 16;
constexpr int k_patch_cols = k_channels * 4;
constexpr double k_sinusoid_log_period = 9.210340371976184;

__global__ void __launch_bounds__(k_threads)
    patchify_2x2_kernel(const float* __restrict__ z_chw, __nv_bfloat16* __restrict__ tokens, int token_h, int token_w) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t total = std::size_t(token_h) * token_w * std::size_t(k_patch_cols);
  if (idx >= total) return;
  const int col = int(idx % k_patch_cols);
  const std::size_t tok = idx / k_patch_cols;
  const int ty = int(tok / token_w);
  const int tx = int(tok % token_w);
  const int ph = col >> 5;
  const int rem = col & 31;
  const int pw = rem >> 4;
  const int c = rem & 15;
  const int lh = token_h * 2;
  const int lw = token_w * 2;
  const std::size_t plane = std::size_t(lh) * lw;
  tokens[idx] = __float2bfloat16_rn(z_chw[std::size_t(c) * plane + std::size_t(ty * 2 + ph) * lw + (tx * 2 + pw)]);
}

__global__ void __launch_bounds__(k_threads)
    unpatchify_2x2_kernel(const __nv_bfloat16* __restrict__ tokens, float* __restrict__ out_chw, int token_h,
                          int token_w) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t total = std::size_t(token_h) * token_w * std::size_t(k_patch_cols);
  if (idx >= total) return;
  const int col = int(idx % k_patch_cols);
  const int ph = col >> 5;
  const int rem = col & 31;
  const int pw = rem >> 4;
  const int c = rem & 15;
  const int ty = int((idx / k_patch_cols) % token_h);
  const int tx = int((idx / k_patch_cols) / token_h);
  const int px_h = token_h * 2;
  const int px_w = token_w * 2;
  const std::size_t plane = std::size_t(px_h) * px_w;
  const std::size_t src_tok = std::size_t(ty) * token_w + tx;
  out_chw[std::size_t(c) * plane + std::size_t(ty * 2 + ph) * px_w + (tx * 2 + pw)] =
      __bfloat162float(tokens[src_tok * k_patch_cols + col]);
}

__global__ void __launch_bounds__(k_threads)
    rope_urpe_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k, const std::int32_t* __restrict__ coords,
                     const float* __restrict__ freqs, int rows, int heads, int head_dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const int pairs = head_dim >> 1;
  const std::size_t total = std::size_t(rows) * heads * pairs;
  if (idx >= total) return;
  const int p = int(idx % pairs);
  const std::size_t row_head = idx / pairs;
  const int row = int(row_head / heads);
  const int axis = (p < 16) ? 0 : ((p < 40) ? 1 : 2);
  const float angle = float(coords[row * 3 + axis]) * freqs[p];
  float cs, sn;
  sincosf(angle, &sn, &cs);
  const std::size_t base = row_head * std::size_t(head_dim) + std::size_t(p) * 2;
  {
    const float x0 = __bfloat162float(q[base]);
    const float x1 = __bfloat162float(q[base + 1]);
    q[base] = __float2bfloat16_rn(x0 * cs - x1 * sn);
    q[base + 1] = __float2bfloat16_rn(x0 * sn + x1 * cs);
  }
  {
    const float x0 = __bfloat162float(k[base]);
    const float x1 = __bfloat162float(k[base + 1]);
    k[base] = __float2bfloat16_rn(x0 * cs - x1 * sn);
    k[base + 1] = __float2bfloat16_rn(x0 * sn + x1 * cs);
  }
}

__global__ void __launch_bounds__(k_threads)
    qk_rmsnorm_headed_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                             const __nv_bfloat16* __restrict__ qw, const __nv_bfloat16* __restrict__ kw, int rows,
                             int heads, int head_dim, float eps) {
  const int row_head = int(blockIdx.x);
  if (row_head >= rows * heads) return;
  const int tid = int(threadIdx.x);
  const std::size_t base = std::size_t(row_head) * head_dim;
  __shared__ float s_buf[k_threads / 32];
  float ss = 0.0f;
  for (int i = tid; i < head_dim; i += k_threads) ss = fmaf(__bfloat162float(q[base + i]), __bfloat162float(q[base + i]), ss);
  const float inv = rsqrtf(tela::kernels::block_reduce_sum<k_threads>(ss, s_buf) / float(head_dim) + eps);
  for (int i = tid; i < head_dim; i += k_threads)
    q[base + i] = __float2bfloat16_rn(__bfloat162float(q[base + i]) * inv * __bfloat162float(qw[i]));
  __syncthreads();
  ss = 0.0f;
  for (int i = tid; i < head_dim; i += k_threads) ss = fmaf(__bfloat162float(k[base + i]), __bfloat162float(k[base + i]), ss);
  const float inv_k = rsqrtf(tela::kernels::block_reduce_sum<k_threads>(ss, s_buf) / float(head_dim) + eps);
  for (int i = tid; i < head_dim; i += k_threads)
    k[base + i] = __float2bfloat16_rn(__bfloat162float(k[base + i]) * inv_k * __bfloat162float(kw[i]));
}

__global__ void __launch_bounds__(k_threads) mod_split_kernel(const __nv_bfloat16* __restrict__ mod,
                                                              float* __restrict__ scale_a, float* __restrict__ gate_a,
                                                              float* __restrict__ scale_b, float* __restrict__ gate_b,
                                                              int dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= std::size_t(4) * dim) return;
  const float v = __bfloat162float(mod[idx]);
  const int sec = int(idx / dim);
  // Correctness contract: each adaLN chunk section has its OWN destination.
  // An earlier edit routed sections 0 AND 2 both into scale_a, so scale_mlp was never
  // written (uninitialised workspace garbage fed the FFN scale) while scale_msa suffered
  // a double-write race — bounded-but-content-free output at every depth. Official chunk
  // order (mod.unsqueeze(1).chunk(4, dim=2)): [scale_msa, gate_msa, scale_mlp, gate_mlp].
  float* dst = nullptr;
  switch (sec) {
    case 0: dst = scale_a; break;
    case 1: dst = gate_a; break;
    case 2: dst = scale_b; break;
    default: dst = gate_b; break;
  }
  dst[idx % dim] = (sec & 1) ? tanhf(v) : 1.0f + v;
}

__global__ void __launch_bounds__(k_threads) final_scale_prep_kernel(const __nv_bfloat16* __restrict__ lin_out,
                                                                     float* __restrict__ scale_out, int dim) {
  const int idx = int(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= dim) return;
  scale_out[idx] = 1.0f + __bfloat162float(lin_out[idx]);
}

__global__ void __launch_bounds__(k_threads)
    rms_norm_global_scale_kernel(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
                                 const __nv_bfloat16* __restrict__ w, const float* __restrict__ scale, int rows,
                                 int cols, float eps) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const __nv_bfloat16* const xr = x + std::size_t(row) * cols;
  __nv_bfloat16* const orow = out + std::size_t(row) * cols;
  __shared__ float s_buf[k_threads / 32];
  float ss = 0.0f;
  for (int c = threadIdx.x; c < cols; c += k_threads) ss = fmaf(__bfloat162float(xr[c]), __bfloat162float(xr[c]), ss);
  const float inv = rsqrtf(tela::kernels::block_reduce_sum<k_threads>(ss, s_buf) / float(cols) + eps);
  for (int c = threadIdx.x; c < cols; c += k_threads) {
    const float s = scale ? scale[c] : 1.0f;
    orow[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * __bfloat162float(w[c]) * s);
  }
}

__global__ void __launch_bounds__(k_threads)
    gated_rms_norm_add_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ y,
                              const __nv_bfloat16* __restrict__ w, const float* __restrict__ gate, int rows, int cols,
                              float eps) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const __nv_bfloat16* const yr = y + std::size_t(row) * cols;
  __nv_bfloat16* const hr = h + std::size_t(row) * cols;
  __shared__ float s_buf[k_threads / 32];
  float ss = 0.0f;
  for (int c = threadIdx.x; c < cols; c += k_threads) ss = fmaf(__bfloat162float(yr[c]), __bfloat162float(yr[c]), ss);
  const float inv = rsqrtf(tela::kernels::block_reduce_sum<k_threads>(ss, s_buf) / float(cols) + eps);
  for (int c = threadIdx.x; c < cols; c += k_threads) {
    const float g = gate ? gate[c] : 1.0f;
    const float normed = __bfloat162float(yr[c]) * inv * __bfloat162float(w[c]);
    hr[c] = __float2bfloat16_rn(fmaf(normed, g, __bfloat162float(hr[c])));
  }
}

__global__ void __launch_bounds__(k_threads) silu_mul_kernel(__nv_bfloat16* __restrict__ out,
                                                             const __nv_bfloat16* __restrict__ a,
                                                             const __nv_bfloat16* __restrict__ b,
                                                             std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= count) return;
  const float av = __bfloat162float(a[idx]);
  out[idx] = __float2bfloat16_rn(av / (1.0f + __expf(-av)) * __bfloat162float(b[idx]));
}

__global__ void __launch_bounds__(k_threads) silu_kernel(__nv_bfloat16* __restrict__ out,
                                                         const __nv_bfloat16* __restrict__ in, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= count) return;
  const float av = __bfloat162float(in[idx]);
  out[idx] = __float2bfloat16_rn(av / (1.0f + __expf(-av)));
}

__global__ void __launch_bounds__(k_threads) split_qkv_kernel(const __nv_bfloat16* __restrict__ qkv,
                                                              __nv_bfloat16* __restrict__ q,
                                                              __nv_bfloat16* __restrict__ k,
                                                              __nv_bfloat16* __restrict__ v, int rows, int dim,
                                                              int q_off, int k_off, int v_off) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= std::size_t(rows) * dim) return;
  const int col = int(idx % dim);
  const std::size_t row = idx / dim;
  const std::size_t base = row * std::size_t(3) * dim;
  q[idx] = qkv[base + std::size_t(q_off) * dim + col];
  k[idx] = qkv[base + std::size_t(k_off) * dim + col];
  v[idx] = qkv[base + std::size_t(v_off) * dim + col];
}

__global__ void __launch_bounds__(k_threads) fill_rows_kernel(__nv_bfloat16* __restrict__ dst,
                                                              const __nv_bfloat16* __restrict__ vector, int rows,
                                                              int cols) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  __nv_bfloat16* const dr = dst + std::size_t(row) * cols;
  for (int c = threadIdx.x; c < cols; c += k_threads) dr[c] = vector[c];
}

__global__ void __launch_bounds__(k_threads)
    layer_norm_mod_scale_kernel(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x,
                                const float* __restrict__ scale, int rows, int cols, float eps) {
  const int row = int(blockIdx.x);
  if (row >= rows) return;
  const __nv_bfloat16* const xr = x + std::size_t(row) * cols;
  __nv_bfloat16* const orow = out + std::size_t(row) * cols;
  __shared__ float s_buf[k_threads / 32];
  float sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += k_threads) sum += __bfloat162float(xr[c]);
  const float mean = tela::kernels::block_reduce_sum<k_threads>(sum, s_buf) / float(cols);
  __syncthreads();
  float var = 0.0f;
  for (int c = threadIdx.x; c < cols; c += k_threads) {
    const float d = __bfloat162float(xr[c]) - mean;
    var = fmaf(d, d, var);
  }
  const float inv = rsqrtf(tela::kernels::block_reduce_sum<k_threads>(var, s_buf) / float(cols) + eps);
  for (int c = threadIdx.x; c < cols; c += k_threads)
    orow[c] = __float2bfloat16_rn((__bfloat162float(xr[c]) - mean) * inv * scale[c]);
}

__global__ void __launch_bounds__(k_threads) euler_step_kernel(float* __restrict__ z, const float* __restrict__ v,
                                                               float delta, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx >= count) return;
  z[idx] += delta * v[idx];
}

}

void patchify_2x2_bf16(const float* z_chw, __nv_bfloat16* tokens, int latent_h, int latent_w, cudaStream_t stream) {
  TELA_CHECK(z_chw && tokens && latent_h > 0 && latent_w > 0 && (latent_h % 2) == 0 && (latent_w % 2) == 0,
             "zimage::patchify_2x2: invalid args");
  const int token_h = latent_h / 2;
  const int token_w = latent_w / 2;
  const std::size_t total = std::size_t(token_h) * token_w * k_patch_cols;
  patchify_2x2_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(z_chw, tokens, token_h, token_w);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_2x2_f32(const __nv_bfloat16* tokens, float* out_chw, int token_h, int token_w, cudaStream_t stream) {
  TELA_CHECK(tokens && out_chw && token_h > 0 && token_w > 0, "zimage::unpatchify_2x2: invalid args");
  const std::size_t total = std::size_t(token_h) * token_w * k_patch_cols;
  unpatchify_2x2_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(tokens, out_chw, token_h, token_w);
  CUDA_CHECK(cudaGetLastError());
}

void timestep_sinusoid_upload(float value, __nv_bfloat16* out_dev, std::size_t count, cudaStream_t stream) {
  TELA_CHECK(out_dev && count >= 2 && (count % 2) == 0, "zimage::timestep_sinusoid: invalid args");
  const std::size_t half = count / 2;
  std::vector<__nv_bfloat16> host(count);
  for (std::size_t j = 0; j < half; ++j) {
    const double freq = std::exp(-k_sinusoid_log_period * double(j) / double(half));
    const double angle = double(value) * freq;
    host[j] = __float2bfloat16_rn(float(std::cos(angle)));
    host[half + j] = __float2bfloat16_rn(float(std::sin(angle)));
  }
  CUDA_CHECK(cudaMemcpyAsync(out_dev, host.data(), count * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaGetLastError());
}

void rope_urpe_inplace(__nv_bfloat16* q, __nv_bfloat16* k, const std::int32_t* coords, const float* freqs, int rows,
                       int heads, int head_dim, cudaStream_t stream) {
  TELA_CHECK(q && k && coords && freqs && rows > 0 && heads > 0 && head_dim > 0 && (head_dim % 2) == 0 &&
                 head_dim <= 128,
             "zimage::rope_urpe: invalid args");
  const std::size_t total = std::size_t(rows) * heads * std::size_t(head_dim / 2);
  rope_urpe_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(q, k, coords, freqs, rows, heads, head_dim);
  CUDA_CHECK(cudaGetLastError());
}

void qk_rmsnorm_headed(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* qw, const __nv_bfloat16* kw, int rows,
                       int heads, int head_dim, float eps, cudaStream_t stream) {
  TELA_CHECK(q && k && qw && kw && rows > 0 && heads > 0 && head_dim > 0 && head_dim <= k_threads,
             "zimage::qk_rmsnorm_headed: invalid args");
  qk_rmsnorm_headed_kernel<<<rows * heads, k_threads, 0, stream>>>(q, k, qw, kw, rows, heads, head_dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void mod_split_scale_gate(const __nv_bfloat16* mod, float* scale_msa, float* gate_msa, float* scale_mlp, float* gate_mlp,
                          int dim, cudaStream_t stream) {
  TELA_CHECK(mod && scale_msa && gate_msa && scale_mlp && gate_mlp && dim > 0, "zimage::mod_split: invalid args");
  const std::size_t total = std::size_t(4) * dim;
  mod_split_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(mod, scale_msa, gate_msa, scale_mlp,
                                                                           gate_mlp, dim);
  CUDA_CHECK(cudaGetLastError());
}

void final_scale_prep(const __nv_bfloat16* lin_out, float* scale_out, int dim, cudaStream_t stream) {
  TELA_CHECK(lin_out && scale_out && dim > 0, "zimage::final_scale_prep: invalid args");
  final_scale_prep_kernel<<<blocks_for(std::size_t(dim), k_threads), k_threads, 0, stream>>>(lin_out, scale_out, dim);
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_global_scale(__nv_bfloat16* out, const __nv_bfloat16* x, const __nv_bfloat16* w, const float* scale,
                           int rows, int cols, float eps, cudaStream_t stream) {
  TELA_CHECK(out && x && w && rows > 0 && cols > 0, "zimage::rms_norm_global_scale: invalid args");
  rms_norm_global_scale_kernel<<<rows, k_threads, 0, stream>>>(out, x, w, scale, rows, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void gated_rms_norm_add(__nv_bfloat16* h, const __nv_bfloat16* y, const __nv_bfloat16* w, const float* gate, int rows,
                        int cols, float eps, cudaStream_t stream) {
  TELA_CHECK(h && y && w && rows > 0 && cols > 0, "zimage::gated_rms_norm_add: invalid args");
  gated_rms_norm_add_kernel<<<rows, k_threads, 0, stream>>>(h, y, w, gate, rows, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void silu_mul_bf16(__nv_bfloat16* out, const __nv_bfloat16* a, const __nv_bfloat16* b, std::size_t count,
                   cudaStream_t stream) {
  TELA_CHECK(out && a && b && count > 0, "zimage::silu_mul: invalid args");
  silu_mul_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(out, a, b, count);
  CUDA_CHECK(cudaGetLastError());
}

void silu_bf16(__nv_bfloat16* out, const __nv_bfloat16* in, std::size_t count, cudaStream_t stream) {
  TELA_CHECK(out && in && count > 0, "zimage::silu: invalid args");
  silu_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(out, in, count);
  CUDA_CHECK(cudaGetLastError());
}

void split_qkv_bf16(const __nv_bfloat16* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v, int rows, int dim,
                    int q_off, int k_off, int v_off, cudaStream_t stream) {
  TELA_CHECK(qkv && q && k && v && rows > 0 && dim > 0, "zimage::split_qkv: invalid args");
  TELA_CHECK(q_off >= 0 && q_off < 3 && k_off >= 0 && k_off < 3 && v_off >= 0 && v_off < 3,
             "zimage::split_qkv: bad segment offsets");
  const std::size_t total = std::size_t(rows) * dim;
  split_qkv_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(qkv, q, k, v, rows, dim, q_off, k_off,
                                                                           v_off);
  CUDA_CHECK(cudaGetLastError());
}

void fill_rows_from_vector(__nv_bfloat16* dst, const __nv_bfloat16* vector, int row_begin, int rows, int cols,
                           cudaStream_t stream) {
  TELA_CHECK(dst && vector && row_begin >= 0 && rows > 0 && cols > 0, "zimage::fill_rows: invalid args");
  fill_rows_kernel<<<rows, k_threads, 0, stream>>>(dst + std::size_t(row_begin) * cols, vector, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void layer_norm_mod_scale_bf16(__nv_bfloat16* out, const __nv_bfloat16* x, const float* scale, int rows, int cols,
                               float eps, cudaStream_t stream) {
  TELA_CHECK(out && x && scale && rows > 0 && cols > 0, "zimage::layer_norm_mod_scale: invalid args");
  layer_norm_mod_scale_kernel<<<rows, k_threads, 0, stream>>>(out, x, scale, rows, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void euler_step_f32(float* z, const float* v, float delta, std::size_t count, cudaStream_t stream) {
  TELA_CHECK(z && v && count > 0, "zimage::euler_step: invalid args");
  euler_step_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(z, v, delta, count);
  CUDA_CHECK(cudaGetLastError());
}

// Wrapper so host-side TUs can request initial latents without pulling in a
// .cuh header (mirrors the ideogram4 pattern; philox is CUDA-only).
void fill_normal_philox(float* out, std::size_t count, std::uint64_t seed, cudaStream_t stream) {
  tela::kernels::fill_normal_philox(out, count, seed, 0ull, stream);
}

}