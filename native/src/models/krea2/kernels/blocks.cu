#include "models/krea2/kernels/blocks.h"

#include "core/check.h"
#include "core/math.h"
#include "models/krea2/config.h"

namespace tela::krea2 {
namespace {

constexpr int k_threads = 256;

__global__ void widen_kernel(const __nv_bfloat16* __restrict__ shared,
                             const __nv_bfloat16* __restrict__ table, int count,
                             float* __restrict__ out) {
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i < count) out[i] = __bfloat162float(shared[i]) + __bfloat162float(table[i]);
}

__global__ void widen_final_kernel(const __nv_bfloat16* __restrict__ temb,
                                   const __nv_bfloat16* __restrict__ table, int hidden,
                                   float* __restrict__ out) {
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i < 2 * hidden) out[i] = __bfloat162float(temb[i % hidden]) + __bfloat162float(table[i]);
}

__global__ void gate_sigmoid_kernel(__nv_bfloat16* __restrict__ x,
                                    const __nv_bfloat16* __restrict__ g, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= count) return;
  const float gate = __bfloat162float(g[i]);
  x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) / (1.f + __expf(-gate)));
}

__global__ void bias_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias,
                            std::size_t count, int cols) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i < count)
    x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(bias[i % std::size_t(cols)]));
}

__device__ __forceinline__ void store_token(__nv_bfloat16* at, float v) { *at = __float2bfloat16_rn(v); }
__device__ __forceinline__ void store_token(float* at, float v) { *at = v; }

template <class T>
__global__ void fold_kernel(const float* __restrict__ latent, int channels, int patch, int height,
                            int width, T* __restrict__ tokens) {
  const int square = patch * patch;
  const int elems = channels * square;
  const std::size_t total = std::size_t(height) * std::size_t(width) * std::size_t(elems);
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= total) return;

  const int inner = int(i % std::size_t(elems));
  const std::size_t token = i / std::size_t(elems);
  const int channel = inner / square, pi = (inner % square) / patch, pj = inner % patch;
  const int row = int(token / std::size_t(width)) * patch + pi;
  const int col = int(token % std::size_t(width)) * patch + pj;
  const std::size_t plane = std::size_t(height) * patch * std::size_t(width) * patch;
  store_token(tokens + i,
              latent[std::size_t(channel) * plane + std::size_t(row) * std::size_t(width) * patch + col]);
}

__global__ void unfold_kernel(const float* __restrict__ tokens, int channels, int patch,
                              int height, int width, float* __restrict__ latent) {
  const int square = patch * patch;
  const int elems = channels * square;
  const std::size_t total = std::size_t(height) * std::size_t(width) * std::size_t(elems);
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= total) return;

  const int inner = int(i % std::size_t(elems));
  const std::size_t token = i / std::size_t(elems);
  const int channel = inner / square, pi = (inner % square) / patch, pj = inner % patch;
  const int row = int(token / std::size_t(width)) * patch + pi;
  const int col = int(token % std::size_t(width)) * patch + pj;
  const std::size_t plane = std::size_t(height) * patch * std::size_t(width) * patch;
  latent[std::size_t(channel) * plane + std::size_t(row) * std::size_t(width) * patch + col] =
      tokens[i];
}

__global__ void project_layers_kernel(const __nv_bfloat16* __restrict__ tapped,
                                      const __nv_bfloat16* __restrict__ weight, int tokens, int layers,
                                      int dim, __nv_bfloat16* __restrict__ out) {
  const std::size_t total = std::size_t(tokens) * std::size_t(dim);
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= total) return;
  const std::size_t token = i / std::size_t(dim);
  const int channel = int(i % std::size_t(dim));
  const __nv_bfloat16* src = tapped + token * std::size_t(layers) * std::size_t(dim) + channel;
  float sum = 0.f;
  for (int l = 0; l < layers; ++l)
    sum = fmaf(__bfloat162float(weight[l]), __bfloat162float(src[std::size_t(l) * std::size_t(dim)]), sum);
  out[i] = __float2bfloat16_rn(sum);
}

__global__ void layer_segments_kernel(int bounds, int layers, std::int32_t* __restrict__ out) {
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i < bounds) out[i] = i * layers;
}

__global__ void renoise_kernel(float* __restrict__ state, const float* __restrict__ clean,
                               std::size_t count, float sigma) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= count) return;
  state[i] = fmaf(sigma, state[i] - clean[i], clean[i]);
}

__device__ inline float mask_at(const latent::Masked& m, std::size_t i) {
  const int per_token = m.channels * m.patch * m.patch;
  const int within = int(i % std::size_t(per_token));
  const std::size_t token = i / std::size_t(per_token);
  const int square = within % (m.patch * m.patch);
  const int row = int(token / std::size_t(m.grid_w)) * m.patch + square / m.patch;
  const int col = int(token % std::size_t(m.grid_w)) * m.patch + square % m.patch;
  return m.mask[std::size_t(row) * std::size_t(m.grid_w * m.patch) + std::size_t(col)];
}

__global__ void renoise_masked_kernel(float* __restrict__ state, const float* __restrict__ clean,
                                      const float* __restrict__ noise, latent::Masked m,
                                      std::size_t count, float sigma) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= count) return;
  const float keep = 1.f - mask_at(m, i);
  const float forward = fmaf(sigma, noise[i] - clean[i], clean[i]);
  state[i] = fmaf(keep, forward - state[i], state[i]);
}

__global__ void hold_outside_kernel(float* __restrict__ velocity, const float* __restrict__ state,
                                    const float* __restrict__ clean, latent::Masked m,
                                    std::size_t count, float sigma) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i >= count) return;
  const float keep = 1.f - mask_at(m, i);
  const float held = (state[i] - clean[i]) / sigma;
  velocity[i] = fmaf(keep, held - velocity[i], velocity[i]);
}

}

namespace modulation {

void widen_block(const __nv_bfloat16* shared, const __nv_bfloat16* table, int hidden, float* out,
                 cudaStream_t stream) {
  const int count = k_mod_parts * hidden;
  widen_kernel<<<blocks_for(std::size_t(count), k_threads), k_threads, 0, stream>>>(shared, table, count, out);
  CUDA_CHECK(cudaGetLastError());
}

void widen_final(const __nv_bfloat16* temb, const __nv_bfloat16* table, int hidden, float* out,
                 cudaStream_t stream) {
  widen_final_kernel<<<blocks_for(std::size_t(k_final_mod_parts) * std::size_t(hidden), k_threads), k_threads, 0,
                       stream>>>(temb, table, hidden, out);
  CUDA_CHECK(cudaGetLastError());
}

}

namespace attn {

void gate_sigmoid(__nv_bfloat16* x, const __nv_bfloat16* g, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  gate_sigmoid_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(x, g, count);
  CUDA_CHECK(cudaGetLastError());
}

}

namespace bias {

void add(__nv_bfloat16* x, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream) {
  const std::size_t count = std::size_t(rows) * std::size_t(cols);
  if (count == 0) return;
  bias_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(x, bias, count, cols);
  CUDA_CHECK(cudaGetLastError());
}

}

namespace text {

void project_layers(const __nv_bfloat16* tapped, const __nv_bfloat16* weight, int tokens, int layers,
                    int dim, __nv_bfloat16* out, cudaStream_t stream) {
  const std::size_t total = std::size_t(tokens) * std::size_t(dim);
  if (total == 0) return;
  project_layers_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(tapped, weight, tokens, layers, dim,
                                                                     out);
  CUDA_CHECK(cudaGetLastError());
}

void layer_segments(int tokens, int layers, std::int32_t* out, cudaStream_t stream) {
  const int bounds = tokens + 1;
  if (bounds <= 0) return;
  layer_segments_kernel<<<blocks_for(std::size_t(bounds), k_threads), k_threads, 0, stream>>>(bounds, layers, out);
  CUDA_CHECK(cudaGetLastError());
}

}

namespace latent {

void renoise(float* state, const float* clean, std::size_t count, float sigma, cudaStream_t stream) {
  if (count == 0) return;
  renoise_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(state, clean, count, sigma);
  CUDA_CHECK(cudaGetLastError());
}

void renoise_masked(float* state, const float* clean, const float* noise, const Masked& m,
                    std::size_t count, float sigma, cudaStream_t stream) {
  if (count == 0) return;
  renoise_masked_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(state, clean, noise, m, count,
                                                                     sigma);
  CUDA_CHECK(cudaGetLastError());
}

void hold_outside(float* velocity, const float* state, const float* clean, const Masked& m,
                  std::size_t count, float sigma, cudaStream_t stream) {
  if (count == 0) return;
  hold_outside_kernel<<<blocks_for(count, k_threads), k_threads, 0, stream>>>(velocity, state, clean, m, count,
                                                                   sigma);
  CUDA_CHECK(cudaGetLastError());
}

}

namespace patch {

template <class T>
void fold_into(const float* latent, int channels, int patch, int height, int width, T* tokens,
               cudaStream_t stream) {
  const std::size_t total =
      std::size_t(height) * std::size_t(width) * std::size_t(channels) * std::size_t(patch * patch);
  if (total == 0) return;
  fold_kernel<T><<<blocks_for(total, k_threads), k_threads, 0, stream>>>(latent, channels, patch, height, width, tokens);
  CUDA_CHECK(cudaGetLastError());
}

void fold(const float* latent, int channels, int patch, int height, int width, __nv_bfloat16* tokens,
          cudaStream_t stream) {
  fold_into(latent, channels, patch, height, width, tokens, stream);
}

void fold(const float* latent, int channels, int patch, int height, int width, float* tokens,
          cudaStream_t stream) {
  fold_into(latent, channels, patch, height, width, tokens, stream);
}

void unfold(const float* tokens, int channels, int patch, int height, int width, float* latent,
            cudaStream_t stream) {
  const std::size_t total =
      std::size_t(height) * std::size_t(width) * std::size_t(channels) * std::size_t(patch * patch);
  if (total == 0) return;
  unfold_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(tokens, channels, patch, height, width,
                                                             latent);
  CUDA_CHECK(cudaGetLastError());
}

}

}
