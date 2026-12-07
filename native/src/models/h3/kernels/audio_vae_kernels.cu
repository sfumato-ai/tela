#include "models/h3/kernels/audio_vae_kernels.cuh"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace h3::audio_vae {

namespace {

template <bool IsMax>
__device__ float block_reduce(float value, float* shared) {
  for (int off = 16; off > 0; off /= 2) {
    const float other = __shfl_xor_sync(0xffffffffu, value, off);
    value = IsMax ? fmaxf(value, other) : (value + other);
  }
  __syncthreads();
  if (threadIdx.x % 32 == 0) shared[threadIdx.x / 32] = value;
  __syncthreads();
  float acc = IsMax ? shared[0] : 0.f;
  for (int w = IsMax ? 1 : 0; w < k_audio_block / 32; ++w) acc = IsMax ? fmaxf(acc, shared[w]) : (acc + shared[w]);
  return acc;
}

__global__ void __launch_bounds__(k_audio_block)
stem_kernel(const float* __restrict__ wave, int length, const float* __restrict__ weight,
            const float* __restrict__ bias, Act y) {
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= std::size_t(k_streams) * length * y.cols) return;
  const int o = int(i % y.cols), t = int(i / y.cols % length), s = int(i / y.cols / length);
  float sum = bias[o];
  for (int j = 0; j < 7; ++j) {
    const int at = t + j - 3;
    if (at >= 0 && at < length) sum += weight[j * y.cols + o] * wave[std::size_t(s) * length + at];
  }
  y.at(s, t)[o] = sum;
}

__device__ __forceinline__ float sin_sq_fast(float x) {
  constexpr float k_inv_pi = 0.31830988618379067154f;
  constexpr float k_pi_hi = 3.1416015625f;
  constexpr float k_pi_lo = -8.908910206761537e-6f;
  const float k = rintf(x * k_inv_pi);
  const float r = fmaf(-k, k_pi_lo, fmaf(-k, k_pi_hi, x));
  const float r2 = r * r;
  float p = fmaf(r2, 2.601903036e-6f, -1.980741872e-4f);
  p = fmaf(r2, p, 8.333025139e-3f);
  p = fmaf(r2, p, -1.666665668e-1f);
  const float sn = fmaf(r * r2, p, r);
  return sn * sn;
}

__global__ void __launch_bounds__(k_audio_block)
snake_kernel(Act x, Act y, const float* __restrict__ alpha) {
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= std::size_t(k_streams) * x.rows * x.cols) return;
  const int c = int(i % x.cols), r = int(i / x.cols % x.rows), s = int(i / x.cols / x.rows);
  const float v = x.at(s, r)[c], a = alpha[c];
  y.at(s, r)[c] = fmaf(sin_sq_fast(a * v), 1.f / (a + 1e-9f), v);
}

__device__ __forceinline__ float rcp_fast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return fmaf(r, fmaf(-x, r, 1.f), r);
}

__global__ void __launch_bounds__(k_audio_block, 4)
snake_vec4_rows4_kernel(Act x, Act y, const float* __restrict__ alpha) {
  const int vcols = x.cols >> 2;
  const int rows_per_cta = k_audio_block / vcols;
  const int vc = int(threadIdx.x) % vcols;
  const int r_in = int(threadIdx.x) / vcols;
  const int base_r = int(blockIdx.x) * (rows_per_cta * 4) + r_in;
  if (base_r >= x.rows) return;
  const int s = int(blockIdx.y);
  const float4 a = __ldg(reinterpret_cast<const float4*>(alpha) + vc);
  const float4 ia = make_float4(rcp_fast(a.x + 1e-9f), rcp_fast(a.y + 1e-9f), rcp_fast(a.z + 1e-9f), rcp_fast(a.w + 1e-9f));
  const auto* xs = reinterpret_cast<const float4*>(x.at(s));
  auto* ys = reinterpret_cast<float4*>(y.at(s));
  auto apply = [&](const float4& v) -> float4 {
    return make_float4(fmaf(sin_sq_fast(a.x * v.x), ia.x, v.x), fmaf(sin_sq_fast(a.y * v.y), ia.y, v.y),
                       fmaf(sin_sq_fast(a.z * v.z), ia.z, v.z), fmaf(sin_sq_fast(a.w * v.w), ia.w, v.w));
  };
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int r0 = base_r + (2 * p) * rows_per_cta;
    const int r1 = base_r + (2 * p + 1) * rows_per_cta;
    const bool ok0 = r0 < x.rows, ok1 = r1 < x.rows;
    const std::size_t vi0 = std::size_t(r0) * vcols + vc;
    const std::size_t vi1 = std::size_t(r1) * vcols + vc;
    const float4 v0 = ok0 ? xs[vi0] : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 v1 = ok1 ? xs[vi1] : make_float4(0.f, 0.f, 0.f, 0.f);
    if (ok0) ys[vi0] = apply(v0);
    if (ok1) ys[vi1] = apply(v1);
  }
}

__global__ void __launch_bounds__(k_audio_block, 4)
snake_vec4_kernel(Act x, Act y, const float* __restrict__ alpha) {
  const int vcols = x.cols >> 2;
  const std::size_t total = std::size_t(x.rows) * vcols;
  const std::size_t vi = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (vi >= total) return;
  const int s = int(blockIdx.y);
  const int vc = int(vi % vcols);
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const uint4 raw = l2::ld_stream<l2::Evict::first>(reinterpret_cast<const uint4*>(x.at(s)) + vi, pol);
  const float4 v = make_float4(__uint_as_float(raw.x), __uint_as_float(raw.y), __uint_as_float(raw.z), __uint_as_float(raw.w));
  const float4 a = __ldg(reinterpret_cast<const float4*>(alpha) + vc);
  const float4 out = make_float4(
      fmaf(sin_sq_fast(a.x * v.x), rcp_fast(a.x + 1e-9f), v.x),
      fmaf(sin_sq_fast(a.y * v.y), rcp_fast(a.y + 1e-9f), v.y),
      fmaf(sin_sq_fast(a.z * v.z), rcp_fast(a.z + 1e-9f), v.z),
      fmaf(sin_sq_fast(a.w * v.w), rcp_fast(a.w + 1e-9f), v.w));
  l2::store_f32x4_cs(reinterpret_cast<float*>(reinterpret_cast<uint4*>(y.at(s)) + vi), out);
}

__global__ void __launch_bounds__(k_audio_block, 2)
attention_kernel(const float* __restrict__ qkv, float* __restrict__ pooled, int steps) {
  extern __shared__ float scores[];
  __shared__ float query[k_head_dim], shared[k_audio_block / 32];
  const int n = int(blockIdx.x), stream = int(blockIdx.y), d = int(threadIdx.x);
  const float* q_row = qkv + (std::size_t(stream) * steps + n) * 3 * k_width;
  float total = 0.f;
  for (int h = 0; h < k_heads; ++h) {
    query[d] = q_row[h * k_head_dim + d];
    __syncthreads();
    for (int j = d; j <= n; j += k_audio_block) {
      const float* key = qkv + (std::size_t(stream) * steps + j) * 3 * k_width + k_width + h * k_head_dim;
      float dot = 0.f;
      for (int e = 0; e < k_head_dim; ++e) dot += query[e] * key[e];
      scores[j] = dot * 0.0625f;
    }
    __syncthreads();
    float most = -INFINITY;
    for (int j = d; j <= n; j += k_audio_block) most = fmaxf(most, scores[j]);
    most = block_reduce<true>(most, shared);
    float sum = 0.f;
    for (int j = d; j <= n; j += k_audio_block) {
      scores[j] = expf(scores[j] - most);
      sum += scores[j];
    }
    const float denom = block_reduce<false>(sum, shared);
    float out = 0.f;
    for (int j = 0; j <= n; ++j)
      out += scores[j] * qkv[(std::size_t(stream) * steps + j) * 3 * k_width + 2 * k_width + h * k_head_dim + d];
    total += out / denom;
    __syncthreads();
  }
  for (int offset = 4; offset > 0; offset /= 2) total += __shfl_down_sync(0xffffffffu, total, offset, 8);
  if (d % 8 == 0) pooled[(std::size_t(stream) * steps + n) * k_channels + d / 8] = total / float(k_heads * 8);
}

__global__ void __launch_bounds__(k_audio_block)
gate_kernel(const float* __restrict__ gate_up, float* __restrict__ y, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= count) return;
  const std::size_t row = i / (2 * k_channels), c = i % (2 * k_channels);
  const float g = gate_up[row * 4 * k_channels + c], u = gate_up[row * 4 * k_channels + 2 * k_channels + c];
  y[i] = 0.5f * g * (1.f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
}

__global__ void __launch_bounds__(k_audio_block)
latent_kernel(const float* __restrict__ z, const float* __restrict__ mean, const float* __restrict__ stddev,
              float* __restrict__ latent, int steps) {
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= std::size_t(k_channels) * k_streams * steps) return;
  const int t = int(i % steps), s = int(i / steps % k_streams), c = int(i / steps / k_streams);
  latent[i] = (z[(std::size_t(s) * steps + t) * k_channels + c] - mean[c]) / stddev[c];
}

__global__ void __launch_bounds__(k_audio_block)
unnorm_kernel(const float* __restrict__ latent, const float* __restrict__ mean, const float* __restrict__ stddev,
              float* __restrict__ out, int steps) {
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= std::size_t(k_streams) * steps * k_channels) return;
  const int c = int(i % k_channels), t = int(i / k_channels % steps), s = int(i / (std::size_t(k_channels) * steps));
  out[i] = latent[(std::size_t(c) * k_streams + s) * steps + t] * stddev[c] + mean[c];
}

__device__ __forceinline__ float4 as_f4(uint4 u) {
  return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}

__device__ __forceinline__ uint4 as_u4(float4 f) {
  return make_uint4(__float_as_uint(f.x), __float_as_uint(f.y), __float_as_uint(f.z), __float_as_uint(f.w));
}

__device__ __forceinline__ float snake_eval(float val, float a, float ib) {
  return fmaf(sin_sq_fast(a * val), ib, val);
}

__global__ void __launch_bounds__(k_audio_block)
upsample_snake_vec4_kernel(Act x, const float* __restrict__ filter, const float* __restrict__ alpha,
                           const float* __restrict__ inv_beta, float* __restrict__ up) {
  const int vcols = x.cols >> 2;
  const int out_rows = x.rows * 2;
  const std::size_t vi = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (vi >= std::size_t(k_streams) * out_rows * vcols) return;
  const int vc = int(vi % vcols);
  const std::size_t ru = vi / vcols;
  const int u = int(ru % out_rows);
  const int s = int(ru / out_rows);
  const auto* base = reinterpret_cast<const uint4*>(x.at(s));
  const int q = u >> 1;
  float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
  if ((u & 1) == 0) {
#pragma unroll
    for (int idx = 0; idx < 6; ++idx) {
      const int f = 2 * idx + 1;
      const float w = filter[f];
      const int row = min(max(q + (5 - f) / 2, 0), x.rows - 1);
      const float4 v = as_f4(__ldg(base + std::size_t(row) * vcols + vc));
      sum.x = fmaf(v.x, w, sum.x);
      sum.y = fmaf(v.y, w, sum.y);
      sum.z = fmaf(v.z, w, sum.z);
      sum.w = fmaf(v.w, w, sum.w);
    }
  } else {
#pragma unroll
    for (int idx = 0; idx < 6; ++idx) {
      const float w = filter[2 * idx];
      const int row = min(max(q + 3 - idx, 0), x.rows - 1);
      const float4 v = as_f4(__ldg(base + std::size_t(row) * vcols + vc));
      sum.x = fmaf(v.x, w, sum.x);
      sum.y = fmaf(v.y, w, sum.y);
      sum.z = fmaf(v.z, w, sum.z);
      sum.w = fmaf(v.w, w, sum.w);
    }
  }
  const float4 a = __ldg(reinterpret_cast<const float4*>(alpha) + vc);
  const float4 ib = __ldg(reinterpret_cast<const float4*>(inv_beta) + vc);
  const float4 out = make_float4(snake_eval(sum.x * 2.f, a.x, ib.x), snake_eval(sum.y * 2.f, a.y, ib.y),
                                 snake_eval(sum.z * 2.f, a.z, ib.z), snake_eval(sum.w * 2.f, a.w, ib.w));
  l2::st16<l2::Evict::first>(reinterpret_cast<uint4*>(up) + vi, as_u4(out), l2::policy<l2::Evict::first>());
}

__global__ void __launch_bounds__(k_audio_block)
downsample_vec4_kernel(const float* __restrict__ up, const float* __restrict__ filter, Act y) {
  const int vcols = y.cols >> 2;
  const int up_rows = y.rows * 2;
  const std::size_t vi = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (vi >= std::size_t(k_streams) * y.rows * vcols) return;
  const int vc = int(vi % vcols);
  const std::size_t rq = vi / vcols;
  const int q = int(rq % y.rows);
  const int s = int(rq / y.rows);
  const auto* base = reinterpret_cast<const uint4*>(up + std::size_t(s) * up_rows * y.cols);
  float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int f = 0; f < 12; ++f) {
    const float w = filter[f];
    const int row = min(max(2 * q + f - 5, 0), up_rows - 1);
    const float4 v = as_f4(__ldg(base + std::size_t(row) * vcols + vc));
    sum.x = fmaf(v.x, w, sum.x);
    sum.y = fmaf(v.y, w, sum.y);
    sum.z = fmaf(v.z, w, sum.z);
    sum.w = fmaf(v.w, w, sum.w);
  }
  l2::st16<l2::Evict::first>(reinterpret_cast<uint4*>(y.at(s, q)) + vc, as_u4(sum), l2::policy<l2::Evict::first>());
}

template <bool Add>
__global__ void __launch_bounds__(k_audio_block) act_combine_vec4_kernel(Act x, float scale, Act y) {
  const int vcols = y.cols >> 2;
  const std::size_t vi = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (vi >= std::size_t(k_streams) * y.rows * vcols) return;
  const int vc = int(vi % vcols);
  const std::size_t rt = vi / vcols;
  const int t = int(rt % y.rows);
  const int s = int(rt / y.rows);
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const float4 xv = as_f4(l2::ld_stream<l2::Evict::first>(reinterpret_cast<const uint4*>(x.at(s, t)) + vc, pol));
  float4 out;
  if constexpr (Add) {
    const float4 yv = as_f4(l2::ld_rw<l2::Evict::first>(reinterpret_cast<const uint4*>(y.at(s, t)) + vc, pol));
    out = make_float4(yv.x + xv.x, yv.y + xv.y, yv.z + xv.z, yv.w + xv.w);
  } else {
    out = make_float4(xv.x * scale, xv.y * scale, xv.z * scale, xv.w * scale);
  }
  l2::st16<l2::Evict::first>(reinterpret_cast<uint4*>(y.at(s, t)) + vc, as_u4(out), pol);
}

inline bool aligned16(const void* p) noexcept { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u; }

__global__ void __launch_bounds__(k_audio_block)
conv_post_kernel(Act x, const float* __restrict__ weight, float* __restrict__ pcm) {
  const std::size_t i = std::size_t(blockIdx.x) * k_audio_block + threadIdx.x;
  if (i >= std::size_t(k_streams) * x.rows) return;
  const int t = int(i % x.rows), s = int(i / x.rows);
  float sum = 0.f;
  for (int c = 0; c < 8; ++c)
    for (int tap = 0; tap < 7; ++tap) sum += x.at(s, t + tap - 3)[c] * weight[c * 7 + tap];
  pcm[std::size_t(t) * k_streams + s] = fminf(fmaxf(sum, -1.f), 1.f);
}

}

void launch_stem(const float* wave, int length, const float* weight, const float* bias, Act y, cudaStream_t stream) {
  stem_kernel<<<blocks_for(std::size_t(k_streams) * length * y.cols, k_audio_block), k_audio_block, 0, stream>>>(
      wave, length, weight, bias, y);
  CUDA_CHECK(cudaGetLastError());
}

void launch_snake(Act x, Act y, const float* alpha, cudaStream_t stream) {
  if ((x.cols & 3) == 0 && aligned16(x.at(0)) && aligned16(y.at(0)) && aligned16(alpha)) {
    const int vcols = x.cols >> 2;
    if (vcols > 0 && k_audio_block % vcols == 0) {
      const int rows_per_cta = (k_audio_block / vcols) * 4;
      const dim3 grid(blocks_for(std::size_t(x.rows), rows_per_cta), k_streams);
      snake_vec4_rows4_kernel<<<grid, k_audio_block, 0, stream>>>(x, y, alpha);
    } else {
      const dim3 grid(blocks_for(std::size_t(x.rows) * vcols, k_audio_block), k_streams);
      snake_vec4_kernel<<<grid, k_audio_block, 0, stream>>>(x, y, alpha);
    }
  } else {
    snake_kernel<<<blocks_for(std::size_t(k_streams) * x.rows * x.cols, k_audio_block), k_audio_block, 0, stream>>>(
        x, y, alpha);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_attention(const float* qkv, float* pooled, int steps, cudaStream_t stream) {
  const std::size_t smem_bytes = std::size_t(steps) * sizeof(float);
  int dev = 0, max_optin_bytes = 0, max_default_bytes = 0;
  cudaFuncAttributes attr{};
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_optin_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_default_bytes, cudaDevAttrMaxSharedMemoryPerBlock, dev));
  CUDA_CHECK(cudaFuncGetAttributes(&attr, attention_kernel));
  const std::size_t max_block_bytes = std::size_t(std::max(0, std::max(max_optin_bytes, max_default_bytes)));
  const std::size_t max_dyn_bytes = max_block_bytes > attr.sharedSizeBytes ? max_block_bytes - attr.sharedSizeBytes : 0;
  if (smem_bytes > max_dyn_bytes) {
    throw std::runtime_error("audio_vae::encode: steps=" + std::to_string(steps) +
                             " exceeds attention_kernel SMEM limit (" +
                             std::to_string(max_dyn_bytes / sizeof(float)) + ")");
  }
  if (smem_bytes + attr.sharedSizeBytes > std::size_t(std::max(0, max_default_bytes)))
    CUDA_CHECK(cudaFuncSetAttribute(attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes)));
  attention_kernel<<<dim3(steps, k_streams), k_audio_block, smem_bytes, stream>>>(qkv, pooled, steps);
  CUDA_CHECK(cudaGetLastError());
}

void launch_gate(const float* gate_up, float* y, std::size_t count, cudaStream_t stream) {
  gate_kernel<<<blocks_for(count, k_audio_block), k_audio_block, 0, stream>>>(gate_up, y, count);
  CUDA_CHECK(cudaGetLastError());
}

void launch_latent(const float* z, const float* mean, const float* stddev, float* latent, int steps,
                   cudaStream_t stream) {
  latent_kernel<<<blocks_for(std::size_t(k_channels) * k_streams * steps, k_audio_block), k_audio_block, 0, stream>>>(
      z, mean, stddev, latent, steps);
  CUDA_CHECK(cudaGetLastError());
}

void launch_unnorm(const float* latent, const float* mean, const float* stddev, float* out, int steps,
                   cudaStream_t stream) {
  unnorm_kernel<<<blocks_for(std::size_t(k_streams) * steps * k_channels, k_audio_block), k_audio_block, 0, stream>>>(
      latent, mean, stddev, out, steps);
  CUDA_CHECK(cudaGetLastError());
}

void launch_upsample_snake(Act x, const float* filter, const float* alpha, const float* inv_beta, float* up,
                           cudaStream_t stream) {
  if ((x.cols & 3) != 0 || !aligned16(x.at(0)) || !aligned16(alpha) || !aligned16(inv_beta) || !aligned16(up))
    throw std::invalid_argument("audio_vae::upsample_snake: cols must be divisible by 4 and pointers 16-byte aligned");
  upsample_snake_vec4_kernel<<<blocks_for(std::size_t(k_streams) * x.rows * 2 * (x.cols >> 2), k_audio_block),
                               k_audio_block, 0, stream>>>(x, filter, alpha, inv_beta, up);
  CUDA_CHECK(cudaGetLastError());
}

void launch_downsample(const float* up, const float* filter, Act y, cudaStream_t stream) {
  if ((y.cols & 3) != 0 || !aligned16(up) || !aligned16(y.at(0)))
    throw std::invalid_argument("audio_vae::downsample: cols must be divisible by 4 and pointers 16-byte aligned");
  downsample_vec4_kernel<<<blocks_for(std::size_t(k_streams) * y.rows * (y.cols >> 2), k_audio_block), k_audio_block,
                           0, stream>>>(up, filter, y);
  CUDA_CHECK(cudaGetLastError());
}

void launch_add_act(Act x, Act y, cudaStream_t stream) {
  if ((y.cols & 3) != 0 || !aligned16(x.at(0)) || !aligned16(y.at(0)))
    throw std::invalid_argument("audio_vae::add_act: cols must be divisible by 4 and pointers 16-byte aligned");
  act_combine_vec4_kernel<true><<<blocks_for(std::size_t(k_streams) * y.rows * (y.cols >> 2), k_audio_block),
                                  k_audio_block, 0, stream>>>(x, 1.f, y);
  CUDA_CHECK(cudaGetLastError());
}

void launch_scale_act(Act x, float scale, Act y, cudaStream_t stream) {
  if ((y.cols & 3) != 0 || !aligned16(x.at(0)) || !aligned16(y.at(0)))
    throw std::invalid_argument("audio_vae::scale_act: cols must be divisible by 4 and pointers 16-byte aligned");
  act_combine_vec4_kernel<false><<<blocks_for(std::size_t(k_streams) * y.rows * (y.cols >> 2), k_audio_block),
                                   k_audio_block, 0, stream>>>(x, scale, y);
  CUDA_CHECK(cudaGetLastError());
}

void launch_conv_post(Act x, const float* weight, float* pcm, cudaStream_t stream) {
  conv_post_kernel<<<blocks_for(std::size_t(k_streams) * x.rows, k_audio_block), k_audio_block, 0, stream>>>(
      x, weight, pcm);
  CUDA_CHECK(cudaGetLastError());
}

}
