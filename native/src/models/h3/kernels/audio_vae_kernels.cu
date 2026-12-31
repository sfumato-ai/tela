#include "models/h3/kernels/audio_vae_kernels.cuh"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/reduce.cuh"
#include "kernels/conv/conv1d.h"
#include "kernels/conv/conv1d_device.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace tela::audio_vae {

namespace {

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
    most = kernels::block_reduce_max<k_audio_block>(most, shared);
    float sum = 0.f;
    for (int j = d; j <= n; j += k_audio_block) {
      scores[j] = expf(scores[j] - most);
      sum += scores[j];
    }
    const float denom = kernels::block_reduce_sum<k_audio_block>(sum, shared);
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
  return fmaf(kernels::sin_sq_fast(a * val), ib, val);
}

__device__ __forceinline__ void snake_up_pair(const float xw[6], const float* sm_uf, float a, float ib,
                                              float& u_odd, float& u_even) {
  float s_odd = xw[5] * sm_uf[0];
  float s_even = xw[5] * sm_uf[1];
  s_odd = fmaf(xw[4], sm_uf[2], s_odd);
  s_even = fmaf(xw[4], sm_uf[3], s_even);
  s_odd = fmaf(xw[3], sm_uf[4], s_odd);
  s_even = fmaf(xw[3], sm_uf[5], s_even);
  s_odd = fmaf(xw[2], sm_uf[6], s_odd);
  s_even = fmaf(xw[2], sm_uf[7], s_even);
  s_odd = fmaf(xw[1], sm_uf[8], s_odd);
  s_even = fmaf(xw[1], sm_uf[9], s_even);
  s_odd = fmaf(xw[0], sm_uf[10], s_odd);
  s_even = fmaf(xw[0], sm_uf[11], s_even);
  u_odd = snake_eval(s_odd, a, ib);
  u_even = snake_eval(s_even, a, ib);
}

__device__ __forceinline__ float snake_up_clamped(const float* x_col, std::ptrdiff_t stride, int rows, int up_rows,
                                                  int u_raw, const float* sm_uf, float a, float ib) {
  const int u = min(max(u_raw, 0), up_rows - 1);
  const int q = u >> 1;
  float sum = 0.f;
  if ((u & 1) == 0) {
#pragma unroll
    for (int idx = 0; idx < 6; ++idx) {
      const int f = 2 * idx + 1;
      const int row = min(max(q + (5 - f) / 2, 0), rows - 1);
      sum = fmaf(__ldg(x_col + std::ptrdiff_t(row) * stride), sm_uf[f], sum);
    }
  } else {
#pragma unroll
    for (int idx = 0; idx < 6; ++idx) {
      const int row = min(max(q + 3 - idx, 0), rows - 1);
      sum = fmaf(__ldg(x_col + std::ptrdiff_t(row) * stride), sm_uf[2 * idx], sum);
    }
  }
  return snake_eval(sum, a, ib);
}

// Double-buffered 2-row software pipeline + 96B filter SMEM + wave-aligned [q0, q1) partitioning.
template <int kBlockC>
__global__ void __launch_bounds__(kBlockC, 8)
snake_slide_kernel(Act x, const float* __restrict__ up_filter, const float* __restrict__ down_filter,
                              const float* __restrict__ alpha, const float* __restrict__ inv_beta, Act y) {
  __shared__ float sm_uf[12];
  __shared__ float sm_df[12];
  const int tid = int(threadIdx.x);
  if (tid < 12) {
    sm_uf[tid] = 2.f * up_filter[tid];
    sm_df[tid] = down_filter[tid];
  }
  __syncthreads();

  const int c = int(blockIdx.y) * kBlockC + tid;
  if (c >= x.cols) return;
  const int q0 = int((std::int64_t(blockIdx.x) * y.rows) / gridDim.x);
  const int q1 = int((std::int64_t(blockIdx.x + 1) * y.rows) / gridDim.x);
  if (q0 >= q1) return;
  const int s = int(blockIdx.z);
  const float a = __ldg(alpha + c);
  const float ib = __ldg(inv_beta + c);
  const float* x_col = x.at(s) + c;
  float* y_col = y.at(s) + c;
  const std::ptrdiff_t stride = x.cols;

  const int up_rows = x.rows * 2;
  const int mid0 = max(q0, 5);
  const int mid1 = min(q1, x.rows - 5);
  auto emit_clamped = [&](int q_beg, int q_end) {
#pragma unroll 1
    for (int q = q_beg; q < q_end; ++q) {
      float out = 0.f;
#pragma unroll 1
      for (int f = 0; f < 12; ++f) {
        out = fmaf(snake_up_clamped(x_col, stride, x.rows, up_rows, 2 * q - 5 + f, sm_uf, a, ib), sm_df[f], out);
      }
      l2::store_u32_cs(y_col + std::ptrdiff_t(q) * stride, __float_as_uint(out));
    }
  };
  if (mid0 >= mid1) {
    emit_clamped(q0, q1);
    return;
  }
  if (q0 < mid0) emit_clamped(q0, mid0);

  float uw[12];
  {
    float xw[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) xw[i] = __ldg(x_col + std::ptrdiff_t(mid0 - 5 + i) * stride);
    float pf0 = __ldg(x_col + std::ptrdiff_t(mid0 + 1) * stride);
    float pf1 = __ldg(x_col + std::ptrdiff_t(mid0 + 2) * stride);
    float pf2 = __ldg(x_col + std::ptrdiff_t(mid0 + 3) * stride);
    float pf3 = __ldg(x_col + std::ptrdiff_t(mid0 + 4) * stride);
    snake_up_pair(xw, sm_uf, a, ib, uw[0], uw[1]);
    auto advance = [&](float x_new, float& u0, float& u1) {
#pragma unroll
      for (int i = 0; i < 5; ++i) xw[i] = xw[i + 1];
      xw[5] = x_new;
      snake_up_pair(xw, sm_uf, a, ib, u0, u1);
    };
    advance(pf0, uw[2], uw[3]);
    advance(pf1, uw[4], uw[5]);
    advance(pf2, uw[6], uw[7]);
    advance(pf3, uw[8], uw[9]);

    int q = mid0;
    if (q + 2 <= mid1) {
      float cur0 = __ldg(x_col + std::ptrdiff_t(q + 5) * stride);
      float cur1 = __ldg(x_col + std::ptrdiff_t(q + 6) * stride);
      for (; q + 4 <= mid1; q += 2) {
        const float nxt0 = __ldg(x_col + std::ptrdiff_t(q + 7) * stride);
        const float nxt1 = __ldg(x_col + std::ptrdiff_t(q + 8) * stride);
        advance(cur0, uw[10], uw[11]);
        float out0 = 0.f;
#pragma unroll
        for (int f = 0; f < 12; ++f) out0 = fmaf(uw[f], sm_df[f], out0);
        l2::store_u32_cs(y_col + std::ptrdiff_t(q) * stride, __float_as_uint(out0));
#pragma unroll
        for (int i = 0; i < 10; ++i) uw[i] = uw[i + 2];

        advance(cur1, uw[10], uw[11]);
        float out1 = 0.f;
#pragma unroll
        for (int f = 0; f < 12; ++f) out1 = fmaf(uw[f], sm_df[f], out1);
        l2::store_u32_cs(y_col + std::ptrdiff_t(q + 1) * stride, __float_as_uint(out1));
#pragma unroll
        for (int i = 0; i < 10; ++i) uw[i] = uw[i + 2];
        cur0 = nxt0;
        cur1 = nxt1;
      }
      advance(cur0, uw[10], uw[11]);
      float out0 = 0.f;
#pragma unroll
      for (int f = 0; f < 12; ++f) out0 = fmaf(uw[f], sm_df[f], out0);
      l2::store_u32_cs(y_col + std::ptrdiff_t(q) * stride, __float_as_uint(out0));
#pragma unroll
      for (int i = 0; i < 10; ++i) uw[i] = uw[i + 2];

      advance(cur1, uw[10], uw[11]);
      float out1 = 0.f;
#pragma unroll
      for (int f = 0; f < 12; ++f) out1 = fmaf(uw[f], sm_df[f], out1);
      l2::store_u32_cs(y_col + std::ptrdiff_t(q + 1) * stride, __float_as_uint(out1));
#pragma unroll
      for (int i = 0; i < 10; ++i) uw[i] = uw[i + 2];
      q += 2;
    }
    for (; q < mid1; ++q) {
      advance(__ldg(x_col + std::ptrdiff_t(q + 5) * stride), uw[10], uw[11]);
      float out = 0.f;
#pragma unroll
      for (int f = 0; f < 12; ++f) out = fmaf(uw[f], sm_df[f], out);
      l2::store_u32_cs(y_col + std::ptrdiff_t(q) * stride, __float_as_uint(out));
#pragma unroll
      for (int i = 0; i < 10; ++i) uw[i] = uw[i + 2];
    }
  }
  if (mid1 < q1) emit_clamped(mid1, q1);
}

template <int kVcTile, int kTTile>
__global__ void __launch_bounds__(k_audio_block, 4)
alias_free_snake_vec4_kernel(Act x, const float* __restrict__ up_filter, const float* __restrict__ down_filter,
                             const float* __restrict__ alpha, const float* __restrict__ inv_beta, Act y) {
  static_assert(kVcTile * kTTile == k_audio_block);
  constexpr int kXRows = kTTile + 10;
  constexpr int kUpRows = 2 * kTTile + 10;
  __shared__ float4 sm_x[kXRows][kVcTile];
  __shared__ float4 sm_up[kUpRows][kVcTile];
  __shared__ float sm_uf[12], sm_df[12];
  __shared__ float4 sm_a[kVcTile], sm_ib[kVcTile];

  const int tid = int(threadIdx.x);
  const int vcols = x.cols >> 2;
  const int q0 = int(blockIdx.x) * kTTile;
  const int vc0 = int(blockIdx.y) * kVcTile;
  const int s = int(blockIdx.z);
  const int up_rows = x.rows * 2;

  if (tid < 12) {
    sm_uf[tid] = up_filter[tid];
    sm_df[tid] = down_filter[tid];
  }
  if (tid < kVcTile && vc0 + tid < vcols) {
    sm_a[tid] = __ldg(reinterpret_cast<const float4*>(alpha) + vc0 + tid);
    sm_ib[tid] = __ldg(reinterpret_cast<const float4*>(inv_beta) + vc0 + tid);
  }

  const auto* x_base = reinterpret_cast<const uint4*>(x.at(s));
  for (int i = tid; i < kXRows * kVcTile; i += k_audio_block) {
    const int xr = i / kVcTile;
    const int vc_loc = i - xr * kVcTile;
    const int vc = vc0 + vc_loc;
    if (vc < vcols) {
      const int row = min(max(q0 - 5 + xr, 0), x.rows - 1);
      sm_x[xr][vc_loc] = as_f4(__ldg(x_base + std::size_t(row) * vcols + vc));
    }
  }
  __syncthreads();

  const int u0 = 2 * q0 - 5;
  for (int i = tid; i < kUpRows * kVcTile; i += k_audio_block) {
    const int ur = i / kVcTile;
    const int vc_loc = i - ur * kVcTile;
    if (vc0 + vc_loc < vcols) {
      const int u = min(max(u0 + ur, 0), up_rows - 1);
      const int q = u >> 1;
      float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
      if ((u & 1) == 0) {
#pragma unroll
        for (int idx = 0; idx < 6; ++idx) {
          const int f = 2 * idx + 1;
          const float w = sm_uf[f];
          const int row = min(max(q + (5 - f) / 2, 0), x.rows - 1);
          const float4 v = sm_x[row - (q0 - 5)][vc_loc];
          sum.x = fmaf(v.x, w, sum.x);
          sum.y = fmaf(v.y, w, sum.y);
          sum.z = fmaf(v.z, w, sum.z);
          sum.w = fmaf(v.w, w, sum.w);
        }
      } else {
#pragma unroll
        for (int idx = 0; idx < 6; ++idx) {
          const float w = sm_uf[2 * idx];
          const int row = min(max(q + 3 - idx, 0), x.rows - 1);
          const float4 v = sm_x[row - (q0 - 5)][vc_loc];
          sum.x = fmaf(v.x, w, sum.x);
          sum.y = fmaf(v.y, w, sum.y);
          sum.z = fmaf(v.z, w, sum.z);
          sum.w = fmaf(v.w, w, sum.w);
        }
      }
      const float4 a = sm_a[vc_loc];
      const float4 ib = sm_ib[vc_loc];
      sm_up[ur][vc_loc] =
          make_float4(snake_eval(sum.x * 2.f, a.x, ib.x), snake_eval(sum.y * 2.f, a.y, ib.y),
                      snake_eval(sum.z * 2.f, a.z, ib.z), snake_eval(sum.w * 2.f, a.w, ib.w));
    }
  }
  __syncthreads();

  const int q_loc = tid / kVcTile;
  const int vc_loc = tid - q_loc * kVcTile;
  const int q_out = q0 + q_loc;
  const int vc = vc0 + vc_loc;
  if (q_out < y.rows && vc < vcols) {
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    const int ur0 = 2 * q_loc;
#pragma unroll
    for (int f = 0; f < 12; ++f) {
      const float w = sm_df[f];
      const float4 v = sm_up[ur0 + f][vc_loc];
      sum.x = fmaf(v.x, w, sum.x);
      sum.y = fmaf(v.y, w, sum.y);
      sum.z = fmaf(v.z, w, sum.z);
      sum.w = fmaf(v.w, w, sum.w);
    }
    l2::st16<l2::Evict::first>(reinterpret_cast<uint4*>(y.at(s, q_out)) + vc, as_u4(sum),
                               l2::policy<l2::Evict::first>());
  }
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

void launch_alias_free_snake(Act x, const float* up_filter, const float* down_filter, const float* alpha,
                             const float* inv_beta, Act y, cudaStream_t stream) {
  if (x.rows <= 0 || x.cols <= 0) return;
  TELA_CHECK(x.data != nullptr && y.data != nullptr && up_filter != nullptr && down_filter != nullptr &&
                 alpha != nullptr && inv_beta != nullptr && x.data != y.data,
             "audio_vae::alias_free_snake: non-null distinct x/y and parameter pointers required");
  if (x.rows != y.rows || x.cols != y.cols || (x.cols & 3) != 0 || !aligned16(x.at(0)) || !aligned16(y.at(0)) ||
      !aligned16(alpha) || !aligned16(inv_beta))
    throw std::invalid_argument("audio_vae::alias_free_snake: matching dims, cols%4==0, 16-byte alignment required");
  const bool use_slide = kernels::device_l2_bytes() < (16ull << 20);
  if (use_slide && (x.cols & 31) == 0) {
    auto launch_slide = [&]<int kBlockC>() {
      const int c_blocks = div_up(x.cols, kBlockC);
      const int target_ctas = std::max(1, kernels::device_sm_count()) * 8;
      const int t_blocks = std::max(1, std::min(div_up(x.rows, 64), div_up(target_ctas, c_blocks * k_streams)));
      const dim3 grid{static_cast<unsigned>(t_blocks), static_cast<unsigned>(c_blocks), static_cast<unsigned>(k_streams)};
      snake_slide_kernel<kBlockC><<<grid, kBlockC, 0, stream>>>(
          x, up_filter, down_filter, alpha, inv_beta, y);
    };
    if ((x.cols & 127) == 0) launch_slide.template operator()<128>();
    else if ((x.cols & 63) == 0) launch_slide.template operator()<64>();
    else launch_slide.template operator()<32>();
  } else {
    const int vcols = x.cols >> 2;
    auto launch = [&]<int kVcTile, int kTTile>() {
      const dim3 grid(unsigned(div_up(x.rows, kTTile)), unsigned(div_up(vcols, kVcTile)), unsigned(k_streams));
      alias_free_snake_vec4_kernel<kVcTile, kTTile><<<grid, k_audio_block, 0, stream>>>(
          x, up_filter, down_filter, alpha, inv_beta, y);
    };
    if (vcols >= 8) launch.template operator()<8, 32>();
    else if (vcols >= 4) launch.template operator()<4, 64>();
    else if (vcols >= 2) launch.template operator()<2, 128>();
    else launch.template operator()<1, 256>();
  }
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
