#include "core/check.h"
#include "core/math.h"
#include "models/text/config.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::text_encoder::vision_ops {

namespace {

constexpr int block_threads = 256;
constexpr int half_dim = vision_head_dim / 2;

__device__ int find_span(const std::int32_t* segs, int span_count, int r) {
  int lo = 0, hi = span_count - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (segs[mid] <= r) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

__device__ void patch_yx(int local_r, int grid_w, int& py, int& px) {
  const int mw_blocks = grid_w >> 1;
  const int b = local_r >> 2;
  const int bh = b / mw_blocks;
  const int bw = b % mw_blocks;
  py = (bh << 1) + ((local_r >> 1) & 1);
  px = (bw << 1) + (local_r & 1);
}

__device__ float sample_rgb(const std::uint8_t* rgb, int sh, int sw, int dh, int dw, int y, int x, int c) {
  if (sh == dh && sw == dw) return float(rgb[(std::size_t(y) * sw + x) * 3 + c]) * (1.0f / 255.0f);

  float sy = (float(y) + 0.5f) * float(sh) / float(dh) - 0.5f;
  float sx = (float(x) + 0.5f) * float(sw) / float(dw) - 0.5f;
  sy = fminf(fmaxf(sy, 0.0f), float(sh - 1));
  sx = fminf(fmaxf(sx, 0.0f), float(sw - 1));
  const int y0 = int(floorf(sy)), y1 = min(y0 + 1, sh - 1);
  const int x0 = int(floorf(sx)), x1 = min(x0 + 1, sw - 1);
  const float wy = sy - float(y0), wx = sx - float(x0);
  const float v00 = float(rgb[(std::size_t(y0) * sw + x0) * 3 + c]);
  const float v01 = float(rgb[(std::size_t(y0) * sw + x1) * 3 + c]);
  const float v10 = float(rgb[(std::size_t(y1) * sw + x0) * 3 + c]);
  const float v11 = float(rgb[(std::size_t(y1) * sw + x1) * 3 + c]);
  const float top = v00 + (v01 - v00) * wx;
  const float bot = v10 + (v11 - v10) * wx;
  return (top + (bot - top) * wy) * (1.0f / 255.0f);
}

__global__ void patchify_span_kernel(const std::uint8_t* rgb0, int h0, int w0, const std::uint8_t* rgb1, int h1, int w1,
                                     int grid_h, int grid_w, float* out) {
  const int r = blockIdx.x;
  int py = 0, px = 0;
  patch_yx(r, grid_w, py, px);
  const int y0 = py * patch;
  const int x0 = px * patch;
  const int dh = grid_h * patch;
  const int dw = grid_w * patch;
  float* row = out + std::size_t(r) * patch_cols;

  for (int k = threadIdx.x; k < patch_cols; k += block_threads) {
    const int c = k >> 9;
    const int t = (k >> 8) & 1;
    const int dy = (k >> 4) & 15;
    const int dx = k & 15;
    const float v = (t == 0) ? sample_rgb(rgb0, h0, w0, dh, dw, y0 + dy, x0 + dx, c)
                             : sample_rgb(rgb1, h1, w1, dh, dw, y0 + dy, x0 + dx, c);
    row[k] = (v - 0.5f) * 2.0f;
  }
}

__global__ void build_rope_kernel(const std::int32_t* segs, const int2* grids, int span_count, float2* rope) {
  const int r = blockIdx.x;
  const int j = threadIdx.x;
  if (j >= half_dim) return;
  const int s = find_span(segs, span_count, r);
  int py = 0, px = 0;
  patch_yx(r - segs[s], grids[s].y, py, px);
  const int k = (j < half_dim / 2) ? j : (j - half_dim / 2);
  const double inv = 1.0 / pow(double(vision_rope_theta), double(2 * k) / double(half_dim));
  const double angle = double(j < half_dim / 2 ? py : px) * inv;
  rope[std::size_t(r) * half_dim + j] = make_float2(float(cos(angle)), float(sin(angle)));
}

__global__ void add_pos_embed_kernel(const float* patch_out, const __nv_bfloat16* pos_table, const std::int32_t* segs,
                                     const int2* grids, int span_count, float* x) {
  const int r = blockIdx.x;
  const int s = find_span(segs, span_count, r);
  const int grid_h = grids[s].x, grid_w = grids[s].y;
  int py = 0, px = 0;
  patch_yx(r - segs[s], grid_w, py, px);

  const double fy = (py == grid_h - 1) ? double(pos_grid - 1) : double(py) * double(pos_grid - 1) / double(grid_h - 1);
  const double fx = (px == grid_w - 1) ? double(pos_grid - 1) : double(px) * double(pos_grid - 1) / double(grid_w - 1);
  const int h0 = min(int(floor(fy)), pos_grid - 1), h1 = min(h0 + 1, pos_grid - 1);
  const int w0 = min(int(floor(fx)), pos_grid - 1), w1 = min(w0 + 1, pos_grid - 1);
  const double dh = fy - double(h0), dw = fx - double(w0);
  const float wt00 = float((1.0 - dh) * (1.0 - dw));
  const float wt01 = float((1.0 - dh) * dw);
  const float wt10 = float(dh * (1.0 - dw));
  const float wt11 = float(dh * dw);

  const auto* p00 = reinterpret_cast<const __nv_bfloat162*>(pos_table + std::size_t(h0 * pos_grid + w0) * vision_hidden);
  const auto* p01 = reinterpret_cast<const __nv_bfloat162*>(pos_table + std::size_t(h0 * pos_grid + w1) * vision_hidden);
  const auto* p10 = reinterpret_cast<const __nv_bfloat162*>(pos_table + std::size_t(h1 * pos_grid + w0) * vision_hidden);
  const auto* p11 = reinterpret_cast<const __nv_bfloat162*>(pos_table + std::size_t(h1 * pos_grid + w1) * vision_hidden);
  const auto* src = reinterpret_cast<const float2*>(patch_out + std::size_t(r) * vision_hidden);
  auto* dst = reinterpret_cast<float2*>(x + std::size_t(r) * vision_hidden);

  for (int c = threadIdx.x; c < vision_hidden / 2; c += block_threads) {
    const float2 a = src[c];
    const float2 c00 = __bfloat1622float2(p00[c]);
    const float2 c01 = __bfloat1622float2(p01[c]);
    const float2 c10 = __bfloat1622float2(p10[c]);
    const float2 c11 = __bfloat1622float2(p11[c]);
    const float px0 = wt00 * c00.x + wt01 * c01.x + wt10 * c10.x + wt11 * c11.x;
    const float px1 = wt00 * c00.y + wt01 * c01.y + wt10 * c10.y + wt11 * c11.y;
    dst[c] = make_float2(a.x + px0, a.y + px1);
  }
}

__device__ float block_sum(float v, float* smem) {
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    float s = (threadIdx.x < (block_threads >> 5)) ? smem[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (threadIdx.x == 0) smem[0] = s;
  }
  __syncthreads();
  return smem[0];
}

template <int Cols, int PerThread = div_up(Cols / 4, block_threads)>
__global__ void __launch_bounds__(block_threads)
    layer_norm_kernel(const float* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias, float eps, float* out) {
  constexpr int vecs = Cols / 4;
  constexpr int per_thread = PerThread;
  __shared__ float smem[block_threads / 32];

  const auto* row_in = reinterpret_cast<const float4*>(x + std::size_t(blockIdx.x) * Cols);
  auto* row_out = reinterpret_cast<float4*>(out + std::size_t(blockIdx.x) * Cols);
  const auto* w4 = reinterpret_cast<const uint2*>(weight);
  const auto* b4 = reinterpret_cast<const uint2*>(bias);

  float4 vals[per_thread];
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < per_thread; ++i) {
    const int idx = threadIdx.x + i * block_threads;
    if (idx < vecs) {
      const float4 v = row_in[idx];
      vals[i] = v;
      sum += (v.x + v.y) + (v.z + v.w);
    }
  }
  const float mean = block_sum(sum, smem) * (1.0f / float(Cols));

  float var = 0.0f;
#pragma unroll
  for (int i = 0; i < per_thread; ++i) {
    const int idx = threadIdx.x + i * block_threads;
    if (idx < vecs) {
      const float dx = vals[i].x - mean;
      const float dy = vals[i].y - mean;
      const float dz = vals[i].z - mean;
      const float dw = vals[i].w - mean;
      var += (dx * dx + dy * dy) + (dz * dz + dw * dw);
    }
  }
  const float inv = rsqrtf(block_sum(var, smem) * (1.0f / float(Cols)) + eps);

#pragma unroll
  for (int i = 0; i < per_thread; ++i) {
    const int idx = threadIdx.x + i * block_threads;
    if (idx < vecs) {
      const uint2 wu = w4[idx], bu = b4[idx];
      const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
      const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&bu);
      const float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
      const float2 b0 = __bfloat1622float2(bp[0]), b1 = __bfloat1622float2(bp[1]);
      row_out[idx] = make_float4((vals[i].x - mean) * inv * w0.x + b0.x,
                                 (vals[i].y - mean) * inv * w0.y + b0.y,
                                 (vals[i].z - mean) * inv * w1.x + b1.x,
                                 (vals[i].w - mean) * inv * w1.y + b1.y);
    }
  }
}

template <bool IsTanh>
__device__ float gelu_val(float x) {
  if constexpr (IsTanh) {
    constexpr float k = 0.7978845608028654f;
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
  } else {
    constexpr float inv_sqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + erff(x * inv_sqrt2));
  }
}

template <bool IsTanh>
__global__ void gelu_inplace_kernel(float* x, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= vecs) return;
  auto* p = reinterpret_cast<float4*>(x);
  const float4 v = p[i];
  p[i] = make_float4(gelu_val<IsTanh>(v.x), gelu_val<IsTanh>(v.y), gelu_val<IsTanh>(v.z), gelu_val<IsTanh>(v.w));
}

__global__ void add_residual_kernel(float* x, const float* y, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= vecs) return;
  auto* xp = reinterpret_cast<float4*>(x);
  const auto* yp = reinterpret_cast<const float4*>(y);
  const float4 a = xp[i], b = yp[i];
  xp[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__global__ void widen_kernel(const __nv_bfloat16* src, float* dst, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= vecs) return;
  const uint2 u = reinterpret_cast<const uint2*>(src)[i];
  const auto* p = reinterpret_cast<const __nv_bfloat162*>(&u);
  const float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]);
  reinterpret_cast<float4*>(dst)[i] = make_float4(a.x, a.y, b.x, b.y);
}

}

void patchify_span(const std::uint8_t* rgb0, int h0, int w0, const std::uint8_t* rgb1, int h1, int w1, int grid_h,
                   int grid_w, float* out, cudaStream_t stream) {
  const int patches = grid_h * grid_w;
  if (patches == 0) return;
  patchify_span_kernel<<<patches, block_threads, 0, stream>>>(rgb0, h0, w0, rgb1, h1, w1, grid_h, grid_w, out);
  CUDA_CHECK(cudaGetLastError());
}

void build_rope(const std::int32_t* segs, const int2* grids, int span_count, int patches, float2* rope, cudaStream_t stream) {
  if (patches == 0) return;
  build_rope_kernel<<<patches, 64, 0, stream>>>(segs, grids, span_count, rope);
  CUDA_CHECK(cudaGetLastError());
}

void add_pos_embed(const float* patch_out, const __nv_bfloat16* pos_table, const std::int32_t* segs,
                   const int2* grids, int span_count, int patches, float* x, cudaStream_t stream) {
  if (patches == 0) return;
  add_pos_embed_kernel<<<patches, block_threads, 0, stream>>>(patch_out, pos_table, segs, grids, span_count, x);
  CUDA_CHECK(cudaGetLastError());
}

void layer_norm(const float* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias, int rows, int cols, float eps,
                float* out, cudaStream_t stream) {
  if (rows == 0) return;
  if (cols == vision_hidden) {
    layer_norm_kernel<vision_hidden><<<rows, block_threads, 0, stream>>>(x, weight, bias, eps, out);
  } else if (cols == merged_cols) {
    layer_norm_kernel<merged_cols><<<rows, block_threads, 0, stream>>>(x, weight, bias, eps, out);
  } else {
    throw std::invalid_argument("vision layer_norm: unsupported width " + std::to_string(cols));
  }
  CUDA_CHECK(cudaGetLastError());
}

void gelu_tanh(float* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  const std::size_t vecs = n / 4;
  gelu_inplace_kernel<true><<<blocks_for(vecs, block_threads), block_threads, 0, stream>>>(x, vecs);
  CUDA_CHECK(cudaGetLastError());
}

void gelu_exact(float* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  const std::size_t vecs = n / 4;
  gelu_inplace_kernel<false><<<blocks_for(vecs, block_threads), block_threads, 0, stream>>>(x, vecs);
  CUDA_CHECK(cudaGetLastError());
}

void add_residual(float* x, const float* y, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  const std::size_t vecs = n / 4;
  add_residual_kernel<<<blocks_for(vecs, block_threads), block_threads, 0, stream>>>(x, y, vecs);
  CUDA_CHECK(cudaGetLastError());
}

void widen_bf16(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  const std::size_t vecs = n / 4;
  widen_kernel<<<blocks_for(vecs, block_threads), block_threads, 0, stream>>>(src, dst, vecs);
  CUDA_CHECK(cudaGetLastError());
}

}
