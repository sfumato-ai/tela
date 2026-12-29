#include "models/wan_vae/kernels/vae_kernels.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/reduce.cuh"

#include <cmath>

namespace tela::wan_vae::kernels {

namespace {

constexpr int k_threads = 256;

__global__ void rms_scale_kernel(const __half* __restrict__ x, int channels, int in_stride,
                                 const __half* __restrict__ gamma, bool silu, int out_stride,
                                 __half* __restrict__ out) {
  const __half* row = x + std::size_t(blockIdx.x) * in_stride;
  __half* dst = out + std::size_t(blockIdx.x) * out_stride;

  float local = 0.f;
  for (int c = int(threadIdx.x); c < channels; c += k_threads) {
    const float v = __half2float(row[c]);
    local += v * v;
  }
  __shared__ float shared[k_threads / 32];
  const float total = tela::kernels::block_reduce_sum<k_threads>(local, shared);
  const float scale = sqrtf(float(channels)) / fmaxf(sqrtf(total), 1e-12f);

  for (int c = int(threadIdx.x); c < out_stride; c += k_threads) {
    if (c >= channels) {
      dst[c] = __float2half_rn(0.f);
      continue;
    }
    float v = __half2float(row[c]) * scale * __half2float(gamma[c]);
    if (silu) v = v / (1.f + __expf(-v));
    dst[c] = __float2half_rn(v);
  }
}

__global__ void avg_down_kernel(const __half* __restrict__ x, int height, int width, int in_channels,
                                int in_stride, int out_channels, int out_stride, int factor_s, int factor_t,
                                int group_size, __half* __restrict__ out) {
  const int out_h = height / factor_s, out_w = width / factor_s;
  const int total = out_h * out_w * out_stride;
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i >= total) return;

  const int oc = i % out_stride;
  const int pixel = i / out_stride;
  const int ow = pixel % out_w, oh = pixel / out_w;
  if (oc >= out_channels) {
    out[i] = __float2half_rn(0.f);
    return;
  }

  const int factor = factor_t * factor_s * factor_s;
  float sum = 0.f;
  for (int g = 0; g < group_size; ++g) {
    const int e = oc * group_size + g;
    const int c = e / factor, rest = e % factor;
    const int it = rest / (factor_s * factor_s);
    const int ih = (rest / factor_s) % factor_s, iw = rest % factor_s;
    if (it != factor_t - 1 || c >= in_channels) continue;
    const std::size_t src = (std::size_t(oh * factor_s + ih) * width + std::size_t(ow * factor_s + iw)) *
                                std::size_t(in_stride) + std::size_t(c);
    sum += __half2float(x[src]);
  }
  out[i] = __float2half_rn(sum / float(group_size));
}

__global__ void dup_up_kernel(const __half* __restrict__ x, int height, int width, int in_channels,
                              int in_stride, int out_channels, int out_stride, int factor_s, int factor_t,
                              int repeats, __half* __restrict__ out) {
  const int out_h = height * factor_s, out_w = width * factor_s;
  const int total = out_h * out_w * out_stride;
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i >= total) return;

  const int oc = i % out_stride;
  const int pixel = i / out_stride;
  const int ow = pixel % out_w, oh = pixel / out_w;
  if (oc >= out_channels) {
    out[i] = __float2half_rn(0.f);
    return;
  }

  const int factor = factor_t * factor_s * factor_s;
  const int ih = oh % factor_s, iw = ow % factor_s;
  const int e = oc * factor + (factor_t - 1) * factor_s * factor_s + ih * factor_s + iw;
  const int c = e / repeats;
  if (c >= in_channels) {
    out[i] = __float2half_rn(0.f);
    return;
  }
  const std::size_t src =
      (std::size_t(oh / factor_s) * width + std::size_t(ow / factor_s)) * std::size_t(in_stride) + std::size_t(c);
  out[i] = x[src];
}

__global__ void upsample2x_kernel(const __half* __restrict__ x, int height, int width, int channels,
                                  int in_stride, int out_stride, __half* __restrict__ out) {
  const int out_w = width * 2;
  const int total = height * 2 * out_w * out_stride;
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i >= total) return;

  const int c = i % out_stride;
  const int pixel = i / out_stride;
  const int ow = pixel % out_w, oh = pixel / out_w;
  if (c >= channels) {
    out[i] = __float2half_rn(0.f);
    return;
  }
  out[i] = x[(std::size_t(oh / 2) * width + std::size_t(ow / 2)) * std::size_t(in_stride) + std::size_t(c)];
}

__global__ void add_kernel(const __half* __restrict__ residual, int channels, int residual_stride,
                           int out_stride, __half* __restrict__ out) {
  const int c = int(blockIdx.y) * k_threads + int(threadIdx.x);
  if (c >= channels) return;
  const std::size_t pixel = blockIdx.x;
  __half* dst = out + pixel * std::size_t(out_stride) + std::size_t(c);
  const __half* src = residual + pixel * std::size_t(residual_stride) + std::size_t(c);
  *dst = __float2half_rn(__half2float(*dst) + __half2float(*src));
}

__global__ void softmax_kernel(float* __restrict__ scores, int cols) {
  float* row = scores + std::size_t(blockIdx.x) * cols;
  __shared__ float shared[k_threads / 32];

  float peak = -INFINITY;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) peak = fmaxf(peak, row[c]);
  const float top = tela::kernels::block_reduce_max<k_threads>(peak, shared);

  float sum = 0.f;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) {
    const float e = __expf(row[c] - top);
    row[c] = e;
    sum += e;
  }
  const float inv = 1.f / tela::kernels::block_reduce_sum<k_threads>(sum, shared);
  for (int c = int(threadIdx.x); c < cols; c += k_threads) row[c] *= inv;
}

__global__ void narrow_kernel(const float* __restrict__ x, std::size_t count, __half* __restrict__ out) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i < count) out[i] = __float2half_rn(x[i]);
}

__global__ void pack_image_kernel(const std::uint8_t* __restrict__ rgb, int pixels, int channels, int stride,
                                  __half* __restrict__ out) {
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i >= pixels * stride) return;
  const int c = i % stride, pixel = i / stride;
  float v = 0.f;
  if (c < 3) v = float(rgb[std::size_t(pixel) * 3 + std::size_t(c)]) * (2.f / 255.f) - 1.f;
  else if (c < channels) v = 1.f;  // the opaque alpha an RGB source stands in for
  out[i] = __float2half_rn(v);
}

__global__ void unpack_image_kernel(const __half* __restrict__ x, int pixels, int stride,
                                    std::uint8_t* __restrict__ rgb) {
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i >= pixels * 3) return;
  const int c = i % 3, pixel = i / 3;
  const float v = __half2float(x[std::size_t(pixel) * std::size_t(stride) + std::size_t(c)]);
  const float clamped = fminf(fmaxf(v, -1.f), 1.f);
  rgb[i] = static_cast<std::uint8_t>(__float2int_rn((clamped + 1.f) * (255.f / 2.f)));
}

__global__ void latent_out_kernel(const __half* __restrict__ moments, int pixels, int z_dim, int stride,
                                  const float* __restrict__ mean, const float* __restrict__ inv_std,
                                  float* __restrict__ latent) {
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i >= pixels * z_dim) return;
  const int c = i % z_dim, pixel = i / z_dim;
  const float v = __half2float(moments[std::size_t(pixel) * std::size_t(stride) + std::size_t(c)]);
  latent[std::size_t(c) * std::size_t(pixels) + std::size_t(pixel)] = (v - mean[c]) * inv_std[c];
}

__global__ void latent_in_kernel(const float* __restrict__ latent, int pixels, int z_dim,
                                 const float* __restrict__ mean, const float* __restrict__ std_dev, int stride,
                                 __half* __restrict__ out) {
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  if (i >= pixels * stride) return;
  const int c = i % stride, pixel = i / stride;
  if (c >= z_dim) {
    out[i] = __float2half_rn(0.f);
    return;
  }
  const float v = latent[std::size_t(c) * std::size_t(pixels) + std::size_t(pixel)];
  out[i] = __float2half_rn(v * std_dev[c] + mean[c]);
}

}

void rms_scale(const __half* x, int pixels, int channels, int in_stride, const __half* gamma, bool silu,
               int out_stride, __half* out, cudaStream_t stream) {
  if (pixels <= 0) return;
  rms_scale_kernel<<<pixels, k_threads, 0, stream>>>(x, channels, in_stride, gamma, silu, out_stride, out);
  CUDA_CHECK(cudaGetLastError());
}

void avg_down(const __half* x, int height, int width, int in_channels, int in_stride, int out_channels,
              int out_stride, int factor_s, int factor_t, __half* out, cudaStream_t stream) {
  const int factor = factor_t * factor_s * factor_s;
  TELA_CHECK(in_channels * factor % out_channels == 0,
           "wan_vae avg_down: " + std::to_string(in_channels) + " channels times " +
               std::to_string(factor) + " must divide by " + std::to_string(out_channels));
  const int total = (height / factor_s) * (width / factor_s) * out_stride;
  if (total <= 0) return;
  avg_down_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      x, height, width, in_channels, in_stride, out_channels, out_stride, factor_s, factor_t,
      in_channels * factor / out_channels, out);
  CUDA_CHECK(cudaGetLastError());
}

void dup_up(const __half* x, int height, int width, int in_channels, int in_stride, int out_channels,
            int out_stride, int factor_s, int factor_t, __half* out, cudaStream_t stream) {
  const int factor = factor_t * factor_s * factor_s;
  TELA_CHECK(out_channels * factor % in_channels == 0,
           "wan_vae dup_up: " + std::to_string(out_channels) + " channels times " +
               std::to_string(factor) + " must divide by " + std::to_string(in_channels));
  const int total = height * factor_s * width * factor_s * out_stride;
  if (total <= 0) return;
  dup_up_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      x, height, width, in_channels, in_stride, out_channels, out_stride, factor_s, factor_t,
      out_channels * factor / in_channels, out);
  CUDA_CHECK(cudaGetLastError());
}

void upsample2x(const __half* x, int height, int width, int channels, int in_stride, int out_stride,
                __half* out, cudaStream_t stream) {
  const int total = height * 2 * width * 2 * out_stride;
  if (total <= 0) return;
  upsample2x_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(x, height, width, channels,
                                                                           in_stride, out_stride, out);
  CUDA_CHECK(cudaGetLastError());
}

void add(const __half* residual, int pixels, int channels, int residual_stride, int out_stride, __half* out,
         cudaStream_t stream) {
  if (pixels <= 0 || channels <= 0) return;
  const dim3 grid(unsigned(pixels), unsigned(blocks_for(channels, k_threads)));
  add_kernel<<<grid, k_threads, 0, stream>>>(residual, channels, residual_stride, out_stride, out);
  CUDA_CHECK(cudaGetLastError());
}

void softmax(float* scores, int rows, int cols, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  softmax_kernel<<<rows, k_threads, 0, stream>>>(scores, cols);
  CUDA_CHECK(cudaGetLastError());
}

void narrow(const float* x, std::size_t count, __half* out, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t blocks = (count + k_threads - 1) / k_threads;
  narrow_kernel<<<unsigned(blocks), k_threads, 0, stream>>>(x, count, out);
  CUDA_CHECK(cudaGetLastError());
}

void pack_image(const std::uint8_t* rgb, int pixels, int channels, int stride, __half* out,
                cudaStream_t stream) {
  const int total = pixels * stride;
  if (total <= 0) return;
  pack_image_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(rgb, pixels, channels, stride, out);
  CUDA_CHECK(cudaGetLastError());
}

void unpack_image(const __half* x, int pixels, int stride, std::uint8_t* rgb, cudaStream_t stream) {
  const int total = pixels * 3;
  if (total <= 0) return;
  unpack_image_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(x, pixels, stride, rgb);
  CUDA_CHECK(cudaGetLastError());
}

void latent_out(const __half* moments, int pixels, int z_dim, int stride, const float* mean,
                const float* inv_std, float* latent, cudaStream_t stream) {
  const int total = pixels * z_dim;
  if (total <= 0) return;
  latent_out_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(moments, pixels, z_dim, stride,
                                                                           mean, inv_std, latent);
  CUDA_CHECK(cudaGetLastError());
}

void latent_in(const float* latent, int pixels, int z_dim, const float* mean, const float* std_dev, int stride,
               __half* out, cudaStream_t stream) {
  const int total = pixels * stride;
  if (total <= 0) return;
  latent_in_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(latent, pixels, z_dim, mean,
                                                                          std_dev, stride, out);
  CUDA_CHECK(cudaGetLastError());
}

}
