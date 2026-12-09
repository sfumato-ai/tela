#include "models/seedvr2/kernels/vae_ops.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/launch.cuh"
#include "kernels/common/reduce.cuh"

#include <cstddef>
#include <cstdint>

namespace h3::models::seedvr2::vae_ops {
namespace {

constexpr int k_threads = 256;

__global__ void rgb_u8_to_bf16_pad_kernel(const std::uint8_t* __restrict__ rgb_u8, __nv_bfloat16* __restrict__ out_bf16,
                                          int t_in, int h_in, int w_in, int t_pad, int h_pad, int w_pad) {
  const std::size_t total = std::size_t(t_pad) * h_pad * w_pad * 3;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % 3);
  std::size_t rem = idx / 3;
  const int x = int(rem % w_pad);
  rem /= w_pad;
  const int y = int(rem % h_pad);
  const int f = int(rem / h_pad);

  float v = -1.0f;
  if (y < h_in && x < w_in) {
    const int src_f = (f < t_in) ? f : (t_in - 1);
    const std::size_t s_off = ((std::size_t(src_f) * h_in + y) * w_in + x) * 3 + c;
    v = (float(rgb_u8[s_off]) * (1.0f / 255.0f)) * 2.0f - 1.0f;
  }
  out_bf16[idx] = from_f32<__nv_bfloat16>(v);
}

__global__ void bf16_to_f32_crop_kernel(const __nv_bfloat16* __restrict__ in_bf16, float* __restrict__ out_f32,
                                        int t_out, int h_pad, int w_pad, int h_out, int w_out) {
  const std::size_t total = std::size_t(t_out) * h_out * w_out * 3;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % 3);
  std::size_t rem = idx / 3;
  const int x = int(rem % w_out);
  rem /= w_out;
  const int y = int(rem % h_out);
  const int f = int(rem / h_out);

  const std::size_t s_off = ((std::size_t(f) * h_pad + y) * w_pad + x) * 3 + c;
  out_f32[idx] = to_f32(in_bf16[s_off]);
}

__global__ void f32_to_rgb_u8_kernel(const float* __restrict__ in_f32, std::uint8_t* __restrict__ out_u8, int t,
                                     int h_in, int w_in, int h_out, int w_out) {
  const std::size_t total = std::size_t(t) * h_out * w_out * 3;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % 3);
  std::size_t rem = idx / 3;
  const int x = int(rem % w_out);
  rem /= w_out;
  const int y = int(rem % h_out);
  const int f = int(rem / h_out);

  const std::size_t s_off = ((std::size_t(f) * h_in + y) * w_in + x) * 3 + c;
  const float u01 = fminf(fmaxf((in_f32[s_off] + 1.0f) * 0.5f, 0.0f), 1.0f);
  out_u8[idx] = static_cast<std::uint8_t>(rintf(u01 * 255.0f));
}

__global__ void split_latent_mean_scale_kernel(const __nv_bfloat16* __restrict__ enc_out, float* __restrict__ lat_cthw,
                                               int t_lat, int h_lat, int w_lat, float scale) {
  const std::size_t total = std::size_t(16) * t_lat * h_lat * w_lat;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int x = int(idx % w_lat);
  std::size_t rem = idx / w_lat;
  const int y = int(rem % h_lat);
  rem /= h_lat;
  const int f = int(rem % t_lat);
  const int c = int(rem / t_lat);

  const std::size_t s_off = ((std::size_t(f) * h_lat + y) * w_lat + x) * 32 + c;
  lat_cthw[idx] = to_f32(enc_out[s_off]) * scale;
}

__global__ void unscale_latent_to_ndhwc_kernel(const float* __restrict__ lat_cthw, __nv_bfloat16* __restrict__ dst,
                                               int t_lat, int h_lat, int w_lat, float inv_scale) {
  const std::size_t total = std::size_t(t_lat) * h_lat * w_lat * 16;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx & 15u);
  std::size_t rem = idx >> 4;
  const int x = int(rem % w_lat);
  rem /= w_lat;
  const int y = int(rem % h_lat);
  const int f = int(rem / h_lat);

  const std::size_t s_off = ((std::size_t(c) * t_lat + f) * h_lat + y) * w_lat + x;
  dst[idx] = from_f32<__nv_bfloat16>(lat_cthw[s_off] * inv_scale);
}

__global__ void pixel_shuffle_3d_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                        int frames_out, int h, int w, int channels, int tr, bool drop_head) {
  const int h_out = h << 1;
  const int w_out = w << 1;
  const std::size_t total = std::size_t(frames_out) * h_out * w_out * channels;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % channels);
  std::size_t rem = idx / channels;
  const int ox = int(rem % w_out);
  rem /= w_out;
  const int oy = int(rem % h_out);
  const int of = int(rem / h_out);

  const int ih = oy >> 1;
  const int iw = ox >> 1;
  const int si = oy & 1;
  const int sj = ox & 1;

  int in_f = 0;
  int t_phase = 0;
  if (tr == 1) {
    in_f = of;
    t_phase = 0;
  } else if (drop_head) {
    if (of == 0) {
      in_f = 0;
      t_phase = 0;
    } else {
      const int shifted = of + 1;
      in_f = shifted >> 1;
      t_phase = shifted & 1;
    }
  } else {
    in_f = of >> 1;
    t_phase = of & 1;
  }

  const int in_ch_stride = 4 * tr * channels;
  const int in_c = (((si * 2 + sj) * tr) + t_phase) * channels + c;
  const std::size_t s_off = ((std::size_t(in_f) * h + ih) * w + iw) * in_ch_stride + in_c;
  dst[idx] = src[s_off];
}

__global__ void collapse_t1_kernel(const __nv_bfloat16* __restrict__ w0, const __nv_bfloat16* __restrict__ w1,
                                   const __nv_bfloat16* __restrict__ w2, __nv_bfloat16* __restrict__ out,
                                   std::size_t elems) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < elems) out[i] = from_f32<__nv_bfloat16>(to_f32(w0[i]) + to_f32(w1[i]) + to_f32(w2[i]));
}

__global__ void f32_bias_to_bf16_kernel(const float* __restrict__ src, const float* __restrict__ bias,
                                        const __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ dst,
                                        std::size_t total, int cols) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  float v = src[i];
  if (bias != nullptr) v += bias[i % cols];
  if (residual != nullptr) v += to_f32(residual[i]);
  dst[i] = from_f32<__nv_bfloat16>(v);
}

__global__ void softmax_rows_kernel(const float* __restrict__ scores, __nv_bfloat16* __restrict__ probs, int cols,
                                    float scale) {
  const int row = int(blockIdx.x);
  const float* src = scores + std::size_t(row) * cols;
  __nv_bfloat16* dst = probs + std::size_t(row) * cols;

  float local_max = -1e30f;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) local_max = fmaxf(local_max, src[c] * scale);
  __shared__ float s_buf[k_threads / 32];
  const float row_max = kernels::block_reduce_max<k_threads>(local_max, s_buf);

  float local_sum = 0.0f;
  for (int c = int(threadIdx.x); c < cols; c += k_threads) local_sum += expf(src[c] * scale - row_max);
  const float row_sum = kernels::block_reduce_sum<k_threads>(local_sum, s_buf);
  const float inv = 1.0f / fmaxf(row_sum, 1e-30f);

  for (int c = int(threadIdx.x); c < cols; c += k_threads)
    dst[c] = from_f32<__nv_bfloat16>(expf(src[c] * scale - row_max) * inv);
}

}

void rgb_u8_to_bf16_pad(const std::uint8_t* rgb_u8, __nv_bfloat16* out_bf16, int t_in, int h_in, int w_in, int t_pad,
                        int h_pad, int w_pad, cudaStream_t stream) {
  H3_CHECK(rgb_u8 && out_bf16 && t_in > 0 && h_in > 0 && w_in > 0 && t_pad >= t_in && h_pad >= h_in && w_pad >= w_in,
           "seedvr2::rgb_u8_to_bf16_pad: invalid args");
  const std::size_t total = std::size_t(t_pad) * h_pad * w_pad * 3;
  rgb_u8_to_bf16_pad_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      rgb_u8, out_bf16, t_in, h_in, w_in, t_pad, h_pad, w_pad);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_to_f32_crop(const __nv_bfloat16* in_bf16, float* out_f32, int t_out, int h_pad, int w_pad, int h_out,
                      int w_out, cudaStream_t stream) {
  H3_CHECK(in_bf16 && out_f32 && t_out > 0 && h_out > 0 && w_out > 0 && h_pad >= h_out && w_pad >= w_out,
           "seedvr2::bf16_to_f32_crop: invalid args");
  const std::size_t total = std::size_t(t_out) * h_out * w_out * 3;
  bf16_to_f32_crop_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      in_bf16, out_f32, t_out, h_pad, w_pad, h_out, w_out);
  CUDA_CHECK(cudaGetLastError());
}

void f32_to_rgb_u8(const float* in_f32, std::uint8_t* out_u8, int t, int h_in, int w_in, int h_out, int w_out,
                   cudaStream_t stream) {
  H3_CHECK(in_f32 && out_u8 && t > 0 && h_out > 0 && w_out > 0 && h_in >= h_out && w_in >= w_out,
           "seedvr2::f32_to_rgb_u8: invalid args");
  const std::size_t total = std::size_t(t) * h_out * w_out * 3;
  f32_to_rgb_u8_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      in_f32, out_u8, t, h_in, w_in, h_out, w_out);
  CUDA_CHECK(cudaGetLastError());
}

void split_latent_mean_scale(const __nv_bfloat16* enc_out_ndhwc, float* lat_cthw, int t_lat, int h_lat, int w_lat,
                             float scale, cudaStream_t stream) {
  H3_CHECK(enc_out_ndhwc && lat_cthw && t_lat > 0 && h_lat > 0 && w_lat > 0,
           "seedvr2::split_latent_mean_scale: invalid args");
  const std::size_t total = std::size_t(16) * t_lat * h_lat * w_lat;
  split_latent_mean_scale_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      enc_out_ndhwc, lat_cthw, t_lat, h_lat, w_lat, scale);
  CUDA_CHECK(cudaGetLastError());
}

void unscale_latent_to_ndhwc(const float* lat_cthw, __nv_bfloat16* dst_ndhwc, int t_lat, int h_lat, int w_lat,
                             float inv_scale, cudaStream_t stream) {
  H3_CHECK(lat_cthw && dst_ndhwc && t_lat > 0 && h_lat > 0 && w_lat > 0,
           "seedvr2::unscale_latent_to_ndhwc: invalid args");
  const std::size_t total = std::size_t(t_lat) * h_lat * w_lat * 16;
  unscale_latent_to_ndhwc_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      lat_cthw, dst_ndhwc, t_lat, h_lat, w_lat, inv_scale);
  CUDA_CHECK(cudaGetLastError());
}

void pixel_shuffle_3d(const __nv_bfloat16* src, __nv_bfloat16* dst, int frames, int h, int w, int channels,
                      int temporal_ratio, bool drop_head, cudaStream_t stream) {
  H3_CHECK(src && dst && frames > 0 && h > 0 && w > 0 && channels > 0 && (temporal_ratio == 1 || temporal_ratio == 2),
           "seedvr2::pixel_shuffle_3d: invalid args");
  const int frames_out = frames * temporal_ratio - (temporal_ratio == 2 && drop_head ? 1 : 0);
  H3_CHECK(frames_out > 0, "seedvr2::pixel_shuffle_3d: non-positive frames_out");
  const std::size_t total = std::size_t(frames_out) * (h << 1) * (w << 1) * channels;
  pixel_shuffle_3d_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      src, dst, frames_out, h, w, channels, temporal_ratio, temporal_ratio == 2 && drop_head);
  CUDA_CHECK(cudaGetLastError());
}

void collapse_temporal_weights_t1(const __nv_bfloat16* w_3d, __nv_bfloat16* w_2d, std::size_t elems_per_dt,
                                  cudaStream_t stream) {
  H3_CHECK(w_3d && w_2d && elems_per_dt > 0, "seedvr2::collapse_temporal_weights_t1: invalid args");
  collapse_t1_kernel<<<blocks_for(elems_per_dt, k_threads), k_threads, 0, stream>>>(
      w_3d, w_3d + elems_per_dt, w_3d + 2 * elems_per_dt, w_2d, elems_per_dt);
  CUDA_CHECK(cudaGetLastError());
}

void f32_bias_to_bf16(const float* src, const float* bias, const __nv_bfloat16* residual, __nv_bfloat16* dst, int rows,
                      int cols, cudaStream_t stream) {
  H3_CHECK(src && dst && rows > 0 && cols > 0, "seedvr2::f32_bias_to_bf16: invalid args");
  const std::size_t total = std::size_t(rows) * cols;
  f32_bias_to_bf16_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(src, bias, residual, dst, total,
                                                                                   cols);
  CUDA_CHECK(cudaGetLastError());
}

void softmax_rows_f32_to_bf16(const float* scores, __nv_bfloat16* probs, int rows, int cols, float scale,
                              cudaStream_t stream) {
  H3_CHECK(scores && probs && rows > 0 && cols > 0, "seedvr2::softmax_rows_f32_to_bf16: invalid args");
  softmax_rows_kernel<<<static_cast<unsigned>(rows), k_threads, 0, stream>>>(scores, probs, cols, scale);
  CUDA_CHECK(cudaGetLastError());
}

}
