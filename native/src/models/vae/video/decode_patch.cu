#include "models/vae/video/decode_common.cuh"

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/convrot.cuh"

#include <cstddef>

namespace h3::vae {
namespace {

__device__ __forceinline__ void rotate_group_256(float (&x)[8]) {
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    const float a0 = x[b], a1 = x[b + 2], a2 = x[b + 4], a3 = x[b + 6], s = (a0 + a1) + (a2 + a3);
    x[b] = s - 2.f * a3, x[b + 2] = s - 2.f * a2, x[b + 4] = s - 2.f * a1, x[b + 6] = s - 2.f * a0;
  }
#pragma unroll
  for (int j = 0; j < 8; j += 2) {
    const float p = x[j] + x[j + 1], s = p + __shfl_xor_sync(k_all_lanes, p, 16);
    const float oj = __shfl_xor_sync(k_all_lanes, x[j], 16), on = __shfl_xor_sync(k_all_lanes, x[j + 1], 16);
    x[j] = s - 2.f * on, x[j + 1] = s - 2.f * oj;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float t = x[j] + __shfl_xor_sync(k_all_lanes, x[j], 4), s = t + __shfl_xor_sync(k_all_lanes, t, 8);
    x[j] = s - 2.f * __shfl_xor_sync(k_all_lanes, x[j], 12);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float t = x[j] + __shfl_xor_sync(k_all_lanes, x[j], 1), s = t + __shfl_xor_sync(k_all_lanes, t, 2);
    x[j] = (s - 2.f * __shfl_xor_sync(k_all_lanes, x[j], 3)) * 0.0625f;
  }
}

__device__ __forceinline__ void rms_norm_rotate_quantize(float (&v)[8], float ss, const float* __restrict__ norm_w,
                                                         std::int8_t* __restrict__ dst_row,
                                                         float* __restrict__ scale_out, float (&wbuf_ss)[8],
                                                         float (&wbuf_peak)[8]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float total_ss = block_reduce_sum_8(ss, wbuf_ss);
  const float rstd = rsqrtf(total_ss * (1.f / float(k_dec_dim)) + k_dec_eps);

#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= rstd * norm_w[warp * 256 + lane + 32 * j];
  rotate_group_256(v);

  float peak = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) peak = fmaxf(peak, fabsf(v[j]));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(k_all_lanes, peak, off));
  if (lane == 0) wbuf_peak[warp] = peak;
  __syncthreads();
  float row_peak = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) row_peak = fmaxf(row_peak, wbuf_peak[w]);
  const float top = fmaxf(row_peak, 1e-30f), inv = 127.f / top;
  if (threadIdx.x == 0) *scale_out = top / 127.f;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    dst_row[warp * 256 + lane + 32 * j] = static_cast<std::int8_t>(fminf(127.f, fmaxf(-127.f, rintf(v[j] * inv))));
}

__device__ __forceinline__ void load_latent_tok24(const float* __restrict__ z, int b, int local_r, int num_patches,
                                                  bool apply_post_quant, const StaticWeights& sw,
                                                  float (&tok24)[k_latent_channels]) {
  const int tid = threadIdx.x;
  if (local_r < num_patches && tid < k_latent_channels) {
    const std::size_t tile_base = std::size_t(b) * k_latent_channels * num_patches;
    if (apply_post_quant) {
      float acc = sw.post_q_b[tid];
      const float* wrow = sw.post_q_w + tid * k_latent_channels;
      for (int c = 0; c < k_latent_channels; ++c)
        acc = fmaf(z[tile_base + std::size_t(c) * num_patches + local_r], wrow[c], acc);
      tok24[tid] = __half2float(__float2half_rn(acc));
    } else {
      tok24[tid] = z[tile_base + std::size_t(tid) * num_patches + local_r];
    }
  }
  __syncthreads();
}

__global__ void build_rope_kernel(int B, int T, int H, int W, float2* __restrict__ rope,
                                  std::int32_t* __restrict__ segs) {
  const int num_patches = T * H * W, rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (row <= B) segs[row] = row * rows_per_tile;
  if (row >= B * rows_per_tile) return;

  const int local_r = row % rows_per_tile;
  float2* out = rope + std::size_t(row) * k_dec_rope_pairs;
  if (local_r >= num_patches) {
    for (int j = 0; j < k_dec_rope_pairs; ++j) out[j] = float2{1.f, 0.f};
    return;
  }
  const float coords[3] = {2.f * ((float(local_r / (H * W)) + 0.5f) / float(T)) - 1.f,
                           2.f * ((float((local_r / W) % H) + 0.5f) / float(H)) - 1.f,
                           2.f * ((float(local_r % W) + 0.5f) / float(W)) - 1.f};
  constexpr float two_pi = 6.2831853071795864769f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float inv_f = powf(k_dec_rope_theta, -float(k) * 0.125f);
#pragma unroll
    for (int a = 0; a < 3; ++a) {
      float s, c;
      sincosf(two_pi * coords[a] * inv_f, &s, &c);
      out[a * 8 + k] = float2{c, s};
    }
  }
}

__global__ void __launch_bounds__(256)
embed_and_norm0_quant_kernel(const float* __restrict__ z, int T, int H, int W, bool apply_post_quant,
                             StaticWeights sw, __half* __restrict__ x_out, std::int8_t* __restrict__ q_codes,
                             float* __restrict__ q_scale) {
  const int num_patches = T * H * W, rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int row = blockIdx.x, b = row / rows_per_tile, local_r = row % rows_per_tile;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  __shared__ float tok24[k_latent_channels];
  load_latent_tok24(z, b, local_r, num_patches, apply_post_quant, sw, tok24);

  float v[8], ss = 0.f;
  __half* x_row = x_out + std::size_t(row) * k_dec_dim;
  if (local_r < num_patches) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ch = warp * 256 + lane + 32 * j;
      float acc = sw.x_emb_b[ch];
#pragma unroll
      for (int c = 0; c < k_latent_channels; ++c) acc = fmaf(tok24[c], sw.x_emb_w[std::size_t(c) * k_dec_dim + ch], acc);
      const __half h = __float2half_rn(acc);
      x_row[ch] = h;
      v[j] = __half2float(h);
      ss += v[j] * v[j];
    }
  } else if (local_r < num_patches + k_dec_reg_tokens) {
    const float* rt = sw.reg_tokens + std::size_t(local_r - num_patches) * k_dec_dim;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ch = warp * 256 + lane + 32 * j;
      const __half h = __float2half_rn(rt[ch]);
      x_row[ch] = h;
      v[j] = __half2float(h);
      ss += v[j] * v[j];
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      x_row[warp * 256 + lane + 32 * j] = __float2half_rn(0.f);
      v[j] = 0.f;
    }
  }

  __shared__ float wbuf_ss[8], wbuf_peak[8];
  rms_norm_rotate_quantize(v, ss, sw.norm1, q_codes + std::size_t(row) * k_dec_dim, q_scale + row, wbuf_ss, wbuf_peak);
}

template <int GroupSize>
__global__ void __launch_bounds__(256)
embed_and_norm0_quant_int4_kernel(const float* __restrict__ z, int T, int H, int W, bool apply_post_quant,
                                  StaticWeights sw, __half* __restrict__ x_out, std::uint8_t* __restrict__ q_codes,
                                  __half* __restrict__ q_scale_gn, int scale_stride) {
  constexpr int kLanes = GroupSize / 8;
  const int num_patches = T * H * W, rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int row = blockIdx.x, b = row / rows_per_tile, local_r = row % rows_per_tile;
  const int tid = threadIdx.x;
  const int grp = tid / kLanes, lane_in_grp = tid & (kLanes - 1), col0 = tid * 8;

  __shared__ float tok24[k_latent_channels];
  load_latent_tok24(z, b, local_r, num_patches, apply_post_quant, sw, tok24);

  float v[8], ss = 0.f;
  uint4 xvec;
  __half2* xh2 = reinterpret_cast<__half2*>(&xvec);
  if (local_r < num_patches) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ch = col0 + j;
      float acc = sw.x_emb_b[ch];
#pragma unroll
      for (int c = 0; c < k_latent_channels; ++c) acc = fmaf(tok24[c], sw.x_emb_w[std::size_t(c) * k_dec_dim + ch], acc);
      v[j] = __half2float(__float2half_rn(acc));
      ss += v[j] * v[j];
    }
  } else if (local_r < num_patches + k_dec_reg_tokens) {
    const float* rt = sw.reg_tokens + std::size_t(local_r - num_patches) * k_dec_dim + col0;
    const float4 a = *reinterpret_cast<const float4*>(rt), c4 = *reinterpret_cast<const float4*>(rt + 4);
    const float tmp[8] = {a.x, a.y, a.z, a.w, c4.x, c4.y, c4.z, c4.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = __half2float(__float2half_rn(tmp[j]));
      ss += v[j] * v[j];
    }
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = 0.f;
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) xh2[i] = __float22half2_rn({v[2 * i], v[2 * i + 1]});
  reinterpret_cast<uint4*>(x_out + std::size_t(row) * k_dec_dim)[tid] = xvec;

  __shared__ float wbuf[8];
  const float total_ss = block_reduce_sum_8(ss, wbuf);
  const float rstd = rsqrtf(total_ss * (1.f / float(k_dec_dim)) + k_dec_eps);

  const float4 n0 = *reinterpret_cast<const float4*>(sw.norm1 + col0);
  const float4 n1 = *reinterpret_cast<const float4*>(sw.norm1 + col0 + 4);
  const float nw[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= rstd * nw[j];
  walsh_hadamard_w4<GroupSize>(v, lane_in_grp);
  __half sh;
  const std::uint32_t packed = pack_int4_group<GroupSize>(v, 1.0f, sh);
  reinterpret_cast<std::uint32_t*>(q_codes + std::size_t(row) * (k_dec_dim / 2))[tid] = packed;
  if (lane_in_grp == 0) q_scale_gn[std::size_t(grp) * scale_stride + row] = sh;
}

__global__ void __launch_bounds__(256)
layernorm_patches_kernel(const __half* __restrict__ x, int num_patches, int rows_per_tile,
                         const float* __restrict__ weight, const float* __restrict__ bias, __half* __restrict__ out) {
  const int dst_row = blockIdx.x;
  const int src_row = (dst_row / num_patches) * rows_per_tile + (dst_row % num_patches);
  const int tid = threadIdx.x, c0 = tid * 8;
  const uint4 xraw = reinterpret_cast<const uint4*>(x + std::size_t(src_row) * k_dec_dim)[tid];
  const auto* xh2 = reinterpret_cast<const __half2*>(&xraw);
  float vals[8], sum = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(xh2[i]);
    vals[2 * i] = f.x, vals[2 * i + 1] = f.y, sum += f.x + f.y;
  }

  __shared__ float wbuf_sum[8], wbuf_var[8];
  const float mean = block_reduce_sum_8(sum, wbuf_sum) * (1.f / float(k_dec_dim));

  float var = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float d = vals[i] - mean;
    var += d * d;
  }
  const float total_var = block_reduce_sum_8(var, wbuf_var);
  const float rstd = rsqrtf(total_var * (1.f / float(k_dec_dim)) + k_dec_eps);

  const float4 w0 = *reinterpret_cast<const float4*>(weight + c0), w1 = *reinterpret_cast<const float4*>(weight + c0 + 4);
  const float4 b0 = *reinterpret_cast<const float4*>(bias + c0), b1 = *reinterpret_cast<const float4*>(bias + c0 + 4);
  const float gw[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
  const float gb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
  uint4 ovec;
  auto* oh2 = reinterpret_cast<__half2*>(&ovec);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    oh2[i] = __float22half2_rn({fmaf((vals[2 * i] - mean) * rstd, gw[2 * i], gb[2 * i]),
                                fmaf((vals[2 * i + 1] - mean) * rstd, gw[2 * i + 1], gb[2 * i + 1])});
  reinterpret_cast<uint4*>(out + std::size_t(dst_row) * k_dec_dim)[tid] = ovec;
}

__global__ void unpatchify_kept_fp16_kernel(const float* __restrict__ proj, const float* __restrict__ bias,
                                            const int* __restrict__ kept_frames, int kept_count, int n_tiles, int T,
                                            int H, int W, __half* __restrict__ out, int t_off, int t_cnt) {
  const int Hp = H * k_vae_ratio, Wp = W * k_vae_ratio;
  const std::size_t total = std::size_t(n_tiles) * kept_count * k_rgb_channels * Hp * Wp;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  std::size_t rem = idx;
  const int x = int(rem % Wp); rem /= Wp;
  const int y = int(rem % Hp); rem /= Hp;
  const int c = int(rem % k_rgb_channels); rem /= k_rgb_channels;
  const int f = kept_frames[int(rem % kept_count)], b = int(rem / kept_count);
  const int tf = f / k_vae_ratio_t;
  if (t_cnt > 0 && (tf < t_off || tf >= t_off + t_cnt)) return;
  const int local_t = (t_cnt > 0) ? (tf - t_off) : tf;
  const int tok = (local_t * H + (y / k_vae_ratio)) * W + (x / k_vae_ratio);
  const int col = ((c * k_vae_ratio_t + (f % k_vae_ratio_t)) * k_vae_ratio + (y % k_vae_ratio)) * k_vae_ratio + (x % k_vae_ratio);
  out[idx] = __float2half_rn(proj[(std::size_t(b) * (T * H * W) + tok) * k_dec_proj_out_dim + col] + bias[col]);
}

__global__ void unpatchify_tile_f32_kernel(const float* __restrict__ proj, const float* __restrict__ bias, int T,
                                           int H, int W, float* __restrict__ out) {
  const int F = T * k_vae_ratio_t, Hp = H * k_vae_ratio, Wp = W * k_vae_ratio;
  const std::size_t total = std::size_t(k_rgb_channels) * F * Hp * Wp;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  std::size_t rem = idx;
  const int x = int(rem % Wp); rem /= Wp;
  const int y = int(rem % Hp); rem /= Hp;
  const int f = int(rem % F), c = int(rem / F);
  const int tok = ((f / k_vae_ratio_t) * H + (y / k_vae_ratio)) * W + (x / k_vae_ratio);
  const int col = ((c * k_vae_ratio_t + (f % k_vae_ratio_t)) * k_vae_ratio + (y % k_vae_ratio)) * k_vae_ratio + (x % k_vae_ratio);
  out[idx] = proj[std::size_t(tok) * k_dec_proj_out_dim + col] + bias[col];
}

__global__ void blend_strip_y_kernel(const __half* __restrict__ strip, __half* __restrict__ tile, int FC, int th,
                                     int tw, int oy, int full_w, int x0) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(FC) * oy * tw) return;
  const int x = int(idx % tw), y = int((idx / tw) % oy), fc = int((idx / tw) / oy);
  const float wb = float(y) / float(oy), wa = 1.f - wb;
  const float a = __half2float(strip[(std::size_t(fc) * oy + y) * full_w + (x0 + x)]);
  __half* dst = tile + (std::size_t(fc) * th + y) * tw + x;
  *dst = __float2half_rn(a * wa + __half2float(*dst) * wb);
}

__global__ void blend_left_x_kernel(const __half* __restrict__ left_tail, __half* __restrict__ tile, int FC, int th,
                                    int tw, int ox) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(FC) * th * ox) return;
  const int x = int(idx % ox), y = int((idx / ox) % th), fc = int((idx / ox) / th);
  const float wb = float(x) / float(ox), wa = 1.f - wb;
  const float a = __half2float(left_tail[(std::size_t(fc) * th + y) * ox + x]);
  __half* dst = tile + (std::size_t(fc) * th + y) * tw + x;
  *dst = __float2half_rn(a * wa + __half2float(*dst) * wb);
}

__global__ void copy_rect_kernel(const __half* __restrict__ src, int sh, int sw, int sy0, int sx0,
                                 __half* __restrict__ dst, int dh, int dw, int dy0, int dx0, int FC, int h, int w) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(FC) * h * w) return;
  const int x = int(idx % w), y = int((idx / w) % h), fc = int((idx / w) / h);
  dst[(std::size_t(fc) * dh + (dy0 + y)) * dw + (dx0 + x)] = src[(std::size_t(fc) * sh + (sy0 + y)) * sw + (sx0 + x)];
}

__global__ void blend_temporal_kernel(const __half* __restrict__ prev, __half* __restrict__ cur, int ext, int CHW) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(ext) * CHW) return;
  const float wb = float(int(idx / CHW)) / float(ext), wa = 1.f - wb;
  cur[idx] = __float2half_rn(__half2float(prev[idx]) * wa + __half2float(cur[idx]) * wb);
}

__global__ void finalize_frames_kernel(const __half* __restrict__ src, int F, int H, int W,
                                       std::uint8_t* __restrict__ out_u8, float* __restrict__ out_f32) {
  constexpr float mean[3] = {k_imagenet_mean[0], k_imagenet_mean[1], k_imagenet_mean[2]};
  constexpr float stdv[3] = {k_imagenet_std[0], k_imagenet_std[1], k_imagenet_std[2]};
  const std::size_t HW = std::size_t(H) * W, idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(F) * HW) return;
  const std::size_t f_base = std::size_t(int(idx / HW)) * k_rgb_channels * HW + (idx % HW);
  std::uint8_t* u8 = out_u8 + idx * k_rgb_channels;
  float* f32 = out_f32 ? (out_f32 + idx * k_rgb_channels) : nullptr;
#pragma unroll
  for (int c = 0; c < k_rgb_channels; ++c) {
    const float v = fminf(fmaxf(__half2float(src[f_base + std::size_t(c) * HW]) * stdv[c] + mean[c], 0.f), 1.f);
    u8[c] = static_cast<std::uint8_t>(rintf(v * 255.f));
    if (f32) f32[c] = v;
  }
}

__global__ void denorm_pack_tiles_kernel(const float* __restrict__ latent, const float* __restrict__ mean,
                                         const float* __restrict__ stdv, const int* __restrict__ tile_yx, int B,
                                         int t_src, int t0_lat, int ct, int h_lat, int w_lat, int th_lat, int tw_lat,
                                         float* __restrict__ dev_z) {
  const std::size_t per_tile = std::size_t(k_latent_channels) * ct * th_lat * tw_lat;
  const std::size_t total = std::size_t(B) * per_tile;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  std::size_t rem = idx;
  const int x = int(rem % tw_lat); rem /= tw_lat;
  const int y = int(rem % th_lat); rem /= th_lat;
  const int dt = int(rem % ct); rem /= ct;
  const int c = int(rem % k_latent_channels);
  const int bi = int(rem / k_latent_channels);
  const int y0 = tile_yx[2 * bi], x0 = tile_yx[2 * bi + 1];
  const int ti = min(t0_lat + dt, t_src - 1);
  const float val = latent[((std::size_t(c) * t_src + ti) * h_lat + (y0 + y)) * w_lat + (x0 + x)];
  dev_z[idx] = fmaf(val, stdv[c], mean[c]);
}

template <int Vecs>
__device__ __forceinline__ bool tileshare_blend_row(
    const __half* __restrict__ x_tile, const int* __restrict__ ts_offsets, const TileCover* __restrict__ ts_covers,
    int tg, int B, int T, int h_lat, int w_lat, int tile_hw, int rows_per_tile, bool is_last,
    float* __restrict__ x_accum_f32, __half* __restrict__ x_shared, int row_s, int col0,
    float (&v)[Vecs * 8], float& ss_out) {
  constexpr int kF4 = Vecs * 2;
  const int sp_hw = h_lat * w_lat, n_unique = T * sp_hw;
  const int tg_end = tg + B;

  auto load_accum = [&] {
    const float4* acc = reinterpret_cast<const float4*>(x_accum_f32 + std::size_t(row_s) * k_dec_dim + col0);
#pragma unroll
    for (int i = 0; i < kF4; ++i) {
      const float4 a = acc[i];
      v[4 * i] = a.x, v[4 * i + 1] = a.y, v[4 * i + 2] = a.z, v[4 * i + 3] = a.w;
    }
  };

#pragma unroll
  for (int i = 0; i < Vecs * 8; ++i) v[i] = 0.f;

  if (row_s < n_unique) {
    const int ft = row_s / sp_hw, yx = row_s - ft * sp_hw;
    const int beg = ts_offsets[yx], end = ts_offsets[yx + 1];
    if (tg > 0 && !is_last) {
      bool has_hit = false;
      for (int e = beg; e < end; ++e) {
        const int bt = ts_covers[e].tile;
        if (bt >= tg && bt < tg_end) { has_hit = true; break; }
      }
      if (!has_hit) return false;
    }
    if (tg > 0) load_accum();
    for (int e = beg; e < end; ++e) {
      const TileCover tc = ts_covers[e];
      if (tc.tile < tg || tc.tile >= tg_end) continue;
      const int tile_row = int(tc.tile - tg) * rows_per_tile + ft * tile_hw + int(tc.local_yx);
      const uint4* src = reinterpret_cast<const uint4*>(x_tile + std::size_t(tile_row) * k_dec_dim + col0);
      const float wt = tc.weight;
#pragma unroll
      for (int p = 0; p < Vecs; ++p) {
        const uint4 raw = src[p];
        const auto* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __half22float2(h2[i]);
          const int idx = p * 8 + 2 * i;
          v[idx] = fmaf(wt, f.x, v[idx]);
          v[idx + 1] = fmaf(wt, f.y, v[idx + 1]);
        }
      }
    }
  } else {
    const int idx = row_s - n_unique;
    const int b = idx / k_dec_suffix_tokens, s = idx - b * k_dec_suffix_tokens;
    if (b >= tg && b < tg_end) {
      const int tile_row = (b - tg) * rows_per_tile + T * tile_hw + s;
      const uint4* src = reinterpret_cast<const uint4*>(x_tile + std::size_t(tile_row) * k_dec_dim + col0);
#pragma unroll
      for (int p = 0; p < Vecs; ++p) {
        const uint4 raw = src[p];
        const auto* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __half22float2(h2[i]);
          const int k = p * 8 + 2 * i;
          v[k] = f.x, v[k + 1] = f.y;
        }
      }
    } else if (is_last) {
      load_accum();
    } else {
      return false;
    }
  }

  if (!is_last) {
    float4* acc = reinterpret_cast<float4*>(x_accum_f32 + std::size_t(row_s) * k_dec_dim + col0);
#pragma unroll
    for (int i = 0; i < kF4; ++i) acc[i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
    return false;
  }

  uint4* x_dst = reinterpret_cast<uint4*>(x_shared + std::size_t(row_s) * k_dec_dim + col0);
  float ss = 0.f;
#pragma unroll
  for (int p = 0; p < Vecs; ++p) {
    uint4 ox;
    auto* oh = reinterpret_cast<__half2*>(&ox);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = p * 8 + 2 * i;
      const __half2 nh2 = __float22half2_rn({v[idx], v[idx + 1]});
      oh[i] = nh2;
      const float2 nf = __half22float2(nh2);
      v[idx] = nf.x, v[idx + 1] = nf.y;
      ss += nf.x * nf.x + nf.y * nf.y;
    }
    x_dst[p] = ox;
  }
  ss_out = ss;
  return true;
}

__global__ void __launch_bounds__(256)
tileshare_blend_x_norm_quant_int4_kernel(const __half* __restrict__ x_tile, const int* __restrict__ ts_offsets,
                                         const TileCover* __restrict__ ts_covers, int tg, int B, int T, int h_lat,
                                         int w_lat, int tile_hw, int rows_per_tile, bool is_last,
                                         const float* __restrict__ norm_w, float* __restrict__ x_accum_f32,
                                         __half* __restrict__ x_shared, std::uint8_t* __restrict__ q_codes,
                                         __half* __restrict__ q_scale_gn, int scale_stride) {
  constexpr int kGroup = 128, kLanes = kGroup / 8;
  const int row_s = blockIdx.x, tid = threadIdx.x;
  const int grp = tid / kLanes, lane_in_grp = tid & (kLanes - 1), col0 = tid * 8;

  float v[8], ss = 0.f;
  if (!tileshare_blend_row<1>(x_tile, ts_offsets, ts_covers, tg, B, T, h_lat, w_lat, tile_hw, rows_per_tile, is_last,
                              x_accum_f32, x_shared, row_s, col0, v, ss))
    return;

  __shared__ float wbuf[8];
  const float rstd = rsqrtf(block_reduce_sum_8(ss, wbuf) * (1.f / float(k_dec_dim)) + k_dec_eps);
  const float4* nw4 = reinterpret_cast<const float4*>(norm_w + col0);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float4 nw = nw4[i];
    v[4 * i] *= rstd * nw.x;
    v[4 * i + 1] *= rstd * nw.y;
    v[4 * i + 2] *= rstd * nw.z;
    v[4 * i + 3] *= rstd * nw.w;
  }
  walsh_hadamard_w4<kGroup>(v, lane_in_grp);
  __half sh;
  const std::uint32_t packed = pack_int4_group<kGroup>(v, 1.0f, sh);
  reinterpret_cast<std::uint32_t*>(q_codes + std::size_t(row_s) * (k_dec_dim / 2))[tid] = packed;
  if (lane_in_grp == 0) q_scale_gn[std::size_t(grp) * scale_stride + row_s] = sh;
}

__global__ void __launch_bounds__(128)
tileshare_blend_x_norm_quant_int8_kernel(const __half* __restrict__ x_tile, const int* __restrict__ ts_offsets,
                                         const TileCover* __restrict__ ts_covers, int tg, int B, int T, int h_lat,
                                         int w_lat, int tile_hw, int rows_per_tile, bool is_last,
                                         const float* __restrict__ norm_w, float* __restrict__ x_accum_f32,
                                         __half* __restrict__ x_shared, std::int8_t* __restrict__ q_codes,
                                         float* __restrict__ q_scale) {
  __shared__ float smem[8 * linear::k_convrot_group16_smem_stride];
  __shared__ float wbuf_ss[4], wbuf_peak[4];
  const int row_s = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int hw = tid >> 4, t = tid & 15;
  const unsigned half_mask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
  const int col0 = tid * 16;

  float v[16], ss = 0.f;
  if (!tileshare_blend_row<2>(x_tile, ts_offsets, ts_covers, tg, B, T, h_lat, w_lat, tile_hw, rows_per_tile, is_last,
                              x_accum_f32, x_shared, row_s, col0, v, ss))
    return;

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(k_all_lanes, ss, off);
  if (lane == 0) wbuf_ss[warp] = ss;
  __syncthreads();
  const float total_ss = wbuf_ss[0] + wbuf_ss[1] + wbuf_ss[2] + wbuf_ss[3];
  const float rstd = rsqrtf(total_ss * (1.f / float(k_dec_dim)) + k_dec_eps);

  const float4* nw4 = reinterpret_cast<const float4*>(norm_w + col0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 nw = nw4[i];
    v[4 * i] *= rstd * nw.x;
    v[4 * i + 1] *= rstd * nw.y;
    v[4 * i + 2] *= rstd * nw.z;
    v[4 * i + 3] *= rstd * nw.w;
  }

  linear::rotate_group16(v, smem + hw * linear::k_convrot_group16_smem_stride, t, half_mask);

  float peak = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) peak = fmaxf(peak, fabsf(v[i]));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(k_all_lanes, peak, off));
  if (lane == 0) wbuf_peak[warp] = peak;
  __syncthreads();
  const float row_peak = fmaxf(fmaxf(wbuf_peak[0], wbuf_peak[1]), fmaxf(wbuf_peak[2], wbuf_peak[3]));
  const float top = fmaxf(row_peak, 1e-30f), inv = 127.f / top;
  if (tid == 0) q_scale[row_s] = top / 127.f;

  uint4 packed;
  std::int8_t* dst = reinterpret_cast<std::int8_t*>(&packed);
#pragma unroll
  for (int i = 0; i < 16; ++i)
    dst[i] = static_cast<std::int8_t>(fminf(127.f, fmaxf(-127.f, rintf(v[i] * inv))));
  reinterpret_cast<uint4*>(q_codes + std::size_t(row_s) * k_dec_dim)[tid] = packed;
}

}

void launch_build_rope(int B, int T, int H, int W, float2* rope, std::int32_t* segs, cudaStream_t stream) {
  const std::size_t total_rows = std::size_t(B) * (T * H * W + k_dec_suffix_tokens);
  build_rope_kernel<<<blocks_for(total_rows + 1, 256), 256, 0, stream>>>(B, T, H, W, rope, segs);
  CUDA_CHECK(cudaGetLastError());
}

void launch_embed_norm0_quant(const float* z, int B, int T, int H, int W, bool apply_post_quant,
                              const StaticWeights& sw, __half* x_out, std::int8_t* q_codes, float* q_scale,
                              cudaStream_t stream) {
  const int total_rows = B * (T * H * W + k_dec_suffix_tokens);
  embed_and_norm0_quant_kernel<<<total_rows, 256, 0, stream>>>(
      z, T, H, W, apply_post_quant, sw, x_out, q_codes, q_scale);
  CUDA_CHECK(cudaGetLastError());
}

void launch_embed_norm0_quant_int4(const float* z, int B, int T, int H, int W, bool apply_post_quant,
                                   const StaticWeights& sw, int, __half* x_out, std::uint8_t* q_codes,
                                   __half* q_scale_gn, int scale_stride, cudaStream_t stream) {
  const int total_rows = B * (T * H * W + k_dec_suffix_tokens);
  embed_and_norm0_quant_int4_kernel<128><<<total_rows, 256, 0, stream>>>(
      z, T, H, W, apply_post_quant, sw, x_out, q_codes, q_scale_gn, scale_stride);
  CUDA_CHECK(cudaGetLastError());
}

void launch_layernorm_patches(const __half* x, int total_patches, int num_patches, int rows_per_tile,
                              const float* weight, const float* bias, __half* out, cudaStream_t stream) {
  layernorm_patches_kernel<<<total_patches, 256, 0, stream>>>(x, num_patches, rows_per_tile, weight, bias, out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_unpatchify_kept(const float* proj, const float* bias, const int* kept_frames, int kept_count, int n_tiles,
                            int T, int H, int W, __half* out, cudaStream_t stream, int t_off, int t_cnt) {
  const std::size_t n = std::size_t(n_tiles) * kept_count * k_rgb_channels * (H * k_vae_ratio) * (W * k_vae_ratio);
  unpatchify_kept_fp16_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(
      proj, bias, kept_frames, kept_count, n_tiles, T, H, W, out, t_off, t_cnt);
  CUDA_CHECK(cudaGetLastError());
}

void launch_tileshare_blend_x_norm_quant_int4(const __half* x_tile, const int* ts_offsets, const TileCover* ts_covers,
                                              int tg, int B, int T, int h_lat, int w_lat, int tile_hw, int rows_per_tile,
                                              int total_tiles, const float* norm_w, float* x_accum_f32, __half* x_shared,
                                              std::uint8_t* q_codes, __half* q_scale_gn, int scale_stride,
                                              cudaStream_t stream) {
  const int n_shared = T * h_lat * w_lat + total_tiles * k_dec_suffix_tokens;
  const bool is_last = (tg + B >= total_tiles);
  tileshare_blend_x_norm_quant_int4_kernel<<<n_shared, 256, 0, stream>>>(
      x_tile, ts_offsets, ts_covers, tg, B, T, h_lat, w_lat, tile_hw, rows_per_tile, is_last, norm_w, x_accum_f32,
      x_shared, q_codes, q_scale_gn, scale_stride);
  CUDA_CHECK(cudaGetLastError());
}

void launch_tileshare_blend_x_norm_quant_int8(const __half* x_tile, const int* ts_offsets, const TileCover* ts_covers,
                                              int tg, int B, int T, int h_lat, int w_lat, int tile_hw, int rows_per_tile,
                                              int total_tiles, const float* norm_w, float* x_accum_f32, __half* x_shared,
                                              std::int8_t* q_codes, float* q_scale, cudaStream_t stream) {
  const int n_shared = T * h_lat * w_lat + total_tiles * k_dec_suffix_tokens;
  const bool is_last = (tg + B >= total_tiles);
  tileshare_blend_x_norm_quant_int8_kernel<<<n_shared, 128, 0, stream>>>(
      x_tile, ts_offsets, ts_covers, tg, B, T, h_lat, w_lat, tile_hw, rows_per_tile, is_last, norm_w, x_accum_f32,
      x_shared, q_codes, q_scale);
  CUDA_CHECK(cudaGetLastError());
}

void launch_unpatchify_tile_f32(const float* proj, const float* bias, int T, int H, int W, float* out,
                                cudaStream_t stream) {
  const std::size_t n = std::size_t(k_rgb_channels) * (T * k_vae_ratio_t) * (H * k_vae_ratio) * (W * k_vae_ratio);
  unpatchify_tile_f32_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(proj, bias, T, H, W, out);
  CUDA_CHECK(cudaGetLastError());
}

void launch_blend_strip_y(const __half* strip, __half* tile, int FC, int th, int tw, int oy, int full_w, int x0,
                          cudaStream_t stream) {
  blend_strip_y_kernel<<<blocks_for(std::size_t(FC) * oy * tw, 256), 256, 0, stream>>>(strip, tile, FC, th, tw, oy, full_w, x0);
  CUDA_CHECK(cudaGetLastError());
}

void launch_blend_left_x(const __half* left_tail, __half* tile, int FC, int th, int tw, int ox, cudaStream_t stream) {
  blend_left_x_kernel<<<blocks_for(std::size_t(FC) * th * ox, 256), 256, 0, stream>>>(left_tail, tile, FC, th, tw, ox);
  CUDA_CHECK(cudaGetLastError());
}

void launch_copy_rect(const __half* src, int sh, int sw, int sy0, int sx0, __half* dst, int dh, int dw, int dy0,
                      int dx0, int FC, int h, int w, cudaStream_t stream) {
  copy_rect_kernel<<<blocks_for(std::size_t(FC) * h * w, 256), 256, 0, stream>>>(src, sh, sw, sy0, sx0, dst, dh, dw, dy0, dx0, FC, h, w);
  CUDA_CHECK(cudaGetLastError());
}

void launch_blend_temporal(const __half* prev, __half* cur, int ext, int CHW, cudaStream_t stream) {
  blend_temporal_kernel<<<blocks_for(std::size_t(ext) * CHW, 256), 256, 0, stream>>>(prev, cur, ext, CHW);
  CUDA_CHECK(cudaGetLastError());
}

void launch_finalize_frames(const __half* src, int F, int H, int W, std::uint8_t* out_u8, float* out_f32,
                            cudaStream_t stream) {
  finalize_frames_kernel<<<blocks_for(std::size_t(F) * H * W, 256), 256, 0, stream>>>(src, F, H, W, out_u8, out_f32);
  CUDA_CHECK(cudaGetLastError());
}

void launch_denorm_pack_tiles(const float* latent, const float* mean, const float* stdv,
                              const int* tile_yx, int B, int t_src, int t0_lat, int ct,
                              int h_lat, int w_lat, int th_lat, int tw_lat, float* dev_z, cudaStream_t stream) {
  const std::size_t n = std::size_t(B) * k_latent_channels * ct * th_lat * tw_lat;
  denorm_pack_tiles_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(
      latent, mean, stdv, tile_yx, B, t_src, t0_lat, ct, h_lat, w_lat, th_lat, tw_lat, dev_z);
  CUDA_CHECK(cudaGetLastError());
}

}
