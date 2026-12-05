#include "models/h3/kernels/video_vae_common.cuh"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/l2.cuh"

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

__global__ void __launch_bounds__(256)
embed_and_norm0_quant_int4_kernel(const float* __restrict__ z, int T, int H, int W, bool apply_post_quant,
                                  StaticWeights sw, __half* __restrict__ x_out, std::uint8_t* __restrict__ q_codes,
                                  __half* __restrict__ q_scale_gn, int scale_stride) {
  const int num_patches = T * H * W, rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int row = blockIdx.x, b = row / rows_per_tile, local_r = row % rows_per_tile;
  const int tid = threadIdx.x, col0 = tid * 8;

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
  rms_norm_quant_int4_128(v, ss, row, sw.norm1, q_codes, q_scale_gn, scale_stride);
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

__device__ __forceinline__ uint4 blend_f16x8(uint4 a_raw, uint4 b_raw, float wa, float wb) {
  const auto* ap = reinterpret_cast<const __half2*>(&a_raw);
  const auto* bp = reinterpret_cast<const __half2*>(&b_raw);
  uint4 out;
  auto* op = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 a = __half22float2(ap[k]), b = __half22float2(bp[k]);
    op[k] = __float22half2_rn(make_float2(a.x * wa + b.x * wb, a.y * wa + b.y * wb));
  }
  return out;
}

__global__ void __launch_bounds__(256)
blend_strip_y_vec8_kernel(const uint4* __restrict__ strip, uint4* __restrict__ tile, int FC, int th, int tw_v, int oy,
                          int full_w_v, int x0_v) {
  const int vx = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vx >= tw_v) return;
  const int y = int(blockIdx.y), fc = int(blockIdx.z);
  const float wb = float(y) / float(oy), wa = 1.f - wb;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const uint4 a = l2::ld_stream<l2::Evict::first>(strip + (std::size_t(fc) * oy + y) * full_w_v + (x0_v + vx), pol);
  uint4* dst = tile + (std::size_t(fc) * th + y) * tw_v + vx;
  l2::st16<l2::Evict::first>(dst, blend_f16x8(a, l2::ld_rw<l2::Evict::first>(dst, pol), wa, wb), pol);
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

__global__ void __launch_bounds__(256)
copy_rect_vec8_kernel(const uint4* __restrict__ src, int sh, int sw_v, int sy0, int sx0_v, uint4* __restrict__ dst,
                      int dh, int dw_v, int dy0, int dx0_v, int FC, int h, int w_v) {
  const int vx = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vx >= w_v) return;
  const int y = int(blockIdx.y), fc = int(blockIdx.z);
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const uint4 v = l2::ld_stream<l2::Evict::first>(src + (std::size_t(fc) * sh + (sy0 + y)) * sw_v + (sx0_v + vx), pol);
  l2::st16<l2::Evict::first>(dst + (std::size_t(fc) * dh + (dy0 + y)) * dw_v + (dx0_v + vx), v, pol);
}

__global__ void copy_rect_kernel(const __half* __restrict__ src, int sh, int sw, int sy0, int sx0,
                                 __half* __restrict__ dst, int dh, int dw, int dy0, int dx0, int FC, int h, int w) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(FC) * h * w) return;
  const int x = int(idx % w), y = int((idx / w) % h), fc = int((idx / w) / h);
  dst[(std::size_t(fc) * dh + (dy0 + y)) * dw + (dx0 + x)] = src[(std::size_t(fc) * sh + (sy0 + y)) * sw + (sx0 + x)];
}

__global__ void __launch_bounds__(256)
blend_temporal_vec8_kernel(const uint4* __restrict__ prev, uint4* __restrict__ cur, int ext, int chw_v) {
  const int vc = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (vc >= chw_v) return;
  const int e = int(blockIdx.y);
  const float wb = float(e) / float(ext), wa = 1.f - wb;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const std::size_t idx = std::size_t(e) * chw_v + vc;
  const uint4 a = l2::ld_stream<l2::Evict::first>(prev + idx, pol);
  const uint4 b = l2::ld_rw<l2::Evict::first>(cur + idx, pol);
  l2::st16<l2::Evict::first>(cur + idx, blend_f16x8(a, b, wa, wb), pol);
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
__device__ __forceinline__ bool tileshare_blend_row(const TileShareBlend& b, bool is_last, int row_s, int col0,
                                                    float (&v)[Vecs * 8], float& ss_out) {
  constexpr int kF4 = Vecs * 2;
  const int sp_hw = b.h_lat * b.w_lat, n_unique = b.T * sp_hw;
  const int tg_end = b.tg + b.B;

  auto load_accum = [&] {
    const float4* acc = reinterpret_cast<const float4*>(b.accum_f32 + std::size_t(row_s) * k_dec_dim + col0);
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
    const int beg = b.offsets[yx], end = b.offsets[yx + 1];
    if (b.tg > 0 && !is_last) {
      bool has_hit = false;
      for (int e = beg; e < end; ++e) {
        const int bt = b.covers[e].tile;
        if (bt >= b.tg && bt < tg_end) { has_hit = true; break; }
      }
      if (!has_hit) return false;
    }
    if (b.tg > 0) load_accum();
    for (int e = beg; e < end; ++e) {
      const TileCover tc = b.covers[e];
      if (tc.tile < b.tg || tc.tile >= tg_end) continue;
      const int tile_row = int(tc.tile - b.tg) * b.rows_per_tile + ft * b.tile_hw + int(tc.local_yx);
      const uint4* src = reinterpret_cast<const uint4*>(b.x_tile + std::size_t(tile_row) * k_dec_dim + col0);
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
    const int tile = idx / k_dec_suffix_tokens, s = idx - tile * k_dec_suffix_tokens;
    if (tile >= b.tg && tile < tg_end) {
      const int tile_row = (tile - b.tg) * b.rows_per_tile + b.T * b.tile_hw + s;
      const uint4* src = reinterpret_cast<const uint4*>(b.x_tile + std::size_t(tile_row) * k_dec_dim + col0);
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
    float4* acc = reinterpret_cast<float4*>(b.accum_f32 + std::size_t(row_s) * k_dec_dim + col0);
#pragma unroll
    for (int i = 0; i < kF4; ++i) acc[i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
    return false;
  }

  uint4* x_dst = reinterpret_cast<uint4*>(b.x_shared + std::size_t(row_s) * k_dec_dim + col0);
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

template <bool IsInt4>
__global__ void __launch_bounds__(IsInt4 ? 256 : 128)
tileshare_blend_norm_quant_kernel(TileShareBlend blend, bool is_last, std::uint8_t* __restrict__ q4,
                                  __half* __restrict__ s4, int s4_stride, std::int8_t* __restrict__ q8,
                                  float* __restrict__ s8) {
  constexpr int kVecs = IsInt4 ? 1 : 2;
  const int row_s = blockIdx.x, col0 = threadIdx.x * (kVecs * 8);
  float v[kVecs * 8], ss = 0.f;
  if (!tileshare_blend_row<kVecs>(blend, is_last, row_s, col0, v, ss)) return;
  if constexpr (IsInt4) rms_norm_quant_int4_128(v, ss, row_s, blend.norm_w, q4, s4, s4_stride);
  else rms_norm_convrot_quant_int8(v, ss, row_s, blend.norm_w, q8, s8);
}

__device__ __forceinline__ __half normalize_fp16(__half x, int c) {
  constexpr float mean[3] = {k_imagenet_mean[0], k_imagenet_mean[1], k_imagenet_mean[2]};
  constexpr float stdv[3] = {k_imagenet_std[0], k_imagenet_std[1], k_imagenet_std[2]};
  __half v = __hmul(__hadd(x, __float2half_rn(1.f)), __float2half_rn(0.5f));
  return __hdiv(__hsub(v, __float2half_rn(mean[c])), __float2half_rn(stdv[c]));
}

template <bool IsModelIn>
__global__ void extract_tiles_kernel(const void* __restrict__ raw_src, int valid_t, int height, int width,
                                     const TileCoord* __restrict__ coords, int count, int d, int th, int tw,
                                     __half* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(count) * d * th * tw) return;
  const int x = int(idx % tw);
  std::size_t rem = idx / tw;
  const int y = int(rem % th);
  rem /= th;
  const int t = int(rem % d), b = int(rem / d);
  const int src_t = t < valid_t ? t : (valid_t - 1), src_y = coords[b].y0 + y, src_x = coords[b].x0 + x;
  __half* dst = out + idx * k_rgb_channels;
  if constexpr (!IsModelIn) {
    const auto* p = static_cast<const std::uint8_t*>(raw_src) +
                    ((std::size_t(src_t) * height + src_y) * width + src_x) * k_rgb_channels;
    for (int c = 0; c < k_rgb_channels; ++c)
      dst[c] = normalize_fp16(__float2half_rn(float(p[c]) / 255.f * 2.f - 1.f), c);
  } else {
    const auto* src = static_cast<const __half*>(raw_src);
    const std::size_t plane = std::size_t(valid_t) * height * width;
    const std::size_t pos = (std::size_t(src_t) * height + src_y) * width + src_x;
    for (int c = 0; c < k_rgb_channels; ++c) dst[c] = normalize_fp16(src[c * plane + pos], c);
  }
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
  embed_and_norm0_quant_int4_kernel<<<total_rows, 256, 0, stream>>>(
      z, T, H, W, apply_post_quant, sw, x_out, q_codes, q_scale_gn, scale_stride);
  CUDA_CHECK(cudaGetLastError());
}

void launch_unpatchify_kept(const float* proj, const float* bias, const int* kept_frames, int kept_count, int n_tiles,
                            int T, int H, int W, __half* out, cudaStream_t stream, int t_off, int t_cnt) {
  const std::size_t n = std::size_t(n_tiles) * kept_count * k_rgb_channels * (H * k_vae_ratio) * (W * k_vae_ratio);
  unpatchify_kept_fp16_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(
      proj, bias, kept_frames, kept_count, n_tiles, T, H, W, out, t_off, t_cnt);
  CUDA_CHECK(cudaGetLastError());
}

void launch_tileshare_blend_norm_quant(const TileShareBlend& b, std::uint8_t* q_codes, __half* q_scale_gn,
                                       int scale_stride, cudaStream_t stream) {
  const int n_shared = b.T * b.h_lat * b.w_lat + b.total_tiles * k_dec_suffix_tokens;
  tileshare_blend_norm_quant_kernel<true><<<n_shared, 256, 0, stream>>>(
      b, b.tg + b.B >= b.total_tiles, q_codes, q_scale_gn, scale_stride, nullptr, nullptr);
  CUDA_CHECK(cudaGetLastError());
}

void launch_tileshare_blend_norm_quant(const TileShareBlend& b, std::int8_t* q_codes, float* q_scale,
                                       cudaStream_t stream) {
  const int n_shared = b.T * b.h_lat * b.w_lat + b.total_tiles * k_dec_suffix_tokens;
  tileshare_blend_norm_quant_kernel<false><<<n_shared, 128, 0, stream>>>(
      b, b.tg + b.B >= b.total_tiles, nullptr, nullptr, 0, q_codes, q_scale);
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
  const bool vec8 = (tw % 8 == 0) && (full_w % 8 == 0) && (x0 % 8 == 0) && (oy <= 65535) && (FC <= 65535) &&
                    (reinterpret_cast<std::uintptr_t>(strip) % 16 == 0) &&
                    (reinterpret_cast<std::uintptr_t>(tile) % 16 == 0);
  if (vec8 && FC > 0 && oy > 0 && tw > 0) {
    const dim3 grid(static_cast<unsigned>(blocks_for(tw >> 3, 256)), static_cast<unsigned>(oy), static_cast<unsigned>(FC));
    blend_strip_y_vec8_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(strip), reinterpret_cast<uint4*>(tile), FC, th, tw >> 3, oy, full_w >> 3, x0 >> 3);
  } else {
    blend_strip_y_kernel<<<blocks_for(std::size_t(FC) * oy * tw, 256), 256, 0, stream>>>(strip, tile, FC, th, tw, oy, full_w, x0);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_blend_left_x(const __half* left_tail, __half* tile, int FC, int th, int tw, int ox, cudaStream_t stream) {
  blend_left_x_kernel<<<blocks_for(std::size_t(FC) * th * ox, 256), 256, 0, stream>>>(left_tail, tile, FC, th, tw, ox);
  CUDA_CHECK(cudaGetLastError());
}

void launch_copy_rect(const __half* src, int sh, int sw, int sy0, int sx0, __half* dst, int dh, int dw, int dy0,
                      int dx0, int FC, int h, int w, cudaStream_t stream) {
  const bool vec8 = (w % 8 == 0) && (sw % 8 == 0) && (sx0 % 8 == 0) && (dw % 8 == 0) && (dx0 % 8 == 0) &&
                    (h <= 65535) && (FC <= 65535) &&
                    (reinterpret_cast<std::uintptr_t>(src) % 16 == 0) &&
                    (reinterpret_cast<std::uintptr_t>(dst) % 16 == 0);
  if (vec8 && FC > 0 && h > 0 && w > 0) {
    const dim3 grid(static_cast<unsigned>(blocks_for(w >> 3, 256)), static_cast<unsigned>(h), static_cast<unsigned>(FC));
    copy_rect_vec8_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(src), sh, sw >> 3, sy0, sx0 >> 3, reinterpret_cast<uint4*>(dst), dh, dw >> 3, dy0,
        dx0 >> 3, FC, h, w >> 3);
  } else {
    copy_rect_kernel<<<blocks_for(std::size_t(FC) * h * w, 256), 256, 0, stream>>>(src, sh, sw, sy0, sx0, dst, dh, dw, dy0, dx0, FC, h, w);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_blend_temporal(const __half* prev, __half* cur, int ext, int CHW, cudaStream_t stream) {
  const bool vec8 = (CHW % 8 == 0) && (ext <= 65535) &&
                    (reinterpret_cast<std::uintptr_t>(prev) % 16 == 0) &&
                    (reinterpret_cast<std::uintptr_t>(cur) % 16 == 0);
  if (vec8 && ext > 0 && CHW > 0) {
    const dim3 grid(static_cast<unsigned>(blocks_for(CHW >> 3, 256)), static_cast<unsigned>(ext));
    blend_temporal_vec8_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(prev), reinterpret_cast<uint4*>(cur), ext, CHW >> 3);
  } else {
    blend_temporal_kernel<<<blocks_for(std::size_t(ext) * CHW, 256), 256, 0, stream>>>(prev, cur, ext, CHW);
  }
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

void launch_extract_tiles(const void* raw_src, bool is_model_in, int valid_t, int height, int width,
                          const TileCoord* coords, int count, int d, int th, int tw, __half* out,
                          cudaStream_t stream) {
  const std::size_t elems = std::size_t(count) * d * th * tw;
  if (is_model_in) {
    extract_tiles_kernel<true><<<blocks_for(elems, 256), 256, 0, stream>>>(
        raw_src, valid_t, height, width, coords, count, d, th, tw, out);
  } else {
    extract_tiles_kernel<false><<<blocks_for(elems, 256), 256, 0, stream>>>(
        raw_src, valid_t, height, width, coords, count, d, th, tw, out);
  }
  CUDA_CHECK(cudaGetLastError());
}

}
