#include "models/vae/video/decode_common.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cstddef>

namespace h3::vae {
namespace {

// 16-elem/lane ConvRot H=(H4/2)^x4 using 2 zero-bank-conflict smem transposes (matches kernels/linear/int8.cu),

__device__ __forceinline__ void rotate_group16(float (&v)[16], float* sm, int t, unsigned half_mask) {
#pragma unroll
  for (int r = 0; r < 16; ++r) sm[t * 17 + r] = v[r];
  __syncwarp(half_mask);
#pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = sm[r * 17 + t];
  __syncwarp(half_mask);
#pragma unroll
  for (int d2 = 0; d2 < 4; ++d2) {
    const float a0 = v[d2], a1 = v[d2 + 4], a2 = v[d2 + 8], a3 = v[d2 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d2] = s - 2.f * a3, v[d2 + 4] = s - 2.f * a2, v[d2 + 8] = s - 2.f * a1, v[d2 + 12] = s - 2.f * a0;
  }
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a2) + (a1 + a3);
    v[q] = s - 2.f * a3, v[q + 1] = s - 2.f * a2, v[q + 2] = s - 2.f * a1, v[q + 3] = s - 2.f * a0;
  }
#pragma unroll
  for (int r = 0; r < 16; ++r) sm[t * 17 + r] = v[r];
  __syncwarp(half_mask);
#pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = sm[r * 17 + t];
  __syncwarp(half_mask);
#pragma unroll
  for (int d0 = 0; d0 < 4; ++d0) {
    const float a0 = v[d0], a1 = v[d0 + 4], a2 = v[d0 + 8], a3 = v[d0 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d0] = s - 2.f * a3, v[d0 + 4] = s - 2.f * a2, v[d0 + 8] = s - 2.f * a1, v[d0 + 12] = s - 2.f * a0;
  }
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a1) + (a2 + a3);
    v[q] = (s - 2.f * a3) * 0.0625f, v[q + 1] = (s - 2.f * a2) * 0.0625f;
    v[q + 2] = (s - 2.f * a1) * 0.0625f, v[q + 3] = (s - 2.f * a0) * 0.0625f;
  }
}

__device__ __forceinline__ void load_f4x4(const float* p, float (&dst)[16]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 f = reinterpret_cast<const float4*>(p)[i];
    dst[4 * i] = f.x, dst[4 * i + 1] = f.y, dst[4 * i + 2] = f.z, dst[4 * i + 3] = f.w;
  }
}

__global__ void __launch_bounds__(128)
add_scaled_rms_norm_quant_kernel(__half* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                                 const float* __restrict__ scale, const float* __restrict__ next_norm,
                                 std::int8_t* __restrict__ q_codes, float* __restrict__ q_scale) {
  __shared__ float smem[8 * 16 * 17];
  __shared__ float wbuf_ss[4], wbuf_peak[4];
  const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int hw = tid >> 4, t = tid & 15;
  const unsigned half_mask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
  const int col0 = tid * 16;

  uint4* x_vec = reinterpret_cast<uint4*>(x + std::size_t(row) * k_dec_dim + col0);
  const uint4* y_vec = reinterpret_cast<const uint4*>(y + std::size_t(row) * k_dec_dim + col0);
  const uint4 x0 = x_vec[0], x1 = x_vec[1], y0 = y_vec[0], y1 = y_vec[1];
  float sc[16];
  load_f4x4(scale + col0, sc);

  float v[16], ss = 0.f;
  uint4 ox[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const __half2* xh = reinterpret_cast<const __half2*>(p == 0 ? &x0 : &x1);
    const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(p == 0 ? &y0 : &y1);
    __half2* oh = reinterpret_cast<__half2*>(&ox[p]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 xf = __half22float2(xh[i]), yf = __bfloat1622float2(yb[i]);
      const int idx = p * 8 + 2 * i;
      const __half2 nh2 = __float22half2_rn({fmaf(yf.x, sc[idx], xf.x), fmaf(yf.y, sc[idx + 1], xf.y)});
      oh[i] = nh2;
      const float2 nf = __half22float2(nh2);
      v[idx] = nf.x, v[idx + 1] = nf.y;
      ss += nf.x * nf.x + nf.y * nf.y;
    }
  }
  x_vec[0] = ox[0];
  x_vec[1] = ox[1];
  if (!next_norm) return;

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(k_all_lanes, ss, off);
  if (lane == 0) wbuf_ss[warp] = ss;
  __syncthreads();
  const float total_ss = wbuf_ss[0] + wbuf_ss[1] + wbuf_ss[2] + wbuf_ss[3];
  const float rstd = rsqrtf(total_ss * (1.f / float(k_dec_dim)) + k_dec_eps);

  float nw[16];
  load_f4x4(next_norm + col0, nw);
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] *= rstd * nw[i];

  rotate_group16(v, smem + hw * (16 * 17), t, half_mask);

  float peak = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) peak = fmaxf(peak, fabsf(v[i]));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(k_all_lanes, peak, off));
  if (lane == 0) wbuf_peak[warp] = peak;
  __syncthreads();
  const float row_peak = fmaxf(fmaxf(wbuf_peak[0], wbuf_peak[1]), fmaxf(wbuf_peak[2], wbuf_peak[3]));
  const float top = fmaxf(row_peak, 1e-30f), inv = 127.f / top;
  if (tid == 0) q_scale[row] = top / 127.f;

  uint4 packed;
  std::int8_t* dst = reinterpret_cast<std::int8_t*>(&packed);
#pragma unroll
  for (int i = 0; i < 16; ++i)
    dst[i] = static_cast<std::int8_t>(fminf(127.f, fmaxf(-127.f, rintf(v[i] * inv))));
  reinterpret_cast<uint4*>(q_codes + std::size_t(row) * k_dec_dim)[tid] = packed;
}

template <int GroupSize>
__global__ void __launch_bounds__(256)
quantize_weight_w4a4_kernel(const float* __restrict__ w, int rows, int cols, std::uint8_t* __restrict__ q_out,
                            __half* __restrict__ s_out_gn) {
  constexpr int kLanes = GroupSize / 8;
  constexpr int kGrpsPerBlock = 256 / kLanes;
  const int n_groups = cols / GroupSize;
  const int g_global = blockIdx.x * kGrpsPerBlock + (threadIdx.x / kLanes);
  if (g_global >= rows * n_groups) return;
  const int row = g_global / n_groups, g = g_global % n_groups, lane_in_grp = threadIdx.x & (kLanes - 1);
  const int col = g * GroupSize + lane_in_grp * 8;

  const float4 a = *reinterpret_cast<const float4*>(w + std::size_t(row) * cols + col);
  const float4 b = *reinterpret_cast<const float4*>(w + std::size_t(row) * cols + col + 4);
  float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  walsh_hadamard_w4<GroupSize>(v, lane_in_grp);

  float pmax = 0.f, nmax = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    pmax = fmaxf(pmax, v[j]);
    nmax = fmaxf(nmax, -v[j]);
  }
  const unsigned gm = subgrp_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 128) ? 8 : 4;
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) {
    pmax = fmaxf(pmax, __shfl_xor_sync(gm, pmax, mask));
    nmax = fmaxf(nmax, __shfl_xor_sync(gm, nmax, mask));
  }
  const float s_base = fmaxf(pmax * (1.f / 7.f), nmax * (1.f / 8.f));

  constexpr float kClips[6] = {0.75f, 0.80f, 0.85f, 0.90f, 0.95f, 1.00f};
  float best_err = 1e38f;
  __half best_sh = __float2half_rn(fminf(fmaxf(s_base, 1e-7f), 65504.f));
#pragma unroll
  for (int ci = 0; ci < 6; ++ci) {
    const __half sh = __float2half_rn(fminf(fmaxf(s_base * kClips[ci], 1e-7f), 65504.f));
    const float sf = __half2float(sh), inv_s = 1.f / sf;
    float err = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float q = float(max(-8, min(7, __float2int_rn(v[j] * inv_s))));
      const float d = v[j] - q * sf;
      err += d * d;
    }
#pragma unroll
    for (int mask = 1; mask <= kMaxMask; mask <<= 1) err += __shfl_xor_sync(gm, err, mask);
    if (err < best_err) {
      best_err = err;
      best_sh = sh;
    }
  }
  const float inv_s = 1.f / __half2float(best_sh);
  std::uint32_t packed = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int q = max(-8, min(7, __float2int_rn(v[j] * inv_s)));
    packed |= (static_cast<std::uint32_t>(q & 0xF) << (4 * j));
  }
  *reinterpret_cast<std::uint32_t*>(q_out + std::size_t(row) * (cols / 2) + col / 2) = packed;
  if (lane_in_grp == 0) s_out_gn[std::size_t(g) * rows + row] = best_sh;
}

template <int GroupSize>
__global__ void __launch_bounds__(256)
rms_norm_quant_int4_kernel(const __half* __restrict__ x, const float* __restrict__ norm_w,
                           std::uint8_t* __restrict__ q_codes, __half* __restrict__ q_scale_gn, int scale_stride) {
  constexpr int kLanes = GroupSize / 8;
  const int row = blockIdx.x, tid = threadIdx.x;
  const int grp = tid / kLanes, lane_in_grp = tid & (kLanes - 1), col0 = tid * 8;

  const uint4 xraw = reinterpret_cast<const uint4*>(x + std::size_t(row) * k_dec_dim)[tid];
  const __half2* xh = reinterpret_cast<const __half2*>(&xraw);
  float v[8], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 xf = __half22float2(xh[i]);
    v[2 * i] = xf.x, v[2 * i + 1] = xf.y;
    ss += xf.x * xf.x + xf.y * xf.y;
  }
  __shared__ float wbuf[8];
  const float total_ss = block_reduce_sum_8(ss, wbuf);
  const float rstd = rsqrtf(total_ss * (1.f / float(k_dec_dim)) + k_dec_eps);

  const float4 n0 = *reinterpret_cast<const float4*>(norm_w + col0);
  const float4 n1 = *reinterpret_cast<const float4*>(norm_w + col0 + 4);
  const float nw[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= rstd * nw[j];
  walsh_hadamard_w4<GroupSize>(v, lane_in_grp);
  __half sh;
  const std::uint32_t packed = pack_int4_group<GroupSize>(v, 1.0f, sh);
  reinterpret_cast<std::uint32_t*>(q_codes + std::size_t(row) * (k_dec_dim / 2))[tid] = packed;
  if (lane_in_grp == 0) q_scale_gn[std::size_t(grp) * scale_stride + row] = sh;
}

}

void launch_add_scaled_norm_quant(int rows, __half* x, const __nv_bfloat16* y, const float* scale,
                                  const float* next_norm, std::int8_t* q_codes, float* q_scale, cudaStream_t stream) {
  add_scaled_rms_norm_quant_kernel<<<rows, 128, 0, stream>>>(x, y, scale, next_norm, q_codes, q_scale);
  CUDA_CHECK(cudaGetLastError());
}

void launch_quantize_weight_w4a4(const float* w_f32, int rows, int cols, int group, std::uint8_t* q_out,
                                 __half* s_out_gn, cudaStream_t stream) {
  const int n_groups = rows * (cols / group);
  if (group == 128)
    quantize_weight_w4a4_kernel<128><<<blocks_for(n_groups, 16), 256, 0, stream>>>(w_f32, rows, cols, q_out, s_out_gn);
  else
    quantize_weight_w4a4_kernel<64><<<blocks_for(n_groups, 32), 256, 0, stream>>>(w_f32, rows, cols, q_out, s_out_gn);
  CUDA_CHECK(cudaGetLastError());
}

void launch_rms_norm_quant_int4(int rows, int  , const __half* x, const float* norm_w,
                                std::uint8_t* q_codes, __half* q_scale_gn, int scale_stride, cudaStream_t stream) {
  rms_norm_quant_int4_kernel<128><<<rows, 256, 0, stream>>>(x, norm_w, q_codes, q_scale_gn, scale_stride);
  CUDA_CHECK(cudaGetLastError());
}

}
