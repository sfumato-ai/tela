#pragma once

#include "kernels/linear/convrot.cuh"
#include "kernels/linear/int4_common.cuh"
#include "models/h3/kernels/video_vae_kernels.h"

namespace h3::vae {

inline constexpr unsigned k_all_lanes = h3::linear::int4::detail::kAllLanes;

__device__ __forceinline__ float block_reduce_sum_8(float val, float (&wbuf)[8]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(k_all_lanes, val, off);
  if (lane == 0) wbuf[warp] = val;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) total += wbuf[w];
  return total;
}

__device__ __forceinline__ void rms_norm_quant_int4_128(
    float (&v)[8], float ss, int row, const float* __restrict__ norm_w,
    std::uint8_t* __restrict__ q_codes, __half* __restrict__ q_scale_gn, int scale_stride) {
  const int tid = threadIdx.x, grp = tid >> 4, lane_in_grp = tid & 15, col0 = tid * 8;
  __shared__ float wbuf[8];
  const float rstd = rsqrtf(block_reduce_sum_8(ss, wbuf) * (1.f / float(k_dec_dim)) + k_dec_eps);
  const float4 n0 = *reinterpret_cast<const float4*>(norm_w + col0);
  const float4 n1 = *reinterpret_cast<const float4*>(norm_w + col0 + 4);
  const float nw[8] = {n0.x, n0.y, n0.z, n0.w, n1.x, n1.y, n1.z, n1.w};
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= rstd * nw[j];
  h3::linear::int4::detail::walsh_hadamard<128>(v, lane_in_grp);
  __half sh;
  const std::uint32_t packed = h3::linear::int4::detail::quantize_group_pack<128>(v, 1.0f, sh);
  reinterpret_cast<std::uint32_t*>(q_codes + std::size_t(row) * (k_dec_dim / 2))[tid] = packed;
  if (lane_in_grp == 0) q_scale_gn[std::size_t(grp) * scale_stride + row] = sh;
}

__device__ __forceinline__ void rms_norm_convrot_quant_int8(
    float (&v)[16], float ss, int row, const float* __restrict__ norm_w,
    std::int8_t* __restrict__ q_codes, float* __restrict__ q_scale) {
  __shared__ float smem[8 * linear::k_convrot_group16_smem_stride];
  __shared__ float wbuf_ss[4], wbuf_peak[4];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int hw = tid >> 4, t = tid & 15;
  const unsigned half_mask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(k_all_lanes, ss, off);
  if (lane == 0) wbuf_ss[warp] = ss;
  __syncthreads();
  const float rstd = rsqrtf((wbuf_ss[0] + wbuf_ss[1] + wbuf_ss[2] + wbuf_ss[3]) * (1.f / float(k_dec_dim)) + k_dec_eps);
  const float4* nw4 = reinterpret_cast<const float4*>(norm_w + tid * 16);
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
  const float top = fmaxf(fmaxf(fmaxf(wbuf_peak[0], wbuf_peak[1]), fmaxf(wbuf_peak[2], wbuf_peak[3])), 1e-30f);
  const float inv = 127.f / top;
  if (tid == 0) q_scale[row] = top / 127.f;
  uint4 packed;
  auto* dst = reinterpret_cast<std::int8_t*>(&packed);
#pragma unroll
  for (int i = 0; i < 16; ++i)
    dst[i] = static_cast<std::int8_t>(fminf(127.f, fmaxf(-127.f, rintf(v[i] * inv))));
  reinterpret_cast<uint4*>(q_codes + std::size_t(row) * k_dec_dim)[tid] = packed;
}

}
