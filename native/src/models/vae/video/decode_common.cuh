#pragma once

#include "kernels/linear/int4_common.cuh"
#include "models/vae/video/decode_kernels.h"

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

template <int GroupSize>
__device__ __forceinline__ unsigned subgrp_mask() {
  return h3::linear::int4::detail::subgroup_mask<GroupSize>();
}

template <int GroupSize>
__device__ __forceinline__ void walsh_hadamard_w4(float (&v)[8], int lane_in_grp) {
  h3::linear::int4::detail::walsh_hadamard<GroupSize>(v, lane_in_grp);
}

template <int GroupSize>
__device__ __forceinline__ std::uint32_t pack_int4_group(const float (&v)[8], float clip, __half& scale_out) {
  return h3::linear::int4::detail::quantize_group_pack<GroupSize>(v, clip, scale_out);
}

}
