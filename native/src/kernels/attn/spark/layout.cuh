#pragma once

#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"

#include <cstdint>

namespace h3::attn::spark {

constexpr float k_neg = -3.0e38f;
constexpr float k_fp8_v_max = 0.98f;
constexpr float k_masked = -1.0e37f;
constexpr float k_scale_log2 = 0.08838834764831845f * 1.4426950408889634f;
constexpr float k_pv_tau = -11.0f;

__host__ __device__ __forceinline__ int permute_dim(int d) {
  const int chunk = d >> 5, rem = d & 31, half = rem >> 4, r2 = rem & 15;
  return chunk * 32 + 8 * (r2 >> 2) + 4 * half + (r2 & 3);
}

// XOR swizzle of a staged pooled-K tile (64 rows of 128 B), in 16-byte chunks.
__device__ __forceinline__ int swizzle_k(int row) { return (row & 3) * 2; }

__device__ __forceinline__ std::int8_t to_int8(float x, float inverse) {
  return static_cast<std::int8_t>(max(-127, min(127, __float2int_rn(x * inverse))));
}

__device__ __forceinline__ uint32_t pack_clamped_s8x4(float a, float b, float c, float d, float inv) {
  const uint32_t qa = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(a, inv)));
  const uint32_t qb = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(b, inv)));
  const uint32_t qc = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(c, inv)));
  const uint32_t qd = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(d, inv)));
  return qa | (qb << 8) | (qc << 16) | (qd << 24);
}

__device__ __forceinline__ uint32_t s8x4_to_e4m3x4(uint32_t w) {
#if __CUDA_ARCH__ >= 890
  constexpr float s = k_fp8_v_max / 127.0f;
  return ptx::pack_e4m3(float(static_cast<std::int8_t>(w & 0xffu)) * s,
                        float(static_cast<std::int8_t>((w >> 8) & 0xffu)) * s,
                        float(static_cast<std::int8_t>((w >> 16) & 0xffu)) * s,
                        float(static_cast<std::int8_t>(w >> 24)) * s);
#else
  (void)w;
  __trap();
  return 0;
#endif
}

__device__ __forceinline__ int map_row(int t, const std::int32_t* permutation, const std::int32_t* order, int rows,
                                       int video_tokens, int head) {
  const int s = t < video_tokens ? permutation[std::size_t(head) * video_tokens + t] : t;
  return order ? order[std::size_t(head) * rows + s] : s;
}

__device__ __forceinline__ float max_of_block(float x, float* scratch) {
  const int d = threadIdx.x;
  scratch[d] = x;
  __syncthreads();
  for (int w = 64; w; w >>= 1) {
    if (d < w) scratch[d] = fmaxf(scratch[d], scratch[d + w]);
    __syncthreads();
  }
  const float result = scratch[0];
  __syncthreads();
  return result;
}

constexpr int k_chunks = head_dim / 32;
constexpr int k_score_tiles = tile / 8;
constexpr int k_row = head_dim;

__device__ __forceinline__ void tile_qk(const std::int8_t* k_tile, const uint32_t (&qa)[k_chunks][4], int g, int qd,
                                        std::int32_t (&s_acc)[k_score_tiles][4]) {
#pragma unroll
  for (int nt = 0; nt < k_score_tiles; ++nt) {
    s_acc[nt][0] = 0, s_acc[nt][1] = 0, s_acc[nt][2] = 0, s_acc[nt][3] = 0;
    const int r = nt * 8 + g;
    const std::int8_t* krow = k_tile + r * k_row + ((qd & 1) << 3);
    const int swizzle = swizzle_k(r), high = qd >> 1;
#pragma unroll
    for (int kc = 0; kc < k_chunks; ++kc) {
      const uint2 kb = *reinterpret_cast<const uint2*>(krow + (((kc * 2 + high) ^ swizzle) << 4));
      ptx::mma_s8_sat(s_acc[nt], qa[kc], kb.x, kb.y);
    }
  }
}

__device__ __forceinline__ void copy_async16_cached(void* dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(uint32_t(__cvta_generic_to_shared(dst))), "l"(src));
}
__device__ __forceinline__ void commit_copies() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void wait_copies() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N));
}

struct SummaryScratch {
  float scores[tile];
  int e_row[tile];
  float k_mean[head_dim];
  float anchor[head_dim];
  float reduce[head_dim];
  float smax, sden, slm;
};

__device__ __forceinline__ float quantize_row_s8_128(float val, float* reduce, int tid, float min_scale,
                                                     std::int8_t* dst) {
  if (tid < head_dim) reduce[tid] = fabsf(val);
  __syncthreads();
  for (int width = head_dim / 2; width; width >>= 1) {
    if (tid < width) reduce[tid] = fmaxf(reduce[tid], reduce[tid + width]);
    __syncthreads();
  }
  const float scale = fmaxf(reduce[0] / 127.0f, min_scale);
  if (tid < head_dim) dst[permute_dim(tid)] = to_int8(val, 1.f / scale);
  return scale;
}

template <int Warps, bool FusePool>
__device__ __forceinline__ void summarize_tile_keys(const __nv_bfloat16* bf16, const float* anchor_s, float* scores,
                                                    float* reduce, float& smax, float& sden, float& slm, int len,
                                                    int tid, int warp, int lane, float a_d, __nv_bfloat16& sk_bf,
                                                    float& pm_acc) {
  for (int i = warp; i < len; i += Warps) {
    float dot = 0.f;
    const __nv_bfloat16* row = bf16 + i * head_dim;
#pragma unroll
    for (int c = lane; c < head_dim; c += 32) dot = fmaf(__bfloat162float(row[c]), anchor_s[c], dot);
#pragma unroll
    for (int off = 16; off; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    if (lane == 0) scores[i] = dot * k_scale_log2;
  }
  __syncthreads();
  if (tid < 32) {
    float m = tid < len ? scores[tid] : k_neg;
    if (tid + 32 < len) m = fmaxf(m, scores[tid + 32]);
#pragma unroll
    for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    if (tid == 0) smax = m;
  }
  __syncthreads();
  if (tid < len) scores[tid] = exp2f(scores[tid] - smax);
  __syncthreads();
  if (tid == 0) {
    float den = 0.f;
#pragma unroll 4
    for (int i = 0; i < len; ++i) den += scores[i];
    sden = den;
  }
  __syncthreads();

  float sk = 0.f;
  pm_acc = 0.f;
  sk_bf = __float2bfloat16(0.f);
  if (tid < head_dim) {
#pragma unroll 4
    for (int i = 0; i < len; ++i) {
      const float kf = __bfloat162float(bf16[i * head_dim + tid]);
      sk = fmaf(scores[i], kf, sk);
      if constexpr (FusePool) pm_acc += kf;
    }
    sk /= sden;
    sk_bf = __float2bfloat16(sk);
    reduce[tid] = a_d * sk;
  }
  __syncthreads();
  for (int width = head_dim / 2; width; width >>= 1) {
    if (tid < width) reduce[tid] += reduce[tid + width];
    __syncthreads();
  }
  if (tid == 0) slm = smax + log2f(sden) - reduce[0] * k_scale_log2;
  __syncthreads();
}

}
