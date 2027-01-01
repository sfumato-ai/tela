#include "models/magi2/kernels/ops.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/reduce.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::magi2::ops {
namespace {

constexpr int k_block = 256;
constexpr int k_streams = 4;
constexpr int k_sinkhorn_iters = 20;
constexpr float k_sinkhorn_eps = 1e-12f;
constexpr int k_rope_bands = 12;
constexpr int k_rope_half = 48;
constexpr int k_rope_dim = 96;
constexpr int k_time_dim = 64;
constexpr int k_time_half = 32;
constexpr float k_neg_ln_10000 = -9.210340371976184f;

using kernels::is_aligned16;

__device__ __forceinline__ float bf16_roundtrip_f32(float v) { return to_f32(from_f32<__nv_bfloat16>(v)); }

__device__ __forceinline__ std::uint32_t bf16_add_pair(std::uint32_t a_pair, std::uint32_t b_pair) {
  return kernels::pack_bf16x2(kernels::bf16_lo_to_f32(a_pair) + kernels::bf16_lo_to_f32(b_pair),
                              kernels::bf16_hi_to_f32(a_pair) + kernels::bf16_hi_to_f32(b_pair));
}

__device__ __forceinline__ float bf16x8_sum_sq(uint4 v) {
  const float x0 = kernels::bf16_lo_to_f32(v.x);
  const float x1 = kernels::bf16_hi_to_f32(v.x);
  const float x2 = kernels::bf16_lo_to_f32(v.y);
  const float x3 = kernels::bf16_hi_to_f32(v.y);
  const float x4 = kernels::bf16_lo_to_f32(v.z);
  const float x5 = kernels::bf16_hi_to_f32(v.z);
  const float x6 = kernels::bf16_lo_to_f32(v.w);
  const float x7 = kernels::bf16_hi_to_f32(v.w);
  return fmaf(x0, x0,
              fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, x7 * x7)))))));
}

__device__ __forceinline__ void mhc_sinkhorn_warp4(const float* __restrict__ row, __nv_bfloat16* __restrict__ post_out,
                                                   __nv_bfloat16* __restrict__ res_out, int lane) {
  if (lane >= 4) return;
  const int i = lane;
  post_out[i] = from_f32<__nv_bfloat16>(2.0f * kernels::sigmoid_f32(row[4 + i]));

  const float r0 = row[8 + i * 4 + 0];
  const float r1 = row[8 + i * 4 + 1];
  const float r2 = row[8 + i * 4 + 2];
  const float r3 = row[8 + i * 4 + 3];
  const float mx = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
  const float e0 = expf(r0 - mx);
  const float e1 = expf(r1 - mx);
  const float e2 = expf(r2 - mx);
  const float e3 = expf(r3 - mx);
  const float inv = 1.0f / (e0 + e1 + e2 + e3);
  float m0 = e0 * inv + k_sinkhorn_eps;
  float m1 = e1 * inv + k_sinkhorn_eps;
  float m2 = e2 * inv + k_sinkhorn_eps;
  float m3 = e3 * inv + k_sinkhorn_eps;

  for (int it = 0; it < k_sinkhorn_iters; ++it) {
    auto norm_col = [](float& v) {
      const float c0 = __shfl_sync(0x0Fu, v, 0);
      const float c1 = __shfl_sync(0x0Fu, v, 1);
      const float c2 = __shfl_sync(0x0Fu, v, 2);
      const float c3 = __shfl_sync(0x0Fu, v, 3);
      v *= 1.0f / (c0 + c1 + c2 + c3 + k_sinkhorn_eps);
    };
    norm_col(m0);
    norm_col(m1);
    norm_col(m2);
    norm_col(m3);
    const float inv_r = 1.0f / (m0 + m1 + m2 + m3 + k_sinkhorn_eps);
    m0 *= inv_r;
    m1 *= inv_r;
    m2 *= inv_r;
    m3 *= inv_r;
  }

  res_out[i * 4 + 0] = from_f32<__nv_bfloat16>(m0);
  res_out[i * 4 + 1] = from_f32<__nv_bfloat16>(m1);
  res_out[i * 4 + 2] = from_f32<__nv_bfloat16>(m2);
  res_out[i * 4 + 3] = from_f32<__nv_bfloat16>(m3);
}

__global__ void __launch_bounds__(k_block)
mhc_sinkhorn_kernel(const float* __restrict__ h_logits, __nv_bfloat16* __restrict__ h_post,
                    __nv_bfloat16* __restrict__ h_res, int tokens) {
  const int t = int(blockIdx.x) * k_block + int(threadIdx.x);
  if (t >= tokens) return;

  const float* row = h_logits + std::size_t(t) * 24u;
  __nv_bfloat16* post_out = h_post + std::size_t(t) * 4u;
  __nv_bfloat16* res_out = h_res + std::size_t(t) * 16u;

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    post_out[i] = from_f32<__nv_bfloat16>(2.0f * kernels::sigmoid_f32(row[4 + i]));
  }

  float m[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float r0 = row[8 + i * 4 + 0];
    const float r1 = row[8 + i * 4 + 1];
    const float r2 = row[8 + i * 4 + 2];
    const float r3 = row[8 + i * 4 + 3];
    const float mx = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
    const float e0 = expf(r0 - mx);
    const float e1 = expf(r1 - mx);
    const float e2 = expf(r2 - mx);
    const float e3 = expf(r3 - mx);
    const float inv = 1.0f / (e0 + e1 + e2 + e3);
    m[i][0] = e0 * inv + k_sinkhorn_eps;
    m[i][1] = e1 * inv + k_sinkhorn_eps;
    m[i][2] = e2 * inv + k_sinkhorn_eps;
    m[i][3] = e3 * inv + k_sinkhorn_eps;
  }

  for (int it = 0; it < k_sinkhorn_iters; ++it) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float inv_c = 1.0f / (m[0][j] + m[1][j] + m[2][j] + m[3][j] + k_sinkhorn_eps);
      m[0][j] *= inv_c;
      m[1][j] *= inv_c;
      m[2][j] *= inv_c;
      m[3][j] *= inv_c;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float inv_r = 1.0f / (m[i][0] + m[i][1] + m[i][2] + m[i][3] + k_sinkhorn_eps);
      m[i][0] *= inv_r;
      m[i][1] *= inv_r;
      m[i][2] *= inv_r;
      m[i][3] *= inv_r;
    }
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      res_out[i * 4 + j] = from_f32<__nv_bfloat16>(m[i][j]);
    }
  }
}

__device__ __forceinline__ std::uint32_t mhc_pre_pair(std::uint32_t v0, std::uint32_t v1, std::uint32_t v2,
                                                      std::uint32_t v3, float w0, float w1, float w2, float w3) {
  const float a0 = fmaf(w3, kernels::bf16_lo_to_f32(v3),
                        fmaf(w2, kernels::bf16_lo_to_f32(v2),
                             fmaf(w1, kernels::bf16_lo_to_f32(v1), w0 * kernels::bf16_lo_to_f32(v0))));
  const float a1 = fmaf(w3, kernels::bf16_hi_to_f32(v3),
                        fmaf(w2, kernels::bf16_hi_to_f32(v2),
                             fmaf(w1, kernels::bf16_hi_to_f32(v1), w0 * kernels::bf16_hi_to_f32(v0))));
  return kernels::pack_bf16x2(a0, a1);
}

__global__ void __launch_bounds__(k_block)
mhc_mix_pre_vec8_kernel(const uint4* __restrict__ s, const float* __restrict__ h_logits, uint4* __restrict__ inp,
                        int tokens, int vec_cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(tokens) * std::size_t(vec_cols);
  if (idx >= total) return;

  const std::size_t t = idx / std::size_t(vec_cols);
  const std::size_t vc = idx - t * std::size_t(vec_cols);
  const float* pre = h_logits + t * 24u;
  const float w0 = bf16_roundtrip_f32(kernels::sigmoid_f32(pre[0]));
  const float w1 = bf16_roundtrip_f32(kernels::sigmoid_f32(pre[1]));
  const float w2 = bf16_roundtrip_f32(kernels::sigmoid_f32(pre[2]));
  const float w3 = bf16_roundtrip_f32(kernels::sigmoid_f32(pre[3]));

  const uint4* s_tok = s + t * 4u * std::size_t(vec_cols) + vc;
  const uint4 v0 = s_tok[0];
  const uint4 v1 = s_tok[std::size_t(vec_cols)];
  const uint4 v2 = s_tok[2u * std::size_t(vec_cols)];
  const uint4 v3 = s_tok[3u * std::size_t(vec_cols)];

  inp[idx] = make_uint4(mhc_pre_pair(v0.x, v1.x, v2.x, v3.x, w0, w1, w2, w3),
                        mhc_pre_pair(v0.y, v1.y, v2.y, v3.y, w0, w1, w2, w3),
                        mhc_pre_pair(v0.z, v1.z, v2.z, v3.z, w0, w1, w2, w3),
                        mhc_pre_pair(v0.w, v1.w, v2.w, v3.w, w0, w1, w2, w3));
}

__global__ void __launch_bounds__(k_block)
mhc_mix_pre_scalar_kernel(const __nv_bfloat16* __restrict__ s, const float* __restrict__ h_logits,
                          __nv_bfloat16* __restrict__ inp, int tokens, int width) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(tokens) * std::size_t(width);
  if (idx >= total) return;

  const std::size_t t = idx / std::size_t(width);
  const std::size_t c = idx - t * std::size_t(width);
  const float* pre = h_logits + t * 24u;
  const __nv_bfloat16* s_tok = s + t * 4u * std::size_t(width) + c;
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float wk = bf16_roundtrip_f32(kernels::sigmoid_f32(pre[k]));
    acc = fmaf(wk, to_f32(s_tok[std::size_t(k) * std::size_t(width)]), acc);
  }
  inp[idx] = from_f32<__nv_bfloat16>(acc);
}

template <int Threads, int VecsPerThread>
__global__ void __launch_bounds__(Threads)
mhc_pre_rms_norm_vec8_kernel(const uint4* __restrict__ s, const float* __restrict__ h_logits,
                             const float* __restrict__ pre_norm, float eps, __nv_bfloat16* __restrict__ h_post,
                             __nv_bfloat16* __restrict__ h_res, uint4* __restrict__ inp, int tokens, int vec_cols) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float shared[Threads / 32];
  __shared__ float s_w[4];

  const float* row_logits = h_logits + std::size_t(t) * 24u;
  if (tid < 4) s_w[tid] = bf16_roundtrip_f32(kernels::sigmoid_f32(row_logits[tid]));
  __syncthreads();

  const float w0 = s_w[0];
  const float w1 = s_w[1];
  const float w2 = s_w[2];
  const float w3 = s_w[3];

  const std::size_t vc_stride = static_cast<std::size_t>(vec_cols);
  const uint4* s_tok = s + std::size_t(t) * 4u * vc_stride;
  uint4* dst = inp + std::size_t(t) * vc_stride;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();

  uint4 held[VecsPerThread];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < VecsPerThread; ++i) {
    const int vc = tid + i * Threads;
    if (vc < vec_cols) {
      const uint4 v0 = l2::ld_kv<l2::Evict::first>(s_tok + vc, pol);
      const uint4 v1 = l2::ld_kv<l2::Evict::first>(s_tok + vc_stride + vc, pol);
      const uint4 v2 = l2::ld_kv<l2::Evict::first>(s_tok + 2u * vc_stride + vc, pol);
      const uint4 v3 = l2::ld_kv<l2::Evict::first>(s_tok + 3u * vc_stride + vc, pol);
      const uint4 y = make_uint4(mhc_pre_pair(v0.x, v1.x, v2.x, v3.x, w0, w1, w2, w3),
                                 mhc_pre_pair(v0.y, v1.y, v2.y, v3.y, w0, w1, w2, w3),
                                 mhc_pre_pair(v0.z, v1.z, v2.z, v3.z, w0, w1, w2, w3),
                                 mhc_pre_pair(v0.w, v1.w, v2.w, v3.w, w0, w1, w2, w3));
      held[i] = y;
      ss += bf16x8_sum_sq(y);
    }
  }

  const float inv = rsqrtf(kernels::block_reduce_sum<Threads>(ss, shared) / static_cast<float>(vec_cols * 8) + eps);
  const float4* pn4 = reinterpret_cast<const float4*>(pre_norm);

#pragma unroll
  for (int i = 0; i < VecsPerThread; ++i) {
    const int vc = tid + i * Threads;
    if (vc < vec_cols) {
      const uint4 y = held[i];
      const float4 p0 = __ldg(pn4 + vc * 2);
      const float4 p1 = __ldg(pn4 + vc * 2 + 1);
      dst[vc] = make_uint4(kernels::pack_bf16x2(kernels::bf16_lo_to_f32(y.x) * inv * p0.x,
                                                kernels::bf16_hi_to_f32(y.x) * inv * p0.y),
                           kernels::pack_bf16x2(kernels::bf16_lo_to_f32(y.y) * inv * p0.z,
                                                kernels::bf16_hi_to_f32(y.y) * inv * p0.w),
                           kernels::pack_bf16x2(kernels::bf16_lo_to_f32(y.z) * inv * p1.x,
                                                kernels::bf16_hi_to_f32(y.z) * inv * p1.y),
                           kernels::pack_bf16x2(kernels::bf16_lo_to_f32(y.w) * inv * p1.z,
                                                kernels::bf16_hi_to_f32(y.w) * inv * p1.w));
    }
  }

  if (tid < 4) {
    mhc_sinkhorn_warp4(row_logits, h_post + std::size_t(t) * 4u, h_res + std::size_t(t) * 16u, tid);
  }
}

__global__ void __launch_bounds__(k_block)
mhc_pre_rms_norm_scalar_kernel(const __nv_bfloat16* __restrict__ s, const float* __restrict__ h_logits,
                               const float* __restrict__ pre_norm, float eps, __nv_bfloat16* __restrict__ h_post,
                               __nv_bfloat16* __restrict__ h_res, __nv_bfloat16* __restrict__ inp, int tokens,
                               int width) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float shared[k_block / 32];
  __shared__ float s_w[4];

  const float* row_logits = h_logits + std::size_t(t) * 24u;
  if (tid < 4) s_w[tid] = bf16_roundtrip_f32(kernels::sigmoid_f32(row_logits[tid]));
  __syncthreads();

  const float w0 = s_w[0];
  const float w1 = s_w[1];
  const float w2 = s_w[2];
  const float w3 = s_w[3];

  const std::size_t w_stride = static_cast<std::size_t>(width);
  const __nv_bfloat16* s_tok = s + std::size_t(t) * 4u * w_stride;
  __nv_bfloat16* dst = inp + std::size_t(t) * w_stride;

  float ss = 0.0f;
  for (int c = tid; c < width; c += k_block) {
    const float y = bf16_roundtrip_f32(
        fmaf(w3, to_f32(s_tok[3u * w_stride + c]),
             fmaf(w2, to_f32(s_tok[2u * w_stride + c]),
                  fmaf(w1, to_f32(s_tok[w_stride + c]), w0 * to_f32(s_tok[c])))));
    ss = fmaf(y, y, ss);
  }
  const float inv = rsqrtf(kernels::block_reduce_sum<k_block>(ss, shared) / static_cast<float>(width) + eps);
  for (int c = tid; c < width; c += k_block) {
    const float y = bf16_roundtrip_f32(
        fmaf(w3, to_f32(s_tok[3u * w_stride + c]),
             fmaf(w2, to_f32(s_tok[2u * w_stride + c]),
                  fmaf(w1, to_f32(s_tok[w_stride + c]), w0 * to_f32(s_tok[c])))));
    dst[c] = from_f32<__nv_bfloat16>(y * inv * __ldg(pre_norm + c));
  }

  if (tid < 4) {
    mhc_sinkhorn_warp4(row_logits, h_post + std::size_t(t) * 4u, h_res + std::size_t(t) * 16u, tid);
  }
}

__device__ __forceinline__ std::uint32_t mhc_post_pair(std::uint32_t b_pair, std::uint32_t r0_pair,
                                                       std::uint32_t r1_pair, std::uint32_t r2_pair,
                                                       std::uint32_t r3_pair, float p, float m0, float m1, float m2,
                                                       float m3) {
  const float y0 = fmaf(p, kernels::bf16_lo_to_f32(b_pair),
                        m0 * kernels::bf16_lo_to_f32(r0_pair) + m1 * kernels::bf16_lo_to_f32(r1_pair) +
                            m2 * kernels::bf16_lo_to_f32(r2_pair) + m3 * kernels::bf16_lo_to_f32(r3_pair));
  const float y1 = fmaf(p, kernels::bf16_hi_to_f32(b_pair),
                        m0 * kernels::bf16_hi_to_f32(r0_pair) + m1 * kernels::bf16_hi_to_f32(r1_pair) +
                            m2 * kernels::bf16_hi_to_f32(r2_pair) + m3 * kernels::bf16_hi_to_f32(r3_pair));
  return kernels::pack_bf16x2(y0, y1);
}

template <bool HasAdd>
__global__ void __launch_bounds__(k_block)
mhc_post_vec8_kernel(const uint4* s_in, const uint4* __restrict__ branch_out, const uint4* __restrict__ branch_add,
                     const __nv_bfloat16* __restrict__ h_post, const __nv_bfloat16* __restrict__ h_res, uint4* s_out,
                     int tokens, int vec_cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(tokens) * std::size_t(vec_cols);
  if (idx >= total) return;

  const std::size_t t = idx / std::size_t(vec_cols);
  const std::size_t vc = idx - t * std::size_t(vec_cols);
  const std::size_t s_base = t * 4u * std::size_t(vec_cols) + vc;

  uint4 b_raw = branch_out[idx];
  if constexpr (HasAdd) {
    const uint4 a_raw = branch_add[idx];
    b_raw = make_uint4(bf16_add_pair(b_raw.x, a_raw.x), bf16_add_pair(b_raw.y, a_raw.y),
                       bf16_add_pair(b_raw.z, a_raw.z), bf16_add_pair(b_raw.w, a_raw.w));
  }
  const uint4 r0 = s_in[s_base];
  const uint4 r1 = s_in[s_base + std::size_t(vec_cols)];
  const uint4 r2 = s_in[s_base + 2u * std::size_t(vec_cols)];
  const uint4 r3 = s_in[s_base + 3u * std::size_t(vec_cols)];

  const __nv_bfloat16* hp = h_post + t * 4u;
  const __nv_bfloat16* hr = h_res + t * 16u;
  const std::uint64_t pol = HasAdd ? l2::policy<l2::Evict::first>() : 0ull;

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float p = to_f32(hp[i]);
    const float m0 = to_f32(hr[i * 4 + 0]);
    const float m1 = to_f32(hr[i * 4 + 1]);
    const float m2 = to_f32(hr[i * 4 + 2]);
    const float m3 = to_f32(hr[i * 4 + 3]);
    const uint4 out_v = make_uint4(
        mhc_post_pair(b_raw.x, r0.x, r1.x, r2.x, r3.x, p, m0, m1, m2, m3),
        mhc_post_pair(b_raw.y, r0.y, r1.y, r2.y, r3.y, p, m0, m1, m2, m3),
        mhc_post_pair(b_raw.z, r0.z, r1.z, r2.z, r3.z, p, m0, m1, m2, m3),
        mhc_post_pair(b_raw.w, r0.w, r1.w, r2.w, r3.w, p, m0, m1, m2, m3));
    // evict_first on HasAdd (MoE exit: cold until next layer); write-allocate on !HasAdd (Attn exit -> L2 MLP pre).
    if constexpr (HasAdd) {
      l2::st16<l2::Evict::first>(s_out + s_base + std::size_t(i) * std::size_t(vec_cols), out_v, pol);
    } else {
      s_out[s_base + std::size_t(i) * std::size_t(vec_cols)] = out_v;
    }
  }
}

template <bool HasAdd>
__global__ void __launch_bounds__(k_block)
mhc_post_scalar_kernel(const __nv_bfloat16* s_in, const __nv_bfloat16* __restrict__ branch_out,
                       const __nv_bfloat16* __restrict__ branch_add, const __nv_bfloat16* __restrict__ h_post,
                       const __nv_bfloat16* __restrict__ h_res, __nv_bfloat16* s_out, int tokens, int width) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(tokens) * std::size_t(width);
  if (idx >= total) return;

  const std::size_t t = idx / std::size_t(width);
  const std::size_t c = idx - t * std::size_t(width);
  const std::size_t s_base = t * 4u * std::size_t(width) + c;

  float b = to_f32(branch_out[idx]);
  if constexpr (HasAdd) b = bf16_roundtrip_f32(b + to_f32(branch_add[idx]));
  const float s0 = to_f32(s_in[s_base]);
  const float s1 = to_f32(s_in[s_base + std::size_t(width)]);
  const float s2 = to_f32(s_in[s_base + 2u * std::size_t(width)]);
  const float s3 = to_f32(s_in[s_base + 3u * std::size_t(width)]);

  const __nv_bfloat16* hp = h_post + t * 4u;
  const __nv_bfloat16* hr = h_res + t * 16u;

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float y = fmaf(to_f32(hp[i]), b,
                         to_f32(hr[i * 4 + 0]) * s0 + to_f32(hr[i * 4 + 1]) * s1 + to_f32(hr[i * 4 + 2]) * s2 +
                             to_f32(hr[i * 4 + 3]) * s3);
    s_out[s_base + std::size_t(i) * std::size_t(width)] = from_f32<__nv_bfloat16>(y);
  }
}

template <bool Multimodal>
__global__ void __launch_bounds__(k_block)
compute_fourier_rope96_kernel(const float* __restrict__ coords, float* __restrict__ rope, int rows) {
  constexpr int k_axes = Multimodal ? 4 : 3;
  constexpr int k_half = k_axes * k_rope_bands;
  constexpr int k_coord_stride = Multimodal ? 10 : 9;
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(rows) * std::size_t(k_half);
  if (idx >= total) return;

  const std::size_t row = idx / std::size_t(k_half);
  const int local = int(idx - row * std::size_t(k_half));
  const int axis = local / k_rope_bands;
  const int band = local - axis * k_rope_bands;
  const float* cr = coords + row * std::size_t(k_coord_stride);

  float pos = 0.0f;
  if constexpr (Multimodal) {
    if (axis == 0) {
      pos = cr[0];
    } else {
      const int a = axis - 1;
      const float size = cr[4 + a];
      const float ref = cr[7 + a];
      const float scale = (size == 1.0f) ? 1.0f : ((ref - 1.0f) / (size - 1.0f));
      const float center = (a == 0) ? 0.0f : ((size - 1.0f) * 0.5f);
      pos = (cr[1 + a] - center) * scale;
    }
  } else {
    const float size = cr[3 + axis];
    const float ref = cr[6 + axis];
    const float scale = (size == 1.0f) ? 1.0f : ((ref - 1.0f) / (size - 1.0f));
    const float center = (axis == 0) ? 0.0f : ((size - 1.0f) * 0.5f);
    pos = (cr[axis] - center) * scale;
  }

  const float freq = expf(k_neg_ln_10000 * (float(band) / float(k_rope_bands)));
  float s = 0.0f;
  float c = 1.0f;
  kernels::sincos_cody_waite(pos * freq, s, c);
  float* out_row = rope + row * std::size_t(2 * k_half);
  out_row[local] = s;
  out_row[k_half + local] = c;
}

__device__ __forceinline__ uint4 load_u32x4_cs(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
#else
  return *static_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ void split_f32x4_to_bf16(float4 w, uint2& hi_out, uint2& lo_out) {
  const __nv_bfloat16 h0 = __float2bfloat16_rn(w.x);
  const __nv_bfloat16 h1 = __float2bfloat16_rn(w.y);
  const __nv_bfloat16 h2 = __float2bfloat16_rn(w.z);
  const __nv_bfloat16 h3 = __float2bfloat16_rn(w.w);
  const __nv_bfloat16 l0 = __float2bfloat16_rn(w.x - __bfloat162float(h0));
  const __nv_bfloat16 l1 = __float2bfloat16_rn(w.y - __bfloat162float(h1));
  const __nv_bfloat16 l2 = __float2bfloat16_rn(w.z - __bfloat162float(h2));
  const __nv_bfloat16 l3 = __float2bfloat16_rn(w.w - __bfloat162float(h3));
  const __nv_bfloat162 p0(h0, h1);
  const __nv_bfloat162 p1(h2, h3);
  const __nv_bfloat162 q0(l0, l1);
  const __nv_bfloat162 q1(l2, l3);
  hi_out = make_uint2(*reinterpret_cast<const std::uint32_t*>(&p0), *reinterpret_cast<const std::uint32_t*>(&p1));
  lo_out = make_uint2(*reinterpret_cast<const std::uint32_t*>(&q0), *reinterpret_cast<const std::uint32_t*>(&q1));
}

template <bool kRmsNorm, int kBN, bool kFastVec, bool kCacheX, bool kSplitK = false>
__global__ void __launch_bounds__(k_block, 2)
skinny_proj_bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ weight,
                               const float* __restrict__ bias, float* __restrict__ out, int rows, int cols,
                               int out_cols, float eps) {
  static_assert(kBN == 24 || kBN == 64);
  constexpr int k_m_rep = (kBN == 24) ? 1 : 2;
  constexpr int k_bm_sub = 32;
  constexpr int k_bm = k_bm_sub * k_m_rep;
  constexpr int k_bk = 64;
  constexpr int k_stages = (kBN == 24 && kFastVec) ? 2 : 1;
  constexpr int k_stride = k_bk + 8;
  constexpr int k_x_per_row = k_bk / 8;
  constexpr int k_x_chunks = k_bm * k_x_per_row;
  constexpr int k_x_regs = (k_x_chunks + k_block - 1) / k_block;
  constexpr int k_w_per_row = k_bk / 4;
  constexpr int k_w_chunks = kBN * k_w_per_row;
  constexpr int k_w_regs = (k_w_chunks + k_block - 1) / k_block;

  struct TileBuf {
    __nv_bfloat16 x[k_stages][k_bm][k_stride];
    __nv_bfloat16 w_hi[k_stages][kBN][k_stride];
    __nv_bfloat16 w_lo[k_stages][kBN][k_stride];
  };
  struct ReduceBuf {
    float acc[2][4][16][24];
  };
  union SharedStorage {
    TileBuf tile;
    ReduceBuf red;
  };
  __shared__ __align__(16) SharedStorage smem;
  __shared__ float s_inv_rms[k_bm];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int t4 = lane & 3;
  const int m0 = static_cast<int>(blockIdx.x) * k_bm;
  const int n0 = static_cast<int>(blockIdx.y) * kBN;
  const int sk = kSplitK ? static_cast<int>(blockIdx.z) : 0;
  const int split_k = kSplitK ? static_cast<int>(gridDim.z) : 1;
  const int total_kt = (cols + k_bk - 1) / k_bk;
  const int kt_per_split = kSplitK ? ((total_kt + split_k - 1) / split_k) : total_kt;
  const int k_begin = kSplitK ? (sk * kt_per_split * k_bk) : 0;
  const int k_end = kSplitK ? min(cols, (sk + 1) * kt_per_split * k_bk) : cols;

  float sq_load[k_x_regs];
  if constexpr (kRmsNorm) {
#pragma unroll
    for (int i = 0; i < k_x_regs; ++i) sq_load[i] = 0.0f;
  }

  auto prefetch_x = [&](int k0, uint4 (&x_reg)[k_x_regs]) {
#pragma unroll
    for (int i = 0; i < k_x_regs; ++i) {
      const int c = tid + i * k_block;
      x_reg[i] = make_uint4(0u, 0u, 0u, 0u);
      if (c < k_x_chunks) {
        const int xr = c / k_x_per_row;
        const int xc = (c - xr * k_x_per_row) * 8;
        const int gr = m0 + xr;
        const int gk = k0 + xc;
        if (gr < rows && gk < k_end) {
          const auto* xp = x + std::size_t(gr) * std::size_t(cols) + gk;
          if constexpr (kCacheX) {
            x_reg[i] = *reinterpret_cast<const uint4*>(xp);
          } else {
            x_reg[i] = load_u32x4_cs(xp);
          }
        }
      }
    }
  };

  auto prefetch_w = [&](int k0, float4 (&w_reg)[k_w_regs]) {
#pragma unroll
    for (int i = 0; i < k_w_regs; ++i) {
      const int c = tid + i * k_block;
      w_reg[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (c < k_w_chunks) {
        const int wr = c / k_w_per_row;
        const int wc = (c - wr * k_w_per_row) * 4;
        const int gn = n0 + wr;
        const int gk = k0 + wc;
        if (gn < out_cols && gk < k_end) {
          w_reg[i] = __ldg(reinterpret_cast<const float4*>(weight + std::size_t(gn) * std::size_t(cols) + gk));
        }
      }
    }
  };

  auto store_xw = [&](int stage, const uint4 (&x_reg)[k_x_regs], const float4 (&w_reg)[k_w_regs]) {
#pragma unroll
    for (int i = 0; i < k_x_regs; ++i) {
      const int c = tid + i * k_block;
      if (c < k_x_chunks) {
        const int xr = c / k_x_per_row;
        const int xc = (c - xr * k_x_per_row) * 8;
        *reinterpret_cast<uint4*>(&smem.tile.x[stage][xr][xc]) = x_reg[i];
        if constexpr (kRmsNorm) sq_load[i] += bf16x8_sum_sq(x_reg[i]);
      }
    }
#pragma unroll
    for (int i = 0; i < k_w_regs; ++i) {
      const int c = tid + i * k_block;
      if (c < k_w_chunks) {
        const int wr = c / k_w_per_row;
        const int wc = (c - wr * k_w_per_row) * 4;
        uint2 hi, lo;
        split_f32x4_to_bf16(w_reg[i], hi, lo);
        *reinterpret_cast<uint2*>(&smem.tile.w_hi[stage][wr][wc]) = hi;
        *reinterpret_cast<uint2*>(&smem.tile.w_lo[stage][wr][wc]) = lo;
      }
    }
  };

  auto load_xw_scalar = [&](int k0) {
    const __nv_bfloat16 zero = from_f32<__nv_bfloat16>(0.0f);
#pragma unroll
    for (int i = 0; i < k_x_regs; ++i) {
      const int c = tid + i * k_block;
      if (c < k_x_chunks) {
        const int xr = c / k_x_per_row;
        const int xc = (c - xr * k_x_per_row) * 8;
        const int gr = m0 + xr;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int gk = k0 + xc + j;
          const __nv_bfloat16 v = (gr < rows && gk < cols) ? x[std::size_t(gr) * std::size_t(cols) + gk] : zero;
          smem.tile.x[0][xr][xc + j] = v;
          if constexpr (kRmsNorm) {
            const float fv = to_f32(v);
            sq_load[i] = fmaf(fv, fv, sq_load[i]);
          }
        }
      }
    }
#pragma unroll
    for (int i = 0; i < k_w_regs; ++i) {
      const int c = tid + i * k_block;
      if (c < k_w_chunks) {
        const int wr = c / k_w_per_row;
        const int wc = (c - wr * k_w_per_row) * 4;
        const int gn = n0 + wr;
        float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (gn < out_cols) {
          const float* w_row = weight + std::size_t(gn) * std::size_t(cols);
          if (k0 + wc + 0 < cols) wv.x = __ldg(w_row + k0 + wc + 0);
          if (k0 + wc + 1 < cols) wv.y = __ldg(w_row + k0 + wc + 1);
          if (k0 + wc + 2 < cols) wv.z = __ldg(w_row + k0 + wc + 2);
          if (k0 + wc + 3 < cols) wv.w = __ldg(w_row + k0 + wc + 3);
        }
        uint2 hi, lo;
        split_f32x4_to_bf16(wv, hi, lo);
        *reinterpret_cast<uint2*>(&smem.tile.w_hi[0][wr][wc]) = hi;
        *reinterpret_cast<uint2*>(&smem.tile.w_lo[0][wr][wc]) = lo;
      }
    }
  };

  constexpr int k_nt = (kBN == 24) ? 3 : 2;
  constexpr int k_ksteps = (kBN == 24) ? 1 : 4;
  const int wm = warp >> 2;
  const int wk = (kBN == 24) ? (warp & 3) : 0;
  const int wn = (kBN == 24) ? 0 : (warp & 3);
  const int m_warp = wm * 16;
  const int n_warp = wn * 16;
  const int k_warp = wk * 16;

  float acc[k_m_rep][k_nt][4];
#pragma unroll
  for (int mr = 0; mr < k_m_rep; ++mr) {
#pragma unroll
    for (int nt = 0; nt < k_nt; ++nt) {
      acc[mr][nt][0] = acc[mr][nt][1] = acc[mr][nt][2] = acc[mr][nt][3] = 0.0f;
    }
  }

  auto compute_stage = [&](int stage) {
    const int a_r_off = lane & 15;
    const int a_c_off = (lane >> 4) * 8;
    const int b_r_off = ((lane >> 4) * 8) + (lane & 7);
    const int b_c_off = ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int kk = 0; kk < k_ksteps; ++kk) {
      const int k_off = k_warp + kk * 16;
      std::uint32_t a[k_m_rep][4];
#pragma unroll
      for (int mr = 0; mr < k_m_rep; ++mr) {
        kernels::ldmatrix_x4(a[mr], &smem.tile.x[stage][mr * k_bm_sub + m_warp + a_r_off][k_off + a_c_off]);
      }
      std::uint32_t bh01[4];
      std::uint32_t bl01[4];
      kernels::ldmatrix_x4(bh01, &smem.tile.w_hi[stage][n_warp + b_r_off][k_off + b_c_off]);
      kernels::ldmatrix_x4(bl01, &smem.tile.w_lo[stage][n_warp + b_r_off][k_off + b_c_off]);
#pragma unroll
      for (int mr = 0; mr < k_m_rep; ++mr) {
        kernels::mma_m16n8k16_bf16(acc[mr][0], a[mr], bh01[0], bh01[1]);
        kernels::mma_m16n8k16_bf16(acc[mr][0], a[mr], bl01[0], bl01[1]);
        kernels::mma_m16n8k16_bf16(acc[mr][1], a[mr], bh01[2], bh01[3]);
        kernels::mma_m16n8k16_bf16(acc[mr][1], a[mr], bl01[2], bl01[3]);
      }
      if constexpr (kBN == 24) {
        std::uint32_t bh2[2];
        std::uint32_t bl2[2];
        kernels::ldmatrix_x2(bh2, kernels::smem_addr(&smem.tile.w_hi[stage][16 + (lane & 7)][k_off + b_c_off]));
        kernels::ldmatrix_x2(bl2, kernels::smem_addr(&smem.tile.w_lo[stage][16 + (lane & 7)][k_off + b_c_off]));
#pragma unroll
        for (int mr = 0; mr < k_m_rep; ++mr) {
          kernels::mma_m16n8k16_bf16(acc[mr][2], a[mr], bh2[0], bh2[1]);
          kernels::mma_m16n8k16_bf16(acc[mr][2], a[mr], bl2[0], bl2[1]);
        }
      }
    }
  };

  if constexpr (kFastVec && k_stages == 2) {
    uint4 x_reg[k_x_regs];
    float4 w_reg[k_w_regs];
    prefetch_x(k_begin, x_reg);
    prefetch_w(k_begin, w_reg);
    store_xw(0, x_reg, w_reg);
    __syncthreads();
    int stage = 0;
#pragma unroll 1
    for (int k0 = k_begin; k0 < k_end; k0 += k_bk) {
      const int next_k = k0 + k_bk;
      if (next_k < k_end) {
        prefetch_x(next_k, x_reg);
        prefetch_w(next_k, w_reg);
      }
      compute_stage(stage);
      if (next_k < k_end) {
        store_xw(stage ^ 1, x_reg, w_reg);
        __syncthreads();
      }
      stage ^= 1;
    }
  } else if constexpr (kFastVec) {
    uint4 x_reg[k_x_regs];
    float4 w_reg[k_w_regs];
    prefetch_x(k_begin, x_reg);
    prefetch_w(k_begin, w_reg);
    store_xw(0, x_reg, w_reg);
#pragma unroll 1
    for (int k0 = k_begin; k0 < k_end; k0 += k_bk) {
      __syncthreads();
      const int next_k = k0 + k_bk;
      if (next_k < k_end) {
        prefetch_x(next_k, x_reg);
        prefetch_w(next_k, w_reg);
      }
      compute_stage(0);
      if (next_k < k_end) {
        __syncthreads();
        store_xw(0, x_reg, w_reg);
      }
    }
  } else {
#pragma unroll 1
    for (int k0 = k_begin; k0 < k_end; k0 += k_bk) {
      load_xw_scalar(k0);
      __syncthreads();
      compute_stage(0);
      if (k0 + k_bk < k_end) __syncthreads();
    }
  }

  if constexpr (kRmsNorm) {
#pragma unroll
    for (int i = 0; i < k_x_regs; ++i) {
      const int c = tid + i * k_block;
      float s = sq_load[i];
      s += __shfl_xor_sync(0xffffffffu, s, 4);
      s += __shfl_xor_sync(0xffffffffu, s, 2);
      s += __shfl_xor_sync(0xffffffffu, s, 1);
      if (c < k_x_chunks && (c & 7) == 0) {
        s_inv_rms[c >> 3] = kSplitK ? s : rsqrtf(s / static_cast<float>(cols) + eps);
      }
    }
    __syncthreads();
  }

  const std::size_t out_stride = static_cast<std::size_t>(out_cols) + ((kSplitK && kRmsNorm) ? 1u : 0u);
  float* dst_out = kSplitK ? (out + std::size_t(sk) * std::size_t(rows) * out_stride) : out;

  if constexpr (kBN == 24) {
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
      smem.red.acc[wm][wk][grp][nt * 8 + t4 * 2] = acc[0][nt][0];
      smem.red.acc[wm][wk][grp][nt * 8 + t4 * 2 + 1] = acc[0][nt][1];
      smem.red.acc[wm][wk][grp + 8][nt * 8 + t4 * 2] = acc[0][nt][2];
      smem.red.acc[wm][wk][grp + 8][nt * 8 + t4 * 2 + 1] = acc[0][nt][3];
    }
    __syncthreads();

    if (lane < 24) {
      const int gn = n0 + lane;
      const float b = (!kSplitK && bias != nullptr && gn < out_cols) ? __ldg(bias + gn) : 0.0f;
#pragma unroll
      for (int r_loc = 0; r_loc < 4; ++r_loc) {
        const int r16 = wk * 4 + r_loc;
        const int r_cta = m_warp + r16;
        const int gm = m0 + r_cta;
        if (gm < rows && gn < out_cols) {
          float v = smem.red.acc[wm][0][r16][lane] + smem.red.acc[wm][1][r16][lane] + smem.red.acc[wm][2][r16][lane] +
                    smem.red.acc[wm][3][r16][lane];
          if constexpr (kRmsNorm && !kSplitK) v *= s_inv_rms[r_cta];
          dst_out[std::size_t(gm) * out_stride + std::size_t(gn)] = kSplitK ? v : (v + b);
        }
      }
    } else if constexpr (kSplitK && kRmsNorm) {
      if (lane == 24 && blockIdx.y == 0) {
#pragma unroll
        for (int r_loc = 0; r_loc < 4; ++r_loc) {
          const int r_cta = m_warp + wk * 4 + r_loc;
          const int gm = m0 + r_cta;
          if (gm < rows) dst_out[std::size_t(gm) * out_stride + std::size_t(out_cols)] = s_inv_rms[r_cta];
        }
      }
    }
  } else {
    if constexpr (kSplitK && kRmsNorm) {
      if (blockIdx.y == 0 && tid < k_bm && m0 + tid < rows) {
        dst_out[std::size_t(m0 + tid) * out_stride + std::size_t(out_cols)] = s_inv_rms[tid];
      }
    }
#pragma unroll
    for (int mr = 0; mr < k_m_rep; ++mr) {
      const int r_cta0 = mr * k_bm_sub + m_warp + grp;
      const int r_cta1 = r_cta0 + 8;
      const float inv0 = (kRmsNorm && !kSplitK) ? s_inv_rms[r_cta0] : 1.0f;
      const float inv1 = (kRmsNorm && !kSplitK) ? s_inv_rms[r_cta1] : 1.0f;
      const int gm0 = m0 + r_cta0;
      const int gm1 = m0 + r_cta1;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int gn0 = n0 + n_warp + nt * 8 + t4 * 2;
        const int gn1 = gn0 + 1;
        const float b0 = (!kSplitK && bias != nullptr && gn0 < out_cols) ? __ldg(bias + gn0) : 0.0f;
        const float b1 = (!kSplitK && bias != nullptr && gn1 < out_cols) ? __ldg(bias + gn1) : 0.0f;
        if (gm0 < rows) {
          if (gn0 < out_cols) {
            dst_out[std::size_t(gm0) * out_stride + std::size_t(gn0)] =
                kSplitK ? acc[mr][nt][0] : (acc[mr][nt][0] * inv0 + b0);
          }
          if (gn1 < out_cols) {
            dst_out[std::size_t(gm0) * out_stride + std::size_t(gn1)] =
                kSplitK ? acc[mr][nt][1] : (acc[mr][nt][1] * inv0 + b1);
          }
        }
        if (gm1 < rows) {
          if (gn0 < out_cols) {
            dst_out[std::size_t(gm1) * out_stride + std::size_t(gn0)] =
                kSplitK ? acc[mr][nt][2] : (acc[mr][nt][2] * inv1 + b0);
          }
          if (gn1 < out_cols) {
            dst_out[std::size_t(gm1) * out_stride + std::size_t(gn1)] =
                kSplitK ? acc[mr][nt][3] : (acc[mr][nt][3] * inv1 + b1);
          }
        }
      }
    }
  }
}

template <bool kRmsNorm>
__global__ void __launch_bounds__(k_block)
skinny_proj_splitk_reduce_kernel(const float* __restrict__ partial, const float* __restrict__ bias,
                                 float* __restrict__ out, int rows, int cols, int out_cols, int split_k, float eps) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = static_cast<int>(blockIdx.x) * (k_block / 32) + warp;
  if (row >= rows) return;

  const std::size_t out_stride = static_cast<std::size_t>(out_cols) + (kRmsNorm ? 1u : 0u);
  const std::size_t split_stride = std::size_t(rows) * out_stride;
  const float* row_partial = partial + std::size_t(row) * out_stride;

  float inv_rms = 1.0f;
  if constexpr (kRmsNorm) {
    float sq = 0.0f;
    if (lane == 0) {
      const float* p = row_partial + std::size_t(out_cols);
#pragma unroll 1
      for (int sk = 0; sk < split_k; ++sk, p += split_stride) {
        sq += *p;
      }
      inv_rms = rsqrtf(sq / static_cast<float>(cols) + eps);
    }
    inv_rms = __shfl_sync(0xffffffffu, inv_rms, 0);
  }

#pragma unroll 1
  for (int gn = lane; gn < out_cols; gn += 32) {
    float sum = 0.0f;
    const float* p = row_partial + std::size_t(gn);
#pragma unroll 1
    for (int sk = 0; sk < split_k; ++sk, p += split_stride) {
      sum += *p;
    }
    const float b = (bias != nullptr) ? __ldg(bias + gn) : 0.0f;
    out[std::size_t(row) * std::size_t(out_cols) + std::size_t(gn)] = (kRmsNorm ? sum * inv_rms : sum) + b;
  }
}

template <class InT, bool Scatter = false, bool RmsNorm = false, bool FusedQkv = false>
__global__ void __launch_bounds__(k_block)
apply_rope96_kernel(const InT* x, const float* __restrict__ q_norm_weight, const float* __restrict__ k_norm_weight,
                    const float* __restrict__ rope, const std::int32_t* __restrict__ perm, __nv_bfloat16* q_out,
                    __nv_bfloat16* k_out, __nv_bfloat16* v_out, int rows, int total_rows, int q_heads, int kv_heads,
                    int head_dim, float eps) {
  if constexpr (RmsNorm) {
    constexpr int k_warps = k_block / 32;
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int total_heads = FusedQkv ? (q_heads + 2 * kv_heads) : q_heads;
    const std::size_t slot = std::size_t(blockIdx.x) * std::size_t(k_warps) + std::size_t(warp);
    const std::size_t total_slots = std::size_t(rows) * std::size_t(total_heads);
    if (slot >= total_slots) return;

    const std::size_t src_row = slot / std::size_t(total_heads);
    const int h_slot = static_cast<int>(slot - src_row * std::size_t(total_heads));
    std::size_t dst_row = src_row;
    if constexpr (Scatter) {
      const int mapped = perm[src_row];
      if (mapped < 0 || mapped >= total_rows) return;
      dst_row = std::size_t(mapped);
    }

    const std::size_t src_base = slot * std::size_t(head_dim);
    if constexpr (FusedQkv) {
      if (h_slot >= q_heads + kv_heads) {
        const std::size_t vh = static_cast<std::size_t>(h_slot - q_heads - kv_heads);
        const std::size_t dst_base = (dst_row * std::size_t(kv_heads) + vh) * std::size_t(head_dim);
        if (head_dim == 128 && ((reinterpret_cast<std::uintptr_t>(x) | reinterpret_cast<std::uintptr_t>(v_out)) & 7u) == 0u) {
          reinterpret_cast<uint2*>(v_out + dst_base)[lane] =
              reinterpret_cast<const uint2*>(x + src_base)[lane];
        } else {
          for (int d = lane; d < head_dim; d += 32) {
            v_out[dst_base + std::size_t(d)] = x[src_base + std::size_t(d)];
          }
        }
        return;
      }
    }

    const bool is_q = !FusedQkv || (h_slot < q_heads);
    const std::size_t head = static_cast<std::size_t>(is_q ? h_slot : (h_slot - q_heads));
    const std::size_t out_heads = static_cast<std::size_t>(is_q ? q_heads : kv_heads);
    __nv_bfloat16* out = is_q ? q_out : k_out;
    const float* norm_weight = is_q ? q_norm_weight : k_norm_weight;
    const std::size_t dst_base = (dst_row * out_heads + head) * std::size_t(head_dim);
    const float* r = rope + dst_row * std::size_t(k_rope_dim);

    if (head_dim == 128) {
      float v0 = to_f32(x[src_base + std::size_t(lane)]);
      float v1 = to_f32(x[src_base + std::size_t(lane + 32)]);
      float v2 = to_f32(x[src_base + std::size_t(lane + 64)]);
      float v3 = to_f32(x[src_base + std::size_t(lane + 96)]);
      const float sum_sq = kernels::warp_reduce_sum(fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3))));
      const float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
      if (norm_weight != nullptr) {
        v0 *= inv_rms * norm_weight[lane];
        v1 *= inv_rms * norm_weight[lane + 32];
        v2 *= inv_rms * norm_weight[lane + 64];
        v3 *= inv_rms * norm_weight[lane + 96];
      } else {
        v0 *= inv_rms;
        v1 *= inv_rms;
        v2 *= inv_rms;
        v3 *= inv_rms;
      }

      // 3-shuffle register transpose across half-warps pairs d with d + 48 in [0..95] with zero SMEM.
      const float sh_v0 = __shfl_xor_sync(0xffffffffu, v0, 16);
      const float sh_v1 = __shfl_xor_sync(0xffffffffu, v1, 16);
      const float sh_v2 = __shfl_xor_sync(0xffffffffu, v2, 16);
      const bool lo = (lane < 16);

      const float s0 = r[lane];
      const float c0 = r[k_rope_half + lane];
      const float x2_0 = lo ? sh_v1 : sh_v2;
      const float out0 = fmaf(v0, c0, -x2_0 * s0);

      const int idx1 = lo ? (lane + 32) : (lane - 16);
      const float s1 = r[idx1];
      const float c1 = r[k_rope_half + idx1];
      const float out1 = lo ? fmaf(v1, c1, -sh_v2 * s1) : fmaf(v1, c1, sh_v0 * s1);

      const int idx2 = lane + 16;
      const float s2 = r[idx2];
      const float c2 = r[k_rope_half + idx2];
      const float x1_2 = lo ? sh_v0 : sh_v1;
      const float out2 = fmaf(v2, c2, x1_2 * s2);

      out[dst_base + std::size_t(lane)] = from_f32<__nv_bfloat16>(out0);
      out[dst_base + std::size_t(lane + 32)] = from_f32<__nv_bfloat16>(out1);
      out[dst_base + std::size_t(lane + 64)] = from_f32<__nv_bfloat16>(out2);
      out[dst_base + std::size_t(lane + 96)] = from_f32<__nv_bfloat16>(v3);
      return;
    }

    float sum_sq = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
      const float v = to_f32(x[src_base + std::size_t(d)]);
      sum_sq = fmaf(v, v, sum_sq);
    }
    const float inv_rms = rsqrtf(kernels::warp_reduce_sum(sum_sq) / static_cast<float>(head_dim) + eps);
    for (int d = lane; d < k_rope_half; d += 32) {
      const float w1 = (norm_weight != nullptr) ? norm_weight[d] : 1.0f;
      const float w2 = (norm_weight != nullptr) ? norm_weight[k_rope_half + d] : 1.0f;
      const float x1 = to_f32(x[src_base + std::size_t(d)]) * inv_rms * w1;
      const float x2 = to_f32(x[src_base + std::size_t(k_rope_half + d)]) * inv_rms * w2;
      const float s = r[d];
      const float c = r[k_rope_half + d];
      out[dst_base + std::size_t(d)] = from_f32<__nv_bfloat16>(fmaf(x1, c, -x2 * s));
      out[dst_base + std::size_t(k_rope_half + d)] = from_f32<__nv_bfloat16>(fmaf(x2, c, x1 * s));
    }
    for (int d = k_rope_dim + lane; d < head_dim; d += 32) {
      const float w = (norm_weight != nullptr) ? norm_weight[d] : 1.0f;
      out[dst_base + std::size_t(d)] = from_f32<__nv_bfloat16>(to_f32(x[src_base + std::size_t(d)]) * inv_rms * w);
    }
    return;
  }

  const int heads = q_heads;
  __nv_bfloat16* out = q_out;
  const int work_per_head = head_dim - k_rope_half;
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(rows) * std::size_t(heads) * std::size_t(work_per_head);
  if (idx >= total) return;

  const std::size_t slot = idx / std::size_t(work_per_head);
  const int lane = int(idx - slot * std::size_t(work_per_head));
  const std::size_t src_row = slot / std::size_t(heads);
  const std::size_t src_base = slot * std::size_t(head_dim);

  std::size_t dst_row = src_row;
  std::size_t dst_base = src_base;
  if constexpr (Scatter) {
    const int mapped = perm[src_row];
    if (mapped < 0 || mapped >= total_rows) return;
    const std::size_t head = slot - src_row * std::size_t(heads);
    dst_row = std::size_t(mapped);
    dst_base = (dst_row * std::size_t(heads) + head) * std::size_t(head_dim);
  }

  if (lane < k_rope_half) {
    const float* r = rope + dst_row * std::size_t(k_rope_dim);
    const float s = r[lane];
    const float c = r[k_rope_half + lane];
    const float x1 = to_f32(x[src_base + std::size_t(lane)]);
    const float x2 = to_f32(x[src_base + std::size_t(k_rope_half + lane)]);
    out[dst_base + std::size_t(lane)] = from_f32<__nv_bfloat16>(fmaf(x1, c, -x2 * s));
    out[dst_base + std::size_t(k_rope_half + lane)] = from_f32<__nv_bfloat16>(fmaf(x2, c, x1 * s));
  } else {
    const std::size_t d = std::size_t(k_rope_half + lane);
    if constexpr (std::is_same_v<InT, __nv_bfloat16> && !Scatter) {
      if (out != x) {
        reinterpret_cast<std::uint16_t*>(out)[dst_base + d] = reinterpret_cast<const std::uint16_t*>(x)[src_base + d];
      }
    } else {
      out[dst_base + d] = from_f32<__nv_bfloat16>(x[src_base + d]);
    }
  }
}

__global__ void __launch_bounds__(k_block)
overwrite_time_embed_kernel(__nv_bfloat16* __restrict__ hidden, const float* __restrict__ raw_t,
                            const std::int32_t* __restrict__ perm, int total_rows, int valid_rows, int width) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(total_rows) * std::size_t(k_time_half);
  if (idx >= total) return;

  const int row = int(idx / std::size_t(k_time_half));
  const int k = int(idx - std::size_t(row) * std::size_t(k_time_half));
  const int seq = perm ? perm[row] : row;
  __nv_bfloat16* dst = hidden + std::size_t(row) * std::size_t(width);
  if (seq < 0 || seq >= valid_rows) {
    const __nv_bfloat16 z = from_f32<__nv_bfloat16>(0.0f);
    dst[k] = z;
    dst[k_time_half + k] = z;
    return;
  }
  const float pos = raw_t[seq] * 1000.0f;
  const float freq = expf(k_neg_ln_10000 * (float(k) / float(k_time_half)));
  float s = 0.0f;
  float c = 1.0f;
  kernels::sincos_cody_waite(pos * freq, s, c);
  dst[k] = from_f32<__nv_bfloat16>(c);
  dst[k_time_half + k] = from_f32<__nv_bfloat16>(s);
}

__global__ void __launch_bounds__(k_block)
patchify_video_kernel(const float* __restrict__ src_cthw, float* __restrict__ dst_rows, int channels, std::size_t thw,
                      int dst_cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = thw * std::size_t(channels);
  if (idx >= total) return;

  const std::size_t row = idx / std::size_t(channels);
  const std::size_t c = idx - row * std::size_t(channels);
  dst_rows[row * std::size_t(dst_cols) + c] = src_cthw[c * thw + row];
}

__global__ void __launch_bounds__(k_block)
unpatchify_video_kernel(const float* __restrict__ src_rows, float* __restrict__ dst_cthw, int channels, std::size_t thw,
                        int src_cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = thw * std::size_t(channels);
  if (idx >= total) return;

  const std::size_t row = idx / std::size_t(channels);
  const std::size_t c = idx - row * std::size_t(channels);
  dst_cthw[c * thw + row] = src_rows[row * std::size_t(src_cols) + c];
}

__global__ void __launch_bounds__(k_block)
mul_attn_gate_vec8_kernel(const uint4* attn_out, const std::int32_t* __restrict__ perm,
                          const float* __restrict__ gate_logits, uint4* out, std::size_t total_vecs, int src_rows,
                          int heads, int head_vecs) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total_vecs) return;

  const std::size_t slot = idx / std::size_t(head_vecs);
  const std::size_t vc = idx - slot * std::size_t(head_vecs);
  const std::size_t dst_row = slot / std::size_t(heads);
  const std::size_t head = slot - dst_row * std::size_t(heads);
  const int mapped = perm ? perm[dst_row] : static_cast<int>(dst_row);
  if (mapped < 0 || mapped >= src_rows) {
    out[idx] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
  const std::size_t src_idx = (std::size_t(mapped) * std::size_t(heads) + head) * std::size_t(head_vecs) + vc;
  const float g = kernels::sigmoid_f32(gate_logits[slot]);
  float fv[8];
  kernels::unpack_bf16x8(attn_out[src_idx], fv);
#pragma unroll
  for (int k = 0; k < 8; ++k) fv[k] *= g;
  out[idx] = kernels::pack_bf16x8(fv);
}

__global__ void __launch_bounds__(k_block)
mul_attn_gate_scalar_kernel(const __nv_bfloat16* attn_out, const std::int32_t* __restrict__ perm,
                            const float* __restrict__ gate_logits, __nv_bfloat16* out, std::size_t total, int src_rows,
                            int heads, int head_dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;

  const std::size_t slot = idx / std::size_t(head_dim);
  const std::size_t d = idx - slot * std::size_t(head_dim);
  const std::size_t dst_row = slot / std::size_t(heads);
  const std::size_t head = slot - dst_row * std::size_t(heads);
  const int mapped = perm ? perm[dst_row] : static_cast<int>(dst_row);
  if (mapped < 0 || mapped >= src_rows) {
    out[idx] = from_f32<__nv_bfloat16>(0.0f);
    return;
  }
  const std::size_t src_idx = (std::size_t(mapped) * std::size_t(heads) + head) * std::size_t(head_dim) + d;
  const float g = kernels::sigmoid_f32(gate_logits[slot]);
  out[idx] = from_f32<__nv_bfloat16>(to_f32(attn_out[src_idx]) * g);
}

template <class ElemT, bool Scatter = false>
__global__ void __launch_bounds__(k_block)
gather_rows_kernel(const ElemT* __restrict__ src, const std::int32_t* __restrict__ perm, ElemT* __restrict__ dst,
                   int rows, int bound_rows, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(rows) * std::size_t(cols);
  if (idx >= total) return;

  const std::size_t r = idx / std::size_t(cols);
  const std::size_t c = idx - r * std::size_t(cols);
  const int mapped = perm[r];
  if constexpr (Scatter) {
    if (mapped >= 0 && mapped < bound_rows) {
      dst[std::size_t(mapped) * std::size_t(cols) + c] = src[idx];
    }
  } else {
    if (mapped >= 0 && mapped < bound_rows) {
      dst[idx] = src[std::size_t(mapped) * std::size_t(cols) + c];
    } else {
      dst[idx] = ElemT{};
    }
  }
}

__global__ void __launch_bounds__(k_block)
ear_denorm_f32_kernel(const float* __restrict__ latents, const float* __restrict__ mean,
                      const float* __restrict__ std_dev, float* __restrict__ out, int steps, int dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(steps) * std::size_t(dim);
  if (idx >= total) return;

  const int c = int(idx % std::size_t(dim));
  out[idx] = fmaf(latents[idx], std_dev[c], mean[c]);
}

__device__ __forceinline__ float f16_roundtrip_f32(float v) { return __half2float(__float2half_rn(v)); }

__global__ void __launch_bounds__(k_block)
ear_rope32_attn_f32_kernel(const float* __restrict__ qkv, float* __restrict__ out, int steps, int heads) {
  constexpr int k_d = 32;
  constexpr int k_half = 16;
  constexpr float k_scale = 0.1767766952966369f;  // 1 / sqrt(32)
  constexpr int k_warps = k_block / 32;

  const int lane = int(threadIdx.x) & 31;
  const int warp = int(threadIdx.x) >> 5;
  const int q_slot = int(blockIdx.x) * k_warps + warp;
  if (q_slot >= steps * heads) return;

  const int q_row = q_slot / heads;
  const int h = q_slot - q_row * heads;
  const int dim = heads * k_d;
  const int qkv_stride = 3 * dim;
  const int k_band = lane & (k_half - 1);
  const bool hi_half = (lane >= k_half);
  const float inv_freq = expf(k_neg_ln_10000 * (float(2 * k_band) / float(k_d)));

  float sq = 0.0f;
  float cq = 1.0f;
  kernels::sincos_cody_waite(float(q_row) * inv_freq, sq, cq);
  const float* q_ptr = qkv + std::size_t(q_row) * std::size_t(qkv_stride) + std::size_t(h * k_d);
  const float q_raw = q_ptr[lane];
  const float q_pair = __shfl_xor_sync(0xffffffffu, q_raw, k_half);
  const float q_rot = hi_half ? fmaf(q_raw, cq, q_pair * sq) : fmaf(q_raw, cq, -q_pair * sq);
  const float q_val = f16_roundtrip_f32(q_rot);

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float acc = 0.0f;

  for (int t = 0; t < steps; ++t) {
    float sk = 0.0f;
    float ck = 1.0f;
    kernels::sincos_cody_waite(float(t) * inv_freq, sk, ck);
    const float* kv_base = qkv + std::size_t(t) * std::size_t(qkv_stride);
    const float k_raw = kv_base[std::size_t(dim + h * k_d + lane)];
    const float k_pair = __shfl_xor_sync(0xffffffffu, k_raw, k_half);
    const float k_rot = hi_half ? fmaf(k_raw, ck, k_pair * sk) : fmaf(k_raw, ck, -k_pair * sk);
    const float k_val = f16_roundtrip_f32(k_rot);
    const float v_val = f16_roundtrip_f32(kv_base[std::size_t(2 * dim + h * k_d + lane)]);

    const float score = kernels::warp_reduce_sum(q_val * k_val) * k_scale;
    const float new_m = fmaxf(m_max, score);
    const float alpha = expf(m_max - new_m);
    const float p = expf(score - new_m);
    acc = fmaf(acc, alpha, p * v_val);
    l_sum = fmaf(l_sum, alpha, p);
    m_max = new_m;
  }

  out[std::size_t(q_row) * std::size_t(dim) + std::size_t(h * k_d + lane)] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

__global__ void __launch_bounds__(k_block)
ear_glu_silu_f32_kernel(const float* __restrict__ in, float* __restrict__ out, int rows, int dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(rows) * std::size_t(dim);
  if (idx >= total) return;

  const std::size_t r = idx / std::size_t(dim);
  const std::size_t d = idx - r * std::size_t(dim);
  const float* row = in + r * std::size_t(2 * dim);
  const float x = row[d];
  const float gate = row[std::size_t(dim) + d];
  out[idx] = x * kernels::silu_f32(gate);
}

__global__ void __launch_bounds__(k_block)
ear_split_mean_norm_f32_kernel(const float* __restrict__ src_t2c, const float* __restrict__ mean,
                               const float* __restrict__ std_dev, float* __restrict__ out_tc, int steps, int dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(steps) * std::size_t(dim);
  if (idx >= total) return;

  const std::size_t t = idx / std::size_t(dim);
  const std::size_t d = idx - t * std::size_t(dim);
  const float x = src_t2c[t * (std::size_t(2) * std::size_t(dim)) + d];
  out_tc[idx] = (x - mean[d]) / std_dev[d];
}

__global__ void __launch_bounds__(k_block)
ear_interleaved_to_planar_f32_kernel(const float* __restrict__ src_tc, float* __restrict__ dst_ct, int frames,
                                     int channels) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(frames) * std::size_t(channels);
  if (idx >= total) return;

  const std::size_t f = idx / std::size_t(channels);
  const std::size_t c = idx - f * std::size_t(channels);
  dst_ct[c * std::size_t(frames) + f] = src_tc[idx];
}

template <bool Scatter = false, class ElemT>
void launch_gather_rows(const ElemT* src, const std::int32_t* perm, ElemT* dst, int rows, int bound_rows, int cols,
                        const char* name, cudaStream_t stream) {
  if (rows == 0 || cols == 0) return;
  TELA_CHECK(src != nullptr && perm != nullptr && dst != nullptr, std::string(name) + ": null pointer");
  TELA_CHECK(rows > 0 && bound_rows > 0 && cols > 0, std::string(name) + ": invalid dimensions");
  const std::size_t src_bytes = std::size_t(Scatter ? rows : bound_rows) * std::size_t(cols) * sizeof(ElemT);
  const std::size_t dst_bytes = std::size_t(Scatter ? bound_rows : rows) * std::size_t(cols) * sizeof(ElemT);
  TELA_CHECK(!overlaps(dst, dst_bytes, src, src_bytes), std::string(name) + ": src and dst overlap");

  constexpr int k_vec = 16 / int(sizeof(ElemT));
  if ((cols % k_vec) == 0 && is_aligned16(src) && is_aligned16(dst)) {
    const int vec_cols = cols / k_vec;
    const std::size_t total = std::size_t(rows) * std::size_t(vec_cols);
    gather_rows_kernel<uint4, Scatter><<<blocks_for(total, k_block), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(src), perm, reinterpret_cast<uint4*>(dst), rows, bound_rows, vec_cols);
  } else {
    const std::size_t total = std::size_t(rows) * std::size_t(cols);
    gather_rows_kernel<ElemT, Scatter><<<blocks_for(total, k_block), k_block, 0, stream>>>(
        src, perm, dst, rows, bound_rows, cols);
  }
  CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ std::uint32_t swiglu7_pair(std::uint32_t g_pair, std::uint32_t u_pair) {
  const float y0 = kernels::swiglu7_f32(kernels::bf16_lo_to_f32(g_pair), kernels::bf16_lo_to_f32(u_pair));
  const float y1 = kernels::swiglu7_f32(kernels::bf16_hi_to_f32(g_pair), kernels::bf16_hi_to_f32(u_pair));
  return kernels::pack_bf16x2(y0, y1);
}

__global__ void __launch_bounds__(k_block)
swiglu7_bf16_vec8_kernel(const uint4* __restrict__ gate_up, uint4* __restrict__ out, int rows, int vec_inter) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t vi = std::size_t(vec_inter);
  const std::size_t total = std::size_t(rows) * vi;
  if (idx >= total) return;
  const std::size_t r = idx / vi;
  const std::size_t c = idx - r * vi;
  const uint4* row = gate_up + r * (std::size_t{2} * vi);
  const uint4 g = row[c];
  const uint4 u = row[vi + c];
  out[idx] = make_uint4(swiglu7_pair(g.x, u.x), swiglu7_pair(g.y, u.y), swiglu7_pair(g.z, u.z), swiglu7_pair(g.w, u.w));
}

__global__ void __launch_bounds__(k_block)
swiglu7_bf16_kernel(const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ out, int rows, int inter) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t iv = std::size_t(inter);
  const std::size_t total = std::size_t(rows) * iv;
  if (idx >= total) return;
  const std::size_t r = idx / iv;
  const std::size_t c = idx - r * iv;
  const __nv_bfloat16* row = gate_up + r * (std::size_t{2} * iv);
  out[idx] = from_f32<__nv_bfloat16>(kernels::swiglu7_f32(to_f32(row[c]), to_f32(row[iv + c])));
}

__global__ void __launch_bounds__(k_block)
add_bias_f32_to_bf16_kernel(const float* __restrict__ src, const float* __restrict__ bias,
                            __nv_bfloat16* __restrict__ dst, int rows, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(rows) * std::size_t(cols);
  if (idx >= total) return;
  const std::size_t c = idx % std::size_t(cols);
  const float b = bias ? bias[c] : 0.0f;
  dst[idx] = from_f32<__nv_bfloat16>(src[idx] + b);
}

template <class ElemT, bool ToHsd>
__global__ void __launch_bounds__(k_block)
heads_transpose_kernel(const ElemT* __restrict__ src, ElemT* __restrict__ dst, int rows, int num_heads,
                           int d_head) {
  const std::size_t dh = std::size_t(d_head);
  const std::size_t nh = std::size_t(num_heads);
  const std::size_t nr = std::size_t(rows);
  const std::size_t total = nr * nh * dh;
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;
  const std::size_t slot = idx / dh;
  const std::size_t c = idx - slot * dh;
  const std::size_t r = slot / nh;
  const std::size_t h = slot - r * nh;
  const std::size_t hsd_idx = (h * nr + r) * dh + c;
  if constexpr (ToHsd) {
    dst[hsd_idx] = src[idx];
  } else {
    dst[idx] = src[hsd_idx];
  }
}

__global__ void __launch_bounds__(k_block)
bf16_to_f32_heads_chunk_vec8_kernel(const uint4* __restrict__ src_hsd, float4* __restrict__ dst_hcd,
                                    std::size_t src_head_stride_v, std::size_t row_begin_v, std::size_t chunk_vecs) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= chunk_vecs) return;
  const std::size_t h = static_cast<std::size_t>(blockIdx.y);
  const uint4 raw = __ldg(src_hsd + h * src_head_stride_v + row_begin_v + idx);
  __nv_bfloat162 p0, p1, p2, p3;
  std::memcpy(&p0, &raw.x, sizeof(p0));
  std::memcpy(&p1, &raw.y, sizeof(p1));
  std::memcpy(&p2, &raw.z, sizeof(p2));
  std::memcpy(&p3, &raw.w, sizeof(p3));
  const float2 f0 = __bfloat1622float2(p0);
  const float2 f1 = __bfloat1622float2(p1);
  const float2 f2 = __bfloat1622float2(p2);
  const float2 f3 = __bfloat1622float2(p3);
  float4* dst = dst_hcd + (h * chunk_vecs + idx) * 2u;
  dst[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
  dst[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__global__ void __launch_bounds__(k_block)
bf16_to_f32_heads_chunk_scalar_kernel(const __nv_bfloat16* __restrict__ src_hsd, float* __restrict__ dst_hcd,
                                      std::size_t src_head_stride, std::size_t row_begin_off,
                                      std::size_t chunk_elems) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= chunk_elems) return;
  const std::size_t h = static_cast<std::size_t>(blockIdx.y);
  dst_hcd[h * chunk_elems + idx] = __bfloat162float(src_hsd[h * src_head_stride + row_begin_off + idx]);
}

__device__ __forceinline__ std::uint32_t swap_nibbles_u32(std::uint32_t v) noexcept {
  return ((v & 0x0F0F0F0Fu) << 4) | ((v & 0xF0F0F0F0u) >> 4);
}

__global__ void __launch_bounds__(k_block)
nvfp4_swap_nibbles_u4_kernel(uint4* __restrict__ data, std::size_t vec_count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= vec_count) return;
  uint4 v = data[idx];
  v.x = swap_nibbles_u32(v.x);
  v.y = swap_nibbles_u32(v.y);
  v.z = swap_nibbles_u32(v.z);
  v.w = swap_nibbles_u32(v.w);
  data[idx] = v;
}

__global__ void __launch_bounds__(k_block)
nvfp4_swap_nibbles_u8_kernel(std::uint8_t* __restrict__ data, std::size_t bytes) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= bytes) return;
  const std::uint8_t b = data[idx];
  data[idx] = static_cast<std::uint8_t>((b >> 4) | (b << 4));
}

__global__ void __launch_bounds__(k_block)
nvfp4_unswizzle_128x4_kernel(const std::uint32_t* __restrict__ src32, std::uint32_t* __restrict__ dst32, int planes,
                             int r_tiles, int c_tiles) {
  const std::size_t groups_per_plane = std::size_t(r_tiles) * std::size_t(c_tiles) * 128u;
  const std::size_t total_groups = std::size_t(planes) * groups_per_plane;
  const std::size_t g = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (g >= total_groups) return;

  const std::size_t p = g / groups_per_plane;
  const std::size_t rem = g - p * groups_per_plane;
  const int r4 = static_cast<int>(rem & 3u);
  const int r32 = static_cast<int>((rem >> 2) & 31u);
  const std::size_t tile = rem >> 7;
  const int rt = static_cast<int>(tile / std::size_t(c_tiles));
  const int ct = static_cast<int>(tile - std::size_t(rt) * std::size_t(c_tiles));
  const int row = rt * 128 + r4 * 32 + r32;
  const std::size_t dst_idx = p * groups_per_plane + std::size_t(row) * std::size_t(c_tiles) + std::size_t(ct);
  dst32[dst_idx] = src32[g];
}

__device__ __forceinline__ std::uint32_t f32_to_u8_rgb(float x) {
  const float u = fminf(fmaxf(x * 0.5f + 0.5f, 0.0f), 1.0f);
  return static_cast<std::uint32_t>(static_cast<int>(roundf(u * 255.0f)));
}

__global__ void __launch_bounds__(k_block)
f32_tchw_to_u8_thwc_vec4_kernel(const float* __restrict__ src_tchw, std::uint32_t* __restrict__ dst_thwc32, int frames,
                                std::size_t hw_vec4) {
  const std::size_t q = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (q >= hw_vec4) return;
  const auto* src4 = reinterpret_cast<const float4*>(src_tchw);
  for (int f = static_cast<int>(blockIdx.y); f < frames; f += static_cast<int>(gridDim.y)) {
    const std::size_t src_base = std::size_t(f) * std::size_t(3) * hw_vec4;
    const float4 r = src4[src_base + q];
    const float4 g = src4[src_base + hw_vec4 + q];
    const float4 b = src4[src_base + std::size_t(2) * hw_vec4 + q];

    const std::uint32_t r0 = f32_to_u8_rgb(r.x);
    const std::uint32_t g0 = f32_to_u8_rgb(g.x);
    const std::uint32_t b0 = f32_to_u8_rgb(b.x);
    const std::uint32_t r1 = f32_to_u8_rgb(r.y);
    const std::uint32_t g1 = f32_to_u8_rgb(g.y);
    const std::uint32_t b1 = f32_to_u8_rgb(b.y);
    const std::uint32_t r2 = f32_to_u8_rgb(r.z);
    const std::uint32_t g2 = f32_to_u8_rgb(g.z);
    const std::uint32_t b2 = f32_to_u8_rgb(b.z);
    const std::uint32_t r3 = f32_to_u8_rgb(r.w);
    const std::uint32_t g3 = f32_to_u8_rgb(g.w);
    const std::uint32_t b3 = f32_to_u8_rgb(b.w);

    const std::size_t dst_base = (std::size_t(f) * hw_vec4 + q) * std::size_t(3);
    dst_thwc32[dst_base + 0u] = r0 | (g0 << 8) | (b0 << 16) | (r1 << 24);
    dst_thwc32[dst_base + 1u] = g1 | (b1 << 8) | (r2 << 16) | (g2 << 24);
    dst_thwc32[dst_base + 2u] = b2 | (r3 << 8) | (g3 << 16) | (b3 << 24);
  }
}

__global__ void __launch_bounds__(k_block)
f32_tchw_to_u8_thwc_scalar_kernel(const float* __restrict__ src_tchw, std::uint8_t* __restrict__ dst_thwc, int frames,
                                  std::size_t hw) {
  const std::size_t p = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (p >= hw) return;
  for (int f = static_cast<int>(blockIdx.y); f < frames; f += static_cast<int>(gridDim.y)) {
    const std::size_t src_base = std::size_t(f) * std::size_t(3) * hw + p;
    const std::size_t dst_base = (std::size_t(f) * hw + p) * std::size_t(3);
    dst_thwc[dst_base + 0u] = static_cast<std::uint8_t>(f32_to_u8_rgb(src_tchw[src_base]));
    dst_thwc[dst_base + 1u] = static_cast<std::uint8_t>(f32_to_u8_rgb(src_tchw[src_base + hw]));
    dst_thwc[dst_base + 2u] = static_cast<std::uint8_t>(f32_to_u8_rgb(src_tchw[src_base + std::size_t(2) * hw]));
  }
}

template <class VecT>
__global__ void __launch_bounds__(k_block)
interleave_gate_up_rows_kernel(const VecT* __restrict__ src, VecT* __restrict__ dst, int planes, int inter,
                               int row_vecs) {
  const std::size_t rows_per_plane = std::size_t(inter) * 2u;
  const std::size_t vecs_per_plane = rows_per_plane * std::size_t(row_vecs);
  const std::size_t total = std::size_t(planes) * vecs_per_plane;
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;

  const std::size_t plane = idx / vecs_per_plane;
  const std::size_t rem = idx - plane * vecs_per_plane;
  const int dst_row = static_cast<int>(rem / std::size_t(row_vecs));
  const std::size_t vec_col = rem - std::size_t(dst_row) * std::size_t(row_vecs);
  const int src_row = (dst_row & 1) ? (inter + (dst_row >> 1)) : (dst_row >> 1);
  dst[idx] = src[plane * vecs_per_plane + std::size_t(src_row) * std::size_t(row_vecs) + vec_col];
}

int pick_skinny_split_k(int rows, int cols, int out_cols, int sms) noexcept {
  if (rows <= 0 || cols <= 0 || out_cols <= 0 || sms <= 0) return 1;
  const int k_bm = (out_cols <= 24) ? 32 : 64;
  const int m_tiles = (rows + k_bm - 1) / k_bm;
  const int n_tiles = (out_cols <= 24) ? 1 : ((out_cols + 63) / 64);
  const int base_ctas = m_tiles * n_tiles;
  const int total_kt = (cols + 63) / 64;
  if (base_ctas >= 2 * sms || total_kt < 16) return 1;
  const int want = (2 * sms + base_ctas - 1) / base_ctas;
  const int max_sk = std::min(16, total_kt / 8);
  const int sk = std::clamp(want, 1, std::max(1, max_sk));
  const int kt_per_split = (total_kt + sk - 1) / sk;
  return (total_kt + kt_per_split - 1) / kt_per_split;
}

template <bool kRmsNorm, int kBN>
void launch_skinny_bn(const __nv_bfloat16* x, const float* weight, const float* bias, float* out, int rows, int cols,
                      int out_cols, float eps, bool fast_vec, bool use_l2, int split_k, void* workspace,
                      const char* name, cudaStream_t stream) {
  constexpr int k_bm = (kBN == 24) ? 32 : 64;
  const unsigned gy = (kBN == 24) ? 1u : blocks_for(std::size_t(out_cols), 64);
  TELA_CHECK(gy <= 65535u, std::string(name) + ": out_cols grid overflow");
  const dim3 grid(blocks_for(std::size_t(rows), k_bm), gy, static_cast<unsigned>(split_k));
  if (split_k > 1) {
    auto* partial = static_cast<float*>(workspace);
    kernels::dispatch_bool(use_l2, [&]<bool kCacheX>() {
      skinny_proj_bf16_to_f32_kernel<kRmsNorm, kBN, true, kCacheX, true><<<grid, k_block, 0, stream>>>(
          x, weight, nullptr, partial, rows, cols, out_cols, eps);
    });
    CUDA_CHECK(cudaGetLastError());
    skinny_proj_splitk_reduce_kernel<kRmsNorm><<<blocks_for(std::size_t(rows), k_block / 32), k_block, 0, stream>>>(
        partial, bias, out, rows, cols, out_cols, split_k, eps);
  } else {
    kernels::dispatch_bool(fast_vec, fast_vec && use_l2, [&]<bool kFast, bool kCacheX>() {
      if constexpr (kFast || !kCacheX) {
        skinny_proj_bf16_to_f32_kernel<kRmsNorm, kBN, kFast, kCacheX, false><<<grid, k_block, 0, stream>>>(
            x, weight, bias, out, rows, cols, out_cols, eps);
      }
    });
  }
}

template <bool kRmsNorm>
void launch_skinny_proj(const __nv_bfloat16* x, const float* weight, const float* bias, float* out, int rows, int cols,
                        int out_cols, float eps, CacheHint cache_x, void* workspace, std::size_t workspace_bytes,
                        const char* name, cudaStream_t stream) {
  if (rows == 0) return;
  TELA_CHECK(x != nullptr && weight != nullptr && out != nullptr, std::string(name) + ": null pointer");
  TELA_CHECK(rows > 0 && cols > 0 && out_cols > 0, std::string(name) + ": invalid dimensions");
  if constexpr (kRmsNorm) {
    TELA_CHECK(std::isfinite(eps) && eps > 0.0f, std::string(name) + ": invalid eps");
  }
  const std::size_t x_bytes = std::size_t(rows) * std::size_t(cols) * sizeof(__nv_bfloat16);
  const std::size_t w_bytes = std::size_t(out_cols) * std::size_t(cols) * sizeof(float);
  const std::size_t out_bytes = std::size_t(rows) * std::size_t(out_cols) * sizeof(float);
  const std::size_t bias_bytes = std::size_t(out_cols) * sizeof(float);
  TELA_CHECK(!overlaps(out, out_bytes, x, x_bytes) && !overlaps(out, out_bytes, weight, w_bytes),
             std::string(name) + ": buffer overlap");
  if (bias != nullptr) {
    TELA_CHECK(!overlaps(out, out_bytes, bias, bias_bytes), std::string(name) + ": out overlaps bias");
  }

  const bool fast_vec = is_aligned16(x) && ((cols & 7) == 0) && is_aligned16(weight) && ((cols & 3) == 0);
  const bool use_l2 = (cache_x == CacheHint::l2);
  int split_k = 1;
  if (fast_vec && workspace != nullptr && workspace_bytes > 0) {
    const int cand = pick_skinny_split_k(rows, cols, out_cols, kernels::device_sm_count());
    const std::size_t out_stride = std::size_t(out_cols) + (kRmsNorm ? 1u : 0u);
    const std::size_t need = std::size_t(cand) * std::size_t(rows) * out_stride * sizeof(float);
    const bool ws_ok = ((reinterpret_cast<std::uintptr_t>(workspace) & 3u) == 0u) && need <= workspace_bytes &&
                       !overlaps(workspace, need, out, out_bytes) && !overlaps(workspace, need, x, x_bytes) &&
                       !overlaps(workspace, need, weight, w_bytes) &&
                       (bias == nullptr || !overlaps(workspace, need, bias, bias_bytes));
    if (cand > 1 && ws_ok) split_k = cand;
  }

  if (out_cols <= 24) {
    launch_skinny_bn<kRmsNorm, 24>(x, weight, bias, out, rows, cols, out_cols, eps, fast_vec, use_l2, split_k,
                                   workspace, name, stream);
  } else {
    launch_skinny_bn<kRmsNorm, 64>(x, weight, bias, out, rows, cols, out_cols, eps, fast_vec, use_l2, split_k,
                                   workspace, name, stream);
  }
  CUDA_CHECK(cudaGetLastError());
}

template <bool HasAdd>
void launch_mhc_post(const __nv_bfloat16* s_in, const __nv_bfloat16* branch_out, const __nv_bfloat16* branch_add,
                     const __nv_bfloat16* h_post, const __nv_bfloat16* h_res, __nv_bfloat16* s_out, int tokens,
                     int width, const char* name, cudaStream_t stream) {
  if (tokens == 0) return;
  TELA_CHECK(s_in != nullptr && branch_out != nullptr && h_post != nullptr && h_res != nullptr && s_out != nullptr,
             std::string(name) + ": null pointer");
  if constexpr (HasAdd) TELA_CHECK(branch_add != nullptr, std::string(name) + ": null branch_add");
  TELA_CHECK(tokens > 0 && width > 0, std::string(name) + ": invalid dimensions");
  const std::size_t s_bytes = std::size_t(tokens) * std::size_t(k_streams) * std::size_t(width) * sizeof(__nv_bfloat16);
  const std::size_t b_bytes = std::size_t(tokens) * std::size_t(width) * sizeof(__nv_bfloat16);
  TELA_CHECK(s_out == s_in || !overlaps(s_out, s_bytes, s_in, s_bytes),
             std::string(name) + ": partial overlap between s_in and s_out");
  TELA_CHECK(!overlaps(s_out, s_bytes, branch_out, b_bytes), std::string(name) + ": s_out overlaps branch_out");
  if constexpr (HasAdd) {
    TELA_CHECK(!overlaps(s_out, s_bytes, branch_add, b_bytes), std::string(name) + ": s_out overlaps branch_add");
  }

  const bool aligned = (width & 7) == 0 && is_aligned16(s_in) && is_aligned16(branch_out) && is_aligned16(s_out) &&
                       (!HasAdd || is_aligned16(branch_add));
  if (aligned) {
    const int vec_cols = width >> 3;
    const std::size_t total = std::size_t(tokens) * std::size_t(vec_cols);
    mhc_post_vec8_kernel<HasAdd><<<blocks_for(total, k_block), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(s_in), reinterpret_cast<const uint4*>(branch_out),
        reinterpret_cast<const uint4*>(branch_add), h_post, h_res, reinterpret_cast<uint4*>(s_out), tokens, vec_cols);
  } else {
    const std::size_t total = std::size_t(tokens) * std::size_t(width);
    mhc_post_scalar_kernel<HasAdd><<<blocks_for(total, k_block), k_block, 0, stream>>>(
        s_in, branch_out, branch_add, h_post, h_res, s_out, tokens, width);
  }
  CUDA_CHECK(cudaGetLastError());
}

void launch_mul_attn_gate(const __nv_bfloat16* attn_out, const std::int32_t* perm, const float* gate_logits,
                          __nv_bfloat16* out, int rows, int src_rows, int heads, int head_dim, const char* name,
                          cudaStream_t stream) {
  if (rows == 0) return;
  TELA_CHECK(attn_out != nullptr && gate_logits != nullptr && out != nullptr, std::string(name) + ": null pointer");
  TELA_CHECK(rows > 0 && src_rows > 0 && heads > 0 && head_dim > 0, std::string(name) + ": invalid dimensions");
  const std::size_t total = std::size_t(rows) * std::size_t(heads) * std::size_t(head_dim);
  const std::size_t src_bytes =
      std::size_t(src_rows) * std::size_t(heads) * std::size_t(head_dim) * sizeof(__nv_bfloat16);
  const std::size_t out_bytes = total * sizeof(__nv_bfloat16);
  if (perm != nullptr) {
    TELA_CHECK(!overlaps(out, out_bytes, attn_out, src_bytes), std::string(name) + ": src and out overlap");
  } else {
    TELA_CHECK(out == attn_out || !overlaps(out, out_bytes, attn_out, src_bytes),
               std::string(name) + ": partial overlap");
  }
  if ((head_dim & 7) == 0 && is_aligned16(attn_out) && is_aligned16(out)) {
    const std::size_t total_vecs = total >> 3;
    mul_attn_gate_vec8_kernel<<<blocks_for(total_vecs, k_block), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(attn_out), perm, gate_logits, reinterpret_cast<uint4*>(out), total_vecs,
        src_rows, heads, head_dim >> 3);
  } else {
    mul_attn_gate_scalar_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(
        attn_out, perm, gate_logits, out, total, src_rows, heads, head_dim);
  }
  CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(k_block)
check_all_finite_bf16_kernel(const std::uint16_t* __restrict__ bits, std::size_t elems,
                             std::int32_t* __restrict__ bad_flag) {
  const std::size_t tid = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * k_block;
  bool bad = false;
  for (std::size_t i = tid; i < elems; i += stride) {
    if ((bits[i] & 0x7F80u) == 0x7F80u) bad = true;
  }
  if (bad) atomicExch(bad_flag, 1);
}

__global__ void __launch_bounds__(k_block)
check_all_finite_f32_kernel(const float* __restrict__ x, std::size_t elems, std::int32_t* __restrict__ bad_flag) {
  const std::size_t tid = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * k_block;
  bool bad = false;
  for (std::size_t i = tid; i < elems; i += stride) {
    if (!isfinite(x[i])) bad = true;
  }
  if (bad) atomicExch(bad_flag, 1);
}

}  // namespace

std::size_t skinny_proj_workspace_bytes(int max_rows, int cols, int out_cols, int sms, bool rms_norm) noexcept {
  if (max_rows <= 0 || cols <= 0 || out_cols <= 0 || sms <= 0) return 0u;
  const int k_bm = (out_cols <= 24) ? 32 : 64;
  const int n_tiles = (out_cols <= 24) ? 1 : ((out_cols + 63) / 64);
  const int total_kt = (cols + 63) / 64;
  const int max_sk = std::min(16, total_kt / 8);
  if (total_kt < 16 || max_sk < 2) return 0u;

  const std::size_t out_stride = static_cast<std::size_t>(out_cols) + (rms_norm ? 1u : 0u);
  const std::size_t two_sms_m1 = static_cast<std::size_t>(sms) * 2u - 1u;
  std::size_t max_elems = 0u;
  for (int w = 2; w <= max_sk; ++w) {
    const std::size_t max_b = two_sms_m1 / static_cast<std::size_t>(w - 1);
    const std::size_t max_m = max_b / static_cast<std::size_t>(n_tiles);
    if (max_m == 0u) continue;
    const int r_cand = static_cast<int>(
        std::min<std::size_t>(static_cast<std::size_t>(max_rows), max_m * static_cast<std::size_t>(k_bm)));
    const int sk = pick_skinny_split_k(r_cand, cols, out_cols, sms);
    if (sk > 1) {
      max_elems = std::max(max_elems, static_cast<std::size_t>(sk) * static_cast<std::size_t>(r_cand));
    }
  }
  return max_elems * out_stride * sizeof(float);
}

void rms_norm_skinny_proj_bf16_to_f32(const __nv_bfloat16* x, const float* weight, const float* bias, float* out,
                                      int rows, int cols, int out_cols, float eps, cudaStream_t stream,
                                      CacheHint cache_x, void* workspace, std::size_t workspace_bytes) {
  launch_skinny_proj<true>(x, weight, bias, out, rows, cols, out_cols, eps, cache_x, workspace, workspace_bytes,
                           "magi2::ops::rms_norm_skinny_proj_bf16_to_f32", stream);
}

void bf16_skinny_proj_to_f32(const __nv_bfloat16* x, const float* weight, const float* bias, float* out, int rows,
                             int cols, int out_cols, cudaStream_t stream, CacheHint cache_x, void* workspace,
                             std::size_t workspace_bytes) {
  launch_skinny_proj<false>(x, weight, bias, out, rows, cols, out_cols, 0.0f, cache_x, workspace, workspace_bytes,
                            "magi2::ops::bf16_skinny_proj_to_f32", stream);
}

void mhc_pre(const __nv_bfloat16* s, const float* h_logits, __nv_bfloat16* h_post, __nv_bfloat16* h_res,
             __nv_bfloat16* inp, int tokens, int width, cudaStream_t stream) {
  if (tokens == 0) return;
  TELA_CHECK(s != nullptr && h_logits != nullptr && h_post != nullptr && h_res != nullptr && inp != nullptr,
             "magi2::ops::mhc_pre: null pointer");
  TELA_CHECK(tokens > 0 && width > 0, "magi2::ops::mhc_pre: invalid dimensions");
  const std::size_t s_bytes = std::size_t(tokens) * std::size_t(k_streams) * std::size_t(width) * sizeof(__nv_bfloat16);
  const std::size_t inp_bytes = std::size_t(tokens) * std::size_t(width) * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(inp, inp_bytes, s, s_bytes), "magi2::ops::mhc_pre: inp overlaps s");

  mhc_sinkhorn_kernel<<<blocks_for(std::size_t(tokens), k_block), k_block, 0, stream>>>(h_logits, h_post, h_res,
                                                                                        tokens);
  CUDA_CHECK(cudaGetLastError());
  if ((width & 7) == 0 && is_aligned16(s) && is_aligned16(inp)) {
    const int vec_cols = width >> 3;
    const std::size_t total = std::size_t(tokens) * std::size_t(vec_cols);
    mhc_mix_pre_vec8_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(s), h_logits, reinterpret_cast<uint4*>(inp), tokens, vec_cols);
  } else {
    const std::size_t total = std::size_t(tokens) * std::size_t(width);
    mhc_mix_pre_scalar_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(s, h_logits, inp, tokens, width);
  }
  CUDA_CHECK(cudaGetLastError());
}

void mhc_pre_rms_norm(const __nv_bfloat16* s, const float* h_logits, const float* pre_norm, float eps,
                      __nv_bfloat16* h_post, __nv_bfloat16* h_res, __nv_bfloat16* inp, int tokens, int width,
                      cudaStream_t stream) {
  if (tokens == 0) return;
  TELA_CHECK(s != nullptr && h_logits != nullptr && pre_norm != nullptr && h_post != nullptr && h_res != nullptr &&
                 inp != nullptr,
             "magi2::ops::mhc_pre_rms_norm: null pointer");
  TELA_CHECK(tokens > 0 && width > 0, "magi2::ops::mhc_pre_rms_norm: invalid dimensions");
  TELA_CHECK(std::isfinite(eps) && eps > 0.0f, "magi2::ops::mhc_pre_rms_norm: invalid eps");
  const std::size_t s_bytes = std::size_t(tokens) * std::size_t(k_streams) * std::size_t(width) * sizeof(__nv_bfloat16);
  const std::size_t inp_bytes = std::size_t(tokens) * std::size_t(width) * sizeof(__nv_bfloat16);
  const std::size_t logits_bytes = std::size_t(tokens) * 24u * sizeof(float);
  const std::size_t hp_bytes = std::size_t(tokens) * 4u * sizeof(__nv_bfloat16);
  const std::size_t hr_bytes = std::size_t(tokens) * 16u * sizeof(__nv_bfloat16);
  const std::size_t pn_bytes = std::size_t(width) * sizeof(float);
  TELA_CHECK(!overlaps(inp, inp_bytes, s, s_bytes) && !overlaps(inp, inp_bytes, h_logits, logits_bytes) &&
                 !overlaps(inp, inp_bytes, pre_norm, pn_bytes) &&
                 !overlaps(h_post, hp_bytes, h_logits, logits_bytes) &&
                 !overlaps(h_res, hr_bytes, h_logits, logits_bytes),
             "magi2::ops::mhc_pre_rms_norm: buffer overlap");

  const bool fast_vec = (width & 7) == 0 && width <= 8192 && is_aligned16(s) && is_aligned16(inp) &&
                        is_aligned16(pre_norm);
  if (fast_vec) {
    const int vec_cols = width >> 3;
    const auto* sv = reinterpret_cast<const uint4*>(s);
    auto* iv = reinterpret_cast<uint4*>(inp);
    if (vec_cols <= 128) {
      mhc_pre_rms_norm_vec8_kernel<128, 1><<<tokens, 128, 0, stream>>>(sv, h_logits, pre_norm, eps, h_post, h_res, iv,
                                                                       tokens, vec_cols);
    } else if (vec_cols <= 256) {
      mhc_pre_rms_norm_vec8_kernel<256, 1><<<tokens, 256, 0, stream>>>(sv, h_logits, pre_norm, eps, h_post, h_res, iv,
                                                                       tokens, vec_cols);
    } else if (vec_cols <= 512) {
      mhc_pre_rms_norm_vec8_kernel<256, 2><<<tokens, 256, 0, stream>>>(sv, h_logits, pre_norm, eps, h_post, h_res, iv,
                                                                       tokens, vec_cols);
    } else if (vec_cols <= 768) {
      mhc_pre_rms_norm_vec8_kernel<256, 3><<<tokens, 256, 0, stream>>>(sv, h_logits, pre_norm, eps, h_post, h_res, iv,
                                                                       tokens, vec_cols);
    } else {
      mhc_pre_rms_norm_vec8_kernel<256, 4><<<tokens, 256, 0, stream>>>(sv, h_logits, pre_norm, eps, h_post, h_res, iv,
                                                                       tokens, vec_cols);
    }
  } else {
    mhc_pre_rms_norm_scalar_kernel<<<tokens, k_block, 0, stream>>>(s, h_logits, pre_norm, eps, h_post, h_res, inp,
                                                                   tokens, width);
  }
  CUDA_CHECK(cudaGetLastError());
}

void mhc_post(const __nv_bfloat16* s_in, const __nv_bfloat16* branch_out, const __nv_bfloat16* h_post,
              const __nv_bfloat16* h_res, __nv_bfloat16* s_out, int tokens, int width, cudaStream_t stream) {
  launch_mhc_post<false>(s_in, branch_out, nullptr, h_post, h_res, s_out, tokens, width, "magi2::ops::mhc_post",
                         stream);
}

void mhc_post_add(const __nv_bfloat16* s_in, const __nv_bfloat16* branch_out, const __nv_bfloat16* branch_add,
                  const __nv_bfloat16* h_post, const __nv_bfloat16* h_res, __nv_bfloat16* s_out, int tokens,
                  int width, cudaStream_t stream) {
  launch_mhc_post<true>(s_in, branch_out, branch_add, h_post, h_res, s_out, tokens, width, "magi2::ops::mhc_post_add",
                        stream);
}

void compute_fourier_rope96(const float* coords, float* rope, int rows, bool multimodal, cudaStream_t stream) {
  if (rows == 0) return;
  TELA_CHECK(coords != nullptr && rope != nullptr, "magi2::ops::compute_fourier_rope96: null pointer");
  TELA_CHECK(rows > 0, "magi2::ops::compute_fourier_rope96: invalid rows");
  const int half = (multimodal ? 4 : 3) * k_rope_bands;
  const std::size_t total = std::size_t(rows) * std::size_t(half);
  if (multimodal) {
    compute_fourier_rope96_kernel<true><<<blocks_for(total, k_block), k_block, 0, stream>>>(coords, rope, rows);
  } else {
    compute_fourier_rope96_kernel<false><<<blocks_for(total, k_block), k_block, 0, stream>>>(coords, rope, rows);
  }
  CUDA_CHECK(cudaGetLastError());
}

// dead-wiring-ok: test-api
void apply_rope96(const __nv_bfloat16* x, const float* rope, __nv_bfloat16* out, int rows, int heads, int head_dim,
                  cudaStream_t stream) {
  if (rows == 0) return;
  TELA_CHECK(x != nullptr && rope != nullptr && out != nullptr, "magi2::ops::apply_rope96: null pointer");
  TELA_CHECK(rows > 0 && heads > 0 && head_dim >= k_rope_dim, "magi2::ops::apply_rope96: invalid dimensions");
  const std::size_t bytes = std::size_t(rows) * std::size_t(heads) * std::size_t(head_dim) * sizeof(__nv_bfloat16);
  TELA_CHECK(out == x || !overlaps(out, bytes, x, bytes), "magi2::ops::apply_rope96: partial overlap");
  const std::size_t total = std::size_t(rows) * std::size_t(heads) * std::size_t(head_dim - k_rope_half);
  apply_rope96_kernel<__nv_bfloat16, false, false, false><<<blocks_for(total, k_block), k_block, 0, stream>>>(
      x, nullptr, nullptr, rope, nullptr, out, nullptr, nullptr, rows, rows, heads, 0, head_dim, 0.0f);
  CUDA_CHECK(cudaGetLastError());
}

void qkv_rope96_bf16(const __nv_bfloat16* qkv, const float* q_norm_weight, const float* k_norm_weight,
                                  const float* rope, const std::int32_t* perm, __nv_bfloat16* q_out,
                                  __nv_bfloat16* k_out, __nv_bfloat16* v_out, int rows, int total_rows, int q_heads,
                                  int kv_heads, int head_dim, float eps, cudaStream_t stream) {
  if (rows == 0) return;
  TELA_CHECK(qkv != nullptr && rope != nullptr && perm != nullptr && q_out != nullptr && k_out != nullptr &&
                 v_out != nullptr,
             "magi2::ops::qkv_rope96_bf16: null pointer");
  TELA_CHECK(rows > 0 && total_rows > 0 && q_heads > 0 && kv_heads > 0 && head_dim >= k_rope_dim &&
                 std::isfinite(eps) && eps > 0.0f,
             "magi2::ops::qkv_rope96_bf16: invalid args");
  const int total_heads = q_heads + 2 * kv_heads;
  const std::size_t in_bytes =
      std::size_t(rows) * std::size_t(total_heads) * std::size_t(head_dim) * sizeof(__nv_bfloat16);
  const std::size_t q_bytes =
      std::size_t(total_rows) * std::size_t(q_heads) * std::size_t(head_dim) * sizeof(__nv_bfloat16);
  const std::size_t kv_bytes =
      std::size_t(total_rows) * std::size_t(kv_heads) * std::size_t(head_dim) * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(q_out, q_bytes, qkv, in_bytes) && !overlaps(k_out, kv_bytes, qkv, in_bytes) &&
                 !overlaps(v_out, kv_bytes, qkv, in_bytes) && !overlaps(q_out, q_bytes, k_out, kv_bytes) &&
                 !overlaps(q_out, q_bytes, v_out, kv_bytes) && !overlaps(k_out, kv_bytes, v_out, kv_bytes),
             "magi2::ops::qkv_rope96_bf16: buffer overlap");
  constexpr int k_warps = k_block / 32;
  const std::size_t total_slots = std::size_t(rows) * std::size_t(total_heads);
  apply_rope96_kernel<__nv_bfloat16, true, true, true><<<blocks_for(total_slots, k_warps), k_block, 0, stream>>>(
      qkv, q_norm_weight, k_norm_weight, rope, perm, q_out, k_out, v_out, rows, total_rows, q_heads, kv_heads, head_dim,
      eps);
  CUDA_CHECK(cudaGetLastError());
}

void overwrite_time_embed(__nv_bfloat16* hidden, const float* raw_t, int total_rows, int valid_rows, int width,
                          cudaStream_t stream, const std::int32_t* perm) {
  if (total_rows == 0) return;
  TELA_CHECK(hidden != nullptr && raw_t != nullptr, "magi2::ops::overwrite_time_embed: null pointer");
  TELA_CHECK(total_rows > 0 && valid_rows >= 0 && valid_rows <= total_rows && width >= k_time_dim,
             "magi2::ops::overwrite_time_embed: invalid dimensions");
  const std::size_t total = std::size_t(total_rows) * std::size_t(k_time_half);
  overwrite_time_embed_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(hidden, raw_t, perm, total_rows,
                                                                                  valid_rows, width);
  CUDA_CHECK(cudaGetLastError());
}

void patchify_video(const float* latent_cthw, float* dst_rows, int channels, int t, int h, int w, int dst_cols,
                    cudaStream_t stream) {
  const int eff_cols = dst_cols > 0 ? dst_cols : channels;
  TELA_CHECK(latent_cthw != nullptr && dst_rows != nullptr, "magi2::ops::patchify_video: null pointer");
  TELA_CHECK(channels > 0 && t > 0 && h > 0 && w > 0 && eff_cols >= channels,
             "magi2::ops::patchify_video: invalid dimensions");
  const std::size_t thw = std::size_t(t) * std::size_t(h) * std::size_t(w);
  const std::size_t src_bytes = thw * std::size_t(channels) * sizeof(float);
  const std::size_t dst_bytes = thw * std::size_t(eff_cols) * sizeof(float);
  TELA_CHECK(!overlaps(dst_rows, dst_bytes, latent_cthw, src_bytes), "magi2::ops::patchify_video: buffers overlap");
  patchify_video_kernel<<<blocks_for(thw * std::size_t(channels), k_block), k_block, 0, stream>>>(
      latent_cthw, dst_rows, channels, thw, eff_cols);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_video(const float* src_rows, float* latent_cthw, int channels, int t, int h, int w, int src_cols,
                      cudaStream_t stream) {
  const int eff_cols = src_cols > 0 ? src_cols : channels;
  TELA_CHECK(src_rows != nullptr && latent_cthw != nullptr, "magi2::ops::unpatchify_video: null pointer");
  TELA_CHECK(channels > 0 && t > 0 && h > 0 && w > 0 && eff_cols >= channels,
             "magi2::ops::unpatchify_video: invalid dimensions");
  const std::size_t thw = std::size_t(t) * std::size_t(h) * std::size_t(w);
  const std::size_t src_bytes = thw * std::size_t(eff_cols) * sizeof(float);
  const std::size_t dst_bytes = thw * std::size_t(channels) * sizeof(float);
  TELA_CHECK(!overlaps(latent_cthw, dst_bytes, src_rows, src_bytes), "magi2::ops::unpatchify_video: buffers overlap");
  unpatchify_video_kernel<<<blocks_for(thw * std::size_t(channels), k_block), k_block, 0, stream>>>(
      src_rows, latent_cthw, channels, thw, eff_cols);
  CUDA_CHECK(cudaGetLastError());
}

void mul_attn_gate(const __nv_bfloat16* attn_out, const float* gate_logits, __nv_bfloat16* out, int rows, int heads,
                   int head_dim, cudaStream_t stream) {
  launch_mul_attn_gate(attn_out, nullptr, gate_logits, out, rows, rows, heads, head_dim, "magi2::ops::mul_attn_gate",
                       stream);
}

void permute_gate_bf16(const __nv_bfloat16* attn_out, const std::int32_t* perm,
                                         const float* gate_logits, __nv_bfloat16* out, int rows, int src_rows,
                                         int heads, int head_dim, cudaStream_t stream) {
  if (rows == 0) return;
  TELA_CHECK(perm != nullptr, "magi2::ops::permute_gate_bf16: null perm");
  launch_mul_attn_gate(attn_out, perm, gate_logits, out, rows, src_rows, heads, head_dim,
                       "magi2::ops::permute_gate_bf16", stream);
}

void modality_permute_bf16(const __nv_bfloat16* src, const std::int32_t* perm, __nv_bfloat16* dst, int rows,
                           int src_rows, int cols, cudaStream_t stream) {
  launch_gather_rows(src, perm, dst, rows, src_rows, cols, "magi2::ops::modality_permute_bf16", stream);
}

void modality_unpermute_bf16(const __nv_bfloat16* src, const std::int32_t* inv_perm, __nv_bfloat16* dst, int rows,
                             int src_rows, int cols, cudaStream_t stream) {
  launch_gather_rows<false>(src, inv_perm, dst, rows, src_rows, cols, "magi2::ops::modality_unpermute_bf16", stream);
}

void scatter_rows_bf16(const __nv_bfloat16* src, const std::int32_t* perm, __nv_bfloat16* dst, int rows, int dst_rows,
                       int cols, cudaStream_t stream) {
  launch_gather_rows<true>(src, perm, dst, rows, dst_rows, cols, "magi2::ops::scatter_rows_bf16", stream);
}

void ear_denorm_f32(const float* latents, const float* mean, const float* std_dev, float* out, int steps, int dim,
                    cudaStream_t stream) {
  if (steps == 0) return;
  TELA_CHECK(latents != nullptr && mean != nullptr && std_dev != nullptr && out != nullptr,
             "magi2::ops::ear_denorm_f32: null pointer");
  TELA_CHECK(steps > 0 && dim > 0, "magi2::ops::ear_denorm_f32: invalid dimensions");
  const std::size_t total = std::size_t(steps) * std::size_t(dim);
  ear_denorm_f32_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(latents, mean, std_dev, out, steps, dim);
  CUDA_CHECK(cudaGetLastError());
}

void ear_split_mean_norm_f32(const float* src_t2c, const float* mean, const float* std_dev, float* out_tc, int steps,
                             int dim, cudaStream_t stream) {
  if (steps == 0) return;
  TELA_CHECK(src_t2c != nullptr && mean != nullptr && std_dev != nullptr && out_tc != nullptr,
             "magi2::ops::ear_split_mean_norm_f32: null pointer");
  TELA_CHECK(steps > 0 && dim > 0, "magi2::ops::ear_split_mean_norm_f32: invalid dimensions");
  const std::size_t src_bytes = std::size_t(steps) * (std::size_t(2) * std::size_t(dim)) * sizeof(float);
  const std::size_t out_bytes = std::size_t(steps) * std::size_t(dim) * sizeof(float);
  const std::size_t stats_bytes = std::size_t(dim) * sizeof(float);
  TELA_CHECK(!overlaps(out_tc, out_bytes, src_t2c, src_bytes),
             "magi2::ops::ear_split_mean_norm_f32: src and out overlap");
  TELA_CHECK(!overlaps(out_tc, out_bytes, mean, stats_bytes) && !overlaps(out_tc, out_bytes, std_dev, stats_bytes),
             "magi2::ops::ear_split_mean_norm_f32: stats and out overlap");
  const std::size_t total = std::size_t(steps) * std::size_t(dim);
  ear_split_mean_norm_f32_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(src_t2c, mean, std_dev, out_tc,
                                                                                     steps, dim);
  CUDA_CHECK(cudaGetLastError());
}

void ear_rope32_attn_f32(const float* qkv, float* out, int steps, int heads, int head_dim, cudaStream_t stream) {
  if (steps == 0) return;
  TELA_CHECK(qkv != nullptr && out != nullptr, "magi2::ops::ear_rope32_attn_f32: null pointer");
  TELA_CHECK(steps > 0 && heads > 0 && head_dim == 32,
             "magi2::ops::ear_rope32_attn_f32: requires steps > 0, heads > 0, head_dim == 32");
  const std::size_t qkv_bytes = std::size_t(steps) * std::size_t(3 * heads * head_dim) * sizeof(float);
  const std::size_t out_bytes = std::size_t(steps) * std::size_t(heads * head_dim) * sizeof(float);
  TELA_CHECK(!overlaps(out, out_bytes, qkv, qkv_bytes), "magi2::ops::ear_rope32_attn_f32: qkv and out overlap");
  constexpr int k_warps = k_block / 32;
  const std::size_t slots = std::size_t(steps) * std::size_t(heads);
  ear_rope32_attn_f32_kernel<<<blocks_for(slots, k_warps), k_block, 0, stream>>>(qkv, out, steps, heads);
  CUDA_CHECK(cudaGetLastError());
}

void ear_glu_silu_f32(const float* in, float* out, int rows, int dim, cudaStream_t stream) {
  if (rows == 0) return;
  TELA_CHECK(in != nullptr && out != nullptr, "magi2::ops::ear_glu_silu_f32: null pointer");
  TELA_CHECK(rows > 0 && dim > 0, "magi2::ops::ear_glu_silu_f32: invalid dimensions");
  const std::size_t in_bytes = std::size_t(rows) * std::size_t(2 * dim) * sizeof(float);
  const std::size_t out_bytes = std::size_t(rows) * std::size_t(dim) * sizeof(float);
  TELA_CHECK(!overlaps(out, out_bytes, in, in_bytes), "magi2::ops::ear_glu_silu_f32: in and out overlap");
  const std::size_t total = std::size_t(rows) * std::size_t(dim);
  ear_glu_silu_f32_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(in, out, rows, dim);
  CUDA_CHECK(cudaGetLastError());
}

void ear_interleaved_to_planar_f32(const float* src_tc, float* dst_ct, int frames, int channels, cudaStream_t stream) {
  if (frames == 0) return;
  TELA_CHECK(src_tc != nullptr && dst_ct != nullptr, "magi2::ops::ear_interleaved_to_planar_f32: null pointer");
  TELA_CHECK(frames > 0 && channels > 0, "magi2::ops::ear_interleaved_to_planar_f32: invalid dimensions");
  const std::size_t bytes = std::size_t(frames) * std::size_t(channels) * sizeof(float);
  TELA_CHECK(!overlaps(dst_ct, bytes, src_tc, bytes), "magi2::ops::ear_interleaved_to_planar_f32: buffers overlap");
  const std::size_t total = std::size_t(frames) * std::size_t(channels);
  ear_interleaved_to_planar_f32_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(src_tc, dst_ct, frames,
                                                                                           channels);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu7_bf16(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int rows, int inter, cudaStream_t stream) {
  if (rows == 0) return;
  TELA_CHECK(gate_up != nullptr && out != nullptr, "magi2::ops::swiglu7_bf16: null pointer");
  TELA_CHECK(rows > 0 && inter > 0, "magi2::ops::swiglu7_bf16: invalid dims");
  if ((inter & 7) == 0 && is_aligned16(gate_up) && is_aligned16(out)) {
    const int vec_inter = inter >> 3;
    const std::size_t total = std::size_t(rows) * std::size_t(vec_inter);
    swiglu7_bf16_vec8_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(gate_up), reinterpret_cast<uint4*>(out), rows, vec_inter);
  } else {
    const std::size_t total = std::size_t(rows) * std::size_t(inter);
    swiglu7_bf16_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(gate_up, out, rows, inter);
  }
  CUDA_CHECK(cudaGetLastError());
}

void add_bias_f32_to_bf16(const float* src, const float* bias, __nv_bfloat16* dst, int rows, int cols,
                          cudaStream_t stream) {
  if (rows == 0) return;
  TELA_CHECK(src != nullptr && dst != nullptr, "magi2::ops::add_bias_f32_to_bf16: null pointer");
  TELA_CHECK(rows > 0 && cols > 0, "magi2::ops::add_bias_f32_to_bf16: invalid dims");
  const std::size_t total = std::size_t(rows) * std::size_t(cols);
  add_bias_f32_to_bf16_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(src, bias, dst, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

namespace {

template <bool ToHsd>
void launch_heads_transpose(const __nv_bfloat16* src, __nv_bfloat16* dst, int rows, int num_heads, int d_head,
                                     const char* tag, cudaStream_t stream) {
  if (rows == 0) return;
  TELA_CHECK(src != nullptr && dst != nullptr, std::string(tag) + ": null pointer");
  TELA_CHECK(rows > 0 && num_heads > 0 && d_head > 0, std::string(tag) + ": invalid dims");
  const std::size_t bytes =
      std::size_t(rows) * std::size_t(num_heads) * std::size_t(d_head) * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(dst, bytes, src, bytes), std::string(tag) + ": buffer overlap");
  if ((d_head & 7) == 0 && is_aligned16(src) && is_aligned16(dst)) {
    const int vec_d = d_head >> 3;
    const std::size_t total = std::size_t(rows) * std::size_t(num_heads) * std::size_t(vec_d);
    heads_transpose_kernel<uint4, ToHsd><<<blocks_for(total, k_block), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst), rows, num_heads, vec_d);
  } else {
    const std::size_t total = std::size_t(rows) * std::size_t(num_heads) * std::size_t(d_head);
    heads_transpose_kernel<__nv_bfloat16, ToHsd><<<blocks_for(total, k_block), k_block, 0, stream>>>(
        src, dst, rows, num_heads, d_head);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void heads_to_hsd_bf16(const __nv_bfloat16* src_shd, __nv_bfloat16* dst_hsd, int rows, int num_heads,
                                     int d_head, cudaStream_t stream) {
  launch_heads_transpose<true>(src_shd, dst_hsd, rows, num_heads, d_head,
                                        "magi2::ops::heads_to_hsd_bf16", stream);
}

void heads_to_shd_bf16(const __nv_bfloat16* src_hsd, __nv_bfloat16* dst_shd, int rows, int num_heads,
                                     int d_head, cudaStream_t stream) {
  launch_heads_transpose<false>(src_hsd, dst_shd, rows, num_heads, d_head,
                                         "magi2::ops::heads_to_shd_bf16", stream);
}

void bf16_to_f32_heads_chunk(const __nv_bfloat16* src_hsd, float* dst_hcd, int heads, int src_rows, int row_begin,
                             int chunk_rows, int d_head, cudaStream_t stream) {
  TELA_CHECK(heads >= 0 && src_rows >= 0 && row_begin >= 0 && chunk_rows >= 0 && d_head > 0,
             "magi2::ops::bf16_to_f32_heads_chunk: invalid dims");
  if (heads == 0 || chunk_rows == 0) return;
  TELA_CHECK(heads <= 65535 && row_begin <= src_rows && chunk_rows <= src_rows - row_begin,
             "magi2::ops::bf16_to_f32_heads_chunk: slice out of range");
  TELA_CHECK(src_hsd != nullptr && dst_hcd != nullptr, "magi2::ops::bf16_to_f32_heads_chunk: null pointer");
  const std::size_t src_bytes =
      std::size_t(heads) * std::size_t(src_rows) * std::size_t(d_head) * sizeof(__nv_bfloat16);
  const std::size_t dst_bytes =
      std::size_t(heads) * std::size_t(chunk_rows) * std::size_t(d_head) * sizeof(float);
  TELA_CHECK(!overlaps(dst_hcd, dst_bytes, src_hsd, src_bytes),
             "magi2::ops::bf16_to_f32_heads_chunk: buffer overlap");
  if ((d_head & 7) == 0 && is_aligned16(src_hsd) && is_aligned16(dst_hcd)) {
    const std::size_t vec_d = static_cast<std::size_t>(d_head >> 3);
    const std::size_t src_head_stride_v = std::size_t(src_rows) * vec_d;
    const std::size_t row_begin_v = std::size_t(row_begin) * vec_d;
    const std::size_t chunk_vecs = std::size_t(chunk_rows) * vec_d;
    const dim3 grid(blocks_for(chunk_vecs, k_block), static_cast<unsigned>(heads));
    bf16_to_f32_heads_chunk_vec8_kernel<<<grid, k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(src_hsd), reinterpret_cast<float4*>(dst_hcd), src_head_stride_v, row_begin_v,
        chunk_vecs);
  } else {
    const std::size_t src_head_stride = std::size_t(src_rows) * std::size_t(d_head);
    const std::size_t row_begin_off = std::size_t(row_begin) * std::size_t(d_head);
    const std::size_t chunk_elems = std::size_t(chunk_rows) * std::size_t(d_head);
    const dim3 grid(blocks_for(chunk_elems, k_block), static_cast<unsigned>(heads));
    bf16_to_f32_heads_chunk_scalar_kernel<<<grid, k_block, 0, stream>>>(
        src_hsd, dst_hcd, src_head_stride, row_begin_off, chunk_elems);
  }
  CUDA_CHECK(cudaGetLastError());
}

void nvfp4_swap_nibbles_inplace(std::uint8_t* data, std::size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  TELA_CHECK(data != nullptr, "magi2::ops::nvfp4_swap_nibbles_inplace: null pointer");
  if (is_aligned16(data) && (bytes & 15u) == 0u) {
    const std::size_t vecs = bytes >> 4;
    nvfp4_swap_nibbles_u4_kernel<<<blocks_for(vecs, k_block), k_block, 0, stream>>>(reinterpret_cast<uint4*>(data),
                                                                                    vecs);
  } else {
    nvfp4_swap_nibbles_u8_kernel<<<blocks_for(bytes, k_block), k_block, 0, stream>>>(data, bytes);
  }
  CUDA_CHECK(cudaGetLastError());
}

void nvfp4_unswizzle_128x4(const std::uint8_t* src, std::uint8_t* dst, int planes, int rows, int scale_cols,
                           cudaStream_t stream) {
  if (planes == 0) return;
  TELA_CHECK(src != nullptr && dst != nullptr, "magi2::ops::nvfp4_unswizzle_128x4: null pointer");
  TELA_CHECK(planes > 0 && rows > 0 && (rows % 128) == 0 && scale_cols > 0 && (scale_cols % 4) == 0,
             "magi2::ops::nvfp4_unswizzle_128x4: invalid dims (require rows % 128 == 0 and scale_cols % 4 == 0)");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(src) & 3u) == 0u && (reinterpret_cast<std::uintptr_t>(dst) & 3u) == 0u,
             "magi2::ops::nvfp4_unswizzle_128x4: src and dst must be 4-byte aligned");
  const std::size_t total_bytes = std::size_t(planes) * std::size_t(rows) * std::size_t(scale_cols);
  TELA_CHECK(!overlaps(src, total_bytes, dst, total_bytes), "magi2::ops::nvfp4_unswizzle_128x4: src overlaps dst");
  const int r_tiles = rows / 128;
  const int c_tiles = scale_cols / 4;
  const std::size_t total_groups = std::size_t(planes) * std::size_t(r_tiles) * std::size_t(c_tiles) * 128u;
  nvfp4_unswizzle_128x4_kernel<<<blocks_for(total_groups, k_block), k_block, 0, stream>>>(
      reinterpret_cast<const std::uint32_t*>(src), reinterpret_cast<std::uint32_t*>(dst), planes, r_tiles, c_tiles);
  CUDA_CHECK(cudaGetLastError());
}

void check_all_finite_bf16(const __nv_bfloat16* x, std::size_t elems, std::int32_t* bad_flag_dev,
                           cudaStream_t stream) {
  if (elems == 0u) return;
  TELA_CHECK(x != nullptr && bad_flag_dev != nullptr, "magi2::ops::check_all_finite_bf16: null pointer");
  const unsigned int grid = static_cast<unsigned int>(std::min<std::size_t>(blocks_for(elems, k_block), 4096u));
  check_all_finite_bf16_kernel<<<grid, k_block, 0, stream>>>(reinterpret_cast<const std::uint16_t*>(x), elems,
                                                             bad_flag_dev);
  CUDA_CHECK(cudaGetLastError());
}

void check_all_finite_f32(const float* x, std::size_t elems, std::int32_t* bad_flag_dev, cudaStream_t stream) {
  if (elems == 0u) return;
  TELA_CHECK(x != nullptr && bad_flag_dev != nullptr, "magi2::ops::check_all_finite_f32: null pointer");
  const unsigned int grid = static_cast<unsigned int>(std::min<std::size_t>(blocks_for(elems, k_block), 4096u));
  check_all_finite_f32_kernel<<<grid, k_block, 0, stream>>>(x, elems, bad_flag_dev);
  CUDA_CHECK(cudaGetLastError());
}

void f32_tchw_to_u8_thwc(const float* src_tchw, std::uint8_t* dst_thwc, int frames, int height, int width,
                         cudaStream_t stream) {
  if (frames == 0) return;
  TELA_CHECK(src_tchw != nullptr && dst_thwc != nullptr, "magi2::ops::f32_tchw_to_u8_thwc: null pointer");
  TELA_CHECK(frames > 0 && height > 0 && width > 0, "magi2::ops::f32_tchw_to_u8_thwc: invalid dimensions");
  const std::size_t hw = std::size_t(height) * std::size_t(width);
  const std::size_t total_scalars = std::size_t(frames) * std::size_t(3) * hw;
  const std::size_t src_bytes = total_scalars * sizeof(float);
  const std::size_t dst_bytes = total_scalars * sizeof(std::uint8_t);
  TELA_CHECK(!overlaps(dst_thwc, dst_bytes, src_tchw, src_bytes),
             "magi2::ops::f32_tchw_to_u8_thwc: src and dst overlap");
  const unsigned gy = static_cast<unsigned>(std::min(frames, 65535));
  if ((hw & 3u) == 0u && is_aligned16(src_tchw) && (reinterpret_cast<std::uintptr_t>(dst_thwc) & 3u) == 0u) {
    const std::size_t hw_vec4 = hw >> 2;
    const dim3 grid(blocks_for(hw_vec4, k_block), gy, 1u);
    f32_tchw_to_u8_thwc_vec4_kernel<<<grid, k_block, 0, stream>>>(src_tchw, reinterpret_cast<std::uint32_t*>(dst_thwc),
                                                                  frames, hw_vec4);
  } else {
    const dim3 grid(blocks_for(hw, k_block), gy, 1u);
    f32_tchw_to_u8_thwc_scalar_kernel<<<grid, k_block, 0, stream>>>(src_tchw, dst_thwc, frames, hw);
  }
  CUDA_CHECK(cudaGetLastError());
}

void interleave_gate_up_rows_u8(const std::uint8_t* src, std::uint8_t* dst, int planes, int inter, int row_bytes,
                                cudaStream_t stream) {
  if (planes == 0) return;
  TELA_CHECK(src != nullptr && dst != nullptr, "magi2::ops::interleave_gate_up_rows_u8: null pointer");
  TELA_CHECK(planes > 0 && inter > 0 && row_bytes > 0, "magi2::ops::interleave_gate_up_rows_u8: invalid dimensions");
  const std::size_t total_bytes =
      std::size_t(planes) * std::size_t(inter) * 2u * std::size_t(row_bytes);
  TELA_CHECK(!overlaps(src, total_bytes, dst, total_bytes),
             "magi2::ops::interleave_gate_up_rows_u8: src overlaps dst");
  if (is_aligned16(src) && is_aligned16(dst) && (row_bytes & 15) == 0) {
    const int row_vecs = row_bytes >> 4;
    const std::size_t total_vecs = total_bytes >> 4;
    interleave_gate_up_rows_kernel<uint4><<<blocks_for(total_vecs, k_block), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst), planes, inter, row_vecs);
  } else if ((reinterpret_cast<std::uintptr_t>(src) & 3u) == 0u &&
             (reinterpret_cast<std::uintptr_t>(dst) & 3u) == 0u && (row_bytes & 3) == 0) {
    const int row_vecs = row_bytes >> 2;
    const std::size_t total_vecs = total_bytes >> 2;
    interleave_gate_up_rows_kernel<std::uint32_t><<<blocks_for(total_vecs, k_block), k_block, 0, stream>>>(
        reinterpret_cast<const std::uint32_t*>(src), reinterpret_cast<std::uint32_t*>(dst), planes, inter, row_vecs);
  } else {
    interleave_gate_up_rows_kernel<std::uint8_t><<<blocks_for(total_bytes, k_block), k_block, 0, stream>>>(
        src, dst, planes, inter, row_bytes);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::magi2::ops
