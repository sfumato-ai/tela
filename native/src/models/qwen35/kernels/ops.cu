#include "models/qwen35/kernels/ops.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/reduce.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace tela::qwen35::ops {
namespace {

constexpr int k_block = 256;
constexpr int k_warps = k_block / 32;

using kernels::is_aligned16;

__global__ void __launch_bounds__(k_block)
split_q_gate_vec8_kernel(const uint4* __restrict__ qg, uint4* __restrict__ q, uint4* __restrict__ gate,
                         std::size_t total_vecs, int head_vecs) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total_vecs) return;
  const std::size_t head_slot = idx / std::size_t(head_vecs);
  const std::size_t vec_in_head = idx - head_slot * std::size_t(head_vecs);
  const std::size_t src_base = head_slot * (2u * std::size_t(head_vecs)) + vec_in_head;
  q[idx] = qg[src_base];
  gate[idx] = qg[src_base + std::size_t(head_vecs)];
}

__global__ void __launch_bounds__(k_block)
split_q_gate_scalar_kernel(const __nv_bfloat16* __restrict__ qg, __nv_bfloat16* __restrict__ q,
                           __nv_bfloat16* __restrict__ gate, std::size_t total, int head_dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;
  const std::size_t head_slot = idx / std::size_t(head_dim);
  const std::size_t d = idx - head_slot * std::size_t(head_dim);
  const std::size_t src_base = head_slot * (2u * std::size_t(head_dim)) + d;
  q[idx] = qg[src_base];
  gate[idx] = qg[src_base + std::size_t(head_dim)];
}

__global__ void __launch_bounds__(k_block)
mul_sigmoid_vec8_kernel(uint4* __restrict__ x, const uint4* __restrict__ gate, std::size_t total_vecs) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total_vecs) return;
  float xv[8];
  float gv[8];
  kernels::unpack_bf16x8(x[idx], xv);
  kernels::unpack_bf16x8(gate[idx], gv);
#pragma unroll
  for (int k = 0; k < 8; ++k) xv[k] *= kernels::sigmoid_f32(gv[k]);
  x[idx] = kernels::pack_bf16x8(xv);
}

__global__ void __launch_bounds__(k_block)
mul_sigmoid_scalar_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ gate, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= count) return;
  x[idx] = from_f32<__nv_bfloat16>(to_f32(x[idx]) * kernels::sigmoid_f32(to_f32(gate[idx])));
}

__global__ void __launch_bounds__(k_block)
silu_mul_vec8_kernel(const uint4* __restrict__ gate, const uint4* __restrict__ up, uint4* __restrict__ out,
                     std::size_t total_vecs) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total_vecs) return;
  float gv[8];
  float uv[8];
  kernels::unpack_bf16x8(gate[idx], gv);
  kernels::unpack_bf16x8(up[idx], uv);
#pragma unroll
  for (int k = 0; k < 8; ++k) gv[k] = kernels::silu_f32(gv[k]) * uv[k];
  out[idx] = kernels::pack_bf16x8(gv);
}

__global__ void __launch_bounds__(k_block)
silu_mul_scalar_kernel(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                       __nv_bfloat16* __restrict__ out, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= count) return;
  out[idx] = from_f32<__nv_bfloat16>(kernels::silu_f32(to_f32(gate[idx])) * to_f32(up[idx]));
}

__global__ void __launch_bounds__(k_block)
qk_norm_rope_neox_kernel(__nv_bfloat16* __restrict__ x, const float* __restrict__ norm_w, int heads, int head_dim,
                         int rotary_dim, float eps, float neg_2_log2_theta_over_d, int pos0) {
  __shared__ float smem[k_warps];
  __shared__ float s_rot[k_block];

  const int tid = int(threadIdx.x);
  const int slot = int(blockIdx.x);
  const int token = slot / heads;
  __nv_bfloat16* row = x + std::size_t(slot) * std::size_t(head_dim);

  const float raw = (tid < head_dim) ? to_f32(row[tid]) : 0.0f;
  __nv_bfloat16 normed = (tid < head_dim) ? row[tid] : from_f32<__nv_bfloat16>(0.0f);
  if (norm_w != nullptr) {
    const float sum_sq = kernels::block_reduce_sum<k_block>(raw * raw, smem);
    const float inv_rms = rsqrtf(sum_sq / float(head_dim) + eps);
    if (tid < head_dim) normed = from_f32<__nv_bfloat16>(raw * inv_rms * norm_w[tid]);
  }

  if (rotary_dim <= 0) {
    if (tid < head_dim) row[tid] = normed;
    return;
  }

  if (tid < rotary_dim) s_rot[tid] = to_f32(normed);
  __syncthreads();

  const int half_dim = rotary_dim >> 1;
  if (tid < half_dim) {
    const float inv_freq = exp2f(float(tid) * neg_2_log2_theta_over_d);
    const float angle = float(pos0 + token) * inv_freq;
    float s = 0.0f;
    float c = 1.0f;
    kernels::sincos_cody_waite(angle, s, c);
    const float x0 = s_rot[tid];
    const float x1 = s_rot[tid + half_dim];
    row[tid] = from_f32<__nv_bfloat16>(fmaf(x0, c, -x1 * s));
    row[tid + half_dim] = from_f32<__nv_bfloat16>(fmaf(x0, s, x1 * c));
  } else if (tid >= rotary_dim && tid < head_dim) {
    row[tid] = normed;
  }
}

}  // namespace

void split_q_gate(const __nv_bfloat16* qg, __nv_bfloat16* q, __nv_bfloat16* gate, int tokens, int q_heads,
                  int head_dim, cudaStream_t stream) {
  TELA_CHECK(qg != nullptr && q != nullptr && gate != nullptr, "qwen35::ops::split_q_gate: null pointer");
  TELA_CHECK(tokens > 0 && q_heads > 0 && head_dim > 0, "qwen35::ops::split_q_gate: invalid dimensions");
  const std::size_t out_elems = std::size_t(tokens) * std::size_t(q_heads) * std::size_t(head_dim);
  const std::size_t out_bytes = out_elems * sizeof(__nv_bfloat16);
  const std::size_t in_bytes = out_bytes * 2u;
  TELA_CHECK(!overlaps(q, out_bytes, qg, in_bytes) && !overlaps(gate, out_bytes, qg, in_bytes) &&
                 !overlaps(q, out_bytes, gate, out_bytes),
             "qwen35::ops::split_q_gate: overlapping buffers");
  if ((head_dim & 7) == 0 && is_aligned16(qg) && is_aligned16(q) && is_aligned16(gate)) {
    const std::size_t total_vecs = out_elems >> 3;
    split_q_gate_vec8_kernel<<<blocks_for(total_vecs, k_block), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(qg), reinterpret_cast<uint4*>(q), reinterpret_cast<uint4*>(gate), total_vecs,
        head_dim >> 3);
  } else {
    split_q_gate_scalar_kernel<<<blocks_for(out_elems, k_block), k_block, 0, stream>>>(qg, q, gate, out_elems,
                                                                                       head_dim);
  }
  CUDA_CHECK(cudaGetLastError());
}

void mul_sigmoid_inplace(__nv_bfloat16* x, const __nv_bfloat16* gate, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  TELA_CHECK(x != nullptr && gate != nullptr, "qwen35::ops::mul_sigmoid_inplace: null pointer");
  const std::size_t bytes = count * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(x, bytes, gate, bytes), "qwen35::ops::mul_sigmoid_inplace: overlapping buffers");
  if ((count & 7u) == 0u && is_aligned16(x) && is_aligned16(gate)) {
    const std::size_t total_vecs = count >> 3;
    mul_sigmoid_vec8_kernel<<<blocks_for(total_vecs, k_block), k_block, 0, stream>>>(
        reinterpret_cast<uint4*>(x), reinterpret_cast<const uint4*>(gate), total_vecs);
  } else {
    mul_sigmoid_scalar_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(x, gate, count);
  }
  CUDA_CHECK(cudaGetLastError());
}

void silu_mul(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
              cudaStream_t stream) {
  if (count == 0) return;
  TELA_CHECK(gate != nullptr && up != nullptr && out != nullptr, "qwen35::ops::silu_mul: null pointer");
  const std::size_t bytes = count * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(out, bytes, gate, bytes) && !overlaps(out, bytes, up, bytes),
             "qwen35::ops::silu_mul: out overlaps gate or up");
  if ((count & 7u) == 0u && is_aligned16(gate) && is_aligned16(up) && is_aligned16(out)) {
    const std::size_t total_vecs = count >> 3;
    silu_mul_vec8_kernel<<<blocks_for(total_vecs, k_block), k_block, 0, stream>>>(
        reinterpret_cast<const uint4*>(gate), reinterpret_cast<const uint4*>(up), reinterpret_cast<uint4*>(out),
        total_vecs);
  } else {
    silu_mul_scalar_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(gate, up, out, count);
  }
  CUDA_CHECK(cudaGetLastError());
}

void qk_norm_rope_neox(__nv_bfloat16* x, const float* norm_w, int tokens, int heads, int head_dim, int rotary_dim,
                       float eps, float rope_theta, int pos0, cudaStream_t stream) {
  TELA_CHECK(x != nullptr, "qwen35::ops::qk_norm_rope_neox: null x");
  TELA_CHECK(tokens > 0 && heads > 0 && head_dim > 0 && head_dim <= k_block,
             "qwen35::ops::qk_norm_rope_neox: invalid dimensions");
  TELA_CHECK(rotary_dim >= 0 && rotary_dim <= head_dim && (rotary_dim & 1) == 0,
             "qwen35::ops::qk_norm_rope_neox: invalid rotary_dim");
  TELA_CHECK(eps > 0.0f && std::isfinite(eps) && rope_theta > 0.0f && std::isfinite(rope_theta),
             "qwen35::ops::qk_norm_rope_neox: invalid eps or rope_theta");
  if (norm_w != nullptr) {
    const std::size_t x_bytes = std::size_t(tokens) * std::size_t(heads) * std::size_t(head_dim) * sizeof(__nv_bfloat16);
    TELA_CHECK(!overlaps(x, x_bytes, norm_w, std::size_t(head_dim) * sizeof(float)),
               "qwen35::ops::qk_norm_rope_neox: x overlaps norm_w");
  }
  const float neg_2_log2_theta_over_d =
      rotary_dim > 0 ? static_cast<float>(-2.0 * std::log2(double(rope_theta)) / double(rotary_dim)) : 0.0f;
  const std::size_t slots = std::size_t(tokens) * std::size_t(heads);
  TELA_CHECK(slots <= 0xffffffffu, "qwen35::ops::qk_norm_rope_neox: grid exceeds UINT_MAX");
  qk_norm_rope_neox_kernel<<<static_cast<unsigned>(slots), k_block, 0, stream>>>(
      x, norm_w, heads, head_dim, rotary_dim, eps, neg_2_log2_theta_over_d, pos0);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::qwen35::ops
