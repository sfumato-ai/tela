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

using kernels::FastDiv;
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
add_bias_vec8_kernel(uint4* __restrict__ x, const uint4* __restrict__ bias, std::size_t total_vecs, int col_vecs) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total_vecs) return;
  const int cv = static_cast<int>(idx % std::size_t(col_vecs));
  float xv[8];
  float bv[8];
  kernels::unpack_bf16x8(x[idx], xv);
  kernels::unpack_bf16x8(bias[cv], bv);
#pragma unroll
  for (int k = 0; k < 8; ++k) xv[k] += bv[k];
  x[idx] = kernels::pack_bf16x8(xv);
}

__global__ void __launch_bounds__(k_block)
add_bias_scalar_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, std::size_t total,
                       int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % std::size_t(cols));
  x[idx] = from_f32<__nv_bfloat16>(to_f32(x[idx]) + to_f32(bias[c]));
}

template <int SubWarp>
__global__ void __launch_bounds__(k_block)
qk_norm_rope_neox_vec8_kernel(uint4* __restrict__ x, const float4* __restrict__ norm_w, std::size_t total_slots,
                              FastDiv fd_heads, int head_vecs, int h_lanes, float inv_head_dim, float eps,
                              float neg_2_log2_theta_over_d, int pos0, const std::int32_t* __restrict__ pos_t,
                              const std::int32_t* __restrict__ pos_h, const std::int32_t* __restrict__ pos_w,
                              int h_lim, int w_lim) {
  static_assert(SubWarp == 8 || SubWarp == 16 || SubWarp == 32);
  constexpr int k_rows_per_block = k_block / SubWarp;
  const int sub_lane = int(threadIdx.x) & (SubWarp - 1);
  const int sub_id = int(threadIdx.x) / SubWarp;
  const std::size_t slot = std::size_t(blockIdx.x) * std::size_t(k_rows_per_block) + std::size_t(sub_id);
  const bool valid = slot < total_slots;
  const bool active = valid && (sub_lane < head_vecs);

  uint4* row_v = valid ? (x + slot * std::size_t(head_vecs)) : nullptr;
  float v[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float sum_sq = 0.0f;
  if (active) {
    kernels::unpack_bf16x8(row_v[sub_lane], v);
#pragma unroll
    for (int k = 0; k < 8; ++k) sum_sq = fmaf(v[k], v[k], sum_sq);
  }

  if (norm_w != nullptr) {
#pragma unroll
    for (int mask = SubWarp >> 1; mask > 0; mask >>= 1) {
      sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, mask);
    }
    const float inv_rms = rsqrtf(sum_sq * inv_head_dim + eps);
    if (active) {
      const float4 w0 = __ldg(&norm_w[sub_lane * 2]);
      const float4 w1 = __ldg(&norm_w[sub_lane * 2 + 1]);
      const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        v[k] = to_f32(from_f32<__nv_bfloat16>(v[k] * inv_rms * w[k]));
      }
    }
  }

  if (h_lanes > 0) {
    const int lane_in_warp = int(threadIdx.x) & 31;
    const int sub_base = lane_in_warp & ~(SubWarp - 1);
    const bool is_rot = sub_lane < (h_lanes * 2);
    const bool is_hi = sub_lane >= h_lanes;
    const int partner_lane = is_rot ? (sub_base + (is_hi ? (sub_lane - h_lanes) : (sub_lane + h_lanes))) : lane_in_warp;
    float pv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) pv[k] = __shfl_sync(0xffffffffu, v[k], partner_lane);

    if (valid && is_rot) {
      const int token = int(fd_heads.div(static_cast<std::uint32_t>(slot)));
      int pos_lin = pos0 + token;
      int pt = 0, ph = 0, pw = 0;
      if (pos_t != nullptr) {
        pt = __ldg(&pos_t[token]);
        ph = __ldg(&pos_h[token]);
        pw = __ldg(&pos_w[token]);
      }
      const int d0 = (is_hi ? (sub_lane - h_lanes) : sub_lane) * 8;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int d = d0 + k;
        const float inv_freq = exp2f(float(d) * neg_2_log2_theta_over_d);
        int pos = pos_lin;
        if (pos_t != nullptr) {
          if (d < h_lim && (d % 3) == 1) pos = ph;
          else if (d < w_lim && (d % 3) == 2) pos = pw;
          else pos = pt;
        }
        float s = 0.0f;
        float c = 1.0f;
        kernels::sincos_cody_waite(float(pos) * inv_freq, s, c);
        v[k] = is_hi ? fmaf(pv[k], s, v[k] * c) : fmaf(v[k], c, -pv[k] * s);
      }
    }
  }

  if (active) row_v[sub_lane] = kernels::pack_bf16x8(v);
}

__global__ void __launch_bounds__(k_block)
qk_norm_rope_neox_kernel(__nv_bfloat16* __restrict__ x, const float* __restrict__ norm_w, int heads, int head_dim,
                         int rotary_dim, float eps, float neg_2_log2_theta_over_d, int pos0,
                         const std::int32_t* __restrict__ pos_t, const std::int32_t* __restrict__ pos_h,
                         const std::int32_t* __restrict__ pos_w, int h_lim, int w_lim) {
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
    int pos = pos0 + token;
    if (pos_t != nullptr) {
      if (tid < h_lim && (tid % 3) == 1) pos = pos_h[token];
      else if (tid < w_lim && (tid % 3) == 2) pos = pos_w[token];
      else pos = pos_t[token];
    }
    const float angle = float(pos) * inv_freq;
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

void add_bias_inplace(__nv_bfloat16* x, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0 || bias == nullptr) return;
  TELA_CHECK(x != nullptr, "qwen35::ops::add_bias_inplace: null x");
  const std::size_t total = std::size_t(rows) * std::size_t(cols);
  TELA_CHECK(!overlaps(x, total * sizeof(__nv_bfloat16), bias, std::size_t(cols) * sizeof(__nv_bfloat16)),
             "qwen35::ops::add_bias_inplace: x overlaps bias");
  if ((cols & 7) == 0 && is_aligned16(x) && is_aligned16(bias)) {
    const std::size_t total_vecs = total >> 3;
    add_bias_vec8_kernel<<<blocks_for(total_vecs, k_block), k_block, 0, stream>>>(
        reinterpret_cast<uint4*>(x), reinterpret_cast<const uint4*>(bias), total_vecs, cols >> 3);
  } else {
    add_bias_scalar_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(x, bias, total, cols);
  }
  CUDA_CHECK(cudaGetLastError());
}

void qk_norm_rope_neox(__nv_bfloat16* x, const float* norm_w, int tokens, int heads, int head_dim, int rotary_dim,
                       float eps, float rope_theta, int pos0, cudaStream_t stream, const std::int32_t* pos_t,
                       const std::int32_t* pos_h, const std::int32_t* pos_w, std::array<int, 3> mrope_section) {
  TELA_CHECK(x != nullptr, "qwen35::ops::qk_norm_rope_neox: null x");
  TELA_CHECK(tokens > 0 && heads > 0 && head_dim > 0 && head_dim <= k_block,
             "qwen35::ops::qk_norm_rope_neox: invalid dimensions");
  TELA_CHECK(rotary_dim >= 0 && rotary_dim <= head_dim && (rotary_dim & 1) == 0,
             "qwen35::ops::qk_norm_rope_neox: invalid rotary_dim");
  TELA_CHECK(eps > 0.0f && std::isfinite(eps) && rope_theta > 0.0f && std::isfinite(rope_theta),
             "qwen35::ops::qk_norm_rope_neox: invalid eps or rope_theta");
  const bool has_3d = (pos_t != nullptr || pos_h != nullptr || pos_w != nullptr);
  if (has_3d) {
    TELA_CHECK(pos_t != nullptr && pos_h != nullptr && pos_w != nullptr,
               "qwen35::ops::qk_norm_rope_neox: pos_t/pos_h/pos_w must all be non-null for 3D M-RoPE");
    TELA_CHECK(mrope_section[0] >= 0 && mrope_section[1] >= 0 && mrope_section[2] >= 0 &&
                   (mrope_section[0] + mrope_section[1] + mrope_section[2]) * 2 == rotary_dim,
               "qwen35::ops::qk_norm_rope_neox: mrope_section must be non-negative and sum to rotary_dim / 2");
  }
  if (norm_w != nullptr) {
    const std::size_t x_bytes = std::size_t(tokens) * std::size_t(heads) * std::size_t(head_dim) * sizeof(__nv_bfloat16);
    TELA_CHECK(!overlaps(x, x_bytes, norm_w, std::size_t(head_dim) * sizeof(float)),
               "qwen35::ops::qk_norm_rope_neox: x overlaps norm_w");
  }
  const float neg_2_log2_theta_over_d =
      rotary_dim > 0 ? static_cast<float>(-2.0 * std::log2(double(rope_theta)) / double(rotary_dim)) : 0.0f;
  const std::size_t slots = std::size_t(tokens) * std::size_t(heads);
  TELA_CHECK(slots <= 0xffffffffu, "qwen35::ops::qk_norm_rope_neox: grid exceeds UINT_MAX");
  const int h_lim = mrope_section[1] * 3;
  const int w_lim = mrope_section[2] * 3;
  if ((head_dim & 7) == 0 && (rotary_dim & 15) == 0 && is_aligned16(x) &&
      (norm_w == nullptr || is_aligned16(norm_w))) {
    const int head_vecs = head_dim >> 3;
    const int h_lanes = rotary_dim >> 4;
    const float inv_head_dim = 1.0f / float(head_dim);
    const FastDiv fd_heads = FastDiv::make(static_cast<std::uint32_t>(heads));
    auto* x_v = reinterpret_cast<uint4*>(x);
    const auto* nw_v = reinterpret_cast<const float4*>(norm_w);
    if (head_vecs <= 8) {
      qk_norm_rope_neox_vec8_kernel<8><<<blocks_for(slots, k_block / 8), k_block, 0, stream>>>(
          x_v, nw_v, slots, fd_heads, head_vecs, h_lanes, inv_head_dim, eps, neg_2_log2_theta_over_d, pos0, pos_t,
          pos_h, pos_w, h_lim, w_lim);
    } else if (head_vecs <= 16) {
      qk_norm_rope_neox_vec8_kernel<16><<<blocks_for(slots, k_block / 16), k_block, 0, stream>>>(
          x_v, nw_v, slots, fd_heads, head_vecs, h_lanes, inv_head_dim, eps, neg_2_log2_theta_over_d, pos0, pos_t,
          pos_h, pos_w, h_lim, w_lim);
    } else {
      qk_norm_rope_neox_vec8_kernel<32><<<blocks_for(slots, k_block / 32), k_block, 0, stream>>>(
          x_v, nw_v, slots, fd_heads, head_vecs, h_lanes, inv_head_dim, eps, neg_2_log2_theta_over_d, pos0, pos_t,
          pos_h, pos_w, h_lim, w_lim);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  qk_norm_rope_neox_kernel<<<static_cast<unsigned>(slots), k_block, 0, stream>>>(
      x, norm_w, heads, head_dim, rotary_dim, eps, neg_2_log2_theta_over_d, pos0, pos_t, pos_h, pos_w, h_lim, w_lim);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::qwen35::ops
