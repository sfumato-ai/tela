#include "models/text/layer.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/text/config.h"

#include <stdexcept>

namespace h3::text_encoder {

namespace {

constexpr int block_threads = 256;

template <Scatter Op>
__global__ void scatter_rows(float* h, const __nv_bfloat16* features, const std::int32_t* rows) {
  const int i = blockIdx.x;
  const int row = rows[i];
  if (row < 0) return;
  auto* dst = reinterpret_cast<float2*>(h + std::size_t(row) * hidden);
  const auto* src = reinterpret_cast<const __nv_bfloat162*>(features + std::size_t(i) * hidden);
  for (int c = threadIdx.x; c < hidden / 2; c += blockDim.x) {
    const float2 b = __bfloat1622float2(src[c]);
    if constexpr (Op == Scatter::copy) {
      dst[c] = b;
    } else {
      float2 a = dst[c];
      dst[c] = make_float2(a.x + b.x, a.y + b.y);
    }
  }
}

__global__ void __launch_bounds__(block_threads)
    rms_norm_kernel(const float* x, const __nv_bfloat16* weight, float eps, __nv_bfloat16* out) {
  constexpr int vecs = hidden / 4;
  constexpr int per_thread = vecs / block_threads;
  __shared__ float smem[block_threads / 32];

  const auto* row_in = reinterpret_cast<const float4*>(x + std::size_t(blockIdx.x) * hidden);
  auto* row_out = reinterpret_cast<uint2*>(out + std::size_t(blockIdx.x) * hidden);
  const auto* w4 = reinterpret_cast<const uint2*>(weight);

  float4 vals[per_thread];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < per_thread; ++i) {
    const int idx = threadIdx.x + i * block_threads;
    const float4 v = row_in[idx];
    vals[i] = v;
    ss = fmaf(v.x, v.x, ss);
    ss = fmaf(v.y, v.y, ss);
    ss = fmaf(v.z, v.z, ss);
    ss = fmaf(v.w, v.w, ss);
  }
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float s = (threadIdx.x < (block_threads >> 5)) ? smem[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (threadIdx.x == 0) smem[0] = rsqrtf(s * (1.0f / float(hidden)) + eps);
  }
  __syncthreads();
  const float inv = smem[0];

#pragma unroll
  for (int i = 0; i < per_thread; ++i) {
    const int idx = threadIdx.x + i * block_threads;
    const uint2 wu = w4[idx];
    const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
    const float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
    uint2 packed;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&packed);
    op[0] = __floats2bfloat162_rn(vals[i].x * inv * w0.x, vals[i].y * inv * w0.y);
    op[1] = __floats2bfloat162_rn(vals[i].z * inv * w1.x, vals[i].w * inv * w1.y);
    row_out[idx] = packed;
  }
}

__global__ void add_residual_kernel(float* h, const __nv_bfloat16* delta, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= vecs) return;
  auto* hp = reinterpret_cast<float4*>(h);
  const auto* dp = reinterpret_cast<const uint2*>(delta);
  float4 a = hp[i];
  const uint2 du = dp[i];
  const auto* b = reinterpret_cast<const __nv_bfloat162*>(&du);
  const float2 d0 = __bfloat1622float2(b[0]), d1 = __bfloat1622float2(b[1]);
  a.x += d0.x;
  a.y += d0.y;
  a.z += d1.x;
  a.w += d1.y;
  hp[i] = a;
}

__global__ void to_bf16_kernel(const float* h, __nv_bfloat16* out, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= vecs) return;
  const float4 a = reinterpret_cast<const float4*>(h)[i];
  uint2 packed;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&packed);
  op[0] = __floats2bfloat162_rn(a.x, a.y);
  op[1] = __floats2bfloat162_rn(a.z, a.w);
  reinterpret_cast<uint2*>(out)[i] = packed;
}

__global__ void __launch_bounds__(block_threads)
    unpack_w4g32_kernel(const std::uint32_t* __restrict__ codes, const std::uint16_t* __restrict__ params,
                        std::size_t chunks, uint2* __restrict__ out) {
  const std::size_t tid = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (tid >= chunks) return;
  const std::uint32_t packed = codes[tid];
  const std::uint16_t prm = params[tid >> 2];
  const float lo = float(static_cast<std::int8_t>(prm & 0xFFu));
  const float step = float(prm >> 8) * (1.0f / 15.0f);

  auto deq = [&](int shift) -> std::uint32_t {
    const float q = float((packed >> shift) & 0xFu);
    int v = __float2int_rn(fmaf(q, step, lo));
    v = max(-127, min(127, v));
    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(v)));
  };
  const std::uint32_t w0 = deq(0) | (deq(4) << 8) | (deq(8) << 16) | (deq(12) << 24);
  const std::uint32_t w1 = deq(16) | (deq(20) << 8) | (deq(24) << 16) | (deq(28) << 24);
  out[tid] = make_uint2(w0, w1);
}

__global__ void __launch_bounds__(block_threads)
    unpack_nvfp4_kernel(const uint2* __restrict__ codes, const std::uint8_t* __restrict__ block_scale,
                        const float* __restrict__ scale_2, int num_blocks, int n_col_blocks,
                        std::size_t total_blocks, uint4* __restrict__ out) {
  const std::size_t tid = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (tid >= total_blocks) return;

  const int row = int(tid / num_blocks);
  const int blk = int(tid - std::size_t(row) * num_blocks);
  const int rb = row >> 7;
  const int r_sub = (row >> 5) & 3;
  const int r_32 = row & 31;
  const int cb = blk >> 2;
  const int c_4 = blk & 3;
  // cuBLAS 128x4 blocked scale layout (comfy_kitchen from_blocked).
  const std::size_t s_idx = (std::size_t(rb) * n_col_blocks + cb) * 512 + r_32 * 16 + r_sub * 4 + c_4;

  const float scale = linear::nvfp4::decode_e4m3(block_scale[s_idx]) * (*scale_2);
  const uint2 raw = codes[tid];

  // Qwen3-VL NVFP4-AWQ packs high nibble before low nibble inside each byte.
  auto unpack4 = [scale](std::uint32_t word) -> uint4 {
    using linear::nvfp4::decode_e2m1;
    uint4 packed;
    auto* p = reinterpret_cast<__nv_bfloat162*>(&packed);
    p[0] = __floats2bfloat162_rn(decode_e2m1(static_cast<std::uint8_t>(word >> 4)) * scale,
                                 decode_e2m1(static_cast<std::uint8_t>(word)) * scale);
    p[1] = __floats2bfloat162_rn(decode_e2m1(static_cast<std::uint8_t>(word >> 12)) * scale,
                                 decode_e2m1(static_cast<std::uint8_t>(word >> 8)) * scale);
    p[2] = __floats2bfloat162_rn(decode_e2m1(static_cast<std::uint8_t>(word >> 20)) * scale,
                                 decode_e2m1(static_cast<std::uint8_t>(word >> 16)) * scale);
    p[3] = __floats2bfloat162_rn(decode_e2m1(static_cast<std::uint8_t>(word >> 28)) * scale,
                                 decode_e2m1(static_cast<std::uint8_t>(word >> 24)) * scale);
    return packed;
  };

  out[2 * tid] = unpack4(raw.x);
  out[2 * tid + 1] = unpack4(raw.y);
}

__global__ void __launch_bounds__(block_threads)
    scale_rows_bf16_kernel(uint2* __restrict__ x, const uint2* __restrict__ scale, int vecs_per_row,
                           std::size_t total_vecs) {
  const std::size_t tid = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (tid >= total_vecs) return;
  const int c = int(tid % vecs_per_row);
  const uint2 xv = x[tid];
  const uint2 sv = scale[c];
  const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const auto* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
  const float2 x0 = __bfloat1622float2(xp[0]), x1 = __bfloat1622float2(xp[1]);
  const float2 s0 = __bfloat1622float2(sp[0]), s1 = __bfloat1622float2(sp[1]);
  uint2 packed;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&packed);
  op[0] = __floats2bfloat162_rn(x0.x * s0.x, x0.y * s0.y);
  op[1] = __floats2bfloat162_rn(x1.x * s1.x, x1.y * s1.y);
  x[tid] = packed;
}

__global__ void __launch_bounds__(block_threads)
    swiglu_bf16_kernel(uint2* __restrict__ gate, const uint2* __restrict__ up,
                       const uint2* __restrict__ pre_quant_scale, int vecs_per_row, std::size_t total_vecs) {
  const std::size_t tid = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (tid >= total_vecs) return;
  const uint2 gv = gate[tid];
  const uint2 uv = up[tid];
  const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
  const auto* up_p = reinterpret_cast<const __nv_bfloat162*>(&uv);
  const float2 g0 = __bfloat1622float2(gp[0]), g1 = __bfloat1622float2(gp[1]);
  const float2 u0 = __bfloat1622float2(up_p[0]), u1 = __bfloat1622float2(up_p[1]);
  auto silu_mul = [](float g, float u) -> float { return (g / (1.0f + expf(-g))) * u; };
  float a0 = silu_mul(g0.x, u0.x), a1 = silu_mul(g0.y, u0.y);
  float a2 = silu_mul(g1.x, u1.x), a3 = silu_mul(g1.y, u1.y);
  if (pre_quant_scale) {
    const int c = int(tid % vecs_per_row);
    const uint2 sv = pre_quant_scale[c];
    const auto* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
    const float2 s0 = __bfloat1622float2(sp[0]), s1 = __bfloat1622float2(sp[1]);
    a0 = __bfloat162float(__float2bfloat16_rn(a0)) * s0.x;
    a1 = __bfloat162float(__float2bfloat16_rn(a1)) * s0.y;
    a2 = __bfloat162float(__float2bfloat16_rn(a2)) * s1.x;
    a3 = __bfloat162float(__float2bfloat16_rn(a3)) * s1.y;
  }
  uint2 packed;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&packed);
  op[0] = __floats2bfloat162_rn(a0, a1);
  op[1] = __floats2bfloat162_rn(a2, a3);
  gate[tid] = packed;
}

__global__ void __launch_bounds__(head_dim)
    reduce_prompt_attn_kernel(const __nv_bfloat16* __restrict__ clip_qkv, const __nv_bfloat16* __restrict__ prefix_k,
                              int cached_rows, int prompt_begin, int q_stride, int q_samples,
                              float* __restrict__ out_attn) {
  const int q_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  const int q_row = prompt_begin + q_idx * q_stride;
  const int kv_h = h / (q_heads / kv_heads);
  const int max_k = cached_rows + q_row;

  const float scale = rsqrtf(float(head_dim));
  const float qv = __bfloat162float(clip_qkv[std::size_t(q_row) * qkv_rows + h * head_dim + d]) * scale;
  const __nv_bfloat16* pk_head = prefix_k + std::size_t(kv_h) * cached_rows * head_dim;
  const __nv_bfloat16* ck_base = clip_qkv + (q_heads + kv_h) * head_dim;

  __shared__ float warp_sum[4];
  auto dot_key = [&](int k) -> float {
    const float kv = (k < cached_rows)
                         ? __bfloat162float(pk_head[std::size_t(k) * head_dim + d])
                         : __bfloat162float(ck_base[std::size_t(k - cached_rows) * qkv_rows + d]);
    float s = qv * kv;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if ((d & 31) == 0) warp_sum[d >> 5] = s;
    __syncthreads();
    float tot = 0.0f;
    if (d < 4) tot = warp_sum[d];
    if (d < 32) {
      tot += __shfl_xor_sync(0xffffffffu, tot, 2);
      tot += __shfl_xor_sync(0xffffffffu, tot, 1);
      if (d == 0) warp_sum[0] = tot;
    }
    __syncthreads();
    return warp_sum[0];
  };

  float m = -1e30f, l = 0.0f;
  for (int k = 0; k <= max_k; ++k) {
    const float s = dot_key(k);
    const float m_new = fmaxf(m, s);
    l = l * expf(m - m_new) + expf(s - m_new);
    m = m_new;
  }
  const float inv_norm = (l > 0.0f) ? (1.0f / (l * float(q_samples * q_heads))) : 0.0f;
  for (int k = 0; k <= max_k; ++k) {
    const float s = dot_key(k);
    if (d == 0) atomicAdd(&out_attn[k], expf(s - m) * inv_norm);
  }
}

}

void scatter(Scatter op, float* h, const __nv_bfloat16* features, const std::int32_t* rows, int count,
             cudaStream_t stream) {
  if (count == 0) return;
  if (op == Scatter::copy) scatter_rows<Scatter::copy><<<count, block_threads, 0, stream>>>(h, features, rows);
  else scatter_rows<Scatter::add><<<count, block_threads, 0, stream>>>(h, features, rows);
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_bf16(const float* h, const __nv_bfloat16* weight, int rows, float eps, __nv_bfloat16* out,
                   cudaStream_t stream) {
  if (rows == 0) return;
  rms_norm_kernel<<<rows, block_threads, 0, stream>>>(h, weight, eps, out);
  CUDA_CHECK(cudaGetLastError());
}

void add_residual(float* h, const __nv_bfloat16* delta, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t vecs = count / 4;
  add_residual_kernel<<<blocks_for(vecs, block_threads), block_threads, 0, stream>>>(h, delta, vecs);
  CUDA_CHECK(cudaGetLastError());
}

void to_bf16(const float* h, __nv_bfloat16* out, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t vecs = count / 4;
  to_bf16_kernel<<<blocks_for(vecs, block_threads), block_threads, 0, stream>>>(h, out, vecs);
  CUDA_CHECK(cudaGetLastError());
}

void unpack_w4_to_i8(const std::uint8_t* codes, const std::uint16_t* params, int rows, int cols, std::int8_t* out,
                     cudaStream_t stream) {
  const std::size_t chunks = std::size_t(rows) * cols / 8;
  if (chunks == 0) return;
  unpack_w4g32_kernel<<<blocks_for(chunks, block_threads), block_threads, 0, stream>>>(
      reinterpret_cast<const std::uint32_t*>(codes), params, chunks, reinterpret_cast<uint2*>(out));
  CUDA_CHECK(cudaGetLastError());
}

void unpack_nvfp4_to_bf16(const std::uint8_t* codes, const std::uint8_t* block_scale, const float* scale_2,
                          int rows, int cols, __nv_bfloat16* out, cudaStream_t stream) {
  if (rows < 0 || cols < 0 || cols % nvfp4_group != 0)
    throw std::invalid_argument("unpack_nvfp4_to_bf16: invalid rows or cols");
  const int num_blocks = cols / nvfp4_group;
  const std::size_t total_blocks = std::size_t(rows) * num_blocks;
  if (total_blocks == 0) return;
  if (!codes || !block_scale || !scale_2 || !out)
    throw std::invalid_argument("unpack_nvfp4_to_bf16: null pointer");
  const int n_col_blocks = (num_blocks + 3) / 4;
  unpack_nvfp4_kernel<<<blocks_for(total_blocks, block_threads), block_threads, 0, stream>>>(
      reinterpret_cast<const uint2*>(codes), block_scale, scale_2, num_blocks, n_col_blocks, total_blocks,
      reinterpret_cast<uint4*>(out));
  CUDA_CHECK(cudaGetLastError());
}

void scale_rows_bf16(__nv_bfloat16* x, const __nv_bfloat16* scale, int rows, int cols, cudaStream_t stream) {
  if (rows < 0 || cols < 0 || (cols & 3) != 0)
    throw std::invalid_argument("scale_rows_bf16: invalid rows or cols");
  const int vecs_per_row = cols / 4;
  const std::size_t total_vecs = std::size_t(rows) * vecs_per_row;
  if (total_vecs == 0 || !scale) return;
  if (!x) throw std::invalid_argument("scale_rows_bf16: null x");
  scale_rows_bf16_kernel<<<blocks_for(total_vecs, block_threads), block_threads, 0, stream>>>(
      reinterpret_cast<uint2*>(x), reinterpret_cast<const uint2*>(scale), vecs_per_row, total_vecs);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_bf16(__nv_bfloat16* gate, const __nv_bfloat16* up, const __nv_bfloat16* pre_quant_scale,
                 int rows, int cols, cudaStream_t stream) {
  if (rows < 0 || cols < 0 || (cols & 3) != 0)
    throw std::invalid_argument("swiglu_bf16: invalid rows or cols");
  const int vecs_per_row = cols / 4;
  const std::size_t total_vecs = std::size_t(rows) * vecs_per_row;
  if (total_vecs == 0) return;
  if (!gate || !up) throw std::invalid_argument("swiglu_bf16: null pointer");
  swiglu_bf16_kernel<<<blocks_for(total_vecs, block_threads), block_threads, 0, stream>>>(
      reinterpret_cast<uint2*>(gate), reinterpret_cast<const uint2*>(up),
      reinterpret_cast<const uint2*>(pre_quant_scale), vecs_per_row, total_vecs);
  CUDA_CHECK(cudaGetLastError());
}

void reduce_prompt_attn(const __nv_bfloat16* clip_qkv, const __nv_bfloat16* prefix_k, int cached_rows, int clip_rows,
                        int prompt_begin, float* out_attn, cudaStream_t stream) {
  const int prompt_len = clip_rows - prompt_begin;
  if (prompt_len <= 0 || !out_attn) return;

  const int q_stride = div_up(prompt_len, 64);
  const int q_samples = (prompt_len + q_stride - 1) / q_stride;
  dim3 grid(q_samples, q_heads);
  reduce_prompt_attn_kernel<<<grid, head_dim, 0, stream>>>(clip_qkv, prefix_k, cached_rows, prompt_begin,
                                                           q_stride, q_samples, out_attn);
  CUDA_CHECK(cudaGetLastError());
}

}
