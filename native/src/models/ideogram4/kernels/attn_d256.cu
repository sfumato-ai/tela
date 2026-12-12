#include "models/ideogram4/kernels/attn_d256.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"

#include <cstddef>
#include <cstdint>

namespace tela::models::ideogram4::kernels {
namespace {

using namespace tela::attn::ptx;

constexpr int k_d = 256;
constexpr int k_half_d = 128;
constexpr int k_warps = 4;
constexpr int k_threads = k_warps * 32;
constexpr int k_br = k_warps * 16;
constexpr int k_bc = 32;
constexpr int k_d_chunks = k_d / 8;
constexpr int k_row_bytes = k_d * 2;
constexpr int k_kv_bytes = k_bc * k_row_bytes;
constexpr int k_f16_smem_bytes = 3 * k_kv_bytes;
constexpr float k_scale_log2 = k_attn_d256_scale_log2;
constexpr float k_mask_neg_f16 = -65000.0f;

static_assert(k_kv_bytes == 16384);
static_assert(k_f16_smem_bytes == 49152);

__device__ __forceinline__ void store_f16x4(std::uint16_t* dst, float a, float b, float c, float d) {
  *reinterpret_cast<uint2*>(dst) = make_uint2(pack_f16(a, b), pack_f16(c, d));
}

__global__ void __launch_bounds__(128, 4)
    qk_norm_rope_d256_to_f16_kernel(const __nv_bfloat16* qkv_in, __half* qkv_out,
                                    const __nv_bfloat16* __restrict__ norm_q_w,
                                    const __nv_bfloat16* __restrict__ norm_k_w, const float* __restrict__ cos_tbl,
                                    const float* __restrict__ sin_tbl, int tokens, int heads, float eps) {
  const int warp_global = (int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x)) >> 5;
  const int total_warps = tokens * heads * 3;
  if (warp_global >= total_warps) return;

  const int lane = int(threadIdx.x) & 31;
  const int th = warp_global / 3;
  const int qkv_id = warp_global - th * 3;
  const int tok = th / heads;
  const int head = th - tok * heads;

  const std::size_t row_off = (std::size_t(tok) * 3 * heads + std::size_t(qkv_id) * heads + head) * k_d;
  const __nv_bfloat16* const src = qkv_in + row_off;
  __half* const dst = qkv_out + row_off;

  const int j = lane * 4;
  const uint2 raw0 = *reinterpret_cast<const uint2*>(src + j);
  const uint2 raw1 = *reinterpret_cast<const uint2*>(src + k_half_d + j);
  const auto* p0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
  const auto* p1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
  const float2 a0 = __bfloat1622float2(p0[0]);
  const float2 a1 = __bfloat1622float2(p0[1]);
  const float2 b0 = __bfloat1622float2(p1[0]);
  const float2 b1 = __bfloat1622float2(p1[1]);

  if (qkv_id == 2) {
    store_f16x4(reinterpret_cast<std::uint16_t*>(dst + j), a0.x, a0.y, a1.x, a1.y);
    store_f16x4(reinterpret_cast<std::uint16_t*>(dst + k_half_d + j), b0.x, b0.y, b1.x, b1.y);
    return;
  }

  float ss = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a1.x, a1.x, fmaf(a1.y, a1.y,
             fmaf(b0.x, b0.x, fmaf(b0.y, b0.y, fmaf(b1.x, b1.x, b1.y * b1.y)))))));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float inv = rsqrtf(ss * (1.0f / float(k_d)) + eps) * (qkv_id == 0 ? k_scale_log2 : 1.0f);

  const __nv_bfloat16* const nw = qkv_id == 0 ? norm_q_w : norm_k_w;
  const uint2 wn0 = *reinterpret_cast<const uint2*>(nw + j);
  const uint2 wn1 = *reinterpret_cast<const uint2*>(nw + k_half_d + j);
  const auto* wp0 = reinterpret_cast<const __nv_bfloat162*>(&wn0);
  const auto* wp1 = reinterpret_cast<const __nv_bfloat162*>(&wn1);
  const float2 w0 = __bfloat1622float2(wp0[0]);
  const float2 w1 = __bfloat1622float2(wp0[1]);
  const float2 w2 = __bfloat1622float2(wp1[0]);
  const float2 w3 = __bfloat1622float2(wp1[1]);

  const float x0 = a0.x * inv * w0.x, x1 = a0.y * inv * w0.y;
  const float x2 = a1.x * inv * w1.x, x3 = a1.y * inv * w1.y;
  const float y0 = b0.x * inv * w2.x, y1 = b0.y * inv * w2.y;
  const float y2 = b1.x * inv * w3.x, y3 = b1.y * inv * w3.y;

  const std::size_t rope_off = std::size_t(tok) * k_half_d + j;
  const float4 cs = *reinterpret_cast<const float4*>(cos_tbl + rope_off);
  const float4 sn = *reinterpret_cast<const float4*>(sin_tbl + rope_off);

  store_f16x4(reinterpret_cast<std::uint16_t*>(dst + j), fmaf(x0, cs.x, -y0 * sn.x), fmaf(x1, cs.y, -y1 * sn.y),
              fmaf(x2, cs.z, -y2 * sn.z), fmaf(x3, cs.w, -y3 * sn.w));
  store_f16x4(reinterpret_cast<std::uint16_t*>(dst + k_half_d + j), fmaf(y0, cs.x, x0 * sn.x),
              fmaf(y1, cs.y, x1 * sn.y), fmaf(y2, cs.z, x2 * sn.z), fmaf(y3, cs.w, x3 * sn.w));
}

// Q stays in registers qa[16][4] (64 regs) and O in o16[32][2] (64 regs) so SMEM only holds the 3-slot 48KB K/V ring
// (2 CTAs/SM = 8 warps/SM with independent barriers on sm_86/sm_89, 0 spills across sm_86/89/120).
__global__ void __launch_bounds__(k_threads, 2)
    attn_d256_f16_kernel(const __half* __restrict__ qkv, __nv_bfloat16* __restrict__ out, int tokens, int heads) {
  extern __shared__ __align__(128) std::byte smem[];

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = int(blockIdx.x) * k_br;
  const int h = int(blockIdx.y);
  const int stride_th = 3 * heads;

  const std::uint32_t s_base = to_smem(smem);
  auto kv_slot = [&](int idx) -> std::uint32_t { return s_base + std::uint32_t(idx) * k_kv_bytes; };

#pragma unroll
  for (int u = 0; u < (k_br * k_d_chunks) / k_threads; ++u) {
    const int id = tid + u * k_threads;
    const int row = id >> 5;
    const int c = id & 31;
    const int q_tok = (r0 + row) < tokens ? (r0 + row) : (tokens - 1);
    const __half* src = qkv + (std::size_t(q_tok) * stride_th + h) * k_d + c * 8;
    cp_async16_z(s_base + swizzle_xor8(row, c, k_row_bytes), src, 16);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const int q_lane_row = warp * 16 + (lane & 15);
  const int q_lane_c = lane >> 4;
  std::uint32_t qa[16][4];
#pragma unroll
  for (int kk = 0; kk < 16; ++kk) {
    ldsm4(qa[kk], s_base + swizzle_xor8(q_lane_row, kk * 2 + q_lane_c, k_row_bytes));
  }
  __syncthreads();

  auto stage_kv_f16 = [&](int slot_idx, int head_off, int j0) {
    const std::uint32_t dst_base = kv_slot(slot_idx);
#pragma unroll
    for (int u = 0; u < (k_bc * k_d_chunks) / k_threads; ++u) {
      const int id = tid + u * k_threads;
      const int row = id >> 5;
      const int c = id & 31;
      const int j = j0 + row;
      const int bytes = (j < tokens) ? 16 : 0;
      const int jc = (j < tokens) ? j : (tokens - 1);
      const __half* src = qkv + (std::size_t(jc) * stride_th + head_off) * k_d + c * 8;
      cp_async16_z(dst_base + swizzle_xor8(row, c, k_row_bytes), src, bytes);
    }
    cp_commit();
  };

  const int n_tiles = (tokens + k_bc - 1) / k_bc;
  stage_kv_f16(0, heads + h, 0);
  stage_kv_f16(1, 2 * heads + h, 0);

  std::uint32_t o16[k_d / 8][2];
#pragma unroll
  for (int dt = 0; dt < k_d / 8; ++dt) o16[dt][0] = o16[dt][1] = 0u;
  float m[2] = {-3e38f, -3e38f};
  float l[2] = {0.0f, 0.0f};

  const int k_lane_row = ((lane >> 4) << 3) + (lane & 7);
  const int k_lane_c = (lane >> 3) & 1;
  const int v_lane_row = (((lane >> 3) & 1) << 3) + (lane & 7);
  const int v_lane_c = lane >> 4;

  int k_idx = 0, v_idx = 1, next_idx = 2;
#pragma unroll 1
  for (int tile = 0; tile < n_tiles; ++tile) {
    const int j0 = tile * k_bc;
    const bool has_next = (tile + 1 < n_tiles);
    cp_wait<1>();
    __syncthreads();

    const std::uint32_t k_base = kv_slot(k_idx);
    std::uint32_t s16[4][2];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) s16[nt][0] = s16[nt][1] = 0u;

    std::uint32_t kb[2][4];
    ldsm4(kb[0], k_base + swizzle_xor8(k_lane_row, k_lane_c, k_row_bytes));
#pragma unroll
    for (int kk = 0; kk < 16; ++kk) {
      ldsm4(kb[1], k_base + swizzle_xor8(16 + k_lane_row, kk * 2 + k_lane_c, k_row_bytes));
      mma_f16_f16(s16[0], qa[kk], kb[0][0], kb[0][1]);
      mma_f16_f16(s16[1], qa[kk], kb[0][2], kb[0][3]);
      if (kk + 1 < 16) {
        ldsm4(kb[0], k_base + swizzle_xor8(k_lane_row, (kk + 1) * 2 + k_lane_c, k_row_bytes));
      }
      mma_f16_f16(s16[2], qa[kk], kb[1][0], kb[1][1]);
      mma_f16_f16(s16[3], qa[kk], kb[1][2], kb[1][3]);
    }

    if (has_next) stage_kv_f16(next_idx, heads + h, j0 + k_bc);

    if (j0 + k_bc > tokens) {
      const __half hneg = __float2half_rn(k_mask_neg_f16);
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int k0 = j0 + nt * 8 + t4 * 2;
        if (k0 >= tokens) {
          const __half2 h2 = __halves2half2(hneg, hneg);
          s16[nt][0] = s16[nt][1] = *reinterpret_cast<const std::uint32_t*>(&h2);
        } else if (k0 + 1 >= tokens) {
          __half2 r0h = *reinterpret_cast<const __half2*>(&s16[nt][0]);
          __half2 r1h = *reinterpret_cast<const __half2*>(&s16[nt][1]);
          r0h = __halves2half2(__low2half(r0h), hneg);
          r1h = __halves2half2(__low2half(r1h), hneg);
          s16[nt][0] = *reinterpret_cast<const std::uint32_t*>(&r0h);
          s16[nt][1] = *reinterpret_cast<const std::uint32_t*>(&r1h);
        }
      }
    }

    const __half2 hm0 = __hmax2(__hmax2(*reinterpret_cast<const __half2*>(&s16[0][0]),
                                        *reinterpret_cast<const __half2*>(&s16[1][0])),
                                __hmax2(*reinterpret_cast<const __half2*>(&s16[2][0]),
                                        *reinterpret_cast<const __half2*>(&s16[3][0])));
    const __half2 hm1 = __hmax2(__hmax2(*reinterpret_cast<const __half2*>(&s16[0][1]),
                                        *reinterpret_cast<const __half2*>(&s16[1][1])),
                                __hmax2(*reinterpret_cast<const __half2*>(&s16[2][1]),
                                        *reinterpret_cast<const __half2*>(&s16[3][1])));
    const float2 fm0 = __half22float2(hm0);
    const float2 fm1 = __half22float2(hm1);
    float top[2] = {fmaxf(fm0.x, fm0.y), fmaxf(fm1.x, fm1.y)};
    bool up[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
      top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2));
      up[r] = top[r] > m[r];
    }
    unsigned over = (l[0] > 64.0f ? 1u : 0u) | (l[1] > 64.0f ? 2u : 0u);
    over |= __shfl_xor_sync(0xffffffffu, over, 1);
    over |= __shfl_xor_sync(0xffffffffu, over, 2);
    const bool over0 = (over & 1u) != 0u, over1 = (over & 2u) != 0u;
    if (__any_sync(0xffffffffu, up[0] || up[1] || over0 || over1)) {
      const float target0 = fmaxf(top[0], over0 ? m[0] + 2.0f : m[0]);
      const float target1 = fmaxf(top[1], over1 ? m[1] + 2.0f : m[1]);
      const float a0 = (target0 > m[0]) ? ex2(m[0] - target0) : 1.0f;
      const float a1 = (target1 > m[1]) ? ex2(m[1] - target1) : 1.0f;
      m[0] = target0;
      m[1] = target1;
      l[0] *= a0;
      l[1] *= a1;
      const __half2 h0 = __float2half2_rn(a0), h1 = __float2half2_rn(a1);
#pragma unroll
      for (int dt = 0; dt < k_d / 8; ++dt) {
        *reinterpret_cast<__half2*>(&o16[dt][0]) = __hmul2(*reinterpret_cast<__half2*>(&o16[dt][0]), h0);
        *reinterpret_cast<__half2*>(&o16[dt][1]) = __hmul2(*reinterpret_cast<__half2*>(&o16[dt][1]), h1);
      }
    }

    const float ref0 = -m[0], ref1 = -m[1];
    std::uint32_t pa[2][4];
    {
      const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&s16[0][0]));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&s16[0][1]));
      const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&s16[1][0]));
      const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&s16[1][1]));
      const float p00 = ex2(f00.x + ref0), p01 = ex2(f00.y + ref0);
      const float p02 = ex2(f01.x + ref1), p03 = ex2(f01.y + ref1);
      const float p10 = ex2(f10.x + ref0), p11 = ex2(f10.y + ref0);
      const float p12 = ex2(f11.x + ref1), p13 = ex2(f11.y + ref1);
      l[0] += (p00 + p01) + (p10 + p11);
      l[1] += (p02 + p03) + (p12 + p13);
      pa[0][0] = pack_f16(p00, p01);
      pa[0][1] = pack_f16(p02, p03);
      pa[0][2] = pack_f16(p10, p11);
      pa[0][3] = pack_f16(p12, p13);
    }

    if (has_next) cp_wait<1>();
    else cp_wait<0>();
    __syncthreads();
    if (has_next) stage_kv_f16(k_idx, 2 * heads + h, j0 + k_bc);

    const std::uint32_t v_base = kv_slot(v_idx);
    std::uint32_t vb[2][4];
    ldsm4_t(vb[0], v_base + swizzle_xor8(v_lane_row, v_lane_c, k_row_bytes));
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
      const int cur = dp & 1;
      const int nxt = cur ^ 1;
      if (dp + 1 < 16) {
        ldsm4_t(vb[nxt], v_base + swizzle_xor8(v_lane_row, (dp + 1) * 2 + v_lane_c, k_row_bytes));
      } else {
        ldsm4_t(vb[nxt], v_base + swizzle_xor8(16 + v_lane_row, v_lane_c, k_row_bytes));
      }
      mma_f16_f16(o16[2 * dp], pa[0], vb[cur][0], vb[cur][1]);
      mma_f16_f16(o16[2 * dp + 1], pa[0], vb[cur][2], vb[cur][3]);
      if (dp == 2) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&s16[2][0]));
        const float p0 = ex2(f.x + ref0), p1 = ex2(f.y + ref0);
        l[0] += p0 + p1;
        pa[1][0] = pack_f16(p0, p1);
      } else if (dp == 5) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&s16[2][1]));
        const float p0 = ex2(f.x + ref1), p1 = ex2(f.y + ref1);
        l[1] += p0 + p1;
        pa[1][1] = pack_f16(p0, p1);
      } else if (dp == 8) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&s16[3][0]));
        const float p0 = ex2(f.x + ref0), p1 = ex2(f.y + ref0);
        l[0] += p0 + p1;
        pa[1][2] = pack_f16(p0, p1);
      } else if (dp == 11) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&s16[3][1]));
        const float p0 = ex2(f.x + ref1), p1 = ex2(f.y + ref1);
        l[1] += p0 + p1;
        pa[1][3] = pack_f16(p0, p1);
      }
    }
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
      const int cur = dp & 1;
      const int nxt = cur ^ 1;
      if (dp + 1 < 16) {
        ldsm4_t(vb[nxt], v_base + swizzle_xor8(16 + v_lane_row, (dp + 1) * 2 + v_lane_c, k_row_bytes));
      }
      mma_f16_f16(o16[2 * dp], pa[1], vb[cur][0], vb[cur][1]);
      mma_f16_f16(o16[2 * dp + 1], pa[1], vb[cur][2], vb[cur][3]);
    }
    __syncthreads();

    const int old_k = k_idx;
    k_idx = next_idx;
    next_idx = v_idx;
    v_idx = old_k;
  }

  float inv_l[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
    inv_l[r] = 1.0f / fmaxf(l[r], 1e-30f);
  }

  auto* const s_out_w = reinterpret_cast<float*>(smem) + warp * 8 * k_d;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int dt = 0; dt < k_d / 8; ++dt) {
      const float2 p = __half22float2(*reinterpret_cast<const __half2*>(&o16[dt][r]));
      s_out_w[gid * k_d + dt * 8 + t4 * 2 + 0] = p.x;
      s_out_w[gid * k_d + dt * 8 + t4 * 2 + 1] = p.y;
    }
    __syncwarp();
    for (int rr = 0; rr < 8; ++rr) {
      const int row_idx = r0 + warp * 16 + r * 8 + rr;
      if (row_idx >= tokens) break;
      const float inv = __shfl_sync(0xffffffffu, inv_l[r], rr * 4);
      const float4 f0 = *reinterpret_cast<const float4*>(s_out_w + rr * k_d + 4 * lane);
      const float4 f1 = *reinterpret_cast<const float4*>(s_out_w + rr * k_d + 128 + 4 * lane);
      auto* const dst = reinterpret_cast<std::uint16_t*>(out + (std::size_t(row_idx) * heads + h) * k_d);
      tela::kernels::store_bf16x4(dst + 4 * lane, f0.x * inv, f0.y * inv, f0.z * inv, f0.w * inv);
      tela::kernels::store_bf16x4(dst + 128 + 4 * lane, f1.x * inv, f1.y * inv, f1.z * inv, f1.w * inv);
    }
    __syncwarp();
  }
}

}

void qk_norm_rope_d256_to_f16(const __nv_bfloat16* qkv_bf16, __half* qkv_f16, const __nv_bfloat16* norm_q_w,
                              const __nv_bfloat16* norm_k_w, const float* cos_tbl, const float* sin_tbl, int tokens,
                              int heads, float eps, cudaStream_t stream) {
  TELA_CHECK(qkv_bf16 && qkv_f16 && norm_q_w && norm_k_w && cos_tbl && sin_tbl,
             "ideogram4::qk_norm_rope_d256_to_f16: null pointer");
  TELA_CHECK(tokens > 0 && heads > 0, "ideogram4::qk_norm_rope_d256_to_f16: non-positive dims");
  TELA_CHECK(tela::kernels::is_aligned16(qkv_bf16) && tela::kernels::is_aligned16(qkv_f16) &&
                 tela::kernels::is_aligned16(norm_q_w) && tela::kernels::is_aligned16(norm_k_w) &&
                 tela::kernels::is_aligned16(cos_tbl) && tela::kernels::is_aligned16(sin_tbl),
             "ideogram4::qk_norm_rope_d256_to_f16: 16-byte alignment required");
  const std::size_t qkv_bytes = std::size_t(tokens) * 3 * heads * k_d * sizeof(__nv_bfloat16);
  const bool same_buf = (static_cast<const void*>(qkv_bf16) == static_cast<const void*>(qkv_f16));
  TELA_CHECK(same_buf || !overlaps(qkv_f16, qkv_bytes, qkv_bf16, qkv_bytes),
             "ideogram4::qk_norm_rope_d256_to_f16: partial buffer overlap");
  const int total_warps = tokens * heads * 3;
  const unsigned grid = blocks_for(static_cast<std::size_t>(total_warps), 4);
  qk_norm_rope_d256_to_f16_kernel<<<grid, 128, 0, stream>>>(qkv_bf16, qkv_f16, norm_q_w, norm_k_w, cos_tbl, sin_tbl,
                                                            tokens, heads, eps);
  CUDA_CHECK(cudaGetLastError());
}

void attn_d256(const __half* qkv_f16, __nv_bfloat16* out, int tokens, int heads, cudaStream_t stream) {
  TELA_CHECK(qkv_f16 && out, "ideogram4::attn_d256(f16): null pointer");
  TELA_CHECK(tokens > 0 && heads > 0, "ideogram4::attn_d256(f16): non-positive dims");
  TELA_CHECK(tela::kernels::is_aligned16(qkv_f16) && tela::kernels::is_aligned16(out),
             "ideogram4::attn_d256(f16): 16-byte alignment required");
  const std::size_t qkv_bytes = std::size_t(tokens) * 3 * heads * k_d * sizeof(__half);
  const std::size_t out_bytes = std::size_t(tokens) * heads * k_d * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(out, out_bytes, qkv_f16, qkv_bytes), "ideogram4::attn_d256(f16): out overlaps qkv");

  configure_smem<attn_d256_f16_kernel, true>(k_f16_smem_bytes);
  const dim3 grid(blocks_for(static_cast<std::size_t>(tokens), k_br), static_cast<unsigned>(heads));
  attn_d256_f16_kernel<<<grid, k_threads, k_f16_smem_bytes, stream>>>(qkv_f16, out, tokens, heads);
  CUDA_CHECK(cudaGetLastError());
}

}
