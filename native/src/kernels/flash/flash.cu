#include "kernels/attn/common/ptx.cuh"
#include "kernels/flash/flash.h"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tela::flash {
namespace {

constexpr int k_tile = 64;
constexpr float log2_e = 1.4426950408889634f;

using namespace tela::attn::ptx;

// D=72 pads to 176 B/row (44 banks = 12 mod 32) for conflict-free 8-row smem strides; D=64/128 use swizzle_xor8 at 0 byte overhead.
template <int D>
constexpr int k_pad = (D == 72) ? 80 : D;

template <int D>
constexpr int k_row_bytes = (D == 72) ? 176 : (k_pad<D> * 2);

template <int D>
__device__ __forceinline__ uint32_t swizzle(int r, int c) {
  if constexpr (D == 72) {
    return uint32_t(r * k_row_bytes<D> + (c << 4));
  } else {
    return swizzle_xor8(r, c, k_row_bytes<D>);
  }
}

template <class T>
struct Traits;

template <>
struct Traits<__nv_bfloat16> {
  using Vec2 = __nv_bfloat162;
  static __device__ __forceinline__ float to_f(const __nv_bfloat16& v) { return __bfloat162float(v); }
  static __device__ __forceinline__ __nv_bfloat16 from_f(float v) { return __float2bfloat16_rn(v); }
  static __device__ __forceinline__ float2 to_f2(Vec2 v) { return __bfloat1622float2(v); }
  static __device__ __forceinline__ Vec2 from_f2(float a, float b) { return __floats2bfloat162_rn(a, b); }
  static __device__ __forceinline__ uint32_t pack2(float a, float b) { return pack_bf16(a, b); }
  static __device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_bf16(d, a, b0, b1);
  }
};

template <>
struct Traits<__half> {
  using Vec2 = __half2;
  static __device__ __forceinline__ float to_f(const __half& v) { return __half2float(v); }
  static __device__ __forceinline__ __half from_f(float v) { return __float2half_rn(v); }
  static __device__ __forceinline__ float2 to_f2(Vec2 v) { return __half22float2(v); }
  static __device__ __forceinline__ Vec2 from_f2(float a, float b) { return __floats2half2_rn(a, b); }
  static __device__ __forceinline__ uint32_t pack2(float a, float b) { return pack_f16(a, b); }
  static __device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma_f16(d, a, b0, b1);
  }
};

template <int D, class T>
__device__ __forceinline__ void copy_head(T* dst, const T* src, int lane, T* dst2 = nullptr) {
  if constexpr (D == 64) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(src)[lane];
    reinterpret_cast<uint32_t*>(dst)[lane] = v;
    if (dst2 != nullptr) reinterpret_cast<uint32_t*>(dst2)[lane] = v;
  } else if constexpr (D == 128) {
    const uint2 v = reinterpret_cast<const uint2*>(src)[lane];
    reinterpret_cast<uint2*>(dst)[lane] = v;
    if (dst2 != nullptr) reinterpret_cast<uint2*>(dst2)[lane] = v;
  } else {
    if (lane < D / 8) {
      const uint4 v = reinterpret_cast<const uint4*>(src)[lane];
      reinterpret_cast<uint4*>(dst)[lane] = v;
      if (dst2 != nullptr) reinterpret_cast<uint4*>(dst2)[lane] = v;
    }
  }
}

template <int D, class T>
__device__ __forceinline__ float rope_elem(const float* frow, const float2* s_rope, int p, int d) {
  if (d < p) {
    const float2 cs = s_rope[d];
    return fmaf(frow[d], cs.x, -(frow[d + p] * cs.y));
  }
  if (d < 2 * p) {
    const float2 cs = s_rope[d - p];
    return fmaf(frow[d - p], cs.y, frow[d] * cs.x);
  }
  return frow[d];
}

template <int D, class T>
__global__ void __launch_bounds__(256) prepare_kernel(Args a) {
  using Tr = Traits<T>;
  using Vec2 = typename Tr::Vec2;
  constexpr int warps = 8;
  __shared__ float fmem[warps][D];
  __shared__ float2 s_rope[D / 2];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = blockIdx.x;
  const int slot = blockIdx.y * warps + warp;
  const int max_rows = max(a.rows, a.kv_rows);
  const int total_heads = a.q_heads + a.kv_heads + (a.kv_out != nullptr ? a.kv_heads : 0);
  const bool has_rope = (a.rope != nullptr && a.rope_pairs > 0);

  if (has_rope) {
    if (r < max_rows && tid < a.rope_pairs) s_rope[tid] = a.rope[std::size_t(r) * a.rope_pairs + tid];
    __syncthreads();
  }
  if (r >= max_rows || slot >= total_heads) return;

  const bool paired_qk = (a.q_heads == a.kv_heads && a.kv_out == nullptr && a.kv_rows == a.rows);
  bool is_q = false;
  int h = 0;
  if (paired_qk) {
    is_q = (slot & 1) == 0;
    h = slot >> 1;
  } else if (slot >= a.q_heads + a.kv_heads) {
    if (r >= a.kv_rows) return;
    h = slot - a.q_heads - a.kv_heads;
    const T* src = reinterpret_cast<const T*>(a.v) + std::size_t(r) * a.kv_row_stride + std::size_t(h) * a.kv_head_stride;
    T* dst = reinterpret_cast<T*>(a.kv_out) + (std::size_t(a.kv_heads + h) * a.kv_rows + r) * D;
    copy_head<D, T>(dst, src, lane);
    return;
  } else {
    is_q = slot < a.q_heads;
    h = is_q ? slot : slot - a.q_heads;
    if (r >= (is_q ? a.rows : a.kv_rows)) return;
  }

  if (is_q && a.norm == Norm::none && !has_rope) return;

  const long long r_stride = is_q ? a.row_stride : a.kv_row_stride;
  const long long h_stride = is_q ? a.head_stride : a.kv_head_stride;
  T* ptr = reinterpret_cast<T*>(is_q ? a.q : a.k) + std::size_t(r) * r_stride + std::size_t(h) * h_stride;
  T* kv_dst = (!is_q && a.kv_out != nullptr) ? (reinterpret_cast<T*>(a.kv_out) + (std::size_t(h) * a.kv_rows + r) * D) : nullptr;

  if (!is_q && a.norm == Norm::none && !has_rope) {
    if (kv_dst != nullptr) copy_head<D, T>(kv_dst, ptr, lane);
    return;
  }

  float ss = 0.f;
  if constexpr (D == 64) {
    const float2 fv = Tr::to_f2(reinterpret_cast<const Vec2*>(ptr)[lane]);
    ss = fv.x * fv.x + fv.y * fv.y;
    float inv = 1.f;
    if (a.norm != Norm::none) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
    }
    float x0 = fv.x, x1 = fv.y;
    if (a.norm == Norm::rms) {
      x0 *= inv;
      x1 *= inv;
    } else if (a.norm == Norm::rms_weight) {
      const float2 wv = Tr::to_f2(reinterpret_cast<const Vec2*>(is_q ? a.q_norm : a.k_norm)[lane]);
      x0 = x0 * inv * wv.x;
      x1 = x1 * inv * wv.y;
    }
    if (!has_rope) {
      const Vec2 out = Tr::from_f2(x0, x1);
      reinterpret_cast<Vec2*>(ptr)[lane] = out;
      if (kv_dst != nullptr) reinterpret_cast<Vec2*>(kv_dst)[lane] = out;
      return;
    }
    fmem[warp][2 * lane] = x0;
    fmem[warp][2 * lane + 1] = x1;
    __syncwarp();
    const int p = a.rope_pairs;
    const Vec2 out = Tr::from_f2(rope_elem<D, T>(fmem[warp], s_rope, p, 2 * lane),
                                 rope_elem<D, T>(fmem[warp], s_rope, p, 2 * lane + 1));
    reinterpret_cast<Vec2*>(ptr)[lane] = out;
    if (kv_dst != nullptr) reinterpret_cast<Vec2*>(kv_dst)[lane] = out;
  } else if constexpr (D == 128) {
    const uint2 raw = reinterpret_cast<const uint2*>(ptr)[lane];
    const Vec2* v2 = reinterpret_cast<const Vec2*>(&raw);
    const float2 f0 = Tr::to_f2(v2[0]);
    const float2 f1 = Tr::to_f2(v2[1]);
    ss = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    float inv = 1.f;
    if (a.norm != Norm::none) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      inv = rsqrtf(ss * (1.f / 128.f) + a.eps);
    }
    float x0 = f0.x, x1 = f0.y, x2 = f1.x, x3 = f1.y;
    if (a.norm == Norm::rms) {
      x0 *= inv;
      x1 *= inv;
      x2 *= inv;
      x3 *= inv;
    } else if (a.norm == Norm::rms_weight) {
      const uint2 wraw = reinterpret_cast<const uint2*>(is_q ? a.q_norm : a.k_norm)[lane];
      const Vec2* w2 = reinterpret_cast<const Vec2*>(&wraw);
      const float2 wf0 = Tr::to_f2(w2[0]);
      const float2 wf1 = Tr::to_f2(w2[1]);
      x0 = x0 * inv * wf0.x;
      x1 = x1 * inv * wf0.y;
      x2 = x2 * inv * wf1.x;
      x3 = x3 * inv * wf1.y;
    }
    if (!has_rope) {
      uint2 out;
      auto* op = reinterpret_cast<Vec2*>(&out);
      op[0] = Tr::from_f2(x0, x1);
      op[1] = Tr::from_f2(x2, x3);
      reinterpret_cast<uint2*>(ptr)[lane] = out;
      if (kv_dst != nullptr) reinterpret_cast<uint2*>(kv_dst)[lane] = out;
      return;
    }
    fmem[warp][4 * lane] = x0;
    fmem[warp][4 * lane + 1] = x1;
    fmem[warp][4 * lane + 2] = x2;
    fmem[warp][4 * lane + 3] = x3;
    __syncwarp();
    const int p = a.rope_pairs;
    uint2 out;
    auto* op = reinterpret_cast<Vec2*>(&out);
    op[0] = Tr::from_f2(rope_elem<D, T>(fmem[warp], s_rope, p, 4 * lane),
                        rope_elem<D, T>(fmem[warp], s_rope, p, 4 * lane + 1));
    op[1] = Tr::from_f2(rope_elem<D, T>(fmem[warp], s_rope, p, 4 * lane + 2),
                        rope_elem<D, T>(fmem[warp], s_rope, p, 4 * lane + 3));
    reinterpret_cast<uint2*>(ptr)[lane] = out;
    if (kv_dst != nullptr) reinterpret_cast<uint2*>(kv_dst)[lane] = out;
  } else {
    __shared__ __align__(16) T bmem[warps][D];
    if (lane < D / 8) reinterpret_cast<uint4*>(bmem[warp])[lane] = reinterpret_cast<const uint4*>(ptr)[lane];
    __syncwarp();
    float vals[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        const float x = Tr::to_f(bmem[warp][d]);
        vals[i] = x;
        ss += x * x;
      }
    }
    float inv = 1.f;
    if (a.norm != Norm::none) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      inv = rsqrtf(ss / float(D) + a.eps);
    }
    const T* w = (a.norm == Norm::rms_weight) ? reinterpret_cast<const T*>(is_q ? a.q_norm : a.k_norm) : nullptr;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        float x = vals[i];
        if (a.norm == Norm::rms) x *= inv;
        else if (a.norm == Norm::rms_weight) x = x * inv * Tr::to_f(w[d]);
        fmem[warp][d] = x;
      }
    }
    __syncwarp();
    if (has_rope) {
      const int p = a.rope_pairs;
      for (int j = lane; j < p; j += 32) {
        const float2 cs = s_rope[j];
        const float x1 = fmem[warp][j];
        const float x2 = fmem[warp][j + p];
        bmem[warp][j] = Tr::from_f(x1 * cs.x - x2 * cs.y);
        bmem[warp][j + p] = Tr::from_f(x2 * cs.x + x1 * cs.y);
      }
      for (int d = 2 * p + lane; d < D; d += 32) bmem[warp][d] = Tr::from_f(fmem[warp][d]);
    } else {
      for (int d = lane; d < D; d += 32) bmem[warp][d] = Tr::from_f(fmem[warp][d]);
    }
    __syncwarp();
    copy_head<D, T>(ptr, bmem[warp], lane, kv_dst);
  }
}

template <int D, int k_iters, class T>
__device__ __forceinline__ void compute_qk(uint32_t k_smem, const uint32_t (&qa)[k_iters][4], int k_key_in_16,
                                           int k_chunk_half, float (&s)[8][4]) {
  using Tr = Traits<T>;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
  uint32_t b[2][4];
  ldsm4(b[0], k_smem + swizzle<D>(k_key_in_16, k_chunk_half));
#pragma unroll
  for (int kc = 0; kc < k_iters; ++kc) {
#pragma unroll
    for (int nt2 = 0; nt2 < 4; ++nt2) {
      const int cur = (kc * 4 + nt2) & 1;
      const int nxt_idx = kc * 4 + nt2 + 1;
      if (nxt_idx < k_iters * 4) {
        const int nkc = nxt_idx >> 2;
        const int nnt2 = nxt_idx & 3;
        ldsm4(b[cur ^ 1], k_smem + swizzle<D>(nnt2 * 16 + k_key_in_16, 2 * nkc + k_chunk_half));
      }
      Tr::mma(s[2 * nt2], qa[kc], b[cur][0], b[cur][1]);
      Tr::mma(s[2 * nt2 + 1], qa[kc], b[cur][2], b[cur][3]);
    }
  }
}

template <int D, int k_iters, int o_ntiles, class T>
__device__ __forceinline__ void accumulate_pv_interleaved(uint32_t v_smem, const float (&s)[8][4], float scale_log2,
                                                          const float (&m)[2], float (&l)[2], int lane,
                                                          uint32_t (&pa)[2][4], float (&sum)[2],
                                                          float (&o)[o_ntiles][4]) {
  using Tr = Traits<T>;
  const int v_key_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int v_chunk_half = lane >> 4;
  const float ref0 = -m[0], ref1 = -m[1];
  uint32_t b[2][4];
  ldsm4_t(b[0], v_smem + swizzle<D>(v_key_in_16, v_chunk_half));
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const int pcur = kk & 1;
#pragma unroll
    for (int dp = 0; dp < k_iters; ++dp) {
      const int idx = kk * k_iters + dp;
      const int bcur = idx & 1;
      const int nxt = idx + 1;
      if (nxt < 4 * k_iters) {
        const int nkk = nxt / k_iters;
        const int ndp = nxt - nkk * k_iters;
        ldsm4_t(b[bcur ^ 1], v_smem + swizzle<D>(16 * nkk + v_key_in_16, 2 * ndp + v_chunk_half));
      }
      if (dp == 0 && kk + 1 < 4) {
        pack_p_chunk<Traits<T>::pack2>(s, kk + 1, scale_log2, ref0, ref1, sum, pa[pcur ^ 1]);
      }
      Tr::mma(o[2 * dp], pa[pcur], b[bcur][0], b[bcur][1]);
      Tr::mma(o[2 * dp + 1], pa[pcur], b[bcur][2], b[bcur][3]);
    }
  }
  l[0] += sum[0];
  l[1] += sum[1];
}

// SMEM rings: D=64 uses 3 stages (48 KB), D=72 uses 2 (44 KB, min_ctas=1 at 8 warps for 0 spills), D=128 uses 3 half-tile slots (48 KB).
template <int D, int warps>
constexpr int kv_stages_for = (D == 64) ? 3 : (D == 72 ? 2 : 0);

template <int D, int warps>
constexpr int smem_bytes_for =
    (D == 128) ? (3 * k_tile * k_row_bytes<D>) : (kv_stages_for<D, warps> * 2 * k_tile * k_row_bytes<D>);

template <int D, int warps>
constexpr int min_ctas_for = (D == 64) ? 2 : ((D == 72 && warps == 8) ? 1 : (warps == 4 ? 2 : 1));

template <class T>
__device__ __forceinline__ void prep_smem_pair_d64(unsigned char* tile_base, int r0, int r1, int g0, int g1,
                                                   bool v0, bool v1, Norm norm, float eps, const float2* rope,
                                                   int rope_pairs, int hp, int partner, int pair0, int lane) {
  using Tr = Traits<T>;
  using Vec2 = typename Tr::Vec2;
  const uint32_t lane_c = lane >> 2;
  const uint32_t lane_sub = uint32_t((lane & 3) * 4);
  Vec2* s0 = reinterpret_cast<Vec2*>(tile_base + swizzle_xor8(r0, lane_c, k_row_bytes<64>) + lane_sub);
  Vec2* s1 = reinterpret_cast<Vec2*>(tile_base + swizzle_xor8(r1, lane_c, k_row_bytes<64>) + lane_sub);

  float2 c00{}, c01{}, c10{}, c11{};
  if (hp > 0 && lane < 2 * hp) {
    if (v0) {
      const std::size_t o0 = std::size_t(g0) * rope_pairs + pair0;
      c00 = __ldg(rope + o0);
      c01 = __ldg(rope + o0 + 1);
    }
    if (v1) {
      const std::size_t o1 = std::size_t(g1) * rope_pairs + pair0;
      c10 = __ldg(rope + o1);
      c11 = __ldg(rope + o1 + 1);
    }
  }

  float x00 = 0.f, x01 = 0.f, x10 = 0.f, x11 = 0.f;
  if (v0) {
    const float2 f0 = Tr::to_f2(*s0);
    x00 = f0.x;
    x01 = f0.y;
  }
  if (v1) {
    const float2 f1 = Tr::to_f2(*s1);
    x10 = f1.x;
    x11 = f1.y;
  }
  if (norm == Norm::rms) {
    float ss0 = x00 * x00 + x01 * x01;
    float ss1 = x10 * x10 + x11 * x11;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      ss0 += __shfl_xor_sync(0xffffffffu, ss0, off);
      ss1 += __shfl_xor_sync(0xffffffffu, ss1, off);
    }
    const float inv0 = rsqrtf(ss0 * (1.f / 64.f) + eps);
    const float inv1 = rsqrtf(ss1 * (1.f / 64.f) + eps);
    x00 *= inv0;
    x01 *= inv0;
    x10 *= inv1;
    x11 *= inv1;
  }
  if (hp > 0) {
    const float p00 = __shfl_sync(0xffffffffu, x00, partner);
    const float p01 = __shfl_sync(0xffffffffu, x01, partner);
    const float p10 = __shfl_sync(0xffffffffu, x10, partner);
    const float p11 = __shfl_sync(0xffffffffu, x11, partner);
    if (lane < hp) {
      x00 = fmaf(x00, c00.x, -(p00 * c00.y));
      x01 = fmaf(x01, c01.x, -(p01 * c01.y));
      x10 = fmaf(x10, c10.x, -(p10 * c10.y));
      x11 = fmaf(x11, c11.x, -(p11 * c11.y));
    } else if (lane < 2 * hp) {
      x00 = fmaf(p00, c00.y, x00 * c00.x);
      x01 = fmaf(p01, c01.y, x01 * c01.x);
      x10 = fmaf(p10, c10.y, x10 * c10.x);
      x11 = fmaf(p11, c11.y, x11 * c11.x);
    }
  }
  if (v0) *s0 = Tr::from_f2(x00, x01);
  if (v1) *s1 = Tr::from_f2(x10, x11);
}

template <int Br, int warps>
__device__ __forceinline__ void resolve_segment(const Args& a, int tile_idx, int tid, int warp, int lane,
                                                int (&seg_info)[4], int (&warp_totals)[warps], int& seg_begin,
                                                int& seg_end, int& q_local0) {
  constexpr int threads = warps * 32;
  if (a.segments == nullptr || a.segment_count <= 1) {
    seg_begin = 0;
    seg_end = a.rows;
    q_local0 = tile_idx * Br;
    return;
  }
  if (tid == 0) {
    seg_info[0] = 0;
    seg_info[1] = 0;
    seg_info[2] = -1;
  }
  __syncthreads();
  int acc = 0;
  for (int base_s = 0; base_s < a.segment_count; base_s += threads) {
    const int s = base_s + tid;
    int b = 0, e = 0, nt = 0;
    if (s < a.segment_count) {
      b = a.segments[s];
      e = a.segments[s + 1];
      nt = (e - b + Br - 1) / Br;
    }
    int scan = nt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, scan, off);
      if (lane >= off) scan += v;
    }
    if (lane == 31) warp_totals[warp] = scan;
    __syncthreads();
    if (warp == 0) {
      int wt = (lane < warps) ? warp_totals[lane] : 0;
#pragma unroll
      for (int off = 1; off < warps; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, wt, off);
        if (lane >= off) wt += v;
      }
      if (lane < warps) warp_totals[lane] = wt;
    }
    __syncthreads();
    const int w_prefix = (warp > 0) ? warp_totals[warp - 1] : 0;
    const int end_tile = acc + w_prefix + scan;
    const int beg_tile = end_tile - nt;
    if (s < a.segment_count && tile_idx >= beg_tile && tile_idx < end_tile) {
      seg_info[0] = b;
      seg_info[1] = e;
      seg_info[2] = (tile_idx - beg_tile) * Br;
    }
    acc += warp_totals[warps - 1];
    __syncthreads();
    if (tile_idx < acc) break;
  }
  seg_begin = seg_info[0];
  seg_end = seg_info[1];
  q_local0 = seg_info[2];
}

template <int D, int warps, bool is_causal, class T>
__global__ void __launch_bounds__(warps * 32, (min_ctas_for<D, warps>)) attend_kernel(Args a, int max_tiles) {
  using Tr = Traits<T>;
  using Vec2 = typename Tr::Vec2;
  constexpr int D_pad = k_pad<D>;
  constexpr int threads = warps * 32;
  constexpr int Br = warps * 16;
  constexpr int chunks = D_pad / 8;
  constexpr int valid_chunks = D / 8;
  constexpr int k_iters = D_pad / 16;
  constexpr int o_ntiles = D_pad / 8;
  constexpr int out_ntiles = D / 8;
  constexpr int half_bytes = k_tile * k_row_bytes<D>;
  constexpr int stages = kv_stages_for<D, warps>;
  const float scale_log2 = (1.f / sqrtf(float(D))) * log2_e;
  const float bias_to_logit = sqrtf(float(D));  // ln(w) -> unscaled logit; softmax applies scale_log2

  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ int seg_info[4];
  __shared__ int warp_totals[warps];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int h = blockIdx.y;
  const int kv_h = h / (a.q_heads / a.kv_heads);
  const int tile_idx = is_causal ? (max_tiles - 1 - int(blockIdx.x)) : int(blockIdx.x);

  int seg_begin = 0, seg_end = a.rows, q_local0 = tile_idx * Br;
  resolve_segment<Br, warps>(a, tile_idx, tid, warp, lane, seg_info, warp_totals, seg_begin, seg_end, q_local0);
  if (q_local0 < 0 || q_local0 >= seg_end - seg_begin) return;

  const int seg_len = seg_end - seg_begin;
  const uint32_t base = to_smem(smem);

  {
    const T* q_seg = reinterpret_cast<const T*>(a.q) + std::size_t(seg_begin) * a.row_stride + std::size_t(h) * a.head_stride;
    constexpr int q_chunks = Br * chunks;
#pragma unroll
    for (int idx = tid; idx < q_chunks; idx += threads) {
      const int r = idx / chunks;
      const int c = idx - r * chunks;
      const int ql = q_local0 + r;
      const bool valid = (ql < seg_len) && (c < valid_chunks);
      const T* src = valid ? (q_seg + std::size_t(ql) * a.row_stride + c * 8) : q_seg;
      cp_async16_z(base + swizzle<D>(r, c), src, valid ? 16 : 0);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }

  uint32_t qa[k_iters][4];
  {
    const int row_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int half = lane >> 4;
#pragma unroll
    for (int kc = 0; kc < k_iters; ++kc)
      ldsm4(qa[kc], base + swizzle<D>(warp * 16 + row_in_16, 2 * kc + half));
  }
  __syncthreads();

  const int kv_len = (a.segments != nullptr && a.segment_count > 1) ? seg_len : a.kv_rows;
  const T* k_ptr = reinterpret_cast<const T*>(a.k);
  const T* v_ptr = reinterpret_cast<const T*>(a.v);
  const T* p_ptr = reinterpret_cast<const T*>(a.prefix);
  const int prefix_rows = (p_ptr != nullptr && a.prefix_rows > 0) ? a.prefix_rows : 0;
  const int n_prefix_tiles = (prefix_rows + k_tile - 1) / k_tile;
  const int max_seg_k = is_causal ? min(kv_len, q_local0 + Br) : kv_len;
  const int total_tiles = n_prefix_tiles + (max_seg_k + k_tile - 1) / k_tile;

  const int p_stride = (a.prefix_stride > 0) ? a.prefix_stride : prefix_rows;
  const T* pk_base = (prefix_rows > 0) ? (p_ptr + std::size_t(kv_h) * p_stride * D) : k_ptr;
  const T* pv_base = (prefix_rows > 0) ? (p_ptr + std::size_t(a.kv_heads + kv_h) * p_stride * D) : v_ptr;
  const T* sk_base = k_ptr + std::size_t(seg_begin) * a.kv_row_stride + std::size_t(kv_h) * a.kv_head_stride;
  const T* sv_base = v_ptr + std::size_t(seg_begin) * a.kv_row_stride + std::size_t(kv_h) * a.kv_head_stride;

  constexpr int kv_chunks = k_tile * chunks;
  constexpr int kv_steps = (kv_chunks + threads - 1) / threads;

  auto issue_tile = [&](const T* src_base, int k0, int row_limit, std::size_t stride, uint32_t slot_base) {
    const bool full_rows = (k0 + k_tile <= row_limit);
    const T* tile_ptr = src_base + std::size_t(k0) * stride;
#pragma unroll
    for (int st = 0; st < kv_steps; ++st) {
      const int idx = tid + st * threads;
      if (kv_chunks % threads != 0 && idx >= kv_chunks) break;
      const int r = idx / chunks;
      const int c = idx - r * chunks;
      const bool valid = (full_rows || (k0 + r < row_limit)) && (c < valid_chunks);
      const T* src = valid ? (tile_ptr + std::size_t(r) * stride + c * 8) : src_base;
      cp_async16_z(slot_base + swizzle<D>(r, c), src, valid ? 16 : 0);
    }
  };

  auto issue_half = [&](int t, bool is_v, uint32_t slot_base) {
    if (t < n_prefix_tiles) {
      issue_tile(is_v ? pv_base : pk_base, t * k_tile, prefix_rows, std::size_t(D), slot_base);
      return;
    }
    issue_tile(is_v ? sv_base : sk_base, (t - n_prefix_tiles) * k_tile, kv_len, std::size_t(a.kv_row_stride), slot_base);
  };

  float o[o_ntiles][4];
#pragma unroll
  for (int nt = 0; nt < o_ntiles; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
  float m[2] = {-3e38f, -3e38f};
  float l[2] = {0.f, 0.f};

  auto mask_tail = [&](int k0, int limit, float (&s)[8][4]) {
    if (k0 + k_tile <= limit) return;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = k0 + nt * 8 + 2 * t4;
      if (c0 >= limit) s[nt][0] = s[nt][2] = -INFINITY;
      if (c0 + 1 >= limit) s[nt][1] = s[nt][3] = -INFINITY;
    }
  };

  // `limit` is one past this tile's last real key: the lanes beyond it hold -INFINITY from the mask,
  // and a +INFINITY or NaN read past `key_bias` would turn that into NaN instead of leaving it alone.
  auto add_bias = [&](int key0, int limit, float (&s)[8][4]) {
    const int q_row_0 = seg_begin + q_local0 + warp * 16 + gid;
    const int q_row_1 = q_row_0 + 8;
    const bool hot_0 = q_row_0 >= a.bias_row0 && q_row_0 < a.bias_row1;
    const bool hot_1 = q_row_1 >= a.bias_row0 && q_row_1 < a.bias_row1;
    if (!hot_0 && !hot_1) return;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = key0 + nt * 8 + 2 * t4;
      const float b0 = c0 < limit ? a.key_bias[c0] * bias_to_logit : 0.f;
      const float b1 = c0 + 1 < limit ? a.key_bias[c0 + 1] * bias_to_logit : 0.f;
      if (hot_0) s[nt][0] += b0, s[nt][1] += b1;
      if (hot_1) s[nt][2] += b0, s[nt][3] += b1;
    }
  };

  auto apply_mask = [&](int t, float (&s)[8][4]) {
    if (t < n_prefix_tiles) {
      mask_tail(t * k_tile, prefix_rows, s);
      if (a.key_bias != nullptr) add_bias(t * k_tile, prefix_rows, s);
      return;
    }
    const int k0 = (t - n_prefix_tiles) * k_tile;
    if constexpr (is_causal) {
      if (k0 + k_tile - 1 > q_local0 || k0 + k_tile > kv_len) {
        const int q_row_0 = q_local0 + warp * 16 + gid;
        const int q_row_1 = q_row_0 + 8;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int c0 = k0 + nt * 8 + 2 * t4;
          const int c1 = c0 + 1;
          if (c0 > q_row_0 || c0 >= kv_len) s[nt][0] = -INFINITY;
          if (c1 > q_row_0 || c1 >= kv_len) s[nt][1] = -INFINITY;
          if (c0 > q_row_1 || c0 >= kv_len) s[nt][2] = -INFINITY;
          if (c1 > q_row_1 || c1 >= kv_len) s[nt][3] = -INFINITY;
        }
      }
    } else {
      mask_tail(k0, kv_len, s);
    }
    if (a.key_bias != nullptr) add_bias(prefix_rows + k0, prefix_rows + kv_len, s);
  };

  if constexpr (stages > 0) {
    constexpr int stage_bytes = 2 * half_bytes;
#pragma unroll
    for (int st = 0; st < stages - 1; ++st) {
      if (st < total_tiles) {
        const uint32_t sbase = base + uint32_t(st * stage_bytes);
        issue_half(st, false, sbase);
        issue_half(st, true, sbase + half_bytes);
      }
      cp_commit();
    }
    int slot = 0, next_slot = stages - 1;
    for (int t = 0; t < total_tiles; ++t) {
      cp_wait<stages - 2>();
      __syncthreads();
      if (t + stages - 1 < total_tiles) {
        const uint32_t nbase = base + uint32_t(next_slot * stage_bytes);
        issue_half(t + stages - 1, false, nbase);
        issue_half(t + stages - 1, true, nbase + half_bytes);
      }
      cp_commit();
      next_slot = (next_slot + 1 == stages) ? 0 : (next_slot + 1);

      const uint32_t cur = base + uint32_t(slot * stage_bytes);
      float s[8][4];
      compute_qk<D, k_iters, T>(cur, qa, (lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1, s);
      apply_mask(t, s);
      online_softmax_rescale<o_ntiles>(s, scale_log2, m, l, o);
      uint32_t pa[2][4];
      float sum[2] = {0.f, 0.f};
      pack_p_chunk<Traits<T>::pack2>(s, 0, scale_log2, -m[0], -m[1], sum, pa[0]);
      accumulate_pv_interleaved<D, k_iters, o_ntiles, T>(cur + half_bytes, s, scale_log2, m, l, lane, pa, sum, o);
      slot = (slot + 1 == stages) ? 0 : (slot + 1);
    }
    cp_wait<0>();
  } else {
    if (total_tiles > 0) issue_half(0, false, base);
    cp_commit();
    if (total_tiles > 0) issue_half(0, true, base + half_bytes);
    cp_commit();

    int sk = 0, sv = 1, sf = 2;
    for (int t = 0; t < total_tiles; ++t) {
      cp_wait<1>();
      __syncthreads();
      if (t + 1 < total_tiles) issue_half(t + 1, false, base + uint32_t(sf * half_bytes));
      cp_commit();

      float s[8][4];
      compute_qk<D, k_iters, T>(base + uint32_t(sk * half_bytes), qa, (lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1, s);
      apply_mask(t, s);
      online_softmax_rescale<o_ntiles>(s, scale_log2, m, l, o);
      uint32_t pa[2][4];
      float sum[2] = {0.f, 0.f};
      pack_p_chunk<Traits<T>::pack2>(s, 0, scale_log2, -m[0], -m[1], sum, pa[0]);

      cp_wait<1>();
      __syncthreads();
      if (t + 1 < total_tiles) issue_half(t + 1, true, base + uint32_t(sk * half_bytes));
      cp_commit();

      accumulate_pv_interleaved<D, k_iters, o_ntiles, T>(base + uint32_t(sv * half_bytes), s, scale_log2, m, l, lane,
                                                         pa, sum, o);
      const int old_sk = sk, old_sv = sv, old_sf = sf;
      sk = old_sf;
      sv = old_sk;
      sf = old_sv;
    }
    cp_wait<0>();
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }
  T* o_ptr = reinterpret_cast<T*>(a.out);
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int ql = q_local0 + warp * 16 + gid + 8 * rr;
    if (ql >= seg_len) continue;
    const int qg = seg_begin + ql;
    const float inv = l[rr] > 0.f ? (1.f / l[rr]) : 0.f;
    T* dst = o_ptr + std::size_t(qg) * (a.q_heads * D) + std::size_t(h) * D + 2 * t4;
#pragma unroll
    for (int nt = 0; nt < out_ntiles; ++nt) {
      *reinterpret_cast<Vec2*>(dst + nt * 8) = Tr::from_f2(o[nt][2 * rr] * inv, o[nt][2 * rr + 1] * inv);
    }
  }
}

template <int warps, bool is_causal, class T>
__global__ void __launch_bounds__(warps * 32, 2) attend_fused_d64_kernel(Args a, int max_tiles) {
  using Tr = Traits<T>;
  using Vec2 = typename Tr::Vec2;
  constexpr int D = 64;
  constexpr int threads = warps * 32;
  constexpr int Br = warps * 16;
  constexpr int chunks = D / 8;
  constexpr int tile_bytes = k_tile * k_row_bytes<D>;
  constexpr int stage_bytes = 2 * tile_bytes;
  constexpr int stages = 3;
  const float scale_log2 = (1.f / 8.f) * log2_e;

  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ int seg_info[4];
  __shared__ int warp_totals[warps];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int h = int(blockIdx.y);
  const int kv_h = h / (a.q_heads / a.kv_heads);
  const int tile_idx = is_causal ? (max_tiles - 1 - int(blockIdx.x)) : int(blockIdx.x);

  int seg_begin = 0, seg_end = a.rows, q_local0 = tile_idx * Br;
  resolve_segment<Br, warps>(a, tile_idx, tid, warp, lane, seg_info, warp_totals, seg_begin, seg_end, q_local0);
  const int seg_len = seg_end - seg_begin;
  if (q_local0 < 0 || q_local0 >= seg_len) return;

  const uint32_t base = to_smem(smem);
  const uint32_t q_slot_u32 = base + uint32_t(2 * stage_bytes);
  unsigned char* q_slot_ptr = smem + 2 * stage_bytes;
  const int kv_len = (a.segments != nullptr && a.segment_count > 1) ? seg_len : a.kv_rows;
  const T* q_seg = reinterpret_cast<const T*>(a.q) + std::size_t(seg_begin) * a.row_stride + std::size_t(h) * a.head_stride;
  const T* sk_base = reinterpret_cast<const T*>(a.k) + std::size_t(seg_begin) * a.kv_row_stride + std::size_t(kv_h) * a.kv_head_stride;
  const T* sv_base = reinterpret_cast<const T*>(a.v) + std::size_t(seg_begin) * a.kv_row_stride + std::size_t(kv_h) * a.kv_head_stride;
  const int max_seg_k = is_causal ? min(kv_len, q_local0 + Br) : kv_len;
  const int total_tiles = (max_seg_k + k_tile - 1) / k_tile;
  const bool warp_active = (q_local0 + warp * 16 < seg_len);

  {
    constexpr int q_chunks = Br * chunks;
    const bool full_rows = (q_local0 + Br <= seg_len);
    const T* qtile = q_seg + std::size_t(q_local0) * a.row_stride;
#pragma unroll
    for (int idx = tid; idx < q_chunks; idx += threads) {
      const int r = idx / chunks;
      const int c = idx - r * chunks;
      const bool valid = full_rows || (q_local0 + r < seg_len);
      const T* src = valid ? (qtile + std::size_t(r) * a.row_stride + c * 8) : q_seg;
      cp_async16_z(q_slot_u32 + swizzle<D>(r, c), src, valid ? 16 : 0);
    }
    cp_commit();
  }

  constexpr int kv_chunks = k_tile * chunks;
  auto issue_kv = [&](int t, int slot) {
    const int k0 = t * k_tile;
    const bool full_rows = (k0 + k_tile <= kv_len);
    const T* ktile = sk_base + std::size_t(k0) * a.kv_row_stride;
    const T* vtile = sv_base + std::size_t(k0) * a.kv_row_stride;
    const uint32_t kslot = base + uint32_t(slot * stage_bytes);
    const uint32_t vslot = kslot + tile_bytes;
    static_assert(kv_chunks % threads == 0);
#pragma unroll
    for (int st = 0; st < kv_chunks / threads; ++st) {
      const int idx = tid + st * threads;
      const int r = idx / chunks;
      const int c = idx - r * chunks;
      const bool valid = full_rows || (k0 + r < kv_len);
      const uint32_t sw = swizzle<D>(r, c);
      cp_async16_z(kslot + sw, valid ? (ktile + std::size_t(r) * a.kv_row_stride + c * 8) : sk_base, valid ? 16 : 0);
      cp_async16_z(vslot + sw, valid ? (vtile + std::size_t(r) * a.kv_row_stride + c * 8) : sv_base, valid ? 16 : 0);
    }
  };

#pragma unroll
  for (int st = 0; st < stages - 1; ++st) {
    if (st < total_tiles) issue_kv(st, st);
    cp_commit();
  }

  cp_wait<stages - 1>();
  __syncthreads();

  const int hp = (a.rope != nullptr && a.rope_pairs > 0) ? (a.rope_pairs >> 1) : 0;
  const int partner = (lane < hp) ? (lane + hp) : ((lane < 2 * hp) ? (lane - hp) : lane);
  const int pair0 = (lane < hp ? lane : (lane - hp)) * 2;
  uint32_t qa[4][4];
  if (warp_active) {
#pragma unroll 1
    for (int i = 0; i < 16; i += 2) {
      const int r0 = warp * 16 + i;
      const int q0 = q_local0 + r0;
      prep_smem_pair_d64<T>(q_slot_ptr, r0, r0 + 1, seg_begin + q0, seg_begin + q0 + 1, q0 < seg_len,
                            q0 + 1 < seg_len, a.norm, a.eps, a.rope, a.rope_pairs, hp, partner, pair0, lane);
    }
    __syncwarp();
    const int row_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int half = lane >> 4;
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) ldsm4(qa[kc], q_slot_u32 + swizzle<D>(warp * 16 + row_in_16, 2 * kc + half));
  }

  float o[8][4];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
  float m[2] = {-3e38f, -3e38f}, l[2] = {0.f, 0.f};

  int slot = 0, next_slot = stages - 1;
  for (int t = 0; t < total_tiles; ++t) {
    const int k0 = t * k_tile;
    cp_wait<stages - 2>();
    __syncthreads();
    if (t + stages - 1 < total_tiles) issue_kv(t + stages - 1, next_slot);
    cp_commit();
    next_slot = (next_slot + 1 == stages) ? 0 : (next_slot + 1);

#pragma unroll 1
    for (int i = 0; i < k_tile / warps; i += 2) {
      const int r0 = warp * (k_tile / warps) + i;
      const int kr0 = k0 + r0;
      prep_smem_pair_d64<T>(smem + std::size_t(slot) * stage_bytes, r0, r0 + 1, seg_begin + kr0, seg_begin + kr0 + 1,
                            kr0 < kv_len, kr0 + 1 < kv_len, a.norm, a.eps, a.rope, a.rope_pairs, hp, partner, pair0,
                            lane);
    }
    __syncthreads();

    if (warp_active) {
      const uint32_t cbase = base + uint32_t(slot * stage_bytes);
      float s[8][4];
      compute_qk<D, 4, T>(cbase, qa, (lane >> 4) * 8 + (lane & 7), (lane >> 3) & 1, s);
      if constexpr (is_causal) {
        if (k0 + k_tile - 1 > q_local0 || k0 + k_tile > kv_len) {
          const int q_row_0 = q_local0 + warp * 16 + gid;
          const int q_row_1 = q_row_0 + 8;
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int c0 = k0 + nt * 8 + 2 * t4;
            const int c1 = c0 + 1;
            if (c0 > q_row_0 || c0 >= kv_len) s[nt][0] = -INFINITY;
            if (c1 > q_row_0 || c1 >= kv_len) s[nt][1] = -INFINITY;
            if (c0 > q_row_1 || c0 >= kv_len) s[nt][2] = -INFINITY;
            if (c1 > q_row_1 || c1 >= kv_len) s[nt][3] = -INFINITY;
          }
        }
      } else if (k0 + k_tile > kv_len) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int c0 = k0 + nt * 8 + 2 * t4;
          if (c0 >= kv_len) s[nt][0] = s[nt][2] = -INFINITY;
          if (c0 + 1 >= kv_len) s[nt][1] = s[nt][3] = -INFINITY;
        }
      }
      online_softmax_rescale<8>(s, scale_log2, m, l, o);
      uint32_t pa[2][4];
      float sum[2] = {0.f, 0.f};
      pack_p_chunk<Tr::pack2>(s, 0, scale_log2, -m[0], -m[1], sum, pa[0]);
      accumulate_pv_interleaved<D, 4, 8, T>(cbase + tile_bytes, s, scale_log2, m, l, lane, pa, sum, o);
    }
    slot = (slot + 1 == stages) ? 0 : (slot + 1);
  }
  cp_wait<0>();

  if (!warp_active) return;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }
  T* o_ptr = reinterpret_cast<T*>(a.out);
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int ql = q_local0 + warp * 16 + gid + 8 * rr;
    if (ql >= seg_len) continue;
    const int qg = seg_begin + ql;
    const float inv = l[rr] > 0.f ? (1.f / l[rr]) : 0.f;
    T* dst = o_ptr + std::size_t(qg) * (a.q_heads * D) + std::size_t(h) * D + 2 * t4;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      *reinterpret_cast<Vec2*>(dst + nt * 8) = Tr::from_f2(o[nt][2 * rr] * inv, o[nt][2 * rr + 1] * inv);
    }
  }
}

template <int D, int warps, bool is_causal, class T>
void launch_attend(const Args& a, cudaStream_t stream) {
  constexpr int bytes = smem_bytes_for<D, warps>;
  if constexpr (bytes >= 32 * 1024) configure_smem<attend_kernel<D, warps, is_causal, T>, true>(bytes);
  constexpr int Br = warps * 16;
  const int segs = (a.segments != nullptr && a.segment_count > 0) ? a.segment_count : 1;
  const int max_tiles = (a.rows + segs * (Br - 1)) / Br;
  if (max_tiles <= 0) return;
  const dim3 grid(max_tiles, a.q_heads);
  attend_kernel<D, warps, is_causal, T><<<grid, warps * 32, bytes, stream>>>(a, max_tiles);
  CUDA_CHECK(cudaGetLastError());
}

template <int warps, bool is_causal, class T>
void launch_fused_d64(const Args& a, cudaStream_t stream) {
  constexpr int tile_bytes = k_tile * k_row_bytes<64>;
  constexpr int bytes = 6 * tile_bytes;
  configure_smem<attend_fused_d64_kernel<warps, is_causal, T>, true>(bytes);
  constexpr int Br = warps * 16;
  const int segs = (a.segments != nullptr && a.segment_count > 0) ? a.segment_count : 1;
  const int max_tiles = (a.rows + segs * (Br - 1)) / Br;
  if (max_tiles <= 0) return;
  const dim3 grid(max_tiles, a.q_heads);
  attend_fused_d64_kernel<warps, is_causal, T><<<grid, warps * 32, bytes, stream>>>(a, max_tiles);
  CUDA_CHECK(cudaGetLastError());
}

template <int D, class T>
void run_for_dim(const Args& a, cudaStream_t stream) {
  const bool need_prepare = (a.norm != Norm::none) || (a.rope != nullptr && a.rope_pairs > 0) || (a.kv_out != nullptr);
  if constexpr (D == 64) {
    const bool can_fuse = need_prepare && !a.prepare_only && a.kv_out == nullptr && a.prefix == nullptr &&
                          a.key_bias == nullptr && a.norm != Norm::rms_weight &&
                          (a.rope == nullptr || a.rope_pairs == 0 || (a.rope_pairs & 1) == 0);
    if (can_fuse) {
      if (tela::kernels::device_smem_per_sm() >= 2 * smem_bytes_for<64, 8> + 1024) {
        if (a.mask == Mask::causal) launch_fused_d64<8, true, T>(a, stream);
        else launch_fused_d64<8, false, T>(a, stream);
        return;
      }
      if (a.mask == Mask::causal) launch_fused_d64<4, true, T>(a, stream);
      else launch_fused_d64<4, false, T>(a, stream);
      return;
    }
  }
  if (need_prepare) {
    const int eff_kv_rows = a.kv_rows > 0 ? a.kv_rows : a.rows;
    const int total_heads = a.q_heads + a.kv_heads + (a.kv_out != nullptr ? a.kv_heads : 0);
    const dim3 grid(std::max(a.rows, eff_kv_rows), (total_heads + 7) / 8);
    prepare_kernel<D, T><<<grid, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
  }
  if (a.prepare_only) return;

  // D<=72 uses 8 warps (Br=128) when 2 CTAs fit in SMEM; D=128 uses 4 warps (Br=64) so 2 CTAs fit in 100 KB SMEM at 0 spills.
  if constexpr (D == 128) {
    if (a.mask == Mask::causal) launch_attend<128, 4, true, T>(a, stream);
    else launch_attend<128, 4, false, T>(a, stream);
    return;
  } else {
    const int segs = (a.segments != nullptr && a.segment_count > 1) ? a.segment_count : 1;
    if (a.rows / segs > 384 && tela::kernels::device_smem_per_sm() >= 2 * smem_bytes_for<D, 8> + 1024) {
      if (a.mask == Mask::causal) launch_attend<D, 8, true, T>(a, stream);
      else launch_attend<D, 8, false, T>(a, stream);
      return;
    }
    if (a.mask == Mask::causal) launch_attend<D, 4, true, T>(a, stream);
    else launch_attend<D, 4, false, T>(a, stream);
  }
}

template <class T>
void dispatch_dtype(const Args& args, cudaStream_t stream) {
  switch (args.head_dim) {
    case 64: return run_for_dim<64, T>(args, stream);
    case 72: return run_for_dim<72, T>(args, stream);
    case 128: return run_for_dim<128, T>(args, stream);
  }
  TELA_CHECK(false, "flash::attend: unsupported head_dim " + std::to_string(args.head_dim));
}

}

void attend(const Args& args, cudaStream_t stream) {
  if (args.rows <= 0) return;
  TELA_CHECK(args.q && args.k && args.v, "flash::attend: null q, k or v pointer");
  TELA_CHECK(args.out || args.prepare_only, "flash::attend: null out pointer without prepare_only");
  TELA_CHECK(args.prefix_rows >= 0 && (args.prefix_rows == 0 || args.prefix),
           "flash::attend: prefix_rows " + std::to_string(args.prefix_rows) + " without a prefix pointer");
  TELA_CHECK(args.prefix_stride == 0 || args.prefix_stride >= args.prefix_rows,
           "flash::attend: prefix_stride " + std::to_string(args.prefix_stride) + " below prefix_rows " +
               std::to_string(args.prefix_rows));
  TELA_CHECK(!args.key_bias || args.segment_count <= 1,
           "flash::attend: key_bias indexes one segment's keys, got segment_count " +
               std::to_string(args.segment_count));
  TELA_CHECK(!args.key_bias || (args.bias_row0 >= 0 && args.bias_row1 <= args.rows),
           "flash::attend: bias rows [" + std::to_string(args.bias_row0) + ", " + std::to_string(args.bias_row1) +
               ") outside [0, " + std::to_string(args.rows) + ")");
  TELA_CHECK(args.q_heads > 0 && args.kv_heads > 0 && args.q_heads % args.kv_heads == 0,
           "flash::attend: invalid q_heads/kv_heads (" + std::to_string(args.q_heads) + "/" +
               std::to_string(args.kv_heads) + ")");
  TELA_CHECK(!args.rope || (args.rope_pairs >= 0 && 2 * args.rope_pairs <= args.head_dim),
           "flash::attend: invalid rope_pairs " + std::to_string(args.rope_pairs));
  TELA_CHECK(args.norm != Norm::rms_weight || (args.q_norm && args.k_norm),
           "flash::attend: Norm::rms_weight requires q_norm and k_norm");
  TELA_CHECK(args.kv_rows >= 0, "flash::attend: negative kv_rows");
  TELA_CHECK(args.kv_row_stride >= 0 && args.kv_head_stride >= 0, "flash::attend: negative kv stride");
  Args normalized = args;
  if (normalized.kv_rows <= 0) normalized.kv_rows = normalized.rows;
  if (normalized.kv_row_stride <= 0) normalized.kv_row_stride = normalized.row_stride;
  if (normalized.kv_head_stride <= 0) normalized.kv_head_stride = normalized.head_stride;
  const bool has_rope = (normalized.rope != nullptr && normalized.rope_pairs > 0);
  TELA_CHECK(!(has_rope && normalized.kv_rows != normalized.rows),
           "flash::attend: fused RoPE requires kv_rows == rows");
  TELA_CHECK(!(normalized.segments != nullptr && normalized.kv_rows != normalized.rows),
           "flash::attend: segmented attention requires kv_rows == rows");

  if (normalized.dtype == Dtype::fp16) dispatch_dtype<__half>(normalized, stream);
  else dispatch_dtype<__nv_bfloat16>(normalized, stream);
}

}
