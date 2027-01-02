#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/dense_fp8.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"
#include "kernels/common/pdl.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>

#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace tela::attn {

#if !defined(TELA_HAVE_SM120_ARCH)
namespace detail {
bool try_launch_dense_fp8_tma_120a(DenseParams, cudaStream_t) { return false; }
}  // namespace detail
#endif

namespace {

using detail::apply_max_rescale;
using detail::k_bytes;
using detail::load_q_stage;
using detail::min_ctas;
using detail::PvFp8;
using detail::reduce_top;
using detail::scale_log2;
using detail::Smem;
using Params = detail::DenseParams;

using namespace tela::attn::ptx;

struct PvF16 {
  static constexpr float shift = 0.0f, pv_tau = -11.0f, limit = 32768.f;
  static constexpr int v_bytes = tile * head_dim * 2;
  static constexpr bool has_tile_v = false, has_f16_buf = false;

  __device__ static uint32_t v_dst(int tid) { return swizzle_xor8(tid >> 4, tid & 15, 256); }

  __device__ static void accumulate_packed(const uint32_t (&a)[4][4], uint32_t v, int lane, float (&o)[16][4]) {
    const int key = ((lane >> 3) & 1) * 8 + (lane & 7), half = lane >> 4;
    uint32_t b[2][4];
    ldsm4_t(b[0], v + swizzle_xor8(key, half, 256));
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
        const int cur = dp & 1, nxt = cur ^ 1;
        if (dp + 1 < 8)
          ldsm4_t(b[nxt], v + swizzle_xor8(16 * kk + key, 2 * (dp + 1) + half, 256));
        else if (kk + 1 < 4)
          ldsm4_t(b[nxt], v + swizzle_xor8(16 * (kk + 1) + key, half, 256));
        mma_f16(o[2 * dp], a[kk], b[cur][0], b[cur][1]);
        mma_f16(o[2 * dp + 1], a[kk], b[cur][2], b[cur][3]);
      }
    }
  }

  __device__ static float2 v_scale2(const DenseOperands&, int, int) { return make_float2(1.f, 1.f); }
};

struct PvInt8 {
  static constexpr int v_bytes = tile * head_dim;
  static constexpr float shift = 7.99435344f, pv_tau = -12.5f;
  static constexpr float k_l_rescale_limit = 2000000.f;
  static constexpr float k_max_tile_pv = 2100000.f;
  static constexpr float k_oi_rescale_limit = 900000000.f;
  static constexpr float k_cold_tail_gap = 7.0f;
  static constexpr float k_cold_tail_shift = 6.0f;
  static constexpr float k_cold_tail_inv_scale = 1.f / 64.f;
  static constexpr bool has_tile_v = false, has_f16_buf = false;

  __device__ static uint32_t v_dst(int tid) { return PvFp8::v_dst(tid); }

  __device__ __forceinline__ static void pack_half0(const float (&t)[8][4], const float (&qs)[2], float r0, float r1,
                                    uint32_t (&pa0)[4]) {
    pa0[0] = pack_u8(ex2(fmaf(t[0][0], qs[0], r0)), ex2(fmaf(t[0][1], qs[0], r0)),
                     ex2(fmaf(t[1][0], qs[0], r0)), ex2(fmaf(t[1][1], qs[0], r0)));
    pa0[1] = pack_u8(ex2(fmaf(t[0][2], qs[1], r1)), ex2(fmaf(t[0][3], qs[1], r1)),
                     ex2(fmaf(t[1][2], qs[1], r1)), ex2(fmaf(t[1][3], qs[1], r1)));
    pa0[2] = pack_u8(ex2(fmaf(t[2][0], qs[0], r0)), ex2(fmaf(t[2][1], qs[0], r0)),
                     ex2(fmaf(t[3][0], qs[0], r0)), ex2(fmaf(t[3][1], qs[0], r0)));
    pa0[3] = pack_u8(ex2(fmaf(t[2][2], qs[1], r1)), ex2(fmaf(t[2][3], qs[1], r1)),
                     ex2(fmaf(t[3][2], qs[1], r1)), ex2(fmaf(t[3][3], qs[1], r1)));
  }

  __device__ __forceinline__ static void pack_half1(const float (&t)[8][4], const float (&qs)[2], float r0, float r1,
                                    uint32_t (&pa1)[4]) {
    pa1[0] = pack_u8(ex2(fmaf(t[4][0], qs[0], r0)), ex2(fmaf(t[4][1], qs[0], r0)),
                     ex2(fmaf(t[5][0], qs[0], r0)), ex2(fmaf(t[5][1], qs[0], r0)));
    pa1[1] = pack_u8(ex2(fmaf(t[4][2], qs[1], r1)), ex2(fmaf(t[4][3], qs[1], r1)),
                     ex2(fmaf(t[5][2], qs[1], r1)), ex2(fmaf(t[5][3], qs[1], r1)));
    pa1[2] = pack_u8(ex2(fmaf(t[6][0], qs[0], r0)), ex2(fmaf(t[6][1], qs[0], r0)),
                     ex2(fmaf(t[7][0], qs[0], r0)), ex2(fmaf(t[7][1], qs[0], r0)));
    pa1[3] = pack_u8(ex2(fmaf(t[6][2], qs[1], r1)), ex2(fmaf(t[6][3], qs[1], r1)),
                     ex2(fmaf(t[7][2], qs[1], r1)), ex2(fmaf(t[7][3], qs[1], r1)));
  }

  __device__ __forceinline__ static void qk_spec(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4], const float (&qs)[2],
                                 const float (&m)[2], int lane, float (&t)[8][4], float (&top)[2], uint32_t (&pa0)[4]) {
    const int c = 2 * (lane & 3), r = lane & 7, col = lane >> 3;
    const float ref0 = shift - m[0], ref1 = shift - m[1];
    top[0] = top[1] = -3e38f;
    float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
      const int base_n = grp * 4;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        int s[4] = {0, 0, 0, 0};
        uint32_t b[4];
        ldsm4(b, kt + swizzle_xor8((base_n + n) * 8 + r, col, head_dim));
        mma_s8(s, qa[0], b[0], b[1]);
        if (grp == 1) {
          if (n == 0) {
            e0 = ex2_pinned(fmaf(t[0][0], qs[0], ref0));
            e1 = ex2_pinned(fmaf(t[0][1], qs[0], ref0));
          } else if (n == 1) {
            e0 = ex2_pinned(fmaf(t[0][2], qs[1], ref1));
            e1 = ex2_pinned(fmaf(t[0][3], qs[1], ref1));
          } else if (n == 2) {
            e0 = ex2_pinned(fmaf(t[2][0], qs[0], ref0));
            e1 = ex2_pinned(fmaf(t[2][1], qs[0], ref0));
          } else {
            e0 = ex2_pinned(fmaf(t[2][2], qs[1], ref1));
            e1 = ex2_pinned(fmaf(t[2][3], qs[1], ref1));
          }
        }
        mma_s8(s, qa[1], b[2], b[3]);
        ldsm4(b, kt + swizzle_xor8((base_n + n) * 8 + r, 4 + col, head_dim));
        if (grp == 1) {
          if (n == 0) {
            e2 = ex2_pinned(fmaf(t[1][0], qs[0], ref0));
            e3 = ex2_pinned(fmaf(t[1][1], qs[0], ref0));
            pa0[0] = pack_u8(e0, e1, e2, e3);
          } else if (n == 1) {
            e2 = ex2_pinned(fmaf(t[1][2], qs[1], ref1));
            e3 = ex2_pinned(fmaf(t[1][3], qs[1], ref1));
            pa0[1] = pack_u8(e0, e1, e2, e3);
          } else if (n == 2) {
            e2 = ex2_pinned(fmaf(t[3][0], qs[0], ref0));
            e3 = ex2_pinned(fmaf(t[3][1], qs[0], ref0));
            pa0[2] = pack_u8(e0, e1, e2, e3);
          } else {
            e2 = ex2_pinned(fmaf(t[3][2], qs[1], ref1));
            e3 = ex2_pinned(fmaf(t[3][3], qs[1], ref1));
            pa0[3] = pack_u8(e0, e1, e2, e3);
          }
        }
        mma_s8(s, qa[2], b[0], b[1]);
        mma_s8(s, qa[3], b[2], b[3]);
        const float4 kq = *reinterpret_cast<const float4*>(ks + (base_n + n) * 8 + c);
        t[base_n + n][0] = fmaf(s32_to_f32_biased(s[0]), kq.x, kq.y);
        t[base_n + n][1] = fmaf(s32_to_f32_biased(s[1]), kq.z, kq.w);
        t[base_n + n][2] = fmaf(s32_to_f32_biased(s[2]), kq.x, kq.y);
        t[base_n + n][3] = fmaf(s32_to_f32_biased(s[3]), kq.z, kq.w);
        top[0] = fmaxf(top[0], fmaxf(t[base_n + n][0], t[base_n + n][1]));
        top[1] = fmaxf(top[1], fmaxf(t[base_n + n][2], t[base_n + n][3]));
      }
    }
  }

  __device__ __forceinline__ static void pv_accum_i32(const float (&t)[8][4], const float (&qs)[2], const float (&m)[2], uint32_t v,
                                      int lane, float (&l)[2], int (&oi)[16][4], const uint32_t (&pa0)[4]) {
    const float ref0 = shift - m[0], ref1 = shift - m[1];
    const uint32_t v_lo = v + swizzle64(lane & 7, (lane >> 3) & 1) + uint32_t((lane >> 4) * 8 * tile);
    const uint32_t v_hi = v_lo ^ 32u;
    uint32_t pa1[4];
    uint32_t b[2][4];
    float e0 = 0.f, e1 = 0.f;
    ldsm4(b[0], v_lo);
#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      const int cur = dp & 1;
      if (dp + 1 < 8) ldsm4(b[cur ^ 1], v_lo + uint32_t((dp + 1) * 16 * tile));
      else ldsm4(b[cur ^ 1], v_hi);
      mma_u8s8(oi[2 * dp], pa0, b[cur][0], b[cur][1]);
      if (dp == 0) {
        e0 = ex2_pinned(fmaf(t[4][0], qs[0], ref0));
        e1 = ex2_pinned(fmaf(t[4][1], qs[0], ref0));
      } else if (dp == 1) {
        const float e2 = ex2_pinned(fmaf(t[5][0], qs[0], ref0)), e3 = ex2_pinned(fmaf(t[5][1], qs[0], ref0));
        pa1[0] = pack_u8(e0, e1, e2, e3);
      } else if (dp == 2) {
        e0 = ex2_pinned(fmaf(t[4][2], qs[1], ref1));
        e1 = ex2_pinned(fmaf(t[4][3], qs[1], ref1));
      } else if (dp == 3) {
        const float e2 = ex2_pinned(fmaf(t[5][2], qs[1], ref1)), e3 = ex2_pinned(fmaf(t[5][3], qs[1], ref1));
        pa1[1] = pack_u8(e0, e1, e2, e3);
      } else if (dp == 4) {
        e0 = ex2_pinned(fmaf(t[6][0], qs[0], ref0));
        e1 = ex2_pinned(fmaf(t[6][1], qs[0], ref0));
      } else if (dp == 5) {
        const float e2 = ex2_pinned(fmaf(t[7][0], qs[0], ref0)), e3 = ex2_pinned(fmaf(t[7][1], qs[0], ref0));
        pa1[2] = pack_u8(e0, e1, e2, e3);
      } else if (dp == 6) {
        e0 = ex2_pinned(fmaf(t[6][2], qs[1], ref1));
        e1 = ex2_pinned(fmaf(t[6][3], qs[1], ref1));
      } else {
        const float e2 = ex2_pinned(fmaf(t[7][2], qs[1], ref1)), e3 = ex2_pinned(fmaf(t[7][3], qs[1], ref1));
        pa1[3] = pack_u8(e0, e1, e2, e3);
      }
      mma_u8s8(oi[2 * dp + 1], pa0, b[cur][2], b[cur][3]);
    }
    unsigned s0 = __dp4a(pa0[0], 0x01010101u, __dp4a(pa0[2], 0x01010101u, 0u));
    unsigned s1 = __dp4a(pa0[1], 0x01010101u, __dp4a(pa0[3], 0x01010101u, 0u));
    s0 = __dp4a(pa1[0], 0x01010101u, __dp4a(pa1[2], 0x01010101u, s0));
    s1 = __dp4a(pa1[1], 0x01010101u, __dp4a(pa1[3], 0x01010101u, s1));
    l[0] += float(s0);
    l[1] += float(s1);
#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      const int cur = dp & 1;
      if (dp + 1 < 8) ldsm4(b[cur ^ 1], v_hi + uint32_t((dp + 1) * 16 * tile));
      mma_u8s8(oi[2 * dp], pa1, b[cur][0], b[cur][1]);
      mma_u8s8(oi[2 * dp + 1], pa1, b[cur][2], b[cur][3]);
    }
  }

  __device__ __forceinline__ static void pv_accum_i32_cold(const float (&t)[8][4], const float (&qs)[2],
                                                           const float (&m)[2], const float (&top)[2], uint32_t v,
                                                           int lane, float (&l)[2], int (&oi)[16][4],
                                                           uint32_t (&pa0)[4]) {
    const bool c0 = top[0] <= m[0] - k_cold_tail_gap, c1 = top[1] <= m[1] - k_cold_tail_gap;
    const float r0 = c0 ? (shift - m[0] + k_cold_tail_shift) : (shift - m[0]);
    const float r1 = c1 ? (shift - m[1] + k_cold_tail_shift) : (shift - m[1]);
    uint32_t pa1[4];
    pack_half0(t, qs, r0, r1, pa0);
    pack_half1(t, qs, r0, r1, pa1);
    unsigned cs0 = __dp4a(pa0[0], 0x01010101u, __dp4a(pa0[2], 0x01010101u, 0u));
    unsigned cs1 = __dp4a(pa0[1], 0x01010101u, __dp4a(pa0[3], 0x01010101u, 0u));
    cs0 = __dp4a(pa1[0], 0x01010101u, __dp4a(pa1[2], 0x01010101u, cs0));
    cs1 = __dp4a(pa1[1], 0x01010101u, __dp4a(pa1[3], 0x01010101u, cs1));
    l[0] = fmaf(float(cs0), c0 ? k_cold_tail_inv_scale : 1.f, l[0]);
    l[1] = fmaf(float(cs1), c1 ? k_cold_tail_inv_scale : 1.f, l[1]);
    // Release score live ranges before double-buffered V tile loads.
    __syncwarp();
    const uint32_t v0 = v + swizzle64(lane & 7, lane >> 3);
    uint32_t b[2][4];
    ldsm4(b[0], v0);
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int cur = nt & 1;
      if (nt + 1 < 16) ldsm4(b[cur ^ 1], v0 + uint32_t((nt + 1) * 8 * tile));
      int d[4] = {0, 0, 0, 0};
      mma_u8s8(d, pa0, b[cur][0], b[cur][1]);
      mma_u8s8(d, pa1, b[cur][2], b[cur][3]);
      oi[nt][0] += c0 ? ((d[0] + 32) >> 6) : d[0];
      oi[nt][1] += c0 ? ((d[1] + 32) >> 6) : d[1];
      oi[nt][2] += c1 ? ((d[2] + 32) >> 6) : d[2];
      oi[nt][3] += c1 ? ((d[3] + 32) >> 6) : d[3];
    }
  }

  __device__ static float2 v_scale2(const DenseOperands& ops, int h, int dim) {
    return *reinterpret_cast<const float2*>(ops.v_scale + h * head_dim + dim);
  }
};

__device__ __forceinline__ void scores_ex2_pack_f16(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4],
                                                    const float (&qs)[2], const float (&m)[2], int lane,
                                                    uint32_t (&a)[4][4], float (&sum)[2]) {
  const int c = 2 * (lane & 3);
  const float ref0 = -m[0], ref1 = -m[1];
  sum[0] = sum[1] = 0.f;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int s[4] = {0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b[4];
      ldsm4(b, kt + swizzle_xor8(nt * 8 + (lane & 7), 4 * kp + (lane >> 3), head_dim));
      mma_s8(s, qa[2 * kp], b[0], b[1]);
      mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
    }
    const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
    const float v0 = ex2(fmaf(fmaf(s32_to_f32_biased(s[0]), kq.x, kq.y), qs[0], ref0));
    const float v1 = ex2(fmaf(fmaf(s32_to_f32_biased(s[1]), kq.z, kq.w), qs[0], ref0));
    const float v2 = ex2(fmaf(fmaf(s32_to_f32_biased(s[2]), kq.x, kq.y), qs[1], ref1));
    const float v3 = ex2(fmaf(fmaf(s32_to_f32_biased(s[3]), kq.z, kq.w), qs[1], ref1));
    sum[0] += v0 + v1;
    sum[1] += v2 + v3;
    const int kk = nt >> 1, off = (nt & 1) << 1;
    a[kk][off] = pack_f16(v0, v1);
    a[kk][off + 1] = pack_f16(v2, v3);
  }
}

__device__ __forceinline__ void scores_track_max(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4],
                                                 const float (&qs)[2], float (&m)[2], float (&l)[2], float (&o)[16][4],
                                                 int lane) {
  const int c = 2 * (lane & 3);
  float top[2] = {-3e38f, -3e38f};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int s[4] = {0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b[4];
      ldsm4(b, kt + swizzle_xor8(nt * 8 + (lane & 7), 4 * kp + (lane >> 3), head_dim));
      mma_s8(s, qa[2 * kp], b[0], b[1]);
      mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
    }
    const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
    top[0] = fmaxf(top[0], fmaf(s32_to_f32_biased(s[0]), kq.x, kq.y));
    top[0] = fmaxf(top[0], fmaf(s32_to_f32_biased(s[1]), kq.z, kq.w));
    top[1] = fmaxf(top[1], fmaf(s32_to_f32_biased(s[2]), kq.x, kq.y));
    top[1] = fmaxf(top[1], fmaf(s32_to_f32_biased(s[3]), kq.z, kq.w));
  }
  bool up[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * qs[r];
    up[r] = top[r] > m[r];
  }
  if (__any_sync(0xffffffffu, up[0] || up[1])) apply_max_rescale(top, up, m, l, o);
}

template <class Pv, int warps, int stages>
__global__ void __launch_bounds__(warps * 32, (min_ctas<Pv, warps, stages>)) attend_dense(const Params p) {
  using S = Smem<Pv, stages>;
  constexpr int threads = warps * 32, block_rows = warps * 16;
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31;
  const uint32_t base = to_smem(smem);

  static_assert(threads % 128 == 0, "the copy offsets assume a multiple of 128 threads");
  static_assert(block_rows * head_dim + block_rows * int(sizeof(float)) <= S::bytes,
                "q8 + qscale must fit inside stage smem");

  tela::kernels::pdl_wait();

  if constexpr (std::is_same_v<Pv, PvF16>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (warps == 12) return;
#endif
    uint32_t qa[4][4];
    float qs[2];
    if (!load_q_stage<warps, false, true>(p, smem, int(blockIdx.y), detail::kv_head_of(p, int(blockIdx.y)),
                                          int(blockIdx.x) * block_rows + (tid >> 5) * 16, tid >> 5, lane, lane >> 2, qa,
                                          qs, reinterpret_cast<float*>(smem + S::sink_off) + (tid >> 5) * 16))
      return;
    const bool live0 = qs[0] >= 0.f, live1 = qs[1] >= 0.f;
    float m[2] = {live0 ? -INFINITY : 1e30f, live1 ? -INFINITY : 1e30f};
    float l[2] = {0.f, 0.f};
    qs[0] = fmaxf(qs[0], 0.f);
    qs[1] = fmaxf(qs[1], 0.f);

    const int kv_h0 = detail::kv_head_of(p, int(blockIdx.y));
    const std::size_t t0 = std::size_t(kv_h0) * p.tiles + std::size_t(p.tiles - 1);
    const char* ksrc = reinterpret_cast<const char*>(p.ops.k) + t0 * k_bytes + 16 * tid;
    const char* vsrc = static_cast<const char*>(p.ops.v) + t0 * Pv::v_bytes + 16 * tid;
    const float2* ksg = p.ops.k_scale + t0 * tile;
    const uint32_t kdst = swizzle_xor8(tid >> 3, tid & 7, head_dim), vdst = k_bytes + Pv::v_dst(tid);
    auto issue = [&](int slot) {
      constexpr int kc = k_bytes / 16, vc = Pv::v_bytes / 16;
      const uint32_t st = base + slot * S::stage;
#pragma unroll
      for (int n = 0; n < (kc + threads - 1) / threads; ++n)
        if (kc % threads == 0 || tid + n * threads < kc)
          cp_async16(st + kdst + 16 * threads * n, ksrc + 16 * threads * n);
#pragma unroll
      for (int n = 0; n < (vc + threads - 1) / threads; ++n)
        if (vc % threads == 0 || tid + n * threads < vc)
          cp_async16(st + vdst + 16 * threads * n, vsrc + 16 * threads * n);
      if (tid < tile * 8 / 16) cp_async16(base + S::scales + slot * S::per_stage + 16 * tid, ksg + 2 * tid);
      ksrc -= k_bytes;
      vsrc -= Pv::v_bytes;
      ksg -= tile;
    };
#pragma unroll
    for (int j = 0; j < stages - 1; ++j) {
      if (j < p.tiles) issue(j);
      cp_commit();
    }
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    int slot = 0, next = stages - 1;
    for (int j = 0; j < p.tiles; ++j) {
      cp_wait<stages - 2>();
      __syncthreads();
      if (j + stages - 1 < p.tiles) issue(next);
      cp_commit();
      next = next + 1 == stages ? 0 : next + 1;
      const uint32_t kt = base + slot * S::stage;
      const float2* ks = reinterpret_cast<const float2*>(smem + S::scales + slot * S::per_stage);
      slot = slot + 1 == stages ? 0 : slot + 1;
      uint32_t a[4][4];
      float sum[2];
      scores_ex2_pack_f16(kt, ks, qa, qs, m, lane, a, sum);
      if (__any_sync(0xffffffffu, !(sum[0] <= Pv::limit && sum[1] <= Pv::limit))) {
        scores_track_max(kt, ks, qa, qs, m, l, o, lane);
        scores_ex2_pack_f16(kt, ks, qa, qs, m, lane, a, sum);
      }
      if (__any_sync(0xffffffffu, (live0 && sum[0] > p.pv_eps) || (live1 && sum[1] > p.pv_eps))) {
        l[0] += sum[0];
        l[1] += sum[1];
        Pv::accumulate_packed(a, kt + k_bytes, lane, o);
      }
    }
    cp_wait<0>();
    tela::kernels::pdl_launch_dependents();
    const int h_ep = int(blockIdx.y), warp_ep = int(threadIdx.x) >> 5, lane_ep = int(threadIdx.x) & 31;
    const int gid_ep = lane_ep >> 2, row0_ep = int(blockIdx.x) * block_rows + warp_ep * 16;
    const bool has_sinks = (p.sinks != nullptr);
    const float* qsink_ep = reinterpret_cast<const float*>(smem + S::sink_off) + warp_ep * 16;
    const float sink0 = has_sinks ? qsink_ep[gid_ep] : 0.f;
    const float sink1 = has_sinks ? qsink_ep[gid_ep + 8] : 0.f;
    store_dense_output<true, false>(o, l, row0_ep, gid_ep, lane_ep & 3, h_ep, p.rows, p.src.queries, p.out_heads,
                                    p.order, p.out,
                                    [&](int d) { return Pv::v_scale2(p.ops, detail::kv_head_of(p, h_ep), d); }, nullptr,
                                    has_sinks, m[0], m[1], sink0, sink1, Pv::shift);
    return;
  }

  int* meta = reinterpret_cast<int*>(smem + S::bytes);
  if (tid == 0) meta[0] = int(blockIdx.x);
  __syncthreads();
  const std::uint64_t pol_kv = tela::l2::policy<tela::l2::Evict::last>();

  while (meta[0] < p.total_tiles) {
    if (tid == 0) {
      std::uint32_t h_u = 0u, qb_u = 0u;
      p.q_blocks_div.divmod(std::uint32_t(meta[0]), h_u, qb_u);
      meta[1] = int(h_u);
      meta[2] = int(qb_u) * block_rows;
      meta[3] = detail::kv_head_of(p, int(h_u));
    }
    __syncthreads();
    const int h_init = meta[1], kv_h_init = meta[3], warp_init = tid >> 5, row0_init = meta[2] + warp_init * 16;

    uint32_t qa[4][4];
    float qs[2];
    if (!load_q_stage<warps, true, true>(p, smem, h_init, kv_h_init, row0_init, warp_init, lane, lane >> 2, qa, qs,
                                         reinterpret_cast<float*>(smem + S::sink_off) + warp_init * 16)) {
      const int next_tile = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, &meta[0], tid);
      if (next_tile >= p.total_tiles) tela::kernels::pdl_launch_dependents();
      continue;
    }
    const bool has_sinks = (p.sinks != nullptr);
    const bool live0 = qs[0] >= 0.f, live1 = qs[1] >= 0.f;
    float m[2] = {live0 ? -INFINITY : 1e30f, live1 ? -INFINITY : 1e30f};
    float l[2] = {0.f, 0.f};
    qs[0] = fmaxf(qs[0], 0.f);
    qs[1] = fmaxf(qs[1], 0.f);

    int tile_off = kv_h_init * p.tiles + (p.reverse_kv ? (p.tiles - 1) : 0);
    auto issue = [&](int slot) {
      constexpr int kc = k_bytes / 16, vc = Pv::v_bytes / 16;
      const std::size_t toff = std::size_t(tile_off);
      const char* ksrc = reinterpret_cast<const char*>(p.ops.k) + toff * k_bytes + 16 * tid;
      const char* vsrc = static_cast<const char*>(p.ops.v) + toff * Pv::v_bytes + 16 * tid;
      const float2* ksg = p.ops.k_scale + toff * tile;
      const uint32_t st = base + slot * S::stage;
      const uint32_t kdst = swizzle_xor8(tid >> 3, tid & 7, head_dim);
      const uint32_t vdst = k_bytes + Pv::v_dst(tid);
#pragma unroll
      for (int n = 0; n < (kc + threads - 1) / threads; ++n)
        if (kc % threads == 0 || tid + n * threads < kc)
          tela::l2::cp_async16_hint<tela::l2::Evict::last, 128>(st + kdst + 16 * threads * n,
                                                                ksrc + 16 * threads * n, pol_kv);
#pragma unroll
      for (int n = 0; n < (vc + threads - 1) / threads; ++n)
        if (vc % threads == 0 || tid + n * threads < vc)
          tela::l2::cp_async16_hint<tela::l2::Evict::last, 128>(st + vdst + 16 * threads * n,
                                                                vsrc + 16 * threads * n, pol_kv);
      if (tid < tile * 8 / 16)
        tela::l2::cp_async16_hint<tela::l2::Evict::last, 128>(base + S::scales + slot * S::per_stage + 16 * tid,
                                                              ksg + 2 * tid, pol_kv);
      tile_off += p.reverse_kv ? -1 : 1;
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int j = 0; j < stages - 1; ++j) {
      if (j < p.tiles) issue(j);
      cp_commit();
    }

    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;

    uint32_t o16[16][2];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o16[nt][0] = o16[nt][1] = 0u;
    int acc_n = 0;
    int slot = 0, next = stages - 1;
    for (int j = 0; j < p.tiles; ++j) {
      const int cur_slot = (stages == 2) ? (j & 1) : slot;
      const int nxt_slot = (stages == 2) ? (cur_slot ^ 1) : next;
      cp_wait<stages - 2>();
      __syncthreads();
      if (j + stages - 1 < p.tiles) issue(nxt_slot);
      cp_commit();
      if constexpr (stages != 2) {
        slot = slot + 1 == stages ? 0 : slot + 1;
        next = next + 1 == stages ? 0 : next + 1;
      }
      const uint32_t kt = base + cur_slot * S::stage;
      const uint32_t ks_s = base + S::scales + cur_slot * S::per_stage;
      detail::process_fp8_tile(kt, ks_s, qa, qs, p.pv_tau, lane, m, l, o, o16, acc_n);
    }
    if (acc_n > 0) flush_f16(o16, o);
    cp_wait<0>();
    const int warp_ep = tid >> 5, gid_ep = lane >> 2;
    const float* qsink_ep = reinterpret_cast<const float*>(smem + S::sink_off) + warp_ep * 16;
    const float sink0 = has_sinks ? qsink_ep[gid_ep] : 0.f;
    const float sink1 = has_sinks ? qsink_ep[gid_ep + 8] : 0.f;
    const volatile int* mv = meta;
    const int h_ep = mv[1], row0_ep = mv[2] + warp_ep * 16, kv_h_ep = mv[3];
    const int next_tile = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, &meta[0], tid);
    if (next_tile >= p.total_tiles) tela::kernels::pdl_launch_dependents();
    store_dense_output<true, false, true>(o, l, row0_ep, gid_ep, lane & 3, h_ep, p.rows, p.src.queries, p.out_heads,
                                          p.order, p.out, [&](int d) { return Pv::v_scale2(p.ops, kv_h_ep, d); },
                                          nullptr, has_sinks, m[0], m[1], sink0, sink1, Pv::shift);
    if (next_tile < p.total_tiles) __syncthreads();
  }
}

template <int warps, int stages>
__global__ void __launch_bounds__(warps * 32, (min_ctas<PvInt8, warps, stages>)) attend_dense_int8(const Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  // sm_120+ dispatches Path::mma_int8 12-warp shapes to 8-warp (246 regs) so CUDA 12.8 stays spill-free.
  if constexpr (warps == 12) return;
#endif
  using S = Smem<PvInt8, stages>;
  constexpr int threads = warps * 32, block_rows = warps * 16;
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31;
  const uint32_t base = to_smem(smem);

  static_assert(threads % 128 == 0, "the copy offsets assume a multiple of 128 threads");
  static_assert(block_rows * head_dim + block_rows * int(sizeof(float)) <= S::bytes,
                "q8 + qscale must fit inside stage smem");

  tela::kernels::pdl_wait();

  uint32_t qa[4][4];
  float qs[2];
  if (!load_q_stage<warps, false, true>(p, smem, int(blockIdx.y), detail::kv_head_of(p, int(blockIdx.y)),
                                        int(blockIdx.x) * block_rows + (tid >> 5) * 16, tid >> 5, lane, lane >> 2, qa,
                                        qs, reinterpret_cast<float*>(smem + S::sink_off) + (tid >> 5) * 16))
    return;
  const bool has_sinks = (p.sinks != nullptr);
  const bool live0 = qs[0] >= 0.f, live1 = qs[1] >= 0.f;
  float m[2] = {live0 ? -INFINITY : 1e30f, live1 ? -INFINITY : 1e30f};
  float l[2] = {0.f, 0.f};
  qs[0] = fmaxf(qs[0], 0.f);
  qs[1] = fmaxf(qs[1], 0.f);

  const int kv_h0 = detail::kv_head_of(p, int(blockIdx.y));
  const std::size_t t0 = std::size_t(kv_h0) * p.tiles + std::size_t(p.tiles - 1);
  const char* ksrc = reinterpret_cast<const char*>(p.ops.k) + t0 * k_bytes + 16 * tid;
  const char* vsrc = static_cast<const char*>(p.ops.v) + t0 * PvInt8::v_bytes + 16 * tid;
  const float2* ksg = p.ops.k_scale + t0 * tile;
  const uint32_t kdst = swizzle_xor8(tid >> 3, tid & 7, head_dim), vdst = k_bytes + PvInt8::v_dst(tid);
  auto issue = [&](int slot) {
    constexpr int kc = k_bytes / 16, vc = PvInt8::v_bytes / 16;
    const uint32_t st = base + slot * S::stage;
#pragma unroll
    for (int n = 0; n < (kc + threads - 1) / threads; ++n)
      if (kc % threads == 0 || tid + n * threads < kc)
        cp_async16(st + kdst + 16 * threads * n, ksrc + 16 * threads * n);
#pragma unroll
    for (int n = 0; n < (vc + threads - 1) / threads; ++n)
      if (vc % threads == 0 || tid + n * threads < vc)
        cp_async16(st + vdst + 16 * threads * n, vsrc + 16 * threads * n);
    if (tid < tile * 8 / 16) cp_async16(base + S::scales + slot * S::per_stage + 16 * tid, ksg + 2 * tid);
    ksrc -= k_bytes;
    vsrc -= PvInt8::v_bytes;
    ksg -= tile;
  };
#pragma unroll
  for (int j = 0; j < stages - 1; ++j) {
    if (j < p.tiles) issue(j);
    cp_commit();
  }

  int oi[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) oi[nt][0] = oi[nt][1] = oi[nt][2] = oi[nt][3] = 0;
  float cur_gain = 1.f;
  int slot = 0;
  for (int j = 0; j < p.tiles; ++j) {
    const int cur_slot = (stages == 2) ? (j & 1) : slot;
    const int nxt_slot = (stages == 2) ? (cur_slot ^ 1) : (slot == 0 ? stages - 1 : slot - 1);
    cp_wait<stages - 2>();
    __syncthreads();
    if (j + stages - 1 < p.tiles) issue(nxt_slot);
    cp_commit();
    if constexpr (stages != 2) {
      slot = slot + 1 == stages ? 0 : slot + 1;
    }
    const uint32_t kt = base + cur_slot * S::stage;
    const float2* ks = reinterpret_cast<const float2*>(smem + S::scales + cur_slot * S::per_stage);
    float t[8][4], top[2];
    uint32_t pa0[4];
    PvInt8::qk_spec(kt, ks, qa, qs, m, lane, t, top, pa0);
    reduce_top(top, qs);
    if (!__any_sync(0xffffffffu, top[0] > m[0] + p.pv_tau || top[1] > m[1] + p.pv_tau)) continue;
    const float tg =
        p.ops.v_tile_scale
            ? p.ops.v_tile_scale[std::size_t(detail::kv_head_of(p, int(blockIdx.y))) * p.tiles + std::size_t(p.tiles - 1 - j)]
            : 1.f;
    const float abs_tg = fabsf(tg);
    const bool up[2] = {top[0] > m[0], top[1] > m[1]};
    const bool hi_l0 = l[0] > PvInt8::k_l_rescale_limit, hi_l1 = l[1] > PvInt8::k_l_rescale_limit;
    if (__any_sync(0xffffffffu, up[0] || up[1] || hi_l0 || hi_l1)) {
      unsigned over = (hi_l0 ? 1u : 0u) | (hi_l1 ? 2u : 0u);
      over |= __shfl_xor_sync(0xffffffffu, over, 1);
      over |= __shfl_xor_sync(0xffffffffu, over, 2);
      const bool over0 = (over & 1u) != 0u, over1 = (over & 2u) != 0u;
      const float a0 = up[0] ? (over0 ? 0.25f * ex2(m[0] - top[0]) : ex2(m[0] - top[0])) : (over0 ? 0.25f : 1.f);
      const float a1 = up[1] ? (over1 ? 0.25f * ex2(m[1] - top[1]) : ex2(m[1] - top[1])) : (over1 ? 0.25f : 1.f);
      m[0] = (up[0] ? top[0] : m[0]) + (over0 ? 2.0f : 0.f);
      m[1] = (up[1] ? top[1] : m[1]) + (over1 ? 2.0f : 0.f);
      l[0] *= a0;
      l[1] *= a1;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        oi[nt][0] = __float2int_rn(float(oi[nt][0]) * a0);
        oi[nt][1] = __float2int_rn(float(oi[nt][1]) * a0);
        oi[nt][2] = __float2int_rn(float(oi[nt][2]) * a1);
        oi[nt][3] = __float2int_rn(float(oi[nt][3]) * a1);
      }
      PvInt8::pack_half0(t, qs, PvInt8::shift - m[0], PvInt8::shift - m[1], pa0);
    }
    const bool cold_tail =
        __any_sync(0xffffffffu, (top[0] > m[0] + p.pv_tau && top[0] <= m[0] - PvInt8::k_cold_tail_gap) ||
                                    (top[1] > m[1] + p.pv_tau && top[1] <= m[1] - PvInt8::k_cold_tail_gap));
    if (!cold_tail && tg > 0.f && abs_tg == cur_gain) {
      PvInt8::pv_accum_i32(t, qs, m, kt + k_bytes, lane, l, oi, pa0);
    } else if (tg > 0.f && abs_tg == cur_gain) {
      PvInt8::pv_accum_i32_cold(t, qs, m, top, kt + k_bytes, lane, l, oi, pa0);
    } else {
      const float v_ratio = abs_tg / cur_gain;
      if (v_ratio > 1.f) {
        int max_oi = 0;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
          max_oi = max(max_oi, max(max(abs(oi[nt][0]), abs(oi[nt][1])), max(abs(oi[nt][2]), abs(oi[nt][3]))));
        }
        const float eff_v = fmaxf(ex2(top[0] - m[0]), ex2(top[1] - m[1])) * v_ratio;
        if (__any_sync(0xffffffffu, float(max_oi) + PvInt8::k_max_tile_pv * eff_v > PvInt8::k_oi_rescale_limit)) {
          const float inv_r = cur_gain / abs_tg;
#pragma unroll
          for (int nt = 0; nt < 16; ++nt) {
            oi[nt][0] = __float2int_rn(float(oi[nt][0]) * inv_r);
            oi[nt][1] = __float2int_rn(float(oi[nt][1]) * inv_r);
            oi[nt][2] = __float2int_rn(float(oi[nt][2]) * inv_r);
            oi[nt][3] = __float2int_rn(float(oi[nt][3]) * inv_r);
          }
          cur_gain = abs_tg;
        }
      }
      const float rf0 = fmaxf(m[0] - 20.f, top[0]), rf1 = fmaxf(m[1] - 20.f, top[1]);
      const float g0 = ex2(rf0 - m[0]), g1 = ex2(rf1 - m[1]);
      const float r0 = PvInt8::shift - rf0, r1 = PvInt8::shift - rf1;
      uint32_t pa1[4];
      PvInt8::pack_half0(t, qs, r0, r1, pa0);
      PvInt8::pack_half1(t, qs, r0, r1, pa1);
      unsigned cs0 = __dp4a(pa0[0], 0x01010101u, __dp4a(pa0[2], 0x01010101u, 0u));
      unsigned cs1 = __dp4a(pa0[1], 0x01010101u, __dp4a(pa0[3], 0x01010101u, 0u));
      cs0 = __dp4a(pa1[0], 0x01010101u, __dp4a(pa1[2], 0x01010101u, cs0));
      cs1 = __dp4a(pa1[1], 0x01010101u, __dp4a(pa1[3], 0x01010101u, cs1));
      l[0] = fmaf(float(cs0), g0, l[0]);
      l[1] = fmaf(float(cs1), g1, l[1]);
      const uint32_t v0 = kt + k_bytes + swizzle64(lane & 7, lane >> 3);
      const int kv_c = detail::kv_head_of(p, int(blockIdx.y));
      const float* vp_tile = (tg < 0.f) ? (p.ops.v_peak + (std::size_t(kv_c) * p.tiles + std::size_t(p.tiles - 1 - j)) * head_dim)
                                        : nullptr;
      const float inv_cg = 1.f / cur_gain;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        uint32_t b[4];
        ldsm4(b, v0 + uint32_t(nt * 8 * tile));
        int d[4] = {0, 0, 0, 0};
        mma_u8s8(d, pa0, b[0], b[1]);
        mma_u8s8(d, pa1, b[2], b[3]);
        float sx = inv_cg, sy = inv_cg;
        if (vp_tile) {
          const int ch = nt * 8 + 2 * (lane & 3);
          const float2 vp = *reinterpret_cast<const float2*>(vp_tile + ch);
          const float2 vs = PvInt8::v_scale2(p.ops, kv_c, ch);
          sx *= vp.x / vs.x;
          sy *= vp.y / vs.y;
        }
        oi[nt][0] += __float2int_rn(float(d[0]) * g0 * sx);
        oi[nt][1] += __float2int_rn(float(d[1]) * g0 * sy);
        oi[nt][2] += __float2int_rn(float(d[2]) * g1 * sx);
        oi[nt][3] += __float2int_rn(float(d[3]) * g1 * sy);
        // Fence prevents ptxas from hoisting cold-path ldsm4 live ranges across the hot K-loop.
        __syncwarp();
      }
    }
  }
  cp_wait<0>();
  tela::kernels::pdl_launch_dependents();
  float o[16][4];
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    o[nt][0] = float(oi[nt][0]);
    o[nt][1] = float(oi[nt][1]);
    o[nt][2] = float(oi[nt][2]);
    o[nt][3] = float(oi[nt][3]);
  }
  const int h_ep = int(blockIdx.y);
  const int kv_h_ep = detail::kv_head_of(p, h_ep);
  const int warp_ep = int(threadIdx.x) >> 5;
  const int row0_ep = int(blockIdx.x) * block_rows + warp_ep * 16;
  const int lane_ep = int(threadIdx.x) & 31;
  const int gid_ep = lane_ep >> 2;
  const float* qsink_ep = reinterpret_cast<const float*>(smem + S::sink_off) + warp_ep * 16;
  const float sink0 = has_sinks ? qsink_ep[gid_ep] : 0.f;
  const float sink1 = has_sinks ? qsink_ep[gid_ep + 8] : 0.f;
  store_dense_output<true, false>(
      o, l, row0_ep, gid_ep, lane_ep & 3, h_ep, p.rows, p.src.queries, p.out_heads, p.order, p.out,
      [&](int d) {
        const float2 vs = PvInt8::v_scale2(p.ops, kv_h_ep, d);
        return make_float2(vs.x * cur_gain, vs.y * cur_gain);
      },
      nullptr, has_sinks, m[0], m[1], sink0, sink1, PvInt8::shift);
}

template <class Pv, int warps, int stages>
void launch(Params p, bool allow_tma, cudaStream_t stream) {
  if constexpr (std::is_same_v<Pv, PvFp8> && warps == 4 && stages == 2) {
    if (allow_tma && tela::kernels::device_has_fp4() && detail::try_launch_dense_fp8_tma_120a(p, stream)) return;
  }
  (void)allow_tma;
  constexpr int bytes = Smem<Pv, stages>::sink_off + warps * 16 * int(sizeof(float));
  p.q_blocks = div_up(detail::active_dense_rows(p), warps * 16);
  p.total_tiles = p.q_blocks * p.heads;
  p.q_blocks_div = tela::kernels::FastDiv::make(std::uint32_t(p.q_blocks));
  if (p.total_tiles <= 0) return;
  if constexpr (std::is_same_v<Pv, PvInt8>) {
    configure_smem<attend_dense_int8<warps, stages>>(bytes);
    const dim3 grid(std::uint32_t(p.q_blocks), std::uint32_t(p.heads));
    CUDA_CHECK(tela::kernels::pdl_launch(attend_dense_int8<warps, stages>, grid, dim3(warps * 32), bytes, stream,
                                         tela::kernels::device_supports_pdl(), p));
  } else {
    configure_smem<attend_dense<Pv, warps, stages>>(bytes);
    if constexpr (std::is_same_v<Pv, PvF16>) {
      const dim3 grid(std::uint32_t(p.q_blocks), std::uint32_t(p.heads));
      CUDA_CHECK(tela::kernels::pdl_launch(attend_dense<Pv, warps, stages>, grid, dim3(warps * 32), bytes, stream,
                                           tela::kernels::device_supports_pdl(), p));
    } else {
      const int max_ctas = tela::kernels::device_sm_count() * min_ctas<Pv, warps, stages>;
      dim3 grid(std::uint32_t(p.total_tiles));
      if (p.ops.k_sum != nullptr && max_ctas > 0 && p.total_tiles > max_ctas) {
        p.tile_counter = reinterpret_cast<std::uint32_t*>(p.ops.k_sum);
        CUDA_CHECK(cudaMemsetAsync(p.tile_counter, 0, sizeof(std::uint32_t), stream));
        grid = dim3(std::uint32_t(max_ctas));
      } else {
        p.tile_counter = nullptr;
      }
      CUDA_CHECK(tela::kernels::pdl_launch(attend_dense<Pv, warps, stages>, grid, dim3(warps * 32), bytes, stream,
                                           tela::kernels::device_supports_pdl(), p));
    }
  }
}

}

#if !defined(TELA_HAVE_SM120_ARCH)
Shape pick_fp4_shape_120a(const Device&, Fp4PvMode) { return Shape{8, 3}; }
void prepare_dense_fp4_120a(const Source&, const std::int32_t*, int, int, const DenseOperands&, Fp4PvMode, cudaStream_t,
                            bool) {
  throw std::runtime_error("mma_fp4 requires a build with Blackwell sm_120/sm_121 support");
}
void run_dense_fp4_120a(const Source&, const std::int32_t*, int, int, const DenseOperands&, Shape, Fp4PvMode,
                        __nv_bfloat16*, cudaStream_t, int, int, bool, int, const float*) {
  throw std::runtime_error("mma_fp4 requires a build with Blackwell sm_120/sm_121 support");
}
void repack_dense_int8_to_fp4_120a(const DenseOperands&, int, int, cudaStream_t) {
  throw std::runtime_error("mma_fp4 requires a build with Blackwell sm_120/sm_121 support");
}
#endif

Shape pick_shape(Path path, const Device& device) {
  switch (path) {
    case Path::mma_int8_f16:
      return device.smem_per_sm >= Smem<PvF16, 3>::total_bytes + 1024 ? Shape{12, 3} : Shape{12, 2};
    case Path::mma_fp8:
      if (device.smem_per_sm >= 2 * (Smem<PvFp8, 2>::total_bytes + 1024)) return Shape{4, 2};
      return device.smem_per_sm >= Smem<PvFp8, 3>::total_bytes + 1024 ? Shape{8, 3} : Shape{4, 2};
    case Path::mma_int8:
      if (device.has_fp4) return Shape{8, 3};
      return device.smem_per_sm >= Smem<PvInt8, 3>::total_bytes + 1024 ? Shape{12, 3} : Shape{12, 2};
    case Path::mma_fp4:
      return pick_fp4_shape_120a(device, k_default_fp4_pv_mode);
  }
  return Shape{8, 3};
}

template <class Pv>
void dispatch(const Params& p, Shape shape, bool allow_tma, cudaStream_t stream) {
  switch (shape.warps * 10 + shape.stages) {
    case 42:
      if constexpr (!std::is_same_v<Pv, PvF16>) return launch<Pv, 4, 2>(p, allow_tma, stream);
      break;
    case 43: return launch<Pv, 4, 3>(p, allow_tma, stream);
    case 82: return launch<Pv, 8, 2>(p, allow_tma, stream);
    case 83: return launch<Pv, 8, 3>(p, allow_tma, stream);
    case 122:
      if constexpr (!Pv::has_f16_buf) {
        if (tela::kernels::device_cc() >= 120) return launch<Pv, 8, 2>(p, allow_tma, stream);
        return launch<Pv, 12, 2>(p, allow_tma, stream);
      }
      return launch<Pv, 4, 2>(p, allow_tma, stream);
    case 123:
      if constexpr (!Pv::has_f16_buf) {
        if (tela::kernels::device_cc() >= 120) return launch<Pv, 8, 3>(p, allow_tma, stream);
        return launch<Pv, 12, 3>(p, allow_tma, stream);
      }
      return launch<Pv, 4, 2>(p, allow_tma, stream);
  }
  throw std::runtime_error("dense attention: no kernel for " + std::to_string(shape.warps) + " warps x " +
                           std::to_string(shape.stages) + " stages");
}

void run_dense_kernel(DenseKernel kernel, const Source& src, const std::int32_t* order, int rows, int heads,
                      const DenseOperands& ops, Shape shape, __nv_bfloat16* out, cudaStream_t stream, int out_heads,
                      int kv_rows, int kv_heads, const float* sinks, bool center_v) {
  const int eff_out_heads = out_heads > 0 ? out_heads : heads;
  const int eff_kv = kv_rows > 0 ? kv_rows : rows;
  const int eff_kv_heads = kv_heads > 0 ? kv_heads : heads;
  if (eff_kv_heads <= 0 || (heads % eff_kv_heads) != 0)
    throw std::runtime_error("dense attention: heads must be divisible by kv_heads");
  auto make_params = [&](float pv_tau) {
    const float pv_eps = pv_tau > -120.f ? std::exp2(pv_tau) : 0.f;
    return Params{src, order, ops, rows, div_up(eff_kv, tile), heads, eff_out_heads, eff_kv_heads, out, sinks, pv_tau,
                  pv_eps, true, nullptr, 0, 0, {},
                  tela::kernels::FastDiv::make(std::uint32_t(heads / eff_kv_heads))};
  };
  switch (kernel) {
    case DenseKernel::none:
      throw std::runtime_error("dense attention: unsupported kernel configuration");
    case DenseKernel::int8_f16:
      return dispatch<PvF16>(make_params(PvF16::pv_tau), shape, false, stream);
    case DenseKernel::fp8:
      return dispatch<PvFp8>(make_params(PvFp8::pv_tau), shape, false, stream);
    case DenseKernel::fp8_tma_120a:
      return dispatch<PvFp8>(make_params(PvFp8::pv_tau), shape, true, stream);
    case DenseKernel::int8:
      return dispatch<PvInt8>(make_params(PvInt8::pv_tau), shape, false, stream);
    case DenseKernel::fp4_120a:
      return run_dense_fp4_120a(src, order, rows, heads, ops, shape, k_default_fp4_pv_mode, out, stream, eff_out_heads,
                                eff_kv, center_v, eff_kv_heads, sinks);
  }
}

void run_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
               Shape shape, __nv_bfloat16* out, cudaStream_t stream, int out_heads, int kv_rows, int kv_heads,
               const float* sinks, bool center_v) {
  const Device dev{.sms = 0,
                   .smem_per_sm = 0,
                   .l2 = 0,
                   .has_fp8 = tela::kernels::device_has_fp8(),
                   .has_fp4 = tela::kernels::device_has_fp4()};
  Args probe{};
  probe.rows = rows;
  probe.heads = heads;
  probe.kv_rows = kv_rows;
  probe.kv_heads = kv_heads;
  probe.sinks = sinks;
  probe.center_v = center_v;
  probe.path = path;
  const DenseKernel kernel = pick_dense_kernel(dev, probe);
  if (path == Path::mma_fp4 && kernel != DenseKernel::fp4_120a) {
    throw std::runtime_error(
        "attn::run_dense: mma_fp4 operands cannot be routed to non-fp4 kernel; use attend() or pick_dense_kernel()");
  }
  run_dense_kernel(kernel, src, order, rows, heads, ops, shape, out, stream, out_heads, kv_rows, kv_heads, sinks,
                   center_v);
}

}
