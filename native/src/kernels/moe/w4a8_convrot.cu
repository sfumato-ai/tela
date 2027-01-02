#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/common/seppia_caps.h"
#include "kernels/linear/asym_w4a8.h"
#include "kernels/linear/asym_w4a8_device.cuh"
#include "kernels/linear/convrot.cuh"
#include "kernels/linear/convrot.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace tela::kernels::moe {
namespace {

using linear::asym_w4a8::store_bf16_pair;
using linear::asym_w4a8::store_bf16_pair_aligned;
using linear::asym_w4a8::swizzle64_chunk;

constexpr int k_bk = 64;
constexpr int k_tn_up_out = 64;
constexpr int k_tn_down = 128;
constexpr int k_warps = 8;
constexpr int k_threads = k_warps * 32;
constexpr int k_tm64 = 64;
constexpr int k_tm128 = k_w4a8_m128_tile_rows;
constexpr int k_m128_stages = 3;
constexpr int k_grid_tile_group = 4;
constexpr std::size_t k_m128_stage_bytes = static_cast<std::size_t>(k_tm128) * static_cast<std::size_t>(k_bk);
constexpr std::size_t k_m128_ab_bytes = static_cast<std::size_t>(k_m128_stages) * 2u * k_m128_stage_bytes;
static_assert(k_m128_ab_bytes == k_w4a8_m128_3stage_smem_bytes);

__device__ __forceinline__ float eval_gated_act(float gate_f32, float up_f32, seppia::Activation act) {
  constexpr float k_log2e = 1.4426950408889634f;
  const float gate = round_bf16(gate_f32);
  const float up = round_bf16(up_f32);
  const bool is_swiglu7 = (act == seppia::Activation::swiglu7);
  const float xg = is_swiglu7 ? fminf(gate, 7.0f) : gate;
  const float xu = is_swiglu7 ? (fminf(fmaxf(up, -7.0f), 7.0f) + 1.0f) : up;
  const float alpha = is_swiglu7 ? (-1.702f * k_log2e) : (-k_log2e);
  const float swish = (xg < -50.0f) ? 0.0f : __fdividef(xg, 1.0f + ex2_approx_ftz(alpha * xg));
  return swish * xu;
}

template <int kMt>
__device__ __forceinline__ void mma_step_up(std::int32_t (&acc_g)[kMt][2][4], std::int32_t (&acc_u)[kMt][2][4],
                                            std::uint32_t a_base, std::uint32_t b_base, int wm, int wn, int lane,
                                            bool half_tile = false) {
  const int wm_row_base = (kMt == 4 && half_tile) ? (wm * 32) : (wm * (kMt * 16));
#pragma unroll 1
  for (int kk = 0; kk < 2; ++kk) {
    const int k_chunk = kk * 2;
    const int br_g = wn * 16 + ((lane >> 4) * 8) + (lane & 7);
    const int br_u = k_tn_up_out + br_g;
    const int bc = k_chunk + ((lane >> 3) & 1);
    std::uint32_t bg[4];
    std::uint32_t bu[4];
    ldmatrix_x4(bg, b_base + swizzle64_chunk(br_g, bc) * 16u);
    ldmatrix_x4(bu, b_base + swizzle64_chunk(br_u, bc) * 16u);
    auto run_mt = [&](int mt) {
      std::uint32_t a_frag[4];
      const int r = wm_row_base + mt * 16 + (lane & 15);
      ldmatrix_x4(a_frag, a_base + swizzle64_chunk(r, k_chunk + (lane >> 4)) * 16u);
      mma_m16n8k32_s8(acc_g[mt][0], a_frag, bg[0], bg[1]);
      mma_m16n8k32_s8(acc_g[mt][1], a_frag, bg[2], bg[3]);
      mma_m16n8k32_s8(acc_u[mt][0], a_frag, bu[0], bu[1]);
      mma_m16n8k32_s8(acc_u[mt][1], a_frag, bu[2], bu[3]);
    };
    run_mt(0);
    run_mt(1);
    if constexpr (kMt == 4) {
      if (!half_tile) {
        run_mt(2);
        run_mt(3);
      }
    }
  }
}

template <bool kSplit, int kMt>
__device__ __forceinline__ void epilogue_up(const std::int32_t (&acc_g)[kMt][2][4],
                                            const std::int32_t (&acc_u)[kMt][2][4], const float* s_x_scale,
                                            const float* sc_exp, __nv_bfloat16* act_out, int pb, int n_rows, int n0,
                                            int inter, seppia::Activation act, int wm, int wn, int grp, int c2) {
  const bool act_aligned4 = ((inter & 1) == 0) && ((reinterpret_cast<std::uintptr_t>(act_out) & 3u) == 0u);
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int gn0 = n0 + wn * 16 + nt * 8 + c2;
    if (gn0 >= inter) continue;
    const bool has_second = (gn0 + 1 < inter);
    const int gate_r0 = kSplit ? gn0 : (2 * gn0);
    const int gate_r1 = kSplit ? (gn0 + 1) : (2 * (gn0 + 1));
    const int up_r0 = kSplit ? (inter + gn0) : (2 * gn0 + 1);
    const int up_r1 = kSplit ? (inter + gn0 + 1) : (2 * (gn0 + 1) + 1);
    const float sc_g0 = __ldg(sc_exp + gate_r0);
    const float sc_g1 = has_second ? __ldg(sc_exp + gate_r1) : 0.0f;
    const float sc_u0 = __ldg(sc_exp + up_r0);
    const float sc_u1 = has_second ? __ldg(sc_exp + up_r1) : 0.0f;
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const int r0 = wm * (kMt * 16) + mt * 16 + grp;
      const int r1 = r0 + 8;
      if (r0 < n_rows) {
        const float xs = s_x_scale[r0];
        __nv_bfloat16* dst = act_out + static_cast<std::size_t>(pb + r0) * inter + gn0;
        const float v0 = eval_gated_act(static_cast<float>(acc_g[mt][nt][0]) * xs * sc_g0,
                                        static_cast<float>(acc_u[mt][nt][0]) * xs * sc_u0, act);
        const float v1 = has_second ? eval_gated_act(static_cast<float>(acc_g[mt][nt][1]) * xs * sc_g1,
                                                     static_cast<float>(acc_u[mt][nt][1]) * xs * sc_u1, act)
                                    : 0.0f;
        store_bf16_pair(dst, v0, v1, has_second, act_aligned4);
      }
      if (r1 < n_rows) {
        const float xs = s_x_scale[r1];
        __nv_bfloat16* dst = act_out + static_cast<std::size_t>(pb + r1) * inter + gn0;
        const float v0 = eval_gated_act(static_cast<float>(acc_g[mt][nt][2]) * xs * sc_g0,
                                        static_cast<float>(acc_u[mt][nt][2]) * xs * sc_u0, act);
        const float v1 = has_second ? eval_gated_act(static_cast<float>(acc_g[mt][nt][3]) * xs * sc_g1,
                                                     static_cast<float>(acc_u[mt][nt][3]) * xs * sc_u1, act)
                                    : 0.0f;
        store_bf16_pair(dst, v0, v1, has_second, act_aligned4);
      }
    }
  }
}

template <int kMt>
__device__ __forceinline__ void mma_step_down(std::int32_t (&acc)[kMt][4][4], std::uint32_t a_base,
                                              std::uint32_t b_base, int wm, int wn, int lane,
                                              bool half_tile = false) {
  const int wm_row_base = (kMt == 4 && half_tile) ? (wm * 32) : (wm * (kMt * 16));
#pragma unroll 1
  for (int kk = 0; kk < 2; ++kk) {
    const int k_chunk = kk * 2;
    const int bc = k_chunk + ((lane >> 3) & 1);
    const int br0 = wn * 32 + ((lane >> 4) * 8) + (lane & 7);
    const int br1 = br0 + 16;
    std::uint32_t b0[4];
    std::uint32_t b1[4];
    ldmatrix_x4(b0, b_base + swizzle64_chunk(br0, bc) * 16u);
    ldmatrix_x4(b1, b_base + swizzle64_chunk(br1, bc) * 16u);
    auto run_mt = [&](int mt) {
      std::uint32_t a_frag[4];
      const int r = wm_row_base + mt * 16 + (lane & 15);
      ldmatrix_x4(a_frag, a_base + swizzle64_chunk(r, k_chunk + (lane >> 4)) * 16u);
      mma_m16n8k32_s8(acc[mt][0], a_frag, b0[0], b0[1]);
      mma_m16n8k32_s8(acc[mt][1], a_frag, b0[2], b0[3]);
      mma_m16n8k32_s8(acc[mt][2], a_frag, b1[0], b1[1]);
      mma_m16n8k32_s8(acc[mt][3], a_frag, b1[2], b1[3]);
    };
    run_mt(0);
    run_mt(1);
    if constexpr (kMt == 4) {
      if (!half_tile) {
        run_mt(2);
        run_mt(3);
      }
    }
  }
}

template <int kMt>
__device__ __forceinline__ void epilogue_down(const std::int32_t (&acc)[kMt][4][4], const float* s_act_scale,
                                              const std::int32_t* s_pair_dst, const float* sc_exp,
                                              __nv_bfloat16* down_out, int n_rows, int n0, int hidden, int wm, int wn,
                                              int grp, int c2) {
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
    const int gn0 = n0 + wn * 32 + nt * 8 + c2;
    if (gn0 >= hidden) continue;
    const float sc0 = __ldg(sc_exp + gn0);
    const float sc1 = __ldg(sc_exp + gn0 + 1);
#pragma unroll
    for (int mt = 0; mt < kMt; ++mt) {
      const int r0 = wm * (kMt * 16) + mt * 16 + grp;
      const int r1 = r0 + 8;
      if (r0 < n_rows) {
        const float as = s_act_scale[r0];
        const int dst_row = s_pair_dst[r0];
        __nv_bfloat16* dst = down_out + static_cast<std::size_t>(dst_row) * hidden + gn0;
        store_bf16_pair_aligned(dst, static_cast<float>(acc[mt][nt][0]) * as * sc0,
                                static_cast<float>(acc[mt][nt][1]) * as * sc1);
      }
      if (r1 < n_rows) {
        const float as = s_act_scale[r1];
        const int dst_row = s_pair_dst[r1];
        __nv_bfloat16* dst = down_out + static_cast<std::size_t>(dst_row) * hidden + gn0;
        store_bf16_pair_aligned(dst, static_cast<float>(acc[mt][nt][2]) * as * sc0,
                                static_cast<float>(acc[mt][nt][3]) * as * sc1);
      }
    }
  }
}

template <int kGroup = k_grid_tile_group>
__device__ __forceinline__ void decode_swizzled_blk(int blk, int ntiles_n, int& tile_idx, int& n_tile) {
  const int grp_span = ntiles_n * kGroup;
  const int blk_grp = blk / grp_span;
  const int rem = blk - blk_grp * grp_span;
  n_tile = rem / kGroup;
  tile_idx = blk_grp * kGroup + (rem - n_tile * kGroup);
}

template <bool kSplit>
__global__ void __launch_bounds__(k_threads, 2)
wgemm_up_asym_i8_m64_2stage_kernel(const std::int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
                                   const std::int8_t* __restrict__ w13_i8, const float* __restrict__ w13_s_channel,
                                   seppia::kernels::moe::RouteWork work, __nv_bfloat16* __restrict__ act_out) {
  constexpr int k_mt = k_tm64 / 32;
  constexpr int k_out_stride = k_tn_up_out + 8;
  __shared__ __align__(128) uint4 sA[2][k_tm64 * 4];
  __shared__ __align__(128) uint4 sB[2][2 * k_tn_up_out * 4];
  __shared__ float s_x_scale[k_tm64];

  const int hidden = work.shape.hidden;
  const int inter = work.shape.inter;
  const int ntiles_n = (inter + k_tn_up_out - 1) / k_tn_up_out;
  int tile_idx = 0;
  int n_tile = 0;
  decode_swizzled_blk(static_cast<int>(blockIdx.x), ntiles_n, tile_idx, n_tile);
  if (tile_idx >= *work.tiles_n) return;

  const seppia::kernels::moe::TileArgs tile = work.tiles[tile_idx];
  if (tile.pairs <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int n0 = n_tile * k_tn_up_out;

  const std::size_t exp_rows = static_cast<std::size_t>(2 * inter);
  const std::int8_t* w_exp = w13_i8 + static_cast<std::size_t>(tile.expert) * exp_rows * hidden;
  const float* sc_exp = w13_s_channel + static_cast<std::size_t>(tile.expert) * exp_rows;

  const int k_steps = (hidden + k_bk - 1) / k_bk;
  const int r0_ld = tid >> 2;
  const int c_ld = tid & 3;
  const int grp = lane >> 2;
  const int c2 = (lane & 3) * 2;
  const bool act_vec8 = ((inter & 7) == 0) && is_aligned16(act_out);
  const std::uint32_t sA_base0 = smem_addr(&sA[0][0]);
  const std::uint32_t sA_base1 = smem_addr(&sA[1][0]);
  const std::uint32_t sB_base0 = smem_addr(&sB[0][0]);
  const std::uint32_t sB_base1 = smem_addr(&sB[1][0]);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm64) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n_rows = min(k_tm64, tile.pairs - sub);
    const int tok_a = (r0_ld < n_rows) ? work.pair_token[pb + r0_ld] : 0;
    if (tid < k_tm64) {
      s_x_scale[tid] = (tid < n_rows) ? __ldg(x_scale + work.pair_token[pb + tid]) : 0.0f;
    }

    auto load_stage = [&](int stage, int ks) {
      const int k0 = ks * k_bk;
      const std::uint32_t a_dst_base = stage ? sA_base1 : sA_base0;
      const std::uint32_t b_dst_base = stage ? sB_base1 : sB_base0;
      const int kb = k0 + (c_ld << 4);
      const int bytes_a = (r0_ld < n_rows && kb < hidden) ? 16 : 0;
      cp_async16(a_dst_base + swizzle64_chunk(r0_ld, c_ld) * 16u,
                 x_i8 + static_cast<std::size_t>(tok_a) * hidden + (bytes_a ? kb : 0), bytes_a);
#pragma unroll
      for (int rep = 0; rep < 2; ++rep) {
        const int b_row = rep * 64 + r0_ld;
        const bool is_up = (rep == 1);
        const int g_out = n0 + r0_ld;
        const bool b_valid = g_out < inter;
        const int w_row = b_valid ? (kSplit ? (is_up ? (inter + g_out) : g_out) : (2 * g_out + (is_up ? 1 : 0))) : 0;
        const int bytes = (b_valid && kb < hidden) ? 16 : 0;
        cp_async16(b_dst_base + swizzle64_chunk(b_row, c_ld) * 16u,
                   w_exp + static_cast<std::size_t>(w_row) * hidden + (bytes ? kb : 0), bytes);
      }
    };

    std::int32_t acc_g[k_mt][2][4];
    std::int32_t acc_u[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        acc_g[mt][nt][0] = acc_g[mt][nt][1] = acc_g[mt][nt][2] = acc_g[mt][nt][3] = 0;
        acc_u[mt][nt][0] = acc_u[mt][nt][1] = acc_u[mt][nt][2] = acc_u[mt][nt][3] = 0;
      }
    }

    load_stage(0, 0);
    cp_async_commit();

#pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < k_steps) {
        load_stage(cur ^ 1, ks + 1);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
      mma_step_up<k_mt>(acc_g, acc_u, cur ? sA_base1 : sA_base0, cur ? sB_base1 : sB_base0, wm, wn, lane);
      if (ks + 1 < k_steps) __syncthreads();
    }

    if (act_vec8) {
      static_assert(static_cast<std::size_t>(k_tm64) * static_cast<std::size_t>(k_out_stride) * sizeof(__nv_bfloat16) <=
                    sizeof(sB));
      __syncthreads();
      auto* s_out = reinterpret_cast<__nv_bfloat16*>(&sB[0][0]);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int ln0 = wn * 16 + nt * 8 + c2;
        const int gn0 = n0 + ln0;
        if (gn0 >= inter) continue;
        const int gate_r0 = kSplit ? gn0 : (2 * gn0);
        const int gate_r1 = kSplit ? (gn0 + 1) : (2 * (gn0 + 1));
        const int up_r0 = kSplit ? (inter + gn0) : (2 * gn0 + 1);
        const int up_r1 = kSplit ? (inter + gn0 + 1) : (2 * (gn0 + 1) + 1);
        const float sc_g0 = __ldg(sc_exp + gate_r0);
        const float sc_g1 = __ldg(sc_exp + gate_r1);
        const float sc_u0 = __ldg(sc_exp + up_r0);
        const float sc_u1 = __ldg(sc_exp + up_r1);
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          const int r0 = wm * (k_mt * 16) + mt * 16 + grp;
          const int r1 = r0 + 8;
          if (r0 < n_rows) {
            const float xs = s_x_scale[r0];
            const float v0 = eval_gated_act(static_cast<float>(acc_g[mt][nt][0]) * xs * sc_g0,
                                            static_cast<float>(acc_u[mt][nt][0]) * xs * sc_u0, work.shape.act);
            const float v1 = eval_gated_act(static_cast<float>(acc_g[mt][nt][1]) * xs * sc_g1,
                                            static_cast<float>(acc_u[mt][nt][1]) * xs * sc_u1, work.shape.act);
            store_bf16_pair_aligned(s_out + r0 * k_out_stride + ln0, v0, v1);
          }
          if (r1 < n_rows) {
            const float xs = s_x_scale[r1];
            const float v0 = eval_gated_act(static_cast<float>(acc_g[mt][nt][2]) * xs * sc_g0,
                                            static_cast<float>(acc_u[mt][nt][2]) * xs * sc_u0, work.shape.act);
            const float v1 = eval_gated_act(static_cast<float>(acc_g[mt][nt][3]) * xs * sc_g1,
                                            static_cast<float>(acc_u[mt][nt][3]) * xs * sc_u1, work.shape.act);
            store_bf16_pair_aligned(s_out + r1 * k_out_stride + ln0, v0, v1);
          }
        }
      }
      __syncthreads();
      constexpr int k_vecs_per_row = k_tn_up_out / 8;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * k_threads;
        const int r = idx / k_vecs_per_row;
        const int vc = (idx - r * k_vecs_per_row) * 8;
        if (r < n_rows && n0 + vc < inter) {
          *reinterpret_cast<float4*>(act_out + static_cast<std::size_t>(pb + r) * inter + n0 + vc) =
              *reinterpret_cast<const float4*>(s_out + r * k_out_stride + vc);
        }
      }
    } else {
      epilogue_up<kSplit, k_mt>(acc_g, acc_u, s_x_scale, sc_exp, act_out, pb, n_rows, n0, inter, work.shape.act, wm, wn,
                                grp, c2);
    }
  }
}

template <bool kSplit>
__global__ void __launch_bounds__(k_threads, 2)
wgemm_up_asym_i8_m128_3stage_kernel(const std::int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
                                    const std::int8_t* __restrict__ w13_i8, const float* __restrict__ w13_s_channel,
                                    seppia::kernels::moe::RouteWork work, __nv_bfloat16* __restrict__ act_out) {
  constexpr int k_mt = k_tm128 / 32;
  constexpr int k_out_stride = k_tn_up_out + 8;
  constexpr std::size_t k_out_bytes =
      static_cast<std::size_t>(k_tm128) * static_cast<std::size_t>(k_out_stride) * sizeof(__nv_bfloat16);
  static_assert(k_out_bytes + static_cast<std::size_t>(k_tm128) * sizeof(float) <= k_m128_ab_bytes);

  extern __shared__ __align__(128) std::uint8_t dyn_smem[];
  const std::uint32_t sA_base = smem_addr(dyn_smem);
  const std::uint32_t sB_base = sA_base + static_cast<std::uint32_t>(k_m128_stages * k_m128_stage_bytes);

  const int hidden = work.shape.hidden;
  const int inter = work.shape.inter;
  const int ntiles_n = (inter + k_tn_up_out - 1) / k_tn_up_out;
  int tile_idx = 0;
  int n_tile = 0;
  decode_swizzled_blk(static_cast<int>(blockIdx.x), ntiles_n, tile_idx, n_tile);
  if (tile_idx >= *work.tiles_n) return;

  const seppia::kernels::moe::TileArgs tile = work.tiles[tile_idx];
  if (tile.pairs <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int n0 = n_tile * k_tn_up_out;
  const std::size_t exp_rows = static_cast<std::size_t>(2 * inter);
  const std::int8_t* w_exp = w13_i8 + static_cast<std::size_t>(tile.expert) * exp_rows * hidden;
  const int k_steps = (hidden + k_bk - 1) / k_bk;

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm128) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n_rows = min(k_tm128, tile.pairs - sub);
    const bool half_tile = (n_rows <= 64);
    const int r0_ld = tid >> 2;
    const int c_ld = tid & 3;
    const int tok_a0 = (r0_ld < n_rows) ? work.pair_token[pb + r0_ld] : 0;
    const int tok_a1 = (!half_tile && 64 + r0_ld < n_rows) ? work.pair_token[pb + 64 + r0_ld] : 0;

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t stage_off = static_cast<std::uint32_t>(stage) * static_cast<std::uint32_t>(k_m128_stage_bytes);
      const std::uint32_t a_dst_base = sA_base + stage_off;
      const std::uint32_t b_dst_base = sB_base + stage_off;
      const int kb = ks * k_bk + (c_ld << 4);
      const int bytes_a0 = (r0_ld < n_rows && kb < hidden) ? 16 : 0;
      cp_async16(a_dst_base + swizzle64_chunk(r0_ld, c_ld) * 16u,
                 x_i8 + static_cast<std::size_t>(tok_a0) * hidden + (bytes_a0 ? kb : 0), bytes_a0);
      if (!half_tile) {
        const int bytes_a1 = (64 + r0_ld < n_rows && kb < hidden) ? 16 : 0;
        cp_async16(a_dst_base + swizzle64_chunk(64 + r0_ld, c_ld) * 16u,
                   x_i8 + static_cast<std::size_t>(tok_a1) * hidden + (bytes_a1 ? kb : 0), bytes_a1);
      }
#pragma unroll 1
      for (int rep = 0; rep < 2; ++rep) {
        const int b_row = rep * 64 + r0_ld;
        const bool is_up = (rep == 1);
        const int g_out = n0 + r0_ld;
        const bool b_valid = g_out < inter;
        const int w_row = b_valid ? (kSplit ? (is_up ? (inter + g_out) : g_out) : (2 * g_out + (is_up ? 1 : 0))) : 0;
        const int bytes = (b_valid && kb < hidden) ? 16 : 0;
        cp_async16(b_dst_base + swizzle64_chunk(b_row, c_ld) * 16u,
                   w_exp + static_cast<std::size_t>(w_row) * hidden + (bytes ? kb : 0), bytes);
      }
    };

    std::int32_t acc_g[k_mt][2][4];
    std::int32_t acc_u[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        acc_g[mt][nt][0] = acc_g[mt][nt][1] = acc_g[mt][nt][2] = acc_g[mt][nt][3] = 0;
        acc_u[mt][nt][0] = acc_u[mt][nt][1] = acc_u[mt][nt][2] = acc_u[mt][nt][3] = 0;
      }
    }

    load_stage(0, 0);
    cp_async_commit();
    if (k_steps > 1) {
      load_stage(1, 1);
      cp_async_commit();
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    int cur = 0;
    int pref = 2;
#pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
      if (ks + 1 < k_steps) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      // 1-barrier 3-stage pipeline: pref was consumed before __syncthreads(), so it is safe to overwrite now.
      if (ks + 2 < k_steps) {
        load_stage(pref, ks + 2);
        cp_async_commit();
      }

      const std::uint32_t cur_off = static_cast<std::uint32_t>(cur) * static_cast<std::uint32_t>(k_m128_stage_bytes);
      mma_step_up<k_mt>(acc_g, acc_u, sA_base + cur_off, sB_base + cur_off, wm, wn, lane, half_tile);

      pref = cur;
      cur = (cur == 2) ? 0 : (cur + 1);
    }

    __syncthreads();
    const float* sc_exp = w13_s_channel + static_cast<std::size_t>(tile.expert) * exp_rows;
    const int grp = lane >> 2;
    const int c2 = (lane & 3) * 2;
    const bool act_vec8 = ((inter & 7) == 0) && is_aligned16(act_out);
    auto* s_out = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    auto* s_x_scale = reinterpret_cast<float*>(dyn_smem + k_out_bytes);
    if (tid < k_tm128) {
      s_x_scale[tid] = (tid < n_rows) ? __ldg(x_scale + work.pair_token[pb + tid]) : 0.0f;
    }
    __syncthreads();

    const int wm_row_base = half_tile ? (wm * 32) : (wm * (k_mt * 16));
    if (wm_row_base < n_rows) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int ln0 = wn * 16 + nt * 8 + c2;
        const int gn0 = n0 + ln0;
        if (gn0 >= inter) continue;
        const bool has_second = (gn0 + 1 < inter);
        const int gate_r0 = kSplit ? gn0 : (2 * gn0);
        const int gate_r1 = kSplit ? (gn0 + 1) : (2 * (gn0 + 1));
        const int up_r0 = kSplit ? (inter + gn0) : (2 * gn0 + 1);
        const int up_r1 = kSplit ? (inter + gn0 + 1) : (2 * (gn0 + 1) + 1);
        const float sc_g0 = __ldg(sc_exp + gate_r0);
        const float sc_g1 = has_second ? __ldg(sc_exp + gate_r1) : 0.0f;
        const float sc_u0 = __ldg(sc_exp + up_r0);
        const float sc_u1 = has_second ? __ldg(sc_exp + up_r1) : 0.0f;
        auto store_mt = [&](int mt) {
          const int r0 = wm_row_base + mt * 16 + grp;
          const int r1 = r0 + 8;
          if (r0 < n_rows) {
            const float xs = s_x_scale[r0];
            const float v0 = eval_gated_act(static_cast<float>(acc_g[mt][nt][0]) * xs * sc_g0,
                                            static_cast<float>(acc_u[mt][nt][0]) * xs * sc_u0, work.shape.act);
            const float v1 = has_second
                                 ? eval_gated_act(static_cast<float>(acc_g[mt][nt][1]) * xs * sc_g1,
                                                  static_cast<float>(acc_u[mt][nt][1]) * xs * sc_u1, work.shape.act)
                                 : 0.0f;
            store_bf16_pair_aligned(s_out + r0 * k_out_stride + ln0, v0, v1);
          }
          if (r1 < n_rows) {
            const float xs = s_x_scale[r1];
            const float v0 = eval_gated_act(static_cast<float>(acc_g[mt][nt][2]) * xs * sc_g0,
                                            static_cast<float>(acc_u[mt][nt][2]) * xs * sc_u0, work.shape.act);
            const float v1 = has_second
                                 ? eval_gated_act(static_cast<float>(acc_g[mt][nt][3]) * xs * sc_g1,
                                                  static_cast<float>(acc_u[mt][nt][3]) * xs * sc_u1, work.shape.act)
                                 : 0.0f;
            store_bf16_pair_aligned(s_out + r1 * k_out_stride + ln0, v0, v1);
          }
        };
        store_mt(0);
        store_mt(1);
        if (!half_tile) {
          store_mt(2);
          store_mt(3);
        }
      }
    }
    __syncthreads();

    if (act_vec8) {
      constexpr int k_vecs_per_row = k_tn_up_out / 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * k_threads;
        const int r = idx / k_vecs_per_row;
        const int vc = (idx - r * k_vecs_per_row) * 8;
        if (r < n_rows && n0 + vc < inter) {
          *reinterpret_cast<float4*>(act_out + static_cast<std::size_t>(pb + r) * inter + n0 + vc) =
              *reinterpret_cast<const float4*>(s_out + r * k_out_stride + vc);
        }
      }
    } else {
      for (int idx = tid; idx < n_rows * k_tn_up_out; idx += k_threads) {
        const int r = idx / k_tn_up_out;
        const int lc = idx - r * k_tn_up_out;
        if (n0 + lc < inter) {
          act_out[static_cast<std::size_t>(pb + r) * inter + n0 + lc] = s_out[r * k_out_stride + lc];
        }
      }
    }
  }
}

__global__ void __launch_bounds__(k_threads, 2)
wgemm_down_asym_i8_m64_2stage_kernel(const std::int8_t* __restrict__ act_i8, const float* __restrict__ act_scale,
                                     const std::int8_t* __restrict__ w2_i8, const float* __restrict__ w2_s_channel,
                                     seppia::kernels::moe::RouteWork work, __nv_bfloat16* __restrict__ down_out) {
  constexpr int k_mt = k_tm64 / 32;
  __shared__ __align__(128) uint4 sA[2][k_tm64 * 4];
  __shared__ __align__(128) uint4 sB[2][k_tn_down * 4];
  __shared__ float s_act_scale[k_tm64];
  __shared__ std::int32_t s_pair_dst[k_tm64];

  const int hidden = work.shape.hidden;
  const int inter = work.shape.inter;
  const int ntiles_n = (hidden + k_tn_down - 1) / k_tn_down;
  int tile_idx = 0;
  int n_tile = 0;
  decode_swizzled_blk(static_cast<int>(blockIdx.x), ntiles_n, tile_idx, n_tile);
  if (tile_idx >= *work.tiles_n) return;

  const seppia::kernels::moe::TileArgs tile = work.tiles[tile_idx];
  if (tile.pairs <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int n0 = n_tile * k_tn_down;

  const std::int8_t* w_exp =
      w2_i8 + static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden) * inter;
  const float* sc_exp = w2_s_channel + static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden);

  const int k_steps = (inter + k_bk - 1) / k_bk;
  const int r0_ld = tid >> 2;
  const int c_ld = tid & 3;
  const int grp = lane >> 2;
  const int c2 = (lane & 3) * 2;
  const std::uint32_t sA_base0 = smem_addr(&sA[0][0]);
  const std::uint32_t sA_base1 = smem_addr(&sA[1][0]);
  const std::uint32_t sB_base0 = smem_addr(&sB[0][0]);
  const std::uint32_t sB_base1 = smem_addr(&sB[1][0]);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm64) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n_rows = min(k_tm64, tile.pairs - sub);
    if (tid < k_tm64) {
      s_act_scale[tid] = (tid < n_rows) ? __ldg(act_scale + pb + tid) : 0.0f;
      s_pair_dst[tid] = (tid < n_rows) ? work.pair_dst[pb + tid] : 0;
    }

    auto load_stage = [&](int stage, int ks) {
      const int k0 = ks * k_bk;
      const std::uint32_t a_dst_base = stage ? sA_base1 : sA_base0;
      const std::uint32_t b_dst_base = stage ? sB_base1 : sB_base0;
      const int kb = k0 + (c_ld << 4);
      const int bytes_a = (r0_ld < n_rows && kb < inter) ? 16 : 0;
      const int safe_r = (r0_ld < n_rows) ? (pb + r0_ld) : pb;
      cp_async16(a_dst_base + swizzle64_chunk(r0_ld, c_ld) * 16u,
                 act_i8 + static_cast<std::size_t>(safe_r) * inter + (bytes_a ? kb : 0), bytes_a);
#pragma unroll
      for (int rep = 0; rep < 2; ++rep) {
        const int b_row = rep * 64 + r0_ld;
        const int gn = n0 + b_row;
        const bool b_valid = gn < hidden;
        const int bytes = (b_valid && kb < inter) ? 16 : 0;
        cp_async16(b_dst_base + swizzle64_chunk(b_row, c_ld) * 16u,
                   w_exp + static_cast<std::size_t>(b_valid ? gn : 0) * inter + (bytes ? kb : 0), bytes);
      }
    };

    std::int32_t acc[k_mt][4][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0;
    }

    load_stage(0, 0);
    cp_async_commit();

#pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < k_steps) {
        load_stage(cur ^ 1, ks + 1);
        cp_async_commit();
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
      mma_step_down<k_mt>(acc, cur ? sA_base1 : sA_base0, cur ? sB_base1 : sB_base0, wm, wn, lane);
      if (ks + 1 < k_steps) __syncthreads();
    }

    epilogue_down<k_mt>(acc, s_act_scale, s_pair_dst, sc_exp, down_out, n_rows, n0, hidden, wm, wn, grp, c2);
  }
}

__global__ void __launch_bounds__(k_threads, 2)
wgemm_down_asym_i8_m128_3stage_kernel(const std::int8_t* __restrict__ act_i8, const float* __restrict__ act_scale,
                                      const std::int8_t* __restrict__ w2_i8, const float* __restrict__ w2_s_channel,
                                      seppia::kernels::moe::RouteWork work, __nv_bfloat16* __restrict__ down_out) {
  constexpr int k_mt = k_tm128 / 32;
  constexpr int k_out_stride = k_tn_down + 8;
  constexpr std::size_t k_out_bytes =
      static_cast<std::size_t>(k_tm128) * static_cast<std::size_t>(k_out_stride) * sizeof(__nv_bfloat16);
  static_assert(k_out_bytes + static_cast<std::size_t>(k_tm128) * (sizeof(float) + sizeof(std::int32_t)) <=
                k_m128_ab_bytes);

  extern __shared__ __align__(128) std::uint8_t dyn_smem[];
  const std::uint32_t sA_base = smem_addr(dyn_smem);
  const std::uint32_t sB_base = sA_base + static_cast<std::uint32_t>(k_m128_stages * k_m128_stage_bytes);

  const int hidden = work.shape.hidden;
  const int inter = work.shape.inter;
  const int ntiles_n = (hidden + k_tn_down - 1) / k_tn_down;
  int tile_idx = 0;
  int n_tile = 0;
  decode_swizzled_blk(static_cast<int>(blockIdx.x), ntiles_n, tile_idx, n_tile);
  if (tile_idx >= *work.tiles_n) return;

  const seppia::kernels::moe::TileArgs tile = work.tiles[tile_idx];
  if (tile.pairs <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int n0 = n_tile * k_tn_down;
  const std::int8_t* w_exp =
      w2_i8 + static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden) * inter;
  const int k_steps = (inter + k_bk - 1) / k_bk;

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm128) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n_rows = min(k_tm128, tile.pairs - sub);
    const bool half_tile = (n_rows <= 64);
    const int r0_ld = tid >> 2;
    const int c_ld = tid & 3;

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t stage_off = static_cast<std::uint32_t>(stage) * static_cast<std::uint32_t>(k_m128_stage_bytes);
      const std::uint32_t a_dst_base = sA_base + stage_off;
      const std::uint32_t b_dst_base = sB_base + stage_off;
      const int kb = ks * k_bk + (c_ld << 4);
#pragma unroll 1
      for (int rep = 0; rep < 2; ++rep) {
        const int r = rep * 64 + r0_ld;
        if (rep == 0 || !half_tile) {
          const int bytes_a = (r < n_rows && kb < inter) ? 16 : 0;
          const int safe_r = (r < n_rows) ? (pb + r) : pb;
          cp_async16(a_dst_base + swizzle64_chunk(r, c_ld) * 16u,
                     act_i8 + static_cast<std::size_t>(safe_r) * inter + (bytes_a ? kb : 0), bytes_a);
        }
        const int gn = n0 + r;
        const bool b_valid = gn < hidden;
        const int bytes_b = (b_valid && kb < inter) ? 16 : 0;
        cp_async16(b_dst_base + swizzle64_chunk(r, c_ld) * 16u,
                   w_exp + static_cast<std::size_t>(b_valid ? gn : 0) * inter + (bytes_b ? kb : 0), bytes_b);
      }
    };

    std::int32_t acc[k_mt][4][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0;
    }

    load_stage(0, 0);
    cp_async_commit();
    if (k_steps > 1) {
      load_stage(1, 1);
      cp_async_commit();
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    int cur = 0;
    int pref = 2;
#pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
      if (ks + 1 < k_steps) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (ks + 2 < k_steps) {
        load_stage(pref, ks + 2);
        cp_async_commit();
      }

      const std::uint32_t cur_off = static_cast<std::uint32_t>(cur) * static_cast<std::uint32_t>(k_m128_stage_bytes);
      mma_step_down<k_mt>(acc, sA_base + cur_off, sB_base + cur_off, wm, wn, lane, half_tile);

      pref = cur;
      cur = (cur == 2) ? 0 : (cur + 1);
    }

    __syncthreads();
    const float* sc_exp = w2_s_channel + static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden);
    const int grp = lane >> 2;
    const int c2 = (lane & 3) * 2;
    const bool down_vec8 = ((hidden & 7) == 0) && is_aligned16(down_out);
    auto* s_out = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    auto* s_act_scale = reinterpret_cast<float*>(dyn_smem + k_out_bytes);
    auto* s_pair_dst =
        reinterpret_cast<std::int32_t*>(dyn_smem + k_out_bytes + static_cast<std::size_t>(k_tm128) * sizeof(float));
    if (tid < k_tm128) {
      s_act_scale[tid] = (tid < n_rows) ? __ldg(act_scale + pb + tid) : 0.0f;
      s_pair_dst[tid] = (tid < n_rows) ? work.pair_dst[pb + tid] : 0;
    }
    __syncthreads();

    const int wm_row_base = half_tile ? (wm * 32) : (wm * (k_mt * 16));
    if (wm_row_base < n_rows) {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int ln0 = wn * 32 + nt * 8 + c2;
        const int gn0 = n0 + ln0;
        if (gn0 >= hidden) continue;
        const float sc0 = __ldg(sc_exp + gn0);
        const float sc1 = __ldg(sc_exp + gn0 + 1);
        auto store_mt = [&](int mt) {
          const int r0 = wm_row_base + mt * 16 + grp;
          const int r1 = r0 + 8;
          if (r0 < n_rows) {
            const float as = s_act_scale[r0];
            store_bf16_pair_aligned(s_out + r0 * k_out_stride + ln0, static_cast<float>(acc[mt][nt][0]) * as * sc0,
                                    static_cast<float>(acc[mt][nt][1]) * as * sc1);
          }
          if (r1 < n_rows) {
            const float as = s_act_scale[r1];
            store_bf16_pair_aligned(s_out + r1 * k_out_stride + ln0, static_cast<float>(acc[mt][nt][2]) * as * sc0,
                                    static_cast<float>(acc[mt][nt][3]) * as * sc1);
          }
        };
        store_mt(0);
        store_mt(1);
        if (!half_tile) {
          store_mt(2);
          store_mt(3);
        }
      }
    }
    __syncthreads();

    if (down_vec8) {
      constexpr int k_vecs_per_row = k_tn_down / 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int idx = tid + i * k_threads;
        const int r = idx / k_vecs_per_row;
        const int vc = (idx - r * k_vecs_per_row) * 8;
        if (r < n_rows && n0 + vc < hidden) {
          const int dst_row = s_pair_dst[r];
          *reinterpret_cast<float4*>(down_out + static_cast<std::size_t>(dst_row) * hidden + n0 + vc) =
              *reinterpret_cast<const float4*>(s_out + r * k_out_stride + vc);
        }
      }
    } else {
      constexpr int k_pairs_per_row = k_tn_down / 2;
      for (int idx = tid; idx < n_rows * k_pairs_per_row; idx += k_threads) {
        const int r = idx / k_pairs_per_row;
        const int lc = (idx - r * k_pairs_per_row) * 2;
        if (n0 + lc < hidden) {
          const int dst_row = s_pair_dst[r];
          *reinterpret_cast<__nv_bfloat162*>(down_out + static_cast<std::size_t>(dst_row) * hidden + n0 + lc) =
              *reinterpret_cast<const __nv_bfloat162*>(s_out + r * k_out_stride + lc);
        }
      }
    }
  }
}

constexpr int k_fused_group = linear::convrot::k_group_size;
constexpr int k_fused_rot_stride = linear::k_convrot_group16_smem_stride;
constexpr int k_fused_q_stride_u32 = (k_fused_group / 2) + 4;
constexpr std::size_t k_m64_a_stage_bytes = static_cast<std::size_t>(k_tm64) * static_cast<std::size_t>(k_bk);
constexpr std::size_t k_m64_b_stage_bytes = static_cast<std::size_t>(2 * k_tn_up_out) * static_cast<std::size_t>(k_bk);
constexpr std::size_t k_fused_up_smem_bytes =
    static_cast<std::size_t>(k_m128_stages) * (k_m64_a_stage_bytes + k_m64_b_stage_bytes);
constexpr std::size_t k_fused_up_q_bytes =
    static_cast<std::size_t>(32) * static_cast<std::size_t>(k_fused_q_stride_u32) * sizeof(std::uint32_t);
constexpr std::size_t k_fused_up_rot_bytes =
    static_cast<std::size_t>(k_threads / 16) * static_cast<std::size_t>(k_fused_rot_stride) * sizeof(float);
static_assert(k_fused_up_smem_bytes == k_w4a8_fused_dyn_smem_bytes);
static_assert(k_fused_up_q_bytes + k_fused_up_rot_bytes <= k_fused_up_smem_bytes);
static_assert(k_fused_up_smem_bytes + static_cast<std::size_t>(k_tm64) * sizeof(float) <= k_w4a8_fused_smem_bytes);

constexpr int k_tn_down64 = 64;
constexpr std::size_t k_dn64_a_stage_bytes = static_cast<std::size_t>(k_tm128) * static_cast<std::size_t>(k_bk);
constexpr std::size_t k_dn64_b_stage_bytes = static_cast<std::size_t>(k_tn_down64) * static_cast<std::size_t>(k_bk);
constexpr std::size_t k_fused_dn_smem_bytes =
    static_cast<std::size_t>(k_m128_stages) * (k_dn64_a_stage_bytes + k_dn64_b_stage_bytes);
static_assert(k_fused_dn_smem_bytes == k_w4a8_fused_dyn_smem_bytes);
static_assert(k_fused_dn_smem_bytes + (256u + linear::asym_w4a8::k_codebook_size) * sizeof(float) <=
              k_w4a8_fused_smem_bytes);

__device__ __forceinline__ void mma_step_down_n64(std::int32_t (&acc)[4][2][4], std::uint32_t a_base,
                                                  std::uint32_t b_base, int wm, int wn, int lane) {
  const int wm_row_base = wm * 64;
#pragma unroll 1
  for (int kk = 0; kk < 2; ++kk) {
    const int k_chunk = kk * 2;
    const int bc = k_chunk + ((lane >> 3) & 1);
    const int br = wn * 16 + ((lane >> 4) * 8) + (lane & 7);
    std::uint32_t b0[4];
    ldmatrix_x4(b0, b_base + swizzle64_chunk(br, bc) * 16u);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
      std::uint32_t a_frag[4];
      const int r = wm_row_base + mt * 16 + (lane & 15);
      ldmatrix_x4(a_frag, a_base + swizzle64_chunk(r, k_chunk + (lane >> 4)) * 16u);
      mma_m16n8k32_s8(acc[mt][0], a_frag, b0[0], b0[1]);
      mma_m16n8k32_s8(acc[mt][1], a_frag, b0[2], b0[3]);
    }
  }
}

template <bool kSplit, bool kConvRot>
__global__ void __launch_bounds__(k_threads, 2)
wgemm_up_asym_i8_m64_n256_fused_kernel(const std::int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
                                       const std::int8_t* __restrict__ w13_i8,
                                       const float* __restrict__ w13_s_channel, seppia::kernels::moe::RouteWork work,
                                       std::int8_t* __restrict__ act_i8_out, float* __restrict__ act_scale_out,
                                       std::size_t total_pairs) {
  constexpr int k_mt = 2;
  extern __shared__ __align__(128) std::uint8_t dyn_smem[];
  __shared__ float s_x_scale[k_tm64];
  const std::uint32_t sA_base = smem_addr(dyn_smem);
  const std::uint32_t sB_base = sA_base + static_cast<std::uint32_t>(k_m128_stages * k_m64_a_stage_bytes);

  const int hidden = work.shape.hidden;
  const int inter = work.shape.inter;
  const int n_groups = inter / k_fused_group;
  int sub_tile_idx = 0;
  int n_tile = 0;
  decode_swizzled_blk<2 * k_grid_tile_group>(static_cast<int>(blockIdx.x), n_groups, sub_tile_idx, n_tile);
  const int tile_idx = sub_tile_idx >> 1;
  const int half_idx = sub_tile_idx & 1;
  if (tile_idx >= *work.tiles_n) return;

  const seppia::kernels::moe::TileArgs tile = work.tiles[tile_idx];
  if (half_idx * k_tm64 >= tile.pairs) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int r0_ld = tid >> 2;
  const int c_ld = tid & 3;
  const int n0 = n_tile * k_fused_group;
  const std::size_t exp_rows = static_cast<std::size_t>(2 * inter);
  const std::int8_t* w_exp = w13_i8 + static_cast<std::size_t>(tile.expert) * exp_rows * hidden;
  const int k_steps = (hidden + k_bk - 1) / k_bk;

#pragma unroll 1
  for (int sub = half_idx * k_tm64; sub < tile.pairs; sub += k_tm128) {
    if (sub > half_idx * k_tm64) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n_rows = min(k_tm64, tile.pairs - sub);
    const int tok_a = (r0_ld < n_rows) ? work.pair_token[pb + r0_ld] : 0;
    if (tid < k_tm64) {
      s_x_scale[tid] = (tid < n_rows) ? __ldg(x_scale + work.pair_token[pb + tid]) : 0.0f;
    }

    std::uint32_t s0[8];
    std::uint32_t s1[8];
    std::uint32_t s2[8];
    std::uint32_t s3[8];

#pragma unroll 1
    for (int n_sub = 0; n_sub < 4; ++n_sub) {
      if (n_sub > 0) __syncthreads();
      const int n_base = n0 + n_sub * k_tn_up_out;
      const int g_out = n_base + r0_ld;
      const int w_row_g = kSplit ? g_out : (2 * g_out);
      const int w_row_u = kSplit ? (inter + g_out) : (2 * g_out + 1);
      const std::uint32_t swz_a = swizzle64_chunk(r0_ld, c_ld) * 16u;
      const std::uint32_t swz_bu = swizzle64_chunk(k_tn_up_out + r0_ld, c_ld) * 16u;

      auto load_stage = [&](int stage, int ks) {
        const std::uint32_t a_dst =
            sA_base + static_cast<std::uint32_t>(stage) * static_cast<std::uint32_t>(k_m64_a_stage_bytes) + swz_a;
        const std::uint32_t b_stage =
            sB_base + static_cast<std::uint32_t>(stage) * static_cast<std::uint32_t>(k_m64_b_stage_bytes);
        const int kb = ks * k_bk + (c_ld << 4);
        const int bytes_a = (r0_ld < n_rows && kb < hidden) ? 16 : 0;
        const int bytes_b = (kb < hidden) ? 16 : 0;
        cp_async16(a_dst, x_i8 + static_cast<std::size_t>(tok_a) * hidden + (bytes_a ? kb : 0), bytes_a);
        cp_async16(b_stage + swz_a, w_exp + static_cast<std::size_t>(w_row_g) * hidden + (bytes_b ? kb : 0), bytes_b);
        cp_async16(b_stage + swz_bu, w_exp + static_cast<std::size_t>(w_row_u) * hidden + (bytes_b ? kb : 0), bytes_b);
      };

      std::int32_t acc_g[k_mt][2][4];
      std::int32_t acc_u[k_mt][2][4];
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          acc_g[mt][nt][0] = acc_g[mt][nt][1] = acc_g[mt][nt][2] = acc_g[mt][nt][3] = 0;
          acc_u[mt][nt][0] = acc_u[mt][nt][1] = acc_u[mt][nt][2] = acc_u[mt][nt][3] = 0;
        }
      }

      load_stage(0, 0);
      cp_async_commit();
      if (k_steps > 1) {
        load_stage(1, 1);
        cp_async_commit();
      }

      int cur = 0;
      int pref = 2;
#pragma unroll 1
      for (int ks = 0; ks < k_steps; ++ks) {
        if (ks + 1 < k_steps) {
          cp_async_wait<1>();
        } else {
          cp_async_wait<0>();
        }
        __syncthreads();

        if (ks + 2 < k_steps) {
          load_stage(pref, ks + 2);
          cp_async_commit();
        }

        const std::uint32_t a_cur =
            sA_base + static_cast<std::uint32_t>(cur) * static_cast<std::uint32_t>(k_m64_a_stage_bytes);
        const std::uint32_t b_cur =
            sB_base + static_cast<std::uint32_t>(cur) * static_cast<std::uint32_t>(k_m64_b_stage_bytes);
        mma_step_up<k_mt>(acc_g, acc_u, a_cur, b_cur, wm, wn, lane);

        pref = cur;
        cur = (cur == 2) ? 0 : (cur + 1);
      }

      const float* sc_exp = w13_s_channel + static_cast<std::size_t>(tile.expert) * exp_rows;
      const int grp = lane >> 2;
      const int c2 = (lane & 3) * 2;
      auto pack_into = [&](std::uint32_t (&dst)[8]) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int gn0 = n_base + wn * 16 + nt * 8 + c2;
          const int gate_r0 = kSplit ? gn0 : (2 * gn0);
          const int gate_r1 = kSplit ? (gn0 + 1) : (2 * (gn0 + 1));
          const int up_r0 = kSplit ? (inter + gn0) : (2 * gn0 + 1);
          const int up_r1 = kSplit ? (inter + gn0 + 1) : (2 * (gn0 + 1) + 1);
          const float sc_g0 = __ldg(sc_exp + gate_r0);
          const float sc_g1 = __ldg(sc_exp + gate_r1);
          const float sc_u0 = __ldg(sc_exp + up_r0);
          const float sc_u1 = __ldg(sc_exp + up_r1);
#pragma unroll
          for (int mt = 0; mt < k_mt; ++mt) {
            const int r0 = wm * 32 + mt * 16 + grp;
            const int r1 = r0 + 8;
            const float xs0 = s_x_scale[r0];
            const float xs1 = s_x_scale[r1];
            const float v00 = eval_gated_act(static_cast<float>(acc_g[mt][nt][0]) * xs0 * sc_g0,
                                             static_cast<float>(acc_u[mt][nt][0]) * xs0 * sc_u0, work.shape.act);
            const float v01 = eval_gated_act(static_cast<float>(acc_g[mt][nt][1]) * xs0 * sc_g1,
                                             static_cast<float>(acc_u[mt][nt][1]) * xs0 * sc_u1, work.shape.act);
            const float v10 = eval_gated_act(static_cast<float>(acc_g[mt][nt][2]) * xs1 * sc_g0,
                                             static_cast<float>(acc_u[mt][nt][2]) * xs1 * sc_u0, work.shape.act);
            const float v11 = eval_gated_act(static_cast<float>(acc_g[mt][nt][3]) * xs1 * sc_g1,
                                             static_cast<float>(acc_u[mt][nt][3]) * xs1 * sc_u1, work.shape.act);
            dst[mt * 4 + nt * 2 + 0] = pack_bf16x2(v00, v01);
            dst[mt * 4 + nt * 2 + 1] = pack_bf16x2(v10, v11);
          }
        }
      };
      if (n_sub == 0) pack_into(s0);
      else if (n_sub == 1) pack_into(s1);
      else if (n_sub == 2) pack_into(s2);
      else pack_into(s3);
    }

    const int ep_tid = static_cast<int>(threadIdx.x);
    const int ep_warp = ep_tid >> 5;
    const int ep_lane = ep_tid & 31;
    const int ep_wm = ep_warp >> 2;
    const int ep_wn = ep_warp & 3;
    const int ep_grp = ep_lane >> 2;
    const int ep_c2 = (ep_lane & 3) * 2;
    const int hw = ep_tid >> 4;
    const int t = ep_tid & 15;
    const unsigned half_mask = (ep_lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
    auto* s_q = reinterpret_cast<std::uint32_t*>(dyn_smem);
    auto* s_rot = reinterpret_cast<float*>(dyn_smem + k_fused_up_q_bytes) + hw * k_fused_rot_stride;

#pragma unroll 1
    for (int mt = 0; mt < 2; ++mt) {
      const bool hi_mt = (mt != 0);
      __syncthreads();
      const int qr0 = ep_wm * 16 + ep_grp;
      auto write_sub = [&](int n_sub, const std::uint32_t (&sv)[8]) {
        const int col_pair_base = (n_sub * k_tn_up_out + ep_wn * 16 + ep_c2) >> 1;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const int col_pair = col_pair_base + nt * 4;
          s_q[qr0 * k_fused_q_stride_u32 + col_pair] = hi_mt ? sv[4 + nt * 2 + 0] : sv[nt * 2 + 0];
          s_q[(qr0 + 8) * k_fused_q_stride_u32 + col_pair] = hi_mt ? sv[4 + nt * 2 + 1] : sv[nt * 2 + 1];
        }
      };
      write_sub(0, s0);
      write_sub(1, s1);
      write_sub(2, s2);
      write_sub(3, s3);
      __syncthreads();

#pragma unroll 1
      for (int half = 0; half < 2; ++half) {
        const int row = half * 32 + mt * 16 + hw;
        if (row < n_rows) {
          const int q_row = half * 16 + hw;
          const uint4 raw0 = *reinterpret_cast<const uint4*>(s_q + q_row * k_fused_q_stride_u32 + t * 8);
          const uint4 raw1 = *reinterpret_cast<const uint4*>(s_q + q_row * k_fused_q_stride_u32 + t * 8 + 4);
          float v[16];
          float v_lo[8];
          float v_hi[8];
          unpack_bf16x8(raw0, v_lo);
          unpack_bf16x8(raw1, v_hi);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            v[j] = v_lo[j];
            v[j + 8] = v_hi[j];
          }
          if constexpr (kConvRot) {
            linear::rotate_group16(v, s_rot, t, half_mask);
          }
          float peak = 0.0f;
#pragma unroll
          for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[j]));
#pragma unroll
          for (int off = 8; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(half_mask, peak, off));
          const float top = fmaxf(peak, 1e-30f);
          const float inv = 127.0f / top;
          if (t == 0) {
            act_scale_out[static_cast<std::size_t>(n_tile) * total_pairs + static_cast<std::size_t>(pb + row)] =
                top * (1.0f / 127.0f);
          }
          *reinterpret_cast<uint4*>(act_i8_out + static_cast<std::size_t>(pb + row) * inter + n0 + t * 16) =
              pack_s8x16(v, inv);
        }
      }
    }
  }
}

__device__ __forceinline__ void flush_down_group256(std::int32_t (&i_acc)[4][2][4], float (&f_acc)[4][2][4],
                                                    const float* act_scale, std::size_t total_pairs, int pb, int n_rows,
                                                    int wm, int lane, int g) {
  const float* sc_g = act_scale + static_cast<std::size_t>(g) * total_pairs + pb;
  const int grp = lane >> 2;
#pragma unroll
  for (int mt = 0; mt < 4; ++mt) {
    const int r0 = wm * 64 + mt * 16 + grp;
    const int r1 = r0 + 8;
    const float sc0 = (r0 < n_rows) ? __ldg(sc_g + r0) : 0.0f;
    const float sc1 = (r1 < n_rows) ? __ldg(sc_g + r1) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      f_acc[mt][nt][0] = fmaf(static_cast<float>(i_acc[mt][nt][0]), sc0, f_acc[mt][nt][0]);
      f_acc[mt][nt][1] = fmaf(static_cast<float>(i_acc[mt][nt][1]), sc0, f_acc[mt][nt][1]);
      f_acc[mt][nt][2] = fmaf(static_cast<float>(i_acc[mt][nt][2]), sc1, f_acc[mt][nt][2]);
      f_acc[mt][nt][3] = fmaf(static_cast<float>(i_acc[mt][nt][3]), sc1, f_acc[mt][nt][3]);
      i_acc[mt][nt][0] = i_acc[mt][nt][1] = i_acc[mt][nt][2] = i_acc[mt][nt][3] = 0;
    }
  }
}

__device__ __forceinline__ void epilogue_down_n64(const float (&f_acc)[4][2][4], std::uint8_t* dyn_smem,
                                                  const float* w2_s_channel, const seppia::kernels::moe::RouteWork& work,
                                                  const seppia::kernels::moe::TileArgs& tile, __nv_bfloat16* down_out,
                                                  int pb, int n_rows, int n0, int hidden) {
  constexpr int k_out_stride = k_tn_down64 + 8;
  constexpr std::size_t k_out_bytes =
      static_cast<std::size_t>(k_tm128) * static_cast<std::size_t>(k_out_stride) * sizeof(__nv_bfloat16);
  static_assert(k_out_bytes + static_cast<std::size_t>(k_tm128) * sizeof(std::int32_t) <= k_fused_dn_smem_bytes);

  __syncthreads();
  const int ep_tid = static_cast<int>(threadIdx.x);
  const int ep_warp = ep_tid >> 5;
  const int ep_lane = ep_tid & 31;
  const int ep_wm = ep_warp >> 2;
  const int ep_wn = ep_warp & 3;
  const float* sc_exp = w2_s_channel + static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden);
  const int grp = ep_lane >> 2;
  const int c2 = (ep_lane & 3) * 2;
  const bool down_vec8 = ((hidden & 7) == 0) && is_aligned16(down_out);
  auto* s_out = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
  auto* s_pair_dst = reinterpret_cast<std::int32_t*>(dyn_smem + k_out_bytes);
  if (ep_tid < k_tm128) {
    s_pair_dst[ep_tid] = (ep_tid < n_rows) ? work.pair_dst[pb + ep_tid] : 0;
  }

  const int wm_row_base = ep_wm * 64;
  if (wm_row_base < n_rows) {
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int ln0 = ep_wn * 16 + nt * 8 + c2;
      const int gn0 = n0 + ln0;
      if (gn0 >= hidden) continue;
      const float sc0 = __ldg(sc_exp + gn0);
      const float sc1 = __ldg(sc_exp + gn0 + 1);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const int r0 = wm_row_base + mt * 16 + grp;
        const int r1 = r0 + 8;
        if (r0 < n_rows) {
          store_bf16_pair_aligned(s_out + r0 * k_out_stride + ln0, f_acc[mt][nt][0] * sc0, f_acc[mt][nt][1] * sc1);
        }
        if (r1 < n_rows) {
          store_bf16_pair_aligned(s_out + r1 * k_out_stride + ln0, f_acc[mt][nt][2] * sc0, f_acc[mt][nt][3] * sc1);
        }
      }
    }
  }
  __syncthreads();

  if (down_vec8) {
    constexpr int k_vecs_per_row = k_tn_down64 / 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx = ep_tid + i * k_threads;
      const int r = idx / k_vecs_per_row;
      const int vc = (idx - r * k_vecs_per_row) * 8;
      if (r < n_rows && n0 + vc < hidden) {
        const int dst_row = s_pair_dst[r];
        *reinterpret_cast<float4*>(down_out + static_cast<std::size_t>(dst_row) * hidden + n0 + vc) =
            *reinterpret_cast<const float4*>(s_out + r * k_out_stride + vc);
      }
    }
  } else {
    constexpr int k_pairs_per_row = k_tn_down64 / 2;
    for (int idx = ep_tid; idx < n_rows * k_pairs_per_row; idx += k_threads) {
      const int r = idx / k_pairs_per_row;
      const int lc = (idx - r * k_pairs_per_row) * 2;
      if (n0 + lc < hidden) {
        const int dst_row = s_pair_dst[r];
        *reinterpret_cast<__nv_bfloat162*>(down_out + static_cast<std::size_t>(dst_row) * hidden + n0 + lc) =
            *reinterpret_cast<const __nv_bfloat162*>(s_out + r * k_out_stride + lc);
      }
    }
  }
}

__global__ void __launch_bounds__(k_threads, 2)
wgemm_down_asym_i8_m128_n64_g256_kernel(const std::int8_t* __restrict__ act_i8, const float* __restrict__ act_scale,
                                        const std::int8_t* __restrict__ w2_i8, const float* __restrict__ w2_s_channel,
                                        seppia::kernels::moe::RouteWork work, __nv_bfloat16* __restrict__ down_out,
                                        std::size_t total_pairs) {
  constexpr int k_mt = 4;
  extern __shared__ __align__(128) std::uint8_t dyn_smem[];
  constexpr std::uint32_t k_sb_off = static_cast<std::uint32_t>(k_m128_stages * k_dn64_a_stage_bytes);
  const std::uint32_t sA_base = smem_addr(dyn_smem);

  const int hidden = work.shape.hidden;
  const int inter = work.shape.inter;
  const int ntiles_n = (hidden + k_tn_down64 - 1) / k_tn_down64;
  int tile_idx = 0;
  int n_tile = 0;
  decode_swizzled_blk(static_cast<int>(blockIdx.x), ntiles_n, tile_idx, n_tile);
  if (tile_idx >= *work.tiles_n) return;

  const seppia::kernels::moe::TileArgs tile = work.tiles[tile_idx];
  if (tile.pairs <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int n0 = n_tile * k_tn_down64;
  const int k_steps = inter / k_bk;

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm128) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n_rows = min(k_tm128, tile.pairs - sub);
    const int r0_ld = tid >> 2;
    const int c_ld = tid & 3;
    const std::uint32_t swz0 = swizzle64_chunk(r0_ld, c_ld) * 16u;

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t a_stage =
          sA_base + static_cast<std::uint32_t>(stage) * static_cast<std::uint32_t>(k_dn64_a_stage_bytes);
      const std::uint32_t b_stage =
          sA_base + k_sb_off + static_cast<std::uint32_t>(stage) * static_cast<std::uint32_t>(k_dn64_b_stage_bytes);
      const int kb = ks * k_bk + (c_ld << 4);
      const int bytes_a0 = (r0_ld < n_rows) ? 16 : 0;
      const int bytes_a1 = (64 + r0_ld < n_rows) ? 16 : 0;
      const int safe_r0 = (r0_ld < n_rows) ? (pb + r0_ld) : pb;
      const int safe_r1 = (64 + r0_ld < n_rows) ? (pb + 64 + r0_ld) : pb;
      const int gn = n0 + r0_ld;
      const bool b_valid = (gn < hidden);
      const int bytes_b = b_valid ? 16 : 0;
      cp_async16(a_stage + swz0, act_i8 + static_cast<std::size_t>(safe_r0) * inter + (bytes_a0 ? kb : 0), bytes_a0);
      cp_async16(a_stage + swz0 + 4096u, act_i8 + static_cast<std::size_t>(safe_r1) * inter + (bytes_a1 ? kb : 0),
                 bytes_a1);
      cp_async16(b_stage + swz0,
                 w2_i8 +
                     (static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden) +
                      static_cast<std::size_t>(b_valid ? gn : 0)) *
                         inter +
                     (bytes_b ? kb : 0),
                 bytes_b);
    };

    std::int32_t i_acc[k_mt][2][4];
    float f_acc[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        i_acc[mt][nt][0] = i_acc[mt][nt][1] = i_acc[mt][nt][2] = i_acc[mt][nt][3] = 0;
        f_acc[mt][nt][0] = f_acc[mt][nt][1] = f_acc[mt][nt][2] = f_acc[mt][nt][3] = 0.0f;
      }
    }

    load_stage(0, 0);
    cp_async_commit();
    if (k_steps > 1) {
      load_stage(1, 1);
      cp_async_commit();
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    int cur = 0;
#pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
      if (ks + 1 < k_steps) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (ks + 2 < k_steps) {
        const int pref = (cur == 0) ? 2 : (cur - 1);
        load_stage(pref, ks + 2);
        cp_async_commit();
      }

      const std::uint32_t a_cur =
          sA_base + static_cast<std::uint32_t>(cur) * static_cast<std::uint32_t>(k_dn64_a_stage_bytes);
      const std::uint32_t b_cur =
          sA_base + k_sb_off + static_cast<std::uint32_t>(cur) * static_cast<std::uint32_t>(k_dn64_b_stage_bytes);
      mma_step_down_n64(i_acc, a_cur, b_cur, wm, wn, lane);

      if ((ks & 3) == 3) {
        flush_down_group256(i_acc, f_acc, act_scale, total_pairs, pb, n_rows, wm, lane, ks >> 2);
      }

      cur = (cur == 2) ? 0 : (cur + 1);
    }

    epilogue_down_n64(f_acc, dyn_smem, w2_s_channel, work, tile, down_out, pb, n_rows, n0, hidden);
  }
}

template <bool kPerExpert, bool kGroup16>
__global__ void __launch_bounds__(k_threads, 2)
wgemm_down_asym_w4_m128_n64_g256_kernel(const std::int8_t* __restrict__ act_i8, const float* __restrict__ act_scale,
                                        const std::uint8_t* __restrict__ w2_codes,
                                        const float* __restrict__ w2_codebook,
                                        const std::uint8_t* __restrict__ w2_s_rel,
                                        const float* __restrict__ w2_s_channel, int group_size,
                                        seppia::kernels::moe::RouteWork work, __nv_bfloat16* __restrict__ down_out,
                                        std::size_t total_pairs) {
  constexpr int k_mt = 4;
  extern __shared__ __align__(128) std::uint8_t dyn_smem[];
  __shared__ float sh_e4m3[256];
  __shared__ float sh_cb[linear::asym_w4a8::k_codebook_size];
  constexpr std::uint32_t k_sb_off = static_cast<std::uint32_t>(k_m128_stages * k_dn64_a_stage_bytes);
  const std::uint32_t sA_base = smem_addr(dyn_smem);

  const int hidden = work.shape.hidden;
  const int inter = work.shape.inter;
  const int ntiles_n = (hidden + k_tn_down64 - 1) / k_tn_down64;
  int tile_idx = 0;
  int n_tile = 0;
  decode_swizzled_blk(static_cast<int>(blockIdx.x), ntiles_n, tile_idx, n_tile);
  if (tile_idx >= *work.tiles_n) return;

  const seppia::kernels::moe::TileArgs tile = work.tiles[tile_idx];
  if (tile.pairs <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  sh_e4m3[tid] = linear::asym_w4a8::decode_e4m3fn_f32(static_cast<std::uint8_t>(tid));
  if (tid < linear::asym_w4a8::k_codebook_size) {
    const float* cb_src = kPerExpert ? (w2_codebook + static_cast<std::size_t>(tile.expert) *
                                                          linear::asym_w4a8::k_codebook_size)
                                     : w2_codebook;
    sh_cb[tid] = __ldg(cb_src + tid);
  }
  __syncthreads();

  const int n0 = n_tile * k_tn_down64;
  const int k_steps = inter / k_bk;
  const int half_k = inter >> 1;
  const int s_rel_cols = kGroup16 ? (inter >> 4) : (inter / group_size);

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm128) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n_rows = min(k_tm128, tile.pairs - sub);
    const int r0_ld = tid >> 2;
    const int c_ld = tid & 3;
    const std::uint32_t swz0 = swizzle64_chunk(r0_ld, c_ld) * 16u;

    auto load_stage = [&](int stage, int ks) {
      const std::uint32_t a_stage =
          sA_base + static_cast<std::uint32_t>(stage) * static_cast<std::uint32_t>(k_dn64_a_stage_bytes);
      const int kb = ks * k_bk + (c_ld << 4);
      const int bytes_a0 = (r0_ld < n_rows) ? 16 : 0;
      const int bytes_a1 = (64 + r0_ld < n_rows) ? 16 : 0;
      const int safe_r0 = (r0_ld < n_rows) ? (pb + r0_ld) : pb;
      const int safe_r1 = (64 + r0_ld < n_rows) ? (pb + 64 + r0_ld) : pb;
      cp_async16(a_stage + swz0, act_i8 + static_cast<std::size_t>(safe_r0) * inter + (bytes_a0 ? kb : 0), bytes_a0);
      cp_async16(a_stage + swz0 + 4096u, act_i8 + static_cast<std::size_t>(safe_r1) * inter + (bytes_a1 ? kb : 0),
                 bytes_a1);

      const int gn = n0 + r0_ld;
      uint4 w16 = make_uint4(0u, 0u, 0u, 0u);
      if (gn < hidden) {
        const std::size_t row_g =
            static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden) + static_cast<std::size_t>(gn);
        const int g16 = (ks << 2) + c_ld;
        const int sr_idx = kGroup16 ? g16 : ((g16 << 4) / group_size);
        const float sr = sh_e4m3[__ldg(w2_s_rel + row_g * static_cast<std::size_t>(s_rel_cols) + sr_idx)];
        const uint2 raw =
            __ldg(reinterpret_cast<const uint2*>(w2_codes + row_g * static_cast<std::size_t>(half_k) + (g16 << 3)));
        w16 = linear::asym_w4a8::unpack_group16_to_i8x16(raw, sh_cb, sr);
      }
      auto* b_dst = reinterpret_cast<uint4*>(
          dyn_smem + k_sb_off + static_cast<std::size_t>(stage) * k_dn64_b_stage_bytes + swz0);
      *b_dst = w16;
    };

    std::int32_t i_acc[k_mt][2][4];
    float f_acc[k_mt][2][4];
#pragma unroll
    for (int mt = 0; mt < k_mt; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        i_acc[mt][nt][0] = i_acc[mt][nt][1] = i_acc[mt][nt][2] = i_acc[mt][nt][3] = 0;
        f_acc[mt][nt][0] = f_acc[mt][nt][1] = f_acc[mt][nt][2] = f_acc[mt][nt][3] = 0.0f;
      }
    }

    load_stage(0, 0);
    cp_async_commit();
    if (k_steps > 1) {
      load_stage(1, 1);
      cp_async_commit();
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    int cur = 0;
#pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
      if (ks + 1 < k_steps) {
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();

      if (ks + 2 < k_steps) {
        const int pref = (cur == 0) ? 2 : (cur - 1);
        load_stage(pref, ks + 2);
        cp_async_commit();
      }

      const std::uint32_t a_cur =
          sA_base + static_cast<std::uint32_t>(cur) * static_cast<std::uint32_t>(k_dn64_a_stage_bytes);
      const std::uint32_t b_cur =
          sA_base + k_sb_off + static_cast<std::uint32_t>(cur) * static_cast<std::uint32_t>(k_dn64_b_stage_bytes);
      mma_step_down_n64(i_acc, a_cur, b_cur, wm, wn, lane);

      if ((ks & 3) == 3) {
        flush_down_group256(i_acc, f_acc, act_scale, total_pairs, pb, n_rows, wm, lane, ks >> 2);
      }

      cur = (cur == 2) ? 0 : (cur + 1);
    }

    epilogue_down_n64(f_acc, dyn_smem, w2_s_channel, work, tile, down_out, pb, n_rows, n0, hidden);
  }
}

W4A8TilePath resolve_w4a8_tile_path(int tokens, const seppia::weights::MoeShape& s, int k_dim, int route_tile_rows,
                                    std::optional<W4A8TilePath> tile_path) {
  if (tile_path.has_value() && *tile_path == W4A8TilePath::m64_2stage) {
    return W4A8TilePath::m64_2stage;
  }
  const int cc = kernels::device_cc();
  const int smem_optin_i = kernels::device_smem_per_block_optin();
  const std::size_t smem_optin = smem_optin_i > 0 ? static_cast<std::size_t>(smem_optin_i) : 0u;
  if (tile_path.has_value()) {
    TELA_CHECK(pick_w4a8_tile_path(k_w4a8_m128_tile_rows, 1, 1, k_w4a8_m128_min_k, cc, smem_optin) ==
                   W4A8TilePath::m128_3stage,
               "moe::w4a8_convrot: m128_3stage requires cc >= 86 and >= 49152 B opt-in SMEM");
    return W4A8TilePath::m128_3stage;
  }
  return pick_w4a8_tile_path(tokens, s.top_k, s.experts, k_dim, cc, smem_optin, route_tile_rows);
}

void quantize_asym_act(const __nv_bfloat16* x, int rows, int cols, bool use_rot, void* act_mem, std::int8_t*& out_i8,
                       float*& out_scale, cudaStream_t stream) {
  const linear::int8::CodedBuf cb = linear::int8::coded_at(act_mem, rows, cols);
  out_i8 = cb.codes;
  out_scale = cb.scale;
  if (use_rot) {
    (void)linear::int8::quantize(linear::Input::plain, x, rows, cols, act_mem, stream);
  } else {
    kernels::require_seppia_kernels(kernels::device_cc(), "moe::w4a8_convrot non-convrot quantize_int8");
    seppia::kernels::moe::quantize_int8(reinterpret_cast<const std::uint16_t*>(x), rows, cols, cb.codes, cb.scale,
                                        stream);
  }
}

void validate_asym_up_shape(const AsymW4A8Expert& expert, const seppia::weights::MoeShape& s, const char* tag) {
  TELA_CHECK(s.hidden > 0 && s.inter > 0 && s.experts > 0 && s.top_k > 0, std::string(tag) + ": invalid shape");
  TELA_CHECK(linear::asym_w4a8::valid_bits_cols(expert.w13_is_sym_int4 ? 4 : expert.w13_bits, s.hidden) &&
                 (expert.w13_is_sym_int4 ||
                  (expert.group_size > 0 && (expert.group_size % 16) == 0 && (s.hidden % expert.group_size) == 0)),
             std::string(tag) + ": invalid hidden/bits/group_size alignment");
  TELA_CHECK(expert.convrot_groupsize == 0 ||
                 (expert.convrot_groupsize == linear::convrot::k_group_size && (s.hidden % 256) == 0),
             std::string(tag) + ": invalid convrot_groupsize");
  TELA_CHECK(expert.gate_up != seppia::weights::GateUpLayout::nongated && seppia::weights::is_gated_moe_act(s.act),
             std::string(tag) + ": requires gated swiglu/swiglu7");
}

void validate_asym_down_shape(const AsymW4A8Expert& expert, const seppia::weights::MoeShape& s, const char* tag) {
  TELA_CHECK(s.hidden > 0 && (s.hidden % 2) == 0 && s.inter > 0 && s.experts > 0 && s.top_k > 0,
             std::string(tag) + ": invalid shape");
  TELA_CHECK(linear::asym_w4a8::valid_bits_cols(expert.w2_is_sym_int4 ? 4 : expert.w2_bits, s.inter) &&
                 (expert.w2_is_sym_int4 ||
                  (expert.group_size > 0 && (expert.group_size % 16) == 0 && (s.inter % expert.group_size) == 0)),
             std::string(tag) + ": invalid inter/bits/group_size alignment");
  TELA_CHECK(expert.convrot_groupsize == 0 ||
                 (expert.convrot_groupsize == linear::convrot::k_group_size && (s.inter % 256) == 0),
             std::string(tag) + ": invalid convrot_groupsize");
}

struct FusedDownLaunch {
  int pairs = 0;
  unsigned grid_x = 0;
  const std::int8_t* act_i8 = nullptr;
  const float* act_scale = nullptr;
  std::size_t fused_bytes = 0;
  std::size_t down_bytes = 0;
};

FusedDownLaunch prepare_fused_down_launch(const AsymW4A8Expert& expert, const void* act_i8_buf,
                                          std::size_t act_i8_bytes, int tokens,
                                          const seppia::kernels::moe::RouteWork& work, const __nv_bfloat16* down,
                                          const char* tag) {
  const seppia::weights::MoeShape& s = work.shape;
  TELA_CHECK(act_i8_buf != nullptr && down != nullptr && expert.w2_s_channel != nullptr,
             std::string(tag) + ": null pointer");
  TELA_CHECK(work.tiles_n != nullptr && work.tiles != nullptr && work.pair_dst != nullptr,
             std::string(tag) + ": null RouteWork pointer");
  TELA_CHECK(is_aligned16(act_i8_buf) && (reinterpret_cast<std::uintptr_t>(down) & 3u) == 0u,
             std::string(tag) + ": act_i8_buf must be 16B aligned and down 4B aligned");
  TELA_CHECK(kernels::device_cc() >= 80 &&
                 static_cast<std::size_t>(kernels::device_smem_per_block_optin()) >= k_w4a8_fused_smem_bytes,
             std::string(tag) + ": requires SM >= 8.0 with >= 38144 B opt-in shared memory");

  const int pairs = checked::narrow<int>(checked::mul(tokens, s.top_k));
  const std::size_t fused_bytes = asym_w4a8_fused_act_bytes(s, tokens);
  const std::size_t down_bytes = checked::mul(checked::mul(pairs, s.hidden), sizeof(__nv_bfloat16));
  TELA_CHECK(fused_bytes > 0u && act_i8_bytes >= fused_bytes, std::string(tag) + ": insufficient act_i8_buf");
  TELA_CHECK(!tela::overlaps(act_i8_buf, fused_bytes, down, down_bytes),
             std::string(tag) + ": act_i8_buf overlaps down");

  const int tr = work.tile_rows > 0 ? work.tile_rows : seppia::kernels::moe::tile_rows(tokens);
  const std::int64_t row_tiles =
      tela::round_up((static_cast<std::int64_t>(pairs) + tr - 1) / tr + s.experts, std::int64_t{k_grid_tile_group});
  const std::int64_t grid_x = static_cast<std::int64_t>(tela::div_up(s.hidden, k_tn_down64)) * row_tiles;
  TELA_CHECK(grid_x <= std::numeric_limits<int>::max(), std::string(tag) + ": grid overflow");

  const std::size_t codes_b = checked::round_up(checked::mul(pairs, s.inter), std::size_t{256});
  FusedDownLaunch out{};
  out.pairs = pairs;
  out.grid_x = static_cast<unsigned>(grid_x);
  out.act_i8 = static_cast<const std::int8_t*>(act_i8_buf);
  out.act_scale = reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(act_i8_buf) + codes_b);
  out.fused_bytes = fused_bytes;
  out.down_bytes = down_bytes;
  return out;
}

}  // namespace

std::size_t asym_w4a8_up_unpacked_bytes(const seppia::weights::MoeShape& shape) noexcept {
  if (shape.experts <= 0 || shape.inter <= 0 || shape.hidden <= 0) return 0u;
  return tela::round_up(static_cast<std::size_t>(shape.experts) * (std::size_t{2} * static_cast<std::size_t>(shape.inter)) *
                            static_cast<std::size_t>(shape.hidden),
                        std::size_t{256});
}

std::size_t asym_w4a8_down_unpacked_bytes(const seppia::weights::MoeShape& shape) noexcept {
  if (shape.experts <= 0 || shape.hidden <= 0 || shape.inter <= 0) return 0u;
  return tela::round_up(static_cast<std::size_t>(shape.experts) * static_cast<std::size_t>(shape.hidden) *
                            static_cast<std::size_t>(shape.inter),
                        std::size_t{256});
}

std::size_t asym_w4a8_up_act_workspace_bytes(const seppia::weights::MoeShape& shape, int tokens) noexcept {
  if (tokens <= 0 || shape.hidden <= 0) return 0u;
  return tela::round_up(linear::int8::coded_bytes(linear::Input::plain, tokens, shape.hidden), std::size_t{256});
}

std::size_t asym_w4a8_down_act_workspace_bytes(const seppia::weights::MoeShape& shape, int tokens) noexcept {
  if (tokens <= 0 || shape.top_k <= 0 || shape.inter <= 0) return 0u;
  const std::size_t pairs = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(shape.top_k);
  if (pairs > static_cast<std::size_t>(std::numeric_limits<int>::max())) return 0u;
  return tela::round_up(linear::int8::coded_bytes(linear::Input::plain, static_cast<int>(pairs), shape.inter),
                        std::size_t{256});
}

std::size_t asym_w4a8_fused_act_bytes(const seppia::weights::MoeShape& shape, int tokens) noexcept {
  if (tokens <= 0 || shape.top_k <= 0 || shape.inter <= 0 || (shape.inter % k_fused_group) != 0) return 0u;
  const auto tk = static_cast<std::size_t>(shape.top_k);
  const auto tok = static_cast<std::size_t>(tokens);
  if (tok > static_cast<std::size_t>(std::numeric_limits<int>::max()) / tk) return 0u;
  const std::size_t pairs = tok * tk;
  const auto inter = static_cast<std::size_t>(shape.inter);
  constexpr std::size_t k_max = std::numeric_limits<std::size_t>::max();
  if (pairs > (k_max - 255u) / inter) return 0u;
  const std::size_t codes_b = tela::round_up(pairs * inter, std::size_t{256});
  const std::size_t scale_row = (inter / static_cast<std::size_t>(k_fused_group)) * sizeof(float);
  if (pairs > (k_max - 255u) / scale_row) return 0u;
  const std::size_t scales_b = tela::round_up(pairs * scale_row, std::size_t{256});
  if (codes_b > k_max - scales_b) return 0u;
  return codes_b + scales_b;
}

void unpack_up_asym_w4a8(const AsymW4A8Expert& expert, const seppia::weights::MoeShape& shape, std::int8_t* w13_i8,
                         cudaStream_t stream) {
  validate_asym_up_shape(expert, shape, "moe::unpack_up_asym_w4a8");
  TELA_CHECK(expert.w13_codes != nullptr && w13_i8 != nullptr &&
                 (expert.w13_is_sym_int4 || (expert.w13_codebook != nullptr && expert.w13_s_rel != nullptr)),
             "moe::unpack_up_asym_w4a8: null pointer");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(expert.w13_codes) & 7u) == 0u && is_aligned16(w13_i8),
             "moe::unpack_up_asym_w4a8: w13_codes must be 8B aligned and w13_i8 16B aligned");
  if (expert.w13_is_sym_int4) {
    linear::asym_w4a8::unpack_sym_i4_to_i8(expert.w13_codes, w13_i8, shape.experts * 2 * shape.inter, shape.hidden,
                                           stream);
    return;
  }
  linear::asym_w4a8::unpack_to_i8(expert.w13_codes, expert.w13_codebook, expert.w13_s_rel, w13_i8,
                                  shape.experts * 2 * shape.inter, shape.hidden, expert.group_size,
                                  expert.codebook_per_expert ? (2 * shape.inter) : 0, stream, expert.w13_bits);
}

void unpack_down_asym_w4a8(const AsymW4A8Expert& expert, const seppia::weights::MoeShape& shape, std::int8_t* w2_i8,
                           cudaStream_t stream) {
  validate_asym_down_shape(expert, shape, "moe::unpack_down_asym_w4a8");
  TELA_CHECK(expert.w2_codes != nullptr && w2_i8 != nullptr &&
                 (expert.w2_is_sym_int4 || (expert.w2_codebook != nullptr && expert.w2_s_rel != nullptr)),
             "moe::unpack_down_asym_w4a8: null pointer");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(expert.w2_codes) & 7u) == 0u && is_aligned16(w2_i8),
             "moe::unpack_down_asym_w4a8: w2_codes must be 8B aligned and w2_i8 16B aligned");
  if (expert.w2_is_sym_int4) {
    linear::asym_w4a8::unpack_sym_i4_to_i8(expert.w2_codes, w2_i8, shape.experts * shape.hidden, shape.inter, stream);
    return;
  }
  linear::asym_w4a8::unpack_to_i8(expert.w2_codes, expert.w2_codebook, expert.w2_s_rel, w2_i8,
                                  shape.experts * shape.hidden, shape.inter, expert.group_size,
                                  expert.codebook_per_expert ? shape.hidden : 0, stream, expert.w2_bits);
}

void wgemm_up_asym_w4a8_preunpacked(const AsymW4A8Expert& expert, const std::int8_t* w13_i8, const __nv_bfloat16* x,
                                    int tokens, const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* act,
                                    void* act_ws, std::size_t act_ws_bytes, cudaStream_t stream,
                                    std::optional<W4A8TilePath> tile_path) {
  TELA_CHECK(tokens >= 0, "moe::wgemm_up_asym_w4a8_preunpacked: negative tokens");
  const seppia::weights::MoeShape& s = work.shape;
  validate_asym_up_shape(expert, s, "moe::wgemm_up_asym_w4a8_preunpacked");
  if (tokens == 0) return;

  TELA_CHECK(x != nullptr && act != nullptr && w13_i8 != nullptr && expert.w13_s_channel != nullptr,
             "moe::wgemm_up_asym_w4a8_preunpacked: null pointer");
  TELA_CHECK(work.tiles_n != nullptr && work.tiles != nullptr && work.pair_token != nullptr,
             "moe::wgemm_up_asym_w4a8_preunpacked: null RouteWork pointer");
  TELA_CHECK(is_aligned16(x) && is_aligned16(w13_i8),
             "moe::wgemm_up_asym_w4a8_preunpacked: x and w13_i8 must be 16-byte aligned");

  const std::size_t x_bytes =
      static_cast<std::size_t>(tokens) * static_cast<std::size_t>(s.hidden) * sizeof(__nv_bfloat16);
  const std::size_t act_bytes = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(s.top_k) *
                                static_cast<std::size_t>(s.inter) * sizeof(__nv_bfloat16);
  TELA_CHECK(!tela::overlaps(x, x_bytes, act, act_bytes), "moe::wgemm_up_asym_w4a8_preunpacked: x overlaps act");

  const std::size_t q_bytes = asym_w4a8_up_act_workspace_bytes(s, tokens);
  const std::size_t w_bytes = asym_w4a8_up_unpacked_bytes(s);
  TELA_CHECK(act_ws != nullptr && act_ws_bytes >= q_bytes,
             "moe::wgemm_up_asym_w4a8_preunpacked: insufficient activation workspace");
  TELA_CHECK(is_aligned16(act_ws), "moe::wgemm_up_asym_w4a8_preunpacked: act_ws must be 16-byte aligned");
  TELA_CHECK(!tela::overlaps(act_ws, q_bytes, x, x_bytes) && !tela::overlaps(act_ws, q_bytes, act, act_bytes) &&
                 !tela::overlaps(act_ws, q_bytes, w13_i8, w_bytes) && !tela::overlaps(act, act_bytes, w13_i8, w_bytes),
             "moe::wgemm_up_asym_w4a8_preunpacked: buffer overlap detected");

  const int tr = work.tile_rows > 0 ? work.tile_rows : seppia::kernels::moe::tile_rows(tokens);
  const W4A8TilePath path = resolve_w4a8_tile_path(tokens, s, s.hidden, tr, tile_path);

  const bool use_rot = (expert.convrot_groupsize == linear::convrot::k_group_size);
  std::int8_t* x_i8 = nullptr;
  float* x_scale = nullptr;
  quantize_asym_act(x, tokens, s.hidden, use_rot, act_ws, x_i8, x_scale, stream);

  const std::int64_t pairs = static_cast<std::int64_t>(tokens) * s.top_k;
  const std::int64_t row_tiles = tela::round_up((pairs + tr - 1) / tr + s.experts, std::int64_t{k_grid_tile_group});
  const std::int64_t grid_x = static_cast<std::int64_t>(tela::div_up(s.inter, k_tn_up_out)) * row_tiles;
  TELA_CHECK(grid_x <= std::numeric_limits<int>::max(), "moe::wgemm_up_asym_w4a8_preunpacked: grid overflow");

  const bool is_split = (expert.gate_up == seppia::weights::GateUpLayout::split);
  switch (path) {
    case W4A8TilePath::m64_2stage:
      if (is_split) {
        wgemm_up_asym_i8_m64_2stage_kernel<true><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(
            x_i8, x_scale, w13_i8, expert.w13_s_channel, work, act);
      } else {
        wgemm_up_asym_i8_m64_2stage_kernel<false><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(
            x_i8, x_scale, w13_i8, expert.w13_s_channel, work, act);
      }
      break;
    case W4A8TilePath::m128_3stage: {
      constexpr int k_dyn_bytes = static_cast<int>(k_w4a8_m128_3stage_smem_bytes);
      if (is_split) {
        (void)kernels::configure_smem<wgemm_up_asym_i8_m128_3stage_kernel<true>, true>(k_dyn_bytes);
        wgemm_up_asym_i8_m128_3stage_kernel<true>
            <<<static_cast<unsigned>(grid_x), k_threads, k_w4a8_m128_3stage_smem_bytes, stream>>>(
                x_i8, x_scale, w13_i8, expert.w13_s_channel, work, act);
      } else {
        (void)kernels::configure_smem<wgemm_up_asym_i8_m128_3stage_kernel<false>, true>(k_dyn_bytes);
        wgemm_up_asym_i8_m128_3stage_kernel<false>
            <<<static_cast<unsigned>(grid_x), k_threads, k_w4a8_m128_3stage_smem_bytes, stream>>>(
                x_i8, x_scale, w13_i8, expert.w13_s_channel, work, act);
      }
      break;
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void wgemm_down_asym_w4a8_preunpacked(const AsymW4A8Expert& expert, const std::int8_t* w2_i8, const __nv_bfloat16* act,
                                      int tokens, const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* down,
                                      void* act_ws, std::size_t act_ws_bytes, cudaStream_t stream,
                                      std::optional<W4A8TilePath> tile_path) {
  TELA_CHECK(tokens >= 0, "moe::wgemm_down_asym_w4a8_preunpacked: negative tokens");
  const seppia::weights::MoeShape& s = work.shape;
  validate_asym_down_shape(expert, s, "moe::wgemm_down_asym_w4a8_preunpacked");
  if (tokens == 0) return;

  TELA_CHECK(act != nullptr && down != nullptr && w2_i8 != nullptr && expert.w2_s_channel != nullptr,
             "moe::wgemm_down_asym_w4a8_preunpacked: null pointer");
  TELA_CHECK(work.tiles_n != nullptr && work.tiles != nullptr && work.pair_dst != nullptr,
             "moe::wgemm_down_asym_w4a8_preunpacked: null RouteWork pointer");
  TELA_CHECK(is_aligned16(act) && is_aligned16(w2_i8) && (reinterpret_cast<std::uintptr_t>(down) & 3u) == 0u,
             "moe::wgemm_down_asym_w4a8_preunpacked: act/w2_i8 must be 16B aligned and down 4B aligned");

  const int pairs = checked::narrow<int>(checked::mul(tokens, s.top_k));
  const std::size_t act_bytes =
      static_cast<std::size_t>(pairs) * static_cast<std::size_t>(s.inter) * sizeof(__nv_bfloat16);
  const std::size_t down_bytes =
      static_cast<std::size_t>(pairs) * static_cast<std::size_t>(s.hidden) * sizeof(__nv_bfloat16);
  TELA_CHECK(!tela::overlaps(act, act_bytes, down, down_bytes),
             "moe::wgemm_down_asym_w4a8_preunpacked: act overlaps down");

  const std::size_t q_bytes = asym_w4a8_down_act_workspace_bytes(s, tokens);
  const std::size_t w_bytes = asym_w4a8_down_unpacked_bytes(s);
  TELA_CHECK(act_ws != nullptr && act_ws_bytes >= q_bytes,
             "moe::wgemm_down_asym_w4a8_preunpacked: insufficient activation workspace");
  TELA_CHECK(is_aligned16(act_ws), "moe::wgemm_down_asym_w4a8_preunpacked: act_ws must be 16-byte aligned");
  TELA_CHECK(!tela::overlaps(act_ws, q_bytes, act, act_bytes) && !tela::overlaps(act_ws, q_bytes, down, down_bytes) &&
                 !tela::overlaps(act_ws, q_bytes, w2_i8, w_bytes) && !tela::overlaps(down, down_bytes, w2_i8, w_bytes),
             "moe::wgemm_down_asym_w4a8_preunpacked: buffer overlap detected");

  const int tr = work.tile_rows > 0 ? work.tile_rows : seppia::kernels::moe::tile_rows(tokens);
  const W4A8TilePath path = resolve_w4a8_tile_path(tokens, s, s.inter, tr, tile_path);

  const bool use_rot = (expert.convrot_groupsize == linear::convrot::k_group_size);
  std::int8_t* act_i8 = nullptr;
  float* act_scale = nullptr;
  quantize_asym_act(act, pairs, s.inter, use_rot, act_ws, act_i8, act_scale, stream);

  const std::int64_t row_tiles =
      tela::round_up((static_cast<std::int64_t>(pairs) + tr - 1) / tr + s.experts, std::int64_t{k_grid_tile_group});
  const std::int64_t grid_x = static_cast<std::int64_t>(tela::div_up(s.hidden, k_tn_down)) * row_tiles;
  TELA_CHECK(grid_x <= std::numeric_limits<int>::max(), "moe::wgemm_down_asym_w4a8_preunpacked: grid overflow");

  switch (path) {
    case W4A8TilePath::m64_2stage:
      wgemm_down_asym_i8_m64_2stage_kernel<<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(
          act_i8, act_scale, w2_i8, expert.w2_s_channel, work, down);
      break;
    case W4A8TilePath::m128_3stage: {
      constexpr int k_dyn_bytes = static_cast<int>(k_w4a8_m128_3stage_smem_bytes);
      (void)kernels::configure_smem<wgemm_down_asym_i8_m128_3stage_kernel, true>(k_dyn_bytes);
      wgemm_down_asym_i8_m128_3stage_kernel
          <<<static_cast<unsigned>(grid_x), k_threads, k_w4a8_m128_3stage_smem_bytes, stream>>>(
              act_i8, act_scale, w2_i8, expert.w2_s_channel, work, down);
      break;
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void wgemm_up_asym_w4a8(const AsymW4A8Expert& expert, const __nv_bfloat16* x, int tokens,
                        const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* act, void* workspace,
                        std::size_t ws_bytes, cudaStream_t stream, std::optional<W4A8TilePath> tile_path) {
  TELA_CHECK(tokens >= 0, "moe::wgemm_up_asym_w4a8: negative tokens");
  const seppia::weights::MoeShape& s = work.shape;
  validate_asym_up_shape(expert, s, "moe::wgemm_up_asym_w4a8");
  if (tokens == 0) return;

  const std::size_t q_bytes = asym_w4a8_up_act_workspace_bytes(s, tokens);
  const std::size_t w_bytes = asym_w4a8_up_unpacked_bytes(s);
  const std::size_t need = q_bytes + w_bytes;
  TELA_CHECK(workspace != nullptr && ws_bytes >= need, "moe::wgemm_up_asym_w4a8: insufficient workspace");
  TELA_CHECK(is_aligned16(workspace), "moe::wgemm_up_asym_w4a8: workspace must be 16-byte aligned");

  const std::size_t x_bytes =
      static_cast<std::size_t>(tokens) * static_cast<std::size_t>(s.hidden) * sizeof(__nv_bfloat16);
  const std::size_t act_bytes = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(s.top_k) *
                                static_cast<std::size_t>(s.inter) * sizeof(__nv_bfloat16);
  TELA_CHECK(!tela::overlaps(workspace, need, x, x_bytes) && !tela::overlaps(workspace, need, act, act_bytes),
             "moe::wgemm_up_asym_w4a8: workspace overlaps x or act");

  auto* w13_i8 = reinterpret_cast<std::int8_t*>(static_cast<std::uint8_t*>(workspace) + q_bytes);
  unpack_up_asym_w4a8(expert, s, w13_i8, stream);
  wgemm_up_asym_w4a8_preunpacked(expert, w13_i8, x, tokens, work, act, workspace, q_bytes, stream, tile_path);
}

void wgemm_down_asym_w4a8(const AsymW4A8Expert& expert, const __nv_bfloat16* act, int tokens,
                          const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* down, void* workspace,
                          std::size_t ws_bytes, cudaStream_t stream, std::optional<W4A8TilePath> tile_path) {
  TELA_CHECK(tokens >= 0, "moe::wgemm_down_asym_w4a8: negative tokens");
  const seppia::weights::MoeShape& s = work.shape;
  validate_asym_down_shape(expert, s, "moe::wgemm_down_asym_w4a8");
  if (tokens == 0) return;

  const std::size_t q_bytes = asym_w4a8_down_act_workspace_bytes(s, tokens);
  const std::size_t w_bytes = asym_w4a8_down_unpacked_bytes(s);
  const std::size_t need = q_bytes + w_bytes;
  TELA_CHECK(workspace != nullptr && ws_bytes >= need, "moe::wgemm_down_asym_w4a8: insufficient workspace");
  TELA_CHECK(is_aligned16(workspace), "moe::wgemm_down_asym_w4a8: workspace must be 16-byte aligned");

  const int pairs = checked::narrow<int>(checked::mul(tokens, s.top_k));
  const std::size_t act_bytes =
      static_cast<std::size_t>(pairs) * static_cast<std::size_t>(s.inter) * sizeof(__nv_bfloat16);
  const std::size_t down_bytes =
      static_cast<std::size_t>(pairs) * static_cast<std::size_t>(s.hidden) * sizeof(__nv_bfloat16);
  TELA_CHECK(!tela::overlaps(workspace, need, act, act_bytes) && !tela::overlaps(workspace, need, down, down_bytes),
             "moe::wgemm_down_asym_w4a8: workspace overlaps act or down");

  auto* w2_i8 = reinterpret_cast<std::int8_t*>(static_cast<std::uint8_t*>(workspace) + q_bytes);
  unpack_down_asym_w4a8(expert, s, w2_i8, stream);
  wgemm_down_asym_w4a8_preunpacked(expert, w2_i8, act, tokens, work, down, workspace, q_bytes, stream, tile_path);
}

void wgemm_up_asym_w4a8_preunpacked_i8(const AsymW4A8Expert& expert, const std::int8_t* w13_i8,
                                       const __nv_bfloat16* x, int tokens,
                                       const seppia::kernels::moe::RouteWork& work, void* act_i8_buf,
                                       std::size_t act_i8_bytes, void* act_ws, std::size_t act_ws_bytes,
                                       cudaStream_t stream) {
  TELA_CHECK(tokens >= 0, "moe::wgemm_up_asym_w4a8_preunpacked_i8: negative tokens");
  const seppia::weights::MoeShape& s = work.shape;
  validate_asym_up_shape(expert, s, "moe::wgemm_up_asym_w4a8_preunpacked_i8");
  TELA_CHECK((s.inter % k_fused_group) == 0,
             "moe::wgemm_up_asym_w4a8_preunpacked_i8: inter must be a multiple of 256");
  if (tokens == 0) return;

  TELA_CHECK(x != nullptr && act_i8_buf != nullptr && w13_i8 != nullptr && expert.w13_s_channel != nullptr,
             "moe::wgemm_up_asym_w4a8_preunpacked_i8: null pointer");
  TELA_CHECK(work.tiles_n != nullptr && work.tiles != nullptr && work.pair_token != nullptr,
             "moe::wgemm_up_asym_w4a8_preunpacked_i8: null RouteWork pointer");
  TELA_CHECK(is_aligned16(x) && is_aligned16(w13_i8) && is_aligned16(act_i8_buf),
             "moe::wgemm_up_asym_w4a8_preunpacked_i8: x, w13_i8, and act_i8_buf must be 16-byte aligned");
  TELA_CHECK(kernels::device_cc() >= 80 &&
                 static_cast<std::size_t>(kernels::device_smem_per_block_optin()) >= k_w4a8_fused_smem_bytes,
             "moe::wgemm_up_asym_w4a8_preunpacked_i8: requires SM >= 8.0 with >= 38144 B opt-in shared memory");

  const int pairs = checked::narrow<int>(checked::mul(tokens, s.top_k));
  const std::size_t x_bytes = checked::mul(checked::mul(tokens, s.hidden), sizeof(__nv_bfloat16));
  const std::size_t fused_bytes = asym_w4a8_fused_act_bytes(s, tokens);
  const std::size_t q_bytes = asym_w4a8_up_act_workspace_bytes(s, tokens);
  const std::size_t w_bytes = asym_w4a8_up_unpacked_bytes(s);
  TELA_CHECK(fused_bytes > 0u && act_i8_bytes >= fused_bytes,
             "moe::wgemm_up_asym_w4a8_preunpacked_i8: insufficient act_i8_buf");
  TELA_CHECK(act_ws != nullptr && act_ws_bytes >= q_bytes && is_aligned16(act_ws),
             "moe::wgemm_up_asym_w4a8_preunpacked_i8: insufficient or unaligned activation workspace");
  TELA_CHECK(!tela::overlaps(x, x_bytes, act_i8_buf, fused_bytes) &&
                 !tela::overlaps(act_ws, q_bytes, x, x_bytes) &&
                 !tela::overlaps(act_ws, q_bytes, act_i8_buf, fused_bytes) &&
                 !tela::overlaps(act_ws, q_bytes, w13_i8, w_bytes) &&
                 !tela::overlaps(act_i8_buf, fused_bytes, w13_i8, w_bytes),
             "moe::wgemm_up_asym_w4a8_preunpacked_i8: buffer overlap detected");

  const bool use_rot = (expert.convrot_groupsize == linear::convrot::k_group_size);
  std::int8_t* x_i8 = nullptr;
  float* x_scale = nullptr;
  quantize_asym_act(x, tokens, s.hidden, use_rot, act_ws, x_i8, x_scale, stream);

  const int tr = work.tile_rows > 0 ? work.tile_rows : seppia::kernels::moe::tile_rows(tokens);
  const std::int64_t sub_tiles = tela::round_up(
      ((static_cast<std::int64_t>(pairs) + tr - 1) / tr + s.experts) * std::int64_t{2},
      std::int64_t{2 * k_grid_tile_group});
  const std::int64_t grid_x = static_cast<std::int64_t>(s.inter / k_fused_group) * sub_tiles;
  TELA_CHECK(grid_x <= std::numeric_limits<int>::max(), "moe::wgemm_up_asym_w4a8_preunpacked_i8: grid overflow");

  const std::size_t codes_b = checked::round_up(checked::mul(pairs, s.inter), std::size_t{256});
  auto* act_i8 = static_cast<std::int8_t*>(act_i8_buf);
  auto* act_scale = reinterpret_cast<float*>(static_cast<std::uint8_t*>(act_i8_buf) + codes_b);

  const bool is_split = (expert.gate_up == seppia::weights::GateUpLayout::split);
  auto launch = [&]<bool kS, bool kR>() {
    const int dev = kernels::configure_smem<wgemm_up_asym_i8_m64_n256_fused_kernel<kS, kR>, true>(
        static_cast<int>(k_w4a8_fused_dyn_smem_bytes));
    TELA_CHECK(dev >= 0, "moe::wgemm_up_asym_w4a8_preunpacked_i8: configure_smem failed");
    wgemm_up_asym_i8_m64_n256_fused_kernel<kS, kR>
        <<<static_cast<unsigned>(grid_x), k_threads, k_w4a8_fused_dyn_smem_bytes, stream>>>(
            x_i8, x_scale, w13_i8, expert.w13_s_channel, work, act_i8, act_scale, static_cast<std::size_t>(pairs));
  };
  if (is_split) {
    if (use_rot) launch.template operator()<true, true>();
    else launch.template operator()<true, false>();
  } else {
    if (use_rot) launch.template operator()<false, true>();
    else launch.template operator()<false, false>();
  }
  CUDA_CHECK(cudaGetLastError());
}

void wgemm_down_asym_w4a8_preunpacked_i8(const AsymW4A8Expert& expert, const std::int8_t* w2_i8,
                                         const void* act_i8_buf, std::size_t act_i8_bytes, int tokens,
                                         const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* down,
                                         cudaStream_t stream) {
  TELA_CHECK(tokens >= 0, "moe::wgemm_down_asym_w4a8_preunpacked_i8: negative tokens");
  const seppia::weights::MoeShape& s = work.shape;
  validate_asym_down_shape(expert, s, "moe::wgemm_down_asym_w4a8_preunpacked_i8");
  TELA_CHECK((s.inter % k_fused_group) == 0,
             "moe::wgemm_down_asym_w4a8_preunpacked_i8: inter must be a multiple of 256");
  if (tokens == 0) return;

  TELA_CHECK(w2_i8 != nullptr && is_aligned16(w2_i8),
             "moe::wgemm_down_asym_w4a8_preunpacked_i8: w2_i8 must be non-null and 16B aligned");
  const FusedDownLaunch ln = prepare_fused_down_launch(expert, act_i8_buf, act_i8_bytes, tokens, work, down,
                                                       "moe::wgemm_down_asym_w4a8_preunpacked_i8");
  const std::size_t w_bytes = asym_w4a8_down_unpacked_bytes(s);
  TELA_CHECK(!tela::overlaps(act_i8_buf, ln.fused_bytes, w2_i8, w_bytes) &&
                 !tela::overlaps(down, ln.down_bytes, w2_i8, w_bytes),
             "moe::wgemm_down_asym_w4a8_preunpacked_i8: buffer overlap detected");

  const int dev = kernels::configure_smem<wgemm_down_asym_i8_m128_n64_g256_kernel, true>(
      static_cast<int>(k_w4a8_fused_dyn_smem_bytes));
  TELA_CHECK(dev >= 0, "moe::wgemm_down_asym_w4a8_preunpacked_i8: configure_smem failed");
  wgemm_down_asym_i8_m128_n64_g256_kernel<<<ln.grid_x, k_threads, k_w4a8_fused_dyn_smem_bytes, stream>>>(
      ln.act_i8, ln.act_scale, w2_i8, expert.w2_s_channel, work, down, static_cast<std::size_t>(ln.pairs));
  CUDA_CHECK(cudaGetLastError());
}

void wgemm_down_asym_w4a8_direct_i8(const AsymW4A8Expert& expert, const void* act_i8_buf, std::size_t act_i8_bytes,
                                    int tokens, const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* down,
                                    cudaStream_t stream) {
  TELA_CHECK(tokens >= 0, "moe::wgemm_down_asym_w4a8_direct_i8: negative tokens");
  const seppia::weights::MoeShape& s = work.shape;
  validate_asym_down_shape(expert, s, "moe::wgemm_down_asym_w4a8_direct_i8");
  TELA_CHECK((s.inter % k_fused_group) == 0 && !expert.w2_is_sym_int4 && expert.w2_bits == 4 &&
                 expert.group_size >= 16 && (expert.group_size % 16) == 0 && (s.inter % expert.group_size) == 0,
             "moe::wgemm_down_asym_w4a8_direct_i8: requires 4-bit asym w2 with valid group_size and inter % 256 == 0");
  if (tokens == 0) return;

  TELA_CHECK(expert.w2_codes != nullptr && expert.w2_codebook != nullptr && expert.w2_s_rel != nullptr &&
                 (reinterpret_cast<std::uintptr_t>(expert.w2_codes) & 7u) == 0u,
             "moe::wgemm_down_asym_w4a8_direct_i8: w2_codes/codebook/s_rel must be non-null and w2_codes 8B aligned");
  const FusedDownLaunch ln = prepare_fused_down_launch(expert, act_i8_buf, act_i8_bytes, tokens, work, down,
                                                       "moe::wgemm_down_asym_w4a8_direct_i8");
  const std::size_t w2_codes_bytes =
      checked::mul(checked::mul(s.experts, s.hidden), static_cast<std::size_t>(s.inter / 2));
  TELA_CHECK(!tela::overlaps(act_i8_buf, ln.fused_bytes, expert.w2_codes, w2_codes_bytes) &&
                 !tela::overlaps(down, ln.down_bytes, expert.w2_codes, w2_codes_bytes),
             "moe::wgemm_down_asym_w4a8_direct_i8: buffer overlap detected");

  const bool g16 = (expert.group_size == 16);
  auto launch = [&]<bool kPE, bool kG16>() {
    const int dev = kernels::configure_smem<wgemm_down_asym_w4_m128_n64_g256_kernel<kPE, kG16>, true>(
        static_cast<int>(k_w4a8_fused_dyn_smem_bytes));
    TELA_CHECK(dev >= 0, "moe::wgemm_down_asym_w4a8_direct_i8: configure_smem failed");
    wgemm_down_asym_w4_m128_n64_g256_kernel<kPE, kG16>
        <<<ln.grid_x, k_threads, k_w4a8_fused_dyn_smem_bytes, stream>>>(
            ln.act_i8, ln.act_scale, expert.w2_codes, expert.w2_codebook, expert.w2_s_rel, expert.w2_s_channel,
            expert.group_size, work, down, static_cast<std::size_t>(ln.pairs));
  };
  if (expert.codebook_per_expert) {
    if (g16) launch.template operator()<true, true>();
    else launch.template operator()<true, false>();
  } else {
    if (g16) launch.template operator()<false, true>();
    else launch.template operator()<false, false>();
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::kernels::moe
