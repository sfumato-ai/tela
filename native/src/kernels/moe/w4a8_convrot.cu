#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/linear/asym_w4a8.h"
#include "kernels/linear/asym_w4a8_device.cuh"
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
constexpr std::size_t k_m128_stage_bytes = static_cast<std::size_t>(k_tm128) * static_cast<std::size_t>(k_bk);
constexpr std::size_t k_m128_ab_bytes = static_cast<std::size_t>(k_m128_stages) * 2u * k_m128_stage_bytes;
static_assert(k_m128_ab_bytes + static_cast<std::size_t>(k_tm128) * (sizeof(float) + sizeof(std::int32_t)) <=
              k_w4a8_m128_3stage_smem_bytes);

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

template <bool kSplit>
__global__ void __launch_bounds__(k_threads, 2)
wgemm_up_asym_i8_m64_2stage_kernel(const std::int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
                                   const std::int8_t* __restrict__ w13_i8, const float* __restrict__ w13_s_channel,
                                   seppia::kernels::moe::RouteWork work, __nv_bfloat16* __restrict__ act_out) {
  constexpr int k_mt = k_tm64 / 32;
  __shared__ __align__(128) uint4 sA[2][k_tm64 * 4];
  __shared__ __align__(128) uint4 sB[2][2 * k_tn_up_out * 4];

  const int hidden = work.shape.hidden;
  const int inter = work.shape.inter;
  const int ntiles_n = (inter + k_tn_up_out - 1) / k_tn_up_out;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *work.tiles_n) return;

  const seppia::kernels::moe::TileArgs tile = work.tiles[tile_idx];
  if (tile.pairs <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int n0 = (blk % ntiles_n) * k_tn_up_out;

  const std::size_t exp_rows = static_cast<std::size_t>(2 * inter);
  const std::int8_t* w_exp = w13_i8 + static_cast<std::size_t>(tile.expert) * exp_rows * hidden;
  const float* sc_exp = w13_s_channel + static_cast<std::size_t>(tile.expert) * exp_rows;

  const int k_steps = (hidden + k_bk - 1) / k_bk;
  const int a_r0 = tid >> 2;
  const int a_c = tid & 3;
  const int b_r0 = tid >> 2;
  const int b_c = tid & 3;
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
    const int tok_a = (a_r0 < n_rows) ? work.pair_token[pb + a_r0] : 0;

    auto load_stage = [&](int stage, int ks) {
      const int k0 = ks * k_bk;
      const std::uint32_t a_dst_base = stage ? sA_base1 : sA_base0;
      const std::uint32_t b_dst_base = stage ? sB_base1 : sB_base0;
      const int kb_a = k0 + (a_c << 4);
      const int bytes_a = (a_r0 < n_rows && kb_a < hidden) ? 16 : 0;
      cp_async16(a_dst_base + swizzle64_chunk(a_r0, a_c) * 16u,
                 x_i8 + static_cast<std::size_t>(tok_a) * hidden + (bytes_a ? kb_a : 0), bytes_a);
#pragma unroll
      for (int rep = 0; rep < 2; ++rep) {
        const int b_row = rep * 64 + b_r0;
        const bool is_up = (rep == 1);
        const int g_out = n0 + b_r0;
        const bool b_valid = g_out < inter;
        const int w_row = b_valid ? (kSplit ? (is_up ? (inter + g_out) : g_out) : (2 * g_out + (is_up ? 1 : 0))) : 0;
        const int kb = k0 + (b_c << 4);
        const int bytes = (b_valid && kb < hidden) ? 16 : 0;
        cp_async16(b_dst_base + swizzle64_chunk(b_row, b_c) * 16u,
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

      const std::uint32_t a_base = cur ? sA_base1 : sA_base0;
      const std::uint32_t b_base = cur ? sB_base1 : sB_base0;

#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k_chunk = kk * 2;
        std::uint32_t a_frag[k_mt][4];
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          const int r = wm * (k_mt * 16) + mt * 16 + (lane & 15);
          ldmatrix_x4(a_frag[mt], a_base + swizzle64_chunk(r, k_chunk + (lane >> 4)) * 16u);
        }

        const int br_g = wn * 16 + ((lane >> 4) * 8) + (lane & 7);
        const int br_u = k_tn_up_out + br_g;
        const int bc = k_chunk + ((lane >> 3) & 1);
        std::uint32_t bg[4];
        std::uint32_t bu[4];
        ldmatrix_x4(bg, b_base + swizzle64_chunk(br_g, bc) * 16u);
        ldmatrix_x4(bu, b_base + swizzle64_chunk(br_u, bc) * 16u);
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          mma_m16n8k32_s8(acc_g[mt][0], a_frag[mt], bg[0], bg[1]);
          mma_m16n8k32_s8(acc_g[mt][1], a_frag[mt], bg[2], bg[3]);
          mma_m16n8k32_s8(acc_u[mt][0], a_frag[mt], bu[0], bu[1]);
          mma_m16n8k32_s8(acc_u[mt][1], a_frag[mt], bu[2], bu[3]);
        }
      }
      if (ks + 1 < k_steps) __syncthreads();
    }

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
      for (int mt = 0; mt < k_mt; ++mt) {
        const int r0 = wm * (k_mt * 16) + mt * 16 + grp;
        const int r1 = r0 + 8;
        if (r0 < n_rows) {
          const float xs = __ldg(x_scale + work.pair_token[pb + r0]);
          __nv_bfloat16* dst = act_out + static_cast<std::size_t>(pb + r0) * inter + gn0;
          const float v0 = eval_gated_act(static_cast<float>(acc_g[mt][nt][0]) * xs * sc_g0,
                                          static_cast<float>(acc_u[mt][nt][0]) * xs * sc_u0, work.shape.act);
          const float v1 = has_second
                               ? eval_gated_act(static_cast<float>(acc_g[mt][nt][1]) * xs * sc_g1,
                                                static_cast<float>(acc_u[mt][nt][1]) * xs * sc_u1, work.shape.act)
                               : 0.0f;
          store_bf16_pair(dst, v0, v1, has_second, act_aligned4);
        }
        if (r1 < n_rows) {
          const float xs = __ldg(x_scale + work.pair_token[pb + r1]);
          __nv_bfloat16* dst = act_out + static_cast<std::size_t>(pb + r1) * inter + gn0;
          const float v0 = eval_gated_act(static_cast<float>(acc_g[mt][nt][2]) * xs * sc_g0,
                                          static_cast<float>(acc_u[mt][nt][2]) * xs * sc_u0, work.shape.act);
          const float v1 = has_second
                               ? eval_gated_act(static_cast<float>(acc_g[mt][nt][3]) * xs * sc_g1,
                                                static_cast<float>(acc_u[mt][nt][3]) * xs * sc_u1, work.shape.act)
                               : 0.0f;
          store_bf16_pair(dst, v0, v1, has_second, act_aligned4);
        }
      }
    }
  }
}

template <bool kSplit>
__global__ void __launch_bounds__(k_threads, 1)
wgemm_up_asym_i8_m128_3stage_kernel(const std::int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
                                    const std::int8_t* __restrict__ w13_i8, const float* __restrict__ w13_s_channel,
                                    seppia::kernels::moe::RouteWork work, __nv_bfloat16* __restrict__ act_out) {
  constexpr int k_mt = k_tm128 / 32;
  extern __shared__ __align__(128) std::uint8_t dyn_smem[];
  const std::uint32_t sA_base = smem_addr(dyn_smem);
  const std::uint32_t sB_base = sA_base + static_cast<std::uint32_t>(k_m128_stages * k_m128_stage_bytes);
  float* s_x_scale = reinterpret_cast<float*>(dyn_smem + k_m128_ab_bytes);

  const int hidden = work.shape.hidden;
  const int inter = work.shape.inter;
  const int ntiles_n = (inter + k_tn_up_out - 1) / k_tn_up_out;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *work.tiles_n) return;

  const seppia::kernels::moe::TileArgs tile = work.tiles[tile_idx];
  if (tile.pairs <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int n0 = (blk % ntiles_n) * k_tn_up_out;

  const std::size_t exp_rows = static_cast<std::size_t>(2 * inter);
  const std::int8_t* w_exp = w13_i8 + static_cast<std::size_t>(tile.expert) * exp_rows * hidden;
  const float* sc_exp = w13_s_channel + static_cast<std::size_t>(tile.expert) * exp_rows;

  const int k_steps = (hidden + k_bk - 1) / k_bk;
  const int r0_ld = tid >> 2;
  const int c_ld = tid & 3;
  const int grp = lane >> 2;
  const int c2 = (lane & 3) * 2;

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm128) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n_rows = min(k_tm128, tile.pairs - sub);
    const int tok_a0 = (r0_ld < n_rows) ? work.pair_token[pb + r0_ld] : 0;
    const int tok_a1 = (64 + r0_ld < n_rows) ? work.pair_token[pb + 64 + r0_ld] : 0;
    if (tid < k_tm128) {
      s_x_scale[tid] = (tid < n_rows) ? __ldg(x_scale + work.pair_token[pb + tid]) : 0.0f;
    }

    auto load_stage = [&](int stage, int ks) {
      const int k0 = ks * k_bk;
      const std::uint32_t stage_off = static_cast<std::uint32_t>(stage) * static_cast<std::uint32_t>(k_m128_stage_bytes);
      const std::uint32_t a_dst_base = sA_base + stage_off;
      const std::uint32_t b_dst_base = sB_base + stage_off;
      const int kb = k0 + (c_ld << 4);
      const int bytes_a0 = (r0_ld < n_rows && kb < hidden) ? 16 : 0;
      const int bytes_a1 = (64 + r0_ld < n_rows && kb < hidden) ? 16 : 0;
      cp_async16(a_dst_base + swizzle64_chunk(r0_ld, c_ld) * 16u,
                 x_i8 + static_cast<std::size_t>(tok_a0) * hidden + (bytes_a0 ? kb : 0), bytes_a0);
      cp_async16(a_dst_base + swizzle64_chunk(64 + r0_ld, c_ld) * 16u,
                 x_i8 + static_cast<std::size_t>(tok_a1) * hidden + (bytes_a1 ? kb : 0), bytes_a1);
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

      // 1-barrier 3-stage pipeline: pref was consumed before __syncthreads(), so it is safe to overwrite now.
      if (ks + 2 < k_steps) {
        load_stage(pref, ks + 2);
        cp_async_commit();
      }

      const std::uint32_t cur_off = static_cast<std::uint32_t>(cur) * static_cast<std::uint32_t>(k_m128_stage_bytes);
      const std::uint32_t a_base = sA_base + cur_off;
      const std::uint32_t b_base = sB_base + cur_off;

#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k_chunk = kk * 2;
        std::uint32_t a_frag[k_mt][4];
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          const int r = wm * (k_mt * 16) + mt * 16 + (lane & 15);
          ldmatrix_x4(a_frag[mt], a_base + swizzle64_chunk(r, k_chunk + (lane >> 4)) * 16u);
        }
        const int br_g = wn * 16 + ((lane >> 4) * 8) + (lane & 7);
        const int br_u = k_tn_up_out + br_g;
        const int bc = k_chunk + ((lane >> 3) & 1);
        std::uint32_t bg[4];
        std::uint32_t bu[4];
        ldmatrix_x4(bg, b_base + swizzle64_chunk(br_g, bc) * 16u);
        ldmatrix_x4(bu, b_base + swizzle64_chunk(br_u, bc) * 16u);
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          mma_m16n8k32_s8(acc_g[mt][0], a_frag[mt], bg[0], bg[1]);
          mma_m16n8k32_s8(acc_g[mt][1], a_frag[mt], bg[2], bg[3]);
          mma_m16n8k32_s8(acc_u[mt][0], a_frag[mt], bu[0], bu[1]);
          mma_m16n8k32_s8(acc_u[mt][1], a_frag[mt], bu[2], bu[3]);
        }
      }

      pref = cur;
      cur = (cur == 2) ? 0 : (cur + 1);
    }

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
      for (int mt = 0; mt < k_mt; ++mt) {
        const int r0 = wm * (k_mt * 16) + mt * 16 + grp;
        const int r1 = r0 + 8;
        if (r0 < n_rows) {
          const float xs = s_x_scale[r0];
          __nv_bfloat16* dst = act_out + static_cast<std::size_t>(pb + r0) * inter + gn0;
          const float v0 = eval_gated_act(static_cast<float>(acc_g[mt][nt][0]) * xs * sc_g0,
                                          static_cast<float>(acc_u[mt][nt][0]) * xs * sc_u0, work.shape.act);
          const float v1 = has_second
                               ? eval_gated_act(static_cast<float>(acc_g[mt][nt][1]) * xs * sc_g1,
                                                static_cast<float>(acc_u[mt][nt][1]) * xs * sc_u1, work.shape.act)
                               : 0.0f;
          store_bf16_pair(dst, v0, v1, has_second, act_aligned4);
        }
        if (r1 < n_rows) {
          const float xs = s_x_scale[r1];
          __nv_bfloat16* dst = act_out + static_cast<std::size_t>(pb + r1) * inter + gn0;
          const float v0 = eval_gated_act(static_cast<float>(acc_g[mt][nt][2]) * xs * sc_g0,
                                          static_cast<float>(acc_u[mt][nt][2]) * xs * sc_u0, work.shape.act);
          const float v1 = has_second
                               ? eval_gated_act(static_cast<float>(acc_g[mt][nt][3]) * xs * sc_g1,
                                                static_cast<float>(acc_u[mt][nt][3]) * xs * sc_u1, work.shape.act)
                               : 0.0f;
          store_bf16_pair(dst, v0, v1, has_second, act_aligned4);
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

  const int hidden = work.shape.hidden;
  const int inter = work.shape.inter;
  const int ntiles_n = (hidden + k_tn_down - 1) / k_tn_down;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *work.tiles_n) return;

  const seppia::kernels::moe::TileArgs tile = work.tiles[tile_idx];
  if (tile.pairs <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int n0 = (blk % ntiles_n) * k_tn_down;

  const std::int8_t* w_exp =
      w2_i8 + static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden) * inter;
  const float* sc_exp = w2_s_channel + static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden);

  const int k_steps = (inter + k_bk - 1) / k_bk;
  const int a_r0 = tid >> 2;
  const int a_c = tid & 3;
  const int b_r0 = tid >> 2;
  const int b_c = tid & 3;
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

    auto load_stage = [&](int stage, int ks) {
      const int k0 = ks * k_bk;
      const std::uint32_t a_dst_base = stage ? sA_base1 : sA_base0;
      const std::uint32_t b_dst_base = stage ? sB_base1 : sB_base0;
      const int kb_a = k0 + (a_c << 4);
      const int bytes_a = (a_r0 < n_rows && kb_a < inter) ? 16 : 0;
      const int safe_r = (a_r0 < n_rows) ? (pb + a_r0) : pb;
      cp_async16(a_dst_base + swizzle64_chunk(a_r0, a_c) * 16u,
                 act_i8 + static_cast<std::size_t>(safe_r) * inter + (bytes_a ? kb_a : 0), bytes_a);
#pragma unroll
      for (int rep = 0; rep < 2; ++rep) {
        const int b_row = rep * 64 + b_r0;
        const int gn = n0 + b_row;
        const bool b_valid = gn < hidden;
        const int kb = k0 + (b_c << 4);
        const int bytes = (b_valid && kb < inter) ? 16 : 0;
        cp_async16(b_dst_base + swizzle64_chunk(b_row, b_c) * 16u,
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

      const std::uint32_t a_base = cur ? sA_base1 : sA_base0;
      const std::uint32_t b_base = cur ? sB_base1 : sB_base0;

#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k_chunk = kk * 2;
        std::uint32_t a_frag[k_mt][4];
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          const int r = wm * (k_mt * 16) + mt * 16 + (lane & 15);
          ldmatrix_x4(a_frag[mt], a_base + swizzle64_chunk(r, k_chunk + (lane >> 4)) * 16u);
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int br = wn * 32 + np * 16 + ((lane >> 4) * 8) + (lane & 7);
          const int bc = k_chunk + ((lane >> 3) & 1);
          std::uint32_t b_frag[4];
          ldmatrix_x4(b_frag, b_base + swizzle64_chunk(br, bc) * 16u);
#pragma unroll
          for (int mt = 0; mt < k_mt; ++mt) {
            mma_m16n8k32_s8(acc[mt][2 * np + 0], a_frag[mt], b_frag[0], b_frag[1]);
            mma_m16n8k32_s8(acc[mt][2 * np + 1], a_frag[mt], b_frag[2], b_frag[3]);
          }
        }
      }
      if (ks + 1 < k_steps) __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int gn0 = n0 + wn * 32 + nt * 8 + c2;
      if (gn0 >= hidden) continue;
      const float sc0 = __ldg(sc_exp + gn0);
      const float sc1 = __ldg(sc_exp + gn0 + 1);
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
        const int r0 = wm * (k_mt * 16) + mt * 16 + grp;
        const int r1 = r0 + 8;
        if (r0 < n_rows) {
          const float as = __ldg(act_scale + pb + r0);
          const int dst_row = work.pair_dst[pb + r0];
          __nv_bfloat16* dst = down_out + static_cast<std::size_t>(dst_row) * hidden + gn0;
          store_bf16_pair_aligned(dst, static_cast<float>(acc[mt][nt][0]) * as * sc0,
                                  static_cast<float>(acc[mt][nt][1]) * as * sc1);
        }
        if (r1 < n_rows) {
          const float as = __ldg(act_scale + pb + r1);
          const int dst_row = work.pair_dst[pb + r1];
          __nv_bfloat16* dst = down_out + static_cast<std::size_t>(dst_row) * hidden + gn0;
          store_bf16_pair_aligned(dst, static_cast<float>(acc[mt][nt][2]) * as * sc0,
                                  static_cast<float>(acc[mt][nt][3]) * as * sc1);
        }
      }
    }
  }
}

__global__ void __launch_bounds__(k_threads, 1)
wgemm_down_asym_i8_m128_3stage_kernel(const std::int8_t* __restrict__ act_i8, const float* __restrict__ act_scale,
                                      const std::int8_t* __restrict__ w2_i8, const float* __restrict__ w2_s_channel,
                                      seppia::kernels::moe::RouteWork work, __nv_bfloat16* __restrict__ down_out) {
  constexpr int k_mt = k_tm128 / 32;
  extern __shared__ __align__(128) std::uint8_t dyn_smem[];
  const std::uint32_t sA_base = smem_addr(dyn_smem);
  const std::uint32_t sB_base = sA_base + static_cast<std::uint32_t>(k_m128_stages * k_m128_stage_bytes);
  float* s_act_scale = reinterpret_cast<float*>(dyn_smem + k_m128_ab_bytes);
  std::int32_t* s_pair_dst =
      reinterpret_cast<std::int32_t*>(dyn_smem + k_m128_ab_bytes + static_cast<std::size_t>(k_tm128) * sizeof(float));

  const int hidden = work.shape.hidden;
  const int inter = work.shape.inter;
  const int ntiles_n = (hidden + k_tn_down - 1) / k_tn_down;
  const int blk = static_cast<int>(blockIdx.x);
  const int tile_idx = blk / ntiles_n;
  if (tile_idx >= *work.tiles_n) return;

  const seppia::kernels::moe::TileArgs tile = work.tiles[tile_idx];
  if (tile.pairs <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int n0 = (blk % ntiles_n) * k_tn_down;

  const std::int8_t* w_exp =
      w2_i8 + static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden) * inter;
  const float* sc_exp = w2_s_channel + static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden);

  const int k_steps = (inter + k_bk - 1) / k_bk;
  const int r0_ld = tid >> 2;
  const int c_ld = tid & 3;
  const int grp = lane >> 2;
  const int c2 = (lane & 3) * 2;

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm128) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n_rows = min(k_tm128, tile.pairs - sub);
    if (tid < k_tm128) {
      s_act_scale[tid] = (tid < n_rows) ? __ldg(act_scale + pb + tid) : 0.0f;
      s_pair_dst[tid] = (tid < n_rows) ? work.pair_dst[pb + tid] : 0;
    }

    auto load_stage = [&](int stage, int ks) {
      const int k0 = ks * k_bk;
      const std::uint32_t stage_off = static_cast<std::uint32_t>(stage) * static_cast<std::uint32_t>(k_m128_stage_bytes);
      const std::uint32_t a_dst_base = sA_base + stage_off;
      const std::uint32_t b_dst_base = sB_base + stage_off;
      const int kb = k0 + (c_ld << 4);
      const int bytes_a0 = (r0_ld < n_rows && kb < inter) ? 16 : 0;
      const int bytes_a1 = (64 + r0_ld < n_rows && kb < inter) ? 16 : 0;
      const int safe_r0 = (r0_ld < n_rows) ? (pb + r0_ld) : pb;
      const int safe_r1 = (64 + r0_ld < n_rows) ? (pb + 64 + r0_ld) : pb;
      cp_async16(a_dst_base + swizzle64_chunk(r0_ld, c_ld) * 16u,
                 act_i8 + static_cast<std::size_t>(safe_r0) * inter + (bytes_a0 ? kb : 0), bytes_a0);
      cp_async16(a_dst_base + swizzle64_chunk(64 + r0_ld, c_ld) * 16u,
                 act_i8 + static_cast<std::size_t>(safe_r1) * inter + (bytes_a1 ? kb : 0), bytes_a1);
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

      const std::uint32_t cur_off = static_cast<std::uint32_t>(cur) * static_cast<std::uint32_t>(k_m128_stage_bytes);
      const std::uint32_t a_base = sA_base + cur_off;
      const std::uint32_t b_base = sB_base + cur_off;

#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k_chunk = kk * 2;
        std::uint32_t a_frag[k_mt][4];
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          const int r = wm * (k_mt * 16) + mt * 16 + (lane & 15);
          ldmatrix_x4(a_frag[mt], a_base + swizzle64_chunk(r, k_chunk + (lane >> 4)) * 16u);
        }
        const int bc = k_chunk + ((lane >> 3) & 1);
        const int br0 = wn * 32 + ((lane >> 4) * 8) + (lane & 7);
        const int br1 = br0 + 16;
        std::uint32_t b0[4];
        std::uint32_t b1[4];
        ldmatrix_x4(b0, b_base + swizzle64_chunk(br0, bc) * 16u);
        ldmatrix_x4(b1, b_base + swizzle64_chunk(br1, bc) * 16u);
#pragma unroll
        for (int mt = 0; mt < k_mt; ++mt) {
          mma_m16n8k32_s8(acc[mt][0], a_frag[mt], b0[0], b0[1]);
          mma_m16n8k32_s8(acc[mt][1], a_frag[mt], b0[2], b0[3]);
          mma_m16n8k32_s8(acc[mt][2], a_frag[mt], b1[0], b1[1]);
          mma_m16n8k32_s8(acc[mt][3], a_frag[mt], b1[2], b1[3]);
        }
      }

      pref = cur;
      cur = (cur == 2) ? 0 : (cur + 1);
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int gn0 = n0 + wn * 32 + nt * 8 + c2;
      if (gn0 >= hidden) continue;
      const float sc0 = __ldg(sc_exp + gn0);
      const float sc1 = __ldg(sc_exp + gn0 + 1);
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
        const int r0 = wm * (k_mt * 16) + mt * 16 + grp;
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
}

W4A8TilePath resolve_w4a8_tile_path(int tokens, const seppia::weights::MoeShape& s,
                                    std::optional<W4A8TilePath> tile_path) {
  const int cc = kernels::device_cc();
  const int smem_optin_i = kernels::device_smem_per_block_optin();
  const std::size_t smem_optin = smem_optin_i > 0 ? static_cast<std::size_t>(smem_optin_i) : 0u;
  if (tile_path.has_value()) {
    if (*tile_path == W4A8TilePath::m128_3stage) {
      TELA_CHECK(pick_w4a8_tile_path(k_w4a8_m128_tile_rows, 1, 1, cc, smem_optin) == W4A8TilePath::m128_3stage,
                 "moe::w4a8_convrot: m128_3stage requires cc >= 86 and >= 53248 B opt-in SMEM");
    }
    return *tile_path;
  }
  return pick_w4a8_tile_path(tokens, s.top_k, s.experts, cc, smem_optin);
}

void quantize_asym_act(const __nv_bfloat16* x, int rows, int cols, bool use_rot, void* act_mem, std::int8_t*& out_i8,
                       float*& out_scale, cudaStream_t stream) {
  const linear::int8::CodedBuf cb = linear::int8::coded_at(act_mem, rows, cols);
  out_i8 = cb.codes;
  out_scale = cb.scale;
  if (use_rot) {
    (void)linear::int8::quantize(linear::Input::plain, x, rows, cols, act_mem, stream);
  } else {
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

  const W4A8TilePath path = resolve_w4a8_tile_path(tokens, s, tile_path);

  const bool use_rot = (expert.convrot_groupsize == linear::convrot::k_group_size);
  std::int8_t* x_i8 = nullptr;
  float* x_scale = nullptr;
  quantize_asym_act(x, tokens, s.hidden, use_rot, act_ws, x_i8, x_scale, stream);

  const int tr = work.tile_rows > 0 ? work.tile_rows : seppia::kernels::moe::tile_rows(tokens);
  const std::int64_t pairs = static_cast<std::int64_t>(tokens) * s.top_k;
  const std::int64_t row_tiles = (pairs + tr - 1) / tr + s.experts;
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

  const W4A8TilePath path = resolve_w4a8_tile_path(tokens, s, tile_path);

  const bool use_rot = (expert.convrot_groupsize == linear::convrot::k_group_size);
  std::int8_t* act_i8 = nullptr;
  float* act_scale = nullptr;
  quantize_asym_act(act, pairs, s.inter, use_rot, act_ws, act_i8, act_scale, stream);

  const int tr = work.tile_rows > 0 ? work.tile_rows : seppia::kernels::moe::tile_rows(tokens);
  const std::int64_t row_tiles = (static_cast<std::int64_t>(pairs) + tr - 1) / tr + s.experts;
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

}  // namespace tela::kernels::moe
