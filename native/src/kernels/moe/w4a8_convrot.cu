#include "core/check.h"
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

using linear::asym_w4a8::swizzle64_chunk;

constexpr int k_bk = 64;
constexpr int k_tn_up_out = 64;
constexpr int k_tn_down = 128;
constexpr int k_warps = 8;
constexpr int k_threads = k_warps * 32;

__device__ __forceinline__ float eval_gated_act(float gate_f32, float up_f32, seppia::Activation act) {
  const float gate = round_bf16(gate_f32);
  const float up = round_bf16(up_f32);
  if (act == seppia::Activation::swiglu7) {
    return swiglu7_f32(gate, up);
  }
  return silu_f32(gate) * up;
}

template <bool kSplit, int kTm>
__global__ void __launch_bounds__(k_threads, 2)
wgemm_up_asym_i8_kernel(const std::int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
                        const std::int8_t* __restrict__ w13_i8, const float* __restrict__ w13_s_channel,
                        seppia::kernels::moe::RouteWork work, __nv_bfloat16* __restrict__ act_out) {
  static_assert(kTm == 32 || kTm == 64);
  constexpr int k_mt = kTm / 32;
  __shared__ __align__(128) uint4 sA[2][kTm * 4];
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
  for (int sub = 0; sub < tile.pairs; sub += kTm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n_rows = min(kTm, tile.pairs - sub);
    const int tok_a = (a_r0 < n_rows) ? work.pair_token[pb + a_r0] : 0;

    auto load_stage = [&](int stage, int ks) {
      const int k0 = ks * k_bk;
      const std::uint32_t a_dst_base = stage ? sA_base1 : sA_base0;
      const std::uint32_t b_dst_base = stage ? sB_base1 : sB_base0;
      if (a_r0 < kTm) {
        const int kb = k0 + (a_c << 4);
        const int bytes = (a_r0 < n_rows && kb < hidden) ? 16 : 0;
        cp_async16(a_dst_base + swizzle64_chunk(a_r0, a_c) * 16u,
                   x_i8 + static_cast<std::size_t>(tok_a) * hidden + (bytes ? kb : 0), bytes);
      }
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

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int gn0 = n0 + wn * 16 + nt * 8 + c2;
      if (gn0 >= inter) continue;
      const int gate_r0 = kSplit ? gn0 : (2 * gn0);
      const int gate_r1 = kSplit ? (gn0 + 1) : (2 * (gn0 + 1));
      const int up_r0 = kSplit ? (inter + gn0) : (2 * gn0 + 1);
      const int up_r1 = kSplit ? (inter + gn0 + 1) : (2 * (gn0 + 1) + 1);
      const float sc_g0 = __ldg(sc_exp + gate_r0);
      const float sc_g1 = (gn0 + 1 < inter) ? __ldg(sc_exp + gate_r1) : 0.0f;
      const float sc_u0 = __ldg(sc_exp + up_r0);
      const float sc_u1 = (gn0 + 1 < inter) ? __ldg(sc_exp + up_r1) : 0.0f;
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
        const int r0 = wm * (k_mt * 16) + mt * 16 + grp;
        const int r1 = r0 + 8;
        if (r0 < n_rows) {
          const float xs = __ldg(x_scale + work.pair_token[pb + r0]);
          __nv_bfloat16* dst = act_out + static_cast<std::size_t>(pb + r0) * inter + gn0;
          dst[0] = __float2bfloat16_rn(
              eval_gated_act(static_cast<float>(acc_g[mt][nt][0]) * xs * sc_g0,
                             static_cast<float>(acc_u[mt][nt][0]) * xs * sc_u0, work.shape.act));
          if (gn0 + 1 < inter) {
            dst[1] = __float2bfloat16_rn(
                eval_gated_act(static_cast<float>(acc_g[mt][nt][1]) * xs * sc_g1,
                               static_cast<float>(acc_u[mt][nt][1]) * xs * sc_u1, work.shape.act));
          }
        }
        if (r1 < n_rows) {
          const float xs = __ldg(x_scale + work.pair_token[pb + r1]);
          __nv_bfloat16* dst = act_out + static_cast<std::size_t>(pb + r1) * inter + gn0;
          dst[0] = __float2bfloat16_rn(
              eval_gated_act(static_cast<float>(acc_g[mt][nt][2]) * xs * sc_g0,
                             static_cast<float>(acc_u[mt][nt][2]) * xs * sc_u0, work.shape.act));
          if (gn0 + 1 < inter) {
            dst[1] = __float2bfloat16_rn(
                eval_gated_act(static_cast<float>(acc_g[mt][nt][3]) * xs * sc_g1,
                               static_cast<float>(acc_u[mt][nt][3]) * xs * sc_u1, work.shape.act));
          }
        }
      }
    }
  }
}

template <int kTm>
__global__ void __launch_bounds__(k_threads, 2)
wgemm_down_asym_i8_kernel(const std::int8_t* __restrict__ act_i8, const float* __restrict__ act_scale,
                          const std::int8_t* __restrict__ w2_i8, const float* __restrict__ w2_s_channel,
                          seppia::kernels::moe::RouteWork work, __nv_bfloat16* __restrict__ down_out) {
  static_assert(kTm == 32 || kTm == 64);
  constexpr int k_mt = kTm / 32;
  __shared__ __align__(128) uint4 sA[2][kTm * 4];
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
  for (int sub = 0; sub < tile.pairs; sub += kTm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n_rows = min(kTm, tile.pairs - sub);

    auto load_stage = [&](int stage, int ks) {
      const int k0 = ks * k_bk;
      const std::uint32_t a_dst_base = stage ? sA_base1 : sA_base0;
      const std::uint32_t b_dst_base = stage ? sB_base1 : sB_base0;
      if (a_r0 < kTm) {
        const int kb = k0 + (a_c << 4);
        const int bytes = (a_r0 < n_rows && kb < inter) ? 16 : 0;
        const int safe_r = (a_r0 < n_rows) ? (pb + a_r0) : pb;
        cp_async16(a_dst_base + swizzle64_chunk(a_r0, a_c) * 16u,
                   act_i8 + static_cast<std::size_t>(safe_r) * inter + (bytes ? kb : 0), bytes);
      }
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
      const float sc1 = (gn0 + 1 < hidden) ? __ldg(sc_exp + gn0 + 1) : 0.0f;
#pragma unroll
      for (int mt = 0; mt < k_mt; ++mt) {
        const int r0 = wm * (k_mt * 16) + mt * 16 + grp;
        const int r1 = r0 + 8;
        if (r0 < n_rows) {
          const float as = __ldg(act_scale + pb + r0);
          const int dst_row = work.pair_dst[pb + r0];
          __nv_bfloat16* dst = down_out + static_cast<std::size_t>(dst_row) * hidden + gn0;
          dst[0] = __float2bfloat16_rn(static_cast<float>(acc[mt][nt][0]) * as * sc0);
          if (gn0 + 1 < hidden) dst[1] = __float2bfloat16_rn(static_cast<float>(acc[mt][nt][1]) * as * sc1);
        }
        if (r1 < n_rows) {
          const float as = __ldg(act_scale + pb + r1);
          const int dst_row = work.pair_dst[pb + r1];
          __nv_bfloat16* dst = down_out + static_cast<std::size_t>(dst_row) * hidden + gn0;
          dst[0] = __float2bfloat16_rn(static_cast<float>(acc[mt][nt][2]) * as * sc0);
          if (gn0 + 1 < hidden) dst[1] = __float2bfloat16_rn(static_cast<float>(acc[mt][nt][3]) * as * sc1);
        }
      }
    }
  }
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

}  // namespace

void wgemm_up_asym_w4a8(const AsymW4A8Expert& expert, const __nv_bfloat16* x, int tokens,
                        const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* act, void* workspace,
                        std::size_t ws_bytes, cudaStream_t stream) {
  TELA_CHECK(tokens >= 0, "moe::wgemm_up_asym_w4a8: negative tokens");
  const seppia::weights::MoeShape& s = work.shape;
  TELA_CHECK(s.hidden > 0 && s.inter > 0 && s.experts > 0 && s.top_k > 0, "moe::wgemm_up_asym_w4a8: invalid shape");
  TELA_CHECK((s.hidden % 32) == 0 && expert.group_size > 0 && (expert.group_size % 16) == 0 &&
                 (s.hidden % expert.group_size) == 0,
             "moe::wgemm_up_asym_w4a8: invalid hidden/group_size alignment");
  TELA_CHECK(expert.convrot_groupsize == 0 ||
                 (expert.convrot_groupsize == linear::convrot::k_group_size && (s.hidden % 256) == 0),
             "moe::wgemm_up_asym_w4a8: invalid convrot_groupsize");
  TELA_CHECK(expert.gate_up != seppia::weights::GateUpLayout::nongated && seppia::weights::is_gated_moe_act(s.act),
             "moe::wgemm_up_asym_w4a8: requires gated swiglu/swiglu7");
  if (tokens == 0) return;

  TELA_CHECK(x != nullptr && act != nullptr && expert.w13_codes != nullptr && expert.w13_codebook != nullptr &&
                 expert.w13_s_channel != nullptr && expert.w13_s_rel != nullptr,
             "moe::wgemm_up_asym_w4a8: null pointer");
  TELA_CHECK(work.tiles_n != nullptr && work.tiles != nullptr && work.pair_token != nullptr,
             "moe::wgemm_up_asym_w4a8: null RouteWork pointer");
  TELA_CHECK(is_aligned16(x), "moe::wgemm_up_asym_w4a8: x must be 16-byte aligned");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(expert.w13_codes) & 7u) == 0u,
             "moe::wgemm_up_asym_w4a8: w13_codes must be 8-byte aligned");

  const std::size_t x_bytes =
      static_cast<std::size_t>(tokens) * static_cast<std::size_t>(s.hidden) * sizeof(__nv_bfloat16);
  const std::size_t act_bytes = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(s.top_k) *
                                static_cast<std::size_t>(s.inter) * sizeof(__nv_bfloat16);
  TELA_CHECK(!tela::overlaps(x, x_bytes, act, act_bytes), "moe::wgemm_up_asym_w4a8: x overlaps act");

  const std::size_t q_bytes = tela::round_up(linear::int8::coded_bytes(linear::Input::plain, tokens, s.hidden),
                                             std::size_t{256});
  const std::size_t w_bytes = tela::round_up(
      static_cast<std::size_t>(s.experts) * static_cast<std::size_t>(2 * s.inter) * static_cast<std::size_t>(s.hidden),
      std::size_t{256});
  const std::size_t need = q_bytes + w_bytes;
  TELA_CHECK(workspace != nullptr && ws_bytes >= need, "moe::wgemm_up_asym_w4a8: insufficient workspace");
  TELA_CHECK(is_aligned16(workspace), "moe::wgemm_up_asym_w4a8: workspace must be 16-byte aligned");
  TELA_CHECK(!tela::overlaps(workspace, need, x, x_bytes) && !tela::overlaps(workspace, need, act, act_bytes),
             "moe::wgemm_up_asym_w4a8: workspace overlaps x or act");

  const bool use_rot = (expert.convrot_groupsize == linear::convrot::k_group_size);
  std::int8_t* x_i8 = nullptr;
  float* x_scale = nullptr;
  quantize_asym_act(x, tokens, s.hidden, use_rot, workspace, x_i8, x_scale, stream);

  auto* w13_i8 = reinterpret_cast<std::int8_t*>(static_cast<std::uint8_t*>(workspace) + q_bytes);
  linear::asym_w4a8::unpack_to_i8(expert.w13_codes, expert.w13_codebook, expert.w13_s_rel, w13_i8,
                                  s.experts * 2 * s.inter, s.hidden, expert.group_size,
                                  expert.codebook_per_expert ? (2 * s.inter) : 0, stream);

  const int tr = work.tile_rows > 0 ? work.tile_rows : seppia::kernels::moe::tile_rows(tokens);
  const std::int64_t pairs = static_cast<std::int64_t>(tokens) * s.top_k;
  const std::int64_t row_tiles = (pairs + tr - 1) / tr + s.experts;
  const std::int64_t grid_x = static_cast<std::int64_t>(tela::div_up(s.inter, k_tn_up_out)) * row_tiles;
  TELA_CHECK(grid_x <= std::numeric_limits<int>::max(), "moe::wgemm_up_asym_w4a8: grid overflow");

  const bool is_split = (expert.gate_up == seppia::weights::GateUpLayout::split);
  const bool small_tm = (tr <= 32);
  if (is_split && small_tm) {
    wgemm_up_asym_i8_kernel<true, 32><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(
        x_i8, x_scale, w13_i8, expert.w13_s_channel, work, act);
  } else if (is_split) {
    wgemm_up_asym_i8_kernel<true, 64><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(
        x_i8, x_scale, w13_i8, expert.w13_s_channel, work, act);
  } else if (small_tm) {
    wgemm_up_asym_i8_kernel<false, 32><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(
        x_i8, x_scale, w13_i8, expert.w13_s_channel, work, act);
  } else {
    wgemm_up_asym_i8_kernel<false, 64><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(
        x_i8, x_scale, w13_i8, expert.w13_s_channel, work, act);
  }
  CUDA_CHECK(cudaGetLastError());
}

void wgemm_down_asym_w4a8(const AsymW4A8Expert& expert, const __nv_bfloat16* act, int tokens,
                          const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* down, void* workspace,
                          std::size_t ws_bytes, cudaStream_t stream) {
  TELA_CHECK(tokens >= 0, "moe::wgemm_down_asym_w4a8: negative tokens");
  const seppia::weights::MoeShape& s = work.shape;
  TELA_CHECK(s.hidden > 0 && s.inter > 0 && s.experts > 0 && s.top_k > 0, "moe::wgemm_down_asym_w4a8: invalid shape");
  TELA_CHECK((s.inter % 32) == 0 && expert.group_size > 0 && (expert.group_size % 16) == 0 &&
                 (s.inter % expert.group_size) == 0,
             "moe::wgemm_down_asym_w4a8: invalid inter/group_size alignment");
  TELA_CHECK(expert.convrot_groupsize == 0 ||
                 (expert.convrot_groupsize == linear::convrot::k_group_size && (s.inter % 256) == 0),
             "moe::wgemm_down_asym_w4a8: invalid convrot_groupsize");
  if (tokens == 0) return;

  TELA_CHECK(act != nullptr && down != nullptr && expert.w2_codes != nullptr && expert.w2_codebook != nullptr &&
                 expert.w2_s_channel != nullptr && expert.w2_s_rel != nullptr,
             "moe::wgemm_down_asym_w4a8: null pointer");
  TELA_CHECK(work.tiles_n != nullptr && work.tiles != nullptr && work.pair_dst != nullptr,
             "moe::wgemm_down_asym_w4a8: null RouteWork pointer");
  TELA_CHECK(is_aligned16(act), "moe::wgemm_down_asym_w4a8: act must be 16-byte aligned");
  TELA_CHECK((reinterpret_cast<std::uintptr_t>(expert.w2_codes) & 7u) == 0u,
             "moe::wgemm_down_asym_w4a8: w2_codes must be 8-byte aligned");

  const int pairs = tokens * s.top_k;
  const std::size_t act_bytes =
      static_cast<std::size_t>(pairs) * static_cast<std::size_t>(s.inter) * sizeof(__nv_bfloat16);
  const std::size_t down_bytes =
      static_cast<std::size_t>(pairs) * static_cast<std::size_t>(s.hidden) * sizeof(__nv_bfloat16);
  TELA_CHECK(!tela::overlaps(act, act_bytes, down, down_bytes), "moe::wgemm_down_asym_w4a8: act overlaps down");

  const std::size_t q_bytes = tela::round_up(linear::int8::coded_bytes(linear::Input::plain, pairs, s.inter),
                                             std::size_t{256});
  const std::size_t w_bytes = tela::round_up(
      static_cast<std::size_t>(s.experts) * static_cast<std::size_t>(s.hidden) * static_cast<std::size_t>(s.inter),
      std::size_t{256});
  const std::size_t need = q_bytes + w_bytes;
  TELA_CHECK(workspace != nullptr && ws_bytes >= need, "moe::wgemm_down_asym_w4a8: insufficient workspace");
  TELA_CHECK(is_aligned16(workspace), "moe::wgemm_down_asym_w4a8: workspace must be 16-byte aligned");
  TELA_CHECK(!tela::overlaps(workspace, need, act, act_bytes) && !tela::overlaps(workspace, need, down, down_bytes),
             "moe::wgemm_down_asym_w4a8: workspace overlaps act or down");

  const bool use_rot = (expert.convrot_groupsize == linear::convrot::k_group_size);
  std::int8_t* act_i8 = nullptr;
  float* act_scale = nullptr;
  quantize_asym_act(act, pairs, s.inter, use_rot, workspace, act_i8, act_scale, stream);

  auto* w2_i8 = reinterpret_cast<std::int8_t*>(static_cast<std::uint8_t*>(workspace) + q_bytes);
  linear::asym_w4a8::unpack_to_i8(expert.w2_codes, expert.w2_codebook, expert.w2_s_rel, w2_i8, s.experts * s.hidden,
                                  s.inter, expert.group_size, expert.codebook_per_expert ? s.hidden : 0, stream);

  const int tr = work.tile_rows > 0 ? work.tile_rows : seppia::kernels::moe::tile_rows(tokens);
  const std::int64_t row_tiles = (static_cast<std::int64_t>(pairs) + tr - 1) / tr + s.experts;
  const std::int64_t grid_x = static_cast<std::int64_t>(tela::div_up(s.hidden, k_tn_down)) * row_tiles;
  TELA_CHECK(grid_x <= std::numeric_limits<int>::max(), "moe::wgemm_down_asym_w4a8: grid overflow");

  if (tr <= 32) {
    wgemm_down_asym_i8_kernel<32><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(
        act_i8, act_scale, w2_i8, expert.w2_s_channel, work, down);
  } else {
    wgemm_down_asym_i8_kernel<64><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(
        act_i8, act_scale, w2_i8, expert.w2_s_channel, work, down);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::kernels::moe
