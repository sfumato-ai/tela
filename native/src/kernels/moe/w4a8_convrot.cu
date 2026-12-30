#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"
#include "kernels/linear/asym_w4a8_device.cuh"
#include "kernels/linear/convrot.h"
#include "kernels/moe/moe.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

namespace tela::kernels::moe {
namespace {

using linear::asym_w4a8::decode_e4m3fn_f32;
using linear::asym_w4a8::swizzle64_chunk;
using linear::asym_w4a8::unpack_group16_pack;

constexpr int k_tm = 32;
constexpr int k_bk = 32;
constexpr int k_tn_up_out = 32;
constexpr int k_tn_down = 64;
constexpr int k_warps = 4;
constexpr int k_threads = k_warps * 32;

__device__ __forceinline__ float eval_gated_act(float gate_f32, float up_f32, seppia::Activation act) {
  const float gate = round_bf16(gate_f32);
  const float up = round_bf16(up_f32);
  if (act == seppia::Activation::swiglu7) {
    return swiglu7_f32(gate, up);
  }
  return silu_f32(gate) * up;
}

template <bool kSplit, bool kInF16>
__global__ void __launch_bounds__(k_threads, 2)
wgemm_up_asym_w4a8_kernel(const std::uint16_t* __restrict__ x, const AsymW4A8Expert exp,
                          seppia::kernels::moe::RouteWork work, __nv_bfloat16* __restrict__ act_out) {
  __shared__ __align__(128) uint4 sA[2][k_tm * 4];
  __shared__ __align__(128) uint4 sB[2][2 * k_tn_up_out * 4];
  __shared__ float sh_cb[16];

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
  const int n0 = (blk % ntiles_n) * k_tn_up_out;

  const float* cb_ptr = exp.w13_codebook + (exp.codebook_per_expert ? static_cast<std::size_t>(tile.expert) * 16u : 0u);
  if (tid < 16) sh_cb[tid] = cb_ptr[tid];
  __syncthreads();

  const int half_k = hidden >> 1;
  const int s_rel_cols = hidden / exp.group_size;
  const std::size_t exp_rows = static_cast<std::size_t>(2 * inter);
  const std::uint8_t* w_exp = exp.w13_codes + static_cast<std::size_t>(tile.expert) * exp_rows * half_k;
  const std::uint8_t* s_exp = exp.w13_s_rel + static_cast<std::size_t>(tile.expert) * exp_rows * s_rel_cols;
  const float* sc_exp = exp.w13_s_channel + static_cast<std::size_t>(tile.expert) * exp_rows;

  const int b_row = tid >> 1;
  const int b_half = tid & 1;
  const bool is_up = b_row >= k_tn_up_out;
  const int out_local = is_up ? (b_row - k_tn_up_out) : b_row;
  const int g_out = n0 + out_local;
  const bool b_valid = g_out < inter;
  const int w_row = kSplit ? (is_up ? (inter + g_out) : g_out) : (2 * g_out + (is_up ? 1 : 0));
  const std::uint8_t* w_row_ptr = b_valid ? (w_exp + static_cast<std::size_t>(w_row) * half_k) : nullptr;
  const std::uint8_t* s_row_ptr = b_valid ? (s_exp + static_cast<std::size_t>(w_row) * s_rel_cols) : nullptr;

  const int k_steps = hidden / k_bk;
  const int a_row = tid >> 2;
  const int a_col = tid & 3;
  const int grp = lane >> 2;
  const int c2 = (lane & 3) * 2;
  const int gn0 = n0 + warp * 8 + c2;
  const int gate_r0 = kSplit ? gn0 : (2 * gn0);
  const int gate_r1 = kSplit ? (gn0 + 1) : (2 * (gn0 + 1));
  const int up_r0 = kSplit ? (inter + gn0) : (2 * gn0 + 1);
  const int up_r1 = kSplit ? (inter + gn0 + 1) : (2 * (gn0 + 1) + 1);
  const float sc_g0 = gn0 < inter ? sc_exp[gate_r0] : 0.0f;
  const float sc_g1 = (gn0 + 1 < inter) ? sc_exp[gate_r1] : 0.0f;
  const float sc_u0 = gn0 < inter ? sc_exp[up_r0] : 0.0f;
  const float sc_u1 = (gn0 + 1 < inter) ? sc_exp[up_r1] : 0.0f;

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n_rows = min(k_tm, tile.pairs - sub);
    const int tok = a_row < n_rows ? work.pair_token[pb + a_row] : -1;

    auto load_stage = [&](int stage, int ks) {
      const int k0 = ks * k_bk;
      uint4 av = make_uint4(0u, 0u, 0u, 0u);
      if (tok >= 0) {
        av = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(tok) * hidden + k0 + (a_col << 3));
      }
      sA[stage][swizzle64_chunk(a_row, a_col)] = av;

      uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
      if (b_valid) {
        const int kb = k0 + (b_half << 4);
        const float sr = decode_e4m3fn_f32(s_row_ptr[kb / exp.group_size]);
        const uint2 raw = *reinterpret_cast<const uint2*>(w_row_ptr + (kb >> 1));
        unpack_group16_pack<kInF16>(raw, sh_cb, sr, q0, q1);
      }
      sB[stage][swizzle64_chunk(b_row, b_half * 2 + 0)] = q0;
      sB[stage][swizzle64_chunk(b_row, b_half * 2 + 1)] = q1;
    };

    float acc_g[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float acc_u[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    load_stage(0, 0);
    __syncthreads();

#pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
      const int cur = ks & 1;
      const std::uint32_t a_base = smem_addr(&sA[cur][0]);
      const std::uint32_t b_base = smem_addr(&sB[cur][0]);

#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k_chunk = kk * 2;
        std::uint32_t a0[4];
        std::uint32_t a1[4];
        ldmatrix_x4(a0, a_base + swizzle64_chunk(lane & 15, k_chunk + (lane >> 4)) * 16u);
        ldmatrix_x4(a1, a_base + swizzle64_chunk(16 + (lane & 15), k_chunk + (lane >> 4)) * 16u);

        const int br_g = warp * 8 + (lane & 7);
        const int br_u = k_tn_up_out + br_g;
        const int bc = k_chunk + ((lane >> 3) & 1);
        std::uint32_t bg[2];
        std::uint32_t bu[2];
        ldmatrix_x2(bg, b_base + swizzle64_chunk(br_g, bc) * 16u);
        ldmatrix_x2(bu, b_base + swizzle64_chunk(br_u, bc) * 16u);

        if constexpr (kInF16) {
          mma_m16n8k16_f16(acc_g[0], a0, bg[0], bg[1]);
          mma_m16n8k16_f16(acc_g[1], a1, bg[0], bg[1]);
          mma_m16n8k16_f16(acc_u[0], a0, bu[0], bu[1]);
          mma_m16n8k16_f16(acc_u[1], a1, bu[0], bu[1]);
        } else {
          mma_m16n8k16_bf16(acc_g[0], a0, bg[0], bg[1]);
          mma_m16n8k16_bf16(acc_g[1], a1, bg[0], bg[1]);
          mma_m16n8k16_bf16(acc_u[0], a0, bu[0], bu[1]);
          mma_m16n8k16_bf16(acc_u[1], a1, bu[0], bu[1]);
        }
      }

      if (ks + 1 < k_steps) {
        load_stage(cur ^ 1, ks + 1);
        __syncthreads();
      }
    }

    if (gn0 < inter) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = mt * 16 + grp;
        const int r1 = r0 + 8;
        if (r0 < n_rows) {
          __nv_bfloat16* dst = act_out + static_cast<std::size_t>(pb + r0) * inter + gn0;
          dst[0] = __float2bfloat16_rn(eval_gated_act(acc_g[mt][0] * sc_g0, acc_u[mt][0] * sc_u0, work.shape.act));
          if (gn0 + 1 < inter) {
            dst[1] = __float2bfloat16_rn(eval_gated_act(acc_g[mt][1] * sc_g1, acc_u[mt][1] * sc_u1, work.shape.act));
          }
        }
        if (r1 < n_rows) {
          __nv_bfloat16* dst = act_out + static_cast<std::size_t>(pb + r1) * inter + gn0;
          dst[0] = __float2bfloat16_rn(eval_gated_act(acc_g[mt][2] * sc_g0, acc_u[mt][2] * sc_u0, work.shape.act));
          if (gn0 + 1 < inter) {
            dst[1] = __float2bfloat16_rn(eval_gated_act(acc_g[mt][3] * sc_g1, acc_u[mt][3] * sc_u1, work.shape.act));
          }
        }
      }
    }
  }
}

template <bool kInF16>
__global__ void __launch_bounds__(k_threads, 2)
wgemm_down_asym_w4a8_kernel(const std::uint16_t* __restrict__ act_in, const AsymW4A8Expert exp,
                            seppia::kernels::moe::RouteWork work, __nv_bfloat16* __restrict__ down_out) {
  __shared__ __align__(128) uint4 sA[2][k_tm * 4];
  __shared__ __align__(128) uint4 sB[2][k_tn_down * 4];
  __shared__ float sh_cb[16];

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
  const int n0 = (blk % ntiles_n) * k_tn_down;

  const float* cb_ptr = exp.w2_codebook + (exp.codebook_per_expert ? static_cast<std::size_t>(tile.expert) * 16u : 0u);
  if (tid < 16) sh_cb[tid] = cb_ptr[tid];
  __syncthreads();

  const int half_k = inter >> 1;
  const int s_rel_cols = inter / exp.group_size;
  const std::uint8_t* w_exp =
      exp.w2_codes + static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden) * half_k;
  const std::uint8_t* s_exp =
      exp.w2_s_rel + static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden) * s_rel_cols;
  const float* sc_exp = exp.w2_s_channel + static_cast<std::size_t>(tile.expert) * static_cast<std::size_t>(hidden);

  const int b_row = tid >> 1;
  const int b_half = tid & 1;
  const int gn_load = n0 + b_row;
  const bool b_valid = gn_load < hidden;
  const std::uint8_t* w_row_ptr = b_valid ? (w_exp + static_cast<std::size_t>(gn_load) * half_k) : nullptr;
  const std::uint8_t* s_row_ptr = b_valid ? (s_exp + static_cast<std::size_t>(gn_load) * s_rel_cols) : nullptr;

  const int k_steps = inter / k_bk;
  const int a_row = tid >> 2;
  const int a_col = tid & 3;
  const int grp = lane >> 2;
  const int c2 = (lane & 3) * 2;

#pragma unroll 1
  for (int sub = 0; sub < tile.pairs; sub += k_tm) {
    if (sub > 0) __syncthreads();
    const int pb = tile.pair_begin + sub;
    const int n_rows = min(k_tm, tile.pairs - sub);

    auto load_stage = [&](int stage, int ks) {
      const int k0 = ks * k_bk;
      uint4 av = make_uint4(0u, 0u, 0u, 0u);
      if (a_row < n_rows) {
        av = *reinterpret_cast<const uint4*>(act_in + static_cast<std::size_t>(pb + a_row) * inter + k0 + (a_col << 3));
      }
      sA[stage][swizzle64_chunk(a_row, a_col)] = av;

      uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
      if (b_valid) {
        const int kb = k0 + (b_half << 4);
        const float sr = decode_e4m3fn_f32(s_row_ptr[kb / exp.group_size]);
        const uint2 raw = *reinterpret_cast<const uint2*>(w_row_ptr + (kb >> 1));
        unpack_group16_pack<kInF16>(raw, sh_cb, sr, q0, q1);
      }
      sB[stage][swizzle64_chunk(b_row, b_half * 2 + 0)] = q0;
      sB[stage][swizzle64_chunk(b_row, b_half * 2 + 1)] = q1;
    };

    float acc[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;
    }

    load_stage(0, 0);
    __syncthreads();

#pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
      const int cur = ks & 1;
      const std::uint32_t a_base = smem_addr(&sA[cur][0]);
      const std::uint32_t b_base = smem_addr(&sB[cur][0]);

#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int k_chunk = kk * 2;
        std::uint32_t a0[4];
        std::uint32_t a1[4];
        ldmatrix_x4(a0, a_base + swizzle64_chunk(lane & 15, k_chunk + (lane >> 4)) * 16u);
        ldmatrix_x4(a1, a_base + swizzle64_chunk(16 + (lane & 15), k_chunk + (lane >> 4)) * 16u);

        const int br = warp * 16 + ((lane >> 4) * 8) + (lane & 7);
        const int bc = k_chunk + ((lane >> 3) & 1);
        std::uint32_t b_frag[4];
        ldmatrix_x4(b_frag, b_base + swizzle64_chunk(br, bc) * 16u);

        if constexpr (kInF16) {
          mma_m16n8k16_f16(acc[0][0], a0, b_frag[0], b_frag[1]);
          mma_m16n8k16_f16(acc[0][1], a0, b_frag[2], b_frag[3]);
          mma_m16n8k16_f16(acc[1][0], a1, b_frag[0], b_frag[1]);
          mma_m16n8k16_f16(acc[1][1], a1, b_frag[2], b_frag[3]);
        } else {
          mma_m16n8k16_bf16(acc[0][0], a0, b_frag[0], b_frag[1]);
          mma_m16n8k16_bf16(acc[0][1], a0, b_frag[2], b_frag[3]);
          mma_m16n8k16_bf16(acc[1][0], a1, b_frag[0], b_frag[1]);
          mma_m16n8k16_bf16(acc[1][1], a1, b_frag[2], b_frag[3]);
        }
      }

      if (ks + 1 < k_steps) {
        load_stage(cur ^ 1, ks + 1);
        __syncthreads();
      }
    }

#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int gn0 = n0 + warp * 16 + nt * 8 + c2;
      if (gn0 >= hidden) continue;
      const float sc0 = sc_exp[gn0];
      const float sc1 = (gn0 + 1 < hidden) ? sc_exp[gn0 + 1] : 0.0f;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int r0 = mt * 16 + grp;
        const int r1 = r0 + 8;
        if (r0 < n_rows) {
          const int dst_row = work.pair_dst[pb + r0];
          __nv_bfloat16* dst = down_out + static_cast<std::size_t>(dst_row) * hidden + gn0;
          dst[0] = __float2bfloat16_rn(acc[mt][nt][0] * sc0);
          if (gn0 + 1 < hidden) dst[1] = __float2bfloat16_rn(acc[mt][nt][1] * sc1);
        }
        if (r1 < n_rows) {
          const int dst_row = work.pair_dst[pb + r1];
          __nv_bfloat16* dst = down_out + static_cast<std::size_t>(dst_row) * hidden + gn0;
          dst[0] = __float2bfloat16_rn(acc[mt][nt][2] * sc0);
          if (gn0 + 1 < hidden) dst[1] = __float2bfloat16_rn(acc[mt][nt][3] * sc1);
        }
      }
    }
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

  const bool use_rot = (expert.convrot_groupsize == linear::convrot::k_group_size);
  const std::uint16_t* x_in = reinterpret_cast<const std::uint16_t*>(x);
  if (use_rot) {
    const std::size_t need = tela::round_up(
        static_cast<std::size_t>(tokens) * static_cast<std::size_t>(s.hidden) * sizeof(__half), std::size_t{256});
    TELA_CHECK(workspace != nullptr && ws_bytes >= need, "moe::wgemm_up_asym_w4a8: insufficient workspace");
    TELA_CHECK(is_aligned16(workspace), "moe::wgemm_up_asym_w4a8: workspace must be 16-byte aligned");
    TELA_CHECK(!tela::overlaps(workspace, need, x, x_bytes) && !tela::overlaps(workspace, need, act, act_bytes),
               "moe::wgemm_up_asym_w4a8: workspace overlaps x or act");
    auto* x_rot = static_cast<__half*>(workspace);
    linear::convrot::apply_256(x, x_rot, tokens, s.hidden, stream);
    x_in = reinterpret_cast<const std::uint16_t*>(x_rot);
  }

  const int tr = work.tile_rows > 0 ? work.tile_rows : seppia::kernels::moe::tile_rows(tokens);
  const std::int64_t pairs = static_cast<std::int64_t>(tokens) * s.top_k;
  const std::int64_t row_tiles = (pairs + tr - 1) / tr + s.experts;
  const std::int64_t grid_x = static_cast<std::int64_t>(tela::div_up(s.inter, k_tn_up_out)) * row_tiles;
  TELA_CHECK(grid_x <= std::numeric_limits<int>::max(), "moe::wgemm_up_asym_w4a8: grid overflow");
  const bool is_split = (expert.gate_up == seppia::weights::GateUpLayout::split);
  if (is_split && use_rot) {
    wgemm_up_asym_w4a8_kernel<true, true><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(x_in, expert, work, act);
  } else if (is_split) {
    wgemm_up_asym_w4a8_kernel<true, false><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(x_in, expert, work, act);
  } else if (use_rot) {
    wgemm_up_asym_w4a8_kernel<false, true><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(x_in, expert, work, act);
  } else {
    wgemm_up_asym_w4a8_kernel<false, false><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(x_in, expert, work, act);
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

  const bool use_rot = (expert.convrot_groupsize == linear::convrot::k_group_size);
  const std::uint16_t* act_in = reinterpret_cast<const std::uint16_t*>(act);
  if (use_rot) {
    const std::size_t need = tela::round_up(
        static_cast<std::size_t>(pairs) * static_cast<std::size_t>(s.inter) * sizeof(__half), std::size_t{256});
    TELA_CHECK(workspace != nullptr && ws_bytes >= need, "moe::wgemm_down_asym_w4a8: insufficient workspace");
    TELA_CHECK(is_aligned16(workspace), "moe::wgemm_down_asym_w4a8: workspace must be 16-byte aligned");
    TELA_CHECK(!tela::overlaps(workspace, need, act, act_bytes) && !tela::overlaps(workspace, need, down, down_bytes),
               "moe::wgemm_down_asym_w4a8: workspace overlaps act or down");
    auto* act_rot = static_cast<__half*>(workspace);
    linear::convrot::apply_256(act, act_rot, pairs, s.inter, stream);
    act_in = reinterpret_cast<const std::uint16_t*>(act_rot);
  }

  const int tr = work.tile_rows > 0 ? work.tile_rows : seppia::kernels::moe::tile_rows(tokens);
  const std::int64_t row_tiles = (static_cast<std::int64_t>(pairs) + tr - 1) / tr + s.experts;
  const std::int64_t grid_x = static_cast<std::int64_t>(tela::div_up(s.hidden, k_tn_down)) * row_tiles;
  TELA_CHECK(grid_x <= std::numeric_limits<int>::max(), "moe::wgemm_down_asym_w4a8: grid overflow");
  if (use_rot) {
    wgemm_down_asym_w4a8_kernel<true><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(act_in, expert, work, down);
  } else {
    wgemm_down_asym_w4a8_kernel<false><<<static_cast<unsigned>(grid_x), k_threads, 0, stream>>>(act_in, expert, work, down);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::kernels::moe
