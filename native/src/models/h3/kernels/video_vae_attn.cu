#include "models/h3/kernels/video_vae_common.cuh"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cstddef>

namespace tela::vae {
namespace {

namespace ptx = tela::attn::ptx;

constexpr int k_attn_tile = 64;
constexpr float k_log2_e = 1.4426950408889634f;
constexpr float k_dec_attn_scale_log2 = 0.125f * k_log2_e;
// FP16 inf/subnormal guard: 64 * 2^8 * 3.5 = 57,344 < 65,504 for all finite V.
constexpr float k_fp8_v_max = 3.5f;
constexpr float k_fp8_shift = 8.0f;
using ptx::k_i2f_bias;
using ptx::s32_to_f32_biased;

__device__ __forceinline__ int attn_orig_k(int slot) {
  return (slot & ~15) | ((slot & 2) << 2) | ((slot & 12) >> 1) | (slot & 1);
}

struct DecAttnBufs {
  std::int8_t* k_i8;
  std::uint8_t* vt_q;
  float* k_scale;
  float* v_scale;
  int num_tiles, s_pad;
};

template <bool IsFp8>
DecAttnBufs carve_dec_attn(void* mem, int B, int S) {
  const int num_tiles = div_up(S, k_attn_tile), s_pad = num_tiles * k_attn_tile;
  const std::size_t bh = std::size_t(B) * k_dec_heads;
  auto* p = static_cast<std::byte*>(mem);
  std::size_t off = 0;
  auto take = [&](std::size_t bytes) -> void* {
    void* ptr = p + off;
    off = round_up(off + bytes, std::size_t(128));
    return ptr;
  };
  DecAttnBufs b{};
  b.k_i8 = static_cast<std::int8_t*>(take(bh * s_pad * k_dec_head_dim));
  b.vt_q = static_cast<std::uint8_t*>(take(bh * s_pad * k_dec_head_dim));
  if constexpr (IsFp8) {
    b.k_scale = static_cast<float*>(take(bh * num_tiles * sizeof(float2)));
    b.v_scale = nullptr;
  } else {
    b.k_scale = static_cast<float*>(take(bh * num_tiles * sizeof(float)));
    b.v_scale = static_cast<float*>(take(bh * num_tiles * k_dec_head_dim * sizeof(float)));
  }
  b.num_tiles = num_tiles;
  b.s_pad = s_pad;
  return b;
}

__device__ __forceinline__ std::uint16_t pack_s8x2(float a, float b) {
  const int c0 = max(-127, min(127, __float2int_rn(a)));
  const int c1 = max(-127, min(127, __float2int_rn(b)));
  return std::uint16_t((c0 & 0xFF) | ((c1 & 0xFF) << 8));
}

template <bool IsFp8>
__global__ void __launch_bounds__(256)
prepare_kv_dec_quant_kernel(const __nv_bfloat16* __restrict__ qkv, const float2* __restrict__ rope, int S,
                            DecAttnBufs bufs) {
  __shared__ __align__(16) __nv_bfloat16 sm_k[64][68];
  __shared__ __align__(16) __nv_bfloat16 sm_v[64][68];
  __shared__ __align__(16) std::uint8_t sm_out[64][64];
  __shared__ float warp_max[IsFp8 ? 16 : 8];

  const int tile_id = int(blockIdx.x), bh = int(blockIdx.y);
  const int b = bh / k_dec_heads, h = bh % k_dec_heads;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile_row0 = tile_id * k_attn_tile;
  const int partner = lane < 12 ? (lane + 12) : (lane < 24 ? (lane - 12) : lane);
  const float rope_sgn = lane < 12 ? -1.f : 1.f;
  const int rope_pair0 = (lane < 12 ? lane : (lane - 12)) * 2;

  float w_kmax = 0.f;
  [[maybe_unused]] float w_vmax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r_loc = warp * 8 + i;
    const int r_seg = tile_row0 + r_loc;
    if (r_seg < S) {
      const int row = b * S + r_seg;
      const __nv_bfloat16* row_base = qkv + std::size_t(row) * k_dec_qkv_dim + std::size_t(h) * (3 * k_dec_head_dim);
      float2 cs0 = make_float2(1.f, 0.f), cs1 = make_float2(1.f, 0.f);
      if (lane < 24) {
        const float4 cs = __ldg(reinterpret_cast<const float4*>(rope + std::size_t(r_seg) * k_dec_rope_pairs + rope_pair0));
        cs0 = make_float2(cs.x, cs.y);
        cs1 = make_float2(cs.z, cs.w);
      }

      const __nv_bfloat162 v2 = reinterpret_cast<const __nv_bfloat162*>(row_base + 2 * k_dec_head_dim)[lane];
      *reinterpret_cast<__nv_bfloat162*>(&sm_v[r_loc][2 * lane]) = v2;
      if constexpr (IsFp8) {
        const float2 vf = __bfloat1622float2(v2);
        w_vmax = fmaxf(w_vmax, fmaxf(fabsf(vf.x), fabsf(vf.y)));
      }

      const float2 kf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(row_base + k_dec_head_dim)[lane]);
      float kss = kf.x * kf.x + kf.y * kf.y;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) kss += __shfl_xor_sync(k_all_lanes, kss, off);
      const float kinv = rsqrtf(kss * (1.f / 64.f) + k_dec_eps);
      float k0 = kf.x * kinv, k1 = kf.y * kinv;
      const float kp0 = __shfl_sync(k_all_lanes, k0, partner);
      const float kp1 = __shfl_sync(k_all_lanes, k1, partner);
      if (lane < 24) {
        k0 = fmaf(k0, cs0.x, rope_sgn * kp0 * cs0.y);
        k1 = fmaf(k1, cs1.x, rope_sgn * kp1 * cs1.y);
      }
      *reinterpret_cast<__nv_bfloat162*>(&sm_k[r_loc][2 * lane]) = __floats2bfloat162_rn(k0, k1);
      w_kmax = fmaxf(w_kmax, fmaxf(fabsf(k0), fabsf(k1)));
    } else {
      *reinterpret_cast<__nv_bfloat162*>(&sm_k[r_loc][2 * lane]) = __floats2bfloat162_rn(0.f, 0.f);
      *reinterpret_cast<__nv_bfloat162*>(&sm_v[r_loc][2 * lane]) = __floats2bfloat162_rn(0.f, 0.f);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    w_kmax = fmaxf(w_kmax, __shfl_xor_sync(k_all_lanes, w_kmax, off));
    if constexpr (IsFp8) w_vmax = fmaxf(w_vmax, __shfl_xor_sync(k_all_lanes, w_vmax, off));
  }
  if (lane == 0) {
    warp_max[warp] = w_kmax;
    if constexpr (IsFp8) warp_max[8 + warp] = w_vmax;
  }
  __syncthreads();

  float tile_kmax = warp_max[0];
  [[maybe_unused]] float tile_vmax = IsFp8 ? warp_max[8] : 0.f;
#pragma unroll
  for (int w = 1; w < 8; ++w) {
    tile_kmax = fmaxf(tile_kmax, warp_max[w]);
    if constexpr (IsFp8) tile_vmax = fmaxf(tile_vmax, warp_max[8 + w]);
  }
  const float k_top = fmaxf(tile_kmax, 1e-30f), inv_k = 127.f / k_top;
  [[maybe_unused]] float inv_v_fp8 = 0.f;
  if constexpr (IsFp8) {
    const float v_top = fmaxf(tile_vmax, 1e-30f);
    inv_v_fp8 = k_fp8_v_max / v_top;
    if (tid == 0)
      reinterpret_cast<float2*>(bufs.k_scale)[std::size_t(bh) * bufs.num_tiles + tile_id] =
          make_float2(k_top * (1.f / 127.f), v_top * (1.f / k_fp8_v_max));
  } else {
    if (tid == 0) bufs.k_scale[std::size_t(bh) * bufs.num_tiles + tile_id] = k_top * (1.f / 127.f);
  }

  auto* k_tile_u16 =
      reinterpret_cast<std::uint16_t*>(bufs.k_i8 + (std::size_t(bh) * bufs.s_pad + tile_row0) * k_dec_head_dim);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r_loc = warp * 8 + i;
    const float2 kr = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm_k[r_loc][2 * lane]));
    k_tile_u16[r_loc * 32 + lane] = pack_s8x2(kr.x * inv_k, kr.y * inv_k);
  }

  const int k0 = attn_orig_k(2 * lane), k1 = attn_orig_k(2 * lane + 1);
  const std::size_t vt_tile_base = (std::size_t(bh) * bufs.num_tiles + tile_id) * k_dec_head_dim;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = warp * 8 + i;
    const float v0 = __bfloat162float(sm_v[k0][d]), v1 = __bfloat162float(sm_v[k1][d]);
    if constexpr (IsFp8) {
      *reinterpret_cast<std::uint16_t*>(&sm_out[d][2 * lane]) = ptx::pack_e4m3x2(v0 * inv_v_fp8, v1 * inv_v_fp8);
    } else {
      float peak = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(k_all_lanes, peak, off));
      const float top = fmaxf(peak, 1e-30f), inv_v = 127.f / top;
      if (lane == 0) bufs.v_scale[vt_tile_base + d] = top * (1.f / 127.f);
      *reinterpret_cast<std::uint16_t*>(&sm_out[d][2 * lane]) = pack_s8x2(v0 * inv_v, v1 * inv_v);
    }
  }
  __syncthreads();
  {
    auto* vt_tile = reinterpret_cast<uint4*>(bufs.vt_q + vt_tile_base * k_attn_tile);
    vt_tile[tid] = reinterpret_cast<const uint4*>(sm_out)[tid];
  }
  tela::kernels::pdl_launch_dependents();
}

template <bool IsFp8, bool OutputBf16>
__global__ void __launch_bounds__(IsFp8 ? 128 : 256, IsFp8 ? 4 : 2)
attend_dec_quant_kernel(const __nv_bfloat16* __restrict__ qkv, const float2* __restrict__ rope, DecAttnBufs bufs, int S,
                        std::uint8_t* __restrict__ q_out, __half* __restrict__ s_out, int s_out_stride,
                        __nv_bfloat16* __restrict__ bf16_out) {
  constexpr int kWarps = IsFp8 ? 4 : 8, kThreads = kWarps * 32, kBr = kWarps * 16;
  constexpr int kStages = IsFp8 ? 2 : 3;
  constexpr int kTileBytes = k_attn_tile * k_dec_head_dim;
  __shared__ __align__(128) std::uint8_t kv_smem[kStages * 2 * kTileBytes];
  __shared__ float vs_smem[IsFp8 ? 1 : kStages * k_dec_head_dim];

  const int q_block = blockIdx.x, bh = int(gridDim.y) - 1 - int(blockIdx.y);
  const int b = bh / k_dec_heads, h = bh % k_dec_heads;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q_row0 = q_block * kBr + warp * 16;
  if (q_block * kBr >= S) return;

  const std::uint32_t smem_base = ptx::to_smem(kv_smem);
  {
    constexpr int kQRawOff = 8192;
    static_assert(kBr * k_dec_head_dim <= kQRawOff);
    static_assert(kQRawOff + kBr * k_dec_head_dim * sizeof(__nv_bfloat16) <= sizeof(kv_smem));
    static_assert(IsFp8 ? (kBr * k_dec_head_dim + kBr * sizeof(float) <= kQRawOff) : (kBr <= kStages * k_dec_head_dim));
    const __nv_bfloat16* q_head_base =
        qkv + std::size_t(b) * S * k_dec_qkv_dim + std::size_t(h) * (3 * k_dec_head_dim);
    constexpr int kQRawChunks = kBr * 8;
#pragma unroll
    for (int idx = tid; idx < kQRawChunks; idx += kThreads) {
      const int r = idx >> 3, c = idx & 7;
      const int g_r = q_block * kBr + r;
      const bool valid = g_r < S;
      const __nv_bfloat16* src = valid ? (q_head_base + std::size_t(g_r) * k_dec_qkv_dim + c * 8) : q_head_base;
      ptx::cp_async16_z(smem_base + kQRawOff + std::uint32_t(r * 128 + c * 16), src, valid ? 16 : 0);
    }
    ptx::cp_commit();
    ptx::cp_wait<0>();
    __syncthreads();

    const int partner = lane < 12 ? (lane + 12) : (lane < 24 ? (lane - 12) : lane);
    const float rope_sgn = lane < 12 ? -1.f : 1.f;
    const int rope_pair0 = (lane < 12 ? lane : (lane - 12)) * 2;
    const auto* q_raw = reinterpret_cast<const __nv_bfloat162*>(kv_smem + kQRawOff);
    float* q_sc_smem = IsFp8 ? reinterpret_cast<float*>(kv_smem + 4096) : vs_smem;
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
      const int r0 = warp * 16 + i;
      const int s0 = q_row0 + i;
      const bool v0 = s0 < S;
      float4 cs0 = make_float4(1.f, 0.f, 1.f, 0.f);
      if (lane < 24 && v0) cs0 = *reinterpret_cast<const float4*>(rope + std::size_t(s0) * k_dec_rope_pairs + rope_pair0);
      const float2 f0 = v0 ? __bfloat1622float2(q_raw[r0 * 32 + lane]) : make_float2(0.f, 0.f);
      float ss0 = f0.x * f0.x + f0.y * f0.y;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss0 += __shfl_xor_sync(k_all_lanes, ss0, off);
      const float inv0 = rsqrtf(ss0 * (1.f / 64.f) + k_dec_eps);
      float q00 = f0.x * inv0, q01 = f0.y * inv0;
      const float p00 = __shfl_sync(k_all_lanes, q00, partner), p01 = __shfl_sync(k_all_lanes, q01, partner);
      if (lane < 24) {
        q00 = fmaf(q00, cs0.x, rope_sgn * p00 * cs0.y);
        q01 = fmaf(q01, cs0.z, rope_sgn * p01 * cs0.w);
      }
      float pk0 = fmaxf(fabsf(q00), fabsf(q01));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) pk0 = fmaxf(pk0, __shfl_xor_sync(k_all_lanes, pk0, off));
      const float top0 = fmaxf(pk0, 1e-30f);
      const std::uint32_t sw0 = ptx::swizzle64(r0, lane >> 3) + std::uint32_t((lane & 7) * 2);
      *reinterpret_cast<std::uint16_t*>(kv_smem + sw0) = v0 ? pack_s8x2(q00 * (127.f / top0), q01 * (127.f / top0)) : 0;
      if (lane == 0) q_sc_smem[r0] = v0 ? (top0 * (1.f / 127.f) * k_dec_attn_scale_log2) : 0.f;
    }
    __syncwarp();
  }

  std::uint32_t qa[2][4];
#pragma unroll
  for (int kc = 0; kc < 2; ++kc) {
    const int r = warp * 16 + (lane & 15), c = kc * 2 + (lane >> 4);
    ptx::ldsm4(qa[kc], smem_base + ptx::swizzle64(r, c));
  }
  const float* q_sc_smem = IsFp8 ? reinterpret_cast<const float*>(kv_smem + 4096) : vs_smem;
  const float q_sc0 = q_sc_smem[warp * 16 + (lane >> 2)];
  const float q_sc1 = q_sc_smem[warp * 16 + (lane >> 2) + 8];
  __syncthreads();
  tela::kernels::pdl_wait();

  const int n_tiles = bufs.num_tiles;
  const std::uint32_t cp_off0 = ptx::swizzle64(tid >> 2, tid & 3);
  auto load_stage = [&](int step, int stage) {
    const int tile_idx = n_tiles - 1 - step;
    const std::size_t bh_idx = std::size_t(int(gridDim.y) - 1 - int(blockIdx.y));
    const std::uint32_t k_base = smem_base + stage * 2 * kTileBytes;
    const std::uint32_t v_base = k_base + kTileBytes;
    const std::size_t tile_off = (bh_idx * bufs.s_pad + std::size_t(tile_idx) * k_attn_tile) * k_dec_head_dim;
    const std::int8_t* kp = bufs.k_i8 + tile_off;
    const std::uint8_t* vp = bufs.vt_q + tile_off;
    ptx::cp_async16(k_base + cp_off0, kp + tid * 16);
    ptx::cp_async16(v_base + cp_off0, vp + tid * 16);
    if constexpr (IsFp8) {
      const std::uint32_t cp_off1 = ptx::swizzle64((tid + 128) >> 2, tid & 3);
      ptx::cp_async16(k_base + cp_off1, kp + (tid + 128) * 16);
      ptx::cp_async16(v_base + cp_off1, vp + (tid + 128) * 16);
    } else {
      if (tid < k_dec_head_dim)
        vs_smem[stage * k_dec_head_dim + tid] = bufs.v_scale[(bh_idx * n_tiles + tile_idx) * k_dec_head_dim + tid];
    }
    ptx::cp_commit();
  };

#pragma unroll
  for (int st = 0; st < kStages - 1; ++st) {
    if (st < n_tiles) load_stage(st, st);
    else ptx::cp_commit();
  }

  float m[2] = {-3e38f, -3e38f}, l[2] = {0.f, 0.f};
  float o_f[8][4] = {};

  const int tail_valid = S - (n_tiles - 1) * k_attn_tile;

  [[maybe_unused]] int stage = 0, next_stage = kStages - 1;
  for (int step = 0; step < n_tiles; ++step) {
    const int cur_stage = (kStages == 2) ? (step & 1) : stage;
    const int nxt_stage = (kStages == 2) ? (cur_stage ^ 1) : next_stage;
    ptx::cp_wait<kStages - 2>();
    __syncthreads();
    if (step + kStages - 1 < n_tiles) load_stage(step + kStages - 1, nxt_stage);
    else ptx::cp_commit();
    if constexpr (kStages != 2) next_stage = (next_stage + 1 == kStages) ? 0 : (next_stage + 1);

    const int t = n_tiles - 1 - step;
    const std::size_t bh_tile_idx = std::size_t(int(gridDim.y) - 1 - int(blockIdx.y)) * n_tiles + t;
    const std::uint32_t k_smem = smem_base + cur_stage * 2 * kTileBytes;
    const std::uint32_t v_smem = k_smem + kTileBytes;
    float k_sc = 0.f;
    [[maybe_unused]] float v_sc = 0.f;
    if constexpr (IsFp8) {
      const float2 kv_sc = reinterpret_cast<const float2*>(bufs.k_scale)[bh_tile_idx];
      k_sc = kv_sc.x;
      v_sc = kv_sc.y;
    } else {
      k_sc = bufs.k_scale[bh_tile_idx];
    }
    const float sc0 = q_sc0 * k_sc, sc1 = q_sc1 * k_sc;
    const float b0 = -k_i2f_bias * sc0, b1 = -k_i2f_bias * sc1;
    const bool is_last = (t == n_tiles - 1) && (tail_valid < k_attn_tile);

    if constexpr (IsFp8) {
      float s[8][4];
      float top[2] = {-3e38f, -3e38f};
      std::uint32_t pa0[4] = {0u, 0u, 0u, 0u};
      float sum0[2] = {0.f, 0.f};
      const float ref0_s = k_fp8_shift - m[0], ref1_s = k_fp8_shift - m[1];
      std::uint32_t kb0[4], kb1[4];
      ptx::ldsm4(kb0, k_smem + ptx::swizzle64(lane & 15, lane >> 4));
#pragma unroll
      for (int nt2 = 0; nt2 < 4; ++nt2) {
        int is0[4] = {0, 0, 0, 0}, is1[4] = {0, 0, 0, 0};
        ptx::ldsm4(kb1, k_smem + ptx::swizzle64(nt2 * 16 + (lane & 15), 2 + (lane >> 4)));
        ptx::mma_s8(is0, qa[0], kb0[0], kb0[2]);
        float e00 = 0.f, e01 = 0.f, e10 = 0.f, e11 = 0.f;
        if (nt2 >= 2) {
          const int sn = (nt2 - 2) * 2;
          e00 = ptx::ex2_pinned(s[sn][0] + ref0_s);
          e01 = ptx::ex2_pinned(s[sn][1] + ref0_s);
        }
        ptx::mma_s8(is1, qa[0], kb0[1], kb0[3]);
        if (nt2 >= 2) {
          const int sn = (nt2 - 2) * 2;
          e10 = ptx::ex2_pinned(s[sn + 1][0] + ref0_s);
          e11 = ptx::ex2_pinned(s[sn + 1][1] + ref0_s);
          pa0[nt2 == 2 ? 0 : 2] = ptx::pack_e4m3(e00, e01, e10, e11);
          sum0[0] += (e00 + e01) + (e10 + e11);
        }
        if (nt2 + 1 < 4) ptx::ldsm4(kb0, k_smem + ptx::swizzle64((nt2 + 1) * 16 + (lane & 15), lane >> 4));
        ptx::mma_s8(is0, qa[1], kb1[0], kb1[2]);
        if (nt2 >= 2) {
          const int sn = (nt2 - 2) * 2;
          e00 = ptx::ex2_pinned(s[sn][2] + ref1_s);
          e01 = ptx::ex2_pinned(s[sn][3] + ref1_s);
        }
        ptx::mma_s8(is1, qa[1], kb1[1], kb1[3]);
        if (nt2 >= 2) {
          const int sn = (nt2 - 2) * 2;
          e10 = ptx::ex2_pinned(s[sn + 1][2] + ref1_s);
          e11 = ptx::ex2_pinned(s[sn + 1][3] + ref1_s);
          pa0[nt2 == 2 ? 1 : 3] = ptx::pack_e4m3(e00, e01, e10, e11);
          sum0[1] += (e00 + e01) + (e10 + e11);
        }
        const int n0 = 2 * nt2, n1 = n0 + 1;
        s[n0][0] = fmaf(s32_to_f32_biased(is0[0]), sc0, b0);
        s[n0][1] = fmaf(s32_to_f32_biased(is0[1]), sc0, b0);
        s[n0][2] = fmaf(s32_to_f32_biased(is0[2]), sc1, b1);
        s[n0][3] = fmaf(s32_to_f32_biased(is0[3]), sc1, b1);
        s[n1][0] = fmaf(s32_to_f32_biased(is1[0]), sc0, b0);
        s[n1][1] = fmaf(s32_to_f32_biased(is1[1]), sc0, b0);
        s[n1][2] = fmaf(s32_to_f32_biased(is1[2]), sc1, b1);
        s[n1][3] = fmaf(s32_to_f32_biased(is1[3]), sc1, b1);
        if (is_last) {
          const int col_pair = (lane & 3) * 2;
          const int c0 = n0 * 8 + col_pair, c1 = n1 * 8 + col_pair;
          if (c0 >= tail_valid) s[n0][0] = s[n0][2] = -3e38f;
          if (c0 + 1 >= tail_valid) s[n0][1] = s[n0][3] = -3e38f;
          if (c1 >= tail_valid) s[n1][0] = s[n1][2] = -3e38f;
          if (c1 + 1 >= tail_valid) s[n1][1] = s[n1][3] = -3e38f;
        }
        top[0] = fmaxf(top[0], fmaxf(fmaxf(s[n0][0], s[n0][1]), fmaxf(s[n1][0], s[n1][1])));
        top[1] = fmaxf(top[1], fmaxf(fmaxf(s[n0][2], s[n0][3]), fmaxf(s[n1][2], s[n1][3])));
      }
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        top[r] = fmaxf(top[r], __shfl_xor_sync(k_all_lanes, top[r], 1));
        top[r] = fmaxf(top[r], __shfl_xor_sync(k_all_lanes, top[r], 2));
      }
      const bool up0 = top[0] > m[0], up1 = top[1] > m[1];
      const bool any_up = __any_sync(k_all_lanes, up0 || up1);
      if (any_up) {
        const float a0 = up0 ? ptx::ex2(m[0] - top[0]) : 1.f;
        const float a1 = up1 ? ptx::ex2(m[1] - top[1]) : 1.f;
        if (up0) m[0] = top[0];
        if (up1) m[1] = top[1];
        l[0] *= a0;
        l[1] *= a1;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          o_f[nt][0] *= a0, o_f[nt][1] *= a0;
          o_f[nt][2] *= a1, o_f[nt][3] *= a1;
        }
      }
      const float ref0 = k_fp8_shift - m[0], ref1 = k_fp8_shift - m[1];
      if (any_up) {
        const float p00 = ptx::ex2(s[0][0] + ref0), p01 = ptx::ex2(s[0][1] + ref0);
        const float p10 = ptx::ex2(s[1][0] + ref0), p11 = ptx::ex2(s[1][1] + ref0);
        const float p20 = ptx::ex2(s[2][0] + ref0), p21 = ptx::ex2(s[2][1] + ref0);
        const float p30 = ptx::ex2(s[3][0] + ref0), p31 = ptx::ex2(s[3][1] + ref0);
        sum0[0] = (p00 + p01) + (p10 + p11) + (p20 + p21) + (p30 + p31);
        pa0[0] = ptx::pack_e4m3(p00, p01, p10, p11);
        pa0[2] = ptx::pack_e4m3(p20, p21, p30, p31);
        const float q02 = ptx::ex2(s[0][2] + ref1), q03 = ptx::ex2(s[0][3] + ref1);
        const float q12 = ptx::ex2(s[1][2] + ref1), q13 = ptx::ex2(s[1][3] + ref1);
        const float q22 = ptx::ex2(s[2][2] + ref1), q23 = ptx::ex2(s[2][3] + ref1);
        const float q32 = ptx::ex2(s[3][2] + ref1), q33 = ptx::ex2(s[3][3] + ref1);
        sum0[1] = (q02 + q03) + (q12 + q13) + (q22 + q23) + (q32 + q33);
        pa0[1] = ptx::pack_e4m3(q02, q03, q12, q13);
        pa0[3] = ptx::pack_e4m3(q22, q23, q32, q33);
      }
      l[0] += sum0[0];
      l[1] += sum0[1];

      std::uint32_t o_chunk[8][2] = {};
      std::uint32_t pa1[4];
      const std::uint32_t v_lo = v_smem + ptx::swizzle64(lane & 7, (lane >> 3) & 1) + std::uint32_t((lane >> 4) * 8 * k_attn_tile);
      const std::uint32_t v_hi = v_lo ^ 32u;
      std::uint32_t vb[2][4];
      ptx::ldsm4(vb[0], v_lo);
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        const int cur = dp & 1;
        if (dp + 1 < 4) ptx::ldsm4(vb[cur ^ 1], v_lo + std::uint32_t((dp + 1) * 16 * k_attn_tile));
        else ptx::ldsm4(vb[cur ^ 1], v_hi);
        ptx::mma_e4m3_f16(o_chunk[2 * dp], pa0, vb[cur][0], vb[cur][1]);
        const float e0 = ptx::ex2_pinned(s[4 + dp][0] + ref0), e1 = ptx::ex2_pinned(s[4 + dp][1] + ref0);
        l[0] = __fadd_rn(l[0], __fadd_rn(e0, e1));
        const std::uint32_t pk0 = std::uint32_t(ptx::pack_e4m3x2(e0, e1));
        if (dp == 0) pa1[0] = pk0;
        else if (dp == 1) pa1[0] |= pk0 << 16;
        else if (dp == 2) pa1[2] = pk0;
        else pa1[2] |= pk0 << 16;
        const float f2 = ptx::ex2_pinned(s[4 + dp][2] + ref1), f3 = ptx::ex2_pinned(s[4 + dp][3] + ref1);
        l[1] = __fadd_rn(l[1], __fadd_rn(f2, f3));
        const std::uint32_t pk1 = std::uint32_t(ptx::pack_e4m3x2(f2, f3));
        if (dp == 0) pa1[1] = pk1;
        else if (dp == 1) pa1[1] |= pk1 << 16;
        else if (dp == 2) pa1[3] = pk1;
        else pa1[3] |= pk1 << 16;
        ptx::mma_e4m3_f16(o_chunk[2 * dp + 1], pa0, vb[cur][2], vb[cur][3]);
      }
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        const int cur = dp & 1;
        if (dp + 1 < 4) ptx::ldsm4(vb[cur ^ 1], v_hi + std::uint32_t((dp + 1) * 16 * k_attn_tile));
        ptx::mma_e4m3_f16(o_chunk[2 * dp], pa1, vb[cur][0], vb[cur][1]);
        ptx::mma_e4m3_f16(o_chunk[2 * dp + 1], pa1, vb[cur][2], vb[cur][3]);
        const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&o_chunk[2 * dp][0]));
        const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&o_chunk[2 * dp][1]));
        o_f[2 * dp][0] = fmaf(p0.x, v_sc, o_f[2 * dp][0]);
        o_f[2 * dp][1] = fmaf(p0.y, v_sc, o_f[2 * dp][1]);
        o_f[2 * dp][2] = fmaf(p1.x, v_sc, o_f[2 * dp][2]);
        o_f[2 * dp][3] = fmaf(p1.y, v_sc, o_f[2 * dp][3]);
        const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&o_chunk[2 * dp + 1][0]));
        const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&o_chunk[2 * dp + 1][1]));
        o_f[2 * dp + 1][0] = fmaf(q0.x, v_sc, o_f[2 * dp + 1][0]);
        o_f[2 * dp + 1][1] = fmaf(q0.y, v_sc, o_f[2 * dp + 1][1]);
        o_f[2 * dp + 1][2] = fmaf(q1.x, v_sc, o_f[2 * dp + 1][2]);
        o_f[2 * dp + 1][3] = fmaf(q1.y, v_sc, o_f[2 * dp + 1][3]);
      }
    } else {
      float s[8][4];
      float top[2] = {-3e38f, -3e38f};
      std::uint32_t kb0[4], kb1[4];
      ptx::ldsm4(kb0, k_smem + ptx::swizzle64(lane & 15, lane >> 4));
#pragma unroll
      for (int nt2 = 0; nt2 < 4; ++nt2) {
        const int n0 = 2 * nt2, n1 = n0 + 1;
        ptx::ldsm4(kb1, k_smem + ptx::swizzle64(nt2 * 16 + (lane & 15), 2 + (lane >> 4)));
        {
          int is0[4] = {0, 0, 0, 0};
          ptx::mma_s8(is0, qa[0], kb0[0], kb0[2]);
          ptx::mma_s8(is0, qa[1], kb1[0], kb1[2]);
          s[n0][0] = fmaf(s32_to_f32_biased(is0[0]), sc0, b0);
          s[n0][1] = fmaf(s32_to_f32_biased(is0[1]), sc0, b0);
          s[n0][2] = fmaf(s32_to_f32_biased(is0[2]), sc1, b1);
          s[n0][3] = fmaf(s32_to_f32_biased(is0[3]), sc1, b1);
        }
        {
          int is1[4] = {0, 0, 0, 0};
          ptx::mma_s8(is1, qa[0], kb0[1], kb0[3]);
          if (nt2 + 1 < 4) ptx::ldsm4(kb0, k_smem + ptx::swizzle64((nt2 + 1) * 16 + (lane & 15), lane >> 4));
          ptx::mma_s8(is1, qa[1], kb1[1], kb1[3]);
          s[n1][0] = fmaf(s32_to_f32_biased(is1[0]), sc0, b0);
          s[n1][1] = fmaf(s32_to_f32_biased(is1[1]), sc0, b0);
          s[n1][2] = fmaf(s32_to_f32_biased(is1[2]), sc1, b1);
          s[n1][3] = fmaf(s32_to_f32_biased(is1[3]), sc1, b1);
        }
        if (is_last) {
          const int col_pair = (lane & 3) * 2;
          const int c0 = n0 * 8 + col_pair, c1 = n1 * 8 + col_pair;
          if (c0 >= tail_valid) s[n0][0] = s[n0][2] = -3e38f;
          if (c0 + 1 >= tail_valid) s[n0][1] = s[n0][3] = -3e38f;
          if (c1 >= tail_valid) s[n1][0] = s[n1][2] = -3e38f;
          if (c1 + 1 >= tail_valid) s[n1][1] = s[n1][3] = -3e38f;
        }
        top[0] = fmaxf(top[0], fmaxf(fmaxf(s[n0][0], s[n0][1]), fmaxf(s[n1][0], s[n1][1])));
        top[1] = fmaxf(top[1], fmaxf(fmaxf(s[n0][2], s[n0][3]), fmaxf(s[n1][2], s[n1][3])));
      }
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        top[r] = fmaxf(top[r], __shfl_xor_sync(k_all_lanes, top[r], 1));
        top[r] = fmaxf(top[r], __shfl_xor_sync(k_all_lanes, top[r], 2));
      }

      constexpr float kU8Shift = 7.99435344f;
      const bool up0 = top[0] > m[0], up1 = top[1] > m[1];
      if (__any_sync(k_all_lanes, up0 || up1)) {
        const float nm0 = up0 ? top[0] : m[0], nm1 = up1 ? top[1] : m[1];
        const float alpha0 = up0 ? ptx::ex2(m[0] - nm0) : 1.f;
        const float alpha1 = up1 ? ptx::ex2(m[1] - nm1) : 1.f;
        m[0] = nm0;
        m[1] = nm1;
        l[0] *= alpha0;
        l[1] *= alpha1;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          o_f[nt][0] *= alpha0;
          o_f[nt][1] *= alpha0;
          o_f[nt][2] *= alpha1;
          o_f[nt][3] *= alpha1;
        }
      }
      const float ref0 = kU8Shift - top[0], ref1 = kU8Shift - top[1];
      std::uint32_t a[2][4];
      unsigned sum0 = 0u, sum1 = 0u;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int n = 4 * kk;
        a[kk][0] = ptx::pack_u8(ptx::ex2(s[n][0] + ref0), ptx::ex2(s[n][1] + ref0),
                                ptx::ex2(s[n + 1][0] + ref0), ptx::ex2(s[n + 1][1] + ref0));
        a[kk][1] = ptx::pack_u8(ptx::ex2(s[n][2] + ref1), ptx::ex2(s[n][3] + ref1),
                                ptx::ex2(s[n + 1][2] + ref1), ptx::ex2(s[n + 1][3] + ref1));
        a[kk][2] = ptx::pack_u8(ptx::ex2(s[n + 2][0] + ref0), ptx::ex2(s[n + 2][1] + ref0),
                                ptx::ex2(s[n + 3][0] + ref0), ptx::ex2(s[n + 3][1] + ref0));
        a[kk][3] = ptx::pack_u8(ptx::ex2(s[n + 2][2] + ref1), ptx::ex2(s[n + 2][3] + ref1),
                                ptx::ex2(s[n + 3][2] + ref1), ptx::ex2(s[n + 3][3] + ref1));
        sum0 = __dp4a(a[kk][0], 0x01010101u, __dp4a(a[kk][2], 0x01010101u, sum0));
        sum1 = __dp4a(a[kk][1], 0x01010101u, __dp4a(a[kk][3], 0x01010101u, sum1));
      }
      const float tile_w0 = ptx::ex2((kU8Shift - m[0]) - ref0);
      const float tile_w1 = ptx::ex2((kU8Shift - m[1]) - ref1);
      l[0] = fmaf(float(sum0), tile_w0, l[0]);
      l[1] = fmaf(float(sum1), tile_w1, l[1]);

      const std::uint32_t v0 = v_smem + ptx::swizzle64(lane & 7, lane >> 3);
      const int col_pair = (lane & 3) * 2;
      std::uint32_t vb0[4], vb1[4];
      ptx::ldsm4(vb0, v0);
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        const int nt0 = 2 * np, nt1 = nt0 + 1;
        ptx::ldsm4(vb1, v0 + std::uint32_t(nt1 * 8 * k_attn_tile));
        {
          int io[4] = {0, 0, 0, 0};
          ptx::mma_u8s8(io, a[0], vb0[0], vb0[1]);
          ptx::mma_u8s8(io, a[1], vb0[2], vb0[3]);
          if (np + 1 < 4) ptx::ldsm4(vb0, v0 + std::uint32_t((nt0 + 2) * 8 * k_attn_tile));
          const float2 vs = *reinterpret_cast<const float2*>(&vs_smem[cur_stage * k_dec_head_dim + nt0 * 8 + col_pair]);
          const float bx = -k_i2f_bias * vs.x, by = -k_i2f_bias * vs.y;
          o_f[nt0][0] = fmaf(fmaf(s32_to_f32_biased(io[0]), vs.x, bx), tile_w0, o_f[nt0][0]);
          o_f[nt0][1] = fmaf(fmaf(s32_to_f32_biased(io[1]), vs.y, by), tile_w0, o_f[nt0][1]);
          o_f[nt0][2] = fmaf(fmaf(s32_to_f32_biased(io[2]), vs.x, bx), tile_w1, o_f[nt0][2]);
          o_f[nt0][3] = fmaf(fmaf(s32_to_f32_biased(io[3]), vs.y, by), tile_w1, o_f[nt0][3]);
        }
        {
          int io[4] = {0, 0, 0, 0};
          ptx::mma_u8s8(io, a[0], vb1[0], vb1[1]);
          ptx::mma_u8s8(io, a[1], vb1[2], vb1[3]);
          const float2 vs = *reinterpret_cast<const float2*>(&vs_smem[cur_stage * k_dec_head_dim + nt1 * 8 + col_pair]);
          const float bx = -k_i2f_bias * vs.x, by = -k_i2f_bias * vs.y;
          o_f[nt1][0] = fmaf(fmaf(s32_to_f32_biased(io[0]), vs.x, bx), tile_w0, o_f[nt1][0]);
          o_f[nt1][1] = fmaf(fmaf(s32_to_f32_biased(io[1]), vs.y, by), tile_w0, o_f[nt1][1]);
          o_f[nt1][2] = fmaf(fmaf(s32_to_f32_biased(io[2]), vs.x, bx), tile_w1, o_f[nt1][2]);
          o_f[nt1][3] = fmaf(fmaf(s32_to_f32_biased(io[3]), vs.y, by), tile_w1, o_f[nt1][3]);
        }
      }
    }
    if constexpr (kStages != 2) stage = (stage + 1 == kStages) ? 0 : (stage + 1);
  }
  ptx::cp_wait<0>();

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(k_all_lanes, l[r], 1);
    l[r] += __shfl_xor_sync(k_all_lanes, l[r], 2);
  }
  const float inv_l0 = l[0] > 0.f ? (1.f / l[0]) : 0.f;
  const float inv_l1 = l[1] > 0.f ? (1.f / l[1]) : 0.f;
  tela::kernels::pdl_launch_dependents();

  int epi_bh = int(gridDim.y) - 1 - int(blockIdx.y);
  int epi_q_row0 = int(blockIdx.x) * kBr + warp * 16;
  asm volatile("" : "+r"(epi_bh), "+r"(epi_q_row0));
  const int epi_b = epi_bh / k_dec_heads, epi_h = epi_bh % k_dec_heads;
  const int col_pair = (lane & 3) * 2;
  if constexpr (OutputBf16) {
    const int r_segs[2] = {epi_q_row0 + (lane >> 2), epi_q_row0 + (lane >> 2) + 8};
    const float inv_l[2] = {inv_l0, inv_l1};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (r_segs[half] >= S) continue;
      const int g_row = epi_b * S + r_segs[half];
      __nv_bfloat16* dst = bf16_out + std::size_t(g_row) * k_dec_dim + epi_h * k_dec_head_dim + col_pair;
      const float sc = inv_l[half];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) =
            __floats2bfloat162_rn(o_f[nt][half * 2] * sc, o_f[nt][half * 2 + 1] * sc);
      }
    }
  } else {
    __syncthreads();
    float* epi_w = reinterpret_cast<float*>(kv_smem) + warp * (8 * 68);
    const int gid = lane >> 2;
    const int qw = lane >> 3, l8 = lane & 7;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float sc = (half == 0) ? inv_l0 : inv_l1;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        epi_w[gid * 68 + nt * 8 + col_pair] = o_f[nt][half * 2] * sc;
        epi_w[gid * 68 + nt * 8 + col_pair + 1] = o_f[nt][half * 2 + 1] * sc;
      }
      __syncwarp();
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = p * 4 + qw;
        const int r_seg = epi_q_row0 + half * 8 + r_loc;
        if (r_seg < S) {
          const float4 a4 = *reinterpret_cast<const float4*>(&epi_w[r_loc * 68 + l8 * 8]);
          const float4 b4 = *reinterpret_cast<const float4*>(&epi_w[r_loc * 68 + l8 * 8 + 4]);
          float v[8] = {a4.x, a4.y, a4.z, a4.w, b4.x, b4.y, b4.z, b4.w};
          tela::linear::int4::detail::walsh_hadamard<64>(v, l8);
          __half sh;
          const std::uint32_t packed = tela::linear::int4::detail::quantize_group_pack<64>(v, 1.0f, sh);
          const int g_row = epi_b * S + r_seg;
          l2::store_u32_cs(q_out + std::size_t(g_row) * (k_dec_dim / 2) + epi_h * 32 + l8 * 4, packed);
          if (l8 == 0) s_out[std::size_t(epi_h) * s_out_stride + g_row] = sh;
        }
      }
      __syncwarp();
    }
  }
}

template <bool IsFp8, bool OutputBf16>
void launch_dec_attend(const __nv_bfloat16* qkv, const float2* rope, int B, int S, void* workspace,
                       std::uint8_t* q_out, __half* s_out, int s_out_stride, __nv_bfloat16* bf16_out,
                       cudaStream_t stream) {
  if (B <= 0 || S <= 0) return;
  const DecAttnBufs bufs = carve_dec_attn<IsFp8>(workspace, B, S);
  const dim3 pgrid(unsigned(bufs.num_tiles), unsigned(B * k_dec_heads));
  constexpr int kAttendBr = IsFp8 ? 64 : 128;
  constexpr int kAttendThreads = IsFp8 ? 128 : 256;
  const dim3 agrid(unsigned(div_up(S, kAttendBr)), unsigned(B * k_dec_heads));
  const bool use_pdl = tela::kernels::device_supports_pdl();
  ptx::configure_smem<attend_dec_quant_kernel<IsFp8, OutputBf16>, true>(0);
  prepare_kv_dec_quant_kernel<IsFp8><<<pgrid, 256, 0, stream>>>(qkv, rope, S, bufs);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(tela::kernels::pdl_launch(attend_dec_quant_kernel<IsFp8, OutputBf16>, agrid, dim3(kAttendThreads), 0, stream,
                                       use_pdl, qkv, rope, bufs, S, q_out, s_out, s_out_stride, bf16_out));
}

}

std::size_t dec_attn_workspace_bytes(int B, int S) {
  const int num_tiles = div_up(S, k_attn_tile), s_pad = num_tiles * k_attn_tile;
  const std::size_t bh = std::size_t(B) * k_dec_heads;
  const std::size_t kv_bytes = round_up(bh * s_pad * k_dec_head_dim, std::size_t(128)) * 2;
  if (ptx::device_has_fp8()) return kv_bytes + round_up(bh * num_tiles * sizeof(float2), std::size_t(128));
  return kv_bytes + round_up(bh * num_tiles * sizeof(float), std::size_t(128)) +
         round_up(bh * num_tiles * k_dec_head_dim * sizeof(float), std::size_t(128));
}

void launch_dec_attend_quant(const __nv_bfloat16* qkv, const float2* rope, int B, int S, void* workspace,
                             std::uint8_t* q_out, __half* s_out, int s_out_stride, cudaStream_t stream) {
  if (ptx::device_has_fp8())
    launch_dec_attend<true, false>(qkv, rope, B, S, workspace, q_out, s_out, s_out_stride, nullptr, stream);
  else
    launch_dec_attend<false, false>(qkv, rope, B, S, workspace, q_out, s_out, s_out_stride, nullptr, stream);
}

void launch_dec_attend_bf16(const __nv_bfloat16* qkv, const float2* rope, int B, int S, void* workspace,
                            __nv_bfloat16* out, cudaStream_t stream) {
  if (ptx::device_has_fp8())
    launch_dec_attend<true, true>(qkv, rope, B, S, workspace, nullptr, nullptr, 0, out, stream);
  else
    launch_dec_attend<false, true>(qkv, rope, B, S, workspace, nullptr, nullptr, 0, out, stream);
}

}
