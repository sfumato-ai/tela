#include "models/h3/kernels/video_vae_common.cuh"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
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
constexpr float k_fp8_v_scale = 4.0f;
constexpr float k_fp8_v_inv_scale = 0.25f;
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
  b.k_scale = static_cast<float*>(take(bh * num_tiles * sizeof(float)));
  b.v_scale = static_cast<float*>(take(bh * num_tiles * k_dec_head_dim * sizeof(float)));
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
__global__ void __launch_bounds__(256, 4)
prepare_kv_dec_quant_kernel(const __nv_bfloat16* __restrict__ qkv, const float2* __restrict__ rope, int S,
                            DecAttnBufs bufs) {
  __shared__ __align__(16) __nv_bfloat16 sm_k[64][64];
  __shared__ __align__(16) __nv_bfloat16 sm_v[64][64];
  __shared__ __align__(16) std::uint8_t sm_out[64][64];
  __shared__ float warp_max[8];

  const int tile_id = int(blockIdx.x), bh = int(blockIdx.y);
  const int b = bh / k_dec_heads, h = bh % k_dec_heads;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile_row0 = tile_id * k_attn_tile;

  const std::uint32_t sm_k_base = ptx::to_smem(sm_k);
  const std::uint32_t sm_v_base = ptx::to_smem(sm_v);
  const __nv_bfloat16* const h_base = qkv + std::size_t(b * S) * k_dec_qkv_dim + std::size_t(h) * (3 * k_dec_head_dim);
#pragma unroll
  for (int st = 0; st < 2; ++st) {
    const int idx = tid + st * 256;
    const int r_loc = idx >> 3;
    const int c = idx & 7;
    const int r_seg = tile_row0 + r_loc;
    const bool valid = r_seg < S;
    const __nv_bfloat16* const r_ptr = valid ? (h_base + std::size_t(r_seg) * k_dec_qkv_dim) : h_base;
    const std::uint32_t k_off = std::uint32_t(r_loc * 128 + c * 16);
    const std::uint32_t v_off = std::uint32_t(r_loc * 128 + ((c ^ ((r_loc >> 1) & 7)) << 4));
    ptx::cp_async16_z(sm_k_base + k_off, r_ptr + k_dec_head_dim + c * 8, valid ? 16 : 0);
    ptx::cp_async16_z(sm_v_base + v_off, r_ptr + 2 * k_dec_head_dim + c * 8, valid ? 16 : 0);
  }
  ptx::cp_commit();
  ptx::cp_wait<0>();
  __syncthreads();

  const int partner = lane < 12 ? (lane + 12) : (lane < 24 ? (lane - 12) : lane);
  const float rope_sgn = lane < 12 ? -1.f : 1.f;
  const int rope_pair0 = (lane < 12 ? lane : (lane - 12)) * 2;

  float w_kmax = 0.f;
#pragma unroll 4
  for (int i = 0; i < 8; ++i) {
    const int r_loc = warp * 8 + i;
    const int r_seg = tile_row0 + r_loc;
    if (r_seg < S) {
      const float2 kf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(sm_k[r_loc])[lane]);
      float kss = kf.x * kf.x + kf.y * kf.y;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) kss += __shfl_xor_sync(k_all_lanes, kss, off);
      const float kinv = rsqrtf(kss * (1.f / 64.f) + k_dec_eps);
      float k0 = kf.x * kinv, k1 = kf.y * kinv;
      const float kp0 = __shfl_sync(k_all_lanes, k0, partner);
      const float kp1 = __shfl_sync(k_all_lanes, k1, partner);
      if (lane < 24) {
        const float4 cs = __ldg(reinterpret_cast<const float4*>(rope + std::size_t(r_seg) * k_dec_rope_pairs + rope_pair0));
        k0 = fmaf(k0, cs.x, rope_sgn * kp0 * cs.y);
        k1 = fmaf(k1, cs.z, rope_sgn * kp1 * cs.w);
      }
      reinterpret_cast<__nv_bfloat162*>(sm_k[r_loc])[lane] = __floats2bfloat162_rn(k0, k1);
      w_kmax = fmaxf(w_kmax, fmaxf(fabsf(k0), fabsf(k1)));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) w_kmax = fmaxf(w_kmax, __shfl_xor_sync(k_all_lanes, w_kmax, off));
  if (lane == 0) warp_max[warp] = w_kmax;
  __syncthreads();

  float tile_kmax = warp_max[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) tile_kmax = fmaxf(tile_kmax, warp_max[w]);
  const float k_top = fmaxf(tile_kmax, 1e-30f), inv_k = 127.f / k_top;
  if (tid == 0) bufs.k_scale[std::size_t(bh) * bufs.num_tiles + tile_id] = k_top * (1.f / 127.f);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r_loc = warp * 8 + i;
    const float2 kr = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(sm_k[r_loc])[lane]);
    *reinterpret_cast<std::uint16_t*>(&sm_out[r_loc][2 * lane]) = pack_s8x2(kr.x * inv_k, kr.y * inv_k);
  }
  __syncthreads();
  {
    auto* k_tile = reinterpret_cast<uint4*>(bufs.k_i8 + (std::size_t(bh) * bufs.s_pad + tile_row0) * k_dec_head_dim);
    k_tile[tid] = reinterpret_cast<const uint4*>(sm_out)[tid];
  }
  __syncthreads();

  const int k0 = attn_orig_k(2 * lane), k1 = attn_orig_k(2 * lane + 1);
  const int v_sw0 = ((k0 >> 1) & 7) << 3, v_sw1 = ((k1 >> 1) & 7) << 3;
  const std::size_t vt_tile_base = (std::size_t(bh) * bufs.num_tiles + tile_id) * k_dec_head_dim;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = warp * 8 + i;
    const float v0 = __bfloat162float(sm_v[k0][d ^ v_sw0]), v1 = __bfloat162float(sm_v[k1][d ^ v_sw1]);
    if constexpr (IsFp8) {
      *reinterpret_cast<std::uint16_t*>(&sm_out[d][2 * lane]) =
          ptx::pack_e4m3x2(v0 * k_fp8_v_inv_scale, v1 * k_fp8_v_inv_scale);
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
__global__ void __launch_bounds__(256, 2)
attend_dec_quant_kernel(const __nv_bfloat16* __restrict__ qkv, const float2* __restrict__ rope, DecAttnBufs bufs,
                        int S, std::uint8_t* __restrict__ q_out, __half* __restrict__ s_out, int s_out_stride,
                        __nv_bfloat16* __restrict__ bf16_out) {
  constexpr int kWarps = 8, kBr = kWarps * 16;
  constexpr int kStages = 3;
  constexpr int kTileBytes = k_attn_tile * k_dec_head_dim;
  __shared__ __align__(128) std::uint8_t kv_smem[kStages * 2 * kTileBytes];
  __shared__ float q_sc_smem[kBr];
  __shared__ float vs_smem[IsFp8 ? 1 : kStages][IsFp8 ? 1 : k_dec_head_dim];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  if constexpr (!IsFp8) {
    __trap();
    return;
  }
#endif

  const int q_block = blockIdx.x, bh = blockIdx.y;
  const int b = bh / k_dec_heads, h = bh % k_dec_heads;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q_blk_row0 = q_block * kBr;
  const int q_row0 = q_blk_row0 + warp * 16;
  if (q_blk_row0 >= S) return;
  const bool active_warp = q_row0 < S;

  const std::uint32_t smem_base = ptx::to_smem(kv_smem);
  {
    const __nv_bfloat16* const h_base = qkv + std::size_t(b * S) * k_dec_qkv_dim + std::size_t(h) * (3 * k_dec_head_dim);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int idx = tid + st * 256;
      const int r_loc = idx >> 3;
      const int c = idx & 7;
      const int r_seg = q_blk_row0 + r_loc;
      const bool valid = r_seg < S;
      const __nv_bfloat16* const src = valid ? (h_base + std::size_t(r_seg) * k_dec_qkv_dim + c * 8) : h_base;
      ptx::cp_async16_z(smem_base + std::uint32_t(r_loc * 128 + c * 16), src, valid ? 16 : 0);
    }
    ptx::cp_commit();
    ptx::cp_wait<0>();
    __syncthreads();
  }

  std::uint8_t* const q_smem = kv_smem + kBr * k_dec_head_dim * 2;
  const std::uint32_t q_smem_base = smem_base + kBr * k_dec_head_dim * 2;
  if (active_warp) {
    const int partner = lane < 12 ? (lane + 12) : (lane < 24 ? (lane - 12) : lane);
    const float rope_sgn = lane < 12 ? -1.f : 1.f;
    const int rope_pair0 = (lane < 12 ? lane : (lane - 12)) * 2;
    const int q_c = lane >> 3;
    const int q_boff = (lane & 7) * 2;
    const auto* const q_raw = reinterpret_cast<const __nv_bfloat162*>(kv_smem);
#pragma unroll 1
    for (int i = 0; i < 16; ++i) {
      const int r_loc = warp * 16 + i;
      const int r_seg = q_row0 + i;
      std::uint16_t packed = 0;
      float sc = 0.f;
      if (r_seg < S) {
        const float2 qf = __bfloat1622float2(q_raw[r_loc * 32 + lane]);
        float qss = qf.x * qf.x + qf.y * qf.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) qss += __shfl_xor_sync(k_all_lanes, qss, off);
        const float qinv = rsqrtf(qss * (1.f / 64.f) + k_dec_eps);
        float q0 = qf.x * qinv, q1 = qf.y * qinv;
        const float qp0 = __shfl_sync(k_all_lanes, q0, partner);
        const float qp1 = __shfl_sync(k_all_lanes, q1, partner);
        if (lane < 24) {
          const float4 cs = __ldg(reinterpret_cast<const float4*>(rope + std::size_t(r_seg) * k_dec_rope_pairs + rope_pair0));
          q0 = fmaf(q0, cs.x, rope_sgn * qp0 * cs.y);
          q1 = fmaf(q1, cs.z, rope_sgn * qp1 * cs.w);
        }
        float peak = fmaxf(fabsf(q0), fabsf(q1));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(k_all_lanes, peak, off));
        const float top = fmaxf(peak, 1e-30f), inv_q = 127.f / top;
        packed = pack_s8x2(q0 * inv_q, q1 * inv_q);
        sc = top * (1.f / 127.f);
      }
      *reinterpret_cast<std::uint16_t*>(q_smem + ptx::swizzle64(r_loc, q_c) + q_boff) = packed;
      if (lane == 0) q_sc_smem[r_loc] = sc;
    }
  }
  __syncwarp();

  std::uint32_t qa[2][4];
  if (active_warp) {
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
      const int r = warp * 16 + (lane & 15), c = kc * 2 + (lane >> 4);
      ptx::ldsm4(qa[kc], q_smem_base + ptx::swizzle64(r, c));
    }
  }
  const float q_sc0 = active_warp ? q_sc_smem[warp * 16 + (lane >> 2)] * k_dec_attn_scale_log2 : 0.f;
  const float q_sc1 = active_warp ? q_sc_smem[warp * 16 + (lane >> 2) + 8] * k_dec_attn_scale_log2 : 0.f;
  __syncthreads();

  tela::kernels::pdl_wait();

  const std::int8_t* k_head = bufs.k_i8 + std::size_t(bh) * bufs.s_pad * k_dec_head_dim;
  const std::uint8_t* vt_head = bufs.vt_q + std::size_t(bh) * bufs.s_pad * k_dec_head_dim;
  const float* ksc_head = bufs.k_scale + std::size_t(bh) * bufs.num_tiles;
  const float* vsc_head = bufs.v_scale + std::size_t(bh) * bufs.num_tiles * k_dec_head_dim;

  const int n_tiles = bufs.num_tiles;
  const std::uint32_t cp_off0 = ptx::swizzle64(tid >> 2, tid & 3);
  auto load_stage = [&](int step, int stage) {
    const int tile_idx = n_tiles - 1 - step;
    const std::uint32_t k_base = smem_base + stage * 2 * kTileBytes;
    const std::uint32_t v_base = k_base + kTileBytes;
    const std::int8_t* kp = k_head + std::size_t(tile_idx) * kTileBytes;
    const std::uint8_t* vp = vt_head + std::size_t(tile_idx) * kTileBytes;
    ptx::cp_async16(k_base + cp_off0, kp + tid * 16);
    ptx::cp_async16(v_base + cp_off0, vp + tid * 16);
    if constexpr (!IsFp8) {
      if (tid < k_dec_head_dim) vs_smem[stage][tid] = vsc_head[std::size_t(tile_idx) * k_dec_head_dim + tid];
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

  const int k_key = lane & 15, k_half = lane >> 4;
  const int vt_r = lane & 7, vt_c = lane >> 3;
  const int col_pair = (lane & 3) * 2;
  const int tail_valid = S - (n_tiles - 1) * k_attn_tile;

  int stage = 0, next_stage = kStages - 1;
  for (int step = 0; step < n_tiles; ++step) {
    ptx::cp_wait<kStages - 2>();
    __syncthreads();
    if (step + kStages - 1 < n_tiles) load_stage(step + kStages - 1, next_stage);
    else ptx::cp_commit();
    next_stage = (next_stage + 1 == kStages) ? 0 : (next_stage + 1);
    if (!active_warp) {
      stage = (stage + 1 == kStages) ? 0 : (stage + 1);
      continue;
    }

    const int t = n_tiles - 1 - step;
    const std::uint32_t k_smem = smem_base + stage * 2 * kTileBytes;
    const std::uint32_t v_smem = k_smem + kTileBytes;
    const float k_sc = ksc_head[t];
    const float sc0 = q_sc0 * k_sc, sc1 = q_sc1 * k_sc;
    const float b0 = -k_i2f_bias * sc0, b1 = -k_i2f_bias * sc1;
    const bool is_last = (t == n_tiles - 1) && (tail_valid < k_attn_tile);

    float s[8][4];
    float top[2] = {-3e38f, -3e38f};
    std::uint32_t kb0[4], kb1[4];
    ptx::ldsm4(kb0, k_smem + ptx::swizzle64(k_key, k_half));
#pragma unroll
    for (int nt2 = 0; nt2 < 4; ++nt2) {
      int is0[4] = {0, 0, 0, 0}, is1[4] = {0, 0, 0, 0};
      ptx::ldsm4(kb1, k_smem + ptx::swizzle64(nt2 * 16 + k_key, 2 + k_half));
      ptx::mma_s8(is0, qa[0], kb0[0], kb0[2]);
      ptx::mma_s8(is1, qa[0], kb0[1], kb0[3]);
      if (nt2 + 1 < 4) ptx::ldsm4(kb0, k_smem + ptx::swizzle64((nt2 + 1) * 16 + k_key, k_half));
      ptx::mma_s8(is0, qa[1], kb1[0], kb1[2]);
      ptx::mma_s8(is1, qa[1], kb1[1], kb1[3]);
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

    if constexpr (IsFp8) {
      const bool up0 = top[0] > m[0] + 0.75f, up1 = top[1] > m[1] + 0.75f;
      if (__any_sync(k_all_lanes, up0 || up1)) {
        const float alpha0 = up0 ? ptx::ex2(m[0] - top[0]) : 1.f;
        const float alpha1 = up1 ? ptx::ex2(m[1] - top[1]) : 1.f;
        m[0] = up0 ? top[0] : m[0];
        m[1] = up1 ? top[1] : m[1];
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
      const float ref0 = 7.0f - m[0], ref1 = 7.0f - m[1];
      std::uint32_t a0[4];
      {
        const float p00 = ptx::ex2(s[0][0] + ref0), p01 = ptx::ex2(s[0][1] + ref0);
        const float p10 = ptx::ex2(s[1][0] + ref0), p11 = ptx::ex2(s[1][1] + ref0);
        const float p20 = ptx::ex2(s[2][0] + ref0), p21 = ptx::ex2(s[2][1] + ref0);
        const float p30 = ptx::ex2(s[3][0] + ref0), p31 = ptx::ex2(s[3][1] + ref0);
        l[0] += (p00 + p01) + (p10 + p11) + (p20 + p21) + (p30 + p31);
        a0[0] = ptx::pack_e4m3(p00, p01, p10, p11);
        a0[2] = ptx::pack_e4m3(p20, p21, p30, p31);
        const float q02 = ptx::ex2(s[0][2] + ref1), q03 = ptx::ex2(s[0][3] + ref1);
        const float q12 = ptx::ex2(s[1][2] + ref1), q13 = ptx::ex2(s[1][3] + ref1);
        const float q22 = ptx::ex2(s[2][2] + ref1), q23 = ptx::ex2(s[2][3] + ref1);
        const float q32 = ptx::ex2(s[3][2] + ref1), q33 = ptx::ex2(s[3][3] + ref1);
        l[1] += (q02 + q03) + (q12 + q13) + (q22 + q23) + (q32 + q33);
        a0[1] = ptx::pack_e4m3(q02, q03, q12, q13);
        a0[3] = ptx::pack_e4m3(q22, q23, q32, q33);
      }

      std::uint32_t o16[4][2] = {};
      std::uint32_t a1[4];
      const std::uint32_t v0_lo = v_smem + ptx::swizzle64(vt_r, vt_c & 1);
      std::uint32_t vb_lo[2][2];
      ptx::ldsm2(vb_lo[0], v0_lo);
      {
        auto accum_f16 = [&](int nt, const std::uint32_t (&h)[2]) {
          const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&h[0]));
          const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&h[1]));
          o_f[nt][0] += p0.x, o_f[nt][1] += p0.y, o_f[nt][2] += p1.x, o_f[nt][3] += p1.y;
        };

        ptx::ldsm2(vb_lo[1], v0_lo + 1u * 8u * k_attn_tile);
        ptx::mma_e4m3_f16(o16[0], a0, vb_lo[0][0], vb_lo[0][1]);
        const float p40 = ptx::ex2(s[4][0] + ref0), p41 = ptx::ex2(s[4][1] + ref0);
        const float p50 = ptx::ex2(s[5][0] + ref0), p51 = ptx::ex2(s[5][1] + ref0);
        const float l0_45 = (p40 + p41) + (p50 + p51);
        a1[0] = ptx::pack_e4m3(p40, p41, p50, p51);

        ptx::ldsm2(vb_lo[0], v0_lo + 2u * 8u * k_attn_tile);
        ptx::mma_e4m3_f16(o16[1], a0, vb_lo[1][0], vb_lo[1][1]);
        const float q42 = ptx::ex2(s[4][2] + ref1), q43 = ptx::ex2(s[4][3] + ref1);
        const float q52 = ptx::ex2(s[5][2] + ref1), q53 = ptx::ex2(s[5][3] + ref1);
        const float l1_45 = (q42 + q43) + (q52 + q53);
        a1[1] = ptx::pack_e4m3(q42, q43, q52, q53);

        ptx::ldsm2(vb_lo[1], v0_lo + 3u * 8u * k_attn_tile);
        ptx::mma_e4m3_f16(o16[2], a0, vb_lo[0][0], vb_lo[0][1]);
        const float p60 = ptx::ex2(s[6][0] + ref0), p61 = ptx::ex2(s[6][1] + ref0);
        const float p70 = ptx::ex2(s[7][0] + ref0), p71 = ptx::ex2(s[7][1] + ref0);
        l[0] += (l0_45 + (p60 + p61)) + (p70 + p71);
        a1[2] = ptx::pack_e4m3(p60, p61, p70, p71);

        const std::uint32_t v0_full = v_smem + ptx::swizzle64(vt_r, vt_c);
        ptx::mma_e4m3_f16(o16[3], a0, vb_lo[1][0], vb_lo[1][1]);
        const float q62 = ptx::ex2(s[6][2] + ref1), q63 = ptx::ex2(s[6][3] + ref1);
        const float q72 = ptx::ex2(s[7][2] + ref1), q73 = ptx::ex2(s[7][3] + ref1);
        l[1] += (l1_45 + (q62 + q63)) + (q72 + q73);
        a1[3] = ptx::pack_e4m3(q62, q63, q72, q73);

        std::uint32_t vb4[4];
#pragma unroll
        for (int nt = 4; nt < 8; ++nt) {
          ptx::ldsm4(vb4, v0_full + std::uint32_t(nt * 8 * k_attn_tile));
          std::uint32_t tmp[2] = {0u, 0u};
          ptx::mma_e4m3_f16(tmp, a0, vb4[0], vb4[1]);
          ptx::mma_e4m3_f16(tmp, a1, vb4[2], vb4[3]);
          accum_f16(nt, tmp);
        }

        const std::uint32_t v0_hi = v_smem + ptx::swizzle64(vt_r, 2 + (vt_c & 1));
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          ptx::ldsm2(vb_lo[0], v0_hi + std::uint32_t(nt * 8 * k_attn_tile));
          ptx::mma_e4m3_f16(o16[nt], a1, vb_lo[0][0], vb_lo[0][1]);
          accum_f16(nt, o16[nt]);
        }
      }
    } else {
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
      const float ref0 = kU8Shift - m[0], ref1 = kU8Shift - m[1];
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
      l[0] += float(sum0);
      l[1] += float(sum1);

      const std::uint32_t v0 = v_smem + ptx::swizzle64(vt_r, vt_c);
      std::uint32_t vb[4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        ptx::ldsm4(vb, v0 + std::uint32_t(nt * 8 * k_attn_tile));
        int io[4] = {0, 0, 0, 0};
        ptx::mma_u8s8(io, a[0], vb[0], vb[1]);
        ptx::mma_u8s8(io, a[1], vb[2], vb[3]);
        const float2 vs = *reinterpret_cast<const float2*>(&vs_smem[stage][nt * 8 + col_pair]);
        const float bx = -k_i2f_bias * vs.x, by = -k_i2f_bias * vs.y;
        o_f[nt][0] += fmaf(s32_to_f32_biased(io[0]), vs.x, bx);
        o_f[nt][1] += fmaf(s32_to_f32_biased(io[1]), vs.y, by);
        o_f[nt][2] += fmaf(s32_to_f32_biased(io[2]), vs.x, bx);
        o_f[nt][3] += fmaf(s32_to_f32_biased(io[3]), vs.y, by);
      }
    }
    stage = (stage + 1 == kStages) ? 0 : (stage + 1);
  }
  ptx::cp_wait<0>();
  if (!active_warp) {
    tela::kernels::pdl_launch_dependents();
    if constexpr (!OutputBf16) __syncthreads();
    return;
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(k_all_lanes, l[r], 1);
    l[r] += __shfl_xor_sync(k_all_lanes, l[r], 2);
  }
  const float out_scale = IsFp8 ? k_fp8_v_scale : 1.f;
  const float inv_l0 = l[0] > 0.f ? (out_scale / l[0]) : 0.f;
  const float inv_l1 = l[1] > 0.f ? (out_scale / l[1]) : 0.f;
  tela::kernels::pdl_launch_dependents();

  if constexpr (OutputBf16) {
    const int r0_seg = q_row0 + (lane >> 2);
    const int r_segs[2] = {r0_seg, r0_seg + 8};
    const float inv_l[2] = {inv_l0, inv_l1};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (r_segs[half] >= S) continue;
      const int g_row = b * S + r_segs[half];
      __nv_bfloat16* dst = bf16_out + std::size_t(g_row) * k_dec_dim + h * k_dec_head_dim + col_pair;
      const float sc = inv_l[half];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        float2 fv;
        fv = {o_f[nt][half * 2], o_f[nt][half * 2 + 1]};
        *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) = __floats2bfloat162_rn(fv.x * sc, fv.y * sc);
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
        float2 fv;
        fv = {o_f[nt][half * 2], o_f[nt][half * 2 + 1]};
        epi_w[gid * 68 + nt * 8 + col_pair] = fv.x * sc;
        epi_w[gid * 68 + nt * 8 + col_pair + 1] = fv.y * sc;
      }
      __syncwarp();
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = p * 4 + qw;
        const int r_seg = q_row0 + half * 8 + r_loc;
        if (r_seg < S) {
          const float4 a4 = *reinterpret_cast<const float4*>(&epi_w[r_loc * 68 + l8 * 8]);
          const float4 b4 = *reinterpret_cast<const float4*>(&epi_w[r_loc * 68 + l8 * 8 + 4]);
          float v[8] = {a4.x, a4.y, a4.z, a4.w, b4.x, b4.y, b4.z, b4.w};
          tela::linear::int4::detail::walsh_hadamard<64>(v, l8);
          __half sh;
          const std::uint32_t packed = tela::linear::int4::detail::quantize_group_pack<64>(v, 1.0f, sh);
          const int g_row = b * S + r_seg;
          l2::store_u32_cs(q_out + std::size_t(g_row) * (k_dec_dim / 2) + h * 32 + l8 * 4, packed);
          if (l8 == 0) s_out[std::size_t(h) * s_out_stride + g_row] = sh;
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
  TELA_CHECK(qkv != nullptr && rope != nullptr && workspace != nullptr && tela::kernels::is_aligned16(qkv) &&
                 tela::kernels::is_aligned16(rope) && tela::kernels::is_aligned16(workspace),
             "vae::dec_attend: qkv, rope, and workspace must be non-null and 16-byte aligned");
  const DecAttnBufs bufs = carve_dec_attn(workspace, B, S);
  const dim3 pgrid(unsigned(bufs.num_tiles), unsigned(B * k_dec_heads));
  constexpr int kAttendBr = 128;
  const dim3 agrid(unsigned(div_up(S, kAttendBr)), unsigned(B * k_dec_heads));
  const bool use_pdl = tela::kernels::device_supports_pdl();
  CUDA_CHECK(tela::kernels::pdl_launch(prepare_kv_dec_quant_kernel<IsFp8>, pgrid, dim3(256), 0, stream, use_pdl,
                                       qkv, rope, S, bufs));
  CUDA_CHECK(tela::kernels::pdl_launch(attend_dec_quant_kernel<IsFp8, OutputBf16>, agrid, dim3(256), 0, stream,
                                       use_pdl, qkv, rope, bufs, S, q_out, s_out, s_out_stride, bf16_out));
}

}

std::size_t dec_attn_workspace_bytes(int B, int S) {
  const int num_tiles = div_up(S, k_attn_tile), s_pad = num_tiles * k_attn_tile;
  const std::size_t bh = std::size_t(B) * k_dec_heads;
  return round_up(bh * s_pad * k_dec_head_dim, std::size_t(128)) * 2 +
         round_up(bh * num_tiles * sizeof(float), std::size_t(128)) +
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
