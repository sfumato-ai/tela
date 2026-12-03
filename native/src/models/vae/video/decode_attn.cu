#include "models/vae/video/decode_common.cuh"
#include "kernels/attn/common/ptx.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cstddef>
#include <stdexcept>

namespace h3::vae {
namespace {

namespace ptx = h3::attn::ptx;

constexpr int k_attn_tile = 64;
constexpr float k_log2_e = 1.4426950408889634f;
constexpr float k_dec_attn_scale_log2 = 0.125f * k_log2_e;
constexpr float k_fp8_v_scale = 4.0f;
constexpr float k_fp8_v_inv_scale = 0.25f;

__device__ __forceinline__ int attn_orig_k(int slot) {
  return (slot & ~15) | ((slot & 2) << 2) | ((slot & 12) >> 1) | (slot & 1);
}

struct DecAttnBufs {
  std::int8_t* q_i8;
  std::int8_t* k_i8;
  std::uint8_t* vt_q;
  float* q_scale;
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
  b.q_i8 = static_cast<std::int8_t*>(take(bh * s_pad * k_dec_head_dim));
  b.k_i8 = static_cast<std::int8_t*>(take(bh * s_pad * k_dec_head_dim));
  b.vt_q = static_cast<std::uint8_t*>(take(bh * s_pad * k_dec_head_dim));
  b.q_scale = static_cast<float*>(take(bh * s_pad * sizeof(float)));
  b.k_scale = static_cast<float*>(take(bh * num_tiles * sizeof(float)));
  b.v_scale = static_cast<float*>(take(bh * num_tiles * k_dec_head_dim * sizeof(float)));
  b.num_tiles = num_tiles;
  b.s_pad = s_pad;
  return b;
}

template <bool IsFp8>
__global__ void __launch_bounds__(256)
prepare_qkv_dec_quant_kernel(const __nv_bfloat16* __restrict__ qkv, const float2* __restrict__ rope, int S,
                             DecAttnBufs bufs, TileShareGather gather) {
  __shared__ __nv_bfloat16 sm_k[64][68];
  __shared__ __nv_bfloat16 sm_v[64][68];
  __shared__ float sm_q[8][65];
  __shared__ float warp_max[8];
  const int tile_id = blockIdx.x, bh = blockIdx.y;
  const int b = bh / k_dec_heads, h = bh % k_dec_heads;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int tile_row0 = tile_id * k_attn_tile;
  const int tile_hw = gather.th_lat * gather.tw_lat;
  const int tile_patches = gather.T * tile_hw;
  const int n_unique = gather.T * gather.h_lat * gather.w_lat;
  const int tile_y0 = gather.tile_yx ? gather.tile_yx[2 * b] : 0;
  const int tile_x0 = gather.tile_yx ? gather.tile_yx[2 * b + 1] : 0;
  const bool voronoi_q = (gather.owned_counts != nullptr);
  const int m_own = voronoi_q ? gather.owned_counts[b] : 0;
  const int q_patches = gather.T * m_own;
  const int s_q = voronoi_q ? (q_patches + k_dec_suffix_tokens) : S;

  float w_kmax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r_loc = warp * 8 + i;
    const int r_seg = tile_row0 + r_loc;
    std::uint16_t* q_dst = reinterpret_cast<std::uint16_t*>(bufs.q_i8 + (std::size_t(bh) * bufs.s_pad + r_seg) * k_dec_head_dim);
    if (r_seg < S) {
      int kv_row;
      if (gather.tile_yx) {
        if (r_seg < tile_patches) {
          const int t = r_seg / tile_hw;
          const int lyx = r_seg - t * tile_hw;
          const int ly = lyx / gather.tw_lat;
          const int lx = lyx - ly * gather.tw_lat;
          kv_row = (t * gather.h_lat + tile_y0 + ly) * gather.w_lat + tile_x0 + lx;
        } else {
          kv_row = n_unique + (gather.tile_offset + b) * k_dec_suffix_tokens + (r_seg - tile_patches);
        }
      } else {
        kv_row = b * S + r_seg;
      }
      const __nv_bfloat16* kv_base = qkv + std::size_t(kv_row) * k_dec_qkv_dim + std::size_t(h) * (3 * k_dec_head_dim);
      const float2 kf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(kv_base + k_dec_head_dim)[lane]);
      *reinterpret_cast<__nv_bfloat162*>(&sm_v[r_loc][2 * lane]) =
          reinterpret_cast<const __nv_bfloat162*>(kv_base + 2 * k_dec_head_dim)[lane];

      float kss = kf.x * kf.x + kf.y * kf.y;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) kss += __shfl_xor_sync(k_all_lanes, kss, off);
      const float kinv = rsqrtf(kss * (1.f / 64.f) + k_dec_eps);
      sm_q[warp][2 * lane] = kf.x * kinv;
      sm_q[warp][2 * lane + 1] = kf.y * kinv;
      __syncwarp();
      if (lane < k_dec_rope_pairs) {
        const float2 cs = rope[std::size_t(r_seg) * k_dec_rope_pairs + lane];
        const float k1 = sm_q[warp][lane], k2 = sm_q[warp][lane + k_dec_rope_pairs];
        sm_q[warp][lane] = k1 * cs.x - k2 * cs.y;
        sm_q[warp][lane + k_dec_rope_pairs] = k2 * cs.x + k1 * cs.y;
      }
      __syncwarp();
      const float k0 = sm_q[warp][2 * lane], k1v = sm_q[warp][2 * lane + 1];
      *reinterpret_cast<__nv_bfloat162*>(&sm_k[r_loc][2 * lane]) = __floats2bfloat162_rn(k0, k1v);
      w_kmax = fmaxf(w_kmax, fmaxf(fabsf(k0), fabsf(k1v)));

      if (r_seg < s_q) {
        int q_row = kv_row;
        int q_rope_r = r_seg;
        if (voronoi_q) {
          if (r_seg < q_patches) {
            const int t = r_seg / m_own;
            const int lyx = gather.owned_lyx[b * (gather.th_lat * gather.tw_lat) + (r_seg - t * m_own)];
            const int ly = lyx / gather.tw_lat, lx = lyx - ly * gather.tw_lat;
            q_row = (t * gather.h_lat + tile_y0 + ly) * gather.w_lat + tile_x0 + lx;
            q_rope_r = t * tile_hw + lyx;
          } else {
            const int s_idx = r_seg - q_patches;
            q_row = n_unique + (gather.tile_offset + b) * k_dec_suffix_tokens + s_idx;
            q_rope_r = tile_patches + s_idx;
          }
        }
        const __nv_bfloat16* q_base =
            voronoi_q ? (qkv + std::size_t(q_row) * k_dec_qkv_dim + std::size_t(h) * (3 * k_dec_head_dim)) : kv_base;
        const float2 qf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(q_base)[lane]);
        float qss = qf.x * qf.x + qf.y * qf.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) qss += __shfl_xor_sync(k_all_lanes, qss, off);
        const float qinv = rsqrtf(qss * (1.f / 64.f) + k_dec_eps);
        sm_q[warp][2 * lane] = qf.x * qinv;
        sm_q[warp][2 * lane + 1] = qf.y * qinv;
        __syncwarp();
        if (lane < k_dec_rope_pairs) {
          const float2 cs = rope[std::size_t(q_rope_r) * k_dec_rope_pairs + lane];
          const float q1 = sm_q[warp][lane], q2 = sm_q[warp][lane + k_dec_rope_pairs];
          sm_q[warp][lane] = q1 * cs.x - q2 * cs.y;
          sm_q[warp][lane + k_dec_rope_pairs] = q2 * cs.x + q1 * cs.y;
        }
        __syncwarp();
        const float q0 = sm_q[warp][2 * lane], q1v = sm_q[warp][2 * lane + 1];
        float peak = fmaxf(fabsf(q0), fabsf(q1v));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(k_all_lanes, peak, off));
        const float top = fmaxf(peak, 1e-30f), inv_q = 127.f / top;
        const int c0 = max(-127, min(127, __float2int_rn(q0 * inv_q)));
        const int c1 = max(-127, min(127, __float2int_rn(q1v * inv_q)));
        q_dst[lane] = std::uint16_t((c0 & 0xFF) | ((c1 & 0xFF) << 8));
        if (lane == 0) bufs.q_scale[std::size_t(bh) * bufs.s_pad + r_seg] = top * (1.f / 127.f);
      } else if (r_seg < ((s_q + 127) & ~127)) {
        q_dst[lane] = 0;
        if (lane == 0) bufs.q_scale[std::size_t(bh) * bufs.s_pad + r_seg] = 0.f;
      }
    } else {
      q_dst[lane] = 0;
      if (lane == 0) bufs.q_scale[std::size_t(bh) * bufs.s_pad + r_seg] = 0.f;
      *reinterpret_cast<__nv_bfloat162*>(&sm_k[r_loc][2 * lane]) = __floats2bfloat162_rn(0.f, 0.f);
      *reinterpret_cast<__nv_bfloat162*>(&sm_v[r_loc][2 * lane]) = __floats2bfloat162_rn(0.f, 0.f);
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
    const int r_seg = tile_row0 + r_loc;
    std::uint16_t* k_dst = reinterpret_cast<std::uint16_t*>(bufs.k_i8 + (std::size_t(bh) * bufs.s_pad + r_seg) * k_dec_head_dim);
    const float2 kr = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sm_k[r_loc][2 * lane]));
    const int c0 = max(-127, min(127, __float2int_rn(kr.x * inv_k)));
    const int c1 = max(-127, min(127, __float2int_rn(kr.y * inv_k)));
    k_dst[lane] = std::uint16_t((c0 & 0xFF) | ((c1 & 0xFF) << 8));
  }

  const int k0 = attn_orig_k(2 * lane), k1 = attn_orig_k(2 * lane + 1);
  const std::size_t vt_tile_base = (std::size_t(bh) * bufs.num_tiles + tile_id) * k_dec_head_dim;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = warp * 8 + i;
    const float v0 = __bfloat162float(sm_v[k0][d]), v1 = __bfloat162float(sm_v[k1][d]);
    std::uint8_t* dst = bufs.vt_q + (vt_tile_base + d) * k_attn_tile;
    if constexpr (IsFp8) {

      reinterpret_cast<std::uint16_t*>(dst)[lane] = ptx::pack_e4m3x2(v0 * k_fp8_v_inv_scale, v1 * k_fp8_v_inv_scale);
    } else {
      float peak = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(k_all_lanes, peak, off));
      const float top = fmaxf(peak, 1e-30f);
      const float inv_v = 127.f / top;
      if (lane == 0) bufs.v_scale[vt_tile_base + d] = top * (1.f / 127.f);
      const int c0 = max(-127, min(127, __float2int_rn(v0 * inv_v)));
      const int c1 = max(-127, min(127, __float2int_rn(v1 * inv_v)));
      reinterpret_cast<std::uint16_t*>(dst)[lane] = std::uint16_t((c0 & 0xFF) | ((c1 & 0xFF) << 8));
    }
  }
}

__device__ __forceinline__ int resolve_out_row(int r_seg, int b, int S, bool voronoi_q, int m_own,
                                               const TileShareGather& gather) {
  if (!voronoi_q) return b * S + r_seg;
  const int q_patches = gather.T * m_own;
  if (r_seg < q_patches) {
    const int t = r_seg / m_own;
    const int lyx = gather.owned_lyx[b * (gather.th_lat * gather.tw_lat) + (r_seg - t * m_own)];
    const int ly = lyx / gather.tw_lat, lx = lyx - ly * gather.tw_lat;
    return (t * gather.h_lat + gather.tile_yx[2 * b] + ly) * gather.w_lat + gather.tile_yx[2 * b + 1] + lx;
  }
  return gather.T * gather.h_lat * gather.w_lat + (gather.tile_offset + b) * k_dec_suffix_tokens + (r_seg - q_patches);
}

template <bool IsFp8, bool OutputBf16>
__global__ void __launch_bounds__(256, 2)
attend_dec_quant_kernel(DecAttnBufs bufs, int S, std::uint8_t* __restrict__ q_out, __half* __restrict__ s_out,
                        int s_out_stride, __nv_bfloat16* __restrict__ bf16_out, TileShareGather gather) {
  constexpr int kStages = 3;
  constexpr int kTileBytes = k_attn_tile * k_dec_head_dim;
  __shared__ __align__(128) std::uint8_t kv_smem[kStages * 2 * kTileBytes];
  __shared__ float vs_smem[IsFp8 ? 1 : kStages][IsFp8 ? 1 : k_dec_head_dim];

  const int q_block = blockIdx.x, bh = blockIdx.y;
  const int b = bh / k_dec_heads, h = bh % k_dec_heads;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int q_row0 = q_block * 128 + warp * 16;
  const bool voronoi_q = (gather.owned_counts != nullptr);
  const int m_own = voronoi_q ? gather.owned_counts[b] : 0;
  const int s_q = voronoi_q ? (gather.T * m_own + k_dec_suffix_tokens) : S;
  if (q_block * 128 >= s_q) return;

  const std::int8_t* q_head = bufs.q_i8 + std::size_t(bh) * bufs.s_pad * k_dec_head_dim;
  for (int it = 0; it < 2; ++it) {
    const int idx = tid + it * 256;
    const int r = idx >> 2, c = idx & 3;
    const int g_r = q_block * 128 + r;
    const std::uint32_t dst_off = ptx::to_smem(kv_smem) + ptx::swizzle64(r, c);
    if (g_r < bufs.s_pad)
      ptx::cp_async16(dst_off, q_head + std::size_t(g_r) * k_dec_head_dim + c * 16);
    else
      *reinterpret_cast<uint4*>(kv_smem + ptx::swizzle64(r, c)) = make_uint4(0, 0, 0, 0);
  }
  ptx::cp_commit();
  ptx::cp_wait<0>();
  __syncthreads();

  std::uint32_t qa[2][4];
#pragma unroll
  for (int kc = 0; kc < 2; ++kc) {
    const int r = warp * 16 + (lane & 15), c = kc * 2 + (lane >> 4);
    ptx::ldsm4(qa[kc], ptx::to_smem(kv_smem) + ptx::swizzle64(r, c));
  }
  __syncthreads();

  const float* qsc_head = bufs.q_scale + std::size_t(bh) * bufs.s_pad;
  const int r0_seg = q_row0 + (lane >> 2), r1_seg = r0_seg + 8;
  const float q_sc0 = (r0_seg < s_q ? qsc_head[r0_seg] : 0.f) * k_dec_attn_scale_log2;
  const float q_sc1 = (r1_seg < s_q ? qsc_head[r1_seg] : 0.f) * k_dec_attn_scale_log2;

  const std::int8_t* k_head = bufs.k_i8 + std::size_t(bh) * bufs.s_pad * k_dec_head_dim;
  const std::uint8_t* vt_head = bufs.vt_q + std::size_t(bh) * bufs.s_pad * k_dec_head_dim;
  const float* ksc_head = bufs.k_scale + std::size_t(bh) * bufs.num_tiles;
  const float* vsc_head = bufs.v_scale + std::size_t(bh) * bufs.num_tiles * k_dec_head_dim;

  const std::uint32_t smem_base = ptx::to_smem(kv_smem);
  const int cp_r = tid >> 2, cp_c = tid & 3;
  const std::uint32_t cp_off = ptx::swizzle64(cp_r, cp_c);

  auto load_stage = [&](int tile_idx, int stage) {
    const std::uint32_t k_dst = smem_base + stage * 2 * kTileBytes + cp_off;
    const std::uint32_t v_dst = k_dst + kTileBytes;
    ptx::cp_async16(k_dst, k_head + (std::size_t(tile_idx) * k_attn_tile + cp_r) * k_dec_head_dim + cp_c * 16);
    ptx::cp_async16(v_dst, vt_head + (std::size_t(tile_idx) * k_dec_head_dim + cp_r) * k_attn_tile + cp_c * 16);
    if constexpr (!IsFp8) {
      if (tid < k_dec_head_dim) vs_smem[stage][tid] = vsc_head[std::size_t(tile_idx) * k_dec_head_dim + tid];
    }
    ptx::cp_commit();
  };

  const int n_tiles = bufs.num_tiles, active_tiles = n_tiles;
  auto tile_at = [](int idx) -> int { return idx; };

  if (active_tiles > 0) load_stage(tile_at(0), 0);
  if (active_tiles > 1) load_stage(tile_at(1), 1);
  if (active_tiles > 1)
    ptx::cp_wait<1>();
  else
    ptx::cp_wait<0>();
  __syncthreads();

  float m[2] = {-3e38f, -3e38f};
  float l[2] = {0.f, 0.f};

  std::uint32_t o_h[IsFp8 ? 8 : 1][2] = {};
  float o_f[IsFp8 ? 1 : 8][4] = {};

  const int k_key = lane & 15, k_half = lane >> 4;
  const int vt_r = lane & 7, vt_c = lane >> 3;
  const int col_pair = (lane & 3) * 2;
  const int tail_valid = S - (n_tiles - 1) * k_attn_tile;

  for (int ti = 0; ti < active_tiles; ++ti) {
    const int t = tile_at(ti);
    const int stage = ti % kStages;

    const std::uint32_t k_smem = smem_base + stage * 2 * kTileBytes;
    const std::uint32_t v_smem = k_smem + kTileBytes;

    int is[8][4] = {};
    std::uint32_t kbreg[2][4];
    ptx::ldsm4(kbreg[0], k_smem + ptx::swizzle64(k_key, k_half));
#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
#pragma unroll
      for (int nt2 = 0; nt2 < 4; ++nt2) {
        const int step_idx = kc * 4 + nt2;
        const int cur = step_idx & 1;
        if (step_idx + 1 < 8) {
          const int nkc = (step_idx + 1) >> 2, nnt2 = (step_idx + 1) & 3;
          ptx::ldsm4(kbreg[cur ^ 1], k_smem + ptx::swizzle64(nnt2 * 16 + k_key, nkc * 2 + k_half));
        }
        ptx::mma_s8(is[2 * nt2], qa[kc], kbreg[cur][0], kbreg[cur][2]);
        ptx::mma_s8(is[2 * nt2 + 1], qa[kc], kbreg[cur][1], kbreg[cur][3]);
      }
    }

    const float k_sc = ksc_head[t];
    const float sc0 = q_sc0 * k_sc, sc1 = q_sc1 * k_sc;
    float s[8][4];
    const bool is_last = (t == n_tiles - 1) && (tail_valid < k_attn_tile);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      s[nt][0] = float(is[nt][0]) * sc0;
      s[nt][1] = float(is[nt][1]) * sc0;
      s[nt][2] = float(is[nt][2]) * sc1;
      s[nt][3] = float(is[nt][3]) * sc1;
      if (is_last) {
        const int c0 = nt * 8 + col_pair;
        if (c0 >= tail_valid) s[nt][0] = s[nt][2] = -3e38f;
        if (c0 + 1 >= tail_valid) s[nt][1] = s[nt][3] = -3e38f;
      }
    }

    float top[2] = {-3e38f, -3e38f};
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      top[0] = fmaxf(top[0], fmaxf(s[nt][0], s[nt][1]));
      top[1] = fmaxf(top[1], fmaxf(s[nt][2], s[nt][3]));
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      top[r] = fmaxf(top[r], __shfl_xor_sync(k_all_lanes, top[r], 1));
      top[r] = fmaxf(top[r], __shfl_xor_sync(k_all_lanes, top[r], 2));
    }

    if constexpr (IsFp8) {
      float alpha[2] = {1.f, 1.f};
      const bool up0 = top[0] > m[0] + 0.8f, up1 = top[1] > m[1] + 0.8f;
      if (__any_sync(k_all_lanes, up0 || up1)) {
        if (up0) { alpha[0] = ptx::ex2(m[0] - top[0]); m[0] = top[0]; l[0] *= alpha[0]; }
        if (up1) { alpha[1] = ptx::ex2(m[1] - top[1]); m[1] = top[1]; l[1] *= alpha[1]; }
        const __half2 a0h = __float2half2_rn(alpha[0]);
        const __half2 a1h = __float2half2_rn(alpha[1]);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          __half2* h0 = reinterpret_cast<__half2*>(&o_h[nt][0]);
          __half2* h1 = reinterpret_cast<__half2*>(&o_h[nt][1]);
          *h0 = __hmul2(*h0, a0h);
          *h1 = __hmul2(*h1, a1h);
        }
      }
      float p[8][4];
      float psum0 = 0.f, psum1 = 0.f;
      const float ref0 = -m[0], ref1 = -m[1];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        p[nt][0] = ptx::ex2(s[nt][0] + ref0); p[nt][1] = ptx::ex2(s[nt][1] + ref0);
        p[nt][2] = ptx::ex2(s[nt][2] + ref1); p[nt][3] = ptx::ex2(s[nt][3] + ref1);
        psum0 += p[nt][0] + p[nt][1];
        psum1 += p[nt][2] + p[nt][3];
      }
      l[0] += psum0;
      l[1] += psum1;

      std::uint32_t a[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int n = 4 * kk;
        a[kk][0] = ptx::pack_e4m3(p[n][0], p[n][1], p[n + 1][0], p[n + 1][1]);
        a[kk][1] = ptx::pack_e4m3(p[n][2], p[n][3], p[n + 1][2], p[n + 1][3]);
        a[kk][2] = ptx::pack_e4m3(p[n + 2][0], p[n + 2][1], p[n + 3][0], p[n + 3][1]);
        a[kk][3] = ptx::pack_e4m3(p[n + 2][2], p[n + 2][3], p[n + 3][2], p[n + 3][3]);
      }
      std::uint32_t breg[2][4];
      ptx::ldsm4(breg[0], v_smem + ptx::swizzle64(vt_r, vt_c));
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int cur = nt & 1;
        if (nt + 1 < 8) ptx::ldsm4(breg[cur ^ 1], v_smem + ptx::swizzle64((nt + 1) * 8 + vt_r, vt_c));
        ptx::mma_e4m3_f16(o_h[nt], a[0], breg[cur][0], breg[cur][1]);
        ptx::mma_e4m3_f16(o_h[nt], a[1], breg[cur][2], breg[cur][3]);
      }
    } else {
      constexpr float kU8Shift = 7.99435344f;
      const bool up0 = top[0] > m[0], up1 = top[1] > m[1];
      if (__any_sync(k_all_lanes, up0 || up1)) {
        const float nm0 = up0 ? top[0] : m[0], nm1 = up1 ? top[1] : m[1];
        const float alpha0 = up0 ? ptx::ex2(m[0] - nm0) : 1.f;
        const float alpha1 = up1 ? ptx::ex2(m[1] - nm1) : 1.f;
        m[0] = nm0; m[1] = nm1;
        l[0] *= alpha0; l[1] *= alpha1;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          o_f[nt][0] *= alpha0; o_f[nt][1] *= alpha0;
          o_f[nt][2] *= alpha1; o_f[nt][3] *= alpha1;
        }
      }
      const float ref0 = kU8Shift - m[0], ref1 = kU8Shift - m[1];
      float p[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        p[nt][0] = ptx::ex2(s[nt][0] + ref0);
        p[nt][1] = ptx::ex2(s[nt][1] + ref0);
        p[nt][2] = ptx::ex2(s[nt][2] + ref1);
        p[nt][3] = ptx::ex2(s[nt][3] + ref1);
      }
      std::uint32_t a[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        const int n = 4 * kk;
        a[kk][0] = ptx::pack_u8(p[n][0], p[n][1], p[n + 1][0], p[n + 1][1]);
        a[kk][1] = ptx::pack_u8(p[n][2], p[n][3], p[n + 1][2], p[n + 1][3]);
        a[kk][2] = ptx::pack_u8(p[n + 2][0], p[n + 2][1], p[n + 3][0], p[n + 3][1]);
        a[kk][3] = ptx::pack_u8(p[n + 2][2], p[n + 2][3], p[n + 3][2], p[n + 3][3]);
      }
      unsigned sum0 = 0u, sum1 = 0u;
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        sum0 = __dp4a(a[kk][0], 0x01010101u, __dp4a(a[kk][2], 0x01010101u, sum0));
        sum1 = __dp4a(a[kk][1], 0x01010101u, __dp4a(a[kk][3], 0x01010101u, sum1));
      }
      l[0] += float(sum0);
      l[1] += float(sum1);

      std::uint32_t breg[2][4];
      ptx::ldsm4(breg[0], v_smem + ptx::swizzle64(vt_r, vt_c));
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int cur = nt & 1;
        if (nt + 1 < 8) ptx::ldsm4(breg[cur ^ 1], v_smem + ptx::swizzle64((nt + 1) * 8 + vt_r, vt_c));
        int io[4] = {0, 0, 0, 0};
        ptx::mma_u8s8(io, a[0], breg[cur][0], breg[cur][1]);
        ptx::mma_u8s8(io, a[1], breg[cur][2], breg[cur][3]);
        const float2 vs2 = *reinterpret_cast<const float2*>(&vs_smem[stage][nt * 8 + col_pair]);
        o_f[nt][0] = fmaf(float(io[0]), vs2.x, o_f[nt][0]);
        o_f[nt][1] = fmaf(float(io[1]), vs2.y, o_f[nt][1]);
        o_f[nt][2] = fmaf(float(io[2]), vs2.x, o_f[nt][2]);
        o_f[nt][3] = fmaf(float(io[3]), vs2.y, o_f[nt][3]);
      }
    }
    if (ti + 2 < active_tiles) load_stage(tile_at(ti + 2), (ti + 2) % kStages);
    if (ti + 1 < active_tiles) {
      if (ti + 2 < active_tiles)
        ptx::cp_wait<1>();
      else
        ptx::cp_wait<0>();
      __syncthreads();
    }
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(k_all_lanes, l[r], 1);
    l[r] += __shfl_xor_sync(k_all_lanes, l[r], 2);
  }
  const float out_scale = IsFp8 ? k_fp8_v_scale : 1.f;
  const float inv_l0 = l[0] > 0.f ? (out_scale / l[0]) : 0.f;
  const float inv_l1 = l[1] > 0.f ? (out_scale / l[1]) : 0.f;

  if constexpr (OutputBf16) {
    const int r_segs[2] = {r0_seg, r1_seg};
    const float inv_l[2] = {inv_l0, inv_l1};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (r_segs[half] >= s_q) continue;
      const int g_row = resolve_out_row(r_segs[half], b, S, voronoi_q, m_own, gather);
      __nv_bfloat16* dst = bf16_out + std::size_t(g_row) * k_dec_dim + h * k_dec_head_dim + col_pair;
      const float sc = inv_l[half];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        float2 fv;
        if constexpr (IsFp8) {
          fv = __half22float2(*reinterpret_cast<const __half2*>(&o_h[nt][half]));
        } else {
          fv = {o_f[nt][half * 2], o_f[nt][half * 2 + 1]};
        }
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
        if constexpr (IsFp8) {
          fv = __half22float2(*reinterpret_cast<const __half2*>(&o_h[nt][half]));
        } else {
          fv = {o_f[nt][half * 2], o_f[nt][half * 2 + 1]};
        }
        epi_w[gid * 68 + nt * 8 + col_pair] = fv.x * sc;
        epi_w[gid * 68 + nt * 8 + col_pair + 1] = fv.y * sc;
      }
      __syncwarp();
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = p * 4 + qw;
        const int r_seg = q_row0 + half * 8 + r_loc;
        if (r_seg < s_q) {
          const float4 a4 = *reinterpret_cast<const float4*>(&epi_w[r_loc * 68 + l8 * 8]);
          const float4 b4 = *reinterpret_cast<const float4*>(&epi_w[r_loc * 68 + l8 * 8 + 4]);
          float v[8] = {a4.x, a4.y, a4.z, a4.w, b4.x, b4.y, b4.z, b4.w};
          walsh_hadamard_w4<64>(v, l8);
          __half sh;
          const std::uint32_t packed = pack_int4_group<64>(v, 1.0f, sh);
          const int g_row = resolve_out_row(r_seg, b, S, voronoi_q, m_own, gather);
          *reinterpret_cast<std::uint32_t*>(q_out + std::size_t(g_row) * (k_dec_dim / 2) + h * 32 + l8 * 4) = packed;
          if (l8 == 0) s_out[std::size_t(h) * s_out_stride + g_row] = sh;
        }
      }
      __syncwarp();
    }
  }
}

}

std::size_t dec_attn_workspace_bytes(int B, int S) {
  const int num_tiles = div_up(S, k_attn_tile), s_pad = num_tiles * k_attn_tile;
  const std::size_t bh = std::size_t(B) * k_dec_heads;
  return round_up(bh * s_pad * k_dec_head_dim, std::size_t(128)) * 3 +
         round_up(bh * s_pad * sizeof(float), std::size_t(128)) +
         round_up(bh * num_tiles * sizeof(float), std::size_t(128)) +
         round_up(bh * num_tiles * k_dec_head_dim * sizeof(float), std::size_t(128));
}

namespace {

template <bool OutputBf16>
void launch_dec_attend_impl(const __nv_bfloat16* qkv, const float2* rope, int B, int S, void* workspace,
                            std::uint8_t* q_out, __half* s_out, int s_out_stride, __nv_bfloat16* bf16_out,
                            bool use_fp8, cudaStream_t stream, TileShareGather gather) {
  if (B <= 0 || S <= 0) return;
  const DecAttnBufs bufs = carve_dec_attn(workspace, B, S);
  const int s_q_max = (gather.owned_counts != nullptr) ? (gather.T * gather.max_owned + k_dec_suffix_tokens) : S;
  const dim3 pgrid(unsigned(bufs.num_tiles), unsigned(B * k_dec_heads));
  const dim3 agrid(unsigned(div_up(s_q_max, 128)), unsigned(B * k_dec_heads));
  auto launch = [&]<bool IsFp8>() {
    prepare_qkv_dec_quant_kernel<IsFp8><<<pgrid, 256, 0, stream>>>(qkv, rope, S, bufs, gather);
    CUDA_CHECK(cudaGetLastError());
    attend_dec_quant_kernel<IsFp8, OutputBf16><<<agrid, 256, 0, stream>>>(
        bufs, S, q_out, s_out, s_out_stride, bf16_out, gather);
    CUDA_CHECK(cudaGetLastError());
  };
  if (use_fp8) launch.template operator()<true>();
  else launch.template operator()<false>();
}

}

void launch_dec_attend_quant(const __nv_bfloat16* qkv, const float2* rope, int B, int S, void* workspace,
                             std::uint8_t* q_out, __half* s_out, int s_out_stride, cudaStream_t stream,
                             TileShareGather gather) {
  launch_dec_attend_impl<false>(qkv, rope, B, S, workspace, q_out, s_out, s_out_stride, nullptr,
                                ptx::device_has_fp8(), stream, gather);
}

void launch_dec_attend_bf16(const __nv_bfloat16* qkv, const float2* rope, int B, int S, void* workspace,
                            __nv_bfloat16* out, cudaStream_t stream, bool use_fp8, TileShareGather gather) {
  if (use_fp8 && !ptx::device_has_fp8())
    throw std::runtime_error("TELA_VAE_ATTN_MODE=fp8 requires compute capability 8.9 or later");
  launch_dec_attend_impl<true>(qkv, rope, B, S, workspace, nullptr, nullptr, 0, out, use_fp8, stream, gather);
}

}
