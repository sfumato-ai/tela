#include "kernels/attn/window2d.h"

#include "core/check.h"
#include "kernels/attn/common/ptx.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace h3::attn::window2d {
namespace {

constexpr int k_tile = 64;
constexpr int k_warps = 4;
constexpr int k_threads = k_warps * 32;
constexpr float k_log2_e = 1.4426950408889634f;
constexpr float k_neg_inf_guard = -1e30f;

using namespace h3::attn::ptx;

template <int D>
constexpr int k_row_bytes = D * 2;

template <int D>
constexpr int k_half_bytes = k_tile * k_row_bytes<D>;

template <int D>
constexpr int k_coords_bytes = k_tile * int(sizeof(std::int32_t));

template <int D>
constexpr int k_smem_bytes =
    (D == 128) ? (3 * (k_half_bytes<D> + k_coords_bytes<D>)) : (2 * (2 * k_half_bytes<D> + k_coords_bytes<D>));

template <int D>
__device__ __forceinline__ std::uint32_t swizzle_d(int r, int c) {
  return swizzle_xor8(r, c, k_row_bytes<D>);
}

template <int D, int k_iters>
__device__ __forceinline__ void compute_qk_bf16(std::uint32_t k_smem, const std::uint32_t (&qa)[k_iters][4],
                                                int k_key_in_16, int k_chunk_half, float (&s)[8][4]) {
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
  std::uint32_t b[2][4];
  ldsm4(b[0], k_smem + swizzle_d<D>(k_key_in_16, k_chunk_half));
#pragma unroll
  for (int kc = 0; kc < k_iters; ++kc) {
#pragma unroll
    for (int nt2 = 0; nt2 < 4; ++nt2) {
      const int cur = (kc * 4 + nt2) & 1;
      const int nxt = kc * 4 + nt2 + 1;
      if (nxt < k_iters * 4) {
        const int nkc = nxt >> 2;
        const int nnt2 = nxt & 3;
        ldsm4(b[cur ^ 1], k_smem + swizzle_d<D>(nnt2 * 16 + k_key_in_16, 2 * nkc + k_chunk_half));
      }
      mma_bf16(s[2 * nt2], qa[kc], b[cur][0], b[cur][1]);
      mma_bf16(s[2 * nt2 + 1], qa[kc], b[cur][2], b[cur][3]);
    }
  }
}

template <int D, int k_iters, int o_ntiles>
__device__ __forceinline__ void accumulate_pv_bf16(std::uint32_t v_smem, const float (&s)[8][4], float scale_log2,
                                                   const float (&m)[2], float (&l)[2], int lane,
                                                   std::uint32_t (&pa)[2][4], float (&sum)[2],
                                                   float (&o)[o_ntiles][4]) {
  const int v_key_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int v_chunk_half = lane >> 4;
  const float ref0 = -m[0], ref1 = -m[1];
  std::uint32_t b[2][4];
  ldsm4_t(b[0], v_smem + swizzle_d<D>(v_key_in_16, v_chunk_half));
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
        ldsm4_t(b[bcur ^ 1], v_smem + swizzle_d<D>(16 * nkk + v_key_in_16, 2 * ndp + v_chunk_half));
      }
      if (dp == 0 && kk + 1 < 4) {
        pack_p_chunk<pack_bf16>(s, kk + 1, scale_log2, ref0, ref1, sum, pa[pcur ^ 1]);
      }
      mma_bf16(o[2 * dp], pa[pcur], b[bcur][0], b[bcur][1]);
      mma_bf16(o[2 * dp + 1], pa[pcur], b[bcur][2], b[bcur][3]);
    }
  }
  l[0] += sum[0];
  l[1] += sum[1];
}

template <int o_ntiles>
__device__ __forceinline__ void online_softmax_rescale_masked(const float (&s)[8][4], float scale_log2, float (&m)[2],
                                                              float (&l)[2], float (&o)[o_ntiles][4]) {
  float top[2] = {-INFINITY, -INFINITY};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    top[0] = fmaxf(top[0], fmaxf(s[nt][0], s[nt][1]));
    top[1] = fmaxf(top[1], fmaxf(s[nt][2], s[nt][3]));
  }
  bool up[2];
  float scaled[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2));
    scaled[r] = (top[r] > k_neg_inf_guard) ? (top[r] * scale_log2) : k_neg_inf_guard;
    up[r] = scaled[r] > m[r];
  }
  if (__any_sync(0xffffffffu, up[0] || up[1])) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float alpha = up[r] ? ex2(m[r] - scaled[r]) : 1.0f;
      m[r] = up[r] ? scaled[r] : m[r];
      l[r] *= alpha;
#pragma unroll
      for (int nt = 0; nt < o_ntiles; ++nt) {
        o[nt][2 * r] *= alpha;
        o[nt][2 * r + 1] *= alpha;
      }
    }
  }
}

__device__ __forceinline__ void apply_box_mask(const std::int32_t* coords, int t4, int lo_y0, int hi_y0, int lo_x0,
                                               int hi_x0, int lo_y1, int hi_y1, int lo_x1, int hi_x1,
                                               float (&s)[8][4]) {
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c0 = nt * 8 + 2 * t4;
    const std::int32_t p0 = coords[c0];
    const std::int32_t p1 = coords[c0 + 1];
    const int ky0 = p0 >> 16;
    const int kx0 = p0 & 0xffff;
    const int ky1 = p1 >> 16;
    const int kx1 = p1 & 0xffff;
    if (ky0 < lo_y0 || ky0 >= hi_y0 || kx0 < lo_x0 || kx0 >= hi_x0) s[nt][0] = -INFINITY;
    if (ky1 < lo_y0 || ky1 >= hi_y0 || kx1 < lo_x0 || kx1 >= hi_x0) s[nt][1] = -INFINITY;
    if (ky0 < lo_y1 || ky0 >= hi_y1 || kx0 < lo_x1 || kx0 >= hi_x1) s[nt][2] = -INFINITY;
    if (ky1 < lo_y1 || ky1 >= hi_y1 || kx1 < lo_x1 || kx1 >= hi_x1) s[nt][3] = -INFINITY;
  }
}

// 2 CTAs/SM (8 warps/SM) fits inside 100 KB SMEM on sm_86/sm_89/sm_120 with 255 regs/thread ceiling (0 spills).
template <int D, int QHeadsPerCta, bool Clamp>
__global__ void __launch_bounds__(k_threads, 2) attend_kernel(Args a) {
  static_assert(D == 64 || D == 128);
  static_assert(QHeadsPerCta == 1 || QHeadsPerCta == 4);

  constexpr int k_bh = (QHeadsPerCta == 4) ? 4 : 8;
  constexpr int k_bw = (QHeadsPerCta == 4) ? 4 : 8;
  constexpr int k_chunks = D / 8;
  constexpr int k_iters = D / 16;
  constexpr int k_o_ntiles = D / 8;
  constexpr int k_kv_chunks = k_tile * k_chunks;
  constexpr int k_kv_steps = k_kv_chunks / k_threads;
  static_assert(k_kv_chunks % k_threads == 0);

  extern __shared__ __align__(128) unsigned char smem[];

  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;

  const int tile_x0 = int(blockIdx.x) * k_bw;
  const int tile_y0 = int(blockIdx.y) * k_bh;
  const int q_groups = a.q_heads / QHeadsPerCta;
  const int t_idx = int(blockIdx.z) / q_groups;
  const int q_group = int(blockIdx.z) - t_idx * q_groups;
  const int q_head0 = q_group * QHeadsPerCta;
  const int q_head = q_head0 + ((QHeadsPerCta == 4) ? warp : 0);
  const int kv_head = q_head / (a.q_heads / a.kv_heads);

  const int H = a.height;
  const int W = a.width;
  const std::size_t q_row_stride = std::size_t(a.q_heads) * D;
  const std::size_t kv_row_stride = std::size_t(a.kv_heads) * D;
  const std::size_t q_plane_elems = std::size_t(H) * W * q_row_stride;
  const std::size_t kv_plane_elems = std::size_t(H) * W * kv_row_stride;

  const __nv_bfloat16* q_plane = a.q + std::size_t(t_idx) * q_plane_elems;
  const std::uint32_t smem_base = to_smem(smem);

  {
#pragma unroll
    for (int st = 0; st < k_kv_steps; ++st) {
      const int idx = tid + st * k_threads;
      const int r = idx / k_chunks;
      const int c = idx - r * k_chunks;
      const int rw = r >> 4;
      const int rl = r & 15;
      const int dy = rl >> 2;
      const int dx = rl & 3;
      const int qy = tile_y0 + ((QHeadsPerCta == 4) ? dy : ((rw >> 1) * 4 + dy));
      const int qx = tile_x0 + ((QHeadsPerCta == 4) ? dx : ((rw & 1) * 4 + dx));
      const int qh = q_head0 + ((QHeadsPerCta == 4) ? rw : 0);
      const bool valid = (qy < H) && (qx < W);
      const __nv_bfloat16* src =
          valid ? (q_plane + (std::size_t(qy) * W + qx) * q_row_stride + std::size_t(qh) * D + c * 8) : q_plane;
      cp_async16_z(smem_base + swizzle_d<D>(r, c), src, valid ? 16 : 0);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }

  std::uint32_t qa[k_iters][4];
  {
    const int row_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int half = lane >> 4;
#pragma unroll
    for (int kc = 0; kc < k_iters; ++kc) {
      ldsm4(qa[kc], smem_base + swizzle_d<D>(warp * 16 + row_in_16, 2 * kc + half));
    }
  }
  __syncthreads();

  const int wy_off = (QHeadsPerCta == 4) ? 0 : ((warp >> 1) * 4);
  const int wx_off = (QHeadsPerCta == 4) ? 0 : ((warp & 1) * 4);
  const int qy0 = tile_y0 + wy_off + (gid >> 2);
  const int qx0 = tile_x0 + wx_off + (gid & 3);
  const int qy1 = tile_y0 + wy_off + ((gid + 8) >> 2);
  const int qx1 = tile_x0 + wx_off + ((gid + 8) & 3);

  const int q_y_lo = tile_y0;
  const int q_y_hi = min(H - 1, tile_y0 + k_bh - 1);
  const int q_x_lo = tile_x0;
  const int q_x_hi = min(W - 1, tile_x0 + k_bw - 1);

  float o[k_o_ntiles][4];
#pragma unroll
  for (int nt = 0; nt < k_o_ntiles; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
  float m[2] = {k_neg_inf_guard, k_neg_inf_guard};
  float l[2] = {0.0f, 0.0f};

  const float scale_log2 = a.scale * k_log2_e;
  const int k_key_in_16 = (lane >> 4) * 8 + (lane & 7);
  const int k_chunk_half = (lane >> 3) & 1;

  int p_begin = 0;
  int p_end = 0;
  if (a.num_planes > 0) {
    p_begin = 0;
    p_end = a.num_planes;
  } else {
    const int last = t_idx + a.past_frames;
    p_begin = max(0, last - a.temporal_window + 1);
    p_end = last + 1;
  }

  for (int p = p_begin; p < p_end; ++p) {
    const __nv_bfloat16* k_plane = nullptr;
    const __nv_bfloat16* v_plane = nullptr;
    int raw_wh = 0;
    int raw_ww = 0;
    if (a.num_planes > 0) {
      k_plane = a.planes[p].k;
      v_plane = a.planes[p].v;
      raw_wh = a.planes[p].win_h;
      raw_ww = a.planes[p].win_w;
    } else {
      raw_wh = a.win_h;
      raw_ww = a.win_w;
      if (p < a.past_frames) {
        k_plane = a.k_past + std::size_t(p) * kv_plane_elems;
        v_plane = a.v_past + std::size_t(p) * kv_plane_elems;
      } else {
        const int rel = p - a.past_frames;
        k_plane = a.k + std::size_t(rel) * kv_plane_elems;
        v_plane = a.v + std::size_t(rel) * kv_plane_elems;
      }
    }

    const int wh = Clamp ? min(raw_wh, H) : raw_wh;
    const int ww = Clamp ? min(raw_ww, W) : raw_ww;
    const int half_h = wh >> 1;
    const int half_w = ww >> 1;

    int y_min, y_max, x_min, x_max;
    int lo_y0, hi_y0, lo_x0, hi_x0;
    int lo_y1, hi_y1, lo_x1, hi_x1;
    if constexpr (Clamp) {
      const int max_lo_y = H - wh;
      const int max_lo_x = W - ww;
      y_min = max(0, min(q_y_lo - half_h, max_lo_y));
      y_max = min(H, max(0, min(q_y_hi - half_h, max_lo_y)) + wh);
      x_min = max(0, min(q_x_lo - half_w, max_lo_x));
      x_max = min(W, max(0, min(q_x_hi - half_w, max_lo_x)) + ww);
      lo_y0 = max(0, min(qy0 - half_h, max_lo_y));
      hi_y0 = lo_y0 + wh;
      lo_x0 = max(0, min(qx0 - half_w, max_lo_x));
      hi_x0 = lo_x0 + ww;
      lo_y1 = max(0, min(qy1 - half_h, max_lo_y));
      hi_y1 = lo_y1 + wh;
      lo_x1 = max(0, min(qx1 - half_w, max_lo_x));
      hi_x1 = lo_x1 + ww;
    } else {
      y_min = max(0, q_y_lo - half_h);
      y_max = min(H, q_y_hi - half_h + wh);
      x_min = max(0, q_x_lo - half_w);
      x_max = min(W, q_x_hi - half_w + ww);
      lo_y0 = max(0, qy0 - half_h);
      hi_y0 = min(H, qy0 - half_h + wh);
      lo_x0 = max(0, qx0 - half_w);
      hi_x0 = min(W, qx0 - half_w + ww);
      lo_y1 = max(0, qy1 - half_h);
      hi_y1 = min(H, qy1 - half_h + wh);
      lo_x1 = max(0, qx1 - half_w);
      hi_x1 = min(W, qx1 - half_w + ww);
    }

    const int box_h = y_max - y_min;
    const int box_w = x_max - x_min;
    const int box_keys = box_h * box_w;
    const int n_tiles = (box_keys + k_tile - 1) >> 6;
    if (n_tiles <= 0) continue;

    const __nv_bfloat16* k_h_base = k_plane + std::size_t(kv_head) * D;
    const __nv_bfloat16* v_h_base = v_plane + std::size_t(kv_head) * D;

    auto issue_half = [&](const __nv_bfloat16* h_base, int k0, std::uint32_t slot_addr, std::int32_t* coords_dst) {
#pragma unroll
      for (int st = 0; st < k_kv_steps; ++st) {
        const int idx = tid + st * k_threads;
        const int r = idx / k_chunks;
        const int c = idx - r * k_chunks;
        const int k_lin = k0 + r;
        const bool valid = (k_lin < box_keys);
        int ky = -1;
        int kx = 0;
        const __nv_bfloat16* src = h_base;
        if (valid) {
          const int dy = k_lin / box_w;
          const int dx = k_lin - dy * box_w;
          ky = y_min + dy;
          kx = x_min + dx;
          src = h_base + (std::size_t(ky) * W + kx) * kv_row_stride + c * 8;
        }
        cp_async16_z(slot_addr + swizzle_d<D>(r, c), src, valid ? 16 : 0);
        if (coords_dst != nullptr && c == 0) {
          coords_dst[r] = valid ? ((ky << 16) | kx) : -1;
        }
      }
    };

    if constexpr (D == 64) {
      constexpr int k_stage_bytes = 2 * k_half_bytes<D> + k_coords_bytes<D>;
      auto stage_k = [&](int s) -> std::uint32_t { return smem_base + std::uint32_t(s * k_stage_bytes); };
      auto stage_v = [&](int s) -> std::uint32_t { return stage_k(s) + k_half_bytes<D>; };
      auto stage_coords = [&](int s) -> std::int32_t* {
        return reinterpret_cast<std::int32_t*>(smem + s * k_stage_bytes + 2 * k_half_bytes<D>);
      };

      issue_half(k_h_base, 0, stage_k(0), stage_coords(0));
      issue_half(v_h_base, 0, stage_v(0), nullptr);
      cp_commit();

      int slot = 0;
      for (int t = 0; t < n_tiles; ++t) {
        cp_wait<0>();
        __syncthreads();
        const int next_slot = slot ^ 1;
        if (t + 1 < n_tiles) {
          const int next_k0 = (t + 1) * k_tile;
          issue_half(k_h_base, next_k0, stage_k(next_slot), stage_coords(next_slot));
          issue_half(v_h_base, next_k0, stage_v(next_slot), nullptr);
          cp_commit();
        }

        float s[8][4];
        compute_qk_bf16<D, k_iters>(stage_k(slot), qa, k_key_in_16, k_chunk_half, s);
        apply_box_mask(stage_coords(slot), t4, lo_y0, hi_y0, lo_x0, hi_x0, lo_y1, hi_y1, lo_x1, hi_x1, s);
        online_softmax_rescale_masked<k_o_ntiles>(s, scale_log2, m, l, o);
        std::uint32_t pa[2][4];
        float sum[2] = {0.0f, 0.0f};
        pack_p_chunk<pack_bf16>(s, 0, scale_log2, -m[0], -m[1], sum, pa[0]);
        accumulate_pv_bf16<D, k_iters, k_o_ntiles>(stage_v(slot), s, scale_log2, m, l, lane, pa, sum, o);
        slot = next_slot;
      }
      cp_wait<0>();
      __syncthreads();
    } else {
      constexpr int k_slot_bytes = k_half_bytes<D> + k_coords_bytes<D>;
      auto slot_data = [&](int s) -> std::uint32_t { return smem_base + std::uint32_t(s * k_slot_bytes); };
      auto slot_coords = [&](int s) -> std::int32_t* {
        return reinterpret_cast<std::int32_t*>(smem + s * k_slot_bytes + k_half_bytes<D>);
      };

      issue_half(k_h_base, 0, slot_data(0), slot_coords(0));
      cp_commit();
      issue_half(v_h_base, 0, slot_data(1), nullptr);
      cp_commit();

      int sk = 0, sv = 1, sf = 2;
      for (int t = 0; t < n_tiles; ++t) {
        cp_wait<1>();
        __syncthreads();
        if (t + 1 < n_tiles) issue_half(k_h_base, (t + 1) * k_tile, slot_data(sf), slot_coords(sf));
        cp_commit();

        float s[8][4];
        compute_qk_bf16<D, k_iters>(slot_data(sk), qa, k_key_in_16, k_chunk_half, s);
        apply_box_mask(slot_coords(sk), t4, lo_y0, hi_y0, lo_x0, hi_x0, lo_y1, hi_y1, lo_x1, hi_x1, s);
        online_softmax_rescale_masked<k_o_ntiles>(s, scale_log2, m, l, o);
        std::uint32_t pa[2][4];
        float sum[2] = {0.0f, 0.0f};
        pack_p_chunk<pack_bf16>(s, 0, scale_log2, -m[0], -m[1], sum, pa[0]);

        cp_wait<1>();
        __syncthreads();
        if (t + 1 < n_tiles) issue_half(v_h_base, (t + 1) * k_tile, slot_data(sk), nullptr);
        cp_commit();

        accumulate_pv_bf16<D, k_iters, k_o_ntiles>(slot_data(sv), s, scale_log2, m, l, lane, pa, sum, o);
        const int old_sk = sk, old_sv = sv, old_sf = sf;
        sk = old_sf;
        sv = old_sk;
        sf = old_sv;
      }
      cp_wait<0>();
      __syncthreads();
    }
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }

  __nv_bfloat16* out_plane = a.out + std::size_t(t_idx) * q_plane_elems;
  const int qy_arr[2] = {qy0, qy1};
  const int qx_arr[2] = {qx0, qx1};
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    if (qy_arr[rr] >= H || qx_arr[rr] >= W) continue;
    const float inv = (l[rr] > 0.0f) ? (1.0f / l[rr]) : 0.0f;
    __nv_bfloat16* dst =
        out_plane + (std::size_t(qy_arr[rr]) * W + qx_arr[rr]) * q_row_stride + std::size_t(q_head) * D + 2 * t4;
#pragma unroll
    for (int nt = 0; nt < k_o_ntiles; ++nt) {
      *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) =
          __floats2bfloat162_rn(o[nt][2 * rr] * inv, o[nt][2 * rr + 1] * inv);
    }
  }
}

template <int D, int QHeadsPerCta, bool Clamp>
void launch_attend(const Args& a, cudaStream_t stream) {
  constexpr int k_bytes = k_smem_bytes<D>;
  if constexpr (k_bytes >= 32 * 1024) {
    configure_smem<attend_kernel<D, QHeadsPerCta, Clamp>, true>(k_bytes);
  }
  constexpr int k_bh = (QHeadsPerCta == 4) ? 4 : 8;
  constexpr int k_bw = (QHeadsPerCta == 4) ? 4 : 8;
  const int gx = (a.width + k_bw - 1) / k_bw;
  const int gy = (a.height + k_bh - 1) / k_bh;
  const int gz = a.t_q * (a.q_heads / QHeadsPerCta);
  const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(gz));
  attend_kernel<D, QHeadsPerCta, Clamp><<<grid, k_threads, k_bytes, stream>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

template <int D, int QHeadsPerCta>
void dispatch_clamp(const Args& a, cudaStream_t stream) {
  if (a.clamp) launch_attend<D, QHeadsPerCta, true>(a, stream);
  else launch_attend<D, QHeadsPerCta, false>(a, stream);
}

}

void attend(const Args& args, cudaStream_t stream) {
  H3_CHECK(args.q != nullptr && args.out != nullptr, "window2d::attend: null q or out pointer");
  H3_CHECK(args.t_q > 0 && args.height > 0 && args.width > 0, "window2d::attend: non-positive t_q/height/width");
  H3_CHECK(args.height <= 32767 && args.width <= 32767, "window2d::attend: spatial dims exceed 32767");
  H3_CHECK(args.q_heads > 0 && args.kv_heads > 0 && (args.q_heads % args.kv_heads) == 0,
           "window2d::attend: invalid q_heads/kv_heads");
  H3_CHECK(args.head_dim == 64 || args.head_dim == 128,
           "window2d::attend: unsupported head_dim " + std::to_string(args.head_dim));
  H3_CHECK(kernels::is_aligned16(args.q) && kernels::is_aligned16(args.out),
           "window2d::attend: q and out must be 16-byte aligned");

  Args norm = args;
  if (norm.scale <= 0.0f) norm.scale = 1.0f / std::sqrt(float(norm.head_dim));

  if (norm.num_planes > 0) {
    H3_CHECK(norm.t_q == 1 && norm.num_planes <= k_max_planes,
             "window2d::attend: explicit plane mode requires t_q == 1 and num_planes <= k_max_planes");
    for (int i = 0; i < norm.num_planes; ++i) {
      H3_CHECK(norm.planes[i].k != nullptr && norm.planes[i].v != nullptr, "window2d::attend: null plane k/v");
      H3_CHECK(kernels::is_aligned16(norm.planes[i].k) && kernels::is_aligned16(norm.planes[i].v),
               "window2d::attend: plane k/v must be 16-byte aligned");
      H3_CHECK(norm.planes[i].win_h > 0 && norm.planes[i].win_w > 0, "window2d::attend: non-positive plane window");
    }
  } else {
    H3_CHECK(norm.k != nullptr && norm.v != nullptr, "window2d::attend: null k or v");
    H3_CHECK(kernels::is_aligned16(norm.k) && kernels::is_aligned16(norm.v),
             "window2d::attend: k and v must be 16-byte aligned");
    H3_CHECK(norm.past_frames >= 0, "window2d::attend: negative past_frames");
    if (norm.past_frames > 0) {
      H3_CHECK(norm.k_past != nullptr && norm.v_past != nullptr, "window2d::attend: null k_past/v_past");
      H3_CHECK(kernels::is_aligned16(norm.k_past) && kernels::is_aligned16(norm.v_past),
               "window2d::attend: k_past/v_past must be 16-byte aligned");
    }
    H3_CHECK(norm.win_h > 0 && norm.win_w > 0, "window2d::attend: non-positive window");
    if (norm.temporal_window <= 0) norm.temporal_window = norm.past_frames + norm.t_q;
  }

  const int gqa_ratio = norm.q_heads / norm.kv_heads;
  if (norm.head_dim == 64) {
    if (gqa_ratio >= 4 && (gqa_ratio % 4) == 0) dispatch_clamp<64, 4>(norm, stream);
    else dispatch_clamp<64, 1>(norm, stream);
  } else {
    dispatch_clamp<128, 1>(norm, stream);
  }
}

}
