#include "kernels/attn/common/fp4_ptx.cuh"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::attn {
namespace {

using namespace h3::attn::ptx;
using namespace h3::attn::fp4;

constexpr int k_prep_warps = 8;
constexpr int k_prep_threads = k_prep_warps * 32;
constexpr int k_rows_per_warp = tile / k_prep_warps;
constexpr int k_vt8_stride = tile / 4 + 1;
constexpr int k_vt4_stride = (tile / 8) + 1;
constexpr int k_sample_target = 31;
constexpr float k_fp8_v_max = 0.98f;
constexpr float k_pv_tau = -11.0f;

template <Fp4PvMode PvMode>
struct Fp4Traits;

template <>
struct Fp4Traits<Fp4PvMode::fp8> {
  static constexpr int k_bytes = tile * k_row_bytes;
  static constexpr int v_bytes = tile * head_dim;
  static constexpr int ks_bytes = 2 * tile * 4;
  static constexpr int vs_bytes = 0;
  static constexpr bool has_f16_buf = true;
  static constexpr bool has_v_sf = false;
  static constexpr int f16_flush_tiles = 4;
  static constexpr float shift = 8.0f;

  __device__ __forceinline__ static int map_slot(int key) { return slot_of(key); }
  __device__ __forceinline__ static int unmap_slot(int slot) { return key_of(slot); }
  __device__ __forceinline__ static std::uint32_t v_dst(int tid) { return swizzle64(tid >> 2, tid & 3); }
};

template <>
struct Fp4Traits<Fp4PvMode::fp4> {
  static constexpr int k_bytes = tile * k_row_bytes;
  static constexpr int v_bytes = head_dim * k_vt_row_bytes;
  static constexpr int ks_bytes = 2 * tile * 4;
  static constexpr int vs_bytes = head_dim * 4;
  static constexpr bool has_f16_buf = false;
  static constexpr bool has_v_sf = true;
  static constexpr float shift = 10.0f;

  __device__ __forceinline__ static int map_slot(int key) { return slot_fp4(key); }
  __device__ __forceinline__ static int unmap_slot(int slot) { return slot_fp4(slot); }
  __device__ __forceinline__ static std::uint32_t v_dst(int tid) { return swizzle32(tid >> 1, tid & 1); }
};

template <Fp4PvMode PvMode, int Stages>
struct Fp4Smem {
  using T = Fp4Traits<PvMode>;
  static constexpr int stage = T::k_bytes + T::v_bytes;
  static constexpr int scales = Stages * stage;
  static constexpr int per_stage = T::ks_bytes + T::vs_bytes;
  static constexpr int kv_bytes = scales + Stages * per_stage;
};

template <Fp4PvMode PvMode, int Warps, int Stages>
constexpr int fp4_smem_bytes =
    Fp4Smem<PvMode, Stages>::kv_bytes > (Warps * 16 * (k_row_bytes + 12) + 128)
        ? Fp4Smem<PvMode, Stages>::kv_bytes
        : (Warps * 16 * (k_row_bytes + 12) + 128);

template <Fp4PvMode PvMode, int Warps, int Stages>
constexpr int fp4_min_ctas =
    (2 * (fp4_smem_bytes<PvMode, Warps, Stages> + 1024) <= 100 * 1024 && 2 * Warps <= 8) ? 2 : 1;

__device__ __forceinline__ void load_v_row(const Source& src, int e, int h, int lane, float (&v)[4]) {
  unpack_bf16x4(*reinterpret_cast<const uint2*>(src.v + e * src.row_stride + h * src.head_stride + 4 * lane), v);
}

__global__ void __launch_bounds__(k_prep_threads, 4)
    sum_kv_fp4_kernel(const Source src, const std::int32_t* order, int rows, int tiles, int k_stride,
                      DenseOperands ops, float* v_sum_tiles) {
  const int h = blockIdx.x, t = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool do_k = (src.input != Input::centred) && (k_stride <= 1 || (t % k_stride == 0));
  __shared__ float part_k[k_prep_warps][head_dim];
  __shared__ float part_v[k_prep_warps][head_dim];
  __shared__ float peak_v[k_prep_warps][head_dim];
  float k_acc[4] = {0.f, 0.f, 0.f, 0.f};
  float v_acc[4] = {0.f, 0.f, 0.f, 0.f};
  float v_top[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < k_rows_per_warp; ++i) {
    const int r = t * tile + warp * k_rows_per_warp + i;
    if (r < rows) {
      const int e = order[std::size_t(h) * rows + r];
      if (do_k) {
        float x[4];
        load_head_row(src.k, src.k_norm, src, e, h, lane, x);
#pragma unroll
        for (int c = 0; c < 4; ++c) k_acc[c] += x[c];
      }
      float v[4];
      load_v_row(src, e, h, lane, v);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        v_acc[c] += v[c];
        v_top[c] = fmaxf(v_top[c], fabsf(v[c]));
      }
    }
  }
  if (do_k) {
#pragma unroll
    for (int c = 0; c < 4; ++c) part_k[warp][4 * lane + c] = k_acc[c];
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    part_v[warp][4 * lane + c] = v_acc[c];
    peak_v[warp][4 * lane + c] = v_top[c];
  }
  __syncthreads();
  if (threadIdx.x < head_dim) {
    const std::size_t idx = (std::size_t(h) * tiles + t) * head_dim + threadIdx.x;
    if (do_k) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < k_prep_warps; ++w) sum += part_k[w][threadIdx.x];
      ops.k_sum[idx] = sum;
    }
    float vsum = 0.f, vmost = 0.f;
#pragma unroll
    for (int w = 0; w < k_prep_warps; ++w) {
      vsum += part_v[w][threadIdx.x];
      vmost = fmaxf(vmost, peak_v[w][threadIdx.x]);
    }
    if (v_sum_tiles) v_sum_tiles[idx] = vsum;
    ops.v_peak[idx] = vmost;
  }
}

template <Fp4PvMode PvMode>
__global__ void __launch_bounds__(head_dim)
    reduce_kv_fp4_kernel(int rows, int tiles, int k_stride, bool is_centred, DenseOperands ops,
                         const float* v_sum_tiles) {
  const int h = blockIdx.x, d = threadIdx.x;
  float ksum = 0.f;
  int sampled_rows = 0;
  if (!is_centred) {
    const int step = k_stride > 1 ? k_stride : 1;
    for (int t = 0; t < tiles; t += step) {
      ksum += ops.k_sum[(std::size_t(h) * tiles + t) * head_dim + d];
      sampled_rows += min(tile, rows - t * tile);
    }
  }
  float vmost = 0.f, vsum = 0.f;
  for (int t = 0; t < tiles; ++t) {
    const std::size_t idx = (std::size_t(h) * tiles + t) * head_dim + d;
    vmost = fmaxf(vmost, ops.v_peak[idx]);
    if constexpr (PvMode == Fp4PvMode::fp4) vsum += v_sum_tiles[idx];
  }
  ops.k_mean[h * head_dim + d] = (is_centred || sampled_rows == 0) ? 0.f : ksum / float(sampled_rows);
  if constexpr (PvMode == Fp4PvMode::fp4) {
    ops.v_mean[h * head_dim + d] = rows > 0 ? vsum / float(rows) : 0.f;
    ops.v_scale[h * head_dim + d] = vmost > 0.f ? fmaxf((vmost * 2.0f) / k_s2_denom, 1e-12f) : 1.f;
  } else {
    ops.v_scale[h * head_dim + d] = vmost > 0.f ? vmost / k_fp8_v_max : 1.f;
  }
}

template <Fp4PvMode PvMode>
__global__ void __launch_bounds__(k_prep_threads)
    quantize_kv_fp4_kernel(const Source src, const std::int32_t* order, int rows, int tiles, DenseOperands ops) {
  using T = Fp4Traits<PvMode>;
  __shared__ __align__(16) union {
    float kf[tile * head_dim];
    __nv_bfloat16 sv[tile * head_dim];
    std::uint32_t vt8[head_dim * k_vt8_stride];
    std::uint32_t vt4[head_dim * k_vt4_stride];
  } smem;
  __shared__ float warp_max[k_prep_warps];

  const int h = blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float4 mean = *reinterpret_cast<const float4*>(ops.k_mean + h * head_dim + 4 * lane);

  float wmax = 0.f;
  for (int i = 0; i < k_rows_per_warp; ++i) {
    const int key = warp * k_rows_per_warp + i, r = t * tile + key;
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    if (r < rows) {
      const int e = order[std::size_t(h) * rows + r];
      load_head_row(src.k, src.k_norm, src, e, h, lane, x);
      x[0] -= mean.x, x[1] -= mean.y, x[2] -= mean.z, x[3] -= mean.w;
      rotate(x, lane);
    }
    *reinterpret_cast<float4*>(smem.kf + key * head_dim + 4 * lane) = make_float4(x[0], x[1], x[2], x[3]);
    wmax = fmaxf(wmax, fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
  if (lane == 0) warp_max[warp] = wmax;
  __syncthreads();

  float tile_max = 0.f;
#pragma unroll
  for (int w = 0; w < k_prep_warps; ++w) tile_max = fmaxf(tile_max, warp_max[w]);
  const float k_s2 = tile_max > 0.f ? fmaxf(tile_max / k_s2_denom, 1e-12f) : 0.f;
  if (tid == 0) ops.k_tile_s2[std::size_t(h) * tiles + t] = k_s2;

  auto* k_dst_tile = reinterpret_cast<std::uint8_t*>(ops.k) + (std::size_t(h) * tiles + t) * (tile * head_dim);
  auto* ks_dst_tile = reinterpret_cast<std::uint32_t*>(ops.k_scale) + (std::size_t(h) * tiles + t) * (2 * tile);
  for (int i = 0; i < k_rows_per_warp; ++i) {
    const int key = warp * k_rows_per_warp + i, r = t * tile + key;
    const int slot = T::map_slot(key);
    const float4 xf = *reinterpret_cast<const float4*>(smem.kf + key * head_dim + 4 * lane);
    const float x[4] = {xf.x, xf.y, xf.z, xf.w};
    std::uint32_t sf0 = 0u, sf1 = 0u;
    const std::uint16_t q4 = (r < rows) ? quantize_row_128(x, k_s2, sf0, sf1) : 0u;
    store_row_64(k_dst_tile + slot * k_row_bytes, q4, lane);
    if (lane == 0) {
      ks_dst_tile[slot] = (r < rows) ? sf0 : 0u;
      ks_dst_tile[tile + slot] = (r < rows) ? sf1 : 0u;
    }
  }
  __syncthreads();

  for (int i = 0; i < k_rows_per_warp; ++i) {
    const int key = warp * k_rows_per_warp + i, r = t * tile + key;
    uint2 vraw = make_uint2(0u, 0u);
    if (r < rows) {
      const int e = order[std::size_t(h) * rows + r];
      vraw = *reinterpret_cast<const uint2*>(src.v + e * src.row_stride + h * src.head_stride + 4 * lane);
    }
    *reinterpret_cast<uint2*>(smem.sv + key * head_dim + 4 * lane) = vraw;
  }
  __syncthreads();

  if constexpr (PvMode == Fp4PvMode::fp8) {
    std::uint32_t vq[tile / 4];
    if (tid < head_dim) {
      const float inv_s = 1.f / ops.v_scale[h * head_dim + tid];
#pragma unroll
      for (int g = 0; g < tile / 4; ++g) {
        const float v0 = __bfloat162float(smem.sv[(g * 4 + 0) * head_dim + tid]) * inv_s;
        const float v1 = __bfloat162float(smem.sv[(g * 4 + 1) * head_dim + tid]) * inv_s;
        const float v2 = __bfloat162float(smem.sv[(g * 4 + 2) * head_dim + tid]) * inv_s;
        const float v3 = __bfloat162float(smem.sv[(g * 4 + 3) * head_dim + tid]) * inv_s;
        vq[g] = pack_e4m3(v0, v1, v2, v3);
      }
    }
    __syncthreads();
    if (tid < head_dim) {
#pragma unroll
      for (int g = 0; g < tile / 4; ++g) smem.vt8[tid * k_vt8_stride + g] = vq[g];
    }
    __syncthreads();
    auto* v_dst = static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + t) * (head_dim * tile);
    const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
      const int ch = rep * 64 + c_sub;
      const std::uint32_t* p = smem.vt8 + ch * k_vt8_stride + q4 * 4;
      *reinterpret_cast<uint4*>(v_dst + ch * tile + q4 * 16) = make_uint4(p[0], p[1], p[2], p[3]);
    }
  } else {
    const int len = min(tile, rows - t * tile);
    std::uint32_t vq[8];
    if (tid < head_dim) {
      const float vm = ops.v_mean[h * head_dim + tid];
      const float vs2 = ops.v_scale[h * head_dim + tid];
      const float inv_vs2 = vs2 > 0.f ? (1.f / (k_e2m1_max * vs2)) : 0.f;
      std::uint32_t sf_pack = 0u;
#pragma unroll
      for (int blk = 0; blk < 4; ++blk) {
        float vf[16];
        float bmax = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int k_idx = blk * 16 + j;
          const float val = k_idx < len ? (__bfloat162float(smem.sv[k_idx * head_dim + tid]) - vm) : 0.f;
          vf[j] = val;
          bmax = fmaxf(bmax, fabsf(val));
        }
        const std::uint8_t sf = encode_ue4m3(bmax * inv_vs2);
        const float eff = decode_ue4m3(sf) * vs2;
        const float inv = eff > 0.f ? (1.f / eff) : 0.f;
        vq[2 * blk] = pack_e2m1x8(vf[0] * inv, vf[1] * inv, vf[2] * inv, vf[3] * inv, vf[4] * inv, vf[5] * inv,
                                  vf[6] * inv, vf[7] * inv);
        vq[2 * blk + 1] = pack_e2m1x8(vf[8] * inv, vf[9] * inv, vf[10] * inv, vf[11] * inv, vf[12] * inv,
                                      vf[13] * inv, vf[14] * inv, vf[15] * inv);
        sf_pack |= std::uint32_t(sf) << (blk * 8);
      }
      ops.v_sf[(std::size_t(h) * tiles + t) * head_dim + tid] = sf_pack;
    }
    __syncthreads();
    if (tid < head_dim) {
#pragma unroll
      for (int g = 0; g < 8; ++g) smem.vt4[tid * k_vt4_stride + g] = vq[g];
    }
    __syncthreads();
    auto* v_dst = static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + t) * (head_dim * k_vt_row_bytes);
    const int ch = tid >> 1, half = tid & 1;
    const std::uint32_t* p = smem.vt4 + ch * k_vt4_stride + half * 4;
    *reinterpret_cast<uint4*>(v_dst + ch * k_vt_row_bytes + half * 16) = make_uint4(p[0], p[1], p[2], p[3]);
  }
}

struct Fp4Params {
  Source src;
  const std::int32_t* order;
  DenseOperands ops;
  int rows, tiles, heads;
  __nv_bfloat16* out;
  float pv_tau;
};

__device__ __forceinline__ void scores_nvfp4(std::uint32_t kt, const std::uint32_t* ks0, const std::uint32_t* ks1,
                                             const std::uint32_t (&qa)[2][4], const std::uint32_t (&sfa)[2], int lane,
                                             float (&t)[8][4]) {
  const int sfb_l = sf_b_row(lane);
  const std::uint32_t k_off0 = swizzle64((lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  std::uint32_t kb0[4], kb1[4];
  ldsm4(kb0, kt + k_off0);
  ldsm4(kb1, kt + (k_off0 ^ 32u));
#pragma unroll
  for (int ni2 = 0; ni2 < 4; ++ni2) {
    const int n0 = 2 * ni2, n1 = n0 + 1;
    t[n0][0] = t[n0][1] = t[n0][2] = t[n0][3] = 0.f;
    t[n1][0] = t[n1][1] = t[n1][2] = t[n1][3] = 0.f;
    const std::uint32_t sfb0_0 = ks0[ni2 * 16 + sfb_l];
    const std::uint32_t sfb1_0 = ks0[ni2 * 16 + 8 + sfb_l];
    const std::uint32_t sfb0_1 = ks1[ni2 * 16 + sfb_l];
    const std::uint32_t sfb1_1 = ks1[ni2 * 16 + 8 + sfb_l];
    mma_nvfp4(t[n0], qa[0], kb0[0], kb0[1], sfa[0], sfb0_0);
    mma_nvfp4(t[n1], qa[0], kb0[2], kb0[3], sfa[0], sfb1_0);
    mma_nvfp4(t[n0], qa[1], kb1[0], kb1[1], sfa[1], sfb0_1);
    mma_nvfp4(t[n1], qa[1], kb1[2], kb1[3], sfa[1], sfb1_1);
    if (ni2 + 1 < 4) {
      const std::uint32_t nxt = k_off0 + std::uint32_t((ni2 + 1) * 16 * k_row_bytes);
      ldsm4(kb0, kt + nxt);
      ldsm4(kb1, kt + (nxt ^ 32u));
    }
  }
}

__device__ __forceinline__ void accumulate_pv_fp8(const float (&p)[8][4], std::uint32_t v, int lane,
                                                  std::uint32_t (&o16)[16][2]) {
  std::uint32_t a[2][4];
#pragma unroll
  for (int kk = 0; kk < 2; ++kk) {
    const int n = 4 * kk;
    a[kk][0] = pack_e4m3(p[n][0], p[n][1], p[n + 1][0], p[n + 1][1]);
    a[kk][1] = pack_e4m3(p[n][2], p[n][3], p[n + 1][2], p[n + 1][3]);
    a[kk][2] = pack_e4m3(p[n + 2][0], p[n + 2][1], p[n + 3][0], p[n + 3][1]);
    a[kk][3] = pack_e4m3(p[n + 2][2], p[n + 2][3], p[n + 3][2], p[n + 3][3]);
  }
  std::uint32_t b[2][4];
  ldsm4(b[0], v + swizzle64(lane & 7, lane >> 3));
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int cur = nt & 1;
    if (nt + 1 < 16) ldsm4(b[cur ^ 1], v + swizzle64((nt + 1) * 8 + (lane & 7), lane >> 3));
    mma_e4m3_f16(o16[nt], a[0], b[cur][0], b[cur][1]);
    mma_e4m3_f16(o16[nt], a[1], b[cur][2], b[cur][3]);
  }
}

__device__ __forceinline__ void softmax_and_pv_fp4(const float (&t)[8][4], const float (&q_eff)[2], unsigned live_q,
                                                   float pv_tau, std::uint32_t v, const std::uint32_t* vsf, int lane,
                                                   float (&m)[2], float (&l)[2], float (&o)[16][4]) {
  const int t4 = lane & 3;
  float b0_lo = fmaxf(fmaxf(fmaxf(t[0][0], t[0][1]), fmaxf(t[1][0], t[1][1])),
                      fmaxf(fmaxf(t[2][0], t[2][1]), fmaxf(t[3][0], t[3][1])));
  float b0_hi = fmaxf(fmaxf(fmaxf(t[4][0], t[4][1]), fmaxf(t[5][0], t[5][1])),
                      fmaxf(fmaxf(t[6][0], t[6][1]), fmaxf(t[7][0], t[7][1])));
  float b1_lo = fmaxf(fmaxf(fmaxf(t[0][2], t[0][3]), fmaxf(t[1][2], t[1][3])),
                      fmaxf(fmaxf(t[2][2], t[2][3]), fmaxf(t[3][2], t[3][3])));
  float b1_hi = fmaxf(fmaxf(fmaxf(t[4][2], t[4][3]), fmaxf(t[5][2], t[5][3])),
                      fmaxf(fmaxf(t[6][2], t[6][3]), fmaxf(t[7][2], t[7][3])));
  b0_lo = fmaxf(b0_lo, __shfl_xor_sync(0xffffffffu, b0_lo, 1));
  b0_hi = fmaxf(b0_hi, __shfl_xor_sync(0xffffffffu, b0_hi, 1));
  b1_lo = fmaxf(b1_lo, __shfl_xor_sync(0xffffffffu, b1_lo, 1));
  b1_hi = fmaxf(b1_hi, __shfl_xor_sync(0xffffffffu, b1_hi, 1));

  float top[2] = {fmaxf(b0_lo, b0_hi), fmaxf(b1_lo, b1_hi)};
  bool up[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * q_eff[r];
    up[r] = ((live_q >> r) & 1u) && top[r] > m[r];
  }
  if (!__any_sync(0xffffffffu, ((live_q & 1u) && top[0] > m[0] + pv_tau) ||
                                   ((live_q & 2u) && top[1] > m[1] + pv_tau)))
    return;

  if (__any_sync(0xffffffffu, up[0] || up[1])) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float alpha = up[r] ? ex2(m[r] - top[r]) : 1.f;
      m[r] = up[r] ? top[r] : m[r];
      l[r] *= alpha;
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) o[nt][2 * r] *= alpha, o[nt][2 * r + 1] *= alpha;
    }
  }

  const std::uint32_t v_off0 = swizzle32((lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  std::uint32_t vb[2][4];
  ldsm4(vb[0], v + v_off0);

  const float ref0 = Fp4Traits<Fp4PvMode::fp4>::shift - m[0];
  const float ref1 = Fp4Traits<Fp4PvMode::fp4>::shift - m[1];
  const std::uint8_t sf0_lo = encode_ue4m3(ex2(fmaf(b0_lo, q_eff[0], ref0)) * (1.f / k_e2m1_max));
  const std::uint8_t sf0_hi = encode_ue4m3(ex2(fmaf(b0_hi, q_eff[0], ref0)) * (1.f / k_e2m1_max));
  const std::uint8_t sf1_lo = encode_ue4m3(ex2(fmaf(b1_lo, q_eff[1], ref1)) * (1.f / k_e2m1_max));
  const std::uint8_t sf1_hi = encode_ue4m3(ex2(fmaf(b1_hi, q_eff[1], ref1)) * (1.f / k_e2m1_max));

  const float inv0_lo = sf0_lo ? rcp_approx(decode_ue4m3(sf0_lo)) : 0.f;
  const float inv0_hi = sf0_hi ? rcp_approx(decode_ue4m3(sf0_hi)) : 0.f;
  const float inv1_lo = sf1_lo ? rcp_approx(decode_ue4m3(sf1_lo)) : 0.f;
  const float inv1_hi = sf1_hi ? rcp_approx(decode_ue4m3(sf1_hi)) : 0.f;

  auto exp_pack8 = [&](int n0, int e_off, float qe, float ref, float inv, float& sum_acc) -> std::uint32_t {
    const float p0 = ex2(fmaf(t[n0 + 0][e_off + 0], qe, ref));
    const float p1 = ex2(fmaf(t[n0 + 0][e_off + 1], qe, ref));
    const float p2 = ex2(fmaf(t[n0 + 1][e_off + 0], qe, ref));
    const float p3 = ex2(fmaf(t[n0 + 1][e_off + 1], qe, ref));
    const float p4 = ex2(fmaf(t[n0 + 2][e_off + 0], qe, ref));
    const float p5 = ex2(fmaf(t[n0 + 2][e_off + 1], qe, ref));
    const float p6 = ex2(fmaf(t[n0 + 3][e_off + 0], qe, ref));
    const float p7 = ex2(fmaf(t[n0 + 3][e_off + 1], qe, ref));
    sum_acc += (p0 + p1) + (p2 + p3) + (p4 + p5) + (p6 + p7);
    return pack_e2m1x8(p0 * inv, p1 * inv, p2 * inv, p3 * inv, p4 * inv, p5 * inv, p6 * inv, p7 * inv);
  };

  float sum0 = 0.f, sum1 = 0.f;
  std::uint32_t a[4];
  a[0] = exp_pack8(0, 0, q_eff[0], ref0, inv0_lo, sum0);
  a[1] = exp_pack8(0, 2, q_eff[1], ref1, inv1_lo, sum1);
  a[2] = exp_pack8(4, 0, q_eff[0], ref0, inv0_hi, sum0);
  a[3] = exp_pack8(4, 2, q_eff[1], ref1, inv1_hi, sum1);
  l[0] += sum0;
  l[1] += sum1;

  const std::uint32_t my_lo = (t4 & 1) ? std::uint32_t(sf1_lo) : std::uint32_t(sf0_lo);
  const std::uint32_t my_hi = (t4 & 1) ? std::uint32_t(sf1_hi) : std::uint32_t(sf0_hi);
  const std::uint32_t ot_lo = __shfl_xor_sync(0xffffffffu, my_lo, 2);
  const std::uint32_t ot_hi = __shfl_xor_sync(0xffffffffu, my_hi, 2);
  const std::uint32_t b0 = (t4 & 2) ? ot_lo : my_lo;
  const std::uint32_t b1 = (t4 & 2) ? my_lo : ot_lo;
  const std::uint32_t b2 = (t4 & 2) ? ot_hi : my_hi;
  const std::uint32_t b3 = (t4 & 2) ? my_hi : ot_hi;
  const std::uint32_t sfa_p = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

  const int sfb_l = sf_b_row(lane);
#pragma unroll
  for (int ni2 = 0; ni2 < 8; ++ni2) {
    const int cur = ni2 & 1;
    if (ni2 + 1 < 8) ldsm4(vb[cur ^ 1], v + v_off0 + std::uint32_t((ni2 + 1) * 16 * k_vt_row_bytes));
    const std::uint32_t sfb0 = vsf[ni2 * 16 + sfb_l];
    const std::uint32_t sfb1 = vsf[ni2 * 16 + 8 + sfb_l];
    mma_nvfp4(o[2 * ni2], a, vb[cur][0], vb[cur][1], sfa_p, sfb0);
    mma_nvfp4(o[2 * ni2 + 1], a, vb[cur][2], vb[cur][3], sfa_p, sfb1);
  }
}

template <Fp4PvMode PvMode, int Warps, int Stages>
__global__ void __launch_bounds__(Warps * 32, (fp4_min_ctas<PvMode, Warps, Stages>))
    attend_dense_fp4_kernel(const Fp4Params p) {
  using T = Fp4Traits<PvMode>;
  using S = Fp4Smem<PvMode, Stages>;
  constexpr int threads = Warps * 32, block_rows = Warps * 16;
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  const int h = blockIdx.y, row0 = blockIdx.x * block_rows + warp * 16;
  const std::uint32_t base = to_smem(smem);

  std::uint32_t qa[2][4];
  std::uint32_t sfa[2];
  float qs[2];
  bool any_query = false;
  {
    unsigned char* q_all = smem;
    unsigned char* q_warp = q_all + warp * 16 * k_row_bytes;
    auto* q_sf_all = reinterpret_cast<std::uint32_t*>(smem + block_rows * k_row_bytes);
    auto* q_sf0 = q_sf_all + warp * 32;
    auto* q_sf1 = q_sf0 + 16;
    auto* q_s2 = reinterpret_cast<float*>(q_sf_all + block_rows * 2) + warp * 16;
    if (p.ops.q) {
      for (int i = 0; i < 16; ++i) {
        const int r = row0 + i;
        std::uint32_t word = 0u;
        std::uint32_t sf0 = 0u, sf1 = 0u;
        float qs_i = -1.f;
        if (r < p.rows) {
          qs_i = p.ops.q_scale[std::size_t(h) * p.rows + r];
          if (qs_i >= 0.f) {
            any_query = true;
            if ((lane & 1) == 0) {
              word = *reinterpret_cast<const std::uint32_t*>(
                  reinterpret_cast<const std::uint8_t*>(p.ops.q) + (std::size_t(h) * p.rows + r) * head_dim + 2 * lane);
            }
            if (lane == 0) {
              const uint2 sf2 = *reinterpret_cast<const uint2*>(
                  reinterpret_cast<const std::uint8_t*>(p.ops.q) + (std::size_t(h) * p.rows + r) * head_dim +
                  k_row_bytes);
              sf0 = sf2.x;
              sf1 = sf2.y;
            }
          }
        }
        if ((lane & 1) == 0) {
          *reinterpret_cast<std::uint32_t*>(q_warp + swizzle64(i, lane >> 3) + 4 * ((lane >> 1) & 3)) = word;
        }
        if (lane == 0) {
          q_sf0[i] = sf0;
          q_sf1[i] = sf1;
          q_s2[i] = qs_i;
        }
      }
    } else {
      for (int i = 0; i < 16; ++i) {
        const int r = row0 + i, e = r < p.rows ? p.order[std::size_t(h) * p.rows + r] : -1;
        float x[4] = {0.f, 0.f, 0.f, 0.f};
        const bool live = e >= 0 && e < p.src.queries;
        if (live) {
          any_query = true;
          load_head_row(p.src.q, p.src.q_norm, p.src, e, h, lane, x);
          rotate(x, lane);
        }
        const float amax = warp_absmax4(x);
        const float s2 = amax > 0.f ? fmaxf(amax / k_s2_denom, 1e-12f) : 0.f;
        std::uint32_t sf0 = 0u, sf1 = 0u;
        const std::uint16_t q4 = live ? quantize_row_128(x, s2, sf0, sf1) : 0u;
        const std::uint32_t hi = __shfl_xor_sync(0xffffffffu, std::uint32_t(q4), 1);
        if ((lane & 1) == 0) {
          *reinterpret_cast<std::uint32_t*>(q_warp + swizzle64(i, lane >> 3) + 4 * ((lane >> 1) & 3)) =
              std::uint32_t(q4) | (hi << 16);
        }
        if (lane == 0) {
          q_sf0[i] = live ? sf0 : 0u;
          q_sf1[i] = live ? sf1 : 0u;
          q_s2[i] = live ? (s2 * k_scale_log2) : -1.f;
        }
      }
    }
    __syncwarp();
    const std::uint32_t q_off0 = swizzle64(lane & 15, lane >> 4);
    ldsm4(qa[0], to_smem(q_warp) + q_off0);
    ldsm4(qa[1], to_smem(q_warp) + (q_off0 ^ 32u));
    const int sfa_l = sf_a_row(lane);
    sfa[0] = q_sf0[sfa_l];
    sfa[1] = q_sf1[sfa_l];
    qs[0] = q_s2[gid];
    qs[1] = q_s2[gid + 8];
  }
  const unsigned live_q = (qs[0] >= 0.f ? 1u : 0u) | (qs[1] >= 0.f ? 2u : 0u);
  qs[0] = fmaxf(qs[0], 0.f);
  qs[1] = fmaxf(qs[1], 0.f);
  if (!__syncthreads_or(any_query)) return;

  const auto* kg = reinterpret_cast<const char*>(p.ops.k) + std::size_t(h) * p.tiles * (tile * head_dim);
  const auto* vg = static_cast<const char*>(p.ops.v) + std::size_t(h) * p.tiles * T::v_bytes;
  const auto* ksg = reinterpret_cast<const char*>(p.ops.k_scale) + std::size_t(h) * p.tiles * T::ks_bytes;
  const auto* vsg = T::has_v_sf ? (reinterpret_cast<const char*>(p.ops.v_sf) + std::size_t(h) * p.tiles * T::vs_bytes)
                                : nullptr;
  const float* ks2_h = p.ops.k_tile_s2 + std::size_t(h) * p.tiles;

  static_assert(threads % 128 == 0, "copy offsets assume multiple of 128 threads");
  const std::uint32_t kdst = swizzle64(tid >> 2, tid & 3);
  const std::uint32_t vdst = T::k_bytes + T::v_dst(tid);

  auto issue = [&](int slot, int tile_idx) {
    constexpr int kc = T::k_bytes / 16, vc = T::v_bytes / 16;
    const std::uint32_t st = base + slot * S::stage;
    const char* ksrc = kg + std::size_t(tile_idx) * (tile * head_dim) + 16 * tid;
    const char* vsrc = vg + std::size_t(tile_idx) * T::v_bytes + 16 * tid;
#pragma unroll
    for (int n = 0; n < (kc + threads - 1) / threads; ++n)
      if (kc % threads == 0 || tid + n * threads < kc)
        cp_async16(st + kdst + 16 * threads * n, ksrc + 16 * threads * n);
#pragma unroll
    for (int n = 0; n < (vc + threads - 1) / threads; ++n)
      if (vc % threads == 0 || tid + n * threads < vc)
        cp_async16(st + vdst + 16 * threads * n, vsrc + 16 * threads * n);
    if (tid < 32) {
      cp_async16(base + S::scales + slot * S::per_stage + 16 * tid,
                 ksg + std::size_t(tile_idx) * T::ks_bytes + 16 * tid);
    }
    if constexpr (T::has_v_sf) {
      if (tid >= 32 && tid < 64) {
        cp_async16(base + S::scales + slot * S::per_stage + T::ks_bytes + 16 * (tid - 32),
                   vsg + std::size_t(tile_idx) * T::vs_bytes + 16 * (tid - 32));
      }
    }
  };

  float o[16][4];
  std::uint32_t o16[16][2];
  int acc_n = 0;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    if constexpr (T::has_f16_buf) o16[nt][0] = o16[nt][1] = 0u;
  }
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};

#pragma unroll
  for (int j = 0; j < Stages - 1; ++j) {
    if (j < p.tiles) issue(j, p.tiles - 1 - j);
    cp_commit();
  }

  const int tail_rem = p.rows - (p.tiles - 1) * tile;
  int slot = 0, next = Stages - 1;
  for (int j = 0; j < p.tiles; ++j) {
    const int tile_idx = p.tiles - 1 - j;
    cp_wait<Stages - 2>();
    __syncthreads();
    if (j + Stages - 1 < p.tiles) issue(next, p.tiles - 1 - (j + Stages - 1));
    cp_commit();
    next = next + 1 == Stages ? 0 : next + 1;

    const unsigned char* sc_ptr = smem + S::scales + slot * S::per_stage;
    const auto* ks0 = reinterpret_cast<const std::uint32_t*>(sc_ptr);
    const auto* ks1 = ks0 + tile;
    const auto* vsf = reinterpret_cast<const std::uint32_t*>(sc_ptr + T::ks_bytes);

    float t[8][4];
    scores_nvfp4(base + slot * S::stage, ks0, ks1, qa, sfa, lane, t);

    const float k_s2 = __ldg(ks2_h + tile_idx);
    float q_eff[2] = {qs[0] * k_s2, qs[1] * k_s2};
    if (tile_idx == p.tiles - 1 && tail_rem < tile) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int s0 = nt * 8 + 2 * t4;
        const bool v0 = T::unmap_slot(s0) < tail_rem;
        const bool v1 = T::unmap_slot(s0 + 1) < tail_rem;
        t[nt][0] = v0 ? (t[nt][0] * q_eff[0]) : -3e38f;
        t[nt][1] = v1 ? (t[nt][1] * q_eff[0]) : -3e38f;
        t[nt][2] = v0 ? (t[nt][2] * q_eff[1]) : -3e38f;
        t[nt][3] = v1 ? (t[nt][3] * q_eff[1]) : -3e38f;
      }
      q_eff[0] = 1.f;
      q_eff[1] = 1.f;
    }

    if constexpr (PvMode == Fp4PvMode::fp4) {
      softmax_and_pv_fp4(t, q_eff, live_q, p.pv_tau, base + slot * S::stage + T::k_bytes, vsf, lane, m, l, o);
    } else {
      float top[2] = {-3e38f, -3e38f};
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) top[e >> 1] = fmaxf(top[e >> 1], t[nt][e]);
      bool up[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
        top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * q_eff[r];
        up[r] = ((live_q >> r) & 1u) && top[r] > m[r];
      }
      if (__any_sync(0xffffffffu, ((live_q & 1u) && top[0] > m[0] + p.pv_tau) ||
                                      ((live_q & 2u) && top[1] > m[1] + p.pv_tau))) {
        if (__any_sync(0xffffffffu, up[0] || up[1])) {
          if (acc_n > 0) flush_f16(o16, o), acc_n = 0;
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const float alpha = up[r] ? ex2(m[r] - top[r]) : 1.f;
            m[r] = up[r] ? top[r] : m[r];
            l[r] *= alpha;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) o[nt][2 * r] *= alpha, o[nt][2 * r + 1] *= alpha;
          }
        }
        const float ref[2] = {T::shift - m[0], T::shift - m[1]};
        float sum[2] = {0.f, 0.f};
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float v = ex2(fmaf(t[nt][e], q_eff[e >> 1], ref[e >> 1]));
            t[nt][e] = v;
            sum[e >> 1] += v;
          }
        l[0] += sum[0];
        l[1] += sum[1];
        accumulate_pv_fp8(t, base + slot * S::stage + T::k_bytes, lane, o16);
        if (++acc_n == T::f16_flush_tiles) {
          flush_f16(o16, o);
          acc_n = 0;
        }
      }
    }
    slot = slot + 1 == Stages ? 0 : slot + 1;
  }
  cp_wait<0>();
  if constexpr (T::has_f16_buf) {
    if (acc_n > 0) flush_f16(o16, o);
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int r = row0 + gid + 8 * rr, e = r < p.rows ? p.order[std::size_t(h) * p.rows + r] : -1;
    if (e < 0 || e >= p.src.queries) continue;
    const float inv = 1.f / fmaxf(l[rr], 1e-30f);
    __nv_bfloat16* dst = p.out + std::size_t(e) * (p.heads * head_dim) + h * head_dim + 2 * t4;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      const int d = nt * 8 + 2 * t4;
      const float2 vs = *reinterpret_cast<const float2*>(p.ops.v_scale + h * head_dim + d);
      float y0 = o[nt][2 * rr] * inv * vs.x;
      float y1 = o[nt][2 * rr + 1] * inv * vs.y;
      if constexpr (PvMode == Fp4PvMode::fp4) {
        const float2 vm = *reinterpret_cast<const float2*>(p.ops.v_mean + h * head_dim + d);
        y0 += vm.x;
        y1 += vm.y;
      }
      *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) = __floats2bfloat162_rn(y0, y1);
    }
  }
}

template <Fp4PvMode PvMode, int Warps, int Stages>
void launch_fp4(const Fp4Params& p, cudaStream_t stream) {
  constexpr int bytes = fp4_smem_bytes<PvMode, Warps, Stages>;
  configure_smem<attend_dense_fp4_kernel<PvMode, Warps, Stages>>(bytes);
  const dim3 grid((p.rows + Warps * 16 - 1) / (Warps * 16), p.heads);
  attend_dense_fp4_kernel<PvMode, Warps, Stages><<<grid, Warps * 32, bytes, stream>>>(p);
  CUDA_CHECK(cudaGetLastError());
}

template <Fp4PvMode PvMode>
void dispatch_fp4(const Fp4Params& p, Shape shape, cudaStream_t stream) {
  switch (shape.warps * 10 + shape.stages) {
    case 43: return launch_fp4<PvMode, 4, 3>(p, stream);
    case 83: return launch_fp4<PvMode, 8, 3>(p, stream);
    case 84:
      if constexpr (PvMode == Fp4PvMode::fp4) return launch_fp4<PvMode, 8, 4>(p, stream);
      return launch_fp4<PvMode, 8, 3>(p, stream);
    case 123:
      if constexpr (PvMode == Fp4PvMode::fp4) return launch_fp4<PvMode, 12, 3>(p, stream);
      return launch_fp4<PvMode, 8, 3>(p, stream);
    case 124:
      if constexpr (PvMode == Fp4PvMode::fp4) return launch_fp4<PvMode, 12, 4>(p, stream);
      return launch_fp4<PvMode, 8, 3>(p, stream);
  }
  throw std::runtime_error("fp4 dense attention: unsupported shape " + std::to_string(shape.warps) + "x" +
                           std::to_string(shape.stages));
}

}

Shape pick_fp4_shape_120a(const Device& device, Fp4PvMode pv_mode) {
  if (pv_mode == Fp4PvMode::fp4) {
    return device.smem_per_sm >= fp4_smem_bytes<Fp4PvMode::fp4, 12, 3> + 1024 ? Shape{12, 3} : Shape{8, 3};
  }
  return device.smem_per_sm >= fp4_smem_bytes<Fp4PvMode::fp8, 8, 3> + 1024 ? Shape{8, 3} : Shape{4, 3};
}

void prepare_dense_fp4_120a(const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                            Fp4PvMode pv_mode, cudaStream_t stream) {
  if (!ptx::device_has_fp4()) throw std::runtime_error("mma_fp4 requires Blackwell (sm_120 / sm_121)");
  const int tiles = div_up(rows, tile);
  const int k_stride = tiles > k_sample_target ? std::max(1, tiles / k_sample_target) : 1;
  const dim3 grid(heads, tiles);
  float* v_sum_tiles = pv_mode == Fp4PvMode::fp4 ? static_cast<float*>(ops.v) : nullptr;
  sum_kv_fp4_kernel<<<grid, k_prep_threads, 0, stream>>>(src, order, rows, tiles, k_stride, ops, v_sum_tiles);
  CUDA_CHECK(cudaGetLastError());
  if (pv_mode == Fp4PvMode::fp4) {
    reduce_kv_fp4_kernel<Fp4PvMode::fp4><<<heads, head_dim, 0, stream>>>(
        rows, tiles, k_stride, src.input == Input::centred, ops, v_sum_tiles);
    CUDA_CHECK(cudaGetLastError());
    quantize_kv_fp4_kernel<Fp4PvMode::fp4><<<grid, k_prep_threads, 0, stream>>>(src, order, rows, tiles, ops);
  } else {
    reduce_kv_fp4_kernel<Fp4PvMode::fp8><<<heads, head_dim, 0, stream>>>(
        rows, tiles, k_stride, src.input == Input::centred, ops, nullptr);
    CUDA_CHECK(cudaGetLastError());
    quantize_kv_fp4_kernel<Fp4PvMode::fp8><<<grid, k_prep_threads, 0, stream>>>(src, order, rows, tiles, ops);
  }
  CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(k_prep_threads)
    repack_dense_q_int8_to_fp4_kernel(std::int8_t* q, float* q_scale, int rows) {
  const int h = blockIdx.y;
  const int r = blockIdx.x * k_prep_warps + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const std::size_t row_idx = std::size_t(h) * rows + r;
  const float qs_in = q_scale[row_idx];
  if (qs_in < 0.f) return;
  const float sc = qs_in / k_scale_log2;
  auto* row_p = q + row_idx * head_dim;
  float x[4];
  unpack_s8x4(*reinterpret_cast<const std::uint32_t*>(row_p + 4 * lane), sc, x);
  const float amax = warp_absmax4(x);
  const float s2 = amax > 0.f ? fmaxf(amax / k_s2_denom, 1e-12f) : 0.f;
  std::uint32_t sf0 = 0u, sf1 = 0u;
  const std::uint16_t q4 = quantize_row_128(x, s2, sf0, sf1);
  __syncwarp();
  store_row_64(reinterpret_cast<std::uint8_t*>(row_p), q4, lane);
  if (lane == 0) {
    *reinterpret_cast<uint2*>(row_p + k_row_bytes) = make_uint2(sf0, sf1);
    q_scale[row_idx] = s2 * k_scale_log2;
  }
}

__global__ void __launch_bounds__(k_prep_threads)
    repack_dense_k_int8_to_fp4_kernel(DenseOperands ops, int rows, int tiles) {
  __shared__ float kf[tile * head_dim];
  __shared__ float warp_max[k_prep_warps];

  const int h = blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int len = min(tile, rows - t * tile);
  auto* tile_p = ops.k + (std::size_t(h) * tiles + t) * (tile * head_dim);
  float2* ksc_p = ops.k_scale + (std::size_t(h) * tiles + t) * tile;

  float wmax = 0.f;
  for (int slot = warp; slot < tile; slot += k_prep_warps) {
    const int key = key_of(slot);
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    if (key < len) {
      unpack_s8x4(*reinterpret_cast<const std::uint32_t*>(tile_p + slot * head_dim + 4 * lane), ksc_p[slot].x, x);
    }
    *reinterpret_cast<float4*>(kf + slot * head_dim + 4 * lane) = make_float4(x[0], x[1], x[2], x[3]);
    wmax = fmaxf(wmax, fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
  if (lane == 0) warp_max[warp] = wmax;
  __syncthreads();

  float tmax = 0.f;
#pragma unroll
  for (int w = 0; w < k_prep_warps; ++w) tmax = fmaxf(tmax, warp_max[w]);
  const float k_s2 = tmax > 0.f ? fmaxf(tmax / k_s2_denom, 1e-12f) : 0.f;
  if (tid == 0) ops.k_tile_s2[std::size_t(h) * tiles + t] = k_s2;

  auto* dst_u8 = reinterpret_cast<std::uint8_t*>(tile_p);
  auto* ks_dst = reinterpret_cast<std::uint32_t*>(ksc_p);
  for (int slot = warp; slot < tile; slot += k_prep_warps) {
    const int key = key_of(slot);
    const float4 xf = *reinterpret_cast<const float4*>(kf + slot * head_dim + 4 * lane);
    const float x[4] = {xf.x, xf.y, xf.z, xf.w};
    std::uint32_t sf0 = 0u, sf1 = 0u;
    const std::uint16_t q4 = (key < len) ? quantize_row_128(x, k_s2, sf0, sf1) : 0u;
    store_row_64(dst_u8 + slot * k_row_bytes, q4, lane);
    if (lane == 0) {
      ks_dst[slot] = (key < len) ? sf0 : 0u;
      ks_dst[tile + slot] = (key < len) ? sf1 : 0u;
    }
  }
}

void repack_dense_int8_to_fp4_120a(const DenseOperands& ops, int rows, int heads, cudaStream_t stream) {
  if (!ptx::device_has_fp4()) throw std::runtime_error("mma_fp4 requires Blackwell (sm_120 / sm_121)");
  const int tiles = div_up(rows, tile);
  repack_dense_q_int8_to_fp4_kernel<<<dim3(div_up(rows, k_prep_warps), heads), k_prep_threads, 0, stream>>>(
      ops.q, ops.q_scale, rows);
  CUDA_CHECK(cudaGetLastError());
  repack_dense_k_int8_to_fp4_kernel<<<dim3(heads, tiles), k_prep_threads, 0, stream>>>(ops, rows, tiles);
  CUDA_CHECK(cudaGetLastError());
}

void run_dense_fp4_120a(const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                        Shape shape, Fp4PvMode pv_mode, __nv_bfloat16* out, cudaStream_t stream) {
  if (!ptx::device_has_fp4()) throw std::runtime_error("mma_fp4 requires Blackwell (sm_120 / sm_121)");
  const Fp4Params params{src, order, ops, rows, div_up(rows, tile), heads, out, k_pv_tau};
  if (pv_mode == Fp4PvMode::fp4) dispatch_fp4<Fp4PvMode::fp4>(params, shape, stream);
  else dispatch_fp4<Fp4PvMode::fp8>(params, shape, stream);
}

}
