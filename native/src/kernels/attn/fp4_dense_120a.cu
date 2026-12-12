#include "kernels/attn/common/fp4_ptx.cuh"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/pdl.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tela::attn {
namespace {

using namespace tela::attn::ptx;
using namespace tela::attn::fp4;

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
  static constexpr bool has_v_sf = false;
  static constexpr float slack = 0.75f;
  static constexpr float shift = 7.0f;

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
  static constexpr bool has_v_sf = true;
  static constexpr float slack = 0.75f;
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
    (Fp4Smem<PvMode, Stages>::kv_bytes > (Warps * 16 * (k_row_bytes + 12) + 128)
         ? Fp4Smem<PvMode, Stages>::kv_bytes
         : (Warps * 16 * (k_row_bytes + 12) + 128)) +
    16;

template <Fp4PvMode PvMode, int Warps, int Stages>
constexpr int fp4_min_ctas =
    (PvMode == Fp4PvMode::fp8 && 2 * (fp4_smem_bytes<PvMode, Warps, Stages> + 1024) <= 100 * 1024 && Warps <= 8)
        ? 2
        : ((2 * (fp4_smem_bytes<PvMode, Warps, Stages> + 1024) <= 100 * 1024 && 2 * Warps <= 8) ? 2 : 1);

__device__ __forceinline__ void load_v_row(const Source& src, int e, int h, int lane, float (&v)[4]) {
  unpack_bf16x4(l2::load_u32x2_cs(src.v + e * kv_stride_of(src) + h * src.head_stride + 4 * lane), v);
}

__device__ __forceinline__ void store_f32_128(float* dst, const float* src_s, int tid, std::uint64_t pol) {
  if (tid < head_dim / 4) {
    const float4 v = reinterpret_cast<const float4*>(src_s)[tid];
    l2::st16<l2::Evict::first>(dst + 4 * tid,
                               make_uint4(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z),
                                          __float_as_uint(v.w)),
                               pol);
  }
}

__device__ __forceinline__ void store_u32_128(std::uint32_t* dst, const std::uint32_t* src_s, int tid,
                                              std::uint64_t pol) {
  if (tid < head_dim / 4) {
    const uint4 v = reinterpret_cast<const uint4*>(src_s)[tid];
    l2::st16<l2::Evict::first>(dst + 4 * tid, v, pol);
  }
}

__global__ void __launch_bounds__(k_prep_threads, 4)
    sum_kv_fp4_kernel(const Source src, const std::int32_t* order, int rows, int tiles, int k_stride,
                      DenseOperands ops, float* v_sum_tiles) {
  tela::kernels::pdl_wait();
  const int h = blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const bool do_k = (src.input != Input::centred) && (k_stride <= 1 || (t % k_stride == 0));
  __shared__ __align__(16) float part_v[4][head_dim];
  __shared__ __align__(16) float part_top[4][head_dim];
  float k_acc[4] = {0.f, 0.f, 0.f, 0.f};
  float v_acc[4] = {0.f, 0.f, 0.f, 0.f};
  float v_top[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < k_rows_per_warp; ++i) {
    const int r = t * tile + warp * k_rows_per_warp + i;
    if (r < rows) {
      const int e = order ? order[std::size_t(h) * rows + r] : r;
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
  const std::size_t tile_base = (std::size_t(h) * tiles + t) * head_dim;
  if (warp < 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (v_sum_tiles) part_v[warp][4 * lane + c] = v_acc[c];
      part_top[warp][4 * lane + c] = v_top[c];
    }
  }
  __syncthreads();
  if (warp >= 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (v_sum_tiles) part_v[warp - 4][4 * lane + c] += v_acc[c];
      part_top[warp - 4][4 * lane + c] = fmaxf(part_top[warp - 4][4 * lane + c], v_top[c]);
    }
  }
  __syncthreads();
  if (tid < head_dim) {
    if (v_sum_tiles) part_v[0][tid] = part_v[0][tid] + part_v[1][tid] + part_v[2][tid] + part_v[3][tid];
    part_top[0][tid] = fmaxf(fmaxf(part_top[0][tid], part_top[1][tid]), fmaxf(part_top[2][tid], part_top[3][tid]));
  }
  __syncthreads();
  if (v_sum_tiles) store_f32_128(v_sum_tiles + tile_base, part_v[0], tid, pol);
  store_f32_128(ops.v_peak + tile_base, part_top[0], tid, pol);
  if (do_k) {
    __syncthreads();
    if (warp < 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) part_v[warp][4 * lane + c] = k_acc[c];
    }
    __syncthreads();
    if (warp >= 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) part_v[warp - 4][4 * lane + c] += k_acc[c];
    }
    __syncthreads();
    if (tid < head_dim) part_v[0][tid] = part_v[0][tid] + part_v[1][tid] + part_v[2][tid] + part_v[3][tid];
    __syncthreads();
    store_f32_128(ops.k_sum + tile_base, part_v[0], tid, pol);
  }
  tela::kernels::pdl_launch_dependents();
}

template <Fp4PvMode PvMode>
__global__ void __launch_bounds__(head_dim)
    reduce_kv_fp4_kernel(int rows, int tiles, int k_stride, bool is_centred, DenseOperands ops,
                         const float* v_sum_tiles) {
  tela::kernels::pdl_wait();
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
  tela::kernels::pdl_launch_dependents();
}

template <Fp4PvMode PvMode>
__global__ void __launch_bounds__(k_prep_threads, 4)
    quantize_kv_fp4_kernel(const Source src, const std::int32_t* order, int rows, int tiles, DenseOperands ops) {
  using T = Fp4Traits<PvMode>;
  __shared__ __align__(16) union {
    __nv_bfloat16 sv[tile * head_dim];
    std::uint32_t vt8[head_dim * k_vt8_stride];
    std::uint32_t vt4[head_dim * k_vt4_stride];
  } smem;
  __shared__ float warp_max[k_prep_warps];
  __shared__ __align__(16) std::uint32_t ks_s[2 * tile];
  __shared__ __align__(16) std::uint32_t sf_hi_s[PvMode == Fp4PvMode::fp4 ? head_dim : 1];
  tela::kernels::pdl_wait();

  const int h = blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const float4 mean = *reinterpret_cast<const float4*>(ops.k_mean + h * head_dim + 4 * lane);

  float rk[k_rows_per_warp][4];
  float wmax = 0.f;
#pragma unroll
  for (int i = 0; i < k_rows_per_warp; ++i) {
    const int key = warp * k_rows_per_warp + i, r = t * tile + key;
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    uint2 vraw = make_uint2(0u, 0u);
    if (r < rows) {
      const int e = order ? order[std::size_t(h) * rows + r] : r;
      load_head_row(src.k, src.k_norm, src, e, h, lane, x);
      x[0] -= mean.x, x[1] -= mean.y, x[2] -= mean.z, x[3] -= mean.w;
      rotate(x, lane);
      vraw = l2::load_u32x2_cs(src.v + e * kv_stride_of(src) + h * src.head_stride + 4 * lane);
    }
    *reinterpret_cast<uint2*>(smem.sv + key * head_dim + 4 * lane) = vraw;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      rk[i][c] = x[c];
      wmax = fmaxf(wmax, fabsf(x[c]));
    }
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
#pragma unroll
  for (int i = 0; i < k_rows_per_warp; ++i) {
    const int key = warp * k_rows_per_warp + i, r = t * tile + key;
    const int slot = T::map_slot(key);
    std::uint32_t sf0 = 0u, sf1 = 0u;
    const std::uint16_t q4 = (r < rows) ? quantize_row_128(rk[i], k_s2, sf0, sf1) : 0u;
    store_row_64(k_dst_tile + slot * k_row_bytes, q4, lane);
    if (lane == 0) {
      ks_s[slot] = (r < rows) ? sf0 : 0u;
      ks_s[tile + slot] = (r < rows) ? sf1 : 0u;
    }
  }
  __syncthreads();
  store_u32_128(ks_dst_tile, ks_s, tid, pol);

  const int ch_v = tid & (head_dim - 1), half_v = tid >> 7;
  if constexpr (PvMode == Fp4PvMode::fp8) {
    constexpr int half_g = tile / 8;
    std::uint32_t vq[half_g];
    const float inv_s = 1.f / ops.v_scale[h * head_dim + ch_v];
#pragma unroll
    for (int g = 0; g < half_g; ++g) {
      const int base_i = (half_v * half_g + g) * 4;
      const float v0 = __bfloat162float(smem.sv[(base_i + 0) * head_dim + ch_v]) * inv_s;
      const float v1 = __bfloat162float(smem.sv[(base_i + 1) * head_dim + ch_v]) * inv_s;
      const float v2 = __bfloat162float(smem.sv[(base_i + 2) * head_dim + ch_v]) * inv_s;
      const float v3 = __bfloat162float(smem.sv[(base_i + 3) * head_dim + ch_v]) * inv_s;
      vq[g] = pack_e4m3(v0, v1, v2, v3);
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < half_g; ++g) smem.vt8[ch_v * k_vt8_stride + half_v * half_g + g] = vq[g];
    __syncthreads();
    auto* v_dst = static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + t) * (head_dim * tile);
    const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
      const int ch = rep * 64 + c_sub;
      const std::uint32_t* p = smem.vt8 + ch * k_vt8_stride + q4 * 4;
      l2::st16<l2::Evict::first>(v_dst + ch * tile + q4 * 16, make_uint4(p[0], p[1], p[2], p[3]), pol);
    }
  } else {
    const int len = min(tile, rows - t * tile);
    std::uint32_t vq[4];
    const float vm = ops.v_mean[h * head_dim + ch_v];
    const float vs2 = ops.v_scale[h * head_dim + ch_v];
    const float inv_vs2 = vs2 > 0.f ? rcp_approx(k_e2m1_max * vs2) : 0.f;
    std::uint32_t sf_half = 0u;
#pragma unroll
    for (int b_loc = 0; b_loc < 2; ++b_loc) {
      const int blk = half_v * 2 + b_loc;
      float vf[16];
      float bmax = 0.f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const int k_idx = blk * 16 + j;
        const float val = k_idx < len ? (__bfloat162float(smem.sv[k_idx * head_dim + ch_v]) - vm) : 0.f;
        vf[j] = val;
        bmax = fmaxf(bmax, fabsf(val));
      }
      const std::uint8_t sf = encode_ue4m3(bmax * inv_vs2);
      const float eff = decode_ue4m3(sf) * vs2;
      const float inv = eff > 0.f ? rcp_approx(eff) : 0.f;
      vq[2 * b_loc] = pack_e2m1x8(vf[0] * inv, vf[1] * inv, vf[2] * inv, vf[3] * inv, vf[4] * inv, vf[5] * inv,
                                  vf[6] * inv, vf[7] * inv);
      vq[2 * b_loc + 1] = pack_e2m1x8(vf[8] * inv, vf[9] * inv, vf[10] * inv, vf[11] * inv, vf[12] * inv,
                                      vf[13] * inv, vf[14] * inv, vf[15] * inv);
      sf_half |= std::uint32_t(sf) << (b_loc * 8);
    }
    if (half_v) sf_hi_s[ch_v] = sf_half;
    __syncthreads();
    if (!half_v) ks_s[ch_v] = sf_half | (sf_hi_s[ch_v] << 16);
    __syncthreads();
    store_u32_128(ops.v_sf + (std::size_t(h) * tiles + t) * head_dim, ks_s, tid, pol);
#pragma unroll
    for (int g = 0; g < 4; ++g) smem.vt4[ch_v * k_vt4_stride + half_v * 4 + g] = vq[g];
    __syncthreads();
    auto* v_dst = static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + t) * (head_dim * k_vt_row_bytes);
    const int ch = tid >> 1, half = tid & 1;
    const std::uint32_t* p = smem.vt4 + ch * k_vt4_stride + half * 4;
    l2::st16<l2::Evict::first>(v_dst + ch * k_vt_row_bytes + half * 16, make_uint4(p[0], p[1], p[2], p[3]), pol);
  }
  tela::kernels::pdl_launch_dependents();
}

struct Fp4Params {
  Source src;
  const std::int32_t* order;
  DenseOperands ops;
  int rows, kv_rows, tiles, heads, out_heads;
  __nv_bfloat16* out;
  float pv_tau;
  std::uint32_t* tile_counter;
  int q_blocks;
  int total_tiles;
  tela::kernels::FastDiv q_blocks_div;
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

__device__ __forceinline__ std::uint32_t pack_sfa_p(std::uint8_t sf0_lo, std::uint8_t sf0_hi, std::uint8_t sf1_lo,
                                                    std::uint8_t sf1_hi, int lane) {
  const int t4 = lane & 3;
  const std::uint32_t my_lo = (t4 & 1) ? std::uint32_t(sf1_lo) : std::uint32_t(sf0_lo);
  const std::uint32_t my_hi = (t4 & 1) ? std::uint32_t(sf1_hi) : std::uint32_t(sf0_hi);
  const std::uint32_t ot_lo = __shfl_xor_sync(0xffffffffu, my_lo, 2);
  const std::uint32_t ot_hi = __shfl_xor_sync(0xffffffffu, my_hi, 2);
  const std::uint32_t b0 = (t4 & 2) ? ot_lo : my_lo;
  const std::uint32_t b1 = (t4 & 2) ? my_lo : ot_lo;
  const std::uint32_t b2 = (t4 & 2) ? ot_hi : my_hi;
  const std::uint32_t b3 = (t4 & 2) ? my_hi : ot_hi;
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void pv_fp4_accum_only(const std::uint32_t (&a)[4], std::uint32_t sfa_p,
                                                  std::uint32_t v_base, const std::uint32_t* vsf, int lane,
                                                  float (&o)[16][4]) {
  const std::uint32_t v_off0 = swizzle32((lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  const int sfb_l = sf_b_row(lane);
  std::uint32_t vb[2][4];
  ldsm4(vb[0], v_base + v_off0);
#pragma unroll
  for (int ni2 = 0; ni2 < 8; ++ni2) {
    const int cur = ni2 & 1;
    if (ni2 + 1 < 8) ldsm4(vb[cur ^ 1], v_base + v_off0 + std::uint32_t((ni2 + 1) * 16 * k_vt_row_bytes));
    const std::uint32_t sfb0 = vsf[ni2 * 16 + sfb_l];
    const std::uint32_t sfb1 = vsf[ni2 * 16 + 8 + sfb_l];
    mma_nvfp4(o[2 * ni2], a, vb[cur][0], vb[cur][1], sfa_p, sfb0);
    mma_nvfp4(o[2 * ni2 + 1], a, vb[cur][2], vb[cur][3], sfa_p, sfb1);
  }
}

__device__ __forceinline__ std::uint32_t exp_pack8_fp4(const float (&t)[8][4], int n0, int e_off, float qe, float ref,
                                                       float inv, float& sum_acc) {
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
}

__device__ __forceinline__ void pv_fp4_accum_and_pack(const std::uint32_t (&a_prev)[4], std::uint32_t sfa_prev,
                                                      std::uint32_t v_prev, const std::uint32_t* vsf_prev, int lane,
                                                      const float (&t)[8][4], const float (&q_eff)[2], float ref0,
                                                      float ref1, float inv0_lo, float inv0_hi, float inv1_lo,
                                                      float inv1_hi, std::uint32_t (&a_cur)[4], float& sum0,
                                                      float& sum1, float (&o)[16][4]) {
  const std::uint32_t v_off0 = swizzle32((lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);
  const int sfb_l = sf_b_row(lane);
  std::uint32_t vb[2][4];
  ldsm4(vb[0], v_prev + v_off0);
  sum0 = 0.f;
  sum1 = 0.f;
  std::uint16_t lo_half = 0u;
  float part_sum = 0.f;
#pragma unroll
  for (int ni2 = 0; ni2 < 8; ++ni2) {
    const int cur = ni2 & 1;
    if (ni2 + 1 < 8) ldsm4(vb[cur ^ 1], v_prev + v_off0 + std::uint32_t((ni2 + 1) * 16 * k_vt_row_bytes));
    const std::uint32_t sfb0 = vsf_prev[ni2 * 16 + sfb_l];
    const std::uint32_t sfb1 = vsf_prev[ni2 * 16 + 8 + sfb_l];
    mma_nvfp4(o[2 * ni2], a_prev, vb[cur][0], vb[cur][1], sfa_prev, sfb0);

    const int grp = ni2 >> 1;
    const int is_hi = ni2 & 1;
    const int n0 = (grp >= 2 ? 4 : 0) + (is_hi ? 2 : 0);
    const int row = grp & 1;
    const float qe = row ? q_eff[1] : q_eff[0];
    const float rf = row ? ref1 : ref0;
    const float inv = (grp == 0) ? inv0_lo : (grp == 1) ? inv1_lo : (grp == 2) ? inv0_hi : inv1_hi;
    const float p0 = ex2(fmaf(t[n0 + 0][2 * row + 0], qe, rf));
    const float p1 = ex2(fmaf(t[n0 + 0][2 * row + 1], qe, rf));
    const float p2 = ex2(fmaf(t[n0 + 1][2 * row + 0], qe, rf));
    const float p3 = ex2(fmaf(t[n0 + 1][2 * row + 1], qe, rf));
    const std::uint16_t q4 = pack_e2m1x4(p0 * inv, p1 * inv, p2 * inv, p3 * inv);
    if (!is_hi) {
      lo_half = q4;
      part_sum = (p0 + p1) + (p2 + p3);
    } else {
      a_cur[grp] = std::uint32_t(lo_half) | (std::uint32_t(q4) << 16);
      const float tot = part_sum + ((p0 + p1) + (p2 + p3));
      if (row == 0) sum0 += tot;
      else sum1 += tot;
    }

    mma_nvfp4(o[2 * ni2 + 1], a_prev, vb[cur][2], vb[cur][3], sfa_prev, sfb1);
  }
}

__device__ __forceinline__ void softmax_and_pv_fp4(const float (&t)[8][4], const float (&q_eff)[2], unsigned live_q,
                                                   float pv_tau, std::uint32_t v, const std::uint32_t* vsf, int lane,
                                                   float (&m)[2], float (&l)[2], float (&o)[16][4]) {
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
    up[r] = ((live_q >> r) & 1u) && top[r] > m[r] + Fp4Traits<Fp4PvMode::fp4>::slack;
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

  float sum0 = 0.f, sum1 = 0.f;
  std::uint32_t a[4];
  a[0] = exp_pack8_fp4(t, 0, 0, q_eff[0], ref0, inv0_lo, sum0);
  a[1] = exp_pack8_fp4(t, 0, 2, q_eff[1], ref1, inv1_lo, sum1);
  a[2] = exp_pack8_fp4(t, 4, 0, q_eff[0], ref0, inv0_hi, sum0);
  a[3] = exp_pack8_fp4(t, 4, 2, q_eff[1], ref1, inv1_hi, sum1);
  l[0] += sum0;
  l[1] += sum1;

  pv_fp4_accum_only(a, pack_sfa_p(sf0_lo, sf0_hi, sf1_lo, sf1_hi, lane), v, vsf, lane, o);
}

__device__ __forceinline__ void softmax_and_pv_fp8_o16(const float (&t)[8][4], const float (&q_eff)[2],
                                                       unsigned live_q, float pv_tau, std::uint32_t v, int lane,
                                                       float (&m)[2], float (&l)[2], std::uint32_t (&o16)[16][2]) {
  float top[2] = {-3e38f, -3e38f};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    top[0] = fmaxf(top[0], fmaxf(t[nt][0], t[nt][1]));
    top[1] = fmaxf(top[1], fmaxf(t[nt][2], t[nt][3]));
  }
  bool up[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * q_eff[r];
    up[r] = ((live_q >> r) & 1u) && top[r] > m[r] + Fp4Traits<Fp4PvMode::fp8>::slack;
  }
  if (!__any_sync(0xffffffffu, ((live_q & 1u) && top[0] > m[0] + pv_tau) ||
                                   ((live_q & 2u) && top[1] > m[1] + pv_tau)))
    return;

  ptx::rescale_o16(up[0], up[1], top[0], top[1], m, l, o16);

  const float ref0 = Fp4Traits<Fp4PvMode::fp8>::shift - m[0];
  const float ref1 = Fp4Traits<Fp4PvMode::fp8>::shift - m[1];
  float sum0 = 0.f, sum1 = 0.f;
  std::uint32_t pa0[4], pa1[4];
  {
    const float v00 = ex2(fmaf(t[0][0], q_eff[0], ref0)), v01 = ex2(fmaf(t[0][1], q_eff[0], ref0));
    const float v10 = ex2(fmaf(t[1][0], q_eff[0], ref0)), v11 = ex2(fmaf(t[1][1], q_eff[0], ref0));
    const float v20 = ex2(fmaf(t[2][0], q_eff[0], ref0)), v21 = ex2(fmaf(t[2][1], q_eff[0], ref0));
    const float v30 = ex2(fmaf(t[3][0], q_eff[0], ref0)), v31 = ex2(fmaf(t[3][1], q_eff[0], ref0));
    sum0 += (v00 + v01) + (v10 + v11) + (v20 + v21) + (v30 + v31);
    pa0[0] = pack_e4m3(v00, v01, v10, v11);
    pa0[2] = pack_e4m3(v20, v21, v30, v31);
    const float v02 = ex2(fmaf(t[0][2], q_eff[1], ref1)), v03 = ex2(fmaf(t[0][3], q_eff[1], ref1));
    const float v12 = ex2(fmaf(t[1][2], q_eff[1], ref1)), v13 = ex2(fmaf(t[1][3], q_eff[1], ref1));
    const float v22 = ex2(fmaf(t[2][2], q_eff[1], ref1)), v23 = ex2(fmaf(t[2][3], q_eff[1], ref1));
    const float v32 = ex2(fmaf(t[3][2], q_eff[1], ref1)), v33 = ex2(fmaf(t[3][3], q_eff[1], ref1));
    sum1 += (v02 + v03) + (v12 + v13) + (v22 + v23) + (v32 + v33);
    pa0[1] = pack_e4m3(v02, v03, v12, v13);
    pa0[3] = pack_e4m3(v22, v23, v32, v33);
  }
  const std::uint32_t v_lo = v + swizzle64(lane & 7, (lane >> 3) & 1);
  const std::uint32_t v_hi = v_lo ^ 32u;
  std::uint32_t b[2][2];
  ldsm2(b[0], v_lo);
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int cur = nt & 1;
    if (nt + 1 < 16) ldsm2(b[cur ^ 1], v_lo + std::uint32_t((nt + 1) * 8 * tile));
    else ldsm2(b[cur ^ 1], v_hi);
    mma_e4m3_f16(o16[nt], pa0, b[cur][0], b[cur][1]);
    if (nt < 8 && (nt & 1) == 0) {
      const int j = nt >> 1;
      const float v0 = ex2(fmaf(t[4 + j][0], q_eff[0], ref0)), v1 = ex2(fmaf(t[4 + j][1], q_eff[0], ref0));
      sum0 += v0 + v1;
      const std::uint32_t pk = std::uint32_t(pack_e4m3x2(v0, v1));
      if (j == 0) pa1[0] = pk;
      else if (j == 1) pa1[0] |= pk << 16;
      else if (j == 2) pa1[2] = pk;
      else pa1[2] |= pk << 16;
    } else if (nt < 8) {
      const int j = nt >> 1;
      const float v2 = ex2(fmaf(t[4 + j][2], q_eff[1], ref1)), v3 = ex2(fmaf(t[4 + j][3], q_eff[1], ref1));
      sum1 += v2 + v3;
      const std::uint32_t pk = std::uint32_t(pack_e4m3x2(v2, v3));
      if (j == 0) pa1[1] = pk;
      else if (j == 1) pa1[1] |= pk << 16;
      else if (j == 2) pa1[3] = pk;
      else pa1[3] |= pk << 16;
    }
  }
  l[0] += sum0;
  l[1] += sum1;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int cur = nt & 1;
    if (nt + 1 < 16) ldsm2(b[cur ^ 1], v_hi + std::uint32_t((nt + 1) * 8 * tile));
    mma_e4m3_f16(o16[nt], pa1, b[cur][0], b[cur][1]);
  }
}

template <Fp4PvMode PvMode, int Warps, int Stages>
__global__ void __launch_bounds__(Warps * 32, (fp4_min_ctas<PvMode, Warps, Stages>))
    attend_dense_fp4_kernel(const Fp4Params p) {
  using T = Fp4Traits<PvMode>;
  using S = Fp4Smem<PvMode, Stages>;
  constexpr int threads = Warps * 32, block_rows = Warps * 16;
  constexpr int k_tile_s_off = fp4_smem_bytes<PvMode, Warps, Stages> - 16;
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, t4 = lane & 3;
  const std::uint32_t base = to_smem(smem);
  int* next_tile_s = reinterpret_cast<int*>(smem + k_tile_s_off);

  static_assert(threads % 128 == 0, "copy offsets assume multiple of 128 threads");
  const std::uint32_t kdst = swizzle64(tid >> 2, tid & 3);
  const std::uint32_t vdst = T::k_bytes + T::v_dst(tid);

  tela::kernels::pdl_wait();

  int tile_id = int(blockIdx.x);
  while (tile_id < p.total_tiles) {
    std::uint32_t h_u = 0u, qb_u = 0u;
    p.q_blocks_div.divmod(std::uint32_t(tile_id), h_u, qb_u);
    const int h = int(h_u), row0 = int(qb_u) * block_rows + warp * 16;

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
          const int r = row0 + i, e = r < p.rows ? (p.order ? p.order[std::size_t(h) * p.rows + r] : r) : -1;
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
    if (!__syncthreads_or(any_query)) {
      tile_id = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, next_tile_s, tid);
      continue;
    }

    const auto* kg = reinterpret_cast<const char*>(p.ops.k) + std::size_t(h) * p.tiles * (tile * head_dim);
    const auto* vg = static_cast<const char*>(p.ops.v) + std::size_t(h) * p.tiles * T::v_bytes;
    const auto* ksg = reinterpret_cast<const char*>(p.ops.k_scale) + std::size_t(h) * p.tiles * T::ks_bytes;
    const auto* vsg = T::has_v_sf ? (reinterpret_cast<const char*>(p.ops.v_sf) + std::size_t(h) * p.tiles * T::vs_bytes)
                                  : nullptr;
    const float* ks2_h = p.ops.k_tile_s2 + std::size_t(h) * p.tiles;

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

    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    // Fixed reverse KV scan keeps online softmax bit-identical across CTA shapes and locks concurrent CTAs onto shared L2 tiles.
    auto kv_tile_of = [&](int j) { return p.tiles - 1 - j; };

    const int tail_rem = p.kv_rows - (p.tiles - 1) * tile;
    if constexpr (PvMode == Fp4PvMode::fp4 && Stages >= 3) {
      constexpr int prefetch = Stages - 2;
#pragma unroll
      for (int j = 0; j < prefetch; ++j) {
        if (j < p.tiles) issue(j, kv_tile_of(j));
        cp_commit();
      }
      float o[16][4];
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
      int slot = 0, next = prefetch;
      bool has_prev = false;
      int prev_slot = 0;
      std::uint32_t a_prev[4] = {0u, 0u, 0u, 0u};
      std::uint32_t sfa_prev = 0u;

      for (int j = 0; j < p.tiles; ++j) {
        const int tile_idx = kv_tile_of(j);
        cp_wait<prefetch - 1>();
        __syncthreads();
        if (j + prefetch < p.tiles) issue(next, kv_tile_of(j + prefetch));
        cp_commit();
        next = next + 1 == Stages ? 0 : next + 1;
        const int cur_slot = slot;
        slot = slot + 1 == Stages ? 0 : slot + 1;

        const unsigned char* sc_ptr = smem + S::scales + cur_slot * S::per_stage;
        const auto* ks0 = reinterpret_cast<const std::uint32_t*>(sc_ptr);
        const auto* ks1 = ks0 + tile;

        float t[8][4];
        scores_nvfp4(base + cur_slot * S::stage, ks0, ks1, qa, sfa, lane, t);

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
          up[r] = ((live_q >> r) & 1u) && top[r] > m[r] + Fp4Traits<Fp4PvMode::fp4>::slack;
        }
        const bool active = __any_sync(0xffffffffu, ((live_q & 1u) && top[0] > m[0] + p.pv_tau) ||
                                                        ((live_q & 2u) && top[1] > m[1] + p.pv_tau));
        if (!active) {
          if (has_prev) {
            const auto* vsf_prev =
                reinterpret_cast<const std::uint32_t*>(smem + S::scales + prev_slot * S::per_stage + T::ks_bytes);
            pv_fp4_accum_only(a_prev, sfa_prev, base + prev_slot * S::stage + T::k_bytes, vsf_prev, lane, o);
            has_prev = false;
          }
          continue;
        }

        const bool do_rescale = __any_sync(0xffffffffu, up[0] || up[1]);
        const float m_new0 = up[0] ? top[0] : m[0];
        const float m_new1 = up[1] ? top[1] : m[1];
        const float alpha0 = up[0] ? ex2(m[0] - top[0]) : 1.f;
        const float alpha1 = up[1] ? ex2(m[1] - top[1]) : 1.f;

        const float ref0 = Fp4Traits<Fp4PvMode::fp4>::shift - m_new0;
        const float ref1 = Fp4Traits<Fp4PvMode::fp4>::shift - m_new1;
        const std::uint8_t sf0_lo = encode_ue4m3(ex2(fmaf(b0_lo, q_eff[0], ref0)) * (1.f / k_e2m1_max));
        const std::uint8_t sf0_hi = encode_ue4m3(ex2(fmaf(b0_hi, q_eff[0], ref0)) * (1.f / k_e2m1_max));
        const std::uint8_t sf1_lo = encode_ue4m3(ex2(fmaf(b1_lo, q_eff[1], ref1)) * (1.f / k_e2m1_max));
        const std::uint8_t sf1_hi = encode_ue4m3(ex2(fmaf(b1_hi, q_eff[1], ref1)) * (1.f / k_e2m1_max));
        const float inv0_lo = sf0_lo ? rcp_approx(decode_ue4m3(sf0_lo)) : 0.f;
        const float inv0_hi = sf0_hi ? rcp_approx(decode_ue4m3(sf0_hi)) : 0.f;
        const float inv1_lo = sf1_lo ? rcp_approx(decode_ue4m3(sf1_lo)) : 0.f;
        const float inv1_hi = sf1_hi ? rcp_approx(decode_ue4m3(sf1_hi)) : 0.f;
        const std::uint32_t sfa_cur = pack_sfa_p(sf0_lo, sf0_hi, sf1_lo, sf1_hi, lane);

        std::uint32_t a_cur[4];
        float sum0 = 0.f, sum1 = 0.f;
        if (has_prev) {
          const auto* vsf_prev =
              reinterpret_cast<const std::uint32_t*>(smem + S::scales + prev_slot * S::per_stage + T::ks_bytes);
          pv_fp4_accum_and_pack(a_prev, sfa_prev, base + prev_slot * S::stage + T::k_bytes, vsf_prev, lane, t, q_eff,
                                ref0, ref1, inv0_lo, inv0_hi, inv1_lo, inv1_hi, a_cur, sum0, sum1, o);
        } else {
          a_cur[0] = exp_pack8_fp4(t, 0, 0, q_eff[0], ref0, inv0_lo, sum0);
          a_cur[1] = exp_pack8_fp4(t, 0, 2, q_eff[1], ref1, inv1_lo, sum1);
          a_cur[2] = exp_pack8_fp4(t, 4, 0, q_eff[0], ref0, inv0_hi, sum0);
          a_cur[3] = exp_pack8_fp4(t, 4, 2, q_eff[1], ref1, inv1_hi, sum1);
        }

        if (do_rescale) {
          m[0] = m_new0;
          m[1] = m_new1;
          l[0] *= alpha0;
          l[1] *= alpha1;
#pragma unroll
          for (int nt = 0; nt < 16; ++nt) {
            o[nt][0] *= alpha0, o[nt][1] *= alpha0;
            o[nt][2] *= alpha1, o[nt][3] *= alpha1;
          }
        }
        l[0] += sum0;
        l[1] += sum1;
        a_prev[0] = a_cur[0], a_prev[1] = a_cur[1], a_prev[2] = a_cur[2], a_prev[3] = a_cur[3];
        sfa_prev = sfa_cur;
        prev_slot = cur_slot;
        has_prev = true;
      }
      if (has_prev) {
        const auto* vsf_prev =
            reinterpret_cast<const std::uint32_t*>(smem + S::scales + prev_slot * S::per_stage + T::ks_bytes);
        pv_fp4_accum_only(a_prev, sfa_prev, base + prev_slot * S::stage + T::k_bytes, vsf_prev, lane, o);
      }
      cp_wait<0>();
      tile_id = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, next_tile_s, tid);
      if (tile_id >= p.total_tiles) tela::kernels::pdl_launch_dependents();
      store_dense_output<true, true>(
          o, l, row0, gid, t4, h, p.rows, p.src.queries, p.out_heads, p.order, p.out,
          [&](int d) { return *reinterpret_cast<const float2*>(p.ops.v_scale + h * head_dim + d); }, p.ops.v_mean);
    } else if constexpr (PvMode == Fp4PvMode::fp4) {
#pragma unroll
      for (int j = 0; j < Stages - 1; ++j) {
        if (j < p.tiles) issue(j, kv_tile_of(j));
        cp_commit();
      }
      float o[16][4];
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
      int slot = 0, next = Stages - 1;
      for (int j = 0; j < p.tiles; ++j) {
        const int tile_idx = kv_tile_of(j);
        cp_wait<Stages - 2>();
        __syncthreads();
        if (j + Stages - 1 < p.tiles) issue(next, kv_tile_of(j + Stages - 1));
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
        softmax_and_pv_fp4(t, q_eff, live_q, p.pv_tau, base + slot * S::stage + T::k_bytes, vsf, lane, m, l, o);
        slot = slot + 1 == Stages ? 0 : slot + 1;
      }
      cp_wait<0>();
      tile_id = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, next_tile_s, tid);
      if (tile_id >= p.total_tiles) tela::kernels::pdl_launch_dependents();
      store_dense_output<true, true>(
          o, l, row0, gid, t4, h, p.rows, p.src.queries, p.out_heads, p.order, p.out,
          [&](int d) { return *reinterpret_cast<const float2*>(p.ops.v_scale + h * head_dim + d); }, p.ops.v_mean);
    } else {
#pragma unroll
      for (int j = 0; j < Stages - 1; ++j) {
        if (j < p.tiles) issue(j, kv_tile_of(j));
        cp_commit();
      }
      std::uint32_t o16[16][2];
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) o16[nt][0] = o16[nt][1] = 0u;
      int slot = 0, next = Stages - 1;
      for (int j = 0; j < p.tiles; ++j) {
        const int tile_idx = kv_tile_of(j);
        cp_wait<Stages - 2>();
        __syncthreads();
        if (j + Stages - 1 < p.tiles) issue(next, kv_tile_of(j + Stages - 1));
        cp_commit();
        next = next + 1 == Stages ? 0 : next + 1;

        const unsigned char* sc_ptr = smem + S::scales + slot * S::per_stage;
        const auto* ks0 = reinterpret_cast<const std::uint32_t*>(sc_ptr);
        const auto* ks1 = ks0 + tile;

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
        softmax_and_pv_fp8_o16(t, q_eff, live_q, p.pv_tau, base + slot * S::stage + T::k_bytes, lane, m, l, o16);
        slot = slot + 1 == Stages ? 0 : slot + 1;
      }
      cp_wait<0>();
      tile_id = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, next_tile_s, tid);
      if (tile_id >= p.total_tiles) tela::kernels::pdl_launch_dependents();
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
        l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
      }
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int row = row0 + gid + 8 * r;
        if (row >= p.rows) continue;
        const int e = p.order ? p.order[std::size_t(h) * p.rows + row] : row;
        if (e >= p.src.queries) continue;
        const float inv = l[r] > 0.f ? (1.f / l[r]) : 0.f;
        __nv_bfloat16* dst = p.out + (std::size_t(e) * p.out_heads + h) * head_dim;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
          const int dim = 8 * nt + 2 * t4;
          const float2 vs = *reinterpret_cast<const float2*>(p.ops.v_scale + h * head_dim + dim);
          const float2 ov = __half22float2(*reinterpret_cast<const __half2*>(&o16[nt][r]));
          *reinterpret_cast<__nv_bfloat162*>(dst + dim) = __floats2bfloat162_rn(ov.x * inv * vs.x, ov.y * inv * vs.y);
        }
      }
    }
    if (tile_id < p.total_tiles) __syncthreads();
  }
}

template <Fp4PvMode PvMode, int Warps, int Stages>
void launch_fp4(Fp4Params p, cudaStream_t stream) {
  constexpr int bytes = fp4_smem_bytes<PvMode, Warps, Stages>;
  configure_smem<attend_dense_fp4_kernel<PvMode, Warps, Stages>>(bytes);
  p.q_blocks = div_up(p.rows, Warps * 16);
  p.total_tiles = p.q_blocks * p.heads;
  p.q_blocks_div = tela::kernels::FastDiv::make(std::uint32_t(p.q_blocks));
  if (p.total_tiles <= 0) return;
  const int max_ctas = tela::kernels::device_sm_count() * fp4_min_ctas<PvMode, Warps, Stages>;
  dim3 grid(std::uint32_t(p.total_tiles));
  if (p.ops.k_sum != nullptr && p.total_tiles > max_ctas) {
    p.tile_counter = reinterpret_cast<std::uint32_t*>(p.ops.k_sum);
    CUDA_CHECK(cudaMemsetAsync(p.tile_counter, 0, sizeof(std::uint32_t), stream));
    grid = dim3(std::uint32_t(max_ctas));
  } else {
    p.tile_counter = nullptr;
  }
  CUDA_CHECK(tela::kernels::pdl_launch(attend_dense_fp4_kernel<PvMode, Warps, Stages>, grid, dim3(Warps * 32), bytes,
                                       stream, tela::kernels::device_supports_pdl(), p));
}

template <Fp4PvMode PvMode>
void dispatch_fp4(const Fp4Params& p, Shape shape, cudaStream_t stream) {
  switch (shape.warps * 10 + shape.stages) {
    case 42: return launch_fp4<PvMode, 4, 2>(p, stream);
    case 43: return launch_fp4<PvMode, 4, 3>(p, stream);
    case 82: return launch_fp4<PvMode, 8, 2>(p, stream);
    case 83: return launch_fp4<PvMode, 8, 3>(p, stream);
    case 84:
      if constexpr (PvMode == Fp4PvMode::fp4) return launch_fp4<PvMode, 8, 4>(p, stream);
      return launch_fp4<PvMode, 8, 2>(p, stream);
    case 123:
      if constexpr (PvMode == Fp4PvMode::fp4) return launch_fp4<PvMode, 12, 3>(p, stream);
      return launch_fp4<PvMode, 8, 2>(p, stream);
    case 124:
      if constexpr (PvMode == Fp4PvMode::fp4) return launch_fp4<PvMode, 12, 4>(p, stream);
      return launch_fp4<PvMode, 8, 2>(p, stream);
  }
  throw std::runtime_error("fp4 dense attention: unsupported shape " + std::to_string(shape.warps) + "x" +
                           std::to_string(shape.stages));
}

template <bool reuse_v_scale, bool is_tail>
__global__ void __launch_bounds__(k_prep_threads)
    scatter_dense_fp4_kernel(const __nv_bfloat16* q_src, const __nv_bfloat16* k_src, const __nv_bfloat16* v_src,
                             std::size_t row_stride, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                             const __nv_bfloat16* rope, float eps, int start_row, int count, int rows, int queries,
                             int heads, int total_heads, int head_offset, int tiles, const std::int32_t* dense_inv,
                             DenseOperands ops, __nv_bfloat16* v_bf16_tmp, float* v_peak_next) {
  tela::kernels::pdl_wait();
  __shared__ __align__(16) union {
    unsigned char v_in[tile * head_dim];
    std::uint32_t vt8[head_dim * k_vt8_stride];
  } smem_v;
  __shared__ float v_smem[4][head_dim];
  __shared__ float warp_kmax[k_prep_warps];
  __shared__ int tile_id_s;
  __shared__ int same_tile_s;

  const int blk_r0 = blockIdx.x * tile, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int len = min(tile, count - blk_r0);
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const std::size_t tail_rh = std::size_t(count) * total_heads;
  const auto* tail_base = reinterpret_cast<const std::int8_t*>(q_src);
  const float4 mean = *reinterpret_cast<const float4*>(ops.k_mean + h * head_dim + 4 * lane);
  float4 inv_vs{};
  if constexpr (reuse_v_scale) {
    const float4 vs = *reinterpret_cast<const float4*>(ops.v_scale + h * head_dim + 4 * lane);
    inv_vs = make_float4(1.f / vs.x, 1.f / vs.y, 1.f / vs.z, 1.f / vs.w);
  }

  if (tid == 0) {
    const int r_first = dense_inv[std::size_t(h) * rows + start_row + blk_r0];
    const int t0 = r_first / tile;
    const int tile_len = min(tile, rows - t0 * tile);
    tile_id_s = t0;
    same_tile_s = (len == tile_len) ? 1 : 0;
  }
  __syncthreads();
  const int t0_ref = tile_id_s;
  if (same_tile_s && tid < len) {
    const int r_chk = dense_inv[std::size_t(h) * rows + start_row + blk_r0 + tid];
    if ((r_chk / tile) != t0_ref) atomicAnd(&same_tile_s, 0);
  }
  __syncthreads();
  const bool all_same = (same_tile_s != 0);
  if constexpr (reuse_v_scale) {
    if (all_same && len < tile) {
#pragma unroll
      for (int rep = 0; rep < 2; ++rep) {
        reinterpret_cast<uint4*>(smem_v.v_in)[rep * k_prep_threads + tid] = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();
    }
  }

  float rk[k_rows_per_warp][4];
  int dst_r[k_rows_per_warp];
  float wmax = 0.f;
  float top[4] = {0.f, 0.f, 0.f, 0.f};

#pragma unroll
  for (int i = 0; i < k_rows_per_warp; ++i) {
    const int idx_in_blk = warp * k_rows_per_warp + i;
    const bool live_row = idx_in_blk < len;
    int r = -1;
    if (live_row) {
      const int local_r = blk_r0 + idx_in_blk;
      const int e = start_row + local_r;
      r = dense_inv[std::size_t(h) * rows + e];

      if (!is_tail && e < queries) {
        float qx[4];
        const std::size_t q_off = std::size_t(local_r) * row_stride + std::size_t(h) * head_dim + 4 * lane;
        unpack_bf16x4(l2::load_u32x2_cs(q_src + q_off), qx);
        apply_norm_rope(qx, q_norm, rope, eps, e, lane);
        rotate(qx, lane);
        const float amax = warp_absmax4(qx);
        const float s2 = amax > 0.f ? fmaxf(amax / k_s2_denom, 1e-12f) : 0.f;
        std::uint32_t sf0 = 0u, sf1 = 0u;
        const std::uint16_t q4 = quantize_row_128(qx, s2, sf0, sf1);
        auto* q_dst = reinterpret_cast<std::uint8_t*>(ops.q) + (std::size_t(h) * rows + r) * head_dim;
        store_row_64(q_dst, q4, lane);
        if (lane == 0) {
          *reinterpret_cast<uint2*>(q_dst + k_row_bytes) = make_uint2(sf0, sf1);
          ops.q_scale[std::size_t(h) * rows + r] = s2 * k_scale_log2;
        }
      } else if (lane == 0) {
        ops.q_scale[std::size_t(h) * rows + r] = -1.f;
      }

      const std::size_t tail_row = std::size_t(local_r) * total_heads + (head_offset + h);
      float kx[4];
      if constexpr (is_tail) {
        load_reuse_kv_part(tail_base, tail_rh, tail_row, 0, lane, kx);
      } else {
        const std::size_t k_off = std::size_t(local_r) * row_stride + std::size_t(h) * head_dim + 4 * lane;
        unpack_bf16x4(l2::load_u32x2_cs(k_src + k_off), kx);
        apply_norm_rope(kx, k_norm, rope, eps, e, lane);
      }
      kx[0] -= mean.x, kx[1] -= mean.y, kx[2] -= mean.z, kx[3] -= mean.w;
      rotate(kx, lane);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        rk[i][c] = kx[c];
        wmax = fmaxf(wmax, fabsf(kx[c]));
      }

      float v[4];
      uint2 vraw;
      if constexpr (is_tail) {
        load_reuse_kv_part(tail_base, tail_rh, tail_row, 1, lane, v);
        vraw = pack_bf16x4(v);
      } else {
        const std::size_t v_off = std::size_t(local_r) * row_stride + std::size_t(h) * head_dim + 4 * lane;
        vraw = l2::load_u32x2_cs(v_src + v_off);
        unpack_bf16x4(vraw, v);
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
      if constexpr (!reuse_v_scale) {
        *reinterpret_cast<uint2*>(v_bf16_tmp + (std::size_t(e) * heads + h) * head_dim + 4 * lane) = vraw;
      } else {
        const float c0 = fmaxf(-k_fp8_v_max, fminf(k_fp8_v_max, v[0] * inv_vs.x));
        const float c1 = fmaxf(-k_fp8_v_max, fminf(k_fp8_v_max, v[1] * inv_vs.y));
        const float c2 = fmaxf(-k_fp8_v_max, fminf(k_fp8_v_max, v[2] * inv_vs.z));
        const float c3 = fmaxf(-k_fp8_v_max, fminf(k_fp8_v_max, v[3] * inv_vs.w));
        const std::uint32_t vw = pack_e4m3(c0, c1, c2, c3);
        const int key = r % tile;
        if (all_same) {
          *reinterpret_cast<std::uint32_t*>(smem_v.v_in + key * head_dim + 4 * lane) = vw;
        } else {
          auto* v_tile = static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + (r / tile)) * (head_dim * tile);
          v_tile[(4 * lane + 0) * tile + key] = static_cast<unsigned char>(vw & 0xffu);
          v_tile[(4 * lane + 1) * tile + key] = static_cast<unsigned char>((vw >> 8) & 0xffu);
          v_tile[(4 * lane + 2) * tile + key] = static_cast<unsigned char>((vw >> 16) & 0xffu);
          v_tile[(4 * lane + 3) * tile + key] = static_cast<unsigned char>((vw >> 24) & 0xffu);
        }
      }
    } else {
      rk[i][0] = rk[i][1] = rk[i][2] = rk[i][3] = 0.f;
    }
    dst_r[i] = r;
  }

#pragma unroll
  for (int o = 16; o; o >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, o));
  if (lane == 0) warp_kmax[warp] = wmax;
  __syncthreads();

  float k_s2 = 1.f / 32.f;
  if (all_same) {
    float tmax = 0.f;
#pragma unroll
    for (int w = 0; w < k_prep_warps; ++w) tmax = fmaxf(tmax, warp_kmax[w]);
    k_s2 = tmax > 0.f ? fmaxf(tmax / k_s2_denom, 1e-12f) : 0.f;
    if (tid == 0) ops.k_tile_s2[std::size_t(h) * tiles + t0_ref] = k_s2;
  }

#pragma unroll
  for (int i = 0; i < k_rows_per_warp; ++i) {
    const int r = dst_r[i];
    if (r < 0) continue;
    const int t = r / tile, key = r % tile;
    const int slot = slot_of(key);
    if (!all_same && lane == 0) ops.k_tile_s2[std::size_t(h) * tiles + t] = k_s2;
    std::uint32_t sf0 = 0u, sf1 = 0u;
    const std::uint16_t q4 = quantize_row_128(rk[i], k_s2, sf0, sf1);
    auto* k_dst_tile = reinterpret_cast<std::uint8_t*>(ops.k) + (std::size_t(h) * tiles + t) * (tile * head_dim);
    auto* ks_dst_tile = reinterpret_cast<std::uint32_t*>(ops.k_scale) + (std::size_t(h) * tiles + t) * (2 * tile);
    store_row_64(k_dst_tile + slot * k_row_bytes, q4, lane);
    if (lane == 0) {
      ks_dst_tile[slot] = sf0;
      ks_dst_tile[tile + slot] = sf1;
    }
  }

  if constexpr (reuse_v_scale) {
    if (all_same) {
      constexpr int half_g = tile / 8;
      const int ch_v = tid & (head_dim - 1), half_v = tid >> 7;
      std::uint32_t vq[half_g];
#pragma unroll
      for (int g = 0; g < half_g; ++g) {
        const int base_i = (half_v * half_g + g) * 4;
        const std::uint32_t b0 = smem_v.v_in[(base_i + 0) * head_dim + ch_v];
        const std::uint32_t b1 = smem_v.v_in[(base_i + 1) * head_dim + ch_v];
        const std::uint32_t b2 = smem_v.v_in[(base_i + 2) * head_dim + ch_v];
        const std::uint32_t b3 = smem_v.v_in[(base_i + 3) * head_dim + ch_v];
        vq[g] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      }
      __syncthreads();
#pragma unroll
      for (int g = 0; g < half_g; ++g) smem_v.vt8[ch_v * k_vt8_stride + half_v * half_g + g] = vq[g];
      __syncthreads();
      auto* v_dst = static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + t0_ref) * (head_dim * tile);
      const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
      for (int rep = 0; rep < 2; ++rep) {
        const int ch = rep * 64 + c_sub;
        const std::uint32_t* p = smem_v.vt8 + ch * k_vt8_stride + q4 * 4;
        l2::st16<l2::Evict::first>(v_dst + ch * tile + q4 * 16, make_uint4(p[0], p[1], p[2], p[3]), pol);
      }
    }
  }

  if (warp < 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_smem[warp][4 * lane + c] = top[c];
  }
  __syncthreads();
  if (warp >= 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) v_smem[warp - 4][4 * lane + c] = fmaxf(v_smem[warp - 4][4 * lane + c], top[c]);
  }
  __syncthreads();
  if (tid < head_dim) {
    const float pk = fmaxf(fmaxf(v_smem[0][tid], v_smem[1][tid]), fmaxf(v_smem[2][tid], v_smem[3][tid]));
    const unsigned int bits = __float_as_uint(pk);
    if (bits > 0u) atomicMax(reinterpret_cast<unsigned int*>(v_peak_next + h * head_dim + tid), bits);
  }
  tela::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(k_prep_threads)
    pad_last_tile_fp4_kernel(int rows, int tiles, DenseOperands ops) {
  tela::kernels::pdl_wait();
  const int h = blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t = tiles - 1;
  const int rem = rows - t * tile;
  auto* k_dst_tile = reinterpret_cast<std::uint8_t*>(ops.k) + (std::size_t(h) * tiles + t) * (tile * head_dim);
  auto* ks_dst_tile = reinterpret_cast<std::uint32_t*>(ops.k_scale) + (std::size_t(h) * tiles + t) * (2 * tile);
  auto* v_dst_tile = static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + t) * (head_dim * tile);
  for (int key = rem + warp; key < tile; key += k_prep_warps) {
    const int slot = slot_of(key);
    store_row_64(k_dst_tile + slot * k_row_bytes, 0u, lane);
    if (lane == 0) {
      ks_dst_tile[slot] = 0u;
      ks_dst_tile[tile + slot] = 0u;
    }
    v_dst_tile[(4 * lane + 0) * tile + key] = 0u;
    v_dst_tile[(4 * lane + 1) * tile + key] = 0u;
    v_dst_tile[(4 * lane + 2) * tile + key] = 0u;
    v_dst_tile[(4 * lane + 3) * tile + key] = 0u;
  }
  tela::kernels::pdl_launch_dependents();
}

}

Shape pick_fp4_shape_120a(const Device& device, Fp4PvMode pv_mode) {
  if (pv_mode == Fp4PvMode::fp4) {
    if (device.smem_per_sm >= fp4_smem_bytes<Fp4PvMode::fp4, 12, 4> + 1024) return Shape{12, 4};
    return device.smem_per_sm >= fp4_smem_bytes<Fp4PvMode::fp4, 12, 3> + 1024 ? Shape{12, 3} : Shape{8, 3};
  }
  if (device.smem_per_sm >= 2 * (fp4_smem_bytes<Fp4PvMode::fp8, 8, 2> + 1024)) return Shape{8, 2};
  return device.smem_per_sm >= fp4_smem_bytes<Fp4PvMode::fp8, 8, 3> + 1024 ? Shape{8, 3} : Shape{4, 3};
}

void prepare_dense_fp4_120a(const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                            Fp4PvMode pv_mode, cudaStream_t stream) {
  if (!ptx::device_has_fp4()) throw std::runtime_error("mma_fp4 requires Blackwell (sm_120 / sm_121)");
  const int tiles = div_up(rows, tile);
  const int k_stride = tiles > k_sample_target ? std::max(1, tiles / k_sample_target) : 1;
  const dim3 grid(heads, tiles);
  const bool pdl = tela::kernels::device_supports_pdl();
  float* v_sum_tiles = pv_mode == Fp4PvMode::fp4 ? static_cast<float*>(ops.v) : nullptr;
  CUDA_CHECK(tela::kernels::pdl_launch(sum_kv_fp4_kernel, grid, dim3(k_prep_threads), 0, stream, pdl, src, order, rows,
                                       tiles, k_stride, ops, v_sum_tiles));
  if (pv_mode == Fp4PvMode::fp4) {
    CUDA_CHECK(tela::kernels::pdl_launch(reduce_kv_fp4_kernel<Fp4PvMode::fp4>, dim3(heads), dim3(head_dim), 0, stream,
                                         pdl, rows, tiles, k_stride, src.input == Input::centred, ops, v_sum_tiles));
    CUDA_CHECK(tela::kernels::pdl_launch(quantize_kv_fp4_kernel<Fp4PvMode::fp4>, grid, dim3(k_prep_threads), 0, stream,
                                         pdl, src, order, rows, tiles, ops));
  } else {
    CUDA_CHECK(tela::kernels::pdl_launch(reduce_kv_fp4_kernel<Fp4PvMode::fp8>, dim3(heads), dim3(head_dim), 0, stream,
                                         pdl, rows, tiles, k_stride, src.input == Input::centred, ops, nullptr));
    CUDA_CHECK(tela::kernels::pdl_launch(quantize_kv_fp4_kernel<Fp4PvMode::fp8>, grid, dim3(k_prep_threads), 0, stream,
                                         pdl, src, order, rows, tiles, ops));
  }
}

void scatter_dense_fp4_120a(const __nv_bfloat16* q_src, const __nv_bfloat16* k_src, const __nv_bfloat16* v_src,
                            std::size_t row_stride, const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                            const __nv_bfloat16* rope, float eps, int start_row, int count, int rows, int queries,
                            int heads, int total_heads, int head_offset, int tiles, const std::int32_t* dense_inv,
                            const DenseOperands& ops, __nv_bfloat16* v_bf16_tmp, float* v_peak_next,
                            bool reuse_v_scale, bool is_tail, cudaStream_t stream) {
  if (!ptx::device_has_fp4()) throw std::runtime_error("mma_fp4 requires Blackwell (sm_120 / sm_121)");
  const dim3 grid(div_up(count, tile), heads);
  const bool pdl = tela::kernels::device_supports_pdl();
  auto go = [&](auto reuse_tag, auto tail_tag) {
    CUDA_CHECK(tela::kernels::pdl_launch(
        scatter_dense_fp4_kernel<decltype(reuse_tag)::value, decltype(tail_tag)::value>, grid, dim3(k_prep_threads), 0,
        stream, pdl, q_src, k_src, v_src, row_stride, q_norm, k_norm, rope, eps, start_row, count, rows, queries, heads,
        total_heads, head_offset, tiles, dense_inv, ops, v_bf16_tmp, v_peak_next));
  };
  if (reuse_v_scale) {
    if (is_tail) go(std::true_type{}, std::true_type{});
    else go(std::true_type{}, std::false_type{});
  } else {
    if (is_tail) go(std::false_type{}, std::true_type{});
    else go(std::false_type{}, std::false_type{});
  }
}

void pad_last_tile_fp4_120a(int rows, int heads, int tiles, const DenseOperands& ops, cudaStream_t stream) {
  if (!ptx::device_has_fp4()) throw std::runtime_error("mma_fp4 requires Blackwell (sm_120 / sm_121)");
  CUDA_CHECK(tela::kernels::pdl_launch(pad_last_tile_fp4_kernel, dim3(heads), dim3(k_prep_threads), 0, stream,
                                       tela::kernels::device_supports_pdl(), rows, tiles, ops));
}

void repack_dense_int8_to_fp4_120a(const DenseOperands&, int, int, cudaStream_t) {
  throw std::runtime_error("repack_dense_int8_to_fp4_120a is removed; use direct scatter_dense_fp4_120a");
}

void run_dense_fp4_120a(const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                        Shape shape, Fp4PvMode pv_mode, __nv_bfloat16* out, cudaStream_t stream, int out_heads,
                        int kv_rows) {
  if (!ptx::device_has_fp4()) throw std::runtime_error("mma_fp4 requires Blackwell (sm_120 / sm_121)");
  const int eff_out_heads = out_heads > 0 ? out_heads : heads;
  const int eff_kv = kv_rows > 0 ? kv_rows : rows;
  const Fp4Params params{src, order, ops, rows, eff_kv, div_up(eff_kv, tile), heads, eff_out_heads, out, k_pv_tau,
                         nullptr, 0, 0, {}};
  if (pv_mode == Fp4PvMode::fp4) dispatch_fp4<Fp4PvMode::fp4>(params, shape, stream);
  else dispatch_fp4<Fp4PvMode::fp8>(params, shape, stream);
}

}
