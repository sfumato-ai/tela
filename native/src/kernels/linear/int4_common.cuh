// Shared SVDQuant W4A4 constants, Walsh-Hadamard + INT4 quantize helpers, PTX tensor-core primitives, and internal launch declarations.
#pragma once

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/input.cuh"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace h3::linear::int4::detail {

inline constexpr unsigned kAllLanes = 0xffffffffu;
inline constexpr int kBM = 128;
inline constexpr int kBN = 128;
inline constexpr int kBK = 128;  // 64 bytes/row = 4 x 16B chunks (half of group-256, 1 group-128, or 2 group-64)
inline constexpr int kStages = 2;
inline constexpr int kThreads = 128;  // 4 warps: 2 along M (WM=64), 2 along N (WN=64); 2 CTAs/SM
inline constexpr int kRankTile = 64;
inline constexpr int kSwizzleGroup = 8;

enum class EpilogueKind : std::uint8_t { Plain, Gate, DualSwiGLU };

inline int align_stride(int rows) { return round_up(rows, 8); }

struct Bump {
  std::uint8_t* base;
  std::size_t off = 0;

  template <class T>
  T* take(std::size_t count) {
    void* ptr = base + off;
    off = round_up(off + count * sizeof(T), std::size_t(128));
    return static_cast<T*>(ptr);
  }
};

template <class Kernel>
inline int configure_smem(Kernel kernel, std::size_t bytes, std::atomic<std::uint64_t>& configured_mask) {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const std::uint64_t bit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
  if (bit == 0 || (configured_mask.load(std::memory_order_relaxed) & bit) == 0) {
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    if (bit != 0) configured_mask.fetch_or(bit, std::memory_order_relaxed);
  }
  return dev;
}

__device__ __forceinline__ void hadamard_local8(float (&v)[8]) {
  const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  const float a4 = v[4] + v[5], a5 = v[4] - v[5], a6 = v[6] + v[7], a7 = v[6] - v[7];
  const float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
  const float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;
  v[0] = b0 + b4; v[4] = b0 - b4;
  v[1] = b1 + b5; v[5] = b1 - b5;
  v[2] = b2 + b6; v[6] = b2 - b6;
  v[3] = b3 + b7; v[7] = b3 - b7;
}

template <int GroupSize>
__device__ __forceinline__ unsigned subgroup_mask() {
  const unsigned lane_id = threadIdx.x & 31u;
  if constexpr (GroupSize == 256) return kAllLanes;
  else if constexpr (GroupSize == 128) return 0xffffu << (lane_id & 16u);
  else return 0xffu << (lane_id & 24u);
}

template <int GroupSize>
__device__ __forceinline__ void walsh_hadamard(float (&v)[8], int lane_in_grp) {
  static_assert(GroupSize == 64 || GroupSize == 128 || GroupSize == 256);
  // Bits 0..2 run in registers (0 shuffles); bits 3..5 (H_64), 3..6 (H_128), or 3..7 (H_256) via __shfl_xor_sync.
  hadamard_local8(v);
  const unsigned grp_mask = subgroup_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 256) ? 16 : ((GroupSize == 128) ? 8 : 4);
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) {
    const bool neg = (lane_in_grp & mask) != 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = __shfl_xor_sync(grp_mask, v[j], mask);
      v[j] = neg ? (p - v[j]) : (v[j] + p);
    }
  }
  constexpr float kNorm = (GroupSize == 256) ? 0.0625f : ((GroupSize == 128) ? 0.08838834764831845f : 0.125f);
#pragma unroll
  for (int j = 0; j < 8; ++j) v[j] *= kNorm;
}

template <int GroupSize>
__device__ __forceinline__ std::uint32_t quantize_group_pack(const float (&v)[8], float clip_ratio,
                                                                    __half& scale_out) {
  float pmax = 0.f, nmax = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    pmax = fmaxf(pmax, v[j]);
    nmax = fmaxf(nmax, -v[j]);
  }
  const unsigned grp_mask = subgroup_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 256) ? 16 : ((GroupSize == 128) ? 8 : 4);
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) {
    pmax = fmaxf(pmax, __shfl_xor_sync(grp_mask, pmax, mask));
    nmax = fmaxf(nmax, __shfl_xor_sync(grp_mask, nmax, mask));
  }
  float s_raw = fmaxf(pmax * (1.f / 7.f), nmax * (1.f / 8.f)) * clip_ratio;
  s_raw = fminf(fmaxf(s_raw, 1e-7f), 65504.f);
  const __half s_h = __float2half_rn(s_raw);
  scale_out = s_h;
  const float inv_s = 1.f / __half2float(s_h);

  // Bit-exact CVT-free IEEE-754 round-to-nearest-even via 1.5 * 2^23 (0x4B400000): low 4 bits of
  // float(x + 12582912.0f) equal two's-complement s4(rint(x)) for x in [-8, 7], avoiding XU F2I stalls.
  std::uint32_t packed = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float clamped = fminf(fmaxf(v[j] * inv_s, -8.f), 7.f);
    const std::uint32_t q = __float_as_uint(__fadd_rn(clamped, 12582912.0f)) & 0xFu;
    packed |= (q << (4 * j));
  }
  return packed;
}

__device__ __forceinline__ void pack_bf16_8(const float (&v)[8], uint4& raw) {
  __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) pairs[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
}

__device__ __forceinline__ void load_floats8(const float* p, float (&v)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0];
  const float4 b = reinterpret_cast<const float4*>(p)[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

__device__ __forceinline__ int find_mod(const norm::Range* ranges, int count, int row) {
  for (int i = 0; i < count; ++i) {
    if (row >= ranges[i].begin && row < ranges[i].end) return ranges[i].mod;
  }
  return 0;
}

__device__ __forceinline__ void load_inv_smooth(const __nv_bfloat16* __restrict__ smooth, int offset, float (&inv_sm)[8]) {
  if (smooth) {
    float sm[8];
    unpack_bf16(*reinterpret_cast<const uint4*>(smooth + offset), sm);
#pragma unroll
    for (int j = 0; j < 8; ++j) inv_sm[j] = 1.f / sm[j];
  } else {
#pragma unroll
    for (int j = 0; j < 8; ++j) inv_sm[j] = 1.f;
  }
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
  const std::uint32_t smem_addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void ldmatrix_x2(std::uint32_t& r0, std::uint32_t& r1, const void* smem_ptr) {
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2,
                                                   std::uint32_t& r3, const void* smem_ptr) {
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}

__device__ __forceinline__ void mma_s4_m16n8k64_zero(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                            std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                            std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                            std::uint32_t b1) {
  const std::int32_t z = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}

__device__ __forceinline__ void mma_s4_m16n8k64_acc(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                           std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                           std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                           std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.satfinite.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                                         std::uint32_t a0, std::uint32_t a1, std::uint32_t a2,
                                                         std::uint32_t a3, std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8_m16n8k32_zero(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                     std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                     std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                     std::uint32_t b1) {
  const std::int32_t z = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z), "r"(z), "r"(z), "r"(z));
}

__device__ __forceinline__ void mma_s8_m16n8k32_acc(std::int32_t& d0, std::int32_t& d1, std::int32_t& d2,
                                                    std::int32_t& d3, std::uint32_t a0, std::uint32_t a1,
                                                    std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                                    std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 9-instruction SWAR signed 4-bit -> signed 8-bit unpack of 8 consecutive nibbles [n0..n7] into two uint32_t words.
__device__ __forceinline__ void unpack_s4x8_to_s8x8(std::uint32_t w, std::uint32_t& out_lo, std::uint32_t& out_hi) {
  const std::uint32_t w_hi = w >> 4;
  const std::uint32_t even = w & 0x0F0F0F0Fu;
  const std::uint32_t odd = w_hi & 0x0F0F0F0Fu;
  const std::uint32_t se_even = (w & 0x08080808u) * 30u + even;
  const std::uint32_t se_odd = (w_hi & 0x08080808u) * 30u + odd;
  out_lo = __byte_perm(se_even, se_odd, 0x5140u);
  out_hi = __byte_perm(se_even, se_odd, 0x7362u);
}

__device__ __forceinline__ int swizzle64_offset(int row, int chunk) {
  return (row * 4 + (chunk ^ ((row >> 1) & 3))) * 16;
}

__device__ __forceinline__ int swizzle128_offset(int row, int chunk) {
  return (row * 8 + (chunk ^ (row & 7))) * 16;
}

__device__ __forceinline__ int swz_bf16_64(int row, int col_bf16) {
  const int c = col_bf16 >> 3;
  return row * 64 + ((c ^ (row & 7)) << 3);
}

__device__ __forceinline__ int swz_bf16_128(int row, int col_bf16) {
  const int c = col_bf16 >> 3;
  return row * 128 + ((c ^ (row & 7)) << 3);
}

__device__ __forceinline__ void map_cta_swizzle(int linear_cta, int m_tiles, int n_tiles, bool n_serpentine,
                                                       int& tile_m, int& tile_n) {
  if (n_serpentine) {
    // Small-L2 GPUs (6 MiB) prefer N-grouped serpentine order to keep B weights hot across M-tiles.
    const int group_ctas = kSwizzleGroup * m_tiles;
    const int group_id = linear_cta / group_ctas;
    const int first_n = group_id * kSwizzleGroup;
    const int gn = min(kSwizzleGroup, n_tiles - first_n);
    const int in_group = linear_cta - group_id * group_ctas;
    tile_n = first_n + (in_group % gn);
    tile_m = in_group / gn;
    if (group_id & 1) tile_m = m_tiles - 1 - tile_m;
  } else {
    const int group_ctas = kSwizzleGroup * n_tiles;
    const int group_id = linear_cta / group_ctas;
    const int first_m = group_id * kSwizzleGroup;
    const int gm = min(kSwizzleGroup, m_tiles - first_m);
    const int in_group = linear_cta - group_id * group_ctas;
    tile_m = first_m + (in_group % gm);
    tile_n = in_group / gm;
  }
}

// Shared rank-32 BF16 lora_down MMA epilogue writing deterministic split-K FP32 partials [tg, M, 32] (8 warps, BM=128).
__device__ __forceinline__ void epilogue_lora_down_r32(const __nv_bfloat16* sX0, const __nv_bfloat16* sX1,
                                                       const __nv_bfloat16* sL0, const __nv_bfloat16* sL1,
                                                       float* fc2_lora_t_f32, int M, int bm, int tg, int warp,
                                                       int lane) {
  constexpr int kR32 = 32;
  const int lwm = warp >> 1, lwn = warp & 1, gid = lane >> 2, t4 = lane & 3;
  const int b_r = lwn * 16 + (lane & 7) + ((lane & 16) >> 1);
  const int b_c = ((lane >> 3) & 1) << 3;
  float lacc[2][2][4] = {{{0.f}}};
#pragma unroll
  for (int half_k = 0; half_k < 2; ++half_k) {
    const __nv_bfloat16* sXh = (half_k == 0) ? sX0 : sX1;
    const __nv_bfloat16* sLh = (half_k == 0) ? sL0 : sL1;
#pragma unroll 1
    for (int ks = 0; ks < 8; ++ks) {
      std::uint32_t a0[2], a1[2], a2[2], a3[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const int ar = lwm * 32 + mi * 16 + (lane & 15);
        const int ac = ks * 16 + ((lane >> 4) << 3);
        ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &sXh[swz_bf16_128(ar, ac)]);
      }
      std::uint32_t b00, b10, b01, b11;
      ldmatrix_x4(b00, b10, b01, b11, &sLh[swz_bf16_128(b_r, ks * 16 + b_c)]);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        mma_bf16_m16n8k16(lacc[mi][0][0], lacc[mi][0][1], lacc[mi][0][2], lacc[mi][0][3], a0[mi], a1[mi], a2[mi], a3[mi], b00, b10);
        mma_bf16_m16n8k16(lacc[mi][1][0], lacc[mi][1][1], lacc[mi][1][2], lacc[mi][1][3], a0[mi], a1[mi], a2[mi], a3[mi], b01, b11);
      }
    }
  }
  float* part_base = fc2_lora_t_f32 + std::size_t(tg) * std::size_t(M) * kR32;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int r0 = bm + lwm * 32 + mi * 16 + gid, r1 = r0 + 8;
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int c0 = lwn * 16 + ni * 8 + t4 * 2;
      if (r0 < M) *reinterpret_cast<float2*>(part_base + std::size_t(r0) * kR32 + c0) = make_float2(lacc[mi][ni][0], lacc[mi][ni][1]);
      if (r1 < M) *reinterpret_cast<float2*>(part_base + std::size_t(r1) * kR32 + c0) = make_float2(lacc[mi][ni][2], lacc[mi][ni][3]);
    }
  }
}

bool use_n_serpentine_swizzle(int dev);
void run_lora_down(const __nv_bfloat16* x_bf16, const Weight& w, int rows, __nv_bfloat16* lora_t, cudaStream_t stream);
void launch_reduce_lora_t_r32(const float* partials, __nv_bfloat16* dst, int rows, int g_tiles, cudaStream_t stream);

template <EpilogueKind Epilogue>
void launch_gemm(const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate, cudaStream_t stream);

}  // namespace h3::linear::int4::detail

namespace h3::linear::w4a8::detail {

using namespace int4::detail;

inline constexpr int kBM = 128;
inline constexpr int kBN = 256;
inline constexpr int kBK = 64;
inline constexpr int kThreads = 256;  // 8 warps: 2 along M (WM=64), 4 along N (WN=64)

// 59,648 B <= 65,536 B: stays in the 64 KB SMEM / 64 KB L1 carveout on sm_89 and fits SwiGLU (+32.25 KB) in 92 KB.
struct SmemMain {
  alignas(128) std::int8_t A[3][kBM * kBK];     // 24,576 B (3-stage cp.async, swizzle64_offset)
  alignas(128) std::int8_t B_s8[2][kBN * kBK];  // 32,768 B (2-stage unpacked via interleaved LDG->SWAR->STS)
  alignas(128) __half sA[3][kBM];               //    768 B (3-stage cp.async activation group scales)
  alignas(128) __half sB[3][kBN];               //  1,536 B (3-stage cp.async weight group scales)
};

__device__ __forceinline__ void cp_async_l2(void* smem_ptr, const void* gmem_ptr, bool pred) {
  const std::uint32_t addr = static_cast<std::uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const int src_size = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ std::size_t wide_off(int row, int stride, int col) {
  std::size_t out;
  asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(out) : "r"(std::uint32_t(row)), "r"(std::uint32_t(stride)), "l"(std::size_t(col)));
  return out;
}

// Bit-exact float(d) * (1/64) via IEEE-754 magic 1.5*2^17 (0x48400000): zero I2FP XU ops, max |d/64|=4064 << FP16 max.
__device__ __forceinline__ float i32_div64(std::int32_t d) {
  return __uint_as_float(0x48400000u + static_cast<std::uint32_t>(d)) - 196608.0f;
}

__device__ __forceinline__ void unpack_store_16(std::uint32_t w0, std::uint32_t w1, std::int8_t* dst) {
  uint4 u;
  unpack_s4x8_to_s8x8(w0, u.x, u.y);
  unpack_s4x8_to_s8x8(w1, u.z, u.w);
  *reinterpret_cast<uint4*>(dst) = u;
}

// N-serpentine CTA order keeps B weights hot in L2 (4 N-tiles on 6 MiB sm_86, 8 N-tiles on 72 MiB sm_89).
__device__ __forceinline__ void map_cta(int linear_cta, int m_tiles, int n_tiles, bool small_l2, int& tm, int& tn) {
  const int grp_n = small_l2 ? 4 : 8;
  const int group_ctas = grp_n * m_tiles;
  const int gid = linear_cta / group_ctas;
  const int first_n = gid * grp_n;
  const int gn = min(grp_n, n_tiles - first_n);
  const int in = linear_cta - gid * group_ctas;
  tn = first_n + (in % gn);
  tm = in / gn;
  if (gid & 1) tm = m_tiles - 1 - tm;
}

template <bool IsDualSwiGLU>
__device__ __forceinline__ int map_n_row(int bn, int n_half, int r) {
  if constexpr (IsDualSwiGLU) return (r < 128) ? (bn + r) : (n_half + bn + (r - 128));
  else return bn + r;
}

template <bool IsDualSwiGLU>
__device__ __forceinline__ bool valid_n_row(int bn, int N, int n_half, int r) {
  if constexpr (IsDualSwiGLU) return (r < 128) ? (bn + r < n_half) : (bn + (r - 128) < n_half);
  else return (bn + r) < N;
}

template <bool IsDualSwiGLU>
__device__ __forceinline__ int warp_n_base(int wn, int ni) {
  if constexpr (IsDualSwiGLU) return (ni < 4) ? (wn * 32 + ni * 8) : (128 + wn * 32 + (ni - 4) * 8);
  else return wn * 64 + ni * 8;
}

template <bool IsDualSwiGLU>
__device__ __forceinline__ constexpr int b_ni2_delta(int ni2) {
  if constexpr (IsDualSwiGLU) return (ni2 < 2) ? (ni2 * 1024) : (8192 + (ni2 - 2) * 1024);
  else return ni2 * 1024;
}

// Shared 3-stage W4A8 mainloop: no B_s4 SMEM, single barrier before ks=1, interleaved unpack, overlapped HFMA2 rescale.
template <bool IsDualSwiGLU, int GroupSize>
__device__ __forceinline__ void run_mainloop(SmemMain& sm, const std::int8_t* q_x, const __half* s_x,
                                             const std::uint8_t* q_w, const __half* w_scale, int M, int N, int K,
                                             int s_x_stride, int bm, int bn, float (&acc)[4][8][4]) {
  static_assert(GroupSize == 64 || GroupSize == 128 || GroupSize == 256);
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  const int gid = lane >> 2, t4 = lane & 3;
  const int n_half = N >> 1, k_bytes = K >> 1;
  constexpr int kTilesPerGroup = GroupSize / kBK;
  const int num_k_tiles = K >> 6;
  const int num_groups = K / GroupSize;

  const int a_r0 = tid >> 2, a_c = tid & 3;
  const int a_sm0 = swizzle64_offset(a_r0, a_c);
  const int b_r0 = tid >> 1, b_h = tid & 1;
  const int bs8_0a = swizzle64_offset(b_r0, b_h * 2);
  const std::uint32_t vmask = ((bm + a_r0 < M) ? 1u : 0u) | ((bm + a_r0 + 64 < M) ? 2u : 0u) |
                              (valid_n_row<IsDualSwiGLU>(bn, N, n_half, b_r0) ? 4u : 0u) |
                              (valid_n_row<IsDualSwiGLU>(bn, N, n_half, b_r0 + 128) ? 8u : 0u);

  const int a_off0 = swizzle64_offset(wm * 64 + (lane & 15), lane >> 4);
  const int b_off0 = swizzle64_offset(warp_n_base<IsDualSwiGLU>(wn, 0) + (lane & 7) + ((lane & 16) >> 1), (lane >> 3) & 1);

  auto issue_a = [&](int kt, int st) {
    const int k_col = kt * kBK + a_c * 16;
    const int ar0 = min(bm + a_r0, M - 1), ar1 = min(bm + a_r0 + 64, M - 1);
    cp_async_l2(sm.A[st] + a_sm0, q_x + wide_off(ar0, K, k_col), (vmask & 1u) != 0);
    cp_async_l2(sm.A[st] + a_sm0 + 4096, q_x + wide_off(ar1, K, k_col), (vmask & 2u) != 0);
    cp_async_commit();
  };
  auto issue_scales = [&](int g, int sst) {
    if (tid < 16) {
      const int r = tid * 8;
      const bool pred = (bm + r) < M;
      cp_async_l2(&sm.sA[sst][r], s_x + wide_off(g, s_x_stride, pred ? (bm + r) : 0), pred);
    } else if (tid < 48) {
      const int r = (tid - 16) * 8;
      const bool pred = valid_n_row<IsDualSwiGLU>(bn, N, n_half, r);
      const int gr = map_n_row<IsDualSwiGLU>(bn, n_half, r);
      cp_async_l2(&sm.sB[sst][r], w_scale + wide_off(g, N, pred ? gr : 0), pred);
    }
  };
  auto load_b = [&](int kt, uint4& p0, uint4& p1) {
    const int k_col = kt * 32 + b_h * 16;
    const int br0 = min(map_n_row<IsDualSwiGLU>(bn, n_half, b_r0), N - 1);
    const int br1 = min(map_n_row<IsDualSwiGLU>(bn, n_half, b_r0 + 128), N - 1);
    p0 = (vmask & 4u) ? __ldg(reinterpret_cast<const uint4*>(q_w + wide_off(br0, k_bytes, k_col))) : make_uint4(0, 0, 0, 0);
    p1 = (vmask & 8u) ? __ldg(reinterpret_cast<const uint4*>(q_w + wide_off(br1, k_bytes, k_col))) : make_uint4(0, 0, 0, 0);
  };

  __half2 acc_h2[4][8][2];
  const __half2 h2_zero = __floats2half2_rn(0.f, 0.f);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) acc_h2[mi][ni][0] = acc_h2[mi][ni][1] = h2_zero;

  issue_scales(0, 0);
  issue_a(0, 0);
  uint4 bp0, bp1;
  load_b(0, bp0, bp1);
  if (num_k_tiles > 1) issue_a(1, 1);
  else cp_async_commit();
  unpack_store_16(bp0.x, bp0.y, sm.B_s8[0] + bs8_0a);
  unpack_store_16(bp0.z, bp0.w, sm.B_s8[0] + (bs8_0a ^ 16));
  unpack_store_16(bp1.x, bp1.y, sm.B_s8[0] + bs8_0a + 8192);
  unpack_store_16(bp1.z, bp1.w, sm.B_s8[0] + ((bs8_0a + 8192) ^ 16));
  if (num_k_tiles > 1) load_b(1, bp0, bp1);
  cp_async_wait<1>();
  __syncthreads();

  std::uint32_t fa[4][4], fb[4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    ldmatrix_x4(fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], sm.A[0] + a_off0 + mi * 1024);
#pragma unroll
  for (int ni2 = 0; ni2 < 4; ++ni2)
    ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3], sm.B_s8[0] + b_off0 + b_ni2_delta<IsDualSwiGLU>(ni2));

  std::int32_t d[4][8][4];
  int st_a = 0, sst = 0;

#pragma unroll 1
  for (int g = 0; g < num_groups; ++g) {
    const int sst_nxt = (sst == 2) ? 0 : (sst + 1);

    auto rescale_ni2 = [&](int p_ni2, const __half2 (&sx_p)[4]) {
      const int p0 = p_ni2 * 2, p1 = p0 + 1;
      const __half2 sw0 = *reinterpret_cast<const __half2*>(&sm.sB[sst][warp_n_base<IsDualSwiGLU>(wn, p0) + t4 * 2]);
      const __half2 sw1 = *reinterpret_cast<const __half2*>(&sm.sB[sst][warp_n_base<IsDualSwiGLU>(wn, p1) + t4 * 2]);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        const __half2 s0 = __half2half2(__low2half(sx_p[mi]));
        const __half2 s1 = __half2half2(__high2half(sx_p[mi]));
        acc_h2[mi][p0][0] = __hfma2(__hmul2(__floats2half2_rn(i32_div64(d[mi][p0][0]), i32_div64(d[mi][p0][1])), sw0), s0, acc_h2[mi][p0][0]);
        acc_h2[mi][p0][1] = __hfma2(__hmul2(__floats2half2_rn(i32_div64(d[mi][p0][2]), i32_div64(d[mi][p0][3])), sw0), s1, acc_h2[mi][p0][1]);
        acc_h2[mi][p1][0] = __hfma2(__hmul2(__floats2half2_rn(i32_div64(d[mi][p1][0]), i32_div64(d[mi][p1][1])), sw1), s0, acc_h2[mi][p1][0]);
        acc_h2[mi][p1][1] = __hfma2(__hmul2(__floats2half2_rn(i32_div64(d[mi][p1][2]), i32_div64(d[mi][p1][3])), sw1), s1, acc_h2[mi][p1][1]);
      }
    };

#pragma unroll
    for (int sub = 0; sub < kTilesPerGroup; ++sub) {
      const int kt = g * kTilesPerGroup + sub;
      const int st_b = kt & 1;
      const int st_a_nxt = (st_a == 2) ? 0 : (st_a + 1);
      const int st_a_iss = (st_a_nxt == 2) ? 0 : (st_a_nxt + 1);
      const std::int8_t* sA = sm.A[st_a];
      const std::int8_t* sB = sm.B_s8[st_b];
      std::int8_t* dstB = sm.B_s8[st_b ^ 1];

      // Issue A[kt+2] (and next group scales) at start of ks=0: st_a_iss has been free since the prior barrier.
      if (sub == 0 && g + 1 < num_groups) issue_scales(g + 1, sst_nxt);
      if (kt + 2 < num_k_tiles) issue_a(kt + 2, st_a_iss);
      else cp_async_commit();

      // ks=0: 32 IMMAs with serpentine mi reuse, in-place reload for ks=1, and interleaved B_s4[kt+1] unpack.
#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int n0 = ni2 * 2, n1 = n0 + 1;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int m = (ni2 & 1) ? (3 - mi) : mi;
          if (sub == 0) {
            mma_s8_m16n8k32_zero(d[m][n0][0], d[m][n0][1], d[m][n0][2], d[m][n0][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1]);
            mma_s8_m16n8k32_zero(d[m][n1][0], d[m][n1][1], d[m][n1][2], d[m][n1][3],
                                 fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3]);
          } else {
            mma_s8_m16n8k32_acc(d[m][n0][0], d[m][n0][1], d[m][n0][2], d[m][n0][3],
                                fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1]);
            mma_s8_m16n8k32_acc(d[m][n1][0], d[m][n1][1], d[m][n1][2], d[m][n1][3],
                                fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3]);
          }
          if (ni2 == 3) ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA + (a_off0 ^ 32) + m * 1024);
        }
        ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3], sB + (b_off0 ^ 32) + b_ni2_delta<IsDualSwiGLU>(ni2));
        if (kt + 1 < num_k_tiles) {
          if (ni2 == 0) unpack_store_16(bp0.x, bp0.y, dstB + bs8_0a);
          else if (ni2 == 1) unpack_store_16(bp0.z, bp0.w, dstB + (bs8_0a ^ 16));
          else if (ni2 == 2) unpack_store_16(bp1.x, bp1.y, dstB + bs8_0a + 8192);
          else unpack_store_16(bp1.z, bp1.w, dstB + ((bs8_0a + 8192) ^ 16));
        }
      }

      if (kt + 2 < num_k_tiles) load_b(kt + 2, bp0, bp1);
      cp_async_wait<1>();
      __syncthreads();

      const std::int8_t* sA_n = sm.A[st_a_nxt];
      const std::int8_t* sB_n = sm.B_s8[st_b ^ 1];

      // ks=1: pure register IMMAs, in-place prefetch for next tile ks=0, and overlapped rescale on the last sub-tile.
      __half2 sx_p[4];
      if (sub == kTilesPerGroup - 1) {
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int r0 = wm * 64 + mi * 16 + gid;
          sx_p[mi] = __halves2half2(sm.sA[sst][r0], sm.sA[sst][r0 + 8]);
        }
      }
#pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        const int n0 = ni2 * 2, n1 = n0 + 1;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          const int m = (ni2 & 1) ? (3 - mi) : mi;
          mma_s8_m16n8k32_acc(d[m][n0][0], d[m][n0][1], d[m][n0][2], d[m][n0][3],
                              fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][0], fb[ni2][1]);
          mma_s8_m16n8k32_acc(d[m][n1][0], d[m][n1][1], d[m][n1][2], d[m][n1][3],
                              fa[m][0], fa[m][1], fa[m][2], fa[m][3], fb[ni2][2], fb[ni2][3]);
          if (ni2 == 3 && kt + 1 < num_k_tiles)
            ldmatrix_x4(fa[m][0], fa[m][1], fa[m][2], fa[m][3], sA_n + a_off0 + m * 1024);
        }
        if (kt + 1 < num_k_tiles)
          ldmatrix_x4(fb[ni2][0], fb[ni2][1], fb[ni2][2], fb[ni2][3], sB_n + b_off0 + b_ni2_delta<IsDualSwiGLU>(ni2));
        if (sub == kTilesPerGroup - 1 && ni2 > 0) rescale_ni2(ni2 - 1, sx_p);
      }
      if (sub == kTilesPerGroup - 1) rescale_ni2(3, sx_p);
      st_a = st_a_nxt;
    }
    sst = sst_nxt;
  }
  cp_async_wait<0>();
  __syncthreads();

#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const float2 f01 = __half22float2(acc_h2[mi][ni][0]);
      const float2 f23 = __half22float2(acc_h2[mi][ni][1]);
      acc[mi][ni][0] = f01.x * 64.f; acc[mi][ni][1] = f01.y * 64.f;
      acc[mi][ni][2] = f23.x * 64.f; acc[mi][ni][3] = f23.y * 64.f;
    }
}

// Shared rank-32 BF16 SVD epilogue: acc += T[128, 32] @ Lup[256, 32]^T using first 24 KB of SMEM.
template <bool IsDualSwiGLU>
__device__ __forceinline__ void add_svd_r32(std::uint8_t* smem_raw, const __nv_bfloat16* lora_t,
                                            const __nv_bfloat16* lora_up, int M, int N, int bm, int bn,
                                            float (&acc)[4][8][4]) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 2, wn = warp & 3;
  const int n_half = N >> 1;
  std::uint8_t* sT = smem_raw;
  std::uint8_t* sL = smem_raw + 8192;

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = tid + it * kThreads, row = idx >> 2, chunk = idx & 3;
    const int g_row = bm + row;
    cp_async_cg_16(sT + swizzle64_offset(row, chunk), lora_t + std::size_t(min(g_row, M - 1)) * 32 + chunk * 8,
                   g_row < M);
  }
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * kThreads, row = idx >> 2, chunk = idx & 3;
    const int g_row = map_n_row<IsDualSwiGLU>(bn, n_half, row);
    cp_async_cg_16(sL + swizzle64_offset(row, chunk), lora_up + std::size_t(min(g_row, N - 1)) * 32 + chunk * 8,
                   valid_n_row<IsDualSwiGLU>(bn, N, n_half, row));
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    std::uint32_t ta[4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int ra = wm * 64 + mi * 16 + (lane & 15);
      ldmatrix_x4(ta[mi][0], ta[mi][1], ta[mi][2], ta[mi][3], sT + swizzle64_offset(ra, ks * 2 + (lane >> 4)));
    }
#pragma unroll
    for (int ni2 = 0; ni2 < 4; ++ni2) {
      const int b_base = warp_n_base<IsDualSwiGLU>(wn, ni2 * 2);
      const int br = b_base + (lane & 7) + ((lane & 16) >> 1);
      std::uint32_t lb00, lb10, lb01, lb11;
      ldmatrix_x4(lb00, lb10, lb01, lb11, sL + swizzle64_offset(br, ks * 2 + ((lane >> 3) & 1)));
      const int n0 = ni2 * 2, n1 = ni2 * 2 + 1;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        mma_bf16_m16n8k16(acc[mi][n0][0], acc[mi][n0][1], acc[mi][n0][2], acc[mi][n0][3],
                          ta[mi][0], ta[mi][1], ta[mi][2], ta[mi][3], lb00, lb10);
        mma_bf16_m16n8k16(acc[mi][n1][0], acc[mi][n1][1], acc[mi][n1][2], acc[mi][n1][3],
                          ta[mi][0], ta[mi][1], ta[mi][2], ta[mi][3], lb01, lb11);
      }
    }
  }
  __syncthreads();
}

}  // namespace h3::linear::w4a8::detail
