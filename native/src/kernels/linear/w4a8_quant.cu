// W4A8 activation quantization: fused 16-row g=256 (H_256 full-warp) + r=32 lora_down + single-CTA AdaLN/residual
// prepass, plus generic g=256/128/64 and SwiGLU paths. Quantizes Walsh-Hadamard-rotated activations to symmetric
// signed INT8 [-127, 127] with per-group FP16 scales, sharing the exact same SVDQuant int4 Weight as W4A4.
#include "kernels/linear/int4_common.cuh"
#ifndef TELA_W4A4_BUILDING_SHARED
#include "core/perf.h"
#endif

#include <stdexcept>
#include <string>

namespace h3::linear::w4a8 {
namespace {

using namespace int4::detail;

constexpr int kWarpsQuant = 7;
constexpr int kQWarpsPerBlock = kWarpsQuant * 4;  // 28 quarter-warps (8 lanes = group-64)
constexpr int kHWarpsPerBlock = kWarpsQuant * 2;  // 14 half-warps (16 lanes = group-128)
constexpr int kFWarpsPerBlock = kWarpsQuant;      // 7 full warps (32 lanes = group-256)
constexpr int kMaxNormPasses = 8;

struct NormArgs {
  const __nv_bfloat16* weight;
  float eps;
  const float *shift, *scale, *gate;
  const __nv_bfloat16* y;
  int stride, count;
  const norm::Range* ranges;
};

template <int GroupSize>
__device__ __forceinline__ uint2 quantize_group_s8_pack(const float (&v)[8], __half& scale_out) {
  float amax = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
  const unsigned grp_mask = subgroup_mask<GroupSize>();
  constexpr int kMaxMask = (GroupSize == 256) ? 16 : ((GroupSize == 128) ? 8 : 4);
#pragma unroll
  for (int mask = 1; mask <= kMaxMask; mask <<= 1) amax = fmaxf(amax, __shfl_xor_sync(grp_mask, amax, mask));
  const float s_raw = fminf(fmaxf(amax * (1.f / 127.f), 1e-7f), 65504.f);
  const __half s_h = __float2half_rn(s_raw);
  scale_out = s_h;
  const float inv_s = 1.f / __half2float(s_h);

  // Bit-exact CVT-free IEEE-754 round-to-nearest-even via 1.5 * 2^23 (0x4B400000): low 8 bits of
  // float(x + 12582912.0f) equal two's-complement s8(rint(x)) for x in [-127, 127], avoiding XU F2I stalls.
  std::uint32_t lo = 0, hi = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float c0 = fminf(fmaxf(v[j] * inv_s, -127.f), 127.f);
    const std::uint32_t q0 = __float_as_uint(__fadd_rn(c0, 12582912.0f)) & 0xFFu;
    lo |= (q0 << (8 * j));
    const float c1 = fminf(fmaxf(v[j + 4] * inv_s, -127.f), 127.f);
    const std::uint32_t q1 = __float_as_uint(__fadd_rn(c1, 12582912.0f)) & 0xFFu;
    hi |= (q1 << (8 * j));
  }
  return make_uint2(lo, hi);
}

// Fused 16-row g=256 (H_256 full-warp) + per-group INT8 + r=32 lora_down + single-CTA AdaLN/residual prepass.
// Matches int4::fused_q256_lora_down_r32_kernel (24.6 KB SMEM, 4 CTAs/SM, 0 spills on sm_86/sm_89), storing 8B/lane
// coalesced int8 codes so the W4A8 GEMM reads s8 activations with zero extra cuBLASLt lora_down launch.
template <bool HasNorm, bool HasResidual>
__global__ void __launch_bounds__(256, 4)
    fused_q256_w4a8_lora_down_r32_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ smooth_scale,
                                         const __nv_bfloat16* __restrict__ l_down, std::int8_t* __restrict__ q_x,
                                         __half* __restrict__ s_x, __nv_bfloat16* __restrict__ t_out, NormArgs norm_a,
                                         int begin, int rows, int cols, int scale_stride) {
  constexpr int kBMQ = 16, kR = 32, kBKQ = 256;
  const int bm = blockIdx.x * kBMQ;
  if (bm >= rows) return;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..7 (8 full warps -> 2 rows each, 32 lanes x 8 elems = 256 cols)
  const int lane = tid & 31;  // 0..31
  const int wk = wid >> 2;    // 0..1 (split-K across quarters [0,1] vs [2,3])
  const int wn = wid & 3;     // 0..3 (WN = 8 -> 1 n8 tile per warp, covering rank=32)
  const int num_g = cols / kBKQ;

  __shared__ __nv_bfloat16 sX[4][kBMQ * 64];  //  8 KB (16 x 256 BF16; final 2 KB reused as float sRed[16*32])
  __shared__ __nv_bfloat16 sL[4][kR * 64];    // 16 KB (full 32 x 256 BF16 L_down tile)
  __shared__ __half sSc[kBMQ];                //  32 B

  float inv_rms_row[2] = {0.f, 0.f};
  std::size_t mod_off_row[2] = {0, 0};
  if constexpr (HasNorm) {
    const int lr0 = wid, lr1 = wid + 8;
    const bool v0 = (bm + lr0 < rows);
    const bool v1 = (bm + lr1 < rows);
    const int row0 = begin + (v0 ? (bm + lr0) : 0);
    const int row1 = begin + (v1 ? (bm + lr1) : 0);
    const std::size_t roff0 = std::size_t(row0) * cols;
    const std::size_t roff1 = std::size_t(row1) * cols;
    if (v0) mod_off_row[0] = std::size_t(find_mod(norm_a.ranges, norm_a.count, row0)) * norm_a.stride;
    if (v1) mod_off_row[1] = std::size_t(find_mod(norm_a.ranges, norm_a.count, row1)) * norm_a.stride;

    float sum0 = 0.f, sum1 = 0.f;
    for (int g = 0; g < num_g; ++g) {
      const int col = g * kBKQ + lane * 8;
      uint4 raw0 = v0 ? *reinterpret_cast<const uint4*>(x + roff0 + col) : make_uint4(0, 0, 0, 0);
      uint4 raw1 = v1 ? *reinterpret_cast<const uint4*>(x + roff1 + col) : make_uint4(0, 0, 0, 0);
      if (v0) {
        float vf[8];
        unpack_bf16(raw0, vf);
        if constexpr (HasResidual) {
          float yv[8], gv[8];
          unpack_bf16(*reinterpret_cast<const uint4*>(norm_a.y + roff0 + col), yv);
          load_floats8(norm_a.gate + mod_off_row[0] + col, gv);
#pragma unroll
          for (int j = 0; j < 8; ++j) vf[j] += yv[j] * gv[j];
          pack_bf16_8(vf, raw0);
          *reinterpret_cast<uint4*>(x + roff0 + col) = raw0;
          unpack_bf16(raw0, vf);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sum0 += vf[j] * vf[j];
      }
      if (v1) {
        float vf[8];
        unpack_bf16(raw1, vf);
        if constexpr (HasResidual) {
          float yv[8], gv[8];
          unpack_bf16(*reinterpret_cast<const uint4*>(norm_a.y + roff1 + col), yv);
          load_floats8(norm_a.gate + mod_off_row[1] + col, gv);
#pragma unroll
          for (int j = 0; j < 8; ++j) vf[j] += yv[j] * gv[j];
          pack_bf16_8(vf, raw1);
          *reinterpret_cast<uint4*>(x + roff1 + col) = raw1;
          unpack_bf16(raw1, vf);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sum1 += vf[j] * vf[j];
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      sum0 += __shfl_xor_sync(kAllLanes, sum0, mask);
      sum1 += __shfl_xor_sync(kAllLanes, sum1, mask);
    }
    if (v0) inv_rms_row[0] = rsqrtf(sum0 / float(cols) + norm_a.eps);
    if (v1) inv_rms_row[1] = rsqrtf(sum1 / float(cols) + norm_a.eps);
  }

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const int a_r = lane & 15, a_c = (lane >> 4) << 3;
  const int b_r = wn * 8 + (lane & 7), b_c = ((lane >> 3) & 1) << 3;
  const int h_x = lane >> 3, c_x = (lane & 7) << 3;
  const int l_r = tid >> 3, l_c = (tid & 7) << 3;

  for (int g = 0; g < num_g; ++g) {
    const int k0 = g * kBKQ;

#pragma unroll
    for (int q = 0; q < 4; ++q)
      cp_async_cg_16(&sL[q][swz_bf16_64(l_r, l_c)], l_down + std::size_t(l_r) * cols + k0 + q * 64 + l_c, true);
    cp_async_commit();

    float inv_sm[8];
    load_inv_smooth(smooth_scale, k0 + lane * 8, inv_sm);

    float wv[8];
    if constexpr (HasNorm) unpack_bf16(*reinterpret_cast<const uint4*>(norm_a.weight + k0 + lane * 8), wv);

    const int lr0 = wid, lr1 = wid + 8;
    const int lrow0 = bm + lr0, lrow1 = bm + lr1;
    uint4 raw_buf[2] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    if (lrow0 < rows) {
      const std::size_t sr = HasNorm ? std::size_t(begin + lrow0) : std::size_t(lrow0);
      raw_buf[0] = *reinterpret_cast<const uint4*>(x + sr * cols + k0 + lane * 8);
    }
    if (lrow1 < rows) {
      const std::size_t sr = HasNorm ? std::size_t(begin + lrow1) : std::size_t(lrow1);
      raw_buf[1] = *reinterpret_cast<const uint4*>(x + sr * cols + k0 + lane * 8);
    }

#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
      const int lr = wid + ri * 8;
      const int local_row = bm + lr;
      uint4 raw = raw_buf[ri];
      float v[8];
      if (local_row < rows) {
        unpack_bf16(raw, v);
        if constexpr (HasNorm) {
          float sc[8], sh[8];
          load_floats8(norm_a.scale + mod_off_row[ri] + k0 + lane * 8, sc);
          load_floats8(norm_a.shift + mod_off_row[ri] + k0 + lane * 8, sh);
          const float ir = inv_rms_row[ri];
#pragma unroll
          for (int j = 0; j < 8; ++j) v[j] = v[j] * ir * wv[j] * (1.f + sc[j]) + sh[j];
          pack_bf16_8(v, raw);
          unpack_bf16(raw, v);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = 0.f;
      }

      *reinterpret_cast<uint4*>(&sX[h_x][swz_bf16_64(lr, c_x)]) = raw;

#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] *= inv_sm[j];
      walsh_hadamard<256>(v, lane);
      __half s_h;
      const uint2 pk = quantize_group_s8_pack<256>(v, s_h);
      if (local_row < rows) {
        *reinterpret_cast<uint2*>(q_x + std::size_t(local_row) * cols + k0 + lane * 8) = pk;
        if (lane == 0) sSc[lr] = s_h;
      }
    }

    cp_async_wait<0>();
    __syncthreads();

    if (tid < kBMQ && bm + tid < scale_stride)
      s_x[std::size_t(g) * scale_stride + bm + tid] = (bm + tid < rows) ? sSc[tid] : __float2half(0.f);

    const int q_base = wk * 2;
#pragma unroll
    for (int qi = 0; qi < 2; ++qi) {
      const int hq = q_base + qi;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        std::uint32_t a0, a1, a2, a3, b0, b1;
        ldmatrix_x4(a0, a1, a2, a3, &sX[hq][swz_bf16_64(a_r, ks * 16 + a_c)]);
        ldmatrix_x2(b0, b1, &sL[hq][swz_bf16_64(b_r, ks * 16 + b_c)]);
        mma_bf16_m16n8k16(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  float* sRed = reinterpret_cast<float*>(&sX[0][0]);
  const int gid = lane >> 2, t4 = lane & 3;
  const int lr0 = gid, lr1 = gid + 8;
  const int c0 = wn * 8 + t4 * 2;
  if (wk == 1) {
    sRed[lr0 * kR + c0] = acc[0];
    sRed[lr0 * kR + c0 + 1] = acc[1];
    sRed[lr1 * kR + c0] = acc[2];
    sRed[lr1 * kR + c0 + 1] = acc[3];
  }
  __syncthreads();
  if (wk == 0) {
    const int r0 = bm + lr0, r1 = bm + lr1;
    if (r0 < rows)
      *reinterpret_cast<__nv_bfloat162*>(t_out + std::size_t(r0) * kR + c0) =
          __floats2bfloat162_rn(acc[0] + sRed[lr0 * kR + c0], acc[1] + sRed[lr0 * kR + c0 + 1]);
    if (r1 < rows)
      *reinterpret_cast<__nv_bfloat162*>(t_out + std::size_t(r1) * kR + c0) =
          __floats2bfloat162_rn(acc[2] + sRed[lr1 * kR + c0], acc[3] + sRed[lr1 * kR + c0 + 1]);
  }
}

template <bool IsSwiGLU, int GroupSize>
__global__ void __launch_bounds__(kWarpsQuant * 32)
    quantize_act_w4a8_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ smooth_scale,
                             std::int8_t* __restrict__ q_codes, __half* __restrict__ s_x_gn,
                             __nv_bfloat16* __restrict__ swiglu_out, int rows, int cols, int scale_stride) {
  constexpr int kLanesPerGrp = GroupSize / 8;
  constexpr int kGrpsPerBlock = (kWarpsQuant * 32) / kLanesPerGrp;
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int groups = cols / GroupSize;
  const int gw = threadIdx.x / kLanesPerGrp;
  const int tg = threadIdx.x & (kLanesPerGrp - 1);

  for (int g = gw; g < groups; g += kGrpsPerBlock) {
    const int col = g * GroupSize + tg * 8;
    float v[8];
    read_input8(IsSwiGLU ? Input::swiglu : Input::plain, x, row, col, cols, v);
    if constexpr (IsSwiGLU) {
      uint4 raw;
      pack_bf16_8(v, raw);
      *reinterpret_cast<uint4*>(swiglu_out + std::size_t(row) * cols + col) = raw;
      unpack_bf16(raw, v);
    }
    if (smooth_scale) {
      float sm[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(smooth_scale + col), sm);
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] /= sm[j];
    }
    walsh_hadamard<GroupSize>(v, tg);
    __half s_h;
    const uint2 pk = quantize_group_s8_pack<GroupSize>(v, s_h);
    *reinterpret_cast<uint2*>(q_codes + std::size_t(row) * cols + col) = pk;
    if (tg == 0) {
      s_x_gn[std::size_t(g) * scale_stride + row] = s_h;
      if (row == rows - 1) {
        for (int pad = rows; pad < scale_stride; ++pad)
          s_x_gn[std::size_t(g) * scale_stride + pad] = __float2half(0.f);
      }
    }
  }
}

template <int Passes, bool HasResidual, int GroupSize>
__global__ void __launch_bounds__(kWarpsQuant * 32, 2)
    quantize_norm_w4a8_kernel(NormArgs a, __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ smooth_scale,
                              int begin, int rows, std::int8_t* __restrict__ q_codes, __half* __restrict__ s_x_gn,
                              __nv_bfloat16* __restrict__ norm_out, int cols, int scale_stride) {
  constexpr int kLanesPerGrp = GroupSize / 8;
  constexpr int kGrpsPerBlock = (kWarpsQuant * 32) / kLanesPerGrp;
  __shared__ float warp_sum[kWarpsQuant];
  const int local_row = blockIdx.x;
  const int row = begin + local_row;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int gw = threadIdx.x / kLanesPerGrp;
  const int tg = threadIdx.x & (kLanesPerGrp - 1);
  const int groups = cols / GroupSize;

  const int mod = find_mod(a.ranges, a.count, row);
  const std::size_t row_off = std::size_t(row) * cols;
  const std::size_t mod_off = std::size_t(mod) * a.stride;

  uint4 held[Passes];
  float sum_sq = 0.f;
#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = gw + p * kGrpsPerBlock;
    if (g >= groups) continue;
    const int col = g * GroupSize + tg * 8;
    held[p] = *reinterpret_cast<const uint4*>(x + row_off + col);
    float v[8];
    unpack_bf16(held[p], v);
    if constexpr (HasResidual) {
      float yv[8], gv[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(a.y + row_off + col), yv);
      load_floats8(a.gate + mod_off + col, gv);
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] += yv[j] * gv[j];
      pack_bf16_8(v, held[p]);
      *reinterpret_cast<uint4*>(x + row_off + col) = held[p];
      unpack_bf16(held[p], v);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) sum_sq += v[j] * v[j];
  }

#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) sum_sq += __shfl_xor_sync(kAllLanes, sum_sq, mask);
  if (lane == 0) warp_sum[warp] = sum_sq;
  __syncthreads();
  if (warp == 0) {
    float s = lane < kWarpsQuant ? warp_sum[lane] : 0.f;
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) s += __shfl_xor_sync(kAllLanes, s, mask);
    if (lane == 0) warp_sum[0] = rsqrtf(s / float(cols) + a.eps);
  }
  __syncthreads();
  const float inv_rms = warp_sum[0];

#pragma unroll
  for (int p = 0; p < Passes; ++p) {
    const int g = gw + p * kGrpsPerBlock;
    if (g >= groups) continue;
    const int col = g * GroupSize + tg * 8;
    float v[8], wv[8], sc[8], sh[8];
    unpack_bf16(held[p], v);
    unpack_bf16(*reinterpret_cast<const uint4*>(a.weight + col), wv);
    load_floats8(a.scale + mod_off + col, sc);
    load_floats8(a.shift + mod_off + col, sh);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = v[j] * inv_rms * wv[j] * (1.f + sc[j]) + sh[j];
    uint4 rounded;
    pack_bf16_8(v, rounded);
    *reinterpret_cast<uint4*>(norm_out + std::size_t(local_row) * cols + col) = rounded;
    unpack_bf16(rounded, v);

    if (smooth_scale) {
      float sm[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(smooth_scale + col), sm);
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] /= sm[j];
    }
    walsh_hadamard<GroupSize>(v, tg);
    __half s_h;
    const uint2 pk = quantize_group_s8_pack<GroupSize>(v, s_h);
    *reinterpret_cast<uint2*>(q_codes + std::size_t(local_row) * cols + col) = pk;
    if (tg == 0) {
      s_x_gn[std::size_t(g) * scale_stride + local_row] = s_h;
      if (local_row == rows - 1) {
        for (int pad = rows; pad < scale_stride; ++pad)
          s_x_gn[std::size_t(g) * scale_stride + pad] = __float2half(0.f);
      }
    }
  }
}

template <int Passes, int GroupSize>
void launch_quantize_norm_generic(int passes, NormArgs a, bool has_residual, __nv_bfloat16* x,
                                  const __nv_bfloat16* smooth_scale, int begin, int rows, std::int8_t* codes,
                                  __half* s_x, __nv_bfloat16* norm_out, int cols, int scale_stride,
                                  cudaStream_t stream) {
  if (passes == Passes) {
    if (has_residual)
      quantize_norm_w4a8_kernel<Passes, true, GroupSize><<<rows, kWarpsQuant * 32, 0, stream>>>(
          a, x, smooth_scale, begin, rows, codes, s_x, norm_out, cols, scale_stride);
    else
      quantize_norm_w4a8_kernel<Passes, false, GroupSize><<<rows, kWarpsQuant * 32, 0, stream>>>(
          a, x, smooth_scale, begin, rows, codes, s_x, norm_out, cols, scale_stride);
    CUDA_CHECK(cudaGetLastError());
  } else if constexpr (Passes < kMaxNormPasses) {
    launch_quantize_norm_generic<Passes + 1, GroupSize>(passes, a, has_residual, x, smooth_scale, begin, rows, codes,
                                                        s_x, norm_out, cols, scale_stride, stream);
  } else {
    throw std::runtime_error("w4a8 quantize_norm: " + std::to_string(cols) + " cols exceed limit");
  }
}

}  // namespace

std::size_t coded_bytes(Input input, int rows, int cols, int rank, int group) {
  const int stride = align_stride(rows);
  const int grp = (group == 256) ? 256 : ((group == 128) ? 128 : 64);
  std::size_t off = 0;
  off = round_up(off + std::size_t(rows) * cols, std::size_t(128));
  off = round_up(off + std::size_t(cols / grp) * stride * sizeof(__half), std::size_t(128));
  off = round_up(off + std::size_t(rows) * rank * sizeof(__nv_bfloat16), std::size_t(128));
  if (input == Input::swiglu) off = round_up(off + std::size_t(rows) * cols * sizeof(__nv_bfloat16), std::size_t(128));
  return off;
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, void* memory,
               cudaStream_t stream) {
  const int grp = (w.group_size == 256) ? 256 : ((w.group_size == 128) ? 128 : 64);
  if (cols % grp != 0) throw std::runtime_error("w4a8 quantize: cols must be divisible by group_size");
  const int stride = align_stride(rows);
  Bump bump{static_cast<std::uint8_t*>(memory)};
  auto* codes = bump.take<std::int8_t>(std::size_t(rows) * cols);
  auto* s_x = bump.take<__half>(std::size_t(cols / grp) * stride);
  auto* lora_t = bump.take<__nv_bfloat16>(std::size_t(rows) * w.rank);
  __nv_bfloat16* swiglu_buf =
      (input == Input::swiglu) ? bump.take<__nv_bfloat16>(std::size_t(rows) * cols) : nullptr;

  if (rows > 0) {
    if (input == Input::plain && grp == 256 && w.rank == 32 && w.lora_down != nullptr) {
      const int grid = (rows + 15) / 16;
      NormArgs dummy{};
      fused_q256_w4a8_lora_down_r32_kernel<false, false><<<grid, 256, 0, stream>>>(
          const_cast<__nv_bfloat16*>(x), w.smooth_scale, w.lora_down, codes, s_x, lora_t, dummy, 0, rows, cols, stride);
      CUDA_CHECK(cudaGetLastError());
    } else {
#ifndef TELA_W4A4_BUILDING_SHARED
      if (input == Input::plain && w.lora_down != nullptr)
        perf::state().note("w4a8_unfused_quant", "group/rank mismatch; unfused quant + cublasLt lora_down");
#endif
      if (grp == 256) {
        if (input == Input::swiglu)
          quantize_act_w4a8_kernel<true, 256>
              <<<rows, kWarpsQuant * 32, 0, stream>>>(x, w.smooth_scale, codes, s_x, swiglu_buf, rows, cols, stride);
        else
          quantize_act_w4a8_kernel<false, 256>
              <<<rows, kWarpsQuant * 32, 0, stream>>>(x, w.smooth_scale, codes, s_x, nullptr, rows, cols, stride);
      } else if (grp == 128) {
        if (input == Input::swiglu)
          quantize_act_w4a8_kernel<true, 128>
              <<<rows, kWarpsQuant * 32, 0, stream>>>(x, w.smooth_scale, codes, s_x, swiglu_buf, rows, cols, stride);
        else
          quantize_act_w4a8_kernel<false, 128>
              <<<rows, kWarpsQuant * 32, 0, stream>>>(x, w.smooth_scale, codes, s_x, nullptr, rows, cols, stride);
      } else {
        if (input == Input::swiglu)
          quantize_act_w4a8_kernel<true, 64>
              <<<rows, kWarpsQuant * 32, 0, stream>>>(x, w.smooth_scale, codes, s_x, swiglu_buf, rows, cols, stride);
        else
          quantize_act_w4a8_kernel<false, 64>
              <<<rows, kWarpsQuant * 32, 0, stream>>>(x, w.smooth_scale, codes, s_x, nullptr, rows, cols, stride);
      }
      CUDA_CHECK(cudaGetLastError());
      run_lora_down(input == Input::swiglu ? swiglu_buf : x, w, rows, lora_t, stream);
    }
  }
  return Coded{codes, nullptr, rows, cols, s_x, lora_t, stride, w.rank, grp};
}

Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, const Weight& w, void* memory,
                    __nv_bfloat16* smooth_out, cudaStream_t stream) {
  const int grp = (w.group_size == 256) ? 256 : ((w.group_size == 128) ? 128 : 64);
  if (cols % grp != 0) throw std::runtime_error("w4a8 quantize_norm: cols must be divisible by group_size");
  const int stride = align_stride(rows);
  Bump bump{static_cast<std::uint8_t*>(memory)};
  auto* codes = bump.take<std::int8_t>(std::size_t(rows) * cols);
  auto* s_x = bump.take<__half>(std::size_t(cols / grp) * stride);
  auto* lora_t = bump.take<__nv_bfloat16>(std::size_t(rows) * w.rank);

  if (rows > 0) {
    NormArgs args{norm.weight,
                  norm.eps,
                  norm.shift,
                  norm.scale,
                  norm.residual ? norm.residual->gate : nullptr,
                  norm.residual ? norm.residual->y : nullptr,
                  norm.stride,
                  norm.count,
                  norm.ranges};
    if (grp == 256 && w.rank == 32 && w.lora_down != nullptr) {
      const int grid = (rows + 15) / 16;
      if (norm.residual.has_value())
        fused_q256_w4a8_lora_down_r32_kernel<true, true><<<grid, 256, 0, stream>>>(
            x, w.smooth_scale, w.lora_down, codes, s_x, lora_t, args, begin, rows, cols, stride);
      else
        fused_q256_w4a8_lora_down_r32_kernel<true, false><<<grid, 256, 0, stream>>>(
            x, w.smooth_scale, w.lora_down, codes, s_x, lora_t, args, begin, rows, cols, stride);
      CUDA_CHECK(cudaGetLastError());
    } else {
#ifndef TELA_W4A4_BUILDING_SHARED
      if (w.lora_down != nullptr)
        perf::state().note("w4a8_unfused_quant_norm", "group/rank mismatch; unfused quant_norm + cublasLt lora_down");
#endif
      const int groups = cols / grp;
      const int grps_per_blk = (grp == 256) ? kFWarpsPerBlock : ((grp == 128) ? kHWarpsPerBlock : kQWarpsPerBlock);
      const int passes = (groups + grps_per_blk - 1) / grps_per_blk;
      if (grp == 256)
        launch_quantize_norm_generic<1, 256>(passes, args, norm.residual.has_value(), x, w.smooth_scale, begin, rows,
                                             codes, s_x, smooth_out, cols, stride, stream);
      else if (grp == 128)
        launch_quantize_norm_generic<1, 128>(passes, args, norm.residual.has_value(), x, w.smooth_scale, begin, rows,
                                             codes, s_x, smooth_out, cols, stride, stream);
      else
        launch_quantize_norm_generic<1, 64>(passes, args, norm.residual.has_value(), x, w.smooth_scale, begin, rows,
                                            codes, s_x, smooth_out, cols, stride, stream);
      run_lora_down(smooth_out, w, rows, lora_t, stream);
    }
  }
  return Coded{codes, nullptr, rows, cols, s_x, lora_t, stride, w.rank, grp};
}

}  // namespace h3::linear::w4a8
