#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/input.cuh"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::linear::nvfp4 {
namespace {

constexpr int k_quant_threads = 256;
constexpr int k_quant_warps = k_quant_threads / 32;
constexpr unsigned k_all_lanes = 0xffffffffu;

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_xor_sync(k_all_lanes, val, off));
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  float out = (lane < k_quant_warps) ? smem[lane] : 0.0f;
  __syncthreads();
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) out = fmaxf(out, __shfl_xor_sync(k_all_lanes, out, off));
  return __shfl_sync(k_all_lanes, out, 0);
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(k_all_lanes, val, off);
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  float out = (lane < k_quant_warps) ? smem[lane] : 0.0f;
  __syncthreads();
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) out += __shfl_xor_sync(k_all_lanes, out, off);
  return __shfl_sync(k_all_lanes, out, 0);
}

__device__ __forceinline__ void quantize_block16(const float (&v)[16], float s2, std::uint8_t* codes_dst,
                                                 std::uint8_t* scale_dst) {
  float blk_max = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) blk_max = fmaxf(blk_max, fabsf(v[j]));
  const std::uint8_t sf_code = encode_ue4m3(blk_max / (k_e2m1_max * s2));
  *scale_dst = sf_code;
  const float eff = decode_ue4m3(sf_code) * s2;
  const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
  std::uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint32_t b0 = pack_e2m1_pair(encode_e2m1(v[2 * j] * inv), encode_e2m1(v[2 * j + 1] * inv));
    const std::uint32_t b1 = pack_e2m1_pair(encode_e2m1(v[8 + 2 * j] * inv), encode_e2m1(v[8 + 2 * j + 1] * inv));
    w0 |= (b0 << (8 * j));
    w1 |= (b1 << (8 * j));
  }
  *reinterpret_cast<uint2*>(codes_dst) = make_uint2(w0, w1);
}

__global__ void __launch_bounds__(k_quant_threads)
    quantize_activations_kernel(Input input, const __nv_bfloat16* __restrict__ x, std::uint8_t* __restrict__ codes,
                                std::uint8_t* __restrict__ block_scale, float* __restrict__ row_scale_2, int cols) {
  __shared__ float smem[k_quant_warps];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k_bytes = cols >> 1;

  float row_max = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    float a[8], c[8];
    read_input8(input, x, row, b * 16, cols, a);
    read_input8(input, x, row, b * 16 + 8, cols, c);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      row_max = fmaxf(row_max, fabsf(a[j]));
      row_max = fmaxf(row_max, fabsf(c[j]));
    }
  }
  const float amax = block_reduce_max(row_max, smem);
  const float s2 = (amax > 0.0f) ? fmaxf(amax / (k_e2m1_max * k_ue4m3_max), k_scale_min) : 1.0f;
  if (tid == 0) row_scale_2[row] = s2;

  std::uint8_t* row_codes = codes + std::size_t(row) * k_bytes;
  std::uint8_t* row_bs = block_scale + std::size_t(row) * blocks_per_row;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    float a[8], c[8], v[16];
    read_input8(input, x, row, b * 16, cols, a);
    read_input8(input, x, row, b * 16 + 8, cols, c);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[j] = a[j];
      v[j + 8] = c[j];
    }
    quantize_block16(v, s2, row_codes + b * 8, row_bs + b);
  }
}

struct NormArgs {
  const __nv_bfloat16* weight;
  float eps;
  const float *shift, *scale, *gate;
  const __nv_bfloat16* y;
  int stride, count;
  const norm::Range* ranges;
};

template <bool HasResidual>
__global__ void __launch_bounds__(k_quant_threads)
    quantize_norm_kernel(NormArgs a, __nv_bfloat16* __restrict__ x, int begin, std::uint8_t* __restrict__ codes,
                         std::uint8_t* __restrict__ block_scale, float* __restrict__ row_scale_2, int cols) {
  __shared__ float smem[k_quant_warps];
  const int index = blockIdx.x;
  const int row = begin + index;
  const int tid = threadIdx.x;
  const int blocks_per_row = cols / k_block_elems;
  const int k_bytes = cols >> 1;

  int mod = 0;
  for (int r = 0; r < a.count; ++r) {
    if (row >= a.ranges[r].begin && row < a.ranges[r].end) mod = a.ranges[r].mod;
  }
  const std::size_t base = std::size_t(row) * cols;
  const float* row_shift = a.shift + std::size_t(mod) * a.stride;
  const float* row_scale = a.scale + std::size_t(mod) * a.stride;
  const float* row_gate = HasResidual ? (a.gate + std::size_t(mod) * a.stride) : nullptr;

  float sum_sq = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int col = b * 16 + h * 8;
      uint4 raw = *reinterpret_cast<const uint4*>(x + base + col);
      float hv[8];
      unpack_bf16(raw, hv);
      if constexpr (HasResidual) {
        float yv[8], gv[8];
        unpack_bf16(*reinterpret_cast<const uint4*>(a.y + base + col), yv);
        load_floats8(row_gate + col, gv);
#pragma unroll
        for (int k = 0; k < 8; ++k) hv[k] = fmaf(yv[k], gv[k], hv[k]);
        pack_bf16_8(hv, raw);
        *reinterpret_cast<uint4*>(x + base + col) = raw;
        unpack_bf16(raw, hv);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) sum_sq = fmaf(hv[k], hv[k], sum_sq);
    }
  }
  const float inv_rms = rsqrtf(block_reduce_sum(sum_sq, smem) / static_cast<float>(cols) + a.eps);

  float row_max = 0.0f;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int col = b * 16 + h * 8;
      float hv[8], wv[8], sh[8], sc[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(x + base + col), hv);
      unpack_bf16(*reinterpret_cast<const uint4*>(a.weight + col), wv);
      load_floats8(row_shift + col, sh);
      load_floats8(row_scale + col, sc);
#pragma unroll
      for (int k = 0; k < 8; ++k) hv[k] = fmaf(hv[k] * inv_rms * wv[k], 1.0f + sc[k], sh[k]);
      uint4 rounded;
      pack_bf16_8(hv, rounded);
      unpack_bf16(rounded, hv);
#pragma unroll
      for (int k = 0; k < 8; ++k) row_max = fmaxf(row_max, fabsf(hv[k]));
    }
  }
  const float amax = block_reduce_max(row_max, smem);
  const float s2 = (amax > 0.0f) ? fmaxf(amax / (k_e2m1_max * k_ue4m3_max), k_scale_min) : 1.0f;
  if (tid == 0) row_scale_2[index] = s2;

  std::uint8_t* row_codes = codes + std::size_t(index) * k_bytes;
  std::uint8_t* row_bs = block_scale + std::size_t(index) * blocks_per_row;
  for (int b = tid; b < blocks_per_row; b += k_quant_threads) {
    float v[16];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int col = b * 16 + h * 8;
      float hv[8], wv[8], sh[8], sc[8];
      unpack_bf16(*reinterpret_cast<const uint4*>(x + base + col), hv);
      unpack_bf16(*reinterpret_cast<const uint4*>(a.weight + col), wv);
      load_floats8(row_shift + col, sh);
      load_floats8(row_scale + col, sc);
#pragma unroll
      for (int k = 0; k < 8; ++k) hv[k] = fmaf(hv[k] * inv_rms * wv[k], 1.0f + sc[k], sh[k]);
      uint4 rounded;
      pack_bf16_8(hv, rounded);
      unpack_bf16(rounded, hv);
#pragma unroll
      for (int k = 0; k < 8; ++k) v[h * 8 + k] = hv[k];
    }
    quantize_block16(v, s2, row_codes + b * 8, row_bs + b);
  }
}

__global__ void __launch_bounds__(k_quant_threads)
    weight_amax_kernel(const float* __restrict__ w, std::size_t count, unsigned* __restrict__ amax_bits) {
  __shared__ float smem[k_quant_warps];
  float local_max = 0.0f;
  const std::size_t stride = std::size_t(gridDim.x) * k_quant_threads;
  const std::size_t vec_count = count >> 2;
  const auto* w4 = reinterpret_cast<const float4*>(w);
  for (std::size_t i = std::size_t(blockIdx.x) * k_quant_threads + threadIdx.x; i < vec_count; i += stride) {
    const float4 v = w4[i];
    local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
  const float blk_max = block_reduce_max(local_max, smem);
  if (threadIdx.x == 0 && blk_max > 0.0f) atomicMax(amax_bits, __float_as_uint(blk_max));
}

__global__ void finalize_weight_scale_kernel(float* __restrict__ scale_2) {
  const float amax = *scale_2;
  *scale_2 = (amax > 0.0f) ? fmaxf(amax / (k_e2m1_max * k_ue4m3_max), k_scale_min) : 1.0f;
}

__global__ void __launch_bounds__(k_quant_threads)
    quantize_weight_kernel(const float* __restrict__ w, std::uint8_t* __restrict__ codes,
                           std::uint8_t* __restrict__ block_scale, const float* __restrict__ scale_2, int rows,
                           int cols) {
  const std::size_t total_blocks = std::size_t(rows) * (cols / k_block_elems);
  const std::size_t idx = std::size_t(blockIdx.x) * k_quant_threads + threadIdx.x;
  if (idx >= total_blocks) return;
  const float s2 = *scale_2;
  const auto* src4 = reinterpret_cast<const float4*>(w + idx * k_block_elems);
  float v[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 f = src4[i];
    v[4 * i] = f.x;
    v[4 * i + 1] = f.y;
    v[4 * i + 2] = f.z;
    v[4 * i + 3] = f.w;
  }
  quantize_block16(v, s2, codes + idx * 8, block_scale + idx);
}

__global__ void __launch_bounds__(k_quant_threads)
    dequantize_weight_kernel(const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ block_scale,
                             const float* __restrict__ scale_2, float* __restrict__ out, int rows, int cols) {
  const std::size_t total_blocks = std::size_t(rows) * (cols / k_block_elems);
  const std::size_t idx = std::size_t(blockIdx.x) * k_quant_threads + threadIdx.x;
  if (idx >= total_blocks) return;
  const float eff = decode_ue4m3(block_scale[idx]) * (*scale_2);
  const uint2 raw = *reinterpret_cast<const uint2*>(codes + idx * 8);
  float v[16];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint8_t b0 = static_cast<std::uint8_t>((raw.x >> (8 * j)) & 0xFFu);
    const std::uint8_t b1 = static_cast<std::uint8_t>((raw.y >> (8 * j)) & 0xFFu);
    v[2 * j] = decode_e2m1(unpack_e2m1_lo(b0)) * eff;
    v[2 * j + 1] = decode_e2m1(unpack_e2m1_hi(b0)) * eff;
    v[8 + 2 * j] = decode_e2m1(unpack_e2m1_lo(b1)) * eff;
    v[8 + 2 * j + 1] = decode_e2m1(unpack_e2m1_hi(b1)) * eff;
  }
  auto* dst4 = reinterpret_cast<float4*>(out + idx * k_block_elems);
#pragma unroll
  for (int i = 0; i < 4; ++i) dst4[i] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
}

void check_sm120_device() {
  static std::array<std::atomic<int>, 32> cc_cache{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  int cc = (dev >= 0 && dev < 32) ? cc_cache[dev].load(std::memory_order_relaxed) : 0;
  if (cc == 0) {
    int major = 0, minor = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    cc = major * 10 + minor;
    if (dev >= 0 && dev < 32) cc_cache[dev].store(cc, std::memory_order_relaxed);
  }
  if (cc != 120 && cc != 121) {
    throw std::runtime_error("nvfp4 GEMM requires Blackwell sm_120 (RTX 5090 / RTX PRO 6000) or sm_121 (DGX Spark GB10), got sm_" +
                             std::to_string(cc));
  }
}

bool is_aligned_16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

void dispatch_gemm(detail::EpilogueKind epilogue, const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate,
                   cudaStream_t stream) {
  check_sm120_device();
#if defined(H3_HAVE_SM120_ARCH)
  detail::launch_gemm_120a(epilogue, x, w, y, gate, stream);
#else
  (void)epilogue;
  (void)x;
  (void)w;
  (void)y;
  (void)gate;
  (void)stream;
  throw std::runtime_error("nvfp4 GEMM was built without sm_120/sm_121 CUDA architecture support");
#endif
}

}

std::size_t weight_bytes(int rows, int cols) {
  if (rows < 0 || cols < 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 weight_bytes: cols must be non-negative multiple of 16");
  const std::size_t codes = round_up(std::size_t(rows) * (cols / 2), std::size_t(256));
  const std::size_t scales = round_up(std::size_t(rows) * (cols / k_block_elems), std::size_t(256));
  return codes + scales + 256;
}

Weight place_weight(void* memory, int rows, int cols) {
  if (!memory || !is_aligned_16(memory) || rows <= 0 || cols <= 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 place_weight: invalid pointer, alignment, or shape");
  auto* base = static_cast<std::uint8_t*>(memory);
  const std::size_t codes_bytes = round_up(std::size_t(rows) * (cols / 2), std::size_t(256));
  const std::size_t scales_bytes = round_up(std::size_t(rows) * (cols / k_block_elems), std::size_t(256));
  Weight w{};
  w.codes = base;
  w.block_scale = base + codes_bytes;
  w.scale = reinterpret_cast<float*>(base + codes_bytes + scales_bytes);
  w.rows = rows;
  w.cols = cols;
  w.group_size = k_block_elems;
  return w;
}

std::size_t coded_bytes(Input, int rows, int cols) {
  if (rows < 0 || cols < 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 coded_bytes: cols must be non-negative multiple of 16");
  const std::size_t codes = round_up(std::size_t(rows) * (cols / 2), std::size_t(256));
  const std::size_t scales = round_up(std::size_t(rows) * (cols / k_block_elems), std::size_t(256));
  const std::size_t row_s2 = round_up(std::size_t(rows) * sizeof(float), std::size_t(256));
  return codes + scales + row_s2;
}

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, void* memory, cudaStream_t stream) {
  if (rows < 0 || cols <= 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 quantize: rows must be >= 0 and cols must be a positive multiple of 16");
  if (rows > 0) {
    if (!x || !memory) throw std::invalid_argument("nvfp4 quantize: null input or memory pointer");
    if (!is_aligned_16(x) || !is_aligned_16(memory))
      throw std::invalid_argument("nvfp4 quantize: x and memory must be 16-byte aligned");
  }
  auto* base = static_cast<std::uint8_t*>(memory);
  const std::size_t codes_bytes = round_up(std::size_t(rows) * (cols / 2), std::size_t(256));
  const std::size_t scales_bytes = round_up(std::size_t(rows) * (cols / k_block_elems), std::size_t(256));
  auto* codes = base;
  auto* bs = base ? (base + codes_bytes) : nullptr;
  auto* s2 = base ? reinterpret_cast<float*>(base + codes_bytes + scales_bytes) : nullptr;
  if (rows > 0) {
    quantize_activations_kernel<<<rows, k_quant_threads, 0, stream>>>(input, x, codes, bs, s2, cols);
    CUDA_CHECK(cudaGetLastError());
  }
  Coded out{};
  out.codes = codes;
  out.scale = s2;
  out.block_scale = bs;
  out.rows = rows;
  out.cols = cols;
  out.group_size = k_block_elems;
  return out;
}

Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, void* memory,
                    cudaStream_t stream) {
  if (rows < 0 || begin < 0 || cols <= 0 || (cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 quantize_norm: invalid shape or begin");
  if ((norm.stride % 8) != 0)
    throw std::invalid_argument("nvfp4 quantize_norm: norm.stride must be a multiple of 8");
  if (rows > 0) {
    if (!x || !memory || !norm.weight || !norm.shift || !norm.scale || norm.count < 0 ||
        (norm.count > 0 && !norm.ranges))
      throw std::invalid_argument("nvfp4 quantize_norm: null pointer or invalid range count");
    for (const void* p : {static_cast<const void*>(x), static_cast<const void*>(memory),
                          static_cast<const void*>(norm.weight), static_cast<const void*>(norm.shift),
                          static_cast<const void*>(norm.scale)}) {
      if (!is_aligned_16(p))
        throw std::invalid_argument("nvfp4 quantize_norm: rows, memory, and tables must be 16-byte aligned");
    }
    if (norm.residual) {
      if (!norm.residual->y || !norm.residual->gate)
        throw std::invalid_argument("nvfp4 quantize_norm: null residual pointer");
      if (!is_aligned_16(norm.residual->y) || !is_aligned_16(norm.residual->gate))
        throw std::invalid_argument("nvfp4 quantize_norm: residual y and gate must be 16-byte aligned");
    }
  }
  auto* base = static_cast<std::uint8_t*>(memory);
  const std::size_t codes_bytes = round_up(std::size_t(rows) * (cols / 2), std::size_t(256));
  const std::size_t scales_bytes = round_up(std::size_t(rows) * (cols / k_block_elems), std::size_t(256));
  auto* codes = base;
  auto* bs = base ? (base + codes_bytes) : nullptr;
  auto* s2 = base ? reinterpret_cast<float*>(base + codes_bytes + scales_bytes) : nullptr;
  if (rows > 0) {
    NormArgs args{norm.weight, norm.eps, norm.shift, norm.scale, norm.residual ? norm.residual->gate : nullptr,
                  norm.residual ? norm.residual->y : nullptr, norm.stride, norm.count, norm.ranges};
    if (norm.residual)
      quantize_norm_kernel<true><<<rows, k_quant_threads, 0, stream>>>(args, x, begin, codes, bs, s2, cols);
    else
      quantize_norm_kernel<false><<<rows, k_quant_threads, 0, stream>>>(args, x, begin, codes, bs, s2, cols);
    CUDA_CHECK(cudaGetLastError());
  }
  Coded out{};
  out.codes = codes;
  out.scale = s2;
  out.block_scale = bs;
  out.rows = rows;
  out.cols = cols;
  out.group_size = k_block_elems;
  return out;
}

void quantize_weight(const float* w, const Weight& out, cudaStream_t stream) {
  if (!w || !out.codes || !out.block_scale || !out.scale || !is_aligned_16(w) || !is_aligned_16(out.codes) ||
      out.rows <= 0 || out.cols <= 0 || (out.cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 quantize_weight: invalid weight view or alignment");
  const std::size_t count = std::size_t(out.rows) * out.cols;
  CUDA_CHECK(cudaMemsetAsync(out.scale, 0, sizeof(float), stream));
  const int amax_blocks = static_cast<int>(std::min<std::size_t>(256, div_up(count >> 2, std::size_t(k_quant_threads))));
  weight_amax_kernel<<<amax_blocks, k_quant_threads, 0, stream>>>(w, count, reinterpret_cast<unsigned*>(out.scale));
  CUDA_CHECK(cudaGetLastError());
  finalize_weight_scale_kernel<<<1, 1, 0, stream>>>(out.scale);
  CUDA_CHECK(cudaGetLastError());
  const std::size_t total_blocks = std::size_t(out.rows) * (out.cols / k_block_elems);
  const int q_blocks = static_cast<int>(div_up(total_blocks, std::size_t(k_quant_threads)));
  quantize_weight_kernel<<<q_blocks, k_quant_threads, 0, stream>>>(
      w, static_cast<std::uint8_t*>(out.codes), const_cast<std::uint8_t*>(out.block_scale), out.scale, out.rows,
      out.cols);
  CUDA_CHECK(cudaGetLastError());
}

void dequantize_weight(const Weight& w, float* out, cudaStream_t stream) {
  if (!out || !w.codes || !w.block_scale || !w.scale || !is_aligned_16(out) || !is_aligned_16(w.codes) ||
      w.rows <= 0 || w.cols <= 0 || (w.cols % k_block_elems) != 0)
    throw std::invalid_argument("nvfp4 dequantize_weight: invalid weight view or alignment");
  const std::size_t total_blocks = std::size_t(w.rows) * (w.cols / k_block_elems);
  const int grid = static_cast<int>(div_up(total_blocks, std::size_t(k_quant_threads)));
  dequantize_weight_kernel<<<grid, k_quant_threads, 0, stream>>>(
      static_cast<const std::uint8_t*>(w.codes), w.block_scale, w.scale, out, w.rows, w.cols);
  CUDA_CHECK(cudaGetLastError());
}

void multiply(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  dispatch_gemm(detail::EpilogueKind::Plain, x, w, y, {}, stream);
}

void multiply_gate(const Coded& x, const Weight& w, const Gate& gate, cudaStream_t stream) {
  dispatch_gemm(detail::EpilogueKind::Gate, x, w, nullptr, gate, stream);
}

void multiply_swiglu(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream) {
  dispatch_gemm(detail::EpilogueKind::DualSwiGLU, x, w, y, {}, stream);
}

}
