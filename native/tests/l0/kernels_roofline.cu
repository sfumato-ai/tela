#include "test_gpu_utils.h"
#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "kernels/norm/norm.h"
#include "lora/lora.h"
#include "models/h3/kernels/audio_vae_kernels.cuh"
#include "models/h3/kernels/image_vae_kernels.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace h3;

constexpr int k_dit_dim = 5376;
constexpr int k_dit_ffn = 14336;
constexpr int k_dit_heads = 56;
constexpr int k_dit_head_dim = attn::k_head_dim;
constexpr int k_dit_attn_dim = k_dit_heads * k_dit_head_dim;
constexpr int k_dit_qkv_dim = 3 * k_dit_attn_dim;
constexpr int k_dit_m_crush = 30435;
constexpr int k_dit_vt_crush = 29760;
constexpr int k_dit_m_still = 17644;
constexpr int k_dit_vt_still = 16428;
constexpr int k_dit_rank = 32;
constexpr int k_dit_group = 256;
constexpr float k_spark_topk = 0.2f;

constexpr int k_vid_vae_b = 16;
constexpr int k_vid_vae_s = 1285;
constexpr int k_vid_vae_m = k_vid_vae_b * k_vid_vae_s;
constexpr int k_img_vae_b = 64;
constexpr int k_img_vae_s = 261;
constexpr int k_img_vae_m = k_img_vae_b * k_img_vae_s;

constexpr double k_hbm_bar_pct = 95.0;
constexpr double k_tc_bar_pct = 90.0;
constexpr double k_tc_ideal_pct = 95.0;

struct ShapeCase {
  const char* tag;
  int rows;
  int video_tokens;
};

constexpr std::array<ShapeCase, 2> k_canonical_m = {{
    {"crush", k_dit_m_crush, k_dit_vt_crush},
    {"16mp", k_dit_m_still, k_dit_vt_still},
}};

inline std::size_t align256(std::size_t n) { return (n + 255ull) & ~255ull; }

struct DevMem {
  void* ptr = nullptr;
  std::size_t bytes = 0;

  DevMem() = default;
  explicit DevMem(std::size_t n) : bytes(n) {
    if (n > 0) CUDA_CHECK(cudaMalloc(&ptr, n));
  }
  ~DevMem() {
    if (ptr) cudaFree(ptr);
  }
  DevMem(const DevMem&) = delete;
  DevMem& operator=(const DevMem&) = delete;
  DevMem(DevMem&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
    o.ptr = nullptr;
    o.bytes = 0;
  }
  DevMem& operator=(DevMem&& o) noexcept {
    if (this != &o) {
      if (ptr) cudaFree(ptr);
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
      o.bytes = 0;
    }
    return *this;
  }
  template <typename T>
  T* as(std::size_t byte_off = 0) const {
    return reinterpret_cast<T*>(static_cast<std::uint8_t*>(ptr) + byte_off);
  }
};

struct PinnedHostMem {
  void* ptr = nullptr;
  std::size_t bytes = 0;

  explicit PinnedHostMem(std::size_t n) : bytes(n) {
    if (n > 0) CUDA_CHECK(cudaHostAlloc(&ptr, n, cudaHostAllocDefault));
  }
  ~PinnedHostMem() {
    if (ptr) cudaFreeHost(ptr);
  }
  PinnedHostMem(const PinnedHostMem&) = delete;
  PinnedHostMem& operator=(const PinnedHostMem&) = delete;
};

struct Stream {
  cudaStream_t s = nullptr;
  Stream() { CUDA_CHECK(cudaStreamCreate(&s)); }
  ~Stream() {
    if (s) cudaStreamDestroy(s);
  }
  Stream(const Stream&) = delete;
  Stream& operator=(const Stream&) = delete;
};

struct Event {
  cudaEvent_t e = nullptr;
  Event() { CUDA_CHECK(cudaEventCreate(&e)); }
  ~Event() {
    if (e) cudaEventDestroy(e);
  }
  Event(const Event&) = delete;
  Event& operator=(const Event&) = delete;
};

__global__ void fill_pattern_u32_kernel(std::uint32_t* dst, std::size_t words, std::uint32_t seed) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = idx; i < words; i += stride) {
    std::uint32_t x = static_cast<std::uint32_t>(i) ^ seed;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    dst[i] = x;
  }
}

__global__ void fill_bf16_small_kernel(__nv_bfloat16* dst, std::size_t n, float base) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = idx; i < n; i += stride) {
    const float v = base + 0.01f * float(int(i & 31u) - 16);
    dst[i] = __float2bfloat16_rn(v);
  }
}

__global__ void fill_f16_small_kernel(__half* dst, std::size_t n, float base) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = idx; i < n; i += stride) {
    const float v = base + 0.01f * float(int(i & 31u) - 16);
    dst[i] = __float2half_rn(v);
  }
}

__global__ void fill_f32_const_kernel(float* dst, std::size_t n, float val) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = idx; i < n; i += stride) dst[i] = val;
}

__global__ void fill_identity_i32_kernel(std::int32_t* dst, int heads, int len) {
  const std::size_t total = std::size_t(heads) * len;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = idx; i < total; i += stride) dst[i] = static_cast<std::int32_t>(i % std::size_t(len));
}

void fill_bf16(void* ptr, std::size_t elems, float base, cudaStream_t s) {
  if (elems == 0) return;
  fill_bf16_small_kernel<<<512, 256, 0, s>>>(static_cast<__nv_bfloat16*>(ptr), elems, base);
  CUDA_CHECK(cudaGetLastError());
}

void fill_f16(void* ptr, std::size_t elems, float base, cudaStream_t s) {
  if (elems == 0) return;
  fill_f16_small_kernel<<<512, 256, 0, s>>>(static_cast<__half*>(ptr), elems, base);
  CUDA_CHECK(cudaGetLastError());
}

void fill_f32(void* ptr, std::size_t elems, float val, cudaStream_t s) {
  if (elems == 0) return;
  fill_f32_const_kernel<<<512, 256, 0, s>>>(static_cast<float*>(ptr), elems, val);
  CUDA_CHECK(cudaGetLastError());
}

void fill_pattern(void* ptr, std::size_t bytes, std::uint32_t seed, cudaStream_t s) {
  if (bytes < 4) return;
  fill_pattern_u32_kernel<<<512, 256, 0, s>>>(static_cast<std::uint32_t*>(ptr), bytes / 4, seed);
  CUDA_CHECK(cudaGetLastError());
}

void fill_identity_i32(std::int32_t* dst, int heads, int len, cudaStream_t s) {
  if (heads <= 0 || len <= 0) return;
  fill_identity_i32_kernel<<<512, 256, 0, s>>>(dst, heads, len);
  CUDA_CHECK(cudaGetLastError());
}

__global__ void __launch_bounds__(256)
    stream_read_f4_kernel(const float4* __restrict__ src, std::size_t n_vec4, float* __restrict__ sink) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  for (; i + 3 * stride < n_vec4; i += 4 * stride) {
    const float4 a = __ldg(src + i);
    const float4 b = __ldg(src + i + stride);
    const float4 c = __ldg(src + i + 2 * stride);
    const float4 d = __ldg(src + i + 3 * stride);
    acc.x += a.x + b.x + c.x + d.x;
    acc.y += a.y + b.y + c.y + d.y;
    acc.z += a.z + b.z + c.z + d.z;
    acc.w += a.w + b.w + c.w + d.w;
  }
  for (; i < n_vec4; i += stride) {
    const float4 a = __ldg(src + i);
    acc.x += a.x;
    acc.y += a.y;
    acc.z += a.z;
    acc.w += a.w;
  }
  const float sum = acc.x + acc.y + acc.z + acc.w;
  if (sum == 1.234567e30f) sink[blockIdx.x] = sum;
}

__global__ void __launch_bounds__(256)
    stream_copy_f4_kernel(const float4* __restrict__ src, float4* __restrict__ dst, std::size_t n_vec4) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n_vec4; i += 4 * stride) {
    const float4 a = src[i];
    const float4 b = src[i + stride];
    const float4 c = src[i + 2 * stride];
    const float4 d = src[i + 3 * stride];
    dst[i] = a;
    dst[i + stride] = b;
    dst[i + 2 * stride] = c;
    dst[i + 3 * stride] = d;
  }
  for (; i < n_vec4; i += stride) dst[i] = src[i];
}

struct Ceilings {
  std::string gpu_name;
  int sm_arch = 0;
  int sms = 0;
  std::size_t l2_bytes = 0;
  std::size_t smem_optin_bytes = 0;
  int core_clock_mhz = 0;
  int mem_clock_mhz = 0;
  int bus_bits = 0;
  double theoretical_bw_gbps = 0.0;
  double hbm_read_gbps = 0.0;
  double hbm_copy_gbps = 0.0;
  double hbm_d2d_gbps = 0.0;
  double pcie_pinned_h2d_gbps = 0.0;
  double pcie_pinned_d2h_gbps = 0.0;
  double pcie_pageable_d2h_gbps = 0.0;
  double tc_int8_tops = 0.0;
  double tc_fp8_tops = 0.0;
  double tc_fp4_tops = 0.0;
  double tc_fp16_16_tf = 0.0;
  double tc_fp16_32_tf = 0.0;
  double tc_bf16_tf = 0.0;
  double tc_tf32_tf = 0.0;
};

struct LtShapeResult {
  std::string dtype;
  int m = 0, n = 0, k = 0;
  double best_us = 0.0;
  double best_tflops = 0.0;
  int best_algo_idx = -1;
  int tested_algos = 0;
};

LtShapeResult bench_cublaslt_best16(cublasLtHandle_t lt, void* d_ws, std::size_t ws_bytes, void* d_a, void* d_b,
                                    void* d_c, cudaStream_t stream, const char* dtype_name, int m, int n, int k,
                                    cudaDataType_t ab_type, cudaDataType_t cd_type, cublasComputeType_t compute_type,
                                    cudaDataType_t scale_type, bool fast_accum = false, const void* a_scale = nullptr,
                                    const void* b_scale = nullptr, std::int32_t scale_mode = 0) {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t lay_a = nullptr, lay_b = nullptr, lay_c = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;

  auto cleanup = [&] {
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (lay_c) cublasLtMatrixLayoutDestroy(lay_c);
    if (lay_b) cublasLtMatrixLayoutDestroy(lay_b);
    if (lay_a) cublasLtMatrixLayoutDestroy(lay_a);
    if (desc) cublasLtMatmulDescDestroy(desc);
  };

  cublasOperation_t op_a = CUBLAS_OP_T, op_b = CUBLAS_OP_N;
  if (cublasLtMatmulDescCreate(&desc, compute_type, scale_type) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return {dtype_name, m, n, k, 0.0, 0.0, -1, 0};
  }
  if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return {dtype_name, m, n, k, 0.0, 0.0, -1, 0};
  }
  if (fast_accum) {
    const std::int8_t fa = 1;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fa, sizeof(fa));
  }
  if (a_scale && b_scale) {
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale, sizeof(a_scale));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale, sizeof(b_scale));
  }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  if (scale_mode != 0) {
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode));
  }
#else
  (void)scale_mode;
#endif

  if (cublasLtMatrixLayoutCreate(&lay_a, ab_type, k, n, k) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lay_b, ab_type, k, m, k) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&lay_c, cd_type, n, m, n) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                           sizeof(ws_bytes)) != CUBLAS_STATUS_SUCCESS) {
    cleanup();
    return {dtype_name, m, n, k, 0.0, 0.0, -1, 0};
  }

  cublasLtMatmulHeuristicResult_t heur[16];
  int returned = 0;
  const cublasStatus_t hs =
      cublasLtMatmulAlgoGetHeuristic(lt, desc, lay_a, lay_b, lay_c, lay_c, pref, 16, heur, &returned);

  float alpha_f = 1.f, beta_f = 0.f;
  __half alpha_h = __float2half_rn(1.f), beta_h = __float2half_rn(0.f);
  std::int32_t alpha_i = 1, beta_i = 0;
  const void* alpha = (scale_type == CUDA_R_32I) ? static_cast<const void*>(&alpha_i)
                    : (scale_type == CUDA_R_16F) ? static_cast<const void*>(&alpha_h)
                                                 : static_cast<const void*>(&alpha_f);
  const void* beta = (scale_type == CUDA_R_32I) ? static_cast<const void*>(&beta_i)
                   : (scale_type == CUDA_R_16F) ? static_cast<const void*>(&beta_h)
                                                : static_cast<const void*>(&beta_f);

  Event ev0, ev1;
  double best_us = 1e30;
  int best_idx = -1;
  int tested = 0;

  if (hs == CUBLAS_STATUS_SUCCESS && returned > 0) {
    for (int i = 0; i < returned; ++i) {
      if (heur[i].state != CUBLAS_STATUS_SUCCESS) continue;
      bool ok = true;
      for (int w = 0; w < 3; ++w) {
        if (cublasLtMatmul(lt, desc, alpha, d_a, lay_a, d_b, lay_b, beta, d_c, lay_c, d_c, lay_c, &heur[i].algo, d_ws,
                           ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaEventRecord(ev0.e, stream));
      for (int it = 0; it < 10; ++it) {
        cublasLtMatmul(lt, desc, alpha, d_a, lay_a, d_b, lay_b, beta, d_c, lay_c, d_c, lay_c, &heur[i].algo, d_ws,
                       ws_bytes, stream);
      }
      CUDA_CHECK(cudaEventRecord(ev1.e, stream));
      CUDA_CHECK(cudaEventSynchronize(ev1.e));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.e, ev1.e));
      const double us = double(ms) * 1000.0 / 10.0;
      ++tested;
      if (us < best_us) {
        best_us = us;
        best_idx = i;
      }
    }
    if (best_idx >= 0) {
      for (int w = 0; w < 10; ++w) {
        cublasLtMatmul(lt, desc, alpha, d_a, lay_a, d_b, lay_b, beta, d_c, lay_c, d_c, lay_c, &heur[best_idx].algo,
                       d_ws, ws_bytes, stream);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaEventRecord(ev0.e, stream));
      for (int it = 0; it < 30; ++it) {
        cublasLtMatmul(lt, desc, alpha, d_a, lay_a, d_b, lay_b, beta, d_c, lay_c, d_c, lay_c, &heur[best_idx].algo,
                       d_ws, ws_bytes, stream);
      }
      CUDA_CHECK(cudaEventRecord(ev1.e, stream));
      CUDA_CHECK(cudaEventSynchronize(ev1.e));
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.e, ev1.e));
      best_us = double(ms) * 1000.0 / 30.0;
    }
  }

  cleanup();
  const double ops = 2.0 * double(m) * double(n) * double(k);
  const double tflops = (best_idx >= 0 && best_us > 0.0) ? (ops / (best_us * 1e6)) : 0.0;
  return {dtype_name, m, n, k, best_idx >= 0 ? best_us : 0.0, tflops, best_idx, tested};
}

double measure_pcie_gbps(void* dst, const void* src, std::size_t bytes, cudaMemcpyKind kind, int warmup, int reps,
                         cudaStream_t stream) {
  Event ev0, ev1;
  for (int i = 0; i < warmup; ++i) CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaEventRecord(ev0.e, stream));
  for (int i = 0; i < reps; ++i) CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, stream));
  CUDA_CHECK(cudaEventRecord(ev1.e, stream));
  CUDA_CHECK(cudaEventSynchronize(ev1.e));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.e, ev1.e));
  return (double(bytes) * double(reps)) / (double(ms) * 1e6);
}

Ceilings measure_ceilings(cudaStream_t stream) {
  Ceilings c{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  int core_khz = 0, mem_khz = 0, bus_bits = 0, l2 = 0, smem_optin = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&core_khz, cudaDevAttrClockRate, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));

  c.gpu_name = prop.name;
  c.sm_arch = prop.major * 10 + prop.minor;
  c.sms = prop.multiProcessorCount;
  c.l2_bytes = static_cast<std::size_t>(l2);
  c.smem_optin_bytes = static_cast<std::size_t>(smem_optin);
  c.core_clock_mhz = core_khz / 1000;
  c.mem_clock_mhz = mem_khz / 1000;
  c.bus_bits = bus_bits;
  c.theoretical_bw_gbps = gpu::dram_peak_gbps(mem_khz, bus_bits, prop.integrated != 0);

  const std::size_t read_bytes = 512ull << 20;
  const std::size_t copy_bytes = 256ull << 20;
  const std::size_t pageable_bytes = 128ull << 20;
  DevMem d_buf0(read_bytes);
  DevMem d_buf1(copy_bytes);
  DevMem d_sink(4096);
  fill_pattern(d_buf0.ptr, read_bytes, 0x12345678u, stream);
  fill_pattern(d_buf1.ptr, copy_bytes, 0x87654321u, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const int grid = c.sms * 16;
  Event ev0, ev1;

  for (int i = 0; i < 20; ++i)
    stream_read_f4_kernel<<<grid, 256, 0, stream>>>(d_buf0.as<float4>(), read_bytes / sizeof(float4), d_sink.as<float>());
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaEventRecord(ev0.e, stream));
  for (int i = 0; i < 30; ++i)
    stream_read_f4_kernel<<<grid, 256, 0, stream>>>(d_buf0.as<float4>(), read_bytes / sizeof(float4), d_sink.as<float>());
  CUDA_CHECK(cudaEventRecord(ev1.e, stream));
  CUDA_CHECK(cudaEventSynchronize(ev1.e));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.e, ev1.e));
  c.hbm_read_gbps = (double(read_bytes) * 30.0) / (double(ms) * 1e6);

  for (int i = 0; i < 20; ++i)
    stream_copy_f4_kernel<<<grid, 256, 0, stream>>>(d_buf0.as<float4>(), d_buf1.as<float4>(),
                                                    copy_bytes / sizeof(float4));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaEventRecord(ev0.e, stream));
  for (int i = 0; i < 30; ++i)
    stream_copy_f4_kernel<<<grid, 256, 0, stream>>>(d_buf0.as<float4>(), d_buf1.as<float4>(),
                                                    copy_bytes / sizeof(float4));
  CUDA_CHECK(cudaEventRecord(ev1.e, stream));
  CUDA_CHECK(cudaEventSynchronize(ev1.e));
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.e, ev1.e));
  c.hbm_copy_gbps = (double(copy_bytes) * 2.0 * 30.0) / (double(ms) * 1e6);

  for (int i = 0; i < 20; ++i)
    CUDA_CHECK(cudaMemcpyAsync(d_buf1.ptr, d_buf0.ptr, copy_bytes, cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaEventRecord(ev0.e, stream));
  for (int i = 0; i < 30; ++i)
    CUDA_CHECK(cudaMemcpyAsync(d_buf1.ptr, d_buf0.ptr, copy_bytes, cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaEventRecord(ev1.e, stream));
  CUDA_CHECK(cudaEventSynchronize(ev1.e));
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.e, ev1.e));
  c.hbm_d2d_gbps = (double(copy_bytes) * 2.0 * 30.0) / (double(ms) * 1e6);

  {
    PinnedHostMem h_pin(copy_bytes);
    std::memset(h_pin.ptr, 0x5A, copy_bytes);
    c.pcie_pinned_h2d_gbps = measure_pcie_gbps(d_buf1.ptr, h_pin.ptr, copy_bytes, cudaMemcpyHostToDevice, 5, 15, stream);
    c.pcie_pinned_d2h_gbps = measure_pcie_gbps(h_pin.ptr, d_buf1.ptr, copy_bytes, cudaMemcpyDeviceToHost, 5, 15, stream);
    std::vector<std::uint8_t> h_page(pageable_bytes, 0x3C);
    c.pcie_pageable_d2h_gbps =
        measure_pcie_gbps(h_page.data(), d_buf1.ptr, pageable_bytes, cudaMemcpyDeviceToHost, 3, 8, stream);
  }

  d_buf0 = DevMem();
  d_buf1 = DevMem();

  cublasLtHandle_t lt = nullptr;
  if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasLtCreate failed");
  const std::size_t ws_bytes = 64ull << 20;
  DevMem d_ws(ws_bytes);

  const int max_m = k_dit_m_still, max_n = k_dit_ffn, max_k = k_dit_dim;
  DevMem d_a(std::size_t(max_n) * max_k * 4);
  DevMem d_b(std::size_t(max_m) * max_k * 4);
  DevMem d_c(std::size_t(max_m) * max_n * 4);
  DevMem d_one(256);
  fill_f32(d_one.ptr, 16, 1.0f, stream);
  CUDA_CHECK(cudaMemsetAsync(d_c.ptr, 0, d_c.bytes, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const int shapes[2][3] = {{k_dit_m_still, k_dit_dim, k_dit_dim}, {k_dit_m_still, k_dit_ffn, k_dit_dim}};
  std::vector<LtShapeResult> lt_rows;

  for (const auto& s : shapes) {
    const int m = s[0], n = s[1], k = s[2];
    fill_pattern(d_a.ptr, std::size_t(n) * k, 0x10101010u, stream);
    fill_pattern(d_b.ptr, std::size_t(m) * k, 0x20202020u, stream);
    auto r_i8 = bench_cublaslt_best16(lt, d_ws.ptr, ws_bytes, d_a.ptr, d_b.ptr, d_c.ptr, stream, "INT8 (INT32 acc)", m,
                                      n, k, CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I, CUDA_R_32I);
    c.tc_int8_tops = std::max(c.tc_int8_tops, r_i8.best_tflops);
    lt_rows.push_back(r_i8);

    if (c.sm_arch >= 89) {
      CUDA_CHECK(cudaMemsetAsync(d_a.ptr, 0x38, std::size_t(n) * k, stream));
      CUDA_CHECK(cudaMemsetAsync(d_b.ptr, 0x38, std::size_t(m) * k, stream));
      auto r_fp8 = bench_cublaslt_best16(lt, d_ws.ptr, ws_bytes, d_a.ptr, d_b.ptr, d_c.ptr, stream,
                                         "FP8 E4M3 (fast_accum)", m, n, k, CUDA_R_8F_E4M3, CUDA_R_16BF,
                                         CUBLAS_COMPUTE_32F, CUDA_R_32F, true, d_one.ptr, d_one.ptr);
      c.tc_fp8_tops = std::max(c.tc_fp8_tops, r_fp8.best_tflops);
      lt_rows.push_back(r_fp8);
    }

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
    if (c.sm_arch >= 120) {
      DevMem d_sa(align256(std::size_t(n) * (k / 16) + 4096));
      DevMem d_sb(align256(std::size_t(m) * (k / 16) + 4096));
      CUDA_CHECK(cudaMemsetAsync(d_sa.ptr, 0x38, d_sa.bytes, stream));
      CUDA_CHECK(cudaMemsetAsync(d_sb.ptr, 0x38, d_sb.bytes, stream));
      CUDA_CHECK(cudaMemsetAsync(d_a.ptr, 0x22, std::size_t(n) * (k / 2), stream));
      CUDA_CHECK(cudaMemsetAsync(d_b.ptr, 0x22, std::size_t(m) * (k / 2), stream));
      auto r_fp4 = bench_cublaslt_best16(lt, d_ws.ptr, ws_bytes, d_a.ptr, d_b.ptr, d_c.ptr, stream,
                                         "FP4 E2M1 (NVFP4)", m, n, k, CUDA_R_4F_E2M1, CUDA_R_16BF,
                                         CUBLAS_COMPUTE_32F, CUDA_R_32F, false, d_sa.ptr, d_sb.ptr,
                                         static_cast<std::int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3));
      c.tc_fp4_tops = std::max(c.tc_fp4_tops, r_fp4.best_tflops);
      if (r_fp4.best_tflops > 0.0) lt_rows.push_back(r_fp4);
    }
#endif

    fill_f16(d_a.ptr, std::size_t(n) * k, 0.25f, stream);
    fill_f16(d_b.ptr, std::size_t(m) * k, 0.25f, stream);
    auto r_f16_16 = bench_cublaslt_best16(lt, d_ws.ptr, ws_bytes, d_a.ptr, d_b.ptr, d_c.ptr, stream, "FP16 (FP16 acc)",
                                          m, n, k, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F, CUDA_R_16F);
    c.tc_fp16_16_tf = std::max(c.tc_fp16_16_tf, r_f16_16.best_tflops);
    lt_rows.push_back(r_f16_16);

    auto r_f16_32 = bench_cublaslt_best16(lt, d_ws.ptr, ws_bytes, d_a.ptr, d_b.ptr, d_c.ptr, stream, "FP16 (FP32 acc)",
                                          m, n, k, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    c.tc_fp16_32_tf = std::max(c.tc_fp16_32_tf, r_f16_32.best_tflops);
    lt_rows.push_back(r_f16_32);

    fill_bf16(d_a.ptr, std::size_t(n) * k, 0.25f, stream);
    fill_bf16(d_b.ptr, std::size_t(m) * k, 0.25f, stream);
    auto r_bf16 = bench_cublaslt_best16(lt, d_ws.ptr, ws_bytes, d_a.ptr, d_b.ptr, d_c.ptr, stream, "BF16 (FP32 acc)", m,
                                        n, k, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    c.tc_bf16_tf = std::max(c.tc_bf16_tf, r_bf16.best_tflops);
    lt_rows.push_back(r_bf16);

    fill_f32(d_a.ptr, std::size_t(n) * k, 0.25f, stream);
    fill_f32(d_b.ptr, std::size_t(m) * k, 0.25f, stream);
    auto r_tf32 = bench_cublaslt_best16(lt, d_ws.ptr, ws_bytes, d_a.ptr, d_b.ptr, d_c.ptr, stream, "TF32 (FP32 acc)", m,
                                        n, k, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F);
    c.tc_tf32_tf = std::max(c.tc_tf32_tf, r_tf32.best_tflops);
    lt_rows.push_back(r_tf32);
  }

  cublasLtDestroy(lt);

  std::printf("\n## Section 1 — Live Empirical Silicon Ceilings\n\n");
  std::printf("- **GPU**: `%s` (`sm_%d`, %d SMs, L2 = %.1f MiB, SMEM opt-in = %.1f KiB)\n", c.gpu_name.c_str(),
              c.sm_arch, c.sms, double(c.l2_bytes) / (1024.0 * 1024.0), double(c.smem_optin_bytes) / 1024.0);
  std::printf("- **Clocks & Bus**: Core=%d MHz, Mem=%d MHz, Bus=%d-bit, Theoretical Bus = **%.1f GB/s**\n\n",
              c.core_clock_mhz, c.mem_clock_mhz, c.bus_bits, c.theoretical_bw_gbps);
  std::printf("| Ceiling Metric | Shape / Size | Measured | %% Theoretical Bus |\n");
  std::printf("|---|---:|---:|---:|\n");
  std::printf("| `HBM_READ` (`float4 __ldg`) | 512 MiB | **%.1f GB/s** | %.1f%% |\n", c.hbm_read_gbps,
              100.0 * c.hbm_read_gbps / c.theoretical_bw_gbps);
  std::printf("| `HBM_COPY` (`float4`) | 256+256 MiB | **%.1f GB/s** | %.1f%% |\n", c.hbm_copy_gbps,
              100.0 * c.hbm_copy_gbps / c.theoretical_bw_gbps);
  std::printf("| `HBM_D2D` (`cudaMemcpyAsync`) | 256+256 MiB | **%.1f GB/s** | %.1f%% |\n", c.hbm_d2d_gbps,
              100.0 * c.hbm_d2d_gbps / c.theoretical_bw_gbps);
  std::printf("| `PCIE_PINNED_H2D` | 256 MiB | **%.2f GB/s** | — |\n", c.pcie_pinned_h2d_gbps);
  std::printf("| `PCIE_PINNED_D2H` | 256 MiB | **%.2f GB/s** | — |\n", c.pcie_pinned_d2h_gbps);
  std::printf("| `PCIE_PAGEABLE_D2H` | 128 MiB | **%.2f GB/s** (%.1fx slower) | — |\n", c.pcie_pageable_d2h_gbps,
              c.pcie_pageable_d2h_gbps > 0.0 ? c.pcie_pinned_d2h_gbps / c.pcie_pageable_d2h_gbps : 0.0);
  for (const auto& r : lt_rows) {
    const bool is_tops = r.dtype.find("INT8") != std::string::npos || r.dtype.find("FP8") != std::string::npos ||
                         r.dtype.find("FP4") != std::string::npos;
    std::printf("| `cuBLASLt` %s (best/%d, idx=%d) | %dx%dx%d | **%.2f %s** (%.1f us) | — |\n", r.dtype.c_str(),
                r.tested_algos, r.best_algo_idx, r.m, r.n, r.k, r.best_tflops, is_tops ? "TOPS" : "TFLOP/s", r.best_us);
  }
  std::printf("\n- **Peak TC Ceilings**: `TC_INT8` = **%.2f TOPS**", c.tc_int8_tops);
  if (c.tc_fp8_tops > 0.0) std::printf(", `TC_FP8` = **%.2f TOPS**", c.tc_fp8_tops);
  if (c.tc_fp4_tops > 0.0) std::printf(", `TC_FP4` = **%.2f TOPS**", c.tc_fp4_tops);
  std::printf(", `TC_FP16_16` = **%.2f TF**, `TC_BF16` = **%.2f TF**, `TC_TF32` = **%.2f TF**\n\n", c.tc_fp16_16_tf,
              c.tc_bf16_tf, c.tc_tf32_tf);
  std::fflush(stdout);
  return c;
}

struct Timing3 {
  double cold_us = 0.0;
  double warm_us = 0.0;
  double eager_us = 0.0;
  int n_slots = 0;
  bool graph_ok = true;
};

int choose_slots(std::size_t slot_bytes, std::size_t l2_bytes) {
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const std::size_t max_pool = std::min<std::size_t>(4ull << 30, free_b / 3);
  const std::size_t min_pool = std::max<std::size_t>(64ull << 20, 2ull * l2_bytes);
  if (slot_bytes == 0) return 2;
  std::size_t n = (min_pool + slot_bytes - 1) / slot_bytes;
  if (n < 2 && slot_bytes < min_pool) n = 2;
  if (n < 1) n = 1;
  const std::size_t cap = std::max<std::size_t>(1, max_pool / slot_bytes);
  if (n > cap) n = cap;
  if (n > 24) n = 24;
  return static_cast<int>(n);
}

Timing3 measure_kernel_3way(int n_slots, cudaStream_t stream, const std::function<void(int, cudaStream_t)>& launch) {
  Timing3 t{};
  t.n_slots = n_slots;
  Event ev0, ev1;

  for (int i = 0; i < std::min(n_slots, 2); ++i) launch(i % n_slots, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  CUDA_CHECK(cudaEventRecord(ev0.e, stream));
  launch(0, stream);
  CUDA_CHECK(cudaEventRecord(ev1.e, stream));
  CUDA_CHECK(cudaEventSynchronize(ev1.e));
  float probe_ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&probe_ms, ev0.e, ev1.e));

  const bool slow = probe_ms >= 15.0f;
  const int calls_per_graph = slow ? std::max(1, n_slots) : (n_slots * 2);
  const double probe_graph_ms = std::max(0.05, double(probe_ms) * calls_per_graph);
  const int graph_reps = slow ? std::clamp(int(std::ceil(80.0 / probe_graph_ms)), 1, 3)
                              : std::clamp(int(std::ceil(40.0 / probe_graph_ms)), 1, 12);

  cudaGraph_t g_cold = nullptr;
  cudaGraphExec_t exec_cold = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int i = 0; i < calls_per_graph; ++i) launch(i % n_slots, stream);
  const cudaError_t cap_err = cudaStreamEndCapture(stream, &g_cold);
  if (cap_err == cudaSuccess && g_cold != nullptr) {
    CUDA_CHECK(cudaGraphInstantiate(&exec_cold, g_cold, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(exec_cold, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(ev0.e, stream));
    for (int r = 0; r < graph_reps; ++r) CUDA_CHECK(cudaGraphLaunch(exec_cold, stream));
    CUDA_CHECK(cudaEventRecord(ev1.e, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1.e));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.e, ev1.e));
    t.cold_us = double(ms) * 1000.0 / double(graph_reps * calls_per_graph);
    cudaGraphExecDestroy(exec_cold);
    cudaGraphDestroy(g_cold);
  } else {
    cudaGetLastError();
    t.graph_ok = false;
  }

  const int warm_calls = slow ? 2 : std::min(calls_per_graph, 16);
  const int warm_reps = slow ? 1 : std::clamp(int(std::ceil(25.0 / std::max(0.05, double(probe_ms) * warm_calls))), 1, 12);
  if (t.graph_ok) {
    cudaGraph_t g_warm = nullptr;
    cudaGraphExec_t exec_warm = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < warm_calls; ++i) launch(0, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &g_warm));
    CUDA_CHECK(cudaGraphInstantiate(&exec_warm, g_warm, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphLaunch(exec_warm, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaEventRecord(ev0.e, stream));
    for (int r = 0; r < warm_reps; ++r) CUDA_CHECK(cudaGraphLaunch(exec_warm, stream));
    CUDA_CHECK(cudaEventRecord(ev1.e, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1.e));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0.e, ev1.e));
    t.warm_us = double(ms) * 1000.0 / double(warm_reps * warm_calls);
    cudaGraphExecDestroy(exec_warm);
    cudaGraphDestroy(g_warm);
  }

  const int eager_reps = slow ? 1 : std::min(graph_reps, 4);
  CUDA_CHECK(cudaEventRecord(ev0.e, stream));
  for (int r = 0; r < eager_reps; ++r)
    for (int i = 0; i < calls_per_graph; ++i) launch(i % n_slots, stream);
  CUDA_CHECK(cudaEventRecord(ev1.e, stream));
  CUDA_CHECK(cudaEventSynchronize(ev1.e));
  float eager_ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&eager_ms, ev0.e, ev1.e));
  t.eager_us = double(eager_ms) * 1000.0 / double(eager_reps * calls_per_graph);
  if (!t.graph_ok) t.cold_us = t.eager_us;

  return t;
}

struct BenchRow {
  std::string section;
  std::string name;
  std::string shape;
  double work = 0.0;
  std::string unit;
  Timing3 t{};
  double achieved = 0.0;
  std::string ref_label;
  double ref_ceiling = 0.0;
  double pct_sol = 0.0;
  double bar_pct = 0.0;
  std::string status;
};

bool want_kernel(const std::string& filter, const std::string& name, const std::string& shape = "") {
  if (filter.empty()) return true;
  return name.find(filter) != std::string::npos || shape.find(filter) != std::string::npos;
}

linear::Weight make_int4_device_weight(DevMem& mem, int rows, int cols, int rank, int grp, cudaStream_t s) {
  mem = DevMem(linear::int4::weight_bytes(rows, cols, rank, grp));
  linear::Weight w = linear::int4::place_weight(mem.ptr, rows, cols, rank, grp);
  fill_pattern(w.codes, std::size_t(rows) * (cols / 2), 0x33445566u, s);
  DevMem d_ws_nk(std::size_t(rows) * (cols / grp) * sizeof(__half));
  DevMem d_ld_raw(rank > 0 ? std::size_t(rank) * cols * sizeof(__nv_bfloat16) : 256);
  DevMem d_sm(std::size_t(cols) * sizeof(__nv_bfloat16));
  fill_f16(d_ws_nk.ptr, std::size_t(rows) * (cols / grp), 0.05f, s);
  if (rank > 0) fill_bf16(d_ld_raw.ptr, std::size_t(rank) * cols, 0.02f, s);
  fill_bf16(d_sm.ptr, std::size_t(cols), 1.0f, s);
  linear::int4::prepare_weight(d_ws_nk.as<__half>(), rank > 0 ? d_ld_raw.as<__nv_bfloat16>() : nullptr,
                               d_sm.as<__nv_bfloat16>(), w, s);
  if (w.lora_up && rank > 0) fill_bf16(const_cast<__nv_bfloat16*>(w.lora_up), std::size_t(rows) * rank, 0.02f, s);
  CUDA_CHECK(cudaStreamSynchronize(s));
  return w;
}

linear::Weight make_nvfp4_device_weight(DevMem& mem, int rows, int cols, int rank, cudaStream_t s) {
  mem = DevMem(linear::nvfp4::weight_bytes(rows, cols, true, rank));
  linear::Weight w = linear::nvfp4::place_weight(mem.ptr, rows, cols, 0, true, rank);
  fill_pattern(w.codes, std::size_t(rows) * (cols / 2), 0x44556677u, s);
  const std::size_t bs_bytes =
      std::size_t(linear::nvfp4::scale_k64_count(cols)) * linear::nvfp4::scale_row_stride(rows) * 4u;
  CUDA_CHECK(cudaMemsetAsync(const_cast<std::uint8_t*>(w.block_scale), 0x38, bs_bytes, s));
  fill_f32(w.scale, 1, 1.0f, s);
  fill_bf16(const_cast<__nv_bfloat16*>(w.smooth_scale), cols, 1.0f, s);
  if (rank > 0) {
    fill_bf16(const_cast<__nv_bfloat16*>(w.lora_up), std::size_t(rows) * rank, 0.02f, s);
    fill_bf16(const_cast<__nv_bfloat16*>(w.lora_down), std::size_t(rank) * cols, 0.02f, s);
  }
  CUDA_CHECK(cudaStreamSynchronize(s));
  return w;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (char ch : s) {
    if (ch == '"' || ch == '\\') out.push_back('\\');
    out.push_back(ch);
  }
  return out;
}

void write_json(const std::string& path, const Ceilings& c, const std::vector<BenchRow>& rows) {
  const std::filesystem::path p(path);
  if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
  std::FILE* fp = os::open_file_write(p);
  if (!fp) throw std::runtime_error("failed to open json output: " + path);

  std::fprintf(fp, "{\n");
  std::fprintf(fp, "  \"ceilings\": {\n");
  std::fprintf(fp, "    \"gpu_name\": \"%s\",\n", json_escape(c.gpu_name).c_str());
  std::fprintf(fp, "    \"sm_arch\": %d,\n", c.sm_arch);
  std::fprintf(fp, "    \"sms\": %d,\n", c.sms);
  std::fprintf(fp, "    \"l2_bytes\": %zu,\n", c.l2_bytes);
  std::fprintf(fp, "    \"theoretical_bw_gbps\": %.3f,\n", c.theoretical_bw_gbps);
  std::fprintf(fp, "    \"hbm_read_gbps\": %.3f,\n", c.hbm_read_gbps);
  std::fprintf(fp, "    \"hbm_copy_gbps\": %.3f,\n", c.hbm_copy_gbps);
  std::fprintf(fp, "    \"hbm_d2d_gbps\": %.3f,\n", c.hbm_d2d_gbps);
  std::fprintf(fp, "    \"pcie_pinned_h2d_gbps\": %.3f,\n", c.pcie_pinned_h2d_gbps);
  std::fprintf(fp, "    \"pcie_pinned_d2h_gbps\": %.3f,\n", c.pcie_pinned_d2h_gbps);
  std::fprintf(fp, "    \"pcie_pageable_d2h_gbps\": %.3f,\n", c.pcie_pageable_d2h_gbps);
  std::fprintf(fp, "    \"tc_int8_tops\": %.3f,\n", c.tc_int8_tops);
  std::fprintf(fp, "    \"tc_fp8_tops\": %.3f,\n", c.tc_fp8_tops);
  std::fprintf(fp, "    \"tc_fp4_tops\": %.3f,\n", c.tc_fp4_tops);
  std::fprintf(fp, "    \"tc_fp16_16_tf\": %.3f,\n", c.tc_fp16_16_tf);
  std::fprintf(fp, "    \"tc_bf16_tf\": %.3f,\n", c.tc_bf16_tf);
  std::fprintf(fp, "    \"tc_tf32_tf\": %.3f\n", c.tc_tf32_tf);
  std::fprintf(fp, "  },\n");
  std::fprintf(fp, "  \"benchmarks\": [\n");
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    std::fprintf(
        fp,
        "    {\"section\": \"%s\", \"name\": \"%s\", \"shape\": \"%s\", \"slots\": %d, \"cold_us\": %.3f, "
        "\"warm_us\": %.3f, \"eager_us\": %.3f, \"achieved\": %.3f, \"unit\": \"%s\", \"ref_label\": \"%s\", "
        "\"ref_ceiling\": %.3f, \"pct_sol\": %.2f, \"bar_pct\": %.1f, \"status\": \"%s\"}%s\n",
        json_escape(r.section).c_str(), json_escape(r.name).c_str(), json_escape(r.shape).c_str(), r.t.n_slots,
        r.t.cold_us, r.t.warm_us, r.t.eager_us, r.achieved, json_escape(r.unit).c_str(),
        json_escape(r.ref_label).c_str(), r.ref_ceiling, r.pct_sol, r.bar_pct, json_escape(r.status).c_str(),
        (i + 1 < rows.size()) ? "," : "");
  }
  std::fprintf(fp, "  ]\n");
  std::fprintf(fp, "}\n");
  os::sync_file(fp, p);
  std::fclose(fp);
}

void print_section_table(const char* title, const std::vector<BenchRow>& all, const char* section, const char* work_hdr) {
  std::vector<const BenchRow*> sub;
  for (const auto& r : all)
    if (r.section == section) sub.push_back(&r);
  if (sub.empty()) return;
  std::sort(sub.begin(), sub.end(), [](const BenchRow* a, const BenchRow* b) { return a->pct_sol < b->pct_sol; });

  int fail_cnt = 0;
  std::printf("## %s (Ranked Worst First)\n\n", title);
  std::printf("| Kernel | Shape | %s | Slots | Cold (us) | Warm (us) | Achieved | Emp Ceiling | %% Emp SOL | Bar | Status |\n",
              work_hdr);
  std::printf("|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|\n");
  for (const BenchRow* r : sub) {
    if (r->status == "FAIL") ++fail_cnt;
    std::printf("| `%s` | `%s` | %.2f | %d | %.1f | %.1f | **%.2f %s** | `%s` (%.1f) | **%.1f%%** | >=%.0f%% | %s |\n",
                r->name.c_str(), r->shape.c_str(), r->work, r->t.n_slots, r->t.cold_us, r->t.warm_us, r->achieved,
                r->unit.c_str(), r->ref_label.c_str(), r->ref_ceiling, r->pct_sol, r->bar_pct, r->status.c_str());
  }
  std::printf("\nSummary (%s): **%d / %zu** below bar.\n\n", section, fail_cnt, sub.size());
}

}

int main(int argc, char** argv) {
  return test_gpu::run("kernels_roofline", [&] {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    if (prop.major < 8) throw check::Skip{"requires sm_80+"};

    std::string filter;
    std::string json_path;
    bool strict = false;
    for (int i = 1; i < argc; ++i) {
      if ((std::strcmp(argv[i], "--filter") == 0 || std::strcmp(argv[i], "--only") == 0) && i + 1 < argc) {
        filter = argv[++i];
      } else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
        json_path = argv[++i];
      } else if (std::strcmp(argv[i], "--strict") == 0) {
        strict = true;
      }
    }

    const gpu::Facts facts = gpu::read(0);
    const bool has_fp8 = facts.cc >= 89;
    const bool has_nvfp4 = gpu::supported(linear::Format::nvfp4, facts);

    Stream stream;
    Ceilings ceil = measure_ceilings(stream.s);
    const double attn_tc_ref = (has_fp8 && ceil.tc_fp8_tops > 0.0) ? ceil.tc_fp8_tops : ceil.tc_int8_tops;
    const char* attn_tc_lbl = (has_fp8 && ceil.tc_fp8_tops > 0.0) ? "TC_FP8" : "TC_INT8";
    const double fp4_tc_ref = ceil.tc_fp4_tops > 0.0 ? ceil.tc_fp4_tops : (2.0 * attn_tc_ref);
    const char* fp4_tc_lbl = ceil.tc_fp4_tops > 0.0 ? "TC_FP4" : "2xTC_FP8";

    std::vector<BenchRow> rows_out;

    auto record_hbm = [&](const std::string& name, const std::string& shape, std::size_t bytes_moved, Timing3 t) {
      const double gbps = double(bytes_moved) / (t.cold_us * 1e3);
      const double pct = 100.0 * gbps / ceil.hbm_copy_gbps;
      rows_out.push_back(BenchRow{
          "HBM", name, shape, double(bytes_moved) / (1024.0 * 1024.0), "GB/s", t, gbps, "HBM_COPY", ceil.hbm_copy_gbps,
          pct, k_hbm_bar_pct, pct >= k_hbm_bar_pct ? "PASS" : "FAIL",
      });
    };

    auto record_tc = [&](const char* section, const std::string& name, const std::string& shape, double ops, Timing3 t,
                         const char* ref_label, double ref_sol, const char* unit = "TOPS") {
      const double tops = ops / (t.cold_us * 1e6);
      const double pct = ref_sol > 0.0 ? (100.0 * tops / ref_sol) : 0.0;
      const char* status = pct >= k_tc_ideal_pct ? "PASS(ideal)" : (pct >= k_tc_bar_pct ? "PASS" : "FAIL");
      rows_out.push_back(BenchRow{
          section, name, shape, ops / 1e12, unit, t, tops, ref_label, ref_sol, pct, k_tc_bar_pct, status,
      });
    };

    for (const ShapeCase& sc : k_canonical_m) {
      const int m = sc.rows;
      const std::string mtag = std::string(sc.tag) + ":" + std::to_string(m);

      if (want_kernel(filter, "w4a8::fused_q256_lora_down_r32(HasNorm=false)", mtag)) {
        const int cols = k_dit_dim;
        DevMem w_mem;
        const linear::Weight w = make_int4_device_weight(w_mem, cols, cols, k_dit_rank, k_dit_group, stream.s);
        const std::size_t in_b = align256(std::size_t(m) * cols * sizeof(__nv_bfloat16));
        const std::size_t out_b = align256(linear::w4a8::coded_bytes(linear::Input::plain, m, cols, k_dit_rank, k_dit_group));
        const int n_slots = choose_slots(in_b + out_b, ceil.l2_bytes);
        DevMem d_in(in_b * n_slots), d_out(out_b * n_slots);
        fill_bf16(d_in.ptr, (in_b * n_slots) / 2, 0.4f, stream.s);
        auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
          linear::w4a8::quantize(linear::Input::plain, d_in.as<__nv_bfloat16>(slot * in_b), m, cols, w,
                                 d_out.as<void>(slot * out_b), s);
        });
        const std::size_t bytes = std::size_t(m) * cols * 3 + std::size_t(m) * (cols / k_dit_group) * 2 +
                                  std::size_t(m) * k_dit_rank * 2;
        record_hbm("w4a8::fused_q256_lora_down_r32(HasNorm=false)", mtag + "x5376", bytes, t);
      }

      for (bool emit_res : {false, true}) {
        const std::string kname = emit_res ? "w4a8::fused_q256_lora_down_r32(HasNorm=true,+res,emit)"
                                           : "w4a8::fused_q256_lora_down_r32(HasNorm=true)";
        if (!want_kernel(filter, kname, mtag)) continue;
        const int cols = k_dit_dim;
        DevMem w_mem;
        const linear::Weight w = make_int4_device_weight(w_mem, cols, cols, k_dit_rank, k_dit_group, stream.s);
        const std::size_t x_b = align256(std::size_t(m) * cols * sizeof(__nv_bfloat16));
        const std::size_t out_b = align256(linear::w4a8::coded_bytes(linear::Input::plain, m, cols, k_dit_rank, k_dit_group));
        const std::size_t slot_b = x_b * (emit_res ? 3 : 1) + out_b;
        const int n_slots = choose_slots(slot_b, ceil.l2_bytes);
        DevMem d_x(x_b * n_slots), d_y(emit_res ? x_b * n_slots : 256), d_em(emit_res ? x_b * n_slots : 256),
            d_out(out_b * n_slots);
        DevMem d_nw(align256(cols * sizeof(__nv_bfloat16))), d_sh(align256(cols * sizeof(float))),
            d_sc(align256(cols * sizeof(float))), d_g(align256(cols * sizeof(float))),
            d_rng(align256(sizeof(norm::Range)));
        fill_bf16(d_x.ptr, (x_b * n_slots) / 2, 0.4f, stream.s);
        if (emit_res) fill_bf16(d_y.ptr, (x_b * n_slots) / 2, 0.2f, stream.s);
        fill_bf16(d_nw.ptr, cols, 1.0f, stream.s);
        fill_f32(d_sh.ptr, cols, 0.01f, stream.s);
        fill_f32(d_sc.ptr, cols, 0.05f, stream.s);
        fill_f32(d_g.ptr, cols, 0.1f, stream.s);
        const norm::Range h_rng{0, m, 0};
        CUDA_CHECK(cudaMemcpyAsync(d_rng.ptr, &h_rng, sizeof(h_rng), cudaMemcpyHostToDevice, stream.s));
        auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
          linear::Norm n{d_nw.as<__nv_bfloat16>(), 1e-6f, d_sh.as<float>(), d_sc.as<float>(), cols,
                         d_rng.as<norm::Range>(), 1,
                         emit_res ? std::optional<linear::Residual>({d_y.as<__nv_bfloat16>(slot * x_b), d_g.as<float>()})
                                  : std::nullopt};
          linear::w4a8::quantize_norm(n, d_x.as<__nv_bfloat16>(slot * x_b), 0, m, cols, w,
                                      d_out.as<void>(slot * out_b), emit_res ? d_em.as<__nv_bfloat16>(slot * x_b) : nullptr,
                                      s);
        });
        const std::size_t bytes = std::size_t(m) * cols * (emit_res ? 9 : 3) +
                                  std::size_t(m) * (cols / k_dit_group) * 2 + std::size_t(m) * k_dit_rank * 2;
        record_hbm(kname, mtag + "x5376", bytes, t);
      }

      for (bool has_res : {false, true}) {
        const std::string kname = has_res ? "int8::quantize_norm_rows(+res)" : "int8::quantize_norm_rows_pair_g21";
        if (!want_kernel(filter, kname, mtag)) continue;
        const int cols = k_dit_dim;
        const std::size_t x_b = align256(std::size_t(m) * cols * sizeof(__nv_bfloat16));
        const std::size_t out_b = align256(linear::int8::coded_bytes(linear::Input::plain, m, cols));
        const int n_slots = choose_slots(x_b * (has_res ? 2 : 1) + out_b, ceil.l2_bytes);
        DevMem d_x(x_b * n_slots), d_y(has_res ? x_b * n_slots : 256), d_out(out_b * n_slots);
        DevMem d_nw(align256(cols * sizeof(__nv_bfloat16))), d_sh(align256(cols * sizeof(float))),
            d_sc(align256(cols * sizeof(float))), d_g(align256(cols * sizeof(float))),
            d_rng(align256(sizeof(norm::Range)));
        fill_bf16(d_x.ptr, (x_b * n_slots) / 2, 0.4f, stream.s);
        if (has_res) fill_bf16(d_y.ptr, (x_b * n_slots) / 2, 0.2f, stream.s);
        fill_bf16(d_nw.ptr, cols, 1.0f, stream.s);
        fill_f32(d_sh.ptr, cols, 0.01f, stream.s);
        fill_f32(d_sc.ptr, cols, 0.05f, stream.s);
        fill_f32(d_g.ptr, cols, 0.1f, stream.s);
        const norm::Range h_rng{0, m, 0};
        CUDA_CHECK(cudaMemcpyAsync(d_rng.ptr, &h_rng, sizeof(h_rng), cudaMemcpyHostToDevice, stream.s));
        auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
          linear::Norm n{d_nw.as<__nv_bfloat16>(), 1e-6f, d_sh.as<float>(), d_sc.as<float>(), cols,
                         d_rng.as<norm::Range>(), 1,
                         has_res ? std::optional<linear::Residual>({d_y.as<__nv_bfloat16>(slot * x_b), d_g.as<float>()})
                                 : std::nullopt};
          linear::int8::quantize_norm(n, d_x.as<__nv_bfloat16>(slot * x_b), 0, m, cols, d_out.as<void>(slot * out_b), s);
        });
        const std::size_t bytes = std::size_t(m) * cols * (has_res ? 7 : 3) + std::size_t(m) * 4;
        record_hbm(kname, mtag + "x5376", bytes, t);
      }

      for (int cols : {k_dit_attn_dim, k_dit_ffn}) {
        const std::string shape = mtag + "x" + std::to_string(cols);
        if (!want_kernel(filter, "int8::quantize_rows", shape)) continue;
        const std::size_t in_b = align256(std::size_t(m) * cols * sizeof(__nv_bfloat16));
        const std::size_t out_b = align256(linear::int8::coded_bytes(linear::Input::plain, m, cols));
        const int n_slots = choose_slots(in_b + out_b, ceil.l2_bytes);
        DevMem d_in(in_b * n_slots), d_out(out_b * n_slots);
        fill_bf16(d_in.ptr, (in_b * n_slots) / 2, 0.4f, stream.s);
        auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
          linear::int8::quantize(linear::Input::plain, d_in.as<__nv_bfloat16>(slot * in_b), m, cols,
                                 d_out.as<void>(slot * out_b), s);
        });
        record_hbm("int8::quantize_rows", shape, std::size_t(m) * cols * 3 + std::size_t(m) * 4, t);
      }

      if (want_kernel(filter, "spark::quantize_q", mtag) || want_kernel(filter, "spark::quantize_summarize_kv", mtag)) {
        const int heads = k_dit_heads, hd = k_dit_head_dim;
        const auto dims = attn::spark::make_dims(m, m, heads, sc.video_tokens, k_spark_topk);
        const std::size_t qkv_b = align256(std::size_t(m) * 3 * heads * hd * sizeof(__nv_bfloat16));
        const std::size_t ws_b = align256(attn::spark_bytes(m, heads));
        const int n_slots = choose_slots(qkv_b + ws_b, ceil.l2_bytes);
        DevMem d_qkv(qkv_b * n_slots), d_ws(ws_b * n_slots);
        DevMem d_qn(align256(std::size_t(heads) * hd * sizeof(__nv_bfloat16)));
        DevMem d_kn(align256(std::size_t(heads) * hd * sizeof(__nv_bfloat16)));
        DevMem d_rope(align256(std::size_t(m) * hd * 2 * sizeof(__nv_bfloat16)));
        DevMem d_qperm(align256(std::size_t(heads) * sc.video_tokens * sizeof(std::int32_t)));
        DevMem d_kperm(align256(std::size_t(heads) * sc.video_tokens * sizeof(std::int32_t)));
        DevMem d_ord(align256(std::size_t(heads) * m * sizeof(std::int32_t)));
        fill_bf16(d_qkv.ptr, (qkv_b * n_slots) / 2, 0.25f, stream.s);
        fill_bf16(d_qn.ptr, std::size_t(heads) * hd, 1.0f, stream.s);
        fill_bf16(d_kn.ptr, std::size_t(heads) * hd, 1.0f, stream.s);
        fill_bf16(d_rope.ptr, std::size_t(m) * hd * 2, 0.5f, stream.s);
        fill_identity_i32(d_qperm.as<std::int32_t>(), heads, sc.video_tokens, stream.s);
        fill_identity_i32(d_kperm.as<std::int32_t>(), heads, sc.video_tokens, stream.s);
        fill_identity_i32(d_ord.as<std::int32_t>(), heads, m, stream.s);
        CUDA_CHECK(cudaStreamSynchronize(stream.s));

        auto make_src = [&](int slot) {
          const auto* qkv = d_qkv.as<__nv_bfloat16>(slot * qkv_b);
          const long long w = 1LL * heads * hd;
          return attn::Source{qkv, qkv + w, qkv + 2 * w, 3 * w, hd, attn::Input::qkv,
                              d_qn.as<__nv_bfloat16>(), d_kn.as<__nv_bfloat16>(), d_rope.as<__nv_bfloat16>(), 1e-6f, m};
        };

        const std::string shape = mtag + ",H56,D128";
        if (want_kernel(filter, "spark::quantize_q", mtag)) {
          auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
            auto bufs = attn::spark::carve(d_ws.as<void>(slot * ws_b), dims);
            CUDA_CHECK(cudaMemsetAsync(bufs.v_scale, 0, std::size_t(heads) * hd * sizeof(float), s));
            attn::spark::quantize_qkv_fast(make_src(slot), dims, d_qperm.as<std::int32_t>(), d_ord.as<std::int32_t>(),
                                           bufs, s);
          });
          const int k_stride = dims.tiles > 32 ? std::max(1, dims.tiles / 32) : 1;
          const int n_samp = (dims.tiles + k_stride - 1) / k_stride;
          const std::size_t bytes = 5ull * m * heads * hd + 4ull * m * heads +
                                    2ull * n_samp * attn::tile * heads * hd + 5ull * heads * dims.tiles * hd;
          record_hbm("spark::quantize_q", shape, bytes, t);
        }

        if (want_kernel(filter, "spark::quantize_summarize_kv", mtag)) {
          for (int slot = 0; slot < n_slots; ++slot) {
            auto bufs = attn::spark::carve(d_ws.as<void>(slot * ws_b), dims);
            CUDA_CHECK(cudaMemsetAsync(bufs.v_scale, 0, std::size_t(heads) * hd * sizeof(float), stream.s));
            attn::spark::quantize_qkv_fast(make_src(slot), dims, d_qperm.as<std::int32_t>(), d_ord.as<std::int32_t>(),
                                           bufs, stream.s);
          }
          CUDA_CHECK(cudaStreamSynchronize(stream.s));
          auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
            auto bufs = attn::spark::carve(d_ws.as<void>(slot * ws_b), dims);
            attn::spark::quantize_and_summarize_kv(make_src(slot), dims, d_kperm.as<std::int32_t>(),
                                                   d_ord.as<std::int32_t>(), bufs, s, has_fp8, true);
          });
          const std::size_t bytes = 6ull * m * heads * hd + 8ull * m * heads + 3ull * heads * dims.tiles * hd;
          record_hbm("spark::quantize_summarize_kv", shape, bytes, t);
        }
      }

      if (has_nvfp4) {
        for (linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
          const char* ptag = (path == linear::Path::w4a8) ? "nvfp4a8" : "nvfp4";
          for (int cols : {k_dit_dim, k_dit_ffn}) {
            const std::string kname = std::string(ptag) + "::quantize_activations_fast";
            const std::string shape = mtag + "x" + std::to_string(cols);
            if (!want_kernel(filter, kname, shape)) continue;
            DevMem w_mem;
            const linear::Weight w = make_nvfp4_device_weight(w_mem, k_dit_dim, cols, 0, stream.s);
            const std::size_t in_b = align256(std::size_t(m) * cols * sizeof(__nv_bfloat16));
            const std::size_t out_b = align256(linear::nvfp4::coded_bytes(linear::Input::plain, m, cols, path, 0));
            const int n_slots = choose_slots(in_b + out_b, ceil.l2_bytes);
            DevMem d_in(in_b * n_slots), d_out(out_b * n_slots);
            fill_bf16(d_in.ptr, (in_b * n_slots) / 2, 0.4f, stream.s);
            auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
              linear::nvfp4::quantize(linear::Input::plain, d_in.as<__nv_bfloat16>(slot * in_b), m, cols, w,
                                      d_out.as<void>(slot * out_b), s, path);
            });
            const std::size_t q_out_b =
                (path == linear::Path::w4a8) ? (std::size_t(m) * cols + std::size_t(m) * (cols / 32))
                                             : (std::size_t(m) * (cols / 2) + std::size_t(m) * (cols / 16) + std::size_t(m) * 4);
            record_hbm(kname, shape, std::size_t(m) * cols * 2 + q_out_b, t);
          }

          const std::string qn_name = std::string(ptag) + "::quantize_norm_fast";
          if (want_kernel(filter, qn_name, mtag)) {
            const int cols = k_dit_dim;
            DevMem w_mem;
            const linear::Weight w = make_nvfp4_device_weight(w_mem, cols, cols, 0, stream.s);
            const std::size_t x_b = align256(std::size_t(m) * cols * sizeof(__nv_bfloat16));
            const std::size_t out_b = align256(linear::nvfp4::coded_bytes(linear::Input::plain, m, cols, path, 0));
            const int n_slots = choose_slots(x_b + out_b, ceil.l2_bytes);
            DevMem d_x(x_b * n_slots), d_out(out_b * n_slots);
            DevMem d_nw(align256(cols * sizeof(__nv_bfloat16))), d_sh(align256(cols * sizeof(float))),
                d_sc(align256(cols * sizeof(float))), d_rng(align256(sizeof(norm::Range)));
            fill_bf16(d_x.ptr, (x_b * n_slots) / 2, 0.4f, stream.s);
            fill_bf16(d_nw.ptr, cols, 1.0f, stream.s);
            fill_f32(d_sh.ptr, cols, 0.01f, stream.s);
            fill_f32(d_sc.ptr, cols, 0.05f, stream.s);
            const norm::Range h_rng{0, m, 0};
            CUDA_CHECK(cudaMemcpyAsync(d_rng.ptr, &h_rng, sizeof(h_rng), cudaMemcpyHostToDevice, stream.s));
            auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
              linear::Norm n{d_nw.as<__nv_bfloat16>(), 1e-6f, d_sh.as<float>(), d_sc.as<float>(), cols,
                             d_rng.as<norm::Range>(), 1, std::nullopt};
              linear::nvfp4::quantize_norm(n, d_x.as<__nv_bfloat16>(slot * x_b), 0, m, cols, w,
                                           d_out.as<void>(slot * out_b), nullptr, s, path);
            });
            const std::size_t q_out_b =
                (path == linear::Path::w4a8) ? (std::size_t(m) * cols + std::size_t(m) * (cols / 32))
                                             : (std::size_t(m) * (cols / 2) + std::size_t(m) * (cols / 16) + std::size_t(m) * 4);
            record_hbm(qn_name, mtag + "x5376", std::size_t(m) * cols * 2 + q_out_b, t);
          }
        }

        if (want_kernel(filter, "attn::prepare_dense_fp4", mtag)) {
          const int heads = k_dit_heads, hd = k_dit_head_dim;
          const std::size_t qkv_b = align256(std::size_t(m) * 3 * heads * hd * sizeof(__nv_bfloat16));
          const std::size_t ws_b = align256(attn::dense_bytes(attn::Path::mma_fp4, m, heads));
          const int n_slots = choose_slots(qkv_b + ws_b, ceil.l2_bytes);
          DevMem d_qkv(qkv_b * n_slots), d_ws(ws_b * n_slots);
          DevMem d_qn(align256(std::size_t(heads) * hd * sizeof(__nv_bfloat16)));
          DevMem d_kn(align256(std::size_t(heads) * hd * sizeof(__nv_bfloat16)));
          DevMem d_rope(align256(std::size_t(m) * hd * 2 * sizeof(__nv_bfloat16)));
          DevMem d_ord(align256(std::size_t(heads) * m * sizeof(std::int32_t)));
          fill_bf16(d_qkv.ptr, (qkv_b * n_slots) / 2, 0.25f, stream.s);
          fill_bf16(d_qn.ptr, std::size_t(heads) * hd, 1.0f, stream.s);
          fill_bf16(d_kn.ptr, std::size_t(heads) * hd, 1.0f, stream.s);
          fill_bf16(d_rope.ptr, std::size_t(m) * hd * 2, 0.5f, stream.s);
          fill_identity_i32(d_ord.as<std::int32_t>(), heads, m, stream.s);
          auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
            const auto* qkv = d_qkv.as<__nv_bfloat16>(slot * qkv_b);
            const long long w = 1LL * heads * hd;
            const attn::Source src{qkv, qkv + w, qkv + 2 * w, 3 * w, hd, attn::Input::qkv,
                                   d_qn.as<__nv_bfloat16>(), d_kn.as<__nv_bfloat16>(), d_rope.as<__nv_bfloat16>(), 1e-6f, m};
            const auto ops = attn::carve_dense(attn::Path::mma_fp4, d_ws.as<void>(slot * ws_b), m, heads);
            attn::prepare_dense_fp4_120a(src, d_ord.as<std::int32_t>(), m, heads, ops, attn::k_default_fp4_pv_mode, s);
          });
          const std::size_t bytes = std::size_t(m) * heads * hd * 6 + std::size_t(m) * heads * (hd / 2) * 3;
          record_hbm("attn::prepare_dense_fp4", mtag + ",H56,D128", bytes, t);
        }
      }
    }

    if (want_kernel(filter, "vid_vae::add_scaled_rms_norm_quant")) {
      const int rows = k_vid_vae_m, cols = vae::k_dec_dim;
      const std::size_t x_b = align256(std::size_t(rows) * cols * sizeof(__half));
      const std::size_t y_b = align256(std::size_t(rows) * cols * sizeof(__nv_bfloat16));
      const std::size_t q_b = align256(std::size_t(rows) * cols);
      const std::size_t qs_b = align256(std::size_t(rows) * sizeof(float));
      const int n_slots = choose_slots(x_b + y_b + q_b + qs_b, ceil.l2_bytes);
      DevMem d_x(x_b * n_slots), d_y(y_b * n_slots), d_q(q_b * n_slots), d_qs(qs_b * n_slots);
      DevMem d_sc(align256(cols * sizeof(float))), d_nw(align256(cols * sizeof(float)));
      fill_f16(d_x.ptr, (x_b * n_slots) / 2, 0.5f, stream.s);
      fill_bf16(d_y.ptr, (y_b * n_slots) / 2, 0.2f, stream.s);
      fill_f32(d_sc.ptr, cols, 0.1f, stream.s);
      fill_f32(d_nw.ptr, cols, 1.0f, stream.s);
      auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
        vae::launch_add_scaled_norm_quant(rows, d_x.as<__half>(slot * x_b), d_y.as<__nv_bfloat16>(slot * y_b),
                                          d_sc.as<float>(), d_nw.as<float>(), d_q.as<std::int8_t>(slot * q_b),
                                          d_qs.as<float>(slot * qs_b), s);
      });
      record_hbm("vid_vae::add_scaled_rms_norm_quant", std::to_string(rows) + "x2048",
                 std::size_t(rows) * cols * 7 + std::size_t(rows) * 4, t);
    }

    if (want_kernel(filter, "img_vae::row_norm_f16")) {
      const int rows = k_img_vae_m, cols = vae::k_img_dim;
      const std::size_t b = align256(std::size_t(rows) * cols * sizeof(__half));
      const int n_slots = choose_slots(b * 2, ceil.l2_bytes);
      DevMem d_x(b * n_slots), d_out(b * n_slots), d_w(align256(cols * sizeof(float)));
      fill_f16(d_x.ptr, (b * n_slots) / 2, 0.5f, stream.s);
      fill_f32(d_w.ptr, cols, 1.0f, stream.s);
      auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
        norm::rms_norm(d_x.as<__half>(slot * b), d_w.as<float>(), rows, cols, vae::k_img_eps,
                       d_out.as<__half>(slot * b), s);
      });
      record_hbm("img_vae::row_norm_f16", std::to_string(rows) + "x1024", 2ull * rows * cols * sizeof(__half), t);
    }

    if (want_kernel(filter, "img_vae::swiglu_f16")) {
      const int rows = k_img_vae_m, ff = vae::k_img_ff_dim;
      const std::size_t in_b = align256(std::size_t(rows) * (2 * ff) * sizeof(__half));
      const std::size_t out_b = align256(std::size_t(rows) * ff * sizeof(__half));
      const int n_slots = choose_slots(in_b + out_b, ceil.l2_bytes);
      DevMem d_in(in_b * n_slots), d_out(out_b * n_slots);
      fill_f16(d_in.ptr, (in_b * n_slots) / 2, 0.3f, stream.s);
      auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
        vae::launch_swiglu_f16(d_in.as<__half>(slot * in_b), rows, d_out.as<__half>(slot * out_b), s);
      });
      record_hbm("img_vae::swiglu_f16", std::to_string(rows) + "x4096", 3ull * rows * ff * sizeof(__half), t);
    }

    if (want_kernel(filter, "audio_vae::snake")) {
      const int rows = 65536, cols = 128, pad = audio_vae::k_halo;
      audio_vae::Act probe{nullptr, rows, cols, pad};
      const std::size_t act_b = align256(probe.floats() * sizeof(float));
      const int n_slots = choose_slots(act_b * 2, ceil.l2_bytes);
      DevMem d_x(act_b * n_slots), d_y(act_b * n_slots), d_alpha(align256(cols * sizeof(float)));
      fill_f32(d_x.ptr, (act_b * n_slots) / 4, 0.25f, stream.s);
      fill_f32(d_alpha.ptr, cols, 1.5f, stream.s);
      auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
        audio_vae::Act x{d_x.as<float>(slot * act_b), rows, cols, pad};
        audio_vae::Act y{d_y.as<float>(slot * act_b), rows, cols, pad};
        audio_vae::launch_snake(x, y, d_alpha.as<float>(), s);
      });
      record_hbm("audio_vae::snake", "2x65536x128", 2ull * audio_vae::k_streams * rows * cols * sizeof(float), t);
    }

    if (want_kernel(filter, "audio_vae::upsample_snake")) {
      const int rows = 32768, cols = 128, pad = audio_vae::k_halo;
      audio_vae::Act probe{nullptr, rows, cols, pad};
      const std::size_t act_b = align256(probe.floats() * sizeof(float));
      const std::size_t up_b = align256(std::size_t(audio_vae::k_streams) * (rows * 2) * cols * sizeof(float));
      const int n_slots = choose_slots(act_b + up_b, ceil.l2_bytes);
      DevMem d_x(act_b * n_slots), d_up(up_b * n_slots);
      DevMem d_filt(align256(16 * sizeof(float))), d_alpha(align256(cols * sizeof(float))),
          d_ib(align256(cols * sizeof(float)));
      fill_f32(d_x.ptr, (act_b * n_slots) / 4, 0.25f, stream.s);
      fill_f32(d_filt.ptr, 16, 0.08f, stream.s);
      fill_f32(d_alpha.ptr, cols, 1.5f, stream.s);
      fill_f32(d_ib.ptr, cols, 0.7f, stream.s);
      auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
        audio_vae::Act x{d_x.as<float>(slot * act_b), rows, cols, pad};
        audio_vae::launch_upsample_snake(x, d_filt.as<float>(), d_alpha.as<float>(), d_ib.as<float>(),
                                         d_up.as<float>(slot * up_b), s);
      });
      record_hbm("audio_vae::upsample_snake", "2x32768x128->65536",
                 3ull * audio_vae::k_streams * rows * cols * sizeof(float), t);
    }

    if (want_kernel(filter, "qwen3vl::unpack_w4g32")) {
      const int rows = 5120, cols = k_dit_ffn;
      const std::size_t c_b = align256(std::size_t(rows) * cols / 2);
      const std::size_t p_b = align256((std::size_t(rows) * cols / 32) * sizeof(std::uint16_t));
      const std::size_t o_b = align256(std::size_t(rows) * cols);
      const int n_slots = choose_slots(c_b + p_b + o_b, ceil.l2_bytes);
      DevMem d_c(c_b * n_slots), d_p(p_b * n_slots), d_o(o_b * n_slots);
      fill_pattern(d_c.ptr, c_b * n_slots, 0xABCDEF01u, stream.s);
      fill_pattern(d_p.ptr, p_b * n_slots, 0x10203040u, stream.s);
      auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
        text_encoder::unpack_w4_to_i8(d_c.as<std::uint8_t>(slot * c_b), d_p.as<std::uint16_t>(slot * p_b), rows, cols,
                                      d_o.as<std::int8_t>(slot * o_b), s);
      });
      const std::size_t bytes =
          (std::size_t(rows) * cols / 2) + (std::size_t(rows) * cols / 32) * 2 + std::size_t(rows) * cols;
      record_hbm("qwen3vl::unpack_w4g32", "5120x14336", bytes, t);
    }

    for (const ShapeCase& sc : k_canonical_m) {
      const int m = sc.rows;
      const std::string mtag = std::string(sc.tag) + ":" + std::to_string(m);

      for (bool has_br : {false, true}) {
        const std::string kname =
            has_br ? "w4a8::swiglu_quant<HasBranch=true>" : "w4a8::swiglu_quant<HasBranch=false>";
        const std::string shape = mtag + "x14336x5376";
        if (!want_kernel(filter, kname, shape)) continue;
        const int n_half = k_dit_ffn, k = k_dit_dim;
        const std::size_t x_b = align256(linear::w4a8::coded_bytes(linear::Input::plain, m, k, k_dit_rank, k_dit_group));
        const std::size_t out_b =
            align256(linear::w4a8::coded_bytes(linear::Input::plain, m, n_half, k_dit_rank, k_dit_group));
        const std::size_t w1_b = align256(linear::int4::weight_bytes(2 * n_half, k, k_dit_rank, k_dit_group));
        const std::size_t sc_b = align256(std::size_t(m) * (n_half / k_dit_group) * k_dit_rank * sizeof(float));
        const int n_slots = choose_slots(x_b + out_b + w1_b, ceil.l2_bytes);
        DevMem d_in(std::size_t(m) * k * sizeof(__nv_bfloat16));
        fill_bf16(d_in.ptr, std::size_t(m) * k, 0.4f, stream.s);
        std::vector<DevMem> w1_m(n_slots), w2_m(n_slots);
        std::vector<linear::Weight> w1s(n_slots), w2s(n_slots);
        DevMem d_x(x_b * n_slots), d_out(out_b * n_slots), d_sc(sc_b);
        DevMem d_br_mid(has_br ? align256(std::size_t(m) * k_dit_rank * sizeof(__nv_bfloat16)) : 256);
        DevMem d_br_up(has_br ? align256(std::size_t(2 * n_half) * k_dit_rank * sizeof(__nv_bfloat16)) : 256);
        if (has_br) {
          fill_bf16(d_br_mid.ptr, std::size_t(m) * k_dit_rank, 0.05f, stream.s);
          fill_bf16(d_br_up.ptr, std::size_t(2 * n_half) * k_dit_rank, 0.05f, stream.s);
        }
        std::vector<linear::Coded> xs(n_slots);
        for (int s = 0; s < n_slots; ++s) {
          w1s[s] = make_int4_device_weight(w1_m[s], 2 * n_half, k, k_dit_rank, k_dit_group, stream.s);
          w2s[s] = make_int4_device_weight(w2_m[s], k, n_half, k_dit_rank, k_dit_group, stream.s);
          xs[s] = linear::w4a8::quantize(linear::Input::plain, d_in.as<__nv_bfloat16>(), m, k, w1s[s],
                                         d_x.as<void>(s * x_b), stream.s);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream.s));
        d_in = DevMem();
        const std::array<linear::SwiGLUBranch, 2> brs = {{
            {d_br_mid.as<__nv_bfloat16>(), d_br_up.as<__nv_bfloat16>(), k_dit_rank},
            {d_br_mid.as<__nv_bfloat16>(), d_br_up.as<__nv_bfloat16>(), k_dit_rank},
        }};
        auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
          linear::w4a8::multiply_swiglu_quantize(xs[slot], w1s[slot], w2s[slot], d_out.as<void>(slot * out_b), d_sc.ptr,
                                                 s, has_br ? brs.data() : nullptr, has_br ? 2 : 0, nullptr);
        });
        record_tc("GEMM", kname, shape, 2.0 * double(m) * double(2 * n_half) * double(k), t, "TC_INT8",
                  ceil.tc_int8_tops);
      }

      for (bool has_br : {false, true}) {
        const std::string kname =
            has_br ? "int4::swiglu_quant<HasBranch=true>" : "int4::swiglu_quant<HasBranch=false>";
        const std::string shape = mtag + "x14336x5376";
        if (!want_kernel(filter, kname, shape)) continue;
        const int n_half = k_dit_ffn, k = k_dit_dim;
        const std::size_t x_b = align256(linear::int4::coded_bytes(linear::Input::plain, m, k, k_dit_rank, k_dit_group));
        const std::size_t out_b =
            align256(linear::int4::coded_bytes(linear::Input::plain, m, n_half, k_dit_rank, k_dit_group));
        const std::size_t w1_b = align256(linear::int4::weight_bytes(2 * n_half, k, k_dit_rank, k_dit_group));
        const std::size_t sc_b = align256(std::size_t(m) * (n_half / k_dit_group) * k_dit_rank * sizeof(float));
        const int n_slots = choose_slots(x_b + out_b + w1_b, ceil.l2_bytes);
        DevMem d_in(std::size_t(m) * k * sizeof(__nv_bfloat16));
        fill_bf16(d_in.ptr, std::size_t(m) * k, 0.4f, stream.s);
        std::vector<DevMem> w1_m(n_slots), w2_m(n_slots);
        std::vector<linear::Weight> w1s(n_slots), w2s(n_slots);
        DevMem d_x(x_b * n_slots), d_out(out_b * n_slots), d_sc(sc_b);
        DevMem d_br_mid(has_br ? align256(std::size_t(m) * k_dit_rank * sizeof(__nv_bfloat16)) : 256);
        DevMem d_br_up(has_br ? align256(std::size_t(2 * n_half) * k_dit_rank * sizeof(__nv_bfloat16)) : 256);
        if (has_br) {
          fill_bf16(d_br_mid.ptr, std::size_t(m) * k_dit_rank, 0.05f, stream.s);
          fill_bf16(d_br_up.ptr, std::size_t(2 * n_half) * k_dit_rank, 0.05f, stream.s);
        }
        std::vector<linear::Coded> xs(n_slots);
        for (int s = 0; s < n_slots; ++s) {
          w1s[s] = make_int4_device_weight(w1_m[s], 2 * n_half, k, k_dit_rank, k_dit_group, stream.s);
          w2s[s] = make_int4_device_weight(w2_m[s], k, n_half, k_dit_rank, k_dit_group, stream.s);
          xs[s] = linear::int4::quantize(linear::Input::plain, d_in.as<__nv_bfloat16>(), m, k, w1s[s],
                                         d_x.as<void>(s * x_b), stream.s);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream.s));
        d_in = DevMem();
        const std::array<linear::SwiGLUBranch, 2> brs = {{
            {d_br_mid.as<__nv_bfloat16>(), d_br_up.as<__nv_bfloat16>(), k_dit_rank},
            {d_br_mid.as<__nv_bfloat16>(), d_br_up.as<__nv_bfloat16>(), k_dit_rank},
        }};
        auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
          linear::int4::multiply_swiglu_quantize(xs[slot], w1s[slot], w2s[slot], d_out.as<void>(slot * out_b), d_sc.ptr,
                                                 s, has_br ? brs.data() : nullptr, has_br ? 2 : 0, nullptr);
        });
        record_tc("GEMM", kname, shape, 2.0 * double(m) * double(2 * n_half) * double(k), t, "2xTC_INT8",
                  2.0 * ceil.tc_int8_tops);
      }

      struct GemmSpec {
        const char* tag;
        int n, k;
      };
      const GemmSpec dit_gemms[3] = {
          {"qkv_proj", k_dit_qkv_dim, k_dit_dim},
          {"out_proj", k_dit_dim, k_dit_attn_dim},
          {"mlp_down", k_dit_dim, k_dit_ffn},
      };

      for (const GemmSpec& gs : dit_gemms) {
        const std::string kname = std::string("w4a8::gemm(") + gs.tag + ")";
        const std::string shape = mtag + "x" + std::to_string(gs.n) + "x" + std::to_string(gs.k);
        if (!want_kernel(filter, kname, shape)) continue;
        const std::size_t x_b =
            align256(linear::w4a8::coded_bytes(linear::Input::plain, m, gs.k, k_dit_rank, k_dit_group));
        const std::size_t w_b = align256(linear::int4::weight_bytes(gs.n, gs.k, k_dit_rank, k_dit_group));
        const std::size_t y_b = align256(std::size_t(m) * gs.n * sizeof(__nv_bfloat16));
        const int n_slots = choose_slots(x_b + w_b + y_b, ceil.l2_bytes);
        DevMem d_in(std::size_t(m) * gs.k * sizeof(__nv_bfloat16));
        fill_bf16(d_in.ptr, std::size_t(m) * gs.k, 0.4f, stream.s);
        std::vector<DevMem> wm(n_slots);
        std::vector<linear::Weight> ws(n_slots);
        DevMem d_x(x_b * n_slots), d_y(y_b * n_slots);
        std::vector<linear::Coded> xs(n_slots);
        for (int s = 0; s < n_slots; ++s) {
          ws[s] = make_int4_device_weight(wm[s], gs.n, gs.k, k_dit_rank, k_dit_group, stream.s);
          xs[s] = linear::w4a8::quantize(linear::Input::plain, d_in.as<__nv_bfloat16>(), m, gs.k, ws[s],
                                         d_x.as<void>(s * x_b), stream.s);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream.s));
        d_in = DevMem();
        auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
          linear::w4a8::multiply(xs[slot], ws[slot], d_y.as<__nv_bfloat16>(slot * y_b), s);
        });
        record_tc("GEMM", kname, shape, 2.0 * double(m) * double(gs.n) * double(gs.k), t, "TC_INT8", ceil.tc_int8_tops);
      }

      for (const GemmSpec& gs : dit_gemms) {
        const bool is_gate = (std::strcmp(gs.tag, "out_proj") == 0);
        const std::string kname = is_gate ? "int8::gemm(out_proj+gate)" : (std::string("int8::gemm(") + gs.tag + ")");
        const std::string shape = mtag + "x" + std::to_string(gs.n) + "x" + std::to_string(gs.k);
        if (!want_kernel(filter, kname, shape)) continue;
        const std::size_t x_b = align256(linear::int8::coded_bytes(linear::Input::plain, m, gs.k));
        const std::size_t w_b = align256(std::size_t(gs.n) * gs.k);
        const std::size_t ws_b = align256(std::size_t(gs.n) * sizeof(float));
        const std::size_t y_b = align256(std::size_t(m) * gs.n * sizeof(__nv_bfloat16));
        const int n_slots = choose_slots(x_b + w_b + y_b, ceil.l2_bytes);
        DevMem d_x(x_b * n_slots), d_w(w_b * n_slots), d_ws(ws_b * n_slots), d_y(y_b * n_slots);
        DevMem d_tbl(align256(gs.n * sizeof(float))), d_rng(align256(sizeof(norm::Range)));
        fill_pattern(d_x.ptr, x_b * n_slots, 0x12340001u, stream.s);
        fill_pattern(d_w.ptr, w_b * n_slots, 0x56780002u, stream.s);
        fill_f32(d_ws.ptr, (ws_b * n_slots) / 4, 0.01f, stream.s);
        fill_f32(d_tbl.ptr, gs.n, 0.1f, stream.s);
        const norm::Range h_rng{0, m, 0};
        CUDA_CHECK(cudaMemcpyAsync(d_rng.ptr, &h_rng, sizeof(h_rng), cudaMemcpyHostToDevice, stream.s));
        for (int s = 0; s < n_slots; ++s) {
          auto cb = linear::int8::coded_at(d_x.as<void>(s * x_b), m, gs.k);
          fill_f32(cb.scale, m, 0.01f, stream.s);
        }
        auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
          auto cb = linear::int8::coded_at(d_x.as<void>(slot * x_b), m, gs.k);
          linear::Weight w{};
          w.codes = d_w.as<void>(slot * w_b);
          w.scale = d_ws.as<float>(slot * ws_b);
          w.rows = gs.n;
          w.cols = gs.k;
          if (is_gate) {
            linear::Gate g{d_y.as<__nv_bfloat16>(slot * y_b), d_tbl.as<float>(), gs.n, d_rng.as<norm::Range>(), 1, 0};
            linear::int8::multiply_gate(cb.view(), w, g, s);
          } else {
            linear::int8::multiply(cb.view(), w, d_y.as<__nv_bfloat16>(slot * y_b), s);
          }
        });
        record_tc("GEMM", kname, shape, 2.0 * double(m) * double(gs.n) * double(gs.k), t, "TC_INT8", ceil.tc_int8_tops);
      }

      if (want_kernel(filter, "int8::dual_swiglu", mtag)) {
        const int n_half = k_dit_ffn, n_full = 2 * n_half, k = k_dit_dim;
        const std::size_t x_b = align256(linear::int8::coded_bytes(linear::Input::plain, m, k));
        const std::size_t w_b = align256(std::size_t(n_full) * k);
        const std::size_t ws_b = align256(std::size_t(n_full) * sizeof(float));
        const std::size_t y_b = align256(std::size_t(m) * n_half * sizeof(__nv_bfloat16));
        const int n_slots = choose_slots(x_b + w_b + y_b, ceil.l2_bytes);
        DevMem d_x(x_b * n_slots), d_w(w_b * n_slots), d_ws(ws_b * n_slots), d_y(y_b * n_slots);
        fill_pattern(d_x.ptr, x_b * n_slots, 0x11223344u, stream.s);
        fill_pattern(d_w.ptr, w_b * n_slots, 0x55667788u, stream.s);
        fill_f32(d_ws.ptr, (ws_b * n_slots) / 4, 0.01f, stream.s);
        for (int s = 0; s < n_slots; ++s) {
          auto cb = linear::int8::coded_at(d_x.as<void>(s * x_b), m, k);
          fill_f32(cb.scale, m, 0.01f, stream.s);
        }
        auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
          auto cb = linear::int8::coded_at(d_x.as<void>(slot * x_b), m, k);
          linear::Weight w{};
          w.codes = d_w.as<void>(slot * w_b);
          w.scale = d_ws.as<float>(slot * ws_b);
          w.rows = n_full;
          w.cols = k;
          linear::int8::multiply_swiglu(cb.view(), w, d_y.as<__nv_bfloat16>(slot * y_b), s);
        });
        record_tc("GEMM", "int8::dual_swiglu", mtag + "x14336x5376", 2.0 * double(m) * double(n_full) * double(k), t,
                  "TC_INT8", ceil.tc_int8_tops);
      }

      if (want_kernel(filter, "lora::branch_gate(2xr32)", mtag)) {
        const int n = k_dit_dim, k = k_dit_attn_dim;
        const std::size_t a_b = align256(std::size_t(k_dit_rank) * k * sizeof(__nv_bfloat16));
        const std::size_t b_b = align256(std::size_t(n) * k_dit_rank * sizeof(__nv_bfloat16));
        DevMem d_a0(a_b), d_b0(b_b), d_a1(a_b), d_b1(b_b);
        fill_bf16(d_a0.ptr, std::size_t(k_dit_rank) * k, 0.02f, stream.s);
        fill_bf16(d_b0.ptr, std::size_t(n) * k_dit_rank, 0.02f, stream.s);
        fill_bf16(d_a1.ptr, std::size_t(k_dit_rank) * k, 0.02f, stream.s);
        fill_bf16(d_b1.ptr, std::size_t(n) * k_dit_rank, 0.02f, stream.s);
        const std::array<lora::Factors, 2> stack = {{
            {d_a0.as<__nv_bfloat16>(), d_b0.as<__nv_bfloat16>(), k_dit_rank, n, 1.0f, 0},
            {d_a1.as<__nv_bfloat16>(), d_b1.as<__nv_bfloat16>(), k_dit_rank, n, 1.0f, 0},
        }};
        const std::size_t sc_b =
            align256(lora::branch_scratch_bytes(stack, m, k, linear::Input::plain, true, n));
        const std::size_t x_b = align256(std::size_t(m) * k * sizeof(__nv_bfloat16));
        const std::size_t h_b = align256(std::size_t(m) * n * sizeof(__nv_bfloat16));
        const int n_slots = choose_slots(x_b + h_b, ceil.l2_bytes);
        DevMem d_x(x_b * n_slots), d_h(h_b * n_slots), d_sc(sc_b);
        DevMem d_tbl(align256(n * sizeof(float))), d_rng(align256(sizeof(norm::Range)));
        fill_bf16(d_x.ptr, (x_b * n_slots) / 2, 0.3f, stream.s);
        fill_bf16(d_h.ptr, (h_b * n_slots) / 2, 0.3f, stream.s);
        fill_f32(d_tbl.ptr, n, 0.1f, stream.s);
        const norm::Range h_rng{0, m, 0};
        CUDA_CHECK(cudaMemcpyAsync(d_rng.ptr, &h_rng, sizeof(h_rng), cudaMemcpyHostToDevice, stream.s));
        auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
          linear::Gate g{d_h.as<__nv_bfloat16>(slot * h_b), d_tbl.as<float>(), n, d_rng.as<norm::Range>(), 1, 0};
          lora::branch_gate(stack, linear::Input::plain, d_x.as<__nv_bfloat16>(slot * x_b), m, k, g, d_sc.ptr, s, n);
        });
        const std::size_t bytes = std::size_t(m) * (std::size_t(k) * 2 + std::size_t(n) * 4) +
                                  2ull * std::size_t(k_dit_rank) * (std::size_t(k) + std::size_t(n)) * 2;
        record_hbm("lora::branch_gate(2xr32)", mtag + "x5376x7168", bytes, t);
      }

      if (has_nvfp4) {
        for (linear::Path path : {linear::Path::base, linear::Path::w4a8}) {
          const char* ptag = (path == linear::Path::w4a8) ? "nvfp4a8" : "nvfp4";
          const char* rlbl = (path == linear::Path::w4a8) ? attn_tc_lbl : fp4_tc_lbl;
          const double rsol = (path == linear::Path::w4a8) ? attn_tc_ref : fp4_tc_ref;
          for (const GemmSpec& gs : dit_gemms) {
            const std::string kname = std::string(ptag) + "::gemm(" + gs.tag + ")";
            const std::string shape = mtag + "x" + std::to_string(gs.n) + "x" + std::to_string(gs.k);
            if (!want_kernel(filter, kname, shape)) continue;
            const std::size_t x_b = align256(linear::nvfp4::coded_bytes(linear::Input::plain, m, gs.k, path, 0));
            const std::size_t w_b = align256(linear::nvfp4::weight_bytes(gs.n, gs.k, true, 0));
            const std::size_t y_b = align256(std::size_t(m) * gs.n * sizeof(__nv_bfloat16));
            const int n_slots = choose_slots(x_b + w_b + y_b, ceil.l2_bytes);
            DevMem d_in(std::size_t(m) * gs.k * sizeof(__nv_bfloat16));
            fill_bf16(d_in.ptr, std::size_t(m) * gs.k, 0.4f, stream.s);
            std::vector<DevMem> wm(n_slots);
            std::vector<linear::Weight> ws(n_slots);
            DevMem d_x(x_b * n_slots), d_y(y_b * n_slots);
            std::vector<linear::Coded> xs(n_slots);
            for (int s = 0; s < n_slots; ++s) {
              ws[s] = make_nvfp4_device_weight(wm[s], gs.n, gs.k, 0, stream.s);
              xs[s] = linear::nvfp4::quantize(linear::Input::plain, d_in.as<__nv_bfloat16>(), m, gs.k, ws[s],
                                              d_x.as<void>(s * x_b), stream.s, path);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream.s));
            d_in = DevMem();
            auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
              linear::nvfp4::multiply(xs[slot], ws[slot], d_y.as<__nv_bfloat16>(slot * y_b), s, path);
            });
            record_tc("GEMM", kname, shape, 2.0 * double(m) * double(gs.n) * double(gs.k), t, rlbl, rsol);
          }
        }
      }
    }

    {
      struct VaeGemmSpec {
        const char* name;
        int n, k;
        bool swiglu;
      };
      const VaeGemmSpec vid_specs[4] = {
          {"vid_vae::int8::gemm(qkv)", vae::k_dec_qkv_dim, vae::k_dec_dim, false},
          {"vid_vae::int8::gemm(out)", vae::k_dec_dim, vae::k_dec_dim, false},
          {"vid_vae::int8::gemm(mlp_down)", vae::k_dec_dim, vae::k_dec_ff_dim, false},
          {"vid_vae::int8::dual_swiglu", vae::k_dec_ff_w1_dim, vae::k_dec_dim, true},
      };
      for (const auto& vs : vid_specs) {
        const int m = k_vid_vae_m;
        const std::string shape =
            std::to_string(m) + "x" + std::to_string(vs.swiglu ? vs.n / 2 : vs.n) + "x" + std::to_string(vs.k);
        if (!want_kernel(filter, vs.name, shape)) continue;
        const std::size_t x_b = align256(linear::int8::coded_bytes(linear::Input::plain, m, vs.k));
        const std::size_t w_b = align256(std::size_t(vs.n) * vs.k);
        const std::size_t ws_b = align256(std::size_t(vs.n) * sizeof(float));
        const int y_cols = vs.swiglu ? vs.n / 2 : vs.n;
        const std::size_t y_b = align256(std::size_t(m) * y_cols * sizeof(__nv_bfloat16));
        const int n_slots = choose_slots(x_b + w_b + y_b, ceil.l2_bytes);
        DevMem d_x(x_b * n_slots), d_w(w_b * n_slots), d_ws(ws_b * n_slots), d_y(y_b * n_slots);
        fill_pattern(d_x.ptr, x_b * n_slots, 0x22334455u, stream.s);
        fill_pattern(d_w.ptr, w_b * n_slots, 0x66778899u, stream.s);
        fill_f32(d_ws.ptr, (ws_b * n_slots) / 4, 0.01f, stream.s);
        for (int s = 0; s < n_slots; ++s) {
          auto cb = linear::int8::coded_at(d_x.as<void>(s * x_b), m, vs.k);
          fill_f32(cb.scale, m, 0.01f, stream.s);
        }
        auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
          auto cb = linear::int8::coded_at(d_x.as<void>(slot * x_b), m, vs.k);
          linear::Weight w{};
          w.codes = d_w.as<void>(slot * w_b);
          w.scale = d_ws.as<float>(slot * ws_b);
          w.rows = vs.n;
          w.cols = vs.k;
          if (vs.swiglu) linear::int8::multiply_swiglu(cb.view(), w, d_y.as<__nv_bfloat16>(slot * y_b), s);
          else linear::int8::multiply(cb.view(), w, d_y.as<__nv_bfloat16>(slot * y_b), s);
        });
        record_tc("GEMM", vs.name, shape, 2.0 * double(m) * double(vs.n) * double(vs.k), t, "TC_INT8", ceil.tc_int8_tops);
      }

      const VaeGemmSpec img_specs[3] = {
          {"img_vae::fp16::gemm(qkv)", vae::k_img_qkv_dim, vae::k_img_dim, false},
          {"img_vae::fp16::gemm(w1)", vae::k_img_ff_w1_dim, vae::k_img_dim, false},
          {"img_vae::fp16::gemm(w2)", vae::k_img_dim, vae::k_img_ff_dim, false},
      };
      DevMem d_blas_ws(vae::k_blas_ws_bytes);
      for (const auto& is : img_specs) {
        const int m = k_img_vae_m;
        const std::string shape = std::to_string(m) + "x" + std::to_string(is.n) + "x" + std::to_string(is.k);
        if (!want_kernel(filter, is.name, shape)) continue;
        const std::size_t x_b = align256(std::size_t(m) * is.k * sizeof(__half));
        const std::size_t w_b = align256(std::size_t(is.n) * is.k * sizeof(__half));
        const std::size_t y_b = align256(std::size_t(m) * is.n * sizeof(__half));
        const int n_slots = choose_slots(x_b + w_b + y_b, ceil.l2_bytes);
        DevMem d_x(x_b * n_slots), d_w(w_b * n_slots), d_y(y_b * n_slots), d_bias(align256(is.n * sizeof(__half)));
        fill_f16(d_x.ptr, (x_b * n_slots) / 2, 0.25f, stream.s);
        fill_f16(d_w.ptr, (w_b * n_slots) / 2, 0.25f, stream.s);
        fill_f16(d_bias.ptr, is.n, 0.01f, stream.s);
        auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
          linear::DenseGemm g{};
          g.w = d_w.as<void>(slot * w_b);
          g.x = d_x.as<void>(slot * x_b);
          g.y = d_y.as<void>(slot * y_b);
          g.bias = d_bias.ptr;
          g.m = m;
          g.n = is.n;
          g.k = is.k;
          g.ab_type = CUDA_R_16F;
          g.cd_type = CUDA_R_16F;
          g.compute = CUBLAS_COMPUTE_16F;
          g.workspace = d_blas_ws.ptr;
          g.workspace_bytes = vae::k_blas_ws_bytes;
          linear::dense_gemm(g, s);
        });
        record_tc("GEMM", is.name, shape, 2.0 * double(m) * double(is.n) * double(is.k), t, "TC_FP16_16",
                  ceil.tc_fp16_16_tf, "TF");
      }
    }

    const attn::Device dev_info{ceil.sms, ceil.smem_optin_bytes, ceil.l2_bytes};
    const attn::Path dense_path = has_fp8 ? attn::Path::mma_fp8 : attn::Path::mma_int8;
    const char* dense_name = has_fp8 ? "attn::dense<PvFp8>" : "attn::dense<PvInt8>";

    for (const ShapeCase& sc : k_canonical_m) {
      const int m = sc.rows, heads = k_dit_heads, hd = k_dit_head_dim;
      const std::string mtag = std::string(sc.tag) + ":" + std::to_string(m);
      const std::string shape = mtag + ",H56,D128";

      if (want_kernel(filter, dense_name, shape)) {
        const std::size_t qkv_b = align256(std::size_t(m) * 3 * heads * hd * sizeof(__nv_bfloat16));
        const std::size_t out_b = align256(std::size_t(m) * heads * hd * sizeof(__nv_bfloat16));
        const std::size_t ws_b = align256(attn::dense_bytes(dense_path, m, heads));
        const int n_slots = choose_slots(ws_b + out_b, ceil.l2_bytes);
        DevMem d_qkv(qkv_b), d_ws(ws_b * n_slots), d_out(out_b * n_slots);
        DevMem d_qn(align256(std::size_t(heads) * hd * sizeof(__nv_bfloat16)));
        DevMem d_kn(align256(std::size_t(heads) * hd * sizeof(__nv_bfloat16)));
        DevMem d_rope(align256(std::size_t(m) * hd * 2 * sizeof(__nv_bfloat16)));
        DevMem d_ord(align256(std::size_t(heads) * m * sizeof(std::int32_t)));
        fill_bf16(d_qkv.ptr, qkv_b / 2, 0.25f, stream.s);
        fill_bf16(d_qn.ptr, std::size_t(heads) * hd, 1.0f, stream.s);
        fill_bf16(d_kn.ptr, std::size_t(heads) * hd, 1.0f, stream.s);
        fill_bf16(d_rope.ptr, std::size_t(m) * hd * 2, 0.5f, stream.s);
        fill_identity_i32(d_ord.as<std::int32_t>(), heads, m, stream.s);
        const long long w = 1LL * heads * hd;
        const attn::Source src{d_qkv.as<__nv_bfloat16>(), d_qkv.as<__nv_bfloat16>() + w,
                               d_qkv.as<__nv_bfloat16>() + 2 * w, 3 * w, hd, attn::Input::qkv,
                               d_qn.as<__nv_bfloat16>(), d_kn.as<__nv_bfloat16>(), d_rope.as<__nv_bfloat16>(), 1e-6f, m};
        for (int s = 0; s < n_slots; ++s) {
          const auto ops = attn::carve_dense(dense_path, d_ws.as<void>(s * ws_b), m, heads);
          attn::prepare_dense(dense_path, src, d_ord.as<std::int32_t>(), m, heads, ops, stream.s);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream.s));
        const attn::Shape sh = attn::pick_shape(dense_path, dev_info);
        auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
          const auto ops = attn::carve_dense(dense_path, d_ws.as<void>(slot * ws_b), m, heads);
          attn::run_dense(dense_path, src, d_ord.as<std::int32_t>(), m, heads, ops, sh,
                          d_out.as<__nv_bfloat16>(slot * out_b), s);
        });
        record_tc("ATTN", dense_name, shape, 4.0 * double(heads) * double(m) * double(m) * double(hd), t, attn_tc_lbl,
                  attn_tc_ref);
      }

      if (want_kernel(filter, "spark::exact_sparse", shape) || want_kernel(filter, "spark::exact_dense", shape)) {
        const auto dims = attn::spark::make_dims(m, m, heads, sc.video_tokens, k_spark_topk);
        const std::size_t qkv_b = align256(std::size_t(m) * 3 * heads * hd * sizeof(__nv_bfloat16));
        const std::size_t out_b = align256(std::size_t(m) * heads * hd * sizeof(__nv_bfloat16));
        const std::size_t ws_b = align256(attn::spark_bytes(m, heads));
        const int n_slots = choose_slots(ws_b + out_b, ceil.l2_bytes);
        DevMem d_qkv(qkv_b), d_ws(ws_b * n_slots), d_out(out_b * n_slots);
        DevMem d_qn(align256(std::size_t(heads) * hd * sizeof(__nv_bfloat16)));
        DevMem d_kn(align256(std::size_t(heads) * hd * sizeof(__nv_bfloat16)));
        DevMem d_rope(align256(std::size_t(m) * hd * 2 * sizeof(__nv_bfloat16)));
        DevMem d_qperm(align256(std::size_t(heads) * sc.video_tokens * sizeof(std::int32_t)));
        DevMem d_kperm(align256(std::size_t(heads) * sc.video_tokens * sizeof(std::int32_t)));
        DevMem d_ord(align256(std::size_t(heads) * m * sizeof(std::int32_t)));
        fill_bf16(d_qkv.ptr, qkv_b / 2, 0.25f, stream.s);
        fill_bf16(d_qn.ptr, std::size_t(heads) * hd, 1.0f, stream.s);
        fill_bf16(d_kn.ptr, std::size_t(heads) * hd, 1.0f, stream.s);
        fill_bf16(d_rope.ptr, std::size_t(m) * hd * 2, 0.5f, stream.s);
        fill_identity_i32(d_qperm.as<std::int32_t>(), heads, sc.video_tokens, stream.s);
        fill_identity_i32(d_kperm.as<std::int32_t>(), heads, sc.video_tokens, stream.s);
        fill_identity_i32(d_ord.as<std::int32_t>(), heads, m, stream.s);
        const long long w = 1LL * heads * hd;
        const attn::Source src{d_qkv.as<__nv_bfloat16>(), d_qkv.as<__nv_bfloat16>() + w,
                               d_qkv.as<__nv_bfloat16>() + 2 * w, 3 * w, hd, attn::Input::qkv,
                               d_qn.as<__nv_bfloat16>(), d_kn.as<__nv_bfloat16>(), d_rope.as<__nv_bfloat16>(), 1e-6f, m};
        for (int s = 0; s < n_slots; ++s) {
          auto bufs = attn::spark::carve(d_ws.as<void>(s * ws_b), dims);
          CUDA_CHECK(cudaMemsetAsync(bufs.v_scale, 0, std::size_t(heads) * hd * sizeof(float), stream.s));
          attn::spark::quantize_qkv_fast(src, dims, d_qperm.as<std::int32_t>(), d_ord.as<std::int32_t>(), bufs, stream.s);
          attn::spark::quantize_and_summarize_kv(src, dims, d_kperm.as<std::int32_t>(), d_ord.as<std::int32_t>(), bufs,
                                                 stream.s, has_fp8, true);
          attn::spark::route(dims, bufs, stream.s);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream.s));
        d_qkv = DevMem();

        if (want_kernel(filter, "spark::exact_sparse", shape)) {
          auto b0 = attn::spark::carve(d_ws.ptr, dims);
          std::vector<std::int32_t> h_kc(std::size_t(heads) * dims.tiles);
          std::vector<std::uint32_t> h_unr(std::size_t(heads) * dims.tiles * dims.words);
          CUDA_CHECK(cudaMemcpy(h_kc.data(), b0.key_count, h_kc.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(h_unr.data(), b0.unrouted, h_unr.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
          std::size_t exact_pairs = 0, summary_groups = 0;
          const int groups = (dims.tiles + attn::tile - 1) / attn::tile;
          for (int h = 0; h < heads; ++h) {
            for (int qb = 0; qb < dims.sink_first; ++qb) {
              const std::size_t idx = std::size_t(h) * dims.tiles + qb;
              exact_pairs += static_cast<std::size_t>(h_kc[idx]);
              for (int g = 0; g < groups; ++g) {
                const int w0 = g * 2;
                const std::uint32_t b_lo = h_unr[idx * dims.words + w0];
                const std::uint32_t b_hi = (w0 + 1 < dims.words) ? h_unr[idx * dims.words + w0 + 1] : 0u;
                if ((b_lo | b_hi) != 0u) ++summary_groups;
              }
            }
          }
          attn::spark::Dims d_sp = dims;
          d_sp.rows = dims.sink_first * attn::tile;
          d_sp.queries = d_sp.rows;
          auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
            auto bufs = attn::spark::carve(d_ws.as<void>(slot * ws_b), dims);
            attn::spark::run_exact(d_sp, d_qperm.as<std::int32_t>(), d_ord.as<std::int32_t>(), bufs,
                                   d_out.as<__nv_bfloat16>(slot * out_b), dense_path, s, has_fp8);
          });
          const double ops = 4.0 * double(exact_pairs + summary_groups) * double(attn::tile) * double(attn::tile) * double(hd);
          record_tc("ATTN", "spark::exact_sparse", shape, ops, t, attn_tc_lbl, attn_tc_ref);
        }

        if (want_kernel(filter, "spark::exact_dense", shape)) {
          const int tail_rows = m - dims.sink_first * attn::tile;
          attn::spark::Dims d_dn = dims;
          d_dn.sink_first = 0;
          d_dn.rows = tail_rows;
          d_dn.queries = tail_rows;
          auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
            auto bufs = attn::spark::carve(d_ws.as<void>(slot * ws_b), dims);
            attn::spark::run_exact(d_dn, d_qperm.as<std::int32_t>(), d_ord.as<std::int32_t>(), bufs,
                                   d_out.as<__nv_bfloat16>(slot * out_b), dense_path, s, has_fp8);
          });
          const double ops = 4.0 * double(heads) * double(tail_rows) * double(dims.tiles * attn::tile) * double(hd);
          record_tc("ATTN", "spark::exact_dense",
                    mtag + ",tail=" + std::to_string(tail_rows) + ",H56", ops, t, attn_tc_lbl, attn_tc_ref);
        }
      }

      if (has_nvfp4) {
        if (want_kernel(filter, "attn::dense_fp4", shape)) {
          const std::size_t qkv_b = align256(std::size_t(m) * 3 * heads * hd * sizeof(__nv_bfloat16));
          const std::size_t out_b = align256(std::size_t(m) * heads * hd * sizeof(__nv_bfloat16));
          const std::size_t ws_b = align256(attn::dense_bytes(attn::Path::mma_fp4, m, heads));
          const int n_slots = choose_slots(ws_b + out_b, ceil.l2_bytes);
          DevMem d_qkv(qkv_b), d_ws(ws_b * n_slots), d_out(out_b * n_slots);
          DevMem d_qn(align256(std::size_t(heads) * hd * sizeof(__nv_bfloat16)));
          DevMem d_kn(align256(std::size_t(heads) * hd * sizeof(__nv_bfloat16)));
          DevMem d_rope(align256(std::size_t(m) * hd * 2 * sizeof(__nv_bfloat16)));
          DevMem d_ord(align256(std::size_t(heads) * m * sizeof(std::int32_t)));
          fill_bf16(d_qkv.ptr, qkv_b / 2, 0.25f, stream.s);
          fill_bf16(d_qn.ptr, std::size_t(heads) * hd, 1.0f, stream.s);
          fill_bf16(d_kn.ptr, std::size_t(heads) * hd, 1.0f, stream.s);
          fill_bf16(d_rope.ptr, std::size_t(m) * hd * 2, 0.5f, stream.s);
          fill_identity_i32(d_ord.as<std::int32_t>(), heads, m, stream.s);
          const long long w = 1LL * heads * hd;
          const attn::Source src{d_qkv.as<__nv_bfloat16>(), d_qkv.as<__nv_bfloat16>() + w,
                                 d_qkv.as<__nv_bfloat16>() + 2 * w, 3 * w, hd, attn::Input::qkv,
                                 d_qn.as<__nv_bfloat16>(), d_kn.as<__nv_bfloat16>(), d_rope.as<__nv_bfloat16>(), 1e-6f, m};
          for (int s = 0; s < n_slots; ++s) {
            const auto ops = attn::carve_dense(attn::Path::mma_fp4, d_ws.as<void>(s * ws_b), m, heads);
            attn::prepare_dense_fp4_120a(src, d_ord.as<std::int32_t>(), m, heads, ops, attn::k_default_fp4_pv_mode,
                                         stream.s);
          }
          CUDA_CHECK(cudaStreamSynchronize(stream.s));
          const attn::Shape sh = attn::pick_fp4_shape_120a(dev_info, attn::k_default_fp4_pv_mode);
          auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
            const auto ops = attn::carve_dense(attn::Path::mma_fp4, d_ws.as<void>(slot * ws_b), m, heads);
            attn::run_dense_fp4_120a(src, d_ord.as<std::int32_t>(), m, heads, ops, sh, attn::k_default_fp4_pv_mode,
                                     d_out.as<__nv_bfloat16>(slot * out_b), s);
          });
          record_tc("ATTN", "attn::dense_fp4", shape, 4.0 * double(heads) * double(m) * double(m) * double(hd), t,
                    fp4_tc_lbl, fp4_tc_ref);
        }

        if (want_kernel(filter, "spark::exact_fp4", shape)) {
          const auto dims = attn::spark::make_dims(m, m, heads, sc.video_tokens, k_spark_topk);
          const std::size_t qkv_b = align256(std::size_t(m) * 3 * heads * hd * sizeof(__nv_bfloat16));
          const std::size_t out_b = align256(std::size_t(m) * heads * hd * sizeof(__nv_bfloat16));
          const std::size_t ws_b = align256(attn::spark_bytes(m, heads));
          const int n_slots = choose_slots(ws_b + out_b, ceil.l2_bytes);
          DevMem d_qkv(qkv_b), d_ws(ws_b * n_slots), d_out(out_b * n_slots);
          DevMem d_qn(align256(std::size_t(heads) * hd * sizeof(__nv_bfloat16)));
          DevMem d_kn(align256(std::size_t(heads) * hd * sizeof(__nv_bfloat16)));
          DevMem d_rope(align256(std::size_t(m) * hd * 2 * sizeof(__nv_bfloat16)));
          DevMem d_qperm(align256(std::size_t(heads) * sc.video_tokens * sizeof(std::int32_t)));
          DevMem d_kperm(align256(std::size_t(heads) * sc.video_tokens * sizeof(std::int32_t)));
          DevMem d_ord(align256(std::size_t(heads) * m * sizeof(std::int32_t)));
          fill_bf16(d_qkv.ptr, qkv_b / 2, 0.25f, stream.s);
          fill_bf16(d_qn.ptr, std::size_t(heads) * hd, 1.0f, stream.s);
          fill_bf16(d_kn.ptr, std::size_t(heads) * hd, 1.0f, stream.s);
          fill_bf16(d_rope.ptr, std::size_t(m) * hd * 2, 0.5f, stream.s);
          fill_identity_i32(d_qperm.as<std::int32_t>(), heads, sc.video_tokens, stream.s);
          fill_identity_i32(d_kperm.as<std::int32_t>(), heads, sc.video_tokens, stream.s);
          fill_identity_i32(d_ord.as<std::int32_t>(), heads, m, stream.s);
          const long long w = 1LL * heads * hd;
          const attn::Source src{d_qkv.as<__nv_bfloat16>(), d_qkv.as<__nv_bfloat16>() + w,
                                 d_qkv.as<__nv_bfloat16>() + 2 * w, 3 * w, hd, attn::Input::qkv,
                                 d_qn.as<__nv_bfloat16>(), d_kn.as<__nv_bfloat16>(), d_rope.as<__nv_bfloat16>(), 1e-6f, m};
          auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
            auto bufs = attn::spark::carve(d_ws.as<void>(slot * ws_b), dims);
            attn::spark::run_spark_fp4_120a(src, dims, d_qperm.as<std::int32_t>(), d_kperm.as<std::int32_t>(),
                                            d_ord.as<std::int32_t>(), bufs, d_out.as<__nv_bfloat16>(slot * out_b),
                                            attn::k_default_fp4_pv_mode, s);
          });
          const double approx_pairs =
              double(heads) * (double(dims.sink_first) * double(dims.topk + (dims.tiles - dims.sink_first) + 8) +
                               double(m - dims.sink_first * attn::tile) * double(dims.tiles) / double(attn::tile));
          record_tc("ATTN", "spark::exact_fp4(full)", shape,
                    4.0 * approx_pairs * double(attn::tile) * double(attn::tile) * double(hd), t, fp4_tc_lbl,
                    fp4_tc_ref);
        }
      }
    }

    if (want_kernel(filter, "vid_vae::dec_attend_quant")) {
      const int B = k_vid_vae_b, S = k_vid_vae_s;
      const int rows = B * S;
      const int s_stride = static_cast<int>(align256(rows));
      const std::size_t qkv_b = align256(std::size_t(rows) * vae::k_dec_qkv_dim * sizeof(__nv_bfloat16));
      const std::size_t ws_b = align256(vae::dec_attn_workspace_bytes(B, S));
      const std::size_t qout_b = align256(std::size_t(rows) * (vae::k_dec_dim / 2));
      const std::size_t sout_b = align256(std::size_t(vae::k_dec_heads) * s_stride * sizeof(__half));
      const int n_slots = choose_slots(qkv_b + ws_b + qout_b, ceil.l2_bytes);
      DevMem d_qkv(qkv_b * n_slots), d_ws(ws_b * n_slots), d_qo(qout_b * n_slots), d_so(sout_b * n_slots);
      DevMem d_rope(align256(std::size_t(S) * vae::k_dec_rope_pairs * sizeof(float2)));
      fill_bf16(d_qkv.ptr, (qkv_b * n_slots) / 2, 0.25f, stream.s);
      fill_f32(d_rope.ptr, std::size_t(S) * vae::k_dec_rope_pairs * 2, 0.5f, stream.s);
      auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
        vae::launch_dec_attend_quant(d_qkv.as<__nv_bfloat16>(slot * qkv_b), d_rope.as<float2>(), B, S,
                                     d_ws.as<void>(slot * ws_b), d_qo.as<std::uint8_t>(slot * qout_b),
                                     d_so.as<__half>(slot * sout_b), s_stride, s);
      });
      const double ops = 4.0 * double(B) * double(vae::k_dec_heads) * double(S) * double(S) * double(vae::k_dec_head_dim);
      record_tc("ATTN", "vid_vae::dec_attend_quant", "B16,S1285,H32,D64", ops, t, attn_tc_lbl, attn_tc_ref);
    }

    if (want_kernel(filter, "img_vae::flash_attend_f16")) {
      const int B = k_img_vae_b, S = k_img_vae_s, rows = B * S;
      const int heads = vae::k_img_heads, hd = vae::k_img_head_dim;
      const std::size_t qkv_b = align256(std::size_t(rows) * vae::k_img_qkv_dim * sizeof(__half));
      const std::size_t out_b = align256(std::size_t(rows) * vae::k_img_dim * sizeof(__half));
      const int n_slots = choose_slots(qkv_b + out_b, ceil.l2_bytes);
      DevMem d_qkv(qkv_b * n_slots), d_out(out_b * n_slots);
      DevMem d_rope(align256(std::size_t(rows) * vae::k_img_rope_pairs * sizeof(float2)));
      DevMem d_segs(align256(std::size_t(B + 1) * sizeof(std::int32_t)));
      fill_f16(d_qkv.ptr, (qkv_b * n_slots) / 2, 0.25f, stream.s);
      fill_f32(d_rope.ptr, std::size_t(rows) * vae::k_img_rope_pairs * 2, 0.5f, stream.s);
      std::vector<std::int32_t> h_segs(B + 1);
      for (int i = 0; i <= B; ++i) h_segs[i] = i * S;
      CUDA_CHECK(cudaMemcpyAsync(d_segs.ptr, h_segs.data(), h_segs.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                 stream.s));
      auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
        auto* base = d_qkv.as<__nv_bfloat16>(slot * qkv_b);
        flash::Args a{};
        a.q = base;
        a.k = base + hd;
        a.v = base + 2 * hd;
        a.row_stride = vae::k_img_qkv_dim;
        a.head_stride = 3 * hd;
        a.rows = rows;
        a.q_heads = heads;
        a.kv_heads = heads;
        a.head_dim = hd;
        a.rope = d_rope.as<float2>();
        a.rope_pairs = vae::k_img_rope_pairs;
        a.out = d_out.as<__nv_bfloat16>(slot * out_b);
        a.full().as_fp16().qk_rms(vae::k_img_eps).with_segments(d_segs.as<std::int32_t>(), B);
        flash::attend(a, s);
      });
      const double ops = 4.0 * double(B) * double(heads) * double(S) * double(S) * double(hd);
      record_tc("ATTN", "img_vae::flash_attend_f16", "B64,S261,H16,D64", ops, t, "TC_FP16_16", ceil.tc_fp16_16_tf, "TF");
    }

    print_section_table("Section 2A — Memory-Bound Kernels (Cold-L2 CUDA Graph, Bar >=95% HBM_COPY)", rows_out, "HBM",
                        "Bytes (MiB)");
    print_section_table("Section 2B — Compute-Bound GEMMs (Cold-L2 CUDA Graph, Bar >=90% / Ideal >=95% TC SOL)",
                        rows_out, "GEMM", "Ops (T)");
    print_section_table("Section 2C — Attention & Spark Kernels (Cold-L2 CUDA Graph, Bar >=90% / Ideal >=95% TC SOL)",
                        rows_out, "ATTN", "Ops (T)");

    if (!json_path.empty()) write_json(json_path, ceil, rows_out);

    int total_fail = 0;
    for (const auto& r : rows_out)
      if (r.status == "FAIL") ++total_fail;
    std::printf("Overall Roofline Gate: **%d / %zu** kernels below bar%s.\n", total_fail, rows_out.size(),
                strict ? " (--strict active)" : " (report-only; pass --strict to fail)");
    if (strict && total_fail > 0) {
      throw std::runtime_error("roofline --strict failed: " + std::to_string(total_fail) + " kernel(s) below bar");
    }
  });
}
