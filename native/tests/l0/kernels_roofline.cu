#include "core/check.h"
#include "core/math.h"
#include "gpu/profile.h"
#include "kernels/attn/attn.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "models/h3/kernels/image_vae_kernels.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

using namespace h3;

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
  DevMem(DevMem&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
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

void fill_bf16(void* ptr, std::size_t elems, float base, cudaStream_t s) {
  fill_bf16_small_kernel<<<512, 256, 0, s>>>(static_cast<__nv_bfloat16*>(ptr), elems, base);
  CUDA_CHECK(cudaGetLastError());
}

void fill_f16(void* ptr, std::size_t elems, float base, cudaStream_t s) {
  fill_f16_small_kernel<<<512, 256, 0, s>>>(static_cast<__half*>(ptr), elems, base);
  CUDA_CHECK(cudaGetLastError());
}

void fill_f32(void* ptr, std::size_t elems, float val, cudaStream_t s) {
  fill_f32_const_kernel<<<512, 256, 0, s>>>(static_cast<float*>(ptr), elems, val);
  CUDA_CHECK(cudaGetLastError());
}

void fill_pattern(void* ptr, std::size_t bytes, std::uint32_t seed, cudaStream_t s) {
  fill_pattern_u32_kernel<<<512, 256, 0, s>>>(static_cast<std::uint32_t*>(ptr), bytes / 4, seed);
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
  int core_clock_mhz = 0;
  int mem_clock_mhz = 0;
  int bus_bits = 0;
  double theoretical_bw_gbps = 0.0;
  double hbm_read_gbps = 0.0;
  double hbm_copy_gbps = 0.0;
  double hbm_d2d_gbps = 0.0;
  double tc_int8_tops = 0.0;
  double tc_fp16_16_tf = 0.0;
  double tc_fp16_32_tf = 0.0;
  double tc_bf16_tf = 0.0;
  double tc_tf32_tf = 0.0;
};

struct LtShapeResult {
  const char* dtype;
  int m, n, k;
  double best_us;
  double best_tflops;
  int best_algo_idx;
  int tested_algos;
};

LtShapeResult bench_cublaslt_best16(cublasLtHandle_t lt, void* d_ws, std::size_t ws_bytes, void* d_a, void* d_b,
                                    void* d_c, cudaStream_t stream, const char* dtype_name, int m, int n, int k,
                                    cudaDataType_t ab_type, cudaDataType_t cd_type, cublasComputeType_t compute_type,
                                    cudaDataType_t scale_type) {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t lay_a = nullptr, lay_b = nullptr, lay_c = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;

  cublasOperation_t op_a = CUBLAS_OP_T, op_b = CUBLAS_OP_N;
  if (cublasLtMatmulDescCreate(&desc, compute_type, scale_type) != CUBLAS_STATUS_SUCCESS) std::abort();
  if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) != CUBLAS_STATUS_SUCCESS)
    std::abort();
  if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) != CUBLAS_STATUS_SUCCESS)
    std::abort();

  // Column-major TN: A is (K, N) transposed -> (N, K), B is (K, M), C is (N, M).
  if (cublasLtMatrixLayoutCreate(&lay_a, ab_type, k, n, k) != CUBLAS_STATUS_SUCCESS) std::abort();
  if (cublasLtMatrixLayoutCreate(&lay_b, ab_type, k, m, k) != CUBLAS_STATUS_SUCCESS) std::abort();
  if (cublasLtMatrixLayoutCreate(&lay_c, cd_type, n, m, n) != CUBLAS_STATUS_SUCCESS) std::abort();

  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) std::abort();
  if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes,
                                           sizeof(ws_bytes)) != CUBLAS_STATUS_SUCCESS)
    std::abort();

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

  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(lay_c);
  cublasLtMatrixLayoutDestroy(lay_b);
  cublasLtMatrixLayoutDestroy(lay_a);
  cublasLtMatmulDescDestroy(desc);

  const double ops = 2.0 * double(m) * double(n) * double(k);
  const double tflops = (best_idx >= 0 && best_us > 0.0) ? (ops / (best_us * 1e6)) : 0.0;
  return {dtype_name, m, n, k, best_idx >= 0 ? best_us : 0.0, tflops, best_idx, tested};
}

Ceilings measure_ceilings(cudaStream_t stream) {
  Ceilings c{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  int core_khz = 0, mem_khz = 0, bus_bits = 0, l2 = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&core_khz, cudaDevAttrClockRate, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));

  c.gpu_name = prop.name;
  c.sm_arch = prop.major * 10 + prop.minor;
  c.sms = prop.multiProcessorCount;
  c.l2_bytes = static_cast<std::size_t>(l2);
  c.core_clock_mhz = core_khz / 1000;
  c.mem_clock_mhz = mem_khz / 1000;
  c.bus_bits = bus_bits;
  c.theoretical_bw_gbps = 2.0 * double(mem_khz) * 1e3 * (double(bus_bits) / 8.0) / 1e9;

  // STREAM HBM measurements
  const std::size_t read_bytes = 512ull << 20;
  const std::size_t copy_bytes = 256ull << 20;
  DevMem d_buf0(read_bytes);
  DevMem d_buf1(copy_bytes);
  DevMem d_sink(4096);
  fill_pattern(d_buf0.ptr, read_bytes, 0x12345678u, stream);
  fill_pattern(d_buf1.ptr, copy_bytes, 0x87654321u, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const int grid = c.sms * 16;
  Event ev0, ev1;

  // Boost GPU clocks and measure float4 Read-Only (512 MiB)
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

  // float4 Copy (256 MiB -> 256 MiB = 512 MiB moved)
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

  // cudaMemcpyAsync D2D (256 MiB -> 256 MiB = 512 MiB moved)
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

  // Release STREAM buffers before cuBLASLt buffers
  d_buf0 = DevMem();
  d_buf1 = DevMem();

  // cuBLASLt top-16 heuristics at DiT shapes
  cublasLtHandle_t lt = nullptr;
  if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) std::abort();
  const std::size_t ws_bytes = 64ull << 20;
  DevMem d_ws(ws_bytes);

  const int max_m = 16384, max_n = 14336, max_k = 5376;
  DevMem d_a(std::size_t(max_n) * max_k * 4);
  DevMem d_b(std::size_t(max_m) * max_k * 4);
  DevMem d_c(std::size_t(max_m) * max_n * 4);
  fill_pattern(d_a.ptr, d_a.bytes, 0x11111111u, stream);
  fill_pattern(d_b.ptr, d_b.bytes, 0x22222222u, stream);
  CUDA_CHECK(cudaMemsetAsync(d_c.ptr, 0, d_c.bytes, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  const int shapes[2][3] = {{16384, 5376, 5376}, {16384, 14336, 5376}};
  std::vector<LtShapeResult> lt_rows;

  for (const auto& s : shapes) {
    const int m = s[0], n = s[1], k = s[2];
    // INT8 (INT32 acc)
    fill_pattern(d_a.ptr, std::size_t(n) * k, 0x10101010u, stream);
    fill_pattern(d_b.ptr, std::size_t(m) * k, 0x20202020u, stream);
    auto r_i8 = bench_cublaslt_best16(lt, d_ws.ptr, ws_bytes, d_a.ptr, d_b.ptr, d_c.ptr, stream, "INT8 (INT32 acc)", m,
                                      n, k, CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I, CUDA_R_32I);
    c.tc_int8_tops = std::max(c.tc_int8_tops, r_i8.best_tflops);
    lt_rows.push_back(r_i8);

    // FP16 (FP16 acc)
    fill_f16(d_a.ptr, std::size_t(n) * k, 0.25f, stream);
    fill_f16(d_b.ptr, std::size_t(m) * k, 0.25f, stream);
    auto r_f16_16 = bench_cublaslt_best16(lt, d_ws.ptr, ws_bytes, d_a.ptr, d_b.ptr, d_c.ptr, stream, "FP16 (FP16 acc)",
                                          m, n, k, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F, CUDA_R_16F);
    c.tc_fp16_16_tf = std::max(c.tc_fp16_16_tf, r_f16_16.best_tflops);
    lt_rows.push_back(r_f16_16);

    // FP16 (FP32 acc)
    auto r_f16_32 = bench_cublaslt_best16(lt, d_ws.ptr, ws_bytes, d_a.ptr, d_b.ptr, d_c.ptr, stream, "FP16 (FP32 acc)",
                                          m, n, k, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    c.tc_fp16_32_tf = std::max(c.tc_fp16_32_tf, r_f16_32.best_tflops);
    lt_rows.push_back(r_f16_32);

    // BF16 (FP32 acc)
    fill_bf16(d_a.ptr, std::size_t(n) * k, 0.25f, stream);
    fill_bf16(d_b.ptr, std::size_t(m) * k, 0.25f, stream);
    auto r_bf16 = bench_cublaslt_best16(lt, d_ws.ptr, ws_bytes, d_a.ptr, d_b.ptr, d_c.ptr, stream, "BF16 (FP32 acc)", m,
                                        n, k, CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    c.tc_bf16_tf = std::max(c.tc_bf16_tf, r_bf16.best_tflops);
    lt_rows.push_back(r_bf16);

    // TF32 (FP32)
    fill_f32(d_a.ptr, std::size_t(n) * k, 0.25f, stream);
    fill_f32(d_b.ptr, std::size_t(m) * k, 0.25f, stream);
    auto r_tf32 = bench_cublaslt_best16(lt, d_ws.ptr, ws_bytes, d_a.ptr, d_b.ptr, d_c.ptr, stream, "TF32 (FP32 acc)", m,
                                        n, k, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F);
    c.tc_tf32_tf = std::max(c.tc_tf32_tf, r_tf32.best_tflops);
    lt_rows.push_back(r_tf32);
  }

  cublasLtDestroy(lt);

  std::printf("\n## Step A — Empirical Silicon Ceilings\n\n");
  std::printf("- **GPU**: `%s` (`sm_%d`, %d SMs, L2 = %.1f MiB)\n", c.gpu_name.c_str(), c.sm_arch, c.sms,
              double(c.l2_bytes) / (1024.0 * 1024.0));
  std::printf("- **Clocks & Bus**: Core max=%d MHz, Mem=%d MHz, Bus=%d-bit, Theoretical Bus = **%.1f GB/s**\n\n",
              c.core_clock_mhz, c.mem_clock_mhz, c.bus_bits, c.theoretical_bw_gbps);
  std::printf("| Ceiling Metric | Shape / Size | Measured | %% Theoretical Bus |\n");
  std::printf("|---|---:|---:|---:|\n");
  std::printf("| `HBM_READ_SOL` (float4 `__ldg`) | 512 MiB | **%.1f GB/s** | %.1f%% |\n", c.hbm_read_gbps,
              100.0 * c.hbm_read_gbps / c.theoretical_bw_gbps);
  std::printf("| `HBM_COPY_SOL` (float4 Copy) | 256+256 MiB | **%.1f GB/s** | %.1f%% |\n", c.hbm_copy_gbps,
              100.0 * c.hbm_copy_gbps / c.theoretical_bw_gbps);
  std::printf("| `HBM_D2D_SOL` (`cudaMemcpyAsync` D2D) | 256+256 MiB | **%.1f GB/s** | %.1f%% |\n", c.hbm_d2d_gbps,
              100.0 * c.hbm_d2d_gbps / c.theoretical_bw_gbps);
  for (const auto& r : lt_rows) {
    std::printf("| `cuBLASLt` %s (best/%d, idx=%d) | %dx%dx%d | **%.2f %s** (%.1f us) | — |\n", r.dtype, r.tested_algos,
                r.best_algo_idx, r.m, r.n, r.k, r.best_tflops,
                std::strstr(r.dtype, "INT8") ? "TOPS" : "TFLOP/s", r.best_us);
  }
  std::printf("\n- **Peak TC Ceilings**: `TC_INT8_SOL` = **%.2f TOPS**, `TC_FP16_16_SOL` = **%.2f TF**, `TC_FP16_32_SOL` = "
              "**%.2f TF**, `TC_BF16_SOL` = **%.2f TF**, `TC_TF32_SOL` = **%.2f TF**\n\n",
              c.tc_int8_tops, c.tc_fp16_16_tf, c.tc_fp16_32_tf, c.tc_bf16_tf, c.tc_tf32_tf);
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

int choose_slots(std::size_t slot_bytes, std::size_t l2_bytes, std::size_t max_pool_bytes = (3ull << 30)) {
  const std::size_t min_pool = std::max<std::size_t>(64ull << 20, 2ull * l2_bytes);
  if (slot_bytes == 0) return 2;
  std::size_t n = (min_pool + slot_bytes - 1) / slot_bytes;
  if (n < 2) n = 2;
  const std::size_t cap = std::max<std::size_t>(2, max_pool_bytes / slot_bytes);
  if (n > cap) n = cap;
  if (n > 32) n = 32;
  return static_cast<int>(n);
}

Timing3 measure_kernel_3way(int n_slots, cudaStream_t stream, const std::function<void(int, cudaStream_t)>& launch) {
  Timing3 t{};
  t.n_slots = n_slots;
  const int calls_per_graph = n_slots * 2;
  Event ev0, ev1;

  // Warmup eager outside capture (initializes any lazy handles / smem attributes)
  for (int i = 0; i < std::min(n_slots, 4); ++i) launch(i % n_slots, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  // Measure single-call ballpark to size timed repetitions (~40 ms target)
  CUDA_CHECK(cudaEventRecord(ev0.e, stream));
  launch(0, stream);
  CUDA_CHECK(cudaEventRecord(ev1.e, stream));
  CUDA_CHECK(cudaEventSynchronize(ev1.e));
  float probe_ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&probe_ms, ev0.e, ev1.e));
  const double probe_graph_ms = std::max(0.05, double(probe_ms) * calls_per_graph);
  const int graph_reps = std::clamp(int(std::ceil(40.0 / probe_graph_ms)), 1, 12);

  // 1. Cold-L2 CUDA Graph (rotating slots)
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
    t.graph_ok = false;
  }

  // 2. Warm-L2 CUDA Graph (slot 0 repeated)
  const int warm_calls = std::min(calls_per_graph, 16);
  const int warm_reps = std::clamp(int(std::ceil(25.0 / std::max(0.05, double(probe_ms) * warm_calls))), 1, 12);
  cudaGraph_t g_warm = nullptr;
  cudaGraphExec_t exec_warm = nullptr;
  if (t.graph_ok) {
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

  // 3. Eager Stream (rotating slots)
  const int eager_reps = std::min(graph_reps, 4);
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

struct HbmRow {
  std::string name;
  std::string shape;
  double bytes_mib = 0.0;
  Timing3 t{};
  double cold_gbps = 0.0;
  double pct_copy_sol = 0.0;
  double pct_read_sol = 0.0;
};

struct TcRow {
  std::string name;
  std::string shape;
  double ops_t = 0.0;
  Timing3 t{};
  double cold_tops = 0.0;
  std::string ref_label;
  double ref_sol = 0.0;
  double pct_tc_sol = 0.0;
};

bool want_kernel(const std::string& filter, const std::string& name) {
  return filter.empty() || name.find(filter) != std::string::npos;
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

}  // namespace

int main(int argc, char** argv) {
  int n_dev = 0;
  if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
    std::printf("skip: no CUDA device\n");
    return 77;
  }
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  if (prop.major < 8) {
    std::printf("skip: requires sm_80+\n");
    return 77;
  }

  std::string filter;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) filter = argv[++i];
  }

  Stream stream;
  const Ceilings ceil = measure_ceilings(stream.s);
  std::vector<HbmRow> hbm_rows;
  std::vector<TcRow> tc_rows;

  auto record_hbm = [&](const std::string& name, const std::string& shape, std::size_t bytes_moved, Timing3 t) {
    const double gbps = double(bytes_moved) / (t.cold_us * 1e3);
    HbmRow r{};
    r.name = name;
    r.shape = shape;
    r.bytes_mib = double(bytes_moved) / (1024.0 * 1024.0);
    r.t = t;
    r.cold_gbps = gbps;
    r.pct_copy_sol = 100.0 * gbps / ceil.hbm_copy_gbps;
    r.pct_read_sol = 100.0 * gbps / ceil.hbm_read_gbps;
    hbm_rows.push_back(r);
  };

  auto record_tc = [&](const std::string& name, const std::string& shape, double ops, Timing3 t,
                       const char* ref_label, double ref_sol) {
    const double tops = ops / (t.cold_us * 1e6);
    TcRow r{};
    r.name = name;
    r.shape = shape;
    r.ops_t = ops / 1e12;
    r.t = t;
    r.cold_tops = tops;
    r.ref_label = ref_label;
    r.ref_sol = ref_sol;
    r.pct_tc_sol = ref_sol > 0.0 ? (100.0 * tops / ref_sol) : 0.0;
    tc_rows.push_back(r);
  };

  // =========================================================================
  // HBM-BOUND KERNELS
  // =========================================================================

  // 1. norm::row_norm_bf16 (16384x2048, 16384x1024)
  for (int cols : {2048, 1024}) {
    const int rows = 16384;
    const std::string shape = std::to_string(rows) + "x" + std::to_string(cols);
    const std::string name = "norm::row_norm_bf16";
    if (!want_kernel(filter, name)) continue;
    const std::size_t elem_bytes = align256(std::size_t(rows) * cols * sizeof(__nv_bfloat16));
    const int n_slots = choose_slots(elem_bytes * 2, ceil.l2_bytes);
    DevMem d_x(elem_bytes * n_slots), d_out(elem_bytes * n_slots), d_w(align256(cols * sizeof(__nv_bfloat16)));
    fill_bf16(d_x.ptr, (elem_bytes * n_slots) / 2, 0.5f, stream.s);
    fill_bf16(d_w.ptr, cols, 1.0f, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      norm::rms_norm(d_x.as<__nv_bfloat16>(slot * elem_bytes), d_w.as<__nv_bfloat16>(), rows, cols, 1e-6f,
                     d_out.as<__nv_bfloat16>(slot * elem_bytes), s);
    });
    record_hbm(name, shape, 2ull * rows * cols * sizeof(__nv_bfloat16), t);
  }

  // 2. norm::row_norm_f16 (16384x1024)
  if (want_kernel(filter, "norm::row_norm_f16")) {
    const int rows = 16384, cols = 1024;
    const std::size_t elem_bytes = align256(std::size_t(rows) * cols * sizeof(__half));
    const int n_slots = choose_slots(elem_bytes * 2, ceil.l2_bytes);
    DevMem d_x(elem_bytes * n_slots), d_out(elem_bytes * n_slots), d_w(align256(cols * sizeof(__half)));
    fill_f16(d_x.ptr, (elem_bytes * n_slots) / 2, 0.5f, stream.s);
    fill_f16(d_w.ptr, cols, 1.0f, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      norm::rms_norm(d_x.as<__half>(slot * elem_bytes), d_w.as<__half>(), rows, cols, 1e-5f,
                     d_out.as<__half>(slot * elem_bytes), s);
    });
    record_hbm("norm::row_norm_f16", "16384x1024", 2ull * rows * cols * sizeof(__half), t);
  }

  // 3. norm::modulate_bf16 (16384x5376)
  if (want_kernel(filter, "norm::modulate_bf16")) {
    const int rows = 16384, cols = 5376;
    const std::size_t elem_bytes = align256(std::size_t(rows) * cols * sizeof(__nv_bfloat16));
    const int n_slots = choose_slots(elem_bytes * 2, ceil.l2_bytes);
    DevMem d_x(elem_bytes * n_slots), d_out(elem_bytes * n_slots);
    DevMem d_w(align256(cols * sizeof(__nv_bfloat16))), d_sh(align256(cols * sizeof(float))),
        d_sc(align256(cols * sizeof(float))), d_rng(align256(sizeof(norm::Range)));
    fill_bf16(d_x.ptr, (elem_bytes * n_slots) / 2, 0.5f, stream.s);
    fill_bf16(d_w.ptr, cols, 1.0f, stream.s);
    fill_f32(d_sh.ptr, cols, 0.01f, stream.s);
    fill_f32(d_sc.ptr, cols, 0.05f, stream.s);
    const norm::Range h_rng{0, rows, 0};
    CUDA_CHECK(cudaMemcpyAsync(d_rng.ptr, &h_rng, sizeof(h_rng), cudaMemcpyHostToDevice, stream.s));
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      norm::modulate(d_x.as<__nv_bfloat16>(slot * elem_bytes), d_w.as<__nv_bfloat16>(), 1e-6f, d_sh.as<float>(),
                     d_sc.as<float>(), cols, d_rng.as<norm::Range>(), 1, cols,
                     d_out.as<__nv_bfloat16>(slot * elem_bytes), s);
    });
    record_hbm("norm::modulate_bf16", "16384x5376", 2ull * rows * cols * sizeof(__nv_bfloat16), t);
  }

  // 4. norm::gate_bf16 (16384x5376)
  if (want_kernel(filter, "norm::gate_bf16")) {
    const int rows = 16384, cols = 5376;
    const std::size_t elem_bytes = align256(std::size_t(rows) * cols * sizeof(__nv_bfloat16));
    const int n_slots = choose_slots(elem_bytes * 2, ceil.l2_bytes);
    DevMem d_x(elem_bytes * n_slots), d_y(elem_bytes * n_slots);
    DevMem d_g(align256(cols * sizeof(float))), d_rng(align256(sizeof(norm::Range)));
    fill_bf16(d_x.ptr, (elem_bytes * n_slots) / 2, 0.5f, stream.s);
    fill_bf16(d_y.ptr, (elem_bytes * n_slots) / 2, 0.2f, stream.s);
    fill_f32(d_g.ptr, cols, 0.1f, stream.s);
    const norm::Range h_rng{0, rows, 0};
    CUDA_CHECK(cudaMemcpyAsync(d_rng.ptr, &h_rng, sizeof(h_rng), cudaMemcpyHostToDevice, stream.s));
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      norm::gate(d_x.as<__nv_bfloat16>(slot * elem_bytes), d_y.as<__nv_bfloat16>(slot * elem_bytes), d_g.as<float>(),
                 cols, d_rng.as<norm::Range>(), 1, cols, s);
    });
    record_hbm("norm::gate_bf16", "16384x5376", 3ull * rows * cols * sizeof(__nv_bfloat16), t);
  }

  // 5. norm::act_inplace_silu (16384x5376)
  if (want_kernel(filter, "norm::act_inplace_silu")) {
    const int rows = 16384, cols = 5376;
    const std::size_t count = std::size_t(rows) * cols;
    const std::size_t elem_bytes = align256(count * sizeof(__nv_bfloat16));
    const int n_slots = choose_slots(elem_bytes, ceil.l2_bytes);
    DevMem d_x(elem_bytes * n_slots);
    fill_bf16(d_x.ptr, (elem_bytes * n_slots) / 2, 0.5f, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      norm::silu(d_x.as<__nv_bfloat16>(slot * elem_bytes), count, s);
    });
    record_hbm("norm::act_inplace_silu", "16384x5376", 2ull * count * sizeof(__nv_bfloat16), t);
  }

  // 6. norm::gate_broadcast (16384x5376)
  if (want_kernel(filter, "norm::gate_broadcast")) {
    const int rows = 16384, cols = 5376;
    const std::size_t elem_bytes = align256(std::size_t(rows) * cols * sizeof(__nv_bfloat16));
    const int n_slots = choose_slots(elem_bytes * 2, ceil.l2_bytes);
    DevMem d_h(elem_bytes * n_slots), d_y(elem_bytes * n_slots), d_sc(align256(cols * sizeof(float)));
    fill_bf16(d_h.ptr, (elem_bytes * n_slots) / 2, 0.5f, stream.s);
    fill_bf16(d_y.ptr, (elem_bytes * n_slots) / 2, 0.2f, stream.s);
    fill_f32(d_sc.ptr, cols, 0.1f, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      norm::gate_broadcast(d_h.as<__nv_bfloat16>(slot * elem_bytes), d_y.as<__nv_bfloat16>(slot * elem_bytes),
                           d_sc.as<float>(), rows, cols, s);
    });
    record_hbm("norm::gate_broadcast", "16384x5376", 3ull * rows * cols * sizeof(__nv_bfloat16), t);
  }

  // 7. bf16::swiglu (16384x14336)
  if (want_kernel(filter, "bf16::swiglu")) {
    const int rows = 16384, cols = 14336;
    const std::size_t in_bytes = align256(std::size_t(rows) * (2 * cols) * sizeof(__nv_bfloat16));
    const std::size_t out_bytes = align256(std::size_t(rows) * cols * sizeof(__nv_bfloat16));
    const int n_slots = choose_slots(in_bytes + out_bytes, ceil.l2_bytes);
    DevMem d_in(in_bytes * n_slots), d_out(out_bytes * n_slots);
    fill_bf16(d_in.ptr, (in_bytes * n_slots) / 2, 0.3f, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      linear::bf16::quantize(linear::Input::swiglu, d_in.as<__nv_bfloat16>(slot * in_bytes), rows, cols,
                             d_out.as<void>(slot * out_bytes), s);
    });
    record_hbm("bf16::swiglu", "16384x14336", 3ull * rows * cols * sizeof(__nv_bfloat16), t);
  }

  // 8. linear::int8::quantize_rows (16384x5376, 16384x14336)
  for (int cols : {5376, 14336}) {
    const int rows = 16384;
    const std::string name = "linear::int8::quantize_rows";
    const std::string shape = std::to_string(rows) + "x" + std::to_string(cols);
    if (!want_kernel(filter, name)) continue;
    const std::size_t in_bytes = align256(std::size_t(rows) * cols * sizeof(__nv_bfloat16));
    const std::size_t out_bytes = align256(linear::int8::coded_bytes(linear::Input::plain, rows, cols));
    const int n_slots = choose_slots(in_bytes + out_bytes, ceil.l2_bytes);
    DevMem d_in(in_bytes * n_slots), d_out(out_bytes * n_slots);
    fill_bf16(d_in.ptr, (in_bytes * n_slots) / 2, 0.5f, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      linear::int8::quantize(linear::Input::plain, d_in.as<__nv_bfloat16>(slot * in_bytes), rows, cols,
                             d_out.as<void>(slot * out_bytes), s);
    });
    record_hbm(name, shape, std::size_t(rows) * cols * 3 + std::size_t(rows) * 4, t);
  }

  // 9. linear::int8::quantize_norm_rows (16384x5376, no-residual & with-residual)
  for (bool has_res : {false, true}) {
    const int rows = 16384, cols = 5376;
    const std::string name = has_res ? "linear::int8::quantize_norm_rows(+res)" : "linear::int8::quantize_norm_rows";
    if (!want_kernel(filter, "quantize_norm_rows")) continue;
    const std::size_t x_bytes = align256(std::size_t(rows) * cols * sizeof(__nv_bfloat16));
    const std::size_t out_bytes = align256(linear::int8::coded_bytes(linear::Input::plain, rows, cols));
    const int n_slots = choose_slots(x_bytes * (has_res ? 2 : 1) + out_bytes, ceil.l2_bytes);
    DevMem d_x(x_bytes * n_slots), d_y(has_res ? x_bytes * n_slots : 256), d_out(out_bytes * n_slots);
    DevMem d_w(align256(cols * sizeof(__nv_bfloat16))), d_sh(align256(cols * sizeof(float))),
        d_sc(align256(cols * sizeof(float))), d_g(align256(cols * sizeof(float))),
        d_rng(align256(sizeof(norm::Range)));
    fill_bf16(d_x.ptr, (x_bytes * n_slots) / 2, 0.5f, stream.s);
    if (has_res) fill_bf16(d_y.ptr, (x_bytes * n_slots) / 2, 0.2f, stream.s);
    fill_bf16(d_w.ptr, cols, 1.0f, stream.s);
    fill_f32(d_sh.ptr, cols, 0.01f, stream.s);
    fill_f32(d_sc.ptr, cols, 0.05f, stream.s);
    fill_f32(d_g.ptr, cols, 0.1f, stream.s);
    const norm::Range h_rng{0, rows, 0};
    CUDA_CHECK(cudaMemcpyAsync(d_rng.ptr, &h_rng, sizeof(h_rng), cudaMemcpyHostToDevice, stream.s));
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      linear::Norm n{};
      n.weight = d_w.as<__nv_bfloat16>();
      n.eps = 1e-6f;
      n.shift = d_sh.as<float>();
      n.scale = d_sc.as<float>();
      n.stride = cols;
      n.ranges = d_rng.as<norm::Range>();
      n.count = 1;
      if (has_res) n.residual = linear::Residual{d_y.as<__nv_bfloat16>(slot * x_bytes), d_g.as<float>()};
      linear::int8::quantize_norm(n, d_x.as<__nv_bfloat16>(slot * x_bytes), 0, rows, cols,
                                  d_out.as<void>(slot * out_bytes), s);
    });
    const std::size_t bytes =
        has_res ? (std::size_t(rows) * cols * 7 + std::size_t(rows) * 4) : (std::size_t(rows) * cols * 3 + std::size_t(rows) * 4);
    record_hbm(name, "16384x5376", bytes, t);
  }

  // 10. linear::w4a8::fused_q256_lora_down_r32 (16384x5376)
  if (want_kernel(filter, "fused_q256_lora_down_r32")) {
    const int rows = 16384, cols = 5376, rank = 32, grp = 256;
    DevMem w_mem;
    linear::Weight w = make_int4_device_weight(w_mem, cols, cols, rank, grp, stream.s);
    const std::size_t in_bytes = align256(std::size_t(rows) * cols * sizeof(__nv_bfloat16));
    const std::size_t out_bytes = align256(linear::w4a8::coded_bytes(linear::Input::plain, rows, cols, rank, grp));
    const int n_slots = choose_slots(in_bytes + out_bytes, ceil.l2_bytes);
    DevMem d_in(in_bytes * n_slots), d_out(out_bytes * n_slots);
    fill_bf16(d_in.ptr, (in_bytes * n_slots) / 2, 0.5f, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      linear::w4a8::quantize(linear::Input::plain, d_in.as<__nv_bfloat16>(slot * in_bytes), rows, cols, w,
                             d_out.as<void>(slot * out_bytes), s);
    });
    const std::size_t bytes = std::size_t(rows) * cols * 3 + std::size_t(rows) * (cols / grp) * 2 +
                              std::size_t(rows) * rank * 2 + std::size_t(cols) * (rank + 1) * 2;
    record_hbm("linear::w4a8::fused_q256_lora_down_r32", "16384x5376", bytes, t);
  }

  // 11. vae::swiglu_f16 (16384x4096)
  if (want_kernel(filter, "vae::swiglu_f16")) {
    const int rows = 16384, ff = 4096;
    const std::size_t in_bytes = align256(std::size_t(rows) * (2 * ff) * sizeof(__half));
    const std::size_t out_bytes = align256(std::size_t(rows) * ff * sizeof(__half));
    const int n_slots = choose_slots(in_bytes + out_bytes, ceil.l2_bytes);
    DevMem d_in(in_bytes * n_slots), d_out(out_bytes * n_slots);
    fill_f16(d_in.ptr, (in_bytes * n_slots) / 2, 0.3f, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      vae::launch_swiglu_f16(d_in.as<__half>(slot * in_bytes), rows, d_out.as<__half>(slot * out_bytes), s);
    });
    record_hbm("vae::swiglu_f16", "16384x4096", 3ull * rows * ff * sizeof(__half), t);
  }

  // 12. vae::add_scaled_f16 (16384x1024)
  if (want_kernel(filter, "vae::add_scaled_f16")) {
    const int rows = 16384, cols = 1024;
    const std::size_t elem_bytes = align256(std::size_t(rows) * cols * sizeof(__half));
    const int n_slots = choose_slots(elem_bytes * 2, ceil.l2_bytes);
    DevMem d_x(elem_bytes * n_slots), d_y(elem_bytes * n_slots), d_sc(align256(cols * sizeof(float)));
    fill_f16(d_x.ptr, (elem_bytes * n_slots) / 2, 0.5f, stream.s);
    fill_f16(d_y.ptr, (elem_bytes * n_slots) / 2, 0.2f, stream.s);
    fill_f32(d_sc.ptr, cols, 0.1f, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      vae::launch_add_scaled_f16(d_x.as<__half>(slot * elem_bytes), d_y.as<__half>(slot * elem_bytes),
                                 d_sc.as<float>(), rows, s);
    });
    record_hbm("vae::add_scaled_f16", "16384x1024", 3ull * rows * cols * sizeof(__half), t);
  }

  // 13. vae::cast_fp16_bf16_inplace (16384x3072)
  if (want_kernel(filter, "vae::cast_fp16_bf16_inplace")) {
    const int rows = 16384, cols = 3072;
    const std::size_t count = std::size_t(rows) * cols;
    const std::size_t elem_bytes = align256(count * sizeof(__half));
    const int n_slots = choose_slots(elem_bytes, ceil.l2_bytes);
    DevMem d_buf(elem_bytes * n_slots);
    fill_f16(d_buf.ptr, (elem_bytes * n_slots) / 2, 0.5f, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      vae::launch_cast_fp16_bf16_inplace(d_buf.as<void>(slot * elem_bytes), count / 2, true, s);
    });
    record_hbm("vae::cast_fp16_bf16_inplace", "16384x3072", 2ull * count * sizeof(__half), t);
  }

  // 14. vae::add_scaled_rms_norm_quant (16384x2048)
  if (want_kernel(filter, "vae::add_scaled_rms_norm_quant")) {
    const int rows = 16384, cols = 2048;
    const std::size_t x_bytes = align256(std::size_t(rows) * cols * sizeof(__half));
    const std::size_t y_bytes = align256(std::size_t(rows) * cols * sizeof(__nv_bfloat16));
    const std::size_t q_bytes = align256(std::size_t(rows) * cols);
    const std::size_t qs_bytes = align256(std::size_t(rows) * sizeof(float));
    const int n_slots = choose_slots(x_bytes + y_bytes + q_bytes + qs_bytes, ceil.l2_bytes);
    DevMem d_x(x_bytes * n_slots), d_y(y_bytes * n_slots), d_q(q_bytes * n_slots), d_qs(qs_bytes * n_slots);
    DevMem d_sc(align256(cols * sizeof(float))), d_nw(align256(cols * sizeof(float)));
    fill_f16(d_x.ptr, (x_bytes * n_slots) / 2, 0.5f, stream.s);
    fill_bf16(d_y.ptr, (y_bytes * n_slots) / 2, 0.2f, stream.s);
    fill_f32(d_sc.ptr, cols, 0.1f, stream.s);
    fill_f32(d_nw.ptr, cols, 1.0f, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      vae::launch_add_scaled_norm_quant(rows, d_x.as<__half>(slot * x_bytes), d_y.as<__nv_bfloat16>(slot * y_bytes),
                                        d_sc.as<float>(), d_nw.as<float>(), d_q.as<std::int8_t>(slot * q_bytes),
                                        d_qs.as<float>(slot * qs_bytes), s);
    });
    record_hbm("vae::add_scaled_rms_norm_quant", "16384x2048", std::size_t(rows) * cols * 7 + std::size_t(rows) * 4, t);
  }

  // 15. qwen3vl::unpack_w4g32 (5120x14336)
  if (want_kernel(filter, "qwen3vl::unpack_w4g32")) {
    const int rows = 5120, cols = 14336;
    const std::size_t code_bytes = align256(std::size_t(rows) * cols / 2);
    const std::size_t param_bytes = align256((std::size_t(rows) * cols / 32) * sizeof(std::uint16_t));
    const std::size_t out_bytes = align256(std::size_t(rows) * cols);
    const int n_slots = choose_slots(code_bytes + param_bytes + out_bytes, ceil.l2_bytes);
    DevMem d_c(code_bytes * n_slots), d_p(param_bytes * n_slots), d_o(out_bytes * n_slots);
    fill_pattern(d_c.ptr, code_bytes * n_slots, 0xABCDEF01u, stream.s);
    fill_pattern(d_p.ptr, param_bytes * n_slots, 0x10203040u, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      text_encoder::unpack_w4_to_i8(d_c.as<std::uint8_t>(slot * code_bytes),
                                    d_p.as<std::uint16_t>(slot * param_bytes), rows, cols,
                                    d_o.as<std::int8_t>(slot * out_bytes), s);
    });
    const std::size_t bytes = (std::size_t(rows) * cols / 2) + (std::size_t(rows) * cols / 32) * 2 + std::size_t(rows) * cols;
    record_hbm("qwen3vl::unpack_w4g32", "5120x14336", bytes, t);
  }

  // =========================================================================
  // COMPUTE-BOUND KERNELS
  // =========================================================================

  // 1. linear::int8::gemm (16384x5376x5376, 16384x14336x5376, 16384x5376x14336)
  const int int8_shapes[3][3] = {{16384, 5376, 5376}, {16384, 14336, 5376}, {16384, 5376, 14336}};
  for (const auto& sh : int8_shapes) {
    const int m = sh[0], n = sh[1], k = sh[2];
    const std::string shape = std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);
    if (!want_kernel(filter, "linear::int8::gemm")) continue;
    const std::size_t x_bytes = align256(linear::int8::coded_bytes(linear::Input::plain, m, k));
    const std::size_t w_bytes = align256(std::size_t(n) * k);
    const std::size_t ws_bytes = align256(std::size_t(n) * sizeof(float));
    const std::size_t y_bytes = align256(std::size_t(m) * n * sizeof(__nv_bfloat16));
    const int n_slots = choose_slots(x_bytes + w_bytes + y_bytes, ceil.l2_bytes);
    DevMem d_x(x_bytes * n_slots), d_w(w_bytes * n_slots), d_ws(ws_bytes * n_slots), d_y(y_bytes * n_slots);
    fill_pattern(d_x.ptr, x_bytes * n_slots, 0x12340001u, stream.s);
    fill_pattern(d_w.ptr, w_bytes * n_slots, 0x56780002u, stream.s);
    fill_f32(d_ws.ptr, (ws_bytes * n_slots) / 4, 0.01f, stream.s);
    for (int s = 0; s < n_slots; ++s) {
      auto cb = linear::int8::coded_at(d_x.as<void>(s * x_bytes), m, k);
      fill_f32(cb.scale, m, 0.01f, stream.s);
    }
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      auto cb = linear::int8::coded_at(d_x.as<void>(slot * x_bytes), m, k);
      linear::Weight w{};
      w.codes = d_w.as<void>(slot * w_bytes);
      w.scale = d_ws.as<float>(slot * ws_bytes);
      w.rows = n;
      w.cols = k;
      linear::int8::multiply(cb.view(), w, d_y.as<__nv_bfloat16>(slot * y_bytes), s);
    });
    record_tc("linear::int8::gemm", shape, 2.0 * double(m) * double(n) * double(k), t, "TC_INT8", ceil.tc_int8_tops);
  }

  // 2. linear::int8::dual_swiglu (16384x14336x5376 DiT & 16384x8192x2048 Video VAE)
  const int swiglu_shapes[2][3] = {{16384, 14336, 5376}, {16384, 8192, 2048}};
  for (const auto& sh : swiglu_shapes) {
    const int m = sh[0], n_half = sh[1], k = sh[2];
    const int n_full = 2 * n_half;
    const std::string shape = std::to_string(m) + "x" + std::to_string(n_half) + "x" + std::to_string(k);
    if (!want_kernel(filter, "linear::int8::dual_swiglu")) continue;
    const std::size_t x_bytes = align256(linear::int8::coded_bytes(linear::Input::plain, m, k));
    const std::size_t w_bytes = align256(std::size_t(n_full) * k);
    const std::size_t ws_bytes = align256(std::size_t(n_full) * sizeof(float));
    const std::size_t y_bytes = align256(std::size_t(m) * n_half * sizeof(__nv_bfloat16));
    const int n_slots = choose_slots(x_bytes + w_bytes + y_bytes, ceil.l2_bytes);
    DevMem d_x(x_bytes * n_slots), d_w(w_bytes * n_slots), d_ws(ws_bytes * n_slots), d_y(y_bytes * n_slots);
    fill_pattern(d_x.ptr, x_bytes * n_slots, 0x11223344u, stream.s);
    fill_pattern(d_w.ptr, w_bytes * n_slots, 0x55667788u, stream.s);
    fill_f32(d_ws.ptr, (ws_bytes * n_slots) / 4, 0.01f, stream.s);
    for (int s = 0; s < n_slots; ++s) {
      auto cb = linear::int8::coded_at(d_x.as<void>(s * x_bytes), m, k);
      fill_f32(cb.scale, m, 0.01f, stream.s);
    }
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      auto cb = linear::int8::coded_at(d_x.as<void>(slot * x_bytes), m, k);
      linear::Weight w{};
      w.codes = d_w.as<void>(slot * w_bytes);
      w.scale = d_ws.as<float>(slot * ws_bytes);
      w.rows = n_full;
      w.cols = k;
      linear::int8::multiply_swiglu(cb.view(), w, d_y.as<__nv_bfloat16>(slot * y_bytes), s);
    });
    record_tc("linear::int8::dual_swiglu", shape, 2.0 * double(m) * double(n_full) * double(k), t, "TC_INT8",
              ceil.tc_int8_tops);
  }

  // 3. linear::w4a8::gemm (16384x5376x5376, 16384x5376x14336)
  const int w4a8_shapes[2][3] = {{16384, 5376, 5376}, {16384, 5376, 14336}};
  for (const auto& sh : w4a8_shapes) {
    const int m = sh[0], n = sh[1], k = sh[2], rank = 32, grp = 256;
    const std::string shape = std::to_string(m) + "x" + std::to_string(n) + "x" + std::to_string(k);
    if (!want_kernel(filter, "linear::w4a8::gemm")) continue;
    const std::size_t x_bytes = align256(linear::w4a8::coded_bytes(linear::Input::plain, m, k, rank, grp));
    const std::size_t w_bytes = align256(linear::int4::weight_bytes(n, k, rank, grp));
    const std::size_t y_bytes = align256(std::size_t(m) * n * sizeof(__nv_bfloat16));
    const int n_slots = choose_slots(x_bytes + w_bytes + y_bytes, ceil.l2_bytes);
    DevMem d_in(std::size_t(m) * k * sizeof(__nv_bfloat16));
    fill_bf16(d_in.ptr, std::size_t(m) * k, 0.4f, stream.s);
    std::vector<DevMem> w_mems(n_slots);
    std::vector<linear::Weight> ws(n_slots);
    DevMem d_x(x_bytes * n_slots), d_y(y_bytes * n_slots);
    std::vector<linear::Coded> xs(n_slots);
    for (int s = 0; s < n_slots; ++s) {
      ws[s] = make_int4_device_weight(w_mems[s], n, k, rank, grp, stream.s);
      xs[s] = linear::w4a8::quantize(linear::Input::plain, d_in.as<__nv_bfloat16>(), m, k, ws[s],
                                     d_x.as<void>(s * x_bytes), stream.s);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream.s));
    d_in = DevMem();
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      linear::w4a8::multiply(xs[slot], ws[slot], d_y.as<__nv_bfloat16>(slot * y_bytes), s);
    });
    record_tc("linear::w4a8::gemm", shape, 2.0 * double(m) * double(n) * double(k), t, "TC_INT8", ceil.tc_int8_tops);
  }

  // 4. linear::w4a8::swiglu_quant256_r32 (16384x14336x5376)
  if (want_kernel(filter, "linear::w4a8::swiglu_quant256_r32")) {
    const int m = 16384, n_half = 14336, k = 5376, rank = 32, grp = 256;
    const std::size_t x_bytes = align256(linear::w4a8::coded_bytes(linear::Input::plain, m, k, rank, grp));
    const std::size_t out_bytes = align256(linear::w4a8::coded_bytes(linear::Input::plain, m, n_half, rank, grp));
    const std::size_t w1_bytes = align256(linear::int4::weight_bytes(2 * n_half, k, rank, grp));
    const std::size_t w2_bytes = align256(linear::int4::weight_bytes(k, n_half, rank, grp));
    const std::size_t scratch_bytes = align256(std::size_t(m) * (n_half / grp) * rank * sizeof(float));
    const int n_slots = choose_slots(x_bytes + out_bytes + w1_bytes, ceil.l2_bytes);
    DevMem d_in(std::size_t(m) * k * sizeof(__nv_bfloat16));
    fill_bf16(d_in.ptr, std::size_t(m) * k, 0.4f, stream.s);
    std::vector<DevMem> w1_mems(n_slots), w2_mems(n_slots);
    std::vector<linear::Weight> w1s(n_slots), w2s(n_slots);
    DevMem d_x(x_bytes * n_slots), d_out(out_bytes * n_slots), d_scratch(scratch_bytes);
    std::vector<linear::Coded> xs(n_slots);
    for (int s = 0; s < n_slots; ++s) {
      w1s[s] = make_int4_device_weight(w1_mems[s], 2 * n_half, k, rank, grp, stream.s);
      w2s[s] = make_int4_device_weight(w2_mems[s], k, n_half, rank, grp, stream.s);
      xs[s] = linear::w4a8::quantize(linear::Input::plain, d_in.as<__nv_bfloat16>(), m, k, w1s[s],
                                     d_x.as<void>(s * x_bytes), stream.s);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream.s));
    d_in = DevMem();
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      linear::w4a8::multiply_swiglu_quantize(xs[slot], w1s[slot], w2s[slot], d_out.as<void>(slot * out_bytes),
                                             d_scratch.ptr, s);
    });
    record_tc("linear::w4a8::swiglu_quant256_r32", "16384x14336x5376", 2.0 * double(m) * double(2 * n_half) * double(k),
              t, "TC_INT8", ceil.tc_int8_tops);
  }

  // 5. linear::int4(w4a4)::gemm (16384x5376x5376)
  if (want_kernel(filter, "linear::int4(w4a4)::gemm")) {
    const int m = 16384, n = 5376, k = 5376, rank = 32, grp = 256;
    const std::size_t x_bytes = align256(linear::int4::coded_bytes(linear::Input::plain, m, k, rank, grp));
    const std::size_t w_bytes = align256(linear::int4::weight_bytes(n, k, rank, grp));
    const std::size_t y_bytes = align256(std::size_t(m) * n * sizeof(__nv_bfloat16));
    const int n_slots = choose_slots(x_bytes + w_bytes + y_bytes, ceil.l2_bytes);
    DevMem d_in(std::size_t(m) * k * sizeof(__nv_bfloat16));
    fill_bf16(d_in.ptr, std::size_t(m) * k, 0.4f, stream.s);
    std::vector<DevMem> w_mems(n_slots);
    std::vector<linear::Weight> ws(n_slots);
    DevMem d_x(x_bytes * n_slots), d_y(y_bytes * n_slots);
    std::vector<linear::Coded> xs(n_slots);
    for (int s = 0; s < n_slots; ++s) {
      ws[s] = make_int4_device_weight(w_mems[s], n, k, rank, grp, stream.s);
      xs[s] = linear::int4::quantize(linear::Input::plain, d_in.as<__nv_bfloat16>(), m, k, ws[s],
                                     d_x.as<void>(s * x_bytes), stream.s);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream.s));
    d_in = DevMem();
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      linear::int4::multiply(xs[slot], ws[slot], d_y.as<__nv_bfloat16>(slot * y_bytes), s);
    });
    record_tc("linear::int4(w4a4)::gemm", "16384x5376x5376", 2.0 * double(m) * double(n) * double(k), t,
              "2xTC_INT8(INT4)", 2.0 * ceil.tc_int8_tops);
  }

  // 6. linear::int4(w4a4)::swiglu (16384x14336x5376)
  if (want_kernel(filter, "linear::int4(w4a4)::swiglu")) {
    const int m = 16384, n_half = 14336, k = 5376, rank = 32, grp = 256;
    const std::size_t x_bytes = align256(linear::int4::coded_bytes(linear::Input::plain, m, k, rank, grp));
    const std::size_t w_bytes = align256(linear::int4::weight_bytes(2 * n_half, k, rank, grp));
    const std::size_t y_bytes = align256(std::size_t(m) * n_half * sizeof(__nv_bfloat16));
    const int n_slots = choose_slots(x_bytes + w_bytes + y_bytes, ceil.l2_bytes);
    DevMem d_in(std::size_t(m) * k * sizeof(__nv_bfloat16));
    fill_bf16(d_in.ptr, std::size_t(m) * k, 0.4f, stream.s);
    std::vector<DevMem> w_mems(n_slots);
    std::vector<linear::Weight> ws(n_slots);
    DevMem d_x(x_bytes * n_slots), d_y(y_bytes * n_slots);
    std::vector<linear::Coded> xs(n_slots);
    for (int s = 0; s < n_slots; ++s) {
      ws[s] = make_int4_device_weight(w_mems[s], 2 * n_half, k, rank, grp, stream.s);
      xs[s] = linear::int4::quantize(linear::Input::plain, d_in.as<__nv_bfloat16>(), m, k, ws[s],
                                     d_x.as<void>(s * x_bytes), stream.s);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream.s));
    d_in = DevMem();
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      linear::int4::multiply_swiglu(xs[slot], ws[slot], d_y.as<__nv_bfloat16>(slot * y_bytes), s);
    });
    record_tc("linear::int4(w4a4)::swiglu", "16384x14336x5376", 2.0 * double(m) * double(2 * n_half) * double(k), t,
              "2xTC_INT8(INT4)", 2.0 * ceil.tc_int8_tops);
  }

  // 7. linear::bf16::gemm (16384x5376x5376)
  if (want_kernel(filter, "linear::bf16::gemm")) {
    const int m = 16384, n = 5376, k = 5376;
    const std::size_t x_bytes = align256(std::size_t(m) * k * sizeof(__nv_bfloat16));
    const std::size_t w_bytes = align256(std::size_t(n) * k * sizeof(__nv_bfloat16));
    const std::size_t y_bytes = align256(std::size_t(m) * n * sizeof(__nv_bfloat16));
    const int n_slots = choose_slots(x_bytes + w_bytes + y_bytes, ceil.l2_bytes);
    DevMem d_x(x_bytes * n_slots), d_w(w_bytes * n_slots), d_y(y_bytes * n_slots);
    fill_bf16(d_x.ptr, (x_bytes * n_slots) / 2, 0.3f, stream.s);
    fill_bf16(d_w.ptr, (w_bytes * n_slots) / 2, 0.2f, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      linear::Coded x{d_x.as<void>(slot * x_bytes), nullptr, m, k};
      linear::Weight w{};
      w.codes = d_w.as<void>(slot * w_bytes);
      w.rows = n;
      w.cols = k;
      linear::bf16::multiply(x, w, d_y.as<__nv_bfloat16>(slot * y_bytes), s);
    });
    record_tc("linear::bf16::gemm", "16384x5376x5376", 2.0 * double(m) * double(n) * double(k), t, "TC_BF16",
              ceil.tc_bf16_tf);
  }

  // 8. attn::dense (PvInt8, S=16384, H=42, D=128)
  if (want_kernel(filter, "attn::dense")) {
    const int rows = 16384, heads = 42, dim = 128;
    const std::size_t qkv_bytes = align256(std::size_t(rows) * 3 * heads * dim * sizeof(__nv_bfloat16));
    const std::size_t out_bytes = align256(std::size_t(rows) * heads * dim * sizeof(__nv_bfloat16));
    const std::size_t ws_bytes = align256(attn::workspace_bytes(attn::Path::mma_int8, rows, heads));
    const int n_slots = choose_slots(qkv_bytes + out_bytes, ceil.l2_bytes);
    DevMem d_qkv(qkv_bytes * n_slots), d_out(out_bytes * n_slots), d_ws(ws_bytes);
    DevMem d_qn(align256(std::size_t(heads) * dim * sizeof(__nv_bfloat16)));
    DevMem d_kn(align256(std::size_t(heads) * dim * sizeof(__nv_bfloat16)));
    DevMem d_rope(align256(std::size_t(rows) * dim * 2 * sizeof(__nv_bfloat16)));
    std::vector<std::int32_t> h_order(std::size_t(heads) * rows);
    for (int h = 0; h < heads; ++h)
      for (int r = 0; r < rows; ++r) h_order[std::size_t(h) * rows + r] = r;
    DevMem d_order(align256(h_order.size() * sizeof(std::int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_order.ptr, h_order.data(), h_order.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream.s));
    fill_bf16(d_qkv.ptr, (qkv_bytes * n_slots) / 2, 0.25f, stream.s);
    fill_bf16(d_qn.ptr, std::size_t(heads) * dim, 1.0f, stream.s);
    fill_bf16(d_kn.ptr, std::size_t(heads) * dim, 1.0f, stream.s);
    fill_bf16(d_rope.ptr, std::size_t(rows) * dim * 2, 0.5f, stream.s);

    int dev = 0, smem_optin = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));

    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      attn::Args a{};
      a.qkv = d_qkv.as<__nv_bfloat16>(slot * qkv_bytes);
      a.q_norm = d_qn.as<__nv_bfloat16>();
      a.k_norm = d_kn.as<__nv_bfloat16>();
      a.rope = d_rope.as<__nv_bfloat16>();
      a.eps = 1e-6f;
      a.rows = rows;
      a.heads = heads;
      a.device = {ceil.sms, static_cast<std::size_t>(smem_optin), ceil.l2_bytes};
      a.path = attn::Path::mma_int8;
      a.workspace = d_ws.ptr;
      a.workspace_bytes = ws_bytes;
      a.out = d_out.as<__nv_bfloat16>(slot * out_bytes);
      attn::Plan p{}; p.order = d_order.as<std::int32_t>(); p.rows.active_rows = rows; attn::attend(a, p, s);
    });
    record_tc("attn::dense(mma_int8)", "S=16384,H=42,D=128", 4.0 * double(heads) * double(rows) * double(rows) * double(dim),
              t, "TC_INT8", ceil.tc_int8_tops);
  }

  // 9. flash::attend (S=4096, H=16, D=128, full)
  if (want_kernel(filter, "flash::attend")) {
    const int rows = 4096, heads = 16, dim = 128;
    const std::size_t qkv_bytes = align256(std::size_t(rows) * 3 * heads * dim * sizeof(__nv_bfloat16));
    const std::size_t out_bytes = align256(std::size_t(rows) * heads * dim * sizeof(__nv_bfloat16));
    const int n_slots = choose_slots(qkv_bytes + out_bytes, ceil.l2_bytes);
    DevMem d_qkv(qkv_bytes * n_slots), d_out(out_bytes * n_slots);
    fill_bf16(d_qkv.ptr, (qkv_bytes * n_slots) / 2, 0.25f, stream.s);
    auto t = measure_kernel_3way(n_slots, stream.s, [&](int slot, cudaStream_t s) {
      auto* base = d_qkv.as<__nv_bfloat16>(slot * qkv_bytes);
      flash::Args a{};
      a.q = base;
      a.k = base + std::size_t(heads) * dim;
      a.v = base + std::size_t(2 * heads) * dim;
      a.row_stride = 3ll * heads * dim;
      a.head_stride = dim;
      a.rows = rows;
      a.q_heads = heads;
      a.kv_heads = heads;
      a.head_dim = dim;
      a.mask = flash::Mask::full;
      a.out = d_out.as<__nv_bfloat16>(slot * out_bytes);
      flash::attend(a, s);
    });
    record_tc("flash::attend(full)", "S=4096,H=16,D=128", 4.0 * double(heads) * double(rows) * double(rows) * double(dim),
              t, "TC_BF16", ceil.tc_bf16_tf);
  }

  // =========================================================================
  // RANKED MARKDOWN REPORTS
  // =========================================================================
  std::sort(hbm_rows.begin(), hbm_rows.end(),
            [](const HbmRow& a, const HbmRow& b) { return a.pct_copy_sol < b.pct_copy_sol; });
  std::sort(tc_rows.begin(), tc_rows.end(),
            [](const TcRow& a, const TcRow& b) { return a.pct_tc_sol < b.pct_tc_sol; });

  int below_95 = 0;
  std::printf("## Step B1 — HBM-Bound Kernels (Cold-L2 CUDA Graph, Ranked Worst First)\n\n");
  std::printf("| Kernel | Shape | Bytes (MiB) | Slots | Cold Graph (us) | Warm Graph (us) | Eager (us) | Cold GB/s | %% HBM Copy SOL | %% HBM Read SOL | Gate (<95%%) |\n");
  std::printf("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n");
  for (const auto& r : hbm_rows) {
    const bool fail = r.pct_copy_sol < 95.0;
    if (fail) ++below_95;
    std::printf("| `%s` | `%s` | %.1f | %d | %.1f | %.1f | %.1f | **%.1f** | **%.1f%%** | %.1f%% | %s |\n",
                r.name.c_str(), r.shape.c_str(), r.bytes_mib, r.t.n_slots, r.t.cold_us, r.t.warm_us, r.t.eager_us,
                r.cold_gbps, r.pct_copy_sol, r.pct_read_sol, fail ? "BELOW 95%" : "PASS");
  }
  std::printf("\nSummary: **%d / %zu** HBM-bound kernels below 95%% Empirical HBM Copy SOL (%.1f GB/s).\n\n", below_95,
              hbm_rows.size(), ceil.hbm_copy_gbps);

  std::printf("## Step B2 — Compute-Bound Kernels (Cold-L2 CUDA Graph, Ranked Worst First)\n\n");
  std::printf("| Kernel | Shape | Ops (T) | Slots | Cold Graph (us) | Warm Graph (us) | Eager (us) | Cold TFLOP/TOPS | Ref SOL | %% TC SOL |\n");
  std::printf("|---|---|---:|---:|---:|---:|---:|---:|---|---:|\n");
  for (const auto& r : tc_rows) {
    std::printf("| `%s` | `%s` | %.3f | %d | %.1f | %.1f | %.1f | **%.2f** | `%s` (%.1f) | **%.1f%%** |\n",
                r.name.c_str(), r.shape.c_str(), r.ops_t, r.t.n_slots, r.t.cold_us, r.t.warm_us, r.t.eager_us,
                r.cold_tops, r.ref_label.c_str(), r.ref_sol, r.pct_tc_sol);
  }
  std::printf("\n");
  return 0;
}
