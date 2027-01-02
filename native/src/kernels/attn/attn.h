#pragma once

#include "kernels/attn/types.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::attn {

struct Plan {
  Keys keys = Keys::all;
  const std::int32_t* order = nullptr;
  const std::int32_t* inverse = nullptr;
  int sparse_rows = 0;
  float topk = 0, tau = 0;
  const std::int32_t* query_permutation = nullptr;
  const std::int32_t* key_permutation = nullptr;
  std::int32_t* tile_offsets = nullptr;
  std::int32_t* tile_keys = nullptr;
  Rows rows;
};

struct Args {
  const __nv_bfloat16* qkv = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* rope = nullptr;
  float eps = 0;
  int rows = 0, heads = 0;
  Device device;
  Path path;
  void* workspace = nullptr;
  std::size_t workspace_bytes = 0;
  __nv_bfloat16* out = nullptr;
  const __nv_bfloat16* q = nullptr;
  const __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  long long q_row_stride = 0, kv_row_stride = 0;
  int kv_rows = 0;
  int kv_heads = 0;
  const float* sinks = nullptr;
  bool center_v = true;
};

inline constexpr DenseKernel pick_dense_kernel(const Device& device, const Args& args) noexcept {
  if (args.rows <= 0 || args.heads <= 0 || args.kv_rows < 0 || args.kv_heads < 0) return DenseKernel::none;
  const int eff_kv_heads = args.kv_heads > 0 ? args.kv_heads : args.heads;
  if (args.heads % eff_kv_heads != 0) return DenseKernel::none;
  const bool needs_general_dense = (eff_kv_heads != args.heads) || (args.sinks != nullptr);
  switch (args.path) {
    case Path::mma_int8_f16:
      return DenseKernel::int8_f16;
    case Path::mma_int8:
      return DenseKernel::int8;
    case Path::mma_fp8:
      if (device.has_fp8) {
        if (device.has_fp4 && !needs_general_dense) return DenseKernel::fp8_tma_120a;
        return DenseKernel::fp8;
      }
      return DenseKernel::none;
    case Path::mma_fp4:
      return device.has_fp4 ? DenseKernel::fp4_120a : DenseKernel::none;
  }
  return DenseKernel::none;
}

inline constexpr SparkKernel pick_spark_kernel(const Device& device, const Args& args) noexcept {
  if (args.rows <= 0 || args.heads <= 0 || args.kv_rows < 0 || args.kv_heads < 0) return SparkKernel::none;
  const int eff_kv_rows = args.kv_rows > 0 ? args.kv_rows : args.rows;
  if (eff_kv_rows != args.rows) return SparkKernel::none;
  const int eff_kv_heads = args.kv_heads > 0 ? args.kv_heads : args.heads;
  if (args.heads % eff_kv_heads != 0) return SparkKernel::none;
  switch (args.path) {
    case Path::mma_int8:
      return SparkKernel::int8;
    case Path::mma_fp8:
      return device.has_fp8 ? SparkKernel::fp8 : SparkKernel::none;
    case Path::mma_fp4:
      return device.has_fp4 ? SparkKernel::fp4_120a : SparkKernel::none;
    case Path::mma_int8_f16:
      return SparkKernel::none;
  }
  return SparkKernel::none;
}

std::size_t workspace_bytes(Path path, int rows, int heads, int kv_rows = 0, int kv_heads = 0);

void attend(const Args& args, const Plan& plan, cudaStream_t stream);

struct QkPrepArgs {
  __nv_bfloat16* q = nullptr;
  __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* rope = nullptr;
  long long q_row_stride = 0;
  long long k_row_stride = 0;
  long long head_stride = 0;
  float eps = 0.f;
  int q_rows = 0;
  int k_rows = 0;
  int heads = 0;
  int head_dim = 128;
};

void norm_rope_qk(const QkPrepArgs& args, cudaStream_t stream);

}
