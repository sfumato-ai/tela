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
  bool include_dense = true;
  bool include_sparse = true;
  std::int8_t* q_out = nullptr;
  float* q_scale_out = nullptr;
  float* q_sink_out = nullptr;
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
      if (device.has_fp4) {
        if (!needs_general_dense) return DenseKernel::fp4_120a;
        if (device.has_fp8) return DenseKernel::fp8;
        return DenseKernel::int8;
      }
      return DenseKernel::none;
  }
  return DenseKernel::none;
}

inline constexpr SparkKernel pick_spark_kernel(const Device& device, const Args& args) noexcept {
  if (args.rows <= 0 || args.heads <= 0 || args.kv_rows < 0 || args.kv_heads < 0) return SparkKernel::none;
  const int eff_kv_rows = args.kv_rows > 0 ? args.kv_rows : args.rows;
  if (eff_kv_rows != args.rows) return SparkKernel::none;
  const int eff_kv_heads = args.kv_heads > 0 ? args.kv_heads : args.heads;
  if (args.heads % eff_kv_heads != 0) return SparkKernel::none;
  const bool needs_general = (eff_kv_heads != args.heads) || (args.sinks != nullptr);
  switch (args.path) {
    case Path::mma_int8:
      return SparkKernel::int8;
    case Path::mma_fp8:
      return device.has_fp8 ? SparkKernel::fp8 : SparkKernel::none;
    case Path::mma_fp4:
      return (device.has_fp4 && !needs_general) ? SparkKernel::fp4_120a : SparkKernel::none;
    case Path::mma_int8_f16:
      return SparkKernel::none;
  }
  return SparkKernel::none;
}

std::size_t workspace_bytes(Path path, int rows, int heads, int kv_rows = 0, int kv_heads = 0);

void attend(const Args& args, const Plan& plan, cudaStream_t stream);
void attend_with_anchor(const Args& args, const Plan& plan, const float* anchor_override, cudaStream_t stream);
void attend_grouped(const Args& args, const Plan& plan, const float* anchor_override, int schedule_heads,
                    cudaStream_t stream);

namespace spark {
void mesh_anchor_centroids_bf16(const __nv_bfloat16* q_rows, float* partial, int local_rows, int q_heads, int head_dim,
                                int owner_heads, cudaStream_t stream);
void mesh_anchor_reduce_f32(const float* exchange, float* anchor, int total_rows, int ranks, int owner_heads,
                            int kv_heads, int head_dim, int video_tokens, int max_local_tiles, cudaStream_t stream);
}  // namespace spark

}
