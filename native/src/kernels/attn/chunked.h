#pragma once

#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::attn::chunked {

constexpr std::size_t stats_floats_per_slot(int heads) { return std::size_t(heads) * head_dim * 2; }
constexpr float v_headroom = 1.08f;

std::size_t dense_workspace_bytes(Path path, int rows, int heads);

std::size_t spark_workspace_bytes(int rows, int sparse_rows, int heads);

void extract_reuse_kv_chunk(const __nv_bfloat16* qkv_chunk, const __nv_bfloat16* k_norm, const __nv_bfloat16* rope,
                            float eps, int chunk_r0, int chunk_len, int active_rows, int rows, int heads,
                            __nv_bfloat16* reuse_kv, cudaStream_t stream);

struct DenseCtx {
  Path path = Path::mma_fp8;
  int rows = 0, queries = 0, heads = 0, tiles = 0;
  bool reuse_kv_stats = false;
  bool fp4_full_pv = true;
  DenseOperands ops{};
  const std::int32_t* dense_order = nullptr;
  const std::int32_t* dense_inv = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* rope = nullptr;
  float eps = 0.f;
  __nv_bfloat16* v_bf16_tmp = nullptr;
  float* lagged_k_mean = nullptr;
  float* lagged_v_peak = nullptr;
  float* v_peak_next = nullptr;
};

DenseCtx dense_begin(Path path, int rows, int queries, int heads, bool has_lagged, void* workspace,
                     const std::int32_t* dense_order, const std::int32_t* dense_inv, const __nv_bfloat16* q_norm,
                     const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps, __nv_bfloat16* attn_buf,
                     float* lagged_k_mean, float* lagged_v_peak, float* v_peak_next, cudaStream_t stream);

void dense_consume_chunk(const DenseCtx& ctx, const __nv_bfloat16* qkv_chunk, int chunk_r0, int chunk_len,
                         cudaStream_t stream);

void dense_consume_reuse_tail(const DenseCtx& ctx, const __nv_bfloat16* reuse_kv, cudaStream_t stream);

void dense_finish_and_run(const DenseCtx& ctx, Shape shape, __nv_bfloat16* out, cudaStream_t stream);

struct SparkCtx {
  Path path = Path::mma_fp8;
  bool is_fp8_v = false;
  bool odd_cached = false;
  bool has_lagged = false;
  spark::Dims dims{};
  spark::Buffers b{};
  void* workspace = nullptr;
  const std::int32_t* order = nullptr;
  const std::int32_t* q_samples = nullptr;
  const std::int32_t* sample_slot = nullptr;
  int sample_count = 0;
  std::int32_t* query_perm = nullptr;
  std::int32_t* key_perm = nullptr;
  std::int32_t* inv_q = nullptr;
  std::int32_t* inv_k = nullptr;

  std::int8_t* q_eng = nullptr;
  float* q_scale_eng = nullptr;
  float* k_scale_eng = nullptr;
  __nv_bfloat16* q_samples_bf16 = nullptr;
  std::int8_t* k_eng = nullptr;
  std::int8_t* v_eng = nullptr;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  const __nv_bfloat16* rope = nullptr;
  float eps = 0.f;
  float* lagged_k_mean = nullptr;
  float* lagged_v_peak = nullptr;
  float* v_peak_next = nullptr;
};

SparkCtx spark_begin(Path path, int rows, int queries, int heads, int video_tokens, float topk, bool odd_cached,
                     bool has_lagged, void* workspace, __nv_bfloat16* attn_buf, const std::int32_t* order,
                     const std::int32_t* q_samples, const std::int32_t* sample_slot, int sample_count,
                     std::int32_t* query_perm, std::int32_t* key_perm, const __nv_bfloat16* q_norm,
                     const __nv_bfloat16* k_norm, const __nv_bfloat16* rope, float eps, float* lagged_k_mean,
                     float* lagged_v_peak, float* v_peak_next, cudaStream_t stream);

void spark_consume_chunk(const SparkCtx& ctx, const __nv_bfloat16* qkv_chunk, int chunk_r0, int chunk_len,
                         cudaStream_t stream);

void spark_consume_reuse_tail(const SparkCtx& ctx, const __nv_bfloat16* reuse_kv, cudaStream_t stream);

void spark_even_reblock(const SparkCtx& ctx, cudaStream_t stream);

void spark_finish_and_run(const SparkCtx& ctx, __nv_bfloat16* out, cudaStream_t stream);

}
