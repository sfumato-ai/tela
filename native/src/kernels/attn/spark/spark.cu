#include "core/check.h"
#include "core/math.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/spark/buffers.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace tela::attn {
namespace {

using spark::Buffers;
using spark::Dims;

Dims dims_of(int rows, int heads, int kv_heads = 0) {
  const int eff_kv = kv_heads > 0 ? kv_heads : heads;
  Dims dims;
  dims.rows = rows, dims.queries = rows, dims.heads = heads, dims.kv_heads = eff_kv;
  dims.tiles = div_up(rows, tile);
  dims.padded = round_up(dims.tiles, 64);
  dims.words = div_up(dims.tiles, 32);
  return dims;
}

int count_topk(float topk, int video_tiles) {
  if (video_tiles <= 0) return 0;
  if (topk >= 1.f) return video_tiles;
  return std::max(0, std::min(video_tiles - 1, std::max(1, int(std::nearbyint(double(topk) * video_tiles)))));
}

Dims validate(const Source& src, const SparkArgs& a) {
  if (src.input == Input::centred) throw std::runtime_error("run_spark: Input::centred is not supported");
  if (src.input == Input::qkv && (!src.q_norm || !src.k_norm || !src.rope))
    throw std::runtime_error("run_spark: Input::qkv requires q_norm, k_norm, and rope");
  if (a.rows < 1 || a.heads < 1 || a.heads > 65535) throw std::runtime_error("run_spark: rows and heads must be positive");
  if (a.kv_heads < 0 || a.kv_heads > a.heads) throw std::runtime_error("run_spark: kv_heads outside [0, heads]");
  const int eff_kv = a.kv_heads > 0 ? a.kv_heads : a.heads;
  if (a.heads % eff_kv != 0) throw std::runtime_error("run_spark: heads must be divisible by kv_heads");
  if (eff_kv != a.heads && src.input == Input::qkv)
    throw std::runtime_error("run_spark: GQA requires separate q/k/v (Input::normed)");
  if (src.queries < 1 || src.queries > a.rows) throw std::runtime_error("run_spark: queries outside [1, rows]");
  if (div_up(a.rows, tile) > k_spark_max_tiles) throw std::runtime_error("run_spark: more rows than 16-bit key tile ids reach");
  if (a.video_tokens < 1 || a.video_tokens > a.rows) throw std::runtime_error("run_spark: video_tokens outside [1, rows]");
  if (!(a.topk > 0.f && a.topk <= 1.f)) throw std::runtime_error("run_spark: topk must be in (0, 1]");
  if (!a.query_permutation || !a.key_permutation) throw std::runtime_error("run_spark: the reblock permutations are required");
  Dims dims = dims_of(a.rows, a.heads, eff_kv);
  dims.queries = src.queries;
  dims.video_tokens = a.video_tokens;
  dims.sink_first = a.video_tokens / tile;
  dims.topk = count_topk(a.topk, dims.sink_first);
  if (dims.topk == 0) throw std::runtime_error("run_spark: fewer than two video tiles leave nothing to route");
  return dims;
}

}

namespace spark {

Dims make_dims(int rows, int queries, int heads, int video_tokens, float topk, int kv_heads) {
  const int eff_kv = kv_heads > 0 ? kv_heads : heads;
  TELA_CHECK(heads > 0 && eff_kv > 0 && (heads % eff_kv == 0), "spark::make_dims: heads must be divisible by kv_heads");
  Dims dims = dims_of(rows, heads, eff_kv);
  dims.queries = queries;
  dims.video_tokens = video_tokens;
  dims.sink_first = video_tokens / tile;
  dims.topk = count_topk(topk, dims.sink_first);
  return dims;
}

Buffers carve(void* workspace, const Dims& dims) {
  const std::size_t rows = dims.rows, heads = dims.heads, kv_heads = dims.eff_kv_heads();
  const std::size_t tiles = dims.tiles, padded = dims.padded, words = dims.words;
  const std::size_t rows_p = tiles * tile;
  std::size_t used = 0;
  auto take = [&](std::size_t bytes) {
    char* p = reinterpret_cast<char*>(reinterpret_cast<std::uintptr_t>(workspace) + used);
    used += round_up(bytes, 256);
    return p;
  };
  Buffers b;
  b.q = reinterpret_cast<std::int8_t*>(take(rows * heads * head_dim));
  b.q_scale = reinterpret_cast<float*>(take(rows * heads * 4));
  b.q_sink = reinterpret_cast<float*>(take(rows * heads * 4));
  b.k = reinterpret_cast<std::int8_t*>(take(kv_heads * rows_p * head_dim));
  b.k_scale = reinterpret_cast<float2*>(take(kv_heads * rows_p * 8));
  b.v_scale = reinterpret_cast<float*>(take(kv_heads * head_dim * 4));
  const std::size_t split_begin = used;
  b.pool_mean = reinterpret_cast<float*>(take(kv_heads * padded * head_dim * 4));
  b.k_mean = reinterpret_cast<float*>(take(kv_heads * head_dim * 4));
  b.pool_k = reinterpret_cast<std::int8_t*>(take(kv_heads * padded * head_dim));
  b.pool_scale = reinterpret_cast<float*>(take(kv_heads * padded * 4));
  b.centroid = reinterpret_cast<std::int8_t*>(take(heads * tiles * head_dim));
  b.centroid_scale = reinterpret_cast<float*>(take(heads * tiles * 4));
  b.centroid_mean = reinterpret_cast<float*>(take(heads * padded * head_dim * 4));
  b.anchor = reinterpret_cast<float*>(take(kv_heads * head_dim * 4));
  b.split_scratch = reinterpret_cast<std::byte*>(b.pool_mean);
  b.split_scratch_bytes = used - split_begin;
  b.summary_k = reinterpret_cast<std::int8_t*>(take(kv_heads * padded * head_dim));
  b.summary_scale = reinterpret_cast<float2*>(take(kv_heads * padded * 8));
  b.summary_v = reinterpret_cast<std::int8_t*>(take(kv_heads * head_dim * padded));
  b.keys = reinterpret_cast<std::uint16_t*>(take(heads * tiles * tiles * 2));
  b.key_count = reinterpret_cast<std::int32_t*>(take(heads * tiles * 4));
  b.unrouted = reinterpret_cast<std::uint32_t*>(take(heads * tiles * words * 4));
  b.v_t = reinterpret_cast<std::int8_t*>(take(kv_heads * head_dim * rows_p));
  b.bytes = used;
  return b;
}

void run_spark_ordered(const Source& src, const SparkArgs& a, const std::int32_t* order, void* workspace,
                       __nv_bfloat16* out, Path path, cudaStream_t stream, const float* anchor_override,
                       int schedule_heads) {
  const Dims dims = validate(src, a);
  const Device dev{.has_fp8 = ptx::device_has_fp8(), .has_fp4 = tela::kernels::device_has_fp4()};
  Args probe{};
  probe.rows = dims.rows;
  probe.heads = dims.heads;
  probe.kv_rows = dims.rows;
  probe.kv_heads = dims.eff_kv_heads();
  probe.path = path;
  probe.sinks = a.sinks;
  const SparkKernel kernel = pick_spark_kernel(dev, probe);

  const Buffers b = carve(workspace, dims);
  Buffers qb = b;
  if (a.q_out != nullptr) {
    TELA_CHECK(a.q_scale_out != nullptr && a.q_sink_out != nullptr,
               "run_spark: external Q buffer requires q_scale_out and q_sink_out");
    qb.q = a.q_out;
    qb.q_scale = a.q_scale_out;
    qb.q_sink = a.q_sink_out;
  }
  bool is_fp8_v = false;
  switch (kernel) {
    case SparkKernel::none:
      throw std::runtime_error("run_spark: unsupported path/GQA/sinks combination on this device");
    case SparkKernel::fp4_120a:
      run_spark_fp4_120a(src, dims, a.query_permutation, a.key_permutation, order, b, out, k_default_fp4_pv_mode, stream);
      return;
    case SparkKernel::fp8:
      is_fp8_v = true;
      break;
    case SparkKernel::int8:
      is_fp8_v = false;
      break;
  }

  if (src.input == Input::qkv) {
    CUDA_CHECK(cudaMemsetAsync(b.v_scale, 0, std::size_t(dims.eff_kv_heads()) * head_dim * sizeof(float), stream));
    quantize_qkv_fast(src, dims, a.query_permutation, order, b, stream);
    quantize_and_summarize_kv(src, dims, a.key_permutation, order, b, stream, is_fp8_v, true);
  } else {
    quantize(src, dims, a.query_permutation, a.key_permutation, order, qb, stream);
    if (anchor_override != nullptr) {
      CUDA_CHECK(cudaMemcpyAsync(qb.anchor, anchor_override,
                                 std::size_t(dims.eff_kv_heads()) * head_dim * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    }
    quantize_and_summarize_kv(src, dims, a.key_permutation, order, qb, stream, is_fp8_v, false);
  }
  if (a.sinks != nullptr) compute_q_sink(dims, qb, a.sinks, stream);
  if (a.include_sparse) route(dims, qb, stream);
  run_exact_partitioned(dims, a.query_permutation, order, qb, out, path, stream, is_fp8_v, a.out_heads,
                        a.sinks != nullptr, schedule_heads, a.include_dense, a.include_sparse, a.out_row_offset,
                        false);
}

void run_spark_ordered(const Source& src, const SparkArgs& a, const std::int32_t* order, void* workspace,
                       __nv_bfloat16* out, Path path, cudaStream_t stream) {
  run_spark_ordered(src, a, order, workspace, out, path, stream, nullptr, 0);
}

void run_spark_ordered(const Source& src, const SparkArgs& a, const std::int32_t* order, void* workspace, __nv_bfloat16* out,
                       cudaStream_t stream) {
  const Path path = ptx::device_has_fp8() ? Path::mma_fp8 : Path::mma_int8;
  run_spark_ordered(src, a, order, workspace, out, path, stream);
}

void attend(const Source& src, const SparkArgs& a, void* workspace, __nv_bfloat16* out, cudaStream_t stream) {
  run_spark_ordered(src, a, nullptr, workspace, out, stream);
}

void run_spark_dense_from_group(const SparkArgs& a, const std::int32_t* order, void* group_workspace,
                                __nv_bfloat16* out, Path path, cudaStream_t stream, int group_heads,
                                int schedule_heads, int out_row_offset) {
  TELA_CHECK(a.rows > 0 && a.heads > 0 && group_heads > 0 && a.kv_heads > 0 && (a.heads % a.kv_heads) == 0,
             "run_spark_dense_from_group: invalid dims");
  TELA_CHECK(group_workspace != nullptr && out != nullptr && a.query_permutation != nullptr,
             "run_spark_dense_from_group: null buffer");
  TELA_CHECK(a.q_out != nullptr && a.q_scale_out != nullptr && a.q_sink_out != nullptr,
             "run_spark_dense_from_group: missing quantized Q buffers");
  Dims dims = dims_of(a.rows, a.heads, a.kv_heads);
  dims.queries = a.rows;
  dims.video_tokens = a.video_tokens;
  dims.sink_first = a.video_tokens / tile;
  dims.topk = count_topk(a.topk, dims.sink_first);
  Dims gdims = dims_of(a.rows, group_heads, a.kv_heads);
  gdims.queries = a.rows;
  gdims.video_tokens = a.video_tokens;
  gdims.sink_first = dims.sink_first;
  gdims.topk = dims.topk;
  Buffers bg = carve(group_workspace, gdims);
  Buffers bd = bg;
  bd.q = a.q_out;
  bd.q_scale = a.q_scale_out;
  bd.q_sink = a.q_sink_out;
  bd.split_scratch = nullptr;
  bd.split_scratch_bytes = 0;
  const Device dev{.has_fp8 = ptx::device_has_fp8(), .has_fp4 = tela::kernels::device_has_fp4()};
  Args probe{};
  probe.rows = dims.rows;
  probe.heads = dims.heads;
  probe.kv_rows = dims.rows;
  probe.kv_heads = dims.eff_kv_heads();
  probe.path = path;
  probe.sinks = a.sinks;
  const SparkKernel kernel = pick_spark_kernel(dev, probe);
  TELA_CHECK(kernel == SparkKernel::fp8 || kernel == SparkKernel::int8,
             "run_spark_dense_from_group: unsupported Spark kernel");
  const bool is_fp8_v = (kernel == SparkKernel::fp8);
  run_exact_dense_scheduled(dims, a.query_permutation, order, bd, out, path, stream, is_fp8_v, a.heads,
                            a.sinks != nullptr, schedule_heads, out_row_offset);
}

namespace {

__global__ void __launch_bounds__(256)
mesh_anchor_centroids_kernel(const __nv_bfloat16* __restrict__ q_rows, float* __restrict__ partial, int local_rows,
                             int q_heads, int head_dim, int owner_heads) {
  __shared__ float scratch[128];
  const int tile = int(blockIdx.x);
  const int h = int(blockIdx.y);
  const int tid = int(threadIdx.x);
  const int ch = tid & 127;
  const int half = tid >> 7;
  const int len = min(64, local_rows - tile * 64);
  if (len <= 0) return;
  const int q_stride = q_heads * head_dim;
  const int t_beg = half ? 32 : 0;
  const int t_end = half ? len : min(32, len);
  float c = 0.0f;
  for (int t = t_beg; t < t_end; ++t) {
    c += __bfloat162float(q_rows[std::size_t(tile * 64 + t) * std::size_t(q_stride) +
                                 std::size_t(h) * std::size_t(head_dim) + std::size_t(ch)]);
  }
  if (half) scratch[ch] = c;
  __syncthreads();
  if (!half) {
    c = (c + scratch[ch]) / static_cast<float>(len);
    const int local_tiles = (local_rows + 63) / 64;
    const int owner = h / owner_heads;
    const int head_in_owner = h - owner * owner_heads;
    const std::size_t out_idx =
        ((std::size_t(owner) * std::size_t(local_tiles) + std::size_t(tile)) * std::size_t(owner_heads) +
         std::size_t(head_in_owner)) *
            std::size_t(head_dim) +
        std::size_t(ch);
    partial[out_idx] = c;
  }
}

__global__ void mesh_anchor_reduce_kernel(const float* __restrict__ exchange, float* __restrict__ anchor,
                                          int total_rows, int ranks, int owner_heads, int head_dim, int video_tokens,
                                          int max_local_tiles) {
  const int kv_h = int(blockIdx.x);
  const int d = int(blockIdx.y) * 32 + int(threadIdx.x);
  if (d >= head_dim) return;
  const int chunks = (total_rows + 4095) / 4096;
  const int vtiles = (video_tokens + 63) / 64;
  const int group_heads = owner_heads / int(gridDim.x);
  const int base_head = kv_h * group_heads;
  float qsum = 0.0f;
  for (int gi = 0; gi < group_heads; ++gi) {
    const int g = base_head + gi;
    int cursor = 0;
    for (int peer = 0; peer < ranks; ++peer) {
      int cnt = 0;
      if (chunks >= ranks) {
        const int base = chunks / ranks;
        const int rem = chunks % ranks;
        const int cc = base + (peer < rem ? 1 : 0);
        cnt = min(cc * 4096, total_rows - cursor);
      } else {
        const int base = total_rows / ranks;
        const int rem = total_rows % ranks;
        cnt = base + (peer < rem ? 1 : 0);
      }
      const int peer_start = cursor;
      cursor += cnt;
      const int peer_tiles = (cnt + 63) / 64;
      const int tile0 = peer_start / 64;
      for (int t = 0; t < peer_tiles; ++t) {
        const int global_tile = tile0 + t;
        if (global_tile >= vtiles) break;
        const int len = min(64, video_tokens - global_tile * 64);
        const float v = exchange[((std::size_t(peer) * std::size_t(max_local_tiles) + std::size_t(t)) *
                                      std::size_t(owner_heads) +
                                  std::size_t(g)) *
                                     std::size_t(head_dim) +
                                 std::size_t(d)];
        qsum = fmaf(v, static_cast<float>(len), qsum);
      }
    }
  }
  anchor[std::size_t(kv_h) * std::size_t(head_dim) + std::size_t(d)] =
      qsum / static_cast<float>(static_cast<std::size_t>(video_tokens) * static_cast<std::size_t>(group_heads));
}

}  // namespace

void mesh_anchor_centroids_bf16(const __nv_bfloat16* q_rows, float* partial, int local_rows, int q_heads, int head_dim,
                                int owner_heads, cudaStream_t stream) {
  if (local_rows == 0) return;
  TELA_CHECK(q_rows != nullptr && partial != nullptr, "spark::mesh_anchor_centroids_bf16: null pointer");
  TELA_CHECK(local_rows > 0 && q_heads > 0 && head_dim == 128 && owner_heads > 0 && (q_heads % owner_heads) == 0,
             "spark::mesh_anchor_centroids_bf16: invalid dims");
  const int local_tiles = (local_rows + 63) / 64;
  mesh_anchor_centroids_kernel<<<dim3(local_tiles, q_heads), 256, 0, stream>>>(q_rows, partial, local_rows, q_heads,
                                                                               head_dim, owner_heads);
  CUDA_CHECK(cudaGetLastError());
}

void mesh_anchor_reduce_f32(const float* exchange, float* anchor, int total_rows, int ranks, int owner_heads,
                            int kv_heads, int head_dim, int video_tokens, int max_local_tiles, cudaStream_t stream) {
  TELA_CHECK(exchange != nullptr && anchor != nullptr, "spark::mesh_anchor_reduce_f32: null pointer");
  TELA_CHECK(total_rows > 0 && ranks > 0 && owner_heads > 0 && kv_heads > 0 && head_dim > 0 && video_tokens > 0 &&
                 max_local_tiles > 0 && (owner_heads % kv_heads) == 0,
             "spark::mesh_anchor_reduce_f32: invalid dims");
  mesh_anchor_reduce_kernel<<<dim3(kv_heads, (head_dim + 31) / 32), 32, 0, stream>>>(
      exchange, anchor, total_rows, ranks, owner_heads, head_dim, video_tokens, max_local_tiles);
  CUDA_CHECK(cudaGetLastError());
}

}

std::size_t spark_bytes(int rows, int heads, int kv_heads) { return spark::carve(nullptr, dims_of(rows, heads, kv_heads)).bytes; }

}
