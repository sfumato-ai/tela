#include "kernels/attn/rows.cuh"
#include "kernels/attn/phases.h"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace h3::attn {
namespace {

constexpr int warps = 8, rows_per_warp = tile / warps;
constexpr int vt_stride = tile / 4 + 1;  // 17 uint32 words per channel: bank-conflict-free V^T transpose in smem
constexpr int k_sample_target = 31;

__host__ __device__ constexpr bool is_8bit(Path path) { return path != Path::mma_int8_f16; }
std::size_t v_bytes(Path path) { return is_8bit(path) ? 1 : 2; }

__host__ __device__ constexpr float v_max(Path path) { return path == Path::mma_fp8 ? 0.98f : 127.f; }
__device__ __forceinline__ std::uint8_t v_code(Path path, float x) {
  if (path == Path::mma_fp8) return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
  return std::uint8_t(std::int8_t(max(-127, min(127, __float2int_rn(x)))));
}

__device__ __forceinline__ void load_v(const Source& src, int e, int h, int lane, float (&v)[4]) {
  unpack_bf16x4(*reinterpret_cast<const uint2*>(src.v + e * src.row_stride + h * src.head_stride + 4 * lane), v);
}

template <Path path>
__device__ __forceinline__ void transpose_store_v(const __nv_bfloat16* sv, uint32_t* vt, float inv_scale,
                                                  void* v_out, int h, int t, int tiles, int tid) {
  // Bank-conflict-free V^T transpose: pack 4 keys/uint32 into vt[ch * 17 + g], then issue coalesced uint4 stores (avoids 32-way STS.8 conflicts).
  uint32_t vq[tile / 4];
  if (tid < head_dim) {
#pragma unroll
    for (int g = 0; g < tile / 4; ++g) {
      uint32_t word = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float vf = __bfloat162float(sv[(g * 4 + j) * head_dim + tid]);
        const uint32_t q = static_cast<uint32_t>(v_code(path, vf * inv_scale));
        word |= q << (j * 8);
      }
      vq[g] = word;
    }
  }
  __syncthreads();
  if (tid < head_dim) {
#pragma unroll
    for (int g = 0; g < tile / 4; ++g) vt[tid * vt_stride + g] = vq[g];
  }
  __syncthreads();
  unsigned char* v_dst = static_cast<unsigned char*>(v_out) + (std::size_t(h) * tiles + t) * (head_dim * tile);
  const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int ch = rep * 64 + c_sub;
    const uint32_t* p = vt + ch * vt_stride + q4 * 4;
    *reinterpret_cast<uint4*>(v_dst + ch * tile + q4 * 16) = make_uint4(p[0], p[1], p[2], p[3]);
  }
}

__global__ void __launch_bounds__(warps * 32)
    sample_k_int8(const Source src, const std::int32_t* order, int rows, int tiles, int n_samples, DenseOperands ops) {
  const int h = blockIdx.x, s_idx = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t = tiles <= n_samples ? s_idx : (s_idx * (tiles - 1)) / (n_samples - 1);
  __shared__ float part[warps][head_dim];
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < rows_per_warp; ++i) {
    const int r = t * tile + warp * rows_per_warp + i;
    if (r < rows) {
      const int e = order[std::size_t(h) * rows + r];
      float x[4];
      load_head_row(src.k, src.k_norm, src, e, h, lane, x);
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[c] += x[c];
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c) part[warp][4 * lane + c] = acc[c];
  __syncthreads();
  if (threadIdx.x < head_dim) {
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < warps; ++w) sum += part[w][threadIdx.x];
    ops.k_sum[(std::size_t(h) * n_samples + s_idx) * head_dim + threadIdx.x] = sum;
  }
}

__global__ void reduce_tiles_int8(int rows, int tiles, int n_samples, DenseOperands ops) {
  const int h = blockIdx.x, d = threadIdx.x;
  float sum = 0.f;
  int sampled_rows = 0;
  for (int i = 0; i < n_samples; ++i) {
    const int t = tiles <= n_samples ? i : (i * (tiles - 1)) / (n_samples - 1);
    sampled_rows += min(tile, rows - t * tile);
    sum += ops.k_sum[(std::size_t(h) * n_samples + i) * head_dim + d];
  }
  float center = sampled_rows > 0 ? sum / float(sampled_rows) : 0.f;
  if (n_samples >= 3) {
    auto tile_mean = [&](int i) {
      const int t = tiles <= n_samples ? i : (i * (tiles - 1)) / (n_samples - 1);
      const int count = min(tile, rows - t * tile);
      return ops.k_sum[(std::size_t(h) * n_samples + i) * head_dim + d] / float(count);
    };
    __shared__ float s[k_sample_target][head_dim];
    for (int i = 0; i < n_samples; ++i) {
      const float v = tile_mean(i);
      int j = i;
      while (j > 0 && s[j - 1][d] > v) {
        s[j][d] = s[j - 1][d];
        --j;
      }
      s[j][d] = v;
    }
    const float med = s[n_samples / 2][d];
    __shared__ float red[2][4];
    __shared__ int use_med;
    float n0 = 0.f, n1 = 0.f;
    const int warp = d >> 5, lane = d & 31;
    for (int i = 0; i < n_samples; ++i) {
      const float tm = tile_mean(i);
      float sq0 = (tm - center) * (tm - center), sq1 = (tm - med) * (tm - med);
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        sq0 += __shfl_xor_sync(0xffffffffu, sq0, o);
        sq1 += __shfl_xor_sync(0xffffffffu, sq1, o);
      }
      if (lane == 0) red[0][warp] = sq0, red[1][warp] = sq1;
      __syncthreads();
      if (d == 0) {
        n0 += sqrtf(red[0][0] + red[0][1] + red[0][2] + red[0][3]);
        n1 += sqrtf(red[1][0] + red[1][1] + red[1][2] + red[1][3]);
      }
      __syncthreads();
    }
    if (d == 0) use_med = n1 < n0;
    __syncthreads();
    if (use_med) center = med;
  }
  ops.k_mean[h * head_dim + d] = center;
}

// Shared union (16 KB) + peak/inv_u_s (2.5 KB) = 18.9 KB smem -> 5 CTAs/SM (40 warps/SM) with bank-conflict-free uint32 V^T.
__global__ void __launch_bounds__(warps * 32)
    prepare_kv_int8(const Source src, const std::int32_t* order, int rows, int tiles, bool is_centred, DenseOperands ops) {
  __shared__ __align__(16) union {
    __nv_bfloat16 sv[tile * head_dim];
    uint32_t vt[head_dim * vt_stride];
  } smem;
  __shared__ float peak[4][head_dim];
  __shared__ float inv_u_s[head_dim];

  const int h = blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const float4 mean = is_centred ? make_float4(0.f, 0.f, 0.f, 0.f)
                                 : *reinterpret_cast<const float4*>(ops.k_mean + h * head_dim + 4 * lane);

  float top[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < rows_per_warp; ++i) {
    const int key = warp * rows_per_warp + i, r = t * tile + key;
    const int slot = slot_of(key);
    float x[4] = {0.f, 0.f, 0.f, 0.f}, v[4] = {0.f, 0.f, 0.f, 0.f};
    uint2 vraw = make_uint2(0u, 0u);
    if (r < rows) {
      const int e = order[std::size_t(h) * rows + r];
      load_head_row(src.k, src.k_norm, src, e, h, lane, x);
      x[0] -= mean.x, x[1] -= mean.y, x[2] -= mean.z, x[3] -= mean.w;
      vraw = *reinterpret_cast<const uint2*>(src.v + e * src.row_stride + h * src.head_stride + 4 * lane);
      unpack_bf16x4(vraw, v);
    }
    *reinterpret_cast<uint2*>(smem.sv + key * head_dim + 4 * lane) = vraw;
#pragma unroll
    for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));

    rotate(x, lane);
    float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float inv = a > 0.f ? 127.f / a : 0.f, scale = a / 127.f;
    const std::size_t at = (std::size_t(h) * tiles + t) * tile + slot;
    *reinterpret_cast<uint32_t*>(ops.k + at * head_dim + 4 * lane) = pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
    if (lane == 0) ops.k_scale[at] = r < rows ? make_float2(scale, -12582912.f * scale) : make_float2(0.f, -3e38f);
  }

  if (warp < 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) peak[warp][4 * lane + c] = top[c];
  }
  __syncthreads();
  if (warp >= 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) peak[warp - 4][4 * lane + c] = fmaxf(peak[warp - 4][4 * lane + c], top[c]);
  }
  __syncthreads();

  if (tid < head_dim) {
    const float most = fmaxf(fmaxf(peak[0][tid], peak[1][tid]), fmaxf(peak[2][tid], peak[3][tid]));
    ops.v_peak[(std::size_t(h) * tiles + t) * head_dim + tid] = most;
    inv_u_s[tid] = most > 0.f ? 127.f / most : 1.f;
  }
  __syncthreads();

  transpose_store_v<Path::mma_int8>(smem.sv, smem.vt, tid < head_dim ? inv_u_s[tid] : 0.f, ops.v, h, t, tiles, tid);
}

template <Path path>
__global__ void __launch_bounds__(warps * 32, 4)
    sum_k(const Source src, const std::int32_t* order, int rows, int tiles, int h0, int k_stride, DenseOperands ops) {
  const int h = h0 + blockIdx.x, t = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bool do_k = (src.input != Input::centred) && (k_stride <= 1 || (t % k_stride == 0));
  __shared__ float part[warps][head_dim], peak[warps][head_dim];
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, top[4] = {0.f, 0.f, 0.f, 0.f};
  for (int i = 0; i < rows_per_warp; ++i) {
    const int r = t * tile + warp * rows_per_warp + i;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (r < rows) {
      const int e = order[std::size_t(h) * rows + r];
      if (do_k) {
        float x[4];
        load_head_row(src.k, src.k_norm, src, e, h, lane, x);
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[c] += x[c];
      }
      load_v(src, e, h, lane, v);
    }
    if constexpr (path == Path::mma_int8_f16) {
      const __half2 lo = __floats2half2_rn(v[0], v[1]), hi = __floats2half2_rn(v[2], v[3]);
      *reinterpret_cast<uint2*>(static_cast<__half*>(ops.v) + (std::size_t(h) * tiles * tile + r) * head_dim + 4 * lane) =
          make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
    } else {
#pragma unroll
      for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
    }
  }
  if (do_k) {
#pragma unroll
    for (int c = 0; c < 4; ++c) part[warp][4 * lane + c] = acc[c];
  }
  if constexpr (is_8bit(path)) {
#pragma unroll
    for (int c = 0; c < 4; ++c) peak[warp][4 * lane + c] = top[c];
  }
  __syncthreads();
  if (threadIdx.x < head_dim) {
    if (do_k) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < warps; ++w) sum += part[w][threadIdx.x];
      ops.k_sum[(std::size_t(h) * tiles + t) * head_dim + threadIdx.x] = sum;
    }
    if constexpr (is_8bit(path)) {
      float most = 0.f;
#pragma unroll
      for (int w = 0; w < warps; ++w) most = fmaxf(most, peak[w][threadIdx.x]);
      ops.v_peak[(std::size_t(h) * tiles + t) * head_dim + threadIdx.x] = most;
    }
  }
}

template <Path path>
__global__ void reduce_tiles(int rows, int tiles, int h0, int k_stride, bool is_centred, DenseOperands ops) {
  const int h = h0 + blockIdx.x, d = threadIdx.x;
  float sum = 0.f, most = 0.f;
  int sampled_rows = 0;
  if (!is_centred) {
    const int step = k_stride > 1 ? k_stride : 1;
    for (int t = 0; t < tiles; t += step) {
      sum += ops.k_sum[(std::size_t(h) * tiles + t) * head_dim + d];
      sampled_rows += min(tile, rows - t * tile);
    }
  }
  if constexpr (path == Path::mma_fp8) {
    for (int t = 0; t < tiles; ++t) {
      most = fmaxf(most, ops.v_peak[(std::size_t(h) * tiles + t) * head_dim + d]);
    }
  }
  ops.k_mean[h * head_dim + d] = (is_centred || sampled_rows == 0) ? 0.f : sum / float(sampled_rows);
  if constexpr (path == Path::mma_fp8) ops.v_scale[h * head_dim + d] = most > 0.f ? most / v_max(path) : 1.f;
}

template <Path path>
__global__ void __launch_bounds__(warps * 32)
    quantize_k(const Source src, const std::int32_t* order, int rows, int tiles, int h0, DenseOperands ops) {
  const int h = h0 + blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ __align__(16) union {
    __nv_bfloat16 sv[path == Path::mma_fp8 ? tile * head_dim : 8];
    uint32_t vt[path == Path::mma_fp8 ? head_dim * vt_stride : 4];
  } smem;
  const float4 mean = *reinterpret_cast<const float4*>(ops.k_mean + h * head_dim + 4 * lane);

  for (int i = 0; i < rows_per_warp; ++i) {
    const int key = warp * rows_per_warp + i, r = t * tile + key;
    const int slot = is_8bit(path) ? slot_of(key) : key;
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    uint2 vraw = make_uint2(0u, 0u);
    if (r < rows) {
      const int e = order[std::size_t(h) * rows + r];
      load_head_row(src.k, src.k_norm, src, e, h, lane, x);
      x[0] -= mean.x, x[1] -= mean.y, x[2] -= mean.z, x[3] -= mean.w;
      if constexpr (path == Path::mma_fp8) {
        vraw = *reinterpret_cast<const uint2*>(src.v + e * src.row_stride + h * src.head_stride + 4 * lane);
      }
    }
    if constexpr (path == Path::mma_fp8) {
      *reinterpret_cast<uint2*>(smem.sv + key * head_dim + 4 * lane) = vraw;
    }
    rotate(x, lane);
    float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float inv = a > 0.f ? 127.f / a : 0.f, scale = a / 127.f;
    const std::size_t at = (std::size_t(h) * tiles + t) * tile + slot;
    *reinterpret_cast<uint32_t*>(ops.k + at * head_dim + 4 * lane) = pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
    if (lane == 0) ops.k_scale[at] = r < rows ? make_float2(scale, -12582912.f * scale) : make_float2(0.f, -3e38f);
  }
  if constexpr (path == Path::mma_fp8) {
    __syncthreads();
    transpose_store_v<Path::mma_fp8>(smem.sv, smem.vt, tid < head_dim ? 1.f / ops.v_scale[h * head_dim + tid] : 0.f,
                                     ops.v, h, t, tiles, tid);
  }
}

template <Path path>
void prepare(const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops, cudaStream_t stream) {
  const int tiles = div_up(rows, tile);
  if constexpr (path == Path::mma_int8) {
    if (src.input != Input::centred) {
      const int n_samples = std::min(tiles, k_sample_target);
      sample_k_int8<<<dim3(heads, n_samples), warps * 32, 0, stream>>>(src, order, rows, tiles, n_samples, ops);
      CUDA_CHECK(cudaGetLastError());
      reduce_tiles_int8<<<heads, head_dim, 0, stream>>>(rows, tiles, n_samples, ops);
      CUDA_CHECK(cudaGetLastError());
    }
    prepare_kv_int8<<<dim3(heads, tiles), warps * 32, 0, stream>>>(src, order, rows, tiles, src.input == Input::centred, ops);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const int k_stride = (path == Path::mma_fp8 && tiles > k_sample_target) ? std::max(1, tiles / k_sample_target) : 1;
  const dim3 grid(heads, tiles);
  sum_k<path><<<grid, warps * 32, 0, stream>>>(src, order, rows, tiles, 0, k_stride, ops);
  CUDA_CHECK(cudaGetLastError());
  reduce_tiles<path><<<heads, head_dim, 0, stream>>>(rows, tiles, 0, k_stride, src.input == Input::centred, ops);
  CUDA_CHECK(cudaGetLastError());
  quantize_k<path><<<grid, warps * 32, 0, stream>>>(src, order, rows, tiles, 0, ops);
  CUDA_CHECK(cudaGetLastError());
}

}

std::size_t dense_bytes(Path path, int rows, int heads) {
  const std::size_t tiles = div_up(rows, tile), rows_p = tiles * tile, h = heads;
  if (path == Path::mma_fp4) {
    return round_up(h * rows_p * (head_dim / 2), 256) + round_up(h * rows_p * head_dim, 256) +
           round_up(h * rows_p * 8, 256) + round_up(h * tiles * 2 * tile * 4, 256) +
           round_up(h * tiles * head_dim * 4, 256) + round_up(h * tiles * head_dim * 4, 256) +
           round_up(h * head_dim * 4, 256) + round_up(h * tiles * head_dim * 4, 256) +
           round_up(h * head_dim * 4, 256) + round_up(h * tiles * head_dim * 4, 256) +
           round_up(h * head_dim * 4, 256);
  }
  const std::size_t eight = is_8bit(path);
  return round_up(h * rows_p * head_dim, 256) + round_up(h * rows_p * head_dim * v_bytes(path), 256) + round_up(h * rows_p * 8, 256) +
         round_up(h * tiles * head_dim * 4, 256) + round_up(h * head_dim * 4, 256) + eight * (round_up(h * tiles * head_dim * 4, 256) + round_up(h * head_dim * 4, 256));
}

DenseOperands carve_dense(Path path, void* workspace, int rows, int heads) {
  const std::size_t tiles = div_up(rows, tile), rows_p = tiles * tile, h = heads;
  char* at = static_cast<char*>(workspace);
  auto take = [&](std::size_t bytes) {
    char* p = at;
    at += round_up(bytes, 256);
    return p;
  };
  DenseOperands ops;
  if (path == Path::mma_fp4) {
    ops.k = reinterpret_cast<std::int8_t*>(take(h * rows_p * (head_dim / 2)));
    ops.v = take(h * rows_p * head_dim);
    ops.k_scale = reinterpret_cast<float2*>(take(h * rows_p * 8));
    ops.k_sf = reinterpret_cast<std::uint32_t*>(take(h * tiles * 2 * tile * 4));
    ops.v_sf = reinterpret_cast<std::uint32_t*>(take(h * tiles * head_dim * 4));
    ops.k_sum = reinterpret_cast<float*>(take(h * tiles * head_dim * 4));
    ops.k_mean = reinterpret_cast<float*>(take(h * head_dim * 4));
    ops.v_peak = reinterpret_cast<float*>(take(h * tiles * head_dim * 4));
    ops.v_scale = reinterpret_cast<float*>(take(h * head_dim * 4));
    ops.v_sum = reinterpret_cast<float*>(take(h * tiles * head_dim * 4));
    ops.v_mean = reinterpret_cast<float*>(take(h * head_dim * 4));
    return ops;
  }
  ops.k = reinterpret_cast<std::int8_t*>(take(h * rows_p * head_dim));
  ops.v = take(h * rows_p * head_dim * v_bytes(path));
  ops.k_scale = reinterpret_cast<float2*>(take(h * rows_p * 8));
  ops.k_sum = reinterpret_cast<float*>(take(h * tiles * head_dim * 4));
  ops.k_mean = reinterpret_cast<float*>(take(h * head_dim * 4));
  if (is_8bit(path)) {
    ops.v_peak = reinterpret_cast<float*>(take(h * tiles * head_dim * 4));
    ops.v_scale = reinterpret_cast<float*>(take(h * head_dim * 4));
  }
  return ops;
}

void prepare_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                   cudaStream_t stream) {
  switch (path) {
    case Path::mma_int8_f16: return prepare<Path::mma_int8_f16>(src, order, rows, heads, ops, stream);
    case Path::mma_fp8: return prepare<Path::mma_fp8>(src, order, rows, heads, ops, stream);
    case Path::mma_int8: return prepare<Path::mma_int8>(src, order, rows, heads, ops, stream);
    case Path::mma_fp4: return prepare_dense_fp4(fp4_use_full_pv(), src, order, rows, heads, ops, stream);
  }
}

}
