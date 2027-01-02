#include "kernels/attn/attn.h"
#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/rows.cuh"
#include "kernels/attn/phases.h"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/pdl.cuh"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace tela::attn {
namespace {

constexpr int warps = 8, rows_per_warp = tile / warps;
constexpr int k_sample_target = 31;
constexpr int k_fp8_sum_group = 4;

__host__ __device__ constexpr bool is_8bit(Path path) { return path != Path::mma_int8_f16; }
std::size_t v_bytes(Path path) { return is_8bit(path) ? 1 : 2; }

__host__ __device__ constexpr float v_max(Path path) { return path == Path::mma_fp8 ? 0.98f : 127.f; }

__device__ __forceinline__ void load_v(const Source& src, int e, int h, int lane, float (&v)[4]) {
  unpack_bf16x4(*reinterpret_cast<const uint2*>(src.v + e * kv_stride_of(src) + h * src.head_stride + 4 * lane), v);
}

__device__ __forceinline__ void store_k_row_128(std::int8_t* dst, uint32_t w0, int lane) {
  const uint32_t w1 = __shfl_xor_sync(0xffffffffu, w0, 1);
  const uint32_t w2 = __shfl_xor_sync(0xffffffffu, w0, 2);
  const uint32_t w3 = __shfl_xor_sync(0xffffffffu, w1, 2);
  if ((lane & 3) == 0) {
    l2::st16<l2::Evict::none>(dst + 4 * lane, make_uint4(w0, w1, w2, w3), 0ull);
  }
}

__device__ __forceinline__ void store_k_scales_tile(const float2* ks_s, float2* dst, int tid) {
  if (tid < tile / 2) {
    const float4 v = reinterpret_cast<const float4*>(ks_s)[tid];
    l2::st16<l2::Evict::none>(dst + 2 * tid,
                              make_uint4(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z),
                                         __float_as_uint(v.w)),
                              0ull);
  }
}

template <Path path>
__global__ void __launch_bounds__(warps * 32, 4)
    sum_k(const Source src, const std::int32_t* order, int rows, int tiles, int h0, int k_stride, int t_group,
          DenseOperands ops) {
  tela::kernels::pdl_wait();
  const int h = h0 + blockIdx.x;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t_begin = blockIdx.y * t_group;
  const int t_end = min(tiles, t_begin + t_group);
  __shared__ float part[warps][head_dim];
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, top[4] = {0.f, 0.f, 0.f, 0.f};
  bool any_k = false;
  for (int t = t_begin; t < t_end; ++t) {
    const bool do_k = (src.input != Input::centred) && (k_stride <= 1 || (t % k_stride == 0));
    any_k |= do_k;
    for (int i = 0; i < rows_per_warp; ++i) {
      const int r = t * tile + warp * rows_per_warp + i;
      float v[4] = {0.f, 0.f, 0.f, 0.f};
      if (r < rows) {
        const int e = order ? order[std::size_t(h) * rows + r] : r;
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
        *reinterpret_cast<uint2*>(static_cast<__half*>(ops.v) + (std::size_t(h) * tiles * tile + r) * head_dim +
                                  4 * lane) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
      }
    }
  }
  if (any_k) {
#pragma unroll
    for (int c = 0; c < 4; ++c) part[warp][4 * lane + c] = acc[c];
    __syncthreads();
    if (tid < head_dim) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < warps; ++w) sum += part[w][tid];
      ops.k_sum[(std::size_t(h) * gridDim.y + blockIdx.y) * head_dim + tid] = sum;
    }
    if constexpr (is_8bit(path)) __syncthreads();
  }
  if constexpr (is_8bit(path)) {
    if (warp < 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) part[warp][4 * lane + c] = top[c];
    }
    __syncthreads();
    if (warp >= 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) part[warp - 4][4 * lane + c] = fmaxf(part[warp - 4][4 * lane + c], top[c]);
    }
    __syncthreads();
    if (tid < head_dim) {
      const float most = fmaxf(fmaxf(part[0][tid], part[1][tid]), fmaxf(part[2][tid], part[3][tid]));
      const unsigned int bits = __float_as_uint(most);
      if (bits > 0u) atomicMax(reinterpret_cast<unsigned int*>(ops.v_peak + std::size_t(h) * head_dim + tid), bits);
    }
  }
  tela::kernels::pdl_launch_dependents();
}

template <Path path>
__global__ void reduce_tiles(int rows, int tiles, int h0, int k_stride, int t_group, int k_groups, bool is_centred,
                             DenseOperands ops) {
  tela::kernels::pdl_wait();
  const int h = h0 + blockIdx.x, d = threadIdx.x;
  float sum = 0.f;
  int sampled_rows = 0;
  if (!is_centred) {
    const int step = k_stride > 1 ? k_stride : 1;
    if (t_group == 1) {
      for (int t = 0; t < tiles; t += step) {
        sum += ops.k_sum[(std::size_t(h) * k_groups + t) * head_dim + d];
        sampled_rows += min(tile, rows - t * tile);
      }
    } else {
      for (int g = 0; g < k_groups; ++g) {
        const int t0 = g * t_group;
        const int t1 = min(tiles, t0 + t_group);
        int g_rows = 0;
        for (int t = t0; t < t1; ++t) {
          if (step == 1 || (t % step == 0)) g_rows += min(tile, rows - t * tile);
        }
        if (g_rows > 0) {
          sum += ops.k_sum[(std::size_t(h) * k_groups + g) * head_dim + d];
          sampled_rows += g_rows;
        }
      }
    }
  }
  ops.k_mean[h * head_dim + d] = (is_centred || sampled_rows == 0) ? 0.f : sum / float(sampled_rows);
  if constexpr (is_8bit(path)) {
    const float most = ops.v_peak[std::size_t(h) * head_dim + d];
    ops.v_scale[h * head_dim + d] = most > 0.f ? fmaxf(most / v_max(path), 1e-30f) : 1.f;
  }
  tela::kernels::pdl_launch_dependents();
}

template <Path path>
__global__ void __launch_bounds__(warps * 32)
    quantize_k(const Source src, const std::int32_t* order, int rows, int tiles, int h0, DenseOperands ops) {
  tela::kernels::pdl_wait();
  const int h = h0 + blockIdx.x, t = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ __align__(16) union {
    __nv_bfloat16 sv[is_8bit(path) ? tile * head_dim : 8];
    uint32_t vt[is_8bit(path) ? head_dim * k_vt8_stride : 4];
  } smem;
  __shared__ __align__(16) float2 ks_s[tile];
  __shared__ float tile_gain_red[warps];
  const float4 mean = *reinterpret_cast<const float4*>(ops.k_mean + h * head_dim + 4 * lane);

  std::int8_t* k_tile = ops.k + (std::size_t(h) * tiles + t) * (tile * head_dim);
  for (int i = 0; i < rows_per_warp; ++i) {
    const int key = warp * rows_per_warp + i, r = t * tile + key;
    const int slot = is_8bit(path) ? slot_of(key) : key;
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    uint2 vraw = make_uint2(0u, 0u);
    if (r < rows) {
      const int e = order ? order[std::size_t(h) * rows + r] : r;
      load_head_row(src.k, src.k_norm, src, e, h, lane, x);
      x[0] -= mean.x, x[1] -= mean.y, x[2] -= mean.z, x[3] -= mean.w;
      if constexpr (is_8bit(path)) {
        vraw = l2::load_u32x2_cs(src.v + e * kv_stride_of(src) + h * src.head_stride + 4 * lane);
      }
    }
    if constexpr (is_8bit(path)) {
      *reinterpret_cast<uint2*>(smem.sv + key * head_dim + 4 * lane) = vraw;
    }
    rotate(x, lane);
    float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float inv = a > 0.f ? 127.f / a : 0.f, scale = a / 127.f;
    store_k_row_128(k_tile + std::size_t(slot) * head_dim, pack_s8x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv),
                    lane);
    if (lane == 0) ks_s[slot] = r < rows ? make_float2(scale, -12582912.f * scale) : make_float2(0.f, -3e38f);
  }
  __syncthreads();
  store_k_scales_tile(ks_s, ops.k_scale + (std::size_t(h) * tiles + t) * tile, tid);
  if constexpr (is_8bit(path)) {
    const int ch = tid & (head_dim - 1);
    float inv_v = 1.f / ops.v_scale[h * head_dim + ch];
    if constexpr (path == Path::mma_int8) {
      float* vp_tile = ops.v_peak + (std::size_t(h) * tiles + t) * head_dim;
      const float tg = compute_v_tile_gain_256(smem.sv, ops.v_scale + h * head_dim, vp_tile, tile_gain_red, tid,
                                               min(tile, rows - t * tile));
      if (tid == 0) ops.v_tile_scale[std::size_t(h) * tiles + t] = tg;
      if (tg < 0.f) inv_v = 1.f / vp_tile[ch];
    }
    auto* dst = static_cast<unsigned char*>(ops.v) + (std::size_t(h) * tiles + t) * (head_dim * tile);
    transpose_store_bf16_v_tile(smem.sv, smem.vt, inv_v, dst, tid, [](float v0, float v1, float v2, float v3) {
      if constexpr (path == Path::mma_fp8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        return ptx::pack_e4m3(v0, v1, v2, v3);
#else
        return 0u;
#endif
      } else {
        return pack_v_s8x4(v0, v1, v2, v3);
      }
    });
  }
  tela::kernels::pdl_launch_dependents();
}

template <Path path>
void prepare(const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
             cudaStream_t stream) {
  const int tiles = div_up(rows, tile);
  const bool pdl = tela::kernels::device_supports_pdl();
  const int k_stride = (is_8bit(path) && tiles > k_sample_target) ? std::max(1, tiles / k_sample_target) : 1;
  const int t_group = (is_8bit(path) && k_stride >= k_fp8_sum_group) ? k_fp8_sum_group : 1;
  const int sum_groups = div_up(tiles, t_group);
  if constexpr (is_8bit(path)) {
    CUDA_CHECK(cudaMemsetAsync(ops.v_peak, 0, std::size_t(heads) * head_dim * sizeof(float), stream));
  }
  CUDA_CHECK(tela::kernels::pdl_launch(sum_k<path>, dim3(heads, sum_groups), dim3(warps * 32), 0, stream, pdl, src,
                                       order, rows, tiles, 0, k_stride, t_group, ops));
  CUDA_CHECK(tela::kernels::pdl_launch(reduce_tiles<path>, dim3(heads), dim3(head_dim), 0, stream, pdl, rows, tiles, 0,
                                       k_stride, t_group, sum_groups, src.input == Input::centred, ops));
  CUDA_CHECK(tela::kernels::pdl_launch(quantize_k<path>, dim3(heads, tiles), dim3(warps * 32), 0, stream, pdl, src,
                                       order, rows, tiles, 0, ops));
}

DenseOperands layout_dense(Bump& b, Path path, int rows, int heads) {
  const std::size_t tiles = div_up(rows, tile), rows_p = tiles * tile, h = heads;
  DenseOperands ops;
  ops.k = b.alloc<std::int8_t>(h * rows_p * head_dim);
  ops.v = b.alloc<std::byte>(h * rows_p * head_dim * v_bytes(path));
  ops.k_scale = b.alloc<float2>(h * rows_p);
  ops.k_sum = b.alloc<float>(h * tiles * head_dim);
  ops.k_mean = b.alloc<float>(h * head_dim);
  if (is_8bit(path)) {
    ops.v_peak = b.alloc<float>(h * tiles * head_dim);
    ops.v_scale = b.alloc<float>(h * head_dim);
  }
  if (path == Path::mma_int8) {
    ops.v_tile_scale = b.alloc<float>(h * tiles);
  }
  if (path == Path::mma_fp4) {
    ops.k_tile_s2 = b.alloc<float>(h * tiles);
    ops.v_sf = b.alloc<std::uint32_t>(h * tiles * head_dim);
    ops.v_mean = b.alloc<float>(h * head_dim);
  }
  return ops;
}

constexpr int k_prep_warps = 8;
constexpr int k_prep_threads = k_prep_warps * 32;

__global__ void __launch_bounds__(k_prep_threads, 4) norm_rope_qk_kernel(TELA_GRID_CONSTANT QkPrepArgs a) {
  tela::kernels::pdl_wait();
  const int warp = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int row = int(blockIdx.x);
  const int slot = int(blockIdx.y) * k_prep_warps + warp;
  if (slot < 2 * a.heads) {
    const bool is_q = slot < a.heads;
    const int h = is_q ? slot : (slot - a.heads);
    const int limit = is_q ? a.q_rows : a.k_rows;
    if (row < limit) {
      __nv_bfloat16* base = is_q ? a.q : a.k;
      const __nv_bfloat16* norm = is_q ? a.q_norm : a.k_norm;
      const long long row_stride = is_q ? a.q_row_stride : a.k_row_stride;
      __nv_bfloat16* ptr = base + std::int64_t(row) * row_stride + std::int64_t(h) * a.head_stride + 4 * lane;

      float x[4];
      unpack_bf16x4(*reinterpret_cast<const uint2*>(ptr), x);
      apply_norm_rope(x, norm, a.rope, a.eps, row, lane);
      *reinterpret_cast<uint2*>(ptr) = pack_bf16x4(x);
    }
  }
  tela::kernels::pdl_launch_dependents();
}

}

std::size_t dense_bytes(Path path, int rows, int heads) {
  Bump b = Bump::measure();
  layout_dense(b, path, rows, heads);
  return b.bytes();
}

DenseOperands carve_dense(Path path, void* workspace, int rows, int heads) {
  Bump b = Bump::over(workspace, dense_bytes(path, rows, heads));
  return layout_dense(b, path, rows, heads);
}

void prepare_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
                   cudaStream_t stream, bool center_v) {
  switch (path) {
    case Path::mma_int8_f16: return prepare<Path::mma_int8_f16>(src, order, rows, heads, ops, stream);
    case Path::mma_fp8: return prepare<Path::mma_fp8>(src, order, rows, heads, ops, stream);
    case Path::mma_int8: return prepare<Path::mma_int8>(src, order, rows, heads, ops, stream);
    case Path::mma_fp4:
      return prepare_dense_fp4_120a(src, order, rows, heads, ops, k_default_fp4_pv_mode, stream, center_v);
  }
}

void norm_rope_qk(const QkPrepArgs& args, cudaStream_t stream) {
  TELA_CHECK(args.heads > 0, "attn::norm_rope_qk: heads must be positive");
  TELA_CHECK(args.head_dim == head_dim,
             "attn::norm_rope_qk: unsupported head_dim " + std::to_string(args.head_dim));
  TELA_CHECK(args.q_rows >= 0 && args.k_rows >= 0, "attn::norm_rope_qk: row counts must be non-negative");
  TELA_CHECK(std::isfinite(args.eps) && args.eps >= 0.f, "attn::norm_rope_qk: eps must be finite and non-negative");
  const int q_rows = args.q_rows;
  const int k_rows = args.k_rows > 0 ? args.k_rows : args.q_rows;
  if (q_rows == 0 && k_rows == 0) return;
  TELA_CHECK(args.q && args.k && args.q_norm && args.k_norm && args.rope,
             "attn::norm_rope_qk: null q, k, norm, or rope pointer");
  TELA_CHECK(args.head_stride >= 0 && args.q_row_stride >= 0 && args.k_row_stride >= 0,
             "attn::norm_rope_qk: strides must be non-negative");

  QkPrepArgs norm = args;
  norm.k_rows = k_rows;
  if (norm.head_stride == 0) norm.head_stride = head_dim;
  const long long min_row_stride = 1LL * args.heads * norm.head_stride;
  if (norm.q_row_stride == 0) norm.q_row_stride = min_row_stride;
  if (norm.k_row_stride == 0) norm.k_row_stride = min_row_stride;
  TELA_CHECK(norm.head_stride >= head_dim, "attn::norm_rope_qk: head stride smaller than head_dim");
  TELA_CHECK(norm.q_row_stride >= min_row_stride && norm.k_row_stride >= min_row_stride,
             "attn::norm_rope_qk: row stride smaller than heads * head_stride");
  TELA_CHECK((norm.head_stride % 4) == 0 && (norm.q_row_stride % 4) == 0 && (norm.k_row_stride % 4) == 0,
             "attn::norm_rope_qk: strides must be multiples of 4 elements for 8-byte vectorized access");
  TELA_CHECK(tela::kernels::is_aligned8(norm.q) && tela::kernels::is_aligned8(norm.k) &&
                 tela::kernels::is_aligned8(norm.q_norm) && tela::kernels::is_aligned8(norm.k_norm) &&
                 tela::kernels::is_aligned16(norm.rope),
             "attn::norm_rope_qk: q, k, norm must be 8-byte aligned and rope 16-byte aligned");
  if (norm.q_rows > 0 && norm.k_rows > 0) {
    const std::size_t row_elems = std::size_t(norm.heads - 1) * std::size_t(norm.head_stride) + std::size_t(head_dim);
    const std::size_t row_bytes = row_elems * sizeof(__nv_bfloat16);
    const std::size_t q_bytes =
        (std::size_t(norm.q_rows - 1) * std::size_t(norm.q_row_stride) + row_elems) * sizeof(__nv_bfloat16);
    const std::size_t k_bytes =
        (std::size_t(norm.k_rows - 1) * std::size_t(norm.k_row_stride) + row_elems) * sizeof(__nv_bfloat16);
    bool interleaved_disjoint = false;
    if (norm.q_row_stride == norm.k_row_stride) {
      const std::size_t stride_bytes = std::size_t(norm.q_row_stride) * sizeof(__nv_bfloat16);
      const std::uintptr_t qa = reinterpret_cast<std::uintptr_t>(norm.q);
      const std::uintptr_t ka = reinterpret_cast<std::uintptr_t>(norm.k);
      const std::size_t diff = qa >= ka ? (qa - ka) : (ka - qa);
      const std::size_t rem = diff % stride_bytes;
      interleaved_disjoint = rem >= row_bytes && (stride_bytes - rem) >= row_bytes;
    }
    TELA_CHECK(!overlaps(norm.q, q_bytes, norm.k, k_bytes) || interleaved_disjoint,
               "attn::norm_rope_qk: q and k buffers must not overlap");
  }

  const dim3 grid(std::uint32_t(std::max(norm.q_rows, norm.k_rows)),
                  std::uint32_t(div_up(2 * norm.heads, k_prep_warps)));
  CUDA_CHECK(tela::kernels::pdl_launch(norm_rope_qk_kernel, grid, dim3(k_prep_threads), 0, stream,
                                       tela::kernels::device_supports_pdl(), norm));
}

}
