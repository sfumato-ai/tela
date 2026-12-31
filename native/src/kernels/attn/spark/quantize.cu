#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/layout.cuh"

#include "core/check.h"
#include "core/math.h"

#include <algorithm>

namespace tela::attn::spark {
namespace {

constexpr int threads = head_dim;
constexpr int gather_warps = 8, gather_threads = gather_warps * 32;
constexpr int k_sample_target = 32;

template <bool is_qkv>
__global__ void __launch_bounds__(gather_threads)
    reduce_kv(const Source src, float* pool_mean, float* v_scale, int rows, int padded,
              const std::int32_t* key_permutation, const std::int32_t* order, int video_tokens) {
  const int h = blockIdx.x, n = blockIdx.y, tid = threadIdx.x;
  const long long kv_stride = src.kv_row_stride > 0 ? src.kv_row_stride : src.row_stride;
  tela::kernels::pdl_wait();
  const int t0 = n * tile, len = min(tile, rows - t0);
  if constexpr (!is_qkv) {
    if (tid >= head_dim) return;
    float sum = 0.f, peak = 0.f;
    for (int i = 0; i < len; ++i) {
      const long long e = map_row(t0 + i, key_permutation, order, rows, video_tokens, h);
      sum += __bfloat162float(src.k[e * kv_stride + h * src.head_stride + tid]);
      peak = fmaxf(peak, fabsf(__bfloat162float(src.v[e * kv_stride + h * src.head_stride + tid])));
    }
    pool_mean[(std::size_t(h) * padded + n) * head_dim + tid] = sum / static_cast<float>(len);
    if (peak > v_scale[h * head_dim + tid])
      atomicMax(reinterpret_cast<unsigned int*>(&v_scale[h * head_dim + tid]), __float_as_uint(peak));
  } else {
    __shared__ __align__(16) __nv_bfloat16 staged_k[tile * head_dim];
    __shared__ float v_peak[4][head_dim];
    const int warp = tid >> 5, lane = tid & 31;
    float top[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = warp; i < tile; i += gather_warps) {
      if (i < len) {
        const int e = map_row(t0 + i, key_permutation, order, rows, video_tokens, h);
        float x[4];
        load_head_row(src.k, src.k_norm, src, e, h, lane, x);
        *reinterpret_cast<uint2*>(staged_k + i * head_dim + 4 * lane) = pack_bf16x4(x);
        float v[4];
        unpack_bf16x4(l2::load_u32x2_cs(src.v + std::size_t(e) * src.row_stride + h * src.head_stride + 4 * lane), v);
#pragma unroll
        for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));
      } else {
        *reinterpret_cast<uint2*>(staged_k + i * head_dim + 4 * lane) = make_uint2(0u, 0u);
      }
    }
    if (warp < 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) v_peak[warp][4 * lane + c] = top[c];
    }
    __syncthreads();
    if (warp >= 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) v_peak[warp - 4][4 * lane + c] = fmaxf(v_peak[warp - 4][4 * lane + c], top[c]);
    }
    __syncthreads();
    if (tid < head_dim) {
      float sum = 0.f;
#pragma unroll 4
      for (int i = 0; i < len; ++i) sum += __bfloat162float(staged_k[i * head_dim + tid]);
      pool_mean[(std::size_t(h) * padded + n) * head_dim + tid] = sum / static_cast<float>(len);
      const float peak = fmaxf(fmaxf(v_peak[0][tid], v_peak[1][tid]), fmaxf(v_peak[2][tid], v_peak[3][tid]));
      if (peak > v_scale[h * head_dim + tid])
        atomicMax(reinterpret_cast<unsigned int*>(&v_scale[h * head_dim + tid]), __float_as_uint(peak));
    }
  }
  tela::kernels::pdl_launch_dependents();
}

template <bool is_qkv>
__global__ void __launch_bounds__(gather_threads)
    quantize_q(const Source src, Buffers b, const std::int32_t* query_permutation, const std::int32_t* order,
               int rows, int queries, int tiles, int padded, int video_tokens) {
  __shared__ __align__(16) __nv_bfloat16 staged[tile * head_dim];
  __shared__ __align__(16) float scratch[head_dim];
  const int h = blockIdx.x, qb = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = qb * tile, len = min(tile, rows - t0);
  for (int t = warp; t < tile; t += gather_warps) {
    if (t < len) {
      const int e = map_row(t0 + t, query_permutation, order, rows, video_tokens, h);
      uint2 packed;
      float x[4] = {0.f, 0.f, 0.f, 0.f};
      if constexpr (is_qkv) {
        if (e < queries) load_head_row(src.q, src.q_norm, src, e, h, lane, x);
        packed = pack_bf16x4(x);
        unpack_bf16x4(packed, x);
      } else {
        if (e < queries) {
          packed = l2::load_u32x2_cs(src.q + std::size_t(e) * src.row_stride + h * src.head_stride + 4 * lane);
          unpack_bf16x4(packed, x);
        } else {
          packed = make_uint2(0u, 0u);
        }
      }
      *reinterpret_cast<uint2*>(staged + t * head_dim + 4 * lane) = packed;
      float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float scale = fmaxf(a / 127.0f, 1e-8f);
      if (lane == 0) b.q_scale[std::size_t(h) * rows + (t0 + t)] = scale;
      const float inv = 1.f / scale;
      l2::store_u32_cs(b.q + (std::size_t(h) * rows + (t0 + t)) * head_dim + permute_dim(4 * lane),
                       pack_clamped_s8x4(x[0], x[1], x[2], x[3], inv));
    } else {
      *reinterpret_cast<uint2*>(staged + t * head_dim + 4 * lane) = make_uint2(0u, 0u);
    }
  }
  __syncthreads();
  store_tile_centroid(staged, scratch, len, tid, h, qb, tiles, padded, b);
  tela::kernels::pdl_launch_dependents();
}

__global__ void reduce_pool_and_anchor(const float* pool_mean, const float* centroid_mean, float* k_mean, float* v_scale,
                                       float* anchor, int tiles, int video_tokens, int padded, int group) {
  tela::kernels::pdl_wait();
  const int h = blockIdx.x, d = threadIdx.x;
  float ksum = 0.f;
  for (int n = 0; n < tiles; ++n) ksum += pool_mean[(std::size_t(h) * padded + n) * head_dim + d];
  k_mean[h * head_dim + d] = ksum / static_cast<float>(tiles);
  v_scale[h * head_dim + d] = fmaxf(v_scale[h * head_dim + d] / 127.0f, 1e-8f);
  reduce_anchor(centroid_mean, anchor, h, d, video_tokens, padded, group);
  tela::kernels::pdl_launch_dependents();
}

__global__ void quantize_pool(const float* pool_mean, const float* k_mean, std::int8_t* pool_k, float* pool_scale, int tiles,
                              int padded) {
  __shared__ float scratch[head_dim];
  tela::kernels::pdl_wait();
  const int n = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const std::size_t o = (std::size_t(h) * padded + n) * head_dim + d;
  const bool is_live = n < tiles;
  const float x = is_live ? (pool_mean[o] - k_mean[h * head_dim + d]) : 0.f;
  const float scale = fmaxf(max_of_block(fabsf(x), scratch) / 127.0f, 1e-12f);
  if (d == 0) pool_scale[std::size_t(h) * padded + n] = is_live ? scale : 0.f;
  pool_k[(std::size_t(h) * padded + n) * head_dim + permute_dim(d)] = is_live ? to_int8(x, 1.f / scale) : std::int8_t(0);
  tela::kernels::pdl_launch_dependents();
}

// Register-accumulated qsum + bank-conflict-free [4][4][32] warp reductions drop SMEM 18.9KiB->4.2KiB.
template <bool is_qkv>
__global__ void __launch_bounds__(gather_threads, 4)
    quantize_q_vpeak_samplek_kernel(const Source src, Buffers b, const std::int32_t* query_permutation,
                                    const std::int32_t* order, int rows, int queries, int tiles, int padded,
                                    int video_tokens, int k_stride) {
  __shared__ float sm_v[4][4][32];
  __shared__ float sm_q[4][4][32];
  __shared__ float warp_max[4];
  __shared__ __align__(16) std::int8_t sm_cbytes[head_dim];
  tela::kernels::pdl_wait();

  const int h = blockIdx.x, qb = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = qb * tile, len = min(tile, rows - t0);
  const bool do_k = (k_stride <= 1) || (qb % k_stride == 0);

  float top[4] = {0.f, 0.f, 0.f, 0.f};
  float qsum[4] = {0.f, 0.f, 0.f, 0.f};
  float ksum[4] = {0.f, 0.f, 0.f, 0.f};
  const std::size_t head_off = std::size_t(h) * src.head_stride + 4 * lane;
  const long long k_stride_row = kv_stride_of(src);
  int t_cur = warp;
  if (t_cur < len) {
    int e_cur = map_row(t0 + t_cur, query_permutation, order, rows, video_tokens, h);
    uint2 q_raw = (e_cur < queries) ? l2::load_u32x2_cs(src.q + std::size_t(e_cur) * src.row_stride + head_off)
                                    : make_uint2(0u, 0u);
    uint2 v_raw = l2::load_u32x2_cs(src.v + std::size_t(t0 + t_cur) * src.row_stride + head_off);
    uint2 k_raw = do_k ? l2::load_u32x2_cs(src.k + std::size_t(e_cur) * k_stride_row + head_off)
                       : make_uint2(0u, 0u);
    for (; t_cur < len; t_cur += gather_warps) {
      const int t_nxt = t_cur + gather_warps;
      int e_nxt = 0;
      uint2 q_nxt = make_uint2(0u, 0u), v_nxt = make_uint2(0u, 0u), k_nxt = make_uint2(0u, 0u);
      if (t_nxt < len) {
        e_nxt = map_row(t0 + t_nxt, query_permutation, order, rows, video_tokens, h);
        q_nxt = (e_nxt < queries) ? l2::load_u32x2_cs(src.q + std::size_t(e_nxt) * src.row_stride + head_off)
                                  : make_uint2(0u, 0u);
        v_nxt = l2::load_u32x2_cs(src.v + std::size_t(t0 + t_nxt) * src.row_stride + head_off);
        if (do_k) k_nxt = l2::load_u32x2_cs(src.k + std::size_t(e_nxt) * k_stride_row + head_off);
      }

      float x[4];
      unpack_bf16x4(q_raw, x);
      if constexpr (is_qkv) {
        if (e_cur < queries && !(src.reuse_tail && e_cur >= src.queries)) {
          apply_norm_rope(x, src.q_norm, src.rope, src.eps, e_cur, lane);
        }
        unpack_bf16x4(pack_bf16x4(x), x);
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) qsum[c] += x[c];

      float a = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float scale = fmaxf(a / 127.0f, 1e-8f);
      if (lane == 0) b.q_scale[std::size_t(h) * rows + (t0 + t_cur)] = scale;
      const float inv = 1.f / scale;
      l2::store_u32_cs(b.q + (std::size_t(h) * rows + (t0 + t_cur)) * head_dim + permute_dim(4 * lane),
                       pack_clamped_s8x4(x[0], x[1], x[2], x[3], inv));

      float v[4];
      unpack_bf16x4(v_raw, v);
#pragma unroll
      for (int c = 0; c < 4; ++c) top[c] = fmaxf(top[c], fabsf(v[c]));

      if (do_k) {
        float kx[4];
        unpack_bf16x4(k_raw, kx);
        if constexpr (is_qkv) {
          if (!(src.reuse_tail && e_cur >= src.queries)) {
            apply_norm_rope(kx, src.k_norm, src.rope, src.eps, e_cur, lane);
          }
          unpack_bf16x4(pack_bf16x4(kx), kx);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) ksum[c] += kx[c];
      }

      e_cur = e_nxt;
      q_raw = q_nxt;
      v_raw = v_nxt;
      k_raw = k_nxt;
    }
  }

  if (warp < 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      sm_v[warp][c][lane] = top[c];
      sm_q[warp][c][lane] = qsum[c];
    }
  }
  __syncthreads();
  if (warp >= 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      sm_v[warp - 4][c][lane] = fmaxf(sm_v[warp - 4][c][lane], top[c]);
      sm_q[warp - 4][c][lane] += qsum[c];
    }
  }
  __syncthreads();
  float mean_v = 0.f;
  if (warp < 4) {
    const int ch = 4 * lane + warp;
    const float peak = fmaxf(fmaxf(sm_v[0][warp][lane], sm_v[1][warp][lane]),
                             fmaxf(sm_v[2][warp][lane], sm_v[3][warp][lane]));
    if (peak > b.v_scale[h * head_dim + ch])
      atomicMax(reinterpret_cast<unsigned int*>(&b.v_scale[h * head_dim + ch]), __float_as_uint(peak));
    mean_v = (sm_q[0][warp][lane] + sm_q[1][warp][lane] + sm_q[2][warp][lane] + sm_q[3][warp][lane]) /
             static_cast<float>(len);
    b.centroid_mean[(std::size_t(h) * padded + qb) * head_dim + ch] = mean_v;
    float m = fabsf(mean_v);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) warp_max[warp] = m;
  }
  __syncthreads();
  const float cscale = fmaxf(fmaxf(fmaxf(warp_max[0], warp_max[1]), fmaxf(warp_max[2], warp_max[3])) / 127.0f, 1e-8f);
  if (warp < 4) sm_cbytes[permute_dim(4 * lane + warp)] = to_int8(mean_v, 1.f / cscale);
  __syncthreads();
  const std::size_t tile_of_head = std::size_t(h) * tiles + qb;
  if (tid < head_dim / 16) {
    const std::uint64_t pol = l2::policy<l2::Evict::first>();
    l2::st16<l2::Evict::first>(b.centroid + tile_of_head * head_dim + tid * 16,
                               reinterpret_cast<const uint4*>(sm_cbytes)[tid], pol);
  }
  if (tid == 0) b.centroid_scale[tile_of_head] = cscale;

  if (do_k) {
    if (warp < 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) sm_v[warp][c][lane] = ksum[c];
    }
    __syncthreads();
    if (warp >= 4) {
#pragma unroll
      for (int c = 0; c < 4; ++c) sm_v[warp - 4][c][lane] += ksum[c];
    }
    __syncthreads();
    if (warp < 4) {
      const float sum = sm_v[0][warp][lane] + sm_v[1][warp][lane] + sm_v[2][warp][lane] + sm_v[3][warp][lane];
      const int slot = (k_stride <= 1) ? qb : (qb / k_stride);
      b.pool_mean[(std::size_t(h) * padded + slot) * head_dim + 4 * lane + warp] = sum / static_cast<float>(len);
    }
  }
  tela::kernels::pdl_launch_dependents();
}

__global__ void reduce_anchor_kmean_vscale(Buffers b, int tiles, int video_tokens, int padded, int n_samples) {
  tela::kernels::pdl_wait();
  const int h = blockIdx.x, d = threadIdx.x;
  float ksum = 0.f;
  for (int s = 0; s < n_samples; ++s) ksum += b.pool_mean[(std::size_t(h) * padded + s) * head_dim + d];
  b.k_mean[h * head_dim + d] = ksum / static_cast<float>(n_samples);
  b.v_scale[h * head_dim + d] = fmaxf(b.v_scale[h * head_dim + d] / 127.0f, 1e-8f);
  reduce_anchor(b.centroid_mean, b.anchor, h, d, video_tokens, padded);
  zero_pool_pad(b, h, d, tiles, padded);
  tela::kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(128)
    compute_q_sink_kernel(const std::int8_t* __restrict__ q, const float* __restrict__ q_scale,
                          const float* __restrict__ k_mean, const float* __restrict__ sinks,
                          float* __restrict__ q_sink, int rows, int active_rows, int group) {
  tela::kernels::pdl_wait();
  const int h = int(blockIdx.y);
  const int kv_h = group > 1 ? (h / group) : h;
  const int warp = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int r = int(blockIdx.x) * 4 + warp;
  if (r >= active_rows) {
    tela::kernels::pdl_launch_dependents();
    return;
  }
  const std::size_t q_off = std::size_t(h) * rows + r;
  const uint32_t qw = *reinterpret_cast<const uint32_t*>(q + q_off * head_dim + permute_dim(4 * lane));
  const float4 km = *reinterpret_cast<const float4*>(k_mean + std::size_t(kv_h) * head_dim + 4 * lane);
  float dot = float(static_cast<std::int8_t>(qw & 0xffu)) * km.x +
              float(static_cast<std::int8_t>((qw >> 8) & 0xffu)) * km.y +
              float(static_cast<std::int8_t>((qw >> 16) & 0xffu)) * km.z +
              float(static_cast<std::int8_t>(qw >> 24)) * km.w;
#pragma unroll
  for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
  if (lane == 0) {
    constexpr float k_log2e = 1.4426950408889634f;
    q_sink[q_off] = sinks[h] * k_log2e - dot * q_scale[q_off] * k_scale_log2;
  }
  tela::kernels::pdl_launch_dependents();
}

}

void quantize(const Source& src, const Dims& dims, const std::int32_t* query_permutation, const std::int32_t* key_permutation,
              const std::int32_t* order, const Buffers& b, cudaStream_t stream) {
  const int kv_heads = dims.eff_kv_heads();
  const int group = dims.heads / kv_heads;
  const int active_end = active_row_limit(dims, order);
  const int active_tiles = div_up(active_end, tile);
  const dim3 kv_tile(kv_heads, dims.tiles);
  const dim3 q_tile(dims.heads, active_tiles);
  CUDA_CHECK(cudaMemsetAsync(b.v_scale, 0, std::size_t(kv_heads) * head_dim * sizeof(float), stream));
  if (src.input == Input::qkv) {
    reduce_kv<true><<<kv_tile, gather_threads, 0, stream>>>(src, b.pool_mean, b.v_scale, dims.rows, dims.padded,
                                                            key_permutation, order, dims.video_tokens);
    CUDA_CHECK(cudaGetLastError());
    quantize_q<true><<<q_tile, gather_threads, 0, stream>>>(src, b, query_permutation, order, dims.rows, dims.queries,
                                                            dims.tiles, dims.padded, dims.video_tokens);
    CUDA_CHECK(cudaGetLastError());
  } else {
    reduce_kv<false><<<kv_tile, threads, 0, stream>>>(src, b.pool_mean, b.v_scale, dims.rows, dims.padded,
                                                      key_permutation, order, dims.video_tokens);
    CUDA_CHECK(cudaGetLastError());
    quantize_q<false><<<q_tile, gather_threads, 0, stream>>>(src, b, query_permutation, order, dims.rows, dims.queries,
                                                             dims.tiles, dims.padded, dims.video_tokens);
    CUDA_CHECK(cudaGetLastError());
  }
  reduce_pool_and_anchor<<<kv_heads, threads, 0, stream>>>(b.pool_mean, b.centroid_mean, b.k_mean, b.v_scale, b.anchor,
                                                           dims.tiles, dims.video_tokens, dims.padded, group);
  CUDA_CHECK(cudaGetLastError());
  quantize_pool<<<dim3(dims.padded, kv_heads), threads, 0, stream>>>(b.pool_mean, b.k_mean, b.pool_k, b.pool_scale,
                                                                     dims.tiles, dims.padded);
  CUDA_CHECK(cudaGetLastError());
}

void compute_q_sink(const Dims& dims, const Buffers& b, const float* sinks, cudaStream_t stream, int active_rows) {
  TELA_CHECK(sinks != nullptr && b.q_sink != nullptr, "spark::compute_q_sink: null pointer");
  const int group = dims.heads / dims.eff_kv_heads();
  const int eff_active = (active_rows > 0 && active_rows < dims.rows) ? active_rows : dims.rows;
  compute_q_sink_kernel<<<dim3(div_up(eff_active, 4), dims.heads), 128, 0, stream>>>(
      b.q, b.q_scale, b.k_mean, sinks, b.q_sink, dims.rows, eff_active, group);
  CUDA_CHECK(cudaGetLastError());
}

void quantize_qkv_fast(const Source& src, const Dims& dims, const std::int32_t* query_permutation,
                       const std::int32_t* order, const Buffers& b, cudaStream_t stream) {
  const int k_stride = dims.tiles > k_sample_target ? std::max(1, dims.tiles / k_sample_target) : 1;
  const int n_samples = (dims.tiles + k_stride - 1) / k_stride;
  if (src.input == Input::qkv) {
    quantize_q_vpeak_samplek_kernel<true><<<dim3(dims.heads, dims.tiles), gather_threads, 0, stream>>>(
        src, b, query_permutation, order, dims.rows, dims.queries, dims.tiles, dims.padded, dims.video_tokens, k_stride);
  } else {
    quantize_q_vpeak_samplek_kernel<false><<<dim3(dims.heads, dims.tiles), gather_threads, 0, stream>>>(
        src, b, query_permutation, order, dims.rows, dims.queries, dims.tiles, dims.padded, dims.video_tokens, k_stride);
  }
  CUDA_CHECK(cudaGetLastError());
  reduce_anchor_kmean_vscale<<<dims.heads, threads, 0, stream>>>(b, dims.tiles, dims.video_tokens, dims.padded, n_samples);
  CUDA_CHECK(cudaGetLastError());
}

}
