#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/spark/buffers.h"
#include "kernels/attn/spark/layout.cuh"

#include "core/check.h"

namespace h3::attn::spark {
namespace {

constexpr int warps = 8, threads = warps * 32;
constexpr int vt_stride = tile / 4 + 1;         // 17 uint32 words per channel: bank-conflict-free transpose in smem

__device__ __forceinline__ std::int8_t s8_to_e4m3(std::int8_t q) {
#if __CUDA_ARCH__ >= 890
  constexpr float s = fp8_v_max / 127.0f;
  return static_cast<std::int8_t>(ptx::pack_e4m3(float(q) * s, 0.f, 0.f, 0.f) & 0xffu);
#else
  (void)q;
  __trap();
  return 0;
#endif
}

template <bool is_qkv, bool is_fp8_v, bool fuse_pool>
__global__ void __launch_bounds__(threads)
    quantize_summarize_kv_kernel(const Source src, Buffers b, const std::int32_t* key_permutation,
                                 const std::int32_t* order, int rows, int tiles, int padded, int video_tokens, int h0) {
  __shared__ __align__(16) union {
    __nv_bfloat16 bf16[tile * head_dim];
    uint32_t vt[head_dim * vt_stride];
  } smem;
  __shared__ float scores[tile];
  __shared__ int e_row[tile];
  __shared__ float k_mean_s[head_dim];
  __shared__ float anchor_s[head_dim];
  __shared__ float reduce[head_dim];
  __shared__ float smax, sden, slm;

  const int kb = blockIdx.x, h = h0 + blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int t0 = kb * tile, len = min(tile, rows - t0);

  float km_d = 0.f, a_d = 0.f, inv_vs_d = 0.f;
  if (tid < head_dim) {
    km_d = b.k_mean[h * head_dim + tid];
    a_d = b.anchor[h * head_dim + tid];
    inv_vs_d = 1.f / b.v_scale[h * head_dim + tid];
    k_mean_s[tid] = km_d;
    anchor_s[tid] = a_d;
  }
  __syncthreads();

  const std::size_t k_first = std::size_t(h) * tiles * tile + std::size_t(kb) * tile;
  for (int p = warp; p < tile; p += warps) {
    const int s = key_of(p);
    if (s < len) {
      const int e = map_row(t0 + s, key_permutation, order, rows, video_tokens, h);
      if (lane == 0) e_row[s] = e;
      uint2 packed;
      float x[4];
      if constexpr (is_qkv) {
        load_head_row(src.k, src.k_norm, src, e, h, lane, x);
        packed = pack_bf16x4(x);
        unpack_bf16x4(packed, x);
      } else {
        packed = *reinterpret_cast<const uint2*>(src.k + std::size_t(e) * src.row_stride + h * src.head_stride + 4 * lane);
        unpack_bf16x4(packed, x);
      }
      *reinterpret_cast<uint2*>(smem.bf16 + s * head_dim + 4 * lane) = packed;
      float diff[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) diff[c] = x[c] - k_mean_s[4 * lane + c];
      float a = fmaxf(fmaxf(fabsf(diff[0]), fabsf(diff[1])), fmaxf(fabsf(diff[2]), fabsf(diff[3])));
#pragma unroll
      for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
      const float scale = fmaxf(a / 127.0f, 1e-8f);
      if (lane == 0) b.k_scale[k_first + p] = make_float2(scale, 0.f);
      const float inv = 1.f / scale;
      *reinterpret_cast<uint32_t*>(b.k + (k_first + p) * head_dim + permute_dim(4 * lane)) =
          pack_clamped_s8x4(diff[0], diff[1], diff[2], diff[3], inv);
    } else {
      if (lane == 0) b.k_scale[k_first + p] = make_float2(0.f, neg);
      *reinterpret_cast<uint32_t*>(b.k + (k_first + p) * head_dim + permute_dim(4 * lane)) = 0u;
    }
  }
  __syncthreads();

  for (int i = warp; i < len; i += warps) {
    float dot = 0.f;
    const __nv_bfloat16* row = smem.bf16 + i * head_dim;
#pragma unroll
    for (int c = lane; c < head_dim; c += 32) dot = fmaf(__bfloat162float(row[c]), anchor_s[c], dot);
#pragma unroll
    for (int off = 16; off; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    if (lane == 0) scores[i] = dot * scale_log2;
  }
  __syncthreads();
  if (tid < 32) {
    float m = tid < len ? scores[tid] : neg;
    if (tid + 32 < len) m = fmaxf(m, scores[tid + 32]);
#pragma unroll
    for (int off = 16; off; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    if (tid == 0) smax = m;
  }
  __syncthreads();
  if (tid < len) scores[tid] = exp2f(scores[tid] - smax);
  __syncthreads();
  if (tid == 0) {
    float den = 0.f;
#pragma unroll 4
    for (int i = 0; i < len; ++i) den += scores[i];
    sden = den;
  }
  __syncthreads();

  float sk = 0.f, pm_acc = 0.f;
  __nv_bfloat16 sk_bf = __float2bfloat16(0.f);
  if (tid < head_dim) {
#pragma unroll 4
    for (int i = 0; i < len; ++i) {
      const float kf = __bfloat162float(smem.bf16[i * head_dim + tid]);
      sk = fmaf(scores[i], kf, sk);
      if constexpr (fuse_pool) pm_acc += kf;
    }
    sk /= sden;
    sk_bf = __float2bfloat16(sk);
    reduce[tid] = a_d * sk;
  }
  __syncthreads();
  for (int width = head_dim / 2; width; width >>= 1) {
    if (tid < width) reduce[tid] += reduce[tid + width];
    __syncthreads();
  }
  if (tid == 0) slm = smax + log2f(sden) - reduce[0] * scale_log2;
  __syncthreads();

  if constexpr (fuse_pool) {

    float px = 0.f;
    if (tid < head_dim) {
      px = pm_acc / static_cast<float>(len) - km_d;
      reduce[tid] = fabsf(px);
    }
    __syncthreads();
    for (int width = head_dim / 2; width; width >>= 1) {
      if (tid < width) reduce[tid] = fmaxf(reduce[tid], reduce[tid + width]);
      __syncthreads();
    }
    const float pscale = fmaxf(reduce[0] / 127.0f, 1e-12f);
    if (tid == 0) b.pool_scale[std::size_t(h) * padded + kb] = pscale;
    if (tid < head_dim)
      b.pool_k[(std::size_t(h) * padded + kb) * head_dim + permute_dim(tid)] = to_int8(px, 1.f / pscale);
    __syncthreads();
  }

  float xk = 0.f;
  if (tid < head_dim) {
    xk = __bfloat162float(sk_bf) - km_d;
    reduce[tid] = fabsf(xk);
  }
  __syncthreads();
  for (int width = head_dim / 2; width; width >>= 1) {
    if (tid < width) reduce[tid] = fmaxf(reduce[tid], reduce[tid + width]);
    __syncthreads();
  }
  const float k_scale = fmaxf(reduce[0] / 127.f, 1e-8f);
  const int physical = (kb / tile) * tile + slot_of(kb % tile);
  if (tid < head_dim)
    b.summary_k[(std::size_t(h) * padded + physical) * head_dim + permute_dim(tid)] = to_int8(xk, 1.f / k_scale);
  if (tid == 0) b.summary_scale[std::size_t(h) * padded + physical] = make_float2(k_scale, slm);
  __syncthreads();

  for (int i = warp; i < len; i += warps) {
    const int e = e_row[i];
    *reinterpret_cast<uint2*>(smem.bf16 + i * head_dim + 4 * lane) =
        *reinterpret_cast<const uint2*>(src.v + std::size_t(e) * src.row_stride + h * src.head_stride + 4 * lane);
  }
  __syncthreads();

  uint32_t vq[tile / 4];
  if (tid < head_dim) {
    float sv = 0.f;
#pragma unroll
    for (int g = 0; g < tile / 4; ++g) {
      uint32_t word = 0u;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = g * 4 + j;
        if (i < len) {
          const float vf = __bfloat162float(smem.bf16[i * head_dim + tid]);
          sv = fmaf(scores[i], vf, sv);
          const uint32_t q = static_cast<uint32_t>(static_cast<std::uint8_t>(to_int8(vf, inv_vs_d)));
          word |= q << (j * 8);
        }
      }

      if constexpr (is_fp8_v) word = s8x4_to_e4m3x4(word);
      vq[g] = word;
    }
    sv /= sden;
    const __nv_bfloat16 sv_bf = __float2bfloat16(sv);
    std::int8_t sv_q = to_int8(__bfloat162float(sv_bf), inv_vs_d);
    if constexpr (is_fp8_v) sv_q = s8_to_e4m3(sv_q);
    std::int8_t* sv_row = b.summary_v + ((std::size_t(h) * (padded / tile) + (kb / tile)) * head_dim + tid) * tile;
    sv_row[kb % tile] = sv_q;

    if (kb == tiles - 1) {
      const int rem = tiles % tile;
      if (rem != 0) {
        for (int col = rem; col < tile; ++col) sv_row[col] = 0;
      }
    }
  }
  __syncthreads();

  if (tid < head_dim) {
#pragma unroll
    for (int g = 0; g < tile / 4; ++g) smem.vt[tid * vt_stride + g] = vq[g];
  }
  __syncthreads();

  std::int8_t* v_dst = b.v_t + (std::size_t(h) * tiles + kb) * (head_dim * tile);
  const int c_sub = tid >> 2, q4 = tid & 3;
#pragma unroll
  for (int rep = 0; rep < 2; ++rep) {
    const int ch = rep * 64 + c_sub;
    const uint32_t* p = smem.vt + ch * vt_stride + q4 * 4;
    *reinterpret_cast<uint4*>(v_dst + ch * tile + q4 * 16) = make_uint4(p[0], p[1], p[2], p[3]);
  }
}

template <bool is_qkv, bool is_fp8_v, bool fuse_pool>
void launch_summarize(const Source& src, const Dims& dims, const std::int32_t* key_permutation,
                      const std::int32_t* order, const Buffers& b, int h0, int g_heads, cudaStream_t stream) {
  quantize_summarize_kv_kernel<is_qkv, is_fp8_v, fuse_pool><<<dim3(dims.tiles, g_heads), threads, 0, stream>>>(
      src, b, key_permutation, order, dims.rows, dims.tiles, dims.padded, dims.video_tokens, h0);
  CUDA_CHECK(cudaGetLastError());
}

}

void quantize_and_summarize_kv(const Source& src, const Dims& dims, const std::int32_t* key_permutation,
                               const std::int32_t* order, const Buffers& b, cudaStream_t stream,
                               bool is_fp8_v, bool fuse_pool, int h0, int g_heads) {
  if (g_heads <= 0) g_heads = dims.heads - h0;
  const bool qkv = (src.input == Input::qkv);
  if (qkv) {
    if (is_fp8_v) {
      if (fuse_pool) launch_summarize<true, true, true>(src, dims, key_permutation, order, b, h0, g_heads, stream);
      else launch_summarize<true, true, false>(src, dims, key_permutation, order, b, h0, g_heads, stream);
    } else {
      if (fuse_pool) launch_summarize<true, false, true>(src, dims, key_permutation, order, b, h0, g_heads, stream);
      else launch_summarize<true, false, false>(src, dims, key_permutation, order, b, h0, g_heads, stream);
    }
  } else {
    if (is_fp8_v) {
      if (fuse_pool) launch_summarize<false, true, true>(src, dims, key_permutation, order, b, h0, g_heads, stream);
      else launch_summarize<false, true, false>(src, dims, key_permutation, order, b, h0, g_heads, stream);
    } else {
      if (fuse_pool) launch_summarize<false, false, true>(src, dims, key_permutation, order, b, h0, g_heads, stream);
      else launch_summarize<false, false, false>(src, dims, key_permutation, order, b, h0, g_heads, stream);
    }
  }
}

}
