#include "kernels/norm/norm.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/l2.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/reduce.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace h3::norm {
namespace {

constexpr int k_gn_threads = 256;
constexpr int k_max_gn_tiles = 256;

int gn_tile_count(int hw) noexcept {
  return std::max(1, std::min(k_max_gn_tiles, (hw + k_gn_threads - 1) / k_gn_threads));
}

__device__ __forceinline__ float silu_fast(float v) {
  return v * __frcp_rn(1.0f + __expf(-v));
}

template <bool SplitTwoGroups>
__global__ void __launch_bounds__(k_gn_threads, 4)
    gn_partial_sums_vec8_kernel(const uint4* __restrict__ x, float2* __restrict__ partials, int frames, int hw,
                                int c_vec8, int groups, int c_per_g_vec8, int tiles) {
  const int tile = int(blockIdx.x);
  const int f = int(blockIdx.y);
  if (f >= frames) return;

  const int chunk = (hw + tiles - 1) / tiles;
  const int row_begin = tile * chunk;
  const int row_end = min(hw, row_begin + chunk);

  const int tid = int(threadIdx.x);
  const int c_v = tid & (c_vec8 - 1);
  const int p_lane = tid / c_vec8;
  const int p_step = k_gn_threads / c_vec8;
  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const uint4* frame_ptr = x + std::size_t(f) * hw * c_vec8;

  __shared__ float s_sum[k_gn_threads];
  __shared__ float s_sq[k_gn_threads];

  if constexpr (SplitTwoGroups) {
    float sum0 = 0.0f, sq0 = 0.0f;
    float sum1 = 0.0f, sq1 = 0.0f;
    for (int r = row_begin + p_lane; r < row_end; r += p_step) {
      const uint4 u = l2::ld_stream<l2::Evict::first>(frame_ptr + std::size_t(r) * c_vec8 + c_v, pol);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
      sum0 += f0.x + f0.y + f1.x + f1.y;
      sq0 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq0))));
      sum1 += f2.x + f2.y + f3.x + f3.y;
      sq1 = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq1))));
    }
    s_sum[p_lane * c_vec8 + c_v] = sum0;
    s_sq[p_lane * c_vec8 + c_v] = sq0;
    __syncthreads();
    if (tid < c_vec8) {
      float g_sum = 0.0f, g_sq = 0.0f;
      for (int p = 0; p < p_step; ++p) {
        g_sum += s_sum[p * c_vec8 + tid];
        g_sq += s_sq[p * c_vec8 + tid];
      }
      const int g = tid * 2;
      partials[std::size_t(f * groups + g) * tiles + tile] = {g_sum, g_sq};
    }
    __syncthreads();
    s_sum[p_lane * c_vec8 + c_v] = sum1;
    s_sq[p_lane * c_vec8 + c_v] = sq1;
    __syncthreads();
    if (tid < c_vec8) {
      float g_sum = 0.0f, g_sq = 0.0f;
      for (int p = 0; p < p_step; ++p) {
        g_sum += s_sum[p * c_vec8 + tid];
        g_sq += s_sq[p * c_vec8 + tid];
      }
      const int g = tid * 2 + 1;
      partials[std::size_t(f * groups + g) * tiles + tile] = {g_sum, g_sq};
    }
  } else {
    float sum = 0.0f, sq = 0.0f;
    for (int r = row_begin + p_lane; r < row_end; r += p_step) {
      const uint4 u = l2::ld_stream<l2::Evict::first>(frame_ptr + std::size_t(r) * c_vec8 + c_v, pol);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
      sum += f0.x + f0.y + f1.x + f1.y + f2.x + f2.y + f3.x + f3.y;
      sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, sq))));
      sq = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq))));
    }
    s_sum[p_lane * c_vec8 + c_v] = sum;
    s_sq[p_lane * c_vec8 + c_v] = sq;
    __syncthreads();
    if (tid < groups) {
      const int c_start = tid * c_per_g_vec8;
      float g_sum = 0.0f, g_sq = 0.0f;
      for (int p = 0; p < p_step; ++p) {
        const int row_off = p * c_vec8 + c_start;
        for (int k = 0; k < c_per_g_vec8; ++k) {
          g_sum += s_sum[row_off + k];
          g_sq += s_sq[row_off + k];
        }
      }
      partials[std::size_t(f * groups + tid) * tiles + tile] = {g_sum, g_sq};
    }
  }
}

__global__ void gn_partial_sums_kernel(const __nv_bfloat16* __restrict__ x, float2* __restrict__ partials, int frames,
                                       int hw, int channels, int groups, int c_per_g, int tiles) {
  const int tile = int(blockIdx.x);
  const int fg = int(blockIdx.y);
  const int f = fg / groups;
  const int group = fg - f * groups;
  if (f >= frames) return;
  const int c0 = group * c_per_g;

  const int chunk = (hw + tiles - 1) / tiles;
  const int row_begin = tile * chunk;
  const int row_end = min(hw, row_begin + chunk);
  const __nv_bfloat16* frame_ptr = x + std::size_t(f) * hw * channels;

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (int r = row_begin + int(threadIdx.x); r < row_end; r += k_gn_threads) {
    const __nv_bfloat16* row_ptr = frame_ptr + std::size_t(r) * channels + c0;
    for (int i = 0; i < c_per_g; ++i) {
      const float v = to_f32(row_ptr[i]);
      sum += v;
      sum_sq += v * v;
    }
  }

  __shared__ float s_sum[k_gn_threads / 32];
  __shared__ float s_sq[k_gn_threads / 32];
  sum = kernels::block_reduce_sum<k_gn_threads>(sum, s_sum);
  sum_sq = kernels::block_reduce_sum<k_gn_threads>(sum_sq, s_sq);
  if (threadIdx.x == 0) {
    partials[std::size_t(fg) * tiles + tile] = {sum, sum_sq};
  }
}

__global__ void gn_finalize_stats_kernel(const float2* __restrict__ partials, float2* __restrict__ stats, int hw,
                                         int c_per_g, int tiles, float eps) {
  const int fg = int(blockIdx.x);
  const float2* src = partials + std::size_t(fg) * tiles;
  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (int t = int(threadIdx.x); t < tiles; t += k_gn_threads) {
    const float2 p = src[t];
    sum += p.x;
    sum_sq += p.y;
  }
  __shared__ float s_sum[k_gn_threads / 32];
  __shared__ float s_sq[k_gn_threads / 32];
  sum = kernels::block_reduce_sum<k_gn_threads>(sum, s_sum);
  sum_sq = kernels::block_reduce_sum<k_gn_threads>(sum_sq, s_sq);
  if (threadIdx.x == 0) {
    const float inv_n = 1.0f / (float(hw) * float(c_per_g));
    const float mean = sum * inv_n;
    const float var = fmaxf(sum_sq * inv_n - mean * mean, 0.0f);
    stats[fg] = {mean, rsqrtf(var + eps)};
  }
}

template <bool ApplySilu, bool SplitTwoGroups>
__global__ void __launch_bounds__(k_gn_threads, 4)
    gn_apply_vec8_kernel(const uint4* __restrict__ x, const float2* __restrict__ stats,
                         const float* __restrict__ weight, const float* __restrict__ bias, uint4* __restrict__ out,
                         int frames, int hw, int c_vec8, int groups, int c_per_g_vec8, int tiles) {
  const int tile = int(blockIdx.x);
  const int f = int(blockIdx.y);
  if (f >= frames) return;

  const int chunk = (hw + tiles - 1) / tiles;
  const int row_begin = tile * chunk;
  const int row_end = min(hw, row_begin + chunk);

  const int tid = int(threadIdx.x);
  const int c_v = tid & (c_vec8 - 1);
  const int p_lane = tid / c_vec8;
  const int p_step = k_gn_threads / c_vec8;
  const int c0 = c_v << 3;

  float4 w0 = {1.0f, 1.0f, 1.0f, 1.0f};
  float4 w1 = {1.0f, 1.0f, 1.0f, 1.0f};
  float4 b0 = {0.0f, 0.0f, 0.0f, 0.0f};
  float4 b1 = {0.0f, 0.0f, 0.0f, 0.0f};
  if (weight != nullptr) {
    w0 = *reinterpret_cast<const float4*>(weight + c0);
    w1 = *reinterpret_cast<const float4*>(weight + c0 + 4);
  }
  if (bias != nullptr) {
    b0 = *reinterpret_cast<const float4*>(bias + c0);
    b1 = *reinterpret_cast<const float4*>(bias + c0 + 4);
  }

  float2 st0, st1;
  if constexpr (SplitTwoGroups) {
    st0 = __ldg(&stats[f * groups + c_v * 2]);
    st1 = __ldg(&stats[f * groups + c_v * 2 + 1]);
  } else {
    st0 = __ldg(&stats[f * groups + c_v / c_per_g_vec8]);
    st1 = st0;
  }

  const float a0 = st0.y * w0.x, d0 = fmaf(-st0.x, a0, b0.x);
  const float a1 = st0.y * w0.y, d1 = fmaf(-st0.x, a1, b0.y);
  const float a2 = st0.y * w0.z, d2 = fmaf(-st0.x, a2, b0.z);
  const float a3 = st0.y * w0.w, d3 = fmaf(-st0.x, a3, b0.w);
  const float a4 = st1.y * w1.x, d4 = fmaf(-st1.x, a4, b1.x);
  const float a5 = st1.y * w1.y, d5 = fmaf(-st1.x, a5, b1.y);
  const float a6 = st1.y * w1.z, d6 = fmaf(-st1.x, a6, b1.z);
  const float a7 = st1.y * w1.w, d7 = fmaf(-st1.x, a7, b1.w);

  const std::uint64_t pol = l2::policy<l2::Evict::first>();
  const std::size_t frame_off = std::size_t(f) * hw * c_vec8;
  const uint4* src_frame = x + frame_off;
  uint4* dst_frame = out + frame_off;

  for (int r = row_begin + p_lane; r < row_end; r += p_step) {
    const std::size_t off = std::size_t(r) * c_vec8 + c_v;
    const uint4 u = l2::ld_stream<l2::Evict::first>(src_frame + off, pol);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));

    float v0 = fmaf(f0.x, a0, d0);
    float v1 = fmaf(f0.y, a1, d1);
    float v2 = fmaf(f1.x, a2, d2);
    float v3 = fmaf(f1.y, a3, d3);
    float v4 = fmaf(f2.x, a4, d4);
    float v5 = fmaf(f2.y, a5, d5);
    float v6 = fmaf(f3.x, a6, d6);
    float v7 = fmaf(f3.y, a7, d7);
    if constexpr (ApplySilu) {
      v0 = silu_fast(v0);
      v1 = silu_fast(v1);
      v2 = silu_fast(v2);
      v3 = silu_fast(v3);
      v4 = silu_fast(v4);
      v5 = silu_fast(v5);
      v6 = silu_fast(v6);
      v7 = silu_fast(v7);
    }
    uint4 res;
    const __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
    const __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
    const __nv_bfloat162 o2 = __floats2bfloat162_rn(v4, v5);
    const __nv_bfloat162 o3 = __floats2bfloat162_rn(v6, v7);
    res.x = *reinterpret_cast<const std::uint32_t*>(&o0);
    res.y = *reinterpret_cast<const std::uint32_t*>(&o1);
    res.z = *reinterpret_cast<const std::uint32_t*>(&o2);
    res.w = *reinterpret_cast<const std::uint32_t*>(&o3);
    l2::st16<l2::Evict::first>(dst_frame + off, res, pol);
  }
}

template <bool ApplySilu>
__global__ void gn_apply_scalar_kernel(const __nv_bfloat16* __restrict__ x, const float2* __restrict__ stats,
                                       const float* __restrict__ weight, const float* __restrict__ bias,
                                       __nv_bfloat16* __restrict__ out, std::size_t total, int hw, int channels,
                                       int groups, int c_per_g) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const std::size_t row = idx / std::size_t(channels);
  const int c = int(idx - row * std::size_t(channels));
  const int f = int(row / std::size_t(hw));
  const int g = c / c_per_g;
  const float2 st = __ldg(&stats[f * groups + g]);
  float v = (to_f32(x[idx]) - st.x) * st.y;
  if (weight != nullptr) v *= __ldg(&weight[c]);
  if (bias != nullptr) v += __ldg(&bias[c]);
  if constexpr (ApplySilu) v = silu_fast(v);
  out[idx] = from_f32<__nv_bfloat16>(v);
}

}

std::size_t group_norm_workspace_bytes(int frames, int hw, int groups) noexcept {
  if (frames <= 0 || hw <= 0 || groups <= 0) return 0;
  const int tiles = gn_tile_count(hw);
  const std::size_t fg = std::size_t(frames) * groups;
  const std::size_t partial_bytes = round_up(fg * std::size_t(tiles) * sizeof(float2), 256);
  const std::size_t stats_bytes = round_up(fg * sizeof(float2), 256);
  return partial_bytes + stats_bytes;
}

void group_norm_bf16(const __nv_bfloat16* x, const float* weight, const float* bias, __nv_bfloat16* out,
                     void* workspace, int frames, int hw, int channels, int groups, float eps, bool silu,
                     cudaStream_t stream) {
  H3_CHECK(x != nullptr && out != nullptr && workspace != nullptr, "norm::group_norm_bf16: null pointer");
  H3_CHECK(frames > 0 && hw > 0 && channels > 0 && groups > 0 && (channels % groups) == 0,
           "norm::group_norm_bf16: invalid dimensions");
  const int c_per_g = channels / groups;
  const int tiles = gn_tile_count(hw);
  const int fg = frames * groups;
  H3_CHECK(fg <= 65535, "norm::group_norm_bf16: frames * groups exceeds grid.y limit");

  const std::size_t partial_bytes = round_up(std::size_t(fg) * tiles * sizeof(float2), 256);
  auto* partials = static_cast<float2*>(workspace);
  auto* stats = reinterpret_cast<float2*>(static_cast<std::byte*>(workspace) + partial_bytes);

  const int c_vec8 = channels >> 3;
  const bool pow2_vec8 = ((channels & 7) == 0) && c_vec8 > 0 && c_vec8 <= k_gn_threads &&
                         ((c_vec8 & (c_vec8 - 1)) == 0);
  const bool fast_split2 = pow2_vec8 && (c_per_g == 4) && kernels::is_aligned16(x);
  const bool fast_whole = pow2_vec8 && ((c_per_g & 7) == 0) && (groups <= k_gn_threads) && kernels::is_aligned16(x);

  if (fast_split2 || fast_whole) {
    const dim3 p_grid(static_cast<unsigned>(tiles), static_cast<unsigned>(frames));
    if (fast_split2) {
      gn_partial_sums_vec8_kernel<true><<<p_grid, k_gn_threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x), partials, frames, hw, c_vec8, groups, 0, tiles);
    } else {
      gn_partial_sums_vec8_kernel<false><<<p_grid, k_gn_threads, 0, stream>>>(
          reinterpret_cast<const uint4*>(x), partials, frames, hw, c_vec8, groups, c_per_g >> 3, tiles);
    }
  } else {
    const dim3 p_grid(static_cast<unsigned>(tiles), static_cast<unsigned>(fg));
    gn_partial_sums_kernel<<<p_grid, k_gn_threads, 0, stream>>>(x, partials, frames, hw, channels, groups, c_per_g,
                                                                tiles);
  }
  CUDA_CHECK(cudaGetLastError());

  gn_finalize_stats_kernel<<<static_cast<unsigned>(fg), k_gn_threads, 0, stream>>>(partials, stats, hw, c_per_g, tiles,
                                                                                   eps);
  CUDA_CHECK(cudaGetLastError());

  const bool fast_apply = (fast_split2 || fast_whole) && kernels::is_aligned16(out) &&
                          (weight == nullptr || kernels::is_aligned16(weight)) &&
                          (bias == nullptr || kernels::is_aligned16(bias));
  if (fast_apply) {
    const int apply_tiles = std::max(1, std::min(1024, (hw + (k_gn_threads / c_vec8) * 4 - 1) /
                                                           ((k_gn_threads / c_vec8) * 4)));
    const dim3 a_grid(static_cast<unsigned>(apply_tiles), static_cast<unsigned>(frames));
    const int c_pg_v8 = fast_split2 ? 0 : (c_per_g >> 3);
    if (silu) {
      if (fast_split2) {
        gn_apply_vec8_kernel<true, true><<<a_grid, k_gn_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), stats, weight, bias, reinterpret_cast<uint4*>(out), frames, hw, c_vec8,
            groups, 0, apply_tiles);
      } else {
        gn_apply_vec8_kernel<true, false><<<a_grid, k_gn_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), stats, weight, bias, reinterpret_cast<uint4*>(out), frames, hw, c_vec8,
            groups, c_pg_v8, apply_tiles);
      }
    } else {
      if (fast_split2) {
        gn_apply_vec8_kernel<false, true><<<a_grid, k_gn_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), stats, weight, bias, reinterpret_cast<uint4*>(out), frames, hw, c_vec8,
            groups, 0, apply_tiles);
      } else {
        gn_apply_vec8_kernel<false, false><<<a_grid, k_gn_threads, 0, stream>>>(
            reinterpret_cast<const uint4*>(x), stats, weight, bias, reinterpret_cast<uint4*>(out), frames, hw, c_vec8,
            groups, c_pg_v8, apply_tiles);
      }
    }
  } else {
    const std::size_t total = std::size_t(frames) * hw * channels;
    const unsigned grid = blocks_for(total, k_gn_threads);
    if (silu) {
      gn_apply_scalar_kernel<true><<<grid, k_gn_threads, 0, stream>>>(x, stats, weight, bias, out, total, hw, channels,
                                                                      groups, c_per_g);
    } else {
      gn_apply_scalar_kernel<false><<<grid, k_gn_threads, 0, stream>>>(x, stats, weight, bias, out, total, hw, channels,
                                                                       groups, c_per_g);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

}
