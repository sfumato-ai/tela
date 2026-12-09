#include "kernels/norm/norm.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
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
  if ((c_per_g & 3) == 0 && (c0 & 3) == 0 && (channels & 3) == 0 &&
      (reinterpret_cast<std::uintptr_t>(frame_ptr) & 7u) == 0) {
    const int n4 = c_per_g >> 2;
    for (int r = row_begin + int(threadIdx.x); r < row_end; r += k_gn_threads) {
      const uint2* p4 = reinterpret_cast<const uint2*>(frame_ptr + std::size_t(r) * channels + c0);
      for (int i = 0; i < n4; ++i) {
        const uint2 u = p4[i];
        const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
        const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
        const float2 fa = __bfloat1622float2(a);
        const float2 fb = __bfloat1622float2(b);
        sum += fa.x + fa.y + fb.x + fb.y;
        sum_sq += fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y;
      }
    }
  } else {
    for (int r = row_begin + int(threadIdx.x); r < row_end; r += k_gn_threads) {
      const __nv_bfloat16* row_ptr = frame_ptr + std::size_t(r) * channels + c0;
      for (int i = 0; i < c_per_g; ++i) {
        const float v = to_f32(row_ptr[i]);
        sum += v;
        sum_sq += v * v;
      }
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

template <bool ApplySilu>
__global__ void gn_apply_vec4_kernel(const uint2* __restrict__ x, const float2* __restrict__ stats,
                                     const float* __restrict__ weight, const float* __restrict__ bias,
                                     uint2* __restrict__ out, std::size_t total_vec4, int hw, int channels, int groups,
                                     int c_per_g) {
  const std::size_t v_idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (v_idx >= total_vec4) return;
  const std::size_t c_vec = std::size_t(channels >> 2);
  const std::size_t row = v_idx / c_vec;
  const int c0 = int(v_idx - row * c_vec) << 2;
  const int f = int(row / std::size_t(hw));
  const int g = c0 / c_per_g;
  const float2 st = __ldg(&stats[f * groups + g]);

  const uint2 u = x[v_idx];
  const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  float vals[4] = {fa.x, fa.y, fb.x, fb.y};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float v = (vals[i] - st.x) * st.y;
    if (weight != nullptr) v *= __ldg(&weight[c0 + i]);
    if (bias != nullptr) v += __ldg(&bias[c0 + i]);
    if constexpr (ApplySilu) v = v / (1.0f + expf(-v));
    vals[i] = v;
  }
  uint2 res;
  const __nv_bfloat162 oa = __floats2bfloat162_rn(vals[0], vals[1]);
  const __nv_bfloat162 ob = __floats2bfloat162_rn(vals[2], vals[3]);
  res.x = *reinterpret_cast<const std::uint32_t*>(&oa);
  res.y = *reinterpret_cast<const std::uint32_t*>(&ob);
  out[v_idx] = res;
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
  if constexpr (ApplySilu) v = v / (1.0f + expf(-v));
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

  const dim3 p_grid(static_cast<unsigned>(tiles), static_cast<unsigned>(fg));
  gn_partial_sums_kernel<<<p_grid, k_gn_threads, 0, stream>>>(x, partials, frames, hw, channels, groups, c_per_g,
                                                              tiles);
  CUDA_CHECK(cudaGetLastError());

  gn_finalize_stats_kernel<<<static_cast<unsigned>(fg), k_gn_threads, 0, stream>>>(partials, stats, hw, c_per_g, tiles,
                                                                                   eps);
  CUDA_CHECK(cudaGetLastError());

  const std::size_t total = std::size_t(frames) * hw * channels;
  const bool vec4_ok = ((channels & 3) == 0) && ((c_per_g & 3) == 0) && kernels::is_aligned8(x) &&
                       kernels::is_aligned8(out);
  if (vec4_ok) {
    const std::size_t total_vec4 = total >> 2;
    const unsigned grid = blocks_for(total_vec4, k_gn_threads);
    if (silu) {
      gn_apply_vec4_kernel<true><<<grid, k_gn_threads, 0, stream>>>(
          reinterpret_cast<const uint2*>(x), stats, weight, bias, reinterpret_cast<uint2*>(out), total_vec4, hw,
          channels, groups, c_per_g);
    } else {
      gn_apply_vec4_kernel<false><<<grid, k_gn_threads, 0, stream>>>(
          reinterpret_cast<const uint2*>(x), stats, weight, bias, reinterpret_cast<uint2*>(out), total_vec4, hw,
          channels, groups, c_per_g);
    }
  } else {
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
