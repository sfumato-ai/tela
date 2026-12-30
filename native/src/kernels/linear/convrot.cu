#include "kernels/linear/convrot.h"

#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/linear/asym_w4a8_device.cuh"
#include "kernels/linear/convrot.cuh"

#include <cstddef>
#include <cstdint>

namespace tela::linear::convrot {
namespace {

constexpr int k_warps = 4;
constexpr int k_threads = k_warps * 32;
constexpr int k_half_warps = k_warps * 2;

template <bool kAligned16, bool kOutF16>
__global__ void __launch_bounds__(k_threads, 4)
convrot256_bf16_kernel(const __nv_bfloat16* __restrict__ x, void* __restrict__ y_raw, int rows, int cols,
                       int n_groups) {
  __shared__ float smem[k_half_warps * k_convrot_group16_smem_stride];
  const int tid = static_cast<int>(threadIdx.x);
  const int hw = tid >> 4;
  const int t = tid & 15;
  const unsigned half_mask = (tid & 16) == 0 ? 0x0000FFFFu : 0xFFFF0000u;

  const std::int64_t g_idx = static_cast<std::int64_t>(blockIdx.x) * k_half_warps + hw;
  const std::int64_t total_groups = static_cast<std::int64_t>(rows) * n_groups;
  if (g_idx >= total_groups) return;

  const std::int64_t row = g_idx / n_groups;
  const int grp = static_cast<int>(g_idx - row * n_groups);
  const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                          static_cast<std::size_t>(grp) * k_group_size + static_cast<std::size_t>(t) * 16u;

  float v[16];
  if constexpr (kAligned16) {
    const auto* src = reinterpret_cast<const uint4*>(x + off);
    float lo[8];
    float hi[8];
    kernels::unpack_bf16x8(src[0], lo);
    kernels::unpack_bf16x8(src[1], hi);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = lo[i];
      v[i + 8] = hi[i];
    }
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = __bfloat162float(x[off + i]);
  }

  rotate_group16(v, smem + hw * k_convrot_group16_smem_stride, t, half_mask);

  if constexpr (kAligned16) {
    float lo[8];
    float hi[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      lo[i] = v[i];
      hi[i] = v[i + 8];
    }
    auto* dst = reinterpret_cast<uint4*>(static_cast<std::uint16_t*>(y_raw) + off);
    if constexpr (kOutF16) {
      dst[0] = asym_w4a8::pack_f16x8_sat(lo);
      dst[1] = asym_w4a8::pack_f16x8_sat(hi);
    } else {
      dst[0] = kernels::pack_bf16x8(lo);
      dst[1] = kernels::pack_bf16x8(hi);
    }
  } else if constexpr (kOutF16) {
    auto* y = static_cast<__half*>(y_raw);
#pragma unroll
    for (int i = 0; i < 16; ++i) y[off + i] = __float2half_rn(fminf(fmaxf(v[i], -65504.0f), 65504.0f));
  } else {
    auto* y = static_cast<__nv_bfloat16*>(y_raw);
#pragma unroll
    for (int i = 0; i < 16; ++i) y[off + i] = __float2bfloat16_rn(v[i]);
  }
}

template <bool kAligned16>
__global__ void __launch_bounds__(k_threads, 4)
convrot256_f32_kernel(const float* __restrict__ x, float* __restrict__ y, int rows, int cols, int n_groups) {
  __shared__ float smem[k_half_warps * k_convrot_group16_smem_stride];
  const int tid = static_cast<int>(threadIdx.x);
  const int hw = tid >> 4;
  const int t = tid & 15;
  const unsigned half_mask = (tid & 16) == 0 ? 0x0000FFFFu : 0xFFFF0000u;

  const std::int64_t g_idx = static_cast<std::int64_t>(blockIdx.x) * k_half_warps + hw;
  const std::int64_t total_groups = static_cast<std::int64_t>(rows) * n_groups;
  if (g_idx >= total_groups) return;

  const std::int64_t row = g_idx / n_groups;
  const int grp = static_cast<int>(g_idx - row * n_groups);
  const std::size_t off = static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) +
                          static_cast<std::size_t>(grp) * k_group_size + static_cast<std::size_t>(t) * 16u;

  float v[16];
  if constexpr (kAligned16) {
    const auto* src = reinterpret_cast<const float4*>(x + off);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 q = src[i];
      v[4 * i + 0] = q.x;
      v[4 * i + 1] = q.y;
      v[4 * i + 2] = q.z;
      v[4 * i + 3] = q.w;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = x[off + i];
  }

  rotate_group16(v, smem + hw * k_convrot_group16_smem_stride, t, half_mask);

  if constexpr (kAligned16) {
    auto* dst = reinterpret_cast<float4*>(y + off);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      dst[i] = make_float4(v[4 * i + 0], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) y[off + i] = v[i];
  }
}

template <class InT, class OutT>
void validate_args(const InT* x, OutT* y, int rows, int cols, const char* tag) {
  TELA_CHECK(rows >= 0, std::string(tag) + ": negative rows");
  TELA_CHECK(cols > 0 && (cols % k_group_size) == 0,
             std::string(tag) + ": cols must be a positive multiple of 256");
  if (rows == 0) return;
  TELA_CHECK(x != nullptr && y != nullptr, std::string(tag) + ": null pointer");
  const std::size_t in_bytes =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(InT);
  const std::size_t out_bytes =
      static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(OutT);
  TELA_CHECK(static_cast<const void*>(x) == static_cast<const void*>(y) ||
                 !tela::overlaps(x, in_bytes, y, out_bytes),
             std::string(tag) + ": partial overlap between x and y");
}

template <bool kOutF16, class OutT>
void launch_convrot_bf16(const __nv_bfloat16* x, OutT* y, int rows, int cols, const char* tag,
                         cudaStream_t stream) {
  validate_args(x, y, rows, cols, tag);
  if (rows == 0) return;
  const int n_groups = cols / k_group_size;
  const std::int64_t total_groups = static_cast<std::int64_t>(rows) * n_groups;
  const unsigned grid = static_cast<unsigned>(tela::div_up(total_groups, static_cast<std::int64_t>(k_half_warps)));
  if (kernels::is_aligned16(x) && kernels::is_aligned16(y)) {
    convrot256_bf16_kernel<true, kOutF16><<<grid, k_threads, 0, stream>>>(x, y, rows, cols, n_groups);
  } else {
    convrot256_bf16_kernel<false, kOutF16><<<grid, k_threads, 0, stream>>>(x, y, rows, cols, n_groups);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

void apply_256(const __nv_bfloat16* x, __nv_bfloat16* y, int rows, int cols, cudaStream_t stream) {
  launch_convrot_bf16<false>(x, y, rows, cols, "convrot::apply_256(bf16)", stream);
}

void apply_256(const __nv_bfloat16* x, __half* y, int rows, int cols, cudaStream_t stream) {
  launch_convrot_bf16<true>(x, y, rows, cols, "convrot::apply_256(bf16->f16)", stream);
}

void apply_256(const float* x, float* y, int rows, int cols, cudaStream_t stream) {
  validate_args(x, y, rows, cols, "convrot::apply_256(f32)");
  if (rows == 0) return;
  const int n_groups = cols / k_group_size;
  const std::int64_t total_groups = static_cast<std::int64_t>(rows) * n_groups;
  const unsigned grid = static_cast<unsigned>(tela::div_up(total_groups, static_cast<std::int64_t>(k_half_warps)));
  const bool aligned = kernels::is_aligned16(x) && kernels::is_aligned16(y);
  if (aligned) {
    convrot256_f32_kernel<true><<<grid, k_threads, 0, stream>>>(x, y, rows, cols, n_groups);
  } else {
    convrot256_f32_kernel<false><<<grid, k_threads, 0, stream>>>(x, y, rows, cols, n_groups);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::linear::convrot
