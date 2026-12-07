#include "core/arena.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/blas.h"
#include "lora/lora.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::lora {
namespace {

constexpr int lanes = 16, per_lane = 4, tile = lanes * per_lane, chunk = 32, threads = lanes * lanes;
constexpr std::size_t k_default_scratch_bytes = std::size_t(64) << 20;
constexpr std::size_t k_blas_ws_bytes = std::size_t(4) << 20;

__device__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__global__ void __launch_bounds__(threads)
    patch(float* w, const __nv_bfloat16* a, const __nv_bfloat16* b, int rows, int cols, int rank, float scale) {
  __shared__ float shared_a[chunk][tile];
  __shared__ float shared_b[chunk][tile + 1];  // +1 pads stores to avoid bank conflicts
  const int row0 = blockIdx.y * tile, col0 = blockIdx.x * tile, thread = threadIdx.y * lanes + threadIdx.x;
  float sum[per_lane][per_lane] = {};
  for (int k0 = 0; k0 < rank; k0 += chunk) {
    for (int i = thread; i < chunk * tile; i += threads) {
      const int k = i / tile, c = i % tile;
      shared_a[k][c] = k0 + k < rank && col0 + c < cols ? __bfloat162float(a[std::size_t(k0 + k) * cols + col0 + c]) : 0.f;
    }
    for (int i = thread; i < tile * chunk; i += threads) {
      const int r = i / chunk, k = i % chunk;
      shared_b[k][r] = k0 + k < rank && row0 + r < rows ? __bfloat162float(b[std::size_t(row0 + r) * rank + k0 + k]) : 0.f;
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < chunk; ++k) {
      float x[per_lane], y[per_lane];
#pragma unroll
      for (int i = 0; i < per_lane; ++i) x[i] = shared_b[k][threadIdx.y + i * lanes], y[i] = shared_a[k][threadIdx.x + i * lanes];
#pragma unroll
      for (int i = 0; i < per_lane; ++i)
#pragma unroll
        for (int j = 0; j < per_lane; ++j) sum[i][j] = fmaf(x[i], y[j], sum[i][j]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < per_lane; ++i) {
    const int r = row0 + threadIdx.y + i * lanes;
#pragma unroll
    for (int j = 0; j < per_lane; ++j) {
      const int c = col0 + threadIdx.x + j * lanes;
      if (r >= rows || c >= cols) continue;
      float& value = w[std::size_t(r) * cols + c];
      value = round_bf16(round_bf16(value) + round_bf16(scale * round_bf16(sum[i][j])));
    }
  }
}

__global__ void apply_delta_vec4(float* __restrict__ w, const __nv_bfloat16* __restrict__ delta, std::size_t n,
                                 float scale) {
  const std::size_t idx4 = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t base = idx4 * 4;
  if (base + 3 < n) {
    float4 wv = reinterpret_cast<const float4*>(w)[idx4];
    const uint2 dv = reinterpret_cast<const uint2*>(delta)[idx4];
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&dv.y));
    wv.x = round_bf16(round_bf16(wv.x) + round_bf16(scale * f01.x));
    wv.y = round_bf16(round_bf16(wv.y) + round_bf16(scale * f01.y));
    wv.z = round_bf16(round_bf16(wv.z) + round_bf16(scale * f23.x));
    wv.w = round_bf16(round_bf16(wv.w) + round_bf16(scale * f23.y));
    reinterpret_cast<float4*>(w)[idx4] = wv;
  } else {
    for (std::size_t i = base; i < n; ++i) {
      w[i] = round_bf16(round_bf16(w[i]) + round_bf16(scale * __bfloat162float(delta[i])));
    }
  }
}

__global__ void apply_delta_scalar(float* __restrict__ w, const __nv_bfloat16* __restrict__ delta, std::size_t n,
                                   float scale) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) w[i] = round_bf16(round_bf16(w[i]) + round_bf16(scale * __bfloat162float(delta[i])));
}

void launch_apply_delta(float* w, const __nv_bfloat16* delta, std::size_t n, float scale, cudaStream_t stream) {
  if (n == 0) return;
  if ((reinterpret_cast<std::uintptr_t>(w) & 15u) == 0 && (reinterpret_cast<std::uintptr_t>(delta) & 7u) == 0) {
    const std::size_t vecs = div_up(n, std::size_t(4));
    apply_delta_vec4<<<blocks_for(vecs, 256), 256, 0, stream>>>(w, delta, n, scale);
  } else {
    apply_delta_scalar<<<blocks_for(n, 256), 256, 0, stream>>>(w, delta, n, scale);
  }
  CUDA_CHECK(cudaGetLastError());
}

bool try_fold_gemm(float* dst, const Factors& f, int eff_rows, int cols, std::byte* scratch, std::size_t scratch_bytes,
                   cudaStream_t stream) {
  const std::size_t row_bytes = std::size_t(cols) * sizeof(__nv_bfloat16);
  if (!scratch || row_bytes == 0 || scratch_bytes < row_bytes) return false;
  void* ws = nullptr;
  std::size_t ws_bytes = 0;
  std::byte* delta_ptr = scratch;
  std::size_t delta_bytes = scratch_bytes;
  if (scratch_bytes >= k_blas_ws_bytes + row_bytes) {
    ws = scratch;
    ws_bytes = k_blas_ws_bytes;
    delta_ptr = scratch + k_blas_ws_bytes;
    delta_bytes = scratch_bytes - k_blas_ws_bytes;
  }
  const int max_strip = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(eff_rows), delta_bytes / row_bytes));
  if (max_strip < 1) return false;
  auto* delta = reinterpret_cast<__nv_bfloat16*>(delta_ptr);
  for (int r0 = 0; r0 < eff_rows; r0 += max_strip) {
    const int m = std::min(max_strip, eff_rows - r0);
    const linear::DenseGemm g{
        .w = f.a,
        .x = f.b + std::size_t(r0) * std::size_t(f.rank),
        .y = delta,
        .m = m,
        .n = cols,
        .k = f.rank,
        .ab_type = CUDA_R_16BF,
        .cd_type = CUDA_R_16BF,
        .compute = CUBLAS_COMPUTE_32F,
        .ldx = f.rank,
        .ldy = cols,
        .alpha = 1.f,
        .beta = 0.f,
        .workspace = ws,
        .workspace_bytes = ws_bytes,
        .ldw = cols,
        .trans_w = false,
        .trans_x = false,
    };
    if (!linear::try_dense_gemm(g, stream)) return r0 == 0 ? false : throw std::runtime_error("lora fold: mid-strip cuBLASLt failure");
    launch_apply_delta(dst + std::size_t(r0) * std::size_t(cols), delta, std::size_t(m) * std::size_t(cols), f.scale,
                       stream);
  }
  return true;
}

}

void fold(float* w, int rows, int cols, std::span<const Factors> factors, cudaStream_t stream, void* scratch,
          std::size_t scratch_bytes) {
  if (factors.empty()) return;
  Arena local_arena;
  auto* work = static_cast<std::byte*>(scratch);
  std::size_t work_bytes = scratch_bytes;
  if (!work || work_bytes < std::size_t(cols) * sizeof(__nv_bfloat16)) {
    std::size_t max_delta = 0;
    for (const Factors& f : factors) {
      const int eff_rows = f.out_rows > 0 ? f.out_rows : rows;
      max_delta = std::max(max_delta, std::size_t(std::max(0, eff_rows)) * std::size_t(cols) * sizeof(__nv_bfloat16));
    }
    const std::size_t need = std::min(k_default_scratch_bytes, round_up(max_delta, std::size_t(256)) + k_blas_ws_bytes);
    if (need > 0 && local_arena.try_resize(need)) {
      work = local_arena.at(0);
      work_bytes = local_arena.capacity();
    }
  }
  for (const Factors& f : factors) {
    if (f.rank < 1 || !f.a || !f.b)
      throw std::runtime_error("lora fold: factors with rank " + std::to_string(f.rank) + " or no data");
    const int eff_rows = f.out_rows > 0 ? f.out_rows : rows;
    if (f.row_offset < 0 || eff_rows <= 0 || f.row_offset + eff_rows > rows)
      throw std::out_of_range("lora fold: row slice [" + std::to_string(f.row_offset) + ", " +
                              std::to_string(f.row_offset + eff_rows) + ") exceeds rows " + std::to_string(rows));
    float* dst = w + std::size_t(f.row_offset) * std::size_t(cols);
    if (try_fold_gemm(dst, f, eff_rows, cols, work, work_bytes, stream)) continue;
    patch<<<dim3(div_up(cols, tile), div_up(eff_rows, tile)), dim3(lanes, lanes), 0, stream>>>(
        dst, f.a, f.b, eff_rows, cols, f.rank, f.scale);
    CUDA_CHECK(cudaGetLastError());
  }
  if (local_arena.capacity() > 0) gpu::sync_setup(stream);
}

std::uint32_t seed_of(std::string_view key) {
  std::uint32_t crc = 0xFFFFFFFFu;
  for (const char byte : key) {
    crc ^= static_cast<unsigned char>(byte);
    for (int bit = 0; bit < 8; ++bit) crc = crc & 1 ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
  }
  return crc ^ 0xFFFFFFFFu;
}

}
