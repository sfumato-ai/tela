// Fold LoRAs into a weight at load, in flag order, with ComfyUI's BF16 patch roundings.
#include "core/check.h"
#include "core/math.h"
#include "lora/lora.h"

#include <stdexcept>
#include <string>

namespace h3::lora {
namespace {

constexpr int lanes = 16, per_lane = 4, tile = lanes * per_lane, chunk = 32, threads = lanes * lanes;

__device__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Tiled B*A patch matching ComfyUI LowVramPatch: round(round(w) + round(scale * round(B*A))) in BF16.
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

}  // namespace

void fold(float* w, int rows, int cols, std::span<const Factors> factors, cudaStream_t stream) {
  for (const Factors& f : factors) {
    if (f.rank < 1 || !f.a || !f.b) throw std::runtime_error("lora fold: factors with rank " + std::to_string(f.rank) + " or no data");
    patch<<<dim3(div_up(cols, tile), div_up(rows, tile)), dim3(lanes, lanes), 0, stream>>>(w, f.a, f.b, rows, cols, f.rank, f.scale);
    CUDA_CHECK(cudaGetLastError());
  }
}

std::uint32_t seed_of(std::string_view key) {
  // Reflected CRC-32 matching comfy.utils.string_to_seed.
  std::uint32_t crc = 0xFFFFFFFFu;
  for (const char byte : key) {
    crc ^= static_cast<unsigned char>(byte);
    for (int bit = 0; bit < 8; ++bit) crc = crc & 1 ? (crc >> 1) ^ 0xEDB88320u : crc >> 1;
  }
  return crc ^ 0xFFFFFFFFu;
}

}  // namespace h3::lora
