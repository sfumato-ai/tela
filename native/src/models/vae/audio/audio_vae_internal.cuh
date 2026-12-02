#pragma once

#include "kernels/linear/blas.h"
#include "models/vae/audio/audio_vae.h"

#include <cstddef>
#include <cstdint>

namespace h3::audio_vae {

inline constexpr int k_block = 256;
inline constexpr int k_halo = 32;
inline constexpr std::size_t k_workspace_bytes = std::size_t(32) << 20;
inline constexpr std::size_t k_weights_align_bytes = 256;
inline constexpr std::uint32_t k_gemm_align_bytes = 16;

struct Act {
  float* data = nullptr;
  int rows = 0, cols = 0, pad = 0;
  __host__ __device__ float* at(int stream, int row = 0) const {
    return data + (std::size_t(pad) + std::size_t(stream) * (rows + pad) + row) * cols;
  }
  std::size_t stride() const { return std::size_t(rows + pad) * cols; }
  std::size_t floats() const { return (std::size_t(streams) * rows + 3 * std::size_t(pad)) * cols; }
};

inline cublasComputeType_t compute(Math math) {
  return math == Math::tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
}

inline void convolve(const float* device, Math math, void* workspace, const Layer& layer, const Act& x, int stride,
                     int dilation, int pad, const Act& y, bool accumulate, cudaStream_t stream) {
  for (int tap = 0; tap < layer.taps; ++tap) {
    linear::dense_gemm({.w = device + layer.weight + std::size_t(tap) * layer.out * layer.in,
                        .x = x.at(0) + std::ptrdiff_t(tap * dilation - pad) * x.cols,
                        .y = y.at(0),
                        .bias = tap == 0 ? device + layer.bias : nullptr,
                        .m = y.rows,
                        .n = layer.out,
                        .k = layer.in,
                        .compute = compute(math),
                        .ldx = std::int64_t(stride) * x.cols,
                        .stride_x = std::int64_t(x.stride()),
                        .ldy = y.cols,
                        .stride_y = std::int64_t(y.stride()),
                        .batches = streams,
                        .beta = tap > 0 || accumulate ? 1.f : 0.f,
                        .min_align = k_gemm_align_bytes,
                        .workspace = workspace,
                        .workspace_bytes = k_workspace_bytes},
                       stream);
  }
}

}
