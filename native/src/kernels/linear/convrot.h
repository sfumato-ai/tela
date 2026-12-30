#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tela::linear::convrot {

inline constexpr int k_group_size = 256;

void apply_256(const __nv_bfloat16* x, __nv_bfloat16* y, int rows, int cols, cudaStream_t stream);
void apply_256(const __nv_bfloat16* x, __half* y, int rows, int cols, cudaStream_t stream);
void apply_256(const float* x, float* y, int rows, int cols, cudaStream_t stream);

}  // namespace tela::linear::convrot
