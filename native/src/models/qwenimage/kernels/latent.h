#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace tela::qwenimage::latent {

void to_rows(const float* planar, int channels, int pixels, __nv_bfloat16* rows, cudaStream_t stream);

void to_planar(const float* rows, int channels, int pixels, float* planar, cudaStream_t stream);

}
