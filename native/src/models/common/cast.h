#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace tela::cast {

void narrow(const float* x, std::size_t count, __nv_bfloat16* out, cudaStream_t stream);

void widen(const __nv_bfloat16* x, std::size_t count, float* out, cudaStream_t stream);

}
