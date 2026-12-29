#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace tela::qwenimage::modulation {

void widen(const __nv_bfloat16* block, const __nv_bfloat16* out, int hidden, float* block_out,
           float* out_out, cudaStream_t stream);

}
