#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace tela::qwenimage::joint {

void gather(const __nv_bfloat16* text, const __nv_bfloat16* latents, const std::int32_t* source, int rows,
            int cols, __nv_bfloat16* out, cudaStream_t stream);

}
