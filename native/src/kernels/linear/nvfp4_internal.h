#pragma once

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::linear::nvfp4::detail {

enum class EpilogueKind : std::uint8_t { Plain, Gate, DualSwiGLU };

void launch_gemm_120a(EpilogueKind epilogue, const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate,
                      cudaStream_t stream, Path path = Path::base);

}
