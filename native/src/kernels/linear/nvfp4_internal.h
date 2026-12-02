#pragma once

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::linear::nvfp4::detail {

enum class EpilogueKind : std::uint8_t { plain, gate, dual_swiglu };

inline bool is_aligned_16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

void launch_gemm_120a(EpilogueKind epilogue, const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate,
                      cudaStream_t stream, Path path = Path::base);

}
