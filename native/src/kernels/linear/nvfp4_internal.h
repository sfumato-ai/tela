#pragma once

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::linear::nvfp4 {

std::size_t weight_bytes(int rows, int cols, bool has_smooth, int rank);
Weight place_weight(void* memory, int rows, int cols, int hadamard, bool has_smooth, int rank);
std::size_t coded_bytes(Input input, int rows, int cols, Path path, int rank);

Coded quantize(Input input, const __nv_bfloat16* x, int rows, int cols, const Weight& w, void* memory,
               cudaStream_t stream, Path path = Path::base);
Coded quantize_norm(const Norm& norm, __nv_bfloat16* x, int begin, int rows, int cols, const Weight& w, void* memory,
                    __nv_bfloat16* norm_out, cudaStream_t stream, Path path = Path::base);

void project_lora_down(const __nv_bfloat16* x_bf16, const Weight& w, int rows, __nv_bfloat16* lora_t,
                       cudaStream_t stream);
void fold_smooth_lora_down(const __nv_bfloat16* lora_down_raw, const __nv_bfloat16* smooth_scale,
                           __nv_bfloat16* lora_down_eff, int rank, int cols, cudaStream_t stream);
void calibrate_weight(const float* w, const __nv_bfloat16* x_rms, const Weight& out, cudaStream_t stream,
                      __nv_bfloat16* lora_down_raw_out);

std::size_t swiglu_quantize_a8_scratch_bytes(int rows, int fc2_cols, int fc2_rank = 0);
Coded multiply_swiglu_quantize_a8(const Coded& x, const Weight& fc1, const Weight& fc2, void* fc2_codes_mem,
                                  void* scratch_f32, cudaStream_t stream);

namespace detail {

enum class EpilogueKind : std::uint8_t { plain, gate, dual_swiglu };

inline bool is_aligned_16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; }

void launch_gemm_120a(EpilogueKind epilogue, const Coded& x, const Weight& w, __nv_bfloat16* y, Gate gate,
                      cudaStream_t stream, Path path = Path::base);

void launch_swiglu_quantize_a8_120a(const Coded& x, const Weight& fc1, const Weight& fc2, std::uint8_t* fc2_codes,
                                    std::uint16_t* fc2_s_x, int fc2_s_stride, float* fc2_lora_t_f32,
                                    __nv_bfloat16* fc2_lora_t, cudaStream_t stream);

}

}
