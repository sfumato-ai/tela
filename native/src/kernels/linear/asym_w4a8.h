#pragma once

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace tela::linear::asym_w4a8 {

inline constexpr int k_codebook_size = 16;
inline constexpr int k_w3_codebook_size = 8;
inline constexpr int k_default_group_size = 16;

inline constexpr bool valid_bits_cols(int bits, int cols) noexcept {
  if (cols <= 0) return false;
  if (bits == 4) return (cols % 32) == 0;
  if (bits == 3) return (cols % 64) == 0;
  return false;
}

inline constexpr int codebook_size_for_bits(int bits) noexcept {
  return (bits == 3) ? k_w3_codebook_size : k_codebook_size;
}

inline constexpr std::size_t packed_row_bytes(int cols, int bits) noexcept {
  return (static_cast<std::size_t>(cols) * static_cast<std::size_t>(bits)) / 8u;
}

// Exact IEEE FP8 E4M3FN -> FP32 decode (bias=7, subnormals handled, 0x7F/0xFF -> NaN); portable across sm_75..sm_120a.
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
float decode_e4m3fn_f32(std::uint8_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x80u) << 24;
  const std::uint32_t exp = (static_cast<std::uint32_t>(bits) >> 3) & 0x0Fu;
  const std::uint32_t man = static_cast<std::uint32_t>(bits) & 0x07u;
  std::uint32_t out_bits = 0u;
  if (exp == 0u) {
    if (man == 0u) {
      out_bits = sign;
    } else {
      const float val = static_cast<float>(man) * 0x1.0p-9f;
      return sign ? -val : val;
    }
  } else if (exp == 15u && man == 7u) {
    out_bits = sign | 0x7FC00000u;
  } else {
    out_bits = sign | ((exp + 120u) << 23) | (man << 20);
  }
#ifdef __CUDA_ARCH__
  return __uint_as_float(out_bits);
#else
  float out = 0.0f;
  std::memcpy(&out, &out_bits, sizeof(out));
  return out;
#endif
}

struct Weight {
  const std::uint8_t* codes = nullptr;
  const float* codebook = nullptr;
  const float* s_channel = nullptr;
  const std::uint8_t* s_rel = nullptr;
  int rows = 0;
  int cols = 0;
  int group_size = k_default_group_size;
  int convrot_groupsize = 256;
  bool is_sym_int4 = false;
  std::uint8_t bits = 4;
};
static_assert(std::is_trivially_copyable_v<Weight>);

std::size_t workspace_bytes(int m, const Weight& w) noexcept;

void unpack_to_i8(const std::uint8_t* codes, const float* codebook, const std::uint8_t* s_rel, std::int8_t* out_i8,
                  int total_rows, int cols, int group_size, int rows_per_expert, cudaStream_t stream, int bits = 4);

void unpack_sym_i4_to_i8(const std::uint8_t* codes, std::int8_t* out_i8, int total_rows, int cols, cudaStream_t stream);

void multiply_i8_bf16(const Coded& x, const std::int8_t* w_i8, const float* w_scale, int rows, __nv_bfloat16* y,
                      cudaStream_t stream);

void multiply(const __nv_bfloat16* x, int m, const Weight& w, __nv_bfloat16* y, void* workspace,
              std::size_t workspace_bytes, cudaStream_t stream);

}  // namespace tela::linear::asym_w4a8
