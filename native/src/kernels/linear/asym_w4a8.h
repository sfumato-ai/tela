#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace tela::linear::asym_w4a8 {

inline constexpr int k_codebook_size = 16;
inline constexpr int k_default_group_size = 16;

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
};
static_assert(std::is_trivially_copyable_v<Weight>);

std::size_t workspace_bytes(int m, const Weight& w) noexcept;

void dequantize_bf16(const Weight& w, __nv_bfloat16* out, cudaStream_t stream);

void multiply(const __nv_bfloat16* x, int m, const Weight& w, __nv_bfloat16* y, void* workspace,
              std::size_t workspace_bytes, cudaStream_t stream);

}  // namespace tela::linear::asym_w4a8
