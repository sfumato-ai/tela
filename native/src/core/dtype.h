#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>

#ifndef TELA_BACKEND_VULKAN
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#endif

namespace tela {

struct BF16 {
  std::uint16_t bits = 0;
  constexpr BF16() noexcept = default;
  explicit constexpr BF16(std::uint16_t raw) noexcept : bits(raw) {}
};
static_assert(sizeof(BF16) == 2);
static_assert(std::is_trivially_copyable_v<BF16>);

struct FP16 {
  std::uint16_t bits = 0;
  constexpr FP16() noexcept = default;
  explicit constexpr FP16(std::uint16_t raw) noexcept : bits(raw) {}
};
static_assert(sizeof(FP16) == 2);
static_assert(std::is_trivially_copyable_v<FP16>);

#ifdef TELA_BACKEND_VULKAN
using BF16Elem = BF16;
using F16Elem = FP16;
using GpuStream = void*;
#else
using BF16Elem = __nv_bfloat16;
using F16Elem = __half;
using GpuStream = cudaStream_t;
#endif

namespace host_dtype {

inline std::uint32_t f32_bits(float x) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

inline float bits_f32(std::uint32_t u) noexcept {
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

inline float bf16_to_float(BF16 v) noexcept {
  return bits_f32(static_cast<std::uint32_t>(v.bits) << 16u);
}

inline BF16 float_to_bf16(float v) noexcept {
  const std::uint32_t u = f32_bits(v);
  if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
    return BF16(static_cast<std::uint16_t>((u >> 16u) | 0x0040u));
  }
  const std::uint32_t lsb = (u >> 16u) & 1u;
  return BF16(static_cast<std::uint16_t>((u + 0x7FFFu + lsb) >> 16u));
}

inline float fp16_to_float(FP16 v) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(v.bits) & 0x8000u) << 16u;
  const std::uint32_t exp = (static_cast<std::uint32_t>(v.bits) >> 10u) & 0x1Fu;
  const std::uint32_t mant = static_cast<std::uint32_t>(v.bits) & 0x03FFu;
  if (exp == 0u) {
    if (mant == 0u) return bits_f32(sign);
    return bits_f32(sign | f32_bits(static_cast<float>(mant) * (1.0f / 16777216.0f)));
  }
  if (exp == 31u) {
    return bits_f32(sign | 0x7F800000u | (mant << 13u));
  }
  return bits_f32(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

inline FP16 float_to_fp16(float v) noexcept {
  const std::uint32_t u = f32_bits(v);
  const std::uint32_t sign = (u >> 16u) & 0x8000u;
  const std::uint32_t exp = (u >> 23u) & 0xFFu;
  std::uint32_t mant = u & 0x007FFFFFu;
  if (exp == 255u) {
    if (mant != 0u) return FP16(static_cast<std::uint16_t>(sign | 0x7E00u));
    return FP16(static_cast<std::uint16_t>(sign | 0x7C00u));
  }
  const int new_exp = static_cast<int>(exp) - 112;
  if (new_exp >= 31) return FP16(static_cast<std::uint16_t>(sign | 0x7C00u));
  if (new_exp <= 0) {
    if (new_exp < -10) return FP16(static_cast<std::uint16_t>(sign));
    mant |= 0x00800000u;
    const std::uint32_t shift = static_cast<std::uint32_t>(14 - new_exp);
    const std::uint32_t half_bit = 1u << (shift - 1u);
    const std::uint32_t rem = mant & ((1u << shift) - 1u);
    std::uint32_t out = mant >> shift;
    if (rem > half_bit || (rem == half_bit && (out & 1u) != 0u)) ++out;
    return FP16(static_cast<std::uint16_t>(sign | out));
  }
  const std::uint32_t round_bits = mant & 0x1FFFu;
  std::uint32_t out = (static_cast<std::uint32_t>(new_exp) << 10u) | (mant >> 13u);
  if (round_bits > 0x1000u || (round_bits == 0x1000u && (out & 1u) != 0u)) ++out;
  return FP16(static_cast<std::uint16_t>(sign | out));
}

inline float e4m3_to_float(std::uint8_t code) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(code) & 0x80u) << 24u;
  const std::uint8_t c = static_cast<std::uint8_t>(code & 0x7Fu);
  if (c == 0x7Fu) return bits_f32(sign | 0x7FC00000u);
  const std::uint32_t exp = (c >> 3u) & 0xFu;
  const std::uint32_t mant = c & 0x7u;
  if (exp == 0u) return bits_f32(sign | f32_bits(static_cast<float>(mant) * (1.0f / 512.0f)));
  return bits_f32(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

}

}
