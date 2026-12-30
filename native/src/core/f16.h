#pragma once

#include <bit>
#include <cstdint>

namespace tela::f16 {

inline float to_f32(std::uint16_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
  const std::uint32_t exp = (bits >> 10) & 0x1Fu;
  const std::uint32_t mant = bits & 0x03FFu;
  if (exp == 0u) {
    if (mant == 0u) return std::bit_cast<float>(sign);
    std::uint32_t m = mant;
    std::uint32_t e = 127u - 14u;
    while ((m & 0x0400u) == 0u) {
      m <<= 1;
      --e;
    }
    m &= 0x03FFu;
    return std::bit_cast<float>(sign | (e << 23) | (m << 13));
  }
  if (exp == 0x1Fu) {
    const std::uint32_t f_mant = mant != 0u ? ((mant << 13) | 0x00400000u) : 0u;
    return std::bit_cast<float>(sign | 0x7F800000u | f_mant);
  }
  return std::bit_cast<float>(sign | ((exp + (127u - 15u)) << 23) | (mant << 13));
}

inline std::uint16_t from_f32(float value) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
  const std::uint32_t exp = (bits >> 23) & 0xFFu;
  const std::uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 0xFFu) {
    if (mant == 0u) return static_cast<std::uint16_t>(sign | 0x7C00u);
    const std::uint16_t nan_m = static_cast<std::uint16_t>((mant >> 13) | 0x0200u);
    return static_cast<std::uint16_t>(sign | 0x7C00u | nan_m);
  }
  const int unbiased = static_cast<int>(exp) - 127;
  if (unbiased > 15) return static_cast<std::uint16_t>(sign | 0x7C00u);
  if (unbiased >= -14) {
    const std::uint32_t h_exp = static_cast<std::uint32_t>(unbiased + 15);
    const std::uint32_t round_bit = 0x00001000u;
    const std::uint32_t sticky = mant & 0x00001FFFu;
    std::uint32_t h_mant = mant >> 13;
    if (sticky > round_bit || (sticky == round_bit && (h_mant & 1u) != 0u)) {
      ++h_mant;
      if (h_mant == 0x0400u) {
        h_mant = 0u;
        if (h_exp + 1u >= 0x1Fu) return static_cast<std::uint16_t>(sign | 0x7C00u);
        return static_cast<std::uint16_t>(sign | ((h_exp + 1u) << 10));
      }
    }
    return static_cast<std::uint16_t>(sign | (h_exp << 10) | h_mant);
  }
  if (unbiased < -25) return sign;
  const std::uint32_t full_mant = mant | 0x00800000u;
  const unsigned shift = static_cast<unsigned>(-14 - unbiased) + 13u;
  std::uint32_t h_mant = full_mant >> shift;
  const std::uint32_t rem_mask = (std::uint32_t{1} << shift) - 1u;
  const std::uint32_t half = std::uint32_t{1} << (shift - 1u);
  const std::uint32_t rem = full_mant & rem_mask;
  if (rem > half || (rem == half && (h_mant & 1u) != 0u)) ++h_mant;
  return static_cast<std::uint16_t>(sign | h_mant);
}

}  // namespace tela::f16
