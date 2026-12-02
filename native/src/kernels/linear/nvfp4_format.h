#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define H3_NVFP4_HD __host__ __device__ __forceinline__
#else
#define H3_NVFP4_HD inline
#endif

#if defined(__CUDA_ARCH__)
#define H3_NVFP4_UNROLL _Pragma("unroll")
#else
#define H3_NVFP4_UNROLL
#endif

namespace h3::linear::nvfp4 {

inline constexpr int k_block_elems = 16;
inline constexpr int k_mxfp8_block = 32;
inline constexpr int k_mma_k = 64;
inline constexpr float k_e2m1_max = 6.0f;
inline constexpr float k_ue4m3_max = 448.0f;
inline constexpr float k_scale_min = 1e-12f;

H3_NVFP4_HD std::uint32_t float_to_bits(float x) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(x);
#else
  std::uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
#endif
}

H3_NVFP4_HD float bits_to_float(std::uint32_t u) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  float x = 0.0f;
  std::memcpy(&x, &u, sizeof(x));
  return x;
#endif
}

H3_NVFP4_HD float decode_e2m1(std::uint8_t code) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(code) & 0x8u) << 28;
  const std::uint32_t mag = static_cast<std::uint32_t>(code) & 0x7u;
  const std::uint32_t exp = mag >> 1;
  const std::uint32_t mant = mag & 1u;
  const std::uint32_t bits =
      exp == 0u ? (mant ? 0x3f000000u : 0u) : (((exp + 126u) << 23) | (mant << 22));
  return bits_to_float(sign | bits);
}

H3_NVFP4_HD std::uint8_t encode_e2m1(float x) {
  const std::uint32_t bits = float_to_bits(x);
  const std::uint8_t sign = static_cast<std::uint8_t>((bits >> 28) & 0x8u);
  const float a = bits_to_float(bits & 0x7fffffffu);
  if (!(a >= 0.0f)) return sign;
  std::uint8_t mag = 7u;
  if (a <= 0.25f) mag = 0u;
  else if (a < 0.75f) mag = 1u;
  else if (a <= 1.25f) mag = 2u;
  else if (a < 1.75f) mag = 3u;
  else if (a <= 2.5f) mag = 4u;
  else if (a < 3.5f) mag = 5u;
  else if (a <= 5.0f) mag = 6u;
  return static_cast<std::uint8_t>(sign | mag);
}

H3_NVFP4_HD std::uint8_t pack_e2m1_pair(std::uint8_t lo, std::uint8_t hi) {
  return static_cast<std::uint8_t>((lo & 0xFu) | ((hi & 0xFu) << 4));
}

H3_NVFP4_HD std::uint8_t unpack_e2m1_lo(std::uint8_t byte) { return static_cast<std::uint8_t>(byte & 0xFu); }

H3_NVFP4_HD std::uint8_t unpack_e2m1_hi(std::uint8_t byte) { return static_cast<std::uint8_t>((byte >> 4) & 0xFu); }

H3_NVFP4_HD float decode_ue4m3(std::uint8_t code) {
  const std::uint8_t c = static_cast<std::uint8_t>(code & 0x7Fu);
  if (c == 0x7Fu) return bits_to_float(0x7fc00000u);
  const std::uint32_t exp = (c >> 3) & 0xFu;
  const std::uint32_t mant = c & 0x7u;
  if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
  return bits_to_float(((exp + 120u) << 23) | (mant << 20));
}

H3_NVFP4_HD std::uint8_t encode_ue4m3(float x) {
  if (!(x > 0.0f)) return 0u;
  if (x >= k_ue4m3_max) return 0x7Eu;
  const std::uint32_t bits = float_to_bits(x);
  const int fp32_exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
  if (fp32_exp < -6) {
    const float u = x * 512.0f;
    int q = static_cast<int>(u);
    const float frac = u - static_cast<float>(q);
    if (frac > 0.5f || (frac == 0.5f && (q & 1))) ++q;
    return static_cast<std::uint8_t>(q);
  }
  const std::uint32_t fp32_mant = bits & 0x7FFFFFu;
  const std::uint32_t m3 = fp32_mant >> 20;
  const std::uint32_t rem = fp32_mant & 0xFFFFFu;
  const std::uint32_t round_up = (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) ? 1u : 0u;
  std::uint32_t out = (static_cast<std::uint32_t>(fp32_exp + 7) << 3) | m3;
  out += round_up;
  return static_cast<std::uint8_t>(out > 0x7Eu ? 0x7Eu : out);
}

H3_NVFP4_HD float decode_e4m3(std::uint8_t code) {
  const float mag = decode_ue4m3(static_cast<std::uint8_t>(code & 0x7Fu));
  return (code & 0x80u) ? -mag : mag;
}

H3_NVFP4_HD std::uint8_t encode_e4m3(float x) {
  const std::uint32_t bits = float_to_bits(x);
  const std::uint8_t sign = static_cast<std::uint8_t>((bits >> 24) & 0x80u);
  const float a = bits_to_float(bits & 0x7FFFFFFFu);
  return static_cast<std::uint8_t>(sign | encode_ue4m3(a));
}

H3_NVFP4_HD std::uint8_t encode_ue8m0_ceil(float x) {
  if (!(x > 0.0f)) return 127u;
  const std::uint32_t bits = float_to_bits(x);
  const std::uint32_t exp = (bits >> 23) & 0xFFu;
  const std::uint32_t mant = bits & 0x7FFFFFu;
  if (exp == 0u) return (mant > 0x400000u) ? 1u : 0u;
  const std::uint32_t e = exp + (mant != 0u ? 1u : 0u);
  return static_cast<std::uint8_t>(e > 254u ? 254u : e);
}

H3_NVFP4_HD float decode_ue8m0(std::uint8_t e) {
  if (e == 255u) return bits_to_float(0x7fc00000u);
  if (e == 0u) return bits_to_float(0x00400000u);
  return bits_to_float(static_cast<std::uint32_t>(e) << 23);
}

H3_NVFP4_HD std::uint32_t pack_sf4(std::uint8_t s0, std::uint8_t s1, std::uint8_t s2, std::uint8_t s3) {
  return static_cast<std::uint32_t>(s0) | (static_cast<std::uint32_t>(s1) << 8) |
         (static_cast<std::uint32_t>(s2) << 16) | (static_cast<std::uint32_t>(s3) << 24);
}

// SM120 m16n8k64 scale_vec::4X (tidA=0, tidB=0): A row = (lane>>2) + (lane&1)*8, B row = lane>>2.
H3_NVFP4_HD int sf_a_row(int lane) { return (lane >> 2) + (lane & 1) * 8; }
H3_NVFP4_HD int sf_b_row(int lane) { return lane >> 2; }

H3_NVFP4_HD void hadamard16(float (&v)[16]) {
  H3_NVFP4_UNROLL
  for (int i = 0; i < 16; i += 2) {
    const float a = v[i], b = v[i + 1];
    v[i] = a + b;
    v[i + 1] = a - b;
  }
  H3_NVFP4_UNROLL
  for (int i = 0; i < 16; i += 4) {
    H3_NVFP4_UNROLL
    for (int j = 0; j < 2; ++j) {
      const float a = v[i + j], b = v[i + j + 2];
      v[i + j] = a + b;
      v[i + j + 2] = a - b;
    }
  }
  H3_NVFP4_UNROLL
  for (int i = 0; i < 16; i += 8) {
    H3_NVFP4_UNROLL
    for (int j = 0; j < 4; ++j) {
      const float a = v[i + j], b = v[i + j + 4];
      v[i + j] = a + b;
      v[i + j + 4] = a - b;
    }
  }
  H3_NVFP4_UNROLL
  for (int j = 0; j < 8; ++j) {
    const float a = v[j], b = v[j + 8];
    v[j] = (a + b) * 0.25f;
    v[j + 8] = (a - b) * 0.25f;
  }
}

H3_NVFP4_HD std::uint8_t choose_sf_4over6(const float (&v)[16], float blk_max, float s2) {
  const std::uint8_t sf6 = encode_ue4m3(blk_max / (k_e2m1_max * s2));
  const std::uint8_t sf4 = encode_ue4m3(blk_max / (4.0f * s2));
  if (sf4 == sf6) return sf6;
  auto block_mse = [&](std::uint8_t sf) {
    const float eff = decode_ue4m3(sf) * s2;
    const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
    float mse = 0.0f;
    H3_NVFP4_UNROLL
    for (int j = 0; j < k_block_elems; ++j) {
      const float d = decode_e2m1(encode_e2m1(v[j] * inv)) * eff - v[j];
      mse += d * d;
    }
    return mse;
  };
  return (block_mse(sf4) < block_mse(sf6)) ? sf4 : sf6;
}

H3_NVFP4_HD std::uint8_t choose_sf_weighted(const float (&v)[16], const float (&a_sq)[16], float blk_max, float s2) {
  constexpr float k_divs[3] = {6.0f, 5.0f, 4.0f};
  std::uint8_t best_sf = encode_ue4m3(blk_max / (k_e2m1_max * s2));
  float best_err = 3.4e38f;
  std::uint8_t tried[3] = {0u, 0u, 0u};
  int n_tried = 0;
  H3_NVFP4_UNROLL
  for (int c = 0; c < 3; ++c) {
    const std::uint8_t sf = encode_ue4m3(blk_max / (k_divs[c] * s2));
    bool seen = false;
    for (int t = 0; t < n_tried; ++t) {
      if (tried[t] == sf) seen = true;
    }
    if (seen) continue;
    tried[n_tried++] = sf;
    const float eff = decode_ue4m3(sf) * s2;
    const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
    float err = 0.0f;
    H3_NVFP4_UNROLL
    for (int j = 0; j < k_block_elems; ++j) {
      const float d = decode_e2m1(encode_e2m1(v[j] * inv)) * eff - v[j];
      err += a_sq[j] * d * d;
    }
    if (err < best_err) {
      best_err = err;
      best_sf = sf;
    }
  }
  return best_sf;
}

H3_NVFP4_HD int scale_row_stride(int rows) { return (rows + 3) & ~3; }
H3_NVFP4_HD int mxfp8_scale_stride(int rows) { return (rows + 7) & ~7; }
H3_NVFP4_HD int scale_k64_count(int cols) { return (cols + k_mma_k - 1) / k_mma_k; }

inline void pack_scales_host(const std::uint8_t* linear, std::uint8_t* packed, int rows, int cols) {
  const int blocks = cols / k_block_elems;
  const int k64 = scale_k64_count(cols);
  const int stride = scale_row_stride(rows);
  auto* dst = reinterpret_cast<std::uint32_t*>(packed);
  std::memset(dst, 0, std::size_t(k64) * stride * sizeof(std::uint32_t));
  for (int r = 0; r < rows; ++r) {
    const std::uint8_t* row_src = linear + std::size_t(r) * blocks;
    for (int k = 0; k < k64; ++k) {
      const int b0 = k * 4;
      const std::uint8_t s0 = (b0 + 0 < blocks) ? row_src[b0 + 0] : 0u;
      const std::uint8_t s1 = (b0 + 1 < blocks) ? row_src[b0 + 1] : 0u;
      const std::uint8_t s2 = (b0 + 2 < blocks) ? row_src[b0 + 2] : 0u;
      const std::uint8_t s3 = (b0 + 3 < blocks) ? row_src[b0 + 3] : 0u;
      dst[std::size_t(k) * stride + r] = pack_sf4(s0, s1, s2, s3);
    }
  }
}

inline void unpack_scales_host(const std::uint8_t* packed, std::uint8_t* linear, int rows, int cols) {
  const int blocks = cols / k_block_elems;
  const int k64 = scale_k64_count(cols);
  const int stride = scale_row_stride(rows);
  const auto* src = reinterpret_cast<const std::uint32_t*>(packed);
  for (int r = 0; r < rows; ++r) {
    std::uint8_t* row_dst = linear + std::size_t(r) * blocks;
    for (int k = 0; k < k64; ++k) {
      const std::uint32_t w = src[std::size_t(k) * stride + r];
      const int b0 = k * 4;
      for (int j = 0; j < 4 && b0 + j < blocks; ++j)
        row_dst[b0 + j] = static_cast<std::uint8_t>((w >> (8 * j)) & 0xFFu);
    }
  }
}

inline float compute_global_scale(const float* data, std::size_t count, bool use_hadamard16 = false) {
  float max_abs = 0.0f;
  if (!use_hadamard16) {
    for (std::size_t i = 0; i < count; ++i) max_abs = std::max(max_abs, std::fabs(data[i]));
  } else {
    for (std::size_t i = 0; i < count; i += k_block_elems) {
      float v[k_block_elems];
      for (int j = 0; j < k_block_elems; ++j) v[j] = data[i + j];
      hadamard16(v);
      for (int j = 0; j < k_block_elems; ++j) max_abs = std::max(max_abs, std::fabs(v[j]));
    }
  }
  if (!(max_abs > 0.0f)) return 1.0f;
  return std::max(max_abs / (k_e2m1_max * k_ue4m3_max), k_scale_min);
}

inline void quantize_host(const float* src, int rows, int cols, std::uint8_t* codes, std::uint8_t* block_scales,
                          float* global_scale, bool use_hadamard16 = false, bool search_4over6 = false) {
  const std::size_t total = std::size_t(rows) * cols;
  const float s2 = compute_global_scale(src, total, use_hadamard16);
  *global_scale = s2;
  const int blocks_per_row = cols / k_block_elems;
  const int k_bytes = cols / 2;
  for (int r = 0; r < rows; ++r) {
    const float* row_src = src + std::size_t(r) * cols;
    std::uint8_t* row_codes = codes + std::size_t(r) * k_bytes;
    std::uint8_t* row_scales = block_scales + std::size_t(r) * blocks_per_row;
    for (int b = 0; b < blocks_per_row; ++b) {
      float v[k_block_elems];
      for (int j = 0; j < k_block_elems; ++j) v[j] = row_src[std::size_t(b) * k_block_elems + j];
      if (use_hadamard16) hadamard16(v);
      float blk_max = 0.0f;
      for (int j = 0; j < k_block_elems; ++j) blk_max = std::max(blk_max, std::fabs(v[j]));
      const std::uint8_t sf_code = search_4over6 ? choose_sf_4over6(v, blk_max, s2)
                                                 : encode_ue4m3(blk_max / (k_e2m1_max * s2));
      row_scales[b] = sf_code;
      const float eff = decode_ue4m3(sf_code) * s2;
      const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
      for (int j = 0; j < k_block_elems; j += 2) {
        const std::uint8_t lo = encode_e2m1(v[j] * inv);
        const std::uint8_t hi = encode_e2m1(v[j + 1] * inv);
        row_codes[b * 8 + (j >> 1)] = pack_e2m1_pair(lo, hi);
      }
    }
  }
}

inline void quantize_rows_host(const float* src, int rows, int cols, std::uint8_t* codes, std::uint8_t* block_scales,
                               float* row_global_scales, bool use_hadamard16 = false, bool search_4over6 = false) {
  const int blocks_per_row = cols / k_block_elems;
  const int k_bytes = cols / 2;
  for (int r = 0; r < rows; ++r) {
    const float* row_src = src + std::size_t(r) * cols;
    const float s2 = compute_global_scale(row_src, static_cast<std::size_t>(cols), use_hadamard16);
    row_global_scales[r] = s2;
    std::uint8_t* row_codes = codes + std::size_t(r) * k_bytes;
    std::uint8_t* row_scales = block_scales + std::size_t(r) * blocks_per_row;
    for (int b = 0; b < blocks_per_row; ++b) {
      float v[k_block_elems];
      for (int j = 0; j < k_block_elems; ++j) v[j] = row_src[std::size_t(b) * k_block_elems + j];
      if (use_hadamard16) hadamard16(v);
      float blk_max = 0.0f;
      for (int j = 0; j < k_block_elems; ++j) blk_max = std::max(blk_max, std::fabs(v[j]));
      const std::uint8_t sf_code = search_4over6 ? choose_sf_4over6(v, blk_max, s2)
                                                 : encode_ue4m3(blk_max / (k_e2m1_max * s2));
      row_scales[b] = sf_code;
      const float eff = decode_ue4m3(sf_code) * s2;
      const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
      for (int j = 0; j < k_block_elems; j += 2) {
        const std::uint8_t lo = encode_e2m1(v[j] * inv);
        const std::uint8_t hi = encode_e2m1(v[j + 1] * inv);
        row_codes[b * 8 + (j >> 1)] = pack_e2m1_pair(lo, hi);
      }
    }
  }
}

inline void dequantize_host(const std::uint8_t* codes, const std::uint8_t* block_scales, float global_scale, int rows,
                            int cols, float* dst, bool use_hadamard16 = false) {
  const int blocks_per_row = cols / k_block_elems;
  const int k_bytes = cols / 2;
  for (int r = 0; r < rows; ++r) {
    const std::uint8_t* row_codes = codes + std::size_t(r) * k_bytes;
    const std::uint8_t* row_scales = block_scales + std::size_t(r) * blocks_per_row;
    float* row_dst = dst + std::size_t(r) * cols;
    for (int b = 0; b < blocks_per_row; ++b) {
      const float eff = decode_ue4m3(row_scales[b]) * global_scale;
      float v[k_block_elems];
      for (int j = 0; j < k_block_elems; j += 2) {
        const std::uint8_t byte = row_codes[b * 8 + (j >> 1)];
        v[j] = decode_e2m1(unpack_e2m1_lo(byte)) * eff;
        v[j + 1] = decode_e2m1(unpack_e2m1_hi(byte)) * eff;
      }
      if (use_hadamard16) hadamard16(v);
      for (int j = 0; j < k_block_elems; ++j) row_dst[b * k_block_elems + j] = v[j];
    }
  }
}

inline void gemm_reference_host(const std::uint8_t* qx, const std::uint8_t* sx, const float* sx2,
                                const std::uint8_t* qw, const std::uint8_t* sw, float sw2, int m, int n, int k,
                                double* y_out) {
  const int blocks = k / k_block_elems;
  const int k_bytes = k / 2;
  for (int mi = 0; mi < m; ++mi) {
    const std::uint8_t* x_row = qx + std::size_t(mi) * k_bytes;
    const std::uint8_t* xs_row = sx + std::size_t(mi) * blocks;
    const double g_scale = double(sx2[mi]) * double(sw2);
    for (int ni = 0; ni < n; ++ni) {
      const std::uint8_t* w_row = qw + std::size_t(ni) * k_bytes;
      const std::uint8_t* ws_row = sw + std::size_t(ni) * blocks;
      double acc = 0.0;
      for (int b = 0; b < blocks; ++b) {
        double dot = 0.0;
        for (int j = 0; j < 8; ++j) {
          const std::uint8_t xb = x_row[b * 8 + j];
          const std::uint8_t wb = w_row[b * 8 + j];
          dot += double(decode_e2m1(unpack_e2m1_lo(xb))) * double(decode_e2m1(unpack_e2m1_lo(wb)));
          dot += double(decode_e2m1(unpack_e2m1_hi(xb))) * double(decode_e2m1(unpack_e2m1_hi(wb)));
        }
        acc += dot * double(decode_ue4m3(xs_row[b])) * double(decode_ue4m3(ws_row[b]));
      }
      y_out[std::size_t(mi) * n + ni] = acc * g_scale;
    }
  }
}

inline void quantize_mxfp8_rows_host(const float* src, int rows, int cols, std::uint8_t* codes,
                                     std::uint8_t* block_scales, bool use_hadamard16 = false) {
  const int blocks32 = cols / k_mxfp8_block;
  for (int r = 0; r < rows; ++r) {
    const float* row_src = src + std::size_t(r) * cols;
    std::uint8_t* row_codes = codes + std::size_t(r) * cols;
    std::uint8_t* row_scales = block_scales + std::size_t(r) * blocks32;
    for (int b = 0; b < blocks32; ++b) {
      float v0[k_block_elems], v1[k_block_elems];
      for (int j = 0; j < k_block_elems; ++j) {
        v0[j] = row_src[std::size_t(b) * k_mxfp8_block + j];
        v1[j] = row_src[std::size_t(b) * k_mxfp8_block + k_block_elems + j];
      }
      if (use_hadamard16) {
        hadamard16(v0);
        hadamard16(v1);
      }
      float blk_max = 0.0f;
      for (int j = 0; j < k_block_elems; ++j) {
        blk_max = std::max(blk_max, std::fabs(v0[j]));
        blk_max = std::max(blk_max, std::fabs(v1[j]));
      }
      std::uint8_t sf = 127u;
      float inv = 0.0f;
      if (blk_max > 0.0f) {
        sf = encode_ue8m0_ceil(std::max(blk_max * (1.0f / k_ue4m3_max), bits_to_float(0x00400000u)));
        inv = decode_ue8m0(static_cast<std::uint8_t>(254u - sf));
      }
      row_scales[b] = sf;
      for (int j = 0; j < k_block_elems; ++j) {
        row_codes[std::size_t(b) * k_mxfp8_block + j] = encode_e4m3(v0[j] * inv);
        row_codes[std::size_t(b) * k_mxfp8_block + k_block_elems + j] = encode_e4m3(v1[j] * inv);
      }
    }
  }
}

inline void gemm_a8_reference_host(const std::uint8_t* qx, const std::uint8_t* sx, const std::uint8_t* qw,
                                   const std::uint8_t* sw, float sw2, int m, int n, int k, double* y_out) {
  const int blocks32 = k / k_mxfp8_block;
  const int blocks16 = k / k_block_elems;
  const int k_bytes = k / 2;
  for (int mi = 0; mi < m; ++mi) {
    const std::uint8_t* x_row = qx + std::size_t(mi) * k;
    const std::uint8_t* xs_row = sx + std::size_t(mi) * blocks32;
    for (int ni = 0; ni < n; ++ni) {
      const std::uint8_t* w_row = qw + std::size_t(ni) * k_bytes;
      const std::uint8_t* ws_row = sw + std::size_t(ni) * blocks16;
      double acc = 0.0;
      for (int b32 = 0; b32 < blocks32; ++b32) {
        const double sx_f = double(decode_ue8m0(xs_row[b32]));
        const float f0 = decode_ue4m3(ws_row[b32 * 2]);
        const float f1 = decode_ue4m3(ws_row[b32 * 2 + 1]);
        const float fmax = std::max(f0, f1);
        if (!(fmax > 0.0f)) continue;
        const std::uint8_t e_sh =
            encode_ue8m0_ceil(std::max(fmax * (k_e2m1_max / k_ue4m3_max), bits_to_float(0x00400000u)));
        const float inv_sh = decode_ue8m0(static_cast<std::uint8_t>(254u - e_sh));
        const double sw_sh = double(decode_ue8m0(e_sh));
        const float m_arr[2] = {f0 * inv_sh, f1 * inv_sh};
        double dot = 0.0;
        for (int h = 0; h < 2; ++h) {
          const int b16 = b32 * 2 + h;
          const float mh = m_arr[h];
          for (int j = 0; j < 8; ++j) {
            const std::uint8_t wb = w_row[b16 * 8 + j];
            const int col = b16 * 16 + 2 * j;
            const float w0 = decode_e4m3(encode_e4m3(decode_e2m1(unpack_e2m1_lo(wb)) * mh));
            const float w1 = decode_e4m3(encode_e4m3(decode_e2m1(unpack_e2m1_hi(wb)) * mh));
            dot += double(decode_e4m3(x_row[col])) * double(w0);
            dot += double(decode_e4m3(x_row[col + 1])) * double(w1);
          }
        }
        acc += dot * sx_f * sw_sh;
      }
      y_out[std::size_t(mi) * n + ni] = acc * double(sw2);
    }
  }
}

}

#undef H3_NVFP4_HD
#undef H3_NVFP4_UNROLL
