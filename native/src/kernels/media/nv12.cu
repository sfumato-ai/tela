#include "kernels/media/nv12.h"

#include "core/check.h"
#include "core/math.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::kernels::media {
namespace {

constexpr float k_yr = 0.18258588f;
constexpr float k_yg = 0.61423059f;
constexpr float k_yb = 0.06200706f;

constexpr float k_ur4 = -0.0251609328f;
constexpr float k_ug4 = -0.0846429887f;
constexpr float k_ub4 = 0.1098039216f;

constexpr float k_vr4 = 0.1098039216f;
constexpr float k_vg4 = -0.0997355406f;
constexpr float k_vb4 = -0.0100683809f;

__device__ __forceinline__ std::uint8_t clamp_tv_u8(int value, int lo, int hi) {
  return static_cast<std::uint8_t>(value < lo ? lo : (value > hi ? hi : value));
}

__device__ __forceinline__ std::uint8_t rgb_to_y(int r, int g, int b) {
  const float y = fmaf(k_yr, static_cast<float>(r), fmaf(k_yg, static_cast<float>(g), fmaf(k_yb, static_cast<float>(b), 16.0f)));
  return clamp_tv_u8(__float2int_rn(y), 16, 235);
}

__device__ __forceinline__ std::uint8_t sum4_to_u(int sr, int sg, int sb) {
  const float u = fmaf(k_ur4, static_cast<float>(sr), fmaf(k_ug4, static_cast<float>(sg), fmaf(k_ub4, static_cast<float>(sb), 128.0f)));
  return clamp_tv_u8(__float2int_rn(u), 16, 240);
}

__device__ __forceinline__ std::uint8_t sum4_to_v(int sr, int sg, int sb) {
  const float v = fmaf(k_vr4, static_cast<float>(sr), fmaf(k_vg4, static_cast<float>(sg), fmaf(k_vb4, static_cast<float>(sb), 128.0f)));
  return clamp_tv_u8(__float2int_rn(v), 16, 240);
}

__device__ __forceinline__ std::uint32_t pack4(std::uint8_t a, std::uint8_t b, std::uint8_t c, std::uint8_t d) {
  return static_cast<std::uint32_t>(a) | (static_cast<std::uint32_t>(b) << 8) | (static_cast<std::uint32_t>(c) << 16) |
         (static_cast<std::uint32_t>(d) << 24);
}

__global__ __launch_bounds__(256) void rgb_u8_to_nv12_bt709_kernel(
    const std::uint8_t* __restrict__ src_rgb, int src_pitch_bytes, std::uint8_t* __restrict__ dst_y,
    std::uint8_t* __restrict__ dst_uv, int dst_pitch_bytes, int width, int height) {
  const int x = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 4;
  const int y = (static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.y) + static_cast<int>(threadIdx.y)) * 2;
  if (x >= width || y >= height) return;

  const std::uint8_t* row0 = src_rgb + static_cast<std::size_t>(y) * static_cast<std::size_t>(src_pitch_bytes) +
                             static_cast<std::size_t>(x) * 3;
  const std::uint8_t* row1 = row0 + static_cast<std::size_t>(src_pitch_bytes);
  std::uint8_t* y_row0 = dst_y + static_cast<std::size_t>(y) * static_cast<std::size_t>(dst_pitch_bytes) + x;
  std::uint8_t* y_row1 = y_row0 + static_cast<std::size_t>(dst_pitch_bytes);
  std::uint8_t* uv_row = dst_uv + static_cast<std::size_t>(y >> 1) * static_cast<std::size_t>(dst_pitch_bytes) + x;

  const bool fast_aligned =
      (x + 4 <= width) &&
      (((reinterpret_cast<std::uintptr_t>(row0) | reinterpret_cast<std::uintptr_t>(row1) |
         reinterpret_cast<std::uintptr_t>(y_row0) | reinterpret_cast<std::uintptr_t>(y_row1) |
         reinterpret_cast<std::uintptr_t>(uv_row)) &
        3u) == 0u);

  if (fast_aligned) {
    const auto* w0 = reinterpret_cast<const std::uint32_t*>(row0);
    const std::uint32_t a0 = __ldg(w0 + 0);
    const std::uint32_t a1 = __ldg(w0 + 1);
    const std::uint32_t a2 = __ldg(w0 + 2);

    const int r0 = static_cast<int>(a0 & 0xffu);
    const int g0 = static_cast<int>((a0 >> 8) & 0xffu);
    const int b0 = static_cast<int>((a0 >> 16) & 0xffu);
    const int r1 = static_cast<int>((a0 >> 24) & 0xffu);
    const int g1 = static_cast<int>(a1 & 0xffu);
    const int b1 = static_cast<int>((a1 >> 8) & 0xffu);
    const int r2 = static_cast<int>((a1 >> 16) & 0xffu);
    const int g2 = static_cast<int>((a1 >> 24) & 0xffu);
    const int b2 = static_cast<int>(a2 & 0xffu);
    const int r3 = static_cast<int>((a2 >> 8) & 0xffu);
    const int g3 = static_cast<int>((a2 >> 16) & 0xffu);
    const int b3 = static_cast<int>((a2 >> 24) & 0xffu);

    *reinterpret_cast<std::uint32_t*>(y_row0) =
        pack4(rgb_to_y(r0, g0, b0), rgb_to_y(r1, g1, b1), rgb_to_y(r2, g2, b2), rgb_to_y(r3, g3, b3));

    int sr0 = r0 + r1;
    int sg0 = g0 + g1;
    int sb0 = b0 + b1;
    int sr1 = r2 + r3;
    int sg1 = g2 + g3;
    int sb1 = b2 + b3;

    const auto* w1 = reinterpret_cast<const std::uint32_t*>(row1);
    const std::uint32_t c0 = __ldg(w1 + 0);
    const std::uint32_t c1 = __ldg(w1 + 1);
    const std::uint32_t c2 = __ldg(w1 + 2);

    const int q_r0 = static_cast<int>(c0 & 0xffu);
    const int q_g0 = static_cast<int>((c0 >> 8) & 0xffu);
    const int q_b0 = static_cast<int>((c0 >> 16) & 0xffu);
    const int q_r1 = static_cast<int>((c0 >> 24) & 0xffu);
    const int q_g1 = static_cast<int>(c1 & 0xffu);
    const int q_b1 = static_cast<int>((c1 >> 8) & 0xffu);
    const int q_r2 = static_cast<int>((c1 >> 16) & 0xffu);
    const int q_g2 = static_cast<int>((c1 >> 24) & 0xffu);
    const int q_b2 = static_cast<int>(c2 & 0xffu);
    const int q_r3 = static_cast<int>((c2 >> 8) & 0xffu);
    const int q_g3 = static_cast<int>((c2 >> 16) & 0xffu);
    const int q_b3 = static_cast<int>((c2 >> 24) & 0xffu);

    *reinterpret_cast<std::uint32_t*>(y_row1) =
        pack4(rgb_to_y(q_r0, q_g0, q_b0), rgb_to_y(q_r1, q_g1, q_b1), rgb_to_y(q_r2, q_g2, q_b2),
              rgb_to_y(q_r3, q_g3, q_b3));

    sr0 += q_r0 + q_r1;
    sg0 += q_g0 + q_g1;
    sb0 += q_b0 + q_b1;
    sr1 += q_r2 + q_r3;
    sg1 += q_g2 + q_g3;
    sb1 += q_b2 + q_b3;

    *reinterpret_cast<std::uint32_t*>(uv_row) =
        pack4(sum4_to_u(sr0, sg0, sb0), sum4_to_v(sr0, sg0, sb0), sum4_to_u(sr1, sg1, sb1), sum4_to_v(sr1, sg1, sb1));
    return;
  }

  for (int dx = 0; dx < 4 && x + dx < width; dx += 2) {
    const std::uint8_t* p0 = row0 + dx * 3;
    const std::uint8_t* p1 = row1 + dx * 3;
    const int r00 = __ldg(p0 + 0), g00 = __ldg(p0 + 1), b00 = __ldg(p0 + 2);
    const int r01 = __ldg(p0 + 3), g01 = __ldg(p0 + 4), b01 = __ldg(p0 + 5);
    const int r10 = __ldg(p1 + 0), g10 = __ldg(p1 + 1), b10 = __ldg(p1 + 2);
    const int r11 = __ldg(p1 + 3), g11 = __ldg(p1 + 4), b11 = __ldg(p1 + 5);

    y_row0[dx + 0] = rgb_to_y(r00, g00, b00);
    y_row0[dx + 1] = rgb_to_y(r01, g01, b01);
    y_row1[dx + 0] = rgb_to_y(r10, g10, b10);
    y_row1[dx + 1] = rgb_to_y(r11, g11, b11);

    const int sr = r00 + r01 + r10 + r11;
    const int sg = g00 + g01 + g10 + g11;
    const int sb = b00 + b01 + b10 + b11;
    uv_row[dx + 0] = sum4_to_u(sr, sg, sb);
    uv_row[dx + 1] = sum4_to_v(sr, sg, sb);
  }
}

}  // namespace

void rgb_u8_to_nv12_bt709(const std::uint8_t* src_rgb, int src_pitch_bytes, std::uint8_t* dst_nv12,
                          int dst_pitch_bytes, int width, int height, cudaStream_t stream) {
  TELA_CHECK(src_rgb != nullptr, "rgb_u8_to_nv12_bt709: null src_rgb");
  TELA_CHECK(dst_nv12 != nullptr, "rgb_u8_to_nv12_bt709: null dst_nv12");
  TELA_CHECK(width > 0 && height > 0, "rgb_u8_to_nv12_bt709: dimensions must be positive");
  TELA_CHECK((width & 1) == 0 && (height & 1) == 0, "rgb_u8_to_nv12_bt709: dimensions must be even");
  TELA_CHECK(src_pitch_bytes >= width * 3, "rgb_u8_to_nv12_bt709: src_pitch_bytes < width * 3");
  TELA_CHECK(dst_pitch_bytes >= width, "rgb_u8_to_nv12_bt709: dst_pitch_bytes < width");

  std::uint8_t* dst_uv = dst_nv12 + static_cast<std::size_t>(dst_pitch_bytes) * static_cast<std::size_t>(height);
  const dim3 block(32, 8);
  const dim3 grid(static_cast<unsigned>(div_up(width, 128)), static_cast<unsigned>(div_up(height, 16)));
  rgb_u8_to_nv12_bt709_kernel<<<grid, block, 0, stream>>>(src_rgb, src_pitch_bytes, dst_nv12, dst_uv, dst_pitch_bytes,
                                                          width, height);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::kernels::media
