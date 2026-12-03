#include "check.h"
#include "int8_oracle.h"
#include "models/text/layer.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int rows = 256;
constexpr int groups = 8;
constexpr int group_width = 16;
constexpr int cols = groups * group_width;
constexpr float global_scale = 0.5f;

int scale_index(int row, int group) {
  return (3 * (row / 128) + row / 32 + 5 * (row % 32) + 7 * (group / 4) + 3 * group) % 16;
}

int code(int row, int group, int lane) { return (row + 3 * group + lane) % 16; }

std::vector<std::uint8_t> pack_scales() {
  std::vector<std::uint8_t> scales;
  scales.reserve(rows * groups);
  for (int row_tile = 0; row_tile < rows; row_tile += 128)
    for (int group_tile = 0; group_tile < groups; group_tile += 4)
      for (int row_lane = 0; row_lane < 32; ++row_lane)
        for (int row_quad = 0; row_quad < 4; ++row_quad)
          for (int group_lane = 0; group_lane < 4; ++group_lane)
            scales.push_back(0x30 + scale_index(row_tile + 32 * row_quad + row_lane, group_tile + group_lane));
  return scales;
}

void check_unpack() {
  std::vector<std::uint8_t> codes;
  codes.reserve(rows * cols / 2);
  for (int row = 0; row < rows; ++row)
    for (int group = 0; group < groups; ++group)
      for (int lane = 0; lane < group_width; lane += 2)
        codes.push_back((code(row, group, lane) << 4) | code(row, group, lane + 1));

  const oracle::Buffer<std::uint8_t> codes_dev(codes), scales_dev(pack_scales());
  const oracle::Buffer<float> global_dev(std::vector<float>{global_scale});
  const oracle::Buffer<__nv_bfloat16> out_dev(rows * cols);
  h3::text_encoder::unpack_nvfp4_to_bf16(codes_dev.pointer, scales_dev.pointer, global_dev.pointer,
                                        rows, cols, out_dev.pointer, nullptr);

  constexpr std::array<float, 16> e2m1{0, 0.5f, 1, 1.5f, 2, 3, 4, 6, 0, -0.5f, -1, -1.5f, -2, -3, -4, -6};
  const auto actual = out_dev.download();
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) {
      const int group = col / group_width;
      const int index = scale_index(row, group);
      const float scale = (1.0f + (index % 8) * 0.125f) * (index < 8 ? 0.5f : 1.0f);
      const float expected = e2m1[code(row, group, col % group_width)] * scale * global_scale;
      check::require(__bfloat162float(actual[row * cols + col]) == expected,
                     "NVFP4 unpack mismatch at row " + std::to_string(row) + ", column " + std::to_string(col));
    }
  }
}

void check_swiglu() {
  const std::vector<__nv_bfloat16> gate{1.0f, -2.0f, 3.0f, 4.0f, -3.0f, 0.75f, -0.5f, 2.0f};
  const std::vector<__nv_bfloat16> up{2.0f, 3.0f, -0.5f, 1.5f, -2.0f, 1.0f, -4.0f, 2.5f};
  const std::vector<__nv_bfloat16> scale{1.5f, 0.625f, 1.75f, 0.875f};
  const oracle::Buffer<__nv_bfloat16> gate_dev(gate), up_dev(up), scale_dev(scale);
  h3::text_encoder::swiglu_bf16(gate_dev.pointer, up_dev.pointer, scale_dev.pointer, 2, 4, nullptr);
  const auto actual = gate_dev.download();
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const float g = __bfloat162float(gate[i]);
    const float u = __bfloat162float(up[i]);
    const auto swiglu = __float2bfloat16_rn(g / (1.0f + std::exp(-g)) * u);
    const auto expected = __float2bfloat16_rn(__bfloat162float(swiglu) * __bfloat162float(scale[i % scale.size()]));
    check::require(__bfloat162float(actual[i]) == __bfloat162float(expected),
                   "SwiGLU with AWQ scale mismatch at index " + std::to_string(i));
  }
}

}

int main() {
  return check::run("text_encoder_nvfp4", [] {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) throw check::Skip{"no CUDA device"};
    check_unpack();
    check_swiglu();
  });
}
