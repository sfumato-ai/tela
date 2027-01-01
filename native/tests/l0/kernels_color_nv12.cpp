#include "common/color_nv12_oracle.h"
#include "common/l0_harness.h"
#include "common/test_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "kernels/media/nv12.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace tela;

namespace {

constexpr std::uint8_t k_canary = 0xA5u;

void run_shape_case(int width, int height, int src_pitch, int dst_pitch, cudaStream_t stream) {
  const std::size_t src_bytes = static_cast<std::size_t>(src_pitch) * static_cast<std::size_t>(height);
  const int nv12_rows = height + height / 2;
  const std::size_t dst_bytes = static_cast<std::size_t>(dst_pitch) * static_cast<std::size_t>(nv12_rows);

  std::vector<std::uint8_t> host_src(src_bytes, 0x3Cu);
  std::uint32_t rng = 0x9E3779B9u ^ static_cast<std::uint32_t>(width * 31 + height * 17 + dst_pitch);
  for (int y = 0; y < height; ++y) {
    std::uint8_t* row = host_src.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(src_pitch);
    for (int x = 0; x < width; ++x) {
      if (y < 4 && x < 4) {
        row[x * 3 + 0] = 0;
        row[x * 3 + 1] = 0;
        row[x * 3 + 2] = 0;
      } else if (y < 4 && x < 8) {
        row[x * 3 + 0] = 255;
        row[x * 3 + 1] = 255;
        row[x * 3 + 2] = 255;
      } else if (y < 4 && x < 12) {
        row[x * 3 + 0] = 255;
        row[x * 3 + 1] = 0;
        row[x * 3 + 2] = 0;
      } else if (y < 4 && x < 16) {
        row[x * 3 + 0] = 0;
        row[x * 3 + 1] = 255;
        row[x * 3 + 2] = 0;
      } else if (y < 4 && x < 20) {
        row[x * 3 + 0] = 0;
        row[x * 3 + 1] = 0;
        row[x * 3 + 2] = 255;
      } else {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        row[x * 3 + 0] = static_cast<std::uint8_t>(rng & 0xffu);
        row[x * 3 + 1] = static_cast<std::uint8_t>((rng >> 8) & 0xffu);
        row[x * 3 + 2] = static_cast<std::uint8_t>((rng >> 16) & 0xffu);
      }
    }
  }

  std::vector<std::uint8_t> ref_nv12(dst_bytes, k_canary);
  test::rgb_u8_to_nv12_bt709_oracle(host_src.data(), src_pitch, ref_nv12.data(), dst_pitch, width, height);

  Arena src_arena;
  Arena dst_arena;
  src_arena.resize(src_bytes);
  dst_arena.resize(dst_bytes);
  CUDA_CHECK(cudaMemcpyAsync(src_arena.at(0), host_src.data(), src_bytes, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(dst_arena.at(0), k_canary, dst_bytes, stream));

  kernels::media::rgb_u8_to_nv12_bt709(reinterpret_cast<const std::uint8_t*>(src_arena.at(0)), src_pitch,
                                        reinterpret_cast<std::uint8_t*>(dst_arena.at(0)), dst_pitch, width, height,
                                        stream);

  std::vector<std::uint8_t> got_nv12(dst_bytes, 0);
  CUDA_CHECK(cudaMemcpyAsync(got_nv12.data(), dst_arena.at(0), dst_bytes, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  int max_abs_diff = 0;
  std::size_t canary_corrupt = 0;
  for (int row = 0; row < nv12_rows; ++row) {
    const std::size_t base = static_cast<std::size_t>(row) * static_cast<std::size_t>(dst_pitch);
    for (int col = 0; col < width; ++col) {
      const int diff = std::abs(int(got_nv12[base + col]) - int(ref_nv12[base + col]));
      if (diff > max_abs_diff) max_abs_diff = diff;
    }
    for (int col = width; col < dst_pitch; ++col) {
      if (got_nv12[base + col] != k_canary) ++canary_corrupt;
    }
  }

  std::printf("nv12 %dx%d src_pitch=%d dst_pitch=%d max_abs_diff=%d canary_corrupt=%zu\n", width, height, src_pitch,
              dst_pitch, max_abs_diff, canary_corrupt);
  check::require(max_abs_diff <= 1, "NV12 BT.709 diff exceeded 1 for " + std::to_string(width) + "x" +
                                        std::to_string(height) + ": " + std::to_string(max_abs_diff));
  check::require(canary_corrupt == 0, "NV12 padding canary corrupted for " + std::to_string(width) + "x" +
                                          std::to_string(height));
}

void test_unhappy_paths(cudaStream_t stream) {
  Arena dummy;
  dummy.resize(4096);
  auto* ptr = reinterpret_cast<std::uint8_t*>(dummy.at(0));

  check::require(!check::error_of([&] {
                   kernels::media::rgb_u8_to_nv12_bt709(nullptr, 192, ptr, 256, 64, 48, stream);
                 }).empty(),
                 "null src_rgb must throw");
  check::require(!check::error_of([&] {
                   kernels::media::rgb_u8_to_nv12_bt709(ptr, 192, nullptr, 256, 64, 48, stream);
                 }).empty(),
                 "null dst_nv12 must throw");
  check::require(!check::error_of([&] {
                   kernels::media::rgb_u8_to_nv12_bt709(ptr, 192, ptr, 256, 0, 48, stream);
                 }).empty(),
                 "width=0 must throw");
  check::require(!check::error_of([&] {
                   kernels::media::rgb_u8_to_nv12_bt709(ptr, 192, ptr, 256, 64, 0, stream);
                 }).empty(),
                 "height=0 must throw");
  check::require(!check::error_of([&] {
                   kernels::media::rgb_u8_to_nv12_bt709(ptr, 192, ptr, 256, 63, 48, stream);
                 }).empty(),
                 "odd width must throw");
  check::require(!check::error_of([&] {
                   kernels::media::rgb_u8_to_nv12_bt709(ptr, 192, ptr, 256, 64, 47, stream);
                 }).empty(),
                 "odd height must throw");
  check::require(!check::error_of([&] {
                   kernels::media::rgb_u8_to_nv12_bt709(ptr, 192, ptr, 60, 64, 48, stream);
                 }).empty(),
                 "dst_pitch < width must throw");
  check::require(!check::error_of([&] {
                   kernels::media::rgb_u8_to_nv12_bt709(ptr, 100, ptr, 256, 64, 48, stream);
                 }).empty(),
                 "src_pitch < width * 3 must throw");
}

}  // namespace

int main() {
  return tela::test::l0::run_gpu("kernels_color_nv12", [] {
    gpu::Stream stream = gpu::Stream::create(true);
    const std::array<std::pair<int, int>, 6> shapes = {{
        {64, 48},
        {66, 50},
        {130, 98},
        {1280, 720},
        {1918, 1078},
        {1920, 1080},
    }};
    for (const auto [w, h] : shapes) {
      const int pitch256 = static_cast<int>(round_up(std::size_t(w), std::size_t(256)));
      const int pitch512 = static_cast<int>(round_up(std::size_t(w), std::size_t(512)));
      run_shape_case(w, h, w * 3, pitch256, stream);
      run_shape_case(w, h, w * 3 + 10, pitch512, stream);
    }
    test_unhappy_paths(stream);
  });
}
