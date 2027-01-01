#include "common/l0_harness.h"
#include "common/test_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "engine/nvenc.h"
#include "engine/nvenc/internal.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace tela;

namespace {

int count_open_fds() {
  if constexpr (os::k_is_linux) {
    std::error_code ec;
    int count = 0;
    for (const auto& entry : std::filesystem::directory_iterator("/proc/self/fd", ec)) {
      (void)entry;
      ++count;
    }
    return ec ? -1 : count;
  }
  return -1;
}

std::size_t free_vram_bytes() {
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  return free_b;
}

std::vector<std::uint8_t> make_solid_frame(int width, int height, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3u);
  for (std::size_t i = 0; i < rgb.size(); i += 3u) {
    rgb[i + 0] = r;
    rgb[i + 1] = g;
    rgb[i + 2] = b;
  }
  return rgb;
}

bool has_annexb_start_code(std::span<const std::byte> data) noexcept {
  if (data.size() < 4) return false;
  const auto b0 = static_cast<std::uint8_t>(data[0]);
  const auto b1 = static_cast<std::uint8_t>(data[1]);
  const auto b2 = static_cast<std::uint8_t>(data[2]);
  const auto b3 = static_cast<std::uint8_t>(data[3]);
  return (b0 == 0 && b1 == 0 && b2 == 0 && b3 == 1) || (b0 == 0 && b1 == 0 && b2 == 1);
}

struct PacketCollector {
  std::vector<std::vector<std::byte>> packets;
  std::vector<std::int64_t> pts;
  std::vector<std::int64_t> dts;
  std::vector<bool> keyframes;
};

void collect_packet(void* raw, const engine::EncodedPacket& pkt) {
  auto* c = static_cast<PacketCollector*>(raw);
  c->packets.emplace_back(pkt.data.begin(), pkt.data.end());
  c->pts.push_back(pkt.pts);
  c->dts.push_back(pkt.dts);
  c->keyframes.push_back(pkt.is_keyframe);
}

void run_session_encode(int width, int height, int frames, int crf, bool destroy_stream_before_close) {
  const std::size_t frame_bytes = os::checked_rgb_bytes(1, height, width);
  const std::vector<std::uint8_t> red = make_solid_frame(width, height, 235, 16, 16);
  const std::vector<std::uint8_t> blue = make_solid_frame(width, height, 16, 16, 235);

  Arena red_dev;
  Arena blue_dev;
  red_dev.resize(frame_bytes);
  blue_dev.resize(frame_bytes);

  nvenc::Session session;
  nvenc::SessionConfig cfg{};
  cfg.device = 0;
  cfg.width = width;
  cfg.height = height;
  cfg.fps = 24.0;
  cfg.encode = {crf, "yuv420p", "h264_nvenc", "p4"};

  const nvenc::Session::OpenError err = session.try_open(cfg);
  check::require(!err, "Session::try_open failed for " + std::to_string(width) + "x" + std::to_string(height) +
                           " crf=" + std::to_string(crf) + ": " + err.detail);

  PacketCollector collected;
  {
    gpu::Stream stream = gpu::Stream::create(true);
    CUDA_CHECK(cudaMemcpyAsync(red_dev.at(0), red.data(), frame_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(blue_dev.at(0), blue.data(), frame_bytes, cudaMemcpyHostToDevice, stream));

    for (int f = 0; f < frames; ++f) {
      const Arena& src = (f % 2 == 0) ? red_dev : blue_dev;
      const engine::GpuFrameView view{
          reinterpret_cast<std::uintptr_t>(src.at(0)), width, height, width * 3, 0, stream.get()};
      session.encode_gpu_rgb(view, &collect_packet, &collected);
    }
    session.flush(&collect_packet, &collected);
    if (!destroy_stream_before_close) {
      session.close();
    }
  }
  if (destroy_stream_before_close) {
    session.close();
  }

  check::require(static_cast<int>(collected.packets.size()) == frames,
                 "expected " + std::to_string(frames) + " encoded packets, got " +
                     std::to_string(collected.packets.size()));
  check::require(collected.keyframes[0], "first encoded packet must be a keyframe");
  for (int f = 0; f < frames; ++f) {
    check::require(!collected.packets[static_cast<std::size_t>(f)].empty(), "encoded packet must be non-empty");
    check::require(has_annexb_start_code(collected.packets[static_cast<std::size_t>(f)]),
                   "encoded packet must start with H.264 Annex-B start code");
    check::require(collected.pts[static_cast<std::size_t>(f)] == collected.dts[static_cast<std::size_t>(f)],
                   "IPPP encode must have pts == dts");
    if (f > 0) {
      check::require(collected.pts[static_cast<std::size_t>(f)] > collected.pts[static_cast<std::size_t>(f - 1)],
                     "PTS must be strictly monotonic");
    }
  }
}

void test_16_abort_cycles_no_leaks() {
  constexpr int k_w = 256;
  constexpr int k_h = 192;
  const std::size_t frame_bytes = os::checked_rgb_bytes(1, k_h, k_w);
  const std::vector<std::uint8_t> rgb = make_solid_frame(k_w, k_h, 40, 200, 80);

  Arena dev_rgb;
  dev_rgb.resize(frame_bytes);
  gpu::Stream stream = gpu::Stream::create(true);
  CUDA_CHECK(cudaMemcpyAsync(dev_rgb.at(0), rgb.data(), frame_bytes, cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);

  // Warm up driver NVENC state with 1 cycle before measuring VRAM and FD deltas.
  run_session_encode(k_w, k_h, 3, 16, false);

  const std::size_t free_before = free_vram_bytes();
  const int fds_before = count_open_fds();

  for (int cycle = 0; cycle < 16; ++cycle) {
    nvenc::Session session;
    nvenc::SessionConfig cfg{};
    cfg.device = 0;
    cfg.width = k_w;
    cfg.height = k_h;
    cfg.fps = 24.0;
    cfg.encode = {16, "yuv420p", "h264_nvenc", "p4"};
    const nvenc::Session::OpenError err = session.try_open(cfg);
    check::require(!err, "cycle " + std::to_string(cycle) + " Session::try_open failed (leaked GeForce session?): " +
                             err.detail);

    PacketCollector collected;
    const engine::GpuFrameView view{
        reinterpret_cast<std::uintptr_t>(dev_rgb.at(0)), k_w, k_h, k_w * 3, 0, stream.get()};
    for (int f = 0; f < 3; ++f) {
      session.encode_gpu_rgb(view, &collect_packet, &collected);
    }
    if (cycle % 2 == 0) {
      session.close();
    }
    // Odd cycles let ~Session() run without flush() or explicit close().
  }

  const std::size_t free_after = free_vram_bytes();
  const int fds_after = count_open_fds();
  const std::int64_t delta_vram = static_cast<std::int64_t>(free_before) - static_cast<std::int64_t>(free_after);
  const int delta_fds = (fds_before >= 0 && fds_after >= 0) ? (fds_after - fds_before) : 0;

  std::printf("nvenc 16-cycle leak audit: delta_vram=%lld bytes, delta_fd=%d\n",
              static_cast<long long>(delta_vram), delta_fds);
  check::require(delta_vram <= 0, "VRAM leaked across 16 NVENC abort cycles: " + std::to_string(delta_vram));
  check::require(delta_fds == 0, "FD leaked across 16 NVENC abort cycles: " + std::to_string(delta_fds));
}

}  // namespace

int main() {
  return tela::test::l0::run_gpu("nvenc_roundtrip", [] {
    if (!nvenc::is_available()) {
      std::printf("nvenc_roundtrip: libnvidia-encode not available on this host, skipping (exit 77)\n");
      std::exit(77);
    }

    for (int rep = 0; rep < 5; ++rep) {
      run_session_encode(1920, 1080, 4, 16, rep == 4);
      run_session_encode(130, 98, 4, 16, false);
    }
    run_session_encode(130, 98, 3, 0, false);
    test_16_abort_cycles_no_leaks();
  });
}
