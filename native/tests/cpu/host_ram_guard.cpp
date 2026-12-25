#include "check.h"
#include "core/os.h"
#include "models/h3/host_recovery.h"
#include "core/parse.h"
#include "engine/media.h"

#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace tela;
using check::error_of;
using check::require;

void test_checked_rgb_bytes_and_overflow() {
  require(os::checked_rgb_bytes(1, 16, 16) == 768u, "1x16x16 rgb bytes");
  const std::size_t four_k_long = os::checked_rgb_bytes(3898, 2160, 3840);
  require(four_k_long == std::size_t(3898) * 2160u * 3840u * 3u, "3898x3840x2160 exact 64-bit byte count");
  require(four_k_long > (std::size_t(90) << 30), "3898x3840x2160 exceeds 90 GiB");

  require(!error_of([] { (void)os::checked_rgb_bytes(0, 16, 16); }).empty(), "0 frames rejected");
  require(!error_of([] { (void)os::checked_rgb_bytes(1, -4, 16); }).empty(), "negative height rejected");
  require(!error_of([] { (void)os::checked_rgb_bytes(1, 16, 0); }).empty(), "0 width rejected");

  constexpr int k_imax = std::numeric_limits<int>::max();
  require(!error_of([] { (void)os::checked_rgb_bytes(k_imax, k_imax, k_imax); }).empty(),
          "INT_MAX^3*3 overflows cleanly without UB");
  require(!error_of([] { (void)os::checked_rgb_bytes(k_imax, k_imax, 1024); }).empty(),
          "INT_MAX*INT_MAX*1024*3 overflows cleanly without UB");
}

void test_headroom_and_synthetic_commit_cap() {
  constexpr std::size_t GiB = std::size_t(1) << 30;

  const os::HostMemInfo unknown{};
  require(os::host_alloc_headroom_bytes(unknown) == std::numeric_limits<std::size_t>::max(),
          "total_bytes==0 returns SIZE_MAX headroom");
  os::require_host_ram(std::size_t(100) * GiB, "unknown_host", &unknown);

  const os::HostMemInfo tight_commit{64 * GiB, 48 * GiB, 10 * GiB, 0};
  const std::size_t reserve64 = os::host_reserve_bytes(64 * GiB);
  require(os::host_alloc_headroom_bytes(tight_commit) == 10 * GiB - reserve64,
          "commit_available_bytes < available_bytes governs headroom");
  os::require_host_ram(10 * GiB - reserve64, "fits_commit", &tight_commit);
  const std::string err = error_of([&] { os::require_host_ram(10 * GiB - reserve64 + 1, "exceeds_commit", &tight_commit); });
  require(err.find("commit_available=") != std::string::npos && err.find("exceeds_commit") != std::string::npos,
          "commit-capped error names commit_available and label: " + err);

  const os::HostMemInfo host32{32 * GiB, 24 * GiB, 24 * GiB, 0};
  const std::size_t clip_4k = os::checked_rgb_bytes(3898, 2160, 3840);
  for (const char* family_label : {"relayvsr output frames", "seedvr2 materialized clip", "h3 decoded video frames"}) {
    const std::string ferr = error_of([&] { os::require_host_ram(clip_4k, family_label, &host32); });
    require(ferr.find(family_label) != std::string::npos && ferr.find("GiB") != std::string::npos,
            std::string("3898x3840x2160 rejected on ") + family_label + ": " + ferr);
  }
}

void test_staged_recovery() {
  using models::h3::Reclaim;
  constexpr std::size_t gib = std::size_t(1) << 30;
  const os::HostRamError retry("resample", 2 * gib, 3 * gib);
  require(retry.retry_bytes({32 * gib, 4 * gib, 5 * gib, 0}) == 3 * gib,
          "retry includes decoded source released on unwind");
  require(retry.retry_bytes({32 * gib, 4 * gib, 2 * gib, 0}) == 2 * gib,
          "a drop in available commit must not shrink retry");
  constexpr Reclaim order[]{Reclaim::scratch, Reclaim::text, Reclaim::codecs, Reclaim::dit};
  for (int fits = 0; fits <= 5; ++fits) {
    int actions = 0, probes = 0;
    const auto mem = models::h3::recover_host_ram(gib, [&] {
      require(actions == probes, "probe before each tier");
      return os::HostMemInfo{32 * gib, 16 * gib, 5 * gib - (probes++ < fits ? 1 : 0), 0};
    }, [&](Reclaim step) {
      require(actions < 4 && step == order[actions], "cheap allocations before model weights");
      ++actions;
    });
    require(actions == std::min(4, fits) && probes == actions + 1, "stop when host commit fits");
    require(error_of([&] { os::require_host_ram(gib, "test", &mem); }).empty() == (fits <= 4),
            "unrecoverable allocation still fails");
  }
  const auto impossible = models::h3::recover_host_ram(33 * gib,
      [&] { return os::HostMemInfo{32 * gib, 16 * gib, 16 * gib, 0}; },
      [](Reclaim) { require(false, "do not unload for impossible requests"); });
  require(os::host_alloc_headroom_bytes(impossible) < 33 * gib, "impossible request remains blocked");
}

void test_ram_budget_and_streaming_differential() {
  check::ScratchDir scratch("host_ram_guard");
  constexpr int w = 128, h = 128, frames = 20;
  const fs::path mp4 = scratch.dir / "clip.mp4";
  std::vector<std::uint8_t> rgb(os::checked_rgb_bytes(frames, h, w));
  for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<std::uint8_t>((i * 37 + 5) & 0xFF);
  tela_outputs out{};
  out.frames = rgb.data();
  out.frame_count = frames;
  out.width = w;
  out.height = h;
  engine::write_clip(out, mp4, {16, "yuv420p", "libx264", "ultrafast"}, 24.0);

  struct RamBudgetReset {
    ~RamBudgetReset() noexcept { os::clear_host_ram_budget_bytes(); }
  } reset_guard;

  os::set_host_ram_budget_bytes(std::size_t(1) << 20);
  bool retryable = false;
  const std::string err = error_of([&] {
    try {
      (void)engine::read_clip(mp4, 0, 0.0);
    } catch (const os::HostRamError& error) {
      retryable = error.need_bytes == os::checked_rgb_bytes(frames, h, w);
      throw;
    }
  });
  require(retryable, "reference read carries the actual allocation size to the server");
  require(err.find("read_clip") != std::string::npos && err.find("--ram-budget") != std::string::npos,
          "tight --ram-budget rejects materialized read_clip with clear diagnostic: " + err);

  engine::VideoReader reader(mp4);
  const fs::path streamed_mp4 = scratch.dir / "streamed.mp4";
  engine::VideoWriter writer(streamed_mp4, {{16, "yuv420p", "libx264", "ultrafast"}});
  writer.open(w, h, frames, reader.fps(), {}, reader.fps_num(), reader.fps_den());
  std::vector<std::uint8_t> frame(os::checked_rgb_bytes(1, h, w));
  int streamed_count = 0;
  while (reader.read_frame(frame.data())) {
    writer.write_frame(frame.data());
    ++streamed_count;
  }
  reader.close();
  writer.finish();
  require(streamed_count == frames && fs::exists(streamed_mp4) && fs::file_size(streamed_mp4) > 0,
          "streaming VideoReader->VideoWriter succeeds under the exact same tight --ram-budget");
}

}

int main() {
  return check::run("host_ram_guard", [] {
    test_staged_recovery();
    test_checked_rgb_bytes_and_overflow();
    test_headroom_and_synthetic_commit_cap();
    test_ram_budget_and_streaming_differential();
  });
}
