#include "core/arena.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "common/gpu_support.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <unistd.h>
#endif

using check::require;
namespace fs = std::filesystem;
namespace os = tela::os;

namespace {

using EnvRestore = check::EnvGuard;

fs::path io_scratch_dir() {
#ifndef _WIN32
  std::error_code ec;
  if (fs::is_directory("/var/tmp", ec)) return "/var/tmp";
#endif
  return fs::temp_directory_path();
}

void evict_cache(const fs::path& path) {
#if defined(__linux__)
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd >= 0) {
    (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
  }
#else
  (void)path;
#endif
}

struct SliceSpec {
  std::size_t off;
  std::size_t len;
};

void run_parity_case(const fs::path& path, const std::vector<std::uint8_t>& ref, bool warm) {
  if (!warm) evict_cache(path);
  os::MappedFile mf(path);
  if (warm) {
    volatile std::uint8_t acc = 0;
    for (std::size_t i = 0; i < mf.size(); i += 4096)
      acc = static_cast<std::uint8_t>(acc ^ static_cast<std::uint8_t>(mf.data()[i]));
    (void)acc;
#if defined(__linux__)
    require(mf.is_cached(0, mf.size()) && mf.prefers_cached_read(), "warm Linux path must exercise read_cached()");
#endif
  } else {
#if defined(__linux__)
    if (mf.direct_align_bytes() > 0)
      require(!mf.is_cached(0, mf.size()), "cold Linux path must stay uncached for O_DIRECT");
#endif
  }

  const std::size_t fsz = ref.size();
  const std::vector<SliceSpec> specs = {
      {fsz - 317, 317},
      {fsz - 1, 1},
      {2 * 1024 * 1024 + 13, std::size_t(70) << 20},
      {0, 1},
      {17, 4095},
      {4096, 4096},
      {4096 + 2048, 4096},
      {12289, 4097},
      {40960, 128 * 1024},
      {40960 + 128 * 1024 + (std::size_t(64) << 10), 8192},
      {40960 + 128 * 1024 + (std::size_t(64) << 10) + 8192 + (std::size_t(64) << 10) + 1, 8192},
      {512 * 1024, (std::size_t(1) << 20) + 19},
  };

  std::size_t total_bytes = 0;
  for (const SliceSpec& s : specs) total_bytes += s.len;

  tela::PinnedUploader host_loader("test_core_io_host");
  std::vector<std::byte> host_out(total_bytes, std::byte{0xdd});
  std::vector<tela::HostCopy> host_batch;
  std::size_t dst_off = 0;
  for (const SliceSpec& s : specs) {
    host_batch.push_back({host_out.data() + dst_off, {mf.data() + s.off, s.len, &mf, s.off}});
    dst_off += s.len;
  }
  host_loader.read_host_batch(host_batch);
  require(!host_loader.ready(), "read_host_batch must not initialize CUDA ring");

  dst_off = 0;
  for (const SliceSpec& s : specs) {
    require(std::memcmp(host_out.data() + dst_off, ref.data() + s.off, s.len) == 0,
            std::string("read_host_batch mismatch warm=") + (warm ? "1" : "0") + " off=" + std::to_string(s.off) +
                " len=" + std::to_string(s.len));
    dst_off += s.len;
  }

  constexpr std::size_t k_bypass_bytes = std::size_t(17) << 20;
  void* aligned_dst = os::alloc_host(k_bypass_bytes);
  std::memset(aligned_dst, 0xee, k_bypass_bytes);
  if (!warm) evict_cache(path);
  host_loader.read_host(aligned_dst, {mf.data() + 4096, k_bypass_bytes, &mf, 4096});
  require(std::memcmp(aligned_dst, ref.data() + 4096, k_bypass_bytes) == 0, "aligned direct bypass parity");
  os::free_host(aligned_dst, k_bypass_bytes);

  if (!warm) evict_cache(path);
  tela::Arena dev_buf;
  dev_buf.resize(total_bytes);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  tela::PinnedUploader dev_loader("test_core_io_dev");
  std::vector<tela::DevCopy> dev_batch;
  dst_off = 0;
  for (const SliceSpec& s : specs) {
    dev_batch.push_back({dev_buf.at(dst_off), {mf.data() + s.off, s.len, &mf, s.off}});
    dst_off += s.len;
  }
  const auto span = specs[2];
  dev_loader.upload_streamed(dev_buf.at(0), {mf.data() + span.off, 0, span.len, &mf}, stream.get());
  std::vector<std::byte> streamed(span.len);
  CUDA_CHECK(cudaMemcpyAsync(streamed.data(), dev_buf.at(0), span.len, cudaMemcpyDeviceToHost, stream.get()));
  CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  require(std::memcmp(streamed.data(), ref.data() + span.off, span.len) == 0, "streamed file upload mismatch");
  dev_loader.upload_batch(dev_batch, stream.get());
  dev_loader.drain();

  std::vector<std::byte> back(total_bytes, std::byte{0xaa});
  CUDA_CHECK(cudaMemcpyAsync(back.data(), dev_buf.at(0), total_bytes, cudaMemcpyDeviceToHost, stream.get()));
  CUDA_CHECK(cudaStreamSynchronize(stream.get()));

  dst_off = 0;
  for (const SliceSpec& s : specs) {
    require(std::memcmp(back.data() + dst_off, ref.data() + s.off, s.len) == 0,
            std::string("upload_batch mismatch warm=") + (warm ? "1" : "0") + " off=" + std::to_string(s.off) +
                " len=" + std::to_string(s.len));
    dst_off += s.len;
  }
}

void run_edge_cases(const fs::path& path, const std::vector<std::uint8_t>& ref) {
  evict_cache(path);
  os::MappedFile mf(path);

  tela::PinnedUploader loader("test_core_io_edge");
  std::vector<std::byte> bad_dst(std::size_t(1) << 20);
  if (mf.direct_align_bytes() > 0) {
    const std::string err = check::error_of([&] {
      loader.read_host(bad_dst.data(), {nullptr, std::size_t(1) << 20, &mf, mf.size() + 4096});
    });
    require(!err.empty(), "out-of-range direct read must propagate exception without deadlock");
  }
  std::vector<std::byte> good_dst(8192);
  loader.read_host(good_dst.data(), {mf.data() + 4096, good_dst.size(), &mf, 4096});
  require(std::memcmp(good_dst.data(), ref.data() + 4096, good_dst.size()) == 0,
          "uploader remains usable after worker exception");

  EnvRestore guard("TELA_RAM_BUDGET");
  os::set_env("TELA_RAM_BUDGET", "1mb");
  tela::PinnedUploader low_ram_loader("test_core_io_lowram");
  tela::Arena dev_buf;
  dev_buf.resize(std::size_t(1) << 20);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  const tela::DevCopy copy{dev_buf.at(0), {mf.data() + 123, std::size_t(1) << 20, &mf, 123}};
  low_ram_loader.upload_batch(std::span<const tela::DevCopy>(&copy, 1), stream.get());
  require(!low_ram_loader.ready(), "low host RAM must fall back to ready() == false");
  std::vector<std::byte> back(std::size_t(1) << 20);
  CUDA_CHECK(cudaMemcpyAsync(back.data(), dev_buf.at(0), back.size(), cudaMemcpyDeviceToHost, stream.get()));
  CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  require(std::memcmp(back.data(), ref.data() + 123, back.size()) == 0, "ready() == false fallback bit-exact");
  low_ram_loader.upload_streamed(dev_buf.at(0), {mf.data() + 157, 0, copy.src.bytes, &mf}, stream.get());
  CUDA_CHECK(cudaMemcpyAsync(back.data(), dev_buf.at(0), back.size(), cudaMemcpyDeviceToHost, stream.get()));
  CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  require(std::memcmp(back.data(), ref.data() + 157, back.size()) == 0, "pageable streamed fallback mismatch");
}

void run_bypass_page_cache_parity(const fs::path& path, const std::vector<std::uint8_t>& ref) {
  constexpr std::size_t k_off_a = 4096 + 137;
  constexpr std::size_t k_len_a = (std::size_t(2) << 20) + 511;
  constexpr std::size_t k_off_b = (std::size_t(9) << 20) + 73;
  constexpr std::size_t k_len_b = (std::size_t(1) << 20) + 999;

  tela::Arena dev_a, dev_b;
  dev_a.resize(k_len_a);
  dev_b.resize(k_len_b);
  tela::gpu::Stream stream = tela::gpu::Stream::create();
  std::vector<std::byte> host_a(k_len_a), host_b(k_len_b), back_a(k_len_a), back_b(k_len_b);

  auto verify_all = [&](tela::PinnedUploader& up, const os::MappedFile& mf, const char* label) {
    const tela::ByteSource src_a{mf.data() + k_off_a, k_len_a, &mf, k_off_a};
    const tela::ByteSource src_b{mf.data() + k_off_b, k_len_b, &mf, k_off_b};

    std::fill(host_a.begin(), host_a.end(), std::byte{0});
    up.read_host(host_a.data(), src_a, true);
    require(std::memcmp(host_a.data(), ref.data() + k_off_a, k_len_a) == 0,
            std::string(label) + ": read_host(bypass=true) mismatch");

    std::fill(host_a.begin(), host_a.end(), std::byte{0});
    std::fill(host_b.begin(), host_b.end(), std::byte{0});
    const tela::HostCopy hbatch[2] = {{host_a.data(), src_a}, {host_b.data(), src_b}};
    up.read_host_batch(hbatch, true);
    require(std::memcmp(host_a.data(), ref.data() + k_off_a, k_len_a) == 0 &&
                std::memcmp(host_b.data(), ref.data() + k_off_b, k_len_b) == 0,
            std::string(label) + ": read_host_batch(bypass=true) mismatch");

    CUDA_CHECK(cudaMemsetAsync(dev_a.at(0), 0, k_len_a, stream.get()));
    up.upload(dev_a.at(0), src_a, stream.get(), true);
    CUDA_CHECK(cudaMemcpyAsync(back_a.data(), dev_a.at(0), k_len_a, cudaMemcpyDeviceToHost, stream.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    require(std::memcmp(back_a.data(), ref.data() + k_off_a, k_len_a) == 0,
            std::string(label) + ": upload(bypass=true) mismatch");

    CUDA_CHECK(cudaMemsetAsync(dev_a.at(0), 0, k_len_a, stream.get()));
    CUDA_CHECK(cudaMemsetAsync(dev_b.at(0), 0, k_len_b, stream.get()));
    const tela::DevCopy dbatch[2] = {{dev_a.at(0), src_a}, {dev_b.at(0), src_b}};
    up.upload_batch(dbatch, stream.get(), true);
    CUDA_CHECK(cudaMemcpyAsync(back_a.data(), dev_a.at(0), k_len_a, cudaMemcpyDeviceToHost, stream.get()));
    CUDA_CHECK(cudaMemcpyAsync(back_b.data(), dev_b.at(0), k_len_b, cudaMemcpyDeviceToHost, stream.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    require(std::memcmp(back_a.data(), ref.data() + k_off_a, k_len_a) == 0 &&
                std::memcmp(back_b.data(), ref.data() + k_off_b, k_len_b) == 0,
            std::string(label) + ": upload_batch(bypass=true) mismatch");
    up.drain();
  };

  {
    os::MappedFile warm_mf(path);
    std::uint8_t acc = 0;
    for (std::size_t i = 0; i < warm_mf.size(); i += 4096) acc ^= static_cast<std::uint8_t>(warm_mf.data()[i]);
    volatile std::uint8_t sink = acc;
    (void)sink;
    tela::PinnedUploader up("test_core_io_bypass_warm");
    verify_all(up, warm_mf, "warm");
  }

  {
    evict_cache(path);
    os::MappedFile cold_mf(path);
    tela::PinnedUploader up("test_core_io_bypass_cold");
    verify_all(up, cold_mf, "cold_fit");
  }

  {
    evict_cache(path);
    os::MappedFile bounce_mf(path);
    EnvRestore guard("TELA_RAM_BUDGET");
    os::set_env("TELA_RAM_BUDGET", "1mb");
    tela::PinnedUploader low_up("test_core_io_bypass_bounce");
    verify_all(low_up, bounce_mf, "bounce_fallback");
    require(!low_up.ready(), "bypass bounce fallback must keep ready() == false under 1mb RAM budget");
  }
}

#ifdef _WIN32
void run_partial_upload_retry(const fs::path& path, const std::vector<std::uint8_t>& ref) {
  constexpr std::size_t off = 137;
  const std::size_t len = ref.size() - off;
  auto file = std::make_shared<os::MappedFile>(path);
  auto stream = tela::gpu::Stream::create();
  tela::Heap heap;
  void* restored = heap.alloc_unmapped(len, 256, file, off);
  auto* up = heap.stream_uploader();
  const tela::Pieces pieces{{heap.host_copies(0, len)}, len};
  tela::Arena dev;
  dev.resize(len);
  const auto baseline = tela::Pinned::total_pinned_bytes();
  EnvRestore limit("TELA_HOST_PIN_LIMIT_MB");
  os::set_env("TELA_HOST_PIN_LIMIT_MB", "256");
  auto prime = [&] { up->upload_streamed(dev.at(0), {file->data() + off, 0, 1, file.get()}, stream.get()); };
  prime();
  if (!up->ready()) throw check::Skip{"pinned staging ring unavailable"};
  require(up->active_slots() >= 2 && up->active_slot_bytes() > 0, "at least two pinned staging slots required");
  const std::size_t chunk = up->active_slot_bytes();
  require(len > chunk, "fixture must cross a staging slot");
  const auto pins = tela::Pinned::total_pinned_bytes();
  require(pins - baseline == tela::PinnedUploader::staging_pin_bytes(chunk, up->active_slots()),
          "pinned staging ring bytes mismatch");
  constexpr std::uint8_t sentinel = 0xd3;
  CUDA_CHECK(cudaMemsetAsync(dev.at(0), sentinel, len, stream.get()));
  std::vector<std::uint8_t> back(len);
  auto download = [&](const void* src) {
    CUDA_CHECK(cudaMemcpyAsync(back.data(), src, len, cudaMemcpyDeviceToHost, stream.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  };

  auto lease_and_read = [&] {
    tela::Ring ring(pieces, 1, static_cast<std::byte*>(dev.at(0)), stream.get(), up);
    auto lease = ring.lease(0);
    download(lease.ptr);
  };

  HANDLE raw = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  require(raw != INVALID_HANDLE_VALUE, "open second-chunk lock handle");
  std::unique_ptr<void, decltype(&CloseHandle)> handle(raw, CloseHandle);
  OVERLAPPED lock{};
  lock.Offset = static_cast<DWORD>(off + chunk);
  require(LockFileEx(raw, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &lock),
          "lock second chunk of streamed span");
  const auto ring_error = check::error_of(lease_and_read);
  require(ring_error.find("ReadFile cached") != std::string::npos, "lease must propagate the original read failure");
  download(dev.at(0));
  require(std::memcmp(back.data(), ref.data() + off, chunk) == 0, "first DMA missing on failed lease");
  require(std::all_of(back.begin() + chunk, back.end(), [](auto b) { return b == sentinel; }),
          "failed second chunk changed the device slot");
  const auto after_ring = tela::Pinned::total_pinned_bytes();

  prime();
  require(up->ready() && tela::Pinned::total_pinned_bytes() == pins, "restore test needs pinned staging");
  const auto restore_error = check::error_of([&] { heap.set_resident(len, stream.get(), tela::HostPin::unpinned); });
  require(restore_error == ring_error && heap.mapped() == 0, "restore must roll back and propagate the read failure");
  const auto after_restore = tela::Pinned::total_pinned_bytes();
  require(UnlockFileEx(raw, 0, 1, 0, &lock), "unlock second chunk");

  lease_and_read();
  require(std::memcmp(back.data(), ref.data() + off, len) == 0, "retry returned different bytes");
  heap.set_resident(len, stream.get(), tela::HostPin::unpinned);
  download(restored);
  require(std::memcmp(back.data(), ref.data() + off, len) == 0, "restore retry returned different bytes");
  std::printf("partial DMA: %zu bytes copied, %zu sentinel; pins baseline=%zu ready=%zu ring_failure=%zu restore_failure=%zu retries=%zu bytes each\n",
              chunk, len - chunk, baseline, pins, after_ring, after_restore, len);
  require(after_ring == baseline && after_restore == baseline, "failed borrowed uploads retained staging pins");
  require(tela::Pinned::total_pinned_bytes() == baseline, "unpinned restore retry retained staging pins");
}

void run_cached_retry(const fs::path& path, const std::vector<std::uint8_t>& ref) {
  os::MappedFile file(path);
  const fs::path moved = path.wstring() + L".moved";
  fs::rename(path, moved);
  struct Cleanup {
    fs::path path;
    ~Cleanup() { std::error_code ec; fs::remove(path, ec); }
  } cleanup{moved};
  {
    std::ofstream replacement(path, std::ios::binary);
    replacement.put('!');
    require(bool(replacement), "replace test pathname");
  }

  EnvRestore guard("TELA_RAM_BUDGET");
  os::set_env("TELA_RAM_BUDGET", "1mb");
  tela::PinnedUploader up("test_streamed_pageable");
  auto stream = tela::gpu::Stream::create();
  constexpr std::size_t off = 137;
  constexpr std::size_t len = tela::PinnedUploader::k_host_bounce_bytes + 513;
  tela::Arena dev;
  dev.resize(len);
  const auto pinned = tela::Pinned::total_pinned_bytes();
  auto upload = [&](std::size_t n) {
    up.upload_streamed(dev.at(0), {file.data() + off, 0, n, &file}, stream.get());
  };
  {
    HANDLE raw = CreateFileW(moved.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    require(raw != INVALID_HANDLE_VALUE, "open test lock handle");
    std::unique_ptr<void, decltype(&CloseHandle)> handle(raw, CloseHandle);
    OVERLAPPED lock{};
    lock.Offset = static_cast<DWORD>(off);
    require(LockFileEx(raw, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &lock),
            "lock first byte of streamed span");
    for (const std::size_t n : {std::size_t(19), len}) {
      const auto error = check::error_of([&] { upload(n); });
      require(error.find("ReadFile cached") != std::string::npos, "locked byte must fail via cached ReadFile");
    }
    require(UnlockFileEx(raw, 0, 1, 0, &lock), "unlock streamed span");
  }

  std::vector<std::byte> back(len);
  for (int replay = 0; replay < 2; ++replay) {
    upload(len);
    CUDA_CHECK(cudaMemcpyAsync(back.data(), dev.at(0), len, cudaMemcpyDeviceToHost, stream.get()));
    CUDA_CHECK(cudaStreamSynchronize(stream.get()));
    require(std::memcmp(back.data(), ref.data() + off, len) == 0, "pageable chunk retry read wrong file or offset");
    require(!up.ready() && tela::Pinned::total_pinned_bytes() == pinned, "pageable retry acquired locked pages");
    up.release_staging();
  }
}
#endif

void run_download_roundtrip(const std::vector<std::uint8_t>& ref) {
  constexpr std::size_t k_slot_bytes = std::size_t(4) << 20;
  constexpr std::size_t k_wrap_bytes = 5 * k_slot_bytes + 321;
  tela::PinnedUploader up("test_core_io_download", k_slot_bytes, 4);
  tela::Arena dev;
  dev.resize(k_wrap_bytes);
  tela::gpu::Stream stream = tela::gpu::Stream::create(true);
  // Advance ring slot_ to non-zero before >4-slot wraparound download.
  up.upload(dev.at(0), ref.data(), k_slot_bytes, stream.get());
  up.upload(dev.at(0), ref.data(), k_wrap_bytes, stream.get());
  std::vector<std::uint8_t> back(k_wrap_bytes, 0);
  up.download(back.data(), dev.at(0), k_wrap_bytes, stream.get());
  require(up.ready() && up.active_slots() == tela::PinnedUploader::k_ring_slots,
          "PinnedUploader::download exercised 4-slot staged pinned ring");
  require(std::memcmp(back.data(), ref.data(), k_wrap_bytes) == 0,
          "PinnedUploader::download 4-slot wraparound FIFO bit-exact parity");

  struct ChunkOrderCtx {
    std::vector<std::uint8_t> out;
    int chunks = 0;
  } ctx{};
  ctx.out.reserve(k_wrap_bytes);
  up.download_chunks(
      dev.at(0), k_wrap_bytes, stream.get(),
      [](void* raw, const std::byte* data, std::size_t n) {
        auto* c = static_cast<ChunkOrderCtx*>(raw);
        const auto* u8 = reinterpret_cast<const std::uint8_t*>(data);
        c->out.insert(c->out.end(), u8, u8 + n);
        ++c->chunks;
      },
      &ctx);
  require(ctx.chunks == 6 && ctx.out.size() == k_wrap_bytes,
          "download_chunks emitted all 6 chunks across 4-slot wraparound");
  require(std::memcmp(ctx.out.data(), ref.data(), k_wrap_bytes) == 0,
          "download_chunks 4-slot wraparound FIFO order exact");

  // Null host pointer guards across upload_batch, read_host_batch, and Ring ctor.
  {
    const tela::DevCopy bad_dev{dev.at(0), {nullptr, 64, nullptr, 0}};
    require(!check::error_of([&] { up.upload_batch(std::span<const tela::DevCopy>(&bad_dev, 1), stream.get()); }).empty(),
            "upload_batch must reject null host pointer");
    std::array<std::byte, 64> dst_h{};
    const tela::HostCopy bad_host{dst_h.data(), {nullptr, 64, nullptr, 0}};
    require(!check::error_of([&] { up.read_host_batch(std::span<const tela::HostCopy>(&bad_host, 1)); }).empty(),
            "read_host_batch must reject null host pointer");
    tela::Pieces bad_pieces{};
    bad_pieces.slot_bytes = 64;
    bad_pieces.copies.push_back({tela::Copy{nullptr, 0, 64, nullptr}});
    require(!check::error_of([&] { tela::Ring bad_ring(bad_pieces, 1, dev.at(0), stream.get(), &up); }).empty(),
            "Ring ctor must reject null host source pointer");
  }

  // download_chunks mid-wraparound throw unwind: zero VRAM/pin leak and clean subsequent download.
  {
    const std::size_t pin_before = tela::Pinned::total_pinned_bytes();
    const std::size_t vram_before = dev.capacity();
    int seen = 0;
    const std::string err = check::error_of([&] {
      up.download_chunks(
          dev.at(0), k_wrap_bytes, stream.get(),
          [](void* raw, const std::byte*, std::size_t) {
            auto* n = static_cast<int*>(raw);
            if (++(*n) == 2) throw std::runtime_error("mid_wrap_abort");
          },
          &seen);
    });
    require(seen == 2 && err.find("mid_wrap_abort") != std::string::npos,
            "download_chunks must propagate callback throw mid-wraparound");
    require(tela::Pinned::total_pinned_bytes() == pin_before && dev.capacity() == vram_before,
            "download_chunks mid-wraparound throw must leave zero pin/VRAM delta");
    std::fill(back.begin(), back.end(), 0);
    up.download(back.data(), dev.at(0), k_wrap_bytes, stream.get());
    require(std::memcmp(back.data(), ref.data(), k_wrap_bytes) == 0,
            "subsequent download after mid-wraparound throw remains bit-exact");
  }
  up.release_staging();
}

void run_readahead_ring_roundtrip(const fs::path& path, const std::vector<std::uint8_t>& ref) {
  const os::MappedFile mf(path);
  constexpr std::size_t k_piece_bytes = std::size_t(8) << 20;
  constexpr int k_pieces = 8;
  tela::Pieces pieces{};
  pieces.slot_bytes = k_piece_bytes;
  for (int p = 0; p < k_pieces; ++p) {
    const std::size_t base = static_cast<std::size_t>(p) * k_piece_bytes + 123;
    const std::size_t half = k_piece_bytes / 2u;
    pieces.copies.push_back({
        tela::Copy{mf.data() + base, 0, half, &mf},
        tela::Copy{mf.data() + base + half, half, k_piece_bytes - half, &mf},
    });
  }

  auto ram_owned = []() noexcept -> std::size_t {
    const auto lim = tela::cuda::memory_ledger().inspect({tela::admission::ResourceKind::ram, 0});
    return lim ? lim->account.owned_bytes : 0;
  };

  tela::PinnedUploader up("test_core_io_readahead", std::size_t(4) << 20, 4);
  require(up.prepare_gpu(), "readahead test requires pinned staging");
  const std::size_t ram_after_gpu = ram_owned();
  const std::size_t pin_after_gpu = tela::Pinned::total_pinned_bytes();
  const std::size_t staging_pin_b = up.pinned_bytes();
  require(staging_pin_b > 0u, "staging pinned_bytes accounted after prepare_gpu");
  tela::Arena ring_dev;
  ring_dev.resize(2 * k_piece_bytes);
  tela::gpu::Stream compute = tela::gpu::Stream::create(true);
  tela::gpu::Stream verify_stream = tela::gpu::Stream::create(true);
  tela::Ring ring(pieces, 2, ring_dev.at(0), compute.get(), &up);
  std::vector<std::uint8_t> back(k_piece_bytes, 0);

  for (int pass = 0; pass < 2; ++pass) {
    if (pass > 0) ring.reset(compute.get());
    tela::PinnedUploader::ReadaheadGuard guard(&up, &pieces);
    require(up.readahead_slots() >= 2, "readahead active on GPU Ring pass");
    require(up.readahead_is_pinned(), "readahead uses zero-copy pinned direct DMA when pin budget allows");
    require(up.stage_pin_bytes() == staging_pin_b &&
                up.ra_pin_bytes() >= static_cast<std::size_t>(up.readahead_slots()) * k_piece_bytes &&
                up.pinned_bytes() == up.stage_pin_bytes() + up.ra_pin_bytes(),
            "stage_pin_bytes, ra_pin_bytes, and pinned_bytes reconcile cleanly");
    ring.prefetch();
    for (int p = 0; p < k_pieces; ++p) {
      auto lease = ring.lease(p);
      CUDA_CHECK(cudaMemcpyAsync(back.data(), lease.ptr, k_piece_bytes, cudaMemcpyDeviceToHost, compute.get()));
      CUDA_CHECK(cudaStreamSynchronize(compute.get()));
      const std::size_t base = static_cast<std::size_t>(p) * k_piece_bytes + 123;
      require(std::memcmp(back.data(), ref.data() + base, k_piece_bytes) == 0,
              "readahead Ring piece bit-exact parity");
    }
  }
  require(up.readahead_hits() == static_cast<std::size_t>(2 * k_pieces),
          "every readahead Ring piece served from host readahead cache");
  require(up.readahead_pinned_hits() == static_cast<std::size_t>(2 * k_pieces),
          "every readahead Ring piece served via zero-copy pinned direct DMA");
  require(up.readahead_slots() == 0, "readahead stopped after guard scope");

  {
    tela::PinnedUploader::ReadaheadGuard guard(&up, &pieces);
    require(up.readahead_is_pinned(), "drain test requires pinned direct-DMA readahead");
    const std::size_t base0 = 123;
    const std::size_t half = k_piece_bytes / 2u;
    CUDA_CHECK(cudaMemsetAsync(ring_dev.at(0), 0xA5, k_piece_bytes, compute.get()));
    const std::array<tela::DevCopy, 2> full0{{
        {ring_dev.at(0), {mf.data() + base0, half, &mf, base0}},
        {ring_dev.at(0) + half, {mf.data() + base0 + half, k_piece_bytes - half, &mf, base0 + half}},
    }};
    up.upload_batch(full0, compute.get());
    up.drain();
    CUDA_CHECK(cudaMemcpyAsync(back.data(), ring_dev.at(0), k_piece_bytes, cudaMemcpyDeviceToHost, verify_stream.get()));
    CUDA_CHECK(cudaStreamSynchronize(verify_stream.get()));
    require(std::memcmp(back.data(), ref.data() + base0, k_piece_bytes) == 0,
            "drain() synchronizes in-flight pinned readahead DMA before cross-stream read");
  }

  {
    const std::size_t hits_before = up.readahead_hits();
    tela::PinnedUploader::ReadaheadGuard guard(&up, &pieces);
    const std::size_t base0 = 123;
    const std::size_t half = k_piece_bytes / 2u;
    up.upload_streamed(ring_dev.at(0), {mf.data() + base0, 0, half, &mf}, compute.get());
    require(up.readahead_hits() == hits_before, "partial-piece upload_streamed must not consume or evict full piece");
    const std::array<tela::DevCopy, 2> full0{{
        {ring_dev.at(0), {mf.data() + base0, half, &mf, base0}},
        {ring_dev.at(0) + half, {mf.data() + base0 + half, k_piece_bytes - half, &mf, base0 + half}},
    }};
    up.upload_batch(full0, compute.get());
    require(up.readahead_hits() == hits_before + 1u, "full multi-copy piece still hits readahead after partial upload");
    CUDA_CHECK(cudaMemcpyAsync(back.data(), ring_dev.at(0), k_piece_bytes, cudaMemcpyDeviceToHost, compute.get()));
    CUDA_CHECK(cudaStreamSynchronize(compute.get()));
    require(std::memcmp(back.data(), ref.data() + base0, k_piece_bytes) == 0, "piece 0 parity after partial upload");

    const std::size_t base2 = 2u * k_piece_bytes + 123;
    const std::array<tela::DevCopy, 2> full2{{
        {ring_dev.at(0), {mf.data() + base2, half, &mf, base2}},
        {ring_dev.at(0) + half, {mf.data() + base2 + half, k_piece_bytes - half, &mf, base2 + half}},
    }};
    up.upload_batch(full2, compute.get());
    require(up.readahead_hits() == hits_before + 2u, "skipped piece 2 served from readahead");
    CUDA_CHECK(cudaMemcpyAsync(back.data(), ring_dev.at(0), k_piece_bytes, cudaMemcpyDeviceToHost, compute.get()));
    CUDA_CHECK(cudaStreamSynchronize(compute.get()));
    require(std::memcmp(back.data(), ref.data() + base2, k_piece_bytes) == 0, "skipped piece 2 bit-exact parity");
  }

  bool unwound = false;
  try {
    ring.reset(compute.get());
    tela::PinnedUploader::ReadaheadGuard guard(&up, &pieces);
    ring.prefetch();
    auto lease0 = ring.lease(0);
    (void)lease0;
    throw std::runtime_error("simulated_cancel");
  } catch (const std::runtime_error&) {
    unwound = true;
  }
  require(unwound && up.readahead_slots() == 0, "exception unwind stops readahead cleanly");

#ifndef _WIN32
  {
    const fs::path err_path = io_scratch_dir() / ("tela_core_io_ra_err_" + std::to_string(os::process_id()) + ".bin");
    constexpr std::size_t k_err_piece = std::size_t(1) << 20;
    std::vector<std::uint8_t> err_ref(k_err_piece * 3u);
    for (std::size_t i = 0; i < err_ref.size(); ++i) err_ref[i] = static_cast<std::uint8_t>((i * 73 + 11) & 0xff);
    {
      std::ofstream out(err_path, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(err_ref.data()), static_cast<std::streamsize>(err_ref.size()));
      require(static_cast<bool>(out), "write injected-error readahead fixture");
    }
    try {
      const os::MappedFile err_mf(err_path);
      tela::Pieces err_pieces{};
      err_pieces.slot_bytes = k_err_piece;
      for (int p = 0; p < 3; ++p) {
        err_pieces.copies.push_back({tela::Copy{err_mf.data() + std::size_t(p) * k_err_piece, 0, k_err_piece, &err_mf}});
      }
      require(::truncate(err_path.c_str(), 16) == 0, "truncate fixture to inject readahead EOF");
      const std::size_t hits_before = up.readahead_hits();
      tela::PinnedUploader::ReadaheadGuard guard(&up, &err_pieces);
      std::this_thread::sleep_for(std::chrono::milliseconds(40));
      {
        std::ofstream restore(err_path, std::ios::binary | std::ios::trunc);
        restore.write(reinterpret_cast<const char*>(err_ref.data()), static_cast<std::streamsize>(err_ref.size()));
        require(static_cast<bool>(restore), "restore fixture bytes before fallback upload");
      }
      const tela::DevCopy c0{ring_dev.at(0), {err_mf.data(), k_err_piece, &err_mf, 0}};
      up.upload_batch(std::span<const tela::DevCopy>(&c0, 1), compute.get());
      require(up.readahead_hits() == hits_before, "failed readahead slot fell back cleanly without counting hit");
      std::vector<std::uint8_t> err_back(k_err_piece, 0);
      CUDA_CHECK(cudaMemcpyAsync(err_back.data(), ring_dev.at(0), k_err_piece, cudaMemcpyDeviceToHost, compute.get()));
      CUDA_CHECK(cudaStreamSynchronize(compute.get()));
      require(std::memcmp(err_back.data(), err_ref.data(), k_err_piece) == 0,
              "fallback upload after readahead I/O failure is bit-exact");
    } catch (...) {
      std::error_code ec;
      fs::remove(err_path, ec);
      throw;
    }
    std::error_code ec;
    fs::remove(err_path, ec);
  }
#endif

  up.clear_ra_slots();
  require(up.ra_pin_bytes() == 0u && up.stage_pin_bytes() == staging_pin_b && up.pinned_bytes() == staging_pin_b,
          "clear_ra_slots frees ra_pin_bytes while preserving staging pins");
  up.release_gpu();
  require(up.readahead_slots() == 0 && !up.readahead_is_pinned() && up.pinned_bytes() == 0u &&
              up.stage_pin_bytes() == 0u && up.ra_pin_bytes() == 0u,
          "release_gpu clears readahead active slots and zeroes pinned_bytes");
  require(ram_owned() <= ram_after_gpu, "release_gpu reclaims 100% of readahead RAM ledger");
  require(tela::Pinned::total_pinned_bytes() < pin_after_gpu, "release_gpu reclaims pinned staging and readahead pins");
  up.release_staging();

  {
    EnvRestore pin_guard("TELA_HOST_PIN_LIMIT_MB");
    os::set_env("TELA_HOST_PIN_LIMIT_MB", "24");
    tela::perf::state().reset();
    tela::PinnedUploader fb("test_core_io_ra_pageable_fb", std::size_t(4) << 20, 4);
    require(fb.prepare_gpu(), "pageable fallback test requires small pinned staging ring");
    const std::size_t fb_staging_pin = fb.pinned_bytes();
    tela::Ring fb_ring(pieces, 2, ring_dev.at(0), compute.get(), &fb);
    tela::PinnedUploader::ReadaheadGuard guard(&fb, &pieces);
    require(fb.readahead_slots() >= 2 && !fb.readahead_is_pinned(),
            "tight pin limit falls back cleanly to pageable readahead slots");
    require(fb.pinned_bytes() == fb_staging_pin, "pageable readahead fallback does not add pinned_bytes");
    require(tela::perf::state().format_warnings().find("readahead_pageable_fallback") != std::string::npos,
            "pageable readahead fallback emits perf telemetry warning");
    fb_ring.prefetch();
    for (int p = 0; p < k_pieces; ++p) {
      auto lease = fb_ring.lease(p);
      CUDA_CHECK(cudaMemcpyAsync(back.data(), lease.ptr, k_piece_bytes, cudaMemcpyDeviceToHost, compute.get()));
      CUDA_CHECK(cudaStreamSynchronize(compute.get()));
      const std::size_t base = static_cast<std::size_t>(p) * k_piece_bytes + 123;
      require(std::memcmp(back.data(), ref.data() + base, k_piece_bytes) == 0,
              "pageable fallback readahead piece bit-exact parity");
    }
    require(fb.readahead_hits() == static_cast<std::size_t>(k_pieces) && fb.readahead_pinned_hits() == 0u,
            "tight pin limit served all pieces via pageable fallback path");
    fb.release_staging();
  }
}

}

int main() {
  return test_gpu::run("core_io", [] {
    constexpr std::size_t k_file_bytes = (std::size_t(73) << 20) + 123;
    std::vector<std::uint8_t> ref(k_file_bytes);
    for (std::size_t i = 0; i < k_file_bytes; ++i) {
      ref[i] = static_cast<std::uint8_t>((i * 131 + (i >> 12) * 17 + 5) & 0xff);
    }

    const fs::path path = io_scratch_dir() / ("tela_core_io_" + std::to_string(os::process_id()) + ".bin");
    {
      std::ofstream out(path, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(ref.data()), static_cast<std::streamsize>(ref.size()));
      require(static_cast<bool>(out), "write 73 MiB test file");
    }

    try {
      run_parity_case(path, ref, false);
      run_parity_case(path, ref, true);
      run_edge_cases(path, ref);
      run_bypass_page_cache_parity(path, ref);
      run_download_roundtrip(ref);
      run_readahead_ring_roundtrip(path, ref);
#ifdef _WIN32
      run_partial_upload_retry(path, ref);
      run_cached_retry(path, ref);
#endif
    } catch (...) {
      std::error_code ec;
      fs::remove(path, ec);
      throw;
    }

    std::error_code ec;
    fs::remove(path, ec);
  });
}
