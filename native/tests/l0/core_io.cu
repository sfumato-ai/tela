#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "test_gpu_utils.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#  include <fcntl.h>
#  include <unistd.h>
#endif

using check::require;
namespace fs = std::filesystem;
namespace os = h3::os;

namespace {

struct EnvRestore {
  std::string key;
  std::string prev;
  bool had = false;
  explicit EnvRestore(const char* k) : key(k) {
    const std::string v = os::env_var(k);
    if (!v.empty()) {
      prev = v;
      had = true;
    }
  }
  ~EnvRestore() {
    if (had) os::set_env(key.c_str(), prev.c_str());
    else os::unset_env(key.c_str());
  }
};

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

  h3::PinnedUploader host_loader("test_core_io_host");
  std::vector<std::byte> host_out(total_bytes, std::byte{0xdd});
  std::vector<h3::HostCopy> host_batch;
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
  h3::Arena dev_buf;
  dev_buf.resize(total_bytes);
  h3::gpu::Stream stream = h3::gpu::Stream::create();
  h3::PinnedUploader dev_loader("test_core_io_dev");
  std::vector<h3::DevCopy> dev_batch;
  dst_off = 0;
  for (const SliceSpec& s : specs) {
    dev_batch.push_back({dev_buf.at(dst_off), {mf.data() + s.off, s.len, &mf, s.off}});
    dst_off += s.len;
  }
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

  h3::PinnedUploader loader("test_core_io_edge");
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

  EnvRestore guard("H3_HOST_RAM_MB");
  os::set_env("H3_HOST_RAM_MB", "1");
  h3::PinnedUploader low_ram_loader("test_core_io_lowram");
  h3::Arena dev_buf;
  dev_buf.resize(std::size_t(1) << 20);
  h3::gpu::Stream stream = h3::gpu::Stream::create();
  const h3::DevCopy copy{dev_buf.at(0), {mf.data() + 123, std::size_t(1) << 20, &mf, 123}};
  low_ram_loader.upload_batch(std::span<const h3::DevCopy>(&copy, 1), stream.get());
  require(!low_ram_loader.ready(), "low host RAM must fall back to ready() == false");
  std::vector<std::byte> back(std::size_t(1) << 20);
  CUDA_CHECK(cudaMemcpyAsync(back.data(), dev_buf.at(0), back.size(), cudaMemcpyDeviceToHost, stream.get()));
  CUDA_CHECK(cudaStreamSynchronize(stream.get()));
  require(std::memcmp(back.data(), ref.data() + 123, back.size()) == 0, "ready() == false fallback bit-exact");
}

}

int main() {
  return check::run("core_io", [] {
    test_gpu::require_cuda();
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
    } catch (...) {
      std::error_code ec;
      fs::remove(path, ec);
      throw;
    }

    std::error_code ec;
    fs::remove(path, ec);
  });
}
