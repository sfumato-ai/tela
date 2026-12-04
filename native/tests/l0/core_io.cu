#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/pinned_uploader.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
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
    for (std::size_t i = 0; i < mf.size(); i += 4096) acc = static_cast<std::uint8_t>(acc ^ static_cast<std::uint8_t>(mf.data()[i]));
    (void)acc;
  }

  const std::vector<SliceSpec> specs = {
      {0, 1},
      {17, 4095},
      {4096, 4096},
      {12289, 4097},
      {40960, 128 * 1024},
      {200000, 31337},
      {512 * 1024, (std::size_t(1) << 20) + 19},
      {2 * 1024 * 1024 + 13, std::size_t(70) << 20},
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
            std::string("read_host_batch mismatch warm=") + (warm ? "1" : "0") + " len=" + std::to_string(s.len));
    dst_off += s.len;
  }

  void* aligned_dst = os::alloc_host(std::size_t(1) << 20);
  std::memset(aligned_dst, 0xee, std::size_t(1) << 20);
  if (!warm) evict_cache(path);
  host_loader.read_host(aligned_dst, {mf.data() + 4096, std::size_t(1) << 20, &mf, 4096});
  require(std::memcmp(aligned_dst, ref.data() + 4096, std::size_t(1) << 20) == 0, "aligned direct bypass parity");
  os::free_host(aligned_dst, std::size_t(1) << 20);

  if (!warm) evict_cache(path);
  h3::Arena dev_buf; dev_buf.resize(total_bytes);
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
            std::string("upload_batch mismatch warm=") + (warm ? "1" : "0") + " len=" + std::to_string(s.len));
    dst_off += s.len;
  }
}

}

int main() {
  return check::run("core_io", [] {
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
    } catch (...) {
      std::error_code ec;
      fs::remove(path, ec);
      throw;
    }

    std::error_code ec;
    fs::remove(path, ec);
  });
}
