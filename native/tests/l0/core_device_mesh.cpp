#include "common/gpu_support.h"
#include "core/device_mesh.h"

#include <barrier>
#include <thread>

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using tela::gpu::DeviceMesh;

constexpr int k_words = 4096;
constexpr std::size_t k_shard_bytes = static_cast<std::size_t>(k_words) * sizeof(std::uint32_t);

std::uint32_t pattern_of(int rank) noexcept { return 0xC0DE0000u + static_cast<std::uint32_t>(rank); }

class DeviceBuffer {
 public:
  DeviceBuffer(int device, std::size_t bytes) : device_(device) {
    const tela::gpu::DeviceGuard guard(device);
    CUDA_CHECK(cudaMalloc(&ptr_, bytes));
    CUDA_CHECK(cudaMemset(ptr_, 0, bytes));
  }
  ~DeviceBuffer() noexcept {
    if (!ptr_) return;
    const tela::gpu::NothrowDeviceGuard guard(device_);
    (void)cudaFree(ptr_);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)), device_(other.device_) {}

  void* get() const noexcept { return ptr_; }
  void* word_at(int word) const noexcept {
    return static_cast<std::byte*>(ptr_) + static_cast<std::size_t>(word) * sizeof(std::uint32_t);
  }

 private:
  void* ptr_ = nullptr;
  int device_ = 0;
};

void write_words(const DeviceBuffer& buffer, int first_word, int words, std::uint32_t value) {
  const std::vector<std::uint32_t> host(static_cast<std::size_t>(words), value);
  CUDA_CHECK(cudaMemcpy(buffer.word_at(first_word), host.data(), host.size() * sizeof(std::uint32_t),
                        cudaMemcpyHostToDevice));
}

std::vector<std::uint32_t> read_words(const DeviceBuffer& buffer, int words) {
  std::vector<std::uint32_t> host(static_cast<std::size_t>(words), 0u);
  CUDA_CHECK(cudaMemcpy(host.data(), buffer.get(), host.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
  return host;
}

// Every rank's slot must hold that rank's pattern, so a shard routed to the wrong offset shows up.
void require_gathered(const std::vector<DeviceBuffer>& recvs, int n, const std::string& label) {
  for (int dst = 0; dst < n; ++dst) {
    const std::vector<std::uint32_t> host = read_words(recvs[static_cast<std::size_t>(dst)], k_words * n);
    for (int src = 0; src < n; ++src) {
      for (int word = 0; word < k_words; ++word) {
        const std::uint32_t got = host[static_cast<std::size_t>(src * k_words + word)];
        if (got == pattern_of(src)) continue;
        check::require(false, label + ": rank " + std::to_string(dst) + " slot " + std::to_string(src) + " word " +
                                  std::to_string(word) + " holds " + std::to_string(got) + " not " +
                                  std::to_string(pattern_of(src)));
      }
    }
  }
}

void test_construction() {
  check::require(!check::error_of([] { (void)DeviceMesh::create(std::span<const int>{}); }).empty(),
                 "an empty mesh must fail closed");
  const int twice[2] = {0, 0};
  check::require(!check::error_of([&] { (void)DeviceMesh::create(std::span<const int>(twice, 2)); }).empty(),
                 "a device listed twice must fail closed");
  const int absent[1] = {1 << 20};
  check::require(!check::error_of([&] { (void)DeviceMesh::create(std::span<const int>(absent, 1)); }).empty(),
                 "a device outside the visible set must fail closed");
  const int one[1] = {0};
  check::require(!check::error_of([&] { (void)DeviceMesh::create(std::span<const int>(one, 1), 2); }).empty(),
                 "a group size that does not divide the mesh must fail closed");
  check::require(!check::error_of([&] { (void)DeviceMesh::create(std::span<const int>(one, 1), -1); }).empty(),
                 "a negative group size must fail closed");
}

void test_single_device_mesh() {
  const DeviceMesh mesh = DeviceMesh::single(0);
  check::require(mesh.size() == 1 && mesh.device_of(0) == 0, "a single mesh holds exactly device 0");
  check::require(mesh.group_size() == 1 && mesh.group_count() == 1, "an ungrouped mesh is one group of every rank");
  check::require(mesh.fully_connected() && mesh.peer_enabled(0, 0), "a device always reaches itself");
  check::require(mesh.stream_of(0) != nullptr, "every rank needs its own stream");
  check::require(!check::error_of([&] { (void)mesh.device_of(1); }).empty(), "rank 1 is outside a mesh of one");
  check::require(!check::error_of([&] { (void)mesh.peer_enabled(0, 1); }).empty(), "a pair outside the mesh fails");
}

void test_gather(const std::vector<int>& devices, int group) {
  const DeviceMesh mesh = DeviceMesh::create(devices, group);
  const int n = mesh.size();
  std::vector<DeviceBuffer> sends, recvs;
  sends.reserve(static_cast<std::size_t>(n));
  recvs.reserve(static_cast<std::size_t>(n));
  std::vector<const void*> send_ptrs;
  std::vector<void*> recv_ptrs;
  for (int rank = 0; rank < n; ++rank) {
    sends.emplace_back(mesh.device_of(rank), k_shard_bytes);
    recvs.emplace_back(mesh.device_of(rank), k_shard_bytes * static_cast<std::size_t>(n));
    write_words(sends.back(), 0, k_words, pattern_of(rank));
    send_ptrs.push_back(sends.back().get());
    recv_ptrs.push_back(recvs.back().get());
  }
  tela::gpu::all_gather(mesh, send_ptrs, recv_ptrs, k_shard_bytes);
  require_gathered(recvs, n, "out of place gather over " + std::to_string(n) + " in groups of " + std::to_string(mesh.group_size()));
}

void test_gather_in_place(const std::vector<int>& devices, int group) {
  const DeviceMesh mesh = DeviceMesh::create(devices, group);
  const int n = mesh.size();
  std::vector<DeviceBuffer> recvs;
  recvs.reserve(static_cast<std::size_t>(n));
  std::vector<const void*> send_ptrs;
  std::vector<void*> recv_ptrs;
  for (int rank = 0; rank < n; ++rank) {
    recvs.emplace_back(mesh.device_of(rank), k_shard_bytes * static_cast<std::size_t>(n));
    write_words(recvs.back(), rank * k_words, k_words, pattern_of(rank));
    send_ptrs.push_back(recvs.back().word_at(rank * k_words));
    recv_ptrs.push_back(recvs.back().get());
  }
  tela::gpu::all_gather(mesh, send_ptrs, recv_ptrs, k_shard_bytes);
  require_gathered(recvs, n, "in place gather over " + std::to_string(n) + " in groups of " + std::to_string(mesh.group_size()));
}

void test_gather_threaded(const std::vector<int>& devices, int group) {
  const DeviceMesh mesh = DeviceMesh::create(devices, group);
  const int n = mesh.size();
  std::vector<DeviceBuffer> sends, recvs;
  sends.reserve(static_cast<std::size_t>(n));
  recvs.reserve(static_cast<std::size_t>(n));
  std::vector<const void*> send_ptrs;
  std::vector<void*> recv_ptrs;
  for (int rank = 0; rank < n; ++rank) {
    sends.emplace_back(mesh.device_of(rank), k_shard_bytes);
    recvs.emplace_back(mesh.device_of(rank), k_shard_bytes * static_cast<std::size_t>(n));
    write_words(sends.back(), 0, k_words, pattern_of(rank));
    send_ptrs.push_back(sends.back().get());
    recv_ptrs.push_back(recvs.back().get());
  }

  std::barrier staged(n);
  std::vector<std::string> failures(static_cast<std::size_t>(n));
  std::vector<std::thread> drivers;
  drivers.reserve(static_cast<std::size_t>(n));
  for (int rank = 0; rank < n; ++rank) {
    drivers.emplace_back([&, rank] {
      try {
        tela::gpu::gather_within_group(mesh, rank, send_ptrs, recv_ptrs, k_shard_bytes);
        mesh.sync_rank(rank);
        staged.arrive_and_wait();
        tela::gpu::gather_between_groups(mesh, rank, recv_ptrs, k_shard_bytes);
        mesh.sync_rank(rank);
      } catch (const std::exception& e) {
        failures[static_cast<std::size_t>(rank)] = e.what();
        staged.arrive_and_drop();
      }
    });
  }
  for (std::thread& driver : drivers) driver.join();
  for (int rank = 0; rank < n; ++rank) {
    check::require(failures[static_cast<std::size_t>(rank)].empty(),
                   "rank " + std::to_string(rank) + " threw: " + failures[static_cast<std::size_t>(rank)]);
  }
  require_gathered(recvs, n,
                   "threaded gather over " + std::to_string(n) + " in groups of " + std::to_string(mesh.group_size()));
}

void test_gather_guards() {
  const DeviceMesh mesh = DeviceMesh::single(0);
  const DeviceBuffer send(0, k_shard_bytes);
  const DeviceBuffer recv(0, k_shard_bytes);
  write_words(send, 0, k_words, pattern_of(0));
  const std::vector<const void*> send_ptrs{send.get()};
  const std::vector<void*> recv_ptrs{recv.get()};

  check::require(!check::error_of([&] {
                    tela::gpu::all_gather(mesh, std::span<const void* const>{}, recv_ptrs, k_shard_bytes);
                  }).empty(),
                 "a send span that misses a rank must fail closed");
  check::require(!check::error_of([&] {
                    tela::gpu::all_gather(mesh, send_ptrs, std::span<void* const>{}, k_shard_bytes);
                  }).empty(),
                 "a receive span that misses a rank must fail closed");
  const std::vector<void*> null_recv{nullptr};
  check::require(!check::error_of([&] { tela::gpu::all_gather(mesh, send_ptrs, null_recv, k_shard_bytes); }).empty(),
                 "a rank without a receive buffer must fail closed");

  tela::gpu::all_gather(mesh, send_ptrs, recv_ptrs, 0);
  const std::vector<std::uint32_t> host = read_words(recv, k_words);
  check::require(std::all_of(host.begin(), host.end(), [](std::uint32_t v) { return v == 0u; }),
                 "a zero length gather must leave the receive buffer alone");
}

}

int main() {
  return test_gpu::run("core_device_mesh", [] {
    const test_gpu::VramScope vram;
    test_construction();
    test_single_device_mesh();
    test_gather_guards();
    int visible = 0;
    CUDA_CHECK(cudaGetDeviceCount(&visible));
    const int widest = std::min(visible, 4);
    std::vector<int> devices;
    for (int device = 0; device < widest; ++device) {
      devices.push_back(device);
      const int n = static_cast<int>(devices.size());
      for (int group = 1; group <= n; ++group) {
        if (n % group != 0) continue;
        test_gather(devices, group);
        test_gather_in_place(devices, group);
        test_gather_threaded(devices, group);
      }
    }
    std::printf("core_device_mesh: gathered across meshes of 1..%d of %d visible devices\n", widest, visible);
    vram.check_clean("core_device_mesh");
  });
}
