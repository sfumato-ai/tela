#include "gpu/device_mesh.h"

#include "core/check.h"
#include "core/perf.h"

#include <algorithm>
#include <atomic>
#include <format>
#include <stdexcept>

namespace tela::gpu {

namespace {

int visible_device_count() {
  int count = 0;
  const cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  return count;
}

bool enable_peer(int dst_device, int src_device) {
  if (dst_device == src_device) return true;
  int can = 0;
  CUDA_CHECK(cudaDeviceCanAccessPeer(&can, dst_device, src_device));
  if (can == 0) return false;
  const DeviceGuard guard(dst_device);
  const cudaError_t status = cudaDeviceEnablePeerAccess(src_device, 0);
  if (status == cudaErrorPeerAccessAlreadyEnabled) {
    (void)cudaGetLastError();
    return true;
  }
  CUDA_CHECK(status);
  return true;
}

template <typename Send>
void check_gather(const DeviceMesh& mesh, int rank, std::span<Send> send, std::span<void* const> recv) {
  const int n = mesh.size();
  TELA_CHECK(n > 0, "gpu::gather: a mesh needs at least one device");
  TELA_CHECK(rank >= 0 && rank < n, std::format("gpu::gather: rank {} is outside a mesh of {}", rank, n));
  TELA_CHECK(static_cast<int>(send.size()) == n,
             std::format("gpu::gather: send holds {} pointers for a mesh of {}", send.size(), n));
  TELA_CHECK(static_cast<int>(recv.size()) == n,
             std::format("gpu::gather: recv holds {} pointers for a mesh of {}", recv.size(), n));
}

}

DeviceMesh DeviceMesh::create(std::span<const int> devices, int group_size) {
  TELA_CHECK(!devices.empty(), "gpu::DeviceMesh: a mesh needs at least one device");
  const int visible = visible_device_count();
  TELA_CHECK(visible > 0, "gpu::DeviceMesh: no CUDA device is visible");

  DeviceMesh mesh;
  mesh.devices_.assign(devices.begin(), devices.end());
  for (std::size_t i = 0; i < mesh.devices_.size(); ++i) {
    const int device = mesh.devices_[i];
    TELA_CHECK(device >= 0 && device < visible,
               std::format("gpu::DeviceMesh: device {} is outside the {} visible devices", device, visible));
    const bool duplicate = std::find(mesh.devices_.begin(), mesh.devices_.begin() + static_cast<std::ptrdiff_t>(i),
                                     device) != mesh.devices_.begin() + static_cast<std::ptrdiff_t>(i);
    TELA_CHECK(!duplicate, std::format("gpu::DeviceMesh: device {} appears twice", device));
  }

  const int n = mesh.size();
  mesh.group_size_ = group_size == k_one_group ? n : group_size;
  TELA_CHECK(mesh.group_size_ > 0 && n % mesh.group_size_ == 0,
             std::format("gpu::DeviceMesh: group size {} does not divide a mesh of {}", group_size, n));
  mesh.streams_.reserve(static_cast<std::size_t>(n));
  for (int rank = 0; rank < n; ++rank) {
    const DeviceGuard guard(mesh.devices_[static_cast<std::size_t>(rank)]);
    mesh.streams_.push_back(Stream::create(true));
  }

  mesh.peer_.assign(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0);
  for (int dst = 0; dst < n; ++dst) {
    for (int src = 0; src < n; ++src) {
      const bool ok = enable_peer(mesh.devices_[static_cast<std::size_t>(dst)],
                                  mesh.devices_[static_cast<std::size_t>(src)]);
      mesh.peer_[static_cast<std::size_t>(dst) * static_cast<std::size_t>(n) + static_cast<std::size_t>(src)] =
          ok ? 1 : 0;
      if (!ok) mesh.fully_connected_ = false;
    }
  }
  if (!mesh.fully_connected_) {
    static std::atomic<std::uint64_t> seen_epoch{0};
    perf::state().note_once(seen_epoch, "device_mesh_partial_peer",
                            "some device pairs cannot access peer memory directly");
  }
  return mesh;
}

DeviceMesh DeviceMesh::single(int device) {
  const int one[1] = {device};
  return create(std::span<const int>(one, 1));
}

int DeviceMesh::device_of(int rank) const {
  TELA_CHECK(rank >= 0 && rank < size(),
             std::format("gpu::DeviceMesh: rank {} is outside a mesh of {}", rank, size()));
  return devices_[static_cast<std::size_t>(rank)];
}

cudaStream_t DeviceMesh::stream_of(int rank) const {
  TELA_CHECK(rank >= 0 && rank < size(),
             std::format("gpu::DeviceMesh: rank {} is outside a mesh of {}", rank, size()));
  return streams_[static_cast<std::size_t>(rank)].get();
}

bool DeviceMesh::peer_enabled(int dst_rank, int src_rank) const {
  TELA_CHECK(dst_rank >= 0 && dst_rank < size() && src_rank >= 0 && src_rank < size(),
             std::format("gpu::DeviceMesh: rank pair ({}, {}) is outside a mesh of {}", dst_rank, src_rank, size()));
  return peer_[static_cast<std::size_t>(dst_rank) * static_cast<std::size_t>(size()) +
               static_cast<std::size_t>(src_rank)] != 0;
}

void DeviceMesh::sync() const {
  for (int rank = 0; rank < size(); ++rank) {
    const DeviceGuard guard(device_of(rank));
    CUDA_CHECK(cudaStreamSynchronize(stream_of(rank)));
  }
}

void DeviceMesh::sync_rank(int rank) const {
  const DeviceGuard guard(device_of(rank));
  CUDA_CHECK(cudaStreamSynchronize(stream_of(rank)));
}

void gather_within_group(const DeviceMesh& mesh, int rank, std::span<const void* const> send,
                         std::span<void* const> recv, std::size_t shard_bytes) {
  check_gather(mesh, rank, send, recv);
  if (shard_bytes == 0) return;
  const int k = mesh.group_size();
  auto* out = static_cast<std::byte*>(recv[static_cast<std::size_t>(rank)]);
  TELA_CHECK(out != nullptr, std::format("gpu::gather: rank {} has no receive buffer", rank));
  const DeviceGuard guard(mesh.device_of(rank));
  for (int offset = 0; offset < k; ++offset) {
    const int src = (rank / k) * k + offset;
    const void* in = send[static_cast<std::size_t>(src)];
    TELA_CHECK(in != nullptr, std::format("gpu::gather: rank {} has no send buffer", src));
    std::byte* slot = out + static_cast<std::size_t>(src) * shard_bytes;
    if (src == rank && static_cast<const void*>(slot) == in) continue;
    CUDA_CHECK(cudaMemcpyPeerAsync(slot, mesh.device_of(rank), in, mesh.device_of(src), shard_bytes,
                                   mesh.stream_of(rank)));
  }
}

void gather_between_groups(const DeviceMesh& mesh, int rank, std::span<void* const> recv, std::size_t shard_bytes) {
  check_gather(mesh, rank, recv, recv);
  if (shard_bytes == 0 || mesh.group_count() == 1) return;
  const int k = mesh.group_size();
  const std::size_t span_bytes = static_cast<std::size_t>(k) * shard_bytes;
  auto* out = static_cast<std::byte*>(recv[static_cast<std::size_t>(rank)]);
  TELA_CHECK(out != nullptr, std::format("gpu::gather: rank {} has no receive buffer", rank));
  const DeviceGuard guard(mesh.device_of(rank));
  for (int group = 0; group < mesh.group_count(); ++group) {
    if (group == rank / k) continue;
    const int src = group * k + rank % k;
    void* peer = recv[static_cast<std::size_t>(src)];
    TELA_CHECK(peer != nullptr, std::format("gpu::gather: rank {} has no receive buffer", src));
    const std::size_t offset = static_cast<std::size_t>(group) * span_bytes;
    CUDA_CHECK(cudaMemcpyPeerAsync(out + offset, mesh.device_of(rank), static_cast<std::byte*>(peer) + offset,
                                   mesh.device_of(src), span_bytes, mesh.stream_of(rank)));
  }
}

void all_gather(const DeviceMesh& mesh, std::span<const void* const> send, std::span<void* const> recv,
                std::size_t shard_bytes) {
  const int n = mesh.size();
  for (int rank = 0; rank < n; ++rank) gather_within_group(mesh, rank, send, recv, shard_bytes);
  mesh.sync();
  if (mesh.group_count() == 1) return;
  for (int rank = 0; rank < n; ++rank) gather_between_groups(mesh, rank, recv, shard_bytes);
  mesh.sync();
}

}
