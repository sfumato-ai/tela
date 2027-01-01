#pragma once

#include "core/cuda_raii.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tela::gpu {

inline constexpr int k_one_group = 0;

// An ordered set of cooperating devices. Rank indexes that order, so the rank owning a shard
// also fixes its layout slot on every device in the mesh.
class DeviceMesh {
 public:
  DeviceMesh() = default;

  static DeviceMesh create(std::span<const int> devices, int group_size = k_one_group);
  static DeviceMesh single(int device);

  int size() const noexcept { return static_cast<int>(devices_.size()); }
  int group_size() const noexcept { return group_size_; }
  int group_count() const noexcept { return size() / group_size_; }
  int device_of(int rank) const;
  cudaStream_t stream_of(int rank) const;

  bool peer_enabled(int dst_rank, int src_rank) const;
  bool fully_connected() const noexcept { return fully_connected_; }

  void sync() const;
  void sync_rank(int rank) const;

 private:
  std::vector<int> devices_;
  std::vector<Stream> streams_;
  std::vector<std::uint8_t> peer_;
  int group_size_ = 1;
  bool fully_connected_ = true;
};

// Each rank contributes `shard_bytes` at send[rank]; recv[rank] takes the layout of mesh.size()
// shards in rank order. A grouped mesh gathers inside a group first, then swaps whole group spans.
void all_gather(const DeviceMesh& mesh, std::span<const void* const> send, std::span<void* const> recv,
                std::size_t shard_bytes);

// One rank's share of the same gather, for a caller that drives each rank from its own thread. A
// barrier over every rank has to sit between the two calls, since the second reads the first's writes.
void gather_within_group(const DeviceMesh& mesh, int rank, std::span<const void* const> send,
                         std::span<void* const> recv, std::size_t shard_bytes);
void gather_between_groups(const DeviceMesh& mesh, int rank, std::span<void* const> recv, std::size_t shard_bytes);

}
