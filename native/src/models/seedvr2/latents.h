#pragma once

#include "core/spill_file.h"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <vector>

namespace tela::models::seedvr2 {

class LatentStore {
 public:
  LatentStore() noexcept = default;
  LatentStore(int channels, int h_lat, int w_lat, std::size_t ram_budget_bytes, std::filesystem::path spill_dir,
              std::shared_ptr<SpillSession> shared_spill = nullptr);
  ~LatentStore() noexcept;
  LatentStore(const LatentStore&) = delete;
  LatentStore& operator=(const LatentStore&) = delete;
  LatentStore(LatentStore&& other) noexcept;
  LatentStore& operator=(LatentStore&& other) noexcept;

  void append_frame_chw(const float* frame_chw);
  void append_slice_cthw(const float* slice_cthw, int count);

  void reserve_zeroed_ram(int total_frames);
  void truncate_ram_frames(int total_frames);
  float* mutable_ram_frame_chw(int frame_idx);

  void read_frame_chw(int frame_idx, float* dst_chw) const;
  void read_chunk_cthw(int lat_start, int lat_count, float* dst_cthw) const;

  void clear() noexcept;

  int channels() const noexcept { return channels_; }
  int h_lat() const noexcept { return h_lat_; }
  int w_lat() const noexcept { return w_lat_; }
  int frame_count() const noexcept { return frame_count_; }
  std::size_t frame_elems() const noexcept { return frame_elems_; }
  std::size_t frame_bytes() const noexcept { return frame_bytes_; }
  std::size_t ram_budget_bytes() const noexcept { return ram_budget_bytes_; }
  std::size_t ram_bytes() const noexcept { return spilled_ ? 0u : ram_frames_.size() * sizeof(float); }
  std::size_t spill_bytes() const noexcept { return spilled_ ? std::size_t(frame_count_) * frame_bytes_ : 0u; }
  bool is_spilled() const noexcept { return spilled_; }

 private:
  void migrate_and_append_frames(const float* frames_chw, int count);
  void read_range_into(int frame_idx, float* dst_chw) const;

  int channels_ = 0;
  int h_lat_ = 0;
  int w_lat_ = 0;
  std::size_t hw_ = 0;
  std::size_t frame_elems_ = 0;
  std::size_t frame_bytes_ = 0;
  std::size_t ram_budget_bytes_ = 0;
  std::filesystem::path spill_dir_;

  std::vector<float> ram_frames_;
  std::shared_ptr<SpillSession> session_;
  std::vector<SpillRange> ranges_;
  int frame_count_ = 0;
  bool owns_session_ = false;
  bool spilled_ = false;
};

}
