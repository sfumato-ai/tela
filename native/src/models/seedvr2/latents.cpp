#include "models/seedvr2/latents.h"

#include "core/checked.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/scope_guard.h"

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace tela::models::seedvr2 {
namespace {

std::atomic<std::uint64_t> g_latent_spill_note_epoch{0};

void note_latent_spilled() {
  perf::state().note_once(g_latent_spill_note_epoch, "seedvr2_latent_spilled",
                          "SeedVR2 latents spilled to NVMe under tight host RAM");
}

}

LatentStore::LatentStore(int channels, int h_lat, int w_lat, std::size_t ram_budget_bytes,
                         std::filesystem::path spill_dir, std::shared_ptr<SpillSession> shared_spill)
    : channels_(channels),
      h_lat_(h_lat),
      w_lat_(w_lat),
      hw_(checked::mul(h_lat, w_lat)),
      frame_elems_(checked::mul(channels, hw_)),
      frame_bytes_(checked::mul(frame_elems_, sizeof(float))),
      ram_budget_bytes_(ram_budget_bytes),
      spill_dir_(std::move(spill_dir)),
      session_(std::move(shared_spill)) {
  TELA_CHECK(channels > 0 && h_lat > 0 && w_lat > 0, "seedvr2::LatentStore: invalid dimensions");
}

LatentStore::~LatentStore() noexcept { clear(); }

LatentStore::LatentStore(LatentStore&& other) noexcept
    : channels_(std::exchange(other.channels_, 0)),
      h_lat_(std::exchange(other.h_lat_, 0)),
      w_lat_(std::exchange(other.w_lat_, 0)),
      hw_(std::exchange(other.hw_, 0)),
      frame_elems_(std::exchange(other.frame_elems_, 0)),
      frame_bytes_(std::exchange(other.frame_bytes_, 0)),
      ram_budget_bytes_(std::exchange(other.ram_budget_bytes_, 0)),
      spill_dir_(std::move(other.spill_dir_)),
      ram_frames_(std::move(other.ram_frames_)),
      session_(std::move(other.session_)),
      ranges_(std::move(other.ranges_)),
      frame_count_(std::exchange(other.frame_count_, 0)),
      owns_session_(std::exchange(other.owns_session_, false)),
      spilled_(std::exchange(other.spilled_, false)) {}

LatentStore& LatentStore::operator=(LatentStore&& other) noexcept {
  if (this == &other) return *this;
  clear();
  channels_ = std::exchange(other.channels_, 0);
  h_lat_ = std::exchange(other.h_lat_, 0);
  w_lat_ = std::exchange(other.w_lat_, 0);
  hw_ = std::exchange(other.hw_, 0);
  frame_elems_ = std::exchange(other.frame_elems_, 0);
  frame_bytes_ = std::exchange(other.frame_bytes_, 0);
  ram_budget_bytes_ = std::exchange(other.ram_budget_bytes_, 0);
  spill_dir_ = std::move(other.spill_dir_);
  ram_frames_ = std::move(other.ram_frames_);
  session_ = std::move(other.session_);
  ranges_ = std::move(other.ranges_);
  frame_count_ = std::exchange(other.frame_count_, 0);
  owns_session_ = std::exchange(other.owns_session_, false);
  spilled_ = std::exchange(other.spilled_, false);
  return *this;
}

void LatentStore::clear() noexcept {
  ranges_.clear();
  if (owns_session_ && session_) session_->unlink_all();
  session_.reset();
  owns_session_ = false;
  std::vector<float>().swap(ram_frames_);
  frame_count_ = 0;
  spilled_ = false;
}

void LatentStore::migrate_and_append_frames(const float* frames_chw, int count) {
  const std::size_t total_frames = checked::add(std::size_t(frame_count_), std::size_t(count));
  const std::size_t min_free = checked::mul(total_frames, frame_bytes_);

  std::shared_ptr<SpillSession> target_session = session_;
  bool created_session = false;
  if (!target_session) {
    const std::filesystem::path root = spill_dir_.empty() ? parse::default_spill_dir() : spill_dir_;
    target_session = std::make_shared<SpillSession>(root, min_free);
    created_session = true;
  }

  std::vector<SpillRange> new_ranges;
  new_ranges.reserve(total_frames);
  ScopeGuard cleanup_new_session([&] {
    new_ranges.clear();
    if (created_session && target_session) target_session->unlink_all();
  });

  for (int i = 0; i < frame_count_; ++i) {
    const auto* src = reinterpret_cast<const std::byte*>(ram_frames_.data() + std::size_t(i) * frame_elems_);
    new_ranges.push_back(target_session->write_host(src, frame_bytes_));
  }
  for (int i = 0; i < count; ++i) {
    const auto* src = reinterpret_cast<const std::byte*>(frames_chw + std::size_t(i) * frame_elems_);
    new_ranges.push_back(target_session->write_host(src, frame_bytes_));
  }

  cleanup_new_session.dismiss();
  if (created_session) {
    session_ = std::move(target_session);
    owns_session_ = true;
  }
  ranges_.swap(new_ranges);
  std::vector<float>().swap(ram_frames_);
  spilled_ = true;
  frame_count_ = checked::narrow<int>(total_frames);
  note_latent_spilled();
}

void LatentStore::append_frame_chw(const float* frame_chw) {
  TELA_CHECK(frame_chw != nullptr && frame_elems_ > 0, "seedvr2::LatentStore::append_frame_chw: invalid frame");
  if (!spilled_) {
    const std::size_t next_frames = checked::add(std::size_t(frame_count_), std::size_t(1));
    const std::size_t next_bytes = checked::mul(next_frames, frame_bytes_);
    if (next_bytes <= ram_budget_bytes_) {
      const std::size_t old_size = ram_frames_.size();
      ram_frames_.resize(checked::mul(next_frames, frame_elems_));
      std::memcpy(ram_frames_.data() + old_size, frame_chw, frame_bytes_);
      frame_count_ = checked::narrow<int>(next_frames);
      return;
    }
    migrate_and_append_frames(frame_chw, 1);
    return;
  }

  TELA_CHECK(session_ != nullptr, "seedvr2::LatentStore: missing SpillSession");
  ranges_.push_back(session_->write_host(reinterpret_cast<const std::byte*>(frame_chw), frame_bytes_));
  ++frame_count_;
}

void LatentStore::append_slice_cthw(const float* slice_cthw, int count) {
  TELA_CHECK(slice_cthw != nullptr && count > 0 && frame_elems_ > 0,
             "seedvr2::LatentStore::append_slice_cthw: invalid slice");
  const std::size_t next_frames = checked::add(std::size_t(frame_count_), std::size_t(count));
  const std::size_t next_bytes = checked::mul(next_frames, frame_bytes_);

  if (!spilled_ && next_bytes <= ram_budget_bytes_) {
    const std::size_t old_frames = static_cast<std::size_t>(frame_count_);
    ram_frames_.resize(checked::mul(next_frames, frame_elems_));
    for (int fi = 0; fi < count; ++fi) {
      float* dst_frame = ram_frames_.data() + (old_frames + std::size_t(fi)) * frame_elems_;
      for (int c = 0; c < channels_; ++c) {
        const float* src_c = slice_cthw + (std::size_t(c) * count + fi) * hw_;
        std::memcpy(dst_frame + std::size_t(c) * hw_, src_c, hw_ * sizeof(float));
      }
    }
    frame_count_ = checked::narrow<int>(next_frames);
    return;
  }

  std::vector<float> packed(checked::mul(std::size_t(count), frame_elems_));
  for (int fi = 0; fi < count; ++fi) {
    float* dst_frame = packed.data() + std::size_t(fi) * frame_elems_;
    for (int c = 0; c < channels_; ++c) {
      const float* src_c = slice_cthw + (std::size_t(c) * count + fi) * hw_;
      std::memcpy(dst_frame + std::size_t(c) * hw_, src_c, hw_ * sizeof(float));
    }
  }

  if (!spilled_) {
    migrate_and_append_frames(packed.data(), count);
    return;
  }

  TELA_CHECK(session_ != nullptr, "seedvr2::LatentStore: missing SpillSession");
  std::vector<SpillRange> appended;
  appended.reserve(static_cast<std::size_t>(count));
  for (int fi = 0; fi < count; ++fi) {
    const auto* src = reinterpret_cast<const std::byte*>(packed.data() + std::size_t(fi) * frame_elems_);
    appended.push_back(session_->write_host(src, frame_bytes_));
  }
  ranges_.reserve(ranges_.size() + appended.size());
  for (SpillRange& r : appended) ranges_.push_back(std::move(r));
  frame_count_ = checked::narrow<int>(next_frames);
}

void LatentStore::reserve_zeroed_ram(int total_frames) {
  TELA_CHECK(!spilled_ && total_frames > 0 && frame_elems_ > 0,
             "seedvr2::LatentStore::reserve_zeroed_ram: invalid state or count");
  const std::size_t total_bytes = checked::mul(std::size_t(total_frames), frame_bytes_);
  TELA_CHECK(total_bytes <= ram_budget_bytes_, "seedvr2::LatentStore::reserve_zeroed_ram: exceeds RAM budget");
  ram_frames_.assign(checked::mul(std::size_t(total_frames), frame_elems_), 0.0f);
  frame_count_ = total_frames;
}

void LatentStore::truncate_ram_frames(int total_frames) {
  TELA_CHECK(!spilled_ && total_frames >= 0 && total_frames <= frame_count_,
             "seedvr2::LatentStore::truncate_ram_frames: invalid count");
  ram_frames_.resize(checked::mul(std::size_t(total_frames), frame_elems_));
  frame_count_ = total_frames;
}

float* LatentStore::mutable_ram_frame_chw(int frame_idx) {
  TELA_CHECK(!spilled_ && frame_idx >= 0 && frame_idx < frame_count_,
             "seedvr2::LatentStore::mutable_ram_frame_chw: out of bounds");
  return ram_frames_.data() + std::size_t(frame_idx) * frame_elems_;
}

void LatentStore::read_range_into(int frame_idx, float* dst_chw) const {
  const SpillRange& r = ranges_[static_cast<std::size_t>(frame_idx)];
  TELA_CHECK(r.file != nullptr && r.bytes == frame_bytes_ && r.file_offset <= r.file->size() &&
                 r.bytes <= r.file->size() - r.file_offset,
             "seedvr2::LatentStore: invalid spilled range");
  std::memcpy(dst_chw, r.file->data() + r.file_offset, frame_bytes_);
}

void LatentStore::read_frame_chw(int frame_idx, float* dst_chw) const {
  TELA_CHECK(dst_chw != nullptr && frame_idx >= 0 && frame_idx < frame_count_,
             "seedvr2::LatentStore::read_frame_chw: out of bounds");
  if (!spilled_) {
    std::memcpy(dst_chw, ram_frames_.data() + std::size_t(frame_idx) * frame_elems_, frame_bytes_);
    return;
  }
  read_range_into(frame_idx, dst_chw);
}

void LatentStore::read_chunk_cthw(int lat_start, int lat_count, float* dst_cthw) const {
  TELA_CHECK(dst_cthw != nullptr && lat_start >= 0 && lat_count > 0 && lat_start <= frame_count_ &&
                 lat_count <= frame_count_ - lat_start,
             "seedvr2::LatentStore::read_chunk_cthw: out of bounds");
  std::vector<float> scratch;
  if (spilled_) scratch.resize(frame_elems_);
  for (int fi = 0; fi < lat_count; ++fi) {
    const float* frame_src = nullptr;
    if (!spilled_) {
      frame_src = ram_frames_.data() + std::size_t(lat_start + fi) * frame_elems_;
    } else {
      read_range_into(lat_start + fi, scratch.data());
      frame_src = scratch.data();
    }
    for (int c = 0; c < channels_; ++c) {
      float* dst_c = dst_cthw + (std::size_t(c) * lat_count + fi) * hw_;
      std::memcpy(dst_c, frame_src + std::size_t(c) * hw_, hw_ * sizeof(float));
    }
  }
}

}
