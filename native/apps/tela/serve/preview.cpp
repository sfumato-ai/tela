#include "serve/preview.h"

#include "core/check.h"
#include "core/os.h"
#include "engine/media.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

namespace tela::cli {

ServePreviewCapture::ServePreviewCapture(PreviewFn on_preview, int max_edge)
    : on_preview_(std::move(on_preview)), max_edge_(std::max(16, max_edge)) {
  worker_ = std::thread([this] { worker_loop(); });
}

ServePreviewCapture::~ServePreviewCapture() noexcept { finish(); }

void ServePreviewCapture::finish() noexcept {
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (finished_) return;
    finished_ = true;
    stop_ = true;
  }
  cv_.notify_all();
  if (worker_.joinable()) worker_.join();
  if (device_ >= 0) {
    gpu::NothrowDeviceGuard dg(device_);
    for (Slot& s : slots_) {
      if (s.dma_pending) {
        s.dma_done.sync_nothrow();
        s.dma_pending = false;
      }
      s.dma_done.reset();
    }
  }
}

void ServePreviewCapture::prepare_sample_buffers(const tela_progress_event& ev) {
  const int channels = ev.latent_channels;
  const std::size_t latent_floats =
      (channels == k_latent_rgb_channels && ev.video_h > 0 && ev.video_w > 0)
          ? (std::size_t(channels) * std::size_t(ev.video_h) * std::size_t(ev.video_w))
          : 0;
  const std::size_t rgb_bytes =
      (ev.width > 0 && ev.height > 0) ? (std::size_t(ev.width) * std::size_t(ev.height) * 3) : 0;
  const bool need_device = ev.cuda_stream != nullptr;
  const bool need_latent_grow = latent_floats > prepared_latent_floats_;
  const bool need_rgb_grow = rgb_bytes > prepared_rgb_bytes_;
  const bool need_events = need_device && !events_created_;
  if (!need_latent_grow && !need_rgb_grow && !need_events) return;

  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] {
      return stop_ || (slots_[0].state != SlotState::reading && slots_[1].state != SlotState::reading);
    });
    if (stop_) return;
    slots_[0].state = SlotState::free;
    slots_[1].state = SlotState::free;
    latest_slot_ = -1;
  }

  if (need_device && device_ < 0) {
    if (cudaGetDevice(&device_) != cudaSuccess) {
      (void)cudaGetLastError();
      device_ = -1;
    }
  }
  if (need_events && device_ >= 0) {
    gpu::NothrowDeviceGuard dg(device_);
    for (Slot& s : slots_) {
      if (s.dma_pending) {
        s.dma_done.sync_nothrow();
        s.dma_pending = false;
      }
      if (!s.dma_done) s.dma_done = gpu::Event::create();
    }
    events_created_ = true;
  }
  if (need_latent_grow) {
    const std::size_t need_bytes = latent_floats * sizeof(float);
    const std::size_t avail = os::host_mem_info().effective_available_bytes();
    const bool allow_pin = need_device && (avail == 0 || need_bytes * 2 <= avail / 4);
    for (Slot& s : slots_) {
      if (s.dma_pending) {
        gpu::NothrowDeviceGuard dg(device_);
        s.dma_done.sync_nothrow();
        s.dma_pending = false;
      }
      if (allow_pin) {
        s.pinned_latent.reset();
        s.pinned_latent = std::make_unique<Pinned>(need_bytes);
        s.pinned_floats = latent_floats;
      }
      s.host_latent.resize(latent_floats);
    }
    prepared_latent_floats_ = latent_floats;
  }
  if (need_rgb_grow) {
    for (Slot& s : slots_) s.rgb_buf.reserve(rgb_bytes);
    prepared_rgb_bytes_ = rgb_bytes;
  }
}

int ServePreviewCapture::try_claim_write_slot_locked() noexcept {
  auto dma_is_idle = [&](Slot& s) noexcept -> bool {
    if (!s.dma_pending) return true;
    if (!s.dma_done) {
      s.dma_pending = false;
      return true;
    }
    try {
      if (s.dma_done.query()) {
        s.dma_pending = false;
        return true;
      }
    } catch (...) {
      return false;
    }
    return false;
  };

  for (int i = 0; i < 2; ++i) {
    Slot& s = slots_[std::size_t(i)];
    if (s.state == SlotState::free && dma_is_idle(s)) {
      s.state = SlotState::writing;
      return i;
    }
  }
  for (int i = 0; i < 2; ++i) {
    Slot& s = slots_[std::size_t(i)];
    if (s.state == SlotState::ready && dma_is_idle(s)) {
      s.state = SlotState::writing;
      if (latest_slot_ == i) latest_slot_ = -1;
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return i;
    }
  }
  dropped_.fetch_add(1, std::memory_order_relaxed);
  return -1;
}

void ServePreviewCapture::handle_frame_event(const tela_progress_event& ev) {
  const bool has_rgb = (ev.decoded_rgb != nullptr && ev.decoded_w > 0 && ev.decoded_h > 0);
  const int channels = ev.latent_channels;
  const bool has_latent = (!has_rgb && ev.denoised != nullptr && ev.video_t > 0 && ev.video_h > 0 && ev.video_w > 0 &&
                           channels == k_latent_rgb_channels);
  if (!has_rgb && !has_latent) return;

  if (!ev.is_device && has_latent && prepared_latent_floats_ == 0) prepare_sample_buffers(ev);

  int wi = -1;
  std::uint64_t seq = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) return;
    wi = try_claim_write_slot_locked();
    if (wi < 0) return;
    seq = ++next_seq_;
  }

  bool committed = false;
  const ScopeGuard revert_slot{[&] {
    if (committed) return;
    std::lock_guard<std::mutex> lk(mu_);
    slots_[std::size_t(wi)].state = SlotState::free;
  }};

  Slot& slot = slots_[std::size_t(wi)];
  if (has_rgb) {
    const std::size_t bytes = std::size_t(ev.decoded_w) * std::size_t(ev.decoded_h) * 3;
    if (slot.rgb_buf.capacity() < bytes) slot.rgb_buf.reserve(bytes);
    slot.rgb_buf.resize(bytes);
    std::memcpy(slot.rgb_buf.data(), ev.decoded_rgb, bytes);
    const auto [tw, th] = fit_preview_pixels(ev.decoded_w, ev.decoded_h, max_edge_);
    slot.dma_pending = false;
    slot.meta = FrameMeta{true, false, ev.step, ev.steps, 0, ev.decoded_w, ev.decoded_h, tw, th, seq};
  } else {
    const std::size_t hw = std::size_t(ev.video_h) * std::size_t(ev.video_w);
    const std::size_t frame_floats = std::size_t(channels) * hw;
    const int mid_t = ev.video_t / 2;
    bool from_pinned = false;
    if (ev.is_device) {
      if (!slot.pinned_latent || slot.pinned_floats < frame_floats || !slot.dma_done || !ev.cuda_stream) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      const std::size_t hw_bytes = hw * sizeof(float);
      auto* dst = reinterpret_cast<float*>(slot.pinned_latent->data());
      auto stream = static_cast<cudaStream_t>(ev.cuda_stream);
      CUDA_CHECK(cudaMemcpy2DAsync(dst, hw_bytes, ev.denoised + std::size_t(mid_t) * hw,
                                   std::size_t(ev.video_t) * hw_bytes, hw_bytes, std::size_t(channels),
                                   cudaMemcpyDeviceToHost, stream));
      slot.dma_done.record(stream);
      slot.dma_pending = true;
      from_pinned = true;
    } else {
      if (slot.host_latent.size() < frame_floats) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      const std::size_t stride = std::size_t(ev.video_t) * hw;
      for (int c = 0; c < channels; ++c) {
        std::memcpy(slot.host_latent.data() + std::size_t(c) * hw,
                    ev.denoised + std::size_t(c) * stride + std::size_t(mid_t) * hw, hw * sizeof(float));
      }
      slot.dma_pending = false;
    }
    const int ref_w = ev.width > 0 ? ev.width : ev.video_w;
    const int ref_h = ev.height > 0 ? ev.height : ev.video_h;
    const auto [tw, th] = fit_preview_pixels(ref_w, ref_h, max_edge_);
    slot.meta = FrameMeta{false, from_pinned, ev.step, ev.steps, channels, ev.video_w, ev.video_h, tw, th, seq};
  }

  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!stop_) {
      slot.state = SlotState::ready;
      latest_slot_ = wi;
      committed = true;
    }
  }
  if (committed) cv_.notify_one();
}

void ServePreviewCapture::on_event(const tela_progress_event& ev) {
  if (!on_preview_) return;
  switch (ev.stage) {
    case TELA_STAGE_SAMPLE_START: prepare_sample_buffers(ev); break;
    case TELA_STAGE_STEP_X0:
    case TELA_STAGE_DECODE_DONE: handle_frame_event(ev); break;
    default: break;
  }
}

void ServePreviewCapture::encode_and_publish(const Slot& slot, std::vector<std::uint8_t>& scratch_rgb,
                                             std::vector<std::uint8_t>& resized_rgb) {
  const FrameMeta& m = slot.meta;
  if (m.target_w <= 0 || m.target_h <= 0) return;
  const std::uint8_t* src_rgb = nullptr;
  int enc_w = m.target_w;
  int enc_h = m.target_h;

  if (m.is_rgb) {
    if (m.src_w == m.target_w && m.src_h == m.target_h) {
      src_rgb = slot.rgb_buf.data();
    } else {
      resized_rgb.resize(std::size_t(m.target_w) * std::size_t(m.target_h) * 3);
      downsample_rgb_box(slot.rgb_buf.data(), m.src_w, m.src_h, resized_rgb.data(), m.target_w, m.target_h);
      src_rgb = resized_rgb.data();
    }
  } else {
    const float* z0 = (m.from_pinned && slot.pinned_latent)
                          ? reinterpret_cast<const float*>(slot.pinned_latent->data())
                          : slot.host_latent.data();
    scratch_rgb.resize(std::size_t(m.src_w) * std::size_t(m.src_h) * 3);
    if (!project_latent_rgb(z0, m.channels, m.src_h, m.src_w, scratch_rgb.data())) return;
    if (m.src_w == m.target_w && m.src_h == m.target_h) {
      src_rgb = scratch_rgb.data();
    } else {
      resized_rgb.resize(std::size_t(m.target_w) * std::size_t(m.target_h) * 3);
      resize_rgb(scratch_rgb.data(), m.src_w, m.src_h, resized_rgb.data(), m.target_w, m.target_h);
      src_rgb = resized_rgb.data();
    }
  }

  const std::vector<std::uint8_t> png_vec = engine::encode_png(src_rgb, enc_w, enc_h);
  auto png = std::make_shared<std::string>(reinterpret_cast<const char*>(png_vec.data()), png_vec.size());
  published_.fetch_add(1, std::memory_order_relaxed);
  on_preview_(PreviewFrame{std::move(png), m.step, m.steps, enc_w, enc_h, m.seq});
}

void ServePreviewCapture::worker_loop() {
  std::vector<std::uint8_t> scratch_rgb;
  std::vector<std::uint8_t> resized_rgb;
  while (true) {
    int ri = -1;
    {
      std::unique_lock<std::mutex> lk(mu_);
      const auto has_pending = [&] {
        return latest_slot_ >= 0 && slots_[std::size_t(latest_slot_)].state == SlotState::ready;
      };
      cv_.wait(lk, [&] { return stop_ || has_pending(); });
      if (!has_pending()) return;
      ri = latest_slot_;
      latest_slot_ = -1;
      slots_[std::size_t(ri)].state = SlotState::reading;
    }
    Slot& slot = slots_[std::size_t(ri)];
    if (slot.dma_pending) {
      gpu::NothrowDeviceGuard dg(device_);
      slot.dma_done.sync_nothrow();
      slot.dma_pending = false;
    }
    try {
      encode_and_publish(slot, scratch_rgb, resized_rgb);
    } catch (...) {}
    {
      std::lock_guard<std::mutex> lk(mu_);
      slot.state = SlotState::free;
    }
    cv_.notify_all();
  }
}

}
