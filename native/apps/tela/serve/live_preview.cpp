#include "serve/live_preview.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/ring.h"
#include "engine/media.h"
#include "preview.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <format>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace tela::cli {
namespace {

constexpr int k_preview_max_edge = 256;
constexpr int k_latent_channels = 24;
constexpr int k_latent_scale = 16;
constexpr int k_preview_slots = 2;

void preview_dimensions(int src_w, int src_h, int& out_w, int& out_h) {
  if (src_w <= 0 || src_h <= 0) {
    out_w = out_h = 0;
    return;
  }
  const int long_edge = std::max(src_w, src_h);
  const double scale = long_edge > k_preview_max_edge ? double(k_preview_max_edge) / double(long_edge) : 1.0;
  out_w = std::max(1, int(std::lround(double(src_w) * scale)));
  out_h = std::max(1, int(std::lround(double(src_h) * scale)));
}

void blit_frame(std::vector<std::uint8_t>& strip, int strip_w, int fw, int fh, int index,
                const std::uint8_t* frame) {
  const std::size_t row_bytes = std::size_t(fw) * 3u;
  const std::size_t stride = std::size_t(strip_w) * 3u;
  for (int y = 0; y < fh; ++y)
    std::memcpy(strip.data() + std::size_t(y) * stride + std::size_t(index) * row_bytes,
                frame + std::size_t(y) * row_bytes, row_bytes);
}

PreviewUpdate finish_update(const PreviewUpdate& info, const std::vector<std::uint8_t>& strip) {
  PreviewUpdate out = info;
  const std::vector<std::uint8_t> png =
      engine::encode_png_rgb(strip.data(), info.frame_width * info.frame_count, info.frame_height);
  out.png = std::make_shared<const std::string>(reinterpret_cast<const char*>(png.data()), png.size());
  return out;
}

}  // namespace

struct LivePreviewCapture::State {
  struct Pending {
    bool latent = false;
    bool gpu_copy = false;
    int device = 0;
    int step = 0;
    int steps = 0;
    int frame_count = 0;
    int raw_width = 0;
    int raw_height = 0;
    int frame_width = 0;
    int frame_height = 0;
    float fps = 0.f;
  };

  struct Slot {
    bool busy = false;
    Pending meta;
    std::vector<std::uint8_t> host;
    std::unique_ptr<Pinned> pinned;
    gpu::Event copy_done;
  };

  tela_engine* engine = nullptr;
  std::function<void(PreviewUpdate)> sink;
  std::mutex mu;
  std::condition_variable cv;
  std::thread worker;
  std::array<Slot, k_preview_slots> slots;
  std::deque<int> ready;
  int next_slot = 0;
  bool stopping = false;
  bool failed = false;
  bool error_logged = false;

  State(tela_engine* enc, std::function<void(PreviewUpdate)> cb)
      : engine(enc), sink(std::move(cb)) {
    worker = std::thread([this] { run(); });
  }

  ~State() noexcept {
    {
      std::lock_guard<std::mutex> lock(mu);
      stopping = true;
    }
    cv.notify_all();
    if (worker.joinable()) worker.join();
  }

  void note_error(std::string_view message) noexcept {
    bool emit = false;
    {
      std::lock_guard<std::mutex> lock(mu);
      if (!error_logged) error_logged = emit = true;
    }
    if (emit) warn("preview", std::format("serve live preview skipped: {}", message));
  }

  void abort() noexcept {
    std::lock_guard<std::mutex> lock(mu);
    failed = true;
    cv.notify_all();
  }

  int acquire_slot(std::unique_lock<std::mutex>& lock) {
    const int idx = next_slot;
    cv.wait(lock, [&] { return stopping || failed || !slots[std::size_t(idx)].busy; });
    if (stopping || failed) return -1;
    next_slot = 1 - idx;
    slots[std::size_t(idx)].busy = true;
    return idx;
  }

  void submit(const tela_progress_event& ev) {
    const std::uint8_t* frames = nullptr;
    int frame_count = 0, width = 0, height = 0;
    float fps = 0.f;
    if (engine && tela_get_preview_frames(engine, &frames, &frame_count, &width, &height, &fps) == 0 &&
        frames && frame_count > 0 && width > 0 && height > 0) {
      submit_vae(ev, frames, frame_count, width, height, fps);
      return;
    }
    submit_linear(ev);
  }

  void submit_vae(const tela_progress_event& ev, const std::uint8_t* src, int count, int width, int height,
                  float fps) {
    const int n = std::min(count, k_max_preview_frames);
    int picks[k_max_preview_frames] = {};
    for (int i = 0; i < n; ++i)
      picks[i] = n == 1 ? 0 : int(std::lround(double(i) * double(count - 1) / double(n - 1)));
    int fw = 0, fh = 0;
    preview_dimensions(width, height, fw, fh);
    if (fw <= 0 || fh <= 0) return;
    const std::size_t frame_bytes = std::size_t(width) * std::size_t(height) * 3u;
    const std::size_t scaled_bytes = std::size_t(fw) * std::size_t(fh) * 3u;
    std::unique_lock<std::mutex> lock(mu);
    const int idx = acquire_slot(lock);
    if (idx < 0) return;
    Slot& slot = slots[std::size_t(idx)];
    slot.host.resize(std::size_t(n) * scaled_bytes);
    for (int i = 0; i < n; ++i)
      downsample_rgb_box(src + std::size_t(picks[i]) * frame_bytes, width, height,
                         slot.host.data() + std::size_t(i) * scaled_bytes, fw, fh);
    slot.meta = Pending{};
    slot.meta.step = ev.step;
    slot.meta.steps = ev.steps;
    slot.meta.frame_count = n;
    slot.meta.raw_width = width;
    slot.meta.raw_height = height;
    slot.meta.frame_width = fw;
    slot.meta.frame_height = fh;
    slot.meta.fps = fps;
    ready.push_back(idx);
    cv.notify_all();
  }

  void submit_linear(const tela_progress_event& ev) {
    if (!ev.denoised || ev.video_t <= 0 || ev.video_h <= 0 || ev.video_w <= 0) return;
    if (ev.latent_channels != 0 && ev.latent_channels != k_latent_channels) return;
    const std::vector<int> picks = select_keyframe_indices(ev.video_t, k_max_preview_frames);
    if (picks.empty()) return;
    const int n = int(picks.size());
    const int display_w = ev.width > 0 ? ev.width : ev.video_w * k_latent_scale;
    const int display_h = ev.height > 0 ? ev.height : ev.video_h * k_latent_scale;
    int fw = 0, fh = 0;
    preview_dimensions(display_w, display_h, fw, fh);
    if (fw <= 0 || fh <= 0) return;
    const std::size_t hw = std::size_t(ev.video_h) * std::size_t(ev.video_w);
    const std::size_t frame_floats = std::size_t(k_latent_channels) * hw;
    const std::size_t bytes = std::size_t(n) * frame_floats * sizeof(float);
    std::unique_lock<std::mutex> lock(mu);
    const int idx = acquire_slot(lock);
    if (idx < 0) return;
    Slot& slot = slots[std::size_t(idx)];
    if (!slot.pinned || slot.pinned->size() < bytes) slot.pinned = std::make_unique<Pinned>(bytes);
    auto* dst = reinterpret_cast<float*>(slot.pinned->data());
    slot.meta = Pending{};
    slot.meta.latent = true;
    slot.meta.step = ev.step;
    slot.meta.steps = ev.steps;
    slot.meta.frame_count = n;
    slot.meta.raw_width = ev.video_w;
    slot.meta.raw_height = ev.video_h;
    slot.meta.frame_width = fw;
    slot.meta.frame_height = fh;
    if (ev.is_device) {
      CUDA_CHECK(cudaGetDevice(&slot.meta.device));
      slot.copy_done = gpu::Event::create();
      const cudaStream_t stream = static_cast<cudaStream_t>(ev.cuda_stream);
      const std::size_t hw_bytes = hw * sizeof(float);
      for (int i = 0; i < n; ++i) {
        const std::size_t t = std::size_t(picks[std::size_t(i)]);
        CUDA_CHECK(cudaMemcpy2DAsync(dst + std::size_t(i) * frame_floats, hw_bytes,
                                     ev.denoised + t * hw, std::size_t(ev.video_t) * hw_bytes, hw_bytes,
                                     k_latent_channels, cudaMemcpyDeviceToHost, stream));
      }
      slot.copy_done.record(stream);
      slot.meta.gpu_copy = true;
    } else {
      const std::size_t stride = std::size_t(ev.video_t) * hw;
      for (int i = 0; i < n; ++i) {
        const std::size_t t = std::size_t(picks[std::size_t(i)]);
        for (int c = 0; c < k_latent_channels; ++c)
          std::memcpy(dst + std::size_t(i) * frame_floats + std::size_t(c) * hw,
                      ev.denoised + std::size_t(c) * stride + t * hw, hw * sizeof(float));
      }
    }
    ready.push_back(idx);
    cv.notify_all();
  }

  PreviewUpdate build_vae(const Slot& slot, const Pending& p) const {
    const int fw = p.frame_width, fh = p.frame_height, n = p.frame_count, strip_w = fw * n;
    const std::size_t frame_bytes = std::size_t(fw) * std::size_t(fh) * 3u;
    std::vector<std::uint8_t> strip(std::size_t(strip_w) * std::size_t(fh) * 3u);
    for (int i = 0; i < n; ++i)
      blit_frame(strip, strip_w, fw, fh, i, slot.host.data() + std::size_t(i) * frame_bytes);
    PreviewUpdate info;
    info.source = "vae";
    info.step = p.step;
    info.steps = p.steps;
    info.frame_count = n;
    info.frame_width = fw;
    info.frame_height = fh;
    info.fps = p.fps;
    return finish_update(info, strip);
  }

  PreviewUpdate build_linear(const Slot& slot, const Pending& p) const {
    const int n = p.frame_count, lw = p.raw_width, lh = p.raw_height;
    const int fw = p.frame_width, fh = p.frame_height, strip_w = fw * n;
    const std::size_t latent_hw = std::size_t(lw) * std::size_t(lh);
    const std::size_t frame_floats = std::size_t(k_latent_channels) * latent_hw;
    const auto* src = reinterpret_cast<const float*>(slot.pinned->data());
    std::vector<std::uint8_t> projected(latent_hw * 3u);
    std::vector<std::uint8_t> scaled(std::size_t(fw) * std::size_t(fh) * 3u);
    std::vector<std::uint8_t> strip(std::size_t(strip_w) * std::size_t(fh) * 3u);
    for (int i = 0; i < n; ++i) {
      project_latent_rgb(src + std::size_t(i) * frame_floats, lh, lw, projected.data());
      resize_rgb(projected.data(), lw, lh, scaled.data(), fw, fh);
      blit_frame(strip, strip_w, fw, fh, i, scaled.data());
    }
    PreviewUpdate info;
    info.source = "linear";
    info.step = p.step;
    info.steps = p.steps;
    info.frame_count = n;
    info.frame_width = fw;
    info.frame_height = fh;
    info.fps = 0.f;
    return finish_update(info, strip);
  }

  void run() noexcept {
    while (true) {
      int idx = -1;
      Pending p;
      {
        std::unique_lock<std::mutex> lock(mu);
        cv.wait(lock, [&] { return stopping || !ready.empty(); });
        if (ready.empty() && stopping) break;
        idx = ready.front();
        ready.pop_front();
        p = slots[std::size_t(idx)].meta;
      }
      try {
        if (p.gpu_copy) {
          gpu::DeviceGuard guard(p.device);
          gpu::sync_download(slots[std::size_t(idx)].copy_done);
        }
        PreviewUpdate update = p.latent ? build_linear(slots[std::size_t(idx)], p)
                                        : build_vae(slots[std::size_t(idx)], p);
        if (sink) sink(std::move(update));
      } catch (const std::exception& err) {
        note_error(err.what());
      } catch (...) {
        note_error("unknown preview error");
      }
      {
        std::lock_guard<std::mutex> lock(mu);
        slots[std::size_t(idx)].busy = false;
      }
      cv.notify_all();
    }
  }
};

LivePreviewCapture::LivePreviewCapture(tela_engine* engine, std::function<void(PreviewUpdate)> sink)
    : state_(std::make_unique<State>(engine, std::move(sink))) {}

LivePreviewCapture::~LivePreviewCapture() noexcept = default;

void LivePreviewCapture::submit(const tela_progress_event& event) noexcept {
  if (!state_ || event.stage != TELA_STAGE_STEP_X0) return;
  try {
    state_->submit(event);
  } catch (...) {
    state_->abort();
    state_->note_error("preview capture failed");
  }
}

}  // namespace tela::cli
