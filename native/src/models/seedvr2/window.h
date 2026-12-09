#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace h3::models::seedvr2 {

struct WindowSlice {
  int t0 = 0, t1 = 0;
  int h0 = 0, h1 = 0;
  int w0 = 0, w1 = 0;

  int ft() const noexcept { return t1 - t0; }
  int fh() const noexcept { return h1 - h0; }
  int fw() const noexcept { return w1 - w0; }
  int tokens() const noexcept { return ft() * fh() * fw(); }
  bool operator==(const WindowSlice&) const = default;
};

struct alignas(16) WindowRowMeta {
  std::int32_t src_idx = 0;
  std::int16_t ft = 0, fh = 0, fw = 0;
  std::int16_t win_t = 0, win_h = 0, win_w = 0;
  std::int16_t is_txt = 0;
  std::int16_t pad = 0;
};
static_assert(sizeof(WindowRowMeta) == 20 || sizeof(WindowRowMeta) == 32);

struct WindowPlan {
  int t = 0, h = 0, w = 0, txt_len = 0;
  bool shifted = false;
  int num_windows = 0;
  int total_rows = 0;
  std::vector<WindowSlice> windows;
  std::vector<std::int32_t> cu_seqlens;
  std::vector<WindowRowMeta> row_meta;
  std::vector<std::int32_t> vid_scatter_src;
  std::vector<std::int32_t> txt_win_offsets;
};

struct TemporalChunk {
  int start = 0;
  int len = 0;
  bool operator==(const TemporalChunk&) const = default;
};

int round_half_to_even(double v) noexcept;
std::pair<int, int> pad_spatial_dims(int h, int w, int factor = 16) noexcept;
int pad_temporal_frames(int frames) noexcept;

std::vector<WindowSlice> make_windows(int t, int h, int w, bool shifted);
WindowPlan build_window_plan(int t, int h, int w, int txt_len, bool shifted);

std::vector<TemporalChunk> make_temporal_chunks(int t_lat, int batch_frames, int overlap, int& effective_overlap);
std::vector<float> hann_crossfade_weights(int fade);

}
