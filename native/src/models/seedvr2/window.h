#pragma once

#include "core/function_ref.h"
#include "models/seedvr2/config.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <utility>
#include <vector>

namespace tela::models::seedvr2 {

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

struct TileRange {
  int y0 = 0, y1 = 0, x0 = 0, x1 = 0;
};

struct StreamBudgetInput {
  int t_lat = 0;
  int t_out = 0;
  int h_pad = 0;
  int w_pad = 0;
  int target_h = 0;
  int target_w = 0;
  int out_h = 0;
  int out_w = 0;
  int channels = k_latent_channels;
  std::size_t headroom_bytes = 0;
  bool is_tiled_decode = false;
  bool is_streamed_sink = false;
};

struct StreamBudgetPlan {
  std::size_t latent_ram_budget_bytes = 0;
  std::size_t dit_chunk_host_budget_bytes = 0;
  std::size_t decode_window_ram_bytes = 0;
  int decode_win_lat = 0;
  int decode_overlap_lat = 0;
  std::size_t peak_host_bytes = 0;
};

struct DecodeWindow {
  int lat_start = 0;
  int lat_count = 0;
  int drop_head_pix = 0;
  int fade_pix = 0;
  int emit_pix_start = 0;
  int emit_pix_count = 0;
  int tail_pix_count = 0;
  bool operator==(const DecodeWindow&) const = default;
};

class OverlapTail {
 public:
  OverlapTail(int channels, int h_lat, int w_lat, int effective_overlap);

  void push(const TemporalChunk& chunk, const float* chunk_cthw, int next_chunk_start,
            FunctionRef<void(const float* frame_chw)> emit_frame);
  void finish(FunctionRef<void(const float* frame_chw)> emit_frame);

  int buffered_frames() const noexcept { return static_cast<int>(tail_.size()); }

 private:
  std::vector<float> acquire_frame();
  void recycle_frame(std::vector<float>&& frame) noexcept;

  int channels_ = 0;
  std::size_t hw_ = 0;
  std::size_t frame_elems_ = 0;
  int effective_overlap_ = 0;
  int buf_start_ = 0;
  int filled_ = 0;
  std::deque<std::vector<float>> tail_;
  std::vector<std::vector<float>> pool_;
};

int round_half_to_even(double v) noexcept;
std::pair<int, int> pad_spatial_dims(int h, int w, int factor = 16) noexcept;
int pad_temporal_frames(int frames) noexcept;

std::vector<WindowSlice> make_windows(int t, int h, int w, bool shifted);
WindowPlan build_window_plan(int t, int h, int w, int txt_len, bool shifted);

int plan_auto_batch_frames(int t_lat, int h_lat, int w_lat, int dim, std::size_t vram_usable_bytes,
                           std::size_t host_chunk_budget_bytes = 0) noexcept;
StreamBudgetPlan plan_stream_budget(const StreamBudgetInput& input) noexcept;
std::vector<DecodeWindow> plan_decode_windows(int t_lat, int t_out, int win_lat);

std::vector<TemporalChunk> make_temporal_chunks(int t_lat, int batch_frames, int overlap, int& effective_overlap);
std::vector<float> hann_crossfade_weights(int fade);
std::vector<float> decode_crossfade_weights(int fade);

std::vector<TileRange> build_tile_ranges(int h, int w, int ti_h, int ti_w, int ov_h, int ov_w);
std::vector<TileRange> pick_auto_tile_grid(int h, int w, int ov, int align, std::size_t budget_bytes,
                                           const std::function<std::size_t(int, int)>& measure_tile_bytes);
void accumulate_tile_weights(int tile_h, int tile_w, int ys, int xs, bool has_top, bool has_bottom, bool has_left,
                             bool has_right, int full_w, int blend_ov, std::vector<float>& wh, std::vector<float>& ww,
                             std::vector<float>& weight_acc);

}
