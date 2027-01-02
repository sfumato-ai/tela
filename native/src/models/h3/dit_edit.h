#pragma once

#include "core/arena.h"
#include "models/h3/dit.h"
#include "models/h3/edit_ops.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::model {

class EditState {
 public:
  void init(const Request& request, float* clean_dev, std::size_t video_floats, std::size_t total_floats,
            cudaStream_t stream);

  bool active() const noexcept { return active_; }
  bool is_flowedit() const noexcept { return flowedit_; }
  bool is_unpinned(int step) const noexcept { return blend_until_ > 0 && step >= blend_until_; }
  bool has_blend_post() const noexcept { return margin_band_ != nullptr || plate_mask_ != nullptr; }
  bool has_hybrid_redraw() const noexcept { return x_redraw_ != nullptr; }

  float* d_buf() const noexcept { return d_buf_; }
  float* zs_buf() const noexcept { return zs_buf_; }
  float* eps_buf() const noexcept { return eps_buf_; }
  float* x_redraw() const noexcept { return x_redraw_; }

  void on_denoised_x0(int step, float* denoised, const float* editable_mask, int video_t, int video_h, int video_w,
                      cudaStream_t stream) const;

  void on_step_after_euler(int step, float sigma_next, const Latents& lat, float* x_io, int video_t, int video_h,
                           int video_w, cudaStream_t stream) const;

 private:
  Arena arena_;
  Arena knn_arena_;
  edit::EditPlan plan_{};
  bool active_ = false;
  bool flowedit_ = false;
  int blend_until_ = 0;
  std::size_t video_floats_ = 0;
  std::size_t total_floats_ = 0;
  std::size_t thw_ = 0;

  float* coarse_low_ref_ = nullptr;
  float* coarse_tmp_ = nullptr;
  float* coarse_cur_ = nullptr;
  float* margin_band_ = nullptr;
  float* plate_clean_ = nullptr;
  float* plate_noise_ = nullptr;
  std::uint8_t* plate_mask_ = nullptr;
  float* d_buf_ = nullptr;
  float* zs_buf_ = nullptr;
  float* eps_buf_ = nullptr;
  float* x_redraw_ = nullptr;
};

}  // namespace tela::model
