#include "models/h3/dit_edit.h"

#include "core/bump.h"
#include "core/check.h"
#include "models/h3/kernels/edit_ops.h"

#include <algorithm>
#include <stdexcept>

namespace tela::model {

void EditState::init(const Request& request, float* clean_dev, std::size_t video_floats, std::size_t total_floats,
                     cudaStream_t stream) {
  plan_ = request.edit;
  active_ = plan_.has_sampler_edit();
  flowedit_ = plan_.is_flowedit();
  blend_until_ = plan_.blend_until;
  video_floats_ = video_floats;
  total_floats_ = std::max(video_floats, total_floats);
  thw_ = std::size_t(std::max(0, request.video_t)) * std::size_t(std::max(0, request.video_h)) *
         std::size_t(std::max(0, request.video_w));

  coarse_low_ref_ = coarse_tmp_ = coarse_cur_ = nullptr;
  margin_band_ = plate_clean_ = plate_noise_ = nullptr;
  plate_mask_ = nullptr;
  d_buf_ = zs_buf_ = eps_buf_ = x_redraw_ = nullptr;
  if (!active_ || video_floats_ == 0) return;

  if (request.edit_state.has_gpu_knn() && clean_dev != nullptr && request.edit_state.gpu_knn_hole.size() == thw_ &&
      thw_ > 0) {
    const std::size_t k_scratch =
        edit::kernels::knn_scratch_bytes(latent_channels, request.video_h, request.video_w);
    const bool has_excl = request.edit_state.gpu_knn_exclude.size() == thw_;
    Bump km = Bump::measure();
    km.alloc<std::uint8_t>(thw_, 256);
    if (has_excl) km.alloc<std::uint8_t>(thw_, 256);
    km.alloc<std::byte>(k_scratch, 256);
    knn_arena_.resize(km.bytes());
    Bump kb = Bump::over(knn_arena_.at(0), knn_arena_.capacity());
    auto* d_hole = kb.alloc<std::uint8_t>(thw_, 256);
    std::uint8_t* d_excl = has_excl ? kb.alloc<std::uint8_t>(thw_, 256) : nullptr;
    void* d_sc = kb.alloc<std::byte>(k_scratch, 256);
    CUDA_CHECK(cudaMemcpyAsync(d_hole, request.edit_state.gpu_knn_hole.data(), thw_, cudaMemcpyHostToDevice, stream));
    if (d_excl) {
      CUDA_CHECK(
          cudaMemcpyAsync(d_excl, request.edit_state.gpu_knn_exclude.data(), thw_, cudaMemcpyHostToDevice, stream));
    }
    edit::kernels::knn_fill_rings_gpu(clean_dev, d_hole, d_excl, latent_channels, request.video_t, request.video_h,
                                      request.video_w, request.edit_state.gpu_knn_row_weight,
                                      request.edit_state.gpu_knn_max_rings, d_sc, k_scratch, stream);
  }

  const bool has_plate = request.edit_state.has_plate();
  const bool has_margin = request.edit_state.has_margin() || plan_.margin.active();
  const std::size_t bytes = edit::vram_bytes(plan_, video_floats_, total_floats_, has_plate, has_margin);
  if (bytes == 0) return;
  arena_.resize(bytes);
  Bump b = Bump::over(arena_.at(0), arena_.capacity());

  if (plan_.coarse_lock.active()) {
    coarse_low_ref_ = b.alloc<float>(video_floats_, 256);
    coarse_tmp_ = b.alloc<float>(video_floats_, 256);
    coarse_cur_ = b.alloc<float>(video_floats_, 256);
  }
  if (has_margin) {
    margin_band_ = b.alloc<float>(video_floats_, 256);
    if (request.edit_state.margin_band.size() == thw_ && thw_ > 0) {
      CUDA_CHECK(cudaMemcpyAsync(margin_band_, request.edit_state.margin_band.data(), thw_ * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
    } else {
      CUDA_CHECK(cudaMemsetAsync(margin_band_, 0, video_floats_ * sizeof(float), stream));
    }
  }
  if (has_plate) {
    plate_clean_ = b.alloc<float>(video_floats_, 256);
    plate_noise_ = b.alloc<float>(video_floats_, 256);
    plate_mask_ = b.alloc<std::uint8_t>(video_floats_, 256);
    if (request.edit_state.plate_clean.size() != video_floats_ ||
        request.edit_state.plate_noise.size() != video_floats_ || request.edit_state.plate_mask.size() != thw_)
      throw std::invalid_argument("EditState: plate buffer shape mismatch");
    CUDA_CHECK(cudaMemcpyAsync(plate_clean_, request.edit_state.plate_clean.data(), video_floats_ * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(plate_noise_, request.edit_state.plate_noise.data(), video_floats_ * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(plate_mask_, request.edit_state.plate_mask.data(), thw_ * sizeof(std::uint8_t),
                               cudaMemcpyHostToDevice, stream));
  }
  if (flowedit_) {
    d_buf_ = b.alloc<float>(video_floats_, 256);
    eps_buf_ = b.alloc<float>(video_floats_, 256);
    zs_buf_ = b.alloc<float>(total_floats_, 256);
    CUDA_CHECK(cudaMemsetAsync(d_buf_, 0, video_floats_ * sizeof(float), stream));
    if (plan_.flowedit.redraw_strength > 0.f) {
      x_redraw_ = b.alloc<float>(total_floats_, 256);
      CUDA_CHECK(cudaMemsetAsync(x_redraw_, 0, total_floats_ * sizeof(float), stream));
    }
  }
}

void EditState::on_denoised_x0(int step, float* denoised, const float* editable_mask, int video_t, int video_h,
                               int video_w, cudaStream_t stream) const {
  if (!coarse_low_ref_ || !denoised) return;
  const int at = plan_.coarse_lock.at_step;
  const int blur = plan_.coarse_lock.blur;
  if (step == at) {
    edit::kernels::box_blur_2d(denoised, coarse_tmp_, coarse_low_ref_, latent_channels, video_t, video_h, video_w, blur,
                               stream);
  } else if (step > at) {
    edit::kernels::coarse_lock_apply(denoised, coarse_low_ref_, editable_mask, coarse_tmp_, coarse_cur_,
                                     latent_channels, video_t, video_h, video_w, blur, true, stream);
  }
}

void EditState::on_step_after_euler(int step, float sigma_next, const Latents& lat, float* x_io, int video_t,
                                    int video_h, int video_w, cudaStream_t stream) const {
  if (!active_ || flowedit_ || !has_blend_post()) return;
  if (blend_until_ > 0 && step >= blend_until_) return;
  const std::size_t thw = std::size_t(video_t) * std::size_t(video_h) * std::size_t(video_w);
  const float mw = edit::margin_weight_at(plan_.margin, step, blend_until_);
  if (mw <= 0.f && plate_mask_ == nullptr) return;
  edit::kernels::blend_step(x_io, lat.clean, lat.noise, lat.mask, margin_band_, mw, plate_clean_, plate_noise_,
                            plate_mask_, sigma_next, video_floats_, latent_channels, thw, x_io, stream);
}

}  // namespace tela::model
