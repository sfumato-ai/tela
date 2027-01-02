#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::model::edit::kernels {

void blend_step(const float* x_euler, const float* clean_src, const float* noise_src, const float* editable_mask,
                const float* margin_band, float margin_weight, const float* plate_clean, const float* plate_noise,
                const std::uint8_t* plate_mask, float sigma_next, std::size_t video_floats, int channels,
                std::size_t thw, float* x_out, cudaStream_t stream);

void box_blur_2d(const float* src, float* tmp, float* dst, int c, int t, int h, int w, int radius,
                 cudaStream_t stream);

void coarse_lock_apply(float* x0_io, const float* low_ref, const float* editable_mask, float* tmp, float* low_cur,
                       int c, int t, int h, int w, int radius, bool per_elem_mask, cudaStream_t stream);

void philox_normal(float* dst, std::size_t count, std::uint64_t seed, std::uint64_t stream_id, cudaStream_t stream);

void flowedit_prepare_zs(const float* z_clean, const float* eps, const float* d_buf, float sigma,
                         std::size_t video_floats, std::size_t total_floats, float* z_s_out, float* x_tgt_out,
                         cudaStream_t stream);

void flowedit_update_d(const float* x0_tgt, const float* x0_src, const float* mask_w, float sigma_cur, float sigma_next,
                       std::size_t video_floats, float* d_io, cudaStream_t stream);

void flowedit_compose_x0(const float* z_clean, const float* d_buf, std::size_t video_floats, float* out,
                         cudaStream_t stream);

void flowedit_hybrid_blend(const float* x_redraw_next, const float* z_clean, const float* d_buf, const float* mask_w,
                           float r_ratio, float redraw_strength, std::size_t video_floats, float* x_redraw_io,
                           cudaStream_t stream);

std::size_t knn_scratch_bytes(int c, int h, int w) noexcept;

void knn_fill_rings_gpu(float* z_io, const std::uint8_t* hole_mask, const std::uint8_t* exclude_mask, int c, int t,
                        int h, int w, float row_weight, int max_rings, void* scratch, std::size_t scratch_bytes,
                        cudaStream_t stream);

}  // namespace tela::model::edit::kernels
