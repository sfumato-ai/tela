#pragma once

#include "core/bump.h"
#include "models/common/fit.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <type_traits>

namespace h3::vae {

inline constexpr int k_clip_length = 17;
inline constexpr int k_token_drop = 3;
inline constexpr int k_vae_ratio = 16;
inline constexpr int k_vae_ratio_t = 4;
inline constexpr int k_tile_size = 256;
inline constexpr int k_latent_channels = 24;
inline constexpr int k_ring_slots = 2;
inline constexpr std::size_t k_blas_ws_bytes = std::size_t(4) << 20;

inline constexpr float k_imagenet_mean[3] = {0.485f, 0.456f, 0.406f};
inline constexpr float k_imagenet_std[3] = {0.229f, 0.224f, 0.225f};

struct VitStaticDims {
  int layers = 0, dim = 0, reg_tokens = 0, proj_out_dim = 0;
  std::size_t align_f32 = 256, align_f16 = 256;
};

template <class StaticT>
inline void carve_vit_static(Bump& b, StaticT& s, const VitStaticDims& d) {
  const std::size_t vec_l = std::size_t(d.layers) * d.dim;
  using ProjBiasT = std::remove_pointer_t<decltype(s.proj_out_b)>;
  const std::size_t bias_align = std::is_same_v<ProjBiasT, __half> ? d.align_f16 : d.align_f32;
  s.post_q_w = b.alloc<float>(std::size_t(k_latent_channels) * k_latent_channels, d.align_f32);
  s.post_q_b = b.alloc<float>(k_latent_channels, d.align_f32);
  s.x_emb_w = b.alloc<float>(std::size_t(d.dim) * k_latent_channels, d.align_f32);
  s.x_emb_b = b.alloc<float>(d.dim, d.align_f32);
  s.reg_tokens = b.alloc<float>(std::size_t(d.reg_tokens) * d.dim, d.align_f32);
  s.norm1 = b.alloc<float>(vec_l, d.align_f32);
  s.scale1 = b.alloc<float>(vec_l, d.align_f32);
  s.norm2 = b.alloc<float>(vec_l, d.align_f32);
  s.scale2 = b.alloc<float>(vec_l, d.align_f32);
  s.norm_out_w = b.alloc<float>(d.dim, d.align_f32);
  s.norm_out_b = b.alloc<float>(d.dim, d.align_f32);
  s.proj_out_w = b.alloc<__half>(std::size_t(d.proj_out_dim) * d.dim, d.align_f16);
  s.proj_out_b = b.alloc<ProjBiasT>(d.proj_out_dim, bias_align);
}

}
