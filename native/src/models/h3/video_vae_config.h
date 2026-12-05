#pragma once

#include "models/common/fit.h"

#include <cstddef>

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

}
