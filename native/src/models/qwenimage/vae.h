#pragma once

#include "core/heap.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "models/wan_vae/blocks.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace tela::qwenimage::vae {

inline constexpr int k_spatial_ratio = 16;

using wan_vae::Act;
using wan_vae::Attention;
using wan_vae::Conv;
using wan_vae::padded_channels;
using wan_vae::Pool;
using wan_vae::Resnet;
using wan_vae::Tap;

struct Config {
  int image_channels = 0;     // 4: RGB plus the alpha a photo pipeline pads opaque
  int z_dim = 0;              // 64 latent channels; the encoder emits twice that
  int base_dim = 0;           // 96
  int decoder_base_dim = 0;   // 144
  int res_blocks = 0;         // 2 for the encoder, one more per stage in the decoder
  std::vector<int> dim_mult;  // [1, 2, 4, 8, 8]

  int stages() const noexcept { return int(dim_mult.size()); }
  int encoder_dim(int stage) const noexcept;  // channels entering stage `stage`
  int decoder_dim(int stage) const noexcept;

  static Config load(const Safetensors& st);
};

bool is_vae_checkpoint(const Safetensors& st);

std::span<const float> latents_mean();
std::span<const float> latents_std();

struct Stage {
  std::vector<Resnet> resnets;
  Conv resample{};
  bool has_resample = false;
  int in_dim = 0, out_dim = 0;
  bool temporal = false;
};

struct Half {
  Conv conv_in{};
  std::vector<Stage> stages;
  Resnet mid_first{}, mid_second{};
  Attention mid_attn{};
  const __half* norm_out = nullptr;
  Conv conv_out{};
};

struct Weights {
  Half encoder, decoder;
  Conv quant{}, post_quant{};
  const float* mean = nullptr;
  const float* std_dev = nullptr;
  const float* inv_std = nullptr;
};

std::size_t vram_bytes(const Config& cfg);
Weights load(const Safetensors& st, const Config& cfg, Heap& heap, cudaStream_t stream);

std::size_t encode_scratch_bytes(const Config& cfg, int height, int width);
std::size_t decode_scratch_bytes(const Config& cfg, int height, int width);

void encode(const Config& cfg, const Weights& w, const std::uint8_t* rgb, int height, int width,
            void* scratch, std::size_t scratch_bytes, float* latent, cudaStream_t stream, Tap tap = nullptr,
            void* user = nullptr);

void decode(const Config& cfg, const Weights& w, const float* latent, int height, int width,
            void* scratch, std::size_t scratch_bytes, std::uint8_t* rgb, cudaStream_t stream,
            Tap tap = nullptr, void* user = nullptr);

}
