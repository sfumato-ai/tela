#pragma once

#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace tela::seedvr2_vae_vk {

struct Conv3W {
  int out_c = 0, in_c = 0, kt = 3, kh = 3, kw = 3;
  vk::Buffer w{}, b{};
};

struct NormW {
  int channels = 0;
  vk::Buffer w{}, b{};
};

struct Res3W {
  NormW norm1{}, norm2{};
  Conv3W conv1{}, conv2{}, shortcut{};
  bool has_shortcut = false;
};

struct Config {
  int z_channels = 16;
  int groups = 32;
  float eps = 1e-6f;
  float inv_scale = 1.0f / 0.9152f;
  int up_blocks = 0;

  static bool matches(const Safetensors& st) noexcept;
  static Config probe(const Safetensors& st);
};

struct UpStageW {
  std::vector<Res3W> resnets;
  Conv3W upsample_conv{};
  bool has_upsample = false;
  int temporal_up = 1;
};

class Decoder {
 public:
  Decoder() noexcept = default;
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;
  Decoder(Decoder&&) noexcept = default;
  Decoder& operator=(Decoder&&) noexcept = default;

  static Decoder load(vk::Context& ctx, const std::filesystem::path& path);
  static Decoder load(vk::Context& ctx, const Safetensors& st);

  const Config& config() const noexcept { return cfg_; }
  std::vector<std::uint8_t> decode_rgb24(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& lat_cthw,
                                         int lat_t, int lat_h, int lat_w) const;

 private:
  Config cfg_{};
  Conv3W conv_in_{};
  std::vector<Res3W> mid_res_;
  std::vector<UpStageW> up_stages_;
  NormW norm_out_{};
  Conv3W conv_out_{};
};

}
