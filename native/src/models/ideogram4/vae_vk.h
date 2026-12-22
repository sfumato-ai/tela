#pragma once

#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace tela::ideogram4_vae_vk {

struct ConvW {
  int out_c = 0, in_c = 0, k = 3;
  vk::Buffer w{}, b{};
};

struct NormW {
  int channels = 0;
  vk::Buffer w{}, b{};
};

struct ResnetW {
  NormW norm1{}, norm2{};
  ConvW conv1{}, conv2{};
  ConvW shortcut{};
  bool has_shortcut = false;
};

struct Config {
  int z_channels = 0;
  int ch = 0;
  int groups = 32;
  std::array<int, 4> ch_mult = {1, 2, 4, 4};
  float eps = 1e-6f;
  bool diffusers_keys = false;

  static bool matches(const Safetensors& st) noexcept;
  static Config probe(const Safetensors& st);
};

struct MidAttnW {
  NormW norm{};
  ConvW q{}, k{}, v{}, proj_out{};
  bool valid() const noexcept { return q.w.valid() && k.w.valid() && v.w.valid() && proj_out.w.valid(); }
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
  std::vector<std::uint8_t> decode_rgb24(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& lat_chw,
                                         int lat_h, int lat_w) const;

 private:
  Config cfg_{};
  ConvW post_quant_conv_{};
  ConvW conv_in_{};
  ResnetW mid1_{}, mid2_{};
  MidAttnW mid_attn_{};
  struct UpStage {
    std::array<ResnetW, 3> blocks{};
    ConvW upsample{};
    bool has_upsample = false;
  };
  std::array<UpStage, 4> up_{};
  NormW norm_out_{};
  ConvW conv_out_{};
};

}
