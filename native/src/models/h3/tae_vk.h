#pragma once

#include "core/vk.h"
#include "kernels/vk/ops.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace tela::tae_vk {

struct VideoResult {
  std::vector<std::uint8_t> rgb;
  int frame_count = 0;
  int width = 0;
  int height = 0;
  float fps = 0.f;
};

struct ConvW {
  int k = 0, c = 0, r = 0, s = 0;
  vk::Buffer w;
  vk::Buffer b;
};

struct MemBlockW {
  ConvW conv0;
  ConvW conv2;
  ConvW conv4;
};

struct StageW {
  std::array<MemBlockW, 3> blocks;
  ConvW tgrow_1x;
  ConvW tgrow_2x;
  bool has_tgrow_2x = false;
  ConvW down;
};

class Decoder {
 public:
  static bool is_taeh3_file(const std::filesystem::path& path);
  static Decoder load(vk::Context& ctx, const std::filesystem::path& checkpoint);

  Decoder() noexcept = default;
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;
  Decoder(Decoder&&) noexcept = default;
  Decoder& operator=(Decoder&&) noexcept = default;

  VideoResult decode_video(vk::Context& ctx, vk_ops::Kernels& ops, const float* denoised_cfhw, int video_t, int h_lat,
                           int w_lat, float target_fps = 0.f) const;

 private:
  ConvW stem_{};
  std::array<StageW, 3> stages_{};
  ConvW head_{};
};

}
