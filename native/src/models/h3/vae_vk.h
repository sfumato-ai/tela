#pragma once

#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "nn/vk.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace tela::h3_vae_vk {

struct Config {
  int latent_channels = 0;
  int dim = 0;
  int ff_dim = 0;
  int heads = 0;
  int head_dim = 64;
  int layers = 0;
  int reg_tokens = 0;
  int proj_dim = 0;
  int patch_size = 16;
  float eps = 1e-6f;

  static bool matches(const Safetensors& st) noexcept;
  static Config probe(const Safetensors& st);
};

struct Block {
  vk::Buffer norm1_w{}, scale1{};
  vk::Buffer norm2_w{}, scale2{};
  vk_nn::Linear qkv{}, out{}, w1{}, w2{};
};

class ImageDecoder {
 public:
  ImageDecoder() noexcept = default;
  ImageDecoder(const ImageDecoder&) = delete;
  ImageDecoder& operator=(const ImageDecoder&) = delete;
  ImageDecoder(ImageDecoder&&) noexcept = default;
  ImageDecoder& operator=(ImageDecoder&&) noexcept = default;

  static ImageDecoder load(vk::Context& ctx, const std::filesystem::path& path);
  static ImageDecoder load(vk::Context& ctx, const Safetensors& st);

  const Config& config() const noexcept { return cfg_; }
  std::vector<std::uint8_t> decode_rgb24(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& lat_chw,
                                         int lat_h, int lat_w) const;

 private:
  Config cfg_{};
  std::vector<float> mean_;
  std::vector<float> std_;
  vk::Buffer post_q_w_{}, post_q_b_{};
  vk_nn::Linear x_emb_{};
  vk::Buffer reg_tokens_{};
  vk::Buffer norm_out_w_{}, norm_out_b_{};
  vk_nn::Linear proj_out_{};
  std::vector<Block> blocks_;
};

struct VideoConfig {
  int latent_channels = 24;
  int dim = 2048;
  int ff_dim = 8192;
  int heads = 32;
  int head_dim = 64;
  int layers = 36;
  int reg_tokens = 4;
  int mask_tokens = 1;
  int proj_dim = 3072;
  int patch_size = 16;
  int ratio_t = 4;
  int clip_length = 17;
  int token_drop = 3;
  int rope_pairs = 24;
  float rope_theta = 100.0f;
  float eps = 1e-5f;
  bool is_int8 = false;
  bool convrot = false;

  static bool matches(const Safetensors& st) noexcept;
  static VideoConfig probe(const Safetensors& st);
};

struct VideoBlock {
  vk::Buffer norm1_w{}, scale1{};
  vk::Buffer norm2_w{}, scale2{};
  vk_nn::Linear qkv{}, out{}, w1{}, w2{};
  bool qkv_convrot = false;
  bool out_convrot = false;
  bool w1_convrot = false;
  bool w2_convrot = false;
};

class VideoDecoder {
 public:
  VideoDecoder() noexcept = default;
  VideoDecoder(const VideoDecoder&) = delete;
  VideoDecoder& operator=(const VideoDecoder&) = delete;
  VideoDecoder(VideoDecoder&&) noexcept = default;
  VideoDecoder& operator=(VideoDecoder&&) noexcept = default;

  static VideoDecoder load(vk::Context& ctx, const std::filesystem::path& path);
  static VideoDecoder load(vk::Context& ctx, const Safetensors& st);
  static int output_frames(int latent_t, int clip_length = 17, int token_drop = 3, int ratio_t = 4);

  const VideoConfig& config() const noexcept { return cfg_; }
  std::vector<std::uint8_t> decode_rgb24(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& lat_cthw,
                                         int lat_t, int lat_h, int lat_w) const;

 private:
  std::vector<float> decode_tile_chunk(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& tile_z_cthw,
                                       int ct, int th_lat, int tw_lat) const;

  VideoConfig cfg_{};
  std::vector<float> mean_;
  std::vector<float> std_;
  std::vector<float> post_q_w_;
  std::vector<float> post_q_b_;
  vk_nn::Linear x_emb_{};
  vk::Buffer reg_tokens_{};
  vk::Buffer ones_head_{};
  vk::Buffer norm_out_w_{}, norm_out_b_{};
  vk_nn::Linear proj_out_{};
  std::vector<VideoBlock> blocks_;
};

struct EncConv {
  int out_c = 0;
  int in_c = 0;
  int kt = 3, kh = 3, kw = 3;
  vk::Buffer weight{};
  vk::Buffer bias{};
};

struct EncNorm {
  int channels = 0;
  int groups = 32;
  vk::Buffer weight{};
  vk::Buffer bias{};
};

struct EncResBlock {
  EncNorm norm1{}, norm2{};
  EncConv conv1{}, conv2{};
  EncConv shortcut{};
  bool has_shortcut = false;
};

struct EncLevel {
  std::vector<EncResBlock> blocks;
  EncConv downsample{};
  bool has_downsample = false;
  int stride_t = 1;
  int stride_hw = 1;
};

struct VideoEncoderConfig {
  int latent_channels = 24;
  int spatial_ratio = 16;
  int clip_length = 17;
  int token_drop = 3;
  int levels = 6;
  int groups = 32;
  float eps = 1e-6f;

  static bool matches(const Safetensors& st) noexcept;
};

class VideoEncoder {
 public:
  VideoEncoder() noexcept = default;
  VideoEncoder(const VideoEncoder&) = delete;
  VideoEncoder& operator=(const VideoEncoder&) = delete;
  VideoEncoder(VideoEncoder&&) noexcept = default;
  VideoEncoder& operator=(VideoEncoder&&) noexcept = default;

  static VideoEncoder load(vk::Context& ctx, const std::filesystem::path& path);
  static VideoEncoder load(vk::Context& ctx, const Safetensors& st);
  static int latent_frames(int frames, int clip_length = 17, int token_drop = 3);

  const VideoEncoderConfig& config() const noexcept { return cfg_; }
  std::vector<float> encode_rgb24(vk::Context& ctx, vk_ops::Kernels& ops, const std::uint8_t* rgb24, int frames,
                                  int height, int width) const;

 private:
  VideoEncoderConfig cfg_{};
  std::vector<float> mean_;
  std::vector<float> std_;
  EncConv conv_in_{};
  std::vector<EncLevel> levels_;
  EncNorm norm_out_{};
  EncConv conv_out_{};
  EncConv quant_conv_{};
};

}
