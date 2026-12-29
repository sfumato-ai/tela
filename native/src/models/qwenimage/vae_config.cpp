#include "models/qwenimage/vae.h"

#include <array>
#include <stdexcept>
#include <string>

namespace tela::qwenimage::vae {

namespace {

constexpr std::array<float, 64> k_latents_mean = {
    0.5126f,  0.7721f,  -0.0631f, 1.3506f,  -0.7855f, -2.1025f, -0.3458f, 1.3722f,  1.8873f,  -1.7177f,
    -0.6510f, 0.2732f,  0.7562f,  -0.6163f, -1.0277f, 3.8363f,  2.0210f,  0.0472f,  0.9320f,  2.0087f,
    2.4954f,  -0.1391f, -1.4249f, 1.8464f,  -0.5236f, 1.2826f,  3.7046f,  -1.3035f, 2.7286f,  -1.4518f,
    -1.9036f, -1.9955f, -0.0342f, -1.0265f, -0.7636f, 3.0555f,  0.0746f,  -3.0751f, -0.1076f, 1.7376f,
    -1.0914f, -1.9435f, -0.2784f, -1.3680f, 0.4809f,  -0.4433f, 0.3764f,  0.5729f,  -2.0595f, 1.0960f,
    -1.3260f, -2.0211f, -5.0179f, 0.5275f,  4.0162f,  1.8505f,  0.3026f,  1.9373f,  1.4937f,  0.2632f,
    0.5547f,  -1.7121f, -0.1562f, 0.0304f};

constexpr std::array<float, 64> k_latents_std = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f, 3.0785f, 3.6500f,
    3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f, 3.2864f, 4.0397f, 3.1317f, 4.0443f,
    2.9249f, 3.9454f, 3.0988f, 4.2489f, 3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f,
    3.5694f, 4.2467f, 3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
    3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f, 3.9624f, 4.0168f,
    3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f, 3.8747f, 3.7608f, 3.5735f, 3.1490f,
    3.7662f, 3.6746f, 3.4563f, 3.8161f};

[[noreturn]] void refuse(const Safetensors& st, const std::string& why) {
  throw std::runtime_error(st.path().string() + ": not a Qwen-Image 2.1 autoencoder -- " + why);
}

std::string stage_key(const char* side, const char* stages, int stage, int index, const char* leaf) {
  return std::string(side) + "." + stages + "." + std::to_string(stage) + "." + stages + "." +
         std::to_string(index) + "." + leaf;
}

std::int64_t dim_of(const Safetensors& st, const std::string& name, int axis) {
  const TensorView& v = st.at(name);
  if (axis >= int(v.shape.size())) refuse(st, name + " has only " + std::to_string(v.shape.size()) + " axes");
  return v.shape[std::size_t(axis)];
}

void expect_conv(const Safetensors& st, const std::string& name, std::int64_t out, std::int64_t in,
                 std::int64_t taps) {
  expect_float(st, name, {out, in, 1, taps, taps});
}

}

std::span<const float> latents_mean() { return {k_latents_mean.data(), k_latents_mean.size()}; }
std::span<const float> latents_std() { return {k_latents_std.data(), k_latents_std.size()}; }

int Config::encoder_dim(int stage) const noexcept {
  return base_dim * (stage == 0 ? 1 : dim_mult[std::size_t(stage) - 1]);
}

int Config::decoder_dim(int stage) const noexcept {
  const int last = dim_mult[dim_mult.size() - 1];
  return decoder_base_dim * (stage == 0 ? last : dim_mult[dim_mult.size() - std::size_t(stage)]);
}

bool is_vae_checkpoint(const Safetensors& st) {
  return st.has("encoder.conv1.weight") && st.has("decoder.head.2.weight") &&
         st.has("conv1.weight") && st.has("conv2.weight") &&
         st.has("encoder.downsamples.0.downsamples.0.residual.0.gamma");
}

Config Config::load(const Safetensors& st) {
  if (!is_vae_checkpoint(st)) refuse(st, "the Wan-style encoder/decoder tensors are missing");

  Config cfg{};
  cfg.base_dim = int(dim_of(st, "encoder.conv1.weight", 0));
  cfg.image_channels = int(dim_of(st, "encoder.conv1.weight", 1));
  cfg.z_dim = int(dim_of(st, "conv2.weight", 0));
  if (cfg.base_dim <= 0 || cfg.image_channels <= 0 || cfg.z_dim <= 0)
    refuse(st, "the base, image or latent width is not positive");
  expect_conv(st, "encoder.conv1.weight", cfg.base_dim, cfg.image_channels, 3);
  expect_conv(st, "conv2.weight", cfg.z_dim, cfg.z_dim, 1);
  expect_conv(st, "conv1.weight", 2 * cfg.z_dim, 2 * cfg.z_dim, 1);
  expect_conv(st, "encoder.head.2.weight", 2 * cfg.z_dim, int(dim_of(st, "encoder.head.2.weight", 1)), 3);

  while (st.has(stage_key("encoder", "downsamples", 0, cfg.res_blocks, "residual.2.weight")))
    ++cfg.res_blocks;
  if (cfg.res_blocks <= 0) refuse(st, "encoder stage 0 has no residual blocks");

  for (int stage = 0; ; ++stage) {
    const std::string last = stage_key("encoder", "downsamples", stage, cfg.res_blocks - 1, "residual.6.weight");
    if (!st.has(last)) break;
    const std::int64_t out = dim_of(st, last, 0);
    if (out % cfg.base_dim != 0)
      refuse(st, last + " is " + std::to_string(out) + " wide, not a multiple of the base " +
                     std::to_string(cfg.base_dim));
    cfg.dim_mult.push_back(int(out / cfg.base_dim));
  }
  if (cfg.dim_mult.size() < 2) refuse(st, "fewer than two encoder stages");

  const std::int64_t tail = dim_of(st, "decoder.head.2.weight", 1);
  if (tail % cfg.dim_mult[0] != 0)
    refuse(st, "decoder.head.2.weight is " + std::to_string(tail) + " wide, which the first multiplier " +
                   std::to_string(cfg.dim_mult[0]) + " does not divide");
  cfg.decoder_base_dim = int(tail / cfg.dim_mult[0]);
  expect_conv(st, "decoder.head.2.weight", cfg.image_channels, tail, 3);
  expect_conv(st, "decoder.conv1.weight", cfg.decoder_base_dim * cfg.dim_mult.back(), cfg.z_dim, 3);

  if (int(latents_mean().size()) < cfg.z_dim || int(latents_std().size()) < cfg.z_dim)
    refuse(st, "this build only carries latent statistics for " + std::to_string(latents_mean().size()) +
                   " channels, the checkpoint has " + std::to_string(cfg.z_dim));

  for (int stage = 0; stage < cfg.stages(); ++stage) {
    const std::string leaf = stage_key("decoder", "upsamples", stage, cfg.res_blocks, "residual.6.weight");
    if (!st.has(leaf)) refuse(st, leaf + " is missing; the decoder has fewer stages than the encoder");
    const int out = cfg.decoder_dim(stage + 1);
    expect_conv(st, leaf, out, out, 3);
  }
  return cfg;
}

}
