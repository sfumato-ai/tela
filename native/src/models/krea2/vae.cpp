#include "models/krea2/vae.h"

#include "core/check.h"
#include "models/wan_vae/kernels/vae_kernels.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace tela::krea2::vae {
namespace {

using namespace tela::wan_vae;
namespace kernels = tela::wan_vae::kernels;

constexpr std::array<float, 16> k_latents_mean = {
    -0.7571f, -0.7089f, -0.9113f, 0.1075f,  -0.1745f, 0.9653f,  -0.1517f, 1.5508f,
    0.4134f,  -0.0715f, 0.5517f,  -0.3632f, -0.1922f, -0.9497f, 0.2503f,  -0.2921f};

constexpr std::array<float, 16> k_latents_std = {
    2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
    3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f};

[[noreturn]] void refuse(const Safetensors& st, const std::string& why) {
  throw std::runtime_error(st.path().string() + ": not a Wan 2.1 autoencoder -- " + why);
}

std::string up_key(int index, const std::string& leaf) {
  return "decoder.upsamples." + std::to_string(index) + "." + leaf;
}

std::string down_key(int index, const std::string& leaf) {
  return "encoder.downsamples." + std::to_string(index) + "." + leaf;
}

std::int64_t dim_of(const Safetensors& st, const std::string& name, int axis) {
  if (!st.has(name)) refuse(st, "missing " + name);
  const TensorView& v = st.at(name);
  if (axis >= int(v.shape.size()))
    refuse(st, name + " has only " + std::to_string(v.shape.size()) + " axes");
  return v.shape[std::size_t(axis)];
}

int up_base(const Config& cfg, int stage) { return stage * (cfg.res_blocks + 2); }

int down_base(const Config& cfg, int stage) { return stage * (cfg.res_blocks + 1); }

Budget decode_budget(const Config& cfg, int height, int width) {
  Budget b{};
  int h = height / k_spatial_ratio, w = width / k_spatial_ratio;

  b.plane_at(h, w, cfg.z_dim);
  b.prepare_at(h, w, cfg.z_dim, k_pad_same);  // conv_in
  const int mid = cfg.dim(0);
  b.plane_at(h, w, mid);
  b.prepare_at(h, w, mid, k_pad_same);  // the mid block's resnets
  b.attention_at(h, w, mid);

  for (int s = 0; s < cfg.stages(); ++s) {
    const int in_dim = cfg.up_in(s), out_dim = cfg.up_out(s);
    b.plane_at(h, w, in_dim);
    b.plane_at(h, w, out_dim);
    b.prepare_at(h, w, in_dim, k_pad_same);
    b.prepare_at(h, w, out_dim, k_pad_same);
    if (s + 1 < cfg.stages()) {
      h *= 2;
      w *= 2;
      b.plane_at(h, w, out_dim);
      b.prepare_at(h, w, out_dim, k_pad_same);
      b.plane_at(h, w, out_dim / 2);
    }
  }

  const int tail = cfg.up_out(cfg.stages() - 1);
  b.prepare_at(h, w, tail, k_pad_same);  // the head
  b.plane_at(h, w, cfg.image_channels);
  return b;
}

Budget encode_budget(const Config& cfg, int height, int width) {
  Budget b{};
  int h = height, w = width;

  b.plane_at(h, w, cfg.image_channels);
  b.prepare_at(h, w, cfg.image_channels, k_pad_same);  // conv_in
  b.plane_at(h, w, cfg.base_dim);

  for (int s = 0; s < cfg.stages(); ++s) {
    const int in_dim = cfg.down_in(s), out_dim = cfg.down_out(s);
    b.plane_at(h, w, in_dim);
    b.plane_at(h, w, out_dim);
    b.prepare_at(h, w, in_dim, k_pad_same);
    b.prepare_at(h, w, out_dim, k_pad_same);
    if (s + 1 < cfg.stages()) {
      b.prepare_at(h, w, out_dim, k_pad_down);
      h /= 2;
      w /= 2;
      b.plane_at(h, w, out_dim);
    }
  }

  const int mid = cfg.down_out(cfg.stages() - 1);
  b.prepare_at(h, w, mid, k_pad_same);  // the mid block's resnets
  b.attention_at(h, w, mid);
  b.prepare_at(h, w, mid, k_pad_same);  // the head
  const int moments = 2 * cfg.z_dim;
  b.plane_at(h, w, moments);
  b.prepare_at(h, w, moments, k_pad_none);  // the quant convolution
  return b;
}

struct Flow {
  Pool pool;
  cudaStream_t stream = nullptr;
  int cur = 0, alt = 1;
  Tap tap = nullptr;
  void* user = nullptr;

  Act at(int plane, int h, int w, int channels) const {
    return {pool.plane[plane], h, w, channels, padded_channels(channels)};
  }
  Act live(int h, int w, int channels) const { return at(cur, h, w, channels); }
  Act next(int h, int w, int channels) const { return at(alt, h, w, channels); }
  void flip() { std::swap(cur, alt); }

  void note(const std::string& name, int h, int w, int channels) const {
    if (tap != nullptr) tap(user, name.c_str(), pool.plane[cur], h, w, channels, padded_channels(channels));
  }

  void resnet(const Resnet& r, int h, int w, int in_dim, int out_dim) {
    run_resnet(r, live(h, w, in_dim), next(h, w, out_dim), pool.plane[2], pool.plane[4], pool.prep, stream);
    flip();
  }

  void mid(const Half& half, int h, int wide, int channels) {
    resnet(half.mid_first, h, wide, channels, channels);
    run_attention(half.mid_attn, live(h, wide, channels), next(h, wide, channels), pool.plane[4],
                  pool.plane[2], pool, stream);
    flip();
    resnet(half.mid_second, h, wide, channels, channels);
  }

  void down(const Conv& c, int h, int w, int channels) {
    run_conv(c, live(h, w, channels), k_pad_down, 2, nullptr, next(h / 2, w / 2, channels), pool.prep,
             stream);
    flip();
  }

  void head(const __half* gamma, const Conv& c, int h, int w, int in_dim, int out_dim) {
    kernels::rms_scale(pool.plane[cur], h * w, in_dim, padded_channels(in_dim), gamma, true,
                       padded_channels(in_dim), pool.plane[2], stream);
    run_conv(c, {pool.plane[2], h, w, in_dim, padded_channels(in_dim)}, k_pad_same, 1, nullptr,
             next(h, w, out_dim), pool.prep, stream);
    flip();
  }
};

}

std::span<const float> latents_mean() { return {k_latents_mean.data(), k_latents_mean.size()}; }
std::span<const float> latents_std() { return {k_latents_std.data(), k_latents_std.size()}; }

int Config::dim(int index) const noexcept {
  const std::size_t n = dim_mult.size();
  const std::size_t at = index == 0 ? n - 1 : n - std::size_t(index);
  return base_dim * dim_mult[at];
}

int Config::up_in(int index) const noexcept { return index == 0 ? dim(0) : dim(index) / 2; }
int Config::up_out(int index) const noexcept { return dim(index + 1); }

int Config::down_in(int index) const noexcept {
  return index == 0 ? base_dim : base_dim * dim_mult[std::size_t(index - 1)];
}
int Config::down_out(int index) const noexcept { return base_dim * dim_mult[std::size_t(index)]; }

bool is_vae_checkpoint(const Safetensors& st) {
  return st.has("decoder.conv1.weight") && st.has("decoder.head.2.weight") && st.has("conv2.weight") &&
         st.has("decoder.middle.0.residual.0.gamma") && st.has("decoder.upsamples.0.residual.0.gamma") &&
         !st.has("decoder.upsamples.0.upsamples.0.residual.0.gamma") && st.has("encoder.conv1.weight") &&
         st.has("encoder.head.2.weight") && st.has("conv1.weight") &&
         st.has("encoder.downsamples.0.residual.0.gamma");
}

Config Config::load(const Safetensors& st) {
  if (!is_vae_checkpoint(st)) refuse(st, "the decoder's flat upsample list is missing");

  Config cfg{};
  cfg.z_dim = int(dim_of(st, "decoder.conv1.weight", 1));
  cfg.image_channels = int(dim_of(st, "decoder.head.2.weight", 0));

  int blocks = 0;
  while (st.has(up_key(blocks, "residual.0.gamma")) || st.has(up_key(blocks, "resample.1.weight")))
    ++blocks;
  int first_resample = 0;
  while (first_resample < blocks && !st.has(up_key(first_resample, "resample.1.weight"))) ++first_resample;
  if (first_resample >= blocks) refuse(st, "the decoder never upsamples");
  cfg.res_blocks = first_resample - 1;
  if (cfg.res_blocks <= 0) refuse(st, "a decoder stage runs no residual blocks");
  if ((blocks + 1) % (cfg.res_blocks + 2) != 0)
    refuse(st, std::to_string(blocks) + " blocks do not divide into stages of " +
                   std::to_string(cfg.res_blocks + 1) + " residual blocks and an upsample");
  const int stages = (blocks + 1) / (cfg.res_blocks + 2);

  std::vector<int> out_dims(std::size_t(stages), 0);
  for (int s = 0; s < stages; ++s)
    out_dims[std::size_t(s)] =
        int(dim_of(st, up_key(up_base(cfg, s) + cfg.res_blocks, "residual.6.weight"), 0));
  cfg.base_dim = out_dims[std::size_t(stages) - 1];
  if (cfg.base_dim <= 0) refuse(st, "the shallowest stage has no channels");
  cfg.dim_mult.resize(std::size_t(stages));
  for (int s = 0; s < stages; ++s) {
    const int out_dim = out_dims[std::size_t(s)];
    if (out_dim % cfg.base_dim != 0)
      refuse(st, "stage " + std::to_string(s) + "'s " + std::to_string(out_dim) +
                     " channels are not a multiple of the shallowest stage's " +
                     std::to_string(cfg.base_dim));
    cfg.dim_mult[std::size_t(stages - 1 - s)] = out_dim / cfg.base_dim;
  }

  const int head = int(dim_of(st, "decoder.conv1.weight", 0));
  if (head != cfg.dim(0))
    refuse(st, "decoder.conv1 emits " + std::to_string(head) + " channels, the stage widths imply " +
                   std::to_string(cfg.dim(0)));
  if (int(dim_of(st, "decoder.head.2.weight", 1)) != cfg.up_out(stages - 1))
    refuse(st, "the head reads a different width than the last stage emits");
  if (cfg.z_dim <= 0 || cfg.image_channels <= 0) refuse(st, "the latent or image channels are empty");

  if (int(dim_of(st, "encoder.conv1.weight", 0)) != cfg.base_dim)
    refuse(st, "encoder.conv1 emits " + std::to_string(dim_of(st, "encoder.conv1.weight", 0)) +
                   " channels, the stage widths imply " + std::to_string(cfg.base_dim));
  if (int(dim_of(st, "encoder.conv1.weight", 1)) != cfg.image_channels)
    refuse(st, "the two halves disagree on how many channels an image has");
  for (int s = 0; s < stages; ++s) {
    const std::string last = down_key(down_base(cfg, s) + cfg.res_blocks - 1, "residual.6.weight");
    if (int(dim_of(st, last, 0)) != cfg.down_out(s))
      refuse(st, "encoder stage " + std::to_string(s) + " emits " + std::to_string(dim_of(st, last, 0)) +
                     " channels, the decoder's widths imply " + std::to_string(cfg.down_out(s)));
    if (s + 1 < stages && !st.has(down_key(down_base(cfg, s) + cfg.res_blocks, "resample.1.weight")))
      refuse(st, "encoder stage " + std::to_string(s) + " never downsamples");
  }
  if (int(dim_of(st, "encoder.head.2.weight", 0)) != 2 * cfg.z_dim)
    refuse(st, "the encoder's head emits " + std::to_string(dim_of(st, "encoder.head.2.weight", 0)) +
                   " channels, a mean and a log-variance over " + std::to_string(cfg.z_dim) +
                   " would be " + std::to_string(2 * cfg.z_dim));
  for (int s = 0; s + 1 < stages; ++s)
    if (cfg.up_out(s) % 2 != 0)
      refuse(st, "stage " + std::to_string(s) + " upsamples an odd channel count");
  return cfg;
}

std::size_t vram_bytes(const Config& cfg) {
  const int moments = 2 * cfg.z_dim;
  std::size_t total = conv_bytes(cfg.z_dim, cfg.z_dim, 1) + conv_bytes(moments, moments, 1);

  // The decoder.
  total += conv_bytes(cfg.dim(0), cfg.z_dim, 3) + mid_bytes(cfg.dim(0));
  for (int s = 0; s < cfg.stages(); ++s) {
    const int in_dim = cfg.up_in(s), out_dim = cfg.up_out(s);
    for (int r = 0; r <= cfg.res_blocks; ++r) total += resnet_bytes(r == 0 ? in_dim : out_dim, out_dim);
    if (s + 1 < cfg.stages()) total += conv_bytes(out_dim / 2, out_dim, 3);
  }
  const int tail = cfg.up_out(cfg.stages() - 1);
  total += norm_bytes(tail) + conv_bytes(cfg.image_channels, tail, 3);

  // The encoder.
  total += conv_bytes(cfg.base_dim, cfg.image_channels, 3);
  for (int s = 0; s < cfg.stages(); ++s) {
    const int in_dim = cfg.down_in(s), out_dim = cfg.down_out(s);
    for (int r = 0; r < cfg.res_blocks; ++r) total += resnet_bytes(r == 0 ? in_dim : out_dim, out_dim);
    if (s + 1 < cfg.stages()) total += conv_bytes(out_dim, out_dim, 3);
  }
  const int deepest = cfg.down_out(cfg.stages() - 1);
  return total + mid_bytes(deepest) + norm_bytes(deepest) + conv_bytes(moments, deepest, 3);
}

Weights load(const Safetensors& st, const Config& cfg, Heap& heap, cudaStream_t stream) {
  Staging s{st, heap, stream, /*temporal_taps=*/3};
  const int moments = 2 * cfg.z_dim;

  Weights w{};
  w.quant = s.conv_at("conv1", moments, moments, 1);
  w.post_quant = s.conv_at("conv2", cfg.z_dim, cfg.z_dim, 1);

  Half& enc = w.encoder;
  enc.conv_in = s.conv_at("encoder.conv1", cfg.base_dim, cfg.image_channels, 3);
  enc.stages.resize(std::size_t(cfg.stages()));
  for (int i = 0; i < cfg.stages(); ++i) {
    Stage& stage = enc.stages[std::size_t(i)];
    stage.in_dim = cfg.down_in(i);
    stage.out_dim = cfg.down_out(i);
    const int base = down_base(cfg, i);
    for (int r = 0; r < cfg.res_blocks; ++r)
      stage.resnets.push_back(load_resnet(s, "encoder.downsamples." + std::to_string(base + r),
                                          r == 0 ? stage.in_dim : stage.out_dim, stage.out_dim));
    if (i + 1 < cfg.stages()) {
      stage.resample = s.conv_at(down_key(base + cfg.res_blocks, "resample.1"), stage.out_dim,
                                 stage.out_dim, 3, true);
      stage.has_resample = true;
    }
  }
  const int deepest = cfg.down_out(cfg.stages() - 1);
  enc.mid_first = load_resnet(s, "encoder.middle.0", deepest, deepest);
  enc.mid_attn.norm = s.gamma("encoder.middle.1.norm.gamma", deepest, 3);
  enc.mid_attn.to_qkv = s.conv_at("encoder.middle.1.to_qkv", 3 * deepest, deepest, 1, true);
  enc.mid_attn.proj = s.conv_at("encoder.middle.1.proj", deepest, deepest, 1, true);
  enc.mid_second = load_resnet(s, "encoder.middle.2", deepest, deepest);
  enc.norm_out = s.gamma("encoder.head.0.gamma", deepest);
  enc.conv_out = s.conv_at("encoder.head.2", moments, deepest, 3);

  Half& dec = w.decoder;
  dec.conv_in = s.conv_at("decoder.conv1", cfg.dim(0), cfg.z_dim, 3);
  const int mid = cfg.dim(0);
  dec.mid_first = load_resnet(s, "decoder.middle.0", mid, mid);
  dec.mid_attn.norm = s.gamma("decoder.middle.1.norm.gamma", mid, 3);
  dec.mid_attn.to_qkv = s.conv_at("decoder.middle.1.to_qkv", 3 * mid, mid, 1, true);
  dec.mid_attn.proj = s.conv_at("decoder.middle.1.proj", mid, mid, 1, true);
  dec.mid_second = load_resnet(s, "decoder.middle.2", mid, mid);

  dec.stages.resize(std::size_t(cfg.stages()));
  for (int i = 0; i < cfg.stages(); ++i) {
    Stage& stage = dec.stages[std::size_t(i)];
    stage.in_dim = cfg.up_in(i);
    stage.out_dim = cfg.up_out(i);
    const int base = up_base(cfg, i);
    for (int r = 0; r <= cfg.res_blocks; ++r)
      stage.resnets.push_back(load_resnet(s, "decoder.upsamples." + std::to_string(base + r),
                                          r == 0 ? stage.in_dim : stage.out_dim, stage.out_dim));
    if (i + 1 < cfg.stages()) {
      stage.resample = s.conv_at(up_key(base + cfg.res_blocks + 1, "resample.1"), stage.out_dim / 2,
                                 stage.out_dim, 3, true);
      stage.has_resample = true;
    }
  }

  const int tail = cfg.up_out(cfg.stages() - 1);
  dec.norm_out = s.gamma("decoder.head.0.gamma", tail);
  dec.conv_out = s.conv_at("decoder.head.2", cfg.image_channels, tail, 3);

  const std::size_t count = std::size_t(cfg.z_dim);
  TELA_CHECK(count == k_latents_mean.size(), "krea2 vae: " + std::to_string(count) +
                                               " latent channels, the published statistics cover " +
                                               std::to_string(k_latents_mean.size()));
  std::vector<float> stats(3 * count);
  for (std::size_t i = 0; i < count; ++i) {
    stats[i] = k_latents_mean[i];
    stats[count + i] = k_latents_std[i];
    stats[2 * count + i] = 1.f / k_latents_std[i];
  }
  auto* on_device = static_cast<float*>(s.to_device(stats.data(), stats.size() * sizeof(float)));
  w.mean = on_device;
  w.std_dev = on_device + count;
  w.inv_std = on_device + 2 * count;
  return w;
}

std::size_t encode_scratch_bytes(const Config& cfg, int height, int width) {
  return encode_budget(cfg, height, width).total();
}

std::size_t decode_scratch_bytes(const Config& cfg, int height, int width) {
  return decode_budget(cfg, height, width).total();
}

void encode(const Config& cfg, const Weights& w, const std::uint8_t* rgb, int height, int width,
            void* scratch, std::size_t scratch_bytes, float* latent, cudaStream_t stream, Tap tap,
            void* user) {
  TELA_CHECK(height > 0 && width > 0 && height % k_spatial_ratio == 0 && width % k_spatial_ratio == 0,
           "krea2 vae encode: " + std::to_string(width) + "x" + std::to_string(height) +
               " is not a positive multiple of " + std::to_string(k_spatial_ratio));
  const Budget b = encode_budget(cfg, height, width);
  Flow f{carve(b, scratch, scratch_bytes, "krea2 vae encode"), stream, 0, 1, tap, user};
  const Half& enc = w.encoder;

  int h = height, wide = width;
  const Act image = f.live(h, wide, cfg.image_channels);
  kernels::pack_image(rgb, h * wide, cfg.image_channels, image.stride, image.data, stream);
  run_conv(enc.conv_in, image, k_pad_same, 1, nullptr, f.next(h, wide, cfg.base_dim), f.pool.prep, stream);
  f.flip();
  f.note("enc.conv_in", h, wide, cfg.base_dim);

  for (int index = 0; index < cfg.stages(); ++index) {
    const Stage& stage = enc.stages[std::size_t(index)];
    for (std::size_t r = 0; r < stage.resnets.size(); ++r)
      f.resnet(stage.resnets[r], h, wide, r == 0 ? stage.in_dim : stage.out_dim, stage.out_dim);

    if (stage.has_resample) {
      f.down(stage.resample, h, wide, stage.out_dim);
      h /= 2;
      wide /= 2;
    }
    f.note("enc.down." + std::to_string(index), h, wide, stage.out_dim);
  }

  const int deepest = cfg.down_out(cfg.stages() - 1);
  f.mid(enc, h, wide, deepest);
  f.note("enc.mid", h, wide, deepest);

  const int moments = 2 * cfg.z_dim;
  f.head(enc.norm_out, enc.conv_out, h, wide, deepest, moments);
  f.note("enc.head", h, wide, moments);

  run_conv(w.quant, f.live(h, wide, moments), k_pad_none, 1, nullptr, f.next(h, wide, moments),
           f.pool.prep, stream);
  f.flip();
  f.note("enc.quant", h, wide, moments);

  kernels::latent_out(f.pool.plane[f.cur], h * wide, cfg.z_dim, padded_channels(moments), w.mean,
                      w.inv_std, latent, stream);
}

void decode(const Config& cfg, const Weights& w, const float* latent, int height, int width, void* scratch,
            std::size_t scratch_bytes, std::uint8_t* rgb, cudaStream_t stream, Tap tap, void* user) {
  TELA_CHECK(height > 0 && width > 0 && height % k_spatial_ratio == 0 && width % k_spatial_ratio == 0,
           "krea2 vae decode: " + std::to_string(width) + "x" + std::to_string(height) +
               " is not a positive multiple of " + std::to_string(k_spatial_ratio));
  const Budget b = decode_budget(cfg, height, width);
  Flow f{carve(b, scratch, scratch_bytes, "krea2 vae decode"), stream, 0, 1, tap, user};
  const Half& dec = w.decoder;

  int h = height / k_spatial_ratio, wide = width / k_spatial_ratio;
  const Act z = f.live(h, wide, cfg.z_dim);
  kernels::latent_in(latent, h * wide, cfg.z_dim, w.mean, w.std_dev, z.stride, z.data, stream);
  run_conv(w.post_quant, z, k_pad_none, 1, nullptr, f.next(h, wide, cfg.z_dim), f.pool.prep, stream);
  f.flip();
  f.note("dec.post_quant", h, wide, cfg.z_dim);

  const int head = cfg.dim(0);
  run_conv(dec.conv_in, f.live(h, wide, cfg.z_dim), k_pad_same, 1, nullptr, f.next(h, wide, head), f.pool.prep,
           stream);
  f.flip();
  f.note("dec.conv_in", h, wide, head);

  f.mid(dec, h, wide, head);
  f.note("dec.mid", h, wide, head);

  for (int index = 0; index < cfg.stages(); ++index) {
    const Stage& stage = dec.stages[std::size_t(index)];
    for (std::size_t r = 0; r < stage.resnets.size(); ++r)
      f.resnet(stage.resnets[r], h, wide, r == 0 ? stage.in_dim : stage.out_dim, stage.out_dim);

    if (stage.has_resample) {
      const int out_h = h * 2, out_w = wide * 2;
      kernels::upsample2x(f.pool.plane[f.cur], h, wide, stage.out_dim, padded_channels(stage.out_dim),
                          padded_channels(stage.out_dim), f.pool.plane[2], stream);
      run_conv(stage.resample,
               {f.pool.plane[2], out_h, out_w, stage.out_dim, padded_channels(stage.out_dim)}, k_pad_same, 1,
               nullptr, f.next(out_h, out_w, stage.out_dim / 2), f.pool.prep, stream);
      f.flip();
      h = out_h;
      wide = out_w;
      f.note("dec.up." + std::to_string(index), h, wide, stage.out_dim / 2);
    } else {
      f.note("dec.up." + std::to_string(index), h, wide, stage.out_dim);
    }
  }

  const int last = cfg.up_out(cfg.stages() - 1);
  f.head(dec.norm_out, dec.conv_out, h, wide, last, cfg.image_channels);
  f.note("dec.out", h, wide, cfg.image_channels);
  kernels::unpack_image(f.pool.plane[f.cur], h * wide, padded_channels(cfg.image_channels), rgb, stream);
}

}
