#include "models/qwenimage/vae.h"

#include "core/check.h"
#include "models/wan_vae/kernels/vae_kernels.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::qwenimage::vae {

namespace {

using namespace tela::wan_vae;
namespace kernels = tela::wan_vae::kernels;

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
    if (tap != nullptr)
      tap(user, name.c_str(), pool.plane[cur], h, w, channels, padded_channels(channels));
  }

  void resnet(const Resnet& r, int h, int w, int in_dim, int out_dim) {
    run_resnet(r, live(h, w, in_dim), next(h, w, out_dim), pool.plane[2], pool.plane[4], pool.prep, stream);
    flip();
  }

  void mid(const Half& half, int h, int w, int channels) {
    resnet(half.mid_first, h, w, channels, channels);
    run_attention(half.mid_attn, live(h, w, channels), next(h, w, channels), pool.plane[4], pool.plane[2],
                  pool, stream);
    flip();
    resnet(half.mid_second, h, w, channels, channels);
  }

  void head(const __half* gamma, const Conv& c, int h, int w, int in_dim, int out_dim) {
    kernels::rms_scale(pool.plane[cur], h * w, in_dim, padded_channels(in_dim), gamma, true,
                       padded_channels(in_dim), pool.plane[2], stream);
    run_conv(c, {pool.plane[2], h, w, in_dim, padded_channels(in_dim)}, k_pad_same, 1, nullptr,
             next(h, w, out_dim), pool.prep, stream);
    flip();
  }
};

Half load_half(Staging& s, const Config& cfg, bool encoder) {
  const char* side = encoder ? "encoder" : "decoder";
  const char* stages = encoder ? "downsamples" : "upsamples";
  const int resnets = encoder ? cfg.res_blocks : cfg.res_blocks + 1;
  const auto dim = [&](int stage) { return encoder ? cfg.encoder_dim(stage) : cfg.decoder_dim(stage); };

  Half h{};
  const int first = dim(0);
  h.conv_in = s.conv_at(std::string(side) + ".conv1", first, encoder ? cfg.image_channels : cfg.z_dim, 3);

  const int wide = encoder ? cfg.encoder_dim(cfg.stages()) : dim(0);
  const std::string middle = std::string(side) + ".middle";
  h.mid_first = load_resnet(s, middle + ".0", wide, wide);
  h.mid_attn.norm = s.gamma(middle + ".1.norm.gamma", wide, 3);
  h.mid_attn.to_qkv = s.conv_at(middle + ".1.to_qkv", 3 * wide, wide, 1, true);
  h.mid_attn.proj = s.conv_at(middle + ".1.proj", wide, wide, 1, true);
  h.mid_second = load_resnet(s, middle + ".2", wide, wide);

  h.stages.resize(std::size_t(cfg.stages()));
  for (int i = 0; i < cfg.stages(); ++i) {
    Stage& stage = h.stages[std::size_t(i)];
    stage.in_dim = dim(i);
    stage.out_dim = dim(i + 1);
    const std::string prefix = std::string(side) + "." + stages + "." + std::to_string(i) + "." + stages;
    for (int r = 0; r < resnets; ++r)
      stage.resnets.push_back(
          load_resnet(s, prefix + "." + std::to_string(r), r == 0 ? stage.in_dim : stage.out_dim,
                      stage.out_dim));
    if (i + 1 < cfg.stages()) {
      stage.resample = s.conv_at(prefix + "." + std::to_string(resnets) + ".resample.1", stage.out_dim,
                                 stage.out_dim, 3, true);
      stage.has_resample = true;
      stage.temporal = s.st.has(prefix + "." + std::to_string(resnets) + ".time_conv.weight");
    }
  }

  const int tail = encoder ? cfg.encoder_dim(cfg.stages()) : dim(cfg.stages());
  h.norm_out = s.gamma(std::string(side) + ".head.0.gamma", tail);
  h.conv_out = s.conv_at(std::string(side) + ".head.2", encoder ? 2 * cfg.z_dim : cfg.image_channels, tail, 3);
  return h;
}

Budget budget_for(const Config& cfg, int height, int width, bool decode) {
  Budget b{};
  if (!decode) {
    int h = height, w = width;
    b.plane_at(h, w, cfg.image_channels);
    b.prepare_at(h, w, cfg.image_channels, k_pad_same);  // conv_in
    b.plane_at(h, w, cfg.base_dim);
    for (int s = 0; s < cfg.stages(); ++s) {
      const int in_dim = cfg.encoder_dim(s), out_dim = cfg.encoder_dim(s + 1);
      b.plane_at(h, w, in_dim);
      b.plane_at(h, w, out_dim);
      b.prepare_at(h, w, in_dim, k_pad_same);
      b.prepare_at(h, w, out_dim, k_pad_same);
      if (s + 1 < cfg.stages()) {
        b.prepare_at(h, w, out_dim, k_pad_down);  // the strided resample, before it halves the size
        h /= 2;
        w /= 2;
        b.plane_at(h, w, out_dim);
      }
    }
    const int tail = cfg.encoder_dim(cfg.stages());
    b.attention_at(h, w, tail);
    b.prepare_at(h, w, tail, k_pad_same);  // the mid block's resnets and the head
    b.plane_at(h, w, 2 * cfg.z_dim);
    return b;
  }

  int h = height / k_spatial_ratio, w = width / k_spatial_ratio;
  b.plane_at(h, w, cfg.z_dim);
  b.prepare_at(h, w, cfg.z_dim, k_pad_same);  // conv_in
  const int mid = cfg.decoder_dim(0);
  b.plane_at(h, w, mid);
  b.prepare_at(h, w, mid, k_pad_same);  // the mid block's resnets
  b.attention_at(h, w, mid);
  for (int s = 0; s < cfg.stages(); ++s) {
    const int in_dim = cfg.decoder_dim(s), out_dim = cfg.decoder_dim(s + 1);
    b.plane_at(h, w, in_dim);
    b.plane_at(h, w, out_dim);
    b.prepare_at(h, w, in_dim, k_pad_same);
    b.prepare_at(h, w, out_dim, k_pad_same);
    if (s + 1 < cfg.stages()) {
      h *= 2;
      w *= 2;
      b.plane_at(h, w, out_dim);
      b.prepare_at(h, w, out_dim, k_pad_same);
    }
  }
  b.prepare_at(h, w, cfg.decoder_dim(cfg.stages()), k_pad_same);  // the head
  b.plane_at(h, w, cfg.image_channels);
  return b;
}

}

std::size_t vram_bytes(const Config& cfg) {
  std::size_t total = wan_vae::conv_bytes(cfg.base_dim, cfg.image_channels, 3);
  for (int s = 0; s < cfg.stages(); ++s) {
    const int in_dim = cfg.encoder_dim(s), out_dim = cfg.encoder_dim(s + 1);
    for (int r = 0; r < cfg.res_blocks; ++r) total += wan_vae::resnet_bytes(r == 0 ? in_dim : out_dim, out_dim);
    if (s + 1 < cfg.stages()) total += wan_vae::conv_bytes(out_dim, out_dim, 3);
  }
  const int enc_tail = cfg.encoder_dim(cfg.stages());
  total += wan_vae::mid_bytes(enc_tail) + wan_vae::norm_bytes(enc_tail);
  total += wan_vae::conv_bytes(2 * cfg.z_dim, enc_tail, 3);
  total += wan_vae::conv_bytes(2 * cfg.z_dim, 2 * cfg.z_dim, 1);
  total += wan_vae::conv_bytes(cfg.z_dim, cfg.z_dim, 1);

  const int dec_head = cfg.decoder_dim(0);
  total += wan_vae::conv_bytes(dec_head, cfg.z_dim, 3) + wan_vae::mid_bytes(dec_head);
  for (int s = 0; s < cfg.stages(); ++s) {
    const int in_dim = cfg.decoder_dim(s), out_dim = cfg.decoder_dim(s + 1);
    for (int r = 0; r <= cfg.res_blocks; ++r) total += wan_vae::resnet_bytes(r == 0 ? in_dim : out_dim, out_dim);
    if (s + 1 < cfg.stages()) total += wan_vae::conv_bytes(out_dim, out_dim, 3);
  }
  const int dec_tail = cfg.decoder_dim(cfg.stages());
  total += wan_vae::norm_bytes(dec_tail) + wan_vae::conv_bytes(cfg.image_channels, dec_tail, 3);
  return total;
}

Weights load(const Safetensors& st, const Config& cfg, Heap& heap, cudaStream_t stream) {
  Staging s{st, heap, stream, /*temporal_taps=*/1};
  Weights w{};
  w.encoder = load_half(s, cfg, true);
  w.quant = s.conv_at("conv1", 2 * cfg.z_dim, 2 * cfg.z_dim, 1);
  w.post_quant = s.conv_at("conv2", cfg.z_dim, cfg.z_dim, 1);
  w.decoder = load_half(s, cfg, false);

  const std::size_t count = std::size_t(cfg.z_dim);
  std::vector<float> stats(3 * count);
  for (std::size_t i = 0; i < count; ++i) {
    stats[i] = latents_mean()[i];
    stats[count + i] = latents_std()[i];
    stats[2 * count + i] = 1.f / latents_std()[i];
  }
  auto* on_device = static_cast<float*>(s.to_device(stats.data(), stats.size() * sizeof(float)));
  w.mean = on_device;
  w.std_dev = on_device + count;
  w.inv_std = on_device + 2 * count;
  return w;
}

std::size_t encode_scratch_bytes(const Config& cfg, int height, int width) {
  return budget_for(cfg, height, width, false).total();
}

std::size_t decode_scratch_bytes(const Config& cfg, int height, int width) {
  return budget_for(cfg, height, width, true).total();
}

void encode(const Config& cfg, const Weights& w, const std::uint8_t* rgb, int height, int width,
            void* scratch, std::size_t scratch_bytes, float* latent, cudaStream_t stream, Tap tap,
            void* user) {
  TELA_CHECK(height > 0 && width > 0 && height % k_spatial_ratio == 0 && width % k_spatial_ratio == 0,
           "qwenimage vae encode: " + std::to_string(width) + "x" + std::to_string(height) +
               " is not a positive multiple of " + std::to_string(k_spatial_ratio));
  const Budget b = budget_for(cfg, height, width, false);
  Flow f{carve(b, scratch, scratch_bytes, "qwenimage vae"), stream, 0, 1, tap, user};

  const Act image = f.at(3, height, width, cfg.image_channels);
  kernels::pack_image(rgb, height * width, cfg.image_channels, image.stride, image.data, stream);
  run_conv(w.encoder.conv_in, image, k_pad_same, 1, nullptr, f.live(height, width, cfg.base_dim), f.pool.prep,
           stream);
  f.note("enc.conv_in", height, width, cfg.base_dim);

  int h = height, wide = width;
  for (int index = 0; index < cfg.stages(); ++index) {
    const Stage& stage = w.encoder.stages[std::size_t(index)];
    const int out_h = stage.has_resample ? h / 2 : h;
    const int out_w = stage.has_resample ? wide / 2 : wide;

    const Act shortcut = f.at(3, out_h, out_w, stage.out_dim);
    kernels::avg_down(f.pool.plane[f.cur], h, wide, stage.in_dim, padded_channels(stage.in_dim),
                      stage.out_dim, shortcut.stride, stage.has_resample ? 2 : 1, stage.temporal ? 2 : 1,
                      shortcut.data, stream);

    for (std::size_t r = 0; r < stage.resnets.size(); ++r)
      f.resnet(stage.resnets[r], h, wide, r == 0 ? stage.in_dim : stage.out_dim, stage.out_dim);

    if (stage.has_resample) {
      run_conv(stage.resample, f.live(h, wide, stage.out_dim), k_pad_down, 2, nullptr,
               f.next(out_h, out_w, stage.out_dim), f.pool.prep, stream);
      f.flip();
    }
    kernels::add(shortcut.data, out_h * out_w, stage.out_dim, shortcut.stride,
                 padded_channels(stage.out_dim), f.pool.plane[f.cur], stream);
    h = out_h;
    wide = out_w;
    f.note("enc.down." + std::to_string(index), h, wide, stage.out_dim);
  }

  const int tail = cfg.encoder_dim(cfg.stages());
  f.mid(w.encoder, h, wide, tail);
  f.note("enc.mid", h, wide, tail);

  const int moments = 2 * cfg.z_dim;
  f.head(w.encoder.norm_out, w.encoder.conv_out, h, wide, tail, moments);
  f.note("enc.out", h, wide, moments);

  run_conv(w.quant, f.live(h, wide, moments), k_pad_none, 1, nullptr, f.next(h, wide, moments), f.pool.prep,
           stream);
  f.flip();
  f.note("enc.quant", h, wide, moments);

  kernels::latent_out(f.pool.plane[f.cur], h * wide, cfg.z_dim, padded_channels(moments), w.mean, w.inv_std,
                      latent, stream);
}

void decode(const Config& cfg, const Weights& w, const float* latent, int height, int width, void* scratch,
            std::size_t scratch_bytes, std::uint8_t* rgb, cudaStream_t stream, Tap tap, void* user) {
  TELA_CHECK(height > 0 && width > 0 && height % k_spatial_ratio == 0 && width % k_spatial_ratio == 0,
           "qwenimage vae decode: " + std::to_string(width) + "x" + std::to_string(height) +
               " is not a positive multiple of " + std::to_string(k_spatial_ratio));
  const Budget b = budget_for(cfg, height, width, true);
  Flow f{carve(b, scratch, scratch_bytes, "qwenimage vae"), stream, 0, 1, tap, user};

  int h = height / k_spatial_ratio, wide = width / k_spatial_ratio;
  const Act z = f.live(h, wide, cfg.z_dim);
  kernels::latent_in(latent, h * wide, cfg.z_dim, w.mean, w.std_dev, z.stride, z.data, stream);
  run_conv(w.post_quant, z, k_pad_none, 1, nullptr, f.next(h, wide, cfg.z_dim), f.pool.prep, stream);
  f.flip();
  f.note("dec.post_quant", h, wide, cfg.z_dim);

  const int head = cfg.decoder_dim(0);
  run_conv(w.decoder.conv_in, f.live(h, wide, cfg.z_dim), k_pad_same, 1, nullptr, f.next(h, wide, head),
           f.pool.prep, stream);
  f.flip();
  f.note("dec.conv_in", h, wide, head);

  f.mid(w.decoder, h, wide, head);
  f.note("dec.mid", h, wide, head);

  for (int index = 0; index < cfg.stages(); ++index) {
    const Stage& stage = w.decoder.stages[std::size_t(index)];
    const int out_h = stage.has_resample ? h * 2 : h;
    const int out_w = stage.has_resample ? wide * 2 : wide;

    Act shortcut{};
    if (stage.has_resample) {
      shortcut = f.at(3, out_h, out_w, stage.out_dim);
      kernels::dup_up(f.pool.plane[f.cur], h, wide, stage.in_dim, padded_channels(stage.in_dim),
                      stage.out_dim, shortcut.stride, 2, stage.temporal ? 2 : 1, shortcut.data, stream);
    }

    for (std::size_t r = 0; r < stage.resnets.size(); ++r)
      f.resnet(stage.resnets[r], h, wide, r == 0 ? stage.in_dim : stage.out_dim, stage.out_dim);

    if (stage.has_resample) {
      kernels::upsample2x(f.pool.plane[f.cur], h, wide, stage.out_dim, padded_channels(stage.out_dim),
                          padded_channels(stage.out_dim), f.pool.plane[2], stream);
      run_conv(stage.resample,
               {f.pool.plane[2], out_h, out_w, stage.out_dim, padded_channels(stage.out_dim)}, k_pad_same, 1,
               nullptr, f.next(out_h, out_w, stage.out_dim), f.pool.prep, stream);
      f.flip();
      kernels::add(shortcut.data, out_h * out_w, stage.out_dim, shortcut.stride,
                   padded_channels(stage.out_dim), f.pool.plane[f.cur], stream);
    }
    h = out_h;
    wide = out_w;
    f.note("dec.up." + std::to_string(index), h, wide, stage.out_dim);
  }

  const int last = cfg.decoder_dim(cfg.stages());
  f.head(w.decoder.norm_out, w.decoder.conv_out, h, wide, last, cfg.image_channels);
  f.note("dec.out", h, wide, cfg.image_channels);
  kernels::unpack_image(f.pool.plane[f.cur], h * wide, padded_channels(cfg.image_channels), rgb, stream);
}

}
