#include "models/magi2/audio_vae.h"

#include "models/common/stage.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "kernels/conv/conv1d.h"
#include "kernels/linear/blas.h"
#include "kernels/norm/norm.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/options.h"
#include "nn/linear.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::magi2 {
namespace {

constexpr int k_halo = 32;
constexpr int k_enc_chunk = 128;
constexpr int k_enc_halo = 16;
constexpr float k_ln_eps = 1e-5f;
constexpr std::size_t k_blas_ws_bytes = std::size_t(16) << 20;
constexpr std::size_t k_align_bytes = 256u;
constexpr std::uint32_t k_gemm_align_bytes = 16u;
constexpr std::array<int, 3> k_res_dilations = {1, 3, 9};

struct LinearW {
  const float* weight = nullptr;
  const float* bias = nullptr;
  int out = 0;
  int in = 0;
};

struct ConvW {
  const float* weight = nullptr;
  const float* bias = nullptr;
  int out = 0;
  int in = 0;
  int taps = 0;
};

struct SnakeW {
  const float* alpha = nullptr;
  const float* inv_beta = nullptr;
  int channels = 0;
};

struct TransformerLayerW {
  const float* pre_norm_gamma = nullptr;
  LinearW to_qkv{};
  LinearW to_out{};
  const float* ff_norm_gamma = nullptr;
  LinearW ff_glu{};
  LinearW ff_down{};
};

struct ResUnitW {
  SnakeW act{};
  SnakeW act2{};
  ConvW conv1{};
  ConvW conv2{};
  int dilation = 1;
};

struct DecBlockW {
  SnakeW act{};
  ConvW up{};
  int stride = 1;
  int pad = 0;
  std::array<ResUnitW, 3> units{};
};

struct EncBlockW {
  std::array<ResUnitW, 3> units{};
  SnakeW act_down{};
  ConvW down{};
  int stride = 1;
  int pad = 0;
};

struct AudioWeights {
  const float* mean = nullptr;
  const float* std_dev = nullptr;
  const float* zero_ln_beta = nullptr;
  std::vector<TransformerLayerW> transformer;
  ConvW dec_in{};
  std::array<DecBlockW, AudioVaeConfig::k_num_blocks> blocks{};
  SnakeW dec_act{};
  ConvW dec_out{};
};

struct AudioEncoderWeights {
  const float* mean = nullptr;
  const float* std_dev = nullptr;
  ConvW enc_in{};
  std::array<EncBlockW, AudioVaeConfig::k_num_blocks> blocks{};
  SnakeW enc_act{};
  ConvW enc_out{};
};

std::string conv_weight_key(const Safetensors& st, const std::string& prefix) {
  if (st.has(prefix + ".weight_v")) return prefix + ".weight_v";
  return prefix + ".weight";
}

AudioVaeConfig probe_audio_encoder_config(const Safetensors& st) {
  AudioVaeConfig cfg{};
  const auto& ein = st.at(conv_weight_key(st, "encoder.layers.0")).shape;
  TELA_CHECK(ein.size() == 3 && ein[0] > 0 && ein[1] == AudioVaeConfig::k_out_channels && ein[2] == 7,
             "EAR_VAE encoder: invalid encoder.layers.0 shape");
  cfg.widths[0] = static_cast<int>(ein[0]);

  std::size_t hop = 1;
  for (int b = 0; b < AudioVaeConfig::k_num_blocks; ++b) {
    const std::string bp = "encoder.layers." + std::to_string(b + 1) + ".layers.4";
    const auto& dn_sh = st.at(conv_weight_key(st, bp)).shape;
    TELA_CHECK(dn_sh.size() == 3 && dn_sh[0] > 0 && dn_sh[1] == cfg.widths[static_cast<std::size_t>(b)],
               "EAR_VAE encoder: block channel mismatch at " + bp);
    TELA_CHECK(dn_sh[2] >= 2 && (dn_sh[2] % 2) == 0, "EAR_VAE encoder: invalid downsample kernel size at " + bp);
    const int out_c = static_cast<int>(dn_sh[0]);
    const int stride = static_cast<int>(dn_sh[2] / 2);
    cfg.widths[static_cast<std::size_t>(b + 1)] = out_c;
    cfg.strides[static_cast<std::size_t>(AudioVaeConfig::k_num_blocks - 1 - b)] = stride;
    hop = checked::mul(hop, static_cast<std::size_t>(stride));
    TELA_CHECK(hop <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
               "EAR_VAE encoder: hop_length overflow");
  }
  cfg.hop_length = static_cast<int>(hop);

  const auto& eout = st.at(conv_weight_key(st, "encoder.layers.7")).shape;
  TELA_CHECK(eout.size() == 3 && eout[0] > 0 && (eout[0] % 2) == 0 &&
                 eout[1] == cfg.widths[AudioVaeConfig::k_num_blocks] && eout[2] == 3,
             "EAR_VAE encoder: invalid encoder.layers.7 shape");
  cfg.latent_dim = static_cast<int>(eout[0] / 2);
  return cfg;
}

AudioVaeConfig probe_audio_config(const Safetensors& st) {
  AudioVaeConfig cfg{};
  const std::string p0 = "transformers.layers.0.pre_norm.gamma";
  TELA_CHECK(st.has(p0), "EAR_VAE: missing " + p0);
  const auto& g0 = st.at(p0).shape;
  TELA_CHECK(g0.size() == 1 && g0[0] > 0 && (g0[0] % AudioVaeConfig::k_head_dim) == 0,
             "EAR_VAE: invalid latent_dim in pre_norm.gamma");
  cfg.latent_dim = static_cast<int>(g0[0]);

  int n_layers = 0;
  while (st.has("transformers.layers." + std::to_string(n_layers) + ".pre_norm.gamma")) ++n_layers;
  TELA_CHECK(n_layers > 0, "EAR_VAE: zero transformer layers");
  cfg.transformer_layers = n_layers;

  const auto& ff2 = st.at("transformers.layers.0.ff.ff.2.weight").shape;
  TELA_CHECK(ff2.size() == 2 && ff2[0] == cfg.latent_dim && ff2[1] > 0, "EAR_VAE: invalid ff.2 shape");
  cfg.ff_dim = static_cast<int>(ff2[1]);

  const auto& din = st.at(conv_weight_key(st, "decoder.layers.0")).shape;
  TELA_CHECK(din.size() == 3 && din[1] == cfg.latent_dim && din[2] == 7, "EAR_VAE: invalid decoder.layers.0 shape");
  cfg.widths[AudioVaeConfig::k_num_blocks] = static_cast<int>(din[0]);

  int hop = 1;
  for (int b = 0; b < AudioVaeConfig::k_num_blocks; ++b) {
    const std::string bp = "decoder.layers." + std::to_string(b + 1) + ".layers.1";
    const auto& up_sh = st.at(conv_weight_key(st, bp)).shape;
    TELA_CHECK(up_sh.size() == 3 && up_sh[0] == cfg.widths[static_cast<std::size_t>(AudioVaeConfig::k_num_blocks - b)],
               "EAR_VAE: decoder block channel mismatch at " + bp);
    TELA_CHECK(up_sh[2] >= 2 && (up_sh[2] % 2) == 0, "EAR_VAE: invalid upsample kernel size at " + bp);
    const int out_c = static_cast<int>(up_sh[1]);
    const int stride = static_cast<int>(up_sh[2] / 2);
    cfg.widths[static_cast<std::size_t>(AudioVaeConfig::k_num_blocks - 1 - b)] = out_c;
    cfg.strides[static_cast<std::size_t>(b)] = stride;
    hop *= stride;
  }
  cfg.hop_length = hop;

  const auto& dout = st.at(conv_weight_key(st, "decoder.layers.7")).shape;
  TELA_CHECK(dout.size() == 3 && dout[0] == AudioVaeConfig::k_out_channels && dout[1] == cfg.widths[0] && dout[2] == 7,
             "EAR_VAE: invalid decoder.layers.7 shape");
  TELA_CHECK(!st.has("decoder.layers.7.bias"), "EAR_VAE: decoder.layers.7 must be bias-free");
  return cfg;
}

void validate_stats(const Safetensors& stats_st, int latent_dim, std::vector<float>& mean_out,
                    std::vector<float>& std_out) {
  TELA_CHECK(stats_st.has("mean") && stats_st.has("std"), "EAR_VAE stats: missing mean or std tensor");
  const TensorView& mv = stats_st.at("mean");
  const TensorView& sv = stats_st.at("std");
  TELA_CHECK(mv.dtype == Dtype::f32 && sv.dtype == Dtype::f32, "EAR_VAE stats: mean and std must be F32");
  TELA_CHECK(mv.shape.size() == 1 && mv.shape[0] == latent_dim && sv.shape.size() == 1 && sv.shape[0] == latent_dim,
             "EAR_VAE stats: expected 1D [" + std::to_string(latent_dim) + "] mean and std");

  mean_out.resize(static_cast<std::size_t>(latent_dim));
  std_out.resize(static_cast<std::size_t>(latent_dim));
  read_into(stats_st, "mean", mean_out.data(), static_cast<std::size_t>(latent_dim));
  read_into(stats_st, "std", std_out.data(), static_cast<std::size_t>(latent_dim));
  for (int c = 0; c < latent_dim; ++c) {
    TELA_CHECK(std::isfinite(mean_out[static_cast<std::size_t>(c)]), "EAR_VAE stats: non-finite mean");
    const float s = std_out[static_cast<std::size_t>(c)];
    TELA_CHECK(std::isfinite(s) && s > 0.0f, "EAR_VAE stats: std must be finite and > 0");
  }
}

struct AudioPacker {
  const Safetensors* st = nullptr;
  std::span<const float> mean_host{};
  std::span<const float> std_host{};
  Bump bump{};
  std::byte* host_base = nullptr;

  float* host_ptr(const float* dev_ptr) const noexcept {
    if (!host_base || !dev_ptr) return nullptr;
    const auto off = static_cast<std::size_t>(reinterpret_cast<const std::byte*>(dev_ptr) - bump.base);
    return reinterpret_cast<float*>(host_base + off);
  }

  const float* alloc_f32(std::size_t count) { return bump.alloc<float>(count, k_align_bytes); }

  const float* load_vec(const std::string& name, int count) {
    const float* dev = alloc_f32(static_cast<std::size_t>(count));
    if (!host_base) return dev;
    const TensorView& tv = st->at(name);
    TELA_CHECK(tv.shape.size() == 1 && tv.shape[0] == count, "EAR_VAE: vector shape mismatch for " + name);
    read_into(*st, name, host_ptr(dev), static_cast<std::size_t>(count));
    return dev;
  }

  LinearW load_linear(const std::string& prefix, int out, int in, bool has_bias) {
    LinearW l{};
    l.out = out;
    l.in = in;
    const std::size_t w_count = checked::mul(std::size_t(out), std::size_t(in));
    l.weight = alloc_f32(w_count);
    l.bias = has_bias ? alloc_f32(static_cast<std::size_t>(out)) : nullptr;
    if (!host_base) return l;

    const std::string wn = prefix + ".weight";
    const auto& wsh = st->at(wn).shape;
    TELA_CHECK(wsh.size() == 2 && wsh[0] == out && wsh[1] == in, "EAR_VAE: linear shape mismatch for " + wn);
    read_into(*st, wn, host_ptr(l.weight), w_count);
    if (has_bias) {
      const std::string bn = prefix + ".bias";
      const auto& bsh = st->at(bn).shape;
      TELA_CHECK(bsh.size() == 1 && bsh[0] == out, "EAR_VAE: bias shape mismatch for " + bn);
      read_into(*st, bn, host_ptr(l.bias), static_cast<std::size_t>(out));
    }
    return l;
  }

  SnakeW load_snake(const std::string& prefix, int channels) {
    SnakeW s{};
    s.channels = channels;
    s.alpha = alloc_f32(static_cast<std::size_t>(channels));
    s.inv_beta = alloc_f32(static_cast<std::size_t>(channels));
    if (!host_base) return s;

    const std::string an = prefix + ".alpha";
    const std::string bn = prefix + ".beta";
    const auto& ash = st->at(an).shape;
    const auto& bsh = st->at(bn).shape;
    TELA_CHECK(ash.size() == 1 && ash[0] == channels && bsh.size() == 1 && bsh[0] == channels,
               "EAR_VAE: SnakeBeta shape mismatch for " + prefix);
    float* ha = host_ptr(s.alpha);
    float* hb = host_ptr(s.inv_beta);
    read_into(*st, an, ha, static_cast<std::size_t>(channels));
    read_into(*st, bn, hb, static_cast<std::size_t>(channels));
    for (int c = 0; c < channels; ++c) {
      ha[c] = std::exp(ha[c]);
      hb[c] = 1.0f / (std::exp(hb[c]) + 1e-9f);
    }
    return s;
  }

  ConvW load_conv(const std::string& prefix, int out, int in, int taps, bool transposed, bool has_bias) {
    ConvW cv{};
    cv.out = out;
    cv.in = in;
    cv.taps = taps;
    const std::size_t count = checked::mul(checked::mul(std::size_t(out), std::size_t(in)), std::size_t(taps));
    cv.weight = alloc_f32(count);
    cv.bias = has_bias ? alloc_f32(static_cast<std::size_t>(out)) : nullptr;
    if (!host_base) return cv;

    const int d0 = transposed ? in : out;
    const int d1 = transposed ? out : in;
    std::vector<float> raw(count);
    if (st->has(prefix + ".weight_g") && st->has(prefix + ".weight_v")) {
      const std::string gn = prefix + ".weight_g";
      const std::string vn = prefix + ".weight_v";
      const auto& gsh = st->at(gn).shape;
      const auto& vsh = st->at(vn).shape;
      TELA_CHECK(vsh.size() == 3 && vsh[0] == d0 && vsh[1] == d1 && vsh[2] == taps,
                 "EAR_VAE: weight_v shape mismatch for " + vn);
      TELA_CHECK(gsh.size() == 3 && gsh[0] == d0 && gsh[1] == 1 && gsh[2] == 1,
                 "EAR_VAE: weight_g shape mismatch for " + gn);
      std::vector<float> g(static_cast<std::size_t>(d0));
      std::vector<float> v(count);
      read_into(*st, gn, g.data(), static_cast<std::size_t>(d0));
      read_into(*st, vn, v.data(), count);
      kernels::weight_norm_fold(g.data(), v.data(), d0, d1, taps, 0, raw.data());
    } else {
      const std::string wn = prefix + ".weight";
      const auto& wsh = st->at(wn).shape;
      TELA_CHECK(wsh.size() == 3 && wsh[0] == d0 && wsh[1] == d1 && wsh[2] == taps,
                 "EAR_VAE: conv weight shape mismatch for " + wn);
      read_into(*st, wn, raw.data(), count);
    }
    kernels::pack_conv1d_weight(raw.data(), host_ptr(cv.weight), out, in, taps, transposed);
    if (has_bias) {
      const std::string bn = prefix + ".bias";
      const auto& bsh = st->at(bn).shape;
      TELA_CHECK(bsh.size() == 1 && bsh[0] == out, "EAR_VAE: conv bias shape mismatch for " + bn);
      read_into(*st, bn, host_ptr(cv.bias), static_cast<std::size_t>(out));
    }
    return cv;
  }

  void walk(const AudioVaeConfig& cfg, AudioWeights& w) {
    w.mean = alloc_f32(static_cast<std::size_t>(cfg.latent_dim));
    w.std_dev = alloc_f32(static_cast<std::size_t>(cfg.latent_dim));
    w.zero_ln_beta = alloc_f32(static_cast<std::size_t>(cfg.latent_dim));
    if (host_base) {
      TELA_CHECK(mean_host.size() == static_cast<std::size_t>(cfg.latent_dim) &&
                     std_host.size() == static_cast<std::size_t>(cfg.latent_dim),
                 "EAR_VAE: stats length mismatch");
      std::memcpy(host_ptr(w.mean), mean_host.data(), mean_host.size() * sizeof(float));
      std::memcpy(host_ptr(w.std_dev), std_host.data(), std_host.size() * sizeof(float));
      std::memset(host_ptr(w.zero_ln_beta), 0, static_cast<std::size_t>(cfg.latent_dim) * sizeof(float));
    }

    w.transformer.resize(static_cast<std::size_t>(cfg.transformer_layers));
    for (int l = 0; l < cfg.transformer_layers; ++l) {
      const std::string lp = "transformers.layers." + std::to_string(l) + ".";
      TransformerLayerW& tl = w.transformer[static_cast<std::size_t>(l)];
      tl.pre_norm_gamma = load_vec(lp + "pre_norm.gamma", cfg.latent_dim);
      tl.to_qkv = load_linear(lp + "self_attn.to_qkv", 3 * cfg.latent_dim, cfg.latent_dim, false);
      tl.to_out = load_linear(lp + "self_attn.to_out", cfg.latent_dim, cfg.latent_dim, false);
      tl.ff_norm_gamma = load_vec(lp + "ff_norm.gamma", cfg.latent_dim);
      tl.ff_glu = load_linear(lp + "ff.ff.0.proj", 2 * cfg.ff_dim, cfg.latent_dim, true);
      tl.ff_down = load_linear(lp + "ff.ff.2", cfg.latent_dim, cfg.ff_dim, true);
    }

    const int top_c = cfg.widths[AudioVaeConfig::k_num_blocks];
    w.dec_in = load_conv("decoder.layers.0", top_c, cfg.latent_dim, 7, false, true);

    for (int b = 0; b < AudioVaeConfig::k_num_blocks; ++b) {
      const std::string bp = "decoder.layers." + std::to_string(b + 1) + ".layers.";
      const int in_c = cfg.widths[static_cast<std::size_t>(AudioVaeConfig::k_num_blocks - b)];
      const int out_c = cfg.widths[static_cast<std::size_t>(AudioVaeConfig::k_num_blocks - 1 - b)];
      const int stride = cfg.strides[static_cast<std::size_t>(b)];
      DecBlockW& blk = w.blocks[static_cast<std::size_t>(b)];
      blk.stride = stride;
      blk.pad = (stride + 1) / 2;
      blk.act = load_snake(bp + "0", in_c);
      blk.up = load_conv(bp + "1", out_c, in_c, 2 * stride, true, true);

      for (int u = 0; u < 3; ++u) {
        const std::string up = bp + std::to_string(2 + u) + ".layers.";
        ResUnitW& ru = blk.units[static_cast<std::size_t>(u)];
        ru.dilation = k_res_dilations[static_cast<std::size_t>(u)];
        ru.act = load_snake(up + "0", out_c);
        ru.conv1 = load_conv(up + "1", out_c, out_c, 7, false, true);
        ru.conv2 = load_conv(up + "3", out_c, out_c, 1, false, true);
      }
    }

    w.dec_act = load_snake("decoder.layers.6", cfg.widths[0]);
    w.dec_out = load_conv("decoder.layers.7", AudioVaeConfig::k_out_channels, cfg.widths[0], 7, false, false);
  }

  void walk_encoder(const AudioVaeConfig& cfg, AudioEncoderWeights& w) {
    w.mean = alloc_f32(static_cast<std::size_t>(cfg.latent_dim));
    w.std_dev = alloc_f32(static_cast<std::size_t>(cfg.latent_dim));
    if (host_base) {
      TELA_CHECK(mean_host.size() == static_cast<std::size_t>(cfg.latent_dim) &&
                     std_host.size() == static_cast<std::size_t>(cfg.latent_dim),
                 "EAR_VAE encoder: stats length mismatch");
      std::memcpy(host_ptr(w.mean), mean_host.data(), mean_host.size() * sizeof(float));
      std::memcpy(host_ptr(w.std_dev), std_host.data(), std_host.size() * sizeof(float));
    }

    w.enc_in = load_conv("encoder.layers.0", cfg.widths[0], AudioVaeConfig::k_out_channels, 7, false, true);

    for (int b = 0; b < AudioVaeConfig::k_num_blocks; ++b) {
      const std::string bp = "encoder.layers." + std::to_string(b + 1) + ".layers.";
      const int in_c = cfg.widths[static_cast<std::size_t>(b)];
      const int out_c = cfg.widths[static_cast<std::size_t>(b + 1)];
      const int stride = cfg.strides[static_cast<std::size_t>(AudioVaeConfig::k_num_blocks - 1 - b)];
      EncBlockW& blk = w.blocks[static_cast<std::size_t>(b)];
      blk.stride = stride;
      blk.pad = (stride + 1) / 2;

      for (int u = 0; u < 3; ++u) {
        const std::string up = bp + std::to_string(u) + ".layers.";
        ResUnitW& ru = blk.units[static_cast<std::size_t>(u)];
        ru.dilation = k_res_dilations[static_cast<std::size_t>(u)];
        ru.act = load_snake(up + "0", in_c);
        ru.conv1 = load_conv(up + "1", in_c, in_c, 7, false, true);
        ru.act2 = st->has(up + "2.alpha") ? load_snake(up + "2", in_c) : ru.act;
        ru.conv2 = load_conv(up + "3", in_c, in_c, 1, false, true);
      }
      blk.act_down = load_snake(bp + "3", in_c);
      blk.down = load_conv(bp + "4", out_c, in_c, 2 * stride, false, true);
    }

    const int top_c = cfg.widths[AudioVaeConfig::k_num_blocks];
    w.enc_act = load_snake("encoder.layers.6", top_c);
    w.enc_out = load_conv("encoder.layers.7", 2 * cfg.latent_dim, top_c, 3, false, true);
  }
};

void run_linear_f32(nn::Ctx& c, const nn::Workspace& ws, const LinearW& l, const float* x, float* y, int rows,
                    bool accumulate) {
  if (c.is_measuring()) return;
  linear::DenseGemm g{};
  g.w = l.weight;
  g.x = x;
  g.y = y;
  g.bias = l.bias;
  g.m = rows;
  g.n = l.out;
  g.k = l.in;
  g.compute = CUBLAS_COMPUTE_32F;
  g.beta = accumulate ? 1.0f : 0.0f;
  g.min_align = k_gemm_align_bytes;
  g.workspace = ws.data;
  g.workspace_bytes = ws.bytes;
  nn::dense_gemm(c, g);
}

std::size_t max_stage_floats(const AudioVaeConfig& cfg, int steps) {
  std::size_t best = kernels::Seq1d{nullptr, steps, cfg.latent_dim, k_halo, 1}.floats();
  int len = steps;
  best = std::max(best, kernels::Seq1d{nullptr, len, cfg.widths[AudioVaeConfig::k_num_blocks], k_halo, 1}.floats());
  for (int b = 0; b < AudioVaeConfig::k_num_blocks; ++b) {
    len *= cfg.strides[static_cast<std::size_t>(b)];
    const int out_c = cfg.widths[static_cast<std::size_t>(AudioVaeConfig::k_num_blocks - 1 - b)];
    best = std::max(best, kernels::Seq1d{nullptr, len, out_c, k_halo, 1}.floats());
  }
  return best;
}

void decode_impl(nn::Ctx& c, const AudioVaeConfig& cfg, const AudioWeights& w, const float* latents_a64, int steps,
                 float* stereo_2s_out, cudaStream_t stream) {
  TELA_CHECK(steps > 0, "AudioVae::decode: steps must be > 0");
  if (!c.is_measuring()) {
    TELA_CHECK(latents_a64 != nullptr && stereo_2s_out != nullptr, "AudioVae::decode: null I/O buffer");
  }

  auto outer = c.scope();
  const nn::Workspace blas_ws = c.alloc_ws(k_blas_ws_bytes);
  const std::size_t stage_floats = max_stage_floats(cfg, steps);
  auto* buf_a = static_cast<float*>(c.alloc_ws(stage_floats * sizeof(float)).data);
  auto* buf_b = static_cast<float*>(c.alloc_ws(stage_floats * sizeof(float)).data);
  auto* buf_c = static_cast<float*>(c.alloc_ws(stage_floats * sizeof(float)).data);

  const int dim = cfg.latent_dim;
  const int heads = dim / AudioVaeConfig::k_head_dim;

  kernels::Seq1d x_seq{buf_a, steps, dim, k_halo, 1};
  if (!c.is_measuring()) {
    kernels::zero_seq1d_halos(x_seq, stream);
    ops::ear_denorm_f32(latents_a64, w.mean, w.std_dev, x_seq.at(0), steps, dim, stream);
  }

  {
    auto tr_sc = c.scope();
    auto ln_buf = c.alloc<float>(steps, dim);
    auto qkv_buf = c.alloc<float>(steps, 3 * dim);
    auto attn_buf = c.alloc<float>(steps, dim);
    auto glu_in = c.alloc<float>(steps, 2 * cfg.ff_dim);
    auto glu_out = c.alloc<float>(steps, cfg.ff_dim);

    for (const TransformerLayerW& tl : w.transformer) {
      if (!c.is_measuring()) {
        norm::layer_norm(x_seq.at(0), tl.pre_norm_gamma, w.zero_ln_beta, steps, dim, k_ln_eps, ln_buf.data, stream);
      }
      run_linear_f32(c, blas_ws, tl.to_qkv, ln_buf.data, qkv_buf.data, steps, false);
      if (!c.is_measuring()) {
        ops::ear_rope32_attn_f32(qkv_buf.data, attn_buf.data, steps, heads, AudioVaeConfig::k_head_dim, stream);
      }
      run_linear_f32(c, blas_ws, tl.to_out, attn_buf.data, x_seq.at(0), steps, true);

      if (!c.is_measuring()) {
        norm::layer_norm(x_seq.at(0), tl.ff_norm_gamma, w.zero_ln_beta, steps, dim, k_ln_eps, ln_buf.data, stream);
      }
      run_linear_f32(c, blas_ws, tl.ff_glu, ln_buf.data, glu_in.data, steps, false);
      if (!c.is_measuring()) {
        ops::ear_glu_silu_f32(glu_in.data, glu_out.data, steps, cfg.ff_dim, stream);
      }
      run_linear_f32(c, blas_ws, tl.ff_down, glu_out.data, x_seq.at(0), steps, true);
    }
  }

  float* p_x = buf_a;
  float* p_h = buf_b;
  float* p_g = buf_c;

  int cur_len = steps;
  int cur_c = cfg.widths[AudioVaeConfig::k_num_blocks];
  kernels::Seq1d y_seq{p_g, cur_len, cur_c, 0, 1};
  if (!c.is_measuring()) {
    const kernels::Conv1dParams p0{w.dec_in.in, w.dec_in.out, w.dec_in.taps, 1, 1, 3, 1, false, false};
    kernels::conv1d(x_seq, w.dec_in.weight, w.dec_in.bias, p0, y_seq, blas_ws.data, blas_ws.bytes, stream);
  }
  std::swap(p_x, p_g);

  for (int b = 0; b < AudioVaeConfig::k_num_blocks; ++b) {
    const DecBlockW& blk = w.blocks[static_cast<std::size_t>(b)];
    const int next_len = cur_len * blk.stride;
    const int next_c = blk.up.out;
    if (!c.is_measuring()) {
      kernels::Seq1d cur_x{p_x, cur_len, cur_c, 0, 1};
      kernels::Seq1d cur_h{p_h, cur_len, cur_c, k_halo, 1};
      kernels::zero_seq1d_halos(cur_h, stream);
      kernels::snake1d(cur_x, blk.act.alpha, cur_h, stream, blk.act.inv_beta);

      kernels::Seq1d next_x{p_g, next_len, next_c, 0, 1};
      const kernels::Conv1dParams up_p{blk.up.in, blk.up.out, blk.up.taps, blk.stride, 1, blk.pad, 1, false, false};
      kernels::conv_transpose1d(cur_h, blk.up.weight, blk.up.bias, up_p, next_x, blas_ws.data, blas_ws.bytes, stream);
    }
    std::swap(p_x, p_g);
    cur_len = next_len;
    cur_c = next_c;

    if (!c.is_measuring()) {
      kernels::Seq1d cur_x{p_x, cur_len, cur_c, 0, 1};
      kernels::Seq1d cur_h{p_h, cur_len, cur_c, k_halo, 1};
      kernels::Seq1d cur_g{p_g, cur_len, cur_c, 0, 1};
      kernels::zero_seq1d_halos(cur_h, stream);

      for (const ResUnitW& ru : blk.units) {
        kernels::snake1d(cur_x, ru.act.alpha, cur_h, stream, ru.act.inv_beta);
        const kernels::Conv1dParams p1{ru.conv1.in, ru.conv1.out, ru.conv1.taps, 1, ru.dilation, 3 * ru.dilation, 1,
                                       false, false};
        kernels::conv1d(cur_h, ru.conv1.weight, ru.conv1.bias, p1, cur_g, blas_ws.data, blas_ws.bytes, stream);
        kernels::snake1d(cur_g, ru.act.alpha, cur_h, stream, ru.act.inv_beta);
        const kernels::Conv1dParams p2{ru.conv2.in, ru.conv2.out, ru.conv2.taps, 1, 1, 0, 1, true, false};
        kernels::conv1d(cur_h, ru.conv2.weight, ru.conv2.bias, p2, cur_x, blas_ws.data, blas_ws.bytes, stream);
      }
    }
  }

  const int total_samples = cfg.output_samples(steps);
  auto out_tc = c.alloc<float>(total_samples, AudioVaeConfig::k_out_channels);
  if (!c.is_measuring()) {
    kernels::Seq1d cur_x{p_x, cur_len, cur_c, 0, 1};
    kernels::Seq1d cur_h{p_h, cur_len, cur_c, k_halo, 1};
    kernels::zero_seq1d_halos(cur_h, stream);
    kernels::snake1d(cur_x, w.dec_act.alpha, cur_h, stream, w.dec_act.inv_beta);

    kernels::Seq1d y_out{out_tc.data, total_samples, AudioVaeConfig::k_out_channels, 0, 1};
    const kernels::Conv1dParams pf{w.dec_out.in, w.dec_out.out, w.dec_out.taps, 1, 1, 3, 1, false, false};
    kernels::conv1d(cur_h, w.dec_out.weight, nullptr, pf, y_out, blas_ws.data, blas_ws.bytes, stream);
    ops::ear_interleaved_to_planar_f32(out_tc.data, stereo_2s_out, total_samples, AudioVaeConfig::k_out_channels,
                                       stream);
  }
}

std::size_t max_enc_stage_floats(const AudioVaeConfig& cfg, int max_piece_samples) {
  std::size_t best = kernels::Seq1d{nullptr, max_piece_samples, AudioVaeConfig::k_out_channels, k_halo, 1}.floats();
  int len = max_piece_samples;
  best = std::max(best, kernels::Seq1d{nullptr, len, cfg.widths[0], k_halo, 1}.floats());
  for (int b = 0; b < AudioVaeConfig::k_num_blocks; ++b) {
    const int stride = cfg.strides[static_cast<std::size_t>(AudioVaeConfig::k_num_blocks - 1 - b)];
    const int pad = (stride + 1) / 2;
    const kernels::Conv1dParams dp{cfg.widths[static_cast<std::size_t>(b)],
                                   cfg.widths[static_cast<std::size_t>(b + 1)], 2 * stride, stride, 1, pad, 1, false,
                                   false};
    len = dp.out_rows(len);
    best = std::max(best, kernels::Seq1d{nullptr, std::max(1, len), cfg.widths[static_cast<std::size_t>(b + 1)], k_halo,
                                         1}
                              .floats());
  }
  best = std::max(best, kernels::Seq1d{nullptr, std::max(1, len), 2 * cfg.latent_dim, k_halo, 1}.floats());
  return best;
}

void encode_impl(nn::Ctx& c, const AudioVaeConfig& cfg, const AudioEncoderWeights& w, const float* stereo_s2,
                 int sample_frames, float* latents_a64_out, cudaStream_t stream) {
  const int total_steps = cfg.encode_steps(sample_frames);
  TELA_CHECK(total_steps > 0, "AudioVae::encode: sample_frames must be >= hop_length");
  if (!c.is_measuring()) {
    TELA_CHECK(stereo_s2 != nullptr && latents_a64_out != nullptr, "AudioVae::encode: null I/O buffer");
  }

  int max_piece_samples = 0;
  for (int start = 0; start < total_steps; start += k_enc_chunk) {
    const int end = std::min(start + k_enc_chunk, total_steps);
    const int left = std::max(0, start - k_enc_halo);
    const int right_samples = (end + k_enc_halo < total_steps) ? (end + k_enc_halo) * cfg.hop_length : sample_frames;
    max_piece_samples = std::max(max_piece_samples, right_samples - left * cfg.hop_length);
  }

  auto outer = c.scope();
  const nn::Workspace blas_ws = c.alloc_ws(k_blas_ws_bytes);
  const std::size_t stage_floats = max_enc_stage_floats(cfg, max_piece_samples);
  auto* buf_a = static_cast<float*>(c.alloc_ws(stage_floats * sizeof(float)).data);
  auto* buf_b = static_cast<float*>(c.alloc_ws(stage_floats * sizeof(float)).data);
  auto* buf_c = static_cast<float*>(c.alloc_ws(stage_floats * sizeof(float)).data);
  if (c.is_measuring()) return;

  for (int start = 0; start < total_steps; start += k_enc_chunk) {
    const int end = std::min(start + k_enc_chunk, total_steps);
    const int left = std::max(0, start - k_enc_halo);
    const int right_samples = (end + k_enc_halo < total_steps) ? (end + k_enc_halo) * cfg.hop_length : sample_frames;
    const int piece_samples = right_samples - left * cfg.hop_length;

    float* p_x = buf_a;
    float* p_h = buf_b;
    float* p_g = buf_c;

    kernels::Seq1d in_seq{p_h, piece_samples, AudioVaeConfig::k_out_channels, k_halo, 1};
    kernels::zero_seq1d_halos(in_seq, stream);
    CUDA_CHECK(cudaMemcpyAsync(in_seq.at(0),
                               stereo_s2 + static_cast<std::size_t>(left) * static_cast<std::size_t>(cfg.hop_length) *
                                               AudioVaeConfig::k_out_channels,
                               static_cast<std::size_t>(piece_samples) * AudioVaeConfig::k_out_channels * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));

    int cur_len = piece_samples;
    int cur_c = cfg.widths[0];
    kernels::Seq1d y0{p_x, cur_len, cur_c, 0, 1};
    const kernels::Conv1dParams p0{w.enc_in.in, w.enc_in.out, w.enc_in.taps, 1, 1, 3, 1, false, false};
    kernels::conv1d(in_seq, w.enc_in.weight, w.enc_in.bias, p0, y0, blas_ws.data, blas_ws.bytes, stream);

    for (int b = 0; b < AudioVaeConfig::k_num_blocks; ++b) {
      const EncBlockW& blk = w.blocks[static_cast<std::size_t>(b)];
      kernels::Seq1d cur_x{p_x, cur_len, cur_c, 0, 1};
      kernels::Seq1d cur_h{p_h, cur_len, cur_c, k_halo, 1};
      kernels::Seq1d cur_g{p_g, cur_len, cur_c, 0, 1};
      kernels::zero_seq1d_halos(cur_h, stream);

      for (const ResUnitW& ru : blk.units) {
        kernels::snake1d(cur_x, ru.act.alpha, cur_h, stream, ru.act.inv_beta);
        const kernels::Conv1dParams p1{ru.conv1.in, ru.conv1.out, ru.conv1.taps, 1, ru.dilation, 3 * ru.dilation, 1,
                                       false, false};
        kernels::conv1d(cur_h, ru.conv1.weight, ru.conv1.bias, p1, cur_g, blas_ws.data, blas_ws.bytes, stream);
        kernels::snake1d(cur_g, ru.act2.alpha, cur_h, stream, ru.act2.inv_beta);
        const kernels::Conv1dParams p2{ru.conv2.in, ru.conv2.out, ru.conv2.taps, 1, 1, 0, 1, true, false};
        kernels::conv1d(cur_h, ru.conv2.weight, ru.conv2.bias, p2, cur_x, blas_ws.data, blas_ws.bytes, stream);
      }

      kernels::snake1d(cur_x, blk.act_down.alpha, cur_h, stream, blk.act_down.inv_beta);
      const kernels::Conv1dParams dp{blk.down.in, blk.down.out, blk.down.taps, blk.stride, 1, blk.pad, 1, false, false};
      const int next_len = dp.out_rows(cur_len);
      TELA_CHECK(next_len > 0, "AudioVae::encode: downsampled length underflow");
      kernels::Seq1d next_x{p_g, next_len, blk.down.out, 0, 1};
      kernels::conv1d(cur_h, blk.down.weight, blk.down.bias, dp, next_x, blas_ws.data, blas_ws.bytes, stream);
      std::swap(p_x, p_g);
      cur_len = next_len;
      cur_c = blk.down.out;
    }

    kernels::Seq1d cur_x{p_x, cur_len, cur_c, 0, 1};
    kernels::Seq1d cur_h{p_h, cur_len, cur_c, k_halo, 1};
    kernels::zero_seq1d_halos(cur_h, stream);
    kernels::snake1d(cur_x, w.enc_act.alpha, cur_h, stream, w.enc_act.inv_beta);

    kernels::Seq1d out_seq{p_g, cur_len, 2 * cfg.latent_dim, 0, 1};
    const kernels::Conv1dParams pf{w.enc_out.in, w.enc_out.out, w.enc_out.taps, 1, 1, 1, 1, false, false};
    kernels::conv1d(cur_h, w.enc_out.weight, w.enc_out.bias, pf, out_seq, blas_ws.data, blas_ws.bytes, stream);

    const int valid_steps = end - start;
    TELA_CHECK(cur_len >= (start - left) + valid_steps, "AudioVae::encode: chunk latent length shorter than expected");
    ops::ear_split_mean_norm_f32(out_seq.at(0, start - left), w.mean, w.std_dev,
                                 latents_a64_out + static_cast<std::size_t>(start) * static_cast<std::size_t>(cfg.latent_dim),
                                 valid_steps, cfg.latent_dim, stream);
  }
}

void load_stats_host(const std::filesystem::path& stats_path, int latent_dim, std::vector<float>& mean_host,
                     std::vector<float>& std_host) {
  if (latent_dim == 64) {
    const models::magi2::AudioLatentStats stats = models::magi2::validate_audio_latent_stats(stats_path);
    mean_host.assign(stats.mean.begin(), stats.mean.end());
    std_host.assign(stats.std.begin(), stats.std.end());
  } else {
    const Safetensors stats_st(stats_path);
    validate_stats(stats_st, latent_dim, mean_host, std_host);
  }
}

}  // namespace

struct AudioVae::Impl {
  AudioVaeConfig cfg{};
  int device = -1;
  Arena weights_arena;
  AudioWeights w{};
  AudioEncoderWeights ew{};
  bool has_decoder = false;
  bool has_encoder = false;
  bool loaded = false;

  ~Impl() noexcept {
    gpu::NothrowDeviceGuard dg(device);
    weights_arena.release();
  }

  static std::unique_ptr<Impl> create(const std::filesystem::path& weights_path,
                                      const std::filesystem::path& stats_path, bool is_encoder, cudaStream_t stream) {
    models::magi2::reject_pickle_or_zip(weights_path, "EAR_VAE weights");
    models::magi2::reject_pickle_or_zip(stats_path, "EAR_VAE stats");

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    gpu::DeviceGuard dg(dev);
    auto impl = std::make_unique<Impl>();
    impl->device = dev;

    const Safetensors st(weights_path);
    impl->cfg = is_encoder ? probe_audio_encoder_config(st) : probe_audio_config(st);

    std::vector<float> mean_host;
    std::vector<float> std_host;
    load_stats_host(stats_path, impl->cfg.latent_dim, mean_host, std_host);

    auto walk_target = [&](AudioPacker& p) {
      if (is_encoder) p.walk_encoder(impl->cfg, impl->ew);
      else p.walk(impl->cfg, impl->w);
    };

    AudioPacker meas{.st = &st, .mean_host = mean_host, .std_host = std_host, .bump = Bump::measure()};
    walk_target(meas);
    const std::size_t total_bytes = meas.bump.bytes();

    impl->weights_arena.resize(total_bytes);
    auto staging = model::alloc_host_stage(total_bytes, "EAR_VAE weight staging", "audio_vae_stage_pageable");
    std::byte* host_stage = staging ? staging->data() : nullptr;
    TELA_CHECK(total_bytes == 0 || host_stage != nullptr, "EAR_VAE: null host staging buffer");
    AudioPacker pack{.st = &st,
                     .mean_host = mean_host,
                     .std_host = std_host,
                     .bump = Bump::over(impl->weights_arena.at(0), total_bytes),
                     .host_base = host_stage};
    walk_target(pack);

    if (total_bytes > 0) {
      CUDA_CHECK(cudaMemcpyAsync(impl->weights_arena.at(0), host_stage, total_bytes, cudaMemcpyHostToDevice, stream));
      gpu::sync_setup(stream);
    }
    st.advise_dontneed();
    os::trim_working_set();

    impl->has_encoder = is_encoder;
    impl->has_decoder = !is_encoder;
    impl->loaded = true;
    return impl;
  }
};

AudioVae::AudioVae(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
AudioVae::~AudioVae() noexcept = default;

std::unique_ptr<AudioVae> AudioVae::load(const std::filesystem::path& weights_path,
                                         const std::filesystem::path& stats_path, cudaStream_t stream) {
  return std::unique_ptr<AudioVae>(new AudioVae(Impl::create(weights_path, stats_path, false, stream)));
}

std::unique_ptr<AudioVae> AudioVae::load_encoder(const std::filesystem::path& weights_path,
                                                 const std::filesystem::path& stats_path, cudaStream_t stream) {
  return std::unique_ptr<AudioVae>(new AudioVae(Impl::create(weights_path, stats_path, true, stream)));
}

void AudioVae::free_vram(cudaStream_t stream) {
  if (!impl_ || !impl_->loaded) return;
  gpu::DeviceGuard dg(impl_->device);
  gpu::drain_teardown(stream);
  impl_->weights_arena.release();
  impl_->has_decoder = false;
  impl_->has_encoder = false;
  impl_->loaded = false;
}

bool AudioVae::is_loaded() const noexcept { return impl_ && impl_->loaded; }
bool AudioVae::has_encoder() const noexcept { return impl_ && impl_->loaded && impl_->has_encoder; }
std::size_t AudioVae::vram_bytes() const noexcept { return impl_ ? impl_->weights_arena.capacity() : 0u; }
const AudioVaeConfig& AudioVae::config() const noexcept { return impl_->cfg; }

std::size_t AudioVae::estimate_decode_vram_bytes(const std::filesystem::path& weights_path,
                                                 const std::filesystem::path& stats_path, int steps) {
  models::magi2::reject_pickle_or_zip(weights_path, "EAR_VAE weights");
  models::magi2::reject_pickle_or_zip(stats_path, "EAR_VAE stats");
  const Safetensors st(weights_path);
  const AudioVaeConfig cfg = probe_audio_config(st);
  std::vector<float> mean_host(static_cast<std::size_t>(cfg.latent_dim), 0.0f);
  std::vector<float> std_host(static_cast<std::size_t>(cfg.latent_dim), 1.0f);
  AudioWeights dummy{};
  AudioPacker meas{.st = &st, .mean_host = mean_host, .std_host = std_host, .bump = Bump::measure()};
  meas.walk(cfg, dummy);
  const std::size_t weights_b = meas.bump.bytes();
  nn::Ctx m = nn::Ctx::measure();
  decode_impl(m, cfg, dummy, nullptr, steps, nullptr, nullptr);
  const std::size_t stereo_b =
      checked::mul(checked::mul(std::size_t(AudioVaeConfig::k_out_channels), std::size_t(cfg.output_samples(steps))),
                   sizeof(float));
  return checked::add(weights_b,
                      checked::add(checked::round_up(m.total_bytes(), 256u), checked::round_up(stereo_b, 256u)));
}

std::size_t AudioVae::scratch_bytes(int steps) const {
  TELA_CHECK(is_loaded() && impl_->has_decoder, "AudioVae: decoder weights not loaded");
  nn::Ctx m = nn::Ctx::measure();
  decode_impl(m, impl_->cfg, impl_->w, nullptr, steps, nullptr, nullptr);
  return m.total_bytes();
}

std::size_t AudioVae::encode_scratch_bytes(int sample_frames) const {
  TELA_CHECK(is_loaded() && impl_->has_encoder, "AudioVae: encoder weights not loaded");
  nn::Ctx m = nn::Ctx::measure();
  encode_impl(m, impl_->cfg, impl_->ew, nullptr, sample_frames, nullptr, nullptr);
  return m.total_bytes();
}

void AudioVae::decode(nn::Ctx& c, const float* latents_a64, int steps, float* stereo_2s_out,
                      cudaStream_t stream) const {
  TELA_CHECK(is_loaded() && impl_->has_decoder, "AudioVae: decoder weights not loaded");
  gpu::DeviceGuard dg(impl_->device);
  const cudaStream_t s = stream ? stream : c.stream;
  decode_impl(c, impl_->cfg, impl_->w, latents_a64, steps, stereo_2s_out, s);
}

void AudioVae::encode(nn::Ctx& c, const float* stereo_s2, int sample_frames, float* latents_a64_out,
                      cudaStream_t stream) const {
  TELA_CHECK(is_loaded() && impl_->has_encoder, "AudioVae: encoder weights not loaded");
  gpu::DeviceGuard dg(impl_->device);
  const cudaStream_t s = stream ? stream : c.stream;
  encode_impl(c, impl_->cfg, impl_->ew, stereo_s2, sample_frames, latents_a64_out, s);
}

}  // namespace tela::magi2
