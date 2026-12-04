#include "models/h3/audio_vae.h"

#include "core/check.h"
#include "core/math.h"
#include "core/safetensors.h"

#include <cmath>
#include <cstring>
#include <initializer_list>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace h3::audio_vae {

namespace {

constexpr std::size_t k_align_elems = 64;

class Packer {
 public:
  explicit Packer(const std::filesystem::path& file) : file_(file) {}

  const std::vector<float>& host() const { return host_; }
  std::vector<float> take() { return std::move(host_); }

  void read_float(const std::string& name, std::span<const std::int64_t> shape, float* dst) {
    const TensorView& v = expect_float(file_, name, shape);
    std::size_t count = 1;
    for (std::int64_t d : v.shape) count *= std::size_t(d);
    read_into(file_, name, dst, count);
  }
  void read_float(const std::string& name, std::initializer_list<std::int64_t> shape, float* dst) {
    read_float(name, std::span<const std::int64_t>(shape.begin(), shape.size()), dst);
  }

  Offset tensor(const std::string& name, std::initializer_list<std::int64_t> shape) {
    std::size_t count = 1;
    for (std::int64_t d : shape) count *= std::size_t(d);
    const Offset offset = reserve(count);
    read_float(name, shape, &host_[offset]);
    return offset;
  }

  Offset weight_3d(const std::string& name, int out, int in, int taps, bool transposed) {
    const std::size_t count = std::size_t(out) * in * taps;
    const Offset offset = reserve(count);
    const std::int64_t shape[3] = {transposed ? in : out, transposed ? out : in, taps};
    if (!transposed && taps == 1) {
      read_float(name, shape, &host_[offset]);
      return offset;
    }
    std::vector<float> src(count);
    read_float(name, shape, src.data());
    for (int o = 0; o < out; ++o)
      for (int i = 0; i < in; ++i)
        for (int t = 0; t < taps; ++t) {
          const std::size_t src_idx = transposed ? ((std::size_t(i) * out + o) * taps + t)
                                                 : ((std::size_t(o) * in + i) * taps + t);
          host_[offset + (std::size_t(t) * out + o) * in + i] = src[src_idx];
        }
    return offset;
  }

  Layer layer_conv(const std::string& prefix, int out, int in, int taps, bool transposed = false) {
    return {weight_3d(prefix + ".weight", out, in, taps, transposed), tensor(prefix + ".bias", {out}), out, in, taps};
  }

  Layer layer_linear(const std::string& prefix, int out, int in) {
    return {tensor(prefix + ".weight", {out, in}), tensor(prefix + ".bias", {out}), out, in, 1};
  }

  AntiAliasAct anti_alias_act(const std::string& prefix, int ch) {
    AntiAliasAct a;
    a.alpha = tensor(prefix + ".act.alpha", {ch});
    a.inv_beta = tensor(prefix + ".act.beta", {ch});
    for (int c = 0; c < ch; ++c) {
      host_[a.alpha + c] = std::exp(host_[a.alpha + c]);
      host_[a.inv_beta + c] = 1.f / (std::exp(host_[a.inv_beta + c]) + 1e-9f);
    }
    a.up_filter = tensor(prefix + ".upsample.filter", {1, 1, 12});
    a.down_filter = tensor(prefix + ".downsample.lowpass.filter", {1, 1, 12});
    return a;
  }

  Norm norm(const std::string& prefix, int width) {
    return {tensor(prefix + ".weight", {width}), tensor(prefix + ".bias", {width})};
  }

  Layer stack(const std::string& first, const std::string& second, int out, int in) {
    const std::size_t wcount = std::size_t(out) * in;
    Layer both{reserve(2 * wcount), reserve(std::size_t(2) * out), 2 * out, in, 1};
    read_float(first + ".weight", {out, in}, &host_[both.weight]);
    read_float(second + ".weight", {out, in}, &host_[both.weight + wcount]);
    read_float(first + ".bias", {out}, &host_[both.bias]);
    read_float(second + ".bias", {out}, &host_[both.bias + out]);
    return both;
  }

  Layer qkv(const std::string& prefix, int width) {
    Layer l{tensor(prefix + ".qkv.weight", {3 * width, width}), reserve(std::size_t(3) * width), 3 * width, width, 1};
    const char* parts[3] = {".q_bias", ".zero_k_bias", ".v_bias"};
    for (int p = 0; p < 3; ++p) read_float(prefix + parts[p], {width}, &host_[l.bias + std::size_t(p) * width]);
    return l;
  }

 private:
  Offset reserve(std::size_t count) {
    const Offset offset = host_.size();
    host_.resize(offset + round_up(count, k_align_elems));
    return offset;
  }

  Safetensors file_;
  std::vector<float> host_;
};

std::vector<float> pack_layout(const std::filesystem::path& checkpoint, Layout& out, Math math) {
  out.math = math;
  Packer pack(checkpoint);
  out.stem = pack.layer_conv("encoder.block.0", 64, 1, 7);
  int width = 64;
  constexpr int k_strides[5] = {2, 4, 4, 5, 5}, k_dilations[3] = {1, 3, 9};
  for (int b = 0; b < 5; ++b) {
    const std::string block = "encoder.block." + std::to_string(b + 1) + ".block.";
    out.blocks[b].stride = k_strides[b];
    for (int u = 0; u < 3; ++u) {
      const std::string unit = block + std::to_string(u) + ".block.";
      out.blocks[b].units[u] = {pack.tensor(unit + "0.alpha", {1, width, 1}),
                                pack.tensor(unit + "2.alpha", {1, width, 1}),
                                pack.layer_conv(unit + "1", width, width, 7),
                                pack.layer_conv(unit + "3", width, width, 1), k_dilations[u]};
    }
    out.blocks[b].alpha = pack.tensor(block + "3.alpha", {1, width, 1});
    out.blocks[b].down = pack.layer_conv(block + "4", 2 * width, width, 2 * k_strides[b]);
    width *= 2;
  }
  out.alpha = pack.tensor("encoder.block.6.alpha", {1, width, 1});
  out.last = pack.layer_conv("encoder.block.7", width, width, 3);
  out.norm1 = pack.norm("pre_block.norm1", width);
  out.norm3 = pack.norm("pre_block.norm3", width);
  out.qkv = pack.qkv("pre_block.attn", width);
  out.proj = pack.layer_linear("pre_block.proj", channels, width);
  out.attn_proj = pack.layer_linear("pre_block.attn.proj", channels, channels);
  out.norm2 = pack.norm("pre_block.norm2", channels);
  out.norm_mlp = pack.norm("pre_block.mlp.norm", channels);
  out.gate_up = pack.stack("pre_block.mlp.w0", "pre_block.mlp.w1", 2 * channels, channels);
  out.down = pack.layer_linear("pre_block.mlp.w2", channels, 2 * channels);
  out.mean_proj = pack.layer_conv("mean_proj", channels, channels, 1);
  out.latents_mean = pack.tensor("latents_mean", {channels});
  out.latents_std = pack.tensor("latents_std", {channels});
  out.weight_bytes = pack.host().size() * sizeof(float);
  return pack.take();
}

std::vector<float> pack_decoder_layout(const std::filesystem::path& checkpoint, DecoderLayout& out, Math math) {
  out.math = math;
  Packer pack(checkpoint);
  out.dec_in_proj = pack.layer_conv("dec_in_proj", 2048, channels, 1);
  out.conv_pre = pack.layer_conv("decoder.conv_pre", 1024, 2048, 7);

  constexpr int k_up_rates[7] = {5, 5, 2, 2, 2, 2, 2}, k_up_kernels[7] = {9, 9, 4, 4, 4, 4, 4};
  constexpr int k_res_kernels[3] = {3, 7, 11};
  int ch = 1024;
  for (int i = 0; i < 7; ++i) {
    const int next_ch = ch / 2;
    out.stages[i].stride = k_up_rates[i];
    out.stages[i].up = pack.layer_conv("decoder.ups." + std::to_string(i) + ".0", next_ch, ch, k_up_kernels[i], true);
    for (int j = 0; j < 3; ++j) {
      const std::string rb = "decoder.resblocks." + std::to_string(i * 3 + j);
      AmpBlock& blk = out.stages[i].resblocks[j];
      blk.kernel = k_res_kernels[j];
      for (int a = 0; a < 6; ++a) blk.acts[a] = pack.anti_alias_act(rb + ".activations." + std::to_string(a), next_ch);
      for (int m = 0; m < 3; ++m) {
        blk.convs1[m] = pack.layer_conv(rb + ".convs1." + std::to_string(m), next_ch, next_ch, k_res_kernels[j]);
        blk.convs2[m] = pack.layer_conv(rb + ".convs2." + std::to_string(m), next_ch, next_ch, k_res_kernels[j]);
      }
    }
    ch = next_ch;
  }
  out.act_post = pack.anti_alias_act("decoder.activation_post", ch);
  out.conv_post_weight = pack.tensor("decoder.conv_post.weight", {1, ch, 7});
  out.latents_mean = pack.tensor("latents_mean", {channels});
  out.latents_std = pack.tensor("latents_std", {channels});
  out.weight_bytes = pack.host().size() * sizeof(float);
  return pack.take();
}

std::unique_ptr<Pinned> pin_weights(const std::vector<float>& host, std::size_t bytes) {
  auto pinned = try_pin(bytes);
  std::memcpy(pinned->data(), host.data(), bytes);
  return pinned;
}

}

Model::Model(const std::filesystem::path& checkpoint, Math math_mode) {
  const std::vector<float> host = pack_layout(checkpoint, *this, math_mode);
  device_arena_.resize(weight_bytes);
  CUDA_CHECK(cudaMemcpy(device_arena_.at(0), host.data(), weight_bytes, cudaMemcpyHostToDevice));
}

HostModel::HostModel(const std::filesystem::path& checkpoint, Math math_mode) {
  const std::vector<float> host = pack_layout(checkpoint, *this, math_mode);
  pinned = pin_weights(host, weight_bytes);
}

DecoderHostModel::DecoderHostModel(const std::filesystem::path& checkpoint, Math math_mode) {
  const std::vector<float> host = pack_decoder_layout(checkpoint, *this, math_mode);
  pinned = pin_weights(host, weight_bytes);
}

}
