#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "kernels/conv/conv.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <string>
#include <vector>

namespace tela::wan_vae {

inline constexpr int k_channel_align = 8;  // the conv tiles' channel multiple; only the image's 3 or 4 fall short

constexpr int padded_channels(int c) noexcept {
  return (c + k_channel_align - 1) / k_channel_align * k_channel_align;
}

inline constexpr conv::Format k_format = conv::Format::fp16;
inline constexpr conv::Path k_path = conv::Path::base;
inline constexpr std::size_t k_align = 256;

inline constexpr int k_attn_tile = 512;  // queries per pass, so the score matrix stays bounded

inline constexpr conv::Pad k_pad_same{0, 1, 1, 1, 1, conv::Edge::zero};
inline constexpr conv::Pad k_pad_none{0, 0, 0, 0, 0, conv::Edge::zero};
inline constexpr conv::Pad k_pad_down{0, 0, 1, 0, 1, conv::Edge::zero};  // `ZeroPad2d((0, 1, 0, 1))`, far side only

struct Act {  // NHWC with the single frame folded away
  __half* data = nullptr;
  int height = 0, width = 0, channels = 0, stride = 0;  // `stride` exceeds `channels` when padded to eight

  int pixels() const noexcept { return height * width; }
  conv::Shape shape() const noexcept { return {1, 1, height, width, stride}; }
};

struct Conv {
  conv::Weight w{};
};

struct Resnet {
  const __half* norm1 = nullptr;
  const __half* norm2 = nullptr;
  Conv conv1{}, conv2{}, shortcut{};
  bool has_shortcut = false;
};

struct Attention {
  const __half* norm = nullptr;
  Conv to_qkv{}, proj{};
};

struct Pool {
  __half* plane[5] = {};  // ping, pong, norm scratch, stage shortcut, shortcut projection
  void* prep = nullptr;
  __half* qkv = nullptr;
  float* scores = nullptr;
  __half* scores_half = nullptr;
};

void run_conv(const Conv& c, const Act& in, conv::Pad pad, int stride_hw, const __half* residual,
              const Act& out, void* prep, cudaStream_t stream);

void run_resnet(const Resnet& r, const Act& in, const Act& out, __half* norm_buf, __half* proj_buf,
                void* prep, cudaStream_t stream);

void run_attention(const Attention& a, const Act& in, const Act& out, __half* normed, __half* context,
                   const Pool& pool, cudaStream_t stream);

using Tap = void (*)(void* user, const char* name, const __half* data, int height, int width, int channels,
                     int stride);

struct Staging {
  const Safetensors& st;
  Heap& heap;
  cudaStream_t stream = nullptr;
  int temporal_taps = 1;  // 1 once a generation has folded the axis away, 3 while it carries the causal kernel

  Arena device;  // raw weights on their way through `prepare_weight`, grown as the widest needs
  std::vector<float> raw;
  std::vector<__half> packed;

  Staging(const Safetensors& file, Heap& h, cudaStream_t s, int taps)
      : st(file), heap(h), stream(s), temporal_taps(taps) {}

  void ensure_staging(std::size_t bytes);
  void* to_device(const void* host, std::size_t bytes);

  const __half* gamma(const std::string& name, int channels, int rank = 4);

  Conv conv_at(const std::string& name, int out_dim, int in_dim, int taps, bool flat = false);
};

Resnet load_resnet(Staging& s, const std::string& prefix, int in_dim, int out_dim);

struct Budget {
  std::size_t plane = 0;   // halves per activation plane
  std::size_t prep = 0;    // bytes
  std::size_t qkv = 0;     // halves
  std::size_t scores = 0;  // score rows * columns

  void plane_at(int height, int width, int channels);
  void prepare_at(int height, int width, int channels, conv::Pad pad);  // what `prepare` has to write
  void attention_at(int height, int width, int channels);  // also fixes the plane the projections share
  std::size_t total() const;
};

Pool carve(const Budget& b, void* scratch, std::size_t bytes, const char* who);

std::size_t conv_bytes(int out_dim, int in_dim, int taps);
std::size_t norm_bytes(int dim);
std::size_t resnet_bytes(int in_dim, int out_dim);
std::size_t mid_bytes(int dim);

}
