#pragma once

#include "core/arena.h"
#include "core/function_ref.h"
#include "core/safetensors.h"
#include "models/seedvr2/latents.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>

namespace tela::models::seedvr2 {

struct VaeConvW {
  const __nv_bfloat16* w = nullptr;
  const float* b = nullptr;
  const __nv_bfloat16* b_bf16 = nullptr;
  int c_out = 0;
  int c_in = 0;
  int kt = 3;
  int kh = 3;
  int kw = 3;
  bool im2col_layout = false;
};

struct VaeNormW {
  const float* weight = nullptr;
  const float* bias = nullptr;
  int channels = 0;
};

struct VaeResnetW {
  VaeNormW norm1;
  VaeConvW conv1;
  VaeNormW norm2;
  VaeConvW conv2;
  VaeConvW shortcut;
  bool has_shortcut = false;
};

struct VaeMidAttnW {
  VaeNormW group_norm;
  VaeConvW to_q;
  VaeConvW to_k;
  VaeConvW to_v;
  VaeConvW to_out;
};

struct VaeMidW {
  VaeResnetW resnet0;
  VaeMidAttnW attn;
  VaeResnetW resnet1;
};

struct VaeDownBlockW {
  VaeResnetW resnets[2];
  VaeConvW downsample;
  bool has_downsample = false;
  bool temporal_down = false;
};

struct VaeUpBlockW {
  VaeResnetW resnets[3];
  VaeConvW upscale_conv;
  VaeConvW conv;
  bool has_upsample = false;
  bool temporal_up = false;
};

struct VaeEncoderW {
  VaeConvW conv_in;
  VaeDownBlockW down[4];
  VaeMidW mid;
  VaeNormW norm_out;
  VaeConvW conv_out;
};

struct VaeDecoderW {
  VaeConvW conv_in;
  VaeMidW mid;
  VaeUpBlockW up[4];
  VaeNormW norm_out;
  VaeConvW conv_out;
};

struct EncodeStreamConfig {
  int frame_count_hint = 0;
  int height = 0;
  int width = 0;
  int tile_px = 0;
  int tile_overlap_px = 64;
  std::size_t vram_budget_bytes = 0;
  std::size_t latent_ram_budget_bytes = 0;
  std::filesystem::path spill_dir;
};

struct DecodeStreamConfig {
  int t_lat = 0;
  int h_lat = 0;
  int w_lat = 0;
  int t_out = 0;
  int target_h = 0;
  int target_w = 0;
  int tile_px = 0;
  int tile_overlap_px = 64;
  std::size_t vram_budget_bytes = 0;
  std::size_t host_headroom_bytes = 0;
  bool is_streamed_sink = true;
};

struct DecodedFrameView {
  const float* rgb = nullptr;
  int width = 0;
  int height = 0;
  int row_stride_pixels = 0;
  bool is_device = false;
};

class SeedVr2Vae {
 public:
  SeedVr2Vae() noexcept = default;
  ~SeedVr2Vae() noexcept;
  SeedVr2Vae(const SeedVr2Vae&) = delete;
  SeedVr2Vae& operator=(const SeedVr2Vae&) = delete;

  void set_device(int device) noexcept { device_ = device; }
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept { cancel_flag_ = flag; }

  void load_encoder(const Safetensors& st, cudaStream_t stream);
  void load_decoder(const Safetensors& st, cudaStream_t stream);
  void release_encoder() noexcept;
  void release_decoder() noexcept;
  void release_scratch() noexcept;
  void release_vram() noexcept;

  bool has_encoder() const noexcept { return has_enc_; }
  bool has_decoder() const noexcept { return has_dec_; }
  std::size_t encoder_weight_bytes() const noexcept { return enc_arena_.capacity(); }
  std::size_t decoder_weight_bytes() const noexcept { return dec_arena_.capacity(); }
  std::size_t scratch_bytes() const noexcept { return scratch_.capacity() + cache_arena_.capacity(); }

  int encode(const EncodeStreamConfig& config,
             FunctionRef<int(int max_frames, std::uint8_t* dst_rgb)> read_batch,
             FunctionRef<void()> reset_source, LatentStore& out_latents, cudaStream_t stream,
             bool* used_tiling = nullptr);

  void decode(const DecodeStreamConfig& config,
              FunctionRef<void(int lat_start, int lat_count, float* dst_cthw)> read_latents,
              FunctionRef<void(int frame_idx, const DecodedFrameView&)> on_frame, cudaStream_t stream,
              bool* used_tiling = nullptr);

 private:
  void ensure_scratch(std::size_t bytes);
  int encode_tile_stream(int src_h, int src_w, int y0, int x0, int tile_h, int tile_w, int slice_latents,
                         bool is_still, const std::uint8_t* prefix_u8, int prefix_count,
                         FunctionRef<int(int max_frames, std::uint8_t* dst_rgb)> read_batch,
                         FunctionRef<void(int lat_start, int lat_count, const float* slice_cthw)> on_slice,
                         cudaStream_t stream);
  void decode_tile_slices(int t_lat, int th_lat, int tw_lat, int out_h, int out_w, int slice_latents, bool emit_device,
                          FunctionRef<void(int l_start, int l_count, float* dst_cthw)> read_tile_latents,
                          FunctionRef<void(int f_start, int f_count, const float* slice_ptr)> on_slice,
                          cudaStream_t stream);

  int device_ = 0;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  Arena enc_arena_;
  Arena dec_arena_;
  Arena scratch_;
  Arena cache_arena_;
  VaeEncoderW enc_{};
  VaeDecoderW dec_{};
  bool has_enc_ = false;
  bool has_dec_ = false;
};

}
