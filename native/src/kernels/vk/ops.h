#pragma once

#include "core/vk.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace tela::vk_ops {

std::uint16_t pack_bf16(float value) noexcept;
float unpack_bf16(std::uint16_t bits) noexcept;
std::uint16_t pack_fp16(float value) noexcept;
float unpack_fp16(std::uint16_t bits) noexcept;

inline vk::BufferBinding whole(const vk::Buffer& buf) noexcept { return {&buf, 0, buf.size_bytes()}; }
inline vk::BufferBinding slice(const vk::BufferBinding& b, std::size_t extra_off, std::size_t bytes) noexcept {
  return {b.buffer, b.offset + extra_off, bytes};
}

struct RopeParams {
  float theta = 10000.0f;
  int head_dim = 0;
  int rotary_dim = 0;
  float scale = 1.0f;
  float yarn_attn_scale = 1.0f;
  float yarn_beta_fast = 32.0f;
  float yarn_beta_slow = 1.0f;
  int orig_max_pos = 0;
  int pos_offset = 0;
};

struct AttnParams {
  int q_len = 0;
  int kv_len = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  float scale = 0.0f;
  bool causal = false;
  int batch_count = 1;
};

struct QkvSplitParams {
  int rows = 0;
  int heads = 0;
  int head_dim = 0;
  int rot_pairs = 0;
  int tile_rows = 0;
  float eps = 1e-5f;
  bool head_interleaved = false;
  bool qk_rmsnorm = false;
  bool apply_rope = false;
  int kv_heads = 0;
  int dst_row_offset = 0;
  int rope_row_offset = 0;
  bool rope_interleaved = false;
};

struct NormSliceParams {
  int rows = 0;
  int cols = 0;
  float eps = 1e-6f;
  int in_row_offset = 0;
  int out_row_offset = 0;
  int shift_off_elems = 0;
  int scale_off_elems = 0;
  int gate_off_elems = 0;
  bool mod_bf16 = false;
};

struct GatedAddSliceParams {
  int rows = 0;
  int cols = 0;
  bool use_tanh = false;
  bool gate_bf16 = false;
  int dst_row_offset = 0;
  int src_row_offset = 0;
  int gate_off_elems = 0;
};

struct AddSliceParams {
  std::size_t count = 0;
  std::size_t a_off_elems = 0;
  std::size_t b_off_elems = 0;
  std::size_t out_off_elems = 0;
  std::size_t a_mod_elems = 0;
  std::size_t b_mod_elems = 0;
};

struct PddBlendParams {
  int rows = 0;
  int head_cols = 0;
  int out_cols = 0;
  int start_head = 0;
  int count = 1;
  const float* weights = nullptr;
};

struct SparkParams {
  bool enabled = false;
  float warmup = 0.2f;
  int min_rows = 12288;
  float topk = 0.2f;
  float tau = 1.0f;
  bool sink_first = true;
};

struct LayerNormParams {
  int rows = 0;
  int cols = 0;
  float eps = 1e-6f;
};

struct Rope3dParams {
  int tokens = 0;
  int heads = 0;
  int head_dim = 0;
  int rot_pairs = 0;
  int row_stride = 0;
  bool split_half = false;
};

struct Conv3dParams {
  int in_c = 0;
  int in_t = 1;
  int in_h = 0;
  int in_w = 0;
  int out_c = 0;
  int kt = 3;
  int kh = 3;
  int kw = 3;
  int pad_hw = 1;
  bool causal = true;
  bool silu = false;
  int stride_t = 1;
  int stride_hw = 1;
  int pad_front = -1;
  int pad_top = -1;
  int pad_bottom = -1;
  int pad_left = -1;
  int pad_right = -1;
  bool add_out = false;
  bool reflect_hw = false;
};

struct PixelShuffleParams {
  int in_c = 0;
  int in_t = 1;
  int in_h = 0;
  int in_w = 0;
  int rt = 1;
  int rh = 2;
  int rw = 2;
  int drop_head = 0;
};

struct Conv1dParams {
  int streams = 2;
  int in_rows = 0;
  int in_c = 0;
  int out_rows = 0;
  int out_c = 0;
  int taps = 1;
  int stride = 1;
  int dil = 1;
  int pad = 0;
  int mode = 0;
  bool add_out = false;
};

struct Conv2dParams {
  int frames = 1;
  int in_c = 0;
  int in_h = 0;
  int in_w = 0;
  int out_c = 0;
  int kh = 3;
  int kw = 3;
  int stride = 1;
  int pad = 1;
  bool silu = false;
  bool relu = false;
  bool add_out = false;
};

struct VaeUnpatchBlendParams {
  int mode = 0;
  int tile_row_off = 0;
  int proj_dim = 0;
  int ratio_t = 1;
  int patch_size = 16;
  int th_lat = 0;
  int tw_lat = 0;
  int py0 = 0;
  int px0 = 0;
  int h = 0;
  int w = 0;
  int oy_prev = 0;
  int oy_next = 0;
  int ox_prev = 0;
  int ox_next = 0;
  int part0 = 0;
  int part1 = 0;
  int f0_base = 0;
  int f1_base = 0;
  int dst_off = 0;
};

struct GroupNormParams {
  int frames = 1;
  int channels = 0;
  int h = 0;
  int w = 0;
  int groups = 1;
  float eps = 1e-6f;
  bool silu = false;
};

class Kernels {
 public:
  explicit Kernels(vk::Context& ctx);
  ~Kernels() noexcept = default;
  Kernels(const Kernels&) = delete;
  Kernels& operator=(const Kernels&) = delete;
  Kernels(Kernels&&) noexcept = default;
  Kernels& operator=(Kernels&&) noexcept = default;

  bool has_coop_mat_fp16() const noexcept { return has_coop_mat_fp16_; }
  bool has_coop_mat_int8() const noexcept { return has_coop_mat_int8_; }

  void record_gemm_bf16(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b,
                        const vk::BufferBinding* bias, vk::BufferBinding c, int m, int n, int k);

  void record_gemm_int8(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b_i8, vk::BufferBinding scale,
                        const vk::BufferBinding* bias, vk::BufferBinding c, int m, int n, int k);

  void record_gemm_int8_coop(vk::Batch& batch, vk::BufferBinding a_i8, vk::BufferBinding b_i8,
                             vk::BufferBinding act_scale, vk::BufferBinding w_scale, const vk::BufferBinding* bias,
                             vk::BufferBinding c, int m, int n, int k);

  void record_gemm_int4(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b_i4, vk::BufferBinding scale,
                        const vk::BufferBinding* bias, vk::BufferBinding c, int m, int n, int k, int group_size);

  void record_gemm_nvfp4(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b_fp4,
                         vk::BufferBinding block_scale, float global_scale, const vk::BufferBinding* bias,
                         vk::BufferBinding c, int m, int n, int k);

  void record_gemm_fp16(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b,
                        const vk::BufferBinding* bias, vk::BufferBinding c, int m, int n, int k,
                        bool allow_coop_mat = true);

  void record_rmsnorm_bf16(vk::Batch& batch, vk::BufferBinding x, const vk::BufferBinding* weight,
                           const vk::BufferBinding* shift, const vk::BufferBinding* scale,
                           const vk::BufferBinding* residual, const vk::BufferBinding* gate, vk::BufferBinding out,
                           int rows, int cols, float eps = 1e-6f);

  void record_rmsnorm_bf16_slice(vk::Batch& batch, vk::BufferBinding x, const vk::BufferBinding* weight,
                                 const vk::BufferBinding* shift, const vk::BufferBinding* scale,
                                 const vk::BufferBinding* residual, const vk::BufferBinding* gate,
                                 vk::BufferBinding out, const NormSliceParams& params);

  void record_layernorm_bf16(vk::Batch& batch, vk::BufferBinding x, const vk::BufferBinding* weight,
                             const vk::BufferBinding* bias, const vk::BufferBinding* shift,
                             const vk::BufferBinding* scale, const vk::BufferBinding* residual,
                             const vk::BufferBinding* gate, vk::BufferBinding out, const LayerNormParams& params);

  void record_layernorm_bf16_slice(vk::Batch& batch, vk::BufferBinding x, const vk::BufferBinding* weight,
                                   const vk::BufferBinding* bias, const vk::BufferBinding* shift,
                                   const vk::BufferBinding* scale, const vk::BufferBinding* residual,
                                   const vk::BufferBinding* gate, vk::BufferBinding out,
                                   const NormSliceParams& params);

  void record_silu_bf16(vk::Batch& batch, vk::BufferBinding x, const vk::BufferBinding* mul, std::size_t count);

  void record_rope_3d_bf16(vk::Batch& batch, vk::BufferBinding x, vk::BufferBinding rope_cs_f32,
                           const Rope3dParams& params);

  void record_hadamard_smooth_bf16(vk::Batch& batch, vk::BufferBinding x_bf16,
                                   const vk::BufferBinding* smooth_bf16, vk::BufferBinding out_f32,
                                   int rows, int cols, int group_size);

  void record_convrot256_bf16(vk::Batch& batch, vk::BufferBinding x_bf16, vk::BufferBinding y_bf16, int rows,
                              int cols);

  void record_gemm_w4a4_bf16(vk::Batch& batch, vk::BufferBinding x_rot_f32, vk::BufferBinding q_w_u8,
                             vk::BufferBinding w_scale_f16, const vk::BufferBinding* lora_t_bf16,
                             const vk::BufferBinding* lora_up_bf16, const vk::BufferBinding* bias_bf16,
                             vk::BufferBinding out_bf16, int m, int n, int k, int group_size, int rank);

  void record_rmsnorm_heads_bf16(vk::Batch& batch, vk::BufferBinding x, vk::BufferBinding weight, int rows,
                                 int head_dim, float eps = 1e-6f);

  void record_embed_bf16(vk::Batch& batch, vk::BufferBinding ids, vk::BufferBinding table, vk::BufferBinding out,
                         int tokens, int hidden, int vocab);

  void record_swiglu_bf16(vk::Batch& batch, vk::BufferBinding gate_up, vk::BufferBinding out, int rows, int cols);

  void record_gelu_tanh_bf16(vk::Batch& batch, vk::BufferBinding x, std::size_t count);

  void record_add_bf16(vk::Batch& batch, vk::BufferBinding dst, vk::BufferBinding src, std::size_t count);

  void record_add_row_bf16(vk::Batch& batch, vk::BufferBinding dst, vk::BufferBinding row_src, int rows, int cols);

  void record_add_slice_bf16(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b, vk::BufferBinding out,
                             const AddSliceParams& params);

  void record_gated_add_bf16(vk::Batch& batch, vk::BufferBinding dst, vk::BufferBinding src, vk::BufferBinding gate_f32,
                             int rows, int cols, bool use_tanh = false);

  void record_gated_add_bf16_slice(vk::Batch& batch, vk::BufferBinding dst, vk::BufferBinding src,
                                   vk::BufferBinding gate, const GatedAddSliceParams& params);

  void record_pdd_blend_bf16(vk::Batch& batch, vk::BufferBinding in, vk::BufferBinding out,
                             const PddBlendParams& params);

  void record_rope_neox_bf16(vk::Batch& batch, vk::BufferBinding q, const vk::BufferBinding* k, int tokens,
                             int q_heads, int kv_heads, const RopeParams& params, int q_row_stride = 0,
                             int k_row_stride = 0);

  void record_attn_bf16(vk::Batch& batch, vk::BufferBinding q, vk::BufferBinding k, vk::BufferBinding v,
                        vk::BufferBinding out, const AttnParams& params);

  void record_qkv_split_bf16(vk::Batch& batch, vk::BufferBinding qkv, const vk::BufferBinding* rope_cs_f32,
                             vk::BufferBinding q, vk::BufferBinding k, vk::BufferBinding v,
                             const QkvSplitParams& params, const vk::BufferBinding* q_norm_w = nullptr,
                             const vk::BufferBinding* k_norm_w = nullptr);

  void record_attn_spark_bf16(vk::Batch& batch, vk::BufferBinding q, vk::BufferBinding k, vk::BufferBinding v,
                              vk::BufferBinding out, const AttnParams& params, const SparkParams& spark);

  void record_sampler_step(vk::Batch& batch, vk::BufferBinding x, const vk::BufferBinding* a,
                           const vk::BufferBinding* b, std::size_t count, float c0, float c1, float c2);

  void record_cfg_combine(vk::Batch& batch, vk::BufferBinding cond, vk::BufferBinding uncond, std::size_t count,
                          float cfg_scale);

  void record_conv2d(vk::Batch& batch, vk::BufferBinding in, vk::BufferBinding weight_bf16,
                     const vk::BufferBinding* bias_bf16, vk::BufferBinding out, const Conv2dParams& p);

  void record_conv3d(vk::Batch& batch, vk::BufferBinding in, vk::BufferBinding weight_bf16,
                     const vk::BufferBinding* bias_bf16, vk::BufferBinding out, const Conv3dParams& p);

  void record_pixel_shuffle(vk::Batch& batch, vk::BufferBinding in, vk::BufferBinding out,
                            const PixelShuffleParams& p);

  void record_conv1d_f32(vk::Batch& batch, vk::BufferBinding in, vk::BufferBinding weight,
                         const vk::BufferBinding* bias, vk::BufferBinding out, const Conv1dParams& p);

  void record_alias_free_snake_f32(vk::Batch& batch, vk::BufferBinding in, vk::BufferBinding up_filter,
                                   vk::BufferBinding down_filter, vk::BufferBinding alpha, vk::BufferBinding inv_beta,
                                   vk::BufferBinding out, int streams, int rows, int cols);

  void record_audio_unnorm_f32(vk::Batch& batch, vk::BufferBinding src_cst, vk::BufferBinding mean,
                               vk::BufferBinding stddev, vk::BufferBinding dst_stc, int streams, int steps,
                               int channels);

  void record_audio_add_f32(vk::Batch& batch, vk::BufferBinding src, vk::BufferBinding dst, std::size_t count);

  void record_audio_scale_f32(vk::Batch& batch, vk::BufferBinding src, vk::BufferBinding dst, std::size_t count,
                              float scale);

  void record_audio_snake1d_f32(vk::Batch& batch, vk::BufferBinding src, vk::BufferBinding alpha,
                                vk::BufferBinding dst, int streams, int rows, int channels);

  void record_audio_norm_f32(vk::Batch& batch, vk::BufferBinding src_stc, vk::BufferBinding mean,
                             vk::BufferBinding stddev, vk::BufferBinding dst_cst, int streams, int steps,
                             int channels);

  void record_groupnorm(vk::Batch& batch, vk::BufferBinding in, const vk::BufferBinding* weight_bf16,
                        const vk::BufferBinding* bias_bf16, vk::BufferBinding out, const GroupNormParams& p);

  void record_patchify(vk::Batch& batch, vk::BufferBinding lat_f32, vk::BufferBinding tok_bf16, int frames,
                       int channels, int h, int w, int patch, bool cfhw = false);

  void record_unpatchify(vk::Batch& batch, vk::BufferBinding tok_bf16, vk::BufferBinding lat_f32, int frames,
                         int channels, int h, int w, int patch, bool cfhw = false);

  void record_upsample2x(vk::Batch& batch, vk::BufferBinding in_f32, vk::BufferBinding out_f32, int frames,
                         int channels, int h, int w);

  void record_latent_to_rgba(vk::Batch& batch, vk::BufferBinding in_f32, vk::BufferBinding out_rgba_u32, int frames,
                             int h, int w, int mode = 0);

  void record_mid_attn_f32(vk::Batch& batch, vk::BufferBinding q, vk::BufferBinding k, vk::BufferBinding v,
                           vk::BufferBinding out, int channels, int hw);

  void record_vae_unpatch_blend(vk::Batch& batch, const vk::BufferBinding* proj_bf16, vk::BufferBinding canvas_f32,
                                vk::BufferBinding wsum_f32, const vk::BufferBinding* prev_ov_f32,
                                const vk::BufferBinding* out_rgba_u32, const VaeUnpatchBlendParams& p);

  void gemm_bf16(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b, const vk::Buffer* bias,
                 vk::Buffer& c, int m, int n, int k);

  void gemm_int8(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b_i8, const vk::Buffer& scale,
                 const vk::Buffer* bias, vk::Buffer& c, int m, int n, int k);

  void gemm_int8_coop(vk::Context& ctx, const vk::Buffer& a_i8, const vk::Buffer& b_i8, const vk::Buffer& act_scale,
                      const vk::Buffer& w_scale, const vk::Buffer* bias, vk::Buffer& c, int m, int n, int k);

  void gemm_int4(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b_i4, const vk::Buffer& scale,
                 const vk::Buffer* bias, vk::Buffer& c, int m, int n, int k, int group_size);

  void gemm_nvfp4(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b_fp4, const vk::Buffer& block_scale,
                  float global_scale, const vk::Buffer* bias, vk::Buffer& c, int m, int n, int k);

  void gemm_fp16(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b, const vk::Buffer* bias,
                 vk::Buffer& c, int m, int n, int k, bool allow_coop_mat = true);

  void rmsnorm_bf16(vk::Context& ctx, const vk::Buffer& x, const vk::Buffer* weight, const vk::Buffer* shift,
                    const vk::Buffer* scale, const vk::Buffer* residual, const vk::Buffer* gate, vk::Buffer& out,
                    int rows, int cols, float eps = 1e-6f);

  void swiglu_bf16(vk::Context& ctx, const vk::Buffer& gate_up, vk::Buffer& out, int rows, int cols);

  void gelu_tanh_bf16(vk::Context& ctx, vk::Buffer& x, std::size_t count);

  void add_bf16(vk::Context& ctx, vk::Buffer& dst, const vk::Buffer& src, std::size_t count);

  void rope_neox_bf16(vk::Context& ctx, vk::Buffer& q, vk::Buffer* k, int tokens, int q_heads, int kv_heads,
                      const RopeParams& params, int q_row_stride = 0, int k_row_stride = 0);

  void attn_bf16(vk::Context& ctx, const vk::Buffer& q, const vk::Buffer& k, const vk::Buffer& v, vk::Buffer& out,
                 const AttnParams& params);

 private:
  vk::BufferBinding dummy_binding() const noexcept { return whole(dummy_); }

  vk::ComputePipeline gemm_bf16_;
  vk::ComputePipeline gemm_bf16_coop_;
  vk::ComputePipeline gemm_int8_;
  vk::ComputePipeline gemm_w8a16_coop_;
  vk::ComputePipeline gemm_int8_coop_;
  vk::ComputePipeline gemm_int4_;
  vk::ComputePipeline gemm_w4a16_coop_;
  vk::ComputePipeline gemm_nvfp4_;
  vk::ComputePipeline gemm_nvfp4_coop_;
  vk::ComputePipeline gemm_fp16_;
  vk::ComputePipeline gemm_fp16_coop_;
  vk::ComputePipeline qkv_split_bf16_;
  vk::ComputePipeline rmsnorm_bf16_;
  vk::ComputePipeline layernorm_bf16_;
  vk::ComputePipeline rmsnorm_heads_bf16_;
  vk::ComputePipeline embed_bf16_;
  vk::ComputePipeline swiglu_bf16_;
  vk::ComputePipeline silu_bf16_;
  vk::ComputePipeline gelu_tanh_bf16_;
  vk::ComputePipeline add_bf16_;
  vk::ComputePipeline add_slice_bf16_;
  vk::ComputePipeline gated_add_bf16_;
  vk::ComputePipeline pdd_blend_bf16_;
  vk::ComputePipeline rope_bf16_;
  vk::ComputePipeline rope_3d_bf16_;
  vk::ComputePipeline hadamard_smooth_bf16_;
  vk::ComputePipeline convrot256_bf16_;
  vk::ComputePipeline gemm_w4a4_bf16_;
  vk::ComputePipeline gemm_w4a4_coop_;
  vk::ComputePipeline attn_bf16_;
  vk::ComputePipeline attn_bf16_coop_;
  vk::ComputePipeline attn_bf16_coop_d128_;
  vk::ComputePipeline attn_bf16_coop_d256_;
  vk::ComputePipeline spark_k_means_;
  vk::ComputePipeline attn_spark_bf16_;
  vk::ComputePipeline attn_spark_coop_d128_;
  vk::ComputePipeline mid_attn_f32_;
  vk::ComputePipeline sampler_f32_;
  vk::ComputePipeline conv2d_bf16_;
  vk::ComputePipeline conv2d_bf16_coop_;
  vk::ComputePipeline conv3d_bf16_;
  vk::ComputePipeline conv3d_bf16_coop_;
  vk::ComputePipeline conv1d_f32_;
  vk::ComputePipeline alias_free_snake_f32_;
  vk::ComputePipeline audio_elt_f32_;
  vk::ComputePipeline pixel_shuffle_f32_;
  vk::ComputePipeline groupnorm_bf16_;
  vk::ComputePipeline patchify_bf16_;
  vk::ComputePipeline latent_to_rgb_u8_;
  vk::ComputePipeline vae_unpatch_blend_;
  vk::Context* ctx_ = nullptr;
  vk::Buffer dummy_;
  vk::Buffer spark_k_means_buf_;
  bool has_coop_mat_fp16_ = false;
  bool has_coop_mat_int8_ = false;
};

}
