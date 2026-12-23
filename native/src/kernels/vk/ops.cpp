#include "kernels/vk/ops.h"

#include "core/dtype.h"
#include "vk_add_bf16_spv.h"
#include "vk_add_slice_bf16_spv.h"
#include "vk_alias_free_snake_f32_spv.h"
#include "vk_attn_bf16_spv.h"
#include "vk_attn_spark_bf16_spv.h"
#include "vk_spark_k_means_spv.h"
#include "vk_mid_attn_f32_spv.h"
#include "vk_qkv_split_bf16_spv.h"
#include "vk_audio_elt_f32_spv.h"
#include "vk_conv1d_f32_spv.h"
#include "vk_conv2d_bf16_spv.h"
#include "vk_conv3d_bf16_spv.h"
#include "vk_convrot256_bf16_spv.h"
#include "vk_embed_bf16_spv.h"
#include "vk_gated_add_bf16_spv.h"
#include "vk_gelu_tanh_bf16_spv.h"
#include "vk_gemm_bf16_spv.h"
#include "vk_gemm_fp16_spv.h"
#include "vk_gemm_int4_spv.h"
#include "vk_gemm_int8_spv.h"
#include "vk_gemm_nvfp4_spv.h"
#include "vk_gemm_w4a4_bf16_spv.h"
#include "vk_groupnorm_bf16_spv.h"
#include "vk_hadamard_smooth_bf16_spv.h"
#include "vk_latent_to_rgb_u8_spv.h"
#include "vk_layernorm_bf16_spv.h"
#include "vk_patchify_bf16_spv.h"
#include "vk_pdd_blend_bf16_spv.h"
#include "vk_pixel_shuffle_f32_spv.h"
#include "vk_rmsnorm_bf16_spv.h"
#include "vk_rmsnorm_heads_bf16_spv.h"
#include "vk_rope_3d_bf16_spv.h"
#include "vk_rope_bf16_spv.h"
#include "vk_sampler_f32_spv.h"
#include "vk_silu_bf16_spv.h"
#include "vk_swiglu_bf16_spv.h"
#include "vk_vae_unpatch_blend_spv.h"

#ifdef TELA_VK_HAVE_COOP_MAT
#include "vk_attn_bf16_coop_d128_spv.h"
#include "vk_attn_bf16_coop_d256_spv.h"
#include "vk_attn_bf16_coop_spv.h"
#include "vk_attn_spark_coop_d128_spv.h"
#include "vk_conv2d_bf16_coop_spv.h"
#include "vk_conv3d_bf16_coop_spv.h"
#include "vk_gemm_bf16_coop_spv.h"
#include "vk_gemm_fp16_coop_spv.h"
#include "vk_gemm_nvfp4_coop_spv.h"
#include "vk_gemm_w4a16_coop_spv.h"
#include "vk_gemm_w4a4_coop_spv.h"
#include "vk_gemm_w8a16_coop_spv.h"
#endif
#ifdef TELA_VK_HAVE_COOP_MAT_INT8
#include "vk_gemm_int8_coop_spv.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace tela::vk_ops {
namespace {

constexpr std::uint32_t k_max_batch_sets = 1024;

constexpr std::uint32_t div_up_u32(std::uint32_t n, std::uint32_t d) noexcept {
  return n == 0 ? 0u : (n - 1u) / d + 1u;
}

constexpr std::uint32_t clamped_grid_1d(std::size_t n, std::uint32_t local) noexcept {
  if (n == 0) return 0u;
  const std::size_t groups = (n - 1u) / local + 1u;
  return static_cast<std::uint32_t>(std::min<std::size_t>(groups, 65535u));
}

struct AddPush {
  std::uint32_t count;
  std::uint32_t src_word_mod;
};

std::size_t binding_bytes(const vk::BufferBinding& b) noexcept {
  if (!b.buffer || !b.buffer->valid()) return 0;
  if (b.range == VK_WHOLE_SIZE) return b.offset <= b.buffer->size_bytes() ? (b.buffer->size_bytes() - b.offset) : 0;
  return b.range;
}

void require_bytes(const vk::BufferBinding& buf, std::size_t need, const char* op, const char* name) {
  if (!buf.buffer || !buf.buffer->valid() || binding_bytes(buf) < need) {
    throw std::invalid_argument(std::string(op) + ": buffer " + name + " too small");
  }
}

struct GemmPush {
  std::uint32_t m;
  std::uint32_t n;
  std::uint32_t k;
  std::uint32_t has_bias;
};

struct GemmInt4Push {
  std::uint32_t m;
  std::uint32_t n;
  std::uint32_t k;
  std::uint32_t group_size;
  std::uint32_t has_bias;
};

struct GemmNvfp4Push {
  std::uint32_t m;
  std::uint32_t n;
  std::uint32_t k;
  float global_scale;
  std::uint32_t has_bias;
};

struct RmsNormPush {
  std::uint32_t rows;
  std::uint32_t cols;
  float eps;
  std::uint32_t flags;
  std::uint32_t in_row_offset;
  std::uint32_t out_row_offset;
  std::uint32_t shift_off_elems;
  std::uint32_t scale_off_elems;
  std::uint32_t gate_off_elems;
};

struct SiluPush {
  std::uint32_t count;
  std::uint32_t mode;
};

struct Rope3dPush {
  std::uint32_t tokens;
  std::uint32_t heads;
  std::uint32_t head_dim;
  std::uint32_t rot_pairs;
  std::uint32_t row_stride_words;
  std::uint32_t pair_mode;
};

struct HadamardPush {
  std::uint32_t rows;
  std::uint32_t cols;
  std::uint32_t group_size;
  std::uint32_t has_smooth;
};

struct GemmW4a4Push {
  std::uint32_t m;
  std::uint32_t n;
  std::uint32_t k;
  std::uint32_t group_size;
  std::uint32_t rank;
  std::uint32_t has_bias;
};

struct RmsNormHeadsPush {
  std::uint32_t rows;
  std::uint32_t head_dim;
  float eps;
};

struct EmbedPush {
  std::uint32_t tokens;
  std::uint32_t hidden;
  std::uint32_t vocab;
};

struct SwiGLUPush {
  std::uint32_t rows;
  std::uint32_t cols;
};

struct CountPush {
  std::uint32_t count;
};

struct GatedAddPush {
  std::uint32_t rows;
  std::uint32_t cols;
  std::uint32_t flags;
  std::uint32_t dst_row_offset;
  std::uint32_t src_row_offset;
  std::uint32_t gate_off_elems;
};

struct AddSlicePush {
  std::uint32_t count_words;
  std::uint32_t a_off_words;
  std::uint32_t b_off_words;
  std::uint32_t out_off_words;
  std::uint32_t a_mod_words;
  std::uint32_t b_mod_words;
};

struct PddBlendPush {
  std::uint32_t rows;
  std::uint32_t head_words;
  std::uint32_t out_words_per_row;
  std::uint32_t start_head;
  std::uint32_t count;
  std::uint32_t total_heads;
  float weights[24];
};

struct RopePush {
  std::uint32_t tokens;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  std::uint32_t rotary_dim;
  std::uint32_t q_row_stride_words;
  std::uint32_t k_row_stride_words;
  std::int32_t pos_offset;
  float neg_2_log_theta_over_d;
  float inv_scale;
  float yarn_low;
  float yarn_inv_span;
  float attn_scale;
};

struct SamplerPush {
  std::uint32_t count;
  std::uint32_t mode;
  float c0;
  float c1;
  float c2;
};

struct Conv2dPush {
  std::uint32_t frames;
  std::uint32_t in_c;
  std::uint32_t in_h;
  std::uint32_t in_w;
  std::uint32_t out_c;
  std::uint32_t out_h;
  std::uint32_t out_w;
  std::uint32_t kh;
  std::uint32_t kw;
  std::uint32_t stride;
  std::uint32_t pad;
  std::uint32_t flags;
};

struct Conv3dPush {
  std::uint32_t in_c;
  std::uint32_t in_t;
  std::uint32_t in_h;
  std::uint32_t in_w;
  std::uint32_t out_c;
  std::uint32_t out_t;
  std::uint32_t out_h;
  std::uint32_t out_w;
  std::uint32_t kt;
  std::uint32_t kh;
  std::uint32_t kw;
  std::uint32_t pad_hw;
  std::uint32_t causal;
  std::uint32_t flags;
  std::uint32_t stride_t;
  std::uint32_t stride_hw;
  std::uint32_t pad_front;
  std::uint32_t pad_top;
  std::uint32_t pad_left;
};

struct PixelShufflePush {
  std::uint32_t in_c;
  std::uint32_t in_t;
  std::uint32_t in_h;
  std::uint32_t in_w;
  std::uint32_t rt;
  std::uint32_t rh;
  std::uint32_t rw;
  std::uint32_t drop_head;
};

struct GroupNormPush {
  std::uint32_t frames;
  std::uint32_t channels;
  std::uint32_t hw;
  std::uint32_t groups;
  float eps;
  std::uint32_t flags;
};

struct PatchPush {
  std::uint32_t frames;
  std::uint32_t channels;
  std::uint32_t h;
  std::uint32_t w;
  std::uint32_t patch;
  std::uint32_t mode;
};

struct RgbPush {
  std::uint32_t frames;
  std::uint32_t h;
  std::uint32_t w;
  std::uint32_t mode;
};

struct MidAttnPush {
  std::uint32_t channels;
  std::uint32_t hw;
  float scale;
};

struct VaeUnpatchBlendPush {
  std::uint32_t mode;
  std::uint32_t tile_row_off;
  std::uint32_t proj_dim;
  std::uint32_t ratio_t;
  std::uint32_t patch_size;
  std::uint32_t th_lat;
  std::uint32_t tw_lat;
  std::uint32_t py0;
  std::uint32_t px0;
  std::uint32_t H;
  std::uint32_t W;
  std::uint32_t oy_prev;
  std::uint32_t oy_next;
  std::uint32_t ox_prev;
  std::uint32_t ox_next;
  std::uint32_t part0;
  std::uint32_t part1;
  std::uint32_t f0_base;
  std::uint32_t f1_base;
  std::uint32_t dst_off;
};

struct AttnPush {
  std::uint32_t q_len;
  std::uint32_t kv_len;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  float scale;
  std::uint32_t causal;
};

struct QkvSplitPush {
  std::uint32_t rows;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  std::uint32_t rot_pairs;
  std::uint32_t tile_rows;
  std::uint32_t dst_row_offset;
  std::uint32_t rope_row_offset;
  float eps;
  std::uint32_t flags;
};

struct SparkKMeansPush {
  std::uint32_t kv_len;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  std::uint32_t num_tiles;
};

struct AttnSparkPush {
  std::uint32_t q_len;
  std::uint32_t kv_len;
  std::uint32_t q_heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  float scale;
  float inv_tau;
  std::uint32_t causal;
  std::uint32_t topk_tiles;
  std::uint32_t sink_first;
};

struct ConvrotPush {
  std::int32_t rows;
  std::int32_t cols;
};

struct Conv1dPush {
  std::int32_t streams;
  std::int32_t in_rows;
  std::int32_t in_c;
  std::int32_t out_rows;
  std::int32_t out_c;
  std::int32_t taps;
  std::int32_t stride;
  std::int32_t dil;
  std::int32_t pad;
  std::int32_t mode;
  std::int32_t add_out;
  std::int32_t has_bias;
};

struct SnakePush {
  std::int32_t streams;
  std::int32_t rows;
  std::int32_t cols;
};

struct AudioEltPush {
  std::int32_t count;
  std::int32_t streams;
  std::int32_t steps;
  std::int32_t channels;
  float scale;
  std::int32_t mode;
};

}

std::uint16_t pack_bf16(float value) noexcept { return host_dtype::float_to_bf16(value).bits; }
float unpack_bf16(std::uint16_t bits) noexcept { return host_dtype::bf16_to_float(BF16(bits)); }
std::uint16_t pack_fp16(float value) noexcept { return host_dtype::float_to_fp16(value).bits; }
float unpack_fp16(std::uint16_t bits) noexcept { return host_dtype::fp16_to_float(FP16(bits)); }

Kernels::Kernels(vk::Context& ctx)
    : gemm_bf16_(ctx, vk_shaders::k_gemm_bf16_spv, 4, sizeof(GemmPush), "main", k_max_batch_sets),
      gemm_int8_(ctx, vk_shaders::k_gemm_int8_spv, 5, sizeof(GemmPush), "main", k_max_batch_sets),
      gemm_int4_(ctx, vk_shaders::k_gemm_int4_spv, 5, sizeof(GemmInt4Push), "main", k_max_batch_sets),
      gemm_nvfp4_(ctx, vk_shaders::k_gemm_nvfp4_spv, 5, sizeof(GemmNvfp4Push), "main", k_max_batch_sets),
      gemm_fp16_(ctx, vk_shaders::k_gemm_fp16_spv, 4, sizeof(GemmPush), "main", k_max_batch_sets),
      qkv_split_bf16_(ctx, vk_shaders::k_qkv_split_bf16_spv, 7, sizeof(QkvSplitPush), "main", k_max_batch_sets),
      rmsnorm_bf16_(ctx, vk_shaders::k_rmsnorm_bf16_spv, 7, sizeof(RmsNormPush), "main", k_max_batch_sets),
      layernorm_bf16_(ctx, vk_shaders::k_layernorm_bf16_spv, 8, sizeof(RmsNormPush), "main", k_max_batch_sets),
      rmsnorm_heads_bf16_(ctx, vk_shaders::k_rmsnorm_heads_bf16_spv, 2, sizeof(RmsNormHeadsPush), "main",
                          k_max_batch_sets),
      embed_bf16_(ctx, vk_shaders::k_embed_bf16_spv, 3, sizeof(EmbedPush), "main", k_max_batch_sets),
      swiglu_bf16_(ctx, vk_shaders::k_swiglu_bf16_spv, 2, sizeof(SwiGLUPush), "main", k_max_batch_sets),
      silu_bf16_(ctx, vk_shaders::k_silu_bf16_spv, 2, sizeof(SiluPush), "main", k_max_batch_sets),
      gelu_tanh_bf16_(ctx, vk_shaders::k_gelu_tanh_bf16_spv, 1, sizeof(CountPush), "main", k_max_batch_sets),
      add_bf16_(ctx, vk_shaders::k_add_bf16_spv, 2, sizeof(AddPush), "main", k_max_batch_sets),
      add_slice_bf16_(ctx, vk_shaders::k_add_slice_bf16_spv, 3, sizeof(AddSlicePush), "main", k_max_batch_sets),
      gated_add_bf16_(ctx, vk_shaders::k_gated_add_bf16_spv, 3, sizeof(GatedAddPush), "main", k_max_batch_sets),
      pdd_blend_bf16_(ctx, vk_shaders::k_pdd_blend_bf16_spv, 2, sizeof(PddBlendPush), "main", k_max_batch_sets),
      rope_bf16_(ctx, vk_shaders::k_rope_bf16_spv, 2, sizeof(RopePush), "main", k_max_batch_sets),
      rope_3d_bf16_(ctx, vk_shaders::k_rope_3d_bf16_spv, 2, sizeof(Rope3dPush), "main", k_max_batch_sets),
      hadamard_smooth_bf16_(ctx, vk_shaders::k_hadamard_smooth_bf16_spv, 3, sizeof(HadamardPush), "main",
                            k_max_batch_sets),
      convrot256_bf16_(ctx, vk_shaders::k_convrot256_bf16_spv, 2, sizeof(ConvrotPush), "main", k_max_batch_sets),
      gemm_w4a4_bf16_(ctx, vk_shaders::k_gemm_w4a4_bf16_spv, 7, sizeof(GemmW4a4Push), "main", k_max_batch_sets),
      attn_bf16_(ctx, vk_shaders::k_attn_bf16_spv, 4, sizeof(AttnPush), "main", k_max_batch_sets),
      spark_k_means_(ctx, vk_shaders::k_spark_k_means_spv, 2, sizeof(SparkKMeansPush), "main", k_max_batch_sets),
      attn_spark_bf16_(ctx, vk_shaders::k_attn_spark_bf16_spv, 5, sizeof(AttnSparkPush), "main", k_max_batch_sets),
      mid_attn_f32_(ctx, vk_shaders::k_mid_attn_f32_spv, 4, sizeof(MidAttnPush), "main", k_max_batch_sets),
      sampler_f32_(ctx, vk_shaders::k_sampler_f32_spv, 3, sizeof(SamplerPush), "main", k_max_batch_sets),
      conv2d_bf16_(ctx, vk_shaders::k_conv2d_bf16_spv, 4, sizeof(Conv2dPush), "main", k_max_batch_sets),
      conv3d_bf16_(ctx, vk_shaders::k_conv3d_bf16_spv, 4, sizeof(Conv3dPush), "main", k_max_batch_sets),
      conv1d_f32_(ctx, vk_shaders::k_conv1d_f32_spv, 4, sizeof(Conv1dPush), "main", k_max_batch_sets),
      alias_free_snake_f32_(ctx, vk_shaders::k_alias_free_snake_f32_spv, 6, sizeof(SnakePush), "main",
                            k_max_batch_sets),
      audio_elt_f32_(ctx, vk_shaders::k_audio_elt_f32_spv, 4, sizeof(AudioEltPush), "main", k_max_batch_sets),
      pixel_shuffle_f32_(ctx, vk_shaders::k_pixel_shuffle_f32_spv, 2, sizeof(PixelShufflePush), "main",
                         k_max_batch_sets),
      groupnorm_bf16_(ctx, vk_shaders::k_groupnorm_bf16_spv, 4, sizeof(GroupNormPush), "main", k_max_batch_sets),
      patchify_bf16_(ctx, vk_shaders::k_patchify_bf16_spv, 4, sizeof(PatchPush), "main", k_max_batch_sets),
      latent_to_rgb_u8_(ctx, vk_shaders::k_latent_to_rgb_u8_spv, 2, sizeof(RgbPush), "main", k_max_batch_sets),
      vae_unpatch_blend_(ctx, vk_shaders::k_vae_unpatch_blend_spv, 5, sizeof(VaeUnpatchBlendPush), "main",
                         k_max_batch_sets),
      ctx_(&ctx),
      dummy_(ctx, 16, vk::MemoryUsage::device_local) {
  dummy_.fill_zero(ctx);
#ifdef TELA_VK_HAVE_COOP_MAT
  if (ctx.info().coop_mat_enabled && ctx.info().has_coop_mat_fp16 && ctx.info().fp16_enabled) {
    gemm_fp16_coop_ =
        vk::ComputePipeline(ctx, vk_shaders::k_gemm_fp16_coop_spv, 4, sizeof(GemmPush), "main", k_max_batch_sets);
    gemm_bf16_coop_ =
        vk::ComputePipeline(ctx, vk_shaders::k_gemm_bf16_coop_spv, 4, sizeof(GemmPush), "main", k_max_batch_sets);
    gemm_w8a16_coop_ =
        vk::ComputePipeline(ctx, vk_shaders::k_gemm_w8a16_coop_spv, 5, sizeof(GemmPush), "main", k_max_batch_sets);
    gemm_w4a16_coop_ =
        vk::ComputePipeline(ctx, vk_shaders::k_gemm_w4a16_coop_spv, 5, sizeof(GemmInt4Push), "main", k_max_batch_sets);
    gemm_nvfp4_coop_ =
        vk::ComputePipeline(ctx, vk_shaders::k_gemm_nvfp4_coop_spv, 5, sizeof(GemmNvfp4Push), "main", k_max_batch_sets);
    gemm_w4a4_coop_ =
        vk::ComputePipeline(ctx, vk_shaders::k_gemm_w4a4_coop_spv, 7, sizeof(GemmW4a4Push), "main", k_max_batch_sets);
    if (ctx.info().max_shared_mem_bytes >= 40960u) {
      attn_bf16_coop_ =
          vk::ComputePipeline(ctx, vk_shaders::k_attn_bf16_coop_spv, 4, sizeof(AttnPush), "main", k_max_batch_sets);
    }
    if (ctx.info().max_shared_mem_bytes >= 46080u) {
      attn_bf16_coop_d256_ =
          vk::ComputePipeline(ctx, vk_shaders::k_attn_bf16_coop_d256_spv, 4, sizeof(AttnPush), "main", k_max_batch_sets);
    }
    if (ctx.info().max_shared_mem_bytes >= 57344u) {
      attn_bf16_coop_d128_ =
          vk::ComputePipeline(ctx, vk_shaders::k_attn_bf16_coop_d128_spv, 4, sizeof(AttnPush), "main", k_max_batch_sets);
    }
    if (ctx.info().max_shared_mem_bytes >= 65536u) {
      attn_spark_coop_d128_ = vk::ComputePipeline(ctx, vk_shaders::k_attn_spark_coop_d128_spv, 5, sizeof(AttnSparkPush),
                                                  "main", k_max_batch_sets);
    }
    conv2d_bf16_coop_ =
        vk::ComputePipeline(ctx, vk_shaders::k_conv2d_bf16_coop_spv, 4, sizeof(Conv2dPush), "main", k_max_batch_sets);
    conv3d_bf16_coop_ =
        vk::ComputePipeline(ctx, vk_shaders::k_conv3d_bf16_coop_spv, 4, sizeof(Conv3dPush), "main", k_max_batch_sets);
    has_coop_mat_fp16_ = gemm_fp16_coop_.valid();
  }
#endif
#ifdef TELA_VK_HAVE_COOP_MAT_INT8
  if (ctx.info().coop_mat_enabled && ctx.info().has_coop_mat_int8 && ctx.info().has_int8 &&
      ctx.info().has_storage_8bit) {
    gemm_int8_coop_ =
        vk::ComputePipeline(ctx, vk_shaders::k_gemm_int8_coop_spv, 6, sizeof(GemmPush), "main", k_max_batch_sets);
    has_coop_mat_int8_ = gemm_int8_coop_.valid();
  }
#endif
}

void Kernels::record_gemm_bf16(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b,
                               const vk::BufferBinding* bias, vk::BufferBinding c, int m, int n, int k) {
  if (m < 0 || n < 0 || k < 0) throw std::invalid_argument("vk_ops::gemm_bf16: negative dimension");
  if (m == 0 || n == 0 || k == 0) return;
  if ((n % 2) != 0) throw std::invalid_argument("vk_ops::gemm_bf16: n must be even for packed BF16 output");

  require_bytes(a, std::size_t(m) * std::size_t(k) * sizeof(std::uint16_t), "gemm_bf16", "a");
  require_bytes(b, std::size_t(n) * std::size_t(k) * sizeof(std::uint16_t), "gemm_bf16", "b");
  require_bytes(c, std::size_t(m) * std::size_t(n) * sizeof(std::uint16_t), "gemm_bf16", "c");
  if (bias) require_bytes(*bias, std::size_t(n) * sizeof(std::uint16_t), "gemm_bf16", "bias");

  const GemmPush pc{std::uint32_t(m), std::uint32_t(n), std::uint32_t(k), bias ? 1u : 0u};
  const std::array<vk::BufferBinding, 4> bindings = {{a, b, bias ? *bias : dummy_binding(), c}};
  if (gemm_bf16_coop_.valid() && m >= 16 && n >= 16 && k >= 16) {
    batch.track(&gemm_bf16_coop_);
    gemm_bf16_coop_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(n), 128u),
                                    div_up_u32(std::uint32_t(m), 128u), 1u, &pc, sizeof(pc));
  } else {
    batch.track(&gemm_bf16_);
    gemm_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(n), 64u),
                               div_up_u32(std::uint32_t(m), 64u), 1u, &pc, sizeof(pc));
  }
}

void Kernels::record_gemm_int8(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b_i8, vk::BufferBinding scale,
                               const vk::BufferBinding* bias, vk::BufferBinding c, int m, int n, int k) {
  if (m < 0 || n < 0 || k < 0) throw std::invalid_argument("vk_ops::gemm_int8: negative dimension");
  if (m == 0 || n == 0 || k == 0) return;
  if ((n % 2) != 0) throw std::invalid_argument("vk_ops::gemm_int8: n must be even for packed BF16 output");

  require_bytes(a, std::size_t(m) * std::size_t(k) * sizeof(std::uint16_t), "gemm_int8", "a");
  require_bytes(b_i8, std::size_t(n) * std::size_t(k), "gemm_int8", "b_i8");
  require_bytes(scale, std::size_t(n) * sizeof(float), "gemm_int8", "scale");
  require_bytes(c, std::size_t(m) * std::size_t(n) * sizeof(std::uint16_t), "gemm_int8", "c");
  if (bias) require_bytes(*bias, std::size_t(n) * sizeof(std::uint16_t), "gemm_int8", "bias");

  const GemmPush pc{std::uint32_t(m), std::uint32_t(n), std::uint32_t(k), bias ? 1u : 0u};
  const std::array<vk::BufferBinding, 5> bindings = {{a, b_i8, scale, bias ? *bias : dummy_binding(), c}};
  if (gemm_w8a16_coop_.valid() && m >= 16 && n >= 16 && k >= 16) {
    batch.track(&gemm_w8a16_coop_);
    gemm_w8a16_coop_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(n), 128u),
                                     div_up_u32(std::uint32_t(m), 128u), 1u, &pc, sizeof(pc));
  } else {
    batch.track(&gemm_int8_);
    gemm_int8_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(n), 64u),
                               div_up_u32(std::uint32_t(m), 64u), 1u, &pc, sizeof(pc));
  }
}

void Kernels::record_gemm_int8_coop(vk::Batch& batch, vk::BufferBinding a_i8, vk::BufferBinding b_i8,
                                    vk::BufferBinding act_scale, vk::BufferBinding w_scale,
                                    const vk::BufferBinding* bias, vk::BufferBinding c, int m, int n, int k) {
  if (!has_coop_mat_int8_) {
    throw std::runtime_error("vk_ops::gemm_int8_coop: cooperative matrix INT8 not supported on this device");
  }
  if (m <= 0 || n <= 0 || k <= 0 || (n % 2) != 0) {
    throw std::invalid_argument("vk_ops::gemm_int8_coop: m, n, k must be positive and n even");
  }
  require_bytes(a_i8, std::size_t(m) * std::size_t(k), "gemm_int8_coop", "a_i8");
  require_bytes(b_i8, std::size_t(n) * std::size_t(k), "gemm_int8_coop", "b_i8");
  require_bytes(act_scale, std::size_t(m) * sizeof(float), "gemm_int8_coop", "act_scale");
  require_bytes(w_scale, std::size_t(n) * sizeof(float), "gemm_int8_coop", "w_scale");
  require_bytes(c, std::size_t(m) * std::size_t(n) * sizeof(std::uint16_t), "gemm_int8_coop", "c");
  if (bias) require_bytes(*bias, std::size_t(n) * sizeof(std::uint16_t), "gemm_int8_coop", "bias");

  const GemmPush pc{std::uint32_t(m), std::uint32_t(n), std::uint32_t(k), bias ? 1u : 0u};
  const std::array<vk::BufferBinding, 6> bindings = {{a_i8, b_i8, act_scale, w_scale, bias ? *bias : dummy_binding(), c}};
  batch.track(&gemm_int8_coop_);
  gemm_int8_coop_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(n), 128u),
                                  div_up_u32(std::uint32_t(m), 128u), 1u, &pc, sizeof(pc));
}

void Kernels::record_gemm_int4(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b_i4, vk::BufferBinding scale,
                               const vk::BufferBinding* bias, vk::BufferBinding c, int m, int n, int k,
                               int group_size) {
  if (m < 0 || n < 0 || k < 0 || group_size <= 0) {
    throw std::invalid_argument("vk_ops::gemm_int4: invalid dimension or group_size");
  }
  if (m == 0 || n == 0 || k == 0) return;
  if ((n % 2) != 0) throw std::invalid_argument("vk_ops::gemm_int4: n must be even for packed BF16 output");

  const std::size_t groups_per_row = div_up_u32(std::uint32_t(k), std::uint32_t(group_size));
  const std::size_t row_words = div_up_u32(std::uint32_t(k), 8u);
  const std::size_t b_need = std::size_t(n) * row_words * sizeof(std::uint32_t);
  require_bytes(a, std::size_t(m) * std::size_t(k) * sizeof(std::uint16_t), "gemm_int4", "a");
  require_bytes(b_i4, b_need, "gemm_int4", "b_i4");
  require_bytes(scale, std::size_t(n) * groups_per_row * sizeof(float), "gemm_int4", "scale");
  require_bytes(c, std::size_t(m) * std::size_t(n) * sizeof(std::uint16_t), "gemm_int4", "c");
  if (bias) require_bytes(*bias, std::size_t(n) * sizeof(std::uint16_t), "gemm_int4", "bias");

  const GemmInt4Push pc{std::uint32_t(m), std::uint32_t(n), std::uint32_t(k), std::uint32_t(group_size),
                        bias ? 1u : 0u};
  const std::array<vk::BufferBinding, 5> bindings = {{a, b_i4, scale, bias ? *bias : dummy_binding(), c}};
  if (gemm_w4a16_coop_.valid() && m >= 16 && n >= 16 && k >= 16 && (k % 8) == 0 && (group_size % 8) == 0) {
    batch.track(&gemm_w4a16_coop_);
    gemm_w4a16_coop_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(n), 128u),
                                     div_up_u32(std::uint32_t(m), 128u), 1u, &pc, sizeof(pc));
  } else {
    batch.track(&gemm_int4_);
    gemm_int4_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(n), 64u),
                               div_up_u32(std::uint32_t(m), 64u), 1u, &pc, sizeof(pc));
  }
}

void Kernels::record_gemm_nvfp4(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b_fp4,
                                vk::BufferBinding block_scale, float global_scale, const vk::BufferBinding* bias,
                                vk::BufferBinding c, int m, int n, int k) {
  if (m < 0 || n < 0 || k < 0) throw std::invalid_argument("vk_ops::gemm_nvfp4: negative dimension");
  if (m == 0 || n == 0 || k == 0) return;
  if ((n % 2) != 0) throw std::invalid_argument("vk_ops::gemm_nvfp4: n must be even for packed BF16 output");

  const std::size_t blocks_per_row = div_up_u32(std::uint32_t(k), 16u);
  const std::size_t row_words = div_up_u32(std::uint32_t(k), 8u);
  const std::size_t b_need = std::size_t(n) * row_words * sizeof(std::uint32_t);
  const std::size_t bs_need =
      div_up_u32(std::uint32_t(std::size_t(n) * blocks_per_row), 4u) * sizeof(std::uint32_t);
  require_bytes(a, std::size_t(m) * std::size_t(k) * sizeof(std::uint16_t), "gemm_nvfp4", "a");
  require_bytes(b_fp4, b_need, "gemm_nvfp4", "b_fp4");
  require_bytes(block_scale, bs_need, "gemm_nvfp4", "block_scale");
  require_bytes(c, std::size_t(m) * std::size_t(n) * sizeof(std::uint16_t), "gemm_nvfp4", "c");
  if (bias) require_bytes(*bias, std::size_t(n) * sizeof(std::uint16_t), "gemm_nvfp4", "bias");

  const GemmNvfp4Push pc{std::uint32_t(m), std::uint32_t(n), std::uint32_t(k), global_scale, bias ? 1u : 0u};
  const std::array<vk::BufferBinding, 5> bindings = {{a, b_fp4, block_scale, bias ? *bias : dummy_binding(), c}};
  if (gemm_nvfp4_coop_.valid() && m >= 16 && n >= 16 && k >= 16 && (k % 8) == 0) {
    batch.track(&gemm_nvfp4_coop_);
    gemm_nvfp4_coop_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(n), 128u),
                                     div_up_u32(std::uint32_t(m), 128u), 1u, &pc, sizeof(pc));
  } else {
    batch.track(&gemm_nvfp4_);
    gemm_nvfp4_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(n), 64u),
                                div_up_u32(std::uint32_t(m), 64u), 1u, &pc, sizeof(pc));
  }
}

void Kernels::record_gemm_fp16(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b,
                               const vk::BufferBinding* bias, vk::BufferBinding c, int m, int n, int k,
                               bool allow_coop_mat) {
  if (m < 0 || n < 0 || k < 0) throw std::invalid_argument("vk_ops::gemm_fp16: negative dimension");
  if (m == 0 || n == 0 || k == 0) return;
  if ((n % 2) != 0) throw std::invalid_argument("vk_ops::gemm_fp16: n must be even");

  require_bytes(a, std::size_t(m) * std::size_t(k) * sizeof(std::uint16_t), "gemm_fp16", "a");
  require_bytes(b, std::size_t(n) * std::size_t(k) * sizeof(std::uint16_t), "gemm_fp16", "b");
  require_bytes(c, std::size_t(m) * std::size_t(n) * sizeof(std::uint16_t), "gemm_fp16", "c");
  if (bias) require_bytes(*bias, std::size_t(n) * sizeof(std::uint16_t), "gemm_fp16", "bias");

  const GemmPush pc{std::uint32_t(m), std::uint32_t(n), std::uint32_t(k), bias ? 1u : 0u};
  const std::array<vk::BufferBinding, 4> bindings = {{a, b, bias ? *bias : dummy_binding(), c}};

  const bool use_coop = allow_coop_mat && has_coop_mat_fp16_;
  if (use_coop) {
    batch.track(&gemm_fp16_coop_);
    gemm_fp16_coop_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(n), 64u),
                                    div_up_u32(std::uint32_t(m), 64u), 1u, &pc, sizeof(pc));
  } else {
    batch.track(&gemm_fp16_);
    gemm_fp16_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(n / 2), 16u),
                               div_up_u32(std::uint32_t(m), 16u), 1u, &pc, sizeof(pc));
  }
}

void Kernels::record_rmsnorm_bf16(vk::Batch& batch, vk::BufferBinding x, const vk::BufferBinding* weight,
                                  const vk::BufferBinding* shift, const vk::BufferBinding* scale,
                                  const vk::BufferBinding* residual, const vk::BufferBinding* gate,
                                  vk::BufferBinding out, int rows, int cols, float eps) {
  if ((shift == nullptr) != (scale == nullptr)) {
    throw std::invalid_argument("vk_ops::rmsnorm_bf16: shift and scale must both be set or both null");
  }
  record_rmsnorm_bf16_slice(batch, x, weight, shift, scale, residual, gate, out, {rows, cols, eps});
}

void Kernels::record_rmsnorm_bf16_slice(vk::Batch& batch, vk::BufferBinding x, const vk::BufferBinding* weight,
                                        const vk::BufferBinding* shift, const vk::BufferBinding* scale,
                                        const vk::BufferBinding* residual, const vk::BufferBinding* gate,
                                        vk::BufferBinding out, const NormSliceParams& p) {
  if (p.rows < 0 || p.cols < 0 || p.in_row_offset < 0 || p.out_row_offset < 0 || p.shift_off_elems < 0 ||
      p.scale_off_elems < 0 || p.gate_off_elems < 0) {
    throw std::invalid_argument("vk_ops::rmsnorm_bf16: negative dimension or offset");
  }
  if (p.rows == 0 || p.cols == 0) return;
  if ((p.cols % 2) != 0) throw std::invalid_argument("vk_ops::rmsnorm_bf16: cols must be even");
  if ((residual == nullptr) != (gate == nullptr)) {
    throw std::invalid_argument("vk_ops::rmsnorm_bf16: residual and gate must both be set or both null");
  }
  if (p.mod_bf16 && (((p.shift_off_elems % 2) != 0) || ((p.scale_off_elems % 2) != 0) || ((p.gate_off_elems % 2) != 0))) {
    throw std::invalid_argument("vk_ops::rmsnorm_bf16: bf16 modulation offsets must be even");
  }

  const std::size_t in_bytes = std::size_t(p.in_row_offset + p.rows) * std::size_t(p.cols) * sizeof(std::uint16_t);
  const std::size_t out_bytes = std::size_t(p.out_row_offset + p.rows) * std::size_t(p.cols) * sizeof(std::uint16_t);
  const std::size_t mod_elem_bytes = p.mod_bf16 ? sizeof(std::uint16_t) : sizeof(float);
  require_bytes(x, in_bytes, "rmsnorm_bf16", "x");
  require_bytes(out, out_bytes, "rmsnorm_bf16", "out");
  if (weight) require_bytes(*weight, std::size_t(p.cols) * sizeof(std::uint16_t), "rmsnorm_bf16", "weight");
  if (shift) require_bytes(*shift, std::size_t(p.shift_off_elems + p.cols) * mod_elem_bytes, "rmsnorm_bf16", "shift");
  if (scale) require_bytes(*scale, std::size_t(p.scale_off_elems + p.cols) * mod_elem_bytes, "rmsnorm_bf16", "scale");
  if (residual) {
    require_bytes(*residual, in_bytes, "rmsnorm_bf16", "residual");
    require_bytes(*gate, std::size_t(p.gate_off_elems + p.cols) * mod_elem_bytes, "rmsnorm_bf16", "gate");
  }

  std::uint32_t flags = 0;
  if (weight) flags |= 1u;
  if (shift) flags |= 2u;
  if (residual) flags |= 4u;
  if (scale) flags |= 8u;
  if (p.mod_bf16) flags |= 16u;

  const RmsNormPush pc{
      std::uint32_t(p.rows),           std::uint32_t(p.cols),           p.eps, flags,
      std::uint32_t(p.in_row_offset),  std::uint32_t(p.out_row_offset), std::uint32_t(p.shift_off_elems),
      std::uint32_t(p.scale_off_elems), std::uint32_t(p.gate_off_elems),
  };
  const vk::BufferBinding dum = dummy_binding();
  const std::array<vk::BufferBinding, 7> bindings = {{
      x,
      weight ? *weight : dum,
      shift ? *shift : dum,
      scale ? *scale : dum,
      residual ? *residual : dum,
      gate ? *gate : dum,
      out,
  }};
  batch.track(&rmsnorm_bf16_);
  rmsnorm_bf16_.record_dispatch(batch.cmd(), bindings, std::uint32_t(p.rows), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_layernorm_bf16(vk::Batch& batch, vk::BufferBinding x, const vk::BufferBinding* weight,
                                    const vk::BufferBinding* bias, const vk::BufferBinding* shift,
                                    const vk::BufferBinding* scale, const vk::BufferBinding* residual,
                                    const vk::BufferBinding* gate, vk::BufferBinding out,
                                    const LayerNormParams& params) {
  if ((shift == nullptr) != (scale == nullptr)) {
    throw std::invalid_argument("vk_ops::layernorm_bf16: shift and scale must both be set or both null");
  }
  record_layernorm_bf16_slice(batch, x, weight, bias, shift, scale, residual, gate, out,
                              {params.rows, params.cols, params.eps});
}

void Kernels::record_layernorm_bf16_slice(vk::Batch& batch, vk::BufferBinding x, const vk::BufferBinding* weight,
                                          const vk::BufferBinding* bias, const vk::BufferBinding* shift,
                                          const vk::BufferBinding* scale, const vk::BufferBinding* residual,
                                          const vk::BufferBinding* gate, vk::BufferBinding out,
                                          const NormSliceParams& p) {
  if (p.rows < 0 || p.cols < 0 || p.in_row_offset < 0 || p.out_row_offset < 0 || p.shift_off_elems < 0 ||
      p.scale_off_elems < 0 || p.gate_off_elems < 0) {
    throw std::invalid_argument("vk_ops::layernorm_bf16: negative dimension or offset");
  }
  if (p.rows == 0 || p.cols == 0) return;
  if ((p.cols % 2) != 0) throw std::invalid_argument("vk_ops::layernorm_bf16: cols must be even");
  if ((residual == nullptr) != (gate == nullptr)) {
    throw std::invalid_argument("vk_ops::layernorm_bf16: residual and gate must both be set or both null");
  }
  if (p.mod_bf16 && (((p.shift_off_elems % 2) != 0) || ((p.scale_off_elems % 2) != 0) || ((p.gate_off_elems % 2) != 0))) {
    throw std::invalid_argument("vk_ops::layernorm_bf16: bf16 modulation offsets must be even");
  }
  const std::size_t in_bytes = std::size_t(p.in_row_offset + p.rows) * std::size_t(p.cols) * sizeof(std::uint16_t);
  const std::size_t out_bytes = std::size_t(p.out_row_offset + p.rows) * std::size_t(p.cols) * sizeof(std::uint16_t);
  const std::size_t mod_elem_bytes = p.mod_bf16 ? sizeof(std::uint16_t) : sizeof(float);
  require_bytes(x, in_bytes, "layernorm_bf16", "x");
  require_bytes(out, out_bytes, "layernorm_bf16", "out");
  if (weight) require_bytes(*weight, std::size_t(p.cols) * sizeof(std::uint16_t), "layernorm_bf16", "weight");
  if (bias) require_bytes(*bias, std::size_t(p.cols) * sizeof(std::uint16_t), "layernorm_bf16", "bias");
  if (shift) require_bytes(*shift, std::size_t(p.shift_off_elems + p.cols) * mod_elem_bytes, "layernorm_bf16", "shift");
  if (scale) require_bytes(*scale, std::size_t(p.scale_off_elems + p.cols) * mod_elem_bytes, "layernorm_bf16", "scale");
  if (residual) {
    require_bytes(*residual, in_bytes, "layernorm_bf16", "residual");
    require_bytes(*gate, std::size_t(p.gate_off_elems + p.cols) * mod_elem_bytes, "layernorm_bf16", "gate");
  }
  std::uint32_t flags = 0;
  if (weight) flags |= 1u;
  if (bias) flags |= 2u;
  if (shift) flags |= 4u;
  if (residual) flags |= 8u;
  if (scale) flags |= 16u;
  if (p.mod_bf16) flags |= 32u;
  const RmsNormPush pc{
      std::uint32_t(p.rows),           std::uint32_t(p.cols),           p.eps, flags,
      std::uint32_t(p.in_row_offset),  std::uint32_t(p.out_row_offset), std::uint32_t(p.shift_off_elems),
      std::uint32_t(p.scale_off_elems), std::uint32_t(p.gate_off_elems),
  };
  const vk::BufferBinding dum = dummy_binding();
  const std::array<vk::BufferBinding, 8> bindings = {{
      x,
      weight ? *weight : dum,
      bias ? *bias : dum,
      shift ? *shift : dum,
      scale ? *scale : dum,
      residual ? *residual : dum,
      gate ? *gate : dum,
      out,
  }};
  batch.track(&layernorm_bf16_);
  layernorm_bf16_.record_dispatch(batch.cmd(), bindings, std::uint32_t(p.rows), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_silu_bf16(vk::Batch& batch, vk::BufferBinding x, const vk::BufferBinding* mul,
                               std::size_t count) {
  if (count == 0) return;
  const std::size_t need = ((count + 1u) / 2u) * sizeof(std::uint32_t);
  require_bytes(x, need, "silu_bf16", "x");
  if (mul) require_bytes(*mul, need, "silu_bf16", "mul");
  const SiluPush pc{static_cast<std::uint32_t>(count), mul ? 1u : 0u};
  const std::array<vk::BufferBinding, 2> bindings = {{x, mul ? *mul : dummy_binding()}};
  batch.track(&silu_bf16_);
  silu_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(static_cast<std::uint32_t>((count + 1u) / 2u), 256u),
                             1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_rope_3d_bf16(vk::Batch& batch, vk::BufferBinding x, vk::BufferBinding rope_cs_f32,
                                  const Rope3dParams& params) {
  if (params.tokens <= 0 || params.heads <= 0 || params.head_dim <= 0 || params.rot_pairs <= 0) return;
  if (params.rot_pairs * 2 > params.head_dim || (params.head_dim % 2) != 0) {
    throw std::invalid_argument("vk_ops::rope_3d_bf16: invalid head_dim or rot_pairs");
  }
  if (params.split_half && (params.rot_pairs % 2) != 0) {
    throw std::invalid_argument("vk_ops::rope_3d_bf16: split_half requires even rot_pairs");
  }
  const int row_stride = params.row_stride > 0 ? params.row_stride : (params.heads * params.head_dim);
  if (row_stride < params.heads * params.head_dim || (row_stride % 2) != 0) {
    throw std::invalid_argument("vk_ops::rope_3d_bf16: invalid row_stride");
  }
  require_bytes(x, std::size_t(params.tokens) * std::size_t(row_stride) * sizeof(std::uint16_t), "rope_3d_bf16", "x");
  require_bytes(rope_cs_f32, std::size_t(params.tokens) * std::size_t(params.rot_pairs) * 2u * sizeof(float),
                "rope_3d_bf16", "rope_cs");
  const Rope3dPush pc{
      std::uint32_t(params.tokens),
      std::uint32_t(params.heads),
      std::uint32_t(params.head_dim),
      std::uint32_t(params.rot_pairs),
      std::uint32_t(row_stride / 2),
      params.split_half ? 1u : 0u,
  };
  const std::uint32_t work =
      std::uint32_t(params.heads) * std::uint32_t(params.split_half ? (params.rot_pairs / 2) : params.rot_pairs);
  const std::array<vk::BufferBinding, 2> bindings = {{x, rope_cs_f32}};
  batch.track(&rope_3d_bf16_);
  rope_3d_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(work, 128u), std::uint32_t(params.tokens), 1u, &pc,
                                sizeof(pc));
}

void Kernels::record_hadamard_smooth_bf16(vk::Batch& batch, vk::BufferBinding x_bf16,
                                          const vk::BufferBinding* smooth_bf16, vk::BufferBinding out_f32,
                                          int rows, int cols, int group_size) {
  if (rows <= 0 || cols <= 0) return;
  if (group_size != 64 && group_size != 128 && group_size != 256) {
    throw std::invalid_argument("vk_ops::hadamard_smooth_bf16: group_size must be 64, 128, or 256");
  }
  if ((cols % group_size) != 0) {
    throw std::invalid_argument("vk_ops::hadamard_smooth_bf16: cols must be divisible by group_size");
  }
  const std::size_t elems = std::size_t(rows) * std::size_t(cols);
  require_bytes(x_bf16, elems * sizeof(std::uint16_t), "hadamard_smooth_bf16", "x");
  if (smooth_bf16) require_bytes(*smooth_bf16, std::size_t(cols) * sizeof(std::uint16_t), "hadamard_smooth_bf16", "sm");
  require_bytes(out_f32, elems * sizeof(float), "hadamard_smooth_bf16", "out");
  const HadamardPush pc{std::uint32_t(rows), std::uint32_t(cols), std::uint32_t(group_size), smooth_bf16 ? 1u : 0u};
  const std::array<vk::BufferBinding, 3> bindings = {{x_bf16, smooth_bf16 ? *smooth_bf16 : dummy_binding(), out_f32}};
  const std::uint32_t groups = std::uint32_t(rows) * std::uint32_t(cols / group_size);
  const std::uint32_t groups_per_wg = 256u / std::uint32_t(group_size);
  batch.track(&hadamard_smooth_bf16_);
  hadamard_smooth_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(groups, groups_per_wg), 1u, 1u, &pc,
                                        sizeof(pc));
}

void Kernels::record_gemm_w4a4_bf16(vk::Batch& batch, vk::BufferBinding x_rot_f32, vk::BufferBinding q_w_u8,
                                    vk::BufferBinding w_scale_f16, const vk::BufferBinding* lora_t_bf16,
                                    const vk::BufferBinding* lora_up_bf16, const vk::BufferBinding* bias_bf16,
                                    vk::BufferBinding out_bf16, int m, int n, int k, int group_size, int rank) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  if ((n % 2) != 0 || (k % group_size) != 0 || (group_size != 64 && group_size != 128 && group_size != 256)) {
    throw std::invalid_argument("vk_ops::gemm_w4a4_bf16: invalid n, k, or group_size");
  }
  if (rank > 0 && (!lora_t_bf16 || !lora_up_bf16)) {
    throw std::invalid_argument("vk_ops::gemm_w4a4_bf16: lora buffers required when rank > 0");
  }
  const std::size_t k_groups = std::size_t(k / group_size);
  require_bytes(x_rot_f32, std::size_t(m) * k * sizeof(float), "gemm_w4a4_bf16", "x_rot");
  require_bytes(q_w_u8, std::size_t(n) * (k / 2), "gemm_w4a4_bf16", "q_w");
  require_bytes(w_scale_f16, std::size_t(n) * k_groups * sizeof(std::uint16_t), "gemm_w4a4_bf16", "w_scale");
  if (rank > 0) {
    require_bytes(*lora_t_bf16, std::size_t(m) * rank * sizeof(std::uint16_t), "gemm_w4a4_bf16", "lora_t");
    require_bytes(*lora_up_bf16, std::size_t(n) * rank * sizeof(std::uint16_t), "gemm_w4a4_bf16", "lora_up");
  }
  if (bias_bf16) require_bytes(*bias_bf16, std::size_t(n) * sizeof(std::uint16_t), "gemm_w4a4_bf16", "bias");
  require_bytes(out_bf16, std::size_t(m) * n * sizeof(std::uint16_t), "gemm_w4a4_bf16", "out");
  const GemmW4a4Push pc{std::uint32_t(m), std::uint32_t(n), std::uint32_t(k), std::uint32_t(group_size),
                        std::uint32_t(std::max(rank, 0)), bias_bf16 ? 1u : 0u};
  const vk::BufferBinding dum = dummy_binding();
  const std::array<vk::BufferBinding, 7> bindings = {{
      x_rot_f32,
      q_w_u8,
      w_scale_f16,
      rank > 0 ? *lora_t_bf16 : dum,
      rank > 0 ? *lora_up_bf16 : dum,
      bias_bf16 ? *bias_bf16 : dum,
      out_bf16,
  }};
  if (gemm_w4a4_coop_.valid() && m >= 16 && n >= 16 && k >= 32) {
    batch.track(&gemm_w4a4_coop_);
    gemm_w4a4_coop_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(n), 128u),
                                    div_up_u32(std::uint32_t(m), 128u), 1u, &pc, sizeof(pc));
  } else {
    batch.track(&gemm_w4a4_bf16_);
    gemm_w4a4_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(n), 64u),
                                    div_up_u32(std::uint32_t(m), 64u), 1u, &pc, sizeof(pc));
  }
}

void Kernels::record_rmsnorm_heads_bf16(vk::Batch& batch, vk::BufferBinding x, vk::BufferBinding weight, int rows,
                                        int head_dim, float eps) {
  if (rows < 0 || head_dim < 0) throw std::invalid_argument("vk_ops::rmsnorm_heads_bf16: negative dimension");
  if (rows == 0 || head_dim == 0) return;
  if ((head_dim % 2) != 0) throw std::invalid_argument("vk_ops::rmsnorm_heads_bf16: head_dim must be even");
  require_bytes(x, std::size_t(rows) * std::size_t(head_dim) * sizeof(std::uint16_t), "rmsnorm_heads_bf16", "x");
  require_bytes(weight, std::size_t(head_dim) * sizeof(std::uint16_t), "rmsnorm_heads_bf16", "weight");
  const RmsNormHeadsPush pc{std::uint32_t(rows), std::uint32_t(head_dim), eps};
  const std::array<vk::BufferBinding, 2> bindings = {{x, weight}};
  batch.track(&rmsnorm_heads_bf16_);
  rmsnorm_heads_bf16_.record_dispatch(batch.cmd(), bindings, std::uint32_t(rows), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_embed_bf16(vk::Batch& batch, vk::BufferBinding ids, vk::BufferBinding table,
                                vk::BufferBinding out, int tokens, int hidden, int vocab) {
  if (tokens < 0 || hidden <= 0 || vocab <= 0) throw std::invalid_argument("vk_ops::embed_bf16: invalid dims");
  if (tokens == 0) return;
  if ((hidden % 2) != 0) throw std::invalid_argument("vk_ops::embed_bf16: hidden must be even");
  require_bytes(ids, std::size_t(tokens) * sizeof(std::int32_t), "embed_bf16", "ids");
  require_bytes(table, std::size_t(vocab) * std::size_t(hidden) * sizeof(std::uint16_t), "embed_bf16", "table");
  require_bytes(out, std::size_t(tokens) * std::size_t(hidden) * sizeof(std::uint16_t), "embed_bf16", "out");
  const EmbedPush pc{std::uint32_t(tokens), std::uint32_t(hidden), std::uint32_t(vocab)};
  const std::array<vk::BufferBinding, 3> bindings = {{ids, table, out}};
  const std::uint32_t total_pairs = std::uint32_t(std::size_t(tokens) * std::size_t(hidden / 2));
  batch.track(&embed_bf16_);
  embed_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(total_pairs, 256u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_swiglu_bf16(vk::Batch& batch, vk::BufferBinding gate_up, vk::BufferBinding out, int rows,
                                 int cols) {
  if (rows < 0 || cols < 0) throw std::invalid_argument("vk_ops::swiglu_bf16: negative dimension");
  if (rows == 0 || cols == 0) return;
  if ((cols % 2) != 0) throw std::invalid_argument("vk_ops::swiglu_bf16: cols must be even");

  require_bytes(gate_up, std::size_t(rows) * std::size_t(cols) * 2u * sizeof(std::uint16_t), "swiglu_bf16", "gate_up");
  require_bytes(out, std::size_t(rows) * std::size_t(cols) * sizeof(std::uint16_t), "swiglu_bf16", "out");

  const SwiGLUPush pc{std::uint32_t(rows), std::uint32_t(cols)};
  const std::array<vk::BufferBinding, 2> bindings = {{gate_up, out}};
  const std::uint32_t total_pairs = std::uint32_t(std::size_t(rows) * std::size_t(cols / 2));
  batch.track(&swiglu_bf16_);
  swiglu_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(total_pairs, 256u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_gelu_tanh_bf16(vk::Batch& batch, vk::BufferBinding x, std::size_t count) {
  if (count == 0) return;
  const std::size_t need = ((count + 1u) / 2u) * sizeof(std::uint32_t);
  require_bytes(x, need, "gelu_tanh_bf16", "x");
  const CountPush pc{static_cast<std::uint32_t>(count)};
  const std::array<vk::BufferBinding, 1> bindings = {{x}};
  batch.track(&gelu_tanh_bf16_);
  gelu_tanh_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(static_cast<std::uint32_t>((count + 1u) / 2u), 256u),
                                  1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_add_bf16(vk::Batch& batch, vk::BufferBinding dst, vk::BufferBinding src, std::size_t count) {
  if (count == 0) return;
  const std::size_t words = (count + 1u) / 2u;
  const std::size_t need = words * sizeof(std::uint32_t);
  require_bytes(dst, need, "add_bf16", "dst");
  require_bytes(src, need, "add_bf16", "src");
  const AddPush pc{static_cast<std::uint32_t>(count), 0u};
  const std::array<vk::BufferBinding, 2> bindings = {{dst, src}};
  batch.track(&add_bf16_);
  add_bf16_.record_dispatch(batch.cmd(), bindings, clamped_grid_1d(words, 256u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_add_row_bf16(vk::Batch& batch, vk::BufferBinding dst, vk::BufferBinding row_src, int rows,
                                  int cols) {
  if (rows < 0 || cols < 0) throw std::invalid_argument("vk_ops::add_row_bf16: negative dimension");
  if (rows == 0 || cols == 0) return;
  if ((cols % 2) != 0) throw std::invalid_argument("vk_ops::add_row_bf16: cols must be even");
  const std::size_t total = std::size_t(rows) * std::size_t(cols);
  const std::size_t words = total / 2u;
  require_bytes(dst, total * sizeof(std::uint16_t), "add_row_bf16", "dst");
  require_bytes(row_src, std::size_t(cols) * sizeof(std::uint16_t), "add_row_bf16", "row_src");
  const AddPush pc{static_cast<std::uint32_t>(total), static_cast<std::uint32_t>(cols / 2)};
  const std::array<vk::BufferBinding, 2> bindings = {{dst, row_src}};
  batch.track(&add_bf16_);
  add_bf16_.record_dispatch(batch.cmd(), bindings, clamped_grid_1d(words, 256u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_add_slice_bf16(vk::Batch& batch, vk::BufferBinding a, vk::BufferBinding b, vk::BufferBinding out,
                                    const AddSliceParams& p) {
  if (p.count == 0) return;
  if ((p.count % 2u) != 0u || (p.a_off_elems % 2u) != 0u || (p.b_off_elems % 2u) != 0u ||
      (p.out_off_elems % 2u) != 0u || (p.a_mod_elems % 2u) != 0u || (p.b_mod_elems % 2u) != 0u) {
    throw std::invalid_argument("vk_ops::add_slice_bf16: counts and offsets must be even");
  }
  const std::size_t a_span = (p.a_mod_elems > 0u) ? p.a_mod_elems : p.count;
  const std::size_t b_span = (p.b_mod_elems > 0u) ? p.b_mod_elems : p.count;
  require_bytes(a, (p.a_off_elems + a_span) * sizeof(std::uint16_t), "add_slice_bf16", "a");
  require_bytes(b, (p.b_off_elems + b_span) * sizeof(std::uint16_t), "add_slice_bf16", "b");
  require_bytes(out, (p.out_off_elems + p.count) * sizeof(std::uint16_t), "add_slice_bf16", "out");
  const AddSlicePush pc{
      static_cast<std::uint32_t>(p.count / 2u),       static_cast<std::uint32_t>(p.a_off_elems / 2u),
      static_cast<std::uint32_t>(p.b_off_elems / 2u), static_cast<std::uint32_t>(p.out_off_elems / 2u),
      static_cast<std::uint32_t>(p.a_mod_elems / 2u), static_cast<std::uint32_t>(p.b_mod_elems / 2u),
  };
  const std::array<vk::BufferBinding, 3> bindings = {{a, b, out}};
  batch.track(&add_slice_bf16_);
  add_slice_bf16_.record_dispatch(batch.cmd(), bindings, clamped_grid_1d(p.count / 2u, 256u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_gated_add_bf16(vk::Batch& batch, vk::BufferBinding dst, vk::BufferBinding src,
                                    vk::BufferBinding gate_f32, int rows, int cols, bool use_tanh) {
  record_gated_add_bf16_slice(batch, dst, src, gate_f32, {rows, cols, use_tanh, false, 0, 0, 0});
}

void Kernels::record_gated_add_bf16_slice(vk::Batch& batch, vk::BufferBinding dst, vk::BufferBinding src,
                                          vk::BufferBinding gate, const GatedAddSliceParams& p) {
  if (p.rows <= 0 || p.cols <= 0) return;
  if (p.dst_row_offset < 0 || p.src_row_offset < 0 || p.gate_off_elems < 0) {
    throw std::invalid_argument("vk_ops::gated_add_bf16: negative offset");
  }
  if ((p.cols % 2) != 0) throw std::invalid_argument("vk_ops::gated_add_bf16: cols must be even");
  if (p.gate_bf16 && (p.gate_off_elems % 2) != 0) {
    throw std::invalid_argument("vk_ops::gated_add_bf16: bf16 gate offset must be even");
  }
  const std::size_t dst_bytes = std::size_t(p.dst_row_offset + p.rows) * std::size_t(p.cols) * sizeof(std::uint16_t);
  const std::size_t src_bytes = std::size_t(p.src_row_offset + p.rows) * std::size_t(p.cols) * sizeof(std::uint16_t);
  const std::size_t gate_elem_bytes = p.gate_bf16 ? sizeof(std::uint16_t) : sizeof(float);
  require_bytes(dst, dst_bytes, "gated_add_bf16", "dst");
  require_bytes(src, src_bytes, "gated_add_bf16", "src");
  require_bytes(gate, std::size_t(p.gate_off_elems + p.cols) * gate_elem_bytes, "gated_add_bf16", "gate");
  std::uint32_t flags = 0u;
  if (p.use_tanh) flags |= 1u;
  if (p.gate_bf16) flags |= 2u;
  const GatedAddPush pc{
      std::uint32_t(p.rows),           std::uint32_t(p.cols),           flags,
      std::uint32_t(p.dst_row_offset), std::uint32_t(p.src_row_offset), std::uint32_t(p.gate_off_elems),
  };
  const std::array<vk::BufferBinding, 3> bindings = {{dst, src, gate}};
  const std::uint32_t total_pairs = std::uint32_t(std::size_t(p.rows) * std::size_t(p.cols / 2));
  batch.track(&gated_add_bf16_);
  gated_add_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(total_pairs, 256u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_pdd_blend_bf16(vk::Batch& batch, vk::BufferBinding in, vk::BufferBinding out,
                                    const PddBlendParams& p) {
  if (p.rows <= 0 || p.head_cols <= 0 || p.out_cols <= 0) return;
  if ((p.head_cols % 2) != 0 || (p.out_cols % 2) != 0 || p.head_cols > p.out_cols || p.count <= 0 || p.count > 24 ||
      p.start_head < 0) {
    throw std::invalid_argument("vk_ops::pdd_blend_bf16: invalid parameters");
  }
  if (p.count > 1 && !p.weights) {
    throw std::invalid_argument("vk_ops::pdd_blend_bf16: weights required when count > 1");
  }
  require_bytes(in, std::size_t(p.rows) * std::size_t(p.out_cols) * sizeof(std::uint16_t), "pdd_blend_bf16", "in");
  require_bytes(out, std::size_t(p.rows) * std::size_t(p.head_cols) * sizeof(std::uint16_t), "pdd_blend_bf16", "out");
  PddBlendPush pc{};
  pc.rows = std::uint32_t(p.rows);
  pc.head_words = std::uint32_t(p.head_cols / 2);
  pc.out_words_per_row = std::uint32_t(p.out_cols / 2);
  pc.start_head = std::uint32_t(p.start_head);
  pc.count = std::uint32_t(p.count);
  pc.total_heads = std::uint32_t(std::max(1, p.out_cols / p.head_cols));
  for (int i = 0; i < p.count; ++i) pc.weights[i] = (p.count == 1) ? 1.0f : p.weights[i];
  const std::array<vk::BufferBinding, 2> bindings = {{in, out}};
  batch.track(&pdd_blend_bf16_);
  pdd_blend_bf16_.record_dispatch(batch.cmd(), bindings,
                                  clamped_grid_1d(std::size_t(p.rows) * std::size_t(p.head_cols / 2), 256u), 1u, 1u,
                                  &pc, sizeof(pc));
}

void Kernels::record_rope_neox_bf16(vk::Batch& batch, vk::BufferBinding q, const vk::BufferBinding* k, int tokens,
                                    int q_heads, int kv_heads, const RopeParams& params, int q_row_stride,
                                    int k_row_stride) {
  if (tokens < 0 || q_heads <= 0) throw std::invalid_argument("vk_ops::rope_neox_bf16: invalid tokens or q_heads");
  if (tokens == 0) return;
  const int head_dim = params.head_dim;
  const int rotary_dim = params.rotary_dim > 0 ? params.rotary_dim : head_dim;
  if (head_dim <= 0 || rotary_dim <= 0 || rotary_dim > head_dim || (head_dim % 2) != 0 || (rotary_dim % 4) != 0) {
    throw std::invalid_argument("vk_ops::rope_neox_bf16: head_dim must be even and rotary_dim a multiple of 4");
  }
  if (!(params.theta > 1.0f) || !std::isfinite(params.theta) || !(params.scale > 0.0f) || !std::isfinite(params.scale)) {
    throw std::invalid_argument("vk_ops::rope_neox_bf16: invalid theta or scale");
  }
  const int active_kv_heads = k ? kv_heads : 0;
  if (k && active_kv_heads <= 0) throw std::invalid_argument("vk_ops::rope_neox_bf16: invalid kv_heads");

  const int min_q_stride = q_heads * head_dim;
  const int min_k_stride = active_kv_heads * head_dim;
  const int q_stride = q_row_stride > 0 ? q_row_stride : min_q_stride;
  const int k_stride = k_row_stride > 0 ? k_row_stride : min_k_stride;
  if (q_stride < min_q_stride || (q_stride % 2) != 0) {
    throw std::invalid_argument("vk_ops::rope_neox_bf16: invalid q_row_stride");
  }
  if (k && (k_stride < min_k_stride || (k_stride % 2) != 0)) {
    throw std::invalid_argument("vk_ops::rope_neox_bf16: invalid k_row_stride");
  }

  require_bytes(q, std::size_t(tokens) * std::size_t(q_stride) * sizeof(std::uint16_t), "rope_neox_bf16", "q");
  if (k) require_bytes(*k, std::size_t(tokens) * std::size_t(k_stride) * sizeof(std::uint16_t), "rope_neox_bf16", "k");

  const double log_theta = std::log(static_cast<double>(params.theta));
  const float neg_2_log_theta_over_d = static_cast<float>(-2.0 * log_theta / static_cast<double>(rotary_dim));
  const float inv_scale = 1.0f / params.scale;

  float yarn_low = 0.0f;
  float yarn_inv_span = 0.0f;
  if (params.orig_max_pos > 0 && params.scale > 1.0f) {
    constexpr double k_two_pi = 6.28318530717958647692;
    auto find_dim = [&](float beta) {
      return (double(rotary_dim) * std::log(double(params.orig_max_pos) / (double(beta) * k_two_pi))) / (2.0 * log_theta);
    };
    const double low = std::max(0.0, std::floor(find_dim(params.yarn_beta_fast)));
    const double high = std::min(double(rotary_dim / 2 - 1), std::ceil(find_dim(params.yarn_beta_slow)));
    yarn_low = static_cast<float>(low);
    const double span = std::max(high - low, 1e-3);
    yarn_inv_span = static_cast<float>(1.0 / span);
  }

  const RopePush pc{
      std::uint32_t(tokens),
      std::uint32_t(q_heads),
      std::uint32_t(active_kv_heads),
      std::uint32_t(head_dim),
      std::uint32_t(rotary_dim),
      std::uint32_t(q_stride / 2),
      std::uint32_t(k_stride / 2),
      std::int32_t(params.pos_offset),
      neg_2_log_theta_over_d,
      inv_scale,
      yarn_low,
      yarn_inv_span,
      params.yarn_attn_scale,
  };
  const std::array<vk::BufferBinding, 2> bindings = {{q, k ? *k : q}};
  const std::uint32_t total_work = std::uint32_t((q_heads + active_kv_heads) * (rotary_dim / 4));
  batch.track(&rope_bf16_);
  rope_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(total_work, 256u), std::uint32_t(tokens), 1u, &pc,
                             sizeof(pc));
}

void Kernels::record_attn_bf16(vk::Batch& batch, vk::BufferBinding q, vk::BufferBinding k, vk::BufferBinding v,
                               vk::BufferBinding out, const AttnParams& params) {
  if (params.q_len < 0 || params.kv_len < 0) throw std::invalid_argument("vk_ops::attn_bf16: negative sequence length");
  if (params.q_len == 0 || params.kv_len == 0) return;
  if (params.q_heads <= 0 || params.kv_heads <= 0 || (params.q_heads % params.kv_heads) != 0) {
    throw std::invalid_argument("vk_ops::attn_bf16: q_heads must be a positive multiple of kv_heads");
  }
  if (params.head_dim <= 0 || params.head_dim > 256 || (params.head_dim % 2) != 0) {
    throw std::invalid_argument("vk_ops::attn_bf16: head_dim must be even and in [2, 256]");
  }

  const int batch_count = std::max(1, params.batch_count);
  const std::size_t q_bytes = std::size_t(batch_count) * std::size_t(params.q_len) * std::size_t(params.q_heads) *
                              std::size_t(params.head_dim) * sizeof(std::uint16_t);
  const std::size_t kv_bytes = std::size_t(batch_count) * std::size_t(params.kv_len) * std::size_t(params.kv_heads) *
                               std::size_t(params.head_dim) * sizeof(std::uint16_t);
  require_bytes(q, q_bytes, "attn_bf16", "q");
  require_bytes(k, kv_bytes, "attn_bf16", "k");
  require_bytes(v, kv_bytes, "attn_bf16", "v");
  require_bytes(out, q_bytes, "attn_bf16", "out");

  const float scale = params.scale > 0.0f ? params.scale : (1.0f / std::sqrt(static_cast<float>(params.head_dim)));
  const AttnPush pc{
      std::uint32_t(params.q_len),
      std::uint32_t(params.kv_len),
      std::uint32_t(params.q_heads),
      std::uint32_t(params.kv_heads),
      std::uint32_t(params.head_dim),
      scale,
      params.causal ? 1u : 0u,
  };
  const std::array<vk::BufferBinding, 4> bindings = {{q, k, v, out}};
  if (attn_bf16_coop_.valid() && params.head_dim == 64 && params.q_len >= 32 && params.kv_len >= 32) {
    batch.track(&attn_bf16_coop_);
    attn_bf16_coop_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(params.q_len), 64u),
                                    std::uint32_t(params.q_heads), std::uint32_t(batch_count), &pc, sizeof(pc));
  } else if (attn_bf16_coop_d128_.valid() && params.head_dim == 128 && params.q_len >= 64 && params.kv_len >= 32) {
    batch.track(&attn_bf16_coop_d128_);
    attn_bf16_coop_d128_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(params.q_len), 64u),
                                         std::uint32_t(params.q_heads), std::uint32_t(batch_count), &pc, sizeof(pc));
  } else if (attn_bf16_coop_d256_.valid() && params.head_dim == 256 && params.q_len >= 16 && params.kv_len >= 16) {
    batch.track(&attn_bf16_coop_d256_);
    attn_bf16_coop_d256_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(params.q_len), 16u),
                                         std::uint32_t(params.q_heads), std::uint32_t(batch_count), &pc, sizeof(pc));
  } else {
    batch.track(&attn_bf16_);
    attn_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(params.q_len), 16u),
                               std::uint32_t(params.q_heads), std::uint32_t(batch_count), &pc, sizeof(pc));
  }
}

void Kernels::record_qkv_split_bf16(vk::Batch& batch, vk::BufferBinding qkv, const vk::BufferBinding* rope_cs_f32,
                                    vk::BufferBinding q, vk::BufferBinding k, vk::BufferBinding v,
                                    const QkvSplitParams& params, const vk::BufferBinding* q_norm_w,
                                    const vk::BufferBinding* k_norm_w) {
  if (params.rows <= 0 || params.heads <= 0 || params.head_dim <= 0) return;
  const int kv_heads = params.kv_heads > 0 ? params.kv_heads : params.heads;
  if (kv_heads <= 0 || kv_heads > params.heads || (params.head_interleaved && kv_heads != params.heads)) {
    throw std::invalid_argument("vk_ops::qkv_split_bf16: invalid kv_heads");
  }
  if ((params.head_dim % 2) != 0 || params.head_dim > 256) {
    throw std::invalid_argument("vk_ops::qkv_split_bf16: head_dim must be even and in [2, 256]");
  }
  if (params.dst_row_offset < 0 || params.rope_row_offset < 0) {
    throw std::invalid_argument("vk_ops::qkv_split_bf16: negative row offset");
  }
  if (params.apply_rope && (!rope_cs_f32 || params.rot_pairs <= 0 || params.rot_pairs * 2 > params.head_dim)) {
    throw std::invalid_argument("vk_ops::qkv_split_bf16: invalid RoPE parameters");
  }
  const std::size_t q_dim = std::size_t(params.heads) * std::size_t(params.head_dim);
  const std::size_t kv_dim = std::size_t(kv_heads) * std::size_t(params.head_dim);
  const std::size_t qkv_bytes = std::size_t(params.rows) * (q_dim + 2u * kv_dim) * sizeof(std::uint16_t);
  const std::size_t dst_rows = std::size_t(params.dst_row_offset + params.rows);
  require_bytes(qkv, qkv_bytes, "qkv_split_bf16", "qkv");
  require_bytes(q, dst_rows * q_dim * sizeof(std::uint16_t), "qkv_split_bf16", "q");
  require_bytes(k, dst_rows * kv_dim * sizeof(std::uint16_t), "qkv_split_bf16", "k");
  require_bytes(v, dst_rows * kv_dim * sizeof(std::uint16_t), "qkv_split_bf16", "v");
  if (q_norm_w) require_bytes(*q_norm_w, std::size_t(params.head_dim) * sizeof(std::uint16_t), "qkv_split_bf16", "q_norm_w");
  if (k_norm_w) require_bytes(*k_norm_w, std::size_t(params.head_dim) * sizeof(std::uint16_t), "qkv_split_bf16", "k_norm_w");
  if (params.apply_rope) {
    const int rope_rows = params.tile_rows > 0 ? params.tile_rows : (params.rope_row_offset + params.rows);
    require_bytes(*rope_cs_f32, std::size_t(rope_rows) * std::size_t(params.rot_pairs) * 2u * sizeof(float),
                  "qkv_split_bf16", "rope_cs");
  }
  std::uint32_t flags = 0u;
  if (params.head_interleaved) flags |= 1u;
  if (params.qk_rmsnorm) flags |= 2u;
  if (params.apply_rope) flags |= 4u;
  if (q_norm_w) flags |= 8u;
  if (k_norm_w) flags |= 16u;
  if (params.rope_interleaved) flags |= 32u;
  const QkvSplitPush pc{
      std::uint32_t(params.rows),
      std::uint32_t(params.heads),
      std::uint32_t(kv_heads),
      std::uint32_t(params.head_dim),
      std::uint32_t(params.rot_pairs),
      std::uint32_t(std::max(0, params.tile_rows)),
      std::uint32_t(params.dst_row_offset),
      std::uint32_t(params.rope_row_offset),
      params.eps,
      flags,
  };
  const vk::BufferBinding dum = dummy_binding();
  const std::array<vk::BufferBinding, 7> bindings = {{
      qkv,
      rope_cs_f32 ? *rope_cs_f32 : dum,
      q_norm_w ? *q_norm_w : dum,
      k_norm_w ? *k_norm_w : dum,
      q,
      k,
      v,
  }};
  batch.track(&qkv_split_bf16_);
  qkv_split_bf16_.record_dispatch(batch.cmd(), bindings, std::uint32_t(params.heads), std::uint32_t(params.rows), 1u,
                                  &pc, sizeof(pc));
}

void Kernels::record_attn_spark_bf16(vk::Batch& batch, vk::BufferBinding q, vk::BufferBinding k, vk::BufferBinding v,
                                     vk::BufferBinding out, const AttnParams& params, const SparkParams& spark) {
  constexpr int k_spark_tile = 64;
  constexpr int k_max_tiles = 1024;
  if (!spark.enabled || params.kv_len < spark.min_rows) {
    record_attn_bf16(batch, q, k, v, out, params);
    return;
  }
  const int num_tiles = (params.kv_len + k_spark_tile - 1) / k_spark_tile;
  const int topk_tiles = std::max(1, static_cast<int>(std::ceil(double(spark.topk) * double(num_tiles))));
  if (num_tiles <= topk_tiles || num_tiles > k_max_tiles) {
    record_attn_bf16(batch, q, k, v, out, params);
    return;
  }
  if (params.q_heads <= 0 || params.kv_heads <= 0 || (params.q_heads % params.kv_heads) != 0 ||
      params.head_dim <= 0 || params.head_dim > 256 || (params.head_dim % 2) != 0) {
    throw std::invalid_argument("vk_ops::attn_spark_bf16: invalid head dimensions");
  }
  const std::size_t q_bytes = std::size_t(params.q_len) * std::size_t(params.q_heads) * std::size_t(params.head_dim) *
                              sizeof(std::uint16_t);
  const std::size_t kv_bytes = std::size_t(params.kv_len) * std::size_t(params.kv_heads) *
                               std::size_t(params.head_dim) * sizeof(std::uint16_t);
  require_bytes(q, q_bytes, "attn_spark_bf16", "q");
  require_bytes(k, kv_bytes, "attn_spark_bf16", "k");
  require_bytes(v, kv_bytes, "attn_spark_bf16", "v");
  require_bytes(out, q_bytes, "attn_spark_bf16", "out");

  const std::size_t km_bytes =
      std::size_t(params.kv_heads) * std::size_t(num_tiles) * std::size_t(params.head_dim) * sizeof(std::uint16_t);
  if (!spark_k_means_buf_.valid() || spark_k_means_buf_.size_bytes() < km_bytes) {
    spark_k_means_buf_ = vk::Buffer(*ctx_, std::max<std::size_t>(km_bytes, 65536u), vk::MemoryUsage::device_local);
  }
  const vk::BufferBinding km_bind{&spark_k_means_buf_, 0, km_bytes};
  const SparkKMeansPush km_pc{std::uint32_t(params.kv_len), std::uint32_t(params.kv_heads),
                              std::uint32_t(params.head_dim), std::uint32_t(num_tiles)};
  const std::array<vk::BufferBinding, 2> km_bindings = {{k, km_bind}};
  batch.track(&spark_k_means_);
  spark_k_means_.record_dispatch(batch.cmd(), km_bindings, std::uint32_t(num_tiles), std::uint32_t(params.kv_heads), 1u,
                                 &km_pc, sizeof(km_pc));
  batch.barrier();

  const float scale = params.scale > 0.0f ? params.scale : (1.0f / std::sqrt(static_cast<float>(params.head_dim)));
  const float inv_tau = (spark.tau > 0.0f && std::isfinite(spark.tau)) ? (1.0f / spark.tau) : 1.0f;
  const AttnSparkPush pc{
      std::uint32_t(params.q_len),
      std::uint32_t(params.kv_len),
      std::uint32_t(params.q_heads),
      std::uint32_t(params.kv_heads),
      std::uint32_t(params.head_dim),
      scale,
      inv_tau,
      params.causal ? 1u : 0u,
      std::uint32_t(topk_tiles),
      spark.sink_first ? 1u : 0u,
  };
  const std::array<vk::BufferBinding, 5> bindings = {{q, k, v, km_bind, out}};
  if (attn_spark_coop_d128_.valid() && params.head_dim == 128 && params.q_len >= 64) {
    batch.track(&attn_spark_coop_d128_);
    attn_spark_coop_d128_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(params.q_len), 64u),
                                          std::uint32_t(params.q_heads), 1u, &pc, sizeof(pc));
  } else {
    batch.track(&attn_spark_bf16_);
    attn_spark_bf16_.record_dispatch(batch.cmd(), bindings, std::uint32_t(params.q_len), std::uint32_t(params.q_heads),
                                     1u, &pc, sizeof(pc));
  }
}

void Kernels::record_sampler_step(vk::Batch& batch, vk::BufferBinding x, const vk::BufferBinding* a,
                                  const vk::BufferBinding* b, std::size_t count, float c0, float c1, float c2) {
  if (count == 0) return;
  const std::size_t need = count * sizeof(float);
  require_bytes(x, need, "sampler_step", "x");
  if (a) require_bytes(*a, need, "sampler_step", "a");
  if (b) require_bytes(*b, need, "sampler_step", "b");
  const SamplerPush pc{static_cast<std::uint32_t>(count), 0u, c0, c1, c2};
  const vk::BufferBinding dum = dummy_binding();
  const std::array<vk::BufferBinding, 3> bindings = {{x, a ? *a : dum, b ? *b : dum}};
  batch.track(&sampler_f32_);
  sampler_f32_.record_dispatch(batch.cmd(), bindings, div_up_u32(static_cast<std::uint32_t>(count), 256u), 1u, 1u,
                               &pc, sizeof(pc));
}

void Kernels::record_cfg_combine(vk::Batch& batch, vk::BufferBinding cond, vk::BufferBinding uncond, std::size_t count,
                                 float cfg_scale) {
  if (count == 0) return;
  const std::size_t need = count * sizeof(float);
  require_bytes(cond, need, "cfg_combine", "cond");
  require_bytes(uncond, need, "cfg_combine", "uncond");
  const SamplerPush pc{static_cast<std::uint32_t>(count), 1u, cfg_scale, 0.0f, 0.0f};
  const std::array<vk::BufferBinding, 3> bindings = {{cond, dummy_binding(), uncond}};
  batch.track(&sampler_f32_);
  sampler_f32_.record_dispatch(batch.cmd(), bindings, div_up_u32(static_cast<std::uint32_t>(count), 256u), 1u, 1u,
                               &pc, sizeof(pc));
}

void Kernels::record_conv2d(vk::Batch& batch, vk::BufferBinding in, vk::BufferBinding weight_bf16,
                            const vk::BufferBinding* bias_bf16, vk::BufferBinding out, const Conv2dParams& p) {
  if (p.frames <= 0 || p.in_c <= 0 || p.in_h <= 0 || p.in_w <= 0 || p.out_c <= 0 || p.kh <= 0 || p.kw <= 0 ||
      p.stride <= 0 || p.pad < 0) {
    throw std::invalid_argument("vk_ops::conv2d: invalid dimensions");
  }
  const int out_h = (p.in_h + 2 * p.pad - p.kh) / p.stride + 1;
  const int out_w = (p.in_w + 2 * p.pad - p.kw) / p.stride + 1;
  if (out_h <= 0 || out_w <= 0) throw std::invalid_argument("vk_ops::conv2d: non-positive output shape");

  require_bytes(in, std::size_t(p.frames) * p.in_c * p.in_h * p.in_w * sizeof(float), "conv2d", "in");
  require_bytes(weight_bf16, std::size_t(p.out_c) * p.in_c * p.kh * p.kw * sizeof(std::uint16_t), "conv2d", "weight");
  if (bias_bf16) require_bytes(*bias_bf16, std::size_t(p.out_c) * sizeof(std::uint16_t), "conv2d", "bias");
  const std::size_t total = std::size_t(p.frames) * p.out_c * out_h * out_w;
  require_bytes(out, total * sizeof(float), "conv2d", "out");

  std::uint32_t flags = 0;
  if (bias_bf16) flags |= 1u;
  if (p.silu) flags |= 2u;
  if (p.relu) flags |= 4u;
  if (p.add_out) flags |= 8u;
  const Conv2dPush pc{std::uint32_t(p.frames), std::uint32_t(p.in_c), std::uint32_t(p.in_h), std::uint32_t(p.in_w),
                      std::uint32_t(p.out_c), std::uint32_t(out_h), std::uint32_t(out_w), std::uint32_t(p.kh),
                      std::uint32_t(p.kw), std::uint32_t(p.stride), std::uint32_t(p.pad), flags};
  const std::array<vk::BufferBinding, 4> bindings = {{in, weight_bf16, bias_bf16 ? *bias_bf16 : dummy_binding(), out}};
  const std::uint32_t m_spatial = static_cast<std::uint32_t>(std::size_t(p.frames) * out_h * out_w);
  const std::uint32_t gx = div_up_u32(std::uint32_t(p.out_c), 64u);
  const std::uint32_t gy = div_up_u32(m_spatial, 64u);
  if (conv2d_bf16_coop_.valid() && p.in_c >= 16 && p.out_c >= 16 && m_spatial >= 32u) {
    batch.track(&conv2d_bf16_coop_);
    conv2d_bf16_coop_.record_dispatch(batch.cmd(), bindings, gx, gy, 1u, &pc, sizeof(pc));
  } else {
    batch.track(&conv2d_bf16_);
    conv2d_bf16_.record_dispatch(batch.cmd(), bindings, gx, gy, 1u, &pc, sizeof(pc));
  }
}

void Kernels::record_conv3d(vk::Batch& batch, vk::BufferBinding in, vk::BufferBinding weight_bf16,
                            const vk::BufferBinding* bias_bf16, vk::BufferBinding out, const Conv3dParams& p) {
  if (p.in_c <= 0 || p.in_t <= 0 || p.in_h <= 0 || p.in_w <= 0 || p.out_c <= 0 || p.kt <= 0 || p.kh <= 0 ||
      p.kw <= 0 || p.pad_hw < 0 || p.stride_t <= 0 || p.stride_hw <= 0) {
    throw std::invalid_argument("vk_ops::conv3d: invalid dimensions");
  }
  const int pad_front = (p.pad_front >= 0) ? p.pad_front : (p.causal ? (p.kt - 1) : (p.kt / 2));
  const int pad_back = (p.pad_front >= 0) ? 0 : (p.causal ? 0 : (p.kt - 1 - p.kt / 2));
  const int pad_top = (p.pad_top >= 0) ? p.pad_top : p.pad_hw;
  const int pad_bottom = (p.pad_bottom >= 0) ? p.pad_bottom : p.pad_hw;
  const int pad_left = (p.pad_left >= 0) ? p.pad_left : p.pad_hw;
  const int pad_right = (p.pad_right >= 0) ? p.pad_right : p.pad_hw;
  const int out_t = (p.in_t + pad_front + pad_back - p.kt) / p.stride_t + 1;
  const int out_h = (p.in_h + pad_top + pad_bottom - p.kh) / p.stride_hw + 1;
  const int out_w = (p.in_w + pad_left + pad_right - p.kw) / p.stride_hw + 1;
  if (out_t <= 0 || out_h <= 0 || out_w <= 0) throw std::invalid_argument("vk_ops::conv3d: non-positive output shape");
  const std::size_t in_total = std::size_t(p.in_c) * p.in_t * p.in_h * p.in_w;
  const std::size_t out_total = std::size_t(p.out_c) * out_t * out_h * out_w;
  require_bytes(in, in_total * sizeof(float), "conv3d", "in");
  require_bytes(weight_bf16, std::size_t(p.out_c) * p.in_c * p.kt * p.kh * p.kw * sizeof(std::uint16_t), "conv3d",
                "weight");
  if (bias_bf16) require_bytes(*bias_bf16, std::size_t(p.out_c) * sizeof(std::uint16_t), "conv3d", "bias");
  require_bytes(out, out_total * sizeof(float), "conv3d", "out");

  std::uint32_t flags = 0;
  if (bias_bf16) flags |= 1u;
  if (p.silu) flags |= 2u;
  if (p.add_out) flags |= 4u;
  if (p.reflect_hw) flags |= 8u;
  const Conv3dPush pc{std::uint32_t(p.in_c), std::uint32_t(p.in_t), std::uint32_t(p.in_h), std::uint32_t(p.in_w),
                      std::uint32_t(p.out_c), std::uint32_t(out_t), std::uint32_t(out_h), std::uint32_t(out_w),
                      std::uint32_t(p.kt), std::uint32_t(p.kh), std::uint32_t(p.kw), std::uint32_t(p.pad_hw),
                      p.causal ? 1u : 0u, flags, std::uint32_t(p.stride_t), std::uint32_t(p.stride_hw),
                      std::uint32_t(pad_front), std::uint32_t(pad_top), std::uint32_t(pad_left)};
  const std::array<vk::BufferBinding, 4> bindings = {{in, weight_bf16, bias_bf16 ? *bias_bf16 : dummy_binding(), out}};
  const std::uint32_t m_spatial = static_cast<std::uint32_t>(std::size_t(out_t) * out_h * out_w);
  const std::uint32_t gx = div_up_u32(std::uint32_t(p.out_c), 64u);
  const std::uint32_t gy = div_up_u32(m_spatial, 64u);
  if (conv3d_bf16_coop_.valid() && p.in_c >= 16 && p.out_c >= 16 && m_spatial >= 32u) {
    batch.track(&conv3d_bf16_coop_);
    conv3d_bf16_coop_.record_dispatch(batch.cmd(), bindings, gx, gy, 1u, &pc, sizeof(pc));
  } else {
    batch.track(&conv3d_bf16_);
    conv3d_bf16_.record_dispatch(batch.cmd(), bindings, gx, gy, 1u, &pc, sizeof(pc));
  }
}

void Kernels::record_pixel_shuffle(vk::Batch& batch, vk::BufferBinding in, vk::BufferBinding out,
                                   const PixelShuffleParams& p) {
  if (p.in_c <= 0 || p.in_t <= 0 || p.in_h <= 0 || p.in_w <= 0 || p.rt <= 0 || p.rh <= 0 || p.rw <= 0) {
    throw std::invalid_argument("vk_ops::pixel_shuffle: invalid dims");
  }
  const int factor = p.rt * p.rh * p.rw;
  if ((p.in_c % factor) != 0 || p.drop_head < 0 || p.drop_head >= p.in_t * p.rt) {
    throw std::invalid_argument("vk_ops::pixel_shuffle: incompatible channels or drop_head");
  }
  const std::size_t in_total = std::size_t(p.in_c) * p.in_t * p.in_h * p.in_w;
  const std::size_t out_total = std::size_t(p.in_c / factor) * (p.in_t * p.rt - p.drop_head) * (p.in_h * p.rh) *
                                (p.in_w * p.rw);
  require_bytes(in, in_total * sizeof(float), "pixel_shuffle", "in");
  require_bytes(out, out_total * sizeof(float), "pixel_shuffle", "out");
  const PixelShufflePush pc{std::uint32_t(p.in_c), std::uint32_t(p.in_t), std::uint32_t(p.in_h), std::uint32_t(p.in_w),
                            std::uint32_t(p.rt), std::uint32_t(p.rh), std::uint32_t(p.rw), std::uint32_t(p.drop_head)};
  const std::array<vk::BufferBinding, 2> bindings = {{in, out}};
  batch.track(&pixel_shuffle_f32_);
  pixel_shuffle_f32_.record_dispatch(batch.cmd(), bindings, div_up_u32(static_cast<std::uint32_t>(out_total), 256u),
                                     1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_groupnorm(vk::Batch& batch, vk::BufferBinding in, const vk::BufferBinding* weight_bf16,
                               const vk::BufferBinding* bias_bf16, vk::BufferBinding out, const GroupNormParams& p) {
  if (p.frames <= 0 || p.channels <= 0 || p.h <= 0 || p.w <= 0 || p.groups <= 0 || (p.channels % p.groups) != 0) {
    throw std::invalid_argument("vk_ops::groupnorm: invalid dimensions");
  }
  if ((weight_bf16 == nullptr) != (bias_bf16 == nullptr)) {
    throw std::invalid_argument("vk_ops::groupnorm: weight and bias must both be set or both null");
  }
  const std::size_t hw = std::size_t(p.h) * p.w;
  const std::size_t bytes = std::size_t(p.frames) * p.channels * hw * sizeof(float);
  require_bytes(in, bytes, "groupnorm", "in");
  require_bytes(out, bytes, "groupnorm", "out");
  if (weight_bf16) {
    require_bytes(*weight_bf16, std::size_t(p.channels) * sizeof(std::uint16_t), "groupnorm", "weight");
    require_bytes(*bias_bf16, std::size_t(p.channels) * sizeof(std::uint16_t), "groupnorm", "bias");
  }
  std::uint32_t flags = 0;
  if (weight_bf16) flags |= 1u;
  if (p.silu) flags |= 2u;
  const GroupNormPush pc{std::uint32_t(p.frames), std::uint32_t(p.channels), static_cast<std::uint32_t>(hw),
                         std::uint32_t(p.groups), p.eps, flags};
  const vk::BufferBinding dum = dummy_binding();
  const std::array<vk::BufferBinding, 4> bindings = {{in, weight_bf16 ? *weight_bf16 : dum, bias_bf16 ? *bias_bf16 : dum, out}};
  batch.track(&groupnorm_bf16_);
  groupnorm_bf16_.record_dispatch(batch.cmd(), bindings, std::uint32_t(p.frames * p.groups), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_patchify(vk::Batch& batch, vk::BufferBinding lat_f32, vk::BufferBinding tok_bf16, int frames,
                              int channels, int h, int w, int patch, bool cfhw) {
  if (frames <= 0 || channels <= 0 || h <= 0 || w <= 0 || patch <= 0 || (h % patch) != 0 || (w % patch) != 0) {
    throw std::invalid_argument("vk_ops::patchify: invalid dims");
  }
  const int pdim = channels * patch * patch;
  if ((pdim % 2) != 0) throw std::invalid_argument("vk_ops::patchify: patch dim must be even");
  const int tokens = frames * (h / patch) * (w / patch);
  require_bytes(lat_f32, std::size_t(frames) * channels * h * w * sizeof(float), "patchify", "lat");
  require_bytes(tok_bf16, std::size_t(tokens) * pdim * sizeof(std::uint16_t), "patchify", "tok");
  const PatchPush pc{std::uint32_t(frames), std::uint32_t(channels), std::uint32_t(h), std::uint32_t(w),
                     std::uint32_t(patch), cfhw ? 3u : 0u};
  const vk::BufferBinding dum = dummy_binding();
  const std::array<vk::BufferBinding, 4> bindings = {{lat_f32, tok_bf16, dum, dum}};
  batch.track(&patchify_bf16_);
  patchify_bf16_.record_dispatch(batch.cmd(), bindings,
                                 div_up_u32(std::uint32_t(std::size_t(tokens) * (pdim / 2)), 256u), 1u, 1u, &pc,
                                 sizeof(pc));
}

void Kernels::record_unpatchify(vk::Batch& batch, vk::BufferBinding tok_bf16, vk::BufferBinding lat_f32, int frames,
                                int channels, int h, int w, int patch, bool cfhw) {
  if (frames <= 0 || channels <= 0 || h <= 0 || w <= 0 || patch <= 0 || (h % patch) != 0 || (w % patch) != 0) {
    throw std::invalid_argument("vk_ops::unpatchify: invalid dims");
  }
  const int pdim = channels * patch * patch;
  const int tokens = frames * (h / patch) * (w / patch);
  require_bytes(tok_bf16, std::size_t(tokens) * pdim * sizeof(std::uint16_t), "unpatchify", "tok");
  const std::size_t total = std::size_t(frames) * channels * h * w;
  require_bytes(lat_f32, total * sizeof(float), "unpatchify", "lat");
  const PatchPush pc{std::uint32_t(frames), std::uint32_t(channels), std::uint32_t(h), std::uint32_t(w),
                     std::uint32_t(patch), cfhw ? 4u : 1u};
  const vk::BufferBinding dum = dummy_binding();
  const std::array<vk::BufferBinding, 4> bindings = {{dum, dum, lat_f32, tok_bf16}};
  batch.track(&patchify_bf16_);
  patchify_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(static_cast<std::uint32_t>(total), 256u), 1u, 1u,
                                 &pc, sizeof(pc));
}

void Kernels::record_upsample2x(vk::Batch& batch, vk::BufferBinding in_f32, vk::BufferBinding out_f32, int frames,
                                int channels, int h, int w) {
  if (frames <= 0 || channels <= 0 || h <= 0 || w <= 0) {
    throw std::invalid_argument("vk_ops::upsample2x: invalid dims");
  }
  const std::size_t in_total = std::size_t(frames) * channels * h * w;
  const std::size_t out_total = in_total * 4u;
  require_bytes(in_f32, in_total * sizeof(float), "upsample2x", "in");
  require_bytes(out_f32, out_total * sizeof(float), "upsample2x", "out");
  const PatchPush pc{std::uint32_t(frames), std::uint32_t(channels), std::uint32_t(h), std::uint32_t(w), 1u, 2u};
  const vk::BufferBinding dum = dummy_binding();
  const std::array<vk::BufferBinding, 4> bindings = {{in_f32, dum, out_f32, dum}};
  batch.track(&patchify_bf16_);
  patchify_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(static_cast<std::uint32_t>(out_total), 256u), 1u,
                                 1u, &pc, sizeof(pc));
}

void Kernels::record_latent_to_rgba(vk::Batch& batch, vk::BufferBinding in_f32, vk::BufferBinding out_rgba_u32,
                                    int frames, int h, int w, int mode) {
  if (frames <= 0 || h <= 0 || w <= 0) throw std::invalid_argument("vk_ops::latent_to_rgba: invalid dims");
  const std::size_t total = std::size_t(frames) * h * w;
  if (mode == 2) {
    if ((h % 2) != 0 || (w % 2) != 0) throw std::invalid_argument("vk_ops::latent_to_rgba: mode 2 requires even h,w");
    require_bytes(in_f32, std::size_t(frames) * 12u * (h / 2) * (w / 2) * sizeof(float), "latent_to_rgba", "in");
  } else {
    require_bytes(in_f32, total * 3u * sizeof(float), "latent_to_rgba", "in");
  }
  require_bytes(out_rgba_u32, total * sizeof(std::uint32_t), "latent_to_rgba", "out");
  const RgbPush pc{std::uint32_t(frames), std::uint32_t(h), std::uint32_t(w), std::uint32_t(mode)};
  const std::array<vk::BufferBinding, 2> bindings = {{in_f32, out_rgba_u32}};
  batch.track(&latent_to_rgb_u8_);
  latent_to_rgb_u8_.record_dispatch(batch.cmd(), bindings, clamped_grid_1d(total, 256u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_mid_attn_f32(vk::Batch& batch, vk::BufferBinding q, vk::BufferBinding k, vk::BufferBinding v,
                                  vk::BufferBinding out, int channels, int hw) {
  if (channels <= 0 || channels > 2048 || hw <= 0) {
    throw std::invalid_argument("vk_ops::mid_attn_f32: invalid dims");
  }
  const std::size_t bytes = std::size_t(channels) * std::size_t(hw) * sizeof(float);
  require_bytes(q, bytes, "mid_attn_f32", "q");
  require_bytes(k, bytes, "mid_attn_f32", "k");
  require_bytes(v, bytes, "mid_attn_f32", "v");
  require_bytes(out, bytes, "mid_attn_f32", "out");
  const MidAttnPush pc{std::uint32_t(channels), std::uint32_t(hw), 1.0f / std::sqrt(static_cast<float>(channels))};
  const std::array<vk::BufferBinding, 4> bindings = {{q, k, v, out}};
  batch.track(&mid_attn_f32_);
  mid_attn_f32_.record_dispatch(batch.cmd(), bindings, std::uint32_t(hw), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_vae_unpatch_blend(vk::Batch& batch, const vk::BufferBinding* proj_bf16,
                                       vk::BufferBinding canvas_f32, vk::BufferBinding wsum_f32,
                                       const vk::BufferBinding* prev_ov_f32, const vk::BufferBinding* out_rgba_u32,
                                       const VaeUnpatchBlendParams& p) {
  const VaeUnpatchBlendPush pc{
      std::uint32_t(p.mode),       std::uint32_t(p.tile_row_off), std::uint32_t(p.proj_dim),
      std::uint32_t(p.ratio_t),    std::uint32_t(p.patch_size),   std::uint32_t(p.th_lat),
      std::uint32_t(p.tw_lat),     std::uint32_t(p.py0),          std::uint32_t(p.px0),
      std::uint32_t(p.h),          std::uint32_t(p.w),            std::uint32_t(p.oy_prev),
      std::uint32_t(p.oy_next),    std::uint32_t(p.ox_prev),      std::uint32_t(p.ox_next),
      std::uint32_t(p.part0),      std::uint32_t(p.part1),        std::uint32_t(p.f0_base),
      std::uint32_t(p.f1_base),    std::uint32_t(p.dst_off),
  };
  std::size_t work = 0;
  if (p.mode == 0) {
    work = std::size_t(p.th_lat * p.patch_size) * std::size_t(p.tw_lat * p.patch_size);
  } else if (p.mode == 2) {
    work = std::size_t(p.h) * std::size_t(p.w);
  } else {
    work = std::size_t(p.part0) * std::size_t(p.h) * std::size_t(p.w);
  }
  if (work == 0) return;
  const vk::BufferBinding dum = dummy_binding();
  const std::array<vk::BufferBinding, 5> bindings = {{
      proj_bf16 ? *proj_bf16 : dum,
      canvas_f32,
      wsum_f32,
      prev_ov_f32 ? *prev_ov_f32 : dum,
      out_rgba_u32 ? *out_rgba_u32 : dum,
  }};
  batch.track(&vae_unpatch_blend_);
  vae_unpatch_blend_.record_dispatch(batch.cmd(), bindings, clamped_grid_1d(work, 256u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_convrot256_bf16(vk::Batch& batch, vk::BufferBinding x_bf16, vk::BufferBinding y_bf16, int rows,
                                     int cols) {
  if (rows <= 0 || cols <= 0) return;
  if ((cols % 256) != 0) throw std::invalid_argument("vk_ops::convrot256_bf16: cols must be a multiple of 256");
  const std::size_t bytes = std::size_t(rows) * std::size_t(cols) * sizeof(std::uint16_t);
  require_bytes(x_bf16, bytes, "convrot256_bf16", "x");
  require_bytes(y_bf16, bytes, "convrot256_bf16", "y");
  const ConvrotPush pc{rows, cols};
  const std::array<vk::BufferBinding, 2> bindings = {{x_bf16, y_bf16}};
  batch.track(&convrot256_bf16_);
  convrot256_bf16_.record_dispatch(batch.cmd(), bindings, div_up_u32(static_cast<std::uint32_t>(cols / 256), 4u),
                                   static_cast<std::uint32_t>(rows), 1u, &pc, sizeof(pc));
}

void Kernels::record_conv1d_f32(vk::Batch& batch, vk::BufferBinding in, vk::BufferBinding weight,
                                const vk::BufferBinding* bias, vk::BufferBinding out, const Conv1dParams& p) {
  if (p.streams < 0 || p.in_rows < 0 || p.in_c < 0 || p.out_rows < 0 || p.out_c < 0 || p.taps <= 0 || p.stride <= 0 ||
      p.dil <= 0) {
    throw std::invalid_argument("vk_ops::conv1d_f32: invalid dims");
  }
  const std::size_t total =
      (p.mode == 2) ? (std::size_t(p.streams) * std::size_t(p.out_rows))
                    : (std::size_t(p.streams) * std::size_t(p.out_rows) * std::size_t(p.out_c));
  if (total == 0) return;
  require_bytes(in, std::size_t(p.streams) * std::size_t(p.in_rows) * std::size_t(p.in_c) * sizeof(float),
                "conv1d_f32", "in");
  const std::size_t w_elems =
      (p.mode == 2) ? (std::size_t(p.in_c) * std::size_t(p.taps))
                    : (std::size_t(p.out_c) * std::size_t(p.in_c) * std::size_t(p.taps));
  require_bytes(weight, w_elems * sizeof(float), "conv1d_f32", "weight");
  if (bias) require_bytes(*bias, std::size_t(p.mode == 2 ? 1 : p.out_c) * sizeof(float), "conv1d_f32", "bias");
  require_bytes(out, total * sizeof(float), "conv1d_f32", "out");
  const Conv1dPush pc{p.streams, p.in_rows, p.in_c, p.out_rows, p.out_c, p.taps,
                      p.stride, p.dil, p.pad, p.mode, p.add_out ? 1 : 0, bias ? 1 : 0};
  const std::array<vk::BufferBinding, 4> bindings = {{in, weight, bias ? *bias : dummy_binding(), out}};
  batch.track(&conv1d_f32_);
  if (p.mode == 2) {
    conv1d_f32_.record_dispatch(batch.cmd(), bindings, div_up_u32(static_cast<std::uint32_t>(total), 256u), 1u, 1u, &pc,
                                sizeof(pc));
  } else if (p.mode == 0) {
    conv1d_f32_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(p.out_c), 64u),
                                div_up_u32(std::uint32_t(p.out_rows), 64u), std::uint32_t(p.streams), &pc, sizeof(pc));
  } else {
    const std::uint32_t t_per_phase = div_up_u32(std::uint32_t(p.out_rows), std::uint32_t(p.stride));
    conv1d_f32_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(p.out_c), 64u),
                                div_up_u32(t_per_phase, 64u), std::uint32_t(p.streams * p.stride), &pc, sizeof(pc));
  }
}

void Kernels::record_alias_free_snake_f32(vk::Batch& batch, vk::BufferBinding in, vk::BufferBinding up_filter,
                                          vk::BufferBinding down_filter, vk::BufferBinding alpha,
                                          vk::BufferBinding inv_beta, vk::BufferBinding out, int streams, int rows,
                                          int cols) {
  if (streams < 0 || rows < 0 || cols < 0) throw std::invalid_argument("vk_ops::alias_free_snake_f32: negative dim");
  const std::size_t total = std::size_t(streams) * std::size_t(rows) * std::size_t(cols);
  if (total == 0) return;
  require_bytes(in, total * sizeof(float), "alias_free_snake_f32", "in");
  require_bytes(up_filter, 12u * sizeof(float), "alias_free_snake_f32", "up_filter");
  require_bytes(down_filter, 12u * sizeof(float), "alias_free_snake_f32", "down_filter");
  require_bytes(alpha, std::size_t(cols) * sizeof(float), "alias_free_snake_f32", "alpha");
  require_bytes(inv_beta, std::size_t(cols) * sizeof(float), "alias_free_snake_f32", "inv_beta");
  require_bytes(out, total * sizeof(float), "alias_free_snake_f32", "out");
  const SnakePush pc{streams, rows, cols};
  const std::array<vk::BufferBinding, 6> bindings = {{in, up_filter, down_filter, alpha, inv_beta, out}};
  batch.track(&alias_free_snake_f32_);
  alias_free_snake_f32_.record_dispatch(batch.cmd(), bindings, div_up_u32(std::uint32_t(cols), 32u),
                                        clamped_grid_1d(std::size_t(rows), 8u), std::uint32_t(streams), &pc,
                                        sizeof(pc));
}

void Kernels::record_audio_unnorm_f32(vk::Batch& batch, vk::BufferBinding src_cst, vk::BufferBinding mean,
                                      vk::BufferBinding stddev, vk::BufferBinding dst_stc, int streams, int steps,
                                      int channels) {
  if (streams < 0 || steps < 0 || channels < 0) throw std::invalid_argument("vk_ops::audio_unnorm_f32: negative dim");
  const std::size_t total = std::size_t(streams) * std::size_t(steps) * std::size_t(channels);
  if (total == 0) return;
  require_bytes(src_cst, total * sizeof(float), "audio_unnorm_f32", "src");
  require_bytes(mean, std::size_t(channels) * sizeof(float), "audio_unnorm_f32", "mean");
  require_bytes(stddev, std::size_t(channels) * sizeof(float), "audio_unnorm_f32", "stddev");
  require_bytes(dst_stc, total * sizeof(float), "audio_unnorm_f32", "dst");
  const AudioEltPush pc{static_cast<std::int32_t>(total), streams, steps, channels, 1.0f, 0};
  const std::array<vk::BufferBinding, 4> bindings = {{src_cst, mean, stddev, dst_stc}};
  batch.track(&audio_elt_f32_);
  audio_elt_f32_.record_dispatch(batch.cmd(), bindings, clamped_grid_1d(total, 64u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_audio_add_f32(vk::Batch& batch, vk::BufferBinding src, vk::BufferBinding dst, std::size_t count) {
  if (count == 0) return;
  require_bytes(src, count * sizeof(float), "audio_add_f32", "src");
  require_bytes(dst, count * sizeof(float), "audio_add_f32", "dst");
  const AudioEltPush pc{static_cast<std::int32_t>(count), 1, 1, 1, 1.0f, 1};
  const std::array<vk::BufferBinding, 4> bindings = {{src, dummy_binding(), dummy_binding(), dst}};
  batch.track(&audio_elt_f32_);
  audio_elt_f32_.record_dispatch(batch.cmd(), bindings, clamped_grid_1d(count, 64u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_audio_scale_f32(vk::Batch& batch, vk::BufferBinding src, vk::BufferBinding dst, std::size_t count,
                                     float scale) {
  if (count == 0) return;
  require_bytes(src, count * sizeof(float), "audio_scale_f32", "src");
  require_bytes(dst, count * sizeof(float), "audio_scale_f32", "dst");
  const AudioEltPush pc{static_cast<std::int32_t>(count), 1, 1, 1, scale, 2};
  const std::array<vk::BufferBinding, 4> bindings = {{src, dummy_binding(), dummy_binding(), dst}};
  batch.track(&audio_elt_f32_);
  audio_elt_f32_.record_dispatch(batch.cmd(), bindings, clamped_grid_1d(count, 64u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_audio_snake1d_f32(vk::Batch& batch, vk::BufferBinding src, vk::BufferBinding alpha,
                                       vk::BufferBinding dst, int streams, int rows, int channels) {
  if (streams < 0 || rows < 0 || channels < 0) throw std::invalid_argument("vk_ops::audio_snake1d_f32: negative dim");
  const std::size_t total = std::size_t(streams) * std::size_t(rows) * std::size_t(channels);
  if (total == 0) return;
  require_bytes(src, total * sizeof(float), "audio_snake1d_f32", "src");
  require_bytes(alpha, std::size_t(channels) * sizeof(float), "audio_snake1d_f32", "alpha");
  require_bytes(dst, total * sizeof(float), "audio_snake1d_f32", "dst");
  const AudioEltPush pc{static_cast<std::int32_t>(total), streams, rows, channels, 1.0f, 3};
  const std::array<vk::BufferBinding, 4> bindings = {{src, alpha, dummy_binding(), dst}};
  batch.track(&audio_elt_f32_);
  audio_elt_f32_.record_dispatch(batch.cmd(), bindings, clamped_grid_1d(total, 64u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::record_audio_norm_f32(vk::Batch& batch, vk::BufferBinding src_stc, vk::BufferBinding mean,
                                    vk::BufferBinding stddev, vk::BufferBinding dst_cst, int streams, int steps,
                                    int channels) {
  if (streams < 0 || steps < 0 || channels < 0) throw std::invalid_argument("vk_ops::audio_norm_f32: negative dim");
  const std::size_t total = std::size_t(streams) * std::size_t(steps) * std::size_t(channels);
  if (total == 0) return;
  require_bytes(src_stc, total * sizeof(float), "audio_norm_f32", "src");
  require_bytes(mean, std::size_t(channels) * sizeof(float), "audio_norm_f32", "mean");
  require_bytes(stddev, std::size_t(channels) * sizeof(float), "audio_norm_f32", "stddev");
  require_bytes(dst_cst, total * sizeof(float), "audio_norm_f32", "dst");
  const AudioEltPush pc{static_cast<std::int32_t>(total), streams, steps, channels, 1.0f, 4};
  const std::array<vk::BufferBinding, 4> bindings = {{src_stc, mean, stddev, dst_cst}};
  batch.track(&audio_elt_f32_);
  audio_elt_f32_.record_dispatch(batch.cmd(), bindings, clamped_grid_1d(total, 64u), 1u, 1u, &pc, sizeof(pc));
}

void Kernels::gemm_bf16(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b, const vk::Buffer* bias,
                        vk::Buffer& c, int m, int n, int k) {
  vk::Batch batch(ctx);
  const auto bias_b = bias ? std::optional<vk::BufferBinding>(whole(*bias)) : std::nullopt;
  record_gemm_bf16(batch, whole(a), whole(b), bias_b ? &*bias_b : nullptr, whole(c), m, n, k);
  batch.submit();
}

void Kernels::gemm_int8(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b_i8, const vk::Buffer& scale,
                        const vk::Buffer* bias, vk::Buffer& c, int m, int n, int k) {
  vk::Batch batch(ctx);
  const auto bias_b = bias ? std::optional<vk::BufferBinding>(whole(*bias)) : std::nullopt;
  record_gemm_int8(batch, whole(a), whole(b_i8), whole(scale), bias_b ? &*bias_b : nullptr, whole(c), m, n, k);
  batch.submit();
}

void Kernels::gemm_int8_coop(vk::Context& ctx, const vk::Buffer& a_i8, const vk::Buffer& b_i8,
                             const vk::Buffer& act_scale, const vk::Buffer& w_scale, const vk::Buffer* bias,
                             vk::Buffer& c, int m, int n, int k) {
  vk::Batch batch(ctx);
  const auto bias_b = bias ? std::optional<vk::BufferBinding>(whole(*bias)) : std::nullopt;
  record_gemm_int8_coop(batch, whole(a_i8), whole(b_i8), whole(act_scale), whole(w_scale),
                        bias_b ? &*bias_b : nullptr, whole(c), m, n, k);
  batch.submit();
}

void Kernels::gemm_int4(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b_i4, const vk::Buffer& scale,
                        const vk::Buffer* bias, vk::Buffer& c, int m, int n, int k, int group_size) {
  vk::Batch batch(ctx);
  const auto bias_b = bias ? std::optional<vk::BufferBinding>(whole(*bias)) : std::nullopt;
  record_gemm_int4(batch, whole(a), whole(b_i4), whole(scale), bias_b ? &*bias_b : nullptr, whole(c), m, n, k,
                   group_size);
  batch.submit();
}

void Kernels::gemm_nvfp4(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b_fp4, const vk::Buffer& block_scale,
                         float global_scale, const vk::Buffer* bias, vk::Buffer& c, int m, int n, int k) {
  vk::Batch batch(ctx);
  const auto bias_b = bias ? std::optional<vk::BufferBinding>(whole(*bias)) : std::nullopt;
  record_gemm_nvfp4(batch, whole(a), whole(b_fp4), whole(block_scale), global_scale, bias_b ? &*bias_b : nullptr,
                    whole(c), m, n, k);
  batch.submit();
}

void Kernels::gemm_fp16(vk::Context& ctx, const vk::Buffer& a, const vk::Buffer& b, const vk::Buffer* bias,
                        vk::Buffer& c, int m, int n, int k, bool allow_coop_mat) {
  vk::Batch batch(ctx);
  const auto bias_b = bias ? std::optional<vk::BufferBinding>(whole(*bias)) : std::nullopt;
  record_gemm_fp16(batch, whole(a), whole(b), bias_b ? &*bias_b : nullptr, whole(c), m, n, k, allow_coop_mat);
  batch.submit();
}

void Kernels::rmsnorm_bf16(vk::Context& ctx, const vk::Buffer& x, const vk::Buffer* weight, const vk::Buffer* shift,
                           const vk::Buffer* scale, const vk::Buffer* residual, const vk::Buffer* gate,
                           vk::Buffer& out, int rows, int cols, float eps) {
  vk::Batch batch(ctx);
  const auto wb = weight ? std::optional<vk::BufferBinding>(whole(*weight)) : std::nullopt;
  const auto shb = shift ? std::optional<vk::BufferBinding>(whole(*shift)) : std::nullopt;
  const auto scb = scale ? std::optional<vk::BufferBinding>(whole(*scale)) : std::nullopt;
  const auto rb = residual ? std::optional<vk::BufferBinding>(whole(*residual)) : std::nullopt;
  const auto gb = gate ? std::optional<vk::BufferBinding>(whole(*gate)) : std::nullopt;
  record_rmsnorm_bf16(batch, whole(x), wb ? &*wb : nullptr, shb ? &*shb : nullptr, scb ? &*scb : nullptr,
                      rb ? &*rb : nullptr, gb ? &*gb : nullptr, whole(out), rows, cols, eps);
  batch.submit();
}

void Kernels::swiglu_bf16(vk::Context& ctx, const vk::Buffer& gate_up, vk::Buffer& out, int rows, int cols) {
  vk::Batch batch(ctx);
  record_swiglu_bf16(batch, whole(gate_up), whole(out), rows, cols);
  batch.submit();
}

void Kernels::gelu_tanh_bf16(vk::Context& ctx, vk::Buffer& x, std::size_t count) {
  vk::Batch batch(ctx);
  record_gelu_tanh_bf16(batch, whole(x), count);
  batch.submit();
}

void Kernels::add_bf16(vk::Context& ctx, vk::Buffer& dst, const vk::Buffer& src, std::size_t count) {
  vk::Batch batch(ctx);
  record_add_bf16(batch, whole(dst), whole(src), count);
  batch.submit();
}

void Kernels::rope_neox_bf16(vk::Context& ctx, vk::Buffer& q, vk::Buffer* k, int tokens, int q_heads, int kv_heads,
                             const RopeParams& params, int q_row_stride, int k_row_stride) {
  vk::Batch batch(ctx);
  const auto kb = k ? std::optional<vk::BufferBinding>(whole(*k)) : std::nullopt;
  record_rope_neox_bf16(batch, whole(q), kb ? &*kb : nullptr, tokens, q_heads, kv_heads, params, q_row_stride,
                        k_row_stride);
  batch.submit();
}

void Kernels::attn_bf16(vk::Context& ctx, const vk::Buffer& q, const vk::Buffer& k, const vk::Buffer& v,
                        vk::Buffer& out, const AttnParams& params) {
  vk::Batch batch(ctx);
  record_attn_bf16(batch, whole(q), whole(k), whole(v), whole(out), params);
  batch.submit();
}

}
