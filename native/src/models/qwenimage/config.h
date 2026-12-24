#pragma once

// QwenImage-2.1 family constants.
//
// Transcribed from the released checkpoint distribution:
//   - transformer/config.json of qwen-image-2.1 (official arch constants)
//   - the 649-tensor safetensors key inventory read off the streamed file header
//   - vae/config.json of AutoencoderKLQwenImage21 (latent normalization stats)
//
// Everything here is plain data; no engine or CUDA includes. The family deliberately keeps its own
// constant set instead of borrowing zimage/h3/wan_vae ones: the shape axes differ from every other
// family in the repo, and the loading approach follows the h3-style load skeleton.

#include <array>
#include <cstddef>
#include <cstdint>

namespace tela::models::qwenimage {

// ---- DiT architecture ---------------------------------------------------------------
inline constexpr int k_dit_dim = 4096;           // hidden dim = 32 heads x 128 head_dim
inline constexpr int k_dit_heads = 32;
inline constexpr int k_dit_head_dim = 128;
inline constexpr int k_dit_layers = 32;          // single-stream blocks
inline constexpr int k_dit_mlp_ratio = 3;        // ffn = ratio * dim = 12288
inline constexpr int k_dit_latent_in = 64;       // patch_size 1 <-> z_dim 64 straight through
inline constexpr int k_dit_ctx_dim = 4096;       // context_in_dim (txt tower width)
inline constexpr int k_dit_timestep_dim = 256;   // timestep_embedder linear_1 in-channels
inline constexpr int k_dit_modulation_rows = 4 * k_dit_dim;  // modulation.1 [16384, 4096]
inline constexpr int k_quant_group = 256;        // comfy_quant convrot_groupsize (all 192 trunks)

// Quantized-trunk key stems inside one transformer block (ComfyUI fused layout).
// Each trunk carries the triple: <stem>.weight I8 / <stem>.weight_scale F32[rows,1] / <stem>.comfy_quant U8.
inline constexpr std::array<const char*, 4> k_attn_trunks{"attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0"};
inline constexpr const char* k_gate_up_stem = "img_mlp.gate_up";  // fused [2*ffn, dim], whole-slot mount
inline constexpr const char* k_down_stem = "img_mlp.out";         // [dim, ffn]

// Root-level BF16 tensors (9 entries; dit-keys.tsv idx 0..5 + 646..648).
inline constexpr std::array<const char*, 9> k_root_keys{
    "img_in.weight",
    "modulation.1.weight",
    "norm_out.linear.weight",
    "proj_out.weight",
    "time_text_embed.timestep_embedder.linear_1.weight",
    "time_text_embed.timestep_embedder.linear_2.weight",
    "txt_in.in_layer.weight",
    "txt_in.out_layer.weight",
    "txt_in.text_norm.weight",
};

struct QiDitArch {
  int dim = 0;
  int layers = 0;
  int ffn = 0;             // == mlp_ratio * dim on the released checkpoint
  int latent_in = 0;
  int ctx_dim = 0;
  int timestep_dim = 0;
  int modulation_rows = 0;
  bool valid() const {
    return dim >= k_quant_group && (dim % k_quant_group) == 0 && layers > 0 && ffn > 0 && latent_in > 0 &&
           ctx_dim > 0 && timestep_dim > 0 && modulation_rows > 0;
  }
};

// Total expected tensor universe for an arch: 20 keys per block (6 quant trunks x 3 aux + norm_q +
// norm_k ... i.e. 4 attn trunks + gate_up + down = 6 trunks x3 = 18, plus 2 BF16 norms) + 9 roots.
constexpr int expected_key_count(const QiDitArch& a) { return a.layers * 20 + 9; }

// ---- VAE architecture (AutoencoderKLQwenImage21 decoder-only face) -------------------
inline constexpr int k_vae_z_dim = 64;                       // config z_dim
inline constexpr int k_vae_dec_base = 144;                   // decoder_base_dim
inline constexpr std::array<int, 5> k_vae_dim_mult{1, 2, 4, 8, 8};
inline constexpr int k_vae_levels = 5;                       // decoder.upsamples.{0..4}
inline constexpr int k_vae_res_blocks = 3;                   // residual sub-blocks per level (measured)
// Per-level structure flags, measured off the released VAE safetensors header census.
//   resample  : stages 0..3 present, stage 4 absent.
//   time_conv : stages 0..2 ONLY. Upsample stage 3 carries a resample conv but no
//               time_embedder.time_conv pair. Observed fact of this checkpoint -- config.json's
//               temperal_* flags do not predict it. The inventory check is a full bidirectional
//               set equality, so any drift fails loudly instead of mis-loading silently.
inline constexpr std::array<bool, k_vae_levels> k_vae_has_resample{{true, true, true, true, false}};
inline constexpr std::array<bool, k_vae_levels> k_vae_has_time_conv{{true, true, true, false, false}};
inline constexpr int k_vae_resample_levels = 4;              // count of leading levels with resample
inline constexpr int k_vae_spatial_scale = 16;               // scale_factor_spatial (= 2^4 resamples)
inline constexpr int k_vae_out_channels = 4;                 // decoder.head.2 out-channels (config out_channels)
inline constexpr int k_vae_mid_channels = k_vae_dec_base * k_vae_dim_mult[3];  // 1152

// Latent normalization stats, transcribed from the released vae/config.json
// (latents_mean / latents_std, 64 entries each). Hard-coded following the wan_vae precedent
// (k_latent_mean/k_latent_std in models/wan_vae/wan_vae.h): the shipped checkpoint stores no
// stats tensors, so the values are pinned to the released distribution.
inline constexpr std::array<float, 64> k_vae_latent_mean = {
    0.5126f, 0.7721f, -0.0631f, 1.3506f, -0.7855f, -2.1025f, -0.3458f, 1.3722f,
    1.8873f, -1.7177f, -0.651f, 0.2732f, 0.7562f, -0.6163f, -1.0277f, 3.8363f,
    2.021f, 0.0472f, 0.932f, 2.0087f, 2.4954f, -0.1391f, -1.4249f, 1.8464f,
    -0.5236f, 1.2826f, 3.7046f, -1.3035f, 2.7286f, -1.4518f, -1.9036f, -1.9955f,
    -0.0342f, -1.0265f, -0.7636f, 3.0555f, 0.0746f, -3.0751f, -0.1076f, 1.7376f,
    -1.0914f, -1.9435f, -0.2784f, -1.368f, 0.4809f, -0.4433f, 0.3764f, 0.5729f,
    -2.0595f, 1.096f, -1.326f, -2.0211f, -5.0179f, 0.5275f, 4.0162f, 1.8505f,
    0.3026f, 1.9373f, 1.4937f, 0.2632f, 0.5547f, -1.7121f, -0.1562f, 0.0304f,
};
inline constexpr std::array<float, 64> k_vae_latent_std = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.791f,
    3.0785f, 3.65f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.732f, 5.0756f,
    3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
    3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.283f, 3.5694f, 4.2467f,
    3.9037f, 3.2947f, 5.077f, 3.5075f, 3.27f, 3.4767f, 2.8063f, 5.1125f,
    3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
    3.9624f, 4.0168f, 3.5643f, 4.055f, 5.5614f, 4.2963f, 4.408f, 3.4959f,
    3.8747f, 3.7608f, 3.5735f, 3.149f, 3.7662f, 3.6746f, 3.4563f, 3.8161f,
};

struct QiVaeConfig {
  int z_dim = k_vae_z_dim;
  int dec_base = k_vae_dec_base;
  int levels = k_vae_levels;
  int res_blocks = k_vae_res_blocks;
  int resample_levels = k_vae_resample_levels;
  int spatial_scale = k_vae_spatial_scale;
  int out_channels = k_vae_out_channels;
  std::array<bool, k_vae_levels> has_resample = k_vae_has_resample;
  std::array<bool, k_vae_levels> has_time_conv = k_vae_has_time_conv;
  // Channel width of upsampler level s = dec_base * dim_mult reversed against the measured key
  // table: levels 0..4 run 1152 / 1152 / 576 / 288 / 144 (= mult[4],mult[3],mult[2],mult[1],mult[0]).
  constexpr int level_channels(int s) const {
    if (s < 0 || s >= levels) return 0;
    return dec_base * k_vae_dim_mult[static_cast<std::size_t>(levels - 1 - s)];
  }
  constexpr int mid_channels() const { return dec_base * k_vae_dim_mult[3]; }
  constexpr int head_channels() const { return dec_base * k_vae_dim_mult[0]; }
  constexpr bool valid() const {
    return z_dim > 0 && dec_base > 0 && levels == k_vae_levels && res_blocks == k_vae_res_blocks &&
           resample_levels == k_vae_resample_levels && spatial_scale == k_vae_spatial_scale &&
           out_channels == k_vae_out_channels;
  }
};

// ---- Engine-face sampling defaults --------------------------------------------------------------------
// Both constants transcribe the end-to-end posture pinned by tests/cpu/qwenimage_e2e_probe.cpp:
// 40 flow-match steps at the default grid, and the date-literal seed 20261220 for the
// deterministic init draw. Honesty note, verbatim from that gate:
// torch rand_tensor parity is NOT claimed -- distribution identity only (standard normal, host-side
// mt19937), so "same seed same params" comparisons are made between NATIVE paths, never vs HF GT.
inline constexpr int k_default_steps = 40;
inline constexpr std::uint64_t k_default_seed = 20261220ull;

}  // namespace tela::models::qwenimage