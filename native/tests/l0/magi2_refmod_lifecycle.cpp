#include "common/gpu_support.h"
#include "common/l0_harness.h"
#include "common/test_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "gpu/profile.h"
#include "models/common/refmod.h"
#include "models/magi2/config.h"
#include "models/magi2/options.h"
#include "models/magi2/pipeline.h"
#include "tela/engine.h"

#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numbers>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::models::magi2;
namespace fs = std::filesystem;
using check::require;
using tela::test::l0::cosine;
using tela::test::l0::max_abs;
using tela::test::l0::rel_l2;
using tela::test::l0::to_f64;
using tela::test::l0::VramScope;

Config make_mini_dit_config() {
  Config c{};
  c.num_layers = 4;
  c.hidden = 768;
  c.head_dim = 128;
  c.q_heads = 8;
  c.kv_heads = 2;
  c.video_in_channels = 48;
  c.audio_in_channels = 64;
  c.text_in_channels = 5120;
  c.intermediate_size = 256;
  c.mm_layers = {0, 3, -1, -1};
  c.mm_layer_count = 2;
  c.use_multimodal_rope = true;
  c.mhc_streams = 4;
  c.moe_heads = 2;
  c.moe_experts = 8;
  c.moe_top_k = 2;
  c.moe_route_scale = 5.16f;
  c.moe_first_layer = 1;
  c.moe_last_layer = 2;
  c.expert_intermediate = 256;
  c.shared_intermediate = 256;
  c.modality_intermediate = 256;
  c.split_merge_intermediate = 512;
  validate(c);
  return c;
}

float det_val(std::uint64_t seed, std::size_t idx, float scale) noexcept {
  std::uint64_t x = seed ^ (static_cast<std::uint64_t>(idx) * 0x9E3779B97F4A7C15ULL);
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  x ^= x >> 31;
  const double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
  return static_cast<float>((u * 2.0 - 1.0) * scale);
}

void write_file_bytes(const fs::path& path, const void* data, std::size_t size) {
  std::FILE* fp = os::open_file_write(path);
  require(fp != nullptr, "open file for write: " + parse::utf8_from_path(path));
  require(std::fwrite(data, 1, size, fp) == size, "fwrite failed: " + parse::utf8_from_path(path));
  require(std::fclose(fp) == 0, "fclose failed: " + parse::utf8_from_path(path));
}

void write_wav_stereo_s16(const fs::path& path, std::span<const float> stereo_interleaved, int sample_rate) {
  const std::uint32_t num_samples = static_cast<std::uint32_t>(stereo_interleaved.size());
  const std::uint32_t data_bytes = num_samples * 2u;
  const std::uint32_t riff_size = 36u + data_bytes;
  const std::uint16_t channels = 2u;
  const std::uint16_t bits_per_sample = 16u;
  const std::uint32_t byte_rate = static_cast<std::uint32_t>(sample_rate) * channels * (bits_per_sample / 8u);
  const std::uint16_t block_align = channels * (bits_per_sample / 8u);

  std::vector<std::uint8_t> buf(44u + data_bytes);
  auto put_u16 = [&](std::size_t off, std::uint16_t v) { std::memcpy(buf.data() + off, &v, 2); };
  auto put_u32 = [&](std::size_t off, std::uint32_t v) { std::memcpy(buf.data() + off, &v, 4); };
  std::memcpy(buf.data() + 0, "RIFF", 4);
  put_u32(4, riff_size);
  std::memcpy(buf.data() + 8, "WAVEfmt ", 8);
  put_u32(16, 16u);
  put_u16(20, 1u);
  put_u16(22, channels);
  put_u32(24, static_cast<std::uint32_t>(sample_rate));
  put_u32(28, byte_rate);
  put_u16(32, block_align);
  put_u16(34, bits_per_sample);
  std::memcpy(buf.data() + 36, "data", 4);
  put_u32(40, data_bytes);
  for (std::size_t i = 0; i < stereo_interleaved.size(); ++i) {
    const float clamped = std::clamp(stereo_interleaved[i], -1.0f, 1.0f);
    const auto s16 = static_cast<std::int16_t>(std::lrint(static_cast<double>(clamped) * 32767.0));
    std::memcpy(buf.data() + 44u + i * 2u, &s16, 2);
  }
  write_file_bytes(path, buf.data(), buf.size());
}

fs::path build_mini_dit_checkpoint(const fs::path& dir, const Config& c) {
  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> views;
  std::uint64_t seq = 200;

  auto add_f32 = [&](const std::string& name, std::vector<std::int64_t> shape, float scale, float offset = 0.0f) {
    const std::uint64_t s = seq++;
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> buf(n * sizeof(float));
    auto* f = reinterpret_cast<float*>(buf.data());
    for (std::size_t i = 0; i < n; ++i) f[i] = offset + det_val(s, i, scale);
    const std::byte* p = buf.data();
    const std::size_t b = buf.size();
    store.push_back(std::move(buf));
    views.emplace_back(name, TensorView{Dtype::f32, std::move(shape), p, b});
  };

  auto add_bf16 = [&](const std::string& name, std::vector<std::int64_t> shape, float scale) {
    const std::uint64_t s = seq++;
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> buf(n * sizeof(std::uint16_t));
    auto* u = reinterpret_cast<std::uint16_t*>(buf.data());
    for (std::size_t i = 0; i < n; ++i) u[i] = bf16::from_f32(det_val(s, i, scale));
    const std::byte* p = buf.data();
    const std::size_t b = buf.size();
    store.push_back(std::move(buf));
    views.emplace_back(name, TensorView{Dtype::bf16, std::move(shape), p, b});
  };

  const int mhc = c.mhc_dim();
  add_f32("pre_adapter.video_embedder.weight", {mhc, c.video_in_channels}, 0.04f);
  add_f32("pre_adapter.video_embedder.bias", {mhc}, 0.01f);
  add_f32("pre_adapter.audio_embedder.weight", {mhc, c.audio_in_channels}, 0.04f);
  add_f32("pre_adapter.audio_embedder.bias", {mhc}, 0.01f);
  add_f32("pre_adapter.text_embedder.weight", {mhc, c.text_in_channels}, 0.01f);
  add_f32("pre_adapter.text_embedder.bias", {mhc}, 0.01f);
  add_f32("post_adapter.final_linear_video.weight", {c.video_in_channels, mhc}, 0.02f);
  add_f32("post_adapter.final_linear_audio.weight", {c.audio_in_channels, mhc}, 0.02f);

  for (int l = 0; l < c.num_layers; ++l) {
    const std::string p = "block.layers." + std::to_string(l) + ".";
    const int ma = c.attn_modalities(l);
    add_f32(p + "attention.pre_norm.weight", {ma * c.hidden}, 0.1f, 1.0f);
    add_f32(p + "attention.linear_g.weight", {ma * c.q_heads, c.hidden}, 0.02f);
    add_f32(p + "attention.q_norm.weight", {ma * c.head_dim}, 0.1f, 1.0f);
    add_f32(p + "attention.k_norm.weight", {ma * c.head_dim}, 0.1f, 1.0f);
    add_f32(p + "attention.sinks", {c.q_heads}, 0.3f, -0.5f);
    add_f32(p + "mhc_attn.proj.weight", {ma * 24, mhc}, 0.01f);
    add_f32(p + "mhc_attn.bias", {24}, 0.05f);
    add_f32(p + "mhc_mlp.proj.weight", {ma * 24, mhc}, 0.01f);
    add_f32(p + "mhc_mlp.bias", {24}, 0.05f);
    add_f32(p + "mlp.pre_norm.weight", {3 * c.hidden}, 0.1f, 1.0f);

    add_bf16(p + "attention.linear_qkv.weight", {ma * c.qkv_rows(), c.hidden}, 0.008f);
    add_bf16(p + "attention.linear_proj.weight", {ma * c.hidden, c.q_dim()}, 0.008f);

    if (!c.is_moe_layer(l)) {
      add_bf16(p + "mlp.gate_up_proj.weight", {3 * 2 * c.intermediate_size, c.hidden}, 0.008f);
      add_bf16(p + "mlp.down_proj.weight", {3 * c.hidden, c.intermediate_size}, 0.008f);
    } else {
      add_bf16(p + "mlp.split_linear.weight", {c.split_merge_intermediate, c.hidden}, 0.008f);
      add_bf16(p + "mlp.merge_linear.weight", {c.hidden, c.split_merge_intermediate}, 0.008f);
      add_bf16(p + "mlp.shared_gate_up_proj.weight", {2 * c.shared_intermediate, c.hidden}, 0.008f);
      add_bf16(p + "mlp.shared_down_proj.weight", {c.hidden, c.shared_intermediate}, 0.008f);
      add_bf16(p + "mlp.modality_gate_up_proj.weight", {3 * 2 * c.modality_intermediate, c.hidden}, 0.008f);
      add_bf16(p + "mlp.modality_down_proj.weight", {3 * c.hidden, c.modality_intermediate}, 0.008f);
      add_f32(p + "mlp.moe_mlp.router.weight", {c.moe_total_experts(), c.moe_d_head()}, 0.05f);
      {
        std::vector<std::byte> rb_buf(static_cast<std::size_t>(c.moe_total_experts()) * sizeof(float));
        auto* rbf = reinterpret_cast<float*>(rb_buf.data());
        for (int idx = 0; idx < c.moe_total_experts(); ++idx) {
          const int e = idx % c.moe_experts;
          rbf[idx] = (e < c.moe_top_k ? 5.0f : -5.0f) + det_val(seq, static_cast<std::size_t>(idx), 0.05f);
        }
        ++seq;
        const std::byte* rp = rb_buf.data();
        const std::size_t rbytes = rb_buf.size();
        store.push_back(std::move(rb_buf));
        views.emplace_back(p + "mlp.moe_mlp.router.expert_bias",
                           TensorView{Dtype::f32, {c.moe_total_experts()}, rp, rbytes});
      }
      add_bf16(p + "mlp.moe_mlp.W_gate_up.weight", {c.moe_total_experts(), 2 * c.expert_intermediate, c.moe_d_head()},
               0.01f);
      add_bf16(p + "mlp.moe_mlp.W_down.weight", {c.moe_total_experts(), c.moe_d_head(), c.expert_intermediate}, 0.01f);
    }
  }

  fs::create_directories(dir);
  const nlohmann::json cfg_json = {
      {"arch_config",
       {
           {"num_layers", c.num_layers},
           {"hidden_size", c.hidden},
           {"head_dim", c.head_dim},
           {"num_heads_q", c.q_heads},
           {"num_heads_kv", c.kv_heads},
           {"video_in_channels", c.video_in_channels},
           {"audio_in_channels", c.audio_in_channels},
           {"text_in_channels", c.text_in_channels},
           {"intermediate_size", c.intermediate_size},
           {"use_multimodal_rope", c.use_multimodal_rope},
           {"mm_layers", {0, 3}},
           {"mhc_config", {{"num_stream", c.mhc_streams}}},
           {"moe_config",
            {
                {"num_experts", c.moe_experts},
                {"top_k", c.moe_top_k},
                {"route_scale", c.moe_route_scale},
                {"num_heads", c.moe_heads},
                {"expert_intermediate_size", c.expert_intermediate},
                {"shared_expert_intermediate_size", c.shared_intermediate},
                {"modality_specific_expert_intermediate_size", c.modality_intermediate},
                {"split_merge_intermediate_size", c.split_merge_intermediate},
                {"moe_layers", {1, 2}},
            }},
       }},
  };
  const std::string cfg_text = cfg_json.dump(2) + "\n";
  write_file_bytes(dir / "config.json", cfg_text.data(), cfg_text.size());
  write_safetensors(dir / "model.safetensors", views);
  return dir / "model.safetensors";
}

fs::path build_mini_qwen35_checkpoint(const fs::path& dir, int hidden, bool with_vision = true) {
  fs::create_directories(dir);
  auto utf8_cp = [](std::int32_t cp) {
    std::string out;
    if (cp < 0x80) {
      out.push_back(static_cast<char>(cp));
    } else {
      out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
  };
  std::array<std::string, 256> b2s;
  std::int32_t next_cp = 256;
  for (int b = 0; b < 256; ++b) {
    const bool vis = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    b2s[static_cast<std::size_t>(b)] = utf8_cp(vis ? b : next_cp++);
  }
  nlohmann::json vocab = nlohmann::json::object();
  for (int b = 0; b < 256; ++b) vocab[b2s[static_cast<std::size_t>(b)]] = b;
  const nlohmann::json tok_doc = {
      {"version", "1.0"},
      {"added_tokens",
       nlohmann::json::array({
           {{"id", 256}, {"content", "<|im_start|>"}, {"special", true}},
           {{"id", 257}, {"content", "<|im_end|>"}, {"special", true}},
           {{"id", 258}, {"content", "<|vision_start|>"}, {"special", true}},
           {{"id", 259}, {"content", "<|vision_end|>"}, {"special", true}},
           {{"id", 260}, {"content", "<|image_pad|>"}, {"special", true}},
           {{"id", 261}, {"content", "<|video_pad|>"}, {"special", true}},
       })},
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         nlohmann::json::array({
             {{"type", "Split"},
              {"pattern",
               {{"Regex",
                 "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}|"
                 " ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}},
              {"behavior", "Isolated"},
              {"invert", false}},
             {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}},
         })}}},
      {"decoder", {{"type", "ByteLevel"}, {"add_prefix_space", true}, {"trim_offsets", true}, {"use_regex", true}}},
      {"model",
       {{"type", "BPE"},
        {"byte_fallback", false},
        {"ignore_merges", false},
        {"vocab", std::move(vocab)},
        {"merges", nlohmann::json::array()}}},
  };
  const std::string tok_s = tok_doc.dump();
  write_file_bytes(dir / "tokenizer.json", tok_s.data(), tok_s.size());

  constexpr int vocab_sz = 264;
  constexpr int inter = 256;
  constexpr int q_heads = 2;
  constexpr int kv_heads = 2;
  constexpr int head_dim = 64;
  constexpr int v_hidden = 144;
  constexpr int v_heads = 2;
  constexpr int v_ffn = 288;
  constexpr int v_patch = 16;
  constexpr int v_tpatch = 2;
  constexpr int v_merge = 2;
  constexpr int v_pos_grid = 4;
  constexpr int v_merged_cols = v_hidden * v_merge * v_merge;

  nlohmann::json cfg_doc = {
      {"text_config",
       {{"model_type", "qwen3_5_text"},
        {"num_hidden_layers", 1},
        {"hidden_size", hidden},
        {"intermediate_size", inter},
        {"vocab_size", vocab_sz},
        {"num_attention_heads", q_heads},
        {"num_key_value_heads", kv_heads},
        {"head_dim", head_dim},
        {"full_attention_interval", 1},
        {"layer_types", nlohmann::json::array({"full_attention"})},
        {"rms_norm_eps", 1e-6},
        {"rope_parameters",
         {{"rope_theta", 10000000.0},
          {"partial_rotary_factor", 1.0},
          {"mrope_interleaved", true},
          {"mrope_section", nlohmann::json::array({11, 11, 10})}}}}},
  };
  if (with_vision) {
    cfg_doc["vision_config"] = {
        {"depth", 1},
        {"hidden_size", v_hidden},
        {"num_heads", v_heads},
        {"intermediate_size", v_ffn},
        {"out_hidden_size", hidden},
        {"patch_size", v_patch},
        {"temporal_patch_size", v_tpatch},
        {"spatial_merge_size", v_merge},
        {"num_position_embeddings", v_pos_grid * v_pos_grid},
    };
  }
  const std::string cfg_s = cfg_doc.dump(2);
  write_file_bytes(dir / "config.json", cfg_s.data(), cfg_s.size());

  struct T {
    std::string name;
    Dtype dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::byte> bytes;
  };
  std::vector<T> store;
  std::uint64_t rng_s = 0x517EB501ULL;
  auto next_f = [&](float sc) {
    rng_s = rng_s * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u = static_cast<double>((rng_s >> 11) & 0x1FFFFFULL) / static_cast<double>(0x1FFFFFULL) - 0.5;
    return static_cast<float>(u * 2.0 * sc);
  };
  auto push_bf16 = [&](const std::string& name, std::vector<std::int64_t> shape, float sc) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<std::byte> b(n * 2u);
    auto* p = reinterpret_cast<std::uint16_t*>(b.data());
    for (std::size_t i = 0; i < n; ++i) p[i] = bf16::from_f32(next_f(sc));
    store.push_back(T{name, Dtype::bf16, std::move(shape), std::move(b)});
  };

  const std::string lp = "model.language_model.";
  push_bf16(lp + "embed_tokens.weight", {vocab_sz, hidden}, 0.05f);
  const std::string l0 = lp + "layers.0.";
  push_bf16(l0 + "input_layernorm.weight", {hidden}, 0.1f);
  push_bf16(l0 + "post_attention_layernorm.weight", {hidden}, 0.1f);
  push_bf16(l0 + "self_attn.q_proj.weight", {2 * q_heads * head_dim, hidden}, 0.03f);
  push_bf16(l0 + "self_attn.k_proj.weight", {kv_heads * head_dim, hidden}, 0.03f);
  push_bf16(l0 + "self_attn.v_proj.weight", {kv_heads * head_dim, hidden}, 0.03f);
  push_bf16(l0 + "self_attn.o_proj.weight", {hidden, q_heads * head_dim}, 0.03f);
  push_bf16(l0 + "self_attn.q_norm.weight", {head_dim}, 0.1f);
  push_bf16(l0 + "self_attn.k_norm.weight", {head_dim}, 0.1f);
  push_bf16(l0 + "mlp.gate_proj.weight", {inter, hidden}, 0.03f);
  push_bf16(l0 + "mlp.up_proj.weight", {inter, hidden}, 0.03f);
  push_bf16(l0 + "mlp.down_proj.weight", {hidden, inter}, 0.03f);
  push_bf16(lp + "norm.weight", {hidden}, 0.1f);

  if (with_vision) {
    const std::string vp = "model.visual.";
    push_bf16(vp + "patch_embed.proj.weight", {v_hidden, 3, v_tpatch, v_patch, v_patch}, 0.02f);
    push_bf16(vp + "patch_embed.proj.bias", {v_hidden}, 0.01f);
    push_bf16(vp + "pos_embed.weight", {v_pos_grid * v_pos_grid, v_hidden}, 0.03f);
    const std::string vb = vp + "blocks.0.";
    push_bf16(vb + "norm1.weight", {v_hidden}, 0.1f);
    push_bf16(vb + "norm1.bias", {v_hidden}, 0.01f);
    push_bf16(vb + "norm2.weight", {v_hidden}, 0.1f);
    push_bf16(vb + "norm2.bias", {v_hidden}, 0.01f);
    push_bf16(vb + "attn.qkv.weight", {3 * v_hidden, v_hidden}, 0.02f);
    push_bf16(vb + "attn.qkv.bias", {3 * v_hidden}, 0.01f);
    push_bf16(vb + "attn.proj.weight", {v_hidden, v_hidden}, 0.02f);
    push_bf16(vb + "attn.proj.bias", {v_hidden}, 0.01f);
    push_bf16(vb + "mlp.linear_fc1.weight", {v_ffn, v_hidden}, 0.02f);
    push_bf16(vb + "mlp.linear_fc1.bias", {v_ffn}, 0.01f);
    push_bf16(vb + "mlp.linear_fc2.weight", {v_hidden, v_ffn}, 0.02f);
    push_bf16(vb + "mlp.linear_fc2.bias", {v_hidden}, 0.01f);
    push_bf16(vp + "merger.norm.weight", {v_hidden}, 0.1f);
    push_bf16(vp + "merger.norm.bias", {v_hidden}, 0.01f);
    push_bf16(vp + "merger.linear_fc1.weight", {v_merged_cols, v_merged_cols}, 0.02f);
    push_bf16(vp + "merger.linear_fc1.bias", {v_merged_cols}, 0.01f);
    push_bf16(vp + "merger.linear_fc2.weight", {hidden, v_merged_cols}, 0.02f);
    push_bf16(vp + "merger.linear_fc2.bias", {hidden}, 0.01f);
  }

  const fs::path ckpt = dir / "model.safetensors";
  std::vector<std::pair<std::string, TensorView>> tv;
  for (const T& t : store) tv.push_back({t.name, TensorView{t.dtype, t.shape, t.bytes.data(), t.bytes.size()}});
  write_safetensors(ckpt, tv);
  return ckpt;
}

fs::path build_mini_wan_vae_encoder(const fs::path& path, int z_dim) {
  constexpr int enc_dim = 8;
  constexpr std::array<int, 4> mult = {1, 2, 2, 2};
  constexpr std::array<bool, 3> tdown = {false, true, true};
  struct T {
    std::string name;
    std::vector<std::int64_t> shape;
    std::vector<float> vals;
  };
  std::vector<T> store;
  std::uint64_t seq = 700;
  auto push_f = [&](const std::string& name, std::vector<std::int64_t> shape, float scale, float offset) {
    const std::uint64_t s = seq++;
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = offset + det_val(s, i, scale);
    store.push_back(T{name, std::move(shape), std::move(v)});
  };
  auto push_conv = [&](const std::string& pfx, int co, int ci, int kt, int kh, int kw, bool is_3d) {
    if (is_3d) push_f(pfx + ".weight", {co, ci, kt, kh, kw}, 0.04f, 0.0f);
    else push_f(pfx + ".weight", {co, ci, kh, kw}, 0.04f, 0.0f);
    push_f(pfx + ".bias", {co}, 0.01f, 0.0f);
  };
  auto push_res = [&](const std::string& pfx, int ci, int co) {
    push_f(pfx + ".residual.0.gamma", {ci, 1, 1, 1}, 0.05f, 1.0f);
    push_conv(pfx + ".residual.2", co, ci, 3, 3, 3, true);
    push_f(pfx + ".residual.3.gamma", {co, 1, 1, 1}, 0.05f, 1.0f);
    push_conv(pfx + ".residual.6", co, co, 3, 3, 3, true);
    if (ci != co) push_conv(pfx + ".shortcut", co, ci, 1, 1, 1, true);
  };
  push_conv("encoder.conv1", enc_dim, 12, 3, 3, 3, true);
  int in_c = enc_dim;
  for (int s = 0; s < 4; ++s) {
    const int out_c = enc_dim * mult[static_cast<std::size_t>(s)];
    const std::string sp = "encoder.downsamples." + std::to_string(s) + ".downsamples.";
    push_res(sp + "0", in_c, out_c);
    if (s < 3) {
      push_conv(sp + "1.resample.1", out_c, out_c, 1, 3, 3, false);
      if (tdown[static_cast<std::size_t>(s)]) push_conv(sp + "1.time_conv", out_c, out_c, 3, 1, 1, true);
    }
    in_c = out_c;
  }
  const int mid_c = enc_dim * mult[3];
  push_res("encoder.middle.0", mid_c, mid_c);
  push_f("encoder.middle.1.norm.gamma", {mid_c, 1, 1}, 0.05f, 1.0f);
  push_conv("encoder.middle.1.to_qkv", mid_c * 3, mid_c, 1, 1, 1, false);
  push_conv("encoder.middle.1.proj", mid_c, mid_c, 1, 1, 1, false);
  push_res("encoder.middle.2", mid_c, mid_c);
  push_f("encoder.head.0.gamma", {mid_c, 1, 1, 1}, 0.05f, 1.0f);
  push_conv("encoder.head.2", z_dim * 2, mid_c, 3, 3, 3, true);
  push_conv("conv1", z_dim * 2, z_dim * 2, 1, 1, 1, true);

  std::vector<std::pair<std::string, TensorView>> tv;
  for (const T& t : store) {
    tv.push_back({t.name, TensorView{Dtype::f32, t.shape, reinterpret_cast<const std::byte*>(t.vals.data()),
                                     t.vals.size() * sizeof(float)}});
  }
  write_safetensors(path, tv);
  return path;
}

std::pair<fs::path, fs::path> build_mini_ear_vae_encoder(const fs::path& dir) {
  fs::create_directories(dir);
  constexpr int dim = 64;
  constexpr std::array<int, 6> widths = {4, 4, 8, 8, 16, 16};
  constexpr std::array<int, 5> strides = {2, 4, 4, 4, 8};
  struct T {
    std::string name;
    std::vector<std::int64_t> shape;
    std::vector<float> vals;
  };
  std::vector<T> store;
  std::uint64_t seq = 900;
  auto push_f = [&](const std::string& name, std::vector<std::int64_t> shape, float scale, float offset) {
    const std::uint64_t s = seq++;
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = offset + det_val(s, i, scale);
    store.push_back(T{name, std::move(shape), std::move(v)});
  };
  auto push_snake = [&](const std::string& pfx, int c) {
    push_f(pfx + ".alpha", {c}, 0.05f, 0.0f);
    push_f(pfx + ".beta", {c}, 0.05f, 0.0f);
  };
  auto push_wn = [&](const std::string& pfx, int co, int ci, int k) {
    push_f(pfx + ".weight_g", {co, 1, 1}, 0.02f, 0.12f);
    push_f(pfx + ".weight_v", {co, ci, k}, 0.08f, 0.0f);
    push_f(pfx + ".bias", {co}, 0.01f, 0.0f);
  };
  push_wn("encoder.layers.0", widths[0], 2, 7);
  for (int b = 0; b < 5; ++b) {
    const std::string bp = "encoder.layers." + std::to_string(b + 1) + ".layers.";
    const int ci = widths[static_cast<std::size_t>(b)];
    const int co = widths[static_cast<std::size_t>(b + 1)];
    const int st = strides[static_cast<std::size_t>(b)];
    for (int u = 0; u < 3; ++u) {
      const std::string up = bp + std::to_string(u) + ".layers.";
      push_snake(up + "0", ci);
      push_wn(up + "1", ci, ci, 7);
      push_snake(up + "2", ci);
      push_wn(up + "3", ci, ci, 1);
    }
    push_snake(bp + "3", ci);
    push_wn(bp + "4", co, ci, 2 * st);
  }
  push_snake("encoder.layers.6", widths[5]);
  push_wn("encoder.layers.7", 2 * dim, widths[5], 3);

  const fs::path wpath = dir / "ear_vae.safetensors";
  std::vector<std::pair<std::string, TensorView>> tv;
  for (const T& t : store) {
    tv.push_back({t.name, TensorView{Dtype::f32, t.shape, reinterpret_cast<const std::byte*>(t.vals.data()),
                                     t.vals.size() * sizeof(float)}});
  }
  write_safetensors(wpath, tv);

  const fs::path spath = dir / "audio_latent_stats.safetensors";
  const std::vector<float> mean(dim, 0.0f);
  const std::vector<float> std_v(dim, 1.0f);
  const std::vector<std::pair<std::string, TensorView>> stv = {
      {"mean", TensorView{Dtype::f32, {dim}, reinterpret_cast<const std::byte*>(mean.data()),
                          mean.size() * sizeof(float)}},
      {"std", TensorView{Dtype::f32, {dim}, reinterpret_cast<const std::byte*>(std_v.data()),
                         std_v.size() * sizeof(float)}},
  };
  write_safetensors(spath, stv);
  return {wpath, spath};
}

struct ParityStats {
  double rl2 = 0.0;
  double mabs = 0.0;
  double cos = 0.0;
};

ParityStats check_parity(const std::vector<float>& got, const std::vector<float>& ref, const char* label) {
  require(got.size() == ref.size() && !got.empty(), std::string(label) + ": size mismatch");
  for (float v : got) require(std::isfinite(v), std::string(label) + ": non-finite got value");
  for (float v : ref) require(std::isfinite(v), std::string(label) + ": non-finite ref value");
  const std::vector<double> ref64 = to_f64(ref);
  ParityStats s{};
  s.rl2 = rel_l2(got, ref64);
  s.mabs = max_abs(got, ref64);
  s.cos = cosine(got, ref64);
  require(s.rl2 <= 5e-3, std::string(label) + ": rel_l2=" + std::to_string(s.rl2) + " > 5e-3");
  require(s.mabs <= 3e-2, std::string(label) + ": max_abs=" + std::to_string(s.mabs) + " > 3e-2");
  require(s.cos >= 0.9999, std::string(label) + ": cos=" + std::to_string(s.cos) + " < 0.9999");
  return s;
}

}  // namespace

int main() {
  return test_gpu::run("magi2_refmod_lifecycle", [] {
    CUDA_CHECK(cudaSetDevice(0));

    bool found_magi2_hook = false;
    for (const engine::Family& f : engine::families()) {
      if (f.name != nullptr && std::string_view(f.name) == "magi2") {
        found_magi2_hook = (f.build_refmod != nullptr);
      }
    }
    require(found_magi2_hook, "magi2 family registered with non-null build_refmod hook");

    const check::ScratchDir tmp("magi2_refmod_lifecycle");
    const fs::path scratch = tmp.dir;

    const Config cfg = make_mini_dit_config();
    const fs::path dit_ckpt = build_mini_dit_checkpoint(scratch / "dit", cfg);
    const fs::path qwen_ckpt = build_mini_qwen35_checkpoint(scratch / "qwen", cfg.text_in_channels, true);
    const fs::path qwen_text_only_ckpt =
        build_mini_qwen35_checkpoint(scratch / "qwen_text_only", cfg.text_in_channels, false);
    const fs::path wan_ckpt = build_mini_wan_vae_encoder(scratch / "wan_vae.safetensors", cfg.video_in_channels);
    const auto [ear_ckpt, ear_stats] = build_mini_ear_vae_encoder(scratch / "ear_vae");

    std::vector<std::uint8_t> img_rgb(64u * 64u * 3u);
    for (int y = 0; y < 64; ++y) {
      for (int x = 0; x < 64; ++x) {
        const bool hi = ((x / 8) ^ (y / 8)) & 1;
        const std::size_t off = (static_cast<std::size_t>(y) * 64u + static_cast<std::size_t>(x)) * 3u;
        img_rgb[off + 0] = hi ? 240u : 20u;
        img_rgb[off + 1] = static_cast<std::uint8_t>(y * 4);
        img_rgb[off + 2] = static_cast<std::uint8_t>(x * 4);
      }
    }
    const fs::path img_png = scratch / "ref_img.png";
    engine::write_png(img_rgb.data(), 64, 64, img_png);

    std::vector<std::uint8_t> img_16x9_rgb(128u * 72u * 3u);
    for (int y = 0; y < 72; ++y) {
      for (int x = 0; x < 128; ++x) {
        const bool stripe = ((x / 16) + (y / 9)) & 1;
        const std::size_t off = (static_cast<std::size_t>(y) * 128u + static_cast<std::size_t>(x)) * 3u;
        img_16x9_rgb[off + 0] = stripe ? 210u : 40u;
        img_16x9_rgb[off + 1] = static_cast<std::uint8_t>(x * 2);
        img_16x9_rgb[off + 2] = static_cast<std::uint8_t>(y * 3);
      }
    }
    const fs::path img_16x9_png = scratch / "ref_img_16x9.png";
    engine::write_png(img_16x9_rgb.data(), 128, 72, img_16x9_png);

    std::vector<std::uint8_t> mask_rgb(64u * 64u * 3u, 0u);
    for (int y = 16; y < 48; ++y) {
      for (int x = 16; x < 48; ++x) {
        const std::size_t off = (static_cast<std::size_t>(y) * 64u + static_cast<std::size_t>(x)) * 3u;
        mask_rgb[off + 0] = mask_rgb[off + 1] = mask_rgb[off + 2] = 255u;
      }
    }
    const fs::path mask_png = scratch / "ref_mask.png";
    engine::write_png(mask_rgb.data(), 64, 64, mask_png);

    const int aud_samples = 44100 * 2 + 8820;
    std::vector<float> aud_stereo(static_cast<std::size_t>(aud_samples) * 2u);
    for (int i = 0; i < aud_samples; ++i) {
      const double t = static_cast<double>(i) / 44100.0;
      const float l = static_cast<float>(0.35 * std::sin(2.0 * std::numbers::pi * 330.0 * t) +
                                         0.2 * std::sin(2.0 * std::numbers::pi * 780.0 * t));
      const float r = static_cast<float>(0.35 * std::sin(2.0 * std::numbers::pi * 440.0 * t) +
                                         0.2 * std::cos(2.0 * std::numbers::pi * 660.0 * t));
      aud_stereo[static_cast<std::size_t>(i) * 2u + 0u] = l;
      aud_stereo[static_cast<std::size_t>(i) * 2u + 1u] = r;
    }
    const fs::path aud_wav = scratch / "ref_aud.wav";
    write_wav_stereo_s16(aud_wav, aud_stereo, 44100);

    const fs::path img_rm_path = scratch / "magi2_img.safetensors";
    const fs::path img_16x9_rm_path = scratch / "magi2_img_16x9.safetensors";
    const fs::path img_masked_path = scratch / "magi2_img_masked.safetensors";
    const fs::path aud_rm_path = scratch / "magi2_aud.safetensors";

    {
      engine::RefModBuild img_req{};
      img_req.sources = {{engine::RefModKind::image, img_png, 0.0, 0}};
      img_req.output = parse::utf8_from_path(img_rm_path);
      img_req.name = "hero_face";
      img_req.dtype = Dtype::f32;
      img_req.options = {
          "family=magi2",
          "device=0",
          "video-vae=" + parse::utf8_from_path(wan_ckpt),
          "text-encoder=" + parse::utf8_from_path(qwen_ckpt),
      };
      const engine::RefModSummary s_img = engine::build_refmod(img_req);
      require(s_img.item_count == 1 && s_img.format_version == 4, "build_refmod image summary");

      VramScope vram;
      engine::RefModBuild img_16x9_req = img_req;
      img_16x9_req.sources = {{engine::RefModKind::image, img_16x9_png, 0.0, 0}};
      img_16x9_req.output = parse::utf8_from_path(img_16x9_rm_path);
      img_16x9_req.name = "hero_16x9";
      const engine::RefModSummary s_16x9 = engine::build_refmod(img_16x9_req);
      require(s_16x9.item_count == 1 && s_16x9.format_version == 4, "build_refmod 16:9 image summary");

      img_req.output = parse::utf8_from_path(img_masked_path);
      img_req.mask = mask_png;
      const engine::RefModSummary s_masked = engine::build_refmod(img_req);
      require(s_masked.item_count == 1, "build_refmod masked image summary");

      engine::RefModBuild aud_req{};
      aud_req.sources = {{engine::RefModKind::audio, aud_wav, 0.0, 0}};
      aud_req.output = parse::utf8_from_path(aud_rm_path);
      aud_req.name = "hero_voice";
      aud_req.dtype = Dtype::f32;
      aud_req.max_seconds = 1e12;
      aud_req.options = {
          "checkpoint=" + parse::utf8_from_path(dit_ckpt),
          "device=0",
          "audio-vae=" + parse::utf8_from_path(ear_ckpt),
          "audio-latent-stats=" + parse::utf8_from_path(ear_stats),
      };
      const engine::RefModSummary s_aud = engine::build_refmod(aud_req);
      require(s_aud.item_count == 1 && s_aud.format_version == 4, "build_refmod audio summary");

      engine::RefModBuild bad_aud_mask = aud_req;
      bad_aud_mask.mask = mask_png;
      bad_aud_mask.output = parse::utf8_from_path(scratch / "bad_aud_mask.safetensors");
      bool threw_mask_err = false;
      try {
        (void)engine::build_refmod(bad_aud_mask);
      } catch (const parse::ValidationError&) {
        threw_mask_err = true;
      }
      require(threw_mask_err, "audio-only build_refmod with --mask must throw parse::ValidationError");

      const fs::path models_root = scratch / "models_root";
      fs::create_directories(models_root / "vae");
      fs::create_directories(models_root / "text_encoders");
      fs::copy_file(wan_ckpt, models_root / "vae" / "wan_bare.safetensors");
      fs::copy_file(ear_ckpt, models_root / "vae" / "ear_bare.safetensors");
      fs::copy_file(ear_stats, models_root / "vae" / "ear_stats_bare.safetensors");
      fs::copy_file(qwen_ckpt, models_root / "text_encoders" / "qwen_bare.safetensors");
      fs::copy_file(qwen_ckpt.parent_path() / "config.json", models_root / "text_encoders" / "config.json");
      fs::copy_file(qwen_ckpt.parent_path() / "tokenizer.json",
                    models_root / "text_encoders" / "custom_qwen_tok.json");

      engine::RefModBuild bare_img_req{};
      bare_img_req.sources = {{engine::RefModKind::image, img_png, 0.0, 0}};
      bare_img_req.output = "bare_img_out";
      bare_img_req.dtype = Dtype::f32;
      bare_img_req.options = {
          "family=magi2",
          "device=0",
          "models=" + parse::utf8_from_path(models_root),
          "video-vae=wan_bare.safetensors",
          "text-encoder=qwen_bare.safetensors",
          "tokenizer=custom_qwen_tok.json",
      };
      const engine::RefModSummary s_bare_img = engine::build_refmod(bare_img_req);
      require(s_bare_img.path == models_root / "refmods" / "bare_img_out.safetensors",
              "bare image build_refmod resolves --models vae/text_encoders/tokenizer and refmods output");
      require(refmod::load(s_bare_img.path, k_magi2_refmod_schema).size() == 1,
              "bare image refmod loads cleanly");

      engine::RefModBuild bare_aud_req{};
      bare_aud_req.sources = {{engine::RefModKind::audio, aud_wav, 0.0, 0}};
      bare_aud_req.output = "bare_aud_out";
      bare_aud_req.dtype = Dtype::f32;
      bare_aud_req.options = {
          "family=magi2",
          "device=0",
          "models=" + parse::utf8_from_path(models_root),
          "audio-vae=ear_bare.safetensors",
          "audio-latent-stats=ear_stats_bare.safetensors",
      };
      const engine::RefModSummary s_bare_aud = engine::build_refmod(bare_aud_req);
      require(s_bare_aud.path == models_root / "refmods" / "bare_aud_out.safetensors",
              "bare audio build_refmod resolves --models audio-vae and audio-latent-stats before validation");
      require(refmod::load(s_bare_aud.path, k_magi2_refmod_schema).size() == 1,
              "bare audio refmod loads cleanly");

      vram.check_clean("build_refmod");
      cuda::memory_ledger().verify();
      require(cuda::memory_ledger().snapshot().healthy, "memory_ledger healthy after build_refmod");
    }

    const auto loaded_img = refmod::load(img_rm_path, k_magi2_refmod_schema);
    require(loaded_img.size() == 1 && loaded_img[0].kind == refmod::Kind::image, "saved img loads");
    require(loaded_img[0].channels == 48 && loaded_img[0].vision_dim == 5120 && loaded_img[0].vision_rows > 0,
            "saved img has 48ch + 5120d vision_tokens");
    const auto loaded_16x9 = refmod::load(img_16x9_rm_path, k_magi2_refmod_schema);
    require(loaded_16x9.size() == 1 && loaded_16x9[0].h == 48 && loaded_16x9[0].w == 85 &&
                loaded_16x9[0].spatial_patch == 1,
            "saved 16:9 img has odd canonical bucket latent 48x85 with spatial_patch=1");
    const auto loaded_aud = refmod::load(aud_rm_path, k_magi2_refmod_schema);
    require(loaded_aud.size() == 1 && loaded_aud[0].kind == refmod::Kind::audio && loaded_aud[0].channels == 64 &&
                loaded_aud[0].audio_streams == 1 && loaded_aud[0].sample_rate == 44100,
            "saved aud has 64ch 1-stream 44.1kHz");

    const gpu::Profile prof = gpu::pick(gpu::read(0), {});
    gpu::Stream stream = gpu::Stream::create(true);
    const engine::Family fam = models::magi2::family();

    ParityStats img_vid_stats{};
    ParityStats img_aud_stats{};
    ParityStats img_16x9_vid_stats{};
    ParityStats img_16x9_aud_stats{};
    ParityStats mixed_vid_stats{};
    ParityStats mixed_aud_stats{};
    ParityStats text_only_vid_stats{};
    ParityStats text_only_aud_stats{};
    ParityStats aud_vid_stats{};
    ParityStats aud_aud_stats{};
    double ret_mut_rl2 = 0.0;
    double curve_mut_rl2 = 0.0;

    {
      auto pipe = fam.create();

      engine::Options base_opts{};
      base_opts.checkpoint = dit_ckpt;
      base_opts.text_encoder = qwen_ckpt;
      base_opts.device = 0;
      base_opts.steps = 2;
      base_opts.is_decode = false;
      base_opts.has_explicit_vram_budget = true;
      base_opts.vram_budget_bytes = std::size_t(1024) << 20;

      engine::RenderResult r_live_img{};
      {
        engine::Options opts = base_opts;
        opts.extra = {"fps=12.5", "seconds=0.5", "video-vae=" + parse::utf8_from_path(wan_ckpt)};
        pipe->configure(opts, prof, stream, nullptr, nullptr);
        const tela_picture pic{img_rgb.data(), 64, 64, 0.0, 0};
        tela_inputs in{};
        in.prompt = "Keep @Image1 identity";
        in.width = 64;
        in.height = 64;
        in.seed = 101;
        in.sheets = &pic;
        in.sheet_count = 1;
        r_live_img = pipe->render(in, stream, nullptr, nullptr);
        pipe->release_vram(stream);
        gpu::sync_download(stream);
      }

      VramScope vram;

      engine::RenderResult r_rm_img{};
      {
        engine::Options opts = base_opts;
        opts.extra = {"fps=12.5", "seconds=0.5", "refmod=" + parse::utf8_from_path(img_rm_path)};
        pipe->configure(opts, prof, stream, nullptr, nullptr);
        tela_inputs in{};
        in.prompt = "Keep @Image1 identity";
        in.width = 64;
        in.height = 64;
        in.seed = 101;
        r_rm_img = pipe->render(in, stream, nullptr, nullptr);
      }
      img_vid_stats = check_parity(r_rm_img.latent, r_live_img.latent, "image refmod vs live --ref (video latent)");
      img_aud_stats =
          check_parity(r_rm_img.audio_latent, r_live_img.audio_latent, "image refmod vs live --ref (audio latent)");

      {
        engine::RenderResult r_live_16x9{};
        {
          engine::Options opts = base_opts;
          opts.extra = {"fps=12.5", "seconds=0.5", "video-vae=" + parse::utf8_from_path(wan_ckpt)};
          pipe->configure(opts, prof, stream, nullptr, nullptr);
          const tela_picture pic16x9{img_16x9_rgb.data(), 128, 72, 0.0, 0};
          tela_inputs in{};
          in.prompt = "Keep @Image1 framing";
          in.width = 64;
          in.height = 64;
          in.seed = 151;
          in.sheets = &pic16x9;
          in.sheet_count = 1;
          r_live_16x9 = pipe->render(in, stream, nullptr, nullptr);
        }
        engine::RenderResult r_rm_16x9{};
        {
          engine::Options opts = base_opts;
          opts.extra = {"fps=12.5", "seconds=0.5", "refmod=" + parse::utf8_from_path(img_16x9_rm_path)};
          pipe->configure(opts, prof, stream, nullptr, nullptr);
          tela_inputs in{};
          in.prompt = "Keep @Image1 framing";
          in.width = 64;
          in.height = 64;
          in.seed = 151;
          r_rm_16x9 = pipe->render(in, stream, nullptr, nullptr);
        }
        img_16x9_vid_stats =
            check_parity(r_rm_16x9.latent, r_live_16x9.latent, "16:9 odd-latent refmod vs live --ref (video)");
        img_16x9_aud_stats =
            check_parity(r_rm_16x9.audio_latent, r_live_16x9.audio_latent, "16:9 odd-latent refmod vs live --ref (audio)");
      }

      {
        const std::array<tela_picture, 2> both_pics = {{
            tela_picture{img_rgb.data(), 64, 64, 0.0, 0},
            tela_picture{img_16x9_rgb.data(), 128, 72, 0.0, 0},
        }};
        engine::RenderResult r_both_live{};
        {
          engine::Options opts = base_opts;
          opts.extra = {"fps=12.5", "seconds=0.5", "video-vae=" + parse::utf8_from_path(wan_ckpt)};
          pipe->configure(opts, prof, stream, nullptr, nullptr);
          tela_inputs in{};
          in.prompt = "Combine @Image1 and @Image2";
          in.width = 64;
          in.height = 64;
          in.seed = 161;
          in.sheets = both_pics.data();
          in.sheet_count = 2;
          r_both_live = pipe->render(in, stream, nullptr, nullptr);
        }
        engine::RenderResult r_mixed{};
        {
          engine::Options opts = base_opts;
          opts.extra = {
              "fps=12.5",
              "seconds=0.5",
              "video-vae=" + parse::utf8_from_path(wan_ckpt),
              "refmod=" + parse::utf8_from_path(img_16x9_rm_path),
          };
          pipe->configure(opts, prof, stream, nullptr, nullptr);
          tela_inputs in{};
          in.prompt = "Combine @Image1 and @Image2";
          in.width = 64;
          in.height = 64;
          in.seed = 161;
          in.sheets = &both_pics[0];
          in.sheet_count = 1;
          r_mixed = pipe->render(in, stream, nullptr, nullptr);
        }
        mixed_vid_stats =
            check_parity(r_mixed.latent, r_both_live.latent, "mixed live --ref + --refmod vs all-live (video)");
        mixed_aud_stats =
            check_parity(r_mixed.audio_latent, r_both_live.audio_latent, "mixed live --ref + --refmod vs all-live (audio)");
      }

      {
        engine::Options opts = base_opts;
        opts.text_encoder = qwen_text_only_ckpt;
        opts.extra = {"fps=12.5", "seconds=0.5", "refmod=" + parse::utf8_from_path(img_rm_path)};
        pipe->configure(opts, prof, stream, nullptr, nullptr);
        tela_inputs in{};
        in.prompt = "Keep @Image1 identity";
        in.width = 64;
        in.height = 64;
        in.seed = 101;
        const engine::RenderResult r_text_only = pipe->render(in, stream, nullptr, nullptr);
        text_only_vid_stats =
            check_parity(r_text_only.latent, r_rm_img.latent, "text-only Qwen3.5 --refmod vs vision Qwen3.5 (video)");
        text_only_aud_stats = check_parity(r_text_only.audio_latent, r_rm_img.audio_latent,
                                           "text-only Qwen3.5 --refmod vs vision Qwen3.5 (audio)");

        engine::Options live_no_vis = base_opts;
        live_no_vis.text_encoder = qwen_text_only_ckpt;
        live_no_vis.extra = {"fps=12.5", "seconds=0.5", "video-vae=" + parse::utf8_from_path(wan_ckpt)};
        pipe->configure(live_no_vis, prof, stream, nullptr, nullptr);
        const tela_picture pic{img_rgb.data(), 64, 64, 0.0, 0};
        tela_inputs in_live{};
        in_live.prompt = "Keep @Image1 identity";
        in_live.width = 64;
        in_live.height = 64;
        in_live.seed = 101;
        in_live.sheets = &pic;
        in_live.sheet_count = 1;
        bool threw_no_vision = false;
        try {
          (void)pipe->render(in_live, stream, nullptr, nullptr);
        } catch (const parse::ValidationError&) {
          threw_no_vision = true;
        }
        require(threw_no_vision, "live --ref on text-only Qwen3.5 checkpoint must throw parse::ValidationError");
      }

      engine::RenderResult r_live_aud{};
      {
        engine::Options opts = base_opts;
        opts.extra = {
            "fps=12.5",
            "seconds=0.5",
            "audio-vae=" + parse::utf8_from_path(ear_ckpt),
            "audio-latent-stats=" + parse::utf8_from_path(ear_stats),
        };
        pipe->configure(opts, prof, stream, nullptr, nullptr);
        const engine::Pcm pcm = engine::read_pcm(aud_wav);
        tela_inputs in{};
        in.prompt = "Match @Audio1 voice";
        in.width = 64;
        in.height = 64;
        in.seed = 202;
        in.audio = pcm.samples.data();
        in.audio_samples = pcm.count;
        in.audio_rate = pcm.rate;
        in.audio_channels = 2;
        r_live_aud = pipe->render(in, stream, nullptr, nullptr);
      }

      engine::RenderResult r_rm_aud{};
      {
        engine::Options opts = base_opts;
        opts.extra = {"fps=12.5", "seconds=0.5", "refmod=" + parse::utf8_from_path(aud_rm_path)};
        pipe->configure(opts, prof, stream, nullptr, nullptr);
        tela_inputs in{};
        in.prompt = "Match @Audio1 voice";
        in.width = 64;
        in.height = 64;
        in.seed = 202;
        r_rm_aud = pipe->render(in, stream, nullptr, nullptr);
      }
      aud_vid_stats = check_parity(r_rm_aud.latent, r_live_aud.latent, "audio refmod vs live --audio (video latent)");
      aud_aud_stats =
          check_parity(r_rm_aud.audio_latent, r_live_aud.audio_latent, "audio refmod vs live --audio (audio latent)");

      {
        refmod::Item mut = loaded_img[0];
        for (std::size_t i = 0; i < mut.latent.size(); ++i) {
          mut.latent[i] = ((i % 2u) == 0u) ? 4.0f : -4.0f;
        }
        const fs::path base_mut_path = scratch / "mut_img_base.safetensors";
        refmod::save(base_mut_path, std::span<const refmod::Item>(&mut, 1), k_magi2_refmod_schema, "mut_base",
                     Dtype::f32);
        mut.retention = 0.2f;
        const fs::path weak_mut_path = scratch / "mut_img_weak.safetensors";
        refmod::save(weak_mut_path, std::span<const refmod::Item>(&mut, 1), k_magi2_refmod_schema, "mut_weak",
                     Dtype::f32);

        engine::Options o1 = base_opts;
        o1.extra = {"fps=12.5", "seconds=0.5", "refmod=" + parse::utf8_from_path(base_mut_path)};
        pipe->configure(o1, prof, stream, nullptr, nullptr);
        tela_inputs in{};
        in.prompt = "Keep @Image1 identity";
        in.width = 64;
        in.height = 64;
        in.seed = 303;
        const engine::RenderResult r_base = pipe->render(in, stream, nullptr, nullptr);

        engine::Options o2 = base_opts;
        o2.extra = {"fps=12.5", "seconds=0.5", "refmod=" + parse::utf8_from_path(weak_mut_path)};
        pipe->configure(o2, prof, stream, nullptr, nullptr);
        const engine::RenderResult r_weak = pipe->render(in, stream, nullptr, nullptr);
        ret_mut_rl2 = rel_l2(r_weak.latent, to_f64(r_base.latent));
        require(ret_mut_rl2 > 1e-3,
                "retention mutation must measurably alter output (got rel_l2=" + std::to_string(ret_mut_rl2) + ")");
      }

      {
        refmod::Item vid{};
        vid.kind = refmod::Kind::video;
        vid.family = "magi2";
        vid.channels = 48;
        vid.audio_streams = 1;
        vid.spatial_patch = 1;
        vid.t = 2;
        vid.h = 4;
        vid.w = 4;
        vid.sample_rate = 44100;
        vid.name = "curve_vid";
        vid.source = "video";
        vid.latent.resize(48u * 2u * 4u * 4u);
        for (std::size_t i = 0; i < vid.latent.size(); ++i) {
          vid.latent[i] = ((i % 2u) == 0u) ? 5.0f : -5.0f;
        }
        vid.vision_rows = 4;
        vid.vision_dim = k_qwen35_feature_dim;
        vid.vision_grid_h = 4;
        vid.vision_grid_w = 4;
        vid.vision_timestamps = {0.5f};
        vid.vision_encoder_id = std::string(k_magi2_vision_encoder_id);
        vid.vision_tokens.assign(4u * 5120u, 0.05f);

        const fs::path v_base_path = scratch / "mut_vid_base.safetensors";
        refmod::save(v_base_path, std::span<const refmod::Item>(&vid, 1), k_magi2_refmod_schema, "vbase", Dtype::f32);
        vid.frame_curve = refmod::CurveSpec{refmod::CurveDirection::concept_at_start, refmod::CurveShape::linear, 0.1f,
                                            true};
        const fs::path v_curve_path = scratch / "mut_vid_curve.safetensors";
        refmod::save(v_curve_path, std::span<const refmod::Item>(&vid, 1), k_magi2_refmod_schema, "vcurve", Dtype::f32);

        engine::Options o1 = base_opts;
        o1.extra = {"fps=12.5", "seconds=0.5", "refmod=" + parse::utf8_from_path(v_base_path)};
        pipe->configure(o1, prof, stream, nullptr, nullptr);
        tela_inputs in{};
        in.prompt = "Follow @Video1 motion";
        in.width = 64;
        in.height = 64;
        in.seed = 404;
        const engine::RenderResult r_vbase = pipe->render(in, stream, nullptr, nullptr);

        engine::Options o2 = base_opts;
        o2.extra = {"fps=12.5", "seconds=0.5", "refmod=" + parse::utf8_from_path(v_curve_path)};
        pipe->configure(o2, prof, stream, nullptr, nullptr);
        const engine::RenderResult r_vcurve = pipe->render(in, stream, nullptr, nullptr);
        curve_mut_rl2 = rel_l2(r_vcurve.latent, to_f64(r_vbase.latent));
        require(curve_mut_rl2 > 1e-3,
                "frame_curve mutation must measurably alter output (got rel_l2=" + std::to_string(curve_mut_rl2) + ")");
      }

      pipe->release_vram(stream);
      require(pipe->vram_mapped_bytes() == 0u, "release_vram must leave 0 mapped VRAM");
      pipe.reset();
      gpu::sync_download(stream);
      vram.check_clean("magi2_refmod_lifecycle");
      cuda::memory_ledger().verify();
      require(cuda::memory_ledger().snapshot().healthy, "memory_ledger healthy after magi2_refmod_lifecycle");
    }

    std::printf(
        "PASS magi2_refmod_lifecycle:\n"
        "  image parity: vid(rel_l2=%.3e, max_abs=%.3e, cos=%.7f) aud(rel_l2=%.3e, max_abs=%.3e, cos=%.7f)\n"
        "  16:9 odd-latent parity: vid(rel_l2=%.3e, max_abs=%.3e, cos=%.7f) aud(rel_l2=%.3e, max_abs=%.3e, cos=%.7f)\n"
        "  mixed ref+refmod parity: vid(rel_l2=%.3e, max_abs=%.3e, cos=%.7f) aud(rel_l2=%.3e, max_abs=%.3e, cos=%.7f)\n"
        "  text-only qwen parity: vid(rel_l2=%.3e, max_abs=%.3e, cos=%.7f) aud(rel_l2=%.3e, max_abs=%.3e, cos=%.7f)\n"
        "  audio parity: vid(rel_l2=%.3e, max_abs=%.3e, cos=%.7f) aud(rel_l2=%.3e, max_abs=%.3e, cos=%.7f)\n"
        "  mutations: retention rel_l2=%.3e, frame_curve rel_l2=%.3e (0 B VRAM leak)\n",
        img_vid_stats.rl2, img_vid_stats.mabs, img_vid_stats.cos, img_aud_stats.rl2, img_aud_stats.mabs,
        img_aud_stats.cos, img_16x9_vid_stats.rl2, img_16x9_vid_stats.mabs, img_16x9_vid_stats.cos,
        img_16x9_aud_stats.rl2, img_16x9_aud_stats.mabs, img_16x9_aud_stats.cos, mixed_vid_stats.rl2,
        mixed_vid_stats.mabs, mixed_vid_stats.cos, mixed_aud_stats.rl2, mixed_aud_stats.mabs, mixed_aud_stats.cos,
        text_only_vid_stats.rl2, text_only_vid_stats.mabs, text_only_vid_stats.cos, text_only_aud_stats.rl2,
        text_only_aud_stats.mabs, text_only_aud_stats.cos, aud_vid_stats.rl2, aud_vid_stats.mabs, aud_vid_stats.cos,
        aud_aud_stats.rl2, aud_aud_stats.mabs, aud_aud_stats.cos, ret_mut_rl2, curve_mut_rl2);
  });
}
