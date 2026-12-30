#include "common/l0_harness.h"
#include "common/test_support.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "gpu/profile.h"
#include "models/common/window.h"
#include "models/magi2/config.h"
#include "models/magi2/decode.h"
#include "models/magi2/dit.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/options.h"
#include "models/magi2/pipeline.h"
#include "models/magi2/schedule.h"
#include "models/magi2/windowed.h"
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
  require(std::fwrite(data, 1, size, fp) == size, "fwrite failed");
  require(std::fclose(fp) == 0, "fclose failed");
}

fs::path build_mini_dit_checkpoint(const fs::path& dir, const Config& c) {
  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> views;
  std::uint64_t seq = 300;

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

fs::path build_mini_qwen35_with_vision(const fs::path& dir, int hidden) {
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

  const nlohmann::json cfg_doc = {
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
      {"vision_config",
       {{"depth", 1},
        {"hidden_size", v_hidden},
        {"num_heads", v_heads},
        {"intermediate_size", v_ffn},
        {"out_hidden_size", hidden},
        {"patch_size", v_patch},
        {"temporal_patch_size", v_tpatch},
        {"spatial_merge_size", v_merge},
        {"num_position_embeddings", v_pos_grid * v_pos_grid}}},
  };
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
  std::uint64_t seq = 800;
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

std::vector<float> slice_video_t(const std::vector<float>& vid, int total_t, int beg, int len, int hw) {
  std::vector<float> out(std::size_t(48) * std::size_t(len) * std::size_t(hw));
  window::copy_span(vid.data(), total_t, beg, out.data(), len, 0, len, 48, hw, window::LatentLayout::c_t_hw);
  return out;
}

void test_2window_fp64_oracle(const fs::path& dit_ckpt, const Config& cfg, const gpu::Profile& prof,
                              cudaStream_t stream) {
  Dit dit;
  WeightLoadOptions lo{};
  lo.device = 0;
  dit.load(dit_ckpt, lo, prof, stream);

  const int lat_t = 13;
  const int lat_h = 2;
  const int lat_w = 2;
  const int hw = lat_h * lat_w;
  const window::Quantum q = window_quantum(12.5);
  const int n_audio = q.audio_ticks(lat_t);
  const window::Plan plan = window::plan(q, lat_t, n_audio, 0, 33, 0);
  require(plan.windows.size() == 2u && plan.window_t == 9, "expected 2 windows of 9 latents");

  const std::size_t total_v = std::size_t(48) * std::size_t(lat_t) * std::size_t(hw);
  const std::size_t total_a = std::size_t(n_audio) * 64u;
  std::vector<float> init_v(total_v);
  std::vector<float> init_a(total_a);
  for (std::size_t i = 0; i < total_v; ++i) init_v[i] = det_val(1111, i, 0.5f);
  for (std::size_t i = 0; i < total_a; ++i) init_a[i] = det_val(2222, i, 0.5f);

  std::vector<__nv_bfloat16> txt(std::size_t(6) * std::size_t(cfg.text_in_channels));
  for (std::size_t i = 0; i < txt.size(); ++i) {
    txt[i] = __float2bfloat16(det_val(3333, i, 0.1f));
  }
  std::vector<WindowInputs> win_in(2);
  for (int wi = 0; wi < 2; ++wi) {
    win_in[static_cast<std::size_t>(wi)].text_feats = txt;
    win_in[static_cast<std::size_t>(wi)].l_text = 6;
  }

  const Schedule sched = build_schedule(2, {}, 7.0f, 3.0f, 1.0f);
  Schedule one_step_sched{};
  one_step_sched.video_ts = {sched.video_ts[0], sched.video_ts[1]};
  one_step_sched.audio_ts = {sched.audio_ts[0], sched.audio_ts[1]};

  WindowedSamplingRequest wreq{};
  wreq.dit = &dit;
  wreq.cfg = &cfg;
  wreq.plan = &plan;
  wreq.quantum = &q;
  wreq.win_sched = window::Schedule{0, 0};
  wreq.sched = one_step_sched;
  wreq.lat_t = lat_t;
  wreq.lat_h = lat_h;
  wreq.lat_w = lat_w;
  wreq.n_audio = n_audio;
  wreq.fps = 12.5f;
  wreq.shift = 7.0f;
  wreq.audio_shift = 3.0f;
  wreq.init_vid_noise = init_v;
  wreq.init_aud_noise = init_a;
  wreq.windows = win_in;

  Arena step_arena;
  Arena sampler_arena;
  const WindowedSamplingResult got = run_windowed_sampling(wreq, step_arena, sampler_arena, {}, stream);
  require(got.overlap_rel_l1.size() == 1u && std::isfinite(got.overlap_rel_l1[0]), "overlap_rel_l1 logged finite");

  const int win_t = plan.window_t;
  const int win_a = plan.windows[0].audio_len;
  const int win_nv = win_t * hw;
  const std::size_t win_ve = std::size_t(48) * std::size_t(win_nv);
  const std::size_t win_ae = std::size_t(win_a) * 64u;
  const ModalityPerm mp = build_modality_perm(win_nv, win_a, 6, 0, 0);
  const auto coords = build_multimodal_coords({win_t, lat_h, lat_w}, 12.5, win_a, 6, {});

  std::vector<double> acc_v(total_v, 0.0);
  std::vector<double> acc_a(total_a, 0.0);
  std::vector<double> wsum_v(static_cast<std::size_t>(lat_t), 0.0);
  std::vector<double> wsum_a(static_cast<std::size_t>(n_audio), 0.0);

  Arena ref_arena;
  const std::size_t o_v = 0u;
  const std::size_t o_vr = checked::round_up(win_ve * sizeof(float), 256u);
  const std::size_t o_vvr = checked::add(o_vr, checked::round_up(win_ve * sizeof(float), 256u));
  const std::size_t o_vv = checked::add(o_vvr, checked::round_up(win_ve * sizeof(float), 256u));
  const std::size_t o_a = checked::add(o_vv, checked::round_up(win_ve * sizeof(float), 256u));
  const std::size_t o_va = checked::add(o_a, checked::round_up(win_ae * sizeof(float), 256u));
  const std::size_t o_txt = checked::add(o_va, checked::round_up(win_ae * sizeof(float), 256u));
  const std::size_t o_crd = checked::add(o_txt, checked::round_up(txt.size() * sizeof(__nv_bfloat16), 256u));
  const std::size_t o_rt = checked::add(o_crd, checked::round_up(coords.size() * sizeof(RopeCoord), 256u));
  const std::size_t o_pm = checked::add(o_rt, checked::round_up(std::size_t(mp.total_rows) * sizeof(float), 256u));
  const std::size_t o_ip = checked::add(o_pm, checked::round_up(mp.perm.size() * sizeof(std::int32_t), 256u));
  ref_arena.resize(checked::add(o_ip, checked::round_up(mp.inv_perm.size() * sizeof(std::int32_t), 256u)));

  auto* d_v = reinterpret_cast<float*>(ref_arena.at(o_v));
  auto* d_vr = reinterpret_cast<float*>(ref_arena.at(o_vr));
  auto* d_vvr = reinterpret_cast<float*>(ref_arena.at(o_vvr));
  auto* d_vv = reinterpret_cast<float*>(ref_arena.at(o_vv));
  auto* d_a = reinterpret_cast<float*>(ref_arena.at(o_a));
  auto* d_va = reinterpret_cast<float*>(ref_arena.at(o_va));
  auto* d_txt = reinterpret_cast<__nv_bfloat16*>(ref_arena.at(o_txt));
  auto* d_crd = reinterpret_cast<float*>(ref_arena.at(o_crd));
  auto* d_rt = reinterpret_cast<float*>(ref_arena.at(o_rt));
  auto* d_pm = reinterpret_cast<std::int32_t*>(ref_arena.at(o_pm));
  auto* d_ip = reinterpret_cast<std::int32_t*>(ref_arena.at(o_ip));

  PinnedUploader stg("oracle_stage");
  stg.upload(d_txt, txt.data(), txt.size() * sizeof(__nv_bfloat16), stream);
  stg.upload(d_crd, coords.data(), coords.size() * sizeof(RopeCoord), stream);
  stg.upload(d_pm, mp.perm.data(), mp.perm.size() * sizeof(std::int32_t), stream);
  stg.upload(d_ip, mp.inv_perm.data(), mp.inv_perm.size() * sizeof(std::int32_t), stream);
  std::vector<float> rt(static_cast<std::size_t>(mp.total_rows), 0.0f);
  std::fill_n(rt.data(), win_nv, one_step_sched.video_ts[0]);
  std::fill_n(rt.data() + win_nv, win_a, one_step_sched.audio_ts[0]);
  stg.upload(d_rt, rt.data(), rt.size() * sizeof(float), stream);

  const double sv = static_cast<double>(one_step_sched.video_ts[0]);
  const double sa = static_cast<double>(one_step_sched.audio_ts[0]);

  for (std::size_t wi = 0; wi < 2u; ++wi) {
    const window::Span& sp = plan.windows[wi];
    std::vector<float> xv(win_ve), xa(win_ae), vv(win_ve), va(win_ae);
    window::copy_span(init_v.data(), lat_t, sp.video_begin, xv.data(), win_t, 0, win_t, 48, hw,
                      window::LatentLayout::c_t_hw);
    window::copy_span(init_a.data(), n_audio, sp.audio_begin, xa.data(), win_a, 0, win_a, 64, 1,
                      window::LatentLayout::t_c);
    stg.upload(d_v, xv.data(), win_ve * sizeof(float), stream);
    stg.upload(d_a, xa.data(), win_ae * sizeof(float), stream);
    tela::magi2::ops::patchify_video(d_v, d_vr, 48, win_t, lat_h, lat_w, 48, stream);

    ForwardInput fwd{};
    fwd.video_rows_f32 = d_vr;
    fwd.audio_rows_f32 = d_a;
    fwd.text_rows_bf16 = d_txt;
    fwd.coords_f32 = d_crd;
    fwd.raw_t_f32 = d_rt;
    fwd.perm = d_pm;
    fwd.inv_perm = d_ip;
    fwd.video_out_f32 = d_vvr;
    fwd.audio_out_f32 = d_va;
    fwd.total_rows = mp.total_rows;
    fwd.valid_rows = mp.total_rows;
    fwd.main_video_rows = win_nv;
    fwd.sizes = mp.sizes;
    fwd.fps_mode = 12;
    fwd.sigma = one_step_sched.video_ts[0];
    dit.forward(fwd, stream);
    tela::magi2::ops::unpatchify_video(d_vvr, d_vv, 48, win_t, lat_h, lat_w, 48, stream);
    stg.download(vv.data(), d_vv, win_ve * sizeof(float), stream);
    stg.download(va.data(), d_va, win_ae * sizeof(float), stream);

    for (int k = 0; k < win_t; ++k) {
      const double w = static_cast<double>(sp.video_weights[static_cast<std::size_t>(k)]);
      wsum_v[static_cast<std::size_t>(sp.video_begin + k)] += w;
      for (int c = 0; c < 48; ++c) {
        for (int p = 0; p < hw; ++p) {
          const std::size_t src_i = (std::size_t(c) * win_t + k) * hw + p;
          const std::size_t dst_i = (std::size_t(c) * lat_t + (sp.video_begin + k)) * hw + p;
          const double x0 = static_cast<double>(xv[src_i]) - sv * static_cast<double>(vv[src_i]);
          acc_v[dst_i] += w * x0;
        }
      }
    }
    for (int k = 0; k < win_a; ++k) {
      const double w = static_cast<double>(sp.audio_weights[static_cast<std::size_t>(k)]);
      wsum_a[static_cast<std::size_t>(sp.audio_begin + k)] += w;
      for (int c = 0; c < 64; ++c) {
        const std::size_t src_i = std::size_t(k) * 64u + c;
        const std::size_t dst_i = std::size_t(sp.audio_begin + k) * 64u + c;
        const double x0 = static_cast<double>(xa[src_i]) - sa * static_cast<double>(va[src_i]);
        acc_a[dst_i] += w * x0;
      }
    }
  }

  const model::StepCoeffs cv = model::step_coeffs(model::Sampler::euler, one_step_sched.video_ts, 0, 7.0f);
  const model::StepCoeffs ca = model::step_coeffs(model::Sampler::euler, one_step_sched.audio_ts, 0, 3.0f);
  std::vector<double> ref_v(total_v);
  std::vector<double> ref_a(total_a);
  for (int c = 0; c < 48; ++c) {
    for (int t = 0; t < lat_t; ++t) {
      for (int p = 0; p < hw; ++p) {
        const std::size_t idx = (std::size_t(c) * lat_t + t) * hw + p;
        const double x0 = acc_v[idx] / wsum_v[static_cast<std::size_t>(t)];
        ref_v[idx] = static_cast<double>(cv.c_x) * init_v[idx] + static_cast<double>(cv.w0) * x0;
      }
    }
  }
  for (int t = 0; t < n_audio; ++t) {
    for (int c = 0; c < 64; ++c) {
      const std::size_t idx = std::size_t(t) * 64u + c;
      const double x0 = acc_a[idx] / wsum_a[static_cast<std::size_t>(t)];
      ref_a[idx] = static_cast<double>(ca.c_x) * init_a[idx] + static_cast<double>(ca.w0) * x0;
    }
  }

  const double v_rl2 = rel_l2(got.video, ref_v);
  const double v_mabs = max_abs(got.video, ref_v);
  const double a_rl2 = rel_l2(got.audio, ref_a);
  const double a_mabs = max_abs(got.audio, ref_a);
  require(v_rl2 <= 1e-4 && v_mabs <= 1e-4, "2-window video v->x0 FP64 oracle failed");
  require(a_rl2 <= 1e-4 && a_mabs <= 1e-4, "2-window audio v->x0 FP64 oracle failed");
  std::printf("  [1b] 2-window v->x0 FP64 oracle: vid(rel_l2=%.2e, max_abs=%.2e) aud(rel_l2=%.2e, max_abs=%.2e)\n",
              v_rl2, v_mabs, a_rl2, a_mabs);

  ref_arena.release();
  step_arena.release();
  sampler_arena.release();
  dit.release_vram(stream);
  dit.release_all();
  gpu::sync_download(stream);
}

void test_multi_segment_decode_oracle(const fs::path& scratch) {
  auto write_seg = [](const fs::path& p, int t, int a_t, float bv, float ba) {
    std::vector<float> v(std::size_t(48) * std::size_t(t) * 4u);
    std::vector<float> a(std::size_t(a_t) * 64u);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = bv + det_val(500 + std::uint64_t(bv), i, 0.4f);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = ba + det_val(600 + std::uint64_t(ba), i, 0.4f);
    const std::array<std::pair<std::string, TensorView>, 2> tvs = {{
        {"video", TensorView{Dtype::f32, {48, t, 2, 2}, reinterpret_cast<const std::byte*>(v.data()),
                             v.size() * sizeof(float)}},
        {"audio", TensorView{Dtype::f32, {1, a_t, 64}, reinterpret_cast<const std::byte*>(a.data()),
                             a.size() * sizeof(float)}},
    }};
    const std::array<std::pair<std::string, std::string>, 1> meta = {{{"family", "magi2"}}};
    write_safetensors(p, tvs, meta);
    return std::pair{std::move(v), std::move(a)};
  };

  const fs::path seg0_p = scratch / "seg0.safetensors";
  const fs::path seg1_p = scratch / "seg1.safetensors";
  const fs::path seg_bad_p = scratch / "seg_bad.safetensors";
  const auto [v0, a0] = write_seg(seg0_p, 10, 80, 1.0f, 0.5f);
  const auto [v1, a1] = write_seg(seg1_p, 10, 80, 3.0f, 2.5f);
  {
    std::vector<float> vb(48u * 10u * 9u, 0.1f);
    const std::array<std::pair<std::string, TensorView>, 1> tvs = {{
        {"video", TensorView{Dtype::f32, {48, 10, 3, 3}, reinterpret_cast<const std::byte*>(vb.data()),
                             vb.size() * sizeof(float)}},
    }};
    write_safetensors(seg_bad_p, tvs, {});
  }

  {
    engine::DecodeBuild req{};
    req.inputs = {{seg0_p, -1}, {seg1_p, 0}};
    req.output = scratch / "stitched_ov0.safetensors";
    req.options = {"fps=25"};
    const engine::DecodeSummary s = decode::latents(req);
    require(s.latent_only && s.segments == 2 && s.has_audio, "decode stitch overlap=0 summary");
    const Safetensors out_st(req.output);
    require(out_st.at("video").shape[1] == 20 && out_st.at("audio").shape[1] == 160, "overlap=0 shapes");
  }

  {
    engine::DecodeBuild req{};
    req.inputs = {{seg0_p, -1}, {seg1_p, 4}};
    req.output = scratch / "stitched_ov4.safetensors";
    req.options = {"fps=25"};
    const engine::DecodeSummary s = decode::latents(req);
    require(s.latent_only && s.segments == 2 && s.has_audio && s.overlap_frames.size() == 1u &&
                s.overlap_frames[0] == 4,
            "decode stitch overlap=4 summary");
    const Safetensors out_st(req.output);
    require(out_st.at("video").shape[1] == 16, "overlap=4 video T == 16");
    const std::vector<float> got_v = read_as<float>(out_st, "video");
    double max_err = 0.0;
    for (int c = 0; c < 48; ++c) {
      for (int k = 0; k < 4; ++k) {
        const double w0 = static_cast<double>(4 - k) / 5.0;
        const double w1 = static_cast<double>(k + 1) / 5.0;
        for (int p = 0; p < 4; ++p) {
          const double ref = w0 * v0[(std::size_t(c) * 10u + std::size_t(6 + k)) * 4u + p] +
                             w1 * v1[(std::size_t(c) * 10u + std::size_t(k)) * 4u + p];
          const double g = got_v[(std::size_t(c) * 16u + std::size_t(6 + k)) * 4u + p];
          max_err = std::max(max_err, std::abs(g - ref));
        }
      }
    }
    require(max_err <= 1e-5, "multi-segment decode overlap=4 FP64 oracle max_abs <= 1e-5");
    std::printf("  [5] multi-segment decode overlap=4 FP64 oracle: max_abs=%.2e\n", max_err);
  }

  {
    engine::DecodeBuild bad_ov{};
    bad_ov.inputs = {{seg0_p, -1}, {seg1_p, 10}};
    bad_ov.output = scratch / "bad_ov.safetensors";
    bad_ov.options = {"fps=25"};
    bool threw = false;
    try { (void)decode::latents(bad_ov); } catch (const parse::ValidationError&) { threw = true; }
    require(threw, "decode rejects overlap >= min(T1, T2)");
  }
  {
    engine::DecodeBuild bad_shape{};
    bad_shape.inputs = {{seg0_p, -1}, {seg_bad_p, 2}};
    bad_shape.output = scratch / "bad_shape.safetensors";
    bad_shape.options = {"fps=25"};
    bool threw = false;
    try { (void)decode::latents(bad_shape); } catch (const parse::ValidationError&) { threw = true; }
    require(threw, "decode rejects shape mismatch");
  }
}

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 1) {
    std::printf("SKIP magi2_window_lifecycle: no CUDA device\n");
    return 0;
  }
  CUDA_CHECK(cudaSetDevice(0));

  const check::ScratchDir tmp("magi2_window_lifecycle");
  const fs::path scratch = tmp.dir;

  const Config cfg = make_mini_dit_config();
  const fs::path dit_ckpt = build_mini_dit_checkpoint(scratch / "dit", cfg);
  const fs::path qwen_ckpt = build_mini_qwen35_with_vision(scratch / "qwen", cfg.text_in_channels);
  const fs::path wan_ckpt = build_mini_wan_vae_encoder(scratch / "wan_vae.safetensors", cfg.video_in_channels);

  const gpu::Profile prof = gpu::pick(gpu::read(0), {});
  gpu::Stream stream = gpu::Stream::create(true);

  test_2window_fp64_oracle(dit_ckpt, cfg, prof, stream);
  test_multi_segment_decode_oracle(scratch);

  const engine::Family fam = models::magi2::family();
  auto pipe = fam.create();

  engine::Options base_opts{};
  base_opts.checkpoint = dit_ckpt;
  base_opts.text_encoder = qwen_ckpt;
  base_opts.device = 0;
  base_opts.steps = 2;
  base_opts.is_decode = false;
  base_opts.has_explicit_vram_budget = true;
  base_opts.vram_budget_bytes = std::size_t(1024) << 20;

  // Test 1a: Single-window equivalence (max_abs == 0.0) + warm up CUDA/cuBLASLt pools.
  {
    engine::Options o_single = base_opts;
    o_single.extra = {"fps=12.5", "seconds=3.0", "window-frames=0"};
    pipe->configure(o_single, prof, stream, nullptr, nullptr);
    tela_inputs in{};
    in.prompt = "A sunny meadow";
    in.width = 32;
    in.height = 32;
    in.seed = 11;
    const engine::RenderResult r0 = pipe->render(in, stream, nullptr, nullptr);

    engine::Options o_one_win = base_opts;
    o_one_win.extra = {"fps=12.5", "seconds=3.0", "window-frames=45"};
    pipe->configure(o_one_win, prof, stream, nullptr, nullptr);
    const engine::RenderResult r1 = pipe->render(in, stream, nullptr, nullptr);

    const double v_diff = max_abs(r1.latent, to_f64(r0.latent));
    const double a_diff = max_abs(r1.audio_latent, to_f64(r0.audio_latent));
    require(v_diff == 0.0 && a_diff == 0.0, "1-window equivalence must be bit-exact (max_abs == 0.0)");
    std::printf("  [1a] 1-window equivalence: vid max_abs=%.2e, aud max_abs=%.2e\n", v_diff, a_diff);
    pipe->release_vram(stream);
    gpu::sync_download(stream);
  }

  // Test 2: RoPE local vs global kill-proof (lat_t>=13, win_t=9 -> 2 windows).
  {
    engine::Options o_loc = base_opts;
    o_loc.extra = {"fps=12.5", "seconds=4.0", "window-frames=33", "window-blend=pin", "window-rope=local"};
    pipe->configure(o_loc, prof, stream, nullptr, nullptr);
    tela_inputs in{};
    in.prompt = "Camera tracks forward";
    in.width = 32;
    in.height = 32;
    in.seed = 22;
    const engine::RenderResult r_loc = pipe->render(in, stream, nullptr, nullptr);
    require(r_loc.latent_t >= 13, "expected lat_t>=13 at 4.0s @ 12.5fps");
    const int tail_len = r_loc.latent_t - 9;

    engine::Options o_glb = base_opts;
    o_glb.extra = {"fps=12.5", "seconds=4.0", "window-frames=33", "window-blend=pin", "window-rope=global"};
    pipe->configure(o_glb, prof, stream, nullptr, nullptr);
    const engine::RenderResult r_glb = pipe->render(in, stream, nullptr, nullptr);

    const int hw = r_loc.latent_h * r_loc.latent_w;
    const auto w0_loc = slice_video_t(r_loc.latent, r_loc.latent_t, 0, 9, hw);
    const auto w0_glb = slice_video_t(r_glb.latent, r_glb.latent_t, 0, 9, hw);
    const auto w1_loc = slice_video_t(r_loc.latent, r_loc.latent_t, 9, tail_len, hw);
    const auto w1_glb = slice_video_t(r_glb.latent, r_glb.latent_t, 9, tail_len, hw);
    const double w0_diff = max_abs(w0_glb, to_f64(w0_loc));
    const double w1_rl2 = rel_l2(w1_glb, to_f64(w1_loc));
    require(w0_diff == 0.0, "local vs global RoPE Window 0 must be bit-exact");
    require(w1_rl2 > 1e-3, "local vs global RoPE Window 1 must differ measurably");
    std::printf("  [2] RoPE local vs global: W0 max_abs=%.2e, W1 rel_l2=%.3e\n", w0_diff, w1_rl2);
  }

  // Test 3: :w0 / :w1 ref scoping kill-proof.
  {
    std::vector<std::uint8_t> img_a(64u * 64u * 3u, 30u);
    std::vector<std::uint8_t> img_b(64u * 64u * 3u, 200u);
    std::vector<std::uint8_t> img_b_mut(64u * 64u * 3u, 10u);
    std::vector<std::uint8_t> img_a_mut(64u * 64u * 3u, 240u);
    for (std::size_t i = 0; i < img_b_mut.size(); i += 3) {
      img_b_mut[i] = static_cast<std::uint8_t>((i * 7u) & 255u);
      img_a_mut[i + 1] = static_cast<std::uint8_t>((i * 13u) & 255u);
    }

    engine::Options o_ref = base_opts;
    o_ref.extra = {
        "fps=12.5",
        "seconds=4.0",
        "window-frames=33",
        "window-blend=pin",
        "video-vae=" + parse::utf8_from_path(wan_ckpt),
    };
    pipe->configure(o_ref, prof, stream, nullptr, nullptr);

    auto run_refs = [&](const std::uint8_t* a_rgb, const std::uint8_t* b_rgb) {
      const std::array<tela_picture, 2> sheets = {{
          {a_rgb, 64, 64, 0.0, 0x1ULL},
          {b_rgb, 64, 64, 0.0, 0x2ULL},
      }};
      tela_inputs in{};
      in.prompt = "Keep @Image1";
      in.width = 32;
      in.height = 32;
      in.seed = 33;
      in.sheets = sheets.data();
      in.sheet_count = 2;
      return pipe->render(in, stream, nullptr, nullptr);
    };

    const engine::RenderResult r_base = run_refs(img_a.data(), img_b.data());
    const engine::RenderResult r_mut_w1 = run_refs(img_a.data(), img_b_mut.data());
    const engine::RenderResult r_mut_w0 = run_refs(img_a_mut.data(), img_b.data());
    const int hw = r_base.latent_h * r_base.latent_w;
    const int tail_len = r_base.latent_t - 9;

    const double w0_when_w1_mut = max_abs(slice_video_t(r_mut_w1.latent, r_mut_w1.latent_t, 0, 9, hw),
                                          to_f64(slice_video_t(r_base.latent, r_base.latent_t, 0, 9, hw)));
    const double w1_when_w1_mut = rel_l2(slice_video_t(r_mut_w1.latent, r_mut_w1.latent_t, 9, tail_len, hw),
                                         to_f64(slice_video_t(r_base.latent, r_base.latent_t, 9, tail_len, hw)));
    const double w0_when_w0_mut = rel_l2(slice_video_t(r_mut_w0.latent, r_mut_w0.latent_t, 0, 9, hw),
                                         to_f64(slice_video_t(r_base.latent, r_base.latent_t, 0, 9, hw)));
    require(w0_when_w1_mut == 0.0, "mutating :w1 ref must leave Window 0 bit-exact");
    require(w1_when_w1_mut > 1e-3, "mutating :w1 ref must alter Window 1");
    require(w0_when_w0_mut > 1e-3, "mutating :w0 ref must alter Window 0");
    std::printf("  [3] :w0/:w1 ref scoping: W0(mut :w1) max_abs=%.2e, W1(mut :w1) rel_l2=%.3e, W0(mut :w0) rel_l2=%.3e\n",
                w0_when_w1_mut, w1_when_w1_mut, w0_when_w0_mut);
  }

  // Test 4: Carry-pin, prefix_noise_aug=0.15, and warmup:2:5 transition.
  {
    engine::Options o_pin0 = base_opts;
    o_pin0.steps = 4;
    o_pin0.extra = {"fps=12.5", "seconds=4.0", "window-frames=33", "window-blend=pin", "prefix-noise-aug=0"};
    pipe->configure(o_pin0, prof, stream, nullptr, nullptr);
    tela_inputs in{};
    in.prompt = "A calm river";
    in.width = 32;
    in.height = 32;
    in.seed = 44;
    const engine::RenderResult r_pin0 = pipe->render(in, stream, nullptr, nullptr);

    engine::Options o_aug = o_pin0;
    o_aug.extra = {"fps=12.5", "seconds=4.0", "window-frames=33", "window-blend=pin", "prefix-noise-aug=0.15"};
    pipe->configure(o_aug, prof, stream, nullptr, nullptr);
    const engine::RenderResult r_aug = pipe->render(in, stream, nullptr, nullptr);

    const int hw = r_pin0.latent_h * r_pin0.latent_w;
    const int tail_len = r_pin0.latent_t - 9;
    const double w0_aug_diff = max_abs(slice_video_t(r_aug.latent, r_aug.latent_t, 0, 9, hw),
                                       to_f64(slice_video_t(r_pin0.latent, r_pin0.latent_t, 0, 9, hw)));
    const double w1_aug_rl2 = rel_l2(slice_video_t(r_aug.latent, r_aug.latent_t, 9, tail_len, hw),
                                     to_f64(slice_video_t(r_pin0.latent, r_pin0.latent_t, 9, tail_len, hw)));
    require(w0_aug_diff == 0.0, "prefix_noise_aug must not perturb Window 0");
    require(w1_aug_rl2 > 1e-3, "prefix_noise_aug=0.15 must measurably perturb Window 1 via pinned prefix");

    engine::Options o_warm = base_opts;
    o_warm.steps = 4;
    o_warm.extra = {"fps=12.5", "seconds=4.0", "window-frames=33", "window-blend=warmup:2:5"};
    pipe->configure(o_warm, prof, stream, nullptr, nullptr);
    const engine::RenderResult r_warm = pipe->render(in, stream, nullptr, nullptr);
    require(r_warm.step_ms.size() == 4u && !r_warm.latent.empty(), "warmup:2:5 completed 4 steps");
    for (float v : r_warm.latent) require(std::isfinite(v), "warmup:2:5 video finite");
    for (float v : r_warm.audio_latent) require(std::isfinite(v), "warmup:2:5 audio finite");
    std::printf("  [4] carry-pin + aug=0.15 + warmup:2:5: W0 max_abs=%.2e, W1 rel_l2=%.3e, warmup steps=%zu\n",
                w0_aug_diff, w1_aug_rl2, r_warm.step_ms.size());
  }

  // Test 6: Tight --vram-budget auto-window trigger across 2 consecutive renders + 0 B VRAM leak.
  pipe->release_vram(stream);
  gpu::sync_download(stream);
  VramScope vram;
  {
    engine::Options o_tight = base_opts;
    o_tight.vram_budget_bytes = std::size_t(32) << 20;
    o_tight.extra = {"fps=12.5", "seconds=4.0", "window-frames=0", "window-blend=average"};
    pipe->configure(o_tight, prof, stream, nullptr, nullptr);

    tela_inputs in{};
    in.prompt = "Auto window budget check";
    in.width = 32;
    in.height = 32;
    in.seed = 66;
    const engine::RenderResult r1 = pipe->render(in, stream, nullptr, nullptr);
    const engine::RenderResult r2 = pipe->render(in, stream, nullptr, nullptr);
    require(r1.latent.size() == r2.latent.size() && !r1.latent.empty(), "2 consecutive tight-budget renders ok");
    require(max_abs(r2.latent, to_f64(r1.latent)) == 0.0, "2 consecutive tight-budget renders deterministic");
    std::printf("  [6] tight --vram-budget auto-window (2 renders): deterministic bit-exact\n");
  }

  pipe->release_vram(stream);
  require(pipe->vram_mapped_bytes() == 0u, "release_vram leaves 0 mapped VRAM");
  pipe.reset();
  gpu::sync_download(stream);

  vram.check_clean("magi2_window_lifecycle");
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory_ledger healthy after magi2_window_lifecycle");

  std::printf("PASS magi2_window_lifecycle: all 6 Spec 7 L0 tests passed (0 B VRAM leak)\n");
  return 0;
}
