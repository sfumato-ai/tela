#pragma once

#include "common/test_support.h"
#include "core/bf16.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "models/magi2/config.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace tela::test::magi2 {

namespace fs = std::filesystem;

struct LoraDeltaSpec {
  std::string name;
  int slices = 1;
  int rows = 0;
  int cols = 0;
  int rank = 8;
  float alpha = 8.0f;
  float strength = 1.0f;
  std::vector<float> down;
  std::vector<float> up;
};

inline float det_val(std::uint64_t seed, std::size_t idx, float scale) noexcept {
  std::uint64_t x = seed ^ (static_cast<std::uint64_t>(idx) * 0x9E3779B97F4A7C15ULL);
  x ^= x >> 30;
  x *= 0xBF58476D1CE4E5B9ULL;
  x ^= x >> 27;
  x *= 0x94D049BB133111EBULL;
  x ^= x >> 31;
  const double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
  return static_cast<float>((u * 2.0 - 1.0) * scale);
}

inline void write_file_bytes(const fs::path& path, const void* data, std::size_t size) {
  std::FILE* fp = os::open_file_write(path);
  check::require(fp != nullptr, "open file for write: " + parse::utf8_from_path(path));
  check::require(std::fwrite(data, 1, size, fp) == size, "fwrite failed");
  check::require(std::fclose(fp) == 0, "fclose failed");
}

inline models::magi2::Config make_mini_dit_config() {
  models::magi2::Config c{};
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
  models::magi2::validate(c);
  return c;
}

inline void write_config_json(const fs::path& path, const models::magi2::Config& c) {
  const nlohmann::json j = {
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
  const std::string text = j.dump(2) + "\n";
  write_file_bytes(path, text.data(), text.size());
}

inline fs::path build_mini_dit_checkpoint(const fs::path& dir, const models::magi2::Config& c,
                                          const std::vector<LoraDeltaSpec>* fused_loras = nullptr,
                                          std::uint64_t seed_base = 100) {
  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> views;
  std::uint64_t seq = seed_base;

  auto find_lora = [&](const std::string& stem) -> const LoraDeltaSpec* {
    if (!fused_loras) return nullptr;
    for (const LoraDeltaSpec& d : *fused_loras) {
      if (d.name == stem) return &d;
    }
    return nullptr;
  };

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

  auto add_bf16_mat = [&](const std::string& stem, int rows, int cols, float scale) {
    const std::uint64_t s = seq++;
    const std::size_t n = std::size_t(rows) * std::size_t(cols);
    std::vector<float> wf(n);
    for (std::size_t i = 0; i < n; ++i) wf[i] = bf16::to_f32(bf16::from_f32(det_val(s, i, scale)));
    if (const LoraDeltaSpec* ld = find_lora(stem)) {
      const float sc = ld->strength * (ld->alpha / static_cast<float>(ld->rank));
      const int slice_rows = ld->rows;
      for (int sl = 0; sl < ld->slices; ++sl) {
        const float* a = ld->down.data() + std::size_t(sl) * ld->rank * ld->cols;
        const float* b = ld->up.data() + std::size_t(sl) * slice_rows * ld->rank;
        for (int r = 0; r < slice_rows; ++r) {
          float* dst_row = wf.data() + std::size_t(sl * slice_rows + r) * std::size_t(cols);
          for (int k = 0; k < cols; ++k) {
            double acc = 0.0;
            for (int rk = 0; rk < ld->rank; ++rk) {
              acc += static_cast<double>(b[std::size_t(r) * ld->rank + rk]) *
                     static_cast<double>(a[std::size_t(rk) * cols + k]);
            }
            dst_row[k] += static_cast<float>(acc * sc);
          }
        }
      }
    }
    std::vector<std::byte> buf(n * sizeof(std::uint16_t));
    auto* u = reinterpret_cast<std::uint16_t*>(buf.data());
    for (std::size_t i = 0; i < n; ++i) u[i] = bf16::from_f32(wf[i]);
    const std::byte* p = buf.data();
    const std::size_t b = buf.size();
    store.push_back(std::move(buf));
    views.emplace_back(stem + ".weight", TensorView{Dtype::bf16, {rows, cols}, p, b});
  };

  auto add_bf16_3d = [&](const std::string& name, int d0, int d1, int d2, float scale) {
    const std::uint64_t s = seq++;
    const std::size_t n = std::size_t(d0) * std::size_t(d1) * std::size_t(d2);
    std::vector<std::byte> buf(n * sizeof(std::uint16_t));
    auto* u = reinterpret_cast<std::uint16_t*>(buf.data());
    for (std::size_t i = 0; i < n; ++i) u[i] = bf16::from_f32(det_val(s, i, scale));
    const std::byte* p = buf.data();
    const std::size_t b = buf.size();
    store.push_back(std::move(buf));
    views.emplace_back(name, TensorView{Dtype::bf16, {d0, d1, d2}, p, b});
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

    add_bf16_mat(p + "attention.linear_qkv", ma * c.qkv_rows(), c.hidden, 0.008f);
    add_bf16_mat(p + "attention.linear_proj", ma * c.hidden, c.q_dim(), 0.008f);

    if (!c.is_moe_layer(l)) {
      add_bf16_mat(p + "mlp.gate_up_proj", 3 * 2 * c.intermediate_size, c.hidden, 0.008f);
      add_bf16_mat(p + "mlp.down_proj", 3 * c.hidden, c.intermediate_size, 0.008f);
    } else {
      add_bf16_mat(p + "mlp.split_linear", c.split_merge_intermediate, c.hidden, 0.008f);
      add_bf16_mat(p + "mlp.merge_linear", c.hidden, c.split_merge_intermediate, 0.008f);
      add_bf16_mat(p + "mlp.shared_gate_up_proj", 2 * c.shared_intermediate, c.hidden, 0.008f);
      add_bf16_mat(p + "mlp.shared_down_proj", c.hidden, c.shared_intermediate, 0.008f);
      add_bf16_mat(p + "mlp.modality_gate_up_proj", 3 * 2 * c.modality_intermediate, c.hidden, 0.008f);
      add_bf16_mat(p + "mlp.modality_down_proj", 3 * c.hidden, c.modality_intermediate, 0.008f);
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
      add_bf16_3d(p + "mlp.moe_mlp.W_gate_up", c.moe_total_experts(), 2 * c.expert_intermediate, c.moe_d_head(), 0.01f);
      add_bf16_3d(p + "mlp.moe_mlp.W_down", c.moe_total_experts(), c.moe_d_head(), c.expert_intermediate, 0.01f);
    }
  }

  fs::create_directories(dir);
  write_config_json(dir / "config.json", c);
  write_safetensors(dir / "model.safetensors", views);
  return dir / "model.safetensors";
}

inline fs::path build_mini_qwen35_with_vision(const fs::path& dir, int hidden) {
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

inline fs::path build_mini_wan_vae_encoder(const fs::path& path, int z_dim, bool varied_weights = true) {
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
  auto push_f = [&](const std::string& name, std::vector<std::int64_t> shape, float scale, float offset,
                    float const_val) {
    const std::uint64_t s = seq++;
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<float> v(n, const_val);
    if (varied_weights) {
      for (std::size_t i = 0; i < n; ++i) v[i] = offset + det_val(s, i, scale);
    }
    store.push_back(T{name, std::move(shape), std::move(v)});
  };
  auto push_conv = [&](const std::string& pfx, int co, int ci, int kt, int kh, int kw, bool is_3d) {
    if (is_3d) push_f(pfx + ".weight", {co, ci, kt, kh, kw}, 0.04f, 0.0f, 0.01f);
    else push_f(pfx + ".weight", {co, ci, kh, kw}, 0.04f, 0.0f, 0.01f);
    push_f(pfx + ".bias", {co}, 0.01f, 0.0f, 0.0f);
  };
  auto push_res = [&](const std::string& pfx, int ci, int co) {
    push_f(pfx + ".residual.0.gamma", {ci, 1, 1, 1}, 0.05f, 1.0f, 1.0f);
    push_conv(pfx + ".residual.2", co, ci, 3, 3, 3, true);
    push_f(pfx + ".residual.3.gamma", {co, 1, 1, 1}, 0.05f, 1.0f, 1.0f);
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
  push_f("encoder.middle.1.norm.gamma", {mid_c, 1, 1}, 0.05f, 1.0f, 1.0f);
  push_conv("encoder.middle.1.to_qkv", mid_c * 3, mid_c, 1, 1, 1, false);
  push_conv("encoder.middle.1.proj", mid_c, mid_c, 1, 1, 1, false);
  push_res("encoder.middle.2", mid_c, mid_c);
  push_f("encoder.head.0.gamma", {mid_c, 1, 1, 1}, 0.05f, 1.0f, 1.0f);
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

}  // namespace tela::test::magi2
