#include "models/qwen35/weights.h"

#include "core/bf16.h"
#include "core/checked.h"
#include "core/json.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "kernels/linear/convrot.h"
#include "models/common/quant_meta.h"
#include "seppia_shim/repack.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::qwen35 {
namespace {

namespace sw = seppia::weights;
namespace fs = std::filesystem;

constexpr std::size_t k_align = 256u;

std::optional<nlohmann::json> try_load_config_json(const fs::path& explicit_path, const fs::path& ckpt_dir) {
  constexpr std::size_t k_max_bytes = std::size_t(16) << 20;
  std::error_code ec;
  fs::path target = explicit_path;
  if (target.empty() && !ckpt_dir.empty()) {
    const fs::path sibling = ckpt_dir / "config.json";
    if (fs::is_regular_file(sibling, ec)) target = sibling;
  }
  if (target.empty()) return std::nullopt;
  if (!fs::is_regular_file(target, ec)) {
    throw std::runtime_error("qwen35: config.json not found: " + parse::utf8_from_path(target));
  }
  return parse::json_checked(os::read_file_bounded(target, k_max_bytes, "qwen35"), k_max_bytes);
}

std::string detect_hf_prefix(const Safetensors& st) {
  if (st.has("model.language_model.embed_tokens.weight") ||
      st.has("model.language_model.layers.0.input_layernorm.weight")) {
    return "model.language_model.";
  }
  if (st.has("model.embed_tokens.weight") || st.has("model.layers.0.input_layernorm.weight")) {
    return "model.";
  }
  if (st.has("language_model.embed_tokens.weight") ||
      st.has("language_model.layers.0.input_layernorm.weight")) {
    return "language_model.";
  }
  throw std::runtime_error("qwen35: unrecognized Safetensors key prefix in " + parse::utf8_from_path(st.path()));
}

bool st_has_linear(const Safetensors& st, std::string_view stem) {
  return st.has(std::string(stem) + ".weight") || st.has(std::string(stem) + ".trellis");
}

std::pair<int, int> st_linear_shape(const Safetensors& st, std::string_view stem) {
  const std::string trellis = std::string(stem) + ".trellis";
  if (st.has(trellis)) {
    const TensorView& tv = st.at(trellis);
    TELA_CHECK(tv.shape.size() == 3, "qwen35: EXL3 trellis must be 3D: " + trellis);
    return {static_cast<int>(tv.shape[1] * 16), static_cast<int>(tv.shape[0] * 16)};
  }
  const std::string wname = std::string(stem) + ".weight";
  const TensorView& tv = st.at(wname);
  TELA_CHECK(tv.shape.size() == 2, "qwen35: linear weight must be 2D: " + wname);
  int rows = static_cast<int>(tv.shape[0]);
  int cols = static_cast<int>(tv.shape[1]);
  if (tv.dtype == Dtype::u8 || (tv.dtype == Dtype::i8 && st.has(std::string(stem) + ".weight_codebook"))) {
    cols *= 2;
  }
  return {rows, cols};
}

void validate_config(const Config& cfg) {
  TELA_CHECK(cfg.num_layers > 0, "qwen35: num_layers must be positive");
  TELA_CHECK(cfg.hidden > 0 && (cfg.hidden % 8) == 0, "qwen35: invalid hidden size");
  TELA_CHECK(cfg.inter > 0 && (cfg.inter % 8) == 0, "qwen35: invalid intermediate size");
  TELA_CHECK(cfg.vocab > 0, "qwen35: invalid vocab size");
  TELA_CHECK(cfg.q_heads > 0 && cfg.kv_heads > 0 && (cfg.q_heads % cfg.kv_heads) == 0,
             "qwen35: invalid full-attention heads");
  TELA_CHECK(cfg.head_dim > 0 && cfg.head_dim <= 256 && (cfg.head_dim % 8) == 0,
             "qwen35: invalid full-attention head_dim");
  TELA_CHECK(cfg.rotary_dim >= 0 && cfg.rotary_dim <= cfg.head_dim && (cfg.rotary_dim & 1) == 0,
             "qwen35: invalid rotary_dim");
  if (cfg.rotary_dim > 0) {
    TELA_CHECK(cfg.mrope_section[0] >= 0 && cfg.mrope_section[1] >= 0 && cfg.mrope_section[2] >= 0 &&
                   (cfg.mrope_section[0] + cfg.mrope_section[1] + cfg.mrope_section[2]) * 2 == cfg.rotary_dim,
               "qwen35: mrope_section must be non-negative and sum to rotary_dim / 2");
  }
  TELA_CHECK(cfg.rms_eps > 0.0f && std::isfinite(cfg.rms_eps), "qwen35: invalid rms_eps");
  TELA_CHECK(cfg.rope_theta > 0.0f && std::isfinite(cfg.rope_theta), "qwen35: invalid rope_theta");
  TELA_CHECK(static_cast<int>(cfg.layer_kinds.size()) == cfg.num_layers, "qwen35: layer_kinds size mismatch");
  bool has_gdn = false;
  for (LayerKind kind : cfg.layer_kinds) {
    if (kind == LayerKind::gdn) has_gdn = true;
  }
  if (has_gdn) {
    TELA_CHECK(cfg.gdn_k_heads > 0 && cfg.gdn_v_heads > 0 && (cfg.gdn_v_heads % cfg.gdn_k_heads) == 0,
               "qwen35: invalid GDN head counts");
    TELA_CHECK(cfg.gdn_head_dim == 128 && cfg.gdn_conv_k == 4,
               "qwen35: GDN prefill requires head_dim=128 and conv_k=4");
  }
  if (cfg.vision.valid()) {
    const VisionConfig& vc = cfg.vision;
    TELA_CHECK(std::isfinite(vc.eps) && vc.eps > 0.0f, "qwen35: vision eps must be finite and positive");
    TELA_CHECK(vc.hidden > 0 && vc.hidden <= (1 << 20) && (vc.hidden % 8) == 0,
               "qwen35: vision hidden must be a positive multiple of 8");
    TELA_CHECK(vc.heads > 0 && (vc.hidden % vc.heads) == 0, "qwen35: invalid vision num_heads");
    TELA_CHECK(vc.head_dim > 0 && vc.head_dim == vc.hidden / vc.heads && (vc.head_dim % 2) == 0,
               "qwen35: vision head_dim must be positive and even");
    TELA_CHECK(vc.ffn > 0 && vc.ffn <= (1 << 20) && (vc.ffn % 8) == 0,
               "qwen35: vision ffn must be a positive multiple of 8");
    TELA_CHECK(vc.out_hidden == cfg.hidden, "qwen35: vision out_hidden must match text hidden");
    TELA_CHECK(vc.patch_size > 0 && vc.patch_size <= 1024 && vc.temporal_patch > 0 && vc.temporal_patch <= 16 &&
                   vc.spatial_merge > 0 && vc.spatial_merge <= 16 && vc.pos_grid > 0 && vc.pos_grid <= 4096,
               "qwen35: vision patch_size/temporal_patch/spatial_merge/pos_grid out of bounds");
    const std::size_t pcols = checked::mul(checked::mul(std::size_t(3), std::size_t(vc.temporal_patch)),
                                           checked::mul(std::size_t(vc.patch_size), std::size_t(vc.patch_size)));
    TELA_CHECK(pcols <= static_cast<std::size_t>(std::numeric_limits<int>::max()) && (pcols % 8u) == 0u,
               "qwen35: vision patch_cols must be a positive multiple of 8");
    const std::size_t mcols = checked::mul(std::size_t(vc.hidden),
                                           checked::mul(std::size_t(vc.spatial_merge), std::size_t(vc.spatial_merge)));
    TELA_CHECK(mcols <= static_cast<std::size_t>(std::numeric_limits<int>::max()) && (mcols % 8u) == 0u,
               "qwen35: vision merged_cols must be a positive multiple of 8");
  }
}

std::string_view detect_gguf_vision_prefix(const sw::gguf::File& gf) noexcept {
  if (gf.contains("v.patch_embd.weight") && gf.contains("v.position_embd.weight")) return "v.";
  if (gf.contains("model.visual.patch_embed.proj.weight") && gf.contains("model.visual.pos_embed.weight")) {
    return "model.visual.";
  }
  if (gf.contains("visual.patch_embed.proj.weight") && gf.contains("visual.pos_embed.weight")) {
    return "visual.";
  }
  return {};
}

VisionConfig probe_gguf_vision(const sw::gguf::File& gf, int text_hidden) {
  VisionConfig vc{};
  const std::string_view prefix_sv = detect_gguf_vision_prefix(gf);
  if (prefix_sv.empty()) return vc;
  const std::string prefix(prefix_sv);
  vc.prefix = prefix;
  const bool clip_style = (prefix_sv == "v.");

  const std::string pe_name = clip_style ? "v.patch_embd.weight" : (prefix + "patch_embed.proj.weight");
  const std::string pe1_name = pe_name + ".1";
  const auto& pe = gf.require(pe_name);
  TELA_CHECK(sw::is_float_storage(pe.storage), "qwen35: GGUF vision " + pe_name + " must have float storage");
  const bool has_t1 = gf.contains(pe1_name);
  if (pe.ne.size() == 4) {
    TELA_CHECK(pe.ne[0] > 0 && pe.ne[0] == pe.ne[1] && pe.ne[2] == 3 && pe.ne[3] > 0,
               "qwen35: GGUF vision patch_embd.weight 4D shape must be [patch, patch, 3, hidden]");
    vc.patch_size = checked::narrow<int>(pe.ne[0]);
    TELA_CHECK(vc.patch_size > 0 && vc.patch_size <= 1024, "qwen35: GGUF vision patch_size out of range");
    vc.hidden = checked::narrow<int>(pe.ne[3]);
    if (has_t1) {
      const auto& pe1 = gf.require(pe1_name);
      TELA_CHECK(pe1.ne == pe.ne && sw::is_float_storage(pe1.storage),
                 "qwen35: GGUF vision patch_embd.weight.1 shape/storage mismatch");
      vc.temporal_patch = 2;
    } else {
      vc.temporal_patch = 1;
    }
  } else if (pe.ne.size() == 2) {
    TELA_CHECK(pe.ne[0] > 0 && pe.ne[1] > 0, "qwen35: GGUF vision patch_embd.weight 2D dims must be positive");
    vc.hidden = checked::narrow<int>(pe.ne[1]);
    const std::int64_t ps_kv = gf.kv_i64("clip.vision.patch_size").value_or(16);
    TELA_CHECK(ps_kv > 0 && ps_kv <= 1024, "qwen35: GGUF vision patch_size out of range");
    vc.patch_size = static_cast<int>(ps_kv);
    const std::size_t base_cols =
        checked::mul(std::size_t(3), checked::mul(std::size_t(vc.patch_size), std::size_t(vc.patch_size)));
    const std::size_t ne0 = checked::narrow<std::size_t>(pe.ne[0]);
    TELA_CHECK(ne0 > 0 && (ne0 % base_cols) == 0u, "qwen35: GGUF vision 2D patch_embd cols not divisible by 3*patch^2");
    const int t_per = checked::narrow<int>(ne0 / base_cols);
    if (has_t1) {
      const auto& pe1 = gf.require(pe1_name);
      TELA_CHECK(pe1.ne == pe.ne && sw::is_float_storage(pe1.storage) && t_per == 1,
                 "qwen35: GGUF vision patch_embd.weight.1 2D shape/storage mismatch");
      vc.temporal_patch = 2;
    } else {
      vc.temporal_patch = t_per;
    }
  } else {
    throw std::runtime_error("qwen35: GGUF vision " + pe_name + " must be 2D or 4D");
  }

  const std::string pos_name = clip_style ? "v.position_embd.weight" : (prefix + "pos_embed.weight");
  const auto& pos = gf.require(pos_name);
  TELA_CHECK(pos.ne.size() == 2 && pos.ne[0] == vc.hidden && pos.ne[1] > 0,
             "qwen35: GGUF vision position_embd shape mismatch");
  const std::uint64_t npos = checked::narrow<std::uint64_t>(pos.ne[1]);
  const std::uint64_t side = static_cast<std::uint64_t>(std::llround(std::sqrt(static_cast<double>(npos))));
  TELA_CHECK(side > 0u && side <= 4096u && side * side == npos,
             "qwen35: GGUF vision position_embd must be a square grid");
  vc.pos_grid = static_cast<int>(side);

  int vblocks = 0;
  while (gf.contains(clip_style ? ("v.blk." + std::to_string(vblocks) + ".ln1.weight")
                                : (prefix + "blocks." + std::to_string(vblocks) + ".norm1.weight"))) {
    ++vblocks;
  }
  TELA_CHECK(vblocks > 0, "qwen35: GGUF vision tower has no blocks");
  vc.depth = vblocks;

  const auto& ffn_t = gf.require(clip_style ? "v.blk.0.ffn_up.weight" : (prefix + "blocks.0.mlp.linear_fc1.weight"));
  TELA_CHECK(ffn_t.ne.size() == 2 && ffn_t.ne[0] == vc.hidden && ffn_t.ne[1] > 0,
             "qwen35: GGUF vision ffn_up shape mismatch");
  vc.ffn = checked::narrow<int>(ffn_t.ne[1]);

  const auto& fc2_t = gf.require(clip_style ? "mm.2.weight" : (prefix + "merger.linear_fc2.weight"));
  TELA_CHECK(fc2_t.ne.size() == 2 && fc2_t.ne[0] > 0 && fc2_t.ne[1] > 0,
             "qwen35: GGUF vision merger out projection shape mismatch");
  vc.out_hidden = checked::narrow<int>(fc2_t.ne[1]);
  const std::uint64_t mcols = checked::narrow<std::uint64_t>(fc2_t.ne[0]);
  TELA_CHECK(vc.hidden > 0 && (mcols % static_cast<std::uint64_t>(vc.hidden)) == 0u,
             "qwen35: GGUF vision merger cols must be a positive multiple of vision hidden");
  const std::uint64_t m2 = mcols / static_cast<std::uint64_t>(vc.hidden);
  const std::uint64_t ms = static_cast<std::uint64_t>(std::llround(std::sqrt(static_cast<double>(m2))));
  TELA_CHECK(ms > 0u && ms <= 16u && ms * ms == m2, "qwen35: GGUF vision merger spatial_merge must be a positive square");
  vc.spatial_merge = static_cast<int>(ms);

  if (const auto h_kv = gf.kv_i64("clip.vision.attention.head_count")) {
    TELA_CHECK(*h_kv > 0 && *h_kv <= vc.hidden, "qwen35: invalid GGUF vision head_count");
    vc.heads = static_cast<int>(*h_kv);
  } else {
    vc.heads = (vc.hidden == 1152) ? 16 : std::max(1, vc.hidden / 72);
  }
  TELA_CHECK(vc.heads > 0 && (vc.hidden % vc.heads) == 0, "qwen35: invalid GGUF vision num_heads");
  vc.head_dim = vc.hidden / vc.heads;
  if (const auto eps = gf.kv_f64("clip.vision.attention.layer_norm_epsilon")) {
    TELA_CHECK(std::isfinite(*eps) && *eps > 0.0, "qwen35: GGUF vision layer_norm_epsilon must be finite and positive");
    vc.eps = static_cast<float>(*eps);
  }
  TELA_CHECK(vc.out_hidden == text_hidden,
             "qwen35: GGUF vision out_hidden (" + std::to_string(vc.out_hidden) + ") must match text hidden (" +
                 std::to_string(text_hidden) + ")");
  return vc;
}

Config probe_gguf_config(const sw::gguf::File& gguf, const sw::gguf::File* vision_gguf) {
  Config cfg{};
  cfg.is_gguf = true;
  cfg.hf_prefix.clear();

  const std::string arch = std::string(gguf.kv_string("general.architecture").value_or("qwen35"));
  auto kv_int = [&](std::string_view suffix, int fallback) -> int {
    const std::string key = arch + "." + std::string(suffix);
    if (const auto v = gguf.kv_i64(key)) return static_cast<int>(*v);
    if (const auto v = gguf.kv_u64(key)) return static_cast<int>(*v);
    return fallback;
  };
  auto kv_float = [&](std::string_view suffix, float fallback) -> float {
    const std::string key = arch + "." + std::string(suffix);
    if (const auto v = gguf.kv_f64(key)) return static_cast<float>(*v);
    return fallback;
  };

  cfg.num_layers = kv_int("block_count", 0);
  const int nextn = kv_int("nextn_predict_layers", 0);
  if (nextn > 0 && cfg.num_layers > nextn) {
    const std::string p = "blk." + std::to_string(cfg.num_layers - nextn) + ".";
    if (gguf.contains(p + "nextn.eh_proj.weight") || !gguf.contains(p + "attn_norm.weight")) {
      cfg.num_layers -= nextn;
    }
  }
  int detected_layers = 0;
  while (gguf.contains("blk." + std::to_string(detected_layers) + ".attn_norm.weight")) ++detected_layers;
  if (detected_layers > 0 && (cfg.num_layers <= 0 || detected_layers < cfg.num_layers)) {
    cfg.num_layers = detected_layers;
  }
  cfg.hidden = kv_int("embedding_length", 0);
  cfg.inter = kv_int("feed_forward_length", 0);
  cfg.q_heads = kv_int("attention.head_count", 0);
  cfg.kv_heads = kv_int("attention.head_count_kv", 0);
  cfg.head_dim = kv_int("attention.key_length", 256);
  cfg.rotary_dim = kv_int("rope.dimension_count", 64);
  cfg.rope_theta = kv_float("rope.freq_base", 10000000.0f);
  cfg.rms_eps = kv_float("attention.layer_norm_rms_epsilon", 1e-6f);
  cfg.full_attn_interval = kv_int("full_attention_interval", 4);
  cfg.gdn_k_heads = kv_int("ssm.group_count", 16);
  cfg.gdn_v_heads = kv_int("ssm.time_step_rank", 48);
  cfg.gdn_head_dim = kv_int("ssm.state_size", 128);
  cfg.gdn_conv_k = kv_int("ssm.conv_kernel", 4);

  const auto& emb = gguf.require("token_embd.weight");
  TELA_CHECK(emb.ne.size() == 2, "qwen35: GGUF token_embd.weight must be 2D");
  if (cfg.hidden <= 0) cfg.hidden = static_cast<int>(emb.ne[0]);
  cfg.vocab = static_cast<int>(emb.ne[1]);

  cfg.layer_kinds.resize(static_cast<std::size_t>(std::max(0, cfg.num_layers)));
  bool checked_full = false;
  for (int l = 0; l < cfg.num_layers; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const bool is_gdn = gguf.contains(p + "ssm_a") || gguf.contains(p + "ssm_conv1d.weight");
    cfg.layer_kinds[static_cast<std::size_t>(l)] = is_gdn ? LayerKind::gdn : LayerKind::full_attn;
    if (!is_gdn && !checked_full) {
      checked_full = true;
      cfg.has_qk_norm = gguf.contains(p + "attn_q_norm.weight") && gguf.contains(p + "attn_k_norm.weight");
      if (const auto* q = gguf.find(p + "attn_q.weight")) {
        TELA_CHECK(q->ne.size() == 2, "qwen35: GGUF attn_q.weight must be 2D");
        cfg.has_attn_gate = (static_cast<int>(q->ne[1]) == 2 * cfg.q_heads * cfg.head_dim);
      }
    }
  }
  if (detail::has_gguf_vision(gguf)) {
    cfg.vision = probe_gguf_vision(gguf, cfg.hidden);
  } else if (vision_gguf != nullptr) {
    TELA_CHECK(detail::has_gguf_vision(*vision_gguf),
               "qwen35: sidecar GGUF does not contain a compatible Qwen3.5 vision tower");
    cfg.vision = probe_gguf_vision(*vision_gguf, cfg.hidden);
  }
  validate_config(cfg);
  return cfg;
}

Config probe_safetensors_config(const Safetensors& st, const fs::path& config_json) {
  Config cfg{};
  cfg.is_gguf = false;
  cfg.hf_prefix = detect_hf_prefix(st);

  if (const auto jopt = try_load_config_json(config_json, st.config_dir())) {
    const nlohmann::json& root = *jopt;
    const nlohmann::json& tc =
        (root.is_object() && root.contains("text_config") && root["text_config"].is_object()) ? root["text_config"]
                                                                                               : root;
    auto read_i = [&](const char* k, int& dst) {
      if (tc.contains(k) && tc[k].is_number_integer()) dst = tc[k].get<int>();
    };
    auto read_f = [&](const char* k, float& dst) {
      if (tc.contains(k) && tc[k].is_number()) dst = tc[k].get<float>();
    };
    read_i("num_hidden_layers", cfg.num_layers);
    read_i("hidden_size", cfg.hidden);
    read_i("intermediate_size", cfg.inter);
    read_i("vocab_size", cfg.vocab);
    read_i("num_attention_heads", cfg.q_heads);
    read_i("num_key_value_heads", cfg.kv_heads);
    read_i("head_dim", cfg.head_dim);
    read_i("full_attention_interval", cfg.full_attn_interval);
    read_f("rms_norm_eps", cfg.rms_eps);
    read_f("rope_theta", cfg.rope_theta);
    read_i("linear_num_key_heads", cfg.gdn_k_heads);
    read_i("linear_num_value_heads", cfg.gdn_v_heads);
    read_i("linear_key_head_dim", cfg.gdn_head_dim);
    read_i("linear_conv_kernel_dim", cfg.gdn_conv_k);
    if (tc.contains("attn_output_gate") && tc["attn_output_gate"].is_boolean()) {
      cfg.has_attn_gate = tc["attn_output_gate"].get<bool>();
    }
    if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
      const auto& rp = tc["rope_parameters"];
      if (rp.contains("rope_theta") && rp["rope_theta"].is_number()) cfg.rope_theta = rp["rope_theta"].get<float>();
      if (rp.contains("partial_rotary_factor") && rp["partial_rotary_factor"].is_number()) {
        const float factor = rp["partial_rotary_factor"].get<float>();
        cfg.rotary_dim = static_cast<int>(std::lround(double(cfg.head_dim) * double(factor)));
      }
      if (rp.contains("mrope_interleaved") && rp["mrope_interleaved"].is_boolean()) {
        cfg.mrope_interleaved = rp["mrope_interleaved"].get<bool>();
      }
      if (rp.contains("mrope_section") && rp["mrope_section"].is_array() && rp["mrope_section"].size() == 3) {
        for (int k = 0; k < 3; ++k) {
          if (rp["mrope_section"][k].is_number_integer()) cfg.mrope_section[k] = rp["mrope_section"][k].get<int>();
        }
      }
    } else if (tc.contains("partial_rotary_factor") && tc["partial_rotary_factor"].is_number()) {
      const float factor = tc["partial_rotary_factor"].get<float>();
      cfg.rotary_dim = static_cast<int>(std::lround(double(cfg.head_dim) * double(factor)));
    }
    if (root.is_object() && root.contains("vision_config") && root["vision_config"].is_object()) {
      const auto& vc = root["vision_config"];
      auto read_vi = [&](const char* k, int& dst) {
        if (vc.contains(k) && vc[k].is_number_integer()) dst = vc[k].get<int>();
      };
      read_vi("depth", cfg.vision.depth);
      read_vi("hidden_size", cfg.vision.hidden);
      read_vi("num_heads", cfg.vision.heads);
      read_vi("intermediate_size", cfg.vision.ffn);
      read_vi("out_hidden_size", cfg.vision.out_hidden);
      read_vi("patch_size", cfg.vision.patch_size);
      read_vi("temporal_patch_size", cfg.vision.temporal_patch);
      read_vi("spatial_merge_size", cfg.vision.spatial_merge);
      if (vc.contains("num_position_embeddings") && vc["num_position_embeddings"].is_number_integer()) {
        const int npos = vc["num_position_embeddings"].get<int>();
        const int side = static_cast<int>(std::lround(std::sqrt(double(npos))));
        if (side > 0 && side * side == npos) cfg.vision.pos_grid = side;
      }
    }
  }

  const std::string emb_name = cfg.hf_prefix + "embed_tokens.weight";
  if (st.has(emb_name)) {
    const TensorView& emb = st.at(emb_name);
    TELA_CHECK(emb.shape.size() == 2, "qwen35: embed_tokens.weight must be 2D");
    cfg.vocab = static_cast<int>(emb.shape[0]);
    if (cfg.hidden <= 0) cfg.hidden = static_cast<int>(emb.shape[1]);
  }

  int detected_layers = 0;
  while (st.has(cfg.hf_prefix + "layers." + std::to_string(detected_layers) + ".input_layernorm.weight")) {
    ++detected_layers;
  }
  TELA_CHECK(detected_layers > 0, "qwen35: no transformer layers found in Safetensors");
  if (cfg.num_layers <= 0 || detected_layers < cfg.num_layers) cfg.num_layers = detected_layers;

  const TensorView& ln0 = st.at(cfg.hf_prefix + "layers.0.input_layernorm.weight");
  TELA_CHECK(ln0.shape.size() == 1, "qwen35: input_layernorm must be 1D");
  cfg.hidden = static_cast<int>(ln0.shape[0]);

  cfg.layer_kinds.resize(static_cast<std::size_t>(cfg.num_layers));
  bool probed_gdn = false;
  bool probed_full = false;
  for (int l = 0; l < cfg.num_layers; ++l) {
    const std::string lp = cfg.hf_prefix + "layers." + std::to_string(l) + ".";
    const bool is_gdn = st.has(lp + "linear_attn.A_log") || st_has_linear(st, lp + "linear_attn.in_proj_qkv");
    cfg.layer_kinds[static_cast<std::size_t>(l)] = is_gdn ? LayerKind::gdn : LayerKind::full_attn;
    if (cfg.inter <= 0 && st_has_linear(st, lp + "mlp.gate_proj")) {
      cfg.inter = st_linear_shape(st, lp + "mlp.gate_proj").first;
    }
    if (is_gdn && !probed_gdn) {
      probed_gdn = true;
      const TensorView& a_log = st.at(lp + "linear_attn.A_log");
      cfg.gdn_v_heads = static_cast<int>(a_log.shape[0]);
      const TensorView& norm = st.at(lp + "linear_attn.norm.weight");
      cfg.gdn_head_dim = static_cast<int>(norm.shape[0]);
      TELA_CHECK(cfg.gdn_head_dim > 0, "qwen35: invalid GDN head_dim");
      const TensorView& conv = st.at(lp + "linear_attn.conv1d.weight");
      cfg.gdn_conv_k = static_cast<int>(conv.shape.back());
      const int qkv_dim = static_cast<int>(conv.shape[0]);
      const int total_heads = qkv_dim / cfg.gdn_head_dim;
      cfg.gdn_k_heads = (total_heads - cfg.gdn_v_heads) / 2;
    } else if (!is_gdn && !probed_full) {
      probed_full = true;
      cfg.has_qk_norm = st.has(lp + "self_attn.q_norm.weight") && st.has(lp + "self_attn.k_norm.weight");
      if (cfg.has_qk_norm) {
        cfg.head_dim = static_cast<int>(st.at(lp + "self_attn.q_norm.weight").shape[0]);
      }
      TELA_CHECK(cfg.head_dim > 0, "qwen35: invalid full-attention head_dim");
      const auto [q_rows, q_cols] = st_linear_shape(st, lp + "self_attn.q_proj");
      const auto [k_rows, k_cols] = st_linear_shape(st, lp + "self_attn.k_proj");
      const auto [o_rows, o_cols] = st_linear_shape(st, lp + "self_attn.o_proj");
      (void)q_cols;
      (void)k_cols;
      (void)o_rows;
      cfg.q_heads = o_cols / cfg.head_dim;
      cfg.kv_heads = k_rows / cfg.head_dim;
      cfg.has_attn_gate = (q_rows == 2 * cfg.q_heads * cfg.head_dim);
    }
  }
  std::string vis_prefix;
  if (st.has("model.visual.patch_embed.proj.weight") && st.has("model.visual.pos_embed.weight")) {
    vis_prefix = "model.visual.";
  } else if (st.has("visual.patch_embed.proj.weight") && st.has("visual.pos_embed.weight")) {
    vis_prefix = "visual.";
  }
  if (!vis_prefix.empty()) {
    VisionConfig& vc = cfg.vision;
    vc.prefix = vis_prefix;
    const TensorView& pe = st.at(vis_prefix + "patch_embed.proj.weight");
    TELA_CHECK(!pe.shape.empty() && pe.shape[0] > 0, "qwen35: vision patch_embed.proj.weight shape is empty");
    vc.hidden = static_cast<int>(pe.shape[0]);
    if (pe.shape.size() == 5) {
      TELA_CHECK(pe.shape[1] == 3 && pe.shape[2] > 0 && pe.shape[3] > 0 && pe.shape[3] == pe.shape[4],
                 "qwen35: vision patch_embed.proj.weight must be [hidden, 3, tpatch, patch, patch]");
      vc.temporal_patch = static_cast<int>(pe.shape[2]);
      vc.patch_size = static_cast<int>(pe.shape[3]);
    }
    const TensorView& pos = st.at(vis_prefix + "pos_embed.weight");
    TELA_CHECK(pos.shape.size() == 2 && pos.shape[1] == vc.hidden, "qwen35: vision pos_embed shape mismatch");
    const int npos = static_cast<int>(pos.shape[0]);
    const int side = static_cast<int>(std::lround(std::sqrt(double(npos))));
    TELA_CHECK(side > 0 && side * side == npos, "qwen35: vision pos_embed must be a square grid");
    vc.pos_grid = side;
    int vblocks = 0;
    while (st.has(vis_prefix + "blocks." + std::to_string(vblocks) + ".norm1.weight")) ++vblocks;
    TELA_CHECK(vblocks > 0, "qwen35: vision tower has no blocks");
    vc.depth = vblocks;
    if (st_has_linear(st, vis_prefix + "blocks.0.mlp.linear_fc1")) {
      vc.ffn = st_linear_shape(st, vis_prefix + "blocks.0.mlp.linear_fc1").first;
    }
    if (st_has_linear(st, vis_prefix + "merger.linear_fc2")) {
      const auto [out_h, mcols] = st_linear_shape(st, vis_prefix + "merger.linear_fc2");
      vc.out_hidden = out_h;
      TELA_CHECK(vc.hidden > 0 && mcols > 0 && (mcols % vc.hidden) == 0,
                 "qwen35: vision merger.linear_fc2 cols must be a positive multiple of vision hidden");
      const int m2 = mcols / vc.hidden;
      const int ms = static_cast<int>(std::lround(std::sqrt(double(m2))));
      TELA_CHECK(ms > 0 && ms * ms == m2, "qwen35: vision merger spatial_merge must be a positive square");
      vc.spatial_merge = ms;
    } else {
      vc.out_hidden = cfg.hidden;
    }
    if (vc.heads <= 0) vc.heads = (vc.hidden == 1152) ? 16 : std::max(1, vc.hidden / 72);
    TELA_CHECK(vc.heads > 0 && (vc.hidden % vc.heads) == 0, "qwen35: invalid vision num_heads");
    vc.head_dim = vc.hidden / vc.heads;
    TELA_CHECK(vc.out_hidden == cfg.hidden, "qwen35: vision out_hidden must match text hidden");
  }

  validate_config(cfg);
  return cfg;
}

std::size_t bump_align(Bump& b, std::size_t bytes) {
  if (bytes == 0) return 0;
  b.alloc<std::byte>(bytes, k_align);
  return b.offset - bytes;
}

void convert_f32_bytes_to_bf16(const std::byte* src, std::uint16_t* dst, std::size_t n) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    float v = 0.0f;
    std::memcpy(&v, src + i * sizeof(float), sizeof(float));
    dst[i] = bf16::from_f32(v);
  }
}

void convert_f16_bytes_to_bf16(const std::byte* src, std::uint16_t* dst, std::size_t n) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, src + i * sizeof(std::uint16_t), sizeof(std::uint16_t));
    dst[i] = bf16::from_f32(seppia::f16_to_f32(bits));
  }
}

detail::MatrixPlan plan_gguf_matrix(const sw::gguf::File& gguf, const std::string& name, int expected_rows,
                                    int expected_cols, Bump& bump) {
  const auto& t = gguf.require(name);
  TELA_CHECK(t.ne.size() == 2, "qwen35: GGUF matrix must be 2D: " + name);
  const int cols = checked::narrow<int>(t.ne[0]);
  const int rows = checked::narrow<int>(t.ne[1]);
  TELA_CHECK(rows == expected_rows && cols == expected_cols,
             "qwen35: GGUF matrix shape mismatch for " + name + " (got " + std::to_string(rows) + "x" +
                 std::to_string(cols) + ", expected " + std::to_string(expected_rows) + "x" +
                 std::to_string(expected_cols) + ")");

  detail::MatrixPlan p{};
  p.name = name;
  p.rows = rows;
  p.cols = cols;
  p.src_storage = t.storage;

  if (t.storage == sw::Storage::bf16) {
    p.format = sw::QuantFormat::bf16;
    p.data_bytes = checked::mul(checked::mul(std::size_t(rows), std::size_t(cols)), sizeof(std::uint16_t));
  } else if (t.storage == sw::Storage::f32 || t.storage == sw::Storage::f16) {
    p.format = sw::QuantFormat::bf16;
    p.convert_to_bf16 = true;
    p.data_bytes = checked::mul(checked::mul(std::size_t(rows), std::size_t(cols)), sizeof(std::uint16_t));
  } else {
    const auto qf = sw::detail::wire_quant_format(t.storage);
    TELA_CHECK(qf.has_value() && sw::has_cap(*qf, sw::QuantCap::dense),
               "qwen35: unsupported GGUF storage for " + name);
    p.format = *qf;
    p.data_bytes = t.bytes;
  }
  p.data_offset = bump_align(bump, p.data_bytes);
  return p;
}

detail::MatrixPlan plan_st_matrix(const Safetensors& st, const std::string& stem, int expected_rows,
                                  int expected_cols, Bump& bump) {
  detail::MatrixPlan p{};
  p.rows = expected_rows;
  p.cols = expected_cols;

  const std::string trellis_name = stem + ".trellis";
  if (st.has(trellis_name)) {
    const int bpw = checkpoint::validate_exl3_module(st, stem);
    const TensorView& tr = st.at(trellis_name);
    const TensorView& suh = st.at(stem + ".suh");
    const TensorView& svh = st.at(stem + ".svh");
    TELA_CHECK(tr.shape[0] * 16 == expected_cols && tr.shape[1] * 16 == expected_rows,
               "qwen35: EXL3 shape mismatch for " + stem);
    p.name = trellis_name;
    p.scale_name = stem + ".suh";
    p.zero_name = stem + ".svh";
    p.format = sw::QuantFormat::exl3;
    p.exl3_bits = static_cast<std::uint8_t>(bpw);
    p.data_bytes = tr.bytes;
    p.scale_bytes = suh.bytes;
    p.zero_bytes = svh.bytes;
    p.data_offset = bump_align(bump, p.data_bytes);
    p.scale_offset = bump_align(bump, p.scale_bytes);
    p.zero_offset = bump_align(bump, p.zero_bytes);
    return p;
  }

  const std::string wname = stem + ".weight";
  const TensorView& tv = st.at(wname);
  TELA_CHECK(tv.shape.size() == 2, "qwen35: Safetensors matrix must be 2D: " + wname);
  p.name = wname;

  if (tv.dtype == Dtype::bf16) {
    TELA_CHECK(tv.shape[0] == expected_rows && tv.shape[1] == expected_cols, "qwen35: shape mismatch for " + wname);
    p.format = sw::QuantFormat::bf16;
    p.src_storage = sw::Storage::bf16;
    p.data_bytes = tv.bytes;
    p.data_offset = bump_align(bump, p.data_bytes);
    return p;
  }
  if (tv.dtype == Dtype::f32 || tv.dtype == Dtype::f16) {
    TELA_CHECK(tv.shape[0] == expected_rows && tv.shape[1] == expected_cols, "qwen35: shape mismatch for " + wname);
    p.format = sw::QuantFormat::bf16;
    p.src_storage = (tv.dtype == Dtype::f32) ? sw::Storage::f32 : sw::Storage::f16;
    p.convert_to_bf16 = true;
    p.data_bytes = checked::mul(checked::mul(std::size_t(expected_rows), std::size_t(expected_cols)), sizeof(std::uint16_t));
    p.data_offset = bump_align(bump, p.data_bytes);
    return p;
  }
  if (tv.dtype == Dtype::f8_e4m3) {
    TELA_CHECK(tv.shape[0] == expected_rows && tv.shape[1] == expected_cols, "qwen35: FP8 shape mismatch for " + wname);
    p.src_storage = sw::Storage::fp8_e4m3;
    p.data_bytes = tv.bytes;
    const std::string sc1 = stem + ".weight_scale_inv";
    const std::string sc2 = stem + ".weight_scale";
    p.scale_name = st.has(sc1) ? sc1 : sc2;
    TELA_CHECK(st.has(p.scale_name), "qwen35: missing FP8 scale for " + wname);
    const TensorView& sv = st.at(p.scale_name);
    std::size_t sc_elems = 1;
    for (std::int64_t d : sv.shape) sc_elems *= static_cast<std::size_t>(d);
    if (sv.shape.size() == 2 && sv.shape[0] == (expected_rows + 127) / 128 &&
        sv.shape[1] == (expected_cols + 127) / 128) {
      p.format = sw::QuantFormat::fp8_block;
      p.scale_bytes = sc_elems * sizeof(float);
    } else if (sc_elems == static_cast<std::size_t>(expected_rows)) {
      p.format = sw::QuantFormat::fp8_e4m3;
      p.scale_bytes = static_cast<std::size_t>(expected_rows) * sizeof(float);
    } else if (sc_elems == 1u) {
      p.format = sw::QuantFormat::fp8_e4m3;
      p.broadcast_scalar_scale = true;
      p.scale_bytes = static_cast<std::size_t>(expected_rows) * sizeof(float);
    } else {
      TELA_CHECK(false, "qwen35: unsupported FP8 scale shape for " + p.scale_name);
    }
    p.data_offset = bump_align(bump, p.data_bytes);
    p.scale_offset = bump_align(bump, p.scale_bytes);
    return p;
  }
  if (tv.dtype == Dtype::i8) {
    const auto spec = quant::parse_comfy_quant(st, stem);
    const bool is_asym = st.has(stem + ".weight_codebook") || (spec && spec->format == "asym_w4a8_int8");
    if (is_asym) {
      if (spec && !spec->format.empty()) {
        TELA_CHECK(spec->format == "asym_w4a8_int8",
                   "qwen35: expected asym_w4a8_int8 format in " + spec->source);
      }
      TELA_CHECK((expected_cols % 32) == 0 && tv.shape[0] == expected_rows && tv.shape[1] * 2 == expected_cols,
                 "qwen35: asym_w4a8_int8 shape mismatch for " + wname);
      const int group_size =
          (spec && spec->group_size > 0) ? spec->group_size : linear::asym_w4a8::k_default_group_size;
      TELA_CHECK(group_size > 0 && (group_size % 16) == 0 && (expected_cols % group_size) == 0,
                 "qwen35: invalid asym_w4a8_int8 group_size for " + wname);
      int convrot_gs = 0;
      if (spec && spec->convrot.value_or(spec->convrot_groupsize > 0)) {
        convrot_gs = spec->convrot_groupsize;
        TELA_CHECK(convrot_gs == linear::convrot::k_group_size && (expected_cols % linear::convrot::k_group_size) == 0,
                   "qwen35: asym_w4a8_int8 requires convrot_groupsize=256 dividing cols for " + wname);
      }
      p.is_asym_w4a8 = true;
      p.group_size = group_size;
      p.convrot_groupsize = convrot_gs;
      p.src_storage = sw::Storage::i8;
      p.codebook_name = stem + ".weight_codebook";
      p.s_channel_name = stem + ".weight_s_channel";
      p.s_rel_name = stem + ".weight_s_rel";
      TELA_CHECK(st.has(p.codebook_name) && st.has(p.s_channel_name) && st.has(p.s_rel_name),
                 "qwen35: incomplete asym_w4a8_int8 tensors for " + stem);
      const TensorView& cb = st.at(p.codebook_name);
      TELA_CHECK(cb.shape.size() == 1 && cb.shape[0] == linear::asym_w4a8::k_codebook_size,
                 "qwen35: asym_w4a8_int8 weight_codebook must be [16] for " + stem);
      const TensorView& sc = st.at(p.s_channel_name);
      std::size_t sc_elems = 1;
      for (std::int64_t d : sc.shape) sc_elems *= static_cast<std::size_t>(d);
      TELA_CHECK(sc_elems == static_cast<std::size_t>(expected_rows),
                 "qwen35: asym_w4a8_int8 weight_s_channel count mismatch for " + stem);
      const TensorView& sr = st.at(p.s_rel_name);
      TELA_CHECK(sr.dtype == Dtype::f8_e4m3 && sr.shape.size() == 2 && sr.shape[0] == expected_rows &&
                     sr.shape[1] == (expected_cols / group_size),
                 "qwen35: asym_w4a8_int8 weight_s_rel shape/dtype mismatch for " + stem);
      p.data_bytes = tv.bytes;
      p.codebook_bytes = static_cast<std::size_t>(linear::asym_w4a8::k_codebook_size) * sizeof(float);
      p.s_channel_bytes = static_cast<std::size_t>(expected_rows) * sizeof(float);
      p.s_rel_bytes = sr.bytes;
      p.data_offset = bump_align(bump, p.data_bytes);
      p.codebook_offset = bump_align(bump, p.codebook_bytes);
      p.s_channel_offset = bump_align(bump, p.s_channel_bytes);
      p.s_rel_offset = bump_align(bump, p.s_rel_bytes);
      return p;
    }
    TELA_CHECK(tv.shape[0] == expected_rows && tv.shape[1] == expected_cols, "qwen35: INT8 shape mismatch for " + wname);
    if (spec && spec->convrot.value_or(spec->convrot_groupsize > 0)) {
      TELA_CHECK(spec->convrot_groupsize == linear::convrot::k_group_size &&
                     (expected_cols % linear::convrot::k_group_size) == 0,
                 "qwen35: INT8 ConvRot requires convrot_groupsize=256 dividing cols for " + wname);
      p.convrot_groupsize = spec->convrot_groupsize;
    }
    p.format = sw::QuantFormat::int8;
    p.src_storage = sw::Storage::i8;
    p.scale_name = stem + ".weight_scale";
    TELA_CHECK(st.has(p.scale_name), "qwen35: missing INT8 weight_scale for " + wname);
    const TensorView& sv = st.at(p.scale_name);
    std::size_t sc_elems = 1;
    for (std::int64_t d : sv.shape) sc_elems *= static_cast<std::size_t>(d);
    if (sc_elems == 1u) {
      p.broadcast_scalar_scale = true;
    } else {
      TELA_CHECK(sc_elems == static_cast<std::size_t>(expected_rows),
                 "qwen35: unsupported INT8 weight_scale shape for " + p.scale_name);
    }
    p.data_bytes = tv.bytes;
    p.scale_bytes = static_cast<std::size_t>(expected_rows) * sizeof(float);
    p.data_offset = bump_align(bump, p.data_bytes);
    p.scale_offset = bump_align(bump, p.scale_bytes);
    return p;
  }
  if (tv.dtype == Dtype::u8) {
    TELA_CHECK((expected_cols % 16) == 0 && tv.shape[0] == expected_rows && tv.shape[1] * 2 == expected_cols,
               "qwen35: NVFP4 shape mismatch for " + wname);
    const auto layout_it = st.metadata().find("tela_nvfp4_layout");
    TELA_CHECK(layout_it != st.metadata().end() && layout_it->second == "row_major_low_even",
               "qwen35: unsupported non-native NVFP4 layout for " + wname +
                   " (expected __metadata__.tela_nvfp4_layout=\"row_major_low_even\"; ComfyUI swizzled NVFP4 is not "
                   "supported for Qwen3.5)");
    p.format = sw::QuantFormat::nvfp4;
    p.src_storage = sw::Storage::u8;
    p.scale_name = stem + ".weight_scale";
    TELA_CHECK(st.has(p.scale_name), "qwen35: missing NVFP4 weight_scale for " + wname);
    const TensorView& sv = st.at(p.scale_name);
    TELA_CHECK(sv.dtype == Dtype::f8_e4m3,
               "qwen35: NVFP4 weight_scale must be F8_E4M3, got " + std::string(dtype_name(sv.dtype)) + " for " +
                   p.scale_name);
    const std::size_t expected_scale_bytes =
        checked::mul(static_cast<std::size_t>(expected_rows), static_cast<std::size_t>(expected_cols / 16));
    TELA_CHECK(sv.bytes == expected_scale_bytes, "qwen35: NVFP4 weight_scale byte size mismatch for " + p.scale_name);
    const std::string gs_name = stem + ".weight_scale_2";
    if (st.has(gs_name)) p.global_scale = static_cast<float>(read_scalar_f64(st, gs_name));
    p.data_bytes = tv.bytes;
    p.scale_bytes = sv.bytes;
    p.data_offset = bump_align(bump, p.data_bytes);
    p.scale_offset = bump_align(bump, p.scale_bytes);
    return p;
  }
  throw std::runtime_error("qwen35: unsupported Safetensors dtype " + std::string(dtype_name(tv.dtype)) + " for " +
                           wname);
}

detail::VecPlan plan_vec(std::string name, std::size_t count, bool add_one, Bump& bump) {
  detail::VecPlan v{};
  v.name = std::move(name);
  v.count = count;
  v.add_one = add_one;
  v.offset = bump_align(bump, checked::mul(count, sizeof(float)));
  return v;
}

detail::Bf16VecPlan plan_bf16_vec(std::string name, std::size_t count, Bump& bump) {
  detail::Bf16VecPlan v{};
  v.name = std::move(name);
  v.count = count;
  v.offset = bump_align(bump, checked::mul(count, sizeof(std::uint16_t)));
  return v;
}

detail::MatrixPlan plan_st_patch_matrix(const Safetensors& st, const std::string& stem, int expected_rows,
                                        int expected_cols, Bump& bump) {
  const std::string wname = stem + ".weight";
  const TensorView& tv = st.at(wname);
  if (tv.shape.size() == 2) return plan_st_matrix(st, stem, expected_rows, expected_cols, bump);
  TELA_CHECK(!tv.shape.empty(), "qwen35: vision patch_embed weight shape is empty: " + wname);
  std::size_t total_elems = 1;
  for (std::int64_t d : tv.shape) {
    TELA_CHECK(d > 0, "qwen35: vision patch_embed weight has non-positive dim: " + wname);
    total_elems = checked::mul(total_elems, static_cast<std::size_t>(d));
  }
  TELA_CHECK(tv.shape[0] == expected_rows &&
                 total_elems == checked::mul(static_cast<std::size_t>(expected_rows), static_cast<std::size_t>(expected_cols)),
             "qwen35: vision patch_embed weight shape mismatch for " + wname);
  detail::MatrixPlan p{};
  p.name = wname;
  p.rows = expected_rows;
  p.cols = expected_cols;
  p.format = sw::QuantFormat::bf16;
  if (tv.dtype == Dtype::bf16) {
    p.src_storage = sw::Storage::bf16;
    p.data_bytes = tv.bytes;
  } else if (tv.dtype == Dtype::f32 || tv.dtype == Dtype::f16) {
    p.src_storage = (tv.dtype == Dtype::f32) ? sw::Storage::f32 : sw::Storage::f16;
    p.convert_to_bf16 = true;
    p.data_bytes = checked::mul(total_elems, sizeof(std::uint16_t));
  } else {
    throw std::runtime_error("qwen35: unsupported vision patch_embed dtype " + std::string(dtype_name(tv.dtype)));
  }
  p.data_offset = bump_align(bump, p.data_bytes);
  return p;
}

detail::VisionLinearPlan plan_vision_linear(const Safetensors& st, const std::string& stem, int expected_rows,
                                            int expected_cols, bool is_patch, Bump& bump) {
  detail::VisionLinearPlan vl{};
  vl.weight = is_patch ? plan_st_patch_matrix(st, stem, expected_rows, expected_cols, bump)
                       : plan_st_matrix(st, stem, expected_rows, expected_cols, bump);
  const std::string bname = stem + ".bias";
  if (st.has(bname)) {
    vl.bias = plan_bf16_vec(bname, static_cast<std::size_t>(expected_rows), bump);
  }
  return vl;
}

std::size_t alloc_conv(detail::StagedCopies& out, std::size_t bytes) {
  const std::size_t off = round_up(out.conv_data.size(), std::size_t(16));
  out.conv_data.resize(checked::add(off, bytes));
  return off;
}

ByteSource gguf_source(const sw::gguf::TensorInfo& t, const os::MappedFile* gguf_file) noexcept {
  if (gguf_file != nullptr && t.file_offset <= gguf_file->size() && t.bytes <= gguf_file->size() - t.file_offset) {
    return ByteSource{t.data, t.bytes, gguf_file, static_cast<std::size_t>(t.file_offset)};
  }
  return ByteSource{t.data, t.bytes, nullptr, 0};
}

void collect_bf16_vec_st(const Safetensors& st, const detail::Bf16VecPlan& v, std::size_t base_offset,
                         detail::StagedCopies& out) {
  if (v.count == 0) return;
  const TensorView& tv = st.at(v.name);
  const std::size_t bytes = checked::mul(v.count, sizeof(std::uint16_t));
  if (tv.dtype == Dtype::bf16) {
    TELA_CHECK(tv.bytes == bytes, "qwen35: BF16 vector byte mismatch for " + v.name);
    out.raw.push_back(detail::RawCopy{checked::add(base_offset, v.offset), st.slice(tv)});
  } else {
    const std::size_t hoff = alloc_conv(out, bytes);
    read_bf16_bits_into(st, v.name, reinterpret_cast<std::uint16_t*>(out.conv_data.data() + hoff), v.count);
    out.conv.push_back(detail::ConvCopy{checked::add(base_offset, v.offset), hoff, bytes});
  }
}

detail::VisionPlan build_vision_plan(const Safetensors& st, const VisionConfig& vc) {
  detail::VisionPlan vp{};
  if (!vc.valid()) return vp;
  Bump b = Bump::measure();
  const std::string& p = vc.prefix;

  vp.patch_proj = plan_vision_linear(st, p + "patch_embed.proj", vc.hidden, vc.patch_cols(), true, b);
  const std::size_t pos_elems = checked::mul(std::size_t(vc.pos_grid), std::size_t(vc.pos_grid));
  vp.pos_embed = plan_bf16_vec(p + "pos_embed.weight", checked::mul(pos_elems, std::size_t(vc.hidden)), b);

  vp.blocks.resize(static_cast<std::size_t>(vc.depth));
  for (int i = 0; i < vc.depth; ++i) {
    const std::string bp = p + "blocks." + std::to_string(i) + ".";
    detail::VisionBlockPlan& blk = vp.blocks[static_cast<std::size_t>(i)];
    blk.norm1_w = plan_bf16_vec(bp + "norm1.weight", static_cast<std::size_t>(vc.hidden), b);
    blk.norm1_b = plan_bf16_vec(bp + "norm1.bias", static_cast<std::size_t>(vc.hidden), b);
    blk.norm2_w = plan_bf16_vec(bp + "norm2.weight", static_cast<std::size_t>(vc.hidden), b);
    blk.norm2_b = plan_bf16_vec(bp + "norm2.bias", static_cast<std::size_t>(vc.hidden), b);
    blk.qkv = plan_vision_linear(st, bp + "attn.qkv", 3 * vc.hidden, vc.hidden, false, b);
    blk.proj = plan_vision_linear(st, bp + "attn.proj", vc.hidden, vc.hidden, false, b);
    blk.fc1 = plan_vision_linear(st, bp + "mlp.linear_fc1", vc.ffn, vc.hidden, false, b);
    blk.fc2 = plan_vision_linear(st, bp + "mlp.linear_fc2", vc.hidden, vc.ffn, false, b);
  }

  const std::string mp = p + "merger.";
  vp.merger_norm_w = plan_bf16_vec(mp + "norm.weight", static_cast<std::size_t>(vc.hidden), b);
  vp.merger_norm_b = plan_bf16_vec(mp + "norm.bias", static_cast<std::size_t>(vc.hidden), b);
  vp.merger_fc1 = plan_vision_linear(st, mp + "linear_fc1", vc.merged_cols(), vc.merged_cols(), false, b);
  vp.merger_fc2 = plan_vision_linear(st, mp + "linear_fc2", vc.out_hidden, vc.merged_cols(), false, b);

  vp.total_bytes = round_up(b.offset, k_align);
  vp.present = true;
  return vp;
}

detail::Bf16VecPlan plan_gguf_bf16_vec(const sw::gguf::File& gf, std::string name, std::size_t count, Bump& bump) {
  const auto& t = gf.require(name);
  TELA_CHECK(sw::is_float_storage(t.storage), "qwen35: GGUF vision vector must have float storage: " + name);
  TELA_CHECK(t.numel() == count, "qwen35: GGUF vision vector count mismatch for " + name);
  return plan_bf16_vec(std::move(name), count, bump);
}

detail::MatrixPlan plan_gguf_patch_matrix(const sw::gguf::File& gf, const std::string& wname,
                                          const std::string& w1_name, int expected_rows, int expected_cols,
                                          Bump& bump) {
  const auto& t0 = gf.require(wname);
  TELA_CHECK(sw::is_float_storage(t0.storage), "qwen35: GGUF patch_embd.weight must have float storage: " + wname);
  const std::size_t expect_total = checked::mul(std::size_t(expected_rows), std::size_t(expected_cols));
  if (!w1_name.empty()) {
    const auto& t1 = gf.require(w1_name);
    TELA_CHECK(sw::is_float_storage(t1.storage), "qwen35: GGUF patch_embd.weight.1 must have float storage: " + w1_name);
    TELA_CHECK(t1.ne == t0.ne, "qwen35: GGUF patch_embd.weight.1 shape mismatch");
    TELA_CHECK((expect_total % 2u) == 0u && t0.numel() == expect_total / 2u,
               "qwen35: GGUF patch_embd.weight numel mismatch");
  } else {
    TELA_CHECK(t0.numel() == expect_total, "qwen35: GGUF patch_embd.weight numel mismatch");
  }
  detail::MatrixPlan p{};
  p.name = wname;
  p.rows = expected_rows;
  p.cols = expected_cols;
  p.format = sw::QuantFormat::bf16;
  p.src_storage = t0.storage;
  p.convert_to_bf16 = !w1_name.empty() || (t0.storage != sw::Storage::bf16);
  p.data_bytes = checked::mul(expect_total, sizeof(std::uint16_t));
  p.data_offset = bump_align(bump, p.data_bytes);
  return p;
}

detail::VisionLinearPlan plan_gguf_vision_linear(const sw::gguf::File& gf, const std::string& wname,
                                                 const std::string& bname, int expected_rows, int expected_cols,
                                                 Bump& bump) {
  detail::VisionLinearPlan vl{};
  vl.weight = plan_gguf_matrix(gf, wname, expected_rows, expected_cols, bump);
  if (!bname.empty() && gf.contains(bname)) {
    vl.bias = plan_gguf_bf16_vec(gf, bname, static_cast<std::size_t>(expected_rows), bump);
  }
  return vl;
}

detail::VisionPlan build_vision_plan_gguf(const sw::gguf::File& gf, const VisionConfig& vc) {
  detail::VisionPlan vp{};
  if (!vc.valid()) return vp;
  Bump b = Bump::measure();
  const bool clip_style = (vc.prefix == "v.");
  const std::string& p = vc.prefix;

  const std::string pe_w = clip_style ? "v.patch_embd.weight" : (p + "patch_embed.proj.weight");
  const std::string pe_b = clip_style ? "v.patch_embd.bias" : (p + "patch_embed.proj.bias");
  const std::string pe_w1 = pe_w + ".1";
  if (gf.contains(pe_w1)) vp.patch_proj_t1_name = pe_w1;

  vp.patch_proj.weight =
      plan_gguf_patch_matrix(gf, pe_w, vp.patch_proj_t1_name, vc.hidden, vc.patch_cols(), b);
  if (gf.contains(pe_b)) {
    vp.patch_proj.bias = plan_gguf_bf16_vec(gf, pe_b, static_cast<std::size_t>(vc.hidden), b);
  }

  const std::size_t pos_elems = checked::mul(std::size_t(vc.pos_grid), std::size_t(vc.pos_grid));
  vp.pos_embed = plan_gguf_bf16_vec(gf, clip_style ? "v.position_embd.weight" : (p + "pos_embed.weight"),
                                    checked::mul(pos_elems, std::size_t(vc.hidden)), b);

  const int qkv_rows = checked::narrow<int>(checked::mul(std::size_t(3), std::size_t(vc.hidden)));
  vp.blocks.resize(static_cast<std::size_t>(vc.depth));
  for (int i = 0; i < vc.depth; ++i) {
    detail::VisionBlockPlan& blk = vp.blocks[static_cast<std::size_t>(i)];
    if (clip_style) {
      const std::string bp = "v.blk." + std::to_string(i) + ".";
      blk.norm1_w = plan_gguf_bf16_vec(gf, bp + "ln1.weight", static_cast<std::size_t>(vc.hidden), b);
      blk.norm1_b = plan_gguf_bf16_vec(gf, bp + "ln1.bias", static_cast<std::size_t>(vc.hidden), b);
      blk.norm2_w = plan_gguf_bf16_vec(gf, bp + "ln2.weight", static_cast<std::size_t>(vc.hidden), b);
      blk.norm2_b = plan_gguf_bf16_vec(gf, bp + "ln2.bias", static_cast<std::size_t>(vc.hidden), b);
      blk.qkv = plan_gguf_vision_linear(gf, bp + "attn_qkv.weight", bp + "attn_qkv.bias", qkv_rows, vc.hidden, b);
      blk.proj = plan_gguf_vision_linear(gf, bp + "attn_out.weight", bp + "attn_out.bias", vc.hidden, vc.hidden, b);
      blk.fc1 = plan_gguf_vision_linear(gf, bp + "ffn_up.weight", bp + "ffn_up.bias", vc.ffn, vc.hidden, b);
      blk.fc2 = plan_gguf_vision_linear(gf, bp + "ffn_down.weight", bp + "ffn_down.bias", vc.hidden, vc.ffn, b);
    } else {
      const std::string bp = p + "blocks." + std::to_string(i) + ".";
      blk.norm1_w = plan_gguf_bf16_vec(gf, bp + "norm1.weight", static_cast<std::size_t>(vc.hidden), b);
      blk.norm1_b = plan_gguf_bf16_vec(gf, bp + "norm1.bias", static_cast<std::size_t>(vc.hidden), b);
      blk.norm2_w = plan_gguf_bf16_vec(gf, bp + "norm2.weight", static_cast<std::size_t>(vc.hidden), b);
      blk.norm2_b = plan_gguf_bf16_vec(gf, bp + "norm2.bias", static_cast<std::size_t>(vc.hidden), b);
      blk.qkv = plan_gguf_vision_linear(gf, bp + "attn.qkv.weight", bp + "attn.qkv.bias", qkv_rows, vc.hidden, b);
      blk.proj = plan_gguf_vision_linear(gf, bp + "attn.proj.weight", bp + "attn.proj.bias", vc.hidden, vc.hidden, b);
      blk.fc1 =
          plan_gguf_vision_linear(gf, bp + "mlp.linear_fc1.weight", bp + "mlp.linear_fc1.bias", vc.ffn, vc.hidden, b);
      blk.fc2 =
          plan_gguf_vision_linear(gf, bp + "mlp.linear_fc2.weight", bp + "mlp.linear_fc2.bias", vc.hidden, vc.ffn, b);
    }
  }

  if (clip_style) {
    vp.merger_norm_w = plan_gguf_bf16_vec(gf, "v.post_ln.weight", static_cast<std::size_t>(vc.hidden), b);
    vp.merger_norm_b = plan_gguf_bf16_vec(gf, "v.post_ln.bias", static_cast<std::size_t>(vc.hidden), b);
    vp.merger_fc1 = plan_gguf_vision_linear(gf, "mm.0.weight", "mm.0.bias", vc.merged_cols(), vc.merged_cols(), b);
    vp.merger_fc2 = plan_gguf_vision_linear(gf, "mm.2.weight", "mm.2.bias", vc.out_hidden, vc.merged_cols(), b);
  } else {
    const std::string mp = p + "merger.";
    vp.merger_norm_w = plan_gguf_bf16_vec(gf, mp + "norm.weight", static_cast<std::size_t>(vc.hidden), b);
    vp.merger_norm_b = plan_gguf_bf16_vec(gf, mp + "norm.bias", static_cast<std::size_t>(vc.hidden), b);
    vp.merger_fc1 = plan_gguf_vision_linear(gf, mp + "linear_fc1.weight", mp + "linear_fc1.bias", vc.merged_cols(),
                                            vc.merged_cols(), b);
    vp.merger_fc2 = plan_gguf_vision_linear(gf, mp + "linear_fc2.weight", mp + "linear_fc2.bias", vc.out_hidden,
                                            vc.merged_cols(), b);
  }

  vp.is_gguf = true;
  vp.patch_size = vc.patch_size;
  vp.total_bytes = round_up(b.offset, k_align);
  vp.present = true;
  return vp;
}

void collect_bf16_vec_gguf(const sw::gguf::File& gf, const os::MappedFile* vision_file, const detail::Bf16VecPlan& v,
                           std::size_t base_offset, detail::StagedCopies& out) {
  if (v.count == 0) return;
  const auto& t = gf.require(v.name);
  const std::size_t bytes = checked::mul(v.count, sizeof(std::uint16_t));
  const std::size_t dst_off = checked::add(base_offset, v.offset);
  if (t.storage == sw::Storage::bf16) {
    TELA_CHECK(t.bytes == bytes, "qwen35: GGUF BF16 vector byte mismatch for " + v.name);
    out.raw.push_back(detail::RawCopy{dst_off, gguf_source(t, vision_file)});
    return;
  }
  const std::vector<float> vals = gf.read_f32(v.name);
  TELA_CHECK(vals.size() == v.count, "qwen35: GGUF BF16 vector count mismatch for " + v.name);
  const std::size_t hoff = alloc_conv(out, bytes);
  auto* dst = reinterpret_cast<std::uint16_t*>(out.conv_data.data() + hoff);
  for (std::size_t i = 0; i < v.count; ++i) dst[i] = bf16::from_f32(vals[i]);
  out.conv.push_back(detail::ConvCopy{dst_off, hoff, bytes});
}

void collect_gguf_patch_matrix(const sw::gguf::File& gf, const os::MappedFile* vision_file, const detail::MatrixPlan& p,
                               const std::string& t1_name, int patch_size, std::size_t base_offset,
                               detail::StagedCopies& out) {
  if (p.data_bytes == 0) return;
  const std::size_t dst_off = checked::add(base_offset, p.data_offset);
  if (!t1_name.empty()) {
    const std::vector<float> w0 = gf.read_f32(p.name);
    const std::vector<float> w1 = gf.read_f32(t1_name);
    const std::size_t p2 = checked::mul(std::size_t(patch_size), std::size_t(patch_size));
    const std::size_t half_cols = checked::mul(std::size_t(3), p2);
    const std::size_t half_elems = checked::mul(std::size_t(p.rows), half_cols);
    TELA_CHECK(static_cast<std::size_t>(p.cols) == checked::mul(std::size_t(2), half_cols) &&
                   w0.size() == half_elems && w1.size() == half_elems,
               "qwen35: GGUF patch_embd temporal interleave size mismatch");
    const std::size_t hoff = alloc_conv(out, p.data_bytes);
    auto* dst = reinterpret_cast<std::uint16_t*>(out.conv_data.data() + hoff);
    for (std::size_t o = 0; o < static_cast<std::size_t>(p.rows); ++o) {
      for (std::size_t c = 0; c < 3u; ++c) {
        const std::size_t src = (o * 3u + c) * p2;
        const std::size_t dst0 = ((o * 3u + c) * 2u + 0u) * p2;
        const std::size_t dst1 = ((o * 3u + c) * 2u + 1u) * p2;
        for (std::size_t k = 0; k < p2; ++k) {
          dst[dst0 + k] = bf16::from_f32(w0[src + k]);
          dst[dst1 + k] = bf16::from_f32(w1[src + k]);
        }
      }
    }
    out.conv.push_back(detail::ConvCopy{dst_off, hoff, p.data_bytes});
    return;
  }
  const auto& t0 = gf.require(p.name);
  if (!p.convert_to_bf16) {
    TELA_CHECK(t0.bytes == p.data_bytes, "qwen35: GGUF patch_embd byte mismatch for " + p.name);
    out.raw.push_back(detail::RawCopy{dst_off, gguf_source(t0, vision_file)});
    return;
  }
  const std::vector<float> vals = gf.read_f32(p.name);
  const std::size_t elems = checked::mul(std::size_t(p.rows), std::size_t(p.cols));
  TELA_CHECK(vals.size() == elems, "qwen35: GGUF patch_embd numel mismatch for " + p.name);
  const std::size_t hoff = alloc_conv(out, p.data_bytes);
  auto* dst = reinterpret_cast<std::uint16_t*>(out.conv_data.data() + hoff);
  for (std::size_t i = 0; i < elems; ++i) dst[i] = bf16::from_f32(vals[i]);
  out.conv.push_back(detail::ConvCopy{dst_off, hoff, p.data_bytes});
}

void collect_matrix_gguf(const sw::gguf::File& gguf, const os::MappedFile* gguf_file, const detail::MatrixPlan& p,
                         std::size_t base_offset, detail::StagedCopies& out) {
  if (p.data_bytes == 0) return;
  const auto& t = gguf.require(p.name);
  const std::size_t dst_off = checked::add(base_offset, p.data_offset);
  if (!p.convert_to_bf16) {
    TELA_CHECK(t.bytes == p.data_bytes, "qwen35: GGUF byte size mismatch for " + p.name);
    out.raw.push_back(detail::RawCopy{dst_off, gguf_source(t, gguf_file)});
    return;
  }
  const std::size_t elems = checked::mul(std::size_t(p.rows), std::size_t(p.cols));
  const std::size_t elem_bytes = (p.src_storage == sw::Storage::f32) ? sizeof(float) : sizeof(std::uint16_t);
  TELA_CHECK(t.bytes == checked::mul(elems, elem_bytes), "qwen35: GGUF source byte mismatch for " + p.name);
  const std::size_t hoff = alloc_conv(out, p.data_bytes);
  auto* out16 = reinterpret_cast<std::uint16_t*>(out.conv_data.data() + hoff);
  if (p.src_storage == sw::Storage::f32) {
    convert_f32_bytes_to_bf16(t.data, out16, elems);
  } else {
    convert_f16_bytes_to_bf16(t.data, out16, elems);
  }
  out.conv.push_back(detail::ConvCopy{dst_off, hoff, p.data_bytes});
}

void collect_matrix_st(const Safetensors& st, const detail::MatrixPlan& p, std::size_t base_offset,
                       detail::StagedCopies& out) {
  if (p.data_bytes == 0) return;
  const TensorView& tv = st.at(p.name);
  const std::size_t data_dst = checked::add(base_offset, p.data_offset);
  if (p.convert_to_bf16) {
    const std::size_t elems = static_cast<std::size_t>(p.rows) * static_cast<std::size_t>(p.cols);
    const std::size_t hoff = alloc_conv(out, p.data_bytes);
    read_bf16_bits_into(st, p.name, reinterpret_cast<std::uint16_t*>(out.conv_data.data() + hoff), elems);
    out.conv.push_back(detail::ConvCopy{data_dst, hoff, p.data_bytes});
  } else {
    TELA_CHECK(tv.bytes == p.data_bytes, "qwen35: Safetensors byte size mismatch for " + p.name);
    out.raw.push_back(detail::RawCopy{data_dst, st.slice(tv)});
  }

  auto push_f32_tensor = [&](const std::string& tname, std::size_t off, std::size_t expected_bytes) {
    const TensorView& fv = st.at(tname);
    const std::size_t dst_off = checked::add(base_offset, off);
    if (fv.dtype == Dtype::f32 && fv.bytes == expected_bytes) {
      out.raw.push_back(detail::RawCopy{dst_off, st.slice(fv)});
    } else {
      const std::size_t hoff = alloc_conv(out, expected_bytes);
      read_into(st, tname, reinterpret_cast<float*>(out.conv_data.data() + hoff), expected_bytes / sizeof(float));
      out.conv.push_back(detail::ConvCopy{dst_off, hoff, expected_bytes});
    }
  };

  if (p.is_asym_w4a8) {
    push_f32_tensor(p.codebook_name, p.codebook_offset, p.codebook_bytes);
    push_f32_tensor(p.s_channel_name, p.s_channel_offset, p.s_channel_bytes);
    const TensorView& rv = st.at(p.s_rel_name);
    TELA_CHECK(rv.bytes == p.s_rel_bytes, "qwen35: asym_w4a8 s_rel byte mismatch for " + p.s_rel_name);
    out.raw.push_back(detail::RawCopy{checked::add(base_offset, p.s_rel_offset), st.slice(rv)});
    return;
  }

  if (p.scale_bytes > 0) {
    if (p.format == sw::QuantFormat::nvfp4 || p.format == sw::QuantFormat::exl3) {
      const TensorView& sv = st.at(p.scale_name);
      TELA_CHECK(sv.bytes == p.scale_bytes, "qwen35: scale byte mismatch for " + p.scale_name);
      out.raw.push_back(detail::RawCopy{checked::add(base_offset, p.scale_offset), st.slice(sv)});
    } else if (p.broadcast_scalar_scale) {
      const float val = static_cast<float>(read_scalar_f64(st, p.scale_name));
      const std::size_t hoff = alloc_conv(out, p.scale_bytes);
      auto* fdst = reinterpret_cast<float*>(out.conv_data.data() + hoff);
      std::fill(fdst, fdst + (p.scale_bytes / sizeof(float)), val);
      out.conv.push_back(detail::ConvCopy{checked::add(base_offset, p.scale_offset), hoff, p.scale_bytes});
    } else {
      push_f32_tensor(p.scale_name, p.scale_offset, p.scale_bytes);
    }
  }

  if (p.zero_bytes > 0) {
    const TensorView& zv = st.at(p.zero_name);
    TELA_CHECK(zv.bytes == p.zero_bytes, "qwen35: zero/svh byte mismatch for " + p.zero_name);
    out.raw.push_back(detail::RawCopy{checked::add(base_offset, p.zero_offset), st.slice(zv)});
  }
}

void apply_copies_host(const detail::StagedCopies& copies, std::byte* host_dst) {
  for (const detail::RawCopy& rc : copies.raw) {
    std::memcpy(host_dst + rc.dst_offset, rc.src.ptr(), rc.src.bytes);
  }
  for (const detail::ConvCopy& cc : copies.conv) {
    std::memcpy(host_dst + cc.dst_offset, copies.conv_data.data() + cc.host_offset, cc.bytes);
  }
}

linear::ext::Weight bind_matrix(const detail::MatrixPlan& p, const std::byte* dev_base) noexcept {
  linear::ext::Weight out{};
  if (p.data_bytes == 0) return out;
  out.convrot_groupsize = p.convrot_groupsize;
  out.scalar_scale = (p.broadcast_scalar_scale && p.format == sw::QuantFormat::int8 && p.convrot_groupsize == 0);
  if (p.is_asym_w4a8) {
    out.is_asym_w4a8 = true;
    out.asym.codes = reinterpret_cast<const std::uint8_t*>(dev_base + p.data_offset);
    out.asym.codebook = reinterpret_cast<const float*>(dev_base + p.codebook_offset);
    out.asym.s_channel = reinterpret_cast<const float*>(dev_base + p.s_channel_offset);
    out.asym.s_rel = reinterpret_cast<const std::uint8_t*>(dev_base + p.s_rel_offset);
    out.asym.rows = p.rows;
    out.asym.cols = p.cols;
    out.asym.group_size = p.group_size;
    out.asym.convrot_groupsize = p.convrot_groupsize;
    return out;
  }
  sw::Dense& w = out.dense;
  w.data = dev_base + p.data_offset;
  w.scales = p.scale_bytes > 0 ? (dev_base + p.scale_offset) : nullptr;
  w.zeros = p.zero_bytes > 0 ? (dev_base + p.zero_offset) : nullptr;
  w.rows = p.rows;
  w.cols = p.cols;
  w.format = p.format;
  w.exl3_bits = p.exl3_bits;
  w.exl3_codebook = (p.format == sw::QuantFormat::exl3) ? static_cast<std::uint8_t>(sw::Exl3Codebook::mcg) : 0u;
  w.global_scale = p.global_scale;
  w.layout = sw::DenseLayout::row_major;
  return out;
}

}  // namespace

Config Config::probe(const checkpoint::Meta& meta, const fs::path& config_json,
                     const sw::gguf::File* vision_gguf) {
  if (const auto* gm = std::get_if<checkpoint::GgufMeta>(&meta)) return probe_gguf_config(gm->file, vision_gguf);
  const Safetensors* st = checkpoint::as_safetensors(meta);
  TELA_CHECK(st != nullptr, "qwen35: unsupported checkpoint metadata");
  Config cfg = probe_safetensors_config(*st, config_json);
  if (!cfg.vision.valid() && vision_gguf != nullptr) {
    TELA_CHECK(detail::has_gguf_vision(*vision_gguf),
               "qwen35: sidecar GGUF does not contain a compatible Qwen3.5 vision tower");
    cfg.vision = probe_gguf_vision(*vision_gguf, cfg.hidden);
    validate_config(cfg);
  }
  return cfg;
}

namespace detail {

bool has_gguf_vision(const sw::gguf::File& file) noexcept {
  if (const auto* arr = file.kv_array("clip.vision.is_deepstack_layers")) {
    if (const auto* flags = std::get_if<std::vector<bool>>(&arr->data)) {
      if (std::any_of(flags->begin(), flags->end(), [](bool b) { return b; })) return false;
    }
  }
  for (const sw::gguf::TensorInfo& ti : file.tensors()) {
    if (ti.name.find("deepstack") != std::string::npos) return false;
  }
  const std::string_view prefix = detect_gguf_vision_prefix(file);
  if (prefix.empty()) return false;
  auto has_float_tensor = [&](std::string_view name) noexcept -> bool {
    const auto* t = file.find(name);
    return t != nullptr && sw::is_float_storage(t->storage);
  };
  auto optional_float_tensor = [&](std::string_view name) noexcept -> bool {
    const auto* t = file.find(name);
    return t == nullptr || sw::is_float_storage(t->storage);
  };
  if (prefix == "v.") {
    if (const auto pt = file.kv_string("clip.projector_type");
        pt && !pt->empty() && pt->find("qwen") == std::string_view::npos &&
        pt->find("merger") == std::string_view::npos) {
      return false;
    }
    if (file.contains("v.blk.0.ffn_gate.weight")) return false;
    return has_float_tensor("v.patch_embd.weight") && optional_float_tensor("v.patch_embd.weight.1") &&
           has_float_tensor("v.position_embd.weight") && has_float_tensor("v.blk.0.ln1.weight") &&
           has_float_tensor("v.blk.0.ln1.bias") && has_float_tensor("v.blk.0.ln2.weight") &&
           has_float_tensor("v.blk.0.ln2.bias") && file.contains("v.blk.0.attn_qkv.weight") &&
           file.contains("v.blk.0.attn_out.weight") && file.contains("v.blk.0.ffn_up.weight") &&
           file.contains("v.blk.0.ffn_down.weight") && has_float_tensor("v.post_ln.weight") &&
           has_float_tensor("v.post_ln.bias") && file.contains("mm.0.weight") && file.contains("mm.2.weight");
  }
  if (prefix == "model.visual.") {
    if (file.contains("model.visual.blocks.0.mlp.gate_proj.weight")) return false;
    return has_float_tensor("model.visual.patch_embed.proj.weight") &&
           optional_float_tensor("model.visual.patch_embed.proj.weight.1") &&
           has_float_tensor("model.visual.pos_embed.weight") &&
           has_float_tensor("model.visual.blocks.0.norm1.weight") &&
           has_float_tensor("model.visual.blocks.0.norm1.bias") &&
           has_float_tensor("model.visual.blocks.0.norm2.weight") &&
           has_float_tensor("model.visual.blocks.0.norm2.bias") &&
           has_float_tensor("model.visual.merger.norm.weight") &&
           has_float_tensor("model.visual.merger.norm.bias") &&
           file.contains("model.visual.merger.linear_fc1.weight") &&
           file.contains("model.visual.merger.linear_fc2.weight");
  }
  if (file.contains("visual.blocks.0.mlp.gate_proj.weight")) return false;
  return has_float_tensor("visual.patch_embed.proj.weight") &&
         optional_float_tensor("visual.patch_embed.proj.weight.1") &&
         has_float_tensor("visual.pos_embed.weight") && has_float_tensor("visual.blocks.0.norm1.weight") &&
         has_float_tensor("visual.blocks.0.norm1.bias") && has_float_tensor("visual.blocks.0.norm2.weight") &&
         has_float_tensor("visual.blocks.0.norm2.bias") && has_float_tensor("visual.merger.norm.weight") &&
         has_float_tensor("visual.merger.norm.bias") && file.contains("visual.merger.linear_fc1.weight") &&
         file.contains("visual.merger.linear_fc2.weight");
}

void require_vision_present(const Config& cfg, const VisionPlan& plan) {
  if (plan.present && cfg.vision.valid()) return;
  if (cfg.is_gguf) {
    throw std::runtime_error(
        "qwen35: image references on a GGUF checkpoint require embedded vision weights or a compatible sidecar "
        "mmproj GGUF (e.g. mmproj-BF16.gguf with out_hidden=" +
        std::to_string(cfg.hidden) +
        " placed alongside the model or passed via OpenOptions::mmproj_path)");
  }
  throw std::runtime_error(
      "qwen35: image references require a Qwen3.5 safetensors checkpoint containing model.visual.* weights "
      "(e.g. qwen3.5_27b_w4a8_int.safetensors); the loaded checkpoint has no vision tower");
}

std::optional<sw::gguf::File> resolve_vision_gguf(const checkpoint::Meta& meta, const Config& cfg,
                                                  const fs::path& mmproj_path) {
  if (!mmproj_path.empty()) {
    sw::gguf::File vf(mmproj_path);
    TELA_CHECK(has_gguf_vision(vf),
               "qwen35: explicit mmproj_path is not a compatible Qwen3.5 vision GGUF: " +
                   parse::utf8_from_path(mmproj_path));
    const int out_h = checkpoint::mmproj_out_hidden_size(vf);
    TELA_CHECK(out_h == cfg.hidden,
               "qwen35: explicit mmproj_path out_hidden (" + std::to_string(out_h) + ") does not match text hidden (" +
                   std::to_string(cfg.hidden) + "): " + parse::utf8_from_path(mmproj_path));
    if (cfg.vision.valid()) return std::nullopt;
    return vf;
  }
  if (cfg.vision.valid()) return std::nullopt;
  if (const auto* gm = std::get_if<checkpoint::GgufMeta>(&meta)) {
    if (const auto found = checkpoint::find_compatible_mmproj(gm->file.path(), cfg.hidden, &has_gguf_vision)) {
      return sw::gguf::File(*found);
    }
  }
  return std::nullopt;
}

ModelPlan build_model_plan(const checkpoint::Meta& meta, const Config& cfg, int loaded_layers,
                           const sw::gguf::File* vision_gguf) {
  TELA_CHECK(loaded_layers > 0 && loaded_layers <= cfg.num_layers, "qwen35: invalid loaded_layers");
  ModelPlan mp{};

  if (cfg.is_gguf) {
    const auto& gguf = std::get<checkpoint::GgufMeta>(meta).file;
    const auto& emb = gguf.require("token_embd.weight");
    mp.embed.name = "token_embd.weight";
    mp.embed.vocab = cfg.vocab;
    mp.embed.hidden = cfg.hidden;
    mp.embed.src_storage = emb.storage;
    if (emb.storage == sw::Storage::bf16) {
      mp.embed.format = sw::QuantFormat::bf16;
      mp.embed.row_bytes = std::size_t(cfg.hidden) * sizeof(std::uint16_t);
    } else if (emb.storage == sw::Storage::f16 || emb.storage == sw::Storage::f32) {
      mp.embed.format = sw::QuantFormat::bf16;
      mp.embed.convert_to_bf16 = true;
      mp.embed.row_bytes = std::size_t(cfg.hidden) * sizeof(std::uint16_t);
    } else {
      const auto qf = sw::detail::wire_quant_format(emb.storage);
      TELA_CHECK(qf.has_value(), "qwen35: unsupported GGUF embedding storage");
      mp.embed.format = *qf;
      const auto rb = sw::storage_bytes(emb.storage, static_cast<std::size_t>(cfg.hidden), 1u);
      TELA_CHECK(rb.has_value(), "qwen35: invalid GGUF embedding row stride");
      mp.embed.row_bytes = *rb;
    }
    if (gguf.contains("output_norm.weight")) {
      mp.has_final_norm = true;
      mp.final_norm = VecPlan{"output_norm.weight", static_cast<std::size_t>(cfg.hidden), false, 0u};
    }

    mp.layers.resize(static_cast<std::size_t>(loaded_layers));
    for (int l = 0; l < loaded_layers; ++l) {
      LayerPlan& lp = mp.layers[static_cast<std::size_t>(l)];
      lp.index = l;
      lp.kind = cfg.layer_kinds[static_cast<std::size_t>(l)];
      const std::string gp = "blk." + std::to_string(l) + ".";
      Bump b = Bump::measure();

      lp.input_norm = plan_vec(gp + "attn_norm.weight", static_cast<std::size_t>(cfg.hidden), false, b);
      const std::string post_name = gguf.contains(gp + "post_attention_norm.weight")
                                        ? (gp + "post_attention_norm.weight")
                                        : (gp + "ffn_norm.weight");
      lp.post_norm = plan_vec(post_name, static_cast<std::size_t>(cfg.hidden), false, b);

      if (lp.kind == LayerKind::gdn) {
        lp.a_is_neg_exp = true;
        lp.head_map = seppia::kernels::gdn::HeadMap::tiled;
        if (gguf.contains(gp + "attn_qkv_gate.weight")) {
          lp.qkv_has_z = true;
          lp.qkv = plan_gguf_matrix(gguf, gp + "attn_qkv_gate.weight", cfg.gdn_qkv_dim() + cfg.gdn_value_dim(),
                                    cfg.hidden, b);
        } else {
          lp.qkv = plan_gguf_matrix(gguf, gp + "attn_qkv.weight", cfg.gdn_qkv_dim(), cfg.hidden, b);
          lp.z = plan_gguf_matrix(gguf, gp + "attn_gate.weight", cfg.gdn_value_dim(), cfg.hidden, b);
        }
        if (gguf.contains(gp + "ssm_beta_alpha.weight")) {
          lp.ba = plan_gguf_matrix(gguf, gp + "ssm_beta_alpha.weight", 2 * cfg.gdn_v_heads, cfg.hidden, b);
        } else {
          lp.b = plan_gguf_matrix(gguf, gp + "ssm_beta.weight", cfg.gdn_v_heads, cfg.hidden, b);
          lp.a = plan_gguf_matrix(gguf, gp + "ssm_alpha.weight", cfg.gdn_v_heads, cfg.hidden, b);
        }
        lp.gdn_out = plan_gguf_matrix(gguf, gp + "ssm_out.weight", cfg.hidden, cfg.gdn_value_dim(), b);
        lp.conv_w = plan_vec(gp + "ssm_conv1d.weight",
                             static_cast<std::size_t>(cfg.gdn_qkv_dim()) * static_cast<std::size_t>(cfg.gdn_conv_k),
                             false, b);
        lp.a_log = plan_vec(gp + "ssm_a", static_cast<std::size_t>(cfg.gdn_v_heads), false, b);
        lp.dt_bias = plan_vec(gp + "ssm_dt.bias", static_cast<std::size_t>(cfg.gdn_v_heads), false, b);
        lp.gdn_norm = plan_vec(gp + "ssm_norm.weight", static_cast<std::size_t>(cfg.gdn_head_dim), false, b);
      } else {
        const int q_rows = cfg.has_attn_gate ? (2 * cfg.q_dim()) : cfg.q_dim();
        lp.q_proj = plan_gguf_matrix(gguf, gp + "attn_q.weight", q_rows, cfg.hidden, b);
        lp.k_proj = plan_gguf_matrix(gguf, gp + "attn_k.weight", cfg.kv_dim(), cfg.hidden, b);
        lp.v_proj = plan_gguf_matrix(gguf, gp + "attn_v.weight", cfg.kv_dim(), cfg.hidden, b);
        lp.o_proj = plan_gguf_matrix(gguf, gp + "attn_output.weight", cfg.hidden, cfg.q_dim(), b);
        if (cfg.has_qk_norm) {
          lp.q_norm = plan_vec(gp + "attn_q_norm.weight", static_cast<std::size_t>(cfg.head_dim), false, b);
          lp.k_norm = plan_vec(gp + "attn_k_norm.weight", static_cast<std::size_t>(cfg.head_dim), false, b);
        }
      }
      lp.mlp_gate = plan_gguf_matrix(gguf, gp + "ffn_gate.weight", cfg.inter, cfg.hidden, b);
      lp.mlp_up = plan_gguf_matrix(gguf, gp + "ffn_up.weight", cfg.inter, cfg.hidden, b);
      lp.mlp_down = plan_gguf_matrix(gguf, gp + "ffn_down.weight", cfg.hidden, cfg.inter, b);
      lp.total_bytes = round_up(b.offset, k_align);
      mp.total_layer_bytes = checked::add(mp.total_layer_bytes, lp.total_bytes);
      mp.max_layer_bytes = std::max(mp.max_layer_bytes, lp.total_bytes);
    }
    if (cfg.vision.valid()) {
      const bool embedded = has_gguf_vision(gguf);
      TELA_CHECK(embedded || vision_gguf != nullptr, "qwen35: sidecar vision_gguf required for non-embedded GGUF vision");
      mp.vision = build_vision_plan_gguf(embedded ? gguf : *vision_gguf, cfg.vision);
    }
    return mp;
  }

  const Safetensors* st_ptr = checkpoint::as_safetensors(meta);
  TELA_CHECK(st_ptr != nullptr, "qwen35: expected Safetensors checkpoint");
  const Safetensors& st = *st_ptr;
  const std::string emb_name = cfg.hf_prefix + "embed_tokens.weight";
  const TensorView& emb = st.at(emb_name);
  mp.embed.name = emb_name;
  mp.embed.vocab = cfg.vocab;
  mp.embed.hidden = cfg.hidden;
  if (emb.dtype == Dtype::bf16) {
    mp.embed.format = sw::QuantFormat::bf16;
    mp.embed.src_storage = sw::Storage::bf16;
    mp.embed.row_bytes = std::size_t(cfg.hidden) * sizeof(std::uint16_t);
  } else if (emb.dtype == Dtype::f16 || emb.dtype == Dtype::f32) {
    mp.embed.format = sw::QuantFormat::bf16;
    mp.embed.src_storage = (emb.dtype == Dtype::f32) ? sw::Storage::f32 : sw::Storage::f16;
    mp.embed.convert_to_bf16 = true;
    mp.embed.row_bytes = std::size_t(cfg.hidden) * sizeof(std::uint16_t);
  } else if (emb.dtype == Dtype::i8) {
    mp.embed.format = sw::QuantFormat::bf16;
    mp.embed.src_storage = sw::Storage::i8;
    mp.embed.convert_to_bf16 = true;
    mp.embed.scale_name = cfg.hf_prefix + "embed_tokens.weight_scale";
    TELA_CHECK(st.has(mp.embed.scale_name), "qwen35: INT8 embed_tokens missing weight_scale");
    const TensorView& sv = st.at(mp.embed.scale_name);
    std::size_t sc_elems = 1;
    for (std::int64_t d : sv.shape) sc_elems *= static_cast<std::size_t>(d);
    TELA_CHECK(sc_elems == static_cast<std::size_t>(cfg.vocab),
               "qwen35: INT8 embed_tokens.weight_scale count mismatch");
    mp.embed.has_row_scales = true;
    mp.embed.row_bytes = std::size_t(cfg.hidden) * sizeof(std::uint16_t);
  } else {
    throw std::runtime_error("qwen35: unsupported Safetensors embed dtype " + std::string(dtype_name(emb.dtype)));
  }

  const std::string fn_name = cfg.hf_prefix + "norm.weight";
  if (st.has(fn_name)) {
    mp.has_final_norm = true;
    mp.final_norm = VecPlan{fn_name, static_cast<std::size_t>(cfg.hidden), true, 0u};
  }

  mp.layers.resize(static_cast<std::size_t>(loaded_layers));
  for (int l = 0; l < loaded_layers; ++l) {
    LayerPlan& lp = mp.layers[static_cast<std::size_t>(l)];
    lp.index = l;
    lp.kind = cfg.layer_kinds[static_cast<std::size_t>(l)];
    const std::string hp = cfg.hf_prefix + "layers." + std::to_string(l) + ".";
    Bump b = Bump::measure();

    lp.input_norm = plan_vec(hp + "input_layernorm.weight", static_cast<std::size_t>(cfg.hidden), true, b);
    lp.post_norm = plan_vec(hp + "post_attention_layernorm.weight", static_cast<std::size_t>(cfg.hidden), true, b);

    if (lp.kind == LayerKind::gdn) {
      lp.a_is_neg_exp = false;
      lp.head_map = seppia::kernels::gdn::HeadMap::grouped;
      const std::string g = hp + "linear_attn.";
      lp.qkv = plan_st_matrix(st, g + "in_proj_qkv", cfg.gdn_qkv_dim(), cfg.hidden, b);
      lp.z = plan_st_matrix(st, g + "in_proj_z", cfg.gdn_value_dim(), cfg.hidden, b);
      lp.a = plan_st_matrix(st, g + "in_proj_a", cfg.gdn_v_heads, cfg.hidden, b);
      lp.b = plan_st_matrix(st, g + "in_proj_b", cfg.gdn_v_heads, cfg.hidden, b);
      lp.gdn_out = plan_st_matrix(st, g + "out_proj", cfg.hidden, cfg.gdn_value_dim(), b);
      lp.conv_w = plan_vec(g + "conv1d.weight",
                           static_cast<std::size_t>(cfg.gdn_qkv_dim()) * static_cast<std::size_t>(cfg.gdn_conv_k),
                           false, b);
      lp.a_log = plan_vec(g + "A_log", static_cast<std::size_t>(cfg.gdn_v_heads), false, b);
      lp.dt_bias = plan_vec(g + "dt_bias", static_cast<std::size_t>(cfg.gdn_v_heads), false, b);
      lp.gdn_norm = plan_vec(g + "norm.weight", static_cast<std::size_t>(cfg.gdn_head_dim), false, b);
    } else {
      const std::string a = hp + "self_attn.";
      const int q_rows = cfg.has_attn_gate ? (2 * cfg.q_dim()) : cfg.q_dim();
      lp.q_proj = plan_st_matrix(st, a + "q_proj", q_rows, cfg.hidden, b);
      lp.k_proj = plan_st_matrix(st, a + "k_proj", cfg.kv_dim(), cfg.hidden, b);
      lp.v_proj = plan_st_matrix(st, a + "v_proj", cfg.kv_dim(), cfg.hidden, b);
      lp.o_proj = plan_st_matrix(st, a + "o_proj", cfg.hidden, cfg.q_dim(), b);
      if (cfg.has_qk_norm) {
        lp.q_norm = plan_vec(a + "q_norm.weight", static_cast<std::size_t>(cfg.head_dim), true, b);
        lp.k_norm = plan_vec(a + "k_norm.weight", static_cast<std::size_t>(cfg.head_dim), true, b);
      }
    }
    const std::string m = hp + "mlp.";
    lp.mlp_gate = plan_st_matrix(st, m + "gate_proj", cfg.inter, cfg.hidden, b);
    lp.mlp_up = plan_st_matrix(st, m + "up_proj", cfg.inter, cfg.hidden, b);
    lp.mlp_down = plan_st_matrix(st, m + "down_proj", cfg.hidden, cfg.inter, b);
    lp.total_bytes = round_up(b.offset, k_align);
    mp.total_layer_bytes = checked::add(mp.total_layer_bytes, lp.total_bytes);
    mp.max_layer_bytes = std::max(mp.max_layer_bytes, lp.total_bytes);
  }
  if (cfg.vision.valid()) {
    if (vision_gguf != nullptr && !st.has(cfg.vision.prefix + "patch_embed.proj.weight")) {
      mp.vision = build_vision_plan_gguf(*vision_gguf, cfg.vision);
    } else {
      mp.vision = build_vision_plan(st, cfg.vision);
    }
  }
  return mp;
}

void stage_vec_host(const checkpoint::Meta& meta, const VecPlan& plan, float* dst) {
  if (plan.count == 0) return;
  if (const auto* gm = std::get_if<checkpoint::GgufMeta>(&meta)) {
    const auto vals = gm->file.read_f32(plan.name);
    TELA_CHECK(vals.size() == plan.count, "qwen35: GGUF vector count mismatch for " + plan.name);
    std::memcpy(dst, vals.data(), plan.count * sizeof(float));
  } else {
    const Safetensors* st = checkpoint::as_safetensors(meta);
    TELA_CHECK(st != nullptr, "qwen35: expected Safetensors");
    read_into(*st, plan.name, dst, plan.count);
  }
  if (plan.add_one) {
    for (std::size_t i = 0; i < plan.count; ++i) dst[i] += 1.0f;
  }
}

void collect_vec_copies(const checkpoint::Meta& meta, const os::MappedFile* gguf_file, const VecPlan& plan,
                        std::size_t base_offset, StagedCopies& out) {
  if (plan.count == 0) return;
  const std::size_t bytes = checked::mul(plan.count, sizeof(float));
  const std::size_t dst_off = checked::add(base_offset, plan.offset);
  if (!plan.add_one) {
    if (const auto* gm = std::get_if<checkpoint::GgufMeta>(&meta)) {
      const auto& t = gm->file.require(plan.name);
      if (t.storage == sw::Storage::f32 && t.bytes == bytes) {
        out.raw.push_back(RawCopy{dst_off, gguf_source(t, gguf_file)});
        return;
      }
    } else {
      const Safetensors* st = checkpoint::as_safetensors(meta);
      TELA_CHECK(st != nullptr, "qwen35: expected Safetensors");
      const TensorView& tv = st->at(plan.name);
      if (tv.dtype == Dtype::f32 && tv.bytes == bytes) {
        out.raw.push_back(RawCopy{dst_off, st->slice(tv)});
        return;
      }
    }
  }
  const std::size_t hoff = alloc_conv(out, bytes);
  stage_vec_host(meta, plan, reinterpret_cast<float*>(out.conv_data.data() + hoff));
  out.conv.push_back(ConvCopy{dst_off, hoff, bytes});
}

void collect_layer_copies(const checkpoint::Meta& meta, const os::MappedFile* gguf_file, const LayerPlan& plan,
                          std::size_t base_offset, StagedCopies& out) {
  const auto push_vec = [&](const VecPlan& vp) { collect_vec_copies(meta, gguf_file, vp, base_offset, out); };
  const auto push_mat = [&](const MatrixPlan& mp) {
    if (mp.data_bytes == 0) return;
    if (const auto* gm = std::get_if<checkpoint::GgufMeta>(&meta)) {
      collect_matrix_gguf(gm->file, gguf_file, mp, base_offset, out);
    } else {
      collect_matrix_st(*checkpoint::as_safetensors(meta), mp, base_offset, out);
    }
  };

  push_vec(plan.input_norm);
  push_vec(plan.post_norm);
  if (plan.kind == LayerKind::gdn) {
    push_mat(plan.qkv);
    push_mat(plan.z);
    push_mat(plan.a);
    push_mat(plan.b);
    push_mat(plan.ba);
    push_mat(plan.gdn_out);
    push_vec(plan.conv_w);
    push_vec(plan.a_log);
    push_vec(plan.dt_bias);
    push_vec(plan.gdn_norm);
  } else {
    push_mat(plan.q_proj);
    push_mat(plan.k_proj);
    push_mat(plan.v_proj);
    push_mat(plan.o_proj);
    push_vec(plan.q_norm);
    push_vec(plan.k_norm);
  }
  push_mat(plan.mlp_gate);
  push_mat(plan.mlp_up);
  push_mat(plan.mlp_down);
}

void stage_layer_host(const checkpoint::Meta& meta, const LayerPlan& plan, std::byte* host_dst) {
  StagedCopies copies{};
  collect_layer_copies(meta, nullptr, plan, 0u, copies);
  apply_copies_host(copies, host_dst);
}

LayerDevice bind_layer_device(const LayerPlan& plan, const std::byte* dev_base) noexcept {
  LayerDevice d{};
  auto vptr = [&](const VecPlan& vp) -> const float* {
    return vp.count > 0 ? reinterpret_cast<const float*>(dev_base + vp.offset) : nullptr;
  };
  d.input_norm = vptr(plan.input_norm);
  d.post_norm = vptr(plan.post_norm);
  if (plan.kind == LayerKind::gdn) {
    d.qkv = bind_matrix(plan.qkv, dev_base);
    d.z = bind_matrix(plan.z, dev_base);
    d.a = bind_matrix(plan.a, dev_base);
    d.b = bind_matrix(plan.b, dev_base);
    d.ba = bind_matrix(plan.ba, dev_base);
    d.gdn_out = bind_matrix(plan.gdn_out, dev_base);
    d.conv_w = vptr(plan.conv_w);
    d.a_log = vptr(plan.a_log);
    d.dt_bias = vptr(plan.dt_bias);
    d.gdn_norm = vptr(plan.gdn_norm);
    d.qkv_has_z = plan.qkv_has_z;
    d.a_is_neg_exp = plan.a_is_neg_exp;
    d.head_map = plan.head_map;
  } else {
    d.q_proj = bind_matrix(plan.q_proj, dev_base);
    d.k_proj = bind_matrix(plan.k_proj, dev_base);
    d.v_proj = bind_matrix(plan.v_proj, dev_base);
    d.o_proj = bind_matrix(plan.o_proj, dev_base);
    d.q_norm = vptr(plan.q_norm);
    d.k_norm = vptr(plan.k_norm);
  }
  d.mlp_gate = bind_matrix(plan.mlp_gate, dev_base);
  d.mlp_up = bind_matrix(plan.mlp_up, dev_base);
  d.mlp_down = bind_matrix(plan.mlp_down, dev_base);
  return d;
}

void collect_vision_copies(const checkpoint::Meta& meta, const VisionPlan& plan, std::size_t base_offset,
                           StagedCopies& out, const sw::gguf::File* vision_gguf, const os::MappedFile* vision_file) {
  TELA_CHECK(plan.present, "qwen35: vision plan is not present");
  auto collect_all = [&](auto&& push_patch, auto&& push_mat, auto&& push_vec) {
    auto push_lin = [&](const VisionLinearPlan& vl) {
      push_mat(vl.weight);
      push_vec(vl.bias);
    };
    push_patch(plan.patch_proj.weight);
    push_vec(plan.patch_proj.bias);
    push_vec(plan.pos_embed);
    for (const VisionBlockPlan& blk : plan.blocks) {
      push_vec(blk.norm1_w);
      push_vec(blk.norm1_b);
      push_vec(blk.norm2_w);
      push_vec(blk.norm2_b);
      push_lin(blk.qkv);
      push_lin(blk.proj);
      push_lin(blk.fc1);
      push_lin(blk.fc2);
    }
    push_vec(plan.merger_norm_w);
    push_vec(plan.merger_norm_b);
    push_lin(plan.merger_fc1);
    push_lin(plan.merger_fc2);
  };
  if (plan.is_gguf) {
    const sw::gguf::File* gf_ptr = vision_gguf;
    if (gf_ptr == nullptr) {
      const auto* gm = std::get_if<checkpoint::GgufMeta>(&meta);
      TELA_CHECK(gm != nullptr, "qwen35: GGUF vision staging requires GGUF checkpoint or sidecar mmproj");
      gf_ptr = &gm->file;
    }
    const sw::gguf::File& gf = *gf_ptr;
    collect_all(
        [&](const MatrixPlan& mp) {
          collect_gguf_patch_matrix(gf, vision_file, mp, plan.patch_proj_t1_name, plan.patch_size, base_offset, out);
        },
        [&](const MatrixPlan& mp) { collect_matrix_gguf(gf, vision_file, mp, base_offset, out); },
        [&](const Bf16VecPlan& vp) { collect_bf16_vec_gguf(gf, vision_file, vp, base_offset, out); });
    return;
  }
  const Safetensors* st_ptr = checkpoint::as_safetensors(meta);
  TELA_CHECK(st_ptr != nullptr, "qwen35: vision staging requires Safetensors checkpoint");
  const Safetensors& st = *st_ptr;
  collect_all(
      [&](const MatrixPlan& mp) { collect_matrix_st(st, mp, base_offset, out); },
      [&](const MatrixPlan& mp) { collect_matrix_st(st, mp, base_offset, out); },
      [&](const Bf16VecPlan& vp) { collect_bf16_vec_st(st, vp, base_offset, out); });
}

VisionDevice bind_vision_device(const VisionPlan& plan, const std::byte* dev_base) {
  VisionDevice d{};
  auto bptr = [&](const Bf16VecPlan& v) -> const __nv_bfloat16* {
    return v.count > 0 ? reinterpret_cast<const __nv_bfloat16*>(dev_base + v.offset) : nullptr;
  };
  auto blin = [&](const VisionLinearPlan& vl) -> VisionLinearDevice {
    return {bind_matrix(vl.weight, dev_base), bptr(vl.bias)};
  };
  d.patch_proj = blin(plan.patch_proj);
  d.pos_embed = bptr(plan.pos_embed);
  d.blocks.resize(plan.blocks.size());
  for (std::size_t i = 0; i < plan.blocks.size(); ++i) {
    const VisionBlockPlan& bp = plan.blocks[i];
    VisionBlockDevice& bd = d.blocks[i];
    bd.norm1_w = bptr(bp.norm1_w);
    bd.norm1_b = bptr(bp.norm1_b);
    bd.norm2_w = bptr(bp.norm2_w);
    bd.norm2_b = bptr(bp.norm2_b);
    bd.qkv = blin(bp.qkv);
    bd.proj = blin(bp.proj);
    bd.fc1 = blin(bp.fc1);
    bd.fc2 = blin(bp.fc2);
  }
  d.merger_norm_w = bptr(plan.merger_norm_w);
  d.merger_norm_b = bptr(plan.merger_norm_b);
  d.merger_fc1 = blin(plan.merger_fc1);
  d.merger_fc2 = blin(plan.merger_fc2);
  return d;
}

void stage_embed_rows_host(const checkpoint::Meta& meta, const EmbedPlan& plan, std::span<const std::int32_t> ids,
                           std::byte* data_dst, float* scale_dst) {
  const std::byte* src_base = nullptr;
  const std::byte* scale_base = nullptr;
  Dtype scale_dtype = Dtype::f32;
  if (const auto* gm = std::get_if<checkpoint::GgufMeta>(&meta)) {
    src_base = gm->file.require(plan.name).data;
  } else {
    const Safetensors& st = *checkpoint::as_safetensors(meta);
    src_base = st.at(plan.name).data;
    if (plan.has_row_scales) {
      const TensorView& sv = st.at(plan.scale_name);
      scale_base = sv.data;
      scale_dtype = sv.dtype;
    }
  }

  for (std::size_t i = 0; i < ids.size(); ++i) {
    const std::int32_t id = ids[i];
    TELA_CHECK(id >= 0 && id < plan.vocab, "qwen35: token id out of vocab range: " + std::to_string(id));
    float row_scale = 1.0f;
    if (plan.has_row_scales) {
      if (scale_dtype == Dtype::f32) {
        std::memcpy(&row_scale, scale_base + std::size_t(id) * sizeof(float), sizeof(float));
      } else if (scale_dtype == Dtype::bf16) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, scale_base + std::size_t(id) * sizeof(std::uint16_t), sizeof(std::uint16_t));
        row_scale = bf16::to_f32(bits);
      } else if (scale_dtype == Dtype::f16) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, scale_base + std::size_t(id) * sizeof(std::uint16_t), sizeof(std::uint16_t));
        row_scale = seppia::f16_to_f32(bits);
      } else {
        throw std::runtime_error("qwen35: unsupported embed scale dtype");
      }
      if (scale_dst != nullptr) scale_dst[i] = row_scale;
    }
    std::byte* dst_row = data_dst + i * plan.row_bytes;
    if (!plan.convert_to_bf16) {
      std::memcpy(dst_row, src_base + std::size_t(id) * plan.row_bytes, plan.row_bytes);
    } else if (plan.src_storage == sw::Storage::i8) {
      const auto* srow = reinterpret_cast<const std::int8_t*>(src_base) + std::size_t(id) * std::size_t(plan.hidden);
      auto* out16 = reinterpret_cast<std::uint16_t*>(dst_row);
      for (int c = 0; c < plan.hidden; ++c) {
        out16[c] = bf16::from_f32(static_cast<float>(srow[c]) * row_scale);
      }
    } else if (plan.src_storage == sw::Storage::f32) {
      const std::byte* srow = src_base + std::size_t(id) * std::size_t(plan.hidden) * sizeof(float);
      convert_f32_bytes_to_bf16(srow, reinterpret_cast<std::uint16_t*>(dst_row), static_cast<std::size_t>(plan.hidden));
    } else {
      const std::byte* srow = src_base + std::size_t(id) * std::size_t(plan.hidden) * sizeof(std::uint16_t);
      convert_f16_bytes_to_bf16(srow, reinterpret_cast<std::uint16_t*>(dst_row), static_cast<std::size_t>(plan.hidden));
    }
  }
}

}  // namespace detail
}  // namespace tela::qwen35
