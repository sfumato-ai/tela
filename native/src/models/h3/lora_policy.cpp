#include "models/h3/lora_policy.h"

#include "core/safetensors.h"
#include "models/h3/config.h"

#include <string>

namespace h3::model {
namespace {

constexpr int k_inner = heads * head_dim;

bool is_dit_overlay_tensor_name(std::string_view name) noexcept {
  if (name.starts_with("dwd_") || lora::is_adapter_tensor(name) || lora::has_peft_adapter_infix(name)) return false;
  const std::string_view bare = lora::strip_prefixes(name);
  if (bare == "adaln_t_table" || bare == "rope.inv_freq" || bare == "time_embedder.table") return true;
  static constexpr std::string_view k_prefixes[] = {
      "blocks.", "token_refiner.", "final_layer.", "video_patch_proj.", "audio_patch_proj.",
      "condition_proj.", "transformer_blocks.", "norm_out.", "proj_out.", "audio_proj_out.",
      "proj_in.", "audio_proj_in.", "context_embedder.",
  };
  for (std::string_view p : k_prefixes)
    if (bare.starts_with(p)) return true;
  return false;
}

template <class Pred>
bool any_tensor_name(const std::filesystem::path& path, Pred&& pred) {
  if (path.empty() || !std::filesystem::exists(path)) return false;
  try {
    const Safetensors st(path);
    for (const std::string& name : st.names())
      if (pred(std::string_view(name))) return true;
  } catch (...) {}
  return false;
}

}

std::optional<lora::Alias> h3_lora_alias(std::string_view raw_key) {
  const std::string_view bare = lora::strip_prefixes(raw_key);
  if (bare == "context_embedder") return lora::Alias{"condition_proj", 0, false};

  std::string_view out_prefix;
  std::string_view rest;
  if (bare.starts_with("transformer_blocks.")) {
    out_prefix = "blocks.";
    rest = bare.substr(std::string_view("transformer_blocks.").size());
  } else if (bare.starts_with("token_refiner.refiner_blocks.")) {
    out_prefix = "token_refiner.blocks.";
    rest = bare.substr(std::string_view("token_refiner.refiner_blocks.").size());
  } else {
    return std::nullopt;
  }

  const std::size_t dot = rest.find('.');
  if (dot == std::string_view::npos) return std::nullopt;
  const std::string_view idx = rest.substr(0, dot);
  const std::string_view tail = rest.substr(dot);
  struct TailMap {
    std::string_view tail;
    std::string_view mapped;
    int row_offset;
    bool swap;
  };
  static constexpr TailMap k_tails[] = {
      {".attn.to_qkv", ".attn.qkv_proj", 0, false},
      {".attn.to_q", ".attn.qkv_proj", 0, false},
      {".attn.to_k", ".attn.qkv_proj", k_inner, false},
      {".attn.to_v", ".attn.qkv_proj", 2 * k_inner, false},
      {".attn.to_out.0", ".attn.out_proj", 0, false},
      {".ff.net.0.proj", ".mlp.fc1", 0, true},
      {".ff.net.2", ".mlp.fc2", 0, false},
  };
  for (const TailMap& t : k_tails) {
    if (tail != t.tail) continue;
    std::string target;
    target.reserve(out_prefix.size() + idx.size() + t.mapped.size());
    target.append(out_prefix).append(idx).append(t.mapped);
    return lora::Alias{std::move(target), t.row_offset, t.swap};
  }
  return std::nullopt;
}

bool is_h3_overlay_tensor(std::string_view tensor_name) {
  return tensor_name.starts_with("dwd_") || is_dit_overlay_tensor_name(tensor_name);
}

bool is_h3_basis_tensor(std::string_view tensor_name) noexcept {
  const std::string_view bare = lora::strip_prefixes(tensor_name);
  static constexpr std::string_view k_sfx[] = {
      ".lora_A.weight", ".lora_B.weight", ".lora_down.weight", ".lora_up.weight", ".alpha",
  };
  for (std::string_view s : k_sfx) {
    if (!bare.ends_with(s)) continue;
    const std::string_view stem = bare.substr(0, bare.size() - s.size());
    return stem == "proj_out.basis_proj" || stem == "audio_proj_out.basis_proj";
  }
  return false;
}

lora::KeyPolicy lora_policy() noexcept { return {&h3_lora_alias, &is_h3_overlay_tensor, &is_h3_basis_tensor}; }

bool has_dit_overlay_tensors(const std::filesystem::path& path) {
  return any_tensor_name(path, is_dit_overlay_tensor_name);
}

bool has_dit_adapter_tensors(const std::filesystem::path& path) {
  return any_tensor_name(path, [](std::string_view name) {
    return is_dit_overlay_tensor_name(name) || (!name.starts_with("dwd_") && lora::is_adapter_tensor(name));
  });
}

bool has_h3_basis_head(const std::filesystem::path& path) {
  return any_tensor_name(path, is_h3_basis_tensor);
}

}
