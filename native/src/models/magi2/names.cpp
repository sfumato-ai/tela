#include "models/magi2/names.h"

#include <array>
#include <charconv>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::magi2 {
namespace {

std::vector<lora::Alias> aliases_cb(const void*, std::string_view raw_key) { return lora_aliases(raw_key); }

bool parse_nonneg_int(std::string_view sv, int& out) noexcept {
  if (sv.empty()) return false;
  int v = -1;
  const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
  if (ec != std::errc{} || ptr != sv.data() + sv.size() || v < 0) return false;
  out = v;
  return true;
}

}  // namespace

std::vector<lora::Alias> lora_aliases(std::string_view raw_key) {
  std::string_view bare = lora::strip_prefixes(raw_key);
  bool under = false;
  for (std::string_view pfx : {"lora_unet_", "lora_transformer_", "lycoris_"}) {
    if (bare.starts_with(pfx)) {
      bare.remove_prefix(pfx.size());
      under = true;
      break;
    }
  }
  const char sep = under ? '_' : '.';
  if (bare.starts_with(under ? "block_" : "block.")) {
    bare.remove_prefix(6);
  }
  const std::string_view layers_pfx = under ? "layers_" : "layers.";
  if (!bare.starts_with(layers_pfx)) return {};
  const std::string_view rest = bare.substr(layers_pfx.size());
  const std::size_t sep_pos = rest.find(sep);
  if (sep_pos == std::string_view::npos || sep_pos == 0) return {};

  const std::string_view idx_sv = rest.substr(0, sep_pos);
  int layer_idx = -1;
  if (!parse_nonneg_int(idx_sv, layer_idx)) return {};
  const std::string_view tail = rest.substr(sep_pos);

  if (tail.find("moe_mlp") != std::string_view::npos || tail.find("W_gate_up") != std::string_view::npos ||
      tail.find("W_down") != std::string_view::npos || tail.find("router") != std::string_view::npos) {
    return {};
  }

  static constexpr std::array<std::string_view, 2> k_attn_dual_tails = {{
      ".attention.linear_qkv",
      ".attention.linear_proj",
  }};
  for (std::string_view target_tail : k_attn_dual_tails) {
    if (!lora::eq_sep(tail, target_tail, under)) continue;
    std::vector<lora::Alias> out;
    out.reserve(4);
    std::string bare_target;
    bare_target.reserve(7 + idx_sv.size() + target_tail.size());
    bare_target.append("layers.").append(idx_sv).append(target_tail);
    out.push_back(lora::Alias{bare_target, 0, false, -1});
    for (int m = 0; m < 3; ++m) {
      std::string sliced = bare_target;
      sliced.append(".m").append(std::to_string(m));
      out.push_back(lora::Alias{std::move(sliced), 0, false, m});
    }
    return out;
  }

  static constexpr std::array<std::string_view, 4> k_dense_2d_tails = {{
      ".mlp.split_linear",
      ".mlp.merge_linear",
      ".mlp.shared_gate_up_proj",
      ".mlp.shared_down_proj",
  }};
  for (std::string_view target_tail : k_dense_2d_tails) {
    if (!lora::eq_sep(tail, target_tail, under)) continue;
    std::string target;
    target.reserve(7 + idx_sv.size() + target_tail.size());
    target.append("layers.").append(idx_sv).append(target_tail);
    return {lora::Alias{std::move(target), 0, false, -1}};
  }

  static constexpr std::array<std::string_view, 4> k_modality_3d_tails = {{
      ".mlp.gate_up_proj",
      ".mlp.down_proj",
      ".mlp.modality_gate_up_proj",
      ".mlp.modality_down_proj",
  }};
  for (std::string_view target_tail : k_modality_3d_tails) {
    if (!lora::eq_sep(tail, target_tail, under)) continue;
    std::vector<lora::Alias> out;
    out.reserve(3);
    for (int m = 0; m < 3; ++m) {
      std::string target;
      target.reserve(10 + idx_sv.size() + target_tail.size());
      target.append("layers.").append(idx_sv).append(target_tail).append(".m").append(std::to_string(m));
      out.push_back(lora::Alias{std::move(target), 0, false, m});
    }
    return out;
  }

  return {};
}

lora::KeyOps lora_key_ops() noexcept {
  return lora::KeyOps{nullptr, nullptr, nullptr, nullptr, nullptr, &aliases_cb};
}

std::vector<lora::Linear> lora_linears(const Config& cfg) {
  std::vector<lora::Linear> out;
  for (int l = 0; l < cfg.num_layers; ++l) {
    const std::string pfx = "layers." + std::to_string(l) + ".";
    if (cfg.attn_modalities(l) == 1) {
      out.push_back({pfx + "attention.linear_qkv", cfg.qkv_rows(), cfg.hidden, cfg.qkv_rows(),
                     lora::BranchKind::kernel, false, 0, false, l});
      out.push_back({pfx + "attention.linear_proj", cfg.hidden, cfg.q_dim(), cfg.hidden,
                     lora::BranchKind::kernel, false, 0, false, l});
    } else {
      for (int m = 0; m < 3; ++m) {
        const std::string ms = ".m" + std::to_string(m);
        out.push_back({pfx + "attention.linear_qkv" + ms, cfg.qkv_rows(), cfg.hidden, cfg.qkv_rows(),
                       lora::BranchKind::kernel, false, 0, false, l});
        out.push_back({pfx + "attention.linear_proj" + ms, cfg.hidden, cfg.q_dim(), cfg.hidden,
                       lora::BranchKind::kernel, false, 0, false, l});
      }
    }
    if (!cfg.is_moe_layer(l)) {
      for (int m = 0; m < 3; ++m) {
        const std::string ms = ".m" + std::to_string(m);
        out.push_back({pfx + "mlp.gate_up_proj" + ms, 2 * cfg.intermediate_size, cfg.hidden,
                       2 * cfg.intermediate_size, lora::BranchKind::kernel, false, 0, false, l});
        out.push_back({pfx + "mlp.down_proj" + ms, cfg.hidden, cfg.intermediate_size, cfg.hidden,
                       lora::BranchKind::kernel, false, 0, false, l});
      }
    } else {
      out.push_back({pfx + "mlp.split_linear", cfg.split_merge_intermediate, cfg.hidden,
                     cfg.split_merge_intermediate, lora::BranchKind::kernel, false, 0, false, l});
      out.push_back({pfx + "mlp.merge_linear", cfg.hidden, cfg.split_merge_intermediate, cfg.hidden,
                     lora::BranchKind::kernel, false, 0, false, l});
      out.push_back({pfx + "mlp.shared_gate_up_proj", 2 * cfg.shared_intermediate, cfg.hidden,
                     2 * cfg.shared_intermediate, lora::BranchKind::kernel, false, 0, false, l});
      out.push_back({pfx + "mlp.shared_down_proj", cfg.hidden, cfg.shared_intermediate, cfg.hidden,
                     lora::BranchKind::kernel, false, 0, false, l});
      for (int m = 0; m < 3; ++m) {
        const std::string ms = ".m" + std::to_string(m);
        out.push_back({pfx + "mlp.modality_gate_up_proj" + ms, 2 * cfg.modality_intermediate, cfg.hidden,
                       2 * cfg.modality_intermediate, lora::BranchKind::kernel, false, 0, false, l});
        out.push_back({pfx + "mlp.modality_down_proj" + ms, cfg.hidden, cfg.modality_intermediate, cfg.hidden,
                       lora::BranchKind::kernel, false, 0, false, l});
      }
    }
  }
  return out;
}

}  // namespace tela::models::magi2
