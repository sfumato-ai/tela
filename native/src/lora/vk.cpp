#include "lora/vk.h"

#include "core/math.h"
#include "core/parse.h"
#include "core/safetensors.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace tela::vk_lora {
namespace {

enum class Role : std::uint8_t { none, down, up, alpha };

std::string_view strip_prefixes(std::string_view sv) noexcept {
  static constexpr std::string_view k_pfx[] = {
      "base_model.", "model.", "diffusion_model.", "transformer.", "unet.",
  };
  bool changed = true;
  while (changed) {
    changed = false;
    for (std::string_view p : k_pfx) {
      if (sv.starts_with(p)) {
        sv.remove_prefix(p.size());
        changed = true;
      }
    }
  }
  return sv;
}

std::pair<std::string_view, Role> split_role(std::string_view name) noexcept {
  struct Rule {
    std::string_view suffix;
    Role role;
  };
  static constexpr Rule k_rules[] = {
      {".lora_linear_layer.down.weight", Role::down},
      {".lora_linear_layer.up.weight", Role::up},
      {".lora_down.weight", Role::down},
      {".lora_up.weight", Role::up},
      {".lora_A.weight", Role::down},
      {".lora_B.weight", Role::up},
      {".lora_a.weight", Role::down},
      {".lora_b.weight", Role::up},
      {".lora.down.weight", Role::down},
      {".lora.up.weight", Role::up},
      {"_lora.down.weight", Role::down},
      {"_lora.up.weight", Role::up},
      {".lora_A", Role::down},
      {".lora_B", Role::up},
      {".lora_a", Role::down},
      {".lora_b", Role::up},
      {".alpha", Role::alpha},
  };
  for (const Rule& r : k_rules) {
    if (name.ends_with(r.suffix) && name.size() > r.suffix.size()) {
      return {name.substr(0, name.size() - r.suffix.size()), r.role};
    }
  }
  return {name, Role::none};
}

bool keys_match(std::string_view adapter_key, std::string_view target_key) noexcept {
  const std::string_view ak = strip_prefixes(adapter_key);
  std::string_view tk = strip_prefixes(target_key);
  if (tk.ends_with(".weight")) tk.remove_suffix(7);
  if (ak == tk) return true;
  if (tk.starts_with("dit.") && ak == tk.substr(4)) return true;
  if (ak.starts_with("dit.") && ak.substr(4) == tk) return true;
  return false;
}

}

std::string canonical_key(std::string_view raw) noexcept {
  std::string_view sv = strip_prefixes(raw);
  if (sv.ends_with(".weight")) sv.remove_suffix(7);
  return std::string(sv);
}

FileSpec parse_spec(std::string_view raw) {
  const std::size_t base_start = parse::path_modifier_start(raw);
  const auto tail = parse::split(raw.substr(base_start), ':');
  if (tail.empty() || tail[0].empty() || tail.size() > 3) {
    throw std::invalid_argument("lora: expected file[:strength[:fold|branch]], got '" + std::string(raw) + "'");
  }
  FileSpec spec;
  spec.path = parse::path_from_utf8(raw.substr(0, base_start + tail[0].size()));
  if (tail.size() > 1 && !tail[1].empty()) {
    spec.strength = parse::number<float>("--lora", raw, tail[1]);
    if (!std::isfinite(spec.strength)) throw std::invalid_argument("lora: strength must be finite");
  }
  if (tail.size() > 2 && !tail[2].empty()) {
    const std::string mode = parse::ascii_lower(tail[2]);
    if (mode == "fold") spec.apply = ApplyMode::fold;
    else if (mode == "branch") spec.apply = ApplyMode::branch;
    else if (mode == "ref") {
      throw std::runtime_error("lora: :ref mode is not yet supported on the Vulkan backend (build with -DTELA_BACKEND=cuda)");
    }
    else throw std::invalid_argument("lora: mode must be 'fold', 'branch', or 'ref', got '" + std::string(tail[2]) + "'");
  }
  return spec;
}

Stack Stack::load(const std::vector<FileSpec>& specs) {
  Stack out;
  for (const FileSpec& spec : specs) {
    if (spec.strength == 0.0f) continue;
    Safetensors st(spec.path);
    double meta_alpha = -1.0;
    if (const auto it = st.metadata().find("lora_alpha"); it != st.metadata().end() && !it->second.empty()) {
      meta_alpha = std::stod(it->second);
    }

    struct Raw {
      std::string down_key;
      std::string up_key;
      std::string alpha_key;
    };
    std::unordered_map<std::string, Raw> by_stem;
    for (const std::string& name : st.names()) {
      const auto [stem, role] = split_role(name);
      if (role == Role::none) continue;
      auto& entry = by_stem[std::string(stem)];
      if (role == Role::down) entry.down_key = name;
      else if (role == Role::up) entry.up_key = name;
      else if (role == Role::alpha) entry.alpha_key = name;
    }

    for (const auto& [stem, raw] : by_stem) {
      if (raw.down_key.empty() || raw.up_key.empty()) continue;
      const TensorView& dv = st.at(raw.down_key);
      const TensorView& uv = st.at(raw.up_key);
      if (dv.shape.size() != 2 || uv.shape.size() != 2 || dv.shape[0] != uv.shape[1]) continue;
      const int rank = static_cast<int>(dv.shape[0]);
      const int in_f = static_cast<int>(dv.shape[1]);
      const int out_f = static_cast<int>(uv.shape[0]);
      if (rank <= 0 || in_f <= 0 || out_f <= 0) continue;

      double alpha = double(rank);
      if (!raw.alpha_key.empty()) alpha = read_scalar_f64(st, raw.alpha_key);
      else if (meta_alpha > 0.0) alpha = meta_alpha;

      AdapterPair pair;
      pair.key = canonical_key(stem);
      pair.out_features = out_f;
      pair.in_features = in_f;
      pair.rank = rank;
      pair.scale = spec.strength * static_cast<float>(alpha / double(rank));
      pair.apply = spec.apply;
      pair.down = read_as<BF16>(st, raw.down_key);
      pair.up = read_as<BF16>(st, raw.up_key);
      out.pairs_.push_back(std::move(pair));
    }
  }
  return out;
}

bool Stack::fold_into_bf16(std::string_view target_key, std::vector<BF16>& w_bf16, int out_features,
                           int in_features) const {
  if (w_bf16.size() != std::size_t(out_features) * std::size_t(in_features)) return false;
  bool applied = false;
  std::vector<float> acc;
  for (const AdapterPair& p : pairs_) {
    if (p.apply != ApplyMode::fold) continue;
    if (!keys_match(p.key, target_key)) continue;
    if (p.out_features != out_features || p.in_features != in_features) continue;
    if (acc.empty()) {
      acc.resize(w_bf16.size());
      for (std::size_t i = 0; i < w_bf16.size(); ++i) acc[i] = host_dtype::bf16_to_float(w_bf16[i]);
    }
    const float sc = p.scale;
    for (int r = 0; r < out_features; ++r) {
      float* dst = acc.data() + std::size_t(r) * in_features;
      const BF16* up_row = p.up.data() + std::size_t(r) * p.rank;
      for (int k = 0; k < p.rank; ++k) {
        const float uk = host_dtype::bf16_to_float(up_row[k]) * sc;
        const BF16* dn_row = p.down.data() + std::size_t(k) * in_features;
        for (int c = 0; c < in_features; ++c) {
          dst[c] += uk * host_dtype::bf16_to_float(dn_row[c]);
        }
      }
    }
    applied = true;
  }
  if (applied) {
    for (std::size_t i = 0; i < w_bf16.size(); ++i) w_bf16[i] = host_dtype::float_to_bf16(acc[i]);
  }
  return applied;
}

std::vector<GpuBranch> Stack::upload_branches(vk::Context& ctx, std::string_view target_key, int out_features,
                                              int in_features, bool include_fold) const {
  std::vector<GpuBranch> out;
  for (const AdapterPair& p : pairs_) {
    if (!include_fold && p.apply == ApplyMode::fold) continue;
    if (!keys_match(p.key, target_key)) continue;
    if (p.out_features != out_features || p.in_features != in_features) continue;
    GpuBranch br;
    br.out_features = out_features;
    br.in_features = in_features;
    br.rank = p.rank;
    br.down = vk::Buffer(ctx, p.down.size() * sizeof(BF16), vk::MemoryUsage::device_local);
    br.down.upload(ctx, p.down.data(), p.down.size() * sizeof(BF16));
    br.up = vk::Buffer(ctx, p.up.size() * sizeof(BF16), vk::MemoryUsage::device_local);
    br.up.upload(ctx, p.up.data(), p.up.size() * sizeof(BF16));
    const std::vector<float> svec(static_cast<std::size_t>(out_features), p.scale);
    br.scale_vec = vk::Buffer(ctx, svec.size() * sizeof(float), vk::MemoryUsage::device_local);
    br.scale_vec.upload(ctx, svec.data(), svec.size() * sizeof(float));
    out.push_back(std::move(br));
  }
  return out;
}

std::size_t branches_scratch_bytes(const std::vector<GpuBranch>& branches, int rows, std::size_t align_bytes) noexcept {
  std::size_t need = 0;
  for (const GpuBranch& br : branches) {
    const std::size_t mid = round_up(std::size_t(rows) * std::size_t(br.rank) * sizeof(BF16), align_bytes);
    const std::size_t dlt = round_up(std::size_t(rows) * std::size_t(br.out_features) * sizeof(BF16), align_bytes);
    need = std::max(need, mid + dlt);
  }
  return need;
}

void record_branches(vk::Batch& batch, vk_ops::Kernels& ops, vk::Arena& arena, const std::vector<GpuBranch>& branches,
                     vk::BufferBinding x, vk::BufferBinding y, int rows) {
  if (branches.empty() || rows <= 0) return;
  for (const GpuBranch& br : branches) {
    auto sc = arena.scope();
    const vk::BufferBinding mid = arena.alloc(std::size_t(rows) * std::size_t(br.rank) * sizeof(BF16));
    const vk::BufferBinding dlt = arena.alloc(std::size_t(rows) * std::size_t(br.out_features) * sizeof(BF16));
    batch.barrier();
    ops.record_gemm_bf16(batch, x, vk_ops::whole(br.down), nullptr, mid, rows, br.rank, br.in_features);
    batch.barrier();
    ops.record_gemm_bf16(batch, mid, vk_ops::whole(br.up), nullptr, dlt, rows, br.out_features, br.rank);
    batch.barrier();
    ops.record_gated_add_bf16(batch, y, dlt, vk_ops::whole(br.scale_vec), rows, br.out_features, false);
    batch.barrier();
  }
}

}
