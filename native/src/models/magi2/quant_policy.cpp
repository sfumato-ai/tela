#include "models/magi2/quant_policy.h"

#include "core/os.h"
#include "core/parse.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::magi2 {
namespace {

namespace fs = std::filesystem;

// dead-wiring-ok: calib
double bpw_of(TensorPrecision prec) noexcept {
  switch (prec) {
    case TensorPrecision::bf16: return 16.0;
    case TensorPrecision::int8_convrot: return 8.24;
    case TensorPrecision::nvfp4: return 4.50;
    case TensorPrecision::exl3_2b: return 2.0;
    case TensorPrecision::exl3_3b: return 3.0;
    case TensorPrecision::exl3_4b: return 4.0;
  }
  return 16.0;
}

}  // namespace

void write_bytes_atomic(const fs::path& final_path, std::string_view bytes) {
  const fs::path tmp = parse::path_from_utf8(parse::utf8_from_path(final_path) + ".tmp");
  std::FILE* fp = os::open_file_write(tmp);
  if (!fp) {
    throw std::runtime_error("magi2 commit: failed to open temp file " + parse::utf8_from_path(tmp));
  }
  const std::size_t wrote = std::fwrite(bytes.data(), 1, bytes.size(), fp);
  bool ok = (wrote == bytes.size()) && (std::fflush(fp) == 0);
  if (ok) {
    try {
      os::sync_file(fp, tmp);
    } catch (...) {
      std::fclose(fp);
      std::error_code ec;
      fs::remove(tmp, ec);
      throw;
    }
  }
  const int closed = std::fclose(fp);
  if (!ok || closed != 0) {
    std::error_code ec;
    fs::remove(tmp, ec);
    throw std::runtime_error("magi2 commit: write failed for " + parse::utf8_from_path(tmp));
  }
  os::atomic_replace(tmp, final_path);
}

std::optional<QuantProfile> parse_quant_profile(std::string_view name) noexcept {
  const std::string low = parse::ascii_lower(parse::trim(name));
  if (low == "int8-convrot" || low == "int8_convrot") return QuantProfile::int8_convrot;
  if (low == "dynamic-nvfp4" || low == "dynamic_nvfp4" || low == "nvfp4") return QuantProfile::dynamic_nvfp4;
  if (low == "ud-exl3-3.0" || low == "ud_exl3_3_0" || low == "exl3-3.0") return QuantProfile::ud_exl3_3_0;
  if (low == "ud-exl3-2.5" || low == "ud_exl3_2_5" || low == "exl3-2.5") return QuantProfile::ud_exl3_2_5;
  if (low == "ud-exl3-2.0" || low == "ud_exl3_2_0" || low == "exl3-2.0") return QuantProfile::ud_exl3_2_0;
  return std::nullopt;
}

std::string_view quant_profile_name(QuantProfile profile) noexcept {
  switch (profile) {
    case QuantProfile::int8_convrot: return "int8-convrot";
    case QuantProfile::dynamic_nvfp4: return "dynamic-nvfp4";
    case QuantProfile::ud_exl3_3_0: return "ud-exl3-3.0";
    case QuantProfile::ud_exl3_2_5: return "ud-exl3-2.5";
    case QuantProfile::ud_exl3_2_0: return "ud-exl3-2.0";
  }
  return "int8-convrot";
}

int parse_layer_index(std::string_view tensor_name) noexcept {
  constexpr std::string_view k_pfx = "block.layers.";
  if (!tensor_name.starts_with(k_pfx)) return -1;
  const std::string_view rest = tensor_name.substr(k_pfx.size());
  const std::size_t dot = rest.find('.');
  if (dot == std::string_view::npos || dot == 0) return -1;
  int idx = -1;
  const auto [ptr, ec] = std::from_chars(rest.data(), rest.data() + dot, idx);
  return (ec == std::errc{} && ptr == rest.data() + dot && idx >= 0) ? idx : -1;
}

bool is_outer_moe_layer(int layer) noexcept { return (layer >= 2 && layer <= 5) || (layer >= 34 && layer <= 37); }

// dead-wiring-ok: calib
int exl3_bits_of(TensorPrecision prec) noexcept {
  switch (prec) {
    case TensorPrecision::exl3_2b: return 2;
    case TensorPrecision::exl3_3b: return 3;
    case TensorPrecision::exl3_4b: return 4;
    case TensorPrecision::bf16:
    case TensorPrecision::int8_convrot:
    case TensorPrecision::nvfp4: return 0;
  }
  return 0;
}

TensorPrecision classify_tensor(std::string_view tensor_name, QuantProfile profile) {
  if (tensor_name.starts_with("pre_adapter.") || tensor_name.starts_with("post_adapter.")) {
    return TensorPrecision::bf16;
  }
  if (tensor_name.find(".mhc_attn.") != std::string_view::npos ||
      tensor_name.find(".mhc_mlp.") != std::string_view::npos ||
      tensor_name.find(".router.") != std::string_view::npos || tensor_name.ends_with(".sinks") ||
      tensor_name.find(".attention.linear_g.") != std::string_view::npos ||
      tensor_name.find("_norm.") != std::string_view::npos) {
    return TensorPrecision::bf16;
  }

  const int layer = parse_layer_index(tensor_name);
  const bool outer = is_outer_moe_layer(layer);

  if (tensor_name.ends_with(".mlp.moe_mlp.W_gate_up")) {
    switch (profile) {
      case QuantProfile::int8_convrot: return TensorPrecision::int8_convrot;
      case QuantProfile::dynamic_nvfp4: return TensorPrecision::nvfp4;
      case QuantProfile::ud_exl3_3_0: return TensorPrecision::exl3_3b;
      case QuantProfile::ud_exl3_2_5: return outer ? TensorPrecision::exl3_3b : TensorPrecision::exl3_2b;
      case QuantProfile::ud_exl3_2_0: return TensorPrecision::exl3_2b;
    }
  }
  if (tensor_name.ends_with(".mlp.moe_mlp.W_down")) {
    switch (profile) {
      case QuantProfile::int8_convrot: return TensorPrecision::int8_convrot;
      case QuantProfile::dynamic_nvfp4: return TensorPrecision::nvfp4;
      case QuantProfile::ud_exl3_3_0: return outer ? TensorPrecision::exl3_4b : TensorPrecision::exl3_3b;
      case QuantProfile::ud_exl3_2_5: return outer ? TensorPrecision::exl3_4b : TensorPrecision::exl3_3b;
      case QuantProfile::ud_exl3_2_0: return outer ? TensorPrecision::exl3_3b : TensorPrecision::exl3_2b;
    }
  }

  if (tensor_name.find(".attention.linear_") != std::string_view::npos ||
      tensor_name.find(".mlp.gate_up_proj") != std::string_view::npos ||
      tensor_name.find(".mlp.down_proj") != std::string_view::npos ||
      tensor_name.find(".mlp.split_linear") != std::string_view::npos ||
      tensor_name.find(".mlp.merge_linear") != std::string_view::npos ||
      tensor_name.find(".mlp.shared_") != std::string_view::npos ||
      tensor_name.find(".mlp.modality_") != std::string_view::npos) {
    return TensorPrecision::int8_convrot;
  }

  throw std::invalid_argument("magi2 quant_policy: unrecognized tensor name: " + std::string(tensor_name));
}

// dead-wiring-ok: calib
std::vector<std::string> canonical_856_tensor_names(const Config& cfg) {
  std::vector<std::string> names;
  names.reserve(856);
  names.push_back("pre_adapter.audio_embedder.bias");
  names.push_back("pre_adapter.audio_embedder.weight");
  names.push_back("pre_adapter.text_embedder.bias");
  names.push_back("pre_adapter.text_embedder.weight");
  names.push_back("pre_adapter.video_embedder.bias");
  names.push_back("pre_adapter.video_embedder.weight");
  names.push_back("post_adapter.final_linear_audio.weight");
  names.push_back("post_adapter.final_linear_video.weight");

  for (int l = 0; l < cfg.num_layers; ++l) {
    const std::string p = "block.layers." + std::to_string(l) + ".";
    names.push_back(p + "attention.k_norm.weight");
    names.push_back(p + "attention.linear_g.weight");
    names.push_back(p + "attention.linear_proj.weight");
    names.push_back(p + "attention.linear_qkv.weight");
    names.push_back(p + "attention.pre_norm.weight");
    names.push_back(p + "attention.q_norm.weight");
    names.push_back(p + "attention.sinks");
    names.push_back(p + "mhc_attn.bias");
    names.push_back(p + "mhc_attn.proj.weight");
    names.push_back(p + "mhc_mlp.bias");
    names.push_back(p + "mhc_mlp.proj.weight");
    names.push_back(p + "mlp.pre_norm.weight");
    if (cfg.is_moe_layer(l)) {
      names.push_back(p + "mlp.merge_linear.weight");
      names.push_back(p + "mlp.modality_down_proj.weight");
      names.push_back(p + "mlp.modality_gate_up_proj.weight");
      names.push_back(p + "mlp.moe_mlp.W_down");
      names.push_back(p + "mlp.moe_mlp.W_gate_up");
      names.push_back(p + "mlp.moe_mlp.router.expert_bias");
      names.push_back(p + "mlp.moe_mlp.router.weight");
      names.push_back(p + "mlp.shared_down_proj.weight");
      names.push_back(p + "mlp.shared_gate_up_proj.weight");
      names.push_back(p + "mlp.split_linear.weight");
    } else {
      names.push_back(p + "mlp.down_proj.weight");
      names.push_back(p + "mlp.gate_up_proj.weight");
    }
  }
  return names;
}

// dead-wiring-ok: calib
ProfileAudit audit_profile(std::span<const std::string> tensor_names, QuantProfile profile) {
  ProfileAudit out{};
  double weighted_bits = 0.0;
  double total_weight = 0.0;
  for (const std::string& name : tensor_names) {
    const TensorPrecision p = classify_tensor(name, profile);
    ++out.total_tensors;
    if (name.ends_with(".mlp.moe_mlp.W_gate_up")) {
      ++out.moe_w13;
      weighted_bits += 2.0 * bpw_of(p);
      total_weight += 2.0;
    } else if (name.ends_with(".mlp.moe_mlp.W_down")) {
      ++out.moe_w2;
      weighted_bits += 1.0 * bpw_of(p);
      total_weight += 1.0;
    } else if (p == TensorPrecision::bf16) {
      ++out.critical_bf16;
    } else {
      ++out.dense_int8_convrot;
    }
  }
  out.avg_moe_bpw = (total_weight > 0.0) ? (weighted_bits / total_weight) : 0.0;
  return out;
}

std::size_t estimate_hessian_bytes(const Config& cfg) noexcept {
  if (cfg.moe_experts <= 0) return 0;
  const std::size_t moe_layers = static_cast<std::size_t>(cfg.moe_last_layer - cfg.moe_first_layer + 1);
  const std::size_t heads = static_cast<std::size_t>(cfg.moe_heads);
  const std::size_t experts = static_cast<std::size_t>(cfg.moe_experts);
  const std::size_t d_head = static_cast<std::size_t>(cfg.moe_d_head());
  const std::size_t d_exp = static_cast<std::size_t>(cfg.expert_intermediate);
  const std::size_t gram_elems = (d_head * (d_head + 1)) / 2 + (d_exp * (d_exp + 1)) / 2;
  const std::size_t gram_bytes = moe_layers * heads * gram_elems * sizeof(float);
  const std::size_t diag_bytes = moe_layers * heads * experts * (d_head + d_exp) * sizeof(float);
  return gram_bytes + diag_bytes;
}

// dead-wiring-ok: calib
bool damp_and_cholesky_f64(std::span<double> h_row_major, int dim, double delta, double min_diag_floor) {
  if (dim <= 0 || h_row_major.size() != static_cast<std::size_t>(dim) * static_cast<std::size_t>(dim)) return false;
  if (!std::isfinite(delta) || delta < 0.0 || !std::isfinite(min_diag_floor) || min_diag_floor <= 0.0) return false;

  const auto n = static_cast<std::size_t>(dim);
  double diag_sum = 0.0;
  for (std::size_t i = 0; i < n * n; ++i) {
    if (!std::isfinite(h_row_major[i])) return false;
  }
  for (std::size_t i = 0; i < n; ++i) {
    diag_sum += std::max(0.0, h_row_major[i * n + i]);
  }
  const double mean_diag = diag_sum / static_cast<double>(n);
  const double damp = std::max(delta * mean_diag, min_diag_floor);
  for (std::size_t i = 0; i < n; ++i) {
    h_row_major[i * n + i] += damp;
  }

  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double sum = h_row_major[i * n + j];
      for (std::size_t k = 0; k < j; ++k) {
        sum -= h_row_major[i * n + k] * h_row_major[j * n + k];
      }
      if (i == j) {
        if (!std::isfinite(sum) || sum <= 0.0) return false;
        h_row_major[i * n + j] = std::sqrt(sum);
      } else {
        const double diag = h_row_major[j * n + j];
        if (!std::isfinite(diag) || diag <= 0.0) return false;
        const double val = sum / diag;
        if (!std::isfinite(val)) return false;
        h_row_major[i * n + j] = val;
      }
    }
    for (std::size_t j = i + 1; j < n; ++j) {
      h_row_major[i * n + j] = 0.0;
    }
  }
  return true;
}

// dead-wiring-ok: calib
void write_sharded_checkpoint_atomic(const fs::path& out_dir, std::span<const ShardWriteSpec> shards,
                                     std::string_view profile_tag, int fail_after_shard) {
  if (shards.empty()) {
    throw std::invalid_argument("magi2 commit: shards list is empty");
  }
  fs::create_directories(out_dir);

  std::vector<fs::path> staged_tmps;
  staged_tmps.reserve(shards.size());
  nlohmann::ordered_json weight_map = nlohmann::ordered_json::object();
  std::uint64_t total_bytes = 0;

  auto cleanup = [&]() noexcept {
    std::error_code ec;
    for (const fs::path& p : staged_tmps) fs::remove(p, ec);
  };

  try {
    for (std::size_t i = 0; i < shards.size(); ++i) {
      const ShardWriteSpec& sh = shards[i];
      if (sh.filename.empty() || sh.filename.find("..") != std::string::npos ||
          sh.filename.find('/') != std::string::npos || sh.filename.find('\\') != std::string::npos) {
        throw std::invalid_argument("magi2 commit: invalid shard filename: " + sh.filename);
      }
      if (fail_after_shard >= 0 && static_cast<int>(i) >= fail_after_shard) {
        throw std::runtime_error("magi2 commit: simulated shard write failure at shard " + std::to_string(i));
      }
      const fs::path tmp_path = out_dir / parse::path_from_utf8(sh.filename + ".tmp");
      staged_tmps.push_back(tmp_path);
      write_safetensors(tmp_path, sh.tensors);
      for (const auto& [name, view] : sh.tensors) {
        weight_map[name] = sh.filename;
        total_bytes += static_cast<std::uint64_t>(view.bytes);
      }
    }

    for (std::size_t i = 0; i < shards.size(); ++i) {
      const fs::path dst = out_dir / parse::path_from_utf8(shards[i].filename);
      os::atomic_replace(staged_tmps[i], dst);
    }
    staged_tmps.clear();

    nlohmann::ordered_json idx = {
        {"metadata", {{"total_size", total_bytes}, {"quantize_profile", std::string(profile_tag)}}},
        {"weight_map", std::move(weight_map)},
    };
    const fs::path idx_path = out_dir / "model.safetensors.index.json";
    write_bytes_atomic(idx_path, idx.dump(2) + "\n");
  } catch (...) {
    cleanup();
    throw;
  }
}

}  // namespace tela::models::magi2
