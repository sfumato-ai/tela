#include "core/check.h"
#include "core/math.h"
#include "lora/lora.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace h3::lora {
namespace {

constexpr std::size_t alignment = 256;
struct SuffixPair { std::string_view down, up; };
constexpr SuffixPair suffix_pairs[] = {{".lora_A.weight", ".lora_B.weight"}, {".lora_down.weight", ".lora_up.weight"}};
constexpr std::string_view alpha_suffix = ".alpha", model_prefix = "model.", dm_prefix = "diffusion_model.",
                           transformer_prefix = "transformer.", kohya_prefix = "lora_unet_";

std::string shape_text(const TensorView& v) {
  std::string s = "[";
  for (std::size_t i = 0; i < v.shape.size(); ++i) s += (i ? ", " : "") + std::to_string(v.shape[i]);
  return s + "]";
}

float read_alpha(const Safetensors& map, std::string_view name) {
  float value = 0.f;
  read_into(map, name, &value, 1);
  return value;
}

std::optional<float> metadata_alpha(const Safetensors& map, const std::filesystem::path& path) {
  const auto it = map.metadata().find("lora_alpha");
  if (it == map.metadata().end() || it->second.empty()) return std::nullopt;
  try {
    std::size_t end = 0;
    const float v = std::stof(it->second, &end);
    if (end != it->second.size()) throw std::invalid_argument("trailing characters");
    return v;
  } catch (const std::exception&) {
    throw std::runtime_error(path.string() + ": invalid __metadata__.lora_alpha '" + it->second + "'");
  }
}

bool is_factor_dtype(Dtype d) { return d == Dtype::bf16 || d == Dtype::f16 || d == Dtype::f32; }

std::string_view strip_known_prefixes(std::string_view sv) {
  if (sv.starts_with(model_prefix)) sv.remove_prefix(model_prefix.size());
  if (sv.starts_with(dm_prefix)) sv.remove_prefix(dm_prefix.size());
  if (sv.starts_with(transformer_prefix)) sv.remove_prefix(transformer_prefix.size());
  return sv;
}

struct DiffusersKey {
  std::string stem;
  bool swap_up_halves = false;
};

std::optional<DiffusersKey> diffusers_key(std::string_view key) {
  const std::string_view bare = key.starts_with(dm_prefix) ? key.substr(dm_prefix.size()) : key;
  if (bare == "condition_proj") return DiffusersKey{"context_embedder", false};

  std::string_view prefix_out;
  std::string_view rest;
  if (bare.starts_with("blocks.")) {
    prefix_out = "transformer_blocks.";
    rest = bare.substr(std::string_view("blocks.").size());
  } else if (bare.starts_with("token_refiner.blocks.")) {
    prefix_out = "token_refiner.refiner_blocks.";
    rest = bare.substr(std::string_view("token_refiner.blocks.").size());
  } else {
    return std::nullopt;
  }

  const std::size_t dot = rest.find('.');
  if (dot == std::string_view::npos) return std::nullopt;
  const std::string_view idx = rest.substr(0, dot);
  const std::string_view tail = rest.substr(dot);
  std::string_view mapped;
  bool swap = false;
  if (tail == ".attn.qkv_proj") mapped = ".attn.to_qkv";
  else if (tail == ".attn.out_proj") mapped = ".attn.to_out.0";
  else if (tail == ".mlp.fc1") { mapped = ".ff.net.0.proj"; swap = true; }
  else if (tail == ".mlp.fc2") mapped = ".ff.net.2";
  else return std::nullopt;

  std::string out;
  out.reserve(prefix_out.size() + idx.size() + mapped.size());
  out.append(prefix_out).append(idx).append(mapped);
  return DiffusersKey{std::move(out), swap};
}

bool is_adapter_overlay_tensor(std::string_view name, const std::unordered_map<std::string, const Linear*>& by_key) {
  if (name.starts_with("dwd_")) return true;
  const std::string_view bare = strip_known_prefixes(name);
  if (bare == "adaln_t_table" || bare == "rope.inv_freq" || bare == "condition_proj.bias" ||
      bare == "token_refiner.final_norm.weight" || bare == "time_embedder.table" ||
      bare == "context_embedder.bias" || bare.starts_with("final_layer.") ||
      bare.starts_with("video_patch_proj.") || bare.starts_with("audio_patch_proj.") ||
      bare.starts_with("norm_out.") || bare.starts_with("proj_out.") || bare.starts_with("audio_proj_out.") ||
      bare.starts_with("proj_in.") || bare.starts_with("audio_proj_in."))
    return true;
  if ((bare.starts_with("blocks.") || bare.starts_with("token_refiner.blocks.")) &&
      (bare.ends_with(".norm1.weight") || bare.ends_with(".norm2.weight") ||
       bare.ends_with(".attn.q_norm.weight") || bare.ends_with(".attn.k_norm.weight") ||
       (bare.starts_with("blocks.") && bare.find(".adaln_proj.") != std::string_view::npos)))
    return true;
  if ((bare.starts_with("transformer_blocks.") || bare.starts_with("token_refiner.refiner_blocks.")) &&
      (bare.ends_with(".norm1.weight") || bare.ends_with(".norm2.weight") ||
       bare.ends_with(".attn.norm_q.weight") || bare.ends_with(".attn.norm_k.weight") ||
       (bare.starts_with("transformer_blocks.") && bare.find(".adaln_proj.") != std::string_view::npos)))
    return true;
  for (std::string_view sfx : {".weight", ".weight_scale", ".comfy_quant"}) {
    if (!bare.ends_with(sfx)) continue;
    const std::string stem(bare.substr(0, bare.size() - sfx.size()));
    if (by_key.contains(stem) || by_key.contains(std::string(dm_prefix) + stem)) return true;
  }
  return false;
}

std::string kohya_key(std::string_view key) {
  const std::string_view bare = key.starts_with(dm_prefix) ? key.substr(dm_prefix.size()) : key;
  std::string out(kohya_prefix);
  out.reserve(out.size() + bare.size());
  for (char c : bare) out.push_back(c == '.' ? '_' : c);
  return out;
}

struct FileKey {
  std::string stem;
  SuffixPair suffixes;
  bool swap_up_halves = false;
};

std::optional<FileKey> find_file_key(const Safetensors& map, std::string_view key) {
  const std::string_view bare = key.starts_with(dm_prefix) ? key.substr(dm_prefix.size()) : key;
  const std::string direct[4] = {
      std::string(key), std::string(model_prefix) + std::string(key), std::string(bare), kohya_key(key)};
  for (const std::string& stem : direct)
    for (const SuffixPair& pair : suffix_pairs)
      if (map.has(stem + std::string(pair.down))) return FileKey{stem, pair, false};
  if (const auto dk = diffusers_key(key)) {
    const std::string diff[4] = {
        dk->stem, std::string(transformer_prefix) + dk->stem,
        std::string(dm_prefix) + dk->stem, std::string(model_prefix) + std::string(dm_prefix) + dk->stem};
    for (const std::string& stem : diff)
      for (const SuffixPair& pair : suffix_pairs)
        if (map.has(stem + std::string(pair.down))) return FileKey{stem, pair, dk->swap_up_halves};
  }
  return std::nullopt;
}

bool has_any_down(const Safetensors& map, std::string_view raw_key) {
  for (const SuffixPair& pair : suffix_pairs)
    if (map.has(std::string(raw_key) + std::string(pair.down))) return true;
  return false;
}

int padded_rank(Apply apply, int rank) {
  return (apply == Apply::branch && rank > 1) ? int(round_up(std::size_t(rank), std::size_t(8))) : rank;
}

std::size_t bf16_bytes(std::int64_t rows, std::int64_t cols) {
  return std::size_t(rows) * static_cast<std::size_t>(cols) * sizeof(__nv_bfloat16);
}

void check_factors(const File& file, const Safetensors& map, const Linear& linear, std::string_view file_key,
                   const SuffixPair& pair) {
  const std::string where = file.path.string() + ": key '" + std::string(file_key) + "': ";
  const std::string need = "the linear is " + std::to_string(linear.rows) + " x " + std::to_string(linear.cols);
  const std::string up_name = std::string(file_key) + std::string(pair.up);
  if (!map.has(up_name)) throw std::runtime_error(where + std::string(pair.down) + " has no " + std::string(pair.up));
  const TensorView &a = map.at(std::string(file_key) + std::string(pair.down)), &b = map.at(up_name);
  if (!is_factor_dtype(a.dtype) || !is_factor_dtype(b.dtype))
    throw std::runtime_error(where + "the factors are not BF16, F16 or F32");
  if (a.shape.size() != 2 || a.shape[0] < 1 || a.shape[1] != linear.cols)
    throw std::runtime_error(where + "lora_A is " + shape_text(a) + ", " + need + ", so it needs [rank, " +
                             std::to_string(linear.cols) + "]");
  if (b.shape.size() != 2 || b.shape[0] != linear.rows || b.shape[1] != a.shape[0])
    throw std::runtime_error(where + "lora_B is " + shape_text(b) + ", " + need + " and lora_A is " + shape_text(a) +
                             ", so it needs [" + std::to_string(linear.rows) + ", " + std::to_string(a.shape[0]) + "]");
}

std::vector<__nv_bfloat16> read_factor_host(const Safetensors& map, const std::string& name, const TensorView& view,
                                            std::int64_t dst_rows, std::int64_t dst_cols, bool swap_row_halves) {
  const std::size_t sr = std::size_t(view.shape[0]), sc = std::size_t(view.shape[1]);
  const std::size_t dst_n = std::size_t(dst_rows) * std::size_t(dst_cols);
  std::vector<__nv_bfloat16> conv(dst_n, __float2bfloat16_rn(0.f));
  if (sc == std::size_t(dst_cols)) {
    read_into(map, name, conv.data(), sr * sc);
  } else {
    std::vector<__nv_bfloat16> raw(sr * sc);
    read_into(map, name, raw.data(), raw.size());
    for (std::size_t r = 0; r < sr; ++r)
      std::copy_n(raw.data() + r * sc, sc, conv.data() + r * std::size_t(dst_cols));
  }
  if (swap_row_halves) {
    if ((sr & 1u) != 0) throw std::runtime_error("lora: swap_row_halves requires even row count for " + name);
    const std::ptrdiff_t half = static_cast<std::ptrdiff_t>((sr / 2) * std::size_t(dst_cols));
    const std::ptrdiff_t total = static_cast<std::ptrdiff_t>(sr * std::size_t(dst_cols));
    std::rotate(conv.begin(), conv.begin() + half, conv.begin() + total);
  }
  return conv;
}

template <class Fn>
void for_each_factor(const Stack& stack, Apply apply, std::string_view key, Fn&& fn) {
  for (std::size_t i = 0; i < stack.files.size(); ++i) {
    const Safetensors& map = stack.maps[i];
    if (stack.files[i].apply != apply) continue;
    const auto fkey = find_file_key(map, key);
    if (!fkey) continue;
    const std::string a_name = fkey->stem + std::string(fkey->suffixes.down),
                      b_name = fkey->stem + std::string(fkey->suffixes.up),
                      alpha_name = fkey->stem + std::string(alpha_suffix);
    const TensorView &a = map.at(a_name), &b = map.at(b_name);
    const int rank = int(a.shape[0]), pad_r = padded_rank(apply, rank);
    double alpha = double(rank);
    if (map.has(alpha_name)) alpha = read_alpha(map, alpha_name);
    else if (const auto meta = metadata_alpha(map, stack.files[i].path)) alpha = *meta;
    const float scale = float(double(stack.files[i].strength) * (alpha / double(rank)));
    fn(map, *fkey, a_name, a, b_name, b, pad_r, scale);
  }
}

}

Stack open(std::span<const File> files, std::span<const Linear> linears) {
  std::unordered_map<std::string, const Linear*> by_key;
  for (const Linear& linear : linears) {
    by_key.emplace(linear.key, &linear);
    by_key.emplace(kohya_key(linear.key), &linear);
    if (const auto dk = diffusers_key(linear.key)) by_key.emplace(dk->stem, &linear);
  }
  Stack stack{.files = {files.begin(), files.end()}};
  for (const File& file : files) {
    const Safetensors& map = stack.maps.emplace_back(file.path);
    (void)metadata_alpha(map, file.path);
    for (const std::string& name : map.names()) {
      const std::string_view sv(name);
      enum class Kind { none, down, up, alpha } kind = Kind::none;
      std::string_view suffix;
      SuffixPair pair{};
      for (const SuffixPair& sp : suffix_pairs) {
        if (sv.ends_with(sp.down)) { kind = Kind::down; suffix = sp.down; pair = sp; break; }
        if (sv.ends_with(sp.up)) { kind = Kind::up; suffix = sp.up; pair = sp; break; }
      }
      if (kind == Kind::none && sv.ends_with(alpha_suffix)) { kind = Kind::alpha; suffix = alpha_suffix; }
      if (kind == Kind::none) {
        if (is_adapter_overlay_tensor(sv, by_key)) continue;
        throw std::runtime_error(file.path.string() + ": tensor '" + name +
                                 "' is not <key>.lora_A/.lora_B.weight, <key>.lora_down/.lora_up.weight or <key>.alpha");
      }
      const std::string_view raw_key = sv.substr(0, sv.size() - suffix.size());
      std::string_view canonical = raw_key;
      if (canonical.starts_with(model_prefix)) canonical.remove_prefix(model_prefix.size());
      if (canonical.starts_with(transformer_prefix)) canonical.remove_prefix(transformer_prefix.size());
      auto linear = by_key.find(std::string(canonical));
      if (linear == by_key.end() && canonical.starts_with(dm_prefix))
        linear = by_key.find(std::string(canonical.substr(dm_prefix.size())));
      if (linear == by_key.end() && !canonical.starts_with(dm_prefix) && !canonical.starts_with(kohya_prefix))
        linear = by_key.find(std::string(dm_prefix) + std::string(canonical));
      if (linear == by_key.end())
        throw std::runtime_error(file.path.string() + ": tensor '" + name + "' (key '" + std::string(raw_key) +
                                 "') names no linear of the model");
      if (kind == Kind::down) {
        check_factors(file, map, *linear->second, raw_key, pair);
      } else if (kind == Kind::up) {
        if (!map.has(std::string(raw_key) + std::string(pair.down)))
          throw std::runtime_error(file.path.string() + ": key '" + std::string(raw_key) + "': '" + name +
                                   "' has no " + std::string(pair.down));
      } else {
        if (!has_any_down(map, raw_key))
          throw std::runtime_error(file.path.string() + ": key '" + std::string(raw_key) + "': '" + name +
                                   "' has no lora_A or lora_down");
        read_alpha(map, name);
      }
    }
  }
  return stack;
}

std::size_t factor_bytes(const Stack& stack, Apply apply, std::string_view key) {
  std::size_t bytes = 0;
  for_each_factor(stack, apply, key,
                  [&](const Safetensors&, const FileKey&, const std::string&, const TensorView& a, const std::string&,
                      const TensorView& b, int pad_r, float) {
                    bytes += round_up(bf16_bytes(pad_r, a.shape[1]), alignment) +
                             round_up(bf16_bytes(b.shape[0], pad_r), alignment);
                  });
  return bytes;
}

std::vector<HostFactors> read_host(const Stack& stack, Apply apply, std::string_view key) {
  std::vector<HostFactors> out;
  for_each_factor(stack, apply, key,
                  [&](const Safetensors& map, const FileKey& fkey, const std::string& a_name, const TensorView& a,
                      const std::string& b_name, const TensorView& b, int pad_r, float scale) {
                    out.push_back({.a = read_factor_host(map, a_name, a, pad_r, a.shape[1], false),
                                   .b = read_factor_host(map, b_name, b, b.shape[0], pad_r, fkey.swap_up_halves),
                                   .rank = pad_r,
                                   .out_rows = int(b.shape[0]),
                                   .scale = scale});
                  });
  return out;
}

std::vector<Factors> read_factors(const Stack& stack, Apply apply, std::string_view key, void* memory,
                                  cudaStream_t stream) {
  std::vector<Factors> factors;
  auto* at = static_cast<std::byte*>(memory);
  auto upload = [&](const Safetensors& map, const std::string& name, const TensorView& view,
                    std::int64_t dst_rows, std::int64_t dst_cols, bool swap_row_halves) {
    const std::size_t sr = std::size_t(view.shape[0]), sc = std::size_t(view.shape[1]);
    const std::size_t dst_n = std::size_t(dst_rows) * std::size_t(dst_cols), dev_bytes = dst_n * sizeof(__nv_bfloat16);
    if (view.dtype == Dtype::bf16 && !swap_row_halves && sr == std::size_t(dst_rows) && sc == std::size_t(dst_cols)) {
      CUDA_CHECK(cudaMemcpyAsync(at, view.data, dev_bytes, cudaMemcpyHostToDevice, stream));
    } else {
      const std::vector<__nv_bfloat16> conv = read_factor_host(map, name, view, dst_rows, dst_cols, swap_row_halves);
      CUDA_CHECK(cudaMemcpyAsync(at, conv.data(), dev_bytes, cudaMemcpyHostToDevice, stream));
    }
    const auto* dev = reinterpret_cast<const __nv_bfloat16*>(at);
    at += round_up(dev_bytes, alignment);
    return dev;
  };
  for_each_factor(stack, apply, key,
                  [&](const Safetensors& map, const FileKey& fkey, const std::string& a_name, const TensorView& a,
                      const std::string& b_name, const TensorView& b, int pad_r, float scale) {
                    factors.push_back({.a = upload(map, a_name, a, pad_r, a.shape[1], false),
                                       .b = upload(map, b_name, b, b.shape[0], pad_r, fkey.swap_up_halves),
                                       .rank = pad_r,
                                       .out_rows = int(b.shape[0]),
                                       .scale = scale});
                  });
  return factors;
}

}
