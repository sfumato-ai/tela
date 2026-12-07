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
struct SuffixPair {
  std::string_view down, up;
};
constexpr SuffixPair suffix_pairs[] = {{".lora_A.weight", ".lora_B.weight"}, {".lora_down.weight", ".lora_up.weight"}};
constexpr std::string_view alpha_suffix = ".alpha", dm_prefix = "diffusion_model.", kohya_prefix = "lora_unet_";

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

std::string kohya_key(std::string_view key) {
  const std::string_view bare = key.starts_with(dm_prefix) ? key.substr(dm_prefix.size()) : key;
  std::string out(kohya_prefix);
  out.reserve(out.size() + bare.size());
  for (char c : bare) out.push_back(c == '.' ? '_' : c);
  return out;
}

bool is_overlay_tensor(std::string_view name, const KeyPolicy& policy,
                       const std::unordered_map<std::string, const Linear*>& by_key) {
  if (policy.is_overlay && policy.is_overlay(name)) return true;
  const std::string_view bare = strip_prefixes(name);
  for (std::string_view sfx : {".weight", ".weight_scale", ".comfy_quant"}) {
    if (!bare.ends_with(sfx)) continue;
    const std::string stem(bare.substr(0, bare.size() - sfx.size()));
    if (by_key.contains(stem) || by_key.contains(std::string(dm_prefix) + stem)) return true;
  }
  return false;
}

bool has_any_down(const Safetensors& map, std::string_view raw_key) {
  for (const SuffixPair& pair : suffix_pairs)
    if (map.has(std::string(raw_key) + std::string(pair.down))) return true;
  return false;
}

int padded_rank(Apply apply, int rank) {
  return (apply == Apply::branch && rank > 1) ? int(round_up(std::size_t(rank), std::size_t(8))) : rank;
}

std::vector<__nv_bfloat16> read_factor_host(const Safetensors& map, const std::string& name, const TensorView& view,
                                            std::int64_t dst_rows, std::int64_t dst_cols, bool swap_row_halves);

struct BranchItem {
  const Safetensors* map = nullptr;
  const StackEntry* entry = nullptr;
  std::string a_name, b_name;
  const TensorView* a = nullptr;
  const TensorView* b = nullptr;
  int raw_rank = 0;
  float scale = 0.f;
};

struct BranchGroup {
  int row_offset = 0;
  int out_rows = 0;
  int in_cols = 0;
  int pad_rank = 0;
  std::vector<BranchItem> items;
};

std::vector<BranchGroup> collect_branch_groups(const Stack& stack, std::string_view key) {
  std::vector<BranchGroup> groups;
  auto it = stack.by_target.find(std::string(key));
  if (it == stack.by_target.end() && !key.starts_with(dm_prefix))
    it = stack.by_target.find(std::string(dm_prefix) + std::string(key));
  if (it == stack.by_target.end()) return groups;
  for (const StackEntry& entry : it->second) {
    if (stack.files[entry.file_idx].apply != Apply::branch) continue;
    const Safetensors& map = stack.maps[entry.file_idx];
    const std::string a_name = entry.stem + std::string(entry.down_suffix);
    const std::string b_name = entry.stem + std::string(entry.up_suffix);
    const std::string alpha_name = entry.stem + std::string(alpha_suffix);
    const TensorView &a = map.at(a_name), &b = map.at(b_name);
    const int rank = int(a.shape[0]);
    double alpha = double(rank);
    if (map.has(alpha_name)) alpha = read_alpha(map, alpha_name);
    else if (const auto meta = metadata_alpha(map, stack.files[entry.file_idx].path)) alpha = *meta;
    const float scale = float(double(stack.files[entry.file_idx].strength) * (alpha / double(rank)));
    if (scale == 0.f) continue;
    const int out_rows = int(b.shape[0]), in_cols = int(a.shape[1]);
    BranchGroup* grp = nullptr;
    for (BranchGroup& g : groups) {
      if (g.row_offset == entry.row_offset && g.out_rows == out_rows) { grp = &g; break; }
    }
    if (!grp) grp = &groups.emplace_back(BranchGroup{entry.row_offset, out_rows, in_cols, 0, {}});
    grp->items.push_back({&map, &entry, a_name, b_name, &a, &b, rank, scale});
  }
  for (BranchGroup& g : groups) {
    int total_r = 0;
    for (const BranchItem& item : g.items) total_r += item.raw_rank;
    g.pad_rank = (g.items.size() > 1 || total_r > 1) ? int(round_up(std::size_t(total_r), std::size_t(8))) : total_r;
  }
  return groups;
}

void build_group_host(const BranchGroup& g, std::vector<__nv_bfloat16>& a_out, std::vector<__nv_bfloat16>& b_out,
                      float& scale_out) {
  a_out.assign(std::size_t(g.pad_rank) * std::size_t(g.in_cols), __float2bfloat16_rn(0.f));
  b_out.assign(std::size_t(g.out_rows) * std::size_t(g.pad_rank), __float2bfloat16_rn(0.f));
  if (g.items.size() == 1) {
    const BranchItem& it = g.items[0];
    a_out = read_factor_host(*it.map, it.a_name, *it.a, g.pad_rank, g.in_cols, false);
    b_out = read_factor_host(*it.map, it.b_name, *it.b, g.out_rows, g.pad_rank, it.entry->swap_up_halves);
    scale_out = it.scale;
    return;
  }
  scale_out = 1.f;
  int r_off = 0;
  for (const BranchItem& it : g.items) {
    const auto a_part = read_factor_host(*it.map, it.a_name, *it.a, it.raw_rank, g.in_cols, false);
    std::copy_n(a_part.data(), a_part.size(), a_out.data() + std::size_t(r_off) * std::size_t(g.in_cols));
    const auto b_part = read_factor_host(*it.map, it.b_name, *it.b, g.out_rows, it.raw_rank, it.entry->swap_up_halves);
    for (int row = 0; row < g.out_rows; ++row) {
      const __nv_bfloat16* src = b_part.data() + std::size_t(row) * std::size_t(it.raw_rank);
      __nv_bfloat16* dst = b_out.data() + std::size_t(row) * std::size_t(g.pad_rank) + r_off;
      for (int k = 0; k < it.raw_rank; ++k) dst[k] = __float2bfloat16_rn(__bfloat162float(src[k]) * it.scale);
    }
    r_off += it.raw_rank;
  }
}

std::size_t bf16_bytes(std::int64_t rows, std::int64_t cols) {
  return std::size_t(rows) * static_cast<std::size_t>(cols) * sizeof(__nv_bfloat16);
}

void check_factors(const File& file, const Safetensors& map, const Linear& linear, std::string_view file_key,
                   const SuffixPair& pair, int row_offset, bool from_alias) {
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
  if (!from_alias) {
    if (b.shape.size() != 2 || b.shape[0] != linear.rows || b.shape[1] != a.shape[0])
      throw std::runtime_error(where + "lora_B is " + shape_text(b) + ", " + need + " and lora_A is " + shape_text(a) +
                               ", so it needs [" + std::to_string(linear.rows) + ", " + std::to_string(a.shape[0]) +
                               "]");
  } else {
    if (b.shape.size() != 2 || b.shape[1] != a.shape[0])
      throw std::runtime_error(where + "lora_B is " + shape_text(b) + ", " + need + " and lora_A is " + shape_text(a) +
                               ", so it needs [rows, " + std::to_string(a.shape[0]) + "]");
    if (row_offset < 0 || b.shape[0] < 1 || std::int64_t(row_offset) + b.shape[0] > linear.rows)
      throw std::runtime_error(where + "sliced lora_B " + shape_text(b) + " at row_offset " +
                               std::to_string(row_offset) + " exceeds " + need);
  }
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
  auto it = stack.by_target.find(std::string(key));
  if (it == stack.by_target.end() && !key.starts_with(dm_prefix))
    it = stack.by_target.find(std::string(dm_prefix) + std::string(key));
  if (it == stack.by_target.end()) return;
  for (const StackEntry& entry : it->second) {
    if (stack.files[entry.file_idx].apply != apply) continue;
    const Safetensors& map = stack.maps[entry.file_idx];
    const std::string a_name = entry.stem + std::string(entry.down_suffix);
    const std::string b_name = entry.stem + std::string(entry.up_suffix);
    const std::string alpha_name = entry.stem + std::string(alpha_suffix);
    const TensorView &a = map.at(a_name), &b = map.at(b_name);
    const int rank = int(a.shape[0]), pad_r = padded_rank(apply, rank);
    double alpha = double(rank);
    if (map.has(alpha_name)) alpha = read_alpha(map, alpha_name);
    else if (const auto meta = metadata_alpha(map, stack.files[entry.file_idx].path)) alpha = *meta;
    const float scale = float(double(stack.files[entry.file_idx].strength) * (alpha / double(rank)));
    fn(map, entry, a_name, a, b_name, b, pad_r, scale);
  }
}

const Linear* find_linear(const std::unordered_map<std::string, const Linear*>& by_key, std::string_view key) {
  if (const auto it = by_key.find(std::string(key)); it != by_key.end()) return it->second;
  if (!key.starts_with(kohya_prefix) && !key.starts_with(dm_prefix)) {
    if (const auto it = by_key.find(std::string(dm_prefix) + std::string(key)); it != by_key.end()) return it->second;
  }
  return nullptr;
}

enum class TensorKind : std::uint8_t { none, down, up, alpha };

struct ClassifiedTensor {
  TensorKind kind = TensorKind::none;
  std::string_view suffix;
  SuffixPair pair{};
};

ClassifiedTensor classify_tensor_suffix(std::string_view sv) noexcept {
  for (const SuffixPair& sp : suffix_pairs) {
    if (sv.ends_with(sp.down)) return {TensorKind::down, sp.down, sp};
    if (sv.ends_with(sp.up)) return {TensorKind::up, sp.up, sp};
  }
  if (sv.ends_with(alpha_suffix)) return {TensorKind::alpha, alpha_suffix, {}};
  return {};
}

}

Stack open(std::span<const File> files, std::span<const Linear> linears, KeyPolicy policy) {
  std::unordered_map<std::string, const Linear*> by_key;
  by_key.reserve(linears.size() * 3);
  for (const Linear& linear : linears) {
    by_key.emplace(linear.key, &linear);
    if (linear.key.starts_with(dm_prefix)) by_key.emplace(linear.key.substr(dm_prefix.size()), &linear);
    by_key.emplace(kohya_key(linear.key), &linear);
  }
  Stack stack;
  stack.files.assign(files.begin(), files.end());
  stack.maps.reserve(files.size());
  for (std::size_t file_idx = 0; file_idx < files.size(); ++file_idx) {
    const File& file = files[file_idx];
    const Safetensors& map = stack.maps.emplace_back(file.path);
    (void)metadata_alpha(map, file.path);
    for (const std::string& name : map.names()) {
      const std::string_view sv(name);
      const ClassifiedTensor ct = classify_tensor_suffix(sv);
      if (ct.kind == TensorKind::none) {
        if (is_overlay_tensor(sv, policy, by_key)) continue;
        throw std::runtime_error(file.path.string() + ": tensor '" + name +
                                 "' is not <key>.lora_A/.lora_B.weight, <key>.lora_down/.lora_up.weight or <key>.alpha");
      }
      const std::string_view raw_key = sv.substr(0, sv.size() - ct.suffix.size());
      const std::string_view canonical = strip_prefixes(raw_key);
      const Linear* target = find_linear(by_key, canonical);
      int row_offset = 0;
      bool swap_up_halves = false, from_alias = false;
      if (!target && policy.alias) {
        std::optional<Alias> alias = policy.alias(canonical);
        if (!alias && canonical != raw_key) alias = policy.alias(raw_key);
        if (alias) {
          target = find_linear(by_key, alias->target_key);
          row_offset = alias->row_offset, swap_up_halves = alias->swap_up_halves, from_alias = true;
        }
      }
      if (!target)
        throw std::runtime_error(file.path.string() + ": tensor '" + name + "' (key '" + std::string(raw_key) +
                                 "') names no linear of the model");
      if (ct.kind == TensorKind::down) {
        check_factors(file, map, *target, raw_key, ct.pair, row_offset, from_alias);
        stack.by_target[target->key].push_back(
            {file_idx, std::string(raw_key), ct.pair.down, ct.pair.up, row_offset, swap_up_halves});
      } else if (ct.kind == TensorKind::up) {
        if (!map.has(std::string(raw_key) + std::string(ct.pair.down)))
          throw std::runtime_error(file.path.string() + ": key '" + std::string(raw_key) + "': '" + name +
                                   "' has no " + std::string(ct.pair.down));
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
  if (apply == Apply::branch) {
    for (const BranchGroup& g : collect_branch_groups(stack, key)) {
      bytes += round_up(bf16_bytes(g.pad_rank, g.in_cols), alignment) +
               round_up(bf16_bytes(g.out_rows, g.pad_rank), alignment);
    }
    return bytes;
  }
  for_each_factor(stack, apply, key,
                  [&](const Safetensors&, const StackEntry&, const std::string&, const TensorView& a,
                      const std::string&, const TensorView& b, int pad_r, float) {
                    bytes += round_up(bf16_bytes(pad_r, a.shape[1]), alignment) +
                             round_up(bf16_bytes(b.shape[0], pad_r), alignment);
                  });
  return bytes;
}

std::vector<HostFactors> read_host(const Stack& stack, Apply apply, std::string_view key) {
  std::vector<HostFactors> out;
  if (apply == Apply::branch) {
    for (const BranchGroup& g : collect_branch_groups(stack, key)) {
      HostFactors hf{};
      build_group_host(g, hf.a, hf.b, hf.scale);
      hf.rank = g.pad_rank;
      hf.out_rows = g.out_rows;
      hf.row_offset = g.row_offset;
      out.push_back(std::move(hf));
    }
    return out;
  }
  for_each_factor(stack, apply, key,
                  [&](const Safetensors& map, const StackEntry& entry, const std::string& a_name, const TensorView& a,
                      const std::string& b_name, const TensorView& b, int pad_r, float scale) {
                    out.push_back({.a = read_factor_host(map, a_name, a, pad_r, a.shape[1], false),
                                   .b = read_factor_host(map, b_name, b, b.shape[0], pad_r, entry.swap_up_halves),
                                   .rank = pad_r,
                                   .out_rows = int(b.shape[0]),
                                   .scale = scale,
                                   .row_offset = entry.row_offset});
                  });
  return out;
}

std::vector<Factors> read_factors(const Stack& stack, Apply apply, std::string_view key, void* memory,
                                  cudaStream_t stream, PinnedUploader* uploader) {
  std::vector<Factors> factors;
  std::vector<DevCopy> batch;
  std::vector<std::vector<__nv_bfloat16>> conv_bufs;
  auto* at = static_cast<std::byte*>(memory);
  auto upload_vec = [&](std::vector<__nv_bfloat16> vec) {
    const std::size_t dev_bytes = vec.size() * sizeof(__nv_bfloat16);
    if (uploader) {
      conv_bufs.push_back(std::move(vec));
      const auto& stored = conv_bufs.back();
      batch.push_back({at, ByteSource{reinterpret_cast<const std::byte*>(stored.data()), dev_bytes, nullptr, 0}});
    } else {
      CUDA_CHECK(cudaMemcpyAsync(at, vec.data(), dev_bytes, cudaMemcpyHostToDevice, stream));
    }
    const auto* dev = reinterpret_cast<const __nv_bfloat16*>(at);
    at += round_up(dev_bytes, alignment);
    return dev;
  };
  auto upload = [&](const Safetensors& map, const std::string& name, const TensorView& view,
                    std::int64_t dst_rows, std::int64_t dst_cols, bool swap_row_halves) {
    const std::size_t sr = std::size_t(view.shape[0]), sc = std::size_t(view.shape[1]);
    const std::size_t dst_n = std::size_t(dst_rows) * std::size_t(dst_cols), dev_bytes = dst_n * sizeof(__nv_bfloat16);
    if (view.dtype == Dtype::bf16 && !swap_row_halves && sr == std::size_t(dst_rows) && sc == std::size_t(dst_cols)) {
      if (uploader) batch.push_back({at, map.slice(view)});
      else CUDA_CHECK(cudaMemcpyAsync(at, view.data, dev_bytes, cudaMemcpyHostToDevice, stream));
      const auto* dev = reinterpret_cast<const __nv_bfloat16*>(at);
      at += round_up(dev_bytes, alignment);
      return dev;
    }
    return upload_vec(read_factor_host(map, name, view, dst_rows, dst_cols, swap_row_halves));
  };
  if (apply == Apply::branch) {
    for (const BranchGroup& g : collect_branch_groups(stack, key)) {
      if (g.items.size() == 1) {
        const BranchItem& it = g.items[0];
        factors.push_back({.a = upload(*it.map, it.a_name, *it.a, g.pad_rank, g.in_cols, false),
                           .b = upload(*it.map, it.b_name, *it.b, g.out_rows, g.pad_rank, it.entry->swap_up_halves),
                           .rank = g.pad_rank,
                           .out_rows = g.out_rows,
                           .scale = it.scale,
                           .row_offset = g.row_offset});
      } else {
        std::vector<__nv_bfloat16> a_buf, b_buf;
        float scale = 1.f;
        build_group_host(g, a_buf, b_buf, scale);
        factors.push_back({.a = upload_vec(std::move(a_buf)),
                           .b = upload_vec(std::move(b_buf)),
                           .rank = g.pad_rank,
                           .out_rows = g.out_rows,
                           .scale = scale,
                           .row_offset = g.row_offset});
      }
    }
    if (uploader && !batch.empty()) uploader->upload_batch(batch, stream);
    return factors;
  }
  for_each_factor(stack, apply, key,
                  [&](const Safetensors& map, const StackEntry& entry, const std::string& a_name, const TensorView& a,
                      const std::string& b_name, const TensorView& b, int pad_r, float scale) {
                    factors.push_back({.a = upload(map, a_name, a, pad_r, a.shape[1], false),
                                       .b = upload(map, b_name, b, b.shape[0], pad_r, entry.swap_up_halves),
                                       .rank = pad_r,
                                       .out_rows = int(b.shape[0]),
                                       .scale = scale,
                                       .row_offset = entry.row_offset});
                  });
  if (uploader && !batch.empty()) uploader->upload_batch(batch, stream);
  return factors;
}

}
