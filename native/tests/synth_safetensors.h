#pragma once

#include "check.h"
#include "core/os.h"
#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace test_synth {

struct StBuilder {
  std::deque<std::vector<std::byte>> owned;
  std::vector<std::pair<std::string, tela::TensorView>> views;

  template <class T>
  void add_raw(std::string name, tela::Dtype dtype, std::vector<std::int64_t> shape, std::span<const T> vals) {
    const std::size_t nbytes = vals.size() * sizeof(T);
    auto& buf = owned.emplace_back(nbytes);
    if (nbytes > 0) std::memcpy(buf.data(), vals.data(), nbytes);
    views.emplace_back(std::move(name), tela::TensorView{dtype, std::move(shape), buf.data(), nbytes, 0});
  }

  void add_bf16(std::string name, std::vector<std::int64_t> shape, std::span<const __nv_bfloat16> vals) {
    add_raw(std::move(name), tela::Dtype::bf16, std::move(shape), vals);
  }

  void add_f32(std::string name, std::vector<std::int64_t> shape, std::span<const float> vals) {
    add_raw(std::move(name), tela::Dtype::f32, std::move(shape), vals);
  }

  void add_i8(std::string name, std::vector<std::int64_t> shape, std::span<const std::int8_t> vals) {
    add_raw(std::move(name), tela::Dtype::i8, std::move(shape), vals);
  }

  void add_u8(std::string name, std::vector<std::int64_t> shape, std::span<const std::uint8_t> vals) {
    add_raw(std::move(name), tela::Dtype::u8, std::move(shape), vals);
  }

  void add_u8(std::string name, std::string_view text) {
    auto& buf = owned.emplace_back(text.size());
    if (!text.empty()) std::memcpy(buf.data(), text.data(), text.size());
    views.emplace_back(std::move(name),
                       tela::TensorView{tela::Dtype::u8, {static_cast<std::int64_t>(text.size())}, buf.data(), buf.size(), 0});
  }

  void add_zeros(std::string name, tela::Dtype dtype, std::vector<std::int64_t> shape) {
    const std::size_t elem_bytes =
        (dtype == tela::Dtype::f32 || dtype == tela::Dtype::i32) ? 4u
        : (dtype == tela::Dtype::f64 || dtype == tela::Dtype::i64) ? 8u
        : (dtype == tela::Dtype::i8 || dtype == tela::Dtype::u8 || dtype == tela::Dtype::f8_e4m3) ? 1u : 2u;
    std::size_t count = 1;
    for (std::int64_t d : shape) count *= static_cast<std::size_t>(d);
    auto& buf = owned.emplace_back(count * elem_bytes, std::byte{0});
    views.emplace_back(std::move(name), tela::TensorView{dtype, std::move(shape), buf.data(), buf.size(), 0});
  }

  void write(const std::filesystem::path& path,
             std::span<const std::pair<std::string, std::string>> metadata = {}) const {
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    tela::write_safetensors(path, views, metadata);
  }

  void write_sharded(const std::filesystem::path& dir,
                     std::string_view shard_name = "model-00001-of-00001.safetensors",
                     std::span<const std::pair<std::string, std::string>> extra_map = {},
                     std::span<const std::pair<std::string, std::string>> metadata = {}) const {
    std::filesystem::create_directories(dir);
    write(dir / shard_name, metadata);
    nlohmann::json wmap = nlohmann::json::object();
    for (const auto& [k, _] : views) wmap[k] = std::string(shard_name);
    for (const auto& [k, v] : extra_map) wmap[k] = v;
    check::write_text(dir / "model.safetensors.index.json",
                      nlohmann::json{{"metadata", {{"total_size", 0}}}, {"weight_map", wmap}}.dump(2));
  }
};

inline nlohmann::json make_gemma_tokenizer_json(
    bool post_bos = true, bool byte_fallback = false,
    std::span<const std::pair<std::string, int>> extra_vocab = {},
    std::span<const std::pair<std::string, std::string>> extra_merges = {}) {
  nlohmann::json vocab = nlohmann::json::object();
  vocab["<pad>"] = 0;
  vocab["<eos>"] = 1;
  vocab["<bos>"] = 2;
  vocab["<unk>"] = 3;
  vocab["\xE2\x96\x81"] = 4;
  const std::string chars = "abcdefghijklmnopqrstuvwxyz";
  for (std::size_t i = 0; i < chars.size(); ++i) vocab[std::string(1, chars[i])] = static_cast<int>(10 + i);
  for (const auto& [tok, id] : extra_vocab) vocab[tok] = id;

  nlohmann::json merges = nlohmann::json::array();
  for (const auto& [a, b] : extra_merges) merges.push_back(nlohmann::json::array({a, b}));

  nlohmann::json tok = {
      {"version", "1.0"},
      {"added_tokens",
       nlohmann::json::array({
           {{"id", 0}, {"content", "<pad>"}, {"special", true}},
           {{"id", 1}, {"content", "<eos>"}, {"special", true}},
           {{"id", 2}, {"content", "<bos>"}, {"special", true}},
           {{"id", 3}, {"content", "<unk>"}, {"special", true}},
       })},
      {"normalizer", {{"type", "Replace"}, {"pattern", {{"String", " "}}}, {"content", "\xE2\x96\x81"}}},
      {"pre_tokenizer",
       {{"type", "Split"}, {"pattern", {{"String", " "}}}, {"behavior", "MergedWithPrevious"}, {"invert", false}}},
      {"model",
       {{"type", "BPE"},
        {"dropout", nullptr},
        {"unk_token", "<unk>"},
        {"fuse_unk", true},
        {"byte_fallback", byte_fallback},
        {"ignore_merges", false},
        {"vocab", vocab},
        {"merges", merges}}},
  };
  if (post_bos) {
    tok["post_processor"] = {
        {"type", "TemplateProcessing"},
        {"single",
         nlohmann::json::array({
             {{"SpecialToken", {{"id", "<bos>"}, {"type_id", 0}}}},
             {{"Sequence", {{"id", "A"}, {"type_id", 0}}}},
         })},
        {"special_tokens", {{"<bos>", {{"id", "<bos>"}, {"ids", nlohmann::json::array({2})}}}}},
    };
  }
  return tok;
}

inline bool all_index_shards_present(const std::filesystem::path& dir) {
  std::error_code ec;
  const std::filesystem::path idx = dir / "model.safetensors.index.json";
  if (!std::filesystem::is_regular_file(idx, ec)) return false;
  tela::os::MappedFile map(idx);
  const std::string_view text(reinterpret_cast<const char*>(map.data()), map.size());
  const nlohmann::json root = nlohmann::json::parse(text.begin(), text.end(), nullptr, false);
  if (!root.is_object() || !root.contains("weight_map") || !root["weight_map"].is_object()) return false;
  std::set<std::string> shards;
  for (const auto& [_, v] : root["weight_map"].items()) {
    if (!v.is_string()) return false;
    shards.insert(v.get<std::string>());
  }
  if (shards.empty()) return false;
  for (const std::string& shard : shards) {
    if (!std::filesystem::is_regular_file(dir / shard, ec)) return false;
  }
  return true;
}

inline std::filesystem::path find_optional_model(const char* env_name, const std::filesystem::path& rel_under_models) {
  if (const std::string env = tela::os::env_var(env_name); !env.empty()) return std::filesystem::path(env);
  const std::filesystem::path root = check::models_dir();
  return root.empty() ? std::filesystem::path{} : (root / rel_under_models);
}

}  // namespace test_synth
