#include "models/h3/refmod_vk.h"

#include "core/dtype.h"
#include "core/parse.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace tela::h3_refmod_vk {
namespace {

using Json = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

const char* kind_str(Kind k) noexcept {
  if (k == Kind::audio) return "audio";
  if (k == Kind::video) return "video";
  return "image";
}

Kind parse_kind(std::string_view s, const std::vector<std::int64_t>& shape) noexcept {
  if (s == "audio") return Kind::audio;
  if (s == "video") return Kind::video;
  if (s == "image") return Kind::image;
  if (shape.size() == 4 || shape.size() == 3) return Kind::audio;
  if (shape.size() == 5) return shape[2] == 1 ? Kind::image : Kind::video;
  return Kind::image;
}

OrderedJson item_meta_json(const Item& it) {
  OrderedJson m = OrderedJson::object();
  m["name"] = it.name;
  m["kind"] = kind_str(it.kind);
  m["latent_h"] = it.h;
  m["latent_w"] = it.w;
  m["latent_t"] = it.t;
  m["mode"] = "encode";
  m["source"] = it.source;
  m["description"] = it.description;
  m["concept_type"] = it.concept_type.empty() ? (it.kind == Kind::audio ? "voice" : "generic") : it.concept_type;
  m["_format_version"] = 4;
  m["sample_rate"] = it.sample_rate > 0 ? it.sample_rate : 32000;
  if (it.retention < 0.9999f) {
    OrderedJson cfg = OrderedJson::object();
    cfg["retention"] = it.retention;
    m["refmod_config"] = cfg.dump();
  }
  return m;
}

Item load_single_tensor(const Safetensors& st, const std::string& key, const Json& meta, std::string_view fallback_name) {
  const TensorView& tv = st.at(key);
  Item it;
  it.kind = parse_kind(meta.value("kind", ""), tv.shape);
  it.name = meta.value("name", std::string(fallback_name));
  it.concept_type = meta.value("concept_type", it.kind == Kind::audio ? "voice" : "generic");
  it.description = meta.value("description", "");
  it.source = meta.value("source", "");
  it.sample_rate = meta.value("sample_rate", 32000);
  if (meta.contains("retention") && meta["retention"].is_number()) {
    it.retention = std::clamp(meta["retention"].get<float>(), 0.0f, 1.0f);
  } else if (meta.contains("refmod_config")) {
    Json cfg = meta["refmod_config"].is_string() ? Json::parse(meta["refmod_config"].get<std::string>(), nullptr, false)
                                                 : meta["refmod_config"];
    if (cfg.is_object() && cfg.contains("retention") && cfg["retention"].is_number()) {
      it.retention = std::clamp(cfg["retention"].get<float>(), 0.0f, 1.0f);
    }
  }
  if (it.kind == Kind::audio) {
    if (tv.shape.size() == 4) {
      it.c = static_cast<int>(tv.shape[1]);
      it.t = static_cast<int>(tv.shape[3]);
    } else if (tv.shape.size() == 3) {
      it.c = static_cast<int>(tv.shape[0]);
      it.t = static_cast<int>(tv.shape[2]);
    } else {
      throw std::runtime_error("refmod: invalid audio tensor rank for " + key);
    }
  } else {
    if (tv.shape.size() == 5) {
      it.c = static_cast<int>(tv.shape[1]);
      it.t = static_cast<int>(tv.shape[2]);
      it.h = static_cast<int>(tv.shape[3]);
      it.w = static_cast<int>(tv.shape[4]);
    } else if (tv.shape.size() == 4) {
      it.c = static_cast<int>(tv.shape[0]);
      it.t = static_cast<int>(tv.shape[1]);
      it.h = static_cast<int>(tv.shape[2]);
      it.w = static_cast<int>(tv.shape[3]);
    } else {
      throw std::runtime_error("refmod: invalid visual tensor rank for " + key);
    }
  }
  it.latent = read_as<float>(st, key);
  return it;
}

}

Spec parse_spec(std::string_view raw) {
  const auto tokens = parse::split_colon_modifiers(raw);
  if (tokens.empty() || tokens[0].empty() || tokens.size() > 3) {
    throw std::runtime_error("refmod: wanted <name|path>[:strength[:copies]], got '" + std::string(raw) + "'");
  }
  Spec sp;
  sp.path = parse::path_from_utf8(tokens[0]);
  if (tokens.size() >= 2 && !tokens[1].empty()) {
    sp.strength = parse::number<float>("--refmod", raw, tokens[1]);
    if (!(sp.strength >= 0.0f && sp.strength <= 1.0f)) {
      throw std::runtime_error("refmod: strength must be in [0, 1]");
    }
  }
  if (tokens.size() == 3 && !tokens[2].empty()) {
    sp.copies = parse::number<int>("--refmod", raw, tokens[2]);
    if (sp.copies < 1 || sp.copies > 10) {
      throw std::runtime_error("refmod: copies must be in 1..10");
    }
  }
  return sp;
}

Bundle load(const std::filesystem::path& path) {
  Safetensors st(path);
  Json meta = Json::object();
  const auto& hdr = st.metadata();
  for (const char* mk : {"refmod_meta", "audio_refmod_meta"}) {
    if (const auto it = hdr.find(mk); it != hdr.end()) {
      meta = Json::parse(it->second, nullptr, false);
      if (meta.is_object()) break;
    }
  }
  Bundle out;
  const std::string stem = path.stem().string();
  if (meta.is_object() && meta.contains("items") && meta["items"].is_array()) {
    out.format_version = meta.value("_format_version", meta.value("format_version", 5));
    const auto& arr = meta["items"];
    for (std::size_t i = 0; i < arr.size(); ++i) {
      const Json& im = arr[i];
      std::string key = im.value("tensor", "items." + std::to_string(i) + ".latent");
      if (!st.has(key) && st.has("item_" + std::to_string(i) + ".latent")) {
        key = "item_" + std::to_string(i) + ".latent";
      }
      out.items.push_back(load_single_tensor(st, key, im, stem));
    }
    return out;
  }
  std::string key;
  if (st.has("latent")) key = "latent";
  else if (st.has("video")) key = "video";
  else if (!st.names().empty()) key = st.names().front();
  else throw std::runtime_error("refmod: " + path.string() + " contains no tensors");
  out.format_version = meta.is_object() ? meta.value("_format_version", 4) : 4;
  out.items.push_back(load_single_tensor(st, key, meta.is_object() ? meta : Json::object(), stem));
  return out;
}

void save(const std::filesystem::path& path, std::span<const Item> items, Dtype dtype) {
  if (items.empty()) throw std::invalid_argument("refmod: cannot save empty bundle");
  if (dtype != Dtype::f32 && dtype != Dtype::f16 && dtype != Dtype::bf16) {
    throw std::invalid_argument("refmod: dtype must be f32, f16, or bf16");
  }
  std::vector<std::vector<std::byte>> owned;
  std::vector<std::pair<std::string, TensorView>> tensors;
  owned.reserve(items.size());
  tensors.reserve(items.size());

  const bool is_bundle = (items.size() > 1);
  OrderedJson meta_doc;
  if (is_bundle) {
    meta_doc = OrderedJson::object();
    meta_doc["_format_version"] = 5;
    meta_doc["items"] = OrderedJson::array();
  } else {
    meta_doc = item_meta_json(items[0]);
  }

  for (std::size_t i = 0; i < items.size(); ++i) {
    const Item& it = items[i];
    const std::string key = is_bundle ? ("items." + std::to_string(i) + ".latent") : std::string("latent");
    std::vector<std::int64_t> shape;
    if (it.kind == Kind::audio) {
      shape = {1, it.c, 2, it.t};
    } else {
      shape = {1, it.c, it.t, it.h, it.w};
    }
    if (dtype == Dtype::f32) {
      owned.emplace_back(it.latent.size() * sizeof(float));
      std::memcpy(owned.back().data(), it.latent.data(), owned.back().size());
    } else if (dtype == Dtype::bf16) {
      owned.emplace_back(it.latent.size() * sizeof(BF16));
      auto* dst = reinterpret_cast<BF16*>(owned.back().data());
      for (std::size_t j = 0; j < it.latent.size(); ++j) dst[j] = host_dtype::float_to_bf16(it.latent[j]);
    } else {
      owned.emplace_back(it.latent.size() * sizeof(FP16));
      auto* dst = reinterpret_cast<FP16*>(owned.back().data());
      for (std::size_t j = 0; j < it.latent.size(); ++j) dst[j] = host_dtype::float_to_fp16(it.latent[j]);
    }
    tensors.push_back({key, {dtype, std::move(shape), owned.back().data(), owned.back().size(), 0}});
    if (is_bundle) {
      OrderedJson im = item_meta_json(it);
      im["tensor"] = key;
      meta_doc["items"].push_back(std::move(im));
    }
  }

  std::error_code ec;
  if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path(), ec);
  const std::vector<std::pair<std::string, std::string>> meta = {
      {"refmod_meta", meta_doc.dump()},
  };
  write_safetensors(path, tensors, meta);
}

}
