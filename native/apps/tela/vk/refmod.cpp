#include "commands.h"

#include "core/dtype.h"
#include "core/fetch.h"
#include "core/parse.h"
#include "core/safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::cli::vk_cmd {
namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr std::string_view k_refmod_usage =
    "usage: tela refmod --ref <latent.safetensors>[:<size>|:match|:max] ... -o <name|path>\n"
    "                   [--name <label>] [--concept <type>] [--description <text>]\n"
    "                   [--retention <0..1|preset>] [--dtype f32|f16|bf16] [--models <dir>] [--device <n>] [--offline]\n"
    "note:  On the Vulkan backend, refmod bundles pre-encoded .safetensors latents.\n"
    "       Raw RGB image/video/audio encoding requires the CUDA H3 VAE.\n";

fs::path resolve_output_path(const std::string& raw, const fs::path& models_dir) {
  fs::path p = parse::path_from_utf8(raw);
  if (p.has_parent_path() || p.extension() == ".safetensors") {
    if (p.extension().empty()) p += ".safetensors";
    return p;
  }
  const fs::path root = parse::writable_models_dir(models_dir);
  if (root.empty()) return p.string() + ".safetensors";
  return root / "refmods" / (raw + ".safetensors");
}

}

namespace refmod {
int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::fwrite(k_refmod_usage.data(), 1, k_refmod_usage.size(), stdout);
      return 0;
    }
  }

  std::vector<fs::path> refs;
  std::string output, name, concept_type = "generic", description;
  float retention = 1.0f;
  Dtype dtype = Dtype::f32;
  fs::path models_dir;
  int device = 0;

  for (vk_flags::FlagCursor cur{args, "refmod", 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "ref") {
      refs.emplace_back(parse::path_from_utf8(vk_flags::strip_refmod_ref_modifiers(cur.need(key, eq))));
    } else if (key == "output") {
      output = cur.need(key, eq);
    } else if (key == "name") {
      name = cur.need(key, eq);
    } else if (key == "concept" || key == "concept-type") {
      concept_type = cur.need(key, eq);
    } else if (key == "description") {
      description = cur.need(key, eq);
    } else if (key == "models") {
      models_dir = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "device") {
      const std::string val = cur.need(key, eq);
      if (!vk_flags::read_integer(val, device) || device < 0) {
        throw std::runtime_error("refmod: --device must be a non-negative integer");
      }
    } else if (key == "offline") {
      fetch::set_offline(eq ? parse::toggle(key, *eq) : true);
    } else if (key == "retention") {
      retention = vk_flags::parse_retention_spec(cur.need(key, eq));
    } else if (key == "dtype") {
      const std::string low = parse::ascii_lower(cur.need(key, eq));
      if (low == "f32" || low == "fp32") dtype = Dtype::f32;
      else if (low == "f16" || low == "fp16") dtype = Dtype::f16;
      else if (low == "bf16") dtype = Dtype::bf16;
      else throw std::runtime_error("refmod: --dtype must be f32, f16, or bf16");
    } else if (vk_flags::is_cuda_only_refmod_flag(key)) {
      vk_flags::reject_cuda_only_flag("refmod", key);
    } else {
      throw std::runtime_error("refmod: unknown flag '--" + key + "'");
    }
  }
  (void)device;

  if (refs.empty()) throw std::runtime_error("refmod: at least one --ref <latent.safetensors> is required");
  if (output.empty()) throw std::runtime_error("refmod: -o <name|path> is missing");

  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::vector<std::byte>> owned;
  std::vector<std::pair<std::string, TensorView>> out_tensors;
  json items_meta = json::array();
  int total_tokens = 0;

  for (std::size_t idx = 0; idx < refs.size(); ++idx) {
    const fs::path& src = refs[idx];
    if (parse::ascii_lower(src.extension().string()) != ".safetensors") {
      throw std::runtime_error("refmod: '" + src.string() +
                               "' requires raw media VAE encoding, which is not yet available on the Vulkan backend; "
                               "pass pre-encoded .safetensors latents or use -DTELA_BACKEND=cuda");
    }
    Safetensors st(src);
    std::string key;
    if (st.has("video")) key = "video";
    else if (st.has("latent")) key = "latent";
    else if (!st.names().empty()) key = st.names().front();
    else throw std::runtime_error("refmod: " + src.string() + " contains no tensors");

    const TensorView& tv = st.at(key);
    std::size_t count = 1;
    for (std::int64_t d : tv.shape) count *= static_cast<std::size_t>(d);
    if (tv.shape.size() >= 3) {
      total_tokens += static_cast<int>(tv.shape[tv.shape.size() - 2] * tv.shape[tv.shape.size() - 1]);
    } else {
      total_tokens += static_cast<int>(count);
    }

    const std::string out_key = "item_" + std::to_string(idx) + ".latent";
    if (dtype == Dtype::f32) {
      const auto vals = read_as<float>(st, key);
      owned.emplace_back(vals.size() * sizeof(float));
      std::memcpy(owned.back().data(), vals.data(), owned.back().size());
    } else if (dtype == Dtype::bf16) {
      const auto vals = read_as<BF16>(st, key);
      owned.emplace_back(vals.size() * sizeof(BF16));
      std::memcpy(owned.back().data(), vals.data(), owned.back().size());
    } else {
      const auto vals = read_as<FP16>(st, key);
      owned.emplace_back(vals.size() * sizeof(FP16));
      std::memcpy(owned.back().data(), vals.data(), owned.back().size());
    }
    out_tensors.push_back({out_key, {dtype, tv.shape, owned.back().data(), owned.back().size(), 0}});
    items_meta.push_back({
        {"name", name.empty() ? src.stem().string() : name},
        {"concept_type", concept_type},
        {"description", description},
        {"retention", retention},
        {"source", src.filename().string()},
        {"tensor", out_key},
        {"shape", tv.shape},
    });
  }

  const fs::path dst = resolve_output_path(output, models_dir);
  std::error_code ec;
  if (!dst.parent_path().empty()) fs::create_directories(dst.parent_path(), ec);
  const json meta_doc = {
      {"format_version", 2},
      {"backend", "vulkan"},
      {"items", std::move(items_meta)},
  };
  const std::vector<std::pair<std::string, std::string>> meta = {
      {"refmod_meta", meta_doc.dump()},
  };
  write_safetensors(dst, out_tensors, meta);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("saved %s (v2, %zu item%s, %d tokens, %.1f ms)\n", dst.string().c_str(), refs.size(),
              refs.size() == 1 ? "" : "s", total_tokens, ms);
  return 0;
}
}

}
