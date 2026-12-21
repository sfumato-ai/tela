#include "commands.h"

#include "core/dtype.h"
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
    "usage: tela refmod --ref <latent.safetensors> ... -o <name|path>\n"
    "                   [--name <label>] [--concept <type>] [--description <text>]\n"
    "                   [--retention <0..1>] [--dtype f32|f16|bf16] [--models <dir>]\n"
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
  std::vector<fs::path> refs;
  std::string output, name, concept_type = "generic", description;
  float retention = 1.0f;
  Dtype dtype = Dtype::f32;
  fs::path models_dir;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    if (arg == "--help" || arg == "-h") {
      std::fwrite(k_refmod_usage.data(), 1, k_refmod_usage.size(), stdout);
      return 0;
    }
    if (arg == "-o") {
      if (i + 1 >= args.size()) throw std::runtime_error("refmod: -o requires a path");
      output = args[++i];
      continue;
    }
    const std::size_t eq = arg.find('=');
    const std::string_view flag = eq == std::string_view::npos ? arg : arg.substr(0, eq);
    auto need_val = [&]() -> std::string {
      if (eq != std::string_view::npos) return std::string(arg.substr(eq + 1));
      if (i + 1 >= args.size()) throw std::runtime_error("refmod: missing value for " + std::string(flag));
      return args[++i];
    };
    if (flag == "--ref") refs.emplace_back(need_val());
    else if (flag == "--output") output = need_val();
    else if (flag == "--name") name = need_val();
    else if (flag == "--concept" || flag == "--concept-type") concept_type = need_val();
    else if (flag == "--description") description = need_val();
    else if (flag == "--models") models_dir = need_val();
    else if (flag == "--retention") {
      const std::string val = need_val();
      retention = parse::number<float>("--retention", val, val);
      if (!(retention >= 0.0f && retention <= 1.0f)) throw std::runtime_error("refmod: --retention must be in [0, 1]");
    } else if (flag == "--dtype") {
      const std::string low = parse::ascii_lower(need_val());
      if (low == "f32" || low == "fp32") dtype = Dtype::f32;
      else if (low == "f16" || low == "fp16") dtype = Dtype::f16;
      else if (low == "bf16") dtype = Dtype::bf16;
      else throw std::runtime_error("refmod: --dtype must be f32, f16, or bf16");
    } else {
      throw std::runtime_error("refmod: unknown flag '" + std::string(arg) + "'");
    }
  }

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
