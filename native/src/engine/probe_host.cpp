#include "engine/pipeline_types.h"

#include "core/fetch.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"

#include <exception>
#include <filesystem>
#include <format>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace tela::engine {
namespace {

namespace fs = std::filesystem;

}  // namespace

namespace detail {

std::optional<ProbedModel> probe_all_families(const Safetensors& st, std::exception_ptr* captured_err) noexcept {
  for (const Family& f : families()) {
    if (!f.probe) continue;
    try {
      if (std::optional<ModelSpec> spec = f.probe(st)) {
        if (!spec->family || !*spec->family) spec->family = f.name;
        return ProbedModel{&f, *spec, static_cast<std::uint64_t>(st.total_bytes())};
      }
    } catch (const parse::ValidationError&) {
      if (captured_err && !*captured_err) *captured_err = std::current_exception();
    } catch (...) {}
  }
  return std::nullopt;
}

std::optional<ProbedModel> probe_all_families(const checkpoint::Meta& meta, std::exception_ptr* captured_err) noexcept {
  const Safetensors* st = checkpoint::as_safetensors(meta);
  const std::uint64_t bytes = checkpoint::total_bytes(meta);
  for (const Family& f : families()) {
    try {
      std::optional<ModelSpec> spec;
      if (f.probe_any) {
        spec = f.probe_any(meta);
      } else if (f.probe && st) {
        spec = f.probe(*st);
      } else {
        continue;
      }
      if (spec) {
        if (!spec->family || !*spec->family) spec->family = f.name;
        return ProbedModel{&f, *spec, bytes};
      }
    } catch (const parse::ValidationError&) {
      if (captured_err && !*captured_err) *captured_err = std::current_exception();
    } catch (...) {}
  }
  return std::nullopt;
}

}  // namespace detail

std::optional<ProbedModel> probe_model(const fs::path& path) {
  if (path.empty()) return std::nullopt;
  try {
    const checkpoint::Meta meta = checkpoint::probe(path);
    return detail::probe_all_families(meta, nullptr);
  } catch (...) {
    return std::nullopt;
  }
}

const Family* probe_family_path(const fs::path& path) {
  const auto probed = probe_model(path);
  return probed ? probed->family : nullptr;
}

fs::path resolve_upscaler_path(const fs::path& spec, std::span<const parse::ModelRoot> roots, bool emit_log) {
  if (spec.empty()) throw parse::ValidationError("upscaler: checkpoint is empty", "upscaler");
  if (fetch::is_url(parse::utf8_from_path(spec)))
    return parse::resolve_model(spec, "diffusion_models", roots, "upscaler", true, emit_log);
  if (!parse::is_bare_filename(spec))
    return parse::resolve_model(spec, "diffusion_models", roots, "upscaler", true, emit_log);
  std::error_code ec;
  for (const char* folder : {"diffusion_models", "upscale_models"}) {
    for (const parse::ModelRoot& rt : roots) {
      if (rt.dir.empty()) continue;
      const fs::path cand = rt.dir / folder / spec;
      if (fs::exists(cand, ec) && !ec) {
        if (emit_log)
          log("model", "upscaler=" + parse::utf8_from_path(cand) + " [" + (rt.source ? rt.source : "") + "]");
        return cand;
      }
      if (!spec.has_extension()) {
        const fs::path with_ext =
            rt.dir / folder / parse::path_from_utf8(parse::utf8_from_path(spec) + ".safetensors");
        if (fs::exists(with_ext, ec) && !ec) {
          if (emit_log)
            log("model", "upscaler=" + parse::utf8_from_path(with_ext) + " [" + (rt.source ? rt.source : "") + "]");
          return with_ext;
        }
      }
    }
  }
  const std::string alias = parse::utf8_from_path(spec);
  for (const Family& f : families()) {
    if (!f.resolve_alias) continue;
    if (const fs::path hit = f.resolve_alias(alias, roots); !hit.empty()) {
      if (emit_log) log("model", "upscaler=" + parse::utf8_from_path(hit) + " [alias:" + alias + "]");
      return hit;
    }
  }
  return parse::resolve_model(spec, "diffusion_models", roots, "upscaler", true, emit_log);
}

bool codec_gazer_available() {
  for (const Family& f : families()) {
    if (f.gazer_available && f.gazer_available()) return true;
  }
  return false;
}

RefModSummary build_refmod(const RefModBuild& req) {
  fs::path checkpoint;
  fs::path models_dir;
  std::string explicit_family;
  bool has_checkpoint = false;
  bool has_family = false;
  std::vector<std::string> routed_options;
  routed_options.reserve(req.options.size());

  for (const std::string& entry : req.options) {
    const auto [key, raw_val, has_eq] = parse::split_pair(entry, true);
    if (key == "family") {
      const std::string_view val = parse::trim(raw_val);
      if (!has_eq || val.empty())
        throw parse::ValidationError("refmod: --family requires a non-empty model family name", "family");
      explicit_family = parse::ascii_lower(val);
      has_family = true;
      continue;
    }
    if (key == "checkpoint") {
      const std::string_view val = parse::trim(raw_val);
      if (!has_eq || val.empty())
        throw parse::ValidationError("refmod: --checkpoint requires a non-empty path", "checkpoint");
      checkpoint = parse::path_from_utf8(val);
      has_checkpoint = true;
    } else if (key == "models" && has_eq && !parse::trim(raw_val).empty()) {
      models_dir = parse::path_from_utf8(parse::trim(raw_val));
    }
    routed_options.push_back(entry);
  }

  const Family* target = nullptr;
  std::string resolved_name;
  if (has_checkpoint) {
    fs::path resolved_ckpt;
    try {
      const auto roots = parse::model_search_roots(models_dir);
      resolved_ckpt = parse::resolve_model(checkpoint, "diffusion_models", roots, "checkpoint", true, false);
    } catch (const std::exception& err) {
      throw parse::ValidationError(std::string("refmod: ") + err.what(), "checkpoint");
    }
    const Family* probed = probe_family_path(resolved_ckpt);
    if (!probed) {
      throw parse::ValidationError(
          std::format("refmod: cannot determine model family for checkpoint '{}'", parse::utf8_from_path(resolved_ckpt)),
          "checkpoint");
    }
    resolved_name = parse::ascii_lower(probed->name ? probed->name : "");
    if (has_family && explicit_family != resolved_name) {
      throw parse::ValidationError(
          std::format("refmod: --checkpoint '{}' belongs to model family '{}', which conflicts with --family '{}'",
                      parse::utf8_from_path(resolved_ckpt), resolved_name, explicit_family),
          "family");
    }
    target = probed;
  } else {
    resolved_name = has_family ? explicit_family : std::string("h3");
    for (const Family& f : families()) {
      if (f.name && parse::ascii_lower(f.name) == resolved_name) {
        target = &f;
        break;
      }
    }
    if (!target) {
      throw parse::ValidationError(std::format("refmod: unknown model family '{}'", resolved_name), "family");
    }
  }

  if (!target->build_refmod) {
    throw parse::ValidationError(
        std::format("refmod: model family '{}' does not support tela refmod", resolved_name), "family");
  }
  RefModBuild routed = req;
  routed.options = std::move(routed_options);
  return target->build_refmod(routed);
}

}  // namespace tela::engine
