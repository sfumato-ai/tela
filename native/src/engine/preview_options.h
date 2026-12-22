#pragma once

#include "core/fetch.h"
#include "core/parse.h"

#include <cstdint>
#include <filesystem>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::engine {

enum class PreviewMode : std::uint8_t { auto_, on, off };
enum class PreviewVaeMode : std::uint8_t { auto_, required, explicit_path, off };

struct PreviewVaeSpec {
  PreviewVaeMode mode = PreviewVaeMode::auto_;
  std::filesystem::path path;
  float fps = 0.f;
  bool operator==(const PreviewVaeSpec&) const = default;
};

struct PreviewSpec {
  PreviewMode hud = PreviewMode::auto_;
  PreviewVaeSpec vae{};
  bool operator==(const PreviewSpec&) const = default;
};

inline constexpr std::string_view k_taeh3_int8_file = "taeh3_decoder_int8.safetensors";
inline constexpr std::string_view k_taeh3_file = "taeh3.safetensors";
inline constexpr std::string_view k_taeh3_url =
    "https://huggingface.co/sfumato-ai/TAEH3/resolve/main/taeh3_decoder_int8.safetensors";

inline PreviewSpec parse_preview_spec(std::string_view key, std::string_view value) {
  if (value.empty()) return {PreviewMode::on, {PreviewVaeMode::auto_, {}, 0.f}};

  const std::vector<std::string_view> tokens = parse::split_colon_modifiers(value);
  if (tokens.empty() || tokens[0].empty() || tokens.size() > 2)
    parse::fail(key, value, "wanted <auto|on|off|linear|vae|path>[:fps=<N>]");

  float parsed_fps = 0.f;
  const bool has_fps = tokens.size() == 2;
  if (has_fps) {
    const std::string_view mod = tokens[1];
    const std::string mod_low = parse::ascii_lower(mod);
    if (!mod_low.starts_with("fps="))
      parse::fail(key, value, "unknown modifier '" + std::string(mod) + "' (expected :fps=<N> or :fps=full)");
    const std::string_view fps_sv = mod.substr(4);
    const std::string fps_low = parse::ascii_lower(fps_sv);
    if (fps_low.empty()) parse::fail(key, value, ":fps value is empty (expected (0, 24] or full)");
    if (fps_low == "full" || fps_low == "auto") {
      parsed_fps = 0.f;
    } else {
      const float fps = parse::positive<float>(key, value, fps_sv);
      if (fps > 24.f) parse::fail(key, value, ":fps must be in (0, 24]");
      parsed_fps = fps;
    }
  }

  const std::string_view base = tokens[0];
  const std::string low = parse::ascii_lower(base);
  if (low == "auto") return {PreviewMode::auto_, {PreviewVaeMode::auto_, {}, parsed_fps}};
  if (low == "on" || low == "1" || low == "true") return {PreviewMode::on, {PreviewVaeMode::auto_, {}, parsed_fps}};
  if (low == "off" || low == "0" || low == "false" || low == "none") {
    if (has_fps) parse::fail(key, value, ":fps is not valid with preview=" + low);
    return {PreviewMode::off, {PreviewVaeMode::off, {}, 0.f}};
  }
  if (low == "linear") {
    if (has_fps) parse::fail(key, value, ":fps is not valid with preview=linear");
    return {PreviewMode::on, {PreviewVaeMode::off, {}, 0.f}};
  }
  if (low == "vae") return {PreviewMode::on, {PreviewVaeMode::required, {}, parsed_fps}};

  const bool is_url = fetch::is_url(base);
  const bool looks_like_path = is_url || low.ends_with(".safetensors") ||
                               base.find('/') != std::string_view::npos || base.find('\\') != std::string_view::npos ||
                               parse::has_drive_prefix(base);
  if (!looks_like_path)
    parse::fail(key, value, "must be auto, on, off, linear, vae, or a .safetensors path/URL (optional :fps=<N>)");
  if (is_url) {
    try {
      (void)fetch::parse_url(base);
    } catch (const std::exception& err) {
      parse::fail(key, value, err.what());
    }
  }
  return {PreviewMode::on, {PreviewVaeMode::explicit_path, parse::path_from_utf8(base), parsed_fps}};
}

inline std::filesystem::path find_default_preview_tae(std::span<const parse::ModelRoot> roots) {
  static constexpr std::string_view k_folders[2] = {"vae_approx", "vae"};
  static constexpr std::string_view k_order[2] = {k_taeh3_int8_file, k_taeh3_file};
  return parse::find_first_file(roots, k_folders, k_order);
}

inline std::filesystem::path resolve_preview_vae(const PreviewVaeSpec& spec, std::span<const parse::ModelRoot> roots,
                                                 bool allow_download, bool emit_log) {
  namespace fs = std::filesystem;
  switch (spec.mode) {
    case PreviewVaeMode::off: return {};
    case PreviewVaeMode::auto_: return find_default_preview_tae(roots);
    case PreviewVaeMode::required: {
      if (const fs::path hit = find_default_preview_tae(roots); !hit.empty()) return hit;
      if (!allow_download) return {};
      if (fetch::is_offline())
        throw parse::ValidationError(
            "preview=vae: TAEH3 not found in vae_approx/ or vae/ and remote downloads are disabled (--offline / "
            "TELA_OFFLINE=1); download taeh3_decoder_int8.safetensors to $TELA_MODELS/vae_approx/ or use --preview linear",
            "preview");
      try {
        return fetch::resolve_url(k_taeh3_url, "vae_approx", roots, "preview_vae", emit_log);
      } catch (const std::exception& err) {
        throw std::runtime_error(std::format(
            "preview=vae: failed to download taeh3_decoder_int8.safetensors ({}); place it in "
            "$TELA_MODELS/vae_approx/ or use --preview linear",
            err.what()));
      }
    }
    case PreviewVaeMode::explicit_path: {
      const std::string raw = parse::utf8_from_path(spec.path);
      if (fetch::is_url(raw)) {
        if (!allow_download) return {};
        return fetch::resolve_url(raw, "vae_approx", roots, "preview_vae", emit_log);
      }
      static constexpr std::string_view k_folders[2] = {"vae_approx", "vae"};
      return parse::resolve_model(spec.path, k_folders, roots, "preview_vae", true, emit_log);
    }
  }
  return {};
}

}
