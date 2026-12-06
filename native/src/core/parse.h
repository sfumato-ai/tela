#pragma once

#include "core/log.h"
#include "core/os.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace h3::parse {

[[noreturn]] inline void fail(std::string_view key, std::string_view value, const std::string& why) {
  throw std::runtime_error(std::string(key) + "=" + std::string(value) + ": " + why);
}

template <class T>
T number(std::string_view key, std::string_view value, std::string_view text) {
  T parsed{};
  const char* end = text.data() + text.size();
  const auto [stop, error] = std::from_chars(text.data(), end, parsed);
  if (error != std::errc{} || stop != end)
    fail(key, value, "'" + std::string(text) + "' is not " + (std::is_integral_v<T> ? "a whole number" : "a number"));
  if constexpr (std::is_floating_point_v<T>)
    if (!std::isfinite(parsed)) fail(key, value, "'" + std::string(text) + "' is not finite");
  return parsed;
}

template <class T, std::size_t N>
T named(std::string_view key, std::string_view value, const std::pair<std::string_view, T> (&names)[N],
        std::optional<std::string_view> text = std::nullopt) {
  std::string wanted = "must be one of";
  for (const auto& [name, choice] : names) {
    if (text.value_or(value) == name) return choice;
    wanted += " " + std::string(name);
  }
  fail(key, value, wanted);
}

template <class T, std::size_t N>
std::string_view name_of(const std::pair<std::string_view, T> (&names)[N], T choice) {
  for (const auto& [name, known] : names)
    if (known == choice) return name;
  return "?";
}

inline std::string ascii_lower(std::string_view text) {
  std::string out(text);
  for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return out;
}

inline std::size_t byte_env(const char* name) {
  const std::string s = ascii_lower(os::env_var(name));
  if (s.empty()) return 0;
  char* end = nullptr;
  const double val = std::strtod(s.c_str(), &end);
  if (end == s.c_str() || !std::isfinite(val) || val <= 0.0) return 0;
  while (*end == ' ') ++end;
  if (std::strcmp(end, "gb") == 0 || std::strcmp(end, "gib") == 0 || std::strcmp(end, "g") == 0)
    return static_cast<std::size_t>(val * double(std::size_t(1) << 30));
  if (std::strcmp(end, "mb") == 0 || std::strcmp(end, "mib") == 0 || std::strcmp(end, "m") == 0)
    return static_cast<std::size_t>(val * double(std::size_t(1) << 20));
  return static_cast<std::size_t>(val);
}

inline std::optional<bool> bool_env(const char* name) {
  const std::string s = ascii_lower(os::env_var(name));
  if (s == "1" || s == "true" || s == "on") return true;
  if (s == "0" || s == "false" || s == "off") return false;
  return std::nullopt;
}

inline std::string clean_gpu_name(std::string_view raw) {
  if (raw.starts_with("NVIDIA GeForce ")) raw.remove_prefix(15);
  return std::string(raw);
}

struct ModelRoot {
  std::filesystem::path dir;
  const char* source;
};

inline bool has_drive_prefix(std::string_view s) noexcept {
  return s.size() >= 2 && std::isalpha(static_cast<unsigned char>(s[0])) != 0 && s[1] == ':';
}

inline bool is_bare_filename(const std::filesystem::path& p) {
  if (p.empty() || p.is_absolute() || p.has_parent_path() || p.has_root_name()) return false;
  const std::string s = p.string();
  return s != "." && s != ".." && s.find('\\') == std::string::npos && !has_drive_prefix(s);
}

inline std::string_view trim_env_value(std::string_view s) noexcept {
  constexpr std::string_view k_ws = " \t\r\n";
  const std::size_t a = s.find_first_not_of(k_ws);
  if (a == std::string_view::npos) return {};
  s = s.substr(a, s.find_last_not_of(k_ws) - a + 1);
  if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
    s = s.substr(1, s.size() - 2);
    const std::size_t b = s.find_first_not_of(k_ws);
    return b == std::string_view::npos ? std::string_view{} : s.substr(b, s.find_last_not_of(k_ws) - b + 1);
  }
  return s;
}

inline std::filesystem::path expand_env_path(std::string_view raw) {
  const std::string_view s = trim_env_value(raw);
  if (s.empty()) return {};
  if (s == "~") return os::home_dir();
  if (s.size() >= 2 && s[0] == '~' && (s[1] == '/' || s[1] == '\\')) {
    if (const std::filesystem::path home = os::home_dir(); !home.empty())
      return home / std::filesystem::path(s.substr(2));
  }
  return std::filesystem::path(s);
}

inline std::filesystem::path normalize_comfy_models(const std::filesystem::path& p) {
  namespace fs = std::filesystem;
  std::error_code ec;
  for (const char* sub : {"diffusion_models", "text_encoders", "vae", "loras"})
    if (fs::is_directory(p / sub, ec)) return p;
  if (fs::is_directory(p / "models", ec)) return p / "models";
  if (fs::is_directory(p / "ComfyUI" / "models", ec)) return p / "ComfyUI" / "models";
  return p;
}

inline std::filesystem::path writable_models_dir(const std::filesystem::path& explicit_dir = {}) {
  if (!explicit_dir.empty()) return explicit_dir;
  if (const std::filesystem::path env = expand_env_path(os::env_var("TELA_MODELS")); !env.empty()) return env;
  if (const std::filesystem::path home = os::home_dir(); !home.empty()) return home / ".tela" / "models";
  return {};
}

inline std::vector<ModelRoot> model_search_roots(const std::filesystem::path& explicit_dir = {}) {
  namespace fs = std::filesystem;
  if (!explicit_dir.empty()) return {{explicit_dir, "explicit"}};
  std::vector<ModelRoot> candidates = {{writable_models_dir(), "tela"}};
  const std::string comfy_raw = os::env_var("COMFYUI_MODELS");
  const std::string_view comfy_sv = trim_env_value(comfy_raw);
  const std::string comfy_low = ascii_lower(comfy_sv);
  if (comfy_low != "off" && comfy_low != "none") {
    if (!comfy_sv.empty()) {
      candidates.push_back({normalize_comfy_models(expand_env_path(comfy_sv)), "comfyui"});
    } else if (const fs::path home = os::home_dir(); !home.empty()) {
      candidates.push_back({home / "ComfyUI" / "models", "comfyui"});
      if constexpr (os::k_is_windows)
        candidates.push_back({home / "Documents" / "ComfyUI" / "models", "comfyui"});
    }
  }
  std::vector<ModelRoot> roots;
  std::error_code ec;
  for (ModelRoot& c : candidates) {
    if (c.dir.empty() || !fs::is_directory(c.dir, ec)) continue;
    if (std::none_of(roots.begin(), roots.end(), [&](const ModelRoot& r) {
          std::error_code eq_ec;
          return fs::equivalent(r.dir, c.dir, eq_ec) && !eq_ec;
        }))
      roots.push_back(std::move(c));
  }
  return roots;
}

inline std::filesystem::path resolve_model(const std::filesystem::path& spec, std::string_view folder,
                                           std::span<const ModelRoot> roots, std::string_view role,
                                           bool required = true) {
  namespace fs = std::filesystem;
  if (spec.empty() || !is_bare_filename(spec)) {
    if (!spec.empty()) log("model", std::string(role) + "=" + spec.string() + " [path]");
    return spec;
  }
  std::error_code ec;
  fs::path hit;
  const char* hit_src = nullptr;
  std::string shadows, tried;
  for (const ModelRoot& r : roots) {
    const fs::path cand = r.dir / folder / spec;
    if (fs::exists(cand, ec) && !ec) {
      if (hit.empty()) { hit = cand; hit_src = r.source; }
      else { if (!shadows.empty()) shadows += ", "; shadows += cand.string(); }
    } else {
      if (!tried.empty()) tried += ", ";
      tried += cand.string() + " [" + r.source + "]";
    }
  }
  if (!hit.empty()) {
    log("model", std::string(role) + "=" + hit.string() + " [" + hit_src + "]" +
                     (shadows.empty() ? "" : " (shadows " + shadows + ")"));
    return hit;
  }
  if (!required) return roots.empty() ? spec : roots.front().dir / folder / spec;
  throw std::runtime_error(std::string(role) + " '" + spec.string() + "' not found" +
                           (tried.empty() ? " (set TELA_MODELS or pass --models)" : " (searched: " + tried + ")"));
}

inline std::filesystem::path resolve_models_dir(const std::filesystem::path& explicit_dir = {}) {
  if (!explicit_dir.empty()) return explicit_dir;
  if (const std::filesystem::path env = expand_env_path(os::env_var("TELA_MODELS")); !env.empty()) return env;
  const auto roots = model_search_roots();
  return roots.empty() ? std::filesystem::path{} : roots.front().dir;
}

inline std::filesystem::path default_cache_dir() {
  namespace fs = std::filesystem;
  if (const std::string env = os::env_var("TELA_CACHE"); !env.empty()) return fs::path(env);
  if (const fs::path home = os::home_dir(); !home.empty()) return home / ".cache" / "h3";
  return fs::temp_directory_path() / "h3";
}

inline std::size_t default_vram_budget_bytes() { return byte_env("TELA_VRAM_BUDGET"); }

inline bool default_preload_codecs() { return bool_env("TELA_PRELOAD_CODECS").value_or(false); }

inline int gpu_limit(std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(trim_env_value(value));
  if (low == "off" || low == "auto") return 100;
  std::string_view num = low;
  if (!num.empty() && num.back() == '%') num.remove_suffix(1);
  if (num.empty()) fail(key, value, "must be 10..100[%], off, or auto");
  const int pct = number<int>(key, value, num);
  if (pct < 10 || pct > 100) fail(key, value, "must be 10..100[%], off, or auto");
  return pct;
}

inline int default_gpu_limit() {
  const std::string env = os::env_var("TELA_GPU_LIMIT");
  if (trim_env_value(env).empty()) return 100;
  return gpu_limit("TELA_GPU_LIMIT", env);
}

}
