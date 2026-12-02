#pragma once

#include "core/os.h"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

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

inline std::string env_var_any(const char* primary, const char* fallback = nullptr) {
  if (const std::string v = os::env_var(primary); !v.empty()) return v;
  return fallback ? os::env_var(fallback) : std::string{};
}

inline std::size_t parse_byte_env(const char* primary, const char* fallback = nullptr) {
  const std::string s = ascii_lower(env_var_any(primary, fallback));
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

inline std::optional<bool> parse_bool_env(const char* primary, const char* fallback = nullptr) {
  const std::string s = ascii_lower(env_var_any(primary, fallback));
  if (s == "1" || s == "true" || s == "on") return true;
  if (s == "0" || s == "false" || s == "off") return false;
  return std::nullopt;
}

inline std::string clean_gpu_name(std::string_view raw) {
  if (raw.starts_with("NVIDIA GeForce ")) raw.remove_prefix(15);
  return std::string(raw);
}

inline std::filesystem::path resolve_models_dir(const std::filesystem::path& explicit_dir = {}) {
  namespace fs = std::filesystem;
  if (!explicit_dir.empty()) return explicit_dir;
  if (const std::string env = env_var_any("TELA_MODELS", "H3_MODELS"); !env.empty()) return fs::path(env);
  if (const fs::path home = os::home_dir(); !home.empty()) {
    std::error_code ec;
    const fs::path tela = home / ".tela" / "models";
    if (fs::is_directory(tela, ec)) return tela;
    const fs::path comfy = home / "ComfyUI" / "models";
    if (fs::is_directory(comfy, ec)) return comfy;
  }
  return {};
}

inline std::filesystem::path default_cache_dir() {
  namespace fs = std::filesystem;
  if (const std::string env = env_var_any("TELA_CACHE", "H3_CACHE"); !env.empty()) return fs::path(env);
  if (const fs::path home = os::home_dir(); !home.empty()) return home / ".cache" / "h3";
  return fs::temp_directory_path() / "h3";
}

inline std::size_t default_vram_budget_bytes() { return parse_byte_env("TELA_VRAM_BUDGET", "H3_VRAM_BUDGET"); }

inline bool default_preload_codecs() {
  return parse_bool_env("TELA_PRELOAD_CODECS", "H3_PRELOAD_CODECS").value_or(false);
}

inline std::string default_cuda_graph() {
  return ascii_lower(env_var_any("TELA_CUDA_GRAPH", "H3_CUDA_GRAPH"));
}

}
