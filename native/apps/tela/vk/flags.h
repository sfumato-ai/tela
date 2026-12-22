#pragma once

#include "core/os.h"
#include "core/parse.h"
#include "nn/vk.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace tela::cli::vk_flags {

inline std::string normalize_key(std::string_view raw) {
  std::string out = parse::ascii_lower(raw);
  std::replace(out.begin(), out.end(), '_', '-');
  return out;
}

template <class T>
inline bool read_integer(std::string_view text, T& out) noexcept {
  if (text.empty()) return false;
  std::string_view digits = text;
  if constexpr (std::is_signed_v<T>) {
    if (digits.front() == '-') digits.remove_prefix(1);
  }
  if (digits.empty()) return false;
  for (char c : digits) {
    if (c < '0' || c > '9') return false;
  }
  const auto [stop, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
  return ec == std::errc{} && stop == text.data() + text.size();
}

struct FlagCursor {
  const std::vector<std::string>& args;
  std::string_view cmd;
  std::size_t i = 0;
  bool short_io = false;

  bool done() const noexcept { return i >= args.size(); }

  bool peek() const noexcept {
    if (i >= args.size()) return false;
    const std::string_view a = args[i];
    if (a.starts_with("--") || a == "-h") return false;
    if (short_io && (a == "-o" || a == "-i")) return false;
    return true;
  }

  std::pair<std::string, std::optional<std::string>> next() {
    const std::string raw = args[i++];
    if (short_io && raw == "-o") return {"output", std::nullopt};
    if (short_io && raw == "-i") return {"input", std::nullopt};
    if (raw == "-h") return {"help", std::nullopt};
    if (!raw.starts_with("--") || raw.size() == 2) {
      throw std::runtime_error(std::string(cmd) + ": unexpected argument '" + raw + "'");
    }
    const std::string_view body = std::string_view(raw).substr(2);
    if (const std::size_t eq = body.find('='); eq != std::string_view::npos) {
      return {normalize_key(body.substr(0, eq)), std::string(body.substr(eq + 1))};
    }
    return {normalize_key(body), std::nullopt};
  }

  std::string need(std::string_view key, const std::optional<std::string>& eq) {
    if (eq) return *eq;
    if (!peek()) {
      throw std::runtime_error(std::string(cmd) + ": missing value for --" + std::string(key));
    }
    return args[i++];
  }

  std::string opt(const std::optional<std::string>& eq) {
    if (eq) return *eq;
    return peek() ? args[i++] : std::string("on");
  }

  void require_no_value(std::string_view key, const std::optional<std::string>& eq) const {
    if (eq) {
      throw std::runtime_error(std::string(cmd) + ": --" + std::string(key) + " takes no value, got --" +
                               std::string(key) + "=" + *eq);
    }
  }
};

struct QuantChoice {
  std::string part;
  vk_nn::WeightFormat format = vk_nn::WeightFormat::bf16;
};

inline vk_nn::WeightFormat parse_bare_weight_format(std::string_view raw) {
  const std::string low = parse::ascii_lower(raw);
  if (low == "bf16") return vk_nn::WeightFormat::bf16;
  if (low == "int8" || low == "w8a8") return vk_nn::WeightFormat::int8;
  if (low == "int4" || low == "w4a4" || low == "w4a8" || low == "w4a16") return vk_nn::WeightFormat::int4;
  if (low == "nvfp4" || low == "nvfp4a8") return vk_nn::WeightFormat::nvfp4;
  throw std::invalid_argument("unsupported --quant '" + std::string(raw) +
                              "' (expected <part>=<type> or bf16|int8|int4|w4a4|w4a8|nvfp4|nvfp4a8)");
}

inline QuantChoice parse_quant_spec(std::string_view raw) {
  const std::size_t eq = raw.find('=');
  if (eq == std::string_view::npos) {
    return {"dit", parse_bare_weight_format(raw)};
  }
  if (eq == 0 || eq + 1 >= raw.size() || raw.find('=', eq + 1) != std::string_view::npos) {
    throw std::invalid_argument("quant=" + std::string(raw) + ": wanted <part>=<type>");
  }
  const std::string part = normalize_key(raw.substr(0, eq));
  const std::string type = parse::ascii_lower(raw.substr(eq + 1));
  if (part == "dit") {
    if (type == "bf16") return {"dit", vk_nn::WeightFormat::bf16};
    if (type == "int8") return {"dit", vk_nn::WeightFormat::int8};
    if (type == "w4a4" || type == "w4a8" || type == "int4") return {"dit", vk_nn::WeightFormat::int4};
    if (type == "nvfp4" || type == "nvfp4a8") return {"dit", vk_nn::WeightFormat::nvfp4};
    throw std::invalid_argument("quant=" + std::string(raw) +
                                ": dit must be one of bf16 int8 w4a4 w4a8 nvfp4 nvfp4a8");
  }
  if (part == "text") {
    if (type == "auto" || type == "int8") return {"text", vk_nn::WeightFormat::int8};
    if (type == "bf16") return {"text", vk_nn::WeightFormat::bf16};
    if (type == "int4" || type == "w4a8" || type == "w4a16") return {"text", vk_nn::WeightFormat::int4};
    if (type == "nvfp4" || type == "nvfp4a8") return {"text", vk_nn::WeightFormat::nvfp4};
    throw std::invalid_argument("quant=" + std::string(raw) +
                                ": text must be one of auto int8 int4 w4a8 w4a16 nvfp4 nvfp4a8 bf16");
  }
  if (part == "vae-video-dec") {
    if (type == "int8" || type == "int8:bf16") return {"vae-video-dec", vk_nn::WeightFormat::int8};
    if (type == "fp16" || type == "bf16") return {"vae-video-dec", vk_nn::WeightFormat::bf16};
    if (type == "int4") return {"vae-video-dec", vk_nn::WeightFormat::int4};
    throw std::invalid_argument("quant=" + std::string(raw) + ": vae-video-dec must be int8, int8:bf16, int4, or fp16");
  }
  if (part == "vae-video-enc") {
    if (type == "int8") return {"vae-video-enc", vk_nn::WeightFormat::int8};
    if (type == "fp16" || type == "bf16") return {"vae-video-enc", vk_nn::WeightFormat::bf16};
    throw std::invalid_argument("quant=" + std::string(raw) + ": vae-video-enc must be int8 or fp16");
  }
  if (part == "attn" || part == "attn-dense" || part == "attn-sparse") {
    throw std::runtime_error("--quant " + part + "=... is not yet supported on the Vulkan backend (build with -DTELA_BACKEND=cuda)");
  }
  throw std::invalid_argument("quant=" + std::string(raw) +
                              ": unknown part '" + part +
                              "' (must be one of dit attn attn-dense attn-sparse vae-video-enc vae-video-dec text)");
}

struct ShiftSpec {
  float video = 1.0f;
  float audio = 3.0f;
};

inline ShiftSpec parse_shift_spec(std::string_view raw) {
  const std::vector<std::string_view> parts = parse::split(raw, '/');
  if (parts.size() == 1) {
    const float v = parse::positive<float>("--shift", raw, parts[0]);
    return {v, 3.0f};
  }
  if (parts.size() == 2) {
    return {parse::positive<float>("--shift", raw, parts[0]),
            parse::positive<float>("--shift", raw, parts[1])};
  }
  throw std::runtime_error("render: --shift wanted <float> or <video>/<audio>, got '" + std::string(raw) + "'");
}

inline std::uint64_t random_seed() {
  std::random_device rd;
  const std::uint64_t hi = static_cast<std::uint64_t>(rd());
  const std::uint64_t lo = static_cast<std::uint64_t>(rd());
  const std::uint64_t v = (hi << 32u) ^ lo;
  return v == 0 ? 1ULL : v;
}

inline std::uint64_t parse_seed_spec(std::string_view raw) {
  const std::string low = parse::ascii_lower(parse::trim(raw));
  if (low == "-1" || low == "random") return random_seed();
  std::uint64_t out = 0;
  if (!read_integer(low, out)) {
    throw std::runtime_error("render: --seed must be a non-negative integer, -1, or random, got '" +
                             std::string(raw) + "'");
  }
  return out;
}

inline std::pair<int, int> parse_size_spec(std::string_view raw) {
  const std::string_view trimmed = parse::trim(raw);
  if (trimmed.size() > 2 && parse::ascii_lower(trimmed.substr(trimmed.size() - 2)) == "mp") {
    const double mp = parse::positive<double>("--size", raw, trimmed.substr(0, trimmed.size() - 2));
    const int side = std::max(16, static_cast<int>(std::llround(std::sqrt(mp * 1024.0 * 1024.0) / 16.0)) * 16);
    return {side, side};
  }
  const std::size_t x = trimmed.find_first_of("xX");
  int w = 0, h = 0;
  if (x != std::string_view::npos && trimmed.find_first_of("xX", x + 1) == std::string_view::npos &&
      read_integer(trimmed.substr(0, x), w) && read_integer(trimmed.substr(x + 1), h) && w > 0 && h > 0) {
    return {w, h};
  }
  throw std::runtime_error("render: --size must be <float>mp or WxH, got '" + std::string(raw) + "'");
}

inline std::pair<std::string, int> parse_listen_addr(std::string_view addr) {
  if (addr.empty()) throw std::runtime_error("serve: --listen requires <host:port>");
  std::string host;
  std::string_view port_sv;
  if (addr.front() == '[') {
    const std::size_t close = addr.find(']');
    if (close == std::string_view::npos || close + 2 > addr.size() || addr[close + 1] != ':') {
      throw std::runtime_error("serve: --listen IPv6 address must be [host]:port");
    }
    host = std::string(addr.substr(1, close - 1));
    port_sv = addr.substr(close + 2);
  } else {
    const std::size_t colon = addr.rfind(':');
    if (colon == std::string_view::npos) throw std::runtime_error("serve: --listen requires <host:port>");
    host = std::string(addr.substr(0, colon));
    port_sv = addr.substr(colon + 1);
  }
  if (host.empty()) host = "0.0.0.0";
  int port = 0;
  if (!read_integer(port_sv, port) || port < 0 || port > 65535) {
    throw std::runtime_error("serve: --listen port must be in 0..65535");
  }
  return {std::move(host), port};
}

inline float parse_retention_spec(std::string_view raw) {
  static constexpr std::array<std::pair<std::string_view, float>, 4> k_presets = {{
      {"fully_preserved", 1.0f},
      {"partially_preserved", 0.7f},
      {"attribute_transfer", 0.4f},
      {"weak_reference", 0.15f},
  }};
  const std::string low = parse::ascii_lower(parse::trim(raw));
  for (const auto& [name, val] : k_presets) {
    if (low == name) return val;
  }
  const float val = parse::number<float>("--retention", raw, raw);
  if (!(val >= 0.0f && val <= 1.0f)) {
    throw std::runtime_error("refmod: --retention must be in [0, 1] or a named preset");
  }
  return val;
}

inline std::vector<float> parse_knots_spec(std::string_view raw) {
  std::vector<float> out;
  for (std::string_view tok : parse::split(raw, ',')) {
    out.push_back(parse::number<float>("--knots", raw, parse::trim(tok)));
  }
  if (out.size() < 2) throw std::runtime_error("render: --knots needs at least 2 values");
  if (out.front() > 1.0f || out.back() < 0.0f) throw std::runtime_error("render: --knots must lie in [0, 1]");
  for (std::size_t i = 1; i < out.size(); ++i) {
    if (!(out[i] < out[i - 1])) throw std::runtime_error("render: --knots must strictly decrease");
  }
  return out;
}

inline std::uint64_t parse_keep_int8_blocks_spec(std::string_view raw, int max_blocks = 64) {
  const std::string low = parse::ascii_lower(parse::trim(raw));
  if (low.empty() || low == "none" || low == "off") return 0;
  std::uint64_t mask = 0;
  const int cap = std::clamp(max_blocks, 1, 64);
  for (std::string_view tok : parse::split(low, ',')) {
    const std::string_view t = parse::trim(tok);
    if (t.empty()) continue;
    const std::size_t dash = t.find('-');
    int lo = 0, hi = 0;
    if (dash == std::string_view::npos) {
      lo = hi = parse::number<int>("--keep-int8-blocks", raw, t);
    } else {
      lo = parse::number<int>("--keep-int8-blocks", raw, parse::trim(t.substr(0, dash)));
      hi = parse::number<int>("--keep-int8-blocks", raw, parse::trim(t.substr(dash + 1)));
      if (lo > hi) throw std::runtime_error("--keep-int8-blocks: invalid range");
    }
    if (lo < 0 || hi >= cap) throw std::runtime_error("--keep-int8-blocks: block index out of range");
    for (int b = lo; b <= hi; ++b) mask |= (std::uint64_t{1} << b);
  }
  return mask;
}

inline int seconds_to_h3_frames(double seconds, double fps = 24.0) {
  if (!(seconds > 0.0) || !std::isfinite(seconds)) {
    throw std::runtime_error("render: --seconds must be positive");
  }
  const int raw = std::max(1, static_cast<int>(std::llround(seconds * (fps > 0.0 ? fps : 24.0))));
  if (raw <= 5) return raw == 1 ? 1 : 5;
  const int k = std::max(0, static_cast<int>(std::llround(double(raw - 5) / 17.0)));
  return 17 * k + 5;
}

inline std::filesystem::path find_preset_file(std::string_view name) {
  namespace fs = std::filesystem;
  if (name.empty()) return {};
  std::error_code ec;
  const fs::path literal = parse::path_from_utf8(name);
  if (fs::is_regular_file(literal, ec)) return fs::weakly_canonical(literal, ec);
  const std::string file = name.ends_with(".txt") ? std::string(name) : (std::string(name) + ".txt");
  std::vector<fs::path> dirs;
  if (const fs::path exe = os::executable_dir(); !exe.empty()) {
    for (const char* rel : {"presets", "../presets", "../../presets", "../../native/presets", "../native/presets"}) {
      dirs.push_back(exe / rel);
    }
  }
#ifdef TELA_ASSETS_DIR
  dirs.push_back(parse::path_from_utf8(TELA_ASSETS_DIR) / "../presets");
#endif
  dirs.push_back(fs::current_path(ec) / "native" / "presets");
  dirs.push_back(fs::current_path(ec) / "presets");
  for (const fs::path& d : dirs) {
    const fs::path cand = d / file;
    if (fs::is_regular_file(cand, ec)) return fs::weakly_canonical(cand, ec);
  }
  return {};
}

inline std::vector<std::pair<std::string, std::string>> read_preset_pairs(std::string_view name) {
  const auto path = find_preset_file(name);
  if (path.empty()) throw std::runtime_error("preset '" + std::string(name) + "' not found");
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot read preset " + path.string());
  std::vector<std::pair<std::string, std::string>> out;
  std::string line;
  int ln = 0;
  while (std::getline(in, line)) {
    ++ln;
    if (ln == 1 && line.starts_with("\xEF\xBB\xBF")) line.erase(0, 3);
    const std::string_view sv = parse::trim(line);
    if (sv.empty() || sv.front() == '#') continue;
    const std::size_t eq = sv.find('=');
    const std::string k = normalize_key(eq == std::string_view::npos ? sv : parse::trim(sv.substr(0, eq)));
    const std::string v = (eq == std::string_view::npos) ? std::string("on") : std::string(parse::trim(sv.substr(eq + 1)));
    out.emplace_back(k, v);
  }
  return out;
}

inline std::string strip_refmod_ref_modifiers(std::string_view raw) {
  const std::vector<std::string_view> tokens = parse::split_colon_modifiers(raw);
  if (tokens.empty() || tokens[0].empty()) {
    throw std::runtime_error("refmod: --ref path must not be empty");
  }
  for (std::size_t i = 1; i < tokens.size(); ++i) {
    const std::string low = parse::ascii_lower(tokens[i]);
    if (low == "prompt") {
      throw std::runtime_error("refmod: --ref does not accept :prompt in '" + std::string(raw) + "'");
    }
    if (low.starts_with("w") && low.size() > 1) {
      throw std::runtime_error("refmod: --ref does not accept a :w<spec> window-scope suffix in '" +
                               std::string(raw) + "'");
    }
  }
  return std::string(tokens[0]);
}

template <std::size_t N>
inline bool contains_flag(const std::array<std::string_view, N>& flags, std::string_view key) noexcept {
  for (std::string_view f : flags) {
    if (f == key) return true;
  }
  return false;
}

[[noreturn]] inline void reject_cuda_only_flag(std::string_view cmd, std::string_view key) {
  throw std::runtime_error(std::string(cmd) + ": --" + std::string(key) +
                           " is not yet supported on the Vulkan backend (build with -DTELA_BACKEND=cuda)");
}

inline bool is_cuda_engine_or_model_option(std::string_view key) noexcept {
  static constexpr std::array<std::string_view, 29> k_cuda_only = {
      "act-scales",       "capture-hessians", "control",           "controlnet",       "cuda-graph",
      "dwd-adapter",      "encode-cache",     "hessians",          "latent-upscaler",  "plato-key",
      "preview",          "prompt-refs",      "qkv-chunk",         "ref-cache",        "ref-mask",
      "ref-tokens",       "ref-vlm-drop",     "refiner-residency", "residency",        "reuse",
      "reuse-anchor",     "reuse-blocks",     "reuse-schedule",    "spectral",         "spill-dir",
      "stop-preview",     "swiglu-quant",     "preview-scale",     "window-rope",
  };
  return contains_flag(k_cuda_only, key);
}

inline bool is_cuda_only_quantize_flag(std::string_view key) noexcept {
  static constexpr std::array<std::string_view, 56> k_q_unused = {
      "audio",           "audio-vae",        "canvas",           "cfg",              "decode",
      "denoise",         "dial",             "diff-diffusion",   "dub",              "extend",
      "facefix",         "first-frame",      "gpu-limit",        "guidance",         "guide-megapixels",
      "image-vae",       "keyframe-until",   "knots",            "last-frame",       "mask",
      "megapixels",      "one-shot",         "oneshot",          "pins",             "prefix-noise-aug",
      "preload-codecs",  "preset",           "prompt-neg",       "quant",            "ram-budget",
      "refmod",          "remake",           "reset",            "resume-step",      "sampler",
      "save-request",    "sheet-megapixels", "shift",            "slg",              "snapback",
      "spark",           "spark-min-rows",   "spark-reblock-reuse", "spark-tau",     "spark-topk",
      "spark-warmup",    "step-cache",       "step-cache-alpha", "step-cache-thresh","steps",
      "stop-after-step", "strict-fastpath",  "text-encoder",     "tokenizer",        "upscaler",
      "vae",
  };
  static constexpr std::array<std::string_view, 6> k_q_more = {
      "video-vae", "video-vae-decode", "vram-budget", "window-blend", "window-frames", "window-overlap",
  };
  return is_cuda_engine_or_model_option(key) || contains_flag(k_q_unused, key) || contains_flag(k_q_more, key);
}

inline bool is_cuda_only_refmod_flag(std::string_view key) noexcept {
  static constexpr std::array<std::string_view, 58> k_rm_unused = {
      "audio",           "av-lambda",        "canvas",           "cfg",              "checkpoint",
      "decode",          "denoise",          "dial",             "diff-diffusion",   "dub",
      "extend",          "facefix",          "first-frame",      "format",           "gpu-limit",
      "guidance",        "guide-megapixels", "hadamard",         "image-vae",        "keep-int8-blocks",
      "keyframe-until",  "knots",            "last-frame",       "lora",             "megapixels",
      "one-shot",        "oneshot",          "pins",             "prefix-noise-aug", "preload-codecs",
      "preset",          "prompt-neg",       "quant",            "ram-budget",       "refmod",
      "remake",          "reset",            "resume-step",      "sampler",          "save-request",
      "sheet-megapixels","shift",            "slg",              "snapback",         "spark",
      "spark-min-rows",  "spark-reblock-reuse", "spark-tau",     "spark-topk",       "spark-warmup",
      "step-cache",      "step-cache-alpha", "step-cache-thresh","steps",            "stop-after-step",
      "strict-fastpath", "text-encoder",     "tokenizer",
  };
  static constexpr std::array<std::string_view, 6> k_rm_more = {
      "upscaler", "video-vae-decode", "vram-budget", "window-blend", "window-frames", "window-overlap",
  };
  return is_cuda_engine_or_model_option(key) || contains_flag(k_rm_unused, key) || contains_flag(k_rm_more, key);
}

inline bool is_cuda_only_serve_flag(std::string_view key) noexcept {
  static constexpr std::array<std::string_view, 32> k_sv_unused = {
      "av-lambda",       "canvas",           "decode",           "denoise",          "dial",
      "diff-diffusion",  "dub",              "extend",           "facefix",          "first-frame",
      "format",          "guide-megapixels", "hadamard",         "keep-int8-blocks", "keyframe-until",
      "last-frame",      "mask",             "megapixels",       "one-shot",         "oneshot",
      "pins",            "prefix-noise-aug", "remake",           "reset",            "resume-step",
      "save-request",    "sheet-megapixels", "snapback",         "stop-after-step",  "upscaler",
      "window-blend",    "window-frames",
  };
  return is_cuda_engine_or_model_option(key) || contains_flag(k_sv_unused, key) || key == "window-overlap";
}

inline bool is_cuda_only_render_flag(std::string_view key) noexcept {
  static constexpr std::array<std::string_view, 4> k_r_unused = {
      "av-lambda", "format", "hadamard", "keep-int8-blocks",
  };
  return is_cuda_engine_or_model_option(key) || contains_flag(k_r_unused, key);
}

}
