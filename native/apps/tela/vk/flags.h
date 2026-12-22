#pragma once

#include "core/parse.h"
#include "nn/vk.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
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
  if (part == "attn" || part == "attn-dense" || part == "attn-sparse" ||
      part == "vae-video-enc" || part == "vae-video-dec") {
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
  static constexpr std::array<std::string_view, 83> k_opts = {
      "act-scales",       "audio",            "audio-vae",        "av-lambda",        "canvas",
      "capture-hessians", "cfg",              "checkpoint",       "control",          "controlnet",
      "cuda-graph",       "decode",           "denoise",          "device",           "dial",
      "diff-diffusion",   "dub",              "dwd-adapter",      "encode-cache",     "extend",
      "facefix",          "first-frame",      "format",           "gpu-limit",        "guidance",
      "guide-megapixels", "hadamard",         "hessians",         "image-vae",        "keep-int8-blocks",
      "keyframe-until",   "knots",            "last-frame",       "latent-upscaler",  "lora",
      "mask",             "megapixels",       "models",           "one-shot",         "oneshot",
      "pins",             "plato-key",        "prefix-noise-aug", "preload-codecs",   "preset",
      "preview",          "prompt-neg",       "prompt-refs",      "qkv-chunk",        "quant",
      "ram-budget",       "ref-cache",        "ref-mask",         "ref-tokens",       "ref-vlm-drop",
      "refiner-residency","refmod",           "remake",           "reset",            "residency",
      "resume-step",      "reuse",            "reuse-anchor",     "reuse-blocks",     "reuse-schedule",
      "sampler",          "save-request",     "sheet-megapixels", "shift",            "slg",
      "snapback",         "spark",            "spark-min-rows",   "spark-reblock-reuse", "spark-tau",
      "spark-topk",       "spark-warmup",     "spectral",         "spill-dir",        "step-cache",
      "step-cache-alpha", "step-cache-thresh","steps",
  };
  static constexpr std::array<std::string_view, 14> k_more = {
      "stop-after-step", "stop-preview",   "strict-fastpath", "swiglu-quant", "text-encoder",
      "tokenizer",       "upscaler",       "vae",             "video-vae",    "video-vae-decode",
      "vram-budget",     "window-blend",   "window-frames",   "window-overlap",
  };
  return key == "window-rope" || contains_flag(k_opts, key) || contains_flag(k_more, key);
}

inline bool is_cuda_only_quantize_flag(std::string_view key) noexcept {
  return is_cuda_engine_or_model_option(key);
}

inline bool is_cuda_only_refmod_flag(std::string_view key) noexcept {
  static constexpr std::array<std::string_view, 4> k_flags = {
      "frames", "mask", "max-seconds", "size",
  };
  return contains_flag(k_flags, key) || is_cuda_engine_or_model_option(key);
}

inline bool is_cuda_only_serve_flag(std::string_view key) noexcept {
  static constexpr std::array<std::string_view, 15> k_flags = {
      "allow-legacy-render", "allow-local-paths", "cors-origin", "crf",         "idle-unload-seconds",
      "job-ttl-s",           "log-format",        "max-body-mb", "max-queue",   "max-work-mb",
      "pix-fmt",             "start-free",        "video-codec", "video-preset","work-dir",
  };
  return contains_flag(k_flags, key) || is_cuda_engine_or_model_option(key);
}

inline bool is_cuda_only_render_flag(std::string_view key) noexcept {
  static constexpr std::array<std::string_view, 20> k_cli = {
      "crf",        "dry-run",      "explain",     "from",          "guide",
      "guides",     "input",        "metadata",    "name",          "pix-fmt",
      "preview-scale", "prompt-neg", "ref",        "request",       "seconds",
      "sheet",      "shots",        "stop-preview","video-codec",   "video-preset",
  };
  return contains_flag(k_cli, key) || is_cuda_engine_or_model_option(key);
}

}
