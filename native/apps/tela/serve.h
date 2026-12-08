#pragma once

#include "core/os.h"
#include "core/parse.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "h3/engine.h"
#include "output_name.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace h3::cli {

using parse::ascii_lower;

inline constexpr std::size_t k_max_video_jobs = 64;
inline constexpr std::size_t k_max_image_artifacts = 32;
inline constexpr int k_default_video_fps = 24;

struct ServeConfig {
  std::string host = "127.0.0.1";
  int port = 8765, device = 0;
  std::vector<std::string> engine_options;
  engine::VideoEncodeOptions video_encode{};
};

struct HttpRequest {
  std::string method, path, content_type, host, body;
  std::size_t content_length = 0;
  bool has_content_length = false;
};

struct HttpResponse {
  int status = 200;
  std::string content_type = "application/json";
  std::vector<std::pair<std::string, std::string>> headers;
  std::string body;
  std::filesystem::path file_path;
};

struct BadRequest : std::runtime_error {
  BadRequest(const std::string& message, std::optional<std::string> param_in = std::nullopt, int status_in = 400)
      : std::runtime_error(message), param(std::move(param_in)), status(status_in) {}

  std::optional<std::string> param;
  int status = 400;
};

struct RenderJob {
  std::vector<std::string> refs, options;
  std::string prompt, prompt_neg, size, audio, sampler, out, model;
  float cfg = 0.0f;
  int width = 0, height = 0, frames = 0;
  std::uint64_t seed = 0;
  std::optional<int> crf;
  std::optional<std::string> pix_fmt;
};

struct RenderResult {
  std::string out;
  double wall_ms = 0, dit_ms = 0, encode_ms = 0, pack_ms = 0, restore_ms = 0, sample_ms = 0, decode_ms = 0, io_ms = 0;
  bool cache_hit = false;
  int frames = 0, width = 0, height = 0, audio_samples = 0, audio_rate = 0;
};

using ProgressFn = std::function<void(int)>;

struct RenderBackend {
  std::function<RenderResult(const RenderJob&, const ProgressFn&)> render;
  std::function<std::pair<std::uint64_t, std::uint64_t>()> free_vram;
  std::function<std::pair<std::uint64_t, std::uint64_t>()> vram_mb;
  std::function<nlohmann::json()> list_models;
  std::function<std::optional<engine::ModelSpec>(std::string_view)> resolve_spec;
  std::function<void(std::string_view)> warn_sink;
  std::string gpu_name = "CUDA GPU";
  std::string default_model = "tela";
  std::filesystem::path models_dir;
  std::vector<parse::ModelRoot> model_roots;
  std::filesystem::path work_dir;
  bool preload_codecs = true;
};

struct ServeOptionPolicy {
  std::vector<std::string> global_options;
  std::vector<std::string> startup_family_options;
  std::vector<std::string> auto_preset_options;
  std::string startup_checkpoint;
  std::string startup_family;
};

inline bool has_option_key(std::span<const std::string> opts, std::string_view key) {
  return std::any_of(opts.begin(), opts.end(), [&](const std::string& o) {
    return parse::split_pair(o, true).key == key;
  });
}

inline void partition_startup_options(std::span<const std::string> engine_options, ServeOptionPolicy& policy,
                                      const std::filesystem::path& default_preset = {}) {
  policy.global_options.clear();
  policy.startup_family_options.clear();
  policy.auto_preset_options.clear();

  std::size_t scan_from = 0;
  for (std::size_t i = 0; i < engine_options.size(); ++i)
    if (parse::split_pair(engine_options[i], true).key == "reset") scan_from = i + 1;
  bool has_preset_or_ckpt = false;
  for (std::size_t i = scan_from; i < engine_options.size(); ++i) {
    const std::string_view k = parse::split_pair(engine_options[i], true).key;
    if (k == "preset" || k == "checkpoint") { has_preset_or_ckpt = true; break; }
  }
  if (!has_preset_or_ckpt && !default_preset.empty()) {
    for (const auto& [_, pair] : engine::read_preset_lines(default_preset.string())) {
      if (parse::split_pair(pair, true).key != "checkpoint") policy.auto_preset_options.push_back(pair);
    }
  }

  std::vector<std::string_view> views(engine_options.begin(), engine_options.end());
  const engine::Options parsed = engine::parse(views);
  for (const std::string& o : parsed.extra) {
    const auto [k, v, has_eq] = parse::split_pair(o, true);
    if (k == "lora" && has_eq) {
      const std::string low = ascii_lower(v);
      if (low == "none" || low == "off") {
        std::erase_if(policy.startup_family_options,
                      [](const std::string& prev) { return parse::split_pair(prev, true).key == "lora"; });
        continue;
      }
    }
    policy.startup_family_options.push_back(o);
  }

  for (const engine::OptionEvent& ev : parsed.history) {
    if (ev.kind != engine::OptionEvent::Kind::pair) continue;
    const auto [k, v, has_eq] = parse::split_pair(ev.text, true);
    if (k == "checkpoint" || !engine::is_engine_option_key(k)) continue;
    if (k == "quant" && has_eq) {
      const std::string part = ascii_lower(v.substr(0, v.find('=')));
      if (part != "dit" && part != "attn" && part != "attn-dense" && part != "attn-sparse" && part != "text")
        continue;
    }
    if (k == "lora" && has_eq && ascii_lower(v).ends_with(":ref")) continue;
    policy.global_options.push_back(ev.text);
  }
  if (!parsed.has_explicit_preload_codecs)
    policy.global_options.insert(policy.global_options.begin(), "preload-codecs=on");
}

inline std::vector<std::string> build_effective_options(
    const ServeOptionPolicy& policy, const std::string& resolved_ckpt, const std::string& target_family,
    std::span<const std::string> job_opts) {
  const bool use_auto_preset =
      !policy.auto_preset_options.empty() &&
      (policy.startup_checkpoint.empty() || resolved_ckpt == policy.startup_checkpoint) &&
      !has_option_key(job_opts, "preset");
  std::vector<std::string> eff;
  eff.reserve(policy.global_options.size() + policy.auto_preset_options.size() +
              policy.startup_family_options.size() + job_opts.size() + 1);
  std::size_t g_start = 0;
  if (!policy.global_options.empty() && policy.global_options.front() == "preload-codecs=on") {
    eff.push_back(policy.global_options.front());
    g_start = 1;
  }
  if (use_auto_preset) {
    eff.insert(eff.end(), policy.auto_preset_options.begin(), policy.auto_preset_options.end());
  }
  eff.insert(eff.end(), policy.global_options.begin() + static_cast<std::ptrdiff_t>(g_start),
             policy.global_options.end());
  const bool has_job_ckpt = has_option_key(job_opts, "checkpoint");
  if (!resolved_ckpt.empty() && !has_job_ckpt) eff.push_back("checkpoint=" + resolved_ckpt);
  if (!target_family.empty() && target_family == policy.startup_family) {
    eff.insert(eff.end(), policy.startup_family_options.begin(), policy.startup_family_options.end());
  }
  for (const std::string& o : job_opts) {
    if (parse::split_pair(o, true).key == "checkpoint") continue;
    eff.push_back(o);
  }
  if (!resolved_ckpt.empty() && has_job_ckpt) eff.push_back("checkpoint=" + resolved_ckpt);
  return eff;
}

struct SizeSpec { bool is_wh = false; double mp = 0; std::string mp_text; int w = 0, h = 0; };
struct MediaRef { std::filesystem::path path; double mp = 0; std::uint64_t window_mask = 0; };
using SheetRef = MediaRef;
using GuideRef = MediaRef;
enum class RefKind : std::uint8_t { image, video, audio };
struct ParsedRef { RefKind kind = RefKind::image; std::filesystem::path path; double mp = 0; std::uint64_t window_mask = 0; };

struct MultipartPart {
  std::string name, filename, content_type, data;
};

struct OwnedOutput {
  std::vector<std::uint8_t> frames;
  std::vector<float> audio;
  h3_outputs meta{};
  h3_outputs view() const {
    h3_outputs v = meta;
    v.frames = frames.empty() ? nullptr : frames.data();
    v.audio = audio.empty() ? nullptr : audio.data();
    v.audio_samples = int(audio.size() / 2);
    return v;
  }
};

struct ScopedTempFiles {
  std::vector<std::filesystem::path> paths;
  ScopedTempFiles() = default;
  ~ScopedTempFiles() noexcept { clear(); }
  ScopedTempFiles(const ScopedTempFiles&) = delete;
  ScopedTempFiles& operator=(const ScopedTempFiles&) = delete;
  ScopedTempFiles(ScopedTempFiles&& o) noexcept : paths(std::move(o.paths)) { o.paths.clear(); }
  ScopedTempFiles& operator=(ScopedTempFiles&& o) noexcept {
    if (this != &o) { clear(); paths = std::move(o.paths); o.paths.clear(); }
    return *this;
  }
  void clear() noexcept {
    for (const auto& p : paths) {
      std::error_code ec;
      std::filesystem::remove(p, ec);
    }
    paths.clear();
  }
};

inline std::uint64_t random_seed() {
  std::random_device rd;
  return std::uniform_int_distribution<std::uint32_t>(1u, 0xFFFFFFFFu)(rd);
}

inline std::int64_t unix_now() noexcept { return static_cast<std::int64_t>(std::time(nullptr)); }

inline const char* http_reason(int status) noexcept {
  switch (status) {
    case 200: return "OK";
    case 202: return "Accepted";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 409: return "Conflict";
    case 413: return "Payload Too Large";
    case 503: return "Service Unavailable";
    default: return "Internal Server Error";
  }
}

inline nlohmann::json openai_error(int status, std::string_view message,
                                   const std::optional<std::string>& param = std::nullopt) {
  const char* kind = status == 400 ? "invalid_request_error"
                     : status == 404 ? "not_found_error"
                     : status == 409 ? "conflict_error"
                     : status == 503 ? "server_busy"
                                     : "server_error";
  return {{"error", {{"message", message}, {"type", kind},
                     {"param", param ? nlohmann::json(*param) : nlohmann::json(nullptr)},
                     {"code", status}}}};
}

inline HttpResponse json_response(int status, const nlohmann::json& body,
                                  std::vector<std::pair<std::string, std::string>> headers = {}) {
  return HttpResponse{status, "application/json", std::move(headers), body.dump(), {}};
}

inline std::string format_http_head(const HttpResponse& res, std::size_t body_bytes) {
  std::string out = "HTTP/1.1 " + std::to_string(res.status) + " " + http_reason(res.status) +
                    "\r\nContent-Type: " + res.content_type +
                    "\r\nContent-Length: " + std::to_string(body_bytes) + "\r\n";
  for (const auto& [k, v] : res.headers) out += k + ": " + v + "\r\n";
  out += "Connection: close\r\n\r\n";
  return out;
}

inline bool is_audio_mode_word(std::string_view value) {
  const std::string l = ascii_lower(value);
  return l == "forced" || l == "generate" || l == "none";
}

template <class T>
inline bool read_integer(std::string_view text, T& out) {
  if (text.empty()) return false;
  std::string_view digits = text;
  if constexpr (std::is_signed_v<T>) if (digits.front() == '-') digits.remove_prefix(1);
  if (digits.empty() || !std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; })) return false;
  const auto [stop, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
  return ec == std::errc{} && stop == text.data() + text.size();
}

inline std::optional<SizeSpec> parse_size(std::string_view text) {
  if (text.size() > 2 && ascii_lower(text.substr(text.size() - 2)) == "mp") {
    const std::string_view num = text.substr(0, text.size() - 2);
    std::string_view s = (!num.empty() && num.front() == '-') ? num.substr(1) : num;
    bool has_digit = false, has_dot = false;
    for (char c : s) {
      if (c >= '0' && c <= '9') has_digit = true;
      else if (c == '.' && !has_dot) has_dot = true;
      else return std::nullopt;
    }
    double val = 0;
    const auto [stop, ec] = std::from_chars(num.data(), num.data() + num.size(), val);
    if (!has_digit || ec != std::errc{} || stop != num.data() + num.size() || !std::isfinite(val)) return std::nullopt;
    return SizeSpec{false, val, std::string(num), 0, 0};
  }
  const std::size_t x = text.find_first_of("xX");
  if (x != std::string_view::npos && text.find_first_of("xX", x + 1) == std::string_view::npos) {
    int w = 0, h = 0;
    if (read_integer(text.substr(0, x), w) && read_integer(text.substr(x + 1), h)) return SizeSpec{true, 0, {}, w, h};
  }
  return std::nullopt;
}

inline std::optional<RefKind> classify_media_ext(std::string_view ext) noexcept {
  static constexpr std::string_view k_img[] = {".png", ".jpg", ".jpeg", ".webp", ".bmp"};
  static constexpr std::string_view k_vid[] = {".mp4", ".mov", ".mkv", ".webm", ".avi"};
  static constexpr std::string_view k_aud[] = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"};
  auto in = [&](auto& xs) { return std::find(std::begin(xs), std::end(xs), ext) != std::end(xs); };
  if (in(k_img)) return RefKind::image;
  if (in(k_vid)) return RefKind::video;
  if (in(k_aud)) return RefKind::audio;
  return std::nullopt;
}

inline std::uint64_t parse_window_scope(std::string_view text, const std::string& full_spec) {
  auto bad = [&](std::string_view reason) -> std::uint64_t {
    throw std::runtime_error("--ref window scope ':" + std::string(text) + "' in '" + full_spec + "': " + std::string(reason));
  };
  if (text.size() < 2 || (text[0] != 'w' && text[0] != 'W'))
    return bad("expected :w<n>, :w<a>-<b>, or :w<a>,<b>");
  std::uint64_t mask = 0;
  for (std::string_view rest = text.substr(1);;) {
    const std::size_t comma = rest.find(',');
    const std::string_view item = rest.substr(0, comma);
    const std::size_t dash = item.find('-');
    int lo = -1, hi = -1;
    const bool ok = dash == std::string_view::npos
                        ? (read_integer(item, lo) && (hi = lo, true))
                        : (read_integer(item.substr(0, dash), lo) && read_integer(item.substr(dash + 1), hi));
    if (!ok || lo < 0 || hi < lo || hi >= 64) return bad("indices must satisfy 0 <= start <= end <= 63");
    for (int i = lo; i <= hi; ++i) mask |= std::uint64_t(1) << i;
    if (comma == std::string_view::npos) return mask;
    rest.remove_prefix(comma + 1);
  }
}

inline ParsedRef parse_ref_spec(const std::string& spec) {
  std::string path_str = spec;
  std::optional<SizeSpec> size;
  std::uint64_t window_mask = 0;
  const std::size_t sep = spec.find_last_of("/\\");
  while (true) {
    const std::size_t colon = path_str.rfind(':');
    if (colon == std::string::npos || (sep != std::string::npos && colon <= sep)) break;
    const std::string_view suffix = std::string_view(path_str).substr(colon + 1);
    if (const std::optional<SizeSpec> parsed_sz = parse_size(suffix)) {
      if (size) throw std::runtime_error("--ref specifies duplicate size suffix in '" + spec + "'");
      size = *parsed_sz;
      path_str.erase(colon);
      continue;
    }
    if (!suffix.empty() && (suffix[0] == 'w' || suffix[0] == 'W') && suffix.find('.') == std::string_view::npos) {
      if (window_mask != 0) throw std::runtime_error("--ref specifies duplicate window scope in '" + spec + "'");
      window_mask = parse_window_scope(suffix, spec);
      path_str.erase(colon);
      continue;
    }
    break;
  }
  if (path_str.empty()) throw std::runtime_error("--ref is missing a file path in '" + spec + "'");
  const std::filesystem::path path(path_str);
  const std::string ext = ascii_lower(path.extension().string());
  const auto kind = classify_media_ext(ext);
  if (!kind) {
    throw std::runtime_error(
        "unsupported --ref extension '" + ext + "' for '" + path_str +
        "' (supported: images .png .jpg .jpeg .webp .bmp; video .mp4 .mov .mkv .webm .avi; audio .wav .mp3 .flac .ogg .m4a)");
  }
  if (*kind == RefKind::image) {
    double mp = 0;
    if (size) {
      if (!size->is_wh) {
        if (size->mp <= 0) throw std::runtime_error("--ref image size must be positive, got '" + spec + "'");
        mp = size->mp;
      } else {
        if (size->w <= 0 || size->h <= 0)
          throw std::runtime_error("--ref image dimensions must be positive, got '" + spec + "'");
        mp = double(size->w) * size->h / (1024.0 * 1024.0);
      }
    }
    return {RefKind::image, path, mp, window_mask};
  }
  if (*kind == RefKind::video) {
    if (size && size->is_wh) throw std::runtime_error("--ref video size must be <float>mp, got '" + spec + "'");
    if (size && size->mp <= 0) throw std::runtime_error("--ref video size must be positive, got '" + spec + "'");
    return {RefKind::video, path, size ? size->mp : 0.0, window_mask};
  }
  if (size) throw std::runtime_error("--ref audio does not take a :<size> suffix, got '" + spec + "'");
  if (window_mask != 0) throw std::runtime_error("--ref audio does not take a :w<spec> suffix, got '" + spec + "'");
  return {RefKind::audio, path, 0, 0};
}

struct RefBundle {
  std::vector<SheetRef> sheets;
  std::vector<GuideRef> guides;
  std::vector<std::filesystem::path> audios;

  void add(const std::string& spec) {
    const ParsedRef r = parse_ref_spec(spec);
    if (r.kind == RefKind::image) sheets.push_back({r.path, r.mp, r.window_mask});
    else if (r.kind == RefKind::video) guides.push_back({r.path, r.mp, r.window_mask});
    else audios.push_back(r.path);
  }
};

inline void apply_size_spec(const std::string& value, int& width, int& height, std::vector<std::string>& options,
                            const char* label = "--size") {
  const std::optional<SizeSpec> sz = parse_size(value);
  if (!sz) throw std::runtime_error(std::string(label) + " must be <float>mp or <int>x<int>, got '" + value + "'");
  if (!sz->is_wh) {
    if (sz->mp <= 0) throw std::runtime_error(std::string(label) + " megapixels must be positive, got '" + value + "'");
    width = height = 0;
    options.push_back("megapixels=" + sz->mp_text);
  } else {
    if (sz->w <= 0 || sz->h <= 0)
      throw std::runtime_error(std::string(label) + " dimensions must be positive, got '" + value + "'");
    width = sz->w, height = sz->h;
  }
}

inline std::string resolve_prompt_text(const std::string& value) {
  constexpr std::size_t k_max_prompt_bytes = 1u << 20;
  auto read_file = [&](const std::filesystem::path& file) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file, ec))
      throw std::runtime_error("cannot read " + file.string() + " (not a regular file)");
    if (const auto sz = std::filesystem::file_size(file, ec); !ec && sz > k_max_prompt_bytes)
      throw std::runtime_error("prompt file exceeds 1 MiB limit: " + file.string());
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + file.string());
    std::string text(k_max_prompt_bytes + 1, '\0');
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    const auto got = static_cast<std::size_t>(in.gcount());
    if (got > k_max_prompt_bytes) throw std::runtime_error("prompt file exceeds 1 MiB limit: " + file.string());
    text.resize(got);
    const auto end = text.find_last_not_of(" \t\r\n");
    if (end == std::string::npos) text.clear();
    else text.erase(end + 1);
    return text;
  };
  if (!value.empty() && value.front() == '@') {
    if (value.size() == 1) throw std::runtime_error("--prompt '@' is missing a file path");
    return read_file(std::filesystem::path(value.substr(1)));
  }
  std::error_code ec;
  return std::filesystem::is_regular_file(std::filesystem::path(value), ec) ? read_file(std::filesystem::path(value)) : value;
}

inline bool is_image_output_ext(const std::filesystem::path& path) {
  return output_name::detail::is_image_ext(path.extension().string());
}

inline bool serves_preloaded_codecs(const std::vector<std::string>& engine_options) {
  for (auto opt = engine_options.rbegin(); opt != engine_options.rend(); ++opt) {
    const auto [key, value, has_eq] = parse::split_pair(*opt, true);
    if (has_eq && key == "preload-codecs") return !(value == "off" || value == "0" || value == "false");
  }
  return true;
}

inline void write_output_media(const h3_outputs& outputs, const std::filesystem::path& path,
                               const engine::VideoEncodeOptions& encode = {}, double fps = 24.0) {
  if (is_image_output_ext(path)) engine::write_image(outputs, path);
  else engine::write_clip(outputs, path, encode, fps);
}

inline std::vector<engine::Clip> read_clips_parallel(std::span<const GuideRef> guides, int max_clip_frames) {
  std::vector<engine::Clip> out;
  out.reserve(guides.size());
  if (guides.size() <= 1) {
    for (const GuideRef& g : guides) out.push_back(engine::read_clip(g.path, max_clip_frames));
    return out;
  }
  std::vector<std::future<engine::Clip>> futs;
  futs.reserve(guides.size());
  for (const GuideRef& g : guides) {
    futs.push_back(std::async(std::launch::async, [path = g.path, max_clip_frames] {
      return engine::read_clip(path, max_clip_frames);
    }));
  }
  for (auto& fut : futs) out.push_back(fut.get());
  return out;
}

inline std::vector<h3_picture> make_sheet_views(std::span<const engine::Picture> pics,
                                                std::span<const SheetRef> refs) {
  std::vector<h3_picture> views;
  views.reserve(pics.size());
  for (std::size_t i = 0; i < pics.size(); ++i)
    views.push_back({pics[i].rgb.data(), pics[i].width, pics[i].height,
                     i < refs.size() ? refs[i].mp : 0.0, i < refs.size() ? refs[i].window_mask : 0});
  return views;
}

inline std::vector<h3_video> make_guide_views(std::span<const engine::Clip> clips,
                                              std::span<const GuideRef> refs = {}) {
  std::vector<h3_video> views;
  views.reserve(clips.size());
  for (std::size_t i = 0; i < clips.size(); ++i) {
    const engine::Clip& c = clips[i];
    if (c.frames.empty() || c.count <= 0) continue;
    const double mp = i < refs.size() ? refs[i].mp : 0.0;
    const std::uint64_t mask = i < refs.size() ? refs[i].window_mask : 0;
    views.push_back(h3_video{
        c.frames.data(), c.count, c.width, c.height, 24.f, mp,
        c.audio.empty() ? nullptr : c.audio.data(),
        int(c.audio.size() / 2), c.audio_rate, c.audio.empty() ? 0 : 2, mask,
    });
  }
  return views;
}

inline RefBundle parse_refs(const std::vector<std::string>& refs) {
  RefBundle out;
  for (const std::string& spec : refs) out.add(spec);
  return out;
}

inline std::vector<h3_audio_ref> make_audio_views(std::span<const engine::Pcm> sounds) {
  std::vector<h3_audio_ref> views;
  views.reserve(sounds.size());
  for (const engine::Pcm& s : sounds)
    if (!s.samples.empty()) views.push_back(h3_audio_ref{s.samples.data(), int(s.samples.size() / 2), s.rate, 2});
  return views;
}

struct LoadedRefs {
  std::vector<engine::Picture> sheets;
  std::vector<engine::Clip> clips;
  std::vector<engine::Pcm> sounds;
  std::vector<h3_picture> sheet_views;
  std::vector<h3_video> guide_views;
  std::vector<h3_audio_ref> audio_views;
};

inline LoadedRefs load_refs(const RefBundle& refs, int max_clip_frames) {
  LoadedRefs out;
  out.sheets.reserve(refs.sheets.size());
  for (const SheetRef& s : refs.sheets) out.sheets.push_back(engine::read_picture(s.path));
  out.sheet_views = make_sheet_views(out.sheets, refs.sheets);
  out.clips = read_clips_parallel(refs.guides, max_clip_frames);
  out.guide_views = make_guide_views(out.clips, refs.guides);
  out.sounds.reserve(refs.audios.size());
  for (const std::filesystem::path& p : refs.audios) out.sounds.push_back(engine::read_pcm(p));
  out.audio_views = make_audio_views(out.sounds);
  return out;
}

inline LoadedRefs load_render_refs(const RefBundle& refs, int frames) {
  try {
    return load_refs(refs, frames > 0 ? frames + 32 : 0);
  } catch (const BadRequest&) {
    throw;
  } catch (const std::exception& e) {
    throw BadRequest(e.what(), "refs");
  }
}

inline void check_audio_ref_mode(std::size_t audio_ref_count, std::span<const std::string> opts) {
  if (audio_ref_count <= 1) return;
  bool is_forced = false;
  for (const std::string& o : opts) {
    const auto [k, v, has_eq] = parse::split_pair(o, true);
    if (has_eq && k == "audio" && is_audio_mode_word(v)) is_forced = ascii_lower(v) == "forced";
  }
  if (is_forced)
    throw std::runtime_error("forced audio takes a single soundtrack, got " + std::to_string(audio_ref_count) +
                             " audio refs; pass --audio generate for multiple voice refs");
}

inline h3_inputs build_inputs(std::span<const h3_video> guide_views, std::span<const h3_picture> sheet_views,
                              std::span<const h3_audio_ref> audio_views, const std::string& prompt,
                              int width, int height, int frames, std::uint64_t seed,
                              const std::string& prompt_neg = {}, float cfg_scale = 0.0f) {
  h3_inputs in{};
  if (!guide_views.empty()) {
    in.guides = guide_views.data();
    in.guide_count = int(guide_views.size());
  }
  if (!sheet_views.empty()) {
    in.sheet = sheet_views[0].rgb, in.sheet_width = sheet_views[0].width, in.sheet_height = sheet_views[0].height;
    in.sheets = sheet_views.data(), in.sheet_count = int(sheet_views.size());
  }
  if (!audio_views.empty()) {
    if (audio_views.size() == 1) {
      in.audio = audio_views[0].pcm, in.audio_samples = audio_views[0].samples;
      in.audio_rate = audio_views[0].rate, in.audio_channels = audio_views[0].channels;
    }
    in.audio_refs = audio_views.data(), in.audio_ref_count = int(audio_views.size());
  }
  in.prompt = prompt.c_str(), in.prompt_neg = prompt_neg.empty() ? nullptr : prompt_neg.c_str(), in.cfg_scale = cfg_scale;
  in.width = width, in.height = height, in.frames = frames, in.seed = seed;
  return in;
}

inline OwnedOutput copy_output(const h3_outputs& out) {
  OwnedOutput owned;
  const std::size_t fbytes = std::size_t(out.frame_count) * out.width * out.height * 3;
  if (out.frames && fbytes > 0) owned.frames.assign(out.frames, out.frames + fbytes);
  if (out.audio && out.audio_samples > 0) owned.audio.assign(out.audio, out.audio + std::size_t(out.audio_samples) * 2);
  owned.meta = out;
  return owned;
}

inline std::pair<std::string, int> parse_listen_addr(std::string_view spec) {
  if (spec.empty()) throw std::runtime_error("--listen is empty");
  std::string host = "127.0.0.1";
  std::string_view port_sv = spec;
  if (const std::size_t colon = spec.rfind(':'); colon != std::string_view::npos) {
    if (const std::string_view h = spec.substr(0, colon); !h.empty()) host = std::string(h);
    port_sv = spec.substr(colon + 1);
  }
  int port = 0;
  if (port_sv.empty() || !read_integer(port_sv, port) || port <= 0 || port > 65535)
    throw std::runtime_error("--listen port must be in 1..65535, got '" + std::string(spec) + "'");
  return {host, port};
}

namespace base64 {

inline std::string encode(std::string_view raw) {
  static constexpr char k_tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((raw.size() + 2) / 3) * 4);
  for (std::size_t i = 0; i < raw.size(); i += 3) {
    const std::uint32_t a = static_cast<unsigned char>(raw[i]);
    const std::uint32_t b = (i + 1 < raw.size()) ? static_cast<unsigned char>(raw[i + 1]) : 0u;
    const std::uint32_t c = (i + 2 < raw.size()) ? static_cast<unsigned char>(raw[i + 2]) : 0u;
    const std::uint32_t triple = (a << 16) | (b << 8) | c;
    out.push_back(k_tbl[(triple >> 18) & 0x3Fu]);
    out.push_back(k_tbl[(triple >> 12) & 0x3Fu]);
    out.push_back((i + 1 < raw.size()) ? k_tbl[(triple >> 6) & 0x3Fu] : '=');
    out.push_back((i + 2 < raw.size()) ? k_tbl[triple & 0x3Fu] : '=');
  }
  return out;
}

inline std::string decode(std::string_view encoded) {
  std::string out;
  out.reserve((encoded.size() / 4) * 3);
  int val = 0, valb = -8;
  bool seen_pad = false;
  for (unsigned char c : encoded) {
    if (c == ' ' || c == '\r' || c == '\n' || c == '\t') continue;
    if (c == '=') { seen_pad = true; continue; }
    if (seen_pad) throw BadRequest("invalid base64 padding", "image");
    int d = -1;
    if (c >= 'A' && c <= 'Z') d = c - 'A';
    else if (c >= 'a' && c <= 'z') d = c - 'a' + 26;
    else if (c >= '0' && c <= '9') d = c - '0' + 52;
    else if (c == '+' || c == '-') d = 62;
    else if (c == '/' || c == '_') d = 63;
    else throw BadRequest("invalid base64 character", "image");
    val = (val << 6) | d;
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<char>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  if (out.empty() && !encoded.empty()) throw BadRequest("empty base64 payload", "image");
  return out;
}

}

inline std::string sniff_image_ext(std::string_view bytes, std::string_view hint = {}) {
  if (bytes.size() >= 8 && std::memcmp(bytes.data(), "\x89PNG\r\n\x1a\n", 8) == 0) return ".png";
  if (bytes.size() >= 3 && static_cast<unsigned char>(bytes[0]) == 0xFF &&
      static_cast<unsigned char>(bytes[1]) == 0xD8 && static_cast<unsigned char>(bytes[2]) == 0xFF) return ".jpg";
  if (bytes.size() >= 12 && bytes.substr(0, 4) == "RIFF" && bytes.substr(8, 4) == "WEBP") return ".webp";
  if (bytes.size() >= 12 && bytes.substr(0, 4) == "RIFF" && bytes.substr(8, 4) == "AVI ") return ".avi";
  if (bytes.size() >= 12 && bytes.substr(0, 4) == "RIFF" && bytes.substr(8, 4) == "WAVE") return ".wav";
  if (bytes.size() >= 12 && bytes.substr(4, 4) == "ftyp")
    return bytes.substr(8, 2) == "qt" ? ".mov" : ".mp4";
  if (bytes.size() >= 4 && bytes.substr(0, 4) == "fLaC") return ".flac";
  if (bytes.size() >= 4 && bytes.substr(0, 4) == "OggS") return ".ogg";
  if (bytes.size() >= 2 && bytes.substr(0, 2) == "BM") return ".bmp";
  if (!hint.empty()) {
    const std::string ext = ascii_lower(std::filesystem::path(hint).extension().string());
    if (classify_media_ext(ext).has_value()) return ext == ".jpeg" ? std::string(".jpg") : ext;
  }
  return ".png";
}

inline void write_binary_file(const std::filesystem::path& path, std::string_view data) {
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  std::FILE* fp = os::open_file_write(path);
  if (!fp) throw std::runtime_error("cannot write " + path.string());
  const bool ok = data.empty() || std::fwrite(data.data(), 1, data.size(), fp) == data.size();
  const bool closed = std::fclose(fp) == 0;
  if (!ok || !closed) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
    throw std::runtime_error("failed writing " + path.string());
  }
}

inline std::string read_binary_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot read " + path.string());
  const auto sz = in.tellg();
  if (sz < 0) throw std::runtime_error("cannot stat " + path.string());
  std::string out(static_cast<std::size_t>(sz), '\0');
  in.seekg(0);
  if (!out.empty() && !in.read(out.data(), sz)) throw std::runtime_error("failed reading " + path.string());
  return out;
}

inline HttpRequest parse_http_request(std::string_view raw) {
  const std::size_t hdr_end = raw.find("\r\n\r\n");
  if (hdr_end == std::string_view::npos) throw std::runtime_error("incomplete HTTP headers");
  const std::string_view head = raw.substr(0, hdr_end);
  const std::size_t line_end = head.find("\r\n");
  const std::string_view req_line = line_end == std::string_view::npos ? head : head.substr(0, line_end);
  const std::size_t sp1 = req_line.find(' ');
  const std::size_t sp2 = sp1 == std::string_view::npos ? std::string_view::npos : req_line.find(' ', sp1 + 1);
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || sp1 == 0 || sp2 == sp1 + 1)
    throw std::runtime_error("malformed HTTP request line");

  HttpRequest req;
  req.method = std::string(req_line.substr(0, sp1));
  std::string_view target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  if (const std::size_t q = target.find('?'); q != std::string_view::npos) target = target.substr(0, q);
  while (target.size() > 1 && target.back() == '/') target.remove_suffix(1);
  req.path = std::string(target);

  for (std::size_t pos = line_end == std::string_view::npos ? head.size() : line_end + 2; pos < head.size();) {
    const std::size_t next = head.find("\r\n", pos);
    const std::string_view line = next == std::string_view::npos ? head.substr(pos) : head.substr(pos, next - pos);
    pos = next == std::string_view::npos ? head.size() : next + 2;
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos) continue;
    const std::string name = ascii_lower(line.substr(0, colon));
    std::string_view val = line.substr(colon + 1);
    while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1);
    while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.remove_suffix(1);
    if (name == "transfer-encoding") throw std::runtime_error("Transfer-Encoding is not supported; send Content-Length");
    if (name == "content-length") {
      if (req.has_content_length) throw std::runtime_error("duplicate Content-Length header");
      if (!read_integer(val, req.content_length)) throw std::runtime_error("invalid Content-Length header");
      req.has_content_length = true;
    } else if (name == "content-type") req.content_type = std::string(val);
    else if (name == "host") req.host = std::string(val);
  }
  req.body = std::string(raw.substr(hdr_end + 4));
  return req;
}

inline std::vector<MultipartPart> parse_multipart(std::string_view content_type, std::string_view body) {
  const std::string low_ct = ascii_lower(content_type);
  const std::size_t bpos = low_ct.find("boundary=");
  if (bpos == std::string::npos) throw BadRequest("multipart/form-data requires a boundary parameter");
  std::string_view bsv = content_type.substr(bpos + 9);
  if (const std::size_t semi = bsv.find(';'); semi != std::string_view::npos) bsv = bsv.substr(0, semi);
  while (!bsv.empty() && (bsv.front() == ' ' || bsv.front() == '\t')) bsv.remove_prefix(1);
  while (!bsv.empty() && (bsv.back() == ' ' || bsv.back() == '\t')) bsv.remove_suffix(1);
  if (bsv.size() >= 2 && bsv.front() == '"' && bsv.back() == '"') bsv = bsv.substr(1, bsv.size() - 2);
  if (bsv.empty()) throw BadRequest("empty multipart boundary");

  const std::string delim = "--" + std::string(bsv);
  const std::string next_delim = "\r\n" + delim;
  std::vector<MultipartPart> parts;
  std::size_t pos = body.find(delim);
  if (pos == std::string_view::npos) throw BadRequest("malformed multipart body");
  pos += delim.size();

  auto extract_param = [](std::string_view hdr, std::string_view key) -> std::string {
    const std::string needle = std::string(key) + "=";
    const std::size_t at = ascii_lower(hdr).find(needle);
    if (at == std::string::npos) return {};
    std::string_view v = hdr.substr(at + needle.size());
    if (!v.empty() && v.front() == '"') {
      v.remove_prefix(1);
      const std::size_t q = v.find('"');
      return std::string(q == std::string_view::npos ? v : v.substr(0, q));
    }
    const std::size_t semi = v.find(';');
    return std::string(semi == std::string_view::npos ? v : v.substr(0, semi));
  };

  while (pos < body.size()) {
    if (body.substr(pos, 2) == "--") break;
    if (body.substr(pos, 2) == "\r\n") pos += 2;
    const std::size_t hdr_end = body.find("\r\n\r\n", pos);
    if (hdr_end == std::string_view::npos) break;
    const std::string_view hdrs = body.substr(pos, hdr_end - pos);
    const std::size_t data_start = hdr_end + 4;
    const std::size_t end = body.find(next_delim, data_start);
    if (end == std::string_view::npos) throw BadRequest("unterminated multipart section");

    MultipartPart part;
    part.data = std::string(body.substr(data_start, end - data_start));
    for (std::size_t p = 0; p < hdrs.size();) {
      const std::size_t nl = hdrs.find("\r\n", p);
      const std::string_view line = nl == std::string_view::npos ? hdrs.substr(p) : hdrs.substr(p, nl - p);
      p = nl == std::string_view::npos ? hdrs.size() : nl + 2;
      const std::size_t col = line.find(':');
      if (col == std::string_view::npos) continue;
      const std::string hname = ascii_lower(line.substr(0, col));
      std::string_view hval = line.substr(col + 1);
      while (!hval.empty() && (hval.front() == ' ' || hval.front() == '\t')) hval.remove_prefix(1);
      if (hname == "content-disposition") {
        part.name = extract_param(hval, "name");
        part.filename = extract_param(hval, "filename");
      } else if (hname == "content-type") part.content_type = std::string(hval);
    }
    if (!part.name.empty()) parts.push_back(std::move(part));
    pos = end + next_delim.size();
  }
  return parts;
}

inline std::string checkpoint_format_label(std::string_view filename) {
  const std::string low = ascii_lower(filename);
  if (low.find("nvfp4") != std::string::npos || low.find("fp4") != std::string::npos) return "NVFP4";
  if (low.find("w4a4") != std::string::npos) return "W4A4";
  if (low.find("w4a8") != std::string::npos) return "W4A8";
  if (low.find("int4") != std::string::npos) return "INT4";
  if (low.find("int8") != std::string::npos) return "INT8";
  if (low.find("fp8") != std::string::npos) return "FP8";
  return "BF16";
}

inline bool is_probeable_model_entry(const std::filesystem::path& p) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const std::string name = p.filename().string();
  if (name.empty() || name.front() == '.') return false;
  if (fs::is_regular_file(p, ec)) return ascii_lower(name).ends_with(".safetensors");
  if (fs::is_directory(p, ec)) {
    return fs::is_regular_file(p / "model.safetensors.index.json", ec) ||
           fs::is_regular_file(p / "diffusion_pytorch_model.safetensors.index.json", ec) ||
           fs::is_directory(p / "transformer", ec);
  }
  return false;
}

inline std::optional<engine::ProbedModel> probe_cached(const std::filesystem::path& p) {
  namespace fs = std::filesystem;
  struct CacheEntry {
    std::uint64_t size = 0;
    fs::file_time_type mtime{};
    std::optional<engine::ProbedModel> probed;
  };
  static std::mutex mu;
  static std::map<std::string, CacheEntry> cache;

  std::error_code ec;
  fs::path stat_target = p;
  if (fs::is_directory(p, ec)) {
    try {
      stat_target = Safetensors::resolve_checkpoint_path(p);
    } catch (...) {
      return std::nullopt;
    }
  }
  const std::uint64_t sz = fs::file_size(stat_target, ec);
  if (ec) return std::nullopt;
  const fs::file_time_type mtime = fs::last_write_time(stat_target, ec);
  if (ec) return std::nullopt;
  const fs::path norm = fs::weakly_canonical(p, ec);
  const std::string key = (ec ? p.lexically_normal() : norm).string();

  {
    std::lock_guard<std::mutex> lk(mu);
    if (const auto it = cache.find(key); it != cache.end() && it->second.size == sz && it->second.mtime == mtime)
      return it->second.probed;
  }
  std::optional<engine::ProbedModel> probed = engine::probe_model(p);
  {
    std::lock_guard<std::mutex> lk(mu);
    cache[key] = CacheEntry{sz, mtime, probed};
  }
  return probed;
}

inline std::optional<engine::ModelSpec> probe_model_in_roots(std::string_view model,
                                                             std::span<const parse::ModelRoot> roots) {
  if (model.empty()) return std::nullopt;
  std::error_code ec;
  for (const parse::ModelRoot& rt : roots) {
    if (rt.dir.empty()) continue;
    const std::filesystem::path cand = rt.dir / "diffusion_models" / model;
    if (std::filesystem::exists(cand, ec))
      if (auto p = probe_cached(cand)) return p->spec;
  }
  return std::nullopt;
}

inline nlohmann::json scan_diffusion_models(std::span<const parse::ModelRoot> roots,
                                            std::string_view active_model = {}) {
  namespace fs = std::filesystem;
  struct Entry {
    std::string id, family, format, source;
    std::uint64_t bytes = 0;
    std::int64_t created = 0;
    engine::ModelSpec spec{};
  };
  std::map<std::string, Entry> by_id;
  const std::int64_t fallback_ts = unix_now();

  for (const parse::ModelRoot& rt : roots) {
    if (rt.dir.empty()) continue;
    std::error_code ec;
    const fs::path diff_dir = rt.dir / "diffusion_models";
    if (!fs::is_directory(diff_dir, ec)) continue;
    for (const auto& de : fs::directory_iterator(diff_dir, ec)) {
      if (!is_probeable_model_entry(de.path())) continue;
      const std::string name = de.path().filename().string();
      if (by_id.contains(name)) continue;
      const auto probed = probe_cached(de.path());
      if (!probed || !probed->family) continue;
      const std::string fam = probed->spec.family ? std::string(probed->spec.family) : std::string(probed->family->name);
      by_id.emplace(name, Entry{name, fam, checkpoint_format_label(name), rt.source ? rt.source : "",
                                probed->total_bytes, fallback_ts, probed->spec});
    }
  }
  if (!active_model.empty() && !by_id.contains(std::string(active_model))) {
    const std::string id(active_model);
    by_id.emplace(id, Entry{id, "", checkpoint_format_label(active_model), "active", 0ull, fallback_ts, {}});
  }
  nlohmann::json data = nlohmann::json::array();
  for (const auto& [_, e] : by_id) {
    data.push_back({
        {"id", e.id},
        {"object", "model"},
        {"created", e.created},
        {"owned_by", "tela"},
        {"family", e.family},
        {"format", e.format},
        {"bytes", e.bytes},
        {"source", e.source},
        {"capabilities", {{"image", true}, {"video", e.spec.supports_video}, {"audio", e.spec.supports_audio}}},
        {"default_fps", e.spec.default_fps},
    });
  }
  return {{"object", "list"}, {"data", std::move(data)}};
}

inline nlohmann::json scan_diffusion_models(const std::filesystem::path& models_dir,
                                            std::string_view active_model = {}) {
  if (models_dir.empty()) return scan_diffusion_models(std::span<const parse::ModelRoot>{}, active_model);
  const parse::ModelRoot root{models_dir, "explicit"};
  return scan_diffusion_models(std::span<const parse::ModelRoot>(&root, 1), active_model);
}

inline void validate_model_id(std::string_view requested) {
  if (requested.empty()) return;
  const std::filesystem::path p(requested);
  if (!parse::is_bare_filename(p) || requested.find("..") != std::string_view::npos ||
      requested.find('/') != std::string_view::npos || requested.find('\\') != std::string_view::npos) {
    throw BadRequest("'model' must be a bare checkpoint name without path separators or traversal", "model");
  }
}

inline std::string resolve_model_name(std::span<const parse::ModelRoot> roots, std::string_view requested) {
  namespace fs = std::filesystem;
  if (requested.empty()) return {};
  validate_model_id(requested);
  std::error_code ec;
  for (const parse::ModelRoot& rt : roots) {
    if (rt.dir.empty()) continue;
    const fs::path diff_dir = rt.dir / "diffusion_models";
    if (fs::is_regular_file(diff_dir / requested, ec) || fs::is_directory(diff_dir / requested, ec))
      return std::string(requested);
    const std::string with_ext = std::string(requested) + ".safetensors";
    if (fs::is_regular_file(diff_dir / with_ext, ec)) return with_ext;
  }
  return std::string(requested);
}

inline std::string resolve_model_name(const std::filesystem::path& models_dir, std::string_view requested) {
  if (models_dir.empty()) {
    validate_model_id(requested);
    return std::string(requested);
  }
  const parse::ModelRoot root{models_dir, "explicit"};
  return resolve_model_name(std::span<const parse::ModelRoot>(&root, 1), requested);
}

namespace detail {

struct JsonReader {
  const nlohmann::json& j;

  const nlohmann::json* field(const char* key) const {
    const auto it = j.find(key);
    return (it == j.end() || it->is_null()) ? nullptr : &*it;
  }
  std::string req_str(const char* key, const char* desc) const {
    const auto* v = field(key);
    if (!v || !v->is_string() || v->get_ref<const std::string&>().empty())
      throw BadRequest(std::string("render payload requires non-empty '") + key + "' " + desc, key);
    return v->get<std::string>();
  }
  std::optional<std::string> opt_str(const char* key, const char* desc) const {
    const auto* v = field(key);
    if (!v) return std::nullopt;
    if (!v->is_string()) throw BadRequest(std::string("'") + key + "' must be " + desc, key);
    return v->get<std::string>();
  }
  std::optional<int> opt_int(const char* key, int min_v, int max_v) const {
    const auto* v = field(key);
    if (!v) return std::nullopt;
    if (!v->is_number_integer()) throw BadRequest(std::string("'") + key + "' must be an integer", key);
    const bool bad = v->is_number_unsigned()
                         ? (v->get<std::uint64_t>() < static_cast<std::uint64_t>(std::max(0, min_v)) ||
                            v->get<std::uint64_t>() > static_cast<std::uint64_t>(max_v))
                         : (v->get<std::int64_t>() < min_v || v->get<std::int64_t>() > max_v);
    if (bad)
      throw BadRequest(std::string("'") + key + "' must be in [" + std::to_string(min_v) + ", " + std::to_string(max_v) + "]", key);
    return v->is_number_unsigned() ? static_cast<int>(v->get<std::uint64_t>()) : static_cast<int>(v->get<std::int64_t>());
  }
  void read_str_array(const char* key, std::vector<std::string>& dst) const {
    const auto* v = field(key);
    if (!v) return;
    if (!v->is_array()) throw BadRequest(std::string("'") + key + "' must be an array of strings", key);
    for (const auto& item : *v) {
      if (!item.is_string() || item.get_ref<const std::string&>().empty())
        throw BadRequest(std::string("each entry in '") + key + "' must be a non-empty string", key);
      dst.push_back(item.get<std::string>());
    }
  }
  void fwd_str(const char* key, const char* desc, std::vector<std::string>& opts) const {
    if (const auto s = opt_str(key, desc); s && !s->empty()) opts.push_back(std::string(key) + "=" + *s);
  }
};

inline void push_quant_spec(std::string_view spec, std::vector<std::string>& opts) {
  for (std::size_t pos = 0; pos < spec.size();) {
    const std::size_t comma = spec.find(',', pos);
    std::string_view tok = comma == std::string_view::npos ? spec.substr(pos) : spec.substr(pos, comma - pos);
    pos = comma == std::string_view::npos ? spec.size() : comma + 1;
    while (!tok.empty() && tok.front() == ' ') tok.remove_prefix(1);
    while (!tok.empty() && tok.back() == ' ') tok.remove_suffix(1);
    if (tok.empty()) continue;
    if (tok.find('=') == std::string_view::npos) opts.push_back("quant=dit=" + std::string(tok));
    else opts.push_back("quant=" + std::string(tok));
  }
}

inline void parse_common_sampling(const JsonReader& r, RenderJob& job) {
  r.fwd_str("preset", "a preset name or path", job.options);
  if (auto s = r.opt_str("prompt_neg", "a string")) job.prompt_neg = std::move(*s);
  else if (auto s2 = r.opt_str("negative_prompt", "a string")) job.prompt_neg = std::move(*s2);
  const auto* cfg_v = r.field("cfg");
  if (!cfg_v) cfg_v = r.field("guidance_scale");
  if (cfg_v) {
    if (!cfg_v->is_number() || !std::isfinite(cfg_v->get<double>()) || cfg_v->get<double>() < 0.0)
      throw BadRequest("'cfg' must be a finite number >= 0", "cfg");
    job.cfg = static_cast<float>(cfg_v->get<double>());
  }
  if (auto s = r.opt_str("sampler", "a non-empty string")) {
    const std::string low = ascii_lower(*s);
    if (low.empty()) throw BadRequest("'sampler' must not be empty", "sampler");
    job.sampler = low, job.options.push_back("sampler=" + job.sampler);
  }
  if (auto v = r.opt_int("steps", 1, INT_MAX)) job.options.push_back("steps=" + std::to_string(*v));
  if (const auto* v = r.field("seed")) {
    if (v->is_number_unsigned()) job.seed = v->get<std::uint64_t>();
    else if (v->is_number_integer() && v->get<std::int64_t>() == -1) job.seed = random_seed();
    else if (v->is_number_integer() && v->get<std::int64_t>() >= 0) job.seed = static_cast<std::uint64_t>(v->get<std::int64_t>());
    else throw BadRequest("'seed' must be >= 0 or -1 (random)", "seed");
  }
  if (const auto* q = r.field("quant")) {
    if (q->is_string()) push_quant_spec(q->get_ref<const std::string&>(), job.options);
    else if (q->is_array()) {
      for (const auto& item : *q) {
        if (!item.is_string() || item.get_ref<const std::string&>().empty())
          throw BadRequest("each entry in 'quant' must be a non-empty string", "quant");
        push_quant_spec(item.get_ref<const std::string&>(), job.options);
      }
    } else throw BadRequest("'quant' must be a string or array of strings", "quant");
  }
  std::vector<std::string> extra;
  r.read_str_array("options", extra);
  for (std::string& opt : extra) {
    std::string key = ascii_lower(std::string_view(opt).substr(0, opt.find('=')));
    std::replace(key.begin(), key.end(), '-', '_');
    if (key == "reset" || key == "device" || key == "models" || key == "spill_dir" || key == "ram_budget")
      throw BadRequest("'options' cannot set '" + key + "' per request", "options");
    job.options.push_back(std::move(opt));
  }
}

inline void parse_media_fields(const JsonReader& r, RenderJob& job) {
  r.read_str_array("refs", job.refs);
  r.fwd_str("dwd_adapter", "a path string", job.options);
  r.fwd_str("image_vae", "\"auto\", \"off\", or a path string", job.options);
  if (auto s = r.opt_str("size", "a string (e.g. \"0.92mp\" or \"736x1312\")")) {
    if (ascii_lower(*s) != "auto") job.size = std::move(*s);
  }
  if (auto v = r.opt_int("width", 0, INT_MAX)) job.width = *v;
  if (auto v = r.opt_int("height", 0, INT_MAX)) job.height = *v;
  if (auto v = r.opt_int("frames", 0, INT_MAX)) job.frames = *v;
  if (auto s = r.opt_str("audio", "a string (forced|generate|none)")) {
    if (!s->empty() && !is_audio_mode_word(*s))
      throw BadRequest("'audio' must be forced, generate, or none, got '" + *s + "'", "audio");
    job.audio = std::move(*s);
  }
  r.fwd_str("canvas", "a path string", job.options);
  r.fwd_str("ref_mask", "a path string", job.options);
  r.fwd_str("ref_cache", "\"off\", \"auto\", \"dna\", or \"dna:<steps>\" (e.g. \"dna:0,3\")", job.options);
  r.fwd_str("first_frame", "a path string", job.options);
  r.fwd_str("last_frame", "a path string", job.options);
  if (const auto* v = r.field("remake")) {
    if (v->is_boolean()) job.options.push_back(std::string("remake=") + (v->get<bool>() ? "on" : "off"));
    else if (v->is_string()) job.options.push_back("remake=" + v->get<std::string>());
    else throw BadRequest("'remake' must be a boolean or string", "remake");
  }
  if (const auto s = r.opt_str("pins", "a string of frame indices (e.g. \"\" or \"0,45\")"))
    job.options.push_back("pins=" + *s);
  if (const auto* v = r.field("keyframe_until")) {
    if (!v->is_number() || !(v->get<double>() >= 0.0 && v->get<double>() <= 1.0))
      throw BadRequest("'keyframe_until' must be a finite number in [0, 1]", "keyframe_until");
    job.options.push_back("keyframe-until=" + std::to_string(v->get<double>()));
  }
  r.fwd_str("vram_budget", "a string (e.g. \"8gb\", \"auto\")", job.options);
  if (const auto* v = r.field("gpu_limit")) {
    std::string raw;
    if (v->is_number_integer()) {
      raw = v->is_number_unsigned() ? std::to_string(v->get<std::uint64_t>())
                                    : std::to_string(v->get<std::int64_t>());
    } else if (v->is_string()) {
      raw = v->get<std::string>();
    } else {
      throw BadRequest("'gpu_limit' must be an integer (10..100), \"10%\"..\"100%\", \"off\", or \"auto\"", "gpu_limit");
    }
    try {
      const int pct = parse::gpu_limit("gpu_limit", raw);
      job.options.push_back("gpu_limit=" + std::to_string(pct));
    } catch (const std::exception& e) {
      throw BadRequest(e.what(), "gpu_limit");
    }
  }
  if (auto v = r.opt_int("window_frames", 0, INT_MAX)) job.options.push_back("window_frames=" + std::to_string(*v));
  if (auto v = r.opt_int("window_overlap", 0, INT_MAX)) job.options.push_back("window_overlap=" + std::to_string(*v));
  r.fwd_str("window_rope", "\"local\" or \"global\"", job.options);
  r.fwd_str("window_blend", "\"auto\", \"average\", \"pin[:carry]\", or \"warmup[:steps[:carry]]\"", job.options);
  if (auto v = r.opt_int("crf", 0, 51)) job.crf = *v;
  if (auto s = r.opt_str("pix_fmt", "\"yuv420p\" or \"yuv444p\"")) {
    std::string fmt = ascii_lower(*s);
    engine::validate_video_encode({engine::k_default_video_crf, fmt});
    job.pix_fmt = std::move(fmt);
  }
}

inline std::filesystem::path materialize_upload(const std::filesystem::path& tmp_dir, std::atomic<std::uint64_t>& seq,
                                                std::string_view bytes, std::string_view hint,
                                                std::vector<std::filesystem::path>& tracked) {
  const std::string ext = sniff_image_ext(bytes, hint);
  const std::uint64_t n = seq.fetch_add(1, std::memory_order_relaxed) + 1;
  const std::filesystem::path file = tmp_dir / ("upload_" + std::to_string(n) + ext);
  write_binary_file(file, bytes);
  tracked.push_back(file);
  return file;
}

inline std::string resolve_inline_ref(std::string_view val, const std::filesystem::path& tmp_dir,
                                      std::atomic<std::uint64_t>& seq, std::vector<std::filesystem::path>& tracked) {
  if (val.starts_with("data:")) {
    const std::size_t comma = val.find(',');
    if (comma == std::string_view::npos) throw BadRequest("malformed data: URI", "image");
    const std::string meta = ascii_lower(val.substr(5, comma - 5));
    if (meta.find(";base64") == std::string::npos) throw BadRequest("data: URI must be base64-encoded", "image");
    const std::string raw = base64::decode(val.substr(comma + 1));
    static constexpr std::pair<std::string_view, std::string_view> k_mime_hints[] = {
        {"image/png", "a.png"}, {"image/jpeg", "a.jpg"}, {"image/jpg", "a.jpg"}, {"image/webp", "a.webp"},
        {"video/mp4", "a.mp4"}, {"video/webm", "a.webm"}, {"video/quicktime", "a.mov"}, {"audio/wav", "a.wav"},
        {"audio/x-wav", "a.wav"}, {"audio/mpeg", "a.mp3"}, {"audio/flac", "a.flac"}, {"audio/ogg", "a.ogg"},
        {"audio/mp4", "a.m4a"},
    };
    std::string_view hint;
    for (const auto& [prefix, h] : k_mime_hints)
      if (meta.starts_with(prefix)) { hint = h; break; }
    return materialize_upload(tmp_dir, seq, raw, hint, tracked).string();
  }
  std::string_view path_part = val;
  const std::size_t sep = val.find_last_of("/\\");
  if (const std::size_t colon = val.rfind(':');
      colon != std::string_view::npos && (sep == std::string_view::npos || colon > sep) &&
      parse_size(val.substr(colon + 1)).has_value()) {
    path_part = val.substr(0, colon);
  }
  std::error_code ec;
  const std::filesystem::path as_path(path_part);
  if (std::filesystem::exists(as_path, ec) || classify_media_ext(ascii_lower(as_path.extension().string())).has_value())
    return std::string(val);
  const std::string raw = base64::decode(val);
  return materialize_upload(tmp_dir, seq, raw, "a.png", tracked).string();
}

inline void apply_model_field(const std::string& model, std::string_view default_model,
                              std::span<const parse::ModelRoot> model_roots, RenderJob& job) {
  const std::string low = ascii_lower(model);
  if (model.empty() || low == "default" || low == "tela" || model == default_model) {
    job.model = std::string(default_model.empty() ? std::string_view("tela") : default_model);
    if (!model.empty() && model == default_model && has_option_key(job.options, "preset"))
      job.options.push_back("checkpoint=" + job.model);
    return;
  }
  const std::string resolved = resolve_model_name(model_roots, model);
  job.model = resolved;
  job.options.push_back("checkpoint=" + resolved);
}

inline void parse_form_scalar(const std::string& name, const std::string& val, nlohmann::json& j) {
  if (name == "n" || name == "width" || name == "height" || name == "frames" || name == "steps" ||
      name == "crf" || name == "window_frames" || name == "window_overlap") {
    std::int64_t iv = 0;
    if (!read_integer(val, iv)) throw BadRequest("'" + name + "' must be an integer", name);
    j[name] = iv;
  } else if (name == "seed") {
    std::int64_t iv = 0;
    if (!read_integer(val, iv)) throw BadRequest("'seed' must be an integer", "seed");
    j[name] = iv;
  } else if (name == "cfg" || name == "guidance_scale" || name == "seconds" || name == "keyframe_until") {
    double dv = 0;
    const auto [stop, ec] = std::from_chars(val.data(), val.data() + val.size(), dv);
    if (ec != std::errc{} || stop != val.data() + val.size() || !std::isfinite(dv))
      throw BadRequest("'" + name + "' must be a number", name);
    j[name] = dv;
  } else if (name == "gpu_limit") {
    try { j[name] = parse::gpu_limit("gpu_limit", val); }
    catch (const std::exception& e) { throw BadRequest(e.what(), "gpu_limit"); }
  } else if (name == "options" || name == "options[]") {
    if (!j.contains("options") || !j["options"].is_array()) j["options"] = nlohmann::json::array();
    const std::string_view sv = parse::trim(val);
    if (!sv.empty() && sv.front() == '[') {
      nlohmann::json arr;
      try { arr = nlohmann::json::parse(sv); }
      catch (const std::exception& e) { throw BadRequest(std::string("invalid JSON in 'options': ") + e.what(), "options"); }
      if (!arr.is_array()) throw BadRequest("'options' must be an array of strings", "options");
      for (const auto& item : arr) j["options"].push_back(item);
    } else if (!val.empty()) {
      j["options"].push_back(val);
    }
  } else {
    j[name] = val;
  }
}

inline nlohmann::json parse_request_fields(const HttpRequest& req, const std::filesystem::path& tmp_dir,
                                           std::atomic<std::uint64_t>& seq, std::vector<std::filesystem::path>& refs_out,
                                           std::string& mask_out, std::vector<std::filesystem::path>& tracked) {
  const std::string low_ct = ascii_lower(req.content_type);
  if (low_ct.find("multipart/form-data") != std::string::npos) {
    nlohmann::json j = nlohmann::json::object();
    for (const MultipartPart& part : parse_multipart(req.content_type, req.body)) {
      const bool is_audio_upload =
          (part.name == "audio" || part.name == "audio[]") && (!part.filename.empty() || !part.content_type.empty());
      if (part.name == "image" || part.name == "image[]" || part.name == "ref" || part.name == "ref[]" ||
          part.name == "refs" || part.name == "video" || part.name == "video[]" || part.name == "input_reference" ||
          is_audio_upload) {
        if (!part.filename.empty() || !part.content_type.empty()) {
          refs_out.push_back(materialize_upload(tmp_dir, seq, part.data, part.filename, tracked));
        } else if (!part.data.empty()) {
          refs_out.push_back(resolve_inline_ref(part.data, tmp_dir, seq, tracked));
        }
      } else if (part.name == "canvas") {
        if (!part.filename.empty() || !part.content_type.empty())
          j["canvas"] = materialize_upload(tmp_dir, seq, part.data, part.filename, tracked).string();
        else if (!part.data.empty()) {
          const std::string low = ascii_lower(part.data);
          j["canvas"] = (low == "off" || low == "none") ? part.data : resolve_inline_ref(part.data, tmp_dir, seq, tracked);
        }
      } else if (part.name == "mask") {
        if (!part.data.empty()) mask_out = materialize_upload(tmp_dir, seq, part.data, part.filename, tracked).string();
      } else {
        parse_form_scalar(part.name, part.data, j);
      }
    }
    return j;
  }
  nlohmann::json j;
  try { j = nlohmann::json::parse(req.body); }
  catch (const std::exception& e) { throw BadRequest(std::string("invalid JSON: ") + e.what()); }
  if (!j.is_object()) throw BadRequest("request body must be a JSON object");
  for (const char* key : {"image", "ref", "input_reference"}) {
    if (const auto it = j.find(key); it != j.end() && !it->is_null()) {
      if (it->is_string() && !it->get_ref<const std::string&>().empty())
        refs_out.push_back(resolve_inline_ref(it->get_ref<const std::string&>(), tmp_dir, seq, tracked));
      else throw BadRequest(std::string("'") + key + "' must be a non-empty string", key);
    }
  }
  for (const char* key : {"images", "videos", "audios"}) {
    if (const auto it = j.find(key); it != j.end() && !it->is_null()) {
      if (!it->is_array()) throw BadRequest(std::string("'") + key + "' must be an array of strings", key);
      for (const auto& item : *it) {
        if (!item.is_string() || item.get_ref<const std::string&>().empty())
          throw BadRequest(std::string("each entry in '") + key + "' must be a non-empty string", key);
        refs_out.push_back(resolve_inline_ref(item.get_ref<const std::string&>(), tmp_dir, seq, tracked));
      }
    }
  }
  if (const auto it = j.find("canvas"); it != j.end() && !it->is_null()) {
    if (!it->is_string() || it->get_ref<const std::string&>().empty())
      throw BadRequest("'canvas' must be a non-empty string", "canvas");
    const std::string& raw = it->get_ref<const std::string&>();
    const std::string low = ascii_lower(raw);
    if (low != "off" && low != "none") j["canvas"] = resolve_inline_ref(raw, tmp_dir, seq, tracked);
  }
  if (const auto it = j.find("mask"); it != j.end() && !it->is_null()) {
    if (!it->is_string() || it->get_ref<const std::string&>().empty())
      throw BadRequest("'mask' must be a non-empty string", "mask");
    mask_out = resolve_inline_ref(it->get_ref<const std::string&>(), tmp_dir, seq, tracked);
  }
  return j;
}

inline void validate_job_geometry(const RenderJob& job) {
  int w = job.width, h = job.height;
  std::vector<std::string> dummy;
  if (!job.size.empty()) {
    try { apply_size_spec(job.size, w, h, dummy, "size"); }
    catch (const std::exception& e) { throw BadRequest(e.what(), "size"); }
  }
  if ((w != 0 || h != 0) && (w <= 0 || h <= 0))
    throw BadRequest("width and height must both be positive", "size");
}

}

inline RenderJob parse_render_json(std::string_view json_body) {
  nlohmann::json j;
  try { j = nlohmann::json::parse(json_body); }
  catch (const std::exception& e) { throw std::runtime_error(std::string("invalid JSON: ") + e.what()); }
  if (!j.is_object()) throw std::runtime_error("render payload must be a JSON object");

  const detail::JsonReader r{j};
  RenderJob job;
  job.prompt = r.req_str("prompt", "string");
  job.out = r.req_str("out", "path");
  detail::parse_common_sampling(r, job);
  detail::parse_media_fields(r, job);
  return job;
}

inline nlohmann::json render_result_json(const RenderResult& r) {
  return {{"ok", true}, {"out", r.out}, {"wall_ms", r.wall_ms}, {"dit_ms", r.dit_ms},
          {"encode_ms", r.encode_ms}, {"pack_ms", r.pack_ms}, {"restore_ms", r.restore_ms},
          {"sample_ms", r.sample_ms}, {"decode_ms", r.decode_ms}, {"io_ms", r.io_ms},
          {"cache_hit", r.cache_hit}, {"frames", r.frames}, {"width", r.width},
          {"height", r.height}, {"audio_samples", r.audio_samples}, {"audio_rate", r.audio_rate}};
}

enum class VideoJobStatus : std::uint8_t { queued, in_progress, completed, failed };

inline const char* status_text(VideoJobStatus s) noexcept {
  switch (s) {
    case VideoJobStatus::queued: return "queued";
    case VideoJobStatus::in_progress: return "in_progress";
    case VideoJobStatus::completed: return "completed";
    case VideoJobStatus::failed: return "failed";
  }
  return "failed";
}

class ApiRouter {
 public:
  explicit ApiRouter(RenderBackend backend) : backend_(std::move(backend)) {
    if (backend_.work_dir.empty()) {
      work_dir_ = std::filesystem::temp_directory_path() /
                  ("tela_serve_" + std::to_string(os::process_id()) + "_" + std::to_string(random_seed()));
      owns_work_dir_ = true;
    } else {
      work_dir_ = backend_.work_dir;
    }
    std::filesystem::create_directories(work_dir_);
    worker_ = std::thread([this] { run_video_worker(); });
  }

  ~ApiRouter() noexcept { shutdown(); }
  ApiRouter(const ApiRouter&) = delete;
  ApiRouter& operator=(const ApiRouter&) = delete;

  void shutdown() noexcept {
    std::lock_guard<std::mutex> slk(shutdown_mu_);
    {
      std::lock_guard<std::mutex> lk(jobs_mu_);
      if (stopped_.load(std::memory_order_acquire)) return;
      stopped_.store(true, std::memory_order_release);
    }
    jobs_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    {
      std::lock_guard<std::mutex> lk(jobs_mu_);
      for (const auto& [_, rec] : jobs_) remove_job_files(*rec);
      jobs_.clear();
      queue_.clear();
      job_order_.clear();
    }
    {
      std::lock_guard<std::mutex> lk(img_mu_);
      for (const auto& [_, art] : images_) {
        std::error_code ec;
        std::filesystem::remove(art.path, ec);
      }
      images_.clear();
      image_order_.clear();
    }
    if (owns_work_dir_) {
      std::error_code ec;
      std::filesystem::remove_all(work_dir_, ec);
    }
  }

  HttpResponse dispatch(const HttpRequest& req) {
    try {
      if (req.method == "GET" && req.path == "/health") return handle_health();
      if (req.method == "POST" && req.path == "/free") return handle_free();
      if (req.method == "GET" && req.path == "/v1/models") return handle_models({});
      if (req.method == "GET" && req.path.starts_with("/v1/models/")) return handle_models(req.path.substr(11));
      if (req.method == "POST" && req.path == "/v1/images/generations") return handle_image(req, false);
      if (req.method == "POST" && req.path == "/v1/images/edits") return handle_image(req, true);
      if (req.method == "GET" && req.path.size() > 19 && req.path.starts_with("/v1/images/") && req.path.ends_with("/content"))
        return handle_image_content(req.path.substr(11, req.path.size() - 19));
      if (req.method == "POST" && req.path == "/v1/videos") return handle_video_create(req);
      if (req.method == "GET" && req.path == "/v1/videos") return handle_video_list();
      if (req.method == "GET" && req.path.size() > 19 && req.path.starts_with("/v1/videos/") && req.path.ends_with("/content"))
        return handle_video_content(req.path.substr(11, req.path.size() - 19));
      if (req.method == "GET" && req.path.starts_with("/v1/videos/")) return handle_video_get(req.path.substr(11));
      if (req.method == "DELETE" && req.path.starts_with("/v1/videos/")) return handle_video_delete(req.path.substr(11));
      if (req.method == "POST" && req.path == "/render") return handle_legacy_render(req);
      return json_response(404, openai_error(404, "no route for " + req.method + " " + req.path));
    } catch (const BadRequest& e) {
      return json_response(e.status, openai_error(e.status, e.what(), e.param));
    } catch (const std::exception& e) {
      return json_response(500, openai_error(500, e.what()));
    }
  }

  std::uint64_t renders() const noexcept { return renders_.load(std::memory_order_relaxed); }

 private:
  using Clock = std::chrono::steady_clock;

  struct VideoRecord {
    std::string id, model, size_label;
    VideoJobStatus status = VideoJobStatus::queued;
    int progress = 0;
    std::int64_t created_at = 0;
    std::optional<std::int64_t> completed_at;
    Clock::time_point started_tp{};
    Clock::time_point ended_tp{};
    bool has_started = false, has_ended = false;
    RenderJob job;
    std::optional<RenderResult> result;
    std::optional<std::string> error;
    std::filesystem::path output_path;
    std::vector<std::filesystem::path> temp_inputs;
  };

  struct ImageArtifact {
    std::filesystem::path path;
    std::string content_type;
  };

  static void remove_job_files(const VideoRecord& rec) noexcept {
    std::error_code ec;
    if (!rec.output_path.empty()) std::filesystem::remove(rec.output_path, ec);
    for (const auto& p : rec.temp_inputs) std::filesystem::remove(p, ec);
  }

  static double elapsed_seconds(const VideoRecord& rec) {
    if (!rec.has_started) return 0.0;
    const Clock::time_point end = rec.has_ended ? rec.ended_tp : Clock::now();
    return std::chrono::duration<double>(end - rec.started_tp).count();
  }

  static nlohmann::json format_video_job(const VideoRecord& rec) {
    const int frames = rec.result ? rec.result->frames : rec.job.frames;
    const std::string sz = rec.result
                               ? (std::to_string(rec.result->width) + "x" + std::to_string(rec.result->height))
                               : rec.size_label;
    nlohmann::json j = {
        {"id", rec.id}, {"object", "video"}, {"model", rec.model},
        {"status", status_text(rec.status)}, {"progress", rec.progress},
        {"created_at", rec.created_at},
        {"completed_at", rec.completed_at ? nlohmann::json(*rec.completed_at) : nlohmann::json(nullptr)},
        {"elapsed_s", std::round(elapsed_seconds(rec) * 1000.0) / 1000.0},
        {"size", sz}, {"frames", frames},
        {"seconds", frames > 0 ? std::round((double(frames) / k_default_video_fps) * 100.0) / 100.0 : 0.0},
        {"error", rec.error ? nlohmann::json({{"message", *rec.error}, {"type", "server_error"}, {"code", 500}})
                            : nlohmann::json(nullptr)},
    };
    if (rec.result) {
      j["width"] = rec.result->width;
      j["height"] = rec.result->height;
      j["tela"] = {{"wall_ms", rec.result->wall_ms}, {"dit_ms", rec.result->dit_ms},
                   {"encode_ms", rec.result->encode_ms}, {"decode_ms", rec.result->decode_ms},
                   {"io_ms", rec.result->io_ms}, {"cache_hit", rec.result->cache_hit}};
    }
    return j;
  }

  std::string next_id(const char* prefix) {
    const std::uint64_t n = seq_.fetch_add(1, std::memory_order_relaxed) + 1;
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%s_%08llu_%08x", prefix, static_cast<unsigned long long>(n),
                  static_cast<unsigned>(random_seed()));
    return buf;
  }

  HttpResponse handle_health() {
    const auto [free_mb, total_mb] = backend_.vram_mb ? backend_.vram_mb() : std::pair<std::uint64_t, std::uint64_t>{0, 0};
    int queued = 0, running = 0;
    {
      std::lock_guard<std::mutex> lk(jobs_mu_);
      for (const auto& [_, rec] : jobs_) {
        if (rec->status == VideoJobStatus::queued) ++queued;
        else if (rec->status == VideoJobStatus::in_progress) ++running;
      }
    }
    return json_response(200, {
        {"status", "ok"}, {"ok", true}, {"ready", true}, {"version", H3_VERSION},
        {"abi_version", h3_abi_version()}, {"gpu", backend_.gpu_name},
        {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb},
        {"preload_codecs", backend_.preload_codecs}, {"renders", renders()},
        {"jobs_queued", queued}, {"jobs_in_progress", running},
    });
  }

  HttpResponse handle_free() {
    if (!backend_.free_vram) return json_response(500, openai_error(500, "free_vram unavailable"));
    const auto [free_mb, total_mb] = backend_.free_vram();
    return json_response(200, {{"ok", true}, {"status", "ok"}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb}});
  }

  std::vector<parse::ModelRoot> active_model_roots() const {
    if (!backend_.model_roots.empty()) return backend_.model_roots;
    if (!backend_.models_dir.empty()) return {{backend_.models_dir, "explicit"}};
    return {};
  }

  HttpResponse handle_models(std::string_view id_suffix) {
    const auto roots = active_model_roots();
    nlohmann::json list = backend_.list_models ? backend_.list_models()
                                               : scan_diffusion_models(roots, backend_.default_model);
    if (id_suffix.empty()) return json_response(200, list);
    for (const auto& item : list["data"]) {
      if (item.contains("id") && item["id"].is_string() && item["id"].get_ref<const std::string&>() == id_suffix)
        return json_response(200, item);
    }
    return json_response(404, openai_error(404, "model not found: " + std::string(id_suffix), "model"));
  }

  void populate_job_common(const detail::JsonReader& r, std::span<const std::filesystem::path> uploaded_refs,
                           const std::string& mask_path, std::span<const parse::ModelRoot> roots,
                           RenderJob& job, bool is_image_edit = false) const {
    job.prompt = r.req_str("prompt", "string");
    detail::parse_common_sampling(r, job);
    detail::parse_media_fields(r, job);
    for (const auto& p : uploaded_refs) job.refs.push_back(p.string());
    if (!mask_path.empty()) {
      const bool has_canvas = has_option_key(job.options, "canvas");
      if (is_image_edit) {
        if (!has_canvas && !job.refs.empty()) {
          const std::size_t idx = !uploaded_refs.empty() ? (job.refs.size() - uploaded_refs.size()) : 0;
          job.options.push_back("canvas=" + parse_ref_spec(job.refs[idx]).path.string());
          job.refs.erase(job.refs.begin() + static_cast<std::ptrdiff_t>(idx));
        }
        job.options.push_back("mask=" + mask_path);
      } else {
        job.options.push_back((has_canvas ? "mask=" : "ref_mask=") + mask_path);
      }
    }
    detail::apply_model_field(r.opt_str("model", "a model name").value_or(""), backend_.default_model, roots, job);
  }

  HttpResponse handle_image(const HttpRequest& req, bool require_image) {
    ScopedTempFiles temps;
    std::vector<std::filesystem::path> uploaded_refs;
    std::string mask_path;
    const nlohmann::json j = detail::parse_request_fields(req, work_dir_, seq_, uploaded_refs, mask_path, temps.paths);
    const detail::JsonReader r{j};
    if (r.opt_int("n", 1, 1).value_or(1) != 1) throw BadRequest("only n=1 is supported", "n");

    const std::string resp_fmt = ascii_lower(r.opt_str("response_format", "b64_json or url").value_or("b64_json"));
    if (resp_fmt != "b64_json" && resp_fmt != "url")
      throw BadRequest("'response_format' must be 'b64_json' or 'url'", "response_format");
    const std::string out_fmt = ascii_lower(r.opt_str("output_format", "png, jpeg, or webp").value_or("png"));
    std::string ext = ".png", mime = "image/png";
    if (out_fmt == "jpeg" || out_fmt == "jpg") ext = ".jpg", mime = "image/jpeg";
    else if (out_fmt == "webp") ext = ".webp", mime = "image/webp";
    else if (out_fmt != "png") throw BadRequest("'output_format' must be png, jpeg, or webp", "output_format");

    RenderJob job;
    populate_job_common(r, uploaded_refs, mask_path, active_model_roots(), job, require_image);
    if (require_image && job.refs.empty() && !has_option_key(job.options, "canvas"))
      throw BadRequest("at least one 'image' or 'ref' is required for edits", "image");
    job.frames = 1;
    detail::validate_job_geometry(job);

    const std::string img_id = next_id("img");
    const std::filesystem::path out_file = work_dir_ / (img_id + ext);
    if (resp_fmt == "b64_json") temps.paths.push_back(out_file);
    job.out = out_file.string();

    const RenderResult res = run_render(job, {});
    nlohmann::json item = nlohmann::json::object();
    if (resp_fmt == "b64_json") {
      item["b64_json"] = base64::encode(read_binary_file(out_file));
    } else {
      store_image_artifact(img_id, out_file, mime);
      const std::string rel = "/v1/images/" + img_id + "/content";
      item["url"] = req.host.empty() ? rel : ("http://" + req.host + rel);
    }
    return json_response(200, {
        {"created", unix_now()},
        {"data", nlohmann::json::array({std::move(item)})},
        {"tela", {{"width", res.width}, {"height", res.height}, {"seed", job.seed},
                  {"wall_ms", res.wall_ms}, {"dit_ms", res.dit_ms},
                  {"encode_ms", res.encode_ms}, {"decode_ms", res.decode_ms}}},
    });
  }

  void store_image_artifact(const std::string& id, const std::filesystem::path& path, const std::string& mime) {
    std::lock_guard<std::mutex> lk(img_mu_);
    if (stopped_.load(std::memory_order_acquire)) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
      return;
    }
    images_[id] = {path, mime};
    image_order_.push_back(id);
    while (image_order_.size() > k_max_image_artifacts) {
      const std::string old = image_order_.front();
      image_order_.pop_front();
      if (const auto it = images_.find(old); it != images_.end()) {
        std::error_code ec;
        std::filesystem::remove(it->second.path, ec);
        images_.erase(it);
      }
    }
  }

  HttpResponse handle_image_content(std::string_view id) {
    std::lock_guard<std::mutex> lk(img_mu_);
    const auto it = images_.find(std::string(id));
    if (it == images_.end() || !std::filesystem::exists(it->second.path))
      return json_response(404, openai_error(404, "image not found: " + std::string(id), "id"));
    return HttpResponse{200, it->second.content_type, {}, {}, it->second.path};
  }

  std::optional<engine::ModelSpec> lookup_model_spec(std::string_view model,
                                                     std::span<const parse::ModelRoot> roots) const {
    if (backend_.resolve_spec)
      if (auto s = backend_.resolve_spec(model)) return s;
    return probe_model_in_roots(model, roots);
  }

  HttpResponse handle_video_create(const HttpRequest& req) {
    std::vector<std::filesystem::path> owned_inputs, uploaded_refs;
    std::string mask_path;
    RenderJob job;
    try {
      const nlohmann::json j = detail::parse_request_fields(req, work_dir_, seq_, uploaded_refs, mask_path, owned_inputs);
      const detail::JsonReader r{j};
      const auto roots = active_model_roots();
      populate_job_common(r, uploaded_refs, mask_path, roots, job);
      const std::optional<engine::ModelSpec> spec = lookup_model_spec(job.model, roots);
      if (spec && !spec->supports_video) {
        throw BadRequest("model '" + job.model + "' (" + std::string(spec->family ? spec->family : "") +
                         ") does not support video generation; use POST /v1/images/generations",
                         "model", 400);
      }
      const double fps = (spec && spec->default_fps > 0.f) ? double(spec->default_fps) : double(k_default_video_fps);
      if (job.frames == 0) {
        if (const auto* sec = r.field("seconds")) {
          double sv = 0;
          if (sec->is_number()) sv = sec->get<double>();
          else if (sec->is_string()) {
            const std::string& s = sec->get_ref<const std::string&>();
            const auto [stop, ec] = std::from_chars(s.data(), s.data() + s.size(), sv);
            if (ec != std::errc{} || stop != s.data() + s.size()) throw BadRequest("'seconds' must be a number", "seconds");
          } else throw BadRequest("'seconds' must be a number", "seconds");
          if (!std::isfinite(sv) || sv <= 0.0 || sv > 120.0) throw BadRequest("'seconds' must be in (0, 120]", "seconds");
          job.frames = std::max(2, static_cast<int>(std::lround(sv * fps)));
        }
      } else if (job.frames < 2) {
        throw BadRequest("'frames' must be >= 2 for video generation", "frames");
      }
      detail::validate_job_geometry(job);
    } catch (...) {
      for (const auto& p : owned_inputs) { std::error_code ec; std::filesystem::remove(p, ec); }
      throw;
    }

    auto rec = std::make_shared<VideoRecord>();
    rec->id = next_id("vid");
    rec->model = job.model;
    rec->size_label = !job.size.empty() ? job.size
                      : (job.width > 0 && job.height > 0 ? (std::to_string(job.width) + "x" + std::to_string(job.height)) : "auto");
    rec->created_at = unix_now();
    rec->output_path = work_dir_ / (rec->id + ".mp4");
    job.out = rec->output_path.string();
    rec->job = std::move(job);
    rec->temp_inputs = std::move(owned_inputs);

    nlohmann::json body;
    {
      std::lock_guard<std::mutex> lk(jobs_mu_);
      if (stopped_.load(std::memory_order_acquire)) {
        remove_job_files(*rec);
        return json_response(503, openai_error(503, "server shutting down"));
      }
      std::size_t active = 0;
      for (const auto& [_, e] : jobs_)
        if (e->status == VideoJobStatus::queued || e->status == VideoJobStatus::in_progress) ++active;
      if (active >= k_max_video_jobs) {
        remove_job_files(*rec);
        return json_response(503, openai_error(503, "video job queue is full"));
      }
      prune_finished_jobs_locked();
      jobs_[rec->id] = rec;
      job_order_.push_back(rec->id);
      queue_.push_back(rec->id);
      body = format_video_job(*rec);
    }
    jobs_cv_.notify_one();
    return json_response(202, body);
  }

  void prune_finished_jobs_locked() {
    while (job_order_.size() >= k_max_video_jobs) {
      bool removed = false;
      for (auto it = job_order_.begin(); it != job_order_.end(); ++it) {
        const auto jit = jobs_.find(*it);
        if (jit == jobs_.end()) { job_order_.erase(it); removed = true; break; }
        if (jit->second->status == VideoJobStatus::completed || jit->second->status == VideoJobStatus::failed) {
          remove_job_files(*jit->second);
          jobs_.erase(jit);
          job_order_.erase(it);
          removed = true;
          break;
        }
      }
      if (!removed) break;
    }
  }

  HttpResponse handle_video_list() {
    nlohmann::json data = nlohmann::json::array();
    std::lock_guard<std::mutex> lk(jobs_mu_);
    for (const std::string& id : job_order_) {
      if (const auto it = jobs_.find(id); it != jobs_.end()) data.push_back(format_video_job(*it->second));
    }
    return json_response(200, {{"object", "list"}, {"data", std::move(data)}});
  }

  HttpResponse handle_video_get(std::string_view id) {
    std::lock_guard<std::mutex> lk(jobs_mu_);
    const auto it = jobs_.find(std::string(id));
    if (it == jobs_.end()) return json_response(404, openai_error(404, "video job not found: " + std::string(id), "id"));
    return json_response(200, format_video_job(*it->second));
  }

  HttpResponse handle_video_content(std::string_view id) {
    std::lock_guard<std::mutex> lk(jobs_mu_);
    const auto it = jobs_.find(std::string(id));
    if (it == jobs_.end()) return json_response(404, openai_error(404, "video job not found: " + std::string(id), "id"));
    const VideoRecord& rec = *it->second;
    if (rec.status != VideoJobStatus::completed) {
      const std::string msg = rec.status == VideoJobStatus::failed && rec.error
                                  ? ("video job failed: " + *rec.error)
                                  : ("video job is not completed yet (status=" + std::string(status_text(rec.status)) + ")");
      return json_response(409, openai_error(409, msg, "id"));
    }
    if (!std::filesystem::exists(rec.output_path))
      return json_response(404, openai_error(404, "video content missing on disk", "id"));
    return HttpResponse{200, "video/mp4",
                        {{"Content-Disposition", "inline; filename=\"" + rec.id + ".mp4\""}},
                        {}, rec.output_path};
  }

  HttpResponse handle_video_delete(std::string_view id) {
    std::lock_guard<std::mutex> lk(jobs_mu_);
    const auto it = jobs_.find(std::string(id));
    if (it == jobs_.end()) return json_response(404, openai_error(404, "video job not found: " + std::string(id), "id"));
    if (it->second->status == VideoJobStatus::in_progress)
      return json_response(409, openai_error(409, "cannot delete a video job while in_progress", "id"));
    remove_job_files(*it->second);
    jobs_.erase(it);
    queue_.erase(std::remove(queue_.begin(), queue_.end(), id), queue_.end());
    job_order_.erase(std::remove(job_order_.begin(), job_order_.end(), id), job_order_.end());
    return json_response(200, {{"id", id}, {"object", "video.deleted"}, {"deleted", true}});
  }

  HttpResponse handle_legacy_render(const HttpRequest& req) {
    static constexpr std::string_view k_msg = "POST /render is deprecated; use /v1/videos or /v1/images/generations";
    if (backend_.warn_sink) backend_.warn_sink(k_msg);
    else { std::fprintf(stderr, "%.*s\n", int(k_msg.size()), k_msg.data()); std::fflush(stderr); }
    const std::vector<std::pair<std::string, std::string>> dep = {{"Deprecation", "true"}};
    RenderJob job;
    try { job = parse_render_json(req.body); }
    catch (const std::exception& e) { return json_response(400, {{"ok", false}, {"error", e.what()}}, dep); }
    try { return json_response(200, render_result_json(run_render(job, {})), dep); }
    catch (const BadRequest& e) { return json_response(e.status, {{"ok", false}, {"error", e.what()}}, dep); }
    catch (const std::exception& e) { return json_response(500, {{"ok", false}, {"error", e.what()}}, dep); }
  }

  RenderResult run_render(const RenderJob& job, const ProgressFn& on_progress) {
    if (!backend_.render) throw std::runtime_error("render backend not configured");
    RenderResult res = backend_.render(job, on_progress);
    renders_.fetch_add(1, std::memory_order_relaxed);
    return res;
  }

  void run_video_worker() {
    while (true) {
      std::shared_ptr<VideoRecord> rec;
      {
        std::unique_lock<std::mutex> lk(jobs_mu_);
        jobs_cv_.wait(lk, [&] { return stopped_.load(std::memory_order_acquire) || !queue_.empty(); });
        if (stopped_.load(std::memory_order_acquire)) return;
        const std::string id = std::move(queue_.front());
        queue_.pop_front();
        const auto it = jobs_.find(id);
        if (it == jobs_.end()) continue;
        rec = it->second;
        rec->status = VideoJobStatus::in_progress;
        rec->progress = 1;
        rec->started_tp = Clock::now();
        rec->has_started = true;
      }

      const ProgressFn on_progress = [this, rec](int pct) {
        std::lock_guard<std::mutex> lk(jobs_mu_);
        if (rec->status == VideoJobStatus::in_progress) rec->progress = std::clamp(pct, 1, 99);
      };

      auto fail_job = [&](std::string msg) {
        std::lock_guard<std::mutex> lk(jobs_mu_);
        rec->error = std::move(msg);
        rec->status = VideoJobStatus::failed;
        rec->completed_at = unix_now();
        rec->ended_tp = Clock::now();
        rec->has_ended = true;
        std::error_code ec;
        std::filesystem::remove(rec->output_path, ec);
      };

      try {
        RenderResult res = run_render(rec->job, on_progress);
        std::lock_guard<std::mutex> lk(jobs_mu_);
        rec->result = std::move(res);
        rec->status = VideoJobStatus::completed;
        rec->progress = 100;
        rec->completed_at = unix_now();
        rec->ended_tp = Clock::now();
        rec->has_ended = true;
      } catch (const std::exception& e) {
        fail_job(e.what());
      } catch (...) {
        fail_job("unknown render error");
      }

      std::vector<std::filesystem::path> inputs_to_rm;
      {
        std::lock_guard<std::mutex> lk(jobs_mu_);
        inputs_to_rm = std::move(rec->temp_inputs);
        rec->temp_inputs.clear();
      }
      for (const auto& p : inputs_to_rm) { std::error_code ec; std::filesystem::remove(p, ec); }
    }
  }

  RenderBackend backend_;
  std::filesystem::path work_dir_;
  bool owns_work_dir_ = false;
  std::atomic<std::uint64_t> seq_{0}, renders_{0};

  std::mutex shutdown_mu_;
  std::mutex jobs_mu_;
  std::condition_variable jobs_cv_;
  std::atomic<bool> stopped_{false};
  std::map<std::string, std::shared_ptr<VideoRecord>> jobs_;
  std::deque<std::string> job_order_, queue_;
  std::thread worker_;

  std::mutex img_mu_;
  std::map<std::string, ImageArtifact> images_;
  std::deque<std::string> image_order_;
};

class HttpServer {
 public:
  HttpServer(ApiRouter& router, std::string host, int port, int max_workers = 64);
  ~HttpServer() noexcept;
  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;

  int port() const noexcept;
  const std::string& host() const noexcept;
  void run(const std::atomic<bool>* external_stop = nullptr);
  void stop() noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

int serve(const ServeConfig& cfg);

}
