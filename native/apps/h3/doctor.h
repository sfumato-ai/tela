#pragma once

#include "core/os.h"
#include "core/parse.h"
#include "engine/banner.h"
#include "engine/codecopsd.h"
#include "engine/options.h"
#include "gpu/profile.h"
#include "h3/engine.h"
#include "models/common/quantize.h"
#include "models/h3/config.h"
#include "serve.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace h3::cli {

struct DoctorRootEntry {
  std::filesystem::path path;
  std::string source;
  bool exists = false;
};

struct DoctorFileEntry {
  std::string name, tag;
  std::uint64_t bytes = 0;
  std::string source;
  std::vector<std::string> shadows;
};

struct DoctorReport {
  bool cuda_ok = false, ffmpeg_ok = false, ffprobe_ok = false, codec_gazer = false;
  int device = 0, cc = 0, driver_version = 0, runtime_version = 0;
  std::string gpu_name, support_status = "unknown", ffmpeg_version, video_vae_dec_file, image_vae_file;
  std::uint64_t vram_free_bytes = 0, vram_total_bytes = 0, ram_total_bytes = 0, ram_avail_bytes = 0;
  std::array<std::pair<int, int>, 5> resident_by_gb = {{{6, 0}, {8, 0}, {12, 0}, {16, 0}, {24, 0}}};
  std::filesystem::path models_dir, write_dir, preset_path, act_scales_path, cache_dir;
  std::vector<DoctorRootEntry> roots;
  std::vector<DoctorFileEntry> checkpoints, cache_keys;
  bool has_text_encoder = false, has_video_vae_enc = false, has_video_vae_dec = false, has_audio_vae = false, cache_writable = false;

  bool is_healthy() const {
    return cuda_ok && ffmpeg_ok && ffprobe_ok && (!models_dir.empty() || !roots.empty()) && !checkpoints.empty() &&
           has_text_encoder && has_video_vae_enc && has_video_vae_dec;
  }
};

inline int estimate_resident_blocks(int budget_gb) {
  constexpr std::int64_t mib = 1024ll * 1024ll, block_bytes = 212ll * mib;
  constexpr std::int64_t blocks = model::block_count;
  const std::int64_t eff = std::int64_t(budget_gb) * 1024ll * mib - 450ll * mib;
  const std::int64_t non_block = (budget_gb <= 16) ? (350ll * mib) : (1820ll * mib);
  const std::int64_t full_reserve = (budget_gb <= 18) ? (3277ll * mib) : (1536ll * mib);
  if (non_block + blocks * block_bytes + full_reserve <= eff) return model::block_count;
  const std::int64_t avail = eff - non_block - (full_reserve + 2ll * block_bytes);
  return avail <= 0 ? 0 : int(std::clamp<std::int64_t>(avail / block_bytes, 0, blocks));
}

inline std::string probe_command_line(const char* cmd) {
  std::FILE* fp = os::popen_cmd(cmd, "r");
  if (!fp) return {};
  char buf[256] = {};
  std::string line;
  if (std::fgets(buf, sizeof(buf), fp)) {
    line = buf;
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
  }
  while (std::fgets(buf, sizeof(buf), fp)) {}
  return os::pclose_cmd(fp) == 0 ? line : std::string{};
}

inline bool is_dir_writable(const std::filesystem::path& dir) {
  std::error_code ec;
  const auto probe = dir / (".tela_probe_" + std::to_string(os::process_id()));
  if (std::FILE* out = os::open_file_write(probe)) {
    std::fclose(out);
    std::filesystem::remove(probe, ec);
    return true;
  }
  return false;
}

inline std::string checkpoint_tag(std::string_view filename) {
  const std::string low = parse::ascii_lower(filename);
  if (low.find("nvfp4") != std::string::npos || low.find("fp4") != std::string::npos) return "NVFP4";
  if (low.find("w4a4") != std::string::npos) return "W4A4";
  if (low.find("w4a8") != std::string::npos) return "W4A8";
  if (low.find("int4") != std::string::npos) return "INT4";
  if (low.find("int8") != std::string::npos) return "INT8";
  if (low.find("fp8") != std::string::npos) return "FP8";
  return "BF16";
}

inline void scan_models(DoctorReport& r, std::span<const parse::ModelRoot> active_roots) {
  namespace fs = std::filesystem;
  if (active_roots.empty()) return;
  std::map<std::string, std::size_t> ckpt_idx;
  for (const parse::ModelRoot& rt : active_roots) {
    std::error_code d_ec;
    const fs::path diff_dir = rt.dir / "diffusion_models";
    if (!fs::is_directory(diff_dir, d_ec)) continue;
    for (const auto& entry : fs::directory_iterator(diff_dir, d_ec)) {
      std::error_code f_ec;
      if (!fs::is_regular_file(entry.path(), f_ec)) continue;
      const std::string name = entry.path().filename().string(), low = parse::ascii_lower(name);
      if (!low.ends_with(".safetensors") || low.find("minimax") == std::string::npos || low.find("h3") == std::string::npos)
        continue;
      const auto [it, inserted] = ckpt_idx.emplace(name, r.checkpoints.size());
      if (inserted) {
        const std::uint64_t sz = f_ec ? 0ull : std::uint64_t(fs::file_size(entry.path(), f_ec));
        r.checkpoints.push_back({name, checkpoint_tag(name), sz, rt.source ? rt.source : "", {}});
      } else {
        r.checkpoints[it->second].shadows.push_back(entry.path().string());
      }
    }
  }
  std::sort(r.checkpoints.begin(), r.checkpoints.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
  auto has_in_roots = [&](std::string_view folder, const fs::path& file) {
    std::error_code f_ec;
    for (const parse::ModelRoot& rt : active_roots)
      if (fs::is_regular_file(rt.dir / folder / file, f_ec)) return true;
    return false;
  };
  const engine::Options def{};
  const fs::path te_found = engine::find_default_text_encoder(active_roots, r.cc == 120 || r.cc == 121);
  std::error_code te_ec;
  r.has_text_encoder = (!te_found.parent_path().empty() && fs::is_regular_file(te_found, te_ec)) ||
                       has_in_roots("text_encoders", def.text_encoder);
  r.has_video_vae_dec = has_in_roots("vae", def.video_vae_decode);
  r.has_video_vae_enc = has_in_roots("vae", def.video_vae) || r.has_video_vae_dec;
  if (r.has_video_vae_dec) r.video_vae_dec_file = def.video_vae_decode.filename().string();
  if (const fs::path img_vae = engine::find_default_image_vae(active_roots); !img_vae.empty())
    r.image_vae_file = img_vae.filename().string();
  r.has_audio_vae = has_in_roots("vae", def.audio_vae);
}

inline DoctorReport collect_doctor_report(int device = 0, const std::filesystem::path& models_override = {}) {
  namespace fs = std::filesystem;
  DoctorReport r;
  r.device = device;
  for (auto& [gb, blocks] : r.resident_by_gb) blocks = estimate_resident_blocks(gb);

  int count = 0;
  if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0 && device >= 0 && device < count &&
      cudaSetDevice(device) == cudaSuccess) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device) == cudaSuccess) {
      r.cuda_ok = true, r.gpu_name = parse::clean_gpu_name(prop.name), r.cc = prop.major * 10 + prop.minor;
      std::size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) r.vram_free_bytes = free_b, r.vram_total_bytes = total_b;
      (void)cudaDriverGetVersion(&r.driver_version);
      (void)cudaRuntimeGetVersion(&r.runtime_version);
      r.support_status = gpu::pick(gpu::read(device), {}).support == gpu::Support::tested ? "supported" : "untested";
    }
  }

  r.ram_total_bytes = os::host_mem_total_bytes(), r.ram_avail_bytes = os::host_mem_available_bytes();
  r.ffmpeg_version = probe_command_line("ffmpeg -version 2>&1");
  r.ffmpeg_ok = !r.ffmpeg_version.empty();
  r.ffprobe_ok = !probe_command_line("ffprobe -version 2>&1").empty();
  r.codec_gazer = engine::has_codec_gazer();
  r.preset_path = engine::find_default_preset(os::executable_dir());
  const auto active_roots = parse::model_search_roots(models_override);
  r.models_dir = parse::resolve_models_dir(models_override);
  r.write_dir = parse::writable_models_dir(models_override);
  {
    std::error_code rt_ec;
    for (const parse::ModelRoot& rt : active_roots)
      r.roots.push_back({rt.dir, rt.source ? rt.source : "", fs::is_directory(rt.dir, rt_ec)});
  }
  try {
    r.act_scales_path = quant::resolve_act_scales(
        {}, {}, {.primary_filename = "h3-act-scales.safetensors", .fallback_filename = {}, .model_label = "H3"},
        nullptr, active_roots);
  } catch (...) {}

  scan_models(r, active_roots);

  r.cache_dir = parse::default_cache_dir() / "w4a4";
  std::error_code ec;
  if (fs::is_directory(r.cache_dir, ec)) {
    r.cache_writable = is_dir_writable(r.cache_dir);
    for (const auto& entry : fs::directory_iterator(r.cache_dir, ec)) {
      std::error_code f_ec;
      if (!fs::is_regular_file(entry.path(), f_ec)) continue;
      if (!entry.path().filename().string().ends_with(".safetensors")) continue;
      const std::uint64_t sz = f_ec ? 0ull : std::uint64_t(fs::file_size(entry.path(), f_ec));
      r.cache_keys.push_back({entry.path().stem().string(), "W4A4", sz});
    }
    std::sort(r.cache_keys.begin(), r.cache_keys.end(), [](const auto& a, const auto& b) { return a.name < b.name; });
  } else if (r.cache_dir.has_parent_path()) {
    fs::path probe = r.cache_dir.parent_path();
    while (!probe.empty() && !fs::exists(probe, ec) && probe != probe.parent_path()) probe = probe.parent_path();
    r.cache_writable = !probe.empty() && is_dir_writable(probe);
  }
  return r;
}

namespace doctor {

inline nlohmann::json to_json(const DoctorReport& r) {
  nlohmann::json res_map = nlohmann::json::object(), ckpts = nlohmann::json::array(),
                 keys = nlohmann::json::array(), roots = nlohmann::json::array();
  for (const auto& [gb, blks] : r.resident_by_gb) res_map[std::to_string(gb) + "gb"] = blks;
  for (const auto& rt : r.roots) roots.push_back({{"path", rt.path.string()}, {"source", rt.source}, {"exists", rt.exists}});
  for (const auto& c : r.checkpoints) {
    nlohmann::json item = {{"name", c.name}, {"format", c.tag}, {"bytes", c.bytes}};
    if (!c.source.empty()) item["source"] = c.source;
    if (!c.shadows.empty()) item["shadows"] = c.shadows;
    ckpts.push_back(std::move(item));
  }
  for (const auto& k : r.cache_keys) keys.push_back({{"key", k.name}, {"bytes", k.bytes}});
  return {
      {"ok", r.is_healthy()}, {"abi_version", h3_abi_version()},
      {"gpu", {{"ok", r.cuda_ok}, {"device", r.device}, {"name", r.gpu_name}, {"cc", r.cc}, {"support", r.support_status},
               {"vram_free_mb", r.vram_free_bytes >> 20}, {"vram_total_mb", r.vram_total_bytes >> 20},
               {"driver_version", r.driver_version}, {"runtime_version", r.runtime_version}, {"max_resident_blocks", res_map}}},
      {"host", {{"ram_total_mb", r.ram_total_bytes >> 20}, {"ram_avail_mb", r.ram_avail_bytes >> 20}}},
      {"media", {{"ffmpeg", r.ffmpeg_ok}, {"ffprobe", r.ffprobe_ok}, {"codec_gazer", r.codec_gazer},
                 {"version", r.ffmpeg_version}}},
      {"assets", {{"default_preset", r.preset_path.string()}, {"act_scales", r.act_scales_path.string()}}},
      {"models", {{"dir", r.models_dir.string()}, {"write_dir", r.write_dir.string()}, {"roots", roots},
                  {"checkpoints", ckpts}, {"text_encoder", r.has_text_encoder},
                  {"video_vae_enc", r.has_video_vae_enc}, {"video_vae_dec", r.has_video_vae_dec},
                  {"video_vae_dec_file", r.video_vae_dec_file}, {"image_vae", r.image_vae_file}, {"audio_vae", r.has_audio_vae}}},
      {"cache", {{"dir", r.cache_dir.string()}, {"writable", r.cache_writable}, {"keys", keys}}},
  };
}

}

inline std::string format_doctor_text(const DoctorReport& r, bool is_colour) {
  namespace pal = engine::palette;
  const std::string_view sep = is_colour ? " \xc2\xb7 " : " | ";
  const std::string mark = is_colour ? std::format("  {}  ", pal::sfumato_mark) : std::string("  .:=#  ");
  auto fmt_gb = [](std::uint64_t b) { return std::format("{:.1f} GB", double(b) / (1024.0 * 1024.0 * 1024.0)); };
  auto row = [&](int idx, std::string_view label, const std::string& value) {
    const std::string_view g = (idx < 4) ? std::string_view(mark) : std::string_view("        ");
    return is_colour ? std::format("{}{}{:<10}{}  {}{}{}\n", g, pal::smoke500, label, pal::reset, pal::bone100, value, pal::reset)
                     : std::format("{}{:<10}  {}\n", g, label, value);
  };

  std::string out = is_colour
                        ? std::format("{}{}sfumato \xc2\xb7 tela doctor{}  {}v{} (abi v{}){}\n",
                                      mark, pal::bone_bold, pal::reset, pal::smoke400, H3_VERSION, h3_abi_version(), pal::reset)
                        : std::format("{}sfumato - tela doctor  v{} (abi v{})\n", mark, H3_VERSION, h3_abi_version());
  out += row(1, "gpu", r.cuda_ok ? std::format("{} (sm_{}){}{} / {} free{}{}", r.gpu_name, r.cc, sep,
                                               fmt_gb(r.vram_free_bytes), fmt_gb(r.vram_total_bytes), sep, r.support_status)
                                 : std::string("not detected (CUDA device unavailable)"));
  std::string res_str;
  for (std::size_t i = 0; i < r.resident_by_gb.size(); ++i)
    res_str += (i ? std::string(sep) : std::string{}) +
               std::format("{}GB {}/{}", r.resident_by_gb[i].first, r.resident_by_gb[i].second, model::block_count);
  out += row(2, "residency", res_str);
  out += row(3, "host", r.ram_total_bytes > 0 ? std::format("{} / {} free RAM", fmt_gb(r.ram_avail_bytes), fmt_gb(r.ram_total_bytes)) : "unknown");
  std::string roots_str;
  for (std::size_t i = 0; i < r.roots.size(); ++i) {
    if (i) roots_str += ", ";
    roots_str += r.roots[i].path.string() + " [" + r.roots[i].source + "]" + (r.roots[i].exists ? "" : " (missing)");
  }
  if (roots_str.empty()) roots_str = r.models_dir.string();
  const std::string write_part = r.write_dir.empty() ? std::string{} : (std::string(sep) + "write=" + r.write_dir.string());
  out += row(4, "models",
             roots_str.empty()
                 ? std::string("not found (create ~/.tela/models/{diffusion_models,text_encoders,vae,loras}, set TELA_MODELS / COMFYUI_MODELS, or pass --models <dir>)")
                 : std::format("{}{}{}{} H3 checkpoints{}text={} vae_enc={} vae_dec={} image_vae={} audio={}",
                               roots_str, write_part, sep, r.checkpoints.size(), sep,
                               r.has_text_encoder ? "ok" : "missing", r.has_video_vae_enc ? "ok" : "missing",
                               r.has_video_vae_dec ? (r.video_vae_dec_file.empty() ? "ok" : r.video_vae_dec_file) : "missing",
                               r.image_vae_file.empty() ? "none (optional: Comfy-Org/MiniMax-H3-Image vae/minimax_h3_image_vae_fp16.safetensors)" : r.image_vae_file, r.has_audio_vae ? "ok" : "missing"));
  if (!r.checkpoints.empty()) {
    std::string list;
    const std::size_t show = std::min<std::size_t>(r.checkpoints.size(), 4);
    for (std::size_t i = 0; i < show; ++i) {
      const auto& c = r.checkpoints[i];
      std::string sh;
      for (std::size_t j = 0; j < c.shadows.size(); ++j) sh += (j ? ", " : " (shadows ") + c.shadows[j];
      if (!sh.empty()) sh += ")";
      list += (i ? std::string(sep) : std::string{}) +
              std::format("{} [{} {}{}]{}", c.name, c.tag, fmt_gb(c.bytes), c.source.empty() ? "" : (" " + c.source), sh);
    }
    if (r.checkpoints.size() > show) list += std::format(" (+{} more)", r.checkpoints.size() - show);
    out += row(5, "weights", list);
  }
  std::uint64_t cache_bytes = 0;
  for (const auto& k : r.cache_keys) cache_bytes += k.bytes;
  std::string cache_str = std::format("{}{}{}{}{} keys ({})", r.cache_dir.string(), sep,
                                      r.cache_writable ? "writable" : "read-only", sep, r.cache_keys.size(), fmt_gb(cache_bytes));
  if (!r.cache_keys.empty()) {
    cache_str += " [";
    const std::size_t show = std::min<std::size_t>(r.cache_keys.size(), 3);
    for (std::size_t i = 0; i < show; ++i) cache_str += (i ? ", " : "") + r.cache_keys[i].name;
    if (r.cache_keys.size() > show) cache_str += ", ...";
    cache_str += "]";
  }
  out += row(6, "w4a4 cache", cache_str);
  out += row(7, "assets", std::format("preset={}{}act_scales={}", r.preset_path.empty() ? "none" : r.preset_path.string(), sep,
                                      r.act_scales_path.empty() ? "missing" : r.act_scales_path.filename().string()));
  const std::string ff_short = r.ffmpeg_ok ? r.ffmpeg_version.substr(0, r.ffmpeg_version.find(" Copyright")) : "missing";
  out += row(8, "media", std::format("ffmpeg={} ({}ffprobe={}{}codec_gazer={})", r.ffmpeg_ok ? "ok" : "missing",
                                     r.ffmpeg_ok ? ff_short + std::string(sep) : std::string{},
                                     r.ffprobe_ok ? "ok" : "missing", sep, r.codec_gazer ? "ok" : "missing"));
  return out;
}

namespace doctor {

inline int run(const std::vector<std::string>& args) {
  bool as_json = false;
  int device = 0;
  std::filesystem::path models_dir;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    const std::size_t eq = arg.find('=');
    const std::string_view flag = (eq == std::string_view::npos) ? arg : arg.substr(0, eq);
    auto need_val = [&]() -> std::string {
      if (eq != std::string_view::npos) return std::string(arg.substr(eq + 1));
      if (i + 1 >= args.size() || args[i + 1].starts_with("--"))
        throw std::runtime_error("doctor: missing value for " + std::string(flag));
      return args[++i];
    };
    if (flag == "--json" && eq == std::string_view::npos) as_json = true;
    else if (flag == "--device") {
      if (!read_integer(need_val(), device) || device < 0) throw std::runtime_error("doctor: --device must be a non-negative integer");
    } else if (flag == "--models") {
      models_dir = need_val();
      if (models_dir.empty()) throw std::runtime_error("doctor: missing value for --models");
    } else {
      throw std::runtime_error("doctor: unknown flag '" + std::string(arg) + "' (supported: --json, --device <n>, --models <dir>)");
    }
  }
  const DoctorReport report = collect_doctor_report(device, models_dir);
  const std::string out = as_json ? (to_json(report).dump(2) + "\n") : format_doctor_text(report, engine::has_colour(1));
  std::fwrite(out.data(), 1, out.size(), stdout);
  return report.is_healthy() ? 0 : 1;
}

}

}
