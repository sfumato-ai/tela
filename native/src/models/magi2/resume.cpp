#include "models/magi2/resume.h"

#include "core/json.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "core/sha256.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::magi2 {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_max_hash_header_bytes = std::size_t(64) << 20;
constexpr std::uint64_t k_payload_sample_bytes = std::uint64_t(64) << 10;

void hash_file_header_and_samples(Sha256& h, const fs::path& file_path) {
  std::error_code ec;
  if (!fs::is_regular_file(file_path, ec) || ec) {
    throw parse::ValidationError("resume: checkpoint file not found: " + parse::utf8_from_path(file_path),
                                 "checkpoint");
  }
  const std::uint64_t fsize = fs::file_size(file_path, ec);
  if (ec) {
    throw parse::ValidationError("resume: cannot stat checkpoint file: " + ec.message(), "checkpoint");
  }
  h.update_len_str(parse::utf8_from_path(file_path.filename()));
  h.update_val(fsize);

  std::ifstream in(file_path, std::ios::binary);
  if (!in) {
    throw parse::ValidationError("resume: cannot open checkpoint file: " + parse::utf8_from_path(file_path),
                                 "checkpoint");
  }

  auto hash_range = [&](std::uint64_t offset, std::uint64_t len) {
    if (len == 0u || offset >= fsize) return;
    const std::uint64_t clamped = std::min(len, fsize - offset);
    in.clear();
    in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    std::vector<char> buf(static_cast<std::size_t>(std::min<std::uint64_t>(clamped, std::uint64_t(1) << 20)));
    std::uint64_t rem = clamped;
    while (rem > 0u) {
      const std::size_t chunk = static_cast<std::size_t>(std::min<std::uint64_t>(rem, buf.size()));
      in.read(buf.data(), static_cast<std::streamsize>(chunk));
      const std::streamsize got = in.gcount();
      if (got <= 0) break;
      h.update(buf.data(), static_cast<std::size_t>(got));
      rem -= static_cast<std::uint64_t>(got);
    }
  };

  std::uint64_t payload_begin = 0u;
  const std::string ext = parse::ascii_lower(parse::utf8_from_path(file_path.extension()));
  if (ext == ".safetensors" && fsize >= 8u) {
    std::uint64_t hdr_len = 0u;
    in.read(reinterpret_cast<char*>(&hdr_len), 8);
    h.update_val(hdr_len);
    const std::uint64_t hdr_read = std::min<std::uint64_t>(hdr_len, std::min<std::uint64_t>(k_max_hash_header_bytes,
                                                                                             fsize - 8u));
    hash_range(8u, hdr_read);
    payload_begin = (hdr_len >= fsize - 8u) ? fsize : (8u + hdr_len);
  } else {
    const std::uint64_t head_read = std::min<std::uint64_t>(fsize, k_max_hash_header_bytes);
    hash_range(0u, head_read);
    payload_begin = head_read;
  }

  if (payload_begin < fsize) {
    const std::uint64_t payload_len = fsize - payload_begin;
    const std::uint64_t s0 = payload_begin;
    const std::uint64_t s1 = payload_begin + (payload_len / 2u);
    const std::uint64_t s2 =
        (payload_len > k_payload_sample_bytes) ? (fsize - k_payload_sample_bytes) : payload_begin;
    hash_range(s0, k_payload_sample_bytes);
    hash_range(s1, k_payload_sample_bytes);
    hash_range(s2, k_payload_sample_bytes);
  }
}

std::string to_hex(const Sha256::Digest& d) {
  static constexpr char k_hex[] = "0123456789abcdef";
  std::string out;
  out.resize(64);
  for (std::size_t i = 0; i < d.size(); ++i) {
    out[2 * i] = k_hex[(d[i] >> 4) & 0x0Fu];
    out[2 * i + 1] = k_hex[d[i] & 0x0Fu];
  }
  return out;
}

std::string require_meta(const std::unordered_map<std::string, std::string>& meta, std::string_view key) {
  const auto it = meta.find(std::string(key));
  if (it == meta.end() || it->second.empty()) {
    throw parse::ValidationError("resume: missing required metadata field '" + std::string(key) + "'", "resume");
  }
  return it->second;
}

int parse_meta_int(const std::unordered_map<std::string, std::string>& meta, std::string_view key) {
  const std::string raw = require_meta(meta, key);
  try {
    return parse::number<int>("resume." + std::string(key), raw, raw);
  } catch (const std::exception& e) {
    throw parse::ValidationError(std::string("resume: invalid integer for '") + std::string(key) + "': " + e.what(),
                                 "resume");
  }
}

std::int64_t parse_meta_i64(const std::unordered_map<std::string, std::string>& meta, std::string_view key) {
  const std::string raw = require_meta(meta, key);
  try {
    return parse::number<std::int64_t>("resume." + std::string(key), raw, raw);
  } catch (const std::exception& e) {
    throw parse::ValidationError(std::string("resume: invalid int64 for '") + std::string(key) + "': " + e.what(),
                                 "resume");
  }
}

float parse_meta_float(const std::unordered_map<std::string, std::string>& meta, std::string_view key) {
  const std::string raw = require_meta(meta, key);
  try {
    const float v = parse::number<float>("resume." + std::string(key), raw, raw);
    if (!std::isfinite(v)) {
      throw parse::ValidationError("resume: non-finite float for '" + std::string(key) + "'", "resume");
    }
    return v;
  } catch (const parse::ValidationError&) {
    throw;
  } catch (const std::exception& e) {
    throw parse::ValidationError(std::string("resume: invalid float for '") + std::string(key) + "': " + e.what(),
                                 "resume");
  }
}

std::vector<float> read_exact_f32_tensor(const Safetensors& st, std::string_view name,
                                         std::span<const std::int64_t> expected_shape) {
  if (!st.has(name)) {
    throw parse::ValidationError("resume: missing required tensor '" + std::string(name) + "'", "resume");
  }
  const TensorView& tv = st.at(name);
  if (tv.dtype != Dtype::f32) {
    throw parse::ValidationError("resume: tensor '" + std::string(name) + "' must be F32, got " +
                                     std::string(dtype_name(tv.dtype)),
                                 "resume");
  }
  if (tv.shape.size() != expected_shape.size()) {
    throw parse::ValidationError("resume: tensor '" + std::string(name) + "' rank mismatch (got " +
                                     format_shape(tv.shape) + ", expected " + format_shape(expected_shape) + ")",
                                 "resume");
  }
  std::size_t elems = 1u;
  for (std::size_t i = 0; i < expected_shape.size(); ++i) {
    if (tv.shape[i] != expected_shape[i] || expected_shape[i] <= 0) {
      throw parse::ValidationError("resume: tensor '" + std::string(name) + "' shape mismatch (got " +
                                       format_shape(tv.shape) + ", expected " + format_shape(expected_shape) + ")",
                                   "resume");
    }
    const auto d = static_cast<std::size_t>(expected_shape[i]);
    if (d > std::numeric_limits<std::size_t>::max() / elems) {
      throw parse::ValidationError("resume: tensor '" + std::string(name) + "' shape overflows size_t", "resume");
    }
    elems *= d;
  }
  if (elems > std::numeric_limits<std::size_t>::max() / sizeof(float) || tv.bytes != elems * sizeof(float)) {
    throw parse::ValidationError("resume: tensor '" + std::string(name) + "' byte size mismatch", "resume");
  }
  std::vector<float> out(elems);
  std::memcpy(out.data(), tv.data, tv.bytes);
  for (float v : out) {
    if (!std::isfinite(v)) {
      throw parse::ValidationError("resume: tensor '" + std::string(name) + "' contains non-finite value", "resume");
    }
  }
  return out;
}

std::string format_f32_exact(float v) { return std::format("{:.9g}", v); }

}  // namespace

std::string_view sampler_tag(model::Sampler sampler) noexcept {
  for (const auto& [name, s] : model::sampler_names) {
    if (s == sampler) return name;
  }
  return "euler";
}

std::string compute_checkpoint_hash(const fs::path& ckpt_path) {
  if (ckpt_path.empty()) {
    throw parse::ValidationError("resume: checkpoint path is empty", "checkpoint");
  }
  const fs::path resolved = Safetensors::try_resolve_checkpoint_path(ckpt_path).value_or(ckpt_path);
  Sha256 h;
  h.update_str("magi2-ckpt-v2:");
  hash_file_header_and_samples(h, resolved);

  const std::string ext = parse::ascii_lower(parse::utf8_from_path(resolved.extension()));
  if (ext == ".json") {
    const std::string raw = os::read_file_bounded(resolved, std::size_t(64) << 20, "checkpoint index");
    const nlohmann::json j = parse::json_checked(raw);
    if (!j.is_object() || !j.contains("weight_map") || !j.at("weight_map").is_object()) {
      throw parse::ValidationError("resume: malformed checkpoint index (missing weight_map object)", "checkpoint");
    }
    const auto& weight_map = j.at("weight_map");
    if (weight_map.empty()) {
      throw parse::ValidationError("resume: empty weight_map in checkpoint index", "checkpoint");
    }
    std::set<std::string> shards;
    for (const auto& [k, v] : weight_map.items()) {
      (void)k;
      if (!v.is_string()) {
        throw parse::ValidationError("resume: non-string shard entry in weight_map", "checkpoint");
      }
      const std::string shard_name = v.get<std::string>();
      if (!is_safe_relative_shard(shard_name)) {
        throw parse::ValidationError("resume: unsafe shard path '" + shard_name + "'", "checkpoint");
      }
      shards.insert(shard_name);
    }
    const fs::path base_dir = resolved.parent_path();
    for (const std::string& shard_name : shards) {
      const fs::path sp = base_dir / parse::path_from_utf8(shard_name);
      std::error_code ec;
      if (!fs::is_regular_file(sp, ec) || ec) {
        throw parse::ValidationError("resume: missing checkpoint shard '" + shard_name + "'", "checkpoint");
      }
      hash_file_header_and_samples(h, sp);
    }
  }
  return to_hex(h.digest());
}

void save_step_checkpoint(const fs::path& path, const ResumeMetadata& meta, std::span<const float> video_xt,
                          std::array<std::int64_t, 4> video_shape, std::span<const float> audio_xt,
                          std::array<std::int64_t, 2> audio_shape, std::span<const float> prev_x0_video,
                          std::span<const float> prev_x0_audio) {
  if (path.empty()) {
    throw parse::ValidationError("resume: save path must not be empty", "resume");
  }
  if (!path.parent_path().empty()) {
    fs::create_directories(path.parent_path());
  }
  if (meta.family != "magi2") {
    throw parse::ValidationError("resume: family must be 'magi2'", "resume");
  }
  if (meta.checkpoint_hash.empty()) {
    throw parse::ValidationError("resume: checkpoint_hash must not be empty", "resume");
  }
  if (meta.total_steps <= 0 || meta.step < 0 || meta.step >= meta.total_steps) {
    throw parse::ValidationError("resume: step out of range [0, total_steps)", "resume");
  }
  if (!std::isfinite(meta.sigma_v) || !std::isfinite(meta.sigma_a) || !std::isfinite(meta.shift_v) ||
      !std::isfinite(meta.shift_a) || !std::isfinite(meta.fps)) {
    throw parse::ValidationError("resume: metadata contains non-finite float", "resume");
  }

  std::vector<std::pair<std::string, TensorView>> tensors;
  tensors.reserve(4);
  tensors.emplace_back("video_xt", TensorView{
                                       .dtype = Dtype::f32,
                                       .shape = {video_shape[0], video_shape[1], video_shape[2], video_shape[3]},
                                       .data = reinterpret_cast<const std::byte*>(video_xt.data()),
                                       .bytes = video_xt.size() * sizeof(float),
                                   });
  if (!audio_xt.empty()) {
    tensors.emplace_back("audio_xt", TensorView{
                                         .dtype = Dtype::f32,
                                         .shape = {audio_shape[0], audio_shape[1]},
                                         .data = reinterpret_cast<const std::byte*>(audio_xt.data()),
                                         .bytes = audio_xt.size() * sizeof(float),
                                     });
  }
  if (!prev_x0_video.empty()) {
    tensors.emplace_back("prev_x0_video", TensorView{
                                              .dtype = Dtype::f32,
                                              .shape = {video_shape[0], video_shape[1], video_shape[2], video_shape[3]},
                                              .data = reinterpret_cast<const std::byte*>(prev_x0_video.data()),
                                              .bytes = prev_x0_video.size() * sizeof(float),
                                          });
  }
  if (!prev_x0_audio.empty()) {
    tensors.emplace_back("prev_x0_audio", TensorView{
                                              .dtype = Dtype::f32,
                                              .shape = {audio_shape[0], audio_shape[1]},
                                              .data = reinterpret_cast<const std::byte*>(prev_x0_audio.data()),
                                              .bytes = prev_x0_audio.size() * sizeof(float),
                                          });
  }

  const std::vector<std::pair<std::string, std::string>> md = {
      {"family", meta.family},
      {"checkpoint_hash", meta.checkpoint_hash},
      {"step", std::to_string(meta.step)},
      {"total_steps", std::to_string(meta.total_steps)},
      {"sampler", meta.sampler},
      {"seed", std::to_string(meta.seed)},
      {"shift_v", format_f32_exact(meta.shift_v)},
      {"shift_a", format_f32_exact(meta.shift_a)},
      {"fps", format_f32_exact(meta.fps)},
      {"width", std::to_string(meta.width)},
      {"height", std::to_string(meta.height)},
      {"sigma_v", format_f32_exact(meta.sigma_v)},
      {"sigma_a", format_f32_exact(meta.sigma_a)},
  };

  write_safetensors(path, tensors, md);
}

ResumeState load_step_checkpoint(const fs::path& path, const ResumeExpectation& expected) {
  if (path.empty()) {
    throw parse::ValidationError("resume: path must not be empty", "resume");
  }
  if (expected.vid_channels <= 0) {
    throw parse::ValidationError("resume: expected vid_channels must be positive", "resume");
  }
  if (expected.n_audio > 0 && expected.aud_channels <= 0) {
    throw parse::ValidationError("resume: expected aud_channels must be positive when n_audio > 0", "resume");
  }
  if (model::history_count(expected.sampler) > 1) {
    throw parse::ValidationError("resume: 2-history samplers (unipc) are not supported for step resume", "resume");
  }
  std::unique_ptr<Safetensors> st;
  try {
    st = std::make_unique<Safetensors>(path);
  } catch (const std::exception& e) {
    throw parse::ValidationError(std::string("resume: failed to open checkpoint: ") + e.what(), "resume");
  }

  const auto& md = st->metadata();
  ResumeState out{};
  out.meta.family = require_meta(md, "family");
  if (out.meta.family != "magi2") {
    throw parse::ValidationError("resume: expected family='magi2', got '" + out.meta.family + "'", "resume");
  }
  out.meta.checkpoint_hash = require_meta(md, "checkpoint_hash");
  if (expected.checkpoint_hash.empty() || out.meta.checkpoint_hash != expected.checkpoint_hash) {
    throw parse::ValidationError("resume: checkpoint_hash mismatch (checkpoint='" + out.meta.checkpoint_hash +
                                     "', current='" + expected.checkpoint_hash + "')",
                                 "resume");
  }

  out.meta.step = parse_meta_int(md, "step");
  out.meta.total_steps = parse_meta_int(md, "total_steps");
  if (out.meta.total_steps <= 0 || out.meta.total_steps != expected.total_steps) {
    throw parse::ValidationError("resume: total_steps mismatch (checkpoint=" + std::to_string(out.meta.total_steps) +
                                     ", current=" + std::to_string(expected.total_steps) + ")",
                                 "resume");
  }
  if (out.meta.step < 0 || out.meta.step >= out.meta.total_steps) {
    throw parse::ValidationError("resume: step=" + std::to_string(out.meta.step) +
                                     " must be in [0, total_steps=" + std::to_string(out.meta.total_steps) + ")",
                                 "resume");
  }

  out.meta.sampler = parse::ascii_lower(parse::trim(require_meta(md, "sampler")));
  const std::string_view expected_sampler = sampler_tag(expected.sampler);
  if (out.meta.sampler != expected_sampler) {
    throw parse::ValidationError("resume: sampler mismatch (checkpoint='" + out.meta.sampler + "', current='" +
                                     std::string(expected_sampler) + "')",
                                 "resume");
  }

  out.meta.seed = parse_meta_i64(md, "seed");
  if (out.meta.seed != expected.seed) {
    throw parse::ValidationError("resume: seed mismatch (checkpoint=" + std::to_string(out.meta.seed) +
                                     ", current=" + std::to_string(expected.seed) + ")",
                                 "resume");
  }
  out.meta.shift_v = parse_meta_float(md, "shift_v");
  out.meta.shift_a = parse_meta_float(md, "shift_a");
  out.meta.fps = parse_meta_float(md, "fps");
  out.meta.width = parse_meta_int(md, "width");
  out.meta.height = parse_meta_int(md, "height");
  out.meta.sigma_v = parse_meta_float(md, "sigma_v");
  out.meta.sigma_a = parse_meta_float(md, "sigma_a");

  if (std::abs(out.meta.shift_v - expected.shift_v) > 1e-4f) {
    throw parse::ValidationError("resume: shift_v mismatch", "resume");
  }
  if (std::abs(out.meta.shift_a - expected.shift_a) > 1e-4f) {
    throw parse::ValidationError("resume: shift_a mismatch", "resume");
  }
  if (std::abs(out.meta.fps - expected.fps) > 1e-4f) {
    throw parse::ValidationError("resume: fps mismatch", "resume");
  }
  if (out.meta.width != expected.width || out.meta.height != expected.height) {
    throw parse::ValidationError("resume: video dimensions mismatch (checkpoint=" + std::to_string(out.meta.width) +
                                     "x" + std::to_string(out.meta.height) + ", current=" +
                                     std::to_string(expected.width) + "x" + std::to_string(expected.height) + ")",
                                 "resume");
  }
  if (out.meta.sigma_v < 0.0f || out.meta.sigma_v > 1.0f || out.meta.sigma_a < 0.0f || out.meta.sigma_a > 1.0f) {
    throw parse::ValidationError("resume: sigma_v and sigma_a must be finite in [0, 1]", "resume");
  }
  if (out.meta.step > 0 && !expected.expected_video_ts.empty()) {
    const auto idx = static_cast<std::size_t>(out.meta.step - 1);
    if (idx >= expected.expected_video_ts.size() ||
        std::abs(out.meta.sigma_v - expected.expected_video_ts[idx]) > 1e-4f) {
      throw parse::ValidationError("resume: sigma_v disagrees with active schedule at step " +
                                       std::to_string(out.meta.step),
                                   "resume");
    }
  }
  if (out.meta.step > 0 && !expected.expected_audio_ts.empty()) {
    const auto idx = static_cast<std::size_t>(out.meta.step - 1);
    if (idx >= expected.expected_audio_ts.size() ||
        std::abs(out.meta.sigma_a - expected.expected_audio_ts[idx]) > 1e-4f) {
      throw parse::ValidationError("resume: sigma_a disagrees with active schedule at step " +
                                       std::to_string(out.meta.step),
                                   "resume");
    }
  }

  out.video_shape = {expected.vid_channels, expected.lat_t, expected.lat_h, expected.lat_w};
  out.video_xt = read_exact_f32_tensor(*st, "video_xt", out.video_shape);

  const bool expect_audio = expected.n_audio > 0;
  const bool has_audio_tensor = st->has("audio_xt");
  if (expect_audio != has_audio_tensor) {
    throw parse::ValidationError(
        expect_audio ? "resume: audio expected (n_audio > 0) but checkpoint has no 'audio_xt'"
                     : "resume: checkpoint contains 'audio_xt' but current render has audio disabled (n_audio == 0)",
        "resume");
  }
  if (!expect_audio && st->has("prev_x0_audio")) {
    throw parse::ValidationError("resume: checkpoint contains 'prev_x0_audio' but current render has n_audio == 0",
                                 "resume");
  }
  if (expect_audio) {
    out.audio_shape = {expected.n_audio, expected.aud_channels};
    out.audio_xt = read_exact_f32_tensor(*st, "audio_xt", out.audio_shape);
  }

  const bool need_hist = (expected.sampler == model::Sampler::dpmpp_2m) && (out.meta.step > 0);
  if (need_hist) {
    out.prev_x0_video = read_exact_f32_tensor(*st, "prev_x0_video", out.video_shape);
    if (expected.n_audio > 0) {
      out.prev_x0_audio = read_exact_f32_tensor(*st, "prev_x0_audio", out.audio_shape);
    }
  } else {
    if (st->has("prev_x0_video")) {
      out.prev_x0_video = read_exact_f32_tensor(*st, "prev_x0_video", out.video_shape);
    }
    if (expected.n_audio > 0 && st->has("prev_x0_audio")) {
      out.prev_x0_audio = read_exact_f32_tensor(*st, "prev_x0_audio", out.audio_shape);
    }
  }
  return out;
}

}  // namespace tela::models::magi2
