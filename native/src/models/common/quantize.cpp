#include "models/common/quantize.h"

#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/sha256.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/nvfp4_format.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace h3::quant {
namespace {

bool is_readable_file(const std::filesystem::path& path) {
  std::error_code ec;
  return std::filesystem::is_regular_file(path, ec) && !ec && bool(std::ifstream(path, std::ios::binary));
}

std::optional<std::filesystem::path> probe_act_scales_file(std::string_view filename,
                                                           const std::filesystem::path& checkpoint,
                                                           const std::filesystem::path& extra_dir,
                                                           std::span<const parse::ModelRoot> roots) {
  if (filename.empty()) return std::nullopt;
  std::optional<std::filesystem::path> hit;
  auto check = [&](const std::filesystem::path& dir) {
    if (!hit && !dir.empty() && is_readable_file(dir / filename)) hit = dir / filename;
  };
  if (!checkpoint.empty()) check(checkpoint.parent_path());
  for (const parse::ModelRoot& rt : roots) {
    check(rt.dir);
    check(rt.dir / "diffusion_models");
  }
  if (const auto exe_dir = os::executable_dir(); !exe_dir.empty()) {
    for (const char* rel : {"assets", "../assets", "../../assets", "../../../assets"}) check(exe_dir / rel);
  }
#ifdef H3_ASSETS_DIR
  check(std::filesystem::path(H3_ASSETS_DIR));
#endif
  check(extra_dir);
  check("native/assets");
  check("assets");
  return hit;
}

std::string read_interior_probes(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("nvfp4: cannot open checkpoint " + path.string());
  f.seekg(0, std::ios::end);
  const std::streampos end_pos = f.tellg();
  if (end_pos < 0) throw std::runtime_error("nvfp4: cannot stat checkpoint " + path.string());
  const std::uint64_t size_bytes = static_cast<std::uint64_t>(end_pos);
  constexpr std::uint64_t k_head_tail_bytes = 65536;
  constexpr std::size_t k_probe_count = 4, k_probe_bytes = 16384;
  if (size_bytes <= 2 * k_head_tail_bytes) return {};
  const std::uint64_t interior_bytes = size_bytes - 2 * k_head_tail_bytes;
  const std::size_t chunk_bytes = static_cast<std::size_t>(std::min<std::uint64_t>(k_probe_bytes, interior_bytes));
  const std::uint64_t span_bytes = interior_bytes > chunk_bytes ? (interior_bytes - chunk_bytes) : 0;
  std::string out, buf(chunk_bytes, '\0');
  out.reserve(k_probe_count * chunk_bytes);
  for (std::size_t i = 0; i < k_probe_count; ++i) {
    const std::uint64_t off = k_head_tail_bytes + (span_bytes * i) / (k_probe_count - 1);
    f.seekg(static_cast<std::streamoff>(off), std::ios::beg);
    if (!f.read(buf.data(), static_cast<std::streamsize>(chunk_bytes)))
      throw std::runtime_error("nvfp4: interior probe read failed on " + path.string());
    out.append(buf);
  }
  return out;
}

bool parse_u64(std::string_view sv, std::uint64_t& out) {
  if (sv.empty()) return false;
  const auto [end, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), out);
  return ec == std::errc{} && end == sv.data() + sv.size();
}

std::optional<std::uint64_t> parse_tmp_pid(std::string_view filename) {
  constexpr std::string_view k_marker = ".tmp.";
  const std::size_t pos = filename.rfind(k_marker);
  if (pos == std::string_view::npos) return std::nullopt;
  const std::string_view rest = filename.substr(pos + k_marker.size());
  const std::size_t dot = rest.find('.');
  std::uint64_t pid = 0, seq = 0;
  if (dot != std::string_view::npos && !parse_u64(rest.substr(dot + 1), seq)) return std::nullopt;
  if (!parse_u64(dot == std::string_view::npos ? rest : rest.substr(0, dot), pid) || pid == 0) return std::nullopt;
  return pid;
}

bool matches_probe_layer(const Safetensors& file, Format format, std::string_view root, std::string_view probe_layer) {
  const std::string base = std::string(root) + std::string(probe_layer);
  if (format == Format::w4a4) return file.has(base + ".q_weight");
  return file.has(base + ".weight") && file.has(base + ".weight_scale") && file.has(base + ".weight_scale_2") &&
         file.at(base + ".weight").dtype == Dtype::u8 && file.at(base + ".weight_scale").dtype == Dtype::f8_e4m3 &&
         file.at(base + ".weight_scale_2").dtype == Dtype::f32;
}

}

namespace detail {

void unlink_corrupt_cache(std::string_view tag, const std::filesystem::path& cache_path,
                          std::string_view reason) noexcept {
  log(tag, std::format("warning: removing corrupt/stale cache {} ({}); recalibrating",
                       cache_path.filename().string(), reason));
  std::error_code ec;
  std::filesystem::remove(cache_path, ec);
}

int parse_nvfp4_hadamard(const Safetensors& file, const std::filesystem::path& path) {
  const auto it = file.metadata().find("hadamard");
  if (it == file.metadata().end() || it->second.empty() || it->second == "none" || it->second == "0" ||
      it->second == "false")
    return 0;
  if (it->second == "16") return linear::nvfp4::k_block_elems;
  throw std::runtime_error(path.string() + ": unsupported NVFP4 hadamard metadata '" + it->second +
                           "' (expected '16' or 'none')");
}

std::string hash_hessian_manifests(const std::filesystem::path& dir) {
  Sha256 sha;
  bool hashed = false;
  for (auto [pfx, rel] : std::array<std::pair<std::string_view, const char*>, 3>{
           {{"f=", "manifest.json"}, {"|v=", "video/manifest.json"}, {"|a=", "audio/manifest.json"}}}) {
    std::ifstream f(dir / rel, std::ios::binary);
    if (!f) continue;
    sha.update_str(pfx);
    char buf[16384];
    while (f.read(buf, sizeof(buf)) || f.gcount() > 0)
      sha.update(reinterpret_cast<const std::uint8_t*>(buf), static_cast<std::size_t>(f.gcount()));
    hashed = true;
  }
  return hashed ? sha.hex16() : dir.string();
}

}

LayerBounds layer_bounds(std::span<const LinearSpec> specs) {
  LayerBounds out;
  for (const LinearSpec& sp : specs) {
    out.max_rows = std::max(out.max_rows, sp.rows);
    out.max_cols = std::max(out.max_cols, sp.cols);
    out.max_rank = std::max(out.max_rank, sp.rank);
  }
  return out;
}

std::optional<std::string_view> detect_block_prefix(const Safetensors& file, Format format,
                                                    std::string_view probe_layer,
                                                    std::span<const std::string_view> candidate_roots) {
  for (std::string_view root : candidate_roots) {
    if (matches_probe_layer(file, format, root, probe_layer)) return root;
  }
  return std::nullopt;
}

bool has_quant_blocks(const Safetensors& file, Format format, std::string_view probe_layer,
                      std::span<const std::string_view> candidate_roots) {
  return detect_block_prefix(file, format, probe_layer, candidate_roots).has_value();
}

std::filesystem::path resolve_act_scales(const std::filesystem::path& explicit_path,
                                         const std::filesystem::path& checkpoint, const ActScalesSpec& spec,
                                         bool* used_fallback, std::span<const parse::ModelRoot> model_roots) {
  if (used_fallback) *used_fallback = false;
  if (!explicit_path.empty()) {
    if (!is_readable_file(explicit_path))
      throw std::runtime_error("nvfp4: explicit --act-scales file not found or unreadable: " + explicit_path.string());
    return explicit_path;
  }
  std::vector<parse::ModelRoot> default_roots;
  if (model_roots.empty()) {
    default_roots = parse::model_search_roots();
    model_roots = default_roots;
  }
  const std::string_view label = spec.model_label.empty() ? "model" : spec.model_label;
  if (!spec.primary_filename.empty()) {
    if (const auto found = probe_act_scales_file(spec.primary_filename, checkpoint, {}, model_roots); found) return *found;
    if (!spec.fallback_filename.empty()) {
      const auto fb = probe_act_scales_file(spec.fallback_filename, checkpoint, {}, model_roots);
      if (!fb) {
        throw std::runtime_error(std::format(
            "nvfp4 auto-calibration for {} requires {} or {} (pass --act-scales <path>)", label,
            spec.primary_filename, spec.fallback_filename));
      }
      if (const auto found = probe_act_scales_file(spec.primary_filename, {}, fb->parent_path(), model_roots); found) return *found;
      if (used_fallback) *used_fallback = true;
      log("nvfp4", std::format("warning: {} checkpoint has no {}; falling back to {} (pass --act-scales <path>)",
                               label, spec.primary_filename, fb->filename().string()));
      return *fb;
    }
    throw std::runtime_error(std::format("nvfp4 auto-calibration for {} requires {} (pass --act-scales <path>)", label,
                                         spec.primary_filename));
  }
  if (!spec.fallback_filename.empty()) {
    if (const auto fb = probe_act_scales_file(spec.fallback_filename, checkpoint, {}, model_roots); fb) return *fb;
    throw std::runtime_error(std::format("nvfp4 auto-calibration for {} requires {} (pass --act-scales <path>)", label,
                                         spec.fallback_filename));
  }
  throw std::runtime_error("nvfp4 auto-calibration requires --act-scales <path>");
}

std::string build_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                            const std::filesystem::path& act_scales_path,
                            const std::filesystem::path& adapter_overlay, std::string_view tag_override,
                            const linear::int4::CalibrateOptions* opts_override) {
  linear::int4::CacheKeyInputs kin{
      .checkpoint = checkpoint, .fold_loras = {}, .act_scales = act_scales_path, .adapter_overlay = adapter_overlay};
  for (const lora::File& lf : stack.files) {
    if (lf.apply != lora::Apply::fold) continue;
    const std::uint64_t fsz = std::filesystem::exists(lf.path) ? std::filesystem::file_size(lf.path) : 0;
    kin.fold_loras.push_back({lf.path.filename().string(), lf.strength, fsz, lf.path});
  }
  return linear::int4::compute_cache_key(kin, tag_override, opts_override);
}

std::string nvfp4_cache_tag(int hadamard, int svd_rank, int schema_version, std::string_view calibration) {
  return std::format("{}v{}|blk={}|svd_rank={}|cal={}|", linear::nvfp4::calib_cache_tag(hadamard), schema_version,
                     linear::nvfp4::k_block_elems, svd_rank, calibration);
}

std::string build_nvfp4_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                  const std::filesystem::path& act_scales_path,
                                  const std::filesystem::path& adapter_overlay, int hadamard, int svd_rank,
                                  int schema_version, std::string_view calibration) {
  std::string tag = nvfp4_cache_tag(hadamard, svd_rank, schema_version, calibration);
  if (const std::string probes = read_interior_probes(checkpoint); !probes.empty())
    tag += "interior=" + probes + "|";
  return build_cache_key(checkpoint, stack, act_scales_path, adapter_overlay, tag);
}

std::optional<Safetensors> try_open_nvfp4_cache(const std::filesystem::path& cache_path, int expected_hadamard,
                                                std::string_view expected_cache_tag, std::size_t expected_tensors,
                                                std::string_view probe_layer,
                                                std::span<const std::string_view> candidate_roots) {
  if (!std::filesystem::exists(cache_path)) return std::nullopt;
  std::optional<Safetensors> cached;
  try {
    cached.emplace(cache_path);
    const auto& meta = cached->metadata();
    if (const auto it = meta.find("format"); it == meta.end() || it->second != "nvfp4")
      throw std::runtime_error("metadata format mismatch (expected 'nvfp4')");
    if (const auto it = meta.find("cache_tag"); it == meta.end() || it->second != expected_cache_tag)
      throw std::runtime_error("metadata cache_tag mismatch");
    if (detail::parse_nvfp4_hadamard(*cached, cache_path) != expected_hadamard)
      throw std::runtime_error("metadata hadamard mismatch");
    if (cached->names().size() != expected_tensors)
      throw std::runtime_error(
          std::format("tensor count mismatch (got {}, expected {})", cached->names().size(), expected_tensors));
    if (expected_tensors >= 4 && !has_quant_blocks(*cached, Format::nvfp4, probe_layer, candidate_roots))
      throw std::runtime_error("missing NVFP4 probe tensors");
    return cached;
  } catch (const std::exception& err) {
    cached.reset();
    detail::unlink_corrupt_cache("nvfp4", cache_path, err.what());
    return std::nullopt;
  }
}

std::size_t sweep_stale_temps(const std::filesystem::path& cache_dir, std::string_view log_tag) noexcept {
  std::error_code ec;
  if (cache_dir.empty() || !std::filesystem::is_directory(cache_dir, ec) || ec) return 0;
  std::size_t removed = 0;
  for (const auto& entry : std::filesystem::directory_iterator(cache_dir, ec)) {
    if (ec) break;
    std::error_code file_ec;
    if (!entry.is_regular_file(file_ec) || file_ec) continue;
    const auto pid_opt = parse_tmp_pid(entry.path().filename().string());
    if (!pid_opt || os::is_process_alive(*pid_opt)) continue;
    if (std::filesystem::remove(entry.path(), file_ec) && !file_ec) ++removed;
  }
  if (removed > 0) log(log_tag, std::format("swept {} stale orphan .tmp file(s) from {}", removed, cache_dir.string()));
  return removed;
}

}
