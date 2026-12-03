#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/sha256.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/hessian_gptq.h"
#include "kernels/linear/nvfp4_format.h"
#include "kernels/linear/nvfp4_internal.h"
#include "models/dit/weights_internal.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <cerrno>
#  include <csignal>
#  include <sys/types.h>
#endif

namespace h3::model {
namespace {

using bf16 = __nv_bfloat16;
using Clock = std::chrono::steady_clock;

constexpr int k_nvfp4_cache_schema_version = 4;
constexpr std::string_view k_nvfp4_calibration_name = linear::nvfp4::k_calib_name_v2;
constexpr std::string_view k_nvfp4_hessian_calibration_name = "hessian_nvfp4_schur_r32";
constexpr std::string_view k_image_act_scales_file = "h3-image-act-scales.safetensors";

bool is_nvfp4_probe_layer(const Safetensors& file, std::string_view pfx) {
  const std::string base = std::string(pfx) + "blocks.0.attn.qkv_proj";
  if (!file.has(base + ".weight") || !file.has(base + ".weight_scale") || !file.has(base + ".weight_scale_2"))
    return false;
  const TensorView& w = file.at(base + ".weight");
  const TensorView& ws = file.at(base + ".weight_scale");
  const TensorView& ws2 = file.at(base + ".weight_scale_2");
  return w.dtype == Dtype::u8 && ws.dtype == Dtype::f8_e4m3 && ws2.dtype == Dtype::f32;
}

std::optional<std::string_view> nvfp4_block_prefix(const Safetensors& file) {
  if (is_nvfp4_probe_layer(file, detail::root)) return detail::root;
  if (is_nvfp4_probe_layer(file, "")) return std::string_view("");
  return std::nullopt;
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

bool is_readable_regular_file(const std::filesystem::path& path) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec) || ec) return false;
  std::ifstream f(path, std::ios::binary);
  return bool(f);
}

std::optional<std::filesystem::path> probe_image_act_scales(const std::filesystem::path& checkpoint,
                                                            const std::filesystem::path& ref2va_dir) {
  std::vector<std::filesystem::path> cands;
  if (!checkpoint.empty() && !checkpoint.parent_path().empty())
    cands.push_back(checkpoint.parent_path() / k_image_act_scales_file);
  if (const std::filesystem::path models_dir = parse::resolve_models_dir(); !models_dir.empty()) {
    cands.push_back(models_dir / k_image_act_scales_file);
    cands.push_back(models_dir / "diffusion_models" / k_image_act_scales_file);
  }
  if (const std::filesystem::path exe_dir = os::executable_dir(); !exe_dir.empty()) {
    for (const char* rel : {"assets", "../assets", "../../assets", "../../../assets"})
      cands.push_back(exe_dir / rel / k_image_act_scales_file);
  }
  if (!ref2va_dir.empty()) cands.push_back(ref2va_dir / k_image_act_scales_file);
  cands.push_back(std::filesystem::path("native/assets") / k_image_act_scales_file);
  cands.push_back(std::filesystem::path("assets") / k_image_act_scales_file);
  for (const auto& p : cands) {
    if (is_readable_regular_file(p)) return p;
  }
  return std::nullopt;
}

std::string read_interior_probes(const std::filesystem::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("nvfp4: cannot open checkpoint " + path.string());
  f.seekg(0, std::ios::end);
  const std::streampos end_pos = f.tellg();
  if (end_pos < 0) throw std::runtime_error("nvfp4: cannot stat checkpoint " + path.string());
  const std::uint64_t size_bytes = static_cast<std::uint64_t>(end_pos);
  constexpr std::uint64_t k_head_tail_bytes = 65536;
  constexpr std::size_t k_probe_count = 4;
  constexpr std::size_t k_probe_bytes = 16384;
  if (size_bytes <= 2 * k_head_tail_bytes) return {};
  const std::uint64_t interior_bytes = size_bytes - 2 * k_head_tail_bytes;
  const std::size_t chunk_bytes = static_cast<std::size_t>(std::min<std::uint64_t>(k_probe_bytes, interior_bytes));
  const std::uint64_t span_bytes = interior_bytes > chunk_bytes ? (interior_bytes - chunk_bytes) : 0;
  std::string out;
  out.reserve(k_probe_count * chunk_bytes);
  std::string buf(chunk_bytes, '\0');
  for (std::size_t i = 0; i < k_probe_count; ++i) {
    const std::uint64_t off = k_head_tail_bytes + (span_bytes * i) / (k_probe_count - 1);
    f.seekg(static_cast<std::streamoff>(off), std::ios::beg);
    if (!f.read(buf.data(), static_cast<std::streamsize>(chunk_bytes)))
      throw std::runtime_error("nvfp4: interior probe read failed on " + path.string());
    out.append(buf);
  }
  return out;
}

std::optional<std::uint64_t> parse_tmp_pid(std::string_view filename) {
  constexpr std::string_view k_marker = ".tmp.";
  const std::size_t pos = filename.rfind(k_marker);
  if (pos == std::string_view::npos) return std::nullopt;
  const std::string_view rest = filename.substr(pos + k_marker.size());
  if (rest.empty()) return std::nullopt;
  const std::size_t dot = rest.find('.');
  const std::string_view pid_sv = dot == std::string_view::npos ? rest : rest.substr(0, dot);
  if (pid_sv.empty()) return std::nullopt;
  if (dot != std::string_view::npos) {
    const std::string_view seq_sv = rest.substr(dot + 1);
    if (seq_sv.empty()) return std::nullopt;
    std::uint64_t seq = 0;
    const auto [seq_end, seq_ec] = std::from_chars(seq_sv.data(), seq_sv.data() + seq_sv.size(), seq);
    if (seq_ec != std::errc{} || seq_end != seq_sv.data() + seq_sv.size()) return std::nullopt;
  }
  std::uint64_t pid = 0;
  const auto [pid_end, pid_ec] = std::from_chars(pid_sv.data(), pid_sv.data() + pid_sv.size(), pid);
  if (pid_ec != std::errc{} || pid_end != pid_sv.data() + pid_sv.size() || pid == 0) return std::nullopt;
  return pid;
}

bool is_process_alive(std::uint64_t pid) noexcept {
  if (pid == 0) return true;
  if (pid == os::process_id()) return true;
#ifdef _WIN32
  if (pid > std::numeric_limits<DWORD>::max()) return false;
  HANDLE h = ::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
  if (!h) return ::GetLastError() == ERROR_ACCESS_DENIED;
  DWORD code = 0;
  const bool alive = ::GetExitCodeProcess(h, &code) != 0 && code == STILL_ACTIVE;
  ::CloseHandle(h);
  return alive;
#else
  if (pid > static_cast<std::uint64_t>(std::numeric_limits<pid_t>::max())) return false;
  if (::kill(static_cast<pid_t>(pid), 0) == 0) return true;
  return errno != ESRCH;
#endif
}

void unlink_corrupt_cache(const std::filesystem::path& cache_path, std::string_view reason) noexcept {
  log("nvfp4", std::format("warning: removing corrupt/stale cache {} ({}); recalibrating",
                           cache_path.filename().string(), reason));
  std::error_code ec;
  std::filesystem::remove(cache_path, ec);
}

struct Nvfp4LayerViews {
  const TensorView* w = nullptr;
  const TensorView* ws = nullptr;
  const TensorView* ws2 = nullptr;
  const TensorView* sm = nullptr;
  const TensorView* lu = nullptr;
  const TensorView* ld = nullptr;
  int rank = 0;
};

Nvfp4LayerViews inspect_nvfp4_layer(const Safetensors& file, const std::filesystem::path& path,
                                    std::string_view prefix, const lora::Linear& lin) {
  const std::string pfx = std::string(prefix) + detail::strip_diffusion_prefix(lin.key);
  if (file.has(pfx + ".comfy_quant")) {
    const TensorView& cq = file.at(pfx + ".comfy_quant");
    const std::string_view text(reinterpret_cast<const char*>(cq.data), cq.bytes);
    if (text.find("nvfp4") != std::string_view::npos) {
      throw std::runtime_error(path.string() + ": unsupported ComfyUI NVFP4 checkpoint (" + pfx +
                               ".comfy_quant uses CUTLASS 128x4 swizzled scales; export linear ModelOpt scales via "
                               "`tela quantize --format nvfp4`)");
    }
  }
  const TensorView& w = file.at(pfx + ".weight");
  const TensorView& ws = file.at(pfx + ".weight_scale");
  const TensorView& ws2 = file.at(pfx + ".weight_scale_2");
  if (w.dtype != Dtype::u8 || ws.dtype != Dtype::f8_e4m3 || ws2.dtype != Dtype::f32)
    throw std::runtime_error(path.string() + ": unexpected NVFP4 dtype on " + pfx);
  const bool valid_s2_shape = ws2.shape.empty() || (ws2.shape.size() == 1 && ws2.shape[0] == 1);
  if (w.shape != std::vector<std::int64_t>{lin.rows, lin.cols / 2} ||
      ws.shape != std::vector<std::int64_t>{lin.rows, lin.cols / linear::nvfp4::k_block_elems} ||
      !valid_s2_shape || ws2.bytes != sizeof(float))
    throw std::runtime_error(path.string() + ": NVFP4 tensor shape mismatch on " + pfx);
  const TensorView* sm = nullptr;
  if (file.has(pfx + ".smooth_scale")) {
    sm = &file.at(pfx + ".smooth_scale");
    if (sm->dtype != Dtype::bf16 || sm->shape != std::vector<std::int64_t>{lin.cols})
      throw std::runtime_error(path.string() + ": unexpected NVFP4 smooth_scale dtype/shape on " + pfx);
  }
  const bool has_lu = file.has(pfx + ".lora_up");
  const bool has_ld = file.has(pfx + ".lora_down");
  if (has_lu != has_ld)
    throw std::runtime_error(path.string() + ": partial NVFP4 SVDQuant factors on " + pfx);
  const TensorView *lu = nullptr, *ld = nullptr;
  int rank = 0;
  if (has_lu) {
    lu = &file.at(pfx + ".lora_up");
    ld = &file.at(pfx + ".lora_down");
    if (lu->dtype != Dtype::bf16 || ld->dtype != Dtype::bf16 || lu->shape.size() != 2 || ld->shape.size() != 2)
      throw std::runtime_error(path.string() + ": unexpected NVFP4 lora dtype/rank on " + pfx);
    const std::int64_t r64 = lu->shape[1];
    if (r64 != linear::nvfp4::k_default_rank)
      throw std::runtime_error(path.string() + ": unsupported NVFP4 SVDQuant rank " + std::to_string(r64) + " on " + pfx);
    if (lu->shape[0] != lin.rows || ld->shape[0] != r64 || ld->shape[1] != lin.cols)
      throw std::runtime_error(path.string() + ": NVFP4 lora shape mismatch on " + pfx);
    rank = static_cast<int>(r64);
  }
  return {&w, &ws, &ws2, sm, lu, ld, rank};
}

std::vector<Nvfp4LayerViews> inspect_nvfp4_layers(const Safetensors& src_file, const std::filesystem::path& src_path,
                                                  const std::vector<lora::Linear>& linears,
                                                  std::size_t block_linear_count) {
  const auto pfx_opt = nvfp4_block_prefix(src_file);
  if (!pfx_opt)
    throw std::runtime_error(src_path.string() + ": missing NVFP4 block tensors (blocks.0.attn.qkv_proj.weight_scale_2)");
  std::vector<Nvfp4LayerViews> views;
  views.reserve(block_linear_count);
  for (std::size_t idx = 0; idx < block_linear_count; ++idx)
    views.push_back(inspect_nvfp4_layer(src_file, src_path, *pfx_opt, linears[idx]));
  return views;
}

void append_block_nvfp4_specs(std::vector<TensorSpec>& specs, const std::vector<lora::Linear>& linears,
                              std::size_t block_linear_count, int svd_rank) {
  for (std::size_t i = 0; i < block_linear_count; ++i) {
    const lora::Linear& lin = linears[i];
    const std::string base = "model." + lin.key;
    specs.push_back({base + ".weight", "U8", {lin.rows, lin.cols / 2}, std::uint64_t(lin.rows) * (lin.cols / 2)});
    specs.push_back({base + ".weight_scale", "F8_E4M3", {lin.rows, lin.cols / linear::nvfp4::k_block_elems},
                     std::uint64_t(lin.rows) * (lin.cols / linear::nvfp4::k_block_elems)});
    specs.push_back({base + ".weight_scale_2", "F32", {1}, sizeof(float)});
    specs.push_back({base + ".smooth_scale", "BF16", {lin.cols}, std::uint64_t(lin.cols) * sizeof(bf16)});
    if (svd_rank > 0) {
      specs.push_back({base + ".lora_up", "BF16", {lin.rows, svd_rank},
                       std::uint64_t(lin.rows) * svd_rank * sizeof(bf16)});
      specs.push_back({base + ".lora_down", "BF16", {svd_rank, lin.cols},
                       std::uint64_t(svd_rank) * lin.cols * sizeof(bf16)});
    }
  }
}

std::vector<std::pair<std::string, std::string>> build_nvfp4_meta(int hadamard, int svd_rank,
                                                                  std::string_view calibration,
                                                                  std::string_view cache_tag,
                                                                  const std::filesystem::path& act_scales_path,
                                                                  bool self_contained) {
  return {
      {"format", "nvfp4"},
      {"self_contained", self_contained ? "true" : "false"},
      {"block_size", std::to_string(linear::nvfp4::k_block_elems)},
      {"scale_dtype", "F8_E4M3"},
      {"hadamard", hadamard == linear::nvfp4::k_block_elems ? "16" : "none"},
      {"svd_rank", std::to_string(svd_rank)},
      {"calibration", std::string(calibration)},
      {"cache_tag", std::string(cache_tag)},
      {"weight_scale_search", "awq_4over6"},
      {"act_scales", act_scales_path.filename().string()},
  };
}

std::string prepare_layer_act(detail::Load& l, const lora::Linear& lin, const Safetensors& act_file,
                              const std::filesystem::path& act_scales_path, bf16* d_x_rms) {
  detail::load_folded_fp32(l, lin);
  const std::string pfx = detail::strip_diffusion_prefix(lin.key);
  const TensorView& act_v = act_file.at(pfx);
  if (act_v.dtype != Dtype::bf16 || act_v.shape != std::vector<std::int64_t>{lin.cols})
    throw std::runtime_error(act_scales_path.string() + ": unexpected shape/dtype for " + pfx);
  detail::upload(l, d_x_rms, act_v.data, act_v.bytes);
  return pfx;
}

linear::Weight calibrate_and_write_nvfp4_linear(detail::Load& l, const lora::Linear& lin, const Safetensors& act_file,
                                                const std::filesystem::path& act_scales_path, int hadamard,
                                                int svd_rank, bf16* d_x_rms, std::uint8_t* d_ws_linear,
                                                bf16* d_lora_down_raw, void* out_mem, SafetensorsStreamWriter& writer) {
  (void)prepare_layer_act(l, lin, act_file, act_scales_path, d_x_rms);
  const linear::Weight nv_w = linear::nvfp4::place_weight(out_mem, lin.rows, lin.cols, hadamard, true, svd_rank);
  linear::nvfp4::calibrate_weight(l.values, d_x_rms, nv_w, l.stream, svd_rank > 0 ? d_lora_down_raw : nullptr);
  const std::size_t ws_bytes = std::size_t(lin.rows) * (lin.cols / linear::nvfp4::k_block_elems);
  linear::nvfp4::unpack_weight_scales(nv_w.block_scale, d_ws_linear, lin.rows, lin.cols, l.stream);
  writer.write_dev(nv_w.codes, std::size_t(lin.rows) * (lin.cols / 2), l.stream);
  writer.write_dev(d_ws_linear, ws_bytes, l.stream);
  writer.write_dev(nv_w.scale, sizeof(float), l.stream);
  writer.write_dev(nv_w.smooth_scale, std::size_t(lin.cols) * sizeof(bf16), l.stream);
  if (svd_rank > 0) {
    writer.write_dev(nv_w.lora_up, std::size_t(lin.rows) * svd_rank * sizeof(bf16), l.stream);
    writer.write_dev(d_lora_down_raw, std::size_t(svd_rank) * lin.cols * sizeof(bf16), l.stream);
  }
  return nv_w;
}

linear::Weight calibrate_hessian_nvfp4_linear(detail::Load& l, const lora::Linear& lin, const Safetensors& act_file,
                                              const std::filesystem::path& act_scales_path,
                                              const detail::HessianSource& hess_src,
                                              linear::hessian_gptq::Engine& hess_eng, int hadamard, int svd_rank,
                                              bf16* d_x_rms, float* d_tri_f32, double* d_h_f64,
                                              std::uint8_t* d_ws_linear, bf16* d_lora_down_raw, void* out_mem,
                                              bool populate_device, SafetensorsStreamWriter& writer) {
  const std::string pfx = prepare_layer_act(l, lin, act_file, act_scales_path, d_x_rms);
  const std::vector<float> tri = hess_src.load_tri(pfx, lin.cols);
  detail::upload(l, d_tri_f32, tri.data(), tri.size() * sizeof(float));
  hessian::unpack_upper_tri_f64_dev(d_tri_f32, d_h_f64, lin.cols, l.stream);
  linear::hessian_gptq::Nvfp4Config hcfg;
  hcfg.rank = svd_rank;
  hcfg.outer_iters = svd_rank > 0 ? 2 : 1;
  hcfg.damping = 0.01;
  hcfg.use_smooth = true;
  hcfg.smooth_alpha = 0.5f;
  hcfg.hadamard16 = (hadamard == linear::nvfp4::k_block_elems);
  hcfg.group_actorder = true;
  hcfg.compute_baseline = false;
  const auto res = hess_eng.calibrate_nvfp4_layer(l.values, d_x_rms, d_h_f64, lin.rows, lin.cols, hcfg, l.stream);
  writer.write_host(res.q_weight.data(), res.q_weight.size());
  writer.write_host(res.block_scale.data(), res.block_scale.size());
  writer.write_host(&res.global_scale, sizeof(float));
  writer.write_host(res.smooth_scale.data(), res.smooth_scale.size() * sizeof(bf16));
  if (svd_rank > 0) {
    writer.write_host(res.lora_up.data(), res.lora_up.size() * sizeof(bf16));
    writer.write_host(res.lora_down.data(), res.lora_down.size() * sizeof(bf16));
  }
  if (!populate_device) return {};
  linear::Weight nv_w = linear::nvfp4::place_weight(out_mem, lin.rows, lin.cols, hadamard, true, svd_rank);
  detail::upload(l, nv_w.codes, res.q_weight.data(), res.q_weight.size());
  detail::upload(l, d_ws_linear, res.block_scale.data(), res.block_scale.size());
  linear::nvfp4::pack_weight_scales(d_ws_linear, const_cast<std::uint8_t*>(nv_w.block_scale), lin.rows, lin.cols,
                                    l.stream);
  detail::upload(l, nv_w.scale, &res.global_scale, sizeof(float));
  detail::upload(l, const_cast<bf16*>(nv_w.smooth_scale), res.smooth_scale.data(),
                 res.smooth_scale.size() * sizeof(bf16));
  if (svd_rank > 0) {
    detail::upload(l, const_cast<bf16*>(nv_w.lora_up), res.lora_up.data(), res.lora_up.size() * sizeof(bf16));
    detail::upload(l, d_lora_down_raw, res.lora_down.data(), res.lora_down.size() * sizeof(bf16));
    linear::nvfp4::fold_smooth_lora_down(d_lora_down_raw, nv_w.smooth_scale, const_cast<bf16*>(nv_w.lora_down),
                                         svd_rank, lin.cols, l.stream);
  }
  return nv_w;
}

int load_nvfp4_views(Model& model, detail::Load& l, const std::filesystem::path& src_path, Heap& scratch,
                     const W4A4LoadOptions& opts, const std::vector<lora::Linear>& linears,
                     const std::vector<Nvfp4LayerViews>& views, int hadamard, std::size_t effective_budget_bytes,
                     Clock::time_point t_load_start, std::string_view tag) {
  std::size_t max_ws_bytes = 0, max_ld_bytes = 0;
  for (const Nvfp4LayerViews& v : views) {
    max_ws_bytes = std::max(max_ws_bytes, v.ws->bytes);
    if (v.ld) max_ld_bytes = std::max(max_ld_bytes, v.ld->bytes);
  }

  std::uint8_t* d_ws_raw = nullptr;
  bf16* d_ld_raw = nullptr;
  const std::string load_label = "load:" + src_path.filename().string();
  const std::size_t tmp_bytes = round_up(max_ws_bytes, std::size_t(256)) + round_up(max_ld_bytes, std::size_t(256));
  const int resident = detail::load_dit_blocks(
      model, l, scratch, effective_budget_bytes, tmp_bytes,
      [&](int i, int j) {
        const std::size_t idx = std::size_t(i) * 4 + j;
        const lora::Linear& lin = linears[idx];
        return linear::nvfp4::weight_bytes(lin.rows, lin.cols, views[idx].sm != nullptr, views[idx].rank);
      },
      [&](int) {
        d_ws_raw = static_cast<std::uint8_t*>(scratch.alloc(max_ws_bytes, 256));
        if (max_ld_bytes > 0) d_ld_raw = static_cast<bf16*>(scratch.alloc(max_ld_bytes, 256));
      },
      [&](int, int, std::size_t idx) {
        const lora::Linear& lin = linears[idx];
        const Nvfp4LayerViews& v = views[idx];
        const bool has_sm = v.sm != nullptr;
        linear::Weight out = linear::nvfp4::place_weight(
            l.alloc(linear::nvfp4::weight_bytes(lin.rows, lin.cols, has_sm, v.rank)), lin.rows, lin.cols, hadamard,
            has_sm, v.rank);
        detail::upload(l, out.codes, v.w->data, v.w->bytes);
        detail::upload(l, d_ws_raw, v.ws->data, v.ws->bytes);
        linear::nvfp4::pack_weight_scales(d_ws_raw, const_cast<std::uint8_t*>(out.block_scale), lin.rows, lin.cols,
                                          l.stream);
        detail::upload(l, out.scale, v.ws2->data, v.ws2->bytes);
        if (has_sm) detail::upload(l, const_cast<bf16*>(out.smooth_scale), v.sm->data, v.sm->bytes);
        if (v.rank > 0) {
          detail::upload(l, const_cast<bf16*>(out.lora_up), v.lu->data, v.lu->bytes);
          detail::upload(l, d_ld_raw, v.ld->data, v.ld->bytes);
          linear::nvfp4::fold_smooth_lora_down(d_ld_raw, out.smooth_scale, const_cast<bf16*>(out.lora_down), v.rank,
                                               lin.cols, l.stream);
        }
        return out;
      },
      [&](int i) {
        if (opts.on_calibrate) {
          const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t_load_start).count();
          opts.on_calibrate(i + 1, block_count, ms, load_label);
        }
      });

  detail::drain_uploader(l);
  gpu::sync_setup(l.stream);
  const double secs = std::chrono::duration<double>(Clock::now() - t_load_start).count();
  const double gb = double(std::filesystem::file_size(src_path)) / 1e9;
  const bool smoothed = !views.empty() && views[0].sm != nullptr;
  const int rank = views.empty() ? 0 : views[0].rank;
  log("nvfp4", std::format("{} ({:.2f} GB · {:.2f} s · r={} · hadamard={} · smooth={} · resident={}/{} · {})", tag, gb,
                           secs, rank, hadamard == linear::nvfp4::k_block_elems ? "16" : "none",
                           smoothed ? "on" : "off", resident, block_count, src_path.filename().string()));
  return resident;
}

int load_nvfp4_from_file(Model& model, detail::Load& l, const Safetensors& src_file,
                         const std::filesystem::path& src_path, Heap& scratch, const W4A4LoadOptions& opts,
                         const std::vector<lora::Linear>& linears, std::size_t effective_budget_bytes,
                         Clock::time_point t_load_start, std::string_view tag) {
  const int hadamard = parse_nvfp4_hadamard(src_file, src_path);
  const auto views = inspect_nvfp4_layers(src_file, src_path, linears, std::size_t(block_count) * 4);
  return load_nvfp4_views(model, l, src_path, scratch, opts, linears, views, hadamard, effective_budget_bytes,
                          t_load_start, tag);
}

}

bool has_nvfp4_blocks(const Safetensors& file) { return nvfp4_block_prefix(file).has_value(); }

bool is_self_contained_nvfp4(const Safetensors& file) {
  return has_nvfp4_blocks(file) && detail::has_non_block_tensors(file);
}

namespace detail {

bool is_image_checkpoint(const Safetensors& file, const Load& l) {
  if (has_tensor(l, "audio_patch_proj.weight")) return false;
  const auto cfg_it = file.metadata().find("config");
  const std::string_view cfg_json =
      cfg_it != file.metadata().end() ? std::string_view(cfg_it->second) : std::string_view{};
  std::int64_t vh_rows = 0;
  if (has_tensor(l, "final_layer.video_out.weight")) {
    const ResolvedTensor vh_res = resolve_tensor(l, "final_layer.video_out.weight", false);
    const TensorView& vh_v = vh_res.file->at(vh_res.name);
    if (vh_v.shape.size() == 2) vh_rows = vh_v.shape[0];
  }
  return parse_pdd_config(cfg_json, vh_rows).steps > 1;
}

std::filesystem::path resolve_act_scales(const std::filesystem::path& explicit_path,
                                         const std::filesystem::path& checkpoint, bool is_image_model,
                                         bool* used_fallback) {
  if (used_fallback) *used_fallback = false;
  if (!explicit_path.empty()) {
    if (!is_readable_regular_file(explicit_path)) {
      throw std::runtime_error("nvfp4: explicit --act-scales file not found or unreadable: " + explicit_path.string());
    }
    return explicit_path;
  }
  if (is_image_model) {
    if (const auto found = probe_image_act_scales(checkpoint, {}); found) return *found;
    std::filesystem::path ref2va;
    try {
      ref2va = linear::int4::find_act_scales({});
    } catch (const std::exception&) {
      throw std::runtime_error(
          "nvfp4 auto-calibration for H3-Image requires h3-image-act-scales.safetensors or h3-act-scales.safetensors "
          "(pass --act-scales <path>)");
    }
    if (const auto found = probe_image_act_scales({}, ref2va.parent_path()); found) return *found;
    if (used_fallback) *used_fallback = true;
    log("nvfp4", std::format("warning: H3-Image checkpoint has no {}; falling back to Ref2VA {} (pass --act-scales <path>)",
                             k_image_act_scales_file, ref2va.filename().string()));
    return ref2va;
  }
  try {
    return linear::int4::find_act_scales({});
  } catch (const std::exception&) {
    throw std::runtime_error("nvfp4 auto-calibration requires h3-act-scales.safetensors (pass --act-scales <path>)");
  }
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
  const std::string probes = read_interior_probes(checkpoint);
  if (!probes.empty()) {
    tag += "interior=";
    tag += probes;
    tag += '|';
  }
  return build_calib_cache_key(checkpoint, stack, act_scales_path, adapter_overlay, tag);
}

std::optional<Safetensors> try_open_nvfp4_cache(const std::filesystem::path& cache_path, int expected_hadamard,
                                                std::string_view expected_cache_tag, std::size_t expected_tensors) {
  if (!std::filesystem::exists(cache_path)) return std::nullopt;
  std::optional<Safetensors> cached;
  try {
    cached.emplace(cache_path);
    const auto& meta = cached->metadata();
    const auto fmt_it = meta.find("format");
    if (fmt_it == meta.end() || fmt_it->second != "nvfp4")
      throw std::runtime_error("metadata format mismatch (expected 'nvfp4')");
    const auto tag_it = meta.find("cache_tag");
    if (tag_it == meta.end() || tag_it->second != expected_cache_tag)
      throw std::runtime_error("metadata cache_tag mismatch");
    const int cached_hadamard = parse_nvfp4_hadamard(*cached, cache_path);
    if (cached_hadamard != expected_hadamard)
      throw std::runtime_error("metadata hadamard mismatch");
    if (cached->names().size() != expected_tensors) {
      throw std::runtime_error(std::format("tensor count mismatch (got {}, expected {})", cached->names().size(),
                                           expected_tensors));
    }
    if (expected_tensors >= 4 && !has_nvfp4_blocks(*cached))
      throw std::runtime_error("missing NVFP4 probe tensors");
    return cached;
  } catch (const std::exception& err) {
    cached.reset();
    unlink_corrupt_cache(cache_path, err.what());
    return std::nullopt;
  }
}

std::size_t sweep_stale_nvfp4_temps(const std::filesystem::path& cache_dir) noexcept {
  std::error_code ec;
  if (cache_dir.empty() || !std::filesystem::is_directory(cache_dir, ec) || ec) return 0;
  std::size_t removed = 0;
  for (const auto& entry : std::filesystem::directory_iterator(cache_dir, ec)) {
    if (ec) break;
    std::error_code file_ec;
    if (!entry.is_regular_file(file_ec) || file_ec) continue;
    const std::string name = entry.path().filename().string();
    const auto pid_opt = parse_tmp_pid(name);
    if (!pid_opt || is_process_alive(*pid_opt)) continue;
    if (std::filesystem::remove(entry.path(), file_ec) && !file_ec) ++removed;
  }
  if (removed > 0) log("nvfp4", std::format("swept {} stale orphan .tmp file(s) from {}", removed, cache_dir.string()));
  return removed;
}

int load_nvfp4_blocks(Model& model, Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                      bool self_contained, const W4A4LoadOptions& opts, const std::vector<lora::Linear>& linears,
                      std::size_t effective_budget_bytes, std::size_t blk_value_bytes, std::size_t blk_stage_bytes,
                      std::size_t blk_factor_bytes, Clock::time_point t_load_start) {
  if (self_contained) {
    return load_nvfp4_from_file(model, l, l.file, checkpoint, scratch, opts, linears, effective_budget_bytes,
                                t_load_start, "loaded");
  }

  const auto t_cal = Clock::now();
  const int hadamard = opts.nvfp4_hadamard ? linear::nvfp4::k_block_elems : 0;
  const int svd_rank = linear::nvfp4::k_default_rank;
  const bool use_hess = !opts.hessians_dir.empty();
  const std::string_view cal_name = use_hess ? k_nvfp4_hessian_calibration_name : k_nvfp4_calibration_name;
  const bool is_image_model = !model.weights.has_audio && model.weights.pdd_steps > 1;
  const std::filesystem::path act_scales_path =
      resolve_act_scales(opts.act_scales, checkpoint, is_image_model, nullptr);
  const auto hess_tag = [&]() -> std::string {
    if (!use_hess) return {};
    Sha256 sha;
    bool hashed = false;
    auto feed = [&](std::string_view pfx, const std::filesystem::path& p) {
      std::ifstream f(p, std::ios::binary);
      if (!f) return;
      sha.update_str(pfx);
      char buf[16384];
      while (f.read(buf, sizeof(buf)) || f.gcount() > 0)
        sha.update(reinterpret_cast<const std::uint8_t*>(buf), static_cast<std::size_t>(f.gcount()));
      hashed = true;
    };
    feed("f=", opts.hessians_dir / "manifest.json");
    feed("|v=", opts.hessians_dir / "video" / "manifest.json");
    feed("|a=", opts.hessians_dir / "audio" / "manifest.json");
    return hashed ? sha.hex16() : opts.hessians_dir.string();
  }();
  const std::string schema_tag =
      nvfp4_cache_tag(hadamard, svd_rank, k_nvfp4_cache_schema_version, cal_name) +
      (use_hess ? ("hess=" + hess_tag + "|") : std::string{});
  const std::string cache_key = build_nvfp4_cache_key(checkpoint, l.stack, act_scales_path, opts.adapter_overlay,
                                                      hadamard, svd_rank, k_nvfp4_cache_schema_version,
                                                      use_hess ? (std::string(cal_name) + ":" + hess_tag)
                                                               : std::string(cal_name));
  const std::filesystem::path cache_path = linear::int4::default_cache_path(cache_key, "nvfp4");
  sweep_stale_nvfp4_temps(cache_path.parent_path());

  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  const std::size_t tensors_per_linear = svd_rank > 0 ? 6 : 4;
  if (auto cached = try_open_nvfp4_cache(cache_path, hadamard, schema_tag, block_linear_count * tensors_per_linear);
      cached) {
    std::vector<Nvfp4LayerViews> views;
    bool views_ok = false;
    try {
      views = inspect_nvfp4_layers(*cached, cache_path, linears, block_linear_count);
      views_ok = true;
    } catch (const std::exception& err) {
      cached.reset();
      unlink_corrupt_cache(cache_path, err.what());
    }
    if (views_ok) {
      return load_nvfp4_views(model, l, cache_path, scratch, opts, linears, views, hadamard, effective_budget_bytes,
                              t_load_start, "cache hit");
    }
  }

  std::size_t max_ws_bytes = 0, max_k = 0, max_n = 0;
  for (std::size_t i = 0; i < block_linear_count; ++i) {
    max_ws_bytes = std::max(max_ws_bytes, std::size_t(linears[i].rows) * (linears[i].cols / linear::nvfp4::k_block_elems));
    max_n = std::max(max_n, std::size_t(linears[i].rows));
    max_k = std::max(max_k, std::size_t(linears[i].cols));
  }
  std::vector<TensorSpec> specs;
  specs.reserve(block_linear_count * tensors_per_linear);
  append_block_nvfp4_specs(specs, linears, block_linear_count, svd_rank);
  const auto meta = build_nvfp4_meta(hadamard, svd_rank, cal_name, schema_tag, act_scales_path, false);

  std::optional<HessianSource> hess_src;
  std::unique_ptr<linear::hessian_gptq::Engine> hess_eng;
  std::size_t calib_scratch = blk_value_bytes + blk_stage_bytes + blk_factor_bytes +
                              round_up(max_ws_bytes, std::size_t(256)) +
                              round_up(max_k * sizeof(bf16), std::size_t(256)) +
                              round_up(std::size_t(svd_rank) * max_k * sizeof(bf16), std::size_t(256)) +
                              (std::size_t(384) << 20);
  if (use_hess) {
    hess_src = HessianSource::open(opts.hessians_dir);
    hess_eng = std::make_unique<linear::hessian_gptq::Engine>(int(max_n), int(max_k), std::max(svd_rank, 32));
    calib_scratch += hess_eng->vram_bytes() + hessian::upper_tri_elems(int(max_k)) * sizeof(float) +
                     max_k * max_k * sizeof(double) + (std::size_t(128) << 20);
  }

  const Safetensors act_file(act_scales_path);
  SafetensorsStreamWriter writer(cache_path, specs, meta);
  std::uint8_t* d_ws_linear = nullptr;
  bf16* d_x_rms = nullptr;
  bf16* d_lora_down_raw = nullptr;
  float* d_tri_f32 = nullptr;
  double* d_h_f64 = nullptr;

  const int resident = load_dit_blocks(
      model, l, scratch, effective_budget_bytes, calib_scratch,
      [&](int i, int j) {
        const lora::Linear& lin = linears[std::size_t(i) * 4 + j];
        return linear::nvfp4::weight_bytes(lin.rows, lin.cols, true, svd_rank);
      },
      [&](int r) {
        if (!opts.on_calibrate) {
          log("nvfp4", std::format("cache miss (key={}) · calibrating {} blocks ({} · r={} · hadamard={} · resident={}/{})...",
                                   cache_key, block_count, cal_name, svd_rank,
                                   hadamard == linear::nvfp4::k_block_elems ? "16" : "none", r, block_count));
        }
        l.values = static_cast<float*>(scratch.alloc(blk_value_bytes));
        l.stage = scratch.alloc(blk_stage_bytes);
        if (blk_factor_bytes > 0) l.factors = scratch.alloc(blk_factor_bytes);
        d_ws_linear = static_cast<std::uint8_t*>(scratch.alloc(max_ws_bytes, 256));
        d_x_rms = static_cast<bf16*>(scratch.alloc(max_k * sizeof(bf16), 256));
        if (svd_rank > 0) d_lora_down_raw = static_cast<bf16*>(scratch.alloc(std::size_t(svd_rank) * max_k * sizeof(bf16), 256));
        if (use_hess) {
          d_tri_f32 = static_cast<float*>(scratch.alloc(hessian::upper_tri_elems(int(max_k)) * sizeof(float), 256));
          d_h_f64 = static_cast<double*>(scratch.alloc(max_k * max_k * sizeof(double), 256));
        }
      },
      [&](int, int, std::size_t idx) {
        const lora::Linear& lin = linears[idx];
        void* out_mem = l.alloc(linear::nvfp4::weight_bytes(lin.rows, lin.cols, true, svd_rank));
        if (use_hess) {
          return calibrate_hessian_nvfp4_linear(l, lin, act_file, act_scales_path, *hess_src, *hess_eng, hadamard,
                                                svd_rank, d_x_rms, d_tri_f32, d_h_f64, d_ws_linear, d_lora_down_raw,
                                                out_mem, true, writer);
        }
        return calibrate_and_write_nvfp4_linear(l, lin, act_file, act_scales_path, hadamard, svd_rank, d_x_rms,
                                                d_ws_linear, d_lora_down_raw, out_mem, writer);
      },
      [&](int i) {
        const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_cal).count();
        if (opts.on_calibrate) opts.on_calibrate(i + 1, block_count, elapsed_ms, cache_key);
        else if ((i + 1) % 10 == 0)
          log("nvfp4", std::format("calibrating [{}/{}] ({:.1f} s)", i + 1, block_count, elapsed_ms / 1000.0));
      });

  writer.finish();
  drain_uploader(l);
  gpu::sync_setup(l.stream);
  const double secs = std::chrono::duration<double>(Clock::now() - t_cal).count();
  const double gb = double(std::filesystem::file_size(cache_path)) / 1e9;
  log("nvfp4", std::format("calibrated & cached (key={} · {:.2f} GB · {:.2f} s · {})", cache_key, gb, secs,
                           cache_path.string()));
  return resident;
}

}

void export_self_contained_nvfp4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                 const std::filesystem::path& out_path, cudaStream_t stream,
                                 const W4A4LoadOptions& opts) {
  const auto t0 = Clock::now();
  const Safetensors file(checkpoint);
  if (has_w4a4_blocks(file))
    throw std::runtime_error(checkpoint.string() + ": cannot export NVFP4 from a W4A4 checkpoint; pass an INT8 or BF16 checkpoint");
  if (is_self_contained_nvfp4(file))
    throw std::runtime_error(checkpoint.string() + ": checkpoint is already a self-contained NVFP4 model");
  if (has_nvfp4_blocks(file))
    throw std::runtime_error(checkpoint.string() + ": cannot export from an NVFP4 sidecar; pass the base INT8/BF16 checkpoint");

  std::optional<Safetensors> overlay_owner;
  Heap dummy_heap;
  detail::Load l = detail::make_load(checkpoint, file, stack, dummy_heap, stream, opts.adapter_overlay, overlay_owner);

  const bool is_image_model = detail::is_image_checkpoint(file, l);
  const std::filesystem::path act_scales_path =
      detail::resolve_act_scales(opts.act_scales, checkpoint, is_image_model, nullptr);
  const Safetensors act_file(act_scales_path);

  const std::vector<lora::Linear> linears = model::linears();
  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  detail::ExportPrefix prefix = detail::prepare_export_prefix(l, linears, true);

  const int hadamard = opts.nvfp4_hadamard ? linear::nvfp4::k_block_elems : 0;
  const int svd_rank = linear::nvfp4::k_default_rank;
  const bool use_hess = !opts.hessians_dir.empty();
  const std::string_view cal_name = use_hess ? k_nvfp4_hessian_calibration_name : k_nvfp4_calibration_name;

  std::size_t max_out_bytes = prefix.max_ref_bf16_bytes, max_ws_bytes = 0, max_k = 0, max_n = 0;
  for (std::size_t i = 0; i < block_linear_count; ++i) {
    const lora::Linear& lin = linears[i];
    max_out_bytes = std::max(max_out_bytes, linear::nvfp4::weight_bytes(lin.rows, lin.cols, true, svd_rank));
    max_ws_bytes = std::max(max_ws_bytes, std::size_t(lin.rows) * (lin.cols / linear::nvfp4::k_block_elems));
    max_n = std::max(max_n, std::size_t(lin.rows));
    max_k = std::max(max_k, std::size_t(lin.cols));
  }

  prefix.specs.reserve(prefix.specs.size() + block_linear_count * (svd_rank > 0 ? 6 : 4));
  append_block_nvfp4_specs(prefix.specs, linears, block_linear_count, svd_rank);

  std::string schema_tag = detail::nvfp4_cache_tag(hadamard, svd_rank, k_nvfp4_cache_schema_version, cal_name);
  if (use_hess) schema_tag += "hess=" + opts.hessians_dir.filename().string() + "|";
  auto meta = build_nvfp4_meta(hadamard, svd_rank, cal_name, schema_tag, act_scales_path, true);
  if (const auto it = file.metadata().find("config"); it != file.metadata().end())
    meta.emplace_back("config", it->second);

  SafetensorsStreamWriter writer(out_path, prefix.specs, meta);
  Heap scratch;
  l.values = static_cast<float*>(scratch.alloc(prefix.max_value_bytes));
  l.stage = scratch.alloc(prefix.max_stage_bytes);
  if (prefix.max_factor_bytes > 0) l.factors = scratch.alloc(prefix.max_factor_bytes);
  void* d_out = scratch.alloc(max_out_bytes, 256);
  auto* d_ws_linear = static_cast<std::uint8_t*>(scratch.alloc(max_ws_bytes, 256));
  auto* d_x_rms = static_cast<bf16*>(scratch.alloc(max_k * sizeof(bf16), 256));
  bf16* d_lora_down_raw = svd_rank > 0
                              ? static_cast<bf16*>(scratch.alloc(std::size_t(svd_rank) * max_k * sizeof(bf16), 256))
                              : nullptr;

  detail::write_export_prefix(l, linears, prefix, d_out, writer);

  std::optional<detail::HessianSource> hess_src;
  std::unique_ptr<linear::hessian_gptq::Engine> hess_eng;
  float* d_tri_f32 = nullptr;
  double* d_h_f64 = nullptr;
  if (use_hess) {
    hess_src = detail::HessianSource::open(opts.hessians_dir);
    hess_eng = std::make_unique<linear::hessian_gptq::Engine>(int(max_n), int(max_k), std::max(svd_rank, 32));
    d_tri_f32 = static_cast<float*>(scratch.alloc(hessian::upper_tri_elems(int(max_k)) * sizeof(float), 256));
    d_h_f64 = static_cast<double*>(scratch.alloc(max_k * max_k * sizeof(double), 256));
  }

  const std::string label = out_path.filename().string();
  for (int i = 0; i < block_count; ++i) {
    for (int j = 0; j < 4; ++j) {
      const lora::Linear& lin = linears[std::size_t(i) * 4 + j];
      if (use_hess) {
        calibrate_hessian_nvfp4_linear(l, lin, act_file, act_scales_path, *hess_src, *hess_eng, hadamard, svd_rank,
                                       d_x_rms, d_tri_f32, d_h_f64, d_ws_linear, d_lora_down_raw, d_out, false, writer);
      } else {
        calibrate_and_write_nvfp4_linear(l, lin, act_file, act_scales_path, hadamard, svd_rank, d_x_rms, d_ws_linear,
                                         d_lora_down_raw, d_out, writer);
      }
    }
    const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (opts.on_calibrate) opts.on_calibrate(i + 1, block_count, elapsed_ms, label);
    else if ((i + 1) % 10 == 0)
      log("nvfp4", std::format("exporting [{}/{}] ({:.1f} s)", i + 1, block_count, elapsed_ms / 1000.0));
  }

  gpu::sync_setup(stream);
  writer.finish();
  const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
  const double gb = double(std::filesystem::file_size(out_path)) / 1e9;
  const std::size_t folded_loras = static_cast<std::size_t>(std::count_if(
      stack.files.begin(), stack.files.end(), [](const lora::File& lf) { return lf.apply == lora::Apply::fold; }));
  log("nvfp4", std::format("exported self-contained ({:.2f} GB · {} · r={} · hadamard={} · act_scales={} · folded_loras={} · {:.2f} s · {})",
                           gb, cal_name, svd_rank, hadamard == linear::nvfp4::k_block_elems ? "16" : "none",
                           act_scales_path.filename().string(), folded_loras, secs, out_path.string()));
}

}
