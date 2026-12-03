#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/hessian_gptq.h"
#include "models/dit/weights_internal.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::model {

namespace {

using bf16 = __nv_bfloat16;
using Clock = std::chrono::steady_clock;
using linear::Format;

std::optional<std::string_view> w4a4_block_prefix(const Safetensors& file) {
  if (file.has("blocks.0.attn.qkv_proj.q_weight")) return std::string_view("");
  if (file.has("model.diffusion_model.blocks.0.attn.qkv_proj.q_weight")) return detail::root;
  return std::nullopt;
}

using detail::strip_diffusion_prefix;

struct W4LayerViews {
  const TensorView* qw = nullptr;
  const TensorView* ws = nullptr;
  const TensorView* lu = nullptr;
  const TensorView* ld = nullptr;
  const TensorView* sm = nullptr;
  int rank = 0;
  int grp = 0;
};

W4LayerViews inspect_w4_layer(const Safetensors& w4_file, const std::filesystem::path& w4_path,
                              std::string_view w4_prefix, const linear::int4::LayerSpec& sp) {
  const std::string pfx = std::string(w4_prefix) + sp.prefix;
  const TensorView& qw_v = w4_file.at(pfx + ".q_weight");
  const TensorView& ws_v = w4_file.at(pfx + ".w_scale");
  const TensorView& lu_v = w4_file.at(pfx + ".lora_up");
  const TensorView& ld_v = w4_file.at(pfx + ".lora_down");
  const TensorView& sm_v = w4_file.at(pfx + ".smooth_scale");
  if (qw_v.dtype != Dtype::u8 || ws_v.dtype != Dtype::f16 || lu_v.dtype != Dtype::bf16 ||
      ld_v.dtype != Dtype::bf16 || sm_v.dtype != Dtype::bf16)
    throw std::runtime_error(w4_path.string() + ": unexpected dtype on " + pfx);
  if (lu_v.shape.size() != 2 || ld_v.shape.size() != 2 || qw_v.shape.size() != 2 ||
      ws_v.shape.size() != 2 || sm_v.shape.size() != 1)
    throw std::runtime_error(w4_path.string() + ": unexpected tensor rank on " + pfx);
  const std::int64_t rank64 = lu_v.shape[1];
  if (rank64 <= 0 || rank64 > linear::int4::max_rank || (rank64 % 8) != 0)
    throw std::runtime_error(w4_path.string() + ": invalid W4A4 rank " + std::to_string(rank64) + " on " + pfx +
                             " (must be 8..64, multiple of 8)");
  const int rank = int(rank64);
  const int grp = (ws_v.shape[1] > 0 && sp.k % ws_v.shape[1] == 0) ? int(sp.k / ws_v.shape[1]) : 0;
  if (grp != 64 && grp != 128 && grp != 256)
    throw std::runtime_error(w4_path.string() + ": unsupported w_scale group size on " + pfx);
  if (qw_v.shape[0] != sp.n || qw_v.shape[1] != sp.k / 2 ||
      ws_v.shape[0] != sp.n || ws_v.shape[1] != sp.k / grp ||
      lu_v.shape[0] != sp.n || ld_v.shape[0] != rank || ld_v.shape[1] != sp.k ||
      sm_v.shape[0] != sp.k)
    throw std::runtime_error(w4_path.string() + ": tensor shape mismatch on " + pfx);
  return {&qw_v, &ws_v, &lu_v, &ld_v, &sm_v, rank, grp};
}

const TensorView& expect_act_scale(const Safetensors& act_file, const std::filesystem::path& act_path,
                                   const linear::int4::LayerSpec& sp) {
  const TensorView& act_v = act_file.at(sp.prefix);
  if (act_v.dtype != Dtype::bf16 || act_v.shape.size() != 1 || act_v.shape[0] != sp.k)
    throw std::runtime_error(act_path.string() + ": unexpected shape/dtype for " + sp.prefix);
  return act_v;
}

std::vector<linear::int4::LayerSpec> build_calib_specs(const std::vector<lora::Linear>& linears, int& max_n, int& max_k,
                                                       int& max_rank) {
  const std::size_t count = std::size_t(block_count) * 4;
  std::vector<linear::int4::LayerSpec> specs;
  specs.reserve(count);
  for (std::size_t idx = 0; idx < count; ++idx) {
    const int r = linear::int4::calibration_rank_for_block(int(idx / 4), block_count);
    max_n = std::max(max_n, linears[idx].rows);
    max_k = std::max(max_k, linears[idx].cols);
    max_rank = std::max(max_rank, r);
    specs.push_back({strip_diffusion_prefix(linears[idx].key), linears[idx].rows, linears[idx].cols, r});
  }
  return specs;
}

std::vector<std::pair<std::string, std::string>> build_w4a4_meta(int rank, int group_size, std::string_view format,
                                                                 bool self_contained,
                                                                 const linear::int4::CalibrateOptions& opts,
                                                                 const std::filesystem::path& act_scales_path) {
  const bool full_hess = !opts.hessians_dir.empty();
  const bool active_diag_gptq = !full_hess && opts.diag_gptq && opts.gamma > 0.f && group_size == 256;
  std::vector<std::pair<std::string, std::string>> meta = {
      {"calibrator", full_hess ? "native_full_hessian_gptq"
                               : (active_diag_gptq ? "native_hsvd_diag_gptq" : "native_hsvd_rtn")},
      {"clip_w", full_hess ? "gptq_10pt" : (opts.clip_w <= 0.f ? "auto_10pt" : std::format("{:.3g}", opts.clip_w))},
      {"damping", std::format("{:.3g}", opts.damping)},
      {"diag_gptq", active_diag_gptq ? "true" : "false"},
      {"format", std::string(format)},
      {"gamma", std::format("{:.3g}", opts.gamma)},
      {"group_size", std::to_string(group_size)},
      {"hadamard", "walsh"},
      {"iters", std::to_string(opts.iters)},
      {"rank", std::to_string(rank)},
      {"smooth_alpha", std::format("{:.3g}", opts.alpha)},
      {"smooth_stat", "rms"},
      {"symmetric_7", "False"},
  };
  if (full_hess) meta.emplace_back("group_actorder", "true");
  if (!act_scales_path.empty()) meta.emplace_back("act_scales", act_scales_path.filename().string());
  if (self_contained) meta.emplace_back("self_contained", "true");
  return meta;
}

std::vector<std::pair<std::string, std::string>> build_sidecar_repack_meta(const Safetensors& sidecar,
                                                                           const Safetensors& base_file, int max_rank,
                                                                           int group_size) {
  std::map<std::string, std::string> merged(sidecar.metadata().begin(), sidecar.metadata().end());
  merged["format"] = "tela_w4a4_v1";
  merged["self_contained"] = "true";
  merged["group_size"] = std::to_string(group_size);
  merged["rank"] = std::to_string(max_rank);
  if (const auto it = base_file.metadata().find("config"); it != base_file.metadata().end())
    merged["config"] = it->second;
  return {merged.begin(), merged.end()};
}

bool is_w4a4_image_checkpoint(const detail::Load& l) {
  if (detail::has_tensor(l, "audio_patch_proj.weight")) return false;
  if (!detail::has_tensor(l, "final_layer.video_out.weight")) return false;
  const detail::ResolvedTensor vh = detail::resolve_tensor(l, "final_layer.video_out.weight", false);
  const TensorView& v = vh.file->at(vh.name);
  return v.shape.size() == 2 && v.shape[0] > video_in;
}

linear::int4::CalibrateOptions effective_int4_options(const W4A4LoadOptions& w4a4) {
  linear::int4::CalibrateOptions opts = linear::int4::default_calibrate_options();
  if (!w4a4.hessians_dir.empty()) opts.hessians_dir = w4a4.hessians_dir;
  return opts;
}

void write_full_hessian_w4a4_layer(SafetensorsStreamWriter& writer, const linear::hessian_gptq::Int4LayerOut& out) {
  writer.write_host(out.q_weight.data(), out.q_weight.size());
  writer.write_host(out.w_scale.data(), out.w_scale.size() * sizeof(__half));
  writer.write_host(out.lora_up.data(), out.lora_up.size() * sizeof(bf16));
  writer.write_host(out.lora_down.data(), out.lora_down.size() * sizeof(bf16));
  writer.write_host(out.smooth_scale.data(), out.smooth_scale.size() * sizeof(bf16));
}

void append_w4a4_specs(std::vector<TensorSpec>& specs, std::span<const linear::int4::LayerSpec> layers,
                       int default_rank, int group_size) {
  if (group_size != 64 && group_size != 128 && group_size != 256)
    throw std::runtime_error("w4a4 writer: unsupported group_size " + std::to_string(group_size));
  for (const auto& l : layers) {
    if (l.k % group_size != 0)
      throw std::runtime_error("w4a4 writer: k (" + std::to_string(l.k) + ") not divisible by group_size " +
                               std::to_string(group_size));
    const int lr = l.rank > 0 ? l.rank : default_rank;
    specs.push_back({l.prefix + ".q_weight", "U8", {l.n, l.k / 2}, std::uint64_t(l.n) * (l.k / 2)});
    specs.push_back({l.prefix + ".w_scale", "F16", {l.n, l.k / group_size}, std::uint64_t(l.n) * (l.k / group_size) * 2});
    specs.push_back({l.prefix + ".lora_up", "BF16", {l.n, lr}, std::uint64_t(l.n) * lr * 2});
    specs.push_back({l.prefix + ".lora_down", "BF16", {lr, l.k}, std::uint64_t(lr) * l.k * 2});
    specs.push_back({l.prefix + ".smooth_scale", "BF16", {l.k}, std::uint64_t(l.k) * 2});
  }
}

void write_w4a4_layer(SafetensorsStreamWriter& writer, const linear::int4::LayerSpec& sp, int default_rank,
                      int group_size, const linear::int4::Calibrator::RawDeviceOut& raw, cudaStream_t stream) {
  const int lr = sp.rank > 0 ? sp.rank : default_rank;
  writer.write_dev(raw.q_weight, std::size_t(sp.n) * (sp.k / 2), stream);
  writer.write_dev(raw.w_scale_nk, std::size_t(sp.n) * (sp.k / group_size) * 2, stream);
  writer.write_dev(raw.lora_up, std::size_t(sp.n) * lr * 2, stream);
  writer.write_dev(raw.lora_down_raw, std::size_t(lr) * sp.k * 2, stream);
  writer.write_dev(raw.smooth_scale, std::size_t(sp.k) * 2, stream);
}

struct W4CacheTarget {
  std::filesystem::path cache_path, act_scales_path;
  std::string cache_key;
  bool load_from_self = false;
};

W4CacheTarget resolve_w4_cache_target(const std::filesystem::path& checkpoint, bool self_contained,
                                      bool is_image_model, const W4A4LoadOptions& w4a4,
                                      const linear::int4::CalibrateOptions& calib_opts, const lora::Stack& stack) {
  W4CacheTarget out;
  out.load_from_self = self_contained && w4a4.w4a4_weights.empty();
  out.cache_key = out.load_from_self ? "self_contained" : "explicit";
  if (!w4a4.w4a4_weights.empty() && !w4a4.adapter_overlay.empty()) {
    throw std::runtime_error(
        "w4a4: --w4a4-weights cannot be combined with an adapter overlay (--dwd-adapter); "
        "omit --w4a4-weights to auto-calibrate with the overlay");
  }
  if (out.load_from_self) {
    out.cache_path = checkpoint;
  } else if (!w4a4.w4a4_weights.empty()) {
    out.cache_path = w4a4.w4a4_weights;
    if (!std::filesystem::exists(out.cache_path))
      throw std::runtime_error("w4a4 weights not found: " + out.cache_path.string());
    const bool has_fold = std::any_of(stack.files.begin(), stack.files.end(),
                                      [](const lora::File& lf) { return lf.apply == lora::Apply::fold; });
    if (has_fold || !w4a4.fold_loras.empty())
      log("w4a4", "note: using explicit --w4a4-weights; fold --lora entries are not re-applied");
  } else {
    out.act_scales_path = detail::resolve_nvfp4_act_scales(w4a4.act_scales, checkpoint, is_image_model, nullptr);
    out.cache_key = detail::build_calib_cache_key(checkpoint, stack, out.act_scales_path, w4a4.adapter_overlay, {},
                                                  &calib_opts);
    out.cache_path = linear::int4::default_cache_path(out.cache_key);
  }
  return out;
}

linear::Weight calibrate_and_pack_layer(detail::Load& l, const lora::Linear& lin, const linear::int4::LayerSpec& sp,
                                        int layer_idx, int default_rank, int group_size, const Safetensors& act_file,
                                        const std::filesystem::path& act_scales_path, bf16* d_x_rms, void* out_mem,
                                        linear::int4::Calibrator& calibrator, SafetensorsStreamWriter& writer) {
  detail::load_folded_fp32(l, lin);
  const TensorView& act_v = expect_act_scale(act_file, act_scales_path, sp);
  detail::upload(l, d_x_rms, act_v.data, act_v.bytes);
  linear::Weight out = linear::int4::place_weight(out_mem, sp.n, sp.k, sp.rank, group_size);
  const auto raw = calibrator.calibrate_layer(l.values, d_x_rms, sp.n, sp.k, layer_idx, out, l.stream);
  write_w4a4_layer(writer, sp, default_rank, group_size, raw, l.stream);
  return out;
}

int load_cached_w4a4_blocks(Model& model, detail::Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                            const W4A4LoadOptions& w4a4, const W4CacheTarget& target,
                            const std::vector<linear::int4::LayerSpec>& specs, std::size_t effective_budget_bytes,
                            int max_n, int max_k, Clock::time_point t_load_start, Clock::time_point t_w4) {
  std::optional<Safetensors> sidecar_owner;
  if (!target.load_from_self) sidecar_owner.emplace(target.cache_path);
  const Safetensors& w4_file = target.load_from_self ? l.file : *sidecar_owner;
  const auto w4_pfx_opt = w4a4_block_prefix(w4_file);
  if (!w4_pfx_opt)
    throw std::runtime_error(target.cache_path.string() + ": missing W4A4 block tensors (blocks.0.attn.qkv_proj.q_weight)");

  std::vector<W4LayerViews> views;
  views.reserve(specs.size());
  for (const auto& sp : specs) views.push_back(inspect_w4_layer(w4_file, target.cache_path, *w4_pfx_opt, sp));

  const std::size_t tmp_bytes = std::size_t(max_n) * (max_k / 64) * sizeof(__half) +
                                std::size_t(linear::int4::max_rank) * max_k * sizeof(bf16) +
                                std::size_t(max_k) * sizeof(bf16) + (std::size_t(8) << 20);
  __half* d_wscale_tmp = nullptr;
  bf16 *d_dn_tmp = nullptr, *d_sm_tmp = nullptr;
  const std::string load_label = "load:" + target.cache_path.filename().string();
  const int resident = detail::load_dit_blocks(
      model, l, scratch, effective_budget_bytes, tmp_bytes,
      [&](int i, int j) {
        const std::size_t idx = std::size_t(i) * 4 + j;
        return linear::int4::weight_bytes(specs[idx].n, specs[idx].k, views[idx].rank, views[idx].grp);
      },
      [&](int) {
        d_wscale_tmp = static_cast<__half*>(scratch.alloc(std::size_t(max_n) * (max_k / 64) * sizeof(__half)));
        d_dn_tmp = static_cast<bf16*>(scratch.alloc(std::size_t(linear::int4::max_rank) * max_k * sizeof(bf16)));
        d_sm_tmp = static_cast<bf16*>(scratch.alloc(std::size_t(max_k) * sizeof(bf16)));
      },
      [&](int, int, std::size_t idx) {
        const auto& sp = specs[idx];
        const W4LayerViews& v = views[idx];
        linear::Weight out = linear::int4::place_weight(
            l.alloc(linear::int4::weight_bytes(sp.n, sp.k, v.rank, v.grp)), sp.n, sp.k, v.rank, v.grp);
        detail::upload(l, out.codes, v.qw->data, v.qw->bytes);
        detail::upload(l, const_cast<bf16*>(out.lora_up), v.lu->data, v.lu->bytes);
        detail::upload(l, d_wscale_tmp, v.ws->data, v.ws->bytes);
        detail::upload(l, d_dn_tmp, v.ld->data, v.ld->bytes);
        detail::upload(l, d_sm_tmp, v.sm->data, v.sm->bytes);
        linear::int4::prepare_weight(d_wscale_tmp, d_dn_tmp, d_sm_tmp, out, l.stream);
        return out;
      },
      [&](int i) {
        if (w4a4.on_calibrate) {
          const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t_load_start).count();
          w4a4.on_calibrate(i + 1, block_count, ms, load_label);
        }
      });
  detail::drain_uploader(l);
  gpu::sync_setup(l.stream);
  const double secs = std::chrono::duration<double>(Clock::now() - (target.load_from_self ? t_load_start : t_w4)).count();
  const double gb = double(std::filesystem::file_size(target.cache_path)) / 1e9;
  log("w4a4", target.load_from_self
                  ? std::format("self-contained ({:.1f} GB · loaded in {:.2f} s · {})", gb, secs, checkpoint.filename().string())
                  : std::format("cache hit (key={} · {:.1f} GB · loaded in {:.2f} s · {})", target.cache_key, gb, secs, target.cache_path.filename().string()));
  return resident;
}

std::vector<std::string> verbatim_non_block_rel_names() {
  std::vector<std::string> names = {
      "adaln_t_table",
      "rope.inv_freq",
      "video_patch_proj.weight",
      "video_patch_proj.bias",
      "audio_patch_proj.weight",
      "audio_patch_proj.bias",
      "final_layer.norm.weight",
      "final_layer.adaln_proj.linear.weight",
      "final_layer.adaln_proj.linear.bias",
      "final_layer.video_out.weight",
      "final_layer.video_out.bias",
      "final_layer.audio_out.weight",
      "final_layer.audio_out.bias",
      "token_refiner.final_norm.weight",
      "condition_proj.bias",
  };
  for (int i = 0; i < refiner_block_count; ++i) {
    const std::string at = "token_refiner.blocks." + std::to_string(i) + ".";
    names.push_back(at + "norm1.weight");
    names.push_back(at + "norm2.weight");
    names.push_back(at + "attn.q_norm.weight");
    names.push_back(at + "attn.k_norm.weight");
  }
  for (int i = 0; i < block_count; ++i) {
    const std::string at = "blocks." + std::to_string(i) + ".";
    names.push_back(at + "norm1.weight");
    names.push_back(at + "norm2.weight");
    names.push_back(at + "attn.q_norm.weight");
    names.push_back(at + "attn.k_norm.weight");
    names.push_back(at + "adaln_proj.linear.weight");
    names.push_back(at + "adaln_proj.linear.bias");
  }
  return names;
}

}

bool has_w4a4_blocks(const Safetensors& file) { return w4a4_block_prefix(file).has_value(); }

bool is_self_contained_w4a4(const Safetensors& file) {
  return has_w4a4_blocks(file) && detail::has_non_block_tensors(file);
}

namespace detail {

HessianSource HessianSource::open(const std::filesystem::path& dir) {
  namespace fs = std::filesystem;
  HessianSource src;
  std::error_code ec;
  if (fs::is_regular_file(dir / "manifest.json", ec) && !ec) {
    src.video_dir = dir;
  } else if (fs::is_regular_file(dir / "video/manifest.json", ec) && !ec) {
    src.video_dir = dir / "video";
    if (fs::is_regular_file(dir / "audio/manifest.json", ec) && !ec) src.audio_dir = dir / "audio";
  } else {
    throw std::runtime_error("hessians: missing manifest.json in " + dir.string() +
                             " (expected block_00.bin..block_49.bin + manifest.json, or video/manifest.json)");
  }
  for (const auto& e : hessian::read_manifest(src.video_dir))
    src.video_entries.emplace(strip_diffusion_prefix(e.name), e);
  if (!src.audio_dir.empty()) {
    for (const auto& e : hessian::read_manifest(src.audio_dir))
      src.audio_entries.emplace(strip_diffusion_prefix(e.name), e);
  }
  return src;
}

std::vector<float> HessianSource::load_tri(std::string_view layer_prefix, int expected_dim) const {
  const std::string key(layer_prefix);
  const auto vit = video_entries.find(key);
  if (vit == video_entries.end())
    throw std::runtime_error("hessians: missing layer '" + key + "' in " + video_dir.string());
  if (vit->second.dim != expected_dim) {
    throw std::runtime_error("hessians: dim mismatch for '" + key + "' (got " + std::to_string(vit->second.dim) +
                             ", expected " + std::to_string(expected_dim) + ")");
  }
  std::vector<float> v_tri = hessian::load_upper_tri(video_dir, vit->second);
  if (const auto ait = audio_entries.find(key); ait != audio_entries.end() && ait->second.dim == expected_dim) {
    const std::vector<float> a_tri = hessian::load_upper_tri(audio_dir, ait->second);
    std::vector<float> blended;
    hessian::blend_audio_video_hessian(v_tri, a_tri, expected_dim, 1.0f, blended, true);
    return blended;
  }
  return v_tri;
}

std::string build_calib_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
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

ExportPrefix prepare_export_prefix(const Load& l, const std::vector<lora::Linear>& linears, bool inspect_blocks) {
  ExportPrefix out;
  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    if (!inspect_blocks && i < block_linear_count) continue;
    const lora::Linear& lin = linears[i];
    const Format stored = check_linear(l, lin);
    const std::size_t vbytes = std::size_t(lin.rows) * lin.cols * sizeof(float);
    const std::size_t sbytes = linear::weight_bytes(stored, lin.rows, lin.cols);
    const std::size_t fbytes = lora::factor_bytes(l.stack, lora::Apply::fold, lin.key);
    if (i < block_linear_count) {
      out.max_value_bytes = std::max(out.max_value_bytes, vbytes);
      out.max_stage_bytes = std::max(out.max_stage_bytes, sbytes);
      out.max_factor_bytes = std::max(out.max_factor_bytes, fbytes);
    } else if (fbytes > 0 || stored != Format::bf16) {
      out.max_value_bytes = std::max(out.max_value_bytes, vbytes);
      out.max_stage_bytes = std::max(out.max_stage_bytes, sbytes);
      out.max_factor_bytes = std::max(out.max_factor_bytes, fbytes);
      out.max_ref_bf16_bytes = std::max(out.max_ref_bf16_bytes, std::size_t(lin.rows) * lin.cols * sizeof(bf16));
    }
  }

  const std::vector<std::string> verbatim_rel = verbatim_non_block_rel_names();
  out.verbatim.reserve(verbatim_rel.size());
  out.specs.reserve(verbatim_rel.size() + (linears.size() - block_linear_count));
  for (const std::string& rel : verbatim_rel) {
    ResolvedTensor res = resolve_tensor(l, rel);
    if (!res.file->has(res.name) &&
        (rel.starts_with("audio_patch_proj.") || rel.starts_with("final_layer.audio_out.")))
      continue;
    const TensorView& v = res.file->at(res.name);
    out.specs.push_back({std::string(root) + rel, dtype_name(v.dtype), v.shape, v.bytes});
    out.verbatim.push_back(std::move(res));
  }
  for (std::size_t i = block_linear_count; i < linears.size(); ++i) {
    const lora::Linear& lin = linears[i];
    out.specs.push_back({"model." + lin.key + ".weight", "BF16", {lin.rows, lin.cols},
                         std::uint64_t(lin.rows) * lin.cols * sizeof(bf16)});
  }
  return out;
}

void write_export_prefix(Load& l, const std::vector<lora::Linear>& linears, const ExportPrefix& prefix,
                         void* d_ref_out, SafetensorsStreamWriter& writer) {
  for (const ResolvedTensor& res : prefix.verbatim) {
    const TensorView& v = res.file->at(res.name);
    writer.write_host(v.data, v.bytes);
  }
  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  for (std::size_t i = block_linear_count; i < linears.size(); ++i) {
    const lora::Linear& lin = linears[i];
    const Format stored = check_linear(l, lin);
    const std::string rel = strip_diffusion_prefix(lin.key);
    const bool is_patched = lora::factor_bytes(l.stack, lora::Apply::fold, lin.key) > 0;
    if (!is_patched && stored == Format::bf16) {
      const ResolvedTensor res = resolve_tensor(l, rel + ".weight");
      const TensorView& v = res.file->at(res.name);
      if (v.dtype == Dtype::bf16) {
        writer.write_host(v.data, v.bytes);
      } else {
        const std::size_t count = std::size_t(lin.rows) * lin.cols;
        std::vector<bf16> conv(count);
        read_into(*res.file, res.name, conv.data(), count);
        writer.write_host(conv.data(), count * sizeof(bf16));
      }
    } else {
      load_folded_fp32(l, lin);
      const linear::Weight dev_out = wrap_weight(d_ref_out, Format::bf16, lin.rows, lin.cols);
      linear::quantize_weight(Format::bf16, l.values,
                              is_patched ? std::optional<std::uint64_t>(lora::seed_of(lin.key)) : std::nullopt,
                              dev_out, l.stream);
      writer.write_dev(dev_out.codes, std::size_t(lin.rows) * lin.cols * sizeof(bf16), l.stream);
    }
  }
}

int load_w4a4_blocks(Model& model, Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                     bool self_contained, const W4A4LoadOptions& w4a4, const std::vector<lora::Linear>& linears,
                     std::size_t effective_budget_bytes, std::size_t blk_value_bytes, std::size_t blk_stage_bytes,
                     std::size_t blk_factor_bytes, Clock::time_point t_load_start) {
  const auto t_w4 = Clock::now();
  const linear::int4::CalibrateOptions calib_opts = effective_int4_options(w4a4);
  const bool is_image_model = !model.weights.has_audio && model.weights.pdd_steps > 1;
  const W4CacheTarget target = resolve_w4_cache_target(checkpoint, self_contained, is_image_model, w4a4, calib_opts, l.stack);
  int max_n = 0, max_k = 0, max_rank = 0;
  const std::vector<linear::int4::LayerSpec> specs = build_calib_specs(linears, max_n, max_k, max_rank);

  if (target.load_from_self || std::filesystem::exists(target.cache_path)) {
    return load_cached_w4a4_blocks(model, l, scratch, checkpoint, w4a4, target, specs, effective_budget_bytes, max_n,
                                   max_k, t_load_start, t_w4);
  }

  const int calib_grp = calib_opts.group_size;
  const bool use_hess = !calib_opts.hessians_dir.empty();
  const Safetensors act_file(target.act_scales_path);
  bf16* d_x_rms = nullptr;
  float* d_tri_f32 = nullptr;
  double* d_h_f64 = nullptr;
  __half* d_ws_tmp = nullptr;
  bf16 *d_dn_tmp = nullptr, *d_sm_tmp = nullptr;

  std::optional<HessianSource> hess_src;
  std::unique_ptr<linear::hessian_gptq::Engine> hess_eng;
  std::unique_ptr<linear::int4::Calibrator> calibrator;
  std::size_t calib_scratch = blk_value_bytes + blk_stage_bytes + blk_factor_bytes + (std::size_t(384) << 20);
  if (use_hess) {
    hess_src = HessianSource::open(calib_opts.hessians_dir);
    hess_eng = std::make_unique<linear::hessian_gptq::Engine>(max_n, max_k, max_rank);
    calib_scratch += hess_eng->vram_bytes() + hessian::upper_tri_elems(max_k) * sizeof(float) +
                     std::size_t(max_k) * max_k * sizeof(double) + (std::size_t(128) << 20);
  } else {
    calibrator = std::make_unique<linear::int4::Calibrator>(max_n, max_k, max_rank, calib_opts);
  }

  std::vector<TensorSpec> file_specs;
  file_specs.reserve(specs.size() * 5);
  append_w4a4_specs(file_specs, specs, max_rank, calib_grp);
  const auto meta =
      build_w4a4_meta(max_rank, calib_grp, "h3_svdquant_w4a4_v1", false, calib_opts, target.act_scales_path);
  SafetensorsStreamWriter writer(target.cache_path, file_specs, meta);

  const int resident = load_dit_blocks(
      model, l, scratch, effective_budget_bytes, calib_scratch,
      [&](int i, int j) {
        const auto& sp = specs[std::size_t(i) * 4 + j];
        return linear::int4::weight_bytes(sp.n, sp.k, sp.rank, calib_grp);
      },
      [&](int r) {
        if (!w4a4.on_calibrate) {
          log("w4a4", std::format("cache miss (key={}) · calibrating {} blocks ({} r={} + Walsh-Had H_{} + group-{} INT4 · resident={}/{})...",
                                  target.cache_key, block_count, use_hess ? "Full-Hessian GPTQ" : "HSVDQuant DiagGPTQ",
                                  max_rank, calib_grp, calib_grp, r, block_count));
        }
        l.values = static_cast<float*>(scratch.alloc(blk_value_bytes));
        l.stage = scratch.alloc(blk_stage_bytes);
        if (blk_factor_bytes > 0) l.factors = scratch.alloc(blk_factor_bytes);
        d_x_rms = static_cast<bf16*>(scratch.alloc(std::size_t(max_k) * sizeof(bf16)));
        if (use_hess) {
          d_tri_f32 = static_cast<float*>(scratch.alloc(hessian::upper_tri_elems(max_k) * sizeof(float), 256));
          d_h_f64 = static_cast<double*>(scratch.alloc(std::size_t(max_k) * max_k * sizeof(double), 256));
          d_ws_tmp = static_cast<__half*>(scratch.alloc(std::size_t(max_n) * (max_k / 64) * sizeof(__half)));
          d_dn_tmp = static_cast<bf16*>(scratch.alloc(std::size_t(max_rank) * max_k * sizeof(bf16)));
          d_sm_tmp = static_cast<bf16*>(scratch.alloc(std::size_t(max_k) * sizeof(bf16)));
        }
      },
      [&](int, int, std::size_t idx) {
        const auto& sp = specs[idx];
        void* out_mem = l.alloc(linear::int4::weight_bytes(sp.n, sp.k, sp.rank, calib_grp));
        if (!use_hess) {
          return calibrate_and_pack_layer(l, linears[idx], sp, int(idx), max_rank, calib_grp, act_file,
                                          target.act_scales_path, d_x_rms, out_mem, *calibrator, writer);
        }
        detail::load_folded_fp32(l, linears[idx]);
        const TensorView& act_v = expect_act_scale(act_file, target.act_scales_path, sp);
        detail::upload(l, d_x_rms, act_v.data, act_v.bytes);
        const std::vector<float> tri = hess_src->load_tri(sp.prefix, sp.k);
        detail::upload(l, d_tri_f32, tri.data(), tri.size() * sizeof(float));
        hessian::unpack_upper_tri_f64_dev(d_tri_f32, d_h_f64, sp.k, l.stream);
        linear::hessian_gptq::Int4Config hcfg;
        hcfg.rank = sp.rank;
        hcfg.group_size = calib_grp;
        hcfg.outer_iters = calib_opts.iters;
        hcfg.damping = calib_opts.damping;
        hcfg.smooth_alpha = calib_opts.alpha;
        hcfg.compute_baseline = false;
        const auto res = hess_eng->calibrate_int4_layer(l.values, d_x_rms, d_h_f64, sp.n, sp.k, hcfg, l.stream);
        write_full_hessian_w4a4_layer(writer, res);
        linear::Weight out = linear::int4::place_weight(out_mem, sp.n, sp.k, sp.rank, calib_grp);
        detail::upload(l, out.codes, res.q_weight.data(), res.q_weight.size());
        detail::upload(l, const_cast<bf16*>(out.lora_up), res.lora_up.data(), res.lora_up.size() * sizeof(bf16));
        detail::upload(l, d_ws_tmp, res.w_scale.data(), res.w_scale.size() * sizeof(__half));
        detail::upload(l, d_dn_tmp, res.lora_down.data(), res.lora_down.size() * sizeof(bf16));
        detail::upload(l, d_sm_tmp, res.smooth_scale.data(), res.smooth_scale.size() * sizeof(bf16));
        linear::int4::prepare_weight(d_ws_tmp, d_dn_tmp, d_sm_tmp, out, l.stream);
        return out;
      },
      [&](int i) {
        const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_w4).count();
        if (w4a4.on_calibrate) w4a4.on_calibrate(i + 1, block_count, elapsed_ms, target.cache_key);
        else if ((i + 1) % 10 == 0) log("w4a4", std::format("calibrating [{}/{}] ({:.1f} s)", i + 1, block_count, elapsed_ms / 1000.0));
      });
  writer.finish();
  drain_uploader(l);
  gpu::sync_setup(l.stream);
  const double secs = std::chrono::duration<double>(Clock::now() - t_w4).count();
  const double gb = double(std::filesystem::file_size(target.cache_path)) / 1e9;
  log("w4a4", std::format("calibrated & cached (key={} · {:.1f} GB · {:.2f} s · {})", target.cache_key, gb, secs, target.cache_path.string()));
  return resident;
}

}

void export_self_contained_w4a4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                const std::filesystem::path& out_path, cudaStream_t stream,
                                const W4A4LoadOptions& w4a4) {
  const auto t0 = Clock::now();
  const Safetensors file(checkpoint);
  if (has_nvfp4_blocks(file))
    throw std::runtime_error(checkpoint.string() + ": cannot export W4A4 from an NVFP4 checkpoint; pass an INT8 or BF16 checkpoint");
  const bool file_self_contained = is_self_contained_w4a4(file);
  if (has_w4a4_blocks(file) && !file_self_contained)
    throw std::runtime_error(checkpoint.string() + ": cannot export from a W4A4 sidecar; pass the base INT8/BF16 checkpoint");
  if (file_self_contained && w4a4.w4a4_weights.empty())
    throw std::runtime_error(checkpoint.string() + ": checkpoint is already a self-contained W4A4 model");

  std::optional<Safetensors> overlay_owner;
  Heap dummy_heap;
  detail::Load l = detail::make_load(checkpoint, file, stack, dummy_heap, stream, w4a4.adapter_overlay, overlay_owner);

  const std::vector<lora::Linear> linears = model::linears();
  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  const bool use_sidecar = !w4a4.w4a4_weights.empty();
  detail::ExportPrefix prefix = detail::prepare_export_prefix(l, linears, !use_sidecar);

  std::optional<Safetensors> sidecar_owner;
  std::vector<W4LayerViews> sidecar_views;
  std::vector<linear::int4::LayerSpec> specs;
  int max_n = 0, max_k = 0, max_rank = 0;
  const linear::int4::CalibrateOptions calib_opts = effective_int4_options(w4a4);
  int group_size = calib_opts.group_size;
  std::filesystem::path act_scales_path;

  if (use_sidecar) {
    if (!w4a4.adapter_overlay.empty())
      throw std::runtime_error("export_self_contained_w4a4: --w4a4-weights sidecar cannot be combined with an adapter overlay (--dwd-adapter)");
    if (!std::filesystem::exists(w4a4.w4a4_weights))
      throw std::runtime_error("export_self_contained_w4a4: w4a4 weights not found: " + w4a4.w4a4_weights.string());
    sidecar_owner.emplace(w4a4.w4a4_weights);
    const auto pfx_opt = w4a4_block_prefix(*sidecar_owner);
    if (!pfx_opt) throw std::runtime_error(w4a4.w4a4_weights.string() + ": missing W4A4 block tensors");
    specs.reserve(block_linear_count);
    sidecar_views.reserve(block_linear_count);
    group_size = 0;
    for (std::size_t idx = 0; idx < block_linear_count; ++idx) {
      linear::int4::LayerSpec sp{strip_diffusion_prefix(linears[idx].key), linears[idx].rows, linears[idx].cols, 0};
      const W4LayerViews v = inspect_w4_layer(*sidecar_owner, w4a4.w4a4_weights, *pfx_opt, sp);
      if (group_size == 0) group_size = v.grp;
      else if (v.grp != group_size)
        throw std::runtime_error(w4a4.w4a4_weights.string() + ": mixed W4A4 group sizes (" +
                                 std::to_string(group_size) + " vs " + std::to_string(v.grp) + ")");
      sp.rank = v.rank;
      max_n = std::max(max_n, sp.n);
      max_k = std::max(max_k, sp.k);
      max_rank = std::max(max_rank, v.rank);
      specs.push_back(std::move(sp));
      sidecar_views.push_back(v);
    }
  } else {
    specs = build_calib_specs(linears, max_n, max_k, max_rank);
    act_scales_path = detail::resolve_nvfp4_act_scales(w4a4.act_scales, checkpoint, is_w4a4_image_checkpoint(l), nullptr);
  }

  prefix.specs.reserve(prefix.specs.size() + specs.size() * 5);
  append_w4a4_specs(prefix.specs, specs, max_rank, group_size);
  auto meta = use_sidecar ? build_sidecar_repack_meta(*sidecar_owner, file, max_rank, group_size)
                          : build_w4a4_meta(max_rank, group_size, "tela_w4a4_v1", true, calib_opts, act_scales_path);
  if (!use_sidecar) {
    if (const auto it = file.metadata().find("config"); it != file.metadata().end())
      meta.emplace_back("config", it->second);
  }
  SafetensorsStreamWriter writer(out_path, prefix.specs, meta);

  Heap scratch;
  if (prefix.needs_ref_gpu() || !use_sidecar) {
    l.values = static_cast<float*>(scratch.alloc(prefix.max_value_bytes));
    l.stage = scratch.alloc(prefix.max_stage_bytes);
    if (prefix.max_factor_bytes > 0) l.factors = scratch.alloc(prefix.max_factor_bytes);
  }
  void* d_ref_out = prefix.needs_ref_gpu() ? scratch.alloc(prefix.max_ref_bf16_bytes) : nullptr;
  detail::write_export_prefix(l, linears, prefix, d_ref_out, writer);

  const std::string label = out_path.filename().string();
  if (use_sidecar) {
    for (int i = 0; i < block_count; ++i) {
      for (int j = 0; j < 4; ++j) {
        const W4LayerViews& v = sidecar_views[std::size_t(i) * 4 + j];
        writer.write_host(v.qw->data, v.qw->bytes);
        writer.write_host(v.ws->data, v.ws->bytes);
        writer.write_host(v.lu->data, v.lu->bytes);
        writer.write_host(v.ld->data, v.ld->bytes);
        writer.write_host(v.sm->data, v.sm->bytes);
      }
      const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      if (w4a4.on_calibrate) w4a4.on_calibrate(i + 1, block_count, elapsed_ms, label);
    }
  } else if (!calib_opts.hessians_dir.empty()) {
    const detail::HessianSource hess_src = detail::HessianSource::open(calib_opts.hessians_dir);
    const Safetensors act_file(act_scales_path);
    auto* d_x_rms = static_cast<bf16*>(scratch.alloc(std::size_t(max_k) * sizeof(bf16)));
    auto* d_tri_f32 = static_cast<float*>(scratch.alloc(hessian::upper_tri_elems(max_k) * sizeof(float), 256));
    auto* d_h_f64 = static_cast<double*>(scratch.alloc(std::size_t(max_k) * max_k * sizeof(double), 256));
    linear::hessian_gptq::Engine hess_eng(max_n, max_k, max_rank);

    for (int i = 0; i < block_count; ++i) {
      for (int j = 0; j < 4; ++j) {
        const std::size_t idx = std::size_t(i) * 4 + j;
        const auto& sp = specs[idx];
        detail::load_folded_fp32(l, linears[idx]);
        const TensorView& act_v = expect_act_scale(act_file, act_scales_path, sp);
        detail::upload(l, d_x_rms, act_v.data, act_v.bytes);
        const std::vector<float> tri = hess_src.load_tri(sp.prefix, sp.k);
        detail::upload(l, d_tri_f32, tri.data(), tri.size() * sizeof(float));
        hessian::unpack_upper_tri_f64_dev(d_tri_f32, d_h_f64, sp.k, l.stream);
        linear::hessian_gptq::Int4Config hcfg;
        hcfg.rank = sp.rank;
        hcfg.group_size = group_size;
        hcfg.outer_iters = calib_opts.iters;
        hcfg.damping = calib_opts.damping;
        hcfg.smooth_alpha = calib_opts.alpha;
        hcfg.compute_baseline = false;
        const auto res = hess_eng.calibrate_int4_layer(l.values, d_x_rms, d_h_f64, sp.n, sp.k, hcfg, l.stream);
        write_full_hessian_w4a4_layer(writer, res);
      }
      const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      if (w4a4.on_calibrate) {
        w4a4.on_calibrate(i + 1, block_count, elapsed_ms, label);
      } else if ((i + 1) % 10 == 0) {
        log("w4a4", std::format("exporting Full-Hessian [{}/{}] ({:.1f} s)", i + 1, block_count, elapsed_ms / 1000.0));
      }
    }
    gpu::sync_setup(stream);
  } else {
    const Safetensors act_file(act_scales_path);
    auto* d_x_rms = static_cast<bf16*>(scratch.alloc(std::size_t(max_k) * sizeof(bf16)));
    std::size_t max_w4_bytes = 0;
    for (const auto& sp : specs)
      max_w4_bytes = std::max(max_w4_bytes, linear::int4::weight_bytes(sp.n, sp.k, sp.rank, group_size));
    void* d_w4_layer = scratch.alloc(max_w4_bytes, 256);
    linear::int4::Calibrator calibrator(max_n, max_k, max_rank, calib_opts);

    for (int i = 0; i < block_count; ++i) {
      for (int j = 0; j < 4; ++j) {
        const std::size_t idx = std::size_t(i) * 4 + j;
        calibrate_and_pack_layer(l, linears[idx], specs[idx], int(idx), max_rank, group_size, act_file,
                                 act_scales_path, d_x_rms, d_w4_layer, calibrator, writer);
      }
      const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      if (w4a4.on_calibrate) {
        w4a4.on_calibrate(i + 1, block_count, elapsed_ms, label);
      } else if ((i + 1) % 10 == 0) {
        log("w4a4", std::format("exporting [{}/{}] ({:.1f} s)", i + 1, block_count, elapsed_ms / 1000.0));
      }
    }
    gpu::sync_setup(stream);
  }

  writer.finish();
  const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
  const double gb = double(std::filesystem::file_size(out_path)) / 1e9;
  log("w4a4", std::format("exported self-contained ({:.2f} GB · g={} · r={} · {:.2f} s · {})", gb, group_size,
                          max_rank, secs, out_path.string()));
}

}
