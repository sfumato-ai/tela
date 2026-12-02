#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/dit/weights_internal.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::model {
namespace {

using bf16 = __nv_bfloat16;
using Clock = std::chrono::steady_clock;
using linear::Format;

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

struct Nvfp4LayerViews {
  const TensorView* w = nullptr;
  const TensorView* ws = nullptr;
  const TensorView* ws2 = nullptr;
  const TensorView* sm = nullptr;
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
  return {&w, &ws, &ws2, sm};
}

struct StreamSpec {
  std::string name;
  const char* dtype;
  std::vector<std::int64_t> shape;
  std::uint64_t bytes = 0;
};

class Nvfp4FileWriter {
 public:
  Nvfp4FileWriter(const std::filesystem::path& final_path, const std::vector<StreamSpec>& specs,
                  const std::vector<std::pair<std::string, std::string>>& meta)
      : final_path_(final_path) {
    if (!final_path_.parent_path().empty()) std::filesystem::create_directories(final_path_.parent_path());
    tmp_path_ = final_path_;
    tmp_path_ += ".tmp." + std::to_string(os::process_id());

    nlohmann::ordered_json header = nlohmann::ordered_json::object();
    nlohmann::ordered_json m = nlohmann::ordered_json::object();
    for (const auto& [k, v] : meta) m[k] = v;
    header["__metadata__"] = std::move(m);

    std::uint64_t off = 0;
    for (const auto& s : specs) {
      header[s.name] = {{"dtype", s.dtype}, {"shape", s.shape}, {"data_offsets", {off, off + s.bytes}}};
      off += s.bytes;
    }
    expected_bytes_ = off;
    std::string text = header.dump();
    text.resize((text.size() + 7) / 8 * 8, ' ');

    fp_ = std::fopen(tmp_path_.string().c_str(), "wb");
    if (!fp_) throw std::runtime_error("nvfp4 export: cannot open " + tmp_path_.string());
    io_buf_.resize(4ull << 20);
    std::setvbuf(fp_, io_buf_.data(), _IOFBF, io_buf_.size());
    const std::uint64_t hdr_len = text.size();
    if (std::fwrite(&hdr_len, 8, 1, fp_) != 1 || std::fwrite(text.data(), 1, text.size(), fp_) != text.size()) {
      std::fclose(fp_);
      fp_ = nullptr;
      std::error_code ec;
      std::filesystem::remove(tmp_path_, ec);
      throw std::runtime_error("nvfp4 export: failed writing header to " + tmp_path_.string());
    }
  }

  ~Nvfp4FileWriter() {
    if (fp_) std::fclose(fp_);
    if (!finished_ && !tmp_path_.empty()) {
      std::error_code ec;
      std::filesystem::remove(tmp_path_, ec);
    }
  }
  Nvfp4FileWriter(const Nvfp4FileWriter&) = delete;
  Nvfp4FileWriter& operator=(const Nvfp4FileWriter&) = delete;

  void write_host(const void* data, std::size_t bytes) {
    if (bytes == 0) return;
    if (std::fwrite(data, 1, bytes, fp_) != bytes)
      throw std::runtime_error("nvfp4 export: write failed on " + tmp_path_.string());
    bytes_written_ += bytes;
  }

  void write_dev(const void* dev_ptr, std::size_t bytes, std::vector<std::byte>& stage, cudaStream_t stream) {
    if (bytes == 0) return;
    if (stage.size() < bytes) stage.resize(bytes);
    CUDA_CHECK(cudaMemcpyAsync(stage.data(), dev_ptr, bytes, cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    write_host(stage.data(), bytes);
  }

  void finish() {
    if (finished_) return;
    if (bytes_written_ != expected_bytes_)
      throw std::runtime_error("nvfp4 export: byte count mismatch (wrote " + std::to_string(bytes_written_) +
                               ", expected " + std::to_string(expected_bytes_) + ")");
    if (std::fflush(fp_) != 0 || std::fclose(fp_) != 0) {
      fp_ = nullptr;
      throw std::runtime_error("nvfp4 export: failed closing " + tmp_path_.string());
    }
    fp_ = nullptr;
    std::filesystem::rename(tmp_path_, final_path_);
    finished_ = true;
  }

 private:
  std::filesystem::path final_path_, tmp_path_;
  std::FILE* fp_ = nullptr;
  std::vector<char> io_buf_;
  std::uint64_t expected_bytes_ = 0;
  std::uint64_t bytes_written_ = 0;
  bool finished_ = false;
};

void append_block_nvfp4_specs(std::vector<StreamSpec>& specs, const std::vector<lora::Linear>& linears,
                              std::size_t block_linear_count) {
  for (std::size_t i = 0; i < block_linear_count; ++i) {
    const lora::Linear& lin = linears[i];
    const std::string base = "model." + lin.key;
    specs.push_back({base + ".weight", "U8", {lin.rows, lin.cols / 2}, std::uint64_t(lin.rows) * (lin.cols / 2)});
    specs.push_back({base + ".weight_scale", "F8_E4M3", {lin.rows, lin.cols / linear::nvfp4::k_block_elems},
                     std::uint64_t(lin.rows) * (lin.cols / linear::nvfp4::k_block_elems)});
    specs.push_back({base + ".weight_scale_2", "F32", {1}, sizeof(float)});
    specs.push_back({base + ".smooth_scale", "BF16", {lin.cols}, std::uint64_t(lin.cols) * sizeof(bf16)});
  }
}

std::vector<std::pair<std::string, std::string>> build_nvfp4_meta(int hadamard,
                                                                  const std::filesystem::path& act_scales_path,
                                                                  bool self_contained) {
  return {
      {"format", "nvfp4"},
      {"self_contained", self_contained ? "true" : "false"},
      {"block_size", "16"},
      {"scale_dtype", "F8_E4M3"},
      {"hadamard", hadamard == linear::nvfp4::k_block_elems ? "16" : "none"},
      {"calibration", "smoothquant_awq_4over6"},
      {"weight_scale_search", "awq_4over6"},
      {"act_scales", act_scales_path.filename().string()},
  };
}

linear::Weight calibrate_and_write_nvfp4_linear(detail::Load& l, const lora::Linear& lin, const Safetensors& act_file,
                                                const std::filesystem::path& act_scales_path, int hadamard,
                                                bf16* d_x_rms, std::uint8_t* d_ws_linear, void* out_mem,
                                                std::vector<std::byte>& host_stage, Nvfp4FileWriter& writer) {
  detail::load_folded_fp32(l, lin);
  const std::string pfx = detail::strip_diffusion_prefix(lin.key);
  const TensorView& act_v = act_file.at(pfx);
  if (act_v.dtype != Dtype::bf16 || act_v.shape != std::vector<std::int64_t>{lin.cols})
    throw std::runtime_error(act_scales_path.string() + ": unexpected shape/dtype for " + pfx);
  detail::upload(l, d_x_rms, act_v.data, act_v.bytes);
  const linear::Weight nv_w = linear::nvfp4::place_weight(out_mem, lin.rows, lin.cols, hadamard, true);
  linear::nvfp4::calibrate_weight(l.values, d_x_rms, nv_w, l.stream);
  const std::size_t ws_bytes = std::size_t(lin.rows) * (lin.cols / linear::nvfp4::k_block_elems);
  linear::nvfp4::unpack_weight_scales(nv_w.block_scale, d_ws_linear, lin.rows, lin.cols, l.stream);
  writer.write_dev(nv_w.codes, std::size_t(lin.rows) * (lin.cols / 2), host_stage, l.stream);
  writer.write_dev(d_ws_linear, ws_bytes, host_stage, l.stream);
  writer.write_dev(nv_w.scale, sizeof(float), host_stage, l.stream);
  writer.write_dev(nv_w.smooth_scale, std::size_t(lin.cols) * sizeof(bf16), host_stage, l.stream);
  return nv_w;
}

int load_nvfp4_from_file(Model& model, detail::Load& l, const Safetensors& src_file,
                         const std::filesystem::path& src_path, Heap& scratch, const std::vector<lora::Linear>& linears,
                         std::size_t effective_budget_bytes, Clock::time_point t_load_start, std::string_view tag) {
  const auto pfx_opt = nvfp4_block_prefix(src_file);
  if (!pfx_opt)
    throw std::runtime_error(src_path.string() + ": missing NVFP4 block tensors (blocks.0.attn.qkv_proj.weight_scale_2)");

  const int hadamard = detail::parse_nvfp4_hadamard(src_file, src_path);
  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  std::vector<Nvfp4LayerViews> views;
  views.reserve(block_linear_count);
  std::size_t max_ws_bytes = 0;
  for (std::size_t idx = 0; idx < block_linear_count; ++idx) {
    views.push_back(inspect_nvfp4_layer(src_file, src_path, *pfx_opt, linears[idx]));
    max_ws_bytes = std::max(max_ws_bytes, views.back().ws->bytes);
  }

  std::uint8_t* d_ws_raw = nullptr;
  const int resident = detail::load_dit_blocks(
      model, l, scratch, effective_budget_bytes, round_up(max_ws_bytes, std::size_t(256)),
      [&](int i, int j) {
        const std::size_t idx = std::size_t(i) * 4 + j;
        const lora::Linear& lin = linears[idx];
        return linear::nvfp4::weight_bytes(lin.rows, lin.cols, views[idx].sm != nullptr);
      },
      [&](int) { d_ws_raw = static_cast<std::uint8_t*>(scratch.alloc(max_ws_bytes, 256)); },
      [&](int, int, std::size_t idx) {
        const lora::Linear& lin = linears[idx];
        const Nvfp4LayerViews& v = views[idx];
        const bool has_sm = v.sm != nullptr;
        linear::Weight out = linear::nvfp4::place_weight(
            l.alloc(linear::nvfp4::weight_bytes(lin.rows, lin.cols, has_sm)), lin.rows, lin.cols, hadamard, has_sm);
        detail::upload(l, out.codes, v.w->data, v.w->bytes);
        detail::upload(l, d_ws_raw, v.ws->data, v.ws->bytes);
        linear::nvfp4::pack_weight_scales(d_ws_raw, const_cast<std::uint8_t*>(out.block_scale), lin.rows, lin.cols,
                                          l.stream);
        detail::upload(l, out.scale, v.ws2->data, v.ws2->bytes);
        if (has_sm) detail::upload(l, const_cast<bf16*>(out.smooth_scale), v.sm->data, v.sm->bytes);
        return out;
      },
      [&](int i) {
        if (opts.on_calibrate) {
          const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t_load_start).count();
          opts.on_calibrate(i + 1, block_count, ms, "load:" + src_path.filename().string());
        }
      });

  detail::drain_uploader(l);
  gpu::sync_setup(l.stream);
  const double secs = std::chrono::duration<double>(Clock::now() - t_load_start).count();
  const double gb = double(std::filesystem::file_size(src_path)) / 1e9;
  const bool smoothed = !views.empty() && views[0].sm != nullptr;
  log("nvfp4", std::format("{} ({:.2f} GB · {:.2f} s · hadamard={} · smooth={} · resident={}/{} · {})", tag, gb, secs,
                           hadamard == linear::nvfp4::k_block_elems ? "16" : "none", smoothed ? "on" : "off", resident,
                           block_count, src_path.filename().string()));
  return resident;
}

}

bool has_nvfp4_blocks(const Safetensors& file) { return nvfp4_block_prefix(file).has_value(); }

bool is_self_contained_nvfp4(const Safetensors& file) {
  return has_nvfp4_blocks(file) && detail::has_non_block_tensors(file);
}

namespace detail {

int parse_nvfp4_hadamard(const Safetensors& file, const std::filesystem::path& path) {
  const auto it = file.metadata().find("hadamard");
  if (it == file.metadata().end() || it->second.empty() || it->second == "none" || it->second == "0" ||
      it->second == "false")
    return 0;
  if (it->second == "16") return linear::nvfp4::k_block_elems;
  throw std::runtime_error(path.string() + ": unsupported NVFP4 hadamard metadata '" + it->second +
                           "' (expected '16' or 'none')");
}

int load_nvfp4_blocks(Model& model, Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                      bool self_contained, const W4A4LoadOptions& opts, const std::vector<lora::Linear>& linears,
                      std::size_t effective_budget_bytes, std::size_t blk_value_bytes, std::size_t blk_stage_bytes,
                      std::size_t blk_factor_bytes, Clock::time_point t_load_start) {
  if (self_contained) {
    return load_nvfp4_from_file(model, l, l.file, checkpoint, scratch, linears, effective_budget_bytes, t_load_start,
                                "loaded");
  }

  const auto t_cal = Clock::now();
  const int hadamard = opts.nvfp4_hadamard ? linear::nvfp4::k_block_elems : 0;
  const std::filesystem::path act_scales_path = linear::int4::find_act_scales(opts.act_scales);
  linear::int4::CacheKeyInputs kin{
      .checkpoint = checkpoint, .fold_loras = {}, .act_scales = act_scales_path, .adapter_overlay = opts.adapter_overlay};
  for (const lora::File& lf : l.stack.files) {
    if (lf.apply != lora::Apply::fold) continue;
    const std::uint64_t fsz = std::filesystem::exists(lf.path) ? std::filesystem::file_size(lf.path) : 0;
    kin.fold_loras.push_back({lf.path.filename().string(), lf.strength, fsz, lf.path});
  }
  const std::string_view tag =
      hadamard == linear::nvfp4::k_block_elems ? "h3_nvfp4_sq_awq_4over6_v2|hadamard=16|" : "h3_nvfp4_sq_awq_4over6_v2|hadamard=none|";
  const std::string cache_key = linear::int4::compute_cache_key(kin, tag);
  const std::filesystem::path cache_path = linear::int4::default_cache_path(cache_key, "nvfp4");
  if (std::filesystem::exists(cache_path)) {
    const Safetensors cached(cache_path);
    return load_nvfp4_from_file(model, l, cached, cache_path, scratch, linears, effective_budget_bytes, t_load_start,
                                "cache hit");
  }

  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  std::size_t max_ws_bytes = 0, max_k = 0;
  for (std::size_t i = 0; i < block_linear_count; ++i) {
    max_ws_bytes = std::max(max_ws_bytes, std::size_t(linears[i].rows) * (linears[i].cols / linear::nvfp4::k_block_elems));
    max_k = std::max(max_k, std::size_t(linears[i].cols));
  }
  std::vector<StreamSpec> specs;
  specs.reserve(block_linear_count * 4);
  append_block_nvfp4_specs(specs, linears, block_linear_count);
  const auto meta = build_nvfp4_meta(hadamard, act_scales_path, false);

  const Safetensors act_file(act_scales_path);
  Nvfp4FileWriter writer(cache_path, specs, meta);
  std::uint8_t* d_ws_linear = nullptr;
  bf16* d_x_rms = nullptr;
  std::vector<std::byte> host_stage;
  const std::size_t calib_scratch = blk_value_bytes + blk_stage_bytes + blk_factor_bytes +
                                    round_up(max_ws_bytes, std::size_t(256)) +
                                    round_up(max_k * sizeof(bf16), std::size_t(256)) + (std::size_t(32) << 20);

  const int resident = load_dit_blocks(
      model, l, scratch, effective_budget_bytes, calib_scratch,
      [&](int i, int j) {
        const lora::Linear& lin = linears[std::size_t(i) * 4 + j];
        return linear::nvfp4::weight_bytes(lin.rows, lin.cols, true);
      },
      [&](int r) {
        if (!opts.on_calibrate) {
          log("nvfp4", std::format("cache miss (key={}) · calibrating {} blocks (smoothquant+awq+4/6 · hadamard={} · resident={}/{})...",
                                   cache_key, block_count, hadamard == linear::nvfp4::k_block_elems ? "16" : "none", r,
                                   block_count));
        }
        l.values = static_cast<float*>(scratch.alloc(blk_value_bytes));
        l.stage = scratch.alloc(blk_stage_bytes);
        if (blk_factor_bytes > 0) l.factors = scratch.alloc(blk_factor_bytes);
        d_ws_linear = static_cast<std::uint8_t*>(scratch.alloc(max_ws_bytes, 256));
        d_x_rms = static_cast<bf16*>(scratch.alloc(max_k * sizeof(bf16), 256));
      },
      [&](int, int, std::size_t idx) {
        const lora::Linear& lin = linears[idx];
        void* out_mem = l.alloc(linear::nvfp4::weight_bytes(lin.rows, lin.cols, true));
        return calibrate_and_write_nvfp4_linear(l, lin, act_file, act_scales_path, hadamard, d_x_rms, d_ws_linear,
                                                out_mem, host_stage, writer);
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

  std::optional<Safetensors> overlay_owner;
  if (!opts.adapter_overlay.empty()) overlay_owner.emplace(opts.adapter_overlay);

  Heap dummy_heap;
  detail::Load l{
      .path = checkpoint,
      .file = file,
      .stack = stack,
      .heap = dummy_heap,
      .stream = stream,
      .root = detail::detect_root(file),
      .overlay_path = overlay_owner ? &opts.adapter_overlay : nullptr,
      .overlay = overlay_owner ? &*overlay_owner : nullptr,
      .overlay_root = overlay_owner ? detail::detect_overlay_root(*overlay_owner) : std::string_view(""),
  };
  detail::check_counts(l);

  const std::filesystem::path act_scales_path = linear::int4::find_act_scales(opts.act_scales);
  const Safetensors act_file(act_scales_path);

  const std::vector<lora::Linear> linears = model::linears();
  const std::size_t block_linear_count = std::size_t(block_count) * 4;

  std::size_t max_value_bytes = 0, max_stage_bytes = 0, max_factor_bytes = 0, max_out_bytes = 0, max_ws_bytes = 0,
              max_k = 0;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    const lora::Linear& lin = linears[i];
    const Format stored = detail::check_linear(l, lin);
    const std::size_t vbytes = std::size_t(lin.rows) * lin.cols * sizeof(float);
    const std::size_t sbytes = linear::weight_bytes(stored, lin.rows, lin.cols);
    const std::size_t fbytes = lora::factor_bytes(stack, lora::Apply::fold, lin.key);
    if (i < block_linear_count) {
      max_value_bytes = std::max(max_value_bytes, vbytes);
      max_stage_bytes = std::max(max_stage_bytes, sbytes);
      max_factor_bytes = std::max(max_factor_bytes, fbytes);
      max_out_bytes = std::max(max_out_bytes, linear::nvfp4::weight_bytes(lin.rows, lin.cols, true));
      max_ws_bytes = std::max(max_ws_bytes, std::size_t(lin.rows) * (lin.cols / linear::nvfp4::k_block_elems));
      max_k = std::max(max_k, std::size_t(lin.cols));
    } else if (fbytes > 0 || stored != Format::bf16) {
      max_value_bytes = std::max(max_value_bytes, vbytes);
      max_stage_bytes = std::max(max_stage_bytes, sbytes);
      max_factor_bytes = std::max(max_factor_bytes, fbytes);
      max_out_bytes = std::max(max_out_bytes, std::size_t(lin.rows) * lin.cols * sizeof(bf16));
    }
  }

  const std::vector<std::string> verbatim_rel = detail::verbatim_non_block_rel_names();
  std::vector<detail::ResolvedTensor> verbatim_resolved;
  verbatim_resolved.reserve(verbatim_rel.size());
  std::vector<StreamSpec> specs;
  specs.reserve(verbatim_rel.size() + (linears.size() - block_linear_count) + block_linear_count * 4);

  for (const std::string& rel : verbatim_rel) {
    detail::ResolvedTensor res = detail::resolve_tensor(l, rel);
    if (!res.file->has(res.name) &&
        (rel.starts_with("audio_patch_proj.") || rel.starts_with("final_layer.audio_out.")))
      continue;
    const TensorView& v = res.file->at(res.name);
    specs.push_back({std::string(detail::root) + rel, dtype_name(v.dtype), v.shape, v.bytes});
    verbatim_resolved.push_back(std::move(res));
  }
  for (std::size_t i = block_linear_count; i < linears.size(); ++i) {
    const lora::Linear& lin = linears[i];
    specs.push_back({"model." + lin.key + ".weight", "BF16", {lin.rows, lin.cols},
                     std::uint64_t(lin.rows) * lin.cols * sizeof(bf16)});
  }
  append_block_nvfp4_specs(specs, linears, block_linear_count);

  const int hadamard = opts.nvfp4_hadamard ? linear::nvfp4::k_block_elems : 0;
  auto meta = build_nvfp4_meta(hadamard, act_scales_path, true);
  if (const auto it = file.metadata().find("config"); it != file.metadata().end())
    meta.emplace_back("config", it->second);

  Nvfp4FileWriter writer(out_path, specs, meta);
  for (const detail::ResolvedTensor& res : verbatim_resolved) {
    const TensorView& v = res.file->at(res.name);
    writer.write_host(v.data, v.bytes);
  }

  Heap scratch;
  l.values = static_cast<float*>(scratch.alloc(max_value_bytes));
  l.stage = scratch.alloc(max_stage_bytes);
  if (max_factor_bytes > 0) l.factors = scratch.alloc(max_factor_bytes);
  void* d_out = scratch.alloc(max_out_bytes, 256);
  auto* d_ws_linear = static_cast<std::uint8_t*>(scratch.alloc(max_ws_bytes, 256));
  auto* d_x_rms = static_cast<bf16*>(scratch.alloc(max_k * sizeof(bf16), 256));
  std::vector<std::byte> host_stage;

  detail::write_export_refiner_linears(l, stack, linears, block_linear_count, d_out, host_stage,
                                       [&](const void* p, std::size_t n) { writer.write_host(p, n); });

  const std::string label = out_path.filename().string();
  for (int i = 0; i < block_count; ++i) {
    for (int j = 0; j < 4; ++j) {
      calibrate_and_write_nvfp4_linear(l, linears[std::size_t(i) * 4 + j], act_file, act_scales_path, hadamard, d_x_rms,
                                       d_ws_linear, d_out, host_stage, writer);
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
  log("nvfp4", std::format("exported self-contained ({:.2f} GB · smoothquant+awq+4/6 · hadamard={} · act_scales={} · folded_loras={} · {:.2f} s · {})",
                           gb, hadamard == linear::nvfp4::k_block_elems ? "16" : "none",
                           act_scales_path.filename().string(), opts.fold_loras.size(), secs, out_path.string()));
}

}
