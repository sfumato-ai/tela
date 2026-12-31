#include "models/magi2/quantize.h"

#include "core/bf16.h"
#include "core/blas.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/json.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "core/scope_guard.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/convrot.h"
#include "kernels/linear/linear.h"
#include "models/common/hessian.h"
#include "seppia/core/convert.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::models::magi2 {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_align = 256u;

std::string strip_weight_suffix(std::string_view name) {
  constexpr std::string_view k_sfx = ".weight";
  if (name.ends_with(k_sfx)) return std::string(name.substr(0, name.size() - k_sfx.size()));
  return std::string(name);
}

std::string format_shard_name(std::size_t idx_1based, std::size_t total) {
  std::ostringstream oss;
  oss << "model-" << std::setw(5) << std::setfill('0') << idx_1based << "-of-" << std::setw(5) << std::setfill('0')
      << total << ".safetensors";
  return oss.str();
}

const char* static_dtype_code(Dtype dt) {
  switch (dt) {
    case Dtype::f32: return "F32";
    case Dtype::f16: return "F16";
    case Dtype::bf16: return "BF16";
    case Dtype::i8: return "I8";
    case Dtype::u8: return "U8";
    case Dtype::i16: return "I16";
    case Dtype::u16: return "U16";
    case Dtype::i32: return "I32";
    case Dtype::i64: return "I64";
    case Dtype::f64: return "F64";
    case Dtype::f8_e4m3: return "F8_E4M3";
  }
  throw std::runtime_error("magi2 quantize: unsupported dtype");
}

void read_tensor_slice_bytes(const Safetensors& st, const TensorView& tv, std::size_t off, void* dst, std::size_t n) {
  if (n == 0) return;
  const ByteSource bs = st.slice(tv);
  TELA_CHECK(checked::add(off, n) <= bs.bytes, "magi2 quantize: tensor read out of bounds");
  if (bs.file) {
    bs.file->read_cached(checked::add(bs.offset_bytes, off), dst, n);
  } else {
    std::memcpy(dst, bs.ptr() + off, n);
  }
}

void convert_bytes_to_bf16(const std::byte* src, Dtype dt, std::size_t count, std::uint16_t* dst) {
  if (dt == Dtype::bf16) {
    std::memcpy(dst, src, count * sizeof(std::uint16_t));
    return;
  }
  if (dt == Dtype::f32) {
    const auto* f = reinterpret_cast<const float*>(src);
    for (std::size_t i = 0; i < count; ++i) dst[i] = bf16::from_f32(f[i]);
    return;
  }
  if (dt == Dtype::f16) {
    const auto* h = reinterpret_cast<const std::uint16_t*>(src);
    for (std::size_t i = 0; i < count; ++i) dst[i] = bf16::from_f32(seppia::f16_to_f32(h[i]));
    return;
  }
  throw std::runtime_error("magi2 quantize: expected float tensor for BF16 conversion");
}

void convert_bytes_to_f32(const std::byte* src, Dtype dt, std::size_t count, float* dst) {
  if (dt == Dtype::f32) {
    std::memcpy(dst, src, count * sizeof(float));
    return;
  }
  if (dt == Dtype::bf16) {
    const auto* b = reinterpret_cast<const std::uint16_t*>(src);
    for (std::size_t i = 0; i < count; ++i) dst[i] = bf16::to_f32(b[i]);
    return;
  }
  if (dt == Dtype::f16) {
    const auto* h = reinterpret_cast<const std::uint16_t*>(src);
    for (std::size_t i = 0; i < count; ++i) dst[i] = seppia::f16_to_f32(h[i]);
    return;
  }
  throw std::runtime_error("magi2 quantize: expected float tensor for F32 conversion");
}

std::size_t dtype_elem_bytes(Dtype dt) {
  switch (dt) {
    case Dtype::f32:
    case Dtype::i32: return 4u;
    case Dtype::f16:
    case Dtype::bf16:
    case Dtype::i16:
    case Dtype::u16: return 2u;
    case Dtype::i8:
    case Dtype::u8:
    case Dtype::f8_e4m3: return 1u;
    case Dtype::i64:
    case Dtype::f64: return 8u;
  }
  throw std::runtime_error("magi2 quantize: unsupported dtype size");
}

struct PlannedTensor {
  std::string src_name;
  std::string stem;
  TensorPrecision prec = TensorPrecision::bf16;
  bool is_3d = false;
  int experts = 1;
  int rows = 0;
  int cols = 0;
  std::string comfy_quant_json;
  std::size_t estimated_bytes = 0;
  int layer_group = -1;
};

struct Int8WsLayout {
  std::size_t chunk_cap = 0;
  std::size_t in_bytes = 0;
  std::size_t q_bytes = 0;
  std::size_t sc_bytes = 0;
  std::size_t total_bytes = 0;
};

Int8WsLayout int8_ws_layout(const PlannedTensor& pt) {
  const std::size_t total_rows = checked::mul(std::size_t(pt.experts), std::size_t(pt.rows));
  const std::size_t cols = std::size_t(pt.cols);
  const std::size_t max_chunk_rows =
      std::max<std::size_t>(1, PinnedUploader::k_default_slot_bytes / std::max<std::size_t>(1, cols * sizeof(float)));
  Int8WsLayout l{};
  l.chunk_cap = std::min(total_rows, max_chunk_rows);
  l.in_bytes = checked::round_up(checked::mul(l.chunk_cap, cols * sizeof(float)), k_align);
  l.q_bytes = checked::round_up(checked::mul(l.chunk_cap, cols), k_align);
  l.sc_bytes = checked::round_up(checked::mul(l.chunk_cap, sizeof(float)), k_align);
  l.total_bytes = checked::add(l.in_bytes, checked::add(l.q_bytes, l.sc_bytes));
  return l;
}

struct Nvfp4WsLayout {
  std::size_t f32_bytes = 0;
  std::size_t nv_bytes = 0;
  std::size_t lin_sc_bytes = 0;
  std::size_t total_bytes = 0;
};

Nvfp4WsLayout nvfp4_ws_layout(const PlannedTensor& pt) {
  const std::size_t plane_elems = checked::mul(std::size_t(pt.rows), std::size_t(pt.cols));
  const std::size_t plane_scales = checked::mul(std::size_t(pt.rows), std::size_t(pt.cols / 16));
  Nvfp4WsLayout l{};
  l.f32_bytes = checked::round_up(checked::mul(plane_elems, sizeof(float)), k_align);
  l.nv_bytes = checked::round_up(linear::nvfp4::weight_bytes(pt.rows, pt.cols, false), k_align);
  l.lin_sc_bytes = checked::round_up(plane_scales, k_align);
  l.total_bytes = checked::add(checked::add(l.f32_bytes, l.nv_bytes), l.lin_sc_bytes);
  return l;
}

struct MaterializedTensor {
  TensorSpec spec;
  std::vector<std::byte> bytes;
};

std::vector<MaterializedTensor> quantize_tensor_int8_convrot(const Safetensors& st, const PlannedTensor& pt,
                                                             Arena& dev_ws, PinnedUploader& uploader,
                                                             cudaStream_t stream) {
  const TensorView& tv = st.at(pt.src_name);
  TELA_CHECK(is_float_dtype(tv.dtype), "magi2 quantize: INT8-ConvRot source must be float: " + pt.src_name);
  TELA_CHECK((pt.cols % linear::convrot::k_group_size) == 0,
             "magi2 quantize: INT8-ConvRot requires cols % 256 == 0 for " + pt.src_name);

  const std::size_t total_rows = checked::mul(std::size_t(pt.experts), std::size_t(pt.rows));
  const std::size_t cols = std::size_t(pt.cols);
  const std::size_t src_elem = dtype_elem_bytes(tv.dtype);

  MaterializedTensor w_out{};
  w_out.spec.name = pt.stem + ".weight";
  w_out.spec.dtype = "I8";
  w_out.spec.shape = pt.is_3d ? std::vector<std::int64_t>{pt.experts, pt.rows, pt.cols}
                              : std::vector<std::int64_t>{pt.rows, pt.cols};
  w_out.spec.bytes = checked::mul(total_rows, cols);
  w_out.bytes.resize(w_out.spec.bytes);

  MaterializedTensor s_out{};
  s_out.spec.name = pt.stem + ".weight_scale";
  s_out.spec.dtype = "F32";
  s_out.spec.shape = pt.is_3d ? std::vector<std::int64_t>{pt.experts, pt.rows} : std::vector<std::int64_t>{pt.rows};
  s_out.spec.bytes = checked::mul(total_rows, sizeof(float));
  s_out.bytes.resize(s_out.spec.bytes);

  const Int8WsLayout ws = int8_ws_layout(pt);
  const std::size_t chunk_cap = ws.chunk_cap;
  TELA_CHECK(dev_ws.capacity() >= ws.total_bytes, "magi2 quantize: pre-sized workspace too small for INT8-ConvRot");

  std::byte* d_base = dev_ws.at(0);
  auto* d_in_f32 = reinterpret_cast<float*>(d_base);
  auto* d_in_bf16 = reinterpret_cast<__nv_bfloat16*>(d_base);
  auto* d_q = d_base + ws.in_bytes;
  auto* d_s = reinterpret_cast<float*>(d_base + ws.in_bytes + ws.q_bytes);

  std::vector<std::byte> raw_buf(checked::mul(chunk_cap, cols * src_elem));
  std::vector<std::uint16_t> bf16_buf(tv.dtype == Dtype::f32 ? 0u : checked::mul(chunk_cap, cols));

  for (std::size_t r0 = 0; r0 < total_rows; r0 += chunk_cap) {
    const std::size_t nr = std::min(chunk_cap, total_rows - r0);
    const std::size_t elems = checked::mul(nr, cols);
    const std::size_t raw_off = checked::mul(checked::mul(r0, cols), src_elem);
    const std::size_t raw_n = checked::mul(elems, src_elem);
    read_tensor_slice_bytes(st, tv, raw_off, raw_buf.data(), raw_n);

    linear::Weight lw{};
    lw.codes = d_q;
    lw.scale = d_s;
    lw.rows = static_cast<int>(nr);
    lw.cols = pt.cols;
    if (tv.dtype == Dtype::f32) {
      uploader.upload(d_in_f32, raw_buf.data(), raw_n, stream);
      linear::int8::quantize_weight(d_in_f32, std::nullopt, lw, stream);
    } else {
      convert_bytes_to_bf16(raw_buf.data(), tv.dtype, elems, bf16_buf.data());
      uploader.upload(d_in_bf16, bf16_buf.data(), elems * sizeof(std::uint16_t), stream);
      linear::int8::quantize_weight_bf16(d_in_bf16, std::nullopt, lw, stream);
    }

    uploader.download(w_out.bytes.data() + checked::mul(r0, cols), d_q, elems, stream);
    uploader.download(s_out.bytes.data() + checked::mul(r0, sizeof(float)), d_s, nr * sizeof(float), stream);
  }

  MaterializedTensor cq_out{};
  cq_out.spec.name = pt.stem + ".comfy_quant";
  cq_out.spec.dtype = "U8";
  cq_out.spec.shape = {static_cast<std::int64_t>(pt.comfy_quant_json.size())};
  cq_out.spec.bytes = pt.comfy_quant_json.size();
  cq_out.bytes.resize(pt.comfy_quant_json.size());
  std::memcpy(cq_out.bytes.data(), pt.comfy_quant_json.data(), pt.comfy_quant_json.size());

  std::vector<MaterializedTensor> out;
  out.reserve(3);
  out.push_back(std::move(w_out));
  out.push_back(std::move(s_out));
  out.push_back(std::move(cq_out));
  return out;
}

std::vector<MaterializedTensor> quantize_tensor_nvfp4(const Safetensors& st, const PlannedTensor& pt,
                                                      bool search_4over6, Arena& dev_ws, PinnedUploader& uploader,
                                                      cudaStream_t stream) {
  const TensorView& tv = st.at(pt.src_name);
  TELA_CHECK(is_float_dtype(tv.dtype), "magi2 quantize: NVFP4 source must be float: " + pt.src_name);
  TELA_CHECK((pt.cols % 16) == 0, "magi2 quantize: NVFP4 requires cols % 16 == 0 for " + pt.src_name);

  const std::size_t experts = std::size_t(pt.experts);
  const std::size_t rows = std::size_t(pt.rows);
  const std::size_t cols = std::size_t(pt.cols);
  const std::size_t src_elem = dtype_elem_bytes(tv.dtype);

  const std::size_t plane_codes = checked::mul(rows, cols / 2u);
  const std::size_t plane_scales = checked::mul(rows, cols / 16u);
  const std::size_t plane_elems = checked::mul(rows, cols);

  MaterializedTensor w_out{};
  w_out.spec.name = pt.stem + ".weight";
  w_out.spec.dtype = "U8";
  w_out.spec.shape = pt.is_3d ? std::vector<std::int64_t>{pt.experts, pt.rows, pt.cols / 2}
                              : std::vector<std::int64_t>{pt.rows, pt.cols / 2};
  w_out.spec.bytes = checked::mul(experts, plane_codes);
  w_out.bytes.resize(w_out.spec.bytes);

  MaterializedTensor sc_out{};
  sc_out.spec.name = pt.stem + ".weight_scale";
  sc_out.spec.dtype = "F8_E4M3";
  sc_out.spec.shape = pt.is_3d ? std::vector<std::int64_t>{pt.experts, pt.rows, pt.cols / 16}
                               : std::vector<std::int64_t>{pt.rows, pt.cols / 16};
  sc_out.spec.bytes = checked::mul(experts, plane_scales);
  sc_out.bytes.resize(sc_out.spec.bytes);

  MaterializedTensor sc2_out{};
  sc2_out.spec.name = pt.stem + ".weight_scale_2";
  sc2_out.spec.dtype = "F32";
  sc2_out.spec.shape = pt.is_3d ? std::vector<std::int64_t>{pt.experts} : std::vector<std::int64_t>{1};
  sc2_out.spec.bytes = checked::mul(experts, sizeof(float));
  sc2_out.bytes.resize(sc2_out.spec.bytes);

  const Nvfp4WsLayout ws = nvfp4_ws_layout(pt);
  TELA_CHECK(dev_ws.capacity() >= ws.total_bytes, "magi2 quantize: pre-sized workspace too small for NVFP4");

  std::byte* d_base = dev_ws.at(0);
  auto* d_f32 = reinterpret_cast<float*>(d_base);
  void* d_nv_mem = d_base + ws.f32_bytes;
  auto* d_lin_scales = reinterpret_cast<std::uint8_t*>(d_base + ws.f32_bytes + ws.nv_bytes);
  const linear::Weight w_nv = linear::nvfp4::place_weight(d_nv_mem, pt.rows, pt.cols, 0, false);

  std::vector<std::byte> raw_buf(checked::mul(plane_elems, src_elem));
  std::vector<float> f32_buf(plane_elems);

  for (std::size_t e = 0; e < experts; ++e) {
    const std::size_t raw_off = checked::mul(e, checked::mul(plane_elems, src_elem));
    read_tensor_slice_bytes(st, tv, raw_off, raw_buf.data(), raw_buf.size());
    convert_bytes_to_f32(raw_buf.data(), tv.dtype, plane_elems, f32_buf.data());

    uploader.upload(d_f32, f32_buf.data(), plane_elems * sizeof(float), stream);
    linear::nvfp4::quantize_weight(d_f32, w_nv, stream, search_4over6);
    linear::nvfp4::unpack_weight_scales(w_nv.block_scale, d_lin_scales, pt.rows, pt.cols, stream);

    uploader.download(w_out.bytes.data() + checked::mul(e, plane_codes), w_nv.codes, plane_codes, stream);
    uploader.download(sc_out.bytes.data() + checked::mul(e, plane_scales), d_lin_scales, plane_scales, stream);
    uploader.download(sc2_out.bytes.data() + checked::mul(e, sizeof(float)), w_nv.scale, sizeof(float), stream);
  }

  MaterializedTensor cq_out{};
  cq_out.spec.name = pt.stem + ".comfy_quant";
  cq_out.spec.dtype = "U8";
  cq_out.spec.shape = {static_cast<std::int64_t>(pt.comfy_quant_json.size())};
  cq_out.spec.bytes = pt.comfy_quant_json.size();
  cq_out.bytes.resize(pt.comfy_quant_json.size());
  std::memcpy(cq_out.bytes.data(), pt.comfy_quant_json.data(), pt.comfy_quant_json.size());

  std::vector<MaterializedTensor> out;
  out.reserve(4);
  out.push_back(std::move(w_out));
  out.push_back(std::move(sc_out));
  out.push_back(std::move(sc2_out));
  out.push_back(std::move(cq_out));
  return out;
}

MaterializedTensor copy_tensor_passthrough(const Safetensors& st, const PlannedTensor& pt) {
  const TensorView& tv = st.at(pt.src_name);
  MaterializedTensor m{};
  m.spec.name = pt.src_name;
  m.spec.dtype = static_dtype_code(tv.dtype);
  m.spec.shape = tv.shape;
  m.spec.bytes = tv.bytes;
  m.bytes.resize(tv.bytes);
  read_tensor_slice_bytes(st, tv, 0, m.bytes.data(), tv.bytes);
  return m;
}

Arena prepare_quant_workspace(std::span<const PlannedTensor> plan) {
  std::size_t max_dev_ws = 0;
  for (const PlannedTensor& pt : plan) {
    if (pt.prec == TensorPrecision::int8_convrot) {
      max_dev_ws = std::max(max_dev_ws, int8_ws_layout(pt).total_bytes);
    } else if (pt.prec == TensorPrecision::nvfp4) {
      max_dev_ws = std::max(max_dev_ws, nvfp4_ws_layout(pt).total_bytes);
    }
  }
  Arena ws;
  if (max_dev_ws > 0) ws.resize(max_dev_ws);
  return ws;
}

}  // namespace

QuantizeReport quantize_checkpoint(const fs::path& src_checkpoint, const fs::path& out_dir, const QuantizeOptions& opts,
                                   cudaStream_t stream) {
  if (opts.profile != QuantProfile::int8_convrot && opts.profile != QuantProfile::dynamic_nvfp4) {
    throw std::invalid_argument(
        "magi2 quantize: native quantizer supports INT8-ConvRot and Dynamic-NVFP4 only; "
        "use the external EXL3 Viterbi quantizer for UD-EXL3 profiles");
  }
  TELA_CHECK(opts.max_shard_bytes >= (std::size_t(1) << 20), "magi2 quantize: max_shard_bytes too small");

  const gpu::DeviceGuard dg(opts.device);
  const Safetensors st(src_checkpoint);
  QuantSummary src_quant{};
  const Config cfg = Config::load(st, &src_quant, opts.config_json);
  validate(cfg);

  std::vector<PlannedTensor> plan;
  plan.reserve(st.names().size());
  std::size_t est_total_bytes = 0;

  for (const std::string& name : st.names()) {
    const TensorView& tv = st.at(name);
    PlannedTensor pt{};
    pt.src_name = name;
    pt.stem = strip_weight_suffix(name);
    pt.prec = classify_tensor(name, opts.profile);
    pt.layer_group = parse_layer_index(name);

    if (pt.prec == TensorPrecision::bf16) {
      pt.estimated_bytes = tv.bytes;
    } else if (pt.prec == TensorPrecision::int8_convrot) {
      TELA_CHECK(tv.shape.size() == 2 || tv.shape.size() == 3,
                 "magi2 quantize: expected 2D/3D weight for INT8-ConvRot: " + name);
      TELA_CHECK(is_float_dtype(tv.dtype), "magi2 quantize: INT8-ConvRot source must be float: " + name);
      pt.is_3d = (tv.shape.size() == 3);
      pt.experts = pt.is_3d ? static_cast<int>(tv.shape[0]) : 1;
      pt.rows = static_cast<int>(tv.shape[pt.is_3d ? 1 : 0]);
      pt.cols = static_cast<int>(tv.shape[pt.is_3d ? 2 : 1]);
      TELA_CHECK(pt.experts > 0 && pt.rows > 0 && pt.cols > 0 && (pt.cols % linear::convrot::k_group_size) == 0,
                 "magi2 quantize: INT8-ConvRot requires positive dims and cols % 256 == 0 for " + name);
      nlohmann::json cq = {
          {"format", "int8_tensorwise"},
          {"convrot", true},
          {"convrot_groupsize", linear::convrot::k_group_size},
      };
      if (pt.is_3d) cq["num_experts"] = pt.experts;
      pt.comfy_quant_json = cq.dump();
      const std::size_t total_rows = checked::mul(std::size_t(pt.experts), std::size_t(pt.rows));
      pt.estimated_bytes = checked::add(checked::mul(total_rows, std::size_t(pt.cols)),
                                        checked::add(checked::mul(total_rows, sizeof(float)), pt.comfy_quant_json.size()));
    } else if (pt.prec == TensorPrecision::nvfp4) {
      TELA_CHECK(tv.shape.size() == 2 || tv.shape.size() == 3,
                 "magi2 quantize: expected 2D/3D weight for NVFP4: " + name);
      TELA_CHECK(is_float_dtype(tv.dtype), "magi2 quantize: NVFP4 source must be float: " + name);
      pt.is_3d = (tv.shape.size() == 3);
      pt.experts = pt.is_3d ? static_cast<int>(tv.shape[0]) : 1;
      pt.rows = static_cast<int>(tv.shape[pt.is_3d ? 1 : 0]);
      pt.cols = static_cast<int>(tv.shape[pt.is_3d ? 2 : 1]);
      TELA_CHECK(pt.experts > 0 && pt.rows > 0 && pt.cols > 0 && (pt.cols % 16) == 0,
                 "magi2 quantize: NVFP4 requires positive dims and cols % 16 == 0 for " + name);
      nlohmann::json cq = {
          {"format", "nvfp4"},
          {"group_size", 16},
      };
      if (pt.is_3d) cq["num_experts"] = pt.experts;
      pt.comfy_quant_json = cq.dump();
      const std::size_t total_rows = checked::mul(std::size_t(pt.experts), std::size_t(pt.rows));
      const std::size_t codes_b = checked::mul(total_rows, std::size_t(pt.cols / 2));
      const std::size_t sc_b = checked::mul(total_rows, std::size_t(pt.cols / 16));
      const std::size_t sc2_b = checked::mul(std::size_t(pt.experts), sizeof(float));
      pt.estimated_bytes = checked::add(checked::add(codes_b, sc_b), checked::add(sc2_b, pt.comfy_quant_json.size()));
    } else {
      throw std::runtime_error("magi2 quantize: unsupported native tensor precision for " + name);
    }

    est_total_bytes = checked::add(est_total_bytes, pt.estimated_bytes);
    plan.push_back(std::move(pt));
  }

  std::stable_sort(plan.begin(), plan.end(), [](const PlannedTensor& a, const PlannedTensor& b) {
    if (a.layer_group != b.layer_group) return a.layer_group < b.layer_group;
    return a.src_name < b.src_name;
  });

  std::vector<std::vector<std::size_t>> shard_groups;
  for (std::size_t i = 0; i < plan.size();) {
    const int grp = plan[i].layer_group;
    std::size_t j = i;
    std::size_t grp_bytes = 0;
    while (j < plan.size() && plan[j].layer_group == grp) {
      grp_bytes = checked::add(grp_bytes, plan[j].estimated_bytes);
      ++j;
    }
    if (shard_groups.empty()) {
      shard_groups.emplace_back();
    } else {
      std::size_t cur_bytes = 0;
      for (std::size_t idx : shard_groups.back()) cur_bytes = checked::add(cur_bytes, plan[idx].estimated_bytes);
      if (cur_bytes > 0 && checked::add(cur_bytes, grp_bytes) > opts.max_shard_bytes) {
        shard_groups.emplace_back();
      }
    }
    for (std::size_t k = i; k < j; ++k) shard_groups.back().push_back(k);
    i = j;
  }

  fs::create_directories(out_dir);
  const std::size_t metadata_pad =
      checked::add(checked::mul(plan.size(), std::size_t(512)),
                   checked::add(checked::mul(shard_groups.size(), std::size_t(4096)), std::size_t(65536)));
  const std::size_t reserve_bytes = checked::add(est_total_bytes, metadata_pad);
  admission::Ledger::Grant disk_grant = cuda::reserve_disk(out_dir, reserve_bytes);

  Arena dev_ws = prepare_quant_workspace(plan);
  PinnedUploader uploader("magi2_quantize_stage");
  QuantizeReport report{};
  report.shard_count = shard_groups.size();
  std::map<std::string, std::string> weight_map;

  const std::vector<std::pair<std::string, std::string>> shard_meta = {
      {"format", "pt"},
      {"tela_quant_profile", std::string(quant_profile_name(opts.profile))},
      {"tela_nvfp4_layout", "row_major_low_even"},
  };

  std::vector<std::pair<fs::path, fs::path>> staged_shards;
  staged_shards.reserve(shard_groups.size());
  try {
    for (std::size_t s = 0; s < shard_groups.size(); ++s) {
      const std::string shard_name = format_shard_name(s + 1, shard_groups.size());
      const fs::path final_path = out_dir / parse::path_from_utf8(shard_name);
      const fs::path stage_path = out_dir / parse::path_from_utf8(shard_name + ".stage");

      std::vector<MaterializedTensor> shard_tensors;
      for (std::size_t idx : shard_groups[s]) {
        const PlannedTensor& pt = plan[idx];
        if (pt.prec == TensorPrecision::bf16) {
          MaterializedTensor m = copy_tensor_passthrough(st, pt);
          ++report.bf16_passthrough_tensors;
          shard_tensors.push_back(std::move(m));
        } else if (pt.prec == TensorPrecision::int8_convrot) {
          auto mats = quantize_tensor_int8_convrot(st, pt, dev_ws, uploader, stream);
          ++report.int8_convrot_tensors;
          for (auto& m : mats) shard_tensors.push_back(std::move(m));
        } else {
          auto mats = quantize_tensor_nvfp4(st, pt, opts.search_4over6, dev_ws, uploader, stream);
          ++report.nvfp4_tensors;
          for (auto& m : mats) shard_tensors.push_back(std::move(m));
        }
      }

      std::vector<TensorSpec> specs;
      specs.reserve(shard_tensors.size());
      for (const MaterializedTensor& m : shard_tensors) {
        specs.push_back(m.spec);
        weight_map[m.spec.name] = shard_name;
        report.total_output_bytes = checked::add(report.total_output_bytes, static_cast<std::size_t>(m.spec.bytes));
        ++report.total_tensors;
      }

      ScopeGuard stage_cleanup([&stage_path] {
        std::error_code ec;
        fs::remove(stage_path, ec);
      });
      {
        SafetensorsStreamWriter writer(stage_path, specs, shard_meta);
        for (const MaterializedTensor& m : shard_tensors) {
          writer.write_host(m.bytes.data(), m.bytes.size());
        }
        writer.finish();
      }
      staged_shards.emplace_back(stage_path, final_path);
      stage_cleanup.dismiss();
    }

    for (const auto& [stage_path, final_path] : staged_shards) {
      os::atomic_replace(stage_path, final_path, true);
    }
  } catch (...) {
    std::error_code ec;
    for (const auto& [stage_path, _] : staged_shards) fs::remove(stage_path, ec);
    throw;
  }

  fs::path src_cfg = opts.config_json;
  if (src_cfg.empty()) {
    const fs::path sidecar = st.config_dir() / "config.json";
    std::error_code ec;
    if (fs::is_regular_file(sidecar, ec)) src_cfg = sidecar;
  }
  if (!src_cfg.empty()) {
    write_bytes_atomic(out_dir / "config.json",
                       os::read_file_bounded(src_cfg, std::size_t(32) << 20, "magi2 quantize config.json"));
  }

  nlohmann::json index_json;
  index_json["metadata"] = {
      {"total_size", report.total_output_bytes},
      {"tela_quant_profile", std::string(quant_profile_name(opts.profile))},
      {"tela_nvfp4_layout", "row_major_low_even"},
  };
  nlohmann::json wm = nlohmann::json::object();
  for (const auto& [k, v] : weight_map) wm[k] = v;
  index_json["weight_map"] = std::move(wm);

  report.index_path = out_dir / "model.safetensors.index.json";
  write_bytes_atomic(report.index_path, index_json.dump(2) + "\n");
  validate_index_shards(report.index_path);
  (void)disk_grant;
  return report;
}

MoeHessianCapture::MoeHessianCapture(const Config& cfg, int device) : cfg_(cfg), device_(device) {
  validate(cfg_);
  TELA_CHECK(cfg_.moe_experts > 0, "magi2 hessian: config has no MoE layers");
  estimated_bytes_ = estimate_hessian_bytes(cfg_);
  TELA_CHECK(estimated_bytes_ <= k_max_hessian_bytes,
             "magi2 hessian: estimated bytes (" + std::to_string(estimated_bytes_) + ") exceed 8 GiB cap");

  moe_layers_ = cfg_.moe_last_layer - cfg_.moe_first_layer + 1;
  const std::size_t total_heads = checked::mul(std::size_t(moe_layers_), std::size_t(cfg_.moe_heads));
  const std::size_t total_experts = checked::mul(total_heads, std::size_t(cfg_.moe_experts));
  const std::size_t tri_up = model::hessian::upper_tri_elems(cfg_.moe_d_head());
  const std::size_t tri_dn = model::hessian::upper_tri_elems(cfg_.expert_intermediate);

  gram_up_.resize(total_heads);
  gram_down_.resize(total_heads);
  for (std::size_t i = 0; i < total_heads; ++i) {
    gram_up_[i].upper_tri.assign(tri_up, 0.0f);
    gram_down_[i].upper_tri.assign(tri_dn, 0.0f);
  }
  diag_up_.resize(total_experts);
  diag_down_.resize(total_experts);
  for (std::size_t i = 0; i < total_experts; ++i) {
    diag_up_[i].sum_sq.assign(static_cast<std::size_t>(cfg_.moe_d_head()), 0.0f);
    diag_down_[i].sum_sq.assign(static_cast<std::size_t>(cfg_.expert_intermediate), 0.0f);
  }
  const int max_dim = std::max(cfg_.moe_d_head(), cfg_.expert_intermediate);
  const std::size_t gram_bytes =
      checked::round_up(checked::mul(std::size_t(max_dim), std::size_t(max_dim)) * sizeof(float), k_align);
  const gpu::DeviceGuard dg(device_);
  dev_scratch_.resize(checked::add(gram_bytes, core::k_default_blas_workspace_bytes));
}

std::size_t MoeHessianCapture::head_slot(int layer, int head) const {
  TELA_CHECK(cfg_.is_moe_layer(layer), "magi2 hessian: layer is not an MoE layer");
  TELA_CHECK(head >= 0 && head < cfg_.moe_heads, "magi2 hessian: head out of range");
  return static_cast<std::size_t>(layer - cfg_.moe_first_layer) * static_cast<std::size_t>(cfg_.moe_heads) +
         static_cast<std::size_t>(head);
}

// dead-wiring-ok: calib
std::size_t MoeHessianCapture::expert_slot(int layer, int head, int expert) const {
  TELA_CHECK(expert >= 0 && expert < cfg_.moe_experts, "magi2 hessian: expert out of range");
  return head_slot(layer, head) * static_cast<std::size_t>(cfg_.moe_experts) + static_cast<std::size_t>(expert);
}

// dead-wiring-ok: calib
void MoeHessianCapture::record_head(int layer, int head, bool is_down, const __nv_bfloat16* x_dev, int rows,
                                    cudaStream_t stream) {
  if (rows <= 0) return;
  TELA_CHECK(x_dev != nullptr, "magi2 hessian: null x_dev");
  const std::size_t slot = head_slot(layer, head);
  const int dim = is_down ? cfg_.expert_intermediate : cfg_.moe_d_head();
  const gpu::DeviceGuard dg(device_);

  const std::size_t gram_bytes = checked::round_up(checked::mul(std::size_t(dim), std::size_t(dim)) * sizeof(float), k_align);
  TELA_CHECK(dev_scratch_.capacity() >= checked::add(gram_bytes, core::k_default_blas_workspace_bytes),
             "magi2 hessian: pre-sized scratch too small");

  auto* d_gram = reinterpret_cast<float*>(dev_scratch_.at(0));
  void* d_ws = dev_scratch_.at(gram_bytes);

  linear::DenseGemm g{};
  g.w = x_dev;
  g.x = x_dev;
  g.y = d_gram;
  g.m = dim;
  g.n = dim;
  g.k = rows;
  g.ab_type = CUDA_R_16BF;
  g.cd_type = CUDA_R_32F;
  g.compute = CUBLAS_COMPUTE_32F;
  g.trans_w = false;
  g.trans_x = true;
  g.ldw = dim;
  g.ldx = dim;
  g.ldy = dim;
  g.alpha = 1.0f;
  g.beta = 0.0f;
  g.workspace = d_ws;
  g.workspace_bytes = core::k_default_blas_workspace_bytes;
  linear::dense_gemm(g, stream);

  std::vector<float> h_gram(checked::mul(std::size_t(dim), std::size_t(dim)));
  CUDA_CHECK(cudaMemcpyAsync(h_gram.data(), d_gram, h_gram.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_setup(stream);

  HeadGram& hg = is_down ? gram_down_[slot] : gram_up_[slot];
  std::size_t k = 0;
  for (int r = 0; r < dim; ++r) {
    for (int c = r; c < dim; ++c) {
      const float v = (r == c) ? h_gram[std::size_t(r) * dim + c]
                               : 0.5f * (h_gram[std::size_t(r) * dim + c] + h_gram[std::size_t(c) * dim + r]);
      TELA_CHECK(std::isfinite(v), "magi2 hessian: non-finite Gram entry detected");
      hg.upper_tri[k] += v;
      TELA_CHECK(std::isfinite(hg.upper_tri[k]), "magi2 hessian: Gram accumulation overflowed");
      ++k;
    }
  }
  hg.tokens += static_cast<std::uint64_t>(rows);
}

// dead-wiring-ok: calib
void MoeHessianCapture::record_expert_rms(int layer, int head, int expert, bool is_down, std::span<const float> sum_sq,
                                          std::uint64_t tokens) {
  const std::size_t slot = expert_slot(layer, head, expert);
  ExpertDiag& ed = is_down ? diag_down_[slot] : diag_up_[slot];
  TELA_CHECK(sum_sq.size() == ed.sum_sq.size(), "magi2 hessian: expert sum_sq dimension mismatch");
  for (std::size_t i = 0; i < sum_sq.size(); ++i) {
    TELA_CHECK(std::isfinite(sum_sq[i]) && sum_sq[i] >= 0.0f, "magi2 hessian: invalid expert sum_sq value");
    ed.sum_sq[i] += sum_sq[i];
    TELA_CHECK(std::isfinite(ed.sum_sq[i]), "magi2 hessian: expert sum_sq overflow");
  }
  ed.tokens += tokens;
}

std::uint64_t MoeHessianCapture::head_tokens(int layer, int head, bool is_down) const {
  const std::size_t slot = head_slot(layer, head);
  return (is_down ? gram_down_[slot] : gram_up_[slot]).tokens;
}

// dead-wiring-ok: calib
std::vector<double> MoeHessianCapture::solve_cholesky_f64(int layer, int head, bool is_down, double delta,
                                                          double min_diag_floor) const {
  const std::size_t slot = head_slot(layer, head);
  const int dim = is_down ? cfg_.expert_intermediate : cfg_.moe_d_head();
  const HeadGram& hg = is_down ? gram_down_[slot] : gram_up_[slot];

  std::vector<double> full(checked::mul(std::size_t(dim), std::size_t(dim)), 0.0);
  const double inv_tok = (hg.tokens > 0) ? (1.0 / static_cast<double>(hg.tokens)) : 1.0;
  std::size_t k = 0;
  for (int r = 0; r < dim; ++r) {
    for (int c = r; c < dim; ++c) {
      const double v = static_cast<double>(hg.upper_tri[k++]) * inv_tok;
      full[std::size_t(r) * dim + c] = v;
      full[std::size_t(c) * dim + r] = v;
    }
  }

  TELA_CHECK(damp_and_cholesky_f64(full, dim, delta, min_diag_floor),
             "magi2 hessian: damped Cholesky factorization failed");
  for (double v : full) {
    TELA_CHECK(std::isfinite(v), "magi2 hessian: non-finite Cholesky factor");
  }
  return full;
}

// dead-wiring-ok: calib
std::vector<float> MoeHessianCapture::expert_rms(int layer, int head, int expert, bool is_down) const {
  const std::size_t slot = expert_slot(layer, head, expert);
  const ExpertDiag& ed = is_down ? diag_down_[slot] : diag_up_[slot];
  std::vector<float> out(ed.sum_sq.size(), 0.0f);
  if (ed.tokens == 0) return out;
  const double inv = 1.0 / static_cast<double>(ed.tokens);
  for (std::size_t i = 0; i < ed.sum_sq.size(); ++i) {
    out[i] = static_cast<float>(std::sqrt(static_cast<double>(ed.sum_sq[i]) * inv));
  }
  return out;
}

// dead-wiring-ok: calib
void MoeHessianCapture::save_atomic(const fs::path& out_path) const {
  std::vector<TensorSpec> specs;
  std::vector<const void*> ptrs;
  const std::size_t n_heads = gram_up_.size();
  specs.reserve(n_heads * 2u);
  ptrs.reserve(n_heads * 2u);

  for (int l = cfg_.moe_first_layer; l <= cfg_.moe_last_layer; ++l) {
    for (int h = 0; h < cfg_.moe_heads; ++h) {
      const std::size_t slot = head_slot(l, h);
      const std::string pfx = "block.layers." + std::to_string(l) + ".head." + std::to_string(h);
      specs.push_back(TensorSpec{
          pfx + ".gram_up", "F32", {static_cast<std::int64_t>(gram_up_[slot].upper_tri.size())},
          gram_up_[slot].upper_tri.size() * sizeof(float)});
      ptrs.push_back(gram_up_[slot].upper_tri.data());

      specs.push_back(TensorSpec{
          pfx + ".gram_down", "F32", {static_cast<std::int64_t>(gram_down_[slot].upper_tri.size())},
          gram_down_[slot].upper_tri.size() * sizeof(float)});
      ptrs.push_back(gram_down_[slot].upper_tri.data());
    }
  }

  if (!out_path.parent_path().empty()) fs::create_directories(out_path.parent_path());
  SafetensorsStreamWriter writer(out_path, specs);
  for (std::size_t i = 0; i < specs.size(); ++i) {
    writer.write_host(ptrs[i], static_cast<std::size_t>(specs[i].bytes));
  }
  writer.finish();
}

}  // namespace tela::models::magi2
