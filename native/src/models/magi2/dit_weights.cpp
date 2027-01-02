#include "models/magi2/dit_weights.h"

#include "core/bf16.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/scope_guard.h"
#include "kernels/linear/convrot.h"
#include "models/common/quant_meta.h"
#include "models/common/quantize.h"
#include "models/magi2/kernels/ops.h"
#include "seppia/core/convert.h"
#include "seppia/weights/tile_layout.h"

#include <seppia_shim/dense.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace tela::models::magi2 {
namespace {

namespace fs = std::filesystem;
namespace sw = seppia::weights;

constexpr std::size_t k_align = 256u;

enum class CopyOp : std::uint8_t {
  raw,
  cast_to_f32,
  cast_to_bf16,
  broadcast_f32,
  nvfp4_comfy_codes,
  nvfp4_comfy_scales,
  exl3_moe_strips,
  exl3_broadcast_suh,
};

struct SliceCopy {
  CopyOp op = CopyOp::raw;
  std::size_t dst_offset = 0;
  std::size_t dst_bytes = 0;
  const os::MappedFile* file = nullptr;
  std::size_t file_offset = 0;
  const std::byte* host_src = nullptr;
  std::size_t src_bytes = 0;
  Dtype src_dtype = Dtype::f32;
  int planes = 0;
  int rows = 0;
  int cols = 0;
  int interleave_inter = 0;
  int interleave_row_bytes = 0;
  std::uint8_t exl3_bits = 0;
  float scalar_f32 = 0.0f;
};

struct PiecePlan {
  std::size_t bytes = 0;
  std::vector<SliceCopy> slices;
};

struct VecSlot {
  std::size_t offset = 0;
  std::size_t count = 0;
};

struct DenseSlot {
  bool is_asym_w4a8 = false;
  bool is_sym_int4 = false;
  std::uint8_t asym_bits = 4;
  sw::QuantFormat format = sw::QuantFormat::bf16;
  int rows = 0;
  int cols = 0;
  int group_size = 0;
  int convrot_groupsize = 0;
  std::uint8_t exl3_bits = 0;
  float global_scale = 1.0f;
  std::size_t data_offset = 0;
  std::size_t scale_offset = 0;
  std::size_t zero_offset = 0;
  std::size_t codebook_offset = 0;
  std::size_t s_channel_offset = 0;
  std::size_t s_rel_offset = 0;
  bool has_scales = false;
  bool has_zeros = false;
};

struct MoeMatrixSlot {
  bool is_asym_w4a8 = false;
  bool is_sym_int4 = false;
  std::uint8_t asym_bits = 4;
  sw::QuantFormat format = sw::QuantFormat::bf16;
  int rows = 0;
  int cols = 0;
  int group_size = 0;
  int convrot_groupsize = 0;
  std::uint8_t exl3_bits = 0;
  bool exl3_shared_suh = false;
  std::size_t data_offset = 0;
  std::size_t scale_offset = 0;
  std::size_t factor_offset = 0;
  std::size_t svh_offset = 0;
  std::size_t codebook_offset = 0;
  std::size_t s_channel_offset = 0;
  std::size_t s_rel_offset = 0;
  bool has_scales = false;
  bool has_factor = false;
  bool has_svh = false;
};

struct AdapterLayout {
  VecSlot video_w;
  VecSlot video_b;
  VecSlot audio_w;
  VecSlot audio_b;
  VecSlot text_w;
  VecSlot text_b;
  VecSlot final_video_w;
  VecSlot final_audio_w;
};

struct LayerLayout {
  VecSlot attn_pre_norm;
  VecSlot attn_linear_g;
  VecSlot attn_q_norm;
  VecSlot attn_k_norm;
  VecSlot attn_sinks;
  VecSlot mhc_attn_proj;
  VecSlot mhc_attn_bias;
  VecSlot mhc_mlp_proj;
  VecSlot mhc_mlp_bias;
  DenseSlot linear_qkv;
  DenseSlot linear_proj;

  VecSlot mlp_pre_norm;
  DenseSlot gate_up_proj;
  DenseSlot down_proj;

  DenseSlot split_linear;
  DenseSlot merge_linear;
  PieceSpan merge_linear_span{};
  DenseSlot shared_gate_up_proj;
  DenseSlot shared_down_proj;
  DenseSlot modality_gate_up_proj;
  DenseSlot modality_down_proj;
  VecSlot router_weight;
  VecSlot router_expert_bias;

  std::vector<MoeMatrixSlot> moe_w13;
  std::vector<MoeMatrixSlot> moe_w2;
};

std::size_t bump_align(std::size_t& cursor, std::size_t bytes) {
  const std::size_t off = checked::round_up(cursor, k_align);
  cursor = checked::add(off, bytes);
  return off;
}

std::uint64_t fnv1a_mix(std::uint64_t h, std::uint64_t v) noexcept {
  h ^= v;
  return h * 1099511628211ull;
}

std::uint64_t fnv1a_str(std::uint64_t h, std::string_view s) noexcept {
  for (unsigned char c : s) h = fnv1a_mix(h, c);
  return fnv1a_mix(h, 0xffu);
}

ByteSource slice_byte_source(const SliceCopy& sc, std::size_t n) {
  if (sc.file) return ByteSource{nullptr, n, sc.file, sc.file_offset};
  TELA_CHECK(sc.host_src != nullptr, "magi2 weights: null host source in SliceCopy");
  return ByteSource{sc.host_src, n, nullptr, 0u};
}

void read_slice_bytes(const SliceCopy& sc, void* dst, std::size_t n, PinnedUploader* io = nullptr) {
  if (n == 0) return;
  if (sc.file) {
    if (io != nullptr && n >= PinnedUploader::k_min_chunk_bytes) {
      io->read_host(dst, ByteSource{nullptr, n, sc.file, sc.file_offset}, true);
    } else {
      sc.file->read_cached(sc.file_offset, dst, n);
    }
  } else {
    TELA_CHECK(sc.host_src != nullptr, "magi2 weights: null host source in SliceCopy");
    std::memcpy(dst, sc.host_src, n);
  }
}

void unswizzle_nvfp4_scales_128x4(const std::uint8_t* src, std::uint8_t* dst, int rows, int scale_cols) {
  const int r_tiles = rows / 128;
  const int c_tiles = scale_cols / 4;
  for (int rt = 0; rt < r_tiles; ++rt) {
    for (int ct = 0; ct < c_tiles; ++ct) {
      for (int r32 = 0; r32 < 32; ++r32) {
        for (int r4 = 0; r4 < 4; ++r4) {
          const int row = rt * 128 + r4 * 32 + r32;
          const std::size_t s_off =
              ((((std::size_t(rt) * static_cast<std::size_t>(c_tiles) + static_cast<std::size_t>(ct)) * 32u +
                 static_cast<std::size_t>(r32)) *
                    4u +
                static_cast<std::size_t>(r4)) *
               4u);
          const std::size_t d_off =
              static_cast<std::size_t>(row) * static_cast<std::size_t>(scale_cols) + static_cast<std::size_t>(ct) * 4u;
          std::memcpy(dst + d_off, src + s_off, 4u);
        }
      }
    }
  }
}

void interleave_gate_up_rows_u8_inplace(std::uint8_t* data, std::size_t total_bytes, int inter,
                                        std::size_t row_bytes) {
  const std::size_t rows_per_plane = checked::mul(std::size_t(inter), std::size_t(2));
  const std::size_t plane_bytes = checked::mul(rows_per_plane, row_bytes);
  TELA_CHECK(plane_bytes > 0 && (total_bytes % plane_bytes) == 0, "magi2 weights: NVFP4 gate_up plane mismatch");
  const std::size_t planes = total_bytes / plane_bytes;
  std::vector<std::uint8_t> tmp(plane_bytes);
  for (std::size_t p = 0; p < planes; ++p) {
    std::uint8_t* plane = data + p * plane_bytes;
    for (int i = 0; i < inter; ++i) {
      std::memcpy(tmp.data() + static_cast<std::size_t>(2 * i) * row_bytes,
                  plane + static_cast<std::size_t>(i) * row_bytes, row_bytes);
      std::memcpy(tmp.data() + static_cast<std::size_t>(2 * i + 1) * row_bytes,
                  plane + static_cast<std::size_t>(inter + i) * row_bytes, row_bytes);
    }
    std::memcpy(plane, tmp.data(), plane_bytes);
  }
}

void repack_exl3_moe_strips_host(const std::byte* src, std::byte* dst, int experts, int rows, int cols, int bits) {
  TELA_CHECK(experts > 0 && rows > 0 && cols > 0 && (rows % 128) == 0 && (cols % 128) == 0 &&
                 bits >= 2 && bits <= 4,
             "magi2 weights: invalid EXL3 MoE strip repack shape");
  const std::size_t kt = static_cast<std::size_t>(cols >> 4);
  const std::size_t nb = static_cast<std::size_t>(rows >> 7);
  const std::size_t step_bytes = static_cast<std::size_t>(bits) * 256u;
  const std::size_t mat_bytes = checked::mul(checked::mul(kt, nb), step_bytes);
  for (int e = 0; e < experts; ++e) {
    const std::byte* es = src + static_cast<std::size_t>(e) * mat_bytes;
    std::byte* ed = dst + static_cast<std::size_t>(e) * mat_bytes;
    for (std::size_t k = 0; k < kt; ++k) {
      for (std::size_t b = 0; b < nb; ++b) {
        std::memcpy(ed + (b * kt + k) * step_bytes, es + (k * nb + b) * step_bytes, step_bytes);
      }
    }
  }
}

void validate_exl3_mcg(const Safetensors& st, std::string_view stem) {
  const std::string base(stem);
  TELA_CHECK(!st.has(base + ".mul1"),
             "magi2 weights: EXL3 mul1 codebook unsupported for " + base + " (seppia requires mcg)");
  bool has_mcg_tensor = false;
  if (st.has(base + ".mcg")) {
    const TensorView& tv = st.at(base + ".mcg");
    const bool is_scalar = tv.shape.empty() || (tv.shape.size() == 1 && tv.shape[0] == 1);
    TELA_CHECK(is_scalar && (tv.dtype == Dtype::i32 || tv.dtype == Dtype::i64),
               "magi2 weights: " + base + ".mcg must be scalar I32/I64");
    const ByteSource bs = st.slice(tv);
    auto read_exact = [&](void* dst, std::size_t n) {
      TELA_CHECK(bs.bytes == n, "magi2 weights: " + base + ".mcg byte size mismatch");
      if (bs.file) {
        bs.file->read_cached(bs.offset_bytes, dst, n);
      } else {
        TELA_CHECK(bs.ptr() != nullptr, "magi2 weights: " + base + ".mcg null host buffer");
        std::memcpy(dst, bs.ptr(), n);
      }
    };
    if (tv.dtype == Dtype::i32) {
      std::int32_t v = 0;
      read_exact(&v, sizeof(v));
      TELA_CHECK(static_cast<std::uint32_t>(v) == sw::k_exl3_mcg_mult,
                 "magi2 weights: " + base + ".mcg multiplier mismatch (expected 0xCBAC1FED)");
    } else {
      std::int64_t v = 0;
      read_exact(&v, sizeof(v));
      const bool ok = (v == static_cast<std::int64_t>(sw::k_exl3_mcg_mult)) ||
                      (v == static_cast<std::int64_t>(static_cast<std::int32_t>(sw::k_exl3_mcg_mult)));
      TELA_CHECK(ok, "magi2 weights: " + base + ".mcg multiplier mismatch (expected 0xCBAC1FED)");
    }
    has_mcg_tensor = true;
  }
  bool has_mcg_meta = false;
  if (const auto it = st.metadata().find("tela_exl3_codebook"); it != st.metadata().end()) {
    const std::string norm = parse::ascii_lower(parse::trim(it->second));
    const auto cb = sw::parse_exl3_codebook(norm);
    TELA_CHECK(cb.has_value() && *cb == sw::Exl3Codebook::mcg,
               "magi2 weights: unsupported EXL3 codebook '" + it->second + "' (seppia requires 'mcg')");
    has_mcg_meta = true;
  }
  TELA_CHECK(has_mcg_tensor || has_mcg_meta,
             "magi2 weights: EXL3 module " + base +
                 " missing MCG codebook marker (<stem>.mcg=0xCBAC1FED or tela_exl3_codebook='mcg'); "
                 "3INST checkpoints are unsupported by seppia");
}

void execute_slice_copy(const SliceCopy& sc, std::byte* piece_dst, PinnedUploader* io = nullptr,
                        std::vector<std::byte>* scratch = nullptr) {
  std::vector<std::byte> local_scratch;
  auto acquire_tmp = [&](std::size_t bytes) -> std::byte* {
    std::vector<std::byte>& buf = scratch ? *scratch : local_scratch;
    if (buf.size() < bytes) buf.resize(bytes);
    return buf.data();
  };
  std::byte* dst = piece_dst + sc.dst_offset;
  switch (sc.op) {
    case CopyOp::raw:
      read_slice_bytes(sc, dst, sc.dst_bytes, io);
      break;

    case CopyOp::broadcast_f32: {
      auto* out = reinterpret_cast<float*>(dst);
      const std::size_t count = sc.dst_bytes / sizeof(float);
      std::fill(out, out + count, sc.scalar_f32);
      break;
    }

    case CopyOp::cast_to_f32: {
      std::byte* tmp = acquire_tmp(sc.src_bytes);
      read_slice_bytes(sc, tmp, sc.src_bytes, io);
      auto* out = reinterpret_cast<float*>(dst);
      const std::size_t n = sc.dst_bytes / sizeof(float);
      if (sc.src_dtype == Dtype::bf16) {
        const auto* src16 = reinterpret_cast<const std::uint16_t*>(tmp);
        for (std::size_t i = 0; i < n; ++i) out[i] = bf16::to_f32(src16[i]);
      } else if (sc.src_dtype == Dtype::f16) {
        const auto* src16 = reinterpret_cast<const std::uint16_t*>(tmp);
        for (std::size_t i = 0; i < n; ++i) out[i] = seppia::f16_to_f32(src16[i]);
      } else if (sc.src_dtype == Dtype::f32) {
        std::memcpy(out, tmp, sc.dst_bytes);
      } else {
        throw std::runtime_error("magi2 weights: unsupported cast_to_f32 source dtype");
      }
      return;
    }

    case CopyOp::cast_to_bf16: {
      std::byte* tmp = acquire_tmp(sc.src_bytes);
      read_slice_bytes(sc, tmp, sc.src_bytes, io);
      auto* out = reinterpret_cast<std::uint16_t*>(dst);
      const std::size_t n = sc.dst_bytes / sizeof(std::uint16_t);
      if (sc.src_dtype == Dtype::f32) {
        const auto* src32 = reinterpret_cast<const float*>(tmp);
        for (std::size_t i = 0; i < n; ++i) out[i] = bf16::from_f32(src32[i]);
      } else if (sc.src_dtype == Dtype::f16) {
        const auto* src16 = reinterpret_cast<const std::uint16_t*>(tmp);
        for (std::size_t i = 0; i < n; ++i) out[i] = bf16::from_f32(seppia::f16_to_f32(src16[i]));
      } else if (sc.src_dtype == Dtype::bf16) {
        std::memcpy(out, tmp, sc.dst_bytes);
      } else {
        throw std::runtime_error("magi2 weights: unsupported cast_to_bf16 source dtype");
      }
      return;
    }

    case CopyOp::nvfp4_comfy_codes: {
      read_slice_bytes(sc, dst, sc.dst_bytes, io);
      auto* bytes = reinterpret_cast<std::uint8_t*>(dst);
      for (std::size_t i = 0; i < sc.dst_bytes; ++i) {
        const std::uint8_t b = bytes[i];
        bytes[i] = static_cast<std::uint8_t>((b >> 4) | (b << 4));
      }
      break;
    }

    case CopyOp::nvfp4_comfy_scales: {
      auto* tmp = reinterpret_cast<std::uint8_t*>(acquire_tmp(sc.src_bytes));
      read_slice_bytes(sc, tmp, sc.src_bytes, io);
      auto* out = reinterpret_cast<std::uint8_t*>(dst);
      const int scale_cols = sc.cols / 16;
      const std::size_t plane_bytes = static_cast<std::size_t>(sc.rows) * static_cast<std::size_t>(scale_cols);
      TELA_CHECK(plane_bytes > 0 && (sc.dst_bytes % plane_bytes) == 0, "magi2 weights: NVFP4 scale plane mismatch");
      const std::size_t planes = sc.dst_bytes / plane_bytes;
      for (std::size_t p = 0; p < planes; ++p) {
        unswizzle_nvfp4_scales_128x4(tmp + p * plane_bytes, out + p * plane_bytes, sc.rows, scale_cols);
      }
      break;
    }

    case CopyOp::exl3_moe_strips: {
      std::byte* tmp = acquire_tmp(sc.src_bytes);
      read_slice_bytes(sc, tmp, sc.src_bytes, io);
      repack_exl3_moe_strips_host(tmp, dst, sc.planes, sc.rows, sc.cols, sc.exl3_bits);
      break;
    }

    case CopyOp::exl3_broadcast_suh: {
      std::byte* tmp = acquire_tmp(sc.src_bytes);
      read_slice_bytes(sc, tmp, sc.src_bytes, io);
      const std::size_t row_bytes = checked::mul(static_cast<std::size_t>(sc.cols), sizeof(std::uint16_t));
      TELA_CHECK(row_bytes == sc.src_bytes &&
                     checked::mul(static_cast<std::size_t>(sc.planes), row_bytes) == sc.dst_bytes,
                 "magi2 weights: EXL3 broadcast suh size mismatch");
      for (int e = 0; e < sc.planes; ++e) {
        std::memcpy(dst + static_cast<std::size_t>(e) * row_bytes, tmp, row_bytes);
      }
      break;
    }
  }
  if (sc.interleave_inter > 0) {
    interleave_gate_up_rows_u8_inplace(reinterpret_cast<std::uint8_t*>(dst), sc.dst_bytes, sc.interleave_inter,
                                       static_cast<std::size_t>(sc.interleave_row_bytes));
  }
}

bool is_native_row_major_nvfp4(const Safetensors& st) noexcept {
  const auto it = st.metadata().find("tela_nvfp4_layout");
  return it != st.metadata().end() && it->second == "row_major_low_even";
}

SliceCopy make_st_slice(const Safetensors& st, const TensorView& tv, std::size_t sub_offset, std::size_t sub_bytes,
                        CopyOp op, std::size_t dst_offset, std::size_t dst_bytes) {
  const ByteSource bs = st.slice(tv);
  TELA_CHECK(checked::add(sub_offset, sub_bytes) <= bs.bytes, "magi2 weights: tensor sub-slice out of bounds");
  SliceCopy sc{};
  sc.op = op;
  sc.dst_offset = dst_offset;
  sc.dst_bytes = dst_bytes;
  sc.file = bs.file;
  sc.file_offset = bs.file ? checked::add(bs.offset_bytes, sub_offset) : 0;
  sc.host_src = bs.file ? nullptr : (bs.ptr() + sub_offset);
  sc.src_bytes = sub_bytes;
  sc.src_dtype = tv.dtype;
  return sc;
}

VecSlot add_f32_vec_st(const Safetensors& st, std::string_view key, std::size_t expected_elems, PiecePlan& piece) {
  const TensorView& tv = st.at(key);
  TELA_CHECK(is_float_dtype(tv.dtype), "magi2 weights: expected float dtype for " + std::string(key));
  std::size_t elems = 1;
  for (std::int64_t d : tv.shape) elems = checked::mul(elems, static_cast<std::size_t>(d));
  TELA_CHECK(elems == expected_elems, "magi2 weights: element count mismatch for " + std::string(key));
  const std::size_t dst_bytes = checked::mul(expected_elems, sizeof(float));
  const std::size_t off = bump_align(piece.bytes, dst_bytes);
  const CopyOp op = (tv.dtype == Dtype::f32) ? CopyOp::raw : CopyOp::cast_to_f32;
  piece.slices.push_back(make_st_slice(st, tv, 0, tv.bytes, op, off, dst_bytes));
  return VecSlot{off, expected_elems};
}

std::uint8_t resolve_asym_bits(const std::optional<quant::ComfyQuantSpec>& spec, const TensorView& cb) noexcept {
  if (spec && spec->format == "w3a8_int8") return 3u;
  if (spec && spec->format == "asym_w4a8_int8") return 4u;
  return (cb.shape.size() == 1 && cb.shape[0] == linear::asym_w4a8::k_w3_codebook_size) ? 3u : 4u;
}

DenseSlot add_dense_st(const Safetensors& st, std::string_view stem, int rows, int cols, PiecePlan& piece) {
  const std::string base(stem);
  const std::string trellis_key = base + ".trellis";
  DenseSlot slot{};
  slot.rows = rows;
  slot.cols = cols;

  if (st.has(trellis_key)) {
    const int bits = checkpoint::validate_exl3_module(st, stem);
    validate_exl3_mcg(st, stem);
    const TensorView& tr = st.at(trellis_key);
    const TensorView& suh = st.at(base + ".suh");
    const TensorView& svh = st.at(base + ".svh");
    TELA_CHECK(tr.shape.size() == 3 && tr.shape[0] * 16 == cols && tr.shape[1] * 16 == rows,
               "magi2 weights: EXL3 dense shape mismatch for " + trellis_key);
    slot.format = sw::QuantFormat::exl3;
    slot.exl3_bits = static_cast<std::uint8_t>(bits);
    slot.data_offset = bump_align(piece.bytes, tr.bytes);
    piece.slices.push_back(make_st_slice(st, tr, 0, tr.bytes, CopyOp::raw, slot.data_offset, tr.bytes));
    slot.scale_offset = bump_align(piece.bytes, suh.bytes);
    slot.has_scales = true;
    piece.slices.push_back(make_st_slice(st, suh, 0, suh.bytes, CopyOp::raw, slot.scale_offset, suh.bytes));
    slot.zero_offset = bump_align(piece.bytes, svh.bytes);
    slot.has_zeros = true;
    piece.slices.push_back(make_st_slice(st, svh, 0, svh.bytes, CopyOp::raw, slot.zero_offset, svh.bytes));
    return slot;
  }

  const std::string wkey = st.has(base + ".weight") ? (base + ".weight") : base;
  const TensorView& w = st.at(wkey);
  TELA_CHECK(w.shape.size() == 2, "magi2 weights: expected 2D weight for " + wkey);

  if (is_float_dtype(w.dtype)) {
    TELA_CHECK(w.shape[0] == rows && w.shape[1] == cols, "magi2 weights: BF16 shape mismatch for " + wkey);
    slot.format = sw::QuantFormat::bf16;
    const std::size_t dst_bytes = checked::mul(checked::mul(std::size_t(rows), std::size_t(cols)), sizeof(std::uint16_t));
    slot.data_offset = bump_align(piece.bytes, dst_bytes);
    const CopyOp op = (w.dtype == Dtype::bf16) ? CopyOp::raw : CopyOp::cast_to_bf16;
    piece.slices.push_back(make_st_slice(st, w, 0, w.bytes, op, slot.data_offset, dst_bytes));
    return slot;
  }

  const auto spec = quant::parse_comfy_quant(st, stem);
  const bool is_w3_spec = (spec && spec->format == "w3a8_int8");
  const bool is_w4_spec = (spec && spec->format == "asym_w4a8_int8");
  const bool is_asym = st.has(base + ".weight_codebook") || is_w4_spec || is_w3_spec;
  const bool is_convrot_w4a4 = (spec && spec->format == "convrot_w4a4");

  if (is_convrot_w4a4) {
    TELA_CHECK(w.dtype == Dtype::i8 || w.dtype == Dtype::u8,
               "magi2 weights: convrot_w4a4 expected I8/U8 codes for " + wkey);
    TELA_CHECK(w.shape[0] == rows && w.shape[1] * 2 == cols && (cols % linear::convrot::k_group_size) == 0,
               "magi2 weights: convrot_w4a4 shape mismatch for " + wkey);
    TELA_CHECK(spec->convrot.value_or(true) && spec->convrot_groupsize == linear::convrot::k_group_size,
               "magi2 weights: convrot_w4a4 requires convrot=true and convrot_groupsize=256 for " + base);
    const TensorView& sc = st.at(base + ".weight_scale");
    std::size_t sc_elems = 1;
    for (std::int64_t d : sc.shape) sc_elems = checked::mul(sc_elems, static_cast<std::size_t>(d));
    TELA_CHECK(is_float_dtype(sc.dtype) && sc_elems == std::size_t(rows),
               "magi2 weights: convrot_w4a4 weight_scale mismatch for " + base);
    slot.is_asym_w4a8 = true;
    slot.is_sym_int4 = true;
    slot.convrot_groupsize = linear::convrot::k_group_size;
    slot.data_offset = bump_align(piece.bytes, w.bytes);
    piece.slices.push_back(make_st_slice(st, w, 0, w.bytes, CopyOp::raw, slot.data_offset, w.bytes));
    const std::size_t sc_bytes = checked::mul(std::size_t(rows), sizeof(float));
    slot.s_channel_offset = bump_align(piece.bytes, sc_bytes);
    piece.slices.push_back(
        make_st_slice(st, sc, 0, sc.bytes, sc.dtype == Dtype::f32 ? CopyOp::raw : CopyOp::cast_to_f32,
                      slot.s_channel_offset, sc_bytes));
    return slot;
  }

  if (is_asym) {
    TELA_CHECK(w.dtype == Dtype::i8 || w.dtype == Dtype::u8,
               "magi2 weights: asym expected I8/U8 codes for " + wkey);
    if (is_w4_spec || is_w3_spec) {
      TELA_CHECK(spec->convrot.value_or(true) && spec->convrot_groupsize == linear::convrot::k_group_size,
                 "magi2 weights: " + spec->format + " requires convrot=true and convrot_groupsize=256 for " + base);
    }
    const int gs = (spec && spec->group_size > 0) ? spec->group_size : linear::asym_w4a8::k_default_group_size;
    const int cg = (spec && spec->convrot.value_or(spec->convrot_groupsize > 0)) ? spec->convrot_groupsize : 0;
    const TensorView& cb = st.at(base + ".weight_codebook");
    const TensorView& sch = st.at(base + ".weight_s_channel");
    const TensorView& srel = st.at(base + ".weight_s_rel");
    const std::uint8_t bits = resolve_asym_bits(spec, cb);
    const int expected_cb = linear::asym_w4a8::codebook_size_for_bits(bits);
    TELA_CHECK(linear::asym_w4a8::valid_bits_cols(bits, cols),
               "magi2 weights: asym invalid cols/bits alignment for " + wkey);
    TELA_CHECK(w.shape[0] == rows &&
                   w.shape[1] == static_cast<std::int64_t>(linear::asym_w4a8::packed_row_bytes(cols, bits)),
               "magi2 weights: asym shape mismatch for " + wkey);
    TELA_CHECK(cb.shape.size() == 1 && cb.shape[0] == expected_cb,
               "magi2 weights: asym codebook size mismatch for " + base);
    TELA_CHECK(srel.dtype == Dtype::f8_e4m3 && srel.shape.size() == 2 && srel.shape[0] == rows &&
                   srel.shape[1] == cols / gs,
               "magi2 weights: asym s_rel shape mismatch for " + base);
    slot.is_asym_w4a8 = true;
    slot.asym_bits = bits;
    slot.group_size = gs;
    slot.convrot_groupsize = cg;
    slot.data_offset = bump_align(piece.bytes, w.bytes);
    piece.slices.push_back(make_st_slice(st, w, 0, w.bytes, CopyOp::raw, slot.data_offset, w.bytes));
    const std::size_t cb_bytes = static_cast<std::size_t>(expected_cb) * sizeof(float);
    slot.codebook_offset = bump_align(piece.bytes, cb_bytes);
    piece.slices.push_back(
        make_st_slice(st, cb, 0, cb.bytes, cb.dtype == Dtype::f32 ? CopyOp::raw : CopyOp::cast_to_f32,
                      slot.codebook_offset, cb_bytes));
    const std::size_t sch_bytes = checked::mul(std::size_t(rows), sizeof(float));
    slot.s_channel_offset = bump_align(piece.bytes, sch_bytes);
    piece.slices.push_back(
        make_st_slice(st, sch, 0, sch.bytes, sch.dtype == Dtype::f32 ? CopyOp::raw : CopyOp::cast_to_f32,
                      slot.s_channel_offset, sch_bytes));
    slot.s_rel_offset = bump_align(piece.bytes, srel.bytes);
    piece.slices.push_back(make_st_slice(st, srel, 0, srel.bytes, CopyOp::raw, slot.s_rel_offset, srel.bytes));
    return slot;
  }

  if (w.dtype == Dtype::i8) {

    TELA_CHECK(w.shape[0] == rows && w.shape[1] == cols, "magi2 weights: INT8 shape mismatch for " + wkey);
    slot.format = sw::QuantFormat::int8;
    if (spec && spec->convrot.value_or(spec->convrot_groupsize > 0)) {
      TELA_CHECK(spec->convrot_groupsize == linear::convrot::k_group_size && (cols % linear::convrot::k_group_size) == 0,
                 "magi2 weights: INT8 ConvRot requires convrot_groupsize=256 dividing cols for " + base);
      slot.convrot_groupsize = spec->convrot_groupsize;
    }
    slot.data_offset = bump_align(piece.bytes, w.bytes);
    piece.slices.push_back(make_st_slice(st, w, 0, w.bytes, CopyOp::raw, slot.data_offset, w.bytes));

    const TensorView& sc = st.at(base + ".weight_scale");
    std::size_t sc_elems = 1;
    for (std::int64_t d : sc.shape) sc_elems = checked::mul(sc_elems, static_cast<std::size_t>(d));
    const std::size_t sc_bytes = checked::mul(std::size_t(rows), sizeof(float));
    slot.scale_offset = bump_align(piece.bytes, sc_bytes);
    slot.has_scales = true;
    if (sc_elems == 1u) {
      SliceCopy bc{};
      bc.op = CopyOp::broadcast_f32;
      bc.dst_offset = slot.scale_offset;
      bc.dst_bytes = sc_bytes;
      bc.scalar_f32 = static_cast<float>(read_scalar_f64(st, base + ".weight_scale"));
      piece.slices.push_back(bc);
    } else {
      TELA_CHECK(sc_elems == std::size_t(rows), "magi2 weights: INT8 scale length mismatch for " + base);
      piece.slices.push_back(
          make_st_slice(st, sc, 0, sc.bytes, sc.dtype == Dtype::f32 ? CopyOp::raw : CopyOp::cast_to_f32,
                        slot.scale_offset, sc_bytes));
    }
    return slot;
  }

  if (w.dtype == Dtype::u8) {
    TELA_CHECK(w.shape[0] == rows && w.shape[1] * 2 == cols && (cols % 16) == 0,
               "magi2 weights: NVFP4 shape mismatch for " + wkey);
    const TensorView& sc = st.at(base + ".weight_scale");
    const std::string sc2_key = base + ".weight_scale_2";
    const bool native_layout = is_native_row_major_nvfp4(st);
    const bool comfy_tiled = !native_layout && (rows % 128) == 0 && ((cols / 16) % 4) == 0;
    slot.format = sw::QuantFormat::nvfp4;
    slot.global_scale = st.has(sc2_key) ? static_cast<float>(read_scalar_f64(st, sc2_key)) : 1.0f;
    slot.data_offset = bump_align(piece.bytes, w.bytes);
    piece.slices.push_back(make_st_slice(st, w, 0, w.bytes,
                                         native_layout ? CopyOp::raw : CopyOp::nvfp4_comfy_codes, slot.data_offset,
                                         w.bytes));
    const std::size_t sc_bytes = checked::mul(std::size_t(rows), std::size_t(cols / 16));
    TELA_CHECK(sc.bytes == sc_bytes, "magi2 weights: NVFP4 scale byte mismatch for " + base);
    slot.scale_offset = bump_align(piece.bytes, sc_bytes);
    slot.has_scales = true;
    SliceCopy sc_copy =
        make_st_slice(st, sc, 0, sc.bytes, comfy_tiled ? CopyOp::nvfp4_comfy_scales : CopyOp::raw, slot.scale_offset,
                      sc_bytes);
    sc_copy.rows = rows;
    sc_copy.cols = cols;
    piece.slices.push_back(sc_copy);
    return slot;
  }

  if (w.dtype == Dtype::f8_e4m3) {
    TELA_CHECK(w.shape[0] == rows && w.shape[1] == cols, "magi2 weights: FP8 shape mismatch for " + wkey);
    slot.format = sw::QuantFormat::fp8_e4m3;
    slot.data_offset = bump_align(piece.bytes, w.bytes);
    piece.slices.push_back(make_st_slice(st, w, 0, w.bytes, CopyOp::raw, slot.data_offset, w.bytes));
    const std::string sc_key = st.has(base + ".weight_scale") ? (base + ".weight_scale") : (base + ".weight_scale_inv");
    const std::size_t sc_bytes = checked::mul(std::size_t(rows), sizeof(float));
    slot.scale_offset = bump_align(piece.bytes, sc_bytes);
    slot.has_scales = true;
    if (st.has(sc_key)) {
      const TensorView& sc = st.at(sc_key);
      std::size_t sc_elems = 1;
      for (std::int64_t d : sc.shape) sc_elems = checked::mul(sc_elems, static_cast<std::size_t>(d));
      if (sc_elems == 1u) {
        SliceCopy bc{};
        bc.op = CopyOp::broadcast_f32;
        bc.dst_offset = slot.scale_offset;
        bc.dst_bytes = sc_bytes;
        bc.scalar_f32 = static_cast<float>(read_scalar_f64(st, sc_key));
        piece.slices.push_back(bc);
      } else {
        TELA_CHECK(sc_elems == std::size_t(rows), "magi2 weights: FP8 scale mismatch for " + sc_key);
        piece.slices.push_back(
            make_st_slice(st, sc, 0, sc.bytes, sc.dtype == Dtype::f32 ? CopyOp::raw : CopyOp::cast_to_f32,
                          slot.scale_offset, sc_bytes));
      }
    } else {
      SliceCopy bc{};
      bc.op = CopyOp::broadcast_f32;
      bc.dst_offset = slot.scale_offset;
      bc.dst_bytes = sc_bytes;
      bc.scalar_f32 = 1.0f;
      piece.slices.push_back(bc);
    }
    return slot;
  }

  throw std::runtime_error("magi2 weights: unsupported dtype " + std::string(dtype_name(w.dtype)) + " for " + wkey);
}

MoeMatrixSlot add_moe_head_matrix_st(const Safetensors& st, std::string_view stem, int head_idx, int total_heads,
                                     int experts_per_head, int rows, int cols, bool is_gate_up, PiecePlan& piece) {
  const std::string base(stem);
  const int total_experts = total_heads * experts_per_head;
  const std::string trellis_key = base + ".trellis";
  MoeMatrixSlot slot{};
  slot.rows = rows;
  slot.cols = cols;

  if (st.has(trellis_key)) {
    const int bits = checkpoint::validate_exl3_module(st, stem);
    validate_exl3_mcg(st, stem);
    const TensorView& tr = st.at(trellis_key);
    const TensorView& suh = st.at(base + ".suh");
    const TensorView& svh = st.at(base + ".svh");
    TELA_CHECK(tr.shape.size() == 4 && tr.shape[0] == total_experts && tr.shape[1] * 16 == cols &&
                   tr.shape[2] * 16 == rows && (rows % 128) == 0 && (cols % 128) == 0,
               "magi2 weights: EXL3 MoE trellis shape mismatch for " + trellis_key);
    const std::size_t tr_head_bytes = tr.bytes / static_cast<std::size_t>(total_heads);
    const std::size_t tr_head_off = static_cast<std::size_t>(head_idx) * tr_head_bytes;
    slot.format = sw::QuantFormat::exl3;
    slot.exl3_bits = static_cast<std::uint8_t>(bits);
    slot.data_offset = bump_align(piece.bytes, tr_head_bytes);
    SliceCopy tr_sc =
        make_st_slice(st, tr, tr_head_off, tr_head_bytes, CopyOp::exl3_moe_strips, slot.data_offset, tr_head_bytes);
    tr_sc.planes = experts_per_head;
    tr_sc.rows = rows;
    tr_sc.cols = cols;
    tr_sc.exl3_bits = static_cast<std::uint8_t>(bits);
    piece.slices.push_back(tr_sc);

    slot.has_scales = true;
    if (is_gate_up) {
      if (suh.shape.size() == 1) {
        slot.exl3_shared_suh = true;
        slot.scale_offset = bump_align(piece.bytes, suh.bytes);
        piece.slices.push_back(make_st_slice(st, suh, 0, suh.bytes, CopyOp::raw, slot.scale_offset, suh.bytes));
      } else {
        const std::size_t suh_head_bytes = suh.bytes / static_cast<std::size_t>(total_heads);
        const std::size_t suh_head_off = static_cast<std::size_t>(head_idx) * suh_head_bytes;
        slot.scale_offset = bump_align(piece.bytes, suh_head_bytes);
        piece.slices.push_back(
            make_st_slice(st, suh, suh_head_off, suh_head_bytes, CopyOp::raw, slot.scale_offset, suh_head_bytes));
      }
    } else if (suh.shape.size() == 1) {
      const std::size_t suh_dst_bytes = checked::mul(suh.bytes, static_cast<std::size_t>(experts_per_head));
      slot.scale_offset = bump_align(piece.bytes, suh_dst_bytes);
      SliceCopy suh_sc =
          make_st_slice(st, suh, 0, suh.bytes, CopyOp::exl3_broadcast_suh, slot.scale_offset, suh_dst_bytes);
      suh_sc.planes = experts_per_head;
      suh_sc.cols = cols;
      piece.slices.push_back(suh_sc);
    } else {
      const std::size_t suh_head_bytes = suh.bytes / static_cast<std::size_t>(total_heads);
      const std::size_t suh_head_off = static_cast<std::size_t>(head_idx) * suh_head_bytes;
      slot.scale_offset = bump_align(piece.bytes, suh_head_bytes);
      piece.slices.push_back(
          make_st_slice(st, suh, suh_head_off, suh_head_bytes, CopyOp::raw, slot.scale_offset, suh_head_bytes));
    }

    const std::size_t svh_head_bytes = svh.bytes / static_cast<std::size_t>(total_heads);
    const std::size_t svh_head_off = static_cast<std::size_t>(head_idx) * svh_head_bytes;
    slot.has_svh = true;
    slot.svh_offset = bump_align(piece.bytes, svh_head_bytes);
    piece.slices.push_back(
        make_st_slice(st, svh, svh_head_off, svh_head_bytes, CopyOp::raw, slot.svh_offset, svh_head_bytes));
    return slot;
  }

  if (const auto rba = probe_partitioned_nvfp4_moe(st, stem, total_heads, experts_per_head, rows, cols)) {
    const int part = head_idx / rba->heads_per_part;
    const int sub = head_idx % rba->heads_per_part;
    const std::string pp = base + ".part_" + std::to_string(part);
    const TensorView& qw = st.at(pp + ".qweight");
    const TensorView& sc = st.at(pp + ".scales_swizzled");
    const auto hpp = static_cast<std::size_t>(rba->heads_per_part);
    TELA_CHECK((qw.bytes % hpp) == 0 && (sc.bytes % hpp) == 0,
               "magi2 weights: RBA NVFP4 part bytes not divisible by heads_per_part for " + pp);
    const std::size_t qw_head_bytes = qw.bytes / hpp;
    const std::size_t qw_head_off = static_cast<std::size_t>(sub) * qw_head_bytes;
    const std::size_t sc_head_bytes = sc.bytes / hpp;
    const std::size_t sc_head_off = static_cast<std::size_t>(sub) * sc_head_bytes;

    slot.format = sw::QuantFormat::nvfp4;
    slot.data_offset = bump_align(piece.bytes, qw_head_bytes);
    SliceCopy qw_copy =
        make_st_slice(st, qw, qw_head_off, qw_head_bytes, CopyOp::raw, slot.data_offset, qw_head_bytes);
    if (is_gate_up) {
      TELA_CHECK((rows % 2) == 0, "magi2 weights: NVFP4 gate_up rows must be even for " + pp);
      qw_copy.interleave_inter = rows / 2;
      qw_copy.interleave_row_bytes = cols / 2;
    }
    piece.slices.push_back(qw_copy);
    slot.scale_offset = bump_align(piece.bytes, sc_head_bytes);
    slot.has_scales = true;
    SliceCopy sc_copy =
        make_st_slice(st, sc, sc_head_off, sc_head_bytes, CopyOp::nvfp4_comfy_scales, slot.scale_offset, sc_head_bytes);
    sc_copy.rows = rows;
    sc_copy.cols = cols;
    if (is_gate_up) {
      sc_copy.interleave_inter = rows / 2;
      sc_copy.interleave_row_bytes = cols / 16;
    }
    piece.slices.push_back(sc_copy);

    const std::size_t factor_bytes = checked::mul(std::size_t(experts_per_head), sizeof(float));
    slot.factor_offset = bump_align(piece.bytes, factor_bytes);
    slot.has_factor = true;
    SliceCopy bc{};
    bc.op = CopyOp::broadcast_f32;
    bc.dst_offset = slot.factor_offset;
    bc.dst_bytes = factor_bytes;
    bc.scalar_f32 = 1.0f / rba->global_gain;
    piece.slices.push_back(bc);
    return slot;
  }

  const std::string wkey = st.has(base + ".weight") ? (base + ".weight") : base;
  const TensorView& w = st.at(wkey);
  TELA_CHECK(w.shape.size() == 3 && w.shape[0] == total_experts,
             "magi2 weights: MoE weight must be 3D [H*E, N, K*] for " + wkey);
  TELA_CHECK(total_heads > 0 && (w.bytes % static_cast<std::size_t>(total_heads)) == 0,
             "magi2 weights: MoE weight byte size not divisible by moe_heads for " + wkey);
  const std::size_t w_head_bytes = w.bytes / static_cast<std::size_t>(total_heads);
  const std::size_t w_head_off = static_cast<std::size_t>(head_idx) * w_head_bytes;

  if (is_float_dtype(w.dtype)) {
    TELA_CHECK(w.shape[1] == rows && w.shape[2] == cols, "magi2 weights: MoE BF16 shape mismatch for " + wkey);
    slot.format = sw::QuantFormat::bf16;
    const std::size_t dst_bytes =
        checked::mul(checked::mul(std::size_t(experts_per_head), std::size_t(rows)),
                     checked::mul(std::size_t(cols), sizeof(std::uint16_t)));
    slot.data_offset = bump_align(piece.bytes, dst_bytes);
    const CopyOp op = (w.dtype == Dtype::bf16) ? CopyOp::raw : CopyOp::cast_to_bf16;
    piece.slices.push_back(make_st_slice(st, w, w_head_off, w_head_bytes, op, slot.data_offset, dst_bytes));
    return slot;
  }

  const auto spec = quant::parse_comfy_quant(st, stem);
  const bool is_w3_spec = (spec && spec->format == "w3a8_int8");
  const bool is_w4_spec = (spec && spec->format == "asym_w4a8_int8");
  const bool is_asym = st.has(base + ".weight_codebook") || is_w4_spec || is_w3_spec;
  const bool is_convrot_w4a4 = (spec && spec->format == "convrot_w4a4");

  if (is_convrot_w4a4) {
    TELA_CHECK(w.dtype == Dtype::i8 || w.dtype == Dtype::u8,
               "magi2 weights: MoE convrot_w4a4 expected I8/U8 codes for " + wkey);
    TELA_CHECK(w.shape[1] == rows && w.shape[2] * 2 == cols && (cols % linear::convrot::k_group_size) == 0,
               "magi2 weights: MoE convrot_w4a4 shape mismatch for " + wkey);
    TELA_CHECK(spec->convrot.value_or(true) && spec->convrot_groupsize == linear::convrot::k_group_size,
               "magi2 weights: MoE convrot_w4a4 requires convrot=true and convrot_groupsize=256 for " + base);
    const TensorView& sc = st.at(base + ".weight_scale");
    TELA_CHECK(is_float_dtype(sc.dtype) && sc.shape.size() == 2 && sc.shape[0] == total_experts && sc.shape[1] == rows,
               "magi2 weights: MoE convrot_w4a4 weight_scale shape mismatch for " + base);
    slot.is_asym_w4a8 = true;
    slot.is_sym_int4 = true;
    slot.convrot_groupsize = linear::convrot::k_group_size;
    slot.data_offset = bump_align(piece.bytes, w_head_bytes);
    piece.slices.push_back(make_st_slice(st, w, w_head_off, w_head_bytes, CopyOp::raw, slot.data_offset, w_head_bytes));
    const std::size_t sc_head_src = sc.bytes / static_cast<std::size_t>(total_heads);
    const std::size_t sc_head_off = static_cast<std::size_t>(head_idx) * sc_head_src;
    const std::size_t sc_head_dst =
        checked::mul(checked::mul(std::size_t(experts_per_head), std::size_t(rows)), sizeof(float));
    slot.s_channel_offset = bump_align(piece.bytes, sc_head_dst);
    piece.slices.push_back(
        make_st_slice(st, sc, sc_head_off, sc_head_src, sc.dtype == Dtype::f32 ? CopyOp::raw : CopyOp::cast_to_f32,
                      slot.s_channel_offset, sc_head_dst));
    return slot;
  }

  if (is_asym) {
    TELA_CHECK(w.dtype == Dtype::i8 || w.dtype == Dtype::u8,
               "magi2 weights: MoE asym expected I8/U8 codes for " + wkey);
    if (is_w4_spec || is_w3_spec) {
      TELA_CHECK(spec->convrot.value_or(true) && spec->convrot_groupsize == linear::convrot::k_group_size,
                 "magi2 weights: MoE " + spec->format + " requires convrot=true and convrot_groupsize=256 for " + base);
    }
    const int gs = (spec && spec->group_size > 0) ? spec->group_size : linear::asym_w4a8::k_default_group_size;
    const int cg = (spec && spec->convrot.value_or(spec->convrot_groupsize > 0)) ? spec->convrot_groupsize : 0;
    const TensorView& cb = st.at(base + ".weight_codebook");
    const TensorView& sch = st.at(base + ".weight_s_channel");
    const TensorView& srel = st.at(base + ".weight_s_rel");
    const std::uint8_t bits = resolve_asym_bits(spec, cb);
    const int expected_cb = linear::asym_w4a8::codebook_size_for_bits(bits);
    TELA_CHECK(linear::asym_w4a8::valid_bits_cols(bits, cols),
               "magi2 weights: MoE asym invalid cols/bits alignment for " + wkey);
    TELA_CHECK(w.shape[1] == rows &&
                   w.shape[2] == static_cast<std::int64_t>(linear::asym_w4a8::packed_row_bytes(cols, bits)),
               "magi2 weights: MoE asym shape mismatch for " + wkey);
    TELA_CHECK(cb.shape.size() == 1 && cb.shape[0] == expected_cb,
               "magi2 weights: MoE asym codebook size mismatch for " + base);
    TELA_CHECK(sch.shape.size() == 2 && sch.shape[0] == total_experts && sch.shape[1] == rows,
               "magi2 weights: MoE asym s_channel shape mismatch for " + base);
    TELA_CHECK(srel.dtype == Dtype::f8_e4m3 && srel.shape.size() == 3 && srel.shape[0] == total_experts &&
                   srel.shape[1] == rows && srel.shape[2] == cols / gs,
               "magi2 weights: MoE asym s_rel shape mismatch for " + base);
    slot.is_asym_w4a8 = true;
    slot.asym_bits = bits;
    slot.group_size = gs;
    slot.convrot_groupsize = cg;
    slot.data_offset = bump_align(piece.bytes, w_head_bytes);
    piece.slices.push_back(make_st_slice(st, w, w_head_off, w_head_bytes, CopyOp::raw, slot.data_offset, w_head_bytes));

    const std::size_t cb_bytes = static_cast<std::size_t>(expected_cb) * sizeof(float);
    slot.codebook_offset = bump_align(piece.bytes, cb_bytes);
    piece.slices.push_back(
        make_st_slice(st, cb, 0, cb.bytes, cb.dtype == Dtype::f32 ? CopyOp::raw : CopyOp::cast_to_f32,
                      slot.codebook_offset, cb_bytes));

    const std::size_t sch_head_src = sch.bytes / static_cast<std::size_t>(total_heads);
    const std::size_t sch_head_off = static_cast<std::size_t>(head_idx) * sch_head_src;
    const std::size_t sch_head_dst = checked::mul(checked::mul(std::size_t(experts_per_head), std::size_t(rows)), sizeof(float));
    slot.s_channel_offset = bump_align(piece.bytes, sch_head_dst);
    piece.slices.push_back(
        make_st_slice(st, sch, sch_head_off, sch_head_src, sch.dtype == Dtype::f32 ? CopyOp::raw : CopyOp::cast_to_f32,
                      slot.s_channel_offset, sch_head_dst));

    const std::size_t srel_head_bytes = srel.bytes / static_cast<std::size_t>(total_heads);
    const std::size_t srel_head_off = static_cast<std::size_t>(head_idx) * srel_head_bytes;
    slot.s_rel_offset = bump_align(piece.bytes, srel_head_bytes);
    piece.slices.push_back(
        make_st_slice(st, srel, srel_head_off, srel_head_bytes, CopyOp::raw, slot.s_rel_offset, srel_head_bytes));
    return slot;
  }

  if (w.dtype == Dtype::i8) {

    TELA_CHECK(w.shape[1] == rows && w.shape[2] == cols, "magi2 weights: MoE INT8 shape mismatch for " + wkey);
    slot.format = sw::QuantFormat::int8;
    if (spec && spec->convrot.value_or(spec->convrot_groupsize > 0)) {
      TELA_CHECK(spec->convrot_groupsize == linear::convrot::k_group_size && (cols % linear::convrot::k_group_size) == 0,
                 "magi2 weights: MoE INT8 ConvRot requires convrot_groupsize=256 dividing cols for " + base);
      slot.convrot_groupsize = spec->convrot_groupsize;
    }
    slot.data_offset = bump_align(piece.bytes, w_head_bytes);
    piece.slices.push_back(make_st_slice(st, w, w_head_off, w_head_bytes, CopyOp::raw, slot.data_offset, w_head_bytes));

    const TensorView& sc = st.at(base + ".weight_scale");
    const std::size_t sc_head_dst =
        checked::mul(checked::mul(std::size_t(experts_per_head), std::size_t(rows)), sizeof(float));
    slot.scale_offset = bump_align(piece.bytes, sc_head_dst);
    slot.has_scales = true;
    if (sc.shape.empty() || (sc.shape.size() == 1 && sc.shape[0] == 1)) {
      SliceCopy bc{};
      bc.op = CopyOp::broadcast_f32;
      bc.dst_offset = slot.scale_offset;
      bc.dst_bytes = sc_head_dst;
      bc.scalar_f32 = static_cast<float>(read_scalar_f64(st, base + ".weight_scale"));
      piece.slices.push_back(bc);
    } else {
      TELA_CHECK(sc.shape.size() == 2 && sc.shape[0] == total_experts && sc.shape[1] == rows,
                 "magi2 weights: MoE INT8 scale shape mismatch for " + base);
      const std::size_t sc_head_src = sc.bytes / static_cast<std::size_t>(total_heads);
      const std::size_t sc_head_off = static_cast<std::size_t>(head_idx) * sc_head_src;
      piece.slices.push_back(
          make_st_slice(st, sc, sc_head_off, sc_head_src, sc.dtype == Dtype::f32 ? CopyOp::raw : CopyOp::cast_to_f32,
                        slot.scale_offset, sc_head_dst));
    }
    return slot;
  }

  if (w.dtype == Dtype::u8) {
    TELA_CHECK(w.shape[1] == rows && w.shape[2] * 2 == cols && (cols % 16) == 0,
               "magi2 weights: MoE NVFP4 shape mismatch for " + wkey);
    const TensorView& sc = st.at(base + ".weight_scale");
    const std::size_t expected_sc_bytes =
        checked::mul(std::size_t(total_experts), checked::mul(std::size_t(rows), std::size_t(cols / 16)));
    TELA_CHECK(sc.bytes == expected_sc_bytes && (sc.bytes % static_cast<std::size_t>(total_heads)) == 0,
               "magi2 weights: MoE NVFP4 scale byte size mismatch for " + base);
    const bool native_layout = is_native_row_major_nvfp4(st);
    const bool comfy_tiled = !native_layout && (rows % 128) == 0 && ((cols / 16) % 4) == 0;
    slot.format = sw::QuantFormat::nvfp4;
    slot.data_offset = bump_align(piece.bytes, w_head_bytes);
    SliceCopy qw_copy = make_st_slice(st, w, w_head_off, w_head_bytes,
                                      native_layout ? CopyOp::raw : CopyOp::nvfp4_comfy_codes, slot.data_offset,
                                      w_head_bytes);
    if (is_gate_up) {
      TELA_CHECK((rows % 2) == 0, "magi2 weights: NVFP4 gate_up rows must be even for " + wkey);
      qw_copy.interleave_inter = rows / 2;
      qw_copy.interleave_row_bytes = cols / 2;
    }
    piece.slices.push_back(qw_copy);

    const std::size_t sc_head_bytes = sc.bytes / static_cast<std::size_t>(total_heads);
    const std::size_t sc_head_off = static_cast<std::size_t>(head_idx) * sc_head_bytes;
    slot.scale_offset = bump_align(piece.bytes, sc_head_bytes);
    slot.has_scales = true;
    SliceCopy sc_copy =
        make_st_slice(st, sc, sc_head_off, sc_head_bytes, comfy_tiled ? CopyOp::nvfp4_comfy_scales : CopyOp::raw,
                      slot.scale_offset, sc_head_bytes);
    sc_copy.rows = rows;
    sc_copy.cols = cols;
    if (is_gate_up) {
      sc_copy.interleave_inter = rows / 2;
      sc_copy.interleave_row_bytes = cols / 16;
    }
    piece.slices.push_back(sc_copy);

    const std::string sc2_key = base + ".weight_scale_2";
    const std::size_t factor_bytes = checked::mul(std::size_t(experts_per_head), sizeof(float));
    slot.factor_offset = bump_align(piece.bytes, factor_bytes);
    slot.has_factor = true;
    if (st.has(sc2_key)) {
      const TensorView& sc2 = st.at(sc2_key);
      if (sc2.shape.size() == 1 && sc2.shape[0] == total_experts) {
        const std::size_t f_src = sc2.bytes / static_cast<std::size_t>(total_heads);
        const std::size_t f_off = static_cast<std::size_t>(head_idx) * f_src;
        piece.slices.push_back(
            make_st_slice(st, sc2, f_off, f_src, sc2.dtype == Dtype::f32 ? CopyOp::raw : CopyOp::cast_to_f32,
                          slot.factor_offset, factor_bytes));
      } else {
        SliceCopy bc{};
        bc.op = CopyOp::broadcast_f32;
        bc.dst_offset = slot.factor_offset;
        bc.dst_bytes = factor_bytes;
        bc.scalar_f32 = static_cast<float>(read_scalar_f64(st, sc2_key));
        piece.slices.push_back(bc);
      }
    } else {
      SliceCopy bc{};
      bc.op = CopyOp::broadcast_f32;
      bc.dst_offset = slot.factor_offset;
      bc.dst_bytes = factor_bytes;
      bc.scalar_f32 = 1.0f;
      piece.slices.push_back(bc);
    }
    return slot;
  }

  if (w.dtype == Dtype::f8_e4m3) {
    TELA_CHECK(w.shape[1] == rows && w.shape[2] == cols, "magi2 weights: MoE FP8 shape mismatch for " + wkey);
    slot.format = sw::QuantFormat::fp8_e4m3;
    slot.data_offset = bump_align(piece.bytes, w_head_bytes);
    piece.slices.push_back(make_st_slice(st, w, w_head_off, w_head_bytes, CopyOp::raw, slot.data_offset, w_head_bytes));
    const std::string sc_key = st.has(base + ".weight_scale") ? (base + ".weight_scale") : (base + ".weight_scale_inv");
    const std::size_t sc_head_dst =
        checked::mul(checked::mul(std::size_t(experts_per_head), std::size_t(rows)), sizeof(float));
    slot.scale_offset = bump_align(piece.bytes, sc_head_dst);
    slot.has_scales = true;
    if (st.has(sc_key)) {
      const TensorView& sc = st.at(sc_key);
      if (sc.shape.size() == 2 && sc.shape[0] == total_experts && sc.shape[1] == rows) {
        const std::size_t sc_head_src = sc.bytes / static_cast<std::size_t>(total_heads);
        const std::size_t sc_head_off = static_cast<std::size_t>(head_idx) * sc_head_src;
        piece.slices.push_back(
            make_st_slice(st, sc, sc_head_off, sc_head_src, sc.dtype == Dtype::f32 ? CopyOp::raw : CopyOp::cast_to_f32,
                          slot.scale_offset, sc_head_dst));
      } else {
        SliceCopy bc{};
        bc.op = CopyOp::broadcast_f32;
        bc.dst_offset = slot.scale_offset;
        bc.dst_bytes = sc_head_dst;
        bc.scalar_f32 = static_cast<float>(read_scalar_f64(st, sc_key));
        piece.slices.push_back(bc);
      }
    } else {
      SliceCopy bc{};
      bc.op = CopyOp::broadcast_f32;
      bc.dst_offset = slot.scale_offset;
      bc.dst_bytes = sc_head_dst;
      bc.scalar_f32 = 1.0f;
      piece.slices.push_back(bc);
    }
    return slot;
  }

  throw std::runtime_error("magi2 weights: unsupported MoE dtype " + std::string(dtype_name(w.dtype)) + " for " + wkey);
}

SliceCopy make_gguf_slice(const sw::gguf::TensorInfo& t, std::size_t sub_offset, std::size_t sub_bytes, CopyOp op,
                          std::size_t dst_offset, std::size_t dst_bytes, Dtype src_dtype) {
  TELA_CHECK(checked::add(sub_offset, sub_bytes) <= t.bytes, "magi2 weights: GGUF tensor sub-slice out of bounds");
  SliceCopy sc{};
  sc.op = op;
  sc.dst_offset = dst_offset;
  sc.dst_bytes = dst_bytes;
  sc.host_src = reinterpret_cast<const std::byte*>(t.data) + sub_offset;
  sc.src_bytes = sub_bytes;
  sc.src_dtype = src_dtype;
  return sc;
}

Dtype storage_to_float_dtype(sw::Storage s) {
  if (s == sw::Storage::f32) return Dtype::f32;
  if (s == sw::Storage::f16) return Dtype::f16;
  if (s == sw::Storage::bf16) return Dtype::bf16;
  throw std::runtime_error("magi2 weights: expected float GGUF tensor storage");
}

VecSlot add_f32_vec_gguf(const sw::gguf::File& gguf, std::string_view key, std::size_t expected_elems,
                         PiecePlan& piece) {
  const auto& t = gguf.require(key);
  const Dtype dt = storage_to_float_dtype(t.storage);
  std::size_t elems = 1;
  for (std::uint64_t d : t.ne) elems = checked::mul(elems, static_cast<std::size_t>(d));
  TELA_CHECK(elems == expected_elems, "magi2 weights: GGUF element count mismatch for " + std::string(key));
  const std::size_t dst_bytes = checked::mul(expected_elems, sizeof(float));
  const std::size_t off = bump_align(piece.bytes, dst_bytes);
  const CopyOp op = (dt == Dtype::f32) ? CopyOp::raw : CopyOp::cast_to_f32;
  piece.slices.push_back(make_gguf_slice(t, 0, t.bytes, op, off, dst_bytes, dt));
  return VecSlot{off, expected_elems};
}

DenseSlot add_dense_gguf(const sw::gguf::File& gguf, std::string_view stem, int rows, int cols, PiecePlan& piece) {
  const std::string base(stem);
  const std::string key = gguf.contains(base + ".weight") ? (base + ".weight") : base;
  const auto& t = gguf.require(key);
  TELA_CHECK(t.ne.size() == 2 && static_cast<int>(t.ne[0]) == cols && static_cast<int>(t.ne[1]) == rows,
             "magi2 weights: GGUF 2D shape mismatch for " + key);
  DenseSlot slot{};
  slot.rows = rows;
  slot.cols = cols;
  if (t.storage == sw::Storage::bf16 || t.storage == sw::Storage::f16 || t.storage == sw::Storage::f32) {
    slot.format = sw::QuantFormat::bf16;
    const std::size_t dst_bytes = checked::mul(checked::mul(std::size_t(rows), std::size_t(cols)), sizeof(std::uint16_t));
    slot.data_offset = bump_align(piece.bytes, dst_bytes);
    const CopyOp op = (t.storage == sw::Storage::bf16) ? CopyOp::raw : CopyOp::cast_to_bf16;
    piece.slices.push_back(make_gguf_slice(t, 0, t.bytes, op, slot.data_offset, dst_bytes, storage_to_float_dtype(t.storage)));
    return slot;
  }
  const auto qf = sw::detail::wire_quant_format(t.storage);
  TELA_CHECK(qf.has_value() && sw::has_role(*qf, sw::Role::dense), "magi2 weights: unsupported GGUF dense quant for " + key);
  slot.format = *qf;
  slot.data_offset = bump_align(piece.bytes, t.bytes);
  piece.slices.push_back(make_gguf_slice(t, 0, t.bytes, CopyOp::raw, slot.data_offset, t.bytes, Dtype::u8));
  return slot;
}

MoeMatrixSlot add_moe_head_matrix_gguf(const sw::gguf::File& gguf, std::string_view stem, int head_idx, int total_heads,
                                       int experts_per_head, int rows, int cols, PiecePlan& piece) {
  const std::string base(stem);
  const std::string key = gguf.contains(base + ".weight") ? (base + ".weight") : base;
  const auto& t = gguf.require(key);
  const int total_experts = total_heads * experts_per_head;
  TELA_CHECK(t.ne.size() == 3 && static_cast<int>(t.ne[0]) == cols && static_cast<int>(t.ne[1]) == rows &&
                 static_cast<int>(t.ne[2]) == total_experts,
             "magi2 weights: GGUF 3D MoE shape mismatch for " + key);
  const std::size_t head_bytes = t.bytes / static_cast<std::size_t>(total_heads);
  const std::size_t head_off = static_cast<std::size_t>(head_idx) * head_bytes;

  MoeMatrixSlot slot{};
  slot.rows = rows;
  slot.cols = cols;
  if (t.storage == sw::Storage::bf16 || t.storage == sw::Storage::f16 || t.storage == sw::Storage::f32) {
    slot.format = sw::QuantFormat::bf16;
    const std::size_t dst_bytes =
        checked::mul(checked::mul(std::size_t(experts_per_head), std::size_t(rows)),
                     checked::mul(std::size_t(cols), sizeof(std::uint16_t)));
    slot.data_offset = bump_align(piece.bytes, dst_bytes);
    const CopyOp op = (t.storage == sw::Storage::bf16) ? CopyOp::raw : CopyOp::cast_to_bf16;
    piece.slices.push_back(
        make_gguf_slice(t, head_off, head_bytes, op, slot.data_offset, dst_bytes, storage_to_float_dtype(t.storage)));
    return slot;
  }
  const auto qf = sw::detail::wire_quant_format(t.storage);
  TELA_CHECK(qf.has_value() && sw::has_role(*qf, sw::Role::expert),
             "magi2 weights: unsupported GGUF MoE quant for " + key);
  slot.format = *qf;
  slot.data_offset = bump_align(piece.bytes, head_bytes);
  piece.slices.push_back(make_gguf_slice(t, head_off, head_bytes, CopyOp::raw, slot.data_offset, head_bytes, Dtype::u8));
  return slot;
}

linear::ext::Weight bind_dense_slot(const DenseSlot& slot, const std::byte* base, std::size_t base_offset = 0u) {
  auto rel_ptr = [&](std::size_t off) -> const std::byte* {
    TELA_CHECK(off >= base_offset, "magi2 weights: dense slot offset precedes span base");
    return base + (off - base_offset);
  };
  linear::ext::Weight out{};
  out.convrot_groupsize = slot.convrot_groupsize;
  if (slot.is_asym_w4a8) {
    out.is_asym_w4a8 = true;
    out.asym.is_sym_int4 = slot.is_sym_int4;
    out.asym.codes = reinterpret_cast<const std::uint8_t*>(rel_ptr(slot.data_offset));
    out.asym.codebook = slot.is_sym_int4 ? nullptr : reinterpret_cast<const float*>(rel_ptr(slot.codebook_offset));
    out.asym.s_channel = reinterpret_cast<const float*>(rel_ptr(slot.s_channel_offset));
    out.asym.s_rel = slot.is_sym_int4 ? nullptr : reinterpret_cast<const std::uint8_t*>(rel_ptr(slot.s_rel_offset));
    out.asym.rows = slot.rows;
    out.asym.cols = slot.cols;
    out.asym.group_size = slot.group_size;
    out.asym.convrot_groupsize = slot.convrot_groupsize;
    out.asym.bits = slot.asym_bits;
    return out;
  }
  sw::Dense& d = out.dense;
  d.data = rel_ptr(slot.data_offset);
  d.scales = slot.has_scales ? rel_ptr(slot.scale_offset) : nullptr;
  d.zeros = slot.has_zeros ? rel_ptr(slot.zero_offset) : nullptr;
  d.rows = slot.rows;
  d.cols = slot.cols;
  d.format = slot.format;
  d.exl3_bits = slot.exl3_bits;
  d.exl3_codebook = (slot.format == sw::QuantFormat::exl3) ? static_cast<std::uint8_t>(sw::Exl3Codebook::mcg) : 0u;
  d.global_scale = slot.global_scale;
  d.layout = sw::DenseLayout::row_major;
  return out;
}

MoeHeadWeights bind_moe_slots(const MoeMatrixSlot& w13, const MoeMatrixSlot& w2, const std::byte* w13_base,
                              const std::byte* w2_base) {
  MoeHeadWeights out{};
  out.w13_convrot_groupsize = w13.convrot_groupsize;
  out.w2_convrot_groupsize = w2.convrot_groupsize;

  kernels::moe::AllQuantExpert& aq = out.expert;
  aq.w13_is_asym_w4a8 = w13.is_asym_w4a8;
  aq.w2_is_asym_w4a8 = w2.is_asym_w4a8;

  if (w13.is_asym_w4a8) {
    aq.asym.w13_is_sym_int4 = w13.is_sym_int4;
    aq.asym.w13_codes = reinterpret_cast<const std::uint8_t*>(w13_base + w13.data_offset);
    aq.asym.w13_codebook = w13.is_sym_int4 ? nullptr : reinterpret_cast<const float*>(w13_base + w13.codebook_offset);
    aq.asym.w13_s_channel = reinterpret_cast<const float*>(w13_base + w13.s_channel_offset);
    aq.asym.w13_s_rel = w13.is_sym_int4 ? nullptr : reinterpret_cast<const std::uint8_t*>(w13_base + w13.s_rel_offset);
    aq.asym.group_size = w13.group_size;
    aq.asym.convrot_groupsize = w13.convrot_groupsize;
    aq.asym.w13_bits = w13.asym_bits;
    aq.asym.codebook_per_expert = false;
    aq.asym.gate_up = sw::GateUpLayout::split;
  } else {
    aq.seppia.w13 = w13_base + w13.data_offset;
    aq.seppia.w13_scale = w13.has_scales ? (w13_base + w13.scale_offset) : nullptr;
    aq.seppia.w13_factor = w13.has_factor ? reinterpret_cast<const float*>(w13_base + w13.factor_offset) : nullptr;
    aq.seppia.w13_svh = w13.has_svh ? (w13_base + w13.svh_offset) : nullptr;
    aq.seppia.w13_format = w13.format;
    aq.seppia.w13_layout = sw::ExpertLayout::row_major;
    aq.seppia.gate_up =
        (w13.format == sw::QuantFormat::nvfp4) ? sw::GateUpLayout::interleaved : sw::GateUpLayout::split;
    aq.seppia.exl3_w13_bits = w13.exl3_bits;
    if (w13.format == sw::QuantFormat::exl3) {
      aq.seppia.exl3_codebook = static_cast<std::uint8_t>(sw::Exl3Codebook::mcg);
      aq.seppia.exl3_flags |= sw::k_exl3_flag_moe_strips;
      aq.seppia.exl3_flags |= w13.exl3_shared_suh ? sw::k_exl3_flag_shared_w13_suh : sw::k_exl3_flag_shared_gu_suh;
    }
  }

  if (w2.is_asym_w4a8) {
    aq.asym.w2_is_sym_int4 = w2.is_sym_int4;
    aq.asym.w2_codes = reinterpret_cast<const std::uint8_t*>(w2_base + w2.data_offset);
    aq.asym.w2_codebook = w2.is_sym_int4 ? nullptr : reinterpret_cast<const float*>(w2_base + w2.codebook_offset);
    aq.asym.w2_s_channel = reinterpret_cast<const float*>(w2_base + w2.s_channel_offset);
    aq.asym.w2_s_rel = w2.is_sym_int4 ? nullptr : reinterpret_cast<const std::uint8_t*>(w2_base + w2.s_rel_offset);
    aq.asym.w2_bits = w2.asym_bits;
    if (!w13.is_asym_w4a8) {
      aq.asym.group_size = w2.group_size;
      aq.asym.convrot_groupsize = w2.convrot_groupsize;
      aq.asym.codebook_per_expert = false;
      aq.asym.gate_up = sw::GateUpLayout::split;
    } else {
      TELA_CHECK(w13.convrot_groupsize == w2.convrot_groupsize,
                 "magi2 weights: hybrid MoE w13/w2 convrot_groupsize mismatch");
      if (w2.group_size > 0 && aq.asym.group_size == 0) aq.asym.group_size = w2.group_size;
    }
  } else {
    aq.seppia.w2 = w2_base + w2.data_offset;
    aq.seppia.w2_scale = w2.has_scales ? (w2_base + w2.scale_offset) : nullptr;
    aq.seppia.w2_factor = w2.has_factor ? reinterpret_cast<const float*>(w2_base + w2.factor_offset) : nullptr;
    aq.seppia.w2_svh = w2.has_svh ? (w2_base + w2.svh_offset) : nullptr;
    aq.seppia.w2_format = w2.format;
    aq.seppia.w2_layout = sw::ExpertLayout::row_major;
    aq.seppia.exl3_w2_bits = w2.exl3_bits;
    if (w2.format == sw::QuantFormat::exl3) {
      aq.seppia.exl3_codebook = static_cast<std::uint8_t>(sw::Exl3Codebook::mcg);
      aq.seppia.exl3_flags |= sw::k_exl3_flag_moe_strips;
    }
  }

  return out;
}

struct Tier2PostOp {
  enum class Kind : std::uint8_t {
    swap_nibbles,
    unswizzle_128x4,
    interleave_gate_up,
    exl3_moe_strips,
  } kind = Kind::swap_nibbles;
  std::size_t dst_offset = 0;
  std::size_t bytes = 0;
  int planes = 0;
  int rows = 0;
  int cols = 0;
  int bits = 0;
};

struct Tier2PostUpload final : RingPostUpload {
  const std::vector<std::vector<Tier2PostOp>>* ops = nullptr;
  std::size_t min_scratch_bytes = 0;

  void run(int piece, std::byte* slot_dev, std::size_t slot_bytes, std::byte* scratch_dev, std::size_t scratch_bytes,
           cudaStream_t copy_stream) const override {
    TELA_CHECK(ops != nullptr && piece >= 0 && static_cast<std::size_t>(piece) < ops->size(),
               "magi2 weights: post-upload piece index out of range");
    TELA_CHECK(scratch_bytes >= min_scratch_bytes, "magi2 weights: Ring post-upload scratch buffer undersized");
    TELA_CHECK(min_scratch_bytes == 0u || scratch_dev != nullptr,
               "magi2 weights: null Ring post-upload scratch pointer");
    for (const Tier2PostOp& op : (*ops)[static_cast<std::size_t>(piece)]) {
      TELA_CHECK(op.dst_offset <= slot_bytes && op.bytes <= slot_bytes - op.dst_offset,
                 "magi2 weights: post-upload op exceeds slot bounds");
      auto* dst = reinterpret_cast<std::uint8_t*>(slot_dev + op.dst_offset);
      switch (op.kind) {
        case Tier2PostOp::Kind::swap_nibbles:
          tela::magi2::ops::nvfp4_swap_nibbles_inplace(dst, op.bytes, copy_stream);
          break;
        case Tier2PostOp::Kind::unswizzle_128x4:
          TELA_CHECK(scratch_dev != nullptr && op.bytes <= scratch_bytes,
                     "magi2 weights: NVFP4 unswizzle exceeds post-upload scratch");
          CUDA_CHECK(cudaMemcpyAsync(scratch_dev, dst, op.bytes, cudaMemcpyDeviceToDevice, copy_stream));
          tela::magi2::ops::nvfp4_unswizzle_128x4(reinterpret_cast<const std::uint8_t*>(scratch_dev), dst, op.planes,
                                                  op.rows, op.cols, copy_stream);
          break;
        case Tier2PostOp::Kind::interleave_gate_up:
          TELA_CHECK(scratch_dev != nullptr && op.bytes <= scratch_bytes,
                     "magi2 weights: NVFP4 gate_up interleave exceeds post-upload scratch");
          CUDA_CHECK(cudaMemcpyAsync(scratch_dev, dst, op.bytes, cudaMemcpyDeviceToDevice, copy_stream));
          tela::magi2::ops::interleave_gate_up_rows_u8(reinterpret_cast<const std::uint8_t*>(scratch_dev), dst,
                                                       op.planes, op.rows, op.cols, copy_stream);
          break;
        case Tier2PostOp::Kind::exl3_moe_strips:
          TELA_CHECK(scratch_dev != nullptr && op.bytes <= scratch_bytes,
                     "magi2 weights: EXL3 MoE strip repack exceeds post-upload scratch");
          CUDA_CHECK(cudaMemcpyAsync(scratch_dev, dst, op.bytes, cudaMemcpyDeviceToDevice, copy_stream));
          seppia::kernels::dense::exl3_repack_strips_batched(scratch_dev, dst, op.planes, op.rows, op.cols, op.bits,
                                                             copy_stream);
          break;
      }
    }
  }
};

}  // namespace

struct DitWeights::Impl {
  Impl(fs::path p, checkpoint::Meta m) : checkpoint_path(std::move(p)), meta(std::move(m)) {}
  fs::path checkpoint_path;
  checkpoint::Meta meta;
  AdapterLayout adapters{};
  std::vector<LayerLayout> layer_layouts;
  std::vector<PiecePlan> pieces;
  std::vector<std::vector<Tier2PostOp>> stream_post_ops;
  Tier2PostUpload post_upload{};
};

DitWeights::DitWeights() = default;
DitWeights::~DitWeights() noexcept { release_all(); }
DitWeights::DitWeights(DitWeights&&) noexcept = default;
DitWeights& DitWeights::operator=(DitWeights&&) noexcept = default;

DitWeights DitWeights::prepare_layout(const fs::path& checkpoint_path, const WeightLoadOptions& opts) {
  DitWeights w;
  w.opts_ = opts;
  w.impl_ = std::make_unique<Impl>(checkpoint_path, checkpoint::probe(checkpoint_path));

  if (const auto* st = checkpoint::as_safetensors(w.impl_->meta)) {
    w.cfg_ = Config::load(*st, &w.quant_, opts.config_json);
  } else {
    fs::path cfg_path = opts.config_json;
    if (cfg_path.empty()) cfg_path = checkpoint_path.parent_path() / "config.json";
    std::error_code ec;
    if (fs::is_regular_file(cfg_path, ec)) {
      w.cfg_ = Config::load_json(cfg_path);
    } else {
      w.cfg_ = Config::magi2_482b();
    }
    validate(w.cfg_);
  }

  w.build_layout();
  return w;
}

DitWeights DitWeights::load(const fs::path& checkpoint_path, cudaStream_t stream) {
  return load(checkpoint_path, WeightLoadOptions{}, stream);
}

DitWeights DitWeights::load(const fs::path& checkpoint_path, const WeightLoadOptions& opts, cudaStream_t stream) {
  DitWeights w = prepare_layout(checkpoint_path, opts);
  const std::size_t target =
      opts.budget.allow_resident_weights ? vram::usable_bytes(opts.device, 0, opts.budget.vram_cap_bytes, 0) : 0u;
  w.realize_tiers(target, opts.budget, stream);
  return w;
}

int DitWeights::min_ring_slots() const noexcept {
  if (!impl_ || impl_->pieces.empty()) return 0;
  int slots = 2;
  for (int l = 0; l < cfg_.num_layers; ++l) {
    if (cfg_.is_moe_layer(l)) {
      slots = std::max(slots, 1 + layers_[static_cast<std::size_t>(l)].moe_pieces_per_head);
    }
  }
  const std::size_t cap = !stream_pieces_.copies.empty() ? stream_pieces_.copies.size() : impl_->pieces.size();
  return std::min(slots, static_cast<int>(cap));
}

void DitWeights::realize(std::size_t weight_vram_target, const WeightBudgetConfig& budget, cudaStream_t stream) {
  TELA_CHECK(impl_ != nullptr, "magi2 weights: realize called on empty DitWeights");
  realize_tiers(weight_vram_target, budget, stream);
}

void DitWeights::build_layout() {
  Impl& im = *impl_;
  im.pieces.clear();
  im.layer_layouts.assign(static_cast<std::size_t>(cfg_.num_layers), LayerLayout{});
  layers_.assign(static_cast<std::size_t>(cfg_.num_layers), LayerPieces{});

  const Safetensors* st = checkpoint::as_safetensors(im.meta);
  const sw::gguf::File* gguf = st ? nullptr : &std::get<checkpoint::GgufMeta>(im.meta).file;

  auto add_vec = [&](std::string_view key, std::size_t elems, PiecePlan& piece) -> VecSlot {
    return st ? add_f32_vec_st(*st, key, elems, piece) : add_f32_vec_gguf(*gguf, key, elems, piece);
  };
  auto add_dense = [&](std::string_view stem, int rows, int cols, PiecePlan& piece) -> DenseSlot {
    return st ? add_dense_st(*st, stem, rows, cols, piece) : add_dense_gguf(*gguf, stem, rows, cols, piece);
  };
  auto add_moe = [&](std::string_view stem, int head_idx, int rows, int cols, bool is_gate_up,
                     PiecePlan& piece) -> MoeMatrixSlot {
    return st ? add_moe_head_matrix_st(*st, stem, head_idx, cfg_.moe_heads, cfg_.moe_experts, rows, cols, is_gate_up,
                                       piece)
              : add_moe_head_matrix_gguf(*gguf, stem, head_idx, cfg_.moe_heads, cfg_.moe_experts, rows, cols, piece);
  };

  std::size_t soft_cap = opts_.piece_soft_cap_bytes;
  if (soft_cap == 0u) {
    const std::size_t usable_vram =
        os::has_cuda_driver() ? vram::usable_bytes(opts_.device, 0, opts_.budget.vram_cap_bytes, 0)
                              : opts_.budget.vram_cap_bytes;
    soft_cap = derive_piece_soft_cap_bytes(usable_vram, opts_.slab_max_bytes, 2);
    if (cfg_.moe_heads > 0 && cfg_.moe_experts > 0) {
      int moe_layer = -1;
      for (int l = 0; l < cfg_.num_layers; ++l) {
        if (cfg_.is_moe_layer(l)) {
          moe_layer = l;
          break;
        }
      }
      if (moe_layer >= 0) {
        const std::string pfx = "block.layers." + std::to_string(moe_layer) + ".";
        PiecePlan p13{}, p2{};
        (void)add_moe(pfx + "mlp.moe_mlp.W_gate_up", 0, 2 * cfg_.expert_intermediate, cfg_.moe_d_head(), true, p13);
        (void)add_moe(pfx + "mlp.moe_mlp.W_down", 0, cfg_.moe_d_head(), cfg_.expert_intermediate, false, p2);
        const std::size_t head_b =
            checked::add(checked::round_up(p13.bytes, k_align), checked::round_up(p2.bytes, k_align));
        if (head_b > soft_cap) {
          soft_cap = derive_piece_soft_cap_bytes(usable_vram, opts_.slab_max_bytes, 3);
        }
      }
    }
  }

  auto push_piece = [&](PiecePlan&& p) -> int {
    p.bytes = checked::round_up(p.bytes, k_align);
    const int idx = static_cast<int>(im.pieces.size());
    im.pieces.push_back(std::move(p));
    return idx;
  };

  {
    PiecePlan ap{};
    const auto mhc = static_cast<std::size_t>(cfg_.mhc_dim());
    im.adapters.video_w = add_vec("pre_adapter.video_embedder.weight", checked::mul(mhc, std::size_t(cfg_.video_in_channels)), ap);
    im.adapters.video_b = add_vec("pre_adapter.video_embedder.bias", mhc, ap);
    im.adapters.audio_w = add_vec("pre_adapter.audio_embedder.weight", checked::mul(mhc, std::size_t(cfg_.audio_in_channels)), ap);
    im.adapters.audio_b = add_vec("pre_adapter.audio_embedder.bias", mhc, ap);
    im.adapters.text_w = add_vec("pre_adapter.text_embedder.weight", checked::mul(mhc, std::size_t(cfg_.text_in_channels)), ap);
    im.adapters.text_b = add_vec("pre_adapter.text_embedder.bias", mhc, ap);
    im.adapters.final_video_w =
        add_vec("post_adapter.final_linear_video.weight", checked::mul(std::size_t(cfg_.video_in_channels), mhc), ap);
    im.adapters.final_audio_w =
        add_vec("post_adapter.final_linear_audio.weight", checked::mul(std::size_t(cfg_.audio_in_channels), mhc), ap);
    (void)push_piece(std::move(ap));
  }

  for (int l = 0; l < cfg_.num_layers; ++l) {
    const std::string pfx = "block.layers." + std::to_string(l) + ".";
    const int m_attn = cfg_.attn_modalities(l);
    LayerLayout& ll = im.layer_layouts[static_cast<std::size_t>(l)];
    LayerPieces& lp = layers_[static_cast<std::size_t>(l)];

    PiecePlan attn_piece{};
    ll.attn_pre_norm = add_vec(pfx + "attention.pre_norm.weight", checked::mul(std::size_t(m_attn), std::size_t(cfg_.hidden)), attn_piece);
    ll.attn_linear_g = add_vec(pfx + "attention.linear_g.weight",
                               checked::mul(checked::mul(std::size_t(m_attn), std::size_t(cfg_.q_heads)), std::size_t(cfg_.hidden)),
                               attn_piece);
    ll.attn_q_norm = add_vec(pfx + "attention.q_norm.weight", checked::mul(std::size_t(m_attn), std::size_t(cfg_.head_dim)), attn_piece);
    ll.attn_k_norm = add_vec(pfx + "attention.k_norm.weight", checked::mul(std::size_t(m_attn), std::size_t(cfg_.head_dim)), attn_piece);
    ll.attn_sinks = add_vec(pfx + "attention.sinks", std::size_t(cfg_.q_heads), attn_piece);
    ll.mhc_attn_proj = add_vec(pfx + "mhc_attn.proj.weight",
                               checked::mul(checked::mul(std::size_t(m_attn), std::size_t(24)), std::size_t(cfg_.mhc_dim())),
                               attn_piece);
    ll.mhc_attn_bias = add_vec(pfx + "mhc_attn.bias", 24u, attn_piece);
    ll.mhc_mlp_proj = add_vec(pfx + "mhc_mlp.proj.weight",
                              checked::mul(checked::mul(std::size_t(m_attn), std::size_t(24)), std::size_t(cfg_.mhc_dim())),
                              attn_piece);
    ll.mhc_mlp_bias = add_vec(pfx + "mhc_mlp.bias", 24u, attn_piece);
    ll.linear_qkv = add_dense(pfx + "attention.linear_qkv", m_attn * cfg_.qkv_rows(), cfg_.hidden, attn_piece);
    ll.linear_proj = add_dense(pfx + "attention.linear_proj", m_attn * cfg_.hidden, cfg_.q_dim(), attn_piece);

    if (!cfg_.is_moe_layer(l)) {
      PiecePlan mlp_probe{};
      const VecSlot pn_probe = add_vec(pfx + "mlp.pre_norm.weight", checked::mul(std::size_t(3), std::size_t(cfg_.hidden)), mlp_probe);
      const DenseSlot gu_probe = add_dense(pfx + "mlp.gate_up_proj", 3 * 2 * cfg_.intermediate_size, cfg_.hidden, mlp_probe);
      PiecePlan dn_probe{};
      const DenseSlot dn_slot_probe = add_dense(pfx + "mlp.down_proj", 3 * cfg_.hidden, cfg_.intermediate_size, dn_probe);

      const std::size_t fused_bytes = checked::add(checked::round_up(attn_piece.bytes, k_align),
                                                   checked::add(checked::round_up(mlp_probe.bytes, k_align),
                                                                checked::round_up(dn_probe.bytes, k_align)));
      if (fused_bytes <= soft_cap) {
        ll.mlp_pre_norm = add_vec(pfx + "mlp.pre_norm.weight", checked::mul(std::size_t(3), std::size_t(cfg_.hidden)), attn_piece);
        ll.gate_up_proj = add_dense(pfx + "mlp.gate_up_proj", 3 * 2 * cfg_.intermediate_size, cfg_.hidden, attn_piece);
        ll.down_proj = add_dense(pfx + "mlp.down_proj", 3 * cfg_.hidden, cfg_.intermediate_size, attn_piece);
        const int pid = push_piece(std::move(attn_piece));
        lp.attn_piece = pid;
        lp.mlp_piece = pid;
        lp.mlp_down_piece = pid;
      } else {
        lp.attn_piece = push_piece(std::move(attn_piece));
        const std::size_t mlp_pair_bytes =
            checked::add(checked::round_up(mlp_probe.bytes, k_align), checked::round_up(dn_probe.bytes, k_align));
        if (mlp_pair_bytes <= soft_cap) {
          ll.mlp_pre_norm = pn_probe;
          ll.gate_up_proj = gu_probe;
          ll.down_proj = add_dense(pfx + "mlp.down_proj", 3 * cfg_.hidden, cfg_.intermediate_size, mlp_probe);
          const int mpid = push_piece(std::move(mlp_probe));
          lp.mlp_piece = mpid;
          lp.mlp_down_piece = mpid;
        } else {
          ll.mlp_pre_norm = pn_probe;
          ll.gate_up_proj = gu_probe;
          ll.down_proj = dn_slot_probe;
          lp.mlp_piece = push_piece(std::move(mlp_probe));
          lp.mlp_down_piece = push_piece(std::move(dn_probe));
        }
      }
      continue;
    }

    ll.mlp_pre_norm = add_vec(pfx + "mlp.pre_norm.weight", checked::mul(std::size_t(3), std::size_t(cfg_.hidden)), attn_piece);
    ll.split_linear = add_dense(pfx + "mlp.split_linear", cfg_.split_merge_intermediate, cfg_.hidden, attn_piece);
    const std::size_t merge_begin = checked::round_up(attn_piece.bytes, k_align);
    attn_piece.bytes = merge_begin;
    ll.merge_linear = add_dense(pfx + "mlp.merge_linear", cfg_.hidden, cfg_.split_merge_intermediate, attn_piece);
    const std::size_t merge_end = attn_piece.bytes;
    TELA_CHECK(ll.merge_linear.data_offset == merge_begin && merge_end > merge_begin,
               "magi2 weights: merge_linear span layout invariant violated");
    auto check_merge_off = [&](std::size_t off) {
      TELA_CHECK(off >= merge_begin && off < merge_end && ((off - merge_begin) % k_align) == 0u,
                 "magi2 weights: merge_linear sub-tensor offset outside 256B-aligned span");
    };
    check_merge_off(ll.merge_linear.data_offset);
    if (ll.merge_linear.is_asym_w4a8) {
      check_merge_off(ll.merge_linear.s_channel_offset);
      if (!ll.merge_linear.is_sym_int4) {
        check_merge_off(ll.merge_linear.codebook_offset);
        check_merge_off(ll.merge_linear.s_rel_offset);
      }
    } else {
      if (ll.merge_linear.has_scales) check_merge_off(ll.merge_linear.scale_offset);
      if (ll.merge_linear.has_zeros) check_merge_off(ll.merge_linear.zero_offset);
    }
    ll.merge_linear_span = PieceSpan{merge_begin, merge_end - merge_begin};
    ll.shared_gate_up_proj = add_dense(pfx + "mlp.shared_gate_up_proj", 2 * cfg_.shared_intermediate, cfg_.hidden, attn_piece);
    ll.shared_down_proj = add_dense(pfx + "mlp.shared_down_proj", cfg_.hidden, cfg_.shared_intermediate, attn_piece);
    ll.modality_gate_up_proj = add_dense(pfx + "mlp.modality_gate_up_proj", 3 * 2 * cfg_.modality_intermediate, cfg_.hidden, attn_piece);
    ll.modality_down_proj = add_dense(pfx + "mlp.modality_down_proj", 3 * cfg_.hidden, cfg_.modality_intermediate, attn_piece);
    ll.router_weight = add_vec(pfx + "mlp.moe_mlp.router.weight",
                               checked::mul(std::size_t(cfg_.moe_total_experts()), std::size_t(cfg_.moe_d_head())),
                               attn_piece);
    ll.router_expert_bias = add_vec(pfx + "mlp.moe_mlp.router.expert_bias", std::size_t(cfg_.moe_total_experts()), attn_piece);

    const int skel_pid = push_piece(std::move(attn_piece));
    TELA_CHECK(checked::add(ll.merge_linear_span.offset_bytes, ll.merge_linear_span.bytes) <=
                   im.pieces[static_cast<std::size_t>(skel_pid)].bytes,
               "magi2 weights: merge_linear span exceeds skeleton piece size");
    lp.attn_piece = skel_pid;
    lp.mlp_piece = skel_pid;
    lp.mlp_down_piece = skel_pid;

    ll.moe_w13.resize(static_cast<std::size_t>(cfg_.moe_heads));
    ll.moe_w2.resize(static_cast<std::size_t>(cfg_.moe_heads));
    lp.first_moe_piece = static_cast<int>(im.pieces.size());

    PiecePlan probe_w13{};
    (void)add_moe(pfx + "mlp.moe_mlp.W_gate_up", 0, 2 * cfg_.expert_intermediate, cfg_.moe_d_head(), true, probe_w13);
    PiecePlan probe_w2{};
    (void)add_moe(pfx + "mlp.moe_mlp.W_down", 0, cfg_.moe_d_head(), cfg_.expert_intermediate, false, probe_w2);
    const std::size_t head_combined =
        checked::add(checked::round_up(probe_w13.bytes, k_align), checked::round_up(probe_w2.bytes, k_align));
    const bool split_head = (head_combined > soft_cap);
    lp.moe_pieces_per_head = split_head ? 2 : 1;

    for (int h = 0; h < cfg_.moe_heads; ++h) {
      if (!split_head) {
        PiecePlan hp{};
        ll.moe_w13[static_cast<std::size_t>(h)] =
            add_moe(pfx + "mlp.moe_mlp.W_gate_up", h, 2 * cfg_.expert_intermediate, cfg_.moe_d_head(), true, hp);
        ll.moe_w2[static_cast<std::size_t>(h)] =
            add_moe(pfx + "mlp.moe_mlp.W_down", h, cfg_.moe_d_head(), cfg_.expert_intermediate, false, hp);
        (void)push_piece(std::move(hp));
      } else {
        PiecePlan p13{};
        ll.moe_w13[static_cast<std::size_t>(h)] =
            add_moe(pfx + "mlp.moe_mlp.W_gate_up", h, 2 * cfg_.expert_intermediate, cfg_.moe_d_head(), true, p13);
        (void)push_piece(std::move(p13));
        PiecePlan p2{};
        ll.moe_w2[static_cast<std::size_t>(h)] =
            add_moe(pfx + "mlp.moe_mlp.W_down", h, cfg_.moe_d_head(), cfg_.expert_intermediate, false, p2);
        (void)push_piece(std::move(p2));
      }
    }
  }

  piece_bytes_table_.clear();
  piece_bytes_table_.reserve(im.pieces.size());
  max_piece_bytes_ = 0u;
  upload_scratch_bytes_ = 0u;
  std::uint64_t wh = 14695981039346656037ull;
  wh = fnv1a_str(wh, parse::utf8_from_path(im.checkpoint_path));
  wh = fnv1a_mix(wh, static_cast<std::uint64_t>(cfg_.num_layers));
  wh = fnv1a_mix(wh, static_cast<std::uint64_t>(cfg_.hidden));
  wh = fnv1a_mix(wh, static_cast<std::uint64_t>(cfg_.moe_heads));
  wh = fnv1a_mix(wh, static_cast<std::uint64_t>(cfg_.moe_experts));
  wh = fnv1a_mix(wh, static_cast<std::uint64_t>(quant_.dense_format));
  wh = fnv1a_mix(wh, static_cast<std::uint64_t>(quant_.moe_w13_format));
  wh = fnv1a_mix(wh, static_cast<std::uint64_t>(quant_.moe_w2_format));
  wh = fnv1a_mix(wh, static_cast<std::uint64_t>(quant_.convrot_groupsize));
  for (const PiecePlan& pp : im.pieces) {
    piece_bytes_table_.push_back(pp.bytes);
    max_piece_bytes_ = std::max(max_piece_bytes_, pp.bytes);
    for (const SliceCopy& sc : pp.slices) {
      if (sc.op == CopyOp::nvfp4_comfy_scales || sc.op == CopyOp::exl3_moe_strips || sc.interleave_inter > 0) {
        upload_scratch_bytes_ = std::max(upload_scratch_bytes_, sc.dst_bytes);
      }
    }
    wh = fnv1a_mix(wh, static_cast<std::uint64_t>(pp.bytes));
  }
  weights_hash_ = wh;

  if (opts_.budget.enable_tier1) {
    TELA_CHECK(max_piece_bytes_ <= opts_.slab_max_bytes,
               "magi2 weights: max_piece_bytes (" + std::to_string(max_piece_bytes_) + ") exceeds slab_max_bytes (" +
                   std::to_string(opts_.slab_max_bytes) + "); Tier-1 slab cliff prevented");
  }
}

namespace {

std::vector<Copy> build_tier2_piece_copies(const PiecePlan& pp, std::vector<Tier2PostOp>& post_ops,
                                           std::vector<std::vector<std::byte>>& converted,
                                           std::size_t& post_scratch_bytes) {
  std::vector<Copy> copies;
  copies.reserve(pp.slices.size());
  post_ops.clear();

  auto emit_raw_copy = [&](const SliceCopy& sc) {
    if (sc.file != nullptr) {
      copies.push_back(Copy{sc.file->data() + sc.file_offset, sc.dst_offset, sc.dst_bytes, sc.file});
    } else {
      TELA_CHECK(sc.host_src != nullptr, "magi2 weights: null host source in Tier-2 Copy");
      copies.push_back(Copy{sc.host_src, sc.dst_offset, sc.dst_bytes, nullptr});
    }
  };

  auto emit_interleave_if_needed = [&](const SliceCopy& sc) {
    if (sc.interleave_inter <= 0) return;
    const std::size_t plane_bytes =
        checked::mul(checked::mul(std::size_t(sc.interleave_inter), std::size_t(2)),
                     std::size_t(sc.interleave_row_bytes));
    TELA_CHECK(plane_bytes > 0 && (sc.dst_bytes % plane_bytes) == 0,
               "magi2 weights: Tier-2 NVFP4 gate_up plane mismatch");
    const int planes = static_cast<int>(sc.dst_bytes / plane_bytes);
    post_ops.push_back(Tier2PostOp{Tier2PostOp::Kind::interleave_gate_up, sc.dst_offset, sc.dst_bytes, planes,
                                   sc.interleave_inter, sc.interleave_row_bytes, 0});
    post_scratch_bytes = std::max(post_scratch_bytes, sc.dst_bytes);
  };

  for (const SliceCopy& sc : pp.slices) {
    if (sc.dst_bytes == 0) continue;
    if (sc.op == CopyOp::raw) {
      emit_raw_copy(sc);
      emit_interleave_if_needed(sc);
    } else if (sc.op == CopyOp::nvfp4_comfy_codes) {
      emit_raw_copy(sc);
      post_ops.push_back(Tier2PostOp{Tier2PostOp::Kind::swap_nibbles, sc.dst_offset, sc.dst_bytes, 0, 0, 0, 0});
      emit_interleave_if_needed(sc);
    } else if (sc.op == CopyOp::nvfp4_comfy_scales) {
      emit_raw_copy(sc);
      const int scale_cols = sc.cols / 16;
      const std::size_t plane_bytes = checked::mul(std::size_t(sc.rows), std::size_t(scale_cols));
      TELA_CHECK(plane_bytes > 0 && (sc.dst_bytes % plane_bytes) == 0,
                 "magi2 weights: Tier-2 NVFP4 scale plane mismatch");
      const int planes = static_cast<int>(sc.dst_bytes / plane_bytes);
      post_ops.push_back(
          Tier2PostOp{Tier2PostOp::Kind::unswizzle_128x4, sc.dst_offset, sc.dst_bytes, planes, sc.rows, scale_cols, 0});
      post_scratch_bytes = std::max(post_scratch_bytes, sc.dst_bytes);
      emit_interleave_if_needed(sc);
    } else if (sc.op == CopyOp::exl3_moe_strips) {
      emit_raw_copy(sc);
      post_ops.push_back(Tier2PostOp{Tier2PostOp::Kind::exl3_moe_strips, sc.dst_offset, sc.dst_bytes, sc.planes,
                                     sc.rows, sc.cols, sc.exl3_bits});
      post_scratch_bytes = std::max(post_scratch_bytes, sc.dst_bytes);
    } else {
      std::vector<std::byte> buf(sc.dst_bytes);
      SliceCopy local = sc;
      local.dst_offset = 0;
      execute_slice_copy(local, buf.data());
      converted.push_back(std::move(buf));
      copies.push_back(Copy{converted.back().data(), sc.dst_offset, sc.dst_bytes, nullptr});
    }
  }
  return copies;
}

struct Tier1PinPlan {
  std::size_t host_pin_budget = 0;
  std::size_t runtime_reserve = 0;
  std::size_t unused_host_pin = 0;
};

Tier1PinPlan compute_tier1_pin_budget(int device, const WeightBudgetConfig& budget, std::size_t base_headroom,
                                      std::size_t owned_pin_bytes = 0u) noexcept {
  if (!budget.enable_tier1) return {};
  os::HostBudget host_budget = cuda::probe_host_budget(device);
  if (owned_pin_bytes > 0u) {
    const os::HostCapacity host_cap = os::host_capacity();
    host_budget.pin_free_bytes = vram::sat_add(host_budget.pin_free_bytes, owned_pin_bytes);
    if (host_cap.pin_limit_bytes > 0u) {
      host_budget.pin_free_bytes = std::min(host_budget.pin_free_bytes, host_cap.pin_limit_bytes);
    }
    host_budget.avail_bytes = vram::sat_add(host_budget.avail_bytes, owned_pin_bytes);
    if (host_budget.total_bytes > 0u) {
      host_budget.avail_bytes = std::min(host_budget.avail_bytes, host_budget.total_bytes);
    }
  }
  const core::Tier1Budget t1 = core::plan_tier1_budget(host_budget, budget.host_pin_reserve_bytes, base_headroom);
  const std::size_t host_pin_budget = budget.host_pin_budget_bytes.has_value()
                                          ? std::min(*budget.host_pin_budget_bytes, t1.host_pin_budget_bytes)
                                          : t1.host_pin_budget_bytes;
  return Tier1PinPlan{
      .host_pin_budget = host_pin_budget,
      .runtime_reserve = t1.runtime_reserve_bytes,
      .unused_host_pin = vram::sat_sub(t1.host_pin_budget_bytes, host_pin_budget),
  };
}

std::unique_ptr<Pinned> try_pin_slab(std::size_t slab_bytes, std::size_t slab_headroom) {
  TELA_CHECK(slab_bytes > 0, "magi2 weights: zero-byte Tier-1 slab in plan");
  try {
    std::unique_ptr<Pinned> slab = Pinned::reserved(slab_bytes);
    if (slab->pin(0, slab_bytes, slab_headroom, nullptr)) return slab;
  } catch (...) {
  }
  return nullptr;
}

std::size_t max_tier2_piece_bytes(const core::TierPlan& plan, const std::vector<PiecePlan>& pieces) noexcept {
  std::size_t max_bytes = 0u;
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    if (plan.pieces[i].tier == core::ResidencyTier::disk) {
      max_bytes = std::max(max_bytes, pieces[i].bytes);
    }
  }
  return max_bytes;
}

std::size_t tier2_stream_pin_reserve(const core::TierPlan& plan, const std::vector<PiecePlan>& pieces,
                                     std::size_t staging_reserve) {
  if (plan.disk_count <= 0) return 0u;
  if (plan.disk_count < 2) return staging_reserve;
  const std::size_t max_tier2_bytes = max_tier2_piece_bytes(plan, pieces);
  if (max_tier2_bytes == 0u) return staging_reserve;
  const std::size_t readahead_min = checked::mul(std::size_t{2}, PinnedUploader::slot_alloc_bytes(max_tier2_bytes));
  return checked::add(staging_reserve, readahead_min);
}

void fill_tier1_slab_pieces(std::span<const int> slab_piece_ids, const core::TierPlan& plan,
                            const std::vector<PiecePlan>& pieces, std::byte* slab_base, PinnedUploader& io,
                            std::vector<std::byte>& slice_scratch) {
  std::vector<HostCopy> raw_copies;
  for (int pid : slab_piece_ids) {
    const PiecePlan& pp = pieces[static_cast<std::size_t>(pid)];
    const core::PiecePlacement& pl = plan.pieces[static_cast<std::size_t>(pid)];
    std::byte* piece_dst = slab_base + pl.slab_offset_bytes;
    for (const SliceCopy& sc : pp.slices) {
      if (sc.dst_bytes == 0) continue;
      if (sc.op == CopyOp::raw && sc.interleave_inter == 0) {
        raw_copies.push_back(HostCopy{piece_dst + sc.dst_offset, slice_byte_source(sc, sc.dst_bytes)});
      }
    }
  }
  if (!raw_copies.empty()) io.read_host_batch(raw_copies, true);

  for (int pid : slab_piece_ids) {
    const PiecePlan& pp = pieces[static_cast<std::size_t>(pid)];
    const core::PiecePlacement& pl = plan.pieces[static_cast<std::size_t>(pid)];
    std::byte* piece_dst = slab_base + pl.slab_offset_bytes;
    for (const SliceCopy& sc : pp.slices) {
      if (sc.dst_bytes == 0) continue;
      if (sc.op == CopyOp::raw && sc.interleave_inter == 0) continue;
      execute_slice_copy(sc, piece_dst, &io, &slice_scratch);
    }
  }
}

}  // namespace

void DitWeights::ensure_uploader_pinned_or_spill_tier1(bool already_pinned) {
  if (plan_.disk_count <= 0) return;
  if (!uploader_) uploader_ = std::make_unique<PinnedUploader>("magi2_tier2_stream");
  if (already_pinned && uploader_->ready()) return;
  if (tier1_slabs_.size() > 1u) {
    const std::size_t min_ring = PinnedUploader::staging_pin_bytes(PinnedUploader::k_min_slot_bytes, 2);
    const os::HostBudget host_budget = cuda::probe_host_budget(opts_.device);
    const std::size_t ram_pin_head = vram::sat_sub(host_budget.avail_bytes, os::host_pin_headroom_bytes());
    std::size_t free_pin = host_budget.allow_pin ? std::min(host_budget.pin_free_bytes, ram_pin_head) : 0u;
    if (const auto pin_lim = cuda::memory_ledger().inspect({admission::ResourceKind::pin, 0})) {
      const auto& acc = pin_lim->account;
      const std::size_t phys_free = vram::sat_sub(
          vram::sat_sub(vram::sat_add(acc.free_bytes, acc.returned_bytes),
                        vram::sat_add(acc.charged_bytes, acc.pending_bytes)),
          acc.floor_bytes);
      free_pin = std::min(free_pin, phys_free);
      if (acc.cap_bytes.has_value()) {
        free_pin =
            std::min(free_pin, vram::sat_sub(*acc.cap_bytes, vram::sat_add(acc.owned_bytes, acc.pending_owned_bytes)));
      }
    }
    if (free_pin < min_ring) {
      const std::size_t need = min_ring - free_pin;
      std::size_t reclaim = 0u;
      std::size_t pop_count = 0u;
      while (reclaim < need && pop_count + 1u < tier1_slabs_.size()) {
        reclaim = vram::sat_add(reclaim, tier1_slabs_[tier1_slabs_.size() - 1u - pop_count]->pinned_bytes());
        ++pop_count;
      }
      if (reclaim >= need && pop_count > 0u) {
        const std::size_t keep = tier1_slabs_.size() - pop_count;
        tier1_slabs_.resize(keep);
        if (core::spill_tier1_from_slab(plan_, keep) && !tier1_partial_pin_) {
          tier1_partial_pin_ = true;
          perf::state().note("magi2_tier1_partial_pin", "tier1_slab_pin_exhausted");
        }
      }
    }
  }
  (void)uploader_->prepare_gpu();
}

void DitWeights::rebuild_stream_metadata() {
  const auto& pieces = impl_->pieces;
  std::vector<int> next_stream_indices(pieces.size(), -1);
  Pieces next_stream_pieces{};
  std::vector<std::vector<Tier2PostOp>> next_post_ops;
  std::vector<std::vector<std::byte>> next_converted;
  std::size_t next_post_scratch = 0u;
  bool next_has_post_upload = false;
  bool needs_uploader = false;
  std::size_t max_stream_bytes = 0u;

  for (std::size_t i = 0; i < pieces.size(); ++i) {
    const core::PiecePlacement& pl = plan_.pieces[i];
    if (pl.tier == core::ResidencyTier::vram) continue;
    const int sidx = static_cast<int>(next_stream_pieces.copies.size());
    next_stream_indices[i] = sidx;
    next_post_ops.emplace_back();
    max_stream_bytes = std::max(max_stream_bytes, pieces[i].bytes);
    if (pl.tier == core::ResidencyTier::host_pinned) {
      TELA_CHECK(pl.slab_index >= 0 && static_cast<std::size_t>(pl.slab_index) < tier1_slabs_.size(),
                 "magi2 weights: invalid Tier-1 slab index");
      const std::byte* src = tier1_slabs_[static_cast<std::size_t>(pl.slab_index)]->data() + pl.slab_offset_bytes;
      next_stream_pieces.copies.push_back({Copy{src, 0, pieces[i].bytes, nullptr}});
    } else {
      needs_uploader = true;
      next_stream_pieces.copies.push_back(
          build_tier2_piece_copies(pieces[i], next_post_ops.back(), next_converted, next_post_scratch));
      if (!next_post_ops.back().empty()) next_has_post_upload = true;
    }
  }
  next_stream_pieces.slot_bytes = max_stream_bytes;

  stream_indices_ = std::move(next_stream_indices);
  stream_pieces_ = std::move(next_stream_pieces);
  tier2_converted_ = std::move(next_converted);
  impl_->stream_post_ops = std::move(next_post_ops);
  post_upload_scratch_bytes_ = next_post_scratch;
  impl_->post_upload.ops = &impl_->stream_post_ops;
  impl_->post_upload.min_scratch_bytes = post_upload_scratch_bytes_;
  has_post_upload_ = next_has_post_upload;

  if (needs_uploader) {
    if (!uploader_) uploader_ = std::make_unique<PinnedUploader>("magi2_tier2_stream");
  } else if (uploader_) {
    uploader_->release_gpu();
    uploader_->release_staging();
    uploader_.reset();
  }
}

void DitWeights::realize_tiers(std::size_t weight_vram_target, const WeightBudgetConfig& budget,
                               cudaStream_t stream) {
  TELA_CHECK(impl_ != nullptr, "magi2 weights: realize called on empty DitWeights");
  if (budget.enable_tier1) {
    TELA_CHECK(max_piece_bytes_ <= opts_.slab_max_bytes,
               "magi2 weights: max_piece_bytes (" + std::to_string(max_piece_bytes_) + ") exceeds slab_max_bytes (" +
                   std::to_string(opts_.slab_max_bytes) + "); Tier-1 slab cliff prevented");
  }
  const gpu::DeviceGuard dg(opts_.device);
  ScopeGuard rollback([&] { release_vram(); });

  release_vram();
  opts_.budget = budget;

  const auto& pieces = impl_->pieces;
  std::vector<core::PieceSpec> specs(pieces.size());
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    specs[i] = core::PieceSpec{pieces[i].bytes, opts_.device};
  }

  std::size_t vram_budget = 0u;
  if (budget.allow_resident_weights) {
    vram_budget =
        budget.vram_cap_bytes > 0u ? std::min(weight_vram_target, budget.vram_cap_bytes) : weight_vram_target;
  }

  const std::size_t staging_reserve = PinnedUploader::staging_pin_bytes();
  const std::size_t base_headroom = std::max(opts_.pin_headroom_bytes, os::host_pin_headroom_bytes());
  const Tier1PinPlan pin_plan = compute_tier1_pin_budget(opts_.device, budget, base_headroom);

  core::TierPlanInput tin{};
  tin.vram_budget_bytes = vram_budget;
  tin.host_pin_budget_bytes = pin_plan.host_pin_budget;
  tin.staging_pin_reserve_bytes = vram::sat_sub(staging_reserve, pin_plan.unused_host_pin);
  tin.slab_max_bytes = opts_.slab_max_bytes;
  tin.max_slabs = opts_.max_slabs;
  tin.piece_align_bytes = k_align;
  tin.order = opts_.placement_order;
  core::TierPlan next_plan = core::plan_tiers(specs, tin);
  std::size_t stream_reserve = tier2_stream_pin_reserve(next_plan, pieces, staging_reserve);
  if (next_plan.disk_count >= 2 && pin_plan.host_pin_budget > 0u && stream_reserve > staging_reserve) {
    tin.staging_pin_reserve_bytes = vram::sat_sub(stream_reserve, pin_plan.unused_host_pin);
    next_plan = core::plan_tiers(specs, tin);
    stream_reserve = tier2_stream_pin_reserve(next_plan, pieces, staging_reserve);
  }
  plan_ = std::move(next_plan);

  vram_offsets_.assign(pieces.size(), std::numeric_limits<std::size_t>::max());
  stream_indices_.assign(pieces.size(), -1);

  const bool keep_uploader = (plan_.disk_count > 0);
  bool uploader_pinned_first = false;
  std::optional<PinnedUploader> temp_load_up;
  PinnedUploader* load_up = nullptr;
  if (keep_uploader) {
    if (!uploader_) uploader_ = std::make_unique<PinnedUploader>("magi2_tier2_stream");
    uploader_pinned_first = uploader_->prepare_gpu();
    load_up = uploader_.get();
  } else if (plan_.vram_bytes > 0 || !plan_.slabs.empty()) {
    temp_load_up.emplace("magi2_cold_load");
    load_up = &*temp_load_up;
  }

  if (plan_.vram_bytes > 0) {
    vram_heap_.reserve(plan_.vram_bytes);
    vram_heap_.grow(plan_.vram_bytes, 0, false);
    auto* vram_base = reinterpret_cast<std::byte*>(vram_heap_.base());
    std::size_t cursor = 0;
    std::vector<DevCopy> raw_vram_copies;
    std::vector<std::pair<int, std::size_t>> vram_piece_ids;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      if (plan_.pieces[i].tier != core::ResidencyTier::vram) continue;
      const std::size_t off = bump_align(cursor, pieces[i].bytes);
      vram_offsets_[i] = off;
      vram_piece_ids.emplace_back(static_cast<int>(i), off);
      for (const SliceCopy& sc : pieces[i].slices) {
        if (sc.dst_bytes == 0) continue;
        if (sc.op == CopyOp::raw && sc.interleave_inter == 0) {
          raw_vram_copies.push_back(DevCopy{vram_base + off + sc.dst_offset, slice_byte_source(sc, sc.dst_bytes)});
        }
      }
    }
    if (cursor > 0) CUDA_CHECK(cudaMemsetAsync(vram_base, 0, cursor, stream));
    if (!raw_vram_copies.empty()) load_up->upload_batch(raw_vram_copies, stream, true);

    std::vector<std::byte> conv_buf;
    std::vector<std::byte> slice_scratch;
    for (const auto& [pid, off] : vram_piece_ids) {
      for (const SliceCopy& sc : pieces[static_cast<std::size_t>(pid)].slices) {
        if (sc.dst_bytes == 0) continue;
        if (sc.op == CopyOp::raw && sc.interleave_inter == 0) continue;
        if (conv_buf.size() < sc.dst_bytes) conv_buf.resize(sc.dst_bytes);
        SliceCopy local = sc;
        local.dst_offset = 0;
        execute_slice_copy(local, conv_buf.data(), load_up, &slice_scratch);
        load_up->upload(vram_base + off + sc.dst_offset, conv_buf.data(), sc.dst_bytes, stream);
      }
    }
    load_up->drain();
    if (!keep_uploader && temp_load_up) temp_load_up->release_gpu();
  }

  const std::size_t slab_stream_headroom =
      uploader_pinned_first ? vram::sat_sub(stream_reserve, staging_reserve) : stream_reserve;
  const std::size_t slab_headroom =
      checked::add(base_headroom, checked::add(pin_plan.runtime_reserve, slab_stream_headroom));

  if (!plan_.slabs.empty()) {
    std::vector<std::vector<int>> slab_pieces(plan_.slabs.size());
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      const core::PiecePlacement& pl = plan_.pieces[i];
      if (pl.tier != core::ResidencyTier::host_pinned) continue;
      TELA_CHECK(pl.slab_index >= 0 && static_cast<std::size_t>(pl.slab_index) < plan_.slabs.size(),
                 "magi2 weights: invalid Tier-1 slab index");
      slab_pieces[static_cast<std::size_t>(pl.slab_index)].push_back(static_cast<int>(i));
    }

    tier1_slabs_.reserve(plan_.slabs.size());
    if (plan_.slabs.size() == 1u) {
      std::unique_ptr<Pinned> slab = try_pin_slab(plan_.slabs[0].bytes, slab_headroom);
      if (!slab) {
        if (core::spill_tier1_from_slab(plan_, 0)) {
          tier1_partial_pin_ = true;
          perf::state().note("magi2_tier1_partial_pin", "tier1_slab_pin_exhausted");
        }
      } else {
        std::byte* base = slab->data();
        tier1_slabs_.push_back(std::move(slab));
        std::vector<std::byte> slice_scratch;
        fill_tier1_slab_pieces(slab_pieces[0], plan_, pieces, base, *load_up, slice_scratch);
      }
    } else {
      struct FillJob {
        std::size_t slab_idx = 0;
        std::byte* base = nullptr;
      };
      std::mutex q_mu;
      std::condition_variable q_cv;
      std::deque<FillJob> queue;
      bool producer_done = false;
      std::atomic<bool> worker_failed{false};
      std::exception_ptr worker_err;

      std::thread fill_worker([&] {
        std::vector<std::byte> slice_scratch;
        for (;;) {
          FillJob job{};
          {
            std::unique_lock<std::mutex> lock(q_mu);
            q_cv.wait(lock, [&] { return !queue.empty() || producer_done; });
            if (queue.empty()) return;
            job = queue.front();
            queue.pop_front();
          }
          if (worker_failed.load(std::memory_order_acquire)) continue;
          try {
            fill_tier1_slab_pieces(slab_pieces[job.slab_idx], plan_, pieces, job.base, *load_up, slice_scratch);
          } catch (...) {
            std::lock_guard<std::mutex> lock(q_mu);
            if (!worker_err) worker_err = std::current_exception();
            worker_failed.store(true, std::memory_order_release);
          }
        }
      });

      auto finish_worker = [&]() noexcept {
        {
          std::lock_guard<std::mutex> lock(q_mu);
          producer_done = true;
        }
        q_cv.notify_one();
        if (fill_worker.joinable()) fill_worker.join();
      };
      ScopeGuard join_guard(finish_worker);

      std::size_t failed_slab = plan_.slabs.size();
      for (std::size_t s = 0; s < plan_.slabs.size(); ++s) {
        if (worker_failed.load(std::memory_order_acquire)) break;
        std::unique_ptr<Pinned> slab = try_pin_slab(plan_.slabs[s].bytes, slab_headroom);
        if (!slab) {
          failed_slab = s;
          break;
        }
        std::byte* base = slab->data();
        tier1_slabs_.push_back(std::move(slab));
        {
          std::lock_guard<std::mutex> lock(q_mu);
          queue.push_back(FillJob{s, base});
        }
        q_cv.notify_one();
      }

      finish_worker();
      join_guard.dismiss();
      if (worker_err) std::rethrow_exception(worker_err);
      if (failed_slab < plan_.slabs.size() && core::spill_tier1_from_slab(plan_, failed_slab)) {
        tier1_partial_pin_ = true;
        perf::state().note("magi2_tier1_partial_pin", "tier1_slab_pin_exhausted");
      }
    }
  }

  temp_load_up.reset();
  ensure_uploader_pinned_or_spill_tier1(uploader_pinned_first);
  rebuild_stream_metadata();

  compute_tier_layout_hash();
  last_vram_budget_ = vram_budget;
  ++realize_count_;
  rollback.dismiss();
}

bool DitWeights::try_incremental_demote(std::size_t weight_vram_target, const WeightBudgetConfig& budget,
                                        cudaStream_t stream) {
  if (realize_count_ == 0u || vram_heap_.is_fallback() || vram_heap_.is_parked()) return false;
  const WeightBudgetConfig& cur = opts_.budget;
  const bool structural_changed = cur.vram_cap_bytes != budget.vram_cap_bytes ||
                                  cur.allow_resident_weights != budget.allow_resident_weights ||
                                  cur.host_pin_budget_bytes != budget.host_pin_budget_bytes ||
                                  cur.enable_tier1 != budget.enable_tier1;
  if (structural_changed) return false;

  std::size_t new_vram_budget = 0u;
  if (budget.allow_resident_weights) {
    new_vram_budget =
        budget.vram_cap_bytes > 0u ? std::min(weight_vram_target, budget.vram_cap_bytes) : weight_vram_target;
  }
  const bool has_offloaded = (plan_.host_pinned_count > 0 || plan_.disk_count > 0);
  if (new_vram_budget > std::max(last_vram_budget_, plan_.vram_bytes) && has_offloaded) return false;
  if (budget.enable_tier1 && plan_.disk_count > 0 && budget.host_pin_reserve_bytes < cur.host_pin_reserve_bytes) {
    return false;
  }

  const auto& pieces = impl_->pieces;
  const std::size_t staging_reserve = PinnedUploader::staging_pin_bytes();
  const std::size_t base_headroom = std::max(opts_.pin_headroom_bytes, os::host_pin_headroom_bytes());
  const auto allowed_tier1_pin_bytes = [&]() -> std::size_t {
    const std::size_t owned_pin = vram::sat_add(tier1_pinned_bytes(), uploader_ ? uploader_->pinned_bytes() : 0u);
    const Tier1PinPlan pin = compute_tier1_pin_budget(opts_.device, budget, base_headroom, owned_pin);
    const std::size_t stream_reserve = tier2_stream_pin_reserve(plan_, pieces, staging_reserve);
    return vram::sat_sub(pin.host_pin_budget, vram::sat_sub(stream_reserve, pin.unused_host_pin));
  };

  const bool need_vram_shrink = (plan_.vram_bytes > new_vram_budget || vram_heap_.mapped_bytes() > new_vram_budget);
  const bool need_tier1_trim = (!tier1_slabs_.empty() && tier1_pinned_bytes() > allowed_tier1_pin_bytes());
  const bool uploader_ready = (plan_.disk_count == 0 || (uploader_ != nullptr && uploader_->ready()));
  if (!need_vram_shrink && !need_tier1_trim && uploader_ready) {
    opts_.budget = budget;
    last_vram_budget_ = new_vram_budget;
    return true;
  }

  const gpu::DeviceGuard dg(opts_.device);
  if (stream) gpu::drain_teardown(stream);
  if (uploader_) uploader_->clear_ra_slots();

  ScopeGuard rollback([&] { release_vram(); });

  if (need_vram_shrink) {
    std::vector<std::pair<std::size_t, std::size_t>> vram_tail;
    vram_tail.reserve(static_cast<std::size_t>(std::max(0, plan_.vram_count)));
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      if (plan_.pieces[i].tier == core::ResidencyTier::vram && pieces[i].bytes > 0u) {
        vram_tail.emplace_back(vram_offsets_[i], i);
      }
    }
    std::sort(vram_tail.begin(), vram_tail.end());

    while (!vram_tail.empty() && (plan_.vram_bytes > new_vram_budget || vram_heap_.mapped_bytes() > new_vram_budget)) {
      const std::size_t pid = vram_tail.back().second;
      vram_tail.pop_back();
      const std::size_t aligned = checked::round_up(pieces[pid].bytes, k_align);
      vram_offsets_[pid] = std::numeric_limits<std::size_t>::max();
      plan_.pieces[pid] = core::PiecePlacement{core::ResidencyTier::disk, -1, 0, opts_.device};
      plan_.vram_bytes = vram::sat_sub(plan_.vram_bytes, aligned);
      --plan_.vram_count;
      plan_.disk_bytes = checked::add(plan_.disk_bytes, aligned);
      ++plan_.disk_count;

      const std::size_t new_vram_end =
          vram_tail.empty()
              ? 0u
              : checked::add(vram_tail.back().first, checked::round_up(pieces[vram_tail.back().second].bytes, k_align));
      vram_heap_.shrink(new_vram_end);
    }
  }

  while (!tier1_slabs_.empty() && tier1_pinned_bytes() > allowed_tier1_pin_bytes()) {
    const std::size_t keep = tier1_slabs_.size() - 1u;
    tier1_slabs_.resize(keep);
    (void)core::spill_tier1_from_slab(plan_, keep);
  }

  ensure_uploader_pinned_or_spill_tier1(uploader_ != nullptr && uploader_->ready());
  rebuild_stream_metadata();

  opts_.budget = budget;
  last_vram_budget_ = new_vram_budget;
  compute_tier_layout_hash();
  rollback.dismiss();
  return true;
}

void DitWeights::compute_tier_layout_hash() noexcept {
  std::uint64_t h = weights_hash_;
  h = fnv1a_mix(h, static_cast<std::uint64_t>(plan_.vram_bytes));
  h = fnv1a_mix(h, static_cast<std::uint64_t>(plan_.host_pinned_bytes));
  h = fnv1a_mix(h, static_cast<std::uint64_t>(plan_.disk_bytes));
  for (std::size_t i = 0; i < plan_.pieces.size(); ++i) {
    const core::PiecePlacement& pl = plan_.pieces[i];
    h = fnv1a_mix(h, static_cast<std::uint64_t>(pl.tier));
    h = fnv1a_mix(h, static_cast<std::uint64_t>(pl.slab_index + 1));
    h = fnv1a_mix(h, static_cast<std::uint64_t>(pl.slab_offset_bytes));
    h = fnv1a_mix(h, static_cast<std::uint64_t>(vram_offsets_[i]));
  }
  tier_layout_hash_ = h;
}

bool DitWeights::rebudget(std::size_t weight_vram_target, const WeightBudgetConfig& budget, cudaStream_t stream) {
  TELA_CHECK(impl_ != nullptr, "magi2 weights: rebudget called on empty DitWeights");
  const std::uint64_t prev_hash = tier_layout_hash_;
  if (!try_incremental_demote(weight_vram_target, budget, stream)) {
    realize_tiers(weight_vram_target, budget, stream);
  }
  return tier_layout_hash_ != prev_hash;
}

void DitWeights::release_vram() noexcept {
  if (uploader_) {
    uploader_->drain();
    uploader_->release_gpu();
    uploader_->release_staging();
    uploader_.reset();
  }
  vram_heap_.release();
  tier1_slabs_.clear();
  tier2_converted_.clear();
  stream_pieces_ = {};
  if (impl_) {
    impl_->stream_post_ops.clear();
    impl_->post_upload.min_scratch_bytes = 0;
  }
  post_upload_scratch_bytes_ = 0;
  last_vram_budget_ = 0;
  vram_offsets_.clear();
  stream_indices_.clear();
  plan_ = {};
  tier1_partial_pin_ = false;
  has_post_upload_ = false;
  tier_layout_hash_ = 0;
}

void DitWeights::release_all() noexcept {
  release_vram();
  impl_.reset();
  layers_.clear();
  piece_bytes_table_.clear();
  max_piece_bytes_ = 0;
  upload_scratch_bytes_ = 0;
  weights_hash_ = 0;
  realize_count_ = 0;
}

PieceSummary DitWeights::summary() const noexcept {
  PieceSummary s{};
  if (!impl_) return s;
  s.total_pieces = static_cast<int>(impl_->pieces.size());
  s.vram_pieces = plan_.vram_count;
  s.tier1_pieces = plan_.host_pinned_count;
  s.tier2_pieces = plan_.disk_count;
  s.vram_bytes = plan_.vram_bytes;
  s.tier1_bytes = plan_.host_pinned_bytes;
  s.tier2_bytes = plan_.disk_bytes;
  s.tier1_slabs = static_cast<int>(tier1_slabs_.size());
  s.tier1_partial_pin = tier1_partial_pin_;
  s.max_streamed_piece_bytes = stream_pieces_.slot_bytes;
  for (const PiecePlan& pp : impl_->pieces) {
    s.max_piece_bytes = std::max(s.max_piece_bytes, pp.bytes);
  }
  return s;
}

int DitWeights::piece_count() const noexcept { return impl_ ? static_cast<int>(impl_->pieces.size()) : 0; }

const LayerPieces& DitWeights::layer_pieces(int layer) const {
  TELA_CHECK(layer >= 0 && static_cast<std::size_t>(layer) < layers_.size(), "magi2 weights: layer index out of range");
  return layers_[static_cast<std::size_t>(layer)];
}

std::size_t DitWeights::piece_bytes(int piece) const {
  TELA_CHECK(impl_ && piece >= 0 && static_cast<std::size_t>(piece) < impl_->pieces.size(),
             "magi2 weights: piece index out of range");
  return impl_->pieces[static_cast<std::size_t>(piece)].bytes;
}

// dead-wiring-ok: test-api
core::ResidencyTier DitWeights::piece_tier(int piece) const {
  TELA_CHECK(piece >= 0 && static_cast<std::size_t>(piece) < plan_.pieces.size(),
             "magi2 weights: piece index out of range");
  return plan_.pieces[static_cast<std::size_t>(piece)].tier;
}

const std::byte* DitWeights::resident_ptr(int piece) const noexcept {
  if (piece < 0 || static_cast<std::size_t>(piece) >= vram_offsets_.size()) return nullptr;
  const std::size_t off = vram_offsets_[static_cast<std::size_t>(piece)];
  if (off == std::numeric_limits<std::size_t>::max() || vram_heap_.base() == nullptr) return nullptr;
  return reinterpret_cast<const std::byte*>(vram_heap_.base()) + off;
}

int DitWeights::stream_index(int piece) const noexcept {
  if (piece < 0 || static_cast<std::size_t>(piece) >= stream_indices_.size()) return -1;
  return stream_indices_[static_cast<std::size_t>(piece)];
}

std::size_t DitWeights::tier1_pinned_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& slab : tier1_slabs_) {
    if (slab) total += slab->pinned_bytes();
  }
  return total;
}

const RingPostUpload* DitWeights::post_upload() const noexcept {
  return (impl_ && has_post_upload_) ? &impl_->post_upload : nullptr;
}

// dead-wiring-ok: test-api
std::size_t DitWeights::tier2_converted_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& buf : tier2_converted_) total += buf.size();
  return total;
}

AdapterWeights DitWeights::bind_adapters(const std::byte* adapter_dev) const {
  TELA_CHECK(impl_ != nullptr && adapter_dev != nullptr, "magi2 weights: bind_adapters null pointer");
  const AdapterLayout& a = impl_->adapters;
  return AdapterWeights{
      reinterpret_cast<const float*>(adapter_dev + a.video_w.offset),
      reinterpret_cast<const float*>(adapter_dev + a.video_b.offset),
      reinterpret_cast<const float*>(adapter_dev + a.audio_w.offset),
      reinterpret_cast<const float*>(adapter_dev + a.audio_b.offset),
      reinterpret_cast<const float*>(adapter_dev + a.text_w.offset),
      reinterpret_cast<const float*>(adapter_dev + a.text_b.offset),
      reinterpret_cast<const float*>(adapter_dev + a.final_video_w.offset),
      reinterpret_cast<const float*>(adapter_dev + a.final_audio_w.offset),
  };
}

LayerAttnWeights DitWeights::bind_layer_attn(int layer, const std::byte* attn_dev) const {
  TELA_CHECK(impl_ != nullptr && attn_dev != nullptr && layer >= 0 && layer < cfg_.num_layers,
             "magi2 weights: bind_layer_attn invalid args");
  const LayerLayout& ll = impl_->layer_layouts[static_cast<std::size_t>(layer)];
  LayerAttnWeights out{};
  out.pre_norm = reinterpret_cast<const float*>(attn_dev + ll.attn_pre_norm.offset);
  out.linear_g = reinterpret_cast<const float*>(attn_dev + ll.attn_linear_g.offset);
  out.q_norm = reinterpret_cast<const float*>(attn_dev + ll.attn_q_norm.offset);
  out.k_norm = reinterpret_cast<const float*>(attn_dev + ll.attn_k_norm.offset);
  out.sinks = reinterpret_cast<const float*>(attn_dev + ll.attn_sinks.offset);
  out.mhc_attn_proj = reinterpret_cast<const float*>(attn_dev + ll.mhc_attn_proj.offset);
  out.mhc_attn_bias = reinterpret_cast<const float*>(attn_dev + ll.mhc_attn_bias.offset);
  out.mhc_mlp_proj = reinterpret_cast<const float*>(attn_dev + ll.mhc_mlp_proj.offset);
  out.mhc_mlp_bias = reinterpret_cast<const float*>(attn_dev + ll.mhc_mlp_bias.offset);
  out.linear_qkv = bind_dense_slot(ll.linear_qkv, attn_dev);
  out.linear_proj = bind_dense_slot(ll.linear_proj, attn_dev);
  return out;
}

LayerDenseMlpWeights DitWeights::bind_layer_mlp(int layer, const std::byte* mlp_dev, const std::byte* down_dev) const {
  TELA_CHECK(impl_ != nullptr && mlp_dev != nullptr && layer >= 0 && layer < cfg_.num_layers,
             "magi2 weights: bind_layer_mlp invalid args");
  const LayerLayout& ll = impl_->layer_layouts[static_cast<std::size_t>(layer)];
  const std::byte* dn_base = down_dev ? down_dev : mlp_dev;
  LayerDenseMlpWeights out{};
  out.pre_norm = reinterpret_cast<const float*>(mlp_dev + ll.mlp_pre_norm.offset);
  if (!cfg_.is_moe_layer(layer)) {
    out.gate_up_proj = bind_dense_slot(ll.gate_up_proj, mlp_dev);
    out.down_proj = bind_dense_slot(ll.down_proj, dn_base);
  } else {
    out.split_linear = bind_dense_slot(ll.split_linear, mlp_dev);
    out.merge_linear = bind_dense_slot(ll.merge_linear, mlp_dev);
    out.shared_gate_up_proj = bind_dense_slot(ll.shared_gate_up_proj, mlp_dev);
    out.shared_down_proj = bind_dense_slot(ll.shared_down_proj, mlp_dev);
    out.modality_gate_up_proj = bind_dense_slot(ll.modality_gate_up_proj, mlp_dev);
    out.modality_down_proj = bind_dense_slot(ll.modality_down_proj, mlp_dev);
    out.router_weight = reinterpret_cast<const float*>(mlp_dev + ll.router_weight.offset);
    out.router_expert_bias = reinterpret_cast<const float*>(mlp_dev + ll.router_expert_bias.offset);
  }
  return out;
}

PieceSpan DitWeights::merge_linear_span(int layer) const {
  TELA_CHECK(impl_ != nullptr && layer >= 0 && layer < cfg_.num_layers && cfg_.is_moe_layer(layer),
             "magi2 weights: merge_linear_span requires MoE layer");
  return impl_->layer_layouts[static_cast<std::size_t>(layer)].merge_linear_span;
}

linear::ext::Weight DitWeights::bind_layer_merge_linear(int layer, const std::byte* merge_span_base) const {
  TELA_CHECK(impl_ != nullptr && merge_span_base != nullptr && layer >= 0 && layer < cfg_.num_layers &&
                 cfg_.is_moe_layer(layer),
             "magi2 weights: bind_layer_merge_linear invalid args");
  const LayerLayout& ll = impl_->layer_layouts[static_cast<std::size_t>(layer)];
  return bind_dense_slot(ll.merge_linear, merge_span_base, ll.merge_linear_span.offset_bytes);
}

MoeHeadWeights DitWeights::bind_moe_head(int layer, int head, const std::byte* w13_dev, const std::byte* w2_dev) const {
  TELA_CHECK(impl_ != nullptr && w13_dev != nullptr && layer >= 0 && layer < cfg_.num_layers &&
                 cfg_.is_moe_layer(layer) && head >= 0 && head < cfg_.moe_heads,
             "magi2 weights: bind_moe_head invalid args");
  const LayerLayout& ll = impl_->layer_layouts[static_cast<std::size_t>(layer)];
  const std::byte* w2_base = w2_dev ? w2_dev : w13_dev;
  return bind_moe_slots(ll.moe_w13[static_cast<std::size_t>(head)], ll.moe_w2[static_cast<std::size_t>(head)], w13_dev,
                        w2_base);
}

}  // namespace tela::models::magi2
