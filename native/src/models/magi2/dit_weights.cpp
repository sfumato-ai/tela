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
#include "kernels/linear/convrot.h"
#include "models/common/quant_meta.h"
#include "models/common/quantize.h"
#include "seppia/core/convert.h"
#include "seppia/weights/tile_layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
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
  int rows = 0;
  int cols = 0;
  float scalar_f32 = 0.0f;
};

struct PiecePlan {
  std::size_t bytes = 0;
  std::vector<SliceCopy> slices;
  bool shared_across_ranks = true;
};

struct VecSlot {
  std::size_t offset = 0;
  std::size_t count = 0;
};

struct DenseSlot {
  bool is_asym_w4a8 = false;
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

void read_slice_bytes(const SliceCopy& sc, void* dst, std::size_t n) {
  if (n == 0) return;
  if (sc.file) {
    sc.file->read_cached(sc.file_offset, dst, n);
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

void execute_slice_copy(const SliceCopy& sc, std::byte* piece_dst) {
  std::byte* dst = piece_dst + sc.dst_offset;
  switch (sc.op) {
    case CopyOp::raw:
      read_slice_bytes(sc, dst, sc.dst_bytes);
      return;

    case CopyOp::broadcast_f32: {
      auto* out = reinterpret_cast<float*>(dst);
      const std::size_t count = sc.dst_bytes / sizeof(float);
      std::fill(out, out + count, sc.scalar_f32);
      return;
    }

    case CopyOp::cast_to_f32: {
      std::vector<std::byte> tmp(sc.src_bytes);
      read_slice_bytes(sc, tmp.data(), tmp.size());
      auto* out = reinterpret_cast<float*>(dst);
      const std::size_t n = sc.dst_bytes / sizeof(float);
      if (sc.src_dtype == Dtype::bf16) {
        const auto* src16 = reinterpret_cast<const std::uint16_t*>(tmp.data());
        for (std::size_t i = 0; i < n; ++i) out[i] = bf16::to_f32(src16[i]);
      } else if (sc.src_dtype == Dtype::f16) {
        const auto* src16 = reinterpret_cast<const std::uint16_t*>(tmp.data());
        for (std::size_t i = 0; i < n; ++i) out[i] = seppia::f16_to_f32(src16[i]);
      } else if (sc.src_dtype == Dtype::f32) {
        std::memcpy(out, tmp.data(), sc.dst_bytes);
      } else {
        throw std::runtime_error("magi2 weights: unsupported cast_to_f32 source dtype");
      }
      return;
    }

    case CopyOp::cast_to_bf16: {
      std::vector<std::byte> tmp(sc.src_bytes);
      read_slice_bytes(sc, tmp.data(), tmp.size());
      auto* out = reinterpret_cast<std::uint16_t*>(dst);
      const std::size_t n = sc.dst_bytes / sizeof(std::uint16_t);
      if (sc.src_dtype == Dtype::f32) {
        const auto* src32 = reinterpret_cast<const float*>(tmp.data());
        for (std::size_t i = 0; i < n; ++i) out[i] = bf16::from_f32(src32[i]);
      } else if (sc.src_dtype == Dtype::f16) {
        const auto* src16 = reinterpret_cast<const std::uint16_t*>(tmp.data());
        for (std::size_t i = 0; i < n; ++i) out[i] = bf16::from_f32(seppia::f16_to_f32(src16[i]));
      } else if (sc.src_dtype == Dtype::bf16) {
        std::memcpy(out, tmp.data(), sc.dst_bytes);
      } else {
        throw std::runtime_error("magi2 weights: unsupported cast_to_bf16 source dtype");
      }
      return;
    }

    case CopyOp::nvfp4_comfy_codes: {
      read_slice_bytes(sc, dst, sc.dst_bytes);
      auto* bytes = reinterpret_cast<std::uint8_t*>(dst);
      for (std::size_t i = 0; i < sc.dst_bytes; ++i) {
        const std::uint8_t b = bytes[i];
        bytes[i] = static_cast<std::uint8_t>((b >> 4) | (b << 4));
      }
      return;
    }

    case CopyOp::nvfp4_comfy_scales: {
      std::vector<std::uint8_t> tmp(sc.src_bytes);
      read_slice_bytes(sc, tmp.data(), tmp.size());
      auto* out = reinterpret_cast<std::uint8_t*>(dst);
      const int scale_cols = sc.cols / 16;
      const std::size_t plane_bytes = static_cast<std::size_t>(sc.rows) * static_cast<std::size_t>(scale_cols);
      TELA_CHECK(plane_bytes > 0 && (sc.dst_bytes % plane_bytes) == 0, "magi2 weights: NVFP4 scale plane mismatch");
      const std::size_t planes = sc.dst_bytes / plane_bytes;
      for (std::size_t p = 0; p < planes; ++p) {
        unswizzle_nvfp4_scales_128x4(tmp.data() + p * plane_bytes, out + p * plane_bytes, sc.rows, scale_cols);
      }
      return;
    }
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

DenseSlot add_dense_st(const Safetensors& st, std::string_view stem, int rows, int cols, PiecePlan& piece) {
  const std::string base(stem);
  const std::string trellis_key = base + ".trellis";
  DenseSlot slot{};
  slot.rows = rows;
  slot.cols = cols;

  if (st.has(trellis_key)) {
    const int bits = checkpoint::validate_exl3_module(st, stem);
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
  const bool is_asym = st.has(base + ".weight_codebook") || (spec && spec->format == "asym_w4a8_int8");

  if (is_asym) {
    TELA_CHECK(w.dtype == Dtype::i8 || w.dtype == Dtype::u8,
               "magi2 weights: asym_w4a8 expected I8/U8 codes for " + wkey);
    TELA_CHECK(w.shape[0] == rows && w.shape[1] * 2 == cols, "magi2 weights: asym_w4a8 shape mismatch for " + wkey);
    const int gs = (spec && spec->group_size > 0) ? spec->group_size : linear::asym_w4a8::k_default_group_size;
    const int cg = (spec && spec->convrot.value_or(spec->convrot_groupsize > 0)) ? spec->convrot_groupsize : 0;
    const TensorView& cb = st.at(base + ".weight_codebook");
    const TensorView& sch = st.at(base + ".weight_s_channel");
    const TensorView& srel = st.at(base + ".weight_s_rel");
    TELA_CHECK(cb.shape.size() == 1 && cb.shape[0] == linear::asym_w4a8::k_codebook_size,
               "magi2 weights: asym_w4a8 codebook must be [16] for " + base);
    TELA_CHECK(srel.dtype == Dtype::f8_e4m3 && srel.shape.size() == 2 && srel.shape[0] == rows &&
                   srel.shape[1] == cols / gs,
               "magi2 weights: asym_w4a8 s_rel shape mismatch for " + base);
    slot.is_asym_w4a8 = true;
    slot.group_size = gs;
    slot.convrot_groupsize = cg;
    slot.data_offset = bump_align(piece.bytes, w.bytes);
    piece.slices.push_back(make_st_slice(st, w, 0, w.bytes, CopyOp::raw, slot.data_offset, w.bytes));
    const std::size_t cb_bytes = std::size_t(linear::asym_w4a8::k_codebook_size) * sizeof(float);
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
                                     int experts_per_head, int rows, int cols, PiecePlan& piece) {
  const std::string base(stem);
  const int total_experts = total_heads * experts_per_head;
  const std::string trellis_key = base + ".trellis";
  MoeMatrixSlot slot{};
  slot.rows = rows;
  slot.cols = cols;

  if (st.has(trellis_key)) {
    const int bits = checkpoint::validate_exl3_module(st, stem);
    const TensorView& tr = st.at(trellis_key);
    const TensorView& suh = st.at(base + ".suh");
    const TensorView& svh = st.at(base + ".svh");
    TELA_CHECK(tr.shape.size() == 4 && tr.shape[0] == total_experts && tr.shape[1] * 16 == cols &&
                   tr.shape[2] * 16 == rows,
               "magi2 weights: EXL3 MoE trellis shape mismatch for " + trellis_key);
    const std::size_t tr_head_bytes = tr.bytes / static_cast<std::size_t>(total_heads);
    const std::size_t tr_head_off = static_cast<std::size_t>(head_idx) * tr_head_bytes;
    slot.format = sw::QuantFormat::exl3;
    slot.exl3_bits = static_cast<std::uint8_t>(bits);
    slot.data_offset = bump_align(piece.bytes, tr_head_bytes);
    piece.slices.push_back(
        make_st_slice(st, tr, tr_head_off, tr_head_bytes, CopyOp::raw, slot.data_offset, tr_head_bytes));

    slot.has_scales = true;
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

    const std::size_t svh_head_bytes = svh.bytes / static_cast<std::size_t>(total_heads);
    const std::size_t svh_head_off = static_cast<std::size_t>(head_idx) * svh_head_bytes;
    slot.has_svh = true;
    slot.svh_offset = bump_align(piece.bytes, svh_head_bytes);
    piece.slices.push_back(
        make_st_slice(st, svh, svh_head_off, svh_head_bytes, CopyOp::raw, slot.svh_offset, svh_head_bytes));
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
  const bool is_asym = st.has(base + ".weight_codebook") || (spec && spec->format == "asym_w4a8_int8");

  if (is_asym) {
    TELA_CHECK(w.dtype == Dtype::i8 || w.dtype == Dtype::u8,
               "magi2 weights: MoE asym_w4a8 expected I8/U8 codes for " + wkey);
    TELA_CHECK(w.shape[1] == rows && w.shape[2] * 2 == cols, "magi2 weights: MoE asym_w4a8 shape mismatch for " + wkey);
    const int gs = (spec && spec->group_size > 0) ? spec->group_size : linear::asym_w4a8::k_default_group_size;
    const int cg = (spec && spec->convrot.value_or(spec->convrot_groupsize > 0)) ? spec->convrot_groupsize : 0;
    const TensorView& cb = st.at(base + ".weight_codebook");
    const TensorView& sch = st.at(base + ".weight_s_channel");
    const TensorView& srel = st.at(base + ".weight_s_rel");
    TELA_CHECK(cb.shape.size() == 1 && cb.shape[0] == linear::asym_w4a8::k_codebook_size,
               "magi2 weights: MoE asym_w4a8 codebook must be [16] for " + base);
    const std::span<const std::int64_t> sch_dims = shape_without_trailing_ones(sch.shape);
    TELA_CHECK(sch_dims.size() == 2 && sch_dims[0] == total_experts && sch_dims[1] == rows,
               "magi2 weights: MoE asym_w4a8 s_channel shape mismatch for " + base);
    TELA_CHECK(srel.dtype == Dtype::f8_e4m3 && srel.shape.size() == 3 && srel.shape[0] == total_experts &&
                   srel.shape[1] == rows && srel.shape[2] == cols / gs,
               "magi2 weights: MoE asym_w4a8 s_rel shape mismatch for " + base);
    slot.is_asym_w4a8 = true;
    slot.group_size = gs;
    slot.convrot_groupsize = cg;
    slot.data_offset = bump_align(piece.bytes, w_head_bytes);
    piece.slices.push_back(make_st_slice(st, w, w_head_off, w_head_bytes, CopyOp::raw, slot.data_offset, w_head_bytes));

    const std::size_t cb_bytes = std::size_t(linear::asym_w4a8::k_codebook_size) * sizeof(float);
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
      const std::span<const std::int64_t> sc_dims = shape_without_trailing_ones(sc.shape);
      TELA_CHECK(sc_dims.size() == 2 && sc_dims[0] == total_experts && sc_dims[1] == rows,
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
    piece.slices.push_back(make_st_slice(st, w, w_head_off, w_head_bytes,
                                         native_layout ? CopyOp::raw : CopyOp::nvfp4_comfy_codes, slot.data_offset,
                                         w_head_bytes));

    const std::size_t sc_head_bytes = sc.bytes / static_cast<std::size_t>(total_heads);
    const std::size_t sc_head_off = static_cast<std::size_t>(head_idx) * sc_head_bytes;
    slot.scale_offset = bump_align(piece.bytes, sc_head_bytes);
    slot.has_scales = true;
    SliceCopy sc_copy =
        make_st_slice(st, sc, sc_head_off, sc_head_bytes, comfy_tiled ? CopyOp::nvfp4_comfy_scales : CopyOp::raw,
                      slot.scale_offset, sc_head_bytes);
    sc_copy.rows = rows;
    sc_copy.cols = cols;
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
      const std::span<const std::int64_t> sc_dims = shape_without_trailing_ones(sc.shape);
      if (sc_dims.size() == 2 && sc_dims[0] == total_experts && sc_dims[1] == rows) {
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

linear::ext::Weight bind_dense_slot(const DenseSlot& slot, const std::byte* base) noexcept {
  linear::ext::Weight out{};
  out.convrot_groupsize = slot.convrot_groupsize;
  if (slot.is_asym_w4a8) {
    out.is_asym_w4a8 = true;
    out.asym.codes = reinterpret_cast<const std::uint8_t*>(base + slot.data_offset);
    out.asym.codebook = reinterpret_cast<const float*>(base + slot.codebook_offset);
    out.asym.s_channel = reinterpret_cast<const float*>(base + slot.s_channel_offset);
    out.asym.s_rel = reinterpret_cast<const std::uint8_t*>(base + slot.s_rel_offset);
    out.asym.rows = slot.rows;
    out.asym.cols = slot.cols;
    out.asym.group_size = slot.group_size;
    out.asym.convrot_groupsize = slot.convrot_groupsize;
    return out;
  }
  sw::Dense& d = out.dense;
  d.data = base + slot.data_offset;
  d.scales = slot.has_scales ? (base + slot.scale_offset) : nullptr;
  d.zeros = slot.has_zeros ? (base + slot.zero_offset) : nullptr;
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
                              const std::byte* w2_base) noexcept {
  MoeHeadWeights out{};
  out.w13_convrot_groupsize = w13.convrot_groupsize;
  out.w2_convrot_groupsize = w2.convrot_groupsize;

  kernels::moe::AllQuantExpert& aq = out.expert;
  aq.w13_is_asym_w4a8 = w13.is_asym_w4a8;
  aq.w2_is_asym_w4a8 = w2.is_asym_w4a8;

  if (w13.is_asym_w4a8) {
    aq.asym.w13_codes = reinterpret_cast<const std::uint8_t*>(w13_base + w13.data_offset);
    aq.asym.w13_codebook = reinterpret_cast<const float*>(w13_base + w13.codebook_offset);
    aq.asym.w13_s_channel = reinterpret_cast<const float*>(w13_base + w13.s_channel_offset);
    aq.asym.w13_s_rel = reinterpret_cast<const std::uint8_t*>(w13_base + w13.s_rel_offset);
    aq.asym.group_size = w13.group_size;
    aq.asym.convrot_groupsize = w13.convrot_groupsize;
    aq.asym.codebook_per_expert = false;
    aq.asym.gate_up = sw::GateUpLayout::split;
  } else {
    aq.seppia.w13 = w13_base + w13.data_offset;
    aq.seppia.w13_scale = w13.has_scales ? (w13_base + w13.scale_offset) : nullptr;
    aq.seppia.w13_factor = w13.has_factor ? reinterpret_cast<const float*>(w13_base + w13.factor_offset) : nullptr;
    aq.seppia.w13_svh = w13.has_svh ? (w13_base + w13.svh_offset) : nullptr;
    aq.seppia.w13_format = w13.format;
    aq.seppia.w13_layout = sw::ExpertLayout::row_major;
    aq.seppia.gate_up = sw::GateUpLayout::split;
    aq.seppia.exl3_w13_bits = w13.exl3_bits;
    if (w13.format == sw::QuantFormat::exl3) {
      aq.seppia.exl3_codebook = static_cast<std::uint8_t>(sw::Exl3Codebook::mcg);
      if (w13.exl3_shared_suh) aq.seppia.exl3_flags |= sw::k_exl3_flag_shared_w13_suh;
    }
  }

  if (w2.is_asym_w4a8) {
    aq.asym.w2_codes = reinterpret_cast<const std::uint8_t*>(w2_base + w2.data_offset);
    aq.asym.w2_codebook = reinterpret_cast<const float*>(w2_base + w2.codebook_offset);
    aq.asym.w2_s_channel = reinterpret_cast<const float*>(w2_base + w2.s_channel_offset);
    aq.asym.w2_s_rel = reinterpret_cast<const std::uint8_t*>(w2_base + w2.s_rel_offset);
    if (!w13.is_asym_w4a8) {
      aq.asym.group_size = w2.group_size;
      aq.asym.convrot_groupsize = w2.convrot_groupsize;
      aq.asym.codebook_per_expert = false;
      aq.asym.gate_up = sw::GateUpLayout::split;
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
    }
  }

  return out;
}

}  // namespace

struct SharedResidentStage::Impl {
  explicit Impl(int count) : participants(count) {}

  void rethrow_if_failed(std::unique_lock<std::mutex>& lock) {
    if (!error) return;
    const std::exception_ptr pending = error;
    lock.unlock();
    std::rethrow_exception(pending);
  }

  const int participants = 0;
  std::mutex mu;
  std::condition_variable cv;
  int entered = 0;
  bool preparing = false;
  std::unique_ptr<Pinned> buffer;
  std::size_t capacity = 0;
  std::exception_ptr error;
  std::size_t current_seq = 0;
  bool staging = false;
  bool ready = false;
  int copies_done = 0;
  int registered = 0;
  bool common_ready = false;
  std::vector<std::vector<std::size_t>> plans;
  std::vector<std::size_t> common;
};

namespace {
thread_local SharedResidentStage* g_shared_resident_stage = nullptr;
thread_local std::shared_ptr<const checkpoint::Meta> g_thread_checkpoint_meta;
}

SharedResidentStage* SharedResidentStage::current() noexcept { return g_shared_resident_stage; }

void set_thread_checkpoint_meta(std::shared_ptr<const checkpoint::Meta> meta) noexcept {
  g_thread_checkpoint_meta = std::move(meta);
}

SharedResidentStage::Participant::Participant(SharedResidentStage& stage, int rank)
    : stage_(&stage), rank_(rank), uncaught_(std::uncaught_exceptions()) {
  previous_ = current();
  g_shared_resident_stage = stage_;
  stage_->enter();
}

SharedResidentStage::Participant::~Participant() noexcept {
  g_shared_resident_stage = previous_;
  if (stage_) stage_->leave(rank_, std::uncaught_exceptions() > uncaught_);
}

SharedResidentStage::SharedResidentStage(int participants)
    : impl_(std::make_unique<Impl>(std::max(participants, 1))) {}

SharedResidentStage::~SharedResidentStage() noexcept = default;

void SharedResidentStage::enter() noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu);
  ++impl_->entered;
  impl_->cv.notify_all();
}

void SharedResidentStage::leave(int rank, bool failed) noexcept {
  std::lock_guard<std::mutex> lock(impl_->mu);
  if (failed && !impl_->error) {
    impl_->error = std::make_exception_ptr(
        std::runtime_error("magi2 shared resident stage participant " + std::to_string(rank) + " failed"));
  }
  impl_->cv.notify_all();
}

void SharedResidentStage::prepare(std::size_t bytes) {
  Impl& im = *impl_;
  std::unique_lock<std::mutex> lock(im.mu);
  im.cv.wait(lock, [&] { return im.entered >= im.participants || im.error != nullptr; });
  im.rethrow_if_failed(lock);
  im.cv.wait(lock, [&] { return !im.preparing || im.error != nullptr; });
  im.rethrow_if_failed(lock);
  if (im.capacity >= bytes) return;

  im.preparing = true;
  lock.unlock();
  std::unique_ptr<Pinned> buffer;
  try {
    buffer = Pinned::unpinned(bytes);
    if (!buffer->pin(0, bytes, os::host_pin_headroom_bytes(), "magi2_shared_stage")) {
      perf::state().note("magi2_shared_stage_unpinned", "pin_failed");
    }
  } catch (...) {
    lock.lock();
    im.error = std::current_exception();
    im.preparing = false;
    im.cv.notify_all();
    lock.unlock();
    throw;
  }
  lock.lock();
  if (im.error) {
    im.preparing = false;
    im.cv.notify_all();
    im.rethrow_if_failed(lock);
  }
  im.buffer = std::move(buffer);
  im.capacity = bytes;
  im.preparing = false;
  im.cv.notify_all();
}

std::vector<std::size_t> SharedResidentStage::register_plan(int rank, std::vector<std::size_t> shared_pieces) {
  Impl& im = *impl_;
  std::unique_lock<std::mutex> lock(im.mu);
  im.cv.wait(lock, [&] { return im.entered >= im.participants || im.error != nullptr; });
  im.rethrow_if_failed(lock);
  if (rank < 0 || rank >= im.participants) {
    im.error = std::make_exception_ptr(std::runtime_error("magi2 shared resident stage invalid rank"));
    im.cv.notify_all();
    im.rethrow_if_failed(lock);
  }
  if (im.plans.empty()) im.plans.resize(static_cast<std::size_t>(im.participants));
  if (!im.plans[static_cast<std::size_t>(rank)].empty()) {
    im.error = std::make_exception_ptr(std::runtime_error("magi2 shared resident stage duplicate plan"));
    im.cv.notify_all();
    im.rethrow_if_failed(lock);
  }
  std::sort(shared_pieces.begin(), shared_pieces.end());
  im.plans[static_cast<std::size_t>(rank)] = std::move(shared_pieces);
  ++im.registered;
  im.cv.notify_all();
  im.cv.wait(lock, [&] { return im.registered >= im.participants || im.error != nullptr; });
  im.rethrow_if_failed(lock);
  if (!im.common_ready) {
    std::vector<std::size_t> common = im.plans.front();
    for (int r = 1; r < im.participants && !common.empty(); ++r) {
      const auto& other = im.plans[static_cast<std::size_t>(r)];
      std::vector<std::size_t> next;
      next.reserve(std::min(common.size(), other.size()));
      std::set_intersection(common.begin(), common.end(), other.begin(), other.end(), std::back_inserter(next));
      common = std::move(next);
    }
    im.common = std::move(common);
    im.common_ready = true;
    im.cv.notify_all();
  }
  return im.common;
}

void SharedResidentStage::upload(std::size_t seq, std::size_t bytes, const StageFn& stage_fn, void* dst_dev,
                                 cudaStream_t stream) {
  Impl& im = *impl_;
  std::unique_lock<std::mutex> lock(im.mu);
  im.cv.wait(lock, [&] { return im.entered >= im.participants || im.error != nullptr; });
  im.rethrow_if_failed(lock);
  im.cv.wait(lock, [&] { return im.current_seq >= seq || im.error != nullptr; });
  im.rethrow_if_failed(lock);
  if (im.current_seq != seq) {
    throw std::runtime_error("magi2 shared resident stage sequence mismatch: seq=" + std::to_string(seq) +
                             " current=" + std::to_string(im.current_seq) + " entered=" + std::to_string(im.entered) +
                             " common=" + std::to_string(im.common.size()));
  }
  TELA_CHECK(im.buffer != nullptr && bytes <= im.capacity, "magi2 shared resident stage buffer is not prepared");

  if (!im.staging && !im.ready) {
    im.staging = true;
    lock.unlock();
    try {
      stage_fn(im.buffer->data());
    } catch (...) {
      lock.lock();
      im.error = std::current_exception();
      im.staging = false;
      im.cv.notify_all();
      lock.unlock();
      throw;
    }
    lock.lock();
    if (im.error) {
      im.staging = false;
      im.cv.notify_all();
      im.rethrow_if_failed(lock);
    }
    im.staging = false;
    im.ready = true;
    im.cv.notify_all();
  } else {
    im.cv.wait(lock, [&] { return im.ready || im.error != nullptr; });
    im.rethrow_if_failed(lock);
  }

  std::byte* const src = im.buffer->data();
  lock.unlock();
  CUDA_CHECK(cudaMemcpyAsync(dst_dev, src, bytes, cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);

  lock.lock();
  ++im.copies_done;
  const int active = im.entered;
  if (active <= 0) {
    im.error = std::make_exception_ptr(std::runtime_error("magi2 shared resident stage has no active participants"));
    im.cv.notify_all();
    im.rethrow_if_failed(lock);
  }
  if (im.copies_done >= active) {
    ++im.current_seq;
    im.staging = false;
    im.ready = false;
    im.copies_done = 0;
  }
  im.cv.notify_all();
  im.cv.wait(lock, [&] { return im.current_seq > seq || im.error != nullptr; });
  im.rethrow_if_failed(lock);
}

struct DitWeights::Impl {
  Impl(fs::path p, std::shared_ptr<const checkpoint::Meta> m) : checkpoint_path(std::move(p)), meta(std::move(m)) {}
  fs::path checkpoint_path;
  std::shared_ptr<const checkpoint::Meta> meta;
  AdapterLayout adapters{};
  std::vector<LayerLayout> layer_layouts;
  std::vector<PiecePlan> pieces;
};

DitWeights::DitWeights() = default;
DitWeights::~DitWeights() noexcept { release_all(); }
DitWeights::DitWeights(DitWeights&&) noexcept = default;
DitWeights& DitWeights::operator=(DitWeights&&) noexcept = default;

DitWeights DitWeights::load(const fs::path& checkpoint_path, cudaStream_t stream) {
  return load(checkpoint_path, WeightLoadOptions{}, stream);
}

DitWeights DitWeights::load(const fs::path& checkpoint_path, const WeightLoadOptions& opts, cudaStream_t stream) {
  DitWeights w;
  w.opts_ = opts;
  std::shared_ptr<const checkpoint::Meta> meta = g_thread_checkpoint_meta;
  if (!meta) meta = std::make_shared<checkpoint::Meta>(checkpoint::probe(checkpoint_path));
  w.impl_ = std::make_unique<Impl>(checkpoint_path, std::move(meta));

  if (const auto* st = checkpoint::as_safetensors(*w.impl_->meta)) {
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

  TELA_CHECK(opts.moe_shard_count > 0 && opts.moe_shard_rank >= 0 &&
                 opts.moe_shard_rank < opts.moe_shard_count,
             "magi2 weights: invalid MoE shard rank/count");
  TELA_CHECK(opts.moe_shard_count == 1 ||
                 (w.cfg_.moe_experts == 0 || (w.cfg_.moe_heads % opts.moe_shard_count) == 0),
             "magi2 weights: MoE head count is not divisible by shard count");

  w.build_layout();
  w.realize_tiers(opts.vram_budget_bytes, stream, SharedResidentStage::current());
  return w;
}

void DitWeights::build_layout() {
  Impl& im = *impl_;
  im.pieces.clear();
  im.layer_layouts.assign(static_cast<std::size_t>(cfg_.num_layers), LayerLayout{});
  layers_.assign(static_cast<std::size_t>(cfg_.num_layers), LayerPieces{});

  const Safetensors* st = checkpoint::as_safetensors(*im.meta);
  const sw::gguf::File* gguf = st ? nullptr : &std::get<checkpoint::GgufMeta>(*im.meta).file;

  auto add_vec = [&](std::string_view key, std::size_t elems, PiecePlan& piece) -> VecSlot {
    return st ? add_f32_vec_st(*st, key, elems, piece) : add_f32_vec_gguf(*gguf, key, elems, piece);
  };
  auto add_dense = [&](std::string_view stem, int rows, int cols, PiecePlan& piece) -> DenseSlot {
    return st ? add_dense_st(*st, stem, rows, cols, piece) : add_dense_gguf(*gguf, stem, rows, cols, piece);
  };
  auto add_moe = [&](std::string_view stem, int head_idx, int rows, int cols, PiecePlan& piece) -> MoeMatrixSlot {
    return st ? add_moe_head_matrix_st(*st, stem, head_idx, cfg_.moe_heads, cfg_.moe_experts, rows, cols, piece)
              : add_moe_head_matrix_gguf(*gguf, stem, head_idx, cfg_.moe_heads, cfg_.moe_experts, rows, cols, piece);
  };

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
      if (fused_bytes <= opts_.piece_soft_cap_bytes) {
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
        if (mlp_pair_bytes <= opts_.piece_soft_cap_bytes) {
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
    ll.merge_linear = add_dense(pfx + "mlp.merge_linear", cfg_.hidden, cfg_.split_merge_intermediate, attn_piece);
    ll.shared_gate_up_proj = add_dense(pfx + "mlp.shared_gate_up_proj", 2 * cfg_.shared_intermediate, cfg_.hidden, attn_piece);
    ll.shared_down_proj = add_dense(pfx + "mlp.shared_down_proj", cfg_.hidden, cfg_.shared_intermediate, attn_piece);
    ll.modality_gate_up_proj = add_dense(pfx + "mlp.modality_gate_up_proj", 3 * 2 * cfg_.modality_intermediate, cfg_.hidden, attn_piece);
    ll.modality_down_proj = add_dense(pfx + "mlp.modality_down_proj", 3 * cfg_.hidden, cfg_.modality_intermediate, attn_piece);
    ll.router_weight = add_vec(pfx + "mlp.moe_mlp.router.weight",
                               checked::mul(std::size_t(cfg_.moe_total_experts()), std::size_t(cfg_.moe_d_head())),
                               attn_piece);
    ll.router_expert_bias = add_vec(pfx + "mlp.moe_mlp.router.expert_bias", std::size_t(cfg_.moe_total_experts()), attn_piece);

    const int skel_pid = push_piece(std::move(attn_piece));
    lp.attn_piece = skel_pid;
    lp.mlp_piece = skel_pid;
    lp.mlp_down_piece = skel_pid;

    ll.moe_w13.resize(static_cast<std::size_t>(cfg_.moe_heads));
    ll.moe_w2.resize(static_cast<std::size_t>(cfg_.moe_heads));
    const int moe_heads_per_shard =
        cfg_.moe_experts > 0 ? (cfg_.moe_heads / opts_.moe_shard_count) : 0;
    lp.moe_head_begin = opts_.moe_shard_rank * moe_heads_per_shard;
    lp.moe_head_count = moe_heads_per_shard;
    lp.first_moe_piece = static_cast<int>(im.pieces.size());

    PiecePlan probe_w13{};
    (void)add_moe(pfx + "mlp.moe_mlp.W_gate_up", 0, 2 * cfg_.expert_intermediate, cfg_.moe_d_head(), probe_w13);
    PiecePlan probe_w2{};
    (void)add_moe(pfx + "mlp.moe_mlp.W_down", 0, cfg_.moe_d_head(), cfg_.expert_intermediate, probe_w2);
    const std::size_t head_combined =
        checked::add(checked::round_up(probe_w13.bytes, k_align), checked::round_up(probe_w2.bytes, k_align));
    const bool split_head = (head_combined > opts_.piece_soft_cap_bytes);
    lp.moe_pieces_per_head = split_head ? 2 : 1;

    for (int h = lp.moe_head_begin; h < lp.moe_head_begin + lp.moe_head_count; ++h) {
      if (!split_head) {
        PiecePlan hp{};
        hp.shared_across_ranks = false;
        ll.moe_w13[static_cast<std::size_t>(h)] =
            add_moe(pfx + "mlp.moe_mlp.W_gate_up", h, 2 * cfg_.expert_intermediate, cfg_.moe_d_head(), hp);
        ll.moe_w2[static_cast<std::size_t>(h)] =
            add_moe(pfx + "mlp.moe_mlp.W_down", h, cfg_.moe_d_head(), cfg_.expert_intermediate, hp);
        (void)push_piece(std::move(hp));
      } else {
        PiecePlan p13{};
        p13.shared_across_ranks = false;
        ll.moe_w13[static_cast<std::size_t>(h)] =
            add_moe(pfx + "mlp.moe_mlp.W_gate_up", h, 2 * cfg_.expert_intermediate, cfg_.moe_d_head(), p13);
        (void)push_piece(std::move(p13));
        PiecePlan p2{};
        p2.shared_across_ranks = false;
        ll.moe_w2[static_cast<std::size_t>(h)] =
            add_moe(pfx + "mlp.moe_mlp.W_down", h, cfg_.moe_d_head(), cfg_.expert_intermediate, p2);
        (void)push_piece(std::move(p2));
      }
    }
  }

  std::size_t max_piece = 0;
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
  wh = fnv1a_mix(wh, static_cast<std::uint64_t>(opts_.moe_shard_count));
  wh = fnv1a_mix(wh, static_cast<std::uint64_t>(opts_.moe_shard_rank));
  for (const PiecePlan& pp : im.pieces) {
    max_piece = std::max(max_piece, pp.bytes);
    wh = fnv1a_mix(wh, static_cast<std::uint64_t>(pp.bytes));
  }
  weights_hash_ = wh;

  if (opts_.host_weights == HostWeights::pinned) {
    TELA_CHECK(max_piece <= opts_.slab_max_bytes,
               "magi2 weights: max_piece_bytes (" + std::to_string(max_piece) + ") exceeds slab_max_bytes (" +
                   std::to_string(opts_.slab_max_bytes) + "); Tier-1 slab cliff prevented");
  }
}

void DitWeights::stage_piece_into_host(int piece_idx, std::byte* dst) const {
  const PiecePlan& pp = impl_->pieces[static_cast<std::size_t>(piece_idx)];
  std::memset(dst, 0, pp.bytes);
  for (const SliceCopy& sc : pp.slices) {
    execute_slice_copy(sc, dst);
  }
}

std::vector<Copy> DitWeights::build_tier2_copies(int piece_idx) {
  const PiecePlan& pp = impl_->pieces[static_cast<std::size_t>(piece_idx)];
  std::vector<Copy> copies;
  copies.reserve(pp.slices.size());
  for (const SliceCopy& sc : pp.slices) {
    if (sc.dst_bytes == 0) continue;
    if (sc.op == CopyOp::raw && sc.file != nullptr) {
      copies.push_back(Copy{sc.file->data() + sc.file_offset, sc.dst_offset, sc.dst_bytes, sc.file});
    } else if (sc.op == CopyOp::raw && sc.host_src != nullptr) {
      copies.push_back(Copy{sc.host_src, sc.dst_offset, sc.dst_bytes, nullptr});
    } else {
      std::vector<std::byte> converted(sc.dst_bytes);
      SliceCopy local = sc;
      local.dst_offset = 0;
      execute_slice_copy(local, converted.data());
      tier2_converted_.push_back(std::move(converted));
      copies.push_back(Copy{tier2_converted_.back().data(), sc.dst_offset, sc.dst_bytes, nullptr});
    }
  }
  return copies;
}

bool DitWeights::upload_resident(cudaStream_t stream, bool retain_host, SharedResidentStage* shared_stage) {
  const auto& pieces = impl_->pieces;
  std::vector<std::size_t> shared_common;
  if (shared_stage) {
    std::vector<std::size_t> shared_pieces;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
      if (plan_.pieces[i].tier == core::ResidencyTier::vram && pieces[i].shared_across_ranks) {
        shared_pieces.push_back(i);
      }
    }
    shared_common = shared_stage->register_plan(opts_.moe_shard_rank, std::move(shared_pieces));
  }
  auto is_shared = [&](std::size_t piece) {
    return std::binary_search(shared_common.begin(), shared_common.end(), piece);
  };
  std::size_t stage_bytes = 0, shared_stage_bytes = 0, private_stage_bytes = 0, conversion_bytes = 0;
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    if (plan_.pieces[i].tier != core::ResidencyTier::vram) continue;
    stage_bytes = std::max(stage_bytes, pieces[i].bytes);
    if (shared_stage && is_shared(i)) {
      shared_stage_bytes = std::max(shared_stage_bytes, pieces[i].bytes);
    } else {
      private_stage_bytes = std::max(private_stage_bytes, pieces[i].bytes);
    }
    if (retain_host) {
      for (const SliceCopy& slice : pieces[i].slices) {
        if (slice.op != CopyOp::raw) conversion_bytes = std::max(conversion_bytes, slice.src_bytes);
      }
    }
  }

  admission::Ledger::Grant scratch;
  if (retain_host) {
    std::size_t uncharged_bytes = checked::add(stage_bytes, conversion_bytes);
    for (const auto& converted : tier2_converted_) uncharged_bytes = checked::add(uncharged_bytes, converted.capacity());
    try {
      scratch = cuda::reserve_host_ram(uncharged_bytes);
      (void)cuda::reserve_host_pin(0, opts_.pin_headroom_bytes);
    } catch (const admission::Exhausted&) {
      return false;
    }
  }
  if (stage_bytes == 0) return true;

  Heap heap;
  heap.reserve(plan_.vram_bytes);
  constexpr std::size_t k_vram_grow_chunk_bytes = std::size_t(1) << 30;
  heap.grow(plan_.vram_bytes, k_vram_grow_chunk_bytes, false);
  if (shared_stage && shared_stage_bytes > 0) shared_stage->prepare(shared_stage_bytes);
  const bool direct_private = shared_stage && !retain_host;
  std::unique_ptr<std::byte[]> stage;
  if (!direct_private && private_stage_bytes > 0) {
    stage = std::make_unique_for_overwrite<std::byte[]>(private_stage_bytes);
  }
  std::vector<std::byte> zero_buffer;
  std::vector<DevCopy> direct_copies;
  std::vector<std::vector<std::byte>> converted_buffers;
  if (direct_private) {
    zero_buffer.assign(4096, std::byte{0});
    direct_copies.reserve(pieces.size() * 8);
    converted_buffers.reserve(64);
  }
  auto append_zero = [&](std::byte* dst, std::size_t bytes) {
    for (std::size_t off = 0; off < bytes;) {
      const std::size_t chunk = std::min(bytes - off, zero_buffer.size());
      direct_copies.push_back(DevCopy{dst + off, ByteSource{zero_buffer.data(), chunk, nullptr, 0}});
      off += chunk;
    }
  };
  ScopeGuard pending{[stream] { gpu::drain_stream(stream); }};
  std::size_t shared_seq = 0;
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    if (plan_.pieces[i].tier != core::ResidencyTier::vram) continue;
    auto* dst = static_cast<std::byte*>(heap.base()) + vram_offsets_[i];
    if (shared_stage && is_shared(i)) {
      shared_stage->upload(shared_seq++, pieces[i].bytes,
                           [this, i](std::byte* stage_dst) { stage_piece_into_host(static_cast<int>(i), stage_dst); },
                           dst, stream);
      continue;
    }
    if (direct_private) {
      const PiecePlan& pp = pieces[i];
      std::size_t cursor = 0;
      for (const SliceCopy& sc : pp.slices) {
        if (sc.dst_offset > cursor) append_zero(dst + cursor, sc.dst_offset - cursor);
        cursor = std::max(cursor, checked::add(sc.dst_offset, sc.dst_bytes));
        if (sc.op == CopyOp::raw && sc.file != nullptr) {
          direct_copies.push_back(
              DevCopy{dst + sc.dst_offset, ByteSource{nullptr, sc.dst_bytes, sc.file, sc.file_offset}});
        } else if (sc.op == CopyOp::raw && sc.host_src != nullptr) {
          direct_copies.push_back(
              DevCopy{dst + sc.dst_offset, ByteSource{sc.host_src, sc.dst_bytes, nullptr, 0}});
        } else {
          converted_buffers.emplace_back(sc.dst_bytes);
          SliceCopy local = sc;
          local.dst_offset = 0;
          execute_slice_copy(local, converted_buffers.back().data());
          direct_copies.push_back(
              DevCopy{dst + sc.dst_offset,
                      ByteSource{converted_buffers.back().data(), converted_buffers.back().size(), nullptr, 0}});
        }
      }
      if (cursor < pp.bytes) append_zero(dst + cursor, pp.bytes - cursor);
      continue;
    }
    stage_piece_into_host(static_cast<int>(i), stage.get());
    CUDA_CHECK(cudaMemcpyAsync(dst, stage.get(), pieces[i].bytes, cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);
  }
  if (!direct_copies.empty()) {
      const auto reads = opts_.host_weights == HostWeights::shared ? PinnedUploader::FileRead::cached
                                                                   : PinnedUploader::FileRead::automatic;
    PinnedUploader direct("magi2_resident_direct", reads,
                          opts_.host_weights == HostWeights::shared ? 2 : PinnedUploader::k_default_threads);
    direct.upload_batch(direct_copies, stream);
    direct.drain();
    gpu::sync_setup(stream);
  }
  pending.dismiss();
  vram_heap_ = std::move(heap);
  return true;
}

void DitWeights::realize_tiers(std::optional<std::size_t> explicit_vram_budget, cudaStream_t stream,
                               SharedResidentStage* shared_stage) {
  const gpu::DeviceGuard dg(opts_.device);
  cudaStreamCaptureStatus capture;
  CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
  TELA_CHECK(capture == cudaStreamCaptureStatusNone, "magi2 weights: cannot change residency during stream capture");
  const bool fixed_host_budget = opts_.host_weights != HostWeights::pinned || opts_.host_pin_budget_bytes.has_value();
  if (is_parked_ && fixed_host_budget && !tier1_partial_pin_ && explicit_vram_budget &&
      explicit_vram_budget == opts_.vram_budget_bytes && upload_resident(stream, true)) {
    is_parked_ = false;
    return;
  }

  if (!stream_pieces_.copies.empty()) gpu::sync_setup(stream);
  ScopeGuard incomplete{[this] { release_all(); }};
  is_parked_ = false;
  vram_heap_.release();
  if (uploader_) uploader_->drain();
  stream_pieces_ = {};
  tier1_slabs_.clear();
  tier2_converted_.clear();
  tier1_partial_pin_ = false;

  const auto& pieces = impl_->pieces;
  std::vector<core::PieceSpec> specs(pieces.size());
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    specs[i] = core::PieceSpec{pieces[i].bytes, opts_.device};
  }

  const std::size_t vram_budget =
      explicit_vram_budget.has_value()
          ? *explicit_vram_budget
          : vram::usable_bytes(opts_.device, 0, 0, opts_.vram_work_reserve_bytes);

  std::size_t host_pin_budget = 0;
  if (opts_.host_weights == HostWeights::pinned) {
    if (opts_.host_pin_budget_bytes.has_value()) {
      host_pin_budget = *opts_.host_pin_budget_bytes;
    } else {
      const os::HostBudget hb = cuda::probe_host_budget(opts_.device);
      host_pin_budget = hb.allow_pin ? std::min(hb.pin_free_bytes, hb.avail_bytes) : 0;
    }
  }

  core::TierPlanInput tin{};
  tin.vram_budget_bytes = vram_budget;
  tin.host_pin_budget_bytes = host_pin_budget;
  tin.slab_max_bytes = opts_.slab_max_bytes;
  tin.max_slabs = opts_.max_slabs;
  tin.piece_align_bytes = k_align;
  plan_ = core::plan_tiers(specs, tin);

  vram_offsets_.assign(pieces.size(), std::numeric_limits<std::size_t>::max());
  stream_indices_.assign(pieces.size(), -1);
  std::size_t cursor = 0;
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    if (plan_.pieces[i].tier == core::ResidencyTier::vram) vram_offsets_[i] = bump_align(cursor, pieces[i].bytes);
  }
  (void)upload_resident(stream, false, shared_stage);

  tier1_slabs_.reserve(plan_.slabs.size());
  for (std::size_t s = 0; s < plan_.slabs.size(); ++s) {
    const std::size_t slab_bytes = plan_.slabs[s].bytes;
    if (slab_bytes == 0) continue;
    std::unique_ptr<Pinned> slab;
    bool ok = false;
    try {
      slab = Pinned::reserved(slab_bytes);
      ok = slab->pin(0, slab_bytes, opts_.pin_headroom_bytes, nullptr);
    } catch (...) {
      ok = false;
    }
    if (!ok) {
      slab.reset();
      if (core::spill_tier1_from_slab(plan_, s)) {
        tier1_partial_pin_ = true;
        perf::state().note("magi2_tier1_partial_pin", "tier1_slab_pin_exhausted");
      }
      break;
    }
    tier1_slabs_.push_back(std::move(slab));
  }

  for (std::size_t i = 0; i < pieces.size(); ++i) {
    const core::PiecePlacement& pl = plan_.pieces[i];
    if (pl.tier != core::ResidencyTier::host_pinned) continue;
    TELA_CHECK(pl.slab_index >= 0 && static_cast<std::size_t>(pl.slab_index) < tier1_slabs_.size(),
               "magi2 weights: invalid Tier-1 slab index");
    std::byte* dst = tier1_slabs_[static_cast<std::size_t>(pl.slab_index)]->data() + pl.slab_offset_bytes;
    stage_piece_into_host(static_cast<int>(i), dst);
  }

  bool needs_uploader = false;
  std::size_t max_stream_bytes = 0;
  for (std::size_t i = 0; i < pieces.size(); ++i) {
    const core::PiecePlacement& pl = plan_.pieces[i];
    if (pl.tier == core::ResidencyTier::vram) continue;
    stream_indices_[i] = static_cast<int>(stream_pieces_.copies.size());
    max_stream_bytes = std::max(max_stream_bytes, pieces[i].bytes);
    if (pl.tier == core::ResidencyTier::host_pinned) {
      const std::byte* src = tier1_slabs_[static_cast<std::size_t>(pl.slab_index)]->data() + pl.slab_offset_bytes;
      stream_pieces_.copies.push_back({Copy{src, 0, pieces[i].bytes, nullptr}});
    } else {
      needs_uploader = true;
      stream_pieces_.copies.push_back(build_tier2_copies(static_cast<int>(i)));
    }
  }
  stream_pieces_.slot_bytes = max_stream_bytes;

  if (needs_uploader) {
    if (!uploader_) {
      const auto reads = opts_.host_weights == HostWeights::shared ? PinnedUploader::FileRead::cached
                                                                   : PinnedUploader::FileRead::automatic;
      uploader_ = std::make_unique<PinnedUploader>("magi2_tier2_stream", reads);
    }
  } else if (uploader_) {
    uploader_->release_gpu();
    uploader_->release_staging();
    uploader_.reset();
  }

  compute_tier_layout_hash();
  opts_.vram_budget_bytes = explicit_vram_budget;
  incomplete.dismiss();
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

bool DitWeights::rebudget(std::optional<std::size_t> new_vram_budget_bytes, cudaStream_t stream) {
  TELA_CHECK(impl_ != nullptr, "magi2 weights: rebudget called on empty DitWeights");
  const std::uint64_t prev_hash = tier_layout_hash_;
  realize_tiers(new_vram_budget_bytes, stream);
  return tier_layout_hash_ != prev_hash;
}

void DitWeights::release_vram() noexcept {
  vram_heap_.release();
  if (uploader_) uploader_->release_gpu();
  is_parked_ = !plan_.pieces.empty();
}

void DitWeights::release_all() noexcept {
  is_parked_ = false;
  vram_heap_.release();
  uploader_.reset();
  stream_pieces_ = {};
  tier1_slabs_.clear();
  tier2_converted_.clear();
  vram_offsets_.clear();
  stream_indices_.clear();
  plan_ = {};
  tier1_partial_pin_ = false;
  tier_layout_hash_ = 0;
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

// dead-wiring-ok: test-api
std::size_t DitWeights::tier1_pinned_bytes() const noexcept {
  std::size_t total = 0;
  for (const auto& slab : tier1_slabs_) {
    if (slab) total += slab->pinned_bytes();
  }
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

MoeHeadWeights DitWeights::bind_moe_head(int layer, int head, const std::byte* w13_dev, const std::byte* w2_dev) const {
  TELA_CHECK(impl_ != nullptr && w13_dev != nullptr && layer >= 0 && layer < cfg_.num_layers &&
                 cfg_.is_moe_layer(layer) && head >= 0 && head < cfg_.moe_heads,
             "magi2 weights: bind_moe_head invalid args");
  const LayerLayout& ll = impl_->layer_layouts[static_cast<std::size_t>(layer)];
  const std::byte* w2_base = w2_dev ? w2_dev : w13_dev;
  MoeHeadWeights out = bind_moe_slots(ll.moe_w13[static_cast<std::size_t>(head)],
                                      ll.moe_w2[static_cast<std::size_t>(head)], w13_dev, w2_base);
  out.expert.use_int8_bf16 = opts_.moe_shard_count > 1;
  return out;
}

}  // namespace tela::models::magi2
