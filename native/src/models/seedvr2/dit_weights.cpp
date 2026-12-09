#include "models/seedvr2/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "models/common/quantize.h"
#include "models/common/vram.h"
#include "models/seedvr2/kernels/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::models::seedvr2 {
namespace {

constexpr std::size_t k_align = 256;

void read_tensor_bytes(const Safetensors& st, const std::string& key, void* dst, std::size_t expected_bytes) {
  const TensorView& tv = st.at(key);
  if (tv.bytes != expected_bytes) throw std::runtime_error("seedvr2 dit: byte size mismatch on " + key);
  const ByteSource src = st.slice(tv);
  if (src.file) src.file->read_cached(src.offset_bytes, dst, src.bytes);
  else std::memcpy(dst, tv.data, src.bytes);
}

std::size_t advance_off(std::size_t& cur, std::size_t bytes) noexcept {
  cur = round_up(cur, k_align);
  const std::size_t off = cur;
  cur += bytes;
  return off;
}

void layout_branch(const ArchConfig& arch, bool skip_mlp, std::size_t& cur, BranchOffsets& out) {
  const std::size_t d_bf16 = std::size_t(arch.dim) * sizeof(__nv_bfloat16);
  const std::size_t hd_bf16 = std::size_t(arch.head_dim) * sizeof(__nv_bfloat16);
  out.attn_shift = advance_off(cur, d_bf16);
  out.attn_scale = advance_off(cur, d_bf16);
  out.attn_gate = advance_off(cur, d_bf16);
  out.mlp_shift = advance_off(cur, d_bf16);
  out.mlp_scale = advance_off(cur, d_bf16);
  out.mlp_gate = advance_off(cur, d_bf16);
  out.norm_q = advance_off(cur, hd_bf16);
  out.norm_k = advance_off(cur, hd_bf16);

  const bool is_i8 = (arch.weight_format == linear::Format::int8);
  const std::size_t w_elem = is_i8 ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
  out.qkv_w = advance_off(cur, std::size_t(3) * arch.dim * arch.dim * w_elem);
  if (is_i8) out.qkv_scale = advance_off(cur, std::size_t(3) * arch.dim * sizeof(float));

  out.out_w = advance_off(cur, std::size_t(arch.dim) * arch.dim * w_elem);
  if (is_i8) out.out_scale = advance_off(cur, std::size_t(arch.dim) * sizeof(float));
  out.out_bias = advance_off(cur, d_bf16);

  if (skip_mlp) return;

  const int fc1_rows = (arch.mlp_kind == MlpKind::swiglu) ? (2 * arch.mlp_hidden) : arch.mlp_hidden;
  out.fc1_w = advance_off(cur, std::size_t(fc1_rows) * arch.dim * w_elem);
  if (is_i8) out.fc1_scale = advance_off(cur, std::size_t(fc1_rows) * sizeof(float));
  out.has_mlp_bias = (arch.mlp_kind == MlpKind::gelu_tanh);
  if (out.has_mlp_bias) out.fc1_bias = advance_off(cur, std::size_t(fc1_rows) * sizeof(__nv_bfloat16));

  out.fc2_w = advance_off(cur, std::size_t(arch.dim) * arch.mlp_hidden * w_elem);
  if (is_i8) out.fc2_scale = advance_off(cur, std::size_t(arch.dim) * sizeof(float));
  if (out.has_mlp_bias) out.fc2_bias = advance_off(cur, d_bf16);
}

void push_f16_range(BlockLayout& blk, std::size_t off, std::size_t elems) {
  H3_CHECK(blk.f16_range_count < int(blk.f16_ranges.size()), "seedvr2 dit: f16_ranges overflow");
  blk.f16_ranges[static_cast<std::size_t>(blk.f16_range_count++)] = {off, elems};
  blk.needs_f16_cast = true;
}

void pack_branch_small_bf16(const ArchConfig& arch, const std::string& bp, const char* branch,
                            bool skip_mlp, const BranchOffsets& off, auto&& write_bf16) {
  const std::string ada_p = bp + "ada." + branch + ".";
  write_bf16(ada_p + "attn_shift", off.attn_shift, std::size_t(arch.dim));
  write_bf16(ada_p + "attn_scale", off.attn_scale, std::size_t(arch.dim));
  write_bf16(ada_p + "attn_gate", off.attn_gate, std::size_t(arch.dim));
  write_bf16(ada_p + "mlp_shift", off.mlp_shift, std::size_t(arch.dim));
  write_bf16(ada_p + "mlp_scale", off.mlp_scale, std::size_t(arch.dim));
  write_bf16(ada_p + "mlp_gate", off.mlp_gate, std::size_t(arch.dim));
  write_bf16(bp + "attn.norm_q." + branch + ".weight", off.norm_q, std::size_t(arch.head_dim));
  write_bf16(bp + "attn.norm_k." + branch + ".weight", off.norm_k, std::size_t(arch.head_dim));
  write_bf16(bp + "attn.proj_out." + branch + ".bias", off.out_bias, std::size_t(arch.dim));
  if (!skip_mlp && off.has_mlp_bias) {
    const std::string mp = bp + "mlp." + branch + ".";
    write_bf16(mp + "proj_in.bias", off.fc1_bias, std::size_t(arch.mlp_hidden));
    write_bf16(mp + "proj_out.bias", off.fc2_bias, std::size_t(arch.dim));
  }
}

void populate_branch_resident(const Safetensors& st, const ArchConfig& arch, const std::string& bp, const char* branch,
                              bool skip_mlp, const BranchOffsets& off, std::byte* host_blk, BlockLayout& blk,
                              bool keep_f16_for_gpu_cast) {
  auto write_bf16 = [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
    read_into(st, key, reinterpret_cast<__nv_bfloat16*>(host_blk + rel_off), elems);
  };
  pack_branch_small_bf16(arch, bp, branch, skip_mlp, off, write_bf16);

  auto load_mat = [&](const std::string& stem, std::size_t w_off, std::size_t sc_off, int rows, int cols) {
    const std::string w_key = stem + ".weight";
    if (arch.weight_format == linear::Format::int8) {
      read_tensor_bytes(st, w_key, host_blk + w_off, std::size_t(rows) * cols);
      quant::read_int8_row_scales(st, stem, rows, reinterpret_cast<float*>(host_blk + sc_off));
    } else if (keep_f16_for_gpu_cast && st.at(w_key).dtype == Dtype::f16) {
      const std::size_t elems = std::size_t(rows) * cols;
      read_tensor_bytes(st, w_key, host_blk + w_off, elems * sizeof(__half));
      push_f16_range(blk, w_off, elems);
    } else {
      read_into(st, w_key, reinterpret_cast<__nv_bfloat16*>(host_blk + w_off), std::size_t(rows) * cols);
    }
  };

  load_mat(bp + "attn.proj_qkv." + branch, off.qkv_w, off.qkv_scale, 3 * arch.dim, arch.dim);
  load_mat(bp + "attn.proj_out." + branch, off.out_w, off.out_scale, arch.dim, arch.dim);
  if (skip_mlp) return;

  const std::string mp = bp + "mlp." + branch + ".";
  if (arch.mlp_kind == MlpKind::swiglu) {
    const int h = arch.mlp_hidden;
    const std::size_t half_elems = std::size_t(h) * arch.dim;
    if (arch.weight_format == linear::Format::int8) {
      read_tensor_bytes(st, mp + "proj_in_gate.weight", host_blk + off.fc1_w, half_elems);
      read_tensor_bytes(st, mp + "proj_in.weight", host_blk + off.fc1_w + half_elems, half_elems);
      auto* sc = reinterpret_cast<float*>(host_blk + off.fc1_scale);
      quant::read_int8_row_scales(st, mp + "proj_in_gate", h, sc);
      quant::read_int8_row_scales(st, mp + "proj_in", h, sc + h);
    } else {
      auto* dst = reinterpret_cast<__nv_bfloat16*>(host_blk + off.fc1_w);
      read_into(st, mp + "proj_in_gate.weight", dst, half_elems);
      read_into(st, mp + "proj_in.weight", dst + half_elems, half_elems);
    }
  } else {
    load_mat(mp + "proj_in", off.fc1_w, off.fc1_scale, arch.mlp_hidden, arch.dim);
  }
  load_mat(mp + "proj_out", off.fc2_w, off.fc2_scale, arch.dim, arch.mlp_hidden);
}

void populate_branch_unmapped(const std::shared_ptr<const Safetensors>& st_owner, const ArchConfig& arch,
                              const std::string& bp, const char* branch, bool skip_mlp, std::size_t blk_heap_off,
                              const BranchOffsets& off, Heap& heap, BlockLayout& blk) {
  const Safetensors& st = *st_owner;
  auto write_bf16 = [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
    const std::size_t bytes = elems * sizeof(__nv_bfloat16);
    read_into(st, key, reinterpret_cast<__nv_bfloat16*>(heap.host_mut_at(blk_heap_off + rel_off, bytes)), elems);
  };
  pack_branch_small_bf16(arch, bp, branch, skip_mlp, off, write_bf16);

  auto load_mat = [&](const std::string& stem, std::size_t w_off, std::size_t sc_off, int rows, int cols) {
    const std::string w_key = stem + ".weight";
    const TensorView& tv = st.at(w_key);
    const ByteSource bs = st.slice(tv);
    const std::size_t elems = std::size_t(rows) * cols;
    if (arch.weight_format == linear::Format::int8) {
      if (bs.file) {
        heap.borrow_range(blk_heap_off + w_off, elems, {st_owner, bs.file}, bs.offset_bytes);
      } else {
        read_tensor_bytes(st, w_key, heap.host_mut_at(blk_heap_off + w_off, elems), elems);
      }
      auto* sc = reinterpret_cast<float*>(heap.host_mut_at(blk_heap_off + sc_off, std::size_t(rows) * sizeof(float)));
      quant::read_int8_row_scales(st, stem, rows, sc);
    } else if (tv.dtype == Dtype::f16 && bs.file) {
      heap.borrow_range(blk_heap_off + w_off, elems * sizeof(__half), {st_owner, bs.file}, bs.offset_bytes);
      push_f16_range(blk, w_off, elems);
    } else if (tv.dtype == Dtype::bf16 && bs.file) {
      heap.borrow_range(blk_heap_off + w_off, elems * sizeof(__nv_bfloat16), {st_owner, bs.file}, bs.offset_bytes);
    } else {
      const std::size_t bytes = elems * sizeof(__nv_bfloat16);
      read_into(st, w_key, reinterpret_cast<__nv_bfloat16*>(heap.host_mut_at(blk_heap_off + w_off, bytes)), elems);
    }
  };

  load_mat(bp + "attn.proj_qkv." + branch, off.qkv_w, off.qkv_scale, 3 * arch.dim, arch.dim);
  load_mat(bp + "attn.proj_out." + branch, off.out_w, off.out_scale, arch.dim, arch.dim);
  if (skip_mlp) return;

  const std::string mp = bp + "mlp." + branch + ".";
  if (arch.mlp_kind == MlpKind::swiglu) {
    const int h = arch.mlp_hidden;
    const std::size_t half_elems = std::size_t(h) * arch.dim;
    if (arch.weight_format == linear::Format::int8) {
      const TensorView& tv_g = st.at(mp + "proj_in_gate.weight");
      const TensorView& tv_u = st.at(mp + "proj_in.weight");
      const ByteSource bs_g = st.slice(tv_g);
      const ByteSource bs_u = st.slice(tv_u);
      if (bs_g.file && bs_u.file) {
        heap.borrow_range(blk_heap_off + off.fc1_w, half_elems, {st_owner, bs_g.file}, bs_g.offset_bytes);
        heap.borrow_range(blk_heap_off + off.fc1_w + half_elems, half_elems, {st_owner, bs_u.file}, bs_u.offset_bytes);
      } else {
        std::byte* w_dst = heap.host_mut_at(blk_heap_off + off.fc1_w, 2 * half_elems);
        read_tensor_bytes(st, mp + "proj_in_gate.weight", w_dst, half_elems);
        read_tensor_bytes(st, mp + "proj_in.weight", w_dst + half_elems, half_elems);
      }
      auto* sc =
          reinterpret_cast<float*>(heap.host_mut_at(blk_heap_off + off.fc1_scale, std::size_t(2 * h) * sizeof(float)));
      quant::read_int8_row_scales(st, mp + "proj_in_gate", h, sc);
      quant::read_int8_row_scales(st, mp + "proj_in", h, sc + h);
    } else {
      const std::size_t bytes = 2 * half_elems * sizeof(__nv_bfloat16);
      auto* w_dst = reinterpret_cast<__nv_bfloat16*>(heap.host_mut_at(blk_heap_off + off.fc1_w, bytes));
      read_into(st, mp + "proj_in_gate.weight", w_dst, half_elems);
      read_into(st, mp + "proj_in.weight", w_dst + half_elems, half_elems);
    }
  } else {
    load_mat(mp + "proj_in", off.fc1_w, off.fc1_scale, arch.mlp_hidden, arch.dim);
  }
  load_mat(mp + "proj_out", off.fc2_w, off.fc2_scale, arch.dim, arch.mlp_hidden);
}

struct OnTheFlyQuantStage {
  Arena arena;
  std::byte* raw_dev = nullptr;
  float* f32_dev = nullptr;
  std::byte* blk_dev = nullptr;
  std::vector<std::byte> raw_host;

  void init(std::size_t max_elems, std::size_t blk_bytes) {
    Bump m{};
    (void)m.alloc<float>(max_elems);
    (void)m.alloc<float>(max_elems);
    if (blk_bytes > 0) (void)m.alloc<std::byte>(blk_bytes);
    arena.resize(m.bytes());
    Bump b = Bump::over(arena.at(0), arena.capacity());
    raw_dev = reinterpret_cast<std::byte*>(b.alloc<float>(max_elems));
    f32_dev = b.alloc<float>(max_elems);
    blk_dev = blk_bytes > 0 ? b.alloc<std::byte>(blk_bytes) : nullptr;
  }

  void quantize_matrix(const Safetensors& st, const std::string& w_key, int rows, int cols, std::byte* dst_codes,
                       float* dst_scale, cudaStream_t stream) {
    const TensorView& tv = st.at(w_key);
    const std::size_t elems = std::size_t(rows) * cols;
    raw_host.resize(tv.bytes);
    read_tensor_bytes(st, w_key, raw_host.data(), tv.bytes);
    {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(raw_dev, raw_host.data(), tv.bytes, cudaMemcpyHostToDevice, stream));
    }
    const float* w_f32 = nullptr;
    if (tv.dtype == Dtype::f32) {
      w_f32 = reinterpret_cast<const float*>(raw_dev);
    } else if (tv.dtype == Dtype::f16) {
      norm::f16_to_f32(reinterpret_cast<const __half*>(raw_dev), f32_dev, elems, stream);
      w_f32 = f32_dev;
    } else if (tv.dtype == Dtype::bf16) {
      norm::bf16_to_f32(reinterpret_cast<const __nv_bfloat16*>(raw_dev), f32_dev, elems, stream);
      w_f32 = f32_dev;
    } else {
      throw std::runtime_error("seedvr2 dit: unsupported dtype for on-the-fly INT8 on " + w_key);
    }
    linear::Weight out_w{};
    out_w.codes = dst_codes;
    out_w.scale = dst_scale;
    out_w.rows = rows;
    out_w.cols = cols;
    linear::int8::quantize_weight(w_f32, std::nullopt, out_w, stream);
  }
};

void quantize_branch_on_gpu(const Safetensors& st, const ArchConfig& arch, const std::string& bp, const char* branch,
                            bool skip_mlp, const BranchOffsets& off, std::byte* blk_dev, OnTheFlyQuantStage& qs,
                            cudaStream_t stream) {
  auto upload_bf16 = [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
    std::vector<__nv_bfloat16> tmp(elems);
    read_into(st, key, tmp.data(), elems);
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(blk_dev + rel_off, tmp.data(), elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice,
                               stream));
  };
  pack_branch_small_bf16(arch, bp, branch, skip_mlp, off, upload_bf16);

  qs.quantize_matrix(st, bp + "attn.proj_qkv." + branch + ".weight", 3 * arch.dim, arch.dim, blk_dev + off.qkv_w,
                     reinterpret_cast<float*>(blk_dev + off.qkv_scale), stream);
  qs.quantize_matrix(st, bp + "attn.proj_out." + branch + ".weight", arch.dim, arch.dim, blk_dev + off.out_w,
                     reinterpret_cast<float*>(blk_dev + off.out_scale), stream);
  if (skip_mlp) return;

  const std::string mp = bp + "mlp." + branch + ".";
  if (arch.mlp_kind == MlpKind::swiglu) {
    const int h = arch.mlp_hidden;
    const std::size_t half_bytes = std::size_t(h) * arch.dim;
    auto* sc = reinterpret_cast<float*>(blk_dev + off.fc1_scale);
    qs.quantize_matrix(st, mp + "proj_in_gate.weight", h, arch.dim, blk_dev + off.fc1_w, sc, stream);
    qs.quantize_matrix(st, mp + "proj_in.weight", h, arch.dim, blk_dev + off.fc1_w + half_bytes, sc + h, stream);
  } else {
    qs.quantize_matrix(st, mp + "proj_in.weight", arch.mlp_hidden, arch.dim, blk_dev + off.fc1_w,
                       reinterpret_cast<float*>(blk_dev + off.fc1_scale), stream);
  }
  qs.quantize_matrix(st, mp + "proj_out.weight", arch.dim, arch.mlp_hidden, blk_dev + off.fc2_w,
                     reinterpret_cast<float*>(blk_dev + off.fc2_scale), stream);
}

}

namespace detail {

void cast_block_f16_ranges(const BlockLayout& blk, std::byte* dev_base, cudaStream_t stream) {
  if (!blk.needs_f16_cast) return;
  for (int r = 0; r < blk.f16_range_count; ++r) {
    const F16Range& rg = blk.f16_ranges[static_cast<std::size_t>(r)];
    norm::f16_to_bf16_inplace(dev_base + rg.offset, rg.elems, stream);
  }
}

void build_ring_pieces(const Heap& heap, const std::vector<BlockLayout>& blocks, int resident_blocks,
                       Pieces& out_pieces) {
  out_pieces.copies.clear();
  out_pieces.slot_bytes = 0;
  for (int i = resident_blocks; i < int(blocks.size()); ++i) {
    out_pieces.slot_bytes = std::max(out_pieces.slot_bytes, blocks[static_cast<std::size_t>(i)].bytes);
  }
  if (out_pieces.slot_bytes == 0) return;
  out_pieces.copies.reserve(static_cast<std::size_t>(blocks.size() - resident_blocks));
  for (int i = resident_blocks; i < int(blocks.size()); ++i) {
    const BlockLayout& blk = blocks[static_cast<std::size_t>(i)];
    out_pieces.copies.push_back(heap.host_copies(blk.heap_offset, blk.bytes));
  }
}

std::uint64_t hash_weights(const ArchConfig& arch, std::uintptr_t fixed_base, std::uintptr_t heap_base,
                           int resident_blocks) noexcept {
  std::uint64_t h = 14695981039346656037ull;
  auto mix = [&](std::uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
  };
  mix(static_cast<std::uint64_t>(arch.depth));
  mix(static_cast<std::uint64_t>(arch.dim));
  mix(static_cast<std::uint64_t>(arch.mm_layers));
  mix(static_cast<std::uint64_t>(arch.weight_format));
  mix(static_cast<std::uint64_t>(fixed_base));
  mix(static_cast<std::uint64_t>(heap_base));
  mix(static_cast<std::uint64_t>(resident_blocks));
  return h;
}

}

void SeedVr2Dit::load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& raw_arch,
                      linear::Format target_format, std::size_t vram_budget_bytes,
                      const std::filesystem::path& spill_dir, cudaStream_t stream) {
  H3_CHECK(st_owner != nullptr, "seedvr2 dit::load: null safetensors owner");
  gpu::DeviceGuard dg(device_);
  release_vram();
  const Safetensors& st = *st_owner;
  arch_ = raw_arch;
  arch_.weight_format = target_format;
  const bool on_the_fly_int8 = (target_format == linear::Format::int8 && raw_arch.weight_format != linear::Format::int8);
  const std::string& pfx = arch_.prefix;

  auto pack_fixed = [&](Bump& b, std::byte* host_base) {
    auto hptr = [&](auto* dev) {
      return host_base ? reinterpret_cast<decltype(dev)>(
                             host_base + static_cast<std::size_t>(reinterpret_cast<const std::byte*>(dev) - b.base))
                       : nullptr;
    };
    auto alloc_bf16 = [&](const std::string& key, std::size_t elems) -> __nv_bfloat16* {
      auto* dev = b.alloc<__nv_bfloat16>(elems);
      if (host_base) read_into(st, key, hptr(dev), elems);
      return dev;
    };
    auto make_lin = [&](const std::string& stem, int rows, int cols) -> nn::Linear {
      nn::Linear l{};
      l.format = linear::Format::bf16;
      l.w.codes = alloc_bf16(stem + ".weight", std::size_t(rows) * cols);
      l.w.bias = alloc_bf16(stem + ".bias", std::size_t(rows));
      l.w.rows = rows;
      l.w.cols = cols;
      l.chunk_rows = 8192;
      return l;
    };
    fixed_.pos_cond = alloc_bf16(pfx + "positive_conditioning", std::size_t(arch_.pos_txt_len) * k_txt_in_dim);
    fixed_.neg_cond = alloc_bf16(pfx + "negative_conditioning", std::size_t(arch_.neg_txt_len) * k_txt_in_dim);
    fixed_.vid_in = make_lin(pfx + "vid_in.proj", arch_.dim, k_vid_in_patch_cols);
    fixed_.txt_in = make_lin(pfx + "txt_in", arch_.dim, k_txt_in_dim);
    fixed_.emb_in = make_lin(pfx + "emb_in.proj_in", arch_.dim, k_sinusoidal_dim);
    fixed_.emb_hid = make_lin(pfx + "emb_in.proj_hid", arch_.dim, arch_.dim);
    fixed_.emb_out = make_lin(pfx + "emb_in.proj_out", 6 * arch_.dim, arch_.dim);
    fixed_.vid_out = make_lin(pfx + "vid_out.proj", k_vid_out_patch_rows, arch_.dim);
    if (arch_.has_vid_out_norm) {
      fixed_.vid_out_norm = alloc_bf16(pfx + "vid_out_norm.weight", std::size_t(arch_.dim));
      fixed_.vid_out_shift = alloc_bf16(pfx + "vid_out_ada.out_shift", std::size_t(arch_.dim));
      fixed_.vid_out_scale = alloc_bf16(pfx + "vid_out_ada.out_scale", std::size_t(arch_.dim));
    }
    auto* ones_dev = b.alloc<__nv_bfloat16>(std::size_t(arch_.dim));
    if (host_base) {
      std::fill_n(hptr(ones_dev), arch_.dim, __float2bfloat16_rn(1.0f));
    }
    fixed_.ones = ones_dev;

    auto* freqs_dev = b.alloc<float>(std::size_t(arch_.rope_freqs_per_axis));
    if (host_base) {
      auto* h_freqs = hptr(freqs_dev);
      if (arch_.rope_kind == RopeKind::pixel_3d) {
        const int n = arch_.rope_freqs_per_axis;
        for (int k = 0; k < n; ++k) {
          const double v = (n <= 1) ? 1.0 : (1.0 + double(k) * (127.0 / double(n - 1)));
          h_freqs[k] = static_cast<float>(v * std::numbers::pi);
        }
      } else {
        read_into(st, pfx + "blocks.0.attn.rope.rope.freqs", h_freqs, std::size_t(arch_.rope_freqs_per_axis));
      }
    }
    fixed_.rope_freqs = freqs_dev;
  };

  Bump measure_fixed{};
  pack_fixed(measure_fixed, nullptr);
  const std::size_t fixed_bytes = measure_fixed.bytes();
  fixed_arena_.resize(fixed_bytes);
  std::vector<std::byte> fixed_host(fixed_bytes);
  Bump real_fixed = Bump::over(fixed_arena_.at(0), fixed_bytes);
  pack_fixed(real_fixed, fixed_host.data());
  {
    gpu::StreamSyncGuard sg(stream);
    CUDA_CHECK(cudaMemcpyAsync(fixed_arena_.at(0), fixed_host.data(), fixed_host.size(), cudaMemcpyHostToDevice, stream));
  }

  {
    Bump sb{};
    (void)sb.alloc<__nv_bfloat16>(k_sinusoidal_dim);
    (void)sb.alloc<__nv_bfloat16>(6 * arch_.dim);
    (void)sb.alloc<float>(std::size_t(arch_.depth) * 2 * 6 * arch_.dim);
    (void)sb.alloc<float>(arch_.dim);
    (void)sb.alloc<float>(arch_.dim);
    (void)sb.alloc<norm::Range>(1);
    (void)sb.alloc<norm::Range>(1);
    const std::size_t step_bytes = sb.bytes();
    step_arena_.resize(step_bytes);
    Bump rb = Bump::over(step_arena_.at(0), step_bytes);
    t_sin_dev_ = rb.alloc<__nv_bfloat16>(k_sinusoidal_dim);
    emb_6d_dev_ = rb.alloc<__nv_bfloat16>(6 * arch_.dim);
    mod_staging_dev_ = rb.alloc<float>(std::size_t(arch_.depth) * 2 * 6 * arch_.dim);
    vid_out_shift_dev_ = rb.alloc<float>(arch_.dim);
    vid_out_scale_dev_ = rb.alloc<float>(arch_.dim);
    vid_range_dev_ = rb.alloc<norm::Range>(1);
    txt_range_dev_ = rb.alloc<norm::Range>(1);
  }

  blocks_.clear();
  blocks_.resize(static_cast<std::size_t>(arch_.depth));
  std::size_t total_heap_bytes = 0;
  std::vector<std::size_t> blk_sizes(static_cast<std::size_t>(arch_.depth));
  for (int i = 0; i < arch_.depth; ++i) {
    BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    blk.shared = (i >= arch_.mm_layers);
    blk.last_vid_only = (i == arch_.depth - 1) && arch_.is_last_layer_vid_only;
    std::size_t cur = 0;
    layout_branch(arch_, false, cur, blk.vid);
    if (!blk.shared) layout_branch(arch_, blk.last_vid_only, cur, blk.txt);
    blk.bytes = round_up(cur, k_align);
    blk_sizes[static_cast<std::size_t>(i)] = blk.bytes;
    total_heap_bytes += blk.bytes;
  }

  const std::size_t gran = heap_.ensure_granularity();
  const std::size_t reserve_bytes = round_up(total_heap_bytes + std::size_t(arch_.depth) * gran, gran);
  if (!spill_dir.empty()) heap_.set_spill_dir(spill_dir);
  heap_.reserve(reserve_bytes);

  const std::size_t max_blk_bytes = *std::max_element(blk_sizes.begin(), blk_sizes.end());
  const std::size_t quant_stage_overhead =
      on_the_fly_int8 ? (std::size_t(arch_.mlp_hidden) * arch_.dim * 8u + max_blk_bytes) : 0u;
  const std::size_t base_work =
      (vram_budget_bytes > 0 && vram_budget_bytes <= (std::size_t(4) << 30)) ? (std::size_t(1200) << 20)
                                                                             : (std::size_t(900) << 20);
  const std::size_t est_work_bytes = std::max(base_work, quant_stage_overhead + (std::size_t(256) << 20));
  const std::size_t avail = vram::usable_bytes_or_fallback(
      device_, 0, vram_budget_bytes, fixed_arena_.capacity() + step_arena_.capacity() + est_work_bytes);
  const vram::RingPlan rp = vram::pick_ring_plan(avail, blk_sizes, max_blk_bytes, 24.0, 4.0);
  resident_blocks_ = std::clamp(rp.resident_layers, 0, arch_.depth);
  ring_slots_ = (resident_blocks_ < arch_.depth) ? std::max(1, rp.ring_slots) : 0;
  if (resident_blocks_ < arch_.depth) {
    heap_.reserve_host(reserve_bytes);
    if (ring_slots_ < 2) {
      perf::state().note("seedvr2_ring_slots", "SeedVR2 DiT using 1-slot streaming ring under tight VRAM budget");
    }
  }

  if (on_the_fly_int8) {
    log("seedvr2", std::format("quantizing {} blocks on-the-fly to ConvRot-256 INT8 (resident={}/{})", arch_.depth,
                               resident_blocks_, arch_.depth));
    const std::size_t max_mat_elems =
        std::max(std::size_t(3) * arch_.dim * arch_.dim, std::size_t(arch_.mlp_hidden) * arch_.dim);
    OnTheFlyQuantStage qs;
    qs.init(max_mat_elems, resident_blocks_ < arch_.depth ? max_blk_bytes : 0);

    std::size_t unmapped_total = 0;
    for (int i = resident_blocks_; i < arch_.depth; ++i) unmapped_total += blk_sizes[static_cast<std::size_t>(i)];
    const bool spill_tail = (unmapped_total > 0) && os::prefers_nvme_spill(unmapped_total);

    for (int i = 0; i < arch_.depth; ++i) {
      check_cancelled();
      BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
      if (i == resident_blocks_) heap_.align_granularity();
      const bool res = (i < resident_blocks_);
      void* ptr = res ? heap_.alloc(blk.bytes, k_align) : heap_.alloc_unmapped(blk.bytes, k_align);
      blk.heap_offset = static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(ptr) - heap_.base_address());

      std::byte* dst_dev = res ? (reinterpret_cast<std::byte*>(heap_.base()) + blk.heap_offset) : qs.blk_dev;
      const std::string bp = pfx + "blocks." + std::to_string(i) + ".";
      if (blk.shared) {
        quantize_branch_on_gpu(st, arch_, bp, "all", false, blk.vid, dst_dev, qs, stream);
      } else {
        quantize_branch_on_gpu(st, arch_, bp, "vid", false, blk.vid, dst_dev, qs, stream);
        quantize_branch_on_gpu(st, arch_, bp, "txt", blk.last_vid_only, blk.txt, dst_dev, qs, stream);
      }
      if (!res) {
        if (spill_tail) {
          heap_.spill_device_range(blk.heap_offset, blk.bytes, dst_dev, stream);
        } else {
          std::byte* host_dst = heap_.host_mut_at(blk.heap_offset, blk.bytes);
          gpu::StreamSyncGuard sg(stream);
          CUDA_CHECK(cudaMemcpyAsync(host_dst, dst_dev, blk.bytes, cudaMemcpyDeviceToHost, stream));
        }
      }
    }
  } else {
    std::vector<std::byte> res_host_stage;
    for (int i = 0; i < arch_.depth; ++i) {
      check_cancelled();
      BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
      if (i == resident_blocks_) heap_.align_granularity();
      const bool res = (i < resident_blocks_);
      void* ptr = res ? heap_.alloc(blk.bytes, k_align) : heap_.alloc_unmapped(blk.bytes, k_align);
      blk.heap_offset = static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(ptr) - heap_.base_address());

      const std::string bp = pfx + "blocks." + std::to_string(i) + ".";
      if (res) {
        res_host_stage.resize(blk.bytes);
        if (blk.shared) {
          populate_branch_resident(st, arch_, bp, "all", false, blk.vid, res_host_stage.data(), blk, true);
        } else {
          populate_branch_resident(st, arch_, bp, "vid", false, blk.vid, res_host_stage.data(), blk, true);
          populate_branch_resident(st, arch_, bp, "txt", blk.last_vid_only, blk.txt, res_host_stage.data(), blk, true);
        }
        std::byte* dst_dev = reinterpret_cast<std::byte*>(heap_.base()) + blk.heap_offset;
        {
          gpu::StreamSyncGuard sg(stream);
          CUDA_CHECK(cudaMemcpyAsync(dst_dev, res_host_stage.data(), blk.bytes, cudaMemcpyHostToDevice, stream));
        }
        detail::cast_block_f16_ranges(blk, dst_dev, stream);
        blk.needs_f16_cast = false;
        blk.f16_range_count = 0;
      } else {
        if (blk.shared) {
          populate_branch_unmapped(st_owner, arch_, bp, "all", false, blk.heap_offset, blk.vid, heap_, blk);
        } else {
          populate_branch_unmapped(st_owner, arch_, bp, "vid", false, blk.heap_offset, blk.vid, heap_, blk);
          populate_branch_unmapped(st_owner, arch_, bp, "txt", blk.last_vid_only, blk.heap_offset, blk.txt, heap_, blk);
        }
      }
    }
  }

  if (resident_blocks_ < arch_.depth) {
    const std::size_t tail_off = blocks_[static_cast<std::size_t>(resident_blocks_)].heap_offset;
    heap_.pin_host_tail(tail_off);
    if (!heap_.host_is_pinned() && heap_.borrowed_bytes() == 0) {
      perf::state().note("seedvr2_host_pin_degraded", "SeedVR2 DiT streaming tail running pageable under host RAM cap");
    }
    detail::build_ring_pieces(heap_, blocks_, resident_blocks_, ring_pieces_);
    ring_arena_.resize(ring_pieces_.slot_bytes * static_cast<std::size_t>(ring_slots_));
  } else {
    ring_pieces_ = {};
    ring_arena_.release();
  }

  weights_hash_ = detail::hash_weights(arch_, reinterpret_cast<std::uintptr_t>(fixed_arena_.at(0)),
                                       heap_.base_address(), resident_blocks_);
  loaded_ = true;
}

void SeedVr2Dit::rebudget(std::size_t vram_budget_bytes, cudaStream_t stream) {
  if (!loaded_) return;
  gpu::DeviceGuard dg(device_);
  clear_graph_cache();

  std::vector<std::size_t> blk_sizes(blocks_.size());
  for (std::size_t i = 0; i < blocks_.size(); ++i) blk_sizes[i] = blocks_[i].bytes;
  const std::size_t max_blk = *std::max_element(blk_sizes.begin(), blk_sizes.end());
  const std::size_t owned = heap_.mapped_bytes() + ring_arena_.capacity() + scratch_.capacity();
  const std::size_t est_work = std::size_t(900) << 20;
  const std::size_t avail = vram::usable_bytes_or_fallback(device_, owned, vram_budget_bytes, est_work);
  const vram::RingPlan rp = vram::pick_ring_plan(avail, blk_sizes, max_blk, 24.0, 4.0);
  const int target_res = std::clamp(rp.resident_layers, 0, arch_.depth);
  const int target_slots = (target_res < arch_.depth) ? std::max(1, rp.ring_slots) : 0;
  if (target_res == resident_blocks_ && target_slots == ring_slots_ && !heap_.is_parked()) return;

  const int old_res = resident_blocks_;
  const std::size_t keep_bytes =
      (target_res < arch_.depth) ? blocks_[static_cast<std::size_t>(target_res)].heap_offset : heap_.used_bytes();
  ring_arena_.release();
  heap_.set_resident(keep_bytes, stream, target_res < arch_.depth ? HostPin::tail : HostPin::unpinned);

  for (int i = old_res; i < target_res; ++i) {
    BlockLayout& blk = blocks_[static_cast<std::size_t>(i)];
    if (blk.needs_f16_cast) {
      detail::cast_block_f16_ranges(blk, reinterpret_cast<std::byte*>(heap_.base()) + blk.heap_offset, stream);
    }
  }
  resident_blocks_ = target_res;
  ring_slots_ = target_slots;
  if (resident_blocks_ < arch_.depth) {
    detail::build_ring_pieces(heap_, blocks_, resident_blocks_, ring_pieces_);
    ring_arena_.resize(ring_pieces_.slot_bytes * static_cast<std::size_t>(ring_slots_));
  } else {
    ring_pieces_ = {};
  }
  weights_hash_ = detail::hash_weights(arch_, reinterpret_cast<std::uintptr_t>(fixed_arena_.at(0)),
                                       heap_.base_address(), resident_blocks_);
}

}
