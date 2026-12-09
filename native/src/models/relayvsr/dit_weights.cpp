#include "models/relayvsr/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/norm/norm.h"
#include "models/common/quantize.h"
#include "models/common/vram.h"
#include "models/relayvsr/schedule.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::models::relayvsr {
namespace {

constexpr std::size_t k_align = 256;

void read_tensor_bytes(const Safetensors& st, const std::string& key, void* dst, std::size_t expected_bytes) {
  const TensorView& tv = st.at(key);
  if (tv.bytes != expected_bytes) throw std::runtime_error("relayvsr dit: byte size mismatch on " + key);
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

void layout_linear(int rows, int cols, bool is_i8, std::size_t& cur, LinearOffsets& out) {
  const std::size_t w_elem = is_i8 ? sizeof(std::int8_t) : sizeof(__nv_bfloat16);
  out.w = advance_off(cur, std::size_t(rows) * cols * w_elem);
  if (is_i8) out.scale = advance_off(cur, std::size_t(rows) * sizeof(float));
  out.bias = advance_off(cur, std::size_t(rows) * sizeof(__nv_bfloat16));
}

void layout_block(const ArchConfig& arch, BlockLayout& blk) {
  const bool is_i8 = (arch.weight_format == linear::Format::int8);
  const std::size_t d_bf16 = std::size_t(arch.dim) * sizeof(__nv_bfloat16);
  std::size_t cur = 0;

  blk.modulation = advance_off(cur, std::size_t(6) * d_bf16);
  blk.sa_norm_q = advance_off(cur, d_bf16);
  blk.sa_norm_k = advance_off(cur, d_bf16);
  blk.ca_norm_q = advance_off(cur, d_bf16);
  blk.ca_norm_k = advance_off(cur, d_bf16);
  blk.norm3_w = advance_off(cur, d_bf16);
  blk.norm3_b = advance_off(cur, d_bf16);

  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.sa_q);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.sa_k);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.sa_v);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.sa_o);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.ca_q);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.ca_k);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.ca_v);
  layout_linear(arch.dim, arch.dim, is_i8, cur, blk.ca_o);
  layout_linear(arch.ffn_dim, arch.dim, is_i8, cur, blk.ffn0);
  layout_linear(arch.dim, arch.ffn_dim, is_i8, cur, blk.ffn2);

  blk.bytes = round_up(cur, k_align);
}

void push_f16_range(BlockLayout& blk, std::size_t off, std::size_t elems) {
  H3_CHECK(blk.f16_range_count < int(blk.f16_ranges.size()), "relayvsr dit: f16_ranges overflow");
  blk.f16_ranges[static_cast<std::size_t>(blk.f16_range_count++)] = {off, elems};
  blk.needs_f16_cast = true;
}

struct BlockLinearRef {
  const char* stem;
  int rows;
  int cols;
  LinearOffsets off;
};

std::array<BlockLinearRef, 10> block_linears(const ArchConfig& arch, const BlockLayout& blk) noexcept {
  const int d = arch.dim;
  const int f = arch.ffn_dim;
  return {{
      {"self_attn.q", d, d, blk.sa_q},
      {"self_attn.k", d, d, blk.sa_k},
      {"self_attn.v", d, d, blk.sa_v},
      {"self_attn.o", d, d, blk.sa_o},
      {"cross_attn.q", d, d, blk.ca_q},
      {"cross_attn.k", d, d, blk.ca_k},
      {"cross_attn.v", d, d, blk.ca_v},
      {"cross_attn.o", d, d, blk.ca_o},
      {"ffn.0", f, d, blk.ffn0},
      {"ffn.2", d, f, blk.ffn2},
  }};
}

void pack_block_small_bf16(const ArchConfig& arch, const std::string& bp, const BlockLayout& blk, auto&& write_bf16) {
  const std::size_t d = static_cast<std::size_t>(arch.dim);
  write_bf16(bp + "modulation", blk.modulation, 6 * d);
  write_bf16(bp + "self_attn.norm_q.weight", blk.sa_norm_q, d);
  write_bf16(bp + "self_attn.norm_k.weight", blk.sa_norm_k, d);
  write_bf16(bp + "cross_attn.norm_q.weight", blk.ca_norm_q, d);
  write_bf16(bp + "cross_attn.norm_k.weight", blk.ca_norm_k, d);
  write_bf16(bp + "norm3.weight", blk.norm3_w, d);
  write_bf16(bp + "norm3.bias", blk.norm3_b, d);
  for (const BlockLinearRef& lr : block_linears(arch, blk)) {
    write_bf16(bp + lr.stem + ".bias", lr.off.bias, static_cast<std::size_t>(lr.rows));
  }
}

void populate_block_resident(const Safetensors& st, const ArchConfig& arch, const std::string& bp, BlockLayout& blk,
                             std::byte* host_blk, bool keep_f16_for_gpu_cast) {
  auto write_bf16 = [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
    read_into(st, key, reinterpret_cast<__nv_bfloat16*>(host_blk + rel_off), elems);
  };
  pack_block_small_bf16(arch, bp, blk, write_bf16);

  for (const BlockLinearRef& lr : block_linears(arch, blk)) {
    const std::string stem = bp + lr.stem;
    const std::string w_key = stem + ".weight";
    const std::size_t elems = std::size_t(lr.rows) * lr.cols;
    if (arch.weight_format == linear::Format::int8) {
      read_tensor_bytes(st, w_key, host_blk + lr.off.w, elems);
      quant::read_int8_row_scales(st, stem, lr.rows, reinterpret_cast<float*>(host_blk + lr.off.scale));
    } else if (keep_f16_for_gpu_cast && st.at(w_key).dtype == Dtype::f16) {
      read_tensor_bytes(st, w_key, host_blk + lr.off.w, elems * sizeof(__half));
      push_f16_range(blk, lr.off.w, elems);
    } else {
      read_into(st, w_key, reinterpret_cast<__nv_bfloat16*>(host_blk + lr.off.w), elems);
    }
  }
}

void populate_block_unmapped(const std::shared_ptr<const Safetensors>& st_owner, const ArchConfig& arch,
                             const std::string& bp, BlockLayout& blk, Heap& heap) {
  const Safetensors& st = *st_owner;
  auto write_bf16 = [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
    const std::size_t bytes = elems * sizeof(__nv_bfloat16);
    read_into(st, key, reinterpret_cast<__nv_bfloat16*>(heap.host_mut_at(blk.heap_offset + rel_off, bytes)), elems);
  };
  pack_block_small_bf16(arch, bp, blk, write_bf16);

  for (const BlockLinearRef& lr : block_linears(arch, blk)) {
    const std::string stem = bp + lr.stem;
    const std::string w_key = stem + ".weight";
    const TensorView& tv = st.at(w_key);
    const ByteSource bs = st.slice(tv);
    const std::size_t elems = std::size_t(lr.rows) * lr.cols;
    if (arch.weight_format == linear::Format::int8) {
      if (bs.file) {
        heap.borrow_range(blk.heap_offset + lr.off.w, elems, {st_owner, bs.file}, bs.offset_bytes);
      } else {
        read_tensor_bytes(st, w_key, heap.host_mut_at(blk.heap_offset + lr.off.w, elems), elems);
      }
      auto* sc = reinterpret_cast<float*>(
          heap.host_mut_at(blk.heap_offset + lr.off.scale, std::size_t(lr.rows) * sizeof(float)));
      quant::read_int8_row_scales(st, stem, lr.rows, sc);
    } else if (tv.dtype == Dtype::f16 && bs.file) {
      heap.borrow_range(blk.heap_offset + lr.off.w, elems * sizeof(__half), {st_owner, bs.file}, bs.offset_bytes);
      push_f16_range(blk, lr.off.w, elems);
    } else if (tv.dtype == Dtype::bf16 && bs.file) {
      heap.borrow_range(blk.heap_offset + lr.off.w, elems * sizeof(__nv_bfloat16), {st_owner, bs.file},
                        bs.offset_bytes);
    } else {
      const std::size_t bytes = elems * sizeof(__nv_bfloat16);
      read_into(st, w_key, reinterpret_cast<__nv_bfloat16*>(heap.host_mut_at(blk.heap_offset + lr.off.w, bytes)),
                elems);
    }
  }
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
      throw std::runtime_error("relayvsr dit: unsupported dtype for on-the-fly INT8 on " + w_key);
    }
    linear::Weight out_w{};
    out_w.codes = dst_codes;
    out_w.scale = dst_scale;
    out_w.rows = rows;
    out_w.cols = cols;
    linear::int8::quantize_weight(w_f32, std::nullopt, out_w, stream);
  }
};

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
  mix(static_cast<std::uint64_t>(arch.ffn_dim));
  mix(static_cast<std::uint64_t>(arch.weight_format));
  mix(static_cast<std::uint64_t>(fixed_base));
  mix(static_cast<std::uint64_t>(heap_base));
  mix(static_cast<std::uint64_t>(resident_blocks));
  return h;
}

}

void RelayDit::load(std::shared_ptr<const Safetensors> st_owner, const ArchConfig& raw_arch,
                    linear::Format target_format, std::size_t vram_budget_bytes,
                    const std::filesystem::path& spill_dir, cudaStream_t stream) {
  H3_CHECK(st_owner != nullptr, "relayvsr dit::load: null safetensors owner");
  gpu::DeviceGuard dg(device_);
  release_vram();

  const Safetensors& st = *st_owner;
  arch_ = raw_arch;
  arch_.weight_format = target_format;
  const bool on_the_fly_int8 = (target_format == linear::Format::int8 && raw_arch.weight_format != linear::Format::int8);
  const std::string& pfx = arch_.prefix;
  const int lq_c_in = 3 * (4 * arch_.upscale_factor) * (4 * arch_.upscale_factor);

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
    auto alloc_f32 = [&](const std::string& key, std::size_t elems) -> float* {
      auto* dev = b.alloc<float>(elems);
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

    fixed_.pos_cond = alloc_bf16(pfx + "positive_conditioning", std::size_t(arch_.text_len) * arch_.text_dim);
    fixed_.lq_conv1 = make_lin(pfx + "lq_proj_in.conv1", arch_.lq_hidden1, lq_c_in);
    fixed_.lq_norm1 = alloc_bf16(pfx + "lq_proj_in.norm1.weight", static_cast<std::size_t>(arch_.lq_hidden1));

    const std::size_t conv2_elems = std::size_t(arch_.lq_hidden2) * arch_.lq_hidden1 * 9;
    auto* conv2_dev = b.alloc<__nv_bfloat16>(conv2_elems);
    if (host_base) {
      std::vector<__nv_bfloat16> oihw(conv2_elems);
      read_into(st, pfx + "lq_proj_in.conv2.weight", oihw.data(), conv2_elems);
      transpose_conv2d_oihw_to_ohwi(oihw.data(), hptr(conv2_dev), arch_.lq_hidden2, arch_.lq_hidden1, 3, 3);
    }
    fixed_.lq_conv2_w = conv2_dev;
    fixed_.lq_conv2_bias = alloc_f32(pfx + "lq_proj_in.conv2.bias", static_cast<std::size_t>(arch_.lq_hidden2));
    fixed_.lq_norm2 = alloc_bf16(pfx + "lq_proj_in.norm2.weight", static_cast<std::size_t>(arch_.lq_hidden2));
    fixed_.lq_linear = make_lin(pfx + "lq_proj_in.linear", arch_.dim, arch_.lq_hidden2);

    fixed_.patch_embed_w_f32 =
        alloc_f32(pfx + "patch_embedding.weight", std::size_t(arch_.dim) * arch_.in_channels * 4);
    fixed_.patch_embed_bias_f32 = alloc_f32(pfx + "patch_embedding.bias", static_cast<std::size_t>(arch_.dim));

    fixed_.text_emb0 = make_lin(pfx + "text_embedding.0", arch_.dim, arch_.text_dim);
    fixed_.text_emb2 = make_lin(pfx + "text_embedding.2", arch_.dim, arch_.dim);
    fixed_.time_emb0 = make_lin(pfx + "time_embedding.0", arch_.dim, arch_.freq_dim);
    fixed_.time_emb2 = make_lin(pfx + "time_embedding.2", arch_.dim, arch_.dim);
    fixed_.time_proj = make_lin(pfx + "time_projection.1", 6 * arch_.dim, arch_.dim);

    fixed_.head_mod = alloc_bf16(pfx + "head.modulation", std::size_t(2) * arch_.dim);
    fixed_.head_proj = make_lin(pfx + "head.head", 4 * arch_.out_channels, arch_.dim);

    auto* ones_dev = b.alloc<float>(static_cast<std::size_t>(arch_.dim));
    if (host_base) std::fill_n(hptr(ones_dev), arch_.dim, 1.0f);
    fixed_.ones_f32 = ones_dev;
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
    (void)sb.alloc<__nv_bfloat16>(arch_.freq_dim);
    (void)sb.alloc<__nv_bfloat16>(arch_.dim);
    (void)sb.alloc<__nv_bfloat16>(6 * arch_.dim);
    (void)sb.alloc<__nv_bfloat16>(std::size_t(arch_.text_len) * arch_.dim);
    (void)sb.alloc<float>(std::size_t(arch_.depth) * 6 * arch_.dim);
    (void)sb.alloc<float>(arch_.dim);
    (void)sb.alloc<float>(arch_.dim);
    (void)sb.alloc<norm::Range>(1);
    const std::size_t step_bytes = sb.bytes();
    step_arena_.resize(step_bytes);
    Bump rb = Bump::over(step_arena_.at(0), step_bytes);
    t_sin_dev_ = rb.alloc<__nv_bfloat16>(arch_.freq_dim);
    e_dev_ = rb.alloc<__nv_bfloat16>(arch_.dim);
    e0_dev_ = rb.alloc<__nv_bfloat16>(6 * arch_.dim);
    context_dev_ = rb.alloc<__nv_bfloat16>(std::size_t(arch_.text_len) * arch_.dim);
    mod_staging_dev_ = rb.alloc<float>(std::size_t(arch_.depth) * 6 * arch_.dim);
    head_shift_dev_ = rb.alloc<float>(arch_.dim);
    head_scale_dev_ = rb.alloc<float>(arch_.dim);
    range_dev_ = rb.alloc<norm::Range>(1);
    context_ready_ = false;
  }

  blocks_.clear();
  blocks_.resize(static_cast<std::size_t>(arch_.depth));
  std::size_t total_heap_bytes = 0;
  std::vector<std::size_t> blk_sizes(static_cast<std::size_t>(arch_.depth));
  for (int i = 0; i < arch_.depth; ++i) {
    layout_block(arch_, blocks_[static_cast<std::size_t>(i)]);
    blk_sizes[static_cast<std::size_t>(i)] = blocks_[static_cast<std::size_t>(i)].bytes;
    total_heap_bytes += blk_sizes[static_cast<std::size_t>(i)];
  }

  const std::size_t gran = heap_.ensure_granularity();
  const std::size_t reserve_bytes = round_up(total_heap_bytes + std::size_t(arch_.depth) * gran, gran);
  if (!spill_dir.empty()) heap_.set_spill_dir(spill_dir);
  heap_.reserve(reserve_bytes);

  const std::size_t max_blk_bytes = *std::max_element(blk_sizes.begin(), blk_sizes.end());
  const std::size_t quant_stage_overhead =
      on_the_fly_int8 ? (std::size_t(arch_.ffn_dim) * arch_.dim * 8u + max_blk_bytes) : 0u;
  const std::size_t base_work =
      (vram_budget_bytes > 0 && vram_budget_bytes <= (std::size_t(4) << 30)) ? (std::size_t(850) << 20)
                                                                             : (std::size_t(750) << 20);
  const std::size_t est_work_bytes = std::max(base_work, quant_stage_overhead + (std::size_t(256) << 20));
  const std::size_t avail = vram::usable_bytes_or_fallback(
      device_, 0, vram_budget_bytes, fixed_arena_.capacity() + step_arena_.capacity() + est_work_bytes);
  const vram::RingPlan rp = vram::pick_ring_plan(avail, blk_sizes, max_blk_bytes, 24.0, 4.0);
  resident_blocks_ = std::clamp(rp.resident_layers, 0, arch_.depth);
  ring_slots_ = (resident_blocks_ < arch_.depth) ? std::max(1, rp.ring_slots) : 0;
  if (resident_blocks_ < arch_.depth) {
    heap_.reserve_host(reserve_bytes);
    if (ring_slots_ < 2) {
      perf::state().note("relayvsr_ring_slots", "RelayVSR DiT using 1-slot streaming ring under tight VRAM budget");
    }
  }

  if (on_the_fly_int8) {
    log("relayvsr", std::format("quantizing {} blocks on-the-fly to ConvRot-256 INT8 (resident={}/{})", arch_.depth,
                                resident_blocks_, arch_.depth));
    const std::size_t max_mat_elems = std::max(std::size_t(arch_.dim) * arch_.dim, std::size_t(arch_.ffn_dim) * arch_.dim);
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
      auto upload_bf16 = [&](const std::string& key, std::size_t rel_off, std::size_t elems) {
        std::vector<__nv_bfloat16> tmp(elems);
        read_into(st, key, tmp.data(), elems);
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(dst_dev + rel_off, tmp.data(), elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice,
                                   stream));
      };
      pack_block_small_bf16(arch_, bp, blk, upload_bf16);
      for (const BlockLinearRef& lr : block_linears(arch_, blk)) {
        qs.quantize_matrix(st, bp + lr.stem + ".weight", lr.rows, lr.cols, dst_dev + lr.off.w,
                           reinterpret_cast<float*>(dst_dev + lr.off.scale), stream);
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
        populate_block_resident(st, arch_, bp, blk, res_host_stage.data(), true);
        std::byte* dst_dev = reinterpret_cast<std::byte*>(heap_.base()) + blk.heap_offset;
        {
          gpu::StreamSyncGuard sg(stream);
          CUDA_CHECK(cudaMemcpyAsync(dst_dev, res_host_stage.data(), blk.bytes, cudaMemcpyHostToDevice, stream));
        }
        detail::cast_block_f16_ranges(blk, dst_dev, stream);
        blk.needs_f16_cast = false;
        blk.f16_range_count = 0;
      } else {
        populate_block_unmapped(st_owner, arch_, bp, blk, heap_);
      }
    }
  }

  if (resident_blocks_ < arch_.depth) {
    const std::size_t tail_off = blocks_[static_cast<std::size_t>(resident_blocks_)].heap_offset;
    heap_.pin_host_tail(tail_off);
    if (!heap_.host_is_pinned() && heap_.borrowed_bytes() == 0) {
      perf::state().note("relayvsr_host_pin_degraded",
                         "RelayVSR DiT streaming tail running pageable under host RAM cap");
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

void RelayDit::rebudget(std::size_t vram_budget_bytes, cudaStream_t stream) {
  if (!loaded_) return;
  gpu::DeviceGuard dg(device_);
  clear_graph_cache();

  std::vector<std::size_t> blk_sizes(blocks_.size());
  for (std::size_t i = 0; i < blocks_.size(); ++i) blk_sizes[i] = blocks_[i].bytes;
  const std::size_t max_blk = *std::max_element(blk_sizes.begin(), blk_sizes.end());
  const std::size_t owned = heap_.mapped_bytes() + ring_arena_.capacity() + scratch_.capacity();
  const std::size_t est_work = std::size_t(800) << 20;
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
