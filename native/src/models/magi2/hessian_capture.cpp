#include "models/magi2/hessian_capture.h"

#include "core/bump.h"
#include "core/capacity.h"
#include "core/capacity_host.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/json.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "models/magi2/kernels/ops.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::magi2 {
namespace {

namespace fs = std::filesystem;
namespace mh = tela::model::hessian;

constexpr std::size_t k_blas_ws_bytes = std::size_t(16) << 20;
constexpr std::array<const char*, 2> k_av_group_names = {"video", "audio"};

std::size_t dense_slot_group_floats(int dim) {
  if (dim <= 0) return 0u;
  const int blk = std::min(dim, k_convrot_hessian_block);
  TELA_CHECK((dim % blk) == 0, "magi2 hessian: dense dim must be divisible by ConvRot block size");
  const int nblk = dim / blk;
  return static_cast<std::size_t>(nblk) * mh::upper_tri_elems(blk);
}

std::size_t max_dense_layer_tri_floats(const Config& mc) {
  std::size_t max_layer_floats = 0u;
  for (int l = 0; l < mc.num_layers; ++l) {
    std::size_t cur = 2u * dense_slot_group_floats(mc.hidden) + 2u * dense_slot_group_floats(mc.q_dim());
    if (!mc.is_moe_layer(l)) {
      cur += 2u * dense_slot_group_floats(mc.hidden) + 2u * dense_slot_group_floats(mc.intermediate_size);
    } else {
      cur += 2u * dense_slot_group_floats(mc.hidden) + 2u * dense_slot_group_floats(mc.hidden) +
             2u * dense_slot_group_floats(mc.shared_intermediate) + 2u * dense_slot_group_floats(mc.hidden) +
             2u * dense_slot_group_floats(mc.modality_intermediate) +
             2u * dense_slot_group_floats(mc.split_merge_intermediate);
    }
    max_layer_floats = std::max(max_layer_floats, cur);
  }
  return max_layer_floats;
}

std::size_t measure_work_arena_bytes(std::size_t layer_tri_floats) {
  Bump measure = Bump::measure();
  (void)measure.alloc<std::int32_t>(1u);
  (void)measure.alloc<float>(static_cast<std::size_t>(k_convrot_hessian_block) * k_convrot_hessian_block);
  (void)measure.alloc<std::byte>(k_blas_ws_bytes);
  if (layer_tri_floats > 0u) (void)measure.alloc<float>(layer_tri_floats);
  return measure.bytes();
}

void merge_and_write_htri(const fs::path& dst, int count, std::size_t tri_len,
                          std::span<const float> new_sum_or_norm, bool new_is_normalized,
                          std::span<const std::int64_t> new_tokens,
                          std::span<const std::pair<std::string, std::string>> md) {
  const std::size_t total_elems = static_cast<std::size_t>(count) * tri_len;
  TELA_CHECK(new_sum_or_norm.size() == total_elems && new_tokens.size() == static_cast<std::size_t>(count),
             "magi2 hessian: H_tri merge shape mismatch");

  std::vector<float> merged(total_elems, 0.0f);
  std::vector<std::int64_t> merged_tokens(static_cast<std::size_t>(count), 0);

  std::error_code ec;
  if (fs::is_regular_file(dst, ec) && !ec) {
    const Safetensors prev(dst);
    const TensorView& pv = prev.at("H_tri");
    const TensorView& pt = prev.at("tokens");
    TELA_CHECK(pv.dtype == Dtype::f32 && pv.shape.size() == 2 && pv.shape[0] == count &&
                   pv.shape[1] == static_cast<std::int64_t>(tri_len),
               "magi2 hessian: existing H_tri shape mismatch during multi-clip merge");
    TELA_CHECK(pt.dtype == Dtype::i64 && pt.shape.size() == 1 && pt.shape[0] == count,
               "magi2 hessian: existing tokens shape mismatch during multi-clip merge");
    std::memcpy(merged.data(), pv.data, pv.bytes);
    std::memcpy(merged_tokens.data(), pt.data, pt.bytes);
  }

  for (int i = 0; i < count; ++i) {
    const std::int64_t n_old = merged_tokens[static_cast<std::size_t>(i)];
    const std::int64_t n_new = new_tokens[static_cast<std::size_t>(i)];
    const std::size_t base = static_cast<std::size_t>(i) * tri_len;
    if (n_new <= 0) continue;
    const std::int64_t n_tot = n_old + n_new;
    const double inv_tot = 1.0 / static_cast<double>(n_tot);
    const double w_old = static_cast<double>(n_old);
    const double w_new = new_is_normalized ? static_cast<double>(n_new) : 1.0;
    for (std::size_t j = 0; j < tri_len; ++j) {
      const double sum = static_cast<double>(merged[base + j]) * w_old +
                         static_cast<double>(new_sum_or_norm[base + j]) * w_new;
      merged[base + j] = static_cast<float>(sum * inv_tot);
    }
    merged_tokens[static_cast<std::size_t>(i)] = n_tot;
  }

  const std::vector<std::pair<std::string, TensorView>> views = {
      {"H_tri",
       TensorView{
           .dtype = Dtype::f32,
           .shape = {static_cast<std::int64_t>(count), static_cast<std::int64_t>(tri_len)},
           .data = reinterpret_cast<const std::byte*>(merged.data()),
           .bytes = merged.size() * sizeof(float),
       }},
      {"tokens",
       TensorView{
           .dtype = Dtype::i64,
           .shape = {static_cast<std::int64_t>(count)},
           .data = reinterpret_cast<const std::byte*>(merged_tokens.data()),
           .bytes = merged_tokens.size() * sizeof(std::int64_t),
       }},
  };
  write_safetensors(dst, views, md);
}

}  // namespace

std::size_t HessianCapture::required_vram_bytes(const Config& mc) {
  validate(mc);
  std::size_t total = measure_work_arena_bytes(max_dense_layer_tri_floats(mc));
  if (mc.moe_experts > 0 && mc.moe_last_layer >= mc.moe_first_layer && mc.moe_heads > 0) {
    const int d_head = mc.moe_d_head();
    const int e_inter = mc.expert_intermediate;
    const int max_dim = std::max(d_head, e_inter);
    const int small_dim = (d_head != e_inter) ? std::min(d_head, e_inter) : 0;
    total += mh::Capture::required_vram_bytes(max_dim, small_dim, 0);
  }
  return total;
}

HessianCapture::HessianCapture(const HessianCaptureConfig& cfg) : cfg_(cfg) {
  const gpu::DeviceGuard dg(cfg_.device);
  validate(cfg_.model_cfg);
  validate_hessian_output_dir(cfg_.out_dir, cfg_.checkpoint_hash);

  const Config& mc = cfg_.model_cfg;
  const std::size_t need_vram = required_vram_bytes(mc);
  if (const auto vinfo = cuda::try_device_vram_info(cfg_.device); vinfo.has_value()) {
    TELA_CHECK(need_vram <= vinfo->free_bytes,
               "magi2 hessian: capture requires " + std::to_string(need_vram >> 20) + " MiB VRAM, only " +
                   std::to_string(vinfo->free_bytes >> 20) + " MiB free");
  }
  layer_dense_.resize(static_cast<std::size_t>(mc.num_layers));
  std::size_t dense_disk_bytes = 0u;
  std::size_t max_layer_floats = 0u;

  for (int l = 0; l < mc.num_layers; ++l) {
    LayerDenseSlots& ld = layer_dense_[static_cast<std::size_t>(l)];
    std::size_t cur_floats = 0u;
    auto add_slot = [&](std::string tag, int dim) -> int {
      if (dim <= 0) return -1;
      const int blk = std::min(dim, k_convrot_hessian_block);
      TELA_CHECK((dim % blk) == 0, "magi2 hessian: dense dim must be divisible by ConvRot block size");
      const int nblk = dim / blk;
      const std::size_t tri_len = mh::upper_tri_elems(blk);
      const std::size_t group_floats = static_cast<std::size_t>(nblk) * tri_len;
      DenseSlot ds{};
      ds.tag = std::move(tag);
      ds.dim = dim;
      ds.blk = blk;
      ds.nblk = nblk;
      ds.tri_len = tri_len;
      ds.dev_off_floats[0] = cur_floats;
      cur_floats += group_floats;
      ds.dev_off_floats[1] = cur_floats;
      cur_floats += group_floats;
      dense_disk_bytes += 2u * group_floats * sizeof(float);
      const int idx = static_cast<int>(ld.slots.size());
      ld.slots.push_back(std::move(ds));
      return idx;
    };

    ld.qkv = add_slot("qkv", mc.hidden);
    ld.proj = add_slot("proj", mc.q_dim());
    if (!mc.is_moe_layer(l)) {
      ld.mm_gu = add_slot("mm_gate_up", mc.hidden);
      ld.mm_dn = add_slot("mm_down", mc.intermediate_size);
    } else {
      ld.split = add_slot("split", mc.hidden);
      ld.shared_gu = add_slot("shared_gate_up", mc.hidden);
      ld.shared_dn = add_slot("shared_down", mc.shared_intermediate);
      ld.modality_gu = add_slot("modality_gate_up", mc.hidden);
      ld.modality_dn = add_slot("modality_down", mc.modality_intermediate);
      ld.merge = add_slot("merge", mc.split_merge_intermediate);
    }
    max_layer_floats = std::max(max_layer_floats, cur_floats);
  }

  std::vector<mh::LayerSpec> moe_layers;
  std::size_t moe_disk_bytes = 0u;
  std::size_t max_moe_layer_bytes = 0u;
  if (mc.moe_experts > 0 && mc.moe_last_layer >= mc.moe_first_layer) {
    const int n_moe_layers = mc.moe_last_layer - mc.moe_first_layer + 1;
    const std::size_t slots = static_cast<std::size_t>(n_moe_layers) * static_cast<std::size_t>(mc.moe_heads);
    moe_w13_idx_.assign(slots, -1);
    moe_w2_idx_.assign(slots, -1);
    const int d_head = mc.moe_d_head();
    const std::size_t per_layer_b = static_cast<std::size_t>(mc.moe_heads) *
                                    (mh::upper_tri_elems(d_head) + mh::upper_tri_elems(mc.expert_intermediate)) *
                                    sizeof(float);
    max_moe_layer_bytes = per_layer_b;
    for (int l = mc.moe_first_layer; l <= mc.moe_last_layer; ++l) {
      for (int h = 0; h < mc.moe_heads; ++h) {
        const std::size_t slot =
            static_cast<std::size_t>(l - mc.moe_first_layer) * static_cast<std::size_t>(mc.moe_heads) +
            static_cast<std::size_t>(h);
        moe_w13_idx_[slot] = static_cast<int>(moe_layers.size());
        moe_layers.push_back(mh::LayerSpec{
            .name = std::format("layer_{:02d}_h{:02d}_w13", l, h),
            .block = l,
            .dim = d_head,
        });
        moe_w2_idx_[slot] = static_cast<int>(moe_layers.size());
        moe_layers.push_back(mh::LayerSpec{
            .name = std::format("layer_{:02d}_h{:02d}_w2", l, h),
            .block = l,
            .dim = mc.expert_intermediate,
        });
      }
      moe_disk_bytes += per_layer_b;
    }
  }

  const std::size_t disk_need = dense_disk_bytes + moe_disk_bytes + max_moe_layer_bytes + (std::size_t(4) << 20);
  fs::create_directories(cfg_.out_dir);
  fs::create_directories(cfg_.out_dir / "dense" / k_av_group_names[0]);
  fs::create_directories(cfg_.out_dir / "dense" / k_av_group_names[1]);
  disk_grant_ = cuda::reserve_disk(cfg_.out_dir, disk_need);

  layer_tri_floats_ = max_layer_floats;
  auto layout_work = [&](Bump& b) {
    d_bad_flag_ = b.alloc<std::int32_t>(1u);
    d_gram_ws_ = b.alloc<float>(static_cast<std::size_t>(k_convrot_hessian_block) * k_convrot_hessian_block);
    d_blas_ws_ = b.alloc<std::byte>(k_blas_ws_bytes);
    d_layer_tri_ = (layer_tri_floats_ > 0u) ? b.alloc<float>(layer_tri_floats_) : nullptr;
  };
  Bump measure = Bump::measure();
  layout_work(measure);
  work_arena_.resize(measure.bytes());
  Bump bump = Bump::over(work_arena_.at(0), work_arena_.capacity());
  layout_work(bump);
  if (layer_tri_floats_ > 0u) {
    h_layer_tri_.resize(layer_tri_floats_);
  }

  if (!moe_layers.empty()) {
    mh::CaptureConfig mcfg{};
    mcfg.out_dir = cfg_.out_dir / ".moe_stage";
    mcfg.layers = std::move(moe_layers);
    mcfg.reservoir_tokens = 0;
    mcfg.save_safetensors = false;
    mcfg.group_names = {"moe"};
    mcfg.scales_filename = "moe-act-scales.safetensors";
    moe_cap_ = std::make_unique<mh::Capture>(mcfg);
  }

  recorded_steps_.reserve(std::max<std::size_t>(cfg_.capture_steps.size(), 16u));
}

HessianCapture::~HessianCapture() noexcept {
  if (!finalized_ && !cfg_.out_dir.empty()) {
    std::error_code ec;
    fs::remove_all(cfg_.out_dir / ".moe_stage", ec);
  }
}

void HessianCapture::begin_step(int step) {
  if (step < 0) {
    active_ = false;
    return;
  }
  if (cfg_.capture_steps.empty()) {
    active_ = true;
  } else {
    active_ = std::find(cfg_.capture_steps.begin(), cfg_.capture_steps.end(), step) != cfg_.capture_steps.end();
  }
  if (active_) {
    if (std::find(recorded_steps_.begin(), recorded_steps_.end(), step) == recorded_steps_.end()) {
      recorded_steps_.push_back(step);
    }
  }
}

std::size_t HessianCapture::vram_bytes() const noexcept {
  std::size_t total = work_arena_.capacity();
  if (moe_cap_) total += moe_cap_->vram_bytes();
  return total;
}

void HessianCapture::check_finite_async(const __nv_bfloat16* x_dev, std::size_t elems, cudaStream_t stream) {
  if (elems == 0u || x_dev == nullptr) return;
  if (!any_finite_checked_) {
    CUDA_CHECK(cudaMemsetAsync(d_bad_flag_, 0, sizeof(std::int32_t), stream));
    any_finite_checked_ = true;
  }
  tela::magi2::ops::check_all_finite_bf16(x_dev, elems, d_bad_flag_, stream);
}

void HessianCapture::verify_and_reset_finite(cudaStream_t stream) {
  if (!any_finite_checked_) return;
  std::int32_t bad = 0;
  CUDA_CHECK(cudaMemcpyAsync(&bad, d_bad_flag_, sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  any_finite_checked_ = false;
  TELA_CHECK(bad == 0, "magi2 hessian: non-finite (NaN/Inf) activation rejected before Gram flush");
}

void HessianCapture::record_dense(int layer, int slot_idx, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                  const std::array<int, 3>& sizes, cudaStream_t stream) {
  if (!active_ || slot_idx < 0 || rows <= 0 || x_dev == nullptr) return;
  const gpu::DeviceGuard dg(cfg_.device);
  DenseSlot& ds = layer_dense_.at(static_cast<std::size_t>(layer)).slots.at(static_cast<std::size_t>(slot_idx));
  const std::array<std::pair<int, int>, 2> group_ranges = {{
      {0, sizes[0]},
      {sizes[0], sizes[0] + sizes[1]},
  }};
  bool checked = false;
  for (int g = 0; g < 2; ++g) {
    const int b = std::max(group_ranges[static_cast<std::size_t>(g)].first, row_offset);
    const int e = std::min(group_ranges[static_cast<std::size_t>(g)].second, row_offset + rows);
    if (e <= b) continue;
    const int len = e - b;
    const __nv_bfloat16* sub_x = x_dev + std::size_t(b - row_offset) * static_cast<std::size_t>(ds.dim);
    if (!checked) {
      check_finite_async(x_dev, static_cast<std::size_t>(rows) * static_cast<std::size_t>(ds.dim), stream);
      checked = true;
    }
    const bool accum = (ds.tokens[static_cast<std::size_t>(g)] > 0u);
    float* dst = d_layer_tri_ + ds.dev_off_floats[static_cast<std::size_t>(g)];
    mh::block_diag_gram_upper_tri(sub_x, len, ds.dim, k_convrot_hessian_block, d_gram_ws_, dst, d_blas_ws_,
                                  k_blas_ws_bytes, accum, stream);
    ds.tokens[static_cast<std::size_t>(g)] += static_cast<std::uint64_t>(len);
  }
}

void HessianCapture::record_qkv(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(layer, layer_dense_.at(static_cast<std::size_t>(layer)).qkv, x_dev, rows, row_offset, sizes, stream);
}

void HessianCapture::record_proj(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                 const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(layer, layer_dense_.at(static_cast<std::size_t>(layer)).proj, x_dev, rows, row_offset, sizes, stream);
}

void HessianCapture::record_mm_gate_up(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                       const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(layer, layer_dense_.at(static_cast<std::size_t>(layer)).mm_gu, x_dev, rows, row_offset, sizes, stream);
}

void HessianCapture::record_mm_down(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                    const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(layer, layer_dense_.at(static_cast<std::size_t>(layer)).mm_dn, x_dev, rows, row_offset, sizes, stream);
}

void HessianCapture::record_split(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                  const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(layer, layer_dense_.at(static_cast<std::size_t>(layer)).split, x_dev, rows, row_offset, sizes, stream);
}

void HessianCapture::record_shared_gate_up(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                           const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(layer, layer_dense_.at(static_cast<std::size_t>(layer)).shared_gu, x_dev, rows, row_offset, sizes,
               stream);
}

void HessianCapture::record_shared_down(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                        const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(layer, layer_dense_.at(static_cast<std::size_t>(layer)).shared_dn, x_dev, rows, row_offset, sizes,
               stream);
}

void HessianCapture::record_modality_gate_up(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                             const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(layer, layer_dense_.at(static_cast<std::size_t>(layer)).modality_gu, x_dev, rows, row_offset, sizes,
               stream);
}

void HessianCapture::record_modality_down(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                          const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(layer, layer_dense_.at(static_cast<std::size_t>(layer)).modality_dn, x_dev, rows, row_offset, sizes,
               stream);
}

void HessianCapture::record_merge(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                  const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(layer, layer_dense_.at(static_cast<std::size_t>(layer)).merge, x_dev, rows, row_offset, sizes, stream);
}

int HessianCapture::moe_w13_index(int layer, int head) const noexcept {
  const Config& mc = cfg_.model_cfg;
  if (!mc.is_moe_layer(layer) || head < 0 || head >= mc.moe_heads) return -1;
  const std::size_t slot =
      static_cast<std::size_t>(layer - mc.moe_first_layer) * static_cast<std::size_t>(mc.moe_heads) +
      static_cast<std::size_t>(head);
  return (slot < moe_w13_idx_.size()) ? moe_w13_idx_[slot] : -1;
}

int HessianCapture::moe_w2_index(int layer, int head) const noexcept {
  const Config& mc = cfg_.model_cfg;
  if (!mc.is_moe_layer(layer) || head < 0 || head >= mc.moe_heads) return -1;
  const std::size_t slot =
      static_cast<std::size_t>(layer - mc.moe_first_layer) * static_cast<std::size_t>(mc.moe_heads) +
      static_cast<std::size_t>(head);
  return (slot < moe_w2_idx_.size()) ? moe_w2_idx_[slot] : -1;
}

void HessianCapture::record_moe_w13(int layer, int head, const __nv_bfloat16* x_dev, int rows, cudaStream_t stream) {
  if (!active_ || !moe_cap_ || rows <= 0 || x_dev == nullptr) return;
  const gpu::DeviceGuard dg(cfg_.device);
  const int idx = moe_w13_index(layer, head);
  if (idx < 0) return;
  const int dim = cfg_.model_cfg.moe_d_head();
  check_finite_async(x_dev, static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim), stream);
  const std::array<mh::GroupSpan, 1> span = {mh::GroupSpan{.begin = 0, .end = rows, .group = 0}};
  moe_cap_->record_spans(idx, x_dev, rows, 0, span, stream);
}

void HessianCapture::record_moe_w2(int layer, int head, const __nv_bfloat16* x_dev, int rows, cudaStream_t stream) {
  if (!active_ || !moe_cap_ || rows <= 0 || x_dev == nullptr) return;
  const gpu::DeviceGuard dg(cfg_.device);
  const int idx = moe_w2_index(layer, head);
  if (idx < 0) return;
  const int dim = cfg_.model_cfg.expert_intermediate;
  check_finite_async(x_dev, static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim), stream);
  const std::array<mh::GroupSpan, 1> span = {mh::GroupSpan{.begin = 0, .end = rows, .group = 0}};
  moe_cap_->record_spans(idx, x_dev, rows, 0, span, stream);
}

void HessianCapture::flush_dense_layer(int layer, cudaStream_t stream) {
  LayerDenseSlots& ld = layer_dense_.at(static_cast<std::size_t>(layer));
  std::size_t active_floats = 0u;
  bool any_recorded = false;
  for (const DenseSlot& ds : ld.slots) {
    if (ds.tokens[0] > 0u || ds.tokens[1] > 0u) any_recorded = true;
    active_floats = std::max(active_floats, ds.dev_off_floats[1] + static_cast<std::size_t>(ds.nblk) * ds.tri_len);
  }
  if (!any_recorded || active_floats == 0u) return;

  CUDA_CHECK(cudaMemcpyAsync(h_layer_tri_.data(), d_layer_tri_, active_floats * sizeof(float), cudaMemcpyDeviceToHost,
                             stream));
  gpu::sync_download(stream);

  for (DenseSlot& ds : ld.slots) {
    const std::size_t group_floats = static_cast<std::size_t>(ds.nblk) * ds.tri_len;
    for (int g = 0; g < 2; ++g) {
      const std::uint64_t tok = ds.tokens[static_cast<std::size_t>(g)];
      if (tok == 0u) continue;
      const fs::path dst =
          cfg_.out_dir / "dense" / k_av_group_names[static_cast<std::size_t>(g)] /
          std::format("layer_{:02d}_{}.safetensors", layer, ds.tag);
      const std::vector<std::int64_t> block_tokens(static_cast<std::size_t>(ds.nblk), static_cast<std::int64_t>(tok));
      const std::vector<std::pair<std::string, std::string>> md = {
          {"family", "magi2"},
          {"schema", "H_tri"},
          {"layout", "convrot_block_diag"},
          {"layer", std::to_string(layer)},
          {"projection", ds.tag},
          {"group", k_av_group_names[static_cast<std::size_t>(g)]},
          {"dim", std::to_string(ds.dim)},
          {"block_size", std::to_string(ds.blk)},
          {"checkpoint_hash", cfg_.checkpoint_hash},
      };
      merge_and_write_htri(
          dst, ds.nblk, ds.tri_len,
          std::span<const float>(h_layer_tri_.data() + ds.dev_off_floats[static_cast<std::size_t>(g)], group_floats),
          false, block_tokens, md);
      ds.tokens[static_cast<std::size_t>(g)] = 0u;
    }
  }
}

void HessianCapture::flush_layer(int layer, cudaStream_t stream) {
  const gpu::DeviceGuard dg(cfg_.device);
  verify_and_reset_finite(stream);
  if (layer >= 0 && layer < cfg_.model_cfg.num_layers) {
    flush_dense_layer(layer, stream);
  }
  if (moe_cap_) moe_cap_->flush_pending(stream);
}

void HessianCapture::export_moe_htri() {
  if (!moe_cap_) return;
  const Config& mc = cfg_.model_cfg;
  const fs::path moe_group_dir = cfg_.out_dir / ".moe_stage" / "moe";
  std::unordered_map<std::string, mh::LoadedEntry> entries;
  std::error_code ec;
  if (fs::is_regular_file(moe_group_dir / "manifest.json", ec) && !ec) {
    for (mh::LoadedEntry& e : mh::read_manifest(moe_group_dir)) {
      entries.emplace(e.name, std::move(e));
    }
  }

  const int heads = mc.moe_heads;
  const int d_head = mc.moe_d_head();
  const int d_exp = mc.expert_intermediate;
  const std::size_t tri_w13 = mh::upper_tri_elems(d_head);
  const std::size_t tri_w2 = mh::upper_tri_elems(d_exp);

  auto write_layer_mat = [&](int l, const char* tag, int dim, std::size_t tri_len) {
    std::vector<float> stacked(static_cast<std::size_t>(heads) * tri_len, 0.0f);
    std::vector<std::int64_t> tokens(static_cast<std::size_t>(heads), 0);
    for (int h = 0; h < heads; ++h) {
      const std::string key = std::format("layer_{:02d}_h{:02d}_{}", l, h, tag);
      const auto it = entries.find(key);
      if (it == entries.end() || it->second.tokens == 0u) continue;
      const std::vector<float> tri = mh::load_upper_tri(moe_group_dir, it->second);
      TELA_CHECK(tri.size() == tri_len, "magi2 hessian: unexpected MoE upper-tri length");
      std::memcpy(stacked.data() + static_cast<std::size_t>(h) * tri_len, tri.data(), tri_len * sizeof(float));
      tokens[static_cast<std::size_t>(h)] = static_cast<std::int64_t>(it->second.tokens);
    }

    const std::vector<std::pair<std::string, std::string>> md = {
        {"family", "magi2"},
        {"schema", "H_tri"},
        {"layer", std::to_string(l)},
        {"matrix", tag},
        {"dim", std::to_string(dim)},
        {"checkpoint_hash", cfg_.checkpoint_hash},
    };
    const fs::path dst = cfg_.out_dir / std::format("layer_{:02d}_{}.safetensors", l, tag);
    merge_and_write_htri(dst, heads, tri_len, stacked, true, tokens, md);
  };

  for (int l = mc.moe_first_layer; l <= mc.moe_last_layer; ++l) {
    write_layer_mat(l, "w13", d_head, tri_w13);
    write_layer_mat(l, "w2", d_exp, tri_w2);
    fs::remove(moe_group_dir / std::format("block_{:02d}.bin", l), ec);
  }
  fs::remove_all(cfg_.out_dir / ".moe_stage", ec);
}

void HessianCapture::write_manifest() {
  const Config& mc = cfg_.model_cfg;
  int prior_clips = 0;
  std::error_code ec;
  const fs::path mpath = cfg_.out_dir / "manifest.json";
  if (fs::is_regular_file(mpath, ec) && !ec) {
    const nlohmann::json prev = parse::json_checked(os::read_file_bounded(mpath, std::size_t(4) << 20, "manifest.json"));
    prior_clips = prev.value("clips", 0);
  }

  nlohmann::ordered_json moe_files = nlohmann::ordered_json::array();
  if (mc.moe_experts > 0 && mc.moe_last_layer >= mc.moe_first_layer) {
    for (int l = mc.moe_first_layer; l <= mc.moe_last_layer; ++l) {
      moe_files.push_back(std::format("layer_{:02d}_w13.safetensors", l));
      moe_files.push_back(std::format("layer_{:02d}_w2.safetensors", l));
    }
  }
  nlohmann::ordered_json dense_files = nlohmann::ordered_json::array();
  for (int l = 0; l < mc.num_layers; ++l) {
    for (const DenseSlot& ds : layer_dense_[static_cast<std::size_t>(l)].slots) {
      for (const char* gname : k_av_group_names) {
        const fs::path rel = fs::path("dense") / gname / std::format("layer_{:02d}_{}.safetensors", l, ds.tag);
        if (fs::is_regular_file(cfg_.out_dir / rel, ec) && !ec) {
          dense_files.push_back(parse::utf8_from_path(rel));
        }
      }
    }
  }

  nlohmann::ordered_json j = {
      {"family", "magi2"},
      {"schema", "H_tri"},
      {"dense_layout", "convrot_block_diag"},
      {"convrot_block_size", k_convrot_hessian_block},
      {"checkpoint_hash", cfg_.checkpoint_hash},
      {"clips", prior_clips + 1},
      {"num_layers", mc.num_layers},
      {"moe_first_layer", mc.moe_first_layer},
      {"moe_last_layer", mc.moe_last_layer},
      {"moe_heads", mc.moe_heads},
      {"moe_d_head", mc.moe_d_head()},
      {"expert_intermediate", mc.expert_intermediate},
      {"captured_steps", recorded_steps_},
      {"dense_dir", "dense"},
      {"dense_files", std::move(dense_files)},
      {"moe_files", std::move(moe_files)},
      {"provenance",
       {
           {"dataset_repo", cfg_.provenance.dataset_repo},
           {"family_path", cfg_.provenance.family_path},
           {"manifest_sha256", cfg_.provenance.manifest_sha256},
           {"dataset_rev", cfg_.provenance.dataset_rev},
       }},
  };
  write_bytes_atomic(mpath, j.dump(2) + "\n");
}

void HessianCapture::finalize(cudaStream_t stream) {
  if (finalized_) return;
  const gpu::DeviceGuard dg(cfg_.device);
  verify_and_reset_finite(stream);
  for (int l = 0; l < cfg_.model_cfg.num_layers; ++l) {
    flush_dense_layer(l, stream);
  }
  if (moe_cap_) moe_cap_->finalize(stream);
  export_moe_htri();
  write_manifest();
  finalized_ = true;
}

}  // namespace tela::models::magi2
