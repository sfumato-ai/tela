#include "models/magi2/hessian_capture.h"

#include "core/capacity_host.h"
#include "core/check.h"
#include "core/cuda_raii.h"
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

constexpr int k_max_dense_gram_dim = 8192;
constexpr std::size_t k_max_capture_vram_bytes = std::size_t(512) << 20;

std::array<mh::GroupSpan, 2> make_av_spans(const std::array<int, 3>& sizes) noexcept {
  return {
      mh::GroupSpan{.begin = 0, .end = sizes[0], .group = 0},
      mh::GroupSpan{.begin = sizes[0], .end = sizes[0] + sizes[1], .group = 1},
  };
}

}  // namespace

HessianCapture::HessianCapture(const HessianCaptureConfig& cfg) : cfg_(cfg) {
  validate(cfg_.model_cfg);
  validate_hessian_output_dir(cfg_.out_dir, cfg_.checkpoint_hash);

  const Config& mc = cfg_.model_cfg;
  std::vector<mh::LayerSpec> dense_layers;
  dense_idx_.assign(static_cast<std::size_t>(mc.num_layers), DenseLayerIndices{});

  auto add_dense = [&](int l, std::string suffix, int dim) -> int {
    if (dim <= 0 || dim > k_max_dense_gram_dim) return -1;
    const int idx = static_cast<int>(dense_layers.size());
    dense_layers.push_back(mh::LayerSpec{
        .name = std::format("block.layers.{}.{}", l, suffix),
        .block = l,
        .dim = dim,
    });
    return idx;
  };

  for (int l = 0; l < mc.num_layers; ++l) {
    DenseLayerIndices& di = dense_idx_[static_cast<std::size_t>(l)];
    di.qkv = add_dense(l, "attention.linear_qkv", mc.hidden);
    di.proj = add_dense(l, "attention.linear_proj", mc.q_dim());
    if (!mc.is_moe_layer(l)) {
      di.mm_gu = add_dense(l, "mlp.gate_up_proj", mc.hidden);
      di.mm_dn = add_dense(l, "mlp.down_proj", mc.intermediate_size);
    } else {
      di.split = add_dense(l, "mlp.split_linear", mc.hidden);
      di.shared_gu = add_dense(l, "mlp.shared_gate_up_proj", mc.hidden);
      di.shared_dn = add_dense(l, "mlp.shared_down_proj", mc.shared_intermediate);
      di.merge = add_dense(l, "mlp.merge_linear", mc.split_merge_intermediate);
    }
  }

  std::vector<mh::LayerSpec> moe_layers;
  if (mc.moe_experts > 0 && mc.moe_last_layer >= mc.moe_first_layer) {
    const int n_moe_layers = mc.moe_last_layer - mc.moe_first_layer + 1;
    const std::size_t slots = static_cast<std::size_t>(n_moe_layers) * static_cast<std::size_t>(mc.moe_heads);
    moe_w13_idx_.assign(slots, -1);
    moe_w2_idx_.assign(slots, -1);
    const int d_head = mc.moe_d_head();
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
    }
  }

  std::size_t disk_need = 0u;
  for (const mh::LayerSpec& ls : dense_layers) {
    disk_need += 2u * mh::upper_tri_elems(ls.dim) * sizeof(float);
  }
  for (const mh::LayerSpec& ls : moe_layers) {
    disk_need += 2u * mh::upper_tri_elems(ls.dim) * sizeof(float);
  }
  disk_need += std::size_t(4) << 20;

  fs::create_directories(cfg_.out_dir);
  disk_grant_ = cuda::reserve_disk(cfg_.out_dir, disk_need);

  flag_arena_.resize(256u);
  d_bad_flag_ = reinterpret_cast<std::int32_t*>(flag_arena_.at(0));

  if (!dense_layers.empty()) {
    mh::CaptureConfig dcfg{};
    dcfg.out_dir = cfg_.out_dir / "dense";
    dcfg.layers = std::move(dense_layers);
    dcfg.reservoir_tokens = 0;
    dcfg.save_safetensors = false;
    dcfg.group_names = {"video", "audio"};
    dcfg.scales_filename = "magi2-act-scales.safetensors";
    dense_cap_ = std::make_unique<mh::Capture>(dcfg);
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

  TELA_CHECK(vram_bytes() < k_max_capture_vram_bytes,
             "magi2 hessian: capture VRAM overhead must remain strictly < 512 MiB");
}

void HessianCapture::begin_step(int step) noexcept {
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
  std::size_t total = flag_arena_.capacity();
  if (dense_cap_) total += dense_cap_->vram_bytes();
  if (moe_cap_) total += moe_cap_->vram_bytes();
  return total;
}

void HessianCapture::check_finite(const __nv_bfloat16* x_dev, std::size_t elems, const char* label,
                                  cudaStream_t stream) {
  if (elems == 0u || x_dev == nullptr) return;
  CUDA_CHECK(cudaMemsetAsync(d_bad_flag_, 0, sizeof(std::int32_t), stream));
  tela::magi2::ops::check_all_finite_bf16(x_dev, elems, d_bad_flag_, stream);
  std::int32_t bad = 0;
  CUDA_CHECK(cudaMemcpyAsync(&bad, d_bad_flag_, sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  TELA_CHECK(bad == 0, std::string("magi2 hessian: non-finite (NaN/Inf) activation rejected before Gram at ") + label);
}

void HessianCapture::record_dense(int idx, int dim, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                  const std::array<int, 3>& sizes, const char* label, cudaStream_t stream) {
  if (!active_ || !dense_cap_ || idx < 0 || rows <= 0 || x_dev == nullptr) return;
  const auto spans = make_av_spans(sizes);
  bool any_av = false;
  for (const mh::GroupSpan& sp : spans) {
    if (std::min(sp.end, row_offset + rows) > std::max(sp.begin, row_offset)) {
      any_av = true;
      break;
    }
  }
  if (!any_av) return;
  check_finite(x_dev, static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim), label, stream);
  dense_cap_->record_spans(idx, x_dev, rows, row_offset, spans, stream);
}

void HessianCapture::record_qkv(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(dense_idx_.at(static_cast<std::size_t>(layer)).qkv, cfg_.model_cfg.hidden, x_dev, rows, row_offset,
               sizes, "attention.linear_qkv", stream);
}

void HessianCapture::record_proj(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                 const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(dense_idx_.at(static_cast<std::size_t>(layer)).proj, cfg_.model_cfg.q_dim(), x_dev, rows, row_offset,
               sizes, "attention.linear_proj", stream);
}

void HessianCapture::record_mm_gate_up(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                       const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(dense_idx_.at(static_cast<std::size_t>(layer)).mm_gu, cfg_.model_cfg.hidden, x_dev, rows, row_offset,
               sizes, "mlp.gate_up_proj", stream);
}

void HessianCapture::record_mm_down(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                    const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(dense_idx_.at(static_cast<std::size_t>(layer)).mm_dn, cfg_.model_cfg.intermediate_size, x_dev, rows,
               row_offset, sizes, "mlp.down_proj", stream);
}

void HessianCapture::record_split(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                  const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(dense_idx_.at(static_cast<std::size_t>(layer)).split, cfg_.model_cfg.hidden, x_dev, rows, row_offset,
               sizes, "mlp.split_linear", stream);
}

void HessianCapture::record_shared_gate_up(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                           const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(dense_idx_.at(static_cast<std::size_t>(layer)).shared_gu, cfg_.model_cfg.hidden, x_dev, rows, row_offset,
               sizes, "mlp.shared_gate_up_proj", stream);
}

void HessianCapture::record_shared_down(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                        const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(dense_idx_.at(static_cast<std::size_t>(layer)).shared_dn, cfg_.model_cfg.shared_intermediate, x_dev,
               rows, row_offset, sizes, "mlp.shared_down_proj", stream);
}

void HessianCapture::record_merge(int layer, const __nv_bfloat16* x_dev, int rows, int row_offset,
                                  const std::array<int, 3>& sizes, cudaStream_t stream) {
  record_dense(dense_idx_.at(static_cast<std::size_t>(layer)).merge, cfg_.model_cfg.split_merge_intermediate, x_dev,
               rows, row_offset, sizes, "mlp.merge_linear", stream);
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
  const int idx = moe_w13_index(layer, head);
  if (idx < 0) return;
  const int dim = cfg_.model_cfg.moe_d_head();
  check_finite(x_dev, static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim), "moe.W_gate_up", stream);
  const std::array<mh::GroupSpan, 1> span = {mh::GroupSpan{.begin = 0, .end = rows, .group = 0}};
  moe_cap_->record_spans(idx, x_dev, rows, 0, span, stream);
}

void HessianCapture::record_moe_w2(int layer, int head, const __nv_bfloat16* x_dev, int rows, cudaStream_t stream) {
  if (!active_ || !moe_cap_ || rows <= 0 || x_dev == nullptr) return;
  const int idx = moe_w2_index(layer, head);
  if (idx < 0) return;
  const int dim = cfg_.model_cfg.expert_intermediate;
  check_finite(x_dev, static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim), "moe.W_down", stream);
  const std::array<mh::GroupSpan, 1> span = {mh::GroupSpan{.begin = 0, .end = rows, .group = 0}};
  moe_cap_->record_spans(idx, x_dev, rows, 0, span, stream);
}

void HessianCapture::flush_layer(cudaStream_t stream) {
  if (dense_cap_) dense_cap_->flush_pending(stream);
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

    const std::vector<std::pair<std::string, TensorView>> views = {
        {"H_tri",
         TensorView{
             .dtype = Dtype::f32,
             .shape = {static_cast<std::int64_t>(heads), static_cast<std::int64_t>(tri_len)},
             .data = reinterpret_cast<const std::byte*>(stacked.data()),
             .bytes = stacked.size() * sizeof(float),
         }},
        {"tokens",
         TensorView{
             .dtype = Dtype::i64,
             .shape = {static_cast<std::int64_t>(heads)},
             .data = reinterpret_cast<const std::byte*>(tokens.data()),
             .bytes = tokens.size() * sizeof(std::int64_t),
         }},
    };
    const std::vector<std::pair<std::string, std::string>> md = {
        {"family", "magi2"},
        {"schema", "H_tri"},
        {"layer", std::to_string(l)},
        {"matrix", tag},
        {"dim", std::to_string(dim)},
        {"checkpoint_hash", cfg_.checkpoint_hash},
    };
    const fs::path dst = cfg_.out_dir / std::format("layer_{:02d}_{}.safetensors", l, tag);
    write_safetensors(dst, views, md);
  };

  for (int l = mc.moe_first_layer; l <= mc.moe_last_layer; ++l) {
    write_layer_mat(l, "w13", d_head, tri_w13);
    write_layer_mat(l, "w2", d_exp, tri_w2);
  }
  fs::remove_all(cfg_.out_dir / ".moe_stage", ec);
}

void HessianCapture::write_manifest() {
  const Config& mc = cfg_.model_cfg;
  nlohmann::ordered_json moe_files = nlohmann::ordered_json::array();
  if (mc.moe_experts > 0 && mc.moe_last_layer >= mc.moe_first_layer) {
    for (int l = mc.moe_first_layer; l <= mc.moe_last_layer; ++l) {
      moe_files.push_back(std::format("layer_{:02d}_w13.safetensors", l));
      moe_files.push_back(std::format("layer_{:02d}_w2.safetensors", l));
    }
  }
  nlohmann::ordered_json j = {
      {"family", "magi2"},
      {"schema", "H_tri"},
      {"checkpoint_hash", cfg_.checkpoint_hash},
      {"num_layers", mc.num_layers},
      {"moe_first_layer", mc.moe_first_layer},
      {"moe_last_layer", mc.moe_last_layer},
      {"moe_heads", mc.moe_heads},
      {"moe_d_head", mc.moe_d_head()},
      {"expert_intermediate", mc.expert_intermediate},
      {"captured_steps", recorded_steps_},
      {"dense_dir", "dense"},
      {"moe_files", std::move(moe_files)},
      {"provenance",
       {
           {"dataset_repo", cfg_.provenance.dataset_repo},
           {"family_path", cfg_.provenance.family_path},
           {"manifest_sha256", cfg_.provenance.manifest_sha256},
           {"dataset_rev", cfg_.provenance.dataset_rev},
       }},
  };
  write_bytes_atomic(cfg_.out_dir / "manifest.json", j.dump(2) + "\n");
}

void HessianCapture::finalize(cudaStream_t stream) {
  if (finalized_) return;
  if (dense_cap_) dense_cap_->finalize(stream);
  if (moe_cap_) moe_cap_->finalize(stream);
  export_moe_htri();
  write_manifest();
  finalized_ = true;
}

}  // namespace tela::models::magi2
