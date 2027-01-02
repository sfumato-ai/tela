#include "models/qwen35/qwen35.h"

#include "core/arena.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/bf16.h"
#include "core/heap.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/scope_guard.h"
#include "gpu/memory_plan.h"
#include "gpu/profile.h"
#include "gpu/seppia.h"
#include "kernels/attn/gqa_prefill.h"
#include "kernels/common/seppia_caps.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/ext.h"
#include "kernels/norm/norm.h"
#include "models/common/fit.h"
#include "models/common/tokenizer_io.h"
#include "models/qwen35/kernels/ops.h"
#include "models/qwen35/prepack_feeder.h"
#include "models/qwen35/weights.h"
#include "models/qwen3vl/kernels/ops.h"
#include "nn/ctx.h"
#include "nn/flash.h"
#include "nn/norm.h"
#include "seppia_shim/dense.h"
#include "seppia_shim/gdn.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::qwen35 {
namespace {

namespace sw = seppia::weights;
namespace sgd = seppia::kernels::gdn;
namespace sdn = seppia::kernels::dense;
namespace fs = std::filesystem;

bool has_weight(const linear::ext::Weight& w) noexcept {
  return w.is_asym_w4a8 ? (w.asym.codes != nullptr) : (w.dense.data != nullptr);
}

void run_dense(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x, const linear::ext::Weight& w, nn::Tensor<__nv_bfloat16> out,
               const seppia::gpu::Facts& facts) {
  auto sc = c.scope();
  const int m = x.rows;
  const int w_rows = w.is_asym_w4a8 ? w.asym.rows : w.dense.rows;
  const int w_cols = w.is_asym_w4a8 ? w.asym.cols : w.dense.cols;
  TELA_CHECK(x.cols == w_cols && out.rows == m && out.cols == w_rows, "qwen35::run_dense: shape mismatch");
  const std::size_t ws_bytes = linear::ext::workspace_bytes(facts, w, m);
  auto ws = ws_bytes > 0 ? c.alloc_ws(ws_bytes) : nn::Workspace{};
  if (!c.is_measuring()) {
    linear::ext::multiply(facts, x.data, m, w, out.data, ws.data, ws.bytes, c.stream);
  }
}

void run_vision_linear(nn::Ctx& c, nn::Tensor<const __nv_bfloat16> x, const detail::VisionLinearDevice& w,
                       nn::Tensor<__nv_bfloat16> out, const seppia::gpu::Facts& facts) {
  run_dense(c, x, w.weight, out, facts);
  if (!c.is_measuring() && w.bias != nullptr) {
    ops::add_bias_inplace(out.data, w.bias, out.rows, out.cols, c.stream);
  }
}

std::optional<seppia::text::Tokenizer> try_load_tokenizer(const checkpoint::Meta& meta, const Config& cfg,
                                                          const fs::path& checkpoint_path,
                                                          const fs::path& tokenizer_path) {
  if (!tokenizer_path.empty()) return tokenizer_io::load(tokenizer_path);
  if (cfg.is_gguf) {
    const auto& gguf = std::get<checkpoint::GgufMeta>(meta).file;
    if (gguf.find_kv("tokenizer.ggml.tokens") != nullptr) {
      return seppia::text::Tokenizer::from_gguf(gguf);
    }
  }
  std::error_code ec;
  const fs::path dir = fs::is_directory(checkpoint_path, ec) ? checkpoint_path : checkpoint_path.parent_path();
  if (!dir.empty() && (fs::is_regular_file(dir / "tokenizer.json", ec) ||
                       (fs::is_regular_file(dir / "vocab.json", ec) && fs::is_regular_file(dir / "merges.txt", ec)))) {
    return tokenizer_io::load(dir);
  }
  return std::nullopt;
}

void stage_layer_to_host(const checkpoint::Meta& meta, const os::MappedFile* gguf_file,
                         const detail::LayerPlan& plan, std::byte* host_dst, PinnedUploader& uploader) {
  detail::StagedCopies copies{};
  detail::collect_layer_copies(meta, gguf_file, plan, 0u, copies);
  if (!copies.raw.empty()) {
    std::vector<HostCopy> host_copies;
    host_copies.reserve(copies.raw.size());
    for (const detail::RawCopy& rc : copies.raw) {
      host_copies.push_back(HostCopy{host_dst + rc.dst_offset, rc.src});
    }
    uploader.read_host_batch(host_copies, true);
  }
  for (const detail::ConvCopy& cc : copies.conv) {
    std::memcpy(host_dst + cc.dst_offset, copies.conv_data.data() + cc.host_offset, cc.bytes);
  }
}

void flush_conv_copies(PinnedUploader& uploader, std::vector<std::pair<std::byte*, detail::ConvCopy>>& conv_items,
                       std::vector<std::byte>& conv_data, cudaStream_t stream) {
  if (conv_items.empty()) return;
  std::vector<DevCopy> copies;
  copies.reserve(conv_items.size());
  for (const auto& [dst_base, cc] : conv_items) {
    copies.push_back(
        DevCopy{dst_base + cc.dst_offset, ByteSource{conv_data.data() + cc.host_offset, cc.bytes, nullptr, 0}});
  }
  uploader.upload_batch(copies, stream, false);
  conv_items.clear();
  conv_data.clear();
}

class AsyncLayerStreamer {
 public:
  AsyncLayerStreamer(const checkpoint::Meta& meta, const os::MappedFile* gguf_file, const detail::ModelPlan& plan,
                     int layer_count, std::array<std::byte*, 2> host_slots, std::array<std::byte*, 2> dev_slots,
                     PinnedUploader& uploader, cudaStream_t compute_stream, const std::atomic<bool>* cancel)
      : plan_(plan),
        layer_count_(layer_count),
        dev_slots_(dev_slots),
        compute_stream_(compute_stream),
        copy_stream_(gpu::Stream::create(true, true)),
        h2d_done_{gpu::Event::create(cudaEventDisableTiming), gpu::Event::create(cudaEventDisableTiming)},
        compute_done_{gpu::Event::create(cudaEventDisableTiming), gpu::Event::create(cudaEventDisableTiming)},
        feeder_(
            layer_count, host_slots,
            [&meta, gguf_file, &plan, &uploader](int layer, std::byte* dst) {
              stage_layer_to_host(meta, gguf_file, plan.layers[static_cast<std::size_t>(layer)], dst, uploader);
            },
            cancel) {
    try {
      if (layer_count_ > 0) launch_h2d(0);
    } catch (...) {
      feeder_.stop();
      if (copy_stream_) gpu::drain_teardown(copy_stream_);
      throw;
    }
  }

  ~AsyncLayerStreamer() noexcept {
    feeder_.stop();
    if (copy_stream_) gpu::drain_teardown(copy_stream_);
    gpu::drain_stream(compute_stream_);
  }

  AsyncLayerStreamer(const AsyncLayerStreamer&) = delete;
  AsyncLayerStreamer& operator=(const AsyncLayerStreamer&) = delete;

  detail::LayerDevice acquire_layer(int layer) {
    const std::size_t slot = static_cast<std::size_t>(layer & 1);
    h2d_done_[slot].wait_on(compute_stream_);
    const detail::LayerPlan& lp = plan_.layers[static_cast<std::size_t>(layer)];
    return detail::bind_layer_device(lp, dev_slots_[slot]);
  }

  void release_and_prefetch_next(int layer) {
    const std::size_t slot = static_cast<std::size_t>(layer & 1);
    compute_done_[slot].record(compute_stream_);
    dev_in_use_[slot] = true;
    if (layer + 1 < layer_count_) {
      launch_h2d(layer + 1);
    }
    if (layer + 2 < layer_count_) {
      gpu::sync_stage(h2d_done_[slot]);
      feeder_.release_host_slot(static_cast<int>(slot));
    }
  }

 private:
  void launch_h2d(int layer) {
    const std::size_t slot = static_cast<std::size_t>(layer & 1);
    std::byte* host_src = feeder_.acquire_packed(layer);
    if (dev_in_use_[slot]) {
      compute_done_[slot].wait_on(copy_stream_);
    }
    const detail::LayerPlan& lp = plan_.layers[static_cast<std::size_t>(layer)];
    CUDA_CHECK(cudaMemcpyAsync(dev_slots_[slot], host_src, lp.total_bytes, cudaMemcpyHostToDevice, copy_stream_));
    h2d_done_[slot].record(copy_stream_);
  }

  const detail::ModelPlan& plan_;
  int layer_count_ = 0;
  std::array<std::byte*, 2> dev_slots_{nullptr, nullptr};
  cudaStream_t compute_stream_ = nullptr;
  gpu::Stream copy_stream_;
  std::array<gpu::Event, 2> h2d_done_;
  std::array<gpu::Event, 2> compute_done_;
  std::array<bool, 2> dev_in_use_{false, false};
  detail::PrepackFeeder feeder_;
};

}  // namespace

struct Encoder::Impl {
  checkpoint::Meta meta;
  std::optional<seppia::weights::gguf::File> vision_gguf;
  Config cfg;
  detail::ModelPlan plan;
  std::optional<seppia::text::Tokenizer> tokenizer;
  int loaded_layers = 0;
  int device = 0;
  gpu::Facts facts{};
  seppia::gpu::Facts seppia_facts{};
  std::size_t vram_budget_bytes = 0;

  Heap weight_heap;
  Arena scratch;
  std::unique_ptr<os::MappedFile> gguf_file;
  std::unique_ptr<os::MappedFile> vision_gguf_file;
  PinnedUploader uploader{"qwen35_uploader_unpinned"};
  std::array<std::unique_ptr<Pinned>, 2> stage_host;
  std::unique_ptr<Pinned> embed_host;
  std::unique_ptr<Pinned> vision_io_stage;
  std::vector<detail::LayerDevice> layer_devs;
  std::array<std::byte*, 2> stream_layer_devs{nullptr, nullptr};
  const float* final_norm_dev = nullptr;
  bool weights_loaded = false;
  int ring_slots = 0;
  std::size_t reserved_scratch_bytes = 0;

  Impl(checkpoint::Meta m, std::optional<seppia::weights::gguf::File> vg, Config c, detail::ModelPlan p,
       std::optional<seppia::text::Tokenizer> tok, int layers, int dev, std::size_t budget)
      : meta(std::move(m)),
        vision_gguf(std::move(vg)),
        cfg(std::move(c)),
        plan(std::move(p)),
        tokenizer(std::move(tok)),
        loaded_layers(layers),
        device(dev),
        vram_budget_bytes(budget) {
    gpu::DeviceGuard dg(device);
    facts = gpu::read(device);
    seppia_facts = gpu::to_seppia_facts(facts);
    auto try_open_odirect = [](const fs::path& p) -> std::unique_ptr<os::MappedFile> {
      try {
        return std::make_unique<os::MappedFile>(p);
      } catch (const std::exception& e) {
        perf::state().note("qwen35_gguf_odirect_fallback", e.what());
      } catch (...) {
        perf::state().note("qwen35_gguf_odirect_fallback", "unknown");
      }
      return nullptr;
    };
    if (const auto* gm = std::get_if<checkpoint::GgufMeta>(&meta); gm != nullptr && gm->file.mapped_file() != nullptr) {
      gguf_file = try_open_odirect(gm->file.path());
    }
    if (vision_gguf && vision_gguf->mapped_file() != nullptr) {
      vision_gguf_file = try_open_odirect(vision_gguf->path());
    }
  }

  ~Impl() noexcept { evict(); }

  void evict() noexcept {
    gpu::NothrowDeviceGuard dg(device);
    uploader.release_staging();
    weight_heap.release();
    scratch.release();
    stage_host[0].reset();
    stage_host[1].reset();
    embed_host.reset();
    vision_io_stage.reset();
    layer_devs.clear();
    stream_layer_devs = {nullptr, nullptr};
    final_norm_dev = nullptr;
    weights_loaded = false;
    ring_slots = 0;
    reserved_scratch_bytes = 0;
  }

  std::size_t vram_bytes() const noexcept { return weight_heap.mapped_bytes() + scratch.capacity(); }

  static std::byte* ensure_host_buf(std::unique_ptr<Pinned>& buf, std::size_t bytes, const char* fallback_event) {
    TELA_CHECK(bytes > 0, "qwen35: zero-byte host staging buffer");
    if (!buf || buf->size() < bytes) {
      buf.reset();
      buf = try_pin(bytes, os::host_pin_headroom_bytes(), fallback_event);
    }
    std::byte* ptr = buf ? buf->data() : nullptr;
    TELA_CHECK(ptr != nullptr, "qwen35: null host staging buffer");
    return ptr;
  }

  void ensure_weights_loaded(std::size_t scratch_reserve_bytes, cudaStream_t stream) {
    if (weights_loaded) {
      if (scratch_reserve_bytes <= reserved_scratch_bytes) return;
      const std::size_t usable_total = vram::usable_bytes(device, vram_bytes(), vram_budget_bytes, 0u);
      const std::size_t need_total = checked::add(weight_heap.mapped_bytes(), scratch_reserve_bytes);
      if (need_total <= usable_total) {
        reserved_scratch_bytes = scratch_reserve_bytes;
        return;
      }
      gpu::sync_setup(stream);
      evict();
    }
    const std::size_t final_norm_bytes =
        plan.has_final_norm ? round_up(plan.final_norm.count * sizeof(float), 256u) : 0u;
    const std::size_t resident_need = checked::add(plan.total_layer_bytes, final_norm_bytes);

    weight_heap.release();
    layer_devs.clear();
    stream_layer_devs = {nullptr, nullptr};
    final_norm_dev = nullptr;
    stage_host[0].reset();
    stage_host[1].reset();
    ring_slots = 0;

    try {
      const std::size_t usable = vram::usable_bytes(device, vram_bytes(), vram_budget_bytes,
                                                    checked::add(scratch_reserve_bytes, final_norm_bytes));
      std::vector<std::size_t> layer_bytes;
      layer_bytes.reserve(plan.layers.size());
      for (const detail::LayerPlan& lp : plan.layers) layer_bytes.push_back(lp.total_bytes);

      const vram::RingPlan ring_plan =
          vram::pick_ring_plan(usable, layer_bytes, plan.max_layer_bytes, vram::k_default_pcie_gbps, 4.0);
      const std::size_t stage_bytes = std::max(plan.max_layer_bytes, final_norm_bytes);
      int slots = ring_plan.ring_slots;

      if (slots == 0) {
        ring_slots = 0;
        weight_heap.reserve(resident_need);
        std::vector<DevCopy> raw_copies;
        raw_copies.reserve(static_cast<std::size_t>(loaded_layers) * 16u + 4u);
        std::vector<std::pair<std::byte*, detail::ConvCopy>> conv_items;
        std::vector<std::byte> conv_data;
        detail::StagedCopies part_copies{};
        ScopeGuard release_up([&] { uploader.release_staging(); });

        auto append_part = [&](std::byte* dst_base) {
          for (const detail::RawCopy& rc : part_copies.raw) {
            raw_copies.push_back(DevCopy{dst_base + rc.dst_offset, rc.src});
          }
          if (!part_copies.conv.empty()) {
            const std::size_t base_h = round_up(conv_data.size(), std::size_t(16));
            conv_data.resize(checked::add(base_h, part_copies.conv_data.size()));
            std::memcpy(conv_data.data() + base_h, part_copies.conv_data.data(), part_copies.conv_data.size());
            for (detail::ConvCopy cc : part_copies.conv) {
              cc.host_offset += base_h;
              conv_items.emplace_back(dst_base, cc);
            }
          }
          part_copies.raw.clear();
          part_copies.conv.clear();
          part_copies.conv_data.clear();
          if (conv_data.size() >= PinnedUploader::k_default_slot_bytes) {
            flush_conv_copies(uploader, conv_items, conv_data, stream);
          }
        };

        if (plan.has_final_norm) {
          auto* fn_dev = static_cast<std::byte*>(weight_heap.alloc(final_norm_bytes, 256u));
          detail::collect_vec_copies(meta, gguf_file.get(), plan.final_norm, 0u, part_copies);
          append_part(fn_dev);
          final_norm_dev = reinterpret_cast<const float*>(fn_dev);
        }

        layer_devs.resize(static_cast<std::size_t>(loaded_layers));
        for (int l = 0; l < loaded_layers; ++l) {
          const detail::LayerPlan& lp = plan.layers[static_cast<std::size_t>(l)];
          auto* dst_dev = static_cast<std::byte*>(weight_heap.alloc(lp.total_bytes, 256u));
          detail::collect_layer_copies(meta, gguf_file.get(), lp, 0u, part_copies);
          append_part(dst_dev);
          layer_devs[static_cast<std::size_t>(l)] = detail::bind_layer_device(lp, dst_dev);
        }
        if (!raw_copies.empty()) uploader.upload_batch(raw_copies, stream, true);
        flush_conv_copies(uploader, conv_items, conv_data, stream);
        gpu::sync_setup(stream);
      } else {
        if (slots >= 2) {
          const os::HostBudget host_budget = cuda::probe_host_budget(device);
          const std::size_t double_pin_need = vram::sat_add(stage_bytes, plan.max_layer_bytes);
          if (loaded_layers <= 1 || !host_budget.allow_pin || host_budget.pin_free_bytes < double_pin_need) {
            slots = 1;
          }
        }

        std::byte* stage_ptr0 =
            (stage_bytes > 0) ? ensure_host_buf(stage_host[0], stage_bytes, "qwen35_stage_pin_pageable") : nullptr;
        if (slots >= 2) {
          if (!stage_host[0] || !stage_host[0]->is_pinned()) {
            slots = 1;
          } else {
            stage_host[1] = try_pin(plan.max_layer_bytes, os::host_pin_headroom_bytes(), "qwen35_stage_pin_pageable");
            if (!stage_host[1] || !stage_host[1]->is_pinned()) {
              stage_host[1].reset();
              slots = 1;
            }
          }
        }
        ring_slots = slots;

        auto stage_final_norm = [&] {
          if (!plan.has_final_norm) return;
          auto* fn_dev = static_cast<std::byte*>(weight_heap.alloc(final_norm_bytes, 256u));
          detail::stage_vec_host(meta, plan.final_norm, reinterpret_cast<float*>(stage_ptr0));
          CUDA_CHECK(cudaMemcpyAsync(fn_dev, stage_ptr0, plan.final_norm.count * sizeof(float), cudaMemcpyHostToDevice,
                                     stream));
          gpu::sync_setup(stream);
          final_norm_dev = reinterpret_cast<const float*>(fn_dev);
        };

        if (ring_slots >= 2) {
          const std::size_t double_need =
              checked::add(checked::add(plan.max_layer_bytes, plan.max_layer_bytes), final_norm_bytes);
          weight_heap.reserve(double_need);
          stage_final_norm();
          stream_layer_devs[0] = static_cast<std::byte*>(weight_heap.alloc(plan.max_layer_bytes, 256u));
          stream_layer_devs[1] = static_cast<std::byte*>(weight_heap.alloc(plan.max_layer_bytes, 256u));
        } else {
          stage_host[1].reset();
          const std::size_t single_need = checked::add(plan.max_layer_bytes, final_norm_bytes);
          weight_heap.reserve(single_need);
          stage_final_norm();
          stream_layer_devs[0] = static_cast<std::byte*>(weight_heap.alloc(plan.max_layer_bytes, 256u));
        }
      }
      weights_loaded = true;
      reserved_scratch_bytes = scratch_reserve_bytes;
    } catch (...) {
      gpu::drain_teardown(stream);
      evict();
      throw;
    }
  }

  detail::LayerDevice prepare_layer_device_sync(int layer, cudaStream_t stream) {
    if (ring_slots == 0) return layer_devs[static_cast<std::size_t>(layer)];
    const detail::LayerPlan& lp = plan.layers[static_cast<std::size_t>(layer)];
    gpu::sync_setup(stream);
    std::byte* stage_ptr = stage_host[0] ? stage_host[0]->data() : nullptr;
    TELA_CHECK(stage_ptr != nullptr, "qwen35: streaming stage buffer missing");
    stage_layer_to_host(meta, gguf_file.get(), lp, stage_ptr, uploader);
    CUDA_CHECK(cudaMemcpyAsync(stream_layer_devs[0], stage_ptr, lp.total_bytes, cudaMemcpyHostToDevice, stream));
    return detail::bind_layer_device(lp, stream_layer_devs[0]);
  }

  void run_gdn_block(nn::Ctx& c, const detail::LayerDevice& lw, nn::Tensor<const __nv_bfloat16> x_norm,
                     nn::Tensor<__nv_bfloat16> h) const {
    auto sc = c.scope();
    const int tokens = x_norm.rows;
    const int qkv_dim = cfg.gdn_qkv_dim();
    const int val_dim = cfg.gdn_value_dim();
    const int v_heads = cfg.gdn_v_heads;

    nn::Tensor<__nv_bfloat16> qkv_buf{};
    nn::Tensor<__nv_bfloat16> z_buf{};
    if (lw.qkv_has_z) {
      qkv_buf = c.alloc<__nv_bfloat16>(tokens, qkv_dim + val_dim);
      run_dense(c, x_norm, lw.qkv, qkv_buf, seppia_facts);
    } else {
      qkv_buf = c.alloc<__nv_bfloat16>(tokens, qkv_dim);
      z_buf = c.alloc<__nv_bfloat16>(tokens, val_dim);
      run_dense(c, x_norm, lw.qkv, qkv_buf, seppia_facts);
      run_dense(c, x_norm, lw.z, z_buf, seppia_facts);
    }

    nn::Tensor<__nv_bfloat16> ba_buf{};
    nn::Tensor<__nv_bfloat16> a_buf{};
    nn::Tensor<__nv_bfloat16> b_buf{};
    const bool has_ba = has_weight(lw.ba);
    if (has_ba) {
      ba_buf = c.alloc<__nv_bfloat16>(tokens, 2 * v_heads);
      run_dense(c, x_norm, lw.ba, ba_buf, seppia_facts);
    } else {
      b_buf = c.alloc<__nv_bfloat16>(tokens, v_heads);
      a_buf = c.alloc<__nv_bfloat16>(tokens, v_heads);
      run_dense(c, x_norm, lw.b, b_buf, seppia_facts);
      run_dense(c, x_norm, lw.a, a_buf, seppia_facts);
    }

    const sgd::Shape shape{
        .k_heads = cfg.gdn_k_heads,
        .v_heads = cfg.gdn_v_heads,
        .head_dim = cfg.gdn_head_dim,
        .conv_k = cfg.gdn_conv_k,
        .rms_eps = cfg.rms_eps,
        .head_map = lw.head_map,
        .persist_state_l2 = false,
        .gate_act = sgd::GateAct::silu,
    };

    auto gdn_raw = c.alloc<__nv_bfloat16>(tokens, val_dim);
    auto gdn_gated = c.alloc<__nv_bfloat16>(tokens, val_dim);
    {
      auto ws_sc = c.scope();
      auto ws = c.alloc_ws(sgd::prefill_conv_workspace_bytes(shape, tokens));
      if (!c.is_measuring()) {
        const int qkv_stride = lw.qkv_has_z ? (qkv_dim + val_dim) : qkv_dim;
        const __nv_bfloat16* z_ptr = lw.qkv_has_z ? (qkv_buf.data + qkv_dim) : z_buf.data;
        const int z_stride = lw.qkv_has_z ? (qkv_dim + val_dim) : val_dim;
        const __nv_bfloat16* b_ptr = has_ba ? ba_buf.data : b_buf.data;
        const __nv_bfloat16* a_ptr = has_ba ? (ba_buf.data + v_heads) : a_buf.data;
        const int ba_stride = has_ba ? (2 * v_heads) : v_heads;
        const sgd::PrefillConvArgs pa{
            .qkv = qkv_buf.data,
            .qkv_stride = qkv_stride,
            .conv_w = lw.conv_w,
            .conv_state_in = nullptr,
            .conv_state_out = nullptr,
            .a = a_ptr,
            .b = b_ptr,
            .ba_stride = ba_stride,
            .a_log = lw.a_log,
            .dt_bias = lw.dt_bias,
            .a_is_neg_exp = lw.a_is_neg_exp,
            .state_in = nullptr,
            .state_out = nullptr,
            .out = gdn_raw.data,
            .tokens = tokens,
            .sms = seppia_facts.sms,
            .workspace = ws.data,
            .workspace_bytes = ws.bytes,
        };
        sgd::prefill_conv(shape, pa, c.stream);
        sgd::rms_norm_gated_sigmoid_strided(gdn_raw.data, z_ptr, z_stride, lw.gdn_norm, tokens, v_heads,
                                            cfg.gdn_head_dim, cfg.rms_eps, gdn_gated.data, c.stream,
                                            sgd::GateAct::silu);
      }
    }

    auto o_out = c.alloc<__nv_bfloat16>(tokens, cfg.hidden);
    run_dense(c, gdn_gated, lw.gdn_out, o_out, seppia_facts);
    if (!c.is_measuring()) {
      norm::add_inplace(h.data, o_out.data, std::size_t(tokens) * std::size_t(cfg.hidden), c.stream);
    }
  }

  void run_full_attn_block(nn::Ctx& c, const detail::LayerDevice& lw, nn::Tensor<const __nv_bfloat16> x_norm,
                           nn::Tensor<__nv_bfloat16> h, const std::int32_t* pos_t, const std::int32_t* pos_h,
                           const std::int32_t* pos_w) const {
    auto sc = c.scope();
    const int tokens = x_norm.rows;
    const int q_dim = cfg.q_dim();
    const int kv_dim = cfg.kv_dim();

    auto q_buf = c.alloc<__nv_bfloat16>(tokens, q_dim);
    auto gate_buf = cfg.has_attn_gate ? c.alloc<__nv_bfloat16>(tokens, q_dim) : nn::Tensor<__nv_bfloat16>{};
    if (cfg.has_attn_gate) {
      auto qg_sc = c.scope();
      auto qg_buf = c.alloc<__nv_bfloat16>(tokens, 2 * q_dim);
      run_dense(c, x_norm, lw.q_proj, qg_buf, seppia_facts);
      if (!c.is_measuring()) {
        ops::split_q_gate(qg_buf.data, q_buf.data, gate_buf.data, tokens, cfg.q_heads, cfg.head_dim, c.stream);
      }
    } else {
      run_dense(c, x_norm, lw.q_proj, q_buf, seppia_facts);
    }

    auto k_buf = c.alloc<__nv_bfloat16>(tokens, kv_dim);
    auto v_buf = c.alloc<__nv_bfloat16>(tokens, kv_dim);
    run_dense(c, x_norm, lw.k_proj, k_buf, seppia_facts);
    run_dense(c, x_norm, lw.v_proj, v_buf, seppia_facts);

    auto attn_out = c.alloc<__nv_bfloat16>(tokens, q_dim);
    if (!c.is_measuring()) {
      ops::qk_norm_rope_neox(q_buf.data, cfg.has_qk_norm ? lw.q_norm : nullptr, tokens, cfg.q_heads, cfg.head_dim,
                             cfg.rotary_dim, cfg.rms_eps, cfg.rope_theta, 0, c.stream, pos_t, pos_h, pos_w,
                             cfg.mrope_section);
      ops::qk_norm_rope_neox(k_buf.data, cfg.has_qk_norm ? lw.k_norm : nullptr, tokens, cfg.kv_heads, cfg.head_dim,
                             cfg.rotary_dim, cfg.rms_eps, cfg.rope_theta, 0, c.stream, pos_t, pos_h, pos_w,
                             cfg.mrope_section);
      if (cfg.head_dim == 256) {
        kernels::GqaPrefill ga{};
        ga.q = q_buf.data;
        ga.k = k_buf.data;
        ga.v = v_buf.data;
        ga.out = attn_out.data;
        ga.tokens = tokens;
        ga.kv_len = tokens;
        ga.pos0 = 0;
        ga.q_heads = cfg.q_heads;
        ga.kv_heads = cfg.kv_heads;
        ga.head_dim = cfg.head_dim;
        ga.causal = true;
        kernels::gqa_prefill(ga, c.stream);
      } else {
        flash::Args fa{};
        fa.q = q_buf.data;
        fa.k = k_buf.data;
        fa.v = v_buf.data;
        fa.row_stride = q_dim;
        fa.head_stride = cfg.head_dim;
        fa.kv_row_stride = kv_dim;
        fa.kv_head_stride = cfg.head_dim;
        fa.rows = tokens;
        fa.kv_rows = tokens;
        fa.q_heads = cfg.q_heads;
        fa.kv_heads = cfg.kv_heads;
        fa.head_dim = cfg.head_dim;
        fa.mask = flash::Mask::causal;
        fa.out = attn_out.data;
        flash::attend(fa, c.stream);
      }
      if (cfg.has_attn_gate) {
        ops::mul_sigmoid_inplace(attn_out.data, gate_buf.data, std::size_t(tokens) * std::size_t(q_dim), c.stream);
      }
    }

    auto o_out = c.alloc<__nv_bfloat16>(tokens, cfg.hidden);
    run_dense(c, attn_out, lw.o_proj, o_out, seppia_facts);
    if (!c.is_measuring()) {
      norm::add_inplace(h.data, o_out.data, std::size_t(tokens) * std::size_t(cfg.hidden), c.stream);
    }
  }

  void run_mlp_block(nn::Ctx& c, const detail::LayerDevice& lw, nn::Tensor<const __nv_bfloat16> x_norm,
                     nn::Tensor<__nv_bfloat16> h) const {
    auto sc = c.scope();
    const int tokens = x_norm.rows;
    auto gate = c.alloc<__nv_bfloat16>(tokens, cfg.inter);
    auto up = c.alloc<__nv_bfloat16>(tokens, cfg.inter);
    auto mid = c.alloc<__nv_bfloat16>(tokens, cfg.inter);
    run_dense(c, x_norm, lw.mlp_gate, gate, seppia_facts);
    run_dense(c, x_norm, lw.mlp_up, up, seppia_facts);
    if (!c.is_measuring()) {
      ops::silu_mul(gate.data, up.data, mid.data, std::size_t(tokens) * std::size_t(cfg.inter), c.stream);
    }
    auto down = c.alloc<__nv_bfloat16>(tokens, cfg.hidden);
    run_dense(c, mid, lw.mlp_down, down, seppia_facts);
    if (!c.is_measuring()) {
      norm::add_inplace(h.data, down.data, std::size_t(tokens) * std::size_t(cfg.hidden), c.stream);
    }
  }

  void run_embed(nn::Ctx& c, std::span<const std::int32_t> ids, nn::Tensor<__nv_bfloat16> h) {
    auto sc = c.scope();
    const int tokens = static_cast<int>(ids.size());
    const std::size_t data_bytes = checked::mul(std::size_t(tokens), plan.embed.row_bytes);
    const std::size_t scale_bytes = plan.embed.has_row_scales ? (std::size_t(tokens) * sizeof(float)) : 0u;
    const std::size_t host_bytes = round_up(data_bytes, 256u) + round_up(scale_bytes, 256u);

    if (plan.embed.format == sw::QuantFormat::bf16) {
      if (!c.is_measuring()) {
        std::byte* h_data = ensure_host_buf(embed_host, host_bytes, "qwen35_embed_pin_pageable");
        detail::stage_embed_rows_host(meta, plan.embed, ids, h_data, nullptr);
        CUDA_CHECK(cudaMemcpyAsync(h.data, h_data, data_bytes, cudaMemcpyHostToDevice, c.stream));
      }
      return;
    }

    auto dev_data = c.alloc_ws(data_bytes);
    auto dev_scales = scale_bytes > 0 ? c.alloc_ws(scale_bytes) : nn::Workspace{};
    if (!c.is_measuring()) {
      std::byte* h_data = ensure_host_buf(embed_host, host_bytes, "qwen35_embed_pin_pageable");
      auto* h_scales = scale_bytes > 0 ? reinterpret_cast<float*>(h_data + round_up(data_bytes, 256u)) : nullptr;
      detail::stage_embed_rows_host(meta, plan.embed, ids, h_data, h_scales);
      CUDA_CHECK(cudaMemcpyAsync(dev_data.data, h_data, data_bytes, cudaMemcpyHostToDevice, c.stream));
      if (scale_bytes > 0) {
        CUDA_CHECK(cudaMemcpyAsync(dev_scales.data, h_scales, scale_bytes, cudaMemcpyHostToDevice, c.stream));
      }
      sw::Dense emb_w{};
      emb_w.data = dev_data.data;
      emb_w.scales = dev_scales.data;
      emb_w.rows = tokens;
      emb_w.cols = cfg.hidden;
      emb_w.format = plan.embed.format;
      emb_w.layout = sw::DenseLayout::row_major;
      sdn::dequant_rows(emb_w, h.data, c.stream);
    }
  }

  void run_vision_image_pass(nn::Ctx& c, const detail::VisionDevice& vd, std::byte* io_stage,
                             const std::uint8_t* rgb0_h, const std::uint8_t* rgb1_h, int dst_h, int dst_w, int grid_h,
                             int grid_w, __nv_bfloat16* out_h) const {
    const VisionConfig& vc = cfg.vision;
    const int patches = grid_h * grid_w;
    const int m2 = vc.spatial_merge * vc.spatial_merge;
    const int merged_tokens = patches / m2;
    const std::size_t rgb_bytes = checked::mul(checked::mul(std::size_t(dst_h), std::size_t(dst_w)), std::size_t(3));
    const bool dual_frame = (rgb1_h != nullptr && rgb1_h != rgb0_h);
    TELA_CHECK(!dual_frame || vc.temporal_patch == 2,
               "qwen35: dual-frame video vision requires temporal_patch == 2");

    auto rgb0_ws = c.alloc_ws(rgb_bytes);
    auto rgb1_ws = dual_frame ? c.alloc_ws(rgb_bytes) : nn::Workspace{};
    auto segs_dev = c.alloc<std::int32_t>(1, 2);
    auto grids_dev = c.alloc<int2>(1, 1);
    auto rope_dev = c.alloc<float2>(patches, vc.head_dim / 2);
    auto x = c.alloc<float>(patches, vc.hidden);
    auto out_dev = c.alloc<__nv_bfloat16>(merged_tokens, vc.out_hidden);

    if (!c.is_measuring()) {
      TELA_CHECK(io_stage != nullptr, "qwen35: null vision io stage");
      const std::array<std::int32_t, 2> segs_h = {0, patches};
      const int2 grid_h2 = make_int2(grid_h, grid_w);
      std::byte* p0 = io_stage;
      std::memcpy(p0, rgb0_h, rgb_bytes);
      CUDA_CHECK(cudaMemcpyAsync(rgb0_ws.data, p0, rgb_bytes, cudaMemcpyHostToDevice, c.stream));
      std::size_t off = checked::round_up(rgb_bytes, 256u);
      if (dual_frame) {
        std::byte* p1 = io_stage + off;
        std::memcpy(p1, rgb1_h, rgb_bytes);
        CUDA_CHECK(cudaMemcpyAsync(rgb1_ws.data, p1, rgb_bytes, cudaMemcpyHostToDevice, c.stream));
        off = checked::add(off, checked::round_up(rgb_bytes, 256u));
      }
      std::byte* p_segs = io_stage + off;
      std::memcpy(p_segs, segs_h.data(), sizeof(segs_h));
      CUDA_CHECK(cudaMemcpyAsync(segs_dev.data, p_segs, sizeof(segs_h), cudaMemcpyHostToDevice, c.stream));
      std::byte* p_grid = io_stage + off + 64u;
      std::memcpy(p_grid, &grid_h2, sizeof(grid_h2));
      CUDA_CHECK(cudaMemcpyAsync(grids_dev.data, p_grid, sizeof(grid_h2), cudaMemcpyHostToDevice, c.stream));
      text_encoder::vision_ops::build_rope(segs_dev.data, grids_dev.data, 1, patches, vc.head_dim, vc.spatial_merge,
                                           rope_dev.data, c.stream);
    }

    {
      auto p_sc = c.scope();
      auto patches_f32 = c.alloc<float>(patches, vc.patch_cols());
      auto patches_bf16 = c.alloc<__nv_bfloat16>(patches, vc.patch_cols());
      auto patch_bf16 = c.alloc<__nv_bfloat16>(patches, vc.hidden);
      auto patch_f32 = c.alloc<float>(patches, vc.hidden);
      if (!c.is_measuring()) {
        const auto* rgb0_dev = static_cast<const std::uint8_t*>(rgb0_ws.data);
        const auto* rgb1_dev = dual_frame ? static_cast<const std::uint8_t*>(rgb1_ws.data) : rgb0_dev;
        text_encoder::vision_ops::patchify_span(rgb0_dev, dst_h, dst_w, rgb1_dev, dst_h, dst_w, grid_h, grid_w,
                                                vc.patch_size, vc.temporal_patch, vc.spatial_merge, patches_f32.data,
                                                c.stream);
        norm::f32_to_bf16(patches_f32.data, patches_bf16.data, patches_f32.numel(), c.stream);
      }
      run_vision_linear(c, patches_bf16, vd.patch_proj, patch_bf16, seppia_facts);
      if (!c.is_measuring()) {
        text_encoder::vision_ops::widen_bf16(patch_bf16.data, patch_f32.data, patch_bf16.numel(), c.stream);
        text_encoder::vision_ops::add_pos_embed(patch_f32.data, vd.pos_embed, segs_dev.data, grids_dev.data, 1, patches,
                                                vc.hidden, vc.pos_grid, vc.spatial_merge, x.data, c.stream);
      }
    }

    for (int b = 0; b < vc.depth; ++b) {
      const detail::VisionBlockDevice& blk = vd.blocks[static_cast<std::size_t>(b)];
      {
        auto sc = c.scope();
        auto qkv_bf16 = c.alloc<__nv_bfloat16>(patches, 3 * vc.hidden);
        auto attn_bf16 = c.alloc<__nv_bfloat16>(patches, vc.hidden);
        {
          auto q_sc = c.scope();
          auto normed = nn::LayerNorm<float, __nv_bfloat16>{blk.norm1_w, blk.norm1_b, vc.eps}(c, x);
          auto normed_bf16 = c.alloc<__nv_bfloat16>(patches, vc.hidden);
          if (!c.is_measuring()) norm::f32_to_bf16(normed.data, normed_bf16.data, normed.numel(), c.stream);
          run_vision_linear(c, normed_bf16, blk.qkv, qkv_bf16, seppia_facts);
        }
        nn::attend(c, nn::packed_qkv(qkv_bf16, attn_bf16, vc.heads, vc.heads, vc.head_dim, rope_dev.data,
                                     vc.head_dim / 2)
                          .full()
                          .with_segments(segs_dev.data, 1));
        {
          auto o_sc = c.scope();
          auto proj_bf16 = c.alloc<__nv_bfloat16>(patches, vc.hidden);
          auto proj_f32 = c.alloc<float>(patches, vc.hidden);
          run_vision_linear(c, attn_bf16, blk.proj, proj_bf16, seppia_facts);
          if (!c.is_measuring()) {
            text_encoder::vision_ops::widen_bf16(proj_bf16.data, proj_f32.data, proj_bf16.numel(), c.stream);
            text_encoder::vision_ops::add_residual(x.data, proj_f32.data, x.numel(), c.stream);
          }
        }
      }
      {
        auto sc = c.scope();
        auto normed = nn::LayerNorm<float, __nv_bfloat16>{blk.norm2_w, blk.norm2_b, vc.eps}(c, x);
        auto normed_bf16 = c.alloc<__nv_bfloat16>(patches, vc.hidden);
        auto ffn_bf16 = c.alloc<__nv_bfloat16>(patches, vc.ffn);
        if (!c.is_measuring()) norm::f32_to_bf16(normed.data, normed_bf16.data, normed.numel(), c.stream);
        run_vision_linear(c, normed_bf16, blk.fc1, ffn_bf16, seppia_facts);
        if (!c.is_measuring()) norm::gelu_tanh(ffn_bf16.data, ffn_bf16.numel(), c.stream);
        run_vision_linear(c, ffn_bf16, blk.fc2, normed_bf16, seppia_facts);
        if (!c.is_measuring()) {
          text_encoder::vision_ops::widen_bf16(normed_bf16.data, normed.data, normed_bf16.numel(), c.stream);
          text_encoder::vision_ops::add_residual(x.data, normed.data, x.numel(), c.stream);
        }
      }
    }

    {
      auto m_sc = c.scope();
      auto normed = nn::LayerNorm<float, __nv_bfloat16>{vd.merger_norm_w, vd.merger_norm_b, vc.eps}(c, x);
      auto merged_bf16 = c.alloc<__nv_bfloat16>(merged_tokens, vc.merged_cols());
      auto fc1_bf16 = c.alloc<__nv_bfloat16>(merged_tokens, vc.merged_cols());
      if (!c.is_measuring()) norm::f32_to_bf16(normed.data, merged_bf16.data, normed.numel(), c.stream);
      run_vision_linear(c, merged_bf16, vd.merger_fc1, fc1_bf16, seppia_facts);
      if (!c.is_measuring()) norm::gelu_exact(fc1_bf16.data, fc1_bf16.numel(), c.stream);
      run_vision_linear(c, fc1_bf16, vd.merger_fc2, out_dev, seppia_facts);
    }

    if (!c.is_measuring()) {
      const std::size_t out_bytes =
          checked::mul(checked::mul(std::size_t(merged_tokens), std::size_t(vc.out_hidden)), sizeof(__nv_bfloat16));
      CUDA_CHECK(cudaMemcpyAsync(out_h, out_dev.data, out_bytes, cudaMemcpyDeviceToHost, c.stream));
      gpu::sync_download(c.stream);
    }
  }

  struct VisionEmbedChunk {
    int token_offset = 0;
    std::vector<__nv_bfloat16> data;
  };

  std::vector<VisionEmbedChunk> encode_vision_images(std::span<const ImageRef> images, int total_tokens,
                                                     cudaStream_t stream) {
    if (images.empty()) return {};
    detail::require_vision_present(cfg, plan.vision);

    const VisionConfig& vc = cfg.vision;
    const int m2 = vc.spatial_merge * vc.spatial_merge;
    struct PreparedImg {
      std::vector<std::uint8_t> rgb;
      std::vector<std::uint8_t> rgb1;
      int dst_h = 0;
      int dst_w = 0;
      int grid_h = 0;
      int grid_w = 0;
      int token_offset = 0;
      int merged_tokens = 0;
    };
    auto prep_frame = [](const std::uint8_t* src, int sw, int sh, int dw, int dh) -> std::vector<std::uint8_t> {
      if (sw == dw && sh == dh) {
        const std::size_t nbytes = checked::mul(checked::mul(std::size_t(dh), std::size_t(dw)), std::size_t(3));
        return std::vector<std::uint8_t>(src, src + nbytes);
      }
      return vae::fit_sheet(src, sw, sh, dw, dh);
    };
    std::vector<PreparedImg> prepped;
    prepped.reserve(images.size());
    for (const ImageRef& img : images) {
      TELA_CHECK(img.rgb != nullptr && img.width > 0 && img.height > 0, "qwen35: invalid ImageRef dimensions/rgb");
      int gh = img.grid_h;
      int gw = img.grid_w;
      if (gh <= 0 || gw <= 0) {
        const auto [hb, wb] = vae::smart_resize_pixels(img.height, img.width, vc.patch_size, vc.spatial_merge);
        gh = hb / vc.patch_size;
        gw = wb / vc.patch_size;
      }
      TELA_CHECK(gh > 0 && gw > 0 && (gh % vc.spatial_merge) == 0 && (gw % vc.spatial_merge) == 0,
                 "qwen35: ImageRef grid_h/grid_w must be positive multiples of spatial_merge");
      const std::int64_t grid_elems = static_cast<std::int64_t>(gh) * static_cast<std::int64_t>(gw);
      const std::int64_t mt64 = grid_elems / static_cast<std::int64_t>(m2);
      TELA_CHECK(mt64 > 0 && mt64 <= std::numeric_limits<int>::max() && img.token_offset >= 0 &&
                     static_cast<std::int64_t>(img.token_offset) + mt64 <= static_cast<std::int64_t>(total_tokens),
                 "qwen35: ImageRef token_offset out of range");
      const std::int64_t dh64 = static_cast<std::int64_t>(gh) * static_cast<std::int64_t>(vc.patch_size);
      const std::int64_t dw64 = static_cast<std::int64_t>(gw) * static_cast<std::int64_t>(vc.patch_size);
      TELA_CHECK(dh64 <= std::numeric_limits<int>::max() && dw64 <= std::numeric_limits<int>::max(),
                 "qwen35: ImageRef pixel dimensions overflow");
      const int mt = static_cast<int>(mt64);
      const int dh = static_cast<int>(dh64);
      const int dw = static_cast<int>(dw64);
      PreparedImg pi{};
      pi.dst_h = dh;
      pi.dst_w = dw;
      pi.grid_h = gh;
      pi.grid_w = gw;
      pi.token_offset = img.token_offset;
      pi.merged_tokens = mt;
      pi.rgb = prep_frame(img.rgb, img.width, img.height, dw, dh);
      if (img.rgb1 != nullptr && img.rgb1 != img.rgb) {
        pi.rgb1 = prep_frame(img.rgb1, img.width, img.height, dw, dh);
      }
      prepped.push_back(std::move(pi));
    }

    const auto* fake_vbase = reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000});
    const detail::VisionDevice fake_vd = detail::bind_vision_device(plan.vision, fake_vbase);
    std::size_t max_v_scratch = 0;
    for (const PreparedImg& pi : prepped) {
      nn::Ctx mc = nn::Ctx::measure();
      const auto* fake_rgb0 = reinterpret_cast<const std::uint8_t*>(std::uintptr_t{0x1000});
      const auto* fake_rgb1 = pi.rgb1.empty() ? nullptr : reinterpret_cast<const std::uint8_t*>(std::uintptr_t{0x2000});
      run_vision_image_pass(mc, fake_vd, nullptr, fake_rgb0, fake_rgb1, pi.dst_h, pi.dst_w, pi.grid_h, pi.grid_w,
                            nullptr);
      max_v_scratch = std::max(max_v_scratch, mc.total_bytes(256u));
    }

    const std::size_t vision_vram_need = checked::add(plan.vision.total_bytes, max_v_scratch);
    const std::size_t owned_vram = vram_bytes();
    if (owned_vram > 0 &&
        checked::add(owned_vram, vision_vram_need) > vram::usable_bytes(device, owned_vram, vram_budget_bytes, 0)) {
      evict();
    }
    const std::size_t usable_vram = vram::usable_bytes(device, 0, vram_budget_bytes, 0);
    if (vision_vram_need > usable_vram) {
      constexpr double k_mib = double(std::size_t(1) << 20);
      throw std::runtime_error(std::format(
          "qwen35: vision encoder requires {:.1f} MiB VRAM, but only {:.1f} MiB is usable",
          double(vision_vram_need) / k_mib, double(usable_vram) / k_mib));
    }

    Heap v_heap;
    Arena v_scratch;
    gpu::StreamSyncGuard v_sync(stream);
    v_heap.reserve(plan.vision.total_bytes);
    auto* v_dev = static_cast<std::byte*>(v_heap.alloc(plan.vision.total_bytes, 256u));
    {
      detail::StagedCopies v_copies{};
      const seppia::weights::gguf::File* v_gguf = vision_gguf ? &(*vision_gguf) : nullptr;
      const os::MappedFile* v_file = v_gguf != nullptr ? vision_gguf_file.get() : gguf_file.get();
      detail::collect_vision_copies(meta, plan.vision, 0u, v_copies, v_gguf, v_file);
      std::vector<DevCopy> raw_copies;
      raw_copies.reserve(v_copies.raw.size());
      for (const detail::RawCopy& rc : v_copies.raw) {
        raw_copies.push_back(DevCopy{v_dev + rc.dst_offset, rc.src});
      }
      std::vector<DevCopy> conv_copies;
      conv_copies.reserve(v_copies.conv.size());
      for (const detail::ConvCopy& cc : v_copies.conv) {
        conv_copies.push_back(DevCopy{
            v_dev + cc.dst_offset, ByteSource{v_copies.conv_data.data() + cc.host_offset, cc.bytes, nullptr, 0}});
      }
      ScopeGuard release_up([&] { uploader.release_staging(); });
      if (!raw_copies.empty()) uploader.upload_batch(raw_copies, stream, true);
      if (!conv_copies.empty()) uploader.upload_batch(conv_copies, stream, false);
      gpu::sync_setup(stream);
    }
    const detail::VisionDevice vd = detail::bind_vision_device(plan.vision, v_dev);
    v_scratch.ensure(max_v_scratch);

    std::size_t max_io_stage = 256u;
    for (const PreparedImg& pi : prepped) {
      const std::size_t rgb_bytes =
          checked::mul(checked::mul(std::size_t(pi.dst_h), std::size_t(pi.dst_w)), std::size_t(3));
      const std::size_t frame_span = checked::round_up(rgb_bytes, 256u);
      const std::size_t frames_bytes = pi.rgb1.empty() ? frame_span : checked::mul(std::size_t(2), frame_span);
      max_io_stage = std::max(max_io_stage, checked::add(frames_bytes, 256u));
    }
    std::byte* io_stage_ptr = ensure_host_buf(vision_io_stage, max_io_stage, "qwen35_vision_io_pageable");

    std::vector<VisionEmbedChunk> results;
    results.reserve(prepped.size());
    for (const PreparedImg& pi : prepped) {
      VisionEmbedChunk chunk{};
      chunk.token_offset = pi.token_offset;
      chunk.data.resize(checked::mul(std::size_t(pi.merged_tokens), std::size_t(vc.out_hidden)));
      nn::Ctx vc_ctx = nn::Ctx::over(v_scratch.at(0), v_scratch.capacity(), stream);
      run_vision_image_pass(vc_ctx, vd, io_stage_ptr, pi.rgb.data(), pi.rgb1.empty() ? nullptr : pi.rgb1.data(),
                            pi.dst_h, pi.dst_w, pi.grid_h, pi.grid_w, chunk.data.data());
      results.push_back(std::move(chunk));
    }
    v_sync.dismiss();
    v_scratch.release();
    v_heap.release();
    return results;
  }

  std::size_t measure_scratch(int tokens, int max_layer, int num_taps, bool has_3d_pos) {
    nn::Ctx mc = nn::Ctx::measure();
    auto h = mc.alloc<__nv_bfloat16>(tokens, cfg.hidden);
    auto x_norm = mc.alloc<__nv_bfloat16>(tokens, cfg.hidden);
    (void)mc.alloc<__nv_bfloat16>(tokens * std::max(1, num_taps), cfg.hidden);
    if (has_3d_pos) {
      (void)mc.alloc<std::int32_t>(3, tokens);
    }

    std::vector<std::int32_t> dummy_ids(static_cast<std::size_t>(tokens), 0);
    run_embed(mc, dummy_ids, h);

    const std::byte* fake_base = reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000});
    for (int l = 0; l <= max_layer; ++l) {
      const detail::LayerPlan& lp = plan.layers[static_cast<std::size_t>(l)];
      const detail::LayerDevice lw = detail::bind_layer_device(lp, fake_base);
      if (lp.kind == LayerKind::gdn) run_gdn_block(mc, lw, x_norm, h);
      else run_full_attn_block(mc, lw, x_norm, h, nullptr, nullptr, nullptr);
      run_mlp_block(mc, lw, x_norm, h);
    }
    return mc.total_bytes(256u);
  }
};

Encoder::Encoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Encoder::~Encoder() noexcept = default;
Encoder::Encoder(Encoder&& other) noexcept = default;
Encoder& Encoder::operator=(Encoder&& other) noexcept = default;

std::unique_ptr<Encoder> Encoder::open(const fs::path& checkpoint, const fs::path& tokenizer_path,
                                       const OpenOptions& opts) {
  int dev = opts.device;
  if (dev < 0) CUDA_CHECK(cudaGetDevice(&dev));
  kernels::require_seppia_kernels(gpu::read(dev).cc, "qwen35");

  checkpoint::Meta meta = checkpoint::probe(checkpoint);
  Config cfg = Config::probe(meta, opts.config_json);
  std::optional<sw::gguf::File> vision_gguf = detail::resolve_vision_gguf(meta, cfg, opts.mmproj_path);
  if (vision_gguf) cfg = Config::probe(meta, opts.config_json, &(*vision_gguf));
  const int loaded = (opts.max_layers > 0) ? std::min(opts.max_layers, cfg.num_layers) : cfg.num_layers;
  detail::ModelPlan plan = detail::build_model_plan(meta, cfg, loaded, vision_gguf ? &(*vision_gguf) : nullptr);
  auto tok = try_load_tokenizer(meta, cfg, checkpoint, tokenizer_path);

  auto impl = std::make_unique<Impl>(std::move(meta), std::move(vision_gguf), std::move(cfg), std::move(plan),
                                     std::move(tok), loaded, dev, opts.vram_budget_bytes);
  return std::unique_ptr<Encoder>(new Encoder(std::move(impl)));
}

const Config& Encoder::config() const noexcept {
  static const Config k_empty{};
  return impl_ ? impl_->cfg : k_empty;
}
int Encoder::loaded_layers() const noexcept { return impl_ ? impl_->loaded_layers : 0; }
int Encoder::default_feature_layer() const noexcept { return impl_ ? impl_->cfg.default_feature_layer() : 0; }
bool Encoder::is_streamed() const noexcept { return impl_ && impl_->ring_slots > 0; }
bool Encoder::is_double_buffered() const noexcept { return impl_ && impl_->ring_slots >= 2; }
bool Encoder::has_vision() const noexcept { return impl_ && impl_->plan.vision.present; }
const seppia::text::Tokenizer* Encoder::tokenizer() const noexcept {
  return (impl_ && impl_->tokenizer) ? &(*impl_->tokenizer) : nullptr;
}
std::size_t Encoder::vram_bytes() const noexcept { return impl_ ? impl_->vram_bytes() : 0u; }

namespace {

std::size_t plan_pin_bytes(const detail::ModelPlan& p) noexcept {
  const std::size_t final_norm_b = p.has_final_norm ? round_up(p.final_norm.count * sizeof(float), 256u) : 0u;
  const std::size_t stage0 = std::max(p.max_layer_bytes, final_norm_b);
  const std::size_t layer_pin = vram::sat_add(stage0, p.max_layer_bytes);
  return std::max(PinnedUploader::staging_pin_bytes(), layer_pin);
}

}  // namespace

std::size_t Encoder::pin_bytes() const noexcept {
  if (!impl_) return 0u;
  auto pinned_of = [](const std::unique_ptr<Pinned>& p) noexcept -> std::size_t {
    return (p && p->is_pinned()) ? p->size() : 0u;
  };
  const std::size_t live_pin = vram::sat_add(
      vram::sat_add(pinned_of(impl_->stage_host[0]), pinned_of(impl_->stage_host[1])),
      vram::sat_add(vram::sat_add(pinned_of(impl_->embed_host), pinned_of(impl_->vision_io_stage)),
                    impl_->uploader.pinned_bytes()));
  return std::max(plan_pin_bytes(impl_->plan), live_pin);
}

std::size_t Encoder::estimate_pin_bytes(const fs::path& checkpoint, const fs::path& config_json,
                                        const fs::path& mmproj_path) {
  if (checkpoint.empty()) return PinnedUploader::staging_pin_bytes();
  const checkpoint::Meta meta = checkpoint::probe(checkpoint);
  Config cfg = Config::probe(meta, config_json);
  const std::optional<sw::gguf::File> vision_gguf = detail::resolve_vision_gguf(meta, cfg, mmproj_path);
  if (vision_gguf) cfg = Config::probe(meta, config_json, &(*vision_gguf));
  const detail::ModelPlan plan =
      detail::build_model_plan(meta, cfg, cfg.num_layers, vision_gguf ? &(*vision_gguf) : nullptr);
  return plan_pin_bytes(plan);
}

void Encoder::set_vram_budget(std::size_t bytes) {
  if (!impl_) return;
  if (impl_->vram_budget_bytes != bytes) {
    impl_->vram_budget_bytes = bytes;
    impl_->evict();
  }
}

void Encoder::evict() noexcept {
  if (impl_) impl_->evict();
}

EncodeResult Encoder::encode(const EncodeRequest& req, cudaStream_t stream) {
  TELA_CHECK(impl_ != nullptr, "qwen35::Encoder::encode: null encoder");
  TELA_CHECK(!req.ids.empty(), "qwen35::Encoder::encode: empty token id list");
  gpu::DeviceGuard dg(impl_->device);

  const int tokens = static_cast<int>(req.ids.size());
  const int hidden = impl_->cfg.hidden;

  std::vector<int> taps;
  if (req.tap_layers.empty()) {
    taps.push_back(std::min(impl_->cfg.default_feature_layer(), impl_->loaded_layers - 1));
  } else {
    taps.assign(req.tap_layers.begin(), req.tap_layers.end());
  }
  int max_layer = 0;
  for (int layer : taps) {
    TELA_CHECK(layer >= 0 && layer < impl_->loaded_layers,
               "qwen35::Encoder::encode: tap layer out of range: " + std::to_string(layer));
    max_layer = std::max(max_layer, layer);
  }
  if (req.apply_final_norm) {
    TELA_CHECK(impl_->plan.has_final_norm, "qwen35::Encoder::encode: apply_final_norm requested without final norm");
  }

  const bool has_3d_pos = !req.pos_t.empty() || !req.pos_h.empty() || !req.pos_w.empty();
  if (has_3d_pos) {
    TELA_CHECK(impl_->cfg.mrope_interleaved, "qwen35::Encoder::encode: 3D M-RoPE requires mrope_interleaved");
    TELA_CHECK(static_cast<int>(req.pos_t.size()) == tokens && static_cast<int>(req.pos_h.size()) == tokens &&
                   static_cast<int>(req.pos_w.size()) == tokens,
               "qwen35::Encoder::encode: pos_t/pos_h/pos_w sizes must match ids.size()");
  }

  auto check_cancel = [&] {
    if (req.cancel != nullptr && req.cancel->load(std::memory_order_acquire)) {
      throw std::runtime_error("qwen35::encode: cancelled");
    }
  };
  check_cancel();

  for (const VisionTokenSpan& sp : req.vision_tokens) {
    TELA_CHECK(sp.rows > 0 && sp.token_offset >= 0 &&
                   static_cast<std::int64_t>(sp.token_offset) + static_cast<std::int64_t>(sp.rows) <=
                       static_cast<std::int64_t>(tokens),
               "qwen35::Encoder::encode: VisionTokenSpan token_offset/rows out of range");
    const std::size_t want_elems = checked::mul(std::size_t(sp.rows), std::size_t(hidden));
    TELA_CHECK(sp.data.size() == want_elems, "qwen35::Encoder::encode: VisionTokenSpan element count mismatch");
  }

  const auto vision_chunks = impl_->encode_vision_images(req.images, tokens, stream);
  gpu::StreamSyncGuard sync_guard(stream);
  check_cancel();

  const std::size_t scratch_bytes =
      impl_->measure_scratch(tokens, max_layer, static_cast<int>(taps.size()), has_3d_pos);
  impl_->ensure_weights_loaded(scratch_bytes, stream);
  impl_->scratch.ensure(scratch_bytes);

  nn::Ctx c = nn::Ctx::over(impl_->scratch.at(0), impl_->scratch.capacity(), stream);
  auto h = c.alloc<__nv_bfloat16>(tokens, hidden);
  auto x_norm = c.alloc<__nv_bfloat16>(tokens, hidden);
  auto tap_buf = c.alloc<__nv_bfloat16>(tokens * static_cast<int>(taps.size()), hidden);
  auto pos_dev = has_3d_pos ? c.alloc<std::int32_t>(3, tokens) : nn::Tensor<std::int32_t>{};

  impl_->run_embed(c, req.ids, h);
  for (const auto& chunk : vision_chunks) {
    const std::size_t dst_off = checked::mul(std::size_t(chunk.token_offset), std::size_t(hidden));
    const std::size_t bytes = checked::mul(chunk.data.size(), sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpyAsync(h.data + dst_off, chunk.data.data(), bytes, cudaMemcpyHostToDevice, stream));
  }
  for (const VisionTokenSpan& sp : req.vision_tokens) {
    const std::size_t dst_off = checked::mul(std::size_t(sp.token_offset), std::size_t(hidden));
    const std::size_t bytes = checked::mul(sp.data.size(), sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpyAsync(h.data + dst_off, sp.data.data(), bytes, cudaMemcpyHostToDevice, stream));
  }
  const std::int32_t* d_pos_t = nullptr;
  const std::int32_t* d_pos_h = nullptr;
  const std::int32_t* d_pos_w = nullptr;
  if (has_3d_pos) {
    const std::size_t pbytes = checked::mul(std::size_t(tokens), sizeof(std::int32_t));
    d_pos_t = pos_dev.data;
    d_pos_h = pos_dev.data + tokens;
    d_pos_w = pos_dev.data + 2 * tokens;
    CUDA_CHECK(cudaMemcpyAsync(pos_dev.data, req.pos_t.data(), pbytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(pos_dev.data + tokens, req.pos_h.data(), pbytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(pos_dev.data + 2 * tokens, req.pos_w.data(), pbytes, cudaMemcpyHostToDevice, stream));
  }

  const std::size_t tap_elems = std::size_t(tokens) * std::size_t(hidden);
  const std::size_t tap_bytes = tap_elems * sizeof(__nv_bfloat16);

  check_cancel();

  std::optional<AsyncLayerStreamer> async_streamer;
  if (is_double_buffered() && max_layer > 0) {
    TELA_CHECK(impl_->stage_host[0] && impl_->stage_host[1], "qwen35: double-buffered host stage missing");
    async_streamer.emplace(impl_->meta, impl_->gguf_file.get(), impl_->plan, max_layer + 1,
                           std::array<std::byte*, 2>{impl_->stage_host[0]->data(), impl_->stage_host[1]->data()},
                           impl_->stream_layer_devs, impl_->uploader, stream, req.cancel);
  }

  for (int l = 0; l <= max_layer; ++l) {
    check_cancel();
    const detail::LayerPlan& lp = impl_->plan.layers[static_cast<std::size_t>(l)];
    const detail::LayerDevice lw =
        async_streamer ? async_streamer->acquire_layer(l) : impl_->prepare_layer_device_sync(l, stream);

    norm::rms_norm(h.data, lw.input_norm, tokens, hidden, impl_->cfg.rms_eps, x_norm.data, stream);
    if (lp.kind == LayerKind::gdn) impl_->run_gdn_block(c, lw, x_norm, h);
    else impl_->run_full_attn_block(c, lw, x_norm, h, d_pos_t, d_pos_h, d_pos_w);

    norm::rms_norm(h.data, lw.post_norm, tokens, hidden, impl_->cfg.rms_eps, x_norm.data, stream);
    impl_->run_mlp_block(c, lw, x_norm, h);

    for (std::size_t ti = 0; ti < taps.size(); ++ti) {
      if (taps[ti] != l) continue;
      __nv_bfloat16* dst = tap_buf.data + ti * tap_elems;
      if (req.apply_final_norm && l == max_layer) {
        norm::rms_norm(h.data, impl_->final_norm_dev, tokens, hidden, impl_->cfg.rms_eps, dst, stream);
      } else {
        gpu::copy_d2d(dst, h.data, tap_bytes, stream);
      }
    }

    if (async_streamer) async_streamer->release_and_prefetch_next(l);
  }

  EncodeResult result{};
  result.tokens = tokens;
  result.hidden = hidden;
  result.taps.resize(taps.size());
  for (std::size_t ti = 0; ti < taps.size(); ++ti) {
    result.taps[ti].resize(tap_elems);
    CUDA_CHECK(cudaMemcpyAsync(result.taps[ti].data(), tap_buf.data + ti * tap_elems, tap_bytes,
                               cudaMemcpyDeviceToHost, stream));
  }
  gpu::sync_download(stream);
  async_streamer.reset();
  sync_guard.dismiss();
  return result;
}

VisionEncodeResult Encoder::encode_vision(std::span<const ImageRef> images, cudaStream_t stream) {
  TELA_CHECK(impl_ != nullptr, "qwen35::Encoder::encode_vision: null encoder");
  TELA_CHECK(!images.empty(), "qwen35::Encoder::encode_vision: empty image list");
  gpu::DeviceGuard dg(impl_->device);

  std::vector<ImageRef> normalized(images.begin(), images.end());
  for (ImageRef& img : normalized) img.token_offset = 0;

  const auto chunks = impl_->encode_vision_images(normalized, std::numeric_limits<int>::max(), stream);
  const int dim = impl_->cfg.vision.out_hidden;
  TELA_CHECK(dim > 0, "qwen35::Encoder::encode_vision: invalid vision out_hidden");

  std::size_t total_elems = 0;
  for (const auto& chunk : chunks) total_elems = checked::add(total_elems, chunk.data.size());
  TELA_CHECK(total_elems % static_cast<std::size_t>(dim) == 0,
             "qwen35::Encoder::encode_vision: vision token element count not divisible by out_hidden");
  const std::size_t total_rows = total_elems / static_cast<std::size_t>(dim);
  TELA_CHECK(total_rows > 0 && total_rows <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
             "qwen35::Encoder::encode_vision: vision token row count out of range");

  VisionEncodeResult out{};
  out.rows = static_cast<int>(total_rows);
  out.dim = dim;
  out.tokens.resize(total_elems);
  std::size_t cursor = 0;
  for (const auto& chunk : chunks) {
    for (const __nv_bfloat16 v : chunk.data) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, &v, sizeof(bits));
      out.tokens[cursor++] = bf16::to_f32(bits);
    }
  }
  return out;
}

}  // namespace tela::qwen35
