#include "models/qwen35/qwen35.h"

#include "core/arena.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "gpu/profile.h"
#include "gpu/seppia.h"
#include "kernels/attn/gqa_prefill.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/ext.h"
#include "kernels/norm/norm.h"
#include "models/common/fit.h"
#include "models/common/tokenizer_io.h"
#include "models/qwen35/kernels/ops.h"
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

}  // namespace

struct Encoder::Impl {
  std::shared_ptr<const checkpoint::Meta> meta;
  Config cfg;
  detail::ModelPlan plan;
  std::optional<seppia::text::Tokenizer> tokenizer;
  int loaded_layers = 0;
  int layer_begin = 0;
  int layer_end = 0;
  bool force_resident = false;
  int device = 0;
  gpu::Facts facts{};
  seppia::gpu::Facts seppia_facts{};
  std::size_t vram_budget_bytes = 0;

  Heap weight_heap;
  Arena scratch;
  std::unique_ptr<Pinned> stage_host;
  std::unique_ptr<Pinned> embed_host;
  std::vector<detail::LayerDevice> layer_devs;
  std::byte* stream_layer_dev = nullptr;
  const float* final_norm_dev = nullptr;
  bool weights_loaded = false;
  bool streamed = false;

  Impl(std::shared_ptr<const checkpoint::Meta> m, Config c, detail::ModelPlan p,
       std::optional<seppia::text::Tokenizer> tok, int layers,
       int begin, int end, int dev, std::size_t budget, bool force)
      : meta(std::move(m)),
        cfg(std::move(c)),
        plan(std::move(p)),
        tokenizer(std::move(tok)),
        loaded_layers(layers),
        layer_begin(begin),
        layer_end(end),
        force_resident(force),
        device(dev),
        vram_budget_bytes(budget) {
    gpu::DeviceGuard dg(device);
    facts = gpu::read(device);
    seppia_facts = gpu::to_seppia_facts(facts);
  }

  ~Impl() noexcept { evict(); }

  void evict() noexcept {
    gpu::NothrowDeviceGuard dg(device);
    weight_heap.release();
    scratch.release();
    stage_host.reset();
    embed_host.reset();
    layer_devs.clear();
    stream_layer_dev = nullptr;
    final_norm_dev = nullptr;
    weights_loaded = false;
    streamed = false;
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
    if (weights_loaded) return;
    const std::size_t final_norm_bytes =
        plan.has_final_norm ? round_up(plan.final_norm.count * sizeof(float), 256u) : 0u;
    std::size_t owned_layer_bytes = 0;
    std::size_t owned_max_layer_bytes = 0;
    for (int l = layer_begin; l < layer_end; ++l) {
      const detail::LayerPlan& lp = plan.layers[static_cast<std::size_t>(l)];
      owned_layer_bytes = checked::add(owned_layer_bytes, lp.total_bytes);
      owned_max_layer_bytes = std::max(owned_max_layer_bytes, lp.total_bytes);
    }
    const std::size_t resident_need = checked::add(owned_layer_bytes, final_norm_bytes);
    const std::size_t usable = vram::usable_bytes(device, vram_bytes(), vram_budget_bytes, scratch_reserve_bytes);
    streamed = !force_resident && (resident_need > usable);

    weight_heap.release();
    layer_devs.clear();
    stream_layer_dev = nullptr;
    final_norm_dev = nullptr;

    const std::size_t stage_bytes = std::max(owned_max_layer_bytes, final_norm_bytes);
    std::byte* stage_ptr = ensure_host_buf(stage_host, stage_bytes, "qwen35_stage_pin_pageable");

    if (!streamed) {
      weight_heap.reserve(resident_need);
      if (plan.has_final_norm) {
        auto* fn_dev = static_cast<std::byte*>(weight_heap.alloc(final_norm_bytes, 256u));
        detail::stage_vec_host(*meta, plan.final_norm, reinterpret_cast<float*>(stage_ptr));
        CUDA_CHECK(cudaMemcpyAsync(fn_dev, stage_ptr, plan.final_norm.count * sizeof(float), cudaMemcpyHostToDevice,
                                   stream));
        gpu::sync_setup(stream);
        final_norm_dev = reinterpret_cast<const float*>(fn_dev);
      }
      layer_devs.resize(static_cast<std::size_t>(loaded_layers));
      for (int l = layer_begin; l < layer_end; ++l) {
        const detail::LayerPlan& lp = plan.layers[static_cast<std::size_t>(l)];
        auto* dst_dev = static_cast<std::byte*>(weight_heap.alloc(lp.total_bytes, 256u));
        detail::stage_layer_host(*meta, lp, stage_ptr);
        CUDA_CHECK(cudaMemcpyAsync(dst_dev, stage_ptr, lp.total_bytes, cudaMemcpyHostToDevice, stream));
        gpu::sync_setup(stream);
        layer_devs[static_cast<std::size_t>(l)] = detail::bind_layer_device(lp, dst_dev);
      }
      stage_host.reset();
    } else {
      const std::size_t stream_need = checked::add(owned_max_layer_bytes, final_norm_bytes);
      weight_heap.reserve(stream_need);
      if (plan.has_final_norm) {
        auto* fn_dev = static_cast<std::byte*>(weight_heap.alloc(final_norm_bytes, 256u));
        detail::stage_vec_host(*meta, plan.final_norm, reinterpret_cast<float*>(stage_ptr));
        CUDA_CHECK(cudaMemcpyAsync(fn_dev, stage_ptr, plan.final_norm.count * sizeof(float), cudaMemcpyHostToDevice,
                                   stream));
        gpu::sync_setup(stream);
        final_norm_dev = reinterpret_cast<const float*>(fn_dev);
      }
      stream_layer_dev = static_cast<std::byte*>(weight_heap.alloc(owned_max_layer_bytes, 256u));
    }
    weights_loaded = true;
  }

  detail::LayerDevice prepare_layer_device(int layer, cudaStream_t stream) {
    if (!streamed) return layer_devs[static_cast<std::size_t>(layer)];
    const detail::LayerPlan& lp = plan.layers[static_cast<std::size_t>(layer)];
    gpu::sync_setup(stream);
    std::byte* stage_ptr = stage_host ? stage_host->data() : nullptr;
    TELA_CHECK(stage_ptr != nullptr, "qwen35: streaming stage buffer missing");
    detail::stage_layer_host(*meta, lp, stage_ptr);
    CUDA_CHECK(cudaMemcpyAsync(stream_layer_dev, stage_ptr, lp.total_bytes, cudaMemcpyHostToDevice, stream));
    return detail::bind_layer_device(lp, stream_layer_dev);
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
        detail::stage_embed_rows_host(*meta, plan.embed, ids, h_data, nullptr);
        CUDA_CHECK(cudaMemcpyAsync(h.data, h_data, data_bytes, cudaMemcpyHostToDevice, c.stream));
      }
      return;
    }

    auto dev_data = c.alloc_ws(data_bytes);
    auto dev_scales = scale_bytes > 0 ? c.alloc_ws(scale_bytes) : nn::Workspace{};
    if (!c.is_measuring()) {
      std::byte* h_data = ensure_host_buf(embed_host, host_bytes, "qwen35_embed_pin_pageable");
      auto* h_scales = scale_bytes > 0 ? reinterpret_cast<float*>(h_data + round_up(data_bytes, 256u)) : nullptr;
      detail::stage_embed_rows_host(*meta, plan.embed, ids, h_data, h_scales);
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

  static void ensure_arena(Arena& a, std::size_t bytes) {
    if (a.capacity() < bytes) a.resize(bytes);
  }

  void run_vision_image_pass(nn::Ctx& c, const detail::VisionDevice& vd, PinnedUploader* up,
                             const std::uint8_t* rgb_h, int dst_h, int dst_w, int grid_h, int grid_w,
                             __nv_bfloat16* out_h) const {
    const VisionConfig& vc = cfg.vision;
    const int patches = grid_h * grid_w;
    const int m2 = vc.spatial_merge * vc.spatial_merge;
    const int merged_tokens = patches / m2;
    const std::size_t rgb_bytes = checked::mul(checked::mul(std::size_t(dst_h), std::size_t(dst_w)), std::size_t(3));

    auto rgb_ws = c.alloc_ws(rgb_bytes);
    auto segs_dev = c.alloc<std::int32_t>(1, 2);
    auto grids_dev = c.alloc<int2>(1, 1);
    auto rope_dev = c.alloc<float2>(patches, vc.head_dim / 2);
    auto x = c.alloc<float>(patches, vc.hidden);
    auto out_dev = c.alloc<__nv_bfloat16>(merged_tokens, vc.out_hidden);

    if (!c.is_measuring()) {
      TELA_CHECK(up != nullptr, "qwen35: null vision uploader");
      const std::array<std::int32_t, 2> segs_h = {0, patches};
      const int2 grid_h2 = make_int2(grid_h, grid_w);
      up->upload(rgb_ws.data, rgb_h, rgb_bytes, c.stream);
      up->upload(segs_dev.data, segs_h.data(), sizeof(segs_h), c.stream);
      up->upload(grids_dev.data, &grid_h2, sizeof(grid_h2), c.stream);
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
        const auto* rgb_dev = static_cast<const std::uint8_t*>(rgb_ws.data);
        text_encoder::vision_ops::patchify_span(rgb_dev, dst_h, dst_w, rgb_dev, dst_h, dst_w, grid_h, grid_w,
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
    TELA_CHECK(plan.vision.present && cfg.vision.valid(),
               "qwen35: image references require a Qwen3.5 safetensors checkpoint containing model.visual.* weights "
               "(e.g. qwen3.5_27b_w4a8_int.safetensors); the loaded checkpoint has no vision tower");

    const VisionConfig& vc = cfg.vision;
    const int m2 = vc.spatial_merge * vc.spatial_merge;
    struct PreparedImg {
      std::vector<std::uint8_t> rgb;
      int dst_h = 0;
      int dst_w = 0;
      int grid_h = 0;
      int grid_w = 0;
      int token_offset = 0;
      int merged_tokens = 0;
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
      if (img.width == dw && img.height == dh) {
        const std::size_t nbytes = checked::mul(checked::mul(std::size_t(dh), std::size_t(dw)), std::size_t(3));
        pi.rgb.assign(img.rgb, img.rgb + nbytes);
      } else {
        pi.rgb = vae::fit_sheet(img.rgb, img.width, img.height, dw, dh);
      }
      prepped.push_back(std::move(pi));
    }

    Heap v_heap;
    Arena v_scratch;
    gpu::StreamSyncGuard v_sync(stream);
    v_heap.reserve(plan.vision.total_bytes);
    auto* v_dev = static_cast<std::byte*>(v_heap.alloc(plan.vision.total_bytes, 256u));
    {
      auto v_stage = try_pin(plan.vision.total_bytes, os::host_pin_headroom_bytes(), "qwen35_vision_pin_pageable");
      TELA_CHECK(v_stage && v_stage->data() != nullptr, "qwen35: failed to allocate vision host stage");
      detail::stage_vision_host(*meta, plan.vision, v_stage->data());
      CUDA_CHECK(cudaMemcpyAsync(v_dev, v_stage->data(), plan.vision.total_bytes, cudaMemcpyHostToDevice, stream));
      gpu::sync_setup(stream);
    }
    const detail::VisionDevice vd = detail::bind_vision_device(plan.vision, v_dev);
    std::size_t max_v_scratch = 0;
    for (const PreparedImg& pi : prepped) {
      nn::Ctx mc = nn::Ctx::measure();
      run_vision_image_pass(mc, vd, nullptr, nullptr, pi.dst_h, pi.dst_w, pi.grid_h, pi.grid_w, nullptr);
      max_v_scratch = std::max(max_v_scratch, mc.total_bytes(256u));
    }
    ensure_arena(v_scratch, max_v_scratch);

    PinnedUploader v_up("qwen35_vision_stage");
    std::vector<VisionEmbedChunk> results;
    results.reserve(prepped.size());
    for (const PreparedImg& pi : prepped) {
      VisionEmbedChunk chunk{};
      chunk.token_offset = pi.token_offset;
      chunk.data.resize(checked::mul(std::size_t(pi.merged_tokens), std::size_t(vc.out_hidden)));
      nn::Ctx vc_ctx = nn::Ctx::over(v_scratch.at(0), v_scratch.capacity(), stream);
      run_vision_image_pass(vc_ctx, vd, &v_up, pi.rgb.data(), pi.dst_h, pi.dst_w, pi.grid_h, pi.grid_w,
                            chunk.data.data());
      results.push_back(std::move(chunk));
    }
    gpu::sync_download(stream);
    v_sync.dismiss();
    v_scratch.release();
    v_heap.release();
    return results;
  }

  std::size_t measure_scratch(int tokens, int max_layer, int num_taps, bool has_3d_pos, int begin_layer = 0) {
    nn::Ctx mc = nn::Ctx::measure();
    auto h = mc.alloc<__nv_bfloat16>(tokens, cfg.hidden);
    auto x_norm = mc.alloc<__nv_bfloat16>(tokens, cfg.hidden);
    (void)mc.alloc<__nv_bfloat16>(tokens * std::max(1, num_taps), cfg.hidden);
    if (has_3d_pos) {
      (void)mc.alloc<std::int32_t>(3, tokens);
    }

    std::vector<std::int32_t> dummy_ids(static_cast<std::size_t>(tokens), 0);
    if (begin_layer == 0) run_embed(mc, dummy_ids, h);

    const std::byte* fake_base = reinterpret_cast<const std::byte*>(std::uintptr_t{0x1000});
    for (int l = begin_layer; l <= max_layer; ++l) {
      const detail::LayerPlan& lp = plan.layers[static_cast<std::size_t>(l)];
      const detail::LayerDevice lw = detail::bind_layer_device(lp, fake_base);
      if (lp.kind == LayerKind::gdn) run_gdn_block(mc, lw, x_norm, h);
      else run_full_attn_block(mc, lw, x_norm, h, nullptr, nullptr, nullptr);
      run_mlp_block(mc, lw, x_norm, h);
    }
    return mc.total_bytes(256u);
  }

  void ensure_scratch(std::size_t bytes) {
    if (scratch.capacity() < bytes) scratch.resize(bytes);
  }
};

Encoder::Encoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Encoder::~Encoder() noexcept = default;
Encoder::Encoder(Encoder&& other) noexcept = default;
Encoder& Encoder::operator=(Encoder&& other) noexcept = default;

std::unique_ptr<Encoder> Encoder::open(const fs::path& checkpoint, const fs::path& tokenizer_path,
                                       const OpenOptions& opts) {
  std::shared_ptr<const checkpoint::Meta> meta = opts.shared_meta
                                                    ? opts.shared_meta
                                                    : std::make_shared<checkpoint::Meta>(checkpoint::probe(checkpoint));
  Config cfg = Config::probe(*meta, opts.config_json);
  int loaded = (opts.max_layers > 0) ? std::min(opts.max_layers, cfg.num_layers) : cfg.num_layers;
  if (opts.layer_end > 0) loaded = std::min(loaded, opts.layer_end);
  const int begin = opts.layer_begin;
  TELA_CHECK(begin >= 0 && begin < loaded && loaded <= cfg.num_layers, "qwen35: invalid layer range");
  detail::ModelPlan plan = detail::build_model_plan(*meta, cfg, loaded);
  auto tok = opts.load_tokenizer ? try_load_tokenizer(*meta, cfg, checkpoint, tokenizer_path) : std::nullopt;

  int dev = opts.device;
  if (dev < 0) CUDA_CHECK(cudaGetDevice(&dev));
  auto impl = std::make_unique<Impl>(std::move(meta), std::move(cfg), std::move(plan), std::move(tok), loaded, begin,
                                     loaded, dev, opts.vram_budget_bytes, opts.force_resident);
  return std::unique_ptr<Encoder>(new Encoder(std::move(impl)));
}

const Config& Encoder::config() const noexcept {
  static const Config k_empty{};
  return impl_ ? impl_->cfg : k_empty;
}
int Encoder::loaded_layers() const noexcept { return impl_ ? impl_->loaded_layers : 0; }
int Encoder::default_feature_layer() const noexcept { return impl_ ? impl_->cfg.default_feature_layer() : 0; }
bool Encoder::is_streamed() const noexcept { return impl_ && impl_->streamed; }
bool Encoder::has_vision() const noexcept { return impl_ && impl_->plan.vision.present; }
const seppia::text::Tokenizer* Encoder::tokenizer() const noexcept {
  return (impl_ && impl_->tokenizer) ? &(*impl_->tokenizer) : nullptr;
}
std::size_t Encoder::vram_bytes() const noexcept { return impl_ ? impl_->vram_bytes() : 0u; }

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

void Encoder::prepare_weights(int tokens, cudaStream_t stream) {
  TELA_CHECK(impl_ != nullptr, "qwen35::Encoder::prepare_weights: null encoder");
  TELA_CHECK(tokens > 0, "qwen35::Encoder::prepare_weights: tokens must be positive");
  gpu::DeviceGuard dg(impl_->device);
  const std::size_t scratch_bytes = impl_->measure_scratch(tokens, impl_->layer_end - 1, 1, false, impl_->layer_begin);
  impl_->ensure_weights_loaded(scratch_bytes, stream);
  impl_->ensure_scratch(scratch_bytes);
}

EncodeResult Encoder::encode_stage(const EncodeRequest& req, std::span<const __nv_bfloat16> hidden_in,
                                   cudaStream_t stream) {
  TELA_CHECK(impl_ != nullptr, "qwen35::Encoder::encode_stage: null encoder");
  TELA_CHECK(!req.ids.empty(), "qwen35::Encoder::encode_stage: empty token id list");
  TELA_CHECK(req.images.empty(), "qwen35::Encoder::encode_stage: vision images are not supported");
  const int tokens = static_cast<int>(req.ids.size());
  const int hidden = impl_->cfg.hidden;
  const std::size_t elems = std::size_t(tokens) * std::size_t(hidden);
  if (impl_->layer_begin == 0) {
    TELA_CHECK(hidden_in.empty(), "qwen35::Encoder::encode_stage: first stage expects empty input");
  } else {
    TELA_CHECK(hidden_in.size() == elems, "qwen35::Encoder::encode_stage: hidden input size mismatch");
  }

  prepare_weights(tokens, stream);
  gpu::DeviceGuard dg(impl_->device);
  nn::Ctx c = nn::Ctx::over(impl_->scratch.at(0), impl_->scratch.capacity(), stream);
  auto h = c.alloc<__nv_bfloat16>(tokens, hidden);
  auto x_norm = c.alloc<__nv_bfloat16>(tokens, hidden);
  if (impl_->layer_begin == 0) {
    impl_->run_embed(c, req.ids, h);
  } else {
    CUDA_CHECK(cudaMemcpyAsync(h.data, hidden_in.data(), elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  }
  for (int l = impl_->layer_begin; l < impl_->layer_end; ++l) {
    const detail::LayerPlan& lp = impl_->plan.layers[static_cast<std::size_t>(l)];
    const detail::LayerDevice lw = impl_->prepare_layer_device(l, stream);
    norm::rms_norm(h.data, lw.input_norm, tokens, hidden, impl_->cfg.rms_eps, x_norm.data, stream);
    if (lp.kind == LayerKind::gdn) impl_->run_gdn_block(c, lw, x_norm, h);
    else impl_->run_full_attn_block(c, lw, x_norm, h, nullptr, nullptr, nullptr);
    norm::rms_norm(h.data, lw.post_norm, tokens, hidden, impl_->cfg.rms_eps, x_norm.data, stream);
    impl_->run_mlp_block(c, lw, x_norm, h);
  }

  EncodeResult result{};
  result.tokens = tokens;
  result.hidden = hidden;
  result.taps.resize(1);
  result.taps[0].resize(elems);
  CUDA_CHECK(cudaMemcpyAsync(result.taps[0].data(), h.data, elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost,
                             stream));
  gpu::sync_download(stream);
  return result;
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

  const auto vision_chunks = impl_->encode_vision_images(req.images, tokens, stream);
  gpu::StreamSyncGuard sync_guard(stream);

  const std::size_t scratch_bytes =
      impl_->measure_scratch(tokens, max_layer, static_cast<int>(taps.size()), has_3d_pos);
  impl_->ensure_weights_loaded(scratch_bytes, stream);
  impl_->ensure_scratch(scratch_bytes);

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

  for (int l = 0; l <= max_layer; ++l) {
    const detail::LayerPlan& lp = impl_->plan.layers[static_cast<std::size_t>(l)];
    const detail::LayerDevice lw = impl_->prepare_layer_device(l, stream);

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
  sync_guard.dismiss();
  return result;
}

}  // namespace tela::qwen35
