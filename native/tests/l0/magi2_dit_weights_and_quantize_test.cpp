#include "common/test_support.h"
#include "core/arena.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/cuda_raii.h"
#include "core/json.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/linear/ext.h"
#include "models/common/quant_meta.h"
#include "models/magi2/config.h"
#include "models/magi2/dit_weights.h"
#include "models/magi2/quantize.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using namespace tela::models::magi2;
namespace fs = std::filesystem;
using check::require;

Config make_mini_config() {
  Config c{};
  c.num_layers = 4;
  c.hidden = 256;
  c.head_dim = 64;
  c.q_heads = 4;
  c.kv_heads = 2;
  c.video_in_channels = 48;
  c.audio_in_channels = 64;
  c.text_in_channels = 5120;
  c.intermediate_size = 256;
  c.mm_layers = {0, 3, -1, -1};
  c.mm_layer_count = 2;
  c.use_multimodal_rope = true;
  c.mhc_streams = 4;
  c.moe_heads = 2;
  c.moe_experts = 4;
  c.moe_top_k = 2;
  c.moe_route_scale = 5.16f;
  c.moe_first_layer = 1;
  c.moe_last_layer = 2;
  c.expert_intermediate = 256;
  c.shared_intermediate = 256;
  c.modality_intermediate = 256;
  c.split_merge_intermediate = 512;
  validate(c);
  return c;
}

void write_mini_config_json(const fs::path& path, const Config& c) {
  nlohmann::json j = {
      {"arch_config",
       {
           {"num_layers", c.num_layers},
           {"hidden_size", c.hidden},
           {"head_dim", c.head_dim},
           {"num_heads_q", c.q_heads},
           {"num_heads_kv", c.kv_heads},
           {"video_in_channels", c.video_in_channels},
           {"audio_in_channels", c.audio_in_channels},
           {"text_in_channels", c.text_in_channels},
           {"intermediate_size", c.intermediate_size},
           {"use_multimodal_rope", c.use_multimodal_rope},
           {"mm_layers", {0, 3}},
           {"mhc_config", {{"num_stream", c.mhc_streams}}},
           {"moe_config",
            {
                {"num_experts", c.moe_experts},
                {"top_k", c.moe_top_k},
                {"route_scale", c.moe_route_scale},
                {"num_heads", c.moe_heads},
                {"expert_intermediate_size", c.expert_intermediate},
                {"shared_expert_intermediate_size", c.shared_intermediate},
                {"modality_specific_expert_intermediate_size", c.modality_intermediate},
                {"split_merge_intermediate_size", c.split_merge_intermediate},
                {"moe_layers", {1, 2}},
            }},
       }},
  };
  const std::string text = j.dump(2) + "\n";
  std::FILE* fp = os::open_file_write(path);
  require(fp != nullptr, "open config.json for write");
  require(std::fwrite(text.data(), 1, text.size(), fp) == text.size(), "write config.json");
  require(std::fclose(fp) == 0, "close config.json");
}

struct MiniCheckpointBuilder {
  std::vector<std::vector<std::byte>> storage;
  std::vector<std::pair<std::string, TensorView>> views;

  void add_f32(const std::string& name, std::vector<std::int64_t> shape, float base_val) {
    std::size_t elems = 1;
    for (std::int64_t d : shape) elems *= static_cast<std::size_t>(d);
    std::vector<std::byte> buf(elems * sizeof(float));
    auto* f = reinterpret_cast<float*>(buf.data());
    for (std::size_t i = 0; i < elems; ++i) {
      f[i] = base_val + static_cast<float>(static_cast<int>(i % 17u) - 8) * 0.01f;
    }
    const std::byte* ptr = buf.data();
    const std::size_t bytes = buf.size();
    storage.push_back(std::move(buf));
    views.emplace_back(name, TensorView{Dtype::f32, std::move(shape), ptr, bytes});
  }

  void add_bf16(const std::string& name, std::vector<std::int64_t> shape, float seed) {
    std::size_t elems = 1;
    for (std::int64_t d : shape) elems *= static_cast<std::size_t>(d);
    std::vector<std::byte> buf(elems * sizeof(std::uint16_t));
    auto* u = reinterpret_cast<std::uint16_t*>(buf.data());
    for (std::size_t i = 0; i < elems; ++i) {
      const float v = seed * 0.1f + static_cast<float>(static_cast<int>(i % 29u) - 14) * 0.05f;
      u[i] = bf16::from_f32(v);
    }
    const std::byte* ptr = buf.data();
    const std::size_t bytes = buf.size();
    storage.push_back(std::move(buf));
    views.emplace_back(name, TensorView{Dtype::bf16, std::move(shape), ptr, bytes});
  }

  void add_raw(const std::string& name, Dtype dt, std::vector<std::int64_t> shape, std::vector<std::byte> buf) {
    const std::byte* ptr = buf.data();
    const std::size_t bytes = buf.size();
    storage.push_back(std::move(buf));
    views.emplace_back(name, TensorView{dt, std::move(shape), ptr, bytes});
  }

  void add_str_u8(const std::string& name, const std::string& s) {
    std::vector<std::byte> buf(s.size());
    std::memcpy(buf.data(), s.data(), s.size());
    add_raw(name, Dtype::u8, {static_cast<std::int64_t>(s.size())}, std::move(buf));
  }

  void add_asym_w4a8(const std::string& stem, int experts, int rows, int cols) {
    const bool is_3d = experts > 0;
    const std::size_t e = is_3d ? static_cast<std::size_t>(experts) : 1u;
    std::vector<std::byte> w(e * std::size_t(rows) * std::size_t(cols / 2), std::byte{0x21});
    std::vector<std::byte> srel(e * std::size_t(rows) * std::size_t(cols / 16), std::byte{0x38});
    std::vector<std::byte> sch(e * std::size_t(rows) * sizeof(float));
    auto* sf = reinterpret_cast<float*>(sch.data());
    std::fill(sf, sf + e * std::size_t(rows), 0.02f);
    std::vector<std::byte> cb(16u * sizeof(float));
    auto* cf = reinterpret_cast<float*>(cb.data());
    for (int i = 0; i < 16; ++i) cf[i] = static_cast<float>(i - 8) * 10.0f;

    if (is_3d) {
      add_raw(stem + ".weight", Dtype::i8, {experts, rows, cols / 2}, std::move(w));
      add_raw(stem + ".weight_s_rel", Dtype::f8_e4m3, {experts, rows, cols / 16}, std::move(srel));
      add_raw(stem + ".weight_s_channel", Dtype::f32, {experts, rows}, std::move(sch));
      add_raw(stem + ".weight_codebook", Dtype::f32, {16}, std::move(cb));
      add_str_u8(stem + ".comfy_quant",
                 R"({"format":"asym_w4a8_int8","convrot":true,"convrot_groupsize":256,"group_size":16,"num_experts":)" +
                     std::to_string(experts) + "}");
    } else {
      add_raw(stem + ".weight", Dtype::i8, {rows, cols / 2}, std::move(w));
      add_raw(stem + ".weight_s_rel", Dtype::f8_e4m3, {rows, cols / 16}, std::move(srel));
      add_raw(stem + ".weight_s_channel", Dtype::f32, {rows}, std::move(sch));
      add_raw(stem + ".weight_codebook", Dtype::f32, {16}, std::move(cb));
      add_str_u8(stem + ".comfy_quant",
                 R"({"format":"asym_w4a8_int8","convrot":true,"convrot_groupsize":256,"group_size":16})");
    }
  }

  void add_exl3_moe(const std::string& stem, int experts, int rows, int cols, int bits) {
    const int kt = cols / 16;
    const int nt = rows / 16;
    const int packed = 16 * bits;
    std::vector<std::byte> tr(std::size_t(experts) * kt * nt * packed * sizeof(std::int16_t), std::byte{0x11});
    std::vector<std::byte> suh(std::size_t(experts) * cols * sizeof(std::uint16_t), std::byte{0x3c});
    std::vector<std::byte> svh(std::size_t(experts) * rows * sizeof(std::uint16_t), std::byte{0x3c});
    add_raw(stem + ".trellis", Dtype::i16, {experts, kt, nt, packed}, std::move(tr));
    add_raw(stem + ".suh", Dtype::f16, {experts, cols}, std::move(suh));
    add_raw(stem + ".svh", Dtype::f16, {experts, rows}, std::move(svh));
  }

  void write(const fs::path& dir, const Config& c) {
    fs::create_directories(dir);
    write_mini_config_json(dir / "config.json", c);
    write_safetensors(dir / "model.safetensors", views);
  }
};

enum class SynthKind : std::uint8_t { bf16, asym_w4a8, exl3_moe };

fs::path build_mini_checkpoint(const fs::path& dir, const Config& c, SynthKind kind) {
  MiniCheckpointBuilder b;
  const int mhc = c.mhc_dim();
  b.add_f32("pre_adapter.video_embedder.weight", {mhc, c.video_in_channels}, 0.25f);
  b.add_f32("pre_adapter.video_embedder.bias", {mhc}, 0.01f);
  b.add_f32("pre_adapter.audio_embedder.weight", {mhc, c.audio_in_channels}, 0.30f);
  b.add_f32("pre_adapter.audio_embedder.bias", {mhc}, 0.02f);
  b.add_f32("pre_adapter.text_embedder.weight", {mhc, c.text_in_channels}, 0.05f);
  b.add_f32("pre_adapter.text_embedder.bias", {mhc}, 0.03f);
  b.add_f32("post_adapter.final_linear_video.weight", {c.video_in_channels, mhc}, 0.15f);
  b.add_f32("post_adapter.final_linear_audio.weight", {c.audio_in_channels, mhc}, 0.20f);

  for (int l = 0; l < c.num_layers; ++l) {
    const std::string p = "block.layers." + std::to_string(l) + ".";
    const int ma = c.attn_modalities(l);
    b.add_f32(p + "attention.pre_norm.weight", {ma * c.hidden}, 1.0f);
    b.add_f32(p + "attention.linear_g.weight", {ma * c.q_heads, c.hidden}, 0.1f);
    if (kind == SynthKind::asym_w4a8) b.add_bf16(p + "attention.q_norm.weight", {ma * c.head_dim}, 1.0f);
    else b.add_f32(p + "attention.q_norm.weight", {ma * c.head_dim}, 1.0f);
    b.add_f32(p + "attention.k_norm.weight", {ma * c.head_dim}, 1.0f);
    b.add_f32(p + "attention.sinks", {c.q_heads}, -0.5f);
    b.add_f32(p + "mhc_attn.proj.weight", {ma * 24, mhc}, 0.02f);
    b.add_f32(p + "mhc_attn.bias", {24}, 0.0f);
    b.add_f32(p + "mhc_mlp.proj.weight", {ma * 24, mhc}, 0.02f);
    b.add_f32(p + "mhc_mlp.bias", {24}, 0.0f);
    b.add_f32(p + "mlp.pre_norm.weight", {3 * c.hidden}, 1.0f);

    auto add_dense = [&](const std::string& stem, int rows, int cols, float seed) {
      if (kind == SynthKind::asym_w4a8) {
        b.add_asym_w4a8(stem, 0, rows, cols);
      } else {
        b.add_bf16(stem + ".weight", {rows, cols}, seed);
      }
    };

    add_dense(p + "attention.linear_qkv", ma * c.qkv_rows(), c.hidden, 1.0f + float(l));
    add_dense(p + "attention.linear_proj", ma * c.hidden, c.q_dim(), 2.0f + float(l));

    if (!c.is_moe_layer(l)) {
      add_dense(p + "mlp.gate_up_proj", 3 * 2 * c.intermediate_size, c.hidden, 3.0f + float(l));
      add_dense(p + "mlp.down_proj", 3 * c.hidden, c.intermediate_size, 4.0f + float(l));
    } else {
      add_dense(p + "mlp.split_linear", c.split_merge_intermediate, c.hidden, 5.0f);
      add_dense(p + "mlp.merge_linear", c.hidden, c.split_merge_intermediate, 6.0f);
      add_dense(p + "mlp.shared_gate_up_proj", 2 * c.shared_intermediate, c.hidden, 7.0f);
      add_dense(p + "mlp.shared_down_proj", c.hidden, c.shared_intermediate, 8.0f);
      add_dense(p + "mlp.modality_gate_up_proj", 3 * 2 * c.modality_intermediate, c.hidden, 9.0f);
      add_dense(p + "mlp.modality_down_proj", 3 * c.hidden, c.modality_intermediate, 10.0f);
      b.add_f32(p + "mlp.moe_mlp.router.weight", {c.moe_total_experts(), c.moe_d_head()}, 0.05f);
      b.add_f32(p + "mlp.moe_mlp.router.expert_bias", {c.moe_total_experts()}, 0.0f);
      if (kind == SynthKind::asym_w4a8) {
        b.add_asym_w4a8(p + "mlp.moe_mlp.W_gate_up", c.moe_total_experts(), 2 * c.expert_intermediate, c.moe_d_head());
        b.add_asym_w4a8(p + "mlp.moe_mlp.W_down", c.moe_total_experts(), c.moe_d_head(), c.expert_intermediate);
      } else if (kind == SynthKind::exl3_moe) {
        b.add_exl3_moe(p + "mlp.moe_mlp.W_gate_up", c.moe_total_experts(), 2 * c.expert_intermediate, c.moe_d_head(), 3);
        b.add_exl3_moe(p + "mlp.moe_mlp.W_down", c.moe_total_experts(), c.moe_d_head(), c.expert_intermediate, 4);
      } else {
        b.add_bf16(p + "mlp.moe_mlp.W_gate_up", {c.moe_total_experts(), 2 * c.expert_intermediate, c.moe_d_head()}, 11.0f);
        b.add_bf16(p + "mlp.moe_mlp.W_down", {c.moe_total_experts(), c.moe_d_head(), c.expert_intermediate}, 12.0f);
      }
    }
  }

  b.write(dir, c);
  return dir / "model.safetensors";
}

void verify_stream_all_pieces(const DitWeights& w, cudaStream_t stream) {
  const Pieces& sp = w.stream_pieces();
  if (sp.copies.empty()) return;
  Arena ring_buf;
  ring_buf.resize(sp.slot_bytes * 2u);
  Ring ring(sp, 2, ring_buf.at(0), stream, w.uploader());

  for (int pass = 0; pass < 2; ++pass) {
    if (pass > 0) ring.reset(stream);
    ring.prefetch();
    for (int i = 0; i < static_cast<int>(sp.copies.size()); ++i) {
      auto guard = ring.lease(i);
      require(guard.ptr != nullptr, "ring lease ptr must be non-null");
      if (i == w.stream_index(w.adapter_piece())) {
        const AdapterWeights aw = w.bind_adapters(guard.ptr);
        float first_v = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&first_v, aw.video_w, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        require(std::fabs(first_v - (0.25f - 0.08f)) < 1e-4f, "streamed adapter weight mismatch");
      }
      guard.release();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

void test_tiers_spillover_rebudget_and_lifecycle(const fs::path& bf16_ckpt, cudaStream_t stream) {
  {
    WeightLoadOptions warm{};
    warm.vram_budget_bytes = std::size_t(512) << 20;
    DitWeights w_warm = DitWeights::load(bf16_ckpt, warm, stream);
    w_warm.release_all();
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  const std::size_t vram_before = cuda::device_vram_info(0).free_bytes;
  const std::size_t pin_before = Pinned::total_pinned_bytes();

  {
    WeightLoadOptions opts{};
    opts.vram_budget_bytes = std::size_t(512) << 20;
    DitWeights w = DitWeights::load(bf16_ckpt, opts, stream);
    const PieceSummary s = w.summary();
    require(s.vram_pieces == s.total_pieces && s.tier1_pieces == 0 && s.tier2_pieces == 0,
            "Tier-0 full VRAM residency expected");
    require(w.resident_ptr(w.adapter_piece()) != nullptr, "adapter piece must be VRAM resident");
    const AdapterWeights aw = w.bind_adapters(w.resident_ptr(w.adapter_piece()));
    float v0 = 0.0f;
    CUDA_CHECK(cudaMemcpyAsync(&v0, aw.video_w, sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(std::fabs(v0 - 0.17f) < 1e-4f, "VRAM resident adapter value mismatch");

    const LayerPieces& lp1 = w.layer_pieces(1);
    const MoeHeadWeights mh =
        w.bind_moe_head(1, 0, w.resident_ptr(lp1.moe_w13_piece(0)), w.resident_ptr(lp1.moe_w2_piece(0)));
    require(!mh.expert.w13_is_asym_w4a8 && mh.expert.seppia.w13_format == seppia::weights::QuantFormat::bf16,
            "BF16 MoE binding mismatch");

    const std::uint64_t wh0 = w.weights_hash();
    const std::uint64_t th0 = w.tier_layout_hash();
    require(w.rebudget(std::size_t(0), stream), "rebudget VRAM -> Tier1 must update tier_layout_hash");
    require(w.weights_hash() == wh0, "weights_hash must be invariant across rebudget");
    require(w.tier_layout_hash() != th0, "tier_layout_hash must change on rebudget");
    const PieceSummary s1 = w.summary();
    require(s1.vram_pieces == 0 && s1.tier1_pieces == s1.total_pieces && s1.tier1_slabs >= 1,
            "rebudget(0) should move all pieces into Tier-1 slabs");
    require(w.tier1_pinned_bytes() > 0, "Tier-1 pinned bytes must be positive");
    verify_stream_all_pieces(w, stream);

    require(w.rebudget(std::size_t(512) << 20, stream), "rebudget Tier1 -> VRAM must update tier_layout_hash");
    require(w.tier1_pinned_bytes() == 0, "rebudget back to full VRAM must release all Tier-1 slabs");
    w.release_all();
  }

  {
    perf::state().reset();
    const std::size_t slab_cap = std::size_t(24) << 20;
    const std::size_t pin_cap = std::size_t(25) << 20;
    const admission::Ledger::Budget tight_pin(
        cuda::memory_ledger(), {admission::Ledger::Ceiling{admission::Resource{admission::ResourceKind::pin, 0}, 0, pin_cap}});

    WeightLoadOptions opts{};
    opts.vram_budget_bytes = std::size_t(0);
    opts.host_pin_budget_bytes = std::size_t(512) << 20;
    opts.slab_max_bytes = slab_cap;
    opts.piece_soft_cap_bytes = std::size_t(1) << 20;
    DitWeights w = DitWeights::load(bf16_ckpt, opts, stream);
    const PieceSummary s = w.summary();
    require(w.layer_pieces(1).moe_pieces_per_head == 2, "small piece_soft_cap must split BF16 MoE heads into 2");
    require(s.tier1_partial_pin, "tight pin ledger budget must trigger partial-pin spillover");
    require(s.tier1_slabs >= 1 && s.tier1_pieces > 0 && s.tier2_pieces > 0,
            "partial-pin spillover must keep pinned slabs < k and spill >= k to Tier-2 disk");
    require(w.uploader() != nullptr, "Tier-2 spillover must allocate PinnedUploader");
    require(perf::state().snapshot().note_count("magi2_tier1_partial_pin") == 1u,
            "partial-pin spillover must emit exactly one latched perf note");
    verify_stream_all_pieces(w, stream);
    w.release_all();
  }

  {
    WeightLoadOptions bad{};
    bad.vram_budget_bytes = std::size_t(0);
    bad.slab_max_bytes = std::size_t(4) << 10;
    const std::string err = check::error_of([&] { (void)DitWeights::load(bf16_ckpt, bad, stream); });
    require(!err.empty(), "max_piece_bytes > slab_max_bytes with Tier 1 enabled must fail fast");
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  cuda::memory_ledger().verify();
  require(cuda::memory_ledger().snapshot().healthy, "memory ledger must remain healthy after DitWeights teardown");
  require(Pinned::total_pinned_bytes() == pin_before, "zero leaked pinned bytes after DitWeights teardown");
  const std::size_t vram_after = cuda::device_vram_info(0).free_bytes;
  const std::size_t vram_delta = (vram_before >= vram_after) ? (vram_before - vram_after) : (vram_after - vram_before);
  require(vram_delta == 0, "zero leaked VRAM bytes after DitWeights teardown");
  std::printf("PASS magi2_dit_weights tiers + partial-pin spillover + rebudget + lifecycle\n");
}

void verify_weight_bytes(const DitWeights& weights, const DitWeights& reference, cudaStream_t stream) {
  const auto& pieces = weights.stream_pieces();
  require(weights.piece_count() == reference.piece_count(), "reference piece count mismatch");
  Arena storage;
  storage.resize(2 * pieces.slot_bytes);
  Ring ring(pieces, 2, storage.at(0), stream, weights.uploader());
  ring.prefetch();
  std::size_t file_bytes = 0, converted_bytes = 0;
  for (int piece = 0; piece < weights.piece_count(); ++piece) {
    const int index = weights.stream_index(piece);
    Ring::Guard slot;
    if (index >= 0) slot = ring.lease(index);
    const auto* actual = index >= 0 ? slot.ptr : weights.resident_ptr(piece);
    const auto* expected = reference.resident_ptr(piece);
    require(actual && expected, "missing device weights");
    const auto bytes = weights.piece_bytes(piece);
    require(bytes == reference.piece_bytes(piece), "reference piece size mismatch");
    std::vector<std::byte> actual_bytes(bytes), reference_bytes(bytes);
    CUDA_CHECK(cudaMemcpyAsync(actual_bytes.data(), actual, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(reference_bytes.data(), expected, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (index < 0) {
      require(actual_bytes == reference_bytes, "resident weights differ from reference");
      continue;
    }
    for (const auto& copy : pieces.copies.at(static_cast<std::size_t>(index))) {
      require(copy.offset <= bytes && copy.bytes <= bytes - copy.offset, "piece slice in range");
      require(std::memcmp(actual_bytes.data() + copy.offset, reference_bytes.data() + copy.offset, copy.bytes) == 0,
              "streamed weights differ from reference");
      if (copy.file) file_bytes += copy.bytes;
      else if (weights.piece_tier(piece) == core::ResidencyTier::disk) converted_bytes += copy.bytes;
    }
  }
  require(file_bytes > 0 && converted_bytes > 0, "must stream both mapped and converted tensors");
}

void test_shared_weight_bytes(const fs::path& path, cudaStream_t stream) {
  WeightLoadOptions opts{};
  opts.vram_budget_bytes = std::size_t(512) << 20;
  const DitWeights reference = DitWeights::load(path, opts, stream);
  opts.vram_budget_bytes = 0;
  opts.host_weights = HostWeights::shared;
  const DitWeights shared = DitWeights::load(path, opts, stream);
  require(shared.tier1_pinned_bytes() == 0 && shared.summary().tier1_slabs == 0,
          "shared mode must not allocate private host weight slabs");
  require(shared.stream_pieces().copies.size() == static_cast<std::size_t>(shared.piece_count()), "all pieces streamed");
  verify_weight_bytes(shared, reference, stream);
}

void test_parked_weight_bytes(const fs::path& path, cudaStream_t stream) {
  WeightLoadOptions opts{};
  opts.vram_budget_bytes = std::size_t(512) << 20;
  const DitWeights reference = DitWeights::load(path, opts, stream);
  const auto budget = reference.piece_bytes(0);
  opts.vram_budget_bytes = budget;
  opts.host_pin_budget_bytes = reference.piece_bytes(1);
  DitWeights weights = DitWeights::load(path, opts, stream);
  const auto mixed = weights.summary();
  require(mixed.vram_pieces == 1 && mixed.tier1_pieces == 1 && mixed.tier2_pieces > 0 && !mixed.tier1_partial_pin,
          "fixture needs one resident piece, one pinned piece and a streamed tail");
  const auto layout = weights.tier_layout_hash();
  verify_weight_bytes(weights, reference, stream);
  const auto host_sources = [&weights] {
    std::vector<std::uintptr_t> sources;
    for (const auto& copies : weights.stream_pieces().copies) {
      for (const Copy& copy : copies) {
        if (!copy.file) sources.push_back(reinterpret_cast<std::uintptr_t>(copy.host));
      }
    }
    return sources;
  };
  const auto sources = host_sources();
  weights.release_vram();
  weights.release_vram();
  require(!weights.resident_ptr(0) && weights.vram_mapped_bytes() == 0 && weights.uploader() &&
              !weights.uploader()->ready(), "park must drop GPU resources");
  {
    auto capture = gpu::Stream::create();
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(capture, cudaStreamCaptureModeThreadLocal));
    const auto error = check::error_of([&] { weights.rebudget(budget, capture); });
    CUDA_CHECK(cudaStreamEndCapture(capture, &graph));
    CUDA_CHECK(cudaGraphDestroy(graph));
    require(!error.empty() && !weights.resident_ptr(0), "a graph must not capture a temporary upload buffer");
  }
  auto& ledger = cuda::memory_ledger();
  {
    const admission::Ledger::Budget no_gpu(ledger, {{{admission::ResourceKind::device, 0}, 0, 0}});
    require(!check::error_of([&] { weights.rebudget(budget, stream); }).empty(), "resident allocation must fail");
    require(!weights.resident_ptr(0) && weights.vram_mapped_bytes() == 0 && host_sources() == sources,
            "failed restore must leave the prefix unmapped and the host tail intact");
  }
  (void)cuda::refresh_host_memory();
  require(!weights.rebudget(budget, stream), "restoring the same placement must not change its hash");
  require(weights.tier_layout_hash() == layout && weights.weights_hash() == reference.weights_hash() &&
              host_sources() == sources && weights.uploader() && !weights.uploader()->ready(),
          "restore must retain host sources and leave the uploader lazy");
  const auto pins = ledger.inspect({admission::ResourceKind::pin, 0});
  require(pins && pins->account.charged_bytes == 0, "restore must not re-register the pinned weights");
  verify_weight_bytes(weights, reference, stream);

  require(weights.rebudget(0, stream), "workspace budget reduction must evict the prefix");
  weights.release_vram();
  require(weights.rebudget(budget, stream) && weights.tier_layout_hash() == layout,
          "restore after a budget reduction must replan against the requested budget");
  verify_weight_bytes(weights, reference, stream);
  weights.release_vram();
  {
    const admission::Ledger::Budget no_pin(ledger, {{{admission::ResourceKind::pin, 0}, 0, 0}});
    require(weights.rebudget(budget, stream) && weights.summary().tier1_partial_pin && !weights.tier1_pinned_bytes(),
            "restore must honor a newly tightened host ceiling");
    weights.release_vram();
  }
  require(weights.rebudget(budget, stream) && weights.tier_layout_hash() == layout && !weights.summary().tier1_partial_pin,
          "restore must retry a partial pin after pressure subsides");
  weights.release_all();
  {
    const admission::Ledger::Budget no_gpu(ledger, {{{admission::ResourceKind::device, 0}, 0, 0}});
    require(!check::error_of([&] { weights.rebudget(budget, stream); }).empty(), "full rebuild must respect GPU cap");
    require(!weights.resident_ptr(0) && weights.stream_index(1) < 0 && weights.stream_pieces().copies.empty(),
            "failed rebuild must not publish any weight pointers");
  }
  weights.release_vram();
  require(weights.rebudget(budget, stream), "full release must force a rebuild");
  const auto rebuilt_pins = ledger.inspect({admission::ResourceKind::pin, 0});
  require(rebuilt_pins && rebuilt_pins->account.charged_bytes > 0, "full rebuild must re-register the pinned weights");
  verify_weight_bytes(weights, reference, stream);
}

void test_allquant_bindings(const fs::path& w4a8_ckpt, const fs::path& exl3_ckpt, cudaStream_t stream) {
  {
    WeightLoadOptions opts{};
    opts.vram_budget_bytes = std::size_t(512) << 20;
    DitWeights w = DitWeights::load(w4a8_ckpt, opts, stream);
    require(w.quant_summary().dense_format == WeightFormat::asym_w4a8_int8, "asym_w4a8 dense summary");
    require(w.quant_summary().moe_w13_format == WeightFormat::asym_w4a8_int8, "asym_w4a8 MoE summary");
    require(w.quant_summary().convrot_groupsize == 256, "asym_w4a8 convrot_groupsize=256");

    const LayerPieces& lp0 = w.layer_pieces(0);
    const LayerAttnWeights attn0 = w.bind_layer_attn(0, w.resident_ptr(lp0.attn_piece));
    require(attn0.linear_qkv.is_asym_w4a8 && attn0.linear_qkv.convrot_groupsize == 256 &&
                attn0.linear_qkv.asym.group_size == 16 && attn0.linear_qkv.asym.codebook != nullptr,
            "asym_w4a8 dense binding mismatch");

    const LayerPieces& lp1 = w.layer_pieces(1);
    const MoeHeadWeights mh =
        w.bind_moe_head(1, 1, w.resident_ptr(lp1.moe_w13_piece(1)), w.resident_ptr(lp1.moe_w2_piece(1)));
    require(mh.expert.w13_is_asym_w4a8 && mh.expert.w2_is_asym_w4a8 && mh.w13_convrot_groupsize == 256 &&
                mh.expert.asym.w13_codebook != nullptr && mh.expert.asym.w2_codebook != nullptr &&
                !mh.expert.asym.codebook_per_expert &&
                mh.expert.asym.gate_up == seppia::weights::GateUpLayout::split,
            "asym_w4a8 MoE head binding mismatch");
    w.release_all();
  }

  {
    WeightLoadOptions opts{};
    opts.vram_budget_bytes = std::size_t(512) << 20;
    DitWeights w = DitWeights::load(exl3_ckpt, opts, stream);
    require(w.quant_summary().moe_w13_format == WeightFormat::exl3, "EXL3 MoE summary");
    const LayerPieces& lp1 = w.layer_pieces(1);
    const MoeHeadWeights mh =
        w.bind_moe_head(1, 0, w.resident_ptr(lp1.moe_w13_piece(0)), w.resident_ptr(lp1.moe_w2_piece(0)));
    require(!mh.expert.w13_is_asym_w4a8 && mh.expert.seppia.w13_format == seppia::weights::QuantFormat::exl3 &&
                mh.expert.seppia.w2_format == seppia::weights::QuantFormat::exl3 &&
                mh.expert.seppia.exl3_w13_bits == 3 && mh.expert.seppia.exl3_w2_bits == 4 &&
                mh.expert.seppia.w13_svh != nullptr && mh.expert.seppia.w2_svh != nullptr,
            "EXL3 MoE independent (3b, 4b) binding mismatch");
    w.release_all();
  }
  std::printf("PASS magi2_dit_weights asym_w4a8 + EXL3 bindings\n");
}

void test_real_w4a8_shards_metadata() {
  const fs::path shard4("/mnt/stash4t/models/magi2/w4a8-convrot/model-00004-of-00041.safetensors");
  std::error_code ec;
  if (!fs::is_regular_file(shard4, ec)) {
    std::printf("SKIP real w4a8-convrot shard4 check (file not present)\n");
    return;
  }
  const Safetensors st(shard4);
  const auto cq_up = quant::parse_comfy_quant(st, "block.layers.2.mlp.moe_mlp.W_gate_up");
  const auto cq_dn = quant::parse_comfy_quant(st, "block.layers.2.mlp.moe_mlp.W_down");
  require(cq_up.has_value() && cq_up->format == "asym_w4a8_int8" && cq_up->convrot_groupsize == 256 &&
              cq_up->group_size == 16,
          "real shard4 W_gate_up comfy_quant mismatch");
  require(cq_dn.has_value() && cq_dn->format == "asym_w4a8_int8" && cq_dn->convrot_groupsize == 256 &&
              cq_dn->group_size == 16,
          "real shard4 W_down comfy_quant mismatch");
  const TensorView& wup = st.at("block.layers.2.mlp.moe_mlp.W_gate_up.weight");
  const TensorView& wdn = st.at("block.layers.2.mlp.moe_mlp.W_down.weight");
  const TensorView& rw = st.at("block.layers.2.mlp.moe_mlp.router.weight");
  const TensorView& rb = st.at("block.layers.2.mlp.moe_mlp.router.expert_bias");
  require(wup.dtype == Dtype::i8 && wup.shape == std::vector<std::int64_t>({4096, 4096, 256}),
          "real shard4 W_gate_up.weight shape mismatch");
  require(wdn.dtype == Dtype::i8 && wdn.shape == std::vector<std::int64_t>({4096, 512, 1024}),
          "real shard4 W_down.weight shape mismatch");
  require(rw.dtype == Dtype::f32 && rw.shape == std::vector<std::int64_t>({4096, 512}),
          "real shard4 router.weight shape mismatch");
  require(rb.dtype == Dtype::f32 && rb.shape == std::vector<std::int64_t>({4096}),
          "real shard4 router.expert_bias shape mismatch");
  std::printf("PASS real w4a8-convrot shard4 schema verification\n");
}

void test_quantize_roundtrip_and_hessian(const fs::path& bf16_ckpt, const Config& cfg, const fs::path& scratch,
                                         cudaStream_t stream) {
  {
    QuantizeOptions exl3_opts{};
    exl3_opts.profile = QuantProfile::ud_exl3_2_5;
    const std::string err =
        check::error_of([&] { (void)quantize_checkpoint(bf16_ckpt, scratch / "bad_exl3", exl3_opts, stream); });
    require(!err.empty(), "native quantize_checkpoint must reject UD-EXL3 profiles fail-fast");
  }

  {
    const fs::path out_i8 = scratch / "quant_int8_convrot";
    QuantizeOptions opts{};
    opts.profile = QuantProfile::int8_convrot;
    opts.max_shard_bytes = std::size_t(4) << 20;
    const QuantizeReport rep = quantize_checkpoint(bf16_ckpt, out_i8, opts, stream);
    require(rep.shard_count >= 1 && rep.int8_convrot_tensors > 0 && rep.bf16_passthrough_tensors > 0 &&
                rep.nvfp4_tensors == 0,
            "INT8-ConvRot quantize report mismatch");
    require(fs::is_regular_file(rep.index_path), "index.json must be written last");
    validate_index_shards(rep.index_path);

    const Safetensors qst(rep.index_path);
    QuantSummary qs{};
    const Config qcfg = Config::load(qst, &qs);
    require(qcfg.num_layers == cfg.num_layers && qs.dense_format == WeightFormat::int8_convrot &&
                qs.moe_w13_format == WeightFormat::int8_convrot && qs.convrot_groupsize == 256,
            "INT8-ConvRot roundtrip Config::load mismatch");
    require(qst.at("block.layers.1.mlp.moe_mlp.router.weight").dtype == Dtype::f32,
            "router.weight must stay >= BF16");
    require(qst.at("block.layers.0.attention.sinks").dtype == Dtype::f32, "attention.sinks must stay >= BF16");
    require(qst.at("block.layers.0.mhc_attn.proj.weight").dtype == Dtype::f32, "mhc_attn.proj must stay >= BF16");

    WeightLoadOptions lo{};
    lo.vram_budget_bytes = std::size_t(512) << 20;
    DitWeights qw = DitWeights::load(rep.index_path, lo, stream);
    const LayerPieces& lp0 = qw.layer_pieces(0);
    const LayerAttnWeights a0 = qw.bind_layer_attn(0, qw.resident_ptr(lp0.attn_piece));
    require(!a0.linear_qkv.is_asym_w4a8 && a0.linear_qkv.dense.format == seppia::weights::QuantFormat::int8 &&
                a0.linear_qkv.convrot_groupsize == 256,
            "INT8-ConvRot DitWeights binding mismatch");
    qw.release_all();
  }

  {
    const fs::path out_nv = scratch / "quant_dynamic_nvfp4";
    QuantizeOptions opts{};
    opts.profile = QuantProfile::dynamic_nvfp4;
    opts.max_shard_bytes = std::size_t(4) << 20;
    const QuantizeReport rep = quantize_checkpoint(bf16_ckpt, out_nv, opts, stream);
    require(rep.shard_count >= 1 && rep.int8_convrot_tensors > 0 && rep.nvfp4_tensors == 4 &&
                rep.bf16_passthrough_tensors > 0,
            "Dynamic-NVFP4 quantize report mismatch");
    validate_index_shards(rep.index_path);

    const Safetensors qst(rep.index_path);
    QuantSummary qs{};
    (void)Config::load(qst, &qs);
    require(qs.dense_format == WeightFormat::int8_convrot && qs.moe_w13_format == WeightFormat::nvfp4 &&
                qs.moe_w2_format == WeightFormat::nvfp4,
            "Dynamic-NVFP4 roundtrip Config::load mismatch");
    require(qst.at("block.layers.2.mlp.moe_mlp.router.weight").dtype == Dtype::f32,
            "Dynamic-NVFP4 router must stay >= BF16");

    WeightLoadOptions lo{};
    lo.vram_budget_bytes = std::size_t(512) << 20;
    DitWeights qw = DitWeights::load(rep.index_path, lo, stream);
    const LayerPieces& lp1 = qw.layer_pieces(1);
    const MoeHeadWeights mh =
        qw.bind_moe_head(1, 0, qw.resident_ptr(lp1.moe_w13_piece(0)), qw.resident_ptr(lp1.moe_w2_piece(0)));
    require(!mh.expert.w13_is_asym_w4a8 && mh.expert.seppia.w13_format == seppia::weights::QuantFormat::nvfp4 &&
                mh.expert.seppia.w2_format == seppia::weights::QuantFormat::nvfp4 &&
                mh.expert.seppia.w13_factor != nullptr && mh.expert.seppia.w2_factor != nullptr,
            "Dynamic-NVFP4 MoE DitWeights binding mismatch");
    qw.release_all();
  }

  {
    MoeHessianCapture cap(cfg, 0);
    require(cap.estimated_bytes() <= k_max_hessian_bytes, "Hessian cap exceeded");
    const int rows = 32;
    const int d_head = cfg.moe_d_head();
    std::vector<std::uint16_t> h_x(std::size_t(rows) * std::size_t(d_head));
    for (std::size_t i = 0; i < h_x.size(); ++i) {
      h_x[i] = bf16::from_f32(std::sin(static_cast<float>(i) * 0.13f));
    }
    Arena dev_x;
    dev_x.resize(h_x.size() * sizeof(std::uint16_t));
    CUDA_CHECK(cudaMemcpyAsync(dev_x.at(0), h_x.data(), h_x.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
    cap.record_head(1, 0, false, reinterpret_cast<const __nv_bfloat16*>(dev_x.at(0)), rows, stream);
    require(cap.head_tokens(1, 0, false) == static_cast<std::uint64_t>(rows), "head_tokens mismatch");

    std::vector<float> sq(static_cast<std::size_t>(d_head), 4.0f);
    cap.record_expert_rms(1, 0, 2, false, sq, 4);
    const std::vector<float> rms = cap.expert_rms(1, 0, 2, false);
    require(rms.size() == std::size_t(d_head) && std::fabs(rms[0] - 1.0f) < 1e-5f, "expert RMS mismatch");

    const std::vector<double> chol_live = cap.solve_cholesky_f64(1, 0, false);
    require(chol_live.size() == std::size_t(d_head) * std::size_t(d_head), "live Cholesky shape mismatch");
    const std::vector<double> chol_dead = cap.solve_cholesky_f64(2, 1, true);
    require(chol_dead.size() == std::size_t(cfg.expert_intermediate) * std::size_t(cfg.expert_intermediate),
            "dead-expert Cholesky must stay positive definite");

    const fs::path h_path = scratch / "hessian.safetensors";
    cap.save_atomic(h_path);
    const Safetensors hst(h_path);
    require(hst.has("block.layers.1.head.0.gram_up") && hst.has("block.layers.2.head.1.gram_down"),
            "saved Hessian safetensors missing expected tensors");
  }
  std::printf("PASS magi2 native quantize (INT8-ConvRot + Dynamic-NVFP4) + bounded Hessian capture\n");
}

}  // namespace

int main() {
  return check::run("magi2_dit_weights_and_quantize_test", [] {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
      std::printf("SKIP magi2_dit_weights_and_quantize_test: no CUDA device\n");
      std::exit(77);
    }
    CUDA_CHECK(cudaSetDevice(0));
    gpu::Stream stream;
    const check::ScratchDir tmp("magi2_dit_weights_quant");
    const Config cfg = make_mini_config();

    const fs::path bf16_ckpt = build_mini_checkpoint(tmp.dir / "ckpt_bf16", cfg, SynthKind::bf16);
    const fs::path w4a8_ckpt = build_mini_checkpoint(tmp.dir / "ckpt_w4a8", cfg, SynthKind::asym_w4a8);
    const fs::path exl3_ckpt = build_mini_checkpoint(tmp.dir / "ckpt_exl3", cfg, SynthKind::exl3_moe);

    test_tiers_spillover_rebudget_and_lifecycle(bf16_ckpt, stream);
    test_shared_weight_bytes(w4a8_ckpt, stream);
    test_parked_weight_bytes(w4a8_ckpt, stream);
    test_allquant_bindings(w4a8_ckpt, exl3_ckpt, stream);
    test_real_w4a8_shards_metadata();
    test_quantize_roundtrip_and_hessian(bf16_ckpt, cfg, tmp.dir, stream);
  });
}
