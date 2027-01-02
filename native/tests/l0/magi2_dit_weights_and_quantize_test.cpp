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
#include "gpu/profile.h"
#include "gpu/seppia.h"
#include "kernels/linear/asym_w4a8.h"
#include "kernels/linear/convrot.h"
#include "kernels/linear/ext.h"
#include "kernels/moe/moe.h"
#include "models/common/quant_meta.h"
#include "models/magi2/config.h"
#include "models/magi2/dit.h"
#include "models/magi2/dit_weights.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/quantize.h"
#include "models/magi2/schedule.h"

#include <seppia_shim/dense.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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

  void add_exl3_moe(const std::string& stem, int experts, int rows, int cols, int bits, bool add_mcg = true,
                    std::uint32_t mcg_val = seppia::weights::k_exl3_mcg_mult, bool add_mul1 = false) {
    const int kt = cols / 16;
    const int nt = rows / 16;
    const int packed = 16 * bits;
    std::uint64_t rng = 0x9E3779B97F4A7C15ull ^ static_cast<std::uint64_t>(rows * 131 + cols * 17 + bits);
    for (unsigned char ch : stem) rng = (rng ^ ch) * 1099511628211ull;
    auto next_u32 = [&]() noexcept -> std::uint32_t {
      rng += 0x9E3779B97F4A7C15ull;
      std::uint64_t z = rng;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      return static_cast<std::uint32_t>(z ^ (z >> 31));
    };

    const std::size_t tr_words = std::size_t(experts) * kt * nt * packed / 2u;
    std::vector<std::byte> tr(tr_words * sizeof(std::uint32_t));
    auto* tr_u32 = reinterpret_cast<std::uint32_t*>(tr.data());
    for (std::size_t i = 0; i < tr_words; ++i) tr_u32[i] = next_u32();

    std::vector<std::byte> suh(std::size_t(experts) * cols * sizeof(std::uint16_t));
    auto* suh_h = reinterpret_cast<__half*>(suh.data());
    for (std::size_t i = 0; i < std::size_t(experts) * cols; ++i) {
      suh_h[i] = __float2half_rn((next_u32() & 1u) ? 1.0f : -1.0f);
    }

    const float base_sc = 0.4f / std::sqrt(static_cast<float>(cols));
    std::vector<std::byte> svh(std::size_t(experts) * rows * sizeof(std::uint16_t));
    auto* svh_h = reinterpret_cast<__half*>(svh.data());
    for (std::size_t i = 0; i < std::size_t(experts) * rows; ++i) {
      const float frac = 0.5f + 0.5f * static_cast<float>(next_u32() & 0xFFFFu) / 65535.0f;
      svh_h[i] = __float2half_rn(base_sc * frac);
    }

    add_raw(stem + ".trellis", Dtype::i16, {experts, kt, nt, packed}, std::move(tr));
    add_raw(stem + ".suh", Dtype::f16, {experts, cols}, std::move(suh));
    add_raw(stem + ".svh", Dtype::f16, {experts, rows}, std::move(svh));
    if (add_mcg) {
      std::vector<std::byte> mcg_b(sizeof(std::int32_t));
      const std::int32_t signed_val = static_cast<std::int32_t>(mcg_val);
      std::memcpy(mcg_b.data(), &signed_val, sizeof(signed_val));
      add_raw(stem + ".mcg", Dtype::i32, {}, std::move(mcg_b));
    }
    if (add_mul1) {
      std::vector<std::byte> mul1_b(sizeof(std::int32_t), std::byte{1});
      add_raw(stem + ".mul1", Dtype::i32, {}, std::move(mul1_b));
    }
  }

  void add_comfy_nvfp4(const std::string& stem, int experts, int rows, int cols) {
    const bool is_3d = experts > 0;
    const std::size_t e = is_3d ? static_cast<std::size_t>(experts) : 1u;
    std::vector<std::byte> w(e * std::size_t(rows) * std::size_t(cols / 2));
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = static_cast<std::byte>((i * 37u + 11u) & 0xFFu);
    std::vector<std::byte> sc(e * std::size_t(rows) * std::size_t(cols / 16));
    for (std::size_t i = 0; i < sc.size(); ++i) sc[i] = static_cast<std::byte>(0x20u + (i % 40u));
    if (is_3d) {
      std::vector<std::byte> sc2(e * sizeof(float));
      auto* f = reinterpret_cast<float*>(sc2.data());
      for (std::size_t i = 0; i < e; ++i) f[i] = 0.002f + 0.0001f * float(i);
      add_raw(stem + ".weight", Dtype::u8, {experts, rows, cols / 2}, std::move(w));
      add_raw(stem + ".weight_scale", Dtype::f8_e4m3, {experts, rows, cols / 16}, std::move(sc));
      add_raw(stem + ".weight_scale_2", Dtype::f32, {experts}, std::move(sc2));
      add_str_u8(stem + ".comfy_quant", R"({"format":"nvfp4","num_experts":)" + std::to_string(experts) + "}");
    } else {
      std::vector<std::byte> sc2(sizeof(float));
      const float g = 0.005f;
      std::memcpy(sc2.data(), &g, sizeof(float));
      add_raw(stem + ".weight", Dtype::u8, {rows, cols / 2}, std::move(w));
      add_raw(stem + ".weight_scale", Dtype::f8_e4m3, {rows, cols / 16}, std::move(sc));
      add_raw(stem + ".weight_scale_2", Dtype::f32, {}, std::move(sc2));
      add_str_u8(stem + ".comfy_quant", R"({"format":"nvfp4"})");
    }
  }

  void add_rba_nvfp4_moe(const std::string& stem, int total_experts, int parts, int rows, int cols) {
    const int ep = total_experts / parts;
    const int scale_cols = cols / 16;
    for (int p = 0; p < parts; ++p) {
      std::vector<std::byte> qw(std::size_t(ep) * std::size_t(rows) * std::size_t(cols / 2));
      for (std::size_t i = 0; i < qw.size(); ++i) qw[i] = static_cast<std::byte>((i * 29u + p * 7u + 3u) & 0xFFu);
      std::vector<std::byte> sc(std::size_t(ep) * std::size_t(rows) * std::size_t(scale_cols));
      for (std::size_t i = 0; i < sc.size(); ++i) sc[i] = static_cast<std::byte>(0x24u + ((i + p * 13u) % 36u));
      const std::string pp = stem + ".part_" + std::to_string(p);
      add_raw(pp + ".qweight", Dtype::u8, {ep, rows, cols / 2}, std::move(qw));
      add_raw(pp + ".scales_swizzled", Dtype::u8, {ep, std::int64_t(rows) * scale_cols}, std::move(sc));
    }
  }

  void add_convrot_w4a4(const std::string& stem, int experts, int rows, int cols) {
    const bool is_3d = experts > 0;
    const std::size_t e = is_3d ? static_cast<std::size_t>(experts) : 1u;
    std::vector<std::byte> w(e * std::size_t(rows) * std::size_t(cols / 2));
    for (std::size_t i = 0; i < w.size(); ++i) {
      const int lo = static_cast<int>((i * 5u + 1u) % 15u) - 7;
      const int hi = static_cast<int>((i * 7u + 3u) % 15u) - 7;
      w[i] = static_cast<std::byte>((static_cast<std::uint8_t>(lo) & 0x0Fu) |
                                    ((static_cast<std::uint8_t>(hi) & 0x0Fu) << 4));
    }
    std::vector<std::byte> sc(e * std::size_t(rows) * sizeof(float));
    auto* sf = reinterpret_cast<float*>(sc.data());
    for (std::size_t i = 0; i < e * std::size_t(rows); ++i) sf[i] = 0.03f + 0.002f * float(i % 13u);
    if (is_3d) {
      add_raw(stem + ".weight", Dtype::i8, {experts, rows, cols / 2}, std::move(w));
      add_raw(stem + ".weight_scale", Dtype::f32, {experts, rows}, std::move(sc));
      add_str_u8(stem + ".comfy_quant",
                 R"({"format":"convrot_w4a4","convrot":true,"convrot_groupsize":256,"quant_group_size":64,"num_experts":)" +
                     std::to_string(experts) + "}");
    } else {
      add_raw(stem + ".weight", Dtype::i8, {rows, cols / 2}, std::move(w));
      add_raw(stem + ".weight_scale", Dtype::f32, {rows}, std::move(sc));
      add_str_u8(stem + ".comfy_quant",
                 R"({"format":"convrot_w4a4","convrot":true,"convrot_groupsize":256,"quant_group_size":64})");
    }
  }

  void add_int8_convrot(const std::string& stem, int rows, int cols) {
    std::vector<std::byte> w(std::size_t(rows) * std::size_t(cols));
    for (std::size_t i = 0; i < w.size(); ++i) {
      w[i] = static_cast<std::byte>(static_cast<std::int8_t>(static_cast<int>(i % 25u) - 12));
    }
    std::vector<std::byte> sc(std::size_t(rows) * sizeof(float));
    auto* sf = reinterpret_cast<float*>(sc.data());
    for (int r = 0; r < rows; ++r) sf[r] = 0.015f + 0.001f * static_cast<float>(r % 7);
    add_raw(stem + ".weight", Dtype::i8, {rows, cols}, std::move(w));
    add_raw(stem + ".weight_scale", Dtype::f32, {rows}, std::move(sc));
    add_str_u8(stem + ".comfy_quant", R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})");
  }

  void add_w3a8(const std::string& stem, int rows, int cols) {
    const std::size_t packed_cols = linear::asym_w4a8::packed_row_bytes(cols, 3);
    std::vector<std::byte> w(std::size_t(rows) * packed_cols, std::byte{0x24});
    std::vector<std::byte> srel(std::size_t(rows) * std::size_t(cols / 16), std::byte{0x38});
    std::vector<std::byte> sch(std::size_t(rows) * sizeof(float));
    auto* sf = reinterpret_cast<float*>(sch.data());
    std::fill(sf, sf + std::size_t(rows), 0.02f);
    std::vector<std::byte> cb(8u * sizeof(float));
    auto* cf = reinterpret_cast<float*>(cb.data());
    for (int i = 0; i < 8; ++i) cf[i] = static_cast<float>(i - 4) * 12.0f;
    add_raw(stem + ".weight", Dtype::i8, {rows, static_cast<std::int64_t>(packed_cols)}, std::move(w));
    add_raw(stem + ".weight_s_rel", Dtype::f8_e4m3, {rows, cols / 16}, std::move(srel));
    add_raw(stem + ".weight_s_channel", Dtype::f32, {rows}, std::move(sch));
    add_raw(stem + ".weight_codebook", Dtype::f32, {8}, std::move(cb));
    add_str_u8(stem + ".comfy_quant", R"({"format":"w3a8_int8","convrot":true,"convrot_groupsize":256,"group_size":16})");
  }

  void add_fp8(const std::string& stem, int rows, int cols) {
    std::vector<std::byte> w(std::size_t(rows) * std::size_t(cols), std::byte{0x38});
    std::vector<std::byte> sc(std::size_t(rows) * sizeof(float));
    auto* sf = reinterpret_cast<float*>(sc.data());
    std::fill(sf, sf + std::size_t(rows), 0.05f);
    add_raw(stem + ".weight", Dtype::f8_e4m3, {rows, cols}, std::move(w));
    add_raw(stem + ".weight_scale", Dtype::f32, {rows}, std::move(sc));
  }

  void add_exl3_dense(const std::string& stem, int rows, int cols, int bits) {
    const int kt = cols / 16;
    const int nt = rows / 16;
    const int packed = 16 * bits;
    const std::size_t tr_words = std::size_t(kt) * nt * packed / 2u;
    std::vector<std::byte> tr(tr_words * sizeof(std::uint32_t), std::byte{0x5A});
    std::vector<std::byte> suh(std::size_t(cols) * sizeof(std::uint16_t));
    auto* suh_h = reinterpret_cast<__half*>(suh.data());
    for (int i = 0; i < cols; ++i) suh_h[i] = __float2half_rn((i & 1) ? 1.0f : -1.0f);
    std::vector<std::byte> svh(std::size_t(rows) * sizeof(std::uint16_t));
    auto* svh_h = reinterpret_cast<__half*>(svh.data());
    for (int i = 0; i < rows; ++i) svh_h[i] = __float2half_rn(0.05f);
    add_raw(stem + ".trellis", Dtype::i16, {kt, nt, packed}, std::move(tr));
    add_raw(stem + ".suh", Dtype::f16, {cols}, std::move(suh));
    add_raw(stem + ".svh", Dtype::f16, {rows}, std::move(svh));
    std::vector<std::byte> mcg_b(sizeof(std::int32_t));
    const std::int32_t mcg_val = static_cast<std::int32_t>(seppia::weights::k_exl3_mcg_mult);
    std::memcpy(mcg_b.data(), &mcg_val, sizeof(mcg_val));
    add_raw(stem + ".mcg", Dtype::i32, {}, std::move(mcg_b));
  }

  void write(const fs::path& dir, const Config& c,
             std::span<const std::pair<std::string, std::string>> meta = {}) {
    fs::create_directories(dir);
    write_mini_config_json(dir / "config.json", c);
    write_safetensors(dir / "model.safetensors", views, meta);
  }
};

enum class SynthKind : std::uint8_t {
  bf16,
  int8_convrot,
  asym_w4a8,
  w3a8_dense,
  exl3_moe,
  exl3_dense,
  comfy_nvfp4,
  native_nvfp4,
  rba_nvfp4,
  convrot_w4a4,
  fp8_dense,
};

struct Exl3TestCfg {
  int w13_bits = 3;
  int w2_bits = 4;
  bool add_mcg = true;
  std::uint32_t mcg_val = seppia::weights::k_exl3_mcg_mult;
  bool add_mul1 = false;
  std::string meta_codebook = "mcg";
};

fs::path build_mini_checkpoint(const fs::path& dir, const Config& c, SynthKind kind, int rba_parts = 1,
                               const Exl3TestCfg& exl3 = {}) {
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
    b.add_f32(p + "attention.q_norm.weight", {ma * c.head_dim}, 1.0f);
    b.add_f32(p + "attention.k_norm.weight", {ma * c.head_dim}, 1.0f);
    b.add_f32(p + "attention.sinks", {c.q_heads}, -0.5f);
    b.add_f32(p + "mhc_attn.proj.weight", {ma * 24, mhc}, 0.02f);
    b.add_f32(p + "mhc_attn.bias", {24}, 0.0f);
    b.add_f32(p + "mhc_mlp.proj.weight", {ma * 24, mhc}, 0.02f);
    b.add_f32(p + "mhc_mlp.bias", {24}, 0.0f);
    b.add_f32(p + "mlp.pre_norm.weight", {3 * c.hidden}, 1.0f);

    auto add_dense = [&](const std::string& stem, int rows, int cols, float seed) {
      if (kind == SynthKind::int8_convrot) {
        b.add_int8_convrot(stem, rows, cols);
      } else if (kind == SynthKind::asym_w4a8) {
        b.add_asym_w4a8(stem, 0, rows, cols);
      } else if (kind == SynthKind::w3a8_dense) {
        b.add_w3a8(stem, rows, cols);
      } else if (kind == SynthKind::comfy_nvfp4 || kind == SynthKind::native_nvfp4) {
        b.add_comfy_nvfp4(stem, 0, rows, cols);
      } else if (kind == SynthKind::convrot_w4a4) {
        b.add_convrot_w4a4(stem, 0, rows, cols);
      } else if (kind == SynthKind::fp8_dense) {
        b.add_fp8(stem, rows, cols);
      } else if (kind == SynthKind::exl3_dense) {
        b.add_exl3_dense(stem, rows, cols, 4);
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
        b.add_exl3_moe(p + "mlp.moe_mlp.W_gate_up", c.moe_total_experts(), 2 * c.expert_intermediate, c.moe_d_head(),
                       exl3.w13_bits, exl3.add_mcg, exl3.mcg_val, exl3.add_mul1);
        b.add_exl3_moe(p + "mlp.moe_mlp.W_down", c.moe_total_experts(), c.moe_d_head(), c.expert_intermediate,
                       exl3.w2_bits, exl3.add_mcg, exl3.mcg_val, exl3.add_mul1);
      } else if (kind == SynthKind::comfy_nvfp4 || kind == SynthKind::native_nvfp4) {
        b.add_comfy_nvfp4(p + "mlp.moe_mlp.W_gate_up", c.moe_total_experts(), 2 * c.expert_intermediate, c.moe_d_head());
        b.add_comfy_nvfp4(p + "mlp.moe_mlp.W_down", c.moe_total_experts(), c.moe_d_head(), c.expert_intermediate);
      } else if (kind == SynthKind::rba_nvfp4) {
        b.add_rba_nvfp4_moe(p + "mlp.moe_mlp.W_gate_up", c.moe_total_experts(), rba_parts, 2 * c.expert_intermediate,
                            c.moe_d_head());
        b.add_rba_nvfp4_moe(p + "mlp.moe_mlp.W_down", c.moe_total_experts(), rba_parts, c.moe_d_head(),
                            c.expert_intermediate);
      } else if (kind == SynthKind::convrot_w4a4) {
        b.add_convrot_w4a4(p + "mlp.moe_mlp.W_gate_up", c.moe_total_experts(), 2 * c.expert_intermediate,
                           c.moe_d_head());
        b.add_convrot_w4a4(p + "mlp.moe_mlp.W_down", c.moe_total_experts(), c.moe_d_head(), c.expert_intermediate);
      } else {
        b.add_bf16(p + "mlp.moe_mlp.W_gate_up", {c.moe_total_experts(), 2 * c.expert_intermediate, c.moe_d_head()}, 11.0f);
        b.add_bf16(p + "mlp.moe_mlp.W_down", {c.moe_total_experts(), c.moe_d_head(), c.expert_intermediate}, 12.0f);
      }
    }
  }

  if (kind == SynthKind::rba_nvfp4) {
    const std::array<std::pair<std::string, std::string>, 2> meta = {
        {{"format", "rba_sm120_nvfp4_v1"}, {"gain", "1024.0"}}};
    b.write(dir, c, meta);
  } else if (kind == SynthKind::native_nvfp4) {
    const std::array<std::pair<std::string, std::string>, 1> meta = {{{"tela_nvfp4_layout", "row_major"}}};
    b.write(dir, c, meta);
  } else if (kind == SynthKind::exl3_moe || kind == SynthKind::exl3_dense) {
    if (!exl3.meta_codebook.empty()) {
      const std::array<std::pair<std::string, std::string>, 1> meta = {{{"tela_exl3_codebook", exl3.meta_codebook}}};
      b.write(dir, c, meta);
    } else {
      b.write(dir, c);
    }
  } else {
    b.write(dir, c);
  }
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
    warm.budget.vram_cap_bytes = 0u;
    DitWeights w_warm = DitWeights::load(bf16_ckpt, warm, stream);
    w_warm.release_all();
    CUDA_CHECK(cudaDeviceSynchronize());
  }

  const std::size_t vram_before = cuda::device_vram_info(0).free_bytes;
  const std::size_t pin_before = Pinned::total_pinned_bytes();

  {
    WeightLoadOptions opts{};
    opts.budget.vram_cap_bytes = 0u;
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
    WeightBudgetConfig b_stream = opts.budget;
    b_stream.allow_resident_weights = false;
    require(w.rebudget(0u, b_stream, stream), "rebudget VRAM -> Tier1 must update tier_layout_hash");
    require(w.weights_hash() == wh0, "weights_hash must be invariant across rebudget");
    require(w.tier_layout_hash() != th0, "tier_layout_hash must change on rebudget");
    const PieceSummary s1 = w.summary();
    require(s1.vram_pieces == 0 && s1.tier1_pieces == s1.total_pieces && s1.tier1_slabs >= 1,
            "rebudget(0) should move all pieces into Tier-1 slabs");
    require(w.tier1_pinned_bytes() > 0, "Tier-1 pinned bytes must be positive");
    verify_stream_all_pieces(w, stream);

    require(w.rebudget(std::size_t(512) << 20, opts.budget, stream),
            "rebudget Tier1 -> VRAM must update tier_layout_hash");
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
    opts.budget.allow_resident_weights = false;
    opts.budget.host_pin_budget_bytes = std::size_t(512) << 20;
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
    bad.budget.allow_resident_weights = false;
    bad.slab_max_bytes = std::size_t(4) << 10;
    bad.budget.enable_tier1 = true;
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

void test_allquant_bindings(const fs::path& w4a8_ckpt, const fs::path& exl3_ckpt, cudaStream_t stream) {
  {
    WeightLoadOptions opts{};
    opts.budget.vram_cap_bytes = 0u;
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
    opts.budget.vram_cap_bytes = 0u;
    DitWeights w = DitWeights::load(exl3_ckpt, opts, stream);
    require(w.quant_summary().moe_w13_format == WeightFormat::exl3, "EXL3 MoE summary");
    const LayerPieces& lp1 = w.layer_pieces(1);
    const MoeHeadWeights mh =
        w.bind_moe_head(1, 0, w.resident_ptr(lp1.moe_w13_piece(0)), w.resident_ptr(lp1.moe_w2_piece(0)));
    require(!mh.expert.w13_is_asym_w4a8 && mh.expert.seppia.w13_format == seppia::weights::QuantFormat::exl3 &&
                mh.expert.seppia.w2_format == seppia::weights::QuantFormat::exl3 &&
                mh.expert.seppia.exl3_w13_bits == 3 && mh.expert.seppia.exl3_w2_bits == 4 &&
                mh.expert.seppia.exl3_codebook == static_cast<std::uint8_t>(seppia::weights::Exl3Codebook::mcg) &&
                (mh.expert.seppia.exl3_flags & seppia::weights::k_exl3_flag_moe_strips) != 0u &&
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

double verify_int8_convrot_gemm_cosine(const Safetensors& orig_st, const std::string& orig_tensor_name,
                                       std::size_t orig_row_offset, const linear::ext::Weight& qw,
                                       const seppia::gpu::Facts& facts, cudaStream_t stream, const char* label) {
  require(!qw.is_asym_w4a8 && qw.dense.format == seppia::weights::QuantFormat::int8 && qw.convrot_groupsize == 256,
          std::string(label) + ": expected INT8-ConvRot-256 dense weight");
  const int n = qw.dense.rows;
  const int k = qw.dense.cols;
  constexpr int m = 16;

  const TensorView& tv = orig_st.at(orig_tensor_name);
  require(tv.dtype == Dtype::bf16, std::string(label) + ": expected BF16 original tensor");
  const std::size_t off_elems = orig_row_offset * static_cast<std::size_t>(k);
  const auto* w_orig_u16 = reinterpret_cast<const std::uint16_t*>(tv.data) + off_elems;

  std::vector<std::uint16_t> h_x_u16(static_cast<std::size_t>(m) * static_cast<std::size_t>(k));
  std::vector<double> h_x_f64(h_x_u16.size());
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < k; ++c) {
      const float v = std::sin(static_cast<float>(r * 13 + c) * 0.17f) +
                      0.5f * std::cos(static_cast<float>(r * 7 - c * 3) * 0.09f);
      const std::uint16_t b = bf16::from_f32(v);
      h_x_u16[static_cast<std::size_t>(r) * k + c] = b;
      h_x_f64[static_cast<std::size_t>(r) * k + c] = static_cast<double>(bf16::to_f32(b));
    }
  }

  std::vector<double> y_ref(static_cast<std::size_t>(m) * static_cast<std::size_t>(n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int o = 0; o < n; ++o) {
      double acc = 0.0;
      for (int c = 0; c < k; ++c) {
        acc += h_x_f64[static_cast<std::size_t>(r) * k + c] *
               static_cast<double>(bf16::to_f32(w_orig_u16[static_cast<std::size_t>(o) * k + c]));
      }
      y_ref[static_cast<std::size_t>(r) * n + o] = acc;
    }
  }

  const std::size_t x_bytes = h_x_u16.size() * sizeof(std::uint16_t);
  const std::size_t y_bytes = static_cast<std::size_t>(m) * static_cast<std::size_t>(n) * sizeof(std::uint16_t);
  const std::size_t ws_bytes = linear::ext::workspace_bytes(facts, qw, m);
  Arena dev_buf;
  const std::size_t o_y = (x_bytes + 255u) & ~std::size_t(255u);
  const std::size_t o_ws = o_y + ((y_bytes + 255u) & ~std::size_t(255u));
  dev_buf.resize(o_ws + ((ws_bytes + 255u) & ~std::size_t(255u)) + 256u);

  auto* d_x = reinterpret_cast<__nv_bfloat16*>(dev_buf.at(0));
  auto* d_y = reinterpret_cast<__nv_bfloat16*>(dev_buf.at(o_y));
  void* d_ws = dev_buf.at(o_ws);
  CUDA_CHECK(cudaMemcpyAsync(d_x, h_x_u16.data(), x_bytes, cudaMemcpyHostToDevice, stream));
  linear::ext::multiply(facts, d_x, m, qw, d_y, d_ws, ws_bytes, stream);

  std::vector<std::uint16_t> h_y_u16(static_cast<std::size_t>(m) * static_cast<std::size_t>(n));
  CUDA_CHECK(cudaMemcpyAsync(h_y_u16.data(), d_y, y_bytes, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  double dot = 0.0;
  double norm_got = 0.0;
  double norm_ref = 0.0;
  for (std::size_t i = 0; i < y_ref.size(); ++i) {
    const float gf = bf16::to_f32(h_y_u16[i]);
    require(std::isfinite(gf), std::string(label) + ": non-finite GEMM output");
    const double g = static_cast<double>(gf);
    const double r = y_ref[i];
    dot += g * r;
    norm_got += g * g;
    norm_ref += r * r;
  }
  require(norm_got > 1e-2 && norm_ref > 1e-2, std::string(label) + ": degenerate GEMM output norm");
  const double cos_sim = dot / std::sqrt(norm_got * norm_ref);
  std::printf("  %s: INT8-ConvRot GEMM vs FP64 ref cos=%.6f\n", label, cos_sim);
  require(cos_sim > 0.995,
          std::string(label) + ": INT8-ConvRot cosine too low (" + std::to_string(cos_sim) + "; double rotation?)");
  return cos_sim;
}

void test_quantize_roundtrip_and_hessian(const fs::path& bf16_ckpt, const Config& cfg, const fs::path& scratch,
                                         cudaStream_t stream) {
  const Safetensors orig_st(bf16_ckpt);
  const seppia::gpu::Facts facts = gpu::to_seppia_facts(gpu::read(0));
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
    lo.budget.vram_cap_bytes = 0u;
    DitWeights qw = DitWeights::load(rep.index_path, lo, stream);
    const LayerPieces& lp0 = qw.layer_pieces(0);
    const LayerAttnWeights a0 = qw.bind_layer_attn(0, qw.resident_ptr(lp0.attn_piece));
    require(!a0.linear_qkv.is_asym_w4a8 && a0.linear_qkv.dense.format == seppia::weights::QuantFormat::int8 &&
                a0.linear_qkv.convrot_groupsize == 256,
            "INT8-ConvRot DitWeights binding mismatch");
    (void)verify_int8_convrot_gemm_cosine(orig_st, "block.layers.0.attention.linear_qkv.weight", 0u, a0.linear_qkv,
                                          facts, stream, "int8_convrot.layer0.linear_qkv");

    const LayerPieces& lp1 = qw.layer_pieces(1);
    const MoeHeadWeights mh1 =
        qw.bind_moe_head(1, 0, qw.resident_ptr(lp1.moe_w13_piece(0)), qw.resident_ptr(lp1.moe_w2_piece(0)));
    linear::ext::Weight moe_e0{};
    moe_e0.dense.format = seppia::weights::QuantFormat::int8;
    moe_e0.dense.layout = seppia::weights::DenseLayout::row_major;
    moe_e0.dense.rows = 2 * cfg.expert_intermediate;
    moe_e0.dense.cols = cfg.moe_d_head();
    moe_e0.dense.data = mh1.expert.seppia.w13;
    moe_e0.dense.scales = mh1.expert.seppia.w13_scale;
    moe_e0.convrot_groupsize = mh1.w13_convrot_groupsize;
    (void)verify_int8_convrot_gemm_cosine(orig_st, "block.layers.1.mlp.moe_mlp.W_gate_up", 0u, moe_e0, facts, stream,
                                          "int8_convrot.layer1.moe_W_gate_up.e0");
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
    lo.budget.vram_cap_bytes = 0u;
    DitWeights qw = DitWeights::load(rep.index_path, lo, stream);
    const LayerPieces& lp0 = qw.layer_pieces(0);
    const LayerAttnWeights a0 = qw.bind_layer_attn(0, qw.resident_ptr(lp0.attn_piece));
    (void)verify_int8_convrot_gemm_cosine(orig_st, "block.layers.0.attention.linear_qkv.weight", 0u, a0.linear_qkv,
                                          facts, stream, "dynamic_nvfp4.layer0.linear_qkv");
    const LayerPieces& lp1 = qw.layer_pieces(1);
    const MoeHeadWeights mh =
        qw.bind_moe_head(1, 0, qw.resident_ptr(lp1.moe_w13_piece(0)), qw.resident_ptr(lp1.moe_w2_piece(0)));
    require(!mh.expert.w13_is_asym_w4a8 && mh.expert.seppia.w13_format == seppia::weights::QuantFormat::nvfp4 &&
                mh.expert.seppia.w2_format == seppia::weights::QuantFormat::nvfp4 &&
                mh.expert.seppia.gate_up == seppia::weights::GateUpLayout::interleaved &&
                mh.expert.seppia.w13_factor != nullptr && mh.expert.seppia.w2_factor != nullptr,
            "Dynamic-NVFP4 MoE DitWeights binding mismatch");
    const seppia::kernels::moe::LaunchConfig moe_cfg = gpu::to_moe_config(gpu::read(0));
    const seppia::weights::MoeShape moe_shape{.hidden = cfg.moe_d_head(),
                                              .inter = cfg.expert_intermediate,
                                              .experts = cfg.moe_experts,
                                              .top_k = cfg.moe_top_k,
                                              .act = seppia::Activation::swiglu7};
    if (moe_cfg.block_scaled_mma && (moe_shape.hidden % 128) == 0 && (moe_shape.inter % 64) == 0) {
      require(kernels::moe::pick_up_path(moe_cfg, mh.expert, moe_shape) == kernels::moe::MoePath::nvfp4_120a &&
                  kernels::moe::pick_down_path(moe_cfg, mh.expert, moe_shape) == kernels::moe::MoePath::nvfp4_120a,
              "sm_120a Dynamic-NVFP4 MoE must dispatch native nvfp4_120a for both w13 and w2");
    }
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

void cpu_unswizzle_128x4(const std::uint8_t* src, std::uint8_t* dst, int planes, int rows, int scale_cols) {
  const int r_tiles = rows / 128;
  const int c_tiles = scale_cols / 4;
  const std::size_t plane_bytes = std::size_t(rows) * std::size_t(scale_cols);
  for (int p = 0; p < planes; ++p) {
    const std::uint8_t* sp = src + std::size_t(p) * plane_bytes;
    std::uint8_t* dp = dst + std::size_t(p) * plane_bytes;
    for (int rt = 0; rt < r_tiles; ++rt) {
      for (int ct = 0; ct < c_tiles; ++ct) {
        for (int r32 = 0; r32 < 32; ++r32) {
          for (int r4 = 0; r4 < 4; ++r4) {
            const int row = rt * 128 + r4 * 32 + r32;
            const std::size_t s_off =
                ((((std::size_t(rt) * std::size_t(c_tiles) + std::size_t(ct)) * 32u + std::size_t(r32)) * 4u +
                  std::size_t(r4)) *
                 4u);
            const std::size_t d_off = std::size_t(row) * std::size_t(scale_cols) + std::size_t(ct) * 4u;
            std::memcpy(dp + d_off, sp + s_off, 4u);
          }
        }
      }
    }
  }
}

void test_nvfp4_post_upload_gpu_ops(cudaStream_t stream) {
  // 1. Nibble swap (aligned uint4 + unaligned tail).
  for (std::size_t n : {std::size_t(4096), std::size_t(137)}) {
    std::vector<std::uint8_t> h_in(n), h_ref(n), h_out(n);
    for (std::size_t i = 0; i < n; ++i) {
      h_in[i] = static_cast<std::uint8_t>((i * 53u + 17u) & 0xFFu);
      h_ref[i] = static_cast<std::uint8_t>((h_in[i] >> 4) | (h_in[i] << 4));
    }
    Arena dev;
    dev.resize(n + 16u);
    auto* d_ptr = reinterpret_cast<std::uint8_t*>(dev.at(n == 137 ? 1u : 0u));
    CUDA_CHECK(cudaMemcpyAsync(d_ptr, h_in.data(), n, cudaMemcpyHostToDevice, stream));
    tela::magi2::ops::nvfp4_swap_nibbles_inplace(d_ptr, n, stream);
    CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_ptr, n, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(std::memcmp(h_out.data(), h_ref.data(), n) == 0, "nvfp4_swap_nibbles_inplace mismatch");
  }

  // 2. 128x4 CuTe scale unswizzle bit-exact parity.
  const int planes = 4, rows = 512, scale_cols = 32;
  const std::size_t total = std::size_t(planes) * std::size_t(rows) * std::size_t(scale_cols);
  std::vector<std::uint8_t> h_src(total), h_ref(total, 0), h_out(total, 0);
  for (std::size_t i = 0; i < total; ++i) h_src[i] = static_cast<std::uint8_t>((i * 97u + 3u) & 0xFFu);
  cpu_unswizzle_128x4(h_src.data(), h_ref.data(), planes, rows, scale_cols);

  Arena d_src, d_dst;
  d_src.resize(total);
  d_dst.resize(total);
  CUDA_CHECK(cudaMemcpyAsync(d_src.at(0), h_src.data(), total, cudaMemcpyHostToDevice, stream));
  tela::magi2::ops::nvfp4_unswizzle_128x4(reinterpret_cast<const std::uint8_t*>(d_src.at(0)),
                                          reinterpret_cast<std::uint8_t*>(d_dst.at(0)), planes, rows, scale_cols,
                                          stream);
  CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_dst.at(0), total, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  require(std::memcmp(h_out.data(), h_ref.data(), total) == 0, "nvfp4_unswizzle_128x4 GPU vs CPU mismatch");

  for (int row_bytes : {256, 32, 12, 7}) {
    const int planes_count = 4;
    const int inter = 16;
    const std::size_t bytes = std::size_t(planes_count) * std::size_t(2 * inter) * std::size_t(row_bytes);
    std::vector<std::uint8_t> h_src(bytes), h_expected(bytes), h_got(bytes);
    for (std::size_t i = 0; i < bytes; ++i) h_src[i] = static_cast<std::uint8_t>((i * 53u + 11u) & 0xFFu);
    const std::size_t plane_b = std::size_t(2 * inter) * std::size_t(row_bytes);
    for (int p = 0; p < planes_count; ++p) {
      const std::uint8_t* sp = h_src.data() + std::size_t(p) * plane_b;
      std::uint8_t* dp = h_expected.data() + std::size_t(p) * plane_b;
      for (int i = 0; i < inter; ++i) {
        std::memcpy(dp + std::size_t(2 * i) * std::size_t(row_bytes), sp + std::size_t(i) * std::size_t(row_bytes),
                    std::size_t(row_bytes));
        std::memcpy(dp + std::size_t(2 * i + 1) * std::size_t(row_bytes),
                    sp + std::size_t(inter + i) * std::size_t(row_bytes), std::size_t(row_bytes));
      }
    }
    Arena dev_in, dev_out;
    dev_in.resize(bytes);
    dev_out.resize(bytes);
    CUDA_CHECK(cudaMemcpyAsync(dev_in.at(0), h_src.data(), bytes, cudaMemcpyHostToDevice, stream));
    tela::magi2::ops::interleave_gate_up_rows_u8(reinterpret_cast<const std::uint8_t*>(dev_in.at(0)),
                                                 reinterpret_cast<std::uint8_t*>(dev_out.at(0)), planes_count, inter,
                                                 row_bytes, stream);
    CUDA_CHECK(cudaMemcpyAsync(h_got.data(), dev_out.at(0), bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(std::memcmp(h_got.data(), h_expected.data(), bytes) == 0,
            "interleave_gate_up_rows_u8 GPU vs CPU mismatch for row_bytes=" + std::to_string(row_bytes));
  }
  std::printf("PASS nvfp4 post-upload GPU ops (swap_nibbles + unswizzle_128x4 + interleave_gate_up bit-exact)\n");
}

void test_tier2_zero_ram_nvfp4_streaming(const fs::path& comfy_ckpt, const fs::path& rba_ckpt, cudaStream_t stream) {
  auto verify_zero_ram_parity = [&](const fs::path& ckpt, const char* label) {
    WeightLoadOptions lo_res{};
    lo_res.budget.vram_cap_bytes = 0u;
    DitWeights res = DitWeights::load(ckpt, lo_res, stream);

    WeightLoadOptions lo_t2{};
    lo_t2.budget.allow_resident_weights = false;
    lo_t2.budget.enable_tier1 = false;
    DitWeights t2 = DitWeights::load(ckpt, lo_t2, stream);

    require(t2.summary().tier2_pieces == t2.piece_count(), std::string(label) + ": expected all pieces in Tier-2");
    require(t2.post_upload() != nullptr && t2.post_upload_scratch_bytes() > 0,
            std::string(label) + ": expected GPU post-upload ops for Tier-2 NVFP4");
    require(t2.tier2_converted_bytes() < (std::size_t(1) << 20),
            std::string(label) + ": tier2_converted_bytes must stay < 1 MiB (zero-RAM NVFP4 streaming), got " +
                std::to_string(t2.tier2_converted_bytes()));

    const Pieces& sp = t2.stream_pieces();
    const std::size_t slot_total = sp.slot_bytes * 2u;
    const std::size_t post_off = checked::round_up(slot_total, 256u);
    const std::size_t post_b = t2.post_upload_scratch_bytes();
    Arena ring_buf;
    ring_buf.resize(post_off + checked::round_up(post_b, 256u));
    Ring ring(sp, 2, ring_buf.at(0), stream, t2.uploader(), t2.post_upload(), ring_buf.at(0) + post_off, post_b);

    for (int pass = 0; pass < 2; ++pass) {
      if (pass > 0) ring.reset(stream);
      ring.prefetch();
      for (int p = 0; p < t2.piece_count(); ++p) {
        const int sidx = t2.stream_index(p);
        auto guard = ring.lease(sidx);
        const std::size_t n = t2.piece_bytes(p);
        std::vector<std::byte> got(n), ref(n);
        const auto& copies = sp.copies[static_cast<std::size_t>(sidx)];
        for (const Copy& cp : copies) {
          if (cp.bytes == 0) continue;
          CUDA_CHECK(cudaMemcpyAsync(got.data() + cp.offset, guard.ptr + cp.offset, cp.bytes,
                                     cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(ref.data() + cp.offset, res.resident_ptr(p) + cp.offset, cp.bytes,
                                     cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (const Copy& cp : copies) {
          if (cp.bytes == 0) continue;
          require(std::memcmp(got.data() + cp.offset, ref.data() + cp.offset, cp.bytes) == 0,
                  std::string(label) + ": Tier-2 streamed piece " + std::to_string(p) + " slice@" +
                      std::to_string(cp.offset) + " (pass " + std::to_string(pass) + ") differs from Tier-0 resident");
        }
      }
    }
    std::printf("PASS %s Tier-2 zero-RAM streaming (tier2_converted=%zu B, post_scratch=%zu B, 2-pass bit-exact)\n",
                label, t2.tier2_converted_bytes(), post_b);
    t2.release_all();
    res.release_all();
  };

  verify_zero_ram_parity(comfy_ckpt, "comfy_nvfp4");
  verify_zero_ram_parity(rba_ckpt, "rba_nvfp4");
}

void test_convrot_w4a4_dense_and_moe_oracle(const fs::path& ckpt, const Config& cfg, cudaStream_t stream) {
  // 1. Bit-exact unpack_sym_i4_to_i8 covering all signed 4-bit nibbles [-8..+7].
  {
    const int rows = 4, cols = 256;
    std::vector<std::uint8_t> packed(std::size_t(rows) * std::size_t(cols / 2));
    std::vector<std::int8_t> ref_i8(std::size_t(rows) * std::size_t(cols));
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; c += 2) {
        const int v0 = ((r * 13 + c) % 16) - 8;
        const int v1 = ((r * 17 + c + 1) % 16) - 8;
        ref_i8[std::size_t(r) * cols + c] = static_cast<std::int8_t>(v0);
        ref_i8[std::size_t(r) * cols + c + 1] = static_cast<std::int8_t>(v1);
        packed[std::size_t(r) * (cols / 2) + (c / 2)] =
            static_cast<std::uint8_t>((static_cast<std::uint8_t>(v0) & 0x0Fu) |
                                      ((static_cast<std::uint8_t>(v1) & 0x0Fu) << 4));
      }
    }
    Arena d_in, d_out;
    d_in.resize(packed.size());
    d_out.resize(ref_i8.size());
    CUDA_CHECK(cudaMemcpyAsync(d_in.at(0), packed.data(), packed.size(), cudaMemcpyHostToDevice, stream));
    linear::asym_w4a8::unpack_sym_i4_to_i8(reinterpret_cast<const std::uint8_t*>(d_in.at(0)),
                                           reinterpret_cast<std::int8_t*>(d_out.at(0)), rows, cols, stream);
    std::vector<std::int8_t> got_i8(ref_i8.size());
    CUDA_CHECK(cudaMemcpyAsync(got_i8.data(), d_out.at(0), got_i8.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(std::memcmp(got_i8.data(), ref_i8.data(), ref_i8.size()) == 0, "unpack_sym_i4_to_i8 bit-exact mismatch");
  }

  // 2. Load convrot_w4a4 checkpoint -> dense linear::ext::multiply + MoE wgemm_up/down vs FP64 oracle.
  const gpu::Profile prof = gpu::pick(gpu::read(0), {});
  const seppia::gpu::Facts facts = gpu::to_seppia_facts(prof.facts);
  const seppia::kernels::moe::LaunchConfig lcfg = gpu::to_moe_config(prof.facts);
  WeightLoadOptions lo{};
  lo.budget.vram_cap_bytes = 0u;
  DitWeights w = DitWeights::load(ckpt, lo, stream);
  require(w.quant_summary().dense_format == WeightFormat::convrot_w4a4 &&
              w.quant_summary().moe_w13_format == WeightFormat::convrot_w4a4 &&
              w.quant_summary().moe_w2_format == WeightFormat::convrot_w4a4,
          "convrot_w4a4 summary mismatch");

  const LayerPieces& lp0 = w.layer_pieces(0);
  const LayerAttnWeights a0 = w.bind_layer_attn(0, w.resident_ptr(lp0.attn_piece));
  require(a0.linear_qkv.is_asym_w4a8 && a0.linear_qkv.asym.is_sym_int4 && a0.linear_qkv.asym.codebook == nullptr &&
              a0.linear_qkv.asym.s_rel == nullptr,
          "convrot_w4a4 dense binding mismatch");

  const int m = 16;
  const int rows = a0.linear_qkv.asym.rows;
  const int cols = a0.linear_qkv.asym.cols;
  std::vector<std::uint16_t> h_x(std::size_t(m) * std::size_t(cols));
  for (std::size_t i = 0; i < h_x.size(); ++i) h_x[i] = bf16::from_f32(std::sin(float(i) * 0.11f) * 0.5f);
  Arena d_x, d_xrot, d_y, d_ws, d_wi8;
  d_x.resize(h_x.size() * sizeof(std::uint16_t));
  d_xrot.resize(h_x.size() * sizeof(std::uint16_t));
  d_y.resize(std::size_t(m) * std::size_t(rows) * sizeof(std::uint16_t));
  const std::size_t ws_b = linear::ext::workspace_bytes(facts, a0.linear_qkv, m);
  d_ws.resize(ws_b);
  d_wi8.resize(std::size_t(rows) * std::size_t(cols));
  CUDA_CHECK(cudaMemcpyAsync(d_x.at(0), h_x.data(), h_x.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
  linear::ext::multiply(facts, reinterpret_cast<const __nv_bfloat16*>(d_x.at(0)), m, a0.linear_qkv,
                        reinterpret_cast<__nv_bfloat16*>(d_y.at(0)), d_ws.at(0), ws_b, stream);

  // Reference: ConvRot-256(x) @ (unpack_sym_i4(w) * s_channel)^T in FP64.
  linear::convrot::apply_256(reinterpret_cast<const __nv_bfloat16*>(d_x.at(0)),
                             reinterpret_cast<__nv_bfloat16*>(d_xrot.at(0)), m, cols, stream);
  linear::asym_w4a8::unpack_sym_i4_to_i8(a0.linear_qkv.asym.codes, reinterpret_cast<std::int8_t*>(d_wi8.at(0)), rows,
                                         cols, stream);
  std::vector<std::uint16_t> h_xrot(h_x.size()), h_y(std::size_t(m) * std::size_t(rows));
  std::vector<std::int8_t> h_wi8(std::size_t(rows) * std::size_t(cols));
  std::vector<float> h_sc(static_cast<std::size_t>(rows));
  CUDA_CHECK(cudaMemcpyAsync(h_xrot.data(), d_xrot.at(0), h_xrot.size() * 2u, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_y.data(), d_y.at(0), h_y.size() * 2u, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_wi8.data(), d_wi8.at(0), h_wi8.size(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_sc.data(), a0.linear_qkv.asym.s_channel, h_sc.size() * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  double dot = 0.0, ng = 0.0, nr = 0.0;
  for (int r = 0; r < m; ++r) {
    for (int n = 0; n < rows; ++n) {
      double acc = 0.0;
      for (int k = 0; k < cols; ++k) {
        acc += double(bf16::to_f32(h_xrot[std::size_t(r) * cols + k])) * double(h_wi8[std::size_t(n) * cols + k]);
      }
      const double ref = acc * double(h_sc[n]);
      const double got = double(bf16::to_f32(h_y[std::size_t(r) * rows + n]));
      dot += got * ref;
      ng += got * got;
      nr += ref * ref;
    }
  }
  const double cos = dot / std::sqrt(ng * nr);
  require(cos >= 0.9995, "convrot_w4a4 dense GEMM cosine too low: " + std::to_string(cos));

  // 3. MoE convrot_w4a4 up + down smoke & parity via unpack_up/down_asym_w4a8 + preunpacked GEMM.
  const LayerPieces& lp1 = w.layer_pieces(1);
  const MoeHeadWeights mh =
      w.bind_moe_head(1, 0, w.resident_ptr(lp1.moe_w13_piece(0)), w.resident_ptr(lp1.moe_w2_piece(0)));
  require(mh.expert.w13_is_asym_w4a8 && mh.expert.asym.w13_is_sym_int4 && mh.expert.w2_is_asym_w4a8 &&
              mh.expert.asym.w2_is_sym_int4,
          "convrot_w4a4 MoE binding mismatch");
  seppia::weights::MoeShape shape{};
  shape.experts = cfg.moe_experts;
  shape.top_k = cfg.moe_top_k;
  shape.hidden = cfg.moe_d_head();
  shape.inter = cfg.expert_intermediate;
  shape.act = seppia::Activation::swiglu7;
  shape.swiglu_limit = 7.0f;
  require(kernels::moe::pick_up_path(lcfg, mh.expert, shape) == kernels::moe::MoePath::asym_w4a8 &&
              kernels::moe::pick_down_path(lcfg, mh.expert, shape) == kernels::moe::MoePath::asym_w4a8,
          "convrot_w4a4 MoE must route to asym_w4a8 INT8 TC path");

  const int tok = 8;
  kernels::moe::Shape kshape{};
  kshape.hidden = shape.hidden;
  kshape.inter = shape.inter;
  kshape.experts = shape.experts;
  kshape.top_k = shape.top_k;
  kshape.act = kernels::moe::ActKind::swiglu7;

  const int max_t = seppia::kernels::moe::tiles_capacity(tok, shape);
  Arena d_mx, d_logits, d_idx, d_wts, d_cnt, d_tn, d_tiles, d_ptok, d_pdst, d_w13_i8, d_w2_i8, d_act, d_down, d_mws;
  std::vector<std::uint16_t> h_mx(std::size_t(tok) * shape.hidden);
  for (std::size_t i = 0; i < h_mx.size(); ++i) h_mx[i] = bf16::from_f32(std::cos(float(i) * 0.09f) * 0.4f);
  std::vector<float> h_log(std::size_t(tok) * shape.experts, 0.1f);
  for (int t = 0; t < tok; ++t) h_log[std::size_t(t) * shape.experts + (t % shape.experts)] = 2.0f;
  d_mx.resize(h_mx.size() * 2u);
  d_logits.resize(h_log.size() * sizeof(float));
  d_idx.resize(std::size_t(tok) * shape.top_k * sizeof(std::int32_t));
  d_wts.resize(std::size_t(tok) * shape.top_k * sizeof(float));
  d_cnt.resize(std::size_t(shape.experts) * sizeof(std::int32_t));
  d_tn.resize(sizeof(std::int32_t));
  d_tiles.resize(std::size_t(max_t) * sizeof(seppia::kernels::moe::TileArgs));
  d_ptok.resize(std::size_t(tok) * shape.top_k * sizeof(std::int32_t));
  d_pdst.resize(std::size_t(tok) * shape.top_k * sizeof(std::int32_t));
  d_w13_i8.resize(kernels::moe::asym_w4a8_up_unpacked_bytes(shape));
  d_w2_i8.resize(kernels::moe::asym_w4a8_down_unpacked_bytes(shape));
  d_act.resize(std::size_t(tok) * shape.top_k * shape.inter * 2u);
  d_down.resize(std::size_t(tok) * shape.top_k * shape.hidden * 2u);
  const std::size_t up_act_b = kernels::moe::asym_w4a8_up_act_workspace_bytes(shape, tok);
  const std::size_t dn_act_b = kernels::moe::asym_w4a8_down_act_workspace_bytes(shape, tok);
  d_mws.resize(std::max(up_act_b, dn_act_b));

  CUDA_CHECK(cudaMemcpyAsync(d_mx.at(0), h_mx.data(), h_mx.size() * 2u, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_logits.at(0), h_log.data(), h_log.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  kernels::moe::topk(reinterpret_cast<const float*>(d_logits.at(0)), nullptr, tok,
                     reinterpret_cast<std::int32_t*>(d_idx.at(0)), reinterpret_cast<float*>(d_wts.at(0)),
                     reinterpret_cast<std::int32_t*>(d_cnt.at(0)), stream, kshape, 5.16f);
  seppia::kernels::moe::RouteWork work{};
  work.counts = reinterpret_cast<std::int32_t*>(d_cnt.at(0));
  work.tiles_n = reinterpret_cast<std::int32_t*>(d_tn.at(0));
  work.tiles = reinterpret_cast<seppia::kernels::moe::TileArgs*>(d_tiles.at(0));
  work.pair_token = reinterpret_cast<std::int32_t*>(d_ptok.at(0));
  work.pair_dst = reinterpret_cast<std::int32_t*>(d_pdst.at(0));
  work.max_tiles = max_t;
  work.shape = shape;
  seppia::kernels::moe::route(reinterpret_cast<const std::int32_t*>(d_idx.at(0)), tok, work, stream);
  kernels::moe::unpack_up_asym_w4a8(mh.expert.asym, shape, reinterpret_cast<std::int8_t*>(d_w13_i8.at(0)), stream);
  kernels::moe::wgemm_up_asym_w4a8_preunpacked(mh.expert.asym, reinterpret_cast<const std::int8_t*>(d_w13_i8.at(0)),
                                               reinterpret_cast<const __nv_bfloat16*>(d_mx.at(0)), tok, work,
                                               reinterpret_cast<__nv_bfloat16*>(d_act.at(0)), d_mws.at(0), up_act_b,
                                               stream);
  kernels::moe::unpack_down_asym_w4a8(mh.expert.asym, shape, reinterpret_cast<std::int8_t*>(d_w2_i8.at(0)), stream);
  kernels::moe::wgemm_down_asym_w4a8_preunpacked(mh.expert.asym, reinterpret_cast<const std::int8_t*>(d_w2_i8.at(0)),
                                                 reinterpret_cast<const __nv_bfloat16*>(d_act.at(0)), tok, work,
                                                 reinterpret_cast<__nv_bfloat16*>(d_down.at(0)), d_mws.at(0), dn_act_b,
                                                 stream);
  const int pairs = tok * shape.top_k;
  Arena d_mxrot, d_act_ref, d_act_ref_rot;
  d_mxrot.resize(h_mx.size() * 2u);
  d_act_ref.resize(std::size_t(pairs) * std::size_t(shape.inter) * 2u);
  d_act_ref_rot.resize(std::size_t(pairs) * std::size_t(shape.inter) * 2u);
  linear::convrot::apply_256(reinterpret_cast<const __nv_bfloat16*>(d_mx.at(0)),
                             reinterpret_cast<__nv_bfloat16*>(d_mxrot.at(0)), tok, shape.hidden, stream);

  std::vector<std::uint16_t> h_down(std::size_t(pairs) * shape.hidden);
  std::vector<std::uint16_t> h_mxrot(h_mx.size());
  std::vector<std::int32_t> h_idx(static_cast<std::size_t>(pairs));
  std::vector<std::int8_t> h_w13_i8(std::size_t(shape.experts) * 2u * shape.inter * shape.hidden);
  std::vector<float> h_w13_sc(std::size_t(shape.experts) * 2u * shape.inter);
  std::vector<std::int8_t> h_w2_i8(std::size_t(shape.experts) * shape.hidden * shape.inter);
  std::vector<float> h_w2_sc(std::size_t(shape.experts) * shape.hidden);
  CUDA_CHECK(cudaMemcpyAsync(h_down.data(), d_down.at(0), h_down.size() * 2u, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_mxrot.data(), d_mxrot.at(0), h_mxrot.size() * 2u, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_idx.data(), d_idx.at(0), h_idx.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(h_w13_i8.data(), d_w13_i8.at(0), h_w13_i8.size(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_w13_sc.data(), mh.expert.asym.w13_s_channel, h_w13_sc.size() * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_w2_i8.data(), d_w2_i8.at(0), h_w2_i8.size(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_w2_sc.data(), mh.expert.asym.w2_s_channel, h_w2_sc.size() * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<std::uint16_t> h_act_ref(std::size_t(pairs) * shape.inter);
  for (int t = 0; t < tok; ++t) {
    for (int k = 0; k < shape.top_k; ++k) {
      const int pair = t * shape.top_k + k;
      const int e = h_idx[static_cast<std::size_t>(pair)];
      const std::size_t w13_e = std::size_t(e) * 2u * shape.inter * shape.hidden;
      const std::size_t sc13_e = std::size_t(e) * 2u * shape.inter;
      for (int j = 0; j < shape.inter; ++j) {
        double acc_g = 0.0, acc_u = 0.0;
        const std::size_t g_row = w13_e + std::size_t(j) * shape.hidden;
        const std::size_t u_row = w13_e + std::size_t(shape.inter + j) * shape.hidden;
        for (int c = 0; c < shape.hidden; ++c) {
          const double xv = double(bf16::to_f32(h_mxrot[std::size_t(t) * shape.hidden + c]));
          acc_g += xv * double(h_w13_i8[g_row + c]);
          acc_u += xv * double(h_w13_i8[u_row + c]);
        }
        const double gate = std::min(acc_g * double(h_w13_sc[sc13_e + j]), 7.0);
        const double up = std::clamp(acc_u * double(h_w13_sc[sc13_e + shape.inter + j]), -7.0, 7.0);
        const double xg = 1.702 * gate;
        const double sig = (xg < -50.0) ? 0.0 : (1.0 / (1.0 + std::exp(-xg)));
        h_act_ref[std::size_t(pair) * shape.inter + j] = bf16::from_f32(static_cast<float>((gate * sig) * (up + 1.0)));
      }
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(d_act_ref.at(0), h_act_ref.data(), h_act_ref.size() * 2u, cudaMemcpyHostToDevice, stream));
  linear::convrot::apply_256(reinterpret_cast<const __nv_bfloat16*>(d_act_ref.at(0)),
                             reinterpret_cast<__nv_bfloat16*>(d_act_ref_rot.at(0)), pairs, shape.inter, stream);
  std::vector<std::uint16_t> h_act_ref_rot(h_act_ref.size());
  CUDA_CHECK(cudaMemcpyAsync(h_act_ref_rot.data(), d_act_ref_rot.at(0), h_act_ref_rot.size() * 2u,
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  double moe_dot = 0.0, moe_ng = 0.0, moe_nr = 0.0;
  for (int pair = 0; pair < pairs; ++pair) {
    const int e = h_idx[static_cast<std::size_t>(pair)];
    const std::size_t w2_e = std::size_t(e) * shape.hidden * shape.inter;
    const std::size_t sc2_e = std::size_t(e) * shape.hidden;
    for (int h = 0; h < shape.hidden; ++h) {
      double acc = 0.0;
      const std::size_t row_off = w2_e + std::size_t(h) * shape.inter;
      for (int j = 0; j < shape.inter; ++j) {
        acc += double(bf16::to_f32(h_act_ref_rot[std::size_t(pair) * shape.inter + j])) * double(h_w2_i8[row_off + j]);
      }
      const double ref = acc * double(h_w2_sc[sc2_e + h]);
      const double got = double(bf16::to_f32(h_down[std::size_t(pair) * shape.hidden + h]));
      require(std::isfinite(got), "convrot_w4a4 MoE output non-finite");
      moe_dot += got * ref;
      moe_ng += got * got;
      moe_nr += ref * ref;
    }
  }
  require(moe_ng > 1e-6 && moe_nr > 1e-6, "convrot_w4a4 MoE output unexpectedly zero");
  const double moe_cos = moe_dot / std::sqrt(moe_ng * moe_nr);
  require(moe_cos >= 0.999, "convrot_w4a4 MoE FP64 oracle cosine too low: " + std::to_string(moe_cos));
  std::printf("PASS convrot_w4a4 unpack + dense (cos=%.6f) + MoE INT8 TC (cos=%.6f) ok\n", cos, moe_cos);
  w.release_all();
}

void test_exl3_moe_all_tiers_parity_and_mcg_gate(const fs::path& exl3_ckpt, const Config& cfg,
                                                 const fs::path& scratch_root, cudaStream_t stream) {
  {
    Exl3TestCfg no_mcg{};
    no_mcg.add_mcg = false;
    no_mcg.meta_codebook.clear();
    Exl3TestCfg inst3{};
    inst3.add_mcg = false;
    inst3.meta_codebook = "inst3";
    Exl3TestCfg bad_mult{};
    bad_mult.mcg_val = 0x12345678u;
    bad_mult.meta_codebook.clear();
    Exl3TestCfg mul1{};
    mul1.add_mul1 = true;

    const fs::path p_3inst = build_mini_checkpoint(scratch_root / "exl3_no_mcg", cfg, SynthKind::exl3_moe, 1, no_mcg);
    const fs::path p_inst3 = build_mini_checkpoint(scratch_root / "exl3_inst3", cfg, SynthKind::exl3_moe, 1, inst3);
    const fs::path p_bad_mult =
        build_mini_checkpoint(scratch_root / "exl3_bad_mult", cfg, SynthKind::exl3_moe, 1, bad_mult);
    const fs::path p_mul1 = build_mini_checkpoint(scratch_root / "exl3_mul1", cfg, SynthKind::exl3_moe, 1, mul1);
    for (const fs::path& bad : {p_3inst, p_inst3, p_bad_mult, p_mul1}) {
      const std::string err = check::error_of([&] {
        WeightLoadOptions opts{};
        (void)DitWeights::prepare_layout(bad, opts);
      });
      require(!err.empty(), "non-MCG EXL3 checkpoint must fail closed: " + bad.parent_path().filename().string());
    }

    Exl3TestCfg meta_only{};
    meta_only.w13_bits = 2;
    meta_only.w2_bits = 3;
    meta_only.add_mcg = false;
    const fs::path p_meta_only =
        build_mini_checkpoint(scratch_root / "exl3_meta_only", cfg, SynthKind::exl3_moe, 1, meta_only);
    WeightLoadOptions opts{};
    DitWeights w_meta = DitWeights::prepare_layout(p_meta_only, opts);
    require(w_meta.quant_summary().moe_w13_format == WeightFormat::exl3, "meta-only MCG EXL3 must load");
  }

  Exl3TestCfg cfg_23{};
  cfg_23.w13_bits = 2;
  cfg_23.w2_bits = 3;
  const fs::path exl3_23_ckpt =
      build_mini_checkpoint(scratch_root / "exl3_2b_3b", cfg, SynthKind::exl3_moe, 1, cfg_23);

  const gpu::Profile prof = gpu::pick(gpu::read(0), {});
  const seppia::kernels::moe::LaunchConfig lcfg = gpu::to_moe_config(prof.facts);

  auto verify_ckpt_all_tiers = [&](const fs::path& ckpt, int w13_bits, int w2_bits, const char* tag) {
    const int layer = 1;
    const int tok = 12;
    const int hidden = cfg.moe_d_head();
    const int inter = cfg.expert_intermediate;
    const int experts = cfg.moe_experts;
    const int top_k = cfg.moe_top_k;
    const int pairs = tok * top_k;

    std::vector<std::uint16_t> h_x(std::size_t(tok) * hidden);
    for (std::size_t i = 0; i < h_x.size(); ++i) {
      h_x[i] = bf16::from_f32(std::sin(static_cast<float>(i) * 0.13f + 0.2f) * 0.6f);
    }
    std::vector<float> h_logits(std::size_t(tok) * experts);
    for (int t = 0; t < tok; ++t) {
      for (int e = 0; e < experts; ++e) {
        h_logits[std::size_t(t) * experts + e] = std::cos(static_cast<float>(t * 19 + e * 7) * 0.37f);
      }
    }

    seppia::weights::MoeShape shape{};
    shape.experts = experts;
    shape.top_k = top_k;
    shape.hidden = hidden;
    shape.inter = inter;
    shape.act = seppia::Activation::swiglu7;
    kernels::moe::Shape kshape{};
    kshape.experts = experts;
    kshape.top_k = top_k;
    kshape.hidden = hidden;
    kshape.inter = inter;
    kshape.act = kernels::moe::ActKind::swiglu7;

    const int max_t = seppia::kernels::moe::tiles_capacity(tok, shape);
    Arena d_x, d_logits, d_idx, d_wts, d_cnt, d_tn, d_tiles, d_ptok, d_pdst, d_act, d_down, d_ws;
    d_x.resize(h_x.size() * 2u);
    d_logits.resize(h_logits.size() * sizeof(float));
    d_idx.resize(std::size_t(pairs) * sizeof(std::int32_t));
    d_wts.resize(std::size_t(pairs) * sizeof(float));
    d_cnt.resize(std::size_t(experts) * sizeof(std::int32_t));
    d_tn.resize(sizeof(std::int32_t));
    d_tiles.resize(std::size_t(max_t) * sizeof(seppia::kernels::moe::TileArgs));
    d_ptok.resize(std::size_t(pairs) * sizeof(std::int32_t));
    d_pdst.resize(std::size_t(pairs) * sizeof(std::int32_t));
    d_act.resize(std::size_t(pairs) * inter * 2u);
    d_down.resize(std::size_t(pairs) * hidden * 2u);

    CUDA_CHECK(cudaMemcpyAsync(d_x.at(0), h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_logits.at(0), h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    kernels::moe::topk(reinterpret_cast<const float*>(d_logits.at(0)), nullptr, tok,
                       reinterpret_cast<std::int32_t*>(d_idx.at(0)), reinterpret_cast<float*>(d_wts.at(0)),
                       reinterpret_cast<std::int32_t*>(d_cnt.at(0)), stream, kshape, 5.16f);
    seppia::kernels::moe::RouteWork work{};
    work.counts = reinterpret_cast<std::int32_t*>(d_cnt.at(0));
    work.tiles_n = reinterpret_cast<std::int32_t*>(d_tn.at(0));
    work.tiles = reinterpret_cast<seppia::kernels::moe::TileArgs*>(d_tiles.at(0));
    work.pair_token = reinterpret_cast<std::int32_t*>(d_ptok.at(0));
    work.pair_dst = reinterpret_cast<std::int32_t*>(d_pdst.at(0));
    work.max_tiles = max_t;
    work.shape = shape;
    seppia::kernels::moe::route(reinterpret_cast<const std::int32_t*>(d_idx.at(0)), tok, work, stream);

    std::vector<std::int32_t> h_idx(static_cast<std::size_t>(pairs));
    CUDA_CHECK(cudaMemcpyAsync(h_idx.data(), d_idx.at(0), h_idx.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto run_tier = [&](int tier_mode, int head) -> std::vector<std::uint16_t> {
      WeightLoadOptions opts{};
      if (tier_mode == 0) {
        opts.budget.allow_resident_weights = true;
        opts.budget.enable_tier1 = false;
        opts.budget.vram_cap_bytes = 0u;
      } else if (tier_mode == 1) {
        opts.budget.allow_resident_weights = false;
        opts.budget.enable_tier1 = true;
      } else {
        opts.budget.allow_resident_weights = false;
        opts.budget.enable_tier1 = false;
      }
      DitWeights w = DitWeights::load(ckpt, opts, stream);
      const PieceSummary ps = w.summary();
      if (tier_mode == 0) require(ps.vram_pieces == ps.total_pieces, "expected all Tier-0 pieces");
      if (tier_mode == 1) require(ps.tier1_pieces == ps.total_pieces, "expected all Tier-1 pieces");
      if (tier_mode == 2) {
        require(ps.tier2_pieces == ps.total_pieces, "expected all Tier-2 pieces");
        require(w.post_upload() != nullptr && w.post_upload_scratch_bytes() > 0u,
                "Tier-2 EXL3 MoE must use GPU strip repack post-upload");
      }

      const LayerPieces& lp = w.layer_pieces(layer);
      const int p13 = lp.moe_w13_piece(head);
      const int p2 = lp.moe_w2_piece(head);

      std::vector<std::uint16_t> out(std::size_t(pairs) * hidden);
      auto exec_head = [&](const std::byte* b13, const std::byte* b2) {
        const MoeHeadWeights mh = w.bind_moe_head(layer, head, b13, b2);
        require(mh.expert.seppia.exl3_w13_bits == w13_bits && mh.expert.seppia.exl3_w2_bits == w2_bits,
                "EXL3 MoE bitwidth binding mismatch");
        require((mh.expert.seppia.exl3_flags & seppia::weights::k_exl3_flag_moe_strips) != 0u,
                "EXL3 MoE missing k_exl3_flag_moe_strips");
        require((mh.expert.seppia.exl3_flags & seppia::weights::k_exl3_flag_shared_gu_suh) != 0u,
                "EXL3 MoE missing k_exl3_flag_shared_gu_suh");
        require(kernels::moe::pick_up_path(lcfg, mh.expert, shape) == kernels::moe::MoePath::exl3_v2 &&
                    kernels::moe::pick_down_path(lcfg, mh.expert, shape) == kernels::moe::MoePath::exl3_v2,
                "EXL3 MoE must route to exl3_v2");
        const std::size_t ws_up = kernels::moe::all_quant_up_workspace_bytes(lcfg, mh.expert, shape, tok);
        const std::size_t ws_dn = kernels::moe::all_quant_down_workspace_bytes(lcfg, mh.expert, shape, tok);
        const std::size_t ws_need = std::max(ws_up, ws_dn);
        if (ws_need > 0u) d_ws.ensure(ws_need);
        kernels::moe::wgemm_up_all_quant(lcfg, mh.expert, reinterpret_cast<const __nv_bfloat16*>(d_x.at(0)), tok, work,
                                         reinterpret_cast<__nv_bfloat16*>(d_act.at(0)),
                                         ws_need > 0u ? d_ws.at(0) : nullptr, ws_need, stream);
        kernels::moe::wgemm_down_all_quant(lcfg, mh.expert, reinterpret_cast<const __nv_bfloat16*>(d_act.at(0)), tok,
                                           work, reinterpret_cast<__nv_bfloat16*>(d_down.at(0)),
                                           ws_need > 0u ? d_ws.at(0) : nullptr, ws_need, stream);
        CUDA_CHECK(cudaMemcpyAsync(out.data(), d_down.at(0), out.size() * 2u, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
      };

      if (tier_mode == 0) {
        exec_head(w.resident_ptr(p13), w.resident_ptr(p2));
      } else {
        const Pieces& sp = w.stream_pieces();
        const int slots = std::max(2, w.min_ring_slots());
        const std::size_t slot_total = sp.slot_bytes * static_cast<std::size_t>(slots);
        const std::size_t post_off = checked::round_up(slot_total, 256u);
        const std::size_t post_b = w.post_upload_scratch_bytes();
        Arena ring_buf;
        ring_buf.resize(post_off + checked::round_up(post_b, 256u));
        Ring ring(sp, slots, ring_buf.at(0), stream, w.uploader(), w.post_upload(),
                  post_b > 0u ? (ring_buf.at(0) + post_off) : nullptr, post_b);
        ring.prefetch();
        for (int p = 0; p < w.piece_count(); ++p) {
          if (p == p13) {
            auto g13 = ring.lease(w.stream_index(p13));
            if (p2 != p13) {
              auto g2 = ring.lease(w.stream_index(p2));
              exec_head(g13.ptr, g2.ptr);
              ++p;
            } else {
              exec_head(g13.ptr, g13.ptr);
            }
          } else {
            auto g = ring.lease(w.stream_index(p));
            (void)g;
          }
        }
      }
      w.release_all();
      return out;
    };

    const Safetensors st(ckpt);
    const std::string stem13 = "block.layers.1.mlp.moe_mlp.W_gate_up";
    const std::string stem2 = "block.layers.1.mlp.moe_mlp.W_down";

    for (int head = 0; head < cfg.moe_heads; ++head) {
      const std::vector<std::uint16_t> out_t0 = run_tier(0, head);
      const std::vector<std::uint16_t> out_t1 = run_tier(1, head);
      const std::vector<std::uint16_t> out_t2 = run_tier(2, head);
      require(out_t0 == out_t1, std::string(tag) + " head " + std::to_string(head) + ": Tier-0 vs Tier-1 mismatch");
      require(out_t0 == out_t2, std::string(tag) + " head " + std::to_string(head) + ": Tier-0 vs Tier-2 mismatch");

      auto dequant_head = [&](const std::string& stem, int rows, int cols, int bits) {
        const TensorView& tr = st.at(stem + ".trellis");
        const TensorView& suh = st.at(stem + ".suh");
        const TensorView& svh = st.at(stem + ".svh");
        const std::size_t tr_e_b = tr.bytes / static_cast<std::size_t>(cfg.moe_total_experts());
        const std::size_t suh_e_b = suh.bytes / static_cast<std::size_t>(cfg.moe_total_experts());
        const std::size_t svh_e_b = svh.bytes / static_cast<std::size_t>(cfg.moe_total_experts());
        Arena d_tr, d_suh, d_svh, d_f32;
        d_tr.resize(tr_e_b);
        d_suh.resize(suh_e_b);
        d_svh.resize(svh_e_b);
        d_f32.resize(std::size_t(rows) * cols * sizeof(float));
        std::vector<std::vector<float>> mats(static_cast<std::size_t>(experts),
                                             std::vector<float>(std::size_t(rows) * cols));
        for (int e = 0; e < experts; ++e) {
          const std::size_t ge = static_cast<std::size_t>(head * experts + e);
          CUDA_CHECK(cudaMemcpyAsync(d_tr.at(0), tr.data + ge * tr_e_b, tr_e_b, cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_suh.at(0), suh.data + ge * suh_e_b, suh_e_b, cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_svh.at(0), svh.data + ge * svh_e_b, svh_e_b, cudaMemcpyHostToDevice, stream));
          seppia::weights::Dense dw{};
          dw.data = d_tr.at(0);
          dw.scales = d_suh.at(0);
          dw.zeros = d_svh.at(0);
          dw.rows = rows;
          dw.cols = cols;
          dw.format = seppia::weights::QuantFormat::exl3;
          dw.exl3_bits = static_cast<std::uint8_t>(bits);
          dw.exl3_codebook = static_cast<std::uint8_t>(seppia::weights::Exl3Codebook::mcg);
          seppia::kernels::dense::exl3_dequant_rows_f32(dw, reinterpret_cast<float*>(d_f32.at(0)), stream);
          CUDA_CHECK(cudaMemcpyAsync(mats[static_cast<std::size_t>(e)].data(), d_f32.at(0),
                                     std::size_t(rows) * cols * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        return mats;
      };

      const auto w13_ref = dequant_head(stem13, 2 * inter, hidden, w13_bits);
      const auto w2_ref = dequant_head(stem2, hidden, inter, w2_bits);

      double dot = 0.0, ng = 0.0, nr = 0.0;
      for (int t = 0; t < tok; ++t) {
        for (int k = 0; k < top_k; ++k) {
          const int pair = t * top_k + k;
          const int e = h_idx[static_cast<std::size_t>(pair)];
          const auto& m13 = w13_ref[static_cast<std::size_t>(e)];
          const auto& m2 = w2_ref[static_cast<std::size_t>(e)];
          std::vector<double> act_ref(static_cast<std::size_t>(inter));
          for (int j = 0; j < inter; ++j) {
            double ag = 0.0, au = 0.0;
            for (int c = 0; c < hidden; ++c) {
              const double xv = static_cast<double>(bf16::to_f32(h_x[std::size_t(t) * hidden + c]));
              ag += xv * static_cast<double>(m13[std::size_t(j) * hidden + c]);
              au += xv * static_cast<double>(m13[std::size_t(inter + j) * hidden + c]);
            }
            const double gate = std::min(ag, 7.0);
            const double up = std::clamp(au, -7.0, 7.0);
            const double xg = 1.702 * gate;
            const double sig = (xg < -50.0) ? 0.0 : (1.0 / (1.0 + std::exp(-xg)));
            act_ref[static_cast<std::size_t>(j)] =
                static_cast<double>(bf16::to_f32(bf16::from_f32(static_cast<float>((gate * sig) * (up + 1.0)))));
          }
          for (int h = 0; h < hidden; ++h) {
            double ref = 0.0;
            for (int j = 0; j < inter; ++j) {
              ref += act_ref[static_cast<std::size_t>(j)] * static_cast<double>(m2[std::size_t(h) * inter + j]);
            }
            const double got = static_cast<double>(bf16::to_f32(out_t0[std::size_t(pair) * hidden + h]));
            require(std::isfinite(got), std::string(tag) + ": EXL3 MoE output non-finite");
            dot += got * ref;
            ng += got * got;
            nr += ref * ref;
          }
        }
      }
      require(ng > 1e-6 && nr > 1e-6, std::string(tag) + ": EXL3 MoE output unexpectedly zero");
      const double cos = dot / std::sqrt(ng * nr);
      require(cos >= 0.998, std::string(tag) + " head " + std::to_string(head) +
                                ": EXL3 MoE FP64 oracle cosine too low: " + std::to_string(cos));
      std::printf("PASS EXL3 MoE %s head=%d (Tier-0==Tier-1==Tier-2 bit-exact, dense-ref cos=%.6f)\n", tag, head, cos);
    }
  };

  verify_ckpt_all_tiers(exl3_ckpt, 3, 4, "3b/4b");
  verify_ckpt_all_tiers(exl3_23_ckpt, 2, 3, "2b/3b");
}

void run_real_rba_shard_parity(const fs::path& shard_path, cudaStream_t stream) {
  const Safetensors st(shard_path);
  const std::string pfx = "block.layers.2.mlp.moe_mlp.";
  const auto info_gu = probe_partitioned_nvfp4_moe(st, pfx + "W_gate_up", 16, 256, 4096, 512);
  const auto info_dn = probe_partitioned_nvfp4_moe(st, pfx + "W_down", 16, 256, 512, 2048);
  require(info_gu.has_value() && info_gu->num_parts == 8 && info_gu->heads_per_part == 2 &&
              std::fabs(info_gu->global_gain - 1024.0f) < 1e-5f,
          "real RBA shard W_gate_up probe failed");
  require(info_dn.has_value() && info_dn->num_parts == 8 && info_dn->heads_per_part == 2 &&
              std::fabs(info_dn->global_gain - 1024.0f) < 1e-5f,
          "real RBA shard W_down probe failed");

  auto verify_part_scales = [&](const std::string& key, int rows, int cols) {
    const TensorView& tv = st.at(key);
    const ByteSource bs = st.slice(tv);
    const std::size_t head_bytes = tv.bytes / 2u;
    std::vector<std::uint8_t> raw(head_bytes), ref(head_bytes), got(head_bytes);
    if (bs.file) bs.file->read_cached(bs.offset_bytes, raw.data(), head_bytes);
    else std::memcpy(raw.data(), bs.ptr(), head_bytes);

    cpu_unswizzle_128x4(raw.data(), ref.data(), 256, rows, cols / 16);
    Arena d_src, d_dst;
    d_src.resize(head_bytes);
    d_dst.resize(head_bytes);
    CUDA_CHECK(cudaMemcpyAsync(d_src.at(0), raw.data(), head_bytes, cudaMemcpyHostToDevice, stream));
    tela::magi2::ops::nvfp4_unswizzle_128x4(reinterpret_cast<const std::uint8_t*>(d_src.at(0)),
                                            reinterpret_cast<std::uint8_t*>(d_dst.at(0)), 256, rows, cols / 16, stream);
    CUDA_CHECK(cudaMemcpyAsync(got.data(), d_dst.at(0), head_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    require(std::memcmp(got.data(), ref.data(), head_bytes) == 0, "real RBA shard GPU unswizzle mismatch on " + key);
    std::printf("REAL_RBA_SHARD %s head0 (%zu MiB): 0 byte mismatch (gain=%.1f)\n", key.c_str(),
                head_bytes >> 20, info_gu->global_gain);
  };
  verify_part_scales(pfx + "W_gate_up.part_0.scales_swizzled", 4096, 512);
  verify_part_scales(pfx + "W_down.part_0.scales_swizzled", 512, 2048);
  std::printf("PASS real RBA-MAGI-2-NVFP4 shard parity!\n");
}

void test_issue_737_merge_linear_span_and_w2_hoist(const fs::path& scratch, cudaStream_t stream) {
  Config cfg = make_mini_config();
  cfg.hidden = 512;
  cfg.head_dim = 128;
  cfg.q_heads = 4;
  cfg.kv_heads = 2;
  cfg.split_merge_intermediate = 1024;
  cfg.moe_heads = 2;
  cfg.moe_experts = 4;
  cfg.moe_top_k = 2;
  cfg.expert_intermediate = 256;
  validate(cfg);

  // 1. All-quant merge_linear_span invariants + UB-free bind_layer_merge_linear(l, 0x1000) + dense-layer throw.
  const std::array<std::pair<const char*, SynthKind>, 9> all_quants = {{
      {"bf16", SynthKind::bf16},
      {"int8_convrot", SynthKind::int8_convrot},
      {"asym_w4a8", SynthKind::asym_w4a8},
      {"w3a8_dense", SynthKind::w3a8_dense},
      {"convrot_w4a4", SynthKind::convrot_w4a4},
      {"comfy_nvfp4", SynthKind::comfy_nvfp4},
      {"native_nvfp4", SynthKind::native_nvfp4},
      {"fp8_dense", SynthKind::fp8_dense},
      {"exl3_dense", SynthKind::exl3_dense},
  }};

  std::vector<std::pair<std::string, fs::path>> live_ckpts;
  for (const auto& [name, kind] : all_quants) {
    const fs::path ckpt = build_mini_checkpoint(scratch / (std::string("i737_") + name), cfg, kind);
    WeightLoadOptions lo{};
    DitWeights w = DitWeights::prepare_layout(ckpt, lo);
    const std::size_t skel_b = w.piece_bytes(w.layer_pieces(1).attn_piece);
    const PieceSpan sp = w.merge_linear_span(1);
    require((sp.offset_bytes % 256u) == 0u && sp.bytes > 0u && sp.offset_bytes + sp.bytes <= skel_b && sp.bytes < skel_b,
            std::string("merge_linear_span invariant failed for ") + name);

    constexpr std::uintptr_t k_base = 0x1000u;
    const auto* fake_base = reinterpret_cast<const std::byte*>(k_base);
    const linear::ext::Weight mw = w.bind_layer_merge_linear(1, fake_base);
    auto check_ptr = [&](const void* p) {
      if (p == nullptr) return;
      const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
      require(addr >= k_base && addr < k_base + sp.bytes && ((addr - k_base) % 256u) == 0u,
              std::string("bind_layer_merge_linear pointer out of 256B-aligned span for ") + name);
    };
    if (mw.is_asym_w4a8) {
      check_ptr(mw.asym.codes);
      check_ptr(mw.asym.s_channel);
      check_ptr(mw.asym.codebook);
      check_ptr(mw.asym.s_rel);
    } else {
      check_ptr(mw.dense.data);
      check_ptr(mw.dense.scales);
      check_ptr(mw.dense.zeros);
    }
    require(!check::error_of([&] { (void)w.merge_linear_span(0); }).empty(),
            "merge_linear_span must throw on dense layer 0");
    require(!check::error_of([&] { (void)w.bind_layer_merge_linear(0, fake_base); }).empty(),
            "bind_layer_merge_linear must throw on dense layer 0");

    if (kind == SynthKind::bf16 || kind == SynthKind::int8_convrot || kind == SynthKind::asym_w4a8 ||
        kind == SynthKind::comfy_nvfp4 || kind == SynthKind::convrot_w4a4) {
      live_ckpts.emplace_back(name, ckpt);
    }
  }

  // 2. Live GPU streamed vs resident bit-exact parity with mid=1024 > hidden=512 across 5 quant families.
  const gpu::Profile prof = gpu::pick(gpu::read(0), {});
  auto make_inputs = [&](int n_vid, int n_aud, int n_txt) {
    const int s = n_vid + n_aud + n_txt;
    const ModalityPerm mp = build_modality_perm(n_vid, n_aud, n_txt, 0, 0);
    const int coord_stride = cfg.use_multimodal_rope ? 10 : 9;
    std::vector<float> h_vid(std::size_t(n_vid) * cfg.video_in_channels);
    std::vector<float> h_aud(std::size_t(n_aud) * cfg.audio_in_channels);
    std::vector<std::uint16_t> h_txt(std::size_t(n_txt) * cfg.text_in_channels);
    std::vector<float> h_coords(std::size_t(s) * static_cast<std::size_t>(coord_stride), 0.0f);
    std::vector<float> h_rawt(std::size_t(s), 0.5f);
    for (std::size_t i = 0; i < h_vid.size(); ++i) h_vid[i] = std::sin(float(i) * 0.07f) * 0.3f;
    for (std::size_t i = 0; i < h_aud.size(); ++i) h_aud[i] = std::cos(float(i) * 0.11f) * 0.3f;
    for (std::size_t i = 0; i < h_txt.size(); ++i) h_txt[i] = bf16::from_f32(std::sin(float(i) * 0.03f) * 0.2f);
    for (int r = 0; r < s; ++r) {
      const std::size_t base = std::size_t(r) * static_cast<std::size_t>(coord_stride);
      h_coords[base + 0u] = float(r % 7);
      h_coords[base + 1u] = float((r / 7) % 5);
      h_coords[base + 2u] = float(r / 35);
      h_coords[base + 3u] = (r < n_vid) ? 0.0f : ((r < n_vid + n_aud) ? 1.0f : 2.0f);
    }
    struct DevIn {
      Arena a;
      ForwardInput fi{};
      std::size_t vo_off = 0, ao_off = 0;
      std::size_t vo_n = 0, ao_n = 0;
    };
    DevIn d{};
    d.vo_n = h_vid.size();
    d.ao_n = h_aud.size();
    std::size_t off = 0;
    auto take = [&](std::size_t b) {
      off = (off + 255u) & ~std::size_t{255};
      const std::size_t cur = off;
      off += b;
      return cur;
    };
    const std::size_t o_v = take(h_vid.size() * sizeof(float));
    const std::size_t o_a = take(h_aud.size() * sizeof(float));
    const std::size_t o_t = take(h_txt.size() * sizeof(std::uint16_t));
    const std::size_t o_c = take(h_coords.size() * sizeof(float));
    const std::size_t o_rt = take(h_rawt.size() * sizeof(float));
    const std::size_t o_p = take(mp.perm.size() * sizeof(std::int32_t));
    const std::size_t o_ip = take(mp.inv_perm.size() * sizeof(std::int32_t));
    d.vo_off = take(h_vid.size() * sizeof(float));
    d.ao_off = take(h_aud.size() * sizeof(float));
    d.a.resize((off + 255u) & ~std::size_t{255});
    CUDA_CHECK(cudaMemcpyAsync(d.a.at(o_v), h_vid.data(), h_vid.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d.a.at(o_a), h_aud.data(), h_aud.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d.a.at(o_t), h_txt.data(), h_txt.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d.a.at(o_c), h_coords.data(), h_coords.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d.a.at(o_rt), h_rawt.data(), h_rawt.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d.a.at(o_p), mp.perm.data(), mp.perm.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d.a.at(o_ip), mp.inv_perm.data(), mp.inv_perm.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);
    d.fi.video_rows_f32 = reinterpret_cast<const float*>(d.a.at(o_v));
    d.fi.audio_rows_f32 = reinterpret_cast<const float*>(d.a.at(o_a));
    d.fi.text_rows_bf16 = reinterpret_cast<const __nv_bfloat16*>(d.a.at(o_t));
    d.fi.coords_f32 = reinterpret_cast<const float*>(d.a.at(o_c));
    d.fi.raw_t_f32 = reinterpret_cast<const float*>(d.a.at(o_rt));
    d.fi.perm = reinterpret_cast<const std::int32_t*>(d.a.at(o_p));
    d.fi.inv_perm = reinterpret_cast<const std::int32_t*>(d.a.at(o_ip));
    d.fi.video_out_f32 = reinterpret_cast<float*>(d.a.at(d.vo_off));
    d.fi.audio_out_f32 = reinterpret_cast<float*>(d.a.at(d.ao_off));
    d.fi.total_rows = s;
    d.fi.valid_rows = s;
    d.fi.main_video_rows = n_vid;
    d.fi.main_audio_rows = n_aud;
    d.fi.sizes = mp.sizes;
    d.fi.sigma = 0.6f;
    return d;
  };

  auto download_pair = [&](const auto& d) {
    std::vector<float> vo(d.vo_n), ao(d.ao_n);
    CUDA_CHECK(cudaMemcpyAsync(vo.data(), d.a.at(d.vo_off), vo.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(ao.data(), d.a.at(d.ao_off), ao.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    return std::pair{std::move(vo), std::move(ao)};
  };

  auto small_in = make_inputs(16, 8, 8);
  for (const auto& [name, ckpt] : live_ckpts) {
    Dit res_dit, str_dit;
    WeightLoadOptions lo_res{};
    res_dit.load(ckpt, lo_res, prof, stream);
    res_dit.set_cuda_graph(plan::CudaGraph::off);
    res_dit.forward(small_in.fi, stream);
    const auto [rv, ra] = download_pair(small_in);

    WeightLoadOptions lo_str{};
    lo_str.budget.allow_resident_weights = false;
    str_dit.load(ckpt, lo_str, prof, stream);
    str_dit.forward(small_in.fi, stream);
    const auto [sv, sa] = download_pair(small_in);

    double max_v = 0.0, max_a = 0.0;
    for (std::size_t i = 0; i < rv.size(); ++i) {
      require(std::isfinite(rv[i]) && std::isfinite(sv[i]), name + ": non-finite video output");
      max_v = std::max(max_v, std::fabs(double(rv[i]) - double(sv[i])));
    }
    for (std::size_t i = 0; i < ra.size(); ++i) {
      require(std::isfinite(ra[i]) && std::isfinite(sa[i]), name + ": non-finite audio output");
      max_a = std::max(max_a, std::fabs(double(ra[i]) - double(sa[i])));
    }
    require(max_v == 0.0 && max_a == 0.0,
            name + ": streamed merge_hold must be bit-exact vs resident (max_v=" + std::to_string(max_v) +
                ", max_a=" + std::to_string(max_a) + ")");
    res_dit.release_all();
    str_dit.release_all();
  }

  // 3. allow_w2_hoist true -> false -> true step-down, GraphKey recapture, note_once, and exact sm89 vs sm86 savings.
  {
    Config w2_cfg = cfg;
    w2_cfg.moe_experts = 32;
    w2_cfg.expert_intermediate = 512;
    validate(w2_cfg);
    const fs::path w4a8_big = build_mini_checkpoint(scratch / "i737_w2_hoist_asym_w4a8", w2_cfg, SynthKind::asym_w4a8);
    auto big_in = make_inputs(1408, 64, 64);  // s=1536 > k_min_moe_token_chunk=1024
    Dit dit;
    WeightLoadOptions lo{};
    dit.load(w4a8_big, lo, prof, stream);

    const std::size_t s_on = dit.measure_scratch_bytes(
        big_in.fi.total_rows, big_in.fi.valid_rows, big_in.fi.sizes, false, 0,
        ScratchConfig{.moe_chunk = 1024, .residency = ResidencyMode::all_resident, .allow_w2_hoist = true});
    const std::size_t s_off = dit.measure_scratch_bytes(
        big_in.fi.total_rows, big_in.fi.valid_rows, big_in.fi.sizes, false, 0,
        ScratchConfig{.moe_chunk = 1024, .residency = ResidencyMode::all_resident, .allow_w2_hoist = false});
    seppia::weights::MoeShape mshape{
        .hidden = w2_cfg.moe_d_head(),
        .inter = w2_cfg.expert_intermediate,
        .experts = w2_cfg.moe_experts,
        .top_k = w2_cfg.moe_top_k,
        .act = seppia::Activation::swiglu7,
    };
    const std::size_t expected_w2_b = kernels::moe::asym_w4a8_down_unpacked_bytes(mshape);
    if (prof.facts.l2 >= kernels::moe::k_w4a8_fused_min_l2_bytes) {
      require(s_on >= s_off + expected_w2_b,
              "sm89/high-L2 asym_w4a8 allow_w2_hoist=false must save at least asym_w4a8_down_unpacked_bytes");
    } else {
      require(s_on == s_off, "sm86/low-L2 asym_w4a8 allow_w2_hoist=false must report 0 B savings");
    }

    gpu::Stream graph_stream(true);
    dit.set_cuda_graph(plan::CudaGraph::on);
    dit.prepare_workspace(big_in.fi.total_rows, big_in.fi.valid_rows, big_in.fi.sizes, false, 0, 0,
                          WorkspacePlan{.moe_token_chunk = 1024, .allow_w2_hoist = true});
    gpu::sync_setup(stream);
    dit.forward(big_in.fi, graph_stream);
    gpu::sync_download(graph_stream);
    const auto [ref_v, ref_a] = download_pair(big_in);
    dit.forward(big_in.fi, graph_stream);
    gpu::sync_download(graph_stream);
    const auto [ref2_v, ref2_a] = download_pair(big_in);
    const int caps_after_on = dit.graph_captures();
    require(dit.allow_w2_hoist() && dit.last_graph_key().has_value() && dit.last_graph_key()->allow_w2_hoist,
            "initial graph capture must record allow_w2_hoist=true");

    auto rel_l2_vec = [](const std::vector<float>& a, const std::vector<float>& b) {
      double num = 0.0, den = 0.0;
      for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * double(b[i]);
      }
      return std::sqrt(num / std::max(den, 1e-12));
    };
    auto max_abs_vec = [](const std::vector<float>& a, const std::vector<float>& b) {
      double m = 0.0;
      for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
      return m;
    };
    std::printf("  allow_w2_hoist replay parity (1a vs 1b): max_v=%.3e max_a=%.3e rl2_v=%.3e rl2_a=%.3e\n",
                max_abs_vec(ref2_v, ref_v), max_abs_vec(ref2_a, ref_a), rel_l2_vec(ref2_v, ref_v),
                rel_l2_vec(ref2_a, ref_a));

    {
      perf::RunScope run_scope;
      dit.prepare_workspace(big_in.fi.total_rows, big_in.fi.valid_rows, big_in.fi.sizes, false, 0, 0,
                            WorkspacePlan{.moe_token_chunk = 1024, .allow_w2_hoist = false});
      require(!dit.allow_w2_hoist(), "prepare_workspace must apply allow_w2_hoist=false");
      require(perf::state().snapshot().note_count("magi2_w2_hoist_off") == 1u,
              "allow_w2_hoist=false must latch magi2_w2_hoist_off note once");
      dit.forward(big_in.fi, graph_stream);
      gpu::sync_download(graph_stream);
      const auto [off_v, off_a] = download_pair(big_in);
      require(dit.graph_captures() == caps_after_on + 1 && dit.last_graph_key().has_value() &&
                  !dit.last_graph_key()->allow_w2_hoist,
              "allow_w2_hoist flip must invalidate and recapture CUDA Graph");
      require(rel_l2_vec(off_v, ref_v) <= 5e-3 && rel_l2_vec(off_a, ref_a) <= 5e-3,
              "allow_w2_hoist=false direct_w4_down output must match hoisted path within rel_l2 <= 5e-3");
    }

    dit.prepare_workspace(big_in.fi.total_rows, big_in.fi.valid_rows, big_in.fi.sizes, false, 0, 0,
                          WorkspacePlan{.moe_token_chunk = 1024, .allow_w2_hoist = true});
    require(dit.allow_w2_hoist(), "warm restore must re-enable allow_w2_hoist=true");
    dit.forward(big_in.fi, graph_stream);
    gpu::sync_download(graph_stream);
    const auto [restored_v, restored_a] = download_pair(big_in);
    require(dit.graph_captures() == caps_after_on + 2 && dit.last_graph_key().has_value() &&
                dit.last_graph_key()->allow_w2_hoist,
            "restoring allow_w2_hoist=true must recapture CUDA Graph");
    const double rest_mv = max_abs_vec(restored_v, ref_v);
    const double rest_ma = max_abs_vec(restored_a, ref_a);
    const double rest_rv = rel_l2_vec(restored_v, ref_v);
    const double rest_ra = rel_l2_vec(restored_a, ref_a);
    const double rep_rv = rel_l2_vec(ref2_v, ref_v);
    const double rep_ra = rel_l2_vec(ref2_a, ref_a);
    require(rest_rv <= std::max(1e-4, 4.0 * rep_rv) && rest_ra <= std::max(1e-4, 4.0 * rep_ra) &&
                rest_rv <= 5e-3 && rest_ra <= 5e-3,
            "restored allow_w2_hoist=true mismatch vs initial (max_v=" + std::to_string(rest_mv) +
                ", max_a=" + std::to_string(rest_ma) + ", rl2_v=" + std::to_string(rest_rv) +
                ", rl2_a=" + std::to_string(rest_ra) + ")");
    std::printf("  allow_w2_hoist restore parity: max_v=%.3e max_a=%.3e rl2_v=%.3e rl2_a=%.3e\n", rest_mv, rest_ma,
                rest_rv, rest_ra);
    dit.release_all();
  }
  std::printf("PASS Issue #737 all-quant merge_linear_span + streamed parity + allow_w2_hoist step-down/restore\n");
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("magi2_dit_weights_and_quantize_test", [&] {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
      std::printf("SKIP magi2_dit_weights_and_quantize_test: no CUDA device\n");
      std::exit(77);
    }
    CUDA_CHECK(cudaSetDevice(0));
    gpu::Stream stream;
    if (argc == 3 && std::string_view(argv[1]) == "--real-rba-shard-parity") {
      run_real_rba_shard_parity(argv[2], stream);
      return;
    }
    const check::ScratchDir tmp("magi2_dit_weights_quant");
    const Config cfg = make_mini_config();
    const fs::path exl3_ckpt = build_mini_checkpoint(tmp.dir / "ckpt_exl3", cfg, SynthKind::exl3_moe);
    if (argc == 2 && std::string_view(argv[1]) == "--exl3-moe-only") {
      test_exl3_moe_all_tiers_parity_and_mcg_gate(exl3_ckpt, cfg, tmp.dir, stream);
      return;
    }

    const fs::path bf16_ckpt = build_mini_checkpoint(tmp.dir / "ckpt_bf16", cfg, SynthKind::bf16);
    const fs::path w4a8_ckpt = build_mini_checkpoint(tmp.dir / "ckpt_w4a8", cfg, SynthKind::asym_w4a8);
    const fs::path comfy_nv_ckpt = build_mini_checkpoint(tmp.dir / "ckpt_comfy_nvfp4", cfg, SynthKind::comfy_nvfp4);
    Config cfg_rba = cfg;
    cfg_rba.moe_heads = 4;
    cfg_rba.split_merge_intermediate = 4 * cfg.moe_d_head();
    validate(cfg_rba);
    const fs::path rba_nv_ckpt = build_mini_checkpoint(tmp.dir / "ckpt_rba_nvfp4", cfg_rba, SynthKind::rba_nvfp4, 2);
    const fs::path w4a4_ckpt = build_mini_checkpoint(tmp.dir / "ckpt_convrot_w4a4", cfg, SynthKind::convrot_w4a4);

    test_tiers_spillover_rebudget_and_lifecycle(bf16_ckpt, stream);
    test_allquant_bindings(w4a8_ckpt, exl3_ckpt, stream);
    test_real_w4a8_shards_metadata();
    test_quantize_roundtrip_and_hessian(bf16_ckpt, cfg, tmp.dir, stream);
    test_nvfp4_post_upload_gpu_ops(stream);
    test_tier2_zero_ram_nvfp4_streaming(comfy_nv_ckpt, rba_nv_ckpt, stream);
    test_convrot_w4a4_dense_and_moe_oracle(w4a4_ckpt, cfg, stream);
    test_exl3_moe_all_tiers_parity_and_mcg_gate(exl3_ckpt, cfg, tmp.dir, stream);
    test_issue_737_merge_linear_span_and_w2_hoist(tmp.dir, stream);
  });
}
