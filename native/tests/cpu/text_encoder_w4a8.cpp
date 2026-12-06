#include "check.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/qwen3vl/qwen3vl.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace h3;
namespace te = h3::text_encoder;
namespace fs = std::filesystem;
using check::require;

void check_slot_layout_and_views() {
  const std::size_t i8_bytes = te::layer_slot_bytes(te::WeightPrecision::int8);
  const std::size_t w4_bytes = te::layer_slot_bytes(te::WeightPrecision::int4);
  const std::size_t g256_r0 = te::layer_slot_bytes(te::WeightPrecision::w4a8, 256, 0, true);
  const std::size_t g256_r32 = te::layer_slot_bytes(te::WeightPrecision::w4a8, 256, 32, true);
  const std::size_t g128_r32 = te::layer_slot_bytes(te::WeightPrecision::w4a8, 128, 32, true);
  require(g256_r0 < g256_r32 && g256_r32 < g128_r32, "W4A8 slot bytes must grow with rank and finer group size");
  require(g128_r32 < w4_bytes && w4_bytes < i8_bytes, "W4A8 slot bytes must stay below W4A16 and INT8");

  std::vector<std::byte> dummy(g256_r32);
  const te::LayerW4A8 l = te::layer_w4a8_at(dummy.data(), 256, 32, true);
  require(l.qkv.rows == te::qkv_rows && l.qkv.cols == te::hidden && l.qkv.group_size == 256 && l.qkv.rank == 32,
          "qkv W4A8 view mismatch");
  require(l.o.rows == te::hidden && l.o.cols == te::q_heads * te::head_dim, "o W4A8 view mismatch");
  require(l.gate_up.rows == 2 * te::ffn && l.gate_up.cols == te::hidden, "gate_up W4A8 view mismatch");
  require(l.down.rows == te::hidden && l.down.cols == te::ffn, "down W4A8 view mismatch");
  require(l.qkv.codes != nullptr && l.qkv.w_scale != nullptr && l.qkv.lora_up != nullptr &&
              l.qkv.lora_down != nullptr && l.qkv.smooth_scale != nullptr,
          "W4A8 r=32 smooth pointers must be populated");
  require(l.ln1 != nullptr && l.ln2 != nullptr && l.q_norm != nullptr && l.k_norm != nullptr,
          "W4A8 norm pointers must be populated");

  const te::LayerW4A8 l0 = te::layer_w4a8_at(dummy.data(), 256, 0, false);
  require(l0.qkv.rank == 0 && l0.qkv.lora_up == nullptr && l0.qkv.lora_down == nullptr &&
              l0.qkv.smooth_scale == nullptr,
          "W4A8 r=0 no-smooth optional pointers must be null");

  const std::size_t vram_w4a8 = te::estimate_vram_bytes(te::WeightPrecision::w4a8, 512, 0, 0, 0, false);
  const std::size_t vram_w4a16 = te::estimate_vram_bytes(te::WeightPrecision::int4, 512, 0, 0, 0, false);
  const std::size_t vram_i8 = te::estimate_vram_bytes(te::WeightPrecision::int8, 512, 0, 0, 0, false);
  require(vram_w4a8 < vram_w4a16 && vram_w4a8 < vram_i8,
          "W4A8 VRAM estimate must beat both W4A16 (unpack scratch) and INT8");
  std::printf("  slot_mb: int8=%.2f w4a16=%.2f w4a8(g256,r0)=%.2f w4a8(g256,r32)=%.2f w4a8(g128,r32)=%.2f\n",
              double(i8_bytes) / 1048576.0, double(w4_bytes) / 1048576.0, double(g256_r0) / 1048576.0,
              double(g256_r32) / 1048576.0, double(g128_r32) / 1048576.0);
}

void check_checkpoint_detection() {
  const fs::path dir = fs::temp_directory_path() / "h3_test_qwen3vl_w4a8_detect";
  fs::create_directories(dir);
  const fs::path i8_path = dir / "mock_i8.safetensors";
  const fs::path w4_path = dir / "mock_w4.safetensors";

  const std::vector<std::uint8_t> small(64, 0);
  const TensorView tv_bf16{Dtype::bf16, {4}, reinterpret_cast<const std::byte*>(small.data()), 8};
  const TensorView tv_u8{Dtype::u8, {4}, reinterpret_cast<const std::byte*>(small.data()), 4};
  const TensorView tv_f16{Dtype::f16, {4}, reinterpret_cast<const std::byte*>(small.data()), 8};

  {
    const std::vector<std::pair<std::string, TensorView>> tensors = {
        {"model.embed_tokens.weight", tv_bf16},
        {"model.layers.0.input_layernorm.weight", tv_bf16},
        {"visual.patch_embed.proj.weight", tv_bf16},
    };
    write_safetensors(i8_path, tensors);
    const Safetensors st(i8_path);
    require(te::is_qwen3vl_checkpoint(st), "INT8 mock must detect as Qwen3-VL");
    require(!te::is_w4a8_checkpoint(st), "INT8 mock must not detect as W4A8");
  }
  {
    const std::vector<std::pair<std::string, TensorView>> tensors = {
        {"model.embed_tokens.weight", tv_u8},
        {"model.layers.0.input_layernorm.weight", tv_bf16},
        {"visual.patch_embed.proj.weight", tv_bf16},
        {"model.layers.0.self_attn.qkv_proj.q_weight", tv_u8},
        {"model.layers.0.self_attn.qkv_proj.w_scale", tv_f16},
    };
    write_safetensors(w4_path, tensors);
    const Safetensors st(w4_path);
    require(te::is_qwen3vl_checkpoint(st), "W4A8 mock must detect as Qwen3-VL");
    require(te::is_w4a8_checkpoint(st), "W4A8 mock must detect as W4A8");
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
}

void check_embed_i8_scale_shapes_and_auto_pick() {
  const fs::path dir = fs::temp_directory_path() / "h3_test_qwen3vl_embed_scale";
  fs::create_directories(dir / "text_encoders");

  const auto touch = [](const fs::path& p) {
    std::ofstream f(p, std::ios::binary);
    f << "x";
  };
  require(engine::find_default_text_encoder(dir) == engine::k_text_int8_file,
          "empty models dir must fall back to INT8 filename");
  const fs::path i8_file = dir / "text_encoders" / engine::k_text_int8_file;
  touch(i8_file);
  require(engine::find_default_text_encoder(dir) == i8_file, "INT8-only models dir must pick INT8");
  const fs::path w4_file = dir / "text_encoders" / engine::k_text_w4a8_file;
  touch(w4_file);
  require(engine::find_default_text_encoder(dir) == w4_file, "installed W4A8 must take priority over INT8");

  const fs::path root_tela = dir / "root_tela";
  const fs::path root_comfy = dir / "root_comfy";
  fs::create_directories(root_tela / "text_encoders");
  fs::create_directories(root_comfy / "text_encoders");
  const parse::ModelRoot roots[2] = {{root_tela, "tela"}, {root_comfy, "comfyui"}};
  const fs::path tela_i8 = root_tela / "text_encoders" / engine::k_text_int8_file;
  const fs::path comfy_w4 = root_comfy / "text_encoders" / engine::k_text_w4a8_file;
  const fs::path tela_w4 = root_tela / "text_encoders" / engine::k_text_w4a8_file;
  touch(tela_i8);
  require(engine::find_default_text_encoder(roots) == tela_i8, "multi-root INT8-only must pick tela root");
  touch(comfy_w4);
  require(engine::find_default_text_encoder(roots) == comfy_w4, "W4A8 in comfyui root must beat INT8 in tela root");
  touch(tela_w4);
  require(engine::find_default_text_encoder(roots) == tela_w4, "W4A8 in tela root must beat W4A8 in comfyui root");

  const fs::path tok_dir = check::repo("native/assets/qwen2-tokenizer");
  const std::vector<std::int8_t> embed_codes(std::size_t(4) * te::hidden, 10);
  const float scalar_scale = 0.05f;
  const std::vector<float> row_scales = {0.01f, 0.02f, 0.03f, 0.04f};
  const std::vector<float> bad_scales = {0.01f, 0.02f};

  auto write_embed_only = [&](const fs::path& p, const std::vector<std::int64_t>& scale_shape, const float* scale_ptr,
                              std::size_t scale_count) {
    const std::vector<std::pair<std::string, TensorView>> tensors = {
        {"model.embed_tokens.weight",
         {Dtype::i8, {4, te::hidden}, reinterpret_cast<const std::byte*>(embed_codes.data()), embed_codes.size()}},
        {"model.embed_tokens.weight_scale",
         {Dtype::f32, scale_shape, reinterpret_cast<const std::byte*>(scale_ptr), scale_count * sizeof(float)}},
    };
    write_safetensors(p, tensors);
  };

  const fs::path scalar_0d = dir / "embed_scalar_0d.safetensors";
  const fs::path scalar_1d = dir / "embed_scalar_1d.safetensors";
  const fs::path per_row = dir / "embed_per_row.safetensors";
  const fs::path bad_row = dir / "embed_bad_scale.safetensors";
  write_embed_only(scalar_0d, {}, &scalar_scale, 1);
  write_embed_only(scalar_1d, {1}, &scalar_scale, 1);
  write_embed_only(per_row, {4, 1}, row_scales.data(), row_scales.size());
  write_embed_only(bad_row, {2, 1}, bad_scales.data(), bad_scales.size());

  const auto expect_past_embed = [&](const fs::path& p, const char* label) {
    const std::string err = check::error_of([&] { (void)te::open(p, tok_dir, te::WeightPrecision::int8); });
    require(!err.empty(), std::string(label) + ": incomplete checkpoint must still fail downstream");
    require(err.find("embed_tokens") == std::string::npos,
            std::string(label) + ": valid INT8 embed_tokens rejected: " + err);
  };
  expect_past_embed(scalar_0d, "scalar [] scale");
  expect_past_embed(scalar_1d, "scalar [1] scale");
  expect_past_embed(per_row, "per-row [vocab, 1] scale");

  const std::string bad_err = check::error_of([&] { (void)te::open(bad_row, tok_dir, te::WeightPrecision::int8); });
  require(bad_err.find("embed_tokens.weight_scale") != std::string::npos,
          "mismatched embed_tokens.weight_scale must fail validation, got: " + bad_err);

  std::error_code ec;
  fs::remove_all(dir, ec);
}

}

int main() {
  return check::run("text_encoder_w4a8", [] {
    check_slot_layout_and_views();
    check_checkpoint_detection();
    check_embed_i8_scale_shapes_and_auto_pick();
  });
}
