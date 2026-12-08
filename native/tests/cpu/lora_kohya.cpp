#include "check.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/h3/lora_policy.h"
#include "models/h3/dit.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace h3;
namespace fs = std::filesystem;

struct TensorBuf {
  std::string name;
  Dtype dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::byte> bytes;
};

void write_tensors(const fs::path& path, const std::vector<TensorBuf>& bufs) {
  std::vector<std::pair<std::string, TensorView>> views;
  views.reserve(bufs.size());
  for (const auto& b : bufs)
    views.push_back({b.name, TensorView{b.dtype, b.shape, b.bytes.data(), b.bytes.size()}});
  write_safetensors(path, views);
}

void add_bf16(std::vector<TensorBuf>& out, const std::string& name, std::int64_t r, std::int64_t c) {
  out.push_back({name, Dtype::bf16, {r, c}, std::vector<std::byte>(std::size_t(r) * std::size_t(c) * 2)});
}

void add_f16_halves(std::vector<TensorBuf>& out, const std::string& name, std::int64_t r, std::int64_t c,
                    float top_val, float bot_val) {
  std::vector<__half> vals(std::size_t(r) * std::size_t(c));
  const std::size_t half = std::size_t(r / 2) * std::size_t(c);
  std::fill(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(half), __float2half(top_val));
  std::fill(vals.begin() + static_cast<std::ptrdiff_t>(half), vals.end(), __float2half(bot_val));
  std::vector<std::byte> raw(vals.size() * sizeof(__half));
  std::memcpy(raw.data(), vals.data(), raw.size());
  out.push_back({name, Dtype::f16, {r, c}, std::move(raw)});
}

void add_alpha_f32(std::vector<TensorBuf>& out, const std::string& name, float value, bool scalar = true) {
  std::vector<std::byte> b(sizeof(float));
  std::memcpy(b.data(), &value, sizeof(float));
  out.push_back({name, Dtype::f32, scalar ? std::vector<std::int64_t>{} : std::vector<std::int64_t>{1}, std::move(b)});
}

std::size_t expected_pair_bytes(std::int64_t rows, std::int64_t cols, std::int64_t rank) {
  return round_up(std::size_t(rank) * std::size_t(cols) * 2, std::size_t(256)) +
         round_up(std::size_t(rows) * std::size_t(rank) * 2, std::size_t(256));
}

}

int main() {
  return check::run("lora_kohya", [] {
    using check::require;
    const check::ScratchDir tmp("lora_kohya");
    const std::vector<lora::Linear> linears = model::linears();

    const fs::path kohya_path = tmp.dir / "instapic_kohya.safetensors";
    {
      constexpr std::int64_t r = 16;
      std::vector<TensorBuf> bufs;
      add_bf16(bufs, "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight", r, 5376);
      add_bf16(bufs, "lora_unet_blocks_0_attn_qkv_proj.lora_up.weight", 21504, r);
      add_alpha_f32(bufs, "lora_unet_blocks_0_attn_qkv_proj.alpha", 16.0f, true);
      add_bf16(bufs, "lora_unet_blocks_0_attn_out_proj.lora_down.weight", r, 7168);
      add_bf16(bufs, "lora_unet_blocks_0_attn_out_proj.lora_up.weight", 5376, r);
      add_alpha_f32(bufs, "lora_unet_blocks_0_attn_out_proj.alpha", 8.0f, false);
      add_bf16(bufs, "lora_unet_blocks_49_mlp_fc1.lora_down.weight", r, 5376);
      add_bf16(bufs, "lora_unet_blocks_49_mlp_fc1.lora_up.weight", 28672, r);
      add_bf16(bufs, "lora_unet_blocks_49_mlp_fc2.lora_down.weight", r, 14336);
      add_bf16(bufs, "lora_unet_blocks_49_mlp_fc2.lora_up.weight", 5376, r);
      add_bf16(bufs, "lora_unet_token_refiner_blocks_1_attn_qkv_proj.lora_down.weight", r, 5376);
      add_bf16(bufs, "lora_unet_token_refiner_blocks_1_attn_qkv_proj.lora_up.weight", 21504, r);
      add_alpha_f32(bufs, "lora_unet_token_refiner_blocks_1_attn_qkv_proj.alpha", 16.0f, true);
      write_tensors(kohya_path, bufs);

      const std::vector<lora::File> files = {{kohya_path, 0.8f, lora::Apply::branch}};
      const lora::Stack stack = lora::open(files, linears, model::lora_policy());
      require(lora::factor_bytes(stack, lora::Apply::branch, "diffusion_model.blocks.0.attn.qkv_proj") ==
                  expected_pair_bytes(21504, 5376, r),
              "Kohya blocks.0.attn.qkv_proj factor_bytes");
      require(lora::factor_bytes(stack, lora::Apply::branch, "diffusion_model.blocks.0.attn.out_proj") ==
                  expected_pair_bytes(5376, 7168, r),
              "Kohya blocks.0.attn.out_proj factor_bytes");
      require(lora::factor_bytes(stack, lora::Apply::branch, "diffusion_model.blocks.49.mlp.fc1") ==
                  expected_pair_bytes(28672, 5376, r),
              "Kohya blocks.49.mlp.fc1 factor_bytes");
      require(lora::factor_bytes(stack, lora::Apply::branch, "diffusion_model.blocks.49.mlp.fc2") ==
                  expected_pair_bytes(5376, 14336, r),
              "Kohya blocks.49.mlp.fc2 factor_bytes");
      require(lora::factor_bytes(stack, lora::Apply::branch, "diffusion_model.token_refiner.blocks.1.attn.qkv_proj") ==
                  expected_pair_bytes(21504, 5376, r),
              "Kohya token_refiner.blocks.1.attn.qkv_proj factor_bytes");
      require(lora::factor_bytes(stack, lora::Apply::branch, "diffusion_model.blocks.1.attn.qkv_proj") == 0,
              "unpatched block must report 0 bytes");
      require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.qkv_proj") == 0,
              "wrong Apply mode must report 0 bytes");
    }

    const fs::path diffusers_path = tmp.dir / "diffusers.safetensors";
    {
      constexpr std::int64_t r_diff = 8;
      std::vector<TensorBuf> bufs;
      add_bf16(bufs, "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight", r_diff, 5376);
      add_bf16(bufs, "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight", 21504, r_diff);
      write_tensors(diffusers_path, bufs);

      const std::vector<lora::File> files = {
          {diffusers_path, 1.0f, lora::Apply::fold},
          {kohya_path, 0.5f, lora::Apply::fold},
      };
      const lora::Stack stack = lora::open(files, linears, model::lora_policy());
      require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.qkv_proj") ==
                  expected_pair_bytes(21504, 5376, r_diff) + expected_pair_bytes(21504, 5376, 16),
              "mixed Diffusers + Kohya stack sums factor_bytes");
    }

    {
      const fs::path bad_key = tmp.dir / "bad_key.safetensors";
      std::vector<TensorBuf> bufs;
      add_bf16(bufs, "lora_unet_blocks_99_attn_qkv_proj.lora_down.weight", 8, 5376);
      add_bf16(bufs, "lora_unet_blocks_99_attn_qkv_proj.lora_up.weight", 21504, 8);
      write_tensors(bad_key, bufs);
      const std::string err = check::error_of([&] {
        const std::vector<lora::File> f = {{bad_key, 1.0f, lora::Apply::fold}};
        (void)lora::open(f, linears, model::lora_policy());
      });
      require(err.find("names no linear") != std::string::npos, "unknown Kohya block must throw, got: " + err);
    }
    {
      const fs::path bad_shape = tmp.dir / "bad_shape.safetensors";
      std::vector<TensorBuf> bufs;
      add_bf16(bufs, "lora_unet_blocks_0_mlp_fc2.lora_down.weight", 8, 5376);
      add_bf16(bufs, "lora_unet_blocks_0_mlp_fc2.lora_up.weight", 5376, 8);
      write_tensors(bad_shape, bufs);
      const std::string err = check::error_of([&] {
        const std::vector<lora::File> f = {{bad_shape, 1.0f, lora::Apply::fold}};
        (void)lora::open(f, linears, model::lora_policy());
      });
      require(err.find("14336") != std::string::npos, "mismatched Kohya shape must throw, got: " + err);
    }
    {
      const fs::path missing_up = tmp.dir / "missing_up.safetensors";
      std::vector<TensorBuf> bufs;
      add_bf16(bufs, "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight", 8, 5376);
      write_tensors(missing_up, bufs);
      const std::string err = check::error_of([&] {
        const std::vector<lora::File> f = {{missing_up, 1.0f, lora::Apply::fold}};
        (void)lora::open(f, linears, model::lora_policy());
      });
      require(err.find(".lora_up.weight") != std::string::npos, "missing lora_up must throw, got: " + err);
    }
    {
      const fs::path orphan_alpha = tmp.dir / "orphan_alpha.safetensors";
      std::vector<TensorBuf> bufs;
      add_alpha_f32(bufs, "lora_unet_blocks_0_attn_qkv_proj.alpha", 16.0f, true);
      write_tensors(orphan_alpha, bufs);
      const std::string err = check::error_of([&] {
        const std::vector<lora::File> f = {{orphan_alpha, 1.0f, lora::Apply::fold}};
        (void)lora::open(f, linears, model::lora_policy());
      });
      require(err.find("has no lora_A or lora_down") != std::string::npos, "orphan alpha must throw, got: " + err);
    }

    {
      const fs::path diff_pih3 = tmp.dir / "pih3_diffusers.safetensors";
      constexpr std::int64_t r = 8;
      std::vector<TensorBuf> bufs;
      add_f16_halves(bufs, "transformer_blocks.0.attn.to_out.0.lora_A.weight", r, 7168, 1.f, 1.f);
      add_f16_halves(bufs, "transformer_blocks.0.attn.to_out.0.lora_B.weight", 5376, r, 1.5f, -2.5f);
      add_f16_halves(bufs, "transformer_blocks.0.ff.net.0.proj.lora_A.weight", r, 5376, 0.25f, 0.5f);
      add_f16_halves(bufs, "transformer_blocks.0.ff.net.0.proj.lora_B.weight", 28672, r, 1.25f, -3.5f);
      add_f16_halves(bufs, "transformer_blocks.0.ff.net.2.lora_A.weight", r, 14336, 1.f, 1.f);
      add_f16_halves(bufs, "transformer_blocks.0.ff.net.2.lora_B.weight", 5376, r, 2.f, 4.f);
      add_alpha_f32(bufs, "transformer_blocks.0.ff.net.2.alpha", 4.f, true);
      add_f16_halves(bufs, "transformer.transformer_blocks.49.attn.to_qkv.lora_A.weight", r, 5376, 1.f, 1.f);
      add_f16_halves(bufs, "transformer.transformer_blocks.49.attn.to_qkv.lora_B.weight", 21504, r, 1.f, 1.f);
      add_f16_halves(bufs, "token_refiner.refiner_blocks.1.ff.net.0.proj.lora_A.weight", r, 5376, 1.f, 1.f);
      add_f16_halves(bufs, "token_refiner.refiner_blocks.1.ff.net.0.proj.lora_B.weight", 28672, r, 2.f, -6.f);
      add_f16_halves(bufs, "context_embedder.lora_A.weight", r, 5120, 1.f, 1.f);
      add_f16_halves(bufs, "context_embedder.lora_B.weight", 5376, r, 1.f, 1.f);
      write_tensors(diff_pih3, bufs);

      const std::vector<lora::File> files = {{diff_pih3, 0.75f, lora::Apply::fold}};
      const lora::Stack stack = lora::open(files, linears, model::lora_policy());
      require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj") ==
                  expected_pair_bytes(5376, 7168, r),
              "Diffusers to_out.0 factor_bytes");
      require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.mlp.fc1") ==
                  expected_pair_bytes(28672, 5376, r),
              "Diffusers ff.net.0.proj factor_bytes");
      require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.49.attn.qkv_proj") ==
                  expected_pair_bytes(21504, 5376, r),
              "transformer. prefixed to_qkv factor_bytes");
      require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.condition_proj") ==
                  expected_pair_bytes(5376, 5120, r),
              "Diffusers context_embedder maps to condition_proj");

      const auto out_f = lora::read_host(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj");
      require(out_f.size() == 1 && std::fabs(out_f[0].scale - 0.75f) < 1e-6f,
              "missing .alpha defaults to rank (scale = strength * 1.0)");
      require(std::fabs(__bfloat162float(out_f[0].b[0]) - 1.5f) < 1e-3f &&
                  std::fabs(__bfloat162float(out_f[0].b.back()) - (-2.5f)) < 1e-3f,
              "to_out.0 lora_B rows must not be swapped");

      const auto fc1_f = lora::read_host(stack, lora::Apply::fold, "diffusion_model.blocks.0.mlp.fc1");
      require(fc1_f.size() == 1 && std::fabs(fc1_f[0].scale - 0.75f) < 1e-6f, "ff.net.0.proj scale");
      require(std::fabs(__bfloat162float(fc1_f[0].a[0]) - 0.25f) < 1e-3f &&
                  std::fabs(__bfloat162float(fc1_f[0].a.back()) - 0.5f) < 1e-3f,
              "ff.net.0.proj lora_A must not be swapped");
      require(std::fabs(__bfloat162float(fc1_f[0].b[0]) - (-3.5f)) < 1e-3f &&
                  std::fabs(__bfloat162float(fc1_f[0].b[std::size_t(14335) * r]) - (-3.5f)) < 1e-3f &&
                  std::fabs(__bfloat162float(fc1_f[0].b[std::size_t(14336) * r]) - 1.25f) < 1e-3f &&
                  std::fabs(__bfloat162float(fc1_f[0].b.back()) - 1.25f) < 1e-3f,
              "ff.net.0.proj lora_B must swap SwiGLU halves [0..14335] <-> [14336..28671]");

      const auto fc2_f = lora::read_host(stack, lora::Apply::fold, "diffusion_model.blocks.0.mlp.fc2");
      require(fc2_f.size() == 1 && std::fabs(fc2_f[0].scale - (0.75f * 4.f / 8.f)) < 1e-6f,
              "explicit .alpha scales as strength * alpha / rank");

      const auto ref_fc1 = lora::read_host(stack, lora::Apply::fold, "diffusion_model.token_refiner.blocks.1.mlp.fc1");
      require(ref_fc1.size() == 1 && std::fabs(__bfloat162float(ref_fc1[0].b[0]) - (-6.f)) < 1e-3f &&
                  std::fabs(__bfloat162float(ref_fc1[0].b.back()) - 2.f) < 1e-3f,
              "token_refiner.refiner_blocks ff.net.0.proj lora_B swaps SwiGLU halves");

      const fs::path comfy_fc1 = tmp.dir / "comfy_fc1.safetensors";
      std::vector<TensorBuf> cbufs;
      add_f16_halves(cbufs, "blocks.0.mlp.fc1.lora_A.weight", r, 5376, 1.f, 1.f);
      add_f16_halves(cbufs, "blocks.0.mlp.fc1.lora_B.weight", 28672, r, 1.25f, -3.5f);
      write_tensors(comfy_fc1, cbufs);
      const lora::Stack cstack = lora::open(std::vector<lora::File>{{comfy_fc1, 1.f, lora::Apply::fold}}, linears, model::lora_policy());
      const auto cfc1 = lora::read_host(cstack, lora::Apply::fold, "diffusion_model.blocks.0.mlp.fc1");
      require(cfc1.size() == 1 && std::fabs(__bfloat162float(cfc1[0].b[0]) - 1.25f) < 1e-3f &&
                  std::fabs(__bfloat162float(cfc1[0].b.back()) - (-3.5f)) < 1e-3f,
              "ComfyUI blocks.0.mlp.fc1 lora_B must NOT swap halves");
    }

    {
      const fs::path blocks_only = tmp.dir / "blocks_only_branch.safetensors";
      constexpr std::int64_t r = 8;
      std::vector<TensorBuf> bufs;
      for (int blk : {0, 12, 49}) {
        const std::string pfx = "diffusion_model.blocks." + std::to_string(blk) + ".attn.out_proj";
        add_bf16(bufs, pfx + ".lora_A.weight", r, 7168);
        add_bf16(bufs, pfx + ".lora_B.weight", 5376, r);
      }
      write_tensors(blocks_only, bufs);

      const lora::Stack bstack =
          lora::open(std::vector<lora::File>{{blocks_only, 0.9f, lora::Apply::branch}}, linears, model::lora_policy());
      for (int blk : {0, 12, 49}) {
        const std::string k = "diffusion_model.blocks." + std::to_string(blk) + ".attn.out_proj";
        require(lora::factor_bytes(bstack, lora::Apply::branch, k) == expected_pair_bytes(5376, 7168, r),
                "blocks-only :branch LoRA must report exact factor_bytes for patched block " + std::to_string(blk));
      }
      for (const lora::Linear& lin : linears) {
        if (lin.key.find("diffusion_model.blocks.") != 0) {
          require(lora::factor_bytes(bstack, lora::Apply::branch, lin.key) == 0,
                  "blocks-only :branch LoRA must have 0 bytes on non-block key " + lin.key);
        }
      }
    }
  });
}
