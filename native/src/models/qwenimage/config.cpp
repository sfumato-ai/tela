#include "models/qwenimage/config.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace tela::qwenimage {

namespace {

std::string block_key(int index, std::string_view leaf) {
  return "transformer_blocks." + std::to_string(index) + "." + std::string(leaf);
}

[[noreturn]] void refuse(const Safetensors& st, const std::string& what) {
  throw std::runtime_error(st.path().string() + ": " + what);
}

std::int64_t dim_of(const Safetensors& st, const std::string& name, int rank, int axis) {
  if (!st.has(name)) refuse(st, "missing " + name);
  const TensorView& t = st.at(name);
  if (int(t.shape.size()) != rank)
    refuse(st, name + " must be rank " + std::to_string(rank) + ", got rank " +
                   std::to_string(t.shape.size()));
  return t.shape[axis];
}

void verify_block(const Safetensors& st, const Config& cfg, int index) {
  const std::int64_t square = cfg.q_dim();
  const std::int64_t hidden = cfg.hidden;
  for (std::string_view leaf :
       {"attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "attn.to_out.0.weight"})
    expect_float(st, block_key(index, leaf), {square, hidden});
  for (std::string_view leaf : {"attn.norm_q.weight", "attn.norm_k.weight"})
    expect_float(st, block_key(index, leaf), {cfg.head_dim});
  expect_float(st, block_key(index, "img_mlp.gate_up.weight"), {2 * std::int64_t(cfg.ffn), hidden});
  expect_float(st, block_key(index, "img_mlp.out.weight"), {hidden, cfg.ffn});
}

void verify_dims(const Safetensors& st, const Config& cfg) {
  if (cfg.blocks <= 0) refuse(st, "no transformer_blocks found");
  if (cfg.hidden <= 0 || cfg.hidden % 256 != 0)
    refuse(st, "hidden must be a positive multiple of 256, got " + std::to_string(cfg.hidden));
  if (cfg.head_dim != k_head_dim)
    refuse(st, "unsupported head_dim " + std::to_string(cfg.head_dim) + " (expected " +
                   std::to_string(k_head_dim) + ")");
  if (cfg.heads <= 0 || cfg.heads * cfg.head_dim != cfg.hidden)
    refuse(st, "heads * head_dim must equal hidden, got " + std::to_string(cfg.heads) + " * " +
                   std::to_string(cfg.head_dim) + " vs " + std::to_string(cfg.hidden));
  if (cfg.ffn <= 0 || cfg.ffn % 8 != 0)
    refuse(st, "ffn must be a positive multiple of 8, got " + std::to_string(cfg.ffn));
  if (cfg.latent_channels <= 0 || cfg.patch_size <= 0)
    refuse(st, "latent_channels and patch_size must be positive");
  if (cfg.context_dim <= 0 || cfg.context_dim % 256 != 0)
    refuse(st, "context_dim must be a positive multiple of 256, got " + std::to_string(cfg.context_dim));
  if (cfg.rope_axes[0] + cfg.rope_axes[1] + cfg.rope_axes[2] != cfg.head_dim)
    refuse(st, "rope_axes must sum to head_dim (" + std::to_string(cfg.head_dim) + ")");
  for (int axis : cfg.rope_axes)
    if (axis <= 0 || axis % 2 != 0) refuse(st, "every rope axis must be positive and even");
}

void verify_tensors(const Safetensors& st, const Config& cfg) {
  const std::int64_t hidden = cfg.hidden;
  expect_float(st, "img_in.weight", {hidden, cfg.patch_elems()});
  expect_float(st, "proj_out.weight", {cfg.patch_elems(), hidden});
  expect_float(st, "modulation.1.weight", {cfg.mod_rows(), hidden});
  expect_float(st, "txt_in.in_layer.weight", {hidden, cfg.context_dim});
  expect_float(st, "txt_in.out_layer.weight", {hidden, hidden});
  expect_float(st, "txt_in.text_norm.weight", {cfg.context_dim});
  expect_float(st, "norm_out.linear.weight", {hidden, hidden});
  expect_float(st, "time_text_embed.timestep_embedder.linear_1.weight", {hidden, k_timestep_dim});
  expect_float(st, "time_text_embed.timestep_embedder.linear_2.weight", {hidden, hidden});
  for (int i = 0; i < cfg.blocks; ++i) verify_block(st, cfg, i);
}

}

bool is_qwenimage_checkpoint(const Safetensors& st) {
  return st.has("img_in.weight") && st.has("proj_out.weight") && st.has("modulation.1.weight") &&
         st.has(block_key(0, "attn.to_q.weight")) && st.has(block_key(0, "img_mlp.gate_up.weight"));
}

Config Config::load(const Safetensors& st) {
  if (!is_qwenimage_checkpoint(st)) refuse(st, "not a Qwen-Image checkpoint");

  Config cfg{};
  while (st.has(block_key(cfg.blocks, "attn.to_q.weight"))) ++cfg.blocks;

  cfg.hidden = int(dim_of(st, "img_in.weight", 2, 0));
  cfg.head_dim = int(dim_of(st, block_key(0, "attn.norm_q.weight"), 1, 0));
  if (cfg.head_dim <= 0) refuse(st, "attn.norm_q.weight is empty");
  cfg.heads = cfg.hidden / cfg.head_dim;
  cfg.ffn = int(dim_of(st, block_key(0, "img_mlp.gate_up.weight"), 2, 0)) / 2;
  cfg.context_dim = int(dim_of(st, "txt_in.in_layer.weight", 2, 1));

  const int patch_elems = int(dim_of(st, "img_in.weight", 2, 1));
  const int patch_area = cfg.patch_size * cfg.patch_size;
  if (patch_elems % patch_area != 0)
    refuse(st, "img_in.weight input width " + std::to_string(patch_elems) +
                   " is not divisible by patch_size^2");
  cfg.latent_channels = patch_elems / patch_area;

  verify_dims(st, cfg);
  verify_tensors(st, cfg);
  return cfg;
}

}
