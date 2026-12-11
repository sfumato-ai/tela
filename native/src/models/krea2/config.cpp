#include "models/krea2/config.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace tela::krea2 {
namespace {

std::string block_key(int index, std::string_view leaf) {
  return "blocks." + std::to_string(index) + "." + std::string(leaf);
}

std::string text_key(const char* stage, int index, std::string_view leaf) {
  return "txtfusion." + std::string(stage) + "." + std::to_string(index) + "." + std::string(leaf);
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

int count_blocks(const Safetensors& st, const char* stage) {
  int n = 0;
  while (st.has(text_key(stage, n, "attn.wq.weight"))) ++n;
  return n;
}

void verify_attn(const Safetensors& st, const std::string& prefix, std::int64_t q, std::int64_t kv,
                 std::int64_t hidden, std::int64_t head_dim) {
  expect_float(st, prefix + "attn.wq.weight", {q, hidden});
  expect_float(st, prefix + "attn.wk.weight", {kv, hidden});
  expect_float(st, prefix + "attn.wv.weight", {kv, hidden});
  expect_float(st, prefix + "attn.gate.weight", {hidden, hidden});
  expect_float(st, prefix + "attn.wo.weight", {hidden, hidden});
  expect_float(st, prefix + "attn.qknorm.qnorm.scale", {head_dim});
  expect_float(st, prefix + "attn.qknorm.knorm.scale", {head_dim});
}

void verify_swiglu(const Safetensors& st, const std::string& prefix, std::int64_t ffn,
                   std::int64_t hidden) {
  expect_float(st, prefix + "mlp.gate.weight", {ffn, hidden});
  expect_float(st, prefix + "mlp.up.weight", {ffn, hidden});
  expect_float(st, prefix + "mlp.down.weight", {hidden, ffn});
}

void verify_norms(const Safetensors& st, const std::string& prefix, std::int64_t hidden) {
  expect_float(st, prefix + "prenorm.scale", {hidden});
  expect_float(st, prefix + "postnorm.scale", {hidden});
}

void verify_block(const Safetensors& st, const Config& cfg, int index) {
  const std::string prefix = block_key(index, "");
  verify_attn(st, prefix, cfg.q_dim(), cfg.kv_dim(), cfg.hidden, cfg.head_dim);
  verify_swiglu(st, prefix, cfg.ffn, cfg.hidden);
  verify_norms(st, prefix, cfg.hidden);
  expect_float(st, prefix + "mod.lin", {cfg.mod_rows()});
}

void verify_text_block(const Safetensors& st, const Config& cfg, const char* stage, int index) {
  const std::string prefix = text_key(stage, index, "");
  verify_attn(st, prefix, cfg.text_q_dim(), cfg.text_kv_dim(), cfg.text_dim, cfg.text_head_dim);
  verify_swiglu(st, prefix, cfg.text_ffn, cfg.text_dim);
  verify_norms(st, prefix, cfg.text_dim);
}

void verify_dims(const Safetensors& st, const Config& cfg) {
  if (cfg.blocks <= 0) refuse(st, "no transformer blocks found");
  if (cfg.hidden <= 0 || cfg.hidden % 8 != 0)
    refuse(st, "hidden must be a positive multiple of 8, got " + std::to_string(cfg.hidden));
  if (cfg.timestep_dim <= 0 || cfg.timestep_dim % 2 != 0)
    refuse(st, "timestep_dim must be positive and even, got " + std::to_string(cfg.timestep_dim));
  if (cfg.head_dim <= 0 || cfg.head_dim % 8 != 0 || cfg.heads * cfg.head_dim != cfg.hidden)
    refuse(st, "heads * head_dim must equal hidden, got " + std::to_string(cfg.heads) + " * " +
                   std::to_string(cfg.head_dim) + " vs " + std::to_string(cfg.hidden));
  if (cfg.kv_heads <= 0 || cfg.heads % cfg.kv_heads != 0)
    refuse(st, "heads must be a positive multiple of kv_heads, got " + std::to_string(cfg.heads) +
                   " over " + std::to_string(cfg.kv_heads));
  if (cfg.ffn <= 0 || cfg.ffn % 8 != 0)
    refuse(st, "ffn must be a positive multiple of 8, got " + std::to_string(cfg.ffn));
  if (cfg.latent_channels <= 0) refuse(st, "latent_channels must be positive");
  if (cfg.text_dim <= 0 || cfg.text_dim % 8 != 0 || cfg.text_head_dim <= 0 ||
      cfg.text_head_dim % 8 != 0 || cfg.text_heads * cfg.text_head_dim != cfg.text_dim)
    refuse(st, "text_heads * text_head_dim must equal text_dim, got " +
                   std::to_string(cfg.text_heads) + " * " + std::to_string(cfg.text_head_dim) +
                   " vs " + std::to_string(cfg.text_dim));
  if (cfg.text_kv_heads <= 0 || cfg.text_heads % cfg.text_kv_heads != 0)
    refuse(st, "text_heads must be a positive multiple of text_kv_heads");
  if (cfg.text_layers <= 0) refuse(st, "the text projector collapses no layers");
  if (cfg.layerwise_blocks <= 0 || cfg.refiner_blocks <= 0)
    refuse(st, "the text tower needs at least one layerwise and one refiner block");
  if (cfg.rope_axes[0] + cfg.rope_axes[1] + cfg.rope_axes[2] != cfg.head_dim)
    refuse(st, "rope_axes must sum to head_dim (" + std::to_string(cfg.head_dim) + ")");
  for (int axis : cfg.rope_axes)
    if (axis <= 0 || axis % 2 != 0) refuse(st, "every rope axis must be positive and even");
}

void verify_tensors(const Safetensors& st, const Config& cfg) {
  const std::int64_t hidden = cfg.hidden;
  expect_float(st, "first.weight", {hidden, cfg.patch_elems()});
  expect_float(st, "first.bias", {hidden});
  expect_float(st, "tmlp.0.weight", {hidden, cfg.timestep_dim});
  expect_float(st, "tmlp.0.bias", {hidden});
  expect_float(st, "tmlp.2.weight", {hidden, hidden});
  expect_float(st, "tmlp.2.bias", {hidden});
  expect_float(st, "tproj.1.weight", {cfg.mod_rows(), hidden});
  expect_float(st, "tproj.1.bias", {cfg.mod_rows()});

  expect_float(st, "txtfusion.projector.weight", {1, cfg.text_layers});
  expect_float(st, "txtmlp.0.scale", {cfg.text_dim});
  expect_float(st, "txtmlp.1.weight", {hidden, cfg.text_dim});
  expect_float(st, "txtmlp.1.bias", {hidden});
  expect_float(st, "txtmlp.3.weight", {hidden, hidden});
  expect_float(st, "txtmlp.3.bias", {hidden});

  expect_float(st, "last.modulation.lin", {k_final_mod_parts, hidden});
  expect_float(st, "last.norm.scale", {hidden});
  expect_float(st, "last.linear.weight", {cfg.patch_elems(), hidden});
  expect_float(st, "last.linear.bias", {cfg.patch_elems()});

  for (int i = 0; i < cfg.blocks; ++i) verify_block(st, cfg, i);
  for (int i = 0; i < cfg.layerwise_blocks; ++i) verify_text_block(st, cfg, "layerwise_blocks", i);
  for (int i = 0; i < cfg.refiner_blocks; ++i) verify_text_block(st, cfg, "refiner_blocks", i);
}

}

bool is_krea2_checkpoint(const Safetensors& st) {
  return st.has("first.weight") && st.has("last.linear.weight") && st.has("tproj.1.weight") &&
         st.has("txtfusion.projector.weight") && st.has(block_key(0, "attn.wq.weight")) &&
         st.has(block_key(0, "mod.lin"));
}

Config Config::load(const Safetensors& st) {
  if (!is_krea2_checkpoint(st)) refuse(st, "not a Krea 2 checkpoint");

  Config cfg{};
  while (st.has(block_key(cfg.blocks, "attn.wq.weight"))) ++cfg.blocks;
  cfg.layerwise_blocks = count_blocks(st, "layerwise_blocks");
  cfg.refiner_blocks = count_blocks(st, "refiner_blocks");

  cfg.hidden = int(dim_of(st, "first.weight", 2, 0));
  cfg.head_dim = int(dim_of(st, block_key(0, "attn.qknorm.qnorm.scale"), 1, 0));
  if (cfg.head_dim <= 0) refuse(st, "attn.qknorm.qnorm.scale is empty");
  cfg.heads = cfg.hidden / cfg.head_dim;
  cfg.kv_heads = int(dim_of(st, block_key(0, "attn.wk.weight"), 2, 0)) / cfg.head_dim;
  cfg.ffn = int(dim_of(st, block_key(0, "mlp.gate.weight"), 2, 0));
  cfg.timestep_dim = int(dim_of(st, "tmlp.0.weight", 2, 1));

  cfg.text_dim = int(dim_of(st, "txtmlp.0.scale", 1, 0));
  cfg.text_layers = int(dim_of(st, "txtfusion.projector.weight", 2, 1));
  cfg.text_head_dim =
      int(dim_of(st, text_key("layerwise_blocks", 0, "attn.qknorm.qnorm.scale"), 1, 0));
  if (cfg.text_head_dim <= 0) refuse(st, "the text tower's qnorm scale is empty");
  cfg.text_heads = cfg.text_dim / cfg.text_head_dim;
  cfg.text_kv_heads =
      int(dim_of(st, text_key("layerwise_blocks", 0, "attn.wk.weight"), 2, 0)) / cfg.text_head_dim;
  cfg.text_ffn = int(dim_of(st, text_key("layerwise_blocks", 0, "mlp.gate.weight"), 2, 0));

  const int patch_elems = int(dim_of(st, "first.weight", 2, 1));
  const int patch_area = cfg.patch_size * cfg.patch_size;
  if (patch_elems % patch_area != 0)
    refuse(st, "first.weight input width " + std::to_string(patch_elems) +
                   " is not divisible by patch_size^2");
  cfg.latent_channels = patch_elems / patch_area;

  verify_dims(st, cfg);
  verify_tensors(st, cfg);
  return cfg;
}

}
