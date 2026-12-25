#include "common/test_support.h"
#include "core/safetensors.h"
#include "models/qwenimage/config.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;
using check::require;

// Config::load derives every dimension from tensor shapes, so a miniature checkpoint exercises the same
// code path as the 13 GB one while staying under 3 MB.
constexpr int k_dim = 256, k_hd = 128, k_heads = 2, k_ffn = 8;
constexpr int k_blocks = 2, k_latent = 4, k_context = 256;

struct Builder {
  std::vector<std::pair<std::string, TensorView>> tensors;
  std::vector<std::unique_ptr<std::vector<std::byte>>> pages;

  void add(std::string name, std::vector<std::int64_t> shape, Dtype dtype = Dtype::bf16) {
    std::size_t elems = 1;
    for (std::int64_t d : shape) elems *= std::size_t(d);
    const std::size_t bytes = elems * (dtype == Dtype::i8 ? 1 : 2);
    pages.push_back(std::make_unique<std::vector<std::byte>>(bytes, std::byte{0}));
    tensors.emplace_back(std::move(name), TensorView{dtype, std::move(shape), pages.back()->data(), bytes});
  }

  void drop(std::string_view name) {
    std::erase_if(tensors, [&](const auto& entry) { return entry.first == name; });
  }

  void reshape(std::string_view name, std::vector<std::int64_t> shape, Dtype dtype = Dtype::bf16) {
    drop(name);
    add(std::string(name), std::move(shape), dtype);
  }

  void write(const fs::path& at) const { write_safetensors(at, tensors); }
};

std::string block_key(int index, std::string_view leaf) {
  return "transformer_blocks." + std::to_string(index) + "." + std::string(leaf);
}

Builder whole() {
  Builder b;
  b.add("img_in.weight", {k_dim, k_latent});
  b.add("proj_out.weight", {k_latent, k_dim});
  b.add("modulation.1.weight", {qwenimage::k_mod_parts * k_dim, k_dim});
  b.add("txt_in.in_layer.weight", {k_dim, k_context});
  b.add("txt_in.out_layer.weight", {k_dim, k_dim});
  b.add("txt_in.text_norm.weight", {k_context});
  b.add("norm_out.linear.weight", {k_dim, k_dim});
  b.add("time_text_embed.timestep_embedder.linear_1.weight", {k_dim, qwenimage::k_timestep_dim});
  b.add("time_text_embed.timestep_embedder.linear_2.weight", {k_dim, k_dim});
  for (int i = 0; i < k_blocks; ++i) {
    for (std::string_view leaf :
         {"attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight", "attn.to_out.0.weight"})
      b.add(block_key(i, leaf), {k_heads * k_hd, k_dim});
    b.add(block_key(i, "attn.norm_q.weight"), {k_hd});
    b.add(block_key(i, "attn.norm_k.weight"), {k_hd});
    b.add(block_key(i, "img_mlp.gate_up.weight"), {2 * k_ffn, k_dim});
    b.add(block_key(i, "img_mlp.out.weight"), {k_dim, k_ffn});
  }
  return b;
}

void test_derives_every_dimension(const fs::path& dir) {
  const fs::path at = dir / "whole.safetensors";
  whole().write(at);
  const Safetensors st(at);
  require(qwenimage::is_qwenimage_checkpoint(st), "a whole checkpoint is recognized");

  const qwenimage::Config cfg = qwenimage::Config::load(st);
  require(cfg.blocks == k_blocks, "blocks = " + std::to_string(cfg.blocks));
  require(cfg.hidden == k_dim, "hidden = " + std::to_string(cfg.hidden));
  require(cfg.heads == k_heads, "heads = " + std::to_string(cfg.heads));
  require(cfg.head_dim == k_hd, "head_dim = " + std::to_string(cfg.head_dim));
  require(cfg.ffn == k_ffn, "ffn = " + std::to_string(cfg.ffn));
  require(cfg.latent_channels == k_latent, "latent_channels = " + std::to_string(cfg.latent_channels));
  require(cfg.context_dim == k_context, "context_dim = " + std::to_string(cfg.context_dim));
  require(cfg.patch_size == 1 && cfg.patch_elems() == k_latent, "patch_size 1 keeps patch_elems at latent");
  require(cfg.q_dim() == k_heads * k_hd, "q_dim = heads * head_dim");
  require(cfg.mod_rows() == qwenimage::k_mod_parts * k_dim, "mod_rows = 4 * hidden");
  require(cfg.rope_axes[0] + cfg.rope_axes[1] + cfg.rope_axes[2] == cfg.head_dim,
          "the three rope axes tile one head");
}

void expect_refused(const Builder& b, const fs::path& at, std::string_view needle, std::string_view why) {
  b.write(at);
  const Safetensors st(at);
  const std::string err = check::error_of([&] { qwenimage::Config::load(st); });
  require(!err.empty() && err.find(needle) != std::string::npos,
          std::string(why) + " — wanted \"" + std::string(needle) + "\", got: " + err);
}

void test_refuses_every_malformed_shape(const fs::path& dir) {
  int n = 0;
  const auto scratch = [&] { return dir / ("bad" + std::to_string(++n) + ".safetensors"); };

  Builder foreign;
  foreign.add("model.diffusion_model.blocks.0.norm1.weight", {k_dim});
  const fs::path at = scratch();
  foreign.write(at);
  {
    const Safetensors st(at);
    require(!qwenimage::is_qwenimage_checkpoint(st), "an unrelated checkpoint is not Qwen-Image");
  }
  expect_refused(foreign, scratch(), "not a Qwen-Image checkpoint", "a foreign checkpoint is refused");

  Builder b = whole();
  b.drop("proj_out.weight");
  expect_refused(b, scratch(), "not a Qwen-Image checkpoint", "a missing proj_out is refused up front");

  b = whole();
  b.drop("txt_in.text_norm.weight");
  expect_refused(b, scratch(), "text_norm", "a missing text_norm names the tensor");

  b = whole();
  b.reshape(block_key(0, "attn.norm_q.weight"), {64});
  expect_refused(b, scratch(), "unsupported head_dim", "head_dim must be 128");

  b = whole();
  b.reshape("img_in.weight", {320, k_latent});
  expect_refused(b, scratch(), "multiple of 256", "hidden must be a multiple of 256");

  b = whole();
  b.reshape(block_key(0, "img_mlp.gate_up.weight"), {10, k_dim});
  expect_refused(b, scratch(), "multiple of 8", "ffn must be a multiple of 8");

  b = whole();
  b.reshape("modulation.1.weight", {2 * k_dim, k_dim});
  expect_refused(b, scratch(), "modulation.1.weight", "modulation must hold 4 * hidden rows");

  b = whole();
  b.reshape("txt_in.in_layer.weight", {k_dim, 300});
  expect_refused(b, scratch(), "context_dim", "context_dim must be a multiple of 256");

  b = whole();
  b.reshape(block_key(k_blocks - 1, "attn.to_v.weight"), {k_dim, 2 * k_dim});
  expect_refused(b, scratch(), block_key(k_blocks - 1, "attn.to_v.weight"),
                 "every block is checked, not just block 0");

  b = whole();
  b.reshape(block_key(0, "attn.to_q.weight"), {k_heads * k_hd, k_dim}, Dtype::i8);
  expect_refused(b, scratch(), "non-float dtype", "an int8 projection is refused");

  b = whole();
  b.reshape("img_in.weight", {k_dim, 0});
  expect_refused(b, scratch(), "latent_channels", "a zero-width img_in is refused");
}

}

int main() {
  return check::run("qwenimage_config", [] {
    const check::ScratchDir dir("qwenimage_config");
    test_derives_every_dimension(dir.dir);
    test_refuses_every_malformed_shape(dir.dir);
  });
}
