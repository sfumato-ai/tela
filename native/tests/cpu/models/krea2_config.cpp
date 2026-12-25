#include "common/test_support.h"
#include "core/safetensors.h"
#include "models/krea2/config.h"

#include <cstddef>
#include <cstdlib>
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

constexpr int k_dim = 256, k_hd = 128, k_heads = 2, k_kv_heads = 1, k_ffn = 16;
constexpr int k_blocks = 2, k_latent = 4, k_patch = krea2::k_patch_size;
constexpr int k_text_dim = 128, k_text_hd = 64, k_text_heads = 2, k_text_kv = 1, k_text_ffn = 24;
constexpr int k_text_layers = 3, k_layerwise = 2, k_refiner = 2;
// Not 256: the width of the flow-time sinusoid comes out of `tmlp.0`, so a fixture that reuses the
// real model's 256 could not tell a derived value from a hardcoded one.
constexpr int k_timestep_dim = 64;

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
  return "blocks." + std::to_string(index) + "." + std::string(leaf);
}

std::string text_key(const char* stage, int index, std::string_view leaf) {
  return "txtfusion." + std::string(stage) + "." + std::to_string(index) + "." + std::string(leaf);
}

void add_attn(Builder& b, const std::string& prefix, int q, int kv, int dim, int head_dim) {
  b.add(prefix + "attn.wq.weight", {q, dim});
  b.add(prefix + "attn.wk.weight", {kv, dim});
  b.add(prefix + "attn.wv.weight", {kv, dim});
  b.add(prefix + "attn.gate.weight", {dim, dim});
  b.add(prefix + "attn.wo.weight", {dim, dim});
  b.add(prefix + "attn.qknorm.qnorm.scale", {head_dim});
  b.add(prefix + "attn.qknorm.knorm.scale", {head_dim});
}

void add_body(Builder& b, const std::string& prefix, int ffn, int dim) {
  b.add(prefix + "mlp.gate.weight", {ffn, dim});
  b.add(prefix + "mlp.up.weight", {ffn, dim});
  b.add(prefix + "mlp.down.weight", {dim, ffn});
  b.add(prefix + "prenorm.scale", {dim});
  b.add(prefix + "postnorm.scale", {dim});
}

Builder whole() {
  Builder b;
  const int patch_elems = k_latent * k_patch * k_patch;

  b.add("first.weight", {k_dim, patch_elems});
  b.add("first.bias", {k_dim});
  b.add("tmlp.0.weight", {k_dim, k_timestep_dim});
  b.add("tmlp.0.bias", {k_dim});
  b.add("tmlp.2.weight", {k_dim, k_dim});
  b.add("tmlp.2.bias", {k_dim});
  b.add("tproj.1.weight", {krea2::k_mod_parts * k_dim, k_dim});
  b.add("tproj.1.bias", {krea2::k_mod_parts * k_dim});

  b.add("txtfusion.projector.weight", {1, k_text_layers});
  b.add("txtmlp.0.scale", {k_text_dim});
  b.add("txtmlp.1.weight", {k_dim, k_text_dim});
  b.add("txtmlp.1.bias", {k_dim});
  b.add("txtmlp.3.weight", {k_dim, k_dim});
  b.add("txtmlp.3.bias", {k_dim});

  b.add("last.modulation.lin", {krea2::k_final_mod_parts, k_dim});
  b.add("last.norm.scale", {k_dim});
  b.add("last.linear.weight", {patch_elems, k_dim});
  b.add("last.linear.bias", {patch_elems});

  for (int i = 0; i < k_blocks; ++i) {
    const std::string prefix = block_key(i, "");
    add_attn(b, prefix, k_heads * k_hd, k_kv_heads * k_hd, k_dim, k_hd);
    add_body(b, prefix, k_ffn, k_dim);
    b.add(prefix + "mod.lin", {krea2::k_mod_parts * k_dim});
  }
  for (const auto& [stage, count] :
       {std::pair{"layerwise_blocks", k_layerwise}, std::pair{"refiner_blocks", k_refiner}})
    for (int i = 0; i < count; ++i) {
      const std::string prefix = text_key(stage, i, "");
      add_attn(b, prefix, k_text_heads * k_text_hd, k_text_kv * k_text_hd, k_text_dim, k_text_hd);
      add_body(b, prefix, k_text_ffn, k_text_dim);
    }
  return b;
}

void test_derives_every_dimension(const fs::path& dir) {
  const fs::path at = dir / "whole.safetensors";
  whole().write(at);
  const Safetensors st(at);
  require(krea2::is_krea2_checkpoint(st), "a whole checkpoint is recognized");

  const krea2::Config cfg = krea2::Config::load(st);
  require(cfg.blocks == k_blocks, "blocks = " + std::to_string(cfg.blocks));
  require(cfg.hidden == k_dim, "hidden = " + std::to_string(cfg.hidden));
  require(cfg.heads == k_heads, "heads = " + std::to_string(cfg.heads));
  require(cfg.kv_heads == k_kv_heads, "kv_heads = " + std::to_string(cfg.kv_heads));
  require(cfg.head_dim == k_hd, "head_dim = " + std::to_string(cfg.head_dim));
  require(cfg.ffn == k_ffn, "ffn = " + std::to_string(cfg.ffn));
  require(cfg.timestep_dim == k_timestep_dim, "timestep_dim = " + std::to_string(cfg.timestep_dim));
  require(cfg.latent_channels == k_latent, "latent_channels = " + std::to_string(cfg.latent_channels));
  require(cfg.patch_elems() == k_latent * k_patch * k_patch, "patch_elems folds in patch_size^2");
  require(cfg.q_dim() == k_heads * k_hd && cfg.kv_dim() == k_kv_heads * k_hd,
          "the query and key widths differ under grouped-query attention");
  require(cfg.mod_rows() == krea2::k_mod_parts * k_dim, "mod_rows = 6 * hidden");

  require(cfg.text_dim == k_text_dim, "text_dim = " + std::to_string(cfg.text_dim));
  require(cfg.text_layers == k_text_layers, "text_layers = " + std::to_string(cfg.text_layers));
  require(cfg.text_heads == k_text_heads && cfg.text_kv_heads == k_text_kv, "the text tower is grouped too");
  require(cfg.text_head_dim == k_text_hd, "text_head_dim = " + std::to_string(cfg.text_head_dim));
  require(cfg.text_ffn == k_text_ffn, "text_ffn = " + std::to_string(cfg.text_ffn));
  require(cfg.layerwise_blocks == k_layerwise && cfg.refiner_blocks == k_refiner,
          "both text stages are counted separately");
  require(cfg.rope_axes[0] + cfg.rope_axes[1] + cfg.rope_axes[2] == cfg.head_dim,
          "the three rope axes tile one head");
}

void expect_refused(const Builder& b, const fs::path& at, std::string_view needle, std::string_view why) {
  b.write(at);
  const Safetensors st(at);
  const std::string err = check::error_of([&] { krea2::Config::load(st); });
  require(!err.empty() && err.find(needle) != std::string::npos,
          std::string(why) + " — wanted \"" + std::string(needle) + "\", got: " + err);
}

void test_refuses_every_malformed_shape(const fs::path& dir) {
  int n = 0;
  const auto scratch = [&] { return dir / ("bad" + std::to_string(++n) + ".safetensors"); };

  Builder foreign;
  foreign.add("img_in.weight", {k_dim, k_latent});
  const fs::path at = scratch();
  foreign.write(at);
  {
    const Safetensors st(at);
    require(!krea2::is_krea2_checkpoint(st), "a Qwen-Image checkpoint is not Krea 2");
  }
  expect_refused(foreign, scratch(), "not a Krea 2 checkpoint", "a foreign checkpoint is refused");

  Builder b = whole();
  b.drop("txtfusion.projector.weight");
  expect_refused(b, scratch(), "not a Krea 2 checkpoint", "a missing projector is refused up front");

  b = whole();
  b.drop("txtmlp.0.scale");
  expect_refused(b, scratch(), "txtmlp.0.scale", "a missing text norm names the tensor");

  // 260 rather than something merely odd: the width has to keep a bf16 row 16-byte aligned, which
  // is eight channels, so a width divisible by 4 but not 8 is the case worth naming.
  b = whole();
  b.reshape("first.weight", {260, k_latent * k_patch * k_patch});
  expect_refused(b, scratch(), "multiple of 8", "hidden must keep bf16 rows aligned");

  b = whole();
  b.reshape("tmlp.0.weight", {k_dim, 65});
  expect_refused(b, scratch(), "timestep_dim must be positive and even",
                 "an odd timestep width has no cosine/sine split");

  b = whole();
  b.reshape(block_key(0, "attn.wk.weight"), {3 * k_hd, k_dim});
  expect_refused(b, scratch(), "multiple of kv_heads", "heads must be a whole multiple of kv_heads");

  b = whole();
  b.reshape(block_key(0, "mlp.gate.weight"), {10, k_dim});
  expect_refused(b, scratch(), "multiple of 8", "ffn must be a multiple of 8");

  b = whole();
  b.reshape(block_key(0, "mod.lin"), {2 * k_dim});
  expect_refused(b, scratch(), "mod.lin", "the per-block modulation table must hold all six parts");

  b = whole();
  b.reshape("last.modulation.lin", {krea2::k_mod_parts, k_dim});
  expect_refused(b, scratch(), "last.modulation.lin", "the final layer modulates with two parts, not six");

  b = whole();
  b.reshape(block_key(0, "attn.qknorm.qnorm.scale"), {64});
  expect_refused(b, scratch(), "rope_axes must sum", "a head the rope axes cannot tile is refused");

  b = whole();
  b.reshape("first.weight", {k_dim, k_latent * k_patch * k_patch + 1});
  expect_refused(b, scratch(), "divisible by patch_size", "a latent width patching cannot split is refused");

  b = whole();
  b.reshape("tproj.1.weight", {2 * k_dim, k_dim});
  expect_refused(b, scratch(), "tproj.1.weight", "the shared modulation projection must feed all six parts");
}

void test_reads_the_shipped_checkpoint() {
  const char* root = std::getenv("H3_DATA");
  if (root == nullptr) {
    std::puts("krea2 config: shipped checkpoint skipped (no H3_DATA)");
    return;
  }
  const fs::path at = fs::path(root) / "krea2" / "diffusion_models" / "krea2_turbo_bf16.safetensors";
  std::error_code ec;
  if (!fs::exists(at, ec)) {
    std::puts(("krea2 config: shipped checkpoint skipped (no " + at.string() + ")").c_str());
    return;
  }

  const Safetensors st(at);
  require(krea2::is_krea2_checkpoint(st), "the shipped checkpoint is recognized");
  const krea2::Config cfg = krea2::Config::load(st);

  // The reference model's published defaults, which the shipped weights have to match.
  require(cfg.blocks == 28, "28 blocks, got " + std::to_string(cfg.blocks));
  require(cfg.hidden == 6144, "hidden 6144, got " + std::to_string(cfg.hidden));
  require(cfg.heads == 48 && cfg.kv_heads == 12, "48 query heads over 12 key/value heads");
  require(cfg.timestep_dim == 256, "timestep_dim 256, got " + std::to_string(cfg.timestep_dim));
  require(cfg.head_dim == 128, "head_dim 128, got " + std::to_string(cfg.head_dim));
  require(cfg.ffn == 16384, "ffn 16384, got " + std::to_string(cfg.ffn));
  require(cfg.latent_channels == 16, "16 latent channels, got " + std::to_string(cfg.latent_channels));
  require(cfg.text_dim == 2560, "text_dim 2560, got " + std::to_string(cfg.text_dim));
  require(cfg.text_layers == 12, "12 tapped text layers, got " + std::to_string(cfg.text_layers));
  require(cfg.text_heads == 20 && cfg.text_kv_heads == 20, "the text tower is not grouped");
  require(cfg.text_ffn == 6912, "text_ffn 6912, got " + std::to_string(cfg.text_ffn));
  require(cfg.layerwise_blocks == 2 && cfg.refiner_blocks == 2, "two layerwise and two refiner blocks");
  std::puts("krea2 config: shipped checkpoint reads as 28x6144, 48/12 heads, 12 text layers ok");
}

}

int main() {
  const fs::path dir = fs::temp_directory_path() / "tela_krea2_config_test";
  fs::remove_all(dir);
  fs::create_directories(dir);

  test_derives_every_dimension(dir);
  std::puts("krea2 config: every dimension derived from tensor shapes ok");
  test_refuses_every_malformed_shape(dir);
  std::puts("krea2 config: every malformed shape refused by name ok");
  test_reads_the_shipped_checkpoint();

  fs::remove_all(dir);
  std::puts("krea2_config ok");
  return 0;
}
