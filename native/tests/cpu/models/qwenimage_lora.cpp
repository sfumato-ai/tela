#include "common/test_support.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/qwenimage/stage.h"
#include "models/qwenimage/config.h"
#include "models/qwenimage/weights.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace fs = std::filesystem;

// The checkpoint fuses the two SwiGLU inputs into one `img_mlp.gate_up` plane, but every adapter is
// trained against them as the two linears they are. So two entries of the inventory share one
// tensor, and the inventory deliberately names neither of them after it.
//
// Which half is which was read off the upstream weights rather than guessed: the fused plane's
// first half is bit-identical to the diffusers checkpoint's `img_mlp.gate_layer.weight` and its
// second to `img_mlp.proj.weight`, and tela's SwiGLU runs the activation on the first half.
bool is_half(const std::string& key) {
  return key.ends_with("img_mlp.gate_layer") || key.ends_with("img_mlp.proj");
}

std::string fused_name(const std::string& key) {
  return key.substr(0, key.rfind("img_mlp.")) + "img_mlp.gate_up.weight";
}

// Walking the checkpoint rather than a hand-written list is what catches a projection that was
// forgotten rather than one that was mistyped.
void test_inventory_covers_every_weight(const Safetensors& st) {
  const qwenimage::Config cfg = qwenimage::Config::load(st);
  const std::vector<lora::Linear> linears = qwenimage::linears(cfg);

  std::set<std::string> claimed;
  int halves = 0;
  for (const lora::Linear& lin : linears) {
    const bool half = is_half(lin.key);
    const std::string tensor = half ? fused_name(lin.key) : lin.key + ".weight";
    if (half) ++halves;
    else require(claimed.insert(tensor).second, "no whole linear is listed twice (" + tensor + ")");
    require(st.has(tensor), "the checkpoint has " + tensor + " for " + lin.key);

    const TensorView& v = st.at(tensor);
    require(v.shape.size() == 2, tensor + " is a plane");
    const std::int64_t rows = half ? v.shape[0] / 2 : v.shape[0];
    require(rows == lin.rows && v.shape[1] == lin.cols,
            lin.key + " is listed as " + std::to_string(lin.rows) + " x " + std::to_string(lin.cols) +
                ", the checkpoint holds " + std::to_string(rows) + " x " + std::to_string(v.shape[1]));
  }
  claimed.insert(fused_name("transformer_blocks.0.img_mlp."));
  require(halves == 2 * cfg.blocks, "both SwiGLU halves are listed for every block");

  // The fused planes are claimed by their halves, so put them in before looking for strays.
  for (int i = 0; i < cfg.blocks; ++i)
    claimed.insert("transformer_blocks." + std::to_string(i) + ".img_mlp.gate_up.weight");

  std::string missed;
  for (const std::string& name : st.names()) {
    if (!name.ends_with(".weight") || st.at(name).shape.size() != 2) continue;
    if (!claimed.contains(name)) missed += " " + name;
  }
  require(missed.empty(), "every 2-D weight is reachable by an adapter, missed:" + missed);
  std::printf("  %zu linears cover every 2-D weight of a %d-block checkpoint\n", linears.size(), cfg.blocks);
}

// A half pointing at the wrong offset would fold the delta onto the other half's channels, and the
// picture would still look like something.
void test_halves_split_where_the_checkpoint_fused() {
  constexpr int ffn = 7, cols = 5;
  auto* base = reinterpret_cast<std::byte*>(std::uintptr_t{4096});
  nn::Linear both{};
  both.w.codes = base;
  both.w.rows = 2 * ffn;
  both.w.cols = cols;
  both.format = linear::Format::bf16;

  const stage::Stacked split = stage::Staging::halves(both);
  require(split.both.w.codes == base && split.both.w.rows == 2 * ffn, "the whole plane is unchanged");
  require(split.first.w.codes == base && split.first.w.rows == ffn, "the gate is the leading rows");
  require(split.second.w.codes == base + std::size_t(ffn) * cols * sizeof(__nv_bfloat16) &&
              split.second.w.rows == ffn,
          "the half it multiplies starts where the gate ends");
  require(split.first.w.cols == cols && split.second.w.cols == cols, "neither half is reshaped");

  nn::Linear odd = both;
  odd.w.rows = 2 * ffn + 1;
  require(!check::error_of([&] { (void)stage::Staging::halves(odd); }).empty(),
          "a plane that cannot be halved is refused rather than rounded");
}

// `lora::open` refuses a file whose tensor names no linear rather than dropping it, so passing here
// means every target was placed -- including the two SwiGLU halves.
void test_a_real_adapter_binds(const Safetensors& st, const fs::path& adapter) {
  const qwenimage::Config cfg = qwenimage::Config::load(st);
  const std::vector<lora::Linear> linears = qwenimage::linears(cfg);

  const lora::File file{adapter, 0.85f, lora::Apply::fold};
  const lora::Stack stack = lora::open({&file, 1}, linears);

  int bound = 0, gates = 0;
  for (const lora::Linear& lin : linears) {
    if (lora::factor_bytes(stack, lora::Apply::fold, lin.key) == 0) continue;
    ++bound;
    if (is_half(lin.key)) ++gates;
  }
  std::printf("  %s: %d of %zu linears carry factors, %d of them SwiGLU halves\n",
              adapter.filename().string().c_str(), bound, linears.size(), gates);

  // A style adapter need not reach every linear, but one that reached none would mean the naming is
  // wrong in a way `open` happened not to refuse.
  require(bound > 0, "the adapter reaches something");
  require(gates == 2 * cfg.blocks,
          "both SwiGLU halves are reached in every block, got " + std::to_string(gates) + " of " +
              std::to_string(2 * cfg.blocks));
}

struct TempDir {
  fs::path dir;
  explicit TempDir(const char* tag)
      : dir(fs::temp_directory_path() / (std::string(tag) + "_" + std::to_string(os::process_id()))) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempDir() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
};

// A `lora_up` plane whose row r holds the constant r, so a permutation is readable off the output.
void write_adapter(const fs::path& at, const std::string& stem, int rows, int cols, int rank) {
  std::vector<std::pair<std::string, TensorView>> tensors;
  std::vector<std::unique_ptr<std::vector<std::byte>>> pages;

  auto add = [&](const std::string& name, int r, int c, bool row_valued) {
    const std::size_t elems = static_cast<std::size_t>(r) * static_cast<std::size_t>(c);
    pages.push_back(std::make_unique<std::vector<std::byte>>(elems * sizeof(__nv_bfloat16)));
    auto* page = reinterpret_cast<__nv_bfloat16*>(pages.back()->data());
    for (int i = 0; i < r; ++i)
      for (int j = 0; j < c; ++j)
        page[static_cast<std::size_t>(i) * static_cast<std::size_t>(c) + static_cast<std::size_t>(j)] =
            __float2bfloat16_rn(row_valued ? float(i) : 1.f);
    tensors.emplace_back(name, TensorView{Dtype::bf16, {r, c}, pages.back()->data(), pages.back()->size()});
  };
  add(stem + ".lora_down.weight", rank, cols, false);
  add(stem + ".lora_up.weight", rows, rank, true);
  write_safetensors(at, tensors);
}

std::vector<float> up_rows(const lora::Stack& stack, const std::string& key, int rows, int rank) {
  const lora::HostFactors got = lora::read_host(stack, lora::Apply::fold, key);
  require(got.items.size() == 1, "one adapter bound to " + key);
  const lora::Factors& f = got.items.front();
  require(f.kind == lora::AdapterKind::lora, "the adapter binds as a plain LoRA, not a re-parameterised one");
  require(f.lora.rank == rank && f.out_rows == rows,
          "the factor keeps its shape: rank " + std::to_string(f.lora.rank) + " rows " +
              std::to_string(f.out_rows));
  std::vector<float> out(static_cast<std::size_t>(rows), 0.f);
  for (int r = 0; r < rows; ++r) out[std::size_t(r)] = float(f.lora.b[std::size_t(r) * rank]);
  return out;
}

// `rope_head_dim` is the rotary-pair permutation the flash kernel wants: an adapter's `lora_up`
// rows make the identical move, or its delta lands on the wrong channels and still renders.
void test_rope_pairs_move_the_adapter_rows_too() {
  constexpr int head = 8, heads = 3, cols = 5, rank = 2;
  constexpr int rows = head * heads;
  const std::string key = "transformer_blocks.0.attn.to_q";

  TempDir tmp("tela_qwenimage_lora_rows");
  const fs::path at = tmp.dir / "rope.safetensors";
  write_adapter(at, key, rows, cols, rank);

  const lora::File file{at, 1.f, lora::Apply::fold};

  const lora::Linear paired{.key = key, .rows = rows, .cols = cols, .rope_head_dim = head};
  const std::vector<float> got = up_rows(lora::open({&file, 1}, {&paired, 1}), key, rows, rank);
  for (int h = 0; h < heads; ++h) {
    const int base = h * head;
    for (int j = 0; j < head / 2; ++j) {
      require(got[std::size_t(base + j)] == float(base + 2 * j),
              "head " + std::to_string(h) + " even row " + std::to_string(2 * j) + " leads");
      require(got[std::size_t(base + head / 2 + j)] == float(base + 2 * j + 1),
              "head " + std::to_string(h) + " odd row " + std::to_string(2 * j + 1) + " trails");
    }
  }

  const lora::Linear flat{.key = key, .rows = rows, .cols = cols, .rope_head_dim = 0};
  const std::vector<float> same = up_rows(lora::open({&file, 1}, {&flat, 1}), key, rows, rank);
  for (int r = 0; r < rows; ++r)
    require(same[std::size_t(r)] == float(r), "rope_head_dim 0 leaves row " + std::to_string(r) + " alone");

  const lora::Linear odd{.key = key, .rows = rows, .cols = cols, .rope_head_dim = head + 1};
  require(!check::error_of([&] { (void)lora::read_host(lora::open({&file, 1}, {&odd, 1}), lora::Apply::fold, key); })
               .empty(),
          "a head width that cannot be halved is refused rather than rounded");

  const lora::Linear ragged{.key = key, .rows = rows, .cols = cols, .rope_head_dim = head * 2};
  require(!check::error_of([&] {
             (void)lora::read_host(lora::open({&file, 1}, {&ragged, 1}), lora::Apply::fold, key);
           }).empty(),
          "rows that are not a whole number of heads are refused");

  std::printf("  %d rows in %d heads of %d: rotary pairs split, and an adapter follows them\n", rows, heads, head);
}

void test_an_adapter_naming_nothing_is_refused() {
  constexpr int rows = 16, cols = 5, rank = 2;
  TempDir tmp("tela_qwenimage_lora_stray");
  const fs::path at = tmp.dir / "stray.safetensors";
  write_adapter(at, "transformer_blocks.0.attn.to_nowhere", rows, cols, rank);

  const lora::File file{at, 1.f, lora::Apply::fold};
  const lora::Linear real{"transformer_blocks.0.attn.to_q", rows, cols, 0};
  require(!check::error_of([&] { (void)lora::open({&file, 1}, {&real, 1}); }).empty(),
          "a tensor naming no linear of the model is refused outright rather than dropped");
}

fs::path find_qwenimage_adapter() {
  const fs::path dir = check::data("qwen_image21/loras");
  for (const fs::directory_entry& entry : fs::directory_iterator(dir)) {
    if (entry.path().extension() != ".safetensors") continue;
    try {
      const Safetensors file(entry.path());
      for (const std::string& name : file.names())
        if (name.find("img_mlp.gate_layer") != std::string::npos) return entry.path();
    } catch (const std::exception&) {
      continue;  // Not a readable safetensors file; these directories collect stray junk.
    }
  }
  throw check::Skip{"no Qwen-Image adapter in " + dir.string()};
}

}

int main() {
  return check::run("qwenimage_lora", [] {
    test_halves_split_where_the_checkpoint_fused();
    test_rope_pairs_move_the_adapter_rows_too();
    test_an_adapter_naming_nothing_is_refused();
    try {
      const Safetensors st(check::data("qwen_image21/diffusion_models/qwen_image_2.1_bf16.safetensors"));
      test_inventory_covers_every_weight(st);
      test_a_real_adapter_binds(st, find_qwenimage_adapter());
    } catch (const check::Skip& skip) {
      std::printf("  (the 14 GB checkpoint and a trained adapter are not here: %s)\n", skip.reason.c_str());
    }
  });
}
