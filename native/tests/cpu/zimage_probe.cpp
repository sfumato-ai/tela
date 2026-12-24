#include "check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "engine/pipeline.h"
#include "models/zimage/options.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using namespace tela;
using check::require;

namespace {

void write_fake(const fs::path& path, std::initializer_list<std::string_view> keys) {
  std::vector<std::uint16_t> w(16, 0x3f80);
  const TensorView tv{Dtype::bf16, {4, 4}, reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  std::vector<std::pair<std::string, TensorView>> tensors;
  tensors.reserve(keys.size());
  for (std::string_view k : keys) tensors.emplace_back(std::string(k), tv);
  write_safetensors(path, tensors);
}

struct DirGuard {
  fs::path dir;
  explicit DirGuard(const std::string& tag)
      : dir(fs::temp_directory_path() / (tag + "_" + std::to_string(os::process_id()))) {
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~DirGuard() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

}

int main() {
  {
    DirGuard g("zimage_probe_empty");
    const fs::path file = g.dir / "ckpt.safetensors";
    write_fake(file, {"unrelated.tensor"});
    const Safetensors st(file);
    require(!models::zimage::probe_arch(st).has_value(), "empty-key ckpt must not claim zimage");
    require(!models::zimage::probe_model_spec(st).has_value(), "empty-key ckpt spec must be nullopt");
  }
  {
    DirGuard g("zimage_probe_foreign");
    const fs::path file = g.dir / "ckpt.safetensors";
    write_fake(file, {"input_proj.weight", "adaln_proj.weight", "final_layer.linear.weight", "patch_embedding.weight"});
    const Safetensors st(file);
    require(!models::zimage::probe_arch(st).has_value(), "foreign-family ckpt must not claim zimage");
  }
  {
    DirGuard g("zimage_probe_subset");
    const fs::path file = g.dir / "ckpt.safetensors";
    write_fake(file, {"x_embedder.weight", "cap_embedder.1.weight", "layers.0.attention_norm1.weight"});
    const Safetensors st(file);
    require(!models::zimage::probe_arch(st).has_value(),
            "subset fingerprint (missing noise_refiner.0.attention.qkv.weight) must not claim zimage");
  }
  {
    bool seen = false;
    for (const engine::Family& f : engine::families()) {
      if (std::string_view(f.name) == "zimage") seen = true;
    }
    require(seen, "zimage family must be registered in builtin families");
  }
  return 0;
}