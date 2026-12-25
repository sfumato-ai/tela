#include "common/test_support.h"
#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/krea2/config.h"
#include "models/krea2/weights.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace tela;
using check::require;
namespace fs = std::filesystem;

std::string kohya_name(std::string_view key) {
  std::string out = "lora_unet_";
  for (char c : key) out.push_back(c == '.' ? '_' : c);
  return out;
}

void test_inventory_covers_every_weight(const Safetensors& st) {
  const krea2::Config cfg = krea2::Config::load(st);
  const std::vector<lora::Linear> linears = krea2::linears(cfg);

  std::set<std::string> claimed;
  for (const lora::Linear& lin : linears) {
    const std::string tensor = lin.key + ".weight";
    require(claimed.insert(tensor).second, "no linear is listed twice (" + tensor + ")");
    require(st.has(tensor), "the checkpoint has " + tensor);
    const TensorView& v = st.at(tensor);
    require(v.shape.size() == 2 && v.shape[0] == lin.rows && v.shape[1] == lin.cols,
            tensor + " is listed as " + std::to_string(lin.rows) + " x " + std::to_string(lin.cols));
  }

  std::vector<std::string> unclaimed;
  for (const std::string& name : st.names()) {
    if (!name.ends_with(".weight") || st.at(name).shape.size() != 2) continue;
    if (!claimed.contains(name)) unclaimed.push_back(name);
  }
  std::string missed;
  for (const std::string& name : unclaimed) missed += " " + name;
  require(unclaimed.empty(), "every 2-D weight is reachable by an adapter, missed:" + missed);
  std::printf("  %zu linears cover every 2-D weight of a %d-block checkpoint\n", linears.size(), cfg.blocks);
}

void test_a_real_adapter_binds(const Safetensors& st, const fs::path& adapter) {
  const krea2::Config cfg = krea2::Config::load(st);
  const std::vector<lora::Linear> linears = krea2::linears(cfg);

  const lora::File file{adapter, 0.85f, lora::Apply::fold};
  const lora::Stack stack = lora::open({&file, 1}, linears);

  int bound = 0;
  std::string unbound;
  for (const lora::Linear& lin : linears) {
    if (lora::factor_bytes(stack, lora::Apply::fold, lin.key) > 0) ++bound;
    else if (unbound.size() < 200) unbound += " " + kohya_name(lin.key);
  }
  std::printf("  %s: %d of %zu linears carry factors\n", adapter.filename().string().c_str(), bound,
              linears.size());
  require(bound == int(linears.size()),
          "the adapter reaches every linear, unbound:" + (unbound.empty() ? std::string(" none") : unbound));
}

fs::path find_krea2_adapter() {
  const fs::path dir = check::data("krea2/loras");
  for (const fs::directory_entry& entry : fs::directory_iterator(dir)) {
    if (entry.path().extension() != ".safetensors") continue;
    std::error_code ec;
    if (!fs::is_regular_file(entry.path(), ec) && !fs::is_symlink(entry.path())) continue;
    try {
      const Safetensors file(entry.path());
      const auto meta = file.metadata().find("modelspec.architecture");
      if (meta != file.metadata().end() && meta->second == "Krea-2/lora") return entry.path();
    } catch (const std::exception&) {
      continue;  // Not a readable safetensors file; some of these directories hold stray junk.
    }
  }
  throw check::Skip{"no Krea 2 adapter in " + dir.string()};
}

std::vector<std::byte> raw_of(const std::vector<__nv_bfloat16>& values) {
  std::vector<std::byte> out(values.size() * sizeof(__nv_bfloat16));
  std::memcpy(out.data(), values.data(), out.size());
  return out;
}

void test_up_rows_follow_the_rotary_split() {
  constexpr int rows = 4, cols = 2, rank = 2, head_dim = 4;
  std::vector<__nv_bfloat16> down(std::size_t(rank) * cols, __float2bfloat16_rn(1.f));
  std::vector<__nv_bfloat16> up(std::size_t(rows) * rank);
  for (int r = 0; r < rows; ++r)
    for (int k = 0; k < rank; ++k) up[std::size_t(r) * rank + k] = __float2bfloat16_rn(float(10 + r));

  const std::vector<std::byte> down_raw = raw_of(down), up_raw = raw_of(up);
  const std::vector<std::pair<std::string, TensorView>> tensors = {
      {"lora_unet_blocks_0_attn_wq.lora_down.weight",
       TensorView{Dtype::bf16, {rank, cols}, down_raw.data(), down_raw.size()}},
      {"lora_unet_blocks_0_attn_wq.lora_up.weight",
       TensorView{Dtype::bf16, {rows, rank}, up_raw.data(), up_raw.size()}}};
  const fs::path path = fs::temp_directory_path() / "krea2_lora_rows.safetensors";
  write_safetensors(path, tensors);

  auto rows_of = [&](int rope_head_dim) {
    const std::vector<lora::Linear> linears = {
        {.key = "blocks.0.attn.wq", .rows = rows, .cols = cols, .rope_head_dim = rope_head_dim}};
    const lora::File file{path, 1.f, lora::Apply::fold};
    const lora::Stack stack = lora::open({&file, 1}, linears);
    const lora::HostFactors got = lora::read_host(stack, lora::Apply::fold, "blocks.0.attn.wq");
    require(got.items.size() == 1, "one adapter is bound");
    const lora::Factors& f = got.items.front();
    require(f.kind == lora::AdapterKind::lora, "it binds as a plain LoRA, not a re-parameterised one");
    std::vector<int> order;
    for (int r = 0; r < rows; ++r) order.push_back(int(__bfloat162float(f.lora.b[std::size_t(r) * rank])));
    return order;
  };

  const std::vector<int> plain = rows_of(0), paired = rows_of(head_dim);
  const std::string odd = check::error_of([&] { (void)rows_of(3); });
  fs::remove(path);

  require(plain == std::vector<int>({10, 11, 12, 13}), "an unsplit linear takes the rows as stored");
  require(paired == std::vector<int>({10, 12, 11, 13}),
          "a rotary-split linear takes the rows split into halves");
  require(odd.find("even heads") != std::string::npos, "an odd head width is refused: " + odd);
  std::printf("  %d rows in heads of %d: rotary pairs split, and an adapter follows them\n", rows, head_dim);
}

}

int main() {
  return check::run("krea2_lora", [] {
    test_up_rows_follow_the_rotary_split();
    try {
      const Safetensors st(check::data("krea2/diffusion_models/krea2_turbo_bf16.safetensors"));
      test_inventory_covers_every_weight(st);
      test_a_real_adapter_binds(st, find_krea2_adapter());
    } catch (const check::Skip& skip) {
      std::printf("  (the checkpoint and a trained adapter are not here: %s)\n", skip.reason.c_str());
    }
  });
}
