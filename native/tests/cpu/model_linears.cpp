#include "check.h"
#include "lora/lora.h"
#include "models/h3/lora_policy.h"
#include "models/h3/dit.h"

#include <filesystem>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace h3;

namespace {

std::filesystem::path lora_path(const char* name) {
  const std::filesystem::path root = check::models_dir();
  return root.empty() ? std::filesystem::path{} : (root / "loras" / name);
}
const std::string key = "diffusion_model.blocks.0.attn.out_proj";

using Tensors = std::vector<std::pair<std::string, TensorView>>;

std::string open_error(const std::filesystem::path& dir, const std::string& file_name, const Tensors& tensors) {
  const std::filesystem::path file = dir / file_name;
  write_safetensors(file, tensors);
  return check::error_of([&] { lora::open(std::vector<lora::File>{{file, 1.f}}, model::linears(), model::lora_policy()); });
}

void require_names(const std::string& error, const std::vector<std::string>& parts) {
  for (const std::string& part : parts)
    check::require(error.find(part) != std::string::npos, "the error '" + error + "' does not name '" + part + "'");
}

TensorView reshaped(TensorView view, std::vector<std::int64_t> shape) {
  view.shape = std::move(shape);
  return view;
}

}  // namespace

int main() {
  return check::run("model_linears", [] {
    const std::vector<lora::Linear> linears = model::linears();
    check::require(linears.size() == 209,
                   "linears(): " + std::to_string(linears.size()) + " entries, expected 200 + 8 + condition_proj");
    std::set<std::string> keys;
    for (const lora::Linear& linear : linears) keys.insert(linear.key);
    check::require(keys.size() == linears.size(), "linears(): a key appears twice");

    check::require(lora::seed_of("diffusion_model.") == 3401395496u, "seed_of(\"diffusion_model.\") is not Python's 3401395496");
    check::require(lora::seed_of("diffusion_model.blocks.0.attn.qkv_proj") == 2595994588u, "seed_of of a block key is not Python's");
    check::require(lora::seed_of("diffusion_model.token_refiner.blocks.1.mlp.fc2") == 3991290294u, "seed_of of a refiner key is not Python's");
    check::require(lora::seed_of("") == 0, "seed_of(\"\") is not 0");

    check::require(lora::factor_bytes(lora::open({}, linears, model::lora_policy()), lora::Apply::fold, key) == 0,
                   "an empty stack has factors");

    {
      check::ScratchDir scratch("model_linears");
      constexpr int k_rank = 8;
      std::vector<std::uint16_t> a_buf(std::size_t(k_rank) * 7168, 0x3c00u);
      std::vector<std::uint16_t> b_buf(std::size_t(5376) * k_rank, 0x3c00u);
      const TensorView a{Dtype::bf16, {k_rank, 7168}, reinterpret_cast<const std::byte*>(a_buf.data()),
                         a_buf.size() * sizeof(std::uint16_t)};
      const TensorView b{Dtype::bf16, {5376, k_rank}, reinterpret_cast<const std::byte*>(b_buf.data()),
                         b_buf.size() * sizeof(std::uint16_t)};

      check::require(open_error(scratch.dir, "p10_ok.safetensors",
                                {{key + ".lora_A.weight", a}, {key + ".lora_B.weight", b}})
                         .empty(),
                     "a valid factor pair was refused");
      require_names(open_error(scratch.dir, "p10_reshaped_a.safetensors",
                               {{key + ".lora_A.weight", reshaped(a, {7168, k_rank})}, {key + ".lora_B.weight", b}}),
                    {"p10_reshaped_a.safetensors", key, "[7168, 8]", "5376 x 7168", "[rank, 7168]"});
      require_names(open_error(scratch.dir, "p10_reshaped_b.safetensors",
                               {{key + ".lora_A.weight", a}, {key + ".lora_B.weight", reshaped(b, {k_rank, 5376})}}),
                    {"p10_reshaped_b.safetensors", key, "lora_B is [8, 5376]", "[5376, 8]"});
      const std::string unknown = "diffusion_model.blocks.50.attn.out_proj";
      require_names(open_error(scratch.dir, "p10_unknown.safetensors",
                               {{unknown + ".lora_A.weight", a}, {unknown + ".lora_B.weight", b}}),
                    {"p10_unknown.safetensors", unknown});
      require_names(open_error(scratch.dir, "p10_orphan.safetensors", {{key + ".lora_A.weight", a}}),
                    {"p10_orphan.safetensors", key, "lora_B"});
      require_names(open_error(scratch.dir, "p10_foreign.safetensors", {{"lora_unet_blocks_0.lora_down.weight", a}}),
                    {"p10_foreign.safetensors", "lora_unet_blocks_0.lora_down.weight"});
    }

    std::filesystem::path ckpt_path;
    try {
      ckpt_path = check::checkpoint();
    } catch (const check::Skip&) {
      ckpt_path.clear();
    }
    if (!ckpt_path.empty()) {
      const Safetensors checkpoint(ckpt_path);
      for (const lora::Linear& linear : linears) {
        const std::string name = "model." + linear.key + ".weight";
        const TensorView& view = checkpoint.at(name);
        check::require(view.shape.size() == 2 && view.shape[0] == linear.rows && view.shape[1] == linear.cols,
                       name + ": the checkpoint has [" + std::to_string(view.shape[0]) + ", " +
                           std::to_string(view.shape[1]) + "], linears() says [" + std::to_string(linear.rows) + ", " +
                           std::to_string(linear.cols) + "]");
      }
    }

    const std::filesystem::path pika = lora_path("pika_h3_flex_ref2va_v1_bf16.safetensors");
    const std::filesystem::path slider = lora_path("MMH3-RealismSlider-V1.safetensors");
    if (!pika.empty() && !slider.empty() && std::filesystem::exists(pika) && std::filesystem::exists(slider)) {
      const lora::Stack stack =
          lora::open(std::vector<lora::File>{{pika, 1.f}, {slider, 1.5f}, {pika, 0.5f, lora::Apply::branch}}, linears,
                     model::lora_policy());
      check::require(stack.files.size() == 3 && stack.maps.size() == 3, "open: one file and one map per --lora");
      const std::string qkv = "diffusion_model.blocks.0.attn.qkv_proj", fc1_49 = "diffusion_model.blocks.49.mlp.fc1";
      check::require(lora::factor_bytes(stack, lora::Apply::fold, qkv) == (384 * 5376 + 21504 * 384) * 2,
                     "factor_bytes(qkv): Pika's rank-384 A and B");
      check::require(lora::factor_bytes(stack, lora::Apply::branch, qkv) == (384 * 5376 + 21504 * 384) * 2,
                     "factor_bytes(qkv) for the branch file");
      check::require(lora::factor_bytes(stack, lora::Apply::fold, fc1_49) ==
                         (128 * 5376 + 28672 * 128 + 5376 + 28672) * 2,
                     "factor_bytes(fc1, block 49): Pika's rank 128 plus the slider's rank 1");
      check::require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.condition_proj") == 0,
                     "no file patches condition_proj");
      check::require(
          lora::factor_bytes(lora::open(std::vector<lora::File>{{slider, 1.f}}, linears, model::lora_policy()),
                             lora::Apply::fold, qkv) == 0,
          "the slider has no block 0");
    }
  });
}
