#pragma once

#include "core/parse.h"
#include "engine/media.h"
#include "lora/vk.h"
#include "models/diffusion_vk.h"
#include "nn/vk.h"
#include "vk/flags.h"

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::cli::vk_cmd {

struct QuantizeOptions {
  std::string format = "int4";
  int group_size = 32;
  float av_lambda = 0.25f;
  bool hadamard = true;
  std::uint64_t keep_int8_blocks_mask = 0;
  std::vector<vk_lora::FileSpec> loras;
};

struct QuantizeSummary {
  std::filesystem::path output;
  std::string format;
  int quantized_tensors = 0;
  int copied_tensors = 0;
  int kept_int8_tensors = 0;
  int folded_lora_tensors = 0;
  std::uint64_t input_bytes = 0;
  std::uint64_t output_bytes = 0;
};

inline vk_nn::WeightFormat parse_weight_format(std::string_view raw) {
  return vk_flags::parse_quant_spec(raw).format;
}

QuantizeSummary quantize_checkpoint(const std::filesystem::path& input, const std::filesystem::path& output,
                                    std::string_view format, int group_size = 32);

QuantizeSummary quantize_checkpoint(const std::filesystem::path& input, const std::filesystem::path& output,
                                    const QuantizeOptions& opts);

void save_diffusion_output(const diffusion_vk::RenderOutput& out, const std::filesystem::path& path, double fps,
                           std::string_view metadata_json = {}, const engine::VideoEncodeOptions& encode = {});

namespace decode { int run(const std::vector<std::string>& args); }
namespace pull { int run(const std::vector<std::string>& args); }
namespace quantize { int run(const std::vector<std::string>& args); }
namespace refmod { int run(const std::vector<std::string>& args); }
namespace render { int run(const std::vector<std::string>& args); }
namespace serve { int run(const std::vector<std::string>& args); }

}
