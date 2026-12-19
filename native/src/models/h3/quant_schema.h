#pragma once

#include "models/h3/config.h"

#include "tela/engine.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::model::schema {

// Namespaced metadata, v1.
// Readers prefer tela.* only after 1.0.0, so every key sits beside the legacy ones.
inline constexpr std::string_view k_schema = "1";
inline constexpr std::string_view k_family = "h3";
inline constexpr std::string_view k_role = "dit";

struct QuantFields {
  bool nvfp4 = false;
  std::string_view format;
  int block_size = 0;
  int group_size = 0;
  int rank = 0;
  std::string_view hadamard;
  std::string_view calibrator;
  std::string_view calibration;
  std::string av_lambda;
  std::string keep_int8_blocks;
};

inline std::vector<std::pair<std::string, std::string>> tela_keys(const QuantFields& f) {
  std::vector<std::pair<std::string, std::string>> out = {
      {"tela.schema", std::string(k_schema)},
      {"tela.version", std::string(TELA_VERSION)},
      {"tela.family", std::string(k_family)},
      {"tela.role", std::string(k_role)},
      {"tela.quant.format", std::string(f.format)},
      {"tela.quant.hadamard", std::string(f.hadamard)},
      {"tela.quant.rank", std::to_string(f.rank)},
      {"tela.arch.blocks", std::to_string(block_count)},
      {"tela.arch.refiner_blocks", std::to_string(refiner_block_count)},
      {"tela.arch.hidden", std::to_string(hidden)},
      {"tela.arch.heads", std::to_string(heads)},
      {"tela.arch.head_dim", std::to_string(head_dim)},
      {"tela.arch.ffn", std::to_string(ffn)},
      {"tela.arch.text_dim", std::to_string(text_dim)},
      {"tela.arch.latent_channels", std::to_string(latent_channels)},
      {"tela.arch.patch", std::to_string(patch)},
      {"tela.arch.audio_streams", std::to_string(audio_streams)},
  };
  if (f.nvfp4) {
    out.emplace_back("tela.quant.block_size", std::to_string(f.block_size));
    out.emplace_back("tela.quant.svd_rank", std::to_string(f.rank));
    out.emplace_back("tela.quant.calibration", std::string(f.calibration));
  } else {
    out.emplace_back("tela.quant.group_size", std::to_string(f.group_size));
    out.emplace_back("tela.quant.calibrator", std::string(f.calibrator));
  }
  if (!f.av_lambda.empty()) out.emplace_back("tela.quant.av_lambda", std::string(f.av_lambda));
  if (!f.keep_int8_blocks.empty()) out.emplace_back("tela.quant.keep_int8_blocks", std::string(f.keep_int8_blocks));
  return out;
}

}  // namespace tela::model::schema
