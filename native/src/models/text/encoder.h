#pragma once

#include "models/text/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::text_encoder {

struct Picture {
  const std::uint8_t* rgb = nullptr;
  int h = 0, w = 0;
  std::vector<std::uint8_t> vision_keep;
};

struct Clip {
  std::string prompt;
  std::vector<Picture> guide;
  bool has_soundtrack = true;
  std::vector<std::uint8_t> vision_keep;
  bool capture_saliency = false;
};

struct Prefix {
  int rows = 0;
  std::vector<std::int32_t> ids;
  std::vector<__nv_bfloat16> states;
  std::vector<std::uint8_t> tags;
  std::vector<__nv_bfloat16> kv;
  float position = 0;
  std::vector<std::uint8_t> vision_keep;
  std::vector<std::pair<int, int>> grids;
  std::uint64_t pixel_digest = 0;
};

struct Prompt {
  std::vector<__nv_bfloat16> states;
  std::vector<std::uint8_t> tags;

  std::vector<float> attn_l24;
  std::vector<float> attn_l40;
  std::vector<std::int32_t> vision_rows;
  int sheet_vision_count = 0;
};

struct Batch {
  Prefix prefix;
  std::vector<Prompt> prompts;
};

struct Encoder;
struct Close {
  void operator()(Encoder* encoder) const;
};

WeightPrecision default_precision();
std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer,
                                     WeightPrecision precision);
std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer);

void set_vram_budget(Encoder& encoder, std::size_t bytes);
void release_scratch(Encoder& encoder);

std::size_t estimate_vram_bytes(WeightPrecision precision, int rows, int vision_rows, int cached_rows,
                                std::size_t vram_budget = 0, bool save_prefix = true);

Batch encode(Encoder& encoder, std::span<const Picture> sheets, std::span<const Clip> clips,
             std::optional<Prefix> cached, cudaStream_t stream, bool save_prefix = true,
             std::string_view picture_label = "<Picture %d>: ");
Batch encode(Encoder& encoder, const Picture& sheet, std::span<const Clip> clips, std::optional<Prefix> cached,
             cudaStream_t stream, bool save_prefix = true,
             std::string_view picture_label = "<Picture %d>: ");

}
