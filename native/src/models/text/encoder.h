// The text encoder (Qwen3-VL-32B, 50 layers): sheets, clips and prompts in, layer-50 states and AdaLN tags out
// (text_encoder::Batch). Called by engine/codecs.cpp.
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

// RGB24 rows at the size the reference node hands Qwen (its Lanczos resize to multiples of 32, shared with the VAE).
struct Picture {
  const std::uint8_t* rgb = nullptr;
  int h = 0, w = 0;
  std::vector<std::uint8_t> vision_keep;  // optional per-merged-vision-token keep mask (empty = keep all)
};

// What one clip adds after the shared prefix: "<Audio 1>: " (when the guide has its soundtrack), "<Video 1>: ", the
// guide's 2-frame blocks with their timestamps, then the prompt (the reference puts the prompt after the guide).
struct Clip {
  std::string prompt;
  std::vector<Picture> guide;  // the guide's frames at 2 fps (every 12th frame at 24 fps), before the odd-count pad
  bool has_soundtrack = true;
  std::vector<std::uint8_t> vision_keep;  // optional per-merged-vision-token keep mask across guide blocks (empty = keep all)
  bool capture_saliency = false;          // capture Layer-24 & Layer-40 prompt->ref attention weights for PCRG
};

// The causal prefix every clip of one character shares: "<Picture 1>: " and the sheet's vision span (926 of
// 2,880 rows at crush 0.92 MP). Causal attention means its states and its K/V depend on nothing after it, so the cache
// keeps one per sheet and each clip runs only its own rows, reading the prefix K/V in every layer.
struct Prefix {
  int rows = 0;
  std::vector<std::int32_t> ids;      // [rows]: the tokens it stands for, checked against a fresh presentation
  std::vector<__nv_bfloat16> states;  // [rows, 5120]: layer-50 states, the first rows of every clip's Prompt
  std::vector<std::uint8_t> tags;     // [rows]
  std::vector<__nv_bfloat16> kv;      // [layers, 2, 8, rows, 128]: post-norm+RoPE K and raw V
  float position = 0;                 // the MRoPE position the next row resumes at (all three axes)
  std::vector<std::uint8_t> vision_keep;  // sheet vision_keep mask this prefix was encoded with
  std::vector<std::pair<int, int>> grids; // per-sheet patch (h, w) grids
  std::uint64_t pixel_digest = 0;         // FNV-1a 64-bit digest of sheet dimensions & RGB pixels
};

struct Prompt {
  std::vector<__nv_bfloat16> states;  // [rows, 5120]: the hidden state after layer 50, unnormalized
  std::vector<std::uint8_t> tags;     // per row: 0 on vision rows and their start/end tokens, 1 on text
  // Optional PCRG attention saliency (populated only when Clip::capture_saliency is true).
  std::vector<float> attn_l24;        // [rows]: mean prompt->key attention at layer 24
  std::vector<float> attn_l40;        // [rows]: mean prompt->key attention at layer 40
  std::vector<std::int32_t> vision_rows;  // row indices into attn_l24/attn_l40 for all kept vision tokens (sheets, then guide)
  int sheet_vision_count = 0;         // number of leading entries in vision_rows belonging to sheets
};

struct Batch {
  Prefix prefix;
  std::vector<Prompt> prompts;  // one per clip: the prefix rows, then the clip's own
};

struct Encoder;  // the tokenizer and the host weights, open for the engine's lifetime or evicted after prompt encode
struct Close {
  void operator()(Encoder* encoder) const;
};

WeightPrecision default_precision();
std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer,
                                     WeightPrecision precision);
std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer);

// Every clip in one streamed pass over the weights (more passes only when the clips' rows exceed the device's
// row budget): each layer is copied once and runs on the prefix rows (unless `cached` holds this sheet's prefix) and on
// every clip's rows. Every op but attention is per row, and attention tiles each clip from its own first row, so a
// clip's Prompt is bit-identical alone, in any batch, and with a cached or a fresh prefix. A single render is a batch
// of one.
void set_vram_budget(Encoder& encoder, std::size_t bytes);
void release_scratch(Encoder& encoder);

// Analytical peak GPU arena bytes for one pass (budget-aware; requires no loaded weights).
std::size_t estimate_vram_bytes(WeightPrecision precision, int rows, int vision_rows, int cached_rows,
                                std::size_t vram_budget = 0, bool save_prefix = true);

Batch encode(Encoder& encoder, std::span<const Picture> sheets, std::span<const Clip> clips,
             std::optional<Prefix> cached, cudaStream_t stream, bool save_prefix = true,
             std::string_view picture_label = "<Picture %d>: ");
Batch encode(Encoder& encoder, const Picture& sheet, std::span<const Clip> clips, std::optional<Prefix> cached,
             cudaStream_t stream, bool save_prefix = true,
             std::string_view picture_label = "<Picture %d>: ");

}  // namespace h3::text_encoder
