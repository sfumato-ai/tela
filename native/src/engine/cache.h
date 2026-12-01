// The encoder cache: encode's last output per piece (prompt, sheet, guide, sound), keyed by 32-byte SHA-256 digests
// so raw RGB24 buffers are never retained in RAM.
#pragma once

#include "engine/stages.h"

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace h3::engine {

// One encoder per piece, called by Cache on a miss. Optional prepare runs only when at least one piece missed.
struct Encoders {
  std::function<void(const h3_inputs&, const Geometry&, bool need_prompt, bool need_sheet, bool need_guide, bool need_sound)>
      prepare;
  std::function<Prompt(const h3_inputs&, const Geometry&)> prompt;
  std::function<std::vector<Sheet>(const h3_inputs&, const Geometry&)> sheets;
  std::function<Guide(const h3_inputs&, const Geometry&)> guide;
  std::function<Sound(const h3_inputs&, const Geometry&)> sound;
};

class Cache {
 public:
  // `identity` names active codec paths and options; a piece made by other encoders never hits.
  explicit Cache(std::string identity = {}, Encoders encoders = {}) : identity_(std::move(identity)), encoders_(std::move(encoders)) {}

  struct Result {
    const Encoded& encoded;  // valid until the next refresh
    bool is_hit;             // every piece came from the cache
    double prompt_ms = 0, sheet_ms = 0, guide_ms = 0, sound_ms = 0;
  };
  // Brings every piece up to date with the inputs and logs which pieces hit. A piece whose encoder throws stays as it was.
  // When `is_bypass` is true, every piece encodes fresh without reading or writing cache keys.
  Result refresh(const h3_inputs& inputs, const Geometry& geometry, bool is_bypass = false);

 private:
  enum Piece { prompt, sheet, guide, sound, piece_count };
  using Digest = std::array<std::uint8_t, 32>;
  std::string identity_;
  Encoders encoders_;
  Encoded encoded_;
  std::array<std::optional<Digest>, piece_count> keys_;
};

}  // namespace h3::engine
