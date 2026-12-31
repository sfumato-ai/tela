#pragma once

#include "models/common/cache.h"
#include "models/magi2/schedule.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace tela::models::magi2 {

inline constexpr std::uint32_t k_encode_blob_version = 1;

enum EncodePiece : std::size_t {
  k_piece_prompt = 0,
  k_piece_first_frame = 1,
  k_piece_ref_images = 2,
  k_piece_coords = 3,
  k_encode_piece_count = 4,
};

struct PictureView {
  const std::uint8_t* rgb = nullptr;
  int width = 0;
  int height = 0;
};

struct PromptKeyInput {
  std::filesystem::path text_encoder;
  std::filesystem::path tokenizer;
  std::string_view prompt;
  int tap_layer = 0;
  int text_in_channels = 0;
  std::span<const PictureView> ref_pics;
  std::string_view version{};
};

struct FirstFrameKeyInput {
  bool enabled = false;
  std::filesystem::path video_vae;
  std::filesystem::path first_frame_path;
  PictureView inline_rgb{};
  int width = 0;
  int height = 0;
  int video_in_channels = 0;
  std::string_view version{};
};

struct RefImagesKeyInput {
  std::filesystem::path video_vae;
  int video_in_channels = 0;
  std::span<const PictureView> ref_pics;
  std::string_view version{};
};

struct CoordsKeyInput {
  int lat_t = 0;
  int lat_h = 0;
  int lat_w = 0;
  double fps = 25.0;
  int n_audio = 0;
  int l_text = 0;
  const RefCoordSpecs* ref_specs = nullptr;
};

struct PromptBlob {
  int tokens = 0;
  int hidden = 0;
  std::vector<std::uint16_t> bf16_bits;
};

struct FirstFrameBlob {
  int channels = 0;
  int lat_h = 0;
  int lat_w = 0;
  std::vector<float> latents;
};

struct RefImagesBlob {
  int channels = 0;
  std::vector<std::array<int, 2>> image_hw;
  std::vector<float> rows;
};

cache::Digest prompt_cache_digest(const PromptKeyInput& in);
cache::Digest first_frame_cache_digest(const FirstFrameKeyInput& in);
cache::Digest ref_images_cache_digest(const RefImagesKeyInput& in);
cache::Digest coords_cache_digest(const CoordsKeyInput& in);

std::vector<std::byte> pack_prompt_blob(const PromptBlob& in);
bool unpack_prompt_blob(std::span<const std::byte> blob, int expected_hidden, PromptBlob& out);

std::vector<std::byte> pack_first_frame_blob(const FirstFrameBlob& in);
bool unpack_first_frame_blob(std::span<const std::byte> blob, int expected_channels, int expected_lat_h,
                             int expected_lat_w, FirstFrameBlob& out);

std::vector<std::byte> pack_ref_images_blob(const RefImagesBlob& in);
bool unpack_ref_images_blob(std::span<const std::byte> blob, int expected_channels, std::size_t expected_ref_count,
                            RefImagesBlob& out);

}  // namespace tela::models::magi2
