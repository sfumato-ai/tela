#pragma once

#include "core/safetensors.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::h3_refmod_vk {

enum class Kind : std::uint8_t { image, video, audio };

struct Item {
  Kind kind = Kind::image;
  int c = 24;
  int t = 1;
  int h = 0;
  int w = 0;
  int sample_rate = 32000;
  float retention = 1.0f;
  std::string name;
  std::string concept_type = "generic";
  std::string description;
  std::string source;
  std::vector<float> latent;
};

struct Spec {
  std::filesystem::path path;
  float strength = 1.0f;
  int copies = 1;
};

struct Bundle {
  int format_version = 4;
  std::vector<Item> items;
};

Spec parse_spec(std::string_view raw);
Bundle load(const std::filesystem::path& path);
void save(const std::filesystem::path& path, std::span<const Item> items, Dtype dtype = Dtype::f32);

}
