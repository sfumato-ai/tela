#pragma once

#include "engine/palette.h"
#ifndef TELA_BACKEND_VULKAN
#include "gpu/profile.h"
#include "lora/lora.h"
#include "plan/plan.h"
#endif

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tela::engine {

struct BannerLora {
  std::string name;
  double strength = 1.0;
  bool is_branch = false;
};

struct BannerSpec {
  std::string model;
  std::string preset;
  double ready_s = 0.0;
  std::string gpu;
  std::string arch_tag;
  std::string support_note;
  std::string precision;
  std::optional<int> power_limit_w;
  std::string residency;
  std::vector<BannerLora> loras;
  bool is_spark = false;
  float spark_topk = 0.2f;
  int dense_steps = 0;
  std::string attention_extra;
  std::size_t weights_bytes = 0, arena_bytes = 0, peak_bytes = 0, vram_bytes = 0;
  bool is_colour = false;
};

#ifndef TELA_BACKEND_VULKAN
struct Banner {
  std::string model;
  std::string preset;
  double ready_s = 0;
  std::string gpu;
  gpu::Profile profile;
  std::optional<int> power_limit_w;
  std::vector<lora::File> loras;
  plan::Settings attention;
  int dense_steps = 0;
  std::size_t weights_bytes = 0, arena_bytes = 0, peak_bytes = 0, vram_bytes = 0;
  bool is_colour = false;
  bool kernel_image_ok = true;
  int resident_blocks = 0, total_blocks = 0;
};
#endif

struct RenderLine {
  std::string name;
  double output_s = 0;
  double megapixels = 0;
  double total_s = 0;
  double dit_s = 0;
  std::optional<double> encode_s, decode_s;
  std::optional<double> joules;
  int frames = 0;
  std::string vae;
};

bool has_colour(int fd);

std::string banner(const BannerSpec& spec);
#ifndef TELA_BACKEND_VULKAN
std::string banner(const Banner& banner);
#endif
std::string render_line(const RenderLine& line);

}
