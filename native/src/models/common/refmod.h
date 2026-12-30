#pragma once

#include "core/parse.h"
#include "core/safetensors.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::refmod {

inline constexpr int k_max_bundle_members = 256;
inline constexpr int k_max_copies = 10;
inline constexpr int k_default_blur_factor = 8;
inline constexpr std::string_view k_meta_key = "refmod_meta";
inline constexpr std::string_view k_audio_meta_key = "audio_refmod_meta";

struct Schema {
  std::string_view family = "h3";
  int visual_channels = 24;
  int spatial_patch = 2;
  int audio_channels = 32;
  int audio_streams = 2;
  int default_sample_rate = 32000;
  bool requires_vision_tokens = false;
  int vision_dim = 0;
  std::string_view vision_encoder_id = {};
};

enum class Kind : std::uint8_t { image, video, audio };
enum class ComponentFilter : std::uint8_t { all, visual, audio };

enum class CurveDirection : std::uint8_t {
  constant,
  concept_at_start,
  concept_at_middle,
  concept_at_end,
  concept_at_ends,
};

enum class CurveShape : std::uint8_t {
  linear,
  ease,
  sigmoid,
  tanh,
  quadratic,
  cubic,
  exponential,
  stair,
  elastic,
  bump,
  dip,
};

struct CurveSpec {
  CurveDirection direction = CurveDirection::constant;
  CurveShape shape = CurveShape::linear;
  float value = 1.0f;
  bool active = false;
};

struct Item {
  Kind kind = Kind::image;
  int channels = 0;
  int audio_streams = 1;
  int spatial_patch = 2;
  int t = 1;
  int h = 0;
  int w = 0;
  int sample_rate = 0;
  std::vector<float> latent;
  std::vector<float> vision_tokens;
  int vision_rows = 0;
  int vision_dim = 0;
  int vision_grid_h = 0;
  int vision_grid_w = 0;
  std::vector<float> vision_timestamps;
  std::string vision_encoder_id;
  std::string family;
  std::string name;
  std::string mode = "encode";
  std::string source;
  std::string source_shape;
  std::string pool;
  std::string description;
  std::string concept_type = "generic";
  int optimize_steps = 0;
  float retention = 1.0f;
  std::vector<std::string> tags;
  CurveSpec frame_curve;
  CurveSpec step_curve;

  int token_count() const noexcept;
};

struct Spec {
  std::filesystem::path path;
  float strength = 1.0f;
  int copies = 1;
  ComponentFilter filter = ComponentFilter::all;
};

std::string_view kind_name(Kind kind) noexcept;
std::string_view direction_name(CurveDirection direction) noexcept;
std::string_view shape_name(CurveShape shape) noexcept;

std::optional<float> parse_retention_preset(std::string_view text);
std::optional<CurveDirection> parse_curve_direction(std::string_view text);
std::optional<CurveShape> parse_curve_shape(std::string_view text);
std::optional<CurveSpec> parse_legacy_curve(std::string_view text);

double ease(CurveShape shape, double x);
float curve_value_at(const CurveSpec& spec, double x);
std::vector<float> curve_strengths(const CurveSpec& spec, int t);

std::vector<float> blur_visual(std::span<const float> latent, int channels, int t, int h, int w,
                               int factor = k_default_blur_factor);
std::vector<float> blur_audio(std::span<const float> latent, int channels, int audio_streams, int t,
                              int factor = k_default_blur_factor);

std::optional<std::vector<float>> weaken(const Item& item, float strength,
                                         const std::optional<CurveSpec>& curve_override = std::nullopt);
void apply_mask(Item& item, std::span<const std::uint8_t> rgb_mask, int mask_w, int mask_h,
                float bg_retention = 0.0f);

Spec parse_spec(std::string_view text);
std::filesystem::path resolve_path(std::string_view spec, std::span<const parse::ModelRoot> roots,
                                   bool emit_log = true);
inline std::filesystem::path resolve_path(std::string_view spec,
                                          const std::filesystem::path& explicit_models_dir = {},
                                          bool emit_log = true) {
  const auto roots = parse::model_search_roots(explicit_models_dir);
  return resolve_path(spec, roots, emit_log);
}
std::filesystem::path resolve_save_path(std::string_view out_spec,
                                        const std::filesystem::path& explicit_models_dir = {});

std::vector<Item> load(const std::filesystem::path& path, const Schema& expected_schema,
                       ComponentFilter filter = ComponentFilter::all);
void save(const std::filesystem::path& path, std::span<const Item> items, const Schema& schema,
          std::string_view bundle_name = {}, Dtype store_dtype = Dtype::f32);

}  // namespace tela::refmod
