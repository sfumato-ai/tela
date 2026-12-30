#include "models/common/refmod.h"

#include "core/bf16.h"
#include "core/f16.h"
#include "core/json.h"
#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <string>
#include <utility>

namespace tela::refmod {
namespace {

namespace fs = std::filesystem;
using Json = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

constexpr std::size_t k_max_refmod_meta_bytes = std::size_t(16) << 20;

[[noreturn]] void fail(const std::string& msg, std::string param = "refmod") {
  throw parse::ValidationError("refmod: " + msg, std::move(param));
}

constexpr std::array<std::pair<std::string_view, float>, 4> k_retention_presets = {{
    {"fully_preserved", 1.0f},
    {"partially_preserved", 0.7f},
    {"attribute_transfer", 0.4f},
    {"weak_reference", 0.15f},
}};

constexpr std::array<std::pair<std::string_view, CurveDirection>, 5> k_directions = {{
    {"constant", CurveDirection::constant},
    {"concept_at_start", CurveDirection::concept_at_start},
    {"concept_at_middle", CurveDirection::concept_at_middle},
    {"concept_at_end", CurveDirection::concept_at_end},
    {"concept_at_ends", CurveDirection::concept_at_ends},
}};

constexpr std::array<std::pair<std::string_view, CurveShape>, 11> k_shapes = {{
    {"linear", CurveShape::linear},
    {"ease", CurveShape::ease},
    {"sigmoid", CurveShape::sigmoid},
    {"tanh", CurveShape::tanh},
    {"quadratic", CurveShape::quadratic},
    {"cubic", CurveShape::cubic},
    {"exponential", CurveShape::exponential},
    {"stair", CurveShape::stair},
    {"elastic", CurveShape::elastic},
    {"bump", CurveShape::bump},
    {"dip", CurveShape::dip},
}};

bool checked_mul(std::size_t a, std::size_t b, std::size_t& out) noexcept {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) return false;
  out = a * b;
  return true;
}

std::string normalize_family(std::string_view family) {
  return parse::ascii_lower(parse::trim(family));
}

void validate_schema(const Schema& schema, std::string_view who) {
  if (normalize_family(schema.family).empty())
    fail(std::string(who) + ": schema family must not be empty", "family");
  if (schema.visual_channels <= 0 || schema.spatial_patch <= 0)
    fail(std::string(who) + ": schema visual_channels and spatial_patch must be positive");
  if (schema.audio_channels <= 0 || schema.audio_streams <= 0)
    fail(std::string(who) + ": schema audio_channels and audio_streams must be positive");
  if (schema.default_sample_rate <= 0)
    fail(std::string(who) + ": schema default_sample_rate must be positive");
  if (schema.vision_dim < 0)
    fail(std::string(who) + ": schema vision_dim must be non-negative");
}

std::string normalize_mode(std::string_view mode) {
  if (mode == "full" || mode == "Full Reference") return "encode";
  if (mode == "pooled" || mode == "Compressed Reference") return "training";
  return mode.empty() ? std::string("encode") : std::string(mode);
}

std::string vision_tokens_key(std::size_t index) {
  return "item_" + std::to_string(index) + ".vision_tokens";
}

std::size_t expected_floats(const Item& item, std::string_view who) {
  if (item.channels <= 0) fail(std::string(who) + ": latent channels must be positive");
  if (item.kind == Kind::audio) {
    if (item.audio_streams <= 0 || item.t < 1)
      fail(std::string(who) + ": audio_streams and latent_t must be positive");
    std::size_t total = 0;
    if (!checked_mul(std::size_t(item.channels), std::size_t(item.audio_streams), total) ||
        !checked_mul(total, std::size_t(item.t), total))
      fail(std::string(who) + ": audio latent element count overflow");
    return total;
  }
  if (item.spatial_patch <= 0) fail(std::string(who) + ": spatial_patch must be positive");
  if (item.t < 1 || item.h <= 0 || item.w <= 0)
    fail(std::string(who) + ": visual latent dimensions must be positive");
  std::size_t total = 0;
  if (!checked_mul(std::size_t(item.channels), std::size_t(item.t), total) ||
      !checked_mul(total, std::size_t(item.h), total) ||
      !checked_mul(total, std::size_t(item.w), total))
    fail(std::string(who) + ": visual latent element count overflow");
  return total;
}

void validate_item_geometry(const Item& item, std::string_view who) {
  const std::size_t want = expected_floats(item, who);
  if (item.kind == Kind::audio) {
    if (item.latent.size() != want) fail(std::string(who) + ": audio latent float count mismatch");
    return;
  }
  if (item.kind == Kind::image && item.t != 1) fail(std::string(who) + ": image latent_t must be 1");
  if (item.h % item.spatial_patch != 0 || item.w % item.spatial_patch != 0)
    fail(std::string(who) + ": visual latent h/w must be divisible by spatial_patch");
  if (item.latent.size() != want) fail(std::string(who) + ": visual latent float count mismatch");
}

void validate_vision_timestamps(Kind kind, int vision_rows, std::span<const float> timestamps, std::string_view who) {
  if (timestamps.empty()) return;
  if (kind == Kind::image) {
    fail(std::string(who) + ": vision_timestamps must be empty for image items", "vision_timestamps");
  }
  if (kind == Kind::video) {
    if (timestamps.size() > static_cast<std::size_t>(vision_rows) ||
        (vision_rows % static_cast<int>(timestamps.size())) != 0) {
      fail(std::string(who) + ": video vision_rows (" + std::to_string(vision_rows) +
               ") must be a positive multiple of vision_timestamps count (" + std::to_string(timestamps.size()) + ")",
           "vision_timestamps");
    }
  }
  for (float ts : timestamps) {
    if (!std::isfinite(ts) || ts < 0.0f) {
      fail(std::string(who) + ": vision_timestamps must be finite and >= 0", "vision_timestamps");
    }
  }
}

void validate_item_schema(const Item& item, const Schema& schema, std::string_view who) {
  const std::string want_family = normalize_family(schema.family);
  if (!item.family.empty() && normalize_family(item.family) != want_family) {
    fail(std::string(who) + ": item family '" + item.family + "' does not match schema family '" + want_family + "'",
         "family");
  }
  if (!std::isfinite(item.retention)) {
    fail(std::string(who) + ": retention must be finite", "retention");
  }
  if (item.frame_curve.active && !std::isfinite(item.frame_curve.value)) {
    fail(std::string(who) + ": frame_curve.value must be finite", "frame_curve");
  }
  if (item.step_curve.active && !std::isfinite(item.step_curve.value)) {
    fail(std::string(who) + ": step_curve.value must be finite", "step_curve");
  }
  if (item.kind == Kind::audio) {
    if (item.channels != schema.audio_channels) {
      fail(std::string(who) + ": audio channels " + std::to_string(item.channels) + " != expected " +
               std::to_string(schema.audio_channels),
           "channels");
    }
    if (item.audio_streams != schema.audio_streams) {
      fail(std::string(who) + ": audio_streams " + std::to_string(item.audio_streams) + " != expected " +
               std::to_string(schema.audio_streams),
           "audio_streams");
    }
    if (item.sample_rate > 0 && item.sample_rate != schema.default_sample_rate) {
      fail(std::string(who) + ": audio sample_rate " + std::to_string(item.sample_rate) + " != expected " +
               std::to_string(schema.default_sample_rate),
           "sample_rate");
    }
    if (!item.vision_tokens.empty() || item.vision_rows != 0 || item.vision_dim != 0 || item.vision_grid_h != 0 ||
        item.vision_grid_w != 0 || !item.vision_timestamps.empty() || !item.vision_encoder_id.empty()) {
      fail(std::string(who) + ": audio RefMod must not contain vision_tokens", "vision_tokens");
    }
  } else {
    if (item.channels != schema.visual_channels) {
      fail(std::string(who) + ": visual channels " + std::to_string(item.channels) + " != expected " +
               std::to_string(schema.visual_channels),
           "channels");
    }
    if (item.spatial_patch != schema.spatial_patch) {
      fail(std::string(who) + ": spatial_patch " + std::to_string(item.spatial_patch) + " != expected " +
               std::to_string(schema.spatial_patch),
           "spatial_patch");
    }
    const bool has_any_vision = !item.vision_tokens.empty() || item.vision_rows != 0 || item.vision_dim != 0 ||
                                item.vision_grid_h != 0 || item.vision_grid_w != 0 || !item.vision_timestamps.empty() ||
                                !item.vision_encoder_id.empty();
    if (schema.requires_vision_tokens && item.vision_tokens.empty()) {
      fail(std::string(who) + ": missing mandatory vision_tokens for family '" + want_family + "'", "vision_tokens");
    }
    if (has_any_vision) {
      if (item.vision_rows <= 0 || item.vision_dim <= 0) {
        fail(std::string(who) + ": vision_rows and vision_dim must be positive", "vision_tokens");
      }
      std::size_t want_vt = 0;
      if (!checked_mul(std::size_t(item.vision_rows), std::size_t(item.vision_dim), want_vt) ||
          item.vision_tokens.size() != want_vt) {
        fail(std::string(who) + ": vision_tokens element count does not match vision_rows * vision_dim",
             "vision_tokens");
      }
      if (item.vision_grid_h < 0 || item.vision_grid_w < 0 || (item.vision_grid_h == 0) != (item.vision_grid_w == 0)) {
        fail(std::string(who) + ": vision_grid_h and vision_grid_w must both be positive when set", "vision_grid");
      }
      validate_vision_timestamps(item.kind, item.vision_rows, item.vision_timestamps, who);
      if (parse::trim(item.vision_encoder_id).empty()) {
        fail(std::string(who) + ": vision_encoder_id must be non-empty when vision_tokens are present",
             "vision_encoder_id");
      }
      if (schema.vision_dim > 0 && item.vision_dim != schema.vision_dim) {
        fail(std::string(who) + ": vision_dim " + std::to_string(item.vision_dim) + " != expected " +
                 std::to_string(schema.vision_dim),
             "vision_dim");
      }
      if (!schema.vision_encoder_id.empty() && item.vision_encoder_id != schema.vision_encoder_id) {
        fail(std::string(who) + ": vision_encoder_id '" + item.vision_encoder_id + "' != expected '" +
                 std::string(schema.vision_encoder_id) + "'",
             "vision_encoder_id");
      }
    }
  }
  validate_item_geometry(item, who);
}

bool passes_filter(Kind kind, ComponentFilter filter) noexcept {
  if (filter == ComponentFilter::all) return true;
  if (filter == ComponentFilter::audio) return kind == Kind::audio;
  return kind != Kind::audio;
}

double apply_direction(CurveDirection dir, double y) {
  switch (dir) {
    case CurveDirection::constant: return y;
    case CurveDirection::concept_at_end: return y;
    case CurveDirection::concept_at_start: return 1.0 - y;
    case CurveDirection::concept_at_middle: return 1.0 - std::abs(2.0 * y - 1.0);
    case CurveDirection::concept_at_ends: return std::abs(2.0 * y - 1.0);
  }
  return 1.0;
}

std::optional<CurveSpec> parse_curve_json(const Json& entry) {
  if (entry.is_string()) return parse_legacy_curve(entry.get<std::string>());
  if (!entry.is_array() || entry.size() != 3 || !entry[0].is_string() || !entry[1].is_string() || !entry[2].is_number())
    return std::nullopt;
  const auto dir = parse_curve_direction(entry[0].get<std::string>());
  const auto shape = parse_curve_shape(entry[1].get<std::string>());
  if (!dir || !shape) return std::nullopt;
  const float val = entry[2].get<float>();
  if (!std::isfinite(val)) return std::nullopt;
  return CurveSpec{*dir, *shape, std::clamp(val, 0.0f, 1.0f), true};
}

OrderedJson curve_to_json(const CurveSpec& c) {
  return OrderedJson::array({std::string(direction_name(c.direction)), std::string(shape_name(c.shape)), c.value});
}

void parse_config_into(Item& item, const Json& meta) {
  const auto it = meta.find("refmod_config");
  if (it == meta.end()) return;
  Json cfg;
  if (it->is_string()) {
    const std::string& raw = it->get_ref<const std::string&>();
    if (raw.empty()) return;
    try {
      cfg = parse::json_checked(raw, k_max_refmod_meta_bytes);
    } catch (const parse::ValidationError& err) {
      fail("malformed refmod_config JSON: " + std::string(err.what()), "refmod_config");
    }
  } else if (it->is_object()) {
    cfg = *it;
  }
  if (!cfg.is_object()) return;
  if (const auto r = cfg.find("retention"); r != cfg.end()) {
    if (r->is_number()) {
      const float v = r->get<float>();
      if (std::isfinite(v)) item.retention = std::clamp(v, 0.0f, 1.0f);
    } else if (r->is_string()) {
      if (const auto preset = parse_retention_preset(r->get<std::string>())) item.retention = *preset;
    }
  }
  if (const auto c = cfg.find("curve"); c != cfg.end()) {
    if (const auto parsed = parse_curve_json(*c)) item.frame_curve = *parsed;
  }
  if (const auto sc = cfg.find("step_curve"); sc != cfg.end()) {
    if (const auto parsed = parse_curve_json(*sc)) item.step_curve = *parsed;
  }
}

std::string str_or(const Json& obj, const char* key, std::string_view fallback = {}) {
  const auto it = obj.find(key);
  return (it != obj.end() && it->is_string()) ? it->get<std::string>() : std::string(fallback);
}

bool json_int_in_range(const Json& node, int& out) {
  if (node.is_number_unsigned()) {
    const std::uint64_t val = node.get<std::uint64_t>();
    if (val > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) return false;
    out = static_cast<int>(val);
    return true;
  }
  if (node.is_number_integer()) {
    const std::int64_t val = node.get<std::int64_t>();
    if (val < std::numeric_limits<int>::min() || val > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(val);
    return true;
  }
  return false;
}

int int_or(const Json& obj, const char* key, int fallback) {
  const auto it = obj.find(key);
  if (it == obj.end()) return fallback;
  int value = fallback;
  return json_int_in_range(*it, value) ? value : fallback;
}

std::string read_family_metadata(const Json& obj, std::string_view who, bool default_legacy_h3) {
  const auto it = obj.find("family");
  if (it == obj.end()) return default_legacy_h3 ? std::string("h3") : std::string{};
  if (!it->is_string()) fail(std::string(who) + ": metadata 'family' must be a string", "family");
  const std::string fam = normalize_family(it->get<std::string>());
  if (fam.empty()) fail(std::string(who) + ": metadata 'family' must not be empty", "family");
  return fam;
}

void check_family_matches(const std::string& actual, const std::string& expected, std::string_view who) {
  if (actual != expected) {
    fail(std::string(who) + ": RefMod family '" + actual + "' does not match expected family '" + expected + "'",
         "family");
  }
}

Kind infer_kind(const Json& meta, const TensorView& view) {
  const auto it = meta.find("kind");
  if (it != meta.end() && it->is_string()) {
    const std::string k = it->get<std::string>();
    if (k == "audio") return Kind::audio;
    if (k == "image") return Kind::image;
    if (k == "video") return Kind::video;
    if (!k.empty()) fail("unknown RefMod kind '" + k + "'");
  }
  if (view.shape.size() == 3 || view.shape.size() == 4) return Kind::audio;
  if (view.shape.size() == 5) return view.shape[2] == 1 ? Kind::image : Kind::video;
  fail("cannot infer RefMod kind from metadata or tensor shape");
}

std::vector<std::int64_t> latent_shape_for(const Item& item, const Schema& schema) {
  if (item.kind == Kind::audio) {
    if (schema.audio_streams == 1) return {1, schema.audio_channels, item.t};
    return {1, schema.audio_channels, schema.audio_streams, item.t};
  }
  return {1, schema.visual_channels, item.t, item.h, item.w};
}

void load_vision_tokens(Item& item, const Json& meta, const Safetensors& st, std::size_t item_index,
                        const Schema& expected_schema, std::string_view who) {
  const std::string vt_key = vision_tokens_key(item_index);
  const bool has_vt_tensor = st.has(vt_key);
  const bool has_vt_meta = meta.contains("vision_encoder_id") || meta.contains("vision_rows") ||
                           meta.contains("vision_dim") || meta.contains("vision_grid_h") ||
                           meta.contains("vision_grid_w") || meta.contains("vision_timestamps");

  if (item.kind == Kind::audio) {
    if (has_vt_tensor || has_vt_meta) {
      fail(std::string(who) + ": audio RefMod must not contain vision_tokens", "vision_tokens");
    }
    return;
  }

  if (expected_schema.requires_vision_tokens && !has_vt_tensor) {
    fail(std::string(who) + ": missing mandatory tensor '" + vt_key + "' for family '" +
             normalize_family(expected_schema.family) + "'",
         "vision_tokens");
  }
  if (has_vt_meta && !has_vt_tensor) {
    fail(std::string(who) + ": metadata declares vision_tokens but tensor '" + vt_key + "' is missing",
         "vision_tokens");
  }
  if (!has_vt_tensor) return;

  const TensorView& vt_view = st.at(vt_key);
  if (vt_view.dtype != Dtype::bf16 && vt_view.dtype != Dtype::f32) {
    fail(std::string(who) + ": " + vt_key + " dtype must be BF16 or F32 (got " + dtype_name(vt_view.dtype) + ")",
         "vision_tokens");
  }
  if (vt_view.shape.size() != 2 || vt_view.shape[0] <= 0 || vt_view.shape[1] <= 0 ||
      vt_view.shape[0] > std::numeric_limits<int>::max() || vt_view.shape[1] > std::numeric_limits<int>::max()) {
    fail(std::string(who) + ": " + vt_key + " must have 2-D positive shape [vision_rows, vision_dim]",
         "vision_tokens");
  }

  const int rows = static_cast<int>(vt_view.shape[0]);
  const int dim = static_cast<int>(vt_view.shape[1]);

  const auto enc_it = meta.find("vision_encoder_id");
  if (enc_it == meta.end() || !enc_it->is_string() || parse::trim(enc_it->get<std::string>()).empty()) {
    fail(std::string(who) + ": missing or empty metadata 'vision_encoder_id'", "vision_encoder_id");
  }
  const std::string encoder_id = enc_it->get<std::string>();
  if (!expected_schema.vision_encoder_id.empty() && encoder_id != expected_schema.vision_encoder_id) {
    fail(std::string(who) + ": vision_encoder_id '" + encoder_id + "' does not match expected '" +
             std::string(expected_schema.vision_encoder_id) + "'",
         "vision_encoder_id");
  }

  if (const auto r_it = meta.find("vision_rows"); r_it != meta.end()) {
    int meta_rows = 0;
    if (!json_int_in_range(*r_it, meta_rows) || meta_rows != rows) {
      fail(std::string(who) + ": metadata 'vision_rows' does not match tensor shape", "vision_rows");
    }
  }
  if (const auto d_it = meta.find("vision_dim"); d_it != meta.end()) {
    int meta_dim = 0;
    if (!json_int_in_range(*d_it, meta_dim) || meta_dim != dim) {
      fail(std::string(who) + ": metadata 'vision_dim' does not match tensor shape", "vision_dim");
    }
  }
  if (expected_schema.vision_dim > 0 && dim != expected_schema.vision_dim) {
    fail(std::string(who) + ": vision_dim " + std::to_string(dim) + " != expected " +
             std::to_string(expected_schema.vision_dim),
         "vision_dim");
  }

  std::size_t want_elems = 0;
  if (!checked_mul(std::size_t(rows), std::size_t(dim), want_elems)) {
    fail(std::string(who) + ": vision_tokens element count overflow", "vision_tokens");
  }
  const std::size_t elem_bytes = vt_view.dtype == Dtype::f32 ? sizeof(float) : std::size_t{2};
  std::size_t want_bytes = 0;
  if (!checked_mul(want_elems, elem_bytes, want_bytes) || vt_view.bytes != want_bytes) {
    fail(std::string(who) + ": " + vt_key + " byte length mismatch", "vision_tokens");
  }

  item.vision_rows = rows;
  item.vision_dim = dim;
  item.vision_encoder_id = encoder_id;
  const auto gh_it = meta.find("vision_grid_h");
  const auto gw_it = meta.find("vision_grid_w");
  if ((gh_it != meta.end()) != (gw_it != meta.end())) {
    fail(std::string(who) + ": metadata 'vision_grid_h' and 'vision_grid_w' must both be present", "vision_grid");
  }
  if (gh_it != meta.end()) {
    int gh = 0;
    int gw = 0;
    if (!json_int_in_range(*gh_it, gh) || !json_int_in_range(*gw_it, gw) || gh <= 0 || gw <= 0) {
      fail(std::string(who) + ": metadata 'vision_grid_h'/'vision_grid_w' must be positive integers", "vision_grid");
    }
    item.vision_grid_h = gh;
    item.vision_grid_w = gw;
  }
  if (const auto ts_it = meta.find("vision_timestamps"); ts_it != meta.end()) {
    if (!ts_it->is_array()) {
      fail(std::string(who) + ": metadata 'vision_timestamps' must be a JSON array", "vision_timestamps");
    }
    if (!ts_it->empty() && item.kind == Kind::image) {
      fail(std::string(who) + ": vision_timestamps must be empty for image items", "vision_timestamps");
    }
    if (!ts_it->empty() && item.kind == Kind::video &&
        (ts_it->size() > static_cast<std::size_t>(rows) || (rows % static_cast<int>(ts_it->size())) != 0)) {
      fail(std::string(who) + ": video vision_rows (" + std::to_string(rows) +
               ") must be a positive multiple of vision_timestamps count (" + std::to_string(ts_it->size()) + ")",
           "vision_timestamps");
    }
    item.vision_timestamps.reserve(ts_it->size());
    for (const Json& elem : *ts_it) {
      if (!elem.is_number()) {
        fail(std::string(who) + ": metadata 'vision_timestamps' entries must be finite numbers >= 0",
             "vision_timestamps");
      }
      const float ts = elem.get<float>();
      if (!std::isfinite(ts) || ts < 0.0f) {
        fail(std::string(who) + ": metadata 'vision_timestamps' entries must be finite numbers >= 0",
             "vision_timestamps");
      }
      item.vision_timestamps.push_back(ts);
    }
    validate_vision_timestamps(item.kind, item.vision_rows, item.vision_timestamps, who);
  }
  item.vision_tokens = read_as<float>(st, vt_key);
  if (item.vision_tokens.size() != want_elems) {
    fail(std::string(who) + ": " + vt_key + " decoded float count mismatch", "vision_tokens");
  }
}

Item parse_item(const Json& meta, const Safetensors& st, std::string_view tensor_name, std::size_t item_index,
                const Schema& expected_schema, std::string_view fallback_name) {
  const TensorView& view = st.at(tensor_name);
  if (!is_float_dtype(view.dtype)) {
    fail(std::string(tensor_name) + ": latent tensor dtype must be F32, F16, or BF16 (got " +
             dtype_name(view.dtype) + ")",
         "dtype");
  }
  Item item;
  item.kind = infer_kind(meta, view);
  item.family = normalize_family(expected_schema.family);
  item.spatial_patch = expected_schema.spatial_patch;

  if (item.kind == Kind::audio) {
    item.channels = expected_schema.audio_channels;
    item.audio_streams = expected_schema.audio_streams;
    if (expected_schema.audio_streams == 1) {
      if (view.shape.size() != 3 || view.shape[0] != 1 || view.shape[1] != expected_schema.audio_channels ||
          view.shape[2] < 1 || view.shape[2] > std::numeric_limits<int>::max()) {
        fail(std::string(tensor_name) + ": expected 3-D audio tensor [1," +
                 std::to_string(expected_schema.audio_channels) + ",T] (got " + format_shape(view.shape) + ")",
             "shape");
      }
      item.t = static_cast<int>(view.shape[2]);
    } else {
      if (view.shape.size() != 4 || view.shape[0] != 1 || view.shape[1] != expected_schema.audio_channels ||
          view.shape[2] != expected_schema.audio_streams || view.shape[3] < 1 ||
          view.shape[3] > std::numeric_limits<int>::max()) {
        fail(std::string(tensor_name) + ": expected 4-D audio tensor [1," +
                 std::to_string(expected_schema.audio_channels) + "," +
                 std::to_string(expected_schema.audio_streams) + ",T] (got " + format_shape(view.shape) + ")",
             "shape");
      }
      item.t = static_cast<int>(view.shape[3]);
    }
    item.h = item.w = 0;
  } else {
    item.channels = expected_schema.visual_channels;
    item.audio_streams = 1;
    if (view.shape.size() != 5 || view.shape[0] != 1 || view.shape[1] != expected_schema.visual_channels ||
        view.shape[2] < 1 || view.shape[3] < 1 || view.shape[4] < 1 ||
        view.shape[2] > std::numeric_limits<int>::max() || view.shape[3] > std::numeric_limits<int>::max() ||
        view.shape[4] > std::numeric_limits<int>::max() || view.shape[3] % expected_schema.spatial_patch != 0 ||
        view.shape[4] % expected_schema.spatial_patch != 0) {
      fail(std::string(tensor_name) + ": expected 5-D visual tensor [1," +
               std::to_string(expected_schema.visual_channels) + ",T,H,W] with H/W divisible by " +
               std::to_string(expected_schema.spatial_patch) + " (got " + format_shape(view.shape) + ")",
           "shape");
    }
    if (item.kind == Kind::image && view.shape[2] != 1) {
      fail(std::string(tensor_name) + ": image RefMod must have T == 1", "shape");
    }
    item.t = static_cast<int>(view.shape[2]);
    item.h = static_cast<int>(view.shape[3]);
    item.w = static_cast<int>(view.shape[4]);
  }

  if (const auto sr_it = meta.find("sample_rate"); sr_it != meta.end()) {
    int sample_rate = 0;
    if (!json_int_in_range(*sr_it, sample_rate) || sample_rate <= 0) {
      fail(std::string(tensor_name) + ": metadata 'sample_rate' must be a positive integer", "sample_rate");
    }
    item.sample_rate = sample_rate;
    if (item.kind == Kind::audio && item.sample_rate != expected_schema.default_sample_rate) {
      fail(std::string(tensor_name) + ": audio sample_rate " + std::to_string(item.sample_rate) + " != expected " +
               std::to_string(expected_schema.default_sample_rate),
           "sample_rate");
    }
  } else {
    item.sample_rate = expected_schema.default_sample_rate;
  }

  item.latent = read_as<float>(st, tensor_name);
  item.name = str_or(meta, "name", fallback_name);
  item.mode = normalize_mode(str_or(meta, "mode", "encode"));
  item.source = str_or(meta, "source");
  item.source_shape = str_or(meta, "source_shape");
  item.pool = str_or(meta, "pool");
  item.optimize_steps = int_or(meta, "optimize_steps", 0);
  item.description = str_or(meta, "description");
  item.concept_type = str_or(meta, "concept_type", item.kind == Kind::audio ? "voice" : "generic");
  if (const auto tags = meta.find("tags"); tags != meta.end() && tags->is_array()) {
    for (const auto& tag : *tags)
      if (tag.is_string()) item.tags.push_back(tag.get<std::string>());
  }
  parse_config_into(item, meta);
  load_vision_tokens(item, meta, st, item_index, expected_schema, tensor_name);
  validate_item_schema(item, expected_schema, tensor_name);
  return item;
}

OrderedJson item_metadata_json(const Item& item, const Schema& schema) {
  OrderedJson meta = OrderedJson::object();
  meta["family"] = normalize_family(schema.family);
  meta["name"] = item.name;
  meta["kind"] = std::string(kind_name(item.kind));
  meta["latent_h"] = item.h;
  meta["latent_w"] = item.w;
  meta["latent_t"] = item.t;
  meta["mode"] = item.mode.empty() ? std::string("encode") : item.mode;
  meta["source"] = item.source;
  meta["source_shape"] = item.source_shape;
  meta["pool"] = item.pool;
  meta["optimize_steps"] = item.optimize_steps;
  meta["tags"] = item.tags;
  meta["description"] = item.description;
  meta["concept_type"] = item.concept_type.empty() ? std::string("generic") : item.concept_type;
  meta["_format_version"] = 4;
  meta["sample_rate"] = item.sample_rate > 0 ? item.sample_rate : schema.default_sample_rate;
  if (!item.vision_tokens.empty()) {
    meta["vision_encoder_id"] = item.vision_encoder_id;
    meta["vision_rows"] = item.vision_rows;
    meta["vision_dim"] = item.vision_dim;
    if (item.vision_grid_h > 0 && item.vision_grid_w > 0) {
      meta["vision_grid_h"] = item.vision_grid_h;
      meta["vision_grid_w"] = item.vision_grid_w;
    }
    if (!item.vision_timestamps.empty()) {
      meta["vision_timestamps"] = item.vision_timestamps;
    }
  }
  OrderedJson cfg = OrderedJson::object();
  if (item.retention < 0.9999f) cfg["retention"] = item.retention;
  if (item.frame_curve.active) cfg["curve"] = curve_to_json(item.frame_curve);
  if (item.step_curve.active) cfg["step_curve"] = curve_to_json(item.step_curve);
  if (!cfg.empty()) meta["refmod_config"] = cfg.dump();
  return meta;
}

Json read_meta_json(const Safetensors& st, const fs::path& path) {
  const std::string path_u8 = parse::utf8_from_path(path);
  const auto& hdr = st.metadata();
  for (std::string_view key : {k_meta_key, k_audio_meta_key}) {
    if (const auto it = hdr.find(std::string(key)); it != hdr.end()) {
      Json parsed;
      try {
        parsed = parse::json_checked(it->second, k_max_refmod_meta_bytes);
      } catch (const parse::ValidationError& err) {
        fail(path_u8 + ": malformed JSON in metadata key '" + std::string(key) + "': " + err.what());
      }
      if (!parsed.is_object()) fail(path_u8 + ": metadata key '" + std::string(key) + "' must be a JSON object");
      return parsed;
    }
  }
  fs::path sidecar = path;
  sidecar.replace_extension(".json");
  std::error_code ec;
  if (fs::is_regular_file(sidecar, ec) && !ec) {
    std::string raw;
    try {
      raw = os::read_file_bounded(sidecar, k_max_refmod_meta_bytes, "refmod sidecar");
    } catch (const std::exception& err) {
      fail(path_u8 + ": failed reading sidecar .json: " + err.what());
    }
    Json parsed;
    try {
      parsed = parse::json_checked(raw, k_max_refmod_meta_bytes);
    } catch (const parse::ValidationError& err) {
      fail(path_u8 + ": malformed sidecar .json: " + err.what());
    }
    if (!parsed.is_object()) fail(path_u8 + ": sidecar .json must be a JSON object");
    return parsed;
  }
  fail(path_u8 + ": missing RefMod metadata (header '" + std::string(k_meta_key) + "' or sidecar .json)");
}

void write_tensor_data(SafetensorsStreamWriter& writer, std::span<const float> src, Dtype dtype) {
  if (dtype == Dtype::f32) {
    writer.write_host(src.data(), src.size() * sizeof(float));
    return;
  }
  if (dtype == Dtype::f16) {
    std::vector<std::uint16_t> tmp(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) tmp[i] = f16::from_f32(src[i]);
    writer.write_host(tmp.data(), tmp.size() * sizeof(std::uint16_t));
    return;
  }
  if (dtype == Dtype::bf16) {
    std::vector<std::uint16_t> tmp(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) tmp[i] = bf16::from_f32(src[i]);
    writer.write_host(tmp.data(), tmp.size() * sizeof(std::uint16_t));
    return;
  }
  fail("unsupported RefMod save dtype (must be F32, F16, or BF16)");
}

std::size_t dtype_elem_bytes(Dtype dtype) {
  if (dtype == Dtype::f32) return sizeof(float);
  if (dtype == Dtype::f16 || dtype == Dtype::bf16) return 2;
  fail("unsupported RefMod save dtype (must be F32, F16, or BF16)");
}

void upsample_1d_linear(const float* src, int in_n, float* dst, int out_n) {
  if (in_n == 1) {
    std::fill_n(dst, out_n, src[0]);
    return;
  }
  const float scale = float(in_n) / float(out_n);
  for (int i = 0; i < out_n; ++i) {
    const float coord = std::clamp((float(i) + 0.5f) * scale - 0.5f, 0.0f, float(in_n - 1));
    const int i0 = static_cast<int>(std::floor(coord));
    const int i1 = std::min(i0 + 1, in_n - 1);
    const float weight = coord - float(i0);
    dst[i] = (1.0f - weight) * src[i0] + weight * src[i1];
  }
}

void blur_plane_2d(const float* src, float* dst, int h, int w, int sh, int sw,
                   std::vector<float>& pooled, std::vector<float>& row_buf) {
  pooled.resize(std::size_t(sh) * std::size_t(sw));
  for (int oy = 0; oy < sh; ++oy) {
    const int y0 = (oy * h) / sh;
    const int y1 = ((oy + 1) * h + sh - 1) / sh;
    for (int ox = 0; ox < sw; ++ox) {
      const int x0 = (ox * w) / sw;
      const int x1 = ((ox + 1) * w + sw - 1) / sw;
      double sum = 0.0;
      for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) sum += src[std::size_t(y) * std::size_t(w) + std::size_t(x)];
      pooled[std::size_t(oy) * std::size_t(sw) + std::size_t(ox)] = float(sum / double((y1 - y0) * (x1 - x0)));
    }
  }
  row_buf.resize(std::size_t(sh) * std::size_t(w));
  for (int oy = 0; oy < sh; ++oy) {
    upsample_1d_linear(pooled.data() + std::size_t(oy) * std::size_t(sw), sw,
                       row_buf.data() + std::size_t(oy) * std::size_t(w), w);
  }
  if (sh == 1) {
    for (int y = 0; y < h; ++y) std::copy_n(row_buf.data(), w, dst + std::size_t(y) * std::size_t(w));
    return;
  }
  const float scale_y = float(sh) / float(h);
  for (int y = 0; y < h; ++y) {
    const float cy = std::clamp((float(y) + 0.5f) * scale_y - 0.5f, 0.0f, float(sh - 1));
    const int y0 = static_cast<int>(std::floor(cy));
    const int y1 = std::min(y0 + 1, sh - 1);
    const float wy = cy - float(y0);
    const float* r0 = row_buf.data() + std::size_t(y0) * std::size_t(w);
    const float* r1 = row_buf.data() + std::size_t(y1) * std::size_t(w);
    float* out = dst + std::size_t(y) * std::size_t(w);
    for (int x = 0; x < w; ++x) out[x] = (1.0f - wy) * r0[x] + wy * r1[x];
  }
}

std::string ensure_safetensors_ext(std::string_view name) {
  const std::string low = parse::ascii_lower(name);
  if (low.ends_with(".safetensors")) return std::string(name);
  return std::string(name) + ".safetensors";
}

}  // namespace

int Item::token_count() const noexcept {
  if (kind == Kind::audio) return std::max(1, audio_streams) * t;
  const int patch = std::max(1, spatial_patch);
  return t * (h / patch) * (w / patch);
}

std::string_view kind_name(Kind kind) noexcept {
  switch (kind) {
    case Kind::image: return "image";
    case Kind::video: return "video";
    case Kind::audio: return "audio";
  }
  return "image";
}

std::string_view direction_name(CurveDirection direction) noexcept {
  for (const auto& [name, val] : k_directions)
    if (val == direction) return name;
  return "constant";
}

std::string_view shape_name(CurveShape shape) noexcept {
  for (const auto& [name, val] : k_shapes)
    if (val == shape) return name;
  return "linear";
}

std::optional<float> parse_retention_preset(std::string_view text) {
  const std::string low = parse::ascii_lower(text);
  for (const auto& [name, val] : k_retention_presets)
    if (low == name) return val;
  return std::nullopt;
}

std::optional<CurveDirection> parse_curve_direction(std::string_view text) {
  const std::string low = parse::ascii_lower(text);
  if (low == "decrease") return CurveDirection::concept_at_start;
  if (low == "increase") return CurveDirection::concept_at_end;
  for (const auto& [name, val] : k_directions)
    if (low == name) return val;
  return std::nullopt;
}

std::optional<CurveShape> parse_curve_shape(std::string_view text) {
  const std::string low = parse::ascii_lower(text);
  for (const auto& [name, val] : k_shapes)
    if (low == name) return val;
  return std::nullopt;
}

std::optional<CurveSpec> parse_legacy_curve(std::string_view text) {
  const std::string low = parse::ascii_lower(text);
  if (low == "flat") return CurveSpec{CurveDirection::constant, CurveShape::linear, 1.0f, true};
  if (low == "fade_in") return CurveSpec{CurveDirection::concept_at_end, CurveShape::linear, 1.0f, true};
  if (low == "fade_out") return CurveSpec{CurveDirection::concept_at_start, CurveShape::linear, 1.0f, true};
  if (low == "bump") return CurveSpec{CurveDirection::concept_at_end, CurveShape::bump, 1.0f, true};
  if (low == "dip") return CurveSpec{CurveDirection::constant, CurveShape::dip, 1.0f, true};
  return std::nullopt;
}

double ease(CurveShape shape, double x) {
  switch (shape) {
    case CurveShape::linear: return x;
    case CurveShape::ease: return x * x * (3.0 - 2.0 * x);
    case CurveShape::sigmoid: return 1.0 / (1.0 + std::exp(-12.0 * (x - 0.5)));
    case CurveShape::tanh: return 0.5 * (std::tanh(8.0 * (x - 0.5)) + 1.0);
    case CurveShape::quadratic: return x * x;
    case CurveShape::cubic: return x * x * x;
    case CurveShape::exponential: return std::exp2(x) - 1.0;
    case CurveShape::stair: return std::min(1.0, std::floor(x * 4.0) / 3.0);
    case CurveShape::elastic:
      if (x <= 0.0) return 0.0;
      if (x >= 1.0) return 1.0;
      return std::exp2(-10.0 * x) * std::sin((x * 10.0 - 0.75) * (2.0 * std::numbers::pi / 3.0)) + 1.0;
    case CurveShape::bump: return 1.0 - std::abs(2.0 * x - 1.0);
    case CurveShape::dip: return std::abs(2.0 * x - 1.0);
  }
  return x;
}

float curve_value_at(const CurveSpec& spec, double x) {
  if (!spec.active) return 1.0f;
  const double v = double(spec.value);
  if (spec.direction == CurveDirection::constant) {
    if (spec.shape == CurveShape::linear) return float(std::clamp(v, 0.0, 1.0));
    return float(std::clamp(v * ease(spec.shape, x), 0.0, 1.0));
  }
  const double y = ease(spec.shape, x);
  return float(std::clamp(v * apply_direction(spec.direction, y), 0.0, 1.0));
}

std::vector<float> curve_strengths(const CurveSpec& spec, int t) {
  if (!spec.active || t <= 1) return {};
  if (spec.direction == CurveDirection::constant && spec.shape == CurveShape::linear) {
    if (spec.value >= 1.0f) return {};
    return std::vector<float>(std::size_t(t), std::clamp(spec.value, 0.0f, 1.0f));
  }
  std::vector<float> out(static_cast<std::size_t>(t));
  for (int i = 0; i < t; ++i) out[std::size_t(i)] = curve_value_at(spec, double(i) / double(t - 1));
  return out;
}

std::vector<float> blur_visual(std::span<const float> latent, int channels, int t, int h, int w, int factor) {
  if (channels < 1 || t < 1 || h < 1 || w < 1 || factor < 1)
    fail("blur_visual: invalid dimensions");
  std::size_t total = 0;
  if (!checked_mul(std::size_t(channels), std::size_t(t), total) ||
      !checked_mul(total, std::size_t(h), total) ||
      !checked_mul(total, std::size_t(w), total) ||
      latent.size() != total)
    fail("blur_visual: invalid dimensions or latent size");
  const int sh = std::max(1, h / factor);
  const int sw = std::max(1, w / factor);
  std::vector<float> out(total);
  std::vector<float> pooled, row_buf;
  const std::size_t plane = std::size_t(h) * std::size_t(w);
  const std::size_t planes = std::size_t(channels) * std::size_t(t);
  for (std::size_t p = 0; p < planes; ++p)
    blur_plane_2d(latent.data() + p * plane, out.data() + p * plane, h, w, sh, sw, pooled, row_buf);
  return out;
}

std::vector<float> blur_audio(std::span<const float> latent, int channels, int audio_streams, int t, int factor) {
  if (channels < 1 || audio_streams < 1 || t < 1 || factor < 1)
    fail("blur_audio: invalid dimensions");
  std::size_t rows = 0;
  std::size_t total = 0;
  if (!checked_mul(std::size_t(channels), std::size_t(audio_streams), rows) ||
      !checked_mul(rows, std::size_t(t), total) ||
      latent.size() != total)
    fail("blur_audio: invalid dimensions or latent size");
  if (t <= 1) return std::vector<float>(latent.begin(), latent.end());
  const int st = std::max(1, t / factor);
  std::vector<float> out(total);
  std::vector<float> pooled(static_cast<std::size_t>(st));
  for (std::size_t r = 0; r < rows; ++r) {
    const float* src = latent.data() + r * std::size_t(t);
    for (int o = 0; o < st; ++o) {
      const int t0 = (o * t) / st;
      const int t1 = ((o + 1) * t + st - 1) / st;
      double sum = 0.0;
      for (int k = t0; k < t1; ++k) sum += src[k];
      pooled[std::size_t(o)] = float(sum / double(t1 - t0));
    }
    upsample_1d_linear(pooled.data(), st, out.data() + r * std::size_t(t), t);
  }
  return out;
}

std::optional<std::vector<float>> weaken(const Item& item, float strength,
                                         const std::optional<CurveSpec>& curve_override) {
  validate_item_geometry(item, item.name.empty() ? "item" : item.name);
  if (!std::isfinite(strength)) fail("weaken: strength must be finite", "strength");
  if (!std::isfinite(item.retention)) fail("weaken: item.retention must be finite", "retention");
  const CurveSpec curve = curve_override ? *curve_override : item.frame_curve;
  if (curve.active && !std::isfinite(curve.value)) fail("weaken: curve.value must be finite", "curve");
  float eff = std::clamp(strength * item.retention, 0.0f, 1.0f);
  if (eff <= 0.0f) return std::nullopt;
  if (item.t <= 1 && curve.active && curve.direction != CurveDirection::constant)
    eff = std::min(eff, std::clamp(curve.value, 0.0f, 1.0f));
  if (eff <= 0.0f) return std::nullopt;

  const std::vector<float> frame_w =
      (item.t > 1 && curve.active) ? curve_strengths(curve, item.t) : std::vector<float>{};
  if (!frame_w.empty()) {
    std::vector<float> weights(frame_w.size());
    bool any_weak = false;
    for (std::size_t i = 0; i < frame_w.size(); ++i) {
      weights[i] = std::clamp(eff * frame_w[i], 0.0f, 1.0f);
      if (weights[i] < 1.0f) any_weak = true;
    }
    if (!any_weak) return item.latent;
    const std::vector<float> blurred =
        item.kind == Kind::audio
            ? blur_audio(item.latent, item.channels, item.audio_streams, item.t)
            : blur_visual(item.latent, item.channels, item.t, item.h, item.w);
    std::vector<float> out(item.latent.size());
    if (item.kind == Kind::audio) {
      const std::size_t rows = std::size_t(item.channels) * std::size_t(item.audio_streams);
      for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t base = r * std::size_t(item.t);
        for (int k = 0; k < item.t; ++k) {
          const float weight = weights[std::size_t(k)];
          out[base + std::size_t(k)] =
              weight * item.latent[base + std::size_t(k)] + (1.0f - weight) * blurred[base + std::size_t(k)];
        }
      }
    } else {
      const std::size_t hw = std::size_t(item.h) * std::size_t(item.w);
      for (int c = 0; c < item.channels; ++c) {
        for (int k = 0; k < item.t; ++k) {
          const float weight = weights[std::size_t(k)];
          const std::size_t base = (std::size_t(c) * std::size_t(item.t) + std::size_t(k)) * hw;
          for (std::size_t p = 0; p < hw; ++p)
            out[base + p] = weight * item.latent[base + p] + (1.0f - weight) * blurred[base + p];
        }
      }
    }
    return out;
  }

  if (eff >= 1.0f) return item.latent;
  const std::vector<float> blurred =
      item.kind == Kind::audio
          ? blur_audio(item.latent, item.channels, item.audio_streams, item.t)
          : blur_visual(item.latent, item.channels, item.t, item.h, item.w);
  std::vector<float> out(item.latent.size());
  for (std::size_t i = 0; i < out.size(); ++i) out[i] = eff * item.latent[i] + (1.0f - eff) * blurred[i];
  return out;
}

void apply_mask(Item& item, std::span<const std::uint8_t> rgb_mask, int mask_w, int mask_h, float bg_retention) {
  if (item.kind == Kind::audio) fail("apply_mask: audio RefMod does not accept a spatial mask");
  validate_item_geometry(item, "apply_mask");
  if (!std::isfinite(bg_retention)) fail("apply_mask: bg_retention must be finite", "bg_retention");
  if (mask_w <= 0 || mask_h <= 0 || rgb_mask.size() != std::size_t(mask_w) * std::size_t(mask_h) * 3)
    fail("apply_mask: invalid RGB mask dimensions");
  const float bg = std::clamp(bg_retention, 0.0f, 1.0f);
  std::vector<float> mask_grid(std::size_t(item.h) * std::size_t(item.w));
  for (int oy = 0; oy < item.h; ++oy) {
    const int y0 = (oy * mask_h) / item.h;
    const int y1 = std::max(y0 + 1, ((oy + 1) * mask_h + item.h - 1) / item.h);
    for (int ox = 0; ox < item.w; ++ox) {
      const int x0 = (ox * mask_w) / item.w;
      const int x1 = std::max(x0 + 1, ((ox + 1) * mask_w + item.w - 1) / item.w);
      double sum = 0.0;
      for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
          const std::size_t idx = (std::size_t(y) * std::size_t(mask_w) + std::size_t(x)) * 3;
          sum += (0.299 * rgb_mask[idx] + 0.587 * rgb_mask[idx + 1] + 0.114 * rgb_mask[idx + 2]) / 255.0;
        }
      }
      const float avg = float(sum / double((y1 - y0) * (x1 - x0)));
      mask_grid[std::size_t(oy) * std::size_t(item.w) + std::size_t(ox)] =
          std::clamp(bg + (1.0f - bg) * avg, 0.0f, 1.0f);
    }
  }
  const std::vector<float> blurred = blur_visual(item.latent, item.channels, item.t, item.h, item.w);
  const std::size_t hw = std::size_t(item.h) * std::size_t(item.w);
  const std::size_t planes = std::size_t(item.channels) * std::size_t(item.t);
  for (std::size_t pl = 0; pl < planes; ++pl) {
    const std::size_t base = pl * hw;
    for (std::size_t p = 0; p < hw; ++p)
      item.latent[base + p] = mask_grid[p] * item.latent[base + p] + (1.0f - mask_grid[p]) * blurred[base + p];
  }
}

Spec parse_spec(std::string_view text) {
  if (text.empty()) parse::fail("refmod", text, "is empty");
  const std::size_t base_start = parse::path_modifier_start(text, true);
  std::vector<std::string_view> tail;
  for (std::size_t from = base_start;;) {
    const std::size_t at = text.find(':', from);
    tail.push_back(text.substr(from, at == std::string_view::npos ? at : at - from));
    if (at == std::string_view::npos) break;
    from = at + 1;
  }
  if (tail[0].empty() || tail.size() > 3)
    parse::fail("refmod", text, "wanted <name|path>[:strength[:copies]]");
  Spec spec;
  spec.path = parse::path_from_utf8(text.substr(0, base_start + tail[0].size()));
  if (tail.size() > 1 && !tail[1].empty()) {
    spec.strength = parse::number<float>("refmod", text, tail[1]);
    if (!(spec.strength >= 0.0f && spec.strength <= 1.0f))
      parse::fail("refmod", text, "strength must be in [0, 1]");
  }
  if (tail.size() > 2 && !tail[2].empty()) {
    spec.copies = parse::number<int>("refmod", text, tail[2]);
    if (spec.copies < 1 || spec.copies > k_max_copies)
      parse::fail("refmod", text, "copies must be in 1..10");
  }
  return spec;
}

fs::path resolve_path(std::string_view spec, std::span<const parse::ModelRoot> roots, bool emit_log) {
  if (spec.empty()) fail("refmod path is empty");
  if (spec == "." || spec == "..") fail("invalid refmod path '" + std::string(spec) + "'");
  const fs::path p = parse::path_from_utf8(spec);
  if (!parse::is_bare_filename(p)) return parse::resolve_model(p, "refmods", roots, "refmod", true, emit_log);
  return parse::resolve_model(parse::path_from_utf8(ensure_safetensors_ext(spec)), "refmods", roots, "refmod", true,
                              emit_log);
}

fs::path resolve_save_path(std::string_view out_spec, const fs::path& explicit_models_dir) {
  if (out_spec.empty()) fail("output path or name is empty");
  const fs::path p = parse::path_from_utf8(out_spec);
  const bool drive_rel = (parse::has_drive_prefix(out_spec) &&
                          (out_spec.size() == 2 || (out_spec[2] != '/' && out_spec[2] != '\\'))) ||
                         (p.has_root_name() && !p.is_absolute());
  if (out_spec == "." || out_spec == ".." || drive_rel)
    fail("invalid output path '" + std::string(out_spec) + "'");
  if (parse::is_bare_filename(p)) {
    const fs::path dir = parse::writable_models_dir(explicit_models_dir);
    if (dir.empty()) fail("cannot resolve $TELA_MODELS/refmods/ for bare name '" + std::string(out_spec) + "'");
    return dir / "refmods" / parse::path_from_utf8(ensure_safetensors_ext(out_spec));
  }
  return p.has_extension() ? p : parse::path_from_utf8(ensure_safetensors_ext(out_spec));
}

std::vector<Item> load(const fs::path& path, const Schema& expected_schema, ComponentFilter filter) {
  validate_schema(expected_schema, "load");
  const std::string expected_family = normalize_family(expected_schema.family);
  const Safetensors st(path);
  const Json meta = read_meta_json(st, path);
  const std::string path_u8 = parse::utf8_from_path(path);
  const std::string fallback_name = parse::utf8_from_path(path.stem());
  const std::string file_family = read_family_metadata(meta, path_u8, true);
  check_family_matches(file_family, expected_family, path_u8);

  if (str_or(meta, "kind") == "bundle") {
    int format_version = 0;
    const auto ver_it = meta.find("_format_version");
    if (ver_it == meta.end() || !json_int_in_range(*ver_it, format_version) || format_version != 5)
      fail(path_u8 + ": unsupported RefMod bundle _format_version (expected 5)", "_format_version");
    const auto it = meta.find("members");
    if (it == meta.end() || !it->is_array() || it->empty() || it->size() > k_max_bundle_members)
      fail(path_u8 + ": RefMod bundle must contain 1..256 members");
    std::vector<Item> items;
    items.reserve(it->size());
    for (std::size_t i = 0; i < it->size(); ++i) {
      const Json& member = (*it)[i];
      if (!member.is_object()) fail(path_u8 + ": malformed bundle member " + std::to_string(i));
      const std::string member_family = read_family_metadata(member, path_u8 + " member " + std::to_string(i), false);
      if (!member_family.empty())
        check_family_matches(member_family, expected_family, path_u8 + " member " + std::to_string(i));
      const std::string tensor_name = "ref_" + std::to_string(i);
      const Kind kind = infer_kind(member, st.at(tensor_name));
      if (!passes_filter(kind, filter)) continue;
      items.push_back(parse_item(member, st, tensor_name, i, expected_schema, fallback_name + "_" + std::to_string(i)));
    }
    return items;
  }

  if (const auto ver_it = meta.find("_format_version"); ver_it != meta.end()) {
    int format_version = 0;
    if (!json_int_in_range(*ver_it, format_version) || format_version < 1)
      fail(path_u8 + ": invalid RefMod _format_version", "_format_version");
  }

  const Kind kind = infer_kind(meta, st.at("latent"));
  if (!passes_filter(kind, filter)) return {};
  return {parse_item(meta, st, "latent", 0, expected_schema, fallback_name)};
}

void save(const fs::path& path, std::span<const Item> items, const Schema& schema,
          std::string_view bundle_name, Dtype store_dtype) {
  validate_schema(schema, "save");
  if (items.empty() || items.size() > k_max_bundle_members)
    fail("save requires 1..256 items");
  const std::size_t elem_bytes = dtype_elem_bytes(store_dtype);
  const char* dtype_str = dtype_name(store_dtype);
  const Dtype vision_dtype = store_dtype == Dtype::f32 ? Dtype::f32 : Dtype::bf16;
  const std::size_t vision_elem_bytes = dtype_elem_bytes(vision_dtype);
  const char* vision_dtype_str = dtype_name(vision_dtype);

  for (std::size_t i = 0; i < items.size(); ++i)
    validate_item_schema(items[i], schema, "item " + std::to_string(i));

  std::vector<TensorSpec> specs;
  specs.reserve(items.size() * 2);
  OrderedJson meta;
  if (items.size() == 1) {
    const Item& item = items[0];
    specs.push_back({"latent", dtype_str, latent_shape_for(item, schema),
                     static_cast<std::uint64_t>(item.latent.size()) * elem_bytes});
    if (!item.vision_tokens.empty()) {
      specs.push_back({vision_tokens_key(0), vision_dtype_str, {item.vision_rows, item.vision_dim},
                       static_cast<std::uint64_t>(item.vision_tokens.size()) * vision_elem_bytes});
    }
    meta = item_metadata_json(item, schema);
    if (meta["name"].get<std::string>().empty()) meta["name"] = parse::utf8_from_path(path.stem());
  } else {
    OrderedJson members = OrderedJson::array();
    for (std::size_t i = 0; i < items.size(); ++i) {
      const Item& item = items[i];
      specs.push_back({"ref_" + std::to_string(i), dtype_str, latent_shape_for(item, schema),
                       static_cast<std::uint64_t>(item.latent.size()) * elem_bytes});
      if (!item.vision_tokens.empty()) {
        specs.push_back({vision_tokens_key(i), vision_dtype_str, {item.vision_rows, item.vision_dim},
                         static_cast<std::uint64_t>(item.vision_tokens.size()) * vision_elem_bytes});
      }
      OrderedJson member_meta = item_metadata_json(item, schema);
      if (member_meta["name"].get<std::string>().empty()) member_meta["name"] = "ref_" + std::to_string(i);
      members.push_back(std::move(member_meta));
    }
    meta = OrderedJson::object();
    meta["_format_version"] = 5;
    meta["family"] = normalize_family(schema.family);
    meta["kind"] = "bundle";
    meta["name"] = bundle_name.empty() ? parse::utf8_from_path(path.stem()) : std::string(bundle_name);
    meta["members"] = std::move(members);
  }

  const std::array<std::pair<std::string, std::string>, 1> hdr = {{{std::string(k_meta_key), meta.dump()}}};
  SafetensorsStreamWriter writer(path, specs, hdr);
  for (const Item& item : items) {
    write_tensor_data(writer, item.latent, store_dtype);
    if (!item.vision_tokens.empty()) write_tensor_data(writer, item.vision_tokens, vision_dtype);
  }
  writer.finish();
}

}  // namespace tela::refmod
