#include "common/test_support.h"
#include "core/bf16.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline_types.h"
#include "models/common/refmod.h"
#include "models/magi2/config.h"
#include "models/magi2/options.h"
#include "models/magi2/ref_media.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::engine {
namespace {

struct DispatchCapture {
  std::string called_family;
  std::vector<std::string> seen_options;
};

DispatchCapture g_dispatch;

std::optional<ModelSpec> probe_magi2_stub(const Safetensors& st) {
  if (!st.has("block.layers.0.mhc_attn.proj.weight") || !st.has("pre_adapter.video_embedder.weight")) {
    return std::nullopt;
  }
  ModelSpec spec{};
  spec.family = "magi2";
  return spec;
}

RefModSummary record_magi2_build(const RefModBuild& req) {
  g_dispatch.called_family = "magi2";
  g_dispatch.seen_options = req.options;
  return {parse::path_from_utf8(req.output), 4, static_cast<int>(req.sources.size()), 8, req.dtype, 1.0};
}

}  // namespace

std::span<const Family> families() {
  static const Family k_test_families[] = {
      Family{
          .name = "magi2",
          .probe = &probe_magi2_stub,
          .build_refmod = &record_magi2_build,
      },
  };
  return k_test_families;
}

}  // namespace tela::engine

using namespace tela;
using namespace tela::models::magi2;
namespace fs = std::filesystem;
using check::require;

namespace {

constexpr refmod::Schema k_h3_schema{
    .family = "h3",
    .visual_channels = 24,
    .spatial_patch = 2,
    .audio_channels = 32,
    .audio_streams = 2,
    .default_sample_rate = 32000,
};

template <class Fn>
std::string expect_validation_error(Fn&& fn, std::string_view context) {
  try {
    fn();
  } catch (const parse::ValidationError& err) {
    return err.what();
  } catch (const std::exception& err) {
    require(false, std::string(context) + ": expected parse::ValidationError, got: " + err.what());
  }
  require(false, std::string(context) + ": expected parse::ValidationError, but succeeded");
  return {};
}

refmod::Item make_magi2_image_item(int h, int w, int grid_h, int grid_w, float seed_val = 0.25f) {
  refmod::Item item{};
  item.kind = refmod::Kind::image;
  item.family = "magi2";
  item.channels = 48;
  item.audio_streams = 1;
  item.spatial_patch = 1;
  item.t = 1;
  item.h = h;
  item.w = w;
  item.sample_rate = 44100;
  item.name = "hero_img";
  item.source = "image";
  item.latent.resize(std::size_t(48) * std::size_t(h) * std::size_t(w));
  for (std::size_t i = 0; i < item.latent.size(); ++i) {
    item.latent[i] = seed_val + static_cast<float>(i % 29) * 0.03125f - 0.5f;
  }
  const int vrows = (grid_h / 2) * (grid_w / 2);
  item.vision_rows = vrows;
  item.vision_dim = k_qwen35_feature_dim;
  item.vision_grid_h = grid_h;
  item.vision_grid_w = grid_w;
  item.vision_encoder_id = std::string(k_magi2_vision_encoder_id);
  item.vision_tokens.resize(std::size_t(vrows) * std::size_t(k_qwen35_feature_dim));
  for (std::size_t i = 0; i < item.vision_tokens.size(); ++i) {
    item.vision_tokens[i] = static_cast<float>((i % 37) - 18) * 0.015625f;
  }
  return item;
}

refmod::Item make_magi2_video_item(int t, int h, int w, int grid_h, int grid_w,
                                   std::vector<float> timestamps) {
  refmod::Item item{};
  item.kind = refmod::Kind::video;
  item.family = "magi2";
  item.channels = 48;
  item.audio_streams = 1;
  item.spatial_patch = 1;
  item.t = t;
  item.h = h;
  item.w = w;
  item.sample_rate = 44100;
  item.name = "hero_vid";
  item.source = "video";
  item.latent.resize(std::size_t(48) * std::size_t(t) * std::size_t(h) * std::size_t(w));
  for (std::size_t i = 0; i < item.latent.size(); ++i) {
    item.latent[i] = static_cast<float>((i % 23) - 11) * 0.0625f;
  }
  const int rows_per_pair = (grid_h / 2) * (grid_w / 2);
  const int vrows = rows_per_pair * static_cast<int>(timestamps.size());
  item.vision_rows = vrows;
  item.vision_dim = k_qwen35_feature_dim;
  item.vision_grid_h = grid_h;
  item.vision_grid_w = grid_w;
  item.vision_timestamps = std::move(timestamps);
  item.vision_encoder_id = std::string(k_magi2_vision_encoder_id);
  item.vision_tokens.resize(std::size_t(vrows) * std::size_t(k_qwen35_feature_dim));
  for (std::size_t i = 0; i < item.vision_tokens.size(); ++i) {
    item.vision_tokens[i] = static_cast<float>((i % 41) - 20) * 0.015625f;
  }
  return item;
}

refmod::Item make_magi2_audio_item(int t) {
  refmod::Item item{};
  item.kind = refmod::Kind::audio;
  item.family = "magi2";
  item.channels = 64;
  item.audio_streams = 1;
  item.spatial_patch = 1;
  item.t = t;
  item.sample_rate = 44100;
  item.name = "hero_voice";
  item.source = "audio";
  item.concept_type = "voice";
  item.latent.resize(std::size_t(64) * std::size_t(t));
  for (std::size_t i = 0; i < item.latent.size(); ++i) {
    item.latent[i] = static_cast<float>((i % 31) - 15) * 0.03125f;
  }
  return item;
}

void write_raw_st(const fs::path& path, const nlohmann::json& meta,
                  std::span<const std::pair<std::string, TensorView>> tensors) {
  std::vector<TensorSpec> specs;
  specs.reserve(tensors.size());
  for (const auto& [name, view] : tensors) {
    specs.push_back({name, dtype_name(view.dtype), view.shape, view.bytes});
  }
  const std::array<std::pair<std::string, std::string>, 1> hdr = {{{std::string(refmod::k_meta_key), meta.dump()}}};
  SafetensorsStreamWriter writer(path, specs, hdr);
  for (const auto& [name, view] : tensors) {
    (void)name;
    writer.write_host(view.data, view.bytes);
  }
  writer.finish();
}

void test_schema_constants() {
  require(k_magi2_refmod_schema.family == "magi2", "schema family");
  require(k_magi2_refmod_schema.visual_channels == 48, "schema visual_channels");
  require(k_magi2_refmod_schema.spatial_patch == 1, "schema spatial_patch");
  require(k_magi2_refmod_schema.audio_channels == 64, "schema audio_channels");
  require(k_magi2_refmod_schema.audio_streams == 1, "schema audio_streams");
  require(k_magi2_refmod_schema.default_sample_rate == 44100, "schema default_sample_rate");
  require(k_magi2_refmod_schema.requires_vision_tokens, "schema requires_vision_tokens");
  require(k_magi2_refmod_schema.vision_dim == 5120, "schema vision_dim");
  require(k_magi2_refmod_schema.vision_encoder_id == "qwen35_27b_vit_v1", "schema vision_encoder_id");
}

void test_roundtrip_and_filters(const fs::path& dir) {
  const refmod::Item img = make_magi2_image_item(4, 4, 4, 4);
  const refmod::Item vid = make_magi2_video_item(2, 4, 4, 4, 4, {0.25f, 1.25f});
  const refmod::Item odd_img = make_magi2_image_item(48, 85, 4, 4, 0.15f);
  const fs::path odd_path = dir / "magi2_odd_16x9.safetensors";
  refmod::save(odd_path, std::span<const refmod::Item>(&odd_img, 1), k_magi2_refmod_schema, "odd_16x9", Dtype::f32);
  const auto loaded_odd = refmod::load(odd_path, k_magi2_refmod_schema);
  require(loaded_odd.size() == 1 && loaded_odd[0].h == 48 && loaded_odd[0].w == 85 && loaded_odd[0].spatial_patch == 1,
          "odd 16:9 latent (48x85) roundtrips cleanly with spatial_patch=1");

  const refmod::Item aud = make_magi2_audio_item(12);

  const fs::path img_path = dir / "magi2_img.safetensors";
  refmod::save(img_path, std::span<const refmod::Item>(&img, 1), k_magi2_refmod_schema, "img", Dtype::f32);
  const auto loaded_img = refmod::load(img_path, k_magi2_refmod_schema);
  require(loaded_img.size() == 1, "loaded_img count");
  require(loaded_img[0].kind == refmod::Kind::image, "loaded_img kind");
  require(loaded_img[0].channels == 48 && loaded_img[0].h == 4 && loaded_img[0].w == 4, "loaded_img dims");
  require(loaded_img[0].vision_rows == 4 && loaded_img[0].vision_dim == 5120, "loaded_img vision dims");
  require(loaded_img[0].vision_grid_h == 4 && loaded_img[0].vision_grid_w == 4, "loaded_img grid");
  require(loaded_img[0].vision_encoder_id == "qwen35_27b_vit_v1", "loaded_img encoder_id");
  require(loaded_img[0].latent == img.latent, "loaded_img latent exact f32 roundtrip");
  require(loaded_img[0].vision_tokens == img.vision_tokens, "loaded_img vision_tokens exact f32 roundtrip");

  const fs::path aud_path = dir / "magi2_aud.safetensors";
  refmod::save(aud_path, std::span<const refmod::Item>(&aud, 1), k_magi2_refmod_schema, "aud", Dtype::f32);
  {
    const Safetensors st(aud_path);
    const TensorView& tv = st.at("latent");
    require(tv.shape.size() == 3 && tv.shape[0] == 1 && tv.shape[1] == 64 && tv.shape[2] == 12,
            "audio stored as 3-D [1, 64, T]");
  }
  const auto loaded_aud = refmod::load(aud_path, k_magi2_refmod_schema);
  require(loaded_aud.size() == 1 && loaded_aud[0].kind == refmod::Kind::audio, "loaded_aud kind");
  require(loaded_aud[0].sample_rate == 44100 && loaded_aud[0].audio_streams == 1, "loaded_aud metadata");
  require(loaded_aud[0].latent == aud.latent, "loaded_aud latent exact roundtrip");

  const std::array<refmod::Item, 3> bundle_items = {img, vid, aud};
  const fs::path bundle_path = dir / "magi2_bundle.safetensors";
  refmod::save(bundle_path, bundle_items, k_magi2_refmod_schema, "tri_bundle", Dtype::bf16);
  const auto all_loaded = refmod::load(bundle_path, k_magi2_refmod_schema, refmod::ComponentFilter::all);
  require(all_loaded.size() == 3, "bundle all count");
  require(all_loaded[1].kind == refmod::Kind::video, "bundle vid kind");
  require(all_loaded[1].vision_timestamps.size() == 2 && std::abs(all_loaded[1].vision_timestamps[1] - 1.25f) < 1e-6f,
          "bundle video timestamps roundtrip");
  const auto vis_only = refmod::load(bundle_path, k_magi2_refmod_schema, refmod::ComponentFilter::visual);
  require(vis_only.size() == 2, "bundle visual filter");
  const auto aud_only = refmod::load(bundle_path, k_magi2_refmod_schema, refmod::ComponentFilter::audio);
  require(aud_only.size() == 1 && aud_only[0].kind == refmod::Kind::audio, "bundle audio filter");
}

void test_cross_family_rejection(const fs::path& dir) {
  refmod::Item h3_item{};
  h3_item.kind = refmod::Kind::image;
  h3_item.family = "h3";
  h3_item.channels = 24;
  h3_item.audio_streams = 1;
  h3_item.spatial_patch = 2;
  h3_item.t = 1;
  h3_item.h = 4;
  h3_item.w = 4;
  h3_item.sample_rate = 32000;
  h3_item.name = "h3_ref";
  h3_item.latent.assign(24u * 4u * 4u, 0.1f);

  const fs::path h3_path = dir / "h3_v4.safetensors";
  refmod::save(h3_path, std::span<const refmod::Item>(&h3_item, 1), k_h3_schema, "h3", Dtype::f32);
  (void)expect_validation_error([&] { (void)refmod::load(h3_path, k_magi2_refmod_schema); },
                                "H3 refmod rejected under MAGI-2 schema");

  const std::vector<float> legacy_lat(24u * 4u * 4u, 0.2f);
  const TensorView tv{Dtype::f32, {1, 24, 1, 4, 4}, reinterpret_cast<const std::byte*>(legacy_lat.data()),
                      legacy_lat.size() * sizeof(float)};
  const nlohmann::json legacy_meta = {{"kind", "image"}, {"_format_version", 4}, {"name", "legacy_h3"}};
  const fs::path legacy_path = dir / "legacy_h3_v4.safetensors";
  const std::array<std::pair<std::string, TensorView>, 1> tvs = {{{"latent", tv}}};
  write_raw_st(legacy_path, legacy_meta, tvs);
  (void)expect_validation_error([&] { (void)refmod::load(legacy_path, k_magi2_refmod_schema); },
                                "legacy H3 v4 without family rejected under MAGI-2 schema");

  const fs::path magi2_path = dir / "magi2_for_h3.safetensors";
  const refmod::Item m2_img = make_magi2_image_item(4, 4, 4, 4);
  refmod::save(magi2_path, std::span<const refmod::Item>(&m2_img, 1), k_magi2_refmod_schema, "m2", Dtype::f32);
  (void)expect_validation_error([&] { (void)refmod::load(magi2_path, k_h3_schema); },
                                "MAGI-2 refmod rejected under H3 schema");
}

void test_vision_tokens_fail_fast(const fs::path& dir) {
  {
    refmod::Item no_vt = make_magi2_image_item(4, 4, 4, 4);
    no_vt.vision_tokens.clear();
    no_vt.vision_rows = 0;
    no_vt.vision_dim = 0;
    no_vt.vision_grid_h = 0;
    no_vt.vision_grid_w = 0;
    no_vt.vision_encoder_id.clear();
    (void)expect_validation_error(
        [&] { refmod::save(dir / "no_vt.safetensors", std::span<const refmod::Item>(&no_vt, 1), k_magi2_refmod_schema); },
        "save without vision_tokens");
  }
  {
    refmod::Item bad_enc = make_magi2_image_item(4, 4, 4, 4);
    bad_enc.vision_encoder_id = "qwen3_vl_wrong_v0";
    (void)expect_validation_error(
        [&] { refmod::save(dir / "bad_enc.safetensors", std::span<const refmod::Item>(&bad_enc, 1), k_magi2_refmod_schema); },
        "save with wrong vision_encoder_id");
  }
  {
    refmod::Item bad_rows = make_magi2_image_item(4, 4, 4, 4);
    bad_rows.vision_rows = 0;
    (void)expect_validation_error(
        [&] { refmod::save(dir / "bad_rows.safetensors", std::span<const refmod::Item>(&bad_rows, 1), k_magi2_refmod_schema); },
        "save with vision_rows == 0");
  }
  {
    refmod::Item bad_dim = make_magi2_image_item(4, 4, 4, 4);
    bad_dim.vision_dim = 4096;
    bad_dim.vision_tokens.assign(std::size_t(bad_dim.vision_rows) * 4096u, 0.0f);
    (void)expect_validation_error(
        [&] { refmod::save(dir / "bad_dim.safetensors", std::span<const refmod::Item>(&bad_dim, 1), k_magi2_refmod_schema); },
        "save with vision_dim mismatch");
  }
  {
    refmod::Item trunc = make_magi2_image_item(4, 4, 4, 4);
    trunc.vision_tokens.pop_back();
    (void)expect_validation_error(
        [&] { refmod::save(dir / "trunc.safetensors", std::span<const refmod::Item>(&trunc, 1), k_magi2_refmod_schema); },
        "save with truncated vision_tokens");
  }
  {
    refmod::Item bad_grid = make_magi2_image_item(4, 4, 4, 4);
    bad_grid.vision_grid_w = 0;
    (void)expect_validation_error(
        [&] { refmod::save(dir / "bad_grid.safetensors", std::span<const refmod::Item>(&bad_grid, 1), k_magi2_refmod_schema); },
        "save with half-specified vision_grid");
  }
  {
    refmod::Item bad_ts = make_magi2_video_item(2, 4, 4, 4, 4, {0.5f, -1.0f});
    (void)expect_validation_error(
        [&] { refmod::save(dir / "bad_ts.safetensors", std::span<const refmod::Item>(&bad_ts, 1), k_magi2_refmod_schema); },
        "save with negative vision_timestamps");
  }
  {
    refmod::Item img_ts = make_magi2_image_item(4, 4, 4, 4);
    img_ts.vision_timestamps = {0.5f};
    (void)expect_validation_error(
        [&] { refmod::save(dir / "img_ts.safetensors", std::span<const refmod::Item>(&img_ts, 1), k_magi2_refmod_schema); },
        "save image with non-empty vision_timestamps");
  }
  {
    refmod::Item vid_ts_many = make_magi2_video_item(2, 4, 4, 4, 4, {0.5f});
    vid_ts_many.vision_timestamps = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f};
    (void)expect_validation_error(
        [&] {
          refmod::save(dir / "vid_ts_many.safetensors", std::span<const refmod::Item>(&vid_ts_many, 1),
                       k_magi2_refmod_schema);
        },
        "save video with vision_timestamps.size() > vision_rows");
  }
  {
    refmod::Item vid_ts_indiv = make_magi2_video_item(2, 4, 4, 4, 4, {0.5f});
    vid_ts_indiv.vision_timestamps = {0.1f, 0.2f, 0.3f};
    (void)expect_validation_error(
        [&] {
          refmod::save(dir / "vid_ts_indiv.safetensors", std::span<const refmod::Item>(&vid_ts_indiv, 1),
                       k_magi2_refmod_schema);
        },
        "save video with vision_rows not divisible by vision_timestamps.size()");
  }
  {
    refmod::Item aud_with_vt = make_magi2_audio_item(8);
    aud_with_vt.vision_grid_h = 4;
    (void)expect_validation_error(
        [&] { refmod::save(dir / "aud_vt.safetensors", std::span<const refmod::Item>(&aud_with_vt, 1), k_magi2_refmod_schema); },
        "save audio with vision metadata");
  }

  const std::vector<float> lat(48u * 4u * 4u, 0.1f);
  const std::vector<float> vt(4u * 5120u, 0.2f);
  const TensorView tv_lat{Dtype::f32, {1, 48, 1, 4, 4}, reinterpret_cast<const std::byte*>(lat.data()),
                          lat.size() * sizeof(float)};

  {
    const nlohmann::json meta = {{"family", "magi2"}, {"kind", "image"}, {"_format_version", 4}, {"name", "missing_vt"}};
    const fs::path p = dir / "load_missing_vt.safetensors";
    const std::array<std::pair<std::string, TensorView>, 1> tvs = {{{"latent", tv_lat}}};
    write_raw_st(p, meta, tvs);
    (void)expect_validation_error([&] { (void)refmod::load(p, k_magi2_refmod_schema); },
                                  "load missing vision_tokens tensor");
  }
  {
    const TensorView tv_vt{Dtype::f32, {4, 5120}, reinterpret_cast<const std::byte*>(vt.data()),
                           vt.size() * sizeof(float)};
    const nlohmann::json meta = {
        {"family", "magi2"},
        {"kind", "image"},
        {"_format_version", 4},
        {"vision_encoder_id", "wrong_encoder_v9"},
        {"vision_rows", 4},
        {"vision_dim", 5120},
    };
    const fs::path p = dir / "load_bad_enc.safetensors";
    const std::array<std::pair<std::string, TensorView>, 2> tvs = {{{"latent", tv_lat}, {"vision_tokens_0", tv_vt}}};
    write_raw_st(p, meta, tvs);
    (void)expect_validation_error([&] { (void)refmod::load(p, k_magi2_refmod_schema); },
                                  "load wrong vision_encoder_id");
  }
  {
    const TensorView tv_vt{Dtype::f32, {4, 5120}, reinterpret_cast<const std::byte*>(vt.data()),
                           vt.size() * sizeof(float)};
    const nlohmann::json meta = {
        {"family", "magi2"},
        {"kind", "image"},
        {"_format_version", 4},
        {"vision_encoder_id", "qwen35_27b_vit_v1"},
        {"vision_rows", 4},
        {"vision_dim", 5120},
        {"vision_grid_h", 6},
        {"vision_grid_w", 6},
    };
    const fs::path p = dir / "load_bad_grid_mismatch.safetensors";
    const std::array<std::pair<std::string, TensorView>, 2> tvs = {{{"latent", tv_lat}, {"vision_tokens_0", tv_vt}}};
    write_raw_st(p, meta, tvs);
    const std::array<refmod::Spec, 1> specs = {{refmod::Spec{p, 1.0f, 1, refmod::ComponentFilter::all}}};
    (void)expect_validation_error([&] { (void)load_refmods(specs, k_magi2_refmod_schema); },
                                  "load_refmods rejects mismatched vision_grid vs vision_rows");
  }
  {
    const TensorView tv_vt{Dtype::f32, {4, 5120}, reinterpret_cast<const std::byte*>(vt.data()),
                           vt.size() * sizeof(float)};
    const nlohmann::json meta = {
        {"family", "magi2"},
        {"kind", "image"},
        {"_format_version", 4},
        {"vision_encoder_id", "qwen35_27b_vit_v1"},
        {"vision_rows", 4},
        {"vision_dim", 5120},
        {"vision_timestamps", {0.25f}},
    };
    const fs::path p = dir / "load_img_with_ts.safetensors";
    const std::array<std::pair<std::string, TensorView>, 2> tvs = {{{"latent", tv_lat}, {"vision_tokens_0", tv_vt}}};
    write_raw_st(p, meta, tvs);
    (void)expect_validation_error([&] { (void)refmod::load(p, k_magi2_refmod_schema); },
                                  "load rejects image with non-empty vision_timestamps");
  }
  {
    const std::vector<float> vlat(48u * 2u * 4u * 4u, 0.1f);
    const TensorView tv_vlat{Dtype::f32, {1, 48, 2, 4, 4}, reinterpret_cast<const std::byte*>(vlat.data()),
                             vlat.size() * sizeof(float)};
    const TensorView tv_vt{Dtype::f32, {4, 5120}, reinterpret_cast<const std::byte*>(vt.data()),
                           vt.size() * sizeof(float)};
    const nlohmann::json meta_many = {
        {"family", "magi2"},
        {"kind", "video"},
        {"_format_version", 4},
        {"vision_encoder_id", "qwen35_27b_vit_v1"},
        {"vision_rows", 4},
        {"vision_dim", 5120},
        {"vision_timestamps", {0.1f, 0.2f, 0.3f, 0.4f, 0.5f}},
    };
    const fs::path p_many = dir / "load_vid_ts_many.safetensors";
    const std::array<std::pair<std::string, TensorView>, 2> tvs = {{{"latent", tv_vlat}, {"vision_tokens_0", tv_vt}}};
    write_raw_st(p_many, meta_many, tvs);
    (void)expect_validation_error([&] { (void)refmod::load(p_many, k_magi2_refmod_schema); },
                                  "load rejects video with vision_timestamps.size() > vision_rows");

    const nlohmann::json meta_indiv = {
        {"family", "magi2"},
        {"kind", "video"},
        {"_format_version", 4},
        {"vision_encoder_id", "qwen35_27b_vit_v1"},
        {"vision_rows", 4},
        {"vision_dim", 5120},
        {"vision_timestamps", {0.1f, 0.2f, 0.3f}},
    };
    const fs::path p_indiv = dir / "load_vid_ts_indiv.safetensors";
    write_raw_st(p_indiv, meta_indiv, tvs);
    (void)expect_validation_error([&] { (void)refmod::load(p_indiv, k_magi2_refmod_schema); },
                                  "load rejects video with vision_rows not divisible by vision_timestamps.size()");
  }
}

void test_options_and_load_refmods(const fs::path& dir) {
  {
    engine::Options opts{};
    opts.extra = {"refmod=char_a.safetensors", "refmod=char_b.safetensors:0.75:2"};
    const FamilyExtras ex = parse_extras(opts);
    require(ex.refmods.size() == 2, "parsed 2 refmods");
    require(ex.refmods[0].path == fs::path("char_a.safetensors") && ex.refmods[0].strength == 1.0f &&
                ex.refmods[0].copies == 1,
            "first refmod defaults");
    require(ex.refmods[1].path == fs::path("char_b.safetensors") && std::abs(ex.refmods[1].strength - 0.75f) < 1e-6f &&
                ex.refmods[1].copies == 2,
            "second refmod strength+copies");

    opts.extra.push_back("refmod=none");
    const FamilyExtras cleared = parse_extras(opts);
    require(cleared.refmods.empty(), "refmod=none clears list");

    engine::Options bad{};
    bad.extra = {"refmod=char_a.safetensors:1.5"};
    (void)expect_validation_error([&] { (void)parse_extras(bad); }, "refmod strength > 1 rejected");
  }

  refmod::Item img = make_magi2_image_item(2, 4, 0, 0);
  img.vision_rows = 6;
  img.vision_tokens.assign(6u * 5120u, 0.5f);
  const fs::path img_no_grid = dir / "img_no_grid.safetensors";
  refmod::save(img_no_grid, std::span<const refmod::Item>(&img, 1), k_magi2_refmod_schema, "img_no_grid", Dtype::f32);

  const refmod::Item aud = make_magi2_audio_item(10);
  const fs::path aud_path = dir / "aud_load.safetensors";
  refmod::save(aud_path, std::span<const refmod::Item>(&aud, 1), k_magi2_refmod_schema, "aud_load", Dtype::f32);

  const std::array<refmod::Spec, 3> specs = {{
      refmod::Spec{img_no_grid, 1.0f, 2, refmod::ComponentFilter::all},
      refmod::Spec{img_no_grid, 0.0f, 1, refmod::ComponentFilter::all},
      refmod::Spec{aud_path, 1.0f, 1, refmod::ComponentFilter::all},
  }};
  const LoadedRefMods loaded = load_refmods(specs, k_magi2_refmod_schema);
  require(loaded.images.size() == 2, "copies=2 and strength=0 skipped");
  require(loaded.audios.size() == 1, "1 loaded audio");
  const LoadedRefModVisual& lv = loaded.images[0];
  require(lv.h == 2 && lv.w == 4 && lv.t == 1, "loaded visual dims");
  require((lv.vision_grid_h / 2) * (lv.vision_grid_w / 2) == 6, "fallback factored grid matches vision_rows");
  require(lv.rows.size() == 2u * 4u * 48u, "visual row-major size");
  for (int p = 0; p < 8; ++p) {
    for (int c = 0; c < 48; ++c) {
      require(lv.rows[std::size_t(p) * 48u + std::size_t(c)] == img.latent[std::size_t(c) * 8u + std::size_t(p)],
              "visual transpose [48,THW] -> [THW,48] exact");
    }
  }
  require(lv.vision_tokens_bf16.size() == 6u * 5120u &&
              std::abs(bf16::to_f32(lv.vision_tokens_bf16[0]) - 0.5f) < 1e-3f,
          "vision tokens converted to bf16");

  const LoadedRefModAudio& la = loaded.audios[0];
  require(la.t == 10 && la.rows.size() == 10u * 64u, "audio row-major size");
  for (int ti = 0; ti < 10; ++ti) {
    for (int c = 0; c < 64; ++c) {
      require(la.rows[std::size_t(ti) * 64u + std::size_t(c)] == aud.latent[std::size_t(c) * 10u + std::size_t(ti)],
              "audio transpose [64,T] -> [T,64] exact");
    }
  }
}

void test_registry_dispatch(const fs::path& dir) {
  {
    engine::g_dispatch = {};
    engine::RefModBuild req{};
    req.sources = {{engine::RefModKind::image, dir / "dummy.png", 0.0, 0}};
    req.output = "out_by_family";
    req.options = {"family=magi2", "video-vae=wan.safetensors"};
    const engine::RefModSummary s = engine::build_refmod(req);
    require(engine::g_dispatch.called_family == "magi2", "dispatch via --family magi2");
    require(s.item_count == 1, "dispatch summary item_count");
  }

  const fs::path fake_ckpt = dir / "mini_magi2_probe.safetensors";
  const std::vector<float> dummy(4, 0.0f);
  const TensorView tv{Dtype::f32, {2, 2}, reinterpret_cast<const std::byte*>(dummy.data()),
                      dummy.size() * sizeof(float)};
  const std::array<std::pair<std::string, TensorView>, 2> tvs = {{
      {"block.layers.0.mhc_attn.proj.weight", tv},
      {"pre_adapter.video_embedder.weight", tv},
  }};
  write_raw_st(fake_ckpt, nlohmann::json::object(), tvs);

  {
    engine::g_dispatch = {};
    engine::RefModBuild req{};
    req.sources = {{engine::RefModKind::audio, dir / "dummy.wav", 0.0, 0}};
    req.output = "out_by_ckpt";
    req.options = {"checkpoint=" + parse::utf8_from_path(fake_ckpt)};
    const engine::RefModSummary s = engine::build_refmod(req);
    require(engine::g_dispatch.called_family == "magi2", "dispatch via --checkpoint magi2 probe");
    require(s.item_count == 1, "dispatch summary by ckpt");
  }
}

}  // namespace

int main() {
  return check::run("magi2_refmod", [] {
    const check::ScratchDir tmp("magi2_refmod");
    test_schema_constants();
    test_roundtrip_and_filters(tmp.dir);
    test_cross_family_rejection(tmp.dir);
    test_vision_tokens_fail_fast(tmp.dir);
    test_options_and_load_refmods(tmp.dir);
    test_registry_dispatch(tmp.dir);
  });
}
