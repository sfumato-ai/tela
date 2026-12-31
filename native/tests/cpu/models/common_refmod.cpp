#include "common/test_support.h"
#include "core/bf16.h"
#include "core/f16.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/pipeline_types.h"
#include "models/common/refmod.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <bit>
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

std::optional<ModelSpec> probe_marker(const Safetensors& st, std::string_view marker, const char* family_name) {
  if (!st.has(marker)) return std::nullopt;
  ModelSpec spec{};
  spec.family = family_name;
  return spec;
}

RefModSummary record_build(const char* family_name, const RefModBuild& req) {
  g_dispatch.called_family = family_name;
  g_dispatch.seen_options = req.options;
  return {parse::path_from_utf8(req.output), 4, static_cast<int>(req.sources.size()), 16, req.dtype, 1.0};
}

}  // namespace

std::span<const Family> families() {
  static const Family k_test_families[] = {
      Family{
          .name = "h3",
          .probe = [](const Safetensors& st) { return probe_marker(st, "h3_probe_marker", "h3"); },
          .build_refmod = [](const RefModBuild& req) { return record_build("h3", req); },
      },
      Family{
          .name = "magi2",
          .probe = [](const Safetensors& st) { return probe_marker(st, "magi2_probe_marker", "magi2"); },
          .build_refmod = [](const RefModBuild& req) { return record_build("magi2", req); },
      },
      Family{
          .name = "vidu-s3",
          .probe = [](const Safetensors& st) { return probe_marker(st, "vidu_probe_marker", "vidu-s3"); },
          .build_refmod = nullptr,
      },
  };
  return k_test_families;
}

}  // namespace tela::engine

using namespace tela;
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

constexpr refmod::Schema k_magi2_schema{
    .family = "magi2",
    .visual_channels = 48,
    .spatial_patch = 1,
    .audio_channels = 64,
    .audio_streams = 1,
    .default_sample_rate = 44100,
    .requires_vision_tokens = true,
    .vision_dim = 16,
    .vision_encoder_id = "qwen35_27b_vit_v1",
};

constexpr refmod::Schema k_magi2_prod_schema{
    .family = "magi2",
    .visual_channels = 48,
    .spatial_patch = 1,
    .audio_channels = 64,
    .audio_streams = 1,
    .default_sample_rate = 44100,
    .requires_vision_tokens = true,
    .vision_dim = 5120,
    .vision_encoder_id = "qwen35_27b_vit_v1",
};

template <class Fn>
std::string validation_error_of(Fn&& fn) {
  try {
    fn();
  } catch (const parse::ValidationError& err) {
    return err.what();
  } catch (const std::exception& err) {
    require(false, std::string("expected parse::ValidationError, got std::exception: ") + err.what());
  }
  return {};
}

refmod::Item make_visual(const refmod::Schema& schema, refmod::Kind kind, int t, int h, int w, std::string name,
                         float offset, int vision_rows = 0) {
  refmod::Item item;
  item.kind = kind;
  item.family = std::string(schema.family);
  item.channels = schema.visual_channels;
  item.audio_streams = 1;
  item.spatial_patch = schema.spatial_patch;
  item.sample_rate = schema.default_sample_rate;
  item.t = t;
  item.h = h;
  item.w = w;
  item.name = std::move(name);
  item.mode = "encode";
  item.source = kind == refmod::Kind::image ? "image" : "video";
  const std::size_t n = std::size_t(schema.visual_channels) * std::size_t(t) * std::size_t(h) * std::size_t(w);
  item.latent.resize(n);
  for (std::size_t i = 0; i < n; ++i)
    item.latent[i] = offset + std::sin(float(i) * 0.11f) * 1.25f;

  if (vision_rows > 0) {
    const int dim = schema.vision_dim > 0 ? schema.vision_dim : 16;
    item.vision_rows = vision_rows;
    item.vision_dim = dim;
    item.vision_encoder_id =
        schema.vision_encoder_id.empty() ? std::string("qwen35_27b_vit_v1") : std::string(schema.vision_encoder_id);
    item.vision_tokens.resize(std::size_t(vision_rows) * std::size_t(dim));
    for (std::size_t i = 0; i < item.vision_tokens.size(); ++i)
      item.vision_tokens[i] = -0.5f + std::cos(float(i) * 0.17f);
  }
  return item;
}

refmod::Item make_audio(const refmod::Schema& schema, int t, std::string name, float offset) {
  refmod::Item item;
  item.kind = refmod::Kind::audio;
  item.family = std::string(schema.family);
  item.channels = schema.audio_channels;
  item.audio_streams = schema.audio_streams;
  item.spatial_patch = schema.spatial_patch;
  item.sample_rate = schema.default_sample_rate;
  item.t = t;
  item.name = std::move(name);
  item.mode = "encode";
  item.source = "audio";
  item.concept_type = "voice";
  const std::size_t n = std::size_t(schema.audio_channels) * std::size_t(schema.audio_streams) * std::size_t(t);
  item.latent.resize(n);
  for (std::size_t i = 0; i < n; ++i)
    item.latent[i] = offset + std::cos(float(i) * 0.09f);
  return item;
}

std::vector<double> oracle_upsample_1d_f64(const double* src, int in_n, int out_n) {
  std::vector<double> dst(static_cast<std::size_t>(out_n));
  if (in_n == 1) {
    std::fill(dst.begin(), dst.end(), src[0]);
    return dst;
  }
  const double scale = double(in_n) / double(out_n);
  for (int i = 0; i < out_n; ++i) {
    const double coord = std::clamp((double(i) + 0.5) * scale - 0.5, 0.0, double(in_n - 1));
    const int i0 = static_cast<int>(std::floor(coord));
    const int i1 = std::min(i0 + 1, in_n - 1);
    const double weight = coord - double(i0);
    dst[std::size_t(i)] = (1.0 - weight) * src[i0] + weight * src[i1];
  }
  return dst;
}

std::vector<double> oracle_blur_visual_f64(std::span<const float> latent, int channels, int t, int h, int w, int factor) {
  const int sh = std::max(1, h / factor);
  const int sw = std::max(1, w / factor);
  const std::size_t plane = std::size_t(h) * std::size_t(w);
  const std::size_t planes = std::size_t(channels) * std::size_t(t);
  std::vector<double> out(latent.size(), 0.0);
  for (std::size_t pl = 0; pl < planes; ++pl) {
    const float* src = latent.data() + pl * plane;
    std::vector<double> pooled(std::size_t(sh) * std::size_t(sw));
    for (int oy = 0; oy < sh; ++oy) {
      const int y0 = (oy * h) / sh;
      const int y1 = ((oy + 1) * h + sh - 1) / sh;
      for (int ox = 0; ox < sw; ++ox) {
        const int x0 = (ox * w) / sw;
        const int x1 = ((ox + 1) * w + sw - 1) / sw;
        double sum = 0.0;
        for (int y = y0; y < y1; ++y)
          for (int x = x0; x < x1; ++x) sum += double(src[std::size_t(y) * std::size_t(w) + std::size_t(x)]);
        pooled[std::size_t(oy) * std::size_t(sw) + std::size_t(ox)] = sum / double((y1 - y0) * (x1 - x0));
      }
    }
    std::vector<double> row_buf(std::size_t(sh) * std::size_t(w));
    for (int oy = 0; oy < sh; ++oy) {
      const auto row = oracle_upsample_1d_f64(pooled.data() + std::size_t(oy) * std::size_t(sw), sw, w);
      std::copy(row.begin(), row.end(), row_buf.begin() + std::size_t(oy) * std::size_t(w));
    }
    double* dst = out.data() + pl * plane;
    if (sh == 1) {
      for (int y = 0; y < h; ++y)
        std::copy(row_buf.begin(), row_buf.begin() + w, dst + std::size_t(y) * std::size_t(w));
    } else {
      const double scale_y = double(sh) / double(h);
      for (int y = 0; y < h; ++y) {
        const double cy = std::clamp((double(y) + 0.5) * scale_y - 0.5, 0.0, double(sh - 1));
        const int y0 = static_cast<int>(std::floor(cy));
        const int y1 = std::min(y0 + 1, sh - 1);
        const double wy = cy - double(y0);
        for (int x = 0; x < w; ++x) {
          dst[std::size_t(y) * std::size_t(w) + std::size_t(x)] =
              (1.0 - wy) * row_buf[std::size_t(y0) * std::size_t(w) + std::size_t(x)] +
              wy * row_buf[std::size_t(y1) * std::size_t(w) + std::size_t(x)];
        }
      }
    }
  }
  return out;
}

std::vector<double> oracle_blur_audio_f64(std::span<const float> latent, int channels, int streams, int t, int factor) {
  std::vector<double> out(latent.size(), 0.0);
  if (t <= 1) {
    for (std::size_t i = 0; i < latent.size(); ++i) out[i] = double(latent[i]);
    return out;
  }
  const int st = std::max(1, t / factor);
  const std::size_t rows = std::size_t(channels) * std::size_t(streams);
  for (std::size_t r = 0; r < rows; ++r) {
    const float* src = latent.data() + r * std::size_t(t);
    std::vector<double> pooled(static_cast<std::size_t>(st));
    for (int o = 0; o < st; ++o) {
      const int t0 = (o * t) / st;
      const int t1 = ((o + 1) * t + st - 1) / st;
      double sum = 0.0;
      for (int k = t0; k < t1; ++k) sum += double(src[k]);
      pooled[std::size_t(o)] = sum / double(t1 - t0);
    }
    const auto row = oracle_upsample_1d_f64(pooled.data(), st, t);
    std::copy(row.begin(), row.end(), out.begin() + std::ptrdiff_t(r * std::size_t(t)));
  }
  return out;
}

double rel_l2_f32(std::span<const float> a, std::span<const float> b) {
  require(a.size() == b.size(), "rel_l2 size mismatch");
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = double(a[i]) - double(b[i]);
    num += d * d;
    den += double(b[i]) * double(b[i]);
  }
  return den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
}

double max_abs_diff(std::span<const float> got, std::span<const double> want) {
  require(got.size() == want.size(), "oracle size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i)
    worst = std::max(worst, std::abs(double(got[i]) - want[i]));
  return worst;
}

void test_f16_ieee754_oracle() {
  require(f16::from_f32(0.0f) == 0x0000u, "+0.0 -> 0x0000");
  require(f16::from_f32(-0.0f) == 0x8000u, "-0.0 -> 0x8000");
  require(f16::from_f32(std::numeric_limits<float>::infinity()) == 0x7C00u, "+Inf -> 0x7C00");
  require(f16::from_f32(-std::numeric_limits<float>::infinity()) == 0xFC00u, "-Inf -> 0xFC00");
  const std::uint16_t qnan = f16::from_f32(std::numeric_limits<float>::quiet_NaN());
  require((qnan & 0x7C00u) == 0x7C00u && (qnan & 0x03FFu) != 0u, "NaN preserved as F16 NaN");

  for (std::uint32_t raw = 0; raw <= 0xFFFFu; ++raw) {
    const auto h = static_cast<std::uint16_t>(raw);
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    const float f = f16::to_f32(h);
    if (exp == 0x1Fu && mant != 0u) {
      require(std::isnan(f), "F16 NaN decodes to F32 NaN");
      const std::uint16_t rt = f16::from_f32(f);
      require((rt & 0x7C00u) == 0x7C00u && (rt & 0x03FFu) != 0u, "F16 NaN roundtrip stays NaN");
    } else {
      require(f16::from_f32(f) == h, "exact bit-for-bit F16 roundtrip for all finite/Inf values");
    }
  }

  const float half_min_sub = std::ldexp(1.0f, -25);
  require(f16::from_f32(half_min_sub) == 0x0000u, "2^-25 exact midpoint ties to even (0)");
  require(f16::from_f32(-half_min_sub) == 0x8000u, "-2^-25 exact midpoint ties to even (-0)");
  require(f16::from_f32(std::nextafter(half_min_sub, 1.0f)) == 0x0001u, "above 2^-25 rounds up to min subnormal");
  require(f16::from_f32(std::nextafter(-half_min_sub, -1.0f)) == 0x8001u, "below -2^-25 rounds to -min subnormal");
  require(f16::from_f32(std::ldexp(1.0f, -26)) == 0x0000u, "underflow < 2^-25 -> +0");
  require(f16::from_f32(-std::ldexp(1.0f, -26)) == 0x8000u, "underflow > -2^-25 -> -0");

  const float sub_to_norm_mid = std::ldexp(1023.5f, -24);
  require(f16::from_f32(sub_to_norm_mid) == 0x0400u, "largest subnormal midpoint rounds to even smallest normal 0x0400");

  require(f16::from_f32(65504.0f) == 0x7BFFu, "max finite F16 == 0x7BFF");
  require(f16::from_f32(-65504.0f) == 0xFBFFu, "min finite F16 == 0xFBFF");
  require(f16::from_f32(65519.0f) == 0x7BFFu, "below overflow midpoint stays max finite");
  require(f16::from_f32(65520.0f) == 0x7C00u, "65520 exact midpoint ties to even (+Inf)");
  require(f16::from_f32(-65520.0f) == 0xFC00u, "-65520 exact midpoint ties to even (-Inf)");
  require(f16::from_f32(100000.0f) == 0x7C00u, "overflow -> +Inf");

  const float one_plus_half_ulp = 1.0f + std::ldexp(1.0f, -11);
  const float one_plus_1_5_ulp = 1.0f + std::ldexp(3.0f, -11);
  require(f16::from_f32(one_plus_half_ulp) == 0x3C00u, "1 + 0.5 ulp ties to even (0x3C00)");
  require(f16::from_f32(one_plus_1_5_ulp) == 0x3C02u, "1 + 1.5 ulp ties to even (0x3C02)");
  require(f16::from_f32(-one_plus_half_ulp) == 0xBC00u, "-1 - 0.5 ulp ties to even (0xBC00)");
  require(f16::from_f32(-one_plus_1_5_ulp) == 0xBC02u, "-1 - 1.5 ulp ties to even (0xBC02)");
}

void test_h3_and_magi2_roundtrip(const fs::path& dir) {
  const refmod::Item h3_img = make_visual(k_h3_schema, refmod::Kind::image, 1, 8, 8, "h3_face", 0.25f);
  const refmod::Item h3_aud = make_audio(k_h3_schema, 10, "h3_voice", -0.1f);
  const fs::path h3_bundle = dir / "h3_bundle.safetensors";
  const std::array<refmod::Item, 2> h3_items = {h3_img, h3_aud};
  refmod::save(h3_bundle, h3_items, k_h3_schema, "h3_pack", Dtype::f32);
  {
    const Safetensors st(h3_bundle);
    require(st.at("ref_0").shape == std::vector<std::int64_t>({1, 24, 1, 8, 8}), "H3 visual 5-D shape");
    require(st.at("ref_1").shape == std::vector<std::int64_t>({1, 32, 2, 10}), "H3 audio 4-D shape");
    const auto loaded = refmod::load(h3_bundle, k_h3_schema);
    require(loaded.size() == 2 && loaded[0].family == "h3" && loaded[1].family == "h3", "H3 bundle loads");
    require(loaded[0].latent == h3_img.latent && loaded[1].latent == h3_aud.latent, "H3 F32 bit-exact");
    require(loaded[0].token_count() == 16 && loaded[1].token_count() == 20, "H3 token counts");
  }

  for (Dtype dt : {Dtype::f32, Dtype::f16, Dtype::bf16}) {
    const refmod::Item m2_img = make_visual(k_magi2_schema, refmod::Kind::image, 1, 8, 8, "m2_face", 0.3f, 6);
    const fs::path p = dir / (std::string("m2_single_") + dtype_name(dt) + ".safetensors");
    refmod::save(p, std::span(&m2_img, 1), k_magi2_schema, {}, dt);
    const Safetensors st(p);
    require(st.has("latent") && st.has("item_0.vision_tokens"), "MAGI-2 writes latent + item_0.vision_tokens");
    require(st.at("latent").shape == std::vector<std::int64_t>({1, 48, 1, 8, 8}), "MAGI-2 visual 5-D 48ch shape");
    require(st.at("item_0.vision_tokens").shape == std::vector<std::int64_t>({6, 16}), "MAGI-2 vision_tokens 2-D shape");
    const Dtype expect_vt_dt = (dt == Dtype::f32) ? Dtype::f32 : Dtype::bf16;
    require(st.at("item_0.vision_tokens").dtype == expect_vt_dt, "MAGI-2 vision_tokens stored as F32 or BF16");

    const auto loaded = refmod::load(p, k_magi2_schema);
    require(loaded.size() == 1 && loaded[0].family == "magi2" && loaded[0].channels == 48, "MAGI-2 single load");
    require(loaded[0].vision_rows == 6 && loaded[0].vision_dim == 16 &&
                loaded[0].vision_encoder_id == "qwen35_27b_vit_v1",
            "MAGI-2 vision_tokens metadata preserved");
    if (dt == Dtype::f32) {
      require(loaded[0].latent == m2_img.latent && loaded[0].vision_tokens == m2_img.vision_tokens,
              "MAGI-2 F32 bit-exact");
    } else {
      const double tol = (dt == Dtype::f16) ? 1e-3 : 5e-3;
      require(rel_l2_f32(loaded[0].latent, m2_img.latent) < tol, "MAGI-2 latent roundtrip tol");
      require(rel_l2_f32(loaded[0].vision_tokens, m2_img.vision_tokens) < 5e-3,
              "MAGI-2 vision_tokens BF16 roundtrip tol");
    }
  }

  const refmod::Item m2_img = make_visual(k_magi2_schema, refmod::Kind::image, 1, 8, 8, "m2_img", 0.1f, 4);
  const refmod::Item m2_vid = make_visual(k_magi2_schema, refmod::Kind::video, 2, 8, 8, "m2_vid", -0.2f, 8);
  const refmod::Item m2_aud = make_audio(k_magi2_schema, 12, "m2_aud", 0.4f);
  const std::array<refmod::Item, 3> m2_bundle_items = {m2_img, m2_vid, m2_aud};
  const fs::path m2_bundle = dir / "m2_bundle.safetensors";
  refmod::save(m2_bundle, m2_bundle_items, k_magi2_schema, "m2_pack", Dtype::f32);
  {
    const Safetensors st(m2_bundle);
    require(st.at("ref_2").shape == std::vector<std::int64_t>({1, 64, 12}), "MAGI-2 audio 3-D [1, 64, T] shape");
    require(st.has("item_0.vision_tokens") && st.has("item_1.vision_tokens") && !st.has("item_2.vision_tokens"),
            "MAGI-2 bundle vision_tokens only on visual items");
  }
  const auto m2_all = refmod::load(m2_bundle, k_magi2_schema, refmod::ComponentFilter::all);
  require(m2_all.size() == 3, "MAGI-2 bundle loads 3 items");
  require(m2_all[0].token_count() == 64 && m2_all[1].token_count() == 128 && m2_all[2].token_count() == 12,
          "MAGI-2 token counts (spatial_patch == 1, 3-D audio has audio_streams == 1)");
  require(m2_all[0].vision_tokens == m2_img.vision_tokens && m2_all[1].vision_tokens == m2_vid.vision_tokens &&
              m2_all[2].vision_tokens.empty(),
          "MAGI-2 bundle vision_tokens exact");
  const auto m2_vis = refmod::load(m2_bundle, k_magi2_schema, refmod::ComponentFilter::visual);
  const auto m2_aud_only = refmod::load(m2_bundle, k_magi2_schema, refmod::ComponentFilter::audio);
  require(m2_vis.size() == 2 && m2_aud_only.size() == 1 && m2_aud_only[0].sample_rate == 44100,
          "MAGI-2 component filters + 44.1 kHz sample_rate");
}

void test_cross_family_and_legacy_rejection(const fs::path& dir) {
  const refmod::Item h3_img = make_visual(k_h3_schema, refmod::Kind::image, 1, 8, 8, "legacy_v4", 0.2f);
  const refmod::Item h3_aud = make_audio(k_h3_schema, 6, "legacy_aud", 0.1f);

  const fs::path legacy_v4 = dir / "legacy_h3_v4.safetensors";
  {
    const TensorView tv{Dtype::f32, {1, 24, 1, 8, 8},
                        reinterpret_cast<const std::byte*>(h3_img.latent.data()),
                        h3_img.latent.size() * sizeof(float)};
    const std::string meta =
        R"({"name":"legacy_v4","kind":"image","latent_h":8,"latent_w":8,"latent_t":1,"_format_version":4,"sample_rate":32000})";
    write_safetensors(legacy_v4, std::vector<std::pair<std::string, TensorView>>{{"latent", tv}},
                      std::vector<std::pair<std::string, std::string>>{{"refmod_meta", meta}});
  }
  const auto l4 = refmod::load(legacy_v4, k_h3_schema);
  require(l4.size() == 1 && l4[0].family == "h3" && l4[0].latent == h3_img.latent,
          "legacy v4 without family key defaults to h3");
  require(!validation_error_of([&] { (void)refmod::load(legacy_v4, k_magi2_schema); }).empty(),
          "legacy H3 v4 fails fast under magi2 schema");
  require(!validation_error_of([&] { (void)refmod::load(legacy_v4, k_magi2_schema, refmod::ComponentFilter::audio); })
               .empty(),
          "legacy H3 v4 fails fast under magi2 schema even with non-matching filter");

  const fs::path legacy_v5 = dir / "legacy_h3_v5.safetensors";
  {
    const TensorView tv0{Dtype::f32, {1, 24, 1, 8, 8},
                         reinterpret_cast<const std::byte*>(h3_img.latent.data()),
                         h3_img.latent.size() * sizeof(float)};
    const TensorView tv1{Dtype::f32, {1, 32, 2, 6},
                         reinterpret_cast<const std::byte*>(h3_aud.latent.data()),
                         h3_aud.latent.size() * sizeof(float)};
    const std::string meta =
        R"({"_format_version":5,"kind":"bundle","name":"legacy_pack","members":[{"name":"i0","kind":"image","latent_t":1,"latent_h":8,"latent_w":8},{"name":"a1","kind":"audio","latent_t":6}]})";
    write_safetensors(legacy_v5, std::vector<std::pair<std::string, TensorView>>{{"ref_0", tv0}, {"ref_1", tv1}},
                      std::vector<std::pair<std::string, std::string>>{{"refmod_meta", meta}});
  }
  const auto l5 = refmod::load(legacy_v5, k_h3_schema);
  require(l5.size() == 2 && l5[0].family == "h3" && l5[1].family == "h3", "legacy v5 without family defaults to h3");
  require(!validation_error_of([&] { (void)refmod::load(legacy_v5, k_magi2_schema); }).empty(),
          "legacy H3 v5 bundle fails fast under magi2 schema");

  const fs::path m2_file = dir / "m2_for_cross.safetensors";
  const refmod::Item m2_img = make_visual(k_magi2_schema, refmod::Kind::image, 1, 8, 8, "m2_only", 0.1f, 4);
  refmod::save(m2_file, std::span(&m2_img, 1), k_magi2_schema);
  require(!validation_error_of([&] { (void)refmod::load(m2_file, k_h3_schema); }).empty(),
          "MAGI-2 refmod fails fast under h3 schema");

  const fs::path bad_rank_m2 = dir / "bad_rank_4d_m2.safetensors";
  {
    std::vector<float> buf(64 * 4, 0.2f);
    const TensorView tv{Dtype::f32, {1, 64, 1, 4}, reinterpret_cast<const std::byte*>(buf.data()),
                        buf.size() * sizeof(float)};
    write_safetensors(
        bad_rank_m2, std::vector<std::pair<std::string, TensorView>>{{"latent", tv}},
        std::vector<std::pair<std::string, std::string>>{
            {"refmod_meta", R"({"family":"magi2","kind":"audio","latent_t":4,"sample_rate":44100,"_format_version":4})"}});
  }
  require(!validation_error_of([&] { (void)refmod::load(bad_rank_m2, k_magi2_schema); }).empty(),
          "4-D audio fails fast under 3-D MAGI-2 schema");

  const fs::path bad_rank_h3 = dir / "bad_rank_3d_h3.safetensors";
  {
    std::vector<float> buf(32 * 4, 0.2f);
    const TensorView tv{Dtype::f32, {1, 32, 4}, reinterpret_cast<const std::byte*>(buf.data()),
                        buf.size() * sizeof(float)};
    write_safetensors(
        bad_rank_h3, std::vector<std::pair<std::string, TensorView>>{{"latent", tv}},
        std::vector<std::pair<std::string, std::string>>{
            {"refmod_meta", R"({"family":"h3","kind":"audio","latent_t":4,"sample_rate":32000,"_format_version":4})"}});
  }
  require(!validation_error_of([&] { (void)refmod::load(bad_rank_h3, k_h3_schema); }).empty(),
          "3-D audio fails fast under 4-D H3 schema");

  const fs::path bad_sr = dir / "bad_sample_rate_m2.safetensors";
  {
    std::vector<float> buf(64 * 4, 0.2f);
    const TensorView tv{Dtype::f32, {1, 64, 4}, reinterpret_cast<const std::byte*>(buf.data()),
                        buf.size() * sizeof(float)};
    write_safetensors(
        bad_sr, std::vector<std::pair<std::string, TensorView>>{{"latent", tv}},
        std::vector<std::pair<std::string, std::string>>{
            {"refmod_meta", R"({"family":"magi2","kind":"audio","latent_t":4,"sample_rate":32000,"_format_version":4})"}});
  }
  require(!validation_error_of([&] { (void)refmod::load(bad_sr, k_magi2_schema); }).empty(),
          "audio sample_rate mismatch (32k vs 44.1k) fails fast");
}

void test_vision_tokens_fail_fast(const fs::path& dir) {
  const refmod::Item m2_no_vt = make_visual(k_magi2_schema, refmod::Kind::image, 1, 4, 4, "no_vt", 0.1f, 0);
  require(!validation_error_of([&] {
            refmod::save(dir / "save_no_vt.safetensors", std::span(&m2_no_vt, 1), k_magi2_schema);
          }).empty(),
          "save rejects missing mandatory vision_tokens");

  refmod::Item m2_bad_size = make_visual(k_magi2_schema, refmod::Kind::image, 1, 4, 4, "bad_sz", 0.1f, 4);
  m2_bad_size.vision_tokens.pop_back();
  require(!validation_error_of([&] {
            refmod::save(dir / "save_bad_sz.safetensors", std::span(&m2_bad_size, 1), k_magi2_schema);
          }).empty(),
          "save rejects vision_tokens size != vision_rows * vision_dim");

  refmod::Item m2_bad_aud = make_audio(k_magi2_schema, 4, "aud_with_vt", 0.1f);
  m2_bad_aud.vision_rows = 2;
  m2_bad_aud.vision_dim = 16;
  m2_bad_aud.vision_encoder_id = "qwen35_27b_vit_v1";
  m2_bad_aud.vision_tokens.assign(32, 0.5f);
  require(!validation_error_of([&] {
            refmod::save(dir / "save_aud_vt.safetensors", std::span(&m2_bad_aud, 1), k_magi2_schema);
          }).empty(),
          "save rejects vision_tokens on audio item");

  const std::vector<float> vis_buf(std::size_t(48) * 1 * 4 * 4, 0.25f);
  const TensorView vis_tv{Dtype::f32, {1, 48, 1, 4, 4}, reinterpret_cast<const std::byte*>(vis_buf.data()),
                          vis_buf.size() * sizeof(float)};
  const std::vector<float> vt_buf(std::size_t(4) * 16, 0.5f);
  const TensorView vt_tv{Dtype::f32, {4, 16}, reinterpret_cast<const std::byte*>(vt_buf.data()),
                         vt_buf.size() * sizeof(float)};

  const fs::path p_missing = dir / "vt_missing.safetensors";
  write_safetensors(
      p_missing, std::vector<std::pair<std::string, TensorView>>{{"latent", vis_tv}},
      std::vector<std::pair<std::string, std::string>>{
          {"refmod_meta", R"({"family":"magi2","kind":"image","latent_t":1,"latent_h":4,"latent_w":4,"_format_version":4})"}});
  require(!validation_error_of([&] { (void)refmod::load(p_missing, k_magi2_schema); }).empty(),
          "load rejects missing vision_tokens tensor");

  const fs::path p_empty_enc = dir / "vt_empty_enc.safetensors";
  write_safetensors(
      p_empty_enc, std::vector<std::pair<std::string, TensorView>>{{"latent", vis_tv}, {"item_0.vision_tokens", vt_tv}},
      std::vector<std::pair<std::string, std::string>>{
          {"refmod_meta",
           R"({"family":"magi2","kind":"image","latent_t":1,"latent_h":4,"latent_w":4,"vision_encoder_id":"","vision_rows":4,"vision_dim":16,"_format_version":4})"}});
  require(!validation_error_of([&] { (void)refmod::load(p_empty_enc, k_magi2_schema); }).empty(),
          "load rejects empty vision_encoder_id");

  const fs::path p_wrong_enc = dir / "vt_wrong_enc.safetensors";
  write_safetensors(
      p_wrong_enc, std::vector<std::pair<std::string, TensorView>>{{"latent", vis_tv}, {"item_0.vision_tokens", vt_tv}},
      std::vector<std::pair<std::string, std::string>>{
          {"refmod_meta",
           R"({"family":"magi2","kind":"image","latent_t":1,"latent_h":4,"latent_w":4,"vision_encoder_id":"other_vit_v0","vision_rows":4,"vision_dim":16,"_format_version":4})"}});
  require(!validation_error_of([&] { (void)refmod::load(p_wrong_enc, k_magi2_schema); }).empty(),
          "load rejects mismatched vision_encoder_id");

  const fs::path p_zero_rows = dir / "vt_zero_rows.safetensors";
  const TensorView vt_zero_tv{Dtype::f32, {0, 16}, nullptr, 0};
  write_safetensors(
      p_zero_rows, std::vector<std::pair<std::string, TensorView>>{{"latent", vis_tv}, {"item_0.vision_tokens", vt_zero_tv}},
      std::vector<std::pair<std::string, std::string>>{
          {"refmod_meta",
           R"({"family":"magi2","kind":"image","latent_t":1,"latent_h":4,"latent_w":4,"vision_encoder_id":"qwen35_27b_vit_v1","vision_rows":0,"vision_dim":16,"_format_version":4})"}});
  require(!validation_error_of([&] { (void)refmod::load(p_zero_rows, k_magi2_schema); }).empty(),
          "load rejects vision_rows <= 0");

  const fs::path p_wrong_dim = dir / "vt_wrong_dim.safetensors";
  const std::vector<float> vt_dim8(4 * 8, 0.5f);
  const TensorView vt_dim8_tv{Dtype::f32, {4, 8}, reinterpret_cast<const std::byte*>(vt_dim8.data()),
                              vt_dim8.size() * sizeof(float)};
  write_safetensors(
      p_wrong_dim, std::vector<std::pair<std::string, TensorView>>{{"latent", vis_tv}, {"item_0.vision_tokens", vt_dim8_tv}},
      std::vector<std::pair<std::string, std::string>>{
          {"refmod_meta",
           R"({"family":"magi2","kind":"image","latent_t":1,"latent_h":4,"latent_w":4,"vision_encoder_id":"qwen35_27b_vit_v1","vision_rows":4,"vision_dim":8,"_format_version":4})"}});
  require(!validation_error_of([&] { (void)refmod::load(p_wrong_dim, k_magi2_schema); }).empty(),
          "load rejects vision_dim != schema.vision_dim");

  const fs::path p_meta_mismatch = dir / "vt_meta_rows_mismatch.safetensors";
  write_safetensors(
      p_meta_mismatch, std::vector<std::pair<std::string, TensorView>>{{"latent", vis_tv}, {"item_0.vision_tokens", vt_tv}},
      std::vector<std::pair<std::string, std::string>>{
          {"refmod_meta",
           R"({"family":"magi2","kind":"image","latent_t":1,"latent_h":4,"latent_w":4,"vision_encoder_id":"qwen35_27b_vit_v1","vision_rows":5,"vision_dim":16,"_format_version":4})"}});
  require(!validation_error_of([&] { (void)refmod::load(p_meta_mismatch, k_magi2_schema); }).empty(),
          "load rejects vision_rows metadata mismatch vs tensor shape");

  const fs::path p_bad_dtype = dir / "vt_bad_dtype_f16.safetensors";
  const std::vector<std::uint16_t> vt_f16(4 * 16, 0x3C00u);
  const TensorView vt_f16_tv{Dtype::f16, {4, 16}, reinterpret_cast<const std::byte*>(vt_f16.data()),
                             vt_f16.size() * sizeof(std::uint16_t)};
  write_safetensors(
      p_bad_dtype, std::vector<std::pair<std::string, TensorView>>{{"latent", vis_tv}, {"item_0.vision_tokens", vt_f16_tv}},
      std::vector<std::pair<std::string, std::string>>{
          {"refmod_meta",
           R"({"family":"magi2","kind":"image","latent_t":1,"latent_h":4,"latent_w":4,"vision_encoder_id":"qwen35_27b_vit_v1","vision_rows":4,"vision_dim":16,"_format_version":4})"}});
  require(!validation_error_of([&] { (void)refmod::load(p_bad_dtype, k_magi2_schema); }).empty(),
          "load rejects F16 vision_tokens dtype (only BF16/F32 allowed)");
}

void write_marker_ckpt(const fs::path& path, const char* marker_name) {
  const std::array<float, 4> payload = {1.0f, 2.0f, 3.0f, 4.0f};
  const TensorView tv{Dtype::f32, {4}, reinterpret_cast<const std::byte*>(payload.data()),
                      payload.size() * sizeof(float)};
  write_safetensors(path, std::vector<std::pair<std::string, TensorView>>{{marker_name, tv}});
}

void test_engine_build_refmod_dispatch(const fs::path& dir) {
  require(engine::parse_refmod_retention("fully_preserved") == 1.0f &&
              engine::parse_refmod_retention("weak_reference") == 0.15f &&
              !engine::parse_refmod_retention("nonexistent").has_value(),
          "engine::parse_refmod_retention routes to common refmod presets");

  const fs::path ckpt_h3 = dir / "h3_ckpt.safetensors";
  const fs::path ckpt_m2 = dir / "magi2_ckpt.safetensors";
  const fs::path ckpt_vidu = dir / "vidu_ckpt.safetensors";
  const fs::path ckpt_unknown = dir / "unknown_ckpt.safetensors";
  write_marker_ckpt(ckpt_h3, "h3_probe_marker");
  write_marker_ckpt(ckpt_m2, "magi2_probe_marker");
  write_marker_ckpt(ckpt_vidu, "vidu_probe_marker");
  write_marker_ckpt(ckpt_unknown, "other_probe_marker");

  engine::RefModBuild base_req;
  base_req.sources.push_back({engine::RefModKind::image, dir / "dummy.png", 0.0, 0});
  base_req.output = "out_refmod";

  {
    engine::g_dispatch = {};
    const engine::RefModSummary s = engine::build_refmod(base_req);
    require(engine::g_dispatch.called_family == "h3" && s.item_count == 1,
            "default build_refmod routes to h3 when neither --checkpoint nor --family is set");
  }
  {
    engine::RefModBuild req = base_req;
    req.options = {"family=magi2", "device=0"};
    engine::g_dispatch = {};
    (void)engine::build_refmod(req);
    require(engine::g_dispatch.called_family == "magi2", "--family magi2 routes to magi2");
    require(engine::g_dispatch.seen_options == std::vector<std::string>({"device=0"}),
            "routing-only family= option stripped before invoking family build_refmod");
  }
  {
    engine::RefModBuild req = base_req;
    req.options = {"checkpoint=" + parse::utf8_from_path(ckpt_m2)};
    engine::g_dispatch = {};
    (void)engine::build_refmod(req);
    require(engine::g_dispatch.called_family == "magi2", "--checkpoint probes magi2 family");
  }
  {
    engine::RefModBuild req = base_req;
    req.options = {"checkpoint=" + parse::utf8_from_path(ckpt_h3), "family=H3"};
    engine::g_dispatch = {};
    (void)engine::build_refmod(req);
    require(engine::g_dispatch.called_family == "h3", "matching --checkpoint and --family succeed (case-insensitive)");
  }
  {
    engine::RefModBuild req = base_req;
    req.options = {"checkpoint=" + parse::utf8_from_path(ckpt_h3), "family=magi2"};
    require(!validation_error_of([&] { (void)engine::build_refmod(req); }).empty(),
            "--checkpoint / --family conflict fails fast with ValidationError");
  }
  {
    engine::RefModBuild req = base_req;
    req.options = {"checkpoint=" + parse::utf8_from_path(ckpt_unknown)};
    require(!validation_error_of([&] { (void)engine::build_refmod(req); }).empty(),
            "unrecognized --checkpoint fails fast with ValidationError");
  }
  {
    engine::RefModBuild req = base_req;
    req.options = {"checkpoint=" + parse::utf8_from_path(dir / "does_not_exist.safetensors")};
    require(!validation_error_of([&] { (void)engine::build_refmod(req); }).empty(),
            "missing --checkpoint fails fast with ValidationError");
  }
  {
    engine::RefModBuild req = base_req;
    req.options = {"family=vidu-s3"};
    require(!validation_error_of([&] { (void)engine::build_refmod(req); }).empty(),
            "family with build_refmod == nullptr fails fast with ValidationError");
  }
  {
    engine::RefModBuild req = base_req;
    req.options = {"checkpoint=" + parse::utf8_from_path(ckpt_vidu)};
    require(!validation_error_of([&] { (void)engine::build_refmod(req); }).empty(),
            "probed family with build_refmod == nullptr fails fast with ValidationError");
  }
  {
    engine::RefModBuild req = base_req;
    req.options = {"family=nonexistent_family"};
    require(!validation_error_of([&] { (void)engine::build_refmod(req); }).empty(),
            "unknown --family fails fast with ValidationError");
  }
}

void test_fp64_oracles_h3_and_magi2() {
  for (const refmod::Schema& schema : {k_h3_schema, k_magi2_schema}) {
    const int vis_t = 3, vis_h = 16, vis_w = 16;
    const refmod::Item vis = make_visual(schema, refmod::Kind::video, vis_t, vis_h, vis_w, "vis_oracle", 0.3f,
                                         schema.requires_vision_tokens ? 4 : 0);
    const auto got_blur_v = refmod::blur_visual(vis.latent, schema.visual_channels, vis_t, vis_h, vis_w, 8);
    const auto want_blur_v = oracle_blur_visual_f64(vis.latent, schema.visual_channels, vis_t, vis_h, vis_w, 8);
    require(max_abs_diff(got_blur_v, want_blur_v) <= 1e-5, "blur_visual matches FP64 oracle within 1e-5");

    const refmod::CurveSpec curve{refmod::CurveDirection::concept_at_middle, refmod::CurveShape::ease, 0.85f, true};
    const auto got_weak_v = refmod::weaken(vis, 0.7f, curve);
    require(got_weak_v.has_value(), "weaken visual with frame curve produces output");
    const auto curve_w = refmod::curve_strengths(curve, vis_t);
    std::vector<double> want_weak_v(vis.latent.size(), 0.0);
    const std::size_t hw = std::size_t(vis_h) * std::size_t(vis_w);
    for (int c = 0; c < schema.visual_channels; ++c) {
      for (int tf = 0; tf < vis_t; ++tf) {
        const double w = std::clamp(0.7 * double(curve_w[std::size_t(tf)]), 0.0, 1.0);
        const std::size_t base = (std::size_t(c) * std::size_t(vis_t) + std::size_t(tf)) * hw;
        for (std::size_t p = 0; p < hw; ++p)
          want_weak_v[base + p] = w * double(vis.latent[base + p]) + (1.0 - w) * want_blur_v[base + p];
      }
    }
    require(max_abs_diff(*got_weak_v, want_weak_v) <= 1e-5, "weaken visual curve matches FP64 oracle within 1e-5");

    refmod::Item masked = vis;
    const int mw = 32, mh = 24;
    std::vector<std::uint8_t> rgb_mask(std::size_t(mw) * std::size_t(mh) * 3);
    for (int y = 0; y < mh; ++y) {
      for (int x = 0; x < mw; ++x) {
        const std::size_t idx = (std::size_t(y) * std::size_t(mw) + std::size_t(x)) * 3;
        rgb_mask[idx + 0] = static_cast<std::uint8_t>((x * 255) / (mw - 1));
        rgb_mask[idx + 1] = static_cast<std::uint8_t>((y * 255) / (mh - 1));
        rgb_mask[idx + 2] = static_cast<std::uint8_t>(((x + y) * 127) / (mw + mh));
      }
    }
    const float bg = 0.2f;
    refmod::apply_mask(masked, rgb_mask, mw, mh, bg);
    std::vector<double> m_grid(hw, 0.0);
    for (int oy = 0; oy < vis_h; ++oy) {
      const int y0 = (oy * mh) / vis_h;
      const int y1 = std::max(y0 + 1, ((oy + 1) * mh + vis_h - 1) / vis_h);
      for (int ox = 0; ox < vis_w; ++ox) {
        const int x0 = (ox * mw) / vis_w;
        const int x1 = std::max(x0 + 1, ((ox + 1) * mw + vis_w - 1) / vis_w);
        double sum = 0.0;
        for (int y = y0; y < y1; ++y) {
          for (int x = x0; x < x1; ++x) {
            const std::size_t idx = (std::size_t(y) * std::size_t(mw) + std::size_t(x)) * 3;
            sum += (0.299 * rgb_mask[idx] + 0.587 * rgb_mask[idx + 1] + 0.114 * rgb_mask[idx + 2]) / 255.0;
          }
        }
        const double avg = sum / double((y1 - y0) * (x1 - x0));
        m_grid[std::size_t(oy) * std::size_t(vis_w) + std::size_t(ox)] =
            std::clamp(double(bg) + (1.0 - double(bg)) * avg, 0.0, 1.0);
      }
    }
    std::vector<double> want_masked(vis.latent.size(), 0.0);
    const std::size_t planes = std::size_t(schema.visual_channels) * std::size_t(vis_t);
    for (std::size_t pl = 0; pl < planes; ++pl) {
      for (std::size_t p = 0; p < hw; ++p) {
        const std::size_t idx = pl * hw + p;
        want_masked[idx] = m_grid[p] * double(vis.latent[idx]) + (1.0 - m_grid[p]) * want_blur_v[idx];
      }
    }
    require(max_abs_diff(masked.latent, want_masked) <= 1e-5, "apply_mask matches FP64 oracle within 1e-5");

    const int aud_t = 20;
    const refmod::Item aud = make_audio(schema, aud_t, "aud_oracle", -0.15f);
    const auto got_blur_a = refmod::blur_audio(aud.latent, schema.audio_channels, schema.audio_streams, aud_t, 8);
    const auto want_blur_a = oracle_blur_audio_f64(aud.latent, schema.audio_channels, schema.audio_streams, aud_t, 8);
    require(max_abs_diff(got_blur_a, want_blur_a) <= 1e-5, "blur_audio matches FP64 oracle within 1e-5");

    const auto got_weak_a = refmod::weaken(aud, 0.55f);
    require(got_weak_a.has_value(), "weaken audio produces output");
    std::vector<double> want_weak_a(aud.latent.size(), 0.0);
    for (std::size_t i = 0; i < aud.latent.size(); ++i)
      want_weak_a[i] = 0.55 * double(aud.latent[i]) + 0.45 * want_blur_a[i];
    require(max_abs_diff(*got_weak_a, want_weak_a) <= 1e-5, "weaken audio matches FP64 oracle within 1e-5");
  }
}

void test_utf8_non_ascii_paths(const fs::path& dir) {
  const std::array<const char*, 4> stems = {
      "\xE7\x99\xBD\xE7\x8C\xAB_h3",
      "caf\xC3\xA9_na\xC3\xAFve",
      "\xE7\xBB\x84\xE5\x90\x88\xF0\xA0\xAE\xB7",
      "magi2 ref 01",
  };
  const fs::path models_root = dir / parse::path_from_utf8("root_\xE7\x99\xBD\xE7\x8C\xAB");
  fs::create_directories(models_root / "refmods");

  for (const char* stem_u8 : stems) {
    const fs::path save_path = refmod::resolve_save_path(stem_u8, models_root);
    const refmod::Item m2_item = make_visual(k_magi2_schema, refmod::Kind::image, 1, 4, 4, "", 0.4f, 3);
    refmod::save(save_path, std::span(&m2_item, 1), k_magi2_schema, {}, Dtype::bf16);
    const fs::path resolved = refmod::resolve_path(stem_u8, models_root, false);
    require(resolved == save_path, "UTF-8 non-ASCII bare resolve_path matches resolve_save_path");
    const auto loaded = refmod::load(resolved, k_magi2_schema);
    require(loaded.size() == 1 && loaded[0].name == stem_u8 && loaded[0].vision_rows == 3,
            "UTF-8 non-ASCII MAGI-2 roundtrip preserves stem and vision_tokens");
    const refmod::Spec parsed = refmod::parse_spec(parse::utf8_from_path(resolved) + ":0.65:2");
    require(parse::utf8_from_path(parsed.path) == parse::utf8_from_path(resolved) && parsed.copies == 2,
            "UTF-8 non-ASCII parse_spec roundtrip");
  }
}

void test_security_and_numeric_bounds(const fs::path& dir) {
  const refmod::Item h3_img = make_visual(k_h3_schema, refmod::Kind::image, 1, 4, 4, "sec_img", 0.2f);
  const TensorView h3_tv{Dtype::f32, {1, 24, 1, 4, 4}, reinterpret_cast<const std::byte*>(h3_img.latent.data()),
                         h3_img.latent.size() * sizeof(float)};
  const std::string deep_json = std::string(128, '[') + std::string(128, ']');

  {
    const fs::path p = dir / "deep_refmod_meta.safetensors";
    write_safetensors(p, std::vector<std::pair<std::string, TensorView>>{{"latent", h3_tv}},
                      std::vector<std::pair<std::string, std::string>>{{"refmod_meta", deep_json}});
    require(!validation_error_of([&] { (void)refmod::load(p, k_h3_schema); }).empty(),
            "deeply nested refmod_meta rejected with ValidationError");
  }
  {
    const fs::path p = dir / "deep_audio_refmod_meta.safetensors";
    write_safetensors(p, std::vector<std::pair<std::string, TensorView>>{{"latent", h3_tv}},
                      std::vector<std::pair<std::string, std::string>>{{"audio_refmod_meta", deep_json}});
    require(!validation_error_of([&] { (void)refmod::load(p, k_h3_schema); }).empty(),
            "deeply nested audio_refmod_meta rejected with ValidationError");
  }
  {
    const fs::path p = dir / "deep_refmod_config.safetensors";
    const std::string meta =
        std::string(R"({"family":"h3","kind":"image","latent_t":1,"latent_h":4,"latent_w":4,"refmod_config":")") +
        deep_json + R"("})";
    write_safetensors(p, std::vector<std::pair<std::string, TensorView>>{{"latent", h3_tv}},
                      std::vector<std::pair<std::string, std::string>>{{"refmod_meta", meta}});
    require(!validation_error_of([&] { (void)refmod::load(p, k_h3_schema); }).empty(),
            "deeply nested refmod_config string rejected with ValidationError");
  }
  {
    const fs::path p = dir / "deep_sidecar.safetensors";
    write_safetensors(p, std::vector<std::pair<std::string, TensorView>>{{"latent", h3_tv}});
    check::write_text(dir / "deep_sidecar.json", deep_json);
    require(!validation_error_of([&] { (void)refmod::load(p, k_h3_schema); }).empty(),
            "deeply nested sidecar .json rejected with ValidationError");
  }
  {
    const fs::path p = dir / "malformed_sidecar.safetensors";
    write_safetensors(p, std::vector<std::pair<std::string, TensorView>>{{"latent", h3_tv}});
    check::write_text(dir / "malformed_sidecar.json", "{not valid json");
    const std::string err = validation_error_of([&] { (void)refmod::load(p, k_h3_schema); });
    require(!err.empty() && err.find("sidecar") != std::string::npos,
            "malformed present sidecar .json fails fast with clear ValidationError");
  }

  {
    const fs::path p = dir / "bundle_truncated_ver.safetensors";
    const std::string meta =
        R"({"_format_version":4294967301,"family":"h3","kind":"bundle","name":"crafted","members":[{"name":"i0","kind":"image","latent_t":1,"latent_h":4,"latent_w":4}]})";
    write_safetensors(p, std::vector<std::pair<std::string, TensorView>>{{"ref_0", h3_tv}},
                      std::vector<std::pair<std::string, std::string>>{{"refmod_meta", meta}});
    require(!validation_error_of([&] { (void)refmod::load(p, k_h3_schema); }).empty(),
            "bundle _format_version 4294967301 rejected cleanly without 64->32 narrowing");
  }
  {
    const fs::path p = dir / "single_truncated_ver.safetensors";
    const std::string meta =
        R"({"_format_version":4294967301,"family":"h3","kind":"image","latent_t":1,"latent_h":4,"latent_w":4})";
    write_safetensors(p, std::vector<std::pair<std::string, TensorView>>{{"latent", h3_tv}},
                      std::vector<std::pair<std::string, std::string>>{{"refmod_meta", meta}});
    require(!validation_error_of([&] { (void)refmod::load(p, k_h3_schema); }).empty(),
            "single _format_version 4294967301 rejected cleanly");
  }
  {
    const fs::path p = dir / "u64_sample_rate.safetensors";
    const std::string meta =
        R"({"_format_version":4,"family":"h3","kind":"image","latent_t":1,"latent_h":4,"latent_w":4,"sample_rate":18446744073709551615})";
    write_safetensors(p, std::vector<std::pair<std::string, TensorView>>{{"latent", h3_tv}},
                      std::vector<std::pair<std::string, std::string>>{{"refmod_meta", meta}});
    require(!validation_error_of([&] { (void)refmod::load(p, k_h3_schema); }).empty(),
            "uint64 > INT64_MAX sample_rate rejected cleanly");
  }
  {
    const std::vector<float> vis_buf(std::size_t(48) * 1 * 4 * 4, 0.25f);
    const TensorView vis_tv{Dtype::f32, {1, 48, 1, 4, 4}, reinterpret_cast<const std::byte*>(vis_buf.data()),
                            vis_buf.size() * sizeof(float)};
    const std::vector<float> vt_buf(std::size_t(4) * 16, 0.5f);
    const TensorView vt_tv{Dtype::f32, {4, 16}, reinterpret_cast<const std::byte*>(vt_buf.data()),
                           vt_buf.size() * sizeof(float)};

    const fs::path p_rows = dir / "u64_vision_rows.safetensors";
    write_safetensors(
        p_rows, std::vector<std::pair<std::string, TensorView>>{{"latent", vis_tv}, {"item_0.vision_tokens", vt_tv}},
        std::vector<std::pair<std::string, std::string>>{
            {"refmod_meta",
             R"({"family":"magi2","kind":"image","latent_t":1,"latent_h":4,"latent_w":4,"vision_encoder_id":"qwen35_27b_vit_v1","vision_rows":18446744073709551615,"vision_dim":16,"_format_version":4})"}});
    require(!validation_error_of([&] { (void)refmod::load(p_rows, k_magi2_schema); }).empty(),
            "uint64 > INT64_MAX vision_rows rejected cleanly");

    const fs::path p_dim = dir / "u64_vision_dim.safetensors";
    write_safetensors(
        p_dim, std::vector<std::pair<std::string, TensorView>>{{"latent", vis_tv}, {"item_0.vision_tokens", vt_tv}},
        std::vector<std::pair<std::string, std::string>>{
            {"refmod_meta",
             R"({"family":"magi2","kind":"image","latent_t":1,"latent_h":4,"latent_w":4,"vision_encoder_id":"qwen35_27b_vit_v1","vision_rows":4,"vision_dim":18446744073709551615,"_format_version":4})"}});
    require(!validation_error_of([&] { (void)refmod::load(p_dim, k_magi2_schema); }).empty(),
            "uint64 > INT64_MAX vision_dim rejected cleanly");
  }

  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pos_inf = std::numeric_limits<float>::infinity();
  {
    require(!validation_error_of([&] { (void)refmod::weaken(h3_img, qnan); }).empty(),
            "weaken rejects NaN strength");
    require(!validation_error_of([&] { (void)refmod::weaken(h3_img, pos_inf); }).empty(),
            "weaken rejects Inf strength");

    refmod::Item nan_ret = h3_img;
    nan_ret.retention = qnan;
    require(!validation_error_of([&] { (void)refmod::weaken(nan_ret, 0.5f); }).empty(),
            "weaken rejects NaN item.retention");

    const refmod::CurveSpec nan_curve{refmod::CurveDirection::concept_at_end, refmod::CurveShape::linear, qnan, true};
    require(!validation_error_of([&] { (void)refmod::weaken(h3_img, 0.5f, nan_curve); }).empty(),
            "weaken rejects NaN active curve value");
  }
  {
    refmod::Item masked = h3_img;
    const std::vector<std::uint8_t> rgb_mask(4 * 4 * 3, 128);
    require(!validation_error_of([&] { refmod::apply_mask(masked, rgb_mask, 4, 4, qnan); }).empty(),
            "apply_mask rejects NaN bg_retention");
    require(!validation_error_of([&] { refmod::apply_mask(masked, rgb_mask, 4, 4, pos_inf); }).empty(),
            "apply_mask rejects Inf bg_retention");
  }
  {
    refmod::Item nan_ret = h3_img;
    nan_ret.retention = qnan;
    require(!validation_error_of([&] {
              refmod::save(dir / "save_nan_ret.safetensors", std::span(&nan_ret, 1), k_h3_schema);
            }).empty(),
            "save rejects NaN retention");

    refmod::Item nan_fc = h3_img;
    nan_fc.frame_curve = {refmod::CurveDirection::concept_at_end, refmod::CurveShape::ease, qnan, true};
    require(!validation_error_of([&] {
              refmod::save(dir / "save_nan_fc.safetensors", std::span(&nan_fc, 1), k_h3_schema);
            }).empty(),
            "save rejects NaN active frame_curve.value");

    refmod::Item nan_sc = h3_img;
    nan_sc.step_curve = {refmod::CurveDirection::concept_at_start, refmod::CurveShape::linear, qnan, true};
    require(!validation_error_of([&] {
              refmod::save(dir / "save_nan_sc.safetensors", std::span(&nan_sc, 1), k_h3_schema);
            }).empty(),
            "save rejects NaN active step_curve.value");
  }
}

void test_fuzz_corpus_replay_host() {
  const fs::path corpus_dir = fs::path(TELA_FUZZ_CORPUS_DIR) / "refmod_blob";
  require(fs::is_directory(corpus_dir), "refmod_blob fuzz corpus directory exists");
  int replayed = 0;
  for (const auto& entry : fs::directory_iterator(corpus_dir)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".safetensors") continue;
    const fs::path seed = entry.path();
    const std::string err_h3 = check::error_of([&] { (void)refmod::load(seed, k_h3_schema); });
    require(!err_h3.empty(), "corrupt refmod seed must throw under h3: " + parse::utf8_from_path(seed.filename()));
    const std::string err_m2 = check::error_of([&] { (void)refmod::load(seed, k_magi2_prod_schema); });
    require(!err_m2.empty(), "corrupt refmod seed must throw under magi2: " + parse::utf8_from_path(seed.filename()));
    ++replayed;
  }
  require(replayed >= 6, "replayed all legacy + MAGI-2 corrupt refmod fuzz seeds");
}

}  // namespace

int main() {
  return check::run("common_refmod", [] {
    check::ScratchDir scratch("common_refmod");
    test_f16_ieee754_oracle();
    test_h3_and_magi2_roundtrip(scratch.dir);
    test_cross_family_and_legacy_rejection(scratch.dir);
    test_vision_tokens_fail_fast(scratch.dir);
    test_engine_build_refmod_dispatch(scratch.dir);
    test_fp64_oracles_h3_and_magi2();
    test_utf8_non_ascii_paths(scratch.dir);
    test_security_and_numeric_bounds(scratch.dir);
    test_fuzz_corpus_replay_host();
  });
}
