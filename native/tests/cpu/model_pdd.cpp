#include "check.h"
#include "core/safetensors.h"
#include "models/h3/options.h"
#include "models/h3/stages.h"
#include "kernels/linear/calibrate_int4.h"
#include "models/h3/dit.h"
#include "models/h3/dit_weights_internal.h"
#include "models/common/tokenizer.h"
#include "models/h3/prompt_format.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace h3;
namespace fs = std::filesystem;

constexpr const char* k_h3_image_cfg =
    R"({"transformer": {"pdd_steps": 6, "pdd_sigmas": [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0]}})";

void blend_pdd_head(std::span<const float> raw, std::size_t stride, std::span<const float> grid,
                    int start, int stop, float* out) {
  if (start < 0 || stop <= start || stride == 0 || std::size_t(stop) * stride > raw.size() ||
      std::size_t(stop) >= grid.size())
    throw std::runtime_error("blend_pdd_head: invalid span or buffer size");
  std::vector<float> weights(static_cast<std::size_t>(stop - start));
  float dt_sum = 0.f;
  for (int k = start; k < stop; ++k) {
    const float dt = grid[k] - grid[k + 1];
    weights[std::size_t(k - start)] = dt;
    dt_sum += dt;
  }
  if (!(dt_sum > 0.f)) throw std::runtime_error("blend_pdd_head: non-positive dt span");
  for (float& w : weights) w /= dt_sum;
  const int first = std::max(start, 1);
  for (std::size_t i = 0; i < stride; ++i) {
    float acc = raw[i];
    for (int k = first; k < stop; ++k)
      acc += weights[std::size_t(k - start)] * raw[std::size_t(k) * stride + i];
    out[i] = acc;
  }
}

}  // namespace

int main() {
  return check::run("model_pdd", [] {
    using check::require;

    {
      const model::PddConfig cfg = model::parse_pdd_config(k_h3_image_cfg, 6 * model::video_in);
      require(cfg.steps == 6, "expected 6 PDD steps");
      require(cfg.sigmas.size() == 7, "expected 7 PDD sigmas");
      require(std::fabs(cfg.sigmas.front() - 1.0f) < 1e-6f && cfg.sigmas.back() == 0.0f, "sigma endpoints");
      require(std::fabs(cfg.sigmas[3] - 0.75f) < 1e-6f, "sigma[3] == 0.75");

      const model::PddConfig flat = model::parse_pdd_config(R"({"pdd_steps": 4, "pdd_sigmas": [1.0, 0.8, 0.5, 0.2, 0.0]})", 4 * model::video_in);
      require(flat.steps == 4 && flat.sigmas.size() == 5, "flat JSON PDD config");

      const model::PddConfig inferred = model::parse_pdd_config("", 6 * model::video_in);
      require(inferred.steps == 6 && inferred.sigmas.empty(), "fallback inference from video_out rows");

      const model::PddConfig plain = model::parse_pdd_config("", model::video_in);
      require(plain.steps == 1 && plain.sigmas.empty(), "standard single-head model");

      require(!check::error_of([] { (void)model::parse_pdd_config(k_h3_image_cfg, model::video_in); }).empty(),
              "metadata steps vs row count mismatch must throw");
      require(!check::error_of([] {
        (void)model::parse_pdd_config(R"({"pdd_steps": 2, "pdd_sigmas": [1.0, 0.5]})", 0);
      }).empty(), "wrong sigma count must throw");
      require(!check::error_of([] {
        (void)model::parse_pdd_config(R"({"pdd_steps": 2, "pdd_sigmas": [1.0, 0.5, 0.6]})", 0);
      }).empty(), "non-decreasing sigmas must throw");
    }

    {
      const std::vector<float> grid = {1.0f, 0.9675237f, 0.8875485f, 0.75f, 0.5327739f, 0.2320089f, 0.0f};
      for (int k = 0; k < 6; ++k) {
        const model::PddSpan sp = model::pdd_span(grid, 6, grid[k], grid[k + 1]);
        require(sp.start == k && sp.stop == k + 1, "standard 6-step span must map 1:1");
      }
      const model::PddSpan s0 = model::pdd_span(grid, 6, grid[0], grid[2]);
      const model::PddSpan s1 = model::pdd_span(grid, 6, grid[2], grid[4]);
      const model::PddSpan s2 = model::pdd_span(grid, 6, grid[4], grid[6]);
      require(s0.start == 0 && s0.stop == 2, "multi-step span [0,2)");
      require(s1.start == 2 && s1.stop == 4, "multi-step span [2,4)");
      require(s2.start == 4 && s2.stop == 6, "multi-step span [4,6)");

      constexpr std::size_t stride = 4;
      std::vector<float> raw(6 * stride);
      for (int k = 0; k < 6; ++k)
        for (std::size_t i = 0; i < stride; ++i)
          raw[std::size_t(k) * stride + i] = float((k + 1) * 10 + int(i));

      std::vector<float> out(stride);
      blend_pdd_head(raw, stride, grid, 0, 1, out.data());
      for (std::size_t i = 0; i < stride; ++i)
        require(std::fabs(out[i] - raw[i]) < 1e-6f, "single step k=0 equals rows[0]");

      blend_pdd_head(raw, stride, grid, 3, 4, out.data());
      for (std::size_t i = 0; i < stride; ++i)
        require(std::fabs(out[i] - (raw[i] + raw[3 * stride + i])) < 1e-6f, "single step k=3 equals rows[0]+rows[3]");

      blend_pdd_head(raw, stride, grid, 0, 2, out.data());
      const double dt0 = double(grid[0]) - double(grid[1]);
      const double dt1 = double(grid[1]) - double(grid[2]);
      const double w1 = dt1 / (dt0 + dt1);
      for (std::size_t i = 0; i < stride; ++i) {
        const double expect = double(raw[i]) + w1 * double(raw[stride + i]);
        require(std::fabs(double(out[i]) - expect) < 1e-5, "multi-step [0,2) dt-weighted blend");
      }

      blend_pdd_head(raw, stride, grid, 1, 4, out.data());
      const double d1 = double(grid[1]) - double(grid[2]);
      const double d2 = double(grid[2]) - double(grid[3]);
      const double d3 = double(grid[3]) - double(grid[4]);
      const double dsum = d1 + d2 + d3;
      for (std::size_t i = 0; i < stride; ++i) {
        const double expect = double(raw[i]) + (d1 / dsum) * double(raw[1 * stride + i]) +
                              (d2 / dsum) * double(raw[2 * stride + i]) + (d3 / dsum) * double(raw[3 * stride + i]);
        require(std::fabs(double(out[i]) - expect) < 1e-5, "multi-step [1,4) dt-weighted blend");
      }
    }

    {
      const std::vector<float> pdd_sigmas = {1.0f, 0.9675237f, 0.8875485f, 0.75f, 0.5327739f, 0.2320089f, 0.0f};
      model::Options img_opts;
      model::apply_pdd_defaults(img_opts, 6, pdd_sigmas, false);
      require(img_opts.pack.knots == pdd_sigmas, "PDD default knots");
      require(img_opts.pack.sampler == model::Sampler::euler && img_opts.sampler_name == "euler", "PDD default euler");
      require(img_opts.cfg_scale == 1.0f, "PDD default cfg=1.0");
      require(img_opts.pack.audio_mode == engine::AudioMode::none, "PDD default audio=none");
      require(img_opts.pack.is_image_model && img_opts.pack.megapixels == 16.0, "H3-Image default 16 MP");

      h3_inputs t2i{};
      t2i.prompt = "portrait";
      t2i.frames = 1;
      const engine::Geometry g_t2i = engine::geometry(t2i, img_opts.pack);
      require(g_t2i.width == 4096 && g_t2i.height == 4096, "16 MP pure T2I must be 4096x4096");

      const std::vector<std::uint8_t> dummy_rgb(3 * 300 * 400, 0);
      h3_picture ref34{dummy_rgb.data(), 300, 400, 0.0};
      h3_inputs edit34{};
      edit34.prompt = "edit";
      edit34.frames = 1;
      edit34.sheets = &ref34;
      edit34.sheet_count = 1;
      const engine::Geometry g_edit = engine::geometry(edit34, img_opts.pack);
      require(g_edit.width == 3552 && g_edit.height == 4736, "16 MP 3:4 ref must default to 3552x4736");
      require(g_edit.sheets.size() == 1 && g_edit.sheets[0].vision_width == 1024 && g_edit.sheets[0].vision_height == 1376,
              "H3-Image vision ref short edge == 1024");
      require(g_edit.sheets[0].width == 1024 && g_edit.sheets[0].height == 1376,
              "H3-Image VAE ref short edge clamped to [1024, 2048]");

      const std::vector<std::string_view> custom_pairs = {
          "knots=1.0,0.5,0.0", "sampler=lcm", "cfg=3.5", "megapixels=1.0", "audio=generate", "image_vae=off"};
      model::Options custom = model::parse(custom_pairs);
      model::apply_pdd_defaults(custom, 6, pdd_sigmas, false);
      require(custom.pack.knots.size() == 3, "explicit knots preserved");
      require(custom.pack.sampler == model::Sampler::lcm, "explicit sampler preserved");
      require(custom.cfg_scale == 3.5f, "explicit cfg preserved");
      require(custom.pack.megapixels == 1.0, "explicit megapixels preserved");
      require(custom.pack.audio_mode == engine::AudioMode::generate, "explicit audio mode preserved");
      require(custom.image_vae.empty(), "explicit image_vae=off preserved");

      model::Options vid_opts;
      model::apply_pdd_defaults(vid_opts, 1, {}, true);
      require(!vid_opts.pack.is_image_model && vid_opts.pack.megapixels == 0.92, "video checkpoint keeps 0.92 MP");
    }

    {
      const auto [w1, h1] = engine::size_short_edge(3000, 4000, 1024, 1024);
      require(w1 == 1024 && h1 == 1376, "3000x4000 vision -> 1024x1376");
      const auto [w2, h2] = engine::size_short_edge(3000, 4000, 1024, 2048);
      require(w2 == 2048 && h2 == 2720, "3000x4000 VAE -> 2048x2720");
      const auto [w3, h3] = engine::size_short_edge(1500, 2000, 1024, 2048);
      require(w3 == 1504 && h3 == 1984, "1500x2000 VAE stays inside [1024, 2048] rounded to 32");
      const auto [w4, h4] = engine::size_short_edge(640, 480, 1024, 2048);
      require(w4 == 1376 && h4 == 1024, "640x480 upscaled to short edge 1024");

      engine::PackSettings ps;
      ps.is_image_model = true;
      ps.megapixels = 16.0;
      const std::vector<std::uint8_t> dummy_rgb(3 * 640 * 768, 0);
      h3_picture explicit_ref{dummy_rgb.data(), 640, 768, double(640 * 768) / (1024.0 * 1024.0)};
      h3_inputs in{};
      in.prompt = "edit";
      in.frames = 1;
      in.width = 1024;
      in.height = 1024;
      in.sheets = &explicit_ref;
      in.sheet_count = 1;
      const engine::Geometry g = engine::geometry(in, ps);
      require(g.sheets.size() == 1 && g.sheets[0].width == 640 && g.sheets[0].height == 768 &&
                  g.sheets[0].vision_width == 640 && g.sheets[0].vision_height == 768,
              "explicit --ref size override must be honored");
    }

    {
      const auto cfg = text_encoder::Config::qwen3vl_32b();
      const text_encoder::Tokenizer tok(check::repo("native/assets/qwen2-tokenizer"), model::prompt_format::added_tokens());
      const text_encoder::Picture pic{nullptr, 512, 512, {}};
      const text_encoder::Tokens t_video = model::prompt_format::format_sheets(tok, pic, cfg);
      const text_encoder::Tokens t_image = model::prompt_format::format_sheets(tok, pic, cfg, "Picture %d: ");
      const std::vector<std::int32_t> want_video = tok.encode("<Picture 1>: ");
      const std::vector<std::int32_t> want_image = tok.encode("Picture 1: ");
      require(want_video != want_image, "video and image picture prefixes must tokenize differently");
      require(std::equal(want_video.begin(), want_video.end(), t_video.ids.begin()), "default prefix is <Picture 1>: ");
      require(std::equal(want_image.begin(), want_image.end(), t_image.ids.begin()), "H3-Image prefix is Picture 1: ");
    }

    {
      const check::ScratchDir tmp("img_vae_pref");
      fs::create_directories(tmp.dir / "vae");
      const auto touch = [](const fs::path& p) {
        std::FILE* f = std::fopen(p.string().c_str(), "wb");
        if (f) std::fclose(f);
      };
      touch(tmp.dir / "vae" / model::k_minimax_image_vae_file);
      require(model::find_default_image_vae(tmp.dir).filename() == model::k_minimax_image_vae_file,
              "falls back to official minimax_h3_image_vae_fp16 when ostris is absent");
      touch(tmp.dir / "vae" / model::k_ostris_image_vae_file);
      require(model::find_default_image_vae(tmp.dir).filename() == model::k_ostris_image_vae_file,
              "prefers ostris_h3_image_vae_fp16 over official minimax_h3_image_vae_fp16");
      model::Options o;
      o.models = tmp.dir;
      o.image_vae = "auto";
      model::apply_pdd_defaults(o, 6, {}, false);
      require(o.image_vae.filename() == model::k_ostris_image_vae_file,
              "apply_pdd_defaults picks ostris_h3_image_vae_fp16 by default");
    }

    {
      const check::ScratchDir tmp("pdd_meta");
      const fs::path p = tmp.dir / "pdd_w4a4.safetensors";
      const std::vector<float> dummy = {1.f, 2.f, 3.f, 4.f};
      const std::vector<TensorSpec> specs = {
          {"model.diffusion_model.adaln_t_table", "F32", {4}, dummy.size() * sizeof(float)},
      };
      const std::vector<std::pair<std::string, std::string>> meta = {
          {"format", "tela_w4a4_v1"}, {"self_contained", "true"}, {"config", k_h3_image_cfg},
      };
      SafetensorsStreamWriter writer(p, specs, meta);
      writer.write_host(dummy.data(), dummy.size() * sizeof(float));
      writer.finish();

      const Safetensors st(p);
      const auto it = st.metadata().find("config");
      require(it != st.metadata().end(), "exported W4A4 file must preserve __metadata__[\"config\"]");
      const model::PddConfig parsed = model::parse_pdd_config(it->second, 6 * model::video_in);
      require(parsed.steps == 6 && parsed.sigmas.size() == 7, "round-tripped config metadata parses identically");
    }

    {
      constexpr const char* k_omni_cfg = R"({"transformer": {"pdd_steps": 32}})";
      const model::PddConfig omni =
          model::parse_pdd_config(k_omni_cfg, 32 * model::video_in, 32 * model::audio_in);
      require(omni.steps == 32 && omni.audio_steps == 32 && omni.sigmas.empty(),
              "FastH3 Omni 32-bin video+audio config");

      const model::PddConfig omni_inferred =
          model::parse_pdd_config("", 32 * model::video_in, 32 * model::audio_in);
      require(omni_inferred.steps == 32 && omni_inferred.audio_steps == 32,
              "inferred 32-bin video+audio from head row counts");

      const model::PddConfig mixed_audio =
          model::parse_pdd_config(k_omni_cfg, 32 * model::video_in, model::audio_in);
      require(mixed_audio.steps == 32 && mixed_audio.audio_steps == 1,
              "single-bin audio_out accepted alongside 32-bin video_out");

      const model::PddConfig standard_av =
          model::parse_pdd_config("", model::video_in, model::audio_in);
      require(standard_av.steps == 1 && standard_av.audio_steps == 1,
              "standard single-bin video+audio config");

      require(!check::error_of([] {
                (void)model::parse_pdd_config(k_omni_cfg, 32 * model::video_in, model::audio_in + 7);
              }).empty(),
              "non-multiple audio_out rows must throw");
      require(!check::error_of([] {
                (void)model::parse_pdd_config(k_omni_cfg, 32 * model::video_in, 6 * model::audio_in);
              }).empty(),
              "mismatched audio_out bin count must throw");
      require(!check::error_of([] {
                (void)model::parse_pdd_config("", model::video_in, 32 * model::audio_in);
              }).empty(),
              "multi-bin audio_out with single-bin video_out must throw");

      const check::ScratchDir tmp("pdd_omni_st");
      const fs::path p = tmp.dir / "omni_32bin.safetensors";
      const std::vector<float> adaln(4, 1.f);
      const std::vector<float> ap(1, 0.f);
      const std::vector<float> vh(std::size_t(32) * model::video_in, 0.f);
      const std::vector<float> ah(std::size_t(32) * model::audio_in, 0.f);
      const std::vector<TensorSpec> specs = {
          {"adaln_t_table", "F32", {4}, adaln.size() * sizeof(float)},
          {"audio_patch_proj.weight", "F32", {1}, ap.size() * sizeof(float)},
          {"final_layer.video_out.weight", "F32", {32 * model::video_in, 1}, vh.size() * sizeof(float)},
          {"final_layer.audio_out.weight", "F32", {32 * model::audio_in, 1}, ah.size() * sizeof(float)},
      };
      const std::vector<std::pair<std::string, std::string>> meta = {{"config", k_omni_cfg}};
      SafetensorsStreamWriter writer(p, specs, meta);
      writer.write_host(adaln.data(), adaln.size() * sizeof(float));
      writer.write_host(ap.data(), ap.size() * sizeof(float));
      writer.write_host(vh.data(), vh.size() * sizeof(float));
      writer.write_host(ah.data(), ah.size() * sizeof(float));
      writer.finish();

      const Safetensors st(p);
      lora::Stack empty_stack;
      Heap unused_heap;
      std::optional<Safetensors> no_overlay;
      const model::detail::Load l = model::detail::make_load(p, st, empty_stack, unused_heap, nullptr, {}, no_overlay);
      const model::PddConfig det = model::detail::detect_pdd_config(st, l);
      require(det.steps == 32 && det.audio_steps == 32 && det.sigmas.empty(),
              "detect_pdd_config reads 32-bin video and audio heads from safetensors");
      require(!model::detail::is_image_checkpoint(st, l),
              "32-bin Omni checkpoint with audio_patch_proj is not classified as image-only");
    }

    {
      const std::vector<float> gv32 = model::pdd_grid(32, model::shift_video);
      const std::vector<float> ga32 = model::pdd_grid(32, model::shift_audio);
      const std::vector<float> s8 = model::pdd_grid(8, model::shift_video);
      require(gv32.size() == 33 && ga32.size() == 33, "32-bin PDD grid has 33 endpoints");
      require(std::fabs(ga32.front() - 1.f) < 1e-6f && ga32.back() == 0.f, "audio grid spans [1, 0]");
      for (std::size_t i = 1; i < ga32.size(); ++i)
        require(ga32[i] < ga32[i - 1], "audio grid strictly decreases");

      const float audio_scale = model::shift_video / model::shift_audio;
      for (int step = 0; step < 8; ++step) {
        const model::PddBlend vb = model::plan_pdd_blend(gv32, 32, s8[step], s8[step + 1]);
        const model::PddBlend ab = model::plan_pdd_audio_blend(
            {}, 32, s8[step], s8[step + 1], model::shift_video, model::shift_audio, audio_scale);
        require(vb.start == step * 4 && vb.count == 4, "8-step video span covers 4 bins");
        require(ab.start == step * 4 && ab.count == 4, "8-step audio span covers 4 bins");
        float wsum = 0.f;
        const float dt_tot = ga32[ab.start] - ga32[ab.start + ab.count];
        for (int k = 0; k < ab.count; ++k) {
          const float want = (ga32[ab.start + k] - ga32[ab.start + k + 1]) / dt_tot;
          require(std::fabs(ab.weights[k] - want) < 1e-5f, "audio blend weights follow shift_audio dt");
          wsum += ab.weights[k];
        }
        require(std::fabs(wsum - 1.f) < 1e-5f, "audio blend weights sum to 1");
        require(std::fabs(ab.weights[0] - vb.weights[0]) > 1e-3f,
                "audio head weights diverge from shift_video weights");
      }

      for (int k = 0; k < 32; ++k) {
        const model::PddBlend ab = model::plan_pdd_audio_blend(
            {}, 32, gv32[k], gv32[k + 1], model::shift_video, model::shift_audio, audio_scale);
        require(ab.start == k && ab.count == 1 && std::fabs(ab.weights[0] - 1.f) < 1e-6f,
                "32-step schedule selects exact audio bin 1:1");
      }

      const model::PddBlend unshifted = model::plan_pdd_audio_blend(
          {}, 32, s8[0], s8[1], model::shift_video, model::shift_audio, 1.f);
      const model::PddBlend video0 = model::plan_pdd_blend(gv32, 32, s8[0], s8[1]);
      require(unshifted.start == video0.start && unshifted.count == video0.count &&
                  std::fabs(unshifted.weights[0] - video0.weights[0]) < 1e-6f,
              "audio_scale==1 keeps unshifted grid");
    }

    {
      model::Options omni_opts;
      model::apply_pdd_defaults(omni_opts, 32, {}, true);
      require(!omni_opts.pack.is_image_model, "Omni PDD with audio stays video model");
      require(omni_opts.pack.audio_mode != engine::AudioMode::none, "Omni PDD preserves audio mode");
      require(omni_opts.pack.sampler == model::Sampler::euler && omni_opts.sampler_name == "euler",
              "Omni PDD defaults to euler sampler");
      require(omni_opts.cfg_scale == 1.0f, "Omni PDD defaults to cfg=1.0");
      require(omni_opts.pack.megapixels == 0.92, "Omni PDD keeps 0.92 MP video default");

      h3_inputs default_frames_in{};
      default_frames_in.prompt = "clip";
      default_frames_in.frames = 0;
      const engine::Geometry g_omni = engine::geometry(default_frames_in, omni_opts.pack);
      require(g_omni.frames == 73, "Omni PDD with frames=0 keeps video default frames (not 1)");

      const std::vector<float> img_sigmas = {1.0f, 0.9675237f, 0.8875485f, 0.75f, 0.5327739f, 0.2320089f, 0.0f};
      model::Options img_opts;
      model::apply_pdd_defaults(img_opts, 6, img_sigmas, false);
      const engine::Geometry g_img = engine::geometry(default_frames_in, img_opts.pack);
      require(g_img.frames == 1, "image-only PDD with frames=0 still defaults to 1 frame");

      const std::vector<std::string_view> custom_omni_pairs = {"sampler=lcm", "cfg=2.5", "audio=none"};
      model::Options custom_omni = model::parse(custom_omni_pairs);
      model::apply_pdd_defaults(custom_omni, 32, {}, true);
      require(custom_omni.pack.sampler == model::Sampler::lcm, "explicit sampler preserved on Omni");
      require(custom_omni.cfg_scale == 2.5f, "explicit cfg preserved on Omni");
      require(custom_omni.pack.audio_mode == engine::AudioMode::none, "explicit audio=none preserved on Omni");
    }
  });
}
