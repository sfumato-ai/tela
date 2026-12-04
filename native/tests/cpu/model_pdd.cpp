// CPU unit tests for MiniMax-H3-Image PDD support: config parsing, ComfyUI _pdd_head span/blend math,
// zero-boilerplate PDD + 16 MP defaults, _size_short_edge ref scaling, vision prefix, and config metadata preservation.
#include "check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/stages.h"
#include "kernels/linear/calibrate_int4.h"
#include "models/h3/dit.h"
#include "models/common/tokenizer.h"
#include "models/qwen3vl/qwen3vl_tokens.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace h3;
namespace fs = std::filesystem;

constexpr const char* k_h3_image_cfg =
    R"({"transformer": {"pdd_steps": 6, "pdd_sigmas": [1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0]}})";

std::string error_of(auto&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

struct TempDir {
  fs::path dir;
  explicit TempDir(const char* name) {
    dir = fs::temp_directory_path() / (std::string("h3_test_") + name + "_" + std::to_string(os::process_id()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

fs::path tokenizer_dir() {
  return fs::weakly_canonical(fs::path(__FILE__)).parent_path().parent_path().parent_path() / "assets/qwen2-tokenizer";
}

}  // namespace

int main() {
  return check::run("model_pdd", [] {
    using check::require;

    // 1. parse_pdd_config: nested official metadata, top-level metadata, row-count fallback, and validation errors.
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

      require(!error_of([] { (void)model::parse_pdd_config(k_h3_image_cfg, model::video_in); }).empty(),
              "metadata steps vs row count mismatch must throw");
      require(!error_of([] { (void)model::parse_pdd_config(R"({"pdd_steps": 2, "pdd_sigmas": [1.0, 0.5]})", 0); }).empty(),
              "wrong sigma count must throw");
      require(!error_of([] { (void)model::parse_pdd_config(R"({"pdd_steps": 2, "pdd_sigmas": [1.0, 0.5, 0.6]})", 0); }).empty(),
              "non-decreasing sigmas must throw");
    }

    // 2. pdd_span & blend_pdd_head: exact ComfyUI _pdd_head single-step and multi-step dt-weighted math.
    {
      const std::vector<float> grid = {1.0f, 0.9675237f, 0.8875485f, 0.75f, 0.5327739f, 0.2320089f, 0.0f};
      for (int k = 0; k < 6; ++k) {
        const model::PddSpan sp = model::pdd_span(grid, 6, grid[k], grid[k + 1]);
        require(sp.start == k && sp.stop == k + 1, "standard 6-step span must map 1:1");
      }
      // Custom 3-step schedule spanning 2 grid intervals per step: [0,2), [2,4), [4,6).
      const model::PddSpan s0 = model::pdd_span(grid, 6, grid[0], grid[2]);
      const model::PddSpan s1 = model::pdd_span(grid, 6, grid[2], grid[4]);
      const model::PddSpan s2 = model::pdd_span(grid, 6, grid[4], grid[6]);
      require(s0.start == 0 && s0.stop == 2, "multi-step span [0,2)");
      require(s1.start == 2 && s1.stop == 4, "multi-step span [2,4)");
      require(s2.start == 4 && s2.stop == 6, "multi-step span [4,6)");

      // Synthetic stacked head bank: 6 heads x 4 floats.
      constexpr std::size_t stride = 4;
      std::vector<float> raw(6 * stride);
      for (int k = 0; k < 6; ++k)
        for (std::size_t i = 0; i < stride; ++i)
          raw[std::size_t(k) * stride + i] = float((k + 1) * 10 + int(i));

      std::vector<float> out(stride);
      // Single-step k=0 -> raw[0] only.
      model::blend_pdd_head(raw, stride, grid, 0, 1, out.data());
      for (std::size_t i = 0; i < stride; ++i)
        require(std::fabs(out[i] - raw[i]) < 1e-6f, "single step k=0 equals rows[0]");

      // Single-step k=3 -> raw[0] + raw[3].
      model::blend_pdd_head(raw, stride, grid, 3, 4, out.data());
      for (std::size_t i = 0; i < stride; ++i)
        require(std::fabs(out[i] - (raw[i] + raw[3 * stride + i])) < 1e-6f, "single step k=3 equals rows[0]+rows[3]");

      // Multi-step [0, 2): head 0 = rows[0], head 1 = rows[0] + rows[1]; dt-weighted mean = rows[0] + w1 * rows[1].
      model::blend_pdd_head(raw, stride, grid, 0, 2, out.data());
      const double dt0 = double(grid[0]) - double(grid[1]);
      const double dt1 = double(grid[1]) - double(grid[2]);
      const double w1 = dt1 / (dt0 + dt1);
      for (std::size_t i = 0; i < stride; ++i) {
        const double expect = double(raw[i]) + w1 * double(raw[stride + i]);
        require(std::fabs(double(out[i]) - expect) < 1e-5, "multi-step [0,2) dt-weighted blend");
      }

      // Multi-step [1, 4): rows[0] + w0*rows[1] + w1*rows[2] + w2*rows[3].
      model::blend_pdd_head(raw, stride, grid, 1, 4, out.data());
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

    // 3. Zero-boilerplate PDD defaults + 16 MP target default for H3-Image (video checkpoints untouched).
    {
      const std::vector<float> pdd_sigmas = {1.0f, 0.9675237f, 0.8875485f, 0.75f, 0.5327739f, 0.2320089f, 0.0f};
      engine::Options img_opts;
      engine::apply_pdd_defaults(img_opts, 6, pdd_sigmas, /*has_audio=*/false);
      require(img_opts.pack.knots == pdd_sigmas, "PDD default knots");
      require(img_opts.pack.sampler == model::Sampler::euler && img_opts.sampler_name == "euler", "PDD default euler");
      require(img_opts.cfg_scale == 1.0f, "PDD default cfg=1.0");
      require(img_opts.pack.audio_mode == engine::AudioMode::none, "PDD default audio=none");
      require(img_opts.pack.is_image_model && img_opts.pack.megapixels == 16.0, "H3-Image default 16 MP");

      // Verify 16 MP geometry: pure T2I -> 4096x4096, 3:4 ref -> 3552x4736.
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
      // ComfyUI _size_short_edge on 300x400: short edge 300 -> vision 1024x1376, VAE 1024x1376.
      require(g_edit.sheets.size() == 1 && g_edit.sheets[0].vision_width == 1024 && g_edit.sheets[0].vision_height == 1376,
              "H3-Image vision ref short edge == 1024");
      require(g_edit.sheets[0].width == 1024 && g_edit.sheets[0].height == 1376,
              "H3-Image VAE ref short edge clamped to [1024, 2048]");

      // Explicit caller overrides must NOT be overwritten.
      const std::vector<std::string_view> custom_pairs = {
          "knots=1.0,0.5,0.0", "sampler=lcm", "cfg=3.5", "megapixels=1.0", "audio=generate", "image_vae=off"};
      engine::Options custom = engine::parse(custom_pairs);
      engine::apply_pdd_defaults(custom, 6, pdd_sigmas, /*has_audio=*/false);
      require(custom.pack.knots.size() == 3, "explicit knots preserved");
      require(custom.pack.sampler == model::Sampler::lcm, "explicit sampler preserved");
      require(custom.cfg_scale == 3.5f, "explicit cfg preserved");
      require(custom.pack.megapixels == 1.0, "explicit megapixels preserved");
      require(custom.pack.audio_mode == engine::AudioMode::generate, "explicit audio mode preserved");
      require(custom.image_vae.empty(), "explicit image_vae=off preserved");

      // Video checkpoint (pdd_steps=1, has_audio=true) keeps 0.92 MP default untouched.
      engine::Options vid_opts;
      engine::apply_pdd_defaults(vid_opts, 1, {}, /*has_audio=*/true);
      require(!vid_opts.pack.is_image_model && vid_opts.pack.megapixels == 0.92, "video checkpoint keeps 0.92 MP");
    }

    // 4. _size_short_edge exact ComfyUI cases + explicit per-ref size override honored.
    {
      const auto [w1, h1] = engine::size_short_edge(3000, 4000, 1024, 1024);
      require(w1 == 1024 && h1 == 1376, "3000x4000 vision -> 1024x1376");
      const auto [w2, h2] = engine::size_short_edge(3000, 4000, 1024, 2048);
      require(w2 == 2048 && h2 == 2720, "3000x4000 VAE -> 2048x2720");
      const auto [w3, h3] = engine::size_short_edge(1500, 2000, 1024, 2048);
      require(w3 == 1504 && h3 == 1984, "1500x2000 VAE stays inside [1024, 2048] rounded to 32");
      const auto [w4, h4] = engine::size_short_edge(640, 480, 1024, 2048);
      require(w4 == 1376 && h4 == 1024, "640x480 upscaled to short edge 1024");

      // Explicit --ref face.png:640x768 (megapixels > 0) bypasses _size_short_edge.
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

    // 5. Vision prefix: "Picture %d: " (MiniMax-H3-Image) vs "<Picture %d>: " (Ref2VA/FL2VA).
    {
      const text_encoder::Tokenizer tok(tokenizer_dir(), text_encoder::h3_added_tokens());
      const text_encoder::Picture pic{nullptr, 512, 512, {}};
      const text_encoder::Tokens t_video = text_encoder::present(tok, pic);
      const text_encoder::Tokens t_image = text_encoder::present(tok, pic, "Picture %d: ");
      const std::vector<std::int32_t> want_video = tok.encode("<Picture 1>: ");
      const std::vector<std::int32_t> want_image = tok.encode("Picture 1: ");
      require(want_video != want_image, "video and image picture prefixes must tokenize differently");
      require(std::equal(want_video.begin(), want_video.end(), t_video.ids.begin()), "default prefix is <Picture 1>: ");
      require(std::equal(want_image.begin(), want_image.end(), t_image.ids.begin()), "H3-Image prefix is Picture 1: ");
    }

    // 5b. H3-Image image_vae auto prefers minimax_h3_image_vae_fp16.safetensors over ostris_h3_image_vae_fp16.safetensors.
    {
      const TempDir tmp("img_vae_pref");
      fs::create_directories(tmp.dir / "vae");
      const auto touch = [](const fs::path& p) {
        std::FILE* f = std::fopen(p.string().c_str(), "wb");
        if (f) std::fclose(f);
      };
      touch(tmp.dir / "vae" / engine::minimax_image_vae_file);
      require(engine::find_default_image_vae(tmp.dir).filename() == engine::minimax_image_vae_file,
              "falls back to official minimax_h3_image_vae_fp16 when ostris is absent");
      touch(tmp.dir / "vae" / engine::ostris_image_vae_file);
      require(engine::find_default_image_vae(tmp.dir).filename() == engine::ostris_image_vae_file,
              "prefers ostris_h3_image_vae_fp16 over official minimax_h3_image_vae_fp16");
      engine::Options o;
      o.models = tmp.dir;
      o.image_vae = "auto";
      engine::apply_pdd_defaults(o, 6, {}, /*has_audio=*/false);
      require(o.image_vae.filename() == engine::ostris_image_vae_file,
              "apply_pdd_defaults picks ostris_h3_image_vae_fp16 by default");
    }

    {
      const TempDir tmp("pdd_meta");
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
  });
}
