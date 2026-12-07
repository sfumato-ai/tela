#include "check.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/h3/options.h"
#include "serve.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace h3;
namespace fs = std::filesystem;
using check::require;

engine::Options parse_eng(std::initializer_list<std::string_view> pairs, engine::Options base = {}) {
  std::vector<std::string_view> v(pairs);
  return engine::parse(v, std::move(base));
}

engine::Options parse_strs(const std::vector<std::string>& opts) {
  std::vector<std::string_view> v(opts.begin(), opts.end());
  return engine::parse(v);
}

model::Options parse_h3(std::initializer_list<std::string_view> pairs, engine::Options base = {}) {
  return model::parse(parse_eng(pairs, std::move(base)));
}

void write_stub_h3(const fs::path& path) {
  std::vector<std::uint16_t> w(8, 0x3f80);
  const TensorView tv{Dtype::bf16, {1, 8}, reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  write_safetensors(path, std::vector<std::pair<std::string, TensorView>>{
                              {"blocks.0.attn.qkv_proj.weight", tv},
                              {"audio_patch_proj.weight", tv},
                          });
}

cli::HttpRequest make_req(std::string method, std::string path, std::string body,
                          std::string content_type = "application/json") {
  cli::HttpRequest r;
  r.method = std::move(method);
  r.path = std::move(path);
  r.body = std::move(body);
  r.content_type = std::move(content_type);
  r.content_length = r.body.size();
  r.has_content_length = !r.body.empty();
  return r;
}

struct FormField {
  std::string_view name, value, filename = {}, mime = {};
};

cli::HttpRequest make_multipart(std::string path, std::initializer_list<FormField> fields) {
  static constexpr std::string_view k_b = "----IntBoundary";
  std::string body;
  for (const FormField& f : fields) {
    body += "--" + std::string(k_b) + "\r\nContent-Disposition: form-data; name=\"" + std::string(f.name) + "\"";
    if (!f.filename.empty()) body += "; filename=\"" + std::string(f.filename) + "\"";
    body += "\r\n";
    if (!f.mime.empty()) body += "Content-Type: " + std::string(f.mime) + "\r\n";
    body += "\r\n" + std::string(f.value) + "\r\n";
  }
  body += "--" + std::string(k_b) + "--\r\n";
  return make_req("POST", std::move(path), std::move(body), "multipart/form-data; boundary=" + std::string(k_b));
}

bool has_opt(const std::vector<std::string>& v, std::string_view x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}

void test_pdd_non_reload_and_checkpoint_switch_matrix() {
  const std::vector<float> pdd_sigmas = {1.0f, 0.9675237f, 0.8875485f, 0.75f, 0.5327739f, 0.2320089f, 0.0f};
  model::StepHead pdd6{};
  pdd6.kind = model::HeadKind::pdd;
  pdd6.pdd_steps = 6;
  pdd6.pdd_audio_steps = 6;
  pdd6.pdd_sigmas = pdd_sigmas;
  const std::vector<float> k3 = {1.0f, 0.8f, 0.4f, 0.0f};
  const std::vector<float> k2 = {1.0f, 0.5f, 0.0f};

  struct PddCase {
    std::vector<std::string_view> set_pairs;
    bool use_reset;
    bool expect_pdd_knots;
    model::Sampler expect_sampler;
    float expect_cfg;
    double expect_mp;
  };
  const PddCase pdd_cases[] = {
      {{"cfg=1.2"}, false, true, model::Sampler::euler, 1.2f, 16.0},
      {{"spark=on"}, false, true, model::Sampler::euler, 1.0f, 16.0},
      {{"checkpoint=pdd.safetensors", "cfg=1.5"}, true, true, model::Sampler::euler, 1.5f, 16.0},
      {{"checkpoint=pdd.safetensors", "steps=4"}, true, false, model::Sampler::euler, 1.0f, 16.0},
      {{"checkpoint=pdd.safetensors", "knots=1.0,0.5,0.0", "sampler=lcm", "megapixels=4.0"}, true, false, model::Sampler::lcm, 1.0f, 4.0},
  };
  const engine::Options pdd_open = parse_eng({"checkpoint=pdd.safetensors"});
  for (const PddCase& tc : pdd_cases) {
    std::vector<std::string_view> call;
    if (tc.use_reset) call.push_back("reset=on");
    call.insert(call.end(), tc.set_pairs.begin(), tc.set_pairs.end());
    model::Options m = model::parse(engine::parse(call, pdd_open));
    (void)model::apply_head_defaults(m, pdd6, false);
    if (tc.expect_pdd_knots) require(m.pack.knots == pdd_sigmas, "non-reload h3_set preserves PDD sigmas");
    else require(m.pack.knots != pdd_sigmas, "explicit steps/knots overrides PDD sigmas");
    require(m.pack.sampler == tc.expect_sampler && std::fabs(m.cfg_scale - tc.expect_cfg) < 1e-6f &&
                m.pack.is_image_model && std::fabs(m.pack.megapixels - tc.expect_mp) < 1e-6 &&
                m.pack.audio_mode == engine::AudioMode::none,
            "PDD non-reload h3_set preserves sampler/cfg/mp/audio invariants");
  }

  const engine::Options open_a = parse_eng({"checkpoint=a.safetensors", "knots=1.0,0.8,0.4,0.0"});
  struct SwitchCase {
    std::vector<std::string_view> pairs;
    std::vector<float> expect_knots;
    bool expect_explicit;
  };
  const SwitchCase switch_cases[] = {
      {{"reset=on", "checkpoint=b.safetensors", "knots=1.0,0.8,0.4,0.0"}, k3, true},
      {{"checkpoint=b.safetensors", "knots=1.0,0.8,0.4,0.0"}, k3, true},
      {{"knots=1.0,0.8,0.4,0.0", "checkpoint=b.safetensors"}, k3, true},
      {{"checkpoint=b.safetensors", "knots=1.0,0.5,0.0"}, k2, true},
      {{"checkpoint=b.safetensors"}, {}, false},
      {{"checkpoint=a.safetensors", "cfg=1.5"}, k3, true},
  };
  for (const SwitchCase& sc : switch_cases) {
    const engine::Options next_eng = engine::parse(sc.pairs, open_a);
    model::Options m = model::parse(next_eng);
    require(m.pack.knots == sc.expect_knots && m.has_explicit_knots == sc.expect_explicit,
            "checkpoint switch preserves explicit knots and clears inherited stale knots");
    if (!sc.expect_explicit) {
      (void)model::apply_head_defaults(m, pdd6, false);
      require(m.pack.knots == pdd_sigmas, "cleared stale knots allow target PDD defaults");
      model::Options follow = model::parse(parse_eng({"cfg=1.5"}, next_eng));
      require(follow.pack.knots.empty() && !follow.has_explicit_knots,
              "follow-up h3_set after checkpoint switch does not resurrect stale knots");
    }
  }
}

void test_steps_knots_sampler_matrix() {
  const std::vector<float> k3 = {1.0f, 0.8f, 0.4f, 0.0f};
  const std::vector<float> k2 = {1.0f, 0.5f, 0.0f};

  struct Case {
    std::vector<std::string_view> call1, call2, call3;
    int expect_steps;
    std::vector<float> expect_knots;
    model::Sampler expect_sampler;
  };
  const Case cases[] = {
      {{"steps=4", "knots=1.0,0.8,0.4,0.0"}, {}, {}, 0, k3, model::Sampler::lcm},
      {{"knots=1.0,0.8,0.4,0.0", "steps=4"}, {}, {}, 4, {}, model::Sampler::lcm},
      {{"knots=1.0,0.8,0.4,0.0"}, {"steps=4"}, {}, 4, {}, model::Sampler::lcm},
      {{"steps=4"}, {"knots=1.0,0.8,0.4,0.0"}, {}, 0, k3, model::Sampler::lcm},
      {{"steps=4", "knots=1.0,0.8,0.4,0.0"}, {"cfg=1.5"}, {}, 0, k3, model::Sampler::lcm},
      {{"steps=4", "knots=1.0,0.8,0.4,0.0"}, {"steps=8"}, {}, 8, {}, model::Sampler::lcm},
      {{"knots=1.0,0.8,0.4,0.0"}, {"steps=4", "knots=1.0,0.5,0.0"}, {}, 0, k2, model::Sampler::lcm},
      {{"sampler=euler", "knots=1.0,0.8,0.4,0.0"}, {}, {}, 0, k3, model::Sampler::euler},
      {{"knots=1.0,0.8,0.4,0.0", "sampler=euler"}, {}, {}, 0, k3, model::Sampler::euler},
      {{"sampler=euler", "knots=1.0,0.8,0.4,0.0"}, {"sampler=euler"}, {}, 0, k3, model::Sampler::euler},
      {{"sampler=euler", "knots=1.0,0.8,0.4,0.0"}, {"sampler=lcm"}, {}, 0, {}, model::Sampler::lcm},
      {{"sampler=euler", "knots=1.0,0.8,0.4,0.0"}, {"sampler=lcm", "knots=1.0,0.5,0.0"}, {"sampler=lcm"}, 0, k2, model::Sampler::lcm},
      {{"sampler=res_multistep", "knots=1.0,0.8,0.4,0.0"}, {"sampler=euler"}, {}, 0, {}, model::Sampler::euler},
  };
  for (const Case& c : cases) {
    engine::Options eng = engine::parse(c.call1);
    if (!c.call2.empty()) eng = engine::parse(c.call2, std::move(eng));
    if (!c.call3.empty()) eng = engine::parse(c.call3, std::move(eng));
    const model::Options m = model::parse(eng);
    require(m.steps == c.expect_steps && m.pack.knots == c.expect_knots && m.pack.sampler == c.expect_sampler,
            "steps/knots/sampler last-write-wins invariant");
  }
}

void test_refmod_and_vae_decode_matrix() {
  engine::Options cur = parse_eng({"refmod=a.safetensors"});
  cur = parse_eng({"first-frame=off", "last-frame=off", "refmod=a.safetensors"}, cur);
  model::Options m = model::parse(cur);
  require(m.refmods.size() == 1 && m.refmods[0].path == "a.safetensors", "shot 0 refmod not duplicated");

  cur = parse_eng({"first-frame=off", "refmod=b.safetensors"}, cur);
  m = model::parse(cur);
  require(m.refmods.size() == 1 && m.refmods[0].path == "b.safetensors", "shot 1 refmod replaces prior");

  cur = parse_eng({"refmod=b.safetensors", "refmod=c.safetensors"}, cur);
  m = model::parse(cur);
  require(m.refmods.size() == 2 && m.refmods[0].path == "b.safetensors" && m.refmods[1].path == "c.safetensors",
          "single h3_set stacks multiple refmods");

  cur = parse_eng({"cfg=1.2"}, cur);
  require(model::parse(cur).refmods.size() == 2, "unrelated h3_set retains active refmods");

  cur = parse_eng({"refmod=none"}, cur);
  require(model::parse(cur).refmods.empty(), "refmod=none clears active refmods");

  for (const char* q : {"int8", "int8:bf16", "int4"}) {
    const std::string qopt = std::string("quant=vae-video-dec=") + q;
    const model::Options d1 = model::parse(std::vector<std::string_view>{"video-vae-decode=/custom/dec.safetensors", qopt});
    const model::Options d2 = parse_h3({"video-vae-decode=/custom/dec.safetensors", qopt});
    require(d1.video_vae_decode == "/custom/dec.safetensors" && d2.video_vae_decode == "/custom/dec.safetensors",
            "explicit video-vae-decode survives quant=vae-video-dec=" + std::string(q));
  }
  const model::Options d_def = parse_h3({"quant=vae-video-dec=int8:bf16"});
  require(d_def.video_vae_decode == model::k_vae_int8_file &&
              d_def.vae_decode_precision == vae::DecodePrecision::int8_bf16,
          "default video-vae-decode still picks int8 file when not explicitly set");
}

void test_serve_preset_model_mask_and_multipart_matrix() {
  const check::ScratchDir tmp("serve_interactions");
  const fs::path diff_dir = tmp.dir / "models" / "diffusion_models";
  fs::create_directories(diff_dir);
  write_stub_h3(diff_dir / "startup.safetensors");
  write_stub_h3(diff_dir / "explicit_model.safetensors");

  const fs::path startup_preset = tmp.dir / "startup.txt";
  std::ofstream(startup_preset) << "checkpoint=startup.safetensors\nquant=dit=w4a8\nlora=style.safetensors:0.8:branch\n"
                                   "steps=4\nsampler=euler\nvram-budget=12gb\npreload-codecs=off\nspark=on\n";
  {
    cli::ServeOptionPolicy policy;
    cli::partition_startup_options(std::vector<std::string>{"preset=" + startup_preset.string(), "vram-budget=16gb"}, policy);
    policy.startup_checkpoint = (diff_dir / "startup.safetensors").string();
    policy.startup_family = "h3";
    require(!cli::serves_preloaded_codecs(policy.global_options), "preset preload-codecs=off respected");

    const engine::Options parsed = parse_strs(
        cli::build_effective_options(policy, policy.startup_checkpoint, "h3", std::vector<std::string>{"cfg=1.5"}));
    require(parsed.overrides.weights == linear::Format::int4 && parsed.overrides.linear == linear::Path::w4a8 &&
                parsed.loras.size() == 1 && parsed.loras[0].path == "style.safetensors" && parsed.steps == 4 &&
                parsed.sampler_name == "euler" && parsed.vram_budget_bytes == (std::size_t(16) << 30) &&
                !parsed.is_preload_codecs && has_opt(parsed.extra, "spark=on"),
            "serve startup preset engine options preserved and CLI overrides win");

    cli::ServeOptionPolicy reset_policy;
    cli::partition_startup_options(
        std::vector<std::string>{"preset=" + startup_preset.string(), "reset=on", "vram-budget=8gb"}, reset_policy);
    const engine::Options rp = parse_strs(reset_policy.global_options);
    require(rp.steps == 0 && rp.loras.empty() && rp.vram_budget_bytes == (std::size_t(8) << 30),
            "reset=on in startup options clears earlier preset options");
  }

  const fs::path req_preset = tmp.dir / "req_preset.txt";
  std::ofstream(req_preset) << "checkpoint=preset_model.safetensors\ncfg=2.5\n";

  const std::string fake_png("\x89PNG\r\n\x1a\n\x00\x00\x00\x0d" "IHDR", 16);
  cli::RenderJob last_job;
  bool use_real_ref_loader = false;
  cli::RenderBackend backend;
  backend.default_model = "startup.safetensors";
  backend.models_dir = tmp.dir / "models";
  backend.work_dir = tmp.dir / "work";
  backend.render = [&](const cli::RenderJob& job, const cli::ProgressFn&) -> cli::RenderResult {
    last_job = job;
    if (use_real_ref_loader) (void)cli::load_render_refs(cli::parse_refs(job.refs), job.frames);
    cli::write_binary_file(job.out, fake_png);
    return {.out = job.out, .frames = 1, .width = 512, .height = 512};
  };
  cli::ApiRouter router(std::move(backend));

  cli::ServeOptionPolicy policy;
  cli::partition_startup_options({}, policy);
  policy.startup_checkpoint = (diff_dir / "startup.safetensors").string();
  policy.startup_family = "h3";
  for (const auto& [req_model, want_ckpt] : std::vector<std::pair<std::string, std::string>>{
           {"explicit_model", (diff_dir / "explicit_model.safetensors").string()},
           {"startup.safetensors", (diff_dir / "startup.safetensors").string()},
       }) {
    const std::string body =
        nlohmann::json{{"prompt", "hi"}, {"preset", req_preset.string()}, {"model", req_model}}.dump();
    require(router.dispatch(make_req("POST", "/v1/images/generations", body)).status == 200,
            "images/generations preset+model returns 200");
    const engine::Options parsed = parse_strs(cli::build_effective_options(policy, want_ckpt, "h3", last_job.options));
    require(parsed.checkpoint == want_ckpt && std::fabs(parsed.cfg_scale - 2.5f) < 1e-6f,
            "explicit model overrides preset checkpoint while keeping preset cfg");
  }

  const std::string data_uri = "data:image/png;base64," + cli::base64::encode(fake_png);
  {
    const cli::HttpResponse r_mp = router.dispatch(make_multipart("/v1/images/edits", {
        {"prompt", "inpaint"},
        {"image", fake_png, "base.png", "image/png"},
        {"ref", fake_png, "id.png", "image/png"},
        {"mask", fake_png, "m.png", "image/png"},
    }));
    require(r_mp.status == 200 && last_job.refs.size() == 1,
            "multipart edit with mask moves primary image to canvas and keeps extra ref");
    const model::Options o_mp = model::parse(parse_strs(last_job.options));
    require(!o_mp.canvas.empty() && !o_mp.mask.empty() && o_mp.codec_opsd.ref_mask.empty(),
            "multipart images/edits mask wires inpaint canvas+mask");

    const std::string json_edit = nlohmann::json{{"prompt", "inpaint"}, {"image", data_uri}, {"mask", data_uri}}.dump();
    require(router.dispatch(make_req("POST", "/v1/images/edits", json_edit)).status == 200 && last_job.refs.empty(),
            "JSON images/edits with mask wires canvas+mask");
    const model::Options o_json = model::parse(parse_strs(last_job.options));
    require(!o_json.canvas.empty() && !o_json.mask.empty() && o_json.codec_opsd.ref_mask.empty(),
            "JSON images/edits mask populates inpaint canvas+mask");
  }

  {
    const cli::HttpResponse r1 = router.dispatch(make_multipart("/v1/images/edits", {
        {"prompt", "edit"}, {"options", "spark=on"}, {"options[]", "step_cache=off"},
        {"image", fake_png, "a.png", "image/png"},
    }));
    require(r1.status == 200 && has_opt(last_job.options, "spark=on") && has_opt(last_job.options, "step_cache=off"),
            "multipart repeated options and options[] parse as array");

    const cli::HttpResponse r2 = router.dispatch(make_multipart("/v1/images/edits", {
        {"prompt", "edit"}, {"options", R"(["spark=on","step_cache=off"])"},
        {"image", fake_png, "a.png", "image/png"},
    }));
    require(r2.status == 200 && has_opt(last_job.options, "spark=on") && has_opt(last_job.options, "step_cache=off"),
            "multipart JSON array options parses cleanly");

    const cli::HttpResponse r3 = router.dispatch(make_multipart("/v1/images/edits", {
        {"prompt", "edit"}, {"options", "reset=on"},
        {"image", fake_png, "a.png", "image/png"},
    }));
    require(r3.status == 400 && nlohmann::json::parse(r3.body)["error"]["param"] == "options",
            "multipart forbidden option still rejected with HTTP 400");
  }

  use_real_ref_loader = true;
  for (const char* missing : {"/no/such/missing.png", "/no/such/missing.mp4", "/no/such/missing.wav"}) {
    const std::string body = nlohmann::json{{"prompt", "hi"}, {"refs", nlohmann::json::array({missing})}}.dump();
    const cli::HttpResponse r = router.dispatch(make_req("POST", "/v1/images/generations", body));
    require(r.status == 400 && nlohmann::json::parse(r.body)["error"]["param"] == "refs",
            std::string("missing ref returns HTTP 400 with param=refs for ") + missing);
  }
  router.shutdown();
}

}

int main() {
  return check::run("engine_interactions", [] {
    test_pdd_non_reload_and_checkpoint_switch_matrix();
    test_steps_knots_sampler_matrix();
    test_refmod_and_vae_decode_matrix();
    test_serve_preset_model_mask_and_multipart_matrix();
  });
}
