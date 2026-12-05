// CPU unit tests for S5-06 production features: --audio forced|generate|none, --lora none, pack() audio modes,
// and h3 serve HTTP/JSON request parsing & validation.
#include "check.h"
#include "engine/options.h"
#include "engine/stages.h"
#include "serve.h"

#include <filesystem>
#include <string>
#include <vector>

using namespace h3;
namespace fs = std::filesystem;

namespace {

engine::Options parse_opts(std::initializer_list<std::string_view> pairs, engine::Options base = {}) {
  std::vector<std::string_view> v(pairs);
  return engine::parse(v, std::move(base));
}

void expect_err(const std::function<void()>& fn, std::string_view needle, const std::string& label) {
  const std::string err = check::error_of(fn);
  check::require(!err.empty(), label + ": expected error, got none");
  check::require(err.find(needle) != std::string::npos, label + ": expected '" + std::string(needle) + "' in '" + err + "'");
}

}  // namespace

int main() {
  return check::run("engine_serve", [] {
    // 1. --audio forced|generate|none & --lora none & --preload-codecs
    const fs::path preset = fs::path(__FILE__).parent_path() / "../../presets/default.txt";
    const engine::Options def{};
    check::require(def.pack.audio_mode == engine::AudioMode::forced, "default audio_mode must be forced");
    check::require(!def.is_preload_codecs, "default preload_codecs must be false");

    const engine::Options gen = parse_opts({"audio=generate", "preload_codecs=on"});
    check::require(gen.pack.audio_mode == engine::AudioMode::generate && gen.is_preload_codecs, "audio=generate + preload_codecs");

    const engine::Options none = parse_opts({"audio=NONE"});
    check::require(none.pack.audio_mode == engine::AudioMode::none, "audio=NONE case-insensitive");

    const engine::Options forced = parse_opts({"audio=none", "audio=forced"});
    check::require(forced.pack.audio_mode == engine::AudioMode::forced, "audio=forced overrides none");
    expect_err([] { (void)parse_opts({"audio=invalid"}); }, "audio", "bad audio mode");

    // --lora none clears preset LoRAs cleanly
    const engine::Options with_preset = parse_opts({"preset=" + preset.string()});
    check::require(with_preset.loras.size() == 1, "preset has 1 lora");
    const engine::Options cleared = parse_opts({"preset=" + preset.string(), "lora=none"});
    check::require(cleared.loras.empty(), "--lora none must clear preset loras");
    const engine::Options cleared_then_added = parse_opts({"preset=" + preset.string(), "lora=none", "lora=custom.safetensors:0.8"});
    check::require(cleared_then_added.loras.size() == 1 && cleared_then_added.loras[0].path == "custom.safetensors" &&
                       cleared_then_added.loras[0].strength == 0.8f,
                   "--lora none followed by --lora keeps only new lora");

    // reset=on reverts sticky per-request options cleanly (used by h3 serve)
    const engine::Options dirty = parse_opts({"audio=none", "megapixels=0.5"}, with_preset);
    const engine::Options reset_back = parse_opts({"reset=on", "preset=" + preset.string()}, dirty);
    check::require(reset_back.pack.audio_mode == engine::AudioMode::forced && reset_back.pack.megapixels == with_preset.pack.megapixels,
                   "reset=on must clear sticky per-request options");
    expect_err([] { (void)cli::parse_http_request("POST /render HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"); },
               "Transfer-Encoding", "reject chunked transfer encoding");

    // 2. pack() under AudioMode::generate (with & without ref audio) and AudioMode::none
    {
      std::vector<std::uint8_t> guide_rgb(std::size_t(5) * 64 * 64 * 3, 128);
      std::vector<std::uint8_t> sheet_rgb(std::size_t(64) * 64 * 3, 64);
      h3_inputs in{};
      in.guide = guide_rgb.data(), in.guide_frames = 5, in.guide_width = 64, in.guide_height = 64, in.guide_fps = 24.f;
      in.sheet = sheet_rgb.data(), in.sheet_width = 64, in.sheet_height = 64;
      in.prompt = "test";
      in.width = 64, in.height = 64, in.frames = 5, in.seed = 42;

      engine::PackSettings ps;
      ps.knots = {1.f, 0.5f, 0.f};
      ps.audio_mode = engine::AudioMode::generate;

      // Without input audio: ref_audio omitted, mask_audio empty (generate)
      const engine::Geometry g_noaud = engine::geometry(in, ps);
      check::require(g_noaud.reference_t == 0 && g_noaud.audio_t > 0, "geometry without audio still sets audio_t");
      engine::Encoded enc{};
      enc.prompt.tags.assign(4, 1);
      enc.prompt.states.assign(std::size_t(4) * model::text_dim, __nv_bfloat16(0.f));
      enc.sheet = {std::vector<float>(std::size_t(24) * 1 * 4 * 4, 0.f), 4, 4, {}};
      enc.guide = {std::vector<float>(std::size_t(24) * 2 * (g_noaud.guide_height / 16) * (g_noaud.guide_width / 16), 0.f),
                   2, g_noaud.guide_height / 16, g_noaud.guide_width / 16, {}, {}};
      const model::Request r_gen_silent = engine::pack(enc, in, ps);
      check::require(r_gen_silent.mask_audio.empty(), "generate mode must leave mask_audio empty");
      check::require(r_gen_silent.cond_audio.empty(), "silent generate mode must have empty cond_audio");
      check::require(r_gen_silent.audio.size() == std::size_t(32) * 2 * g_noaud.audio_t, "target audio latent sized to audio_t");

      // None mode with audio pointer still omits ref_audio and leaves mask_audio empty
      ps.audio_mode = engine::AudioMode::none;
      const model::Request r_none = engine::pack(enc, in, ps);
      check::require(r_none.mask_audio.empty() && r_none.cond_audio.empty(), "none mode omits ref_audio & mask_audio");

      // Forced mode without audio must still reject
      ps.audio_mode = engine::AudioMode::forced;
      expect_err([&] { (void)engine::pack(enc, in, ps); }, "forced audio", "forced mode without audio rejects");
    }

    // 3. h3 serve: parse_listen_addr, parse_http_request, parse_render_json
    {
      const auto [h1, p1] = cli::parse_listen_addr("127.0.0.1:8765");
      check::require(h1 == "127.0.0.1" && p1 == 8765, "host:port parse");
      const auto [h2, p2] = cli::parse_listen_addr(":9000");
      check::require(h2 == "127.0.0.1" && p2 == 9000, ":port default host");
      const auto [h3, p3] = cli::parse_listen_addr("0.0.0.0:18080");
      check::require(h3 == "0.0.0.0" && p3 == 18080, "0.0.0.0:port parse");
      expect_err([] { (void)cli::parse_listen_addr("127.0.0.1:99999"); }, "port", "out-of-range port");
      expect_err([] { (void)cli::parse_listen_addr(""); }, "empty", "empty listen addr");

      const cli::HttpRequest hget = cli::parse_http_request("GET /health?verbose=1 HTTP/1.1\r\nHost: localhost\r\n\r\n");
      check::require(hget.method == "GET" && hget.path == "/health" && hget.body.empty(), "GET /health parse");

      const std::string body = R"({"refs":["/a.png","/b.mp4"],"prompt":"hi","size":"0.92mp","seed":1001,"audio":"generate","out":"/tmp/o.mp4","options":["step_cache=off"]})";
      const cli::HttpRequest hpost = cli::parse_http_request(
          "POST /render HTTP/1.1\r\nContent-Type: application/json\r\ncontent-length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
      check::require(hpost.method == "POST" && hpost.path == "/render" && hpost.has_content_length &&
                         hpost.content_length == body.size() && hpost.body == body,
                     "POST /render HTTP parse");

      const cli::RenderJob job = cli::parse_render_json(hpost.body);
      check::require(job.refs.size() == 2 && job.refs[0] == "/a.png" && job.refs[1] == "/b.mp4" &&
                         job.prompt == "hi" && job.size == "0.92mp" && job.seed == 1001 &&
                         job.audio == "generate" && job.out == "/tmp/o.mp4" &&
                         job.options.size() == 1 && job.options[0] == "step_cache=off",
                     "POST /render JSON fields");

      expect_err([] { (void)cli::parse_http_request("BADLINE\r\n\r\n"); }, "malformed", "bad HTTP request line");
      expect_err([] { (void)cli::parse_render_json("{bad json"); }, "invalid JSON", "bad JSON");
      // Round 10: 0-ref T2I/T2V allowed (empty or omitted refs), plus cfg, prompt_neg, sampler, dwd_adapter, /free
      {
        const cli::RenderJob t2i = cli::parse_render_json(
            R"({"refs":[],"prompt":"a portrait","prompt_neg":"blurry","cfg":3.5,"sampler":"euler","frames":1,"out":"/o.png"})");
        check::require(t2i.refs.empty() && t2i.prompt == "a portrait" && t2i.prompt_neg == "blurry" &&
                           t2i.cfg == 3.5f && t2i.sampler == "euler" && t2i.frames == 1 && t2i.out == "/o.png",
                       "0-ref T2I JSON with cfg/prompt_neg/sampler");
        check::require(cli::is_image_output_ext(t2i.out) && !cli::is_image_output_ext("/o.mp4"), "image ext dispatch");

        const cli::RenderJob t2v = cli::parse_render_json(
            R"({"prompt":"ocean waves","frames":73,"vram_budget":"8gb","window_frames":73,"window_overlap":39,"out":"/o.mp4"})");
        check::require(t2v.refs.empty() && t2v.frames == 73 && t2v.options.size() == 3, "omitted refs T2V JSON");

        const engine::Clip empty_clip{};
        const std::vector<h3_picture> no_sheets{};
        const engine::Pcm no_pcm{};
        const h3_inputs zero_in = cli::build_inputs(empty_clip, no_sheets, t2i.prompt, false, no_pcm,
                                                    1024, 1024, 1, 7, t2i.prompt_neg, t2i.cfg);
        check::require(zero_in.guide == nullptr && zero_in.guide_frames == 0 && zero_in.sheet == nullptr &&
                           zero_in.sheet_count == 0 && std::string(zero_in.prompt_neg) == "blurry" &&
                           zero_in.cfg_scale == 3.5f,
                       "build_inputs 0-ref + cfg + prompt_neg");

        const cli::HttpRequest hfree = cli::parse_http_request("POST /free HTTP/1.1\r\nContent-Length: 0\r\n\r\n");
        check::require(hfree.method == "POST" && hfree.path == "/free", "POST /free HTTP parse");
      }
      expect_err([] { (void)cli::parse_render_json(R"({"refs":"bad","prompt":"x","out":"/o.mp4"})"); }, "refs", "non-array refs");
      expect_err([] { (void)cli::parse_render_json(R"({"refs":[""],"prompt":"x","out":"/o.mp4"})"); }, "refs", "empty string in refs");
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","cfg":-1})"); }, "cfg", "negative cfg");
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","cfg":"high"})"); }, "cfg", "non-number cfg");
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","frames":-5})"); }, "frames", "negative frames");
      expect_err([] { (void)cli::parse_render_json(R"({"refs":["/a.png"],"prompt":"","out":"/o.mp4"})"); }, "prompt", "empty prompt");
      expect_err([] { (void)cli::parse_render_json(R"({"refs":["/a.png"],"prompt":"x","out":""})"); }, "out", "empty out");
      expect_err([] { (void)cli::parse_render_json(R"({"refs":["/a.png"],"prompt":"x","out":"/o.mp4","audio":"bogus"})"); }, "audio", "bad audio in JSON");
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","sampler":"bogus"})"); }, "sampler", "unknown sampler in JSON");

      // Round 11 HTTP hardening: duplicate Content-Length, seed=-1, steps, rejected reset/device, int range, @file safety
      expect_err([] { (void)cli::parse_http_request("POST /render HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}"); },
                 "duplicate Content-Length", "reject duplicate Content-Length");
      {
        const cli::RenderJob rs = cli::parse_render_json(R"({"prompt":"x","out":"/o.png","seed":-1,"steps":4})");
        check::require(rs.options.size() == 1 && rs.options[0] == "steps=4", "top-level steps forwarded");
        const cli::RenderJob rs2 = cli::parse_render_json(R"({"prompt":"x","out":"/o.png","seed":-1})");
        check::require(rs.seed != 0 || rs2.seed != 0, "seed=-1 draws random seed");
      }
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","seed":-2})"); }, "seed", "seed < -1 rejected");
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","steps":0})"); }, "steps", "steps=0 rejected");
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","steps":-3})"); }, "steps", "negative steps rejected");
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","window_frames":-5})"); }, "window_frames", "negative window_frames rejected");
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","window_overlap":-1})"); }, "window_overlap", "negative window_overlap rejected");
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","width":3000000000})"); }, "width", "width > INT_MAX rejected");
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","options":["reset=on"]})"); }, "reset", "options reset rejected");
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","options":["device=1"]})"); }, "device", "options device rejected");
      expect_err([] { (void)cli::resolve_prompt_text("@/dev/zero"); }, "regular file", "resolve_prompt_text rejects /dev/zero");
      {
        const cli::RenderJob kf = cli::parse_render_json(
            R"({"prompt":"transition","out":"/o.mp4","first_frame":"/a.png","last_frame":"/b.png","frames":73})");
        check::require(kf.frames == 73 && kf.options.size() == 2 &&
                           kf.options[0] == "first_frame=/a.png" && kf.options[1] == "last_frame=/b.png",
                       "serve JSON forwards first_frame and last_frame");
        expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","first_frame":123})"); },
                   "first_frame", "non-string first_frame rejected");
        expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","last_frame":["b.png"]})"); },
                   "last_frame", "non-string last_frame rejected");
        const cli::RenderJob rc = cli::parse_render_json(
            R"({"prompt":"swap","out":"/o.mp4","ref_cache":"dna:0,3"})");
        check::require(rc.options.size() == 1 && rc.options[0] == "ref_cache=dna:0,3",
                       "serve JSON forwards ref_cache");
        expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","ref_cache":true})"); },
                   "ref_cache", "non-string ref_cache rejected");
      }
      {
        const cli::RenderJob enc = cli::parse_render_json(
            R"({"prompt":"x","out":"/o.mp4","crf":0,"pix_fmt":"YUV444P"})");
        check::require(enc.crf.has_value() && *enc.crf == 0 && enc.pix_fmt.has_value() && *enc.pix_fmt == "yuv444p",
                       "serve JSON parses crf and pix_fmt");
        expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","crf":-1})"); },
                   "crf", "crf=-1 rejected in JSON");
        expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","crf":52})"); },
                   "crf", "crf=52 rejected in JSON");
        expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","pix_fmt":"rgb24"})"); },
                   "pix-fmt", "invalid pix_fmt rejected in JSON");
        const cli::RenderJob rm = cli::parse_render_json(
            R"({"refs":["/s.mp4","/r1.png"],"prompt":"swap","out":"/o.mp4","remake":true,"pins":"0","short_edge":736,"keyframe_until":0.9})");
        check::require(rm.options.size() == 4 && rm.options[0] == "remake=on" && rm.options[1] == "pins=0" &&
                           rm.options[2] == "short-edge=736" && rm.options[3].starts_with("keyframe-until=0.9"),
                       "serve JSON parses remake, pins, short_edge, and keyframe_until");
        expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","remake":123})"); },
                   "remake", "invalid remake type rejected in JSON");
        expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","pins":[0]})"); },
                   "pins", "non-string pins rejected in JSON");
        expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","keyframe_until":"high"})"); },
                   "keyframe_until", "non-numeric keyframe_until rejected in JSON");
      }
      {
        const cli::ParsedRef r1 = cli::parse_ref_spec(R"(E:\path\img.png)");
        check::require(r1.kind == cli::RefKind::image && r1.path == R"(E:\path\img.png)" && r1.mp == 0.0,
                       "Windows drive-letter image ref without size");
        const cli::ParsedRef r2 = cli::parse_ref_spec(R"(E:\path\img.png:0.92mp)");
        check::require(r2.kind == cli::RefKind::image && r2.path == R"(E:\path\img.png)" &&
                           std::abs(r2.mp - 0.92) < 1e-6,
                       "Windows drive-letter image ref with mp size");
        const cli::ParsedRef r3 = cli::parse_ref_spec(R"(E:\path\img.png:640x768)");
        check::require(r3.kind == cli::RefKind::image && r3.path == R"(E:\path\img.png)" &&
                           std::abs(r3.mp - (640.0 * 768.0 / (1024.0 * 1024.0))) < 1e-6,
                       "Windows drive-letter image ref with WxH size");
        const cli::ParsedRef r_dir = cli::parse_ref_spec(R"(E:\dir:640x768\img.png)");
        check::require(r_dir.kind == cli::RefKind::image && r_dir.path == R"(E:\dir:640x768\img.png)" && r_dir.mp == 0.0,
                       "directory colon is never parsed as ref size suffix");
        const cli::ParsedRef r4 = cli::parse_ref_spec("E:/path/vid.mp4:0.23mp");
        check::require(r4.kind == cli::RefKind::video && r4.path == "E:/path/vid.mp4" && r4.guide_mp_text == "0.23",
                       "Windows forward-slash video ref with mp size");
        const cli::ParsedRef r5 = cli::parse_ref_spec(R"(E:\path\aud.wav)");
        check::require(r5.kind == cli::RefKind::audio && r5.path == R"(E:\path\aud.wav)",
                       "Windows drive-letter audio ref");
      }
    }
  });
}
