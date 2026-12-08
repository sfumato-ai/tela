#include "cli.h"
#include "core/log.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "engine/options.h"
#include "h3/engine.h"
#include "output_name.h"
#include "preview.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::cli {
namespace {

namespace fs = std::filesystem;

struct RenderCli {
  RefBundle refs;
  std::vector<fs::path> batch_guides;
  std::vector<std::string> refmods;
  fs::path first_frame, last_frame, canvas, output;
  std::string prompt, prompt_neg, request, name, shots;
  bool has_prompt = false, has_name = false;
  float cfg = 0.0f;
  std::uint64_t seed = 0;
  int width = 0, height = 0, frames = 0;
  engine::VideoEncodeOptions video_encode{};
  std::vector<std::string> options;
};

struct ShotSpec {
  std::string prompt;
  std::string prompt_neg;
  int frames = 0;
  std::optional<double> seconds;
  std::optional<std::uint64_t> seed;
  std::optional<float> cfg;
  std::optional<std::vector<std::string>> refmods;
  RefBundle refs;
  bool has_refs = false;
  std::optional<std::string> first_frame;
  std::optional<std::string> last_frame;
  std::optional<bool> chain;
};

bool is_off_token(std::string_view s) {
  const std::string low = ascii_lower(s);
  return low.empty() || low == "none" || low == "off";
}

bool is_facefix_requested(std::span<const std::string> options) {
  bool on = false;
  for (const std::string& o : options) {
    const auto [k, v, has_eq] = parse::split_pair(o, true);
    if (k == "reset") { on = false; continue; }
    if (k != "facefix") continue;
    const std::string low = ascii_lower(v);
    on = !has_eq || low.empty() || low == "on" || low == "1" || low == "true";
  }
  return on;
}

void check_refs_exist(const RefBundle& refs, const std::string& prefix = {}) {
  for (const GuideRef& g : refs.guides)
    if (!fs::exists(g.path)) throw std::runtime_error(prefix + "no such guide " + g.path.string());
  for (const SheetRef& s : refs.sheets)
    if (!fs::exists(s.path)) throw std::runtime_error(prefix + "no such reference image " + s.path.string());
  for (const fs::path& a : refs.audios)
    if (!fs::exists(a)) throw std::runtime_error(prefix + "no such audio " + a.string());
}

RenderCli parse_args(const std::vector<std::string>& args) {
  RenderCli cli;
  bool has_crf = false;
  std::vector<fs::path> list;
  for (FlagCursor cur{args, 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "ref") {
      cli.refs.add(cur.need(key, eq));
    } else if (key == "refmod") {
      const std::string val = cur.need(key, eq);
      const std::string low = ascii_lower(val);
      if (low == "none" || low == "off") cli.refmods.clear();
      else cli.refmods.push_back(val);
      cli.options.push_back("refmod=" + val);
    } else if (key == "shots") {
      cli.shots = cur.need(key, eq);
    } else if (key == "prompt") { cli.prompt = resolve_prompt_text(cur.need(key, eq)); cli.has_prompt = true; }
    else if (key == "prompt-neg") cli.prompt_neg = resolve_prompt_text(cur.need(key, eq));
    else if (key == "cfg") {
      cli.cfg = parse_flag_float(key, cur.need(key, eq));
      if (cli.cfg < 0.f) usage("--cfg must be 0 or more");
    } else if (key == "size") {
      try { apply_size_spec(cur.need(key, eq), cli.width, cli.height, cli.options); }
      catch (const std::exception& e) { usage(e.what()); }
    } else if (key == "first-frame") {
      const std::string val = cur.need(key, eq);
      cli.first_frame = (val == "off" || val == "none") ? fs::path{} : fs::path(val);
      cli.options.push_back("first-frame=" + val);
    } else if (key == "last-frame") {
      const std::string val = cur.need(key, eq);
      cli.last_frame = (val == "off" || val == "none") ? fs::path{} : fs::path(val);
      cli.options.push_back("last-frame=" + val);
    } else if (key == "guide") cli.refs.guides.push_back({cur.need(key, eq), 0.0, 0});
    else if (key == "guides") list.push_back(cur.need(key, eq));
    else if (key == "sheet") cli.refs.sheets.push_back({cur.need(key, eq), 0, 0});
    else if (key == "audio") {
      const std::string val = cur.need(key, eq);
      if (is_audio_mode_word(val)) cli.options.push_back("audio=" + ascii_lower(val));
      else cli.refs.audios.push_back(val);
    } else if (key == "output") cli.output = cur.need(key, eq);
    else if (key == "name") { cli.name = cur.need(key, eq); cli.has_name = true; }
    else if (key == "request") cli.request = cur.need(key, eq);
    else if (key == "seed") {
      const std::string val = cur.need(key, eq);
      cli.seed = (val == "-1" || val == "random") ? random_seed() : parse_flag_int<std::uint64_t>(key, val);
    } else if (key == "width" || key == "height") {
      const int v = parse_flag_int<int>(key, cur.need(key, eq));
      if (v <= 0) usage("--" + key + " must be positive");
      (key == "width" ? cli.width : cli.height) = v;
    } else if (key == "frames") {
      cli.frames = parse_flag_int<int>(key, cur.need(key, eq));
      if (cli.frames < 0) usage("--frames must be 0 or more");
    } else if (key == "canvas") {
      const std::string val = cur.need(key, eq);
      cli.canvas = (val == "off" || val == "none") ? fs::path{} : fs::path(val);
      cli.options.push_back("canvas=" + val);
    } else if (key == "mask" || key == "denoise" || key == "diff-diffusion" || key == "diff_diffusion") {
      push_engine_opt(cli.options, key, cur.need(key, eq));
    } else if (key == "facefix") {
      push_engine_opt(cli.options, key, cur.opt(eq));
    } else if (key == "pins" || key == "keyframe-until" || key == "keyframe_until") {
      push_engine_opt(cli.options, key, cur.need(key, eq));
    } else if (!parse_video_encode_flag(key, eq, cur, cli.video_encode, has_crf))
      push_engine_opt(cli.options, key, cur.opt(eq));
  }
  if ((cli.width == 0) != (cli.height == 0)) usage("--width and --height must both be set");
  for (const fs::path& file : list) {
    std::ifstream in(file);
    if (!in) usage("cannot read " + file.string());
    for (std::string line; std::getline(in, line);)
      if (const auto first = line.find_first_not_of(" \t\r"); first != std::string::npos && line[first] != '#')
        cli.batch_guides.push_back(line.substr(first, line.find_last_not_of(" \t\r") - first + 1));
  }
  if (!cli.batch_guides.empty() && !cli.refs.guides.empty())
    usage("--guides <list.txt> (batch mode) cannot be combined with --ref <video> or --guide");
  if (cli.output.empty() && !cli.request.empty()) usage("-o is missing");
  if (cli.has_name) {
    if (cli.name.empty()) usage("--name must not be empty");
    output_name::validate_template(cli.name);
  }
  if (cli.request.empty()) {
    const std::string eff_name = cli.has_name ? cli.name : output_name::default_template();
    output_name::validate_output_spec(cli.output, eff_name);
    resolve_video_encode(cli.video_encode, has_crf);
  }
  return cli;
}

std::vector<ShotSpec> load_shots_json(const std::string& spec) {
  const std::string raw = resolve_prompt_text(spec);
  const nlohmann::json doc = nlohmann::json::parse(raw, nullptr, false);
  const nlohmann::json* arr = doc.is_array() ? &doc : (doc.is_object() && doc.contains("shots") && doc["shots"].is_array() ? &doc["shots"] : nullptr);
  if (!arr || arr->empty()) throw std::runtime_error("--shots: expected a non-empty JSON array of shots");
  std::vector<ShotSpec> shots;
  shots.reserve(arr->size());
  for (std::size_t i = 0; i < arr->size(); ++i) {
    const nlohmann::json& obj = (*arr)[i];
    if (!obj.is_object() || !obj.contains("prompt") || !obj["prompt"].is_string())
      throw std::runtime_error("--shots: shot " + std::to_string(i + 1) + " is missing a string 'prompt'");
    ShotSpec sh;
    sh.prompt = obj["prompt"].get<std::string>();
    if (obj.contains("prompt_neg") && obj["prompt_neg"].is_string()) sh.prompt_neg = obj["prompt_neg"].get<std::string>();
    if (obj.contains("frames") && obj["frames"].is_number_integer()) {
      sh.frames = obj["frames"].get<int>();
    } else if (obj.contains("seconds") && obj["seconds"].is_number()) {
      const double sec = obj["seconds"].get<double>();
      if (!(sec > 0.0)) throw std::runtime_error("--shots: shot " + std::to_string(i + 1) + " seconds must be positive");
      sh.seconds = sec;
    }
    if (obj.contains("seed")) {
      if (obj["seed"].is_number_integer()) {
        const std::int64_t v = obj["seed"].get<std::int64_t>();
        sh.seed = v < 0 ? random_seed() : static_cast<std::uint64_t>(v);
      } else if (obj["seed"].is_number_unsigned()) {
        sh.seed = obj["seed"].get<std::uint64_t>();
      }
    }
    if (obj.contains("cfg") && obj["cfg"].is_number()) sh.cfg = obj["cfg"].get<float>();
    if (obj.contains("chain") && obj["chain"].is_boolean()) sh.chain = obj["chain"].get<bool>();
    if (obj.contains("continue") && obj["continue"].is_boolean()) sh.chain = obj["continue"].get<bool>();
    if (obj.contains("first_frame") && obj["first_frame"].is_string()) sh.first_frame = obj["first_frame"].get<std::string>();
    if (obj.contains("last_frame") && obj["last_frame"].is_string()) sh.last_frame = obj["last_frame"].get<std::string>();
    if (obj.contains("refmod")) {
      std::vector<std::string> rms;
      if (obj["refmod"].is_string()) {
        const std::string v = obj["refmod"].get<std::string>();
        const std::string low = ascii_lower(v);
        if (!v.empty() && low != "none" && low != "off") rms.push_back(v);
      } else if (obj["refmod"].is_array()) {
        for (const auto& entry : obj["refmod"])
          if (entry.is_string()) rms.push_back(entry.get<std::string>());
      }
      sh.refmods = std::move(rms);
    }
    if (obj.contains("ref")) {
      sh.has_refs = true;
      if (obj["ref"].is_string()) sh.refs.add(obj["ref"].get<std::string>());
      else if (obj["ref"].is_array())
        for (const auto& entry : obj["ref"])
          if (entry.is_string()) sh.refs.add(entry.get<std::string>());
    }
    shots.push_back(std::move(sh));
  }
  return shots;
}

struct Engine {
  h3_engine* handle = nullptr;
  explicit Engine(const std::vector<std::string>& options, h3_progress_fn fn = nullptr, void* ctx = nullptr) {
    std::vector<const char*> pairs;
    pairs.reserve(options.size());
    for (const std::string& o : options) pairs.push_back(o.c_str());
    handle = h3_open_ex(pairs.data(), int(pairs.size()), fn, ctx);
    if (!handle) throw std::runtime_error(h3_error(nullptr));
  }
  ~Engine() { h3_close(handle); }
  Engine(const Engine&) = delete;
  void set(const std::vector<std::string>& options) const {
    std::vector<const char*> pairs;
    pairs.reserve(options.size());
    for (const std::string& o : options) pairs.push_back(o.c_str());
    if (h3_set(handle, pairs.data(), int(pairs.size()))) throw std::runtime_error(h3_error(handle));
  }
  h3_outputs render(const h3_inputs& inputs) const {
    h3_outputs outputs{};
    if (h3_render(handle, &inputs, &outputs)) throw std::runtime_error(h3_error(handle));
    return outputs;
  }
};

struct HudDetachGuard {
  h3_engine* handle = nullptr;
  std::unique_ptr<PreviewHud>& hud;
  ~HudDetachGuard() { finish(); }
  void finish() {
    if (!hud) return;
    if (handle) h3_set_progress(handle, nullptr, nullptr);
    hud->finish();
    hud.reset();
  }
};

struct HudRelay {
  PreviewHud* hud = nullptr;
  const output_name::Spec* spec = nullptr;
  output_name::Fields fields;

  static void callback(void* ctx, const h3_progress_event* ev) {
    if (!ctx || !ev) return;
    auto* r = static_cast<HudRelay*>(ctx);
    if (ev->stage == H3_STAGE_ENCODE_START && r->spec && ev->width > 0 && ev->height > 0) {
      try {
        r->fields.width = ev->width;
        r->fields.height = ev->height;
        r->fields.frames = ev->frames;
        r->hud->set_output_name(output_name::preview(*r->spec, r->fields).filename().string());
      } catch (...) {}
    }
    PreviewHud::callback(r->hud, ev);
  }
};

struct RelayDetach {
  h3_engine* handle = nullptr;
  ~RelayDetach() { if (handle) h3_set_progress(handle, nullptr, nullptr); }
};

h3_outputs render_with_hud(const Engine& engine, const h3_inputs& inputs, const std::string& name,
                           HudDetachGuard& open_guard, bool& had_preview,
                           const output_name::Spec* out_spec = nullptr,
                           const output_name::Fields* preview_fields = nullptr) {
  if (open_guard.hud) {
    had_preview = true;
    open_guard.hud->set_output_name(name);
    HudRelay relay{open_guard.hud.get(), out_spec, preview_fields ? *preview_fields : output_name::Fields{}};
    if (out_spec && preview_fields) h3_set_progress(engine.handle, HudRelay::callback, &relay);
    const RelayDetach detach_relay{out_spec && preview_fields ? engine.handle : nullptr};
    const h3_outputs out = engine.render(inputs);
    open_guard.finish();
    return out;
  }
  std::unique_ptr<PreviewHud> clip_hud;
  HudRelay relay{nullptr, out_spec, preview_fields ? *preview_fields : output_name::Fields{}};
  if (is_preview_enabled(h3_preview_mode(engine.handle), 2)) {
    clip_hud = std::make_unique<PreviewHud>(name);
    relay.hud = clip_hud.get();
    if (out_spec && preview_fields) h3_set_progress(engine.handle, HudRelay::callback, &relay);
    else h3_set_progress(engine.handle, PreviewHud::callback, clip_hud.get());
  }
  HudDetachGuard clip_guard{engine.handle, clip_hud};
  had_preview = clip_hud != nullptr;
  return engine.render(inputs);
}

void run_request(const RenderCli& cli) {
  const Safetensors request(cli.request);
  const auto scalar = [&](const char* name) { return *reinterpret_cast<const std::int32_t*>(request.at(name).data); };
  std::unique_ptr<PreviewHud> open_hud;
  if (is_preview_enabled(requested_preview_mode(cli.options), 2))
    open_hud = std::make_unique<PreviewHud>(cli.output.filename().string());
  const Engine engine(cli.options, open_hud ? PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  h3_inputs inputs{};
  inputs.request = cli.request.c_str();
  bool had_preview = false;
  const h3_outputs out = render_with_hud(engine, inputs, cli.output.filename().string(), detach, had_preview);
  h3_output_spec spec{};
  h3_get_output_spec(engine.handle, &spec);
  const std::vector<std::int64_t> shape = {
      spec.latent_c > 0 ? spec.latent_c : 24,
      spec.latent_t > 0 ? spec.latent_t : scalar("video_t"),
      spec.latent_h > 0 ? spec.latent_h : scalar("video_h"),
      spec.latent_w > 0 ? spec.latent_w : scalar("video_w"),
  };
  const TensorView latent{Dtype::f32, shape, reinterpret_cast<const std::byte*>(out.latent), out.latent_floats * sizeof(float)};
  write_safetensors(cli.output, std::vector<std::pair<std::string, TensorView>>{{"video", latent}});
}

std::string refmod_stem(std::string_view spec) {
  const std::size_t sep = spec.find_last_of("/\\");
  const std::size_t base_start = (sep == std::string_view::npos) ? 0 : sep + 1;
  const std::size_t colon = spec.find(':', base_start);
  return fs::path(spec.substr(0, colon)).stem().string();
}

void run_clips(const RenderCli& cli) {
  if (!cli.has_prompt || cli.prompt.empty()) usage("--prompt is missing");
  check_refs_exist(cli.refs);
  for (const fs::path& g : cli.batch_guides) if (!fs::exists(g)) throw std::runtime_error("no such guide " + g.string());
  if (!cli.first_frame.empty() && !fs::exists(cli.first_frame)) throw std::runtime_error("no such first frame " + cli.first_frame.string());
  if (!cli.last_frame.empty() && !fs::exists(cli.last_frame)) throw std::runtime_error("no such last frame " + cli.last_frame.string());
  if ((!cli.first_frame.empty() || !cli.last_frame.empty()) && !cli.batch_guides.empty())
    throw std::runtime_error("--first-frame/--last-frame cannot be combined with batch --guides");
  if (!cli.canvas.empty() && !fs::exists(cli.canvas)) throw std::runtime_error("no such canvas " + cli.canvas.string());
  check_audio_ref_mode(cli.refs.audios.size(), cli.options);
  const bool is_batch = !cli.batch_guides.empty();
  const std::size_t run_count = is_batch ? cli.batch_guides.size() : 1;
  const std::string eff_name = cli.has_name ? cli.name : output_name::default_template();
  const output_name::Spec out_spec{cli.output, eff_name, {}, is_batch, output_name::overwrite_enabled()};
  const bool is_explicit_image = output_name::has_explicit_image_ext(cli.output, eff_name, is_batch);
  const int eff_frames = (cli.frames == 0 && is_explicit_image) ? 1 : cli.frames;
  if (eff_frames == 1 && (!cli.refs.guides.empty() || !cli.batch_guides.empty()))
    throw std::runtime_error("guide video requires video generation (--frames >= 5)");
  const std::string ref_stem = !cli.refs.sheets.empty()
                                   ? cli.refs.sheets[0].path.stem().string()
                                   : (!cli.refmods.empty()
                                          ? refmod_stem(cli.refmods[0])
                                          : (!cli.canvas.empty()
                                                 ? cli.canvas.stem().string()
                                                 : (!cli.first_frame.empty()
                                                        ? cli.first_frame.stem().string()
                                                        : (!cli.last_frame.empty() ? cli.last_frame.stem().string() : std::string{}))));

  auto make_fields = [&](std::size_t idx, const engine::RenderMeta& meta, int w, int h, int frames) {
    output_name::Fields f;
    f.prompt = cli.prompt;
    if (is_batch && idx < cli.batch_guides.size()) f.guide = cli.batch_guides[idx].stem().string();
    else if (!is_batch && !cli.refs.guides.empty()) f.guide = cli.refs.guides[0].path.stem().string();
    f.ref = ref_stem;
    f.model = meta.model;
    f.quant = meta.quant;
    f.seed = cli.seed;
    f.width = w;
    f.height = h;
    f.frames = frames;
    return f;
  };

  const int max_clip_frames = cli.frames <= 0 ? 0 : cli.frames + 32;

  auto init_fut = std::async(std::launch::async, [&] {
    LoadedRefs m = load_refs(cli.refs, max_clip_frames);
    if (is_batch) m.clips.push_back(engine::read_clip(cli.batch_guides[0], max_clip_frames));
    return m;
  });

  std::unique_ptr<PreviewHud> open_hud;
  if (is_preview_enabled(requested_preview_mode(cli.options), 2)) {
    const fs::path init_preview = output_name::preview(out_spec, make_fields(0, {}, cli.width, cli.height, eff_frames));
    open_hud = std::make_unique<PreviewHud>(init_preview.filename().string());
  }
  std::vector<std::string> engine_options = cli.options;
  if (run_count == 1) engine_options.push_back("one-shot=on");
  const Engine engine(engine_options, open_hud ? PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  const engine::RenderMeta meta = engine::render_meta(engine.handle);

  LoadedRefs init = init_fut.get();

  std::future<void> pending_write;
  std::future<engine::Clip> next_clip_fut;
  auto flush_write = [&] { if (pending_write.valid()) pending_write.get(); };
  try {
    for (std::size_t i = 0; i < run_count; ++i) {
      const auto start = std::chrono::steady_clock::now();
      std::vector<engine::Clip> run_clips;
      if (i == 0) run_clips = std::move(init.clips);
      else run_clips.push_back(next_clip_fut.get());
      if (is_batch && i + 1 < cli.batch_guides.size()) {
        const fs::path next_guide = cli.batch_guides[i + 1];
        next_clip_fut = std::async(std::launch::async, [next_guide, max_clip_frames] {
          return engine::read_clip(next_guide, max_clip_frames);
        });
      }
      const std::vector<h3_video> guide_views =
          is_batch ? make_guide_views(run_clips) : make_guide_views(run_clips, cli.refs.guides);
      const output_name::Fields pre_fields = make_fields(i, meta, cli.width, cli.height, eff_frames);
      const std::string hud_name = output_name::preview(out_spec, pre_fields).filename().string();
      const h3_inputs inputs = build_inputs(guide_views, init.sheet_views, init.audio_views, cli.prompt,
                                            cli.width, cli.height, eff_frames, cli.seed, cli.prompt_neg, cli.cfg);
      bool had_preview = false;
      const h3_outputs out = render_with_hud(engine, inputs, hud_name, detach, had_preview, &out_spec, &pre_fields);
      h3_output_spec spec{};
      h3_get_output_spec(engine.handle, &spec);
      const double fps = spec.fps > 0.f ? double(spec.fps) : 24.0;
      flush_write();
      const output_name::Fields post_fields = make_fields(i, meta, out.width, out.height, out.frame_count);
      auto reserved = std::make_shared<output_name::ReservedPath>(output_name::reserve(out_spec, post_fields));
      const fs::path dst = reserved->path();
      if (i + 1 < run_count) {
        auto owned = std::make_shared<OwnedOutput>(copy_output(out));
        const engine::VideoEncodeOptions encode = cli.video_encode;
        pending_write = std::async(std::launch::async, [owned, reserved, encode, fps] {
          write_output_media(owned->view(), reserved->path(), encode, fps);
          reserved->commit();
        });
      } else {
        write_output_media(out, dst, cli.video_encode, fps);
        reserved->commit();
      }
      if (!had_preview) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const std::string guide_str = is_batch ? cli.batch_guides[i].string()
                                               : (!cli.refs.guides.empty() ? cli.refs.guides[0].path.string() : "none");
        log("clip", "i=" + std::to_string(i + 1) + "/" + std::to_string(run_count) + " guide=" + guide_str +
                        " out=" + dst.string() + " hit=" + std::to_string(out.is_cache_hit) +
                        " encode_ms=" + std::to_string(out.encode_ms) + " sample_ms=" + std::to_string(out.sample_ms) +
                        " decode_ms=" + std::to_string(out.decode_ms) + " s=" + std::to_string(seconds));
      } else {
        log("saved", dst.string());
      }
    }
    flush_write();
  } catch (...) {
    if (next_clip_fut.valid()) { try { next_clip_fut.wait(); } catch (...) {} }
    if (pending_write.valid()) { try { pending_write.wait(); } catch (...) {} }
    throw;
  }
}

void run_shots(const RenderCli& cli) {
  if (!cli.batch_guides.empty()) throw std::runtime_error("--shots cannot be combined with --guides");
  if (cli.has_prompt) throw std::runtime_error("--shots cannot be combined with --prompt");
  check_refs_exist(cli.refs);
  if (!cli.first_frame.empty() && !fs::exists(cli.first_frame))
    throw std::runtime_error("no such first frame " + cli.first_frame.string());
  if (!cli.last_frame.empty() && !fs::exists(cli.last_frame))
    throw std::runtime_error("no such last frame " + cli.last_frame.string());
  if (!cli.canvas.empty() && !fs::exists(cli.canvas))
    throw std::runtime_error("no such canvas " + cli.canvas.string());
  const std::vector<ShotSpec> shots = load_shots_json(cli.shots);
  const bool facefix = is_facefix_requested(cli.options);
  for (std::size_t i = 0; i < shots.size(); ++i) {
    const ShotSpec& sh = shots[i];
    const std::string tag = "--shots: shot " + std::to_string(i + 1) + ": ";
    const RefBundle& eff_refs = sh.has_refs ? sh.refs : cli.refs;
    check_refs_exist(eff_refs, tag);
    check_audio_ref_mode(eff_refs.audios.size(), cli.options);
    bool has_ff = false;
    if (sh.first_frame) {
      const std::string low = ascii_lower(*sh.first_frame);
      if (low == "prev" || low == "chain") {
        has_ff = (i > 0);
      } else if (!is_off_token(low)) {
        if (!fs::exists(*sh.first_frame)) throw std::runtime_error(tag + "no such first frame " + *sh.first_frame);
        has_ff = true;
      }
    } else if (i == 0 && !cli.first_frame.empty()) {
      has_ff = true;
    } else if (i > 0 && sh.chain.value_or(true)) {
      has_ff = true;
    }
    bool has_lf = false;
    if (sh.last_frame) {
      if (!is_off_token(*sh.last_frame)) {
        if (!fs::exists(*sh.last_frame)) throw std::runtime_error(tag + "no such last frame " + *sh.last_frame);
        has_lf = true;
      }
    } else if (i + 1 == shots.size() && !cli.last_frame.empty()) {
      has_lf = true;
    }
    if (facefix && (has_ff || has_lf))
      throw std::runtime_error(tag + "--facefix cannot be combined with --first-frame, --last-frame, or shot chaining");
  }
  const std::string eff_name = cli.has_name ? cli.name : output_name::default_template();
  const output_name::Spec out_spec{cli.output, eff_name, {}, false, output_name::overwrite_enabled()};

  std::unique_ptr<PreviewHud> open_hud;
  if (is_preview_enabled(requested_preview_mode(cli.options), 2))
    open_hud = std::make_unique<PreviewHud>("storyboard");
  const Engine engine(cli.options, open_hud ? PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  const engine::RenderMeta meta = engine::render_meta(engine.handle);
  h3_output_spec init_spec{};
  h3_get_output_spec(engine.handle, &init_spec);
  const double shot_fps = init_spec.fps > 0.f ? double(init_spec.fps) : 24.0;

  const fs::path tmp_dir =
      fs::temp_directory_path() / ("tela-shots-" + std::to_string(os::process_id()) + "-" + std::to_string(random_seed()));
  fs::create_directories(tmp_dir);
  struct DirCleanup {
    fs::path dir;
    ~DirCleanup() { std::error_code ec; fs::remove_all(dir, ec); }
  } cleanup{tmp_dir};

  std::vector<fs::path> shot_mp4s;
  shot_mp4s.reserve(shots.size());
  fs::path prev_last_frame;
  int final_w = cli.width, final_h = cli.height, total_frames = 0;

  for (std::size_t i = 0; i < shots.size(); ++i) {
    const ShotSpec& sh = shots[i];
    std::vector<std::string> delta;
    std::string ff = "off";
    if (sh.first_frame) {
      const std::string low = ascii_lower(*sh.first_frame);
      if (low == "prev" || low == "chain") ff = prev_last_frame.empty() ? "off" : prev_last_frame.string();
      else if (!is_off_token(low)) ff = *sh.first_frame;
    } else if (i == 0 && !cli.first_frame.empty()) {
      ff = cli.first_frame.string();
    } else if (i > 0 && !prev_last_frame.empty() && sh.chain.value_or(true)) {
      ff = prev_last_frame.string();
    }
    delta.push_back("first-frame=" + ff);
    const std::string lf = sh.last_frame ? (is_off_token(*sh.last_frame) ? "off" : *sh.last_frame)
                                         : (i + 1 == shots.size() && !cli.last_frame.empty() ? cli.last_frame.string() : "off");
    delta.push_back("last-frame=" + lf);
    const std::vector<std::string>& rms = sh.refmods ? *sh.refmods : cli.refmods;
    if (rms.empty()) delta.push_back("refmod=none");
    else for (const std::string& r : rms) delta.push_back("refmod=" + r);
    engine.set(delta);

    const int eff_frames = sh.frames > 0 ? sh.frames
                                         : (sh.seconds ? std::max(1, int(std::nearbyint(*sh.seconds * shot_fps))) : cli.frames);
    const RefBundle& eff_refs = sh.has_refs ? sh.refs : cli.refs;
    const LoadedRefs media = load_refs(eff_refs, eff_frames <= 0 ? 0 : eff_frames + 32);
    const std::uint64_t seed = sh.seed.value_or(cli.seed + i);
    const float cfg = sh.cfg.value_or(cli.cfg);
    const std::string& pneg = sh.prompt_neg.empty() ? cli.prompt_neg : sh.prompt_neg;
    const h3_inputs inputs = build_inputs(media.guide_views, media.sheet_views, media.audio_views, sh.prompt,
                                          final_w, final_h, eff_frames, seed, pneg, cfg);
    bool had_preview = false;
    const std::string label = "shot_" + std::to_string(i + 1) + "_" + std::to_string(shots.size());
    const h3_outputs out = render_with_hud(engine, inputs, label, detach, had_preview);
    final_w = out.width, final_h = out.height, total_frames += out.frame_count;

    const fs::path shot_mp4 = tmp_dir / (label + ".mp4");
    h3_output_spec out_spec_v{};
    h3_get_output_spec(engine.handle, &out_spec_v);
    engine::write_clip(out, shot_mp4, cli.video_encode, out_spec_v.fps > 0.f ? double(out_spec_v.fps) : shot_fps);
    shot_mp4s.push_back(shot_mp4);

    if (out.frames && out.frame_count > 0) {
      prev_last_frame = tmp_dir / (label + "_last.png");
      h3_outputs last_view = out;
      last_view.frames = out.frames + std::size_t(out.frame_count - 1) * out.width * out.height * 3;
      last_view.frame_count = 1;
      engine::write_image(last_view, prev_last_frame);
    }
    log("shot", std::string("i=") + std::to_string(i + 1) + "/" + std::to_string(shots.size()) +
                    " frames=" + std::to_string(out.frame_count) + " encode_ms=" + std::to_string(out.encode_ms) +
                    " sample_ms=" + std::to_string(out.sample_ms) + " decode_ms=" + std::to_string(out.decode_ms));
  }

  output_name::Fields fields;
  fields.prompt = shots[0].prompt, fields.model = meta.model, fields.quant = meta.quant;
  fields.seed = cli.seed, fields.width = final_w, fields.height = final_h, fields.frames = total_frames;
  auto reserved = output_name::reserve(out_spec, fields);
  engine::concat_clips(shot_mp4s, reserved.path(), cli.video_encode);
  reserved.commit();
  log("saved", reserved.path().string());
}

}

namespace render {

int run(const std::vector<std::string>& args) {
  const RenderCli cli = parse_args(args);
  if (!cli.request.empty()) run_request(cli);
  else if (!cli.shots.empty()) run_shots(cli);
  else run_clips(cli);
  return 0;
}

}

}
