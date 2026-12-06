#include "core/log.h"
#include "core/safetensors.h"
#include "doctor.h"
#include "engine/media.h"
#include "engine/options.h"
#include "h3/engine.h"
#include "output_name.h"
#include "preview.h"
#include "serve.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;

namespace {

struct Cli {
  std::vector<cli::GuideRef> guides;
  std::vector<fs::path> batch_guides;
  std::vector<cli::SheetRef> sheets;
  std::vector<std::string> refmods;
  fs::path first_frame, last_frame, canvas, audio, output;
  std::string prompt, prompt_neg, request, name, shots;
  bool has_prompt = false, has_name = false;
  float cfg = 0.0f;
  std::uint64_t seed = 0;
  int width = 0, height = 0, frames = 0;
  engine::VideoEncodeOptions video_encode{};
  std::vector<std::string> options;
};

struct RefModCli {
  std::vector<engine::RefModSource> sources;
  std::string output;
  engine::RefModBuildConfig config;
  std::vector<std::string> options;
};

struct ShotSpec {
  std::string prompt;
  std::string prompt_neg;
  int frames = 0;
  std::optional<std::uint64_t> seed;
  std::optional<float> cfg;
  std::optional<std::vector<std::string>> refmods;
  std::vector<cli::SheetRef> sheets;
  std::vector<cli::GuideRef> guides;
  fs::path audio;
  std::optional<std::string> first_frame;
  std::optional<std::string> last_frame;
  std::optional<bool> chain;
};

struct QuantizeCli {
  fs::path input, output;
  std::vector<std::string> options;
};

std::string usage_text() {
  return
      "usage: tela render [--ref <path>[:<size>] ...] [--refmod <name|path>[:strength[:copies]] ...] [--shots <@storyboard.json>]\n"
      "                   [--first-frame <path>] [--last-frame <path>] --prompt <text|@file> [--prompt-neg <text|@file>]\n"
      "                   [--size <0.92mp|WxH> | --width <w> --height <h>] [--frames <n>] [--seed <n|-1>]\n"
      "                   [--sampler <lcm|euler|piflow>] [--steps <n>] [--knots <csv>] [--cfg <float>] [--shift <vid/aud>]\n"
      "                   [--audio forced|generate|none|<path>] [--lora none|file[:s[:fold|branch|ref]]]\n"
      "                   [--quant <part>=<type> ...] [--dwd-adapter <path>] [--image-vae auto|off|<path>]\n"
      "                   [--preset <name|path>] [--remake [on|off]] [--pins <\"\"|f0,f1,...>] [--keyframe-until <0..1>]\n"
      "                   [--canvas <path>] [--mask <path>[:invert|:grow=<px>|:feather=<px>]] [--denoise <0..1>] [--diff-diffusion auto|on|off] [--facefix]\n"
      "                   [--cuda-graph off|on|auto] [--capture-hessians <dir>] [--crf <0..51>] [--pix-fmt yuv420p|yuv444p]\n"
      "                   [-o out.mp4|out.png|folder/] [--name <template>]\n"
      "       tela render --request request.safetensors -o latent.safetensors [--quant <part>=<type> ...] [--key value ...]\n"
      "       tela refmod --ref <path>[:<size>] ... -o <name|path> [--name <label>] [--mask <path>] [--concept <type>] [--description <text>] [--retention <0..1|preset>] [--dtype f32|f16|bf16] [--models <dir>] [--device <n>]\n"
      "       tela serve [--models <dir>] [--checkpoint <file> | --preset <file>] [--port 8765 | --listen 127.0.0.1:8765] [--crf <0..51>] [--pix-fmt yuv420p|yuv444p] [--key value ...]\n"
      "       tela doctor [--json] [--device <n>] [--models <dir>]\n"
      "       tela quantize --in <checkpoint> -o <out.safetensors> [--format int4|nvfp4] [--act-scales <file>] [--hessians <dir>] [--hadamard none|16] [--lora ...] [--models <dir>] [--device <n>]\n"
      "       tela --version\n"
      "quant: repeatable --quant <part>=<type>:\n"
      "       dit=bf16|int8|w4a4|w4a8|nvfp4|nvfp4a8  (default: int8; w4a8 for INT4 ckpts; nvfp4 for NVFP4 ckpts)\n"
      "       attn=fp4|fp8|int8  attn-dense=f16|fp4|fp8|int8  attn-sparse=fp4|fp8|int8\n"
      "       vae-video-enc=int8|fp16  vae-video-dec=int8|int8:bf16|int4  text=auto|int8|int4|w4a8|nvfp4|nvfp4a8  (default: auto)\n"
      "ref:   --ref-tokens full|codec[:drop]|pcrg[:drop[:sigma]] [--ref-mask <path|off>] [--ref-vlm-drop on|off] [--ref-cache off|auto|dna|dna:<steps>]\n"
      "       --refmod <name|path>[:strength[:copies]] (bare names search model roots; writes go to $TELA_MODELS/refmods/)\n"
      "vram:  --vram-budget <auto|6gb|8gb|12gb|16gb|24gb|<MiB>mb|<GiB>gb> [--gpu-limit <10..100[%]|off|auto>] [--qkv-chunk <auto|off|N>] [--preload-codecs on|off]\n"
      "       [--window-frames <0|n>] [--window-overlap <0|n>] [--window-rope local|global] [--window-blend auto|average|pin[:carry]|warmup[:steps[:carry]]]\n"
      "output: omit -o (or pass a folder) to auto-name inside $TELA_OUTPUT_DIR (default: ~/tela-output/) using --name / $TELA_OUTPUT_NAME; never overwrites unless TELA_OVERWRITE=1\n"
      "hud:   --preview <auto|on|off> (default auto: live monochrome Sfumato preview HUD on TTY stderr)\n"
      "env:   TELA_MODELS (primary/write root, default ~/.tela/models), COMFYUI_MODELS (read-only fallback, default ~/ComfyUI/models, set off to disable), TELA_CACHE (default ~/.cache/h3), TELA_OUTPUT_DIR (default ~/tela-output), TELA_OUTPUT_NAME, TELA_OVERWRITE, TELA_CRF (default 16), TELA_VRAM_BUDGET, TELA_GPU_LIMIT, TELA_PRELOAD_CODECS, TELA_PREVIEW_PROTO";
}

[[noreturn]] void usage(const std::string& problem) { throw std::runtime_error(problem + "\n" + usage_text()); }

template <class T>
T parse_flag_int(std::string_view flag, std::string_view value) {
  T out = 0;
  if (!cli::read_integer(value, out)) usage("--" + std::string(flag) + " must be a valid integer, got '" + std::string(value) + "'");
  return out;
}

float parse_flag_float(std::string_view flag, std::string_view value) {
  float out = 0.f;
  const auto [stop, ec] = std::from_chars(value.data(), value.data() + value.size(), out);
  if (ec != std::errc{} || stop != value.data() + value.size() || !std::isfinite(out))
    usage("--" + std::string(flag) + " must be a finite number, got '" + std::string(value) + "'");
  return out;
}

struct FlagCursor {
  const std::vector<std::string>& args;
  std::size_t i = 0;
  bool short_o = true;

  bool done() const { return i >= args.size(); }
  bool peek() const { return i < args.size() && !args[i].starts_with("--") && (!short_o || args[i] != "-o"); }
  std::pair<std::string, std::optional<std::string>> next() {
    std::string raw = args[i++];
    if (short_o && raw == "-o") return {"output", std::nullopt};
    if (!raw.starts_with("--") || raw.size() == 2) usage("unexpected " + raw);
    raw.erase(0, 2);
    if (const std::size_t eq = raw.find('='); eq != std::string::npos) return {raw.substr(0, eq), raw.substr(eq + 1)};
    return {std::move(raw), std::nullopt};
  }
  std::string need(std::string_view k, const std::optional<std::string>& eq) {
    if (eq) return *eq;
    if (!peek()) usage("missing value for --" + std::string(k));
    return args[i++];
  }
  std::string opt(const std::optional<std::string>& eq) { return eq ? *eq : (peek() ? args[i++] : std::string("on")); }
};

int requested_preview_mode(const std::vector<std::string>& options) {
  int mode = H3_PREVIEW_AUTO;
  for (const std::string& o : options) {
    if (!o.starts_with("preview=")) continue;
    const std::string v = cli::ascii_lower(o.substr(8));
    mode = v == "auto" ? H3_PREVIEW_AUTO : (v == "off" || v == "0" || v == "false") ? H3_PREVIEW_OFF : H3_PREVIEW_ON;
  }
  return mode;
}

void push_engine_opt(std::vector<std::string>& opts, std::string key, const std::string& value) {
  std::replace(key.begin(), key.end(), '_', '-');
  opts.push_back(key + "=" + value);
}

bool parse_video_encode_flag(std::string_view key, const std::optional<std::string>& eq, FlagCursor& cur,
                             engine::VideoEncodeOptions& opt, bool& has_crf) {
  if (key == "crf") { opt.crf = parse_flag_int<int>(key, cur.need(key, eq)); has_crf = true; return true; }
  if (key == "pix-fmt") { opt.pix_fmt = cli::ascii_lower(cur.need(key, eq)); return true; }
  return false;
}

void resolve_video_encode(engine::VideoEncodeOptions& opt, bool has_crf) {
  try {
    if (!has_crf) opt.crf = engine::default_video_crf();
    engine::validate_video_encode(opt);
  } catch (const std::exception& e) { usage(e.what()); }
}

Cli parse_render(const std::vector<std::string>& args) {
  Cli cli;
  bool has_crf = false;
  std::vector<fs::path> list;
  for (FlagCursor cur{args, 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "ref") {
      const cli::ParsedRef ref = cli::parse_ref_spec(cur.need(key, eq));
      if (ref.kind == cli::RefKind::image) cli.sheets.push_back({ref.path, ref.mp});
      else if (ref.kind == cli::RefKind::video) cli.guides.push_back({ref.path, ref.mp});
      else cli.audio = ref.path;
    } else if (key == "refmod") {
      const std::string val = cur.need(key, eq);
      const std::string low = cli::ascii_lower(val);
      if (low == "none" || low == "off") cli.refmods.clear();
      else cli.refmods.push_back(val);
      cli.options.push_back("refmod=" + val);
    } else if (key == "shots") {
      cli.shots = cur.need(key, eq);
    } else if (key == "prompt") { cli.prompt = cli::resolve_prompt_text(cur.need(key, eq)); cli.has_prompt = true; }
    else if (key == "prompt-neg") cli.prompt_neg = cli::resolve_prompt_text(cur.need(key, eq));
    else if (key == "cfg") {
      cli.cfg = parse_flag_float(key, cur.need(key, eq));
      if (cli.cfg < 0.f) usage("--cfg must be 0 or more");
    } else if (key == "size") {
      try { cli::apply_size_spec(cur.need(key, eq), cli.width, cli.height, cli.options); }
      catch (const std::exception& e) { usage(e.what()); }
    } else if (key == "first-frame") {
      const std::string val = cur.need(key, eq);
      cli.first_frame = (val == "off" || val == "none") ? fs::path{} : fs::path(val);
      cli.options.push_back("first-frame=" + val);
    } else if (key == "last-frame") {
      const std::string val = cur.need(key, eq);
      cli.last_frame = (val == "off" || val == "none") ? fs::path{} : fs::path(val);
      cli.options.push_back("last-frame=" + val);
    } else if (key == "guide") cli.guides.push_back({cur.need(key, eq), 0.0});
    else if (key == "guides") list.push_back(cur.need(key, eq));
    else if (key == "sheet") cli.sheets.push_back({cur.need(key, eq), 0});
    else if (key == "audio") {
      const std::string val = cur.need(key, eq);
      if (cli::is_audio_mode_word(val)) cli.options.push_back("audio=" + cli::ascii_lower(val));
      else cli.audio = val;
    } else if (key == "output") cli.output = cur.need(key, eq);
    else if (key == "name") { cli.name = cur.need(key, eq); cli.has_name = true; }
    else if (key == "request") cli.request = cur.need(key, eq);
    else if (key == "seed") {
      const std::string val = cur.need(key, eq);
      cli.seed = (val == "-1" || val == "random") ? cli::random_seed() : parse_flag_int<std::uint64_t>(key, val);
    } else if (key == "width" || key == "height") {
      const int v = parse_flag_int<int>(key, cur.need(key, eq));
      if (v <= 0 || v % 32 != 0) usage("--" + key + " must be a positive multiple of 32");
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
  if (!cli.batch_guides.empty() && !cli.guides.empty())
    usage("--guides <list.txt> (batch mode) cannot be combined with --ref <video> or --guide");
  if (cli.output.empty() && !cli.request.empty()) usage("-o is missing");
  if (cli.has_name) {
    if (cli.name.empty()) usage("--name must not be empty");
    cli::output_name::validate_template(cli.name);
  }
  if (cli.request.empty()) {
    const std::string eff_name = cli.has_name ? cli.name : cli::output_name::default_template();
    cli::output_name::validate_output_spec(cli.output, eff_name);
    resolve_video_encode(cli.video_encode, has_crf);
  }
  return cli;
}

cli::ServeConfig parse_serve(const std::vector<std::string>& args) {
  cli::ServeConfig cfg;
  bool has_crf = false;
  for (FlagCursor cur{args, 0, false}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "port") {
      cfg.port = parse_flag_int<int>(key, cur.need(key, eq));
      if (cfg.port <= 0 || cfg.port > 65535) usage("--port must be in 1..65535");
    } else if (key == "listen") std::tie(cfg.host, cfg.port) = cli::parse_listen_addr(cur.need(key, eq));
    else if (key == "device") {
      const std::string val = cur.need(key, eq);
      cfg.device = parse_flag_int<int>(key, val);
      cfg.engine_options.push_back("device=" + val);
    } else if (!parse_video_encode_flag(key, eq, cur, cfg.video_encode, has_crf))
      push_engine_opt(cfg.engine_options, key, cur.opt(eq));
  }
  resolve_video_encode(cfg.video_encode, has_crf);
  return cfg;
}

QuantizeCli parse_quantize(const std::vector<std::string>& args) {
  QuantizeCli q;
  for (FlagCursor cur{args, 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "in" || key == "checkpoint") { q.input = cur.need(key, eq); q.options.push_back("checkpoint=" + q.input.string()); }
    else if (key == "output") q.output = cur.need(key, eq);
    else if (key == "format") q.options.push_back("format=" + cur.need(key, eq));
    else push_engine_opt(q.options, key, cur.opt(eq));
  }
  if (q.input.empty()) usage("quantize: --in <checkpoint> is missing");
  if (q.output.empty()) usage("quantize: -o <out.safetensors> is missing");
  return q;
}

RefModCli parse_refmod_cli(const std::vector<std::string>& args) {
  RefModCli rm;
  for (FlagCursor cur{args, 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "ref") {
      const cli::ParsedRef ref = cli::parse_ref_spec(cur.need(key, eq));
      const refmod::Kind kind = ref.kind == cli::RefKind::image
                                    ? refmod::Kind::image
                                    : (ref.kind == cli::RefKind::video ? refmod::Kind::video : refmod::Kind::audio);
      rm.sources.push_back({kind, ref.path, ref.mp});
    } else if (key == "output") rm.output = cur.need(key, eq);
    else if (key == "name") rm.config.name = cur.need(key, eq);
    else if (key == "concept" || key == "concept-type") rm.config.concept_type = cur.need(key, eq);
    else if (key == "description") rm.config.description = cur.need(key, eq);
    else if (key == "mask") rm.config.mask = cur.need(key, eq);
    else if (key == "retention") {
      const std::string val = cur.need(key, eq);
      if (const auto preset = refmod::parse_retention_preset(val)) rm.config.retention = *preset;
      else {
        rm.config.retention = parse_flag_float(key, val);
        if (!(rm.config.retention >= 0.f && rm.config.retention <= 1.f)) usage("--retention must be in [0, 1]");
      }
    } else if (key == "max-seconds") {
      rm.config.max_seconds = parse_flag_float(key, cur.need(key, eq));
      if (!(rm.config.max_seconds > 0.0)) usage("--max-seconds must be positive");
    } else if (key == "frames") {
      rm.config.max_frames = parse_flag_int<int>(key, cur.need(key, eq));
      if (rm.config.max_frames < 0) usage("--frames must be 0 or more");
    } else if (key == "dtype") {
      const std::string low = cli::ascii_lower(cur.need(key, eq));
      if (low == "f32" || low == "fp32") rm.config.dtype = Dtype::f32;
      else if (low == "f16" || low == "fp16") rm.config.dtype = Dtype::f16;
      else if (low == "bf16") rm.config.dtype = Dtype::bf16;
      else usage("--dtype must be one of f32 f16 bf16");
    } else if (key == "size") {
      int dummy_w = 0, dummy_h = 0;
      try { cli::apply_size_spec(cur.need(key, eq), dummy_w, dummy_h, rm.options); }
      catch (const std::exception& e) { usage(e.what()); }
      if (dummy_w > 0 && dummy_h > 0)
        rm.options.push_back("megapixels=" + std::to_string(double(dummy_w) * dummy_h / (1024.0 * 1024.0)));
    } else {
      push_engine_opt(rm.options, key, cur.opt(eq));
    }
  }
  if (rm.sources.empty()) usage("refmod: at least one --ref <path> is required");
  if (rm.output.empty()) usage("refmod: -o <name|path> is missing");
  return rm;
}

int run_refmod(const RefModCli& rm) {
  std::vector<std::string_view> views;
  views.reserve(rm.options.size());
  for (const std::string& o : rm.options) views.emplace_back(o);
  const engine::RefModBuildSummary res = engine::build_refmod(views, rm.sources, rm.output, rm.config);
  std::printf("saved %s (v%d, %d item%s, %d tokens, %.1f ms)\n", res.output_path.string().c_str(),
              res.format_version, res.item_count, res.item_count == 1 ? "" : "s", res.total_tokens, res.elapsed_ms);
  return 0;
}

std::vector<ShotSpec> load_shots_json(const std::string& spec) {
  const std::string raw = cli::resolve_prompt_text(spec);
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
      sh.frames = std::max(5, engine::round_up_frames(int(std::nearbyint(sec * 24.0))));
    }
    if (obj.contains("seed")) {
      if (obj["seed"].is_number_integer()) {
        const std::int64_t v = obj["seed"].get<std::int64_t>();
        sh.seed = v < 0 ? cli::random_seed() : static_cast<std::uint64_t>(v);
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
        const std::string low = cli::ascii_lower(v);
        if (!v.empty() && low != "none" && low != "off") rms.push_back(v);
      } else if (obj["refmod"].is_array()) {
        for (const auto& entry : obj["refmod"])
          if (entry.is_string()) rms.push_back(entry.get<std::string>());
      }
      sh.refmods = std::move(rms);
    }
    if (obj.contains("ref")) {
      auto add_ref = [&](const std::string& rspec) {
        const cli::ParsedRef pr = cli::parse_ref_spec(rspec);
        if (pr.kind == cli::RefKind::image) sh.sheets.push_back({pr.path, pr.mp});
        else if (pr.kind == cli::RefKind::video) sh.guides.push_back({pr.path, pr.mp});
        else sh.audio = pr.path;
      };
      if (obj["ref"].is_string()) add_ref(obj["ref"].get<std::string>());
      else if (obj["ref"].is_array())
        for (const auto& entry : obj["ref"])
          if (entry.is_string()) add_ref(entry.get<std::string>());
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
  std::unique_ptr<cli::PreviewHud>& hud;
  ~HudDetachGuard() { finish(); }
  void finish() {
    if (!hud) return;
    if (handle) h3_set_progress(handle, nullptr, nullptr);
    hud->finish();
    hud.reset();
  }
};

struct HudRelay {
  cli::PreviewHud* hud = nullptr;
  const cli::output_name::Spec* spec = nullptr;
  cli::output_name::Fields fields;

  static void callback(void* ctx, const h3_progress_event* ev) {
    if (!ctx || !ev) return;
    auto* r = static_cast<HudRelay*>(ctx);
    if (ev->stage == H3_STAGE_ENCODE_START && r->spec && ev->width > 0 && ev->height > 0) {
      try {
        r->fields.width = ev->width;
        r->fields.height = ev->height;
        r->fields.frames = ev->frames;
        r->hud->set_output_name(cli::output_name::preview(*r->spec, r->fields).filename().string());
      } catch (...) {}
    }
    cli::PreviewHud::callback(r->hud, ev);
  }
};

struct RelayDetach {
  h3_engine* handle = nullptr;
  ~RelayDetach() { if (handle) h3_set_progress(handle, nullptr, nullptr); }
};

h3_outputs render_with_hud(const Engine& engine, const h3_inputs& inputs, const std::string& name,
                           HudDetachGuard& open_guard, bool& had_preview,
                           const cli::output_name::Spec* out_spec = nullptr,
                           const cli::output_name::Fields* preview_fields = nullptr) {
  if (open_guard.hud) {
    had_preview = true;
    open_guard.hud->set_output_name(name);
    HudRelay relay{open_guard.hud.get(), out_spec, preview_fields ? *preview_fields : cli::output_name::Fields{}};
    if (out_spec && preview_fields) h3_set_progress(engine.handle, HudRelay::callback, &relay);
    const RelayDetach detach_relay{out_spec && preview_fields ? engine.handle : nullptr};
    const h3_outputs out = engine.render(inputs);
    open_guard.finish();
    return out;
  }
  std::unique_ptr<cli::PreviewHud> clip_hud;
  HudRelay relay{nullptr, out_spec, preview_fields ? *preview_fields : cli::output_name::Fields{}};
  if (cli::is_preview_enabled(h3_preview_mode(engine.handle), 2)) {
    clip_hud = std::make_unique<cli::PreviewHud>(name);
    relay.hud = clip_hud.get();
    if (out_spec && preview_fields) h3_set_progress(engine.handle, HudRelay::callback, &relay);
    else h3_set_progress(engine.handle, cli::PreviewHud::callback, clip_hud.get());
  }
  HudDetachGuard clip_guard{engine.handle, clip_hud};
  had_preview = clip_hud != nullptr;
  return engine.render(inputs);
}

void render_request(const Cli& cli) {
  const Safetensors request(cli.request);
  const auto scalar = [&](const char* name) { return *reinterpret_cast<const std::int32_t*>(request.at(name).data); };
  std::unique_ptr<cli::PreviewHud> open_hud;
  if (cli::is_preview_enabled(requested_preview_mode(cli.options), 2))
    open_hud = std::make_unique<cli::PreviewHud>(cli.output.filename().string());
  const Engine engine(cli.options, open_hud ? cli::PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  h3_inputs inputs{};
  inputs.request = cli.request.c_str();
  bool had_preview = false;
  const h3_outputs out = render_with_hud(engine, inputs, cli.output.filename().string(), detach, had_preview);
  const std::vector<std::int64_t> shape = {24, scalar("video_t"), scalar("video_h"), scalar("video_w")};
  const TensorView latent{Dtype::f32, shape, reinterpret_cast<const std::byte*>(out.latent), out.latent_floats * sizeof(float)};
  write_safetensors(cli.output, std::vector<std::pair<std::string, TensorView>>{{"video", latent}});
}

void render_clips(const Cli& cli) {
  if (!cli.has_prompt || cli.prompt.empty()) usage("--prompt is missing");
  for (const cli::GuideRef& g : cli.guides) if (!fs::exists(g.path)) throw std::runtime_error("no such guide " + g.path.string());
  for (const fs::path& g : cli.batch_guides) if (!fs::exists(g)) throw std::runtime_error("no such guide " + g.string());
  for (const cli::SheetRef& s : cli.sheets) if (!fs::exists(s.path)) throw std::runtime_error("no such reference image " + s.path.string());
  if (!cli.first_frame.empty() && !fs::exists(cli.first_frame)) throw std::runtime_error("no such first frame " + cli.first_frame.string());
  if (!cli.last_frame.empty() && !fs::exists(cli.last_frame)) throw std::runtime_error("no such last frame " + cli.last_frame.string());
  if ((!cli.first_frame.empty() || !cli.last_frame.empty()) &&
      (!cli.sheets.empty() || !cli.guides.empty() || !cli.batch_guides.empty()))
    throw std::runtime_error("--first-frame/--last-frame cannot be combined with --ref images or video");
  if (!cli.canvas.empty() && !fs::exists(cli.canvas)) throw std::runtime_error("no such canvas " + cli.canvas.string());
  if (!cli.audio.empty() && !fs::exists(cli.audio)) throw std::runtime_error("no such audio " + cli.audio.string());
  const bool is_batch = !cli.batch_guides.empty();
  const std::size_t run_count = is_batch ? cli.batch_guides.size() : 1;
  const std::string eff_name = cli.has_name ? cli.name : cli::output_name::default_template();
  const cli::output_name::Spec out_spec{cli.output, eff_name, {}, is_batch, cli::output_name::overwrite_enabled()};
  const bool is_explicit_image = cli::output_name::has_explicit_image_ext(cli.output, eff_name, is_batch);
  const int eff_frames = (cli.frames == 0 && is_explicit_image) ? 1 : cli.frames;
  const std::string ref_stem = !cli.sheets.empty()
                                   ? cli.sheets[0].path.stem().string()
                                   : (!cli.refmods.empty()
                                          ? refmod::parse_spec(cli.refmods[0]).path.stem().string()
                                          : (!cli.canvas.empty()
                                                 ? cli.canvas.stem().string()
                                                 : (!cli.first_frame.empty()
                                                        ? cli.first_frame.stem().string()
                                                        : (!cli.last_frame.empty() ? cli.last_frame.stem().string() : std::string{}))));

  auto make_fields = [&](std::size_t idx, const engine::RenderMeta& meta, int w, int h, int frames) {
    cli::output_name::Fields f;
    f.prompt = cli.prompt;
    if (is_batch && idx < cli.batch_guides.size()) f.guide = cli.batch_guides[idx].stem().string();
    else if (!is_batch && !cli.guides.empty()) f.guide = cli.guides[0].path.stem().string();
    f.ref = ref_stem;
    f.model = meta.model;
    f.quant = meta.quant;
    f.seed = cli.seed;
    f.width = w;
    f.height = h;
    f.frames = frames;
    return f;
  };

  const int max_clip_frames = cli.frames <= 0 ? 0 : engine::round_up_frames(cli.frames);

  struct InitialMedia { std::vector<engine::Picture> sheets; engine::Pcm sound; std::vector<engine::Clip> clips; };
  auto init_fut = std::async(std::launch::async, [&] {
    InitialMedia m;
    m.sheets.reserve(cli.sheets.size());
    for (const cli::SheetRef& s : cli.sheets) m.sheets.push_back(engine::read_picture(s.path));
    if (!cli.audio.empty()) m.sound = engine::read_pcm(cli.audio);
    if (is_batch) m.clips.push_back(engine::read_clip(cli.batch_guides[0], max_clip_frames));
    else if (!cli.guides.empty()) m.clips = cli::read_clips_parallel(cli.guides, max_clip_frames);
    return m;
  });

  std::unique_ptr<cli::PreviewHud> open_hud;
  if (cli::is_preview_enabled(requested_preview_mode(cli.options), 2)) {
    const fs::path init_preview = cli::output_name::preview(out_spec, make_fields(0, {}, cli.width, cli.height, eff_frames));
    open_hud = std::make_unique<cli::PreviewHud>(init_preview.filename().string());
  }
  const Engine engine(cli.options, open_hud ? cli::PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  const engine::RenderMeta meta = engine::render_meta(engine.handle);

  InitialMedia init = init_fut.get();
  std::vector<h3_picture> sheet_views;
  sheet_views.reserve(cli.sheets.size());
  for (std::size_t i = 0; i < cli.sheets.size(); ++i)
    sheet_views.push_back({init.sheets[i].rgb.data(), init.sheets[i].width, init.sheets[i].height, cli.sheets[i].mp});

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
          is_batch ? cli::make_guide_views(run_clips) : cli::make_guide_views(run_clips, cli.guides);
      const cli::output_name::Fields pre_fields = make_fields(i, meta, cli.width, cli.height, eff_frames);
      const std::string hud_name = cli::output_name::preview(out_spec, pre_fields).filename().string();
      const h3_inputs inputs = cli::build_inputs(guide_views, sheet_views, cli.prompt, !cli.audio.empty(), init.sound,
                                                 cli.width, cli.height, eff_frames, cli.seed, cli.prompt_neg, cli.cfg);
      bool had_preview = false;
      const h3_outputs out = render_with_hud(engine, inputs, hud_name, detach, had_preview, &out_spec, &pre_fields);
      flush_write();
      const cli::output_name::Fields post_fields = make_fields(i, meta, out.width, out.height, out.frame_count);
      auto reserved = std::make_shared<cli::output_name::ReservedPath>(cli::output_name::reserve(out_spec, post_fields));
      const fs::path dst = reserved->path();
      if (i + 1 < run_count) {
        auto owned = std::make_shared<cli::OwnedOutput>(cli::copy_output(out));
        const engine::VideoEncodeOptions encode = cli.video_encode;
        pending_write = std::async(std::launch::async, [owned, reserved, encode] {
          cli::write_output_media(owned->view(), reserved->path(), encode);
          reserved->commit();
        });
      } else {
        cli::write_output_media(out, dst, cli.video_encode);
        reserved->commit();
      }
      if (!had_preview) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const std::string guide_str = is_batch ? cli.batch_guides[i].string()
                                               : (!cli.guides.empty() ? cli.guides[0].path.string() : "none");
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

void render_shots(const Cli& cli) {
  const std::vector<ShotSpec> shots = load_shots_json(cli.shots);
  const std::string eff_name = cli.has_name ? cli.name : cli::output_name::default_template();
  const cli::output_name::Spec out_spec{cli.output, eff_name, {}, false, cli::output_name::overwrite_enabled()};

  std::unique_ptr<cli::PreviewHud> open_hud;
  if (cli::is_preview_enabled(requested_preview_mode(cli.options), 2))
    open_hud = std::make_unique<cli::PreviewHud>("storyboard");
  const Engine engine(cli.options, open_hud ? cli::PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  const engine::RenderMeta meta = engine::render_meta(engine.handle);

  const fs::path tmp_dir =
      fs::temp_directory_path() / ("tela-shots-" + std::to_string(os::process_id()) + "-" + std::to_string(cli::random_seed()));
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
    const bool has_raw_visual = !sh.sheets.empty() || !sh.guides.empty();
    std::string ff = "off";
    if (sh.first_frame) {
      const std::string low = cli::ascii_lower(*sh.first_frame);
      if (low == "prev" || low == "chain") ff = prev_last_frame.empty() ? "off" : prev_last_frame.string();
      else if (low != "none" && low != "off" && !low.empty()) ff = *sh.first_frame;
    } else if (i == 0 && !cli.first_frame.empty()) {
      ff = cli.first_frame.string();
    } else if (i > 0 && !prev_last_frame.empty() && sh.chain.value_or(!has_raw_visual)) {
      ff = prev_last_frame.string();
    }
    delta.push_back("first-frame=" + ff);
    const std::string lf = sh.last_frame ? (*sh.last_frame == "none" || sh.last_frame->empty() ? "off" : *sh.last_frame)
                                         : (i + 1 == shots.size() && !cli.last_frame.empty() ? cli.last_frame.string() : "off");
    delta.push_back("last-frame=" + lf);
    const std::vector<std::string>& rms = sh.refmods ? *sh.refmods : cli.refmods;
    if (rms.empty()) delta.push_back("refmod=none");
    else for (const std::string& r : rms) delta.push_back("refmod=" + r);
    engine.set(delta);

    const int eff_frames = sh.frames > 0 ? sh.frames : cli.frames;
    const int max_clip_frames = eff_frames <= 0 ? 0 : engine::round_up_frames(eff_frames);
    const std::vector<engine::Clip> clips = cli::read_clips_parallel(sh.guides, max_clip_frames);
    const std::vector<h3_video> guide_views = cli::make_guide_views(clips, sh.guides);
    engine::Pcm sound = sh.audio.empty() ? engine::Pcm{} : engine::read_pcm(sh.audio);
    std::vector<engine::Picture> pics;
    std::vector<h3_picture> sheet_views;
    for (const cli::SheetRef& sr : sh.sheets) {
      pics.push_back(engine::read_picture(sr.path));
      sheet_views.push_back({pics.back().rgb.data(), pics.back().width, pics.back().height, sr.mp});
    }
    const std::uint64_t seed = sh.seed.value_or(cli.seed + i);
    const float cfg = sh.cfg.value_or(cli.cfg);
    const std::string& pneg = sh.prompt_neg.empty() ? cli.prompt_neg : sh.prompt_neg;
    const h3_inputs inputs = cli::build_inputs(guide_views, sheet_views, sh.prompt, !sh.audio.empty(), sound,
                                               final_w, final_h, eff_frames, seed, pneg, cfg);
    bool had_preview = false;
    const std::string label = "shot_" + std::to_string(i + 1) + "_" + std::to_string(shots.size());
    const h3_outputs out = render_with_hud(engine, inputs, label, detach, had_preview);
    final_w = out.width, final_h = out.height, total_frames += out.frame_count;

    const fs::path shot_mp4 = tmp_dir / (label + ".mp4");
    engine::write_clip(out, shot_mp4, cli.video_encode);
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

  cli::output_name::Fields fields;
  fields.prompt = shots[0].prompt, fields.model = meta.model, fields.quant = meta.quant;
  fields.seed = cli.seed, fields.width = final_w, fields.height = final_h, fields.frames = total_frames;
  auto reserved = cli::output_name::reserve(out_spec, fields);
  engine::concat_clips(shot_mp4s, reserved.path(), cli.video_encode);
  reserved.commit();
  log("saved", reserved.path().string());
}

int run_quantize(const QuantizeCli& q) {
  std::vector<const char*> ptrs;
  ptrs.reserve(q.options.size());
  for (const std::string& o : q.options) ptrs.push_back(o.c_str());
  std::unique_ptr<cli::PreviewHud> hud;
  if (cli::is_preview_enabled(requested_preview_mode(q.options), 2))
    hud = std::make_unique<cli::PreviewHud>(q.output.filename().string());
  const std::string out_str = q.output.string();
  const int rc = h3_quantize_checkpoint(ptrs.data(), int(ptrs.size()), out_str.c_str(),
                                        hud ? cli::PreviewHud::callback : nullptr, hud.get());
  if (hud) hud->finish();
  if (rc != 0) throw std::runtime_error(h3_error(nullptr));
  return 0;
}

}

int main(int argc, char** argv) {
  cli::install_cli_signal_handlers();
  try {
    if (argc < 2) usage("the command is `render`, `refmod`, `serve`, `doctor`, or `quantize`");
    const std::string cmd(argv[1]);
    if (cmd == "--version" || cmd == "-V" || cmd == "version") { std::printf("sfumato tela %s (abi v%u)\n", H3_VERSION, h3_abi_version()); return 0; }
    if (cmd == "--help" || cmd == "-h" || cmd == "help") { std::printf("sfumato tela %s (abi v%u)\n%s\n", H3_VERSION, h3_abi_version(), usage_text().c_str()); return 0; }
    const std::vector<std::string> rest(argv + 2, argv + argc);
    if (cmd == "render") {
      const Cli cli = parse_render(rest);
      if (!cli.request.empty()) render_request(cli);
      else if (!cli.shots.empty()) render_shots(cli);
      else render_clips(cli);
      return 0;
    }
    if (cmd == "refmod") return run_refmod(parse_refmod_cli(rest));
    if (cmd == "serve") return cli::serve(parse_serve(rest));
    if (cmd == "doctor") return cli::doctor::run(rest);
    if (cmd == "quantize") return run_quantize(parse_quantize(rest));
    usage("the command is `render`, `refmod`, `serve`, `doctor`, or `quantize`");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "tela: %s\n", error.what());
    return 1;
  }
}
