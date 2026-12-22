#include "commands.h"
#include "render_exec.h"

#include "core/dtype.h"
#include "core/fetch.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "engine/media.h"
#include "kernels/vk/ops.h"
#include "models/common/guidance_vk.h"
#include "models/common/sampler_vk.h"
#include "models/diffusion_vk.h"
#include "models/h3/audio_vae_vk.h"
#include "models/h3/vae_vk.h"
#include "models/h3/vk.h"
#include "models/ideogram4/vae_vk.h"
#include "models/ideogram4/vk.h"
#include "models/qwen3vl/vk.h"
#include "models/relayvsr/vk.h"
#include "models/seedvr2/vk.h"
#include "nn/vk.h"
#include "serve/auth.h"
#include "tela/engine.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace tela::cli::vk_cmd {
namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr std::string_view k_serve_usage =
    "usage: tela serve [--models <dir>] [--checkpoint <file>] [--port 8765 | --listen 127.0.0.1:8765]\n"
    "                  [--device <n>] [--quant <part>=<type> ...] [--group-size <n>]\n"
    "                  [--allow-local-paths] [--allow-legacy-render] [--cors-origin <origin>]\n"
    "                  [--work-dir <dir>] [--max-body-mb <n>] [--max-queue <n>] [--max-work-mb <n>]\n"
    "                  [--job-ttl-s <n>] [--idle-unload-seconds <n>] [--start-free] [--log-format text|json]\n"
    "                  [--crf <n>] [--video-codec <c>] [--video-preset <p>] [--pix-fmt <f>]\n"
    "                  [--api-key <key> | --api-key-file <path>] [--offline]\n"
    "routes: GET /health /livez /readyz /metrics /devices /v1/models /v1/models/:id /v1/refmods\n"
    "        POST /v1/images/generations /v1/images/edits, GET /v1/images/:id/content\n"
    "        GET/POST /v1/videos, GET/DELETE /v1/videos/:id, GET /v1/videos/:id/{content,events,preview}\n"
    "        POST /v1/videos/:id/remix, POST /v1/encode /v1/quantize /v1/render /free\n"
    "env:    TELA_LISTEN, TELA_API_KEY\n";

std::atomic<httplib::Server*> g_active_server{nullptr};

void handle_signal(int) noexcept {
  if (httplib::Server* svr = g_active_server.load(std::memory_order_acquire)) svr->stop();
}

std::string b64_encode(const std::uint8_t* data, std::size_t len) {
  static constexpr char k_tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2u) / 3u) * 4u);
  for (std::size_t i = 0; i < len; i += 3u) {
    const std::uint32_t b0 = data[i];
    const std::uint32_t b1 = (i + 1u < len) ? data[i + 1u] : 0u;
    const std::uint32_t b2 = (i + 2u < len) ? data[i + 2u] : 0u;
    const std::uint32_t v = (b0 << 16u) | (b1 << 8u) | b2;
    out.push_back(k_tbl[(v >> 18u) & 0x3Fu]);
    out.push_back(k_tbl[(v >> 12u) & 0x3Fu]);
    out.push_back((i + 1u < len) ? k_tbl[(v >> 6u) & 0x3Fu] : '=');
    out.push_back((i + 2u < len) ? k_tbl[v & 0x3Fu] : '=');
  }
  return out;
}

std::int64_t unix_ts() noexcept {
  return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

bool check_auth(const httplib::Request& req, const std::string& expected) {
  if (expected.empty()) return true;
  const std::string x_key = req.has_header("X-API-Key") ? req.get_header_value("X-API-Key") : std::string{};
  const std::string auth_hdr = req.has_header("Authorization") ? req.get_header_value("Authorization") : std::string{};
  const std::string_view presented = auth::presented_key(x_key, auth_hdr);
  return !presented.empty() && auth::keys_match(presented, expected);
}

void add_cors(httplib::Response& res, const std::string& cors_origin) {
  if (!cors_origin.empty()) {
    res.set_header("Access-Control-Allow-Origin", cors_origin);
    res.set_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
  }
}

void write_json(httplib::Response& res, int status, const json& body, const std::string& cors_origin = {}) {
  add_cors(res, cors_origin);
  res.status = status;
  res.set_content(body.dump() + "\n", "application/json");
}

std::string detect_ckpt_family(const fs::path& p) {
  try {
    Safetensors st(p);
    if (diffusion_vk::Config::matches(st)) return "diffusion_vk";
    if (h3_vk::Config::matches(st)) return "h3";
    if (ideogram4_vk::Config::matches(st)) return "ideogram4";
    if (seedvr2_vk::Config::matches(st)) return "seedvr2";
    if (relayvsr_vk::Config::matches(st)) return "relayvsr";
    if (st.has("model.embed_tokens.weight") || st.has("model.language_model.embed_tokens.weight")) return "qwen3vl";
  } catch (const std::exception&) {
  }
  return "unknown";
}

json scan_models_json(std::span<const parse::ModelRoot> roots) {
  json data = json::array();
  std::set<std::string> seen;
  for (const auto& [sub, is_up] : std::array<std::pair<const char*, bool>, 2>{{{"diffusion_models", false}, {"upscale_models", true}}}) {
    for (const auto& rt : roots) {
      if (rt.dir.empty()) continue;
      const fs::path dir = rt.dir / sub;
      std::error_code ec;
      if (!fs::is_directory(dir, ec)) continue;
      std::vector<fs::path> entries;
      for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (fs::is_regular_file(e.path(), ec) && parse::ascii_lower(e.path().extension().string()) == ".safetensors") {
          entries.push_back(e.path());
        }
      }
      std::sort(entries.begin(), entries.end());
      for (const fs::path& p : entries) {
        const std::string id = p.filename().string();
        if (!seen.insert(id).second) continue;
        const std::string fam = detect_ckpt_family(p);
        data.push_back({
            {"id", id},
            {"object", "model"},
            {"owned_by", "tela"},
            {"family", fam},
            {"upscaler", is_up || fam == "seedvr2" || fam == "relayvsr"},
            {"capabilities", {{"image", fam == "h3" || fam == "ideogram4" || fam == "diffusion_vk"},
                              {"video", fam == "h3" || fam == "diffusion_vk" || fam == "seedvr2" || fam == "relayvsr"},
                              {"audio", fam == "h3"}}},
        });
      }
    }
  }
  return {{"object", "list"}, {"data", std::move(data)}};
}

json scan_refmods_json(std::span<const parse::ModelRoot> roots) {
  json data = json::array();
  std::set<std::string> seen;
  for (const auto& rt : roots) {
    if (rt.dir.empty()) continue;
    const fs::path dir = rt.dir / "refmods";
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) continue;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
      if (!fs::is_regular_file(e.path(), ec)) continue;
      if (parse::ascii_lower(e.path().extension().string()) != ".safetensors") continue;
      const std::string id = e.path().stem().string();
      if (!seen.insert(id).second) continue;
      data.push_back({{"id", id}, {"object", "refmod"}, {"filename", e.path().filename().string()}});
    }
  }
  return {{"object", "list"}, {"data", std::move(data)}};
}

struct ImageArtifact {
  std::string id;
  std::string mime;
  fs::path path;
  std::int64_t created = 0;
};

struct VideoJob {
  std::string id;
  std::string status = "queued"; // queued, in_progress, completed, failed
  int progress = 0;
  std::string prompt;
  std::string model;
  std::string remixed_from;
  int width = 64, height = 64, frames = 4, steps = 4;
  std::uint64_t seed = 0;
  float cfg = 1.0f;
  double elapsed_s = 0.0;
  std::int64_t created_at = 0;
  std::int64_t completed_at = 0;
  fs::path output_path;
  fs::path preview_path;
  std::string error;

  json to_json() const {
    json j = {
        {"id", id},
        {"object", "video"},
        {"status", status},
        {"progress", progress},
        {"prompt", prompt},
        {"model", model},
        {"size", std::to_string(width) + "x" + std::to_string(height)},
        {"frames", frames},
        {"created_at", created_at},
        {"elapsed_s", elapsed_s},
        {"preview_available", status == "in_progress" && !preview_path.empty() && fs::exists(preview_path)},
    };
    if (!remixed_from.empty()) j["remixed_from_video_id"] = remixed_from;
    if (completed_at > 0) j["completed_at"] = completed_at;
    if (!error.empty()) j["error"] = {{"message", error}};
    return j;
  }
};

struct ServerState {
  std::mutex mu;
  std::mutex jobs_mu;
  std::condition_variable jobs_cv;
  bool stopping = false;
  int device = 0;
  std::string quant = "bf16";
  int group_size = 32;
  fs::path checkpoint, vae_path, audio_vae_path, te_path, tokenizer_path;
  std::vector<parse::ModelRoot> roots;
  fs::path work_dir;
  engine::VideoEncodeOptions video_encode{
      engine::default_video_crf(), "yuv420p", engine::default_video_codec(), engine::default_video_preset()};
  int max_queue = 16;
  int job_ttl_s = 3600;
  bool allow_local_paths = false;
  bool allow_legacy_render = false;
  std::string cors_origin;

  std::unique_ptr<vk::Context> ctx;
  std::unique_ptr<vk_ops::Kernels> ops;
  std::unique_ptr<qwen3vl_vk::Encoder> encoder;

  std::atomic<std::uint64_t> req_total{0};
  std::atomic<std::uint64_t> renders_total{0};
  std::atomic<std::uint64_t> id_seq{1};
  std::atomic<bool> ready{true};
  std::atomic<bool> draining{false};

  std::map<std::string, ImageArtifact> images;
  std::vector<std::string> job_order;
  std::map<std::string, VideoJob> jobs;
  std::deque<std::string> queue;
  std::string active_job_id;
  json last_perf = json::object();

  void ensure_ctx() {
    if (!ctx) ctx = std::make_unique<vk::Context>(device);
    if (!ops) ops = std::make_unique<vk_ops::Kernels>(*ctx);
  }

  void ensure_loaded(const fs::path& ckpt, const std::string& qfmt, int gsz) {
    ensure_ctx();
    if (encoder && checkpoint == ckpt && quant == qfmt && group_size == gsz) return;
    encoder = std::make_unique<qwen3vl_vk::Encoder>(
        qwen3vl_vk::Encoder::load(*ctx, ckpt, parse_weight_format(qfmt), gsz));
    checkpoint = ckpt;
    quant = qfmt;
    group_size = gsz;
  }

  void free_vram() noexcept {
    encoder.reset();
    ops.reset();
    ctx.reset();
  }

  fs::path resolve_ckpt(const std::string& requested) const {
    if (requested.empty()) return checkpoint;
    fs::path p = parse::path_from_utf8(requested);
    if (allow_local_paths && fs::is_regular_file(p)) return p;
    return parse::resolve_model(p, "diffusion_models", roots, "checkpoint", true, false);
  }

  void render_media(const fs::path& ckpt, int w, int h, int frames, int steps, std::uint64_t seed, float cfg,
                    const fs::path& out_path, const std::string& out_ext, double& out_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(mu);
    ensure_ctx();
    Safetensors probe(ckpt);
    if (diffusion_vk::Config::matches(probe)) {
      const auto pipe = diffusion_vk::Pipeline::load(*ctx, ckpt, parse_weight_format(quant), group_size);
      diffusion_vk::RenderRequest rreq;
      rreq.width = w;
      rreq.height = h;
      rreq.frames = frames;
      rreq.steps = steps;
      rreq.seed = seed;
      rreq.cfg_scale = cfg;
      const auto out = pipe.render(*ctx, *ops, rreq);
      save_diffusion_output(out, out_path, 24.0, {}, video_encode);
      out_ms = out.total_ms;
      ++renders_total;
      last_perf = {{"backend", "vulkan"}, {"family", "diffusion_vk"}, {"total_ms", out_ms}};
      return;
    }
    if (h3_vk::Config::matches(probe)) {
      const auto dit = h3_vk::Dit::load(*ctx, ckpt);
      const int lc = dit.config().video_in / 4;
      const int lh = std::max(2, (h / 16 / 2) * 2), lw = std::max(2, (w / 16 / 2) * 2);
      std::mt19937_64 rng(seed);
      std::normal_distribution<float> dist(0.0f, 1.0f);
      std::vector<float> lat(std::size_t(lc) * frames * lh * lw);
      for (float& x : lat) x = dist(rng);
      std::vector<float> a_lat;
      vk_render_helpers::H3SampleConfig scfg;
      scfg.sigmas = h3_vk::build_video_sigmas(dit.config().pdd_sigmas, steps, h3_vk::k_default_shift_video);
      scfg.seed = seed;
      scfg.cfg_scale = cfg;
      vk_render_helpers::run_h3_sampling_loop(*ctx, *ops, dit, lat, a_lat, {}, {}, frames, lh, lw, 0, scfg);

      if (!vae_path.empty() && fs::is_regular_file(vae_path) && out_ext != ".safetensors") {
        Safetensors vst(vae_path);
        std::vector<std::uint8_t> rgb;
        int fw = 0, fh = 0, out_f = frames;
        if (h3_vae_vk::VideoConfig::matches(vst)) {
          const auto vdec = h3_vae_vk::VideoDecoder::load(*ctx, vae_path);
          fw = lw * vdec.config().patch_size;
          fh = lh * vdec.config().patch_size;
          out_f = (out_ext == ".mp4") ? h3_vae_vk::VideoDecoder::output_frames(frames, vdec.config().clip_length,
                                                                               vdec.config().token_drop,
                                                                               vdec.config().ratio_t)
                                      : 1;
          rgb = vdec.decode_rgb24(*ctx, *ops, lat, (out_ext == ".mp4") ? frames : 1, lh, lw);
        } else {
          const auto dec = h3_vae_vk::ImageDecoder::load(*ctx, vae_path);
          fw = lw * dec.config().patch_size;
          fh = lh * dec.config().patch_size;
          out_f = 1;
          rgb = dec.decode_rgb24(*ctx, *ops, lat, lh, lw);
        }
        tela_outputs tout{};
        tout.frames = rgb.data();
        tout.frame_count = out_f;
        tout.width = fw;
        tout.height = fh;
        if (out_ext == ".mp4") engine::write_clip(tout, out_path, video_encode, 24.0);
        else engine::write_image(tout, out_path);
      } else {
        const std::vector<std::pair<std::string, TensorView>> tensors = {
            {"video", {Dtype::f32, {lc, frames, lh, lw}, reinterpret_cast<const std::byte*>(lat.data()),
                       lat.size() * sizeof(float), 0}},
        };
        const std::vector<std::pair<std::string, std::string>> h3_meta = {
            {"format", "tela_av_latent_v1"}, {"backend", "vulkan"}, {"family", "h3"}};
        write_safetensors(out_path, tensors, h3_meta);
      }
      out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      ++renders_total;
      last_perf = {{"backend", "vulkan"}, {"family", "h3"}, {"total_ms", out_ms}};
      return;
    }
    throw std::runtime_error("serve: unsupported checkpoint family for media generation");
  }
};

}

namespace serve {
int run(const std::vector<std::string>& args) {
  for (const std::string& arg : args) {
    if (arg == "--help" || arg == "-h") {
      std::fwrite(k_serve_usage.data(), 1, k_serve_usage.size(), stdout);
      return 0;
    }
  }

  std::string host = "127.0.0.1";
  int port = 8765;
  if (const std::string ls = os::env_var("TELA_LISTEN"); !ls.empty()) {
    std::tie(host, port) = vk_flags::parse_listen_addr(ls);
  }
  int device = 0;
  fs::path checkpoint, models_dir, vae_path, audio_vae_path, te_path, tokenizer_path, work_dir;
  std::string quant = "bf16", cors_origin, log_format = "text";
  int group_size = 32;
  int max_body_mb = 64, max_queue = 16, max_work_mb = 2048, job_ttl_s = 3600, idle_unload_s = 0;
  bool allow_local_paths = false, allow_legacy_render = false, start_free = false;
  bool has_api_key = false, has_api_key_file = false;
  std::string raw_api_key, api_key_file;
  engine::VideoEncodeOptions video_encode{
      engine::default_video_crf(), "yuv420p", engine::default_video_codec(), engine::default_video_preset()};

  for (vk_flags::FlagCursor cur{args, "serve", 0, false}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "port") {
      const std::string val = cur.need(key, eq);
      if (!vk_flags::read_integer(val, port) || port < 0 || port > 65535) {
        throw std::runtime_error("serve: --port must be in 0..65535");
      }
    } else if (key == "listen") {
      std::tie(host, port) = vk_flags::parse_listen_addr(cur.need(key, eq));
    } else if (key == "device") {
      const std::string val = cur.need(key, eq);
      if (!vk_flags::read_integer(val, device) || device < 0) {
        throw std::runtime_error("serve: --device must be a non-negative integer");
      }
    } else if (key == "models") {
      models_dir = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "checkpoint") {
      checkpoint = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "vae" || key == "video-vae" || key == "video-vae-decode" || key == "image-vae") {
      vae_path = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "audio-vae") {
      audio_vae_path = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "text-encoder") {
      te_path = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "tokenizer") {
      tokenizer_path = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "quant") {
      const std::string val = cur.need(key, eq);
      const vk_flags::QuantChoice qc = vk_flags::parse_quant_spec(val);
      if (qc.part == "dit" || qc.part == "text") quant = val;
    } else if (key == "group-size") {
      const std::string val = cur.need(key, eq);
      group_size = parse::number<int>("--group-size", val, val);
    } else if (key == "api-key") {
      has_api_key = true;
      raw_api_key = cur.need(key, eq);
    } else if (key == "api-key-file") {
      has_api_key_file = true;
      api_key_file = cur.need(key, eq);
    } else if (key == "allow-local-paths") {
      allow_local_paths = parse::toggle(key, cur.opt(eq));
    } else if (key == "allow-legacy-render") {
      allow_legacy_render = parse::toggle(key, cur.opt(eq));
    } else if (key == "start-free") {
      start_free = parse::toggle(key, cur.opt(eq));
    } else if (key == "cors-origin") {
      cors_origin = cur.need(key, eq);
    } else if (key == "work-dir") {
      work_dir = parse::path_from_utf8(cur.need(key, eq));
    } else if (key == "log-format") {
      log_format = cur.need(key, eq);
    } else if (key == "max-body-mb") {
      const std::string val = cur.need(key, eq);
      max_body_mb = parse::positive<int>("--max-body-mb", val, val);
    } else if (key == "max-queue") {
      const std::string val = cur.need(key, eq);
      max_queue = parse::positive<int>("--max-queue", val, val);
    } else if (key == "max-work-mb") {
      const std::string val = cur.need(key, eq);
      max_work_mb = parse::positive<int>("--max-work-mb", val, val);
    } else if (key == "job-ttl-s") {
      const std::string val = cur.need(key, eq);
      job_ttl_s = parse::positive<int>("--job-ttl-s", val, val);
    } else if (key == "idle-unload-seconds") {
      const std::string val = cur.need(key, eq);
      idle_unload_s = parse::number<int>("--idle-unload-seconds", val, val);
    } else if (key == "crf") {
      const std::string val = cur.need(key, eq);
      video_encode.crf = parse::number<int>("--crf", val, val);
    } else if (key == "pix-fmt") {
      video_encode.pix_fmt = cur.need(key, eq);
    } else if (key == "video-codec") {
      video_encode.codec = cur.need(key, eq);
    } else if (key == "video-preset") {
      video_encode.preset = cur.need(key, eq);
    } else if (key == "offline") {
      fetch::set_offline(eq ? parse::toggle(key, *eq) : true);
    } else if (key == "lora" || key == "refmod" || key == "preset" || key == "sampler" || key == "steps" ||
               key == "knots" || key == "shift" || key == "cfg" || key == "prompt-neg" || key == "guidance" ||
               key == "slg" || key == "step-cache" || key == "step-cache-thresh" || key == "step-cache-alpha" ||
               key == "spark-warmup" || key == "spark-min-rows" || key == "spark-topk" || key == "spark-tau" ||
               key == "audio" || key == "vram-budget" || key == "ram-budget" || key == "gpu-limit") {
      (void)cur.need(key, eq);
    } else if (key == "spark" || key == "spark-reblock-reuse" || key == "strict-fastpath" || key == "preload-codecs") {
      (void)parse::toggle(key, cur.opt(eq));
    } else if (vk_flags::is_cuda_only_serve_flag(key)) {
      vk_flags::reject_cuda_only_flag("serve", key);
    } else {
      throw std::runtime_error("serve: unknown flag '--" + key + "'");
    }
  }
  (void)max_work_mb;
  (void)idle_unload_s;
  (void)log_format;

  const std::string api_key =
      auth::resolve_key(has_api_key, raw_api_key, has_api_key_file, api_key_file, os::env_var("TELA_API_KEY"));
  const auto roots = parse::model_search_roots(models_dir);
  if (!checkpoint.empty() && !fs::exists(checkpoint)) {
    checkpoint = parse::resolve_model(checkpoint, "diffusion_models", roots, "checkpoint", true, false);
  }
  if (!vae_path.empty() && !fs::exists(vae_path)) vae_path = parse::resolve_model(vae_path, "vae", roots, "vae", true, false);
  if (!audio_vae_path.empty() && !fs::exists(audio_vae_path)) {
    audio_vae_path = parse::resolve_model(audio_vae_path, "vae", roots, "audio-vae", true, false);
  }
  if (work_dir.empty()) {
    work_dir = fs::temp_directory_path() / ("tela_vk_serve_" + std::to_string(os::process_id()));
  }
  fs::create_directories(work_dir);

  ServerState state;
  state.device = device;
  state.quant = quant;
  state.group_size = group_size;
  state.checkpoint = checkpoint;
  state.vae_path = vae_path;
  state.audio_vae_path = audio_vae_path;
  state.te_path = te_path;
  state.tokenizer_path = tokenizer_path;
  state.roots = roots;
  state.work_dir = work_dir;
  state.video_encode = video_encode;
  state.max_queue = max_queue;
  state.job_ttl_s = job_ttl_s;
  state.allow_local_paths = allow_local_paths;
  state.allow_legacy_render = allow_legacy_render;
  state.cors_origin = cors_origin;

  if (!checkpoint.empty() && !start_free) {
    try {
      Safetensors probe(checkpoint);
      if (!diffusion_vk::Config::matches(probe) && !h3_vk::Config::matches(probe) &&
          !ideogram4_vk::Config::matches(probe) && !seedvr2_vk::Config::matches(probe) &&
          !relayvsr_vk::Config::matches(probe)) {
        std::lock_guard<std::mutex> lk(state.mu);
        state.ensure_loaded(checkpoint, quant, group_size);
      }
    } catch (const std::exception&) {
    }
  }

  std::thread worker([&]() {
    for (;;) {
      std::string jid;
      {
        std::unique_lock<std::mutex> lk(state.jobs_mu);
        state.jobs_cv.wait(lk, [&]() { return state.stopping || !state.queue.empty(); });
        if (state.stopping) break;
        jid = state.queue.front();
        state.queue.pop_front();
        auto it = state.jobs.find(jid);
        if (it == state.jobs.end() || it->second.status != "queued") continue;
        it->second.status = "in_progress";
        it->second.progress = 10;
        state.active_job_id = jid;
      }
      const auto t0 = std::chrono::steady_clock::now();
      std::string err_msg;
      try {
        VideoJob snap;
        {
          std::lock_guard<std::mutex> lk(state.jobs_mu);
          snap = state.jobs.at(jid);
        }
        const fs::path ckpt = state.resolve_ckpt(snap.model);
        if (ckpt.empty()) throw std::runtime_error("no checkpoint configured for video generation");
        double ms = 0.0;
        state.render_media(ckpt, snap.width, snap.height, snap.frames, snap.steps, snap.seed, snap.cfg,
                           snap.output_path, ".mp4", ms);
      } catch (const std::exception& e) {
        err_msg = e.what();
      }
      const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      {
        std::lock_guard<std::mutex> lk(state.jobs_mu);
        state.active_job_id.clear();
        if (auto it = state.jobs.find(jid); it != state.jobs.end()) {
          it->second.elapsed_s = elapsed_s;
          it->second.completed_at = unix_ts();
          if (err_msg.empty()) {
            it->second.status = "completed";
            it->second.progress = 100;
          } else {
            it->second.status = "failed";
            it->second.error = err_msg;
          }
        }
      }
      state.jobs_cv.notify_all();
    }
  });

  httplib::Server svr;
  svr.set_payload_max_length(static_cast<std::size_t>(max_body_mb) << 20u);

  svr.Options(R"(.*)", [&](const httplib::Request&, httplib::Response& res) {
    add_cors(res, state.cors_origin);
    res.status = 204;
  });

  svr.Get("/livez", [&](const httplib::Request&, httplib::Response& res) {
    ++state.req_total;
    write_json(res, 200, {{"status", "ok"}, {"alive", true}}, state.cors_origin);
  });

  svr.Get("/readyz", [&](const httplib::Request&, httplib::Response& res) {
    ++state.req_total;
    if (state.ready.load() && !state.draining.load()) {
      write_json(res, 200, {{"status", "ok"}, {"ready", true}}, state.cors_origin);
    } else {
      res.set_header("Retry-After", "2");
      write_json(res, 503, {{"status", "unavailable"}, {"ready", false}}, state.cors_origin);
    }
  });

  svr.Get("/metrics", [&](const httplib::Request&, httplib::Response& res) {
    ++state.req_total;
    std::size_t q_sz = 0, act = 0;
    {
      std::lock_guard<std::mutex> lk(state.jobs_mu);
      q_sz = state.queue.size();
      act = state.active_job_id.empty() ? 0u : 1u;
    }
    std::uint64_t vram_free = 0;
    const auto devs = vk::enumerate_devices();
    if (device >= 0 && std::size_t(device) < devs.size()) vram_free = devs[std::size_t(device)].vram_free_bytes;
    std::string body;
    body += "tela_ready " + std::to_string((state.ready.load() && !state.draining.load()) ? 1 : 0) + "\n";
    body += "tela_jobs_queued " + std::to_string(q_sz) + "\n";
    body += "tela_jobs_active " + std::to_string(act) + "\n";
    body += "tela_requests_total " + std::to_string(state.req_total.load()) + "\n";
    body += "tela_renders_total " + std::to_string(state.renders_total.load()) + "\n";
    body += "tela_vram_free_bytes " + std::to_string(vram_free) + "\n";
    add_cors(res, state.cors_origin);
    res.status = 200;
    res.set_content(body, "text/plain; version=0.0.4");
  });

  svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
    ++state.req_total;
    std::lock_guard<std::mutex> lk(state.mu);
    const auto devs = vk::enumerate_devices();
    json gpu = json::object();
    if (state.ctx && state.ctx->valid()) {
      const auto mem = state.ctx->memory_info();
      gpu = {{"ok", true}, {"name", state.ctx->info().name}, {"driver", state.ctx->info().driver_name},
             {"api_version", vk::format_api_version(state.ctx->info().api_version)},
             {"vram_free_mb", mem.free_bytes >> 20}, {"vram_total_mb", mem.total_bytes >> 20},
             {"coop_mat_fp16", state.ctx->info().has_coop_mat_fp16},
             {"coop_mat_int8", state.ctx->info().has_coop_mat_int8}};
    } else if (device >= 0 && std::size_t(device) < devs.size()) {
      const auto& d = devs[std::size_t(device)];
      gpu = {{"ok", true}, {"name", d.name}, {"driver", d.driver_name},
             {"api_version", vk::format_api_version(d.api_version)}, {"vram_free_mb", d.vram_free_bytes >> 20},
             {"vram_total_mb", d.vram_total_bytes >> 20}, {"coop_mat_fp16", d.has_coop_mat_fp16},
             {"coop_mat_int8", d.has_coop_mat_int8}};
    } else {
      gpu = {{"ok", false}};
    }
    std::size_t q_sz = 0, act = 0, tot_jobs = 0;
    {
      std::lock_guard<std::mutex> jlk(state.jobs_mu);
      q_sz = state.queue.size();
      act = state.active_job_id.empty() ? 0u : 1u;
      tot_jobs = state.jobs.size();
    }
    write_json(res, 200,
               {{"ok", true}, {"status", "ok"}, {"version", TELA_VERSION}, {"abi_version", TELA_ABI_VERSION},
                {"backend", "vulkan"}, {"loaded", state.encoder != nullptr || !state.checkpoint.empty()},
                {"checkpoint", state.checkpoint.string()}, {"quant", state.quant},
                {"queue", {{"queued", q_sz}, {"active", act}, {"total", tot_jobs}}},
                {"perf", state.last_perf}, {"gpu", std::move(gpu)}},
               state.cors_origin);
  });

  svr.Get("/devices", [&](const httplib::Request&, httplib::Response& res) {
    ++state.req_total;
    json list = json::array();
    for (const auto& d : vk::enumerate_devices()) {
      list.push_back({{"index", d.index}, {"name", d.name}, {"type", vk::device_type_name(d.device_type)},
                      {"driver", d.driver_name}, {"api_version", vk::format_api_version(d.api_version)},
                      {"vram_free_mb", d.vram_free_bytes >> 20}, {"vram_total_mb", d.vram_total_bytes >> 20},
                      {"coop_mat_fp16", d.has_coop_mat_fp16}, {"coop_mat_int8", d.has_coop_mat_int8}});
    }
    write_json(res, 200, {{"devices", std::move(list)}}, state.cors_origin);
  });

  svr.Get("/v1/models", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    write_json(res, 200, scan_models_json(state.roots), state.cors_origin);
  });

  svr.Get(R"(/v1/models/([^/]+))", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    const std::string target = req.matches[1];
    const json list = scan_models_json(state.roots);
    for (const auto& item : list["data"]) {
      if (item["id"] == target || parse::path_from_utf8(item["id"].get<std::string>()).stem().string() == target) {
        write_json(res, 200, item, state.cors_origin);
        return;
      }
    }
    write_json(res, 404, {{"error", {{"message", "model not found: " + target}}}}, state.cors_origin);
  });

  svr.Get("/v1/refmods", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    write_json(res, 200, scan_refmods_json(state.roots), state.cors_origin);
  });

  auto handle_image_gen = [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    try {
      json body = json::object();
      if (!req.body.empty() && req.body.front() == '{') {
        body = json::parse(req.body);
      } else if (req.is_multipart_form_data()) {
        for (const auto& [fk, fv] : req.form.fields) {
          if (fk == "n") body["n"] = std::stoi(fv.content);
          else body[fk] = fv.content;
        }
      }
      if (body.contains("quant")) {
        write_json(res, 400, {{"error", {{"message", "'quant' cannot be overridden over HTTP"}}}}, state.cors_origin);
        return;
      }
      const int n = std::clamp(body.value("n", 1), 1, 10);
      int w = 64, h = 64;
      if (body.contains("size") && body["size"].is_string()) {
        std::tie(w, h) = vk_flags::parse_size_spec(body["size"].get<std::string>());
      }
      const std::string resp_fmt = parse::ascii_lower(body.value("response_format", "b64_json"));
      const std::string out_fmt = parse::ascii_lower(body.value("output_format", "png"));
      const std::string ext = (out_fmt == "jpeg" || out_fmt == "jpg") ? ".jpg" : (out_fmt == "webp" ? ".webp" : ".png");
      const std::string mime = (ext == ".jpg") ? "image/jpeg" : (ext == ".webp" ? "image/webp" : "image/png");
      const fs::path ckpt = state.resolve_ckpt(body.value("model", std::string{}));
      if (ckpt.empty()) {
        write_json(res, 400, {{"error", {{"message", "no checkpoint loaded; pass --checkpoint or JSON 'model'"}}}},
                   state.cors_origin);
        return;
      }
      const int steps = body.value("steps", 4);
      const std::uint64_t base_seed = body.value("seed", std::uint64_t{42});
      const float cfg = body.value("cfg", 1.0f);

      json data = json::array();
      for (int i = 0; i < n; ++i) {
        const std::string img_id = "img_" + std::to_string(state.id_seq.fetch_add(1));
        const fs::path out_p = state.work_dir / (img_id + ext);
        double ms = 0.0;
        state.render_media(ckpt, w, h, 1, steps, base_seed + std::uint64_t(i), cfg, out_p, ext, ms);
        if (resp_fmt == "url") {
          {
            std::lock_guard<std::mutex> jlk(state.jobs_mu);
            state.images[img_id] = {img_id, mime, out_p, unix_ts()};
          }
          data.push_back({{"url", "/v1/images/" + img_id + "/content"}, {"id", img_id}});
        } else {
          std::ifstream in(out_p, std::ios::binary);
          std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
          std::error_code ec;
          fs::remove(out_p, ec);
          data.push_back({{"b64_json", b64_encode(bytes.data(), bytes.size())}});
        }
      }
      write_json(res, 200, {{"created", unix_ts()}, {"data", std::move(data)}}, state.cors_origin);
    } catch (const std::exception& e) {
      write_json(res, 400, {{"error", {{"message", e.what()}}}}, state.cors_origin);
    }
  };

  svr.Post("/v1/images/generations", handle_image_gen);
  svr.Post("/v1/images/edits", handle_image_gen);

  svr.Get(R"(/v1/images/([^/]+)/content)", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    const std::string id = req.matches[1];
    ImageArtifact art;
    {
      std::lock_guard<std::mutex> jlk(state.jobs_mu);
      auto it = state.images.find(id);
      if (it == state.images.end() || !fs::exists(it->second.path)) {
        write_json(res, 404, {{"error", {{"message", "image not found"}}}}, state.cors_origin);
        return;
      }
      art = it->second;
    }
    std::ifstream in(art.path, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    add_cors(res, state.cors_origin);
    res.status = 200;
    res.set_content(std::move(bytes), art.mime);
  });

  svr.Get("/v1/videos", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    const int limit = req.has_param("limit") ? std::clamp(std::stoi(req.get_param_value("limit")), 1, 100) : 20;
    const std::string order = req.has_param("order") ? parse::ascii_lower(req.get_param_value("order")) : "desc";
    const std::string after = req.has_param("after") ? req.get_param_value("after") : "";
    json data = json::array();
    {
      std::lock_guard<std::mutex> jlk(state.jobs_mu);
      std::vector<std::string> ids = state.job_order;
      if (order != "asc") std::reverse(ids.begin(), ids.end());
      bool past = after.empty();
      for (const std::string& id : ids) {
        if (!past) {
          if (id == after) past = true;
          continue;
        }
        if (auto it = state.jobs.find(id); it != state.jobs.end()) {
          data.push_back(it->second.to_json());
          if (int(data.size()) >= limit) break;
        }
      }
    }
    write_json(res, 200, {{"object", "list"}, {"data", std::move(data)}}, state.cors_origin);
  });

  svr.Post("/v1/videos", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    try {
      json body = json::object();
      if (!req.body.empty() && req.body.front() == '{') body = json::parse(req.body);
      else if (req.is_multipart_form_data()) {
        for (const auto& [fk, fv] : req.form.fields) {
          if (fk == "frames") body["frames"] = std::stoi(fv.content);
          else body[fk] = fv.content;
        }
      }
      VideoJob job;
      job.id = "vid_" + std::to_string(state.id_seq.fetch_add(1));
      job.prompt = body.value("prompt", "");
      job.model = body.value("model", "");
      if (body.contains("size") && body["size"].is_string()) {
        std::tie(job.width, job.height) = vk_flags::parse_size_spec(body["size"].get<std::string>());
      } else {
        job.width = body.value("width", 64);
        job.height = body.value("height", 64);
      }
      if (body.contains("seconds") && body["seconds"].is_number()) {
        job.frames = vk_flags::seconds_to_h3_frames(body["seconds"].get<double>());
      } else {
        job.frames = body.value("frames", 4);
      }
      job.steps = body.value("steps", 4);
      job.seed = body.value("seed", std::uint64_t{42});
      job.cfg = body.value("cfg", 1.0f);
      job.created_at = unix_ts();
      job.output_path = state.work_dir / (job.id + ".mp4");
      {
        std::lock_guard<std::mutex> jlk(state.jobs_mu);
        if (int(state.queue.size()) >= state.max_queue) {
          write_json(res, 429, {{"error", {{"message", "video queue is full"}}}}, state.cors_origin);
          return;
        }
        state.job_order.push_back(job.id);
        state.jobs[job.id] = job;
        state.queue.push_back(job.id);
      }
      state.jobs_cv.notify_one();
      res.set_header("openai-poll-after-ms", "1000");
      write_json(res, 202, job.to_json(), state.cors_origin);
    } catch (const std::exception& e) {
      write_json(res, 400, {{"error", {{"message", e.what()}}}}, state.cors_origin);
    }
  });

  svr.Get(R"(/v1/videos/([^/]+))", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    const std::string id = req.matches[1];
    std::lock_guard<std::mutex> jlk(state.jobs_mu);
    auto it = state.jobs.find(id);
    if (it == state.jobs.end()) {
      write_json(res, 404, {{"error", {{"message", "video job not found"}}}}, state.cors_origin);
      return;
    }
    if (it->second.status == "queued" || it->second.status == "in_progress") {
      res.set_header("openai-poll-after-ms", "1000");
    }
    write_json(res, 200, it->second.to_json(), state.cors_origin);
  });

  svr.Get(R"(/v1/videos/([^/]+)/content)", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    const std::string id = req.matches[1];
    VideoJob snap;
    {
      std::lock_guard<std::mutex> jlk(state.jobs_mu);
      auto it = state.jobs.find(id);
      if (it == state.jobs.end()) {
        write_json(res, 404, {{"error", {{"message", "video job not found"}}}}, state.cors_origin);
        return;
      }
      snap = it->second;
    }
    if (snap.status == "failed") {
      write_json(res, 400, {{"error", {{"code", "video_failed"}, {"message", snap.error}}}}, state.cors_origin);
      return;
    }
    if (snap.status != "completed" || !fs::exists(snap.output_path)) {
      write_json(res, 409, {{"error", {{"message", "video job not yet completed"}}}}, state.cors_origin);
      return;
    }
    std::ifstream in(snap.output_path, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    add_cors(res, state.cors_origin);
    res.status = 200;
    res.set_content(std::move(bytes), "video/mp4");
  });

  svr.Get(R"(/v1/videos/([^/]+)/preview)", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    const std::string id = req.matches[1];
    std::lock_guard<std::mutex> jlk(state.jobs_mu);
    auto it = state.jobs.find(id);
    if (it == state.jobs.end() || it->second.status != "in_progress" || it->second.preview_path.empty() ||
        !fs::exists(it->second.preview_path)) {
      write_json(res, 404, {{"error", {{"message", "preview not available"}}}}, state.cors_origin);
      return;
    }
    std::ifstream in(it->second.preview_path, std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    add_cors(res, state.cors_origin);
    res.status = 200;
    res.set_content(std::move(bytes), "image/png");
  });

  svr.Get(R"(/v1/videos/([^/]+)/events)", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    const std::string id = req.matches[1];
    VideoJob snap;
    {
      std::unique_lock<std::mutex> lk(state.jobs_mu);
      auto it = state.jobs.find(id);
      if (it == state.jobs.end()) {
        write_json(res, 404, {{"error", {{"message", "video job not found"}}}}, state.cors_origin);
        return;
      }
      state.jobs_cv.wait_for(lk, std::chrono::seconds(30), [&]() {
        auto j = state.jobs.find(id);
        return state.stopping || j == state.jobs.end() || j->second.status == "completed" ||
               j->second.status == "failed";
      });
      if (auto j = state.jobs.find(id); j != state.jobs.end()) snap = j->second;
    }
    const std::string ev = (snap.status == "completed") ? "completed" : (snap.status == "failed" ? "failed" : "progress");
    const std::string payload = "event: " + ev + "\ndata: " + snap.to_json().dump() + "\n\n";
    add_cors(res, state.cors_origin);
    res.status = 200;
    res.set_content(payload, "text/event-stream");
  });

  svr.Post(R"(/v1/videos/([^/]+)/remix)", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    try {
      const std::string src_id = req.matches[1];
      const json body = json::parse(req.body);
      VideoJob src_job;
      {
        std::lock_guard<std::mutex> jlk(state.jobs_mu);
        auto it = state.jobs.find(src_id);
        if (it == state.jobs.end()) {
          write_json(res, 404, {{"error", {{"message", "source video job not found"}}}}, state.cors_origin);
          return;
        }
        if (it->second.status != "completed") {
          write_json(res, 409, {{"error", {{"message", "source video job is not completed"}}}}, state.cors_origin);
          return;
        }
        src_job = it->second;
      }
      VideoJob job = src_job;
      job.id = "vid_" + std::to_string(state.id_seq.fetch_add(1));
      job.status = "queued";
      job.progress = 0;
      job.error.clear();
      job.remixed_from = src_id;
      job.prompt = body.value("prompt", src_job.prompt);
      job.seed = body.value("seed", src_job.seed + 1u);
      job.created_at = unix_ts();
      job.completed_at = 0;
      job.output_path = state.work_dir / (job.id + ".mp4");
      {
        std::lock_guard<std::mutex> jlk(state.jobs_mu);
        state.job_order.push_back(job.id);
        state.jobs[job.id] = job;
        state.queue.push_back(job.id);
      }
      state.jobs_cv.notify_one();
      write_json(res, 202, job.to_json(), state.cors_origin);
    } catch (const std::exception& e) {
      write_json(res, 400, {{"error", {{"message", e.what()}}}}, state.cors_origin);
    }
  });

  svr.Delete(R"(/v1/videos/([^/]+))", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    const std::string id = req.matches[1];
    fs::path rm_path;
    {
      std::lock_guard<std::mutex> jlk(state.jobs_mu);
      auto it = state.jobs.find(id);
      if (it == state.jobs.end()) {
        write_json(res, 404, {{"error", {{"message", "video job not found"}}}}, state.cors_origin);
        return;
      }
      if (it->second.status == "in_progress") {
        write_json(res, 409, {{"error", {{"message", "cannot delete in-progress job"}}}}, state.cors_origin);
        return;
      }
      rm_path = it->second.output_path;
      state.jobs.erase(it);
      std::erase(state.job_order, id);
      std::erase(state.queue, id);
    }
    std::error_code ec;
    if (!rm_path.empty()) fs::remove(rm_path, ec);
    write_json(res, 200, {{"id", id}, {"object", "video.deleted"}, {"deleted", true}}, state.cors_origin);
  });

  svr.Post("/v1/encode", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    try {
      const json body = json::parse(req.body);
      if (!body.contains("tokens") || !body["tokens"].is_array() || body["tokens"].empty()) {
        write_json(res, 400, {{"error", "missing non-empty 'tokens' integer array"}}, state.cors_origin);
        return;
      }
      std::vector<std::int32_t> ids;
      ids.reserve(body["tokens"].size());
      for (const auto& t : body["tokens"]) ids.push_back(t.get<std::int32_t>());
      const bool kv_flag = body.value("kv_cache", false);
      const bool ret_vals = body.value("return_values", false);

      std::lock_guard<std::mutex> lk(state.mu);
      const fs::path ckpt = body.contains("checkpoint") ? parse::path_from_utf8(body["checkpoint"].get<std::string>())
                                                        : state.checkpoint;
      if (ckpt.empty()) {
        write_json(res, 400, {{"error", "no checkpoint loaded; pass --checkpoint or JSON 'checkpoint'"}}, state.cors_origin);
        return;
      }
      const std::string qfmt = body.value("quant", state.quant);
      const int gsz = body.value("group_size", state.group_size);
      state.ensure_loaded(ckpt, qfmt, gsz);

      const auto t0 = std::chrono::steady_clock::now();
      std::vector<BF16> out;
      if (kv_flag) {
        vk_nn::KVCache kv(*state.ctx, state.encoder->config().layers, static_cast<int>(ids.size()),
                          state.encoder->config().kv_heads, state.encoder->config().head_dim);
        out = state.encoder->encode(*state.ctx, *state.ops, ids, &kv);
      } else {
        out = state.encoder->encode(*state.ctx, *state.ops, ids);
      }
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      double sum = 0.0, sq = 0.0;
      for (BF16 v : out) {
        const double f = double(host_dtype::bf16_to_float(v));
        sum += f;
        sq += f * f;
      }
      json reply = {{"ok", true}, {"backend", "vulkan"}, {"model", "qwen3vl_vk"}, {"seq_len", ids.size()},
                    {"hidden", state.encoder->config().hidden}, {"dtype", "bf16"}, {"elapsed_ms", elapsed_ms},
                    {"mean", out.empty() ? 0.0 : (sum / double(out.size()))}, {"norm_l2", std::sqrt(sq)}};
      if (ret_vals) {
        json arr = json::array();
        for (BF16 v : out) arr.push_back(host_dtype::bf16_to_float(v));
        reply["hidden_states"] = std::move(arr);
      }
      write_json(res, 200, reply, state.cors_origin);
    } catch (const std::exception& e) {
      write_json(res, 500, {{"error", e.what()}}, state.cors_origin);
    }
  });

  svr.Post("/v1/quantize", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    try {
      const json body = json::parse(req.body);
      const fs::path in_p = body.at("in").get<std::string>();
      const fs::path out_p = body.at("out").get<std::string>();
      const std::string fmt = body.value("format", "int8");
      const int gsz = body.value("group_size", 32);
      const QuantizeSummary s = quantize_checkpoint(in_p, out_p, fmt, gsz);
      write_json(res, 200,
                 {{"ok", true}, {"output", s.output.string()}, {"format", s.format},
                  {"quantized_tensors", s.quantized_tensors}, {"copied_tensors", s.copied_tensors},
                  {"input_bytes", s.input_bytes}, {"output_bytes", s.output_bytes}},
                 state.cors_origin);
    } catch (const std::exception& e) {
      write_json(res, 400, {{"error", e.what()}}, state.cors_origin);
    }
  });

  svr.Post("/free", [&](const httplib::Request& req, httplib::Response& res) {
    ++state.req_total;
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    std::lock_guard<std::mutex> lk(state.mu);
    state.free_vram();
    write_json(res, 200, {{"ok", true}, {"freed", true}}, state.cors_origin);
  });

  auto handle_direct_render = [&](const httplib::Request& req, httplib::Response& res, bool is_legacy) {
    ++state.req_total;
    if (is_legacy && !state.allow_legacy_render) {
      write_json(res, 404, {{"error", "legacy /render is disabled; pass --allow-legacy-render"}}, state.cors_origin);
      return;
    }
    if (is_legacy) res.set_header("Deprecation", "true");
    if (!check_auth(req, api_key)) { write_json(res, 401, {{"error", "unauthorized"}}, state.cors_origin); return; }
    try {
      const json body = json::parse(req.body);
      const fs::path ckpt = body.contains("checkpoint") ? parse::path_from_utf8(body["checkpoint"].get<std::string>())
                                                        : state.checkpoint;
      if (ckpt.empty()) {
        write_json(res, 400, {{"error", "pass 'checkpoint' or start serve with --checkpoint"}}, state.cors_origin);
        return;
      }
      const fs::path out_p = parse::path_from_utf8(body.value("output", "out.png"));
      const int w = body.value("width", 64), h = body.value("height", 64), f = body.value("frames", 1);
      const int st = body.value("steps", 4);
      const std::uint64_t sd = body.value("seed", std::uint64_t{0});
      const float cfg = body.value("cfg", 1.0f);
      double ms = 0.0;
      state.render_media(ckpt, w, h, f, st, sd, cfg, out_p, parse::ascii_lower(out_p.extension().string()), ms);
      write_json(res, 200,
                 {{"ok", true}, {"backend", "vulkan"}, {"output", out_p.string()}, {"width", w}, {"height", h},
                  {"frames", f}, {"steps", st}, {"seed", sd}, {"total_ms", ms}},
                 state.cors_origin);
    } catch (const std::exception& e) {
      write_json(res, 400, {{"error", e.what()}}, state.cors_origin);
    }
  };

  svr.Post("/v1/render", [&](const httplib::Request& req, httplib::Response& res) {
    handle_direct_render(req, res, false);
  });
  svr.Post("/render", [&](const httplib::Request& req, httplib::Response& res) {
    handle_direct_render(req, res, true);
  });

  g_active_server.store(&svr, std::memory_order_release);
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  int bound_port = port;
  if (port == 0) {
    bound_port = svr.bind_to_any_port(host);
    if (bound_port <= 0) {
      g_active_server.store(nullptr, std::memory_order_release);
      {
        std::lock_guard<std::mutex> lk(state.jobs_mu);
        state.stopping = true;
      }
      state.jobs_cv.notify_all();
      worker.join();
      throw std::runtime_error("serve: failed to bind " + host + ":0");
    }
  } else if (!svr.bind_to_port(host, port)) {
    g_active_server.store(nullptr, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(state.jobs_mu);
      state.stopping = true;
    }
    state.jobs_cv.notify_all();
    worker.join();
    throw std::runtime_error("serve: failed to bind " + host + ":" + std::to_string(port));
  }
  std::printf("tela serve (vulkan) listening on http://%s:%d\n", host.c_str(), bound_port);
  std::fflush(stdout);
  const bool ok = svr.listen_after_bind();
  g_active_server.store(nullptr, std::memory_order_release);
  state.draining.store(true);
  {
    std::lock_guard<std::mutex> lk(state.jobs_mu);
    state.stopping = true;
  }
  state.jobs_cv.notify_all();
  worker.join();
  return ok ? 0 : 1;
}
}

}
