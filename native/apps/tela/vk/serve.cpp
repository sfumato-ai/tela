#include "commands.h"
#include "preview.h"
#include "render_exec.h"

#include "core/dtype.h"
#include "core/fetch.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "engine/media.h"
#include "engine/preview_options.h"
#include "kernels/vk/ops.h"
#include "models/common/guidance_vk.h"
#include "models/common/sampler_vk.h"
#include "models/common/tokenizer.h"
#include "models/diffusion_vk.h"
#include "models/h3/audio_vae_vk.h"
#include "models/h3/av_latent.h"
#include "models/h3/tae_vk.h"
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
    "                  [--preview <auto|on|off|linear|vae|path>[:fps=<N>]]\n"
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

std::atomic<bool> g_stop_requested{false};

void handle_signal(int) noexcept {
  g_stop_requested.store(true, std::memory_order_relaxed);
}

std::string parse_http_preview_field(const json& body) {
  if (!body.contains("preview")) return {};
  std::string raw_prev;
  if (body["preview"].is_boolean()) {
    raw_prev = body["preview"].get<bool>() ? "on" : "off";
  } else if (body["preview"].is_string()) {
    raw_prev = std::string(parse::trim(body["preview"].get<std::string>()));
  } else {
    throw std::runtime_error("'preview' must be a string or boolean");
  }
  if (raw_prev.empty()) throw std::runtime_error("'preview' must not be empty");
  const engine::PreviewSpec ps = engine::parse_preview_spec("preview", raw_prev);
  if (ps.vae.mode == engine::PreviewVaeMode::explicit_path) {
    throw std::runtime_error(
        "preview must be off, linear, vae, auto, or on (file paths and URLs are not allowed over HTTP)");
  }
  return raw_prev;
}

bool has_parent_traversal(const fs::path& p) noexcept {
  for (const auto& part : p) {
    if (part == "..") return true;
  }
  return false;
}

fs::path find_serve_tokenizer_dir(const fs::path& explicit_dir, std::span<const parse::ModelRoot> roots) {
  auto is_tok = [](const fs::path& d) {
    std::error_code ec;
    return !d.empty() && fs::is_regular_file(d / "vocab.json", ec) && fs::is_regular_file(d / "merges.txt", ec);
  };
  if (is_tok(explicit_dir)) return explicit_dir;
  for (const auto& rt : roots) {
    const fs::path c = rt.dir / "text_encoders" / "qwen2-tokenizer";
    if (is_tok(c)) return c;
  }
#ifdef TELA_ASSETS_DIR
  const fs::path bundled = parse::path_from_utf8(TELA_ASSETS_DIR) / "qwen2-tokenizer";
  if (is_tok(bundled)) return bundled;
#endif
  return {};
}

fs::path find_serve_text_encoder(const fs::path& explicit_te, std::span<const parse::ModelRoot> roots) {
  if (!explicit_te.empty() && fs::is_regular_file(explicit_te)) return explicit_te;
  static constexpr std::array<std::string_view, 5> k_order = {
      "qwen3vl_32b_minimax_h3_int4.safetensors",
      "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
      "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
      "qwen3vl_32b_minimax_h3_nvfp4.safetensors",
      "qwen3vl_32b_minimax_h3_bf16.safetensors",
  };
  return parse::find_first_file(roots, "text_encoders", k_order);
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
  std::string preview_opt;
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
  engine::PreviewSpec default_preview{};

  std::unique_ptr<vk::Context> ctx;
  std::unique_ptr<vk_ops::Kernels> ops;
  std::unique_ptr<qwen3vl_vk::Encoder> encoder;
  std::vector<vk::DeviceInfo> cached_devices;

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

  void evict_expired_locked() {
    if (job_ttl_s <= 0) return;
    const std::int64_t now = unix_ts();
    std::vector<std::string> stale_jobs;
    for (const auto& [id, j] : jobs) {
      if ((j.status == "completed" || j.status == "failed") && j.completed_at > 0 && (now - j.completed_at) > job_ttl_s) {
        stale_jobs.push_back(id);
      }
    }
    for (const std::string& id : stale_jobs) {
      std::error_code ec;
      if (auto it = jobs.find(id); it != jobs.end()) {
        if (!it->second.output_path.empty()) fs::remove(it->second.output_path, ec);
        if (!it->second.preview_path.empty()) fs::remove(it->second.preview_path, ec);
        jobs.erase(it);
      }
      std::erase(job_order, id);
    }
    for (auto it = images.begin(); it != images.end();) {
      if (it->second.created > 0 && (now - it->second.created) > job_ttl_s) {
        std::error_code ec;
        if (!it->second.path.empty()) fs::remove(it->second.path, ec);
        it = images.erase(it);
      } else {
        ++it;
      }
    }
  }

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
    if (fetch::is_url(requested)) {
      throw std::runtime_error("remote URLs are not allowed in HTTP model fields");
    }
    const fs::path p = parse::path_from_utf8(requested);
    if (has_parent_traversal(p)) {
      throw std::runtime_error("path traversal ('..') is not allowed");
    }
    if (allow_local_paths && fs::is_regular_file(p)) return p;
    if (!allow_local_paths && (p.is_absolute() || p.has_parent_path() ||
                               requested.find('/') != std::string::npos ||
                               requested.find('\\') != std::string::npos)) {
      throw std::runtime_error("local filesystem paths require --allow-local-paths");
    }
    return parse::resolve_model(p, "diffusion_models", roots, "checkpoint", true, false);
  }

  void render_media(const fs::path& ckpt, const std::string& prompt, int w, int h, int frames, int steps,
                    std::uint64_t seed, float cfg, const fs::path& out_path, const std::string& out_ext,
                    double& out_ms, const fs::path* preview_out = nullptr,
                    const engine::PreviewSpec* preview_cfg = nullptr) {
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
      std::vector<float> text_cond;
      if (!prompt.empty()) {
        const fs::path te = find_serve_text_encoder(te_path, roots);
        if (te.empty()) {
          throw std::runtime_error("serve: H3 prompt encoding requires --text-encoder <qwen3vl_*.safetensors>");
        }
        const fs::path tok_dir = find_serve_tokenizer_dir(tokenizer_path, roots);
        if (tok_dir.empty()) {
          throw std::runtime_error("serve: H3 prompt encoding requires --tokenizer <qwen2-tokenizer>");
        }
        const text_encoder::Tokenizer tok(tok_dir, vk_render_helpers::h3_added_tokens());
        const std::vector<std::int32_t> ids = tok.encode(prompt);
        const auto enc = qwen3vl_vk::Encoder::load(*ctx, te, parse_weight_format(quant), group_size);
        const std::vector<BF16> hid = enc.encode(*ctx, *ops, ids);
        text_cond.resize(hid.size());
        for (std::size_t i = 0; i < hid.size(); ++i) text_cond[i] = host_dtype::bf16_to_float(hid[i]);
      }
      const auto dit = h3_vk::Dit::load(*ctx, ckpt);
      const int lc = dit.config().video_in / 4;
      const bool is_still_img =
          (out_ext == ".png" || out_ext == ".jpg" || out_ext == ".jpeg" || (out_ext == ".webp" && frames <= 1));
      const bool is_video_out = !is_still_img && out_ext != ".safetensors";
      const int h3_lat_t = (frames > 1 && !is_still_img)
                               ? vk_render_helpers::h3_latent_frames(vk_render_helpers::h3_round_up_frames(frames))
                               : 1;
      const int lh = std::max(2, (h / 16 / 2) * 2), lw = std::max(2, (w / 16 / 2) * 2);
      std::mt19937_64 rng(seed);
      std::normal_distribution<float> dist(0.0f, 1.0f);
      std::vector<float> lat(std::size_t(lc) * h3_lat_t * lh * lw);
      for (float& x : lat) x = dist(rng);
      std::vector<float> a_lat;
      vk_render_helpers::H3SampleConfig scfg;
      scfg.sigmas = h3_vk::build_video_sigmas(dit.config().pdd_sigmas, steps, h3_vk::k_default_shift_video);
      scfg.seed = seed;
      scfg.cfg_scale = cfg;
      std::optional<tae_vk::Decoder> srv_tae;
      const engine::PreviewSpec eff_prev = preview_cfg ? *preview_cfg : default_preview;
      if (preview_out && !preview_out->empty() && eff_prev.hud != engine::PreviewMode::off) {
        if (eff_prev.vae.mode != engine::PreviewVaeMode::off && lc == 24) {
          const bool required_tae = (eff_prev.vae.mode == engine::PreviewVaeMode::required ||
                                     eff_prev.vae.mode == engine::PreviewVaeMode::explicit_path);
          const fs::path tp = engine::resolve_preview_vae(eff_prev.vae, roots, required_tae, false);
          if (required_tae && (tp.empty() || !tae_vk::Decoder::is_taeh3_file(tp))) {
            throw std::runtime_error("serve: preview=vae TAEH3 checkpoint is missing or invalid");
          }
          if (!tp.empty() && tae_vk::Decoder::is_taeh3_file(tp)) {
            try {
              srv_tae.emplace(tae_vk::Decoder::load(*ctx, tp));
            } catch (...) {
              if (required_tae) throw;
              srv_tae.reset();
            }
          }
        }
        scfg.on_step_x0 = [&](int, int, const float* den, int vt, int vh, int vw, double) {
          if (!den || vt <= 0 || vh <= 0 || vw <= 0) return;
          std::vector<std::uint8_t> rgb;
          int pw = 0, ph = 0;
          if (srv_tae) {
            try {
              const auto vr = srv_tae->decode_video(*ctx, *ops, den, vt, vh, vw, eff_prev.vae.fps);
              if (!vr.rgb.empty() && vr.frame_count > 0) {
                const int mid = vr.frame_count / 2;
                const std::size_t fb = std::size_t(vr.width) * std::size_t(vr.height) * 3u;
                rgb.assign(vr.rgb.begin() + std::ptrdiff_t(std::size_t(mid) * fb),
                           vr.rgb.begin() + std::ptrdiff_t(std::size_t(mid + 1) * fb));
                pw = vr.width;
                ph = vr.height;
              }
            } catch (...) { srv_tae.reset(); }
          }
          if (rgb.empty() && lc == 24) {
            std::vector<float> z0(24u * std::size_t(vh) * std::size_t(vw));
            const std::size_t hw_l = std::size_t(vh) * std::size_t(vw);
            const std::size_t stride_c = std::size_t(vt) * hw_l;
            const std::size_t mid_off = std::size_t(vt / 2) * hw_l;
            for (int c = 0; c < 24; ++c) {
              std::copy_n(den + std::size_t(c) * stride_c + mid_off, hw_l, z0.data() + std::size_t(c) * hw_l);
            }
            rgb.resize(hw_l * 3u);
            cli::project_latent_rgb(z0.data(), vh, vw, rgb.data());
            pw = vw;
            ph = vh;
          }
          if (!rgb.empty() && pw > 0 && ph > 0) {
            tela_outputs p_out{};
            p_out.frames = rgb.data();
            p_out.frame_count = 1;
            p_out.width = pw;
            p_out.height = ph;
            fs::path tmp_p = *preview_out;
            tmp_p += ".tmp.png";
            engine::write_image(p_out, tmp_p);
            os::atomic_replace(tmp_p, *preview_out);
          }
        };
      }
      vk_render_helpers::run_h3_sampling_loop(*ctx, *ops, dit, lat, a_lat, text_cond, {}, h3_lat_t, lh, lw, 0, scfg);

      if (!vae_path.empty() && fs::is_regular_file(vae_path) && out_ext != ".safetensors") {
        Safetensors vst(vae_path);
        std::vector<std::uint8_t> rgb;
        int fw = 0, fh = 0, out_f = 1;
        if (h3_vae_vk::VideoConfig::matches(vst)) {
          const auto vdec = h3_vae_vk::VideoDecoder::load(*ctx, vae_path);
          fw = lw * vdec.config().patch_size;
          fh = lh * vdec.config().patch_size;
          out_f = is_video_out ? h3_vae_vk::VideoDecoder::output_frames(h3_lat_t, vdec.config().clip_length,
                                                                        vdec.config().token_drop,
                                                                        vdec.config().ratio_t)
                               : 1;
          rgb = vdec.decode_rgb24(*ctx, *ops, lat, is_video_out ? h3_lat_t : 1, lh, lw);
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
        if (is_video_out) engine::write_clip(tout, out_path, video_encode, 24.0);
        else engine::write_image(tout, out_path);
      } else {
        models::h3::av_latent::Data d;
        d.info.t = h3_lat_t;
        d.info.h = lh;
        d.info.w = lw;
        d.info.frames = (h3_lat_t == 1) ? 1 : ((h3_lat_t - 2) / 5) * 17 + 5;
        d.video = lat;
        models::h3::av_latent::write(out_path, d, "h3");
      }
      out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      ++renders_total;
      last_perf = {{"backend", "vulkan"}, {"family", "h3"}, {"total_ms", out_ms}};
      return;
    }
    throw std::runtime_error("serve: unsupported checkpoint family for media generation");
  }
};

bool require_allowed_local_path(const ServerState& state, const fs::path& p, httplib::Response& res) {
  if (!state.allow_local_paths) {
    write_json(res, 403, {{"error", {{"message", "local filesystem paths require --allow-local-paths"}}}},
               state.cors_origin);
    return false;
  }
  if (has_parent_traversal(p)) {
    write_json(res, 400, {{"error", {{"message", "path traversal ('..') is not allowed"}}}}, state.cors_origin);
    return false;
  }
  return true;
}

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
  engine::PreviewSpec default_preview{};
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
    } else if (key == "strict-fastpath") {
      if (parse::toggle(key, cur.opt(eq))) {
        throw std::runtime_error("serve: --strict-fastpath is not yet supported on the Vulkan backend");
      }
    } else if (key == "preview") {
      default_preview = engine::parse_preview_spec("preview", cur.opt(eq));
    } else if (key == "spark" || key == "spark-reblock-reuse" || key == "preload-codecs") {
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
  state.default_preview = default_preview;
  state.cached_devices = vk::enumerate_devices();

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
        state.evict_expired_locked();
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
        const engine::PreviewSpec jprev =
            snap.preview_opt.empty() ? state.default_preview : engine::parse_preview_spec("preview", snap.preview_opt);
        state.render_media(ckpt, snap.prompt, snap.width, snap.height, snap.frames, snap.steps, snap.seed, snap.cfg,
                           snap.output_path, ".mp4", ms, snap.preview_path.empty() ? nullptr : &snap.preview_path,
                           &jprev);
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
        state.evict_expired_locked();
      }
      state.jobs_cv.notify_all();
    }
  });
  struct WorkerGuard {
    ServerState& st;
    std::thread& th;
    ~WorkerGuard() {
      {
        std::lock_guard<std::mutex> lk(st.jobs_mu);
        st.stopping = true;
      }
      st.jobs_cv.notify_all();
      if (th.joinable()) th.join();
    }
  } worker_guard{state, worker};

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
    {
      std::lock_guard<std::mutex> lk(state.mu);
      if (state.ctx && state.ctx->valid()) {
        vram_free = state.ctx->memory_info().free_bytes;
      } else if (device >= 0 && std::size_t(device) < state.cached_devices.size()) {
        vram_free = state.cached_devices[std::size_t(device)].vram_free_bytes;
      }
    }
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
    json gpu = json::object();
    if (state.ctx && state.ctx->valid()) {
      const auto mem = state.ctx->memory_info();
      gpu = {{"ok", true}, {"name", state.ctx->info().name}, {"driver", state.ctx->info().driver_name},
             {"api_version", vk::format_api_version(state.ctx->info().api_version)},
             {"vram_free_mb", mem.free_bytes >> 20}, {"vram_total_mb", mem.total_bytes >> 20},
             {"coop_mat_fp16", state.ctx->info().has_coop_mat_fp16},
             {"coop_mat_int8", state.ctx->info().has_coop_mat_int8}};
    } else if (device >= 0 && std::size_t(device) < state.cached_devices.size()) {
      const auto& d = state.cached_devices[std::size_t(device)];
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
    for (const auto& d : state.cached_devices) {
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
          if (fk == "n") {
            int nv = 1;
            if (!vk_flags::read_integer(fv.content, nv)) throw std::runtime_error("invalid integer for 'n'");
            body["n"] = nv;
          } else {
            body[fk] = fv.content;
          }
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
      const std::string prompt = body.value("prompt", std::string{});
      const int steps = body.value("steps", 4);
      const std::uint64_t base_seed = body.value("seed", std::uint64_t{42});
      const float cfg = body.value("cfg", 1.0f);

      json data = json::array();
      for (int i = 0; i < n; ++i) {
        const std::string img_id = "img_" + std::to_string(state.id_seq.fetch_add(1));
        const fs::path out_p = state.work_dir / (img_id + ext);
        double ms = 0.0;
        state.render_media(ckpt, prompt, w, h, 1, steps, base_seed + std::uint64_t(i), cfg, out_p, ext, ms);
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
    int limit = 20;
    if (req.has_param("limit")) {
      int parsed_limit = 0;
      if (!vk_flags::read_integer(req.get_param_value("limit"), parsed_limit) || parsed_limit < 1) {
        write_json(res, 400, {{"error", {{"message", "invalid 'limit' query parameter"}}}}, state.cors_origin);
        return;
      }
      limit = std::clamp(parsed_limit, 1, 100);
    }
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
          if (fk == "frames") {
            int fv_int = 4;
            if (!vk_flags::read_integer(fv.content, fv_int)) throw std::runtime_error("invalid integer for 'frames'");
            body["frames"] = fv_int;
          } else {
            body[fk] = fv.content;
          }
        }
      }
      VideoJob job;
      job.id = "vid_" + std::to_string(state.id_seq.fetch_add(1));
      job.prompt = body.value("prompt", "");
      job.model = body.value("model", "");
      if (!job.model.empty()) (void)state.resolve_ckpt(job.model);
      job.preview_opt = parse_http_preview_field(body);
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
      job.preview_path = state.work_dir / (job.id + "_preview.png");
      {
        std::lock_guard<std::mutex> jlk(state.jobs_mu);
        state.evict_expired_locked();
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
    fs::path ppath;
    {
      std::lock_guard<std::mutex> jlk(state.jobs_mu);
      auto it = state.jobs.find(id);
      if (it == state.jobs.end() || it->second.status != "in_progress" || it->second.preview_path.empty()) {
        write_json(res, 404, {{"error", {{"message", "preview not available"}}}}, state.cors_origin);
        return;
      }
      ppath = it->second.preview_path;
    }
    std::error_code ec;
    if (!fs::is_regular_file(ppath, ec) || ec) {
      write_json(res, 404, {{"error", {{"message", "preview not available"}}}}, state.cors_origin);
      return;
    }
    std::ifstream in(ppath, std::ios::binary);
    if (!in) {
      write_json(res, 404, {{"error", {{"message", "preview not available"}}}}, state.cors_origin);
      return;
    }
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
      if (body.contains("preview")) job.preview_opt = parse_http_preview_field(body);
      job.created_at = unix_ts();
      job.completed_at = 0;
      job.output_path = state.work_dir / (job.id + ".mp4");
      job.preview_path = state.work_dir / (job.id + "_preview.png");
      {
        std::lock_guard<std::mutex> jlk(state.jobs_mu);
        state.evict_expired_locked();
        if (int(state.queue.size()) >= state.max_queue) {
          write_json(res, 429, {{"error", {{"message", "video queue is full"}}}}, state.cors_origin);
          return;
        }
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
    fs::path rm_path, rm_preview;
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
      rm_preview = it->second.preview_path;
      state.jobs.erase(it);
      std::erase(state.job_order, id);
      std::erase(state.queue, id);
    }
    std::error_code ec;
    if (!rm_path.empty()) fs::remove(rm_path, ec);
    if (!rm_preview.empty()) fs::remove(rm_preview, ec);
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

      fs::path ckpt = state.checkpoint;
      if (body.contains("checkpoint")) {
        ckpt = parse::path_from_utf8(body["checkpoint"].get<std::string>());
        if (!require_allowed_local_path(state, ckpt, res)) return;
      }
      if (ckpt.empty()) {
        write_json(res, 400, {{"error", "no checkpoint loaded; pass --checkpoint or JSON 'checkpoint'"}}, state.cors_origin);
        return;
      }
      std::lock_guard<std::mutex> lk(state.mu);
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
      const fs::path in_p = parse::path_from_utf8(body.at("in").get<std::string>());
      const fs::path out_p = parse::path_from_utf8(body.at("out").get<std::string>());
      if (!require_allowed_local_path(state, in_p, res)) return;
      if (!require_allowed_local_path(state, out_p, res)) return;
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
      fs::path ckpt = state.checkpoint;
      if (body.contains("checkpoint")) {
        ckpt = parse::path_from_utf8(body["checkpoint"].get<std::string>());
        if (!require_allowed_local_path(state, ckpt, res)) return;
      }
      if (ckpt.empty()) {
        write_json(res, 400, {{"error", "pass 'checkpoint' or start serve with --checkpoint"}}, state.cors_origin);
        return;
      }
      const fs::path out_p = parse::path_from_utf8(body.value("output", "out.png"));
      if (!require_allowed_local_path(state, out_p, res)) return;
      const std::string prompt = body.value("prompt", std::string{});
      const int w = body.value("width", 64), h = body.value("height", 64), f = body.value("frames", 1);
      const int st = body.value("steps", 4);
      const std::uint64_t sd = body.value("seed", std::uint64_t{0});
      const float cfg = body.value("cfg", 1.0f);
      double ms = 0.0;
      state.render_media(ckpt, prompt, w, h, f, st, sd, cfg, out_p, parse::ascii_lower(out_p.extension().string()), ms);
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

  g_stop_requested.store(false, std::memory_order_relaxed);
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  int bound_port = port;
  if (port == 0) {
    bound_port = svr.bind_to_any_port(host);
    if (bound_port <= 0) {
      throw std::runtime_error("serve: failed to bind " + host + ":0");
    }
  } else if (!svr.bind_to_port(host, port)) {
    throw std::runtime_error("serve: failed to bind " + host + ":" + std::to_string(port));
  }
  std::atomic<bool> listen_done{false};
  std::thread signal_watcher([&]() {
    while (!listen_done.load(std::memory_order_relaxed)) {
      if (g_stop_requested.load(std::memory_order_relaxed)) {
        state.draining.store(true);
        svr.stop();
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
  });
  struct WatcherGuard {
    std::atomic<bool>& done;
    std::thread& th;
    ~WatcherGuard() {
      done.store(true, std::memory_order_relaxed);
      if (th.joinable()) th.join();
    }
  } watcher_guard{listen_done, signal_watcher};
  std::printf("tela serve (vulkan) listening on http://%s:%d\n", host.c_str(), bound_port);
  std::fflush(stdout);
  const bool ok = svr.listen_after_bind();
  listen_done.store(true, std::memory_order_relaxed);
  state.draining.store(true);
  return ok ? 0 : 1;
}
}

}
