#include "cli.h"
#include "serve.h"

#include "engine/options.h"
#include "engine/pipeline.h"

#include <cuda_runtime.h>
#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace h3::cli {

bool has_header_crlf(std::string_view value) noexcept {
  return value.find('\r') != std::string_view::npos || value.find('\n') != std::string_view::npos;
}

std::pair<std::string, int> parse_listen_addr(std::string_view addr) {
  if (addr.empty()) usage("--listen requires <host:port>");
  std::string host;
  std::string_view port_sv;
  if (addr.front() == '[') {
    const std::size_t close = addr.find(']');
    if (close == std::string_view::npos || close + 2 > addr.size() || addr[close + 1] != ':')
      usage("--listen IPv6 address must be [host]:port");
    host = std::string(addr.substr(1, close - 1)), port_sv = addr.substr(close + 2);
  } else {
    const std::size_t colon = addr.rfind(':');
    if (colon == std::string_view::npos) usage("--listen requires <host:port>");
    host = std::string(addr.substr(0, colon)), port_sv = addr.substr(colon + 1);
  }
  if (host.empty()) host = "0.0.0.0";
  int port = 0;
  if (!read_integer(port_sv, port) || port < 0 || port > 65535) usage("--listen port must be in 0..65535");
  return {std::move(host), port};
}

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr std::size_t k_stream_chunk_bytes = 64u << 10;

std::atomic<bool> g_stop{false};
static_assert(std::atomic<bool>::is_always_lock_free);

void handle_signal(int) { g_stop.store(true, std::memory_order_release); }
double since_ms(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

bool keys_match(std::string_view presented, std::string_view expected) noexcept {
  volatile unsigned char diff = (presented.size() == expected.size()) ? 0 : 1;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const unsigned char e = static_cast<unsigned char>(expected[i]);
    const unsigned char p = i < presented.size() ? static_cast<unsigned char>(presented[i]) : e;
    diff = static_cast<unsigned char>(diff | static_cast<unsigned char>(p ^ e));
  }
  return diff == 0;
}

std::string_view presented_key(std::string_view x_api_key, std::string_view authorization) noexcept {
  const std::string_view direct = parse::trim(x_api_key);
  if (!direct.empty()) return direct;
  const std::string_view auth = parse::trim(authorization);
  static constexpr std::string_view k_scheme = "bearer";
  if (auth.size() <= k_scheme.size()) return {};
  for (std::size_t i = 0; i < k_scheme.size(); ++i)
    if (static_cast<char>(std::tolower(static_cast<unsigned char>(auth[i]))) != k_scheme[i]) return {};
  const std::string_view rest = auth.substr(k_scheme.size());
  return (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t')) ? parse::trim(rest) : std::string_view{};
}

bool route_needs_auth(std::string_view path) noexcept {
  return path.starts_with("/v1/") || path == "/free" || path == "/render";
}

nlohmann::json openai_error(int status, const std::string& message, std::optional<std::string> param = std::nullopt,
                            std::optional<std::string> code = std::nullopt) {
  const char* type = status == 401 ? "authentication_error" : status == 429 ? "rate_limit_error"
                     : status == 503 ? "service_unavailable_error" : status >= 500 ? "server_error" : "invalid_request_error";
  const char* def_code = status == 401 ? "invalid_api_key" : status == 404 ? "not_found" : status == 405 ? "method_not_allowed"
                         : status == 409 ? "conflict" : status == 413 ? "payload_too_large" : status == 429 ? "rate_limit_exceeded"
                         : status == 503 ? "service_unavailable" : status >= 500 ? "server_error" : "invalid_request";
  return {{"error", {{"message", message}, {"type", type},
                     {"param", param ? nlohmann::json(*param) : nlohmann::json(nullptr)},
                     {"code", code ? nlohmann::json(*code) : nlohmann::json(def_code)}}}};
}

void send_json(httplib::Response& res, int status, const nlohmann::json& body) {
  res.status = status;
  res.set_content(body.dump(), "application/json");
}

nlohmann::json parse_json_object(std::string_view body) {
  nlohmann::json j;
  try { j = nlohmann::json::parse(body); }
  catch (const std::exception& e) { throw BadRequest(std::string("invalid JSON: ") + e.what()); }
  if (!j.is_object()) throw BadRequest("JSON body must be an object");
  return j;
}

std::string format_seconds_str(double sec) {
  if (!(sec > 0.0)) return "0";
  const double rounded = std::round(sec);
  return std::abs(sec - rounded) < 0.05 ? std::to_string(static_cast<long long>(rounded)) : std::format("{:.2f}", sec);
}

struct ArtifactFile {
  fs::path path;
  std::uint64_t bytes = 0;
  ArtifactFile() = default;
  explicit ArtifactFile(fs::path p, std::uint64_t sz = 0) : path(std::move(p)), bytes(sz) {}
  ~ArtifactFile() noexcept { if (!path.empty()) { std::error_code ec; fs::remove(path, ec); } }
  ArtifactFile(const ArtifactFile&) = delete;
  ArtifactFile& operator=(const ArtifactFile&) = delete;
};

void stream_artifact(httplib::Response& res, std::shared_ptr<ArtifactFile> file, const std::string& content_type,
                     const std::string& disposition_name = {}) {
  auto stream = std::make_shared<std::ifstream>(file->path, std::ios::binary);
  if (!*stream) { send_json(res, 404, openai_error(404, "artifact file missing")); return; }
  stream->seekg(0, std::ios::end);
  const auto end_pos = stream->tellg();
  if (end_pos < 0) { send_json(res, 404, openai_error(404, "artifact file unreadable")); return; }
  stream->seekg(0, std::ios::beg);
  if (!disposition_name.empty() && !has_header_crlf(disposition_name) &&
      disposition_name.find('"') == std::string::npos && disposition_name.find('\\') == std::string::npos)
    res.set_header("Content-Disposition", "inline; filename=\"" + disposition_name + "\"");
  res.status = 200;
  res.set_content_provider(
      static_cast<std::size_t>(end_pos), content_type,
      [file = std::move(file), stream = std::move(stream)](std::size_t offset, std::size_t length, httplib::DataSink& sink) {
        (void)file;
        std::vector<char> buf(std::min<std::size_t>(length, k_stream_chunk_bytes));
        stream->seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        for (std::size_t rem = length; rem > 0;) {
          stream->read(buf.data(), static_cast<std::streamsize>(std::min<std::size_t>(rem, buf.size())));
          const std::size_t got = static_cast<std::size_t>(stream->gcount());
          if (got == 0 || !sink.write(buf.data(), got)) return false;
          rem -= got;
        }
        return true;
      });
}

enum class VideoJobStatus : std::uint8_t { queued, in_progress, completed, failed };

const char* status_text(VideoJobStatus st) noexcept {
  static constexpr const char* k_names[] = {"queued", "in_progress", "completed", "failed"};
  return k_names[static_cast<std::size_t>(st)];
}

struct VideoRecord {
  std::string id, model, size_label;
  VideoJobStatus status = VideoJobStatus::queued;
  int progress = 0;
  std::uint64_t version = 0;
  std::int64_t created_at = 0;
  std::optional<std::int64_t> completed_at, expires_at;
  std::optional<std::string> remixed_from_video_id, error;
  Clock::time_point started_tp{}, ended_tp{};
  bool has_started = false, has_ended = false, cancelled = false;
  RenderSpec spec;
  std::optional<RenderResult> result;
  std::shared_ptr<ArtifactFile> artifact;
  fs::path output_path;
  ScopedTempFiles temp_inputs;
};

struct ImageArtifact { std::shared_ptr<ArtifactFile> file; std::string content_type; };

bool is_openai_ignored_image_key(std::string_view key) noexcept {
  return key == "quality" || key == "background" || key == "style" || key == "user" || key == "partial-images" ||
         key == "input-fidelity" || key == "moderation";
}

std::string safe_url_base(const httplib::Request& req) {
  std::string proto = ascii_lower(parse::trim(req.get_header_value("X-Forwarded-Proto")));
  if (const std::size_t comma = proto.find(','); comma != std::string::npos) proto.erase(comma);
  if (has_header_crlf(proto)) throw BadRequest("invalid X-Forwarded-Proto header", "X-Forwarded-Proto");
  if (proto != "http" && proto != "https") proto = "http";
  std::string host = std::string(parse::trim(req.get_header_value("Host")));
  if (has_header_crlf(host)) throw BadRequest("invalid Host header", "Host");
  return proto + "://" + (host.empty() ? std::string("127.0.0.1") : host);
}

std::string read_file_bytes(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot read generated output: " + path.string());
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::pair<std::uint64_t, std::uint64_t> query_vram_mb(int device) {
  std::size_t free_b = 0, total_b = 0;
  if (cudaSetDevice(device) != cudaSuccess || cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    (void)cudaGetLastError();
    return {0, 0};
  }
  return {free_b >> 20, total_b >> 20};
}

struct ServerState {
  h3_engine* engine = nullptr;
  std::atomic<h3_engine*> cancel_engine{nullptr};
  int device = 0;
  engine::VideoEncodeOptions video_encode{};
  ServeOptionPolicy policy;
  std::vector<parse::ModelRoot> model_roots;
  std::vector<std::string> last_options;
  std::mutex render_mu;
};

struct RelayCtx { const ProgressFn* on_progress = nullptr; int last_pct = 0; };

void relay_progress(void* raw, const h3_progress_event* ev) {
  auto* ctx = static_cast<RelayCtx*>(raw);
  if (!ctx || !ev || !ctx->on_progress || !*ctx->on_progress) return;
  int pct = ctx->last_pct;
  switch (ev->stage) {
    case H3_STAGE_ENCODE_START: pct = 5; break;
    case H3_STAGE_ENCODE_DONE: pct = 15; break;
    case H3_STAGE_SAMPLE_START: pct = 18; break;
    case H3_STAGE_BLOCK:
      if (ev->steps > 0 && ev->blocks > 0)
        pct = 18 + int(std::clamp((double(ev->step) + double(ev->block) / ev->blocks) / ev->steps, 0.0, 1.0) * 67.0);
      break;
    case H3_STAGE_STEP_X0:
      if (ev->steps > 0) pct = 18 + int(std::clamp(double(ev->step + 1) / ev->steps, 0.0, 1.0) * 67.0);
      break;
    case H3_STAGE_DECODE_START: pct = 86; break;
    case H3_STAGE_DECODE_DONE: pct = 95; break;
    case H3_STAGE_DONE: pct = 99; break;
    default: break;
  }
  if (pct > ctx->last_pct) { ctx->last_pct = pct; (*ctx->on_progress)(pct); }
}

RenderResult execute_render(ServerState& st, const RenderSpec& job, const ProgressFn& on_progress) {
  const auto t0 = Clock::now();
  const RefBundle refs = parse_refs(job.refs);
  check_audio_ref_mode(refs.audios.size(), job.options);
  const LoadedRefs media = load_render_refs(refs, job.frames);

  const std::string req_model = !job.model.empty() ? job.model : find_option_value(job.options, "checkpoint");
  std::string resolved_ckpt = st.policy.startup_checkpoint, target_family = st.policy.startup_family;
  if (!req_model.empty() && ascii_lower(req_model) != "default" && ascii_lower(req_model) != "tela") {
    const fs::path ckpt_path = parse::resolve_model(req_model, "diffusion_models", st.model_roots, "checkpoint");
    resolved_ckpt = ckpt_path.string();
    if (auto p = probe_cached(ckpt_path); p && p->family)
      target_family = p->spec.family ? std::string(p->spec.family) : std::string(p->family->name);
  }
  const std::vector<std::string> eff = build_effective_options(st.policy, resolved_ckpt, target_family, job.options);
  engine::VideoEncodeOptions encode = st.video_encode;
  if (job.has_crf) encode.crf = job.video_encode.crf;
  if (!job.video_encode.pix_fmt.empty()) encode.pix_fmt = job.video_encode.pix_fmt;
  engine::validate_video_encode(encode);

  std::lock_guard<std::mutex> lk(st.render_mu);
  if (!st.engine) throw std::runtime_error("engine is not loaded");
  if (eff != st.last_options) {
    std::vector<std::string> reset_opts{"reset=on"};
    reset_opts.insert(reset_opts.end(), eff.begin(), eff.end());
    std::vector<const char*> ptrs;
    for (const std::string& o : reset_opts) ptrs.push_back(o.c_str());
    if (h3_set(st.engine, ptrs.data(), int(ptrs.size()))) { st.last_options.clear(); throw std::runtime_error(h3_error(st.engine)); }
    st.last_options = eff;
  }

  const h3_inputs inputs = build_inputs(media.guide_views, media.sheet_views, media.audio_views, job.prompt,
                                        job.width, job.height, job.frames, job.seed ? job.seed : random_seed(),
                                        job.prompt_neg, job.cfg);
  RelayCtx rctx{on_progress ? &on_progress : nullptr, 0};
  if (on_progress) h3_set_progress(st.engine, &relay_progress, &rctx);
  struct Detach { h3_engine* eng; ~Detach() { h3_set_progress(eng, nullptr, nullptr); } } detach{st.engine};

  h3_outputs out{};
  if (h3_render(st.engine, &inputs, &out)) throw std::runtime_error(h3_error(st.engine));
  h3_output_spec ospec{};
  h3_get_output_spec(st.engine, &ospec);
  const auto io0 = Clock::now();
  write_output_media(out, job.out, encode, ospec.fps > 0.f ? double(ospec.fps) : double(k_default_video_fps));
  double dit_ms = 0.0;
  for (int i = 0; i < out.steps; ++i) dit_ms += out.step_ms[i];
  return RenderResult{job.out, since_ms(t0), dit_ms, out.encode_ms, out.pack_ms, out.restore_ms, out.sample_ms,
                      out.decode_ms, since_ms(io0), out.is_cache_hit != 0, out.frame_count, out.width, out.height,
                      out.audio_samples, out.audio_rate};
}

}

struct HttpServer::Impl {
  RenderBackend backend;
  std::string bind_host;
  int bound_port = 0, max_workers = 32;
  fs::path work_dir;
  bool owns_work_dir = false;

  httplib::Server http;
  std::mutex stop_mu;
  std::condition_variable stop_cv;
  bool stopped = false;
  std::thread listen_thread;

  std::atomic<bool> ready{true}, draining{false};
  std::atomic<std::uint64_t> seq{0}, renders{0}, requests_total{0};

  std::mutex jobs_mu;
  std::condition_variable jobs_cv, events_cv;
  bool worker_stop = false;
  std::map<std::string, std::shared_ptr<VideoRecord>> jobs;
  std::deque<std::string> job_order, queue;
  std::thread worker;

  std::mutex img_mu;
  std::map<std::string, ImageArtifact> images;
  std::deque<std::string> image_order;

  Impl(RenderBackend b, std::string h, int p, int workers)
      : backend(std::move(b)), bind_host(std::move(h)), max_workers(std::max(2, workers)) {
    if (has_header_crlf(backend.cors_origin))
      throw BadRequest("cors_origin must not contain CR or LF characters", "cors_origin");
    ready.store(backend.initially_ready, std::memory_order_release);
    if (backend.work_dir.empty()) {
      work_dir = fs::temp_directory_path() / ("tela_serve_" + std::to_string(os::process_id()) + "_" + std::to_string(random_seed()));
      owns_work_dir = true;
    } else work_dir = backend.work_dir;
    fs::create_directories(work_dir);

    // Pre-warm libstdc++ classic locale ctype cache on main thread to avoid TSan race in httplib workers.
    (void)std::use_facet<std::ctype<char>>(std::locale::classic()).narrow('A', 0);

    http.new_task_queue = [w = max_workers] { return new httplib::ThreadPool(static_cast<std::size_t>(w)); };
    http.set_payload_max_length(std::max<std::size_t>(1, backend.max_body_mb) << 20);
    http.set_read_timeout(30, 0);
    http.set_write_timeout(300, 0);
    http.set_keep_alive_timeout(15);
    http.set_keep_alive_max_count(100);
    register_routes();

    if (p == 0) {
      bound_port = http.bind_to_any_port(bind_host);
      if (bound_port <= 0) throw std::runtime_error("serve: failed to bind " + bind_host + ":0");
    } else {
      if (!http.bind_to_port(bind_host, p)) throw std::runtime_error("serve: failed to bind " + bind_host + ":" + std::to_string(p));
      bound_port = p;
    }
    worker = std::thread([this] { run_video_worker(); });
  }

  ~Impl() noexcept { stop(); }

  std::vector<parse::ModelRoot> active_roots() const {
    if (!backend.model_roots.empty()) return backend.model_roots;
    if (backend.models_dir.empty()) return {};
    return {parse::ModelRoot{backend.models_dir, "explicit"}};
  }

  std::string next_id(const char* prefix) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%s_%08llu_%08x", prefix,
                  static_cast<unsigned long long>(seq.fetch_add(1, std::memory_order_relaxed) + 1),
                  static_cast<unsigned>(random_seed()));
    return buf;
  }

  void apply_cors(httplib::Response& res) const {
    if (backend.cors_origin.empty()) return;
    res.set_header("Access-Control-Allow-Origin", backend.cors_origin);
    res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Authorization, Content-Type, X-API-Key, X-Request-Id");
    res.set_header("Access-Control-Max-Age", "86400");
  }

  bool attach_request_id(const httplib::Request& req, httplib::Response& res, std::string& req_id) {
    const std::string incoming = req.get_header_value("X-Request-Id");
    if (!incoming.empty() && has_header_crlf(incoming)) {
      send_json(res, 400, openai_error(400, "invalid X-Request-Id header", "X-Request-Id"));
      return false;
    }
    req_id = incoming.empty() ? next_id("req") : incoming;
    res.set_header("X-Request-Id", req_id);
    return true;
  }

  bool authorize(const httplib::Request& req, httplib::Response& res, std::string_view path) const {
    if (backend.api_key.empty() || !route_needs_auth(path)) return true;
    if (keys_match(presented_key(req.get_header_value("x-api-key"), req.get_header_value("Authorization")), backend.api_key))
      return true;
    res.set_header("WWW-Authenticate", "Bearer");
    send_json(res, 401, openai_error(401, "missing or invalid API key", std::nullopt, "invalid_api_key"));
    return false;
  }

  const engine::Family* resolve_family_for(std::string_view model) const {
    if (backend.resolve_family)
      if (const engine::Family* f = backend.resolve_family(model)) return f;
    if (const engine::Family* f = probe_family_in_roots(model, active_roots())) return f;
    const auto fams = engine::families();
    return fams.empty() ? nullptr : &fams[0];
  }

  std::string resolve_verified_model(std::string_view requested, const engine::Family** out_family = nullptr,
                                     std::optional<engine::ModelSpec>* out_spec = nullptr) const {
    const auto roots = active_roots();
    if (requested.empty()) {
      if (out_family) *out_family = resolve_family_for(backend.default_model);
      if (out_spec && backend.resolve_spec) *out_spec = backend.resolve_spec({});
      return {};
    }
    validate_model_id(requested);
    const std::string low = ascii_lower(requested);
    if (low == "default" || low == "tela" || requested == backend.default_model ||
        (std::string(requested) + ".safetensors") == backend.default_model) {
      if (out_family) *out_family = resolve_family_for(backend.default_model);
      if (out_spec && backend.resolve_spec) *out_spec = backend.resolve_spec(backend.default_model);
      return backend.default_model;
    }
    const nlohmann::json catalog = backend.list_models ? backend.list_models() : scan_diffusion_models(roots, backend.default_model);
    const auto hit = find_model_entry(catalog, requested);
    if (!hit) throw BadRequest("model not found: " + std::string(requested), "model", 404, "model_not_found");
    const std::string id = (*hit)["id"].get<std::string>();
    if (out_family) *out_family = resolve_family_for(id);
    if (out_spec) *out_spec = backend.resolve_spec ? backend.resolve_spec(id) : probe_model_in_roots(id, roots);
    return id;
  }

  static std::string take_json_geometry_dim(nlohmann::json& j, const char* key) {
    const auto& v = j[key];
    std::string out;
    if (v.is_string()) out = v.get<std::string>();
    else if (v.is_number_integer()) out = std::to_string(v.get<std::int64_t>());
    else if (v.is_number_unsigned()) out = std::to_string(v.get<std::uint64_t>());
    else throw BadRequest("'" + std::string(key) + "' must be a positive integer", key);
    j.erase(key);
    return out;
  }

  static void apply_http_geometry(RenderSpec& spec, const std::optional<std::string>& size_val,
                                  const std::optional<std::string>& width_val,
                                  const std::optional<std::string>& height_val, const engine::Family* family,
                                  const MediaResolver& resolver) {
    if (size_val) apply_spec_field(spec, "size", *size_val, SpecPolicy::http_upload, family, &resolver);
    if (width_val.has_value() != height_val.has_value()) {
      const char* param = width_val ? "width" : "height";
      const char* missing = width_val ? "height" : "width";
      throw BadRequest("'" + std::string(param) + "' requires '" + missing + "'", param);
    }
    if (width_val && height_val) {
      apply_spec_field(spec, "width", *width_val, SpecPolicy::http_upload, family, &resolver);
      apply_spec_field(spec, "height", *height_val, SpecPolicy::http_upload, family, &resolver);
      spec.size = std::to_string(spec.width) + "x" + std::to_string(spec.height);
      spec.options.erase(std::remove_if(spec.options.begin(), spec.options.end(), [](const std::string& o) {
                           return parse::split_pair(o, true).key == "megapixels";
                         }),
                         spec.options.end());
    }
  }

  void extract_json_geometry(nlohmann::json& j, std::optional<std::string>& size_val,
                             std::optional<std::string>& width_val, std::optional<std::string>& height_val) const {
    if (j.contains("size") && !j["size"].is_null()) {
      if (!j["size"].is_string()) throw BadRequest("'size' must be a string", "size");
      size_val = j["size"].get<std::string>();
      j.erase("size");
    }
    if (j.contains("width") && !j["width"].is_null()) width_val = take_json_geometry_dim(j, "width");
    if (j.contains("height") && !j["height"].is_null()) height_val = take_json_geometry_dim(j, "height");
  }

  void apply_multipart_options(RenderSpec& spec, std::string_view raw, const engine::Family* family,
                               const MediaResolver& resolver) const {
    const std::string_view trimmed = parse::trim(raw);
    auto push_pair = [&](std::string_view pair) {
      const auto [k, v, has_eq] = parse::split_pair(pair, true);
      if (k.empty() || !has_eq) throw BadRequest("option entry must have key=value form", "options");
      apply_spec_field(spec, k, v, SpecPolicy::http_upload, family, &resolver, false, "options");
    };
    if (trimmed.starts_with("[")) {
      nlohmann::json arr;
      try { arr = nlohmann::json::parse(trimmed); }
      catch (const std::exception& e) { throw BadRequest(std::string("invalid JSON in 'options': ") + e.what(), "options"); }
      if (!arr.is_array()) throw BadRequest("'options' must be an array of strings", "options");
      for (const auto& item : arr) {
        if (!item.is_string()) throw BadRequest("'options' entries must be strings", "options");
        push_pair(item.get<std::string>());
      }
      return;
    }
    push_pair(trimmed);
  }

  void wire_edit_canvas_and_mask(RenderSpec& spec, std::string mask_path, ScopedTempFiles& temps, const engine::Family* family) {
    if (mask_path.empty()) return;
    const fs::path converted = work_dir / ("mask_alpha_" + std::to_string(seq.fetch_add(1, std::memory_order_relaxed) + 1) +
                                           "_" + std::to_string(random_seed()) + ".png");
    if (engine::convert_openai_rgba_mask(mask_path, converted)) {
      temps.paths.push_back(converted);
      mask_path = converted.string();
    }
    const engine::OptionDef* canvas_def = find_known_role(engine::OptionRole::edit_canvas, family);
    const engine::OptionDef* mask_def = find_known_role(engine::OptionRole::edit_mask, family);
    if (!canvas_def || !mask_def) throw BadRequest("edit mask unsupported by active model family", "mask");
    if (!has_option_key(spec.options, canvas_def->key) && !spec.refs.empty()) {
      spec.options.push_back(std::string(canvas_def->key) + "=" + parse_ref_spec(spec.refs.front()).path.string());
      spec.refs.erase(spec.refs.begin());
    }
    spec.options.push_back(std::string(mask_def->key) + "=" + mask_path);
  }

  MediaResolver make_resolver(ScopedTempFiles& temps, bool force_local = false) {
    return {force_local ? SpecPolicy::local_fs : SpecPolicy::http_upload, work_dir, &temps, &seq,
            force_local || backend.allow_local_paths};
  }

  void check_serving_ready() const {
    if (draining.load(std::memory_order_acquire))
      throw BadRequest("server is shutting down", std::nullopt, 503, "service_unavailable");
    if (!ready.load(std::memory_order_acquire))
      throw BadRequest("server is still loading weights", std::nullopt, 503, "service_unavailable");
  }

  std::pair<int, int> count_jobs() {
    int queued = 0, running = 0;
    std::lock_guard<std::mutex> lk(jobs_mu);
    for (const auto& [_, rec] : jobs) {
      if (rec->status == VideoJobStatus::queued) ++queued;
      else if (rec->status == VideoJobStatus::in_progress) ++running;
    }
    return {queued, running};
  }

  void handle_readyz(httplib::Response& res) {
    const bool ok = ready.load(std::memory_order_acquire) && !draining.load(std::memory_order_acquire);
    if (!ok) res.set_header("Retry-After", "2");
    send_json(res, ok ? 200 : 503,
              {{"status", ok ? "ok" : (draining.load(std::memory_order_acquire) ? "draining" : "loading")}, {"ready", ok}});
  }

  void handle_health(httplib::Response& res) {
    const auto [free_mb, total_mb] = backend.vram_mb ? backend.vram_mb() : std::pair<std::uint64_t, std::uint64_t>{0, 0};
    const auto [queued, running] = count_jobs();
    const bool is_r = ready.load(std::memory_order_acquire) && !draining.load(std::memory_order_acquire);
    send_json(res, 200,
              {{"status", is_r ? "ok" : (draining.load(std::memory_order_acquire) ? "draining" : "loading")},
               {"ok", true}, {"ready", is_r}, {"version", H3_VERSION}, {"abi_version", h3_abi_version()},
               {"gpu", backend.gpu_name}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb},
               {"preload_codecs", backend.preload_codecs}, {"renders", renders.load(std::memory_order_relaxed)},
               {"jobs_queued", queued}, {"jobs_in_progress", running}});
  }

  void handle_metrics(httplib::Response& res) {
    const auto [free_mb, total_mb] = backend.vram_mb ? backend.vram_mb() : std::pair<std::uint64_t, std::uint64_t>{0, 0};
    (void)total_mb;
    const auto [queued, active] = count_jobs();
    const int r = (ready.load(std::memory_order_acquire) && !draining.load(std::memory_order_acquire)) ? 1 : 0;
    res.status = 200;
    res.set_content(std::format(
                        "# TYPE tela_ready gauge\ntela_ready {}\n# TYPE tela_jobs_queued gauge\ntela_jobs_queued {}\n"
                        "# TYPE tela_jobs_active gauge\ntela_jobs_active {}\n# TYPE tela_requests_total counter\ntela_requests_total {}\n"
                        "# TYPE tela_renders_total counter\ntela_renders_total {}\n# TYPE tela_vram_free_bytes gauge\ntela_vram_free_bytes {}\n",
                        r, queued, active, requests_total.load(std::memory_order_relaxed),
                        renders.load(std::memory_order_relaxed), free_mb << 20),
                    "text/plain; version=0.0.4; charset=utf-8");
  }

  void handle_models(httplib::Response& res, std::string_view id_suffix) {
    const nlohmann::json list = backend.list_models ? backend.list_models() : scan_diffusion_models(active_roots(), backend.default_model);
    if (id_suffix.empty()) { send_json(res, 200, list); return; }
    if (const auto hit = find_model_entry(list, id_suffix)) { send_json(res, 200, *hit); return; }
    send_json(res, 404, openai_error(404, "model not found: " + std::string(id_suffix), "model", "model_not_found"));
  }

  void handle_image(const httplib::Request& req, httplib::Response& res, bool is_edit) {
    check_serving_ready();
    ScopedTempFiles temps;
    const MediaResolver resolver = make_resolver(temps);
    RenderSpec spec;
    std::string response_format = "b64_json", output_format = "png", mask_path;
    const engine::Family* family = nullptr;

    std::optional<std::string> size_val, width_val, height_val;
    if (req.is_multipart_form_data()) {
      if (!is_edit) throw BadRequest("multipart/form-data is only supported on /v1/images/edits");
      spec.model = req.form.has_field("model") ? resolve_verified_model(req.form.get_field("model"), &family)
                                               : (family = resolve_family_for(backend.default_model), std::string{});
      bool has_prompt = false;
      for (const auto& [k, field] : req.form.fields) {
        const std::string norm = ascii_lower(k);
        if (norm == "model" || is_openai_ignored_image_key(norm)) continue;
        if (norm == "prompt") { apply_spec_field(spec, "prompt", field.content, SpecPolicy::http_upload, family, &resolver); has_prompt = true; }
        else if (norm == "size") size_val = field.content;
        else if (norm == "width") width_val = field.content;
        else if (norm == "height") height_val = field.content;
        else if (norm == "n") { int n = 0; if (!read_integer(field.content, n) || n != 1) throw BadRequest("only n=1 is supported", "n"); }
        else if (norm == "response_format") response_format = ascii_lower(field.content);
        else if (norm == "output_format") output_format = ascii_lower(field.content);
        else if (norm == "output_compression") { int c = 0; if (!read_integer(field.content, c) || c < 0 || c > 100) throw BadRequest("'output_compression' must be in 0..100", "output_compression"); }
        else if (norm == "stream") { if (parse::toggle("stream", ascii_lower(field.content))) throw BadRequest("stream=true is not supported", "stream"); }
        else if (norm == "image" || norm == "image[]" || norm == "images") spec.refs.push_back(resolver.resolve_media("image", field.content, ".png"));
        else if (norm == "mask") mask_path = resolver.resolve_media("mask", field.content, ".png");
        else if (norm == "options" || norm == "options[]") apply_multipart_options(spec, field.content, family, resolver);
        else apply_spec_field(spec, k, field.content, SpecPolicy::http_upload, family, &resolver);
      }
      if (!has_prompt) throw BadRequest("missing required field 'prompt'", "prompt");
      apply_http_geometry(spec, size_val, width_val, height_val, family, resolver);
      for (const auto& [k, f] : req.form.files) {
        const std::string norm = ascii_lower(k);
        const std::string saved = resolver.materialize_upload(k, f.content, f.filename, f.content_type, ".png");
        if (norm == "image" || norm == "image[]" || norm == "images" || norm == "ref" || norm == "refs") spec.refs.push_back(saved);
        else if (norm == "mask") mask_path = saved;
        else apply_spec_field(spec, k, saved, SpecPolicy::http_upload, family, &resolver, true);
      }
      if (spec.refs.empty()) throw BadRequest("missing required 'image' file upload", "image");
    } else {
      nlohmann::json j = parse_json_object(req.body);
      if (j.contains("model") && !j["model"].is_null()) {
        if (!j["model"].is_string()) throw BadRequest("'model' must be a string", "model");
        spec.model = resolve_verified_model(j["model"].get<std::string>(), &family);
        j.erase("model");
      } else family = resolve_family_for(backend.default_model);

      auto take_str = [&](const char* k, std::string& dst) {
        if (!j.contains(k) || j[k].is_null()) return;
        if (!j[k].is_string()) throw BadRequest("'" + std::string(k) + "' must be a string", k);
        dst = ascii_lower(j[k].get<std::string>());
        j.erase(k);
      };
      if (j.contains("n") && !j["n"].is_null()) {
        if (!j["n"].is_number_integer() || j["n"].get<int>() != 1) throw BadRequest("only n=1 is supported", "n");
        j.erase("n");
      }
      if (j.contains("stream") && !j["stream"].is_null()) {
        if (!j["stream"].is_boolean() || j["stream"].get<bool>()) throw BadRequest("stream=true is not supported", "stream");
        j.erase("stream");
      }
      if (j.contains("output_compression") && !j["output_compression"].is_null()) {
        if (!j["output_compression"].is_number_integer() || j["output_compression"].get<int>() < 0 || j["output_compression"].get<int>() > 100)
          throw BadRequest("'output_compression' must be in 0..100", "output_compression");
        j.erase("output_compression");
      }
      take_str("response_format", response_format);
      take_str("output_format", output_format);
      for (const char* k : {"quality", "background", "style", "user", "partial_images", "input_fidelity", "moderation"}) j.erase(k);
      if (is_edit) {
        for (const char* field : {"image", "images"}) {
          if (!j.contains(field) || j[field].is_null()) continue;
          const auto& v = j[field];
          if (v.is_string()) spec.refs.push_back(resolver.resolve_media(field, v.get<std::string>(), ".png"));
          else if (v.is_array()) {
            for (const auto& item : v) {
              if (!item.is_string()) throw BadRequest("'" + std::string(field) + "' entries must be strings", field);
              spec.refs.push_back(resolver.resolve_media(field, item.get<std::string>(), ".png"));
            }
          } else throw BadRequest("'" + std::string(field) + "' must be a string or array", field);
          j.erase(field);
        }
        if (j.contains("mask") && !j["mask"].is_null()) {
          if (!j["mask"].is_string()) throw BadRequest("'mask' must be a string", "mask");
          mask_path = resolver.resolve_media("mask", j["mask"].get<std::string>(), ".png");
          j.erase("mask");
        }
      }
      extract_json_geometry(j, size_val, width_val, height_val);
      parse_spec_json(j, spec, SpecPolicy::http_upload, family, &resolver, true);
      apply_http_geometry(spec, size_val, width_val, height_val, family, resolver);
      if (is_edit && spec.refs.empty()) throw BadRequest("missing required 'image' input", "image");
    }

    if (response_format != "b64_json" && response_format != "url")
      throw BadRequest("'response_format' must be b64_json or url", "response_format");
    if (output_format == "jpg") output_format = "jpeg";
    if (output_format != "png" && output_format != "jpeg" && output_format != "webp")
      throw BadRequest("'output_format' must be png, jpeg, or webp", "output_format");

    if (is_edit) wire_edit_canvas_and_mask(spec, mask_path, temps, family);
    spec.frames = 1;
    validate_spec_geometry(spec);
    preflight_validate_options(spec.options, family);

    const std::string img_id = next_id("img");
    const std::string ext = (output_format == "jpeg") ? ".jpg" : (output_format == "webp" ? ".webp" : ".png");
    const std::string ctype = (output_format == "jpeg") ? "image/jpeg" : (output_format == "webp" ? "image/webp" : "image/png");
    const fs::path out_path = work_dir / (img_id + ext);
    spec.out = out_path.string();
    auto out_art = std::make_shared<ArtifactFile>(out_path);
    if (!backend.render) throw std::runtime_error("render backend not configured");
    const RenderResult rr = backend.render(spec, {});
    renders.fetch_add(1, std::memory_order_relaxed);
    std::error_code sz_ec;
    out_art->bytes = fs::file_size(out_path, sz_ec);

    nlohmann::json item;
    if (response_format == "url") {
      const std::string base = safe_url_base(req);
      {
        std::lock_guard<std::mutex> lk(img_mu);
        images[img_id] = ImageArtifact{out_art, ctype};
        image_order.push_back(img_id);
        while (image_order.size() > backend.max_image_artifacts) { images.erase(image_order.front()); image_order.pop_front(); }
      }
      item = {{"url", base + "/v1/images/" + img_id + "/content"}};
    } else item = {{"b64_json", base64::encode(read_file_bytes(out_path))}};

    send_json(res, 200, {{"created", unix_now()}, {"data", nlohmann::json::array({std::move(item)})},
                         {"output_format", output_format}, {"size", std::to_string(rr.width) + "x" + std::to_string(rr.height)}});
  }

  static nlohmann::json format_video_job(const VideoRecord& rec) {
    const int frames = rec.result ? rec.result->frames : rec.spec.frames;
    const double sec_val = rec.spec.seconds ? *rec.spec.seconds : (frames > 0 ? double(frames) / k_default_video_fps : 0.0);
    const double elapsed = !rec.has_started ? 0.0 : std::chrono::duration<double>((rec.has_ended ? rec.ended_tp : Clock::now()) - rec.started_tp).count();
    nlohmann::json j = {
        {"id", rec.id}, {"object", "video"}, {"model", rec.model}, {"status", status_text(rec.status)},
        {"progress", rec.progress}, {"created_at", rec.created_at},
        {"completed_at", rec.completed_at ? nlohmann::json(*rec.completed_at) : nlohmann::json(nullptr)},
        {"expires_at", rec.expires_at ? nlohmann::json(*rec.expires_at) : nlohmann::json(nullptr)},
        {"remixed_from_video_id", rec.remixed_from_video_id ? nlohmann::json(*rec.remixed_from_video_id) : nlohmann::json(nullptr)},
        {"elapsed_s", std::round(elapsed * 1000.0) / 1000.0},
        {"size", rec.result ? (std::to_string(rec.result->width) + "x" + std::to_string(rec.result->height)) : rec.size_label},
        {"frames", frames}, {"seconds", format_seconds_str(sec_val)},
        {"error", rec.error ? nlohmann::json({{"code", "server_error"}, {"message", *rec.error}}) : nlohmann::json(nullptr)},
    };
    if (rec.result) {
      j["width"] = rec.result->width, j["height"] = rec.result->height;
      j["tela"] = {{"wall_ms", rec.result->wall_ms}, {"dit_ms", rec.result->dit_ms}, {"encode_ms", rec.result->encode_ms},
                   {"decode_ms", rec.result->decode_ms}, {"io_ms", rec.result->io_ms}, {"cache_hit", rec.result->cache_hit}};
    }
    return j;
  }

  bool evict_one_finished_locked() {
    for (auto it = job_order.begin(); it != job_order.end(); ++it) {
      const auto jt = jobs.find(*it);
      if (jt != jobs.end() && (jt->second->status == VideoJobStatus::completed || jt->second->status == VideoJobStatus::failed)) {
        jobs.erase(jt);
        job_order.erase(it);
        return true;
      }
    }
    return false;
  }

  void reap_expired_locked() {
    const std::int64_t now = unix_now();
    for (auto it = job_order.begin(); it != job_order.end();) {
      const auto jt = jobs.find(*it);
      if (jt != jobs.end() && (jt->second->status == VideoJobStatus::completed || jt->second->status == VideoJobStatus::failed) &&
          jt->second->expires_at && *jt->second->expires_at <= now) {
        jobs.erase(jt);
        it = job_order.erase(it);
      } else ++it;
    }
    if (backend.max_work_mb > 0) {
      const std::uint64_t cap = static_cast<std::uint64_t>(backend.max_work_mb) << 20;
      auto total_bytes = [&] {
        std::uint64_t sum = 0;
        for (const auto& [_, rec] : jobs) if (rec->artifact) sum += rec->artifact->bytes;
        return sum;
      };
      while (total_bytes() > cap && evict_one_finished_locked()) {}
    }
  }

  void handle_video_create(const httplib::Request& req, httplib::Response& res) {
    check_serving_ready();
    auto rec = std::make_shared<VideoRecord>();
    const MediaResolver resolver = make_resolver(rec->temp_inputs);
    const engine::Family* family = nullptr;
    std::optional<engine::ModelSpec> mspec;

    std::optional<std::string> size_val, width_val, height_val;
    if (req.is_multipart_form_data()) {
      if (req.form.has_field("model")) rec->spec.model = resolve_verified_model(req.form.get_field("model"), &family, &mspec);
      else { family = resolve_family_for(backend.default_model); if (backend.resolve_spec) mspec = backend.resolve_spec({}); }
      bool has_prompt = false;
      for (const auto& [k, field] : req.form.fields) {
        const std::string norm = ascii_lower(k);
        if (norm == "model") continue;
        if (norm == "prompt") { apply_spec_field(rec->spec, "prompt", field.content, SpecPolicy::http_upload, family, &resolver); has_prompt = true; }
        else if (norm == "size") size_val = field.content;
        else if (norm == "width") width_val = field.content;
        else if (norm == "height") height_val = field.content;
        else if (norm == "input_reference") rec->spec.refs.push_back(resolver.resolve_media("input_reference", field.content, ".png"));
        else if (norm == "options" || norm == "options[]") apply_multipart_options(rec->spec, field.content, family, resolver);
        else apply_spec_field(rec->spec, k, field.content, SpecPolicy::http_upload, family, &resolver);
      }
      if (!has_prompt) throw BadRequest("missing required field 'prompt'", "prompt");
      apply_http_geometry(rec->spec, size_val, width_val, height_val, family, resolver);
      for (const auto& [k, f] : req.form.files) {
        const std::string norm = ascii_lower(k);
        const std::string saved = resolver.materialize_upload(k, f.content, f.filename, f.content_type, ".png");
        if (norm == "input_reference" || norm == "ref" || norm == "refs") rec->spec.refs.push_back(saved);
        else apply_spec_field(rec->spec, k, saved, SpecPolicy::http_upload, family, &resolver, true);
      }
    } else {
      nlohmann::json j = parse_json_object(req.body);
      if (j.contains("model") && !j["model"].is_null()) {
        if (!j["model"].is_string()) throw BadRequest("'model' must be a string", "model");
        rec->spec.model = resolve_verified_model(j["model"].get<std::string>(), &family, &mspec);
        j.erase("model");
      } else { family = resolve_family_for(backend.default_model); if (backend.resolve_spec) mspec = backend.resolve_spec({}); }
      if (j.contains("input_reference") && !j["input_reference"].is_null()) {
        if (!j["input_reference"].is_string()) throw BadRequest("'input_reference' must be a string", "input_reference");
        rec->spec.refs.push_back(resolver.resolve_media("input_reference", j["input_reference"].get<std::string>(), ".png"));
        j.erase("input_reference");
      }
      extract_json_geometry(j, size_val, width_val, height_val);
      parse_spec_json(j, rec->spec, SpecPolicy::http_upload, family, &resolver, true);
      apply_http_geometry(rec->spec, size_val, width_val, height_val, family, resolver);
    }

    if (mspec && !mspec->supports_video)
      throw BadRequest("model '" + (rec->spec.model.empty() ? backend.default_model : rec->spec.model) + "' does not support video", "model");
    const double fps = (mspec && mspec->default_fps > 0.f) ? double(mspec->default_fps) : double(k_default_video_fps);
    if (rec->spec.frames == 0 && rec->spec.seconds) rec->spec.frames = std::max(1, int(std::nearbyint(*rec->spec.seconds * fps)));
    validate_spec_geometry(rec->spec);
    preflight_validate_options(rec->spec.options, family);

    rec->id = next_id("vid");
    rec->model = rec->spec.model.empty() ? backend.default_model : rec->spec.model;
    rec->size_label = !rec->spec.size.empty() ? rec->spec.size
                                              : (rec->spec.width > 0 ? std::to_string(rec->spec.width) + "x" + std::to_string(rec->spec.height) : std::string{});
    rec->created_at = unix_now();
    rec->output_path = work_dir / (rec->id + ".mp4");
    rec->spec.out = rec->output_path.string();

    nlohmann::json reply;
    {
      std::lock_guard<std::mutex> lk(jobs_mu);
      reap_expired_locked();
      while (jobs.size() >= backend.max_video_jobs) {
        if (!evict_one_finished_locked()) {
          res.set_header("Retry-After", "5");
          throw BadRequest("video job queue is full", std::nullopt, 503, "service_unavailable");
        }
      }
      reply = format_video_job(*rec);
      jobs.emplace(rec->id, rec);
      job_order.push_back(rec->id);
      queue.push_back(rec->id);
    }
    jobs_cv.notify_one();
    send_json(res, 202, reply);
  }

  void handle_video_list(const httplib::Request& req, httplib::Response& res) {
    int limit = 20;
    if (req.has_param("limit") && (!read_integer(req.get_param_value("limit"), limit) || limit < 1 || limit > 100))
      throw BadRequest("'limit' must be an integer in 1..100", "limit");
    const std::string after = req.has_param("after") ? req.get_param_value("after") : std::string{};
    const std::string order = req.has_param("order") ? ascii_lower(req.get_param_value("order")) : std::string("desc");
    if (order != "asc" && order != "desc") throw BadRequest("'order' must be asc or desc", "order");

    std::vector<nlohmann::json> ordered;
    {
      std::lock_guard<std::mutex> lk(jobs_mu);
      reap_expired_locked();
      if (order == "asc") {
        for (const std::string& id : job_order) if (const auto it = jobs.find(id); it != jobs.end()) ordered.push_back(format_video_job(*it->second));
      } else {
        for (auto it = job_order.rbegin(); it != job_order.rend(); ++it)
          if (const auto jt = jobs.find(*it); jt != jobs.end()) ordered.push_back(format_video_job(*jt->second));
      }
    }
    std::size_t start = after.empty() ? 0 : ordered.size();
    for (std::size_t i = 0; !after.empty() && i < ordered.size(); ++i)
      if (ordered[i]["id"].get_ref<const std::string&>() == after) { start = i + 1; break; }
    nlohmann::json data = nlohmann::json::array();
    const std::size_t end = std::min<std::size_t>(ordered.size(), start + static_cast<std::size_t>(limit));
    for (std::size_t i = start; i < end; ++i) data.push_back(std::move(ordered[i]));
    send_json(res, 200, {{"object", "list"}, {"data", data},
                         {"first_id", data.empty() ? nlohmann::json(nullptr) : data.front()["id"]},
                         {"last_id", data.empty() ? nlohmann::json(nullptr) : data.back()["id"]},
                         {"has_more", end < ordered.size()}});
  }

  void handle_video_events(httplib::Response& res, std::string_view id) {
    std::shared_ptr<VideoRecord> rec;
    {
      std::lock_guard<std::mutex> lk(jobs_mu);
      const auto it = jobs.find(std::string(id));
      if (it == jobs.end()) { send_json(res, 404, openai_error(404, "video job not found: " + std::string(id), "id")); return; }
      rec = it->second;
    }
    res.status = 200;
    res.set_header("Cache-Control", "no-cache");
    auto last_ver = std::make_shared<std::uint64_t>(std::numeric_limits<std::uint64_t>::max());
    res.set_chunked_content_provider("text/event-stream", [this, rec = std::move(rec), last_ver](std::size_t, httplib::DataSink& sink) {
      std::string payload;
      bool done = false;
      {
        std::unique_lock<std::mutex> lk(jobs_mu);
        events_cv.wait_for(lk, std::chrono::seconds(1), [&] {
          return worker_stop || rec->version != *last_ver || rec->status == VideoJobStatus::completed || rec->status == VideoJobStatus::failed;
        });
        if (worker_stop) { sink.done(); return true; }
        if (rec->version != *last_ver || rec->status == VideoJobStatus::completed || rec->status == VideoJobStatus::failed) {
          *last_ver = rec->version;
          const char* ev = rec->status == VideoJobStatus::completed ? "completed" : rec->status == VideoJobStatus::failed ? "failed" : "progress";
          payload = "event: " + std::string(ev) + "\ndata: " + format_video_job(*rec).dump() + "\n\n";
          done = (rec->status == VideoJobStatus::completed || rec->status == VideoJobStatus::failed);
        }
      }
      if (!payload.empty() && !sink.write(payload.data(), payload.size())) return false;
      if (done) sink.done();
      return true;
    });
  }

  void handle_legacy_render(const httplib::Request& req, httplib::Response& res) {
    if (!backend.allow_legacy_render) {
      send_json(res, 404, openai_error(404, "legacy POST /render is disabled (pass --allow-legacy-render to enable)"));
      return;
    }
    check_serving_ready();
    static constexpr std::string_view k_msg = "POST /render is deprecated; use /v1/videos or /v1/images/generations";
    if (backend.warn_sink) backend.warn_sink(k_msg);
    else { std::fprintf(stderr, "%.*s\n", int(k_msg.size()), k_msg.data()); std::fflush(stderr); }
    res.set_header("Deprecation", "true");
    try {
      RenderSpec spec;
      ScopedTempFiles temps;
      const MediaResolver resolver = make_resolver(temps, true);
      parse_spec_json(parse_json_object(req.body), spec, SpecPolicy::local_fs, nullptr, &resolver, true);
      if (spec.out.empty()) throw BadRequest("missing required string field 'out'", "out");
      validate_spec_geometry(spec);
      if (!backend.render) throw std::runtime_error("render backend not configured");
      const RenderResult rr = backend.render(spec, {});
      renders.fetch_add(1, std::memory_order_relaxed);
      send_json(res, 200, {{"ok", true}, {"out", rr.out}, {"frames", rr.frames}, {"width", rr.width}, {"height", rr.height},
                           {"wall_ms", rr.wall_ms}, {"dit_ms", rr.dit_ms}, {"encode_ms", rr.encode_ms},
                           {"decode_ms", rr.decode_ms}, {"io_ms", rr.io_ms}, {"cache_hit", rr.cache_hit}});
    } catch (const BadRequest& e) {
      send_json(res, e.status, {{"ok", false}, {"error", e.what()}});
    } catch (const std::exception& e) {
      send_json(res, 500, {{"ok", false}, {"error", e.what()}});
    }
  }

  std::optional<std::string> allowed_methods_for(std::string_view p) const {
    if (p == "/livez" || p == "/readyz" || p == "/health" || p == "/metrics" || p == "/v1/models" ||
        p.starts_with("/v1/models/") || (p.starts_with("/v1/images/") && p.ends_with("/content")) ||
        (p.starts_with("/v1/videos/") && (p.ends_with("/content") || p.ends_with("/events"))))
      return "GET";
    if (p == "/free" || (p == "/render" && backend.allow_legacy_render) || p == "/v1/images/generations" || p == "/v1/images/edits")
      return "POST";
    if (p == "/v1/videos") return "GET, POST";
    if (p.starts_with("/v1/videos/")) return "GET, DELETE";
    return std::nullopt;
  }

  template <class Fn>
  void dispatch_guarded(const httplib::Request& req, httplib::Response& res, Fn&& fn) {
    const auto t0 = Clock::now();
    requests_total.fetch_add(1, std::memory_order_relaxed);
    apply_cors(res);
    std::string req_id;
    if (attach_request_id(req, res, req_id) && authorize(req, res, req.path)) {
      try { fn(); }
      catch (const BadRequest& e) { send_json(res, e.status, openai_error(e.status, e.what(), e.param, e.code)); }
      catch (const engine::ValidationError& e) {
        send_json(res, 400, openai_error(400, e.what(), e.param.empty() ? std::nullopt : std::optional<std::string>(e.param)));
      } catch (const std::exception& e) { send_json(res, 500, openai_error(500, e.what())); }
    }
    if (backend.log_format == "json") {
      const std::string line = nlohmann::json{{"ts", unix_now()}, {"req_id", req_id}, {"method", req.method},
                                              {"path", req.path}, {"status", res.status},
                                              {"wall_ms", std::round(since_ms(t0) * 100.0) / 100.0}}.dump() + "\n";
      std::fwrite(line.data(), 1, line.size(), stderr);
      std::fflush(stderr);
    }
  }

  void send_not_found_or_405(httplib::Response& res, std::string_view method, std::string_view p) const {
    if (const auto allow = allowed_methods_for(p)) {
      res.set_header("Allow", *allow);
      send_json(res, 405, openai_error(405, "method " + std::string(method) + " not allowed for " + std::string(p)));
      return;
    }
    send_json(res, 404, openai_error(404, "no route for " + std::string(method) + " " + std::string(p)));
  }

  void register_routes() {
    http.set_error_handler([this](const httplib::Request&, httplib::Response& res) {
      apply_cors(res);
      if (res.body.empty()) send_json(res, res.status, openai_error(res.status, res.status == 413 ? "request payload too large" : "http error"));
    });
    http.Options(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
      apply_cors(res);
      std::string req_id;
      if (attach_request_id(req, res, req_id)) res.status = 204;
    });
    http.Get(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
      dispatch_guarded(req, res, [&] {
        const std::string& p = req.path;
        if (p == "/livez") { send_json(res, 200, {{"status", "ok"}, {"alive", true}}); return; }
        if (p == "/readyz") { handle_readyz(res); return; }
        if (p == "/health") { handle_health(res); return; }
        if (p == "/metrics") { handle_metrics(res); return; }
        if (p == "/v1/models") { handle_models(res, {}); return; }
        if (p.starts_with("/v1/models/")) { handle_models(res, std::string_view(p).substr(11)); return; }
        if (p.size() > 19 && p.starts_with("/v1/images/") && p.ends_with("/content")) {
          const std::string id(std::string_view(p).substr(11, p.size() - 19));
          std::shared_ptr<ArtifactFile> f; std::string ct;
          { std::lock_guard<std::mutex> lk(img_mu); if (auto it = images.find(id); it != images.end()) { f = it->second.file; ct = it->second.content_type; } }
          if (!f) send_json(res, 404, openai_error(404, "image artifact not found: " + id, "id"));
          else {
            const std::string name = f->path.filename().string();
            stream_artifact(res, std::move(f), ct, name);
          }
          return;
        }
        if (p == "/v1/videos") { handle_video_list(req, res); return; }
        if (p.size() > 19 && p.starts_with("/v1/videos/") && p.ends_with("/content")) {
          if (req.has_param("variant")) {
            const std::string v = ascii_lower(req.get_param_value("variant"));
            if (!v.empty() && v != "video") throw BadRequest("unsupported variant '" + v + "'", "variant");
          }
          const std::string id(std::string_view(p).substr(11, p.size() - 19));
          std::shared_ptr<ArtifactFile> f;
          {
            std::lock_guard<std::mutex> lk(jobs_mu);
            reap_expired_locked();
            const auto it = jobs.find(id);
            if (it == jobs.end()) { send_json(res, 404, openai_error(404, "video job not found: " + id, "id")); return; }
            if (it->second->status != VideoJobStatus::completed || !it->second->artifact) {
              send_json(res, 409, openai_error(409, "video job is not completed yet", "id")); return;
            }
            f = it->second->artifact;
          }
          stream_artifact(res, std::move(f), "video/mp4", id + ".mp4");
          return;
        }
        if (p.size() > 18 && p.starts_with("/v1/videos/") && p.ends_with("/events")) {
          handle_video_events(res, std::string_view(p).substr(11, p.size() - 18));
          return;
        }
        if (p.starts_with("/v1/videos/")) {
          const std::string id(std::string_view(p).substr(11));
          std::lock_guard<std::mutex> lk(jobs_mu);
          reap_expired_locked();
          const auto it = jobs.find(id);
          if (it == jobs.end()) send_json(res, 404, openai_error(404, "video job not found: " + id, "id"));
          else send_json(res, 200, format_video_job(*it->second));
          return;
        }
        send_not_found_or_405(res, "GET", p);
      });
    });
    http.Post(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
      dispatch_guarded(req, res, [&] {
        const std::string& p = req.path;
        if (p == "/free") {
          if (!backend.free_vram) { send_json(res, 500, openai_error(500, "free_vram unavailable")); return; }
          const auto [free_mb, total_mb] = backend.free_vram();
          send_json(res, 200, {{"ok", true}, {"status", "ok"}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb}});
          return;
        }
        if (p == "/v1/images/generations") { handle_image(req, res, false); return; }
        if (p == "/v1/images/edits") { handle_image(req, res, true); return; }
        if (p == "/v1/videos") { handle_video_create(req, res); return; }
        if (p == "/render") { handle_legacy_render(req, res); return; }
        send_not_found_or_405(res, "POST", p);
      });
    });
    http.Delete(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) {
      dispatch_guarded(req, res, [&] {
        const std::string& p = req.path;
        if (p.starts_with("/v1/videos/") && !p.ends_with("/content") && !p.ends_with("/events")) {
          const std::string id(std::string_view(p).substr(11));
          bool trigger_cancel = false;
          {
            std::lock_guard<std::mutex> lk(jobs_mu);
            const auto it = jobs.find(id);
            if (it == jobs.end()) { send_json(res, 404, openai_error(404, "video job not found: " + id, "id")); return; }
            if (it->second->status == VideoJobStatus::in_progress) {
              if (!backend.cancel) { send_json(res, 409, openai_error(409, "cannot delete a video job while in_progress", "id")); return; }
              it->second->cancelled = true, trigger_cancel = true;
            }
            jobs.erase(it);
            queue.erase(std::remove(queue.begin(), queue.end(), id), queue.end());
            job_order.erase(std::remove(job_order.begin(), job_order.end(), id), job_order.end());
          }
          if (trigger_cancel) backend.cancel();
          events_cv.notify_all();
          send_json(res, 200, {{"id", id}, {"object", "video.deleted"}, {"deleted", true}});
          return;
        }
        send_not_found_or_405(res, "DELETE", p);
      });
    });
  }

  void run_video_worker() {
    while (true) {
      std::shared_ptr<VideoRecord> rec;
      {
        std::unique_lock<std::mutex> lk(jobs_mu);
        jobs_cv.wait_for(lk, std::chrono::seconds(5), [&] { return worker_stop || !queue.empty(); });
        reap_expired_locked();
        if (worker_stop) return;
        if (queue.empty()) continue;
        const std::string id = std::move(queue.front());
        queue.pop_front();
        const auto it = jobs.find(id);
        if (it == jobs.end()) continue;
        rec = it->second;
        rec->status = VideoJobStatus::in_progress, rec->progress = 1, ++rec->version;
        rec->started_tp = Clock::now(), rec->has_started = true;
      }
      events_cv.notify_all();

      const ProgressFn on_progress = [this, rec](int pct) {
        { std::lock_guard<std::mutex> lk(jobs_mu); if (rec->status == VideoJobStatus::in_progress) { rec->progress = std::clamp(pct, 1, 99); ++rec->version; } }
        events_cv.notify_all();
      };
      auto finish = [&](std::optional<RenderResult> res, std::shared_ptr<ArtifactFile> art, std::optional<std::string> err) {
        {
          std::lock_guard<std::mutex> lk(jobs_mu);
          if (err || rec->cancelled) {
            rec->status = VideoJobStatus::failed;
            rec->error = err ? std::move(*err) : std::string("cancelled");
          } else {
            rec->artifact = std::move(art), rec->result = std::move(res);
            rec->status = VideoJobStatus::completed, rec->progress = 100;
          }
          rec->completed_at = unix_now();
          if (backend.job_ttl_s > 0) rec->expires_at = *rec->completed_at + backend.job_ttl_s;
          rec->ended_tp = Clock::now(), rec->has_ended = true, ++rec->version;
        }
        if (err) { std::error_code ec; fs::remove(rec->output_path, ec); }
        events_cv.notify_all();
      };
      try {
        if (!backend.render) throw std::runtime_error("render backend not configured");
        RenderResult res = backend.render(rec->spec, on_progress);
        renders.fetch_add(1, std::memory_order_relaxed);
        std::error_code sz_ec;
        const std::uint64_t sz = fs::file_size(rec->output_path, sz_ec);
        finish(std::move(res), std::make_shared<ArtifactFile>(rec->output_path, sz_ec ? 0ull : sz), std::nullopt);
      } catch (const std::exception& e) { finish(std::nullopt, nullptr, e.what()); }
      catch (...) { finish(std::nullopt, nullptr, std::string("unknown render error")); }
      rec->temp_inputs.clear();
    }
  }

  void start_bg() {
    std::lock_guard<std::mutex> lk(stop_mu);
    if (stopped || listen_thread.joinable()) return;
    listen_thread = std::thread([this] { http.listen_after_bind(); });
    http.wait_until_ready();
  }

  void stop() noexcept {
    std::unique_lock<std::mutex> lk(stop_mu);
    if (stopped) return;
    stopped = true;
    stop_cv.notify_all();
    draining.store(true, std::memory_order_release);
    if (backend.cancel) { try { backend.cancel(); } catch (...) {} }
    http.stop();
    if (listen_thread.joinable() && listen_thread.get_id() != std::this_thread::get_id()) listen_thread.join();
    { std::lock_guard<std::mutex> jlk(jobs_mu); worker_stop = true; }
    jobs_cv.notify_all();
    events_cv.notify_all();
    if (worker.joinable()) worker.join();
    { std::lock_guard<std::mutex> jlk(jobs_mu); jobs.clear(); queue.clear(); job_order.clear(); }
    { std::lock_guard<std::mutex> ilk(img_mu); images.clear(); image_order.clear(); }
    if (owns_work_dir) { std::error_code ec; fs::remove_all(work_dir, ec); }
  }
};

HttpServer::HttpServer(RenderBackend backend, std::string host, int port, int max_workers)
    : impl_(std::make_unique<Impl>(std::move(backend), std::move(host), port, max_workers)) {}
HttpServer::~HttpServer() noexcept = default;
int HttpServer::port() const noexcept { return impl_->bound_port; }
const std::string& HttpServer::host() const noexcept { return impl_->bind_host; }
void HttpServer::start() { impl_->start_bg(); }
void HttpServer::stop() noexcept { impl_->stop(); }
void HttpServer::set_ready(bool r) noexcept { impl_->ready.store(r, std::memory_order_release); }
void HttpServer::set_draining(bool d) noexcept { impl_->draining.store(d, std::memory_order_release); }
bool HttpServer::is_ready() const noexcept {
  return impl_->ready.load(std::memory_order_acquire) && !impl_->draining.load(std::memory_order_acquire);
}
std::uint64_t HttpServer::renders() const noexcept { return impl_->renders.load(std::memory_order_relaxed); }

void HttpServer::run(const std::atomic<bool>* external_stop) {
  start();
  if (!external_stop) {
    std::unique_lock<std::mutex> lk(impl_->stop_mu);
    impl_->stop_cv.wait(lk, [&] { return impl_->stopped; });
    return;
  }
  while (!external_stop->load(std::memory_order_acquire)) {
    std::unique_lock<std::mutex> lk(impl_->stop_mu);
    if (impl_->stop_cv.wait_for(lk, std::chrono::milliseconds(25), [&] { return impl_->stopped; })) return;
    if (!impl_->http.is_running()) break;
  }
  stop();
}

int serve(const ServeConfig& cfg) {
  g_stop.store(false, std::memory_order_release);
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
  const auto start_tp = Clock::now();

  ServerState st;
  st.device = cfg.device, st.video_encode = cfg.video_encode;
  partition_startup_options(cfg.engine_options, st.policy);
  const std::string explicit_models = find_option_value(st.policy.global_options, "models");
  st.model_roots = parse::model_search_roots(explicit_models);

  cudaDeviceProp props{};
  const std::string gpu_name =
      (cudaGetDeviceProperties(&props, cfg.device) == cudaSuccess) ? parse::clean_gpu_name(props.name) : "CUDA GPU";
  std::mutex meta_mu;
  std::string active_model = "tela";
  engine::ModelSpec startup_spec{};
  std::exception_ptr load_error;

  RenderBackend backend;
  backend.gpu_name = gpu_name, backend.default_model = active_model;
  backend.models_dir = parse::resolve_models_dir(explicit_models), backend.model_roots = st.model_roots;
  backend.work_dir = cfg.work_dir, backend.api_key = cfg.api_key, backend.cors_origin = cfg.cors_origin;
  backend.log_format = cfg.log_format, backend.job_ttl_s = cfg.job_ttl_s, backend.max_work_mb = cfg.max_work_mb;
  backend.max_body_mb = cfg.max_body_mb, backend.max_video_jobs = cfg.max_video_jobs;
  backend.max_image_artifacts = cfg.max_image_artifacts, backend.allow_local_paths = cfg.allow_local_paths;
  backend.allow_legacy_render = cfg.allow_legacy_render, backend.initially_ready = false;
  backend.preload_codecs = serves_preloaded_codecs(st.policy.global_options);
  backend.resolve_spec = [&](std::string_view model) -> std::optional<engine::ModelSpec> {
    std::string def_m; engine::ModelSpec def_s{};
    { std::lock_guard<std::mutex> lk(meta_mu); def_m = active_model; def_s = startup_spec; }
    const std::string low = ascii_lower(model);
    return (model.empty() || low == "default" || low == "tela" || model == def_m) ? std::optional<engine::ModelSpec>(def_s)
                                                                                  : probe_model_in_roots(model, st.model_roots);
  };
  backend.vram_mb = [&] { return query_vram_mb(st.device); };
  backend.free_vram = [&] {
    std::lock_guard<std::mutex> lock(st.render_mu);
    if (!st.engine) throw std::runtime_error("engine is not loaded");
    if (h3_free_vram(st.engine)) throw std::runtime_error(h3_error(st.engine));
    return query_vram_mb(st.device);
  };
  backend.cancel = [&] { if (h3_engine* eng = st.cancel_engine.load(std::memory_order_acquire)) h3_cancel(eng); };
  backend.render = [&](const RenderSpec& job, const ProgressFn& on_progress) { return execute_render(st, job, on_progress); };

  HttpServer server(std::move(backend), cfg.host, cfg.port);
  server.start();
  std::fprintf(stderr, "tela serve: listening on %s:%d gpu=%s (loading weights...)\n", server.host().c_str(), server.port(), gpu_name.c_str());
  std::fflush(stderr);

  std::thread loader([&] {
    try {
      std::vector<std::string> open_options{"preload-codecs=on"};
      open_options.insert(open_options.end(), cfg.engine_options.begin(), cfg.engine_options.end());
      std::vector<const char*> ptrs;
      for (const std::string& o : open_options) ptrs.push_back(o.c_str());
      h3_engine* eng = h3_open(ptrs.data(), int(ptrs.size()));
      if (!eng) throw std::runtime_error(h3_error(nullptr));
      h3_output_spec init_spec{};
      h3_get_output_spec(eng, &init_spec);
      {
        std::lock_guard<std::mutex> rlk(st.render_mu);
        st.engine = eng;
        st.cancel_engine.store(eng, std::memory_order_release);
        st.policy.startup_family = init_spec.family ? init_spec.family : "";
        st.policy.startup_checkpoint = engine::resolved_checkpoint(st.engine).string();
        st.last_options = build_effective_options(st.policy, st.policy.startup_checkpoint, st.policy.startup_family, {});
      }
      const std::string loaded_name = !st.policy.startup_checkpoint.empty() ? fs::path(st.policy.startup_checkpoint).filename().string()
                                                                           : engine::render_meta(eng).model;
      engine::ModelSpec sp{};
      if (!st.policy.startup_checkpoint.empty()) { if (auto p = probe_cached(st.policy.startup_checkpoint)) sp = p->spec; }
      else sp = {init_spec.family ? init_spec.family : "", 0, 16, init_spec.latent_c, init_spec.fps, init_spec.fps > 0.f, false};
      { std::lock_guard<std::mutex> lk(meta_mu); active_model = loaded_name; startup_spec = sp; }
      server.set_ready(true);
      std::fprintf(stderr, "tela serve: ready model=%s ready_s=%.2f\n", loaded_name.c_str(), since_ms(start_tp) / 1000.0);
      std::fflush(stderr);
    } catch (...) {
      load_error = std::current_exception();
      g_stop.store(true, std::memory_order_release);
    }
  });

  server.run(&g_stop);
  if (loader.joinable()) loader.join();
  { std::lock_guard<std::mutex> rlk(st.render_mu); st.cancel_engine.store(nullptr, std::memory_order_release); if (st.engine) { h3_close(st.engine); st.engine = nullptr; } }
  if (load_error) std::rethrow_exception(load_error);
  std::fprintf(stderr, "tela serve: shutdown complete (renders=%llu)\n", static_cast<unsigned long long>(server.renders()));
  std::fflush(stderr);
  return 0;
}

namespace http {

int run(const std::vector<std::string>& args) {
  ServeConfig cfg;
  cfg.api_key = os::env_var("TELA_API_KEY");
  cfg.cors_origin = os::env_var("TELA_CORS_ORIGIN");
  if (const std::string wd = os::env_var("TELA_WORK_DIR"); !wd.empty()) cfg.work_dir = wd;
  if (const std::string ls = os::env_var("TELA_LISTEN"); !ls.empty()) std::tie(cfg.host, cfg.port) = parse_listen_addr(ls);

  bool has_crf = false;
  for (FlagCursor cur{args, 0, false}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "port") {
      cfg.port = parse_flag_int<int>(key, cur.need(key, eq));
      if (cfg.port <= 0 || cfg.port > 65535) usage("--port must be in 1..65535");
    } else if (key == "listen") std::tie(cfg.host, cfg.port) = parse_listen_addr(cur.need(key, eq));
    else if (key == "device") { const std::string v = cur.need(key, eq); cfg.device = parse_flag_int<int>(key, v); cfg.engine_options.push_back("device=" + v); }
    else if (key == "api-key") cfg.api_key = cur.need(key, eq);
    else if (key == "cors-origin") { cfg.cors_origin = cur.need(key, eq); if (has_header_crlf(cfg.cors_origin)) usage("--cors-origin must not contain CR or LF"); }
    else if (key == "work-dir") cfg.work_dir = cur.need(key, eq);
    else if (key == "job-ttl-s") { cfg.job_ttl_s = parse_flag_int<int>(key, cur.need(key, eq)); if (cfg.job_ttl_s < 0) usage("--job-ttl-s must be 0 or more"); }
    else if (key == "max-work-mb") cfg.max_work_mb = parse_flag_int<std::size_t>(key, cur.need(key, eq));
    else if (key == "max-body-mb") { cfg.max_body_mb = parse_flag_int<std::size_t>(key, cur.need(key, eq)); if (cfg.max_body_mb == 0) usage("--max-body-mb must be positive"); }
    else if (key == "max-queue") { cfg.max_video_jobs = parse_flag_int<std::size_t>(key, cur.need(key, eq)); if (cfg.max_video_jobs == 0) usage("--max-queue must be positive"); }
    else if (key == "log-format") { cfg.log_format = ascii_lower(cur.need(key, eq)); if (cfg.log_format != "text" && cfg.log_format != "json") usage("--log-format must be text or json"); }
    else if (key == "allow-local-paths") cfg.allow_local_paths = eq ? parse::toggle(key, *eq) : true;
    else if (key == "allow-legacy-render") cfg.allow_legacy_render = eq ? parse::toggle(key, *eq) : true;
    else if (!parse_video_encode_flag(key, eq, cur, cfg.video_encode, has_crf)) push_engine_opt(cfg.engine_options, key, cur.opt(eq));
  }
  resolve_video_encode(cfg.video_encode, has_crf);
  return serve(cfg);
}

}

}
