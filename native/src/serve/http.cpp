#include "serve/http.h"

#include "core/base64.h"
#include "core/fetch.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <span>
#include <stdexcept>
#include <utility>

namespace tela::serve {
namespace {

namespace fs = std::filesystem;

constexpr std::string_view k_cors_allow_methods = "GET, POST, DELETE, OPTIONS";
constexpr std::string_view k_cors_allow_headers =
    "Authorization, Content-Type, X-API-Key, X-Request-Id, OpenAI-Organization, OpenAI-Project, "
    "x-stainless-arch, x-stainless-lang, x-stainless-os, x-stainless-package-version, "
    "x-stainless-retry-count, x-stainless-runtime, x-stainless-runtime-version, x-stainless-timeout";

std::uint64_t next_random_tag() noexcept {
    static std::atomic<std::uint64_t> mix{0x9e3779b97f4a7c15ULL};
    std::uint64_t x = mix.fetch_add(0x9e3779b97f4a7c15ULL, std::memory_order_relaxed);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

int resolve_reactor_shards(int configured) noexcept {
    if (configured > 0) return configured;
    const unsigned hw = std::thread::hardware_concurrency();
    return static_cast<int>(std::max<unsigned>(1u, hw / 8u));
}

int resolve_parse_threads(int configured) noexcept {
    if (configured > 0) return configured;
    const unsigned hw = std::thread::hardware_concurrency();
    return static_cast<int>(std::max<unsigned>(1u, hw / 2u));
}

int resolve_io_threads(int configured) noexcept {
    if (configured > 0) return configured;
    const unsigned hw = std::thread::hardware_concurrency();
    return static_cast<int>(std::max<unsigned>(1u, hw / 4u));
}

AsyncServerOptions make_server_options(const ServerOptions& cfg) {
    AsyncServerOptions opts;
    opts.max_connections = std::max(1, cfg.max_connections);
    opts.max_body_bytes = std::max<std::size_t>(1, cfg.max_body_mb) << 20;
    opts.reactor_shards = resolve_reactor_shards(cfg.reactor_shards);
    opts.parse_threads = resolve_parse_threads(cfg.parse_threads);
    return opts;
}

JobStoreConfig make_job_store_config(const ServerOptions& cfg) {
    JobStoreConfig jc;
    jc.max_jobs = std::max<std::size_t>(1, cfg.max_video_jobs);
    jc.max_image_artifacts = std::max<std::size_t>(1, cfg.max_image_artifacts);
    jc.max_work_mb = cfg.max_work_mb;
    jc.job_ttl_s = cfg.job_ttl_s;
    jc.allow_cancel_in_progress = cfg.allow_cancel_in_progress;
    return jc;
}

RenderRouterConfig make_router_config(const ServerOptions& cfg) {
    RenderRouterConfig rc;
    rc.start_free = cfg.start_free;
    rc.initially_ready = cfg.initially_ready;
    rc.idle_unload_s = cfg.idle_unload_s;
    rc.drain_timeout_s = cfg.drain_timeout_s;
    rc.virtual_clock = cfg.virtual_clock;
    return rc;
}

std::optional<nlohmann::json> find_model_entry(const nlohmann::json& list,
                                               std::string_view model_id,
                                               std::string_view default_model) {
    if (!list.is_object() || !list.contains("data") || !list["data"].is_array()) {
        return std::nullopt;
    }
    const std::string low = parse::ascii_lower(model_id);
    const std::string with_ext = std::string(model_id) + ".safetensors";
    for (const auto& item : list["data"]) {
        if (!item.is_object() || !item.contains("id") || !item["id"].is_string()) continue;
        const std::string id = item["id"].get<std::string>();
        if (id == model_id || id == with_ext) return item;
        if ((low == "default" || low == "tela") && id == default_model) return item;
    }
    return std::nullopt;
}

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

std::string percent_decode(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (std::size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '+') {
            out.push_back(' ');
        } else if (raw[i] == '%' && i + 2 < raw.size()) {
            const int hi = hex_nibble(raw[i + 1]);
            const int lo = hex_nibble(raw[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
            } else {
                out.push_back(raw[i]);
            }
        } else {
            out.push_back(raw[i]);
        }
    }
    return out;
}

std::string sanitize_ext(std::string_view ext) {
    std::string out;
    for (char c : ext) {
        const unsigned char u = static_cast<unsigned char>(c);
        if ((u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z') || (u >= '0' && u <= '9') ||
            c == '.') {
            out.push_back(static_cast<char>(ascii_lower_byte(u)));
        }
    }
    if (out.empty() || out.front() != '.') return {};
    if (out.size() > 16) out.resize(16);
    return out;
}

}  // namespace

Server::Server(RenderBackend backend_in, ServerOptions options_in, Clock* external_clock)
    : config_(std::move(options_in)),
      clock_(external_clock != nullptr ? *external_clock : owned_clock_),
      gate_(config_.initially_ready || config_.start_free),
      io_pool_(resolve_io_threads(config_.io_threads), "serve_io"),
      jobs_(clock_, make_job_store_config(config_), &io_pool_),
      router_(clock_, jobs_, metrics_, std::move(backend_in), make_router_config(config_)),
      http_(make_server_options(config_), *this) {
    if (auth::has_crlf(config_.cors_origin)) {
        throw ServeError(400, "cors_origin must not contain CR or LF characters", "cors_origin");
    }
    if (auth::has_crlf(config_.api_key)) {
        throw ServeError(400, "api_key must not contain CR or LF characters", "api_key");
    }
    if (config_.work_dir.empty()) {
        const std::string leaf =
            "tela_serve_" + std::to_string(os::process_id()) + "_" +
            std::to_string(static_cast<unsigned long long>(next_random_tag()));
        work_dir_ = fs::temp_directory_path() / parse::path_from_utf8(leaf);
        owns_work_dir_ = true;
    } else {
        work_dir_ = config_.work_dir;
    }
    fs::create_directories(work_dir_);
}

Server::~Server() noexcept { stop(); }

bool Server::bind() { return bind(config_.host, config_.port); }

bool Server::bind(std::string_view host, int port) {
    std::lock_guard lk(stop_mu_);
    if (stopped_ || stopping_) return false;
    if (bound_) return true;
    config_.host = std::string(host);
    config_.port = port;
    bound_ = http_.bind(host, port);
    return bound_;
}

void Server::start() {
    std::unique_lock lk(stop_mu_);
    if (stopped_ || stopping_ || started_) return;
    if (!bound_) {
        if (!http_.bind(config_.host, config_.port)) {
            throw std::runtime_error("serve: failed to bind " + config_.host + ":" +
                                     std::to_string(config_.port));
        }
        bound_ = true;
    }
    started_ = true;
    try {
        router_.start();
        http_.start();
    } catch (...) {
        started_ = false;
        lk.unlock();
        router_.stop();
        throw;
    }
}

void Server::run(const std::atomic<bool>* external_stop) {
    start();
    if (external_stop == nullptr) {
        std::unique_lock lk(stop_mu_);
        stop_cv_.wait(lk, [&] { return stopped_; });
        return;
    }
    while (!external_stop->load(std::memory_order_acquire)) {
        std::unique_lock lk(stop_mu_);
        if (stop_cv_.wait_for(lk, std::chrono::milliseconds(25), [&] { return stopped_; })) {
            return;
        }
        if (!http_.is_running()) break;
    }
    stop();
}

void Server::set_ready(bool ready) noexcept {
    gate_.set_ready(ready);
    router_.set_ready(ready);
}

void Server::set_default_model(std::string model) { router_.set_default_model(std::move(model)); }

bool Server::start_drain() noexcept {  // dead-wiring-ok: serve S3b API
    const bool ok = gate_.start_drain();
    metrics_.set_draining(true);
    (void)router_.start_drain();
    return ok;
}

bool Server::resume() noexcept {
    const bool ok = gate_.resume();
    if (ok) {
        metrics_.set_draining(false);
        (void)router_.resume();
    }
    return ok;
}

void Server::stop() noexcept {
    {
        std::unique_lock lk(stop_mu_);
        if (stopped_) return;
        if (stopping_) {
            stop_cv_.wait(lk, [&] { return stopped_; });
            return;
        }
        stopping_ = true;
    }

    gate_.start_stop();
    metrics_.set_draining(true);
    http_.stop_accept();

    router_.cancel_active();

    jobs_.stop();

    http_.stop();

    router_.stop();

    io_pool_.stop();
    gate_.set_stopped();
    if (owns_work_dir_) {
        std::error_code ec;
        fs::remove_all(work_dir_, ec);
    }

    {
        std::lock_guard lk(stop_mu_);
        stopped_ = true;
    }
    stop_cv_.notify_all();
}

bool Server::is_fast(const HttpRequest& req) const noexcept {
    return is_fast_route(match_route(req.method, req.path).id);
}

std::size_t Server::max_body_bytes(const HttpRequest& head) const noexcept {
    const std::size_t upload_cap = std::max<std::size_t>(1, config_.max_body_mb) << 20;
    return route_max_body_bytes(match_route(head.method, head.path).id, upload_cap);
}

std::string Server::format_error_body(std::string_view, int status,
                                      std::string_view message) const {
    return openai_error_json(status, message)
        .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

void Server::on_reject(int status) noexcept {
    if (status == 413) {
        metrics_.record_rejection(RejectReason::payload_too_large);
    } else if (status == 503) {
        metrics_.record_rejection(RejectReason::overloaded);
    } else if (status == 400 || status == 411) {
        metrics_.record_rejection(RejectReason::bad_request);
    }
}

HttpResponse Server::on_fast(const HttpRequest& req) {
    const fetch::ScopedOffline no_remote_fetch;
    const auto t0 = clock_.steady_now();
    const RouteMatch route = match_route(req.method, req.path);

    bool req_id_ok = true;
    const std::string req_id = resolve_request_id(req, req_id_ok);
    HttpResponse res;
    if (!req_id_ok) {
        metrics_.record_rejection(RejectReason::bad_request);
        res = fail(400, "invalid X-Request-Id header", {}, std::nullopt, "X-Request-Id");
    } else if (route.id == RouteId::options_any) {
        res.status = 204;
        res.content_type.clear();
    } else if (!check_auth(req, route.id)) {
        metrics_.record_rejection(RejectReason::unauthorized);
        res = fail(401, "missing or invalid API key", {}, auth::k_invalid_api_key_code);
    } else {
        try {
            switch (route.id) {
                case RouteId::livez: res = format_livez_response(); break;
                case RouteId::readyz: res = format_readyz_response(ready_snapshot()); break;
                case RouteId::health: res = format_health_response(health_snapshot()); break;
                case RouteId::metrics:
                    res = format_metrics_response(metrics_, metrics_snapshot());
                    break;
                case RouteId::models_list: res = on_models({}); break;
                case RouteId::models_get: res = on_models(route.param); break;
                case RouteId::refmods_list: res = on_refmods(); break;
                case RouteId::videos_list: res = on_videos_list(req); break;
                case RouteId::videos_get: res = on_videos_get(route.param); break;
                case RouteId::videos_preview: res = on_videos_preview(route.param); break;
                default: res = make_not_found_or_405(req.method, req.path); break;
            }
        } catch (const ServeError& e) {
            res = fail(e.status, e.what(), e.headers,
                       e.code ? std::optional<std::string_view>(*e.code) : std::nullopt,
                       e.param ? std::optional<std::string_view>(*e.param) : std::nullopt);
        } catch (const parse::ValidationError& e) {
            res = fail(400, e.what(), {}, std::nullopt,
                       e.param.empty() ? std::nullopt : std::optional<std::string_view>(e.param));
        } catch (const std::exception& e) {
            res = fail(500, e.what());
        }
    }

    apply_base_headers(res, req_id);
    metrics_.record_request(route.id, res.status);
    const double wall_ms = std::chrono::duration<double, std::milli>(clock_.steady_now() - t0).count();
    log_request(req_id, req.method, req.path, res.status, wall_ms);
    return res;
}

void Server::on_async(HttpRequest req, AsyncResponseHandle handle) {
    const fetch::ScopedOffline no_remote_fetch;
    const auto t0 = clock_.steady_now();
    const RouteMatch route = match_route(req.method, req.path);

    bool req_id_ok = true;
    const std::string req_id = resolve_request_id(req, req_id_ok);
    if (!req_id_ok) {
        metrics_.record_rejection(RejectReason::bad_request);
        finish_async(req, handle, route.id,
                     fail(400, "invalid X-Request-Id header", {}, std::nullopt, "X-Request-Id"),
                     req_id, t0);
        return;
    }
    if (!check_auth(req, route.id)) {
        metrics_.record_rejection(RejectReason::unauthorized);
        finish_async(req, handle, route.id,
                     fail(401, "missing or invalid API key", {}, auth::k_invalid_api_key_code),
                     req_id, t0);
        return;
    }

    try {
        switch (route.id) {
            case RouteId::free_vram:
                finish_async(req, handle, route.id, on_free(), req_id, t0);
                return;
            case RouteId::images_generations:
                on_images_generations(req, handle, req_id, t0);
                return;
            case RouteId::images_edits:
                on_images_edits(req, handle, req_id, t0);
                return;
            case RouteId::images_content:
                on_images_content(req, route.param, handle, req_id, t0);
                return;
            case RouteId::videos_create:
                on_videos_create(req, {}, handle, req_id, route.id, t0);
                return;
            case RouteId::videos_remix:
                on_videos_create(req, route.param, handle, req_id, route.id, t0);
                return;
            case RouteId::videos_content:
                on_videos_content(req, route.param, handle, req_id, t0);
                return;
            case RouteId::videos_events:
                on_videos_events(req, route.param, handle, req_id, t0);
                return;
            case RouteId::videos_delete:
                finish_async(req, handle, route.id, on_videos_delete(route.param), req_id, t0);
                return;
            case RouteId::legacy_render:
                on_legacy_render(req, handle, req_id, t0);
                return;
            default:
                finish_async(req, handle, route.id, make_not_found_or_405(req.method, req.path),
                             req_id, t0);
                return;
        }
    } catch (const ServeError& e) {
        if (e.status == 499 && handle.is_closed()) return;
        finish_async(req, handle, route.id,
                     fail(e.status, e.what(), e.headers,
                          e.code ? std::optional<std::string_view>(*e.code) : std::nullopt,
                          e.param ? std::optional<std::string_view>(*e.param) : std::nullopt),
                     req_id, t0);
    } catch (const parse::ValidationError& e) {
        finish_async(
            req, handle, route.id,
            fail(400, e.what(), {}, std::nullopt,
                 e.param.empty() ? std::nullopt : std::optional<std::string_view>(e.param)),
            req_id, t0);
    } catch (const std::exception& e) {
        finish_async(req, handle, route.id, fail(500, e.what()), req_id, t0);
    }
}

ReadySnapshot Server::ready_snapshot() const noexcept {
    return ReadySnapshot{gate_.phase(), config_.start_free, router_.is_parked()};
}

HealthSnapshot Server::health_snapshot() const {
    const VramInfo vram = router_.vram_info();
    const JobStats js = jobs_.stats();
    HealthSnapshot snap;
    snap.phase = gate_.phase();
    snap.start_free = config_.start_free;
    snap.weights_parked = router_.is_parked();
    snap.gpu_name = router_.backend().gpu_name;
    snap.vram_free_mb = vram.free_mb;
    snap.vram_total_mb = vram.total_mb;
    snap.vram_loaded = router_.is_vram_loaded();
    snap.idle_unload_s = config_.idle_unload_s;
    snap.preload_codecs = router_.backend().preload_codecs;
    snap.has_live_residency = router_.has_live_residency();
    snap.residency = router_.residency();
    snap.strict_fastpath = router_.backend().strict_fastpath;
    snap.renders_total = metrics_.renders_total();
    snap.jobs_queued = js.queued;
    snap.jobs_active = js.in_progress;
    return snap;
}

MetricsSnapshot Server::metrics_snapshot() const {
    const VramInfo vram = router_.vram_info();
    const JobStats js = jobs_.stats();
    const ServerStats st = http_.stats();
    MetricsSnapshot snap;
    snap.ready = is_ready_for_traffic(ready_snapshot());
    snap.jobs_queued = js.queued;
    snap.jobs_active = js.in_progress;
    snap.active_connections = st.active_connections;
    snap.active_sse_streams = active_sse_streams_.load(std::memory_order_acquire);
    snap.vram_free_bytes = vram.free_mb << 20;
    snap.vram_total_bytes = vram.total_mb << 20;
    snap.work_dir_bytes = js.total_work_bytes();
    return snap;
}

HttpResponse Server::on_models(std::string_view model_id) const {
    const nlohmann::json catalog = router_.list_models();
    if (model_id.empty()) return json_response(200, catalog);
    if (const auto hit = find_model_entry(catalog, model_id, router_.default_model())) {
        return json_response(200, *hit);
    }
    return fail(404, "model not found: " + std::string(model_id), {}, "model_not_found", "model");
}

HttpResponse Server::on_refmods() const { return json_response(200, router_.list_refmods()); }

HttpResponse Server::on_free() {
    const VramInfo vram = router_.free_vram_now();
    return json_response(200, {{"ok", true},
                               {"status", "ok"},
                               {"vram_free_mb", vram.free_mb},
                               {"vram_total_mb", vram.total_mb}});
}

HttpResponse Server::fail(int status, std::string_view message,
                          std::vector<std::pair<std::string, std::string>> headers,
                          std::optional<std::string_view> code,
                          std::optional<std::string_view> param) const {
    return openai_error_response(status, message, param, code, std::move(headers));
}

std::string Server::next_id(std::string_view prefix) {
    const unsigned long long n =
        static_cast<unsigned long long>(seq_.fetch_add(1, std::memory_order_relaxed) + 1);
    const unsigned int tag = static_cast<unsigned int>(next_random_tag() & 0xFFFFFFFFULL);
    return std::format("{}_{:08}_{:08x}", prefix, n, tag);
}

std::string Server::resolve_request_id(const HttpRequest& req, bool& valid_out) {
    const std::string_view incoming = req.header("X-Request-Id");
    if (!incoming.empty() && auth::has_crlf(incoming)) {
        valid_out = false;
        return {};
    }
    valid_out = true;
    return incoming.empty() ? next_id("req") : std::string(incoming);
}

std::vector<std::pair<std::string, std::string>> Server::base_headers(
    std::string_view req_id) const {
    std::vector<std::pair<std::string, std::string>> out;
    out.reserve(6);
    if (!config_.cors_origin.empty()) {
        out.emplace_back("Access-Control-Allow-Origin", config_.cors_origin);
        out.emplace_back("Access-Control-Allow-Methods", std::string(k_cors_allow_methods));
        out.emplace_back("Access-Control-Allow-Headers", std::string(k_cors_allow_headers));
        out.emplace_back("Access-Control-Max-Age", "86400");
    }
    if (!req_id.empty()) {
        out.emplace_back("X-Request-Id", std::string(req_id));
    }
    return out;
}

void Server::apply_base_headers(HttpResponse& res, std::string_view req_id) const {
    for (auto& [k, v] : base_headers(req_id)) {
        res.set_header(std::move(k), std::move(v));
    }
}

bool Server::check_auth(const HttpRequest& req, RouteId route_id) const noexcept {
    if (config_.api_key.empty()) return true;
    if (route_id == RouteId::options_any) return true;
    if (!requires_auth(route_id) && !auth::route_needs_key(req.path)) return true;
    return auth::is_authorized(config_.api_key, req.path, req.header("x-api-key"),
                               req.header("Authorization"));
}

HttpResponse Server::make_not_found_or_405(std::string_view method, std::string_view path) const {
    const std::string_view allow = allowed_methods_for_path(path, config_.allow_legacy_render);
    if (!allow.empty()) {
        return fail(405,
                    "method " + std::string(method) + " not allowed for " + std::string(path),
                    {{"Allow", std::string(allow)}});
    }
    return fail(404, "no route for " + std::string(method) + " " + std::string(path));
}

void Server::finish_async(const HttpRequest& req, AsyncResponseHandle handle, RouteId route_id,
                          HttpResponse res, std::string_view req_id, Clock::SteadyPoint t0) {
    apply_base_headers(res, req_id);
    metrics_.record_request(route_id, res.status);
    const double wall_ms = std::chrono::duration<double, std::milli>(clock_.steady_now() - t0).count();
    log_request(req_id, req.method, req.path, res.status, wall_ms);
    handle.send(std::move(res));
}

void Server::log_request(std::string_view req_id, std::string_view method, std::string_view path,
                         int status, double wall_ms) const {
    const bool json_mode = config_.log_format == "json";
    if (!json_mode && !config_.log_requests && !config_.log_sink) return;
    const double rounded_ms = std::round(wall_ms * 100.0) / 100.0;
    const std::string line =
        json_mode ? (nlohmann::json{{"ts", clock_.unix_now()},
                                    {"req_id", req_id},
                                    {"method", method},
                                    {"path", path},
                                    {"status", status},
                                    {"wall_ms", rounded_ms}}
                         .dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) +
                     "\n")
                  : std::format("ts={} req_id={} method={} path={} status={} wall_ms={:.2f}\n",
                                clock_.unix_now(), req_id, method, path, status, rounded_ms);
    if (config_.log_sink) {
        config_.log_sink(line);
    } else {
        write_stderr_locked(line);
    }
}

std::string Server::infer_extension(std::string_view filename, std::string_view content_type,
                                    std::string_view fallback_ext) {
    if (!filename.empty()) {
        const std::string safe = sanitize_filename(filename);
        const std::size_t dot = safe.rfind('.');
        if (dot != std::string::npos && dot + 1 < safe.size()) {
            const std::string ext = sanitize_ext(std::string_view(safe).substr(dot));
            if (!ext.empty()) return ext;
        }
    }
    const std::string low_ct =
        parse::ascii_lower(parse::trim(content_type.substr(0, content_type.find(';'))));
    if (low_ct == "image/jpeg" || low_ct == "image/jpg") return ".jpg";
    if (low_ct == "image/webp") return ".webp";
    if (low_ct == "image/png") return ".png";
    if (low_ct == "video/mp4") return ".mp4";
    if (low_ct == "audio/wav" || low_ct == "audio/x-wav") return ".wav";
    const std::string fb = sanitize_ext(fallback_ext);
    return fb.empty() ? std::string(".bin") : fb;
}

fs::path Server::materialize_upload(std::string_view param, std::string_view bytes,
                                    std::string_view filename, std::string_view content_type,
                                    std::string_view fallback_ext, TempFiles& temps) {
    if (bytes.empty()) {
        throw ServeError(400, "uploaded file '" + std::string(param) + "' is empty",
                         std::string(param));
    }
    const std::string ext = infer_extension(filename, content_type, fallback_ext);
    const fs::path dst = work_dir_ / parse::path_from_utf8(next_id("up") + ext);
    std::FILE* fp = os::open_file_write(dst);
    if (fp == nullptr) {
        throw std::runtime_error("cannot write uploaded file: " + parse::utf8_from_path(dst));
    }
    const std::size_t wrote = std::fwrite(bytes.data(), 1, bytes.size(), fp);
    const int closed = std::fclose(fp);
    if (wrote != bytes.size() || closed != 0) {
        std::error_code ec;
        fs::remove(dst, ec);
        throw std::runtime_error("failed to write uploaded file: " + parse::utf8_from_path(dst));
    }
    temps.push(dst);
    return dst;
}

std::string Server::resolve_media_input(std::string_view param, std::string_view raw,
                                        std::string_view fallback_ext, TempFiles& temps) {
    const std::string_view trimmed = parse::trim(raw);
    if (trimmed.empty()) {
        throw ServeError(400, "'" + std::string(param) + "' must not be empty", std::string(param));
    }
    if (ascii_istarts_with(trimmed, "data:")) {
        const std::size_t comma = trimmed.find(',');
        if (comma == std::string_view::npos) {
            throw ServeError(400, "malformed data URI for '" + std::string(param) + "'",
                             std::string(param));
        }
        const std::string_view meta = trimmed.substr(5, comma - 5);
        const std::string_view payload = trimmed.substr(comma + 1);
        const std::size_t semi = meta.find(';');
        const std::string_view mime =
            semi == std::string_view::npos ? meta : meta.substr(0, semi);
        if (!ascii_ieq(meta.substr(meta.size() >= 7 ? meta.size() - 7 : 0), ";base64")) {
            throw ServeError(400, "data URI must be base64-encoded", std::string(param));
        }
        std::string decoded;
        try {
            decoded = base64::decode_string(payload);
        } catch (const std::exception& e) {
            throw ServeError(400, std::string("invalid base64 data URI: ") + e.what(),
                             std::string(param));
        }
        return parse::utf8_from_path(
            materialize_upload(param, decoded, {}, mime, fallback_ext, temps));
    }
    if (fetch::is_url(trimmed) || ascii_istarts_with(trimmed, "http://") ||
        ascii_istarts_with(trimmed, "https://") || ascii_istarts_with(trimmed, "hf://") ||
        ascii_istarts_with(trimmed, "file://")) {
        throw ServeError(400,
                         "remote URLs are disabled on HTTP endpoints; pass a data URI or multipart upload",
                         std::string(param), "invalid_value");
    }
    if (!config_.allow_local_paths) {
        throw ServeError(400,
                         "local file paths are disabled on HTTP endpoints (pass --allow-local-paths)",
                         std::string(param), "invalid_value");
    }
    return std::string(trimmed);
}

RequestPin Server::admit_or_reject_503(const HttpRequest& req, AsyncResponseHandle handle,
                                       RouteId route_id, std::string_view req_id,
                                       Clock::SteadyPoint t0) {
    RequestPin pin = gate_.try_admit();
    if (!pin) {
        const ServerPhase ph = gate_.phase();
        metrics_.record_rejection(ph == ServerPhase::draining
                                      ? RejectReason::draining
                                      : (ph == ServerPhase::stopped ? RejectReason::stopped
                                                                    : RejectReason::loading));
        const std::string_view msg = ph == ServerPhase::loading ? "server is still loading weights"
                                                                : "server is shutting down";
        finish_async(req, handle, route_id,
                     fail(503, msg, {{"Retry-After", "2"}}, "service_unavailable"), req_id, t0);
    }
    return pin;
}

std::shared_ptr<SyncCancelToken> Server::attach_sync_disconnect(AsyncResponseHandle handle) {
    const std::shared_ptr<SyncCancelToken> token = router_.make_sync_cancel_token();
    OnDisconnect disc;
    disc.notify = [](const std::shared_ptr<void>& ctx) noexcept {
        if (auto* tok = static_cast<SyncCancelToken*>(ctx.get())) {
            tok->trigger_disconnect();
        }
    };
    disc.notify_ctx = std::static_pointer_cast<void>(token);
    handle.set_disconnect(std::move(disc));
    if (handle.is_closed()) token->trigger_disconnect();
    return token;
}

void Server::collect_json_media_refs(nlohmann::json& j, std::string_view field,
                                     std::string_view fallback_ext, TempFiles& temps,
                                     std::vector<std::string>& out) {
    const std::string key(field);
    if (!j.contains(key) || j[key].is_null()) return;
    const auto resolve_entry = [&](const nlohmann::json& item) {
        if (item.is_string()) {
            out.push_back(resolve_media_input(field, item.get<std::string>(), fallback_ext, temps));
        } else if (item.is_object() && item.contains("data") && item["data"].is_string()) {
            out.push_back(
                resolve_media_input(field, item["data"].get<std::string>(), fallback_ext, temps));
        } else {
            throw ServeError(400, "'" + key + "' entries must be strings or objects with 'data'",
                             key);
        }
    };
    const auto& v = j[key];
    if (v.is_string() || v.is_object()) {
        resolve_entry(v);
    } else if (v.is_array()) {
        for (const auto& item : v) resolve_entry(item);
    } else {
        throw ServeError(400, "'" + key + "' must be a string, object, or array", key);
    }
    j.erase(key);
}

void Server::stream_pinned_file(const HttpRequest& req, AsyncResponseHandle handle,
                                ArtifactPin pin, std::string content_type,
                                std::string disposition_name, std::string_view req_id,
                                RouteId route_id, Clock::SteadyPoint t0) {
    os::FileReader file;
    try {
        file = os::FileReader(pin.local_path());
    } catch (const std::exception&) {
        finish_async(req, handle, route_id, fail(404, "artifact file missing"), req_id, t0);
        return;
    }

    const std::uint64_t total_bytes = file.size_bytes();
    auto headers = base_headers(req_id);
    if (!disposition_name.empty() && !auth::has_crlf(disposition_name) &&
        disposition_name.find('"') == std::string::npos &&
        disposition_name.find('\\') == std::string::npos) {
        headers.emplace_back("Content-Disposition", "inline; filename=\"" + disposition_name + "\"");
    }

    auto stream =
        std::make_shared<FileBodyStream>(io_pool_, std::move(file), handle, std::move(pin));
    metrics_.record_request(route_id, 200);
    const double wall_ms = std::chrono::duration<double, std::milli>(clock_.steady_now() - t0).count();
    log_request(req_id, req.method, req.path, 200, wall_ms);
    handle.start_stream(200, std::move(content_type), total_bytes, std::move(stream),
                        std::move(headers));
}

std::optional<std::string> Server::query_param(std::string_view query, std::string_view key) {
    std::size_t pos = 0;
    while (pos < query.size()) {
        std::size_t amp = query.find('&', pos);
        if (amp == std::string_view::npos) amp = query.size();
        const std::string_view part = query.substr(pos, amp - pos);
        const std::size_t eq = part.find('=');
        const std::string_view k = eq == std::string_view::npos ? part : part.substr(0, eq);
        if (k == key) {
            return eq == std::string_view::npos ? std::string{}
                                                : percent_decode(part.substr(eq + 1));
        }
        pos = amp + 1;
    }
    return std::nullopt;
}

bool Server::is_multipart_request(const HttpRequest& req) noexcept {
    const std::string_view ct = parse::trim(req.header("Content-Type"));
    return ascii_istarts_with(ct, "multipart/form-data");
}

std::string Server::safe_url_base(const HttpRequest& req) {
    std::string proto = parse::ascii_lower(parse::trim(req.header("X-Forwarded-Proto")));
    if (const std::size_t comma = proto.find(','); comma != std::string::npos) proto.erase(comma);
    if (auth::has_crlf(proto)) {
        throw ServeError(400, "invalid X-Forwarded-Proto header", "X-Forwarded-Proto");
    }
    if (proto != "http" && proto != "https") proto = "http";
    const std::string host(parse::trim(req.header("Host")));
    if (auth::has_crlf(host)) {
        throw ServeError(400, "invalid Host header", "Host");
    }
    return proto + "://" + (host.empty() ? std::string("127.0.0.1") : host);
}

std::string Server::read_file_bytes(const fs::path& path) {
    os::FileReader reader(path);
    const std::uint64_t expected = reader.size_bytes();
    std::string out;
    out.reserve(static_cast<std::size_t>(expected));
    std::array<std::byte, 16384> buf{};
    for (;;) {
        const std::size_t got = reader.read_some(buf);
        if (got == 0) break;
        out.append(reinterpret_cast<const char*>(buf.data()), got);
    }
    return out;
}

int Server::parse_int_range(std::string_view raw, std::string_view param, int lo, int hi) {
    int value = 0;
    try {
        value = parse::number<int>(param, raw, parse::trim(raw));
    } catch (const std::exception&) {
        throw ServeError(400, "'" + std::string(param) + "' must be an integer in " +
                                  std::to_string(lo) + ".." + std::to_string(hi),
                         std::string(param));
    }
    if (value < lo || value > hi) {
        throw ServeError(400, "'" + std::string(param) + "' must be in " + std::to_string(lo) +
                                  ".." + std::to_string(hi),
                         std::string(param));
    }
    return value;
}

int Server::parse_json_int_range(const nlohmann::json& v, const char* param, int lo, int hi) {
    if (!v.is_number_integer() || v.is_boolean()) {
        throw ServeError(400, "'" + std::string(param) + "' must be an integer in " +
                                  std::to_string(lo) + ".." + std::to_string(hi),
                         param);
    }
    if (v.is_number_unsigned()) {
        const std::uint64_t u = v.get<std::uint64_t>();
        if ((lo >= 0 && u < static_cast<std::uint64_t>(lo)) || hi < 0 ||
            u > static_cast<std::uint64_t>(hi)) {
            throw ServeError(400, "'" + std::string(param) + "' must be in " + std::to_string(lo) +
                                      ".." + std::to_string(hi),
                             param);
        }
        return static_cast<int>(u);
    }
    const std::int64_t iv = v.get<std::int64_t>();
    if (iv < lo || iv > hi) {
        throw ServeError(400, "'" + std::string(param) + "' must be in " + std::to_string(lo) +
                                  ".." + std::to_string(hi),
                         param);
    }
    return static_cast<int>(iv);
}

}  // namespace tela::serve
