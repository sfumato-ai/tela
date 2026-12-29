#pragma once

#include "serve/admin.h"
#include "serve/auth.h"
#include "serve/jobs.h"
#include "serve/multipart.h"
#include "serve/protocol.h"
#include "serve/router.h"
#include "serve/routes.h"
#include "serve/transport.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::serve {

struct ServerOptions {
    std::string host = "127.0.0.1";
    int port = 0;
    std::filesystem::path work_dir;
    std::string api_key;
    std::string cors_origin;
    std::string log_format = "text";
    bool log_requests = false;
    std::function<void(std::string_view)> log_sink;
    std::size_t max_body_mb = 64;
    std::size_t max_video_jobs = 64;
    std::size_t max_image_artifacts = 64;
    std::int64_t job_ttl_s = 3600;
    std::size_t max_work_mb = 0;
    bool allow_local_paths = false;
    bool allow_legacy_render = false;
    bool allow_cancel_in_progress = true;
    bool start_free = false;
    bool initially_ready = true;
    std::int64_t idle_unload_s = 0;
    int max_connections = 1024;
    int reactor_shards = 0;
    int parse_threads = 0;
    int io_threads = 0;
    std::int64_t drain_timeout_s = 30;
    bool virtual_clock = false;
};

class Server final : public HttpRoutes {
  public:
    Server(RenderBackend backend_in, ServerOptions options_in = {}, Clock* external_clock = nullptr);
    ~Server() noexcept override;

    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    bool bind();
    bool bind(std::string_view host, int port);
    int port() const noexcept { return http_.port(); }
    const std::string& host() const noexcept { return config_.host; }
    const std::filesystem::path& work_dir() const noexcept { return work_dir_; }

    void start();
    void run(const std::atomic<bool>* external_stop = nullptr);
    void set_ready(bool ready) noexcept;
    void set_default_model(std::string model);
    bool start_drain() noexcept;  // dead-wiring-ok: serve S3b API
    bool resume() noexcept;
    void stop() noexcept;

    ServerPhase phase() const noexcept { return gate_.phase(); }
    ModelPhase model_phase() const noexcept { return router_.phase(); }  // dead-wiring-ok: serve S3b API
    ServerStats stats() const noexcept { return http_.stats(); }
    const Metrics& metrics() const noexcept { return metrics_; }
    JobStore& jobs() noexcept { return jobs_; }
    const JobStore& jobs() const noexcept { return jobs_; }
    RenderRouter& router() noexcept { return router_; }  // dead-wiring-ok: serve S3b API
    const RenderRouter& router() const noexcept { return router_; }  // dead-wiring-ok: serve S3b API
    void notify_clock_advanced() noexcept { router_.notify_clock_advanced(); }

    bool is_fast(const HttpRequest& req) const noexcept override;
    HttpResponse on_fast(const HttpRequest& req) override;
    void on_async(HttpRequest req, AsyncResponseHandle handle) override;
    std::size_t max_body_bytes(const HttpRequest& head) const noexcept override;
    std::string format_error_body(std::string_view path, int status,
                                  std::string_view message) const override;
    void on_reject(int status) noexcept override;

  private:
    ReadySnapshot ready_snapshot() const noexcept;
    HealthSnapshot health_snapshot() const;
    MetricsSnapshot metrics_snapshot() const;

    HttpResponse on_models(std::string_view model_id) const;
    HttpResponse on_refmods() const;
    HttpResponse on_free();

    void on_images_generations(const HttpRequest& req, AsyncResponseHandle handle,
                               std::string_view req_id, Clock::SteadyPoint t0);
    void on_images_edits(const HttpRequest& req, AsyncResponseHandle handle,
                         std::string_view req_id, Clock::SteadyPoint t0);
    void on_images_render(const HttpRequest& req, AsyncResponseHandle handle, bool is_edit,
                          std::string_view req_id, RouteId route_id, Clock::SteadyPoint t0);
    void on_images_content(const HttpRequest& req, std::string_view image_id,
                           AsyncResponseHandle handle, std::string_view req_id,
                           Clock::SteadyPoint t0);

    void on_videos_create(const HttpRequest& req, std::string_view remix_from,
                          AsyncResponseHandle handle, std::string_view req_id, RouteId route_id,
                          Clock::SteadyPoint t0);
    HttpResponse on_videos_list(const HttpRequest& req);
    HttpResponse on_videos_get(std::string_view video_id);
    void on_videos_content(const HttpRequest& req, std::string_view video_id,
                           AsyncResponseHandle handle, std::string_view req_id,
                           Clock::SteadyPoint t0);
    HttpResponse on_videos_preview(std::string_view video_id);
    void on_videos_events(const HttpRequest& req, std::string_view video_id,
                          AsyncResponseHandle handle, std::string_view req_id,
                          Clock::SteadyPoint t0);
    HttpResponse on_videos_delete(std::string_view video_id);
    void on_legacy_render(const HttpRequest& req, AsyncResponseHandle handle,
                          std::string_view req_id, Clock::SteadyPoint t0);

    HttpResponse fail(int status, std::string_view message,
                      std::vector<std::pair<std::string, std::string>> headers = {},
                      std::optional<std::string_view> code = std::nullopt,
                      std::optional<std::string_view> param = std::nullopt) const;

    std::string next_id(std::string_view prefix);
    std::string resolve_request_id(const HttpRequest& req, bool& valid_out);
    std::vector<std::pair<std::string, std::string>> base_headers(std::string_view req_id) const;
    void apply_base_headers(HttpResponse& res, std::string_view req_id) const;
    bool check_auth(const HttpRequest& req, RouteId route_id) const noexcept;
    HttpResponse make_not_found_or_405(std::string_view method, std::string_view path) const;
    void finish_async(const HttpRequest& req, AsyncResponseHandle handle, RouteId route_id,
                      HttpResponse res, std::string_view req_id, Clock::SteadyPoint t0);
    void log_request(std::string_view req_id, std::string_view method, std::string_view path,
                     int status, double wall_ms) const;

    std::filesystem::path materialize_upload(std::string_view param, std::string_view bytes,
                                             std::string_view filename,
                                             std::string_view content_type,
                                             std::string_view fallback_ext, TempFiles& temps);
    std::string resolve_media_input(std::string_view param, std::string_view raw,
                                    std::string_view fallback_ext, TempFiles& temps);
    RequestPin admit_or_reject_503(const HttpRequest& req, AsyncResponseHandle handle,
                                   RouteId route_id, std::string_view req_id,
                                   Clock::SteadyPoint t0);
    std::shared_ptr<SyncCancelToken> attach_sync_disconnect(AsyncResponseHandle handle);
    void collect_json_media_refs(nlohmann::json& j, std::string_view field,
                                 std::string_view fallback_ext, TempFiles& temps,
                                 std::vector<std::string>& out);
    void stream_pinned_file(const HttpRequest& req, AsyncResponseHandle handle, ArtifactPin pin,
                            std::string content_type, std::string disposition_name,
                            std::string_view req_id, RouteId route_id, Clock::SteadyPoint t0);

    static std::optional<std::string> query_param(std::string_view query, std::string_view key);
    static bool is_multipart_request(const HttpRequest& req) noexcept;
    static std::string safe_url_base(const HttpRequest& req);
    static std::string read_file_bytes(const std::filesystem::path& path);
    static std::string infer_extension(std::string_view filename, std::string_view content_type,
                                       std::string_view fallback_ext);
    static int parse_int_range(std::string_view raw, std::string_view param, int lo, int hi);
    static int parse_json_int_range(const nlohmann::json& v, const char* param, int lo, int hi);

    ServerOptions config_;
    Clock owned_clock_;
    Clock& clock_;
    std::filesystem::path work_dir_;
    bool owns_work_dir_ = false;
    std::atomic<std::uint64_t> seq_{0};
    std::atomic<int> active_sse_streams_{0};

    ServerGate gate_;
    Metrics metrics_;
    TaskPool io_pool_;
    JobStore jobs_;
    RenderRouter router_;
    AsyncServer http_;

    mutable std::mutex stop_mu_;
    std::condition_variable stop_cv_;
    bool bound_ = false;
    bool started_ = false;
    bool stopping_ = false;
    bool stopped_ = false;
};

}  // namespace tela::serve
