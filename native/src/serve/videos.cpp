#include "serve/http.h"

#include "core/fetch.h"
#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::serve {
namespace {

namespace fs = std::filesystem;

constexpr double k_default_video_fps = 24.0;
constexpr double k_default_video_seconds = 4.0;
constexpr std::string_view k_default_video_size = "720x1280";

std::optional<std::string_view> video_ref_fallback_ext(std::string_view norm) noexcept {
    if (norm == "input_reference" || norm == "image" || norm == "image[]" || norm == "images" ||
        norm == "ref" || norm == "refs") {
        return ".png";
    }
    if (norm == "video" || norm == "videos") return ".mp4";
    if (norm == "audio" || norm == "audios") return ".wav";
    return std::nullopt;
}

double parse_positive_double(std::string_view raw, std::string_view param) {
    double v = 0.0;
    try {
        v = parse::positive<double>(param, raw, parse::trim(raw));
    } catch (const std::exception&) {
        throw ServeError(400, "'" + std::string(param) + "' must be a positive number",
                         std::string(param));
    }
    return v;
}

struct SseCounterPin {
    std::atomic<int>* counter = nullptr;

    explicit SseCounterPin(std::atomic<int>* c) noexcept : counter(c) {
        if (counter != nullptr) counter->fetch_add(1, std::memory_order_acq_rel);
    }
    ~SseCounterPin() noexcept {
        if (counter != nullptr) counter->fetch_sub(1, std::memory_order_acq_rel);
    }
    SseCounterPin(const SseCounterPin&) = delete;
    SseCounterPin& operator=(const SseCounterPin&) = delete;
};

}  // namespace

void Server::on_videos_create(const HttpRequest& req, std::string_view remix_from,
                              AsyncResponseHandle handle, std::string_view req_id,
                              RouteId route_id, Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;

    RequestPin pin = admit_or_reject_503(req, handle, route_id, req_id, t0);
    if (!pin) return;

    JobSpec spec;
    std::string fallback_model;
    std::string fallback_size;
    int fallback_frames = 0;
    double fallback_seconds = 0.0;
    double fallback_fps = k_default_video_fps;

    if (!remix_from.empty()) {
        ArtifactPin src_pin = jobs_.pin_artifact(remix_from);
        const std::optional<JobSnapshot> src_snap = jobs_.get(remix_from);
        if (!src_pin) {
            if (!src_snap.has_value()) {
                throw ServeError(404, "video job not found: " + std::string(remix_from),
                                 "video_id", "not_found");
            }
            throw ServeError(400, "video job must be completed before remixing", "video_id",
                             "invalid_value");
        }
        spec.remixed_from_video_id = std::string(remix_from);
        spec.payload_json["remix_source_path"] = parse::utf8_from_path(src_pin.local_path());
        spec.ref_pins.push_back(std::move(src_pin));
        if (src_snap.has_value()) {
            fallback_model = src_snap->model;
            fallback_size = src_snap->size_label;
            fallback_frames = src_snap->frames;
            fallback_seconds = src_snap->seconds;
            if (src_snap->fps > 0.0) fallback_fps = src_snap->fps;
        }
    }

    std::optional<std::string> size_val;
    std::optional<int> width_val;
    std::optional<int> height_val;
    bool has_shots = false;
    nlohmann::json refs_json = nlohmann::json::array();

    if (is_multipart_request(req)) {
        const MultipartResult mp = MultipartForm::parse(req.header("Content-Type"), req.body);
        if (!mp.ok) throw ServeError(mp.status, mp.error);

        for (const MultipartPart& part : mp.form.parts()) {
            const std::string norm = parse::ascii_lower(part.name);
            if (norm == "model") {
                spec.model = std::string(parse::trim(part.bytes()));
            } else if (norm == "prompt") {
                spec.prompt = std::string(part.bytes());
            } else if (norm == "size") {
                size_val = std::string(part.bytes());
            } else if (norm == "width") {
                width_val = parse_int_range(part.bytes(), "width", 1, 16384);
            } else if (norm == "height") {
                height_val = parse_int_range(part.bytes(), "height", 1, 16384);
            } else if (norm == "frames") {
                spec.frames = parse_int_range(part.bytes(), "frames", 1, 10000);
            } else if (norm == "seconds") {
                spec.seconds = parse_positive_double(part.bytes(), "seconds");
            } else if (norm == "fps") {
                spec.fps = parse_positive_double(part.bytes(), "fps");
            } else if (norm == "shots") {
                nlohmann::json arr = parse::json_checked(part.bytes());
                if (!arr.is_array() || arr.empty()) {
                    throw ServeError(400, "'shots' must be a non-empty JSON array", "shots");
                }
                has_shots = true;
                spec.payload_json["shots"] = std::move(arr);
            } else if (norm == "input_reference[file_id]") {
                throw ServeError(
                    400,
                    "Files API 'file_id' is not supported for 'input_reference'; pass a data URI or multipart upload",
                    "input_reference", "invalid_value");
            } else if (norm == "input_reference[image_url]") {
                refs_json.push_back(
                    resolve_media_input("input_reference", part.bytes(), ".png", spec.temp_files));
            } else if (const auto ext = video_ref_fallback_ext(norm)) {
                if (part.is_binary()) {
                    const fs::path p =
                        materialize_upload(part.name, part.bytes(), part.filename,
                                           part.content_type, *ext, spec.temp_files);
                    refs_json.push_back(parse::utf8_from_path(p));
                } else {
                    refs_json.push_back(
                        resolve_media_input(part.name, part.bytes(), *ext, spec.temp_files));
                }
            } else {
                spec.payload_json[part.name] = std::string(part.bytes());
            }
        }
    } else {
        nlohmann::json j = parse_json_object(req.body);
        if (j.contains("model") && !j["model"].is_null()) {
            if (!j["model"].is_string()) throw ServeError(400, "'model' must be a string", "model");
            spec.model = j["model"].get<std::string>();
            j.erase("model");
        }
        if (j.contains("prompt") && !j["prompt"].is_null()) {
            if (!j["prompt"].is_string()) {
                throw ServeError(400, "'prompt' must be a string", "prompt");
            }
            spec.prompt = j["prompt"].get<std::string>();
            j.erase("prompt");
        }
        if (j.contains("size") && !j["size"].is_null()) {
            if (!j["size"].is_string()) throw ServeError(400, "'size' must be a string", "size");
            size_val = j["size"].get<std::string>();
            j.erase("size");
        }
        if (j.contains("width") && !j["width"].is_null()) {
            width_val = parse_json_int_range(j["width"], "width", 1, 16384);
            j.erase("width");
        }
        if (j.contains("height") && !j["height"].is_null()) {
            height_val = parse_json_int_range(j["height"], "height", 1, 16384);
            j.erase("height");
        }
        if (j.contains("frames") && !j["frames"].is_null()) {
            spec.frames = parse_json_int_range(j["frames"], "frames", 1, 10000);
            j.erase("frames");
        }
        if (j.contains("seconds") && !j["seconds"].is_null()) {
            if (j["seconds"].is_string()) {
                spec.seconds = parse_positive_double(j["seconds"].get<std::string>(), "seconds");
            } else if (j["seconds"].is_number() && !j["seconds"].is_boolean()) {
                spec.seconds = j["seconds"].get<double>();
                if (!std::isfinite(spec.seconds) || spec.seconds <= 0.0) {
                    throw ServeError(400, "'seconds' must be a positive number", "seconds");
                }
            } else {
                throw ServeError(400, "'seconds' must be a positive number", "seconds");
            }
            j.erase("seconds");
        }
        if (j.contains("fps") && !j["fps"].is_null()) {
            if (!j["fps"].is_number() || j["fps"].is_boolean()) {
                throw ServeError(400, "'fps' must be a positive number", "fps");
            }
            spec.fps = j["fps"].get<double>();
            if (!std::isfinite(spec.fps) || spec.fps <= 0.0) {
                throw ServeError(400, "'fps' must be a positive number", "fps");
            }
            j.erase("fps");
        }
        if (j.contains("shots") && !j["shots"].is_null()) {
            if (!j["shots"].is_array() || j["shots"].empty()) {
                throw ServeError(400, "'shots' must be a non-empty array", "shots");
            }
            has_shots = true;
            spec.payload_json["shots"] = std::move(j["shots"]);
            j.erase("shots");
        }
        if (j.contains("input_reference") && !j["input_reference"].is_null()) {
            const auto& ir = j["input_reference"];
            if (ir.is_string()) {
                refs_json.push_back(resolve_media_input(
                    "input_reference", ir.get<std::string>(), ".png", spec.temp_files));
            } else if (ir.is_object()) {
                if (ir.contains("file_id") && !ir["file_id"].is_null()) {
                    throw ServeError(
                        400,
                        "Files API 'file_id' is not supported for 'input_reference'; pass 'image_url' or multipart upload",
                        "input_reference", "invalid_value");
                }
                if (!ir.contains("image_url") || !ir["image_url"].is_string()) {
                    throw ServeError(400, "'input_reference' object requires string 'image_url'",
                                     "input_reference", "invalid_value");
                }
                refs_json.push_back(resolve_media_input(
                    "input_reference", ir["image_url"].get<std::string>(), ".png",
                    spec.temp_files));
            } else {
                throw ServeError(400, "'input_reference' must be a string or object",
                                 "input_reference");
            }
            j.erase("input_reference");
        }
        std::vector<std::string> collected_refs;
        for (const auto& [field, ext] :
             std::array<std::pair<const char*, const char*>, 4>{
                 {{"refs", ".png"}, {"images", ".png"}, {"videos", ".mp4"}, {"audios", ".wav"}}}) {
            collect_json_media_refs(j, field, ext, spec.temp_files, collected_refs);
        }
        for (std::string& r : collected_refs) refs_json.push_back(std::move(r));
        for (auto& [k, v] : j.items()) spec.payload_json[k] = std::move(v);
    }

    if (!refs_json.empty()) spec.payload_json["refs"] = std::move(refs_json);

    if (has_shots && !remix_from.empty()) {
        throw ServeError(400, "shots cannot be combined with remix", "shots");
    }
    if (has_shots && !parse::trim(spec.prompt).empty()) {
        throw ServeError(400, "shots cannot be combined with prompt", "shots");
    }
    if (!has_shots && parse::trim(spec.prompt).empty()) {
        throw ServeError(400,
                         is_multipart_request(req) ? "missing required field 'prompt'"
                                                   : "missing required string field 'prompt'",
                         "prompt");
    }
    if (width_val.has_value() != height_val.has_value()) {
        const char* param = width_val ? "width" : "height";
        const char* missing = width_val ? "height" : "width";
        throw ServeError(400, "'" + std::string(param) + "' requires '" + missing + "'", param);
    }

    if (width_val && height_val) {
        spec.size_label = std::to_string(*width_val) + "x" + std::to_string(*height_val);
    } else if (size_val && !size_val->empty()) {
        int w = 0;
        int h = 0;
        if (!parse_size_dims(*size_val, w, h)) {
            throw ServeError(400, "invalid 'size' format (expected WxH)", "size");
        }
        spec.size_label = std::to_string(w) + "x" + std::to_string(h);
    } else if (!fallback_size.empty()) {
        spec.size_label = fallback_size;
    } else {
        spec.size_label = std::string(k_default_video_size);
    }

    if (spec.model.empty()) {
        spec.model = !fallback_model.empty() ? fallback_model : router_.default_model();
    }
    if (spec.fps <= 0.0) spec.fps = fallback_fps;
    if (spec.frames == 0 && spec.seconds <= 0.0) {
        if (fallback_frames > 0) spec.frames = fallback_frames;
        if (fallback_seconds > 0.0) spec.seconds = fallback_seconds;
    }
    if (spec.frames == 0 && spec.seconds > 0.0) {
        spec.frames = std::max(1, static_cast<int>(std::nearbyint(spec.seconds * spec.fps)));
    }
    if (spec.seconds <= 0.0) {
        spec.seconds =
            spec.frames > 0 ? (static_cast<double>(spec.frames) / spec.fps) : k_default_video_seconds;
    }

    spec.id = next_id("vid");
    spec.output_path = work_dir_ / parse::path_from_utf8(spec.id + ".mp4");

    const std::optional<JobSnapshot> queued = router_.enqueue_video(std::move(spec));
    if (!queued.has_value()) {
        metrics_.record_rejection(RejectReason::queue_full);
        finish_async(req, handle, route_id,
                     fail(503, "video job queue is full", {{"Retry-After", "5"}},
                          "service_unavailable"),
                     req_id, t0);
        return;
    }
    finish_async(req, handle, route_id, json_response(202, format_video_job_json(*queued)), req_id,
                 t0);
}

HttpResponse Server::on_videos_list(const HttpRequest& req) {
    int limit = 20;
    if (const auto raw_limit = query_param(req.query, "limit")) {
        limit = parse_int_range(*raw_limit, "limit", 1, 100);
    }
    const std::string after = query_param(req.query, "after").value_or(std::string{});
    const std::string order =
        parse::ascii_lower(query_param(req.query, "order").value_or(std::string("desc")));
    if (order != "asc" && order != "desc") {
        throw ServeError(400, "'order' must be asc or desc", "order");
    }

    const JobListPage page = jobs_.list(static_cast<std::size_t>(limit), after, order == "asc");
    nlohmann::json data = nlohmann::json::array();
    for (const JobSnapshot& snap : page.items) {
        data.push_back(format_video_job_json(snap));
    }
    return json_response(200,
                         {{"object", "list"},
                          {"data", std::move(data)},
                          {"first_id", page.first_id ? nlohmann::json(*page.first_id)
                                                     : nlohmann::json(nullptr)},
                          {"last_id", page.last_id ? nlohmann::json(*page.last_id)
                                                   : nlohmann::json(nullptr)},
                          {"has_more", page.has_more}});
}

HttpResponse Server::on_videos_get(std::string_view video_id) {
    const std::optional<JobSnapshot> snap = jobs_.get(video_id);
    if (!snap.has_value()) {
        return fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt, "id");
    }
    std::vector<std::pair<std::string, std::string>> headers;
    if (snap->status == JobStatus::queued || snap->status == JobStatus::in_progress) {
        headers.emplace_back("openai-poll-after-ms", "1000");
    }
    return json_response(200, format_video_job_json(*snap), std::move(headers));
}

void Server::on_videos_content(const HttpRequest& req, std::string_view video_id,
                               AsyncResponseHandle handle, std::string_view req_id,
                               Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;
    if (const auto variant = query_param(req.query, "variant")) {
        const std::string low = parse::ascii_lower(*variant);
        if (!low.empty() && low != "video") {
            throw ServeError(400, "unsupported variant '" + low + "'", "variant");
        }
    }

    const std::optional<JobSnapshot> snap = jobs_.get(video_id);
    if (!snap.has_value()) {
        finish_async(req, handle, RouteId::videos_content,
                     fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt,
                          "id"),
                     req_id, t0);
        return;
    }
    if (snap->status == JobStatus::failed || snap->status == JobStatus::cancelled) {
        finish_async(req, handle, RouteId::videos_content,
                     fail(400, "video job failed; no content available", {}, "video_failed", "id"),
                     req_id, t0);
        return;
    }
    if (snap->status != JobStatus::completed) {
        finish_async(req, handle, RouteId::videos_content,
                     fail(409, "video job is not completed yet", {{"x-should-retry", "false"}},
                          std::nullopt, "id"),
                     req_id, t0);
        return;
    }

    ArtifactPin pin = jobs_.pin_artifact(video_id);
    if (!pin) {
        finish_async(req, handle, RouteId::videos_content,
                     fail(404, "video artifact missing: " + std::string(video_id), {},
                          std::nullopt, "id"),
                     req_id, t0);
        return;
    }
    stream_pinned_file(req, std::move(handle), std::move(pin), "video/mp4",
                       std::string(video_id) + ".mp4", req_id, RouteId::videos_content, t0);
}

HttpResponse Server::on_videos_preview(std::string_view video_id) {
    const std::optional<JobSnapshot> snap = jobs_.get(video_id);
    if (!snap.has_value()) {
        return fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt, "id");
    }
    if (is_terminal(snap->status)) {
        return fail(404, "preview is only available while a video job is in_progress", {},
                    "preview_unavailable", "id");
    }
    if (snap->status != JobStatus::in_progress || !snap->preview.png ||
        snap->preview.png->empty()) {
        return fail(404, "no preview frame available yet", {}, "preview_not_ready", "id");
    }

    HttpResponse res;
    res.status = 200;
    res.content_type = "image/png";
    res.body = *snap->preview.png;
    res.set_header("Cache-Control", "no-store");
    res.set_header("X-Tela-Preview-Step", std::to_string(snap->preview.step));
    res.set_header("X-Tela-Preview-Steps", std::to_string(snap->preview.steps));
    res.set_header("X-Tela-Preview-Seq", std::to_string(snap->preview.seq));
    return res;
}

void Server::on_videos_events(const HttpRequest& req, std::string_view video_id,
                              AsyncResponseHandle handle, std::string_view req_id,
                              Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;
    auto sse_pin = std::make_shared<SseCounterPin>(&active_sse_streams_);
    auto headers = base_headers(req_id);
    const bool attached = VideoSse::attach(
        jobs_, video_id, handle, std::move(headers),
        [sse_pin = std::move(sse_pin)](const JobSnapshot& snap) {
            (void)sse_pin;
            return format_video_sse_event(snap);
        });
    if (!attached) {
        finish_async(req, handle, RouteId::videos_events,
                     fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt,
                          "id"),
                     req_id, t0);
        return;
    }
    metrics_.record_request(RouteId::videos_events, 200);
    const double wall_ms = std::chrono::duration<double, std::milli>(clock_.steady_now() - t0).count();
    log_request(req_id, req.method, req.path, 200, wall_ms);
}

HttpResponse Server::on_videos_delete(std::string_view video_id) {
    JobSnapshot snap;
    const DeleteResult res = jobs_.erase(video_id, &snap);
    switch (res) {
        case DeleteResult::ok:
            if (snap.status == JobStatus::cancelled) {
                (void)router_.cancel_video_job(video_id);
            }
            return json_response(
                200, {{"id", std::string(video_id)}, {"object", "video.deleted"}, {"deleted", true}});
        case DeleteResult::not_found:
            return fail(404, "video job not found: " + std::string(video_id), {}, std::nullopt,
                        "id");
        case DeleteResult::conflict:
            return fail(409, "cannot delete a video job while in_progress",
                        {{"x-should-retry", "false"}}, std::nullopt, "id");
    }
    return fail(500, "unexpected delete result");
}

void Server::on_legacy_render(const HttpRequest& req, AsyncResponseHandle handle,
                              std::string_view req_id, Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;
    if (!config_.allow_legacy_render) {
        finish_async(req, handle, RouteId::legacy_render,
                     fail(404,
                          "legacy POST /render is disabled (pass --allow-legacy-render to enable)"),
                     req_id, t0);
        return;
    }

    RequestPin pin = admit_or_reject_503(req, handle, RouteId::legacy_render, req_id, t0);
    if (!pin) return;

    try {
        nlohmann::json body = parse_json_object(req.body);
        if (!body.contains("out") || !body["out"].is_string() ||
            parse::trim(body["out"].get<std::string>()).empty()) {
            throw ServeError(400, "missing required string field 'out'", "out");
        }
        LegacyRenderRequest legacy_req;
        legacy_req.out = body["out"].get<std::string>();
        legacy_req.body_json = std::move(body);

        const std::shared_ptr<SyncCancelToken> sync_token = attach_sync_disconnect(handle);
        if (sync_token->is_cancelled()) return;

        const LegacyRenderResult rr = router_.run_sync_legacy(legacy_req, sync_token);
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(200,
                                   {{"ok", true},
                                    {"out", rr.out},
                                    {"frames", rr.frames},
                                    {"width", rr.width},
                                    {"height", rr.height},
                                    {"wall_ms", rr.wall_ms},
                                    {"dit_ms", rr.dit_ms},
                                    {"encode_ms", rr.encode_ms},
                                    {"decode_ms", rr.decode_ms},
                                    {"io_ms", rr.io_ms},
                                    {"cache_hit", rr.cache_hit}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    } catch (const ServeError& e) {
        if (e.status == 499 && handle.is_closed()) return;
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(e.status, {{"ok", false}, {"error", e.what()}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    } catch (const parse::ValidationError& e) {
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(400, {{"ok", false}, {"error", e.what()}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    } catch (const std::exception& e) {
        finish_async(req, handle, RouteId::legacy_render,
                     json_response(500, {{"ok", false}, {"error", e.what()}},
                                   {{"Deprecation", "true"}}),
                     req_id, t0);
    }
}

}  // namespace tela::serve
