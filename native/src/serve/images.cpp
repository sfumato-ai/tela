#include "serve/http.h"

#include "core/base64.h"
#include "core/fetch.h"
#include "core/parse.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::serve {
namespace {

namespace fs = std::filesystem;

constexpr std::array<std::string_view, 9> k_ignored_image_keys = {
    "quality", "background", "style", "user", "partial_images", "input_fidelity",
    "moderation", "safety_identifier", "complexity",
};

constexpr int k_max_mask_px = 256;

bool is_ignored_image_key(std::string_view key) noexcept {
    for (std::string_view k : k_ignored_image_keys) {
        if (key == k) return true;
    }
    return false;
}

bool is_image_ref_field(std::string_view norm) noexcept {
    return norm == "image" || norm == "image[]" || norm == "images" || norm == "ref" ||
           norm == "refs";
}

struct MaskModifiers {
    bool invert = false;
    int grow = 0;
    int feather = 0;
};

std::string build_mask_suffix(const MaskModifiers& mods, bool has_mask) {
    std::string suffix;
    if (mods.invert) suffix += ":invert";
    if (mods.grow > 0) suffix += ":grow=" + std::to_string(mods.grow);
    if (mods.feather > 0) suffix += ":feather=" + std::to_string(mods.feather);
    if (!suffix.empty() && !has_mask) {
        throw ServeError(400, "mask_invert/mask_grow/mask_feather require 'mask' or 'inpaint_mask'",
                         "inpaint_mask");
    }
    return suffix;
}

struct ParsedImageBody {
    ImageRenderRequest req;
    int count = 1;
};

void apply_geometry(ImageRenderRequest& dst, const std::optional<std::string>& size_val,
                    const std::optional<int>& width_val, const std::optional<int>& height_val) {
    if (size_val && !size_val->empty()) {
        int w = 0;
        int h = 0;
        if (!parse_size_dims(*size_val, w, h)) {
            throw ServeError(400, "invalid 'size' format (expected WxH)", "size");
        }
        dst.size = std::to_string(w) + "x" + std::to_string(h);
        dst.width = w;
        dst.height = h;
    }
    if (width_val.has_value() != height_val.has_value()) {
        const char* param = width_val ? "width" : "height";
        const char* missing = width_val ? "height" : "width";
        throw ServeError(400, "'" + std::string(param) + "' requires '" + missing + "'", param);
    }
    if (width_val && height_val) {
        dst.width = *width_val;
        dst.height = *height_val;
        dst.size = std::to_string(dst.width) + "x" + std::to_string(dst.height);
    }
}

void assign_mask_once(std::string& dst, std::string value, std::string_view param) {
    if (!dst.empty()) {
        throw ServeError(400, "cannot pass both 'mask' and 'inpaint_mask'", std::string(param));
    }
    dst = std::move(value);
}

}  // namespace

void Server::on_images_generations(const HttpRequest& req, AsyncResponseHandle handle,
                                   std::string_view req_id, Clock::SteadyPoint t0) {
    on_images_render(req, std::move(handle), false, req_id, RouteId::images_generations, t0);
}

void Server::on_images_edits(const HttpRequest& req, AsyncResponseHandle handle,
                             std::string_view req_id, Clock::SteadyPoint t0) {
    on_images_render(req, std::move(handle), true, req_id, RouteId::images_edits, t0);
}

void Server::on_images_render(const HttpRequest& req, AsyncResponseHandle handle, bool is_edit,
                              std::string_view req_id, RouteId route_id, Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;

    RequestPin pin = admit_or_reject_503(req, handle, route_id, req_id, t0);
    if (!pin) return;

    TempFiles temps;
    ParsedImageBody parsed;
    parsed.req.is_edit = is_edit;

    if (is_multipart_request(req)) {
        if (!is_edit) {
            throw ServeError(400, "multipart/form-data is only supported on /v1/images/edits");
        }
        const MultipartResult mp = MultipartForm::parse(req.header("Content-Type"), req.body);
        if (!mp.ok) {
            throw ServeError(mp.status, mp.error);
        }

        std::optional<std::string> size_val;
        std::optional<int> width_val;
        std::optional<int> height_val;
        MaskModifiers mask_mods{};
        bool has_prompt = false;

        for (const MultipartPart& part : mp.form.parts()) {
            const std::string norm = parse::ascii_lower(part.name);
            if (is_ignored_image_key(norm)) continue;
            if (norm == "model") {
                parsed.req.model = std::string(parse::trim(part.bytes()));
            } else if (norm == "prompt") {
                parsed.req.prompt = std::string(part.bytes());
                has_prompt = true;
            } else if (norm == "size") {
                size_val = std::string(part.bytes());
            } else if (norm == "width") {
                width_val = parse_int_range(part.bytes(), "width", 1, 16384);
            } else if (norm == "height") {
                height_val = parse_int_range(part.bytes(), "height", 1, 16384);
            } else if (norm == "n") {
                parsed.count = parse_int_range(part.bytes(), "n", 1, 10);
            } else if (norm == "seed") {
                try {
                    parsed.req.seed =
                        parse::number<std::uint64_t>("seed", part.bytes(), parse::trim(part.bytes()));
                } catch (const std::exception&) {
                    throw ServeError(400, "'seed' must be a non-negative integer", "seed");
                }
            } else if (norm == "response_format") {
                parsed.req.response_format = parse::ascii_lower(parse::trim(part.bytes()));
            } else if (norm == "output_format") {
                parsed.req.output_format = parse::ascii_lower(parse::trim(part.bytes()));
            } else if (norm == "output_compression") {
                parsed.req.output_compression =
                    parse_int_range(part.bytes(), "output_compression", 0, 100);
            } else if (norm == "stream") {
                if (parse::toggle("stream", parse::ascii_lower(parse::trim(part.bytes())))) {
                    throw ServeError(400, "stream=true is not supported", "stream");
                }
            } else if (norm == "mask_invert") {
                mask_mods.invert =
                    parse::toggle("mask_invert", parse::ascii_lower(parse::trim(part.bytes())));
            } else if (norm == "mask_grow") {
                mask_mods.grow = parse_int_range(part.bytes(), "mask_grow", 0, k_max_mask_px);
            } else if (norm == "mask_feather") {
                mask_mods.feather =
                    parse_int_range(part.bytes(), "mask_feather", 0, k_max_mask_px);
            } else if (is_image_ref_field(norm)) {
                if (part.is_binary()) {
                    const fs::path p = materialize_upload(part.name, part.bytes(), part.filename,
                                                          part.content_type, ".png", temps);
                    parsed.req.refs.push_back(parse::utf8_from_path(p));
                } else {
                    parsed.req.refs.push_back(
                        resolve_media_input(part.name, part.bytes(), ".png", temps));
                }
            } else if (norm == "mask" || norm == "inpaint_mask") {
                std::string path =
                    part.is_binary()
                        ? parse::utf8_from_path(materialize_upload(
                              part.name, part.bytes(), part.filename, part.content_type, ".png",
                              temps))
                        : resolve_media_input(part.name, part.bytes(), ".png", temps);
                assign_mask_once(parsed.req.mask_path, std::move(path), part.name);
            } else {
                parsed.req.extra_json[part.name] = std::string(part.bytes());
            }
        }
        if (!has_prompt || parse::trim(parsed.req.prompt).empty()) {
            throw ServeError(400, "missing required field 'prompt'", "prompt");
        }
        apply_geometry(parsed.req, size_val, width_val, height_val);
        parsed.req.mask_suffix = build_mask_suffix(mask_mods, !parsed.req.mask_path.empty());
    } else {
        nlohmann::json j = parse_json_object(req.body);
        if (j.contains("model") && !j["model"].is_null()) {
            if (!j["model"].is_string()) throw ServeError(400, "'model' must be a string", "model");
            parsed.req.model = j["model"].get<std::string>();
            j.erase("model");
        }
        if (j.contains("prompt") && !j["prompt"].is_null()) {
            if (!j["prompt"].is_string()) {
                throw ServeError(400, "'prompt' must be a string", "prompt");
            }
            parsed.req.prompt = j["prompt"].get<std::string>();
            j.erase("prompt");
        }
        if (parse::trim(parsed.req.prompt).empty()) {
            throw ServeError(400, "missing required string field 'prompt'", "prompt");
        }
        if (j.contains("n") && !j["n"].is_null()) {
            parsed.count = parse_json_int_range(j["n"], "n", 1, 10);
            j.erase("n");
        }
        if (j.contains("seed") && !j["seed"].is_null()) {
            if (!j["seed"].is_number_integer() || j["seed"].is_boolean()) {
                throw ServeError(400, "'seed' must be a non-negative integer", "seed");
            }
            if (!j["seed"].is_number_unsigned() && j["seed"].get<std::int64_t>() < 0) {
                throw ServeError(400, "'seed' must be a non-negative integer", "seed");
            }
            parsed.req.seed = j["seed"].get<std::uint64_t>();
            j.erase("seed");
        }
        if (j.contains("stream") && !j["stream"].is_null()) {
            if (!j["stream"].is_boolean() || j["stream"].get<bool>()) {
                throw ServeError(400, "stream=true is not supported", "stream");
            }
            j.erase("stream");
        }
        if (j.contains("output_compression") && !j["output_compression"].is_null()) {
            parsed.req.output_compression =
                parse_json_int_range(j["output_compression"], "output_compression", 0, 100);
            j.erase("output_compression");
        }
        if (j.contains("response_format") && !j["response_format"].is_null()) {
            if (!j["response_format"].is_string()) {
                throw ServeError(400, "'response_format' must be a string", "response_format");
            }
            parsed.req.response_format = parse::ascii_lower(j["response_format"].get<std::string>());
            j.erase("response_format");
        }
        if (j.contains("output_format") && !j["output_format"].is_null()) {
            if (!j["output_format"].is_string()) {
                throw ServeError(400, "'output_format' must be a string", "output_format");
            }
            parsed.req.output_format = parse::ascii_lower(j["output_format"].get<std::string>());
            j.erase("output_format");
        }
        for (std::string_view k : k_ignored_image_keys) j.erase(std::string(k));

        if (is_edit) {
            collect_json_media_refs(j, "image", ".png", temps, parsed.req.refs);
            collect_json_media_refs(j, "images", ".png", temps, parsed.req.refs);
        }
        collect_json_media_refs(j, "refs", ".png", temps, parsed.req.refs);

        MaskModifiers mask_mods{};
        if (j.contains("mask") && !j["mask"].is_null()) {
            if (!j["mask"].is_string()) throw ServeError(400, "'mask' must be a string", "mask");
            assign_mask_once(parsed.req.mask_path,
                             resolve_media_input("mask", j["mask"].get<std::string>(), ".png", temps),
                             "mask");
            j.erase("mask");
        }
        if (j.contains("inpaint_mask") && !j["inpaint_mask"].is_null()) {
            if (!j["inpaint_mask"].is_string()) {
                throw ServeError(400, "'inpaint_mask' must be a string", "inpaint_mask");
            }
            assign_mask_once(
                parsed.req.mask_path,
                resolve_media_input("inpaint_mask", j["inpaint_mask"].get<std::string>(), ".png",
                                    temps),
                "inpaint_mask");
            j.erase("inpaint_mask");
        }
        if (j.contains("mask_invert") && !j["mask_invert"].is_null()) {
            if (!j["mask_invert"].is_boolean()) {
                throw ServeError(400, "'mask_invert' must be boolean", "mask_invert");
            }
            mask_mods.invert = j["mask_invert"].get<bool>();
            j.erase("mask_invert");
        }
        if (j.contains("mask_grow") && !j["mask_grow"].is_null()) {
            mask_mods.grow = parse_json_int_range(j["mask_grow"], "mask_grow", 0, k_max_mask_px);
            j.erase("mask_grow");
        }
        if (j.contains("mask_feather") && !j["mask_feather"].is_null()) {
            mask_mods.feather =
                parse_json_int_range(j["mask_feather"], "mask_feather", 0, k_max_mask_px);
            j.erase("mask_feather");
        }
        parsed.req.mask_suffix = build_mask_suffix(mask_mods, !parsed.req.mask_path.empty());

        std::optional<std::string> size_val;
        std::optional<int> width_val;
        std::optional<int> height_val;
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
        apply_geometry(parsed.req, size_val, width_val, height_val);
        parsed.req.extra_json = std::move(j);
    }

    if (is_edit && parsed.req.refs.empty()) {
        throw ServeError(400,
                         is_multipart_request(req) ? "missing required 'image' file upload"
                                                   : "missing required 'image' input",
                         "image");
    }
    if (parsed.req.response_format != "b64_json" && parsed.req.response_format != "url") {
        throw ServeError(400, "'response_format' must be b64_json or url", "response_format");
    }
    if (parsed.req.output_format == "jpg") parsed.req.output_format = "jpeg";
    if (parsed.req.output_format != "png" && parsed.req.output_format != "jpeg" &&
        parsed.req.output_format != "webp") {
        throw ServeError(400, "'output_format' must be png, jpeg, or webp", "output_format");
    }

    const std::string ext = parsed.req.output_format == "jpeg"
                                ? ".jpg"
                                : (parsed.req.output_format == "webp" ? ".webp" : ".png");
    const std::string ctype = parsed.req.output_format == "jpeg"
                                  ? "image/jpeg"
                                  : (parsed.req.output_format == "webp" ? "image/webp"
                                                                        : "image/png");
    const std::string url_base =
        parsed.req.response_format == "url" ? safe_url_base(req) : std::string{};
    const std::uint64_t base_seed = parsed.req.seed;

    const std::shared_ptr<SyncCancelToken> sync_token = attach_sync_disconnect(handle);
    if (sync_token->is_cancelled()) return;

    struct StagedImage {
        std::string id;
        fs::path path;
        std::uint64_t bytes = 0;
    };
    std::vector<StagedImage> staged;
    staged.reserve(static_cast<std::size_t>(parsed.count));
    TempFiles output_rollback;
    nlohmann::json data = nlohmann::json::array();
    int out_w = parsed.req.width;
    int out_h = parsed.req.height;

    for (int i = 0; i < parsed.count; ++i) {
        if (gate_.phase() != ServerPhase::ready) {
            throw ServeError(503, "server is shutting down", std::nullopt, "service_unavailable");
        }
        ImageRenderRequest item = parsed.req;
        if (base_seed > 0) {
            std::uint64_t derived = base_seed + static_cast<std::uint64_t>(i);
            if (derived < base_seed) ++derived;
            item.seed = derived;
        }
        const std::string img_id = next_id("img");
        const fs::path out_path = work_dir_ / parse::path_from_utf8(img_id + ext);
        item.output_path = out_path;
        output_rollback.push(out_path);

        const ImageRenderResult rr = router_.run_sync_image(item, sync_token);
        const fs::path final_path = rr.output_path.empty() ? out_path : rr.output_path;
        if (rr.width > 0) out_w = rr.width;
        if (rr.height > 0) out_h = rr.height;

        std::error_code sz_ec;
        const std::uint64_t sz = fs::file_size(final_path, sz_ec);
        if (parsed.req.response_format == "url") {
            staged.push_back(StagedImage{img_id, final_path, sz_ec ? 0ULL : sz});
            data.push_back({{"url", url_base + "/v1/images/" + img_id + "/content"}});
        } else {
            data.push_back({{"b64_json", base64::encode(read_file_bytes(final_path))}});
        }
    }

    if (parsed.req.response_format == "url") {
        output_rollback.release_without_delete();
        for (StagedImage& img : staged) {
            jobs_.store_image(std::move(img.id), img.path, img.bytes, ctype);
        }
    }

    const std::string resolved_model =
        parsed.req.model.empty() ? router_.default_model() : parsed.req.model;
    const nlohmann::json body = {
        {"created", clock_.unix_now()},
        {"model", resolved_model},
        {"data", std::move(data)},
        {"background", "opaque"},
        {"output_format", parsed.req.output_format},
        {"size", std::to_string(out_w) + "x" + std::to_string(out_h)},
    };
    finish_async(req, handle, route_id, json_response(200, body), req_id, t0);
}

void Server::on_images_content(const HttpRequest& req, std::string_view image_id,
                               AsyncResponseHandle handle, std::string_view req_id,
                               Clock::SteadyPoint t0) {
    const fetch::ScopedOffline no_remote_fetch;
    ImagePin img = jobs_.pin_image(image_id);
    if (!img) {
        finish_async(req, handle, RouteId::images_content,
                     fail(404, "image artifact not found: " + std::string(image_id), {},
                          std::nullopt, "id"),
                     req_id, t0);
        return;
    }
    const std::string disp = parse::utf8_from_path(img.pin.local_path().filename());
    stream_pinned_file(req, std::move(handle), std::move(img.pin), std::move(img.content_type),
                       disp, req_id, RouteId::images_content, t0);
}

}  // namespace tela::serve
