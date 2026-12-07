#include "check.h"
#include "core/safetensors.h"
#include "models/h3/options.h"
#include "models/h3/stages.h"
#include "serve.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace h3;
namespace fs = std::filesystem;

namespace {

model::Options parse_opts(std::initializer_list<std::string_view> pairs, model::Options base = {}) {
  std::vector<std::string_view> v(pairs);
  return model::parse(v, std::move(base));
}

void expect_err(const std::function<void()>& fn, std::string_view needle, const std::string& label) {
  const std::string err = check::error_of(fn);
  check::require(!err.empty(), label + ": expected error, got none");
  check::require(err.find(needle) != std::string::npos, label + ": expected '" + std::string(needle) + "' in '" + err + "'");
}

bool has_header(const cli::HttpResponse& res, std::string_view key, std::string_view val) {
  for (const auto& [k, v] : res.headers)
    if (cli::ascii_lower(k) == cli::ascii_lower(key) && v == val) return true;
  return false;
}

cli::HttpRequest make_req(std::string method, std::string path, std::string body = {},
                          std::string content_type = "application/json", std::string host = {}) {
  cli::HttpRequest r;
  r.method = std::move(method);
  r.path = std::move(path);
  r.body = std::move(body);
  r.content_type = std::move(content_type);
  r.host = std::move(host);
  r.content_length = r.body.size();
  r.has_content_length = !r.body.empty();
  return r;
}

struct TempDirGuard {
  fs::path dir;
  explicit TempDirGuard(const std::string& tag)
      : dir(fs::temp_directory_path() / (tag + "_" + std::to_string(os::process_id()) + "_" + std::to_string(cli::random_seed()))) {
    fs::create_directories(dir);
  }
  ~TempDirGuard() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void write_stub_safetensors(const fs::path& path, std::initializer_list<std::string_view> keys, std::size_t elems = 4) {
  std::vector<std::uint16_t> w(elems, 0x3f80);
  const TensorView tv{Dtype::bf16, {1, static_cast<std::int64_t>(elems)},
                      reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  std::vector<std::pair<std::string, TensorView>> tensors;
  tensors.reserve(keys.size());
  for (std::string_view k : keys) tensors.emplace_back(std::string(k), tv);
  write_safetensors(path, tensors);
}

void test_serve_option_isolation() {
  cli::ServeOptionPolicy policy;
  const std::vector<std::string> startup_opts = {
      "checkpoint=/models/a_h3.safetensors",
      "vram-budget=12gb",
      "spark=on",
      "quant=vae-video-dec=int8",
      "lora=ref_opsd.safetensors:0.5:ref",
  };
  cli::partition_startup_options(startup_opts, policy);
  policy.startup_checkpoint = "/models/a_h3.safetensors";
  policy.startup_family = "h3";

  const std::vector<std::string> eff_a1 =
      cli::build_effective_options(policy, policy.startup_checkpoint, "h3", {});
  const auto has = [](const std::vector<std::string>& v, std::string_view needle) {
    return std::find(v.begin(), v.end(), needle) != v.end();
  };
  check::require(has(eff_a1, "preload-codecs=on") && has(eff_a1, "vram-budget=12gb") &&
                     has(eff_a1, "checkpoint=/models/a_h3.safetensors") && has(eff_a1, "spark=on") &&
                     has(eff_a1, "quant=vae-video-dec=int8") &&
                     has(eff_a1, "lora=ref_opsd.safetensors:0.5:ref"),
                 "request A keeps global options and startup family options");

  const std::vector<std::string> job_b_opts = {"checkpoint=b_mock.safetensors", "steps=20"};
  const std::vector<std::string> eff_b =
      cli::build_effective_options(policy, "/models/b_mock.safetensors", "mock_image", job_b_opts);
  check::require(has(eff_b, "vram-budget=12gb") && has(eff_b, "checkpoint=/models/b_mock.safetensors") &&
                     has(eff_b, "steps=20") && !has(eff_b, "spark=on") &&
                     !has(eff_b, "quant=vae-video-dec=int8") &&
                     !has(eff_b, "lora=ref_opsd.safetensors:0.5:ref") &&
                     !has(eff_b, "checkpoint=b_mock.safetensors"),
                 "request B gets global options + resolved checkpoint B with zero leaked H3 startup options");

  const std::vector<std::string> eff_a2 =
      cli::build_effective_options(policy, policy.startup_checkpoint, "h3", {});
  check::require(eff_a2 == eff_a1 && eff_a2 != eff_b,
                 "returning to default A restores spark=on and differs from B last_options");
}

void test_openai_router() {
  TempDirGuard tmp("tela_test_serve");
  const fs::path models_dir = tmp.dir / "models";
  const fs::path diff_dir = models_dir / "diffusion_models";
  fs::create_directories(diff_dir);
  write_stub_safetensors(diff_dir / "minimax-h3-ref2va-int4.safetensors",
                         {"blocks.0.attn.qkv_proj.weight", "audio_patch_proj.weight"}, 4);
  write_stub_safetensors(diff_dir / "minimax-h3-image-only-bf16.safetensors",
                         {"blocks.0.attn.qkv_proj.weight"}, 4);
  write_stub_safetensors(diff_dir / "viggle_remake_swap_pruned_int8_convrot.safetensors",
                         {"blocks.0.attn.qkv_proj.weight", "audio_patch_proj.weight"}, 6);
  write_stub_safetensors(diff_dir / "unrelated_flux_dev.safetensors",
                         {"flux_double_blocks.0.weight"}, 4);

  const std::string fake_png("\x89PNG\r\n\x1a\n\x00\x00\x00\x0d" "IHDR", 16);
  const std::string fake_mp4("\x00\x00\x00\x18" "ftypmp42\x00\x00\x00\x00mp42", 20);

  check::require(cli::base64::decode(cli::base64::encode(fake_png)) == fake_png, "base64 binary roundtrip");
  check::require(cli::base64::decode(cli::base64::encode("")) == "", "base64 empty roundtrip");
  check::require(cli::base64::decode(cli::base64::encode("A")) == "A", "base64 1-byte roundtrip");
  check::require(cli::base64::decode(cli::base64::encode("AB")) == "AB", "base64 2-byte roundtrip");
  expect_err([] { (void)cli::base64::decode("@@@@"); }, "base64", "invalid base64 rejected");

  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool hold_video = false, entered_video = false, fail_next = false;
  std::atomic<int> backend_calls{0}, free_calls{0};
  std::vector<std::string> warnings;
  cli::RenderJob last_job;
  std::mutex job_mu;

  cli::RenderBackend backend;
  backend.gpu_name = "RTX 3090 Test";
  backend.default_model = "minimax-h3-ref2va-int4.safetensors";
  backend.models_dir = models_dir;
  backend.work_dir = tmp.dir / "work";
  backend.preload_codecs = true;
  backend.vram_mb = [] { return std::pair<std::uint64_t, std::uint64_t>{12000, 24576}; };
  backend.free_vram = [&] {
    free_calls.fetch_add(1, std::memory_order_relaxed);
    return std::pair<std::uint64_t, std::uint64_t>{24000, 24576};
  };
  backend.warn_sink = [&](std::string_view msg) { warnings.emplace_back(msg); };
  backend.render = [&](const cli::RenderJob& job, const cli::ProgressFn& on_progress) -> cli::RenderResult {
    backend_calls.fetch_add(1, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(job_mu);
      last_job = job;
    }
    if (on_progress) on_progress(42);
    {
      std::unique_lock<std::mutex> lk(gate_mu);
      if (job.frames != 1 && hold_video) {
        entered_video = true;
        gate_cv.notify_all();
        gate_cv.wait(lk, [&] { return !hold_video; });
      }
      if (fail_next) {
        fail_next = false;
        throw std::runtime_error("simulated GPU failure");
      }
    }
    const bool is_img = job.frames == 1 || cli::is_image_output_ext(job.out);
    cli::write_binary_file(job.out, is_img ? fake_png : fake_mp4);
    cli::RenderResult res;
    res.out = job.out;
    res.wall_ms = 123.4;
    res.dit_ms = 100.0;
    res.encode_ms = 10.0;
    res.decode_ms = 13.4;
    res.width = job.width > 0 ? job.width : 736;
    res.height = job.height > 0 ? job.height : 1024;
    res.frames = is_img ? 1 : (job.frames > 0 ? job.frames : 73);
    return res;
  };

  cli::ApiRouter router(std::move(backend));

  {
    const cli::HttpResponse res = router.dispatch(make_req("GET", "/health"));
    check::require(res.status == 200, "GET /health status 200");
    const auto j = nlohmann::json::parse(res.body);
    check::require(j["status"] == "ok" && j["ok"] == true && j["version"] == H3_VERSION &&
                       j["vram_free_mb"] == 12000 && j["vram_total_mb"] == 24576 && j["renders"] == 0,
                   "GET /health payload");
  }

  {
    const cli::HttpResponse res = router.dispatch(make_req("POST", "/free"));
    check::require(res.status == 200 && free_calls.load() == 1, "POST /free calls backend");
    const auto j = nlohmann::json::parse(res.body);
    check::require(j["ok"] == true && j["status"] == "ok" && j["vram_free_mb"] == 24000, "POST /free payload");
  }

  {
    const cli::HttpResponse res = router.dispatch(make_req("GET", "/v1/models"));
    check::require(res.status == 200, "GET /v1/models status 200");
    const auto j = nlohmann::json::parse(res.body);
    check::require(j["object"] == "list" && j["data"].size() == 3,
                   "GET /v1/models probes supported checkpoints and ignores unrelated flux");
    check::require(j["data"][0]["id"] == "minimax-h3-image-only-bf16.safetensors" &&
                       j["data"][0]["family"] == "h3" && j["data"][0]["format"] == "BF16" &&
                       j["data"][0]["capabilities"]["image"] == true &&
                       j["data"][0]["capabilities"]["video"] == false &&
                       j["data"][0]["capabilities"]["audio"] == false &&
                       j["data"][0]["default_fps"] == 0.0,
                   "GET /v1/models image-only entry reports capabilities");
    check::require(j["data"][1]["id"] == "minimax-h3-ref2va-int4.safetensors" &&
                       j["data"][1]["family"] == "h3" && j["data"][1]["format"] == "INT4" &&
                       j["data"][1]["bytes"].get<std::uint64_t>() > 0 &&
                       j["data"][1]["capabilities"]["video"] == true &&
                       j["data"][1]["capabilities"]["audio"] == true &&
                       j["data"][1]["default_fps"] == 24.0,
                   "GET /v1/models H3 video entry");
    check::require(j["data"][2]["id"] == "viggle_remake_swap_pruned_int8_convrot.safetensors" &&
                       j["data"][2]["family"] == "h3" && j["data"][2]["format"] == "INT8",
                   "GET /v1/models Viggle entry");

    const cli::HttpResponse one = router.dispatch(make_req("GET", "/v1/models/minimax-h3-ref2va-int4.safetensors"));
    check::require(one.status == 200 && nlohmann::json::parse(one.body)["object"] == "model", "GET /v1/models/{id} ok");
    const cli::HttpResponse miss = router.dispatch(make_req("GET", "/v1/models/does-not-exist"));
    check::require(miss.status == 404 && nlohmann::json::parse(miss.body)["error"]["type"] == "not_found_error",
                   "GET /v1/models/{id} 404");

    const int calls_before_img_only = backend_calls.load();
    const cli::HttpResponse no_vid = router.dispatch(make_req(
        "POST", "/v1/videos",
        R"({"prompt":"waves","model":"minimax-h3-image-only-bf16.safetensors","frames":22})"));
    check::require(no_vid.status == 400 && nlohmann::json::parse(no_vid.body)["error"]["param"] == "model",
                   "POST /v1/videos on image-only model returns synchronous HTTP 400 with param=model");
    check::require(backend_calls.load() == calls_before_img_only,
                   "sync HTTP 400 on image-only model never invokes backend.render");
    const cli::HttpResponse empty_vids = router.dispatch(make_req("GET", "/v1/videos"));
    check::require(nlohmann::json::parse(empty_vids.body)["data"].empty(),
                   "sync HTTP 400 on image-only model never enqueues a video job");
  }

  {
    const std::string req_body = R"({
      "prompt": "a red espresso cup on travertine",
      "model": "viggle_remake_swap_pruned_int8_convrot",
      "size": "512x512",
      "seed": 42,
      "steps": 6,
      "cfg": 1.5,
      "quant": "dit=w4a8",
      "response_format": "b64_json"
    })";
    const cli::HttpResponse res = router.dispatch(make_req("POST", "/v1/images/generations", req_body));
    check::require(res.status == 200, "POST /v1/images/generations 200");
    const auto j = nlohmann::json::parse(res.body);
    check::require(j["created"].get<std::int64_t>() > 0 && j["data"].size() == 1, "images/generations schema");
    check::require(cli::base64::decode(j["data"][0]["b64_json"].get<std::string>()) == fake_png,
                   "images/generations b64_json decodes to PNG");
    check::require(!fs::exists(last_job.out), "b64_json cleans up temp image");
    check::require(last_job.frames == 1 && last_job.seed == 42 && last_job.cfg == 1.5f, "images/generations forwards fields");
    const auto has_opt = [&](std::string_view needle) {
      return std::find(last_job.options.begin(), last_job.options.end(), needle) != last_job.options.end();
    };
    check::require(has_opt("steps=6") && has_opt("quant=dit=w4a8") &&
                       has_opt("checkpoint=viggle_remake_swap_pruned_int8_convrot.safetensors"),
                   "images/generations forwards steps, quant, and resolved model");

    const cli::HttpResponse url_res = router.dispatch(
        make_req("POST", "/v1/images/generations", R"({"prompt":"sunlight","response_format":"url"})",
                 "application/json", "127.0.0.1:18080"));
    check::require(url_res.status == 200, "images/generations url mode 200");
    const std::string url = nlohmann::json::parse(url_res.body)["data"][0]["url"].get<std::string>();
    check::require(url.starts_with("http://127.0.0.1:18080/v1/images/img_") && url.ends_with("/content"),
                   "images/generations url format");
    const std::string img_path = url.substr(std::string("http://127.0.0.1:18080").size());
    const cli::HttpResponse content = router.dispatch(make_req("GET", img_path));
    check::require(content.status == 200 && content.content_type == "image/png" &&
                       cli::read_binary_file(content.file_path) == fake_png,
                   "GET /v1/images/{id}/content streams PNG");

    const cli::HttpResponse bad_n = router.dispatch(make_req("POST", "/v1/images/generations", R"({"prompt":"x","n":2})"));
    check::require(bad_n.status == 400 && nlohmann::json::parse(bad_n.body)["error"]["param"] == "n", "n!=1 rejected");
    const cli::HttpResponse ok_16 = router.dispatch(make_req("POST", "/v1/images/generations", R"({"prompt":"x","size":"1008x1008"})"));
    check::require(ok_16.status == 200 && last_job.size == "1008x1008", "non-32 positive size accepted at HTTP layer");
    const cli::HttpResponse bad_sz = router.dispatch(make_req("POST", "/v1/images/generations", R"({"prompt":"x","size":"0x100"})"));
    check::require(bad_sz.status == 400 && nlohmann::json::parse(bad_sz.body)["error"]["param"] == "size", "non-positive size rejected");
    const cli::HttpResponse bad_gl = router.dispatch(make_req("POST", "/v1/images/generations", R"({"prompt":"x","gpu_limit":5})"));
    check::require(bad_gl.status == 400 && nlohmann::json::parse(bad_gl.body)["error"]["param"] == "gpu_limit", "gpu_limit<10 rejected with 400");
    const cli::HttpResponse bad_gl2 = router.dispatch(make_req("POST", "/v1/videos", R"({"prompt":"x","gpu_limit":"bogus"})"));
    check::require(bad_gl2.status == 400 && nlohmann::json::parse(bad_gl2.body)["error"]["param"] == "gpu_limit", "invalid video gpu_limit rejected synchronously with 400");
    const cli::HttpResponse ok_gl = router.dispatch(make_req("POST", "/v1/images/generations", R"({"prompt":"x","gpu_limit":"60%"})"));
    check::require(ok_gl.status == 200 && has_opt("gpu_limit=60"), "images/generations forwards gpu_limit=60%");
  }

  {
    const cli::HttpResponse missing = router.dispatch(make_req("POST", "/v1/images/edits", R"({"prompt":"edit"})"));
    check::require(missing.status == 400 && nlohmann::json::parse(missing.body)["error"]["param"] == "image",
                   "images/edits requires image");

    const std::string data_uri = "data:image/png;base64," + cli::base64::encode(fake_png);
    const std::string json_edit = nlohmann::json{{"prompt", "make it golden hour"}, {"image", data_uri}, {"size", "512x512"}}.dump();
    const cli::HttpResponse res_json = router.dispatch(make_req("POST", "/v1/images/edits", json_edit));
    check::require(res_json.status == 200 && last_job.refs.size() == 1 && !fs::exists(last_job.refs[0]),
                   "images/edits JSON data URI decoded, passed, and cleaned up");

    const std::string b = "----TelaBoundary123";
    const std::string mp_body =
        "--" + b + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nrelight portrait\r\n" +
        "--" + b + "\r\nContent-Disposition: form-data; name=\"size\"\r\n\r\n736x1024\r\n" +
        "--" + b + "\r\nContent-Disposition: form-data; name=\"steps\"\r\n\r\n4\r\n" +
        "--" + b + "\r\nContent-Disposition: form-data; name=\"gpu_limit\"\r\n\r\n55%\r\n" +
        "--" + b + "\r\nContent-Disposition: form-data; name=\"image\"; filename=\"face.png\"\r\nContent-Type: image/png\r\n\r\n" +
        fake_png + "\r\n" +
        "--" + b + "\r\nContent-Disposition: form-data; name=\"mask\"; filename=\"mask.png\"\r\nContent-Type: image/png\r\n\r\n" +
        fake_png + "\r\n--" + b + "--\r\n";
    const cli::HttpResponse res_mp = router.dispatch(
        make_req("POST", "/v1/images/edits", mp_body, "multipart/form-data; boundary=" + b));
    check::require(res_mp.status == 200, "images/edits multipart 200");
    std::string mp_canvas, mp_mask;
    for (const std::string& o : last_job.options) {
      if (o.starts_with("canvas=")) mp_canvas = o.substr(7);
      if (o.starts_with("mask=")) mp_mask = o.substr(5);
    }
    const bool has_mp_gl = std::find(last_job.options.begin(), last_job.options.end(), "gpu_limit=55") != last_job.options.end();
    check::require(last_job.refs.empty() && !mp_canvas.empty() && !mp_mask.empty() &&
                       !fs::exists(mp_canvas) && !fs::exists(mp_mask) && has_mp_gl,
                   "images/edits multipart wires image+mask to inpaint canvas+mask, cleans up temps, and forwards gpu_limit");

    const std::string mp_bad_gl =
        "--" + b + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nx\r\n" +
        "--" + b + "\r\nContent-Disposition: form-data; name=\"gpu_limit\"\r\n\r\n5\r\n" +
        "--" + b + "\r\nContent-Disposition: form-data; name=\"image\"; filename=\"face.png\"\r\nContent-Type: image/png\r\n\r\n" +
        fake_png + "\r\n--" + b + "--\r\n";
    const cli::HttpResponse res_mp_bad = router.dispatch(
        make_req("POST", "/v1/images/edits", mp_bad_gl, "multipart/form-data; boundary=" + b));
    check::require(res_mp_bad.status == 400 && nlohmann::json::parse(res_mp_bad.body)["error"]["param"] == "gpu_limit",
                   "multipart invalid gpu_limit rejected synchronously with 400");
  }

  {
    {
      std::lock_guard<std::mutex> lk(gate_mu);
      hold_video = true;
      entered_video = false;
    }
    const cli::HttpResponse created = router.dispatch(make_req(
        "POST", "/v1/videos", R"({"prompt":"waves crashing","size":"736x1024","frames":22,"seed":7,"quant":"w4a8"})"));
    check::require(created.status == 202, "POST /v1/videos returns 202 Accepted");
    const auto cj = nlohmann::json::parse(created.body);
    const std::string vid = cj["id"].get<std::string>();
    check::require(vid.starts_with("vid_") && cj["object"] == "video", "video job id & object");

    {
      std::unique_lock<std::mutex> lk(gate_mu);
      check::require(gate_cv.wait_for(lk, std::chrono::seconds(5), [&] { return entered_video; }),
                     "video worker picked up job");
    }

    const cli::HttpResponse mid = router.dispatch(make_req("GET", "/v1/videos/" + vid));
    const auto mj = nlohmann::json::parse(mid.body);
    check::require(mid.status == 200 && mj["status"] == "in_progress" && mj["progress"] == 42,
                   "GET /v1/videos/{id} live progress while running");
    check::require(router.dispatch(make_req("GET", "/v1/videos/" + vid + "/content")).status == 409,
                   "GET /v1/videos/{id}/content returns 409 while in_progress");
    check::require(router.dispatch(make_req("DELETE", "/v1/videos/" + vid)).status == 409,
                   "DELETE /v1/videos/{id} returns 409 while in_progress");

    {
      std::lock_guard<std::mutex> lk(gate_mu);
      hold_video = false;
    }
    gate_cv.notify_all();

    nlohmann::json done_j;
    for (int i = 0; i < 200; ++i) {
      const cli::HttpResponse poll = router.dispatch(make_req("GET", "/v1/videos/" + vid));
      done_j = nlohmann::json::parse(poll.body);
      if (done_j["status"] == "completed") break;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check::require(done_j["status"] == "completed" && done_j["progress"] == 100 &&
                       done_j["frames"] == 22 && done_j["width"] == 736 && done_j["height"] == 1024,
                   "video job completed with metadata");

    const cli::HttpResponse content = router.dispatch(make_req("GET", "/v1/videos/" + vid + "/content"));
    check::require(content.status == 200 && content.content_type == "video/mp4" &&
                       cli::read_binary_file(content.file_path) == fake_mp4,
                   "GET /v1/videos/{id}/content serves MP4");
    const fs::path mp4_on_disk = content.file_path;

    const cli::HttpResponse list = router.dispatch(make_req("GET", "/v1/videos"));
    check::require(list.status == 200 && nlohmann::json::parse(list.body)["data"].size() == 1, "GET /v1/videos lists job");

    const cli::HttpResponse del = router.dispatch(make_req("DELETE", "/v1/videos/" + vid));
    check::require(del.status == 200 && nlohmann::json::parse(del.body)["deleted"] == true && !fs::exists(mp4_on_disk),
                   "DELETE /v1/videos/{id} removes job and deletes temp MP4");

    auto run_video = [&](const std::string& body, const std::string& ct, const char* label) {
      const cli::HttpResponse res = router.dispatch(make_req("POST", "/v1/videos", body, ct));
      check::require(res.status == 202, label);
      const std::string id = nlohmann::json::parse(res.body)["id"].get<std::string>();
      for (int i = 0; i < 200; ++i) {
        if (nlohmann::json::parse(router.dispatch(make_req("GET", "/v1/videos/" + id)).body)["status"] == "completed") break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      (void)router.dispatch(make_req("DELETE", "/v1/videos/" + id));
    };

    run_video(R"({"prompt":"Blend <Picture 1>, <Video 1>, and <Video 2>","refs":["v1.mp4","v2.mp4:0.5mp","sheet.png"],"frames":22})",
              "application/json", "POST /v1/videos JSON multi-video accepted");
    check::require(last_job.refs == std::vector<std::string>{"v1.mp4", "v2.mp4:0.5mp", "sheet.png"},
                   "JSON /v1/videos forwards multiple video refs with per-video :mp suffix");

    const std::string mv_b = "----TelaMvBoundary";
    run_video("--" + mv_b + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nmerge videos\r\n"
              "--" + mv_b + "\r\nContent-Disposition: form-data; name=\"frames\"\r\n\r\n22\r\n"
              "--" + mv_b + "\r\nContent-Disposition: form-data; name=\"video\"; filename=\"a.mp4\"\r\nContent-Type: video/mp4\r\n\r\n" + fake_mp4 + "\r\n"
              "--" + mv_b + "\r\nContent-Disposition: form-data; name=\"ref[]\"; filename=\"b.mp4\"\r\nContent-Type: video/mp4\r\n\r\n" + fake_mp4 + "\r\n"
              "--" + mv_b + "\r\nContent-Disposition: form-data; name=\"image\"; filename=\"s.png\"\r\nContent-Type: image/png\r\n\r\n" + fake_png + "\r\n--" + mv_b + "--\r\n",
              "multipart/form-data; boundary=" + mv_b, "POST /v1/videos multipart multi-video accepted");
    check::require(last_job.refs.size() == 3 && fs::path(last_job.refs[0]).extension() == ".mp4" &&
                       fs::path(last_job.refs[1]).extension() == ".mp4" && fs::path(last_job.refs[2]).extension() == ".png",
                   "multipart /v1/videos accepts video + ref[] + image and sniffs MP4 ftyp magic");

    run_video(R"({"prompt":"<Audio 1> <Audio 2>","audios":["v1.wav","v2.wav"],"audio":"generate","frames":22})",
              "application/json", "JSON multi-audio accepted");
    check::require(last_job.refs == std::vector<std::string>{"v1.wav", "v2.wav"} && last_job.audio == "generate",
                   "JSON audios[] + mode");

    const std::string fake_wav("RIFF\x24\x00\x00\x00WAVEfmt ", 16), ma_b = "----TelaMaB";
    run_video("--" + ma_b + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\ntwo\r\n"
              "--" + ma_b + "\r\nContent-Disposition: form-data; name=\"frames\"\r\n\r\n22\r\n"
              "--" + ma_b + "\r\nContent-Disposition: form-data; name=\"audio\"\r\n\r\ngenerate\r\n"
              "--" + ma_b + "\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n" + fake_wav + "\r\n"
              "--" + ma_b + "\r\nContent-Disposition: form-data; name=\"audio\"; filename=\"b.wav\"\r\nContent-Type: audio/wav\r\n\r\n" + fake_wav + "\r\n--" + ma_b + "--\r\n",
              "multipart/form-data; boundary=" + ma_b, "multipart multi-audio accepted");
    check::require(last_job.audio == "generate" && last_job.refs.size() == 2 &&
                       fs::path(last_job.refs[0]).extension() == ".wav" && fs::path(last_job.refs[1]).extension() == ".wav",
                   "multipart separates scalar audio mode from uploaded wavs");

    const std::string wb_b = "----TelaWbBoundary";
    run_video("--" + wb_b + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nlong clip\r\n"
              "--" + wb_b + "\r\nContent-Disposition: form-data; name=\"frames\"\r\n\r\n22\r\n"
              "--" + wb_b + "\r\nContent-Disposition: form-data; name=\"window_blend\"\r\n\r\nwarmup:4:5\r\n--" + wb_b + "--\r\n",
              "multipart/form-data; boundary=" + wb_b, "POST /v1/videos multipart window_blend=warmup:4:5 accepted");
    const bool forwarded_wb = std::find(last_job.options.begin(), last_job.options.end(),
                                        "window_blend=warmup:4:5") != last_job.options.end();
    check::require(forwarded_wb, "multipart /v1/videos forwards window_blend=warmup:4:5");
    check::require(router.dispatch(make_req("GET", "/v1/videos/" + vid)).status == 404,
                   "GET /v1/videos/{id} 404 after delete");

    {
      std::lock_guard<std::mutex> lk(gate_mu);
      fail_next = true;
    }
    const cli::HttpResponse fcreated = router.dispatch(make_req("POST", "/v1/videos", R"({"prompt":"will fail","seconds":2})"));
    check::require(fcreated.status == 202, "failed job still accepted asynchronously");
    const std::string fid = nlohmann::json::parse(fcreated.body)["id"].get<std::string>();
    nlohmann::json fj;
    for (int i = 0; i < 200; ++i) {
      fj = nlohmann::json::parse(router.dispatch(make_req("GET", "/v1/videos/" + fid)).body);
      if (fj["status"] == "failed") break;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    check::require(fj["status"] == "failed" && fj["error"]["message"] == "simulated GPU failure",
                   "failed video job reports error");
    check::require(router.dispatch(make_req("GET", "/v1/videos/" + fid + "/content")).status == 409,
                   "failed video job content returns 409");
    check::require(router.dispatch(make_req("DELETE", "/v1/videos/" + fid)).status == 200,
                   "DELETE removes failed video job");

    check::require(router.dispatch(make_req("POST", "/v1/videos", R"({"prompt":"bad","frames":1})")).status == 400,
                   "POST /v1/videos rejects frames < 2 synchronously");
  }

  {
    const fs::path legacy_out = tmp.dir / "legacy.png";
    const int calls_before = backend_calls.load();
    const cli::HttpResponse dep = router.dispatch(
        make_req("POST", "/render", nlohmann::json{{"prompt", "legacy still"}, {"frames", 1}, {"out", legacy_out.string()}}.dump()));
    check::require(dep.status == 200 && backend_calls.load() == calls_before + 1,
                   "deprecated POST /render routes through single render handler");
    check::require(has_header(dep, "Deprecation", "true"), "POST /render sets Deprecation: true header");
    const std::string wire = cli::format_http_head(dep, dep.body.size());
    check::require(wire.find("Deprecation: true\r\n") != std::string::npos, "wire HTTP head includes Deprecation: true");
    check::require(!warnings.empty() && warnings.back().find("POST /render is deprecated") != std::string::npos,
                   "POST /render emits 1-line deprecation warning");
    const cli::HttpResponse dep_err = router.dispatch(make_req("POST", "/render", "{bad"));
    check::require(dep_err.status == 400 && has_header(dep_err, "Deprecation", "true"),
                   "POST /render error keeps Deprecation: true header");
  }

  check::require(router.dispatch(make_req("GET", "/v1/images/content")).status == 404,
                 "GET /v1/images/content returns 404 without underflow");
  check::require(router.dispatch(make_req("GET", "/v1/videos/content")).status == 404,
                 "GET /v1/videos/content returns 404 without underflow");
  check::require(router.dispatch(make_req("GET", "/v1/unknown")).status == 404, "unknown route 404");
  router.shutdown();

  {
    const fs::path tela_m = tmp.dir / "mr_tela";
    const fs::path comfy_m = tmp.dir / "mr_comfy";
    fs::create_directories(tela_m / "diffusion_models");
    fs::create_directories(comfy_m / "diffusion_models");
    const fs::path tela_shared = tela_m / "diffusion_models" / "minimax-h3-shared-int4.safetensors";
    write_stub_safetensors(tela_shared, {"blocks.0.attn.qkv_proj.weight", "audio_patch_proj.weight"}, 4);
    const std::uint64_t tela_shared_bytes = fs::file_size(tela_shared);
    write_stub_safetensors(comfy_m / "diffusion_models" / "minimax-h3-shared-int4.safetensors",
                           {"blocks.0.attn.qkv_proj.weight", "audio_patch_proj.weight"}, 16);
    write_stub_safetensors(comfy_m / "diffusion_models" / "minimax-h3-comfy-int8.safetensors",
                           {"blocks.0.attn.qkv_proj.weight", "audio_patch_proj.weight"}, 4);

    cli::RenderJob captured;
    cli::RenderBackend mb;
    mb.default_model = "minimax-h3-shared-int4.safetensors";
    mb.model_roots = {{tela_m, "tela"}, {comfy_m, "comfyui"}};
    mb.work_dir = tmp.dir / "work_mr";
    mb.render = [&](const cli::RenderJob& job, const cli::ProgressFn&) -> cli::RenderResult {
      captured = job;
      cli::write_binary_file(job.out, fake_png);
      return {job.out, 10.0, 5.0, 2.0, 0.0, 0.0, 5.0, 3.0, 0.0, false, 1, 512, 512, 0, 0};
    };
    cli::ApiRouter mr_router(std::move(mb));

    const cli::HttpResponse mres = mr_router.dispatch(make_req("GET", "/v1/models"));
    check::require(mres.status == 200, "multi-root GET /v1/models 200");
    check::require(mres.body.find(tela_m.string()) == std::string::npos &&
                       mres.body.find(comfy_m.string()) == std::string::npos,
                   "GET /v1/models never leaks raw host paths");
    const auto mj = nlohmann::json::parse(mres.body);
    check::require(mj["data"].size() == 2, "multi-root GET /v1/models deduplicates colliding checkpoints");
    check::require(mj["data"][0]["id"] == "minimax-h3-comfy-int8.safetensors" &&
                       mj["data"][0]["source"] == "comfyui",
                   "GET /v1/models lists comfyui fallback model with source");
    check::require(mj["data"][1]["id"] == "minimax-h3-shared-int4.safetensors" &&
                       mj["data"][1]["source"] == "tela" && mj["data"][1]["bytes"] == tela_shared_bytes,
                   "GET /v1/models first root wins on collision");

    const cli::HttpResponse ok_comfy = mr_router.dispatch(make_req(
        "POST", "/v1/images/generations",
        R"({"prompt":"hi","model":"minimax-h3-comfy-int8","size":"512x512"})"));
    check::require(ok_comfy.status == 200 &&
                       std::find(captured.options.begin(), captured.options.end(),
                                 "checkpoint=minimax-h3-comfy-int8.safetensors") != captured.options.end(),
                   "model field resolves bare name from comfyui root");

    for (const char* bad_opt : {R"({"prompt":"x","options":["models=/tmp/evil"]})",
                                R"({"prompt":"x","options":["MODELS=/tmp/evil"]})"}) {
      const cli::HttpResponse r_img = mr_router.dispatch(make_req("POST", "/v1/images/generations", bad_opt));
      check::require(r_img.status == 400 && nlohmann::json::parse(r_img.body)["error"]["param"] == "options",
                     "options models=... rejected with HTTP 400 on /v1/images/generations");
      const cli::HttpResponse r_vid = mr_router.dispatch(make_req("POST", "/v1/videos", bad_opt));
      check::require(r_vid.status == 400 && nlohmann::json::parse(r_vid.body)["error"]["param"] == "options",
                     "options models=... rejected with HTTP 400 on /v1/videos");
    }

    for (const std::string& bad_model : std::vector<std::string>{
             "../secret.safetensors", "/etc/passwd", "sub/evil.safetensors",
             R"(sub\evil.safetensors)", "C:evil.safetensors", R"(C:\evil.safetensors)", "..", "."}) {
      const std::string body = nlohmann::json{{"prompt", "x"}, {"model", bad_model}}.dump();
      const cli::HttpResponse r_img = mr_router.dispatch(make_req("POST", "/v1/images/generations", body));
      check::require(r_img.status == 400 && nlohmann::json::parse(r_img.body)["error"]["param"] == "model",
                     "unsafe model rejected with HTTP 400 on images: " + bad_model);
      const cli::HttpResponse r_vid = mr_router.dispatch(make_req("POST", "/v1/videos", body));
      check::require(r_vid.status == 400 && nlohmann::json::parse(r_vid.body)["error"]["param"] == "model",
                     "unsafe model rejected with HTTP 400 on videos: " + bad_model);
    }
    mr_router.shutdown();
  }
}

}

int main() {
  return check::run("engine_serve", [] {
    const fs::path preset = fs::path(__FILE__).parent_path() / "../../presets/default.txt";
    const model::Options def{};
    check::require(def.pack.audio_mode == engine::AudioMode::forced, "default audio_mode must be forced");
    check::require(!def.is_preload_codecs, "default preload_codecs must be false");

    const model::Options gen = parse_opts({"audio=generate", "preload_codecs=on"});
    check::require(gen.pack.audio_mode == engine::AudioMode::generate && gen.is_preload_codecs, "audio=generate + preload_codecs");

    const model::Options none = parse_opts({"audio=NONE"});
    check::require(none.pack.audio_mode == engine::AudioMode::none, "audio=NONE case-insensitive");

    const model::Options forced = parse_opts({"audio=none", "audio=forced"});
    check::require(forced.pack.audio_mode == engine::AudioMode::forced, "audio=forced overrides none");
    expect_err([] { (void)parse_opts({"audio=invalid"}); }, "audio", "bad audio mode");

    const model::Options with_preset = parse_opts({"preset=" + preset.string()});
    check::require(with_preset.loras.size() == 1, "preset has 1 lora");
    const model::Options cleared = parse_opts({"preset=" + preset.string(), "lora=none"});
    check::require(cleared.loras.empty(), "--lora none must clear preset loras");
    const model::Options cleared_then_added = parse_opts({"preset=" + preset.string(), "lora=none", "lora=custom.safetensors:0.8"});
    check::require(cleared_then_added.loras.size() == 1 && cleared_then_added.loras[0].path == "custom.safetensors" &&
                       cleared_then_added.loras[0].strength == 0.8f,
                   "--lora none followed by --lora keeps only new lora");

    const model::Options dirty = parse_opts({"audio=none", "megapixels=0.5"}, with_preset);
    const model::Options reset_back = parse_opts({"reset=on", "preset=" + preset.string()}, dirty);
    check::require(reset_back.pack.audio_mode == engine::AudioMode::forced && reset_back.pack.megapixels == with_preset.pack.megapixels,
                   "reset=on must clear sticky per-request options");
    expect_err([] { (void)cli::parse_http_request("POST /render HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n"); },
               "Transfer-Encoding", "reject chunked transfer encoding");
    check::require(cli::serves_preloaded_codecs({"device=0"}), "codecs preload without a preload-codecs option");
    check::require(!cli::serves_preloaded_codecs({"device=0", "preload-codecs=off"}), "preload-codecs=off reaches /health");
    check::require(cli::serves_preloaded_codecs({"preload-codecs=off", "preload_codecs=0", "preload-codecs=on"}),
                   "the last preload-codecs option reaches /health");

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

      const engine::Geometry g_noaud = engine::geometry(in, ps);
      check::require(g_noaud.guides[0].audio.reference_t == 0 && g_noaud.audio_t > 0, "geometry without audio still sets audio_t");
      engine::Encoded enc{};
      enc.prompt.tags.assign(4, 1);
      enc.prompt.states.assign(std::size_t(4) * model::text_dim, __nv_bfloat16(0.f));
      enc.sheet = {std::vector<float>(std::size_t(24) * 1 * 4 * 4, 0.f), 4, 4, {}};
      enc.guides = {{std::vector<float>(std::size_t(24) * 2 * (g_noaud.guides[0].height / 16) * (g_noaud.guides[0].width / 16), 0.f),
                     2, g_noaud.guides[0].height / 16, g_noaud.guides[0].width / 16, {}, {}}};
      const model::Request r_gen_silent = engine::pack(enc, in, ps);
      check::require(r_gen_silent.mask_audio.empty(), "generate mode must leave mask_audio empty");
      check::require(r_gen_silent.cond_audio.empty(), "silent generate mode must have empty cond_audio");
      check::require(r_gen_silent.audio.size() == std::size_t(32) * 2 * g_noaud.audio_t, "target audio latent sized to audio_t");

      ps.audio_mode = engine::AudioMode::none;
      const model::Request r_none = engine::pack(enc, in, ps);
      check::require(r_none.mask_audio.empty() && r_none.cond_audio.empty(), "none mode omits ref_audio & mask_audio");

      ps.audio_mode = engine::AudioMode::forced;
      expect_err([&] { (void)engine::pack(enc, in, ps); }, "forced audio", "forced mode without audio rejects");
    }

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
      check::require(hget.method == "GET" && hget.path == "/health" && hget.host == "localhost" && hget.body.empty(),
                     "GET /health parse");

      const std::string body = R"({"refs":["/a.png","/b.mp4"],"prompt":"hi","size":"0.92mp","seed":1001,"audio":"generate","out":"/tmp/o.mp4","options":["step_cache=off"]})";
      const cli::HttpRequest hpost = cli::parse_http_request(
          "POST /render HTTP/1.1\r\nContent-Type: application/json\r\ncontent-length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
      check::require(hpost.method == "POST" && hpost.path == "/render" && hpost.has_content_length &&
                         hpost.content_length == body.size() && hpost.body == body && hpost.content_type == "application/json",
                     "POST /render HTTP parse");

      const cli::RenderJob job = cli::parse_render_json(hpost.body);
      check::require(job.refs.size() == 2 && job.refs[0] == "/a.png" && job.refs[1] == "/b.mp4" &&
                         job.prompt == "hi" && job.size == "0.92mp" && job.seed == 1001 &&
                         job.audio == "generate" && job.out == "/tmp/o.mp4" &&
                         job.options.size() == 1 && job.options[0] == "step_cache=off",
                     "POST /render JSON fields");

      expect_err([] { (void)cli::parse_http_request("BADLINE\r\n\r\n"); }, "malformed", "bad HTTP request line");
      expect_err([] { (void)cli::parse_render_json("{bad json"); }, "invalid JSON", "bad JSON");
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

        const std::vector<h3_video> no_guides{};
        const std::vector<h3_picture> no_sheets{};
        const std::vector<h3_audio_ref> no_audios{};
        const h3_inputs zero_in = cli::build_inputs(no_guides, no_sheets, no_audios, t2i.prompt,
                                                    1024, 1024, 1, 7, t2i.prompt_neg, t2i.cfg);
        check::require(zero_in.guides == nullptr && zero_in.guide_count == 0 && zero_in.sheet == nullptr &&
                           zero_in.sheet_count == 0 && zero_in.audio == nullptr && zero_in.audio_refs == nullptr &&
                           zero_in.audio_ref_count == 0 && std::string(zero_in.prompt_neg) == "blurry" &&
                           zero_in.cfg_scale == 3.5f,
                       "build_inputs 0-ref + cfg + prompt_neg");

        engine::Clip c1, c2;
        c1.frames.assign(5 * 32 * 32 * 3, 10), c1.count = 5, c1.width = 32, c1.height = 32;
        c1.audio.assign(200, 0.1f), c1.audio_rate = 48000;
        c2.frames.assign(5 * 64 * 32 * 3, 20), c2.count = 5, c2.width = 64, c2.height = 32;
        const std::vector<engine::Clip> clips = {c1, c2};
        const std::vector<cli::GuideRef> grefs = {{"a.mp4", 0.23, 0x1ULL}, {"b.mp4", 0.5, 0x2ULL}};
        const std::vector<h3_video> gviews = cli::make_guide_views(clips, grefs);
        const h3_inputs mv_in = cli::build_inputs(gviews, no_sheets, no_audios, t2i.prompt, 0, 0, 0, 7);
        check::require(mv_in.guide_count == 2 && mv_in.guides[0].megapixels == 0.23 &&
                           mv_in.guides[0].audio != nullptr && mv_in.guides[0].window_mask == 0x1ULL &&
                           mv_in.guides[1].megapixels == 0.5 && mv_in.guides[1].audio == nullptr &&
                           mv_in.guides[1].window_mask == 0x2ULL && mv_in.audio == nullptr,
                       "make_guide_views + build_inputs preserves per-video mp, embedded audio, and window_mask");

        std::vector<engine::Pcm> pcms = {
            {.samples = std::vector<float>(400, 0.1f), .count = 200, .rate = 48000},
            {.samples = std::vector<float>(600, 0.2f), .count = 300, .rate = 32000},
            {.samples = std::vector<float>(800, 0.3f), .count = 400, .rate = 44100},
        };
        const auto av1 = cli::make_audio_views(std::span<const engine::Pcm>(pcms.data(), 1));
        const auto av3 = cli::make_audio_views(pcms);
        const h3_inputs a1_in = cli::build_inputs(no_guides, no_sheets, av1, t2i.prompt, 0, 0, 73, 7);
        const h3_inputs a3_in = cli::build_inputs(no_guides, no_sheets, av3, t2i.prompt, 0, 0, 73, 7);
        check::require(a1_in.audio == pcms[0].samples.data() && a1_in.audio_ref_count == 1 &&
                           a3_in.audio == nullptr && a3_in.audio_ref_count == 3 &&
                           a3_in.audio_refs[0].rate == 48000 && a3_in.audio_refs[1].rate == 32000 && a3_in.audio_refs[2].rate == 44100,
                       "N=1/N=3 make_audio_views + build_inputs");
        cli::check_audio_ref_mode(1, std::vector<std::string>{"audio=forced"});
        cli::check_audio_ref_mode(3, std::vector<std::string>{"audio=forced", "audio=generate"});
        expect_err([] { cli::check_audio_ref_mode(2, std::vector<std::string>{"audio=forced"}); }, "forced audio", "N=2 forced rejected");

        const std::string fake_mp4("\x00\x00\x00\x18" "ftypmp42\x00\x00\x00\x00mp42", 20);
        const std::string fake_mov("\x00\x00\x00\x14" "ftypqt  \x00\x00\x00\x00qt  ", 20);
        check::require(cli::sniff_image_ext(fake_mp4) == ".mp4", "sniff MP4 ftyp magic");
        check::require(cli::sniff_image_ext(fake_mov) == ".mov", "sniff MOV ftypqt magic");
        check::require(cli::sniff_image_ext("xxxx", "clip.avi") == ".avi" &&
                           cli::sniff_image_ext("xxxx", "s.flac") == ".flac" &&
                           cli::sniff_image_ext("xxxx", "s.ogg") == ".ogg" &&
                           cli::sniff_image_ext("xxxx", "s.m4a") == ".m4a",
                       "sniff hint extensions for avi/flac/ogg/m4a");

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
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","sampler":""})"); }, "sampler", "empty sampler in JSON");
      {
        const cli::RenderJob fm = cli::parse_render_json(R"({"prompt":"x","out":"/o.png","sampler":"FlowMatch"})");
        check::require(fm.sampler == "flowmatch" && fm.options.size() == 1 && fm.options[0] == "sampler=flowmatch",
                       "serve JSON forwards family-validated sampler identifiers");
      }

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
      expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","options":["models=/tmp/evil"]})"); }, "models", "options models rejected");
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
        const cli::RenderJob wb1 = cli::parse_render_json(
            R"({"prompt":"long","out":"/o.mp4","window_blend":"warmup:4:5"})");
        check::require(wb1.options.size() == 1 && wb1.options[0] == "window_blend=warmup:4:5",
                       "serve JSON forwards window_blend warmup:4:5");
        const cli::RenderJob wb2 = cli::parse_render_json(
            R"({"prompt":"long","out":"/o.mp4","window_blend":"pin:22"})");
        check::require(wb2.options.size() == 1 && wb2.options[0] == "window_blend=pin:22",
                       "serve JSON forwards window_blend pin:22");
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
            R"({"refs":["/s.mp4","/r1.png"],"prompt":"swap","out":"/o.mp4","preset":"viggle-remake","remake":true,"pins":"0","keyframe_until":0.9})");
        check::require(rm.options.size() == 4 && rm.options[0] == "preset=viggle-remake" && rm.options[1] == "remake=on" &&
                           rm.options[2] == "pins=0" && rm.options[3].starts_with("keyframe-until=0.9"),
                       "serve JSON parses preset, remake, pins, and keyframe_until");
        expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","remake":123})"); },
                   "remake", "invalid remake type rejected in JSON");
        expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","pins":[0]})"); },
                   "pins", "non-string pins rejected in JSON");
        expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","keyframe_until":"high"})"); },
                   "keyframe_until", "non-numeric keyframe_until rejected in JSON");
        expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","keyframe_until":1.5})"); },
                   "keyframe_until", "out-of-range keyframe_until rejected in JSON");
        const cli::RenderJob gl1 = cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","gpu_limit":50})");
        check::require(gl1.options.size() == 1 && gl1.options[0] == "gpu_limit=50", "serve JSON parses integer gpu_limit");
        const cli::RenderJob gl2 = cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","gpu_limit":"60%"})");
        check::require(gl2.options.size() == 1 && gl2.options[0] == "gpu_limit=60", "serve JSON parses percent gpu_limit");
        const cli::RenderJob gl3 = cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","gpu_limit":"off"})");
        check::require(gl3.options.size() == 1 && gl3.options[0] == "gpu_limit=100", "serve JSON parses gpu_limit=off");
        const cli::RenderJob gl4 = cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","options":["gpu-limit=75%"]})");
        check::require(gl4.options.size() == 1 && gl4.options[0] == "gpu-limit=75%", "serve JSON forwards gpu-limit via options");
        for (const char* bad_body : {R"({"prompt":"x","out":"/o.mp4","gpu_limit":9})",
                                     R"({"prompt":"x","out":"/o.mp4","gpu_limit":101})",
                                     R"({"prompt":"x","out":"/o.mp4","gpu_limit":-1})",
                                     R"({"prompt":"x","out":"/o.mp4","gpu_limit":"5%"})",
                                     R"({"prompt":"x","out":"/o.mp4","gpu_limit":"bogus"})",
                                     R"({"prompt":"x","out":"/o.mp4","gpu_limit":true})",
                                     R"({"prompt":"x","out":"/o.mp4","gpu_limit":50.5})"})
          expect_err([bad_body] { (void)cli::parse_render_json(bad_body); }, "gpu_limit", "invalid gpu_limit rejected in JSON");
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
        check::require(r4.kind == cli::RefKind::video && r4.path == "E:/path/vid.mp4" &&
                           std::abs(r4.mp - 0.23) < 1e-6,
                       "Windows forward-slash video ref with mp size");
        const cli::ParsedRef r5 = cli::parse_ref_spec(R"(E:\path\aud.wav)");
        check::require(r5.kind == cli::RefKind::audio && r5.path == R"(E:\path\aud.wav)" && r5.window_mask == 0,
                       "Windows drive-letter audio ref");
        struct ScopeCase { const char* spec; cli::RefKind kind; const char* path; double mp; std::uint64_t mask; };
        for (const ScopeCase& tc : std::array<ScopeCase, 5>{{
                 {"tail3s.mp4:w0", cli::RefKind::video, "tail3s.mp4", 0.0, 0x1ULL},
                 {"clip.mp4:0.5mp:w0-2", cli::RefKind::video, "clip.mp4", 0.5, 0x7ULL},
                 {"clip.mp4:w0,2:0.23mp", cli::RefKind::video, "clip.mp4", 0.23, 0x5ULL},
                 {R"(E:\path\sheet.png:640x768:W0,2-4)", cli::RefKind::image, R"(E:\path\sheet.png)",
                  640.0 * 768.0 / (1024.0 * 1024.0), 0x1DULL},
                 {R"(E:\dir:w0\vid.mp4)", cli::RefKind::video, R"(E:\dir:w0\vid.mp4)", 0.0, 0ULL},
             }}) {
          const cli::ParsedRef pr = cli::parse_ref_spec(tc.spec);
          check::require(pr.kind == tc.kind && pr.path == tc.path && std::abs(pr.mp - tc.mp) < 1e-6 &&
                             pr.window_mask == tc.mask,
                         std::string("parse_ref_spec ") + tc.spec);
        }
        for (const char* bad_ref : {"clip.mp4:w", "clip.mp4:w-1", "clip.mp4:w2-1", "clip.mp4:w64", "clip.mp4:w0,",
                                    "clip.mp4:w,0", "clip.mp4:w0-1-2", "clip.mp4:w0:w1", "clip.mp4:0.5mp:0.23mp",
                                    "aud.wav:w0"})
          expect_err([bad_ref] { (void)cli::parse_ref_spec(bad_ref); }, "ref", std::string("reject ") + bad_ref);
      }
    }

    test_serve_option_isolation();
    test_openai_router();
  });
}
