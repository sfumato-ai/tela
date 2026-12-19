#include "check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "engine/engine_internal.h"
#include "engine/media.h"
#include "render_spec.h"
#include "serve.h"
#include "serve/live_preview.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using namespace tela;
using check::require;

namespace {

namespace fs = std::filesystem;

std::uint32_t be32(const char* p) {
  const auto* b = reinterpret_cast<const unsigned char*>(p);
  return (std::uint32_t(b[0]) << 24) | (std::uint32_t(b[1]) << 16) | (std::uint32_t(b[2]) << 8) | std::uint32_t(b[3]);
}

void check_png_size(const std::string& png, int width, int height, std::string_view label) {
  require(png.size() >= 24 && std::memcmp(png.data(), "\x89PNG\r\n\x1a\n", 8) == 0,
          std::string(label) + ": PNG signature");
  require(std::memcmp(png.data() + 12, "IHDR", 4) == 0, std::string(label) + ": IHDR");
  require(int(be32(png.data() + 16)) == width && int(be32(png.data() + 20)) == height,
          std::string(label) + ": PNG dimensions");
}

struct FakePipeline : engine::Pipeline {
  engine::PreviewFramesView view{};
  std::vector<std::uint8_t> frames;

  engine::ModelSpec spec() const override { return {}; }
  engine::RenderMeta meta() const override { return {}; }
  void configure(const engine::Options&, const gpu::Profile&, cudaStream_t, tela_progress_fn, void*) override {}
  engine::RenderResult render(const tela_inputs&, cudaStream_t, tela_progress_fn, void*) override { return {}; }
  void free_vram(cudaStream_t) override {}
  void release_vram(cudaStream_t) noexcept override {}
  engine::PreviewFramesView preview_frames() const noexcept override { return view; }
};

void test_live_preview_capture() {
  tela_engine eng;
  eng.pipeline = std::make_unique<FakePipeline>();
  auto* fake = static_cast<FakePipeline*>(eng.pipeline.get());
  std::mutex mu;
  std::condition_variable cv;
  std::vector<cli::PreviewUpdate> updates;
  const auto sink = [&](cli::PreviewUpdate update) {
    {
      std::lock_guard<std::mutex> lock(mu);
      updates.push_back(std::move(update));
    }
    cv.notify_all();
  };
  cli::LivePreviewCapture capture(&eng, sink);
  const auto wait_updates = [&](std::size_t count) {
    std::unique_lock<std::mutex> lock(mu);
    require(cv.wait_for(lock, std::chrono::seconds(5), [&] { return updates.size() >= count; }),
            "live preview update timed out");
    return updates.back();
  };

  fake->frames.resize(10u * 8u * 8u * 3u);
  for (std::size_t f = 0; f < 10; ++f)
    for (std::size_t i = 0; i < 8u * 8u * 3u; ++i) fake->frames[f * 8u * 8u * 3u + i] = std::uint8_t((f * 29 + i) & 0xFFu);
  fake->view = {.rgb = fake->frames.data(), .frame_count = 10, .width = 8, .height = 8, .fps = 12.f};

  tela_progress_event vae{};
  vae.stage = TELA_STAGE_STEP_X0;
  vae.step = 2;
  vae.steps = 6;
  capture.submit(vae);
  const cli::PreviewUpdate first = wait_updates(1);
  require(first.source == "vae" && first.step == 2 && first.steps == 6 && first.frame_count == 8 &&
              first.frame_width == 8 && first.frame_height == 8 && first.fps == 12.f,
          "TAEH3 preview metadata matches capped strip");
  require(first.png && !first.png->empty(), "TAEH3 preview PNG present");
  check_png_size(*first.png, 64, 8, "TAEH3 strip");

  fake->view = {};
  constexpr int k_latent_channels = 24, k_t = 12, k_h = 2, k_w = 2;
  std::vector<float> latent(std::size_t(k_latent_channels) * k_t * k_h * k_w, 0.f);
  for (int c = 0; c < k_latent_channels; ++c)
    for (int t = 0; t < k_t; ++t)
      for (int i = 0; i < k_h * k_w; ++i)
        latent[(std::size_t(c) * k_t + t) * k_h * k_w + i] = float(c - 12) * 0.1f + float(t) * 0.01f;
  tela_progress_event linear{};
  linear.stage = TELA_STAGE_STEP_X0;
  linear.step = 3;
  linear.steps = 6;
  linear.video_t = k_t;
  linear.video_h = k_h;
  linear.video_w = k_w;
  linear.width = 32;
  linear.height = 32;
  linear.latent_channels = k_latent_channels;
  linear.denoised = latent.data();
  linear.is_device = 0;
  capture.submit(linear);
  const cli::PreviewUpdate fallback = wait_updates(2);
  require(fallback.source == "linear" && fallback.step == 3 && fallback.steps == 6 &&
              fallback.frame_count == 3 && fallback.frame_width == 32 && fallback.frame_height == 32 &&
              fallback.fps == 0.f,
          "linear fallback metadata matches keyframe strip");
  check_png_size(*fallback.png, 96, 32, "linear strip");
  for (int step = 4; step <= 7; ++step) {
    linear.step = step;
    capture.submit(linear);
  }
  const cli::PreviewUpdate queued = wait_updates(6);
  require(queued.source == "linear" && queued.step == 7, "queued preview submits all drain in order");
}

void write_bytes(const fs::path& path, std::string_view bytes) {
  std::FILE* file = os::open_file_write(path);
  require(file != nullptr, "open_file_write failed for " + path.string());
  const bool ok = bytes.empty() || std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
  const int closed = std::fclose(file);
  require(ok && closed == 0, "write bytes failed for " + path.string());
}

void write_stub_safetensors(const fs::path& path) {
  std::vector<std::uint16_t> weights(4, 0x3f80);
  const TensorView view{Dtype::bf16, {1, 4}, reinterpret_cast<const std::byte*>(weights.data()), weights.size() * 2};
  std::vector<std::pair<std::string, TensorView>> tensors = {
      {"blocks.0.attn.qkv_proj.weight", view},
      {"audio_patch_proj.weight", view},
  };
  write_safetensors(path, tensors);
}

struct TestBackend {
  std::mutex mu;
  std::condition_variable cv;
  bool a_entered = false;
  bool a_emit = false;
  bool a_emitted = false;
  bool a_finish = false;
  std::vector<std::string> preview_modes;
};

void test_serve_preview_contract() {
  check::ScratchDir scratch("tela_serve_preview");
  const fs::path models = scratch.dir / "models";
  fs::create_directories(models / "diffusion_models");
  write_stub_safetensors(models / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors");
  const std::string fake_mp4("\x00\x00\x00\x18" "ftypmp42\x00\x00\x00\x00mp42", 20);
  const std::string png_header("\x89PNG\r\n\x1a\n", 8);
  const std::string png_a1 = png_header + "preview-a-1";
  const std::string png_a2 = png_header + "preview-a-2";
  const std::string png_b1 = png_header + "preview-b-1";
  TestBackend state;

  cli::RenderBackend backend;
  backend.models_dir = models;
  backend.default_model = "minimax-h3-ref2va-int4.safetensors";
  backend.work_dir = scratch.dir / "work";
  backend.job_ttl_s = 1800;
  backend.max_video_jobs = 8;
  backend.render = [&](const cli::RenderSpec& spec, const cli::RenderProgress& progress) -> cli::RenderResult {
    {
      std::lock_guard<std::mutex> lock(state.mu);
      state.preview_modes.push_back(spec.preview);
    }
    if (spec.prompt == "preview-fail") throw std::runtime_error("preview backend failure");
    if (spec.prompt == "preview-a") {
      std::unique_lock<std::mutex> lock(state.mu);
      state.a_entered = true;
      state.cv.notify_all();
      state.cv.wait(lock, [&] { return state.a_emit; });
      if (progress.preview) {
        progress.preview(cli::PreviewUpdate{std::make_shared<const std::string>(png_a1), "vae", 1, 6, 3, 8, 4, 12.f});
        progress.preview(cli::PreviewUpdate{std::make_shared<const std::string>(png_a2), "vae", 2, 6, 3, 8, 4, 12.f});
      }
      state.a_emitted = true;
      state.cv.notify_all();
      state.cv.wait(lock, [&] { return state.a_finish; });
    } else if (spec.prompt == "preview-b") {
      if (progress.preview)
        progress.preview(cli::PreviewUpdate{std::make_shared<const std::string>(png_b1), "linear", 1, 4, 2, 6, 4, 0.f});
    }
    write_bytes(spec.out, fake_mp4);
    return cli::RenderResult{spec.out, 3.0, 2.0, 0.2, 0.1, 0.0, 1.5, 0.3, 0.1, false,
                             spec.frames > 0 ? spec.frames : 96, spec.width > 0 ? spec.width : 720,
                             spec.height > 0 ? spec.height : 1280, 0, 0};
  };

  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client client("127.0.0.1", server.port());

  const auto post_video = [&](const std::string& body, std::string_view content_type = "application/json") {
    const auto res = client.Post("/v1/videos", body, std::string(content_type));
    require(static_cast<bool>(res), "POST /v1/videos transport");
    return *res;
  };
  const auto wait_for_preview = [&](const std::string& id, bool available, int revision) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
      const auto res = client.Get("/v1/videos/" + id);
      require(res && res->status == 200, "GET /v1/videos/{id} while waiting for preview");
      const nlohmann::json j = nlohmann::json::parse(res->body);
      if (j.contains("preview") && j["preview"]["available"].get<bool>() == available &&
          j["preview"]["revision"].get<std::uint64_t>() >= std::uint64_t(revision))
        return j;
      std::this_thread::yield();
    }
    throw std::runtime_error("timed out waiting for preview state");
  };
  const auto wait_completed = [&](const std::string& id) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline) {
      const auto res = client.Get("/v1/videos/" + id);
      require(res && res->status == 200, "GET /v1/videos/{id} while waiting for completion");
      const nlohmann::json j = nlohmann::json::parse(res->body);
      if (j["status"] == "completed") return j;
      std::this_thread::yield();
    }
    throw std::runtime_error("timed out waiting for video completion");
  };

  const auto r_a = post_video(R"({"prompt":"preview-a","frames":4,"preview":"vae:fps=12"})");
  require(r_a.status == 202, "preview job A accepted");
  const auto j_a = nlohmann::json::parse(r_a.body);
  require(j_a["preview"]["enabled"] == true && j_a["preview"]["available"] == false &&
              j_a["preview"]["url"] == "/v1/videos/" + j_a["id"].get<std::string>() + "/preview" &&
              j_a["preview"]["revision"] == 0,
          "queued preview job exposes preview metadata");
  const std::string id_a = j_a["id"].get<std::string>();
  {
    std::unique_lock<std::mutex> lock(state.mu);
    require(state.cv.wait_for(lock, std::chrono::seconds(5), [&] { return state.a_entered; }),
            "preview job A entered backend");
  }
  const auto not_ready = client.Get("/v1/videos/" + id_a + "/preview");
  require(not_ready && not_ready->status == 409 && not_ready->get_header_value("x-should-retry") == "true",
          "GET /preview before first frame returns 409 with retry hint");
  require(nlohmann::json::parse(not_ready->body)["error"]["code"] == "preview_not_ready",
          "not-ready preview error code");

  const auto r_b = post_video(R"({"prompt":"preview-b","frames":4,"preview":"linear"})");
  require(r_b.status == 202, "preview job B accepted");
  const std::string id_b = nlohmann::json::parse(r_b.body)["id"].get<std::string>();
  {
    std::lock_guard<std::mutex> lock(state.mu);
    state.a_emit = true;
  }
  state.cv.notify_all();
  {
    std::unique_lock<std::mutex> lock(state.mu);
    require(state.cv.wait_for(lock, std::chrono::seconds(5), [&] { return state.a_emitted; }),
            "preview job A emitted frames");
  }
  const nlohmann::json ready_a = wait_for_preview(id_a, true, 2);
  require(ready_a["preview"]["source"] == "vae" && ready_a["preview"]["step"] == 2 &&
              ready_a["preview"]["steps"] == 6 && ready_a["preview"]["frame_count"] == 3 &&
              ready_a["preview"]["frame_width"] == 8 && ready_a["preview"]["frame_height"] == 4 &&
              ready_a["preview"]["fps"] == 12.0,
          "preview job A metadata");
  const auto png_res = client.Get("/v1/videos/" + id_a + "/preview");
  require(png_res && png_res->status == 200 && png_res->body == png_a2,
          "GET /preview returns latest PNG bytes");
  require(png_res->get_header_value("Content-Type") == "image/png" &&
              png_res->get_header_value("Cache-Control") == "no-store",
          "preview response headers");

  const nlohmann::json queued_b = wait_for_preview(id_b, false, 0);
  require(queued_b["preview"]["available"] == false,
          "queued job B does not inherit job A preview");
  const auto b_not_ready = client.Get("/v1/videos/" + id_b + "/preview");
  require(b_not_ready && b_not_ready->status == 409 &&
              nlohmann::json::parse(b_not_ready->body)["error"]["code"] == "preview_not_ready",
          "queued job B preview is isolated from job A");
  {
    std::lock_guard<std::mutex> lock(state.mu);
    state.a_finish = true;
  }
  state.cv.notify_all();
  require(wait_completed(id_a)["status"] == "completed", "preview job A completed");
  require(wait_completed(id_b)["status"] == "completed", "preview job B completed");
  const nlohmann::json ready_b = wait_for_preview(id_b, true, 1);
  require(ready_b["preview"]["source"] == "linear" && ready_b["preview"]["frame_count"] == 2 &&
              ready_b["preview"]["frame_width"] == 6 && ready_b["preview"]["frame_height"] == 4 &&
              ready_b["preview"]["fps"] == 0.0,
          "preview job B metadata");
  const auto b_png = client.Get("/v1/videos/" + id_b + "/preview");
  require(b_png && b_png->status == 200 && b_png->body == png_b1,
          "GET /preview returns job B PNG");
  const auto sse = client.Get("/v1/videos/" + id_a + "/events");
  require(sse && sse->status == 200 && sse->body.find("event: completed") != std::string::npos &&
              sse->body.find("\"preview\"") != std::string::npos &&
              sse->body.find("\"source\":\"vae\"") != std::string::npos,
          "completed SSE event carries preview metadata");

  const auto r_plain = post_video(R"({"prompt":"plain","frames":4})");
  require(r_plain.status == 202, "plain job accepted");
  const nlohmann::json plain = nlohmann::json::parse(r_plain.body);
  require(!plain.contains("preview"), "job without preview omits preview metadata");
  const std::string id_plain = plain["id"].get<std::string>();
  require(wait_completed(id_plain)["status"] == "completed", "plain job completed");
  const auto plain_preview = client.Get("/v1/videos/" + id_plain + "/preview");
  require(plain_preview && plain_preview->status == 404 &&
              nlohmann::json::parse(plain_preview->body)["error"]["code"] == "preview_not_enabled",
          "plain job /preview returns preview_not_enabled");
  const auto post_preview = client.Post("/v1/videos/" + id_plain + "/preview", "{}", "application/json");
  require(post_preview && post_preview->status == 405 && post_preview->get_header_value("Allow") == "GET",
          "POST /preview returns 405 Allow GET");

  for (const char* bad : {R"({"prompt":"x","preview":"/etc/passwd"})",
                          R"({"prompt":"x","preview":"https://huggingface.co/x"})",
                          R"({"prompt":"x","preview":"bogus"})", R"({"prompt":"x","preview":"auto"})",
                          R"({"prompt":"x","preview":"on"})", R"({"prompt":"x","preview":"linear:fps=12"})",
                          R"({"prompt":"x","preview":"vae:fps=0"})", R"({"prompt":"x","preview":7})"}) {
    const auto res = post_video(bad);
    require(res.status == 400 && nlohmann::json::parse(res.body)["error"]["param"] == "preview",
            std::string("invalid preview rejected: ") + bad);
  }

  const auto r_off = post_video(R"({"prompt":"explicit-off","frames":4,"preview":"off"})");
  require(r_off.status == 202 && !nlohmann::json::parse(r_off.body).contains("preview"),
          "explicit preview off is accepted without preview metadata");
  const std::string id_off = nlohmann::json::parse(r_off.body)["id"].get<std::string>();
  require(wait_completed(id_off)["status"] == "completed", "explicit preview off job completed");
  const auto off_preview = client.Get("/v1/videos/" + id_off + "/preview");
  require(off_preview && off_preview->status == 404 &&
              nlohmann::json::parse(off_preview->body)["error"]["code"] == "preview_not_enabled",
          "explicit preview off /preview returns preview_not_enabled");

  const auto r_fail = post_video(R"({"prompt":"preview-fail","frames":4,"preview":"linear"})");
  require(r_fail.status == 202, "preview failure job accepted");
  const std::string id_fail = nlohmann::json::parse(r_fail.body)["id"].get<std::string>();
  {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    bool failed = false;
    while (std::chrono::steady_clock::now() < deadline) {
      const auto res = client.Get("/v1/videos/" + id_fail);
      require(res && res->status == 200, "GET failed preview job");
      const nlohmann::json j = nlohmann::json::parse(res->body);
      if (j["status"] == "failed") { failed = true; break; }
      std::this_thread::yield();
    }
    require(failed, "preview failure job reached failed status");
  }
  const auto failed_preview = client.Get("/v1/videos/" + id_fail + "/preview");
  require(failed_preview && failed_preview->status == 404 &&
              nlohmann::json::parse(failed_preview->body)["error"]["code"] == "preview_unavailable",
          "failed job with no preview returns preview_unavailable");

  const std::string boundary = "----TelaPreview";
  const std::string bad_multipart =
      "--" + boundary + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nx\r\n--" +
      boundary + "\r\nContent-Disposition: form-data; name=\"preview\"\r\n\r\nbogus\r\n--" + boundary + "--\r\n";
  {
    const auto res = post_video(bad_multipart, "multipart/form-data; boundary=" + boundary);
    require(res.status == 400 && nlohmann::json::parse(res.body)["error"]["param"] == "preview",
            "invalid multipart preview rejected");
  }
  const std::string multipart =
      "--" + boundary + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nmultipart-preview\r\n--" +
      boundary + "\r\nContent-Disposition: form-data; name=\"preview\"\r\n\r\nvae:fps=6\r\n--" +
      boundary + "\r\nContent-Disposition: form-data; name=\"frames\"\r\n\r\n4\r\n--" + boundary + "--\r\n";
  const auto r_mp = post_video(multipart, "multipart/form-data; boundary=" + boundary);
  require(r_mp.status == 202, "multipart preview job accepted");
  const std::string id_mp = nlohmann::json::parse(r_mp.body)["id"].get<std::string>();
  require(wait_completed(id_mp)["status"] == "completed", "multipart preview job completed");
  {
    std::lock_guard<std::mutex> lock(state.mu);
    require(!state.preview_modes.empty() && state.preview_modes.front() == "on:fps=12" &&
                std::count(state.preview_modes.begin(), state.preview_modes.end(), "on:fps=6") == 1,
            "HTTP preview modes normalized for engine");
  }

  server.stop();
}

}  // namespace

int main() {
  return check::run("serve_preview", [] {
    test_live_preview_capture();
    test_serve_preview_contract();
  });
}
