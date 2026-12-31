#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/os.h"
#include "serve/http.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace serve = tela::serve;
using check::require;
using tela::serve_test::ClientResponse;
using tela::serve_test::Header;
using tela::serve_test::SseClient;

void write_bytes(const fs::path& path, std::string_view data) {
  std::FILE* fp = tela::os::open_file_write(path);
  require(fp != nullptr, "open_file_write failed");
  if (!data.empty()) {
    require(std::fwrite(data.data(), 1, data.size(), fp) == data.size(), "fwrite failed");
  }
  require(std::fclose(fp) == 0, "fclose failed");
}

int test_adversarial_routes_matrix(const fs::path& work_dir) {
  int cells = 0;
  std::atomic<int> render_calls{0};
  std::atomic<int> free_calls{0};

  serve::RenderBackend backend;
  backend.gpu_name = "RTX-Adversarial";
  backend.default_model = "h3_mini";
  backend.vram_info = [] { return serve::VramInfo{16000, 24000}; };
  backend.free_vram = [&] {
    free_calls.fetch_add(1, std::memory_order_relaxed);
    return serve::VramInfo{22000, 24000};
  };
  backend.list_models = [] {
    return nlohmann::json{
        {"object", "list"},
        {"data", nlohmann::json::array({{{"id", "h3_mini"}, {"object", "model"}, {"owned_by", "tela"}}})},
    };
  };
  backend.render_video = [&](const serve::VideoRenderRequest& req, const serve::RenderContext&) {
    render_calls.fetch_add(1, std::memory_order_relaxed);
    write_bytes(req.output_path, "MP4_OK");
    return serve::VideoRenderResult{24, 320, 240, 1.0, 0.5, 0.2, 0.2, 0.1, false, {}};
  };

  serve::ServerOptions cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.work_dir = work_dir;
  cfg.max_body_mb = 1;
  cfg.initially_ready = true;

  serve::Server server(std::move(backend), cfg);
  server.start();
  const int port = server.port();

  std::string deep_json;
  for (int i = 0; i < 128; ++i) deep_json += "{\"a\":";
  deep_json += "1";
  for (int i = 0; i < 128; ++i) deep_json += "}";

  const std::array<std::string, 8> malformed_bodies = {
      "",
      "{",
      R"({"prompt":)",
      "[]",
      "\"just_a_string\"",
      "12345",
      "null",
      deep_json,
  };
  for (const std::string& body : malformed_bodies) {
    const ClientResponse r = tela::serve_test::post(port, "/v1/videos", body);
    require(r.status == 400, "malformed /v1/videos body must return 400, got " + std::to_string(r.status));
    ++cells;
  }

  {
    const std::string big_body(std::size_t(1100) * 1024u, 'x');
    const ClientResponse r = tela::serve_test::post(port, "/v1/videos", big_body);
    require(r.status == 413, "oversized body must return 413, got " + std::to_string(r.status));
    ++cells;
  }

  {
    const ClientResponse r_mp =
        tela::serve_test::post(port, "/v1/videos", "--bad\r\nno-end", "multipart/form-data; boundary=bad");
    require(r_mp.status == 400, "broken multipart must return 400, got " + std::to_string(r_mp.status));
    ++cells;

    const ClientResponse r_ct = tela::serve_test::post(port, "/v1/videos", "not-json-body", "text/plain");
    require(r_ct.status == 400 || r_ct.status == 415, "bad content-type must fail closed");
    ++cells;
  }

  const std::array<std::string, 16> bad_video_payloads = {
      R"({})",
      R"({"prompt":""})",
      R"({"prompt":"hi","size":"0x0"})",
      R"({"prompt":"hi","size":"abc"})",
      R"({"prompt":"hi","size":"-128x128"})",
      R"({"prompt":"hi","size":"0mp"})",
      R"({"prompt":"hi","size":"128x0"})",
      R"({"prompt":"hi","seconds":"0"})",
      R"({"prompt":"hi","seconds":"-5"})",
      R"({"prompt":"hi","seconds":"abc"})",
      R"({"prompt":"hi","fps":0})",
      R"({"prompt":"hi","fps":-24})",
      R"({"prompt":"hi","seed":"not_an_int"})",
      R"({"prompt":"hi","width":-16,"height":128})",
      R"({"prompt":"hi","frames":-5})",
      R"({"prompt":"hi","preview":"maybe"})",
  };
  for (const std::string& payload : bad_video_payloads) {
    const ClientResponse r = tela::serve_test::post(port, "/v1/videos", payload);
    require(r.status == 400, "invalid video payload must return 400 for " + payload + ", got " + std::to_string(r.status));
    ++cells;
  }

  const std::array<std::pair<const char*, const char*>, 12> bad_routes = {{
      {"GET", "/v1/does_not_exist"},
      {"POST", "/v1/does_not_exist"},
      {"GET", "/v1/videos/../../../etc/passwd"},
      {"DELETE", "/health"},
      {"POST", "/livez"},
      {"PUT", "/v1/videos"},
      {"PATCH", "/v1/models"},
      {"GET", "/free"},
      {"GET", "/v1/videos/vid_nonexistent"},
      {"DELETE", "/v1/videos/vid_nonexistent"},
      {"GET", "/v1/videos/vid_nonexistent/content"},
      {"POST", "/v1/videos/vid_nonexistent/remix"},
  }};
  for (const auto& [method, path] : bad_routes) {
    const ClientResponse r = tela::serve_test::request(port, method, path);
    require(r.status == 400 || r.status == 404 || r.status == 405,
            std::string("unexpected status ") + std::to_string(r.status) + " for " + method + " " + path);
    ++cells;
  }

  require(render_calls.load(std::memory_order_relaxed) == 0, "adversarial payloads must not invoke render_video");
  require(tela::serve_test::get(port, "/health").status == 200, "/health 200");
  require(tela::serve_test::get(port, "/livez").status == 200, "/livez 200");
  require(tela::serve_test::get(port, "/readyz").status == 200, "/readyz 200");
  require(tela::serve_test::get(port, "/metrics").status == 200, "/metrics 200");
  require(tela::serve_test::post(port, "/free", "{}").status == 200 && free_calls.load() >= 1, "POST /free 200");
  cells += 5;

  server.stop();
  return cells;
}

int test_eight_thread_live_race_tsan(const fs::path& work_dir) {
  std::mutex hold_mu;
  std::condition_variable hold_cv;
  bool release_all = false;
  std::atomic<int> started{0};

  serve::RenderBackend backend;
  backend.gpu_name = "RTX-Race";
  backend.default_model = "h3_mini";
  backend.vram_info = [] { return serve::VramInfo{16000, 24000}; };
  backend.free_vram = [] { return serve::VramInfo{22000, 24000}; };
  backend.render_video = [&](const serve::VideoRenderRequest& req, const serve::RenderContext& ctx) {
    started.fetch_add(1, std::memory_order_acq_rel);
    ctx.on_progress(10);
    {
      std::unique_lock<std::mutex> lk(hold_mu);
      hold_cv.wait_for(lk, std::chrono::milliseconds(15), [&] { return release_all || ctx.check_cancelled(); });
    }
    if (ctx.check_cancelled()) throw std::runtime_error("cancelled");
    ctx.on_progress(90);
    write_bytes(req.output_path, "MP4_RACE");
    return serve::VideoRenderResult{8, 128, 128, 0.2, 0.1, 0.05, 0.03, 0.02, false, {}};
  };

  serve::ServerOptions cfg;
  cfg.host = "127.0.0.1";
  cfg.port = 0;
  cfg.work_dir = work_dir;
  cfg.max_body_mb = 1;
  cfg.max_video_jobs = 64;
  cfg.initially_ready = true;

  serve::Server server(std::move(backend), cfg);
  server.start();
  const int port = server.port();

  constexpr int k_threads = 8;
  constexpr int k_rounds = 12;
  std::barrier gate(k_threads);
  std::mutex id_mu;
  std::vector<std::string> job_ids;
  std::atomic<int> failures{0};
  std::mutex err_mu;
  std::string first_err;
  auto record_fail = [&](const std::string& msg) {
    failures.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(err_mu);
    if (first_err.empty()) first_err = msg;
  };

  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int tid = 0; tid < k_threads; ++tid) {
    threads.emplace_back([&, tid] {
      for (int r = 0; r < k_rounds; ++r) {
        gate.arrive_and_wait();
        try {
          if (tid < 3) {
            const std::string body = R"({"prompt":"race_)" + std::to_string(tid) + "_" + std::to_string(r) + R"("})";
            const ClientResponse resp = tela::serve_test::post(port, "/v1/videos", body);
            if (resp.status == 202 || resp.status == 200) {
              const auto j = nlohmann::json::parse(resp.body);
              if (j.contains("id") && j["id"].is_string()) {
                std::lock_guard<std::mutex> lk(id_mu);
                job_ids.push_back(j["id"].get<std::string>());
              }
            } else if (resp.status != 429 && resp.status != 503) {
              record_fail("unexpected POST /v1/videos status " + std::to_string(resp.status));
            }
          } else if (tid < 5) {
            std::string target_id;
            {
              std::lock_guard<std::mutex> lk(id_mu);
              if (!job_ids.empty()) target_id = job_ids[static_cast<std::size_t>(r) % job_ids.size()];
            }
            if (!target_id.empty()) {
              SseClient sse = SseClient::open(port, "/v1/videos/" + target_id + "/events", {}, 3000);
              const int st = sse.response_head().status;
              if (st != 200 && st != 404) record_fail("unexpected SSE status " + std::to_string(st));
              (void)sse.next_frame(50);
              sse.close_rst();
            }
          } else if (tid == 5) {
            std::string target_id;
            {
              std::lock_guard<std::mutex> lk(id_mu);
              if (!job_ids.empty()) target_id = job_ids.back();
            }
            if (!target_id.empty()) {
              const ClientResponse resp = tela::serve_test::del(port, "/v1/videos/" + target_id);
              if (resp.status != 200 && resp.status != 404 && resp.status != 409) {
                record_fail("unexpected DELETE status " + std::to_string(resp.status));
              }
            }
          } else if (tid == 6) {
            const ClientResponse resp = tela::serve_test::post(port, "/free", "{}");
            if (resp.status != 200 && resp.status != 409 && resp.status != 503) {
              record_fail("unexpected POST /free status " + std::to_string(resp.status));
            }
          } else {
            const ClientResponse h = tela::serve_test::get(port, "/health");
            if (h.status != 200) record_fail("GET /health failed during race");
            const ClientResponse m = tela::serve_test::get(port, "/metrics");
            if (m.status != 200) record_fail("GET /metrics failed during race");
          }
        } catch (const std::exception& ex) {
          record_fail(std::string("race thread exception: ") + ex.what());
        }
      }
    });
  }

  for (std::thread& t : threads) t.join();
  {
    std::lock_guard<std::mutex> lk(hold_mu);
    release_all = true;
  }
  hold_cv.notify_all();

  require(failures.load() == 0, "serve_adversarial 8T race failed: " + first_err);
  require(!job_ids.empty(), "serve_adversarial 8T race must enqueue jobs");
  require(started.load(std::memory_order_acquire) > 0, "serve_adversarial 8T race must execute renders");
  require(tela::serve_test::get(port, "/health").status == 200, "server must remain healthy post-race");
  server.stop();
  return k_threads * k_rounds;
}

}  // namespace

int main() {
  return check::run("serve_adversarial", [] {
    const check::ScratchDir tmp("serve_adversarial");
    const int c_routes = test_adversarial_routes_matrix(tmp.dir / "routes");
    const int c_race = test_eight_thread_live_race_tsan(tmp.dir / "race");
    const int total = c_routes + c_race;
    std::printf("PASS serve_adversarial: %d cells (routes=%d race_8t=%d)\n", total, c_routes, c_race);
  });
}
