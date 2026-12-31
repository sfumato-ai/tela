#include "common/test_support.h"
#include "engine/engine_internal.h"
#include "tela/engine.h"

#include <array>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace tela;
using check::require;

class FaultPipeline final : public engine::Pipeline {
 public:
  enum class FaultMode : std::uint8_t { ok, throw_std, throw_int };

  FaultPipeline() { preview_buf_.assign(std::size_t(8) * 8 * 3, 0x33u); }

  void set_fault(FaultMode m) noexcept { mode_.store(static_cast<int>(m), std::memory_order_release); }

  engine::ModelSpec spec() const override {
    engine::ModelSpec s{};
    s.family = "fault";
    s.default_fps = 24.0f;
    s.latent_channels = 16;
    return s;
  }

  engine::RenderMeta meta() const override { return {"fault", "fault_stub", "bf16"}; }

  void configure(const engine::Options&, const gpu::Profile&, cudaStream_t, tela_progress_fn, void*) override {
    maybe_throw("configure_fault");
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t, tela_progress_fn fn, void* ctx) override {
    const std::uint64_t id = calls_.fetch_add(1, std::memory_order_relaxed);
    const int m = mode_.load(std::memory_order_acquire);
    if (m == static_cast<int>(FaultMode::throw_std)) throw std::runtime_error("render_std_fault_" + std::to_string(id));
    if (m == static_cast<int>(FaultMode::throw_int)) throw 42;

    if (fn) {
      tela_progress_event ev{};
      ev.stage = TELA_STAGE_STEP_X0;
      ev.step = 0;
      ev.steps = 1;
      ev.width = 8;
      ev.height = 8;
      ev.frames = 1;
      fn(ctx, &ev);
    }

    engine::RenderResult res{};
    res.width = in.width > 0 ? in.width : 8;
    res.height = in.height > 0 ? in.height : 8;
    res.frame_count = 1;
    res.fps = 24.0f;
    res.frames.assign(std::size_t(res.width) * static_cast<std::size_t>(res.height) * 3u, 0x22u);
    res.audio_latent = {0.25f, -0.5f, 0.75f, 1.0f};
    res.audio_latent_shape = {1, 2, 2, 0};
    res.audio_latent_ndim = 3;
    return res;
  }

  void free_vram(cudaStream_t) override { maybe_throw("free_vram_fault"); }
  void release_vram(cudaStream_t) noexcept override {}
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_ = flag; }
  void set_progress_tracker(engine::ProgressBands* tracker) noexcept override { tracker_ = tracker; }

  engine::PreviewFramesView preview_frames() const noexcept override {
    return {preview_buf_.data(), 1, 8, 8, 24.0f};
  }

 private:
  void maybe_throw(const char* where) const {
    const int m = mode_.load(std::memory_order_acquire);
    if (m == static_cast<int>(FaultMode::throw_std)) throw std::runtime_error(where);
    if (m == static_cast<int>(FaultMode::throw_int)) throw 7;
  }

  std::atomic<int> mode_{0};
  std::atomic<std::uint64_t> calls_{0};
  const std::atomic<bool>* cancel_ = nullptr;
  engine::ProgressBands* tracker_ = nullptr;
  std::vector<std::uint8_t> preview_buf_;
};

tela_engine* make_stub_engine(std::shared_ptr<FaultPipeline> pipe) {
  auto* eng = new tela_engine();
  eng->pipeline = std::move(pipe);
  eng->is_ready = true;
  eng->cached_preview = engine::PreviewMode::on;
  eng->last_spec = {24.0f, 16, 0, 0, 0, "fault"};
  return eng;
}

int test_null_and_invalid_matrix() {
  int cells = 0;

  require(tela_abi_version() == TELA_ABI_VERSION, "abi version");
  require(tela_inputs_bytes() == sizeof(tela_inputs), "inputs size");
  require(tela_outputs_bytes() == sizeof(tela_outputs), "outputs size");
  require(tela_picture_bytes() == sizeof(tela_picture), "picture size");
  require(tela_video_bytes() == sizeof(tela_video), "video size");
  require(tela_output_spec_bytes() == sizeof(tela_output_spec), "output_spec size");
  require(tela_progress_event_bytes() == sizeof(tela_progress_event), "progress_event size");
  require(tela_audio_ref_bytes() == sizeof(tela_audio_ref), "audio_ref size");
  cells += 8;

  const char* unknown_opt[1] = {"totally-unknown-abi-key=1"};
  const char* null_entry[1] = {nullptr};

  require(tela_open(nullptr, 1) == nullptr && std::strlen(tela_error(nullptr)) > 0, "open(null, 1)");
  require(tela_open(unknown_opt, -1) == nullptr && std::strlen(tela_error(nullptr)) > 0, "open(opts, -1)");
  require(tela_open(null_entry, 1) == nullptr && std::strlen(tela_error(nullptr)) > 0, "open({null}, 1)");
  require(tela_open(unknown_opt, 1) == nullptr && std::strlen(tela_error(nullptr)) > 0, "open(unknown)");
  require(tela_open_ex(nullptr, 2, nullptr, nullptr) == nullptr, "open_ex(null, 2)");
  require(tela_open_ex(unknown_opt, -5, nullptr, nullptr) == nullptr, "open_ex(opts, -5)");
  cells += 6;

  require(tela_set(nullptr, unknown_opt, 1) != 0 && std::strlen(tela_error(nullptr)) > 0, "set(null)");
  require(tela_render(nullptr, nullptr, nullptr) != 0 && std::strlen(tela_error(nullptr)) > 0, "render(null)");
  require(tela_free_vram(nullptr) != 0 && std::strlen(tela_error(nullptr)) > 0, "free_vram(null)");
  require(tela_preview_mode(nullptr) == 0, "preview_mode(null)");
  tela_set_progress(nullptr, nullptr, nullptr);
  tela_cancel(nullptr);
  tela_close(nullptr);
  cells += 7;

  require(tela_quantize_checkpoint(nullptr, 1, "out.safetensors", nullptr, nullptr) != 0, "quant(null_opts)");
  require(tela_quantize_checkpoint(unknown_opt, -1, "out.safetensors", nullptr, nullptr) != 0, "quant(neg_count)");
  require(tela_quantize_checkpoint(unknown_opt, 0, nullptr, nullptr, nullptr) != 0, "quant(null_out)");
  require(tela_quantize_checkpoint(unknown_opt, 1, "out.safetensors", nullptr, nullptr) != 0, "quant(unknown_opt)");
  cells += 4;

  tela_output_spec ospec{};
  const float* lat = nullptr;
  const std::uint8_t* rgb = nullptr;
  int pass_i = 0, pass_n = 0;
  double bs = 0.0, be = 0.0;
  require(tela_get_output_spec(nullptr, &ospec) != 0, "get_output_spec(null_eng)");
  require(tela_get_audio_latent(nullptr, &lat, nullptr, nullptr, nullptr) != 0, "get_audio_latent(null_eng)");
  require(tela_get_preview_frames(nullptr, &rgb, nullptr, nullptr, nullptr, nullptr) != 0, "get_preview(null_eng)");
  require(tela_get_progress_pass(nullptr, &pass_i, &pass_n, &bs, &be) != 0, "get_progress_pass(null_eng)");
  cells += 4;

  auto pipe = std::make_shared<FaultPipeline>();
  tela_engine* eng = make_stub_engine(pipe);

  tela_inputs in{};
  tela_outputs out{};
  require(tela_set(eng, nullptr, 1) != 0 && std::strlen(tela_error(eng)) > 0, "set(eng, null, 1)");
  require(tela_set(eng, unknown_opt, -1) != 0 && std::strlen(tela_error(eng)) > 0, "set(eng, opts, -1)");
  require(tela_set(eng, null_entry, 1) != 0 && std::strlen(tela_error(eng)) > 0, "set(eng, {null}, 1)");
  require(tela_set(eng, unknown_opt, 1) != 0 && std::strlen(tela_error(eng)) > 0, "set(eng, unknown)");
  require(tela_render(eng, nullptr, &out) != 0 && std::strlen(tela_error(eng)) > 0, "render(eng, null_in)");
  require(tela_render(eng, &in, nullptr) != 0 && std::strlen(tela_error(eng)) > 0, "render(eng, null_out)");
  require(tela_get_output_spec(eng, nullptr) != 0, "get_output_spec(eng, null_spec)");
  require(tela_get_audio_latent(eng, nullptr, nullptr, nullptr, nullptr) != 0, "get_audio_latent(eng, null_data)");
  require(tela_get_preview_frames(eng, nullptr, nullptr, nullptr, nullptr, nullptr) != 0, "get_preview(eng, null_rgb)");
  cells += 9;

  require(tela_get_output_spec(eng, &ospec) == 0 && ospec.fps == 24.0f, "valid get_output_spec");
  require(tela_get_preview_frames(eng, &rgb, nullptr, nullptr, nullptr, nullptr) == 0 && rgb != nullptr,
          "valid get_preview_frames");
  require(tela_get_progress_pass(eng, &pass_i, &pass_n, &bs, &be) == 0, "valid get_progress_pass");
  cells += 3;

  tela_close(eng);
  return cells;
}

int test_throwing_pipeline_boundary() {
  int cells = 0;
  auto pipe = std::make_shared<FaultPipeline>();
  tela_engine* eng = make_stub_engine(pipe);

  tela_inputs in{};
  in.width = 8;
  in.height = 8;
  tela_outputs out{};

  for (FaultPipeline::FaultMode fm : {FaultPipeline::FaultMode::throw_std, FaultPipeline::FaultMode::throw_int}) {
    pipe->set_fault(fm);
    require(tela_render(eng, &in, &out) != 0, "throwing render returns nonzero");
    require(std::strlen(tela_error(eng)) > 0, "throwing render sets error");
    ++cells;

    require(tela_free_vram(eng) != 0, "throwing free_vram returns nonzero");
    require(std::strlen(tela_error(eng)) > 0, "throwing free_vram sets error");
    ++cells;

    const char* valid_opt[1] = {"seed=7"};
    const int set_rc = tela_set(eng, valid_opt, 1);
    require(set_rc != 0 && std::strlen(tela_error(eng)) > 0, "tela_set must fail closed with error");
    ++cells;
  }

  pipe->set_fault(FaultPipeline::FaultMode::ok);
  require(tela_render(eng, &in, &out) == 0, "recovered render succeeds");
  const float* lat = nullptr;
  std::size_t n_lat = 0;
  int shape[4] = {};
  int ndim = 0;
  require(tela_get_audio_latent(eng, &lat, &n_lat, shape, &ndim) == 0 && lat != nullptr && n_lat == 4u && ndim == 3,
          "audio latent exported after recovery");
  ++cells;

  tela_close(eng);
  return cells;
}

int test_eight_thread_abi_race_tsan() {
  auto pipe = std::make_shared<FaultPipeline>();
  tela_engine* eng = make_stub_engine(pipe);

  constexpr int k_threads = 8;
  constexpr int k_iters = 32;
  std::barrier gate(k_threads);
  std::atomic<int> failures{0};
  std::mutex err_mu;
  std::string first_err;
  auto record_fail = [&](const std::string& msg) {
    failures.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(err_mu);
    if (first_err.empty()) first_err = msg;
  };

  auto noop_cb = [](void*, const tela_progress_event*) {};

  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int tid = 0; tid < k_threads; ++tid) {
    threads.emplace_back([&, tid] {
      const char* bad_opt[1] = {"bad-race-opt=1"};
      const char* ok_opt[1] = {"seed=123"};
      for (int it = 0; it < k_iters; ++it) {
        gate.arrive_and_wait();
        if (tid == 0) {
          pipe->set_fault((it % 3 == 0)   ? FaultPipeline::FaultMode::ok
                          : (it % 3 == 1) ? FaultPipeline::FaultMode::throw_std
                                          : FaultPipeline::FaultMode::throw_int);
          tela_inputs in{};
          in.width = 8;
          in.height = 8;
          tela_outputs out{};
          (void)tela_render(eng, &in, &out);
        } else if (tid == 1) {
          (void)tela_set(eng, (it % 2 == 0) ? ok_opt : bad_opt, 1);
        } else if (tid == 2) {
          (void)tela_free_vram(eng);
          tela_cancel(eng);
        } else if (tid == 3) {
          tela_set_progress(eng, (it % 2 == 0) ? +noop_cb : nullptr, nullptr);
          const float* lat = nullptr;
          std::size_t nf = 0;
          int shp[4] = {};
          int nd = 0;
          if (tela_get_audio_latent(eng, &lat, &nf, shp, &nd) != 0) record_fail("get_audio_latent failed");
        } else {
          tela_output_spec sp{};
          if (tela_get_output_spec(eng, &sp) != 0) record_fail("get_output_spec failed");
          const std::uint8_t* rgb = nullptr;
          int fc = 0, w = 0, h = 0;
          float fps = 0.0f;
          if (tela_get_preview_frames(eng, &rgb, &fc, &w, &h, &fps) != 0) record_fail("get_preview_frames failed");
          int pi = 0, pc = 0;
          double bs = 0.0, be = 0.0;
          if (tela_get_progress_pass(eng, &pi, &pc, &bs, &be) != 0) record_fail("get_progress_pass failed");
          (void)tela_preview_mode(eng);
          const char* e = tela_error(eng);
          if (!e) record_fail("tela_error returned null");
        }
      }
    });
  }
  for (std::thread& t : threads) t.join();
  tela_close(eng);
  require(failures.load() == 0, "c_abi_unhappy 8T race failed: " + first_err);
  return k_threads * k_iters;
}

}  // namespace

namespace tela::engine::detail {

std::span<const Family> builtin_families() { return {}; }

bool try_quantize_encoder(const Options&, const std::filesystem::path&, cudaStream_t, tela_progress_fn, void*) {
  return false;
}

}  // namespace tela::engine::detail

int main() {
  return check::run("c_abi_unhappy", [] {
    const int c_null = test_null_and_invalid_matrix();
    const int c_throw = test_throwing_pipeline_boundary();
    const int c_race = test_eight_thread_abi_race_tsan();
    const int total = c_null + c_throw + c_race;
    std::printf("PASS c_abi_unhappy: %d cells (null_invalid=%d throwing=%d race_8t=%d)\n",
                total, c_null, c_throw, c_race);
  });
}
