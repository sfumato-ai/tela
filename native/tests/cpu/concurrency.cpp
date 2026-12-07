#include "check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "engine/pipeline.h"
#include "h3/engine.h"
#include "models/common/graph.h"
#include "preview.h"
#include "serve.h"

#include <atomic>
#include <barrier>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace h3::cli {
std::string usage_text() { return {}; }
}

namespace {

using namespace h3;
using check::require;
namespace fs = std::filesystem;

struct TempDir {
  fs::path dir;
  explicit TempDir(const std::string& tag)
      : dir(fs::temp_directory_path() /
            (tag + "_" + std::to_string(os::process_id()) + "_" + std::to_string(cli::random_seed()))) {
    fs::create_directories(dir);
  }
  ~TempDir() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void write_bytes_file(const fs::path& path, const std::vector<std::byte>& data) {
  std::FILE* fp = os::open_file_write(path);
  require(fp != nullptr, "open_file_write failed: " + path.string());
  const std::size_t wrote = data.empty() ? 0 : std::fwrite(data.data(), 1, data.size(), fp);
  const bool closed = std::fclose(fp) == 0;
  require(wrote == data.size() && closed, "write_bytes_file failed: " + path.string());
}

void write_stub_h3_safetensors(const fs::path& path) {
  std::vector<std::uint16_t> w(4, 0x3f80);
  const TensorView tv{Dtype::bf16, {1, 4}, reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  const std::vector<std::pair<std::string, TensorView>> tensors = {
      {"blocks.0.attn.qkv_proj.weight", tv},
      {"audio_patch_proj.weight", tv},
  };
  write_safetensors(path, tensors);
}

template <class Fn>
void run_parallel(int count, Fn&& fn) {
  std::barrier gate(count);
  std::mutex err_mu;
  std::exception_ptr first_err;
  std::vector<std::thread> threads;
  threads.reserve(static_cast<std::size_t>(count));
  for (int t = 0; t < count; ++t) {
    threads.emplace_back([&, t] {
      gate.arrive_and_wait();
      try {
        fn(t);
      } catch (...) {
        std::lock_guard<std::mutex> lk(err_mu);
        if (!first_err) first_err = std::current_exception();
      }
    });
  }
  for (auto& th : threads) th.join();
  if (first_err) std::rethrow_exception(first_err);
}

std::string build_http_req(std::string_view method, std::string_view path, std::string_view body = {},
                           std::string_view content_type = "application/json") {
  std::string req;
  req.reserve(256 + body.size());
  req += method;
  req += " ";
  req += path;
  req += " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n";
  if (!body.empty() || method == "POST") {
    req += "Content-Type: ";
    req += content_type;
    req += "\r\nContent-Length: ";
    req += std::to_string(body.size());
    req += "\r\n";
  }
  req += "\r\n";
  req += body;
  return req;
}

void test_perf_and_log_stress() {
  constexpr int k_threads = 16;
  constexpr int k_iters = 64;

  perf::state().reset();
  std::barrier start_gate(k_threads);
  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      start_gate.arrive_and_wait();
      for (int i = 0; i < k_iters; ++i) {
        auto& st = perf::state();
        st.qkv_chunk.hit((i & 1) == 0, "rows<=32k", false);
        st.quant_norm.hit(true);
        st.attn_gate.hit((t & 1) == 0, "gate_off", (i & 3) == 0);
        st.swiglu_quant.hit(false, "fallback", true);
        st.mlp_gate.hit(true);
        st.cuda_graph.record_capture();
        st.cuda_graph.record_replay();
        if ((i & 7) == 0) st.cuda_graph.record_off("partial_reason", false);
        st.record_heap_park("vram_cap");
        st.text_evictions.fetch_add(1, std::memory_order_relaxed);
        st.overlap_encode.store((t & 1) == 0, std::memory_order_release);
        st.gpu_limit.store(50 + (t % 50), std::memory_order_release);
        st.set_ref_cache({.active = true, .steps = "1..4", .ref_pct = 25 + (t % 50)});
        const std::string dyn_tag = "tag_" + std::to_string(t % 4);
        st.note(dyn_tag.c_str(), "tsan_stress");
        (void)st.cuda_graph_summary();
        (void)st.ref_cache_summary();
      }
    });
  }
  for (auto& th : threads) th.join();

  const auto& st = perf::state();
  require(st.heap_parks.load() == k_threads * k_iters, "perf heap_parks exact total");
  require(st.text_evictions.load() == k_threads * k_iters, "perf text_evictions exact total");
  require(st.cuda_graph.captures.load() == k_threads * k_iters, "perf cuda_graph captures exact total");
  require(st.cuda_graph.replays.load() == k_threads * k_iters, "perf cuda_graph replays exact total");
  require(st.heap_park_reason.load() != nullptr && std::string_view(st.heap_park_reason.load()) == "vram_cap",
          "perf heap_park_reason preserved");
  {
    std::lock_guard<std::mutex> lk(st.notes_mu);
    std::size_t sum = 0;
    for (int g = 0; g < 4; ++g) {
      const auto it = st.notes.find("tag_" + std::to_string(g));
      require(it != st.notes.end() && it->second.first == std::size_t(4 * k_iters), "perf notes bucket count");
      sum += it->second.first;
    }
    require(sum == std::size_t(k_threads * k_iters), "perf notes total count");
  }

  std::barrier mixed_gate(k_threads);
  threads.clear();
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      mixed_gate.arrive_and_wait();
      for (int i = 0; i < 32; ++i) {
        if (t == 0 && (i & 3) == 0) {
          perf::state().reset();
        } else if (t == 1 && (i & 3) == 0) {
          (void)perf::state().cuda_graph_summary();
          (void)perf::state().ref_cache_summary();
        } else {
          perf::state().qkv_chunk.hit((i & 1) == 0, "mixed", true);
          perf::state().record_heap_park("mixed_park");
          perf::state().set_ref_cache({.active = (i & 1) == 0, .steps = "0..2", .ref_pct = 40});
          perf::state().note("mixed_note", "reason");
          if ((i & 7) == 0) log("tsan_log", "t=" + std::to_string(t) + " i=" + std::to_string(i));
        }
      }
    });
  }
  for (auto& th : threads) th.join();
  perf::state().reset();
}

void test_c_api_tls_and_registry_stress() {
  constexpr int k_threads = 16;
  constexpr int k_iters = 64;
  TempDir tmp("tela_tsan_reg");
  const fs::path ckpt = tmp.dir / "stub_h3.safetensors";
  const fs::path bad = tmp.dir / "missing.safetensors";
  write_stub_h3_safetensors(ckpt);

  std::barrier gate(k_threads);
  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      gate.arrive_and_wait();
      for (int i = 0; i < k_iters; ++i) {
        switch ((t + i) % 4) {
          case 0: {
            const int rc = h3_set(nullptr, nullptr, 0);
            require(rc == 1, "h3_set(nullptr) must fail");
            require(std::string_view(h3_error(nullptr)).find("h3_set") != std::string_view::npos,
                    "TLS open_error isolated for h3_set");
            break;
          }
          case 1: {
            const int rc = h3_render(nullptr, nullptr, nullptr);
            require(rc == 1, "h3_render(nullptr) must fail");
            require(std::string_view(h3_error(nullptr)).find("h3_render") != std::string_view::npos,
                    "TLS open_error isolated for h3_render");
            break;
          }
          case 2: {
            const int rc = h3_free_vram(nullptr);
            require(rc == 1, "h3_free_vram(nullptr) must fail");
            require(std::string_view(h3_error(nullptr)).find("h3_free_vram") != std::string_view::npos,
                    "TLS open_error isolated for h3_free_vram");
            break;
          }
          default: {
            const int rc = h3_get_output_spec(nullptr, nullptr);
            require(rc == 1, "h3_get_output_spec(nullptr) must fail");
            require(std::string_view(h3_error(nullptr)).find("h3_get_output_spec") != std::string_view::npos,
                    "TLS open_error isolated for h3_get_output_spec");
            break;
          }
        }
        const auto fams = engine::families();
        require(!fams.empty(), "builtin families non-empty");
        const auto probed = cli::probe_cached(ckpt);
        require(probed.has_value() && probed->family != nullptr, "probe_cached matched stub H3 checkpoint");
        require(!cli::probe_cached(bad).has_value(), "probe_cached returns nullopt for missing file");
      }
    });
  }
  for (auto& th : threads) th.join();
}

void test_pin_budget_and_ring_window_stress() {
  constexpr int k_threads = 16;
  constexpr int k_iters = 256;
  constexpr std::size_t k_mib = std::size_t(1) << 20;
  constexpr std::size_t k_limit = 64 * k_mib;
  constexpr os::HostMemInfo k_roomy{std::size_t(64) << 30, std::size_t(32) << 30, std::size_t(32) << 30, 0};

  std::atomic<std::size_t> total_pinned{0};
  std::atomic<std::size_t> peak_observed{0};
  std::atomic<std::size_t> ok_count{0};
  std::atomic<std::size_t> rejected_count{0};

  std::barrier gate(k_threads);
  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      gate.arrive_and_wait();
      for (int i = 0; i < k_iters; ++i) {
        const std::size_t span = (std::size_t(((t + i) % 4) + 1) * 4) * k_mib;
        const PinBudget b{
            .span_bytes = span,
            .headroom_bytes = 256 * k_mib,
            .pinned_bytes = 0,
            .pin_limit_bytes = k_limit,
            .mem = k_roomy,
            .residency = {span, span},
            .is_reserved = true,
        };
        const PinPlan plan = reserve_pin_budget(total_pinned, b);
        if (plan == PinPlan::ok || plan == PinPlan::trim_ws) {
          const std::size_t cur = total_pinned.load(std::memory_order_acquire);
          require(cur <= k_limit, "reserve_pin_budget exceeded pin_limit_bytes");
          std::size_t prev = peak_observed.load(std::memory_order_relaxed);
          while (cur > prev && !peak_observed.compare_exchange_weak(prev, cur, std::memory_order_relaxed)) {}
          ok_count.fetch_add(1, std::memory_order_relaxed);
          std::this_thread::yield();
          release_pin_budget(total_pinned, span);
        } else {
          require(plan == PinPlan::pin_limit, "expected pin_limit rejection");
          rejected_count.fetch_add(1, std::memory_order_relaxed);
        }

        if ((i & 31) == 0) {
          (void)os::host_mem_info();
          (void)os::host_pin_limit_bytes();
          (void)os::host_pin_headroom_bytes();
          auto buf = Pinned::reserved(2 * k_mib);
          buf->commit(0, k_mib);
          std::memset(buf->data(), static_cast<int>(t & 0xFF), k_mib);
          (void)os::host_range_residency(buf->data(), k_mib);
          buf->decommit(0, k_mib);
        }

        RingWindow rw{12, 3, 0, 0};
        for (int p = 0; p < 12; ++p) {
          while (rw.can_issue()) rw.next_issue();
          rw.check_acquire_range(p);
          rw.check_acquired(p);
          require(rw.slot_of(p) == p % 3, "RingWindow slot wrap");
          if (p + 3 < 12) {
            bool threw = false;
            try { rw.check_acquired(p + 3); } catch (const std::logic_error&) { threw = true; }
            require(threw, "RingWindow blocks acquire before prior slot release");
          }
          if (p + 1 < 12) {
            bool threw = false;
            try { rw.check_release(p + 1); } catch (const std::logic_error&) { threw = true; }
            require(threw, "RingWindow rejects out-of-order release");
          }
          rw.check_release(p);
        }
        require(rw.issued == 12 && rw.released == 12, "RingWindow drained all pieces");
      }
    });
  }
  for (auto& th : threads) th.join();

  require(total_pinned.load() == 0, "reserve_pin_budget leaked bytes: non-zero after full release");
  require(ok_count.load() > 0, "reserve_pin_budget had zero successes");
  require(peak_observed.load() <= k_limit, "peak pinned exceeded limit");
  (void)rejected_count;
}

void test_async_prefaulter_and_mapped_file_stress() {
  constexpr int k_threads = 12;
  constexpr std::size_t k_bytes = std::size_t(6) << 20;
  TempDir tmp("tela_tsan_mmap");
  const fs::path file_path = tmp.dir / "weights.bin";
  std::vector<std::byte> golden(k_bytes);
  for (std::size_t i = 0; i < k_bytes; ++i)
    golden[i] = static_cast<std::byte>((i * 131u + 17u) & 0xFFu);
  write_bytes_file(file_path, golden);

  const os::MappedFile mf(file_path);
  std::barrier gate(k_threads);
  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      gate.arrive_and_wait();
      const std::size_t slice = std::size_t(256) << 10;
      const std::size_t off = (static_cast<std::size_t>(t) * slice) % (k_bytes - slice);
      std::vector<std::byte> out(slice);
      for (int iter = 0; iter < 8; ++iter) {
        if ((iter & 1) == 0) {
          mf.read_cached(off, out.data(), slice);
        } else {
          mf.read_direct(off, out.data(), slice);
        }
        require(std::memcmp(out.data(), golden.data() + off, slice) == 0, "MappedFile concurrent read mismatch");
        (void)mf.is_cached(off, slice);
        (void)mf.prefers_cached_read_cold();
        if (t == 0 && iter == 3) mf.advise_dontneed(off, slice);
      }

      os::AsyncPrefaulter pf;
      pf.start({{mf.data(), k_bytes}});
      if ((t & 1) == 0) {
        (void)pf.active();
        (void)pf.prefaulted_bytes();
        pf.stop();
        require(!pf.active(), "AsyncPrefaulter inactive after stop");
      } else {
        while (!pf.finished()) std::this_thread::yield();
        require(pf.prefaulted_bytes() >= k_bytes, "AsyncPrefaulter prefaulted full range");
        pf.stop();
      }
    });
  }
  for (auto& th : threads) th.join();
}

void test_pinned_uploader_stress() {
  constexpr int k_threads = 12;
  constexpr std::size_t k_file_bytes = std::size_t(8) << 20;
  TempDir tmp("tela_tsan_up");
  const fs::path file_path = tmp.dir / "blob.bin";
  std::vector<std::byte> golden(k_file_bytes);
  for (std::size_t i = 0; i < k_file_bytes; ++i)
    golden[i] = static_cast<std::byte>((i * 251u + 7u) & 0xFFu);
  write_bytes_file(file_path, golden);

  const os::MappedFile mf(file_path);
  PinnedUploader uploader("tsan_uploader", std::size_t(4) << 20, 4);

  std::barrier gate(k_threads);
  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      gate.arrive_and_wait();
      if (t % 3 == 0) {
        const std::size_t big = PinnedUploader::k_parallel_min_bytes + 4096;
        std::vector<std::byte> dst(big);
        uploader.read_host(dst.data(), ByteSource{golden.data(), big, nullptr, 0});
        require(std::memcmp(dst.data(), golden.data(), big) == 0, "PinnedUploader parallel warm copy parity");
      } else if (t % 3 == 1) {
        const std::size_t off0 = std::size_t(t) * 4096;
        const std::size_t len0 = 65536;
        const std::size_t off1 = off0 + len0 + 1024;
        const std::size_t len1 = 131072;
        std::vector<std::byte> d0(len0), d1(len1);
        const HostCopy batch[2] = {
            {d0.data(), ByteSource{mf.data() + off0, len0, &mf, off0}},
            {d1.data(), ByteSource{mf.data() + off1, len1, &mf, off1}},
        };
        uploader.read_host_batch(batch);
        require(std::memcmp(d0.data(), golden.data() + off0, len0) == 0, "PinnedUploader batch[0] parity");
        require(std::memcmp(d1.data(), golden.data() + off1, len1) == 0, "PinnedUploader batch[1] parity");
      } else {
        uploader.drain();
        uploader.release_staging();
        std::vector<std::byte> small(4096);
        bool threw = false;
        try {
          uploader.read_host(small.data(), ByteSource{mf.data(), 4096, &mf, k_file_bytes + 4096});
        } catch (const std::exception&) {
          threw = true;
        }
        require(threw, "PinnedUploader propagates out-of-range error cleanly");
        uploader.read_host(small.data(), ByteSource{mf.data(), 4096, &mf, 0});
        require(std::memcmp(small.data(), golden.data(), 4096) == 0, "PinnedUploader recovers after worker error");
      }
    });
  }
  for (auto& th : threads) th.join();
}

void test_graph_cache_stress() {
  constexpr int k_threads = 12;
  std::barrier gate(k_threads);
  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      gate.arrive_and_wait();
      model::GraphCache<int, int, 4, int, 6> cache;
      for (int i = 0; i < 64; ++i) {
        const int key = (t * 7 + i) % 8;
        if (auto* hit = cache.find(key)) {
          require(hit->payload == key * 10, "GraphCache payload intact");
        } else {
          cache.insert(key, nullptr, key * 10);
        }
        require(cache.entries.size() <= 4, "GraphCache LRU cap respected");
        cache.mark_warmed(i % 10);
        require(cache.warmed_shapes.size() <= 6, "GraphCache warm shape cap respected");
        if ((i & 15) == 15) cache.evict_if([](const auto& e) { return (e.key & 1) == 0; });
      }
      cache.clear();
      require(cache.entries.empty() && cache.warmed_shapes.empty(), "GraphCache clear empties state");
    });
  }
  for (auto& th : threads) th.join();
}

void test_preview_hud_worker_stress() {
  constexpr int k_readers = 8;
  cli::PreviewHud hud("tsan_preview.mp4");
  std::atomic<bool> done{false};
  std::barrier gate(k_readers + 1);

  std::vector<std::thread> readers;
  readers.reserve(k_readers);
  for (int r = 0; r < k_readers; ++r) {
    readers.emplace_back([&, r] {
      gate.arrive_and_wait();
      while (!done.load(std::memory_order_acquire)) {
        const cli::HudSnapshot snap = hud.snapshot();
        (void)snap.step;
        (void)hud.has_decoded_preview();
        if ((r & 1) == 0) hud.set_output_name("out_" + std::to_string(r) + ".mp4");
        std::this_thread::yield();
      }
    });
  }

  constexpr int H = 4, W = 4, T = 2;
  std::vector<float> z24(std::size_t(24) * T * H * W, 0.25f);
  std::vector<std::uint8_t> rgb(std::size_t(32) * 32 * 3, 128);

  gate.arrive_and_wait();
  for (int round = 0; round < 6; ++round) {
    h3_progress_event cal{};
    cal.stage = H3_STAGE_CALIBRATE;
    cal.block = round;
    cal.blocks = 6;
    cal.label = "cal";
    cli::PreviewHud::callback(&hud, &cal);

    h3_progress_event enc{};
    enc.stage = H3_STAGE_ENCODE_START;
    enc.width = 64;
    enc.height = 64;
    enc.video_w = W;
    enc.video_h = H;
    enc.steps = 4;
    enc.blocks = 8;
    cli::PreviewHud::callback(&hud, &enc);

    h3_progress_event smp{};
    smp.stage = H3_STAGE_SAMPLE_START;
    smp.width = 64;
    smp.height = 64;
    smp.video_w = W;
    smp.video_h = H;
    smp.steps = 4;
    smp.blocks = 8;
    cli::PreviewHud::callback(&hud, &smp);

    for (int step = 0; step < 4; ++step) {
      h3_progress_event x0{};
      x0.stage = H3_STAGE_STEP_X0;
      x0.step = step;
      x0.steps = 4;
      x0.video_t = T;
      x0.video_h = H;
      x0.video_w = W;
      x0.denoised = z24.data();
      x0.is_device = 0;
      x0.latent_channels = 24;
      x0.stage_ms = 50.0;
      x0.dit_ms = 200.0;
      x0.step_tflops = 120.0;
      cli::PreviewHud::callback(&hud, &x0);
    }

    h3_progress_event dec{};
    dec.stage = H3_STAGE_DECODE_DONE;
    dec.decoded_rgb = rgb.data();
    dec.decoded_w = 32;
    dec.decoded_h = 32;
    dec.decode_ms = 12.0;
    cli::PreviewHud::callback(&hud, &dec);
  }

  done.store(true, std::memory_order_release);
  for (auto& th : readers) th.join();
  hud.finish();
  require(hud.has_decoded_preview(), "PreviewHud retained decoded preview");
}

void test_http_serve_tcp_stress() {
  TempDir tmp("tela_tsan_srv");
  const fs::path diff_dir = tmp.dir / "diffusion_models";
  fs::create_directories(diff_dir);
  write_stub_h3_safetensors(diff_dir / "default_h3.safetensors");

  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool hold_video = false;
  bool video_started = false;

  std::atomic<int> render_calls{0};
  std::atomic<int> free_calls{0};

  cli::RenderBackend backend;
  backend.gpu_name = "TSan-CPU";
  backend.default_model = "default_h3.safetensors";
  backend.models_dir = tmp.dir;
  backend.model_roots = {{tmp.dir, "test"}};
  backend.work_dir = tmp.dir / "work";
  backend.vram_mb = [] { return std::pair<std::uint64_t, std::uint64_t>{8192, 16384}; };
  backend.free_vram = [&] {
    free_calls.fetch_add(1, std::memory_order_relaxed);
    return std::pair<std::uint64_t, std::uint64_t>{12288, 16384};
  };
  backend.warn_sink = [](std::string_view) {};
  backend.render = [&](const cli::RenderJob& job, const cli::ProgressFn& on_progress) -> cli::RenderResult {
    const int id = render_calls.fetch_add(1, std::memory_order_relaxed);
    if (job.frames > 1) {
      if (on_progress) on_progress(25);
      if (job.prompt == "hold me") {
        std::unique_lock<std::mutex> lk(gate_mu);
        video_started = true;
        gate_cv.notify_all();
        gate_cv.wait(lk, [&] { return !hold_video; });
      }
      if (on_progress) on_progress(80);
    }
    const std::string payload = "TELA_TSAN_MEDIA_" + std::to_string(id);
    std::vector<std::byte> bytes(payload.size());
    std::memcpy(bytes.data(), payload.data(), payload.size());
    write_bytes_file(job.out, bytes);
    return cli::RenderResult{
        job.out, 2.0, 1.0, 0.2, 0.1, 0.0, 0.5, 0.2, 0.1, false,
        job.frames > 0 ? job.frames : 1, job.width > 0 ? job.width : 64, job.height > 0 ? job.height : 64, 0, 0,
    };
  };

  cli::ApiRouter router(std::move(backend));
  cli::HttpServer server(router, "127.0.0.1", 0, 32);
  const int port = server.port();
  require(port > 0, "HttpServer bound ephemeral port");

  std::thread server_thread([&] { server.run(); });
  struct ServerGuard {
    cli::HttpServer& srv;
    std::thread& th;
    std::mutex& mu;
    std::condition_variable& cv;
    bool& hold;
    ~ServerGuard() noexcept {
      {
        std::lock_guard<std::mutex> lk(mu);
        hold = false;
      }
      cv.notify_all();
      srv.stop();
      if (th.joinable()) th.join();
    }
  } server_guard{server, server_thread, gate_mu, gate_cv, hold_video};

  constexpr int k_clients = 16;
  run_parallel(k_clients, [&](int c) {
      for (int i = 0; i < 6; ++i) {
        switch ((c + i) % 7) {
          case 0: {
            const auto r = cli::http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/health"));
            require(r.status == 200 && r.body.find("\"ok\":true") != std::string::npos, "GET /health 200");
            break;
          }
          case 1: {
            const auto r = cli::http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/v1/models"));
            require(r.status == 200 && r.body.find("default_h3.safetensors") != std::string::npos, "GET /v1/models 200");
            break;
          }
          case 2: {
            const auto r = cli::http_raw_exchange("127.0.0.1", port, build_http_req("POST", "/free"));
            require(r.status == 200 && r.body.find("\"ok\":true") != std::string::npos, "POST /free 200");
            break;
          }
          case 3: {
            const std::string body = R"({"prompt":"tsan image","response_format":"url","width":64,"height":64})";
            const auto r = cli::http_raw_exchange("127.0.0.1", port, build_http_req("POST", "/v1/images/generations", body));
            require(r.status == 200, "POST /v1/images/generations 200");
            const auto j = nlohmann::json::parse(r.body);
            const std::string url = j["data"][0]["url"].get<std::string>();
            const std::size_t slash = url.find("/v1/images/");
            require(slash != std::string::npos, "image url path present");
            const auto img = cli::http_raw_exchange("127.0.0.1", port, build_http_req("GET", url.substr(slash)));
            require(img.status == 200 && img.body.find("TELA_TSAN_MEDIA_") == 0, "GET image content 200");
            break;
          }
          case 4: {
            const std::string body = R"({"prompt":"tsan video","frames":4,"width":64,"height":64})";
            const auto r = cli::http_raw_exchange("127.0.0.1", port, build_http_req("POST", "/v1/videos", body));
            require(r.status == 202 || r.status == 503, "POST /v1/videos 202 or 503");
            if (r.status == 202) {
              const std::string vid = nlohmann::json::parse(r.body)["id"].get<std::string>();
              const auto ls = cli::http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/v1/videos"));
              require(ls.status == 200, "GET /v1/videos 200");
              const auto g = cli::http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/v1/videos/" + vid));
              require(g.status == 200 || g.status == 404, "GET /v1/videos/:id 200/404");
            }
            break;
          }
          case 5: {
            const auto r = cli::http_raw_exchange("127.0.0.1", port, "POST /v1/videos HTTP/1.1\r\nContent-Length: 999\r\n\r\n{", true);
            (void)r;
            break;
          }
          default: {
            const auto r = cli::http_raw_exchange("127.0.0.1", port, build_http_req("GET", "/does/not/exist"));
            require(r.status == 404, "missing route 404");
            break;
          }
        }
      }
    });
  require(free_calls.load() > 0 && render_calls.load() > 0, "TCP stress executed real backend handlers");

  {
    std::lock_guard<std::mutex> lk(gate_mu);
    hold_video = true;
    video_started = false;
  }
  const std::string vbody = R"({"prompt":"hold me","frames":4,"width":64,"height":64})";
  const auto first = cli::http_raw_exchange("127.0.0.1", port, build_http_req("POST", "/v1/videos", vbody));
  require(first.status == 202, "first gated video accepted");
  const std::string running_id = nlohmann::json::parse(first.body)["id"].get<std::string>();
  {
    std::unique_lock<std::mutex> lk(gate_mu);
    gate_cv.wait(lk, [&] { return video_started; });
  }

  const auto del_busy = cli::http_raw_exchange("127.0.0.1", port, build_http_req("DELETE", "/v1/videos/" + running_id));
  require(del_busy.status == 409, "DELETE in_progress video returns 409");

  int saw_503 = 0;
  for (std::size_t i = 0; i < cli::k_max_video_jobs + 4; ++i) {
    const auto q = cli::http_raw_exchange("127.0.0.1", port, build_http_req("POST", "/v1/videos", vbody));
    if (q.status == 503) ++saw_503;
  }
  require(saw_503 >= 4, "video queue saturation returns 503");

  {
    cli::HttpServer tight_srv(router, "127.0.0.1", 0, 2);
    std::thread tight_th([&] { tight_srv.run(); });
    struct TightGuard {
      cli::HttpServer& srv;
      std::thread& th;
      ~TightGuard() noexcept {
        srv.stop();
        if (th.joinable()) th.join();
      }
    } tg{tight_srv, tight_th};
    cli::RawTcpConn c1("127.0.0.1", tight_srv.port());
    cli::RawTcpConn c2("127.0.0.1", tight_srv.port());
    require(c1.write_all("GET /health HTTP/1.1\r\n") && c2.write_all("GET /health HTTP/1.1\r\n"),
            "opened 2 stalled workers");
    bool got_busy = false;
    for (int attempt = 0; attempt < 32 && !got_busy; ++attempt) {
      const auto r = cli::http_raw_exchange("127.0.0.1", tight_srv.port(), build_http_req("GET", "/health"));
      if (r.status == 503 && r.body.find("server busy") != std::string::npos) got_busy = true;
      else std::this_thread::yield();
    }
    require(got_busy, "worker pool saturation returns 503 server busy");
    c1.close();
    c2.close();
  }

  cli::RawTcpConn stalled("127.0.0.1", port);
  require(stalled.write_all("GET /health HTTP/1.1\r\n"), "opened stalled client");

  {
    std::lock_guard<std::mutex> lk(gate_mu);
    hold_video = false;
  }
  gate_cv.notify_all();

  server.stop();
  std::thread s1([&] { router.shutdown(); });
  std::thread s2([&] { router.shutdown(); });
  server_thread.join();
  stalled.close();
  s1.join();
  s2.join();

  cli::HttpRequest post_stop;
  post_stop.method = "POST";
  post_stop.path = "/v1/videos";
  post_stop.content_type = "application/json";
  post_stop.body = vbody;
  post_stop.content_length = vbody.size();
  post_stop.has_content_length = true;
  const cli::HttpResponse after = router.dispatch(post_stop);
  require(after.status == 503, "POST /v1/videos after shutdown returns 503");
}

}

int main() {
  return check::run("concurrency", [] {
    test_perf_and_log_stress();
    test_c_api_tls_and_registry_stress();
    test_pin_budget_and_ring_window_stress();
    test_async_prefaulter_and_mapped_file_stress();
    test_pinned_uploader_stress();
    test_graph_cache_stress();
    test_preview_hud_worker_stress();
    test_http_serve_tcp_stress();
  });
}
