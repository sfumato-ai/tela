#include "common/test_support.h"
#include "core/os.h"
#include "core/perf.h"
#include "engine/media.h"
#include "engine/nvenc.h"
#include "engine/nvenc/internal.h"

#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;

namespace {

struct MockDriverState {
  static constexpr std::size_t k_max_sessions = 8;

  std::mutex mu;
  std::atomic<int> active_sessions{0};
  std::atomic<int> active_bitstreams{0};
  std::atomic<int> active_registered{0};
  std::atomic<int> active_mapped{0};
  std::atomic<int> active_locked{0};
  std::atomic<int> active_ctxs{0};
  std::atomic<int> peak_sessions{0};

  int max_width = 4096;
  int max_height = 4096;
  int min_width = 0;
  int min_height = 0;
  int support_lossless = 1;
  bool enforce_session_cap = false;
  nvenc::abi::Status open_status = nvenc::abi::k_success;
  nvenc::abi::Status init_status = nvenc::abi::k_success;

  std::array<std::uint8_t, 32> fake_annexb = {
      0x00, 0x00, 0x00, 0x01, 0x67, 0x64, 0x00, 0x1f, 0x00, 0x00, 0x00, 0x01, 0x68, 0xee, 0x3c, 0x80,
      0x00, 0x00, 0x00, 0x01, 0x65, 0x88, 0x84, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08,
  };
};

MockDriverState*& active_mock() noexcept {
  static MockDriverState* ptr = nullptr;
  return ptr;
}

int mock_cu_device_get(int* dev, int ordinal) {
  if (!dev) return 1;
  *dev = ordinal;
  return 0;
}

int mock_cu_ctx_retain(void** pctx, int) {
  auto* st = active_mock();
  if (!st || !pctx) return 1;
  st->active_ctxs.fetch_add(1, std::memory_order_acq_rel);
  *pctx = reinterpret_cast<void*>(static_cast<std::uintptr_t>(0xC0DEu));
  return 0;
}

int mock_cu_ctx_release(int) {
  auto* st = active_mock();
  if (!st) return 1;
  st->active_ctxs.fetch_sub(1, std::memory_order_acq_rel);
  return 0;
}

nvenc::abi::Status TELA_NVENC_API mock_open_session_ex(nvenc::abi::OpenEncodeSessionExParams* params, void** encoder) {
  auto* st = active_mock();
  if (!st || !params || !encoder) return nvenc::abi::k_err_invalid_ptr;
  if (st->open_status != nvenc::abi::k_success) return st->open_status;
  if (st->enforce_session_cap) {
    int cur = st->active_sessions.load(std::memory_order_acquire);
    while (true) {
      if (cur >= static_cast<int>(MockDriverState::k_max_sessions)) {
        return nvenc::abi::k_err_out_of_memory;
      }
      if (st->active_sessions.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel,
                                                    std::memory_order_acquire)) {
        break;
      }
    }
  } else {
    st->active_sessions.fetch_add(1, std::memory_order_acq_rel);
  }
  const int now = st->active_sessions.load(std::memory_order_acquire);
  int prev_peak = st->peak_sessions.load(std::memory_order_acquire);
  while (now > prev_peak && !st->peak_sessions.compare_exchange_weak(prev_peak, now, std::memory_order_acq_rel)) {
  }
  *encoder = new int(1);
  return nvenc::abi::k_success;
}

nvenc::abi::Status TELA_NVENC_API mock_get_caps(void*, nvenc::abi::Guid, nvenc::abi::CapsParam* param, int* val) {
  auto* st = active_mock();
  if (!st || !param || !val) return nvenc::abi::k_err_invalid_ptr;
  switch (param->caps_to_query) {
    case nvenc::abi::k_caps_width_max: *val = st->max_width; return nvenc::abi::k_success;
    case nvenc::abi::k_caps_height_max: *val = st->max_height; return nvenc::abi::k_success;
    case nvenc::abi::k_caps_width_min: *val = st->min_width; return nvenc::abi::k_success;
    case nvenc::abi::k_caps_height_min: *val = st->min_height; return nvenc::abi::k_success;
    case nvenc::abi::k_caps_support_lossless_encode: *val = st->support_lossless; return nvenc::abi::k_success;
    default: *val = 0; return nvenc::abi::k_success;
  }
}

nvenc::abi::Status TELA_NVENC_API mock_get_preset_cfg_ex(void*, nvenc::abi::Guid, nvenc::abi::Guid, std::uint32_t,
                                                         nvenc::abi::PresetConfig* cfg) {
  if (!cfg) return nvenc::abi::k_err_invalid_ptr;
  cfg->preset_cfg.version = nvenc::abi::k_config_ver;
  return nvenc::abi::k_success;
}

nvenc::abi::Status TELA_NVENC_API mock_init_encoder(void*, nvenc::abi::InitializeParams*) {
  auto* st = active_mock();
  return st ? st->init_status : nvenc::abi::k_err_generic;
}

nvenc::abi::Status TELA_NVENC_API mock_create_bs(void*, nvenc::abi::CreateBitstreamBuffer* params) {
  auto* st = active_mock();
  if (!st || !params) return nvenc::abi::k_err_invalid_ptr;
  st->active_bitstreams.fetch_add(1, std::memory_order_acq_rel);
  params->bitstream_buffer = new int(2);
  return nvenc::abi::k_success;
}

nvenc::abi::Status TELA_NVENC_API mock_destroy_bs(void*, void* bs) {
  auto* st = active_mock();
  if (!st || !bs) return nvenc::abi::k_err_invalid_ptr;
  st->active_bitstreams.fetch_sub(1, std::memory_order_acq_rel);
  delete static_cast<int*>(bs);
  return nvenc::abi::k_success;
}

nvenc::abi::Status TELA_NVENC_API mock_register_res(void*, nvenc::abi::RegisterResource* params) {
  auto* st = active_mock();
  if (!st || !params) return nvenc::abi::k_err_invalid_ptr;
  st->active_registered.fetch_add(1, std::memory_order_acq_rel);
  params->registered_resource = new int(3);
  return nvenc::abi::k_success;
}

nvenc::abi::Status TELA_NVENC_API mock_unregister_res(void*, void* reg) {
  auto* st = active_mock();
  if (!st || !reg) return nvenc::abi::k_err_invalid_ptr;
  st->active_registered.fetch_sub(1, std::memory_order_acq_rel);
  delete static_cast<int*>(reg);
  return nvenc::abi::k_success;
}

nvenc::abi::Status TELA_NVENC_API mock_map_res(void*, nvenc::abi::MapInputResource* params) {
  auto* st = active_mock();
  if (!st || !params) return nvenc::abi::k_err_invalid_ptr;
  st->active_mapped.fetch_add(1, std::memory_order_acq_rel);
  params->mapped_resource = params->registered_resource;
  params->mapped_buffer_fmt = nvenc::abi::k_buffer_format_nv12;
  return nvenc::abi::k_success;
}

nvenc::abi::Status TELA_NVENC_API mock_unmap_res(void*, void*) {
  auto* st = active_mock();
  if (!st) return nvenc::abi::k_err_invalid_ptr;
  st->active_mapped.fetch_sub(1, std::memory_order_acq_rel);
  return nvenc::abi::k_success;
}

nvenc::abi::Status TELA_NVENC_API mock_encode_pic(void*, nvenc::abi::PicParams*) { return nvenc::abi::k_success; }

nvenc::abi::Status TELA_NVENC_API mock_lock_bs(void*, nvenc::abi::LockBitstream* lock) {
  auto* st = active_mock();
  if (!st || !lock) return nvenc::abi::k_err_invalid_ptr;
  st->active_locked.fetch_add(1, std::memory_order_acq_rel);
  lock->bitstream_buffer_ptr = st->fake_annexb.data();
  lock->bitstream_size_in_bytes = static_cast<std::uint32_t>(st->fake_annexb.size());
  lock->output_time_stamp = 0;
  lock->picture_type = nvenc::abi::k_pic_type_idr;
  return nvenc::abi::k_success;
}

nvenc::abi::Status TELA_NVENC_API mock_unlock_bs(void*, void*) {
  auto* st = active_mock();
  if (!st) return nvenc::abi::k_err_invalid_ptr;
  st->active_locked.fetch_sub(1, std::memory_order_acq_rel);
  return nvenc::abi::k_success;
}

nvenc::abi::Status TELA_NVENC_API mock_destroy_encoder(void* encoder) {
  auto* st = active_mock();
  if (!st || !encoder) return nvenc::abi::k_err_invalid_ptr;
  st->active_sessions.fetch_sub(1, std::memory_order_acq_rel);
  delete static_cast<int*>(encoder);
  return nvenc::abi::k_success;
}

const char* TELA_NVENC_API mock_last_err(void*) { return "mock_nvenc_error"; }

nvenc::abi::Status TELA_NVENC_API mock_set_io_streams(void*, void*, void*) { return nvenc::abi::k_success; }

nvenc::Api make_mock_api() {
  nvenc::Api api{};
  api.loaded = true;
  api.max_supported_version = nvenc::abi::k_min_driver_version;
  api.cu_device_get = &mock_cu_device_get;
  api.cu_ctx_retain = &mock_cu_ctx_retain;
  api.cu_ctx_release = &mock_cu_ctx_release;
  api.fn.version = nvenc::abi::k_function_list_ver;
  api.fn.nv_enc_open_encode_session_ex = &mock_open_session_ex;
  api.fn.nv_enc_get_encode_caps = &mock_get_caps;
  api.fn.nv_enc_get_encode_preset_config_ex = &mock_get_preset_cfg_ex;
  api.fn.nv_enc_initialize_encoder = &mock_init_encoder;
  api.fn.nv_enc_create_bitstream_buffer = &mock_create_bs;
  api.fn.nv_enc_destroy_bitstream_buffer = &mock_destroy_bs;
  api.fn.nv_enc_register_resource = &mock_register_res;
  api.fn.nv_enc_unregister_resource = &mock_unregister_res;
  api.fn.nv_enc_map_input_resource = &mock_map_res;
  api.fn.nv_enc_unmap_input_resource = &mock_unmap_res;
  api.fn.nv_enc_encode_picture = &mock_encode_pic;
  api.fn.nv_enc_lock_bitstream = &mock_lock_bs;
  api.fn.nv_enc_unlock_bitstream = &mock_unlock_bs;
  api.fn.nv_enc_destroy_encoder = &mock_destroy_encoder;
  api.fn.nv_enc_get_last_error_string = &mock_last_err;
  api.fn.nv_enc_set_io_cuda_streams = &mock_set_io_streams;
  api.skip_cuda_ops = true;
  return api;
}

void test_dispatch_router_exhaustive() {
  std::array<int, 3> hits{};
  auto record = [&](const engine::VideoEncodePlanInput& in, engine::VideoEncodePath expect_path,
                    bool expect_fail_closed, const char* expect_reason, const char* label) {
    const engine::VideoEncodeDecision dec = engine::plan_video_encode(in);
    const engine::VideoEncodePath picked = engine::pick_video_encode_path(in);
    check::require(picked == dec.path, std::string(label) + ": pick_video_encode_path diverged from plan_video_encode");
    check::require(dec.path == expect_path, std::string(label) + ": unexpected VideoEncodePath");
    check::require(dec.fail_closed == expect_fail_closed, std::string(label) + ": unexpected fail_closed");
    if (expect_reason != nullptr) {
      check::require(dec.fallback_reason != nullptr && std::string(dec.fallback_reason) == expect_reason,
                     std::string(label) + ": expected reason '" + expect_reason + "'");
    }
    ++hits[static_cast<std::size_t>(picked)];
  };

  record({"libx264", "yuv420p", ".mp4", 1920, 1080, 16, 4096, 4096, true, true},
         engine::VideoEncodePath::ffmpeg_libx264, false, nullptr, "explicit_libx264");
  record({"h264_nvenc", "yuv420p", ".mp4", 1920, 1080, 16, 4096, 4096, true, true},
         engine::VideoEncodePath::native_nvenc_h264, false, nullptr, "explicit_nvenc_native");
  record({"h264_nvenc", "yuv444p", ".mp4", 1920, 1080, 0, 4096, 4096, true, true},
         engine::VideoEncodePath::ffmpeg_nvenc_h264, false, nullptr, "explicit_nvenc_444_ffmpeg");
  record({"h264_nvenc", "yuv420p", ".webm", 1920, 1080, 16, 4096, 4096, true, true},
         engine::VideoEncodePath::ffmpeg_nvenc_h264, true, "webm_container", "explicit_nvenc_webm_fail");
  record({"h264_nvenc", "yuv420p", ".mp4", 4160, 2160, 16, 4096, 4096, true, true},
         engine::VideoEncodePath::ffmpeg_nvenc_h264, true, "dim_gt_max", "explicit_nvenc_wide_fail");
  record({"h264_nvenc", "yuv420p", ".mp4", 1920, 4160, 16, 4096, 4096, true, true},
         engine::VideoEncodePath::ffmpeg_nvenc_h264, true, "dim_gt_max", "explicit_nvenc_tall_fail");
  record({"h264_nvenc", "yuv420p", ".mp4", 1920, 1080, 16, 4096, 4096, false, false},
         engine::VideoEncodePath::ffmpeg_nvenc_h264, true, "no_nvenc", "explicit_nvenc_missing_fail");

  record({"auto", "yuv420p", ".mp4", 1920, 1080, 16, 4096, 4096, true, false},
         engine::VideoEncodePath::native_nvenc_h264, false, nullptr, "auto_native");
  record({"auto", "yuv444p", ".mp4", 1920, 1080, 0, 4096, 4096, true, true},
         engine::VideoEncodePath::ffmpeg_nvenc_h264, false, nullptr, "auto_444_ffmpeg_nvenc");
  record({"auto", "yuv444p", ".mp4", 1920, 1080, 0, 4096, 4096, true, false},
         engine::VideoEncodePath::ffmpeg_libx264, false, "pix_fmt_yuv444p", "auto_444_fallback");
  record({"auto", "yuv420p", ".webm", 1920, 1080, 16, 4096, 4096, true, true},
         engine::VideoEncodePath::ffmpeg_libx264, false, "webm_container", "auto_webm_fallback");
  record({"auto", "yuv420p", ".mp4", 4160, 2160, 16, 4096, 4096, true, true},
         engine::VideoEncodePath::ffmpeg_libx264, false, "dim_gt_max", "auto_wide_fallback");
  record({"auto", "yuv420p", ".mp4", 1920, 1080, 16, 4096, 4096, false, false},
         engine::VideoEncodePath::ffmpeg_libx264, false, "no_nvenc", "auto_no_nvenc_fallback");

  for (std::size_t i = 0; i < hits.size(); ++i) {
    check::require(hits[i] > 0, "VideoEncodePath enumerator " + std::to_string(i) + " had 0 hits");
  }
}

void assert_zero_leaks(const MockDriverState& st, const char* label) {
  check::require(st.active_sessions.load() == 0, std::string(label) + ": leaked NVENC session");
  check::require(st.active_bitstreams.load() == 0, std::string(label) + ": leaked bitstream buffer");
  check::require(st.active_registered.load() == 0, std::string(label) + ": leaked registered surface");
  check::require(st.active_mapped.load() == 0, std::string(label) + ": leaked mapped input");
  check::require(st.active_locked.load() == 0, std::string(label) + ": leaked locked bitstream");
  check::require(st.active_ctxs.load() == 0, std::string(label) + ": leaked primary CUcontext");
}

void test_fault_injection_and_fallback_contracts(const fs::path& dir) {
  MockDriverState mock;
  active_mock() = &mock;

  // Missing library / missing symbol / invalid version / no encode device / OOM / client key / dims / lossless
  struct FaultCase {
    const char* name;
    bool loaded;
    const char* load_err;
    nvenc::abi::Status open_st;
    int width;
    int height;
    int crf;
    int support_lossless;
    const char* pix_fmt;
    const char* ext;
    const char* expect_reason;
  };
  const FaultCase cases[] = {
      {"missing_lib", false, "no_driver", nvenc::abi::k_success, 128, 96, 16, 1, "yuv420p", ".mp4", "no_driver"},
      {"missing_sym", false, "missing_symbol", nvenc::abi::k_success, 128, 96, 16, 1, "yuv420p", ".mp4", "missing_symbol"},
      {"invalid_ver", true, nullptr, nvenc::abi::k_err_invalid_version, 128, 96, 16, 1, "yuv420p", ".mp4", "api_version"},
      {"no_device", true, nullptr, nvenc::abi::k_err_no_encode_device, 128, 96, 16, 1, "yuv420p", ".mp4", "no_nvenc_silicon"},
      {"oom_cap", true, nullptr, nvenc::abi::k_err_out_of_memory, 128, 96, 16, 1, "yuv420p", ".mp4", "session_cap"},
      {"client_key", true, nullptr, nvenc::abi::k_err_incompatible_client_key, 128, 96, 16, 1, "yuv420p", ".mp4", "session_cap"},
      {"wide_4160", true, nullptr, nvenc::abi::k_success, 4160, 2160, 16, 1, "yuv420p", ".mp4", "dim_gt_max"},
      {"tall_4160", true, nullptr, nvenc::abi::k_success, 1920, 4160, 16, 1, "yuv420p", ".mp4", "dim_gt_max"},
      {"yuv444p", true, nullptr, nvenc::abi::k_success, 128, 96, 0, 1, "yuv444p", ".mp4", "pix_fmt_yuv444p"},
      {"webm", true, nullptr, nvenc::abi::k_success, 128, 96, 16, 1, "yuv420p", ".webm", "webm_container"},
      {"lossless_unsup", true, nullptr, nvenc::abi::k_success, 128, 96, 0, 0, "yuv420p", ".mp4", "lossless_unsupported"},
  };

  // Use a lightweight shell stub for ffmpeg so tests run without spawning real libx264 on 4160px frames.
  const fs::path stub_ff = dir / "stub_ffmpeg.sh";
  check::write_text(stub_ff,
                    "#!/bin/sh\n"
                    "for a in \"$@\"; do\n"
                    "  if [ \"$a\" = \"-encoders\" ]; then printf ' V....D libx264\\n'; exit 0; fi\n"
                    "done\n"
                    "cat > /dev/null\n"
                    "last=\"\"\n"
                    "for a in \"$@\"; do last=\"$a\"; done\n"
                    "if [ -n \"$last\" ] && [ \"$last\" != \"-\" ]; then : > \"$last\"; fi\n"
                    "exit 0\n");
  if constexpr (!os::k_is_windows) {
    std::error_code ec;
    fs::permissions(stub_ff, fs::perms::owner_read | fs::perms::owner_write | fs::perms::owner_exec,
                    fs::perm_options::replace, ec);
  }
  check::EnvGuard ff_guard("TELA_FFMPEG", parse::utf8_from_path(stub_ff));

  for (const auto& c : cases) {
    mock.open_status = c.open_st;
    mock.support_lossless = c.support_lossless;
    nvenc::Api api = make_mock_api();
    api.loaded = c.loaded;
    api.load_error = c.load_err;

    // 1. Explicit h264_nvenc MUST fail closed (throw), never silently fall back to libx264.
    {
      perf::RunScope perf_scope;
      engine::VideoWriterOptions opts{};
      opts.encode = {c.crf, c.pix_fmt, "h264_nvenc", ""};
      auto sink = nvenc::make_video_sink(dir / (std::string("explicit_") + c.name + c.ext), opts, 0, &api);
      const std::string err = check::error_of([&] { sink->open(c.width, c.height, 2, 24.0); });
      check::require(!err.empty(), std::string(c.name) + ": explicit h264_nvenc must fail loudly");
      assert_zero_leaks(mock, c.name);
    }

    // 2. Auto falls back cleanly to libx264 with exactly 1 nvenc_fallback note and supports_gpu_frame() == false.
    {
      perf::RunScope perf_scope;
      perf::StrictFastpathScope non_strict(false, true);
      engine::VideoWriterOptions opts{};
      opts.encode = {c.crf, c.pix_fmt, "auto", ""};
      auto sink = nvenc::make_video_sink(dir / (std::string("auto_") + c.name + c.ext), opts, 0, &api);
      sink->open(c.width, c.height, 2, 24.0);
      check::require(!sink->supports_gpu_frame(), std::string(c.name) + ": fallback sink must report supports_gpu_frame()=false");
      const perf::Snapshot snap = perf::state().snapshot();
      check::require(snap.note_count("nvenc_fallback") == 1,
                     std::string(c.name) + ": expected exactly 1 nvenc_fallback note, got " +
                         std::to_string(snap.note_count("nvenc_fallback")));
      check::require(snap.note_reason("nvenc_fallback") == c.expect_reason,
                     std::string(c.name) + ": expected fallback reason '" + c.expect_reason + "', got '" +
                         snap.note_reason("nvenc_fallback") + "'");
      assert_zero_leaks(mock, c.name);
    }

    // 3. --strict-fastpath rejects auto fallback.
    {
      perf::RunScope perf_scope;
      perf::StrictFastpathScope strict_on(true, true);
      engine::VideoWriterOptions opts{};
      opts.encode = {c.crf, c.pix_fmt, "auto", ""};
      auto sink = nvenc::make_video_sink(dir / (std::string("strict_") + c.name + c.ext), opts, 0, &api);
      const std::string err = check::error_of([&] { sink->open(c.width, c.height, 2, 24.0); });
      check::require(err.find("tela:perf:strict") != std::string::npos,
                     std::string(c.name) + ": strict-fastpath must throw [tela:perf:strict], got: " + err);
      assert_zero_leaks(mock, c.name);
    }
  }

  // 4. User cancellation must NEVER emit nvenc_fallback note.
  {
    perf::RunScope perf_scope;
    mock.open_status = nvenc::abi::k_err_out_of_memory;
    nvenc::Api api = make_mock_api();
    std::atomic<bool> cancel{true};
    engine::VideoWriterOptions opts{};
    opts.encode = {16, "yuv420p", "auto", ""};
    opts.cancel = &cancel;
    auto sink = nvenc::make_video_sink(dir / "cancelled.mp4", opts, 0, &api);
    const std::string err = check::error_of([&] { sink->open(128, 96, 2, 24.0); });
    check::require(err.find("cancelled") != std::string::npos, "cancelled open must throw cancelled");
    check::require(perf::state().snapshot().note_count("nvenc_fallback") == 0,
                   "cancelled open must emit 0 nvenc_fallback notes");
    assert_zero_leaks(mock, "cancelled");
  }

  // 5. Happy path lossless crf=0 and VBR crf=16 with mock API.
  {
    mock.open_status = nvenc::abi::k_success;
    mock.min_width = 146;
    mock.min_height = 64;
    {
      perf::RunScope perf_scope;
      perf::StrictFastpathScope non_strict(false, true);
      nvenc::Api api = make_mock_api();
      engine::VideoWriterOptions opts{};
      opts.encode = {16, "yuv420p", "auto", ""};
      auto sink = nvenc::make_video_sink(dir / "below_min.mp4", opts, 0, &api);
      sink->open(128, 96, 2, 24.0);
      check::require(!sink->supports_gpu_frame(), "dim_lt_min fallback must report supports_gpu_frame()=false");
      check::require(perf::state().snapshot().note_reason("nvenc_fallback") == "dim_lt_min",
                     "dim_lt_min fallback must record dim_lt_min reason");
    }
    mock.min_width = 0;
    mock.min_height = 0;

    mock.open_status = nvenc::abi::k_success;
    mock.support_lossless = 1;
    nvenc::Api api = make_mock_api();
    for (int crf : {0, 16}) {
      engine::VideoWriterOptions opts{};
      opts.encode = {crf, "yuv420p", "auto", "p4"};
      auto sink = nvenc::make_video_sink(dir / ("happy_crf" + std::to_string(crf) + ".mp4"), opts, 0, &api);
      sink->open(128, 96, 2, 24.0);
      check::require(sink->supports_gpu_frame(), "happy native NVENC must report supports_gpu_frame()=true");
      engine::GpuFrameView view{0x2000u, 128, 96, 128 * 3, 0, nullptr};
      sink->write_frame_gpu(view);
      sink->write_frame_gpu(view);
      sink->finish();
    }
    assert_zero_leaks(mock, "happy_mock");
  }

  active_mock() = nullptr;
}

void test_16_thread_session_cap_barrier() {
  MockDriverState mock;
  mock.enforce_session_cap = true;
  active_mock() = &mock;
  const nvenc::Api api = make_mock_api();

  constexpr int k_threads = 16;
  constexpr int k_rounds = 4;
  std::barrier sync_start(k_threads);
  std::barrier sync_hold(k_threads);
  std::barrier sync_done(k_threads);

  std::atomic<int> total_opened{0};
  std::atomic<int> total_capped{0};
  std::atomic<int> total_packets{0};

  auto worker = [&](int tid) {
    for (int r = 0; r < k_rounds; ++r) {
      sync_start.arrive_and_wait();

      nvenc::Session session;
      nvenc::SessionConfig cfg{};
      cfg.device = 0;
      cfg.width = 128;
      cfg.height = 96;
      cfg.fps = 24.0;
      cfg.encode = {16, "yuv420p", "auto", "p4"};
      const nvenc::Session::OpenError err = session.try_open(cfg, &api);
      const bool opened = !err;
      if (opened) {
        total_opened.fetch_add(1, std::memory_order_relaxed);
      } else {
        check::require(std::string(err.reason) == "session_cap",
                       "concurrent rejection must be session_cap, got " + std::string(err.reason));
        total_capped.fetch_add(1, std::memory_order_relaxed);
      }

      // Hold all open sessions simultaneously across the barrier so cap=8 is genuinely saturated!
      sync_hold.arrive_and_wait();

      if (opened) {
        check::require(mock.active_sessions.load(std::memory_order_acquire) <=
                           static_cast<int>(MockDriverState::k_max_sessions),
                       "active_sessions exceeded 8-session cap");
        auto count_pkt = [](void* raw, const engine::EncodedPacket& pkt) {
          if (!pkt.data.empty()) static_cast<std::atomic<int>*>(raw)->fetch_add(1, std::memory_order_relaxed);
        };
        const engine::GpuFrameView view{static_cast<std::uintptr_t>(0x4000u + tid * 64), 128, 96, 128 * 3, 0, nullptr};
        session.encode_gpu_rgb(view, +count_pkt, &total_packets);
        if ((tid + r) % 2 == 0) {
          session.flush(+count_pkt, &total_packets);
        }
        session.close();
      }

      sync_done.arrive_and_wait();
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) threads.emplace_back(worker, t);
  for (auto& th : threads) th.join();

  check::require(total_opened.load() == k_rounds * static_cast<int>(MockDriverState::k_max_sessions),
                 "expected exact 8 opened sessions per round");
  check::require(total_capped.load() == k_rounds * (k_threads - static_cast<int>(MockDriverState::k_max_sessions)),
                 "expected exact 8 capped sessions per round");
  check::require(mock.peak_sessions.load() == static_cast<int>(MockDriverState::k_max_sessions),
                 "peak concurrent sessions must hit 8");
  check::require(total_packets.load() == total_opened.load(), "each opened session must emit its encoded packet");
  assert_zero_leaks(mock, "16_thread_barrier");

  active_mock() = nullptr;
}

}  // namespace

int main() {
  return check::run("nvenc_fallback_and_concurrency", [] {
    check::ScratchDir scratch("nvenc_cpu");
    test_dispatch_router_exhaustive();
    test_fault_injection_and_fallback_contracts(scratch.dir);
    test_16_thread_session_cap_barrier();
  });
}
