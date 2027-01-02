#include "engine/nvenc/internal.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "engine/media/internal.h"
#include "kernels/media/nv12.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::nvenc {
namespace {

constexpr std::uint32_t k_default_gop_length = 250u;
constexpr std::size_t k_nv12_pitch_align_bytes = 256u;

abi::Guid resolve_preset_guid(std::string_view preset) {
  const std::string mapped = engine::media_detail::map_preset_for_codec(preset, "h264_nvenc");
  if (mapped == "p1") return abi::k_preset_p1_guid;
  if (mapped == "p2") return abi::k_preset_p2_guid;
  if (mapped == "p3") return abi::k_preset_p3_guid;
  if (mapped == "p5") return abi::k_preset_p5_guid;
  if (mapped == "p6") return abi::k_preset_p6_guid;
  if (mapped == "p7") return abi::k_preset_p7_guid;
  return abi::k_preset_p4_guid;
}

std::pair<std::uint32_t, std::uint32_t> resolve_fps_rational(double fps, int fps_num, int fps_den) noexcept {
  constexpr double k_max_fps_part = static_cast<double>(1u << 30);
  if (fps_num > 0 && fps_den > 0) {
    return {static_cast<std::uint32_t>(fps_num), static_cast<std::uint32_t>(fps_den)};
  }
  const double rounded = std::round(fps);
  if (std::isfinite(fps) && fps > 0.0 && std::abs(fps - rounded) < 1e-4) {
    return {static_cast<std::uint32_t>(std::clamp(rounded, 1.0, k_max_fps_part)), 1u};
  }
  const double scaled = std::isfinite(fps) && fps > 0.0 ? std::round(fps * 1000.0) : 24000.0;
  return {static_cast<std::uint32_t>(std::clamp(scaled, 1.0, k_max_fps_part)), 1000u};
}

std::string format_status(const Api& api, void* encoder, const char* call_name, abi::Status status) {
  std::string msg = std::string(call_name) + " failed: " + status_name(status) + " (" + std::to_string(status) + ")";
  if (encoder && api.fn.nv_enc_get_last_error_string) {
    if (const char* detail = api.fn.nv_enc_get_last_error_string(encoder); detail && *detail) {
      msg += ": ";
      msg += detail;
    }
  }
  return msg;
}

struct MapGuard {
  const Api* api = nullptr;
  void* encoder = nullptr;
  void* mapped = nullptr;

  MapGuard(const Api& api_ref, void* enc, void* registered, abi::MapInputResource& params)
      : api(&api_ref), encoder(enc) {
    params = {};
    params.version = abi::k_map_input_resource_ver;
    params.registered_resource = registered;
    const abi::Status st = api->fn.nv_enc_map_input_resource(encoder, &params);
    if (st != abi::k_success) {
      throw std::runtime_error(format_status(*api, encoder, "nvEncMapInputResource", st));
    }
    mapped = params.mapped_resource;
  }
  ~MapGuard() noexcept {
    if (api && encoder && mapped && api->fn.nv_enc_unmap_input_resource) {
      (void)api->fn.nv_enc_unmap_input_resource(encoder, mapped);
    }
  }
  MapGuard(const MapGuard&) = delete;
  MapGuard& operator=(const MapGuard&) = delete;
};

struct LockGuard {
  const Api* api = nullptr;
  void* encoder = nullptr;
  void* bitstream = nullptr;
  abi::LockBitstream* info = nullptr;

  LockGuard(const Api& api_ref, void* enc, void* bitstream_handle, abi::LockBitstream& lock_info)
      : api(&api_ref), encoder(enc), bitstream(bitstream_handle), info(&lock_info) {
    *info = {};
    info->version = abi::k_lock_bitstream_ver;
    info->output_bitstream = bitstream_handle;
    const abi::Status st = api->fn.nv_enc_lock_bitstream(encoder, info);
    if (st != abi::k_success) {
      bitstream = nullptr;
      throw std::runtime_error(format_status(*api, encoder, "nvEncLockBitstream", st));
    }
  }
  ~LockGuard() noexcept {
    if (api && encoder && bitstream && api->fn.nv_enc_unlock_bitstream) {
      (void)api->fn.nv_enc_unlock_bitstream(encoder, bitstream);
    }
  }
  LockGuard(const LockGuard&) = delete;
  LockGuard& operator=(const LockGuard&) = delete;
};

void emit_to_mux(void* raw, const engine::EncodedPacket& packet) {
  static_cast<engine::VideoWriter*>(raw)->write_h264_packet(packet);
}

class NvencVideoWriter final : public engine::FrameSink {
 public:
  NvencVideoWriter(std::filesystem::path output_path, engine::VideoWriterOptions opts, int device, const Api* api)
      : output_path_(std::move(output_path)), opts_(std::move(opts)), device_(device), api_(api) {
    if (output_path_.empty()) throw std::runtime_error("NvencVideoWriter: empty output path");
    engine::validate_video_encode(opts_.encode);
  }

  ~NvencVideoWriter() noexcept override { abort(); }
  NvencVideoWriter(const NvencVideoWriter&) = delete;
  NvencVideoWriter& operator=(const NvencVideoWriter&) = delete;

  void open(int width, int height, int expected_frames, double fps, const engine::VideoAudioSource& audio = {},
            int fps_num = 0, int fps_den = 0) override {
    if (open_ || finished_) throw std::runtime_error("NvencVideoWriter::open: writer already opened");
    if (opts_.cancel && opts_.cancel->load(std::memory_order_acquire)) throw std::runtime_error("cancelled");
    if (!std::isfinite(fps) || fps <= 0.0) throw std::runtime_error("fps must be positive and finite");
    if (width <= 0 || height <= 0 || (width & 1) != 0 || (height & 1) != 0) {
      throw std::runtime_error("the frames must be a positive, even size to encode as h264");
    }

    const Api& resolved_api = api_ ? *api_ : system_api();
    const std::string ext_low = parse::ascii_lower(parse::utf8_from_path(output_path_.extension()));
    const bool allow_ffmpeg_nvenc = (opts_.encode.codec == "h264_nvenc" && opts_.encode.pix_fmt != "yuv420p")
                                        ? engine::media_detail::ffmpeg_has_h264_nvenc()
                                        : false;

    engine::VideoEncodePlanInput plan_in{};
    plan_in.requested_codec = opts_.encode.codec;
    plan_in.pix_fmt = opts_.encode.pix_fmt;
    plan_in.container_ext = ext_low;
    plan_in.width = width;
    plan_in.height = height;
    plan_in.crf = opts_.encode.crf;
    plan_in.nvenc_max_width = 4096;
    plan_in.nvenc_max_height = 4096;
    plan_in.has_native_nvenc = is_available(&resolved_api);
    plan_in.has_ffmpeg_nvenc = allow_ffmpeg_nvenc;

    const engine::VideoEncodeDecision decision = engine::plan_video_encode(plan_in);
    const char* fail_reason = decision.fallback_reason;
    std::string fail_detail;

    switch (decision.path) {
      case engine::VideoEncodePath::native_nvenc_h264: {
        SessionConfig session_config{};
        session_config.device = device_;
        session_config.width = width;
        session_config.height = height;
        session_config.fps = fps;
        session_config.fps_num = fps_num;
        session_config.fps_den = fps_den;
        session_config.encode = opts_.encode;
        const Session::OpenError open_err = session_.try_open(session_config, &resolved_api);
        if (!open_err) {
          try {
            frame_bytes_ = os::checked_rgb_bytes(1, height, width);
            if (!opts_.save_last_frame_png.empty() && !resolved_api.skip_cuda_ops) {
              gpu::DeviceGuard dg(device_);
              last_frame_dev_.resize(frame_bytes_);
              last_frame_copied_ = gpu::Event::create(cudaEventDisableTiming);
            }
            mux_.emplace(output_path_, opts_);
            mux_->open_h264_mux(width, height, expected_frames, fps, audio, fps_num, fps_den);
            width_ = width;
            height_ = height;
            using_native_nvenc_ = true;
            has_last_frame_dev_ = false;
            open_ = true;
            return;
          } catch (...) {
            abort();
            throw;
          }
        }
        fail_reason = open_err.reason;
        fail_detail = open_err.detail;
        break;
      }
      case engine::VideoEncodePath::ffmpeg_nvenc_h264: {
        mux_.emplace(output_path_, opts_);
        mux_->open(width, height, expected_frames, fps, audio, fps_num, fps_den);
        width_ = width;
        height_ = height;
        frame_bytes_ = os::checked_rgb_bytes(1, height, width);
        using_native_nvenc_ = false;
        open_ = true;
        return;
      }
      case engine::VideoEncodePath::ffmpeg_libx264:
      case engine::VideoEncodePath::reject: break;
    }

    if (opts_.cancel && opts_.cancel->load(std::memory_order_acquire)) throw std::runtime_error("cancelled");
    if (fail_reason && std::string_view(fail_reason) == "no_nvenc" && resolved_api.load_error) {
      fail_reason = resolved_api.load_error;
    }

    if (opts_.encode.codec == "h264_nvenc") {
      const char* reason = fail_reason ? fail_reason : (resolved_api.load_error ? resolved_api.load_error : "no_nvenc");
      throw std::runtime_error("h264_nvenc unavailable (" + std::string(reason) + ")" +
                               (fail_detail.empty() ? "" : (": " + fail_detail)));
    }

    if (opts_.encode.codec == "auto") {
      const char* reason = fail_reason ? fail_reason : (resolved_api.load_error ? resolved_api.load_error : "no_nvenc");
      if (!fallback_noted_) {
        fallback_noted_ = true;
        perf::state().note("nvenc_fallback", reason);
      }
      if (perf::strict_fastpath()) {
        throw std::runtime_error("[tela:perf:strict] nvenc_fallback: " + std::string(reason));
      }
    }

    engine::VideoWriterOptions fallback_opts = opts_;
    fallback_opts.encode.codec = "libx264";
    fallback_opts.encode.preset = engine::media_detail::map_preset_for_codec(opts_.encode.preset, "libx264");
    mux_.emplace(output_path_, std::move(fallback_opts));
    mux_->open(width, height, expected_frames, fps, audio, fps_num, fps_den);
    width_ = width;
    height_ = height;
    frame_bytes_ = os::checked_rgb_bytes(1, height, width);
    using_native_nvenc_ = false;
    open_ = true;
  }

  bool supports_gpu_frame() const noexcept override { return open_ && using_native_nvenc_ && session_.is_open(); }

  void write_frame(const std::uint8_t* rgb) override {
    if (!open_) throw std::runtime_error("NvencVideoWriter::write_frame: writer is not open");
    if (!rgb) throw std::runtime_error("NvencVideoWriter::write_frame: null RGB frame");
    if (!using_native_nvenc_) {
      mux_->write_frame(rgb);
      return;
    }
    if (opts_.cancel && opts_.cancel->load(std::memory_order_acquire)) {
      abort();
      throw std::runtime_error("cancelled");
    }
    try {
      if (!opts_.save_last_frame_png.empty()) {
        mux_->set_last_frame_rgb(std::span<const std::uint8_t>(rgb, frame_bytes_));
        has_last_frame_dev_ = false;
      }
      session_.encode_host_rgb(rgb, &emit_to_mux, &*mux_);
    } catch (...) {
      abort();
      throw;
    }
  }

  void write_frame_gpu(const engine::GpuFrameView& frame) override {
    if (!open_ || !using_native_nvenc_) {
      throw std::runtime_error("NvencVideoWriter::write_frame_gpu: writer is not open in GPU mode");
    }
    TELA_CHECK(frame.device == device_, "NvencVideoWriter::write_frame_gpu: device mismatch");
    TELA_CHECK(frame.device_ptr != 0, "NvencVideoWriter::write_frame_gpu: null device_ptr");
    TELA_CHECK(frame.width == width_ && frame.height == height_,
               "NvencVideoWriter::write_frame_gpu: frame dimension mismatch");
    TELA_CHECK(frame.pitch_bytes >= width_ * 3, "NvencVideoWriter::write_frame_gpu: pitch_bytes < width * 3");
    if (opts_.cancel && opts_.cancel->load(std::memory_order_acquire)) {
      abort();
      throw std::runtime_error("cancelled");
    }

    const Api& resolved_api = api_ ? *api_ : system_api();
    try {
      if (!opts_.save_last_frame_png.empty() && !resolved_api.skip_cuda_ops) {
        gpu::DeviceGuard dg(device_);
        auto stream = static_cast<cudaStream_t>(frame.stream);
        const std::size_t row_bytes = static_cast<std::size_t>(width_) * 3u;
        const auto* src_ptr = reinterpret_cast<const void*>(frame.device_ptr);
        if (static_cast<std::size_t>(frame.pitch_bytes) == row_bytes) {
          CUDA_CHECK(cudaMemcpyAsync(last_frame_dev_.at(0), src_ptr, frame_bytes_, cudaMemcpyDeviceToDevice, stream));
        } else {
          CUDA_CHECK(cudaMemcpy2DAsync(last_frame_dev_.at(0), row_bytes, src_ptr,
                                       static_cast<std::size_t>(frame.pitch_bytes), row_bytes,
                                       static_cast<std::size_t>(height_), cudaMemcpyDeviceToDevice, stream));
        }
        last_frame_copied_.record(stream);
        has_last_frame_dev_ = true;
      }
      session_.encode_gpu_rgb(frame, &emit_to_mux, &*mux_);
    } catch (...) {
      abort();
      throw;
    }
  }

  void finish() override {
    if (finished_) return;
    if (!open_) throw std::runtime_error("NvencVideoWriter::finish: writer was never opened");
    const Api& resolved_api = api_ ? *api_ : system_api();
    try {
      if (using_native_nvenc_) {
        session_.flush(&emit_to_mux, &*mux_);
        if (has_last_frame_dev_ && !opts_.save_last_frame_png.empty() && !resolved_api.skip_cuda_ops) {
          gpu::DeviceGuard dg(device_);
          gpu::sync_download(last_frame_copied_);
          last_frame_rgb_.resize(frame_bytes_);
          CUDA_CHECK(cudaMemcpyAsync(last_frame_rgb_.data(), last_frame_dev_.at(0), frame_bytes_,
                                     cudaMemcpyDeviceToHost, nullptr));
          gpu::sync_download(static_cast<cudaStream_t>(nullptr));
          mux_->set_last_frame_rgb(last_frame_rgb_);
          has_last_frame_dev_ = false;
        }
        session_.close();
        if (!resolved_api.skip_cuda_ops) {
          gpu::NothrowDeviceGuard dg(device_);
          last_frame_copied_.reset();
          last_frame_dev_.release();
        }
      }
      mux_->finish();
      open_ = false;
      finished_ = true;
    } catch (...) {
      abort();
      throw;
    }
  }

 private:
  void abort() noexcept {
    if (!finished_ && mux_) mux_->abort();
    session_.close();
    const Api& resolved_api = api_ ? *api_ : system_api();
    if (!resolved_api.skip_cuda_ops && (last_frame_dev_.capacity() > 0 || last_frame_copied_)) {
      gpu::NothrowDeviceGuard dg(device_);
      if (has_last_frame_dev_ && last_frame_copied_) last_frame_copied_.sync_nothrow();
      last_frame_copied_.reset();
      last_frame_dev_.release();
    }
    has_last_frame_dev_ = false;
    open_ = false;
  }

  std::filesystem::path output_path_;
  engine::VideoWriterOptions opts_{};
  int device_ = 0;
  const Api* api_ = nullptr;
  int width_ = 0;
  int height_ = 0;
  std::size_t frame_bytes_ = 0;
  Session session_;
  std::optional<engine::VideoWriter> mux_;
  Arena last_frame_dev_;
  gpu::Event last_frame_copied_;
  std::vector<std::uint8_t> last_frame_rgb_;
  bool using_native_nvenc_ = false;
  bool fallback_noted_ = false;
  bool has_last_frame_dev_ = false;
  bool open_ = false;
  bool finished_ = false;
};

}  // namespace

Session::~Session() noexcept { close(); }

Session::Session(Session&& other) noexcept
    : api_(std::exchange(other.api_, nullptr)),
      device_(std::exchange(other.device_, 0)),
      width_(std::exchange(other.width_, 0)),
      height_(std::exchange(other.height_, 0)),
      nv12_pitch_bytes_(std::exchange(other.nv12_pitch_bytes_, 0)),
      frame_index_(std::exchange(other.frame_index_, 0)),
      io_streams_supported_(std::exchange(other.io_streams_supported_, true)),
      stream_bound_(std::exchange(other.stream_bound_, false)),
      bound_stream_(std::exchange(other.bound_stream_, nullptr)),
      cu_dev_(std::exchange(other.cu_dev_, -1)),
      cu_ctx_(std::exchange(other.cu_ctx_, nullptr)),
      nv12_arena_(std::move(other.nv12_arena_)),
      host_rgb_arena_(std::move(other.host_rgb_arena_)),
      nv12_written_(std::move(other.nv12_written_)),
      has_nv12_written_(std::exchange(other.has_nv12_written_, false)),
      encoder_(std::exchange(other.encoder_, nullptr)),
      bitstreams_(std::exchange(other.bitstreams_, std::array<void*, k_bitstream_slots>{})),
      registered_(std::exchange(other.registered_, nullptr)),
      next_bs_slot_(std::exchange(other.next_bs_slot_, 0)),
      pending_bs_slots_(std::move(other.pending_bs_slots_)),
      scratch_(std::move(other.scratch_)) {}

Session& Session::operator=(Session&& other) noexcept {
  if (this != &other) {
    close();
    api_ = std::exchange(other.api_, nullptr);
    device_ = std::exchange(other.device_, 0);
    width_ = std::exchange(other.width_, 0);
    height_ = std::exchange(other.height_, 0);
    nv12_pitch_bytes_ = std::exchange(other.nv12_pitch_bytes_, 0);
    frame_index_ = std::exchange(other.frame_index_, 0);
    io_streams_supported_ = std::exchange(other.io_streams_supported_, true);
    stream_bound_ = std::exchange(other.stream_bound_, false);
    bound_stream_ = std::exchange(other.bound_stream_, nullptr);
    cu_dev_ = std::exchange(other.cu_dev_, -1);
    cu_ctx_ = std::exchange(other.cu_ctx_, nullptr);
    nv12_arena_ = std::move(other.nv12_arena_);
    host_rgb_arena_ = std::move(other.host_rgb_arena_);
    nv12_written_ = std::move(other.nv12_written_);
    has_nv12_written_ = std::exchange(other.has_nv12_written_, false);
    encoder_ = std::exchange(other.encoder_, nullptr);
    bitstreams_ = std::exchange(other.bitstreams_, std::array<void*, k_bitstream_slots>{});
    registered_ = std::exchange(other.registered_, nullptr);
    next_bs_slot_ = std::exchange(other.next_bs_slot_, 0);
    pending_bs_slots_ = std::move(other.pending_bs_slots_);
    scratch_ = std::move(other.scratch_);
  }
  return *this;
}

void Session::close() noexcept {
  const bool skip_cuda = api_ && api_->skip_cuda_ops;
  std::optional<gpu::NothrowDeviceGuard> dg;
  if (!skip_cuda && (encoder_ || nv12_arena_.capacity() > 0 || host_rgb_arena_.capacity() > 0 || nv12_written_)) {
    dg.emplace(device_);
    if (has_nv12_written_ && nv12_written_) nv12_written_.sync_nothrow();
  }
  if (api_ && encoder_) {
    if (registered_ && api_->fn.nv_enc_unregister_resource) {
      (void)api_->fn.nv_enc_unregister_resource(encoder_, registered_);
    }
    if (api_->fn.nv_enc_destroy_bitstream_buffer) {
      for (void*& bs : bitstreams_) {
        if (bs) {
          (void)api_->fn.nv_enc_destroy_bitstream_buffer(encoder_, bs);
          bs = nullptr;
        }
      }
    }
    if (api_->fn.nv_enc_destroy_encoder) {
      (void)api_->fn.nv_enc_destroy_encoder(encoder_);
    }
  }
  registered_ = nullptr;
  bitstreams_.fill(nullptr);
  encoder_ = nullptr;
  pending_bs_slots_.clear();
  next_bs_slot_ = 0;
  scratch_.reset();
  stream_bound_ = false;
  bound_stream_ = nullptr;
  has_nv12_written_ = false;
  nv12_written_.reset();
  host_rgb_arena_.release();
  nv12_arena_.release();
  if (api_ && cu_ctx_ && cu_dev_ >= 0 && api_->cu_ctx_release) {
    (void)api_->cu_ctx_release(cu_dev_);
  }
  cu_ctx_ = nullptr;
  cu_dev_ = -1;
}

Session::OpenError Session::try_open(const SessionConfig& config, const Api* api) {
  close();
  api_ = api ? api : &system_api();
  device_ = config.device;
  width_ = config.width;
  height_ = config.height;
  frame_index_ = 0;
  io_streams_supported_ = (api_->fn.nv_enc_set_io_cuda_streams != nullptr);
  stream_bound_ = false;
  bound_stream_ = nullptr;
  has_nv12_written_ = false;

  if (!api_->loaded) {
    return {api_->load_error ? api_->load_error : "no_driver", "NVENC runtime library unavailable"};
  }
  if (config.width <= 0 || config.height <= 0 || (config.width & 1) != 0 || (config.height & 1) != 0) {
    return {"invalid_dims", "NVENC requires positive even frame dimensions"};
  }
  if (config.encode.pix_fmt != "yuv420p") {
    return {"pix_fmt_yuv444p", "native NVENC Wave N1 expects yuv420p"};
  }
  if (!api_->cu_device_get || !api_->cu_ctx_retain || !api_->cu_ctx_release) {
    return {"no_driver", "CUDA driver primary-context symbols missing"};
  }

  std::optional<gpu::DeviceGuard> dg;
  if (!api_->skip_cuda_ops) {
    try {
      dg.emplace(config.device);
    } catch (const std::exception& e) {
      return {"no_nvenc_silicon", e.what()};
    }
  }

  int cu_dev = -1;
  if (api_->cu_device_get(&cu_dev, config.device) != 0) {
    return {"no_nvenc_silicon", "cuDeviceGet failed"};
  }
  void* cu_ctx = nullptr;
  if (api_->cu_ctx_retain(&cu_ctx, cu_dev) != 0 || !cu_ctx) {
    return {"no_nvenc_silicon", "cuDevicePrimaryCtxRetain failed"};
  }
  cu_dev_ = cu_dev;
  cu_ctx_ = cu_ctx;

  auto fail_open = [&](const char* reason, std::string detail) -> OpenError {
    close();
    return {reason, std::move(detail)};
  };

  auto open_params = std::make_unique<abi::OpenEncodeSessionExParams>();
  open_params->version = abi::k_open_session_ex_params_ver;
  open_params->device_type = abi::k_device_type_cuda;
  open_params->device = cu_ctx_;
  open_params->api_version = abi::k_api_version;
  abi::Status st = api_->fn.nv_enc_open_encode_session_ex(open_params.get(), &encoder_);
  if (st != abi::k_success || !encoder_) {
    return fail_open(status_fallback_reason(st), format_status(*api_, nullptr, "nvEncOpenEncodeSessionEx", st));
  }

  auto query_cap = [&](std::uint32_t cap_id, int fallback) -> int {
    auto cap = std::make_unique<abi::CapsParam>();
    cap->version = abi::k_caps_param_ver;
    cap->caps_to_query = cap_id;
    int val = fallback;
    if (api_->fn.nv_enc_get_encode_caps(encoder_, abi::k_codec_h264_guid, cap.get(), &val) != abi::k_success) {
      return fallback;
    }
    return val;
  };

  const int cap_w = query_cap(abi::k_caps_width_max, 4096);
  const int cap_h = query_cap(abi::k_caps_height_max, 4096);
  const int min_w = query_cap(abi::k_caps_width_min, 0);
  const int min_h = query_cap(abi::k_caps_height_min, 0);
  const int max_width = cap_w > 0 ? cap_w : 4096;
  const int max_height = cap_h > 0 ? cap_h : 4096;
  if (config.width > max_width || config.height > max_height) {
    return fail_open("dim_gt_max",
                     "dimensions " + std::to_string(config.width) + "x" + std::to_string(config.height) +
                         " exceed NVENC max " + std::to_string(max_width) + "x" + std::to_string(max_height));
  }
  if ((min_w > 0 && config.width < min_w) || (min_h > 0 && config.height < min_h)) {
    return fail_open("dim_lt_min",
                     "dimensions " + std::to_string(config.width) + "x" + std::to_string(config.height) +
                         " below NVENC min " + std::to_string(min_w) + "x" + std::to_string(min_h));
  }

  const bool lossless = (config.encode.crf == 0);
  if (lossless && query_cap(abi::k_caps_support_lossless_encode, 1) == 0) {
    return fail_open("lossless_unsupported", "GPU does not support NVENC H.264 lossless encode");
  }

  const abi::Guid preset_guid = resolve_preset_guid(config.encode.preset);
  const std::uint32_t tuning_info = lossless ? abi::k_tuning_lossless : abi::k_tuning_high_quality;

  auto preset_config = std::make_unique<abi::PresetConfig>();
  preset_config->version = abi::k_preset_config_ver;
  preset_config->preset_cfg.version = abi::k_config_ver;
  st = api_->fn.nv_enc_get_encode_preset_config_ex(encoder_, abi::k_codec_h264_guid, preset_guid, tuning_info,
                                                   preset_config.get());
  if (st != abi::k_success) {
    return fail_open(status_fallback_reason(st), format_status(*api_, encoder_, "nvEncGetEncodePresetConfigEx", st));
  }

  auto encode_config = std::make_unique<abi::Config>(preset_config->preset_cfg);
  encode_config->version = abi::k_config_ver;
  encode_config->profile_guid = lossless ? abi::k_h264_profile_high_444_guid : abi::k_h264_profile_high_guid;
  encode_config->gop_length = k_default_gop_length;
  encode_config->frame_interval_p = 1;

  encode_config->rc_params.version = abi::k_rc_params_ver;
  encode_config->rc_params.flags &=
      ~(abi::k_rc_enable_min_qp | abi::k_rc_enable_max_qp | abi::k_rc_enable_initial_rc_qp | abi::k_rc_enable_lookahead);
  encode_config->rc_params.lookahead_depth = 0;
  encode_config->rc_params.average_bit_rate = 0;
  encode_config->rc_params.max_bit_rate = 0;
  encode_config->rc_params.vbv_buffer_size = 0;
  encode_config->rc_params.vbv_initial_delay = 0;
  if (lossless) {
    encode_config->rc_params.multi_pass = abi::k_multi_pass_disabled;
    encode_config->rc_params.rate_control_mode = abi::k_rc_constqp;
    encode_config->rc_params.const_qp = {0u, 0u, 0u};
    encode_config->encode_codec_config.h264.flags |= abi::k_h264_qp_prime_y_zero_transform_bypass;
  } else {
    encode_config->rc_params.rate_control_mode = abi::k_rc_vbr;
    encode_config->rc_params.target_quality = static_cast<std::uint8_t>(config.encode.crf);
    encode_config->rc_params.target_quality_lsb = 0;
  }

  const auto [fps_num_u, fps_den_u] = resolve_fps_rational(config.fps, config.fps_num, config.fps_den);
  abi::ConfigH264& h264 = encode_config->encode_codec_config.h264;
  h264.idr_period = k_default_gop_length;
  h264.chroma_format_idc = 1u;
  h264.flags |= abi::k_h264_repeat_sps_pps;
  h264.vui.video_signal_type_present_flag = 1u;
  h264.vui.video_format = abi::k_vui_video_format_unspecified;
  h264.vui.video_full_range_flag = 0u;
  h264.vui.colour_description_present_flag = 1u;
  h264.vui.colour_primaries = abi::k_vui_bt709;
  h264.vui.transfer_characteristics = abi::k_vui_bt709;
  h264.vui.colour_matrix = abi::k_vui_bt709;
  h264.vui.timing_info_present_flag = abi::k_vui_timing_info_present;
  h264.vui.num_unit_in_ticks = fps_den_u;
  h264.vui.time_scale = fps_num_u * 2u;

  auto init_params = std::make_unique<abi::InitializeParams>();
  init_params->version = abi::k_initialize_params_ver;
  init_params->encode_guid = abi::k_codec_h264_guid;
  init_params->preset_guid = preset_guid;
  init_params->encode_width = static_cast<std::uint32_t>(config.width);
  init_params->encode_height = static_cast<std::uint32_t>(config.height);
  init_params->dar_width = static_cast<std::uint32_t>(config.width);
  init_params->dar_height = static_cast<std::uint32_t>(config.height);
  init_params->frame_rate_num = fps_num_u;
  init_params->frame_rate_den = fps_den_u;
  init_params->enable_encode_async = 0u;
  init_params->enable_ptd = 1u;
  init_params->encode_config = encode_config.get();
  init_params->max_encode_width = static_cast<std::uint32_t>(config.width);
  init_params->max_encode_height = static_cast<std::uint32_t>(config.height);
  init_params->tuning_info = tuning_info;

  st = api_->fn.nv_enc_initialize_encoder(encoder_, init_params.get());
  if (st != abi::k_success) {
    return fail_open(status_fallback_reason(st), format_status(*api_, encoder_, "nvEncInitializeEncoder", st));
  }

  for (std::size_t i = 0; i < k_bitstream_slots; ++i) {
    auto bitstream_params = std::make_unique<abi::CreateBitstreamBuffer>();
    bitstream_params->version = abi::k_create_bitstream_buffer_ver;
    st = api_->fn.nv_enc_create_bitstream_buffer(encoder_, bitstream_params.get());
    if (st != abi::k_success || !bitstream_params->bitstream_buffer) {
      return fail_open(status_fallback_reason(st), format_status(*api_, encoder_, "nvEncCreateBitstreamBuffer", st));
    }
    bitstreams_[i] = bitstream_params->bitstream_buffer;
  }

  nv12_pitch_bytes_ = static_cast<int>(round_up(static_cast<std::size_t>(config.width), k_nv12_pitch_align_bytes));
  const std::size_t nv12_bytes =
      static_cast<std::size_t>(nv12_pitch_bytes_) * static_cast<std::size_t>(config.height + config.height / 2);
  void* nv12_ptr = nullptr;
  if (api_->skip_cuda_ops) {
    nv12_ptr = reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x1000u));
  } else {
    try {
      nv12_arena_.resize(nv12_bytes);
      nv12_written_ = gpu::Event::create(cudaEventDisableTiming);
      nv12_ptr = nv12_arena_.at(0);
    } catch (const std::exception& e) {
      return fail_open("nvenc_oom", e.what());
    }
  }

  auto reg_params = std::make_unique<abi::RegisterResource>();
  reg_params->version = abi::k_register_resource_ver;
  reg_params->resource_type = abi::k_input_resource_cuda_device_ptr;
  reg_params->width = static_cast<std::uint32_t>(config.width);
  reg_params->height = static_cast<std::uint32_t>(config.height);
  reg_params->pitch = static_cast<std::uint32_t>(nv12_pitch_bytes_);
  reg_params->sub_resource_index = 0u;
  reg_params->resource_to_register = nv12_ptr;
  reg_params->buffer_format = abi::k_buffer_format_nv12;
  reg_params->buffer_usage = abi::k_buffer_usage_input_image;
  st = api_->fn.nv_enc_register_resource(encoder_, reg_params.get());
  if (st != abi::k_success || !reg_params->registered_resource) {
    return fail_open(status_fallback_reason(st), format_status(*api_, encoder_, "nvEncRegisterResource", st));
  }
  registered_ = reg_params->registered_resource;
  scratch_ = std::make_unique<FrameScratch>();
  return {};
}

void Session::bind_stream(engine::StreamHandle stream) {
  if (api_->skip_cuda_ops) return;
  auto cuda_stream = static_cast<cudaStream_t>(stream);
  if (io_streams_supported_) {
    if (stream_bound_ && bound_stream_ == stream) return;
    const abi::Status st = api_->fn.nv_enc_set_io_cuda_streams(encoder_, &cuda_stream, &cuda_stream);
    if (st == abi::k_success) {
      bound_stream_ = stream;
      stream_bound_ = true;
      return;
    }
    if (st == abi::k_err_unimplemented) {
      io_streams_supported_ = false;
    } else {
      throw std::runtime_error(format_status(*api_, encoder_, "nvEncSetIOCudaStreams", st));
    }
  }
  gpu::sync_setup(cuda_stream);
}

void Session::drain_bitstream(std::size_t slot, PacketFn on_packet, void* on_packet_ctx) {
  LockGuard lock(*api_, encoder_, bitstreams_[slot], scratch_->lock);
  if (!on_packet || lock.info->bitstream_size_in_bytes == 0 || !lock.info->bitstream_buffer_ptr) return;
  engine::EncodedPacket packet{};
  packet.data = std::span<const std::byte>(reinterpret_cast<const std::byte*>(lock.info->bitstream_buffer_ptr),
                                           lock.info->bitstream_size_in_bytes);
  packet.pts = static_cast<std::int64_t>(lock.info->output_time_stamp);
  packet.dts = packet.pts;
  packet.is_keyframe =
      (lock.info->picture_type == abi::k_pic_type_idr || lock.info->picture_type == abi::k_pic_type_i);
  on_packet(on_packet_ctx, packet);
}

void Session::encode_nv12_surface(engine::StreamHandle stream, PacketFn on_packet, void* on_packet_ctx) {
  bind_stream(stream);
  MapGuard mapped(*api_, encoder_, registered_, scratch_->map);

  const std::size_t slot = next_bs_slot_;
  next_bs_slot_ = (next_bs_slot_ + 1u) % k_bitstream_slots;

  abi::PicParams& pic = scratch_->pic;
  pic = {};
  pic.version = abi::k_pic_params_ver;
  pic.input_width = static_cast<std::uint32_t>(width_);
  pic.input_height = static_cast<std::uint32_t>(height_);
  pic.input_pitch = static_cast<std::uint32_t>(nv12_pitch_bytes_);
  pic.encode_pic_flags = 0u;
  pic.frame_idx = static_cast<std::uint32_t>(frame_index_);
  pic.input_time_stamp = frame_index_;
  pic.input_duration = 1u;
  pic.input_buffer = mapped.mapped;
  pic.output_bitstream = bitstreams_[slot];
  pic.completion_event = nullptr;
  pic.buffer_fmt = abi::k_buffer_format_nv12;
  pic.picture_struct = abi::k_pic_struct_frame;
  pic.picture_type = abi::k_pic_type_unknown;
  ++frame_index_;

  const abi::Status st = api_->fn.nv_enc_encode_picture(encoder_, &pic);
  if (st == abi::k_err_need_more_input) {
    pending_bs_slots_.push_back(slot);
    if (pending_bs_slots_.size() >= k_bitstream_slots) {
      throw std::runtime_error("nvEncEncodePicture: exceeded bitstream slot depth");
    }
    return;
  }
  if (st != abi::k_success) {
    throw std::runtime_error(format_status(*api_, encoder_, "nvEncEncodePicture", st));
  }

  pending_bs_slots_.push_back(slot);
  while (!pending_bs_slots_.empty()) {
    const std::size_t ready = pending_bs_slots_.front();
    pending_bs_slots_.pop_front();
    drain_bitstream(ready, on_packet, on_packet_ctx);
  }
}

void Session::encode_gpu_rgb(const engine::GpuFrameView& frame, PacketFn on_packet, void* on_packet_ctx) {
  TELA_CHECK(is_open(), "nvenc::Session::encode_gpu_rgb: session is not open");
  TELA_CHECK(frame.device == device_, "nvenc::Session::encode_gpu_rgb: device mismatch");
  TELA_CHECK(frame.device_ptr != 0, "nvenc::Session::encode_gpu_rgb: null device_ptr");
  TELA_CHECK(frame.width == width_ && frame.height == height_, "nvenc::Session::encode_gpu_rgb: dimension mismatch");
  TELA_CHECK(frame.pitch_bytes >= width_ * 3, "nvenc::Session::encode_gpu_rgb: pitch_bytes < width * 3");

  if (!api_->skip_cuda_ops) {
    gpu::DeviceGuard dg(device_);
    auto stream = static_cast<cudaStream_t>(frame.stream);
    if (has_nv12_written_ && stream_bound_ && bound_stream_ != frame.stream) {
      nv12_written_.wait_on(stream);
    }
    kernels::media::rgb_u8_to_nv12_bt709(reinterpret_cast<const std::uint8_t*>(frame.device_ptr), frame.pitch_bytes,
                                          reinterpret_cast<std::uint8_t*>(nv12_arena_.at(0)), nv12_pitch_bytes_,
                                          width_, height_, stream);
    nv12_written_.record(stream);
    has_nv12_written_ = true;
  }
  encode_nv12_surface(frame.stream, on_packet, on_packet_ctx);
}

void Session::encode_host_rgb(const std::uint8_t* rgb, PacketFn on_packet, void* on_packet_ctx) {
  TELA_CHECK(is_open(), "nvenc::Session::encode_host_rgb: session is not open");
  TELA_CHECK(rgb != nullptr, "nvenc::Session::encode_host_rgb: null rgb");

  if (!api_->skip_cuda_ops) {
    gpu::DeviceGuard dg(device_);
    if (has_nv12_written_ && stream_bound_ && bound_stream_ != nullptr) {
      nv12_written_.wait_on(nullptr);
    }
    const std::size_t rgb_bytes = os::checked_rgb_bytes(1, height_, width_);
    host_rgb_arena_.ensure(rgb_bytes);
    CUDA_CHECK(cudaMemcpyAsync(host_rgb_arena_.at(0), rgb, rgb_bytes, cudaMemcpyHostToDevice, nullptr));
    kernels::media::rgb_u8_to_nv12_bt709(reinterpret_cast<const std::uint8_t*>(host_rgb_arena_.at(0)), width_ * 3,
                                          reinterpret_cast<std::uint8_t*>(nv12_arena_.at(0)), nv12_pitch_bytes_,
                                          width_, height_, nullptr);
    nv12_written_.record(nullptr);
    has_nv12_written_ = true;
  }
  encode_nv12_surface(nullptr, on_packet, on_packet_ctx);
}

void Session::flush(PacketFn on_packet, void* on_packet_ctx) {
  if (!is_open() || frame_index_ == 0) return;
  std::optional<gpu::DeviceGuard> dg;
  if (!api_->skip_cuda_ops) dg.emplace(device_);

  abi::PicParams& pic = scratch_->pic;
  pic = {};
  pic.version = abi::k_pic_params_ver;
  pic.encode_pic_flags = abi::k_pic_flag_eos;
  const abi::Status st = api_->fn.nv_enc_encode_picture(encoder_, &pic);
  if (st != abi::k_success) {
    throw std::runtime_error(format_status(*api_, encoder_, "nvEncEncodePicture(EOS)", st));
  }
  while (!pending_bs_slots_.empty()) {
    const std::size_t ready = pending_bs_slots_.front();
    pending_bs_slots_.pop_front();
    drain_bitstream(ready, on_packet, on_packet_ctx);
  }
}

std::unique_ptr<engine::FrameSink> make_video_sink(std::filesystem::path output_path,
                                                   engine::VideoWriterOptions opts, int device, const Api* api) {
  if (opts.encode.codec == "libx264") {
    return std::make_unique<engine::VideoWriter>(std::move(output_path), std::move(opts));
  }
  return std::make_unique<NvencVideoWriter>(std::move(output_path), std::move(opts), device, api);
}

}  // namespace tela::nvenc
