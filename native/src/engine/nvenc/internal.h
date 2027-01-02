#pragma once

#include "core/arena.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "engine/media.h"
#include "engine/nvenc.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace tela::nvenc {

namespace abi {

inline constexpr std::uint32_t k_major_version = 12u;
inline constexpr std::uint32_t k_minor_version = 0u;
inline constexpr std::uint32_t k_api_version = k_major_version | (k_minor_version << 24);
inline constexpr std::uint32_t k_min_driver_version = k_major_version << 4;

constexpr std::uint32_t struct_version(std::uint32_t ver, bool is_v2_flag = false) noexcept {
  return k_api_version | (ver << 16) | (0x7u << 28) | (is_v2_flag ? (1u << 31) : 0u);
}

inline constexpr std::uint32_t k_open_session_ex_params_ver = struct_version(1u);
inline constexpr std::uint32_t k_caps_param_ver = struct_version(1u);
inline constexpr std::uint32_t k_preset_config_ver = struct_version(4u, true);
inline constexpr std::uint32_t k_rc_params_ver = struct_version(1u);
inline constexpr std::uint32_t k_config_ver = struct_version(8u, true);
inline constexpr std::uint32_t k_initialize_params_ver = struct_version(5u, true);
inline constexpr std::uint32_t k_create_bitstream_buffer_ver = struct_version(1u);
inline constexpr std::uint32_t k_register_resource_ver = struct_version(4u);
inline constexpr std::uint32_t k_map_input_resource_ver = struct_version(4u);
inline constexpr std::uint32_t k_pic_params_ver = struct_version(6u, true);
inline constexpr std::uint32_t k_lock_bitstream_ver = struct_version(2u);
inline constexpr std::uint32_t k_function_list_ver = struct_version(2u);

using Status = std::uint32_t;

inline constexpr Status k_success = 0u;
inline constexpr Status k_err_no_encode_device = 1u;
inline constexpr Status k_err_unsupported_device = 2u;
inline constexpr Status k_err_invalid_encoder_device = 3u;
inline constexpr Status k_err_invalid_device = 4u;
inline constexpr Status k_err_device_not_exist = 5u;
inline constexpr Status k_err_invalid_ptr = 6u;
inline constexpr Status k_err_invalid_param = 8u;
inline constexpr Status k_err_out_of_memory = 10u;
inline constexpr Status k_err_unsupported_param = 12u;
inline constexpr Status k_err_invalid_version = 15u;
inline constexpr Status k_err_need_more_input = 17u;
inline constexpr Status k_err_generic = 20u;
inline constexpr Status k_err_incompatible_client_key = 21u;
inline constexpr Status k_err_unimplemented = 22u;

inline constexpr std::uint32_t k_device_type_cuda = 1u;
inline constexpr std::uint32_t k_buffer_format_nv12 = 1u;
inline constexpr std::uint32_t k_input_resource_cuda_device_ptr = 1u;
inline constexpr std::uint32_t k_buffer_usage_input_image = 0u;
inline constexpr std::uint32_t k_pic_struct_frame = 1u;
inline constexpr std::uint32_t k_pic_type_i = 2u;
inline constexpr std::uint32_t k_pic_type_idr = 3u;
inline constexpr std::uint32_t k_pic_type_unknown = 255u;
inline constexpr std::uint32_t k_pic_flag_eos = 8u;
inline constexpr std::uint32_t k_rc_constqp = 0u;
inline constexpr std::uint32_t k_rc_vbr = 1u;
inline constexpr std::uint32_t k_multi_pass_disabled = 0u;
inline constexpr std::uint32_t k_tuning_high_quality = 1u;
inline constexpr std::uint32_t k_tuning_lossless = 4u;
inline constexpr std::uint32_t k_caps_width_max = 16u;
inline constexpr std::uint32_t k_caps_height_max = 17u;
inline constexpr std::uint32_t k_caps_support_lossless_encode = 34u;
inline constexpr std::uint32_t k_caps_width_min = 45u;
inline constexpr std::uint32_t k_caps_height_min = 46u;

inline constexpr std::uint32_t k_rc_enable_min_qp = 1u << 0;
inline constexpr std::uint32_t k_rc_enable_max_qp = 1u << 1;
inline constexpr std::uint32_t k_rc_enable_initial_rc_qp = 1u << 2;
inline constexpr std::uint32_t k_rc_enable_lookahead = 1u << 5;
inline constexpr std::uint32_t k_h264_repeat_sps_pps = 1u << 12;
inline constexpr std::uint32_t k_h264_qp_prime_y_zero_transform_bypass = 1u << 15;
inline constexpr std::uint32_t k_vui_timing_info_present = 1u;
inline constexpr std::uint32_t k_vui_video_format_unspecified = 5u;
inline constexpr std::uint32_t k_vui_bt709 = 1u;

struct Guid {
  [[maybe_unused]] std::uint32_t data1 = 0;
  [[maybe_unused]] std::uint16_t data2 = 0;
  [[maybe_unused]] std::uint16_t data3 = 0;
  [[maybe_unused]] std::uint8_t data4[8]{};
};

inline constexpr Guid k_codec_h264_guid{0x6bc82762u, 0x4e63u, 0x4ca4u, {0xaa, 0x85, 0x1e, 0x50, 0xf3, 0x21, 0xf6, 0xbf}};
inline constexpr Guid k_h264_profile_high_guid{
    0xe7cbc309u, 0x4f7au, 0x4b89u, {0xaf, 0x2a, 0xd5, 0x37, 0xc9, 0x2b, 0xe3, 0x10}};
inline constexpr Guid k_h264_profile_high_444_guid{
    0x7ac663cbu, 0xa598u, 0x4960u, {0xb8, 0x44, 0x33, 0x9b, 0x26, 0x1a, 0x7d, 0x52}};
inline constexpr Guid k_preset_p1_guid{0xfc0a8d3eu, 0x45f8u, 0x4cf8u, {0x80, 0xc7, 0x29, 0x88, 0x71, 0x59, 0x0e, 0xbf}};
inline constexpr Guid k_preset_p2_guid{0xf581cfb8u, 0x88d6u, 0x4381u, {0x93, 0xf0, 0xdf, 0x13, 0xf9, 0xc2, 0x7d, 0xab}};
inline constexpr Guid k_preset_p3_guid{0x36850110u, 0x3a07u, 0x441fu, {0x94, 0xd5, 0x36, 0x70, 0x63, 0x1f, 0x91, 0xf6}};
inline constexpr Guid k_preset_p4_guid{0x90a7b826u, 0xdf06u, 0x4862u, {0xb9, 0xd2, 0xcd, 0x6d, 0x73, 0xa0, 0x86, 0x81}};
inline constexpr Guid k_preset_p5_guid{0x21c6e6b4u, 0x297au, 0x4cbau, {0x99, 0x8f, 0xb6, 0xcb, 0xde, 0x72, 0xad, 0xe3}};
inline constexpr Guid k_preset_p6_guid{0x8e75c279u, 0x6299u, 0x4ab6u, {0x83, 0x02, 0x0b, 0x21, 0x5a, 0x33, 0x5c, 0xf5}};
inline constexpr Guid k_preset_p7_guid{0x84848c12u, 0x6f71u, 0x4c13u, {0x93, 0x1b, 0x53, 0xe2, 0x83, 0xf5, 0x79, 0x74}};

struct OpenEncodeSessionExParams {
  std::uint32_t version = 0;
  std::uint32_t device_type = 0;
  void* device = nullptr;
  void* reserved0 = nullptr;
  std::uint32_t api_version = 0;
  std::uint32_t reserved1[253]{};
  void* reserved2[64]{};
};

struct CapsParam {
  std::uint32_t version = 0;
  std::uint32_t caps_to_query = 0;
  std::uint32_t reserved0[62]{};
};

struct Qp {
  [[maybe_unused]] std::uint32_t qp_inter_p = 0;
  [[maybe_unused]] std::uint32_t qp_inter_b = 0;
  [[maybe_unused]] std::uint32_t qp_intra = 0;
};

struct RcParams {
  std::uint32_t version = 0;
  std::uint32_t rate_control_mode = 0;
  Qp const_qp{};
  std::uint32_t average_bit_rate = 0;
  std::uint32_t max_bit_rate = 0;
  std::uint32_t vbv_buffer_size = 0;
  std::uint32_t vbv_initial_delay = 0;
  std::uint32_t flags = 0;
  std::uint32_t reserved1[12]{};
  std::uint8_t target_quality = 0;
  std::uint8_t target_quality_lsb = 0;
  std::uint16_t lookahead_depth = 0;
  std::uint32_t reserved2[2]{};
  std::uint32_t multi_pass = 0;
  std::uint32_t reserved3[6]{};
};

struct ConfigH264Vui {
  std::uint32_t reserved0[2]{};
  std::uint32_t video_signal_type_present_flag = 0;
  std::uint32_t video_format = 0;
  std::uint32_t video_full_range_flag = 0;
  std::uint32_t colour_description_present_flag = 0;
  std::uint32_t colour_primaries = 0;
  std::uint32_t transfer_characteristics = 0;
  std::uint32_t colour_matrix = 0;
  std::uint32_t reserved1[4]{};
  std::uint32_t timing_info_present_flag = 0;
  std::uint32_t num_unit_in_ticks = 0;
  std::uint32_t time_scale = 0;
  std::uint32_t reserved2[12]{};
};

struct ConfigH264 {
  std::uint32_t flags = 0;
  std::uint32_t reserved0 = 0;
  std::uint32_t idr_period = 0;
  std::uint32_t reserved1[15]{};
  ConfigH264Vui vui{};
  std::uint32_t reserved2[2]{};
  std::uint32_t chroma_format_idc = 0;
  std::uint32_t reserved3[271]{};
  void* reserved4[64]{};
};

union CodecConfig {
  ConfigH264 h264;
  std::uint32_t reserved0[320];
};

struct Config {
  std::uint32_t version = 0;
  Guid profile_guid{};
  std::uint32_t gop_length = 0;
  std::int32_t frame_interval_p = 0;
  std::uint32_t reserved0[3]{};
  RcParams rc_params{};
  CodecConfig encode_codec_config{};
  std::uint32_t reserved1[278]{};
  void* reserved2[64]{};
};

struct PresetConfig {
  std::uint32_t version = 0;
  std::uint32_t reserved0 = 0;
  Config preset_cfg{};
  std::uint32_t reserved1[256]{};
  void* reserved2[64]{};
};

struct InitializeParams {
  std::uint32_t version = 0;
  Guid encode_guid{};
  Guid preset_guid{};
  std::uint32_t encode_width = 0;
  std::uint32_t encode_height = 0;
  std::uint32_t dar_width = 0;
  std::uint32_t dar_height = 0;
  std::uint32_t frame_rate_num = 0;
  std::uint32_t frame_rate_den = 0;
  std::uint32_t enable_encode_async = 0;
  std::uint32_t enable_ptd = 0;
  std::uint32_t reserved0[5]{};
  Config* encode_config = nullptr;
  std::uint32_t max_encode_width = 0;
  std::uint32_t max_encode_height = 0;
  std::uint32_t reserved1[8]{};
  std::uint32_t tuning_info = 0;
  std::uint32_t reserved2[289]{};
  void* reserved3[64]{};
};

struct CreateBitstreamBuffer {
  std::uint32_t version = 0;
  std::uint32_t reserved0[3]{};
  void* bitstream_buffer = nullptr;
  std::uint32_t reserved1[60]{};
  void* reserved2[64]{};
};

struct RegisterResource {
  std::uint32_t version = 0;
  std::uint32_t resource_type = 0;
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  std::uint32_t pitch = 0;
  std::uint32_t sub_resource_index = 0;
  void* resource_to_register = nullptr;
  void* registered_resource = nullptr;
  std::uint32_t buffer_format = 0;
  std::uint32_t buffer_usage = 0;
  std::uint32_t reserved0[244]{};
  void* reserved1[64]{};
};

struct MapInputResource {
  std::uint32_t version = 0;
  std::uint32_t reserved0[3]{};
  void* registered_resource = nullptr;
  void* mapped_resource = nullptr;
  [[maybe_unused]] std::uint32_t mapped_buffer_fmt = 0;
  std::uint32_t reserved1[249]{};
  void* reserved2[64]{};
};

struct PicParams {
  std::uint32_t version = 0;
  std::uint32_t input_width = 0;
  std::uint32_t input_height = 0;
  std::uint32_t input_pitch = 0;
  std::uint32_t encode_pic_flags = 0;
  std::uint32_t frame_idx = 0;
  std::uint64_t input_time_stamp = 0;
  std::uint64_t input_duration = 0;
  void* input_buffer = nullptr;
  void* output_bitstream = nullptr;
  void* completion_event = nullptr;
  std::uint32_t buffer_fmt = 0;
  std::uint32_t picture_struct = 0;
  std::uint32_t picture_type = 0;
  std::uint32_t reserved0[821]{};
};

struct LockBitstream {
  std::uint32_t version = 0;
  std::uint32_t reserved0 = 0;
  void* output_bitstream = nullptr;
  void* reserved1 = nullptr;
  [[maybe_unused]] std::uint32_t frame_idx = 0;
  std::uint32_t reserved2[2]{};
  std::uint32_t bitstream_size_in_bytes = 0;
  std::uint64_t output_time_stamp = 0;
  [[maybe_unused]] std::uint64_t output_duration = 0;
  void* bitstream_buffer_ptr = nullptr;
  std::uint32_t picture_type = 0;
  std::uint32_t reserved3[241]{};
  void* reserved4[64]{};
};

using OpenEncodeSessionExFn = Status(TELA_STDCALL*)(OpenEncodeSessionExParams*, void**);
using GetEncodeCapsFn = Status(TELA_STDCALL*)(void*, Guid, CapsParam*, int*);
using GetEncodePresetConfigExFn = Status(TELA_STDCALL*)(void*, Guid, Guid, std::uint32_t, PresetConfig*);
using InitializeEncoderFn = Status(TELA_STDCALL*)(void*, InitializeParams*);
using CreateBitstreamBufferFn = Status(TELA_STDCALL*)(void*, CreateBitstreamBuffer*);
using DestroyBitstreamBufferFn = Status(TELA_STDCALL*)(void*, void*);
using EncodePictureFn = Status(TELA_STDCALL*)(void*, PicParams*);
using LockBitstreamFn = Status(TELA_STDCALL*)(void*, LockBitstream*);
using UnlockBitstreamFn = Status(TELA_STDCALL*)(void*, void*);
using RegisterResourceFn = Status(TELA_STDCALL*)(void*, RegisterResource*);
using UnregisterResourceFn = Status(TELA_STDCALL*)(void*, void*);
using MapInputResourceFn = Status(TELA_STDCALL*)(void*, MapInputResource*);
using UnmapInputResourceFn = Status(TELA_STDCALL*)(void*, void*);
using DestroyEncoderFn = Status(TELA_STDCALL*)(void*);
using GetLastErrorStringFn = const char*(TELA_STDCALL*)(void*);
using SetIOCudaStreamsFn = Status(TELA_STDCALL*)(void*, void*, void*);

struct EncodeApiFunctionList {
  std::uint32_t version = 0;
  std::uint32_t reserved0 = 0;
  void* reserved1[7]{};
  GetEncodeCapsFn nv_enc_get_encode_caps = nullptr;
  void* reserved2[3]{};
  InitializeEncoderFn nv_enc_initialize_encoder = nullptr;
  void* reserved3[2]{};
  CreateBitstreamBufferFn nv_enc_create_bitstream_buffer = nullptr;
  DestroyBitstreamBufferFn nv_enc_destroy_bitstream_buffer = nullptr;
  EncodePictureFn nv_enc_encode_picture = nullptr;
  LockBitstreamFn nv_enc_lock_bitstream = nullptr;
  UnlockBitstreamFn nv_enc_unlock_bitstream = nullptr;
  void* reserved4[6]{};
  MapInputResourceFn nv_enc_map_input_resource = nullptr;
  UnmapInputResourceFn nv_enc_unmap_input_resource = nullptr;
  DestroyEncoderFn nv_enc_destroy_encoder = nullptr;
  void* reserved5 = nullptr;
  OpenEncodeSessionExFn nv_enc_open_encode_session_ex = nullptr;
  RegisterResourceFn nv_enc_register_resource = nullptr;
  UnregisterResourceFn nv_enc_unregister_resource = nullptr;
  void* reserved6[5]{};
  GetLastErrorStringFn nv_enc_get_last_error_string = nullptr;
  SetIOCudaStreamsFn nv_enc_set_io_cuda_streams = nullptr;
  GetEncodePresetConfigExFn nv_enc_get_encode_preset_config_ex = nullptr;
  void* reserved7[278]{};
};

// Pin NVENC v12.0 ABI layout invariants across SysV x64 and Win64.
static_assert(sizeof(Guid) == 16);
static_assert(sizeof(OpenEncodeSessionExParams) == 1552);
static_assert(offsetof(OpenEncodeSessionExParams, device) == 8);
static_assert(offsetof(OpenEncodeSessionExParams, api_version) == 24);
static_assert(sizeof(CapsParam) == 256);
static_assert(offsetof(CapsParam, caps_to_query) == 4);
static_assert(sizeof(RcParams) == 128);
static_assert(offsetof(RcParams, flags) == 36);
static_assert(offsetof(RcParams, target_quality) == 88);
static_assert(offsetof(RcParams, lookahead_depth) == 90);
static_assert(offsetof(RcParams, multi_pass) == 100);
static_assert(sizeof(ConfigH264Vui) == 112);
static_assert(offsetof(ConfigH264Vui, video_signal_type_present_flag) == 8);
static_assert(offsetof(ConfigH264Vui, colour_matrix) == 32);
static_assert(offsetof(ConfigH264Vui, timing_info_present_flag) == 52);
static_assert(offsetof(ConfigH264Vui, num_unit_in_ticks) == 56);
static_assert(offsetof(ConfigH264Vui, time_scale) == 60);
static_assert(sizeof(ConfigH264) == 1792);
static_assert(offsetof(ConfigH264, idr_period) == 8);
static_assert(offsetof(ConfigH264, vui) == 72);
static_assert(offsetof(ConfigH264, chroma_format_idc) == 192);
static_assert(sizeof(CodecConfig) == 1792);
static_assert(sizeof(Config) == 3584);
static_assert(offsetof(Config, frame_interval_p) == 24);
static_assert(offsetof(Config, rc_params) == 40);
static_assert(offsetof(Config, encode_codec_config) == 168);
static_assert(sizeof(PresetConfig) == 5128);
static_assert(offsetof(PresetConfig, preset_cfg) == 8);
static_assert(sizeof(InitializeParams) == 1808);
static_assert(offsetof(InitializeParams, enable_encode_async) == 60);
static_assert(offsetof(InitializeParams, enable_ptd) == 64);
static_assert(offsetof(InitializeParams, encode_config) == 88);
static_assert(offsetof(InitializeParams, max_encode_width) == 96);
static_assert(offsetof(InitializeParams, tuning_info) == 136);
static_assert(sizeof(CreateBitstreamBuffer) == 776);
static_assert(offsetof(CreateBitstreamBuffer, bitstream_buffer) == 16);
static_assert(sizeof(RegisterResource) == 1536);
static_assert(offsetof(RegisterResource, resource_to_register) == 24);
static_assert(offsetof(RegisterResource, registered_resource) == 32);
static_assert(offsetof(RegisterResource, buffer_format) == 40);
static_assert(sizeof(MapInputResource) == 1544);
static_assert(offsetof(MapInputResource, registered_resource) == 16);
static_assert(offsetof(MapInputResource, mapped_resource) == 24);
static_assert(sizeof(PicParams) == 3360);
static_assert(offsetof(PicParams, input_buffer) == 40);
static_assert(offsetof(PicParams, output_bitstream) == 48);
static_assert(offsetof(PicParams, buffer_fmt) == 64);
static_assert(offsetof(PicParams, picture_type) == 72);
static_assert(sizeof(LockBitstream) == 1544);
static_assert(offsetof(LockBitstream, output_bitstream) == 8);
static_assert(offsetof(LockBitstream, bitstream_size_in_bytes) == 36);
static_assert(offsetof(LockBitstream, output_time_stamp) == 40);
static_assert(offsetof(LockBitstream, bitstream_buffer_ptr) == 56);
static_assert(offsetof(LockBitstream, picture_type) == 64);
static_assert(sizeof(EncodeApiFunctionList) == 2552);
static_assert(offsetof(EncodeApiFunctionList, nv_enc_get_encode_caps) == 64);
static_assert(offsetof(EncodeApiFunctionList, nv_enc_initialize_encoder) == 96);
static_assert(offsetof(EncodeApiFunctionList, nv_enc_create_bitstream_buffer) == 120);
static_assert(offsetof(EncodeApiFunctionList, nv_enc_encode_picture) == 136);
static_assert(offsetof(EncodeApiFunctionList, nv_enc_map_input_resource) == 208);
static_assert(offsetof(EncodeApiFunctionList, nv_enc_destroy_encoder) == 224);
static_assert(offsetof(EncodeApiFunctionList, nv_enc_open_encode_session_ex) == 240);
static_assert(offsetof(EncodeApiFunctionList, nv_enc_register_resource) == 248);
static_assert(offsetof(EncodeApiFunctionList, nv_enc_get_last_error_string) == 304);
static_assert(offsetof(EncodeApiFunctionList, nv_enc_set_io_cuda_streams) == 312);
static_assert(offsetof(EncodeApiFunctionList, nv_enc_get_encode_preset_config_ex) == 320);

}  // namespace abi

struct Api {
  using CuDeviceGetFn = int (*)(int*, int);
  using CuDevicePrimaryCtxRetainFn = int (*)(void**, int);
  using CuDevicePrimaryCtxReleaseFn = int (*)(int);

  bool loaded = false;
  const char* load_error = nullptr;
  CuDeviceGetFn cu_device_get = nullptr;
  CuDevicePrimaryCtxRetainFn cu_ctx_retain = nullptr;
  CuDevicePrimaryCtxReleaseFn cu_ctx_release = nullptr;
  abi::EncodeApiFunctionList fn{};
  bool skip_cuda_ops = false;
};

const Api& system_api() noexcept;
const char* status_fallback_reason(abi::Status status) noexcept;
const char* status_name(abi::Status status) noexcept;

struct SessionConfig {
  int device = 0;
  int width = 0;
  int height = 0;
  double fps = 24.0;
  int fps_num = 0;
  int fps_den = 0;
  engine::VideoEncodeOptions encode{};
};

class Session {
 public:
  static constexpr std::size_t k_bitstream_slots = 4;

  Session() noexcept = default;
  ~Session() noexcept;
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  Session(Session&& other) noexcept;
  Session& operator=(Session&& other) noexcept;

  struct OpenError {
    const char* reason = nullptr;
    std::string detail;
    explicit operator bool() const noexcept { return reason != nullptr; }
  };

  OpenError try_open(const SessionConfig& cfg, const Api* api = nullptr);
  void close() noexcept;
  bool is_open() const noexcept { return encoder_ != nullptr; }

  using PacketFn = void (*)(void* ctx, const engine::EncodedPacket& packet);

  void encode_gpu_rgb(const engine::GpuFrameView& frame, PacketFn on_packet, void* on_packet_ctx);
  void encode_host_rgb(const std::uint8_t* rgb, PacketFn on_packet, void* on_packet_ctx);
  void flush(PacketFn on_packet, void* on_packet_ctx);

 private:
  struct FrameScratch {
    abi::MapInputResource map{};
    abi::PicParams pic{};
    abi::LockBitstream lock{};
  };

  void bind_stream(engine::StreamHandle stream);
  void encode_nv12_surface(engine::StreamHandle stream, PacketFn on_packet, void* on_packet_ctx);
  void drain_bitstream(std::size_t slot, PacketFn on_packet, void* on_packet_ctx);

  const Api* api_ = nullptr;
  int device_ = 0;
  int width_ = 0;
  int height_ = 0;
  int nv12_pitch_bytes_ = 0;
  std::uint64_t frame_index_ = 0;
  bool io_streams_supported_ = true;
  bool stream_bound_ = false;
  engine::StreamHandle bound_stream_ = nullptr;

  int cu_dev_ = -1;
  void* cu_ctx_ = nullptr;
  Arena nv12_arena_;
  Arena host_rgb_arena_;
  gpu::Event nv12_written_;
  bool has_nv12_written_ = false;
  void* encoder_ = nullptr;
  std::array<void*, k_bitstream_slots> bitstreams_{};
  void* registered_ = nullptr;
  std::size_t next_bs_slot_ = 0;
  std::deque<std::size_t> pending_bs_slots_;
  std::unique_ptr<FrameScratch> scratch_;
};

}  // namespace tela::nvenc
