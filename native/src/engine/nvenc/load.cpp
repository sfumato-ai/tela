#include "engine/nvenc/internal.h"

#include "core/os.h"

namespace tela::nvenc {
namespace {

using GetMaxSupportedVersionFn = abi::Status(TELA_NVENC_API*)(std::uint32_t*);
using CreateInstanceFn = abi::Status(TELA_NVENC_API*)(abi::EncodeApiFunctionList*);

Api probe_system_api() noexcept {
  Api api{};

  void* driver_lib = os::load_library(os::cuda_driver_library_name());
  if (!driver_lib) {
    api.load_error = "no_driver";
    return api;
  }
  api.cu_device_get = reinterpret_cast<Api::CuDeviceGetFn>(os::load_symbol(driver_lib, "cuDeviceGet"));
  api.cu_ctx_retain =
      reinterpret_cast<Api::CuDevicePrimaryCtxRetainFn>(os::load_symbol(driver_lib, "cuDevicePrimaryCtxRetain"));
  api.cu_ctx_release =
      reinterpret_cast<Api::CuDevicePrimaryCtxReleaseFn>(os::load_symbol(driver_lib, "cuDevicePrimaryCtxRelease"));
  if (!api.cu_device_get || !api.cu_ctx_retain || !api.cu_ctx_release) {
    api.load_error = "no_driver";
    return api;
  }

  void* nvenc_lib = nullptr;
  for (const char* name : os::nvenc_library_names()) {
    nvenc_lib = os::load_library(name);
    if (nvenc_lib) break;
  }
  if (!nvenc_lib) {
    api.load_error = "no_driver";
    return api;
  }

  auto get_max_ver =
      reinterpret_cast<GetMaxSupportedVersionFn>(os::load_symbol(nvenc_lib, "NvEncodeAPIGetMaxSupportedVersion"));
  auto create_instance =
      reinterpret_cast<CreateInstanceFn>(os::load_symbol(nvenc_lib, "NvEncodeAPICreateInstance"));
  if (!get_max_ver || !create_instance) {
    api.load_error = "missing_symbol";
    return api;
  }

  std::uint32_t max_ver = 0;
  if (get_max_ver(&max_ver) != abi::k_success || max_ver < abi::k_min_driver_version) {
    api.max_supported_version = max_ver;
    api.load_error = "api_version";
    return api;
  }
  api.max_supported_version = max_ver;

  api.fn.version = abi::k_function_list_ver;
  const abi::Status st = create_instance(&api.fn);
  if (st != abi::k_success) {
    api.load_error = (st == abi::k_err_invalid_version) ? "api_version" : status_fallback_reason(st);
    return api;
  }

  if (!api.fn.nv_enc_open_encode_session_ex || !api.fn.nv_enc_get_encode_caps ||
      !api.fn.nv_enc_get_encode_preset_config_ex || !api.fn.nv_enc_initialize_encoder ||
      !api.fn.nv_enc_create_bitstream_buffer || !api.fn.nv_enc_destroy_bitstream_buffer ||
      !api.fn.nv_enc_encode_picture || !api.fn.nv_enc_lock_bitstream || !api.fn.nv_enc_unlock_bitstream ||
      !api.fn.nv_enc_register_resource || !api.fn.nv_enc_unregister_resource ||
      !api.fn.nv_enc_map_input_resource || !api.fn.nv_enc_unmap_input_resource || !api.fn.nv_enc_destroy_encoder) {
    api.load_error = "missing_symbol";
    return api;
  }

  api.loaded = true;
  return api;
}

}  // namespace

const Api& system_api() noexcept {
  static const Api k_api = probe_system_api();
  return k_api;
}

bool is_available(const Api* api) noexcept {
  const Api& resolved = api ? *api : system_api();
  return resolved.loaded;
}

const char* status_fallback_reason(abi::Status status) noexcept {
  switch (status) {
    case abi::k_err_no_encode_device:
    case abi::k_err_unsupported_device:
    case abi::k_err_invalid_encoder_device:
    case abi::k_err_invalid_device:
    case abi::k_err_device_not_exist: return "no_nvenc_silicon";
    case abi::k_err_out_of_memory:
    case abi::k_err_incompatible_client_key: return "session_cap";
    case abi::k_err_invalid_version: return "api_version";
    default: return "nvenc_init_failed";
  }
}

const char* status_name(abi::Status status) noexcept {
  switch (status) {
    case abi::k_success: return "NV_ENC_SUCCESS";
    case abi::k_err_no_encode_device: return "NV_ENC_ERR_NO_ENCODE_DEVICE";
    case abi::k_err_unsupported_device: return "NV_ENC_ERR_UNSUPPORTED_DEVICE";
    case abi::k_err_invalid_encoder_device: return "NV_ENC_ERR_INVALID_ENCODERDEVICE";
    case abi::k_err_invalid_device: return "NV_ENC_ERR_INVALID_DEVICE";
    case abi::k_err_device_not_exist: return "NV_ENC_ERR_DEVICE_NOT_EXIST";
    case abi::k_err_invalid_ptr: return "NV_ENC_ERR_INVALID_PTR";
    case abi::k_err_invalid_param: return "NV_ENC_ERR_INVALID_PARAM";
    case abi::k_err_out_of_memory: return "NV_ENC_ERR_OUT_OF_MEMORY";
    case abi::k_err_unsupported_param: return "NV_ENC_ERR_UNSUPPORTED_PARAM";
    case abi::k_err_invalid_version: return "NV_ENC_ERR_INVALID_VERSION";
    case abi::k_err_need_more_input: return "NV_ENC_ERR_NEED_MORE_INPUT";
    case abi::k_err_generic: return "NV_ENC_ERR_GENERIC";
    case abi::k_err_incompatible_client_key: return "NV_ENC_ERR_INCOMPATIBLE_CLIENT_KEY";
    case abi::k_err_unimplemented: return "NV_ENC_ERR_UNIMPLEMENTED";
    default: return "NV_ENC_ERR_UNKNOWN";
  }
}

}  // namespace tela::nvenc
