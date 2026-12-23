#include "core/vk.h"

#include "core/os.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::vk {
namespace {

constexpr const char* k_validation_layer = "VK_LAYER_KHRONOS_validation";

bool has_extension(std::span<const VkExtensionProperties> exts, const char* name) noexcept {
  for (const auto& e : exts)
    if (std::strcmp(e.extensionName, name) == 0) return true;
  return false;
}

bool has_layer(std::span<const VkLayerProperties> layers, const char* name) noexcept {
  for (const auto& l : layers)
    if (std::strcmp(l.layerName, name) == 0) return true;
  return false;
}

bool env_flag_enabled(const char* name) noexcept {
  const std::string val = os::env_var(name);
  return val == "1" || val == "true" || val == "TRUE" || val == "on" || val == "ON" || val == "yes";
}

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                              VkDebugUtilsMessageTypeFlagsEXT,
                                              const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
  const char* level = "info";
  if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) level = "error";
  else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) level = "warn";
  std::fprintf(stderr, "[tela:vk:%s] %s\n", level, data && data->pMessage ? data->pMessage : "(null)");
  return VK_FALSE;
}

VkInstance create_instance(bool want_validation, bool& validation_active) {
  validation_active = false;
  std::uint32_t layer_count = 0;
  std::vector<VkLayerProperties> layers;
  if (want_validation && vkEnumerateInstanceLayerProperties(&layer_count, nullptr) == VK_SUCCESS && layer_count > 0) {
    layers.resize(layer_count);
    vkEnumerateInstanceLayerProperties(&layer_count, layers.data());
  }

  std::uint32_t ext_count = 0;
  std::vector<VkExtensionProperties> exts;
  if (vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, nullptr) == VK_SUCCESS && ext_count > 0) {
    exts.resize(ext_count);
    vkEnumerateInstanceExtensionProperties(nullptr, &ext_count, exts.data());
  }

  std::vector<const char*> enabled_layers;
  std::vector<const char*> enabled_exts;
  if (want_validation && has_layer(layers, k_validation_layer)) {
    enabled_layers.push_back(k_validation_layer);
    if (has_extension(exts, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
      enabled_exts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    validation_active = true;
  }

  std::uint32_t api_version = VK_API_VERSION_1_1;
  std::uint32_t loader_version = VK_API_VERSION_1_0;
  if (vkEnumerateInstanceVersion(&loader_version) == VK_SUCCESS) {
    if (loader_version >= VK_API_VERSION_1_3) api_version = VK_API_VERSION_1_3;
    else if (loader_version >= VK_API_VERSION_1_2) api_version = VK_API_VERSION_1_2;
  }

  VkApplicationInfo app{};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "tela";
  app.applicationVersion = VK_MAKE_VERSION(0, 5, 26);
  app.pEngineName = "tela-vk";
  app.engineVersion = VK_MAKE_VERSION(0, 5, 26);
  app.apiVersion = api_version;

  VkInstanceCreateInfo ci{};
  ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ci.pApplicationInfo = &app;
  ci.enabledLayerCount = static_cast<std::uint32_t>(enabled_layers.size());
  ci.ppEnabledLayerNames = enabled_layers.empty() ? nullptr : enabled_layers.data();
  ci.enabledExtensionCount = static_cast<std::uint32_t>(enabled_exts.size());
  ci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();

  VkInstance inst = VK_NULL_HANDLE;
  TELA_VK_CHECK(vkCreateInstance(&ci, nullptr, &inst));
  return inst;
}

VkDebugUtilsMessengerEXT create_messenger(VkInstance instance) {
  auto fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
      vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
  if (!fn) return VK_NULL_HANDLE;
  VkDebugUtilsMessengerCreateInfoEXT ci{};
  ci.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
  ci.messageSeverity =
      VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
  ci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                   VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
  ci.pfnUserCallback = debug_callback;
  VkDebugUtilsMessengerEXT msg = VK_NULL_HANDLE;
  if (fn(instance, &ci, nullptr, &msg) != VK_SUCCESS) return VK_NULL_HANDLE;
  return msg;
}

void destroy_messenger(VkInstance instance, VkDebugUtilsMessengerEXT msg) noexcept {
  if (!instance || !msg) return;
  auto fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
      vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
  if (fn) fn(instance, msg, nullptr);
}

std::uint32_t pick_compute_queue_family(VkPhysicalDevice phys) {
  std::uint32_t count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, nullptr);
  if (count == 0) return UINT32_MAX;
  std::vector<VkQueueFamilyProperties> props(count);
  vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, props.data());
  std::uint32_t best = UINT32_MAX;
  for (std::uint32_t i = 0; i < count; ++i) {
    if ((props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) continue;
    if ((props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0) return i;
    if (best == UINT32_MAX) best = i;
  }
  return best;
}

std::vector<VkExtensionProperties> device_extensions(VkPhysicalDevice phys) {
  std::uint32_t count = 0;
  if (vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, nullptr) != VK_SUCCESS || count == 0) return {};
  std::vector<VkExtensionProperties> exts(count);
  vkEnumerateDeviceExtensionProperties(phys, nullptr, &count, exts.data());
  return exts;
}

DeviceInfo query_device_info(VkPhysicalDevice phys, int index, std::uint32_t compute_family) {
  DeviceInfo info;
  info.index = index;
  info.compute_queue_family = compute_family;

  const auto exts = device_extensions(phys);
  info.has_memory_budget = has_extension(exts, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
  info.has_coop_mat = has_extension(exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
  info.has_push_descriptor = has_extension(exts, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);

  VkPhysicalDeviceDriverProperties driver_props{};
  driver_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;

  VkPhysicalDeviceSubgroupProperties subgroup_props{};
  subgroup_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
  subgroup_props.pNext = &driver_props;

  VkPhysicalDeviceProperties2 props2{};
  props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  props2.pNext = &subgroup_props;
  vkGetPhysicalDeviceProperties2(phys, &props2);

  const VkPhysicalDeviceProperties& p = props2.properties;
  info.name = p.deviceName;
  info.driver_name = driver_props.driverName;
  info.driver_info = driver_props.driverInfo;
  info.vendor_id = p.vendorID;
  info.device_id = p.deviceID;
  info.api_version = p.apiVersion;
  info.driver_version = p.driverVersion;
  info.device_type = static_cast<std::uint32_t>(p.deviceType);
  info.is_integrated = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
  info.subgroup_size = subgroup_props.subgroupSize;
  info.max_shared_mem_bytes = p.limits.maxComputeSharedMemorySize;
  info.max_workgroup_invocations = p.limits.maxComputeWorkGroupInvocations;
  info.max_push_constant_bytes = p.limits.maxPushConstantsSize;
  info.min_storage_buffer_align =
      std::max<std::uint32_t>(256u, static_cast<std::uint32_t>(p.limits.minStorageBufferOffsetAlignment));
  info.timestamp_period_ns = p.limits.timestampPeriod;
  {
    std::uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, nullptr);
    if (compute_family < qcount) {
      std::vector<VkQueueFamilyProperties> qprops(qcount);
      vkGetPhysicalDeviceQueueFamilyProperties(phys, &qcount, qprops.data());
      info.timestamp_valid_bits = qprops[compute_family].timestampValidBits;
    }
  }

  VkPhysicalDeviceVulkan12Features feat12{};
  feat12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  VkPhysicalDeviceVulkan13Features feat13{};
  feat13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  feat13.pNext = &feat12;
  VkPhysicalDevice16BitStorageFeatures feat16{};
  feat16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
  feat16.pNext = (p.apiVersion >= VK_API_VERSION_1_3) ? static_cast<void*>(&feat13)
               : (p.apiVersion >= VK_API_VERSION_1_2) ? static_cast<void*>(&feat12)
                                                      : nullptr;
  VkPhysicalDeviceFeatures2 feat2{};
  feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  feat2.pNext = &feat16;
  vkGetPhysicalDeviceFeatures2(phys, &feat2);

  info.has_storage_16bit = (feat16.storageBuffer16BitAccess == VK_TRUE);
  if (p.apiVersion >= VK_API_VERSION_1_2) {
    info.has_fp16 = (feat12.shaderFloat16 == VK_TRUE);
    info.has_int8 = (feat12.shaderInt8 == VK_TRUE);
    info.has_storage_8bit = (feat12.storageBuffer8BitAccess == VK_TRUE);
    info.has_bda = (feat12.bufferDeviceAddress == VK_TRUE);
    info.has_timeline_semaphore = (feat12.timelineSemaphore == VK_TRUE);
  }
  if (p.apiVersion >= VK_API_VERSION_1_3) {
    info.has_sync2 = (feat13.synchronization2 == VK_TRUE);
  }

  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
  budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
  VkPhysicalDeviceMemoryProperties2 mem2{};
  mem2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
  if (info.has_memory_budget) mem2.pNext = &budget;
  vkGetPhysicalDeviceMemoryProperties2(phys, &mem2);

  const VkPhysicalDeviceMemoryProperties& mp = mem2.memoryProperties;
  for (std::uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
    const std::size_t size = static_cast<std::size_t>(mp.memoryHeaps[i].size);
    if ((mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
      info.device_local_bytes += size;
      if (info.has_memory_budget) {
        const std::size_t b = static_cast<std::size_t>(budget.heapBudget[i]);
        const std::size_t u = static_cast<std::size_t>(budget.heapUsage[i]);
        info.vram_total_bytes += b > 0 ? b : size;
        info.vram_free_bytes += b > u ? (b - u) : 0;
      } else {
        info.vram_total_bytes += size;
        info.vram_free_bytes += size;
      }
    } else {
      info.host_visible_bytes += size;
    }
  }
  return info;
}

void probe_coop_mat_caps(VkInstance instance, VkPhysicalDevice phys, DeviceInfo& info) noexcept {
  if (!info.has_coop_mat || !instance || !phys) return;
  auto fn = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
      vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
  if (!fn) return;
  std::uint32_t count = 0;
  if (fn(phys, &count, nullptr) != VK_SUCCESS || count == 0) return;
  std::vector<VkCooperativeMatrixPropertiesKHR> props(count);
  for (auto& pr : props) pr.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
  if (fn(phys, &count, props.data()) != VK_SUCCESS) return;
  for (const auto& pr : props) {
    if (pr.scope != VK_SCOPE_SUBGROUP_KHR || pr.MSize != 16 || pr.NSize != 16 || pr.KSize != 16) continue;
    if (pr.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && pr.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
        pr.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && pr.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
      info.has_coop_mat_fp16 = true;
    }
    if (pr.AType == VK_COMPONENT_TYPE_SINT8_KHR && pr.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
        pr.CType == VK_COMPONENT_TYPE_SINT32_KHR && pr.ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
        pr.saturatingAccumulation == VK_FALSE) {
      info.has_coop_mat_int8 = true;
    }
  }
}

void cmd_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src_stage, VkAccessFlags src_access,
                 VkPipelineStageFlags dst_stage, VkAccessFlags dst_access) noexcept {
  VkMemoryBarrier b{};
  b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  b.srcAccessMask = src_access;
  b.dstAccessMask = dst_access;
  vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 1, &b, 0, nullptr, 0, nullptr);
}

}

const char* result_name(VkResult result) noexcept {
  switch (result) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_NOT_READY: return "VK_NOT_READY";
    case VK_TIMEOUT: return "VK_TIMEOUT";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
    case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
    case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
    case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
    case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
    case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
    case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
    case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
    default: return "VK_ERROR_UNKNOWN";
  }
}

void check_vk(VkResult result, const char* expr, const char* file, int line) {
  if (result == VK_SUCCESS) return;
  throw std::runtime_error(std::format("{}:{}: {}: {} ({})", file, line, expr, result_name(result), int(result)));
}

std::string format_api_version(std::uint32_t version) {
  return std::format("{}.{}.{}", VK_API_VERSION_MAJOR(version), VK_API_VERSION_MINOR(version),
                     VK_API_VERSION_PATCH(version));
}

const char* device_type_name(std::uint32_t device_type) noexcept {
  switch (static_cast<VkPhysicalDeviceType>(device_type)) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
    default: return "other";
  }
}

std::vector<DeviceInfo> enumerate_devices() {
  std::vector<DeviceInfo> out;
  if (!os::has_vulkan_driver()) return out;

  bool validation_active = false;
  VkInstance inst = VK_NULL_HANDLE;
  try {
    inst = create_instance(false, validation_active);
  } catch (...) {
    return out;
  }

  std::uint32_t count = 0;
  if (vkEnumeratePhysicalDevices(inst, &count, nullptr) == VK_SUCCESS && count > 0) {
    std::vector<VkPhysicalDevice> phys(count);
    if (vkEnumeratePhysicalDevices(inst, &count, phys.data()) == VK_SUCCESS) {
      int out_idx = 0;
      for (VkPhysicalDevice p : phys) {
        const std::uint32_t family = pick_compute_queue_family(p);
        if (family == UINT32_MAX) continue;
        DeviceInfo info = query_device_info(p, out_idx++, family);
        probe_coop_mat_caps(inst, p, info);
        out.push_back(std::move(info));
      }
    }
  }
  vkDestroyInstance(inst, nullptr);
  return out;
}

Context::Context(int device_index, bool enable_validation) {
  if (!os::has_vulkan_driver()) throw std::runtime_error("vulkan: loader library not available");
  if (device_index < 0) throw std::invalid_argument("vulkan: device index must be non-negative");

  const bool want_val = enable_validation || env_flag_enabled("TELA_VK_VALIDATION");
  profile_active_ = env_flag_enabled("TELA_VK_PROFILE");
  try {
    instance_ = create_instance(want_val, validation_active_);
    if (validation_active_) messenger_ = create_messenger(instance_);

    std::uint32_t count = 0;
    TELA_VK_CHECK(vkEnumeratePhysicalDevices(instance_, &count, nullptr));
    if (count == 0) throw std::runtime_error("vulkan: no physical devices found");
    std::vector<VkPhysicalDevice> phys(count);
    TELA_VK_CHECK(vkEnumeratePhysicalDevices(instance_, &count, phys.data()));

    int compute_idx = 0;
    std::uint32_t family = UINT32_MAX;
    for (VkPhysicalDevice p : phys) {
      const std::uint32_t f = pick_compute_queue_family(p);
      if (f == UINT32_MAX) continue;
      if (compute_idx == device_index) {
        physical_ = p;
        family = f;
        break;
      }
      ++compute_idx;
    }
    if (physical_ == VK_NULL_HANDLE) {
      throw std::runtime_error(std::format("vulkan: device index {} out of range (found {})", device_index, compute_idx));
    }

    info_ = query_device_info(physical_, device_index, family);
    probe_coop_mat_caps(instance_, physical_, info_);

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    std::vector<const char*> dev_exts;
    if (info_.has_memory_budget) dev_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    const bool enable_push_desc = info_.has_push_descriptor;
    if (enable_push_desc) dev_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);

    const bool enable_fp16 = info_.has_fp16 && info_.has_storage_16bit && info_.api_version >= VK_API_VERSION_1_2;
    const bool enable_cm = info_.has_coop_mat && (info_.has_coop_mat_fp16 || info_.has_coop_mat_int8) && enable_fp16 &&
                           !env_flag_enabled("TELA_VK_NO_COOP_MAT");
    if (enable_cm) dev_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

    VkPhysicalDevice16BitStorageFeatures feat16{};
    feat16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    feat16.storageBuffer16BitAccess = enable_fp16 ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceVulkan12Features feat12{};
    feat12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    feat12.pNext = &feat16;
    feat12.shaderFloat16 = enable_fp16 ? VK_TRUE : VK_FALSE;
    feat12.shaderInt8 = (info_.has_int8 && info_.has_storage_8bit) ? VK_TRUE : VK_FALSE;
    feat12.storageBuffer8BitAccess = info_.has_storage_8bit ? VK_TRUE : VK_FALSE;
    feat12.vulkanMemoryModel = enable_cm ? VK_TRUE : VK_FALSE;
    feat12.vulkanMemoryModelDeviceScope = enable_cm ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR feat_cm{};
    feat_cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    feat_cm.pNext = &feat12;
    feat_cm.cooperativeMatrix = enable_cm ? VK_TRUE : VK_FALSE;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<std::uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();
    if (enable_cm) dci.pNext = &feat_cm;
    else if (enable_fp16) dci.pNext = &feat12;

    TELA_VK_CHECK(vkCreateDevice(physical_, &dci, nullptr, &device_));
    info_.fp16_enabled = enable_fp16;
    info_.coop_mat_enabled = enable_cm;
    if (enable_push_desc) {
      pfn_push_desc_ = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(
          vkGetDeviceProcAddr(device_, "vkCmdPushDescriptorSetKHR"));
      info_.push_descriptor_enabled = (pfn_push_desc_ != nullptr);
    }
    vkGetDeviceQueue(device_, family, 0, &queue_);

    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = family;
    TELA_VK_CHECK(vkCreateCommandPool(device_, &pci, nullptr, &pool_));

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    TELA_VK_CHECK(vkAllocateCommandBuffers(device_, &cbai, &cmd_));

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    TELA_VK_CHECK(vkCreateFence(device_, &fci, nullptr, &fence_));
  } catch (...) {
    reset();
    throw;
  }
}

Context::~Context() noexcept { reset(); }

Context::Context(Context&& other) noexcept
    : instance_(std::exchange(other.instance_, VK_NULL_HANDLE)),
      messenger_(std::exchange(other.messenger_, VK_NULL_HANDLE)),
      physical_(std::exchange(other.physical_, VK_NULL_HANDLE)),
      device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      queue_(std::exchange(other.queue_, VK_NULL_HANDLE)),
      pool_(std::exchange(other.pool_, VK_NULL_HANDLE)),
      cmd_(std::exchange(other.cmd_, VK_NULL_HANDLE)),
      fence_(std::exchange(other.fence_, VK_NULL_HANDLE)),
      pfn_push_desc_(std::exchange(other.pfn_push_desc_, nullptr)),
      upload_staging_(std::exchange(other.upload_staging_, StagingBuf{})),
      readback_staging_(std::exchange(other.readback_staging_, StagingBuf{})),
      upload_cursor_(std::exchange(other.upload_cursor_, 0)),
      upload_batch_depth_(std::exchange(other.upload_batch_depth_, 0)),
      upload_cmd_open_(std::exchange(other.upload_cmd_open_, false)),
      info_(std::move(other.info_)),
      validation_active_(std::exchange(other.validation_active_, false)),
      profile_active_(std::exchange(other.profile_active_, false)),
      cmd_recording_(std::exchange(other.cmd_recording_, false)),
      profile_entries_(std::move(other.profile_entries_)) {}

Context& Context::operator=(Context&& other) noexcept {
  if (this != &other) {
    reset();
    instance_ = std::exchange(other.instance_, VK_NULL_HANDLE);
    messenger_ = std::exchange(other.messenger_, VK_NULL_HANDLE);
    physical_ = std::exchange(other.physical_, VK_NULL_HANDLE);
    device_ = std::exchange(other.device_, VK_NULL_HANDLE);
    queue_ = std::exchange(other.queue_, VK_NULL_HANDLE);
    pool_ = std::exchange(other.pool_, VK_NULL_HANDLE);
    cmd_ = std::exchange(other.cmd_, VK_NULL_HANDLE);
    fence_ = std::exchange(other.fence_, VK_NULL_HANDLE);
    pfn_push_desc_ = std::exchange(other.pfn_push_desc_, nullptr);
    upload_staging_ = std::exchange(other.upload_staging_, StagingBuf{});
    readback_staging_ = std::exchange(other.readback_staging_, StagingBuf{});
    upload_cursor_ = std::exchange(other.upload_cursor_, 0);
    upload_batch_depth_ = std::exchange(other.upload_batch_depth_, 0);
    upload_cmd_open_ = std::exchange(other.upload_cmd_open_, false);
    info_ = std::move(other.info_);
    validation_active_ = std::exchange(other.validation_active_, false);
    profile_active_ = std::exchange(other.profile_active_, false);
    cmd_recording_ = std::exchange(other.cmd_recording_, false);
    profile_entries_ = std::move(other.profile_entries_);
  }
  return *this;
}

Context Context::create(int device_index, bool enable_validation) {
  return Context(device_index, enable_validation);
}

void Context::destroy_staging(StagingBuf& sb) noexcept {
  if (device_ != VK_NULL_HANDLE) {
    if (sb.mapped && sb.memory != VK_NULL_HANDLE) vkUnmapMemory(device_, sb.memory);
    if (sb.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device_, sb.buffer, nullptr);
    if (sb.memory != VK_NULL_HANDLE) vkFreeMemory(device_, sb.memory, nullptr);
  }
  sb = StagingBuf{};
}

void Context::ensure_staging(StagingBuf& sb, std::size_t min_bytes, bool readback) {
  constexpr std::size_t k_min_staging = std::size_t(4) << 20;
  constexpr std::size_t k_max_staging = std::size_t(32) << 20;
  const std::size_t target = std::clamp(std::max(min_bytes, k_min_staging), k_min_staging, k_max_staging);
  if (sb.buffer != VK_NULL_HANDLE && sb.size >= target) return;
  if (sb.buffer != VK_NULL_HANDLE) {
    if (upload_cmd_open_) flush_uploads();
    destroy_staging(sb);
  }
  VkBufferCreateInfo bci{};
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = static_cast<VkDeviceSize>(target);
  bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  try {
    TELA_VK_CHECK(vkCreateBuffer(device_, &bci, nullptr, &sb.buffer));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, sb.buffer, &req);
    const VkMemoryPropertyFlags required =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags preferred =
        readback ? VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : VkMemoryPropertyFlags(0);
    const std::uint32_t mem_type = find_memory_type(req.memoryTypeBits, required, preferred);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_type;
    TELA_VK_CHECK(vkAllocateMemory(device_, &mai, nullptr, &sb.memory));
    TELA_VK_CHECK(vkBindBufferMemory(device_, sb.buffer, sb.memory, 0));
    TELA_VK_CHECK(vkMapMemory(device_, sb.memory, 0, static_cast<VkDeviceSize>(target), 0, &sb.mapped));
    sb.size = target;
  } catch (...) {
    destroy_staging(sb);
    throw;
  }
}

void Context::UploadScope::flush() {
  if (ctx) {
    if (ctx->upload_batch_depth_ > 0) --ctx->upload_batch_depth_;
    if (ctx->upload_batch_depth_ == 0) ctx->flush_uploads();
    ctx = nullptr;
  }
}

void Context::UploadScope::finish_noexcept() noexcept {
  if (!ctx) return;
  try {
    flush();
  } catch (...) {
    if (ctx) {
      ctx->upload_batch_depth_ = 0;
      if (ctx->upload_cmd_open_) {
        ctx->abort_commands();
        ctx->upload_cmd_open_ = false;
        ctx->upload_cursor_ = 0;
      }
      ctx = nullptr;
    }
  }
}

Context::UploadScope Context::batch_uploads() {
  ++upload_batch_depth_;
  return UploadScope(this);
}

void Context::flush_uploads() {
  if (!upload_cmd_open_) return;
  cmd_barrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
              VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                  VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
  upload_cmd_open_ = false;
  upload_cursor_ = 0;
  submit_and_wait();
}

void Context::staged_upload(VkBuffer dst, std::size_t dst_offset, const void* src, std::size_t bytes) {
  if (bytes == 0) return;
  ensure_staging(upload_staging_, bytes, false);
  const auto* src_b = static_cast<const std::byte*>(src);
  std::size_t remaining = bytes;
  std::size_t cur_dst = dst_offset;
  while (remaining > 0) {
    const std::size_t aligned_off = (upload_cursor_ + 15u) & ~std::size_t(15u);
    if (aligned_off >= upload_staging_.size || (upload_batch_depth_ > 0 && remaining <= upload_staging_.size &&
                                                aligned_off + remaining > upload_staging_.size)) {
      flush_uploads();
    }
    const std::size_t off = (upload_cursor_ + 15u) & ~std::size_t(15u);
    const std::size_t chunk = std::min(remaining, upload_staging_.size - off);
    std::memcpy(static_cast<std::byte*>(upload_staging_.mapped) + off, src_b, chunk);
    if (!upload_cmd_open_) {
      if (cmd_recording_) throw std::logic_error("vulkan: staged_upload while command buffer recording");
      TELA_VK_CHECK(vkResetCommandBuffer(cmd_, 0));
      VkCommandBufferBeginInfo bi{};
      bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
      bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      TELA_VK_CHECK(vkBeginCommandBuffer(cmd_, &bi));
      cmd_recording_ = true;
      upload_cmd_open_ = true;
    }
    VkBufferCopy region{};
    region.srcOffset = static_cast<VkDeviceSize>(off);
    region.dstOffset = static_cast<VkDeviceSize>(cur_dst);
    region.size = static_cast<VkDeviceSize>(chunk);
    vkCmdCopyBuffer(cmd_, upload_staging_.buffer, dst, 1, &region);
    upload_cursor_ = off + chunk;
    src_b += chunk;
    cur_dst += chunk;
    remaining -= chunk;
    if (upload_batch_depth_ == 0 || remaining > 0) {
      flush_uploads();
    }
  }
}

void Context::staged_download(VkBuffer src, std::size_t src_offset, void* dst, std::size_t bytes) {
  if (bytes == 0) return;
  if (upload_cmd_open_) flush_uploads();
  ensure_staging(readback_staging_, bytes, true);
  auto* dst_b = static_cast<std::byte*>(dst);
  std::size_t remaining = bytes;
  std::size_t cur_src = src_offset;
  while (remaining > 0) {
    const std::size_t chunk = std::min(remaining, readback_staging_.size);
    run_commands([&](VkCommandBuffer cmd) {
      VkBufferCopy region{};
      region.srcOffset = static_cast<VkDeviceSize>(cur_src);
      region.dstOffset = 0;
      region.size = static_cast<VkDeviceSize>(chunk);
      vkCmdCopyBuffer(cmd, src, readback_staging_.buffer, 1, &region);
      cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                  VK_ACCESS_HOST_READ_BIT);
    });
    std::memcpy(dst_b, readback_staging_.mapped, chunk);
    dst_b += chunk;
    cur_src += chunk;
    remaining -= chunk;
  }
}

void Context::record_profile_sample(std::string_view label, double ms) noexcept {
  if (!profile_active_) return;
  for (auto& e : profile_entries_) {
    if (e.label == label) {
      e.total_ms += ms;
      ++e.calls;
      return;
    }
  }
  try {
    profile_entries_.push_back({std::string(label), ms, 1});
  } catch (...) {
  }
}

void Context::dump_profile(std::string_view header) noexcept {
  if (!profile_active_ || profile_entries_.empty()) return;
  std::vector<ProfileEntry> sorted = profile_entries_;
  std::sort(sorted.begin(), sorted.end(),
            [](const ProfileEntry& a, const ProfileEntry& b) { return a.total_ms > b.total_ms; });
  double total = 0.0;
  for (const auto& e : sorted) total += e.total_ms;
  std::fprintf(stderr, "[tela:vk:profile] %.*s (total=%.2f ms)\n", int(header.size()), header.data(), total);
  for (const auto& e : sorted) {
    const double pct = total > 0.0 ? (100.0 * e.total_ms / total) : 0.0;
    std::fprintf(stderr, "  %-28s %8.2f ms (%5.1f%%, %llu calls)\n", e.label.c_str(), e.total_ms, pct,
                 static_cast<unsigned long long>(e.calls));
  }
  profile_entries_.clear();
}

void Context::reset() noexcept {
  if (profile_active_ && !profile_entries_.empty()) dump_profile("context");
  if (device_ != VK_NULL_HANDLE) {
    if (upload_cmd_open_) {
      abort_commands();
      upload_cmd_open_ = false;
      upload_cursor_ = 0;
    }
    (void)vkDeviceWaitIdle(device_);
    destroy_staging(upload_staging_);
    destroy_staging(readback_staging_);
    if (fence_ != VK_NULL_HANDLE) vkDestroyFence(device_, fence_, nullptr);
    if (pool_ != VK_NULL_HANDLE) vkDestroyCommandPool(device_, pool_, nullptr);
    vkDestroyDevice(device_, nullptr);
  }
  if (messenger_ != VK_NULL_HANDLE) destroy_messenger(instance_, messenger_);
  if (instance_ != VK_NULL_HANDLE) vkDestroyInstance(instance_, nullptr);
  instance_ = VK_NULL_HANDLE;
  messenger_ = VK_NULL_HANDLE;
  physical_ = VK_NULL_HANDLE;
  device_ = VK_NULL_HANDLE;
  queue_ = VK_NULL_HANDLE;
  pool_ = VK_NULL_HANDLE;
  cmd_ = VK_NULL_HANDLE;
  fence_ = VK_NULL_HANDLE;
  pfn_push_desc_ = nullptr;
  upload_cursor_ = 0;
  upload_batch_depth_ = 0;
  upload_cmd_open_ = false;
  validation_active_ = false;
  profile_active_ = false;
  cmd_recording_ = false;
  profile_entries_.clear();
}

std::uint32_t Context::find_memory_type(std::uint32_t type_bits, VkMemoryPropertyFlags required,
                                        VkMemoryPropertyFlags preferred) const {
  VkPhysicalDeviceMemoryProperties mp{};
  vkGetPhysicalDeviceMemoryProperties(physical_, &mp);
  std::uint32_t fallback = UINT32_MAX;
  for (std::uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
    if ((type_bits & (1u << i)) == 0) continue;
    const VkMemoryPropertyFlags flags = mp.memoryTypes[i].propertyFlags;
    if ((flags & required) != required) continue;
    if ((flags & preferred) == preferred) return i;
    if (fallback == UINT32_MAX) fallback = i;
  }
  if (fallback != UINT32_MAX) return fallback;
  throw std::runtime_error("vulkan: no suitable memory type found");
}

MemoryInfo Context::memory_info() const noexcept {
  MemoryInfo out;
  if (physical_ == VK_NULL_HANDLE) return out;
  VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
  budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
  VkPhysicalDeviceMemoryProperties2 mem2{};
  mem2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
  if (info_.has_memory_budget) {
    mem2.pNext = &budget;
    out.has_budget_ext = true;
  }
  vkGetPhysicalDeviceMemoryProperties2(physical_, &mem2);
  const VkPhysicalDeviceMemoryProperties& mp = mem2.memoryProperties;
  for (std::uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
    if ((mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0) continue;
    const std::size_t size = static_cast<std::size_t>(mp.memoryHeaps[i].size);
    if (info_.has_memory_budget) {
      const std::size_t b = static_cast<std::size_t>(budget.heapBudget[i]);
      const std::size_t u = static_cast<std::size_t>(budget.heapUsage[i]);
      out.total_bytes += b > 0 ? b : size;
      out.used_bytes += u;
      out.free_bytes += b > u ? (b - u) : 0;
    } else {
      out.total_bytes += size;
      out.free_bytes += size;
    }
  }
  return out;
}

void Context::begin_commands() {
  if (!valid()) throw std::logic_error("vulkan: begin_commands on empty context");
  if (upload_cmd_open_) flush_uploads();
  if (cmd_recording_) throw std::logic_error("vulkan: command buffer already recording");
  TELA_VK_CHECK(vkResetCommandBuffer(cmd_, 0));
  VkCommandBufferBeginInfo bi{};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  TELA_VK_CHECK(vkBeginCommandBuffer(cmd_, &bi));
  cmd_recording_ = true;
}

void Context::compute_barrier() {
  cmd_barrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

void Context::transfer_to_compute_barrier() {
  cmd_barrier(cmd_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

void Context::compute_to_transfer_barrier() {
  cmd_barrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
              VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
}

void Context::compute_to_host_barrier() {
  cmd_barrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
              VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
}

void Context::abort_commands() noexcept {
  if (!cmd_recording_) return;
  (void)vkEndCommandBuffer(cmd_);
  cmd_recording_ = false;
}

void Context::submit_and_wait() {
  if (!cmd_recording_) throw std::logic_error("vulkan: submit_and_wait without begin_commands");
  TELA_VK_CHECK(vkEndCommandBuffer(cmd_));
  cmd_recording_ = false;
  TELA_VK_CHECK(vkResetFences(device_, 1, &fence_));

  VkSubmitInfo si{};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd_;
  TELA_VK_CHECK(vkQueueSubmit(queue_, 1, &si, fence_));
  TELA_VK_CHECK(vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX));
}

Buffer::Buffer(Context& ctx, std::size_t bytes, MemoryUsage usage) : usage_(usage) {
  if (bytes == 0) return;
  if (!ctx.valid()) throw std::logic_error("vulkan: Buffer created on empty context");
  device_ = ctx.device();
  size_bytes_ = bytes;

  VkBufferCreateInfo bci{};
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = static_cast<VkDeviceSize>(bytes);
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

  try {
    TELA_VK_CHECK(vkCreateBuffer(device_, &bci, nullptr, &buffer_));
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, buffer_, &req);

    VkMemoryPropertyFlags required = 0;
    VkMemoryPropertyFlags preferred = 0;
    switch (usage) {
      case MemoryUsage::device_local:
        required = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        break;
      case MemoryUsage::host_upload:
        required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        break;
      case MemoryUsage::host_readback:
        required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        preferred = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        break;
      case MemoryUsage::unified:
        required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        preferred = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        break;
    }

    const std::uint32_t mem_type = ctx.find_memory_type(req.memoryTypeBits, required, preferred);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_type;
    TELA_VK_CHECK(vkAllocateMemory(device_, &mai, nullptr, &memory_));
    TELA_VK_CHECK(vkBindBufferMemory(device_, buffer_, memory_, 0));

    if (usage != MemoryUsage::device_local) {
      TELA_VK_CHECK(vkMapMemory(device_, memory_, 0, static_cast<VkDeviceSize>(bytes), 0, &mapped_));
      host_coherent_ = true;
    }
  } catch (...) {
    reset();
    throw;
  }
}

Buffer::~Buffer() noexcept { reset(); }

Buffer::Buffer(Buffer&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      buffer_(std::exchange(other.buffer_, VK_NULL_HANDLE)),
      memory_(std::exchange(other.memory_, VK_NULL_HANDLE)),
      mapped_(std::exchange(other.mapped_, nullptr)),
      size_bytes_(std::exchange(other.size_bytes_, 0)),
      usage_(other.usage_),
      host_coherent_(std::exchange(other.host_coherent_, false)) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
  if (this != &other) {
    reset();
    device_ = std::exchange(other.device_, VK_NULL_HANDLE);
    buffer_ = std::exchange(other.buffer_, VK_NULL_HANDLE);
    memory_ = std::exchange(other.memory_, VK_NULL_HANDLE);
    mapped_ = std::exchange(other.mapped_, nullptr);
    size_bytes_ = std::exchange(other.size_bytes_, 0);
    usage_ = other.usage_;
    host_coherent_ = std::exchange(other.host_coherent_, false);
  }
  return *this;
}

void Buffer::reset() noexcept {
  if (device_ != VK_NULL_HANDLE) {
    if (mapped_ != nullptr && memory_ != VK_NULL_HANDLE) vkUnmapMemory(device_, memory_);
    if (buffer_ != VK_NULL_HANDLE) vkDestroyBuffer(device_, buffer_, nullptr);
    if (memory_ != VK_NULL_HANDLE) vkFreeMemory(device_, memory_, nullptr);
  }
  device_ = VK_NULL_HANDLE;
  buffer_ = VK_NULL_HANDLE;
  memory_ = VK_NULL_HANDLE;
  mapped_ = nullptr;
  size_bytes_ = 0;
  host_coherent_ = false;
}

void Buffer::upload(Context& ctx, const void* src, std::size_t bytes, std::size_t dst_offset) {
  if (bytes == 0) return;
  if (!src) throw std::invalid_argument("vulkan: Buffer::upload null source");
  if (dst_offset > size_bytes_ || bytes > size_bytes_ - dst_offset)
    throw std::out_of_range("vulkan: Buffer::upload out of bounds");
  if (mapped_ != nullptr) {
    std::memcpy(static_cast<std::byte*>(mapped_) + dst_offset, src, bytes);
    return;
  }
  ctx.staged_upload(buffer_, dst_offset, src, bytes);
}

void Buffer::download(Context& ctx, void* dst, std::size_t bytes, std::size_t src_offset) const {
  if (bytes == 0) return;
  if (!dst) throw std::invalid_argument("vulkan: Buffer::download null destination");
  if (src_offset > size_bytes_ || bytes > size_bytes_ - src_offset)
    throw std::out_of_range("vulkan: Buffer::download out of bounds");
  if (mapped_ != nullptr) {
    ctx.flush_uploads();
    std::memcpy(dst, static_cast<const std::byte*>(mapped_) + src_offset, bytes);
    return;
  }
  ctx.staged_download(buffer_, src_offset, dst, bytes);
}

void Buffer::copy_from(Context& ctx, const Buffer& src, std::size_t bytes, std::size_t dst_offset,
                       std::size_t src_offset) {
  if (bytes == 0) return;
  if (dst_offset > size_bytes_ || bytes > size_bytes_ - dst_offset)
    throw std::out_of_range("vulkan: Buffer::copy_from destination out of bounds");
  if (src_offset > src.size_bytes_ || bytes > src.size_bytes_ - src_offset)
    throw std::out_of_range("vulkan: Buffer::copy_from source out of bounds");
  ctx.run_commands([&](VkCommandBuffer cmd) {
    VkBufferCopy region{};
    region.srcOffset = static_cast<VkDeviceSize>(src_offset);
    region.dstOffset = static_cast<VkDeviceSize>(dst_offset);
    region.size = static_cast<VkDeviceSize>(bytes);
    vkCmdCopyBuffer(cmd, src.handle(), buffer_, 1, &region);
    cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  });
}

void Buffer::fill_zero(Context& ctx, std::size_t bytes, std::size_t offset) {
  const std::size_t len = bytes == 0 ? (size_bytes_ - offset) : bytes;
  if (len == 0) return;
  if (offset > size_bytes_ || len > size_bytes_ - offset)
    throw std::out_of_range("vulkan: Buffer::fill_zero out of bounds");
  if (mapped_ != nullptr) {
    std::memset(static_cast<std::byte*>(mapped_) + offset, 0, len);
    return;
  }
  if ((offset & 3u) != 0 || (len & 3u) != 0) {
    const std::vector<std::uint8_t> zeros(len, 0u);
    upload(ctx, zeros.data(), len, offset);
    return;
  }
  ctx.run_commands([&](VkCommandBuffer cmd) {
    vkCmdFillBuffer(cmd, buffer_, static_cast<VkDeviceSize>(offset), static_cast<VkDeviceSize>(len), 0u);
    cmd_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  });
}

ComputePipeline::ComputePipeline(Context& ctx, std::span<const std::uint32_t> spirv_words,
                                 std::uint32_t storage_buffer_count, std::uint32_t push_constant_bytes,
                                 std::string_view entry, std::uint32_t max_sets, std::uint32_t spec_local_x)
    : device_(ctx.device()),
      pfn_push_desc_(ctx.cmd_push_descriptor_set()),
      binding_count_(storage_buffer_count),
      push_bytes_(push_constant_bytes),
      use_push_desc_(ctx.info().push_descriptor_enabled && pfn_push_desc_ != nullptr && storage_buffer_count > 0 &&
                     storage_buffer_count <= 16u) {
  if (!ctx.valid()) throw std::logic_error("vulkan: ComputePipeline created on empty context");
  if (spirv_words.empty()) throw std::invalid_argument("vulkan: empty SPIR-V module");
  if (max_sets == 0) throw std::invalid_argument("vulkan: max_sets must be positive");
  if (push_constant_bytes > ctx.info().max_push_constant_bytes) {
    throw std::invalid_argument("vulkan: push constant size exceeds device limit");
  }

  try {
    std::vector<VkDescriptorSetLayoutBinding> bindings(storage_buffer_count);
    for (std::uint32_t i = 0; i < storage_buffer_count; ++i) {
      bindings[i].binding = i;
      bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i].descriptorCount = 1;
      bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.flags = use_push_desc_ ? VkDescriptorSetLayoutCreateFlags(VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR)
                                 : VkDescriptorSetLayoutCreateFlags(0);
    dslci.bindingCount = storage_buffer_count;
    dslci.pBindings = bindings.empty() ? nullptr : bindings.data();
    TELA_VK_CHECK(vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &set_layout_));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_constant_bytes;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &set_layout_;
    plci.pushConstantRangeCount = push_constant_bytes > 0 ? 1u : 0u;
    plci.pPushConstantRanges = push_constant_bytes > 0 ? &pcr : nullptr;
    TELA_VK_CHECK(vkCreatePipelineLayout(device_, &plci, nullptr, &layout_));

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spirv_words.size() * sizeof(std::uint32_t);
    smci.pCode = spirv_words.data();
    TELA_VK_CHECK(vkCreateShaderModule(device_, &smci, nullptr, &shader_));

    VkSpecializationMapEntry spec_entry{0u, 0u, sizeof(std::uint32_t)};
    VkSpecializationInfo spec_info{};
    spec_info.mapEntryCount = 1u;
    spec_info.pMapEntries = &spec_entry;
    spec_info.dataSize = sizeof(std::uint32_t);
    spec_info.pData = &spec_local_x;

    const std::string entry_name(entry);
    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = shader_;
    cpci.stage.pName = entry_name.c_str();
    if (spec_local_x > 0u) cpci.stage.pSpecializationInfo = &spec_info;
    cpci.layout = layout_;
    TELA_VK_CHECK(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline_));

    slab_sets_ = max_sets;
    if (storage_buffer_count > 0 && !use_push_desc_) allocate_descriptor_slab(max_sets);
  } catch (...) {
    reset();
    throw;
  }
}

void ComputePipeline::allocate_descriptor_slab(std::uint32_t count) {
  VkDescriptorPoolSize ps{};
  ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  ps.descriptorCount = binding_count_ * count;

  VkDescriptorPoolCreateInfo dpci{};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = count;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &ps;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  TELA_VK_CHECK(vkCreateDescriptorPool(device_, &dpci, nullptr, &pool));
  desc_pools_.push_back(pool);

  std::vector<VkDescriptorSetLayout> layouts(count, set_layout_);
  VkDescriptorSetAllocateInfo dsai{};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = pool;
  dsai.descriptorSetCount = count;
  dsai.pSetLayouts = layouts.data();
  std::vector<VkDescriptorSet> new_sets(count, VK_NULL_HANDLE);
  TELA_VK_CHECK(vkAllocateDescriptorSets(device_, &dsai, new_sets.data()));
  sets_.insert(sets_.end(), new_sets.begin(), new_sets.end());
}

ComputePipeline::~ComputePipeline() noexcept { reset(); }

ComputePipeline::ComputePipeline(ComputePipeline&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      pfn_push_desc_(std::exchange(other.pfn_push_desc_, nullptr)),
      set_layout_(std::exchange(other.set_layout_, VK_NULL_HANDLE)),
      layout_(std::exchange(other.layout_, VK_NULL_HANDLE)),
      shader_(std::exchange(other.shader_, VK_NULL_HANDLE)),
      pipeline_(std::exchange(other.pipeline_, VK_NULL_HANDLE)),
      desc_pools_(std::move(other.desc_pools_)),
      sets_(std::move(other.sets_)),
      slab_sets_(std::exchange(other.slab_sets_, 64)),
      next_set_(std::exchange(other.next_set_, 0)),
      binding_count_(std::exchange(other.binding_count_, 0)),
      push_bytes_(std::exchange(other.push_bytes_, 0)),
      use_push_desc_(std::exchange(other.use_push_desc_, false)) {}

ComputePipeline& ComputePipeline::operator=(ComputePipeline&& other) noexcept {
  if (this != &other) {
    reset();
    device_ = std::exchange(other.device_, VK_NULL_HANDLE);
    pfn_push_desc_ = std::exchange(other.pfn_push_desc_, nullptr);
    set_layout_ = std::exchange(other.set_layout_, VK_NULL_HANDLE);
    layout_ = std::exchange(other.layout_, VK_NULL_HANDLE);
    shader_ = std::exchange(other.shader_, VK_NULL_HANDLE);
    pipeline_ = std::exchange(other.pipeline_, VK_NULL_HANDLE);
    desc_pools_ = std::move(other.desc_pools_);
    sets_ = std::move(other.sets_);
    slab_sets_ = std::exchange(other.slab_sets_, 64);
    next_set_ = std::exchange(other.next_set_, 0);
    binding_count_ = std::exchange(other.binding_count_, 0);
    push_bytes_ = std::exchange(other.push_bytes_, 0);
    use_push_desc_ = std::exchange(other.use_push_desc_, false);
  }
  return *this;
}

void ComputePipeline::reset() noexcept {
  if (device_ != VK_NULL_HANDLE) {
    for (VkDescriptorPool p : desc_pools_) {
      if (p != VK_NULL_HANDLE) vkDestroyDescriptorPool(device_, p, nullptr);
    }
    if (pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(device_, pipeline_, nullptr);
    if (shader_ != VK_NULL_HANDLE) vkDestroyShaderModule(device_, shader_, nullptr);
    if (layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, layout_, nullptr);
    if (set_layout_ != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device_, set_layout_, nullptr);
  }
  device_ = VK_NULL_HANDLE;
  pfn_push_desc_ = nullptr;
  set_layout_ = VK_NULL_HANDLE;
  layout_ = VK_NULL_HANDLE;
  shader_ = VK_NULL_HANDLE;
  pipeline_ = VK_NULL_HANDLE;
  desc_pools_.clear();
  sets_.clear();
  slab_sets_ = 64;
  next_set_ = 0;
  binding_count_ = 0;
  push_bytes_ = 0;
  use_push_desc_ = false;
}

void ComputePipeline::reset_descriptors() { next_set_ = 0; }

VkDescriptorSet ComputePipeline::write_descriptors(std::span<const BufferBinding> bindings) {
  if (bindings.size() != binding_count_) {
    throw std::invalid_argument(std::format("vulkan: expected {} buffer bindings, got {}", binding_count_,
                                            bindings.size()));
  }
  if (binding_count_ == 0) return VK_NULL_HANDLE;
  if (next_set_ >= sets_.size()) {
    allocate_descriptor_slab(std::max<std::uint32_t>(slab_sets_, 64u));
  }
  const VkDescriptorSet set = sets_[next_set_++];
  std::array<VkDescriptorBufferInfo, 16> stack_infos{};
  std::array<VkWriteDescriptorSet, 16> stack_writes{};
  std::vector<VkDescriptorBufferInfo> heap_infos;
  std::vector<VkWriteDescriptorSet> heap_writes;
  VkDescriptorBufferInfo* buf_infos = stack_infos.data();
  VkWriteDescriptorSet* writes = stack_writes.data();
  if (binding_count_ > 16u) {
    heap_infos.resize(binding_count_);
    heap_writes.resize(binding_count_);
    buf_infos = heap_infos.data();
    writes = heap_writes.data();
  }
  for (std::uint32_t i = 0; i < binding_count_; ++i) {
    if (!bindings[i].buffer || !bindings[i].buffer->valid()) {
      throw std::invalid_argument(std::format("vulkan: null buffer at binding {}", i));
    }
    buf_infos[i].buffer = bindings[i].buffer->handle();
    buf_infos[i].offset = static_cast<VkDeviceSize>(bindings[i].offset);
    buf_infos[i].range = static_cast<VkDeviceSize>(bindings[i].range);
    writes[i] = {};
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = set;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &buf_infos[i];
  }
  vkUpdateDescriptorSets(device_, binding_count_, writes, 0, nullptr);
  return set;
}

void ComputePipeline::record_dispatch(VkCommandBuffer cmd, std::span<const BufferBinding> bindings,
                                      std::uint32_t group_x, std::uint32_t group_y, std::uint32_t group_z,
                                      const void* push_data, std::uint32_t push_bytes) {
  if (push_bytes > push_bytes_) {
    throw std::invalid_argument("vulkan: push constant payload exceeds pipeline layout");
  }
  if (push_bytes > 0 && !push_data) {
    throw std::invalid_argument("vulkan: null push constant data");
  }
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
  if (binding_count_ > 0) {
    if (use_push_desc_) {
      if (bindings.size() != binding_count_) {
        throw std::invalid_argument(std::format("vulkan: expected {} buffer bindings, got {}", binding_count_,
                                                bindings.size()));
      }
      std::array<VkDescriptorBufferInfo, 16> buf_infos{};
      std::array<VkWriteDescriptorSet, 16> writes{};
      for (std::uint32_t i = 0; i < binding_count_; ++i) {
        if (!bindings[i].buffer || !bindings[i].buffer->valid()) {
          throw std::invalid_argument(std::format("vulkan: null buffer at binding {}", i));
        }
        buf_infos[i].buffer = bindings[i].buffer->handle();
        buf_infos[i].offset = static_cast<VkDeviceSize>(bindings[i].offset);
        buf_infos[i].range = static_cast<VkDeviceSize>(bindings[i].range);
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &buf_infos[i];
      }
      pfn_push_desc_(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, binding_count_, writes.data());
    } else {
      const VkDescriptorSet set = write_descriptors(bindings);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
    }
  }
  if (push_bytes > 0) {
    vkCmdPushConstants(cmd, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
  }
  vkCmdDispatch(cmd, group_x, group_y, group_z);
}

void ComputePipeline::dispatch(Context& ctx, std::span<const BufferBinding> bindings, std::uint32_t group_x,
                               std::uint32_t group_y, std::uint32_t group_z, const void* push_data,
                               std::uint32_t push_bytes) {
  if (next_set_ >= sets_.size()) reset_descriptors();
  ctx.run_commands([&](VkCommandBuffer cmd) {
    record_dispatch(cmd, bindings, group_x, group_y, group_z, push_data, push_bytes);
    cmd_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                    VK_ACCESS_SHADER_WRITE_BIT);
  });
  reset_descriptors();
}

Arena::Arena(Context& ctx, std::size_t bytes, MemoryUsage usage) { resize(ctx, bytes, usage); }

void Arena::resize(Context& ctx, std::size_t bytes, MemoryUsage usage) {
  offset_ = 0;
  align_ = ctx.valid() ? static_cast<std::size_t>(ctx.info().min_storage_buffer_align) : 256u;
  if (bytes == 0) {
    buffer_.reset();
    return;
  }
  if (buffer_.valid() && buffer_.size_bytes() == bytes && buffer_.usage() == usage) return;
  buffer_ = Buffer(ctx, bytes, usage);
}

void Arena::release() noexcept {
  buffer_.reset();
  offset_ = 0;
}

void Arena::rewind(std::size_t offset) {
  if (offset > offset_) throw std::logic_error("vulkan: Arena::rewind past current offset");
  offset_ = offset;
}

BufferBinding Arena::alloc(std::size_t bytes) {
  if (!buffer_.valid()) throw std::logic_error("vulkan: Arena::alloc on empty arena");
  if (bytes == 0) return {&buffer_, 0, 0};
  const std::size_t mask = align_ - 1u;
  const std::size_t at = (offset_ + mask) & ~mask;
  if (bytes > buffer_.size_bytes() || at > buffer_.size_bytes() - bytes) {
    throw std::runtime_error(std::format("vulkan: Arena overflow (need {} bytes at {}, capacity {})", bytes, at,
                                         buffer_.size_bytes()));
  }
  offset_ = at + bytes;
  return {&buffer_, at, bytes};
}

Timer::Timer(Context& ctx)
    : device_(ctx.device()),
      period_ns_(ctx.info().timestamp_period_ns),
      valid_bits_(ctx.info().timestamp_valid_bits > 0 && ctx.info().timestamp_period_ns > 0.0f) {
  if (!ctx.valid() || !valid_bits_) {
    device_ = VK_NULL_HANDLE;
    return;
  }
  VkQueryPoolCreateInfo qci{};
  qci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
  qci.queryCount = 2;
  TELA_VK_CHECK(vkCreateQueryPool(device_, &qci, nullptr, &pool_));
}

Timer::~Timer() noexcept { reset(); }

Timer::Timer(Timer&& other) noexcept
    : device_(std::exchange(other.device_, VK_NULL_HANDLE)),
      pool_(std::exchange(other.pool_, VK_NULL_HANDLE)),
      period_ns_(std::exchange(other.period_ns_, 0.0f)),
      valid_bits_(std::exchange(other.valid_bits_, false)) {}

Timer& Timer::operator=(Timer&& other) noexcept {
  if (this != &other) {
    reset();
    device_ = std::exchange(other.device_, VK_NULL_HANDLE);
    pool_ = std::exchange(other.pool_, VK_NULL_HANDLE);
    period_ns_ = std::exchange(other.period_ns_, 0.0f);
    valid_bits_ = std::exchange(other.valid_bits_, false);
  }
  return *this;
}

void Timer::reset() noexcept {
  if (device_ != VK_NULL_HANDLE && pool_ != VK_NULL_HANDLE) vkDestroyQueryPool(device_, pool_, nullptr);
  device_ = VK_NULL_HANDLE;
  pool_ = VK_NULL_HANDLE;
  period_ns_ = 0.0f;
  valid_bits_ = false;
}

void Timer::begin(VkCommandBuffer cmd) {
  if (pool_ == VK_NULL_HANDLE) return;
  vkCmdResetQueryPool(cmd, pool_, 0, 2);
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool_, 0);
}

void Timer::end(VkCommandBuffer cmd) {
  if (pool_ == VK_NULL_HANDLE) return;
  vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool_, 1);
}

double Timer::elapsed_ms() const {
  if (pool_ == VK_NULL_HANDLE) return 0.0;
  std::uint64_t stamps[2] = {0, 0};
  TELA_VK_CHECK(vkGetQueryPoolResults(device_, pool_, 0, 2, sizeof(stamps), stamps, sizeof(std::uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  if (stamps[1] < stamps[0]) return 0.0;
  return double(stamps[1] - stamps[0]) * double(period_ns_) * 1e-6;
}

Batch::Batch(Context& ctx, Timer* timer) : ctx_(ctx), timer_(timer) {
  ctx_.begin_commands();
  if (timer_ && timer_->valid()) timer_->begin(ctx_.command_buffer());
  active_ = true;
}

Batch::~Batch() noexcept {
  if (active_) {
    active_ = false;
    ctx_.abort_commands();
    finish_tracks();
  }
}

void Batch::barrier() {
  if (!active_) throw std::logic_error("vulkan: Batch::barrier after submit");
  ctx_.compute_barrier();
}

void Batch::compute_to_transfer_barrier() {
  if (!active_) throw std::logic_error("vulkan: Batch::compute_to_transfer_barrier after submit");
  cmd_barrier(ctx_.command_buffer(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
              VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
}

void Batch::transfer_to_compute_barrier() {
  if (!active_) throw std::logic_error("vulkan: Batch::transfer_to_compute_barrier after submit");
  cmd_barrier(ctx_.command_buffer(), VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

void Batch::copy_buffer_raw(BufferBinding src, BufferBinding dst, std::size_t bytes) {
  if (!active_) throw std::logic_error("vulkan: Batch::copy_buffer_raw after submit");
  if (bytes == 0) return;
  if (!src.buffer || !src.buffer->valid() || !dst.buffer || !dst.buffer->valid()) {
    throw std::invalid_argument("vulkan: Batch::copy_buffer_raw null buffer");
  }
  VkBufferCopy region{};
  region.srcOffset = static_cast<VkDeviceSize>(src.offset);
  region.dstOffset = static_cast<VkDeviceSize>(dst.offset);
  region.size = static_cast<VkDeviceSize>(bytes);
  vkCmdCopyBuffer(ctx_.command_buffer(), src.buffer->handle(), dst.buffer->handle(), 1, &region);
}

void Batch::fill_zero(BufferBinding dst, std::size_t bytes) {
  if (!active_) throw std::logic_error("vulkan: Batch::fill_zero after submit");
  if (bytes == 0) return;
  if (!dst.buffer || !dst.buffer->valid()) throw std::invalid_argument("vulkan: Batch::fill_zero null buffer");
  vkCmdFillBuffer(ctx_.command_buffer(), dst.buffer->handle(), static_cast<VkDeviceSize>(dst.offset),
                  static_cast<VkDeviceSize>(bytes), 0u);
}

void Batch::copy_buffer(BufferBinding src, BufferBinding dst, std::size_t bytes) {
  if (!active_) throw std::logic_error("vulkan: Batch::copy_buffer after submit");
  if (bytes == 0) return;
  compute_to_transfer_barrier();
  copy_buffer_raw(src, dst, bytes);
  transfer_to_compute_barrier();
}

void Batch::track(ComputePipeline* pipeline) {
  if (!pipeline) return;
  for (ComputePipeline* p : tracked_)
    if (p == pipeline) return;
  tracked_.push_back(pipeline);
}

void Batch::finish_tracks() noexcept {
  for (ComputePipeline* p : tracked_) p->reset_descriptors();
  tracked_.clear();
}

void Batch::submit() {
  if (!active_) return;
  if (timer_ && timer_->valid()) timer_->end(ctx_.command_buffer());
  cmd_barrier(ctx_.command_buffer(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
              VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_ACCESS_HOST_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                  VK_ACCESS_SHADER_WRITE_BIT);
  active_ = false;
  try {
    ctx_.submit_and_wait();
  } catch (...) {
    finish_tracks();
    throw;
  }
  finish_tracks();
}

}
