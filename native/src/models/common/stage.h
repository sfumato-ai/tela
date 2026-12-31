#pragma once

#include "core/capacity.h"
#include "core/check.h"
#include "core/heap.h"
#include "core/os.h"
#include "core/ring.h"
#include "gpu/memory_plan.h"

#include <cstddef>
#include <cstring>
#include <memory>
#include <string>

namespace tela::model {

inline std::unique_ptr<Pinned> alloc_host_stage(std::size_t bytes, const char* purpose,
                                                const char* pageable_note = "host_pin_pageable") {
  if (bytes == 0) return nullptr;
  gpu::require_host_memory(bytes, purpose);
  auto buf = try_pin(bytes, os::host_pin_headroom_bytes(), pageable_note);
  TELA_CHECK(buf && buf->data() != nullptr,
             std::string(purpose ? purpose : "host stage") + ": failed to allocate host staging buffer");
  std::memset(buf->data(), 0, bytes);
  return buf;
}

}  // namespace tela::model
