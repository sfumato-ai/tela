#pragma once

#include "core/perf.h"
#include "core/ring.h"
#include "gpu/memory_plan.h"

#include <cstddef>
#include <memory>
#include <new>
#include <stdexcept>

namespace tela::gpu {

template <class PinFn, class FallbackFn>
std::unique_ptr<Pinned> pin_or_unpinned_with(std::size_t bytes, const char* note_tag, PinFn&& try_pin_fn,
                                             FallbackFn&& unpinned_fn) {
  if (bytes == 0) throw std::invalid_argument("pin_or_unpinned: size must be nonzero");
  if (std::unique_ptr<Pinned> buf = try_pin_fn(bytes); buf && buf->data()) return buf;
  require_host_memory(bytes, note_tag ? note_tag : "host_pin_fallback");
  if (note_tag) perf::state().note(note_tag, "unpinned_fallback");
  std::unique_ptr<Pinned> fallback = unpinned_fn(bytes);
  if (!fallback || !fallback->data()) throw std::bad_alloc();
  return fallback;
}

inline std::unique_ptr<Pinned> pin_or_unpinned(std::size_t bytes, std::size_t headroom_bytes,
                                               const char* note_tag) {
  return pin_or_unpinned_with(
      bytes, note_tag,
      [&](std::size_t n) { return try_pin(n, headroom_bytes, note_tag); },
      [](std::size_t n) { return Pinned::unpinned(n); });
}

}  // namespace tela::gpu
