#pragma once

#include "core/os.h"

#include <cstddef>
#include <initializer_list>

namespace tela::models::h3 {

enum class Reclaim { scratch, text, codecs, dit };

template <class Probe, class Release>
os::HostMemInfo recover_host_ram(std::size_t need, Probe probe, Release release) {
  auto mem = probe();
  if (need > os::host_alloc_headroom_bytes({mem.total_bytes, mem.total_bytes, mem.total_bytes, 0}))
    return mem;
  for (const auto step : {Reclaim::scratch, Reclaim::text, Reclaim::codecs, Reclaim::dit}) {
    if (need <= os::host_alloc_headroom_bytes(mem)) break;
    release(step);
    mem = probe();
  }
  return mem;
}

}
