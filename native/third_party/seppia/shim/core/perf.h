#pragma once

#include "../../../../src/core/perf.h"

namespace seppia::perf {

struct StateRef {
  void note(const char* tag, const char* reason) const noexcept {
    ::tela::perf::state().note(tag, reason);
  }
};

inline StateRef state() noexcept { return {}; }

}  // namespace seppia::perf
