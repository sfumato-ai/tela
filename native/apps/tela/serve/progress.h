#pragma once

// Serve progress mapping.
// Two passes split the band.

#include "tela/engine.h"

#include <algorithm>

namespace tela::serve {

inline constexpr int k_pct_encode_start = 5;
inline constexpr int k_pct_encode_done = 15;
inline constexpr int k_sample_lo = 18;
inline constexpr int k_sample_hi = 85;
inline constexpr int k_pct_decode_start = 86;
inline constexpr int k_pct_decode_done = 95;
inline constexpr int k_pct_done = 99;

struct Band {
  int lo = k_sample_lo, hi = k_sample_hi;
};

// Band slice of a pass.
inline Band sample_band(int pass, int passes) {
  passes = std::clamp(passes, 1, 8);
  pass = std::clamp(pass, 0, passes - 1);
  const int span = k_sample_hi - k_sample_lo;
  return {k_sample_lo + span * pass / passes, k_sample_lo + span * (pass + 1) / passes};
}

inline int band_pct(Band b, double frac) {
  frac = std::clamp(frac, 0.0, 1.0);
  return b.lo + int(frac * double(b.hi - b.lo));
}

// Stage percent, -1 = none.
inline int stage_pct(const tela_progress_event& ev, int pass, int passes) {
  switch (ev.stage) {
    case TELA_STAGE_ENCODE_START: return k_pct_encode_start;
    case TELA_STAGE_ENCODE_DONE: return k_pct_encode_done;
    case TELA_STAGE_SAMPLE_START: return sample_band(pass, passes).lo;
    case TELA_STAGE_BLOCK: {
      if (ev.steps <= 0 || ev.blocks <= 0) return -1;
      const double done = (double(ev.step) + double(ev.block) / double(ev.blocks)) / double(ev.steps);
      return band_pct(sample_band(pass, passes), done);
    }
    case TELA_STAGE_STEP_X0:
      if (ev.steps <= 0) return -1;
      return band_pct(sample_band(pass, passes), double(ev.step + 1) / double(ev.steps));
    case TELA_STAGE_DECODE_START: return k_pct_decode_start;
    case TELA_STAGE_DECODE_DONE: return k_pct_decode_done;
    case TELA_STAGE_DONE: return k_pct_done;
    default: return -1;
  }
}

// Never lower the counter.
inline int advance_pct(int last_pct, const tela_progress_event& ev, int pass, int passes) {
  const int pct = stage_pct(ev, pass, passes);
  return pct > last_pct ? pct : last_pct;
}

}  // namespace tela::serve
