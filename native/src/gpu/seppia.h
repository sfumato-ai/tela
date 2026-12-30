#pragma once

#include "gpu/profile.h"

#include <seppia/gpu_facts.h>
#include <seppia_shim/moe.h>

namespace tela::gpu {

inline seppia::gpu::Facts to_seppia_facts(const Facts& f) noexcept {
  seppia::gpu::Facts out{};
  out.cc_major = f.cc / 10;
  out.cc_minor = f.cc % 10;
  out.sms = f.sms;
  out.l2_bytes = f.l2;
  out.persisting_l2_max_bytes = f.persisting_l2_max;
  out.smem_per_sm_bytes = static_cast<int>(f.smem_per_sm);
  out.smem_block_optin_bytes = static_cast<int>(f.smem);
  out.vram_bytes = f.vram;
  out.has_fp8 = f.has_fp8;
  out.has_block_scaled_mma = f.has_fp4;
  out.has_pdl = (f.cc >= 90);
  out.has_clusters = (f.cc >= 90);
  out.is_unified_memory = f.is_integrated;
  out.is_wddm = f.is_wddm;
  return out;
}

inline seppia::kernels::moe::LaunchConfig to_moe_config(const Facts& f) noexcept {
  seppia::kernels::moe::LaunchConfig cfg{};
  cfg.cc = f.cc;
  cfg.sms = f.sms;
  cfg.smem_block_optin_bytes = static_cast<int>(f.smem);
  cfg.has_fp8 = f.has_fp8;
  cfg.has_clusters = false;
  cfg.pdl = (f.cc >= 90);
  cfg.l2_evict_first = false;
  cfg.block_scaled_mma = f.has_fp4;
  cfg.split_down = true;
  return cfg;
}

}  // namespace tela::gpu
