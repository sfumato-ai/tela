#pragma once

#include "kernels/linear/asym_w4a8.h"

#include <seppia/gpu_facts.h>
#include <seppia/weights.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tela::linear::ext {

enum class DensePath : std::uint8_t {
  none = 0,
  bf16,
  int8_convrot,
  int8_w8a16,
  asym_w4a8,
  exl3_native,
  q8_tc,
  dequant_bf16,
};

struct Weight {
  seppia::weights::Dense dense{};
  asym_w4a8::Weight asym{};
  bool is_asym_w4a8 = false;
  bool scalar_scale = false;
  int convrot_groupsize = 0;
};
static_assert(std::is_trivially_copyable_v<Weight>);

DensePath pick_dense_path(const seppia::gpu::Facts& facts, const Weight& w, int m) noexcept;

// dead-wiring-ok: test-api
inline bool supports_dense(const seppia::gpu::Facts& facts, const Weight& w, int m) noexcept {
  return pick_dense_path(facts, w, m) != DensePath::none;
}

std::size_t workspace_bytes(const seppia::gpu::Facts& facts, const Weight& w, int m) noexcept;

Coded quantize_i8(const __nv_bfloat16* x, int m, int cols, int convrot_groupsize, void* workspace,
                  std::size_t workspace_bytes, cudaStream_t stream);

void multiply_i8(const Coded& x, const Weight& w, __nv_bfloat16* y, cudaStream_t stream);

void multiply(const seppia::gpu::Facts& facts, const __nv_bfloat16* x, int m, const Weight& w, __nv_bfloat16* y,
              void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

}  // namespace tela::linear::ext
