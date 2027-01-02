#include "core/check.h"
#include "kernels/common/seppia_caps.h"

#include <seppia_shim/dense.h>
#include <seppia_shim/gdn.h>
#include <seppia_shim/moe.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#ifndef TELA_HAVE_SEPPIA_KERNELS
#define TELA_HAVE_SEPPIA_KERNELS 1
#endif

namespace tela::kernels {

bool seppia_kernels_compiled() noexcept { return TELA_HAVE_SEPPIA_KERNELS != 0; }

bool has_seppia_kernels(int cc) noexcept { return seppia_kernels_compiled() && cc >= k_seppia_min_cc; }

void require_seppia_kernels(int cc, const char* op) {
  if (has_seppia_kernels(cc)) return;
  const char* name = (op != nullptr && op[0] != '\0') ? op : "seppia";
  if (!seppia_kernels_compiled()) {
    throw std::runtime_error(std::string(name) +
                             ": requires Ampere (sm_80+) kernels, but this binary was built without sm_80+ architectures");
  }
  throw std::runtime_error(std::string(name) + ": requires Ampere (sm_80+) GPU (current compute capability sm_" +
                           std::to_string(cc) + ")");
}

}  // namespace tela::kernels

namespace seppia::kernels::dense {

// dead-wiring-ok: seppia
void quantize_act_int8(const void* x_bf16, int slots, int slot_rows, int slot_stride, int cols,
                       int8_t* out_i8, float* out_scales, Stream stream) {
#if !TELA_HAVE_SEPPIA_KERNELS
  (void)x_bf16;
  (void)slots;
  (void)slot_rows;
  (void)slot_stride;
  (void)cols;
  (void)out_i8;
  (void)out_scales;
  (void)stream;
  tela::kernels::require_seppia_kernels(0, "quantize_act_int8");
#else
  SEPPIA_CHECK(slots >= 0 && slot_rows >= 0 && slot_stride >= slot_rows && cols > 0,
               "dense::quantize_act_int8: invalid shape");
  if (slots == 0 || slot_rows == 0) return;
  SEPPIA_CHECK(x_bf16 != nullptr && out_i8 != nullptr && out_scales != nullptr,
               "dense::quantize_act_int8: null pointer");
  const auto* src = static_cast<const uint16_t*>(x_bf16);
  if (slots == 1 || slot_stride == slot_rows) {
    moe::quantize_int8(src, slots * slot_rows, cols, out_i8, out_scales, stream);
    return;
  }
  for (int s = 0; s < slots; ++s) {
    moe::quantize_int8(
        src + static_cast<std::size_t>(s) * static_cast<std::size_t>(slot_stride) * cols,
        slot_rows, cols,
        out_i8 + static_cast<std::size_t>(s) * static_cast<std::size_t>(slot_rows) * cols,
        out_scales + static_cast<std::size_t>(s) * static_cast<std::size_t>(slot_rows), stream);
  }
#endif
}

namespace detail {

// dead-wiring-ok: seppia
void s8tc_dequant_rows(const weights::Dense&, void*, Stream) {
  SEPPIA_CHECK(false, "dense::s8tc_dequant_rows: s8tc_16x32 layout is not enabled in tela");
}

// dead-wiring-ok: seppia
void s8tc_dequant_fp8_rows(const weights::Dense&, void*, float*, Stream) {
  SEPPIA_CHECK(false, "dense::s8tc_dequant_fp8_rows: s8tc_16x32 layout is not enabled in tela");
}

// dead-wiring-ok: seppia
void s8tc_dequant_int8_rows(const weights::Dense&, int8_t*, float*, Stream) {
  SEPPIA_CHECK(false, "dense::s8tc_dequant_int8_rows: s8tc_16x32 layout is not enabled in tela");
}

}  // namespace detail

#if !TELA_HAVE_SEPPIA_KERNELS

// dead-wiring-ok: seppia
bool exl3_supports_gemv(const weights::Dense&, int) noexcept { return false; }

// dead-wiring-ok: seppia
std::size_t exl3_gemv_scratch_bytes(int, const weights::Dense&, int, int) noexcept { return 0; }

// dead-wiring-ok: seppia
bool supports_q8_tc_gemm(const weights::Dense&, int, const gpu::Facts&) noexcept { return false; }

// dead-wiring-ok: seppia
void dequant_rows(const weights::Dense&, void*, Stream, int) {
  tela::kernels::require_seppia_kernels(0, "seppia::dense::dequant_rows");
}

// dead-wiring-ok: seppia
void exl3_dequant_rows_f32(const weights::Dense&, float*, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::dense::exl3_dequant_rows_f32");
}

// dead-wiring-ok: seppia
void exl3_gemv(const void*, int, const weights::Dense&, float*, void*, void*, std::size_t, int, Stream, const void*) {
  tela::kernels::require_seppia_kernels(0, "seppia::dense::exl3_gemv");
}

// dead-wiring-ok: seppia
void exl3_repack_strips(const void*, void*, int, int, int, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::dense::exl3_repack_strips");
}

// dead-wiring-ok: seppia
void exl3_repack_strips_batched(const void*, void*, int, int, int, int, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::dense::exl3_repack_strips_batched");
}

// dead-wiring-ok: seppia
void pack_bf16_to_q8_0(const void*, int, int, void*, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::dense::pack_bf16_to_q8_0");
}

// dead-wiring-ok: seppia
void quantize_act_q8_tc(const void*, int, int, int8_t*, float*, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::dense::quantize_act_q8_tc");
}

// dead-wiring-ok: seppia
void q8_tc_gemm(const Q8TcGemm&, const gpu::Facts&, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::dense::q8_tc_gemm");
}

// dead-wiring-ok: seppia
void quantize_fp8_rows(const void*, int, int, void*, float*, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::dense::quantize_fp8_rows");
}

#endif

}  // namespace seppia::kernels::dense

#if !TELA_HAVE_SEPPIA_KERNELS

namespace seppia::kernels::moe {

// dead-wiring-ok: seppia
bool exl3_prefill_v2_supported(const Expert&, const Shape&) noexcept { return false; }

// dead-wiring-ok: seppia
bool wgemm_nvfp4_supported(QuantFormat, GateUpLayout, bool, const LaunchConfig&, const Shape&) noexcept {
  return false;
}

// dead-wiring-ok: seppia
bool wgemm_mxfp4_supported(QuantFormat, GateUpLayout, bool, const LaunchConfig&, const Shape&) noexcept {
  return false;
}

// dead-wiring-ok: seppia
bool wgemm_mxfp8_120a_supported(QuantFormat, GateUpLayout, bool, const LaunchConfig&, const Shape&) noexcept {
  return false;
}

// dead-wiring-ok: seppia
bool wgemm_fp8_supported(QuantFormat, GateUpLayout, bool, const LaunchConfig&, const Shape&) noexcept { return false; }

// dead-wiring-ok: seppia
bool wgemm_int8_supported(QuantFormat, GateUpLayout, bool, const LaunchConfig&, const Shape&) noexcept { return false; }

// dead-wiring-ok: seppia
bool wgemm_q8_supported(QuantFormat, GateUpLayout, bool, const LaunchConfig&, const Shape&) noexcept { return false; }

// dead-wiring-ok: seppia
void route(const int32_t*, int, const RouteWork&, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::route");
}

// dead-wiring-ok: seppia
void combine(const uint16_t*, const float*, int, uint16_t*, Stream, const Shape&) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::combine");
}

// dead-wiring-ok: seppia
void exl3_prefill_rot_x(const uint16_t*, int, const void*, uint16_t*, int, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::exl3_prefill_rot_x");
}

// dead-wiring-ok: seppia
void exl3_prefill_rot_pairs(const uint16_t*, int, const void*, const RouteWork&, uint16_t*, bool, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::exl3_prefill_rot_pairs");
}

// dead-wiring-ok: seppia
void exl3_wgemm_gate_up_v2(const Expert&, const uint16_t*, int, const RouteWork&, uint16_t*, Stream, uint16_t*) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::exl3_wgemm_gate_up_v2");
}

// dead-wiring-ok: seppia
void exl3_wgemm_gate_up_v2_pairs(const Expert&, const uint16_t*, int, const RouteWork&, uint16_t*, Stream, uint16_t*) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::exl3_wgemm_gate_up_v2_pairs");
}

// dead-wiring-ok: seppia
void exl3_wgemm_down_v2(const Expert&, const uint16_t*, int, const RouteWork&, uint16_t*, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::exl3_wgemm_down_v2");
}

// dead-wiring-ok: seppia
void quantize_nvfp4(const uint16_t*, int, int, uint8_t*, uint8_t*, float*, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::quantize_nvfp4");
}

// dead-wiring-ok: seppia
void quantize_mxfp4(const uint16_t*, int, int, uint8_t*, uint8_t*, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::quantize_mxfp4");
}

// dead-wiring-ok: seppia
void quantize_mxfp8(const uint16_t*, int, int, uint8_t*, uint8_t*, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::quantize_mxfp8");
}

// dead-wiring-ok: seppia
void quantize_fp8(const uint16_t*, int, int, uint8_t*, float*, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::quantize_fp8");
}

// dead-wiring-ok: seppia
void quantize_int8(const uint16_t*, int, int, int8_t*, float*, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::quantize_int8");
}

// dead-wiring-ok: seppia
void quantize_q8(const uint16_t*, int, int, int8_t*, float*, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::quantize_q8");
}

// dead-wiring-ok: seppia
void wgemm_gate_up(const Expert&, const uint16_t*, int, const RouteWork&, uint16_t*, const LaunchConfig&, Stream,
                   const Float2*) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_gate_up");
}

// dead-wiring-ok: seppia
void wgemm_down(const Expert&, const uint16_t*, int, const RouteWork&, uint16_t*, const LaunchConfig&, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_down");
}

// dead-wiring-ok: seppia
void wgemm_gate_up_nvfp4(const Expert&, const uint8_t*, const uint8_t*, const float*, int, const RouteWork&, uint16_t*,
                         const LaunchConfig&, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_gate_up_nvfp4");
}

// dead-wiring-ok: seppia
void wgemm_down_nvfp4(const Expert&, const uint8_t*, const uint8_t*, const float*, int, const RouteWork&, uint16_t*,
                      const LaunchConfig&, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_down_nvfp4");
}

// dead-wiring-ok: seppia
void wgemm_gate_up_mxfp4(const Expert&, const uint8_t*, const uint8_t*, int, const RouteWork&, uint16_t*,
                         const LaunchConfig&, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_gate_up_mxfp4");
}

// dead-wiring-ok: seppia
void wgemm_down_mxfp4(const Expert&, const uint8_t*, const uint8_t*, int, const RouteWork&, uint16_t*,
                      const LaunchConfig&, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_down_mxfp4");
}

// dead-wiring-ok: seppia
void wgemm_gate_up_mxfp8_120a(const Expert&, const uint8_t*, const uint8_t*, int, const RouteWork&, uint16_t*,
                              const LaunchConfig&, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_gate_up_mxfp8_120a");
}

// dead-wiring-ok: seppia
void wgemm_down_mxfp8_120a(const Expert&, const uint8_t*, const uint8_t*, int, const RouteWork&, uint16_t*,
                           const LaunchConfig&, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_down_mxfp8_120a");
}

// dead-wiring-ok: seppia
void wgemm_gate_up_fp8(const Expert&, const uint8_t*, const float*, int, const RouteWork&, uint16_t*,
                       const LaunchConfig&, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_gate_up_fp8");
}

// dead-wiring-ok: seppia
void wgemm_down_fp8(const Expert&, const uint8_t*, const float*, int, const RouteWork&, uint16_t*, const LaunchConfig&,
                    Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_down_fp8");
}

// dead-wiring-ok: seppia
void wgemm_gate_up_int8(const Expert&, const int8_t*, const float*, int, const RouteWork&, uint16_t*,
                        const LaunchConfig&, Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_gate_up_int8");
}

// dead-wiring-ok: seppia
void wgemm_down_int8(const Expert&, const int8_t*, const float*, int, const RouteWork&, uint16_t*, const LaunchConfig&,
                     Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_down_int8");
}

// dead-wiring-ok: seppia
void wgemm_gate_up_q8(const Expert&, const int8_t*, const float*, int, const RouteWork&, uint16_t*, const LaunchConfig&,
                      Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_gate_up_q8");
}

// dead-wiring-ok: seppia
void wgemm_down_q8(const Expert&, const int8_t*, const float*, int, const RouteWork&, uint16_t*, const LaunchConfig&,
                   Stream) {
  tela::kernels::require_seppia_kernels(0, "seppia::moe::wgemm_down_q8");
}

}  // namespace seppia::kernels::moe

namespace seppia::kernels::gdn {

// dead-wiring-ok: seppia
std::size_t prefill_conv_workspace_bytes(const Shape&, int) noexcept { return 0; }

// dead-wiring-ok: seppia
void prefill_conv(const Shape&, const PrefillConvArgs&, cudaStream_t) {
  tela::kernels::require_seppia_kernels(0, "seppia::gdn::prefill_conv");
}

// dead-wiring-ok: seppia
void rms_norm_gated_sigmoid_strided(const __nv_bfloat16*, const __nv_bfloat16*, int, const float*, int, int, int, float,
                                    __nv_bfloat16*, cudaStream_t, GateAct) {
  tela::kernels::require_seppia_kernels(0, "seppia::gdn::rms_norm_gated_sigmoid_strided");
}

}  // namespace seppia::kernels::gdn

#endif
