#include "core/check.h"

#include <seppia_shim/dense.h>
#include <seppia_shim/moe.h>

#include <cstddef>
#include <cstdint>

namespace seppia::kernels::dense {

// dead-wiring-ok: seppia
void quantize_act_int8(const void* x_bf16, int slots, int slot_rows, int slot_stride, int cols,
                       int8_t* out_i8, float* out_scales, Stream stream) {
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

}  // namespace seppia::kernels::dense
