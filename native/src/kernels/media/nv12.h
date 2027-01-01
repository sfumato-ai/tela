#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace tela::kernels::media {

void rgb_u8_to_nv12_bt709(const std::uint8_t* src_rgb, int src_pitch_bytes, std::uint8_t* dst_nv12,
                          int dst_pitch_bytes, int width, int height, cudaStream_t stream);

}
