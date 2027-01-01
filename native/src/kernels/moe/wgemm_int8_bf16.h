#pragma once

#include <seppia/weights.h>
#include <seppia_shim/moe.h>

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace tela::kernels::moe {

bool int8_bf16_supported(const seppia::kernels::moe::LaunchConfig& config,
                         const seppia::weights::Expert& expert, const seppia::weights::MoeShape& shape,
                         bool is_up) noexcept;

void wgemm_up_int8_bf16(const seppia::weights::Expert& expert, const std::uint16_t* x_bf16, int tokens,
                        const seppia::kernels::moe::RouteWork& work, std::uint16_t* act,
                        const seppia::kernels::moe::LaunchConfig& config, cudaStream_t stream);

void wgemm_down_int8_bf16(const seppia::weights::Expert& expert, const std::uint16_t* act_bf16, int tokens,
                          const seppia::kernels::moe::RouteWork& work, std::uint16_t* down,
                          const seppia::kernels::moe::LaunchConfig& config, cudaStream_t stream);

std::size_t predecode_int8_bf16_bytes(const seppia::weights::Expert& expert,
                                      const seppia::weights::MoeShape& shape, bool is_up) noexcept;

void predecode_int8_bf16(const seppia::weights::Expert& expert, const seppia::weights::MoeShape& shape, bool is_up,
                         std::uint16_t* out, cudaStream_t stream);

void wgemm_up_predecoded_int8_bf16(const seppia::kernels::moe::LaunchConfig& config,
                                   const seppia::weights::Expert& expert, const std::uint16_t* decoded,
                                   const std::uint16_t* x, int tokens, const seppia::kernels::moe::RouteWork& work,
                                   std::uint16_t* act, cudaStream_t stream);

void wgemm_down_predecoded_int8_bf16(const seppia::kernels::moe::LaunchConfig& config,
                                     const seppia::weights::Expert& expert, const std::uint16_t* decoded,
                                     const std::uint16_t* act, int tokens,
                                     const seppia::kernels::moe::RouteWork& work, std::uint16_t* down,
                                     cudaStream_t stream);

}  // namespace tela::kernels::moe
