#pragma once

namespace tela::kernels {

constexpr int k_seppia_min_cc = 80;

[[nodiscard]] bool seppia_kernels_compiled() noexcept;
[[nodiscard]] bool has_seppia_kernels(int cc) noexcept;
void require_seppia_kernels(int cc, const char* op);

}  // namespace tela::kernels
