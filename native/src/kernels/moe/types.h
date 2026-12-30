#pragma once

#include <cstddef>
#include <cstdint>

namespace tela::kernels::moe {

enum class Format : std::uint8_t { bf16, w4a8_signmag };
inline constexpr std::size_t k_format_count = static_cast<std::size_t>(Format::w4a8_signmag) + 1;
static_assert(k_format_count == 2 && static_cast<std::size_t>(Format::bf16) == 0);

enum class ActKind : std::uint8_t { gelu_exact, swiglu7 };
inline constexpr std::size_t k_act_kind_count = static_cast<std::size_t>(ActKind::swiglu7) + 1;
static_assert(k_act_kind_count == 2 && static_cast<std::size_t>(ActKind::gelu_exact) == 0);

enum class W4A8TilePath : std::uint8_t { m64_2stage, m128_3stage };
inline constexpr std::size_t k_w4a8_tile_path_count =
    static_cast<std::size_t>(W4A8TilePath::m128_3stage) + 1;
static_assert(k_w4a8_tile_path_count == 2 && static_cast<std::size_t>(W4A8TilePath::m64_2stage) == 0);

inline constexpr std::size_t k_w4a8_m128_3stage_smem_bytes = 53248;
inline constexpr int k_w4a8_m128_tile_rows = 128;
inline constexpr int k_w4a8_m128_min_k = 1024;

constexpr W4A8TilePath pick_w4a8_tile_path(int tokens, int top_k, int experts, int k_dim, int cc,
                                           std::size_t smem_optin_bytes,
                                           int route_tile_rows = k_w4a8_m128_tile_rows) noexcept {
  const std::int64_t avg_pairs =
      (tokens > 0 && top_k > 0 && experts > 0) ? (static_cast<std::int64_t>(tokens) * top_k) / experts : 0;
  const int eff_tile_rows = (route_tile_rows > 0) ? route_tile_rows : k_w4a8_m128_tile_rows;
  return (cc >= 86 && smem_optin_bytes >= k_w4a8_m128_3stage_smem_bytes && k_dim >= k_w4a8_m128_min_k &&
          eff_tile_rows >= k_w4a8_m128_tile_rows / 2 && avg_pairs >= k_w4a8_m128_tile_rows / 2)
             ? W4A8TilePath::m128_3stage
             : W4A8TilePath::m64_2stage;
}

}  // namespace tela::kernels::moe
