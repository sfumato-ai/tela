#pragma once

#include "core/sha256.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>

namespace tela::cache {

using Digest = std::array<std::uint8_t, 32>;

inline constexpr std::size_t k_bulk_parallel_threshold_bytes = std::size_t{4} << 20;
inline constexpr std::size_t k_full_file_hash_max_bytes = std::size_t{64} << 20;

void hash_bulk(Sha256& out, const void* data, std::size_t bytes);

void hash_f64(Sha256& out, double value) noexcept;

void hash_file_identity(Sha256& out, const std::filesystem::path& path);

template <std::size_t N>
class PieceTrack {
 public:
  struct Decision {
    std::array<bool, N> miss{};
    bool all_hit = false;
  };

  Decision check(const std::array<Digest, N>& wanted, bool bypass) const noexcept {
    Decision out{};
    out.all_hit = !bypass;
    for (std::size_t i = 0; i < N; ++i) {
      const bool is_hit = !bypass && keys_[i].has_value() && (*keys_[i] == wanted[i]);
      out.miss[i] = !is_hit;
      if (!is_hit) out.all_hit = false;
    }
    return out;
  }

  void invalidate(std::size_t piece) noexcept {
    if (piece < N) keys_[piece].reset();
  }

  void invalidate_all() noexcept {  // dead-wiring-ok: spec3-foundation-api
    for (auto& key : keys_) key.reset();
  }

  void commit(std::size_t piece, const Digest& digest) noexcept {
    if (piece < N) keys_[piece] = digest;
  }

 private:
  std::array<std::optional<Digest>, N> keys_{};
};

}  // namespace tela::cache
