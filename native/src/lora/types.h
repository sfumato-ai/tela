#pragma once

#include "core/safetensors.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::lora {

enum class Apply : std::uint8_t { fold, branch };
inline constexpr std::size_t k_apply_count = static_cast<std::size_t>(Apply::branch) + 1;
static_assert(k_apply_count == 2 && static_cast<std::size_t>(Apply::fold) == 0);
inline constexpr std::pair<std::string_view, Apply> apply_names[] = {{"fold", Apply::fold}, {"branch", Apply::branch}};
static_assert(std::size(apply_names) == k_apply_count);

enum class AdapterKind : std::uint8_t { lora, kron, loha, diff };
inline constexpr std::size_t k_adapter_kind_count = static_cast<std::size_t>(AdapterKind::diff) + 1;
static_assert(k_adapter_kind_count == 4 && static_cast<std::size_t>(AdapterKind::lora) == 0);

enum class BranchKind : std::uint8_t { kernel, shadow_fold };
inline constexpr std::size_t k_branch_kind_count = static_cast<std::size_t>(BranchKind::shadow_fold) + 1;
static_assert(k_branch_kind_count == 2 && static_cast<std::size_t>(BranchKind::kernel) == 0);

struct File {
  std::filesystem::path path;
  float strength = 1.f;
  Apply apply = Apply::fold;
};

struct Linear {
  std::string key;
  int rows = 0;
  int cols = 0;
  int base_rows = 0;
  BranchKind branch = BranchKind::kernel;
  bool has_bias = false;
  int skip_in_cols = 0;
};

struct Alias {
  std::string target_key;
  int row_offset = 0;
  bool swap_up_halves = false;
};

struct KeyOps {
  const void* ctx = nullptr;
  std::optional<Alias> (*alias)(const void* ctx, std::string_view raw_key) = nullptr;
  bool (*is_overlay)(const void* ctx, std::string_view tensor_name) = nullptr;
  bool (*is_external_adapter)(const void* ctx, std::string_view tensor_name) = nullptr;
  std::string_view (*unmatched_hint)(const void* ctx, std::string_view tensor_name) = nullptr;
};

struct FileStats {
  std::size_t matched_adapters = 0;
  std::size_t skipped_tensors = 0;
  std::uint64_t matched_params = 0;
  std::uint64_t skipped_params = 0;
  std::vector<std::string> skipped_samples;
};

struct Stack {
  struct Impl;
  std::vector<File> files;
  std::vector<Safetensors> maps;
  std::vector<FileStats> stats;
  std::unique_ptr<Impl> impl;
  Stack();
  ~Stack();
  Stack(const Stack&) = delete;
  Stack& operator=(const Stack&) = delete;
  Stack(Stack&&) noexcept;
  Stack& operator=(Stack&&) noexcept;
};

enum class KeyRole : std::uint8_t {
  lora_down, lora_up, lora_mid,
  lokr_w1, lokr_w2, lokr_w1_a, lokr_w1_b, lokr_w2_a, lokr_w2_b, lokr_t2,
  hada_w1_a, hada_w1_b, hada_w2_a, hada_w2_b, hada_t1, hada_t2,
  diff, diff_b, alpha, dora_scale,
};
inline constexpr std::size_t k_key_role_count = static_cast<std::size_t>(KeyRole::dora_scale) + 1;
static_assert(k_key_role_count == 20 && static_cast<std::size_t>(KeyRole::lora_down) == 0);

struct ParsedKey {
  std::string_view stem;
  std::string_view adapter_name;
  KeyRole role = KeyRole::lora_down;
};

std::optional<ParsedKey> parse_adapter_key(std::string_view name) noexcept;
std::string_view strip_prefixes(std::string_view sv) noexcept;
inline bool eq_sep(std::string_view input, std::string_view dotted, bool under) noexcept {
  if (!under) return input == dotted;
  if (input.size() != dotted.size()) return false;
  for (std::size_t i = 0; i < dotted.size(); ++i) {
    if (input[i] != (dotted[i] == '.' ? '_' : dotted[i])) return false;
  }
  return true;
}
float resolve_scale(const Safetensors& map, const std::filesystem::path& path, std::string_view stem,
                    std::string_view adapter_name, int rank, float strength);

Stack open(std::span<const File> files, std::span<const Linear> linears, KeyOps policy = {});
bool has_entries(const Stack& stack, Apply apply, std::string_view key) noexcept;
bool has_bias_entries(const Stack& stack, Apply apply, std::string_view key) noexcept;
std::size_t factor_bytes(const Stack& stack, Apply apply, std::string_view key);
void fold_bias(const Stack& stack, Apply apply, std::string_view key, std::span<float> host_bias);

namespace detail {

std::optional<double> metadata_alpha(const Safetensors& map, const std::filesystem::path& path);
double read_alpha_checked(const Safetensors& map, const std::filesystem::path& path, std::string_view name);

struct RawFactorSlot {
  AdapterKind kind = AdapterKind::lora;
  int out_rows = 0;
  int row_offset = 0;
  float scale = 0.f;
  float alpha_scale = 1.f;
  float strength = 1.f;
  bool dora_input_axis = false;
  int rank = 0;
  int r1 = 0, c1 = 0, r2 = 0, c2 = 0;
  bool swap_halves = false;
  int loha_r1 = 0, loha_r2 = 0;
  const void* p0 = nullptr;
  const void* p1 = nullptr;
  const void* p2 = nullptr;
  const void* p3 = nullptr;
  const float* dora = nullptr;
};

struct EmitOps {
  void* ctx = nullptr;
  const void* (*emit_bf16)(void* ctx, std::vector<std::uint16_t>&& vec) = nullptr;
  const void* (*emit_raw)(void* ctx, const Safetensors& map, const TensorView& view, std::size_t bytes) = nullptr;
  const float* (*emit_f32)(void* ctx, std::vector<float>&& vec) = nullptr;
};

std::vector<RawFactorSlot> emit_factor_slots(const Stack& stack, Apply apply, std::string_view key,
                                             const EmitOps& ops);

}  // namespace detail

}  // namespace tela::lora
