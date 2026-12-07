#pragma once

#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace h3::lora {

enum class Apply : std::uint8_t {
  fold,
  branch,
};
inline constexpr std::pair<std::string_view, Apply> apply_names[] = {{"fold", Apply::fold}, {"branch", Apply::branch}};

struct File {
  std::filesystem::path path;
  float strength = 1.f;
  Apply apply = Apply::fold;
};

struct Alias {
  std::string target_key;
  int row_offset = 0;
  bool swap_up_halves = false;
};

struct SuffixPair {
  std::string_view down;
  std::string_view up;
};

struct KeyPolicy {
  std::optional<Alias> (*alias)(std::string_view raw_key) = nullptr;
  bool (*is_overlay)(std::string_view tensor_name) = nullptr;
  bool (*is_external_adapter)(std::string_view tensor_name) = nullptr;
};

struct Factors {
  const __nv_bfloat16* a = nullptr;
  const __nv_bfloat16* b = nullptr;
  int rank = 0;
  int out_rows = 0;
  float scale = 0;
  int row_offset = 0;
  const __nv_bfloat16* w1 = nullptr;
  const __nv_bfloat16* w2 = nullptr;
  int r1 = 0, c1 = 0, r2 = 0, c2 = 0;
  bool swap_kron_halves = false;
};

struct HostFactors {
  std::vector<__nv_bfloat16> a;
  std::vector<__nv_bfloat16> b;
  int rank = 0;
  int out_rows = 0;
  float scale = 0;
  int row_offset = 0;
  std::vector<__nv_bfloat16> w1;
  std::vector<__nv_bfloat16> w2;
  int r1 = 0, c1 = 0, r2 = 0, c2 = 0;
  bool swap_kron_halves = false;
};

struct Linear {
  std::string key;
  int rows = 0;
  int cols = 0;
};

struct StackEntry {
  std::size_t file_idx = 0;
  std::string stem;
  std::string_view down_suffix;
  std::string_view up_suffix;
  int row_offset = 0;
  bool swap_up_halves = false;
};

struct Stack {
  std::vector<File> files;
  std::vector<Safetensors> maps;
  std::unordered_map<std::string, std::vector<StackEntry>> by_target;
  Stack() = default;
  Stack(const Stack&) = delete;
  Stack& operator=(const Stack&) = delete;
  Stack(Stack&&) noexcept = default;
  Stack& operator=(Stack&&) noexcept = default;
};

Stack open(std::span<const File> files, std::span<const Linear> linears, KeyPolicy policy = {});
bool is_adapter_tensor(std::string_view name) noexcept;
bool is_kron_tensor(std::string_view name) noexcept;
std::optional<std::string_view> peft_infix_stem(std::string_view name) noexcept;
inline bool has_peft_adapter_infix(std::string_view name) noexcept { return peft_infix_stem(name).has_value(); }
std::optional<SuffixPair> find_suffix_pair(const Safetensors& map, std::string_view stem) noexcept;
float resolve_scale(const Safetensors& map, const std::filesystem::path& path, std::string_view stem, int rank,
                    float strength);

inline std::string_view strip_prefixes(std::string_view sv) noexcept {
  for (std::string_view pfx : {"base_model.", "model.", "diffusion_model.", "transformer."}) {
    if (sv.starts_with(pfx)) sv.remove_prefix(pfx.size());
  }
  return sv;
}

std::size_t factor_bytes(const Stack& stack, Apply apply, std::string_view key);
std::vector<Factors> read_factors(const Stack& stack, Apply apply, std::string_view key, void* memory,
                                  cudaStream_t stream, PinnedUploader* uploader = nullptr);
std::vector<Factors> read_factors_host(const Stack& stack, Apply apply, std::string_view key, std::byte* host_dst,
                                       std::uintptr_t va_base, PinnedUploader* uploader = nullptr);
std::vector<HostFactors> read_host(const Stack& stack, Apply apply, std::string_view key);
bool try_slice_factors(std::span<const Factors> src, int row_begin, int count, std::vector<Factors>& dst);

void fold(float* w, int rows, int cols, std::span<const Factors> factors, cudaStream_t stream,
          void* scratch = nullptr, std::size_t scratch_bytes = 0);
std::uint32_t seed_of(std::string_view key);

void norm_slice(const linear::Norm& norm, __nv_bfloat16* h, int row_begin, int row_count, int width,
                __nv_bfloat16* out, cudaStream_t stream);

void swiglu_strip(const __nv_bfloat16* fc1, int row_begin, int row_count, int cols, __nv_bfloat16* out,
                  cudaStream_t stream);

void gate_slice(const linear::Gate& gate, const __nv_bfloat16* delta, int row_begin, int row_count, int width,
                cudaStream_t stream);

inline bool can_branch_down(std::span<const Factors> factors, int full_out_rows = 0) noexcept {
  for (const Factors& f : factors) {
    if (f.scale == 0.f) continue;
    if (f.w1) return false;
    if (f.rank <= 0) continue;
    if (f.row_offset != 0) return false;
    if (full_out_rows > 0 && f.out_rows != full_out_rows) return false;
  }
  return true;
}

std::size_t branch_scratch_bytes(std::span<const Factors> factors, int rows, int cols,
                                 linear::Input input = linear::Input::plain, bool gated = true, int out_cols = 0);
std::size_t down_scratch_bytes(std::span<const Factors> factors, int rows);
int branch_down(std::span<const Factors> factors, const __nv_bfloat16* x, int rows, int cols, void* scratch,
                linear::SwiGLUBranch* out, int max_out, cudaStream_t stream);
void branch(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
            __nv_bfloat16* y, void* scratch, cudaStream_t stream, int out_cols = 0);
bool try_branch_swiglu(std::span<const Factors> factors, const __nv_bfloat16* x, int rows, int cols,
                       __nv_bfloat16* fc1, __nv_bfloat16* out, void* scratch, cudaStream_t stream, int out_cols);
void branch_gate(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
                 const linear::Gate& gate, void* scratch, cudaStream_t stream, int out_cols = 0);

}
