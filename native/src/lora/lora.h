// LoRA application: each LoRA folded into the weights at load (ComfyUI's merge) or added at run time.
#pragma once

#include "core/safetensors.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::lora {

enum class Apply : std::uint8_t {
  fold,    // merged into the weights at load; changing it reloads
  branch,  // the weights stay; each linear adds its low-rank product at run time; changing it only re-uploads factors
};
inline constexpr std::pair<std::string_view, Apply> apply_names[] = {{"fold", Apply::fold}, {"branch", Apply::branch}};

// One --lora file[:strength[:fold|branch]] (strength 1, fold when omitted).
struct File {
  std::filesystem::path path;
  float strength = 1.f;
  Apply apply = Apply::fold;
};

// One LoRA's update for one linear, device BF16: A [rank, cols], B [rows, rank]; scale = strength * alpha / rank.
struct Factors {
  const __nv_bfloat16* a = nullptr;
  const __nv_bfloat16* b = nullptr;
  int rank = 0;
  int out_rows = 0;
  float scale = 0;
};

// A model linear as the LoRA files name it.
struct Linear {
  std::string key;  // e.g. "diffusion_model.blocks.0.attn.qkv_proj"
  int rows = 0, cols = 0;
};

// The opened LoRA files, in flag order.
struct Stack {
  std::vector<File> files;
  std::vector<Safetensors> maps;
};

// Opens every file and checks every key against `linears` before anything is uploaded: a key that names no linear, or
// factors that do not fit its shape, throw with the file, the key and both shapes.
Stack open(std::span<const File> files, std::span<const Linear> linears);
// The factors of one linear from the stack's files with this apply mode, in flag order, uploaded into `memory`
// (fold: load scratch reused layer after layer; branch: the branch heap). Empty when no file patches the key.
std::size_t factor_bytes(const Stack& stack, Apply apply, std::string_view key);
std::vector<Factors> read_factors(const Stack& stack, Apply apply, std::string_view key, void* memory, cudaStream_t stream);

// ComfyUI's merge, the same for INT8 and BF16 weights: each patch runs in BF16 (LowVramPatch), in flag order. The
// weight is rounded to BF16, then B·A is rounded to BF16, scale times it is rounded again, and the sum with the weight is
// rounded a last time. `w` holds the stored weight's values in FP32 and receives the patched values; the caller then
// quantizes with seed_of(key). Linears with no factors are never folded: ComfyUI requantizes only patched weights.
void fold(float* w, int rows, int cols, std::span<const Factors> factors, cudaStream_t stream);
std::uint32_t seed_of(std::string_view key);  // CRC32, as comfy.utils.string_to_seed

// Shared chunk helpers for fused LoRA dispatch:
// norm_slice: optional in-place residual (h += y * gate) + RMSNorm(h) * (1 + scale) + shift on [row_begin, row_begin + row_count).
void norm_slice(const linear::Norm& norm, __nv_bfloat16* h, int row_begin, int row_count, int width,
                __nv_bfloat16* out, cudaStream_t stream);
// swiglu_strip: silu(gate) * up on fc1 rows [row_begin, row_begin + row_count) into [row_count, cols] BF16.
void swiglu_strip(const __nv_bfloat16* fc1, int row_begin, int row_count, int cols, __nv_bfloat16* out,
                  cudaStream_t stream);

// y += sum scale * (in(x) * A^T) * B^T, and gated variant gate.h[gate.begin..] += (sum scale * (in(x) * A^T) * B^T) * gate[mod].
std::size_t branch_scratch_bytes(std::span<const Factors> factors, int rows);
void branch(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
            __nv_bfloat16* y, void* scratch, cudaStream_t stream);
void branch_gate(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
                 const linear::Gate& gate, void* scratch, cudaStream_t stream);

}  // namespace h3::lora
