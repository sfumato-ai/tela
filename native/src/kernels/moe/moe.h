#pragma once

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/w4a8_signmag.h"
#include "kernels/moe/types.h"

#include <seppia_shim/moe.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace tela::kernels::moe {

inline constexpr std::size_t k_workspace_align_bytes = 256;

struct Shape {
  int hidden = 0;
  int inter = 0;
  int experts = 0;
  int top_k = 0;
  Format fmt = Format::w4a8_signmag;
  ActKind act = ActKind::gelu_exact;
};

struct ExpertWeight {
  const void* weights = nullptr;
  const std::uint8_t* group_scale = nullptr;
  const float* channel_scale = nullptr;
  const float* inv_smooth = nullptr;
  int rows = 0;
  int cols = 0;
  int padded_cols = 0;
  int num_ranks = 1;
  bool row_sharded = false;
};

struct alignas(16) TileSpec {
  std::int32_t expert = 0;
  std::int32_t pair_begin = 0;
  std::int32_t pairs = 0;
  std::int32_t pad = 0;
};
static_assert(sizeof(TileSpec) == 16 && alignof(TileSpec) == 16);
static_assert(std::is_trivially_copyable_v<Shape>);
static_assert(std::is_trivially_copyable_v<ExpertWeight>);
static_assert(std::is_trivially_copyable_v<TileSpec>);

struct RouteWork {
  std::int32_t* counts = nullptr;
  std::int32_t* tiles_n = nullptr;
  TileSpec* tiles = nullptr;
  std::int32_t* pair_token = nullptr;
  std::int32_t* pair_dst = nullptr;
  int max_tiles = 0;
  int tile_rows = 0;
  Shape shape{};
};

constexpr int tile_rows(int tokens) noexcept { return tokens <= 512 ? 32 : 128; }

constexpr int max_tiles(int tokens, const Shape& shape) noexcept {
  if (tokens <= 0 || shape.experts <= 0 || shape.top_k <= 0) return 0;
  const std::int64_t pairs = static_cast<std::int64_t>(tokens) * static_cast<std::int64_t>(shape.top_k);
  return static_cast<int>(tela::div_up(pairs, static_cast<std::int64_t>(tile_rows(tokens)))) + shape.experts;
}

constexpr int tiles_capacity(int max_tokens, const Shape& shape) noexcept {
  if (max_tokens <= 0 || shape.experts <= 0 || shape.top_k <= 0) return 0;
  const int small = max_tiles(max_tokens < 512 ? max_tokens : 512, shape);
  const int full = max_tiles(max_tokens, shape);
  return small > full ? small : full;
}

constexpr std::size_t route_bytes(int max_tokens, const Shape& shape) noexcept {
  if (max_tokens <= 0 || shape.experts <= 0 || shape.top_k <= 0) return 0;
  const std::size_t pairs = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(shape.top_k);
  const std::size_t cap_tiles = static_cast<std::size_t>(tiles_capacity(max_tokens, shape));
  std::size_t bytes = 0;
  bytes += tela::round_up(static_cast<std::size_t>(shape.experts) * sizeof(std::int32_t), k_workspace_align_bytes);
  bytes += tela::round_up(sizeof(std::int32_t), k_workspace_align_bytes);
  bytes += tela::round_up(cap_tiles * sizeof(TileSpec), k_workspace_align_bytes);
  bytes += tela::round_up(pairs * sizeof(std::int32_t), k_workspace_align_bytes);
  bytes += tela::round_up(pairs * sizeof(std::int32_t), k_workspace_align_bytes);
  return bytes;
}

inline std::size_t wgemm_workspace_bytes(int tokens, const Shape& shape, const ExpertWeight& weight) noexcept {
  if (tokens <= 0 || shape.top_k <= 0 || weight.cols <= 0 || shape.fmt != Format::w4a8_signmag) return 0;
  const std::size_t pairs = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(shape.top_k);
  return linear::w4a8_signmag::workspace_bytes(pairs, weight.cols, weight.padded_cols, weight.num_ranks,
                                               weight.row_sharded);
}

inline RouteWork bind_route_work(void* scratch, std::size_t scratch_bytes, int max_tokens, const Shape& shape) {
  TELA_CHECK(max_tokens > 0 && shape.experts > 0 && shape.top_k > 0, "moe::bind_route_work: invalid shape");
  const std::size_t need = route_bytes(max_tokens, shape);
  TELA_CHECK(scratch != nullptr && scratch_bytes >= need, "moe::bind_route_work: insufficient scratch");
  auto* base = static_cast<std::uint8_t*>(scratch);
  std::size_t off = 0;
  auto take = [&](std::size_t n_bytes) -> void* {
    void* p = base + off;
    off += tela::round_up(n_bytes, k_workspace_align_bytes);
    return p;
  };
  const int cap_tiles = tiles_capacity(max_tokens, shape);
  const std::size_t pairs = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(shape.top_k);
  RouteWork w{};
  w.counts = static_cast<std::int32_t*>(take(static_cast<std::size_t>(shape.experts) * sizeof(std::int32_t)));
  w.tiles_n = static_cast<std::int32_t*>(take(sizeof(std::int32_t)));
  w.tiles = static_cast<TileSpec*>(take(static_cast<std::size_t>(cap_tiles) * sizeof(TileSpec)));
  w.pair_token = static_cast<std::int32_t*>(take(pairs * sizeof(std::int32_t)));
  w.pair_dst = static_cast<std::int32_t*>(take(pairs * sizeof(std::int32_t)));
  w.max_tiles = cap_tiles;
  w.tile_rows = 0;
  w.shape = shape;
  return w;
}

void topk(const float* logits_f32, const float* bias_f32, int tokens, std::int32_t* idx, float* wts,
          std::int32_t* counts, cudaStream_t stream, const Shape& shape, float weight_scale = 1.0f);

void topk_batched(const float* logits_f32, const float* bias_f32, int heads, int tokens, int out_token_stride,
                  std::int32_t* idx, float* wts, std::int32_t* counts, cudaStream_t stream, const Shape& shape,
                  float weight_scale = 1.0f);

void route(const std::int32_t* idx, int tokens, const RouteWork& work, cudaStream_t stream);

void wgemm_up(const ExpertWeight& weight, const __nv_bfloat16* x, int tokens, const RouteWork& work,
              __nv_bfloat16* act, void* workspace, cudaStream_t stream);

void wgemm_down(const ExpertWeight& weight, const __nv_bfloat16* act, int tokens, const RouteWork& work,
                __nv_bfloat16* down, void* workspace, cudaStream_t stream);

void combine(const __nv_bfloat16* down, const float* wts, int tokens, __nv_bfloat16* out,
             cudaStream_t stream, const Shape& shape);

struct AsymW4A8Expert {
  const std::uint8_t* w13_codes = nullptr;
  const float* w13_codebook = nullptr;
  const float* w13_s_channel = nullptr;
  const std::uint8_t* w13_s_rel = nullptr;
  const std::uint8_t* w2_codes = nullptr;
  const float* w2_codebook = nullptr;
  const float* w2_s_channel = nullptr;
  const std::uint8_t* w2_s_rel = nullptr;
  int group_size = 16;
  int convrot_groupsize = 256;
  std::uint8_t w13_bits = 4;
  std::uint8_t w2_bits = 4;
  bool codebook_per_expert = false;
  bool w13_is_sym_int4 = false;
  bool w2_is_sym_int4 = false;
  seppia::weights::GateUpLayout gate_up = seppia::weights::GateUpLayout::split;
};
static_assert(std::is_trivially_copyable_v<AsymW4A8Expert>);

struct AllQuantExpert {
  seppia::weights::Expert seppia{};
  AsymW4A8Expert asym{};
  bool w13_is_asym_w4a8 = false;
  bool w2_is_asym_w4a8 = false;
};
static_assert(std::is_trivially_copyable_v<AllQuantExpert>);

enum class MoePath : std::uint8_t {
  none = 0,
  exl3_v2,
  nvfp4_120a,
  mxfp4_120a,
  mxfp8_120a,
  fp8,
  int8,
  q8,
  bf16_tc,
  asym_w4a8,
};

MoePath pick_up_path(const seppia::kernels::moe::LaunchConfig& config, const AllQuantExpert& expert,
                     const seppia::weights::MoeShape& shape) noexcept;

MoePath pick_down_path(const seppia::kernels::moe::LaunchConfig& config, const AllQuantExpert& expert,
                       const seppia::weights::MoeShape& shape) noexcept;

// dead-wiring-ok: test-api
inline bool supports_all_quant(const seppia::kernels::moe::LaunchConfig& config, const AllQuantExpert& expert,
                               const seppia::weights::MoeShape& shape) noexcept {
  return pick_up_path(config, expert, shape) != MoePath::none &&
         pick_down_path(config, expert, shape) != MoePath::none;
}

void validate(const seppia::kernels::moe::LaunchConfig& config, const AllQuantExpert& expert,
              const seppia::weights::MoeShape& shape);

std::size_t all_quant_up_workspace_bytes(const seppia::kernels::moe::LaunchConfig& config,
                                         const AllQuantExpert& expert, const seppia::weights::MoeShape& shape,
                                         int tokens) noexcept;

std::size_t all_quant_down_workspace_bytes(const seppia::kernels::moe::LaunchConfig& config,
                                           const AllQuantExpert& expert, const seppia::weights::MoeShape& shape,
                                           int tokens) noexcept;

std::size_t asym_w4a8_up_unpacked_bytes(const seppia::weights::MoeShape& shape) noexcept;

std::size_t asym_w4a8_down_unpacked_bytes(const seppia::weights::MoeShape& shape) noexcept;

std::size_t asym_w4a8_up_act_workspace_bytes(const seppia::weights::MoeShape& shape, int tokens) noexcept;

std::size_t asym_w4a8_down_act_workspace_bytes(const seppia::weights::MoeShape& shape, int tokens) noexcept;

std::size_t asym_w4a8_fused_act_bytes(const seppia::weights::MoeShape& shape, int tokens) noexcept;

void unpack_up_asym_w4a8(const AsymW4A8Expert& expert, const seppia::weights::MoeShape& shape, std::int8_t* w13_i8,
                         cudaStream_t stream);

void unpack_down_asym_w4a8(const AsymW4A8Expert& expert, const seppia::weights::MoeShape& shape, std::int8_t* w2_i8,
                           cudaStream_t stream);

void wgemm_up_asym_w4a8_preunpacked(const AsymW4A8Expert& expert, const std::int8_t* w13_i8, const __nv_bfloat16* x,
                                    int tokens, const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* act,
                                    void* act_workspace, std::size_t act_workspace_bytes, cudaStream_t stream,
                                    std::optional<W4A8TilePath> tile_path = std::nullopt);

void wgemm_down_asym_w4a8_preunpacked(const AsymW4A8Expert& expert, const std::int8_t* w2_i8, const __nv_bfloat16* act,
                                      int tokens, const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* down,
                                      void* act_workspace, std::size_t act_workspace_bytes, cudaStream_t stream,
                                      std::optional<W4A8TilePath> tile_path = std::nullopt);

void wgemm_up_asym_w4a8_preunpacked_i8(const AsymW4A8Expert& expert, const std::int8_t* w13_i8,
                                       const __nv_bfloat16* x, int tokens,
                                       const seppia::kernels::moe::RouteWork& work, void* act_i8_buf,
                                       std::size_t act_i8_bytes, void* act_workspace,
                                       std::size_t act_workspace_bytes, cudaStream_t stream);

void wgemm_down_asym_w4a8_preunpacked_i8(const AsymW4A8Expert& expert, const std::int8_t* w2_i8,
                                         const void* act_i8_buf, std::size_t act_i8_bytes, int tokens,
                                         const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* down,
                                         cudaStream_t stream);

void wgemm_down_asym_w4a8_direct_i8(const AsymW4A8Expert& expert, const void* act_i8_buf, std::size_t act_i8_bytes,
                                    int tokens, const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* down,
                                    cudaStream_t stream);

void wgemm_up_asym_w4a8(const AsymW4A8Expert& expert, const __nv_bfloat16* x, int tokens,
                        const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* act, void* workspace,
                        std::size_t workspace_bytes, cudaStream_t stream,
                        std::optional<W4A8TilePath> tile_path = std::nullopt);

void wgemm_down_asym_w4a8(const AsymW4A8Expert& expert, const __nv_bfloat16* act, int tokens,
                          const seppia::kernels::moe::RouteWork& work, __nv_bfloat16* down, void* workspace,
                          std::size_t workspace_bytes, cudaStream_t stream,
                          std::optional<W4A8TilePath> tile_path = std::nullopt);

void wgemm_up_all_quant(const seppia::kernels::moe::LaunchConfig& config, const AllQuantExpert& expert,
                        const __nv_bfloat16* x, int tokens, const seppia::kernels::moe::RouteWork& work,
                        __nv_bfloat16* act, void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

void wgemm_down_all_quant(const seppia::kernels::moe::LaunchConfig& config, const AllQuantExpert& expert,
                          const __nv_bfloat16* act, int tokens, const seppia::kernels::moe::RouteWork& work,
                          __nv_bfloat16* down, void* workspace, std::size_t workspace_bytes, cudaStream_t stream);

}
