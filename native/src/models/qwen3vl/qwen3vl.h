#pragma once

#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::nn {
struct Ctx;
}

namespace h3::text_encoder {

inline constexpr int hidden = 5120, layers = 50, q_heads = 64, kv_heads = 8, head_dim = 128, ffn = 25600;
inline constexpr int qkv_rows = (q_heads + 2 * kv_heads) * head_dim;
inline constexpr float eps = 1e-6f, k_rope_theta = 5e6f;

inline constexpr int k_mrope_hw_pairs = 60;

inline constexpr int vision_hidden = 1152, k_vision_heads = 16, k_vision_head_dim = 72, vision_ffn = 4304, vision_blocks = 27;
inline constexpr int patch = 16, k_temporal_patch = 2, merge = 2, k_pos_grid = 48;
inline constexpr int patch_cols = 3 * k_temporal_patch * patch * patch;
inline constexpr int merged_cols = vision_hidden * merge * merge;
inline constexpr int k_deepstack_blocks[3] = {8, 16, 24};
inline constexpr float k_vision_eps = 1e-6f, k_vision_rope_theta = 10000.f;

inline constexpr int vision_start = 151652, vision_end = 151653;

inline constexpr int slots = 3;
inline constexpr int vision_pieces = 3;
inline constexpr int k_vision_pieces_w4 = 5;
inline constexpr int k_w4_group = 32;
inline constexpr int k_mlp_chunk = 4096;

enum class WeightPrecision : std::uint8_t { int8, int4, w4a8, nvfp4, nvfp4a8 };

inline constexpr bool is_nvfp4_precision(WeightPrecision precision) noexcept {
  return precision == WeightPrecision::nvfp4 || precision == WeightPrecision::nvfp4a8;
}

struct Host {
  std::unique_ptr<Pinned> region;
  Pieces pieces;
  WeightPrecision precision = WeightPrecision::int8;
  int vision_piece_count = vision_pieces;
  int w4a8_group_size = linear::int4::default_group_size;
  int w4a8_rank = linear::int4::default_rank;
  bool w4a8_has_smooth = true;
  bool w4a8_weights_prepared = true;
  int nvfp4_hadamard = 0;
  bool nvfp4_scales_packed = true;
  bool nvfp4_has_pre_scale = false;

  bool is_pinned() const { return region && region->is_pinned(); }
  std::byte* data() const { return region ? region->data() : nullptr; }
};

struct Layer {
  linear::Weight qkv, o, gate_up, down;
  const __nv_bfloat16 *ln1 = nullptr, *ln2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct W4Linear {
  const std::uint8_t* codes = nullptr;
  const std::uint16_t* params = nullptr;
  float* scale = nullptr;
  int rows = 0, cols = 0;
};

struct LayerW4 {
  W4Linear qkv, o, gate_up, down;
  const __nv_bfloat16 *ln1 = nullptr, *ln2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct LayerW4A8 {
  linear::Weight qkv, o, gate_up, down;
  const __nv_bfloat16 *ln1 = nullptr, *ln2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct LayerNvfp4 {
  linear::Weight qkv, o, gate_up, down;
  const __nv_bfloat16 *ln1 = nullptr, *ln2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
  bool scales_packed = true;
};

struct VisionBlock {
  linear::Weight qkv, proj, fc1, fc2;
  const __nv_bfloat16 *norm1_w = nullptr, *norm1_b = nullptr, *norm2_w = nullptr, *norm2_b = nullptr;
};

struct Merger {
  linear::Weight fc1, fc2;
  const __nv_bfloat16 *norm_w = nullptr, *norm_b = nullptr;
};

struct Vision {
  linear::Weight patch;
  const __nv_bfloat16* pos = nullptr;
  VisionBlock blocks[vision_blocks];
  Merger deepstack[3], merger;
};

struct W4A8ExportOptions {
  int group_size = linear::int4::default_group_size;
  int rank = linear::int4::default_rank;
  float clip_w = 0.0f;
  float smooth_alpha = 0.5f;
  float gamma = 1.0f;
  float damping = 0.01f;
  int iters = 3;
  bool diag_gptq = true;
  bool use_smooth = true;
  std::filesystem::path act_scales;
  std::filesystem::path hessians_dir;
};

bool is_qwen3vl_checkpoint(const Safetensors& checkpoint);
bool is_w4a8_checkpoint(const Safetensors& checkpoint);
bool is_nvfp4_checkpoint(const Safetensors& checkpoint);
Host load(const Safetensors& checkpoint, bool allow_pin = true);
Host load_w4(const Safetensors& checkpoint, const std::filesystem::path& checkpoint_path = {});
Host load_w4a8(const Safetensors& checkpoint, bool allow_pin = true);
Host load_nvfp4(const Safetensors& checkpoint, WeightPrecision precision = WeightPrecision::nvfp4, bool allow_pin = true);
void export_w4a8(const std::filesystem::path& checkpoint, const std::filesystem::path& out_path, cudaStream_t stream,
                 const W4A8ExportOptions& opts = {});
void export_nvfp4(const std::filesystem::path& checkpoint, const std::filesystem::path& out_path,
                  cudaStream_t stream, int hadamard = 0, bool search_4over6 = true);
std::size_t layer_slot_bytes(WeightPrecision precision, int w4a8_group_size = linear::int4::default_group_size,
                             int w4a8_rank = linear::int4::default_rank, bool w4a8_has_smooth = true,
                             bool nvfp4_has_pre_scale = false);
Layer layer_at(const std::byte* slot);
LayerW4 layer_w4_at(const std::byte* slot);
LayerW4A8 layer_w4a8_at(const std::byte* slot, int group_size, int rank, bool has_smooth, bool prepared = true);
LayerNvfp4 layer_nvfp4_at(const std::byte* slot, int hadamard = 0, bool scales_packed = true, bool has_pre_scale = false);
Vision vision_at(std::span<const std::byte* const> slot_ptrs);
Vision vision_at(const std::byte* v0, const std::byte* v1, const std::byte* v2);

struct Grid {
  int h = 0, w = 0;
};

struct Picture {
  const std::uint8_t* rgb = nullptr;
  int h = 0, w = 0;
  std::vector<std::uint8_t> vision_keep;
};

struct Video {
  std::vector<Picture> frames;
  bool has_soundtrack = false;
  std::vector<std::uint8_t> vision_keep;
};

struct Clip {
  std::string prompt;
  std::vector<Video> videos;
  int standalone_audio_count = 0;
  bool capture_saliency = false;
  std::vector<std::string> prefix_segments;
};

struct Prefix {
  int rows = 0;
  std::vector<std::int32_t> ids;
  std::vector<__nv_bfloat16> states;
  std::vector<std::uint8_t> tags;
  std::vector<__nv_bfloat16> kv;
  std::vector<std::uint8_t> vision_keep;
  std::vector<std::pair<int, int>> grids;
  std::uint64_t pixel_digest = 0;
};

struct Prompt {
  std::vector<__nv_bfloat16> states;
  std::vector<std::uint8_t> tags;

  std::vector<float> attn_l24;
  std::vector<float> attn_l40;
  std::vector<std::int32_t> vision_rows;
  int sheet_vision_count = 0;
};

struct Batch {
  Prefix prefix;
  std::vector<Prompt> prompts;
};

struct Encoder;
struct Close {
  void operator()(Encoder* encoder) const;
};

WeightPrecision default_precision();
std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer,
                                     WeightPrecision precision, bool allow_pin = true);
std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer);

void set_vram_budget(Encoder& encoder, std::size_t bytes);
void release_scratch(Encoder& encoder);

std::size_t estimate_vram_bytes(WeightPrecision precision, int rows, int vision_rows, int cached_rows,
                                std::size_t vram_budget = 0, bool save_prefix = true);

Batch encode(Encoder& encoder, std::span<const Picture> sheets, std::span<const Clip> clips,
             std::optional<Prefix> cached, cudaStream_t stream, bool save_prefix = true,
             std::string_view picture_label = "<Picture %d>: ");
Batch encode(Encoder& encoder, const Picture& sheet, std::span<const Clip> clips, std::optional<Prefix> cached,
             cudaStream_t stream, bool save_prefix = true,
             std::string_view picture_label = "<Picture %d>: ");

struct Rows {
  int rows = 0;
  int prefix_rows = 0;
  int cached_rows = 0;
  const std::int32_t* segments = nullptr;
  int clips = 0;
  const float2* rope = nullptr;
};

struct AttnCapture {
  int prompt_begin = 0;
  int clip_rows = 0;
  float* l24 = nullptr;
  float* l40 = nullptr;
};

enum class Scatter : std::uint8_t { copy, add };
void scatter(Scatter op, float* h, const __nv_bfloat16* features, const std::int32_t* rows, int count,
             cudaStream_t stream);
linear::Coded rms_norm_quantize_int8(const float* h, const __nv_bfloat16* weight, int rows, float eps, void* memory,
                                     cudaStream_t stream);
void rms_norm_f32_to_bf16(const float* h, const __nv_bfloat16* weight, int rows, float eps, __nv_bfloat16* out,
                          cudaStream_t stream);
void add_residual(float* h, const __nv_bfloat16* delta, std::size_t count, cudaStream_t stream);
void to_bf16(const float* h, __nv_bfloat16* out, std::size_t count, cudaStream_t stream);
void unpack_w4_to_i8(const std::uint8_t* codes, const std::uint16_t* params, int rows, int cols, std::int8_t* out,
                     cudaStream_t stream);
void reduce_prompt_attn(const __nv_bfloat16* clip_qkv, const __nv_bfloat16* prefix_k, int cached_rows, int clip_rows,
                        int prompt_begin, float* out_attn, cudaStream_t stream);
void forward_lm_layer(nn::Ctx& c, int index, const Layer& w, const Rows& rows, float* h, __nv_bfloat16* prefix_kv,
                      const AttnCapture* capture = nullptr, int attn_chunk = k_mlp_chunk,
                      int mlp_chunk_rows = k_mlp_chunk, bool is_single_kv_slot = false);
void forward_lm_layer(nn::Ctx& c, int index, const LayerW4A8& w, const Rows& rows, float* h, __nv_bfloat16* prefix_kv,
                      bool weights_prepared = true, const AttnCapture* capture = nullptr, int attn_chunk = k_mlp_chunk,
                      int mlp_chunk_rows = k_mlp_chunk, bool is_single_kv_slot = false);
void forward_lm_layer(nn::Ctx& c, int index, const LayerNvfp4& w, const Rows& rows, float* h, __nv_bfloat16* prefix_kv,
                      linear::Path proj_path, linear::Path down_path, const AttnCapture* capture = nullptr,
                      int attn_chunk = k_mlp_chunk, int mlp_chunk_rows = k_mlp_chunk, bool is_single_kv_slot = false);

struct Span {
  Picture first, second;
  Grid grid;
};

struct VisionOut {
  __nv_bfloat16* merged = nullptr;
  __nv_bfloat16* deepstack[3] = {};
};

std::size_t vision_bytes(std::span<const Span> spans);
std::size_t vision_bytes_budgeted(std::span<const Span> spans, int max_chunk_patches);
void patchify(std::span<const Span> spans, void* rgb_scratch, float* out, cudaStream_t stream);

void run_vision(Ring& ring, std::span<const Span> spans, void* scratch, const VisionOut& out, cudaStream_t stream);
void run_vision_pieces(Ring& ring, int v_pieces, std::span<const Span> spans, void* scratch, const VisionOut& out,
                       int max_chunk_patches, cudaStream_t stream);

namespace detail {

inline float bf16_to_f32(const __nv_bfloat16& v) noexcept {
  const std::uint16_t bits = static_cast<__nv_bfloat16_raw>(v).x;
  const std::uint32_t u = std::uint32_t(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline __nv_bfloat16 f32_to_bf16(float f) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) <= 0x7f800000u) u += 0x7fffu + ((u >> 16) & 1u);
  __nv_bfloat16_raw raw{};
  raw.x = static_cast<std::uint16_t>(u >> 16);
  return __nv_bfloat16(raw);
}

struct EmbedMeta {
  Dtype dtype = Dtype::bf16;
  std::size_t offset_bytes = 0;
  std::size_t vocab_rows = 0;
  std::vector<float> scales;
};

EmbedMeta read_embed_meta(const Safetensors& checkpoint);
float quant_embed_int8(const __nv_bfloat16* src, std::int8_t* dst, int cols);
void dequant_embed_int8(const std::int8_t* src, float scale, __nv_bfloat16* dst, int cols);
bool is_comfy_nvfp4_checkpoint(const Safetensors& checkpoint);
void swap_fp4_nibbles(const std::uint8_t* src, std::uint8_t* dst, std::size_t bytes);
void repack_swizzled_nvfp4_scales(const std::uint8_t* src_swizzled, std::uint32_t* dst_packed_k64n,
                                  int src_rows, int cols, int dst_row_offset, int dst_total_rows,
                                  float scale_ratio = 1.0f);
void invert_pre_quant_scale(const __nv_bfloat16* src_pre_scale, __nv_bfloat16* dst_smooth_scale, int cols);

std::unique_ptr<Encoder, Close> open_nvfp4_emulated(const std::filesystem::path& checkpoint,
                                                    const std::filesystem::path& tokenizer,
                                                    linear::Path proj_path, linear::Path down_path);
void dequantize_nvfp4_coded_f32(const linear::Coded& x, linear::Path path, float* out, cudaStream_t stream);
void dual_swiglu_f32_to_bf16(const float* gate_up, __nv_bfloat16* out, int rows, int half_cols, cudaStream_t stream);

struct ActObserver {
  void (*observe)(void* ctx, int layer, int proj_idx, const __nv_bfloat16* x, int rows, int cols,
                  cudaStream_t stream) = nullptr;
  void* ctx = nullptr;
};

void accumulate_col_sq_bf16(const __nv_bfloat16* x, int rows, int cols, double* sum_sq, cudaStream_t stream);
void set_act_observer(Encoder& encoder, ActObserver observer);

inline bool source_uses_mmap(const ByteSource& src) noexcept {
  return !src.file || src.file->direct_align_bytes() == 0 || src.file->is_cached(src.offset_bytes, src.bytes);
}

inline void release_mapped_pages(const os::MappedFile& file) noexcept {
  file.advise_dontneed();
  os::trim_working_set(std::size_t(256) << 20);
}

}

}
