#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "core/ring.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "models/h3/layout.h"
#include "lora/lora.h"
#include "lora/ref_branch.h"
#include "models/common/sampler.h"
#include "models/h3/config.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::model {

inline constexpr plan::ModelDims k_plan_dims{block_count, heads, head_dim, hidden};

struct DitGraphCache;
namespace hessian { class Capture; struct LayerSpec; }

enum class Sampler : std::uint8_t {
  lcm,
  euler,
  piflow,
};
inline constexpr std::pair<std::string_view, Sampler> sampler_names[] = {
    {"lcm", Sampler::lcm}, {"euler", Sampler::euler}, {"piflow", Sampler::piflow}};
int noise_count(Sampler sampler, int steps);

struct Request {
  layout::Layout layout;
  std::vector<__nv_bfloat16> text;
  std::vector<float> cond_video;
  std::vector<float> cond_audio;
  float visual_aug = 0, audio_aug = 0;
  std::vector<float> video;
  int video_t = 0, video_h = 0, video_w = 0;
  std::vector<float> audio;
  int audio_t = 0;
  float audio_scale = 1;
  std::vector<float> noise_video, noise_audio;
  std::vector<float> clean_video, clean_audio;
  std::vector<float> mask_video, mask_audio;
  std::vector<std::vector<float>> step_noise_video, step_noise_audio;
  std::vector<float> sigmas;
  Sampler sampler = Sampler::lcm;
  float shift_video = 0, shift_audio = 0;
  std::vector<__nv_bfloat16> text_uncond;
  layout::Layout layout_uncond;
  float cfg_scale = 0.f;
  std::filesystem::path dwd_adapter;
  float keyframe_until = 0.f;
  layout::Layout layout_no_kf;
  layout::Layout layout_uncond_no_kf;
  int cond_video_no_kf_rows = 0;
  bool diff_diffusion = false;
  int min_timesteps = 0, min_ranges = 0;
  bool force_row_mod = false, force_video_head_t = false;

  bool use_no_kf_layout(float sigma) const noexcept {
    return layout_no_kf.rows > 0 && keyframe_until > 0.f && sigma < keyframe_until;
  }
  const layout::Layout& active_layout(float sigma) const noexcept {
    return use_no_kf_layout(sigma) ? layout_no_kf : layout;
  }
};

struct Result {
  std::vector<float> video, audio;
  double refiner_ms = 0;
  std::vector<double> step_ms;
  std::vector<std::uint8_t> dwd_frames;
  int dwd_frame_count = 0, dwd_width = 0, dwd_height = 0;
};

struct Block {
  linear::Weight qkv, out, fc1, fc2;
  std::array<std::span<const lora::Factors>, 4> branch;
  const __nv_bfloat16 *norm1 = nullptr, *norm2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
  const __nv_bfloat16* adaln = nullptr;
  const float* adaln_bias = nullptr;
};

struct RefinerBlock {
  linear::Weight qkv, out, fc1, fc2;
  std::array<std::span<const lora::Factors>, 4> branch;
  const __nv_bfloat16 *norm1 = nullptr, *norm2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct Weights {
  std::array<Block, block_count> blocks;
  std::array<RefinerBlock, refiner_block_count> refiner;
  linear::Weight condition;
  std::span<const lora::Factors> condition_branch;
  const __nv_bfloat16* refiner_norm = nullptr;
  const __nv_bfloat16 *video_patch = nullptr, *audio_patch = nullptr;
  const float *video_patch_bias = nullptr, *audio_patch_bias = nullptr;
  const float* curve_table = nullptr;
  const float* inv_freq = nullptr;
  const __nv_bfloat16 *head_norm = nullptr, *head_adaln = nullptr;
  const float* head_adaln_bias = nullptr;
  bool has_audio = true;
  int pdd_steps = 1;
  int pdd_audio_steps = 1;
  std::vector<float> pdd_sigmas;
  const __nv_bfloat16 *video_head = nullptr, *audio_head = nullptr;
  const float *video_head_bias = nullptr, *audio_head_bias = nullptr;
  __nv_bfloat16* video_head_dyn = nullptr;
  float* video_head_dyn_bias = nullptr;
  __nv_bfloat16* audio_head_dyn = nullptr;
  float* audio_head_dyn_bias = nullptr;
  std::vector<lora::Factors> branch_factors;
  std::array<std::size_t, block_count> block_offset{};
  std::array<std::size_t, block_count> block_bytes{};
  std::size_t non_block_bytes = 0;
};

struct Latents {
  float* noise = nullptr;
  float* clean = nullptr;
  float* mask = nullptr;
  float* step_noise = nullptr;
  std::size_t video_floats = 0, floats = 0;
};

struct Buffers {
  Latents latents;
  __nv_bfloat16* text_states = nullptr;
  float *cond_video = nullptr, *cond_audio = nullptr;
  double* positions = nullptr;
  float* curve_t = nullptr;

  float *x = nullptr, *x_in = nullptr, *denoised = nullptr;
  __nv_bfloat16* text = nullptr;
  __nv_bfloat16* rope = nullptr;
  float* curve = nullptr;
  norm::Range* ranges = nullptr;
  int timesteps = 0, range_count = 0;
  void* plan_state = nullptr;

  __nv_bfloat16* text_rope = nullptr;
  std::int32_t* text_order = nullptr;
  norm::Range* text_range = nullptr;
  float *zeros = nullptr, *ones = nullptr;

  __nv_bfloat16* h = nullptr;
  float *video_rows = nullptr, *audio_rows = nullptr;
  __nv_bfloat16 *attn = nullptr, *y = nullptr;
  float *adaln = nullptr, *head_adaln = nullptr, *head_rows = nullptr;
  void *attn_scratch = nullptr, *out_scratch = nullptr, *mlp_scratch = nullptr;
  void *plan_scratch = nullptr, *ref_branch_scratch = nullptr, *stream_ring = nullptr;
  std::size_t attn_scratch_bytes = 0;
  std::size_t out_scratch_bytes = 0;
  std::size_t mlp_scratch_bytes = 0;
  std::size_t attn_ws_bytes = 0;
  int swiglu_chunk = mlp_rows;
  int qkv_chunk = 0;
  int qkv_cfg_branch = 0;
  float* qkv_stats = nullptr;
  float* qkv_v_peak_next = nullptr;
  std::array<bool, block_count * 2> qkv_stats_valid{};
  float* step_curve = nullptr;
  norm::Range* step_ranges = nullptr;
  int step_ranges_cap = 0;
  std::int32_t* row_mod = nullptr;
  std::int32_t* step_row_mod = nullptr;
  int row_mod_stride = 0;
  std::int32_t* video_head_t = nullptr;
  int video_head_stride = 0;
  bool use_step_staging = false;
};

struct Progress {
  void* ctx = nullptr;
  void (*on_block)(void* ctx, int step, int steps, int block, int blocks, cudaStream_t stream) = nullptr;
  void (*on_step_x0)(void* ctx, int step, int steps, const float* denoised, bool is_device,
                     int video_t, int video_h, int video_w, double step_ms, cudaStream_t stream) = nullptr;
};

struct Model {
  gpu::Profile profile;
  Heap heap;
  Heap branch_heap;
  Arena arena;
  Buffers buffers;
  plan::Resources plan;
  Weights weights;
  std::size_t vram_budget = 0;
  int resident_blocks = block_count;
  Progress* progress = nullptr;
  hessian::Capture* hessian_capture = nullptr;
  Pieces stream_pieces;
  std::unique_ptr<Pinned> refiner_pinned;
  std::unique_ptr<lora::RefBranch> ref_lora;
  std::unique_ptr<DitGraphCache> graph_cache;

  Model();
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
};

std::vector<lora::Linear> linears();
std::vector<hessian::LayerSpec> default_dit_layers(int blocks = block_count);

using CalibrateProgress = std::function<void(int done, int total, double elapsed_ms, std::string_view key)>;

struct W4A4LoadOptions {
  std::filesystem::path act_scales;
  std::filesystem::path hessians_dir;
  std::filesystem::path adapter_overlay;
  std::filesystem::path explicit_models_dir;
  std::size_t vram_budget = 0;
  bool nvfp4_hadamard = false;
  CalibrateProgress on_calibrate;
};

struct PddConfig {
  int steps = 1;
  int audio_steps = 1;
  std::vector<float> sigmas;
};
struct PddSpan {
  int start = 0;
  int stop = 1;
};
struct PddBlend {
  int start = 0;
  int count = 1;
  std::array<float, 64> weights{1.f};
};
PddConfig parse_pdd_config(std::string_view config_json, std::int64_t video_out_rows = 0,
                           std::int64_t audio_out_rows = 0);
std::vector<float> pdd_grid(int pdd_steps, float flow_shift);
PddSpan pdd_span(std::span<const float> grid, int pdd_steps, float sigma, float sigma_next);
PddBlend plan_pdd_blend(std::span<const float> grid, int pdd_steps, float sigma, float sigma_next);
PddBlend plan_pdd_audio_blend(std::span<const float> pdd_sigmas, int pdd_audio_steps, float cur_v, float next_v,
                              float shift_video, float shift_audio, float audio_scale);

bool has_w4a4_blocks(const Safetensors& file);
bool is_self_contained_w4a4(const Safetensors& file);
bool has_nvfp4_blocks(const Safetensors& file);
bool is_self_contained_nvfp4(const Safetensors& file);

void load(Model& model, const std::filesystem::path& checkpoint, const lora::Stack& stack, cudaStream_t stream,
          const W4A4LoadOptions& w4a4 = {});

void export_self_contained_w4a4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                const std::filesystem::path& out_path, cudaStream_t stream,
                                const W4A4LoadOptions& w4a4 = {});

void export_self_contained_nvfp4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                 const std::filesystem::path& out_path, cudaStream_t stream,
                                 const W4A4LoadOptions& opts = {});

void attach_branches(Model& model, const lora::Stack& stack, cudaStream_t stream);

void prepare(Model& model, const Request& request, const plan::Settings& attention, std::size_t stage_bytes,
             cudaStream_t stream = nullptr);

struct Modulation {
  std::vector<float> timesteps;
  std::vector<norm::Range> ranges;
  std::vector<std::int32_t> row_mod;
  std::vector<std::int32_t> video_head_t;
  int video_t = 0, audio_t = 0;
  bool use_row_mod = false;
};
float diff_threshold_for_step(const Request& request, int step, bool for_output = false) noexcept;
Modulation assign_modulation(const Request& request, float sigma, float diff_threshold = -1.f);

void run_refiner(Model& model, const __nv_bfloat16* states, int rows, __nv_bfloat16* text, cudaStream_t stream);

Block rebase_block(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base);

void run_block(Model& model, const Block& block, const plan::Position& at, const Modulation& mod,
               const plan::Settings& attention, __nv_bfloat16* h, cudaStream_t stream,
               const layout::Layout* h3_layout = nullptr);
void run_block(Model& model, const plan::Position& at, const Modulation& mod, const plan::Settings& attention,
               __nv_bfloat16* h, cudaStream_t stream, const layout::Layout* h3_layout = nullptr);

void evaluate(Model& model, const Request& request, int step, const plan::Settings& attention, const float* x_in,
              float* denoised, cudaStream_t stream);

void mask_input(const Request& request, const Latents& latents, int step, const float* x, float* x_in, cudaStream_t stream);
void mask_output(const Latents& latents, float* denoised, cudaStream_t stream);
void mask_output(const Request& request, const Latents& latents, int step, float* denoised, cudaStream_t stream);

void step_lcm(const Request& request, const Latents& latents, int step, const float* denoised, float* x,
              cudaStream_t stream);

Result render(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream);

}
