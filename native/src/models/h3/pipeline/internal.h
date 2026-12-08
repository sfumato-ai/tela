#pragma once

#include "core/os.h"
#include "core/safetensors.h"
#include "engine/inpaint.h"
#include "engine/pipeline.h"
#include "lora/lora.h"
#include "models/h3/cache.h"
#include "models/h3/dit.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/options.h"
#include "models/h3/pack.h"
#include "models/h3/stages.h"
#include "plan/plan.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace h3::models::h3 {

using Clock = std::chrono::steady_clock;

inline double since_ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

template <class Fn>
struct ScopeGuard {
  Fn fn;
  ~ScopeGuard() { fn(); }
};

enum class WeightAction : std::uint8_t {
  keep,
  rebranch,
  reload_same_device,
  reload_new_device,
};

enum class PlanAction : std::uint8_t {
  keep,
  reopen,
};

enum class CodecAction : std::uint8_t {
  keep,
  reconfigure_preload,
  reset,
};

enum class RefLoraAction : std::uint8_t {
  keep,
  reload,
};

enum class CacheAction : std::uint8_t {
  keep,
  reset,
};

struct ConfigureState {
  bool configured = false;
  bool is_ready = false;
  bool has_audio = true;
  model::HeadKind head_kind = model::HeadKind::plain;
  model::Options options;
  gpu::Precision precision{};
  std::vector<lora::File> effective_loras;
};

struct ConfigurePlan {
  bool first_configure = false;
  bool had_prev_branches = false;
  WeightAction weights = WeightAction::keep;
  PlanAction attention_plan = PlanAction::keep;
  CodecAction codecs = CodecAction::keep;
  RefLoraAction ref_lora = RefLoraAction::keep;
  CacheAction cache = CacheAction::keep;
  std::filesystem::path effective_image_vae;

  bool reloads_weights() const noexcept {
    return weights == WeightAction::reload_same_device || weights == WeightAction::reload_new_device;
  }
};

struct ProgressRelay {
  h3_progress_fn fn = nullptr;
  void* ctx = nullptr;
  const std::atomic<bool>* cancel = nullptr;
  h3_progress_event base{};

  void emit(h3_stage stage, double stage_ms = 0.0) {
    if (!fn) return;
    h3_progress_event ev = base;
    ev.stage = stage, ev.stage_ms = stage_ms;
    fn(ctx, &ev);
  }
};

struct CanvasState {
  bool active = false;
  int frames = 0;
  int width = 0;
  int height = 0;
  engine::inpaint::CropPlan crop_plan;
  std::vector<std::uint8_t> orig_rgb;
  std::vector<float> orig_mask;
  std::vector<std::uint8_t> render_rgb;
  std::vector<float> render_mask;
  std::vector<float> audio;
  engine::Canvas encoded;
};

struct RenderState {
  h3_inputs eff{};
  std::vector<h3_video> eff_guides;
  engine::PackSettings eff_pack;
  plan::Settings eff_attn;
  model::Request request;
  engine::Geometry geometry;
  engine::WindowPlan wplan;
  engine::WindowSchedule window_schedule;
  engine::WindowPackContext wpacked;
  std::vector<model::ContextWindow> ctx_windows;
  ProgressRelay relay;
  engine::Picture first_frame_pic;
  engine::Picture last_frame_pic;
  engine::KeyframeInputs keyframes;
  CanvasState canvas;
  std::vector<engine::RefModBlock> refmod_blocks;
  std::string name = "render";
  double prompt_ms = 0, sheet_ms = 0, guide_ms = 0, sound_ms = 0, keyframe_ms = 0;
  std::size_t dit_peak_bytes = 0;
};

void write_text(const std::string& text);
bool same_file_path(const std::filesystem::path& a, const std::filesystem::path& b);
plan::Settings effective_attention(const model::Options& options);
ConfigurePlan plan_configure(const ConfigureState& cur, const model::Options& next, const gpu::Precision& next_precision,
                             std::span<const lora::File> next_eff);

std::size_t effective_budget_bytes(const model::Model& model, int device, std::size_t vram_budget_bytes);
void release_dit_host_pins(model::Model& model, cudaStream_t stream);
void park_heaps(model::Model& model, cudaStream_t stream, const char* reason = nullptr);
void ensure_vram(model::Model& model, int device, std::size_t vram_budget_bytes, cudaStream_t stream,
                 std::size_t need_bytes, std::size_t headroom_bytes, const char* reason = "ensure_vram");

void check_canvas_options(const model::Options& opts);
void prepare_canvas(const model::Options& opts, const engine::PackSettings& pack, h3_inputs& eff, CanvasState& canvas,
                    engine::inpaint::CanvasMedia& cm);
void encode_canvas(const model::Options& opts, model::Model& model, engine::Codecs& codecs, const engine::Geometry& g,
                   CanvasState& canvas, cudaStream_t stream, engine::RenderResult& out);
void composite_canvas(const CanvasState& canvas, const engine::MaskSpec& mask, engine::Decoded& decoded);

void resolve_inputs(const model::Options& opts, const model::Model& model, RenderState& s);
void run_conditioning_and_pack(const model::Options& opts, model::Model& model, engine::Codecs& codecs,
                               engine::Cache& cache, cudaStream_t stream, RenderState& s, engine::RenderResult& out);

void validate_options(const engine::Options& common);
void quantize_model(const engine::Options& common, const std::filesystem::path& out_path, cudaStream_t stream,
                    h3_progress_fn fn, void* ctx);

class Pipeline final : public engine::Pipeline {
 public:
  Pipeline() = default;
  ~Pipeline() override;

  engine::ModelSpec spec() const override;
  engine::RenderMeta meta() const override;
  void configure(const engine::Options& common, const gpu::Profile&, cudaStream_t stream, h3_progress_fn fn,
                 void* ctx) override;
  engine::RenderResult render(const h3_inputs& in, cudaStream_t stream, h3_progress_fn fn, void* ctx) override;
  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_flag_ = flag; }
  void free_vram(cudaStream_t stream) override;
  void release_vram(cudaStream_t stream) noexcept override { release_resources(stream); }

 private:
  struct ConfigureStage;

  void check_cancelled() const;
  void release_resources(cudaStream_t stream) noexcept;
  void stop_text_prefault() noexcept;
  void start_text_prefault(const std::filesystem::path& text_encoder);
  bool can_preload_codecs(const model::Options& opts) const;
  engine::Codecs& ensure_codecs(cudaStream_t stream = nullptr);
  void stage_weights(const ConfigurePlan& plan, const std::filesystem::path& overlay,
                     std::span<const lora::File> next_eff, ConfigureStage& stage, cudaStream_t stream,
                     h3_progress_fn fn, void* ctx, bool& weights_released, bool& rebranch_started);
  void stage_codecs(const ConfigurePlan& plan, ConfigureStage& stage, cudaStream_t stream);
  void commit_configure(const ConfigurePlan& plan, ConfigureStage& stage) noexcept;
  void write_banner(double ready_s) const;
  model::Result run_dit(RenderState& s, const h3_inputs& in, cudaStream_t stream, engine::RenderResult& out);
  engine::Decoded decode_outputs(RenderState& s, const model::Result& dit_res, cudaStream_t stream,
                                 engine::RenderResult& out);

  model::Options options_;
  model::Model model_;
  std::unique_ptr<engine::Codecs> codecs_;
  engine::Cache cache_;
  std::optional<Safetensors> prefault_text_;
  os::AsyncPrefaulter text_prefaulter_;
  std::string gpu_name_;
  bool configured_ = false;
  bool is_ready_ = false;
  const std::atomic<bool>* cancel_flag_ = nullptr;
};

}
