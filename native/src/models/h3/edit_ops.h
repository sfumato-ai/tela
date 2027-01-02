#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::model::edit {

inline constexpr float k_default_held_t = 0.999f;
inline constexpr int k_h3_chunk_t = 5;
inline constexpr int k_default_jacobi_iters = 200;
inline constexpr int k_default_knn_max_rings = 64;
inline constexpr float k_default_knn_row_weight = 0.5f;

enum class Mode : std::uint8_t { none, branch, flowedit };
enum class FillMode : std::uint8_t { auto_, plate, knn };
enum class OpKind : std::uint8_t { move, remove, mirror, retime, renoise, zoom };

struct EditOp {
  OpKind kind = OpKind::move;
  std::filesystem::path mask_path;
  std::filesystem::path protect_path;
  float dx = 0.f;
  float dy = 0.f;
  float scale = 1.f;
  std::vector<float> dx_frames;
  std::vector<float> dy_frames;
  std::vector<float> scale_frames;
  FillMode fill = FillMode::auto_;
  float knn_row_weight = k_default_knn_row_weight;
  int knn_max_rings = k_default_knn_max_rings;
  float renoise_strength = 0.f;
  float keep_low = 0.f;
  int blur_inside = 0;
  float retime_speed = 1.f;
  bool flip_x = true;
  bool flip_y = false;
  std::uint64_t seed = 2;

  bool operator==(const EditOp&) const = default;
};

struct MarginSpec {
  int width = 0;
  bool ramp = false;
  std::vector<std::pair<int, float>> step_weights;

  bool active() const noexcept { return width > 0; }
  bool operator==(const MarginSpec&) const = default;
};

struct CoarseLockSpec {
  int at_step = -1;
  int blur = 2;

  bool active() const noexcept { return at_step >= 0; }
  bool operator==(const CoarseLockSpec&) const = default;
};

struct FlowEditSpec {
  bool enabled = false;
  float redraw_strength = 0.f;
  std::uint64_t seed = 42;

  bool operator==(const FlowEditSpec&) const = default;
};

struct EditPlan {
  Mode mode = Mode::none;
  int start_step = 0;
  int blend_until = 0;
  float held_t = k_default_held_t;
  MarginSpec margin;
  CoarseLockSpec coarse_lock;
  FlowEditSpec flowedit;
  std::vector<EditOp> ops;
  std::vector<int> preview_steps;
  std::filesystem::path save_step_state;

  bool has_sampler_edit() const noexcept {
    return mode != Mode::none || blend_until > 0 || margin.active() || coarse_lock.active() || flowedit.enabled ||
           !ops.empty();
  }
  bool active() const noexcept {
    return has_sampler_edit() || !preview_steps.empty() || !save_step_state.empty();
  }
  bool is_flowedit() const noexcept { return mode == Mode::flowedit || flowedit.enabled; }
  bool operator==(const EditPlan&) const = default;
};

struct PreparedEditState {
  std::vector<float> editable_mask;
  std::vector<float> margin_band;
  std::vector<float> plate_clean;
  std::vector<float> plate_noise;
  std::vector<std::uint8_t> plate_mask;
  std::vector<std::uint8_t> gpu_knn_hole;
  std::vector<std::uint8_t> gpu_knn_exclude;
  float gpu_knn_row_weight = k_default_knn_row_weight;
  int gpu_knn_max_rings = k_default_knn_max_rings;

  bool has_plate() const noexcept { return !plate_mask.empty() && !plate_clean.empty() && !plate_noise.empty(); }
  bool has_margin() const noexcept { return !margin_band.empty(); }
  bool has_gpu_knn() const noexcept { return !gpu_knn_hole.empty(); }
};

EditPlan parse_edit_spec(std::string_view key, std::string_view value, bool allow_at_file = true);
std::vector<int> parse_preview_steps(std::string_view key, std::string_view value);
void validate_plan(const EditPlan& plan, int total_steps = 0);

std::size_t vram_bytes(const EditPlan& plan, std::size_t video_floats, std::size_t total_floats = 0,
                       bool has_plate = false, bool has_margin = false, std::size_t knn_scratch = 0) noexcept;

void signal_from_state(std::span<const float> x, std::span<const float> eps, float sigma, std::vector<float>& m_out);
void noised_state(std::span<const float> m, std::span<const float> eps, float sigma, std::vector<float>& x_out);

void harmonic_fill_jacobi(std::span<float> z_frame, std::span<const std::uint8_t> hole, int c, int h, int w,
                          int iters = k_default_jacobi_iters);

void background_fill_chunked(std::span<const float> m, std::span<const std::uint8_t> subject_mask,
                             std::vector<float>& out, int c, int t, int h, int w, int chunk_t = k_h3_chunk_t,
                             int jacobi_iters = k_default_jacobi_iters);

void knn_fill_rings_cpu(std::span<float> z_io, std::span<const std::uint8_t> hole_mask,
                        std::span<const std::uint8_t> exclude_mask, int c, int t, int h, int w,
                        float row_weight = k_default_knn_row_weight, int max_rings = k_default_knn_max_rings);

void box_blur_2d_cpu(std::span<const float> src, std::vector<float>& dst, int c, int t, int h, int w, int radius);

std::vector<float> compute_margin_band(std::span<const float> editable_mask, int t, int h, int w, int width);
float margin_weight_at(const MarginSpec& margin, int step, int blend_until) noexcept;

struct MoveResult {
  std::vector<std::uint8_t> moved_mask;
  std::vector<std::uint8_t> vacated_mask;
  FillMode resolved_fill = FillMode::knn;
  float background_change = 0.f;
  float seen_share = 0.f;
};

MoveResult apply_move_op_cpu(std::span<float> x_io, std::span<float> eps_io, std::span<const float> clean_src,
                             float sigma, std::span<const std::uint8_t> mask,
                             std::span<const std::uint8_t> protect_mask, const EditOp& op, int c, int t, int h, int w,
                             std::span<const float> fresh_eps, std::vector<float>& plate_clean_out,
                             std::vector<float>& plate_noise_out, std::vector<std::uint8_t>& plate_mask_out);

MoveResult apply_remove_op_cpu(std::span<float> x_io, std::span<float> eps_io, std::span<const float> clean_src,
                               float sigma, std::span<const std::uint8_t> mask, const EditOp& op, int c, int t, int h,
                               int w, std::span<const float> fresh_eps, std::vector<float>& plate_clean_out,
                               std::vector<float>& plate_noise_out, std::vector<std::uint8_t>& plate_mask_out);

void apply_mirror_op_cpu(std::span<float> x_io, std::span<float> eps_io, std::span<const std::uint8_t> mask,
                         const EditOp& op, int c, int t, int h, int w);

void apply_retime_op_cpu(std::span<float> x_io, std::span<float> eps_io, std::span<const std::uint8_t> mask,
                         const EditOp& op, int c, int t, int h, int w);

void apply_renoise_op_cpu(std::span<float> x_io, std::span<float> eps_io, float sigma,
                          std::span<const std::uint8_t> mask, const EditOp& op, int c, int t, int h, int w,
                          std::span<const float> fresh_eps);

}  // namespace tela::model::edit
