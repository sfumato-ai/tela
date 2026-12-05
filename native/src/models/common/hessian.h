#pragma once

#include "core/arena.h"
#include "layout/layout.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace h3::model::hessian {

inline constexpr int k_max_dim = 14336;
inline constexpr int k_default_reservoir_tokens = 256;

enum class Modality : std::uint8_t { video = 0, audio = 1 };

struct LayerSpec {
  std::string name;
  int block = 0;
  int dim = 0;
};

struct GroupSpan {
  int begin = 0;
  int end = 0;
  int group = 0;
};

struct CaptureConfig {
  std::filesystem::path out_dir;
  std::vector<LayerSpec> layers;
  int reservoir_tokens = k_default_reservoir_tokens;
  bool save_safetensors = false;
  int clips = 1;
  std::vector<std::string> group_names = {"video", "audio"};
  int max_dim = 0;
  std::string scales_filename = "act-scales.safetensors";
};

struct LayerStats {
  std::uint64_t tokens = 0;
  double diag_rms_rel_err = 0.0;
};

struct LoadedEntry {
  std::string name;
  std::string file;
  std::uint64_t offset_bytes = 0;
  int dim = 0;
  std::uint64_t tokens = 0;
  double diag_rms_rel_err = 0.0;
};

bool is_audio_kind(layout::Kind kind);
std::size_t upper_tri_elems(int dim);

std::vector<LoadedEntry> read_manifest(const std::filesystem::path& dir);
std::vector<float> load_upper_tri(const std::filesystem::path& dir, const LoadedEntry& entry);
void unpack_upper_tri_f64_dev(const float* tri_dev, double* full_dev, int dim, cudaStream_t stream);

void blend_audio_video_hessian(std::span<const float> h_v, std::span<const float> h_a, int dim, float lambda,
                               std::vector<float>& out, bool packed_upper = false);
void blend_audio_video_hessian_f64(std::span<const double> h_v, std::span<const double> h_a, int dim, double lambda,
                                   std::vector<double>& out, bool packed_upper = false);
std::vector<__nv_bfloat16> build_av_act_scales(std::span<const double> diag_v, std::span<const double> diag_a,
                                               float lambda, float ratio_cap);

class Capture {
 public:
  explicit Capture(const CaptureConfig& cfg);
  Capture(const std::filesystem::path& out_dir, std::vector<LayerSpec> layers, int max_dim, int group_count,
          int reservoir_tokens = k_default_reservoir_tokens);
  ~Capture() = default;
  Capture(const Capture&) = delete;
  Capture& operator=(const Capture&) = delete;

  std::size_t vram_bytes() const noexcept { return arena_.capacity(); }
  int layer_count() const noexcept { return static_cast<int>(cfg_.layers.size()); }
  int group_count() const noexcept { return static_cast<int>(cfg_.group_names.size()); }
  int max_dim() const noexcept { return max_dim_; }

  void record_spans(int layer_idx, const __nv_bfloat16* x_dev, int rows, int row_offset,
                    std::span<const GroupSpan> spans, cudaStream_t stream);
  void record(int layer_idx, const __nv_bfloat16* x_dev, int rows, int row_offset, const layout::Layout& layout,
              cudaStream_t stream);
  void finalize();

  LayerStats stats(int layer_idx, int group_idx) const;
  LayerStats stats(int layer_idx, Modality mod) const { return stats(layer_idx, int(mod)); }
  std::vector<double> x_rms_fp64(int layer_idx, int group_idx) const;
  std::vector<double> x_rms_fp64(int layer_idx, Modality mod) const { return x_rms_fp64(layer_idx, int(mod)); }
  const std::vector<__nv_bfloat16>& reservoir(int layer_idx) const;
  int reservoir_filled(int layer_idx) const;

 private:
  struct GroupAccum {
    std::uint64_t tokens = 0;
    std::uint64_t prior_tokens = 0;
    double diag_rms_rel_err = 0.0;
    std::vector<double> sum_sq;
    bool file_initialized = false;
  };

  struct LayerState {
    std::uint64_t block_offset_bytes = 0;
    std::vector<GroupAccum> groups;
    std::uint64_t reservoir_seen = 0;
    int reservoir_count = 0;
    std::vector<__nv_bfloat16> reservoir;
  };

  void init();
  std::filesystem::path block_bin_path(int group_idx, int block) const;
  void ensure_block_file(int group_idx, int block);
  void flush_gram_to_disk(int layer_idx, int group_idx, cudaStream_t stream);
  void sample_reservoir(int layer_idx, const __nv_bfloat16* x_dev, int rows, cudaStream_t stream);
  void finalize_group(int group_idx);

  CaptureConfig cfg_;
  int max_dim_ = 0;
  std::size_t blas_ws_bytes_ = 0;
  std::size_t stage_floats_ = 0;

  Arena arena_;
  float* d_gram_ = nullptr;
  float* d_stage_ = nullptr;
  double* d_sum_sq_ = nullptr;
  int* d_row_idx_ = nullptr;
  std::byte* d_blas_ws_ = nullptr;

  std::vector<LayerState> states_;
  std::vector<std::uint64_t> block_total_bytes_;
  std::vector<float> h_stage_;
  std::vector<float> h_disk_buf_;
  std::vector<double> h_sum_sq_;
  std::vector<int> prior_clips_;
  bool finalized_ = false;
};

}
