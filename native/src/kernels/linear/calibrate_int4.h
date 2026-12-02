#pragma once

#include "core/arena.h"
#include "core/ring.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::linear::int4 {

using CalibrateProgress = std::function<void(int done, int total, double elapsed_ms, std::string_view key)>;

struct CacheLoraEntry {
  std::string name;
  float strength = 0.f;
  std::uint64_t size = 0;
  std::filesystem::path path = {};
};

struct CacheKeyInputs {
  std::filesystem::path checkpoint;
  std::vector<CacheLoraEntry> fold_loras;
  std::filesystem::path act_scales;
  std::filesystem::path adapter_overlay;
};

int calibration_group_size();
int calibration_rank_for_block(int block_idx, int total_blocks);

std::string compute_cache_key(const CacheKeyInputs& in, std::string_view tag_override = {});

std::filesystem::path default_cache_path(std::string_view key, std::string_view subdir = "w4a4");

std::filesystem::path find_act_scales(const std::filesystem::path& preferred);

class Calibrator {
 public:
  Calibrator(int max_n, int max_k, int rank = default_rank);
  ~Calibrator() = default;
  Calibrator(const Calibrator&) = delete;
  Calibrator& operator=(const Calibrator&) = delete;

  struct RawDeviceOut {
    std::uint8_t* q_weight = nullptr;
    __half* w_scale_nk = nullptr;
    __nv_bfloat16* lora_up = nullptr;
    __nv_bfloat16* lora_down_raw = nullptr;
    __nv_bfloat16* smooth_scale = nullptr;
  };
  RawDeviceOut calibrate_layer(float* w_fp32, const __nv_bfloat16* x_rms_bf16, int n, int k, int layer_idx,
                               const Weight& heap_out, cudaStream_t stream);

 private:
  struct SvdScratch;
  void orthonormalize(const float* m_in, int rows, float* q_out, SvdScratch& s, cudaStream_t stream);
  void run_randomized_svd(float* w_fp32, __nv_bfloat16* up_dev, int layer_idx, int niter, std::uint64_t seed_salt,
                          SvdScratch& s, cudaStream_t stream);

  Arena scratch_;
  int max_n_ = 0, max_k_ = 0, rank_ = 64, q_ = 80;
  float *d_r_ = nullptr, *d_y_ = nullptr, *d_q_ = nullptr, *d_z_ = nullptr, *d_b_ = nullptr, *d_small_ = nullptr;
  float *d_up_f32_ = nullptr, *d_dn_f32_ = nullptr, *d_wrms_ = nullptr, *d_hweight_ = nullptr, *d_rnorm_ = nullptr;
  __half* d_wscale_nk_ = nullptr;
  __nv_bfloat16* d_dn_raw_ = nullptr;
  void* d_blas_ws_ = nullptr;
  std::size_t blas_ws_bytes_ = 0;
};

struct LayerSpec {
  std::string prefix;
  int n = 0, k = 0;
  int rank = default_rank;
};

struct RawTensorSpec {
  std::string name;
  const char* dtype = "BF16";
  std::vector<std::int64_t> shape;
  std::uint64_t bytes = 0;
};

class W4A4StreamWriter {
 public:

  W4A4StreamWriter(const std::filesystem::path& final_path, const std::vector<LayerSpec>& layers,
                   int rank = default_rank);

  W4A4StreamWriter(const std::filesystem::path& final_path, const std::vector<RawTensorSpec>& prefix_tensors,
                   const std::vector<LayerSpec>& layers, int rank, int group_size,
                   std::string_view format = "tela_w4a4_v1", bool self_contained = true,
                   const std::vector<std::pair<std::string, std::string>>& extra_meta = {});

  ~W4A4StreamWriter();
  W4A4StreamWriter(const W4A4StreamWriter&) = delete;
  W4A4StreamWriter& operator=(const W4A4StreamWriter&) = delete;

  void write_host(const void* host_ptr, std::size_t bytes);

  void write_layer(const LayerSpec& spec, const Calibrator::RawDeviceOut& raw, cudaStream_t stream);

  void finish();

 private:
  std::filesystem::path final_path_, tmp_path_;
  int rank_ = 32;
  int group_size_ = default_group_size;
  std::uint64_t expected_bytes_ = 0;
  std::uint64_t bytes_written_ = 0;
  std::FILE* fp_ = nullptr;
  std::vector<char> io_buf_;
  std::unique_ptr<Pinned> host_stage_;
  std::size_t host_stage_bytes_ = 0;
  bool finished_ = false;

  void init_stream(const std::vector<RawTensorSpec>& prefix_tensors, const std::vector<LayerSpec>& layers,
                   std::string_view format, bool self_contained,
                   const std::vector<std::pair<std::string, std::string>>& extra_meta);
  void write_dev(const void* dev_ptr, std::size_t bytes, cudaStream_t stream);
};

}
