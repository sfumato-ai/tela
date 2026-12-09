#pragma once

#include "core/arena.h"
#include "core/cuda_raii.h"
#include "core/math.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/linear.h"
#include "lora/lora.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace h3::quant {

enum class Format : std::uint8_t { w4a4, nvfp4 };

struct LinearSpec {
  std::string key;
  std::string full_key;
  int rows = 0;
  int cols = 0;
  int block_idx = 0;
  int rank = 0;
};

struct LayerBounds {
  int max_rows = 0;
  int max_cols = 0;
  int max_rank = 0;
};

LayerBounds layer_bounds(std::span<const LinearSpec> specs);

std::optional<std::string_view> detect_block_prefix(const Safetensors& file, Format format,
                                                    std::string_view probe_layer,
                                                    std::span<const std::string_view> candidate_roots);

bool has_quant_blocks(const Safetensors& file, Format format, std::string_view probe_layer,
                      std::span<const std::string_view> candidate_roots);

struct ActScalesSpec {
  std::string_view primary_filename;
  std::string_view fallback_filename;
  std::string_view model_label;
};

std::filesystem::path resolve_act_scales(const std::filesystem::path& explicit_path,
                                         const std::filesystem::path& checkpoint, const ActScalesSpec& spec,
                                         bool* used_fallback = nullptr,
                                         std::span<const parse::ModelRoot> model_roots = {});

std::string build_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                            const std::filesystem::path& act_scales_path,
                            const std::filesystem::path& adapter_overlay, std::string_view tag_override = {},
                            const linear::int4::CalibrateOptions* opts_override = nullptr);

std::string nvfp4_cache_tag(int hadamard, int svd_rank, int schema_version, std::string_view calibration);

std::string build_nvfp4_cache_key(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                  const std::filesystem::path& act_scales_path,
                                  const std::filesystem::path& adapter_overlay, int hadamard, int svd_rank,
                                  int schema_version, std::string_view calibration);

std::optional<Safetensors> try_open_nvfp4_cache(const std::filesystem::path& cache_path, int expected_hadamard,
                                                std::string_view expected_cache_tag, std::size_t expected_tensors,
                                                std::string_view probe_layer,
                                                std::span<const std::string_view> candidate_roots);

std::size_t sweep_stale_temps(const std::filesystem::path& cache_dir, std::string_view log_tag = "nvfp4") noexcept;

void verify_convrot_256(const Safetensors& st, std::string_view prefix, int cols);
void read_int8_row_scales(const Safetensors& st, std::string_view prefix, int rows, float* dst);

struct StagedSmall {
  std::vector<std::byte> buf;
  struct Patch {
    std::size_t host_off;
    std::byte* dst_dev;
    std::size_t bytes;
  };
  std::vector<Patch> patches;

  std::byte* alloc_patch(std::byte* dst_dev, std::size_t bytes) {
    const std::size_t off = round_up(buf.size(), std::size_t(16));
    buf.resize(off + bytes);
    patches.push_back({off, dst_dev, bytes});
    return buf.data() + off;
  }

  void append_copies(std::vector<DevCopy>& out) const {
    for (const Patch& p : patches) {
      out.push_back({p.dst_dev, ByteSource{buf.data() + p.host_off, p.bytes, nullptr, 0}});
    }
  }
};

class OnTheFlyInt8Stage {
 public:
  explicit OnTheFlyInt8Stage(const char* note_tag = "int8_otf_upload");
  ~OnTheFlyInt8Stage() noexcept;
  OnTheFlyInt8Stage(const OnTheFlyInt8Stage&) = delete;
  OnTheFlyInt8Stage& operator=(const OnTheFlyInt8Stage&) = delete;

  void init(std::size_t max_raw_bytes, std::size_t blk_bytes);
  void upload_batch(std::span<const DevCopy> copies, cudaStream_t stream);
  void quantize_matrix(const Safetensors& st, const std::string& w_key, int rows, int cols, std::byte* dst_codes,
                       float* dst_scale, cudaStream_t compute_stream);
  void finish(cudaStream_t compute_stream);

  std::byte* blk_dev() const noexcept { return blk_dev_; }

 private:
  Arena arena_;
  std::byte* raw_dev_[2] = {nullptr, nullptr};
  std::byte* blk_dev_ = nullptr;
  gpu::Stream copy_stream_;
  gpu::Event h2d_done_[2];
  gpu::Event compute_done_[2];
  bool slot_busy_[2] = {false, false};
  int next_slot_ = 0;
  PinnedUploader uploader_;
};

namespace detail {

void unlink_corrupt_cache(std::string_view tag, const std::filesystem::path& cache_path,
                          std::string_view reason) noexcept;
int parse_nvfp4_hadamard(const Safetensors& file, const std::filesystem::path& path);
std::string hash_hessian_manifests(const std::filesystem::path& dir);

}

}
