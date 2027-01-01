#pragma once

#include "models/common/checkpoint.h"
#include "text/tokenizer.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::qwen35 {

enum class LayerKind : std::uint8_t {
  gdn = 0,
  full_attn = 1,
};

struct VisionConfig {
  int depth = 0;
  int hidden = 0;
  int heads = 0;
  int head_dim = 0;
  int ffn = 0;
  int out_hidden = 0;
  int patch_size = 16;
  int temporal_patch = 2;
  int spatial_merge = 2;
  int pos_grid = 48;
  float eps = 1e-6f;
  std::string prefix;

  constexpr bool valid() const noexcept { return depth > 0 && hidden > 0 && heads > 0 && head_dim > 0; }
  constexpr int patch_cols() const noexcept {
    return static_cast<int>(static_cast<std::int64_t>(3) * temporal_patch * patch_size * patch_size);
  }
  constexpr int merged_cols() const noexcept {
    return static_cast<int>(static_cast<std::int64_t>(hidden) * spatial_merge * spatial_merge);
  }
};

struct Config {
  int num_layers = 0;
  int hidden = 0;
  int inter = 0;
  int vocab = 0;

  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 256;
  int rotary_dim = 64;
  int full_attn_interval = 4;
  float rope_theta = 10000000.0f;
  float rms_eps = 1e-6f;
  std::array<int, 3> mrope_section = {11, 11, 10};
  bool mrope_interleaved = true;
  bool has_attn_gate = true;
  bool has_qk_norm = true;

  int gdn_k_heads = 16;
  int gdn_v_heads = 48;
  int gdn_head_dim = 128;
  int gdn_conv_k = 4;

  bool is_gguf = false;
  std::string hf_prefix = "model.language_model.";
  std::vector<LayerKind> layer_kinds;
  VisionConfig vision;

  constexpr int q_dim() const noexcept { return q_heads * head_dim; }
  constexpr int kv_dim() const noexcept { return kv_heads * head_dim; }
  constexpr int gdn_key_dim() const noexcept { return gdn_k_heads * gdn_head_dim; }
  constexpr int gdn_value_dim() const noexcept { return gdn_v_heads * gdn_head_dim; }
  constexpr int gdn_qkv_dim() const noexcept { return 2 * gdn_key_dim() + gdn_value_dim(); }
  constexpr int default_feature_layer() const noexcept {
    return num_layers >= 3 ? (num_layers - 3) : (num_layers > 0 ? num_layers - 1 : 0);
  }

  static Config probe(const checkpoint::Meta& meta, const std::filesystem::path& config_json = {},
                      const seppia::weights::gguf::File* vision_gguf = nullptr);
};

struct OpenOptions {
  std::size_t vram_budget_bytes = 0;
  int max_layers = 0;
  int device = -1;
  std::filesystem::path config_json;
  std::filesystem::path mmproj_path;
};

struct ImageRef {
  const std::uint8_t* rgb = nullptr;
  int width = 0;
  int height = 0;
  int token_offset = 0;
  int grid_h = 0;
  int grid_w = 0;
  const std::uint8_t* rgb1 = nullptr;
};

struct VisionTokenSpan {
  int token_offset = 0;
  int rows = 0;
  std::span<const __nv_bfloat16> data = {};
};

struct VisionEncodeResult {
  std::vector<float> tokens;
  int rows = 0;
  int dim = 0;
};

struct EncodeRequest {
  std::span<const std::int32_t> ids;
  std::span<const int> tap_layers = {};
  bool apply_final_norm = false;
  std::span<const ImageRef> images = {};
  std::span<const std::int32_t> pos_t = {};
  std::span<const std::int32_t> pos_h = {};
  std::span<const std::int32_t> pos_w = {};
  const std::atomic<bool>* cancel = nullptr;
  std::span<const VisionTokenSpan> vision_tokens = {};
};

struct EncodeResult {
  std::vector<std::vector<__nv_bfloat16>> taps;
  int tokens = 0;
  int hidden = 0;
};

class Encoder {
 public:
  static std::unique_ptr<Encoder> open(const std::filesystem::path& checkpoint,  // dead-wiring-ok: Wave M1 public encoder API
                                       const std::filesystem::path& tokenizer_path = {},
                                       const OpenOptions& opts = {});

  ~Encoder() noexcept;
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;
  Encoder(Encoder&& other) noexcept;
  Encoder& operator=(Encoder&& other) noexcept;

  const Config& config() const noexcept;  // dead-wiring-ok: Wave M1 public encoder API
  int loaded_layers() const noexcept;  // dead-wiring-ok: Wave M1 public encoder API
  int default_feature_layer() const noexcept;  // dead-wiring-ok: Wave M1 public encoder API
  bool is_streamed() const noexcept;  // dead-wiring-ok: Wave M1 public encoder API
  bool is_double_buffered() const noexcept;
  bool has_vision() const noexcept;  // dead-wiring-ok: public encoder capability check
  const seppia::text::Tokenizer* tokenizer() const noexcept;  // dead-wiring-ok: Wave M1 public encoder API

  EncodeResult encode(const EncodeRequest& req, cudaStream_t stream);  // dead-wiring-ok: Wave M1 public encoder API
  VisionEncodeResult encode_vision(std::span<const ImageRef> images, cudaStream_t stream);
  void set_vram_budget(std::size_t bytes);  // dead-wiring-ok: Wave M1 public encoder API
  void evict() noexcept;  // dead-wiring-ok: Wave M1 public encoder API
  std::size_t vram_bytes() const noexcept;  // dead-wiring-ok: Wave M1 public encoder API
  std::size_t pin_bytes() const noexcept;
  static std::size_t estimate_pin_bytes(const std::filesystem::path& checkpoint,
                                        const std::filesystem::path& config_json = {},
                                        const std::filesystem::path& mmproj_path = {});

 private:
  struct Impl;
  explicit Encoder(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tela::qwen35
