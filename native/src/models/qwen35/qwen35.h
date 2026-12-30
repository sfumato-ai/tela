#pragma once

#include "models/common/checkpoint.h"
#include "text/tokenizer.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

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
  bool has_attn_gate = true;
  bool has_qk_norm = true;

  int gdn_k_heads = 16;
  int gdn_v_heads = 48;
  int gdn_head_dim = 128;
  int gdn_conv_k = 4;

  bool is_gguf = false;
  std::string hf_prefix = "model.language_model.";
  std::vector<LayerKind> layer_kinds;

  constexpr int q_dim() const noexcept { return q_heads * head_dim; }
  constexpr int kv_dim() const noexcept { return kv_heads * head_dim; }
  constexpr int gdn_key_dim() const noexcept { return gdn_k_heads * gdn_head_dim; }
  constexpr int gdn_value_dim() const noexcept { return gdn_v_heads * gdn_head_dim; }
  constexpr int gdn_qkv_dim() const noexcept { return 2 * gdn_key_dim() + gdn_value_dim(); }
  constexpr int default_feature_layer() const noexcept {
    return num_layers >= 3 ? (num_layers - 3) : (num_layers > 0 ? num_layers - 1 : 0);
  }

  static Config probe(const checkpoint::Meta& meta, const std::filesystem::path& config_json = {});
};

struct OpenOptions {
  std::size_t vram_budget_bytes = 0;
  int max_layers = 0;
  int device = -1;
  std::filesystem::path config_json;
};

struct EncodeRequest {
  std::span<const std::int32_t> ids;
  std::span<const int> tap_layers = {};
  bool apply_final_norm = false;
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
  const seppia::text::Tokenizer* tokenizer() const noexcept;  // dead-wiring-ok: Wave M1 public encoder API

  EncodeResult encode(const EncodeRequest& req, cudaStream_t stream);  // dead-wiring-ok: Wave M1 public encoder API
  void set_vram_budget(std::size_t bytes);  // dead-wiring-ok: Wave M1 public encoder API
  void evict() noexcept;  // dead-wiring-ok: Wave M1 public encoder API
  std::size_t vram_bytes() const noexcept;  // dead-wiring-ok: Wave M1 public encoder API

 private:
  struct Impl;
  explicit Encoder(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}  // namespace tela::qwen35
