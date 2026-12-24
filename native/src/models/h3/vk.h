#pragma once

#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "nn/vk.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace tela::h3_vk {

inline constexpr float k_default_shift_video = 12.0f;
inline constexpr float k_default_shift_audio = 3.0f;
inline constexpr std::array<float, 7> k_default_sigmas = {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};

struct PddBlend {
  int start = 0;
  int count = 1;
  std::array<float, 64> weights{1.0f};
};

float shift_sigma(float sigma, float from, float to) noexcept;
std::vector<float> pdd_grid(int pdd_steps, float flow_shift = k_default_shift_video);
PddBlend plan_pdd_blend(std::span<const float> pdd_sigmas, int pdd_steps, float cur_v, float next_v,
                        float shift_from = k_default_shift_video, float shift_to = k_default_shift_video);
std::vector<float> build_video_sigmas(const std::vector<float>& pdd_sigmas, int explicit_steps, float shift_video);
double time_span(int latent_frames) noexcept;
std::vector<float> build_rope_cs(int l_text, int frames, int h_lat, int w_lat, int audio_streams, int audio_t,
                                 int head_dim, std::span<const float> inv_freq, double time_offset = 0.0);

struct VideoRefLatent {
  std::vector<float> latent_cthw;
  int frames = 1;
  int h_lat = 0;
  int w_lat = 0;
  float strength = 1.0f;
  bool is_sheet = false;
};

struct AudioRefLatent {
  std::vector<float> latent_cst;
  int steps = 0;
  float strength = 1.0f;
};

std::vector<float> build_rope_cs(int l_text, int frames, int h_lat, int w_lat, int audio_streams, int audio_t,
                                 int head_dim, std::span<const float> inv_freq, double time_offset,
                                 std::span<const VideoRefLatent> video_refs,
                                 std::span<const AudioRefLatent> audio_refs);

enum class StepCacheMode : std::uint8_t { off, tea, taylor, liteca };

struct StepCacheState {
  StepCacheMode mode = StepCacheMode::off;
  float threshold = 0.25f;
  float alpha = 0.5f;
  float accum_delta = 0.0f;
  std::vector<float> prev_input;
  std::vector<float> prev_output;
  std::vector<float> prev2_output;
  int hits = 0;

  void reset() noexcept {
    accum_delta = 0.0f;
    prev_input.clear();
    prev_output.clear();
    prev2_output.clear();
    hits = 0;
  }
};

struct ForwardOptions {
  const vk_ops::SparkParams* spark = nullptr;
  std::uint64_t slg_block_mask = 0;
  std::span<const VideoRefLatent> video_refs{};
  std::span<const AudioRefLatent> audio_refs{};
  std::span<const std::uint8_t> text_tags{};
  std::span<const float> dial_shift{};
  std::span<const float> dial_cond_bias{};
  float visual_aug = 0.999f;
  float audio_aug = 1.0f;
  double rope_time_offset = 0.0;
  StepCacheState* step_cache = nullptr;
  void (*on_block)(void* ctx, int block, int blocks) = nullptr;
  void* on_block_ctx = nullptr;
};

struct Config {
  std::string prefix = "model.diffusion_model.";
  int hidden = 0;
  int inner = 0;
  int heads = 0;
  int head_dim = 128;
  int ffn = 0;
  int layers = 0;
  int video_in = 0;
  int audio_in = 32;
  int audio_streams = 2;
  int text_dim = 0;
  int curve_rows = 0;
  int curve_dim = 0;
  int rope_freqs = 16;
  int pdd_steps = 1;
  int pdd_audio_steps = 1;
  bool has_audio = false;
  bool unpruned_adaln = false;
  int group_size = 256;
  float rms_eps = 1e-5f;
  vk_nn::WeightFormat format = vk_nn::WeightFormat::bf16;
  std::vector<float> pdd_sigmas;

  static bool matches(const Safetensors& st) noexcept;
  static Config probe(const Safetensors& st);
};

struct Block {
  vk::Buffer norm1_w{}, norm2_w{};
  vk::Buffer q_norm_w{}, k_norm_w{};
  vk_nn::Linear adaln_proj{};
  vk_nn::Linear qkv_lin{}, out_lin{}, fc1_lin{}, fc2_lin{};
  vk_nn::LinearW4A4 qkv_w4{}, out_w4{}, fc1_w4{}, fc2_w4{};
  bool is_w4a4 = false;
  bool qkv_convrot = false;
  bool out_convrot = false;
  bool fc1_convrot = false;
  bool fc2_convrot = false;
};

struct RefinerBlock {
  vk::Buffer norm1_w{}, norm2_w{};
  vk::Buffer q_norm_w{}, k_norm_w{};
  vk_nn::Linear qkv{}, out{}, fc1{}, fc2{};
};

struct AvOutput {
  std::vector<float> video;
  std::vector<float> audio;
};

class Dit {
 public:
  Dit() noexcept = default;
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;
  Dit(Dit&&) noexcept = default;
  Dit& operator=(Dit&&) noexcept = default;

  static Dit load(vk::Context& ctx, const std::filesystem::path& path, int max_blocks = -1,
                  const vk_lora::Stack* lora = nullptr);
  static Dit load(vk::Context& ctx, const Safetensors& st, int max_blocks = -1,
                  const vk_lora::Stack* lora = nullptr);

  const Config& config() const noexcept { return cfg_; }
  int loaded_blocks() const noexcept { return static_cast<int>(blocks_.size()); }

  std::vector<float> forward_latent(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& video_lat_cthw,
                                    const std::vector<float>& text_cond, int frames, int h_lat, int w_lat,
                                    float sigma = 1.0f, int pdd_step = 0,
                                    const vk_ops::SparkParams* spark = nullptr) const;

  AvOutput forward_av(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& video_lat_cthw,
                      const std::vector<float>& audio_lat_cst, const std::vector<float>& text_cond, int frames,
                      int h_lat, int w_lat, int audio_t, float sigma = 1.0f, int pdd_step = 0,
                      const vk_ops::SparkParams* spark = nullptr) const;

  AvOutput forward_av_step(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& video_lat_cthw,
                           const std::vector<float>& audio_lat_cst, const std::vector<float>& text_cond, int frames,
                           int h_lat, int w_lat, int audio_t, float sigma, float sigma_next,
                           float shift_video = k_default_shift_video, float shift_audio = k_default_shift_audio,
                           const vk_ops::SparkParams* spark = nullptr) const;

  AvOutput forward_av_step(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& video_lat_cthw,
                           const std::vector<float>& audio_lat_cst, const std::vector<float>& text_cond, int frames,
                           int h_lat, int w_lat, int audio_t, float sigma, float sigma_next, float shift_video,
                           float shift_audio, const ForwardOptions& opts) const;

 private:
  Config cfg_{};
  std::vector<float> curve_table_;
  std::vector<float> inv_freq_;
  vk_nn::Linear video_patch_proj_{};
  vk_nn::Linear audio_patch_proj_{};
  vk_nn::Linear condition_proj_{};
  std::vector<RefinerBlock> refiner_blocks_;
  vk::Buffer refiner_final_norm_{};
  vk::Buffer final_norm_{};
  vk_nn::Linear final_adaln_proj_{};
  vk_nn::Linear final_video_out_{};
  vk_nn::Linear final_audio_out_{};
  std::vector<Block> blocks_;

  struct StepWorkspace {
    vk::Arena arena{};
    std::size_t arena_cap = 0;
    vk::Buffer d_curve{};
    vk::Buffer d_lat{};
    vk::Buffer d_out{};
    vk::Buffer d_aud_rows{};
    vk::Buffer d_rope{};
    std::vector<int> rope_key;
    double rope_time_offset = 0.0;
    vk::Buffer d_text_refined{};
    int cached_l_text = 0;
    std::vector<float> cached_text_cond;
    std::vector<float> cached_dial_bias;
    std::vector<float> cached_dial_shift;
  };
  mutable std::unique_ptr<StepWorkspace> ws_{};
};

}
