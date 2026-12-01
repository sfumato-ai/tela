// The engine's stage list: encode -> pack -> sample (model::render) -> decode. Stage outputs are plain host tensors; no stage
// reaches back into another, so a cache of encode's output sits cleanly at the encode -> pack boundary.
// geometry() is the one place the sizes of a render are decided; encode and pack both read its answer.
#pragma once

#include "core/arena.h"
#include "core/config.h"
#include "engine/codecopsd.h"
#include "h3/engine.h"
#include "models/dit/model.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

namespace h3::engine {

// What the encoders hand to pack, one piece per encoder input. The cache keys each piece by its own
// inputs, so a batch of clips for one character (--ref repeated) encodes the sheet once and each
// clip's guide and sound once; pack reads only the pieces, so a cached piece gives the same latent bit for bit as a fresh
// one. The prompt piece also reads the pictures (the text encoder sees the sheet and the guide), so its key holds them.
struct Prompt {
  std::vector<__nv_bfloat16> states;  // [text rows, 5120]: Qwen3-VL layer-50 states of the prompt and the pictures it reads
  std::vector<std::uint8_t> tags;     // AdaLN modality tag per text row
  // Optional PCRG saliency from Qwen3-VL Layers 24 & 40 (empty unless --ref-tokens pcrg).
  std::vector<float> attn_l24;
  std::vector<float> attn_l40;
  std::vector<std::int32_t> vision_rows;
  int sheet_vision_count = 0;
  int guide_blocks = 0;
};
struct Sheet {
  std::vector<float> latent;       // [24, 1, h, w]
  int h = 0, w = 0;
  std::vector<std::uint8_t> keep;  // optional CodecOPSD token mask [h/2 * w/2] (empty = keep all)
};
struct Guide {
  std::vector<float> latent;        // [24, t, h, w]
  int t = 0, h = 0, w = 0;
  std::vector<std::uint8_t> keep;   // optional token keep mask [t * h/2 * w/2] (1 = KEEP or CACHE-KV, 0 = PRUNE)
  std::vector<std::uint8_t> cache;  // optional PCRG CACHE-KV mask [t * h/2 * w/2] (1 = Step-0 KV cached tail)
};
struct GazeSet {
  std::vector<Gaze> sheets;
  Gaze guide;
};
struct Sound {
  std::vector<float> reference;  // [32, 2, reference_t]: the clip's sound centre-cropped to reference_t x 800 samples (the ref_audio rows)
  std::vector<float> target;     // [32, 2, target_t]: the clip's sound on the target's audio grid (the preserved audio)
  int reference_t = 0, target_t = 0;
};
struct Encoded {
  Prompt prompt;
  Prompt prompt_neg;          // optional negative prompt for CFG (empty = CFG disabled)
  Sheet sheet;                // 1-sheet fallback when `sheets` is empty
  std::vector<Sheet> sheets;  // multi-picture latents (<Picture 1..N>); authoritative when non-empty
  Guide guide;
  Sound sound;
};

// Audio output mode: forced (preserve reference audio, default), generate (denoise + BigVGAN decode), none (no audio).
enum class AudioMode : std::uint8_t { forced, generate, none };

// pack's settings and their defaults (the workflow's values); engine::Options holds one by value.
struct PackSettings {
  model::Sampler sampler = model::Sampler::lcm;
  std::vector<float> knots;           // sigma knots (optional; defaults generated per sampler when empty)
  float shift_video = model::shift_video, shift_audio = model::shift_audio;
  double megapixels = 0.92;           // output size when the inputs give none, at the guide's aspect
  double guide_megapixels = 0.23;     // the guide feed's size, before the reference canvas rounds it
  std::optional<double> sheet_megapixels;  // optional sheet pixel area cap; unset = output's pixel area
  float visual_aug = 0.999f, audio_aug = 1.f;  // condition timesteps (VISUAL/AUDIO_COND_TIMESTEP)
  AudioMode audio_mode = AudioMode::forced;
  bool is_image_model = false;  // MiniMax-H3-Image: short-edge ref scaling (1024 vision, [1024, 2048] VAE)
};

struct SheetGeometry {
  int width = 0, height = 0;                // VAE reference latent size (pixels, multiple of 32)
  int vision_width = 0, vision_height = 0;  // Qwen3-VL vision input size (0 = same as width/height)
};

// What a render's inputs resolve to: the output's size and length, the grids the encoders must produce, and the sound the
// clip uses. Pure integer arithmetic on the inputs' sizes, following the reference workflow's rounding.
struct Geometry {
  int width = 0, height = 0, frames = 0;                    // the output: pixels, and 17n + 5 frames at 24 fps
  int video_t = 0, audio_t = 0;                             // the target's latent frames and audio steps
  int guide_frames = 0, guide_width = 0, guide_height = 0;  // the guide as the encoders read it (the frames it keeps)
  int guide_feed_width = 0, guide_feed_height = 0;          // the guide after the area resize, before the reference canvas
  int sheet_width = 0, sheet_height = 0;                    // mirrors sheets[0] for 1-sheet compatibility
  std::vector<SheetGeometry> sheets;                        // each reference picture as the encoders read it (<Picture 1..N>)
  int sound_cut = 0, sound_samples = 0;                     // the clip's sound as the render keeps it: samples of the input, then at the audio VAE's 32 kHz
  int reference_t = 0, reference_offset = 0;                // the reference rows' steps, and the 32 kHz sample the centre crop starts at
};
// Resolves h3_inputs::sheets[0..sheet_count-1], or wraps legacy sheet/sheet_width/sheet_height when sheet_count == 0.
std::vector<h3_picture> input_sheets(const h3_inputs& inputs);
// Throws on inputs no render can run: the guide not at 24 fps, a size that is not a multiple of 32, too few guide frames.
Geometry geometry(const h3_inputs& inputs, const PackSettings& settings);
// Exact ComfyUI MiniMax-H3-Image _size_short_edge: scales so min(w, h) lands in [low, high], rounded to 32.
std::pair<int, int> size_short_edge(int width, int height, int low, int high);
// The latent frames of a clip of `frames` frames (17n + 5): the video VAE packs 4 frames per latent after the first.
int latent_frames(int frames);

struct Decoded {
  std::vector<std::uint8_t> frames;  // RGB24
  int frame_count = 0, width = 0, height = 0;
  std::vector<float> audio;          // PCM stereo
  int audio_rate = 0;
  std::string vae_label;             // exact VAE file/arch used for pixel decoding
};

// Resolved weight/asset paths for the standalone encode/decode codecs.
struct CodecPaths {
  std::filesystem::path text_encoder;
  std::filesystem::path video_vae;
  std::filesystem::path video_vae_decode;
  std::filesystem::path image_vae;   // optional 2D MiniMaxH3ImageVAE (strictly stills: frames == 1)
  std::filesystem::path audio_vae;
  std::filesystem::path tokenizer;  // empty = auto-discover qwen2-tokenizer
  std::filesystem::path models;     // fallback search root for qwen2-tokenizer
  bool is_vae_encode_int8 = true;   // ConvRot INT8 video VAE encoder for levels 0-1
  bool is_vae_decode_int4 = true;   // W4A4 + quantized-attn video VAE decoder (--quant vae-dec=int4|int8)
  bool is_text_int4 = false;              // Qwen3-VL 32B group-32 W4 streaming (--quant text=int4)
  std::optional<std::size_t> vram_budget; // nullopt = TELA_VRAM_BUDGET/H3_VRAM_BUDGET; 0 = auto
  std::optional<bool> is_preload_codecs;  // nullopt = TELA_PRELOAD_CODECS/H3_PRELOAD_CODECS
};

// The standalone codecs (Qwen3-VL text encoder, video VAE encoder/decoder, audio VAE): opened lazily on the first
// raw-file render so --request mode pays zero load cost. Every codec holds pinned host weights (0 MiB persistent VRAM) and
// borrows the DiT's Arena during encode/decode (audio_vae::HostModel copies packed weights once into Arena per encode_sound).
class Codecs {
 public:
  explicit Codecs(const CodecPaths& paths);
  ~Codecs();
  Codecs(const Codecs&) = delete;
  Codecs& operator=(const Codecs&) = delete;

  void configure(std::size_t vram_budget, bool is_preload_codecs);

  GazeSet gaze(const h3_inputs& inputs, const Geometry& geometry, const CodecOpsdSettings& settings) const;
  // Kick off pure-CPU guide resize (fit_guide) and audio resample on worker threads while GPU runs encode_prompt.
  void start_prep(const h3_inputs& inputs, const Geometry& geometry, bool need_guide, bool need_sound);
  void clear_prep();
  void finish_encode();
  Prompt encode_prompt(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream,
                       bool use_prefix_cache = true, const GazeSet* gazes = nullptr, bool capture_saliency = false,
                       std::string_view picture_label = "<Picture %d>: ");
  std::vector<Sheet> encode_sheets(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  Sheet encode_sheet(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  Guide encode_guide(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  Sound encode_sound(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);

  std::size_t encode_scratch_bytes(const Geometry& geometry, bool need_prompt, bool need_sheet, bool need_guide,
                                   bool need_sound) const;
  std::size_t guide_scratch_bytes(const Geometry& geometry) const;
  std::size_t decode_scratch_bytes(int t, int h, int w, int audio_t = 0, AudioMode audio_mode = AudioMode::forced) const;
  Decoded decode(const model::Result& result, const model::Request& request, const h3_inputs& inputs,
                 const Geometry& geometry, Arena& arena, cudaStream_t stream,
                 AudioMode audio_mode = AudioMode::forced) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Pack: PackedLayout, condition rows with noise augmentation, x0 and every noise from the engine's seeded RNG,
// sigmas from the knots, masks (forced audio: the audio rows preserved). Mirrors ComfyUI's code; similar, not its bits.
// The reference audio rows come from Sound::reference and the preserved audio from Sound::target, as the H3 node does.
model::Request pack(const Encoded& encoded, const h3_inputs& inputs, const PackSettings& settings);

// pi-Flow sigma schedule matching Lakonik/ComfyUI-piFlow (piflow_scheduler.py): linearly spaced raw_t in
// [min_raw_t, max_raw_t] with final step scaled by final_step_size_scale, shifted by shift_video, ending at 0.0.
// Defaults when max_raw_t <= 0: 0.93 for <= 2 steps, 0.96 for 4 steps, 1.0 otherwise.
std::vector<float> piflow_sigmas(int steps, float shift_video, float max_raw_t = 0.f,
                                 float final_step_size_scale = 0.6f, float min_raw_t = 0.f);

}  // namespace h3::engine
