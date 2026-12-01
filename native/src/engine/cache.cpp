// The encoder cache: a piece is reused when the bytes it was made from are the same, compared byte for byte.
#include "engine/cache.h"

#include "core/log.h"
#include "core/perf.h"
#include "engine/codecs.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <future>
#include <stdexcept>
#include <string>

namespace h3::engine {

namespace {

using Clock = std::chrono::steady_clock;

// Bytes in a row: what a piece's encoder reads, so two keys are equal only when every input and every size is.
class Key {
 public:
  void reserve(std::size_t bytes) { bytes_.reserve(bytes); }
  template <class T>
  Key& put(const T& value) {
    return put(&value, sizeof value);
  }
  Key& put(const void* data, std::size_t bytes) {
    if (!bytes) return *this;
    const auto* p = static_cast<const std::uint8_t*>(data);
    bytes_.insert(bytes_.end(), p, p + bytes);
    return *this;
  }
  Key& put(const std::string& text) { return put(text.size()).put(text.data(), text.size()); }
  std::vector<std::uint8_t> take() { return std::move(bytes_); }

 private:
  std::vector<std::uint8_t> bytes_;
};

std::size_t picture_bytes(int width, int height) { return std::size_t(width) * height * 3; }

}  // namespace

Cache::Result Cache::refresh(const h3_inputs& in, const Geometry& g, bool is_bypass) {
  const std::vector<h3_picture> pics = input_sheets(in);
  if (!in.prompt) throw std::runtime_error("cache: the prompt is required");
  if (g.guide_frames > 0 && !in.guide) throw std::runtime_error("cache: guide pixels are NULL with positive guide_frames");
  if (pics.size() != g.sheets.size()) throw std::runtime_error("cache: sheet count does not match geometry");
  for (std::size_t i = 0; i < pics.size(); ++i)
    if (!pics[i].rgb || pics[i].width <= 0 || pics[i].height <= 0)
      throw std::runtime_error("cache: every input sheet needs RGB pixels and positive size");

  // When is_bypass (--encode-cache off), skip constructing 200+ MB byte keys altogether (saves ~380 ms on 3s
  // clips and ~1.3 s on 10s clips). When caching is active, share sheet/guide key buffers with PromptKey via shared_ptr
  // so prompt never duplicates the guide RGB bytes a second time.
  std::array<bool, piece_count> cached{};
  PromptKey wanted_prompt;
  std::array<Bytes, piece_count> wanted_bytes;

  if (!is_bypass) {
    std::size_t sheet_cap = identity_.size() + 64;
    for (const h3_picture& pic : pics) sheet_cap += 32 + picture_bytes(pic.width, pic.height);
    Key sheet_key, guide_key, sound_key;
    sheet_key.reserve(sheet_cap);
    sheet_key.put(identity_).put(pics.size());
    for (std::size_t i = 0; i < pics.size(); ++i)
      sheet_key.put(g.sheets[i].width).put(g.sheets[i].height)
               .put(g.sheets[i].vision_width).put(g.sheets[i].vision_height)
               .put(pics[i].width).put(pics[i].height)
               .put(pics[i].rgb, picture_bytes(pics[i].width, pics[i].height));

    const std::size_t guide_rgb_bytes =
        (g.guide_frames > 0 && in.guide) ? std::size_t(g.guide_frames) * picture_bytes(in.guide_width, in.guide_height) : 0;
    guide_key.reserve(identity_.size() + 64 + guide_rgb_bytes);
    guide_key.put(identity_).put(g.guide_frames).put(g.guide_feed_width).put(g.guide_feed_height)
             .put(g.guide_width).put(g.guide_height).put(in.guide_width).put(in.guide_height);
    if (guide_rgb_bytes > 0) guide_key.put(in.guide, guide_rgb_bytes);

    const std::size_t audio_bytes =
        (in.audio && g.sound_cut > 0) ? std::size_t(g.sound_cut) * std::max(0, in.audio_channels) * sizeof(float) : 0;
    sound_key.reserve(identity_.size() + 64 + audio_bytes);
    sound_key.put(identity_).put(g.audio_t).put(g.reference_t).put(g.reference_offset).put(g.sound_cut)
             .put(in.audio_rate).put(in.audio_channels);
    if (audio_bytes > 0) sound_key.put(in.audio, audio_bytes);

    wanted_bytes[sheet] = std::make_shared<const std::vector<std::uint8_t>>(sheet_key.take());
    wanted_bytes[guide] = std::make_shared<const std::vector<std::uint8_t>>(guide_key.take());
    wanted_bytes[sound] = std::make_shared<const std::vector<std::uint8_t>>(sound_key.take());

    const std::uint8_t has_soundtrack = (in.audio != nullptr && g.sound_cut > 0) ? 1 : 0;
    Key prompt_hdr;
    prompt_hdr.put(identity_).put(std::string(in.prompt)).put(has_soundtrack).put(g.width).put(g.height).put(g.frames);
    wanted_prompt = PromptKey{prompt_hdr.take(), wanted_bytes[sheet], wanted_bytes[guide]};

    cached[prompt] = !prompt_key_.empty() && prompt_key_.matches(wanted_prompt);
    for (int p_idx : {sheet, guide, sound})
      cached[p_idx] = keys_[p_idx] && *keys_[p_idx] == *wanted_bytes[p_idx];
  }

  if (encoders_.prepare) encoders_.prepare(in, g, !cached[guide], !cached[sound]);

  const std::array<const char*, piece_count> names = {"prompt", "sheet", "guide", "sound"};
  std::array<double, piece_count> piece_ms{};
  std::string line;
  bool is_hit = true;

  // On GPUs with ample VRAM headroom (>= 7.5 GiB free, >= 18 GiB budget), overlap Qwen3-VL prompt encode
  // on its dedicated non-blocking CUDA stream concurrently with Video/Audio VAE encode on the main stream so VAE
  // kernels fill Qwen3-VL's H2D weight-streaming idle bubbles. Only enabled when encoders_.prepare is bound (real
  // GPU codecs, never CPU mock unit tests).
  const bool has_sheets = !pics.empty();
  const bool has_guide = g.guide_frames > 0 && in.guide != nullptr;
  const bool has_sound = in.audio != nullptr && g.sound_cut > 0;
  const bool need_piece[piece_count] = {true, has_sheets, has_guide, has_sound};
  const bool has_vae_miss = (has_sheets && !cached[sheet]) || (has_guide && !cached[guide]) || (has_sound && !cached[sound]);
  const bool run_overlap = encoders_.prepare && !cached[prompt] && has_vae_miss && should_overlap_encode();

  auto commit_piece = [&](int piece) {
    if (is_bypass) {
      if (piece == prompt) prompt_key_ = {};
      else keys_[piece].reset();
    } else {
      if (piece == prompt) prompt_key_ = wanted_prompt;
      else keys_[piece] = wanted_bytes[piece];
    }
  };

  auto encode_piece = [&](int piece) {
    const auto t0 = Clock::now();
    switch (piece) {
      case prompt:
        if (!encoders_.prompt) throw std::runtime_error("cache: prompt encoder is not bound");
        encoded_.prompt = encoders_.prompt(in, g);
        break;
      case sheet:
        if (!need_piece[sheet]) { encoded_.sheets.clear(); encoded_.sheet = {}; }
        else {
          if (!encoders_.sheets) throw std::runtime_error("cache: sheet encoder is not bound");
          encoded_.sheets = encoders_.sheets(in, g);
        }
        break;
      case guide:
        if (!need_piece[guide]) { encoded_.guide = {}; }
        else {
          if (!encoders_.guide) throw std::runtime_error("cache: guide encoder is not bound");
          encoded_.guide = encoders_.guide(in, g);
        }
        break;
      case sound:
        if (!need_piece[sound]) { encoded_.sound = {}; }
        else {
          if (!encoders_.sound) throw std::runtime_error("cache: sound encoder is not bound");
          encoded_.sound = encoders_.sound(in, g);
        }
        break;
    }
    piece_ms[piece] = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    commit_piece(piece);
  };

  if (run_overlap) {
    perf::state().overlap_encode = true;
    if (!encoders_.prompt) throw std::runtime_error("cache: prompt encoder is not bound");
    int dev = 0;
    const bool has_dev = (cudaGetDevice(&dev) == cudaSuccess);
    struct OverlapGuard {
      OverlapGuard() { set_encode_overlap(true); }
      ~OverlapGuard() { set_encode_overlap(false); }
    } guard;

    double prompt_dur_ms = 0.0;
    auto prompt_fut = std::async(std::launch::async, [&] {
      if (has_dev) cudaSetDevice(dev);
      const auto t0 = Clock::now();
      Prompt res = encoders_.prompt(in, g);
      prompt_dur_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      return res;
    });

    std::exception_ptr vae_err;
    try {
      for (int piece : {sheet, guide, sound}) if (!cached[piece]) encode_piece(piece);
    } catch (...) {
      vae_err = std::current_exception();
    }

    try {
      encoded_.prompt = prompt_fut.get();
      piece_ms[prompt] = prompt_dur_ms;
      commit_piece(prompt);
    } catch (...) {
      if (vae_err) std::rethrow_exception(vae_err);
      throw;
    }
    if (vae_err) std::rethrow_exception(vae_err);
  } else {
    for (int piece = 0; piece < piece_count; ++piece)
      if (!cached[piece]) encode_piece(piece);
  }
  for (int piece = 0; piece < piece_count; ++piece) {
    is_hit = is_hit && cached[piece];
    line += std::string(piece ? " " : "") + names[piece] + "=" + (cached[piece] ? "hit" : "miss");
  }
  if (run_overlap) line += " overlap=on";
  log("cache", line);
  return {encoded_, is_hit, piece_ms[prompt], piece_ms[sheet], piece_ms[guide], piece_ms[sound]};
}

}  // namespace h3::engine
