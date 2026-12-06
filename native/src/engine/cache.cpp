#include "engine/cache.h"

#include "core/log.h"
#include "core/perf.h"
#include "core/sha256.h"
#include "engine/codecs.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>

namespace h3::engine {
namespace {

using Clock = std::chrono::steady_clock;
using Digest = std::array<std::uint8_t, 32>;

void hash_bulk(Sha256& out, const void* data, std::size_t bytes) {
  if (bytes < (std::size_t(4) << 20)) { out.update(data, bytes); return; }
  constexpr int k_threads = 8;
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::array<Digest, k_threads> parts{};
  const std::size_t stride = (bytes + k_threads - 1) / k_threads;
  {
    std::vector<std::jthread> pool;
    pool.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      const std::size_t off = std::min(bytes, std::size_t(t) * stride);
      const std::size_t len = std::min(stride, bytes - off);
      pool.emplace_back([&, t, off, len] { parts[t] = Sha256::bytes(p + off, len); });
    }
  }
  out.update_val(bytes);
  for (const Digest& d : parts) out.update_val(d);
}

std::size_t picture_bytes(int width, int height) { return std::size_t(width) * height * 3; }

}

std::array<Cache::Digest, Cache::piece_count> Cache::compute_piece_digests(
    const h3_inputs& in, const Geometry& g, const std::vector<h3_picture>& pics, const KeyframeInputs* kf) const {
  std::array<Digest, piece_count> wanted{};
  Sha256 sh, gd, sd, kh;
  sh.update_len_str(identity_).update_val(pics.size());
  for (std::size_t i = 0; i < pics.size(); ++i) {
    sh.update_val(g.sheets[i].width).update_val(g.sheets[i].height).update_val(g.sheets[i].vision_width)
      .update_val(g.sheets[i].vision_height).update_val(pics[i].width).update_val(pics[i].height);
    hash_bulk(sh, pics[i].rgb, picture_bytes(pics[i].width, pics[i].height));
  }
  wanted[sheet] = sh.digest();

  const std::uint8_t is_remake = g.is_remake ? 1 : 0;
  const std::size_t guide_rgb_bytes =
      (g.guide_frames > 0 && in.guide) ? std::size_t(g.guide_frames) * picture_bytes(in.guide_width, in.guide_height) : 0;
  gd.update_len_str(identity_).update_val(is_remake).update_val(g.guide_frames).update_val(g.guide_feed_width)
    .update_val(g.guide_feed_height).update_val(g.guide_width).update_val(g.guide_height)
    .update_val(in.guide_width).update_val(in.guide_height);
  if (guide_rgb_bytes > 0) hash_bulk(gd, in.guide, guide_rgb_bytes);
  wanted[guide] = gd.digest();

  const std::size_t audio_bytes =
      (in.audio && g.sound_cut > 0) ? std::size_t(g.sound_cut) * std::max(0, in.audio_channels) * sizeof(float) : 0;
  sd.update_len_str(identity_).update_val(is_remake).update_val(g.audio_t).update_val(g.reference_t)
    .update_val(g.reference_offset).update_val(g.sound_cut).update_val(g.sound_samples)
    .update_val(in.audio_rate).update_val(in.audio_channels);
  if (audio_bytes > 0) hash_bulk(sd, in.audio, audio_bytes);
  wanted[sound] = sd.digest();

  const std::uint8_t has_first = g.has_first_frame ? 1 : 0;
  const std::uint8_t has_last = g.has_last_frame ? 1 : 0;
  kh.update_len_str(identity_).update_val(is_remake).update_val(g.width).update_val(g.height).update_val(g.frames)
    .update_val(has_first).update_val(has_last).update_val(g.pins.size());
  for (int pin : g.pins) kh.update_val(pin);
  if (!g.pins.empty()) kh.update_val(wanted[sheet]);
  if (g.has_first_frame && kf && kf->first.rgb) {
    kh.update_val(kf->first.width).update_val(kf->first.height);
    hash_bulk(kh, kf->first.rgb, picture_bytes(kf->first.width, kf->first.height));
  }
  if (g.has_last_frame && kf && kf->last.rgb) {
    kh.update_val(kf->last.width).update_val(kf->last.height);
    hash_bulk(kh, kf->last.rgb, picture_bytes(kf->last.width, kf->last.height));
  }
  wanted[keyframes] = kh.digest();

  const std::uint8_t has_soundtrack = (!g.is_remake && in.audio != nullptr && g.sound_cut > 0) ? 1 : 0;
  Sha256 pr;
  pr.update_len_str(identity_).update_val(is_remake).update_len_str(in.prompt).update_val(has_soundtrack)
    .update_val(g.width).update_val(g.height).update_val(g.frames);
  if (g.is_remake) pr.update_val(pics.size() + std::size_t(g.visual_refmod_count));
  else pr.update_val(wanted[sheet]).update_val(wanted[guide]).update_val(wanted[keyframes]);
  wanted[prompt] = pr.digest();
  return wanted;
}

std::array<double, Cache::piece_count> Cache::load_or_encode_pieces(
    const h3_inputs& in, const Geometry& g, const KeyframeInputs* kf, const std::array<bool, piece_count>& need_piece,
    const std::array<bool, piece_count>& cached, const std::array<Digest, piece_count>& wanted,
    bool is_bypass, bool run_overlap) {
  auto commit_piece = [&](int piece) {
    if (is_bypass) keys_[piece].reset();
    else keys_[piece] = wanted[piece];
  };

  std::array<double, piece_count> piece_ms{};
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
      case keyframes:
        if (!need_piece[keyframes]) { encoded_.keyframes.clear(); }
        else {
          if (!encoders_.keyframes) throw std::runtime_error("cache: keyframes encoder is not bound");
          const KeyframeInputs empty_kf{};
          encoded_.keyframes = encoders_.keyframes(kf ? *kf : empty_kf, g);
        }
        break;
    }
    piece_ms[piece] = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    commit_piece(piece);
  };

  if (!run_overlap) {
    for (int piece = 0; piece < piece_count; ++piece)
      if (!cached[piece]) encode_piece(piece);
    return piece_ms;
  }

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
    for (int piece : {sheet, guide, sound, keyframes}) if (!cached[piece]) encode_piece(piece);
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
  return piece_ms;
}

Cache::Result Cache::refresh(const h3_inputs& in, const Geometry& g, bool is_bypass, const KeyframeInputs* kf) {
  const std::vector<h3_picture> pics = input_sheets(in);
  if (!in.prompt) throw std::runtime_error("cache: the prompt is required");
  if (g.guide_frames > 0 && !in.guide) throw std::runtime_error("cache: guide pixels are NULL with positive guide_frames");
  if (pics.size() != g.sheets.size()) throw std::runtime_error("cache: sheet count does not match geometry");
  for (std::size_t i = 0; i < pics.size(); ++i)
    if (!pics[i].rgb || pics[i].width <= 0 || pics[i].height <= 0)
      throw std::runtime_error("cache: every input sheet needs RGB pixels and positive size");
  if (g.has_first_frame && (!kf || !kf->first.rgb || kf->first.width <= 0 || kf->first.height <= 0))
    throw std::runtime_error("cache: first_frame needs RGB pixels and positive size");
  if (g.has_last_frame && (!kf || !kf->last.rgb || kf->last.width <= 0 || kf->last.height <= 0))
    throw std::runtime_error("cache: last_frame needs RGB pixels and positive size");

  std::array<bool, piece_count> cached{};
  std::array<Digest, piece_count> wanted{};
  if (!is_bypass) {
    wanted = compute_piece_digests(in, g, pics, kf);
    for (int p = 0; p < piece_count; ++p) cached[p] = keys_[p] && *keys_[p] == wanted[p];
  }

  const bool has_sheets = !pics.empty();
  const bool has_guide = g.guide_frames > 0 && in.guide != nullptr;
  const bool has_sound = g.is_remake ? (g.audio_t > 0 && g.sound_samples > 0) : (in.audio != nullptr && g.sound_cut > 0);
  const bool has_keyframes = g.has_keyframes();
  const std::array<bool, piece_count> need_piece = {true, has_sheets, has_guide, has_sound, has_keyframes};
  const bool miss_prompt = !cached[prompt];
  const bool miss_sheet = has_sheets && !cached[sheet];
  const bool miss_guide = has_guide && !cached[guide];
  const bool miss_sound = has_sound && !cached[sound];
  const bool miss_keyframes = has_keyframes && !cached[keyframes];
  if ((miss_prompt || miss_sheet || miss_guide || miss_sound || miss_keyframes) && encoders_.prepare)
    encoders_.prepare(in, g, miss_prompt, miss_sheet, miss_guide, miss_sound, miss_keyframes);

  const bool run_overlap =
      encoders_.prepare && miss_prompt && (miss_sheet || miss_guide || miss_sound || miss_keyframes) && should_overlap_encode();
  const auto piece_ms = load_or_encode_pieces(in, g, kf, need_piece, cached, wanted, is_bypass, run_overlap);

  const std::array<const char*, piece_count> names = {"prompt", "sheet", "guide", "sound", "keyframes"};
  std::string line;
  bool is_hit = true;
  for (int piece = 0; piece < piece_count; ++piece) {
    is_hit = is_hit && cached[piece];
    if (piece == keyframes && !has_keyframes) continue;
    line += std::string(line.empty() ? "" : " ") + names[piece] + "=" + (cached[piece] ? "hit" : "miss");
  }
  if (run_overlap) line += " overlap=on";
  log("cache", line);
  return {encoded_, is_hit, piece_ms[prompt], piece_ms[sheet], piece_ms[guide], piece_ms[sound], piece_ms[keyframes]};
}

}
