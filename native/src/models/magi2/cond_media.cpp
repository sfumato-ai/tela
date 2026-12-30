#include "models/magi2/cond_media.h"

#include "core/bf16.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "models/common/fit.h"
#include "models/common/resample.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/ref_media.h"
#include "models/wan_vae/wan_vae.h"
#include "nn/ctx.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::magi2 {
namespace {

void ensure_arena(Arena& arena, std::size_t bytes) {
  if (arena.capacity() < bytes) arena.resize(bytes);
}

}  // namespace

CondVideoResult encode_conditioning_video(const CondVideoRequest& req, Arena& codec_arena, cudaStream_t stream) {
  TELA_CHECK(req.extras != nullptr && req.cfg != nullptr, "magi2 cond_media: null request config");
  const FamilyExtras& extras = *req.extras;
  const Config& cfg = *req.cfg;
  const bool has_i2v = (req.i2v_rgb != nullptr && req.i2v_w > 0 && req.i2v_h > 0);
  const bool has_last_frame = (req.last_frame_pic != nullptr && !req.last_frame_pic->rgb.empty());
  const bool has_refs = !req.ref_pics.empty();
  const bool has_vid_refs = !req.ref_vids.empty();
  const bool any_video_pinned =
      std::any_of(req.pinned_lat_frames.begin(), req.pinned_lat_frames.end(), [](std::uint8_t v) { return v != 0u; });

  if (!req.has_dub) {
    validate_pin_sources(extras.pins, req.ref_pics.size(), has_i2v);
  }

  CondVideoResult res{};
  const std::size_t hw = static_cast<std::size_t>(req.lat_h) * static_cast<std::size_t>(req.lat_w);
  const std::size_t n_video = static_cast<std::size_t>(req.lat_t) * hw;
  const std::size_t vid_elems = static_cast<std::size_t>(cfg.video_in_channels) * n_video;

  auto enc_vae = wan_vae::Encoder::load(extras.video_vae, stream);
  struct VaeEncCleanup {
    wan_vae::Encoder* vae = nullptr;
    Arena* arena = nullptr;
    cudaStream_t stream = nullptr;
    ~VaeEncCleanup() noexcept {
      if (stream != nullptr) gpu::drain_teardown(stream);
      if (vae != nullptr) {
        try { vae->free_vram(stream); } catch (...) {}
      }
      if (arena != nullptr) arena->release();
    }
  } vae_cleanup{enc_vae.get(), &codec_arena, stream};
  PinnedUploader stage("magi2_vae_enc_stage");

  auto encode_one_frame = [&](const std::vector<float>& rgb_chw, int h, int w) -> std::vector<float> {
    const int enc_tile = std::max(h, w);
    const std::size_t rgb_bytes = rgb_chw.size() * sizeof(float);
    const std::size_t lh = static_cast<std::size_t>(h / k_vae_spatial_stride);
    const std::size_t lw = static_cast<std::size_t>(w / k_vae_spatial_stride);
    const std::size_t lat1_elems = static_cast<std::size_t>(cfg.video_in_channels) * lh * lw;
    const std::size_t lat1_bytes = lat1_elems * sizeof(float);
    const std::size_t vae_ws = enc_vae->frame_scratch_bytes(h, w, enc_tile);
    const std::size_t o_lat = checked::round_up(rgb_bytes, 256u);
    const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat1_bytes, 256u));
    ensure_arena(codec_arena, checked::add(o_ws, checked::round_up(vae_ws, 256u)));
    auto* d_rgb = reinterpret_cast<float*>(codec_arena.at(0));
    auto* d_lat1 = reinterpret_cast<float*>(codec_arena.at(o_lat));
    void* d_ws = codec_arena.at(o_ws);
    stage.upload(d_rgb, rgb_chw.data(), rgb_bytes, stream);
    nn::Ctx vctx = nn::Ctx::over(d_ws, vae_ws, stream);
    enc_vae->encode_frame(vctx, d_rgb, h, w, d_lat1, stream, enc_tile);
    std::vector<float> out(lat1_elems);
    stage.download(out.data(), d_lat1, lat1_bytes, stream);
    return out;
  };

  auto encode_rgb_clip = [&](const std::uint8_t* rgb_frames, int n_frames, int h, int w) -> std::vector<float> {
    const int enc_tile = std::max(h, w);
    const std::size_t px = static_cast<std::size_t>(h) * static_cast<std::size_t>(w);
    const std::size_t rgb_elems = static_cast<std::size_t>(n_frames) * 3u * px;
    std::vector<float> rgb_tchw(rgb_elems);
    for (int f = 0; f < n_frames; ++f) {
      const std::uint8_t* src_f = rgb_frames + static_cast<std::size_t>(f) * px * 3u;
      float* dst_f = rgb_tchw.data() + static_cast<std::size_t>(f) * 3u * px;
      for (std::size_t i = 0; i < px; ++i) {
        for (int ch = 0; ch < 3; ++ch) {
          const float v = 2.0f * (static_cast<float>(src_f[i * 3u + static_cast<std::size_t>(ch)]) / 255.0f) - 1.0f;
          dst_f[static_cast<std::size_t>(ch) * px + i] = bf16::to_f32(bf16::from_f32(v));
        }
      }
    }
    const std::size_t rgb_bytes = rgb_elems * sizeof(float);
    const std::size_t lat_bytes = vid_elems * sizeof(float);
    const std::size_t vae_ws = enc_vae->scratch_bytes(n_frames, h, w, false, enc_tile);
    const std::size_t o_lat = checked::round_up(rgb_bytes, 256u);
    const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat_bytes, 256u));
    ensure_arena(codec_arena, checked::add(o_ws, checked::round_up(vae_ws, 256u)));
    auto* d_rgb = reinterpret_cast<float*>(codec_arena.at(0));
    auto* d_lat = reinterpret_cast<float*>(codec_arena.at(o_lat));
    void* d_ws = codec_arena.at(o_ws);
    stage.upload(d_rgb, rgb_tchw.data(), rgb_bytes, stream);
    nn::Ctx vctx = nn::Ctx::over(d_ws, vae_ws, stream);
    enc_vae->encode(vctx, d_rgb, n_frames, h, w, d_lat, nullptr, stream, enc_tile);
    std::vector<float> out(vid_elems);
    stage.download(out.data(), d_lat, lat_bytes, stream);
    return out;
  };

  auto encode_fitted_frame = [&](const std::uint8_t* rgb, int w, int h) -> std::vector<float> {
    const std::vector<std::uint8_t> fitted = vae::fit_cover(rgb, w, h, req.width, req.height);
    const std::size_t px = static_cast<std::size_t>(req.width) * static_cast<std::size_t>(req.height);
    std::vector<float> rgb_chw(3u * px);
    for (std::size_t i = 0; i < px; ++i) {
      for (int ch = 0; ch < 3; ++ch) {
        const float norm_v =
            2.0f * (static_cast<float>(fitted[i * 3u + static_cast<std::size_t>(ch)]) / 255.0f) - 1.0f;
        rgb_chw[static_cast<std::size_t>(ch) * px + i] = bf16::to_f32(bf16::from_f32(norm_v));
      }
    }
    return encode_one_frame(rgb_chw, req.height, req.width);
  };

  auto write_lat_slice = [&](std::vector<float>& dst_cthw, int t_idx, const std::vector<float>& lat1_chw) {
    const std::size_t ch_stride = static_cast<std::size_t>(req.lat_t) * hw;
    for (int c = 0; c < cfg.video_in_channels; ++c) {
      std::copy_n(lat1_chw.data() + static_cast<std::size_t>(c) * hw, hw,
                  dst_cthw.data() + static_cast<std::size_t>(c) * ch_stride + static_cast<std::size_t>(t_idx) * hw);
    }
  };

  if (any_video_pinned) {
    res.clean_vid.assign(vid_elems, 0.0f);
    res.mask_vid.assign(vid_elems, 1.0f);
    const std::size_t ch_stride = static_cast<std::size_t>(req.lat_t) * hw;
    for (int t = 0; t < req.lat_t; ++t) {
      if (req.pinned_lat_frames[static_cast<std::size_t>(t)] == 0u) continue;
      for (int c = 0; c < cfg.video_in_channels; ++c) {
        std::fill_n(res.mask_vid.data() + static_cast<std::size_t>(c) * ch_stride + static_cast<std::size_t>(t) * hw,
                    hw, 0.0f);
      }
    }
  }

  if (req.has_dub) {
    engine::check_file(extras.dub_video, "dub");
    const int target_f = 1 + k_vae_temporal_stride * (req.lat_t - 1);
    const engine::ClipScale sc{.mode = engine::ClipScaleMode::cover, .width = req.width, .height = req.height};
    const engine::Clip clip = engine::read_clip(extras.dub_video, target_f, req.fps, {}, sc);
    const engine::ControlFrames cf =
        engine::fit_control_frames(clip.frames.data(), clip.count, clip.width, clip.height, target_f, req.width,
                                   req.height);
    res.clean_vid = encode_rgb_clip(cf.rgb.data(), target_f, req.height, req.width);
  } else {
    if (req.has_canvas) {
      engine::check_file(extras.canvas, "canvas");
      const std::string ext = parse::ascii_lower(parse::utf8_from_path(extras.canvas.extension()));
      const bool is_img = (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp");
      if (is_img) {
        const engine::Picture pic = engine::read_picture(extras.canvas);
        const std::vector<float> lat1 = encode_fitted_frame(pic.rgb.data(), pic.width, pic.height);
        res.init_clean_vid.assign(vid_elems, 0.0f);
        for (int t = 0; t < req.lat_t; ++t) write_lat_slice(res.init_clean_vid, t, lat1);
      } else {
        const int target_f = 1 + k_vae_temporal_stride * (req.lat_t - 1);
        const engine::ClipScale sc{.mode = engine::ClipScaleMode::cover, .width = req.width, .height = req.height};
        const engine::Clip clip = engine::read_clip(extras.canvas, target_f, req.fps, {}, sc);
        const engine::ControlFrames cf =
            engine::fit_control_frames(clip.frames.data(), clip.count, clip.width, clip.height, target_f, req.width,
                                       req.height);
        res.init_clean_vid = encode_rgb_clip(cf.rgb.data(), target_f, req.height, req.width);
      }
    }
    if (has_i2v) {
      const std::vector<float> lat0 = encode_fitted_frame(req.i2v_rgb, req.i2v_w, req.i2v_h);
      write_lat_slice(res.clean_vid, 0, lat0);
      if (res.init_clean_vid.empty() && extras.denoise < 1.0f) {
        res.init_clean_vid.assign(vid_elems, 0.0f);
        for (int t = 0; t < req.lat_t; ++t) write_lat_slice(res.init_clean_vid, t, lat0);
      }
    }
    if (has_last_frame) {
      const std::vector<float> lat_last =
          encode_fitted_frame(req.last_frame_pic->rgb.data(), req.last_frame_pic->width, req.last_frame_pic->height);
      write_lat_slice(res.clean_vid, req.lat_t - 1, lat_last);
    }
    for (std::size_t pi = 0; pi < extras.pins.size(); ++pi) {
      const int p = extras.pins[pi];
      if (p < 0) continue;
      const int lt = p / k_vae_temporal_stride;
      if (pi < req.ref_pics.size()) {
        const tela_picture& rp = req.ref_pics[pi];
        write_lat_slice(res.clean_vid, lt, encode_fitted_frame(rp.rgb, rp.width, rp.height));
      } else if (has_i2v) {
        write_lat_slice(res.clean_vid, lt, encode_fitted_frame(req.i2v_rgb, req.i2v_w, req.i2v_h));
      } else {
        throw parse::ValidationError(
            "magi2: --pins slot " + std::to_string(pi) + " has no explicit image source", "pins");
      }
    }
  }

  auto append_ref_tokens = [&](const std::vector<float>& lat_cthw, int rt, int rh, int rw) {
    const std::size_t thw = checked::mul(checked::mul(std::size_t(rt), std::size_t(rh)), std::size_t(rw));
    const int c_dim = cfg.video_in_channels;
    const std::size_t base_row = res.ref_vid_rows.size();
    res.ref_vid_rows.resize(base_row + thw * static_cast<std::size_t>(c_dim));
    for (std::size_t p = 0; p < thw; ++p) {
      float* dst_row = res.ref_vid_rows.data() + base_row + p * static_cast<std::size_t>(c_dim);
      for (int ch = 0; ch < c_dim; ++ch) {
        dst_row[ch] = lat_cthw[static_cast<std::size_t>(ch) * thw + p];
      }
    }
  };

  if (has_refs) {
    res.ref_specs.image_hw.reserve(req.ref_pics.size());
    for (const tela_picture& pic : req.ref_pics) {
      const vae::PreparedRefImage prep = vae::prepare_reference_image(pic.rgb, pic.width, pic.height);
      const std::size_t px = static_cast<std::size_t>(prep.width) * static_cast<std::size_t>(prep.height);
      std::vector<float> rgb_chw(3u * px);
      for (std::size_t i = 0; i < px; ++i) {
        for (int ch = 0; ch < 3; ++ch) {
          rgb_chw[static_cast<std::size_t>(ch) * px + i] =
              static_cast<float>(prep.rgb[i * 3u + static_cast<std::size_t>(ch)]) / 127.5f - 1.0f;
        }
      }
      const std::vector<float> lat_chw = encode_one_frame(rgb_chw, prep.height, prep.width);
      const int ref_h = prep.height / k_vae_spatial_stride;
      const int ref_w = prep.width / k_vae_spatial_stride;
      append_ref_tokens(lat_chw, 1, ref_h, ref_w);
      res.ref_specs.image_hw.push_back({ref_h, ref_w});
    }
  }

  if (has_vid_refs) {
    res.ref_specs.video_thw.reserve(req.ref_vids.size());
    for (const tela_video& vid : req.ref_vids) {
      const PreparedRefVideo pv =
          prepare_reference_video(vid.rgb, vid.frames, vid.width, vid.height, static_cast<double>(vid.fps));
      const std::size_t px = checked::mul(std::size_t(pv.width), std::size_t(pv.height));
      std::vector<float> rgb_tchw(checked::mul(std::size_t(pv.frames), checked::mul(std::size_t(3), px)));
      for (int f = 0; f < pv.frames; ++f) {
        const std::uint8_t* src_f = pv.rgb.data() + static_cast<std::size_t>(f) * px * 3u;
        float* dst_f = rgb_tchw.data() + static_cast<std::size_t>(f) * 3u * px;
        for (std::size_t i = 0; i < px; ++i) {
          for (int ch = 0; ch < 3; ++ch) {
            dst_f[static_cast<std::size_t>(ch) * px + i] =
                static_cast<float>(src_f[i * 3u + static_cast<std::size_t>(ch)]) / 127.5f - 1.0f;
          }
        }
      }
      const int ref_t = 1 + (pv.frames - 1) / k_vae_temporal_stride;
      const int ref_h = pv.height / k_vae_spatial_stride;
      const int ref_w = pv.width / k_vae_spatial_stride;
      const int enc_tile = std::max(pv.height, pv.width);
      const std::size_t rgb_bytes = rgb_tchw.size() * sizeof(float);
      const std::size_t lat_elems =
          checked::mul(std::size_t(cfg.video_in_channels),
                       checked::mul(std::size_t(ref_t), checked::mul(std::size_t(ref_h), std::size_t(ref_w))));
      const std::size_t lat_bytes = lat_elems * sizeof(float);
      const std::size_t vae_ws = enc_vae->scratch_bytes(pv.frames, pv.height, pv.width, false, enc_tile);
      const std::size_t o_lat = checked::round_up(rgb_bytes, 256u);
      const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat_bytes, 256u));
      ensure_arena(codec_arena, checked::add(o_ws, checked::round_up(vae_ws, 256u)));
      auto* d_rgb = reinterpret_cast<float*>(codec_arena.at(0));
      auto* d_lat = reinterpret_cast<float*>(codec_arena.at(o_lat));
      void* d_ws = codec_arena.at(o_ws);
      stage.upload(d_rgb, rgb_tchw.data(), rgb_bytes, stream);
      nn::Ctx vctx = nn::Ctx::over(d_ws, vae_ws, stream);
      enc_vae->encode(vctx, d_rgb, pv.frames, pv.height, pv.width, d_lat, nullptr, stream, enc_tile);
      std::vector<float> lat_cthw(lat_elems);
      stage.download(lat_cthw.data(), d_lat, lat_bytes, stream);
      append_ref_tokens(lat_cthw, ref_t, ref_h, ref_w);
      res.ref_specs.video_thw.push_back({ref_t, ref_h, ref_w});
    }
  }

  return res;
}

ForcedAudioResult encode_forced_audio(const FamilyExtras& extras, const tela_inputs& in, int n_audio,
                                      int audio_channels_dim, Arena& codec_arena, cudaStream_t stream) {
  constexpr int k_target_rate = tela::magi2::AudioVae::k_sample_rate;
  std::vector<float> planar_44k;
  int src_samples = 0;

  auto load_into_planar = [&](const float* interleaved, int count, int channels, int rate) {
    if (rate != k_target_rate) {
      const media::ResampledAudio rs =
          media::resample_polyphase(interleaved, count, channels, rate, 2, k_target_rate);
      planar_44k = std::move(rs.samples);
      src_samples = rs.count;
      return;
    }
    src_samples = count;
    planar_44k.resize(static_cast<std::size_t>(count) * 2u);
    if (channels == 1) {
      std::copy_n(interleaved, count, planar_44k.data());
      std::copy_n(interleaved, count, planar_44k.data() + count);
    } else {
      for (int i = 0; i < count; ++i) {
        planar_44k[static_cast<std::size_t>(i)] = interleaved[static_cast<std::size_t>(i) * 2u];
        planar_44k[static_cast<std::size_t>(count) + static_cast<std::size_t>(i)] =
            interleaved[static_cast<std::size_t>(i) * 2u + 1u];
      }
    }
  };

  if (!extras.audio_path.empty()) {
    engine::check_file(extras.audio_path, "audio");
    const engine::Pcm pcm = engine::read_pcm(extras.audio_path);
    TELA_CHECK(pcm.count > 0 && pcm.samples.size() >= static_cast<std::size_t>(pcm.count) * 2u,
               "magi2: forced audio file produced empty PCM");
    const int src_rate = pcm.rate > 0 ? pcm.rate : k_target_rate;
    load_into_planar(pcm.samples.data(), pcm.count, 2, src_rate);
  } else {
    TELA_CHECK(in.audio != nullptr && in.audio_samples > 0, "magi2: forced audio requires PCM input");
    if (in.audio_channels != 1 && in.audio_channels != 2) {
      throw parse::ValidationError(
          "magi2: forced audio requires 1 (mono) or 2 (stereo) channels, got " + std::to_string(in.audio_channels),
          "audio");
    }
    if (in.audio_rate < 0) {
      throw parse::ValidationError("magi2: forced audio sample rate must be >= 0", "audio");
    }
    const int src_rate = in.audio_rate > 0 ? in.audio_rate : k_target_rate;
    load_into_planar(in.audio, in.audio_samples, in.audio_channels, src_rate);
  }

  const int target_samples = n_audio * tela::magi2::AudioVaeConfig{}.hop_length;
  const std::size_t aud_elems = static_cast<std::size_t>(n_audio) * static_cast<std::size_t>(audio_channels_dim);

  ForcedAudioResult res{};
  res.passthrough_pcm.assign(static_cast<std::size_t>(target_samples) * 2u, 0.0f);
  res.passthrough_rate = k_target_rate;
  const int copy_samples = std::min(src_samples, target_samples);
  for (int i = 0; i < copy_samples; ++i) {
    res.passthrough_pcm[static_cast<std::size_t>(i) * 2u] = planar_44k[static_cast<std::size_t>(i)];
    res.passthrough_pcm[static_cast<std::size_t>(i) * 2u + 1u] =
        planar_44k[static_cast<std::size_t>(src_samples) + static_cast<std::size_t>(i)];
  }

  auto enc_avae = tela::magi2::AudioVae::load_encoder(extras.audio_vae, extras.audio_latent_stats, stream);
  struct AudioEncCleanup {
    tela::magi2::AudioVae* vae = nullptr;
    Arena* arena = nullptr;
    cudaStream_t stream = nullptr;
    ~AudioEncCleanup() noexcept {
      if (stream != nullptr) gpu::drain_teardown(stream);
      if (vae != nullptr) {
        try { vae->free_vram(stream); } catch (...) {}
      }
      if (arena != nullptr) arena->release();
    }
  } aud_cleanup{enc_avae.get(), &codec_arena, stream};
  PinnedUploader stage("magi2_audio_enc_stage");
  const std::size_t pcm_bytes = res.passthrough_pcm.size() * sizeof(float);
  const std::size_t lat_bytes = aud_elems * sizeof(float);
  const std::size_t ws_bytes = enc_avae->encode_scratch_bytes(target_samples);
  const std::size_t o_lat = checked::round_up(pcm_bytes, 256u);
  const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat_bytes, 256u));
  ensure_arena(codec_arena, checked::add(o_ws, checked::round_up(ws_bytes, 256u)));
  auto* d_pcm = reinterpret_cast<float*>(codec_arena.at(0));
  auto* d_lat = reinterpret_cast<float*>(codec_arena.at(o_lat));
  void* d_ws = codec_arena.at(o_ws);
  stage.upload(d_pcm, res.passthrough_pcm.data(), pcm_bytes, stream);
  nn::Ctx actx = nn::Ctx::over(d_ws, ws_bytes, stream);
  enc_avae->encode(actx, d_pcm, target_samples, d_lat, stream);
  res.clean_aud.resize(aud_elems);
  stage.download(res.clean_aud.data(), d_lat, lat_bytes, stream);
  res.mask_aud.assign(aud_elems, 0.0f);
  return res;
}

}  // namespace tela::models::magi2
