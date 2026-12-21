#include "models/h3/audio_vae_vk.h"

#include "core/math.h"
#include "core/os.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::h3_audio_vae_vk {
namespace {

constexpr int k_up_rates[7] = {5, 5, 2, 2, 2, 2, 2};
constexpr int k_res_kernels[3] = {3, 7, 11};
constexpr int k_dilations[3] = {1, 3, 5};
constexpr int k_dec_chunk_core_steps = 256;
constexpr int k_dec_chunk_halo_steps = 32;
constexpr int k_max_dec_chunk_steps = k_dec_chunk_core_steps + 2 * k_dec_chunk_halo_steps;

vk::Buffer upload_f32_vec(vk::Context& ctx, const std::vector<float>& vals) {
  const std::size_t bytes = vals.size() * sizeof(float);
  vk::Buffer buf(ctx, std::max<std::size_t>(bytes, 4u), vk::MemoryUsage::device_local);
  if (bytes > 0) buf.upload(ctx, vals.data(), bytes);
  return buf;
}

vk::Buffer upload_f32(vk::Context& ctx, const Safetensors& st, const std::string& key) {
  return upload_f32_vec(ctx, read_as<float>(st, key));
}

Conv1dLayer load_conv(vk::Context& ctx, const Safetensors& st, const std::string& prefix, bool transposed,
                      bool has_bias = true) {
  const std::string wk = prefix + ".weight";
  const TensorView& wv = st.at(wk);
  if (wv.shape.size() != 3) throw std::runtime_error(wk + ": expected 3D conv1d weight");
  Conv1dLayer l;
  l.out_c = static_cast<int>(transposed ? wv.shape[1] : wv.shape[0]);
  l.in_c = static_cast<int>(transposed ? wv.shape[0] : wv.shape[1]);
  l.taps = static_cast<int>(wv.shape[2]);
  l.weight = upload_f32(ctx, st, wk);
  if (has_bias && st.has(prefix + ".bias")) {
    l.bias = upload_f32(ctx, st, prefix + ".bias");
  }
  return l;
}

AntiAliasAct load_act(vk::Context& ctx, const Safetensors& st, const std::string& prefix) {
  AntiAliasAct a;
  auto alpha = read_as<float>(st, prefix + ".act.alpha");
  auto beta = read_as<float>(st, prefix + ".act.beta");
  if (alpha.size() != beta.size()) throw std::runtime_error(prefix + ": alpha/beta size mismatch");
  for (std::size_t c = 0; c < alpha.size(); ++c) {
    alpha[c] = std::exp(alpha[c]);
    beta[c] = 1.0f / (std::exp(beta[c]) + 1e-9f);
  }
  a.alpha = upload_f32_vec(ctx, alpha);
  a.inv_beta = upload_f32_vec(ctx, beta);
  a.up_filter = upload_f32(ctx, st, prefix + ".upsample.filter");
  a.down_filter = upload_f32(ctx, st, prefix + ".downsample.lowpass.filter");
  return a;
}

void put_u32_le(std::uint8_t* dst, std::uint32_t v) noexcept {
  dst[0] = static_cast<std::uint8_t>(v & 0xFFu);
  dst[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
  dst[2] = static_cast<std::uint8_t>((v >> 16) & 0xFFu);
  dst[3] = static_cast<std::uint8_t>((v >> 24) & 0xFFu);
}

void put_u16_le(std::uint8_t* dst, std::uint16_t v) noexcept {
  dst[0] = static_cast<std::uint8_t>(v & 0xFFu);
  dst[1] = static_cast<std::uint8_t>((v >> 8) & 0xFFu);
}

}

bool Config::matches(const Safetensors& st) noexcept {
  return st.has("dec_in_proj.weight") && st.has("decoder.conv_pre.weight") && st.has("decoder.conv_post.weight") &&
         st.has("latents_mean") && st.has("latents_std");
}

Decoder Decoder::load(vk::Context& ctx, const std::filesystem::path& path) {
  Safetensors st(path);
  return load(ctx, st);
}

Decoder Decoder::load(vk::Context& ctx, const Safetensors& st) {
  if (!Config::matches(st)) throw std::runtime_error(st.path().string() + ": not an H3 audio VAE checkpoint");
  Decoder dec;
  dec.latents_mean_ = upload_f32(ctx, st, "latents_mean");
  dec.latents_std_ = upload_f32(ctx, st, "latents_std");
  dec.cfg_.channels = static_cast<int>(st.at("latents_mean").shape[0]);

  dec.dec_in_proj_ = load_conv(ctx, st, "dec_in_proj", false);
  dec.conv_pre_ = load_conv(ctx, st, "decoder.conv_pre", false);
  dec.cfg_.pre_hidden = dec.dec_in_proj_.out_c;
  dec.cfg_.base_channels = dec.conv_pre_.out_c;

  int n_stages = 0;
  while (st.has("decoder.ups." + std::to_string(n_stages) + ".0.weight")) ++n_stages;
  if (n_stages <= 0) throw std::runtime_error("h3_audio_vae_vk: no upsample stages found");
  dec.cfg_.num_stages = n_stages;

  std::vector<int> rates;
  rates.reserve(std::size_t(n_stages));
  if (const auto it = st.metadata().find("up_rates"); it != st.metadata().end() && !it->second.empty()) {
    std::size_t pos = 0;
    while (pos < it->second.size()) {
      const std::size_t comma = it->second.find(',', pos);
      const std::string tok = it->second.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
      rates.push_back(std::stoi(tok));
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  }
  while (static_cast<int>(rates.size()) < n_stages) {
    rates.push_back(rates.size() < 7 ? k_up_rates[rates.size()] : 2);
  }

  int step_prod = 1;
  int ch = dec.conv_pre_.out_c;
  dec.stages_.reserve(std::size_t(n_stages));
  for (int i = 0; i < n_stages; ++i) {
    UpStage us;
    us.stride = rates[std::size_t(i)];
    step_prod *= us.stride;
    us.up = load_conv(ctx, st, "decoder.ups." + std::to_string(i) + ".0", true);
    const int next_ch = us.up.out_c;
    for (int j = 0; j < 3; ++j) {
      const std::string rb = "decoder.resblocks." + std::to_string(i * 3 + j);
      AmpBlock& blk = us.resblocks[j];
      blk.kernel = k_res_kernels[j];
      for (int a = 0; a < 6; ++a) blk.acts[a] = load_act(ctx, st, rb + ".activations." + std::to_string(a));
      for (int m = 0; m < 3; ++m) {
        blk.convs1[m] = load_conv(ctx, st, rb + ".convs1." + std::to_string(m), false);
        blk.convs2[m] = load_conv(ctx, st, rb + ".convs2." + std::to_string(m), false);
      }
    }
    ch = next_ch;
    dec.stages_.push_back(std::move(us));
  }
  (void)ch;
  dec.cfg_.step_samples = step_prod;
  dec.act_post_ = load_act(ctx, st, "decoder.activation_post");
  dec.conv_post_ = load_conv(ctx, st, "decoder.conv_post", false, false);
  return dec;
}

std::vector<float> Decoder::decode_pcm(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& latent_cst,
                                       int steps) const {
  if (steps < 1) throw std::invalid_argument("h3_audio_vae_vk: steps must be positive");
  const std::size_t expect = std::size_t(cfg_.channels) * cfg_.streams * steps;
  if (latent_cst.size() != expect) throw std::invalid_argument("h3_audio_vae_vk: latent size mismatch");

  std::vector<float> pcm(std::size_t(steps) * cfg_.step_samples * cfg_.streams, 0.0f);
  const bool single_chunk = (steps <= k_max_dec_chunk_steps);
  const int step_stride = single_chunk ? steps : k_dec_chunk_core_steps;
  const std::size_t al = ctx.info().min_storage_buffer_align;

  auto max_buf_bytes = [&](int c_steps) {
    std::size_t best = std::max(std::size_t(cfg_.streams) * c_steps * cfg_.pre_hidden,
                                std::size_t(cfg_.streams) * c_steps * cfg_.base_channels);
    int rows = c_steps;
    for (const UpStage& st : stages_) {
      rows *= st.stride;
      best = std::max(best, std::size_t(cfg_.streams) * rows * st.up.out_c);
    }
    return round_up(best * sizeof(float), al);
  };

  const int chunk_max = std::min(steps, k_max_dec_chunk_steps);
  const std::size_t buf_bytes = max_buf_bytes(chunk_max);
  const std::size_t pcm_max_bytes = round_up(std::size_t(chunk_max) * cfg_.step_samples * cfg_.streams * sizeof(float), al);
  const std::size_t lat_max_bytes = round_up(std::size_t(cfg_.channels) * cfg_.streams * chunk_max * sizeof(float), al);
  vk::Arena arena(ctx, buf_bytes * 5u + pcm_max_bytes + lat_max_bytes * 2u + al * 16u, vk::MemoryUsage::device_local);

  std::vector<float> chunk_lat(single_chunk ? 0u : std::size_t(cfg_.channels) * cfg_.streams * chunk_max);

  for (int s0 = 0; s0 < steps; s0 += step_stride) {
    const int s1 = std::min(s0 + step_stride, steps);
    const int lo = single_chunk ? 0 : std::max(0, s0 - k_dec_chunk_halo_steps);
    const int hi = single_chunk ? steps : std::min(steps, s1 + k_dec_chunk_halo_steps);
    const int c_steps = hi - lo;
    const float* src_ptr = latent_cst.data();
    if (!single_chunk) {
      for (int c = 0; c < cfg_.channels; ++c) {
        for (int s = 0; s < cfg_.streams; ++s) {
          std::copy_n(latent_cst.data() + (std::size_t(c) * cfg_.streams + s) * steps + lo, c_steps,
                      chunk_lat.data() + (std::size_t(c) * cfg_.streams + s) * c_steps);
        }
      }
      src_ptr = chunk_lat.data();
    }

    auto sc = arena.scope();
    const std::size_t lat_elems = std::size_t(cfg_.channels) * cfg_.streams * c_steps;
    const vk::BufferBinding d_lat = arena.alloc(lat_elems * sizeof(float));
    const vk::BufferBinding d_zu = arena.alloc(lat_elems * sizeof(float));
    arena.buffer_mut().upload(ctx, src_ptr, lat_elems * sizeof(float), d_lat.offset);

    const vk::BufferBinding buf_a = arena.alloc(buf_bytes);
    const vk::BufferBinding buf_b = arena.alloc(buf_bytes);
    const vk::BufferBinding acc_b = arena.alloc(buf_bytes);
    const vk::BufferBinding t1_b = arena.alloc(buf_bytes);
    const vk::BufferBinding t2_b = arena.alloc(buf_bytes);

    auto run_conv = [&](vk::Batch& b, const Conv1dLayer& l, vk::BufferBinding in, vk::BufferBinding out, int in_rows,
                        int out_rows, int stride, int dil, int pad, int mode, bool add_out) {
      const auto wb = vk_ops::whole(l.weight);
      const auto bb = vk_ops::whole(l.bias);
      ops.record_conv1d_f32(b, in, wb, l.bias.valid() ? &bb : nullptr, out,
                            {cfg_.streams, in_rows, l.in_c, out_rows, l.out_c, l.taps, stride, dil, pad, mode, add_out});
    };
    auto run_act = [&](vk::Batch& b, const AntiAliasAct& a, vk::BufferBinding in, vk::BufferBinding out, int rows,
                       int cols) {
      ops.record_alias_free_snake_f32(b, in, vk_ops::whole(a.up_filter), vk_ops::whole(a.down_filter),
                                      vk_ops::whole(a.alpha), vk_ops::whole(a.inv_beta), out, cfg_.streams, rows, cols);
    };

    vk::BufferBinding cur = buf_a;
    vk::BufferBinding nxt = buf_b;
    int cur_rows = c_steps;
    int cur_cols = cfg_.base_channels;

    {
      vk::Batch b(ctx);
      ops.record_audio_unnorm_f32(b, d_lat, vk_ops::whole(latents_mean_), vk_ops::whole(latents_std_), d_zu,
                                  cfg_.streams, c_steps, cfg_.channels);
      b.barrier();
      run_conv(b, dec_in_proj_, d_zu, cur, c_steps, c_steps, 1, 1, 0, 0, false);
      b.barrier();
      run_conv(b, conv_pre_, cur, nxt, c_steps, c_steps, 1, 1, (conv_pre_.taps - 1) / 2, 0, false);
      b.barrier();
      b.submit();
    }
    std::swap(cur, nxt);

    for (const UpStage& st : stages_) {
      const int next_rows = cur_rows * st.stride;
      const int next_cols = st.up.out_c;
      const std::size_t stage_elems = std::size_t(cfg_.streams) * next_rows * next_cols;
      const std::size_t stage_bytes = stage_elems * sizeof(float);
      const vk::BufferBinding up_out{nxt.buffer, nxt.offset, stage_bytes};
      const vk::BufferBinding rb_x{cur.buffer, cur.offset, stage_bytes};
      const vk::BufferBinding acc{acc_b.buffer, acc_b.offset, stage_bytes};
      const vk::BufferBinding tmp1{t1_b.buffer, t1_b.offset, stage_bytes};
      const vk::BufferBinding tmp2{t2_b.buffer, t2_b.offset, stage_bytes};

      vk::Batch b(ctx);
      run_conv(b, st.up, cur, up_out, cur_rows, next_rows, st.stride, 1, (st.up.taps - st.stride) / 2, 1, false);
      b.barrier();
      for (int j = 0; j < 3; ++j) {
        const AmpBlock& blk = st.resblocks[j];
        b.copy_buffer(up_out, rb_x, stage_bytes);
        b.barrier();
        for (int m = 0; m < 3; ++m) {
          const int d = k_dilations[m];
          const int k = blk.convs1[m].taps;
          run_act(b, blk.acts[2 * m], rb_x, tmp1, next_rows, next_cols);
          b.barrier();
          run_conv(b, blk.convs1[m], tmp1, tmp2, next_rows, next_rows, 1, d, (k * d - d) / 2, 0, false);
          b.barrier();
          run_act(b, blk.acts[2 * m + 1], tmp2, tmp1, next_rows, next_cols);
          b.barrier();
          run_conv(b, blk.convs2[m], tmp1, rb_x, next_rows, next_rows, 1, 1, (blk.convs2[m].taps - 1) / 2, 0, true);
          b.barrier();
        }
        if (j == 0) {
          b.copy_buffer(rb_x, acc, stage_bytes);
        } else {
          ops.record_audio_add_f32(b, rb_x, acc, stage_elems);
        }
        b.barrier();
      }
      ops.record_audio_scale_f32(b, acc, up_out, stage_elems, 1.0f / 3.0f);
      b.submit();

      cur = up_out;
      nxt = rb_x;
      cur_rows = next_rows;
      cur_cols = next_cols;
    }

    const std::size_t out_samples = std::size_t(cur_rows);
    const std::size_t pcm_bytes = out_samples * cfg_.streams * sizeof(float);
    const vk::BufferBinding d_pcm = arena.alloc(pcm_bytes);
    {
      vk::Batch b(ctx);
      run_act(b, act_post_, cur, t1_b, cur_rows, cur_cols);
      b.barrier();
      run_conv(b, conv_post_, t1_b, d_pcm, cur_rows, cur_rows, 1, 1, (conv_post_.taps - 1) / 2, 2, false);
      b.submit();
    }
    std::vector<float> chunk_pcm(out_samples * cfg_.streams);
    d_pcm.buffer->download(ctx, chunk_pcm.data(), pcm_bytes, d_pcm.offset);
    const std::size_t trim = std::size_t(s0 - lo) * cfg_.step_samples * cfg_.streams;
    const std::size_t keep = std::size_t(s1 - s0) * cfg_.step_samples * cfg_.streams;
    std::copy_n(chunk_pcm.data() + trim, keep, pcm.data() + std::size_t(s0) * cfg_.step_samples * cfg_.streams);
  }
  return pcm;
}

void write_wav_i16(const std::filesystem::path& path, const float* pcm_interleaved, int samples, int channels,
                   int sample_rate) {
  if (!pcm_interleaved || samples <= 0 || channels <= 0 || sample_rate <= 0) {
    throw std::invalid_argument("write_wav_i16: invalid audio buffer parameters");
  }
  std::error_code ec;
  if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path(), ec);
  struct FileCloser {
    void operator()(std::FILE* f) const noexcept {
      if (f) std::fclose(f);
    }
  };
  std::unique_ptr<std::FILE, FileCloser> out(os::open_file_write(path));
  if (!out) throw std::runtime_error("write_wav_i16: failed to open " + path.string());

  const std::size_t total = std::size_t(samples) * std::size_t(channels);
  const std::uint32_t data_bytes = static_cast<std::uint32_t>(total * 2u);
  const std::uint32_t byte_rate = static_cast<std::uint32_t>(sample_rate * channels * 2);
  const std::uint16_t block_align = static_cast<std::uint16_t>(channels * 2);

  std::uint8_t hdr[44] = {};
  std::copy_n("RIFF", 4, hdr + 0);
  put_u32_le(hdr + 4, 36u + data_bytes);
  std::copy_n("WAVE", 4, hdr + 8);
  std::copy_n("fmt ", 4, hdr + 12);
  put_u32_le(hdr + 16, 16u);
  put_u16_le(hdr + 20, 1u);
  put_u16_le(hdr + 22, static_cast<std::uint16_t>(channels));
  put_u32_le(hdr + 24, static_cast<std::uint32_t>(sample_rate));
  put_u32_le(hdr + 28, byte_rate);
  put_u16_le(hdr + 32, block_align);
  put_u16_le(hdr + 34, 16u);
  std::copy_n("data", 4, hdr + 36);
  put_u32_le(hdr + 40, data_bytes);

  std::vector<std::int16_t> buf(total);
  for (std::size_t i = 0; i < total; ++i) {
    const float v = std::clamp(std::isfinite(pcm_interleaved[i]) ? pcm_interleaved[i] : 0.0f, -1.0f, 1.0f);
    buf[i] = static_cast<std::int16_t>(std::lrint(double(v) * 32767.0));
  }
  const bool ok = std::fwrite(hdr, 1, sizeof(hdr), out.get()) == sizeof(hdr) &&
                  std::fwrite(buf.data(), 1, data_bytes, out.get()) == data_bytes;
  if (!ok) throw std::runtime_error("write_wav_i16: failed writing " + path.string());
}

}
