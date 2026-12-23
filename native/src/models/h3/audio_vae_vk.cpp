#include "models/h3/audio_vae_vk.h"

#include "core/math.h"
#include "core/os.h"
#include "models/common/resample.h"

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
  auto up = ctx.batch_uploads();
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

    const std::size_t out_samples = std::size_t(c_steps) * cfg_.step_samples;
    const std::size_t pcm_bytes = out_samples * cfg_.streams * sizeof(float);
    const vk::BufferBinding d_pcm = arena.alloc(pcm_bytes);

    {
      vk::Batch b(ctx);
      ops.record_audio_unnorm_f32(b, d_lat, vk_ops::whole(latents_mean_), vk_ops::whole(latents_std_), d_zu,
                                  cfg_.streams, c_steps, cfg_.channels);
      b.barrier();
      run_conv(b, dec_in_proj_, d_zu, cur, c_steps, c_steps, 1, 1, 0, 0, false);
      b.barrier();
      run_conv(b, conv_pre_, cur, nxt, c_steps, c_steps, 1, 1, (conv_pre_.taps - 1) / 2, 0, false);
      b.barrier();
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

        run_conv(b, st.up, cur, up_out, cur_rows, next_rows, st.stride, 1, (st.up.taps - st.stride) / 2, 1, false);
        for (int j = 0; j < 3; ++j) {
          const AmpBlock& blk = st.resblocks[j];
          b.copy_buffer(up_out, rb_x, stage_bytes);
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
            b.barrier();
          }
        }
        ops.record_audio_scale_f32(b, acc, up_out, stage_elems, 1.0f / 3.0f);
        b.barrier();

        cur = up_out;
        nxt = rb_x;
        cur_rows = next_rows;
        cur_cols = next_cols;
      }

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

namespace {

void host_layernorm_f32(const float* x, const float* gamma, const float* beta, float* out, int rows, int cols,
                        float eps = 1e-5f) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + std::size_t(r) * cols;
    float* yr = out + std::size_t(r) * cols;
    double sum = 0.0, sq = 0.0;
    for (int c = 0; c < cols; ++c) {
      sum += double(xr[c]);
      sq += double(xr[c]) * double(xr[c]);
    }
    const double mean = sum / double(cols);
    const double inv = 1.0 / std::sqrt(std::max(0.0, sq / double(cols) - mean * mean) + double(eps));
    for (int c = 0; c < cols; ++c) {
      yr[c] = float((double(xr[c]) - mean) * inv) * gamma[c] + beta[c];
    }
  }
}

void host_linear_f32(const float* x, const float* w, const float* b, float* y, int rows, int out_c, int in_c,
                     bool add = false) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + std::size_t(r) * in_c;
    float* yr = y + std::size_t(r) * out_c;
    for (int o = 0; o < out_c; ++o) {
      double acc = add ? double(yr[o]) : 0.0;
      if (b) acc += double(b[o]);
      const float* wr = w + std::size_t(o) * in_c;
      for (int i = 0; i < in_c; ++i) acc += double(xr[i]) * double(wr[i]);
      yr[o] = float(acc);
    }
  }
}

}

bool EncoderConfig::matches(const Safetensors& st) noexcept {
  return st.has("encoder.block.0.weight") && st.has("mean_proj.weight") && st.has("latents_mean") &&
         st.has("latents_std");
}

Encoder Encoder::load(vk::Context& ctx, const std::filesystem::path& path) {
  Safetensors st(path);
  return load(ctx, st);
}

Encoder Encoder::load(vk::Context& ctx, const Safetensors& st) {
  auto up = ctx.batch_uploads();
  if (!EncoderConfig::matches(st)) throw std::runtime_error(st.path().string() + ": not an H3 audio VAE encoder");
  Encoder enc;
  enc.latents_mean_ = upload_f32(ctx, st, "latents_mean");
  enc.latents_std_ = upload_f32(ctx, st, "latents_std");
  enc.cfg_.channels = static_cast<int>(st.at("latents_mean").shape[0]);
  enc.stem_ = load_conv(ctx, st, "encoder.block.0", false);

  static constexpr int k_enc_dil[3] = {1, 3, 9};
  int stride_prod = 1;
  int blk_idx = 1;
  while (st.has("encoder.block." + std::to_string(blk_idx) + ".block.4.weight")) {
    const std::string bp = "encoder.block." + std::to_string(blk_idx) + ".block.";
    EncBlock eb;
    for (int u = 0; u < 3; ++u) {
      const std::string up = bp + std::to_string(u) + ".block.";
      eb.units[u].alpha_a = upload_f32(ctx, st, up + "0.alpha");
      eb.units[u].wide = load_conv(ctx, st, up + "1", false);
      eb.units[u].alpha_b = upload_f32(ctx, st, up + "2.alpha");
      eb.units[u].narrow = load_conv(ctx, st, up + "3", false);
      eb.units[u].dilation = k_enc_dil[u];
    }
    eb.alpha = upload_f32(ctx, st, bp + "3.alpha");
    eb.down = load_conv(ctx, st, bp + "4", false);
    eb.stride = std::max(1, eb.down.taps / 2);
    stride_prod *= eb.stride;
    enc.blocks_.push_back(std::move(eb));
    ++blk_idx;
  }
  enc.cfg_.num_blocks = static_cast<int>(enc.blocks_.size());
  enc.cfg_.step_samples = stride_prod;
  enc.final_alpha_ = upload_f32(ctx, st, "encoder.block." + std::to_string(blk_idx) + ".alpha");
  enc.last_ = load_conv(ctx, st, "encoder.block." + std::to_string(blk_idx + 1), false);
  enc.cfg_.width = enc.last_.out_c;

  const int w = enc.cfg_.width;
  const int c = enc.cfg_.channels;
  enc.norm1_w_ = read_as<float>(st, "pre_block.norm1.weight");
  enc.norm1_b_ = read_as<float>(st, "pre_block.norm1.bias");
  enc.norm3_w_ = read_as<float>(st, "pre_block.norm3.weight");
  enc.norm3_b_ = read_as<float>(st, "pre_block.norm3.bias");
  enc.qkv_w_ = read_as<float>(st, "pre_block.attn.qkv.weight");
  enc.qkv_b_.resize(std::size_t(3) * w, 0.0f);
  if (st.has("pre_block.attn.q_bias")) {
    const auto qb = read_as<float>(st, "pre_block.attn.q_bias");
    const auto kb = st.has("pre_block.attn.zero_k_bias") ? read_as<float>(st, "pre_block.attn.zero_k_bias")
                                                         : std::vector<float>(std::size_t(w), 0.0f);
    const auto vb = read_as<float>(st, "pre_block.attn.v_bias");
    std::copy_n(qb.begin(), w, enc.qkv_b_.begin());
    std::copy_n(kb.begin(), w, enc.qkv_b_.begin() + w);
    std::copy_n(vb.begin(), w, enc.qkv_b_.begin() + 2 * w);
  }
  enc.proj_w_ = read_as<float>(st, "pre_block.proj.weight");
  enc.proj_b_ = read_as<float>(st, "pre_block.proj.bias");
  enc.attn_proj_w_ = read_as<float>(st, "pre_block.attn.proj.weight");
  enc.attn_proj_b_ = read_as<float>(st, "pre_block.attn.proj.bias");
  enc.norm2_w_ = read_as<float>(st, "pre_block.norm2.weight");
  enc.norm2_b_ = read_as<float>(st, "pre_block.norm2.bias");
  enc.norm_mlp_w_ = read_as<float>(st, "pre_block.mlp.norm.weight");
  enc.norm_mlp_b_ = read_as<float>(st, "pre_block.mlp.norm.bias");
  enc.mlp_w0_w_ = read_as<float>(st, "pre_block.mlp.w0.weight");
  enc.mlp_w0_b_ = read_as<float>(st, "pre_block.mlp.w0.bias");
  enc.mlp_w1_w_ = read_as<float>(st, "pre_block.mlp.w1.weight");
  enc.mlp_w1_b_ = read_as<float>(st, "pre_block.mlp.w1.bias");
  enc.mlp_w2_w_ = read_as<float>(st, "pre_block.mlp.w2.weight");
  enc.mlp_w2_b_ = read_as<float>(st, "pre_block.mlp.w2.bias");
  enc.mean_proj_w_ = read_as<float>(st, "mean_proj.weight");
  enc.mean_proj_b_ = read_as<float>(st, "mean_proj.bias");
  (void)c;
  return enc;
}

std::vector<float> Encoder::encode_pcm(vk::Context& ctx, vk_ops::Kernels& ops, const float* pcm_interleaved,
                                       int samples, int channels, int sample_rate, int& out_steps) const {
  if (!pcm_interleaved || samples <= 0 || channels < 1 || channels > 2 || sample_rate <= 0) {
    throw std::invalid_argument("h3_audio_vae_vk::Encoder: invalid PCM input");
  }
  const media::ResampledAudio rs =
      media::resample_polyphase(pcm_interleaved, samples, channels, sample_rate, cfg_.streams, cfg_.sample_rate);
  const int steps = rs.count / cfg_.step_samples;
  if (steps < 1) throw std::invalid_argument("h3_audio_vae_vk::Encoder: audio shorter than 1 latent step");
  out_steps = steps;
  const int first = (rs.count % cfg_.step_samples) / 2;
  const int c_len = steps * cfg_.step_samples;

  // Input layout for conv1d_f32: [streams, rows, in_c=1]
  std::vector<float> wave_in(std::size_t(cfg_.streams) * c_len);
  for (int s = 0; s < cfg_.streams; ++s) {
    std::copy_n(rs.samples.data() + std::size_t(s) * rs.count + first, c_len,
                wave_in.data() + std::size_t(s) * c_len);
  }

  std::size_t max_elems = std::size_t(cfg_.streams) * c_len * stem_.out_c;
  {
    int cur_r = c_len;
    for (const auto& blk : blocks_) {
      max_elems = std::max(max_elems, std::size_t(cfg_.streams) * cur_r * blk.down.in_c);
      cur_r /= blk.stride;
      max_elems = std::max(max_elems, std::size_t(cfg_.streams) * cur_r * blk.down.out_c);
    }
  }
  const std::size_t al = ctx.info().min_storage_buffer_align;
  const std::size_t slot_b = round_up(max_elems * sizeof(float), al);
  vk::Arena arena(ctx, slot_b * 3u + round_up(wave_in.size() * sizeof(float), al) + al * 8u,
                  vk::MemoryUsage::device_local);
  const vk::BufferBinding d_wave = arena.alloc(wave_in.size() * sizeof(float));
  vk::BufferBinding x_b = arena.alloc(slot_b);
  vk::BufferBinding h_b = arena.alloc(slot_b);
  vk::BufferBinding g_b = arena.alloc(slot_b);
  arena.buffer_mut().upload(ctx, wave_in.data(), wave_in.size() * sizeof(float), d_wave.offset);

  auto run_conv = [&](vk::Batch& b, const Conv1dLayer& l, vk::BufferBinding in, vk::BufferBinding out, int in_rows,
                      int out_rows, int stride, int dil, int pad, bool add_out) {
    const auto wb = vk_ops::whole(l.weight);
    const auto bb = vk_ops::whole(l.bias);
    ops.record_conv1d_f32(b, in, wb, l.bias.valid() ? &bb : nullptr, out,
                          {cfg_.streams, in_rows, l.in_c, out_rows, l.out_c, l.taps, stride, dil, pad, 0, add_out});
  };

  int cur_rows = c_len;
  int cur_cols = stem_.out_c;
  {
    vk::Batch b(ctx);
    run_conv(b, stem_, d_wave, {x_b.buffer, x_b.offset, std::size_t(cfg_.streams) * cur_rows * cur_cols * 4u}, cur_rows,
             cur_rows, 1, 1, (stem_.taps - 1) / 2, false);
    b.submit();
  }

  for (const EncBlock& blk : blocks_) {
    const std::size_t cur_bytes = std::size_t(cfg_.streams) * cur_rows * cur_cols * sizeof(float);
    const int nxt_rows = cur_rows / blk.stride;
    const int nxt_cols = blk.down.out_c;
    const std::size_t nxt_bytes = std::size_t(cfg_.streams) * nxt_rows * nxt_cols * sizeof(float);
    vk::Batch b(ctx);
    for (const EncUnit& u : blk.units) {
      ops.record_audio_snake1d_f32(b, {x_b.buffer, x_b.offset, cur_bytes}, vk_ops::whole(u.alpha_a),
                                   {h_b.buffer, h_b.offset, cur_bytes}, cfg_.streams, cur_rows, cur_cols);
      b.barrier();
      run_conv(b, u.wide, {h_b.buffer, h_b.offset, cur_bytes}, {g_b.buffer, g_b.offset, cur_bytes}, cur_rows, cur_rows,
               1, u.dilation, ((u.wide.taps - 1) / 2) * u.dilation, false);
      b.barrier();
      ops.record_audio_snake1d_f32(b, {g_b.buffer, g_b.offset, cur_bytes}, vk_ops::whole(u.alpha_b),
                                   {h_b.buffer, h_b.offset, cur_bytes}, cfg_.streams, cur_rows, cur_cols);
      b.barrier();
      run_conv(b, u.narrow, {h_b.buffer, h_b.offset, cur_bytes}, {x_b.buffer, x_b.offset, cur_bytes}, cur_rows,
               cur_rows, 1, 1, 0, true);
      b.barrier();
    }
    ops.record_audio_snake1d_f32(b, {x_b.buffer, x_b.offset, cur_bytes}, vk_ops::whole(blk.alpha),
                                 {h_b.buffer, h_b.offset, cur_bytes}, cfg_.streams, cur_rows, cur_cols);
    b.barrier();
    run_conv(b, blk.down, {h_b.buffer, h_b.offset, cur_bytes}, {g_b.buffer, g_b.offset, nxt_bytes}, cur_rows, nxt_rows,
             blk.stride, 1, (blk.stride + 1) / 2, false);
    b.submit();
    std::swap(x_b, g_b);
    cur_rows = nxt_rows;
    cur_cols = nxt_cols;
  }

  const std::size_t enc_bytes = std::size_t(cfg_.streams) * steps * cur_cols * sizeof(float);
  {
    vk::Batch b(ctx);
    ops.record_audio_snake1d_f32(b, {x_b.buffer, x_b.offset, enc_bytes}, vk_ops::whole(final_alpha_),
                                 {h_b.buffer, h_b.offset, enc_bytes}, cfg_.streams, steps, cur_cols);
    b.barrier();
    run_conv(b, last_, {h_b.buffer, h_b.offset, enc_bytes}, {g_b.buffer, g_b.offset, enc_bytes}, steps, steps, 1, 1,
             (last_.taps - 1) / 2, false);
    b.submit();
  }

  const int rows = cfg_.streams * steps;
  const int w = cfg_.width;
  const int c = cfg_.channels;
  std::vector<float> enc_h(std::size_t(rows) * w);
  g_b.buffer->download(ctx, enc_h.data(), enc_bytes, g_b.offset);

  std::vector<float> n1(enc_h.size()), n3(enc_h.size());
  host_layernorm_f32(enc_h.data(), norm1_w_.data(), norm1_b_.data(), n1.data(), rows, w);
  host_layernorm_f32(enc_h.data(), norm3_w_.data(), norm3_b_.data(), n3.data(), rows, w);

  std::vector<float> qkv(std::size_t(rows) * 3 * w);
  host_linear_f32(n1.data(), qkv_w_.data(), qkv_b_.data(), qkv.data(), rows, 3 * w, w);

  const int attn_heads = (w >= 256 && (w % 256) == 0 && (256 % c) == 0)
                             ? (w / 256)
                             : ((w >= 8 * c && (w % (8 * c)) == 0) ? 8 : std::max(1, w / c));
  const int hdim = std::max(1, w / attn_heads);
  const int pool = std::max(1, hdim / c);
  const float scale = 1.0f / std::sqrt(float(hdim));
  std::vector<float> pooled(std::size_t(rows) * c, 0.0f);
  std::vector<double> acc(static_cast<std::size_t>(hdim));
  std::vector<double> scores(static_cast<std::size_t>(steps));
  for (int s = 0; s < cfg_.streams; ++s) {
    for (int t = 0; t < steps; ++t) {
      const int row_q = s * steps + t;
      std::fill(acc.begin(), acc.end(), 0.0);
      for (int hd = 0; hd < attn_heads; ++hd) {
        const float* q_ptr = qkv.data() + std::size_t(row_q) * 3 * w + std::size_t(hd) * hdim;
        double max_sc = -1e30;
        for (int tk = 0; tk <= t; ++tk) {
          const float* k_ptr = qkv.data() + std::size_t(s * steps + tk) * 3 * w + w + std::size_t(hd) * hdim;
          double dot = 0.0;
          for (int d = 0; d < hdim; ++d) dot += double(q_ptr[d]) * double(k_ptr[d]);
          scores[std::size_t(tk)] = dot * double(scale);
          max_sc = std::max(max_sc, scores[std::size_t(tk)]);
        }
        double denom = 0.0;
        for (int tk = 0; tk <= t; ++tk) {
          scores[std::size_t(tk)] = std::exp(scores[std::size_t(tk)] - max_sc);
          denom += scores[std::size_t(tk)];
        }
        const double inv_denom = 1.0 / std::max(denom, 1e-12);
        for (int tk = 0; tk <= t; ++tk) {
          const float* v_ptr = qkv.data() + std::size_t(s * steps + tk) * 3 * w + 2 * w + std::size_t(hd) * hdim;
          const double wt = scores[std::size_t(tk)] * inv_denom;
          for (int d = 0; d < hdim; ++d) acc[std::size_t(d)] += wt * double(v_ptr[d]);
        }
      }
      const double norm_f = 1.0 / double(attn_heads * pool);
      for (int ch = 0; ch < c; ++ch) {
        double psum = 0.0;
        for (int pi = 0; pi < pool && ch * pool + pi < hdim; ++pi) psum += acc[std::size_t(ch * pool + pi)];
        pooled[std::size_t(row_q) * c + ch] = float(psum * norm_f);
      }
    }
  }

  std::vector<float> mixed(std::size_t(rows) * c, 0.0f);
  host_linear_f32(n3.data(), proj_w_.data(), proj_b_.data(), mixed.data(), rows, c, w, false);
  host_linear_f32(pooled.data(), attn_proj_w_.data(), attn_proj_b_.data(), mixed.data(), rows, c, c, true);

  std::vector<float> n2(mixed.size()), nb(mixed.size());
  host_layernorm_f32(mixed.data(), norm2_w_.data(), norm2_b_.data(), n2.data(), rows, c);
  host_layernorm_f32(n2.data(), norm_mlp_w_.data(), norm_mlp_b_.data(), nb.data(), rows, c);
  const int mlp_h = static_cast<int>(mlp_w0_b_.size());
  std::vector<float> g0(std::size_t(rows) * mlp_h), g1(std::size_t(rows) * mlp_h);
  host_linear_f32(nb.data(), mlp_w0_w_.data(), mlp_w0_b_.data(), g0.data(), rows, mlp_h, c);
  host_linear_f32(nb.data(), mlp_w1_w_.data(), mlp_w1_b_.data(), g1.data(), rows, mlp_h, c);
  for (std::size_t i = 0; i < g0.size(); ++i) {
    const float g = g0[i];
    g0[i] = 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))) * g1[i];
  }
  host_linear_f32(g0.data(), mlp_w2_w_.data(), mlp_w2_b_.data(), mixed.data(), rows, c, mlp_h, true);

  std::vector<float> z_stc(std::size_t(rows) * c);
  host_linear_f32(mixed.data(), mean_proj_w_.data(), mean_proj_b_.data(), z_stc.data(), rows, c, c);

  const vk::Buffer d_z = upload_f32_vec(ctx, z_stc);
  vk::Buffer d_lat(ctx, z_stc.size() * sizeof(float), vk::MemoryUsage::device_local);
  {
    vk::Batch b(ctx);
    ops.record_audio_norm_f32(b, vk_ops::whole(d_z), vk_ops::whole(latents_mean_), vk_ops::whole(latents_std_),
                              vk_ops::whole(d_lat), cfg_.streams, steps, c);
    b.submit();
  }
  std::vector<float> lat_cst(z_stc.size());
  d_lat.download(ctx, lat_cst.data(), lat_cst.size() * sizeof(float));
  return lat_cst;
}

}
