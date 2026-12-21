#include "models/diffusion_vk.h"

#include "core/dtype.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

namespace tela::diffusion_vk {
namespace {

constexpr int k_time_dim = 128;

vk::Buffer upload_bf16(vk::Context& ctx, const Safetensors& st, const std::string& key) {
  const auto vals = read_as<BF16>(st, key);
  vk::Buffer buf(ctx, vals.size() * sizeof(BF16), vk::MemoryUsage::device_local);
  buf.upload(ctx, vals.data(), vals.size() * sizeof(BF16));
  return buf;
}

vk::Buffer maybe_upload_bf16(vk::Context& ctx, const Safetensors& st, const std::string& key) {
  if (!st.has(key)) return {};
  return upload_bf16(ctx, st, key);
}

std::vector<float> make_sinusoidal_time(float sigma) {
  std::vector<float> emb(k_time_dim, 0.0f);
  const int half = k_time_dim / 2;
  const float t = sigma * 1000.0f;
  for (int i = 0; i < half; ++i) {
    const float freq = std::exp(-std::log(10000.0f) * float(i) / float(half));
    const float ang = t * freq;
    emb[std::size_t(i)] = std::cos(ang);
    emb[std::size_t(half + i)] = std::sin(ang);
  }
  return emb;
}

std::vector<float> make_noise(std::size_t count, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> dist(0.0f, 1.0f);
  std::vector<float> out(count);
  for (float& v : out) v = dist(rng);
  return out;
}

std::vector<float> make_sigmas(int steps, float shift) {
  std::vector<float> sigmas(std::size_t(steps) + 1u);
  const double s = (std::isfinite(shift) && shift > 0.0f) ? double(shift) : 1.0;
  for (int i = 0; i <= steps; ++i) {
    const double t = 1.0 - double(i) / double(steps);
    sigmas[std::size_t(i)] = static_cast<float>((s * t) / (1.0 + (s - 1.0) * t));
  }
  return sigmas;
}

int pick_groups(int channels) noexcept {
  for (int g : {32, 16, 8, 4, 2, 1}) {
    if ((channels % g) == 0) return g;
  }
  return 1;
}

}

bool Config::matches(const Safetensors& st) noexcept {
  return st.has("dit.proj_in.weight") && st.has("dit.proj_out.weight") && st.has("vae.conv_in.weight") &&
         st.has("vae.conv_out.weight");
}

Config Config::probe(const Safetensors& st) {
  if (!matches(st)) throw std::runtime_error(st.path().string() + ": not a Vulkan diffusion checkpoint");
  Config c;
  const auto& pin = st.at("dit.proj_in.weight");
  const auto& pout = st.at("dit.proj_out.weight");
  const auto& cin = st.at("vae.conv_in.weight");
  if (pin.shape.size() != 2 || pout.shape.size() != 2 || cin.shape.size() != 4) {
    throw std::runtime_error("diffusion_vk: invalid projection or conv_in tensor rank");
  }
  c.hidden = static_cast<int>(pin.shape[0]);
  c.latent_channels = static_cast<int>(cin.shape[1]);
  c.vae_mid = static_cast<int>(cin.shape[0]);
  c.vae_groups = pick_groups(c.vae_mid);

  const int patch_dim = static_cast<int>(pout.shape[0]);
  if (c.latent_channels <= 0 || (patch_dim % c.latent_channels) != 0) {
    throw std::runtime_error("diffusion_vk: incompatible patch_dim and latent_channels");
  }
  const int pp = patch_dim / c.latent_channels;
  const int ps = static_cast<int>(std::lround(std::sqrt(double(pp))));
  if (ps <= 0 || ps * ps != pp) throw std::runtime_error("diffusion_vk: non-square patch size");
  c.patch_size = ps;

  while (st.has("dit.blocks." + std::to_string(c.layers) + ".input_layernorm.weight") ||
         st.has("dit.blocks." + std::to_string(c.layers) + ".norm1.weight")) {
    ++c.layers;
  }
  if (c.layers <= 0) throw std::runtime_error("diffusion_vk: no DiT blocks found");

  const std::string b0 = "dit.blocks.0.";
  const std::string attn_p = st.has(b0 + "self_attn.q_proj.weight") ? (b0 + "self_attn.") : b0;
  const std::string mlp_p = st.has(b0 + "mlp.gate_up_proj.weight") ? (b0 + "mlp.") : b0;
  const auto& qw = st.at(attn_p + "q_proj.weight");
  const auto& kw = st.at(attn_p + "k_proj.weight");
  const auto& guw = st.at(mlp_p + "gate_up_proj.weight");

  const int q_dim = static_cast<int>(qw.shape[0]);
  const int kv_dim = static_cast<int>(kw.shape[0]);
  c.intermediate = static_cast<int>(guw.shape[0]) / 2;

  if (const auto it = st.metadata().find("head_dim"); it != st.metadata().end()) {
    const int hd = std::stoi(it->second);
    if (hd <= 0 || (q_dim % hd) != 0 || (kv_dim % hd) != 0) {
      throw std::runtime_error("diffusion_vk: metadata head_dim does not divide q_dim and kv_dim");
    }
    c.head_dim = hd;
  } else {
    for (int hd : {128, 64, 32, 16, 8}) {
      if ((q_dim % hd) == 0 && (kv_dim % hd) == 0) {
        c.head_dim = hd;
        break;
      }
    }
  }
  if (c.head_dim <= 0) throw std::runtime_error("diffusion_vk: unsupported head_dim");
  c.q_heads = q_dim / c.head_dim;
  c.kv_heads = kv_dim / c.head_dim;
  return c;
}

Pipeline Pipeline::load(vk::Context& ctx, const std::filesystem::path& path, vk_nn::WeightFormat format,
                        int int4_group_size, const vk_lora::Stack* lora) {
  Safetensors st(path);
  Pipeline p;
  p.cfg_ = Config::probe(st);
  p.cfg_.format = format;
  p.cfg_.int4_group_size = int4_group_size;

  p.proj_in_ = vk_nn::Linear::load_bf16(ctx, st, "dit.proj_in.weight", "dit.proj_in.bias", lora);
  p.time_proj_ = vk_nn::Linear::load_bf16(ctx, st, "dit.time_proj.weight", "dit.time_proj.bias", lora);
  p.final_norm_ = upload_bf16(ctx, st, "dit.final_norm.weight");
  p.proj_out_ = vk_nn::Linear::load_bf16(ctx, st, "dit.proj_out.weight", "dit.proj_out.bias", lora);

  vk_nn::BlockConfig bcfg;
  bcfg.hidden = p.cfg_.hidden;
  bcfg.intermediate = p.cfg_.intermediate;
  bcfg.q_heads = p.cfg_.q_heads;
  bcfg.kv_heads = p.cfg_.kv_heads;
  bcfg.head_dim = p.cfg_.head_dim;
  bcfg.rms_eps = p.cfg_.rms_eps;
  bcfg.rope_theta = p.cfg_.rope_theta;
  bcfg.causal = false;
  bcfg.has_qk_norm = false;
  bcfg.format = format;
  bcfg.int4_group_size = int4_group_size;

  p.blocks_.reserve(std::size_t(p.cfg_.layers));
  for (int i = 0; i < p.cfg_.layers; ++i) {
    p.blocks_.push_back(vk_nn::TransformerBlock::load(ctx, st, "dit.blocks." + std::to_string(i) + ".", bcfg, lora));
  }

  p.vae_conv_in_w_ = upload_bf16(ctx, st, "vae.conv_in.weight");
  p.vae_conv_in_b_ = maybe_upload_bf16(ctx, st, "vae.conv_in.bias");
  p.vae_norm1_w_ = upload_bf16(ctx, st, "vae.norm1.weight");
  p.vae_norm1_b_ = upload_bf16(ctx, st, "vae.norm1.bias");
  p.vae_conv_mid_w_ = upload_bf16(ctx, st, "vae.conv_mid.weight");
  p.vae_conv_mid_b_ = maybe_upload_bf16(ctx, st, "vae.conv_mid.bias");
  p.vae_norm2_w_ = upload_bf16(ctx, st, "vae.norm2.weight");
  p.vae_norm2_b_ = upload_bf16(ctx, st, "vae.norm2.bias");
  p.vae_conv_out_w_ = upload_bf16(ctx, st, "vae.conv_out.weight");
  p.vae_conv_out_b_ = maybe_upload_bf16(ctx, st, "vae.conv_out.bias");
  return p;
}

void Pipeline::run_dit_pass(vk::Context& ctx, vk_ops::Kernels& ops, vk::Arena& arena, const vk::Buffer& x_lat,
                            vk::Buffer& v_out, const std::vector<float>& t_embed, const std::vector<float>& cond_add,
                            int frames, int lat_h, int lat_w, const vk_ops::SparkParams* spark) const {
  const int p = cfg_.patch_size;
  const int pdim = cfg_.latent_channels * p * p;
  const int tokens = frames * (lat_h / p) * (lat_w / p);
  const std::size_t tok_bytes = std::size_t(tokens) * std::size_t(pdim) * sizeof(BF16);
  const std::size_t h_bytes = std::size_t(tokens) * std::size_t(cfg_.hidden) * sizeof(BF16);

  std::vector<BF16> t_bf16(k_time_dim);
  for (int i = 0; i < k_time_dim; ++i) t_bf16[std::size_t(i)] = host_dtype::float_to_bf16(t_embed[std::size_t(i)]);
  vk::Buffer d_temb(ctx, t_bf16.size() * sizeof(BF16), vk::MemoryUsage::device_local);
  d_temb.upload(ctx, t_bf16.data(), t_bf16.size() * sizeof(BF16));

  vk::Buffer d_cond;
  const bool has_cond = cond_add.size() == std::size_t(cfg_.hidden);
  if (has_cond) {
    std::vector<BF16> cb(std::size_t(cfg_.hidden));
    for (int i = 0; i < cfg_.hidden; ++i) cb[std::size_t(i)] = host_dtype::float_to_bf16(cond_add[std::size_t(i)]);
    d_cond = vk::Buffer(ctx, cb.size() * sizeof(BF16), vk::MemoryUsage::device_local);
    d_cond.upload(ctx, cb.data(), cb.size() * sizeof(BF16));
  }

  auto scope = arena.scope();
  const vk::BufferBinding tok = arena.alloc(tok_bytes);
  const vk::BufferBinding hidden = arena.alloc(h_bytes);
  const vk::BufferBinding t_hidden = arena.alloc(std::size_t(cfg_.hidden) * sizeof(BF16));
  const vk::BufferBinding norm_tmp = arena.alloc(h_bytes);
  const vk::BufferBinding pred_tok = arena.alloc(tok_bytes);

  vk::Batch batch(ctx);
  ops.record_patchify(batch, vk_ops::whole(x_lat), tok, frames, cfg_.latent_channels, lat_h, lat_w, p);
  batch.barrier();

  proj_in_.record(batch, ops, tok, hidden, tokens, &arena);
  time_proj_.record(batch, ops, vk_ops::whole(d_temb), t_hidden, 1, &arena);
  batch.barrier();

  for (int t = 0; t < tokens; ++t) {
    const vk::BufferBinding row{hidden.buffer, hidden.offset + std::size_t(t) * std::size_t(cfg_.hidden) * sizeof(BF16),
                                std::size_t(cfg_.hidden) * sizeof(BF16)};
    ops.record_add_bf16(batch, row, t_hidden, std::size_t(cfg_.hidden));
    if (has_cond) ops.record_add_bf16(batch, row, vk_ops::whole(d_cond), std::size_t(cfg_.hidden));
  }
  batch.barrier();

  for (int i = 0; i < static_cast<int>(blocks_.size()); ++i) {
    blocks_[std::size_t(i)].record(batch, ops, arena, hidden, tokens, 0, nullptr, 0, spark);
  }

  const vk::BufferBinding fnw = vk_ops::whole(final_norm_);
  ops.record_rmsnorm_bf16(batch, hidden, &fnw, nullptr, nullptr, nullptr, nullptr, norm_tmp, tokens, cfg_.hidden,
                          cfg_.rms_eps);
  batch.barrier();

  proj_out_.record(batch, ops, norm_tmp, pred_tok, tokens, &arena);
  batch.barrier();

  ops.record_unpatchify(batch, pred_tok, vk_ops::whole(v_out), frames, cfg_.latent_channels, lat_h, lat_w, p);
  batch.submit();
}

RenderOutput Pipeline::render(vk::Context& ctx, vk_ops::Kernels& ops, const RenderRequest& req) const {
  const int align = 4 * cfg_.patch_size;
  if (req.width <= 0 || req.height <= 0 || (req.width % align) != 0 || (req.height % align) != 0) {
    throw std::invalid_argument("diffusion_vk: width and height must be positive multiples of " + std::to_string(align));
  }
  if (req.frames <= 0 || req.steps <= 0) {
    throw std::invalid_argument("diffusion_vk: frames and steps must be positive");
  }

  const auto t_start = std::chrono::steady_clock::now();
  const int lat_h = req.height / 4;
  const int lat_w = req.width / 4;
  const int p = cfg_.patch_size;
  const int tokens = req.frames * (lat_h / p) * (lat_w / p);
  const std::size_t lat_elems = std::size_t(req.frames) * cfg_.latent_channels * lat_h * lat_w;
  const std::size_t lat_bytes = lat_elems * sizeof(float);

  const std::vector<float> init_noise = make_noise(lat_elems, req.seed);
  vk::Buffer d_x(ctx, lat_bytes, vk::MemoryUsage::device_local);
  vk::Buffer d_v(ctx, lat_bytes, vk::MemoryUsage::device_local);
  vk::Buffer d_vu;
  d_x.upload(ctx, init_noise.data(), lat_bytes);
  const bool use_cfg = req.cfg_scale > 1.0f;
  if (use_cfg) d_vu = vk::Buffer(ctx, lat_bytes, vk::MemoryUsage::device_local);

  const std::size_t al = ctx.info().min_storage_buffer_align;
  std::size_t dit_scratch = 0;
  for (const auto& blk : blocks_) dit_scratch = std::max(dit_scratch, blk.scratch_bytes(tokens, al));
  dit_scratch += std::max({proj_in_.lora_scratch_bytes(tokens, al), time_proj_.lora_scratch_bytes(1, al),
                           proj_out_.lora_scratch_bytes(tokens, al)});
  dit_scratch += std::size_t(tokens) * (std::size_t(cfg_.hidden) * 2u + std::size_t(cfg_.latent_channels * p * p) * 2u) *
                     sizeof(BF16) +
                 std::size_t(cfg_.hidden) * sizeof(BF16) + al * 8u;
  vk::Arena arena(ctx, dit_scratch, vk::MemoryUsage::device_local);

  const std::vector<float> sigmas = make_sigmas(req.steps, req.shift);
  const int warmup_steps = req.spark.enabled ? static_cast<int>(std::floor(req.spark.warmup * float(req.steps))) : 0;
  const auto t_dit0 = std::chrono::steady_clock::now();
  for (int s = 0; s < req.steps; ++s) {
    const float sigma_t = sigmas[std::size_t(s)];
    const float sigma_next = sigmas[std::size_t(s + 1)];
    const float dt = sigma_next - sigma_t;
    const auto t_emb = make_sinusoidal_time(sigma_t);
    const vk_ops::SparkParams* step_spark = (req.spark.enabled && s >= warmup_steps) ? &req.spark : nullptr;

    run_dit_pass(ctx, ops, arena, d_x, d_v, t_emb, req.cond_bias, req.frames, lat_h, lat_w, step_spark);
    if (use_cfg) {
      run_dit_pass(ctx, ops, arena, d_x, d_vu, t_emb, req.uncond_bias, req.frames, lat_h, lat_w, step_spark);
      vk::Batch batch(ctx);
      ops.record_cfg_combine(batch, vk_ops::whole(d_v), vk_ops::whole(d_vu), lat_elems, req.cfg_scale);
      batch.submit();
    }
    vk::Batch batch(ctx);
    const vk::BufferBinding vb = vk_ops::whole(d_v);
    ops.record_sampler_step(batch, vk_ops::whole(d_x), &vb, nullptr, lat_elems, 1.0f, dt, 0.0f);
    batch.submit();
  }
  const double dit_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dit0).count();

  RenderOutput out;
  out.frames = req.frames;
  out.width = req.width;
  out.height = req.height;
  out.latent_c = cfg_.latent_channels;
  out.latent_h = lat_h;
  out.latent_w = lat_w;
  out.dit_ms = dit_ms;
  out.latent.resize(lat_elems);
  d_x.download(ctx, out.latent.data(), lat_bytes);

  const auto t_vae0 = std::chrono::steady_clock::now();
  const int h2 = lat_h * 2, w2 = lat_w * 2;
  const int h4 = req.height, w4 = req.width;
  const std::size_t b1 = std::size_t(req.frames) * cfg_.vae_mid * lat_h * lat_w * sizeof(float);
  const std::size_t b2 = std::size_t(req.frames) * cfg_.vae_mid * h2 * w2 * sizeof(float);
  const std::size_t b4 = std::size_t(req.frames) * cfg_.vae_mid * h4 * w4 * sizeof(float);
  const std::size_t brgb_f = std::size_t(req.frames) * 3u * h4 * w4 * sizeof(float);
  const std::size_t brgba = std::size_t(req.frames) * h4 * w4 * sizeof(std::uint32_t);

  vk::Buffer d_f1(ctx, b1, vk::MemoryUsage::device_local);
  vk::Buffer d_f1n(ctx, b1, vk::MemoryUsage::device_local);
  vk::Buffer d_f2u(ctx, b2, vk::MemoryUsage::device_local);
  vk::Buffer d_f2(ctx, b2, vk::MemoryUsage::device_local);
  vk::Buffer d_f2n(ctx, b2, vk::MemoryUsage::device_local);
  vk::Buffer d_f4u(ctx, b4, vk::MemoryUsage::device_local);
  vk::Buffer d_rgb_f(ctx, brgb_f, vk::MemoryUsage::device_local);
  vk::Buffer d_rgba(ctx, brgba, vk::MemoryUsage::device_local);

  {
    vk::Batch batch(ctx);
    const auto cin_b = vae_conv_in_b_.valid() ? std::optional<vk::BufferBinding>(vk_ops::whole(vae_conv_in_b_))
                                              : std::nullopt;
    const auto cmid_b = vae_conv_mid_b_.valid() ? std::optional<vk::BufferBinding>(vk_ops::whole(vae_conv_mid_b_))
                                                : std::nullopt;
    const auto cout_b = vae_conv_out_b_.valid() ? std::optional<vk::BufferBinding>(vk_ops::whole(vae_conv_out_b_))
                                                : std::nullopt;
    const vk::BufferBinding n1w = vk_ops::whole(vae_norm1_w_);
    const vk::BufferBinding n1b = vk_ops::whole(vae_norm1_b_);
    const vk::BufferBinding n2w = vk_ops::whole(vae_norm2_w_);
    const vk::BufferBinding n2b = vk_ops::whole(vae_norm2_b_);

    ops.record_conv2d(batch, vk_ops::whole(d_x), vk_ops::whole(vae_conv_in_w_), cin_b ? &*cin_b : nullptr,
                      vk_ops::whole(d_f1), {req.frames, cfg_.latent_channels, lat_h, lat_w, cfg_.vae_mid, 3, 3, 1, 1, false});
    batch.barrier();
    ops.record_groupnorm(batch, vk_ops::whole(d_f1), &n1w, &n1b, vk_ops::whole(d_f1n),
                         {req.frames, cfg_.vae_mid, lat_h, lat_w, cfg_.vae_groups, 1e-6f, true});
    batch.barrier();
    ops.record_upsample2x(batch, vk_ops::whole(d_f1n), vk_ops::whole(d_f2u), req.frames, cfg_.vae_mid, lat_h, lat_w);
    batch.barrier();
    ops.record_conv2d(batch, vk_ops::whole(d_f2u), vk_ops::whole(vae_conv_mid_w_), cmid_b ? &*cmid_b : nullptr,
                      vk_ops::whole(d_f2), {req.frames, cfg_.vae_mid, h2, w2, cfg_.vae_mid, 3, 3, 1, 1, false});
    batch.barrier();
    ops.record_groupnorm(batch, vk_ops::whole(d_f2), &n2w, &n2b, vk_ops::whole(d_f2n),
                         {req.frames, cfg_.vae_mid, h2, w2, cfg_.vae_groups, 1e-6f, true});
    batch.barrier();
    ops.record_upsample2x(batch, vk_ops::whole(d_f2n), vk_ops::whole(d_f4u), req.frames, cfg_.vae_mid, h2, w2);
    batch.barrier();
    ops.record_conv2d(batch, vk_ops::whole(d_f4u), vk_ops::whole(vae_conv_out_w_), cout_b ? &*cout_b : nullptr,
                      vk_ops::whole(d_rgb_f), {req.frames, cfg_.vae_mid, h4, w4, 3, 3, 3, 1, 1, false});
    batch.barrier();
    ops.record_latent_to_rgba(batch, vk_ops::whole(d_rgb_f), vk_ops::whole(d_rgba), req.frames, h4, w4);
    batch.submit();
  }
  out.vae_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_vae0).count();

  const std::size_t pixels = std::size_t(req.frames) * h4 * w4;
  std::vector<std::uint32_t> rgba(pixels);
  d_rgba.download(ctx, rgba.data(), brgba);
  out.rgb24.resize(pixels * 3u);
  for (std::size_t i = 0; i < pixels; ++i) {
    const std::uint32_t px = rgba[i];
    out.rgb24[i * 3u + 0u] = static_cast<std::uint8_t>(px & 0xFFu);
    out.rgb24[i * 3u + 1u] = static_cast<std::uint8_t>((px >> 8u) & 0xFFu);
    out.rgb24[i * 3u + 2u] = static_cast<std::uint8_t>((px >> 16u) & 0xFFu);
  }
  out.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
  return out;
}

}
