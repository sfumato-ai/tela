#include "models/h3/vae_vk.h"

#include "core/dtype.h"
#include "core/math.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::h3_vae_vk {

bool Config::matches(const Safetensors& st) noexcept {
  return st.has("decoder.proj_out.weight") && st.has("decoder.x_embedder.weight") &&
         st.has("decoder.transformer_blocks.0.attn.to_qkv.weight");
}

Config Config::probe(const Safetensors& st) {
  if (!matches(st)) throw std::runtime_error(st.path().string() + ": not an H3 Image VAE checkpoint");
  Config c;
  const auto& xemb = st.at("decoder.x_embedder.weight");
  const auto& pout = st.at("decoder.proj_out.weight");
  const auto& ff1 = st.at("decoder.transformer_blocks.0.ff.w1.weight");
  c.dim = static_cast<int>(xemb.shape[0]);
  c.latent_channels = static_cast<int>(xemb.shape[1]);
  c.proj_dim = static_cast<int>(pout.shape[0]);
  c.ff_dim = static_cast<int>(ff1.shape[0]) / 2;
  c.head_dim = (c.dim % 64 == 0) ? 64 : std::min(32, c.dim);
  if (const auto it = st.metadata().find("head_dim"); it != st.metadata().end()) c.head_dim = std::stoi(it->second);
  c.heads = c.dim / std::max(1, c.head_dim);
  if (st.has("decoder.register_tokens")) {
    const auto& rt = st.at("decoder.register_tokens");
    c.reg_tokens = static_cast<int>(rt.shape.size() == 3 ? rt.shape[1] : rt.shape[0]);
  }
  const int pp = c.proj_dim / 3;
  const int ps = static_cast<int>(std::lround(std::sqrt(double(pp))));
  if (ps > 0 && ps * ps == pp) c.patch_size = ps;
  while (st.has("decoder.transformer_blocks." + std::to_string(c.layers) + ".norm1.weight")) ++c.layers;
  if (c.layers <= 0) throw std::runtime_error("h3_vae_vk: no decoder.transformer_blocks found");
  return c;
}

ImageDecoder ImageDecoder::load(vk::Context& ctx, const std::filesystem::path& path) {
  Safetensors st(path);
  return load(ctx, st);
}

ImageDecoder ImageDecoder::load(vk::Context& ctx, const Safetensors& st) {
  ImageDecoder dec;
  dec.cfg_ = Config::probe(st);
  if (st.has("latents_mean")) dec.mean_ = read_as<float>(st, "latents_mean");
  else dec.mean_.assign(static_cast<std::size_t>(dec.cfg_.latent_channels), 0.0f);
  if (st.has("latents_std")) dec.std_ = read_as<float>(st, "latents_std");
  else dec.std_.assign(static_cast<std::size_t>(dec.cfg_.latent_channels), 1.0f);

  dec.post_q_w_ = vk_nn::maybe_upload_bf16(ctx, st, "post_quant_conv.weight");
  dec.post_q_b_ = vk_nn::maybe_upload_bf16(ctx, st, "post_quant_conv.bias");
  dec.x_emb_ = vk_nn::Linear::load_bf16(ctx, st, "decoder.x_embedder.weight", "decoder.x_embedder.bias");
  dec.reg_tokens_ = vk_nn::maybe_upload_bf16(ctx, st, "decoder.register_tokens");
  dec.norm_out_w_ = vk_nn::upload_bf16(ctx, st, "decoder.norm_out.weight");
  dec.norm_out_b_ = vk_nn::upload_bf16(ctx, st, "decoder.norm_out.bias");
  dec.proj_out_ = vk_nn::Linear::load_bf16(ctx, st, "decoder.proj_out.weight", "decoder.proj_out.bias");

  dec.blocks_.reserve(static_cast<std::size_t>(dec.cfg_.layers));
  for (int i = 0; i < dec.cfg_.layers; ++i) {
    const std::string p = "decoder.transformer_blocks." + std::to_string(i) + ".";
    Block b;
    b.norm1_w = vk_nn::upload_bf16(ctx, st, p + "norm1.weight");
    b.scale1 = vk_nn::upload_f32(ctx, st, p + "scale1");
    b.norm2_w = vk_nn::upload_bf16(ctx, st, p + "norm2.weight");
    b.scale2 = vk_nn::upload_f32(ctx, st, p + "scale2");
    b.qkv = vk_nn::Linear::load_bf16(ctx, st, p + "attn.to_qkv.weight", p + "attn.to_qkv.bias");
    b.out = vk_nn::Linear::load_bf16(ctx, st, p + "attn.to_out.weight", p + "attn.to_out.bias");
    b.w1 = vk_nn::Linear::load_bf16(ctx, st, p + "ff.w1.weight", p + "ff.w1.bias");
    b.w2 = vk_nn::Linear::load_bf16(ctx, st, p + "ff.w2.weight", p + "ff.w2.bias");
    dec.blocks_.push_back(std::move(b));
  }
  return dec;
}

std::vector<std::uint8_t> ImageDecoder::decode_rgb24(vk::Context& ctx, vk_ops::Kernels& ops,
                                                     const std::vector<float>& lat_chw, int lat_h, int lat_w) const {
  const int c = cfg_.latent_channels;
  if (lat_h <= 0 || lat_w <= 0 || lat_chw.size() != std::size_t(c) * lat_h * lat_w) {
    throw std::invalid_argument("h3_vae_vk: latent shape mismatch");
  }
  const int hw = lat_h * lat_w;
  const int d = cfg_.dim;
  const int total_tok = hw + cfg_.reg_tokens;

  std::vector<float> z = lat_chw;
  for (int ch = 0; ch < c; ++ch) {
    const float mu = mean_[static_cast<std::size_t>(ch)];
    const float sd = std_[static_cast<std::size_t>(ch)];
    for (int i = 0; i < hw; ++i) {
      z[std::size_t(ch) * hw + i] = z[std::size_t(ch) * hw + i] * sd + mu;
    }
  }
  vk::Buffer d_z = vk_nn::upload_f32_vec(ctx, z);
  if (post_q_w_.valid()) {
    vk::Buffer d_pq(ctx, z.size() * sizeof(float), vk::MemoryUsage::device_local);
    vk::Batch b(ctx);
    const auto pb = vk_ops::whole(post_q_b_);
    ops.record_conv2d(b, vk_ops::whole(d_z), vk_ops::whole(post_q_w_), post_q_b_.valid() ? &pb : nullptr,
                      vk_ops::whole(d_pq), {1, c, lat_h, lat_w, c, 1, 1, 1, 0, false});
    b.submit();
    d_z = std::move(d_pq);
  }
  d_z.download(ctx, z.data(), z.size() * sizeof(float));

  std::vector<float> tok_in(std::size_t(hw) * c);
  for (int i = 0; i < hw; ++i) {
    for (int ch = 0; ch < c; ++ch) tok_in[std::size_t(i) * c + ch] = z[std::size_t(ch) * hw + i];
  }
  const vk::Buffer d_tin = vk_nn::upload_bf16_vec(ctx, tok_in);

  const std::size_t al = ctx.info().min_storage_buffer_align;
  const std::size_t h_b = round_up(std::size_t(total_tok) * d * 2u, al);
  const std::size_t ff_b = round_up(std::size_t(total_tok) * 2u * cfg_.ff_dim * 2u, al);
  vk::Arena arena(ctx, h_b * 10u + ff_b + round_up(std::size_t(hw) * cfg_.proj_dim * 2u, al) + al * 16u,
                  vk::MemoryUsage::device_local);

  const vk::BufferBinding h = arena.alloc(std::size_t(total_tok) * d * 2u);
  {
    vk::Batch b(ctx);
    x_emb_.record(b, ops, vk_ops::whole(d_tin), {h.buffer, h.offset, std::size_t(hw) * d * 2u}, hw);
    if (cfg_.reg_tokens > 0 && reg_tokens_.valid()) {
      b.copy_buffer(vk_ops::whole(reg_tokens_),
                    {h.buffer, h.offset + std::size_t(hw) * d * 2u, std::size_t(cfg_.reg_tokens) * d * 2u},
                    std::size_t(cfg_.reg_tokens) * d * 2u);
    }
    b.submit();
  }

  for (const auto& blk : blocks_) {
    auto sc = arena.scope();
    const vk::BufferBinding u = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding qkv = arena.alloc(std::size_t(total_tok) * 3 * d * 2u);
    const vk::BufferBinding qb = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding kb = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding vb = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding ao = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding po = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding gu = arena.alloc(std::size_t(total_tok) * 2u * cfg_.ff_dim * 2u);
    const vk::BufferBinding mid = arena.alloc(std::size_t(total_tok) * cfg_.ff_dim * 2u);

    {
      vk::Batch b(ctx);
      const auto n1 = vk_ops::whole(blk.norm1_w);
      ops.record_rmsnorm_bf16(b, h, &n1, nullptr, nullptr, nullptr, nullptr, u, total_tok, d, cfg_.eps);
      b.barrier();
      blk.qkv.record(b, ops, u, qkv, total_tok);
      b.submit();
    }
    std::vector<BF16> qkv_h(std::size_t(total_tok) * 3 * d);
    qkv.buffer->download(ctx, qkv_h.data(), qkv_h.size() * 2, qkv.offset);
    std::vector<BF16> qh(std::size_t(total_tok) * d), kh(qh.size()), vh(qh.size());
    for (int r = 0; r < total_tok; ++r) {
      const BF16* src = qkv_h.data() + std::size_t(r) * 3 * d;
      std::copy_n(src + 0 * d, d, qh.data() + std::size_t(r) * d);
      std::copy_n(src + 1 * d, d, kh.data() + std::size_t(r) * d);
      std::copy_n(src + 2 * d, d, vh.data() + std::size_t(r) * d);
    }
    arena.buffer_mut().upload(ctx, qh.data(), qh.size() * 2, qb.offset);
    arena.buffer_mut().upload(ctx, kh.data(), kh.size() * 2, kb.offset);
    arena.buffer_mut().upload(ctx, vh.data(), vh.size() * 2, vb.offset);

    {
      vk::Batch b(ctx);
      ops.record_attn_bf16(b, qb, kb, vb, ao, {total_tok, total_tok, cfg_.heads, cfg_.heads, cfg_.head_dim, 0.0f, false});
      b.barrier();
      blk.out.record(b, ops, ao, po, total_tok);
      b.barrier();
      ops.record_gated_add_bf16(b, h, po, vk_ops::whole(blk.scale1), total_tok, d, false);
      b.barrier();
      const auto n2 = vk_ops::whole(blk.norm2_w);
      ops.record_rmsnorm_bf16(b, h, &n2, nullptr, nullptr, nullptr, nullptr, u, total_tok, d, cfg_.eps);
      b.barrier();
      blk.w1.record(b, ops, u, gu, total_tok);
      b.barrier();
      ops.record_swiglu_bf16(b, gu, mid, total_tok, cfg_.ff_dim);
      b.barrier();
      blk.w2.record(b, ops, mid, po, total_tok);
      b.barrier();
      ops.record_gated_add_bf16(b, h, po, vk_ops::whole(blk.scale2), total_tok, d, false);
      b.submit();
    }
  }

  vk::Buffer d_proj(ctx, std::size_t(hw) * cfg_.proj_dim * 2u, vk::MemoryUsage::device_local);
  {
    auto sc = arena.scope();
    const vk::BufferBinding u = arena.alloc(std::size_t(hw) * d * 2u);
    const vk::BufferBinding h_img{h.buffer, h.offset, std::size_t(hw) * d * 2u};
    const auto nw = vk_ops::whole(norm_out_w_), nb = vk_ops::whole(norm_out_b_);
    vk::Batch b(ctx);
    ops.record_layernorm_bf16(b, h_img, &nw, &nb, nullptr, nullptr, nullptr, nullptr, u, {hw, d, cfg_.eps});
    b.barrier();
    proj_out_.record(b, ops, u, vk_ops::whole(d_proj), hw);
    b.submit();
  }

  std::vector<BF16> proj_h(std::size_t(hw) * cfg_.proj_dim);
  d_proj.download(ctx, proj_h.data(), proj_h.size() * 2);
  const int ps = cfg_.patch_size;
  const int out_h = lat_h * ps, out_w = lat_w * ps;
  std::vector<std::uint8_t> rgb(std::size_t(out_h) * out_w * 3u);
  for (int py = 0; py < lat_h; ++py) {
    for (int px = 0; px < lat_w; ++px) {
      const BF16* row = proj_h.data() + std::size_t(py * lat_w + px) * cfg_.proj_dim;
      for (int c_i = 0; c_i < 3; ++c_i) {
        for (int dy = 0; dy < ps; ++dy) {
          for (int dx = 0; dx < ps; ++dx) {
            const float v = host_dtype::bf16_to_float(row[(c_i * ps + dy) * ps + dx]);
            const int u8 = static_cast<int>(std::round(std::clamp(v * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
            rgb[(std::size_t(py * ps + dy) * out_w + (px * ps + dx)) * 3u + c_i] = static_cast<std::uint8_t>(u8);
          }
        }
      }
    }
  }
  return rgb;
}

namespace {

constexpr int k_tile_size = 256;
constexpr int k_tile_overlap = 32;
constexpr int k_frame_pre_padding = 3;
constexpr int k_tokens_chunk_size = 5;
constexpr int k_token_overlap = 2;
constexpr int k_frame_overlap = 5;
constexpr float k_imagenet_mean[3] = {0.485f, 0.456f, 0.406f};
constexpr float k_imagenet_std[3] = {0.229f, 0.224f, 0.225f};

bool has_convrot_meta(const Safetensors& st, const std::string& stem) noexcept {
  const std::string cq = stem + ".comfy_quant";
  if (!st.has(cq)) return false;
  const TensorView& tv = st.at(cq);
  if (!tv.data || tv.bytes == 0) return false;
  const std::string_view sv(reinterpret_cast<const char*>(tv.data), tv.bytes);
  return sv.find("\"convrot\"") != std::string_view::npos && sv.find("true") != std::string_view::npos;
}

vk_nn::Linear load_video_linear(vk::Context& ctx, const Safetensors& st, const std::string& stem, bool& out_convrot) {
  out_convrot = has_convrot_meta(st, stem);
  const std::string wk = stem + ".weight";
  const std::string bk = stem + ".bias";
  if (st.at(wk).dtype == Dtype::i8) {
    return vk_nn::Linear::load_int8(ctx, st, wk, stem + ".weight_scale", bk);
  }
  return vk_nn::Linear::load_bf16(ctx, st, wk, bk);
}

struct TileSplit {
  std::vector<int> start, length, overlap;
};

TileSplit split_tiles_1d(int input_len, int tile_ov_min, int tile_px, int ratio) {
  if (tile_px >= input_len) return {{0}, {input_len}, {}};
  int n = (input_len + tile_px - 1) / tile_px;
  std::vector<int> overlaps;
  int rem = 0;
  for (;;) {
    overlaps.assign(std::size_t(n - 1), tile_ov_min);
    rem = tile_px * n - (n - 1) * tile_ov_min - input_len;
    if (rem < 0) ++n;
    else break;
  }
  const int units = rem / ratio;
  for (int i = 0; i < units; ++i) overlaps[std::size_t(i % (n - 1))] += ratio;
  std::vector<int> starts(std::size_t(n), 0);
  for (int i = 0; i < n - 1; ++i) starts[std::size_t(i + 1)] = starts[std::size_t(i)] + tile_px - overlaps[std::size_t(i)];
  return {std::move(starts), std::vector<int>(std::size_t(n), tile_px), std::move(overlaps)};
}

std::pair<int, int> decode_temporal_chunks(int z_len, int token_drop) {
  int pseudo = z_len + token_drop;
  int pad = (k_tokens_chunk_size - (pseudo % k_tokens_chunk_size)) % k_tokens_chunk_size;
  pseudo += pad;
  int num_chunks = pseudo / k_tokens_chunk_size - 1;
  if (num_chunks < 1) {
    pad += k_tokens_chunk_size;
    ++num_chunks;
  }
  return {pad, num_chunks};
}

int decode_temporal_pad_frames(int z_len_padded, int pad_tokens, int clip_length, int ratio_t) {
  if (pad_tokens <= 0) return 0;
  const int intra_tail = clip_length % ratio_t;
  const int z_before = z_len_padded - pad_tokens;
  int total = 0;
  for (int k = 0; k < pad_tokens; ++k) {
    total += ((z_before + k) % k_tokens_chunk_size == 0) ? intra_tail : ratio_t;
  }
  return total;
}

struct ChunkFrames {
  int t0_lat = 0, t1_lat = 0, part0 = 0, part1 = 0;
};

ChunkFrames make_chunk_frames(int ch, int z_t, int ratio_t) {
  const int chunk_dec = k_tokens_chunk_size * ratio_t;
  const int t0 = ch * k_tokens_chunk_size;
  const int t1 = std::min(t0 + k_tokens_chunk_size + k_token_overlap, z_t);
  const int cf = std::max(0, t1 - t0) * ratio_t;
  auto part = [&](int j) {
    const int f0 = j * chunk_dec;
    const int f1 = std::min(f0 + chunk_dec, cf);
    return std::max(0, f1 - f0 - k_frame_pre_padding);
  };
  return {t0, t1, part(0), part(1)};
}

std::vector<float> build_video_rope_cs(int t, int h, int w, int suffix_tokens, int rope_pairs, float theta) {
  const int num_patches = t * h * w;
  const int total_rows = num_patches + suffix_tokens;
  const int per_axis = std::max(1, rope_pairs / 3);
  std::vector<float> cs(std::size_t(total_rows) * std::size_t(rope_pairs) * 2u, 0.0f);
  for (int row = 0; row < total_rows; ++row) {
    float* dst = cs.data() + std::size_t(row) * std::size_t(rope_pairs) * 2u;
    if (row >= num_patches) {
      for (int j = 0; j < rope_pairs; ++j) {
        dst[j * 2] = 1.0f;
        dst[j * 2 + 1] = 0.0f;
      }
      continue;
    }
    const float coords[3] = {
        2.0f * ((float(row / (h * w)) + 0.5f) / float(t)) - 1.0f,
        2.0f * ((float((row / w) % h) + 0.5f) / float(h)) - 1.0f,
        2.0f * ((float(row % w) + 0.5f) / float(w)) - 1.0f,
    };
    constexpr double k_two_pi = 2.0 * std::numbers::pi;
    for (int k = 0; k < per_axis; ++k) {
      const double inv_f = std::pow(double(theta), -double(k) / double(per_axis));
      for (int a = 0; a < 3; ++a) {
        const int p = a * per_axis + k;
        if (p < rope_pairs) {
          const double ang = k_two_pi * double(coords[a]) * inv_f;
          dst[p * 2] = static_cast<float>(std::cos(ang));
          dst[p * 2 + 1] = static_cast<float>(std::sin(ang));
        }
      }
    }
  }
  return cs;
}

}

bool VideoConfig::matches(const Safetensors& st) noexcept {
  if (!st.has("decoder.proj_out.weight") || !st.has("decoder.x_embedder.weight") ||
      !st.has("decoder.transformer_blocks.0.attn.to_qkv.weight")) {
    return false;
  }
  if (st.metadata().contains("minimax_h3_video_vae")) return true;
  if (st.at("decoder.transformer_blocks.0.attn.to_qkv.weight").dtype == Dtype::i8) return true;
  return st.at("decoder.proj_out.weight").shape[0] == 3 * 4 * 16 * 16;
}

VideoConfig VideoConfig::probe(const Safetensors& st) {
  if (!matches(st)) throw std::runtime_error(st.path().string() + ": not an H3 3D Video VAE checkpoint");
  VideoConfig c;
  const auto& xemb = st.at("decoder.x_embedder.weight");
  const auto& pout = st.at("decoder.proj_out.weight");
  const auto& ff1 = st.at("decoder.transformer_blocks.0.ff.w1.weight");
  c.dim = static_cast<int>(xemb.shape[0]);
  c.latent_channels = static_cast<int>(xemb.shape[1]);
  c.proj_dim = static_cast<int>(pout.shape[0]);
  c.ff_dim = static_cast<int>(ff1.shape[0]) / 2;
  c.is_int8 = (st.at("decoder.transformer_blocks.0.attn.to_qkv.weight").dtype == Dtype::i8);
  c.convrot = has_convrot_meta(st, "decoder.transformer_blocks.0.attn.to_qkv");
  if (st.has("decoder.register_tokens")) {
    const auto& rt = st.at("decoder.register_tokens");
    c.reg_tokens = static_cast<int>(rt.shape.size() == 3 ? rt.shape[1] : rt.shape[0]);
  }
  c.mask_tokens = st.has("decoder.mask_token") ? 1 : 0;

  c.layers = 0;
  while (st.has("decoder.transformer_blocks." + std::to_string(c.layers) + ".norm1.weight")) ++c.layers;
  if (c.layers <= 0) throw std::runtime_error("h3_vae_vk: no decoder.transformer_blocks found");

  float rope_ratio = 0.75f;
  if (const auto it = st.metadata().find("minimax_h3_video_vae"); it != st.metadata().end() && !it->second.empty()) {
    try {
      const auto j = nlohmann::json::parse(it->second);
      if (j.contains("vae_clip_length")) c.clip_length = j["vae_clip_length"].get<int>();
      if (j.contains("vae_token_drop")) c.token_drop = j["vae_token_drop"].get<int>();
      if (j.contains("source_config") && j["source_config"].is_object()) {
        const auto& sc = j["source_config"];
        if (sc.contains("vae_ratio")) c.patch_size = sc["vae_ratio"].get<int>();
        if (sc.contains("vae_ratio_t")) c.ratio_t = sc["vae_ratio_t"].get<int>();
        if (sc.contains("vit_decoder_kwargs") && sc["vit_decoder_kwargs"].is_object()) {
          const auto& vk = sc["vit_decoder_kwargs"];
          if (vk.contains("dim_head")) c.head_dim = vk["dim_head"].get<int>();
          if (vk.contains("heads")) c.heads = vk["heads"].get<int>();
          if (vk.contains("rope_theta")) c.rope_theta = vk["rope_theta"].get<float>();
          if (vk.contains("rope_dim_ratio")) rope_ratio = vk["rope_dim_ratio"].get<float>();
        }
      }
    } catch (const std::exception&) {
    }
  }
  if (const auto it = st.metadata().find("ratio_t"); it != st.metadata().end()) c.ratio_t = std::stoi(it->second);
  if (const auto it = st.metadata().find("patch_size"); it != st.metadata().end()) c.patch_size = std::stoi(it->second);
  if (const auto it = st.metadata().find("head_dim"); it != st.metadata().end()) c.head_dim = std::stoi(it->second);
  if (c.head_dim <= 0 || (c.dim % c.head_dim) != 0) c.head_dim = (c.dim % 64 == 0) ? 64 : std::min(32, c.dim);
  c.heads = c.dim / std::max(1, c.head_dim);
  c.rope_pairs = std::max(3, (static_cast<int>(std::lround(c.head_dim * rope_ratio / 2.0f)) / 3) * 3);
  return c;
}

int VideoDecoder::output_frames(int latent_t, int clip_length, int token_drop, int ratio_t) {
  if (latent_t <= 0) throw std::invalid_argument("h3_vae_vk: latent_t must be positive");
  if (latent_t == 1) return 1;
  const auto [pad, num_chunks] = decode_temporal_chunks(latent_t, token_drop);
  const int z_len = latent_t + pad;
  int total = 0, final_overlap = 0;
  for (int ch = 0; ch < num_chunks; ++ch) {
    const ChunkFrames cf = make_chunk_frames(ch, z_len, ratio_t);
    total += cf.part0;
    final_overlap = cf.part1;
  }
  return total + final_overlap - decode_temporal_pad_frames(z_len, pad, clip_length, ratio_t);
}

VideoDecoder VideoDecoder::load(vk::Context& ctx, const std::filesystem::path& path) {
  Safetensors st(path);
  return load(ctx, st);
}

VideoDecoder VideoDecoder::load(vk::Context& ctx, const Safetensors& st) {
  VideoDecoder dec;
  dec.cfg_ = VideoConfig::probe(st);
  if (st.has("latents_mean")) dec.mean_ = read_as<float>(st, "latents_mean");
  else dec.mean_.assign(static_cast<std::size_t>(dec.cfg_.latent_channels), 0.0f);
  if (st.has("latents_std")) dec.std_ = read_as<float>(st, "latents_std");
  else dec.std_.assign(static_cast<std::size_t>(dec.cfg_.latent_channels), 1.0f);
  if (st.has("post_quant_conv.weight")) dec.post_q_w_ = read_as<float>(st, "post_quant_conv.weight");
  if (st.has("post_quant_conv.bias")) dec.post_q_b_ = read_as<float>(st, "post_quant_conv.bias");

  dec.x_emb_ = vk_nn::Linear::load_bf16(ctx, st, "decoder.x_embedder.weight", "decoder.x_embedder.bias");
  dec.reg_tokens_ = vk_nn::maybe_upload_bf16(ctx, st, "decoder.register_tokens");
  dec.ones_head_ = vk_nn::upload_bf16_vec(ctx, std::vector<float>(static_cast<std::size_t>(dec.cfg_.head_dim), 1.0f));
  dec.norm_out_w_ = vk_nn::upload_bf16(ctx, st, "decoder.norm_out.weight");
  dec.norm_out_b_ = vk_nn::upload_bf16(ctx, st, "decoder.norm_out.bias");
  dec.proj_out_ = vk_nn::Linear::load_bf16(ctx, st, "decoder.proj_out.weight", "decoder.proj_out.bias");

  dec.blocks_.reserve(static_cast<std::size_t>(dec.cfg_.layers));
  for (int i = 0; i < dec.cfg_.layers; ++i) {
    const std::string p = "decoder.transformer_blocks." + std::to_string(i) + ".";
    VideoBlock b;
    b.norm1_w = vk_nn::upload_bf16(ctx, st, p + "norm1.weight");
    b.scale1 = vk_nn::upload_f32(ctx, st, p + "scale1");
    b.norm2_w = vk_nn::upload_bf16(ctx, st, p + "norm2.weight");
    b.scale2 = vk_nn::upload_f32(ctx, st, p + "scale2");
    b.qkv = load_video_linear(ctx, st, p + "attn.to_qkv", b.qkv_convrot);
    b.out = load_video_linear(ctx, st, p + "attn.to_out", b.out_convrot);
    b.w1 = load_video_linear(ctx, st, p + "ff.w1", b.w1_convrot);
    b.w2 = load_video_linear(ctx, st, p + "ff.w2", b.w2_convrot);
    dec.blocks_.push_back(std::move(b));
  }
  return dec;
}

std::vector<float> VideoDecoder::decode_tile_chunk(vk::Context& ctx, vk_ops::Kernels& ops,
                                                   const std::vector<float>& tile_z_cthw, int ct, int th_lat,
                                                   int tw_lat) const {
  const int c = cfg_.latent_channels;
  const int num_patches = ct * th_lat * tw_lat;
  const int suffix = cfg_.reg_tokens + cfg_.mask_tokens;
  const int total_tok = num_patches + suffix;
  const int d = cfg_.dim;

  std::vector<float> tok_in(std::size_t(num_patches) * c, 0.0f);
  const bool has_pq = (post_q_w_.size() == std::size_t(c) * c);
  for (int idx = 0; idx < num_patches; ++idx) {
    if (has_pq) {
      for (int oc = 0; oc < c; ++oc) {
        float acc = (oc < int(post_q_b_.size())) ? post_q_b_[std::size_t(oc)] : 0.0f;
        for (int ic = 0; ic < c; ++ic) {
          acc += tile_z_cthw[std::size_t(ic) * num_patches + idx] * post_q_w_[std::size_t(oc) * c + ic];
        }
        tok_in[std::size_t(idx) * c + oc] = acc;
      }
    } else {
      for (int ic = 0; ic < c; ++ic) {
        tok_in[std::size_t(idx) * c + ic] = tile_z_cthw[std::size_t(ic) * num_patches + idx];
      }
    }
  }
  const vk::Buffer d_tin = vk_nn::upload_bf16_vec(ctx, tok_in);
  const vk::Buffer d_rope = vk_nn::upload_f32_vec(
      ctx, build_video_rope_cs(ct, th_lat, tw_lat, suffix, cfg_.rope_pairs, cfg_.rope_theta));

  const std::size_t al = ctx.info().min_storage_buffer_align;
  const std::size_t h_b = round_up(std::size_t(total_tok) * d * 2u, al);
  const std::size_t ff_b = round_up(std::size_t(total_tok) * 2u * cfg_.ff_dim * 2u, al);
  vk::Arena arena(ctx, h_b * 11u + ff_b * 2u + round_up(std::size_t(num_patches) * cfg_.proj_dim * 2u, al) + al * 20u,
                  vk::MemoryUsage::device_local);

  const vk::BufferBinding h = arena.alloc(std::size_t(total_tok) * d * 2u);
  {
    vk::Batch b(ctx);
    x_emb_.record(b, ops, vk_ops::whole(d_tin), {h.buffer, h.offset, std::size_t(num_patches) * d * 2u}, num_patches);
    if (cfg_.reg_tokens > 0 && reg_tokens_.valid()) {
      b.copy_buffer(vk_ops::whole(reg_tokens_),
                    {h.buffer, h.offset + std::size_t(num_patches) * d * 2u,
                     std::size_t(cfg_.reg_tokens) * d * 2u},
                    std::size_t(cfg_.reg_tokens) * d * 2u);
    }
    b.submit();
  }
  if (cfg_.mask_tokens > 0) {
    const std::vector<BF16> zeros(std::size_t(cfg_.mask_tokens) * d, BF16(0));
    arena.buffer_mut().upload(ctx, zeros.data(), zeros.size() * 2u,
                              h.offset + std::size_t(num_patches + cfg_.reg_tokens) * d * 2u);
  }

  for (const VideoBlock& blk : blocks_) {
    auto sc = arena.scope();
    const vk::BufferBinding u = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding rbuf = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding qkv = arena.alloc(std::size_t(total_tok) * 3 * d * 2u);
    const vk::BufferBinding qb = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding kb = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding vb = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding ao = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding po = arena.alloc(std::size_t(total_tok) * d * 2u);
    const vk::BufferBinding gu = arena.alloc(std::size_t(total_tok) * 2u * cfg_.ff_dim * 2u);
    const vk::BufferBinding mid = arena.alloc(std::size_t(total_tok) * cfg_.ff_dim * 2u);
    const vk::BufferBinding mid_r = arena.alloc(std::size_t(total_tok) * cfg_.ff_dim * 2u);

    {
      vk::Batch b(ctx);
      const auto n1 = vk_ops::whole(blk.norm1_w);
      ops.record_rmsnorm_bf16(b, h, &n1, nullptr, nullptr, nullptr, nullptr, u, total_tok, d, cfg_.eps);
      b.barrier();
      vk::BufferBinding qkv_in = u;
      if (blk.qkv_convrot && (d % 256) == 0) {
        ops.record_convrot256_bf16(b, u, rbuf, total_tok, d);
        b.barrier();
        qkv_in = rbuf;
      }
      blk.qkv.record(b, ops, qkv_in, qkv, total_tok);
      b.submit();
    }

    std::vector<BF16> qkv_h(std::size_t(total_tok) * 3 * d);
    qkv.buffer->download(ctx, qkv_h.data(), qkv_h.size() * 2u, qkv.offset);
    std::vector<BF16> qh(std::size_t(total_tok) * d), kh(qh.size()), vh(qh.size());
    const int hd = cfg_.head_dim;
    for (int r = 0; r < total_tok; ++r) {
      const BF16* src = qkv_h.data() + std::size_t(r) * 3 * d;
      BF16* qd = qh.data() + std::size_t(r) * d;
      BF16* kd = kh.data() + std::size_t(r) * d;
      BF16* vd = vh.data() + std::size_t(r) * d;
      for (int hi = 0; hi < cfg_.heads; ++hi) {
        const BF16* hb = src + std::size_t(hi) * (3 * hd);
        std::copy_n(hb + 0 * hd, hd, qd + std::size_t(hi) * hd);
        std::copy_n(hb + 1 * hd, hd, kd + std::size_t(hi) * hd);
        std::copy_n(hb + 2 * hd, hd, vd + std::size_t(hi) * hd);
      }
    }
    arena.buffer_mut().upload(ctx, qh.data(), qh.size() * 2u, qb.offset);
    arena.buffer_mut().upload(ctx, kh.data(), kh.size() * 2u, kb.offset);
    arena.buffer_mut().upload(ctx, vh.data(), vh.size() * 2u, vb.offset);

    {
      vk::Batch b(ctx);
      ops.record_rmsnorm_heads_bf16(b, qb, vk_ops::whole(ones_head_), total_tok * cfg_.heads, cfg_.head_dim, cfg_.eps);
      ops.record_rmsnorm_heads_bf16(b, kb, vk_ops::whole(ones_head_), total_tok * cfg_.heads, cfg_.head_dim, cfg_.eps);
      b.barrier();
      ops.record_rope_3d_bf16(b, qb, vk_ops::whole(d_rope),
                              {total_tok, cfg_.heads, cfg_.head_dim, cfg_.rope_pairs, 0, true});
      ops.record_rope_3d_bf16(b, kb, vk_ops::whole(d_rope),
                              {total_tok, cfg_.heads, cfg_.head_dim, cfg_.rope_pairs, 0, true});
      b.barrier();
      ops.record_attn_bf16(b, qb, kb, vb, ao, {total_tok, total_tok, cfg_.heads, cfg_.heads, cfg_.head_dim, 0.0f, false});
      b.barrier();
      vk::BufferBinding out_in = ao;
      if (blk.out_convrot && (d % 256) == 0) {
        ops.record_convrot256_bf16(b, ao, rbuf, total_tok, d);
        b.barrier();
        out_in = rbuf;
      }
      blk.out.record(b, ops, out_in, po, total_tok);
      b.barrier();
      ops.record_gated_add_bf16(b, h, po, vk_ops::whole(blk.scale1), total_tok, d, false);
      b.barrier();

      const auto n2 = vk_ops::whole(blk.norm2_w);
      ops.record_rmsnorm_bf16(b, h, &n2, nullptr, nullptr, nullptr, nullptr, u, total_tok, d, cfg_.eps);
      b.barrier();
      vk::BufferBinding w1_in = u;
      if (blk.w1_convrot && (d % 256) == 0) {
        ops.record_convrot256_bf16(b, u, rbuf, total_tok, d);
        b.barrier();
        w1_in = rbuf;
      }
      blk.w1.record(b, ops, w1_in, gu, total_tok);
      b.barrier();
      ops.record_swiglu_bf16(b, gu, mid, total_tok, cfg_.ff_dim);
      b.barrier();
      vk::BufferBinding w2_in = mid;
      if (blk.w2_convrot && (cfg_.ff_dim % 256) == 0) {
        ops.record_convrot256_bf16(b, mid, mid_r, total_tok, cfg_.ff_dim);
        b.barrier();
        w2_in = mid_r;
      }
      blk.w2.record(b, ops, w2_in, po, total_tok);
      b.barrier();
      ops.record_gated_add_bf16(b, h, po, vk_ops::whole(blk.scale2), total_tok, d, false);
      b.submit();
    }
  }

  vk::Buffer d_proj(ctx, std::size_t(num_patches) * cfg_.proj_dim * 2u, vk::MemoryUsage::device_local);
  {
    auto sc = arena.scope();
    const vk::BufferBinding u = arena.alloc(std::size_t(num_patches) * d * 2u);
    const vk::BufferBinding h_img{h.buffer, h.offset, std::size_t(num_patches) * d * 2u};
    const auto nw = vk_ops::whole(norm_out_w_), nb = vk_ops::whole(norm_out_b_);
    vk::Batch b(ctx);
    ops.record_layernorm_bf16(b, h_img, &nw, &nb, nullptr, nullptr, nullptr, nullptr, u, {num_patches, d, cfg_.eps});
    b.barrier();
    proj_out_.record(b, ops, u, vk_ops::whole(d_proj), num_patches);
    b.submit();
  }

  std::vector<BF16> proj_h(std::size_t(num_patches) * cfg_.proj_dim);
  d_proj.download(ctx, proj_h.data(), proj_h.size() * 2u);

  const int F = ct * cfg_.ratio_t;
  const int Hp = th_lat * cfg_.patch_size;
  const int Wp = tw_lat * cfg_.patch_size;
  std::vector<float> px(std::size_t(F) * 3u * Hp * Wp, 0.0f);
  for (int f = 0; f < F; ++f) {
    const int tf = f / cfg_.ratio_t, ft = f % cfg_.ratio_t;
    for (int y = 0; y < Hp; ++y) {
      const int py = y / cfg_.patch_size, fy = y % cfg_.patch_size;
      for (int x = 0; x < Wp; ++x) {
        const int px_i = x / cfg_.patch_size, fx = x % cfg_.patch_size;
        const int tok = (tf * th_lat + py) * tw_lat + px_i;
        const BF16* row = proj_h.data() + std::size_t(tok) * cfg_.proj_dim;
        for (int ci = 0; ci < 3; ++ci) {
          const int col = ((ci * cfg_.ratio_t + ft) * cfg_.patch_size + fy) * cfg_.patch_size + fx;
          px[(std::size_t(f) * 3u + ci) * Hp * Wp + std::size_t(y) * Wp + x] = host_dtype::bf16_to_float(row[col]);
        }
      }
    }
  }
  return px;
}

std::vector<std::uint8_t> VideoDecoder::decode_rgb24(vk::Context& ctx, vk_ops::Kernels& ops,
                                                     const std::vector<float>& lat_cthw, int lat_t, int lat_h,
                                                     int lat_w) const {
  const int c = cfg_.latent_channels;
  if (lat_t <= 0 || lat_h <= 0 || lat_w <= 0 || lat_cthw.size() != std::size_t(c) * lat_t * lat_h * lat_w) {
    throw std::invalid_argument("h3_vae_vk: VideoDecoder latent shape mismatch");
  }
  const int H = lat_h * cfg_.patch_size;
  const int W = lat_w * cfg_.patch_size;
  const int out_f = output_frames(lat_t, cfg_.clip_length, cfg_.token_drop, cfg_.ratio_t);
  const std::size_t frame_elems = std::size_t(3) * H * W;

  const auto ty = split_tiles_1d(H, k_tile_overlap, k_tile_size, cfg_.patch_size);
  const auto tx = split_tiles_1d(W, k_tile_overlap, k_tile_size, cfg_.patch_size);
  const int ny = static_cast<int>(ty.start.size());
  const int nx = static_cast<int>(tx.start.size());

  const bool still = (lat_t == 1);
  const auto [pad, num_chunks] = still ? std::pair<int, int>{0, 1} : decode_temporal_chunks(lat_t, cfg_.token_drop);
  const int z_t = still ? k_tokens_chunk_size : (lat_t + pad);

  std::vector<float> all_frames;
  all_frames.reserve(std::size_t(out_f) * frame_elems);
  std::vector<float> prev_ov;
  int prev_ov_f = 0;

  for (int ch = 0; ch < num_chunks; ++ch) {
    int t0_lat = 0, ct = z_t, part0_len = 1, part1_len = 0;
    std::vector<int> kept;
    if (still) {
      kept.push_back(k_frame_pre_padding);
    } else {
      const ChunkFrames cf = make_chunk_frames(ch, z_t, cfg_.ratio_t);
      t0_lat = cf.t0_lat;
      ct = cf.t1_lat - cf.t0_lat;
      part0_len = cf.part0;
      part1_len = cf.part1;
      const int chunk_dec = k_tokens_chunk_size * cfg_.ratio_t;
      for (int k = 0; k < cf.part0; ++k) kept.push_back(k_frame_pre_padding + k);
      for (int k = 0; k < cf.part1; ++k) kept.push_back(chunk_dec + k_frame_pre_padding + k);
    }
    const int kept_n = static_cast<int>(kept.size());
    std::vector<float> canvas(std::size_t(kept_n) * frame_elems, 0.0f);
    std::vector<float> wsum(std::size_t(H) * W, 0.0f);

    for (int ti = 0; ti < ny; ++ti) {
      for (int tj = 0; tj < nx; ++tj) {
        const int y0 = ty.start[std::size_t(ti)] / cfg_.patch_size;
        const int x0 = tx.start[std::size_t(tj)] / cfg_.patch_size;
        const int th_lat = ty.length[std::size_t(ti)] / cfg_.patch_size;
        const int tw_lat = tx.length[std::size_t(tj)] / cfg_.patch_size;
        const int th = ty.length[std::size_t(ti)];
        const int tw = tx.length[std::size_t(tj)];
        const int oy_prev = ti > 0 ? ty.overlap[std::size_t(ti - 1)] : 0;
        const int oy_next = ti < ny - 1 ? ty.overlap[std::size_t(ti)] : 0;
        const int ox_prev = tj > 0 ? tx.overlap[std::size_t(tj - 1)] : 0;
        const int ox_next = tj < nx - 1 ? tx.overlap[std::size_t(tj)] : 0;

        std::vector<float> tz(std::size_t(c) * ct * th_lat * tw_lat);
        for (int ci = 0; ci < c; ++ci) {
          const float mu = mean_[std::size_t(ci)];
          const float sd = std_[std::size_t(ci)];
          for (int dt = 0; dt < ct; ++dt) {
            const int src_t = std::min(t0_lat + dt, lat_t - 1);
            for (int dy = 0; dy < th_lat; ++dy) {
              for (int dx = 0; dx < tw_lat; ++dx) {
                const float v = lat_cthw[((std::size_t(ci) * lat_t + src_t) * lat_h + (y0 + dy)) * lat_w + (x0 + dx)];
                tz[((std::size_t(ci) * ct + dt) * th_lat + dy) * tw_lat + dx] = v * sd + mu;
              }
            }
          }
        }
        const auto tpx = decode_tile_chunk(ctx, ops, tz, ct, th_lat, tw_lat);
        const int py0 = ty.start[std::size_t(ti)];
        const int px0 = tx.start[std::size_t(tj)];
        for (int dy = 0; dy < th; ++dy) {
          float wy = 1.0f;
          if (oy_prev > 0 && dy < oy_prev) wy *= float(dy) / float(oy_prev);
          if (oy_next > 0 && dy >= th - oy_next) wy *= float(th - dy) / float(oy_next);
          for (int dx = 0; dx < tw; ++dx) {
            float wx = 1.0f;
            if (ox_prev > 0 && dx < ox_prev) wx *= float(dx) / float(ox_prev);
            if (ox_next > 0 && dx >= tw - ox_next) wx *= float(tw - dx) / float(ox_next);
            const float wt = wy * wx;
            const std::size_t dst_hw = std::size_t(py0 + dy) * W + (px0 + dx);
            for (int ki = 0; ki < kept_n; ++ki) {
              const int f_src = kept[std::size_t(ki)];
              for (int ci = 0; ci < 3; ++ci) {
                canvas[std::size_t(ki) * frame_elems + std::size_t(ci) * H * W + dst_hw] +=
                    tpx[(std::size_t(f_src) * 3u + ci) * th * tw + std::size_t(dy) * tw + dx] * wt;
              }
            }
            wsum[dst_hw] += wt;
          }
        }
      }
    }
    for (int ki = 0; ki < kept_n; ++ki) {
      for (int ci = 0; ci < 3; ++ci) {
        float* plane = canvas.data() + std::size_t(ki) * frame_elems + std::size_t(ci) * H * W;
        for (std::size_t i = 0; i < wsum.size(); ++i) {
          if (wsum[i] > 0.0f) plane[i] /= wsum[i];
        }
      }
    }

    if (still) {
      all_frames.insert(all_frames.end(), canvas.begin(), canvas.begin() + static_cast<std::ptrdiff_t>(frame_elems));
      break;
    }
    if (part0_len > 0) {
      if (prev_ov_f > 0) {
        const int ext = std::min({prev_ov_f, part0_len, k_frame_overlap});
        for (int e = 0; e < ext; ++e) {
          const float wb = float(e) / float(ext);
          const float wa = 1.0f - wb;
          float* dst = canvas.data() + std::size_t(e) * frame_elems;
          const float* src = prev_ov.data() + std::size_t(e) * frame_elems;
          for (std::size_t i = 0; i < frame_elems; ++i) dst[i] = src[i] * wa + dst[i] * wb;
        }
        prev_ov_f = 0;
      }
      const int emit = std::min(part0_len, std::max(0, out_f - static_cast<int>(all_frames.size() / frame_elems)));
      all_frames.insert(all_frames.end(), canvas.begin(),
                        canvas.begin() + static_cast<std::ptrdiff_t>(std::size_t(emit) * frame_elems));
    }
    if (part1_len > 0) {
      prev_ov.assign(canvas.begin() + static_cast<std::ptrdiff_t>(std::size_t(part0_len) * frame_elems),
                     canvas.begin() +
                         static_cast<std::ptrdiff_t>(std::size_t(part0_len + part1_len) * frame_elems));
      prev_ov_f = part1_len;
    }
    if (ch == num_chunks - 1 && prev_ov_f > 0) {
      const int emit = std::min(prev_ov_f, std::max(0, out_f - static_cast<int>(all_frames.size() / frame_elems)));
      all_frames.insert(all_frames.end(), prev_ov.begin(),
                        prev_ov.begin() + static_cast<std::ptrdiff_t>(std::size_t(emit) * frame_elems));
      prev_ov_f = 0;
    }
  }

  const int final_f = static_cast<int>(all_frames.size() / frame_elems);
  std::vector<std::uint8_t> rgb(std::size_t(final_f) * std::size_t(H) * W * 3u);
  const std::size_t hw = std::size_t(H) * W;
  for (int f = 0; f < final_f; ++f) {
    const float* fp = all_frames.data() + std::size_t(f) * frame_elems;
    std::uint8_t* dst = rgb.data() + std::size_t(f) * hw * 3u;
    for (std::size_t i = 0; i < hw; ++i) {
      for (int ci = 0; ci < 3; ++ci) {
        const float v = std::clamp(fp[std::size_t(ci) * hw + i] * k_imagenet_std[ci] + k_imagenet_mean[ci], 0.0f, 1.0f);
        dst[i * 3u + ci] = static_cast<std::uint8_t>(std::lrint(v * 255.0f));
      }
    }
  }
  return rgb;
}

namespace {

int enc_pick_groups(int channels, int max_groups) noexcept {
  int g = std::min(max_groups, channels);
  while (g > 1 && (channels % g) != 0) --g;
  return std::max(1, g);
}

EncConv load_enc_conv(vk::Context& ctx, const Safetensors& st, const std::string& prefix) {
  const std::string wk = prefix + ".weight";
  const TensorView& tv = st.at(wk);
  if (tv.shape.size() != 5) throw std::runtime_error(wk + ": expected 5D Conv3D weight");
  EncConv c;
  c.out_c = static_cast<int>(tv.shape[0]);
  c.in_c = static_cast<int>(tv.shape[1]);
  c.kt = static_cast<int>(tv.shape[2]);
  c.kh = static_cast<int>(tv.shape[3]);
  c.kw = static_cast<int>(tv.shape[4]);
  c.weight = vk_nn::upload_bf16(ctx, st, wk);
  c.bias = vk_nn::maybe_upload_bf16(ctx, st, prefix + ".bias");
  return c;
}

EncNorm load_enc_norm(vk::Context& ctx, const Safetensors& st, const std::string& prefix, int max_groups) {
  const std::string wk = prefix + ".weight";
  const TensorView& tv = st.at(wk);
  EncNorm n;
  n.channels = static_cast<int>(tv.shape[0]);
  n.groups = enc_pick_groups(n.channels, max_groups);
  n.weight = vk_nn::upload_bf16(ctx, st, wk);
  n.bias = vk_nn::upload_bf16(ctx, st, prefix + ".bias");
  return n;
}

}

bool VideoEncoderConfig::matches(const Safetensors& st) noexcept {
  return st.has("encoder.conv_in.weight") && st.has("encoder.conv_out.weight") && st.has("quant_conv.weight");
}

int VideoEncoder::latent_frames(int frames, int clip_length, int token_drop) {
  if (frames <= 0) throw std::invalid_argument("h3_vae_vk::VideoEncoder: frames must be positive");
  if (frames == 1) return 1;
  return std::max(1, div_up(frames, clip_length) * 5 - token_drop);
}

VideoEncoder VideoEncoder::load(vk::Context& ctx, const std::filesystem::path& path) {
  Safetensors st(path);
  return load(ctx, st);
}

VideoEncoder VideoEncoder::load(vk::Context& ctx, const Safetensors& st) {
  if (!VideoEncoderConfig::matches(st)) {
    throw std::runtime_error(st.path().string() + ": not an H3 Video VAE encoder checkpoint");
  }
  VideoEncoder enc;
  enc.conv_in_ = load_enc_conv(ctx, st, "encoder.conv_in");
  enc.conv_out_ = load_enc_conv(ctx, st, "encoder.conv_out");
  enc.quant_conv_ = load_enc_conv(ctx, st, "quant_conv");
  enc.norm_out_ = load_enc_norm(ctx, st, "encoder.norm_out", enc.cfg_.groups);
  enc.cfg_.latent_channels = enc.quant_conv_.out_c / 2;

  if (st.has("latents_mean")) {
    enc.mean_ = read_as<float>(st, "latents_mean");
    enc.cfg_.latent_channels = static_cast<int>(enc.mean_.size());
  } else {
    enc.mean_.assign(static_cast<std::size_t>(enc.cfg_.latent_channels), 0.0f);
  }
  if (st.has("latents_std")) {
    enc.std_ = read_as<float>(st, "latents_std");
  } else {
    enc.std_.assign(static_cast<std::size_t>(enc.cfg_.latent_channels), 1.0f);
  }

  static constexpr int k_def_space_down[6] = {2, 2, 2, 2, 1, 1};
  static constexpr int k_def_time_down[6] = {1, 2, 2, 1, 1, 1};
  int spatial_prod = 1;
  for (int lvl = 0;; ++lvl) {
    const std::string lp = "encoder.down." + std::to_string(lvl);
    if (!st.has(lp + ".block.0.conv1.weight")) break;
    EncLevel lv;
    for (int blk = 0;; ++blk) {
      const std::string bp = lp + ".block." + std::to_string(blk);
      if (!st.has(bp + ".conv1.weight")) break;
      EncResBlock rb;
      rb.norm1 = load_enc_norm(ctx, st, bp + ".norm1", enc.cfg_.groups);
      rb.conv1 = load_enc_conv(ctx, st, bp + ".conv1");
      rb.norm2 = load_enc_norm(ctx, st, bp + ".norm2", enc.cfg_.groups);
      rb.conv2 = load_enc_conv(ctx, st, bp + ".conv2");
      if (st.has(bp + ".nin_shortcut.weight")) {
        rb.shortcut = load_enc_conv(ctx, st, bp + ".nin_shortcut");
        rb.has_shortcut = true;
      }
      lv.blocks.push_back(std::move(rb));
    }
    if (st.has(lp + ".downsample.conv.weight")) {
      lv.downsample = load_enc_conv(ctx, st, lp + ".downsample.conv");
      lv.has_downsample = true;
      lv.stride_hw = (lvl < 6) ? k_def_space_down[lvl] : 2;
      lv.stride_t = (lvl < 6) ? k_def_time_down[lvl] : 1;
      spatial_prod *= lv.stride_hw;
    }
    enc.levels_.push_back(std::move(lv));
  }
  enc.cfg_.levels = static_cast<int>(enc.levels_.size());
  enc.cfg_.spatial_ratio = std::max(1, spatial_prod);
  return enc;
}

std::vector<float> VideoEncoder::encode_rgb24(vk::Context& ctx, vk_ops::Kernels& ops, const std::uint8_t* rgb24,
                                              int frames, int height, int width) const {
  if (!rgb24 || frames <= 0 || height <= 0 || width <= 0 || (height % cfg_.spatial_ratio) != 0 ||
      (width % cfg_.spatial_ratio) != 0) {
    throw std::invalid_argument("h3_vae_vk::VideoEncoder: invalid dimensions (must be multiples of spatial_ratio)");
  }
  const bool single = (frames == 1);
  const int d_chunk = single ? 1 : cfg_.clip_length;
  const int num_chunks = single ? 1 : div_up(frames, cfg_.clip_length);
  const int d_lat_chunk = single ? 1 : 5;
  const int total_lat_t = single ? 1 : latent_frames(frames, cfg_.clip_length, cfg_.token_drop);
  const int out_h = height / cfg_.spatial_ratio;
  const int out_w = width / cfg_.spatial_ratio;
  const int lat_c = cfg_.latent_channels;
  std::vector<float> latent(std::size_t(lat_c) * total_lat_t * out_h * out_w, 0.0f);

  auto run_gn_silu = [&](vk::Batch& b, vk::BufferBinding in, const EncNorm& norm, vk::BufferBinding out, int t, int h,
                         int w) {
    const auto nw = vk_ops::whole(norm.weight);
    const auto nb = vk_ops::whole(norm.bias);
    ops.record_groupnorm(b, in, &nw, &nb, out, {1, norm.channels, t * h, w, norm.groups, cfg_.eps, true});
  };
  auto run_c3 = [&](vk::Batch& b, vk::BufferBinding in, const EncConv& cv, vk::BufferBinding out, int t, int h, int w,
                    int st_t, int st_hw, int p_front, int p_top, int p_bot, int p_left, int p_right, bool add_out) {
    const auto bw = vk_ops::whole(cv.bias);
    ops.record_conv3d(b, in, vk_ops::whole(cv.weight), cv.bias.valid() ? &bw : nullptr, out,
                      {cv.in_c, t, h, w, cv.out_c, cv.kt, cv.kh, cv.kw, 0, true, false, st_t, st_hw, p_front, p_top,
                       p_bot, p_left, p_right, add_out});
  };

  for (int ch = 0; ch < num_chunks; ++ch) {
    const int f0 = ch * cfg_.clip_length;
    const int valid_t = std::min(d_chunk, frames - f0);
    std::vector<float> chunk_in(std::size_t(3) * d_chunk * height * width, 0.0f);
    const std::size_t hw = std::size_t(height) * width;
    for (int f = 0; f < d_chunk; ++f) {
      const int src_f = f0 + std::min(f, valid_t - 1);
      const std::uint8_t* src = rgb24 + std::size_t(src_f) * hw * 3u;
      for (std::size_t i = 0; i < hw; ++i) {
        for (int ci = 0; ci < 3; ++ci) {
          const float v = (float(src[i * 3u + ci]) / 255.0f - k_imagenet_mean[ci]) / k_imagenet_std[ci];
          chunk_in[(std::size_t(ci) * d_chunk + f) * hw + i] = v;
        }
      }
    }

    int cur_t = d_chunk, cur_h = height, cur_w = width, cur_c = conv_in_.out_c;
    std::size_t max_elems = std::size_t(std::max(3, cur_c)) * cur_t * cur_h * cur_w;
    {
      int tt = cur_t, th = cur_h, tw = cur_w;
      for (const auto& lv : levels_) {
        for (const auto& rb : lv.blocks) {
          max_elems = std::max(max_elems, std::size_t(rb.conv1.out_c) * tt * th * tw);
          max_elems = std::max(max_elems, std::size_t(rb.conv2.out_c) * tt * th * tw);
        }
        if (lv.has_downsample) {
          const int pf = lv.downsample.kt - 1;
          tt = (tt + pf - lv.downsample.kt) / lv.stride_t + 1;
          th = (th + (lv.stride_hw == 2 ? 1 : 0) - lv.downsample.kh) / lv.stride_hw + 1;
          tw = (tw + (lv.stride_hw == 2 ? 1 : 0) - lv.downsample.kw) / lv.stride_hw + 1;
        }
      }
      max_elems = std::max(max_elems, std::size_t(conv_out_.out_c) * tt * th * tw);
    }

    const std::size_t al = ctx.info().min_storage_buffer_align;
    const std::size_t slot_b = round_up(max_elems * sizeof(float), al);
    vk::Arena arena(ctx, slot_b * 4u + al * 8u, vk::MemoryUsage::device_local);
    vk::BufferBinding x_b = arena.alloc(slot_b);
    vk::BufferBinding h_b = arena.alloc(slot_b);
    vk::BufferBinding tmp_b = arena.alloc(slot_b);
    vk::BufferBinding res_b = arena.alloc(slot_b);
    arena.buffer_mut().upload(ctx, chunk_in.data(), chunk_in.size() * sizeof(float), tmp_b.offset);

    const int pf_init = conv_in_.kt - 1;
    {
      vk::Batch b(ctx);
      run_c3(b, {tmp_b.buffer, tmp_b.offset, chunk_in.size() * sizeof(float)}, conv_in_,
             {x_b.buffer, x_b.offset, std::size_t(cur_c) * cur_t * cur_h * cur_w * sizeof(float)}, cur_t, cur_h, cur_w,
             1, 1, pf_init, conv_in_.kh / 2, conv_in_.kh / 2, conv_in_.kw / 2, conv_in_.kw / 2, false);
      b.submit();
    }

    for (const auto& lv : levels_) {
      for (const auto& rb : lv.blocks) {
        const std::size_t in_b = std::size_t(cur_c) * cur_t * cur_h * cur_w * sizeof(float);
        const std::size_t out_b = std::size_t(rb.conv1.out_c) * cur_t * cur_h * cur_w * sizeof(float);
        const int pf1 = rb.conv1.kt - 1;
        const int pf2 = rb.conv2.kt - 1;
        vk::Batch b(ctx);
        run_gn_silu(b, {x_b.buffer, x_b.offset, in_b}, rb.norm1, {tmp_b.buffer, tmp_b.offset, in_b}, cur_t, cur_h,
                    cur_w);
        b.barrier();
        run_c3(b, {tmp_b.buffer, tmp_b.offset, in_b}, rb.conv1, {h_b.buffer, h_b.offset, out_b}, cur_t, cur_h, cur_w,
               1, 1, pf1, rb.conv1.kh / 2, rb.conv1.kh / 2, rb.conv1.kw / 2, rb.conv1.kw / 2, false);
        b.barrier();
        if (rb.has_shortcut) {
          run_c3(b, {x_b.buffer, x_b.offset, in_b}, rb.shortcut, {res_b.buffer, res_b.offset, out_b}, cur_t, cur_h,
                 cur_w, 1, 1, 0, 0, 0, 0, 0, false);
          b.barrier();
        } else {
          b.copy_buffer({x_b.buffer, x_b.offset, out_b}, {res_b.buffer, res_b.offset, out_b}, out_b);
          b.barrier();
        }
        run_gn_silu(b, {h_b.buffer, h_b.offset, out_b}, rb.norm2, {tmp_b.buffer, tmp_b.offset, out_b}, cur_t, cur_h,
                    cur_w);
        b.barrier();
        run_c3(b, {tmp_b.buffer, tmp_b.offset, out_b}, rb.conv2, {res_b.buffer, res_b.offset, out_b}, cur_t, cur_h,
               cur_w, 1, 1, pf2, rb.conv2.kh / 2, rb.conv2.kh / 2, rb.conv2.kw / 2, rb.conv2.kw / 2, true);
        b.submit();
        std::swap(x_b, res_b);
        cur_c = rb.conv2.out_c;
      }
      if (lv.has_downsample) {
        const int pf = lv.downsample.kt - 1;
        const int p_bot = (lv.stride_hw == 2) ? 1 : 0;
        const int p_right = (lv.stride_hw == 2) ? 1 : 0;
        const int nxt_t = (cur_t + pf - lv.downsample.kt) / lv.stride_t + 1;
        const int nxt_h = (cur_h + p_bot - lv.downsample.kh) / lv.stride_hw + 1;
        const int nxt_w = (cur_w + p_right - lv.downsample.kw) / lv.stride_hw + 1;
        const std::size_t in_b = std::size_t(cur_c) * cur_t * cur_h * cur_w * sizeof(float);
        const std::size_t out_b = std::size_t(lv.downsample.out_c) * nxt_t * nxt_h * nxt_w * sizeof(float);
        vk::Batch b(ctx);
        run_c3(b, {x_b.buffer, x_b.offset, in_b}, lv.downsample, {h_b.buffer, h_b.offset, out_b}, cur_t, cur_h, cur_w,
               lv.stride_t, lv.stride_hw, pf, 0, p_bot, 0, p_right, false);
        b.submit();
        std::swap(x_b, h_b);
        cur_t = nxt_t;
        cur_h = nxt_h;
        cur_w = nxt_w;
        cur_c = lv.downsample.out_c;
      }
    }

    const std::size_t pre_b = std::size_t(cur_c) * cur_t * cur_h * cur_w * sizeof(float);
    const std::size_t q_b = std::size_t(conv_out_.out_c) * cur_t * cur_h * cur_w * sizeof(float);
    const int pf_out = conv_out_.kt - 1;
    {
      vk::Batch b(ctx);
      run_gn_silu(b, {x_b.buffer, x_b.offset, pre_b}, norm_out_, {tmp_b.buffer, tmp_b.offset, pre_b}, cur_t, cur_h,
                  cur_w);
      b.barrier();
      run_c3(b, {tmp_b.buffer, tmp_b.offset, pre_b}, conv_out_, {h_b.buffer, h_b.offset, q_b}, cur_t, cur_h, cur_w, 1,
             1, pf_out, conv_out_.kh / 2, conv_out_.kh / 2, conv_out_.kw / 2, conv_out_.kw / 2, false);
      b.barrier();
      run_c3(b, {h_b.buffer, h_b.offset, q_b}, quant_conv_, {res_b.buffer, res_b.offset, q_b}, cur_t, cur_h, cur_w, 1,
             1, 0, 0, 0, 0, 0, false);
      b.submit();
    }

    std::vector<float> q_host(std::size_t(quant_conv_.out_c) * cur_t * cur_h * cur_w);
    res_b.buffer->download(ctx, q_host.data(), q_host.size() * sizeof(float), res_b.offset);

    const int t_dst_base = ch * d_lat_chunk;
    const int t_copy = std::min(cur_t, std::max(0, total_lat_t - t_dst_base));
    const std::size_t ohw = std::size_t(out_h) * out_w;
    for (int c = 0; c < lat_c; ++c) {
      const float mu = mean_[std::size_t(c)];
      const float inv_s = 1.0f / std::max(std_[std::size_t(c)], 1e-8f);
      for (int t = 0; t < t_copy; ++t) {
        const float* sp = q_host.data() + (std::size_t(c) * cur_t + t) * ohw;
        float* dp = latent.data() + (std::size_t(c) * total_lat_t + (t_dst_base + t)) * ohw;
        for (std::size_t i = 0; i < ohw; ++i) dp[i] = (sp[i] - mu) * inv_s;
      }
    }
  }
  return latent;
}

}
