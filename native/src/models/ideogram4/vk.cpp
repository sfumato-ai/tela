#include "models/ideogram4/vk.h"

#include "core/dtype.h"
#include "core/math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::ideogram4_vk {
namespace {

constexpr double k_rope_theta = 5000000.0;
constexpr int k_image_pos_offset = 65536;
constexpr std::array<int, 3> k_mrope_section = {24, 20, 20};

std::string detect_prefix(const Safetensors& st) noexcept {
  for (const char* pfx : {"", "model.diffusion_model.", "diffusion_model."}) {
    const std::string p(pfx);
    if (st.has(p + "input_proj.weight") && st.has(p + "llm_cond_proj.weight") &&
        st.has(p + "layers.0.attention.qkv.weight")) {
      return p;
    }
  }
  return "\x01";
}

std::vector<float> build_sinusoidal_t(float t, int dim) {
  std::vector<float> out(static_cast<std::size_t>(dim));
  const int half = dim / 2;
  for (int i = 0; i < half; ++i) {
    const double freq = std::exp(-std::log(10000.0) * double(i) / double(half));
    const double ang = double(t) * freq;
    out[std::size_t(i)] = static_cast<float>(std::cos(ang));
    out[std::size_t(half + i)] = static_cast<float>(std::sin(ang));
  }
  return out;
}

std::vector<float> build_mrope_cs(int l_text, int grid_h, int grid_w, int head_dim,
                                  std::span<const Dit::RefImageTokens> refs = {}) {
  const int half = head_dim / 2;
  const int l_img = grid_h * grid_w;
  int l_ref = 0;
  for (const auto& rf : refs) l_ref += rf.grid_h * rf.grid_w;
  const int l_total = l_text + l_img + l_ref;
  std::vector<double> inv_freq(static_cast<std::size_t>(half));
  for (int k = 0; k < half; ++k) {
    inv_freq[std::size_t(k)] = 1.0 / std::pow(k_rope_theta, double(2 * k) / double(head_dim));
  }
  const int h_end = std::min(half, k_mrope_section[1] * 3);
  const int w_end = std::min(half, k_mrope_section[2] * 3);
  std::vector<float> cs(std::size_t(l_total) * half * 2u);
  auto write_pos = [&](int tok, float pt, float ph, float pw) {
    float* row = cs.data() + std::size_t(tok) * half * 2u;
    for (int k = 0; k < half; ++k) {
      float p_axis = pt;
      if (k < h_end && (k % 3) == 1) p_axis = ph;
      else if (k < w_end && (k % 3) == 2) p_axis = pw;
      const double ang = double(p_axis) * inv_freq[std::size_t(k)];
      row[k * 2] = static_cast<float>(std::cos(ang));
      row[k * 2 + 1] = static_cast<float>(std::sin(ang));
    }
  };
  for (int tok = 0; tok < l_text; ++tok) write_pos(tok, float(tok), float(tok), float(tok));
  for (int idx = 0; idx < l_img; ++idx) {
    const int r = idx / grid_w, c = idx - r * grid_w;
    write_pos(l_text + idx, float(k_image_pos_offset), float(k_image_pos_offset + r), float(k_image_pos_offset + c));
  }
  int cursor = l_text + l_img;
  int ref_t = 1;
  for (const auto& rf : refs) {
    const int n = rf.grid_h * rf.grid_w;
    for (int idx = 0; idx < n; ++idx) {
      const int r = idx / rf.grid_w, c = idx - r * rf.grid_w;
      write_pos(cursor + idx, float(k_image_pos_offset + ref_t), float(k_image_pos_offset + r),
                float(k_image_pos_offset + c));
    }
    cursor += n;
    ++ref_t;
  }
  return cs;
}

vk_nn::Linear load_lin(vk::Context& ctx, const Safetensors& st, const std::string& stem, vk_nn::WeightFormat fmt,
                       const vk_lora::Stack* lora = nullptr) {
  const std::string wk = stem + ".weight";
  const std::string bk = stem + ".bias";
  if (fmt == vk_nn::WeightFormat::int8 && st.at(wk).dtype == Dtype::i8) {
    return vk_nn::Linear::load_int8(ctx, st, wk, stem + ".weight_scale", bk, lora);
  }
  return vk_nn::Linear::load_bf16(ctx, st, wk, bk, lora);
}

}

bool Config::matches(const Safetensors& st) noexcept { return detect_prefix(st) != "\x01"; }

Config Config::probe(const Safetensors& st) {
  const std::string pfx = detect_prefix(st);
  if (pfx == "\x01") throw std::runtime_error(st.path().string() + ": not an Ideogram4 checkpoint");
  Config c;
  c.prefix = pfx;
  const auto& in_p = st.at(pfx + "input_proj.weight");
  const auto& llm_p = st.at(pfx + "llm_cond_proj.weight");
  const auto& adaln_p = st.at(pfx + "adaln_proj.weight");
  const auto& w13 = st.at(pfx + "layers.0.feed_forward.w13.weight");

  c.emb_dim = static_cast<int>(in_p.shape[0]);
  c.in_channels = static_cast<int>(in_p.shape[1]);
  c.llm_features_dim = static_cast<int>(llm_p.shape[1]);
  c.adaln_dim = static_cast<int>(adaln_p.shape[0]);
  c.intermediate_size = static_cast<int>(w13.shape[0]) / 2;

  if (const auto it = st.metadata().find("head_dim"); it != st.metadata().end()) {
    c.head_dim = std::stoi(it->second);
  } else if (st.has(pfx + "layers.0.attention.q_norm.weight")) {
    c.head_dim = static_cast<int>(st.at(pfx + "layers.0.attention.q_norm.weight").shape[0]);
  } else {
    c.head_dim = (c.emb_dim % 256 == 0) ? 256 : std::min(128, c.emb_dim);
  }
  c.num_heads = c.emb_dim / c.head_dim;

  while (st.has(pfx + "layers." + std::to_string(c.num_layers) + ".attention.qkv.weight")) ++c.num_layers;
  if (c.num_layers <= 0) throw std::runtime_error("ideogram4_vk: no layers found");
  c.format = (st.at(pfx + "layers.0.attention.qkv.weight").dtype == Dtype::i8) ? vk_nn::WeightFormat::int8
                                                                                : vk_nn::WeightFormat::bf16;
  return c;
}

Dit Dit::load(vk::Context& ctx, const std::filesystem::path& path, const vk_lora::Stack* lora) {
  Safetensors st(path);
  return load(ctx, st, lora);
}

Dit Dit::load(vk::Context& ctx, const Safetensors& st, const vk_lora::Stack* lora) {
  auto up = ctx.batch_uploads();
  Dit m;
  m.cfg_ = Config::probe(st);
  const std::string& pfx = m.cfg_.prefix;

  m.embed_image_ind_ = vk_nn::upload_bf16(ctx, st, pfx + "embed_image_indicator.weight");
  m.ref_latent_ind_ = vk_nn::maybe_upload_bf16(ctx, st, pfx + "reference_latent_indicator.weight");
  m.llm_cond_norm_ = vk_nn::upload_bf16(ctx, st, pfx + "llm_cond_norm.weight");
  m.input_proj_ = load_lin(ctx, st, pfx + "input_proj", vk_nn::WeightFormat::bf16, lora);
  m.llm_cond_proj_ = load_lin(ctx, st, pfx + "llm_cond_proj", vk_nn::WeightFormat::bf16, lora);
  m.t_mlp_in_ = load_lin(ctx, st, pfx + "t_embedding.mlp_in", vk_nn::WeightFormat::bf16, lora);
  m.t_mlp_out_ = load_lin(ctx, st, pfx + "t_embedding.mlp_out", vk_nn::WeightFormat::bf16, lora);
  m.adaln_proj_ = load_lin(ctx, st, pfx + "adaln_proj", vk_nn::WeightFormat::bf16, lora);
  m.final_adaln_ = load_lin(ctx, st, pfx + "final_layer.adaln_modulation", vk_nn::WeightFormat::bf16, lora);
  m.final_linear_ = load_lin(ctx, st, pfx + "final_layer.linear", vk_nn::WeightFormat::bf16, lora);
  m.final_norm_w_ = vk_nn::maybe_upload_bf16(ctx, st, pfx + "final_layer.norm.weight");

  m.blocks_.reserve(std::size_t(m.cfg_.num_layers));
  for (int i = 0; i < m.cfg_.num_layers; ++i) {
    const std::string lp = pfx + "layers." + std::to_string(i) + ".";
    Block blk;
    blk.norm1_w = vk_nn::upload_bf16(ctx, st, lp + "norm1.weight");
    blk.norm2_w = vk_nn::upload_bf16(ctx, st, lp + "norm2.weight");
    blk.q_norm_w = vk_nn::maybe_upload_bf16(ctx, st, lp + "attention.q_norm.weight");
    blk.k_norm_w = vk_nn::maybe_upload_bf16(ctx, st, lp + "attention.k_norm.weight");
    blk.adaln_modulation = load_lin(ctx, st, lp + "adaln_modulation", vk_nn::WeightFormat::bf16, lora);
    blk.qkv = load_lin(ctx, st, lp + "attention.qkv", m.cfg_.format, lora);
    blk.o = load_lin(ctx, st, lp + "attention.o", m.cfg_.format, lora);
    blk.w13 = load_lin(ctx, st, lp + "feed_forward.w13", m.cfg_.format, lora);
    blk.w2 = load_lin(ctx, st, lp + "feed_forward.w2", m.cfg_.format, lora);
    m.blocks_.push_back(std::move(blk));
  }
  return m;
}

std::vector<float> Dit::forward_latent(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& z_tokens,
                                       const std::vector<float>& llm_cond, int grid_h, int grid_w,
                                       float timestep, const vk_ops::SparkParams* spark,
                                       std::span<const RefImageTokens> refs) const {
  const int l_img = grid_h * grid_w;
  int l_ref = 0;
  for (const auto& rf : refs) {
    if (rf.grid_h <= 0 || rf.grid_w <= 0 ||
        rf.tokens.size() != std::size_t(rf.grid_h) * rf.grid_w * cfg_.in_channels) {
      throw std::invalid_argument("ideogram4_vk: ref image token shape mismatch");
    }
    l_ref += rf.grid_h * rf.grid_w;
  }
  const int l_img_all = l_img + l_ref;
  const int l_text = int(llm_cond.size()) / cfg_.llm_features_dim;
  const int l_total = l_text + l_img_all;
  const int d = cfg_.emb_dim;
  const int inter = cfg_.intermediate_size;
  if (z_tokens.size() != std::size_t(l_img) * cfg_.in_channels || l_text <= 0 ||
      llm_cond.size() != std::size_t(l_text) * cfg_.llm_features_dim) {
    throw std::invalid_argument("ideogram4_vk: input token shape mismatch");
  }

  std::vector<float> z_all = z_tokens;
  if (l_ref > 0) {
    z_all.reserve(std::size_t(l_img_all) * cfg_.in_channels);
    for (const auto& rf : refs) z_all.insert(z_all.end(), rf.tokens.begin(), rf.tokens.end());
  }

  if (!ws_) ws_ = std::make_unique<StepWorkspace>();
  auto& ws = *ws_;
  auto ensure_buf = [&](vk::Buffer& buf, std::size_t bytes) {
    if (!buf.valid() || buf.size_bytes() < bytes) {
      buf = vk::Buffer(ctx, std::max<std::size_t>(bytes, 64u), vk::MemoryUsage::device_local);
    }
  };
  auto to_bf16 = [](const std::vector<float>& src) {
    std::vector<BF16> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) dst[i] = host_dtype::float_to_bf16(src[i]);
    return dst;
  };

  std::vector<int> rope_key = {l_text, grid_h, grid_w};
  for (const auto& rf : refs) {
    rope_key.push_back(rf.grid_h);
    rope_key.push_back(rf.grid_w);
  }
  const bool rope_hit = ws.d_rope.valid() && ws.rope_key == rope_key;
  const bool text_hit = ws.d_text_proj.valid() && ws.cached_l_text == l_text && ws.cached_llm_cond == llm_cond;

  const std::vector<BF16> z_bf16 = to_bf16(z_all);
  const std::vector<BF16> tsin_bf16 = to_bf16(build_sinusoidal_t(timestep, d));
  const std::size_t z_bytes = z_bf16.size() * sizeof(BF16);
  const std::size_t tsin_bytes = tsin_bf16.size() * sizeof(BF16);
  const std::size_t out_bytes = std::size_t(l_img) * cfg_.in_channels * sizeof(BF16);
  ensure_buf(ws.d_z, z_bytes);
  ensure_buf(ws.d_tsin, tsin_bytes);
  ensure_buf(ws.d_out, out_bytes);
  if (!text_hit) ensure_buf(ws.d_text_proj, std::size_t(l_text) * d * sizeof(BF16));

  vk::Buffer d_llm;
  {
    auto up = ctx.batch_uploads();
    ws.d_z.upload(ctx, z_bf16.data(), z_bytes);
    ws.d_tsin.upload(ctx, tsin_bf16.data(), tsin_bytes);
    if (!text_hit) d_llm = vk_nn::upload_bf16_vec(ctx, llm_cond);
    if (!rope_hit) {
      ws.d_rope = vk_nn::upload_f32_vec(ctx, build_mrope_cs(l_text, grid_h, grid_w, cfg_.head_dim, refs));
      ws.rope_key = std::move(rope_key);
    }
  }

  const std::size_t al = ctx.info().min_storage_buffer_align;
  std::size_t lora_ws = std::max({input_proj_.lora_scratch_bytes(l_img_all, al),
                                  llm_cond_proj_.lora_scratch_bytes(l_text, al),
                                  t_mlp_in_.lora_scratch_bytes(1, al),
                                  t_mlp_out_.lora_scratch_bytes(1, al),
                                  adaln_proj_.lora_scratch_bytes(1, al),
                                  final_adaln_.lora_scratch_bytes(1, al),
                                  final_linear_.lora_scratch_bytes(l_img, al)});
  for (const auto& blk : blocks_) {
    lora_ws = std::max({lora_ws, blk.adaln_modulation.lora_scratch_bytes(1, al),
                        blk.qkv.lora_scratch_bytes(l_total, al), blk.o.lora_scratch_bytes(l_total, al),
                        blk.w13.lora_scratch_bytes(l_total, al), blk.w2.lora_scratch_bytes(l_total, al)});
  }
  const std::size_t h_b = round_up(std::size_t(l_total) * d * 2u, al);
  const std::size_t qkv_b = round_up(std::size_t(l_total) * 3 * d * 2u, al);
  const std::size_t mlp_b = round_up(std::size_t(l_total) * 2 * inter * 2u, al);
  const std::size_t mid_b = round_up(std::size_t(l_total) * inter * 2u, al);
  const std::size_t scratch_b = h_b * 9u + qkv_b + mlp_b + mid_b + lora_ws + round_up(std::size_t(4) * d * 2u, al) +
                                round_up(std::size_t(l_text) * cfg_.llm_features_dim * 2u, al) +
                                round_up(std::size_t(cfg_.adaln_dim) * 2u, al) * 2u +
                                round_up(std::size_t(l_img_all) * cfg_.in_channels * 2u, al) + al * 32u;
  if (ws.arena_cap < scratch_b) {
    ws.arena = vk::Arena(ctx, scratch_b, vk::MemoryUsage::device_local);
    ws.arena_cap = scratch_b;
  }
  vk::Arena& arena = ws.arena;
  arena.rewind(0);

  const vk::BufferBinding z_b{&ws.d_z, 0u, z_bytes};
  const vk::BufferBinding tsin_b{&ws.d_tsin, 0u, tsin_bytes};
  const vk::BufferBinding out_b{&ws.d_out, 0u, out_bytes};
  const vk::BufferBinding rope_b = vk_ops::whole(ws.d_rope);
  const vk::BufferBinding h = arena.alloc(std::size_t(l_total) * d * 2u);
  const vk::BufferBinding adaln_slot = arena.alloc(std::size_t(cfg_.adaln_dim) * 2u);
  const vk::BufferBinding final_silu = arena.alloc(std::size_t(cfg_.adaln_dim) * 2u);
  const vk::BufferBinding h_text{h.buffer, h.offset, std::size_t(l_text) * d * 2u};
  const vk::BufferBinding h_img_all_off{h.buffer, h.offset + std::size_t(l_text) * d * 2u,
                                        std::size_t(l_img_all) * d * 2u};

  {
    vk::Batch b(ctx);

    {
      auto sc = arena.scope();
      const vk::BufferBinding img_tmp = arena.alloc(std::size_t(l_img_all) * d * 2u);
      if (text_hit) {
        b.copy_buffer({&ws.d_text_proj, 0u, std::size_t(l_text) * d * 2u}, h_text, std::size_t(l_text) * d * 2u);
      } else {
        const vk::BufferBinding ln_out = arena.alloc(std::size_t(l_text) * cfg_.llm_features_dim * 2u);
        const auto lnw = vk_ops::whole(llm_cond_norm_);
        ops.record_rmsnorm_bf16(b, vk_ops::whole(d_llm), &lnw, nullptr, nullptr, nullptr, nullptr, ln_out, l_text,
                                cfg_.llm_features_dim, 1e-6f);
        b.barrier();
        llm_cond_proj_.record(b, ops, ln_out, h_text, l_text, &arena);
        b.barrier();
        b.copy_buffer(h_text, {&ws.d_text_proj, 0u, std::size_t(l_text) * d * 2u}, std::size_t(l_text) * d * 2u);
        ws.cached_l_text = l_text;
        ws.cached_llm_cond = llm_cond;
      }
      input_proj_.record(b, ops, z_b, img_tmp, l_img_all, &arena);
      b.barrier();
      b.copy_buffer(img_tmp, h_img_all_off, std::size_t(l_img_all) * d * 2u);
      b.barrier();

      ops.record_add_slice_bf16(b, h, vk_ops::whole(embed_image_ind_), h,
                                {std::size_t(l_img_all) * d, std::size_t(l_text) * d, std::size_t(d),
                                 std::size_t(l_text) * d, 0u, std::size_t(d)});
      if (ref_latent_ind_.valid()) {
        b.barrier();
        ops.record_add_slice_bf16(b, h, vk_ops::whole(ref_latent_ind_), h,
                                  {std::size_t(l_img) * d, std::size_t(l_text) * d, 0u, std::size_t(l_text) * d, 0u,
                                   std::size_t(d)});
        if (l_ref > 0) {
          ops.record_add_slice_bf16(b, h, vk_ops::whole(ref_latent_ind_), h,
                                    {std::size_t(l_ref) * d, std::size_t(l_text + l_img) * d, std::size_t(d),
                                     std::size_t(l_text + l_img) * d, 0u, std::size_t(d)});
        }
      }

      const vk::BufferBinding t1 = arena.alloc(std::size_t(d) * 2u);
      const vk::BufferBinding t2 = arena.alloc(std::size_t(d) * 2u);
      t_mlp_in_.record(b, ops, tsin_b, t1, 1, &arena);
      b.barrier();
      ops.record_silu_bf16(b, t1, nullptr, std::size_t(d));
      b.barrier();
      t_mlp_out_.record(b, ops, t1, t2, 1, &arena);
      b.barrier();
      adaln_proj_.record(b, ops, t2, adaln_slot, 1, &arena);
      b.barrier();
      ops.record_silu_bf16(b, adaln_slot, nullptr, std::size_t(cfg_.adaln_dim));
      b.barrier();
      b.copy_buffer(adaln_slot, final_silu, std::size_t(cfg_.adaln_dim) * 2u);
      b.barrier();
      ops.record_silu_bf16(b, final_silu, nullptr, std::size_t(cfg_.adaln_dim));
      b.barrier();
    }

    for (int i = 0; i < cfg_.num_layers; ++i) {
      const Block& blk = blocks_[std::size_t(i)];
      auto sc = arena.scope();
      const vk::BufferBinding mod_bf16 = arena.alloc(std::size_t(4) * d * 2u);
      const vk::BufferBinding u = arena.alloc(std::size_t(l_total) * d * 2u);
      const vk::BufferBinding qkv = arena.alloc(std::size_t(l_total) * 3 * d * 2u);
      const vk::BufferBinding qb = arena.alloc(std::size_t(l_total) * d * 2u);
      const vk::BufferBinding kb = arena.alloc(std::size_t(l_total) * d * 2u);
      const vk::BufferBinding vb = arena.alloc(std::size_t(l_total) * d * 2u);
      const vk::BufferBinding ao = arena.alloc(std::size_t(l_total) * d * 2u);
      const vk::BufferBinding po = arena.alloc(std::size_t(l_total) * d * 2u);
      const vk::BufferBinding gu = arena.alloc(std::size_t(l_total) * 2 * inter * 2u);
      const vk::BufferBinding mid = arena.alloc(std::size_t(l_total) * inter * 2u);

      blk.adaln_modulation.record(b, ops, adaln_slot, mod_bf16, 1, &arena);
      b.barrier();

      const auto n1w = vk_ops::whole(blk.norm1_w);
      ops.record_rmsnorm_bf16_slice(b, h, &n1w, nullptr, &mod_bf16, nullptr, nullptr, u,
                                    {l_total, d, cfg_.rms_eps, 0, 0, 0, 0, 0, true});
      b.barrier();
      blk.qkv.record(b, ops, u, qkv, l_total, &arena);
      b.barrier();

      const vk::BufferBinding qnw = blk.q_norm_w.valid() ? vk_ops::whole(blk.q_norm_w) : vk::BufferBinding{};
      const vk::BufferBinding knw = blk.k_norm_w.valid() ? vk_ops::whole(blk.k_norm_w) : vk::BufferBinding{};
      vk_ops::QkvSplitParams qsp{};
      qsp.rows = l_total;
      qsp.heads = cfg_.num_heads;
      qsp.head_dim = cfg_.head_dim;
      qsp.rot_pairs = cfg_.head_dim / 2;
      qsp.eps = cfg_.rms_eps;
      qsp.apply_rope = true;
      ops.record_qkv_split_bf16(b, qkv, &rope_b, qb, kb, vb, qsp, blk.q_norm_w.valid() ? &qnw : nullptr,
                                blk.k_norm_w.valid() ? &knw : nullptr);
      b.barrier();

      const vk_ops::AttnParams ap{l_total, l_total, cfg_.num_heads, cfg_.num_heads, cfg_.head_dim, 0.0f, false};
      if (spark && spark->enabled) ops.record_attn_spark_bf16(b, qb, kb, vb, ao, ap, *spark);
      else ops.record_attn_bf16(b, qb, kb, vb, ao, ap);
      b.barrier();
      blk.o.record(b, ops, ao, po, l_total, &arena);
      b.barrier();
      ops.record_gated_add_bf16_slice(b, h, po, mod_bf16, {l_total, d, true, true, 0, 0, d});
      b.barrier();

      const auto n2w = vk_ops::whole(blk.norm2_w);
      ops.record_rmsnorm_bf16_slice(b, h, &n2w, nullptr, &mod_bf16, nullptr, nullptr, u,
                                    {l_total, d, cfg_.rms_eps, 0, 0, 0, 2 * d, 0, true});
      b.barrier();
      blk.w13.record(b, ops, u, gu, l_total, &arena);
      b.barrier();
      ops.record_swiglu_bf16(b, gu, mid, l_total, inter);
      b.barrier();
      blk.w2.record(b, ops, mid, po, l_total, &arena);
      b.barrier();
      ops.record_gated_add_bf16_slice(b, h, po, mod_bf16, {l_total, d, true, true, 0, 0, 3 * d});
      b.barrier();
    }

    {
      auto sc = arena.scope();
      const vk::BufferBinding fmod_bf16 = arena.alloc(std::size_t(d) * 2u);
      const vk::BufferBinding u_img = arena.alloc(std::size_t(l_img) * d * 2u);
      const vk::BufferBinding fnw = vk_ops::whole(final_norm_w_);

      final_adaln_.record(b, ops, final_silu, fmod_bf16, 1, &arena);
      b.barrier();
      ops.record_rmsnorm_bf16_slice(b, h, final_norm_w_.valid() ? &fnw : nullptr, nullptr, &fmod_bf16, nullptr, nullptr,
                                    u_img, {l_img, d, cfg_.rms_eps, l_text, 0, 0, 0, 0, true});
      b.barrier();
      final_linear_.record(b, ops, u_img, out_b, l_img, &arena);
    }

    b.submit();
  }

  std::vector<BF16> out_bf16(std::size_t(l_img) * cfg_.in_channels);
  ws.d_out.download(ctx, out_bf16.data(), out_bytes);
  std::vector<float> out_f32(out_bf16.size());
  for (std::size_t i = 0; i < out_bf16.size(); ++i) out_f32[i] = host_dtype::bf16_to_float(out_bf16[i]);
  return out_f32;
}

}
