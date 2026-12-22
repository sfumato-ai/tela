#include "models/seedvr2/vk.h"

#include "core/dtype.h"
#include "core/math.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::seedvr2_vk {
namespace {

std::string detect_prefix(const Safetensors& st) noexcept {
  for (const char* pfx : {"", "model.diffusion_model.", "diffusion_model."}) {
    const std::string p(pfx);
    if (st.has(p + "vid_in.proj.weight") && st.has(p + "txt_in.weight") &&
        st.has(p + "blocks.0.attn.proj_qkv.vid.weight")) {
      return p;
    }
  }
  return "\x01";
}

std::vector<float> sinusoidal_256(int dim, float timestep) {
  std::vector<float> out(static_cast<std::size_t>(dim));
  const int half = dim / 2;
  const double log_max = std::log(10000.0);
  for (int i = 0; i < half; ++i) {
    const double freq = std::exp(-log_max * double(i) / double(half));
    const double arg = double(timestep) * freq;
    out[std::size_t(i)] = static_cast<float>(std::sin(arg));
    out[std::size_t(half + i)] = static_cast<float>(std::cos(arg));
  }
  return out;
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

std::vector<float> build_seedvr2_rope(int t_lat, int hp, int wp, int txt_len, int head_dim,
                                      const std::vector<float>& freqs) {
  const int rot_pairs = head_dim / 2;
  const int total_tok = t_lat * hp * wp + txt_len;
  std::vector<float> cs(std::size_t(total_tok) * rot_pairs * 2u, 0.0f);
  const int nf = std::max(1, int(freqs.size()));
  for (int tok = 0; tok < total_tok; ++tok) {
    float pt = 0.0f, ph = 0.0f, pw = 0.0f;
    if (tok < t_lat * hp * wp) {
      const int w = tok % wp;
      const int tmp = tok / wp;
      const int h = tmp % hp;
      const int t = tmp / hp;
      pt = float(t);
      ph = float(h);
      pw = float(w);
    } else {
      const float i = float(tok - t_lat * hp * wp);
      pt = ph = pw = i;
    }
    float* row = cs.data() + std::size_t(tok) * rot_pairs * 2u;
    for (int p = 0; p < rot_pairs; ++p) {
      const int axis = p % 3;
      const float pos = (axis == 0) ? pt : ((axis == 1) ? ph : pw);
      const float ang = pos * freqs[std::size_t(p % nf)];
      row[p * 2] = std::cos(ang);
      row[p * 2 + 1] = std::sin(ang);
    }
  }
  return cs;
}

Branch load_branch(vk::Context& ctx, const Safetensors& st, const std::string& bp, const char* branch, bool skip_mlp,
                   MlpKind mlp_kind, vk_nn::WeightFormat fmt, const vk_lora::Stack* lora = nullptr) {
  Branch br;
  const std::string ap = bp + "ada." + branch + ".";
  br.attn_shift = vk_nn::upload_bf16(ctx, st, ap + "attn_shift");
  br.attn_scale = vk_nn::upload_bf16(ctx, st, ap + "attn_scale");
  br.attn_gate = vk_nn::upload_bf16(ctx, st, ap + "attn_gate");
  br.mlp_shift = vk_nn::upload_bf16(ctx, st, ap + "mlp_shift");
  br.mlp_scale = vk_nn::upload_bf16(ctx, st, ap + "mlp_scale");
  br.mlp_gate = vk_nn::upload_bf16(ctx, st, ap + "mlp_gate");
  br.norm_q = vk_nn::upload_bf16(ctx, st, bp + "attn.norm_q." + branch + ".weight");
  br.norm_k = vk_nn::upload_bf16(ctx, st, bp + "attn.norm_k." + branch + ".weight");
  br.qkv = load_lin(ctx, st, bp + "attn.proj_qkv." + branch, fmt, lora);
  br.out = load_lin(ctx, st, bp + "attn.proj_out." + branch, fmt, lora);
  if (!skip_mlp) {
    const std::string mp = bp + "mlp." + branch + ".";
    if (mlp_kind == MlpKind::swiglu) {
      br.fc1_gate = load_lin(ctx, st, mp + "proj_in_gate", fmt, lora);
    }
    br.fc1 = load_lin(ctx, st, mp + "proj_in", fmt, lora);
    br.fc2 = load_lin(ctx, st, mp + "proj_out", fmt, lora);
  }
  return br;
}

}

bool Config::matches(const Safetensors& st) noexcept { return detect_prefix(st) != "\x01"; }

Config Config::probe(const Safetensors& st) {
  const std::string pfx = detect_prefix(st);
  if (pfx == "\x01") throw std::runtime_error(st.path().string() + ": not a SeedVR2 checkpoint");
  Config c;
  c.prefix = pfx;
  const auto& vid_in = st.at(pfx + "vid_in.proj.weight");
  const auto& txt_in = st.at(pfx + "txt_in.weight");
  const auto& emb_in = st.at(pfx + "emb_in.proj_in.weight");
  const auto& vid_out = st.at(pfx + "vid_out.proj.weight");
  const auto& pos_c = st.at(pfx + "positive_conditioning");
  const auto& neg_c = st.at(pfx + "negative_conditioning");
  const auto& nq0 = st.at(pfx + "blocks.0.attn.norm_q.vid.weight");
  const auto& mlp_in0 = st.at(pfx + "blocks.0.mlp.vid.proj_in.weight");

  c.dim = static_cast<int>(vid_in.shape[0]);
  c.vid_in_cols = static_cast<int>(vid_in.shape[1]);
  c.txt_in_dim = static_cast<int>(txt_in.shape[1]);
  c.sinusoidal_dim = static_cast<int>(emb_in.shape[1]);
  c.vid_out_rows = static_cast<int>(vid_out.shape[0]);
  c.pos_txt_len = static_cast<int>(pos_c.shape[0]);
  c.neg_txt_len = static_cast<int>(neg_c.shape[0]);
  c.head_dim = static_cast<int>(nq0.shape[0]);
  c.heads = c.dim / c.head_dim;
  c.mlp_hidden = static_cast<int>(mlp_in0.shape[0]);
  c.mlp_kind = st.has(pfx + "blocks.0.mlp.vid.proj_in_gate.weight") ? MlpKind::swiglu : MlpKind::gelu_tanh;

  while (st.has(pfx + "blocks." + std::to_string(c.depth) + ".attn.proj_qkv.vid.weight")) ++c.depth;
  if (c.depth <= 0) throw std::runtime_error("seedvr2_vk: no blocks found");
  for (int i = 0; i < c.depth; ++i) {
    if (st.has(pfx + "blocks." + std::to_string(i) + ".attn.proj_qkv.txt.weight")) ++c.mm_layers;
  }
  c.format = (st.at(pfx + "blocks.0.attn.proj_qkv.vid.weight").dtype == Dtype::i8) ? vk_nn::WeightFormat::int8
                                                                                   : vk_nn::WeightFormat::bf16;
  return c;
}

Dit Dit::load(vk::Context& ctx, const std::filesystem::path& path, const vk_lora::Stack* lora) {
  Safetensors st(path);
  return load(ctx, st, lora);
}

Dit Dit::load(vk::Context& ctx, const Safetensors& st, const vk_lora::Stack* lora) {
  Dit m;
  m.cfg_ = Config::probe(st);
  const std::string& pfx = m.cfg_.prefix;

  m.pos_cond_ = vk_nn::upload_bf16(ctx, st, pfx + "positive_conditioning");
  m.neg_cond_ = vk_nn::upload_bf16(ctx, st, pfx + "negative_conditioning");
  m.vid_in_ = load_lin(ctx, st, pfx + "vid_in.proj", vk_nn::WeightFormat::bf16, lora);
  m.txt_in_ = load_lin(ctx, st, pfx + "txt_in", vk_nn::WeightFormat::bf16, lora);
  m.emb_in_ = load_lin(ctx, st, pfx + "emb_in.proj_in", vk_nn::WeightFormat::bf16, lora);
  m.emb_hid_ = load_lin(ctx, st, pfx + "emb_in.proj_hid", vk_nn::WeightFormat::bf16, lora);
  m.emb_out_ = load_lin(ctx, st, pfx + "emb_in.proj_out", vk_nn::WeightFormat::bf16, lora);
  m.vid_out_ = load_lin(ctx, st, pfx + "vid_out.proj", vk_nn::WeightFormat::bf16, lora);
  if (st.has(pfx + "vid_out_norm.weight")) {
    m.vid_out_norm_ = vk_nn::upload_bf16(ctx, st, pfx + "vid_out_norm.weight");
    m.vid_out_shift_ = vk_nn::upload_bf16(ctx, st, pfx + "vid_out_ada.out_shift");
    m.vid_out_scale_ = vk_nn::upload_bf16(ctx, st, pfx + "vid_out_ada.out_scale");
  }
  m.ones_bf16_ = vk_nn::upload_bf16_vec(ctx, std::vector<float>(std::size_t(m.cfg_.dim), 1.0f));

  if (st.has(pfx + "blocks.0.attn.rope.rope.freqs")) {
    m.rope_freqs_ = read_as<float>(st, pfx + "blocks.0.attn.rope.rope.freqs");
  } else {
    const int n = std::max(1, m.cfg_.head_dim / 6);
    m.rope_freqs_.resize(std::size_t(n));
    for (int k = 0; k < n; ++k) {
      const double v = (n <= 1) ? 1.0 : (1.0 + double(k) * (127.0 / double(n - 1)));
      m.rope_freqs_[std::size_t(k)] = static_cast<float>(v * std::numbers::pi);
    }
  }

  m.blocks_.reserve(std::size_t(m.cfg_.depth));
  for (int i = 0; i < m.cfg_.depth; ++i) {
    const std::string bp = pfx + "blocks." + std::to_string(i) + ".";
    Block blk;
    blk.shared = !st.has(bp + "attn.proj_qkv.txt.weight");
    blk.last_vid_only = (i == m.cfg_.depth - 1) && !blk.shared && !st.has(bp + "mlp.txt.proj_in.weight");
    blk.vid = load_branch(ctx, st, bp, "vid", false, m.cfg_.mlp_kind, m.cfg_.format, lora);
    if (!blk.shared) {
      blk.txt = load_branch(ctx, st, bp, "txt", blk.last_vid_only, m.cfg_.mlp_kind, m.cfg_.format, lora);
    }
    m.blocks_.push_back(std::move(blk));
  }
  return m;
}

std::vector<float> Dit::forward_latent(vk::Context& ctx, vk_ops::Kernels& ops, const std::vector<float>& vid_patch_in,
                                       int t_lat, int h_lat, int w_lat, float timestep, bool negative,
                                       const vk_ops::SparkParams* spark) const {
  if (t_lat <= 0 || h_lat <= 0 || w_lat <= 0 || (h_lat % 2) != 0 || (w_lat % 2) != 0) {
    throw std::invalid_argument("seedvr2_vk: invalid latent dims");
  }
  const int hp = h_lat / 2, wp = w_lat / 2;
  const int vid_rows = t_lat * hp * wp;
  const int txt_rows = negative ? cfg_.neg_txt_len : cfg_.pos_txt_len;
  const int total_rows = vid_rows + txt_rows;
  const int d = cfg_.dim;
  const int mlp_h = cfg_.mlp_hidden;
  if (vid_patch_in.size() != std::size_t(vid_rows) * cfg_.vid_in_cols) {
    throw std::invalid_argument("seedvr2_vk: vid_patch_in size mismatch");
  }

  const auto d_vid_in = vk_nn::upload_bf16_vec(ctx, vid_patch_in);
  const auto d_tsin = vk_nn::upload_bf16_vec(ctx, sinusoidal_256(cfg_.sinusoidal_dim, timestep));
  const auto d_rope = vk_nn::upload_f32_vec(ctx, build_seedvr2_rope(t_lat, hp, wp, txt_rows, cfg_.head_dim, rope_freqs_));

  const std::size_t al = ctx.info().min_storage_buffer_align;
  auto branch_lora_ws = [&](const Branch& br, int rows) {
    return std::max({br.qkv.lora_scratch_bytes(rows, al), br.out.lora_scratch_bytes(rows, al),
                     br.fc1_gate.lora_scratch_bytes(rows, al), br.fc1.lora_scratch_bytes(rows, al),
                     br.fc2.lora_scratch_bytes(rows, al)});
  };
  std::size_t lora_ws = std::max({vid_in_.lora_scratch_bytes(vid_rows, al), txt_in_.lora_scratch_bytes(txt_rows, al),
                                  emb_in_.lora_scratch_bytes(1, al), emb_hid_.lora_scratch_bytes(1, al),
                                  emb_out_.lora_scratch_bytes(1, al), vid_out_.lora_scratch_bytes(vid_rows, al)});
  for (const auto& blk : blocks_) {
    lora_ws = std::max(lora_ws, branch_lora_ws(blk.vid, vid_rows));
    if (blk.shared) lora_ws = std::max(lora_ws, branch_lora_ws(blk.vid, txt_rows));
    else lora_ws = std::max(lora_ws, branch_lora_ws(blk.txt, txt_rows));
  }
  const std::size_t vr_b = round_up(std::size_t(vid_rows) * d * sizeof(BF16), al);
  const std::size_t tr_b = round_up(std::size_t(txt_rows) * d * sizeof(BF16), al);
  const std::size_t all_b = round_up(std::size_t(total_rows) * d * sizeof(BF16), al);
  const std::size_t mh_b = round_up(std::size_t(total_rows) * mlp_h * sizeof(BF16), al);
  const std::size_t scratch_b =
      vr_b * 3u + tr_b * 3u + all_b * 7u + mh_b * 2u + lora_ws + round_up(std::size_t(6) * d * sizeof(BF16), al) +
      round_up(std::size_t(vid_rows) * cfg_.vid_out_rows * sizeof(BF16), al) + al * 28u;
  vk::Arena arena(ctx, scratch_b, vk::MemoryUsage::device_local);

  const vk::BufferBinding vid = arena.alloc(std::size_t(vid_rows) * d * sizeof(BF16));
  const vk::BufferBinding txt = arena.alloc(std::size_t(txt_rows) * d * sizeof(BF16));
  const vk::BufferBinding emb6 = arena.alloc(std::size_t(6) * d * sizeof(BF16));

  {
    vk::Batch batch(ctx);
    auto sc = arena.scope();
    const vk::BufferBinding e1 = arena.alloc(std::size_t(d) * sizeof(BF16));
    const vk::BufferBinding e2 = arena.alloc(std::size_t(d) * sizeof(BF16));
    emb_in_.record(batch, ops, vk_ops::whole(d_tsin), e1, 1, &arena);
    batch.barrier();
    ops.record_silu_bf16(batch, e1, nullptr, std::size_t(d));
    batch.barrier();
    emb_hid_.record(batch, ops, e1, e2, 1, &arena);
    batch.barrier();
    ops.record_silu_bf16(batch, e2, nullptr, std::size_t(d));
    batch.barrier();
    emb_out_.record(batch, ops, e2, emb6, 1, &arena);

    vid_in_.record(batch, ops, vk_ops::whole(d_vid_in), vid, vid_rows, &arena);
    txt_in_.record(batch, ops, vk_ops::whole(negative ? neg_cond_ : pos_cond_), txt, txt_rows, &arena);
    batch.submit();
  }

  std::vector<BF16> emb6_h(std::size_t(6) * d);
  emb6.buffer->download(ctx, emb6_h.data(), emb6_h.size() * sizeof(BF16), emb6.offset);

  const std::size_t mod_slot_floats = vk_nn::align_up_bytes(std::size_t(d) * sizeof(float), al) / sizeof(float);
  auto stage_ada = [&](const Branch& br) {
    std::vector<BF16> a0(d), a1(d), a2(d), m0(d), m1(d), m2(d);
    br.attn_shift.download(ctx, a0.data(), a0.size() * 2);
    br.attn_scale.download(ctx, a1.data(), a1.size() * 2);
    br.attn_gate.download(ctx, a2.data(), a2.size() * 2);
    br.mlp_shift.download(ctx, m0.data(), m0.size() * 2);
    br.mlp_scale.download(ctx, m1.data(), m1.size() * 2);
    br.mlp_gate.download(ctx, m2.data(), m2.size() * 2);
    std::vector<float> out(6u * mod_slot_floats, 0.0f);
    for (int c = 0; c < d; ++c) {
      out[0u * mod_slot_floats + c] = host_dtype::bf16_to_float(emb6_h[std::size_t(0 * d + c)]) + host_dtype::bf16_to_float(a0[std::size_t(c)]);
      out[1u * mod_slot_floats + c] = host_dtype::bf16_to_float(emb6_h[std::size_t(1 * d + c)]) + host_dtype::bf16_to_float(a1[std::size_t(c)]);
      out[2u * mod_slot_floats + c] = host_dtype::bf16_to_float(emb6_h[std::size_t(2 * d + c)]) + host_dtype::bf16_to_float(a2[std::size_t(c)]);
      out[3u * mod_slot_floats + c] = host_dtype::bf16_to_float(emb6_h[std::size_t(3 * d + c)]) + host_dtype::bf16_to_float(m0[std::size_t(c)]);
      out[4u * mod_slot_floats + c] = host_dtype::bf16_to_float(emb6_h[std::size_t(4 * d + c)]) + host_dtype::bf16_to_float(m1[std::size_t(c)]);
      out[5u * mod_slot_floats + c] = host_dtype::bf16_to_float(emb6_h[std::size_t(5 * d + c)]) + host_dtype::bf16_to_float(m2[std::size_t(c)]);
    }
    return vk_nn::upload_f32_vec(ctx, out);
  };
  auto slice_f = [&](const vk::Buffer& buf, int slot) -> vk::BufferBinding {
    return {&buf, std::size_t(slot) * mod_slot_floats * sizeof(float), std::size_t(d) * sizeof(float)};
  };

  const vk::BufferBinding ones_b = vk_ops::whole(ones_bf16_);

  for (int i = 0; i < cfg_.depth; ++i) {
    const Block& blk = blocks_[std::size_t(i)];
    const Branch& bv = blk.vid;
    const Branch& bt = blk.shared ? blk.vid : blk.txt;
    const bool is_final = (i == cfg_.depth - 1);

    const vk::Buffer mv = stage_ada(bv);
    const vk::Buffer mt = blk.shared ? vk::Buffer{} : stage_ada(bt);
    const vk::Buffer& mt_ref = blk.shared ? mv : mt;

    auto sc = arena.scope();
    const vk::BufferBinding vn = arena.alloc(std::size_t(vid_rows) * d * sizeof(BF16));
    const vk::BufferBinding tn = arena.alloc(std::size_t(txt_rows) * d * sizeof(BF16));
    const vk::BufferBinding vqkv = arena.alloc(std::size_t(vid_rows) * 3 * d * sizeof(BF16));
    const vk::BufferBinding tqkv = arena.alloc(std::size_t(txt_rows) * 3 * d * sizeof(BF16));
    const vk::BufferBinding q_all = arena.alloc(std::size_t(total_rows) * d * sizeof(BF16));
    const vk::BufferBinding k_all = arena.alloc(std::size_t(total_rows) * d * sizeof(BF16));
    const vk::BufferBinding v_all = arena.alloc(std::size_t(total_rows) * d * sizeof(BF16));
    const vk::BufferBinding a_all = arena.alloc(std::size_t(total_rows) * d * sizeof(BF16));

    vk::Batch batch(ctx);
    const auto v_as = slice_f(mv, 0), v_ac = slice_f(mv, 1), v_ag = slice_f(mv, 2);
    const auto t_as = slice_f(mt_ref, 0), t_ac = slice_f(mt_ref, 1), t_ag = slice_f(mt_ref, 2);

    ops.record_rmsnorm_bf16(batch, vid, &ones_b, &v_as, &v_ac, nullptr, nullptr, vn, vid_rows, d, cfg_.norm_eps);
    ops.record_rmsnorm_bf16(batch, txt, &ones_b, blk.last_vid_only ? nullptr : &t_as,
                            blk.last_vid_only ? nullptr : &t_ac, nullptr, nullptr, tn, txt_rows, d, cfg_.norm_eps);
    batch.barrier();
    bv.qkv.record(batch, ops, vn, vqkv, vid_rows, &arena);
    bt.qkv.record(batch, ops, tn, tqkv, txt_rows, &arena);
    batch.submit();

    std::vector<BF16> vqkv_h(std::size_t(vid_rows) * 3 * d), tqkv_h(std::size_t(txt_rows) * 3 * d);
    vqkv.buffer->download(ctx, vqkv_h.data(), vqkv_h.size() * 2, vqkv.offset);
    tqkv.buffer->download(ctx, tqkv_h.data(), tqkv_h.size() * 2, tqkv.offset);

    std::vector<BF16> qh(std::size_t(total_rows) * d), kh(qh.size()), vh(qh.size());
    for (int r = 0; r < total_rows; ++r) {
      const BF16* src = (r < vid_rows) ? (vqkv_h.data() + std::size_t(r) * 3 * d)
                                       : (tqkv_h.data() + std::size_t(r - vid_rows) * 3 * d);
      std::copy_n(src + 0 * d, d, qh.data() + std::size_t(r) * d);
      std::copy_n(src + 1 * d, d, kh.data() + std::size_t(r) * d);
      std::copy_n(src + 2 * d, d, vh.data() + std::size_t(r) * d);
    }
    arena.buffer_mut().upload(ctx, qh.data(), qh.size() * 2, q_all.offset);
    arena.buffer_mut().upload(ctx, kh.data(), kh.size() * 2, k_all.offset);
    arena.buffer_mut().upload(ctx, vh.data(), vh.size() * 2, v_all.offset);

    {
      vk::Batch ab(ctx);
      const std::size_t vid_b = std::size_t(vid_rows) * d * 2u;
      const std::size_t txt_b = std::size_t(txt_rows) * d * 2u;
      ops.record_rmsnorm_heads_bf16(ab, {q_all.buffer, q_all.offset, vid_b}, vk_ops::whole(bv.norm_q),
                                    vid_rows * cfg_.heads, cfg_.head_dim, cfg_.norm_eps);
      ops.record_rmsnorm_heads_bf16(ab, {k_all.buffer, k_all.offset, vid_b}, vk_ops::whole(bv.norm_k),
                                    vid_rows * cfg_.heads, cfg_.head_dim, cfg_.norm_eps);
      {
        auto tsc = arena.scope();
        const vk::BufferBinding tq = arena.alloc(txt_b);
        const vk::BufferBinding tk = arena.alloc(txt_b);
        ab.copy_buffer({q_all.buffer, q_all.offset + vid_b, txt_b}, tq, txt_b);
        ab.copy_buffer({k_all.buffer, k_all.offset + vid_b, txt_b}, tk, txt_b);
        ab.barrier();
        ops.record_rmsnorm_heads_bf16(ab, tq, vk_ops::whole(bt.norm_q), txt_rows * cfg_.heads, cfg_.head_dim,
                                      cfg_.norm_eps);
        ops.record_rmsnorm_heads_bf16(ab, tk, vk_ops::whole(bt.norm_k), txt_rows * cfg_.heads, cfg_.head_dim,
                                      cfg_.norm_eps);
        ab.barrier();
        ab.copy_buffer(tq, {q_all.buffer, q_all.offset + vid_b, txt_b}, txt_b);
        ab.copy_buffer(tk, {k_all.buffer, k_all.offset + vid_b, txt_b}, txt_b);
        ab.barrier();
      }
      ops.record_rope_3d_bf16(ab, q_all, vk_ops::whole(d_rope),
                              {total_rows, cfg_.heads, cfg_.head_dim, cfg_.head_dim / 2, 0, false});
      ops.record_rope_3d_bf16(ab, k_all, vk_ops::whole(d_rope),
                              {total_rows, cfg_.heads, cfg_.head_dim, cfg_.head_dim / 2, 0, false});
      ab.barrier();
      const vk_ops::AttnParams ap{total_rows, total_rows, cfg_.heads, cfg_.heads, cfg_.head_dim, 0.0f, false};
      if (spark && spark->enabled) ops.record_attn_spark_bf16(ab, q_all, k_all, v_all, a_all, ap, *spark);
      else ops.record_attn_bf16(ab, q_all, k_all, v_all, a_all, ap);
      ab.barrier();

      const vk::BufferBinding va{a_all.buffer, a_all.offset, vid_b};
      bv.out.record(ab, ops, va, vn, vid_rows, &arena);
      ab.barrier();
      ops.record_gated_add_bf16(ab, vid, vn, v_ag, vid_rows, d, false);

      if (!is_final) {
        auto tsc = arena.scope();
        const vk::BufferBinding ta = arena.alloc(txt_b);
        ab.copy_buffer({a_all.buffer, a_all.offset + vid_b, txt_b}, ta, txt_b);
        ab.barrier();
        bt.out.record(ab, ops, ta, tn, txt_rows, &arena);
        ab.barrier();
        ops.record_gated_add_bf16(ab, txt, tn, t_ag, txt_rows, d, false);
        ab.barrier();
      } else {
        ab.barrier();
      }

      auto run_mlp = [&](const Branch& br, const vk::Buffer& m_buf, vk::BufferBinding x, int rows) {
        auto msc = arena.scope();
        const vk::BufferBinding u = arena.alloc(std::size_t(rows) * d * sizeof(BF16));
        const vk::BufferBinding h1 = arena.alloc(std::size_t(rows) * mlp_h * sizeof(BF16));
        const vk::BufferBinding h_out = arena.alloc(std::size_t(rows) * d * sizeof(BF16));
        const auto ms = slice_f(m_buf, 3), mc = slice_f(m_buf, 4), mg = slice_f(m_buf, 5);
        ops.record_rmsnorm_bf16(ab, x, &ones_b, &ms, &mc, nullptr, nullptr, u, rows, d, cfg_.norm_eps);
        ab.barrier();
        br.fc1.record(ab, ops, u, h1, rows, &arena);
        if (cfg_.mlp_kind == MlpKind::swiglu) {
          const vk::BufferBinding hg = arena.alloc(std::size_t(rows) * mlp_h * sizeof(BF16));
          br.fc1_gate.record(ab, ops, u, hg, rows, &arena);
          ab.barrier();
          ops.record_silu_bf16(ab, hg, &h1, std::size_t(rows) * mlp_h);
          ab.barrier();
          br.fc2.record(ab, ops, hg, h_out, rows, &arena);
        } else {
          ab.barrier();
          ops.record_gelu_tanh_bf16(ab, h1, std::size_t(rows) * mlp_h);
          ab.barrier();
          br.fc2.record(ab, ops, h1, h_out, rows, &arena);
        }
        ab.barrier();
        ops.record_gated_add_bf16(ab, x, h_out, mg, rows, d, false);
        ab.barrier();
      };

      run_mlp(bv, mv, vid, vid_rows);
      if (!is_final) run_mlp(bt, mt_ref, txt, txt_rows);
      ab.submit();
    }
  }

  vk::Buffer d_out_bf16(ctx, std::size_t(vid_rows) * cfg_.vid_out_rows * sizeof(BF16), vk::MemoryUsage::device_local);
  {
    auto sc = arena.scope();
    vk::BufferBinding src = vid;
    vk::Buffer d_sh, d_sc;
    if (vid_out_norm_.valid()) {
      std::vector<BF16> os(d), oc(d);
      vid_out_shift_.download(ctx, os.data(), os.size() * 2);
      vid_out_scale_.download(ctx, oc.data(), oc.size() * 2);
      std::vector<float> shf(d), scf(d);
      for (int c = 0; c < d; ++c) {
        shf[std::size_t(c)] = host_dtype::bf16_to_float(emb6_h[std::size_t(c)]) + host_dtype::bf16_to_float(os[std::size_t(c)]);
        scf[std::size_t(c)] = host_dtype::bf16_to_float(emb6_h[std::size_t(d + c)]) + host_dtype::bf16_to_float(oc[std::size_t(c)]);
      }
      d_sh = vk_nn::upload_f32_vec(ctx, shf);
      d_sc = vk_nn::upload_f32_vec(ctx, scf);
    }
    vk::Batch batch(ctx);
    if (vid_out_norm_.valid()) {
      const vk::BufferBinding norm_out = arena.alloc(std::size_t(vid_rows) * d * sizeof(BF16));
      const auto nw = vk_ops::whole(vid_out_norm_), shb = vk_ops::whole(d_sh), scb = vk_ops::whole(d_sc);
      ops.record_rmsnorm_bf16(batch, vid, &nw, &shb, &scb, nullptr, nullptr, norm_out, vid_rows, d, cfg_.norm_eps);
      batch.barrier();
      src = norm_out;
    }
    vid_out_.record(batch, ops, src, vk_ops::whole(d_out_bf16), vid_rows, &arena);
    batch.submit();
  }

  std::vector<BF16> out_bf16(std::size_t(vid_rows) * cfg_.vid_out_rows);
  d_out_bf16.download(ctx, out_bf16.data(), out_bf16.size() * 2);
  std::vector<float> out_f32(out_bf16.size());
  for (std::size_t i = 0; i < out_bf16.size(); ++i) out_f32[i] = host_dtype::bf16_to_float(out_bf16[i]);
  return out_f32;
}

}
