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

vk::Buffer upload_packed_bf16(vk::Context& ctx, const Safetensors& st, std::initializer_list<std::string> keys) {
  std::vector<BF16> packed;
  for (const auto& k : keys) {
    const auto v = read_as<float>(st, k);
    packed.reserve(packed.size() + v.size());
    for (float f : v) packed.push_back(host_dtype::float_to_bf16(f));
  }
  vk::Buffer buf(ctx, packed.size() * sizeof(BF16), vk::MemoryUsage::device_local);
  buf.upload(ctx, packed.data(), packed.size() * sizeof(BF16));
  return buf;
}

Branch load_branch(vk::Context& ctx, const Safetensors& st, const std::string& bp, const char* branch, bool skip_mlp,
                   MlpKind mlp_kind, vk_nn::WeightFormat fmt, const vk_lora::Stack* lora = nullptr) {
  Branch br;
  const std::string ap = bp + "ada." + branch + ".";
  br.ada6 = upload_packed_bf16(ctx, st,
                               {ap + "attn_shift", ap + "attn_scale", ap + "attn_gate", ap + "mlp_shift",
                                ap + "mlp_scale", ap + "mlp_gate"});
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
  auto up = ctx.batch_uploads();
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
    m.vid_out_ada2_ = upload_packed_bf16(ctx, st, {pfx + "vid_out_ada.out_shift", pfx + "vid_out_ada.out_scale"});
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

  const std::vector<BF16> vid_bf16 = to_bf16(vid_patch_in);
  const std::vector<BF16> tsin_bf16 = to_bf16(sinusoidal_256(cfg_.sinusoidal_dim, timestep));
  const std::size_t vid_in_bytes = vid_bf16.size() * sizeof(BF16);
  const std::size_t tsin_bytes = tsin_bf16.size() * sizeof(BF16);
  const std::size_t out_bytes = std::size_t(vid_rows) * cfg_.vid_out_rows * sizeof(BF16);
  ensure_buf(ws.d_vid_in, vid_in_bytes);
  ensure_buf(ws.d_tsin, tsin_bytes);
  ensure_buf(ws.d_out, out_bytes);

  const bool rope_hit = ws.d_rope.valid() && ws.rope_t == t_lat && ws.rope_hp == hp && ws.rope_wp == wp &&
                        ws.rope_txt == txt_rows;
  {
    auto up = ctx.batch_uploads();
    ws.d_vid_in.upload(ctx, vid_bf16.data(), vid_in_bytes);
    ws.d_tsin.upload(ctx, tsin_bf16.data(), tsin_bytes);
    if (!rope_hit) {
      ws.d_rope = vk_nn::upload_f32_vec(ctx, build_seedvr2_rope(t_lat, hp, wp, txt_rows, cfg_.head_dim, rope_freqs_));
      ws.rope_t = t_lat;
      ws.rope_hp = hp;
      ws.rope_wp = wp;
      ws.rope_txt = txt_rows;
    }
  }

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
  const std::size_t mh_b = round_up(std::size_t(std::max(vid_rows, txt_rows)) * mlp_h * sizeof(BF16), al);
  const std::size_t mod6_b = round_up(std::size_t(6) * d * sizeof(BF16), al);
  const std::size_t attn_peak = vr_b * 4u + tr_b * 5u + all_b * 4u;
  const std::size_t mlp_peak = std::max(vr_b, tr_b) * 2u + mh_b * 2u;
  const std::size_t scratch_b = vr_b + tr_b + mod6_b * 3u + std::max(attn_peak, mlp_peak) + lora_ws +
                                round_up(std::size_t(vid_rows) * cfg_.vid_out_rows * sizeof(BF16), al) + al * 32u;
  if (ws.arena_cap < scratch_b) {
    ws.arena = vk::Arena(ctx, scratch_b, vk::MemoryUsage::device_local);
    ws.arena_cap = scratch_b;
  }
  vk::Arena& arena = ws.arena;
  arena.rewind(0);

  const vk::BufferBinding vid_in_b{&ws.d_vid_in, 0u, vid_in_bytes};
  const vk::BufferBinding tsin_b{&ws.d_tsin, 0u, tsin_bytes};
  const vk::BufferBinding out_b{&ws.d_out, 0u, out_bytes};
  const vk::BufferBinding rope_b = vk_ops::whole(ws.d_rope);
  const vk::BufferBinding vid = arena.alloc(std::size_t(vid_rows) * d * sizeof(BF16));
  const vk::BufferBinding txt = arena.alloc(std::size_t(txt_rows) * d * sizeof(BF16));
  const vk::BufferBinding emb6 = arena.alloc(std::size_t(6) * d * sizeof(BF16));
  const vk::BufferBinding ones_b = vk_ops::whole(ones_bf16_);
  const std::size_t vid_b = std::size_t(vid_rows) * d * sizeof(BF16);
  const std::size_t txt_b = std::size_t(txt_rows) * d * sizeof(BF16);

  vk::Buffer& cached_txt = negative ? ws.d_txt_neg : ws.d_txt_pos;
  const bool txt_hit = cached_txt.valid() && cached_txt.size_bytes() == txt_b;
  if (!txt_hit) cached_txt = vk::Buffer(ctx, txt_b, vk::MemoryUsage::device_local);

  {
    vk::Batch b(ctx);

    {
      auto sc = arena.scope();
      const vk::BufferBinding e1 = arena.alloc(std::size_t(d) * sizeof(BF16));
      const vk::BufferBinding e2 = arena.alloc(std::size_t(d) * sizeof(BF16));
      emb_in_.record(b, ops, tsin_b, e1, 1, &arena);
      b.barrier();
      ops.record_silu_bf16(b, e1, nullptr, std::size_t(d));
      b.barrier();
      emb_hid_.record(b, ops, e1, e2, 1, &arena);
      b.barrier();
      ops.record_silu_bf16(b, e2, nullptr, std::size_t(d));
      b.barrier();
      emb_out_.record(b, ops, e2, emb6, 1, &arena);

      vid_in_.record(b, ops, vid_in_b, vid, vid_rows, &arena);
      if (txt_hit) {
        b.copy_buffer(vk_ops::whole(cached_txt), txt, txt_b);
      } else {
        txt_in_.record(b, ops, vk_ops::whole(negative ? neg_cond_ : pos_cond_), txt, txt_rows, &arena);
        b.barrier();
        b.copy_buffer(txt, vk_ops::whole(cached_txt), txt_b);
      }
      b.barrier();
    }

    for (int i = 0; i < cfg_.depth; ++i) {
      const Block& blk = blocks_[std::size_t(i)];
      const Branch& bv = blk.vid;
      const Branch& bt = blk.shared ? blk.vid : blk.txt;
      const bool is_final = (i == cfg_.depth - 1);

      auto layer_sc = arena.scope();
      const vk::BufferBinding mv = arena.alloc(std::size_t(6) * d * sizeof(BF16));
      const vk::BufferBinding mt = blk.shared ? mv : arena.alloc(std::size_t(6) * d * sizeof(BF16));
      ops.record_add_slice_bf16(b, emb6, vk_ops::whole(bv.ada6), mv, {std::size_t(6) * d, 0u, 0u, 0u, 0u, 0u});
      if (!blk.shared) {
        ops.record_add_slice_bf16(b, emb6, vk_ops::whole(bt.ada6), mt, {std::size_t(6) * d, 0u, 0u, 0u, 0u, 0u});
      }
      b.barrier();

      {
        auto asc = arena.scope();
        const vk::BufferBinding vn = arena.alloc(vid_b);
        const vk::BufferBinding tn = arena.alloc(txt_b);
        const vk::BufferBinding vqkv = arena.alloc(std::size_t(vid_rows) * 3 * d * sizeof(BF16));
        const vk::BufferBinding tqkv = arena.alloc(std::size_t(txt_rows) * 3 * d * sizeof(BF16));
        const vk::BufferBinding q_all = arena.alloc(std::size_t(total_rows) * d * sizeof(BF16));
        const vk::BufferBinding k_all = arena.alloc(std::size_t(total_rows) * d * sizeof(BF16));
        const vk::BufferBinding v_all = arena.alloc(std::size_t(total_rows) * d * sizeof(BF16));
        const vk::BufferBinding a_all = arena.alloc(std::size_t(total_rows) * d * sizeof(BF16));

        ops.record_rmsnorm_bf16_slice(b, vid, &ones_b, &mv, &mv, nullptr, nullptr, vn,
                                      {vid_rows, d, cfg_.norm_eps, 0, 0, 0, d, 0, true});
        ops.record_rmsnorm_bf16_slice(b, txt, &ones_b, blk.last_vid_only ? nullptr : &mt,
                                      blk.last_vid_only ? nullptr : &mt, nullptr, nullptr, tn,
                                      {txt_rows, d, cfg_.norm_eps, 0, 0, 0, d, 0, true});
        b.barrier();
        bv.qkv.record(b, ops, vn, vqkv, vid_rows, &arena);
        bt.qkv.record(b, ops, tn, tqkv, txt_rows, &arena);
        b.barrier();

        const auto vnq = vk_ops::whole(bv.norm_q), vnk = vk_ops::whole(bv.norm_k);
        const auto tnq = vk_ops::whole(bt.norm_q), tnk = vk_ops::whole(bt.norm_k);
        vk_ops::QkvSplitParams vsp{};
        vsp.rows = vid_rows;
        vsp.heads = cfg_.heads;
        vsp.head_dim = cfg_.head_dim;
        vsp.rot_pairs = cfg_.head_dim / 2;
        vsp.eps = cfg_.norm_eps;
        vsp.qk_rmsnorm = true;
        vsp.apply_rope = true;
        vsp.dst_row_offset = 0;
        vsp.rope_row_offset = 0;
        vsp.rope_interleaved = true;
        ops.record_qkv_split_bf16(b, vqkv, &rope_b, q_all, k_all, v_all, vsp, &vnq, &vnk);

        vk_ops::QkvSplitParams tsp = vsp;
        tsp.rows = txt_rows;
        tsp.dst_row_offset = vid_rows;
        tsp.rope_row_offset = vid_rows;
        ops.record_qkv_split_bf16(b, tqkv, &rope_b, q_all, k_all, v_all, tsp, &tnq, &tnk);
        b.barrier();

        const vk_ops::AttnParams ap{total_rows, total_rows, cfg_.heads, cfg_.heads, cfg_.head_dim, 0.0f, false};
        if (spark && spark->enabled) ops.record_attn_spark_bf16(b, q_all, k_all, v_all, a_all, ap, *spark);
        else ops.record_attn_bf16(b, q_all, k_all, v_all, a_all, ap);
        b.barrier();

        const vk::BufferBinding va{a_all.buffer, a_all.offset, vid_b};
        bv.out.record(b, ops, va, vn, vid_rows, &arena);
        b.barrier();
        ops.record_gated_add_bf16_slice(b, vid, vn, mv, {vid_rows, d, false, true, 0, 0, 2 * d});

        if (!is_final) {
          if (((a_all.offset + vid_b) % al) == 0u) {
            bt.out.record(b, ops, {a_all.buffer, a_all.offset + vid_b, txt_b}, tn, txt_rows, &arena);
          } else {
            auto tsc = arena.scope();
            const vk::BufferBinding ta = arena.alloc(txt_b);
            b.copy_buffer({a_all.buffer, a_all.offset + vid_b, txt_b}, ta, txt_b);
            b.barrier();
            bt.out.record(b, ops, ta, tn, txt_rows, &arena);
          }
          b.barrier();
          ops.record_gated_add_bf16_slice(b, txt, tn, mt, {txt_rows, d, false, true, 0, 0, 2 * d});
        }
        b.barrier();
      }

      auto run_mlp = [&](const Branch& br, vk::BufferBinding m_buf, vk::BufferBinding x, int rows) {
        auto msc = arena.scope();
        const vk::BufferBinding u = arena.alloc(std::size_t(rows) * d * sizeof(BF16));
        const vk::BufferBinding h1 = arena.alloc(std::size_t(rows) * mlp_h * sizeof(BF16));
        const vk::BufferBinding h_out = arena.alloc(std::size_t(rows) * d * sizeof(BF16));
        ops.record_rmsnorm_bf16_slice(b, x, &ones_b, &m_buf, &m_buf, nullptr, nullptr, u,
                                      {rows, d, cfg_.norm_eps, 0, 0, 3 * d, 4 * d, 0, true});
        b.barrier();
        br.fc1.record(b, ops, u, h1, rows, &arena);
        if (cfg_.mlp_kind == MlpKind::swiglu) {
          const vk::BufferBinding hg = arena.alloc(std::size_t(rows) * mlp_h * sizeof(BF16));
          br.fc1_gate.record(b, ops, u, hg, rows, &arena);
          b.barrier();
          ops.record_silu_bf16(b, hg, &h1, std::size_t(rows) * mlp_h);
          b.barrier();
          br.fc2.record(b, ops, hg, h_out, rows, &arena);
        } else {
          b.barrier();
          ops.record_gelu_tanh_bf16(b, h1, std::size_t(rows) * mlp_h);
          b.barrier();
          br.fc2.record(b, ops, h1, h_out, rows, &arena);
        }
        b.barrier();
        ops.record_gated_add_bf16_slice(b, x, h_out, m_buf, {rows, d, false, true, 0, 0, 5 * d});
        b.barrier();
      };

      run_mlp(bv, mv, vid, vid_rows);
      if (!is_final) run_mlp(bt, mt, txt, txt_rows);
    }

    {
      auto sc = arena.scope();
      vk::BufferBinding src = vid;
      if (vid_out_norm_.valid()) {
        const vk::BufferBinding fmod2 = arena.alloc(std::size_t(2) * d * sizeof(BF16));
        const vk::BufferBinding norm_out = arena.alloc(vid_b);
        ops.record_add_slice_bf16(b, emb6, vk_ops::whole(vid_out_ada2_), fmod2, {std::size_t(2) * d, 0u, 0u, 0u, 0u, 0u});
        b.barrier();
        const auto nw = vk_ops::whole(vid_out_norm_);
        ops.record_rmsnorm_bf16_slice(b, vid, &nw, &fmod2, &fmod2, nullptr, nullptr, norm_out,
                                      {vid_rows, d, cfg_.norm_eps, 0, 0, 0, d, 0, true});
        b.barrier();
        src = norm_out;
      }
      vid_out_.record(b, ops, src, out_b, vid_rows, &arena);
    }

    b.submit();
  }

  std::vector<BF16> out_bf16(std::size_t(vid_rows) * cfg_.vid_out_rows);
  ws.d_out.download(ctx, out_bf16.data(), out_bytes);
  std::vector<float> out_f32(out_bf16.size());
  for (std::size_t i = 0; i < out_bf16.size(); ++i) out_f32[i] = host_dtype::bf16_to_float(out_bf16[i]);
  return out_f32;
}

}
