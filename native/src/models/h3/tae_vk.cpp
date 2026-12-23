#include "models/h3/tae_vk.h"
#include "models/h3/tae_common.h"

#include "core/dtype.h"
#include "core/safetensors.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::tae_vk {
namespace {

using namespace tela::tae_detail;

std::vector<BF16> read_weight_bf16(const Safetensors& st, const std::string& name, int k, int c, int r, int s) {
  const TensorView& v = st.at(name);
  if (v.dtype == Dtype::i8) {
    expect_tensor(st, name, Dtype::i8, {k, c, r, s});
    const std::string scale_name = name + "_scale";
    if (!st.has(scale_name)) {
      throw std::runtime_error("tae_vk: INT8 weight '" + name + "' is missing scale tensor '" + scale_name + "'");
    }
    const TensorView& sv = expect_tensor(st, scale_name, Dtype::f32, {k});
    const std::size_t row_elems = std::size_t(c) * std::size_t(r) * std::size_t(s);
    const std::size_t total_elems = std::size_t(k) * row_elems;
    if (v.bytes != total_elems || sv.bytes != std::size_t(k) * sizeof(float)) {
      throw std::runtime_error("tae_vk: INT8 weight/scale byte size mismatch for '" + name + "'");
    }
    std::vector<float> scales(static_cast<std::size_t>(k));
    std::memcpy(scales.data(), sv.data, scales.size() * sizeof(float));
    for (float sc : scales) {
      if (!std::isfinite(sc)) throw std::runtime_error("tae_vk: non-finite scale in '" + scale_name + "'");
    }
    const auto* q = reinterpret_cast<const std::int8_t*>(v.data);
    std::vector<BF16> out(total_elems);
    for (int o = 0; o < k; ++o) {
      const float sc = scales[std::size_t(o)];
      const std::size_t base = std::size_t(o) * row_elems;
      for (std::size_t i = 0; i < row_elems; ++i) {
        out[base + i] = host_dtype::float_to_bf16(float(q[base + i]) * sc);
      }
    }
    return out;
  }
  expect_float(st, name, {k, c, r, s});
  return read_as<BF16>(st, name);
}

vk::Buffer upload_bf16_vec_padded(vk::Context& ctx, const std::vector<BF16>& v) {
  const std::size_t padded = (v.size() + 1u) & ~std::size_t(1u);
  std::vector<BF16> buf_data(padded, BF16{0});
  std::copy(v.begin(), v.end(), buf_data.begin());
  vk::Buffer b(ctx, padded * sizeof(BF16), vk::MemoryUsage::device_local);
  if (!buf_data.empty()) b.upload(ctx, buf_data.data(), buf_data.size() * sizeof(BF16));
  return b;
}

ConvW load_conv(vk::Context& ctx, const Safetensors& st, const std::string& w_name, const std::string& b_name, int k,
                int c, int r, int s) {
  ConvW cw;
  cw.k = k;
  cw.c = c;
  cw.r = r;
  cw.s = s;
  cw.w = upload_bf16_vec_padded(ctx, read_weight_bf16(st, w_name, k, c, r, s));
  if (!b_name.empty()) {
    expect_float(st, b_name, {k});
    cw.b = upload_bf16_vec_padded(ctx, read_as<BF16>(st, b_name));
  }
  return cw;
}

}

bool Decoder::is_taeh3_file(const std::filesystem::path& path) {
  std::error_code ec;
  if (path.empty() || !std::filesystem::is_regular_file(path, ec) || ec) return false;
  try {
    const Safetensors st(path);
    return is_valid_tae_weight(st, "decoder.1.weight", 256, k_latent_c) &&
           is_valid_tae_weight(st, "decoder.22.weight", k_head_raw_c, 64) &&
           is_valid_tae_weight(st, "decoder.13.conv.weight", 256, 128);
  } catch (const std::exception&) {
    return false;
  }
}

Decoder Decoder::load(vk::Context& ctx, const std::filesystem::path& checkpoint) {
  const Safetensors st(checkpoint);
  Decoder d;
  auto up = ctx.batch_uploads();
  d.stem_ = load_conv(ctx, st, "decoder.1.weight", "decoder.1.bias", k_stage_c[0], k_latent_c, 3, 3);
  constexpr std::array<int, k_stages> k_block_base = {3, 9, 15};
  constexpr std::array<int, k_stages> k_tgrow_idx = {7, 13, 19};
  constexpr std::array<int, k_stages> k_down_idx = {8, 14, 20};
  for (int s = 0; s < k_stages; ++s) {
    const int c = k_stage_c[s];
    for (int b = 0; b < k_blocks_per_stage; ++b) {
      const std::string pfx = "decoder." + std::to_string(k_block_base[s] + b) + ".conv.";
      d.stages_[s].blocks[b].conv0 = load_conv(ctx, st, pfx + "0.weight", pfx + "0.bias", c, c * 2, 3, 3);
      d.stages_[s].blocks[b].conv2 = load_conv(ctx, st, pfx + "2.weight", pfx + "2.bias", c, c, 3, 3);
      d.stages_[s].blocks[b].conv4 = load_conv(ctx, st, pfx + "4.weight", pfx + "4.bias", c, c, 3, 3);
    }
    const int st_t = k_tgrow_stride[s];
    const std::string tgk = "decoder." + std::to_string(k_tgrow_idx[s]) + ".conv.weight";
    const std::vector<BF16> full_tg = read_weight_bf16(st, tgk, c * st_t, c, 1, 1);
    if (st_t > 1) {
      const std::size_t slice_elems = std::size_t(c) * std::size_t(c);
      const std::size_t offset = std::size_t(st_t - 1) * slice_elems;
      std::vector<BF16> last_slice(full_tg.begin() + std::ptrdiff_t(offset), full_tg.end());
      d.stages_[s].tgrow_1x = ConvW{c, c, 1, 1, upload_bf16_vec_padded(ctx, last_slice), {}};
      d.stages_[s].tgrow_2x = ConvW{c * st_t, c, 1, 1, upload_bf16_vec_padded(ctx, full_tg), {}};
      d.stages_[s].has_tgrow_2x = true;
    } else {
      d.stages_[s].tgrow_1x = ConvW{c, c, 1, 1, upload_bf16_vec_padded(ctx, full_tg), {}};
    }
    d.stages_[s].down = load_conv(ctx, st, "decoder." + std::to_string(k_down_idx[s]) + ".weight", "", k_stage_out_c[s],
                                  c, 3, 3);
  }
  d.head_ = load_conv(ctx, st, "decoder.22.weight", "decoder.22.bias", k_head_raw_c, k_stage_out_c[k_stages - 1], 3, 3);
  return d;
}

VideoResult Decoder::decode_video(vk::Context& ctx, vk_ops::Kernels& ops, const float* denoised_cfhw, int video_t,
                                  int h_lat, int w_lat, float target_fps) const {
  if (!denoised_cfhw || video_t <= 0 || h_lat <= 0 || w_lat <= 0) {
    throw std::invalid_argument("tae_vk::Decoder::decode_video: invalid arguments");
  }
  const TemporalPlan plan = plan_temporal(video_t, target_fps);
  const int out_w = w_lat * 16;
  const int out_h = h_lat * 16;
  const int total_keep = static_cast<int>(plan.kept_raw.size());
  const std::size_t frame_pixels = std::size_t(out_h) * std::size_t(out_w);
  const std::size_t frame_rgb_bytes = frame_pixels * 3u;
  const std::size_t frame_rgba_bytes = frame_pixels * sizeof(std::uint32_t);

  VideoResult res;
  res.frame_count = total_keep;
  res.width = out_w;
  res.height = out_h;
  res.fps = plan.out_fps;
  res.rgb.resize(std::size_t(total_keep) * frame_rgb_bytes);

  const int chunk_b = std::min(video_t, 5);
  const bool need_carry = chunk_b < video_t;

  std::array<std::array<vk::Buffer, k_blocks_per_stage>, k_stages> carry;
  std::array<std::array<bool, k_blocks_per_stage>, k_stages> has_carry{};
  if (need_carry) {
    for (int s = 0; s < k_stages; ++s) {
      const std::size_t bytes = std::size_t(k_stage_c[s]) * (h_lat << s) * (w_lat << s) * sizeof(float);
      for (int b = 0; b < k_blocks_per_stage; ++b) {
        carry[s][b] = vk::Buffer(ctx, bytes, vk::MemoryUsage::device_local);
      }
    }
  }

  std::size_t max_b = 0u;
  std::size_t max_slot = 0u;
  std::size_t max_aux = 0u;
  std::size_t max_cat = 0u;
  int sim_bt = chunk_b;
  for (int s = 0; s < k_stages; ++s) {
    const int sh = h_lat << s;
    const int sw = w_lat << s;
    const int c = k_stage_c[s];
    const std::size_t batch_bytes = std::size_t(sim_bt) * c * sh * sw * sizeof(float);
    max_b = std::max(max_b, batch_bytes);
    max_slot = std::max(max_slot, batch_bytes);
    max_aux = std::max(max_aux, batch_bytes);
    max_cat = std::max(max_cat, batch_bytes * 2u);
    if (s + 1 < k_stages) {
      const int ts = (s == 1) ? plan.s1_stride : 1;
      const int nxt_bt = sim_bt * ts;
      const int nh = sh * 2, nw = sw * 2;
      const std::size_t tg_bytes = std::size_t(nxt_bt) * c * sh * sw * sizeof(float);
      const std::size_t up_bytes = std::size_t(nxt_bt) * c * nh * nw * sizeof(float);
      const std::size_t down_bytes = std::size_t(nxt_bt) * k_stage_out_c[s] * nh * nw * sizeof(float);
      max_aux = std::max(max_aux, tg_bytes);
      max_slot = std::max(max_slot, std::max(up_bytes, down_bytes));
      sim_bt = nxt_bt;
    }
  }
  const int s2 = k_stages - 1;
  const int s2h = h_lat << s2;
  const int s2w = w_lat << s2;
  const int s2c = k_stage_c[s2];
  const int oh = s2h * 2;
  const int ow = s2w * 2;
  const int oc = k_stage_out_c[s2];
  const int ts2 = plan.s2_stride;
  const std::size_t tg2_bytes = std::size_t(sim_bt) * ts2 * s2c * s2h * s2w * sizeof(float);
  max_cat = std::max(max_cat, tg2_bytes);
  const int max_chunk_keep = std::max(1, chunk_b * plan.t_upscale);
  const int sub_cap = std::min(max_chunk_keep, 4);
  const std::size_t tg_frame_bytes = std::size_t(s2c) * s2h * s2w * sizeof(float);
  const std::size_t gathered_bytes = std::size_t(sub_cap) * tg_frame_bytes;
  const std::size_t up2_bytes = std::size_t(sub_cap) * s2c * oh * ow * sizeof(float);
  const std::size_t dout_bytes = std::size_t(sub_cap) * oc * oh * ow * sizeof(float);
  const std::size_t hout_bytes = std::size_t(sub_cap) * k_head_raw_c * oh * ow * sizeof(float);
  max_slot = std::max({max_slot, gathered_bytes, up2_bytes, dout_bytes, hout_bytes});
  max_aux = std::max({max_aux, gathered_bytes, dout_bytes});

  const std::size_t align = std::max<std::size_t>(ctx.info().min_storage_buffer_align, 256u);
  auto align_up = [&](std::size_t n) { return (n + align - 1u) & ~(align - 1u); };
  const std::size_t arena_bytes =
      align_up(max_slot) * 2u + align_up(max_aux) + align_up(max_cat) + align * 8u;

  const std::size_t hw_lat = std::size_t(h_lat) * std::size_t(w_lat);
  vk::Buffer d_in(ctx, std::size_t(chunk_b) * k_latent_c * hw_lat * sizeof(float), vk::MemoryUsage::device_local);
  vk::Buffer d_rgba(ctx, std::size_t(max_chunk_keep) * frame_rgba_bytes, vk::MemoryUsage::device_local);
  vk::Arena arena(ctx, arena_bytes, vk::MemoryUsage::device_local);
  vk::BufferBinding slot_cur = arena.alloc(max_slot);
  vk::BufferBinding slot_tmp = arena.alloc(max_slot);
  const vk::BufferBinding slot_aux = arena.alloc(max_aux);
  const vk::BufferBinding slot_cat = arena.alloc(max_cat);

  auto run_c2 = [&](vk::Batch& batch, const vk::BufferBinding& in, const ConvW& cw, const vk::BufferBinding& out,
                    int frames, int h, int w, int pad, bool relu, bool add_out) {
    const auto bb = vk_ops::whole(cw.b);
    ops.record_conv2d(batch, vk_ops::slice(in, 0u, std::size_t(frames) * cw.c * h * w * sizeof(float)),
                      vk_ops::whole(cw.w), cw.b.valid() ? &bb : nullptr,
                      vk_ops::slice(out, 0u, std::size_t(frames) * cw.k * h * w * sizeof(float)),
                      {frames, cw.c, h, w, cw.k, cw.r, cw.s, 1, pad, false, relu, add_out});
  };

  const std::size_t c_stride = std::size_t(video_t) * hw_lat;
  std::size_t keep_cursor = 0;
  int out_frame_off = 0;
  std::vector<float> z_nchw;
  std::vector<std::uint32_t> rgba_host;

  for (int t0 = 0; t0 < video_t; t0 += chunk_b) {
    const int bt = std::min(chunk_b, video_t - t0);
    const int raw_lo = t0 * plan.t_upscale;
    const int raw_hi = (t0 + bt) * plan.t_upscale;
    std::vector<int> local_keep;
    while (keep_cursor < plan.kept_raw.size() && plan.kept_raw[keep_cursor] < raw_hi) {
      if (plan.kept_raw[keep_cursor] >= raw_lo) local_keep.push_back(plan.kept_raw[keep_cursor] - raw_lo);
      ++keep_cursor;
    }

    z_nchw.resize(std::size_t(bt) * k_latent_c * hw_lat);
    for (int f = 0; f < bt; ++f) {
      for (int c = 0; c < k_latent_c; ++c) {
        const float* src = denoised_cfhw + std::size_t(c) * c_stride + std::size_t(t0 + f) * hw_lat;
        float* dst = z_nchw.data() + (std::size_t(f) * k_latent_c + std::size_t(c)) * hw_lat;
        for (std::size_t i = 0; i < hw_lat; ++i) dst[i] = std::tanh(src[i] / 3.0f) * 3.0f;
      }
    }
    d_in.upload(ctx, z_nchw.data(), z_nchw.size() * sizeof(float));

    const int n_keep = static_cast<int>(local_keep.size());
    {
      vk::Batch b(ctx);
      run_c2(b, vk_ops::whole(d_in), stem_, slot_cur, bt, h_lat, w_lat, 1, true, false);

      int cur_bt = bt;
      for (int s = 0; s < k_stages; ++s) {
        const int sh = h_lat << s;
        const int sw = w_lat << s;
        const int c = k_stage_c[s];
        const std::size_t frame_bytes = std::size_t(c) * sh * sw * sizeof(float);
        const std::size_t batch_bytes = std::size_t(cur_bt) * frame_bytes;

        for (int bi = 0; bi < k_blocks_per_stage; ++bi) {
          const auto& mb = stages_[s].blocks[bi];
          b.compute_to_transfer_barrier();
          for (int f = 0; f < cur_bt; ++f) {
            const std::size_t src_off = std::size_t(f) * frame_bytes;
            const std::size_t dst_cur_off = std::size_t(f) * 2u * frame_bytes;
            const std::size_t dst_mem_off = dst_cur_off + frame_bytes;
            b.copy_buffer_raw(vk_ops::slice(slot_cur, src_off, frame_bytes),
                              vk_ops::slice(slot_cat, dst_cur_off, frame_bytes), frame_bytes);
            if (f > 0) {
              b.copy_buffer_raw(vk_ops::slice(slot_cur, std::size_t(f - 1) * frame_bytes, frame_bytes),
                                vk_ops::slice(slot_cat, dst_mem_off, frame_bytes), frame_bytes);
            } else if (has_carry[s][bi]) {
              b.copy_buffer_raw({&carry[s][bi], 0, frame_bytes}, vk_ops::slice(slot_cat, dst_mem_off, frame_bytes),
                                frame_bytes);
            } else {
              b.fill_zero(vk_ops::slice(slot_cat, dst_mem_off, frame_bytes), frame_bytes);
            }
          }
          b.transfer_to_compute_barrier();
          run_c2(b, slot_cat, mb.conv0, slot_tmp, cur_bt, sh, sw, 1, true, false);
          b.barrier();
          run_c2(b, slot_tmp, mb.conv2, slot_aux, cur_bt, sh, sw, 1, true, false);
          b.compute_to_transfer_barrier();
          b.copy_buffer_raw(vk_ops::slice(slot_cur, 0u, batch_bytes), vk_ops::slice(slot_tmp, 0u, batch_bytes),
                            batch_bytes);
          if (need_carry && t0 + bt < video_t) {
            b.copy_buffer_raw(vk_ops::slice(slot_cur, std::size_t(cur_bt - 1) * frame_bytes, frame_bytes),
                              {&carry[s][bi], 0, frame_bytes}, frame_bytes);
            has_carry[s][bi] = true;
          }
          b.transfer_to_compute_barrier();
          run_c2(b, slot_aux, mb.conv4, slot_tmp, cur_bt, sh, sw, 1, true, true);
          std::swap(slot_cur, slot_tmp);
        }

        if (s + 1 < k_stages) {
          const int ts = (s == 1) ? plan.s1_stride : 1;
          const ConvW& tgw = (ts == 2 && stages_[s].has_tgrow_2x) ? stages_[s].tgrow_2x : stages_[s].tgrow_1x;
          const int nxt_bt = cur_bt * ts;
          const int nh = sh * 2, nw = sw * 2;
          b.barrier();
          run_c2(b, slot_cur, tgw, slot_aux, cur_bt, sh, sw, 0, false, false);
          b.barrier();
          ops.record_upsample2x(b, vk_ops::slice(slot_aux, 0u, std::size_t(nxt_bt) * c * sh * sw * sizeof(float)),
                                vk_ops::slice(slot_tmp, 0u, std::size_t(nxt_bt) * c * nh * nw * sizeof(float)), nxt_bt,
                                c, sh, sw);
          b.barrier();
          run_c2(b, slot_tmp, stages_[s].down, slot_cur, nxt_bt, nh, nw, 1, false, false);
          cur_bt = nxt_bt;
        }
      }

      if (n_keep > 0) {
        const ConvW& tgw2 = (ts2 == 2 && stages_[s2].has_tgrow_2x) ? stages_[s2].tgrow_2x : stages_[s2].tgrow_1x;
        b.barrier();
        run_c2(b, slot_cur, tgw2, slot_cat, cur_bt, s2h, s2w, 0, false, false);

        for (int f0 = 0; f0 < n_keep; f0 += sub_cap) {
          const int sub_n = std::min(sub_cap, n_keep - f0);
          b.compute_to_transfer_barrier();
          for (int i = 0; i < sub_n; ++i) {
            const int raw_idx = local_keep[std::size_t(f0 + i)];
            b.copy_buffer_raw(vk_ops::slice(slot_cat, std::size_t(raw_idx) * tg_frame_bytes, tg_frame_bytes),
                              vk_ops::slice(slot_cur, std::size_t(i) * tg_frame_bytes, tg_frame_bytes),
                              tg_frame_bytes);
          }
          b.transfer_to_compute_barrier();
          ops.record_upsample2x(b, vk_ops::slice(slot_cur, 0u, std::size_t(sub_n) * tg_frame_bytes),
                                vk_ops::slice(slot_tmp, 0u, std::size_t(sub_n) * s2c * oh * ow * sizeof(float)), sub_n,
                                s2c, s2h, s2w);
          b.barrier();
          const auto bb_d = vk_ops::whole(stages_[s2].down.b);
          ops.record_conv2d(b, vk_ops::slice(slot_tmp, 0u, std::size_t(sub_n) * s2c * oh * ow * sizeof(float)),
                            vk_ops::whole(stages_[s2].down.w), stages_[s2].down.b.valid() ? &bb_d : nullptr,
                            vk_ops::slice(slot_aux, 0u, std::size_t(sub_n) * oc * oh * ow * sizeof(float)),
                            {sub_n, s2c, oh, ow, oc, 3, 3, 1, 1, false, true, false});
          b.barrier();
          const auto bb_h = vk_ops::whole(head_.b);
          ops.record_conv2d(b, vk_ops::slice(slot_aux, 0u, std::size_t(sub_n) * oc * oh * ow * sizeof(float)),
                            vk_ops::whole(head_.w), head_.b.valid() ? &bb_h : nullptr,
                            vk_ops::slice(slot_tmp, 0u, std::size_t(sub_n) * k_head_raw_c * oh * ow * sizeof(float)),
                            {sub_n, oc, oh, ow, k_head_raw_c, 3, 3, 1, 1, false, false, false});
          b.barrier();
          ops.record_latent_to_rgba(
              b, vk_ops::slice(slot_tmp, 0u, std::size_t(sub_n) * k_head_raw_c * oh * ow * sizeof(float)),
              {&d_rgba, std::size_t(f0) * frame_rgba_bytes, std::size_t(sub_n) * frame_rgba_bytes}, sub_n, out_h, out_w,
              2);
        }
      }
      b.submit();
    }

    if (n_keep > 0) {
      rgba_host.resize(std::size_t(n_keep) * frame_pixels);
      d_rgba.download(ctx, rgba_host.data(), rgba_host.size() * sizeof(std::uint32_t));
      for (int fi = 0; fi < n_keep; ++fi) {
        const std::uint32_t* src = rgba_host.data() + std::size_t(fi) * frame_pixels;
        std::uint8_t* dst = res.rgb.data() + std::size_t(out_frame_off + fi) * frame_rgb_bytes;
        for (std::size_t p = 0; p < frame_pixels; ++p) {
          const std::uint32_t px = src[p];
          dst[p * 3u + 0u] = static_cast<std::uint8_t>(px & 0xFFu);
          dst[p * 3u + 1u] = static_cast<std::uint8_t>((px >> 8u) & 0xFFu);
          dst[p * 3u + 2u] = static_cast<std::uint8_t>((px >> 16u) & 0xFFu);
        }
      }
      out_frame_off += n_keep;
    }
  }
  return res;
}

}
