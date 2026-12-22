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

std::uint8_t clamp_pixel_u8(float v) noexcept {
  const float c = std::clamp(v, 0.0f, 1.0f);
  return static_cast<std::uint8_t>(c * 255.0f + 0.5f);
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
  const std::size_t frame_rgb_bytes = std::size_t(out_h) * std::size_t(out_w) * 3u;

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

  auto run_c2 = [&](vk::Batch& batch, const vk::Buffer& in, const ConvW& cw, const vk::Buffer& out, int frames, int h,
                    int w, int pad, bool relu, bool add_out) {
    const auto bb = vk_ops::whole(cw.b);
    ops.record_conv2d(batch, vk_ops::whole(in), vk_ops::whole(cw.w), cw.b.valid() ? &bb : nullptr, vk_ops::whole(out),
                      {frames, cw.c, h, w, cw.k, cw.r, cw.s, 1, pad, false, relu, add_out});
  };

  const std::size_t hw_lat = std::size_t(h_lat) * std::size_t(w_lat);
  const std::size_t c_stride = std::size_t(video_t) * hw_lat;
  std::size_t keep_cursor = 0;
  int out_frame_off = 0;

  for (int t0 = 0; t0 < video_t; t0 += chunk_b) {
    const int bt = std::min(chunk_b, video_t - t0);
    const int raw_lo = t0 * plan.t_upscale;
    const int raw_hi = (t0 + bt) * plan.t_upscale;
    std::vector<int> local_keep;
    while (keep_cursor < plan.kept_raw.size() && plan.kept_raw[keep_cursor] < raw_hi) {
      if (plan.kept_raw[keep_cursor] >= raw_lo) local_keep.push_back(plan.kept_raw[keep_cursor] - raw_lo);
      ++keep_cursor;
    }

    std::vector<float> z_nchw(std::size_t(bt) * k_latent_c * hw_lat);
    for (int f = 0; f < bt; ++f) {
      for (int c = 0; c < k_latent_c; ++c) {
        const float* src = denoised_cfhw + std::size_t(c) * c_stride + std::size_t(t0 + f) * hw_lat;
        float* dst = z_nchw.data() + (std::size_t(f) * k_latent_c + std::size_t(c)) * hw_lat;
        for (std::size_t i = 0; i < hw_lat; ++i) dst[i] = std::tanh(src[i] / 3.0f) * 3.0f;
      }
    }

    vk::Buffer d_in(ctx, z_nchw.size() * sizeof(float), vk::MemoryUsage::device_local);
    d_in.upload(ctx, z_nchw.data(), z_nchw.size() * sizeof(float));
    vk::Buffer cur(ctx, std::size_t(bt) * k_stage_c[0] * hw_lat * sizeof(float), vk::MemoryUsage::device_local);
    {
      vk::Batch b(ctx);
      run_c2(b, d_in, stem_, cur, bt, h_lat, w_lat, 1, true, false);
      b.submit();
    }

    int cur_bt = bt;
    for (int s = 0; s < k_stages; ++s) {
      const int sh = h_lat << s;
      const int sw = w_lat << s;
      const int c = k_stage_c[s];
      const std::size_t frame_bytes = std::size_t(c) * sh * sw * sizeof(float);
      const std::size_t batch_bytes = std::size_t(cur_bt) * frame_bytes;

      vk::Buffer cat(ctx, batch_bytes * 2u, vk::MemoryUsage::device_local);
      vk::Buffer tmp(ctx, batch_bytes, vk::MemoryUsage::device_local);
      vk::Buffer next_cur(ctx, batch_bytes, vk::MemoryUsage::device_local);
      vk::Buffer zero_frame(ctx, frame_bytes, vk::MemoryUsage::device_local);
      zero_frame.fill_zero(ctx);

      for (int bi = 0; bi < k_blocks_per_stage; ++bi) {
        const auto& mb = stages_[s].blocks[bi];
        vk::Batch b(ctx);
        for (int f = 0; f < cur_bt; ++f) {
          const std::size_t src_off = std::size_t(f) * frame_bytes;
          const std::size_t dst_cur_off = std::size_t(f) * 2u * frame_bytes;
          const std::size_t dst_mem_off = dst_cur_off + frame_bytes;
          b.copy_buffer({&cur, src_off, frame_bytes}, {&cat, dst_cur_off, frame_bytes}, frame_bytes);
          if (f > 0) {
            b.copy_buffer({&cur, std::size_t(f - 1) * frame_bytes, frame_bytes}, {&cat, dst_mem_off, frame_bytes},
                          frame_bytes);
          } else if (has_carry[s][bi]) {
            b.copy_buffer({&carry[s][bi], 0, frame_bytes}, {&cat, dst_mem_off, frame_bytes}, frame_bytes);
          } else {
            b.copy_buffer({&zero_frame, 0, frame_bytes}, {&cat, dst_mem_off, frame_bytes}, frame_bytes);
          }
        }
        b.barrier();
        run_c2(b, cat, mb.conv0, tmp, cur_bt, sh, sw, 1, true, false);
        b.barrier();
        run_c2(b, tmp, mb.conv2, next_cur, cur_bt, sh, sw, 1, true, false);
        b.barrier();
        b.copy_buffer(vk_ops::whole(cur), vk_ops::whole(tmp), batch_bytes);
        b.barrier();
        run_c2(b, next_cur, mb.conv4, tmp, cur_bt, sh, sw, 1, true, true);
        if (need_carry && t0 + bt < video_t) {
          b.barrier();
          b.copy_buffer({&cur, std::size_t(cur_bt - 1) * frame_bytes, frame_bytes}, {&carry[s][bi], 0, frame_bytes},
                        frame_bytes);
          has_carry[s][bi] = true;
        }
        b.submit();
        std::swap(cur, tmp);
      }

      if (s + 1 < k_stages) {
        const int ts = (s == 1) ? plan.s1_stride : 1;
        const ConvW& tgw = (ts == 2 && stages_[s].has_tgrow_2x) ? stages_[s].tgrow_2x : stages_[s].tgrow_1x;
        const int nxt_bt = cur_bt * ts;
        const int nh = sh * 2, nw = sw * 2;
        vk::Buffer tg(ctx, std::size_t(nxt_bt) * c * sh * sw * sizeof(float), vk::MemoryUsage::device_local);
        vk::Buffer up(ctx, std::size_t(nxt_bt) * c * nh * nw * sizeof(float), vk::MemoryUsage::device_local);
        vk::Buffer down_out(ctx, std::size_t(nxt_bt) * k_stage_out_c[s] * nh * nw * sizeof(float),
                            vk::MemoryUsage::device_local);
        vk::Batch b(ctx);
        run_c2(b, cur, tgw, tg, cur_bt, sh, sw, 0, false, false);
        b.barrier();
        ops.record_upsample2x(b, vk_ops::whole(tg), vk_ops::whole(up), nxt_bt, c, sh, sw);
        b.barrier();
        run_c2(b, up, stages_[s].down, down_out, nxt_bt, nh, nw, 1, false, false);
        b.submit();
        cur = std::move(down_out);
        cur_bt = nxt_bt;
      }
    }

    const int n_keep = static_cast<int>(local_keep.size());
    if (n_keep > 0) {
      const int s2 = k_stages - 1;
      const int s2h = h_lat << s2;
      const int s2w = w_lat << s2;
      const int s2c = k_stage_c[s2];
      const int oh = s2h * 2;
      const int ow = s2w * 2;
      const int oc = k_stage_out_c[s2];
      const int ts2 = plan.s2_stride;
      const ConvW& tgw2 = (ts2 == 2 && stages_[s2].has_tgrow_2x) ? stages_[s2].tgrow_2x : stages_[s2].tgrow_1x;

      vk::Buffer tg(ctx, std::size_t(cur_bt) * ts2 * s2c * s2h * s2w * sizeof(float), vk::MemoryUsage::device_local);
      {
        vk::Batch b(ctx);
        run_c2(b, cur, tgw2, tg, cur_bt, s2h, s2w, 0, false, false);
        b.submit();
      }

      const std::size_t tg_frame_bytes = std::size_t(s2c) * s2h * s2w * sizeof(float);
      const int sub_cap = std::min(n_keep, 4);
      vk::Buffer gathered(ctx, std::size_t(sub_cap) * tg_frame_bytes, vk::MemoryUsage::device_local);
      vk::Buffer up(ctx, std::size_t(sub_cap) * s2c * oh * ow * sizeof(float), vk::MemoryUsage::device_local);
      vk::Buffer d_out(ctx, std::size_t(sub_cap) * oc * oh * ow * sizeof(float), vk::MemoryUsage::device_local);
      vk::Buffer h_out(ctx, std::size_t(sub_cap) * k_head_raw_c * oh * ow * sizeof(float),
                       vk::MemoryUsage::device_local);
      std::vector<float> head_host;

      for (int f0 = 0; f0 < n_keep; f0 += sub_cap) {
        const int sub_n = std::min(sub_cap, n_keep - f0);
        vk::Batch b(ctx);
        for (int i = 0; i < sub_n; ++i) {
          const int raw_idx = local_keep[std::size_t(f0 + i)];
          b.copy_buffer({&tg, std::size_t(raw_idx) * tg_frame_bytes, tg_frame_bytes},
                        {&gathered, std::size_t(i) * tg_frame_bytes, tg_frame_bytes}, tg_frame_bytes);
        }
        b.barrier();
        ops.record_upsample2x(b, {&gathered, 0, std::size_t(sub_n) * tg_frame_bytes},
                              {&up, 0, std::size_t(sub_n) * s2c * oh * ow * sizeof(float)}, sub_n, s2c, s2h, s2w);
        b.barrier();
        const auto bb_d = vk_ops::whole(stages_[s2].down.b);
        ops.record_conv2d(b, {&up, 0, std::size_t(sub_n) * s2c * oh * ow * sizeof(float)},
                          vk_ops::whole(stages_[s2].down.w), stages_[s2].down.b.valid() ? &bb_d : nullptr,
                          {&d_out, 0, std::size_t(sub_n) * oc * oh * ow * sizeof(float)},
                          {sub_n, s2c, oh, ow, oc, 3, 3, 1, 1, false, true, false});
        b.barrier();
        const auto bb_h = vk_ops::whole(head_.b);
        ops.record_conv2d(b, {&d_out, 0, std::size_t(sub_n) * oc * oh * ow * sizeof(float)}, vk_ops::whole(head_.w),
                          head_.b.valid() ? &bb_h : nullptr,
                          {&h_out, 0, std::size_t(sub_n) * k_head_raw_c * oh * ow * sizeof(float)},
                          {sub_n, oc, oh, ow, k_head_raw_c, 3, 3, 1, 1, false, false, false});
        b.submit();

        const std::size_t head_elems = std::size_t(sub_n) * k_head_raw_c * oh * ow;
        head_host.resize(head_elems);
        h_out.download(ctx, head_host.data(), head_elems * sizeof(float));

        const std::size_t hw_o = std::size_t(oh) * std::size_t(ow);
        for (int fi = 0; fi < sub_n; ++fi) {
          const float* fp = head_host.data() + std::size_t(fi) * k_head_raw_c * hw_o;
          std::uint8_t* dst_frame = res.rgb.data() + std::size_t(out_frame_off + f0 + fi) * frame_rgb_bytes;
          for (int y = 0; y < oh; ++y) {
            std::uint8_t* r0 = dst_frame + std::size_t(y * 2) * std::size_t(out_w) * 3u;
            std::uint8_t* r1 = dst_frame + std::size_t(y * 2 + 1) * std::size_t(out_w) * 3u;
            for (int x = 0; x < ow; ++x) {
              const std::size_t p = std::size_t(y) * std::size_t(ow) + std::size_t(x);
              const std::size_t xo = std::size_t(x) * 6u;
              r0[xo + 0u] = clamp_pixel_u8(fp[0u * hw_o + p]);
              r0[xo + 1u] = clamp_pixel_u8(fp[4u * hw_o + p]);
              r0[xo + 2u] = clamp_pixel_u8(fp[8u * hw_o + p]);
              r0[xo + 3u] = clamp_pixel_u8(fp[1u * hw_o + p]);
              r0[xo + 4u] = clamp_pixel_u8(fp[5u * hw_o + p]);
              r0[xo + 5u] = clamp_pixel_u8(fp[9u * hw_o + p]);
              r1[xo + 0u] = clamp_pixel_u8(fp[2u * hw_o + p]);
              r1[xo + 1u] = clamp_pixel_u8(fp[6u * hw_o + p]);
              r1[xo + 2u] = clamp_pixel_u8(fp[10u * hw_o + p]);
              r1[xo + 3u] = clamp_pixel_u8(fp[3u * hw_o + p]);
              r1[xo + 4u] = clamp_pixel_u8(fp[7u * hw_o + p]);
              r1[xo + 5u] = clamp_pixel_u8(fp[11u * hw_o + p]);
            }
          }
        }
      }
      out_frame_off += n_keep;
    }
  }
  return res;
}

}
