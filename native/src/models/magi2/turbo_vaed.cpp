#include "models/magi2/turbo_vaed.h"

#include "core/arena.h"
#include "core/bf16.h"
#include "core/blas.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/json.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "kernels/conv/conv3d_bf16.h"
#include "models/wan_vae/kernels/ops.h"
#include "models/wan_vae/wan_vae.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::magi2 {
namespace {

namespace fs = std::filesystem;
namespace wv = tela::wan_vae;

constexpr float k_res_norm_eps = 1e-8f;
constexpr int k_tile_overlap_px = 64;
constexpr int k_rgb_channels = 3;

void apply_turbo_sidecar_json(const fs::path& ckpt_path, TurboVAEDConfig& cfg) {
  if (ckpt_path.empty()) return;
  std::error_code ec;
  const fs::path dir = fs::is_directory(ckpt_path, ec) ? ckpt_path : ckpt_path.parent_path();
  if (dir.empty() || !fs::is_directory(dir, ec)) return;
  fs::path json_path;
  for (const auto& ent : fs::directory_iterator(dir, ec)) {
    if (!ent.is_regular_file(ec)) continue;
    const std::string fn = ent.path().filename().string();
    if (fn == "config.json" || (fn.starts_with("TurboV3") && fn.ends_with(".json"))) {
      json_path = ent.path();
      if (fn.starts_with("TurboV3")) break;
    }
  }
  if (json_path.empty()) return;
  const nlohmann::json j = parse::json_checked(os::read_file_bounded(json_path, std::size_t(4) << 20, "TurboVAED config"));
  if (!j.is_object()) return;
  if (j.contains("first_chunk_size") && j["first_chunk_size"].is_number_integer()) {
    cfg.first_chunk_size = j["first_chunk_size"].get<int>();
  }
  if (j.contains("step_size") && j["step_size"].is_number_integer()) {
    cfg.step_size = j["step_size"].get<int>();
  }
  if (j.contains("resnet_norm_eps") && j["resnet_norm_eps"].is_number()) {
    cfg.resnet_norm_eps = j["resnet_norm_eps"].get<float>();
  }
  if (j.contains("decoder_causal") && j["decoder_causal"].is_boolean()) {
    TELA_CHECK(!j["decoder_causal"].get<bool>(), "TurboVAED: only non-causal decoder_causal=false is supported");
  }
  if (j.contains("use_unpatchify") && j["use_unpatchify"].is_boolean()) {
    TELA_CHECK(j["use_unpatchify"].get<bool>(), "TurboVAED: only use_unpatchify=true is supported");
  }
}

TurboVAEDConfig probe_config(const Safetensors& st, const fs::path& ckpt_path) {
  TELA_CHECK(st.has("decoder.conv_in.conv.weight") && st.has("decoder.conv_out.conv.weight"),
             "TurboVAED: missing decoder.conv_in.conv.weight or decoder.conv_out.conv.weight");
  TurboVAEDConfig cfg{};
  const auto& cin_sh = st.at("decoder.conv_in.conv.weight").shape;
  const auto& cout_sh = st.at("decoder.conv_out.conv.weight").shape;
  TELA_CHECK(cin_sh.size() == 5 && cout_sh.size() == 5, "TurboVAED: conv_in/conv_out must be 5D");
  cfg.latent_channels = static_cast<int>(cin_sh[1]);
  TELA_CHECK(cout_sh[0] == wv::k_patch_channels,
             "TurboVAED: expected patch_size=2 conv_out with 12 output channels");

  int mid_n = 0;
  while (st.has("decoder.mid_block.resnets." + std::to_string(mid_n) + ".conv1.conv.weight")) ++mid_n;
  TELA_CHECK(mid_n > 0, "TurboVAED: zero mid_block resnets found");
  cfg.mid_layers = mid_n;

  int up_n = 0;
  while (st.has("decoder.up_blocks." + std::to_string(up_n) + ".resnets.0.conv1.conv.weight")) ++up_n;
  TELA_CHECK(up_n == 4, "TurboVAED: expected 4 up_blocks, got " + std::to_string(up_n));
  cfg.num_up_blocks = up_n;

  for (int s = 0; s < up_n; ++s) {
    const std::string p = "decoder.up_blocks." + std::to_string(s) + ".";
    const auto& r0_sh = st.at(p + "resnets.0.conv1.conv.weight").shape;
    TELA_CHECK(r0_sh.size() == 5, "TurboVAED: resnet conv1 must be 5D");
    cfg.up_out_channels[static_cast<std::size_t>(s)] = static_cast<int>(r0_sh[0]);
    cfg.up_has_conv_in[static_cast<std::size_t>(s)] = st.has(p + "conv_in.conv1.conv.weight");
    cfg.up_has_upsampler[static_cast<std::size_t>(s)] = st.has(p + "upsamplers.0.resample.1.weight");
    cfg.up_temporal[static_cast<std::size_t>(s)] = st.has(p + "upsamplers.0.time_conv.conv.weight");
    int rn = 0;
    while (st.has(p + "resnets." + std::to_string(rn) + ".conv1.conv.weight")) ++rn;
    TELA_CHECK(rn > 0, "TurboVAED: empty up_block resnets");
    cfg.up_layers[static_cast<std::size_t>(s)] = rn;
  }

  apply_turbo_sidecar_json(ckpt_path, cfg);
  TELA_CHECK(cfg.first_chunk_size > 0 && cfg.step_size > 0, "TurboVAED: invalid chunk sizes");
  return cfg;
}

struct TurboResBlock {
  wv::detail::ConvWeights conv1{};
  wv::detail::ConvWeights conv2{};
  wv::detail::ConvWeights shortcut{};
  int in_c = 0;
  int out_c = 0;
  bool use_relu_act1 = false;
  bool has_shortcut = false;
};

struct TurboUpStage {
  bool has_conv_in = false;
  TurboResBlock conv_in{};
  bool has_upsampler = false;
  bool temporal_up = false;
  wv::detail::ConvWeights up_spatial{};
  wv::detail::ConvWeights up_time{};
  std::vector<TurboResBlock> resnets;
  int in_c = 0;
  int out_c = 0;
};

struct TurboWeights {
  wv::detail::ConvWeights conv_in{};
  std::vector<TurboResBlock> mid_resnets;
  std::array<TurboUpStage, 4> up_stages;
  wv::detail::ConvWeights conv_out{};
  const float* mean = nullptr;
  const float* std_dev = nullptr;
};

void pack_conv_bf16_oidhw(const float* src, __nv_bfloat16* dst, int c_out, int c_in, int kt, int kh, int kw) noexcept {
  if (kt == 1 && kh == 1 && kw == 1) {
    const std::size_t n = std::size_t(c_out) * std::size_t(c_in);
    for (std::size_t i = 0; i < n; ++i) dst[i] = bf16::from_f32<__nv_bfloat16>(src[i]);
    return;
  }
  const std::size_t khw = std::size_t(kh) * std::size_t(kw);
  for (int dt = 0; dt < kt; ++dt) {
    for (int co = 0; co < c_out; ++co) {
      for (int dh = 0; dh < kh; ++dh) {
        for (int dw = 0; dw < kw; ++dw) {
          const std::size_t dst_row = ((std::size_t(dt) * c_out + co) * khw + std::size_t(dh) * kw + dw) * c_in;
          for (int ci = 0; ci < c_in; ++ci) {
            const std::size_t src_i = (((std::size_t(co) * c_in + ci) * kt + dt) * kh + dh) * kw + dw;
            dst[dst_row + ci] = bf16::from_f32<__nv_bfloat16>(src[src_i]);
          }
        }
      }
    }
  }
}

struct TurboPacker {
  const Safetensors* st = nullptr;
  Bump bump{};
  std::byte* host_base = nullptr;
  std::vector<float> tmp{};

  template <class T>
  T* stage_at(const T* dev_ptr) const noexcept {
    if (!host_base || !dev_ptr) return nullptr;
    const auto off = static_cast<std::size_t>(reinterpret_cast<const std::byte*>(dev_ptr) - bump.base);
    return reinterpret_cast<T*>(host_base + off);
  }

  void load_conv(const std::string& prefix, int c_out, int c_in, int kt, int kh, int kw, bool is_3d,
                 wv::detail::ConvWeights& out) {
    out = {nullptr, nullptr, c_out, c_in, kt, kh, kw};
    const std::size_t w_elems = std::size_t(c_out) * c_in * kt * kh * kw;
    out.w = bump.alloc<__nv_bfloat16>(w_elems);
    out.b = bump.alloc<float>(static_cast<std::size_t>(c_out));
    if (!host_base) return;

    const std::string w_name = prefix + ".weight";
    const std::string b_name = prefix + ".bias";
    const auto& w_sh = st->at(w_name).shape;
    const auto& b_sh = st->at(b_name).shape;
    const std::vector<std::int64_t> want_w =
        is_3d ? std::vector<std::int64_t>{c_out, c_in, kt, kh, kw} : std::vector<std::int64_t>{c_out, c_in, kh, kw};
    TELA_CHECK(w_sh == want_w, w_name + ": shape mismatch");
    TELA_CHECK(b_sh.size() == 1 && b_sh[0] == c_out, b_name + ": bias shape mismatch");

    tmp.resize(w_elems);
    read_into(*st, w_name, tmp.data(), w_elems);
    pack_conv_bf16_oidhw(tmp.data(), stage_at(out.w), c_out, c_in, kt, kh, kw);
    read_into(*st, b_name, stage_at(out.b), static_cast<std::size_t>(c_out));
  }

  void load_res_block(const std::string& prefix, int in_c, int out_c, bool use_relu_act1, TurboResBlock& out) {
    out.in_c = in_c;
    out.out_c = out_c;
    out.use_relu_act1 = use_relu_act1;
    out.has_shortcut = (in_c != out_c);
    load_conv(prefix + ".conv1.conv", out_c, in_c, 3, 3, 3, true, out.conv1);
    load_conv(prefix + ".conv2.conv", out_c, out_c, 3, 3, 3, true, out.conv2);
    if (out.has_shortcut) {
      load_conv(prefix + ".conv_shortcut.conv", out_c, in_c, 1, 1, 1, true, out.shortcut);
    }
  }

  void load_latent_stats(int z_dim, const float*& mean_out, const float*& std_out) {
    mean_out = bump.alloc<float>(static_cast<std::size_t>(z_dim));
    std_out = bump.alloc<float>(static_cast<std::size_t>(z_dim));
    if (!host_base) return;
    float* hm = stage_at(mean_out);
    float* hs = stage_at(std_out);
    const bool use_wan = (z_dim == wv::k_default_z_dim);
    for (int i = 0; i < z_dim; ++i) {
      hm[i] = use_wan ? wv::k_latent_mean[static_cast<std::size_t>(i)] : 0.0f;
      hs[i] = use_wan ? wv::k_latent_std[static_cast<std::size_t>(i)] : 1.0f;
    }
  }
};

void walk_turbo_weights(TurboPacker& p, const TurboVAEDConfig& cfg, TurboWeights& w) {
  const int mid_c = cfg.up_out_channels[0];
  p.load_conv("decoder.conv_in.conv", mid_c, cfg.latent_channels, 3, 3, 3, true, w.conv_in);
  w.mid_resnets.resize(static_cast<std::size_t>(cfg.mid_layers));
  for (int r = 0; r < cfg.mid_layers; ++r) {
    p.load_res_block("decoder.mid_block.resnets." + std::to_string(r), mid_c, mid_c, false,
                     w.mid_resnets[static_cast<std::size_t>(r)]);
  }
  int in_c = mid_c;
  for (int s = 0; s < cfg.num_up_blocks; ++s) {
    const auto su = static_cast<std::size_t>(s);
    const int out_c = cfg.up_out_channels[su];
    const std::string sp = "decoder.up_blocks." + std::to_string(s) + ".";
    TurboUpStage& stg = w.up_stages[su];
    stg.in_c = in_c;
    stg.out_c = out_c;
    stg.has_conv_in = cfg.up_has_conv_in[su];
    stg.has_upsampler = cfg.up_has_upsampler[su];
    stg.temporal_up = cfg.up_temporal[su];
    if (stg.has_conv_in) {
      p.load_res_block(sp + "conv_in", in_c, out_c, false, stg.conv_in);
    }
    if (stg.has_upsampler) {
      p.load_conv(sp + "upsamplers.0.resample.1", out_c, out_c, 1, 3, 3, false, stg.up_spatial);
      if (stg.temporal_up) {
        p.load_conv(sp + "upsamplers.0.time_conv.conv", out_c * 2, out_c, 3, 1, 1, true, stg.up_time);
      }
    }
    stg.resnets.resize(static_cast<std::size_t>(cfg.up_layers[su]));
    for (int r = 0; r < cfg.up_layers[su]; ++r) {
      p.load_res_block(sp + "resnets." + std::to_string(r), out_c, out_c, stg.has_upsampler,
                       stg.resnets[static_cast<std::size_t>(r)]);
    }
    in_c = out_c;
  }
  p.load_conv("decoder.conv_out.conv", wv::k_patch_channels, in_c, 3, 3, 3, true, w.conv_out);
  p.load_latent_stats(cfg.latent_channels, w.mean, w.std_dev);
}

void run_noncausal_conv3d(nn::Ctx& c, const wv::detail::ConvWeights& w, const __nv_bfloat16* x, int frames, int h,
                          int w_dim, __nv_bfloat16* out, cudaStream_t stream, const __nv_bfloat16* residual = nullptr) {
  auto sc = c.scope();
  if (w.kh == 3 && w.kw == 3 && conv::supports_bf16_3d(w.c_in, w.c_out)) {
    if (c.is_measuring()) return;
    conv::conv3d_bf16(
        {.x = x,
         .weight = w.w,
         .bias = w.b,
         .residual = residual,
         .out = out,
         .frames = frames,
         .c_len = 0,
         .h_in = h,
         .w_in = w_dim,
         .h_out = h,
         .w_out = w_dim,
         .c_in = w.c_in,
         .c_out = w.c_out,
         .kt = 3,
         .stride = 1,
         .pad_top = 1,
         .pad_left = 1,
         .frames_in = frames,
         .replicate_first_frame = true,
         .pad_t = 1,
         .pad_t_back = 1,
         .replicate_last_frame = true},
        stream);
    return;
  }
  const int hw = h * w_dim;
  const int k = (w.kh == 3 && w.kw == 3) ? (9 * w.c_in) : w.c_in;
  auto col = (w.kh == 3 && w.kw == 3) ? c.alloc<__nv_bfloat16>(hw, k) : nn::Tensor<__nv_bfloat16>{};
  auto y_f32 = c.alloc<float>(frames * hw, w.c_out);
  auto ws = c.alloc_ws(core::k_default_blas_workspace_bytes);
  if (c.is_measuring()) return;

  const std::size_t in_frame = std::size_t(hw) * w.c_in;
  const std::size_t out_frame = std::size_t(hw) * w.c_out;
  const std::size_t tap_stride = std::size_t(w.c_out) * k;
  for (int to = 0; to < frames; ++to) {
    for (int dt = 0; dt < 3; ++dt) {
      const int src_t = std::clamp(to + dt - 1, 0, frames - 1);
      const __nv_bfloat16* src_frame = x + std::size_t(src_t) * in_frame;
      const __nv_bfloat16* gemm_x = src_frame;
      if (w.kh == 3 && w.kw == 3) {
        conv::im2col_2d(src_frame, col.data, h, w_dim, w.c_in, 1, 1, 1, h, w_dim, stream);
        gemm_x = col.data;
      }
      wv::detail::run_bf16_gemm_f32(w.w + std::size_t(dt) * tap_stride, gemm_x,
                                    y_f32.data + std::size_t(to) * out_frame, hw, w.c_out, k,
                                    dt == 0 ? 0.0f : 1.0f, ws, stream);
    }
  }
  wv::ops::f32_bias_to_bf16(y_f32.data, w.b, residual, out, frames * hw, w.c_out, stream);
}

void run_noncausal_time_up(nn::Ctx& c, const wv::detail::ConvWeights& w, const __nv_bfloat16* x, int frames, int h,
                           int w_dim, __nv_bfloat16* out, cudaStream_t stream) {
  auto sc = c.scope();
  const int hw = h * w_dim;
  auto y_f32 = c.alloc<float>(frames * hw, w.c_out);
  auto ws = c.alloc_ws(core::k_default_blas_workspace_bytes);
  if (c.is_measuring()) return;

  const std::size_t in_frame = std::size_t(hw) * w.c_in;
  const std::size_t out_frame = std::size_t(hw) * w.c_out;
  const std::size_t tap_stride = std::size_t(w.c_out) * w.c_in;
  for (int to = 0; to < frames; ++to) {
    for (int dt = 0; dt < 3; ++dt) {
      const int src_t = std::clamp(to + dt - 1, 0, frames - 1);
      wv::detail::run_bf16_gemm_f32(w.w + std::size_t(dt) * tap_stride, x + std::size_t(src_t) * in_frame,
                                    y_f32.data + std::size_t(to) * out_frame, hw, w.c_out, w.c_in,
                                    dt == 0 ? 0.0f : 1.0f, ws, stream);
    }
  }
  wv::ops::f32_bias_interleave_t2(y_f32.data, w.b, out, frames, hw, w.c_out / 2, stream);
}

void run_turbo_res_block(nn::Ctx& c, const TurboResBlock& b, float shortcut_norm_eps, const __nv_bfloat16* x,
                         int frames, int h, int w_dim, __nv_bfloat16* out, cudaStream_t stream) {
  auto sc = c.scope();
  const int rows = frames * h * w_dim;
  auto norm_in = c.alloc<__nv_bfloat16>(rows, b.in_c);
  auto mid = c.alloc<__nv_bfloat16>(rows, b.out_c);
  if (!c.is_measuring()) {
    const wv::ops::NormAct act1 = b.use_relu_act1 ? wv::ops::NormAct::relu : wv::ops::NormAct::silu;
    wv::ops::rms_norm_no_affine_3d(x, norm_in.data, rows, b.in_c, k_res_norm_eps, act1, stream);
  }
  run_noncausal_conv3d(c, b.conv1, norm_in.data, frames, h, w_dim, mid.data, stream);

  auto norm_mid = b.has_shortcut ? c.alloc<__nv_bfloat16>(rows, b.out_c) : norm_in;
  if (!c.is_measuring()) {
    wv::ops::rms_norm_no_affine_3d(mid.data, norm_mid.data, rows, b.out_c, k_res_norm_eps, wv::ops::NormAct::silu,
                                   stream);
  }
  const __nv_bfloat16* fused_res = b.has_shortcut ? nullptr : x;
  run_noncausal_conv3d(c, b.conv2, norm_mid.data, frames, h, w_dim, out, stream, fused_res);

  if (b.has_shortcut) {
    if (!c.is_measuring()) {
      wv::ops::rms_norm_no_affine_3d(x, norm_in.data, rows, b.in_c, shortcut_norm_eps, wv::ops::NormAct::none, stream);
    }
    wv::detail::run_conv1x1(c, b.shortcut, norm_in.data, rows, out, out, stream);
  }
}

void run_decoder_chunk(nn::Ctx& c, const TurboVAEDConfig& cfg, const TurboWeights& w, const __nv_bfloat16* z_chunk,
                       int t_chunk, int lat_h, int lat_w, bool is_first_chunk, __nv_bfloat16* out_patch,
                       cudaStream_t stream) {
  auto sc = c.scope();
  int t = t_chunk;
  int h = lat_h;
  int wd = lat_w;

  const int mid_c = cfg.up_out_channels[0];
  std::size_t ping_elems = std::size_t(t) * h * wd * mid_c;
  std::size_t pong_elems = ping_elems;
  {
    int pt = t;
    int phs = h;
    int pws = wd;
    for (int s = 0; s < cfg.num_up_blocks; ++s) {
      const TurboUpStage& stg = w.up_stages[static_cast<std::size_t>(s)];
      const std::size_t pre_elems = std::size_t(pt) * phs * pws * stg.out_c;
      ping_elems = std::max(ping_elems, pre_elems);
      pong_elems = std::max(pong_elems, pre_elems);
      if (stg.has_upsampler) {
        if (stg.temporal_up) pt = is_first_chunk ? (pt * 2 - 1) : (pt * 2);
        phs *= 2;
        pws *= 2;
      }
      const std::size_t post_elems = std::size_t(pt) * phs * pws * stg.out_c;
      ping_elems = std::max(ping_elems, post_elems);
      pong_elems = std::max(pong_elems, post_elems);
    }
  }

  auto* ping = static_cast<__nv_bfloat16*>(c.alloc_ws(ping_elems * sizeof(__nv_bfloat16)).data);
  auto* pong = static_cast<__nv_bfloat16*>(c.alloc_ws(pong_elems * sizeof(__nv_bfloat16)).data);

  run_noncausal_conv3d(c, w.conv_in, z_chunk, t, h, wd, ping, stream);
  __nv_bfloat16* cur = ping;
  __nv_bfloat16* alt = pong;

  for (const TurboResBlock& rb : w.mid_resnets) {
    run_turbo_res_block(c, rb, cfg.resnet_norm_eps, cur, t, h, wd, alt, stream);
    std::swap(cur, alt);
  }

  for (int s = 0; s < cfg.num_up_blocks; ++s) {
    const TurboUpStage& stg = w.up_stages[static_cast<std::size_t>(s)];
    if (stg.has_conv_in) {
      run_turbo_res_block(c, stg.conv_in, cfg.resnet_norm_eps, cur, t, h, wd, alt, stream);
      std::swap(cur, alt);
    }
    if (stg.has_upsampler) {
      auto up_sc = c.scope();
      const __nv_bfloat16* sp_in = cur;
      int cur_t = t;
      nn::Tensor<__nv_bfloat16> t_up{};
      if (stg.temporal_up) {
        t_up = c.alloc<__nv_bfloat16>(t * 2 * h * wd, stg.out_c);
        run_noncausal_time_up(c, stg.up_time, cur, t, h, wd, t_up.data, stream);
        if (is_first_chunk) {
          sp_in = t_up.data ? (t_up.data + std::size_t(h) * wd * stg.out_c) : nullptr;
          cur_t = t * 2 - 1;
        } else {
          sp_in = t_up.data;
          cur_t = t * 2;
        }
      }
      wv::detail::run_conv2d(c, stg.up_spatial, sp_in, cur_t, h, wd, 1, 1, 1, alt, stream, true);
      std::swap(cur, alt);
      t = cur_t;
      h *= 2;
      wd *= 2;
    }
    for (const TurboResBlock& rb : stg.resnets) {
      run_turbo_res_block(c, rb, cfg.resnet_norm_eps, cur, t, h, wd, alt, stream);
      std::swap(cur, alt);
    }
  }

  const int head_c = cfg.up_out_channels[static_cast<std::size_t>(cfg.num_up_blocks - 1)];
  if (!c.is_measuring()) {
    wv::ops::rms_norm_no_affine_3d(cur, alt, t * h * wd, head_c, k_res_norm_eps, wv::ops::NormAct::silu, stream);
  }
  run_noncausal_conv3d(c, w.conv_out, alt, t, h, wd, out_patch, stream);
}

void decode_impl(nn::Ctx& c, const TurboVAEDConfig& cfg, const TurboWeights& w, const float* latent_cthw, int lat_t,
                 int lat_h, int lat_w, FunctionRef<void(const DecodeChunk&)> on_chunk, int tile_px,
                 cudaStream_t stream) {
  TELA_CHECK(lat_t > 0 && lat_h > 0 && lat_w > 0, "TurboVAED::decode_streaming: invalid latent dimensions");
  if (!c.is_measuring()) {
    TELA_CHECK(latent_cthw != nullptr, "TurboVAED::decode_streaming: null latent input");
    TELA_CHECK(static_cast<bool>(on_chunk), "TurboVAED::decode_streaming: null on_chunk callback");
  }

  const int full_h = lat_h * cfg.spatial_compression_ratio;
  const int full_w = lat_w * cfg.spatial_compression_ratio;
  const int eff_tile = tile_px > 0 ? tile_px : std::max(full_h, full_w);
  const wv::detail::TileGrid grid = wv::detail::build_tile_grid(full_h, full_w, eff_tile, k_tile_overlap_px);
  const int th_lat = grid.tile_h / cfg.spatial_compression_ratio;
  const int tw_lat = grid.tile_w / cfg.spatial_compression_ratio;
  const int ph = grid.tile_h / 2;
  const int pw = grid.tile_w / 2;
  const std::vector<TurboVAEDChunkPlan> chunks =
      plan_turbo_vaed_chunks(lat_t, cfg.first_chunk_size, cfg.step_size, cfg.temporal_compression_ratio);

  int max_z_len = 0;
  int max_out_t = 0;
  int max_keep_frames = 0;
  for (const TurboVAEDChunkPlan& cp : chunks) {
    max_z_len = std::max(max_z_len, cp.z_len);
    const int raw_t = cp.is_first ? (1 + (cp.z_len - 1) * cfg.temporal_compression_ratio)
                                  : (cp.z_len * cfg.temporal_compression_ratio);
    max_out_t = std::max(max_out_t, raw_t);
    max_keep_frames = std::max(max_keep_frames, cp.keep_frames);
  }

  auto outer = c.scope();
  auto weight_acc = grid.tiled ? c.alloc<float>(full_h, full_w) : nn::Tensor<float>{};
  const int chunk_rgb_rows = checked::narrow<int>(
      checked::mul(checked::mul(std::size_t(max_keep_frames), std::size_t(k_rgb_channels)), std::size_t(full_h)));
  auto chunk_rgb = c.alloc<float>(chunk_rgb_rows, full_w);
  if (!c.is_measuring() && grid.tiled) {
    CUDA_CHECK(cudaMemsetAsync(weight_acc.data, 0, weight_acc.bytes(), stream));
  }

  auto z_buf = c.alloc<__nv_bfloat16>(max_z_len * th_lat * tw_lat, cfg.latent_channels);
  auto dec_patch = c.alloc<__nv_bfloat16>(max_out_t * ph * pw, wv::k_patch_channels);
  const std::size_t z_frame_elems = std::size_t(th_lat) * tw_lat * cfg.latent_channels;
  const std::size_t patch_frame_elems = std::size_t(ph) * pw * wv::k_patch_channels;
  const std::size_t rgb_frame_elems =
      checked::mul(std::size_t(k_rgb_channels), checked::mul(std::size_t(full_h), std::size_t(full_w)));

  bool measured_first = false;
  bool measured_mid = false;
  for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
    const TurboVAEDChunkPlan& cp = chunks[ci];
    if (c.is_measuring()) {
      if (cp.is_first && measured_first) continue;
      if (!cp.is_first && measured_mid) continue;
      if (cp.is_first) measured_first = true;
      else measured_mid = true;
    }

    if (!c.is_measuring() && grid.tiled) {
      const std::size_t chunk_bytes = checked::mul(checked::mul(std::size_t(cp.keep_frames), rgb_frame_elems), sizeof(float));
      CUDA_CHECK(cudaMemsetAsync(chunk_rgb.data, 0, chunk_bytes, stream));
    }

    for (int iy = 0; iy < grid.ny; ++iy) {
      for (int ix = 0; ix < grid.nx; ++ix) {
        const int y0_lat = grid.ty.start[static_cast<std::size_t>(iy)] / cfg.spatial_compression_ratio;
        const int x0_lat = grid.tx.start[static_cast<std::size_t>(ix)] / cfg.spatial_compression_ratio;
        const wv::ops::FeatherSpec feather = wv::detail::feather_for_tile(grid, iy, ix, 1);

        if (!c.is_measuring()) {
          for (int k = 0; k < cp.z_len; ++k) {
            const int t_idx = std::min(cp.z_start + k, lat_t - 1);
            wv::ops::denormalize_latent(latent_cthw, w.mean, w.std_dev, z_buf.data + std::size_t(k) * z_frame_elems,
                                        t_idx, lat_t, lat_h, lat_w, y0_lat, x0_lat, th_lat, tw_lat, cfg.latent_channels,
                                        stream);
          }
        }
        run_decoder_chunk(c, cfg, w, z_buf.data, cp.z_len, th_lat, tw_lat, cp.is_first, dec_patch.data, stream);
        if (!c.is_measuring()) {
          float* w_ptr = (grid.tiled && ci == 0) ? weight_acc.data : nullptr;
          const __nv_bfloat16* src_patch = dec_patch.data + std::size_t(cp.trim_front) * patch_frame_elems;
          wv::ops::unpatchify2(src_patch, chunk_rgb.data, w_ptr, cp.keep_frames, full_h, full_w, grid.tile_h,
                               grid.tile_w, feather, grid.tiled, false, stream);
        }
        if (c.is_measuring()) break;
      }
      if (c.is_measuring()) break;
    }

    if (!c.is_measuring()) {
      if (grid.tiled) {
        wv::ops::normalize_feathered(chunk_rgb.data, weight_acc.data, cp.keep_frames, k_rgb_channels, full_h, full_w,
                                     stream);
      }
      on_chunk(DecodeChunk{cp.out_frame_off, cp.keep_frames, chunk_rgb.data});
    } else if (measured_first && measured_mid) {
      break;
    }
  }
}

void load_turbo_weights(const Safetensors& st, const TurboVAEDConfig& cfg, Arena& arena, TurboWeights& out,
                        cudaStream_t stream) {
  TurboPacker meas{.st = &st, .bump = Bump::measure()};
  walk_turbo_weights(meas, cfg, out);
  const std::size_t total_bytes = meas.bump.bytes();
  arena.resize(total_bytes);
  std::vector<std::byte> staging(total_bytes, std::byte{0});
  TurboPacker pack{.st = &st, .bump = Bump::over(arena.at(0), total_bytes), .host_base = staging.data()};
  walk_turbo_weights(pack, cfg, out);
  CUDA_CHECK(cudaMemcpyAsync(arena.at(0), staging.data(), total_bytes, cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  st.advise_dontneed();
  os::trim_working_set();
}

}  // namespace

bool is_turbo_vaed_checkpoint(const Safetensors& st) noexcept {
  return st.has("decoder.conv_in.conv.weight") && st.has("decoder.conv_out.conv.weight") &&
         st.has("decoder.mid_block.resnets.0.conv1.conv.weight") &&
         st.has("decoder.up_blocks.0.resnets.0.conv1.conv.weight");
}

TurboVAEDConfig TurboVAEDConfig::load(const Safetensors& st, const std::filesystem::path& ckpt_path) {
  return probe_config(st, ckpt_path.empty() ? st.path() : ckpt_path);
}

struct TurboVAED::Impl {
  TurboVAEDConfig cfg{};
  int device = -1;
  Arena weights_arena;
  TurboWeights w{};
  bool loaded = false;

  ~Impl() noexcept {
    gpu::NothrowDeviceGuard dg(device);
    weights_arena.release();
  }
};

TurboVAED::TurboVAED(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
TurboVAED::~TurboVAED() noexcept = default;

std::unique_ptr<TurboVAED> TurboVAED::load(const std::filesystem::path& path, cudaStream_t stream) {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  gpu::DeviceGuard dg(dev);
  auto impl = std::make_unique<Impl>();
  impl->device = dev;

  const Safetensors st(path);
  TELA_CHECK(is_turbo_vaed_checkpoint(st), "TurboVAED: not a TurboVAED checkpoint: " + parse::utf8_from_path(path));
  impl->cfg = probe_config(st, path);
  load_turbo_weights(st, impl->cfg, impl->weights_arena, impl->w, stream);

  impl->loaded = true;
  return std::unique_ptr<TurboVAED>(new TurboVAED(std::move(impl)));
}

void TurboVAED::free_vram(cudaStream_t stream) {
  if (!impl_ || !impl_->loaded) return;
  gpu::DeviceGuard dg(impl_->device);
  gpu::drain_teardown(stream);
  impl_->weights_arena.release();
  impl_->loaded = false;
}

bool TurboVAED::is_loaded() const noexcept { return impl_ && impl_->loaded; }
std::size_t TurboVAED::vram_bytes() const noexcept { return impl_ ? impl_->weights_arena.capacity() : 0u; }
const TurboVAEDConfig& TurboVAED::config() const noexcept { return impl_->cfg; }

int TurboVAED::output_frames(int lat_t) noexcept {
  return turbo_vaed_output_frames(lat_t, wv::k_temporal_ratio);
}

std::size_t TurboVAED::estimate_streaming_vram_bytes(const std::filesystem::path& path, int lat_h, int lat_w,
                                                     int tile_px) {
  const Safetensors st(path);
  TELA_CHECK(is_turbo_vaed_checkpoint(st), "TurboVAED: not a TurboVAED checkpoint: " + parse::utf8_from_path(path));
  const TurboVAEDConfig cfg = probe_config(st, path);
  TurboWeights dummy{};
  TurboPacker meas{.st = &st, .bump = Bump::measure()};
  walk_turbo_weights(meas, cfg, dummy);
  const std::size_t weights_b = meas.bump.bytes();
  const int lat_t_probe = cfg.first_chunk_size + cfg.step_size + 1;
  nn::Ctx m = nn::Ctx::measure();
  decode_impl(m, cfg, dummy, nullptr, lat_t_probe, lat_h, lat_w, nullptr, tile_px, nullptr);
  const int full_h = lat_h * cfg.spatial_compression_ratio;
  const int full_w = lat_w * cfg.spatial_compression_ratio;
  const int max_keep = turbo_vaed_max_keep_frames(cfg.first_chunk_size, cfg.step_size, cfg.temporal_compression_ratio);
  const std::size_t chunk_u8_b =
      checked::mul(checked::mul(std::size_t(max_keep), std::size_t(k_rgb_channels)),
                   checked::mul(std::size_t(full_h), std::size_t(full_w)));
  return checked::add(weights_b,
                      checked::add(checked::round_up(m.total_bytes(), 256u), checked::round_up(chunk_u8_b, 256u)));
}

std::size_t TurboVAED::scratch_bytes(int lat_t, int lat_h, int lat_w, int tile_px) const {
  TELA_CHECK(is_loaded(), "TurboVAED: weights not loaded");
  nn::Ctx m = nn::Ctx::measure();
  decode_impl(m, impl_->cfg, impl_->w, nullptr, lat_t, lat_h, lat_w, nullptr, tile_px, nullptr);
  return m.total_bytes();
}

std::size_t TurboVAED::streaming_scratch_bytes(int lat_h, int lat_w, int tile_px) const {
  TELA_CHECK(is_loaded(), "TurboVAED: weights not loaded");
  const int lat_t_probe = impl_->cfg.first_chunk_size + impl_->cfg.step_size + 1;
  return scratch_bytes(lat_t_probe, lat_h, lat_w, tile_px);
}

void TurboVAED::decode_streaming(nn::Ctx& c, const float* latent_cthw, int lat_t, int lat_h, int lat_w,
                                 FunctionRef<void(const DecodeChunk&)> on_chunk, cudaStream_t stream,
                                 int tile_px) const {
  TELA_CHECK(is_loaded(), "TurboVAED: weights not loaded");
  gpu::DeviceGuard dg(impl_->device);
  const cudaStream_t s = stream ? stream : c.stream;
  decode_impl(c, impl_->cfg, impl_->w, latent_cthw, lat_t, lat_h, lat_w, on_chunk, tile_px, s);
}

void TurboVAED::decode(nn::Ctx& c, const float* latent_cthw, int lat_t, int lat_h, int lat_w, float* rgb_tchw,
                       cudaStream_t stream, int tile_px) const {
  TELA_CHECK(is_loaded(), "TurboVAED: weights not loaded");
  TELA_CHECK(lat_t > 0 && lat_h > 0 && lat_w > 0, "TurboVAED::decode: invalid latent dimensions");
  if (!c.is_measuring()) {
    TELA_CHECK(rgb_tchw != nullptr, "TurboVAED::decode: null output buffer");
  }
  const int full_h = lat_h * impl_->cfg.spatial_compression_ratio;
  const int full_w = lat_w * impl_->cfg.spatial_compression_ratio;
  const std::size_t frame_elems =
      checked::mul(std::size_t(k_rgb_channels), checked::mul(std::size_t(full_h), std::size_t(full_w)));
  const cudaStream_t s = stream ? stream : c.stream;
  auto copy_chunk = [&](const DecodeChunk& chunk) {
    const std::size_t off = checked::mul(std::size_t(chunk.frame_begin), frame_elems);
    const std::size_t bytes = checked::mul(checked::mul(std::size_t(chunk.frame_count), frame_elems), sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(rgb_tchw + off, chunk.rgb_tchw_dev, bytes, cudaMemcpyDeviceToDevice, s));
  };
  decode_streaming(c, latent_cthw, lat_t, lat_h, lat_w, copy_chunk, s, tile_px);
}

}  // namespace tela::magi2
