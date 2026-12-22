#include "core/dtype.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"
#include "models/common/guidance_vk.h"
#include "models/common/sampler_vk.h"
#include "models/h3/audio_vae_vk.h"
#include "models/h3/av_latent.h"
#include "models/h3/refmod_vk.h"
#include "models/h3/tae_vk.h"
#include "models/h3/vae_vk.h"
#include "models/h3/vk.h"
#include "models/ideogram4/snapback.h"
#include "models/ideogram4/vae_vk.h"
#include "models/ideogram4/vk.h"
#include "models/seedvr2/vae_vk.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace tela;

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

void test_all_10_samplers() {
  const auto sigmas = vk_model::build_shifted_schedule(6, 3.0f);
  require(sigmas.size() == 7 && sigmas.back() == 0.0f, "shifted_schedule length & terminal 0");
  for (std::size_t i = 1; i < sigmas.size(); ++i) {
    require(sigmas[i] < sigmas[i - 1], "shifted_schedule strictly decreasing");
  }

  // Test linear flow ODE x(s) = (1-s)*x0 + s*eps where exact denoised oracle d(x) = x0.
  const std::vector<float> x0 = {0.5f, -1.25f, 2.0f, 0.1f, -0.3f, 1.5f, 0.0f, -0.8f};
  const std::vector<float> eps0 = {-0.7f, 0.4f, -0.2f, 1.1f, 0.9f, -0.6f, 0.3f, 0.5f};

  for (const auto& [name, smp] : vk_model::k_sampler_names) {
    require(vk_model::parse_sampler_name(name) == smp, "parse_sampler_name roundtrip");
    require(vk_model::sampler_name(smp) == name, "sampler_name roundtrip");
    const auto sched = vk_model::build_eval_schedule(smp, sigmas);
    require(int(sched.size()) == vk_model::nfe_count(smp, sigmas), "eval_schedule matches nfe_count");

    std::vector<float> x(x0.size());
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = (1.0f - sigmas[0]) * x0[i] + sigmas[0] * eps0[i];

    std::vector<float> hist[2];
    std::mt19937_64 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int s = 0; s < int(sigmas.size()) - 1; ++s) {
      if (vk_model::has_substep(smp, sigmas, s)) {
        const auto sub_c = vk_model::substep_coeffs(smp, sigmas, s);
        std::vector<float> x_mid = x;
        vk_model::apply_step_linear(x_mid.data(), x0.data(), nullptr, nullptr, nullptr, x.size(), sub_c);
        const auto c = vk_model::compute_step_coeffs(smp, sigmas, s, 3.0f);
        vk_model::apply_step_linear(x.data(), x0.data(), x0.data(), nullptr, nullptr, x.size(), c);
      } else {
        const auto c = vk_model::compute_step_coeffs(smp, sigmas, s, 3.0f);
        std::vector<float> step_eps(x.size(), 0.0f);
        if (c.c_eps != 0.0f) {
          for (float& e : step_eps) e = nd(rng);
        }
        const float* d1 = hist[0].empty() ? nullptr : hist[0].data();
        const float* d2 = hist[1].empty() ? nullptr : hist[1].data();
        vk_model::apply_step_linear(x.data(), x0.data(), d1, d2, c.c_eps != 0.0f ? step_eps.data() : nullptr, x.size(), c);
        if (vk_model::sampler_history_count(smp) >= 2) hist[1] = std::move(hist[0]);
        if (vk_model::sampler_history_count(smp) >= 1) hist[0] = x0;
      }
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
      require(std::fabs(x[i] - x0[i]) < 1e-4f,
              std::string("sampler ") + std::string(name) + " failed to converge to exact x0");
    }
  }

  // Test mask_input / mask_output with diff_diffusion and prefix_noise_aug.
  const std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
  const std::vector<float> n = {0.0f, 0.0f, 0.0f, 0.0f};
  const std::vector<float> clean = {10.0f, 20.0f, 30.0f, 40.0f};
  const std::vector<float> mask = {0.0f, 1.0f, 0.5f, 0.0f};
  std::vector<float> x_in(4, 0.0f);
  vk_model::apply_mask_input(x.data(), n.data(), clean.data(), mask.data(), x_in.data(), 4, 4, 0.9f, 1.0f, -1.0f);
  require(std::fabs(x_in[0] - 9.0f) < 1e-5f, "mask=0 injects aug*clean");
  require(std::fabs(x_in[1] - 2.0f) < 1e-5f, "mask=1 preserves x");
  std::vector<float> den = {1.0f, 2.0f, 3.0f, 4.0f};
  vk_model::apply_mask_output(clean.data(), mask.data(), den.data(), 4, 0.6f, 4);
  require(std::fabs(den[2] - 30.0f) < 1e-5f, "diff_diffusion threshold locks mask <= thr");
  std::printf("  [ok] all 10 flow-matching samplers + mask/diff_diffusion\n");
}

void test_guidance_and_slg() {
  vk_model::GuidanceConfig cfg;
  vk_model::parse_guidance_spec(cfg, "zero-star:zero-init,tcfg,norm=0.8:pre");
  require(cfg.mode == vk_model::CfgMode::zero_star && cfg.zero_star_init_zero && cfg.tcfg &&
              cfg.cfg_norm_pre && std::fabs(cfg.cfg_norm_strength - 0.8f) < 1e-6f,
          "parse_guidance_spec zero-star+tcfg+norm");
  vk_model::parse_slg_spec(cfg, "2,4..6:scale=2.5:range=0.1..0.5:rescale=0.5", 10);
  require(cfg.slg_block_mask == ((1ULL << 2) | (1ULL << 4) | (1ULL << 5) | (1ULL << 6)), "slg block mask");
  require(std::fabs(cfg.slg_scale - 2.5f) < 1e-6f && std::fabs(cfg.slg_rescale - 0.5f) < 1e-6f, "slg params");

  const std::vector<float> x = {0.2f, -0.5f, 0.8f, -0.1f, 0.4f, 0.7f, -0.3f, 0.6f};
  const std::vector<float> cond0 = {1.0f, 0.5f, -0.2f, 0.9f, -0.4f, 0.3f, 0.8f, -0.6f};
  const std::vector<float> uncond0 = {0.3f, 0.1f, -0.5f, 0.2f, -0.1f, 0.0f, 0.2f, -0.2f};
  const std::vector<vk_model::GuidanceStream> streams = {{0, 8, 2, 4}};

  // Zero-init on first eval must return x verbatim.
  {
    std::vector<float> c = cond0, u = uncond0, saved(8);
    vk_model::GuidanceState st;
    vk_model::GuidanceConfig zs;
    vk_model::parse_guidance_spec(zs, "zero-star:zero-init");
    vk_model::apply_cfg_guidance(zs, x.data(), c.data(), u.data(), saved.data(), 4.0f, true, streams, st);
    for (std::size_t i = 0; i < 8; ++i) require(std::fabs(c[i] - x[i]) < 1e-6f, "zero-star init_zero");
  }

  // APG with momentum + TCFG + post norm + SLG rescale must produce finite non-NaN outputs.
  {
    std::vector<float> c = cond0, u = uncond0, saved(8);
    vk_model::GuidanceState st;
    vk_model::GuidanceConfig apg;
    vk_model::parse_guidance_spec(apg, "apg:0.5:3.0:0.25,tcfg,norm=0.9:post");
    vk_model::apply_cfg_guidance(apg, x.data(), c.data(), u.data(), saved.data(), 4.5f, false, streams, st);
    require(st.has_momentum && st.apg_momentum.size() == 8, "apg momentum updated");
    vk_model::apply_slg_guidance(saved.data(), uncond0.data(), c.data(), 2.0f, 0.5f, streams);
    for (float v : c) require(std::isfinite(v), "guidance+slg finite");
  }
  std::printf("  [ok] composable guidance (zero-star/apg/tcfg/norm) + SLG\n");
}

void test_refmod_v4_v5_roundtrip(const fs::path& scratch) {
  h3_refmod_vk::Item img;
  img.kind = h3_refmod_vk::Kind::image;
  img.c = 4;
  img.t = 1;
  img.h = 4;
  img.w = 4;
  img.name = "hero";
  img.concept_type = "character";
  img.retention = 0.7f;
  img.latent.resize(std::size_t(4 * 1 * 4 * 4));
  for (std::size_t i = 0; i < img.latent.size(); ++i) img.latent[i] = float(i) * 0.05f - 1.0f;

  const fs::path p4 = scratch / "ref_v4.safetensors";
  h3_refmod_vk::save(p4, std::span<const h3_refmod_vk::Item>(&img, 1), Dtype::f32);
  const auto b4 = h3_refmod_vk::load(p4);
  require(b4.format_version == 4 && b4.items.size() == 1, "refmod v4 header");
  require(b4.items[0].name == "hero" && std::fabs(b4.items[0].retention - 0.7f) < 1e-5f, "refmod v4 meta");
  require(b4.items[0].latent.size() == img.latent.size(), "refmod v4 latent size");
  for (std::size_t i = 0; i < img.latent.size(); ++i) {
    require(std::fabs(b4.items[0].latent[i] - img.latent[i]) < 1e-6f, "refmod v4 value match");
  }

  h3_refmod_vk::Item aud;
  aud.kind = h3_refmod_vk::Kind::audio;
  aud.c = 4;
  aud.t = 6;
  aud.name = "voice";
  aud.concept_type = "voice";
  aud.latent.assign(std::size_t(4 * 2 * 6), 0.25f);
  const std::vector<h3_refmod_vk::Item> pair = {img, aud};
  const fs::path p5 = scratch / "ref_v5.safetensors";
  h3_refmod_vk::save(p5, pair, Dtype::bf16);
  const auto b5 = h3_refmod_vk::load(p5);
  require(b5.format_version == 5 && b5.items.size() == 2, "refmod v5 bundle");
  require(b5.items[1].kind == h3_refmod_vk::Kind::audio && b5.items[1].t == 6, "refmod v5 audio item");
  std::printf("  [ok] RefMod v4/v5 cross-compatible roundtrip\n");
}

void test_h3_int8_convrot_slg_refs_gpu(vk::Context& ctx, vk_ops::Kernels& ops, const fs::path& scratch) {
  // Build a tiny H3 INT8 checkpoint with 2 blocks (with convrot on block 0, plain int8 on block 1) + audio stream.
  constexpr int D = 256, Inner = 256, Ffn = 256, HeadDim = 64, LatC = 4, VidIn = LatC * 4, AudIn = 8, TxtDim = 64;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.08f, 0.08f);

  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto add_f32 = [&](std::string name, std::vector<std::int64_t> shape, std::vector<float> vals) {
    store.emplace_back(vals.size() * sizeof(float));
    std::memcpy(store.back().data(), vals.data(), store.back().size());
    tensors.push_back({std::move(name), {Dtype::f32, std::move(shape), store.back().data(), store.back().size(), 0}});
  };
  auto add_bf16 = [&](std::string name, std::vector<std::int64_t> shape, float val = 0.02f) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    store.emplace_back(n * 2u);
    auto* p = reinterpret_cast<BF16*>(store.back().data());
    for (std::size_t i = 0; i < n; ++i) p[i] = host_dtype::float_to_bf16(val + 0.01f * dist(rng));
    tensors.push_back({std::move(name), {Dtype::bf16, std::move(shape), store.back().data(), store.back().size(), 0}});
  };
  auto add_int8 = [&](const std::string& stem, int rows, int cols, bool convrot) {
    store.emplace_back(std::size_t(rows) * cols);
    auto* q = reinterpret_cast<std::int8_t*>(store.back().data());
    for (std::size_t i = 0; i < std::size_t(rows) * cols; ++i) q[i] = static_cast<std::int8_t>((int(i % 15) - 7) * 3);
    tensors.push_back({stem + ".weight", {Dtype::i8, {rows, cols}, store.back().data(), store.back().size(), 0}});
    add_f32(stem + ".weight_scale", {rows}, std::vector<float>(std::size_t(rows), 0.005f));
    if (convrot) {
      const std::string meta = R"({"format":"int8","convrot":true})";
      store.emplace_back(meta.size());
      std::memcpy(store.back().data(), meta.data(), meta.size());
      tensors.push_back({stem + ".comfy_quant",
                         {Dtype::u8, {static_cast<std::int64_t>(meta.size())}, store.back().data(), store.back().size(), 0}});
    }
  };

  const std::string pfx = "model.diffusion_model.";
  add_f32(pfx + "adaln_t_table", {16, 8}, std::vector<float>(16 * 8, 0.1f));
  add_f32(pfx + "rope.inv_freq", {8}, {0.1f, 0.08f, 0.06f, 0.04f, 0.02f, 0.01f, 0.005f, 0.002f});
  add_bf16(pfx + "video_patch_proj.weight", {D, VidIn});
  add_bf16(pfx + "audio_patch_proj.weight", {D, AudIn});
  add_bf16(pfx + "condition_proj.weight", {D, TxtDim});
  add_bf16(pfx + "final_layer.norm.weight", {D}, 1.0f);
  add_bf16(pfx + "final_layer.adaln_proj.linear.weight", {2 * D, 8});
  add_bf16(pfx + "final_layer.video_out.weight", {VidIn, D});
  add_bf16(pfx + "final_layer.audio_out.weight", {AudIn, D});

  for (int b = 0; b < 2; ++b) {
    const std::string bp = pfx + "blocks." + std::to_string(b) + ".";
    add_bf16(bp + "norm1.weight", {D}, 1.0f);
    add_bf16(bp + "norm2.weight", {D}, 1.0f);
    add_bf16(bp + "attn.q_norm.weight", {HeadDim}, 1.0f);
    add_bf16(bp + "attn.k_norm.weight", {HeadDim}, 1.0f);
    add_bf16(bp + "adaln_proj.linear.weight", {18 * D, 8});
    const bool cr = (b == 0);
    add_int8(bp + "attn.qkv_proj", 3 * Inner, D, cr);
    add_int8(bp + "attn.out_proj", D, Inner, cr);
    add_int8(bp + "mlp.fc1", 2 * Ffn, D, cr);
    add_int8(bp + "mlp.fc2", D, Ffn, cr);
  }

  const fs::path ckpt = scratch / "h3_int8_convrot.safetensors";
  write_safetensors(ckpt, tensors, {});

  const auto dit = h3_vk::Dit::load(ctx, ckpt);
  require(dit.config().format == vk_nn::WeightFormat::int8 && dit.loaded_blocks() == 2, "H3 INT8 probed");

  const std::vector<float> vlat(std::size_t(LatC) * 1 * 2 * 2, 0.2f);
  const std::vector<float> alat(std::size_t(AudIn) * 2 * 2, -0.1f);
  const std::vector<float> txt(std::size_t(2) * TxtDim, 0.05f);

  const auto base = dit.forward_av_step(ctx, ops, vlat, alat, txt, 1, 2, 2, 2, 0.8f, 0.4f);
  require(base.video.size() == vlat.size() && base.audio.size() == alat.size(), "H3 INT8+convrot AV sizes");
  for (float v : base.video) require(std::isfinite(v), "H3 INT8 video finite");
  for (float v : base.audio) require(std::isfinite(v), "H3 INT8 audio finite");

  // Test SLG block skip changes output cleanly.
  h3_vk::ForwardOptions slg_opts;
  slg_opts.slg_block_mask = 1ULL << 1;
  const auto slg_out = dit.forward_av_step(ctx, ops, vlat, alat, txt, 1, 2, 2, 2, 0.8f, 0.4f, 12.0f, 3.0f, slg_opts);
  double diff = 0.0;
  for (std::size_t i = 0; i < base.video.size(); ++i) diff += std::abs(base.video[i] - slg_out.video[i]);
  require(diff > 1e-6, "H3 SLG skip block produces distinct output");

  // Test reference conditioning (video_ref + audio_ref) + dial_shift + StepCache hit.
  h3_vk::VideoRefLatent vref{vlat, 1, 2, 2, 0.9f};
  h3_vk::AudioRefLatent aref{alat, 2, 0.9f};
  std::vector<float> dshift(D, 0.01f);
  h3_vk::StepCacheState scache;
  scache.mode = h3_vk::StepCacheMode::tea;
  scache.threshold = 0.5f;
  h3_vk::ForwardOptions ref_opts;
  ref_opts.video_refs = std::span<const h3_vk::VideoRefLatent>(&vref, 1);
  ref_opts.audio_refs = std::span<const h3_vk::AudioRefLatent>(&aref, 1);
  ref_opts.dial_shift = dshift;
  ref_opts.step_cache = &scache;
  const auto ref1 = dit.forward_av_step(ctx, ops, vlat, alat, txt, 1, 2, 2, 2, 0.8f, 0.4f, 12.0f, 3.0f, ref_opts);
  const auto ref2 = dit.forward_av_step(ctx, ops, vlat, alat, txt, 1, 2, 2, 2, 0.8f, 0.4f, 12.0f, 3.0f, ref_opts);
  require(scache.hits == 1, "H3 StepCache hit on identical step input");
  require(ref1.video == ref2.video && ref1.audio == ref2.audio, "H3 StepCache returns exact cached output");

  for (auto mode : {h3_vk::StepCacheMode::taylor, h3_vk::StepCacheMode::liteca}) {
    h3_vk::StepCacheState sc;
    sc.mode = mode;
    sc.threshold = 0.5f;
    sc.alpha = 0.5f;
    h3_vk::ForwardOptions mo;
    mo.step_cache = &sc;
    const auto m1 = dit.forward_av_step(ctx, ops, vlat, alat, txt, 1, 2, 2, 2, 0.8f, 0.4f, 12.0f, 3.0f, mo);
    const auto m2 = dit.forward_av_step(ctx, ops, vlat, alat, txt, 1, 2, 2, 2, 0.6f, 0.3f, 12.0f, 3.0f, mo);
    const auto m3 = dit.forward_av_step(ctx, ops, vlat, alat, txt, 1, 2, 2, 2, 0.6f, 0.3f, 12.0f, 3.0f, mo);
    for (float v : m1.video) require(std::isfinite(v), "H3 StepCache m1 finite");
    for (float v : m2.video) require(std::isfinite(v), "H3 StepCache m2 finite");
    for (float v : m3.video) require(std::isfinite(v), "H3 StepCache m3 finite");
    require(sc.hits >= 1, "H3 StepCache taylor/liteca hit on repeated step");
  }
  std::printf("  [ok] H3 INT8+convrot256 + SLG + refs + dial + StepCache (tea/taylor/liteca) on Vulkan GPU\n");
}

void test_video_vae_encoder_gpu(vk::Context& ctx, vk_ops::Kernels& ops, const fs::path& scratch) {
  // Compact 2-level ResNet3D VideoEncoder (spatial downsample 2x2 = 4x, temporal 1x1 -> 1x).
  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto add_bf16 = [&](std::string name, std::vector<std::int64_t> shape, float val) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    store.emplace_back(n * 2u);
    auto* p = reinterpret_cast<BF16*>(store.back().data());
    for (std::size_t i = 0; i < n; ++i) p[i] = host_dtype::float_to_bf16(val);
    tensors.push_back({std::move(name), {Dtype::bf16, std::move(shape), store.back().data(), store.back().size(), 0}});
  };
  auto add_f32 = [&](std::string name, std::vector<std::int64_t> shape, float val) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    std::vector<float> v(n, val);
    store.emplace_back(n * sizeof(float));
    std::memcpy(store.back().data(), v.data(), store.back().size());
    tensors.push_back({std::move(name), {Dtype::f32, std::move(shape), store.back().data(), store.back().size(), 0}});
  };

  add_f32("latents_mean", {4}, 0.0f);
  add_f32("latents_std", {4}, 1.0f);
  add_bf16("encoder.conv_in.weight", {8, 3, 3, 3, 3}, 0.02f);
  add_bf16("encoder.conv_in.bias", {8}, 0.0f);
  // Level 0: 8 -> 8 + 2x spatial downsample
  add_bf16("encoder.down.0.block.0.norm1.weight", {8}, 1.0f);
  add_bf16("encoder.down.0.block.0.norm1.bias", {8}, 0.0f);
  add_bf16("encoder.down.0.block.0.conv1.weight", {8, 8, 3, 3, 3}, 0.01f);
  add_bf16("encoder.down.0.block.0.conv1.bias", {8}, 0.0f);
  add_bf16("encoder.down.0.block.0.norm2.weight", {8}, 1.0f);
  add_bf16("encoder.down.0.block.0.norm2.bias", {8}, 0.0f);
  add_bf16("encoder.down.0.block.0.conv2.weight", {8, 8, 3, 3, 3}, 0.01f);
  add_bf16("encoder.down.0.block.0.conv2.bias", {8}, 0.0f);
  add_bf16("encoder.down.0.downsample.conv.weight", {8, 8, 3, 3, 3}, 0.02f);
  add_bf16("encoder.down.0.downsample.conv.bias", {8}, 0.0f);

  add_bf16("encoder.norm_out.weight", {8}, 1.0f);
  add_bf16("encoder.norm_out.bias", {8}, 0.0f);
  add_bf16("encoder.conv_out.weight", {8, 8, 3, 3, 3}, 0.02f);
  add_bf16("encoder.conv_out.bias", {8}, 0.0f);
  add_bf16("quant_conv.weight", {8, 8, 1, 1, 1}, 0.05f);
  add_bf16("quant_conv.bias", {8}, 0.0f);

  const fs::path p = scratch / "vid_enc.safetensors";
  write_safetensors(p, tensors, {});

  const auto enc = h3_vae_vk::VideoEncoder::load(ctx, p);
  require(enc.config().latent_channels == 4 && enc.config().spatial_ratio == 2, "VideoEncoder probed");
  std::vector<std::uint8_t> img(8 * 8 * 3, 180);
  const auto lat = enc.encode_rgb24(ctx, ops, img.data(), 1, 8, 8);
  require(lat.size() == std::size_t(4 * 1 * 4 * 4), "VideoEncoder output shape [4,1,4,4]");
  for (float v : lat) require(std::isfinite(v), "VideoEncoder latent finite");
  std::vector<std::uint8_t> vid(std::size_t(5) * 8 * 8 * 3, 120);
  for (std::size_t i = 0; i < vid.size(); ++i) vid[i] = static_cast<std::uint8_t>((i * 13u) & 0xFFu);
  const auto vlat = enc.encode_rgb24(ctx, ops, vid.data(), 5, 8, 8);
  const int expected_lt = h3_vae_vk::VideoEncoder::latent_frames(5, enc.config().clip_length, enc.config().token_drop);
  require(vlat.size() == std::size_t(4) * expected_lt * 4 * 4, "VideoEncoder 5-frame CTHW output shape mismatch");
  for (float v : vlat) require(std::isfinite(v), "VideoEncoder 5-frame latent finite");
  std::printf("  [ok] H3 Video VAE Encoder (1f + 5f CTHW GroupNorm) on Vulkan GPU\n");
}

void test_audio_vae_encoder_gpu(vk::Context& ctx, vk_ops::Kernels& ops, const fs::path& scratch) {
  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto add_f32 = [&](std::string name, std::vector<std::int64_t> shape, float val) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    std::vector<float> v(n, val);
    store.emplace_back(n * sizeof(float));
    std::memcpy(store.back().data(), v.data(), store.back().size());
    tensors.push_back({std::move(name), {Dtype::f32, std::move(shape), store.back().data(), store.back().size(), 0}});
  };

  constexpr int C0 = 4, C1 = 64, LatC = 4, Stride = 2;
  add_f32("latents_mean", {LatC}, 0.0f);
  add_f32("latents_std", {LatC}, 1.0f);
  add_f32("encoder.block.0.weight", {C0, 1, 3}, 0.05f);
  add_f32("encoder.block.0.bias", {C0}, 0.0f);
  for (int u = 0; u < 3; ++u) {
    const std::string up = "encoder.block.1.block." + std::to_string(u) + ".block.";
    add_f32(up + "0.alpha", {1, C0, 1}, 1.0f);
    add_f32(up + "1.weight", {C0, C0, 3}, 0.02f);
    add_f32(up + "1.bias", {C0}, 0.0f);
    add_f32(up + "2.alpha", {1, C0, 1}, 1.0f);
    add_f32(up + "3.weight", {C0, C0, 1}, 0.02f);
    add_f32(up + "3.bias", {C0}, 0.0f);
  }
  add_f32("encoder.block.1.block.3.alpha", {1, C0, 1}, 1.0f);
  add_f32("encoder.block.1.block.4.weight", {C1, C0, 2 * Stride}, 0.02f);
  add_f32("encoder.block.1.block.4.bias", {C1}, 0.0f);
  add_f32("encoder.block.2.alpha", {1, C1, 1}, 1.0f);
  add_f32("encoder.block.3.weight", {C1, C1, 3}, 0.02f);
  add_f32("encoder.block.3.bias", {C1}, 0.0f);
  add_f32("pre_block.norm1.weight", {C1}, 1.0f);
  add_f32("pre_block.norm1.bias", {C1}, 0.0f);
  add_f32("pre_block.norm3.weight", {C1}, 1.0f);
  add_f32("pre_block.norm3.bias", {C1}, 0.0f);
  add_f32("pre_block.attn.qkv.weight", {3 * C1, C1}, 0.02f);
  add_f32("pre_block.attn.q_bias", {C1}, 0.0f);
  add_f32("pre_block.attn.zero_k_bias", {C1}, 0.0f);
  add_f32("pre_block.attn.v_bias", {C1}, 0.0f);
  add_f32("pre_block.proj.weight", {LatC, C1}, 0.02f);
  add_f32("pre_block.proj.bias", {LatC}, 0.0f);
  add_f32("pre_block.attn.proj.weight", {LatC, LatC}, 0.02f);
  add_f32("pre_block.attn.proj.bias", {LatC}, 0.0f);
  add_f32("pre_block.norm2.weight", {LatC}, 1.0f);
  add_f32("pre_block.norm2.bias", {LatC}, 0.0f);
  add_f32("pre_block.mlp.norm.weight", {LatC}, 1.0f);
  add_f32("pre_block.mlp.norm.bias", {LatC}, 0.0f);
  add_f32("pre_block.mlp.w0.weight", {2 * LatC, LatC}, 0.02f);
  add_f32("pre_block.mlp.w0.bias", {2 * LatC}, 0.0f);
  add_f32("pre_block.mlp.w1.weight", {2 * LatC, LatC}, 0.02f);
  add_f32("pre_block.mlp.w1.bias", {2 * LatC}, 0.0f);
  add_f32("pre_block.mlp.w2.weight", {LatC, 2 * LatC}, 0.02f);
  add_f32("pre_block.mlp.w2.bias", {LatC}, 0.0f);
  add_f32("mean_proj.weight", {LatC, LatC, 1}, 0.05f);
  add_f32("mean_proj.bias", {LatC}, 0.0f);

  const fs::path p = scratch / "aud_enc.safetensors";
  write_safetensors(p, tensors, {});

  const auto enc = h3_audio_vae_vk::Encoder::load(ctx, p);
  require(enc.config().channels == LatC && enc.config().step_samples == Stride, "AudioEncoder probed");
  std::vector<float> pcm(32 * 2, 0.1f);
  for (std::size_t i = 0; i < pcm.size(); ++i) pcm[i] = 0.05f * std::sin(0.3f * float(i));
  int steps = 0;
  const auto lat = enc.encode_pcm(ctx, ops, pcm.data(), 32, 2, 32000, steps);
  require(steps == 16 && lat.size() == std::size_t(LatC) * 2 * steps, "AudioEncoder output shape");
  for (float v : lat) require(std::isfinite(v), "AudioEncoder latent finite");

  std::vector<float> pcm_future = pcm;
  pcm_future[31 * 2] += 10.0f;
  pcm_future[31 * 2 + 1] -= 10.0f;
  int steps2 = 0;
  const auto lat_future = enc.encode_pcm(ctx, ops, pcm_future.data(), 32, 2, 32000, steps2);
  require(steps2 == steps, "AudioEncoder causal steps match");
  double max_t0_diff = 0.0;
  for (int ch = 0; ch < LatC * 2; ++ch) {
    max_t0_diff = std::max(max_t0_diff, std::abs(double(lat[std::size_t(ch) * steps]) -
                                                 double(lat_future[std::size_t(ch) * steps])));
  }
  require(max_t0_diff < 1e-5, "AudioEncoder pre_block attention must be causal (t=0 leaked from future sample)");
  std::printf("  [ok] H3 Audio VAE Encoder (causal pre_block + GEGLU) on Vulkan GPU\n");
}

void test_ideogram4_and_seedvr2_vaes_gpu(vk::Context& ctx, vk_ops::Kernels& ops, const fs::path& scratch) {
  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto add_bf16 = [&](std::string name, std::vector<std::int64_t> shape, float val) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    store.emplace_back(n * 2u);
    auto* p = reinterpret_cast<BF16*>(store.back().data());
    for (std::size_t i = 0; i < n; ++i) p[i] = host_dtype::float_to_bf16(val);
    tensors.push_back({std::move(name), {Dtype::bf16, std::move(shape), store.back().data(), store.back().size(), 0}});
  };

  auto push_res2d = [&](const std::string& pfx, int c) {
    add_bf16(pfx + ".norm1.weight", {c}, 1.0f);
    add_bf16(pfx + ".norm1.bias", {c}, 0.0f);
    add_bf16(pfx + ".conv1.weight", {c, c, 3, 3}, 0.02f);
    add_bf16(pfx + ".conv1.bias", {c}, 0.0f);
    add_bf16(pfx + ".norm2.weight", {c}, 1.0f);
    add_bf16(pfx + ".norm2.bias", {c}, 0.0f);
    add_bf16(pfx + ".conv2.weight", {c, c, 3, 3}, 0.02f);
    add_bf16(pfx + ".conv2.bias", {c}, 0.0f);
  };

  add_bf16("decoder.conv_in.weight", {8, 4, 3, 3}, 0.05f);
  add_bf16("decoder.conv_in.bias", {8}, 0.0f);
  push_res2d("decoder.mid.block_1", 8);
  add_bf16("decoder.mid.attn_1.norm.weight", {8}, 1.0f);
  add_bf16("decoder.mid.attn_1.norm.bias", {8}, 0.0f);
  add_bf16("decoder.mid.attn_1.q.weight", {8, 8, 1, 1}, 0.1f);
  add_bf16("decoder.mid.attn_1.q.bias", {8}, 0.0f);
  add_bf16("decoder.mid.attn_1.k.weight", {8, 8, 1, 1}, 0.1f);
  add_bf16("decoder.mid.attn_1.k.bias", {8}, 0.0f);
  add_bf16("decoder.mid.attn_1.v.weight", {8, 8, 1, 1}, 0.1f);
  add_bf16("decoder.mid.attn_1.v.bias", {8}, 0.0f);
  add_bf16("decoder.mid.attn_1.proj_out.weight", {8, 8, 1, 1}, 0.25f);
  add_bf16("decoder.mid.attn_1.proj_out.bias", {8}, 0.05f);
  push_res2d("decoder.mid.block_2", 8);
  for (int lvl = 0; lvl < 4; ++lvl) {
    const std::string p = "decoder.up." + std::to_string(lvl);
    for (int bi = 0; bi < 3; ++bi) push_res2d(p + ".block." + std::to_string(bi), 8);
    if (lvl != 0) {
      add_bf16(p + ".upsample.conv.weight", {8, 8, 3, 3}, 0.02f);
      add_bf16(p + ".upsample.conv.bias", {8}, 0.0f);
    }
  }
  add_bf16("decoder.norm_out.weight", {8}, 1.0f);
  add_bf16("decoder.norm_out.bias", {8}, 0.0f);
  add_bf16("decoder.conv_out.weight", {3, 8, 3, 3}, 0.05f);
  add_bf16("decoder.conv_out.bias", {3}, 0.0f);

  const fs::path p_id = scratch / "ideogram4_vae_midattn.safetensors";
  write_safetensors(p_id, tensors, {});
  const auto id_dec = ideogram4_vae_vk::Decoder::load(ctx, p_id);
  std::vector<float> id_lat(4 * 2 * 2, 0.5f);
  const auto id_rgb = id_dec.decode_rgb24(ctx, ops, id_lat, 2, 2);
  require(id_rgb.size() == std::size_t(16 * 16 * 3), "Ideogram4 VAE mid_attn RGB size");
  std::printf("  [ok] Ideogram4 VAE mid_attn_1 on Vulkan GPU\n");

  store.clear();
  tensors.clear();
  auto push_res3d = [&](const std::string& pfx, int c) {
    add_bf16(pfx + ".norm1.weight", {c}, 1.0f);
    add_bf16(pfx + ".norm1.bias", {c}, 0.0f);
    add_bf16(pfx + ".conv1.weight", {c, c, 3, 3, 3}, 0.01f);
    add_bf16(pfx + ".conv1.bias", {c}, 0.0f);
    add_bf16(pfx + ".norm2.weight", {c}, 1.0f);
    add_bf16(pfx + ".norm2.bias", {c}, 0.0f);
    add_bf16(pfx + ".conv2.weight", {c, c, 3, 3, 3}, 0.01f);
    add_bf16(pfx + ".conv2.bias", {c}, 0.0f);
  };
  add_bf16("decoder.conv_in.weight", {8, 4, 3, 3, 3}, 0.05f);
  add_bf16("decoder.conv_in.bias", {8}, 0.0f);
  push_res3d("decoder.mid_block.resnets.0", 8);
  push_res3d("decoder.up_blocks.0.resnets.0", 8);
  add_bf16("decoder.up_blocks.0.upsamplers.0.upsample_conv.weight", {32, 8, 3, 3, 3}, 0.02f);
  add_bf16("decoder.up_blocks.0.upsamplers.0.upsample_conv.bias", {32}, 0.0f);
  add_bf16("decoder.conv_norm_out.weight", {8}, 1.0f);
  add_bf16("decoder.conv_norm_out.bias", {8}, 0.0f);
  add_bf16("decoder.conv_out.weight", {3, 8, 3, 3, 3}, 0.05f);
  add_bf16("decoder.conv_out.bias", {3}, 0.0f);

  const fs::path p_sv = scratch / "seedvr2_vae_ps.safetensors";
  write_safetensors(p_sv, tensors, {});
  const auto sv_dec = seedvr2_vae_vk::Decoder::load(ctx, p_sv);
  std::vector<float> sv_lat(4 * 2 * 4 * 4, 0.25f);
  const auto sv_rgb = sv_dec.decode_rgb24(ctx, ops, sv_lat, 2, 4, 4);
  require(sv_rgb.size() == std::size_t(2 * 8 * 8 * 3), "SeedVR2 VAE pixel_shuffle 2x spatial upsample size");
  std::printf("  [ok] SeedVR2 VAE mid_block + pixel_shuffle upsampler on Vulkan GPU\n");
}

void test_taeh3_vk_decoder_gpu(vk::Context& ctx, vk_ops::Kernels& ops, const fs::path& scratch) {
  std::vector<std::vector<std::byte>> store;
  std::vector<std::pair<std::string, TensorView>> tensors;
  auto add_i8 = [&](std::string name, std::vector<std::int64_t> shape, std::int8_t val, float sc) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    store.emplace_back(n);
    std::memset(store.back().data(), static_cast<unsigned char>(val), n);
    tensors.push_back({name, {Dtype::i8, shape, store.back().data(), store.back().size(), 0}});
    const std::size_t k = static_cast<std::size_t>(shape[0]);
    std::vector<float> scales(k, sc);
    store.emplace_back(k * sizeof(float));
    std::memcpy(store.back().data(), scales.data(), store.back().size());
    tensors.push_back({name + "_scale", {Dtype::f32, {shape[0]}, store.back().data(), store.back().size(), 0}});
  };
  auto add_f16 = [&](std::string name, std::vector<std::int64_t> shape, float val) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    store.emplace_back(n * 2u);
    auto* p = reinterpret_cast<FP16*>(store.back().data());
    for (std::size_t i = 0; i < n; ++i) p[i] = host_dtype::float_to_fp16(val);
    tensors.push_back({std::move(name), {Dtype::f16, std::move(shape), store.back().data(), store.back().size(), 0}});
  };

  add_i8("decoder.1.weight", {256, 24, 3, 3}, 1, 0.002f);
  add_f16("decoder.1.bias", {256}, 0.05f);
  constexpr std::array<int, 3> k_c = {256, 128, 64};
  constexpr std::array<int, 3> k_oc = {128, 64, 64};
  constexpr std::array<int, 3> k_ts = {1, 2, 2};
  constexpr std::array<int, 3> k_bb = {3, 9, 15};
  constexpr std::array<int, 3> k_tg = {7, 13, 19};
  constexpr std::array<int, 3> k_dn = {8, 14, 20};
  for (int s = 0; s < 3; ++s) {
    for (int b = 0; b < 3; ++b) {
      const std::string pfx = "decoder." + std::to_string(k_bb[s] + b) + ".conv.";
      add_i8(pfx + "0.weight", {k_c[s], k_c[s] * 2, 3, 3}, 1, 0.0005f);
      add_f16(pfx + "0.bias", {k_c[s]}, 0.0f);
      add_i8(pfx + "2.weight", {k_c[s], k_c[s], 3, 3}, 1, 0.0005f);
      add_f16(pfx + "2.bias", {k_c[s]}, 0.0f);
      add_i8(pfx + "4.weight", {k_c[s], k_c[s], 3, 3}, 1, 0.0005f);
      add_f16(pfx + "4.bias", {k_c[s]}, 0.0f);
    }
    add_i8("decoder." + std::to_string(k_tg[s]) + ".conv.weight", {k_c[s] * k_ts[s], k_c[s], 1, 1}, 1, 0.002f);
    add_i8("decoder." + std::to_string(k_dn[s]) + ".weight", {k_oc[s], k_c[s], 3, 3}, 1, 0.001f);
  }
  add_i8("decoder.22.weight", {12, 64, 3, 3}, 1, 0.002f);
  add_f16("decoder.22.bias", {12}, 0.5f);

  const fs::path tae_p = scratch / "taeh3_decoder_int8.safetensors";
  write_safetensors(tae_p, tensors, {});
  require(tae_vk::Decoder::is_taeh3_file(tae_p), "tae_vk::is_taeh3_file accepts valid INT8 TAEH3");
  const fs::path bad_p = scratch / "not_tae.safetensors";
  {
    std::vector<float> dummy(4, 0.0f);
    const std::vector<std::pair<std::string, TensorView>> bad_ts = {
        {"foo", {Dtype::f32, {4}, reinterpret_cast<const std::byte*>(dummy.data()), 16, 0}},
    };
    write_safetensors(bad_p, bad_ts, {});
  }
  require(!tae_vk::Decoder::is_taeh3_file(bad_p), "tae_vk::is_taeh3_file rejects non-TAEH3 file");

  const auto dec = tae_vk::Decoder::load(ctx, tae_p);
  std::vector<float> lat(std::size_t(24) * 6 * 2 * 2, 0.25f);
  const auto r6 = dec.decode_video(ctx, ops, lat.data(), 6, 2, 2, 6.0f);
  require(r6.width == 32 && r6.height == 32 && r6.frame_count == 5 &&
              r6.rgb.size() == std::size_t(5 * 32 * 32 * 3),
          "TAEH3 6fps subsampled multi-chunk decode shape");
  const auto r75 = dec.decode_video(ctx, ops, lat.data(), 6, 2, 2, 7.5f);
  require(r75.width == 32 && r75.height == 32 && r75.frame_count == 6 &&
              r75.rgb.size() == std::size_t(6 * 32 * 32 * 3),
          "TAEH3 7.5fps native-rate multi-chunk decode shape");
  const auto r24 = dec.decode_video(ctx, ops, lat.data(), 6, 2, 2, 24.0f);
  require(r24.width == 32 && r24.height == 32 && r24.frame_count == 18 &&
              r24.rgb.size() == std::size_t(18 * 32 * 32 * 3),
          "TAEH3 24fps temporal 4x decode shape");
  bool any_nonzero = false;
  for (std::uint8_t px : r24.rgb) {
    if (px > 0) {
      any_nonzero = true;
      break;
    }
  }
  require(any_nonzero, "TAEH3 decoded RGB must be non-zero");
  std::printf("  [ok] H3 TAEH3 INT8 Vulkan GPU decoder (multi-chunk 6fps + 24fps)\n");
}

void test_av_latent_slice_and_stitch(const fs::path& scratch) {
  namespace av = models::h3::av_latent;
  auto make_seg = [](int t, int h, int w, int audio_t, float seed_val) {
    av::Data d;
    d.info.t = t;
    d.info.h = h;
    d.info.w = w;
    d.info.frames = (t == 1) ? 1 : ((t - 2) / 5) * 17 + 5;
    d.info.audio_t = audio_t;
    d.video.resize(std::size_t(24) * t * h * w);
    for (int c = 0; c < 24; ++c) {
      for (int ti = 0; ti < t; ++ti) {
        for (int p = 0; p < h * w; ++p) {
          d.video[(std::size_t(c) * t + ti) * (h * w) + p] = seed_val + 0.01f * float(ti) + 0.001f * float(c + p);
        }
      }
    }
    if (audio_t > 0) {
      d.audio.resize(std::size_t(64) * audio_t);
      for (int r = 0; r < 64; ++r) {
        for (int ai = 0; ai < audio_t; ++ai) {
          d.audio[std::size_t(r) * audio_t + ai] = seed_val * 0.5f + 0.005f * float(ai) + 0.001f * float(r);
        }
      }
    }
    return d;
  };

  const av::Data seg1 = make_seg(12, 2, 2, 65, 1.0f);
  const fs::path p1 = scratch / "av_seg1.safetensors";
  av::write(p1, seg1, "h3");
  const av::Data rd1 = av::read(p1);
  require(rd1.info.t == 12 && rd1.info.frames == 39 && rd1.info.audio_t == 65, "av_latent roundtrip info");

  const av::Data tail = av::slice(rd1, 22, true, true);
  require(tail.info.t == 7 && tail.info.frames == 22 && tail.info.audio_t == 37, "av_latent tail slice 22f");

  av::Data seg2 = make_seg(12, 2, 2, 65, 2.0f);
  const std::size_t hw = 4;
  for (int c = 0; c < 24; ++c) {
    std::copy_n(tail.video.data() + std::size_t(c) * 7 * hw, 7 * hw, seg2.video.data() + std::size_t(c) * 12 * hw);
  }
  for (int r = 0; r < 64; ++r) {
    std::copy_n(tail.audio.data() + std::size_t(r) * 37, 37, seg2.audio.data() + std::size_t(r) * 65);
  }

  const std::array<av::Data, 2> segs = {rd1, seg2};
  const av::StitchResult st = av::stitch(segs);
  require(st.overlap_frames.size() == 1 && st.overlap_frames[0] == 22, "av_latent auto-detected 22f overlap");
  require(st.data.info.t == 17 && st.data.info.frames == 56 && st.data.info.audio_t == 93,
          "av_latent stitched 39f+39f-22f=56f");

  av::Data incomplete = rd1;
  incomplete.info.has_audio_state = true;
  incomplete.audio_state = rd1.audio;
  bool threw = false;
  try {
    (void)av::slice(incomplete, 22, true, true);
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, "av_latent rejects slicing incomplete audio_state latent");
  std::printf("  [ok] H3 av_latent write/read/slice/stitch (auto-overlap + audio)\n");
}

void test_ideogram4_snapback() {
  std::vector<std::uint8_t> ref(16 * 16 * 3, 100);
  std::vector<std::uint8_t> gen = ref;
  for (int y = 6; y < 10; ++y) {
    for (int x = 6; x < 10; ++x) {
      gen[(std::size_t(y) * 16 + x) * 3 + 0] = 240;
    }
  }
  const auto out = models::ideogram4::apply_snapback(gen.data(), ref.data(), 16, 16);
  require(out.size() == gen.size(), "snapback preserves size");
  require(out[0] == 100, "snapback preserves unchanged background corner");
  std::printf("  [ok] Ideogram 4.6 snapback preservation\n");
}

}

int main() {
  const fs::path scratch = fs::temp_directory_path() / ("tela_vk_parity_" + std::to_string(os::process_id()));
  fs::create_directories(scratch);
  try {
    test_all_10_samplers();
    test_guidance_and_slg();
    test_refmod_v4_v5_roundtrip(scratch);
    test_av_latent_slice_and_stitch(scratch);
    test_ideogram4_snapback();

    const auto devs = vk::enumerate_devices();
    if (devs.empty()) {
      std::printf("vk_parity: no Vulkan device, skipping GPU tests\n");
      fs::remove_all(scratch);
      return 77;
    }
    vk::Context ctx(0);
    vk_ops::Kernels ops(ctx);
    test_h3_int8_convrot_slg_refs_gpu(ctx, ops, scratch);
    test_video_vae_encoder_gpu(ctx, ops, scratch);
    test_audio_vae_encoder_gpu(ctx, ops, scratch);
    test_ideogram4_and_seedvr2_vaes_gpu(ctx, ops, scratch);
    test_taeh3_vk_decoder_gpu(ctx, ops, scratch);
  } catch (const std::exception& e) {
    std::error_code ec;
    fs::remove_all(scratch, ec);
    std::fprintf(stderr, "vk_parity: FAIL: %s\n", e.what());
    return 1;
  }
  std::error_code ec;
  fs::remove_all(scratch, ec);
  std::printf("vk_parity: PASS\n");
  return 0;
}
