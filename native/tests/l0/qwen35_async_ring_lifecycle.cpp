#include "common/l0_harness.h"

#include "core/admission.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/os.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "models/qwen35/qwen35.h"
#include "models/qwen35/weights.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace tela::test::l0;
namespace fs = std::filesystem;

constexpr std::size_t MiB = std::size_t(1) << 20;
constexpr std::size_t GiB = std::size_t(1) << 30;

std::size_t ledger_device_owned_bytes() {
  std::size_t total = 0;
  for (const auto& lim : tela::cuda::memory_ledger().snapshot().limits) {
    if (lim.resource.kind == tela::admission::ResourceKind::device) total += lim.account.owned_bytes;
  }
  return total;
}

std::size_t ledger_pin_owned_bytes() {
  std::size_t total = 0;
  for (const auto& lim : tela::cuda::memory_ledger().snapshot().limits) {
    if (lim.resource.kind == tela::admission::ResourceKind::pin) total += lim.account.owned_bytes;
  }
  return total;
}

fs::path build_mini_multimodal_checkpoint(const fs::path& dir, const char* filename, int num_layers, bool f32_weights) {
  Rng rng(0x35A57C01ULL);
  constexpr int hidden = 256;
  constexpr int inter = 512;
  constexpr int vocab = 128;
  constexpr int q_heads = 4;
  constexpr int kv_heads = 2;
  constexpr int head_dim = 256;
  constexpr int gdn_k_heads = 2;
  constexpr int gdn_v_heads = 4;
  constexpr int gdn_head_dim = 128;
  constexpr int gdn_conv_k = 4;
  constexpr float eps = 1e-6f;
  constexpr float rope_theta = 10000000.0f;

  const int gdn_qkv_dim = (2 * gdn_k_heads + gdn_v_heads) * gdn_head_dim;
  const int gdn_val_dim = gdn_v_heads * gdn_head_dim;
  const int q_dim = q_heads * head_dim;
  const int kv_dim = kv_heads * head_dim;

  constexpr int v_depth = 2;
  constexpr int v_hidden = 144;
  constexpr int v_heads = 2;
  constexpr int v_ffn = 288;
  constexpr int v_patch = 16;
  constexpr int v_tpatch = 2;
  constexpr int v_merge = 2;
  constexpr int v_pos_grid = 4;
  constexpr int v_merged_cols = v_hidden * v_merge * v_merge;

  struct T {
    std::string name;
    tela::Dtype dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::byte> bytes;
  };
  std::vector<T> store;
  auto push_bf16 = [&](std::string name, std::vector<std::int64_t> shape, double scale) {
    std::size_t n = 1;
    for (auto d : shape) n *= static_cast<std::size_t>(d);
    const auto vals = randn_bf16(rng, n, scale);
    if (f32_weights) {
      std::vector<std::byte> raw(n * sizeof(float));
      auto* dst = reinterpret_cast<float*>(raw.data());
      for (std::size_t i = 0; i < n; ++i) dst[i] = tela::bf16::to_f32(vals[i]);
      store.push_back({std::move(name), tela::Dtype::f32, std::move(shape), std::move(raw)});
      return;
    }
    std::vector<std::byte> raw(n * sizeof(__nv_bfloat16));
    std::memcpy(raw.data(), vals.data(), raw.size());
    store.push_back({std::move(name), tela::Dtype::bf16, std::move(shape), std::move(raw)});
  };
  auto push_f32 = [&](std::string name, std::vector<std::int64_t> shape, const std::vector<float>& vals) {
    std::vector<std::byte> raw(vals.size() * sizeof(float));
    std::memcpy(raw.data(), vals.data(), raw.size());
    store.push_back({std::move(name), tela::Dtype::f32, std::move(shape), std::move(raw)});
  };

  const std::string pfx = "model.language_model.";
  push_bf16(pfx + "embed_tokens.weight", {vocab, hidden}, 0.2);
  push_f32(pfx + "norm.weight", {hidden}, std::vector<float>(static_cast<std::size_t>(hidden), 0.1f));

  for (int l = 0; l < num_layers; ++l) {
    const bool is_gdn = ((l + 1) % 4) != 0;
    const std::string lp = pfx + "layers." + std::to_string(l) + ".";
    push_f32(lp + "input_layernorm.weight", {hidden}, randn(rng, static_cast<std::size_t>(hidden), 0.05));
    push_f32(lp + "post_attention_layernorm.weight", {hidden}, randn(rng, static_cast<std::size_t>(hidden), 0.05));
    if (is_gdn) {
      const std::string gp = lp + "linear_attn.";
      push_bf16(gp + "in_proj_qkv.weight", {gdn_qkv_dim, hidden}, 0.04);
      push_bf16(gp + "in_proj_z.weight", {gdn_val_dim, hidden}, 0.04);
      push_bf16(gp + "in_proj_a.weight", {gdn_v_heads, hidden}, 0.04);
      push_bf16(gp + "in_proj_b.weight", {gdn_v_heads, hidden}, 0.04);
      push_bf16(gp + "out_proj.weight", {hidden, gdn_val_dim}, 0.04);
      push_f32(gp + "conv1d.weight", {gdn_qkv_dim, 1, gdn_conv_k},
               randn(rng, sz(gdn_qkv_dim, gdn_conv_k), 0.2));
      push_f32(gp + "A_log", {gdn_v_heads}, rand_uniform_vec(rng, static_cast<std::size_t>(gdn_v_heads), -2.5, -0.5));
      push_f32(gp + "dt_bias", {gdn_v_heads}, randn(rng, static_cast<std::size_t>(gdn_v_heads), 0.2));
      push_f32(gp + "norm.weight", {gdn_head_dim},
               rand_uniform_vec(rng, static_cast<std::size_t>(gdn_head_dim), 0.8, 1.2));
    } else {
      const std::string ap = lp + "self_attn.";
      push_bf16(ap + "q_proj.weight", {2 * q_dim, hidden}, 0.04);
      push_bf16(ap + "k_proj.weight", {kv_dim, hidden}, 0.04);
      push_bf16(ap + "v_proj.weight", {kv_dim, hidden}, 0.04);
      push_bf16(ap + "o_proj.weight", {hidden, q_dim}, 0.04);
      push_f32(ap + "q_norm.weight", {head_dim}, randn(rng, static_cast<std::size_t>(head_dim), 0.05));
      push_f32(ap + "k_norm.weight", {head_dim}, randn(rng, static_cast<std::size_t>(head_dim), 0.05));
    }
    const std::string mp = lp + "mlp.";
    push_bf16(mp + "gate_proj.weight", {inter, hidden}, 0.04);
    push_bf16(mp + "up_proj.weight", {inter, hidden}, 0.04);
    push_bf16(mp + "down_proj.weight", {hidden, inter}, 0.04);
  }

  const std::string vp = "model.visual.";
  push_bf16(vp + "patch_embed.proj.weight", {v_hidden, 3, v_tpatch, v_patch, v_patch}, 0.02);
  push_bf16(vp + "patch_embed.proj.bias", {v_hidden}, 0.01);
  push_bf16(vp + "pos_embed.weight", {v_pos_grid * v_pos_grid, v_hidden}, 0.05);
  for (int b = 0; b < v_depth; ++b) {
    const std::string bp = vp + "blocks." + std::to_string(b) + ".";
    push_bf16(bp + "norm1.weight", {v_hidden}, 0.1);
    push_bf16(bp + "norm1.bias", {v_hidden}, 0.01);
    push_bf16(bp + "norm2.weight", {v_hidden}, 0.1);
    push_bf16(bp + "norm2.bias", {v_hidden}, 0.01);
    push_bf16(bp + "attn.qkv.weight", {3 * v_hidden, v_hidden}, 0.03);
    push_bf16(bp + "attn.qkv.bias", {3 * v_hidden}, 0.01);
    push_bf16(bp + "attn.proj.weight", {v_hidden, v_hidden}, 0.03);
    push_bf16(bp + "attn.proj.bias", {v_hidden}, 0.01);
    push_bf16(bp + "mlp.linear_fc1.weight", {v_ffn, v_hidden}, 0.03);
    push_bf16(bp + "mlp.linear_fc1.bias", {v_ffn}, 0.01);
    push_bf16(bp + "mlp.linear_fc2.weight", {v_hidden, v_ffn}, 0.03);
    push_bf16(bp + "mlp.linear_fc2.bias", {v_hidden}, 0.01);
  }
  push_bf16(vp + "merger.norm.weight", {v_hidden}, 0.1);
  push_bf16(vp + "merger.norm.bias", {v_hidden}, 0.01);
  push_bf16(vp + "merger.linear_fc1.weight", {v_merged_cols, v_merged_cols}, 0.02);
  push_bf16(vp + "merger.linear_fc1.bias", {v_merged_cols}, 0.01);
  push_bf16(vp + "merger.linear_fc2.weight", {hidden, v_merged_cols}, 0.02);
  push_bf16(vp + "merger.linear_fc2.bias", {hidden}, 0.01);

  std::vector<std::pair<std::string, tela::TensorView>> views;
  views.reserve(store.size());
  for (const T& t : store) {
    views.push_back({t.name, tela::TensorView{t.dtype, t.shape, t.bytes.data(), t.bytes.size(), 0}});
  }
  const fs::path ckpt_path = dir / filename;
  tela::write_safetensors(ckpt_path, views);

  nlohmann::json cfg_json = {
      {"text_config",
       {{"num_hidden_layers", num_layers},
        {"hidden_size", hidden},
        {"intermediate_size", inter},
        {"vocab_size", vocab},
        {"num_attention_heads", q_heads},
        {"num_key_value_heads", kv_heads},
        {"head_dim", head_dim},
        {"full_attention_interval", 4},
        {"attn_output_gate", true},
        {"rms_norm_eps", eps},
        {"linear_num_key_heads", gdn_k_heads},
        {"linear_num_value_heads", gdn_v_heads},
        {"linear_key_head_dim", gdn_head_dim},
        {"linear_conv_kernel_dim", gdn_conv_k},
        {"rope_parameters", {{"rope_theta", rope_theta}, {"partial_rotary_factor", 0.25}}}}},
      {"vision_config",
       {{"depth", v_depth},
        {"hidden_size", v_hidden},
        {"num_heads", v_heads},
        {"intermediate_size", v_ffn},
        {"out_hidden_size", hidden},
        {"patch_size", v_patch},
        {"temporal_patch_size", v_tpatch},
        {"spatial_merge_size", v_merge}}}};
  std::ofstream cf(dir / "config.json");
  cf << cfg_json.dump(2);
  cf.flush();
  TELA_TEST_CHECK(cf.good());
  return ckpt_path;
}

std::size_t calibrate_double_buffer_budget(int dev, std::size_t min_usable, std::size_t max_usable) {
  std::size_t lo = 0;
  std::size_t hi = 4 * GiB;
  while (tela::vram::usable_bytes(dev, 0, hi, 0) < min_usable && hi < 64 * GiB) hi *= 2;
  for (int it = 0; it < 48; ++it) {
    const std::size_t mid = lo + (hi - lo) / 2;
    const std::size_t u = tela::vram::usable_bytes(dev, 0, mid, 0);
    if (u < min_usable) lo = mid + 1;
    else hi = mid;
  }
  const std::size_t u_found = tela::vram::usable_bytes(dev, 0, hi, 0);
  TELA_TEST_CHECK(u_found >= min_usable && u_found < max_usable);
  return hi;
}

void assert_bit_exact(const tela::qwen35::EncodeResult& a, const tela::qwen35::EncodeResult& b) {
  TELA_TEST_EQ(a.tokens, b.tokens);
  TELA_TEST_EQ(a.hidden, b.hidden);
  TELA_TEST_EQ(a.taps.size(), b.taps.size());
  for (std::size_t i = 0; i < a.taps.size(); ++i) {
    TELA_TEST_EQ(a.taps[i].size(), b.taps[i].size());
    TELA_TEST_CHECK(std::memcmp(a.taps[i].data(), b.taps[i].data(), a.taps[i].size() * sizeof(__nv_bfloat16)) == 0);
  }
}

void test_async_double_buffer_parity_fallback_and_unwind(GpuContext& ctx) {
  const ::check::ScratchDir tmp("tela_qwen35_async_ring");
  const fs::path ckpt_path = build_mini_multimodal_checkpoint(tmp.dir, "mini_8l.safetensors", 8, false);

  const tela::checkpoint::Meta meta = tela::checkpoint::probe(ckpt_path);
  const tela::qwen35::Config cfg = tela::qwen35::Config::probe(meta);
  const tela::qwen35::detail::ModelPlan plan = tela::qwen35::detail::build_model_plan(meta, cfg, cfg.num_layers);

  const std::vector<std::int32_t> ids = {1, 2, 3, 3, 3, 3, 4, 5, 9, 17, 23, 31};
  const std::vector<std::int32_t> pos_t = {0, 1, 2, 2, 2, 2, 4, 5, 6, 7, 8, 9};
  const std::vector<std::int32_t> pos_h = {0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9};
  const std::vector<std::int32_t> pos_w = {0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 9};
  const std::array<int, 4> tap_layers = {0, 2, 5, 7};
  std::vector<std::uint8_t> img(64u * 64u * 3u, 117u);
  const std::array<tela::qwen35::ImageRef, 1> imgs = {{{img.data(), 64, 64, 2, 4, 4}}};

  const tela::qwen35::EncodeRequest req{ids, tap_layers, false, imgs, pos_t, pos_h, pos_w, nullptr};

  auto enc = tela::qwen35::Encoder::open(ckpt_path);
  TELA_TEST_CHECK(enc != nullptr && enc->has_vision());

  const std::size_t pin_before = ledger_pin_owned_bytes();
  const auto vis_only = enc->encode_vision(imgs, ctx.stream.get());
  TELA_TEST_CHECK(vis_only.rows > 0 && vis_only.dim == cfg.hidden);
  TELA_TEST_CHECK(ledger_pin_owned_bytes() - pin_before < tela::PinnedUploader::k_min_slot_bytes);
  enc->evict();
  TELA_TEST_EQ(ledger_pin_owned_bytes(), pin_before);

  const auto out_resident = enc->encode(req, ctx.stream.get());
  TELA_TEST_CHECK(!enc->is_streamed() && !enc->is_double_buffered());
  TELA_TEST_CHECK(ledger_pin_owned_bytes() - pin_before < tela::PinnedUploader::k_min_slot_bytes);
  enc->evict();
  TELA_TEST_EQ(ledger_pin_owned_bytes(), pin_before);
  std::printf("PASS qwen35 uploader staging pin hygiene after encode_vision & resident encode\n");

  {
    tela::qwen35::OpenOptions trim_opts{};
    trim_opts.max_layers = 3;
    auto enc_trim = tela::qwen35::Encoder::open(ckpt_path, {}, trim_opts);
    TELA_TEST_EQ(enc_trim->loaded_layers(), 3);
    const std::array<int, 2> trim_taps = {0, 2};
    tela::qwen35::EncodeRequest trim_req = req;
    trim_req.tap_layers = trim_taps;
    const auto out_trim = enc_trim->encode(trim_req, ctx.stream.get());
    TELA_TEST_EQ(out_trim.taps.size(), 2u);
    for (std::size_t ti = 0; ti < 2u; ++ti) {
      TELA_TEST_CHECK(std::memcmp(out_resident.taps[ti].data(), out_trim.taps[ti].data(),
                                  out_trim.taps[ti].size() * sizeof(__nv_bfloat16)) == 0);
    }
    enc_trim->evict();
  }

  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  const std::size_t double_floor = 2 * plan.max_layer_bytes + 4 * MiB;
  const std::size_t resident_ceil = plan.total_layer_bytes;
  TELA_TEST_CHECK(double_floor < resident_ceil);
  const std::size_t db_budget = calibrate_double_buffer_budget(dev, double_floor, resident_ceil);

  enc->set_vram_budget(db_budget);
  const auto out_async_warm = enc->encode(req, ctx.stream.get());
  TELA_TEST_CHECK(enc->is_streamed() && enc->is_double_buffered());
  assert_bit_exact(out_resident, out_async_warm);
  enc->evict();

  const std::size_t ledger_before = ledger_device_owned_bytes();
  std::size_t free_before = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_before, &total_vram));
  VramScope vram;

  const auto out_async_db = enc->encode(req, ctx.stream.get());
  TELA_TEST_CHECK(enc->is_streamed() && enc->is_double_buffered());
  assert_bit_exact(out_resident, out_async_db);
  std::printf("PASS qwen35 async_double_buffer bit-exact vs resident (budget=%zu MiB)\n", db_budget / MiB);

  const auto out_default_stream = enc->encode(req, nullptr);
  TELA_TEST_CHECK(enc->is_streamed() && enc->is_double_buffered());
  assert_bit_exact(out_resident, out_default_stream);
  std::printf("PASS qwen35 async_double_buffer default stream (nullptr) bit-exact\n");

  {
    const std::array<int, 1> tap0 = {0};
    tela::qwen35::EncodeRequest tap0_req = req;
    tap0_req.tap_layers = tap0;
    enc->set_vram_budget(0u);
    const auto out_tap0_resident = enc->encode(tap0_req, ctx.stream.get());
    TELA_TEST_CHECK(!enc->is_streamed() && !enc->is_double_buffered());
    enc->set_vram_budget(db_budget);
    const auto out_tap0_db = enc->encode(tap0_req, ctx.stream.get());
    TELA_TEST_CHECK(enc->is_streamed() && enc->is_double_buffered());
    assert_bit_exact(out_tap0_resident, out_tap0_db);
    std::printf("PASS qwen35 async_double_buffer tap_layers={0} (max_layer==0) bit-exact\n");
  }

  {
    const tela::qwen35::EncodeRequest text_only_req{ids, tap_layers, false, {}, {}, {}, {}, nullptr};
    enc->set_vram_budget(0u);
    const auto out_text_resident = enc->encode(text_only_req, ctx.stream.get());
    enc->set_vram_budget(1u);
    const auto out_sync_vram = enc->encode(text_only_req, ctx.stream.get());
    TELA_TEST_CHECK(enc->is_streamed() && !enc->is_double_buffered());
    assert_bit_exact(out_text_resident, out_sync_vram);
    const std::string vis_err = ::check::error_of([&] { (void)enc->encode_vision(imgs, ctx.stream.get()); });
    TELA_TEST_CHECK(vis_err.find("vision encoder requires") != std::string::npos);
  }
  std::printf("PASS qwen35 tight-VRAM fallback -> sync_single_slot bit-exact + vision honors vram_budget\n");

  {
    ::check::EnvGuard pin_guard("TELA_HOST_PIN_LIMIT_MB");
    tela::os::set_env("TELA_HOST_PIN_LIMIT_MB", "0");
    enc->set_vram_budget(db_budget);
    const auto out_sync_pin = enc->encode(req, ctx.stream.get());
    TELA_TEST_CHECK(enc->is_streamed() && !enc->is_double_buffered());
    assert_bit_exact(out_resident, out_sync_pin);
    const auto vis_pageable = enc->encode_vision(imgs, ctx.stream.get());
    TELA_TEST_CHECK(vis_pageable.rows > 0 && vis_pageable.dim == cfg.hidden);
    // Warm streaming LM weights + mini vision tower fit together inside db_budget (no over-eviction).
    TELA_TEST_CHECK(enc->vram_bytes() > 0u);
    enc->evict();
  }
  std::printf("PASS qwen35 tight-pin fallback -> sync_single_slot + pageable vision bit-exact\n");

  {
    const tela::qwen35::EncodeRequest text_only_req{ids, tap_layers, false, {}, {}, {}, {}, nullptr};
    const std::size_t vis_evict_budget = calibrate_double_buffer_budget(dev, 4 * MiB, 5 * MiB);
    enc->set_vram_budget(vis_evict_budget);
    (void)enc->encode(text_only_req, ctx.stream.get());
    TELA_TEST_CHECK(enc->vram_bytes() > 0u);
    const auto vis_after_warm = enc->encode_vision(imgs, ctx.stream.get());
    TELA_TEST_CHECK(vis_after_warm.rows > 0 && vis_after_warm.dim == cfg.hidden);
    TELA_TEST_EQ(enc->vram_bytes(), 0u);
  }
  std::printf("PASS qwen35 encode_vision evicts warm LM weights when vision exceeds remaining budget\n");

  // Growing-sequence re-plan: resident weights must evict & downgrade to streaming when a longer sequence's
  // scratch pushes weight_heap + scratch above the VRAM budget.
  {
    const std::vector<std::int32_t> long_ids(2048, 7);
    const tela::qwen35::EncodeRequest long_req{long_ids, tap_layers, false, {}, {}, {}, {}, nullptr};
    enc->evict();
    enc->set_vram_budget(0u);
    const auto out_long_ref = enc->encode(long_req, ctx.stream.get());
    TELA_TEST_CHECK(!enc->is_streamed());
    enc->evict();

    const std::size_t tight_resident_floor = plan.total_layer_bytes + 4 * MiB;
    const std::size_t tight_resident_ceil = plan.total_layer_bytes + 12 * MiB;
    const std::size_t grow_budget = calibrate_double_buffer_budget(dev, tight_resident_floor, tight_resident_ceil);
    enc->set_vram_budget(grow_budget);
    const tela::qwen35::EncodeRequest short_req{ids, tap_layers, false, {}, {}, {}, {}, nullptr};
    (void)enc->encode(short_req, ctx.stream.get());
    TELA_TEST_CHECK(!enc->is_streamed());
    const auto out_long_grow = enc->encode(long_req, ctx.stream.get());
    TELA_TEST_CHECK(enc->is_streamed());
    assert_bit_exact(out_long_ref, out_long_grow);
    enc->evict();
  }
  std::printf("PASS qwen35 growing-sequence re-plan downgrades resident -> streaming bit-exact\n");

  enc->set_vram_budget(db_budget);
  {
    std::atomic<bool> pre_cancel{true};
    tela::qwen35::EncodeRequest creq = req;
    creq.cancel = &pre_cancel;
    TELA_TEST_CHECK(!::check::error_of([&] { (void)enc->encode(creq, ctx.stream.get()); }).empty());
  }
  {
    std::vector<std::int32_t> long_ids(256);
    for (std::size_t i = 0; i < long_ids.size(); ++i) long_ids[i] = static_cast<std::int32_t>((i % 120) + 1);
    const tela::qwen35::EncodeRequest long_req{long_ids, tap_layers, false, {}, {}, {}, {}, nullptr};

    auto run_midflight_cancel = [&](cudaStream_t target_stream) {
      bool hit_midflight = false;
      for (int attempt = 0; attempt < 64 && !hit_midflight; ++attempt) {
        enc->evict();
        TELA_TEST_CHECK(!enc->is_double_buffered());
        std::atomic<bool> race_cancel{false};
        std::atomic<bool> started{false};
        tela::qwen35::EncodeRequest creq = long_req;
        creq.cancel = &race_cancel;
        const int spin_yields = 32 * (attempt + 1);
        std::thread canceller([&] {
          while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
          for (int k = 0; k < spin_yields; ++k) std::this_thread::yield();
          race_cancel.store(true, std::memory_order_release);
        });
        started.store(true, std::memory_order_release);
        bool caught_cancel = false;
        try {
          (void)enc->encode(creq, target_stream);
        } catch (const std::runtime_error& err) {
          caught_cancel = std::string(err.what()).find("cancelled") != std::string::npos;
          TELA_TEST_CHECK(caught_cancel);
        }
        canceller.join();
        if (caught_cancel && enc->is_double_buffered()) hit_midflight = true;
      }
      TELA_TEST_CHECK(hit_midflight);
    };

    run_midflight_cancel(ctx.stream.get());
    run_midflight_cancel(nullptr);
  }

  const auto out_recovered = enc->encode(req, ctx.stream.get());
  TELA_TEST_CHECK(enc->is_streamed() && enc->is_double_buffered());
  assert_bit_exact(out_resident, out_recovered);

  enc->evict();
  TELA_TEST_EQ(enc->vram_bytes(), 0u);
  TELA_TEST_EQ(ledger_pin_owned_bytes(), pin_before);
  std::size_t free_after = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_after, &total_vram));
  vram.check_clean("qwen35_async_ring_lifecycle");
  TELA_TEST_EQ(free_after, free_before);
  TELA_TEST_EQ(ledger_device_owned_bytes(), ledger_before);
  tela::cuda::memory_ledger().verify();
  TELA_TEST_CHECK(tela::cuda::memory_ledger().snapshot().healthy);
  std::printf("PASS qwen35 async_double_buffer cancel unwind + eviction (delta_free_vram=%lld B)\n",
              static_cast<long long>(free_after) - static_cast<long long>(free_before));
}

void test_gguf_mtp_layer_guard() {
  const ::check::ScratchDir tmp("tela_qwen35_gguf_mtp");
  auto append_u32 = [](std::vector<std::uint8_t>& b, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu));
  };
  auto append_u64 = [](std::vector<std::uint8_t>& b, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<std::uint8_t>((v >> (i * 8)) & 0xFFu));
  };
  auto append_str = [&](std::vector<std::uint8_t>& b, std::string_view s) {
    append_u64(b, static_cast<std::uint64_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
  };
  auto append_kv_str = [&](std::vector<std::uint8_t>& b, std::string_view k, std::string_view v) {
    append_str(b, k);
    append_u32(b, 8u);
    append_str(b, v);
  };
  auto append_kv_u64 = [&](std::vector<std::uint8_t>& b, std::string_view k, std::uint64_t v) {
    append_str(b, k);
    append_u32(b, 10u);
    append_u64(b, v);
  };

  auto write_mtp_gguf = [&](const char* fname, std::uint64_t block_count, std::uint64_t nextn) -> fs::path {
    struct Spec {
      std::string name;
      std::vector<std::uint64_t> ne;
    };
    const std::vector<Spec> specs = {
        {"token_embd.weight", {256, 32}},
        {"blk.0.attn_norm.weight", {256}},
        {"blk.0.ssm_a", {4}},
        {"blk.1.attn_norm.weight", {256}},
        {"blk.1.attn_q.weight", {256, 2048}},
        {"blk.2.nextn.eh_proj.weight", {256, 256}},
    };
    std::vector<std::uint8_t> buf = {'G', 'G', 'U', 'F'};
    append_u32(buf, 3u);
    append_u64(buf, static_cast<std::uint64_t>(specs.size()));
    append_u64(buf, 13u);
    append_kv_str(buf, "general.architecture", "qwen35");
    append_kv_u64(buf, "qwen35.block_count", block_count);
    append_kv_u64(buf, "qwen35.nextn_predict_layers", nextn);
    append_kv_u64(buf, "qwen35.embedding_length", 256);
    append_kv_u64(buf, "qwen35.feed_forward_length", 512);
    append_kv_u64(buf, "qwen35.attention.head_count", 4);
    append_kv_u64(buf, "qwen35.attention.head_count_kv", 2);
    append_kv_u64(buf, "qwen35.attention.key_length", 256);
    append_kv_u64(buf, "qwen35.rope.dimension_count", 64);
    append_kv_u64(buf, "qwen35.ssm.group_count", 2);
    append_kv_u64(buf, "qwen35.ssm.time_step_rank", 4);
    append_kv_u64(buf, "qwen35.ssm.state_size", 128);
    append_kv_u64(buf, "qwen35.ssm.conv_kernel", 4);

    std::uint64_t rel_off = 0;
    for (const Spec& s : specs) {
      append_str(buf, s.name);
      append_u32(buf, static_cast<std::uint32_t>(s.ne.size()));
      std::uint64_t n = 1;
      for (std::uint64_t d : s.ne) {
        append_u64(buf, d);
        n *= d;
      }
      append_u32(buf, 0u);  // F32
      append_u64(buf, rel_off);
      rel_off = (rel_off + n * 4u + 31u) & ~std::uint64_t{31};
    }
    while ((buf.size() & 31u) != 0u) buf.push_back(0u);
    buf.resize(buf.size() + static_cast<std::size_t>(rel_off), 0u);
    const fs::path p = tmp.dir / fname;
    std::ofstream ofs(p, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    ofs.flush();
    TELA_TEST_CHECK(ofs.good());
    return p;
  };

  // Positive: block_count=3 includes 1 trailing MTP block (blk.2.nextn.*) -> num_layers == 2.
  const fs::path p_inc = write_mtp_gguf("mtp_included.gguf", 3, 1);
  const tela::qwen35::Config cfg_inc = tela::qwen35::Config::probe(tela::checkpoint::probe(p_inc));
  TELA_TEST_EQ(cfg_inc.num_layers, 2);

  // Negative: block_count=2 already excludes MTP (blk.0 & blk.1 both real) -> must not over-subtract.
  const fs::path p_exc = write_mtp_gguf("mtp_excluded.gguf", 2, 1);
  const tela::qwen35::Config cfg_exc = tela::qwen35::Config::probe(tela::checkpoint::probe(p_exc));
  TELA_TEST_EQ(cfg_exc.num_layers, 2);
  std::printf("PASS qwen35 probe_gguf_config MTP layer guard (positive & negative)\n");
}

void test_staged_copies_conv_f32_to_bf16_parity(GpuContext& ctx) {
  const ::check::ScratchDir tmp("tela_qwen35_conv_f32");
  const fs::path p_bf16 = build_mini_multimodal_checkpoint(tmp.dir, "mini_2l_bf16.safetensors", 2, false);
  const fs::path p_f32 = build_mini_multimodal_checkpoint(tmp.dir, "mini_2l_f32.safetensors", 2, true);

  const std::vector<std::int32_t> ids = {1, 2, 3, 3, 3, 3, 4, 5, 9, 17};
  const std::vector<std::int32_t> pos_t = {0, 1, 2, 2, 2, 2, 4, 5, 6, 7};
  const std::vector<std::int32_t> pos_h = {0, 1, 2, 2, 3, 3, 4, 5, 6, 7};
  const std::vector<std::int32_t> pos_w = {0, 1, 2, 3, 2, 3, 4, 5, 6, 7};
  const std::array<int, 2> taps = {0, 1};
  std::vector<std::uint8_t> img(64u * 64u * 3u, 91u);
  const std::array<tela::qwen35::ImageRef, 1> imgs = {{{img.data(), 64, 64, 2, 4, 4}}};
  const tela::qwen35::EncodeRequest req{ids, taps, false, imgs, pos_t, pos_h, pos_w, nullptr};

  auto enc_bf16 = tela::qwen35::Encoder::open(p_bf16);
  auto enc_f32 = tela::qwen35::Encoder::open(p_f32);
  const auto out_bf16 = enc_bf16->encode(req, ctx.stream.get());
  const auto out_f32_res = enc_f32->encode(req, ctx.stream.get());
  assert_bit_exact(out_bf16, out_f32_res);

  const tela::qwen35::EncodeRequest text_req{ids, taps, false, {}, {}, {}, {}, nullptr};
  const auto out_bf16_text = enc_bf16->encode(text_req, ctx.stream.get());
  enc_f32->set_vram_budget(1u);
  const auto out_f32_stream = enc_f32->encode(text_req, ctx.stream.get());
  TELA_TEST_CHECK(enc_f32->is_streamed());
  assert_bit_exact(out_bf16_text, out_f32_stream);

  enc_bf16->evict();
  enc_f32->evict();
  std::printf("PASS qwen35 StagedCopies conv_data F32->BF16 bit-exact parity (resident & streamed)\n");
}

}  // namespace

int main() {
  return run_gpu("qwen35_async_ring_lifecycle", [] {
    GpuContext ctx;
    test_async_double_buffer_parity_fallback_and_unwind(ctx);
    test_gguf_mtp_layer_guard();
    test_staged_copies_conv_f32_to_bf16_parity(ctx);
  });
}
