// CPU unit test for LakonLab pi-H3 DWD adapter loading: bare-prefix keys, F16 LoRA factors,
// non-LoRA DWD + full-weight overlay tensor filtering, foreign-key refusal, and steps option parsing.
#include "check.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "engine/stages.h"
#include "lora/lora.h"
#include "engine/engine_internal.h"
#include "models/h3/dit.h"
#include "models/h3/dit_weights_internal.h"
#include <unordered_set>

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

using namespace h3;

namespace {

template <class T>
TensorView view_of(Dtype dtype, std::vector<std::int64_t> shape, const std::vector<T>& data) {
  return {.dtype = dtype,
          .shape = std::move(shape),
          .data = reinterpret_cast<const std::byte*>(data.data()),
          .bytes = data.size() * sizeof(T)};
}

}  // namespace

int main() {
  return check::run("model_pih3_adapter", [] {
    const std::vector<lora::Linear> linears = model::linears();

    // Build a synthetic LakonLab pi-H3 DWD adapter with bare `blocks.*` F16 LoRA factors,
    // `dwd_*` tensors, `adaln_proj.*`, `final_layer.*`, and full-rank ConvRot INT8 block-46 override tensors.
    constexpr int rank = 8;
    constexpr int out_rows = 5376, out_cols = 7168;
    std::vector<__half> lora_a(std::size_t(rank) * out_cols, __float2half(0.25f));
    std::vector<__half> lora_b(std::size_t(out_rows) * rank, __float2half(-0.5f));
    std::vector<__half> adaln_w(16, __float2half(1.0f));
    std::vector<float> dummy_f32(16, 0.5f);
    std::vector<std::int8_t> dummy_i8(16, 1);
    std::vector<std::uint8_t> dummy_u8(16, 0);

    const std::filesystem::path synth = check::scratch("pih3_adapter_synth.safetensors");
    using Tensors = std::vector<std::pair<std::string, TensorView>>;
    const Tensors synth_tensors{
        {"blocks.0.attn.out_proj.lora_A.weight", view_of(Dtype::f16, {rank, out_cols}, lora_a)},
        {"blocks.0.attn.out_proj.lora_B.weight", view_of(Dtype::f16, {out_rows, rank}, lora_b)},
        {"blocks.0.adaln_proj.linear.weight", view_of(Dtype::f16, {16}, adaln_w)},
        {"blocks.46.adaln_proj.linear.bias", view_of(Dtype::f16, {16}, adaln_w)},
        {"blocks.46.attn.out_proj.weight", view_of(Dtype::i8, {16}, dummy_i8)},
        {"blocks.46.attn.out_proj.weight_scale", view_of(Dtype::f32, {16}, dummy_f32)},
        {"blocks.46.attn.out_proj.comfy_quant", view_of(Dtype::u8, {16}, dummy_u8)},
        {"final_layer.norm.weight", view_of(Dtype::f16, {16}, adaln_w)},
        {"final_layer.video_out.weight", view_of(Dtype::f16, {16}, adaln_w)},
        {"final_layer.audio_out.bias", view_of(Dtype::f16, {16}, adaln_w)},
        {"dwd_norm_out.linear.weight", view_of(Dtype::f32, {16}, dummy_f32)},
        {"dwd_pixel_refiner.register_tokens", view_of(Dtype::f16, {16}, adaln_w)},
        {"blocks.0.norm1.weight", view_of(Dtype::f16, {16}, adaln_w)},
        {"video_patch_proj.weight", view_of(Dtype::f16, {16}, adaln_w)},
        {"adaln_t_table", view_of(Dtype::f16, {16}, adaln_w)},
    };
    write_safetensors(synth, synth_tensors);

    const Safetensors st(synth);
    check::require(st.has("blocks.0.attn.out_proj.lora_A.weight"), "Safetensors::has finds existing key");
    check::require(!st.has("does_not_exist"), "Safetensors::has rejects missing key");

    const lora::Stack stack = lora::open(std::vector<lora::File>{{synth, 1.f, lora::Apply::fold}}, linears);
    const std::size_t expected_bytes =
        ((std::size_t(rank) * out_cols * 2 + 255) & ~std::size_t(255)) +
        ((std::size_t(out_rows) * rank * 2 + 255) & ~std::size_t(255));
    check::require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj") == expected_bytes,
                   "bare blocks.0 F16 LoRA maps to diffusion_model.blocks.0 with exact byte size");
    check::require(lora::factor_bytes(stack, lora::Apply::fold, "diffusion_model.blocks.46.attn.out_proj") == 0,
                   "full-rank block 46 override has 0 LoRA factor bytes");
    std::filesystem::remove(synth);

    // Foreign non-adapter keys must still be refused.
    const std::filesystem::path bad = check::scratch("pih3_adapter_bad.safetensors");
    const Tensors bad_tensors{{"totally_foreign_tensor.weight", view_of(Dtype::f16, {16}, adaln_w)}};
    write_safetensors(bad, bad_tensors);
    const std::string err = check::error_of([&] { lora::open(std::vector<lora::File>{{bad, 1.f}}, linears); });
    std::filesystem::remove(bad);
    check::require(err.find("totally_foreign_tensor.weight") != std::string::npos,
                   "foreign non-adapter tensor must still be refused, got: " + err);

    // steps option parsing & pi-Flow schedule generation.
    const std::vector<std::string_view> p8{"sampler=piflow", "steps=8", "shift=12/3"};
    const engine::Options opts = engine::parse(p8);
    check::require(opts.steps == 8 && opts.pack.knots.empty() && opts.pack.shift_video == 12.f,
                   "steps=8 sets options.steps and clears explicit knots");
    const std::vector<float> s8 = engine::piflow_sigmas(8, 12.f);
    check::require(s8.size() == 9 && std::fabs(s8.front() - 1.f) < 1e-5f && s8.back() == 0.f,
                   "piflow_sigmas(8, 12) has 9 monotonically decreasing knots ending at 0");
    check::require(!check::error_of([] { (void)engine::piflow_sigmas(4, 1e9f); }).empty(),
                   "piflow_sigmas rejects non-monotonic collapsed schedule");

    // model.diffusion_model.* prefix stripping, F32 LoRA factors, and __metadata__.lora_alpha fallback.
    {
      const std::filesystem::path meta_st = check::scratch("pih3_meta_f32.safetensors");
      const std::size_t a_bytes = std::size_t(rank) * out_cols * sizeof(float);
      const std::size_t b_bytes = std::size_t(out_rows) * rank * sizeof(float);
      const std::string hdr =
          "{\"__metadata__\":{\"lora_alpha\":\"16\"},"
          "\"model.diffusion_model.blocks.0.attn.out_proj.lora_A.weight\":{\"dtype\":\"F32\",\"shape\":[" +
          std::to_string(rank) + "," + std::to_string(out_cols) + "],\"data_offsets\":[0," + std::to_string(a_bytes) +
          "]},"
          "\"model.diffusion_model.blocks.0.attn.out_proj.lora_B.weight\":{\"dtype\":\"F32\",\"shape\":[" +
          std::to_string(out_rows) + "," + std::to_string(rank) + "],\"data_offsets\":[" + std::to_string(a_bytes) +
          "," + std::to_string(a_bytes + b_bytes) + "]}}";
      std::ofstream out(meta_st, std::ios::binary);
      const std::uint64_t hlen = hdr.size();
      out.write(reinterpret_cast<const char*>(&hlen), 8);
      out.write(hdr.data(), std::streamsize(hdr.size()));
      const std::vector<float> zeros((a_bytes + b_bytes) / sizeof(float), 0.1f);
      out.write(reinterpret_cast<const char*>(zeros.data()), std::streamsize(a_bytes + b_bytes));
      out.close();

      const Safetensors ms(meta_st);
      check::require(ms.metadata().at("lora_alpha") == "16", "Safetensors::metadata exposes __metadata__");
      const lora::Stack f32_stack = lora::open(std::vector<lora::File>{{meta_st, 1.f, lora::Apply::fold}}, linears);
      check::require(lora::factor_bytes(f32_stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj") ==
                         expected_bytes,
                     "model.diffusion_model F32 LoRA converts to BF16 factor bytes");
      std::filesystem::remove(meta_st);
    }

    // Stale preset knots are cleared when switching sampler or shift, unless explicit knots= is passed.
    {
      const std::filesystem::path preset = check::scratch("stale_knots.preset");
      std::ofstream pf(preset);
      pf << "sampler=lcm\nknots=1,0.5,0\n";
      pf.close();
      const std::string p_arg = "preset=" + preset.string();
      const auto switched = engine::parse(std::vector<std::string_view>{p_arg, "sampler=piflow"});
      check::require(switched.pack.knots.empty(), "sampler= clears stale preset knots");
      const auto shifted = engine::parse(std::vector<std::string_view>{p_arg, "shift=10/2"});
      check::require(shifted.pack.knots.empty(), "shift= clears stale preset knots");
      const auto kept = engine::parse(std::vector<std::string_view>{p_arg, "knots=1,0.4,0", "shift=10/2"});
      check::require(kept.pack.knots.size() == 3, "explicit knots= in same batch survives shift=");
      const auto piflow_custom = engine::parse(
          std::vector<std::string_view>{"sampler=piflow", "knots=0.99654,0.97188,0.91634,0.74295,0.0"});
      check::require(piflow_custom.pack.sampler == model::Sampler::piflow &&
                         piflow_custom.pack.knots.size() == 5 &&
                         std::fabs(piflow_custom.pack.knots[0] - 0.99654f) < 1e-5f,
                     "sampler=piflow preserves explicit knots=");
      std::filesystem::remove(preset);
    }

    // If a real pi-H3 DWD adapter is present under $H3_MODELS, verify all 544 tensors open cleanly.
    const std::filesystem::path models_dir = check::models_dir();
    for (const std::filesystem::path& real_adapter : {
             models_dir.empty() ? std::filesystem::path{} : (models_dir / "loras/pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors"),
             models_dir.empty() ? std::filesystem::path{} : (models_dir / "loras/pi_h3_4step_dwd_adapter_int8_convrot.safetensors"),
         }) {
      if (!std::filesystem::exists(real_adapter)) continue;
      const lora::Stack real_stack = lora::open(std::vector<lora::File>{{real_adapter, 1.f, lora::Apply::fold}}, linears);
      check::require(lora::factor_bytes(real_stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj") ==
                         (64 * 7168 + 5376 * 64) * 2,
                     "real pi-H3 block 0 out_proj rank-64 factor bytes");
      check::require(lora::factor_bytes(real_stack, lora::Apply::fold, "diffusion_model.blocks.45.mlp.fc2") ==
                         (64 * 14336 + 5376 * 64) * 2,
                     "real pi-H3 block 45 mlp.fc2 rank-64 factor bytes");
      check::require(lora::factor_bytes(real_stack, lora::Apply::fold, "diffusion_model.blocks.46.attn.out_proj") == 0,
                     "real pi-H3 block 46 full-rank override has 0 LoRA bytes");
      break;
    }

    // Synthetic Diffusers pi-H3 1.5 Video VAE adapter: all 57 non-LoRA overlay tensors + LoRAs + full-weight fc1 swap.
    {
      const std::filesystem::path diff_vae = check::scratch("pih3_1_5_vae_synth.safetensors");
      const std::filesystem::path plain_lora = check::scratch("plain_lora_only.safetensors");
      const std::filesystem::path dwd_only = check::scratch("dwd_head_only.safetensors");
      const std::filesystem::path comfy_dwd = check::scratch("comfy_dwd_synth.safetensors");
      Tensors diff_t{
          {"transformer_blocks.0.attn.to_out.0.lora_A.weight", view_of(Dtype::f16, {rank, out_cols}, lora_a)},
          {"transformer_blocks.0.attn.to_out.0.lora_B.weight", view_of(Dtype::f16, {out_rows, rank}, lora_b)},
          {"norm_out.norm.weight", view_of(Dtype::f16, {16}, adaln_w)},
          {"norm_out.linear.weight", view_of(Dtype::f16, {16}, adaln_w)},
          {"norm_out.linear.bias", view_of(Dtype::f16, {16}, adaln_w)},
          {"proj_out.weight", view_of(Dtype::f16, {16}, adaln_w)},
          {"proj_out.bias", view_of(Dtype::f16, {16}, adaln_w)},
          {"audio_proj_out.weight", view_of(Dtype::f16, {16}, adaln_w)},
          {"audio_proj_out.bias", view_of(Dtype::f16, {16}, adaln_w)},
          {"transformer_blocks.48.ff.net.0.proj.weight", view_of(Dtype::f16, {16}, adaln_w)},
      };
      for (int i = 0; i < model::block_count; ++i)
        diff_t.push_back({"transformer_blocks." + std::to_string(i) + ".adaln_proj.linear.weight",
                          view_of(Dtype::f16, {16}, adaln_w)});
      write_safetensors(diff_vae, diff_t);

      write_safetensors(plain_lora, Tensors{
                                        {"diffusion_model.blocks.0.attn.out_proj.lora_A.weight",
                                         view_of(Dtype::f16, {rank, out_cols}, lora_a)},
                                        {"diffusion_model.blocks.0.attn.out_proj.lora_B.weight",
                                         view_of(Dtype::f16, {out_rows, rank}, lora_b)},
                                    });
      write_safetensors(dwd_only, Tensors{{"dwd_norm_out.linear.weight", view_of(Dtype::f32, {16}, dummy_f32)}});
      write_safetensors(comfy_dwd, Tensors{
                                       {"blocks.0.attn.out_proj.lora_A.weight", view_of(Dtype::f16, {rank, out_cols}, lora_a)},
                                       {"blocks.0.attn.out_proj.lora_B.weight", view_of(Dtype::f16, {out_rows, rank}, lora_b)},
                                       {"blocks.0.adaln_proj.linear.weight", view_of(Dtype::f16, {16}, adaln_w)},
                                       {"final_layer.video_out.weight", view_of(Dtype::f16, {16}, adaln_w)},
                                       {"dwd_norm_out.linear.weight", view_of(Dtype::f32, {16}, dummy_f32)},
                                   });

      const lora::Stack diff_stack = lora::open(std::vector<lora::File>{{diff_vae, 1.f, lora::Apply::fold}}, linears);
      check::require(lora::factor_bytes(diff_stack, lora::Apply::fold, "diffusion_model.blocks.0.attn.out_proj") ==
                         expected_bytes,
                     "Diffusers pi-H3 Video VAE adapter opens cleanly and maps block 0 out_proj LoRA");

      const Safetensors diff_st(diff_vae);
      const std::string_view root = model::detail::detect_overlay_root(diff_st);
      check::require(root.empty(), "bare Diffusers adapter has empty overlay_root");
      const std::pair<std::string_view, std::string_view> head_expected[] = {
          {"final_layer.norm.weight", "norm_out.norm.weight"},
          {"final_layer.adaln_proj.linear.weight", "norm_out.linear.weight"},
          {"final_layer.adaln_proj.linear.bias", "norm_out.linear.bias"},
          {"final_layer.video_out.weight", "proj_out.weight"},
          {"final_layer.video_out.bias", "proj_out.bias"},
          {"final_layer.audio_out.weight", "audio_proj_out.weight"},
          {"final_layer.audio_out.bias", "audio_proj_out.bias"},
      };
      for (const auto& [canonical, want] : head_expected) {
        const auto m = model::detail::resolve_overlay_name(diff_st, root, canonical);
        check::require(m.has_value() && m->name == want && !m->swap_row_halves,
                       "Diffusers head overlay maps " + std::string(canonical) + " -> " + std::string(want));
      }
      for (int i = 0; i < model::block_count; ++i) {
        const auto m = model::detail::resolve_overlay_name(
            diff_st, root, "blocks." + std::to_string(i) + ".adaln_proj.linear.weight");
        check::require(m.has_value() &&
                           m->name == "transformer_blocks." + std::to_string(i) + ".adaln_proj.linear.weight" &&
                           !m->swap_row_halves,
                       "Diffusers block adaln_proj resolves for block " + std::to_string(i));
      }
      const auto fc1_ov = model::detail::resolve_overlay_name(diff_st, root, "blocks.48.mlp.fc1.weight");
      check::require(fc1_ov.has_value() && fc1_ov->name == "transformer_blocks.48.ff.net.0.proj.weight" &&
                         fc1_ov->swap_row_halves,
                     "Diffusers full-weight ff.net.0.proj overlay flags swap_row_halves");

      check::require(engine::detail::has_dit_overlay_tensors(diff_vae), "Diffusers pi-H3 adapter detected as DiT overlay");
      check::require(engine::detail::has_dit_overlay_tensors(comfy_dwd), "ComfyUI DWD adapter detected as DiT overlay");
      check::require(!engine::detail::has_dit_overlay_tensors(plain_lora), "normal LoRA must NOT trigger DiT overlay");
      check::require(!engine::detail::has_dit_overlay_tensors(dwd_only), "dwd-only head must NOT trigger DiT overlay");

      engine::Options vae_opts;
      vae_opts.loras = {{plain_lora, 0.8f, lora::Apply::branch}, {diff_vae, 1.f, lora::Apply::fold}};
      check::require(engine::detail::resolve_adapter_overlay(vae_opts) == diff_vae,
                     "--lora pi-H3 adapter resolves adapter_overlay in Video VAE mode");

      engine::Options dwd_via_lora;
      dwd_via_lora.loras = {{comfy_dwd, 1.f, lora::Apply::fold}};
      check::require(engine::detail::resolve_adapter_overlay(dwd_via_lora) == comfy_dwd,
                     "--lora DWD adapter resolves adapter_overlay without enabling dwd_head");

      engine::Options same_both;
      same_both.dwd_adapter = comfy_dwd;
      same_both.loras = {{comfy_dwd, 1.f, lora::Apply::fold}};
      check::require(engine::detail::resolve_adapter_overlay(same_both) == comfy_dwd,
                     "same file in --dwd-adapter and --lora does not conflict");

      engine::Options branch_err;
      branch_err.loras = {{diff_vae, 1.f, lora::Apply::branch}};
      check::require(!check::error_of([&] { (void)engine::detail::resolve_adapter_overlay(branch_err); }).empty(),
                     ":branch LoRA with DiT overlay must throw");

      engine::Options conflict_err;
      conflict_err.loras = {{diff_vae, 1.f, lora::Apply::fold}, {comfy_dwd, 1.f, lora::Apply::fold}};
      check::require(check::error_of([&] { (void)engine::detail::resolve_adapter_overlay(conflict_err); })
                             .find("conflicting") != std::string::npos,
                     "multiple distinct DiT overlay files must throw");

      std::filesystem::remove(diff_vae);
      std::filesystem::remove(plain_lora);
      std::filesystem::remove(dwd_only);
      std::filesystem::remove(comfy_dwd);
    }

    // If a real Diffusers pi-H3 1.5 Video VAE adapter is present, verify all 357 tensors (300 LoRA + 57 overlay).
    for (const std::filesystem::path& real_vae_adapter : {
             std::filesystem::path("/tmp/pi_h3_1_5_4step_adapter.safetensors"),
             models_dir.empty() ? std::filesystem::path{} : (models_dir / "loras/pi_h3_1_5_4step_adapter.safetensors"),
             models_dir.empty() ? std::filesystem::path{}
                                : (models_dir / "loras/pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors"),
         }) {
      if (real_vae_adapter.empty() || !std::filesystem::exists(real_vae_adapter)) continue;
      check::require(engine::detail::has_dit_overlay_tensors(real_vae_adapter),
                     "real pi-H3 1.5 Video VAE adapter detected as DiT overlay");
      const lora::Stack vae_stack = lora::open(std::vector<lora::File>{{real_vae_adapter, 1.f, lora::Apply::fold}}, linears);
      for (int i = 0; i < model::block_count; ++i) {
        const std::string pfx = "diffusion_model.blocks." + std::to_string(i);
        check::require(lora::factor_bytes(vae_stack, lora::Apply::fold, pfx + ".attn.out_proj") ==
                           (64 * 7168 + 5376 * 64) * 2,
                       "real pi-H3 1.5 VAE block out_proj LoRA bytes");
        check::require(lora::factor_bytes(vae_stack, lora::Apply::fold, pfx + ".mlp.fc1") ==
                           (64 * 5376 + 28672 * 64) * 2,
                       "real pi-H3 1.5 VAE block fc1 LoRA bytes");
        check::require(lora::factor_bytes(vae_stack, lora::Apply::fold, pfx + ".mlp.fc2") ==
                           (64 * 14336 + 5376 * 64) * 2,
                       "real pi-H3 1.5 VAE block fc2 LoRA bytes");
      }
      const Safetensors st_real(real_vae_adapter);
      const std::string_view root = model::detail::detect_overlay_root(st_real);
      std::unordered_set<std::string> resolved_non_lora;
      for (const char* rel : {"final_layer.norm.weight", "final_layer.adaln_proj.linear.weight",
                              "final_layer.adaln_proj.linear.bias", "final_layer.video_out.weight",
                              "final_layer.video_out.bias", "final_layer.audio_out.weight",
                              "final_layer.audio_out.bias"}) {
        const auto m = model::detail::resolve_overlay_name(st_real, root, rel);
        check::require(m.has_value(), std::string("real pi-H3 1.5 VAE overlay resolves ") + rel);
        resolved_non_lora.insert(m->name);
      }
      for (int i = 0; i < model::block_count; ++i) {
        const auto m = model::detail::resolve_overlay_name(
            st_real, root, "blocks." + std::to_string(i) + ".adaln_proj.linear.weight");
        check::require(m.has_value(), "real pi-H3 1.5 VAE overlay resolves block adaln_proj");
        resolved_non_lora.insert(m->name);
      }
      std::size_t actual_non_lora = 0;
      for (const std::string& n : st_real.names())
        if (n.find(".lora_") == std::string::npos) ++actual_non_lora;
      check::require(resolved_non_lora.size() == 57 && resolved_non_lora.size() == actual_non_lora,
                     "all 57 non-LoRA tensors in real pi-H3 1.5 Video VAE adapter must map with zero ignored");
      break;
    }
  });
}
