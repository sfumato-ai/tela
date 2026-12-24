#include "models/zimage/options.h"

#include "models/common/quantize.h"

#include <cmath>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::zimage {
namespace {

using parse::fail;

[[noreturn]] void bad_ckpt(const Safetensors& st, const std::string& msg) {
  throw parse::ValidationError(st.path().string() + ": " + msg, "zimage");
}

std::string detect_prefix(const Safetensors& st) {
  for (const char* pfx : {"", "model.diffusion_model.", "diffusion_model."}) {
    const std::string p(pfx);
    if (st.has(p + "cap_embedder.1.weight") && st.has(p + "x_embedder.weight") &&
        st.has(p + "noise_refiner.0.attention.qkv.weight") && st.has(p + "layers.0.attention_norm1.weight")) {
      return p;
    }
  }
  return "\x01";
}

bool expect_shape(const TensorView& v, std::initializer_list<std::int64_t> shape, const std::string& what) {
  if (v.shape.size() != shape.size()) return false;
  auto it = shape.begin();
  for (std::size_t i = 0; i < v.shape.size(); ++i) {
    if (*it >= 0 && v.shape[i] != *it) return false;
    ++it;
  }
  (void)what;
  return true;
}

}

std::span<const engine::OptionDef> option_defs() noexcept {
  using engine::HttpPolicy;
  using engine::OptionDef;
  using engine::OptionKind;
  static constexpr OptionDef k_defs[] = {
      {.key = "vae", .kind = OptionKind::model_asset, .http = HttpPolicy::deny, .model_subdir = "vae"},
  };
  return k_defs;
}

std::optional<ArchConfig> probe_arch(const Safetensors& st) {
  const std::string pfx = detect_prefix(st);
  if (pfx == "\x01") return std::nullopt;

  ArchConfig cfg;
  cfg.prefix = pfx;

  const TensorView& x_w = quant::require_tensor(st, pfx + "x_embedder.weight", "zimage");
  const TensorView& qkv_w = quant::require_tensor(st, pfx + "noise_refiner.0.attention.qkv.weight", "zimage");
  const TensorView& cap_w = quant::require_tensor(st, pfx + "cap_embedder.1.weight", "zimage");
  const TensorView& adaln_w = quant::require_tensor(st, pfx + "layers.0.adaLN_modulation.0.weight", "zimage");

  if (!expect_shape(x_w, {k_dim, k_patch_cols}, "x_embedder.weight"))
    bad_ckpt(st, std::format("x_embedder.weight must be [{}, {}], got [{}]", k_dim, k_patch_cols,
                             format_shape(x_w.shape)));
  cfg.dim = static_cast<int>(x_w.shape[0]);
  const std::int64_t patch_cols = x_w.shape[1];
  if ((patch_cols % k_latent_channels) != 0 || (patch_cols / k_latent_channels) != k_patch_size * k_patch_size)
    bad_ckpt(st, std::format("x_embedder.weight patch geometry unsupported: cols={} (expected 2x2x{}={})", patch_cols,
                                                 k_latent_channels, k_patch_cols));
  cfg.heads = cfg.dim / k_head_dim;
  if (cfg.heads * k_head_dim != cfg.dim) bad_ckpt(st, "dim must be a multiple of 128");
  if ((cfg.dim % 3) != 0) bad_ckpt(st, "dim must be divisible by 3 for the swiglu feed-forward");
  cfg.ffn_dim = static_cast<int>(cfg.dim / 3 * 8);

  if (!expect_shape(qkv_w, {3 * cfg.dim, cfg.dim}, "qkv"))
    bad_ckpt(st, std::format("noise_refiner.0.attention.qkv.weight must be [{}x{}, {}x{}]", 3 * cfg.dim, cfg.dim,
                             3 * cfg.dim, cfg.dim));
  if (!expect_shape(cap_w, {cfg.dim, k_cap_feat_dim}, "cap_embedder"))
    bad_ckpt(st, std::format("cap_embedder.1.weight must be [{}x{}, {}x{}]", cfg.dim, k_cap_feat_dim, cfg.dim,
                             k_cap_feat_dim));
  if (!expect_shape(adaln_w, {4 * cfg.dim, k_adaln_embed_dim}, "adaln"))
    bad_ckpt(st, std::format("layers.0.adaLN_modulation.0.weight must be [{}x{}, {}x{}]", 4 * cfg.dim, k_adaln_embed_dim,
                             4 * cfg.dim, k_adaln_embed_dim));

  const TensorView& t0_w = quant::require_tensor(st, pfx + "t_embedder.mlp.0.weight", "zimage");
  const TensorView& t2_w = quant::require_tensor(st, pfx + "t_embedder.mlp.2.weight", "zimage");
  if (!expect_shape(t0_w, {k_t_mid_dim, k_t_freq_dim}, "t_embedder.mlp.0"))
    bad_ckpt(st, std::format("t_embedder.mlp.0.weight must be [{}x{}, {}x{}]", k_t_mid_dim, k_t_freq_dim, k_t_mid_dim,
                             k_t_freq_dim));
  if (!expect_shape(t2_w, {k_adaln_embed_dim, k_t_mid_dim}, "t_embedder.mlp.2"))
    bad_ckpt(st, std::format("t_embedder.mlp.2.weight must be [{}x{}, {}x{}]", k_adaln_embed_dim, k_t_mid_dim,
                             k_adaln_embed_dim, k_t_mid_dim));

  const TensorView& fin_w = quant::require_tensor(st, pfx + "final_layer.linear.weight", "zimage");
  if (!expect_shape(fin_w, {k_patch_cols, cfg.dim}, "final_layer.linear"))
    bad_ckpt(st, std::format("final_layer.linear.weight must be [{}x{}, {}x{}]", k_patch_cols, cfg.dim, k_patch_cols,
                             cfg.dim));

  cfg.depth = 0;
  while (st.has(pfx + "layers." + std::to_string(cfg.depth) + ".adaLN_modulation.0.weight")) ++cfg.depth;
  if (cfg.depth <= 0) bad_ckpt(st, "no contiguous layers.<i>.adaLN_modulation.0.weight found");

  cfg.refiner_layers = 0;
  while (st.has(pfx + "noise_refiner." + std::to_string(cfg.refiner_layers) + ".attention.qkv.weight") &&
         st.has(pfx + "context_refiner." + std::to_string(cfg.refiner_layers) + ".attention.qkv.weight"))
    ++cfg.refiner_layers;
  if (cfg.refiner_layers <= 0) bad_ckpt(st, "no paired noise_refiner/context_refiner blocks found");

  if (qkv_w.dtype == Dtype::i8) {
    cfg.weight_format = linear::Format::int8;
    try {
      for (int i = 0; i < cfg.depth + 2 * cfg.refiner_layers; ++i) {
        const std::string bp = (i < cfg.refiner_layers)
                                   ? pfx + "noise_refiner." + std::to_string(i) + "."
                                   : (i < cfg.refiner_layers + cfg.depth)
                                         ? pfx + "layers." + std::to_string(i - cfg.refiner_layers) + "."
                                         : pfx + "context_refiner." + std::to_string(i - cfg.refiner_layers - cfg.depth) +
                                               ".";
        quant::verify_convrot_256(st, bp + "attention.qkv", cfg.dim);
        quant::verify_convrot_256(st, bp + "attention.out", cfg.dim);
        quant::verify_convrot_256(st, bp + "feed_forward.w1", cfg.ffn_dim);
        quant::verify_convrot_256(st, bp + "feed_forward.w2", cfg.dim);
        quant::verify_convrot_256(st, bp + "feed_forward.w3", cfg.ffn_dim);
      }
    } catch (const std::exception& e) {
      throw parse::ValidationError(e.what(), "zimage");
    }
  } else if (qkv_w.dtype == Dtype::bf16 || qkv_w.dtype == Dtype::f16 || qkv_w.dtype == Dtype::f32) {
    cfg.weight_format = linear::Format::bf16;
  } else {
    bad_ckpt(st, std::format("unsupported checkpoint dtype {}", dtype_name(qkv_w.dtype)));
  }

  return cfg;
}

std::size_t estimate_weight_bytes(const ArchConfig& arch) noexcept {
  const double per_block =
      double(arch.dim) * (3.0 * arch.dim + arch.dim) + 3.0 * arch.ffn_dim * arch.dim +
      4.0 * arch.dim * k_adaln_embed_dim;
  const double blocks = per_block * double(arch.depth + 2 * arch.refiner_layers);
  const double embeds = double(arch.dim) * arch.cap_feat_dim + double(arch.dim) * k_patch_cols +
                        double(k_t_mid_dim) * k_t_freq_dim + double(k_adaln_embed_dim) * k_t_mid_dim +
                        4.0 * arch.dim * k_adaln_embed_dim + double(k_patch_cols) * arch.dim;
  return static_cast<std::size_t>(blocks * 2.0 + embeds * 2.0 + double(256ull << 20));
}

std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st) {
  const auto arch = probe_arch(st);
  if (!arch) return std::nullopt;
  engine::ModelSpec spec{};
  spec.family = "zimage";
  spec.total_blocks = arch->depth + 2 * arch->refiner_layers;
  spec.spatial_multiple = k_latent_stride * k_patch_size;
  spec.latent_channels = arch->in_channels;
  spec.default_fps = 0.f;
  spec.supports_video = false;
  spec.requires_prompt = true;
  spec.is_upscaler = false;
  spec.supports_image = true;
  spec.min_vram_bytes = estimate_weight_bytes(*arch);
  return spec;
}

std::string format_prompt(std::string_view prompt) {
  std::string out;
  out.reserve(prompt.size() + 64);
  out.append("<|im_start|>user\n");
  out.append(prompt);
  out.append("<|im_end|>\n");
  out.append("<|im_start|>assistant\n");
  return out;
}

std::vector<float> flow_sigmas(int num_steps, float shift) {
  // Official composite schedule for the BASE Z-Image sheet:
  //   1) pipeline get_default_z_image_sigmas -> linspace(1, 1/N, N)
  //   2) scheduler.set_timesteps STILL applies the static rational shift because
  //      use_dynamic_shifting=false selects `sigmas = shift*s/(1+(shift-1)*s)`
  //      unconditionally (verified against Tongyi-MAI/Z-Image scheduler config:
  //      shift=6.0 for base, 3.0 for turbo — caller passes the right constant).
  //   3) terminal 0 appended.
  if (num_steps <= 0)
    throw parse::ValidationError("--steps must be positive, got " + std::to_string(num_steps), "steps");
  std::vector<float> sigmas;
  sigmas.reserve(static_cast<std::size_t>(num_steps) + 1);
  for (int i = 0; i < num_steps; ++i) {
    const double denom = (num_steps > 1) ? double(num_steps - 1) : 1.0;
    const double raw = 1.0 - double(i) / denom * (1.0 - 1.0 / double(num_steps));
    sigmas.push_back(float(shift * raw / (1.0 + (shift - 1.0) * raw)));
  }
  sigmas.push_back(0.0f);
  return sigmas;
}

Options parse(const engine::Options& base) {
  Options opts;
  opts.steps = base.steps > 0 ? base.steps : k_default_steps;
  // Family options not bound by the engine core land in base.extra as raw
  // "key=value" strings; pick up our own vae= override here. Without this the
  // fallback search can grab an unrelated local sheet with the wrong z count.
  for (const std::string& e : base.extra) {
    const auto kv = parse::split_pair(e, true);
    if (kv.has_eq && kv.key == "vae") opts.vae = std::string(kv.value);
  }
  return opts;
}

void validate(const engine::Options& base) {
  if (base.cfg_scale > 1.0f)
    throw parse::ValidationError("zimage: --cfg above 1 is not supported yet (CFG path pending)", "zimage");
}

namespace fs = std::filesystem;

fs::path resolve_vae_path(const engine::Options& base, const Options& opts, bool emit_log) {
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  static constexpr std::string_view k_pref[] = {
      "zimage_ae.safetensors",
      "zimage-vae.safetensors",
      "ae.safetensors",
  };
  return quant::resolve_vae_asset(opts.vae, base.checkpoint, roots, "zimage vae", k_pref, "zimage", "ae", "flux2",
                                  emit_log);
}

fs::path resolve_text_encoder_path(const engine::Options& base, const Options& opts, bool emit_log) {
  (void)opts;
  const auto roots = parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{});
  if (!base.text_encoder.empty())
    return parse::resolve_model(base.text_encoder, "text_encoders", roots, "text-encoder", true, emit_log);
  std::vector<parse::ModelRoot> search = quant::vae_search_roots(roots, base.checkpoint);
  static constexpr std::string_view k_folders[] = {"text_encoders", "text_encoder", "."};
  static constexpr std::string_view k_pref[] = {
      "qwen3_4b.safetensors",
      "qwen3-4b.safetensors",
  };
  return quant::find_matching_safetensors(search, k_folders, k_pref, "qwen3", "4b");
}

bool is_tokenizer_dir(const fs::path& dir) {
  std::error_code ec;
  return fs::is_directory(dir, ec);
}

fs::path resolve_tokenizer_path(const engine::Options& base) {
  if (!base.tokenizer.empty()) {
    if (is_tokenizer_dir(base.tokenizer)) return base.tokenizer;
    throw parse::ValidationError("zimage: tokenizer directory invalid: " + base.tokenizer.string(), "tokenizer");
  }
  std::vector<fs::path> cands;
  if (!base.text_encoder.empty()) cands.push_back(base.text_encoder.parent_path() / "tokenizer");
  for (const parse::ModelRoot& rt : parse::model_search_roots(base.has_explicit_models ? base.models : fs::path{})) {
    cands.push_back(rt.dir / "text_encoders" / "tokenizer");
    cands.push_back(rt.dir / "tokenizer");
  }
  for (const fs::path& cand : cands) {
    std::error_code ec;
    if (fs::is_directory(cand, ec)) return cand;
  }
  throw parse::ValidationError("zimage: tokenizer directory not found; pass an explicit tokenizer path", "tokenizer");
}

}