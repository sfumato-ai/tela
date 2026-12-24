// QwenImage family fingerprint probe gate -- positive and negative samples.
//
// Pure header-level legs (no CUDA required): a synthetic mini DiT in the Comfy-Org int8_convrot
// layout is written via write_safetensors; probe_arch must claim it with exactly the synthetic
// constants, DitWeights::inventory must pass zero-throw on the full 49-key universe, and every
// violation class must throw or disclaim:
//   - missing key            -> inventory throws (missing list)
//   - unexpected extra key   -> inventory throws (unexpected list)
//   - contract violation     -> comfy_quant convrot=false: probe_arch returns nullopt AND
//                               inventory throws via the contract channel
//   - BF16-only pseudo case  -> to_q bundle degraded to plain BF16: probe_arch disclaims
//   - foreign family keys    -> z-image/moss style tensors only: probe_arch disclaims
//   - subset fingerprint     -> norm keys dropped: probe still claims (role split by design) but
//                               inventory refuses
// family() entity self-check pins the wiring contract: name, probe set and the engine-bound
// slots that must stay mounted.
#include "check.h"
#include "models/common/quantize.h"
#include "models/qwenimage/config.h"
#include "models/qwenimage/dit_weights.h"
#include "models/qwenimage/pipeline.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace qi = tela::models::qwenimage;
namespace fs = std::filesystem;

struct MiniArch {
  int dim = 512;     // % 256 == 0 so convrot gs256 divides every trunk's cols
  int ffn = 1536;    // ratio 3, also % 256 == 0
  int layers = 2;
  int latent = 64;
  int ctx = 512;
  int timestep = 256;
};

struct Spec {
  std::string key;
  Dtype dtype;
  std::vector<std::int64_t> shape;
  std::vector<unsigned char> raw;  // element-sized storage viewed as the spec dtype
};

std::vector<unsigned char> bf16_pattern(std::size_t n, float base) {
  std::vector<unsigned char> out(n * 2);
  for (std::size_t i = 0; i < n; ++i) {
    const float v = base + 0.01f * float(int(i % 97));
    __nv_bfloat16 b = __float2bfloat16(v);
    const unsigned short bits = static_cast<__nv_bfloat16_raw>(b).x;
    out[2 * i] = static_cast<unsigned char>(bits & 0xff);
    out[2 * i + 1] = static_cast<unsigned char>(bits >> 8);
  }
  return out;
}

std::vector<unsigned char> i8_codes(std::size_t n) {
  std::vector<unsigned char> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<unsigned char>((i * 37) % 251 - 125);
  return out;
}

std::vector<unsigned char> f32_ones(std::size_t n) {
  std::vector<unsigned char> out(n * 4);
  const float v = 1.0f;
  for (std::size_t i = 0; i < n * 4; ++i) out[i] = reinterpret_cast<const unsigned char*>(&v)[i];
  return out;
}

std::vector<unsigned char> json_payload(const std::string& body) {
  return std::vector<unsigned char>(body.begin(), body.end());
}

constexpr const char* k_good_payload = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";
constexpr const char* k_bad_payload = R"({"format":"int8_tensorwise","convrot":false})";
constexpr std::size_t elem_size(Dtype d) {
  switch (d) {
    case Dtype::bf16: return 2;
    case Dtype::f32: return 4;
    default: return 1;
  }
}

void add_trunk(std::vector<Spec>& specs, const std::string& stem, int rows, int cols, const std::string& payload) {
  specs.push_back({stem + ".weight", Dtype::i8, {rows, cols}, i8_codes(std::size_t(rows) * cols)});
  specs.push_back({stem + ".weight_scale", Dtype::f32, {rows, 1}, f32_ones(rows)});
  specs.push_back({stem + ".comfy_quant", Dtype::u8, {}, json_payload(payload)});
}

// Full mini universe in build_expected order semantics (order irrelevant to the loader).
std::vector<Spec> gen_mini_specs(const MiniArch& a, const std::string& override_payload = k_good_payload) {
  const int d = a.dim, f = a.ffn;
  std::vector<Spec> specs;
  specs.push_back({"img_in.weight", Dtype::bf16, {d, a.latent}, bf16_pattern(std::size_t(d) * a.latent, 0.1f)});
  specs.push_back({"modulation.1.weight", Dtype::bf16, {4 * d, d}, bf16_pattern(std::size_t(4) * d * d, 0.05f)});
  specs.push_back({"norm_out.linear.weight", Dtype::bf16, {d, d}, bf16_pattern(std::size_t(d) * d, 0.2f)});
  specs.push_back({"proj_out.weight", Dtype::bf16, {a.latent, d}, bf16_pattern(std::size_t(a.latent) * d, 0.3f)});
  specs.push_back({"time_text_embed.timestep_embedder.linear_1.weight", Dtype::bf16, {d, a.timestep},
                  bf16_pattern(std::size_t(d) * a.timestep, 0.4f)});
  specs.push_back({"time_text_embed.timestep_embedder.linear_2.weight", Dtype::bf16, {d, d},
                  bf16_pattern(std::size_t(d) * d, 0.5f)});
  specs.push_back({"txt_in.in_layer.weight", Dtype::bf16, {a.ctx, a.ctx}, bf16_pattern(std::size_t(a.ctx) * a.ctx, 0.6f)});
  specs.push_back({"txt_in.out_layer.weight", Dtype::bf16, {a.ctx, a.ctx}, bf16_pattern(std::size_t(a.ctx) * a.ctx, 0.7f)});
  specs.push_back({"txt_in.text_norm.weight", Dtype::bf16, {a.ctx}, bf16_pattern(a.ctx, 1.0f)});
  for (int b = 0; b < a.layers; ++b) {
    const std::string p = "transformer_blocks." + std::to_string(b) + ".";
    specs.push_back({p + "attn.norm_q.weight", Dtype::bf16, {qi::k_dit_head_dim}, bf16_pattern(qi::k_dit_head_dim, 1.0f)});
    specs.push_back({p + "attn.norm_k.weight", Dtype::bf16, {qi::k_dit_head_dim}, bf16_pattern(qi::k_dit_head_dim, 1.0f)});
    add_trunk(specs, p + "attn.to_q", d, d, override_payload);
    add_trunk(specs, p + "attn.to_k", d, d, override_payload);
    add_trunk(specs, p + "attn.to_v", d, d, override_payload);
    add_trunk(specs, p + "attn.to_out.0", d, d, override_payload);
    add_trunk(specs, p + "img_mlp.gate_up", 2 * f, d, override_payload);
    add_trunk(specs, p + "img_mlp.out", d, f, override_payload);
  }
  return specs;
}

size_t spec_bytes(const Spec& s) {
  size_t n = 1;
  for (auto d : s.shape) n *= size_t(d);
  if (s.dtype == Dtype::u8) return s.raw.size();
  return n * elem_size(s.dtype);
}

void emit(const fs::path& file, const std::vector<Spec>& specs, const char* drop_key = nullptr,
          const char* extra_key = nullptr) {
  std::vector<std::pair<std::string, TensorView>> views;
  std::vector<std::vector<unsigned char>> storage;
  storage.reserve(specs.size() + 1);
  for (const Spec& s : specs) {
    if (drop_key && s.key == drop_key) continue;
    storage.emplace_back(s.raw);
    const auto& buf = storage.back();
    const std::vector<std::int64_t> shape = s.dtype == Dtype::u8 ? std::vector<std::int64_t>{int64_t(buf.size())}
                                                                 : s.shape;
    views.push_back({s.key, TensorView{s.dtype, shape, reinterpret_cast<const std::byte*>(buf.data()), buf.size(), 0}});
  }
  if (extra_key) {
    storage.emplace_back(bf16_pattern(8, 0.5f));
    const auto& buf = storage.back();
    views.push_back({extra_key, TensorView{Dtype::bf16, {8}, reinterpret_cast<const std::byte*>(buf.data()),
                                           buf.size(), 0}});
  }
  write_safetensors(file, views);
}

std::shared_ptr<Safetensors> open_file(const fs::path& dir, const std::string& name) {
  return std::make_shared<Safetensors>(dir / name);
}

bool throws_with(const std::function<void()>& fn, const std::string& needle, std::string* msg_out) {
  try {
    fn();
  } catch (const std::exception& e) {
    if (msg_out) *msg_out = e.what();
    return msg_out->find(needle) != std::string::npos;
  }
  return false;
}

}  // namespace

int main() {
  return check::run("qwenimage_probe", [] {
    const char* root = std::getenv("QI_PROBE_DIR");
    const fs::path dir = root ? fs::path(root) : check::scratch("qi_probe_synth");
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const MiniArch a;

    // ---- positive: full mini universe -----------------------------------------------------
    emit(dir / "mini.safetensors", gen_mini_specs(a));
    const auto st_mini = open_file(dir, "mini.safetensors");
    const auto arch_good = qi::probe_arch(*st_mini);
    {
      const auto& arch = arch_good;
      check::require(arch.has_value(), "probe_arch disclaimed the synthetic Comfy-Org layout");
      check::require(arch->dim == a.dim && arch->layers == a.layers && arch->ffn == a.ffn &&
                         arch->latent_in == a.latent && arch->ctx_dim == a.ctx &&
                         arch->timestep_dim == a.timestep && arch->modulation_rows == 4 * a.dim,
                     "probe_arch constants disagree with synthetic truth");
      check::require(qi::expected_key_count(*arch) == a.layers * 20 + 9, "expected_key_count wrong");

      qi::DitWeights w;
      w.inventory(open_file(dir, "mini.safetensors"), *arch);  // zero-throw IS the pass criterion
      check::require(w.verified_keys() == a.layers * 20 + 9, "inventory verified key count mismatch");
    }

    // ---- negative: missing / unexpected ----------------------------------------------------
    emit(dir / "missing.safetensors", gen_mini_specs(a), "transformer_blocks.1.img_mlp.out.comfy_quant", nullptr);
    {
      qi::DitWeights w;
      std::string msg;
      bool ok = throws_with(
          [&] { w.inventory(open_file(dir, "missing.safetensors"), *arch_good); },
          "missing: transformer_blocks.1.img_mlp.out.comfy_quant", &msg);
      check::require(ok, "inventory accepted a checkpoint with a missing comfy_quant bundle");
    }
    emit(dir / "extra.safetensors", gen_mini_specs(a), nullptr, "junk_extra.weight");
    {
      qi::DitWeights w;
      std::string msg;
      bool ok = throws_with(
          [&] { w.inventory(open_file(dir, "extra.safetensors"), *arch_good); },
          "unexpected: junk_extra.weight", &msg);
      check::require(ok, "inventory accepted an unexpected extra tensor");
    }

    // ---- negative: contract violation (convrot=false payload) -------------------------------
    emit(dir / "nocontract.safetensors", gen_mini_specs(a, k_bad_payload));
    {
      const Safetensors st = std::move(*open_file(dir, "nocontract.safetensors"));
      check::require(!qi::probe_arch(st).has_value(),
                     "probe_arch claimed a checkpoint whose trunks opt out of convrot");
      qi::DitWeights w;
      std::string msg;
      bool ok = throws_with(
          [&] { w.inventory(open_file(dir, "nocontract.safetensors"), *arch_good); }, "contract:", &msg);
      check::require(ok, "inventory accepted non-convrot trunks as int8_convrot family");
    }

    // ---- negative: BF16-only pseudo-file ----------------------------------------------------
    {
      auto specs = gen_mini_specs(a);
      // Drop the ENTIRE block-0 to_q int8 bundle (weight + scale + comfy_quant), then substitute a
      // BF16-only to_q.weight -- the shape a non-convrot QwenImage release would ship.
      specs.erase(std::remove_if(specs.begin(), specs.end(),
                                 [](const Spec& s) {
                                   return s.key.rfind("transformer_blocks.0.attn.to_q.", 0) == 0;
                                 }),
                  specs.end());
      specs.push_back({"transformer_blocks.0.attn.to_q.weight", Dtype::bf16, {a.dim, a.dim},
                       bf16_pattern(std::size_t(a.dim) * a.dim, 0.1f)});
      emit(dir / "bf16fake.safetensors", specs);
      const Safetensors st = std::move(*open_file(dir, "bf16fake.safetensors"));
      check::require(!qi::probe_arch(st).has_value(), "probe_arch claimed a BF16-only pseudo-file");
    }

    // ---- negative: foreign-family keys (z-image / moss vocab) --------------------------------
    {
      std::vector<std::pair<std::string, TensorView>> views;
      std::vector<std::vector<unsigned char>> storage;
      const std::pair<const char*, std::vector<int64_t>> foreign[] = {
          {"x_embedder.proj.weight", {512, 64}},          // z-image style anchor vocabulary
          {"video_embedder.weight", {512, 64}},           // moss style
          {"layers.0.norm1.weight", {512}},               // generic transformer filler
      };
      for (const auto& [k, shape] : foreign) {
        auto pat = bf16_pattern(std::accumulate(shape.begin(), shape.end(), int64_t(1), std::multiplies<>()), 0.1f);
        storage.emplace_back(std::move(pat));
        views.push_back({k, TensorView{Dtype::bf16, shape, reinterpret_cast<const std::byte*>(storage.back().data()),
                                       storage.back().size(), 0}});
      }
      write_safetensors(dir / "foreign.safetensors", views);
      const Safetensors st = std::move(*open_file(dir, "foreign.safetensors"));
      check::require(!qi::probe_arch(st).has_value(), "probe_arch claimed a foreign-family checkpoint");
    }

    // ---- subset fingerprint: probe claims, inventory refuses (role split) --------------------
    emit(dir / "subset.safetensors", gen_mini_specs(a), "transformer_blocks.0.attn.norm_k.weight", nullptr);
    {
      const Safetensors st_sub = std::move(*open_file(dir, "subset.safetensors"));
      const auto arch = qi::probe_arch(st_sub);
      check::require(arch.has_value(), "subset sample should still pass the fingerprint anchors by design");
      const auto owner = open_file(dir, "subset.safetensors");
      qi::DitWeights w;
      std::string msg;
      bool ok = throws_with([&] { w.inventory(owner, *arch); }, "missing: transformer_blocks.0.attn.norm_k.weight",
                            &msg);
      check::require(ok, "inventory accepted a subset fingerprint missing norm_k");
    }

    // ---- family() entity self-check (wiring contract) ------------------------------------------
    {
      const tela::engine::Family f = qi::family();
      check::require(std::strcmp(f.name, "qwenimage") == 0, "family name wrong");
      check::require(f.probe != nullptr, "family probe pointer must be set");
      // Every engine-bound slot except quantize/resolve_alias must be mounted;
      // those two remain honestly null for this family.
      check::require(f.find_default_ckpt != nullptr && f.create != nullptr,
                     "engine-bound slots (ckpt resolver, create) must stay wired");
      check::require(f.options != nullptr && f.validate != nullptr,
                     "option surface (option_defs/validate) must be mounted");
      check::require(f.quantize == nullptr && f.resolve_alias == nullptr,
                     "quantize/resolve_alias stay honestly null for qwenimage");
      // The probe entry point itself round-trips through ModelSpec on the positive sample.
      const Safetensors st = std::move(*open_file(dir, "mini.safetensors"));
      const auto spec = qi::probe_model_spec(st);
      check::require(spec.has_value(), "probe_model_spec failed on positive sample");
      check::require(std::strcmp(spec->family, "qwenimage") == 0 && spec->total_blocks == a.layers &&
                         spec->spatial_multiple == qi::k_vae_spatial_scale &&
                         spec->latent_channels == a.latent && spec->supports_image && !spec->supports_video,
                     "ModelSpec fields disagree with family constants");
      const Safetensors foreign_st = std::move(*open_file(dir, "foreign.safetensors"));
      check::require(!qi::probe_model_spec(foreign_st).has_value(), "probe_model_spec claimed a foreign file");
    }

    std::printf("[qwenimage_probe] mini universe %d keys verified; six negative classes rejected\n",
                int(a.layers * 20 + 9));
    return 0;
  });
}