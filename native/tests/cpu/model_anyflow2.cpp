#include "check.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "lora/lora.h"
#include "models/common/horizon_basis.h"
#include "models/common/sampler.h"
#include "models/h3/config.h"
#include "models/h3/dit.h"
#include "models/h3/lora_policy.h"
#include "models/h3/options.h"
#include "models/h3/step_head.h"

#include <cuda_bf16.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace h3;
namespace fs = std::filesystem;
using check::require;

void write_bf16_st(const fs::path& path,
                   const std::vector<std::tuple<std::string, std::vector<std::int64_t>, float>>& tensors,
                   const std::vector<std::pair<std::string, std::string>>& meta = {},
                   const std::vector<std::pair<std::string, float>>& f32_scalars = {}) {
  std::vector<std::vector<__nv_bfloat16>> storage;
  std::vector<float> scalar_storage;
  storage.reserve(tensors.size());
  scalar_storage.reserve(f32_scalars.size());
  std::vector<std::pair<std::string, TensorView>> views;
  for (const auto& [name, shape, val] : tensors) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= std::size_t(d);
    storage.emplace_back(n, __float2bfloat16_rn(val));
    views.push_back({name, {Dtype::bf16, shape, reinterpret_cast<const std::byte*>(storage.back().data()),
                            n * sizeof(__nv_bfloat16), 0}});
  }
  for (const auto& [name, val] : f32_scalars) {
    scalar_storage.push_back(val);
    views.push_back({name, {Dtype::f32, {}, reinterpret_cast<const std::byte*>(&scalar_storage.back()),
                            sizeof(float), 0}});
  }
  write_safetensors(path, views, meta);
}

void write_stub_ckpt(const fs::path& path, bool has_audio, int pdd_steps = 1, bool with_basis = false) {
  std::vector<std::tuple<std::string, std::vector<std::int64_t>, float>> t = {
      {"adaln_t_table", {model::curve_rows, model::curve_dim}, 0.f},
      {"final_layer.video_out.weight", {std::int64_t(pdd_steps) * model::video_in, model::hidden}, 0.01f},
  };
  if (has_audio) {
    t.push_back({"audio_patch_proj.weight", {model::hidden, model::audio_in}, 0.01f});
    t.push_back({"final_layer.audio_out.weight", {std::int64_t(pdd_steps) * model::audio_in, model::hidden}, 0.01f});
  }
  std::vector<std::pair<std::string, std::string>> meta;
  if (pdd_steps > 1) meta.push_back({"config", R"({"transformer":{"pdd_steps":6}})"});
  if (with_basis) {
    t.push_back({"model.diffusion_model.proj_out.basis_proj.lora_A.weight", {8, model::hidden}, 0.01f});
    t.push_back({"model.diffusion_model.proj_out.basis_proj.lora_B.weight", {4 * model::video_in, 8}, 0.01f});
    if (has_audio) {
      t.push_back({"model.diffusion_model.audio_proj_out.basis_proj.lora_A.weight", {8, model::hidden}, 0.01f});
      t.push_back({"model.diffusion_model.audio_proj_out.basis_proj.lora_B.weight", {4 * model::audio_in, 8}, 0.01f});
    }
    meta.push_back({"horizon_basis", "triangular"});
    meta.push_back({"horizon_final_step_scale", "0.6"});
    meta.push_back({"horizon_steps", "4"});
  }
  write_bf16_st(path, t, meta);
}

void write_anyflow_lora(const fs::path& path, std::string_view pfx, bool with_audio, bool kohya = false,
                        const std::vector<std::pair<std::string, std::string>>& meta = {},
                        const std::vector<std::pair<std::string, float>>& alphas = {}) {
  const std::string down = kohya ? ".lora_down.weight" : ".lora_A.weight";
  const std::string up = kohya ? ".lora_up.weight" : ".lora_B.weight";
  const std::string p(pfx);
  std::vector<std::tuple<std::string, std::vector<std::int64_t>, float>> t = {
      {p + "transformer_blocks.0.attn.to_q" + down, {8, model::hidden}, 0.01f},
      {p + "transformer_blocks.0.attn.to_q" + up, {model::heads * model::head_dim, 8}, 0.01f},
      {p + "transformer_blocks.0.attn.to_k" + down, {8, model::hidden}, 0.01f},
      {p + "transformer_blocks.0.attn.to_k" + up, {model::heads * model::head_dim, 8}, 0.01f},
      {p + "transformer_blocks.0.attn.to_v" + down, {8, model::hidden}, 0.01f},
      {p + "transformer_blocks.0.attn.to_v" + up, {model::heads * model::head_dim, 8}, 0.01f},
      {p + "transformer_blocks.0.ff.net.0.proj" + down, {8, model::hidden}, 0.01f},
      {p + "transformer_blocks.0.ff.net.0.proj" + up, {2 * model::ffn, 8}, 0.01f},
      {p + "proj_out.basis_proj" + down, {8, model::hidden}, 0.01f},
      {p + "proj_out.basis_proj" + up, {4 * model::video_in, 8}, 0.01f},
  };
  if (with_audio) {
    t.push_back({p + "audio_proj_out.basis_proj" + down, {8, model::hidden}, 0.01f});
    t.push_back({p + "audio_proj_out.basis_proj" + up, {4 * model::audio_in, 8}, 0.01f});
  }
  write_bf16_st(path, t, meta, alphas);
}

void test_basis_math_oracle() {
  const std::vector<float> sig_ref = model::shifted_schedule(4, 12.f, 1.f, 0.6f);
  const std::vector<float> sig_t2v = model::shifted_schedule(4, 12.f, 1.f, 0.5f);
  const std::array<float, 5> want_ref = {1.0f, 0.9689441f, 0.90566038f, 0.70588235f, 0.0f};
  const std::array<float, 5> want_t2v = {1.0f, 0.96774194f, 0.9f, 0.66666667f, 0.0f};
  require(sig_ref.size() == 5 && sig_t2v.size() == 5, "4-step shifted_schedule length");
  for (std::size_t i = 0; i < 5; ++i) {
    require(std::fabs(sig_ref[i] - want_ref[i]) < 1e-6f, "Ref2VA shifted_schedule parity");
    require(std::fabs(sig_t2v[i] - want_t2v[i]) < 1e-6f, "T2VA shifted_schedule parity");
  }

  struct PeakCheck {
    int step;
    int v_idx;
    float v_val;
    int a_idx;
    float a_val;
  };
  const std::array<PeakCheck, 4> ref_peaks = {{
      {0, 34, 0.03710778f, 34, 0.03422377f},
      {1, 69, 0.04115428f, 69, 0.03575156f},
      {2, 105, 0.05522918f, 105, 0.03882272f},
      {3, 126, 0.11373073f, 126, 0.06106136f},
  }};
  const std::array<PeakCheck, 4> t2v_peaks = {{
      {0, 35, 0.03641828f, 35, 0.03348360f},
      {1, 71, 0.04075654f, 71, 0.03509840f},
      {2, 108, 0.05725759f, 108, 0.03858084f},
      {3, 126, 0.12042077f, 126, 0.06869403f},
  }};

  std::vector<float> cv(128), ca(128);
  for (const PeakCheck& pk : ref_peaks) {
    const float sv = basis::coeffs(basis::Kind::triangular, sig_ref[pk.step], sig_ref[pk.step + 1], 12.f, cv, 12.f);
    const float sa = basis::coeffs(basis::Kind::triangular, sig_ref[pk.step], sig_ref[pk.step + 1], 12.f, ca, 3.f);
    require(std::fabs(sv - 1.f) < 1e-6f && std::fabs(sa - 1.f) < 1e-6f, "Ref2VA partition of unity");
    require(std::fabs(cv[pk.v_idx] - pk.v_val) < 1e-6f, "Ref2VA video coeff oracle");
    require(std::fabs(ca[pk.a_idx] - pk.a_val) < 1e-6f, "Ref2VA audio coeff oracle");
  }
  for (const PeakCheck& pk : t2v_peaks) {
    const float sv = basis::coeffs(basis::Kind::triangular, sig_t2v[pk.step], sig_t2v[pk.step + 1], 12.f, cv, 12.f);
    const float sa = basis::coeffs(basis::Kind::triangular, sig_t2v[pk.step], sig_t2v[pk.step + 1], 12.f, ca, 3.f);
    require(std::fabs(sv - 1.f) < 1e-6f && std::fabs(sa - 1.f) < 1e-6f, "T2VA partition of unity");
    require(std::fabs(cv[pk.v_idx] - pk.v_val) < 1e-6f, "T2VA video coeff oracle");
    require(std::fabs(ca[pk.a_idx] - pk.a_val) < 1e-6f, "T2VA audio coeff oracle");
  }

  for (int k : {1, 16, 128, 300}) {
    std::vector<float> c(static_cast<std::size_t>(k), 0.f);
    const float s1 = basis::coeffs(basis::Kind::triangular, 0.8f, 0.2f, 1.f, c);
    require(std::fabs(s1 - 1.f) < 1e-6f, "shift=1.0 partition of unity");
    const float sp = basis::coeffs(basis::Kind::triangular, 0.5f, 0.5f, 12.f, c);
    require(std::fabs(sp - 1.f) < 1e-6f, "point query partition of unity");
    const float s0 = basis::coeffs(basis::Kind::triangular, 1.f, 1.f, 12.f, c);
    require(std::fabs(s0 - 1.f) < 1e-6f && std::fabs(c[0] - 1.f) < 1e-6f, "point query at sigma=1");
    const float send = basis::coeffs(basis::Kind::triangular, 0.f, 0.f, 12.f, c);
    require(std::fabs(send - 1.f) < 1e-6f && std::fabs(c.back() - 1.f) < 1e-6f, "point query at sigma=0");
  }

  std::vector<float> taylor_lo(16), taylor_hi(16);
  const float slo = basis::coeffs(basis::Kind::triangular, 0.5f, 0.4999f, 1.0005f, taylor_lo);
  const float shi = basis::coeffs(basis::Kind::triangular, 0.5f, 0.48f, 1.05f, taylor_hi);
  require(std::fabs(slo - 1.f) < 1e-6f && std::fabs(shi - 1.f) < 1e-6f, "Taylor boundary smooth partition of unity");

  std::vector<float> pt(16), clamped(16);
  (void)basis::coeffs(basis::Kind::triangular, 0.5f, 0.5f, 12.f, pt);
  const float s_clamp = basis::coeffs(basis::Kind::triangular, 0.5f, 0.5f + 5e-6f, 12.f, clamped);
  require(std::fabs(s_clamp - 1.f) < 1e-6f, "(sigma, sigma+1e-5] clamps to unit-sum point query");
  for (std::size_t i = 0; i < pt.size(); ++i)
    require(std::fabs(pt[i] - clamped[i]) < 1e-6f, "clamped point query equals exact point query");

  std::vector<float> empty_c;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  require(!check::error_of([&] { (void)basis::coeffs(basis::Kind::triangular, 0.5f, 0.5f + 1e-3f, 12.f, pt); }).empty(),
          "ascending sigma throws");
  require(!check::error_of([&] { (void)basis::coeffs(basis::Kind::triangular, -0.1f, -0.2f, 12.f, pt); }).empty(),
          "negative sigma throws");
  require(!check::error_of([&] { (void)basis::coeffs(basis::Kind::triangular, 1.1f, 0.5f, 12.f, pt); }).empty(),
          "sigma > 1 throws");
  require(!check::error_of([&] { (void)basis::coeffs(basis::Kind::triangular, nan, 0.5f, 12.f, pt); }).empty(),
          "NaN sigma throws");
  require(!check::error_of([&] { (void)basis::coeffs(basis::Kind::triangular, inf, 0.5f, 12.f, pt); }).empty(),
          "Inf sigma throws");
  require(!check::error_of([&] { (void)basis::coeffs(basis::Kind::triangular, 0.8f, 0.2f, 0.f, pt); }).empty(),
          "shift <= 0 throws");
  require(!check::error_of([&] { (void)basis::coeffs(basis::Kind::triangular, 0.8f, 0.2f, 12.f, empty_c); }).empty(),
          "empty out throws");
}

void test_policy_prefixes_and_guards() {
  const check::ScratchDir tmp("anyflow2_policy");
  const auto linears = model::linears();
  const lora::KeyPolicy pol = model::lora_policy();

  const auto q = model::h3_lora_alias("transformer_blocks.3.attn.to_q");
  const auto k = model::h3_lora_alias("transformer_blocks.3.attn.to_k");
  const auto v = model::h3_lora_alias("transformer_blocks.3.attn.to_v");
  const auto ff = model::h3_lora_alias("transformer_blocks.3.ff.net.0.proj");
  require(q && q->target_key == "blocks.3.attn.qkv_proj" && q->row_offset == 0 && !q->swap_up_halves, "to_q alias");
  require(k && k->target_key == "blocks.3.attn.qkv_proj" && k->row_offset == model::heads * model::head_dim, "to_k alias");
  require(v && v->target_key == "blocks.3.attn.qkv_proj" && v->row_offset == 2 * model::heads * model::head_dim, "to_v alias");
  require(ff && ff->target_key == "blocks.3.mlp.fc1" && ff->swap_up_halves, "ff.net.0.proj swap");

  require(model::is_h3_basis_tensor("proj_out.basis_proj.lora_A.weight"), "bare basis tensor");
  require(model::is_h3_basis_tensor("base_model.model.audio_proj_out.basis_proj.lora_up.weight"), "prefixed kohya basis");
  require(!model::is_h3_basis_tensor("proj_out.basis_proj.junk.lora_A.weight"), "bogus basis subkey rejected");
  require(!model::is_h3_basis_tensor("proj_out.basis_proj.lora_A.real.weight"), "PEFT infix rejected");

  for (const auto& [tag, pfx, kohya] : std::vector<std::tuple<std::string, std::string, bool>>{
           {"bare", "", false},
           {"base_model", "base_model.model.", false},
           {"dm", "model.diffusion_model.", false},
           {"transformer", "transformer.", false},
           {"kohya", "", true},
       }) {
    const fs::path lp = tmp.dir / ("af2_" + tag + "_ref2va.safetensors");
    write_anyflow_lora(lp, pfx, true, kohya, {}, {{pfx + "proj_out.basis_proj.alpha", 4.f}});
    require(!model::has_dit_overlay_tensors(lp), tag + ": has_dit_overlay_tensors must be false");
    require(model::has_h3_basis_head(lp), tag + ": has_h3_basis_head must be true");
    const lora::Stack st = lora::open(std::array{lora::File{lp, 1.f, lora::Apply::fold}}, linears, pol);
    const auto src = model::find_basis_source(st, lora::Apply::fold, true);
    require(src.has_value(), tag + ": find_basis_source finds basis");
    basis::validate_streams(*src->file, src->path, model::h3_basis_streams(true), 1.f);
    const basis::Meta m = basis::parse_meta(*src->file, src->path);
    require(std::fabs(m.final_step_scale - 0.6f) < 1e-6f && m.default_steps == 4, tag + ": fallback meta");
  }

  const fs::path peft_basis = tmp.dir / "peft_basis.safetensors";
  write_bf16_st(peft_basis, {{"proj_out.basis_proj.lora_A.real.weight", {8, model::hidden}, 0.01f}});
  require(check::error_of([&] {
            (void)lora::open(std::array{lora::File{peft_basis, 1.f, lora::Apply::fold}}, linears, pol);
          }).find("convert_anyflow2.py") != std::string::npos,
          "unconverted PEFT basis infix rejected");

  const fs::path peft_blk = tmp.dir / "peft_blk.safetensors";
  write_bf16_st(peft_blk, {{"transformer_blocks.0.attn.to_q.lora_A.real.weight", {8, model::hidden}, 0.01f}});
  require(check::error_of([&] {
            (void)lora::open(std::array{lora::File{peft_blk, 1.f, lora::Apply::fold}}, linears, pol);
          }).find("convert_anyflow2.py") != std::string::npos,
          "unconverted PEFT block infix rejected");

  const fs::path bogus_basis = tmp.dir / "bogus_basis.safetensors";
  write_bf16_st(bogus_basis, {{"proj_out.basis_proj.junk.lora_A.weight", {8, model::hidden}, 0.01f},
                              {"proj_out.basis_proj.junk.lora_B.weight", {model::video_in, 8}, 0.01f}});
  require(check::error_of([&] {
            (void)lora::open(std::array{lora::File{bogus_basis, 1.f, lora::Apply::fold}}, linears, pol);
          }).find("names no linear") != std::string::npos,
          "bogus basis subkey fails in lora::open");

  const fs::path orphan_b = tmp.dir / "orphan_b.safetensors";
  write_bf16_st(orphan_b, {{"proj_out.basis_proj.lora_B.weight", {4 * model::video_in, 8}, 0.01f}});
  require(check::error_of([&] {
            const Safetensors st(orphan_b);
            basis::validate_streams(st, orphan_b, model::h3_basis_streams(false), 1.f);
          }).find("orphaned") != std::string::npos,
          "orphaned lora_B fails fast");

  const fs::path bad_meta = tmp.dir / "bad_meta.safetensors";
  write_anyflow_lora(bad_meta, "", true, false, {{"horizon_basis", "fourier"}});
  require(check::error_of([&] {
            const Safetensors st(bad_meta);
            (void)basis::parse_meta(st, bad_meta);
          }).find("fourier") != std::string::npos,
          "unknown horizon_basis fails fast");

  const fs::path ckpt_va = tmp.dir / "ckpt_va.safetensors";
  const fs::path ckpt_img = tmp.dir / "ckpt_img.safetensors";
  const fs::path ckpt_pdd = tmp.dir / "ckpt_pdd.safetensors";
  const fs::path ckpt_self = tmp.dir / "ckpt_self.safetensors";
  const fs::path ckpt_both = tmp.dir / "ckpt_both.safetensors";
  const fs::path af_va = tmp.dir / "af2_va.safetensors";
  const fs::path af_va2 = tmp.dir / "af2_va2.safetensors";
  const fs::path af_no_aud = tmp.dir / "af2_no_aud.safetensors";
  write_stub_ckpt(ckpt_va, true, 1, false);
  write_stub_ckpt(ckpt_img, false, 1, false);
  write_stub_ckpt(ckpt_pdd, true, 6, false);
  write_stub_ckpt(ckpt_self, true, 1, true);
  write_stub_ckpt(ckpt_both, true, 6, true);
  write_anyflow_lora(af_va, "", true);
  write_anyflow_lora(af_va2, "", true);
  write_anyflow_lora(af_no_aud, "", false);

  model::validate_head_compat(ckpt_va, std::array{lora::File{af_va, 1.f, lora::Apply::fold}}, {}, {});
  model::validate_head_compat(ckpt_img, std::array{lora::File{af_va, 1.f, lora::Apply::fold}}, {}, {});
  model::validate_head_compat(ckpt_pdd, std::array{lora::File{af_va, 0.f, lora::Apply::fold}}, {}, {});

  require(check::error_of([&] {
            model::validate_head_compat(ckpt_pdd, std::array{lora::File{af_va, 1.f, lora::Apply::fold}}, {}, {});
          }).find("PDD multi-head") != std::string::npos,
          "AnyFlow2 + PDD fails fast");
  require(check::error_of([&] {
            model::validate_head_compat(ckpt_va, std::array{lora::File{af_va, 1.f, lora::Apply::fold}}, af_va2, {});
          }).find("--dwd-adapter") != std::string::npos,
          "AnyFlow2 + DWD fails fast");
  require(check::error_of([&] {
            model::validate_head_compat(ckpt_va, std::array{lora::File{af_va, 1.f}, lora::File{af_va2, 1.f}}, {}, {});
          }).find("conflicting AnyFlow 2.0") != std::string::npos,
          "2 AnyFlow2 LoRAs fail fast");
  require(check::error_of([&] {
            model::validate_head_compat(ckpt_self, std::array{lora::File{af_va, 1.f}}, {}, {});
          }).find("already embeds") != std::string::npos,
          "AnyFlow2 LoRA on self-contained checkpoint fails fast");
  require(check::error_of([&] {
            model::validate_head_compat(ckpt_both, {}, {}, {});
          }).find("both PDD") != std::string::npos,
          "checkpoint with both PDD and basis fails fast");
  require(check::error_of([&] {
            model::validate_head_compat(ckpt_va, std::array{lora::File{af_no_aud, 1.f}}, {}, {});
          }).find("audio_proj_out.basis_proj") != std::string::npos,
          "missing audio basis on VA checkpoint fails fast");
  require(check::error_of([&] {
            model::validate_head_compat(ckpt_va, std::array{lora::File{af_va, std::numeric_limits<float>::quiet_NaN()}},
                                        {}, {});
          }).find("non-finite") != std::string::npos,
          "NaN strength fails fast");

  const lora::Stack zero_stack = lora::open(std::array{lora::File{af_va, 0.f, lora::Apply::fold}}, linears, pol);
  require(!model::find_basis_source(zero_stack, lora::Apply::fold, true).has_value(),
          "strength == 0 disables basis head cleanly");
}

void test_defaults_and_auto_preset() {
  const check::ScratchDir tmp("anyflow2_defaults");
  const fs::path def_preset = tmp.dir / "default.txt";
  {
    std::ofstream out(def_preset);
    out << "checkpoint=base.safetensors\n"
        << "lora=pika.safetensors:1\n"
        << "knots=1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0\n"
        << "spark=on\n";
  }

  model::StepHead af_head{};
  af_head.kind = model::HeadKind::horizon_basis;
  af_head.default_final_step_scale = 0.6f;
  af_head.default_steps = 4;

  {
    model::Options o;
    const char* src = model::apply_head_defaults(o, af_head, true);
    require(src && std::string_view(src) == "anyflow2", "default anyflow2 provenance");
    require(o.pack.sampler == model::Sampler::euler && o.cfg_scale == 1.f && o.pack.knots.size() == 5,
            "default 4-step euler cfg=1");
  }
  {
    model::Options o = model::parse(std::vector<std::string_view>{"steps=8", "shift=8/2"});
    const char* src = model::apply_head_defaults(o, af_head, true);
    require(src && std::string_view(src) == "anyflow2" && o.pack.knots.size() == 9, "steps=8 uses anyflow2 schedule");
    require(std::fabs(o.pack.knots[1] - model::shifted_schedule(8, 8.f, 1.f, 0.6f)[1]) < 1e-6f, "shift=8/2 honored");
  }
  {
    model::Options o = model::parse(std::vector<std::string_view>{"knots=1.0,0.5,0.0", "sampler=lcm", "cfg=3.0"});
    const char* src = model::apply_head_defaults(o, af_head, true);
    require(src == nullptr && o.pack.knots.size() == 3 && o.pack.sampler == model::Sampler::lcm && o.cfg_scale == 3.f,
            "explicit knots/sampler/cfg preserved");
  }

  auto sim_auto = [&](std::vector<std::string_view> head_pairs, std::vector<std::string_view> tail_pairs) {
    engine::Options parsed;
    bool has_loras = false;
    engine::apply_pairs(parsed, head_pairs, has_loras);
    const std::string preset_arg = "preset=" + def_preset.string();
    const std::string_view psv(preset_arg);
    engine::apply_pairs(parsed, std::span(&psv, 1), has_loras);
    parsed.auto_preset_lora_count = parsed.loras.size();
    parsed.auto_preset_extra_count = parsed.extra.size();
    engine::apply_pairs(parsed, tail_pairs, has_loras);
    return model::parse(parsed);
  };

  {
    model::Options m = sim_auto({}, {"lora=style.safetensors:0.5", "lora=anyflow2.safetensors:1.0"});
    require(m.auto_preset_lora_count == 1 && m.loras.size() == 3 && !m.has_explicit_knots,
            "default.txt + style + anyflow2 tracks provenance and implicit knots");
    require(m.loras[0].path == "pika.safetensors" && m.loras[1].path == "style.safetensors" &&
                m.loras[2].path == "anyflow2.safetensors",
            "shared has_loras preserves style alongside pika");
    const char* src = model::apply_head_defaults(m, af_head, true);
    require(src && std::string_view(src) == "anyflow2" && m.pack.knots.size() == 5,
            "implicit default.txt knots replaced by AnyFlow2 4-step schedule");
  }
  {
    model::Options m = sim_auto({}, {"lora=none", "lora=anyflow2.safetensors:1.0"});
    require(m.auto_preset_lora_count == 0 && m.loras.size() == 1 && m.loras[0].path == "anyflow2.safetensors",
            "lora=none clears auto_preset_lora_count");
  }
  {
    model::Options m = sim_auto({"lora=old.safetensors", "reset=on"}, {"lora=anyflow2.safetensors:1.0"});
    require(m.auto_preset_lora_count == 1 && m.loras.size() == 2 && m.loras[1].path == "anyflow2.safetensors",
            "reset=on + auto_preset + anyflow2 provenance");
  }
  {
    const std::string preset_arg = "preset=" + def_preset.string();
    const model::Options explicit_p =
        model::parse(engine::parse(std::vector<std::string_view>{preset_arg, "lora=anyflow2.safetensors:1.0"}));
    require(explicit_p.auto_preset_lora_count == 0 && explicit_p.has_explicit_knots && explicit_p.pack.knots.size() == 7,
            "explicit --preset default.txt preserves preset knots and LoRAs");
  }
}

void test_export_round_trip() {
  const check::ScratchDir tmp("anyflow2_export");
  const fs::path src_path = tmp.dir / "af2_ref2va_src.safetensors";
  const fs::path dst_path = tmp.dir / "exported.safetensors";
  write_anyflow_lora(src_path, "", true, false,
                     {{"horizon_basis", "triangular"}, {"horizon_final_step_scale", "0.6"}, {"horizon_steps", "4"}});

  const Safetensors src_st(src_path);
  const auto streams = model::h3_basis_streams(true);
  const basis::ExportData exp = basis::prepare_export(src_st, src_path, streams, 0.75f, "model.diffusion_model.");
  require(exp.specs.size() == 6 && exp.payloads.size() == 6, "2 streams x (A, B, alpha) exported");

  SafetensorsStreamWriter writer(dst_path, exp.specs, exp.metadata);
  for (const auto& p : exp.payloads) writer.write_host(p.data(), p.size());
  writer.finish();

  const Safetensors rt(dst_path);
  const basis::Meta m = basis::parse_meta(rt, dst_path);
  require(m.kind == basis::Kind::triangular && std::fabs(m.final_step_scale - 0.6f) < 1e-6f && m.default_steps == 4,
          "exported metadata round-trips");
  basis::validate_streams(rt, dst_path, streams, 1.f);
  const float v_scale = lora::resolve_scale(rt, dst_path, "model.diffusion_model.proj_out.basis_proj", 8, 1.f);
  const float a_scale = lora::resolve_scale(rt, dst_path, "model.diffusion_model.audio_proj_out.basis_proj", 8, 1.f);
  require(std::fabs(v_scale - 0.75f) < 1e-6f && std::fabs(a_scale - 0.75f) < 1e-6f,
          "exported F32 alpha preserves exact 0.75 scale");

  const basis::ExportData img_exp =
      basis::prepare_export(src_st, src_path, std::span(streams).subspan(0, 1), 1.f, "model.diffusion_model.");
  require(img_exp.specs.size() == 2, "audio-less export skips audio stream and unit-scale alpha");
}

}

int main() {
  return check::run("model_anyflow2", [] {
    test_basis_math_oracle();
    test_policy_prefixes_and_guards();
    test_defaults_and_auto_preset();
    test_export_round_trip();
  });
}
