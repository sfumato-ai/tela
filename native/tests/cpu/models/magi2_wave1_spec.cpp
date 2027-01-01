#include "common/test_support.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/common/checkpoint.h"
#include "models/common/quant_meta.h"
#include "models/common/tokenizer_io.h"
#include "models/magi2/options.h"
#include "seppia/weights.h"
#include "text/tokenizer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;

void append_le32(std::vector<std::uint8_t>& dst, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) dst.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}

void append_le64(std::vector<std::uint8_t>& dst, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) dst.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}

void append_gguf_str(std::vector<std::uint8_t>& dst, std::string_view sv) {
  append_le64(dst, static_cast<std::uint64_t>(sv.size()));
  dst.insert(dst.end(), sv.begin(), sv.end());
}

void write_bytes(const fs::path& path, const std::vector<std::uint8_t>& data) {
  std::ofstream out(path, std::ios::binary);
  check::require(bool(out), "failed to open " + path.string());
  out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
  check::require(bool(out), "failed to write " + path.string());
}

std::string byte_level_symbol(int b) {
  std::array<std::int32_t, 256> b2c{};
  std::int32_t nxt = 256;
  for (int i = 0; i < 256; ++i) {
    const bool vis = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || (i >= 174 && i <= 255);
    b2c[static_cast<std::size_t>(i)] = vis ? i : nxt++;
  }
  const std::int32_t cp = b2c[static_cast<std::size_t>(b)];
  std::string out;
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
  return out;
}

fs::path write_valid_gguf_with_tokenizer(const fs::path& dir, const char* filename) {
  constexpr std::uint32_t k_type_u32 = 4;
  constexpr std::uint32_t k_type_i32 = 5;
  constexpr std::uint32_t k_type_str = 8;
  constexpr std::uint32_t k_type_arr = 9;

  std::vector<std::string> tokens;
  tokens.reserve(260);
  for (int b = 0; b < 256; ++b) tokens.push_back(byte_level_symbol(b));
  tokens.push_back(byte_level_symbol(' ') + "a");
  tokens.push_back("ab");
  tokens.push_back("<|im_start|>");
  tokens.push_back("<|im_end|>");

  std::vector<std::int32_t> token_types(tokens.size(), 1);
  token_types[258] = 3;
  token_types[259] = 3;

  const std::vector<std::string> merges = {
      byte_level_symbol(' ') + " a",
      "a b",
  };

  std::vector<std::uint8_t> buf;
  buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
  append_le32(buf, 3u);
  append_le64(buf, 1u);  // 1 tensor
  append_le64(buf, 7u);  // 7 KV entries

  append_gguf_str(buf, "general.architecture");
  append_le32(buf, k_type_str);
  append_gguf_str(buf, "qwen35");

  append_gguf_str(buf, "tokenizer.ggml.model");
  append_le32(buf, k_type_str);
  append_gguf_str(buf, "gpt2");

  append_gguf_str(buf, "tokenizer.ggml.pre");
  append_le32(buf, k_type_str);
  append_gguf_str(buf, "qwen2");

  append_gguf_str(buf, "tokenizer.ggml.tokens");
  append_le32(buf, k_type_arr);
  append_le32(buf, k_type_str);
  append_le64(buf, static_cast<std::uint64_t>(tokens.size()));
  for (const std::string& t : tokens) append_gguf_str(buf, t);

  append_gguf_str(buf, "tokenizer.ggml.token_type");
  append_le32(buf, k_type_arr);
  append_le32(buf, k_type_i32);
  append_le64(buf, static_cast<std::uint64_t>(token_types.size()));
  for (std::int32_t tt : token_types) append_le32(buf, static_cast<std::uint32_t>(tt));

  append_gguf_str(buf, "tokenizer.ggml.merges");
  append_le32(buf, k_type_arr);
  append_le32(buf, k_type_str);
  append_le64(buf, static_cast<std::uint64_t>(merges.size()));
  for (const std::string& m : merges) append_gguf_str(buf, m);

  append_gguf_str(buf, "tokenizer.ggml.eos_token_id");
  append_le32(buf, k_type_u32);
  append_le32(buf, 259u);

  // 1 tensor: blk.0.norm.weight F32 [4]
  append_gguf_str(buf, "blk.0.norm.weight");
  append_le32(buf, 1u);
  append_le64(buf, 4u);
  append_le32(buf, 0u);  // GGML_TYPE_F32
  append_le64(buf, 0u);  // offset

  while ((buf.size() % 32u) != 0u) buf.push_back(0u);
  for (int i = 0; i < 4; ++i) {
    const float v = static_cast<float>(i + 1);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    append_le32(buf, bits);
  }

  const fs::path p = dir / filename;
  write_bytes(p, buf);
  return p;
}

void test_dtype_i16_u16_roundtrip(const fs::path& dir) {
  const std::array<std::int16_t, 4> i16_vals = {-32768, -1, 0, 32767};
  const std::array<std::uint16_t, 4> u16_vals = {0u, 1u, 12345u, 65535u};
  const std::int16_t i16_scalar = -42;
  const std::uint16_t u16_scalar = 40000u;

  const fs::path p = dir / "dtype_i16_u16.safetensors";
  const std::vector<std::pair<std::string, TensorView>> views = {
      {"t.i16", TensorView{Dtype::i16, {2, 2}, reinterpret_cast<const std::byte*>(i16_vals.data()),
                           i16_vals.size() * sizeof(std::int16_t)}},
      {"t.u16", TensorView{Dtype::u16, {4}, reinterpret_cast<const std::byte*>(u16_vals.data()),
                           u16_vals.size() * sizeof(std::uint16_t)}},
      {"s.i16", TensorView{Dtype::i16, {}, reinterpret_cast<const std::byte*>(&i16_scalar), sizeof(i16_scalar)}},
      {"s.u16", TensorView{Dtype::u16, {1}, reinterpret_cast<const std::byte*>(&u16_scalar), sizeof(u16_scalar)}},
  };
  write_safetensors(p, views);

  const Safetensors st(p);
  check::require(std::string_view(dtype_name(Dtype::i16)) == "I16", "dtype_name(i16) must be I16");
  check::require(std::string_view(dtype_name(Dtype::u16)) == "U16", "dtype_name(u16) must be U16");

  const TensorView& vi = expect_tensor(st, "t.i16", Dtype::i16, {2, 2});
  const TensorView& vu = expect_tensor(st, "t.u16", Dtype::u16, {4});
  std::array<std::int16_t, 4> got_i{};
  std::array<std::uint16_t, 4> got_u{};
  std::memcpy(got_i.data(), vi.data, vi.bytes);
  std::memcpy(got_u.data(), vu.data, vu.bytes);
  check::require(got_i == i16_vals, "Dtype::i16 roundtrip mismatch");
  check::require(got_u == u16_vals, "Dtype::u16 roundtrip mismatch");
  check::require(read_scalar_f64(st, "s.i16") == -42.0, "read_scalar_f64(i16) mismatch");
  check::require(read_scalar_f64(st, "s.u16") == 40000.0, "read_scalar_f64(u16) mismatch");
  std::printf("PASS magi2_wave1_spec: Dtype::i16/u16 roundtrip ok\n");
}

void test_checkpoint_probe_and_gguf_tokenizer(const fs::path& dir) {
  // 1. Plain Safetensors
  const fs::path plain_p = dir / "plain.safetensors";
  const std::array<float, 4> fvals = {1.f, 2.f, 3.f, 4.f};
  const std::vector<std::pair<std::string, TensorView>> plain_views = {
      {"w", TensorView{Dtype::f32, {2, 2}, reinterpret_cast<const std::byte*>(fvals.data()),
                       fvals.size() * sizeof(float)}},
  };
  write_safetensors(plain_p, plain_views);
  {
    const checkpoint::Meta m = checkpoint::probe(plain_p);
    check::require(std::holds_alternative<checkpoint::SafetensorsMeta>(m), "plain file must probe as SafetensorsMeta");
    check::require(checkpoint::as_safetensors(m) != nullptr && checkpoint::total_bytes(m) > 0,
                   "SafetensorsMeta helpers mismatch");
  }

  // 2. EXL3 (3D dense K=2 + 4D MoE K=4 mixed)
  const fs::path exl3_p = dir / "mixed_exl3.safetensors";
  std::vector<std::byte> tr_dense(std::size_t(8) * 8 * 32 * 2, std::byte{0});
  std::vector<std::byte> tr_moe(std::size_t(2) * 8 * 8 * 64 * 2, std::byte{0});
  std::vector<std::byte> vec_128(std::size_t(128) * 2, std::byte{0});
  std::vector<std::byte> vec_2x128(std::size_t(2) * 128 * 2, std::byte{0});
  const std::vector<std::pair<std::string, TensorView>> exl3_views = {
      {"layers.0.proj.trellis", TensorView{Dtype::i16, {8, 8, 32}, tr_dense.data(), tr_dense.size()}},
      {"layers.0.proj.suh", TensorView{Dtype::f16, {128}, vec_128.data(), vec_128.size()}},
      {"layers.0.proj.svh", TensorView{Dtype::f16, {128}, vec_128.data(), vec_128.size()}},
      {"layers.2.moe.trellis", TensorView{Dtype::i16, {2, 8, 8, 64}, tr_moe.data(), tr_moe.size()}},
      {"layers.2.moe.suh", TensorView{Dtype::f16, {2, 128}, vec_2x128.data(), vec_2x128.size()}},
      {"layers.2.moe.svh", TensorView{Dtype::f16, {2, 128}, vec_2x128.data(), vec_2x128.size()}},
  };
  write_safetensors(exl3_p, exl3_views);
  {
    const checkpoint::Meta m = checkpoint::probe(exl3_p);
    const auto* exl3 = std::get_if<checkpoint::Exl3Meta>(&m);
    check::require(exl3 != nullptr, "valid EXL3 must probe as Exl3Meta");
    check::require(exl3->trellis_count == 2 && exl3->min_bpw == 2 && exl3->max_bpw == 4,
                   "EXL3 min/max bpw or count mismatch");
    check::require(checkpoint::as_safetensors(m) != nullptr, "Exl3Meta must expose Safetensors");
  }

  // Corrupt EXL3 (K=5 invalid)
  const fs::path bad_exl3_p = dir / "bad_k5.safetensors";
  std::vector<std::byte> tr_k5(std::size_t(8) * 8 * 80 * 2, std::byte{0});
  const std::vector<std::pair<std::string, TensorView>> bad_exl3_views = {
      {"layers.0.proj.trellis", TensorView{Dtype::i16, {8, 8, 80}, tr_k5.data(), tr_k5.size()}},
      {"layers.0.proj.suh", TensorView{Dtype::f16, {128}, vec_128.data(), vec_128.size()}},
      {"layers.0.proj.svh", TensorView{Dtype::f16, {128}, vec_128.data(), vec_128.size()}},
  };
  write_safetensors(bad_exl3_p, bad_exl3_views);
  check::require(!check::error_of([&] { (void)checkpoint::probe(bad_exl3_p); }).empty(),
                 "EXL3 K=5 must be rejected fail-closed");

  // 3. GGUF + Tokenizer::from_gguf + tokenizer_io::load(gguf)
  const fs::path gguf_p = write_valid_gguf_with_tokenizer(dir, "mini_qwen35.gguf");
  {
    const checkpoint::Meta m = checkpoint::probe(gguf_p);
    const auto* gm = std::get_if<checkpoint::GgufMeta>(&m);
    check::require(gm != nullptr, "valid GGUF must probe as GgufMeta");
    check::require(checkpoint::as_safetensors(m) == nullptr, "GgufMeta as_safetensors must be null");
    check::require(gm->file.kv_string("general.architecture") == "qwen35", "GGUF architecture KV mismatch");
    check::require(gm->file.find("blk.0.norm.weight") != nullptr, "GGUF tensor lookup mismatch");

    const seppia::text::Tokenizer tok_direct = seppia::text::Tokenizer::from_gguf(gm->file);
    const seppia::text::Tokenizer tok_io = tokenizer_io::load(gguf_p);
    check::require(tokenizer_io::require_token_id(tok_direct, "<|im_start|>") == 258, "GGUF im_start id mismatch");
    check::require(tokenizer_io::require_token_id(tok_io, "<|im_end|>") == 259, "GGUF im_end id mismatch");
    const std::vector<std::int32_t> ids = tok_io.encode("<|im_start|> ab<|im_end|>", true);
    check::require(ids.size() >= 3 && ids.front() == 258 && ids.back() == 259,
                   "GGUF tokenizer special boundary mismatch");
    check::require(tok_io.encode("<|im_start|> ab<|im_end|>", true) ==
                       tok_direct.encode("<|im_start|> ab<|im_end|>", true),
                   "tokenizer_io::load(gguf) must match Tokenizer::from_gguf");
    check::require(tok_io.decode(ids) == "<|im_start|> ab<|im_end|>", "GGUF tokenizer decode roundtrip mismatch");

    // Reject extra_added on GGUF fail-closed
    constexpr std::array<std::pair<std::string_view, std::int32_t>, 1> k_extra = {{{"<extra>", 300}}};
    check::require(!check::error_of([&] { (void)tokenizer_io::load(gguf_p, k_extra); }).empty(),
                   "GGUF tokenizer_io::load with extra_added must fail closed");
  }

  // Corrupt GGUF
  const fs::path bad_gguf_p = dir / "bad.gguf";
  write_bytes(bad_gguf_p, {'N', 'O', 'P', 'E', 3, 0, 0, 0});
  check::require(!check::error_of([&] { (void)checkpoint::probe(bad_gguf_p); }).empty(),
                 "corrupt GGUF must fail closed");

  std::printf("PASS magi2_wave1_spec: checkpoint::probe (Safetensors/EXL3/GGUF) + Tokenizer::from_gguf ok\n");
}

void test_options_dit_quant_ext_and_profile() {
  {
    const std::array<std::string_view, 2> args = {"quant=dit=exl3", "quantize-profile=UD-EXL3-2.5"};
    const engine::Options opts = engine::parse(args);
    check::require(opts.dit_quant_ext == seppia::weights::QuantFormat::exl3, "quant=dit=exl3 parse mismatch");
    check::require(opts.quantize_profile == "ud-exl3-2.5", "quantize-profile must normalize to lowercase");
  }
  {
    const std::array<std::string_view, 2> args = {"quant=dit=mxfp4", "quant=dit=int8"};
    const engine::Options opts = engine::parse(args);
    check::require(!opts.dit_quant_ext.has_value(), "standard quant=dit=int8 must clear dit_quant_ext");
    check::require(opts.overrides.weights == linear::Format::int8, "quant=dit=int8 must set linear::Format::int8");
  }
  {
    const std::array<std::string_view, 2> args = {"quant=dit=int8", "quant=dit=exl3"};
    const engine::Options opts = engine::parse(args);
    check::require(opts.dit_quant_ext == seppia::weights::QuantFormat::exl3,
                   "quant=dit=int8 -> exl3 must set dit_quant_ext=exl3");
    check::require(!opts.overrides.weights.has_value() && !opts.overrides.linear.has_value(),
                   "quant=dit=int8 -> exl3 must clear overrides.weights and overrides.linear");
  }
  {
    const std::array<std::string_view, 1> args = {"quant=dit=iq2_xs"};
    const engine::Options opts = engine::parse(args);
    check::require(opts.dit_quant_ext == seppia::weights::QuantFormat::iq2_xs, "quant=dit=iq2_xs parse mismatch");
  }
  check::require(!check::error_of([] {
                   const std::array<std::string_view, 1> args = {"quant=dit=not_a_real_quant"};
                   (void)engine::parse(args);
                 }).empty(),
                 "unknown quant=dit value must throw");
  check::require(!check::error_of([] {
                   const std::array<std::string_view, 1> args = {"quantize-profile="};
                   (void)engine::parse(args);
                 }).empty(),
                 "empty quantize-profile must throw");
  std::printf("PASS magi2_wave1_spec: Options::{dit_quant_ext, quantize_profile} ok\n");
}

void test_comfy_quant_omitted_convrot(const fs::path& dir) {
  const fs::path p = dir / "comfy_quant_omitted_convrot.safetensors";
  const std::string_view j_asym = R"({"format":"asym_w4a8_int8","group_size":16,"convrot_groupsize":256})";
  const std::string_view j_off = R"({"format":"asym_w4a8_int8","convrot":false,"convrot_groupsize":256})";
  const std::string_view j_plain = R"({"format":"int8_tensorwise"})";
  const std::vector<std::pair<std::string, TensorView>> views = {
      {"asym.comfy_quant",
       TensorView{Dtype::u8, {static_cast<std::int64_t>(j_asym.size())},
                  reinterpret_cast<const std::byte*>(j_asym.data()), j_asym.size()}},
      {"off.comfy_quant",
       TensorView{Dtype::u8, {static_cast<std::int64_t>(j_off.size())},
                  reinterpret_cast<const std::byte*>(j_off.data()), j_off.size()}},
      {"plain.comfy_quant",
       TensorView{Dtype::u8, {static_cast<std::int64_t>(j_plain.size())},
                  reinterpret_cast<const std::byte*>(j_plain.data()), j_plain.size()}},
  };
  write_safetensors(p, views);
  const Safetensors st(p);
  check::require(quant::require_convrot_groupsize(st, "asym", 5120, "asym_w4a8_int8") == 256,
                 "omitted convrot with convrot_groupsize=256 must return 256");
  quant::verify_convrot_256(st, "asym", 5120, "asym_w4a8_int8");
  check::require(quant::require_convrot_groupsize(st, "off", 5120, "asym_w4a8_int8") == 0,
                 "explicit convrot=false must override convrot_groupsize");
  check::require(quant::require_convrot_groupsize(st, "plain", 5120, "int8_tensorwise") == 0,
                 "omitted convrot without convrot_groupsize must return 0");
  std::printf("PASS magi2_wave1_spec: comfy_quant omitted convrot ok\n");
}

void test_magi2_vram_and_ram_budget_resolution() {
  namespace m2 = tela::models::magi2;
  {
    const test::ScopedEnv clr_v("TELA_VRAM_BUDGET", nullptr);
    const test::ScopedEnv clr_r("TELA_RAM_BUDGET", nullptr);
    const std::array<std::string_view, 0> empty{};
    const engine::Options opts_def = engine::parse_with_auto_preset(empty, {}, false);
    check::require(opts_def.allow_resident_weights() && opts_def.vram_budget_mode == parse::BudgetMode::auto_,
                   "omitted --vram-budget must allow resident weights (auto mode)");
    check::require(!m2::resolve_optional_budget(opts_def.vram_budget_bytes).has_value(),
                   "default vram budget must resolve to auto (nullopt)");
    check::require(!m2::resolve_optional_budget(opts_def.ram_budget_bytes).has_value(),
                   "default ram budget must resolve to auto (nullopt)");

    for (const std::string_view tok : {"auto", "AUTO", "off", "none"}) {
      const std::string v_arg = "vram-budget=" + std::string(tok);
      const std::string r_arg = "ram-budget=" + std::string(tok);
      const std::array<std::string_view, 2> auto_args = {v_arg, r_arg};
      const engine::Options opts_auto = engine::parse_with_auto_preset(auto_args, {}, false);
      check::require(opts_auto.has_explicit_vram_budget && opts_auto.vram_budget_bytes == 0u &&
                         opts_auto.vram_budget_mode == parse::BudgetMode::auto_ && opts_auto.allow_resident_weights(),
                     "--vram-budget auto/off/none must stay auto (allow_resident_weights=true), NOT stream-only");
      check::require(opts_auto.has_explicit_ram_budget && opts_auto.ram_budget_bytes == 0u,
                     "--ram-budget auto/off/none must set explicit flag with 0 bytes");
      check::require(!m2::resolve_optional_budget(opts_auto.vram_budget_bytes).has_value(),
                     "--vram-budget auto must map to nullopt, NOT 0 bytes");
      check::require(!m2::resolve_optional_budget(opts_auto.ram_budget_bytes).has_value(),
                     "--ram-budget auto must map to nullopt, NOT 0 bytes");
    }

    const std::array<std::string_view, 2> zero_args = {"vram-budget=0", "ram-budget=0"};
    const engine::Options opts_zero = engine::parse_with_auto_preset(zero_args, {}, false);
    check::require(opts_zero.has_explicit_vram_budget && opts_zero.vram_budget_bytes == 0u &&
                       opts_zero.vram_budget_mode == parse::BudgetMode::zero && !opts_zero.allow_resident_weights(),
                   "--vram-budget 0 must select explicit stream-only mode (allow_resident_weights=false)");
    check::require(opts_zero.has_explicit_ram_budget && opts_zero.ram_budget_bytes == 0u &&
                       !m2::resolve_optional_budget(opts_zero.ram_budget_bytes).has_value(),
                   "--ram-budget 0 must map to uncapped/auto");

    const std::array<std::string_view, 2> cap_args = {"vram-budget=24gb", "ram-budget=64gb"};
    const engine::Options opts_cap = engine::parse_with_auto_preset(cap_args, {}, false);
    check::require(opts_cap.vram_budget_mode == parse::BudgetMode::capped && opts_cap.allow_resident_weights(),
                   "--vram-budget 24gb must set capped mode with allow_resident_weights=true");
    check::require(m2::resolve_optional_budget(opts_cap.vram_budget_bytes) == (std::size_t(24) << 30),
                   "--vram-budget 24gb mismatch");
    check::require(m2::resolve_optional_budget(opts_cap.ram_budget_bytes) == (std::size_t(64) << 30),
                   "--ram-budget 64gb mismatch");

    check::require(!check::error_of([] { (void)parse::budget_spec("vram-budget", "0gb"); }).empty(),
                   "--vram-budget 0gb must remain rejected as non-positive unit budget");
    check::require(!check::error_of([] { (void)parse::budget_spec("ram-budget", "0gb"); }).empty(),
                   "--ram-budget 0gb must remain rejected as non-positive unit budget");
  }
  {
    const test::ScopedEnv env_v("TELA_VRAM_BUDGET", "10gb");
    const test::ScopedEnv env_r("TELA_RAM_BUDGET", "32gb");
    const std::array<std::string_view, 0> empty{};
    const engine::Options opts_env = engine::parse_with_auto_preset(empty, {}, false);
    check::require(!opts_env.has_explicit_vram_budget && !opts_env.has_explicit_ram_budget &&
                       opts_env.vram_budget_mode == parse::BudgetMode::capped && opts_env.allow_resident_weights(),
                   "env defaults leave explicit flags false and allow resident weights");
    check::require(m2::resolve_optional_budget(opts_env.vram_budget_bytes) == (std::size_t(10) << 30),
                   "TELA_VRAM_BUDGET must be honored by magi2");
    check::require(m2::resolve_optional_budget(opts_env.ram_budget_bytes) == (std::size_t(32) << 30),
                   "TELA_RAM_BUDGET must be honored by magi2");

    const std::array<std::string_view, 2> override_args = {"vram-budget=auto", "ram-budget=auto"};
    const engine::Options opts_ov = engine::parse_with_auto_preset(override_args, {}, false);
    check::require(opts_ov.allow_resident_weights() && opts_ov.vram_budget_mode == parse::BudgetMode::auto_ &&
                       !m2::resolve_optional_budget(opts_ov.vram_budget_bytes).has_value(),
                   "CLI --vram-budget auto must override TELA_VRAM_BUDGET to auto (allow_resident_weights=true)");
    check::require(!m2::resolve_optional_budget(opts_ov.ram_budget_bytes).has_value(),
                   "CLI --ram-budget auto must override TELA_RAM_BUDGET to auto (nullopt)");

    const std::array<std::string_view, 1> zero_ov = {"vram-budget=0"};
    const engine::Options opts_zov = engine::parse_with_auto_preset(zero_ov, {}, false);
    check::require(!opts_zov.allow_resident_weights() && opts_zov.vram_budget_mode == parse::BudgetMode::zero &&
                       opts_zov.vram_budget_bytes == 0u,
                   "CLI --vram-budget 0 must override TELA_VRAM_BUDGET to stream-only");
  }
  {
    const test::ScopedEnv env_zero("TELA_VRAM_BUDGET", "0");
    const std::array<std::string_view, 0> empty{};
    const engine::Options opts_ez = engine::parse_with_auto_preset(empty, {}, false);
    check::require(!opts_ez.has_explicit_vram_budget && opts_ez.vram_budget_bytes == 0u &&
                       opts_ez.vram_budget_mode == parse::BudgetMode::zero && !opts_ez.allow_resident_weights(),
                   "TELA_VRAM_BUDGET=0 must select stream-only mode (BudgetMode::zero)");

    const std::array<std::string_view, 1> cli_auto = {"vram-budget=auto"};
    const engine::Options opts_ca = engine::parse_with_auto_preset(cli_auto, {}, false);
    check::require(opts_ca.has_explicit_vram_budget && opts_ca.vram_budget_mode == parse::BudgetMode::auto_ &&
                       opts_ca.allow_resident_weights(),
                   "CLI --vram-budget auto must override TELA_VRAM_BUDGET=0 back to auto");

    for (const char* env_tok : {"auto", "off", "none"}) {
      const test::ScopedEnv env_a("TELA_VRAM_BUDGET", env_tok);
      const engine::Options opts_ea = engine::parse_with_auto_preset(empty, {}, false);
      check::require(opts_ea.vram_budget_mode == parse::BudgetMode::auto_ && opts_ea.allow_resident_weights() &&
                         opts_ea.vram_budget_bytes == 0u,
                     "TELA_VRAM_BUDGET=auto/off/none must stay auto (allow_resident_weights=true)");
    }
  }
  {
    const test::ScopedEnv clr_v("TELA_VRAM_BUDGET", nullptr);
    const std::array<std::string_view, 1> s_zero = {"vram-budget=0"};
    const std::array<std::string_view, 1> s_auto = {"vram-budget=auto"};
    const std::array<std::string_view, 1> s_reset = {"reset=on"};
    engine::Options cur = engine::parse_with_auto_preset(s_zero, {}, false);
    check::require(cur.vram_budget_mode == parse::BudgetMode::zero && !cur.allow_resident_weights(),
                   "incremental step 1: vram-budget=0");
    cur = engine::parse_with_auto_preset(s_auto, cur, false);
    check::require(cur.vram_budget_mode == parse::BudgetMode::auto_ && cur.allow_resident_weights(),
                   "incremental step 2: vram-budget=auto");
    cur = engine::parse_with_auto_preset(s_zero, cur, false);
    check::require(cur.vram_budget_mode == parse::BudgetMode::zero && !cur.allow_resident_weights(),
                   "incremental step 3: vram-budget=0");
    cur = engine::parse_with_auto_preset(s_reset, cur, false);
    check::require(!cur.has_explicit_vram_budget && cur.vram_budget_mode == parse::BudgetMode::auto_ &&
                       cur.allow_resident_weights(),
                   "incremental step 4: reset=on clears vram_budget_mode to auto");
  }
  std::printf("PASS magi2_wave1_spec: VRAM/RAM budget auto + explicit + env defaults ok\n");
}

}  // namespace

int main() {
  return check::run("magi2_wave1_spec", [] {
    const check::ScratchDir tmp("magi2_wave1_spec");
    test_dtype_i16_u16_roundtrip(tmp.dir);
    test_checkpoint_probe_and_gguf_tokenizer(tmp.dir);
    test_options_dit_quant_ext_and_profile();
    test_comfy_quant_omitted_convrot(tmp.dir);
    test_magi2_vram_and_ram_budget_resolution();
  });
}
