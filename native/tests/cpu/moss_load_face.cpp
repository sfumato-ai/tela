// MOSS hybrid load-face gate on synthetic mini checkpoints.
// Hermetic (no GPU, no real weights): exercises KeyPrefix::language_model detection, heterogeneous
// layer census, attn_output_gate q-head halving, partial-rotary pair derivation, GDN dim derivation,
// and the bf16 slot gather layout ([q|gate] de-interleave into fused prefix + tail gate block).
//
// Comparison strategy (why not per-copy identity):
//   The production Placer coalesces adjacent H2D copies when source spans happen to be physically
//   adjacent in the mmap'd checkpoint AND their destination ranges are contiguous too. Whether any
//   given coalescing fires depends on buffer layout inside the loader process, so copy counts and
//   per-copy identity cannot serve as assertions. Instead we:
//     1. replay the documented slot-walk order independently (Cursor below mirrors the Placer
//        round_up-256 / append semantics) and build an EXPECTED SLOT IMAGE straight from the
//        deterministic source ramps;
//     2. validate every recorded Copy against that replay — dest range must sit wholly inside one
//        expected span, and its source pointer must equal the span's source at the right interior
//        offset;
//     3. materialize the copies into a raw buffer and memcmp against the expected image over all
//        data bytes (alignment-only gaps excluded via the coverage mask).
//   Any gather offset, walk-order or dimension error surfaces as a byte mismatch regardless of how
//   the loader packaged its H2D transfers.
#include "check.h"
#include "core/safetensors.h"
#include "models/qwen3vl/qwen3vl.h"
#include "synth_safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace tela;
using namespace tela::text_encoder;
namespace fs = std::filesystem;

fs::path g_tmp_dir;

fs::path make_dir(const std::string& tag) {
  const fs::path dir = g_tmp_dir / tag;
  fs::create_directories(dir);
  return dir;
}

void write_config_json(const fs::path& dir, const nlohmann::json& text_config) {
  nlohmann::json root = {{"model_type", "qwen3_5"}, {"text_config", text_config}};
  std::ofstream out(dir / "config.json", std::ios::binary);
  out << root.dump(2);
}

std::vector<float> ramp(std::size_t n, float base) {
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = base + static_cast<float>(i % 977) * 0.001f;
  return v;
}

struct MiniSpec {
  // shared dims (kept tiny but structurally faithful to MOSS Qwen3_5)
  int hidden = 256, vocab = 37, layers = 2, ffn = 8;
  int head_dim = 256, q_heads = 1, kv_heads = 1;
  int gdn_head = 64, gdn_v = 2, gdn_k = 1, conv_k = 4;
};

constexpr int conv_dim_of(const MiniSpec& s) { return 2 * s.gdn_k * s.gdn_head + s.gdn_v * s.gdn_head; }
constexpr int value_dim_of(const MiniSpec& s) { return s.gdn_v * s.gdn_head; }

// Builds language_model.* keys for a 2-layer mix: layer 0 = GDN, layer 1 = full attention.
test_synth::StBuilder build_moss_builder(const MiniSpec& s) {
  test_synth::StBuilder b;
  const std::string lm = "language_model.";
  b.add_bf16(lm + "embed_tokens.weight", {s.vocab, s.hidden}, ramp(s.vocab * s.hidden, 0.01f));
  b.add_bf16(lm + "norm.weight", {s.hidden}, ramp(s.hidden, 0.5f));
  const int conv_dim = conv_dim_of(s);
  const int value_dim = value_dim_of(s);
  {
    const std::string g = lm + "layers.0.linear_attn.";
    b.add_bf16(g + "in_proj_qkv.weight", {conv_dim, s.hidden}, ramp(conv_dim * s.hidden, 0.1f));
    b.add_bf16(g + "in_proj_z.weight", {value_dim, s.hidden}, ramp(value_dim * s.hidden, 0.2f));
    b.add_bf16(g + "out_proj.weight", {s.hidden, value_dim}, ramp(s.hidden * value_dim, 0.3f));
    b.add_bf16(g + "in_proj_a.weight", {s.gdn_v, s.hidden}, ramp(s.gdn_v * s.hidden, 0.4f));
    b.add_bf16(g + "in_proj_b.weight", {s.gdn_v, s.hidden}, ramp(s.gdn_v * s.hidden, 0.5f));
    b.add_bf16(g + "conv1d.weight", {conv_dim, 1, s.conv_k}, ramp(conv_dim * s.conv_k, 0.6f));
    b.add_bf16(g + "A_log", {s.gdn_v}, ramp(s.gdn_v, 0.7f));
    b.add_bf16(g + "dt_bias", {s.gdn_v}, ramp(s.gdn_v, 0.8f));
    b.add_bf16(g + "norm.weight", {s.gdn_head}, ramp(s.gdn_head, 0.9f));
  }
  {
    const std::string a = lm + "layers.1.self_attn.";
    // gate-interleaved q_proj: rows [2*heads, head_dim]; the loader must gather only even row-halves.
    b.add_bf16(a + "q_proj.weight",
               {2 * s.q_heads * s.head_dim, s.hidden},
               ramp(2ull * s.q_heads * s.head_dim * s.hidden, 1.1f));
    b.add_bf16(a + "k_proj.weight", {s.kv_heads * s.head_dim, s.hidden}, ramp(s.kv_heads * s.head_dim * s.hidden, 1.2f));
    b.add_bf16(a + "v_proj.weight", {s.kv_heads * s.head_dim, s.hidden}, ramp(s.kv_heads * s.head_dim * s.hidden, 1.3f));
    b.add_bf16(a + "o_proj.weight", {s.hidden, s.q_heads * s.head_dim}, ramp(s.hidden * s.q_heads * s.head_dim, 1.4f));
    b.add_bf16(a + "q_norm.weight", {s.head_dim}, ramp(s.head_dim, 1.5f));
    b.add_bf16(a + "k_norm.weight", {s.head_dim}, ramp(s.head_dim, 1.6f));
  }
  for (int l = 0; l < s.layers; ++l) {
    const std::string p = lm + "layers." + std::to_string(l) + ".";
    b.add_bf16(p + "input_layernorm.weight", {s.hidden}, ramp(s.hidden, 2.0f + float(l)));
    b.add_bf16(p + "post_attention_layernorm.weight", {s.hidden}, ramp(s.hidden, 3.0f + float(l)));
    b.add_bf16(p + "mlp.gate_proj.weight", {s.ffn, s.hidden}, ramp(s.ffn * s.hidden, 4.0f));
    b.add_bf16(p + "mlp.up_proj.weight", {s.ffn, s.hidden}, ramp(s.ffn * s.hidden, 5.0f));
    b.add_bf16(p + "mlp.down_proj.weight", {s.hidden, s.ffn}, ramp(s.hidden * s.ffn, 6.0f));
  }
  return b;
}

// ---- independent slot-layout oracle ----------------------------------------------------------------
// Mirrors Placer cursor semantics per the documented walk orders in weights.cpp:
//   aligned(): at = round_up(cursor, 256); cursor = at + bytes          (Placer operator() / queue_span)
//   append():  at = cursor;                cursor = at + bytes          (Placer append / reserve_cont)
struct SlotOracle {
  static constexpr std::size_t k_align = 256;
  struct Span {
    const std::byte* src = nullptr;  // source span start inside its tensor buffer
    std::size_t dst = 0, bytes = 0;
  };
  std::vector<Span> spans;
  std::size_t cursor = 0;
  std::vector<std::byte> image;  // expected destination bytes; poison outside covered spans

  void place(bool align, std::size_t bytes, const std::byte* src) {
    if (align && cursor % k_align != 0) cursor += k_align - (cursor % k_align);
    if (image.size() < cursor + bytes) image.resize(cursor + bytes, std::byte{0xa5});
    std::memcpy(image.data() + cursor, src, bytes);
    spans.push_back({src, cursor, bytes});
    cursor += bytes;
  }
  std::size_t end() const { return cursor; }
};

const std::byte* src_of(const Safetensors& st, const std::string& name) {
  return static_cast<const std::byte*>(st.at(name).data);
}

// Replay walk_moss_layer_{gdn,full} slot order (weights.cpp single-source-of-truth comments):
//   GDN : [in_proj_qkv][in_proj_z][out] | in_a in_b conv1d A_log dt_bias norm ln1 ln2 | gate up | down
//   full: [gathered q halves][k][v] | o | gate up | down | ln1 ln2 q_norm k_norm | [gathered gate halves]
SlotOracle replay_layer(const Safetensors& st, const MiniSpec& s, bool full) {
  const std::string lm = "language_model.";
  constexpr std::size_t eb = sizeof(__nv_bfloat16);
  SlotOracle c;
  auto A = [&](const char* t) { c.place(true, st.at(t).bytes, src_of(st, t)); };
  auto P = [&](const char* t) { c.place(false, st.at(t).bytes, src_of(st, t)); };
  if (!full) {
    const std::string g = lm + "layers.0.linear_attn.", p = lm + "layers.0.";
    A((g + "in_proj_qkv.weight").c_str());
    A((g + "in_proj_z.weight").c_str());
    A((g + "out_proj.weight").c_str());
    P((g + "in_proj_a.weight").c_str());
    P((g + "in_proj_b.weight").c_str());
    P((g + "conv1d.weight").c_str());
    P((g + "A_log").c_str());
    P((g + "dt_bias").c_str());
    P((g + "norm.weight").c_str());
    A((p + "input_layernorm.weight").c_str());               // bf16s -> aligned
    A((p + "post_attention_layernorm.weight").c_str());      // bf16s -> aligned
    A((p + "mlp.gate_proj.weight").c_str());
    P((p + "mlp.up_proj.weight").c_str());
    A((p + "mlp.down_proj.weight").c_str());
    return c;
  }
  const std::string a = lm + "layers.1.self_attn.", m = lm + "layers.1.mlp.", p = lm + "layers.1.";
  const std::string q = a + "q_proj.weight";
  const std::size_t hb = std::size_t(s.head_dim) * s.hidden * eb;  // per-head bytes within one half
  for (int h = 0; h < s.q_heads; ++h)  // phase 1: gathered q halves (even interleaved row block)
    c.place(true, hb, src_of(st, q) + std::size_t(2 * h) * hb);
  P((a + "k_proj.weight").c_str());  // [q|k|v] contiguous prefix
  P((a + "v_proj.weight").c_str());
  A((a + "o_proj.weight").c_str());
  A((m + "gate_proj.weight").c_str());
  P((m + "up_proj.weight").c_str());
  A((m + "down_proj.weight").c_str());
  A((p + "input_layernorm.weight").c_str());               // bf16s -> aligned
  A((p + "post_attention_layernorm.weight").c_str());      // bf16s -> aligned
  A((a + "q_norm.weight").c_str());                        // bf16s -> aligned
  A((a + "k_norm.weight").c_str());                        // bf16s -> aligned
  for (int h = 0; h < s.q_heads; ++h)  // tail: gathered gate halves (odd interleaved row block)
    c.place(true, hb, src_of(st, q) + std::size_t(2 * h + 1) * hb);
  return c;
}

// Validate recorded copies against the oracle replay + byte-diff the materialized slot image.
void check_slot_image(const Host& host, const Safetensors& st, const MiniSpec& s, int layer) {
  const bool full = (layer == 1);  // mini layout: layer 0 = GDN, layer 1 = full attention
  const SlotOracle oracle = replay_layer(st, s, full);
  const std::string tag = "layer " + std::to_string(layer);
  const auto& copies = host.pieces.copies[std::size_t(layer)];
  check::require(!copies.empty(), tag + ": no H2D copies recorded");

  // Coverage mask over expected data bytes (alignment gaps excluded from the diff).
  std::vector<bool> covered(oracle.image.size(), false);
  for (const auto& sp : oracle.spans)
    for (std::size_t i = 0; i < sp.bytes; ++i) covered[sp.dst + i] = true;

  std::size_t max_end = 0;
  for (const auto& cp : copies) max_end = std::max(max_end, cp.offset + cp.bytes);
  check::require(max_end <= oracle.image.size(),
                 tag + ": copied region overruns expected slot end (" + std::to_string(max_end) + " > " +
                     std::to_string(oracle.image.size()) + ")");

  if (std::getenv("TELA_MOSS_LOADFACE_DUMP") != nullptr) {
    std::printf("--- %s oracle spans ---\n", tag.c_str());
    for (const auto& sp : oracle.spans)
      std::printf("  dst=%zu bytes=%zu src=%p\n", sp.dst, sp.bytes, static_cast<const void*>(sp.src));
    std::printf("--- %s copies (%zu) ---\n", tag.c_str(), copies.size());
    for (const auto& cp : copies)
      std::printf("  off=%zu bytes=%zu host=%p\n", cp.offset, cp.bytes, static_cast<const void*>(cp.host));
  }
  // Placer merging extends WHOLE spans, so every Copy tiles a run of complete consecutive oracle
  // spans (dest-adjacent and source-adjacent by construction). Replay that tiling per copy.
  std::vector<std::byte> actual(oracle.image.size(), std::byte{0x5a});
  for (const auto& cp : copies) {
    check::require(cp.host != nullptr && cp.bytes > 0, tag + ": degenerate copy record");
    std::size_t pos = cp.offset;
    const std::byte* src_cursor = cp.host;
    while (pos < cp.offset + cp.bytes) {
      const std::size_t remaining = cp.offset + cp.bytes - pos;
      auto hit = oracle.spans.end();
      for (auto it = oracle.spans.begin(); it != oracle.spans.end(); ++it)
        if (it->dst == pos) {
          hit = it;
          break;
        }
      check::require(hit != oracle.spans.end() && hit->bytes <= remaining,
                     tag + ": copy dest not tiled by expected spans at offset " + std::to_string(pos));
      const std::ptrdiff_t interior = src_cursor - hit->src;
      check::require(interior >= 0 && static_cast<std::size_t>(interior) + hit->bytes <= hit->bytes,
                     tag + ": copy source escapes tensor interior at dest offset " + std::to_string(pos));
      std::memcpy(actual.data() + pos, src_cursor, hit->bytes);
      src_cursor += static_cast<std::size_t>(hit->bytes);
      pos += hit->bytes;
    }
    check::require(src_cursor - cp.host == static_cast<std::ptrdiff_t>(cp.bytes),
                  tag + ": copy consumed fewer bytes than recorded");
  }

  // Byte-exact diff over data bytes only.
  for (std::size_t i = 0; i < oracle.image.size(); ++i) {
    if (!covered[i]) continue;
    if (actual[i] != oracle.image[i]) {
      std::fprintf(stderr, "FAIL: %s slot-image mismatch at byte %zu: want %02x got %02x\n", tag.c_str(), i,
                   static_cast<unsigned char>(oracle.image[i]), static_cast<unsigned char>(actual[i]));
      check::require(false, tag + ": slot image byte mismatch at " + std::to_string(i));
    }
  }
}

test_synth::StBuilder build_legacy_builder() {
  test_synth::StBuilder b;
  b.add_bf16("model.embed_tokens.weight", {41, 256}, ramp(41 * 256, 0.02f));
  const std::string p = "model.layers.0.";
  b.add_bf16(p + "self_attn.q_proj.weight", {256, 256}, ramp(256 * 256, 0.1f));
  b.add_bf16(p + "self_attn.k_proj.weight", {128, 256}, ramp(128 * 256, 0.2f));
  b.add_bf16(p + "self_attn.v_proj.weight", {128, 256}, ramp(128 * 256, 0.3f));
  b.add_bf16(p + "self_attn.o_proj.weight", {256, 256}, ramp(256 * 256, 0.4f));
  b.add_bf16(p + "self_attn.q_norm.weight", {128}, ramp(128, 0.5f));
  b.add_bf16(p + "self_attn.k_norm.weight", {128}, ramp(128, 0.6f));
  b.add_bf16(p + "input_layernorm.weight", {256}, ramp(256, 0.7f));
  b.add_bf16(p + "post_attention_layernorm.weight", {256}, ramp(256, 0.8f));
  b.add_bf16(p + "mlp.gate_proj.weight", {8, 256}, ramp(8 * 256, 0.9f));
  b.add_bf16(p + "mlp.up_proj.weight", {8, 256}, ramp(8 * 256, 1.0f));
  b.add_bf16(p + "mlp.down_proj.weight", {256, 8}, ramp(256 * 8, 1.1f));
  return b;
}

}  // namespace

int main() {
  g_tmp_dir = check::scratch("moss_load_face");
  try {
    const MiniSpec s;

    // ---- MOSS synthetic checkpoint ----
    auto moss_dir = make_dir("moss");
    auto builder = build_moss_builder(s);
    const fs::path ckpt = moss_dir / "model.safetensors";
    builder.write(ckpt);
    // partial rotary factor 0.5 -> rot dim 128 -> 64 rope pairs; mrope_section must sum to 64.
    nlohmann::json tc = {{"hidden_size", s.hidden},
                         {"num_attention_heads", s.q_heads},
                         {"num_key_value_heads", s.kv_heads},
                         {"intermediate_size", s.ffn},
                         {"rms_norm_eps", 1e-6},
                         {"attn_output_gate", true},
                         {"partial_rotary_factor", 0.5},
                         {"rope_parameters", {{"rope_theta", 1234.0}, {"mrope_section", {22, 21, 21}}}}};
    write_config_json(moss_dir, tc);

    {
      Safetensors st(ckpt);
      check::require(is_qwen3vl_checkpoint(st), "MOSS mini must pass the qwen3vl detector");
      check::require(is_bf16_checkpoint(st), "MOSS mini bf16 probe must hit in_proj/q_proj dtype");

      const Config cfg = Config::load(st);
      check::require(cfg.key_prefix == KeyPrefix::language_model, "bare language_model. root not detected");
      check::require(cfg.moss_hybrid, "moss_hybrid not flagged");
      check::require(cfg.layers == 2, "layer count " + std::to_string(cfg.layers));
      check::require(moss_layer_is_full(cfg, 0) == false && moss_layer_is_full(cfg, 1) == true,
                     "full_attn_mask inverted for GDN/full mix");
      check::require(cfg.attn_output_gate, "attn_output_gate flag missing");
      check::require(cfg.head_dim == 256 && cfg.q_heads == 1 && cfg.kv_heads == 1,
                     "q-head halving or head_dim wrong: hd=" + std::to_string(cfg.head_dim) + " qh=" +
                         std::to_string(cfg.q_heads) + " kvh=" + std::to_string(cfg.kv_heads));
      check::require(cfg.rope_pairs == 64 && cfg.rope_pair_count() == 64,
                     "partial rotary pair derivation wrong: pairs=" + std::to_string(cfg.rope_pairs));
      check::require(cfg.gdn_k_heads == 1 && cfg.gdn_v_heads == 2 && cfg.gdn_head_dim == 64 && cfg.gdn_conv_k == 4,
                     "GDN dims mis-derived");
      check::require(cfg.norms_zero_centered, "zero-centered norm flag missing");
      check::require(std::fabs(cfg.rope_theta - 1234.0f) < 1e-3, "rope_theta json override missed");
      check::require(!cfg.has_vision(), "vision tower should stay absent on the text-only mini");

      Host host = load_bf16(st, cfg, /*load_vision=*/false, /*allow_pin=*/false);
      if (host.is_pinned()) throw check::Skip{"host tier chose pinned allocation; copy metadata absent"};
      check::require(host.pieces.copies.size() == 2, "expected one piece per layer");
      check_slot_image(host, st, s, 0);
      check_slot_image(host, st, s, 1);
      check::require(host.final_norm.size() == std::size_t(cfg.hidden), "final norm not loaded");

      // View accessor geometry against a live slot image base (offset oracle consistency).
      const Layer lg = layer_moss_at(nullptr, cfg, false);
      check::require(lg.gdn.in_qkv.rows == conv_dim_of(s) && lg.gdn.out.cols == value_dim_of(s),
                     "gdn view geometry drifted");
      const Layer lf = layer_moss_at(nullptr, cfg, true);
      check::require(lf.qkv.rows == cfg.q_dim() + 2 * cfg.kv_dim() && lf.attn_gate.rows == cfg.q_dim(),
                     "full-attn view geometry drifted");
    }

    // ---- legacy Qwen-style sentinel (zero-regression guard at config level) ----
    auto legacy_dir = make_dir("legacy");
    auto lb = build_legacy_builder();
    const fs::path lckpt = legacy_dir / "model.safetensors";
    lb.write(lckpt);
    {
      Safetensors st(lckpt);
      check::require(is_qwen3vl_checkpoint(st), "legacy sentinel rejected by detector");
      const Config cfg = Config::load(st);
      check::require(cfg.key_prefix == KeyPrefix::model && !cfg.moss_hybrid && !cfg.attn_output_gate,
                     "legacy config contaminated by MOSS logic");
      check::require(cfg.head_dim == k_head_dim && cfg.q_heads == 2 && cfg.kv_heads == 1,
                     "legacy heads/head_dim regression");
      check::require(cfg.rope_pair_count() == 64, "legacy rope pair default changed");
    }

    std::puts("PASS moss_load_face");
    std::error_code ec;
    fs::remove_all(g_tmp_dir, ec);
    return 0;
  } catch (const check::Skip& skip) {
    std::printf("moss_load_face skipped: %s\n", skip.reason.c_str());
    std::error_code ec;
    fs::remove_all(g_tmp_dir, ec);
    return 77;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL moss_load_face: %s\n", e.what());
    std::error_code ec;
    fs::remove_all(g_tmp_dir, ec);
    return 1;
  }
}