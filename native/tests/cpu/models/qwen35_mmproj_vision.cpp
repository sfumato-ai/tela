#include "common/test_support.h"
#include "core/bf16.h"
#include "models/common/checkpoint.h"
#include "models/qwen35/qwen35.h"
#include "models/qwen35/weights.h"
#include "seppia_shim/repack.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace sw = seppia::weights;
using check::require;

constexpr std::uint32_t k_kv_u32 = 4;
constexpr std::uint32_t k_kv_f32 = 6;
constexpr std::uint32_t k_kv_bool = 7;
constexpr std::uint32_t k_kv_str = 8;
constexpr std::uint32_t k_kv_arr = 9;

constexpr std::uint32_t k_ggml_f32 = 0;
constexpr std::uint32_t k_ggml_f16 = 1;
constexpr std::uint32_t k_ggml_q8_0 = 8;
constexpr std::uint32_t k_ggml_bf16 = 30;

void append_le32(std::vector<std::uint8_t>& out, std::uint32_t v) {
  for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}

void append_le64(std::vector<std::uint8_t>& out, std::uint64_t v) {
  for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu));
}

void append_str(std::vector<std::uint8_t>& out, std::string_view s) {
  append_le64(out, static_cast<std::uint64_t>(s.size()));
  out.insert(out.end(), s.begin(), s.end());
}

struct GgufBuilder {
  struct Kv {
    std::string key;
    std::vector<std::uint8_t> encoded;
  };
  struct Tensor {
    std::string name;
    std::vector<std::uint64_t> ne;
    std::uint32_t ggml_type = k_ggml_f32;
    std::vector<std::uint8_t> data;
  };

  std::vector<Kv> kvs;
  std::vector<Tensor> tensors;

  void add_str(std::string key, std::string_view val) {
    std::vector<std::uint8_t> e;
    append_le32(e, k_kv_str);
    append_str(e, val);
    kvs.push_back({std::move(key), std::move(e)});
  }

  void add_u32(std::string key, std::uint32_t val) {
    std::vector<std::uint8_t> e;
    append_le32(e, k_kv_u32);
    append_le32(e, val);
    kvs.push_back({std::move(key), std::move(e)});
  }

  void add_f32(std::string key, float val) {
    std::vector<std::uint8_t> e;
    append_le32(e, k_kv_f32);
    std::uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    append_le32(e, bits);
    kvs.push_back({std::move(key), std::move(e)});
  }

  void add_bool(std::string key, bool val) {
    std::vector<std::uint8_t> e;
    append_le32(e, k_kv_bool);
    e.push_back(val ? 1u : 0u);
    kvs.push_back({std::move(key), std::move(e)});
  }

  void add_bool_array(std::string key, const std::vector<bool>& vals) {
    std::vector<std::uint8_t> e;
    append_le32(e, k_kv_arr);
    append_le32(e, k_kv_bool);
    append_le64(e, static_cast<std::uint64_t>(vals.size()));
    for (bool v : vals) e.push_back(v ? 1u : 0u);
    kvs.push_back({std::move(key), std::move(e)});
  }

  void add_f32_tensor(std::string name, std::vector<std::uint64_t> ne, const std::vector<float>& vals) {
    std::vector<std::uint8_t> raw(vals.size() * sizeof(float));
    std::memcpy(raw.data(), vals.data(), raw.size());
    tensors.push_back({std::move(name), std::move(ne), k_ggml_f32, std::move(raw)});
  }

  void add_bf16_tensor(std::string name, std::vector<std::uint64_t> ne, const std::vector<std::uint16_t>& vals) {
    std::vector<std::uint8_t> raw(vals.size() * sizeof(std::uint16_t));
    std::memcpy(raw.data(), vals.data(), raw.size());
    tensors.push_back({std::move(name), std::move(ne), k_ggml_bf16, std::move(raw)});
  }

  void add_f16_tensor(std::string name, std::vector<std::uint64_t> ne, const std::vector<std::uint16_t>& vals) {
    std::vector<std::uint8_t> raw(vals.size() * sizeof(std::uint16_t));
    std::memcpy(raw.data(), vals.data(), raw.size());
    tensors.push_back({std::move(name), std::move(ne), k_ggml_f16, std::move(raw)});
  }

  void add_raw_tensor(std::string name, std::vector<std::uint64_t> ne, std::uint32_t ggml_type,
                      std::vector<std::uint8_t> raw) {
    tensors.push_back({std::move(name), std::move(ne), ggml_type, std::move(raw)});
  }

  void write(const fs::path& path) const {
    std::vector<std::uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_le32(buf, 3u);
    append_le64(buf, static_cast<std::uint64_t>(tensors.size()));
    append_le64(buf, static_cast<std::uint64_t>(kvs.size()));
    for (const Kv& kv : kvs) {
      append_str(buf, kv.key);
      buf.insert(buf.end(), kv.encoded.begin(), kv.encoded.end());
    }
    std::uint64_t rel = 0;
    for (const Tensor& t : tensors) {
      append_str(buf, t.name);
      append_le32(buf, static_cast<std::uint32_t>(t.ne.size()));
      for (std::uint64_t d : t.ne) append_le64(buf, d);
      append_le32(buf, t.ggml_type);
      append_le64(buf, rel);
      const std::uint64_t sz = static_cast<std::uint64_t>(t.data.size());
      rel = ((rel + sz + 31u) / 32u) * 32u;
    }
    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    const std::size_t data_base = buf.size();
    for (const Tensor& t : tensors) {
      buf.insert(buf.end(), t.data.begin(), t.data.end());
      while (((buf.size() - data_base) % 32u) != 0u) buf.push_back(0u);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    require(ofs.good(), "open output GGUF for write");
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    require(ofs.good(), "write output GGUF");
  }
};

struct VisionGeom {
  int hidden = 32;
  int heads = 4;
  int ffn = 64;
  int out_hidden = 64;
  int patch = 4;
  int pos_grid = 2;
  int depth = 1;
  bool with_t1 = true;
  bool hf_style = false;
  bool deepstack = false;
  bool q8_qkv = false;
};

void append_vision_tensors(GgufBuilder& b, const VisionGeom& g, const std::vector<float>* custom_w0 = nullptr,
                           const std::vector<float>* custom_w1 = nullptr,
                           const std::vector<std::uint8_t>* custom_q8 = nullptr) {
  b.add_bool("clip.has_vision_encoder", true);
  b.add_u32("clip.vision.projection_dim", static_cast<std::uint32_t>(g.out_hidden));
  b.add_u32("clip.vision.patch_size", static_cast<std::uint32_t>(g.patch));
  b.add_u32("clip.vision.embedding_length", static_cast<std::uint32_t>(g.hidden));
  b.add_u32("clip.vision.feed_forward_length", static_cast<std::uint32_t>(g.ffn));
  b.add_u32("clip.vision.block_count", static_cast<std::uint32_t>(g.depth));
  b.add_u32("clip.vision.attention.head_count", static_cast<std::uint32_t>(g.heads));
  b.add_u32("clip.vision.spatial_merge_size", 2u);
  b.add_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
  b.add_str("clip.projector_type", "qwen3vl_merger");
  if (g.deepstack) {
    b.add_bool_array("clip.vision.is_deepstack_layers", {true});
  } else {
    b.add_bool_array("clip.vision.is_deepstack_layers", std::vector<bool>(static_cast<std::size_t>(g.depth), false));
  }

  const std::size_t p2 = static_cast<std::size_t>(g.patch) * static_cast<std::size_t>(g.patch);
  const std::size_t half_elems = static_cast<std::size_t>(g.hidden) * 3u * p2;
  std::vector<float> w0 = custom_w0 ? *custom_w0 : std::vector<float>(half_elems, 0.25f);
  std::vector<float> w1 = custom_w1 ? *custom_w1 : std::vector<float>(half_elems, -0.5f);

  const std::string pe_w = g.hf_style ? "model.visual.patch_embed.proj.weight" : "v.patch_embd.weight";
  const std::string pe_b = g.hf_style ? "model.visual.patch_embed.proj.bias" : "v.patch_embd.bias";
  b.add_f32_tensor(pe_w, {static_cast<std::uint64_t>(g.patch), static_cast<std::uint64_t>(g.patch), 3u,
                          static_cast<std::uint64_t>(g.hidden)},
                   w0);
  if (g.with_t1) {
    b.add_f32_tensor(pe_w + ".1", {static_cast<std::uint64_t>(g.patch), static_cast<std::uint64_t>(g.patch), 3u,
                                   static_cast<std::uint64_t>(g.hidden)},
                     w1);
  }
  b.add_f32_tensor(pe_b, {static_cast<std::uint64_t>(g.hidden)},
                   std::vector<float>(static_cast<std::size_t>(g.hidden), 0.1f));

  const std::size_t npos = static_cast<std::size_t>(g.pos_grid) * static_cast<std::size_t>(g.pos_grid);
  b.add_f32_tensor(g.hf_style ? "model.visual.pos_embed.weight" : "v.position_embd.weight",
                   {static_cast<std::uint64_t>(g.hidden), static_cast<std::uint64_t>(npos)},
                   std::vector<float>(npos * static_cast<std::size_t>(g.hidden), 0.05f));

  auto bf16_mat = [](int rows, int cols, float v) {
    return std::vector<std::uint16_t>(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols),
                                      tela::bf16::from_f32(v));
  };
  auto f16_mat = [](int rows, int cols, std::uint16_t bits) {
    return std::vector<std::uint16_t>(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), bits);
  };

  for (int i = 0; i < g.depth; ++i) {
    const std::string p =
        g.hf_style ? ("model.visual.blocks." + std::to_string(i) + ".") : ("v.blk." + std::to_string(i) + ".");
    b.add_f32_tensor(p + (g.hf_style ? "norm1.weight" : "ln1.weight"), {static_cast<std::uint64_t>(g.hidden)},
                     std::vector<float>(static_cast<std::size_t>(g.hidden), 1.0f));
    b.add_f32_tensor(p + (g.hf_style ? "norm1.bias" : "ln1.bias"), {static_cast<std::uint64_t>(g.hidden)},
                     std::vector<float>(static_cast<std::size_t>(g.hidden), 0.0f));
    b.add_f32_tensor(p + (g.hf_style ? "norm2.weight" : "ln2.weight"), {static_cast<std::uint64_t>(g.hidden)},
                     std::vector<float>(static_cast<std::size_t>(g.hidden), 1.0f));
    b.add_f32_tensor(p + (g.hf_style ? "norm2.bias" : "ln2.bias"), {static_cast<std::uint64_t>(g.hidden)},
                     std::vector<float>(static_cast<std::size_t>(g.hidden), 0.0f));

    const std::string qkv_w = p + (g.hf_style ? "attn.qkv.weight" : "attn_qkv.weight");
    const std::string qkv_b = p + (g.hf_style ? "attn.qkv.bias" : "attn_qkv.bias");
    if (g.q8_qkv) {
      const std::size_t blocks = (static_cast<std::size_t>(3 * g.hidden) * static_cast<std::size_t>(g.hidden)) / 32u;
      std::vector<std::uint8_t> raw = custom_q8 ? *custom_q8 : std::vector<std::uint8_t>(blocks * 34u, 0x2Au);
      b.add_raw_tensor(qkv_w, {static_cast<std::uint64_t>(g.hidden), static_cast<std::uint64_t>(3 * g.hidden)},
                       k_ggml_q8_0, std::move(raw));
    } else {
      b.add_bf16_tensor(qkv_w, {static_cast<std::uint64_t>(g.hidden), static_cast<std::uint64_t>(3 * g.hidden)},
                        bf16_mat(3 * g.hidden, g.hidden, 0.02f));
    }
    b.add_f32_tensor(qkv_b, {static_cast<std::uint64_t>(3 * g.hidden)},
                     std::vector<float>(static_cast<std::size_t>(3 * g.hidden), 0.0f));

    b.add_f16_tensor(p + (g.hf_style ? "attn.proj.weight" : "attn_out.weight"),
                     {static_cast<std::uint64_t>(g.hidden), static_cast<std::uint64_t>(g.hidden)},
                     f16_mat(g.hidden, g.hidden, 0x3C00u));
    b.add_f32_tensor(p + (g.hf_style ? "attn.proj.bias" : "attn_out.bias"), {static_cast<std::uint64_t>(g.hidden)},
                     std::vector<float>(static_cast<std::size_t>(g.hidden), 0.0f));

    b.add_f32_tensor(p + (g.hf_style ? "mlp.linear_fc1.weight" : "ffn_up.weight"),
                     {static_cast<std::uint64_t>(g.hidden), static_cast<std::uint64_t>(g.ffn)},
                     std::vector<float>(static_cast<std::size_t>(g.ffn) * static_cast<std::size_t>(g.hidden), 0.01f));
    b.add_f32_tensor(p + (g.hf_style ? "mlp.linear_fc1.bias" : "ffn_up.bias"), {static_cast<std::uint64_t>(g.ffn)},
                     std::vector<float>(static_cast<std::size_t>(g.ffn), 0.0f));

    b.add_bf16_tensor(p + (g.hf_style ? "mlp.linear_fc2.weight" : "ffn_down.weight"),
                      {static_cast<std::uint64_t>(g.ffn), static_cast<std::uint64_t>(g.hidden)},
                      bf16_mat(g.hidden, g.ffn, 0.01f));
    b.add_f32_tensor(p + (g.hf_style ? "mlp.linear_fc2.bias" : "ffn_down.bias"),
                     {static_cast<std::uint64_t>(g.hidden)},
                     std::vector<float>(static_cast<std::size_t>(g.hidden), 0.0f));
  }

  const int merged = g.hidden * 4;
  b.add_f32_tensor(g.hf_style ? "model.visual.merger.norm.weight" : "v.post_ln.weight",
                   {static_cast<std::uint64_t>(g.hidden)},
                   std::vector<float>(static_cast<std::size_t>(g.hidden), 1.0f));
  b.add_f32_tensor(g.hf_style ? "model.visual.merger.norm.bias" : "v.post_ln.bias",
                   {static_cast<std::uint64_t>(g.hidden)},
                   std::vector<float>(static_cast<std::size_t>(g.hidden), 0.0f));
  b.add_bf16_tensor(g.hf_style ? "model.visual.merger.linear_fc1.weight" : "mm.0.weight",
                    {static_cast<std::uint64_t>(merged), static_cast<std::uint64_t>(merged)},
                    bf16_mat(merged, merged, 0.01f));
  b.add_f32_tensor(g.hf_style ? "model.visual.merger.linear_fc1.bias" : "mm.0.bias",
                   {static_cast<std::uint64_t>(merged)}, std::vector<float>(static_cast<std::size_t>(merged), 0.0f));
  b.add_bf16_tensor(g.hf_style ? "model.visual.merger.linear_fc2.weight" : "mm.2.weight",
                    {static_cast<std::uint64_t>(merged), static_cast<std::uint64_t>(g.out_hidden)},
                    bf16_mat(g.out_hidden, merged, 0.01f));
  b.add_f32_tensor(g.hf_style ? "model.visual.merger.linear_fc2.bias" : "mm.2.bias",
                   {static_cast<std::uint64_t>(g.out_hidden)},
                   std::vector<float>(static_cast<std::size_t>(g.out_hidden), 0.0f));
}

fs::path write_mmproj(const fs::path& path, const VisionGeom& g, const std::vector<float>* w0 = nullptr,
                      const std::vector<float>* w1 = nullptr, const std::vector<std::uint8_t>* q8 = nullptr) {
  GgufBuilder b;
  b.add_str("general.architecture", "clip");
  b.add_str("general.type", "mmproj");
  append_vision_tensors(b, g, w0, w1, q8);
  b.write(path);
  return path;
}

fs::path write_qwen35_text_gguf(const fs::path& path, int hidden, const VisionGeom* embedded_vision = nullptr) {
  constexpr int k_vocab = 16;
  constexpr int k_inter = 64;
  constexpr int k_q_heads = 2;
  constexpr int k_kv_heads = 1;
  constexpr int k_head_dim = 64;
  constexpr int k_rotary = 64;

  GgufBuilder b;
  b.add_str("general.architecture", "qwen35");
  b.add_u32("qwen35.block_count", 1u);
  b.add_u32("qwen35.embedding_length", static_cast<std::uint32_t>(hidden));
  b.add_u32("qwen35.feed_forward_length", static_cast<std::uint32_t>(k_inter));
  b.add_u32("qwen35.attention.head_count", static_cast<std::uint32_t>(k_q_heads));
  b.add_u32("qwen35.attention.head_count_kv", static_cast<std::uint32_t>(k_kv_heads));
  b.add_u32("qwen35.attention.key_length", static_cast<std::uint32_t>(k_head_dim));
  b.add_u32("qwen35.rope.dimension_count", static_cast<std::uint32_t>(k_rotary));
  b.add_f32("qwen35.rope.freq_base", 10000000.0f);
  b.add_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);

  auto bf16_z = [](int rows, int cols) {
    return std::vector<std::uint16_t>(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols),
                                      tela::bf16::from_f32(0.01f));
  };
  b.add_bf16_tensor("token_embd.weight", {static_cast<std::uint64_t>(hidden), static_cast<std::uint64_t>(k_vocab)},
                    bf16_z(k_vocab, hidden));
  b.add_f32_tensor("output_norm.weight", {static_cast<std::uint64_t>(hidden)},
                   std::vector<float>(static_cast<std::size_t>(hidden), 1.0f));

  const std::string p = "blk.0.";
  b.add_f32_tensor(p + "attn_norm.weight", {static_cast<std::uint64_t>(hidden)},
                   std::vector<float>(static_cast<std::size_t>(hidden), 1.0f));
  b.add_f32_tensor(p + "post_attention_norm.weight", {static_cast<std::uint64_t>(hidden)},
                   std::vector<float>(static_cast<std::size_t>(hidden), 1.0f));
  const int q_dim = k_q_heads * k_head_dim;
  const int kv_dim = k_kv_heads * k_head_dim;
  b.add_bf16_tensor(p + "attn_q.weight", {static_cast<std::uint64_t>(hidden), static_cast<std::uint64_t>(2 * q_dim)},
                    bf16_z(2 * q_dim, hidden));
  b.add_bf16_tensor(p + "attn_k.weight", {static_cast<std::uint64_t>(hidden), static_cast<std::uint64_t>(kv_dim)},
                    bf16_z(kv_dim, hidden));
  b.add_bf16_tensor(p + "attn_v.weight", {static_cast<std::uint64_t>(hidden), static_cast<std::uint64_t>(kv_dim)},
                    bf16_z(kv_dim, hidden));
  b.add_bf16_tensor(p + "attn_output.weight", {static_cast<std::uint64_t>(q_dim), static_cast<std::uint64_t>(hidden)},
                    bf16_z(hidden, q_dim));
  b.add_f32_tensor(p + "attn_q_norm.weight", {static_cast<std::uint64_t>(k_head_dim)},
                   std::vector<float>(static_cast<std::size_t>(k_head_dim), 1.0f));
  b.add_f32_tensor(p + "attn_k_norm.weight", {static_cast<std::uint64_t>(k_head_dim)},
                   std::vector<float>(static_cast<std::size_t>(k_head_dim), 1.0f));
  b.add_bf16_tensor(p + "ffn_gate.weight", {static_cast<std::uint64_t>(hidden), static_cast<std::uint64_t>(k_inter)},
                    bf16_z(k_inter, hidden));
  b.add_bf16_tensor(p + "ffn_up.weight", {static_cast<std::uint64_t>(hidden), static_cast<std::uint64_t>(k_inter)},
                    bf16_z(k_inter, hidden));
  b.add_bf16_tensor(p + "ffn_down.weight", {static_cast<std::uint64_t>(k_inter), static_cast<std::uint64_t>(hidden)},
                    bf16_z(hidden, k_inter));

  if (embedded_vision != nullptr) append_vision_tensors(b, *embedded_vision);
  b.write(path);
  return path;
}

std::vector<std::byte> apply_staged_copies(const tela::qwen35::detail::StagedCopies& copies, std::size_t total_bytes) {
  std::vector<std::byte> dst(total_bytes, std::byte{0});
  for (const tela::qwen35::detail::RawCopy& rc : copies.raw) {
    require(rc.dst_offset + rc.src.bytes <= total_bytes, "RawCopy bounds");
    if (rc.src.bytes > 0) std::memcpy(dst.data() + rc.dst_offset, rc.src.ptr(), rc.src.bytes);
  }
  for (const tela::qwen35::detail::ConvCopy& cc : copies.conv) {
    require(cc.dst_offset + cc.bytes <= total_bytes, "ConvCopy bounds");
    if (cc.bytes > 0) std::memcpy(dst.data() + cc.dst_offset, copies.conv_data.data() + cc.host_offset, cc.bytes);
  }
  return dst;
}

void test_mmproj_discovery_and_priority(const fs::path& root) {
  require(tela::checkpoint::is_mmproj_gguf("mmproj-bf16.gguf"), "is_mmproj_gguf accepts mmproj-bf16.gguf");
  require(tela::checkpoint::is_mmproj_gguf("qwen35-mmproj-f16.gguf"), "is_mmproj_gguf accepts infix mmproj");
  require(!tela::checkpoint::is_mmproj_gguf("qwen35-27b-q4_k_m.gguf"), "is_mmproj_gguf rejects main model");
  require(!tela::checkpoint::is_mmproj_gguf("mmproj-bf16.safetensors"), "is_mmproj_gguf rejects non-gguf");

  const fs::path dir = root / "priority";
  fs::create_directories(dir);
  const fs::path model = write_qwen35_text_gguf(dir / "Qwen3.5-27B-Q4_K_M.gguf", 5120);

  VisionGeom g5120{};
  g5120.out_hidden = 5120;
  VisionGeom g4096{};
  g4096.out_hidden = 4096;
  VisionGeom g_deep{};
  g_deep.out_hidden = 5120;
  g_deep.deepstack = true;

  const fs::path p_other = write_mmproj(dir / "mmproj-custom.gguf", g5120);
  const fs::path p_f32 = write_mmproj(dir / "mmproj-F32.gguf", g5120);
  const fs::path p_q8 = write_mmproj(dir / "mmproj-Q8_0.gguf", g5120);
  const fs::path p_f16 = write_mmproj(dir / "mmproj-F16.gguf", g5120);
  const fs::path p_bf16 = write_mmproj(dir / "mmproj-BF16.gguf", g5120);
  write_mmproj(dir / "mmproj-BF16-9b.gguf", g4096);
  write_mmproj(dir / "mmproj-BF16-qwen3vl.gguf", g_deep);

  // Directory probe must ignore sibling *mmproj*.gguf and load the main model GGUF.
  {
    const tela::checkpoint::Meta dir_meta = tela::checkpoint::probe(dir);
    const auto* gm = std::get_if<tela::checkpoint::GgufMeta>(&dir_meta);
    require(gm != nullptr && gm->file.path().filename() == "Qwen3.5-27B-Q4_K_M.gguf",
            "checkpoint::probe(dir) ignores sibling mmproj files");
  }

  // Wrong-hidden (4096) and deepstack Qwen3-VL mmproj must be rejected; BF16 5120 wins first.
  auto pick = [&] {
    return tela::checkpoint::find_compatible_mmproj(model, 5120, &tela::qwen35::detail::has_gguf_vision);
  };
  require(pick().has_value() && pick()->filename() == p_bf16.filename(), "BF16 wins priority order");
  fs::remove(p_bf16);
  require(pick().has_value() && pick()->filename() == p_f16.filename(), "F16 wins after BF16 removed");
  fs::remove(p_f16);
  require(pick().has_value() && pick()->filename() == p_q8.filename(), "Q8_0 wins after F16 removed");
  fs::remove(p_q8);
  require(pick().has_value() && pick()->filename() == p_f32.filename(), "F32 wins after Q8_0 removed");
  fs::remove(p_f32);
  require(pick().has_value() && pick()->filename() == p_other.filename(), "other wins after F32 removed");
  fs::remove(p_other);

  // Only 4096 + deepstack remain -> both must be rejected for Qwen3.5 5120.
  require(!pick().has_value(), "wrong-hidden 4096 and deepstack 5120 mmproj rejected");
  const auto pick_4096 = tela::checkpoint::find_compatible_mmproj(model, 4096, &tela::qwen35::detail::has_gguf_vision);
  require(pick_4096.has_value() && pick_4096->filename() == "mmproj-BF16-9b.gguf",
          "4096 mmproj matched when expected_out_hidden == 4096");

  // Corrupt higher-priority mmproj must be skipped cleanly.
  {
    std::ofstream bad(dir / "mmproj-BF16.gguf", std::ios::binary | std::ios::trunc);
    bad << "NOT_GGUF";
  }
  write_mmproj(dir / "mmproj-F16.gguf", g5120);
  require(pick().has_value() && pick()->filename() == "mmproj-F16.gguf",
          "corrupt mmproj-BF16.gguf skipped cleanly in favor of valid mmproj-F16.gguf");

  // Broken symlink in directory must not poison find_dir_gguf or find_compatible_mmproj.
  {
    const fs::path broken_dir = root / "broken_symlink";
    fs::create_directories(broken_dir);
    std::error_code sym_ec;
    fs::create_symlink(broken_dir / "does_not_exist_a.gguf", broken_dir / "aaa_broken.gguf", sym_ec);
    fs::create_symlink(broken_dir / "does_not_exist_b.gguf", broken_dir / "aaa_mmproj-BF16.gguf", sym_ec);
    if (!sym_ec) {
      const fs::path m = write_qwen35_text_gguf(broken_dir / "zzz_model.gguf", 5120);
      write_mmproj(broken_dir / "zzz_mmproj-F16.gguf", g5120);
      const tela::checkpoint::Meta dm = tela::checkpoint::probe(broken_dir);
      const auto* gm = std::get_if<tela::checkpoint::GgufMeta>(&dm);
      require(gm != nullptr && gm->file.path().filename() == "zzz_model.gguf",
              "broken symlink does not poison find_dir_gguf");
      const auto found = tela::checkpoint::find_compatible_mmproj(m, 5120, &tela::qwen35::detail::has_gguf_vision);
      require(found.has_value() && found->filename() == "zzz_mmproj-F16.gguf",
              "broken symlink does not poison find_compatible_mmproj");
    }
  }

  // HuggingFace Hub cache symlink layout: snapshots/<rev>/*.gguf -> ../../blobs/<sha256>.
  {
    const fs::path hf_root = root / "hf_cache";
    const fs::path blobs = hf_root / "blobs";
    const fs::path snap = hf_root / "snapshots" / "rev1234";
    fs::create_directories(blobs);
    fs::create_directories(snap);
    const fs::path blob_model = write_qwen35_text_gguf(blobs / "sha_model_blob", 5120);
    const fs::path blob_mmproj = write_mmproj(blobs / "sha_mmproj_blob", g5120);
    std::error_code sym_ec;
    fs::create_symlink(fs::relative(blob_model, snap), snap / "Qwen3.5-27B-Q4_K_M.gguf", sym_ec);
    fs::create_symlink(fs::relative(blob_mmproj, snap), snap / "mmproj-BF16.gguf", sym_ec);
    if (!sym_ec) {
      const auto found = tela::checkpoint::find_compatible_mmproj(
          snap / "Qwen3.5-27B-Q4_K_M.gguf", 5120, &tela::qwen35::detail::has_gguf_vision);
      require(found.has_value() && found->filename() == "mmproj-BF16.gguf" && found->parent_path() == snap,
              "HF Hub cache symlink layout discovers logical sibling mmproj-BF16.gguf");
    }
  }

  std::printf("PASS qwen35_mmproj_vision: discovery priority + HF symlink + broken symlink + hidden/deepstack ok\n");
}

void test_embedded_explicit_sidecar_and_missing_error(const fs::path& root) {
  constexpr int k_hidden = 64;
  VisionGeom g{};
  g.out_hidden = k_hidden;

  // 1. Embedded vision preferred over sibling and explicit mmproj_path.
  {
    const fs::path dir = root / "embedded";
    fs::create_directories(dir);
    const fs::path model = write_qwen35_text_gguf(dir / "embedded.gguf", k_hidden, &g);
    const fs::path sib = write_mmproj(dir / "mmproj-BF16.gguf", g);

    const tela::checkpoint::Meta meta = tela::checkpoint::probe(model);
    const tela::qwen35::Config cfg = tela::qwen35::Config::probe(meta);
    require(cfg.vision.valid() && cfg.vision.prefix == "v.", "embedded CLIP-style GGUF vision probed directly");
    const auto sidecar = tela::qwen35::detail::resolve_vision_gguf(meta, cfg, sib);
    require(!sidecar.has_value(), "embedded vision takes priority over valid explicit/sibling mmproj");
    const std::string bogus_err =
        check::error_of([&] { (void)tela::qwen35::detail::resolve_vision_gguf(meta, cfg, dir / "missing.gguf"); });
    require(!bogus_err.empty(), "bogus explicit mmproj_path fails closed even when embedded vision exists");
    const tela::qwen35::detail::ModelPlan plan = tela::qwen35::detail::build_model_plan(meta, cfg, 1);
    require(plan.vision.present && plan.vision.is_gguf && plan.vision.total_bytes > 0, "embedded GGUF plan valid");
  }

  // 1b. Embedded HF-style vision inside GGUF.
  {
    const fs::path dir = root / "embedded_hf";
    fs::create_directories(dir);
    VisionGeom g_hf = g;
    g_hf.hf_style = true;
    const fs::path model = write_qwen35_text_gguf(dir / "embedded_hf.gguf", k_hidden, &g_hf);
    const tela::checkpoint::Meta meta = tela::checkpoint::probe(model);
    const tela::qwen35::Config cfg = tela::qwen35::Config::probe(meta);
    require(cfg.vision.valid() && cfg.vision.prefix == "model.visual.", "embedded HF-style GGUF vision probed");
    const tela::qwen35::detail::ModelPlan plan = tela::qwen35::detail::build_model_plan(meta, cfg, 1);
    require(plan.vision.present && plan.vision.is_gguf, "embedded HF-style GGUF plan valid");
    tela::qwen35::detail::StagedCopies copies{};
    tela::qwen35::detail::collect_vision_copies(meta, plan.vision, 0u, copies);
    (void)apply_staged_copies(copies, plan.vision.total_bytes);
  }

  // 2. Explicit mmproj_path overrides sibling; wrong hidden explicit fails closed.
  {
    const fs::path dir = root / "explicit";
    fs::create_directories(dir);
    const fs::path model = write_qwen35_text_gguf(dir / "text.gguf", k_hidden);
    write_mmproj(dir / "mmproj-BF16.gguf", g);
    VisionGeom g_t1 = g;
    g_t1.with_t1 = false;
    const fs::path custom = write_mmproj(dir / "custom_explicit.gguf", g_t1);
    VisionGeom g_bad = g;
    g_bad.out_hidden = 128;
    const fs::path wrong = write_mmproj(dir / "wrong_hidden.gguf", g_bad);

    const tela::checkpoint::Meta meta = tela::checkpoint::probe(model);
    const tela::qwen35::Config base_cfg = tela::qwen35::Config::probe(meta);
    require(!base_cfg.vision.valid(), "text-only GGUF has no embedded vision");

    const auto exp_vg = tela::qwen35::detail::resolve_vision_gguf(meta, base_cfg, custom);
    require(exp_vg.has_value() && exp_vg->path().filename() == "custom_explicit.gguf",
            "explicit mmproj_path takes priority over sibling");
    const tela::qwen35::Config exp_cfg = tela::qwen35::Config::probe(meta, {}, &(*exp_vg));
    require(exp_cfg.vision.valid() && exp_cfg.vision.temporal_patch == 1,
            "explicit temporal_patch=1 mmproj probed accurately");

    const std::string bad_err =
        check::error_of([&] { (void)tela::qwen35::detail::resolve_vision_gguf(meta, base_cfg, wrong); });
    require(bad_err.find("out_hidden") != std::string::npos, "wrong-hidden explicit mmproj fails closed");

    // Auto-discovery when mmproj_path is empty picks sibling mmproj-BF16.gguf.
    const auto auto_vg = tela::qwen35::detail::resolve_vision_gguf(meta, base_cfg);
    require(auto_vg.has_value() && auto_vg->path().filename() == "mmproj-BF16.gguf",
            "auto-discovery picks sibling mmproj-BF16.gguf");
    require(tela::qwen35::Encoder::estimate_pin_bytes(model) > 0, "estimate_pin_bytes succeeds with sidecar mmproj");
  }

  // 3. Missing mmproj actionable error names mmproj-BF16.gguf and expected out_hidden.
  {
    const fs::path dir = root / "missing";
    fs::create_directories(dir);
    const fs::path model = write_qwen35_text_gguf(dir / "text_only.gguf", 5120);
    const tela::checkpoint::Meta meta = tela::checkpoint::probe(model);
    const tela::qwen35::Config cfg = tela::qwen35::Config::probe(meta);
    require(!cfg.vision.valid(), "isolated text-only GGUF has no vision");
    require(!tela::qwen35::detail::resolve_vision_gguf(meta, cfg).has_value(), "no sidecar in isolated dir");
    const tela::qwen35::detail::ModelPlan plan = tela::qwen35::detail::build_model_plan(meta, cfg, 1);
    const std::string err = check::error_of([&] { tela::qwen35::detail::require_vision_present(cfg, plan.vision); });
    require(err.find("mmproj-BF16.gguf") != std::string::npos, "missing-mmproj error names mmproj-BF16.gguf");
    require(err.find("5120") != std::string::npos, "missing-mmproj error names expected out_hidden=5120");
  }

  std::printf("PASS qwen35_mmproj_vision: priority order + missing-mmproj actionable error ok\n");
}

void test_temporal_patch_interleave_and_q8_staging(const fs::path& root) {
  const fs::path dir = root / "interleave";
  fs::create_directories(dir);

  VisionGeom g{};
  g.hidden = 32;
  g.heads = 4;
  g.ffn = 64;
  g.out_hidden = 64;
  g.patch = 4;
  g.pos_grid = 2;
  g.depth = 1;
  g.with_t1 = true;
  g.q8_qkv = true;

  const std::size_t p2 = static_cast<std::size_t>(g.patch) * static_cast<std::size_t>(g.patch);
  const std::size_t half_elems = static_cast<std::size_t>(g.hidden) * 3u * p2;
  std::vector<float> w0(half_elems);
  std::vector<float> w1(half_elems);
  for (std::size_t i = 0; i < half_elems; ++i) {
    w0[i] = 1.0f + static_cast<float>(i % 17u) * 0.125f;
    w1[i] = -2.0f - static_cast<float>(i % 13u) * 0.25f;
  }

  const std::size_t q8_blocks = (static_cast<std::size_t>(3 * g.hidden) * static_cast<std::size_t>(g.hidden)) / 32u;
  std::vector<std::uint8_t> q8_raw(q8_blocks * 34u);
  for (std::size_t i = 0; i < q8_raw.size(); ++i) q8_raw[i] = static_cast<std::uint8_t>((i * 29u + 7u) & 0xFFu);

  const fs::path model = write_qwen35_text_gguf(dir / "qwen35.gguf", g.out_hidden);
  write_mmproj(dir / "mmproj-BF16.gguf", g, &w0, &w1, &q8_raw);

  const tela::checkpoint::Meta meta = tela::checkpoint::probe(model);
  tela::qwen35::Config cfg = tela::qwen35::Config::probe(meta);
  const auto vg = tela::qwen35::detail::resolve_vision_gguf(meta, cfg);
  require(vg.has_value(), "sidecar mmproj resolved for interleave test");
  cfg = tela::qwen35::Config::probe(meta, {}, &(*vg));
  require(cfg.vision.temporal_patch == 2 && cfg.vision.patch_cols() == 3 * 2 * 16,
          "temporal_patch=2 geometry probed from 4D patch_embd + .1");

  const tela::qwen35::detail::ModelPlan plan = tela::qwen35::detail::build_model_plan(meta, cfg, 1, &(*vg));
  require(plan.vision.present && plan.vision.is_gguf && plan.vision.patch_proj_t1_name == "v.patch_embd.weight.1",
          "vision plan records v.patch_embd.weight.1");
  require(plan.vision.blocks[0].qkv.weight.format == sw::QuantFormat::q8_0,
          "dense GGUF Q8_0 vision linear preserved without dequantizing");
  require(plan.vision.blocks[0].proj.weight.format == sw::QuantFormat::bf16, "F16 vision linear converts to BF16");
  require(plan.vision.blocks[0].fc1.weight.format == sw::QuantFormat::bf16, "F32 vision linear converts to BF16");

  tela::qwen35::detail::StagedCopies copies{};
  tela::qwen35::detail::collect_vision_copies(meta, plan.vision, 0u, copies, &(*vg), nullptr);
  require(!copies.raw.empty() && !copies.conv.empty(), "GGUF mmproj produces both raw and converted staged copies");
  const std::vector<std::byte> staged = apply_staged_copies(copies, plan.vision.total_bytes);

  // Verify bit-exact [o, c, t, p] temporal interleave of w0 (t=0) and w1 (t=1).
  const auto* patch_out =
      reinterpret_cast<const std::uint16_t*>(staged.data() + plan.vision.patch_proj.weight.data_offset);
  for (std::size_t o = 0; o < static_cast<std::size_t>(g.hidden); ++o) {
    for (std::size_t c = 0; c < 3u; ++c) {
      const std::size_t src = (o * 3u + c) * p2;
      const std::size_t dst0 = ((o * 3u + c) * 2u + 0u) * p2;
      const std::size_t dst1 = ((o * 3u + c) * 2u + 1u) * p2;
      for (std::size_t k = 0; k < p2; ++k) {
        require(patch_out[dst0 + k] == tela::bf16::from_f32(w0[src + k]), "t=0 patch_embd interleave mismatch");
        require(patch_out[dst1 + k] == tela::bf16::from_f32(w1[src + k]), "t=1 patch_embd.1 interleave mismatch");
      }
    }
  }

  // Verify Q8_0 bytes staged bit-for-bit.
  const std::byte* q8_staged = staged.data() + plan.vision.blocks[0].qkv.weight.data_offset;
  require(plan.vision.blocks[0].qkv.weight.data_bytes == q8_raw.size(), "Q8_0 byte count mismatch");
  require(std::memcmp(q8_staged, q8_raw.data(), q8_raw.size()) == 0, "Q8_0 vision weight bytes mismatch");

  std::printf("PASS qwen35_mmproj_vision: temporal_patch=2 .1 interleave + Q8_0/F16/F32/BF16 staging ok\n");
}

void test_adversarial_mmproj_rejection(const fs::path& root) {
  const fs::path dir = root / "adversarial";
  fs::create_directories(dir);
  constexpr int k_hidden = 64;
  VisionGeom g{};
  g.out_hidden = k_hidden;
  const fs::path model = write_qwen35_text_gguf(dir / "model.gguf", k_hidden);
  const tela::checkpoint::Meta meta = tela::checkpoint::probe(model);

  // 1. SwiGLU vision tower (v.blk.0.ffn_gate.weight) rejected.
  {
    GgufBuilder b;
    b.add_str("general.architecture", "clip");
    append_vision_tensors(b, g);
    b.add_f32_tensor("v.blk.0.ffn_gate.weight", {static_cast<std::uint64_t>(g.hidden), static_cast<std::uint64_t>(g.ffn)},
                     std::vector<float>(static_cast<std::size_t>(g.hidden) * static_cast<std::size_t>(g.ffn), 0.0f));
    const fs::path p = dir / "swiglu_mmproj.gguf";
    b.write(p);
    const sw::gguf::File gf(p);
    require(!tela::qwen35::detail::has_gguf_vision(gf), "SwiGLU ffn_gate vision tower must be rejected");
  }

  // 2. Tensor name containing "deepstack" rejected even when KV array is false.
  {
    GgufBuilder b;
    b.add_str("general.architecture", "clip");
    append_vision_tensors(b, g);
    b.add_f32_tensor("v.deepstack.0.norm.weight", {static_cast<std::uint64_t>(g.hidden)},
                     std::vector<float>(static_cast<std::size_t>(g.hidden), 1.0f));
    const fs::path p = dir / "deepstack_tensor_mmproj.gguf";
    b.write(p);
    const sw::gguf::File gf(p);
    require(!tela::qwen35::detail::has_gguf_vision(gf), "deepstack tensor must be rejected");
  }

  // 3. Quantized (Q8_0) 2D v.patch_embd.weight and 1D v.blk.0.ln1.weight rejected.
  {
    GgufBuilder b;
    b.add_str("general.architecture", "clip");
    VisionGeom g2d = g;
    g2d.with_t1 = false;
    append_vision_tensors(b, g2d);
    for (auto& t : b.tensors) {
      if (t.name == "v.patch_embd.weight") {
        const std::uint64_t cols = 3u * static_cast<std::uint64_t>(g2d.patch) * static_cast<std::uint64_t>(g2d.patch);
        const std::uint64_t rows = static_cast<std::uint64_t>(g2d.hidden);
        t.ne = {cols * 2u, rows};  // 96x32 divisible by Q8_0 block size 32
        t.ggml_type = k_ggml_q8_0;
        t.data.assign(static_cast<std::size_t>((cols * 2u * rows) / 32u) * 34u, 0u);
      }
    }
    const fs::path p = dir / "quant_patch_mmproj.gguf";
    b.write(p);
    const sw::gguf::File gf(p);
    require(!tela::qwen35::detail::has_gguf_vision(gf), "quantized 2D patch_embd must be rejected");
  }
  {
    GgufBuilder b;
    b.add_str("general.architecture", "clip");
    append_vision_tensors(b, g);
    for (auto& t : b.tensors) {
      if (t.name == "v.blk.0.ln1.weight") {
        t.ggml_type = k_ggml_q8_0;
        t.data.assign((static_cast<std::size_t>(g.hidden) / 32u) * 34u, 0u);
      }
    }
    const fs::path p = dir / "quant_ln_mmproj.gguf";
    b.write(p);
    const sw::gguf::File gf(p);
    require(!tela::qwen35::detail::has_gguf_vision(gf), "quantized ln1.weight must be rejected");
  }

  // 4. Non-finite layer_norm_epsilon fails closed at Config::probe.
  {
    GgufBuilder b;
    b.add_str("general.architecture", "clip");
    append_vision_tensors(b, g);
    for (auto& kv : b.kvs) {
      if (kv.key == "clip.vision.attention.layer_norm_epsilon") {
        kv.encoded.clear();
        append_le32(kv.encoded, k_kv_f32);
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        std::uint32_t bits = 0;
        std::memcpy(&bits, &nan_v, sizeof(bits));
        append_le32(kv.encoded, bits);
      }
    }
    const fs::path p = dir / "nan_eps_mmproj.gguf";
    b.write(p);
    const sw::gguf::File gf(p);
    const std::string err = check::error_of([&] { (void)tela::qwen35::Config::probe(meta, {}, &gf); });
    require(!err.empty(), "NaN vision layer_norm_epsilon must fail closed");
  }

  std::printf("PASS qwen35_mmproj_vision: adversarial SwiGLU/deepstack/quant-patch/NaN-eps rejection ok\n");
}

}  // namespace

int main() {
  const check::ScratchDir tmp("tela_qwen35_mmproj_vision");
  test_mmproj_discovery_and_priority(tmp.dir);
  test_embedded_explicit_sidecar_and_missing_error(tmp.dir);
  test_temporal_patch_interleave_and_q8_staging(tmp.dir);
  test_adversarial_mmproj_rejection(tmp.dir);
  std::printf("qwen35_mmproj_vision ok\n");
  return 0;
}
