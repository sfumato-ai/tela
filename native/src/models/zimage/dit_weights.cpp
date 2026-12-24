#include "models/zimage/dit_weights.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/pinned_uploader.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace tela::models::zimage {
namespace {

constexpr std::size_t k_align = 256;

std::size_t advance(std::size_t& cur, std::size_t bytes) noexcept {
  cur = (cur + k_align - 1) & ~(k_align - 1);
  const std::size_t off = cur;
  cur += bytes;
  return off;
}

struct TensorRef {
  std::string key;
  std::size_t elems = 0;
};

__nv_bfloat16* require_bf16(const Safetensors& st, const std::string& key) {
  if (!st.has(key)) throw std::runtime_error(st.path().string() + ": missing tensor " + key);
  const TensorView& v = st.at(key);
  if (v.dtype != Dtype::bf16)
    throw std::runtime_error(std::format("{}: {} must be BF16 for zimage load (got {})", st.path().string(), key,
                                         dtype_name(v.dtype)));
  return reinterpret_cast<__nv_bfloat16*>(const_cast<std::byte*>(v.data));
}

}

void load_weights(Weights& out, std::shared_ptr<const Safetensors> st_owner, const ArchConfig& arch, int device,
                  cudaStream_t stream) {
  TELA_CHECK(st_owner && stream, "zimage::load_weights: null argument");
  gpu::DeviceGuard dg(device);

  const std::string p = arch.prefix;
  const int d = arch.dim;
  const int f = arch.ffn_dim;
  const int hd = arch.head_dim;
  const int nr = arch.refiner_layers;
  const int depth = arch.depth;
  const int n_blocks = nr + depth + nr;

  struct SlotSpec {
    std::string key;
    const __nv_bfloat16** dst = nullptr;
    std::size_t elems = 0;
  };
  std::vector<SlotSpec> slots;
  auto add = [&](const std::string& key, const __nv_bfloat16*& field, std::size_t elems) {
    slots.push_back({key, &field, elems});
  };

  add(p + "cap_embedder.0.weight", out.fixed.cap_norm, static_cast<std::size_t>(arch.cap_feat_dim));
  add(p + "cap_embedder.1.weight", out.fixed.cap_lin_w, static_cast<std::size_t>(d) * arch.cap_feat_dim);
  add(p + "cap_embedder.1.bias", out.fixed.cap_lin_b, static_cast<std::size_t>(d));
  add(p + "x_embedder.weight", out.fixed.x_emb_w, static_cast<std::size_t>(d) * k_patch_cols);
  add(p + "x_embedder.bias", out.fixed.x_emb_b, static_cast<std::size_t>(d));
  add(p + "t_embedder.mlp.0.weight", out.fixed.t_in_w, static_cast<std::size_t>(k_t_mid_dim) * k_t_freq_dim);
  add(p + "t_embedder.mlp.0.bias", out.fixed.t_in_b, static_cast<std::size_t>(k_t_mid_dim));
  add(p + "t_embedder.mlp.2.weight", out.fixed.t_out_w, static_cast<std::size_t>(k_adaln_embed_dim) * k_t_mid_dim);
  add(p + "t_embedder.mlp.2.bias", out.fixed.t_out_b, static_cast<std::size_t>(k_adaln_embed_dim));
  add(p + "final_layer.adaLN_modulation.1.weight", out.fixed.final_adaln_w, static_cast<std::size_t>(d) * k_adaln_embed_dim);
  add(p + "final_layer.adaLN_modulation.1.bias", out.fixed.final_adaln_b, static_cast<std::size_t>(d));
  add(p + "final_layer.linear.weight", out.fixed.final_lin_w, static_cast<std::size_t>(k_patch_cols) * d);
  add(p + "final_layer.linear.bias", out.fixed.final_lin_b, static_cast<std::size_t>(k_patch_cols));
  add(p + "x_pad_token", out.fixed.x_pad_token, static_cast<std::size_t>(d));
  add(p + "cap_pad_token", out.fixed.cap_pad_token, static_cast<std::size_t>(d));

  out.blocks.resize(static_cast<std::size_t>(n_blocks));
  std::vector<std::vector<SlotSpec>> block_slots(static_cast<std::size_t>(n_blocks));
  for (int i = 0; i < n_blocks; ++i) {
    // Official architecture: noise refiner and backbone blocks are modulated
    // (they carry adaLN_modulation.0.{weight,bias}); context_refiner blocks are
    // built with modulation=False and therefore have no adaln tensors at all.
    const bool modulated = i < nr + depth;
    const std::string stem = (i < nr)
                                 ? p + "noise_refiner." + std::to_string(i) + "."
                                 : (i < nr + depth) ? p + "layers." + std::to_string(i - nr) + "."
                                                    : p + "context_refiner." + std::to_string(i - nr - depth) + ".";
    BlockW& bw = out.blocks[static_cast<std::size_t>(i)];
    auto& bs = block_slots[static_cast<std::size_t>(i)];
    if (modulated) {
      bs.push_back({stem + "adaLN_modulation.0.weight", &bw.adaln_w, static_cast<std::size_t>(4) * d * k_adaln_embed_dim});
      bs.push_back({stem + "adaLN_modulation.0.bias", &bw.adaln_b, static_cast<std::size_t>(4) * d});
    }
    bs.push_back({stem + "attention.qkv.weight", &bw.qkv_w, static_cast<std::size_t>(3) * d * d});
    bs.push_back({stem + "attention.out.weight", &bw.out_w, static_cast<std::size_t>(d) * d});
    bs.push_back({stem + "attention.q_norm.weight", &bw.q_norm, static_cast<std::size_t>(hd)});
    bs.push_back({stem + "attention.k_norm.weight", &bw.k_norm, static_cast<std::size_t>(hd)});
    bs.push_back({stem + "attention_norm1.weight", &bw.attn_norm1, static_cast<std::size_t>(d)});
    bs.push_back({stem + "attention_norm2.weight", &bw.attn_norm2, static_cast<std::size_t>(d)});
    bs.push_back({stem + "ffn_norm1.weight", &bw.ffn_norm1, static_cast<std::size_t>(d)});
    bs.push_back({stem + "ffn_norm2.weight", &bw.ffn_norm2, static_cast<std::size_t>(d)});
    bs.push_back({stem + "feed_forward.w1.weight", &bw.w1, static_cast<std::size_t>(f) * d});
    bs.push_back({stem + "feed_forward.w2.weight", &bw.w2, static_cast<std::size_t>(d) * f});
    bs.push_back({stem + "feed_forward.w3.weight", &bw.w3, static_cast<std::size_t>(f) * d});
  }

  std::size_t cur = 0;
  std::vector<std::size_t> offsets(slots.size());
  for (std::size_t i = 0; i < slots.size(); ++i) {
    offsets[i] = advance(cur, slots[i].elems * sizeof(__nv_bfloat16));
    (void)require_bf16(*st_owner, slots[i].key);
  }
  std::vector<std::vector<std::size_t>> block_offsets(static_cast<std::size_t>(n_blocks));
  for (int i = 0; i < n_blocks; ++i) {
    auto& bs = block_slots[static_cast<std::size_t>(i)];
    auto& offs = block_offsets[static_cast<std::size_t>(i)];
    offs.reserve(bs.size());
    for (const SlotSpec& s : bs) {
      offs.push_back(advance(cur, s.elems * sizeof(__nv_bfloat16)));
      (void)require_bf16(*st_owner, s.key);
    }
  }
  out.bytes = cur;

  out.arena.resize(out.bytes);
  TELA_CHECK(out.arena.capacity() >= out.bytes, "zimage::load_weights: arena resize failed");

  std::vector<DevCopy> copies;
  copies.reserve(slots.size() + static_cast<std::size_t>(n_blocks) * 13);
  const Safetensors& st = *st_owner;
  for (std::size_t i = 0; i < slots.size(); ++i) {
    const TensorView& v = st.at(slots[i].key);
    copies.push_back({out.arena.at(offsets[i]), st.slice(v)});
  }
  for (int i = 0; i < n_blocks; ++i) {
    const auto& bs = block_slots[static_cast<std::size_t>(i)];
    const auto& offs = block_offsets[static_cast<std::size_t>(i)];
    for (std::size_t j = 0; j < bs.size(); ++j) {
      const TensorView& v = st.at(bs[j].key);
      copies.push_back({out.arena.at(offs[j]), st.slice(v)});
    }
  }
  // TEMP DIAGNOSTIC: FNV-1a over the same head/middle/tail 4KiB windows the
  // device-side [zhash] dump uses, but computed on the HOST source bytes as the mmap'd
  // safetensors view sees them. Three-way comparison (python file read vs host-src vs
  // device arena) isolates whether corruption happens below the upload path or above it.
  if (std::getenv("TELA_ZIMAGE_DUMP_HASHES")) {
    auto fnv = [](const unsigned char* q, std::size_t n) {
      std::uint64_t h = 0xcbf29ce484222325ull;
      for (std::size_t i = 0; i < n; ++i) {
        h ^= q[i];
        h *= 0x100000001b3ull;
      }
      return h;
    };
    struct Sample {
      std::string key;
      std::size_t bytes;
    };
    std::vector<Sample> samples;
    for (int b : {0}) {  // backbone block 0 only
      const std::string stem = p + "layers." + std::to_string(b) + ".";
      samples.push_back({stem + "attention.qkv.weight", static_cast<std::size_t>(3) * d * d * sizeof(__nv_bfloat16)});
      samples.push_back({stem + "attention.out.weight", static_cast<std::size_t>(d) * d * sizeof(__nv_bfloat16)});
      samples.push_back({stem + "feed_forward.w1.weight", static_cast<std::size_t>(f) * d * sizeof(__nv_bfloat16)});
    }
    samples.push_back({p + "x_embedder.weight", static_cast<std::size_t>(d) * k_patch_cols * sizeof(__nv_bfloat16)});
    std::vector<unsigned char> wbuf(4096);
    for (const Sample& s : samples) {
      const TensorView& v = st.at(s.key);
      const unsigned char* base_ptr = reinterpret_cast<const unsigned char*>(v.data);
      std::size_t offs[3] = {0, s.bytes / 2 - 2048, s.bytes - 4096};
      for (std::size_t wi = 0; wi < 3; ++wi) {
        std::memcpy(wbuf.data(), base_ptr + offs[wi], wbuf.size());
        std::fprintf(stderr, "[zhsrch] %s win=%zu off=%zu fnv=%016llx\n", s.key.c_str(), wi, offs[wi],
                     static_cast<unsigned long long>(fnv(wbuf.data(), wbuf.size())));
      }
    }
  }

  {
    PinnedUploader uploader("zimage_dit_upload");
    uploader.upload_batch(copies, stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  // TEMP DIAGNOSTIC: re-copy the sampled tensors host->device with a plain
  // cudaMemcpy (no pinned staging, no coalescing, synchronous), then re-hash the device
  // regions. If the post-recopy hashes match [zhsrch]/python while the original [zhash]
  // does not, the corruption is inside PinnedUploader staging; if they still differ,
  // something above the copy path is at fault. Env-gated alongside DUMP_HASHES.
  if (std::getenv("TELA_ZIMAGE_DUMP_HASHES")) {
    auto fnv = [](const unsigned char* q, std::size_t n) {
      std::uint64_t h = 0xcbf29ce484222325ull;
      for (std::size_t i = 0; i < n; ++i) {
        h ^= q[i];
        h *= 0x100000001b3ull;
      }
      return h;
    };
    struct Recopy {
      std::string key;
      std::size_t dst_off;
      std::size_t bytes;
    };
    std::vector<Recopy> recopies;
    const std::string stem0 = p + "layers.0.";
    // backbone "layers.N" lives at block index nr + N (noise-refiner blocks come first)
    const auto find_block_slot = [&](const std::string& key) -> std::size_t {
      for (int bi = 0; bi < n_blocks; ++bi) {
        const auto& bs = block_slots[static_cast<std::size_t>(bi)];
        const auto& offs = block_offsets[static_cast<std::size_t>(bi)];
        for (std::size_t j = 0; j < bs.size(); ++j)
          if (bs[j].key == key) return offs[j];
      }
      throw std::runtime_error("recopy diag: block slot not found: " + key);
    };
    recopies.push_back({stem0 + "attention.qkv.weight", find_block_slot(stem0 + "attention.qkv.weight"),
                        static_cast<std::size_t>(3) * d * d * sizeof(__nv_bfloat16)});
    recopies.push_back({stem0 + "attention.out.weight", find_block_slot(stem0 + "attention.out.weight"),
                        static_cast<std::size_t>(d) * d * sizeof(__nv_bfloat16)});
    recopies.push_back({stem0 + "feed_forward.w1.weight", find_block_slot(stem0 + "feed_forward.w1.weight"),
                        static_cast<std::size_t>(f) * d * sizeof(__nv_bfloat16)});
    std::size_t x_emb_off = 0;
    for (std::size_t i = 0; i < slots.size(); ++i)
      if (slots[i].key == p + "x_embedder.weight") x_emb_off = offsets[i];
    recopies.push_back({p + "x_embedder.weight", x_emb_off,
                        static_cast<std::size_t>(d) * k_patch_cols * sizeof(__nv_bfloat16)});
    std::vector<unsigned char> wbuf(4096);
    for (const Recopy& r : recopies) {
      const TensorView& v = st.at(r.key);
      const unsigned char* src_ptr = reinterpret_cast<const unsigned char*>(v.data);
      std::byte* dst = out.arena.at(r.dst_off);
      CUDA_CHECK(cudaMemcpyAsync(dst, src_ptr, r.bytes, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::size_t offs[3] = {0, r.bytes / 2 - 2048, r.bytes - 4096};
      for (std::size_t wi = 0; wi < 3; ++wi) {
        CUDA_CHECK(cudaMemcpy(wbuf.data(), dst + offs[wi], wbuf.size(), cudaMemcpyDeviceToHost));
        std::fprintf(stderr, "[zhrccopy] %s win=%zu off=%zu fnv=%016llx\n", r.key.c_str(), wi, offs[wi],
                     static_cast<unsigned long long>(fnv(wbuf.data(), wbuf.size())));
      }
    }
  }

  // Generic write-back through each slot's destination pointer: block layouts
  // differ between modulated blocks (13 tensors) and context_refiner blocks
  // (11 tensors), so index-positional assignment is not safe here.
  for (std::size_t i = 0; i < slots.size(); ++i)
    *slots[i].dst = reinterpret_cast<const __nv_bfloat16*>(out.arena.at(offsets[i]));
  for (int i = 0; i < n_blocks; ++i) {
    const auto& bs = block_slots[static_cast<std::size_t>(i)];
    const auto& offs = block_offsets[static_cast<std::size_t>(i)];
    for (std::size_t j = 0; j < bs.size(); ++j)
      *bs[j].dst = reinterpret_cast<const __nv_bfloat16*>(out.arena.at(offs[j]));
  }
}

}