#include "models/qwen3vl/qwen3vl.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "kernels/linear/calibrate_int4.h"
#include "kernels/linear/hessian_gptq.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/common/hessian.h"
#include "models/common/quantize.h"
#include "models/qwen3vl/kernels/qwen3vl_kernels.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace h3::text_encoder {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t k_align = 256;
constexpr int k_pack_threads = 12;
constexpr char k_w4_magic[8] = {'H', '3', 'T', 'E', 'W', '4', 'G', '3'};
constexpr std::uint64_t k_w4_version = 5;

static_assert(q_heads * head_dim * hidden % k_align == 0 && kv_heads * head_dim * hidden % k_align == 0 &&
              std::size_t(ffn) * hidden % k_align == 0 && q_heads * head_dim * 4 % k_align == 0 &&
              kv_heads * head_dim * 4 % k_align == 0 && ffn * 4 % k_align == 0);
static_assert((q_heads * head_dim * hidden / 2) % k_align == 0 && (kv_heads * head_dim * hidden / 2) % k_align == 0 &&
              (std::size_t(ffn) * hidden / 2) % k_align == 0);
static_assert((q_heads * head_dim * (hidden / k_w4_group) * 2) % k_align == 0 &&
              (kv_heads * head_dim * (hidden / k_w4_group) * 2) % k_align == 0 &&
              (std::size_t(ffn) * (hidden / k_w4_group) * 2) % k_align == 0);
static_assert(qkv_rows % linear::nvfp4::k_mma_k == 0 && hidden % linear::nvfp4::k_mma_k == 0 &&
              (q_heads * head_dim) % linear::nvfp4::k_mma_k == 0 && (2 * ffn) % linear::nvfp4::k_mma_k == 0 &&
              ffn % linear::nvfp4::k_mma_k == 0);
static_assert((std::size_t(qkv_rows) * (hidden / linear::nvfp4::k_block_elems)) % k_align == 0 &&
              (std::size_t(hidden) * (q_heads * head_dim / linear::nvfp4::k_block_elems)) % k_align == 0 &&
              (std::size_t(2 * ffn) * (hidden / linear::nvfp4::k_block_elems)) % k_align == 0 &&
              (std::size_t(hidden) * (ffn / linear::nvfp4::k_block_elems)) % k_align == 0);

constexpr std::array<std::string_view, 1> k_empty_root = {""};
constexpr std::array<const char*, 4> k_lm_norm_suffixes = {
    "input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight"};

struct Job {
  std::byte* to;
  const std::byte* from;
  std::size_t bytes;
};

struct W4Job {
  const std::int8_t* src;
  std::uint8_t* codes;
  std::uint16_t* params;
  int rows, cols;
};

struct W4A8PrepJob {
  const __half* src_scale = nullptr;
  __half* dst_scale = nullptr;
  const __nv_bfloat16* src_lora_down = nullptr;
  const __nv_bfloat16* src_smooth = nullptr;
  __nv_bfloat16* dst_lora_down = nullptr;
  int rows = 0, cols = 0, groups = 0, rank = 0;
};

struct FusedProjSpec {
  const char* suffix;
  int rows, cols;
};

constexpr FusedProjSpec k_fused_projs[4] = {
    {"self_attn.qkv_proj", qkv_rows, hidden},
    {"self_attn.o_proj", hidden, q_heads * head_dim},
    {"mlp.gate_up_proj", 2 * ffn, hidden},
    {"mlp.down_proj", hidden, ffn},
};

struct Nvfp4ScaleJob {
  const std::byte* src_linear;
  std::uint8_t* dst_packed;
  int rows, cols;
};

struct ComfyCodeSlice {
  const std::uint8_t* src;
  std::uint8_t* dst;
  std::size_t bytes;
};

struct ComfyScaleJob {
  const std::uint8_t* src_swizzled;
  std::uint32_t* dst_packed;
  int src_rows, cols, dst_row_offset, dst_total_rows;
  float scale_ratio;
};

struct PreScaleJob {
  const __nv_bfloat16* src;
  __nv_bfloat16* dst;
  int cols;
};

bool is_native_nvfp4_checkpoint(const Safetensors& checkpoint) {
  return quant::has_quant_blocks(checkpoint, quant::Format::nvfp4, "model.layers.0.self_attn.qkv_proj", k_empty_root);
}

float read_scalar_f32(const Safetensors& ckpt, const std::string& name) {
  const TensorView& tv = ckpt.at(name);
  if (tv.dtype != Dtype::f32 || tv.bytes != sizeof(float) ||
      !(tv.shape.empty() || (tv.shape.size() == 1 && tv.shape[0] == 1))) {
    throw std::runtime_error(ckpt.path().string() + ": " + name + " must be scalar F32");
  }
  float v = 0.0f;
  std::memcpy(&v, tv.data, sizeof(v));
  return v;
}

void run_w4a8_prep_job(const W4A8PrepJob& j) {
  for (int r = 0; r < j.rows; ++r) {
    const __half* src = j.src_scale + std::size_t(r) * j.groups;
    for (int g = 0; g < j.groups; ++g) j.dst_scale[std::size_t(g) * j.rows + r] = src[g];
  }
  if (j.rank > 0 && j.dst_lora_down && j.src_lora_down && j.src_smooth) {
    std::vector<float> inv_sm(static_cast<std::size_t>(j.cols));
    for (int c = 0; c < j.cols; ++c) inv_sm[static_cast<std::size_t>(c)] = 1.0f / detail::bf16_to_f32(j.src_smooth[c]);
    for (int r = 0; r < j.rank; ++r) {
      const __nv_bfloat16* src = j.src_lora_down + std::size_t(r) * j.cols;
      __nv_bfloat16* dst = j.dst_lora_down + std::size_t(r) * j.cols;
      for (int c = 0; c < j.cols; ++c)
        dst[c] = detail::f32_to_bf16(detail::bf16_to_f32(src[c]) * inv_sm[static_cast<std::size_t>(c)]);
    }
  }
}

template <class Fn>
void run_parallel(int num_threads, std::size_t count, Fn&& fn) {
  std::atomic<std::size_t> next = 0;
  std::vector<std::jthread> threads;
  threads.reserve(num_threads);
  for (int t = 0; t < num_threads; ++t) {
    threads.emplace_back([&] {
      for (std::size_t i; (i = next++) < count;) fn(i);
    });
  }
}

bool should_pin_host(std::size_t bytes) {
  if (bytes > os::host_pin_limit_bytes()) return false;
  const os::HostMemInfo mem = os::host_mem_info();
  if (mem.total_bytes == 0) return true;
  const std::size_t available = mem.effective_available_bytes();
  constexpr std::size_t k_reserve_bytes = std::size_t(40) << 30;
  return mem.total_bytes > bytes + k_reserve_bytes && available > bytes + (std::size_t(8) << 30);
}

class Placer {
 public:
  Placer(std::vector<std::byte*> bases, const Safetensors* checkpoint = nullptr)
      : bases_(std::move(bases)), ends_(bases_.size(), 0), checkpoint_(checkpoint), copies_(bases_.size()) {}

  std::byte* operator()(int slot, const std::string& name, std::size_t bytes, Dtype dtype,
                        std::initializer_list<std::int64_t> shape) {
    const std::size_t at = round_up(ends_[slot], k_align);
    ends_[slot] = at + bytes;
    std::byte* to = bases_[slot] ? bases_[slot] + at : nullptr;
    if (checkpoint_) {
      const TensorView& tensor = expect_tensor(*checkpoint_, name, dtype, shape);
      if (to) {
        jobs_.push_back({to, tensor.data, bytes});
      } else {
        auto& list = copies_[slot];
        if (!list.empty() && list.back().host + list.back().bytes == tensor.data &&
            list.back().offset + list.back().bytes == at)
          list.back().bytes += bytes;
        else
          list.push_back({tensor.data, at, bytes});
      }
    }
    return to;
  }

  std::byte* reserve(int slot, std::size_t bytes) {
    const std::size_t at = round_up(ends_[slot], k_align);
    ends_[slot] = at + bytes;
    return bases_[slot] ? bases_[slot] + at : nullptr;
  }

  const Safetensors* checkpoint() const { return checkpoint_; }
  std::size_t end(int slot) const { return ends_[slot]; }
  const std::vector<Job>& jobs() const { return jobs_; }
  std::vector<std::vector<Copy>> take_copies() { return std::move(copies_); }

 private:
  std::vector<std::byte*> bases_;
  std::vector<std::size_t> ends_;
  const Safetensors* checkpoint_;
  std::vector<Job> jobs_;
  std::vector<std::vector<Copy>> copies_;
};

const __nv_bfloat16* bf16s(Placer& at, int slot, const std::string& name, std::size_t count) {
  return reinterpret_cast<const __nv_bfloat16*>(
      at(slot, name, count * sizeof(__nv_bfloat16), Dtype::bf16, {std::int64_t(count)}));
}

linear::Weight bf16_linear(Placer& at, int slot, const std::string& name, int rows, int cols) {
  linear::Weight w{.rows = rows, .cols = cols};
  w.codes = at(slot, name + ".weight", std::size_t(rows) * cols * sizeof(__nv_bfloat16), Dtype::bf16, {rows, cols});
  w.bias = bf16s(at, slot, name + ".bias", rows);
  return w;
}

template <class LayerT>
void walk_layer_tail(Placer& at, int slot, const std::string& p, LayerT& l) {
  constexpr int q = q_heads * head_dim, kv = kv_heads * head_dim;
  const std::string a = p + "self_attn.", m = p + "mlp.";
  const auto scales = [&](const std::string& name, int rows) {
    return reinterpret_cast<float*>(
        at(slot, name + ".weight_scale", std::size_t(rows) * sizeof(float), Dtype::f32, {rows, 1}));
  };
  l.qkv.scale = scales(a + "q_proj", q);
  scales(a + "k_proj", kv);
  scales(a + "v_proj", kv);
  l.gate_up.scale = scales(m + "gate_proj", ffn);
  scales(m + "up_proj", ffn);
  l.o.scale = scales(a + "o_proj", hidden);
  l.down.scale = scales(m + "down_proj", hidden);
  l.ln1 = bf16s(at, slot, p + "input_layernorm.weight", hidden);
  l.ln2 = bf16s(at, slot, p + "post_attention_layernorm.weight", hidden);
  l.q_norm = bf16s(at, slot, a + "q_norm.weight", head_dim);
  l.k_norm = bf16s(at, slot, a + "k_norm.weight", head_dim);
}

Layer walk_layer(Placer& at, int slot, const std::string& p) {
  constexpr int q = q_heads * head_dim, kv = kv_heads * head_dim;
  const std::string a = p + "self_attn.", m = p + "mlp.";
  const auto codes = [&](const std::string& name, int rows, int cols) {
    return at(slot, name + ".weight", std::size_t(rows) * cols, Dtype::i8, {rows, cols});
  };
  Layer l;
  l.qkv = {.rows = qkv_rows, .cols = hidden};
  l.gate_up = {.rows = 2 * ffn, .cols = hidden};
  l.o = {.rows = hidden, .cols = q};
  l.down = {.rows = hidden, .cols = ffn};
  l.qkv.codes = codes(a + "q_proj", q, hidden);
  codes(a + "k_proj", kv, hidden);
  codes(a + "v_proj", kv, hidden);
  l.gate_up.codes = codes(m + "gate_proj", ffn, hidden);
  codes(m + "up_proj", ffn, hidden);
  l.o.codes = codes(a + "o_proj", hidden, q);
  l.down.codes = codes(m + "down_proj", hidden, ffn);
  walk_layer_tail(at, slot, p, l);
  return l;
}

LayerW4 walk_layer_w4(Placer& at, int slot, const std::string& p, std::vector<W4Job>* w4_jobs = nullptr) {
  constexpr int q = q_heads * head_dim, kv = kv_heads * head_dim;
  struct Proj {
    const char* suffix;
    int rows, cols;
  };
  static constexpr Proj k_projs[7] = {
      {"self_attn.q_proj", q, hidden},
      {"self_attn.k_proj", kv, hidden},
      {"self_attn.v_proj", kv, hidden},
      {"mlp.gate_proj", ffn, hidden},
      {"mlp.up_proj", ffn, hidden},
      {"self_attn.o_proj", hidden, q},
      {"mlp.down_proj", hidden, ffn},
  };

  LayerW4 l;
  l.qkv = {.rows = qkv_rows, .cols = hidden};
  l.gate_up = {.rows = 2 * ffn, .cols = hidden};
  l.o = {.rows = hidden, .cols = q};
  l.down = {.rows = hidden, .cols = ffn};

  std::uint8_t* codes[7];
  std::uint16_t* params[7];
  for (int i = 0; i < 7; ++i)
    codes[i] = reinterpret_cast<std::uint8_t*>(at.reserve(slot, std::size_t(k_projs[i].rows) * k_projs[i].cols / 2));
  for (int i = 0; i < 7; ++i)
    params[i] = reinterpret_cast<std::uint16_t*>(
        at.reserve(slot, std::size_t(k_projs[i].rows) * (k_projs[i].cols / k_w4_group) * sizeof(std::uint16_t)));

  l.qkv.codes = codes[0], l.gate_up.codes = codes[3], l.o.codes = codes[5], l.down.codes = codes[6];
  l.qkv.params = params[0], l.gate_up.params = params[3], l.o.params = params[5], l.down.params = params[6];

  if (w4_jobs && at.checkpoint() && codes[0]) {
    for (int i = 0; i < 7; ++i) {
      const auto& pr = k_projs[i];
      const TensorView& tv = expect_tensor(*at.checkpoint(), p + pr.suffix + ".weight", Dtype::i8, {pr.rows, pr.cols});
      w4_jobs->push_back({reinterpret_cast<const std::int8_t*>(tv.data), codes[i], params[i], pr.rows, pr.cols});
    }
  }

  walk_layer_tail(at, slot, p, l);
  return l;
}

LayerW4A8 walk_layer_w4a8(Placer& at, int slot, const std::string& p, int group_size, int rank, bool has_smooth,
                          std::vector<W4A8PrepJob>* prep_jobs = nullptr) {
  auto walk_proj = [&](const FusedProjSpec& sp) -> linear::Weight {
    const std::string base = p + sp.suffix;
    const int groups = sp.cols / group_size;
    linear::Weight w{};
    w.rows = sp.rows;
    w.cols = sp.cols;
    w.rank = rank;
    w.group_size = group_size;
    w.codes = at(slot, base + ".q_weight", std::size_t(sp.rows) * (sp.cols / 2), Dtype::u8, {sp.rows, sp.cols / 2});
    const std::size_t ws_bytes = std::size_t(sp.rows) * groups * sizeof(__half);
    __half* ws_dst = nullptr;
    if (prep_jobs && at.checkpoint()) {
      ws_dst = reinterpret_cast<__half*>(at.reserve(slot, ws_bytes));
      w.w_scale = ws_dst;
    } else {
      w.w_scale = reinterpret_cast<const __half*>(at(slot, base + ".w_scale", ws_bytes, Dtype::f16, {sp.rows, groups}));
    }
    if (rank > 0) {
      w.lora_up = reinterpret_cast<const __nv_bfloat16*>(
          at(slot, base + ".lora_up", std::size_t(sp.rows) * rank * sizeof(__nv_bfloat16), Dtype::bf16, {sp.rows, rank}));
    }
    __nv_bfloat16* ld_dst = nullptr;
    if (rank > 0) {
      const std::size_t ld_bytes = std::size_t(rank) * sp.cols * sizeof(__nv_bfloat16);
      if (prep_jobs && at.checkpoint() && has_smooth) {
        ld_dst = reinterpret_cast<__nv_bfloat16*>(at.reserve(slot, ld_bytes));
        w.lora_down = ld_dst;
      } else {
        w.lora_down = reinterpret_cast<const __nv_bfloat16*>(
            at(slot, base + ".lora_down", ld_bytes, Dtype::bf16, {rank, sp.cols}));
      }
    }
    if (has_smooth) {
      w.smooth_scale = reinterpret_cast<const __nv_bfloat16*>(
          at(slot, base + ".smooth_scale", std::size_t(sp.cols) * sizeof(__nv_bfloat16), Dtype::bf16, {sp.cols}));
    }
    if (prep_jobs && at.checkpoint() && ws_dst) {
      const TensorView& ws_v = expect_tensor(*at.checkpoint(), base + ".w_scale", Dtype::f16, {sp.rows, groups});
      W4A8PrepJob job{
          .src_scale = reinterpret_cast<const __half*>(ws_v.data),
          .dst_scale = ws_dst,
          .rows = sp.rows,
          .cols = sp.cols,
          .groups = groups,
          .rank = rank,
      };
      if (rank > 0 && has_smooth && ld_dst) {
        const TensorView& ld_v = expect_tensor(*at.checkpoint(), base + ".lora_down", Dtype::bf16, {rank, sp.cols});
        const TensorView& sm_v = expect_tensor(*at.checkpoint(), base + ".smooth_scale", Dtype::bf16, {sp.cols});
        job.src_lora_down = reinterpret_cast<const __nv_bfloat16*>(ld_v.data);
        job.src_smooth = reinterpret_cast<const __nv_bfloat16*>(sm_v.data);
        job.dst_lora_down = ld_dst;
      }
      prep_jobs->push_back(job);
    }
    return w;
  };

  LayerW4A8 l{};
  l.qkv = walk_proj(k_fused_projs[0]);
  l.o = walk_proj(k_fused_projs[1]);
  l.gate_up = walk_proj(k_fused_projs[2]);
  l.down = walk_proj(k_fused_projs[3]);
  l.ln1 = bf16s(at, slot, p + "input_layernorm.weight", hidden);
  l.ln2 = bf16s(at, slot, p + "post_attention_layernorm.weight", hidden);
  l.q_norm = bf16s(at, slot, p + "self_attn.q_norm.weight", head_dim);
  l.k_norm = bf16s(at, slot, p + "self_attn.k_norm.weight", head_dim);
  return l;
}

LayerNvfp4 walk_layer_nvfp4(Placer& at, int slot, const std::string& p, int hadamard, bool scales_packed,
                            bool has_pre_scale = false, std::vector<Nvfp4ScaleJob>* scale_jobs = nullptr) {
  LayerNvfp4 l;
  l.scales_packed = scales_packed;
  linear::Weight* dsts[4] = {&l.qkv, &l.o, &l.gate_up, &l.down};
  for (int i = 0; i < 4; ++i) {
    const FusedProjSpec& pr = k_fused_projs[i];
    const std::string base = p + pr.suffix;
    const std::size_t code_bytes = std::size_t(pr.rows) * (pr.cols / 2);
    const std::size_t scale_bytes = std::size_t(pr.rows) * (pr.cols / linear::nvfp4::k_block_elems);
    linear::Weight& w = *dsts[i];
    w = {.rows = pr.rows, .cols = pr.cols, .group_size = linear::nvfp4::k_block_elems, .hadamard = hadamard};
    w.codes = at(slot, base + ".weight", code_bytes, Dtype::u8, {pr.rows, pr.cols / 2});
    if (scale_jobs) {
      auto* dst = reinterpret_cast<std::uint8_t*>(at.reserve(slot, scale_bytes));
      if (at.checkpoint() && dst) {
        const TensorView& tv = expect_tensor(*at.checkpoint(), base + ".weight_scale", Dtype::f8_e4m3,
                                             {pr.rows, pr.cols / linear::nvfp4::k_block_elems});
        scale_jobs->push_back({tv.data, dst, pr.rows, pr.cols});
      }
      w.block_scale = dst;
    } else {
      w.block_scale = reinterpret_cast<const std::uint8_t*>(
          at(slot, base + ".weight_scale", scale_bytes, Dtype::f8_e4m3,
             {pr.rows, pr.cols / linear::nvfp4::k_block_elems}));
    }
    w.scale = reinterpret_cast<float*>(at(slot, base + ".weight_scale_2", sizeof(float), Dtype::f32, {1}));
  }
  l.ln1 = bf16s(at, slot, p + "input_layernorm.weight", hidden);
  l.ln2 = bf16s(at, slot, p + "post_attention_layernorm.weight", hidden);
  l.q_norm = bf16s(at, slot, p + "self_attn.q_norm.weight", head_dim);
  l.k_norm = bf16s(at, slot, p + "self_attn.k_norm.weight", head_dim);
  if (has_pre_scale) {
    l.o.smooth_scale = reinterpret_cast<const __nv_bfloat16*>(
        at.reserve(slot, std::size_t(q_heads * head_dim) * sizeof(__nv_bfloat16)));
    l.down.smooth_scale =
        reinterpret_cast<const __nv_bfloat16*>(at.reserve(slot, std::size_t(ffn) * sizeof(__nv_bfloat16)));
  }
  return l;
}

void pack_nvfp4_scales_cpu(const Nvfp4ScaleJob& job) {
  const int k64 = job.cols / linear::nvfp4::k_mma_k;
  constexpr int k_tile = 32;
  for (int r0 = 0; r0 < job.rows; r0 += k_tile) {
    const int r1 = std::min(r0 + k_tile, job.rows);
    for (int k0 = 0; k0 < k64; k0 += k_tile) {
      const int k1 = std::min(k0 + k_tile, k64);
      for (int r = r0; r < r1; ++r) {
        const std::byte* srow = job.src_linear + std::size_t(r) * k64 * sizeof(std::uint32_t);
        for (int k = k0; k < k1; ++k) {
          std::uint32_t word = 0;
          std::memcpy(&word, srow + std::size_t(k) * sizeof(std::uint32_t), sizeof(word));
          std::memcpy(job.dst_packed + (std::size_t(k) * job.rows + r) * sizeof(std::uint32_t), &word, sizeof(word));
        }
      }
    }
  }
}

struct W4A8ShapeInfo {
  int group_size = linear::int4::default_group_size;
  int rank = 0;
  bool has_smooth = false;
};

W4A8ShapeInfo inspect_w4a8_shapes(const Safetensors& ckpt) {
  const std::string base = "model.layers.0.self_attn.qkv_proj";
  const TensorView& ws = ckpt.at(base + ".w_scale");
  if (ws.dtype != Dtype::f16 || ws.shape.size() != 2 || ws.shape[0] != qkv_rows || ws.shape[1] <= 0 ||
      (hidden % ws.shape[1]) != 0)
    throw std::runtime_error("text_w4a8: invalid w_scale shape on " + base);
  const int grp = static_cast<int>(hidden / ws.shape[1]);
  if (grp != 64 && grp != 128 && grp != 256)
    throw std::runtime_error("text_w4a8: unsupported group_size " + std::to_string(grp));
  int rank = 0;
  if (ckpt.has(base + ".lora_up")) {
    const TensorView& lu = ckpt.at(base + ".lora_up");
    if (lu.dtype != Dtype::bf16 || lu.shape.size() != 2 || lu.shape[0] != qkv_rows || lu.shape[1] <= 0 ||
        lu.shape[1] > linear::int4::max_rank || (lu.shape[1] % 8) != 0)
      throw std::runtime_error("text_w4a8: invalid lora_up shape on " + base);
    rank = static_cast<int>(lu.shape[1]);
  }
  const bool has_smooth = ckpt.has(base + ".smooth_scale");
  return {grp, rank, has_smooth};
}

Merger walk_merger(Placer& at, int slot, const std::string& p, int norm_width) {
  return {bf16_linear(at, slot, p + "linear_fc1", merged_cols, merged_cols),
          bf16_linear(at, slot, p + "linear_fc2", hidden, merged_cols),
          bf16s(at, slot, p + "norm.weight", norm_width),
          bf16s(at, slot, p + "norm.bias", norm_width)};
}

int vision_piece_for_block(int block, int v_pieces) {
  if (v_pieces == k_vision_pieces_w4) {
    if (block <= 7) return 0;
    if (block <= 12) return 1;
    if (block <= 17) return 2;
    if (block <= 24) return 3;
    return 4;
  }
  return block <= k_deepstack_blocks[0] ? 0 : block <= k_deepstack_blocks[1] ? 1 : 2;
}

int vision_piece_for_deepstack(int tap, int v_pieces) {
  if (v_pieces == k_vision_pieces_w4) {
    if (tap == 0) return 1;
    if (tap == 1) return 2;
    return 4;
  }
  return tap;
}

Vision walk_vision(Placer& at, int v_pieces) {
  Vision v;
  v.patch = {.rows = vision_hidden, .cols = patch_cols};
  v.patch.codes = at(0, "visual.patch_embed.proj.weight",
                     std::size_t(vision_hidden) * patch_cols * sizeof(__nv_bfloat16), Dtype::bf16,
                     {vision_hidden, 3, k_temporal_patch, patch, patch});
  v.patch.bias = bf16s(at, 0, "visual.patch_embed.proj.bias", vision_hidden);
  v.pos = reinterpret_cast<const __nv_bfloat16*>(
      at(0, "visual.pos_embed.weight", std::size_t(k_pos_grid) * k_pos_grid * vision_hidden * sizeof(__nv_bfloat16),
         Dtype::bf16, {std::int64_t(k_pos_grid) * k_pos_grid, vision_hidden}));
  int tap = 0;
  for (int b = 0; b < vision_blocks; ++b) {
    const int slot = vision_piece_for_block(b, v_pieces);
    const std::string p = "visual.blocks." + std::to_string(b) + ".";
    VisionBlock& block = v.blocks[b];
    block.qkv = bf16_linear(at, slot, p + "attn.qkv", 3 * vision_hidden, vision_hidden);
    block.proj = bf16_linear(at, slot, p + "attn.proj", vision_hidden, vision_hidden);
    block.fc1 = bf16_linear(at, slot, p + "mlp.linear_fc1", vision_ffn, vision_hidden);
    block.fc2 = bf16_linear(at, slot, p + "mlp.linear_fc2", vision_hidden, vision_ffn);
    block.norm1_w = bf16s(at, slot, p + "norm1.weight", vision_hidden);
    block.norm1_b = bf16s(at, slot, p + "norm1.bias", vision_hidden);
    block.norm2_w = bf16s(at, slot, p + "norm2.weight", vision_hidden);
    block.norm2_b = bf16s(at, slot, p + "norm2.bias", vision_hidden);
    if (tap < 3 && b == k_deepstack_blocks[tap]) {
      const int ds_slot = vision_piece_for_deepstack(tap, v_pieces);
      v.deepstack[tap] = walk_merger(at, ds_slot, "visual.deepstack_merger_list." + std::to_string(tap) + ".", merged_cols);
      ++tap;
    }
  }
  v.merger = walk_merger(at, v_pieces - 1, "visual.merger.", vision_hidden);
  return v;
}

void pack_w4_rows(const W4Job& job, int row_begin, int row_end) {
  const int groups_per_row = job.cols / k_w4_group;
  constexpr float k_ratios[2] = {1.0f, 0.92f};
  for (int r = row_begin; r < row_end; ++r) {
    const std::int8_t* src_row = job.src + std::size_t(r) * job.cols;
    std::uint8_t* dst_codes = job.codes + std::size_t(r) * (job.cols / 2);
    std::uint16_t* dst_params = job.params + std::size_t(r) * groups_per_row;
    for (int g = 0; g < groups_per_row; ++g) {
      const std::int8_t* v = src_row + g * k_w4_group;
      int vmin = v[0], vmax = v[0];
      for (int i = 1; i < k_w4_group; ++i) {
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
      }
      int best_lo = vmin, best_span = vmax - vmin;
      if (best_span > 15) {
        const float mid = 0.5f * float(vmin + vmax), half = 0.5f * float(vmax - vmin);
        std::int64_t best_err = (1LL << 60);
        for (float ratio : k_ratios) {
          const int lo = std::clamp(int(std::lrintf(mid - half * ratio)), -127, 127);
          const int hi = std::clamp(int(std::lrintf(mid + half * ratio)), lo, 127);
          const int span = hi - lo;
          if (span <= 0) continue;
          const float inv_step = 15.0f / float(span), step = float(span) * (1.0f / 15.0f);
          std::int64_t err = 0;
          for (int i = 0; i < k_w4_group; ++i) {
            const int q = std::clamp(int(std::lrintf(float(v[i] - lo) * inv_step)), 0, 15);
            const int hat = std::clamp(int(std::lrintf(float(lo) + float(q) * step)), -127, 127);
            const int d = int(v[i]) - hat;
            err += std::int64_t(d) * d;
          }
          if (err < best_err) best_err = err, best_lo = lo, best_span = span;
        }
      }
      dst_params[g] = static_cast<std::uint16_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(best_lo))) |
                      static_cast<std::uint16_t>(static_cast<std::uint16_t>(best_span) << 8);
      std::uint8_t* out = dst_codes + g * (k_w4_group / 2);
      if (best_span == 0) {
        std::memset(out, 0, k_w4_group / 2);
      } else {
        const float inv_step = 15.0f / float(best_span);
        for (int i = 0; i < k_w4_group; i += 2) {
          const int q0 = std::clamp(int(std::lrintf(float(v[i] - best_lo) * inv_step)), 0, 15);
          const int q1 = std::clamp(int(std::lrintf(float(v[i + 1] - best_lo) * inv_step)), 0, 15);
          out[i >> 1] = static_cast<std::uint8_t>(q0 | (q1 << 4));
        }
      }
    }
  }
}

struct W4CacheHeader {
  char magic[8];
  std::uint64_t version, total_bytes, ckpt_bytes, ckpt_mtime, pad[507];
};
static_assert(sizeof(W4CacheHeader) == 4096);

fs::path w4_cache_path(const fs::path& ckpt_path, std::uint64_t& ckpt_bytes, std::uint64_t& ckpt_mtime) {
  ckpt_bytes = ckpt_mtime = 0;
  std::error_code ec;
  if (ckpt_path.empty() || !fs::is_regular_file(ckpt_path, ec)) return {};
  ckpt_bytes = fs::file_size(ckpt_path, ec);
  if (ec) return {};
  const auto mt = fs::last_write_time(ckpt_path, ec);
  if (ec) return {};
  ckpt_mtime = static_cast<std::uint64_t>(mt.time_since_epoch().count());

  const fs::path root = parse::default_cache_dir();
  if (root.empty()) return {};
  return root / "text-w4a16" / (ckpt_path.stem().string() + "_w4g32_v5_" + std::to_string(ckpt_bytes) + ".bin");
}

bool try_load_w4_cache(const fs::path& path, std::byte* dst, std::size_t total, std::uint64_t ckpt_bytes,
                       std::uint64_t ckpt_mtime) {
  std::error_code ec;
  if (path.empty() || !fs::is_regular_file(path, ec)) return false;
  os::MappedFile mapped;
  try {
    mapped = os::MappedFile(path);
  } catch (...) {
    return false;
  }
  if (mapped.size() != sizeof(W4CacheHeader) + total) return false;
  W4CacheHeader hdr{};
  std::memcpy(&hdr, mapped.data(), sizeof(hdr));
  if (std::memcmp(hdr.magic, k_w4_magic, 8) != 0 || hdr.version != k_w4_version ||
      hdr.total_bytes != total || hdr.ckpt_bytes != ckpt_bytes || hdr.ckpt_mtime != ckpt_mtime)
    return false;

  const ByteSource src{mapped.data() + sizeof(hdr), total, &mapped, sizeof(hdr)};
  const bool was_warm = detail::source_uses_mmap(src);
  PinnedUploader loader("text_w4_cache");
  loader.read_host(dst, src);
  if (was_warm) detail::release_mapped_pages(mapped);
  return true;
}

void try_save_w4_cache(const fs::path& path, const std::byte* src, std::size_t total, std::uint64_t ckpt_bytes,
                       std::uint64_t ckpt_mtime) {
  if (path.empty()) return;
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  if (ec) return;
  quant::sweep_stale_temps(path.parent_path(), "text_w4");
  const auto sp = fs::space(path.parent_path(), ec);
  if (ec || sp.available < total + (std::size_t(6) << 30)) return;
  fs::path tmp = path;
  tmp += ".tmp." + std::to_string(os::process_id());
  std::FILE* fp = os::open_file_write(tmp);
  if (!fp) return;
  bool ok = false;
  try {
    W4CacheHeader hdr{};
    std::memcpy(hdr.magic, k_w4_magic, 8);
    hdr.version = k_w4_version, hdr.total_bytes = total, hdr.ckpt_bytes = ckpt_bytes, hdr.ckpt_mtime = ckpt_mtime;
    auto write_all = [&](const void* buf, std::size_t len) {
      const auto* ptr = static_cast<const std::byte*>(buf);
      while (len > 0) {
        const std::size_t chunk = std::min<std::size_t>(len, std::size_t(64) << 20);
        if (std::fwrite(ptr, 1, chunk, fp) != chunk) return false;
        ptr += chunk, len -= chunk;
      }
      return true;
    };
    ok = write_all(&hdr, sizeof(hdr)) && write_all(src, total) && std::fflush(fp) == 0;
    if (ok) os::sync_file(fp, tmp);
    ok = (std::fclose(fp) == 0) && ok;
    fp = nullptr;
    if (ok) os::atomic_replace(tmp, path, true);
  } catch (...) {
    ok = false;
  }
  if (fp) std::fclose(fp);
  if (!ok) fs::remove(tmp, ec);
}

struct AllocatedHost {
  Host host;
  std::vector<std::byte*> bases;
  std::size_t total = 0;
};

template <class WalkLayer>
AllocatedHost allocate_host(WeightPrecision precision, int v_pieces, WalkLayer&& walk_layer_fn,
                            bool allow_pageable = true, bool allow_pin = true) {
  const int total_pieces = v_pieces + layers;
  Placer sizing(std::vector<std::byte*>(total_pieces, nullptr));
  walk_vision(sizing, v_pieces);
  for (int layer = 0; layer < layers; ++layer) walk_layer_fn(sizing, v_pieces + layer);

  AllocatedHost out;
  out.host.precision = precision;
  out.host.vision_piece_count = v_pieces;
  std::vector<std::size_t> starts(total_pieces);
  for (int p = 0; p < total_pieces; ++p) {
    starts[p] = out.total;
    out.total += round_up(sizing.end(p), k_align);
    out.host.pieces.slot_bytes = std::max(out.host.pieces.slot_bytes, sizing.end(p));
  }

  const std::size_t pin_headroom = os::host_pin_headroom_bytes();
  if (allow_pageable) {
    out.host.region = Pinned::unpinned(out.total);
    if (allow_pin && should_pin_host(out.total)) {
      if (!out.host.region->pin(0, out.total, pin_headroom, "text_weights_unpinned")) {
        log("[tela:perf]", "event=text_weights_pin_fallback reason=pinned_alloc_failed impact=pageable_bounce");
      }
    } else if (allow_pin) {
      perf::state().note("text_weights_unpinned", "host_ram_budget_pageable");
      log("[tela:perf]", "event=text_weights_pin_fallback reason=host_ram_budget impact=pageable_bounce");
    }
    if (!out.host.is_pinned()) {
      log("text_weights", std::format("host=pageable gb={:.2f} slot_mb={:.1f} (using pinned bounce staging)",
                                        double(out.total) / 1e9, double(out.host.pieces.slot_bytes) / 1048576.0));
    }
  } else if (!allow_pin) {
    return out;
  } else if (should_pin_host(out.total)) {
    try {
      out.host.region = try_pin(out.total, pin_headroom);
      if (out.host.region && !out.host.region->is_pinned()) out.host.region.reset();
    } catch (const std::exception& ex) {
      perf::state().note("text_weights_unpinned", "pinned_alloc_failed_mmap");
      log("[tela:perf]", std::format("event=text_weights_pin_fallback reason=pinned_alloc_failed impact=mmap_stream err={}",
                                       ex.what()));
    }
  } else {
    perf::state().note("text_weights_unpinned", "host_ram_budget_mmap");
    log("[tela:perf]", "event=text_weights_pin_fallback reason=host_ram_budget impact=mmap_stream");
  }

  std::byte* const base = out.host.data();
  if (!base) return out;
  out.bases.resize(total_pieces);
  out.host.pieces.copies.resize(total_pieces);
  for (int p = 0; p < total_pieces; ++p) {
    out.bases[p] = base + starts[p];
    out.host.pieces.copies[p] = {{out.bases[p], 0, sizing.end(p)}};
  }
  return out;
}

std::vector<HostCopy> to_host_copies(const Safetensors& ckpt, const std::vector<Job>& jobs) {
  std::vector<HostCopy> out;
  out.reserve(jobs.size());
  for (const Job& job : jobs) out.push_back({job.to, ckpt.slice(job.from, job.bytes)});
  return out;
}

void write_embed_i8(const Safetensors& src, const detail::EmbedMeta& embed_meta, SafetensorsStreamWriter& writer,
                    bool release_pages) {
  const TensorView& ev = src.at("model.embed_tokens.weight");
  if (embed_meta.dtype == Dtype::i8) {
    writer.write_host(ev.data, ev.bytes);
    writer.write_host(embed_meta.scales.data(), embed_meta.scales.size() * sizeof(float));
  } else {
    constexpr std::size_t k_embed_chunk = 4096;
    const auto* src_bf16 = reinterpret_cast<const __nv_bfloat16*>(ev.data);
    std::vector<float> scales(embed_meta.vocab_rows);
    std::vector<std::int8_t> chunk(std::min(k_embed_chunk, embed_meta.vocab_rows) * hidden);
    for (std::size_t row0 = 0; row0 < embed_meta.vocab_rows; row0 += k_embed_chunk) {
      const std::size_t count = std::min(k_embed_chunk, embed_meta.vocab_rows - row0);
      run_parallel(k_pack_threads, count, [&](std::size_t i) {
        scales[row0 + i] = detail::quant_embed_int8(src_bf16 + (row0 + i) * hidden,
                                                    chunk.data() + i * hidden, hidden);
      });
      writer.write_host(chunk.data(), count * hidden);
    }
    writer.write_host(scales.data(), scales.size() * sizeof(float));
  }
  if (release_pages) {
    src.advise_dontneed(ev.data, ev.bytes);
    os::trim_working_set(std::size_t(256) << 20);
  }
}

void dequant_src_proj(const Safetensors& src, const std::string& name, int rows, int cols, std::uint8_t* d_stage,
                      float* d_scale, float* dst_f32, cudaStream_t stream, bool release_pages) {
  const TensorView& wv = src.at(name + ".weight");
  if (wv.shape.size() != 2 || wv.shape[0] != rows || wv.shape[1] != cols)
    throw std::runtime_error(src.path().string() + ": unexpected shape for " + name + ".weight");
  if (wv.dtype == Dtype::i8) {
    const TensorView& sv = expect_tensor(src, name + ".weight_scale", Dtype::f32, {rows, 1});
    CUDA_CHECK(cudaMemcpyAsync(d_stage, wv.data, wv.bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_scale, sv.data, sv.bytes, cudaMemcpyHostToDevice, stream));
    linear::int8::dequantize_weight({.codes = d_stage, .scale = d_scale, .rows = rows, .cols = cols}, dst_f32, stream);
    if (release_pages) {
      src.advise_dontneed(wv.data, wv.bytes);
      src.advise_dontneed(sv.data, sv.bytes);
      os::trim_working_set(std::size_t(256) << 20);
    }
  } else if (wv.dtype == Dtype::bf16) {
    CUDA_CHECK(cudaMemcpyAsync(d_stage, wv.data, wv.bytes, cudaMemcpyHostToDevice, stream));
    vision_ops::widen_bf16(reinterpret_cast<const __nv_bfloat16*>(d_stage), dst_f32, std::size_t(rows) * cols, stream);
    if (release_pages) {
      src.advise_dontneed(wv.data, wv.bytes);
      os::trim_working_set(std::size_t(256) << 20);
    }
  } else {
    throw std::runtime_error(src.path().string() + ": unsupported dtype " + std::string(dtype_name(wv.dtype)) +
                             " for " + name + ".weight (expected I8 or BF16)");
  }
}

Host load_comfy_nvfp4(const Safetensors& checkpoint, WeightPrecision precision, bool allow_pin) {
  const auto t0 = std::chrono::steady_clock::now();
  bool has_pre_scale = false;
  for (int layer = 0; layer < layers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    for (const char* unexpected : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                   "mlp.gate_proj", "mlp.up_proj"}) {
      if (checkpoint.has(p + unexpected + ".pre_quant_scale")) {
        throw std::runtime_error(checkpoint.path().string() + ": unsupported pre_quant_scale on " + p + unexpected);
      }
    }
    has_pre_scale = has_pre_scale || checkpoint.has(p + "self_attn.o_proj.pre_quant_scale") ||
                    checkpoint.has(p + "mlp.down_proj.pre_quant_scale");
  }

  AllocatedHost alloc = allocate_host(
      precision, k_vision_pieces_w4,
      [has_pre_scale](Placer& p, int slot) { walk_layer_nvfp4(p, slot, "", 0, true, has_pre_scale); }, true, allow_pin);
  alloc.host.nvfp4_hadamard = 0;
  alloc.host.nvfp4_scales_packed = true;
  alloc.host.nvfp4_has_pre_scale = has_pre_scale;

  Placer vision_loading(alloc.bases, &checkpoint);
  walk_vision(vision_loading, k_vision_pieces_w4);
  std::vector<HostCopy> copies = to_host_copies(checkpoint, vision_loading.jobs());

  std::vector<ComfyCodeSlice> code_slices;
  std::vector<ComfyScaleJob> scale_jobs;
  std::vector<PreScaleJob> pre_scale_jobs;
  scale_jobs.reserve(std::size_t(layers) * 7);
  if (has_pre_scale) pre_scale_jobs.reserve(std::size_t(layers) * 2);

  constexpr int q = q_heads * head_dim, kv = kv_heads * head_dim;
  constexpr std::size_t k_code_chunk_bytes = std::size_t(4) << 20;

  auto queue_norm = [&](const __nv_bfloat16* dst_ptr, const std::string& name, int count) {
    const TensorView& tv = expect_tensor(checkpoint, name, Dtype::bf16, {count});
    copies.push_back({const_cast<__nv_bfloat16*>(dst_ptr), checkpoint.slice(tv.data, tv.bytes)});
  };

  struct SplitSpec {
    const char* suffix;
    int row_offset;
    int rows;
  };
  auto queue_group = [&](const std::string& prefix, linear::Weight& dst, std::initializer_list<SplitSpec> splits) {
    float s2_common = 0.0f;
    std::array<float, 3> s2_vals{};
    std::size_t idx = 0;
    for (const SplitSpec& sp : splits) {
      const float s2 = read_scalar_f32(checkpoint, prefix + sp.suffix + ".weight_scale_2");
      s2_vals[idx++] = s2;
      s2_common = std::max(s2_common, s2);
    }
    *dst.scale = s2_common;
    idx = 0;
    for (const SplitSpec& sp : splits) {
      const std::string base = prefix + sp.suffix;
      const TensorView& wv = expect_tensor(checkpoint, base + ".weight", Dtype::u8, {sp.rows, dst.cols / 2});
      const TensorView& sv = expect_tensor(checkpoint, base + ".weight_scale", Dtype::f8_e4m3,
                                           {sp.rows, dst.cols / linear::nvfp4::k_block_elems});
      const auto* src_u8 = reinterpret_cast<const std::uint8_t*>(wv.data);
      auto* dst_u8 = static_cast<std::uint8_t*>(dst.codes) + std::size_t(sp.row_offset) * (dst.cols / 2);
      for (std::size_t off = 0; off < wv.bytes; off += k_code_chunk_bytes) {
        code_slices.push_back({src_u8 + off, dst_u8 + off, std::min(k_code_chunk_bytes, wv.bytes - off)});
      }
      const float s2 = s2_vals[idx++];
      const float ratio = (s2 == s2_common || s2_common <= 0.0f) ? 1.0f : (s2 / s2_common);
      scale_jobs.push_back({reinterpret_cast<const std::uint8_t*>(sv.data),
                            reinterpret_cast<std::uint32_t*>(const_cast<std::uint8_t*>(dst.block_scale)), sp.rows,
                            dst.cols, sp.row_offset, dst.rows, ratio});
    }
  };

  for (int layer = 0; layer < layers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    LayerNvfp4 l = layer_nvfp4_at(alloc.bases[k_vision_pieces_w4 + layer], 0, true, has_pre_scale);
    queue_norm(l.ln1, p + "input_layernorm.weight", hidden);
    queue_norm(l.ln2, p + "post_attention_layernorm.weight", hidden);
    queue_norm(l.q_norm, p + "self_attn.q_norm.weight", head_dim);
    queue_norm(l.k_norm, p + "self_attn.k_norm.weight", head_dim);
    queue_group(p, l.qkv, {{"self_attn.q_proj", 0, q}, {"self_attn.k_proj", q, kv}, {"self_attn.v_proj", q + kv, kv}});
    queue_group(p, l.o, {{"self_attn.o_proj", 0, hidden}});
    queue_group(p, l.gate_up, {{"mlp.gate_proj", 0, ffn}, {"mlp.up_proj", ffn, ffn}});
    queue_group(p, l.down, {{"mlp.down_proj", 0, hidden}});
    if (has_pre_scale) {
      auto queue_pre = [&](const std::string& name, const __nv_bfloat16* dst_ptr, int cols) {
        const __nv_bfloat16* src_ptr = nullptr;
        if (checkpoint.has(name)) {
          const TensorView& tv = expect_tensor(checkpoint, name, Dtype::bf16, {cols});
          src_ptr = reinterpret_cast<const __nv_bfloat16*>(tv.data);
        }
        pre_scale_jobs.push_back({src_ptr, const_cast<__nv_bfloat16*>(dst_ptr), cols});
      };
      queue_pre(p + "self_attn.o_proj.pre_quant_scale", l.o.smooth_scale, q);
      queue_pre(p + "mlp.down_proj.pre_quant_scale", l.down.smooth_scale, ffn);
    }
  }

  PinnedUploader loader("text_nvfp4_comfy_load");
  loader.read_host_batch(copies);
  run_parallel(k_pack_threads, code_slices.size(), [&](std::size_t i) {
    detail::swap_fp4_nibbles(code_slices[i].src, code_slices[i].dst, code_slices[i].bytes);
  });
  run_parallel(k_pack_threads, scale_jobs.size(), [&](std::size_t i) {
    const ComfyScaleJob& j = scale_jobs[i];
    detail::repack_swizzled_nvfp4_scales(j.src_swizzled, j.dst_packed, j.src_rows, j.cols, j.dst_row_offset,
                                         j.dst_total_rows, j.scale_ratio);
  });
  run_parallel(k_pack_threads, pre_scale_jobs.size(), [&](std::size_t i) {
    const PreScaleJob& j = pre_scale_jobs[i];
    if (j.src) {
      detail::invert_pre_quant_scale(j.src, j.dst, j.cols);
    } else {
      const __nv_bfloat16 one = detail::f32_to_bf16(1.0f);
      std::fill(j.dst, j.dst + j.cols, one);
    }
  });
  detail::release_mapped_pages(checkpoint.mapped());

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("text_nvfp4", std::format("layout=comfy_awq host={} gb={:.2f} slot_mb={:.1f} pre_scale={} load_s={:.2f}",
                                alloc.host.is_pinned() ? "pinned" : "pageable", double(alloc.total) / 1e9,
                                double(alloc.host.pieces.slot_bytes) / 1048576.0, has_pre_scale ? "yes" : "no", sec));
  return std::move(alloc.host);
}

}

namespace detail {

EmbedMeta read_embed_meta(const Safetensors& checkpoint) {
  const TensorView& tv = checkpoint.at("model.embed_tokens.weight");
  if ((tv.dtype != Dtype::bf16 && tv.dtype != Dtype::i8) || tv.shape.size() != 2 || tv.shape[1] != hidden) {
    throw std::runtime_error("text encoder: model.embed_tokens.weight must be BF16 or I8 [*, " +
                             std::to_string(hidden) + "], got " + std::string(dtype_name(tv.dtype)));
  }
  const auto off = checkpoint.mapped().offset_of(tv.data, tv.bytes);
  if (!off) throw std::runtime_error("text encoder: model.embed_tokens.weight not backed by checkpoint file");
  EmbedMeta out;
  out.dtype = tv.dtype;
  out.offset_bytes = *off;
  out.vocab_rows = static_cast<std::size_t>(tv.shape[0]);
  if (tv.dtype == Dtype::i8) {
    const TensorView& sv = checkpoint.at("model.embed_tokens.weight_scale");
    const bool is_scalar = sv.bytes == sizeof(float) &&
                           (sv.shape.empty() || (sv.shape.size() == 1 && sv.shape[0] == 1) ||
                            (sv.shape.size() == 2 && sv.shape[0] == 1 && sv.shape[1] == 1));
    const bool is_per_row = (sv.shape.size() == 1 && static_cast<std::size_t>(sv.shape[0]) == out.vocab_rows) ||
                            (sv.shape.size() == 2 && static_cast<std::size_t>(sv.shape[0]) == out.vocab_rows &&
                             sv.shape[1] == 1);
    if (sv.dtype != Dtype::f32 || (!is_scalar && !is_per_row)) {
      throw std::runtime_error("text encoder: model.embed_tokens.weight_scale must be scalar or per-row F32 [" +
                               std::to_string(out.vocab_rows) + "] / [" + std::to_string(out.vocab_rows) + ", 1]");
    }
    if (is_scalar) {
      float s = 0.0f;
      std::memcpy(&s, sv.data, sizeof(s));
      out.scales.assign(out.vocab_rows, s);
    } else {
      out.scales.resize(out.vocab_rows);
      std::memcpy(out.scales.data(), sv.data, out.vocab_rows * sizeof(float));
    }
  }
  return out;
}

float quant_embed_int8(const __nv_bfloat16* src, std::int8_t* dst, int cols) {
  float max_abs = 0.0f;
  for (int c = 0; c < cols; ++c) max_abs = std::max(max_abs, std::fabs(bf16_to_f32(src[c])));
  if (!(max_abs > 0.0f)) {
    std::memset(dst, 0, static_cast<std::size_t>(cols));
    return 1.0f;
  }
  const float scale = max_abs / 127.0f;
  const float inv_scale = 127.0f / max_abs;
  for (int c = 0; c < cols; ++c) {
    const int q = std::clamp(static_cast<int>(std::lrintf(bf16_to_f32(src[c]) * inv_scale)), -127, 127);
    dst[c] = static_cast<std::int8_t>(q);
  }
  return scale;
}

void dequant_embed_int8(const std::int8_t* src, float scale, __nv_bfloat16* dst, int cols) {
  for (int c = 0; c < cols; ++c) dst[c] = f32_to_bf16(static_cast<float>(src[c]) * scale);
}

bool is_comfy_nvfp4_checkpoint(const Safetensors& checkpoint) {
  return !is_native_nvfp4_checkpoint(checkpoint) &&
         quant::has_quant_blocks(checkpoint, quant::Format::nvfp4, "model.layers.0.self_attn.q_proj", k_empty_root);
}

void swap_fp4_nibbles(const std::uint8_t* src, std::uint8_t* dst, std::size_t bytes) {
  std::size_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    std::uint64_t w = 0;
    std::memcpy(&w, src + i, sizeof(w));
    w = ((w & 0x0F0F0F0F0F0F0F0Full) << 4) | ((w & 0xF0F0F0F0F0F0F0F0ull) >> 4);
    std::memcpy(dst + i, &w, sizeof(w));
  }
  for (; i < bytes; ++i) dst[i] = static_cast<std::uint8_t>((src[i] >> 4) | (src[i] << 4));
}

void repack_swizzled_nvfp4_scales(const std::uint8_t* src_swizzled, std::uint32_t* dst_packed_k64n,
                                  int src_rows, int cols, int dst_row_offset, int dst_total_rows, float scale_ratio) {
  if (src_rows <= 0 || cols <= 0 || (cols % linear::nvfp4::k_mma_k) != 0 || dst_row_offset < 0 ||
      dst_row_offset + src_rows > dst_total_rows) {
    throw std::invalid_argument("repack_swizzled_nvfp4_scales: invalid shape or offset");
  }
  const int k64 = cols / linear::nvfp4::k_mma_k;
  const int row_blocks = (src_rows + 127) / 128;
  const bool rescale = (scale_ratio != 1.0f);
  auto transform_word = [&](std::uint32_t word) -> std::uint32_t {
    if (!rescale) return word;
    std::uint32_t out = 0;
    for (int j = 0; j < 4; ++j) {
      const auto sf = static_cast<std::uint8_t>((word >> (8 * j)) & 0xFFu);
      const std::uint8_t ns = linear::nvfp4::encode_ue4m3(linear::nvfp4::decode_ue4m3(sf) * scale_ratio);
      out |= static_cast<std::uint32_t>(ns) << (8 * j);
    }
    return out;
  };
  for (int rb = 0; rb < row_blocks; ++rb) {
    const int r_base = rb * 128;
    for (int k4 = 0; k4 < k64; ++k4) {
      const auto* tile = reinterpret_cast<const std::byte*>(src_swizzled) + (std::size_t(rb) * k64 + k4) * 512;
      std::uint32_t* dst_col = dst_packed_k64n + std::size_t(k4) * dst_total_rows + dst_row_offset + r_base;
      for (int r32 = 0; r32 < 32; ++r32) {
        std::uint32_t words[4];
        std::memcpy(words, tile + std::size_t(r32) * 16, sizeof(words));
        for (int g = 0; g < 4; ++g) {
          const int local_r = g * 32 + r32;
          if (r_base + local_r < src_rows) dst_col[local_r] = transform_word(words[g]);
        }
      }
    }
  }
}

void invert_pre_quant_scale(const __nv_bfloat16* src_pre_scale, __nv_bfloat16* dst_smooth_scale, int cols) {
  for (int c = 0; c < cols; ++c) {
    const float p = bf16_to_f32(src_pre_scale[c]);
    dst_smooth_scale[c] = f32_to_bf16(p != 0.0f ? (1.0f / p) : std::numeric_limits<float>::infinity());
  }
}

}

bool is_qwen3vl_checkpoint(const Safetensors& checkpoint) {
  return checkpoint.has("model.embed_tokens.weight") && checkpoint.has("model.layers.0.input_layernorm.weight") &&
         checkpoint.has("visual.patch_embed.proj.weight");
}

bool is_w4a8_checkpoint(const Safetensors& checkpoint) {
  return checkpoint.has("model.layers.0.self_attn.qkv_proj.q_weight") &&
         checkpoint.has("model.layers.0.self_attn.qkv_proj.w_scale");
}

bool is_nvfp4_checkpoint(const Safetensors& checkpoint) {
  return is_native_nvfp4_checkpoint(checkpoint) || detail::is_comfy_nvfp4_checkpoint(checkpoint);
}

std::size_t layer_slot_bytes(WeightPrecision precision, int w4a8_group_size, int w4a8_rank, bool w4a8_has_smooth,
                             bool nvfp4_has_pre_scale) {
  Placer sizing({nullptr});
  if (precision == WeightPrecision::int4) walk_layer_w4(sizing, 0, "");
  else if (precision == WeightPrecision::w4a8) walk_layer_w4a8(sizing, 0, "", w4a8_group_size, w4a8_rank, w4a8_has_smooth);
  else if (is_nvfp4_precision(precision)) walk_layer_nvfp4(sizing, 0, "", 0, true, nvfp4_has_pre_scale);
  else walk_layer(sizing, 0, "");
  return sizing.end(0);
}

Layer layer_at(const std::byte* slot) {
  Placer view({const_cast<std::byte*>(slot)});
  return walk_layer(view, 0, "");
}

LayerW4 layer_w4_at(const std::byte* slot) {
  Placer view({const_cast<std::byte*>(slot)});
  return walk_layer_w4(view, 0, "");
}

LayerW4A8 layer_w4a8_at(const std::byte* slot, int group_size, int rank, bool has_smooth, bool) {
  Placer view({const_cast<std::byte*>(slot)});
  return walk_layer_w4a8(view, 0, "", group_size, rank, has_smooth);
}

LayerNvfp4 layer_nvfp4_at(const std::byte* slot, int hadamard, bool scales_packed, bool has_pre_scale) {
  Placer view({const_cast<std::byte*>(slot)});
  return walk_layer_nvfp4(view, 0, "", hadamard, scales_packed, has_pre_scale);
}

Vision vision_at(std::span<const std::byte* const> slot_ptrs) {
  const int n = int(slot_ptrs.size());
  if (n != vision_pieces && n != k_vision_pieces_w4)
    throw std::invalid_argument("vision_at: expected 3 or 5 vision pieces, got " + std::to_string(n));
  std::vector<std::byte*> bases(n);
  for (int i = 0; i < n; ++i) bases[i] = const_cast<std::byte*>(slot_ptrs[i]);
  Placer view(std::move(bases));
  return walk_vision(view, n);
}

Vision vision_at(const std::byte* v0, const std::byte* v1, const std::byte* v2) {
  const std::byte* const ptrs[3] = {v0, v1, v2};
  return vision_at(ptrs);
}

Host load(const Safetensors& checkpoint, bool allow_pin) {
  AllocatedHost alloc = allocate_host(
      WeightPrecision::int8, vision_pieces, [](Placer& p, int slot) { walk_layer(p, slot, ""); }, false, allow_pin);
  if (!alloc.host.is_pinned()) {
    Placer view(std::vector<std::byte*>(vision_pieces + layers, nullptr), &checkpoint);
    walk_vision(view, vision_pieces);
    for (int layer = 0; layer < layers; ++layer)
      walk_layer(view, vision_pieces + layer, "model.layers." + std::to_string(layer) + ".");
    alloc.host.pieces.copies = view.take_copies();
    log("text_weights", std::format("host=mmap gb={:.2f} slot_mb={:.1f} pieces={}",
                                      double(alloc.total) / 1e9, double(alloc.host.pieces.slot_bytes) / 1048576.0,
                                      alloc.host.pieces.copies.size()));
    return std::move(alloc.host);
  }

  Placer loading(alloc.bases, &checkpoint);
  walk_vision(loading, vision_pieces);
  for (int layer = 0; layer < layers; ++layer)
    walk_layer(loading, vision_pieces + layer, "model.layers." + std::to_string(layer) + ".");

  const std::vector<HostCopy> copies = to_host_copies(checkpoint, loading.jobs());
  const bool used_mmap = std::any_of(copies.begin(), copies.end(),
                                     [](const HostCopy& c) { return detail::source_uses_mmap(c.src); });
  PinnedUploader loader("text_load");
  loader.read_host_batch(copies);
  if (used_mmap) detail::release_mapped_pages(checkpoint.mapped());
  return std::move(alloc.host);
}

Host load_w4(const Safetensors& checkpoint, const fs::path& checkpoint_path) {
  const auto t0 = std::chrono::steady_clock::now();
  AllocatedHost alloc =
      allocate_host(WeightPrecision::int4, k_vision_pieces_w4, [](Placer& p, int slot) { walk_layer_w4(p, slot, ""); });

  std::uint64_t ckpt_bytes = 0, ckpt_mtime = 0;
  const fs::path cache = w4_cache_path(checkpoint_path, ckpt_bytes, ckpt_mtime);
  const bool hit = try_load_w4_cache(cache, alloc.host.data(), alloc.total, ckpt_bytes, ckpt_mtime);
  if (!hit) {
    Placer loading(alloc.bases, &checkpoint);
    std::vector<W4Job> w4_jobs;
    w4_jobs.reserve(std::size_t(layers) * 7);
    walk_vision(loading, k_vision_pieces_w4);
    for (int layer = 0; layer < layers; ++layer)
      walk_layer_w4(loading, k_vision_pieces_w4 + layer, "model.layers." + std::to_string(layer) + ".", &w4_jobs);

    struct Slice {
      const W4Job* job;
      int row_begin, row_end;
    };
    std::vector<Slice> slices;
    for (const W4Job& j : w4_jobs)
      for (int r = 0; r < j.rows; r += 1024) slices.push_back({&j, r, std::min(j.rows, r + 1024)});

    const std::vector<HostCopy> copies = to_host_copies(checkpoint, loading.jobs());
    PinnedUploader loader("text_w4_pack");
    loader.read_host_batch(copies);
    run_parallel(k_pack_threads, slices.size(),
                 [&](std::size_t i) { pack_w4_rows(*slices[i].job, slices[i].row_begin, slices[i].row_end); });
    detail::release_mapped_pages(checkpoint.mapped());
    try_save_w4_cache(cache, alloc.host.data(), alloc.total, ckpt_bytes, ckpt_mtime);
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("text_w4", std::format("mode={} fmt=w4g32 host={} gb={:.2f} slot_mb={:.1f} load_s={:.2f} cache={}",
                               hit ? "cache_hit" : "packed", alloc.host.is_pinned() ? "pinned" : "pageable",
                               double(alloc.total) / 1e9, double(alloc.host.pieces.slot_bytes) / 1048576.0, sec,
                               cache.empty() ? "off" : cache.filename().string()));
  return std::move(alloc.host);
}

Host load_w4a8(const Safetensors& checkpoint, bool allow_pin) {
  const auto t0 = std::chrono::steady_clock::now();
  const W4A8ShapeInfo info = inspect_w4a8_shapes(checkpoint);
  AllocatedHost alloc = allocate_host(
      WeightPrecision::w4a8, k_vision_pieces_w4,
      [&](Placer& p, int slot) { walk_layer_w4a8(p, slot, "", info.group_size, info.rank, info.has_smooth); }, false,
      allow_pin);
  alloc.host.w4a8_group_size = info.group_size;
  alloc.host.w4a8_rank = info.rank;
  alloc.host.w4a8_has_smooth = info.has_smooth;

  if (!alloc.host.is_pinned()) {
    alloc.host.w4a8_weights_prepared = false;
    Placer view(std::vector<std::byte*>(k_vision_pieces_w4 + layers, nullptr), &checkpoint);
    walk_vision(view, k_vision_pieces_w4);
    for (int layer = 0; layer < layers; ++layer)
      walk_layer_w4a8(view, k_vision_pieces_w4 + layer, "model.layers." + std::to_string(layer) + ".", info.group_size,
                      info.rank, info.has_smooth);
    alloc.host.pieces.copies = view.take_copies();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    log("text_w4a8", std::format("host=mmap g={} r={} smooth={} gb={:.2f} slot_mb={:.1f} load_s={:.2f}",
                                 info.group_size, info.rank, info.has_smooth ? "on" : "off", double(alloc.total) / 1e9,
                                 double(alloc.host.pieces.slot_bytes) / 1048576.0, sec));
    return std::move(alloc.host);
  }

  alloc.host.w4a8_weights_prepared = true;
  Placer loading(alloc.bases, &checkpoint);
  std::vector<W4A8PrepJob> prep_jobs;
  prep_jobs.reserve(std::size_t(layers) * 4);
  walk_vision(loading, k_vision_pieces_w4);
  for (int layer = 0; layer < layers; ++layer)
    walk_layer_w4a8(loading, k_vision_pieces_w4 + layer, "model.layers." + std::to_string(layer) + ".", info.group_size,
                    info.rank, info.has_smooth, &prep_jobs);

  const std::vector<HostCopy> copies = to_host_copies(checkpoint, loading.jobs());
  const bool used_mmap = std::any_of(copies.begin(), copies.end(),
                                     [](const HostCopy& c) { return detail::source_uses_mmap(c.src); });
  PinnedUploader loader("text_w4a8_load");
  loader.read_host_batch(copies);
  run_parallel(k_pack_threads, prep_jobs.size(), [&](std::size_t i) { run_w4a8_prep_job(prep_jobs[i]); });
  if (used_mmap) detail::release_mapped_pages(checkpoint.mapped());

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("text_w4a8", std::format("host=pinned g={} r={} smooth={} gb={:.2f} slot_mb={:.1f} load_s={:.2f}",
                               info.group_size, info.rank, info.has_smooth ? "on" : "off", double(alloc.total) / 1e9,
                               double(alloc.host.pieces.slot_bytes) / 1048576.0, sec));
  return std::move(alloc.host);
}

void export_w4a8(const fs::path& checkpoint, const fs::path& out_path, cudaStream_t stream,
                 const W4A8ExportOptions& opts) {
  const auto t0 = std::chrono::steady_clock::now();
  const Safetensors file(checkpoint);
  if (!is_qwen3vl_checkpoint(file))
    throw std::runtime_error(checkpoint.string() + ": not a Qwen3-VL 32B checkpoint");
  if (is_w4a8_checkpoint(file) || is_nvfp4_checkpoint(file))
    throw std::runtime_error(checkpoint.string() + ": checkpoint is already quantized");
  if (opts.group_size != 64 && opts.group_size != 128 && opts.group_size != 256)
    throw std::runtime_error("text_w4a8 export: unsupported group_size " + std::to_string(opts.group_size));
  if (opts.rank < 0 || opts.rank > linear::int4::max_rank || (opts.rank % 8) != 0)
    throw std::runtime_error("text_w4a8 export: rank must be 0..64 and multiple of 8");

  std::optional<Safetensors> act_file;
  fs::path act_path = opts.act_scales;
  if (opts.use_smooth) {
    if (act_path.empty()) {
      try {
        act_path = quant::resolve_act_scales({}, checkpoint,
                                             {.primary_filename = "qwen3vl-act-scales.safetensors",
                                              .fallback_filename = {},
                                              .model_label = "Qwen3-VL"},
                                             nullptr);
      } catch (const std::exception&) {
        act_path.clear();
      }
    }
    if (!act_path.empty()) act_file.emplace(act_path);
  }
  const bool has_smooth = act_file.has_value();

  std::unordered_map<std::string, model::hessian::LoadedEntry> hess_entries;
  if (!opts.hessians_dir.empty()) {
    for (auto& e : model::hessian::read_manifest(opts.hessians_dir)) hess_entries.emplace(e.name, std::move(e));
  }
  const bool use_hess = !hess_entries.empty();

  std::vector<std::string> visual_names;
  for (const std::string& name : file.names()) {
    if (name.starts_with("visual.")) visual_names.push_back(name);
  }
  std::sort(visual_names.begin(), visual_names.end());

  const detail::EmbedMeta embed_meta = detail::read_embed_meta(file);
  const auto vocab_rows = static_cast<std::int64_t>(embed_meta.vocab_rows);

  std::vector<TensorSpec> specs;
  specs.reserve(visual_names.size() + 2 + std::size_t(layers) * (4 + 4 * 5));
  for (const std::string& name : visual_names) {
    const TensorView& v = file.at(name);
    specs.push_back({name, dtype_name(v.dtype), v.shape, v.bytes});
  }
  specs.push_back({"model.embed_tokens.weight", "I8", {vocab_rows, hidden}, std::uint64_t(vocab_rows) * hidden});
  specs.push_back(
      {"model.embed_tokens.weight_scale", "F32", {vocab_rows, 1}, std::uint64_t(vocab_rows) * sizeof(float)});

  for (int layer = 0; layer < layers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    for (const char* norm_name : k_lm_norm_suffixes) {
      const TensorView& nv = file.at(p + norm_name);
      specs.push_back({p + norm_name, dtype_name(nv.dtype), nv.shape, nv.bytes});
    }
    for (const FusedProjSpec& sp : k_fused_projs) {
      const std::string base = p + sp.suffix;
      specs.push_back({base + ".q_weight", "U8", {sp.rows, sp.cols / 2}, std::uint64_t(sp.rows) * (sp.cols / 2)});
      specs.push_back({base + ".w_scale", "F16", {sp.rows, sp.cols / opts.group_size},
                       std::uint64_t(sp.rows) * (sp.cols / opts.group_size) * sizeof(__half)});
      if (opts.rank > 0) {
        specs.push_back({base + ".lora_up", "BF16", {sp.rows, opts.rank},
                         std::uint64_t(sp.rows) * opts.rank * sizeof(__nv_bfloat16)});
        specs.push_back({base + ".lora_down", "BF16", {opts.rank, sp.cols},
                         std::uint64_t(opts.rank) * sp.cols * sizeof(__nv_bfloat16)});
      }
      if (has_smooth) {
        specs.push_back({base + ".smooth_scale", "BF16", {sp.cols}, std::uint64_t(sp.cols) * sizeof(__nv_bfloat16)});
      }
    }
  }

  std::vector<std::pair<std::string, std::string>> meta = {
      {"format", "tela_qwen3vl_w4a8_v1"},
      {"group_size", std::to_string(opts.group_size)},
      {"rank", std::to_string(opts.rank)},
      {"hadamard", "walsh"},
      {"smooth", has_smooth ? "true" : "false"},
      {"smooth_alpha", std::format("{:.3g}", opts.smooth_alpha)},
      {"embed_dtype", "I8"},
      {"vision_dtype", "BF16"},
      {"calibrator", use_hess ? "native_full_hessian_gptq"
                              : (has_smooth ? (opts.diag_gptq && opts.group_size == 256 ? "native_hsvd_diag_gptq"
                                                                                        : "native_hsvd_clip")
                                            : "native_data_free_clip")},
  };
  if (has_smooth) meta.emplace_back("act_scales", act_path.filename().string());
  if (const auto it = file.metadata().find("minimax_h3_te"); it != file.metadata().end())
    meta.emplace_back("minimax_h3_te", it->second);

  SafetensorsStreamWriter writer(out_path, specs, meta);

  for (const std::string& name : visual_names) {
    const TensorView& v = file.at(name);
    writer.write_host(v.data, v.bytes);
  }
  write_embed_i8(file, embed_meta, writer, false);

  constexpr int k_max_rows = 2 * ffn;
  constexpr int k_max_cols = ffn;
  constexpr std::size_t k_max_elems = std::size_t(2 * ffn) * hidden;
  std::size_t max_out_bytes = 0;
  for (const FusedProjSpec& sp : k_fused_projs)
    max_out_bytes = std::max(max_out_bytes, linear::int4::weight_bytes(sp.rows, sp.cols, opts.rank, opts.group_size));

  linear::int4::CalibrateOptions cal_opts{
      .rank = opts.rank,
      .boundary_rank = opts.rank,
      .boundary_blocks = 0,
      .group_size = opts.group_size,
      .gamma = has_smooth ? opts.gamma : 0.0f,
      .iters = opts.iters,
      .damping = opts.damping,
      .clip_w = opts.clip_w,
      .diag_gptq = opts.diag_gptq,
      .alpha = opts.smooth_alpha,
  };
  linear::int4::Calibrator calibrator(k_max_rows, k_max_cols, opts.rank, cal_opts);

  std::unique_ptr<linear::hessian_gptq::Engine> hess_eng_small;
  int max_hess_k = 0;
  for (const auto& [name, entry] : hess_entries) {
    if (entry.dim <= q_heads * head_dim) max_hess_k = std::max(max_hess_k, entry.dim);
  }
  if (use_hess && max_hess_k > 0) {
    hess_eng_small = std::make_unique<linear::hessian_gptq::Engine>(2 * ffn, max_hess_k, std::max(opts.rank, 8));
  }

  Arena scratch;
  float* d_w_fp32 = nullptr;
  std::uint8_t* d_stage = nullptr;
  float* d_i8_scale = nullptr;
  __nv_bfloat16* d_x_rms = nullptr;
  std::byte* d_out = nullptr;
  float* d_tri_f32 = nullptr;
  double* d_h_f64 = nullptr;

  auto layout_scratch = [&](Bump& b) {
    d_w_fp32 = b.alloc<float>(k_max_elems);
    d_stage = b.alloc<std::uint8_t>(std::size_t(ffn) * hidden * sizeof(__nv_bfloat16));
    d_i8_scale = b.alloc<float>(k_max_rows);
    d_x_rms = b.alloc<__nv_bfloat16>(k_max_cols);
    d_out = b.alloc<std::byte>(max_out_bytes);
    if (use_hess && max_hess_k > 0) {
      d_tri_f32 = b.alloc<float>(model::hessian::upper_tri_elems(max_hess_k));
      d_h_f64 = b.alloc<double>(std::size_t(max_hess_k) * max_hess_k);
    }
  };
  Bump measure = Bump::measure();
  layout_scratch(measure);
  scratch.resize(measure.bytes());
  Bump bump = Bump::over(scratch.at(0), scratch.capacity());
  layout_scratch(bump);

  auto dequant_part = [&](const std::string& name, int rows, int cols, int row_off) {
    dequant_src_proj(file, name, rows, cols, d_stage, d_i8_scale, d_w_fp32 + std::size_t(row_off) * cols, stream,
                     false);
  };

  constexpr int q_rows = q_heads * head_dim;
  constexpr int kv_rows = kv_heads * head_dim;

  for (int layer = 0; layer < layers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    for (const char* norm_name : k_lm_norm_suffixes) {
      const TensorView& nv = file.at(p + norm_name);
      writer.write_host(nv.data, nv.bytes);
    }

    for (int pi = 0; pi < 4; ++pi) {
      const FusedProjSpec& sp = k_fused_projs[pi];
      const std::string base = p + sp.suffix;
      if (pi == 0) {
        dequant_part(p + "self_attn.q_proj", q_rows, hidden, 0);
        dequant_part(p + "self_attn.k_proj", kv_rows, hidden, q_rows);
        dequant_part(p + "self_attn.v_proj", kv_rows, hidden, q_rows + kv_rows);
      } else if (pi == 1) {
        dequant_part(p + "self_attn.o_proj", hidden, q_rows, 0);
      } else if (pi == 2) {
        dequant_part(p + "mlp.gate_proj", ffn, hidden, 0);
        dequant_part(p + "mlp.up_proj", ffn, hidden, ffn);
      } else {
        dequant_part(p + "mlp.down_proj", hidden, ffn, 0);
      }

      const __nv_bfloat16* x_rms_ptr = nullptr;
      if (has_smooth) {
        const TensorView& av = expect_tensor(*act_file, base, Dtype::bf16, {sp.cols});
        CUDA_CHECK(cudaMemcpyAsync(d_x_rms, av.data, av.bytes, cudaMemcpyHostToDevice, stream));
        x_rms_ptr = d_x_rms;
      }

      const auto hit = hess_entries.find(base);
      if (hit != hess_entries.end() && hess_eng_small && has_smooth && sp.cols <= max_hess_k) {
        const std::vector<float> tri = model::hessian::load_upper_tri(opts.hessians_dir, hit->second);
        CUDA_CHECK(cudaMemcpyAsync(d_tri_f32, tri.data(), tri.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        model::hessian::unpack_upper_tri_f64_dev(d_tri_f32, d_h_f64, sp.cols, stream);
        const linear::hessian_gptq::Int4Config hcfg{
            .rank = opts.rank,
            .group_size = opts.group_size,
            .outer_iters = opts.iters,
            .damping = opts.damping,
            .smooth_alpha = opts.smooth_alpha,
            .compute_baseline = false,
        };
        const auto res = hess_eng_small->calibrate_int4_layer(d_w_fp32, x_rms_ptr, d_h_f64, sp.rows, sp.cols, hcfg, stream);
        writer.write_host(res.q_weight.data(), res.q_weight.size());
        writer.write_host(res.w_scale.data(), res.w_scale.size() * sizeof(__half));
        if (opts.rank > 0) {
          writer.write_host(res.lora_up.data(), res.lora_up.size() * sizeof(__nv_bfloat16));
          writer.write_host(res.lora_down.data(), res.lora_down.size() * sizeof(__nv_bfloat16));
        }
        writer.write_host(res.smooth_scale.data(), res.smooth_scale.size() * sizeof(__nv_bfloat16));
      } else {
        linear::Weight out_w = linear::int4::place_weight(d_out, sp.rows, sp.cols, opts.rank, opts.group_size);
        if (!has_smooth) out_w.smooth_scale = nullptr;
        const auto raw = calibrator.calibrate_layer(d_w_fp32, x_rms_ptr, sp.rows, sp.cols, layer * 4 + pi, out_w, stream);
        writer.write_dev(raw.q_weight, std::size_t(sp.rows) * (sp.cols / 2), stream);
        writer.write_dev(raw.w_scale_nk, std::size_t(sp.rows) * (sp.cols / opts.group_size) * sizeof(__half), stream);
        if (opts.rank > 0) {
          writer.write_dev(raw.lora_up, std::size_t(sp.rows) * opts.rank * sizeof(__nv_bfloat16), stream);
          writer.write_dev(raw.lora_down_raw, std::size_t(opts.rank) * sp.cols * sizeof(__nv_bfloat16), stream);
        }
        if (has_smooth) writer.write_dev(raw.smooth_scale, std::size_t(sp.cols) * sizeof(__nv_bfloat16), stream);
      }
    }

    if ((layer + 1) % 10 == 0 || layer + 1 == layers) {
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      log("text_w4a8", std::format("exporting [{}/{}] ({:.1f} s)", layer + 1, layers, sec));
    }
  }

  gpu::sync_setup(stream);
  writer.finish();
  detail::release_mapped_pages(file.mapped());
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double gb = double(fs::file_size(out_path)) / 1e9;
  log("text_w4a8", std::format("exported ({:.2f} GB · g={} · r={} · smooth={} · hess={} · {:.2f} s · {})", gb,
                               opts.group_size, opts.rank, has_smooth ? "on" : "off", use_hess ? "on" : "off", sec,
                               out_path.string()));
}

Host load_nvfp4(const Safetensors& checkpoint, WeightPrecision precision, bool allow_pin) {
  if (!is_nvfp4_precision(precision))
    throw std::invalid_argument("load_nvfp4: expected WeightPrecision::nvfp4 or nvfp4a8");
  if (!is_nvfp4_checkpoint(checkpoint)) {
    throw std::runtime_error(checkpoint.path().string() +
                             ": checkpoint is not NVFP4 Qwen3-VL; export via `tela quantize --format nvfp4`");
  }
  if (detail::is_comfy_nvfp4_checkpoint(checkpoint)) return load_comfy_nvfp4(checkpoint, precision, allow_pin);
  const auto t0 = std::chrono::steady_clock::now();
  const int hadamard = quant::detail::parse_nvfp4_hadamard(checkpoint, checkpoint.path());
  AllocatedHost alloc = allocate_host(
      precision, k_vision_pieces_w4,
      [hadamard](Placer& p, int slot) { walk_layer_nvfp4(p, slot, "", hadamard, true, false); }, false, allow_pin);
  alloc.host.nvfp4_hadamard = hadamard;

  if (!alloc.host.is_pinned()) {
    alloc.host.nvfp4_scales_packed = false;
    Placer view(std::vector<std::byte*>(k_vision_pieces_w4 + layers, nullptr), &checkpoint);
    walk_vision(view, k_vision_pieces_w4);
    for (int layer = 0; layer < layers; ++layer)
      walk_layer_nvfp4(view, k_vision_pieces_w4 + layer, "model.layers." + std::to_string(layer) + ".", hadamard, false,
                       false);
    alloc.host.pieces.copies = view.take_copies();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    log("text_nvfp4", std::format("host=mmap gb={:.2f} slot_mb={:.1f} hadamard={} pieces={} load_s={:.2f}",
                                  double(alloc.total) / 1e9, double(alloc.host.pieces.slot_bytes) / 1048576.0,
                                  hadamard == linear::nvfp4::k_block_elems ? "16" : "none",
                                  alloc.host.pieces.copies.size(), sec));
    return std::move(alloc.host);
  }

  alloc.host.nvfp4_scales_packed = true;
  Placer loading(alloc.bases, &checkpoint);
  std::vector<Nvfp4ScaleJob> scale_jobs;
  scale_jobs.reserve(std::size_t(layers) * 4);
  walk_vision(loading, k_vision_pieces_w4);
  for (int layer = 0; layer < layers; ++layer) {
    walk_layer_nvfp4(loading, k_vision_pieces_w4 + layer, "model.layers." + std::to_string(layer) + ".", hadamard, true,
                     false, &scale_jobs);
  }
  const std::vector<HostCopy> copies = to_host_copies(checkpoint, loading.jobs());
  const bool used_mmap = std::any_of(copies.begin(), copies.end(),
                                     [](const HostCopy& c) { return detail::source_uses_mmap(c.src); });
  PinnedUploader loader("text_nvfp4_load");
  loader.read_host_batch(copies);
  run_parallel(k_pack_threads, scale_jobs.size(), [&](std::size_t i) { pack_nvfp4_scales_cpu(scale_jobs[i]); });
  if (used_mmap || !scale_jobs.empty()) detail::release_mapped_pages(checkpoint.mapped());

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("text_nvfp4", std::format("host=pinned gb={:.2f} slot_mb={:.1f} hadamard={} load_s={:.2f}",
                                double(alloc.total) / 1e9, double(alloc.host.pieces.slot_bytes) / 1048576.0,
                                hadamard == linear::nvfp4::k_block_elems ? "16" : "none", sec));
  return std::move(alloc.host);
}

void export_nvfp4(const fs::path& checkpoint, const fs::path& out_path, cudaStream_t stream, int hadamard,
                  bool search_4over6) {
  if (hadamard != 0 && hadamard != linear::nvfp4::k_block_elems)
    throw std::invalid_argument("text_encoder::export_nvfp4: hadamard must be 0 or 16");
  const auto t0 = std::chrono::steady_clock::now();
  const Safetensors src(checkpoint);
  if (!is_qwen3vl_checkpoint(src))
    throw std::runtime_error(checkpoint.string() + ": not a Qwen3-VL checkpoint");
  if (is_nvfp4_checkpoint(src) || is_w4a8_checkpoint(src))
    throw std::runtime_error(checkpoint.string() + ": checkpoint is already quantized");

  const detail::EmbedMeta embed_meta = detail::read_embed_meta(src);
  std::vector<std::string> visual_names;
  for (const std::string& name : src.names()) {
    if (name.starts_with("visual.")) visual_names.push_back(name);
  }
  std::sort(visual_names.begin(), visual_names.end());

  std::vector<TensorSpec> specs;
  specs.reserve(2 + visual_names.size() + std::size_t(layers) * 16);
  const auto vocab_i64 = static_cast<std::int64_t>(embed_meta.vocab_rows);
  specs.push_back({"model.embed_tokens.weight", "I8", {vocab_i64, hidden},
                   static_cast<std::uint64_t>(embed_meta.vocab_rows) * hidden});
  specs.push_back({"model.embed_tokens.weight_scale", "F32", {vocab_i64, 1},
                   static_cast<std::uint64_t>(embed_meta.vocab_rows) * sizeof(float)});
  for (const std::string& name : visual_names) {
    const TensorView& v = src.at(name);
    specs.push_back({name, dtype_name(v.dtype), v.shape, v.bytes});
  }
  for (int layer = 0; layer < layers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    for (const char* suf : k_lm_norm_suffixes) {
      const TensorView& v = src.at(p + suf);
      specs.push_back({p + suf, dtype_name(v.dtype), v.shape, v.bytes});
    }
    for (const FusedProjSpec& pr : k_fused_projs) {
      const std::string base = p + pr.suffix;
      specs.push_back({base + ".weight", "U8", {pr.rows, pr.cols / 2}, std::uint64_t(pr.rows) * (pr.cols / 2)});
      specs.push_back({base + ".weight_scale", "F8_E4M3", {pr.rows, pr.cols / linear::nvfp4::k_block_elems},
                       std::uint64_t(pr.rows) * (pr.cols / linear::nvfp4::k_block_elems)});
      specs.push_back({base + ".weight_scale_2", "F32", {1}, sizeof(float)});
    }
  }

  std::vector<std::pair<std::string, std::string>> meta = {
      {"format", "nvfp4"},
      {"self_contained", "true"},
      {"model_family", "qwen3vl"},
      {"block_size", std::to_string(linear::nvfp4::k_block_elems)},
      {"scale_dtype", "F8_E4M3"},
      {"hadamard", hadamard == linear::nvfp4::k_block_elems ? "16" : "none"},
      {"weight_scale_search", search_4over6 ? "4over6" : "absmax"},
      {"embed_dtype", "I8"},
      {"vision_dtype", "BF16"},
  };
  if (const auto it = src.metadata().find("minimax_h3_te"); it != src.metadata().end())
    meta.emplace_back("minimax_h3_te", it->second);

  SafetensorsStreamWriter writer(out_path, specs, meta);
  write_embed_i8(src, embed_meta, writer, true);
  for (const std::string& name : visual_names) {
    const TensorView& v = src.at(name);
    writer.write_host(v.data, v.bytes);
    src.advise_dontneed(v.data, v.bytes);
    os::trim_working_set(std::size_t(256) << 20);
  }

  float* d_f32 = nullptr;
  std::uint8_t* d_stage = nullptr;
  float* d_scale = nullptr;
  std::uint8_t* d_nvfp4 = nullptr;
  std::uint8_t* d_scales_lin = nullptr;
  auto carve = [&](Bump& b) {
    d_f32 = b.alloc<float>(std::size_t(2 * ffn) * hidden);
    d_stage = b.alloc<std::uint8_t>(std::size_t(ffn) * hidden * sizeof(__nv_bfloat16));
    d_scale = b.alloc<float>(ffn);
    d_nvfp4 = b.alloc<std::uint8_t>(linear::nvfp4::weight_bytes(2 * ffn, hidden));
    d_scales_lin = b.alloc<std::uint8_t>(std::size_t(2 * ffn) * (hidden / linear::nvfp4::k_block_elems));
  };
  Bump meas = Bump::measure();
  carve(meas);
  Arena scratch;
  scratch.resize(meas.bytes());
  Bump bump = Bump::over(scratch.at(0), scratch.capacity());
  carve(bump);

  auto dequant_src = [&](const std::string& name, int rows, int cols, float* dst_f32) {
    dequant_src_proj(src, name, rows, cols, d_stage, d_scale, dst_f32, stream, true);
  };

  auto quant_and_write = [&](int rows, int cols) {
    const linear::Weight out_w = linear::nvfp4::place_weight(d_nvfp4, rows, cols, hadamard, false);
    linear::nvfp4::quantize_weight(d_f32, out_w, stream, search_4over6);
    linear::nvfp4::unpack_weight_scales(out_w.block_scale, d_scales_lin, rows, cols, stream);
    writer.write_dev(out_w.codes, std::size_t(rows) * (cols / 2), stream);
    writer.write_dev(d_scales_lin, std::size_t(rows) * (cols / linear::nvfp4::k_block_elems), stream);
    writer.write_dev(out_w.scale, sizeof(float), stream);
  };

  constexpr int q = q_heads * head_dim, kv = kv_heads * head_dim;
  for (int layer = 0; layer < layers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    for (const char* suf : k_lm_norm_suffixes) {
      const TensorView& v = src.at(p + suf);
      writer.write_host(v.data, v.bytes);
    }
    dequant_src(p + "self_attn.q_proj", q, hidden, d_f32);
    dequant_src(p + "self_attn.k_proj", kv, hidden, d_f32 + std::size_t(q) * hidden);
    dequant_src(p + "self_attn.v_proj", kv, hidden, d_f32 + std::size_t(q + kv) * hidden);
    quant_and_write(qkv_rows, hidden);

    dequant_src(p + "self_attn.o_proj", hidden, q, d_f32);
    quant_and_write(hidden, q);

    dequant_src(p + "mlp.gate_proj", ffn, hidden, d_f32);
    dequant_src(p + "mlp.up_proj", ffn, hidden, d_f32 + std::size_t(ffn) * hidden);
    quant_and_write(2 * ffn, hidden);

    dequant_src(p + "mlp.down_proj", hidden, ffn, d_f32);
    quant_and_write(hidden, ffn);

    if ((layer + 1) % 10 == 0) {
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      log("text_nvfp4", std::format("exporting [{}/{}] ({:.1f} s)", layer + 1, layers, sec));
    }
  }

  gpu::sync_setup(stream);
  writer.finish();
  detail::release_mapped_pages(src.mapped());
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const double gb = double(fs::file_size(out_path)) / 1e9;
  log("text_nvfp4", std::format("exported self-contained ({:.2f} GB · hadamard={} · search={} · {:.2f} s · {})",
                                gb, hadamard == linear::nvfp4::k_block_elems ? "16" : "none",
                                search_4over6 ? "4over6" : "absmax", sec, out_path.string()));
}

}
