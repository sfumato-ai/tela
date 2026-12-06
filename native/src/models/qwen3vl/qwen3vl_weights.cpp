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
#include "models/common/hessian.h"
#include "models/common/quantize.h"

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
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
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

struct W4A8ProjSpec {
  const char* suffix;
  int rows, cols;
};

constexpr W4A8ProjSpec k_w4a8_projs[4] = {
    {"self_attn.qkv_proj", qkv_rows, hidden},
    {"self_attn.o_proj", hidden, q_heads * head_dim},
    {"mlp.gate_up_proj", 2 * ffn, hidden},
    {"mlp.down_proj", hidden, ffn},
};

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
  auto walk_proj = [&](const W4A8ProjSpec& sp) -> linear::Weight {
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
  l.qkv = walk_proj(k_w4a8_projs[0]);
  l.o = walk_proj(k_w4a8_projs[1]);
  l.gate_up = walk_proj(k_w4a8_projs[2]);
  l.down = walk_proj(k_w4a8_projs[3]);
  l.ln1 = bf16s(at, slot, p + "input_layernorm.weight", hidden);
  l.ln2 = bf16s(at, slot, p + "post_attention_layernorm.weight", hidden);
  l.q_norm = bf16s(at, slot, p + "self_attn.q_norm.weight", head_dim);
  l.k_norm = bf16s(at, slot, p + "self_attn.k_norm.weight", head_dim);
  return l;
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
    if (should_pin_host(out.total)) {
      if (!out.host.region->pin(0, out.total, pin_headroom, "text_weights_unpinned")) {
        log("[tela:perf]", "event=text_weights_pin_fallback reason=pinned_alloc_failed impact=pageable_bounce");
      }
    } else {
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

}

bool is_qwen3vl_checkpoint(const Safetensors& checkpoint) {
  return checkpoint.has("model.embed_tokens.weight") && checkpoint.has("model.layers.0.input_layernorm.weight") &&
         checkpoint.has("visual.patch_embed.proj.weight");
}

bool is_w4a8_checkpoint(const Safetensors& checkpoint) {
  return checkpoint.has("model.layers.0.self_attn.qkv_proj.q_weight") &&
         checkpoint.has("model.layers.0.self_attn.qkv_proj.w_scale");
}

std::size_t layer_slot_bytes(WeightPrecision precision, int w4a8_group_size, int w4a8_rank, bool w4a8_has_smooth) {
  Placer sizing({nullptr});
  if (precision == WeightPrecision::int4) walk_layer_w4(sizing, 0, "");
  else if (precision == WeightPrecision::w4a8) walk_layer_w4a8(sizing, 0, "", w4a8_group_size, w4a8_rank, w4a8_has_smooth);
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
  if (is_w4a8_checkpoint(file))
    throw std::runtime_error(checkpoint.string() + ": checkpoint is already W4A8 INT4");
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

  const TensorView& embed_v = file.at("model.embed_tokens.weight");
  if ((embed_v.dtype != Dtype::bf16 && embed_v.dtype != Dtype::i8) || embed_v.shape.size() != 2 ||
      embed_v.shape[1] != hidden)
    throw std::runtime_error("text_w4a8 export: unexpected model.embed_tokens.weight shape/dtype");
  const std::int64_t vocab_rows = embed_v.shape[0];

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
    for (const char* norm_name : {"input_layernorm.weight", "post_attention_layernorm.weight",
                                  "self_attn.q_norm.weight", "self_attn.k_norm.weight"}) {
      const TensorView& nv = file.at(p + norm_name);
      specs.push_back({p + norm_name, dtype_name(nv.dtype), nv.shape, nv.bytes});
    }
    for (const W4A8ProjSpec& sp : k_w4a8_projs) {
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

  if (embed_v.dtype == Dtype::i8) {
    const TensorView& escale = file.at("model.embed_tokens.weight_scale");
    std::size_t s_numel = 1;
    for (std::int64_t d : escale.shape) s_numel *= static_cast<std::size_t>(d);
    if (escale.dtype != Dtype::f32 || (s_numel != 1 && s_numel != static_cast<std::size_t>(vocab_rows)))
      throw std::runtime_error("text_w4a8 export: unsupported model.embed_tokens.weight_scale");
    writer.write_host(embed_v.data, embed_v.bytes);
    if (s_numel == static_cast<std::size_t>(vocab_rows)) {
      writer.write_host(escale.data, escale.bytes);
    } else {
      float scalar = 0.0f;
      std::memcpy(&scalar, escale.data, sizeof(float));
      std::vector<float> expanded(static_cast<std::size_t>(vocab_rows), scalar);
      writer.write_host(expanded.data(), expanded.size() * sizeof(float));
    }
  } else {
    std::vector<std::int8_t> q_embed(static_cast<std::size_t>(vocab_rows) * hidden);
    std::vector<float> s_embed(static_cast<std::size_t>(vocab_rows));
    const auto* src_bf16 = reinterpret_cast<const __nv_bfloat16*>(embed_v.data);
    constexpr std::int64_t k_row_chunk = 1024;
    const std::size_t chunks = static_cast<std::size_t>((vocab_rows + k_row_chunk - 1) / k_row_chunk);
    run_parallel(k_pack_threads, chunks, [&](std::size_t ci) {
      const std::int64_t r0 = static_cast<std::int64_t>(ci) * k_row_chunk;
      const std::int64_t r1 = std::min(vocab_rows, r0 + k_row_chunk);
      for (std::int64_t r = r0; r < r1; ++r) {
        const __nv_bfloat16* row = src_bf16 + static_cast<std::size_t>(r) * hidden;
        float amax = 0.0f;
        for (int c = 0; c < hidden; ++c) amax = std::max(amax, std::fabs(detail::bf16_to_f32(row[c])));
        const float top = std::max(amax, 1e-30f);
        const float scale = top / 127.0f;
        const float inv = 127.0f / top;
        s_embed[static_cast<std::size_t>(r)] = scale;
        std::int8_t* dst = q_embed.data() + static_cast<std::size_t>(r) * hidden;
        for (int c = 0; c < hidden; ++c) {
          const long q = std::lrintf(detail::bf16_to_f32(row[c]) * inv);
          dst[c] = static_cast<std::int8_t>(std::clamp<long>(q, -127L, 127L));
        }
      }
    });
    writer.write_host(q_embed.data(), q_embed.size());
    writer.write_host(s_embed.data(), s_embed.size() * sizeof(float));
  }

  constexpr int k_max_rows = 2 * ffn;
  constexpr int k_max_cols = ffn;
  constexpr std::size_t k_max_elems = std::size_t(2 * ffn) * hidden;
  std::size_t max_out_bytes = 0;
  for (const W4A8ProjSpec& sp : k_w4a8_projs)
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
  std::int8_t* d_i8_codes = nullptr;
  float* d_i8_scale = nullptr;
  __nv_bfloat16* d_x_rms = nullptr;
  std::byte* d_out = nullptr;
  float* d_tri_f32 = nullptr;
  double* d_h_f64 = nullptr;

  auto layout_scratch = [&](Bump& b) {
    d_w_fp32 = b.alloc<float>(k_max_elems);
    d_i8_codes = b.alloc<std::int8_t>(k_max_elems);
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
    const TensorView& wv = expect_tensor(file, name + ".weight", Dtype::i8, {rows, cols});
    const TensorView& sv = expect_tensor(file, name + ".weight_scale", Dtype::f32, {rows, 1});
    CUDA_CHECK(cudaMemcpyAsync(d_i8_codes, wv.data, wv.bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_i8_scale, sv.data, sv.bytes, cudaMemcpyHostToDevice, stream));
    const linear::Weight iw{.codes = d_i8_codes, .scale = d_i8_scale, .rows = rows, .cols = cols};
    linear::int8::dequantize_weight(iw, d_w_fp32 + std::size_t(row_off) * cols, stream);
  };

  constexpr int q_rows = q_heads * head_dim;
  constexpr int kv_rows = kv_heads * head_dim;

  for (int layer = 0; layer < layers; ++layer) {
    const std::string p = "model.layers." + std::to_string(layer) + ".";
    for (const char* norm_name : {"input_layernorm.weight", "post_attention_layernorm.weight",
                                  "self_attn.q_norm.weight", "self_attn.k_norm.weight"}) {
      const TensorView& nv = file.at(p + norm_name);
      writer.write_host(nv.data, nv.bytes);
    }

    for (int pi = 0; pi < 4; ++pi) {
      const W4A8ProjSpec& sp = k_w4a8_projs[pi];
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

}
