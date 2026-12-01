// The text encoder's entry points (encoder.h): open keeps tokenizer and host weights (INT8 or W4, pinned when RAM
// allows else pageable + pinned bounce); encode runs a batch in streamed passes with budget-aware Ring/chunk sizing.
#include "models/text/encoder.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "models/text/config.h"
#include "models/text/layer.h"
#include "models/text/tokenizer.h"
#include "models/text/tokens.h"
#include "models/text/vision.h"
#include "models/text/weights.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace h3::text_encoder {

// Internal entry points implemented in vision.cpp and layer.cpp (keeps vision.h and layer.h signatures unchanged).
std::size_t vision_bytes_budgeted(std::span<const Span> spans, int max_chunk_patches);
void run_vision_pieces(Ring& ring, int v_pieces, std::span<const Span> spans, void* scratch, const VisionOut& out,
                       int max_chunk_patches, cudaStream_t stream);
void run_layer_budgeted(int index, const Layer& w, const Rows& r, const Scratch& attn_s, const Scratch& gate_s,
                        const Scratch& down_s, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot, cudaStream_t stream);
void run_layer_w4_budgeted(int index, const LayerW4& w, const Rows& r, const Scratch& attn_s, const Scratch& gate_s,
                           const Scratch& down_s, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot, cudaStream_t stream);

struct Encoder {
  Safetensors file;
  Tokenizer tokenizer;
  Host host;
  std::size_t vram_budget = 0;
  Arena arena;                                   // reused across CFG / multi-beat prompts; released before DiT
  mutable std::unique_ptr<Pinned> d2h_stage;
  mutable std::unique_ptr<Pinned> bounce_stage;  // 2-slot pinned bounce buffer used only when !host.is_pinned()
  Encoder(const std::filesystem::path& checkpoint, const std::filesystem::path& dir, WeightPrecision precision)
      : file(checkpoint),
        tokenizer(dir),
        host(precision == WeightPrecision::int4 ? load_w4(file, checkpoint) : load(file)) {}
};

namespace {

constexpr std::size_t row_bytes = std::size_t(hidden) * sizeof(__nv_bfloat16);
constexpr std::size_t k_tight_vram_bytes = std::size_t(12) << 30;
constexpr std::size_t k_auto_tight_total_vram = std::size_t(13) << 30;
constexpr std::size_t k_w4_layer_slot_bytes = 274600000ULL;
constexpr std::size_t k_i8_layer_slot_bytes = 487920000ULL;

std::size_t effective_budget(std::size_t explicit_budget) {
  return explicit_budget > 0 ? explicit_budget : parse::default_vram_budget();
}

struct PassPlan {
  int ring_slots = slots;
  int attn_chunk = mlp_chunk;
  int mlp_chunk_rows = mlp_chunk;
  int max_vision_patches = 0;
  bool is_single_kv_slot = false;
  bool offload_ds12 = false;
};

PassPlan make_pass_plan(WeightPrecision precision, int rows, int vision_rows, int total_patches, int prefix_rows,
                        bool need_kv, std::size_t budget_bytes, std::size_t total_vram) {
  PassPlan p;
  const bool is_tight =
      (budget_bytes > 0 && budget_bytes <= k_tight_vram_bytes) || (budget_bytes == 0 && total_vram <= k_auto_tight_total_vram);

  // W4 pieces are <= 262 MiB (~10.5 ms PCIe Gen4 vs ~14 ms compute), so a 2-slot Ring hides H2D at zero
  // latency cost while saving 262 MiB on every GPU. INT8 uses 3 slots when ample VRAM and 2 slots under tight budget.
  if (precision == WeightPrecision::int4) p.ring_slots = 2;
  else p.ring_slots = is_tight ? 2 : slots;

  if (const std::string env = os::env_var("H3_TEXT_RING_SLOTS"); !env.empty()) {
    const int forced = std::atoi(env.c_str());
    if (forced >= 2 && forced <= slots) p.ring_slots = forced;
  }

  p.is_single_kv_slot = (prefix_rows > 0 && !need_kv);

  const int clamped_rows = std::max(rows, 1);
  if (is_tight && clamped_rows > 2500) {
    p.attn_chunk = 1024;
    p.mlp_chunk_rows = 1024;
  } else if (clamped_rows > mlp_chunk) {
    p.attn_chunk = 2048;
    p.mlp_chunk_rows = 2048;
  } else {
    p.attn_chunk = std::min(clamped_rows, mlp_chunk);
    p.mlp_chunk_rows = std::min(clamped_rows, mlp_chunk);
  }

  if (total_patches > 8192) {
    if (is_tight) p.max_vision_patches = 4096;
    else if (total_patches > 16384) p.max_vision_patches = 8192;
  }

  // On long clips (20-60 s, > 64 MiB per DeepStack buffer), stage ds1/ds2 to host after vision so LM phase
  // keeps only one DeepStack GPU slot (~157 MiB vs 471 MiB at 60 s), cutting 60 s peak below 2,000 MiB bit-identically.
  const std::size_t ds_one_bytes = std::size_t(vision_rows) * row_bytes;
  p.offload_ds12 = (ds_one_bytes > (std::size_t(64) << 20)) && (is_tight || ds_one_bytes > (std::size_t(100) << 20));
  return p;
}

struct Stack {
  int prefix_rows = 0, rows = 0;
  std::vector<Span> spans;                 // vision spans in row order
  std::vector<std::int32_t> segments;      // clip offsets counted from row prefix_rows
  std::vector<std::int32_t> text, vision;  // stacked rows of text tokens and merged vision rows
  std::vector<__nv_bfloat16> embeds;       // [text rows, 5120]
  std::vector<float2> rope;                // [rows, 64]
  bool capture_saliency = false;
  int capture_prompt_begin = 0, capture_clip_rows = 0;
};

template <class OnVision, class OnText>
void walk_tokens(const Tokens& t, std::span<const std::uint8_t> vision_keep, OnVision&& on_vision, OnText&& on_text) {
  if (!vision_keep.empty() && vision_keep.size() != t.vision.size())
    throw std::runtime_error("text encoder: vision_keep size " + std::to_string(vision_keep.size()) +
                             " != vision tokens " + std::to_string(t.vision.size()));
  for (std::size_t r = 0, v = 0; r < t.ids.size(); ++r) {
    if (v < t.vision.size() && t.vision[v] == int(r)) {
      on_vision(r, vision_keep.empty() || vision_keep[v] != 0);
      ++v;
    } else {
      on_text(r);
    }
  }
}

// Appends kept rows into the LM stack while leaving s.spans unpruned so vision produces exact features; dropped vision
// tokens get row index -1 in s.vision (skipped by scatter) while kept tokens retain their original MRoPE.
void append_rows(Stack& s, const Tokens& t, std::span<const Picture> pictures, bool is_video,
                 const std::byte* embed_table, std::span<const std::uint8_t> vision_keep) {
  const int base = s.rows;
  const auto table = rope(t);
  constexpr std::size_t pairs = head_dim / 2;
  int kept = 0;
  walk_tokens(
      t, vision_keep,
      [&](std::size_t r, bool keep) {
        if (!keep) { s.vision.push_back(-1); return; }
        s.vision.push_back(base + kept++);
        s.rope.insert(s.rope.end(), table.begin() + r * pairs, table.begin() + (r + 1) * pairs);
      },
      [&](std::size_t r) {
        s.text.push_back(base + kept++);
        const auto* row = reinterpret_cast<const __nv_bfloat16*>(embed_table + std::size_t(t.ids[r]) * row_bytes);
        s.embeds.insert(s.embeds.end(), row, row + hidden);
        s.rope.insert(s.rope.end(), table.begin() + r * pairs, table.begin() + (r + 1) * pairs);
      });
  for (std::size_t g = 0; g < t.grids.size(); ++g) {
    if (!is_video) {
      s.spans.push_back({pictures[g], pictures[g], t.grids[g]});
    } else {
      s.spans.push_back({pictures[std::min(2 * g, pictures.size() - 1)],
                         pictures[std::min(2 * g + 1, pictures.size() - 1)], t.grids[g]});
    }
  }
  s.rows += kept;
}

std::vector<std::uint8_t> filter_tags(const Tokens& t, std::span<const std::uint8_t> vision_keep) {
  if (vision_keep.empty()) return t.tags;
  std::vector<std::uint8_t> out;
  out.reserve(t.tags.size());
  walk_tokens(
      t, vision_keep,
      [&](std::size_t r, bool keep) { if (keep) out.push_back(t.tags[r]); },
      [&](std::size_t r) { out.push_back(t.tags[r]); });
  return out;
}

void kept_vision_meta(const Tokens& t, std::span<const std::uint8_t> vision_keep, int offset,
                      std::vector<std::int32_t>& vision_rows_out, int* after_last_vision_end = nullptr) {
  int kept = 0, last_ve = -1;
  walk_tokens(
      t, vision_keep,
      [&](std::size_t, bool keep) { if (keep) vision_rows_out.push_back(offset + kept++); },
      [&](std::size_t r) { if (t.ids[r] == vision_end) last_ve = kept; ++kept; });
  if (after_last_vision_end) *after_last_vision_end = last_ve + 1;
}

std::vector<std::uint8_t> build_prefix_vkeep(std::span<const Picture> sheets, const Tokens& head) {
  if (std::none_of(sheets.begin(), sheets.end(), [](const Picture& p) { return !p.vision_keep.empty(); })) return {};
  std::vector<std::uint8_t> out;
  out.reserve(head.vision.size());
  for (std::size_t i = 0; i < sheets.size(); ++i) {
    const std::size_t count = std::size_t(head.grids[i].h / merge) * (head.grids[i].w / merge);
    if (sheets[i].vision_keep.empty()) {
      out.insert(out.end(), count, 1);
    } else {
      if (sheets[i].vision_keep.size() != count) throw std::runtime_error("text encoder: sheet vision_keep size mismatch");
      out.insert(out.end(), sheets[i].vision_keep.begin(), sheets[i].vision_keep.end());
    }
  }
  return out;
}

template <class T>
T* upload(const std::vector<T>& v, void* at, cudaStream_t stream) {
  if (!v.empty()) CUDA_CHECK(cudaMemcpyAsync(at, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
  return static_cast<T*>(at);
}

std::size_t index_bytes(const Stack& s) {
  Bump b = Bump::measure();
  b.alloc<std::int32_t>(s.segments.size());
  b.alloc<std::int32_t>(s.text.size());
  b.alloc<std::int32_t>(s.vision.size());
  return b.bytes();
}

// Carve non-overlapping attention, MLP gate_up, and MLP down scratch inside one shared lm_work region.
// All three sub-phases are strictly sequential inside every layer, so qkv/attn never overlap gate_up/w_unpack(250 MiB).
std::size_t measure_lm_work(WeightPrecision precision, int rows, int attn_chunk, int mlp_chunk_rows) {
  const bool w4 = precision == WeightPrecision::int4;
  Bump ba = Bump::measure();
  ba.alloc<__nv_bfloat16>(std::size_t(rows) * qkv_rows);
  ba.alloc<__nv_bfloat16>(std::size_t(rows) * q_heads * head_dim);
  ba.alloc<__nv_bfloat16>(std::size_t(attn_chunk) * hidden);  // shared attn_normed / attn_out
  ba.alloc<std::byte>(linear::coded_bytes(linear::Format::int8, linear::Input::plain, attn_chunk, q_heads * head_dim));
  if (w4) ba.alloc<std::int8_t>(std::size_t(qkv_rows) * hidden);  // max(qkv=50 MiB, o=40 MiB)

  // mlp_normed (5120 cols) aliases gate_up (25600 cols) at offset 0: quantize consumes normed into coded
  // before multiply_swiglu writes gate_up. Likewise mlp_out aliases gate_up after down's quantize reads gate_up.
  Bump bg = Bump::measure();
  bg.alloc<__nv_bfloat16>(std::size_t(mlp_chunk_rows) * ffn);  // offset 0: shared mlp_normed -> gate_up output
  if (w4) bg.alloc<std::int8_t>(std::size_t(2) * ffn * hidden);  // 250 MiB gate_up unpack
  bg.alloc<std::byte>(linear::coded_bytes(linear::Format::int8, linear::Input::plain, mlp_chunk_rows, hidden));

  Bump bd = Bump::measure();
  bd.alloc<__nv_bfloat16>(std::size_t(mlp_chunk_rows) * ffn);  // offset 0: gate_up input -> mlp_out after quantize
  if (w4) bd.alloc<std::int8_t>(std::size_t(hidden) * ffn);    // 125 MiB down unpack
  bd.alloc<std::byte>(linear::coded_bytes(linear::Format::int8, linear::Input::swiglu, mlp_chunk_rows, ffn));

  const std::size_t out_bf16 = std::size_t(rows) * row_bytes;
  return std::max({ba.bytes(), bg.bytes(), bd.bytes(), out_bf16});
}

// Device memory of one pass, placed by lifetime in a local arena:
// phase 0 = vision tower, phase 1 = scatter embeds+merged into h, phase 2 = 50 LM layers.
struct Layout {
  enum Id {
    ring, prefix_kv, vision_scratch, merged, ds0, ds1, ds2, embeds, h, lm_work, attn_l24, attn_l40, rope, indices, count
  };
  std::vector<Slot> slots = std::vector<Slot>(count);
  Placement placed;
};

Layout lay_out(const Host& host, const Stack& s, int cached_rows, const PassPlan& plan) {
  Layout l;
  const int vrows = int(s.vision.size());
  const auto all = [](std::size_t b) { return Slot{b, 0, 2}; };
  const auto lm = [](std::size_t b) { return Slot{b, 2, 2}; };
  const int kv_layers = plan.is_single_kv_slot ? 1 : layers;

  l.slots[Layout::ring] = all(std::size_t(plan.ring_slots) * host.pieces.slot_bytes);
  l.slots[Layout::prefix_kv] = all(std::size_t(kv_layers) * 2 * kv_heads * cached_rows * head_dim * 2);
  l.slots[Layout::vision_scratch] = Slot{vision_bytes_budgeted(s.spans, plan.max_vision_patches), 0, 0};
  l.slots[Layout::merged] = Slot{std::size_t(vrows) * row_bytes, 0, 1};
  l.slots[Layout::ds0] = all(std::size_t(vrows) * row_bytes);
  l.slots[Layout::ds1] = Slot{std::size_t(vrows) * row_bytes, 0, plan.offload_ds12 ? 0 : 2};
  l.slots[Layout::ds2] = Slot{std::size_t(vrows) * row_bytes, 0, plan.offload_ds12 ? 0 : 2};
  l.slots[Layout::embeds] = Slot{s.embeds.size() * sizeof(__nv_bfloat16), 1, 1};
  l.slots[Layout::h] = Slot{std::size_t(s.rows) * hidden * sizeof(float), 1, 2};
  l.slots[Layout::lm_work] = lm(measure_lm_work(host.precision, s.rows, plan.attn_chunk, plan.mlp_chunk_rows));
  const std::size_t attn_bytes = s.capture_saliency ? std::size_t(cached_rows + s.capture_clip_rows) * sizeof(float) : 0;
  l.slots[Layout::attn_l24] = lm(attn_bytes);
  l.slots[Layout::attn_l40] = lm(attn_bytes);
  l.slots[Layout::rope] = lm(s.rope.size() * sizeof(float2));
  l.slots[Layout::indices] = all(index_bytes(s));
  l.placed = place(l.slots);
  return l;
}

struct PassOut {
  std::vector<__nv_bfloat16> states;
  std::vector<float> attn_l24, attn_l40;
};

// Async double-buffered pinned uploader for mmap/pageable weights: stages each layer into a 2-slot pinned bounce
// buffer on a background thread and issues one contiguous H2D DMA, eliminating main-thread memcpy and 50x sync stalls.
template <class RunLayerFn>
void stream_layers_pageable(const Encoder& e, std::byte* ring_device, cudaStream_t compute, RunLayerFn&& run_layer_fn) {
  const std::size_t slot_bytes = e.host.pieces.slot_bytes;
  if (!e.bounce_stage || e.bounce_stage->size() < 2 * slot_bytes) e.bounce_stage = std::make_unique<Pinned>(2 * slot_bytes);
  std::byte* bounce[2] = {e.bounce_stage->data(), e.bounce_stage->data() + slot_bytes};
  std::byte* dev[2] = {ring_device, ring_device + slot_bytes};

  int cuda_dev = 0;
  CUDA_CHECK(cudaGetDevice(&cuda_dev));
  struct CudaState {
    cudaStream_t copy = nullptr;
    cudaEvent_t start = nullptr, copied[2]{}, freed[2]{};
    ~CudaState() {
      if (copy) cudaStreamSynchronize(copy);
      if (start) cudaEventDestroy(start);
      for (int i = 0; i < 2; ++i) {
        if (copied[i]) cudaEventDestroy(copied[i]);
        if (freed[i]) cudaEventDestroy(freed[i]);
      }
      if (copy) cudaStreamDestroy(copy);
    }
  } cu;
  CUDA_CHECK(cudaStreamCreateWithFlags(&cu.copy, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&cu.start, cudaEventDisableTiming));
  for (int i = 0; i < 2; ++i) {
    CUDA_CHECK(cudaEventCreateWithFlags(&cu.copied[i], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&cu.freed[i], cudaEventDisableTiming));
  }
  CUDA_CHECK(cudaEventRecord(cu.start, compute));
  CUDA_CHECK(cudaStreamWaitEvent(cu.copy, cu.start));

  std::mutex mu;
  std::condition_variable cv;
  int enqueued = 0, released = 0;
  bool stop = false;
  std::exception_ptr err;

  std::jthread uploader([&] {
    try {
      CUDA_CHECK(cudaSetDevice(cuda_dev));
      for (int layer = 0; layer < layers; ++layer) {
        const int s = layer & 1;
        if (layer >= 2) {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&] { return released > layer - 2 || stop; });
          if (stop) return;
          lk.unlock();
          CUDA_CHECK(cudaEventSynchronize(cu.copied[s]));
          CUDA_CHECK(cudaStreamWaitEvent(cu.copy, cu.freed[s]));
        }
        std::size_t piece_end = 0;
        struct Chunk { std::byte* dst; const std::byte* src; std::size_t len; };
        std::vector<Chunk> chunks;
        constexpr std::size_t k_slice = std::size_t(16) << 20;
        for (const Copy& c : e.host.pieces.copies[e.host.vision_piece_count + layer]) {
          piece_end = std::max(piece_end, c.offset + c.bytes);
          for (std::size_t off = 0; off < c.bytes; off += k_slice)
            chunks.push_back({bounce[s] + c.offset + off, c.host + off, std::min(k_slice, c.bytes - off)});
        }
        std::atomic<std::size_t> next_c{0};
        auto copy_loop = [&] {
          for (std::size_t idx; (idx = next_c.fetch_add(1, std::memory_order_relaxed)) < chunks.size();)
            std::memcpy(chunks[idx].dst, chunks[idx].src, chunks[idx].len);
        };
        if (chunks.size() >= 4) {
          std::jthread h1(copy_loop), h2(copy_loop), h3(copy_loop);
          copy_loop();
        } else {
          copy_loop();
        }
        if (piece_end > 0) CUDA_CHECK(cudaMemcpyAsync(dev[s], bounce[s], piece_end, cudaMemcpyHostToDevice, cu.copy));
        CUDA_CHECK(cudaEventRecord(cu.copied[s], cu.copy));
        { std::lock_guard<std::mutex> lk(mu); enqueued = layer + 1; }
        cv.notify_all();
      }
    } catch (...) {
      { std::lock_guard<std::mutex> lk(mu); err = std::current_exception(); stop = true; }
      cv.notify_all();
    }
  });

  struct StopGuard {
    std::mutex& mu; std::condition_variable& cv; bool& stop;
    ~StopGuard() { { std::lock_guard<std::mutex> lk(mu); stop = true; } cv.notify_all(); }
  } guard{mu, cv, stop};

  for (int layer = 0; layer < layers; ++layer) {
    const int s = layer & 1;
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return enqueued > layer || err != nullptr; });
      if (err) std::rethrow_exception(err);
    }
    CUDA_CHECK(cudaStreamWaitEvent(compute, cu.copied[s]));
    run_layer_fn(layer, dev[s]);
    CUDA_CHECK(cudaEventRecord(cu.freed[s], compute));
    { std::lock_guard<std::mutex> lk(mu); released = layer + 1; }
    cv.notify_all();
  }
  uploader.join();
  if (err) std::rethrow_exception(err);
}

std::uint64_t sheet_pixel_digest(std::span<const Picture> sheets) {
  std::uint64_t h = 14695981039346656037ull;
  auto mix_bytes = [&](const void* ptr, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(ptr);
    for (std::size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  };
  const std::size_t count = sheets.size();
  mix_bytes(&count, sizeof(count));
  for (const Picture& pic : sheets) {
    const int dims[2] = {pic.h, pic.w};
    mix_bytes(dims, sizeof(dims));
    if (pic.rgb && pic.h > 0 && pic.w > 0) mix_bytes(pic.rgb, std::size_t(pic.h) * pic.w * 3);
  }
  return h;
}

std::vector<std::pair<int, int>> extract_grids(const Tokens& t) {
  std::vector<std::pair<int, int>> out;
  out.reserve(t.grids.size());
  for (const Grid& g : t.grids) out.emplace_back(g.h, g.w);
  return out;
}

PassOut run_pass(const Encoder& e, Arena& arena, const Stack& s, int cached_rows,
                 std::vector<__nv_bfloat16>& prefix_kv, bool need_kv, cudaStream_t stream) {
  int total_patches = 0;
  for (const Span& sp : s.spans) total_patches += sp.grid.h * sp.grid.w;
  std::size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  const PassPlan plan = make_pass_plan(e.host.precision, s.rows, int(s.vision.size()), total_patches, s.prefix_rows,
                                       need_kv, effective_budget(e.vram_budget), total_vram);

  const Layout l = lay_out(e.host, s, cached_rows, plan);
  if (arena.capacity() < l.placed.peak) arena.resize(l.placed.peak);
  const auto at = [&](int id) { return arena.at(l.placed.offsets[id]); };
  const auto bf = [&](int id) { return reinterpret_cast<__nv_bfloat16*>(at(id)); };

  Bump idx = Bump::over(at(Layout::indices), l.slots[Layout::indices].bytes);
  const auto* segments = upload(s.segments, idx.alloc<std::int32_t>(s.segments.size()), stream);
  const auto* text = upload(s.text, idx.alloc<std::int32_t>(s.text.size()), stream);
  const auto* vision = upload(s.vision, idx.alloc<std::int32_t>(s.vision.size()), stream);
  if (s.prefix_rows == 0 && cached_rows > 0) upload(prefix_kv, at(Layout::prefix_kv), stream);

  const VisionOut vout{bf(Layout::merged), {bf(Layout::ds0), bf(Layout::ds1), bf(Layout::ds2)}};
  std::unique_ptr<Ring> pinned_ring;
  std::unique_ptr<Pieces> lm_only_pieces;
  int lm_piece_offset = e.host.vision_piece_count;
  if (s.spans.empty()) {
    // Pure T2I/T2V (zero sheets, zero guide): skip vision tower and stream only LM layers.
    if (e.host.is_pinned()) {
      lm_only_pieces = std::make_unique<Pieces>(
          Pieces{{e.host.pieces.copies.begin() + e.host.vision_piece_count, e.host.pieces.copies.end()},
                 e.host.pieces.slot_bytes});
      pinned_ring = std::make_unique<Ring>(*lm_only_pieces, plan.ring_slots, at(Layout::ring), stream);
      pinned_ring->prefetch();
      lm_piece_offset = 0;
    }
  } else if (e.host.is_pinned()) {
    pinned_ring = std::make_unique<Ring>(e.host.pieces, plan.ring_slots, at(Layout::ring), stream);
    pinned_ring->prefetch();
    run_vision_pieces(*pinned_ring, e.host.vision_piece_count, s.spans, at(Layout::vision_scratch), vout,
                      plan.max_vision_patches, stream);
  } else {
    Pieces v_only{{e.host.pieces.copies.begin(), e.host.pieces.copies.begin() + e.host.vision_piece_count},
                  e.host.pieces.slot_bytes};
    Ring v_ring(v_only, plan.ring_slots, at(Layout::ring), stream);
    v_ring.prefetch();
    run_vision_pieces(v_ring, e.host.vision_piece_count, s.spans, at(Layout::vision_scratch), vout,
                      plan.max_vision_patches, stream);
  }

  // Stage ds1 and ds2 off-GPU on long clips so LM phase keeps only one DeepStack GPU slot.
  std::vector<__nv_bfloat16> ds1_host, ds2_host;
  if (plan.offload_ds12 && !s.vision.empty()) {
    const std::size_t elems = std::size_t(s.vision.size()) * hidden;
    ds1_host.resize(elems);
    ds2_host.resize(elems);
    CUDA_CHECK(cudaMemcpyAsync(ds1_host.data(), vout.deepstack[1], elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(ds2_host.data(), vout.deepstack[2], elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  AttnCapture cap;
  if (s.capture_saliency) {
    const std::size_t attn_bytes = l.slots[Layout::attn_l24].bytes;
    cap = {s.capture_prompt_begin, s.capture_clip_rows, reinterpret_cast<float*>(at(Layout::attn_l24)),
           reinterpret_cast<float*>(at(Layout::attn_l40))};
    CUDA_CHECK(cudaMemsetAsync(cap.l24, 0, attn_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(cap.l40, 0, attn_bytes, stream));
  }

  auto* const h_ptr = reinterpret_cast<float*>(at(Layout::h));
  auto* const kv_ptr = bf(Layout::prefix_kv);
  const bool w4 = e.host.precision == WeightPrecision::int4;

  // Phase 1: scatter text embeddings and merged vision features into FP32 residual stream h.
  scatter(Scatter::copy, h_ptr, upload(s.embeds, at(Layout::embeds), stream), text, int(s.text.size()), stream);
  if (!s.vision.empty()) scatter(Scatter::copy, h_ptr, vout.merged, vision, int(s.vision.size()), stream);

  // Phase 2: carve non-overlapping sub-phase Scratch views over lm_work.
  const std::size_t lm_bytes = l.slots[Layout::lm_work].bytes;
  std::byte* const lm_base = at(Layout::lm_work);

  Bump ba = Bump::over(lm_base, lm_bytes);
  Scratch attn_s{};
  attn_s.h = h_ptr;
  attn_s.prefix_kv = kv_ptr;
  attn_s.capture = s.capture_saliency ? &cap : nullptr;
  attn_s.qkv = ba.alloc<__nv_bfloat16>(std::size_t(s.rows) * qkv_rows);
  attn_s.attn = ba.alloc<__nv_bfloat16>(std::size_t(s.rows) * q_heads * head_dim);
  attn_s.normed = ba.alloc<__nv_bfloat16>(std::size_t(plan.attn_chunk) * hidden);
  attn_s.out = attn_s.normed;  // normed is dead before o_proj writes out
  attn_s.coded = ba.alloc<std::byte>(linear::coded_bytes(linear::Format::int8, linear::Input::plain, plan.attn_chunk, q_heads * head_dim));
  attn_s.w_unpack = w4 ? ba.alloc<std::int8_t>(std::size_t(qkv_rows) * hidden) : nullptr;

  Bump bg = Bump::over(lm_base, lm_bytes);
  Scratch gate_s{};
  gate_s.h = h_ptr;
  gate_s.gate_up = bg.alloc<__nv_bfloat16>(std::size_t(plan.mlp_chunk_rows) * ffn);
  gate_s.normed = gate_s.gate_up;  // dead after quantize writes coded, before multiply_swiglu writes gate_up
  gate_s.w_unpack = w4 ? bg.alloc<std::int8_t>(std::size_t(2) * ffn * hidden) : nullptr;
  gate_s.coded = bg.alloc<std::byte>(linear::coded_bytes(linear::Format::int8, linear::Input::plain, plan.mlp_chunk_rows, hidden));

  Bump bd = Bump::over(lm_base, lm_bytes);
  Scratch down_s{};
  down_s.h = h_ptr;
  down_s.gate_up = bd.alloc<__nv_bfloat16>(std::size_t(plan.mlp_chunk_rows) * ffn);  // same offset 0 as gate_s.gate_up
  down_s.out = down_s.gate_up;  // dead after quantize reads gate_up into coded, before multiply writes out
  down_s.w_unpack = w4 ? bd.alloc<std::int8_t>(std::size_t(hidden) * ffn) : nullptr;
  down_s.coded = bd.alloc<std::byte>(linear::coded_bytes(linear::Format::int8, linear::Input::swiglu, plan.mlp_chunk_rows, ffn));

  const Rows rows{.rows = s.rows, .prefix_rows = s.prefix_rows, .cached_rows = cached_rows, .segments = segments,
                  .clips = int(s.segments.size()) - 1, .rope = upload(s.rope, at(Layout::rope), stream)};

  const auto exec_layer = [&](int layer, const std::byte* slot) {
    if (w4)
      run_layer_w4_budgeted(layer, layer_w4_at(slot), rows, attn_s, gate_s, down_s, plan.attn_chunk, plan.mlp_chunk_rows,
                            plan.is_single_kv_slot, stream);
    else
      run_layer_budgeted(layer, layer_at(slot), rows, attn_s, gate_s, down_s, plan.attn_chunk, plan.mlp_chunk_rows,
                         plan.is_single_kv_slot, stream);
    if (layer < 3 && !s.vision.empty()) {
      __nv_bfloat16* ds_ptr = vout.deepstack[layer];
      if (plan.offload_ds12 && layer > 0) {
        const auto& src = (layer == 1) ? ds1_host : ds2_host;
        CUDA_CHECK(cudaMemcpyAsync(vout.deepstack[0], src.data(), src.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        ds_ptr = vout.deepstack[0];
      }
      scatter(Scatter::add, h_ptr, ds_ptr, vision, int(s.vision.size()), stream);
    }
  };

  if (pinned_ring) {
    for (int layer = 0; layer < layers; ++layer) {
      const std::byte* slot = pinned_ring->acquire(lm_piece_offset + layer);
      exec_layer(layer, slot);
      pinned_ring->release(lm_piece_offset + layer);
    }
    pinned_ring.reset();
  } else {
    stream_layers_pageable(e, at(Layout::ring), stream, exec_layer);
  }

  auto* const final_out = reinterpret_cast<__nv_bfloat16*>(lm_base);
  to_bf16(h_ptr, final_out, std::size_t(s.rows) * hidden, stream);

  // Stage states (+ optional prefix_kv) through a reusable Pinned D2H buffer to avoid pageable page faults.
  const std::size_t states_bytes = std::size_t(s.rows) * hidden * sizeof(__nv_bfloat16);
  const std::size_t kv_bytes = (s.prefix_rows > 0 && need_kv) ? l.slots[Layout::prefix_kv].bytes : 0;
  const std::size_t need_d2h = states_bytes + kv_bytes;
  if (!e.d2h_stage || e.d2h_stage->size() < need_d2h) {
    try {
      e.d2h_stage = std::make_unique<Pinned>(need_d2h);
    } catch (const std::exception&) {
      e.d2h_stage.reset();
    }
  }

  PassOut out;
  out.states.resize(std::size_t(s.rows) * hidden);
  if (kv_bytes > 0) prefix_kv.resize(kv_bytes / sizeof(__nv_bfloat16));
  if (s.capture_saliency) {
    const std::size_t n = std::size_t(cached_rows) + s.capture_clip_rows;
    out.attn_l24.resize(n);
    out.attn_l40.resize(n);
    CUDA_CHECK(cudaMemcpyAsync(out.attn_l24.data(), cap.l24, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(out.attn_l40.data(), cap.l40, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
  }

  if (e.d2h_stage && e.d2h_stage->size() >= need_d2h) {
    std::byte *d2h_states = e.d2h_stage->data(), *d2h_kv = d2h_states + states_bytes;
    CUDA_CHECK(cudaMemcpyAsync(d2h_states, final_out, states_bytes, cudaMemcpyDeviceToHost, stream));
    if (kv_bytes > 0) CUDA_CHECK(cudaMemcpyAsync(d2h_kv, kv_ptr, kv_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::memcpy(out.states.data(), d2h_states, states_bytes);
    if (kv_bytes > 0) std::memcpy(prefix_kv.data(), d2h_kv, kv_bytes);
  } else {
    CUDA_CHECK(cudaMemcpyAsync(out.states.data(), final_out, states_bytes, cudaMemcpyDeviceToHost, stream));
    if (kv_bytes > 0) CUDA_CHECK(cudaMemcpyAsync(prefix_kv.data(), kv_ptr, kv_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  return out;
}

std::size_t clips_per_pass(const Encoder& e, int prefix_rows, int clip_rows, std::size_t clips, bool save_prefix) {
  std::size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  const std::size_t budget = effective_budget(e.vram_budget);
  const std::size_t avail = budget > 0 ? std::min(free_vram, budget) : free_vram;
  const PassPlan p =
      make_pass_plan(e.host.precision, prefix_rows + clip_rows, prefix_rows + clip_rows, 0, prefix_rows,
                     save_prefix || clips > 1, budget, total_vram);
  const std::size_t kv_layers = p.is_single_kv_slot ? 1 : layers;
  const std::size_t unpack = e.host.precision == WeightPrecision::int4 ? std::size_t(2) * ffn * hidden : 0;
  const std::size_t fixed = std::size_t(p.ring_slots) * e.host.pieces.slot_bytes +
                            kv_layers * 2 * kv_heads * prefix_rows * head_dim * 2 +
                            std::size_t(p.mlp_chunk_rows) * (ffn * 2 + hidden * 2 + hidden) + unpack + (std::size_t(256) << 20);
  const std::size_t per_row =
      std::size_t(hidden) * sizeof(float) + std::size_t(qkv_rows + q_heads * head_dim) * 2 + 3 * row_bytes;
  if (avail <= fixed) return 1;
  return std::clamp<std::size_t>((avail - fixed) / per_row / std::max(clip_rows, 1), 1, clips);
}

}  // namespace

WeightPrecision default_precision() {
  const std::string env = parse::ascii_lower(parse::env_var_any("TELA_TEXT_QUANT", "H3_TEXT_QUANT"));
  if (env == "int4" || env == "w4" || env == "w4a16") return WeightPrecision::int4;
  return WeightPrecision::int8;
}

void Close::operator()(Encoder* encoder) const { delete encoder; }

std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer,
                                     WeightPrecision precision) {
  return std::unique_ptr<Encoder, Close>(new Encoder(checkpoint, tokenizer, precision));
}

std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer) {
  return open(checkpoint, tokenizer, default_precision());
}

void set_vram_budget(Encoder& encoder, std::size_t bytes) { encoder.vram_budget = bytes; }
void release_scratch(Encoder& encoder) { encoder.arena.release(); }

std::size_t estimate_vram_bytes(WeightPrecision precision, int rows, int vision_rows, int cached_rows,
                                std::size_t vram_budget, bool save_prefix) {
  std::size_t free_vram = 0, total_vram = 0;
  if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) total_vram = std::size_t(24) << 30;
  const int patches = std::max(vision_rows, 0) * (merge * merge);
  const PassPlan p =
      make_pass_plan(precision, rows, vision_rows, patches, cached_rows, save_prefix, effective_budget(vram_budget), total_vram);
  const std::size_t slot_bytes = precision == WeightPrecision::int4 ? k_w4_layer_slot_bytes : k_i8_layer_slot_bytes;
  const std::size_t ring_bytes = std::size_t(p.ring_slots) * slot_bytes;
  const std::size_t kv_bytes = std::size_t(p.is_single_kv_slot ? 1 : layers) * 2 * kv_heads * cached_rows * head_dim * 2;
  const std::size_t ds_one = std::size_t(std::max(vision_rows, 0)) * row_bytes;
  const int work_patches = (p.max_vision_patches > 0) ? std::min(patches, p.max_vision_patches) : patches;
  const std::size_t vision_scratch =
      std::size_t(patches) * vision_hidden * sizeof(float) +
      std::size_t(work_patches) * (std::size_t(vision_ffn + 1280) * 4 + std::size_t(4 * vision_hidden) * 2 + 288) +
      (std::size_t(100) << 20);
  const std::size_t phase0 = ring_bytes + kv_bytes + 4 * ds_one + vision_scratch;
  const std::size_t lm_ds = p.offload_ds12 ? ds_one : 3 * ds_one;
  const std::size_t h_bytes = std::size_t(std::max(rows, 1)) * hidden * sizeof(float);
  const std::size_t lm_work = measure_lm_work(precision, std::max(rows, 1), p.attn_chunk, p.mlp_chunk_rows);
  const std::size_t phase2 = ring_bytes + kv_bytes + lm_ds + h_bytes + lm_work + std::size_t(rows) * 512;
  return std::max(phase0, phase2);
}

Batch encode(Encoder& e, std::span<const Picture> sheets, std::span<const Clip> clips, std::optional<Prefix> cached,
             cudaStream_t stream, bool save_prefix, std::string_view picture_label) {
  if (clips.empty()) throw std::invalid_argument("text_encoder::encode: clips must not be empty");

  const Tokens head = sheets.empty() ? Tokens{} : present(e.tokenizer, sheets, picture_label);
  const std::vector<std::uint8_t> prefix_vkeep = sheets.empty() ? std::vector<std::uint8_t>{} : build_prefix_vkeep(sheets, head);
  const std::vector<std::uint8_t> prefix_tags = filter_tags(head, prefix_vkeep);
  std::vector<std::int32_t> prefix_vrows;
  kept_vision_meta(head, prefix_vkeep, 0, prefix_vrows);

  const std::vector<std::pair<int, int>> head_grids = extract_grids(head);
  const std::uint64_t head_digest = sheets.empty() ? 0ull : sheet_pixel_digest(sheets);

  Batch out;
  const bool is_cached = sheets.empty() ||
                         (cached && !cached->kv.empty() && cached->ids == head.ids &&
                          cached->vision_keep == prefix_vkeep && cached->grids == head_grids &&
                          cached->pixel_digest == head_digest);
  if (!sheets.empty() && is_cached) out.prefix = std::move(*cached);
  out.prefix.rows = int(prefix_tags.size());
  out.prefix.ids = head.ids;
  out.prefix.tags = prefix_tags;
  out.prefix.position = head.next;
  out.prefix.vision_keep = prefix_vkeep;
  out.prefix.grids = head_grids;
  out.prefix.pixel_digest = head_digest;

  std::vector<Tokens> tokens;
  std::vector<std::vector<std::uint8_t>> clip_tags;
  tokens.reserve(clips.size());
  clip_tags.reserve(clips.size());
  int widest = 0;
  bool any_capture = false;
  for (const Clip& c : clips) {
    tokens.push_back(present(e.tokenizer, c, int(head.ids.size()), head.next));
    clip_tags.push_back(filter_tags(tokens.back(), c.vision_keep));
    widest = std::max(widest, int(clip_tags.back().size()));
    any_capture = any_capture || c.capture_saliency;
  }
  const TensorView& embed_view = e.file.at("model.embed_tokens.weight");
  if (embed_view.dtype != Dtype::bf16)
    throw std::runtime_error("text encoder: model.embed_tokens.weight must be BF16, got " +
                             std::string(dtype_name(embed_view.dtype)));
  const std::byte* table = embed_view.data;
  const std::size_t step = any_capture ? 1 : clips_per_pass(e, out.prefix.rows, widest, clips.size(), save_prefix);

  for (std::size_t first = 0; first < clips.size(); first += step) {
    const bool computes_prefix = first == 0 && !is_cached;
    Stack s;
    if (computes_prefix) {
      append_rows(s, head, sheets, false, table, prefix_vkeep);
      s.prefix_rows = s.rows;
    }
    s.segments.push_back(0);
    for (std::size_t c = first; c < std::min(first + step, clips.size()); ++c) {
      append_rows(s, tokens[c], clips[c].guide, true, table, clips[c].vision_keep);
      s.segments.push_back(s.rows - s.prefix_rows);
    }
    std::vector<std::int32_t> clip_vrows;
    if (clips[first].capture_saliency) {
      int prompt_begin = 0;
      kept_vision_meta(tokens[first], clips[first].vision_keep, out.prefix.rows, clip_vrows, &prompt_begin);
      s.capture_saliency = true;
      s.capture_prompt_begin = prompt_begin;
      s.capture_clip_rows = int(clip_tags[first].size());
    }
    const bool need_kv = save_prefix || (first + step < clips.size());
    const PassOut pass = run_pass(e, e.arena, s, out.prefix.rows, out.prefix.kv, need_kv, stream);
    if (computes_prefix) out.prefix.states.assign(pass.states.begin(), pass.states.begin() + std::size_t(s.prefix_rows) * hidden);
    for (std::size_t c = first, k = 0; c < std::min(first + step, clips.size()); ++c, ++k) {
      Prompt p; p.states = out.prefix.states; p.tags = out.prefix.tags;
      const auto begin = pass.states.begin() + std::size_t(s.prefix_rows + s.segments[k]) * hidden;
      const std::size_t kept_n = clip_tags[c].size();
      p.states.insert(p.states.end(), begin, begin + kept_n * hidden);
      p.tags.insert(p.tags.end(), clip_tags[c].begin(), clip_tags[c].end());
      if (clips[c].capture_saliency && k == 0) {
        p.attn_l24 = pass.attn_l24;
        p.attn_l40 = pass.attn_l40;
        p.vision_rows = prefix_vrows;
        p.sheet_vision_count = int(prefix_vrows.size());
        p.vision_rows.insert(p.vision_rows.end(), clip_vrows.begin(), clip_vrows.end());
      }
      out.prompts.push_back(std::move(p));
    }
  }
  if (!save_prefix) out.prefix.kv.clear();
  return out;
}

Batch encode(Encoder& e, const Picture& sheet, std::span<const Clip> clips, std::optional<Prefix> cached,
             cudaStream_t stream, bool save_prefix, std::string_view picture_label) {
  return encode(e, std::span(&sheet, 1), clips, std::move(cached), stream, save_prefix, picture_label);
}

}  // namespace h3::text_encoder
