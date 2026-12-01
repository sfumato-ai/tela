#include "lora/ref_branch.h"
#include "lora/lora.h"
#include "lora/lora_internal.cuh"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/safetensors.h"

#include <algorithm>
#include <format>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace h3::lora {
namespace {

using model::block_count;
using model::ffn;
using model::head_dim;
using model::heads;
using model::hidden;

constexpr std::size_t align_bytes = 256;
constexpr int strip_max = 1024;
constexpr int inner_dim = heads * head_dim;
constexpr int qkv_dim = 3 * inner_dim;

struct TargetSpec { const char* suffix; int out_rows, in_cols; };
constexpr std::array<TargetSpec, 6> targets = {{
    {"attn.to_q", inner_dim, hidden}, {"attn.to_k", inner_dim, hidden}, {"attn.to_v", inner_dim, hidden},
    {"attn.to_out.0", hidden, inner_dim}, {"ff.net.0.proj", 2 * ffn, hidden}, {"ff.net.2", hidden, ffn},
}};

void run_pair(const RefPair& p, const __nv_bfloat16* x, int rows, std::int64_t ldx, __nv_bfloat16* y, std::int64_t ldy,
              float beta, __nv_bfloat16* mid, void* ws, cudaStream_t stream) {
  if (!p || rows <= 0) return;
  detail::bf16_gemm(x, p.a, mid, rows, p.rank, p.cols, ldx, p.rank, 1.f, 0.f, ws, detail::kBlasWsBytes, stream);
  detail::bf16_gemm(mid, p.b, y, rows, p.rows, p.rank, p.rank, ldy, p.scale, beta, ws, detail::kBlasWsBytes, stream);
}

struct ScratchView {
  std::byte* ring = nullptr;
  __nv_bfloat16 *act = nullptr, *mid = nullptr;
  void* blas_ws = nullptr;
};

ScratchView carve_scratch(Bump& b, std::size_t slot_stride_bytes, int max_rank) {
  return {
      .ring = b.alloc<std::byte>(2 * slot_stride_bytes, align_bytes),
      .act = b.alloc<__nv_bfloat16>(std::size_t(strip_max) * ffn, align_bytes),
      .mid = b.alloc<__nv_bfloat16>(std::size_t(strip_max) * std::max(1, max_rank), align_bytes),
      .blas_ws = b.alloc<std::byte>(detail::kBlasWsBytes, align_bytes),
  };
}

void run_out(const RefPair& out, const __nv_bfloat16* attn, int ref_begin, int ref_end, __nv_bfloat16* y,
             const linear::Gate* gate, const ScratchView& sv, cudaStream_t stream) {
  if (!out || ref_end <= ref_begin) return;
  for (int r0 = ref_begin; r0 < ref_end; r0 += strip_max) {
    const int m = std::min(strip_max, ref_end - r0);
    const __nv_bfloat16* in = attn + std::size_t(r0) * inner_dim;
    if (gate) {
      run_pair(out, in, m, inner_dim, sv.act, hidden, 0.f, sv.mid, sv.blas_ws, stream);
      detail::gate_slice(*gate, sv.act, gate->begin + r0, m, hidden, stream);
    } else {
      run_pair(out, in, m, inner_dim, y + std::size_t(r0) * hidden, hidden, 1.f, sv.mid, sv.blas_ws, stream);
    }
  }
}

void run_fc2(const RefPair& fc2, const __nv_bfloat16* fc1_chunk, int chunk_begin, int chunk_rows, int ref_begin,
             int ref_end, __nv_bfloat16* y_chunk, const linear::Gate* gate, const ScratchView& sv, cudaStream_t stream,
             linear::Input input) {
  const int r_lo = std::max(chunk_begin, ref_begin), r_hi = std::min(chunk_begin + chunk_rows, ref_end);
  if (!fc2 || r_hi <= r_lo) return;
  const bool is_swiglu = (input == linear::Input::swiglu);
  const int step_rows = (gate && is_swiglu) ? (strip_max / 2) : strip_max;
  for (int r0 = r_lo; r0 < r_hi; r0 += step_rows) {
    const int m = std::min(step_rows, r_hi - r0);
    const __nv_bfloat16* in = fc1_chunk + std::size_t(r0 - chunk_begin) * ffn;
    if (is_swiglu) { swiglu_strip(fc1_chunk, r0 - chunk_begin, m, ffn, sv.act, stream); in = sv.act; }
    if (gate) {
      __nv_bfloat16* delta = is_swiglu ? (sv.act + std::size_t(m) * ffn) : sv.act;
      run_pair(fc2, in, m, ffn, delta, hidden, 0.f, sv.mid, sv.blas_ws, stream);
      detail::gate_slice(*gate, delta, gate->begin + (r0 - chunk_begin), m, hidden, stream);
    } else {
      run_pair(fc2, in, m, ffn, y_chunk + std::size_t(r0 - chunk_begin) * hidden, hidden, 1.f, sv.mid, sv.blas_ws, stream);
    }
  }
}

}

std::unique_ptr<RefBranch> RefBranch::open(const std::filesystem::path& file, float strength) {
  auto rb = std::unique_ptr<RefBranch>(new RefBranch());
  rb->path_ = file;
  rb->strength_ = strength;
  rb->piece_index_.fill(-1);

  const Safetensors st(file);
  std::optional<float> meta_alpha;
  if (const auto it = st.metadata().find("lora_alpha"); it != st.metadata().end() && !it->second.empty())
    meta_alpha = std::stof(it->second);

  std::unordered_set<std::string> consumed;
  struct CopyJob { std::string a, b; std::size_t a_off, b_off, a_n, b_n; };
  std::vector<CopyJob> jobs;
  std::size_t total_host = 0;

  for (int b = 0; b < block_count; ++b) {
    BlockMeta& bm = rb->blocks_[b];
    bm.host_off = total_host;
    std::size_t off = 0;
    for (int s = 0; s < 6; ++s) {
      const std::string key = "transformer_blocks." + std::to_string(b) + "." + targets[s].suffix;
      const std::string a_name = key + ".lora_A.weight", b_name = key + ".lora_B.weight", alpha_name = key + ".alpha";
      if (!st.has(a_name)) continue;
      if (!st.has(b_name)) throw std::runtime_error(file.string() + ": missing " + b_name);
      const TensorView &va = st.at(a_name), &vb = st.at(b_name);
      if (va.shape.size() != 2 || vb.shape.size() != 2)
        throw std::runtime_error(file.string() + ": non-2D LoRA tensor at " + key);
      const int rank = int(va.shape[0]);
      if (rank < 1 || va.shape[1] != targets[s].in_cols || vb.shape[0] != targets[s].out_rows || vb.shape[1] != rank)
        throw std::runtime_error(file.string() + ": shape mismatch at " + key);
      float alpha = meta_alpha.value_or(float(rank));
      if (st.has(alpha_name)) { read_into(st, alpha_name, &alpha, 1); consumed.insert(alpha_name); }
      consumed.insert(a_name);
      consumed.insert(b_name);

      SlotMeta& sm = bm.slots[s];
      sm = {.a_off = off, .rows = targets[s].out_rows, .cols = targets[s].in_cols, .rank = rank,
            .scale = strength * alpha / float(rank)};
      off = round_up(off + std::size_t(rank) * sm.cols * sizeof(__nv_bfloat16), align_bytes);
      sm.b_off = off;
      off = round_up(off + std::size_t(sm.rows) * rank * sizeof(__nv_bfloat16), align_bytes);
      rb->max_rank_ = std::max(rb->max_rank_, rank);
      jobs.push_back({a_name, b_name, bm.host_off + sm.a_off, bm.host_off + sm.b_off,
                      std::size_t(rank) * sm.cols, std::size_t(sm.rows) * rank});
    }
    bm.bytes = off;
    rb->slot_bytes_ = std::max(rb->slot_bytes_, off);
    total_host += off;
  }

  for (const std::string& name : st.names())
    if (!consumed.contains(name))
      throw std::runtime_error(file.string() + ": unexpected tensor '" + name + "' in ref-row LoRA");
  if (total_host == 0)
    throw std::runtime_error(file.string() + ": contains no MiniMax-H3 transformer_blocks LoRA weights");

  constexpr std::size_t k_pin_headroom_bytes = std::size_t(512) << 20;
  const std::size_t avail_bytes = os::host_mem_available_bytes();
  if (avail_bytes > 0 && total_host + k_pin_headroom_bytes > avail_bytes) {
    throw std::runtime_error(std::format(
        "{}: ref-row LoRA needs {:.1f} MiB pinned host RAM + {:.0f} MiB headroom, only {:.1f} MiB available",
        file.string(), double(total_host) / (1024.0 * 1024.0), double(k_pin_headroom_bytes) / (1024.0 * 1024.0),
        double(avail_bytes) / (1024.0 * 1024.0)));
  }
  rb->pinned_ = std::make_unique<Pinned>(total_host);
  const int n_threads = std::min<int>(8, std::max<int>(1, int(std::thread::hardware_concurrency())));
  std::vector<std::thread> workers;
  std::mutex err_mu;
  std::exception_ptr worker_err;
  for (int t = 0; t < n_threads; ++t) {
    workers.emplace_back([&, t] {
      try {
        for (std::size_t i = std::size_t(t); i < jobs.size(); i += std::size_t(n_threads)) {
          read_into(st, jobs[i].a, reinterpret_cast<__nv_bfloat16*>(rb->pinned_->data() + jobs[i].a_off), jobs[i].a_n);
          read_into(st, jobs[i].b, reinterpret_cast<__nv_bfloat16*>(rb->pinned_->data() + jobs[i].b_off), jobs[i].b_n);
        }
      } catch (...) {
        std::lock_guard<std::mutex> lock(err_mu);
        if (!worker_err) worker_err = std::current_exception();
      }
    });
  }
  for (std::thread& w : workers) w.join();
  if (worker_err) std::rethrow_exception(worker_err);

  rb->slot_stride_ = round_up(rb->slot_bytes_, align_bytes);
  for (int b = 0; b < block_count; ++b) {
    if (rb->blocks_[b].bytes == 0) continue;
    rb->piece_index_[b] = int(rb->active_blocks_.size());
    rb->active_blocks_.push_back(b);
  }
  return rb;
}

RefBranch::~RefBranch() {
  if (copy_stream_) cudaStreamSynchronize(copy_stream_);  // perf-lint-ok: drain copy stream in destructor
  if (start_ev_) cudaEventDestroy(start_ev_);
  for (cudaEvent_t e : copied_) if (e) cudaEventDestroy(e);
  for (cudaEvent_t e : freed_) if (e) cudaEventDestroy(e);
  if (copy_stream_) cudaStreamDestroy(copy_stream_);
}

void RefBranch::ensure_stream() {
  if (copy_stream_) return;
  CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&start_ev_, cudaEventDisableTiming));
  for (int i = 0; i < 2; ++i) {
    CUDA_CHECK(cudaEventCreateWithFlags(&copied_[i], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&freed_[i], cudaEventDisableTiming));
  }
}

void RefBranch::issue_copies() {
  const int remaining = int(active_blocks_.size()) - ring_start_;
  for (; issued_ < remaining && issued_ < released_ + 2; ++issued_) {
    const int slot = issued_ & 1;
    if (issued_ >= 2) CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, freed_[slot]));
    const BlockMeta& bm = blocks_[active_blocks_[ring_start_ + issued_]];
    CUDA_CHECK(cudaMemcpyAsync(ring_base_ + std::size_t(slot) * slot_stride_, pinned_->data() + bm.host_off,
                               bm.bytes, cudaMemcpyHostToDevice, copy_stream_));
    CUDA_CHECK(cudaEventRecord(copied_[slot], copy_stream_));
  }
}

std::size_t RefBranch::scratch_bytes(int ref_rows) const {
  if (ref_rows <= 0 || slot_stride_ == 0) return 0;
  Bump b = Bump::measure();
  carve_scratch(b, slot_stride_, max_rank_);
  return b.bytes();
}

RefBlock RefBranch::acquire(int block, void* scratch, cudaStream_t compute) {
  if (!has_block(block)) return {};
  ensure_stream();
  const int idx = piece_index_[block];
  auto* ring_base = static_cast<std::byte*>(scratch);
  if (ring_base_ != ring_base || idx != ring_next_ || compute_ != compute) {
    if (issued_ > released_) CUDA_CHECK(cudaStreamSynchronize(copy_stream_));  // perf-lint-ok: cold ring reset on scratch/stream switch
    CUDA_CHECK(cudaEventRecord(start_ev_, compute));
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, start_ev_));
    ring_base_ = ring_base; compute_ = compute; ring_start_ = idx; ring_next_ = idx; issued_ = 0; released_ = 0;
    issue_copies();
  }
  issue_copies();
  const int slot = (idx - ring_start_) & 1;
  CUDA_CHECK(cudaStreamWaitEvent(compute, copied_[slot]));
  const std::byte* slot_ptr = ring_base_ + std::size_t(slot) * slot_stride_;
  const BlockMeta& bm = blocks_[block];
  auto pair_at = [&](int s) -> RefPair {
    const SlotMeta& sm = bm.slots[s];
    return sm.rank ? RefPair{reinterpret_cast<const __nv_bfloat16*>(slot_ptr + sm.a_off),
                             reinterpret_cast<const __nv_bfloat16*>(slot_ptr + sm.b_off), sm.rows, sm.cols, sm.rank, sm.scale}
                   : RefPair{};
  };
  return {pair_at(0), pair_at(1), pair_at(2), pair_at(3), pair_at(4), pair_at(5)};
}

void RefBranch::sync() const {
  if (copy_stream_) CUDA_CHECK(cudaStreamSynchronize(copy_stream_));  // perf-lint-ok: explicit cold drain before teardown/reuse
  ring_next_ = -1; issued_ = 0; released_ = 0;
}

void RefBranch::release(int block, cudaStream_t compute) {
  if (!has_block(block)) return;
  const int idx = piece_index_[block];
  if (copy_stream_ && idx == ring_next_) {
    CUDA_CHECK(cudaEventRecord(freed_[(idx - ring_start_) & 1], compute));
    ++released_; ++ring_next_;
    issue_copies();
  }
}

void RefBranch::add_qkv(const RefBlock& blk, const linear::Norm& norm1, const __nv_bfloat16* h, int ref_begin, int ref_end,
                        __nv_bfloat16* qkv, void* scratch, cudaStream_t stream, int qkv_row_offset) const {
  if (!blk.has_qkv() || ref_end <= ref_begin) return;
  Bump b = Bump::over(scratch, scratch_bytes(ref_end - ref_begin));
  const ScratchView sv = carve_scratch(b, slot_stride_, max_rank_);
  linear::Norm no_res = norm1;
  no_res.residual = std::nullopt;
  for (int r0 = ref_begin; r0 < ref_end; r0 += strip_max) {
    const int m = std::min(strip_max, ref_end - r0);
    norm_slice(no_res, const_cast<__nv_bfloat16*>(h), r0, m, hidden, sv.act, stream);
    __nv_bfloat16* qkv_row = qkv + std::size_t(r0 - qkv_row_offset) * qkv_dim;
    run_pair(blk.q, sv.act, m, hidden, qkv_row, qkv_dim, 1.f, sv.mid, sv.blas_ws, stream);
    run_pair(blk.k, sv.act, m, hidden, qkv_row + inner_dim, qkv_dim, 1.f, sv.mid, sv.blas_ws, stream);
    run_pair(blk.v, sv.act, m, hidden, qkv_row + 2 * inner_dim, qkv_dim, 1.f, sv.mid, sv.blas_ws, stream);
  }
}

void RefBranch::add_out(const RefBlock& blk, const __nv_bfloat16* attn, int ref_begin, int ref_end,
                        __nv_bfloat16* y, void* scratch, cudaStream_t stream) const {
  if (!blk.out || ref_end <= ref_begin) return;
  Bump b = Bump::over(scratch, scratch_bytes(ref_end - ref_begin));
  run_out(blk.out, attn, ref_begin, ref_end, y, nullptr, carve_scratch(b, slot_stride_, max_rank_), stream);
}

void RefBranch::add_out_gate(const RefBlock& blk, const __nv_bfloat16* attn, int ref_begin, int ref_end,
                             const linear::Gate& gate, void* scratch, cudaStream_t stream) const {
  if (!blk.out || ref_end <= ref_begin) return;
  Bump b = Bump::over(scratch, scratch_bytes(ref_end - ref_begin));
  run_out(blk.out, attn, ref_begin, ref_end, nullptr, &gate, carve_scratch(b, slot_stride_, max_rank_), stream);
}

void RefBranch::add_fc1(const RefBlock& blk, const linear::Norm& norm2, const __nv_bfloat16* h, int chunk_begin, int chunk_rows,
                        int ref_begin, int ref_end, __nv_bfloat16* fc1_chunk, void* scratch, cudaStream_t stream) const {
  const int r_lo = std::max(chunk_begin, ref_begin), r_hi = std::min(chunk_begin + chunk_rows, ref_end);
  if (!blk.fc1 || r_hi <= r_lo) return;
  Bump b = Bump::over(scratch, scratch_bytes(r_hi - r_lo));
  const ScratchView sv = carve_scratch(b, slot_stride_, max_rank_);
  linear::Norm no_res = norm2;
  no_res.residual = std::nullopt;
  for (int r0 = r_lo; r0 < r_hi; r0 += strip_max) {
    const int m = std::min(strip_max, r_hi - r0);
    norm_slice(no_res, const_cast<__nv_bfloat16*>(h), r0, m, hidden, sv.act, stream);
    run_pair(blk.fc1, sv.act, m, hidden, fc1_chunk + std::size_t(r0 - chunk_begin) * (2 * ffn), 2 * ffn,
             1.f, sv.mid, sv.blas_ws, stream);
  }
}

void RefBranch::add_fc2(const RefBlock& blk, const __nv_bfloat16* fc1_chunk, int chunk_begin, int chunk_rows,
                        int ref_begin, int ref_end, __nv_bfloat16* y_chunk, void* scratch, cudaStream_t stream,
                        linear::Input input) const {
  const int r_lo = std::max(chunk_begin, ref_begin), r_hi = std::min(chunk_begin + chunk_rows, ref_end);
  if (!blk.fc2 || r_hi <= r_lo) return;
  Bump b = Bump::over(scratch, scratch_bytes(r_hi - r_lo));
  run_fc2(blk.fc2, fc1_chunk, chunk_begin, chunk_rows, ref_begin, ref_end, y_chunk, nullptr,
          carve_scratch(b, slot_stride_, max_rank_), stream, input);
}

void RefBranch::add_fc2_gate(const RefBlock& blk, const __nv_bfloat16* fc1_chunk, int chunk_begin, int chunk_rows,
                             int ref_begin, int ref_end, const linear::Gate& gate, void* scratch, cudaStream_t stream,
                             linear::Input input) const {
  const int r_lo = std::max(chunk_begin, ref_begin), r_hi = std::min(chunk_begin + chunk_rows, ref_end);
  if (!blk.fc2 || r_hi <= r_lo) return;
  Bump b = Bump::over(scratch, scratch_bytes(r_hi - r_lo));
  run_fc2(blk.fc2, fc1_chunk, chunk_begin, chunk_rows, ref_begin, ref_end, nullptr, &gate,
          carve_scratch(b, slot_stride_, max_rank_), stream, input);
}

}
