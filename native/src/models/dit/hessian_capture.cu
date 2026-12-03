#include "models/dit/hessian_capture.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace h3::model::hessian {
namespace {

constexpr std::size_t k_blas_ws_bytes = 16ull << 20;
constexpr std::size_t k_stage_bytes = 16ull << 20;
constexpr int k_threads = 256;

std::uint32_t pcg32_host(std::uint64_t key) {
  std::uint32_t state = static_cast<std::uint32_t>(key ^ (key >> 32)) * 747796405u + 2891336453u;
  std::uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

__global__ void accum_sum_sq_f64_kernel(const __nv_bfloat16* __restrict__ x, double* __restrict__ sum_sq, int rows,
                                        int cols) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= cols) return;
  double acc = 0.0;
  for (int r = 0; r < rows; ++r) {
    const double v = static_cast<double>(__bfloat162float(x[std::size_t(r) * cols + col]));
    acc += v * v;
  }
  sum_sq[col] += acc;
}

__global__ void pack_upper_tri_chunk_kernel(const float* __restrict__ gram, float* __restrict__ dst, int dim,
                                            int row_begin, int row_end, std::size_t base_offset) {
  const int r_local = blockIdx.x;
  const int r = row_begin + r_local;
  if (r >= row_end) return;
  const std::size_t row_off =
      (std::size_t(r) * dim - (std::size_t(r) * (r - 1)) / 2) - base_offset;
  const int len = dim - r;
  for (int c = threadIdx.x; c < len; c += blockDim.x) {
    const int col = r + c;
    const float v = (r == col) ? gram[std::size_t(r) * dim + col]
                               : 0.5f * (gram[std::size_t(r) * dim + col] + gram[std::size_t(col) * dim + r]);
    dst[row_off + c] = v;
  }
}

__global__ void gather_rows_bf16_kernel(const __nv_bfloat16* __restrict__ src, const int* __restrict__ row_idx,
                                        __nv_bfloat16* __restrict__ dst, int count, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(count) * cols;
  if (idx >= total) return;
  const int i = static_cast<int>(idx / std::size_t(cols));
  const int c = static_cast<int>(idx % std::size_t(cols));
  dst[idx] = src[std::size_t(row_idx[i]) * cols + c];
}

template <class T>
__global__ void unpack_upper_tri_kernel(const float* __restrict__ tri, T* __restrict__ full, int dim) {
  const int r = blockIdx.x;
  if (r >= dim) return;
  const std::size_t row_off = std::size_t(r) * dim - (std::size_t(r) * (r - 1)) / 2;
  const int len = dim - r;
  for (int off = threadIdx.x; off < len; off += blockDim.x) {
    const int c = r + off;
    const T v = static_cast<T>(tri[row_off + off]);
    full[std::size_t(r) * dim + c] = v;
    full[std::size_t(c) * dim + r] = v;
  }
}

std::string modality_dir_name(Modality mod) { return mod == Modality::audio ? "audio" : "video"; }

template <class T>
double trace_of(std::span<const T> mat, int dim, bool packed_upper) {
  double tr = 0.0;
  if (packed_upper) {
    std::size_t off = 0;
    for (int r = 0; r < dim; ++r) {
      tr += static_cast<double>(mat[off]);
      off += static_cast<std::size_t>(dim - r);
    }
  } else {
    for (int r = 0; r < dim; ++r) tr += static_cast<double>(mat[std::size_t(r) * dim + r]);
  }
  return tr;
}

template <class T>
void blend_impl(std::span<const T> h_v, std::span<const T> h_a, int dim, double lambda, std::vector<T>& out,
                bool packed_upper) {
  const std::size_t expected = packed_upper ? upper_tri_elems(dim) : (std::size_t(dim) * dim);
  if (dim <= 0 || h_v.size() != expected || h_a.size() != expected)
    throw std::invalid_argument("hessian::blend_audio_video_hessian: dimension mismatch");
  const double tr_v = std::max(trace_of(h_v, dim, packed_upper), 1e-12);
  const double tr_a = std::max(trace_of(h_a, dim, packed_upper), 1e-12);
  const double sv = 1.0 / tr_v;
  const double sa = lambda / tr_a;
  out.resize(expected);
  for (std::size_t i = 0; i < expected; ++i)
    out[i] = static_cast<T>(static_cast<double>(h_v[i]) * sv + static_cast<double>(h_a[i]) * sa);
}

}

std::vector<LayerSpec> default_dit_layers(int block_count) {
  static constexpr std::pair<const char*, int> k_kinds[4] = {
      {"attn.qkv_proj", 5376},
      {"attn.out_proj", 7168},
      {"mlp.fc1", 5376},
      {"mlp.fc2", 14336},
  };
  std::vector<LayerSpec> out;
  out.reserve(std::size_t(block_count) * 4);
  for (int b = 0; b < block_count; ++b) {
    for (const auto& [suf, dim] : k_kinds) {
      out.push_back(LayerSpec{.name = std::format("blocks.{}.{}", b, suf), .block = b, .dim = dim});
    }
  }
  return out;
}

bool is_audio_kind(layout::Kind kind) {
  return kind == layout::Kind::audio || kind == layout::Kind::cond_audio || kind == layout::Kind::ref_audio;
}

std::size_t upper_tri_elems(int dim) {
  return (std::size_t(dim) * (std::size_t(dim) + 1)) / 2;
}

std::vector<LoadedEntry> read_manifest(const std::filesystem::path& dir) {
  std::ifstream f(dir / "manifest.json");
  if (!f) throw std::runtime_error("hessian::read_manifest: cannot open " + (dir / "manifest.json").string());
  nlohmann::json j;
  f >> j;
  std::vector<LoadedEntry> out;
  const auto& layers = j.at("layers");
  out.reserve(layers.size());
  for (const auto& item : layers) {
    LoadedEntry e;
    e.name = item.at("name").get<std::string>();
    e.file = item.at("file").get<std::string>();
    e.offset_bytes = item.at("offset").get<std::uint64_t>();
    e.dim = item.at("dim").get<int>();
    e.tokens = item.value("tokens", std::uint64_t(0));
    e.diag_rms_rel_err = item.value("diag_rms_rel_err", 0.0);
    out.push_back(std::move(e));
  }
  return out;
}

std::vector<float> load_upper_tri(const std::filesystem::path& dir, const LoadedEntry& entry) {
  const std::size_t elems = upper_tri_elems(entry.dim);
  std::vector<float> tri(elems);
  const std::filesystem::path fpath = dir / entry.file;
  std::ifstream f(fpath, std::ios::binary);
  if (!f) throw std::runtime_error("hessian::load_upper_tri: cannot open " + fpath.string());
  f.seekg(static_cast<std::streamoff>(entry.offset_bytes), std::ios::beg);
  if (!f.read(reinterpret_cast<char*>(tri.data()), static_cast<std::streamsize>(elems * sizeof(float))))
    throw std::runtime_error("hessian::load_upper_tri: short read on " + fpath.string());
  return tri;
}

void unpack_upper_tri_f64_dev(const float* tri_dev, double* full_dev, int dim, cudaStream_t stream) {
  if (!tri_dev || !full_dev || dim <= 0) throw std::invalid_argument("unpack_upper_tri_f64_dev: invalid args");
  unpack_upper_tri_kernel<double><<<dim, k_threads, 0, stream>>>(tri_dev, full_dev, dim);
  CUDA_CHECK(cudaGetLastError());
}

void unpack_upper_tri_f32_dev(const float* tri_dev, float* full_dev, int dim, cudaStream_t stream) {
  if (!tri_dev || !full_dev || dim <= 0) throw std::invalid_argument("unpack_upper_tri_f32_dev: invalid args");
  unpack_upper_tri_kernel<float><<<dim, k_threads, 0, stream>>>(tri_dev, full_dev, dim);
  CUDA_CHECK(cudaGetLastError());
}

void blend_audio_video_hessian(std::span<const float> h_v, std::span<const float> h_a, int dim, float lambda,
                               std::vector<float>& out, bool packed_upper) {
  blend_impl<float>(h_v, h_a, dim, static_cast<double>(lambda), out, packed_upper);
}

void blend_audio_video_hessian_f64(std::span<const double> h_v, std::span<const double> h_a, int dim, double lambda,
                                   std::vector<double>& out, bool packed_upper) {
  blend_impl<double>(h_v, h_a, dim, lambda, out, packed_upper);
}

std::vector<__nv_bfloat16> build_av_act_scales(std::span<const double> diag_v, std::span<const double> diag_a,
                                               float lambda, float ratio_cap) {
  if (diag_v.empty() || diag_v.size() != diag_a.size())
    throw std::invalid_argument("hessian::build_av_act_scales: size mismatch");
  const double lam = std::clamp(static_cast<double>(lambda), 0.0, 1.0);
  const std::size_t n = diag_v.size();
  std::vector<__nv_bfloat16> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    const double rv = std::sqrt(std::max(diag_v[i], 1e-12));
    double ra = std::sqrt(std::max(diag_a[i], 1e-12));
    if (ratio_cap > 0.0f) ra = std::min(ra, static_cast<double>(ratio_cap) * std::max(rv, 1e-5));
    const double rb = std::sqrt((1.0 - lam) * rv * rv + lam * ra * ra);
    out[i] = __float2bfloat16_rn(static_cast<float>(rb));
  }
  return out;
}

Capture::Capture(const CaptureConfig& cfg) : cfg_(cfg) {
  if (cfg_.layers.empty()) throw std::invalid_argument("hessian::Capture: empty layer list");
  if (cfg_.out_dir.empty()) throw std::invalid_argument("hessian::Capture: empty out_dir");

  int max_block = 0;
  for (const auto& l : cfg_.layers) {
    if (l.dim <= 0 || l.dim > k_max_dim) throw std::invalid_argument("hessian::Capture: dim out of bounds");
    if (l.block < 0) throw std::invalid_argument("hessian::Capture: negative block index");
    max_dim_ = std::max(max_dim_, l.dim);
    max_block = std::max(max_block, l.block);
  }

  states_.resize(cfg_.layers.size());
  block_total_bytes_.assign(std::size_t(max_block + 1), 0);
  for (std::size_t i = 0; i < cfg_.layers.size(); ++i) {
    const auto& l = cfg_.layers[i];
    auto& st = states_[i];
    st.block_offset_bytes = block_total_bytes_[l.block];
    block_total_bytes_[l.block] += upper_tri_elems(l.dim) * sizeof(float);
    st.mod[0].sum_sq.assign(std::size_t(l.dim), 0.0);
    st.mod[1].sum_sq.assign(std::size_t(l.dim), 0.0);
    if (cfg_.reservoir_tokens > 0)
      st.reservoir.resize(std::size_t(cfg_.reservoir_tokens) * l.dim);
  }

  blas_ws_bytes_ = k_blas_ws_bytes;
  stage_floats_ = k_stage_bytes / sizeof(float);
  const int max_res_rows = std::max(cfg_.reservoir_tokens, 1);

  auto layout_arena = [&](Bump& b) {
    d_gram_ = b.alloc<float>(std::size_t(max_dim_) * max_dim_);
    d_stage_ = b.alloc<float>(stage_floats_);
    d_sum_sq_ = b.alloc<double>(std::size_t(max_dim_));
    d_row_idx_ = b.alloc<int>(std::size_t(max_res_rows));
    d_blas_ws_ = b.alloc<std::byte>(blas_ws_bytes_);
  };
  Bump measure = Bump::measure();
  layout_arena(measure);
  arena_.resize(measure.bytes());
  Bump bump = Bump::over(arena_.at(0), arena_.capacity());
  layout_arena(bump);

  h_stage_.resize(stage_floats_);
  h_disk_buf_.resize(stage_floats_);
  h_sum_sq_.resize(std::size_t(max_dim_));

  std::filesystem::create_directories(cfg_.out_dir / "video");
  std::filesystem::create_directories(cfg_.out_dir / "audio");

  for (int m = 0; m < 2; ++m) {
    const Modality mod = m == 0 ? Modality::video : Modality::audio;
    const std::filesystem::path mdir = cfg_.out_dir / modality_dir_name(mod);
    const std::filesystem::path mpath = mdir / "manifest.json";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(mpath, ec) || ec) continue;
    std::ifstream mf(mpath);
    if (!mf) continue;
    const nlohmann::json j = nlohmann::json::parse(mf);
    prior_clips_[m] = j.value("clips", 0);
    if (!j.contains("layers")) continue;
    for (const auto& item : j.at("layers")) {
      const std::string name = item.value("name", std::string{});
      const int dim = item.value("dim", 0);
      const std::uint64_t off = item.value("offset", std::uint64_t(0));
      const std::uint64_t toks = item.value("tokens", std::uint64_t(0));
      for (std::size_t i = 0; i < cfg_.layers.size(); ++i) {
        if (cfg_.layers[i].name == name && cfg_.layers[i].dim == dim && states_[i].block_offset_bytes == off &&
            toks > 0 && std::filesystem::exists(block_bin_path(mod, cfg_.layers[i].block), ec)) {
          states_[i].mod[m].prior_tokens = toks;
          states_[i].mod[m].tokens = toks;
          break;
        }
      }
    }
  }
}

std::filesystem::path Capture::block_bin_path(Modality mod, int block) const {
  return cfg_.out_dir / modality_dir_name(mod) / std::format("block_{:02d}.bin", block);
}

void Capture::ensure_block_file(Modality mod, int block) {
  const std::filesystem::path p = block_bin_path(mod, block);
  std::error_code ec;
  const std::uint64_t expected = block_total_bytes_[block];
  if (std::filesystem::exists(p, ec) && std::filesystem::file_size(p, ec) == expected) return;
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  if (!f) throw std::runtime_error("hessian::Capture: cannot create " + p.string());
  if (expected > 0) {
    f.seekp(static_cast<std::streamoff>(expected - 1), std::ios::beg);
    const char zero = 0;
    f.write(&zero, 1);
    if (!f) throw std::runtime_error("hessian::Capture: cannot size " + p.string());
  }
}

void Capture::sample_reservoir(int layer_idx, const __nv_bfloat16* x_dev, int rows, cudaStream_t stream) {
  const int cap = cfg_.reservoir_tokens;
  if (cap <= 0 || rows <= 0) return;
  auto& st = states_[layer_idx];
  const int dim = cfg_.layers[layer_idx].dim;
  const std::uint64_t salt = 0x9e3779b97f4a7c15ull * std::uint64_t(layer_idx + 1);

  std::vector<int> src_rows;
  std::vector<int> dst_slots;
  src_rows.reserve(std::min(rows, cap));
  dst_slots.reserve(std::min(rows, cap));
  for (int r = 0; r < rows; ++r) {
    const std::uint64_t t = st.reservoir_seen++;
    if (t < static_cast<std::uint64_t>(cap)) {
      src_rows.push_back(r);
      dst_slots.push_back(static_cast<int>(t));
      st.reservoir_count = std::max(st.reservoir_count, static_cast<int>(t) + 1);
    } else {
      const std::uint64_t pick = static_cast<std::uint64_t>(pcg32_host(salt ^ t)) % (t + 1);
      if (pick < static_cast<std::uint64_t>(cap)) {
        src_rows.push_back(r);
        dst_slots.push_back(static_cast<int>(pick));
      }
    }
  }
  if (src_rows.empty()) return;

  const int max_batch = static_cast<int>((stage_floats_ * sizeof(float)) / (std::size_t(dim) * sizeof(__nv_bfloat16)));
  auto* stage_bf16 = reinterpret_cast<__nv_bfloat16*>(d_stage_);
  std::vector<__nv_bfloat16> host_batch;
  for (int pos = 0; pos < static_cast<int>(src_rows.size()); pos += max_batch) {
    const int cnt = std::min(max_batch, static_cast<int>(src_rows.size()) - pos);
    CUDA_CHECK(cudaMemcpyAsync(d_row_idx_, src_rows.data() + pos, std::size_t(cnt) * sizeof(int),
                               cudaMemcpyHostToDevice, stream));
    gather_rows_bf16_kernel<<<blocks_for(std::size_t(cnt) * dim, k_threads), k_threads, 0, stream>>>(
        x_dev, d_row_idx_, stage_bf16, cnt, dim);
    CUDA_CHECK(cudaGetLastError());
    host_batch.resize(std::size_t(cnt) * dim);
    CUDA_CHECK(cudaMemcpyAsync(host_batch.data(), stage_bf16, std::size_t(cnt) * dim * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    for (int i = 0; i < cnt; ++i) {
      std::memcpy(st.reservoir.data() + std::size_t(dst_slots[pos + i]) * dim,
                  host_batch.data() + std::size_t(i) * dim, std::size_t(dim) * sizeof(__nv_bfloat16));
    }
  }
}

void Capture::flush_gram_to_disk(int layer_idx, Modality mod, cudaStream_t stream) {
  const auto& spec = cfg_.layers[layer_idx];
  auto& st = states_[layer_idx];
  const int dim = spec.dim;
  ensure_block_file(mod, spec.block);

  const std::filesystem::path fpath = block_bin_path(mod, spec.block);
  std::fstream f(fpath, std::ios::in | std::ios::out | std::ios::binary);
  if (!f) throw std::runtime_error("hessian::Capture: cannot open " + fpath.string());

  const std::uint64_t layer_off = st.block_offset_bytes;
  int r = 0;
  while (r < dim) {
    const std::size_t base_elem = std::size_t(r) * dim - (std::size_t(r) * (r - 1)) / 2;
    int r_end = r;
    std::size_t chunk_elems = 0;
    while (r_end < dim && chunk_elems + std::size_t(dim - r_end) <= stage_floats_) {
      chunk_elems += std::size_t(dim - r_end);
      ++r_end;
    }
    pack_upper_tri_chunk_kernel<<<r_end - r, k_threads, 0, stream>>>(d_gram_, d_stage_, dim, r, r_end, base_elem);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(h_stage_.data(), d_stage_, chunk_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);

    const std::streamoff byte_pos = static_cast<std::streamoff>(layer_off + base_elem * sizeof(float));
    const std::streamsize byte_cnt = static_cast<std::streamsize>(chunk_elems * sizeof(float));
    auto& acc = st.mod[int(mod)];
    if (acc.file_initialized) {
      f.seekg(byte_pos, std::ios::beg);
      if (!f.read(reinterpret_cast<char*>(h_disk_buf_.data()), byte_cnt))
        throw std::runtime_error("hessian::Capture: read failed on " + fpath.string());
      for (std::size_t i = 0; i < chunk_elems; ++i) h_stage_[i] += h_disk_buf_[i];
    } else if (acc.prior_tokens > 0) {
      f.seekg(byte_pos, std::ios::beg);
      if (!f.read(reinterpret_cast<char*>(h_disk_buf_.data()), byte_cnt))
        throw std::runtime_error("hessian::Capture: prior read failed on " + fpath.string());
      const double pt = static_cast<double>(acc.prior_tokens);
      for (std::size_t i = 0; i < chunk_elems; ++i)
        h_stage_[i] = static_cast<float>(double(h_stage_[i]) + double(h_disk_buf_[i]) * pt);
      std::size_t local_off = 0;
      for (int row = r; row < r_end; ++row) {
        acc.sum_sq[row] += std::max(double(h_disk_buf_[local_off]), 0.0) * pt;
        local_off += std::size_t(dim - row);
      }
    }
    f.seekp(byte_pos, std::ios::beg);
    if (!f.write(reinterpret_cast<const char*>(h_stage_.data()), byte_cnt))
      throw std::runtime_error("hessian::Capture: write failed on " + fpath.string());
    r = r_end;
  }
  st.mod[int(mod)].file_initialized = true;
}

void Capture::record_rows(int layer_idx, Modality mod, const __nv_bfloat16* x_dev, int rows, cudaStream_t stream) {
  if (finalized_) throw std::runtime_error("hessian::Capture: cannot record after finalize");
  if (layer_idx < 0 || layer_idx >= layer_count() || !x_dev || rows <= 0) return;
  const int dim = cfg_.layers[layer_idx].dim;
  auto& acc = states_[layer_idx].mod[int(mod)];

  linear::dense_gemm(linear::DenseGemm{.w = x_dev,
                                       .x = x_dev,
                                       .y = d_gram_,
                                       .m = dim,
                                       .n = dim,
                                       .k = rows,
                                       .ab_type = CUDA_R_16BF,
                                       .cd_type = CUDA_R_32F,
                                       .compute = CUBLAS_COMPUTE_32F,
                                       .ldx = dim,
                                       .ldy = dim,
                                       .alpha = 1.0f,
                                       .beta = 0.0f,
                                       .workspace = d_blas_ws_,
                                       .workspace_bytes = blas_ws_bytes_,
                                       .ldw = dim,
                                       .trans_w = false,
                                       .trans_x = true},
                     stream);
  CUDA_CHECK(cudaMemsetAsync(d_sum_sq_, 0, std::size_t(dim) * sizeof(double), stream));
  accum_sum_sq_f64_kernel<<<blocks_for(std::size_t(dim), k_threads), k_threads, 0, stream>>>(x_dev, d_sum_sq_, rows,
                                                                                             dim);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpyAsync(h_sum_sq_.data(), d_sum_sq_, std::size_t(dim) * sizeof(double), cudaMemcpyDeviceToHost,
                             stream));
  gpu::sync_download(stream);
  for (int c = 0; c < dim; ++c) acc.sum_sq[c] += h_sum_sq_[c];
  acc.tokens += static_cast<std::uint64_t>(rows);

  flush_gram_to_disk(layer_idx, mod, stream);
  sample_reservoir(layer_idx, x_dev, rows, stream);
}

void Capture::record(int layer_idx, const __nv_bfloat16* x_dev, int rows, int row_offset, const layout::Layout& layout,
                     cudaStream_t stream) {
  if (finalized_) throw std::runtime_error("hessian::Capture: cannot record after finalize");
  if (layer_idx < 0 || layer_idx >= layer_count() || !x_dev || rows <= 0) return;
  const int dim = cfg_.layers[layer_idx].dim;
  const int chunk_end = row_offset + rows;

  bool has_mod[2] = {false, false};
  for (int m = 0; m < 2; ++m) {
    const auto mod = static_cast<Modality>(m);
    bool first = true;
    int mod_rows = 0;
    for (const auto& seg : layout.segments) {
      if (is_audio_kind(seg.kind) != (mod == Modality::audio)) continue;
      const int b = std::max(seg.begin, row_offset);
      const int e = std::min(seg.end, chunk_end);
      if (e <= b) continue;
      const int len = e - b;
      const __nv_bfloat16* sub_x = x_dev + std::size_t(b - row_offset) * dim;
      if (first) {
        CUDA_CHECK(cudaMemsetAsync(d_sum_sq_, 0, std::size_t(dim) * sizeof(double), stream));
      }
      linear::dense_gemm(linear::DenseGemm{.w = sub_x,
                                           .x = sub_x,
                                           .y = d_gram_,
                                           .m = dim,
                                           .n = dim,
                                           .k = len,
                                           .ab_type = CUDA_R_16BF,
                                           .cd_type = CUDA_R_32F,
                                           .compute = CUBLAS_COMPUTE_32F,
                                           .ldx = dim,
                                           .ldy = dim,
                                           .alpha = 1.0f,
                                           .beta = first ? 0.0f : 1.0f,
                                           .workspace = d_blas_ws_,
                                           .workspace_bytes = blas_ws_bytes_,
                                           .ldw = dim,
                                           .trans_w = false,
                                           .trans_x = true},
                         stream);
      accum_sum_sq_f64_kernel<<<blocks_for(std::size_t(dim), k_threads), k_threads, 0, stream>>>(sub_x, d_sum_sq_, len,
                                                                                                 dim);
      CUDA_CHECK(cudaGetLastError());
      mod_rows += len;
      first = false;
    }
    if (mod_rows > 0) {
      has_mod[m] = true;
      CUDA_CHECK(cudaMemcpyAsync(h_sum_sq_.data(), d_sum_sq_, std::size_t(dim) * sizeof(double), cudaMemcpyDeviceToHost,
                                 stream));
      gpu::sync_download(stream);
      auto& acc = states_[layer_idx].mod[m];
      for (int c = 0; c < dim; ++c) acc.sum_sq[c] += h_sum_sq_[c];
      acc.tokens += static_cast<std::uint64_t>(mod_rows);
      flush_gram_to_disk(layer_idx, mod, stream);
    }
  }
  if (has_mod[0] || has_mod[1]) sample_reservoir(layer_idx, x_dev, rows, stream);
}

void Capture::finalize_modality(Modality mod) {
  const int m = int(mod);
  bool any_tokens = false;
  int max_block = -1;
  for (std::size_t i = 0; i < cfg_.layers.size(); ++i) {
    if (states_[i].mod[m].tokens > 0) {
      any_tokens = true;
      max_block = std::max(max_block, cfg_.layers[i].block);
    }
  }
  if (!any_tokens) return;

  nlohmann::json manifest;
  manifest["clips"] = prior_clips_[m] + cfg_.clips;
  manifest["blocks"] = max_block + 1;
  manifest["layers"] = nlohmann::json::array();

  std::vector<std::pair<std::string, std::vector<__nv_bfloat16>>> rms_storage;
  std::vector<std::pair<std::string, TensorView>> rms_views;
  rms_storage.reserve(cfg_.layers.size());
  rms_views.reserve(cfg_.layers.size());

  std::vector<std::pair<std::string, std::vector<float>>> tri_storage;
  std::vector<std::pair<std::string, TensorView>> tri_views;

  for (std::size_t i = 0; i < cfg_.layers.size(); ++i) {
    const auto& spec = cfg_.layers[i];
    auto& st = states_[i];
    auto& acc = st.mod[m];
    if (acc.tokens == 0) continue;

    const int dim = spec.dim;
    const double inv_n = 1.0 / static_cast<double>(acc.tokens);
    const std::filesystem::path fpath = block_bin_path(mod, spec.block);
    std::fstream f(fpath, std::ios::in | std::ios::out | std::ios::binary);
    if (!f) throw std::runtime_error("hessian::Capture::finalize: cannot open " + fpath.string());

    double max_rel_err = 0.0;
    std::vector<float> full_tri;
    if (cfg_.save_safetensors) full_tri.resize(upper_tri_elems(dim));

    int r = 0;
    while (r < dim) {
      const std::size_t base_elem = std::size_t(r) * dim - (std::size_t(r) * (r - 1)) / 2;
      int r_end = r;
      std::size_t chunk_elems = 0;
      while (r_end < dim && chunk_elems + std::size_t(dim - r_end) <= stage_floats_) {
        chunk_elems += std::size_t(dim - r_end);
        ++r_end;
      }
      const std::streamoff byte_pos = static_cast<std::streamoff>(st.block_offset_bytes + base_elem * sizeof(float));
      const std::streamsize byte_cnt = static_cast<std::streamsize>(chunk_elems * sizeof(float));
      f.seekg(byte_pos, std::ios::beg);
      if (!f.read(reinterpret_cast<char*>(h_stage_.data()), byte_cnt))
        throw std::runtime_error("hessian::Capture::finalize: read failed");
      const bool needs_scale = acc.file_initialized;
      if (needs_scale) {
        for (std::size_t j = 0; j < chunk_elems; ++j) h_stage_[j] = static_cast<float>(double(h_stage_[j]) * inv_n);
      }

      std::size_t local_off = 0;
      for (int row = r; row < r_end; ++row) {
        const double h_diag = std::max(double(h_stage_[local_off]), 0.0);
        if (!needs_scale) acc.sum_sq[row] = h_diag * static_cast<double>(acc.tokens);
        const double h_rms = std::sqrt(h_diag);
        const double ref_rms = std::sqrt(std::max(acc.sum_sq[row] * inv_n, 0.0));
        if (ref_rms > 1e-7) max_rel_err = std::max(max_rel_err, std::fabs(h_rms - ref_rms) / ref_rms);
        local_off += std::size_t(dim - row);
      }

      if (cfg_.save_safetensors) {
        std::memcpy(full_tri.data() + base_elem, h_stage_.data(), chunk_elems * sizeof(float));
      }
      if (needs_scale) {
        f.seekp(byte_pos, std::ios::beg);
        if (!f.write(reinterpret_cast<const char*>(h_stage_.data()), byte_cnt))
          throw std::runtime_error("hessian::Capture::finalize: write failed");
      }
      r = r_end;
    }

    acc.diag_rms_rel_err = max_rel_err;
    manifest["layers"].push_back({
        {"name", spec.name},
        {"file", std::format("block_{:02d}.bin", spec.block)},
        {"offset", st.block_offset_bytes},
        {"dim", dim},
        {"tokens", acc.tokens},
        {"diag_rms_rel_err", max_rel_err},
    });

    std::vector<__nv_bfloat16> rms_bf16(static_cast<std::size_t>(dim));
    for (int c = 0; c < dim; ++c) {
      rms_bf16[c] = __float2bfloat16_rn(static_cast<float>(std::sqrt(std::max(acc.sum_sq[c] * inv_n, 0.0))));
    }
    rms_storage.emplace_back(spec.name, std::move(rms_bf16));
    if (cfg_.save_safetensors) tri_storage.emplace_back(spec.name, std::move(full_tri));
  }

  const std::filesystem::path mod_dir = cfg_.out_dir / modality_dir_name(mod);
  {
    std::ofstream mf(mod_dir / "manifest.json");
    if (!mf) throw std::runtime_error("hessian::Capture::finalize: cannot write manifest.json");
    mf << manifest.dump(2) << "\n";
  }

  for (const auto& [name, vec] : rms_storage) {
    rms_views.emplace_back(name, TensorView{.dtype = Dtype::bf16,
                                            .shape = {static_cast<std::int64_t>(vec.size())},
                                            .data = reinterpret_cast<const std::byte*>(vec.data()),
                                            .bytes = vec.size() * sizeof(__nv_bfloat16)});
  }
  write_safetensors(mod_dir / "h3-act-scales.safetensors", rms_views);

  if (cfg_.save_safetensors && !tri_storage.empty()) {
    for (const auto& [name, vec] : tri_storage) {
      tri_views.emplace_back(name, TensorView{.dtype = Dtype::f32,
                                              .shape = {static_cast<std::int64_t>(vec.size())},
                                              .data = reinterpret_cast<const std::byte*>(vec.data()),
                                              .bytes = vec.size() * sizeof(float)});
    }
    write_safetensors(mod_dir / "hessians_upper.safetensors", tri_views);
  }
}

void Capture::finalize() {
  if (finalized_) return;
  finalize_modality(Modality::video);
  finalize_modality(Modality::audio);

  if (cfg_.reservoir_tokens > 0) {
    std::vector<std::pair<std::string, TensorView>> views;
    for (std::size_t i = 0; i < cfg_.layers.size(); ++i) {
      const auto& st = states_[i];
      if (st.reservoir_count <= 0) continue;
      const int dim = cfg_.layers[i].dim;
      views.emplace_back(cfg_.layers[i].name,
                         TensorView{.dtype = Dtype::bf16,
                                    .shape = {static_cast<std::int64_t>(st.reservoir_count),
                                              static_cast<std::int64_t>(dim)},
                                    .data = reinterpret_cast<const std::byte*>(st.reservoir.data()),
                                    .bytes = std::size_t(st.reservoir_count) * dim * sizeof(__nv_bfloat16)});
    }
    if (!views.empty()) write_safetensors(cfg_.out_dir / "act_samples.safetensors", views);
  }
  finalized_ = true;
}

LayerStats Capture::stats(int layer_idx, Modality mod) const {
  const auto& acc = states_.at(std::size_t(layer_idx)).mod[int(mod)];
  return LayerStats{.tokens = acc.tokens, .diag_rms_rel_err = acc.diag_rms_rel_err};
}

std::vector<double> Capture::x_rms_fp64(int layer_idx, Modality mod) const {
  const auto& acc = states_.at(std::size_t(layer_idx)).mod[int(mod)];
  std::vector<double> out(acc.sum_sq.size(), 0.0);
  if (acc.tokens == 0) return out;
  const double inv_n = 1.0 / static_cast<double>(acc.tokens);
  for (std::size_t c = 0; c < acc.sum_sq.size(); ++c) out[c] = std::sqrt(std::max(acc.sum_sq[c] * inv_n, 0.0));
  return out;
}

const std::vector<__nv_bfloat16>& Capture::reservoir(int layer_idx) const {
  return states_.at(std::size_t(layer_idx)).reservoir;
}

int Capture::reservoir_filled(int layer_idx) const {
  return states_.at(std::size_t(layer_idx)).reservoir_count;
}

}
