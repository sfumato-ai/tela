#include "models/h3/video_vae_config.h"
#include "models/h3/kernels/video_vae_kernels.h"
#include "models/h3/video_vae.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "core/pinned_uploader.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"
#include "nn/ctx.h"
#include "nn/flash.h"
#include "nn/linear.h"
#include "nn/norm.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <library_types.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <type_traits>
#include <vector>

namespace h3::vae {
namespace {

constexpr int k_tile_overlap = 32;
constexpr int k_frame_pre_padding = 3;
constexpr int k_tokens_chunk_size = 5;
constexpr int k_token_overlap = 2;
constexpr int k_frame_overlap = 5;
constexpr int k_chunk_dec = k_tokens_chunk_size * k_vae_ratio_t;
constexpr int k_ring_slots = 2, k_max_tile_batch = 24, k_ff_tile_slice = 24;
constexpr int k_w4_group = 128, k_w4_out_group = 64, k_tileshare_start = 6;
constexpr std::size_t k_blas_ws_bytes = 4 * 1024 * 1024;
constexpr std::size_t k_pinned_io_bytes = 128 * 1024 * 1024;
constexpr std::size_t k_upload_slot_bytes = std::size_t(32) << 20;

int attn_micro_batch(int b_max) {
  return linear::device_l2_bytes() >= (std::size_t(32) << 20) ? std::min(4, b_max) : b_max;
}

float tile_weight_1d(int i, int n, int u, int len, int ov_prev, int ov_next) {
  float w = 1.f;
  if (i > 0 && u < ov_prev) w *= (float(u) + 0.5f) / float(ov_prev);
  if (i < n - 1 && u >= len - ov_next) w *= (float(len - 1 - u) + 0.5f) / float(ov_next);
  return w;
}

template <class T>
void queue_or_convert(const Safetensors& st, std::string_view name, std::initializer_list<std::int64_t> shape,
                      T* dst, std::size_t count, std::vector<HostCopy>& batch) {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, __half> || std::is_same_v<T, __nv_bfloat16>,
                "queue_or_convert: unsupported float type");
  constexpr Dtype target =
      std::is_same_v<T, float> ? Dtype::f32 : (std::is_same_v<T, __half> ? Dtype::f16 : Dtype::bf16);
  const TensorView& v = expect_float(st, name, shape);
  if (v.dtype == target) batch.push_back({dst, st.slice(v)});
  else read_into(st, name, dst, count);
}

void expect_scale_float(const Safetensors& st, std::string_view name, int rows) {
  if (st.at(name).shape.size() == 2) expect_float(st, name, {rows, 1});
  else expect_float(st, name, {rows});
}

struct Layer {
  nn::Linear qkv{}, out{}, w1{}, w2{};
};

nn::Linear carve_linear(Bump& b, int rows, int cols, bool is_int4, int group) {
  linear::Weight w{};
  w.rows = rows;
  w.cols = cols;
  if (!is_int4) {
    w.codes = b.alloc<std::int8_t>(std::size_t(rows) * cols);
    w.scale = b.alloc<float>(std::size_t(rows));
    w.bias = b.alloc<__nv_bfloat16>(std::size_t(rows));
  } else {
    w.codes = b.alloc<std::uint8_t>(std::size_t(rows) * (cols / 2), 128);
    w.w_scale = b.alloc<__half>(std::size_t(cols / group) * rows, 128);
    w.bias = b.alloc<__nv_bfloat16>(std::size_t(rows), 128);
    w.group_size = group;
  }
  return {.w = w, .format = is_int4 ? linear::Format::int4 : linear::Format::int8,
          .path = linear::Path::base, .branch = {}, .chunk_rows = 0};
}

Layer carve_layer(Bump& b, bool is_int4) {
  return {.qkv = carve_linear(b, k_dec_qkv_dim, k_dec_dim, is_int4, k_w4_group),
          .out = carve_linear(b, k_dec_dim, k_dec_dim, is_int4, k_w4_out_group),
          .w1 = carve_linear(b, k_dec_ff_w1_dim, k_dec_dim, is_int4, k_w4_group),
          .w2 = carve_linear(b, k_dec_dim, k_dec_ff_dim, is_int4, k_w4_group)};
}

StaticWeights carve_static(Bump& b) {
  const std::size_t vec36 = std::size_t(k_dec_layers) * k_dec_dim;
  return {.post_q_w = b.alloc<float>(std::size_t(k_latent_channels) * k_latent_channels),
          .post_q_b = b.alloc<float>(k_latent_channels),
          .x_emb_w = b.alloc<float>(std::size_t(k_dec_dim) * k_latent_channels),
          .x_emb_b = b.alloc<float>(k_dec_dim),
          .reg_tokens = b.alloc<float>(std::size_t(k_dec_reg_tokens) * k_dec_dim),
          .norm_out_w = b.alloc<float>(k_dec_dim),
          .norm_out_b = b.alloc<float>(k_dec_dim),
          .proj_out_b = b.alloc<float>(k_dec_proj_out_dim),
          .proj_out_w = b.alloc<__half>(std::size_t(k_dec_proj_out_dim) * k_dec_dim),
          .norm1 = b.alloc<float>(vec36),
          .norm2 = b.alloc<float>(vec36),
          .scale1 = b.alloc<float>(vec36),
          .scale2 = b.alloc<float>(vec36)};
}

std::size_t static_weights_bytes() { Bump b = Bump::measure(); carve_static(b); return b.bytes(); }
std::size_t layer_slot_bytes(bool is_int4) { Bump b = Bump::measure(); carve_layer(b, is_int4); return b.bytes(); }

std::size_t coded_bytes(bool is_int4, int rows, int cols, int group = k_w4_group) {
  return is_int4 ? linear::int4::coded_bytes(linear::Input::plain, rows, cols, 0, group)
                 : linear::int8::coded_bytes(linear::Input::plain, rows, cols);
}

nn::CodedTensor coded_view(bool is_int4, void* mem, int rows, int cols, int group = k_w4_group) {
  return nn::CodedTensor::at(is_int4 ? linear::Format::int4 : linear::Format::int8,
                             linear::Path::base, mem, rows, cols, group);
}

struct W4WeightConverter {
  std::vector<float> host_s8;
  Arena arena;
  gpu::Stream stream = gpu::Stream::create(true, true);
  std::int8_t* dev_i8 = nullptr;
  float *dev_s8 = nullptr, *dev_f32 = nullptr;
  std::uint8_t* dev_q4 = nullptr;
  __half* dev_s4 = nullptr;

  void carve(nn::Ctx& c) {
    dev_i8 = c.alloc<std::int8_t>(k_dec_ff_w1_dim, k_dec_dim).data;
    dev_s8 = c.alloc<float>(k_dec_ff_w1_dim, 1).data;
    dev_f32 = c.alloc<float>(k_dec_ff_w1_dim, k_dec_dim).data;
    dev_q4 = c.alloc<std::uint8_t>(k_dec_ff_w1_dim, k_dec_dim / 2).data;
    dev_s4 = c.alloc<__half>(k_dec_dim / k_w4_out_group, k_dec_ff_w1_dim).data;
  }

  W4WeightConverter() : host_s8(k_dec_ff_w1_dim) {
    nn::Ctx m = nn::Ctx::measure();
    carve(m);
    arena.resize(m.total_bytes());
    nn::Ctx c = nn::Ctx::over(arena.at(0), arena.capacity(), stream);
    carve(c);
  }

  void load(const Safetensors& st, const std::string& key_prefix, const linear::Weight& w,
            PinnedUploader& uploader) {
    const std::size_t elems = std::size_t(w.rows) * w.cols;
    const TensorView& wv = expect_tensor(st, key_prefix + ".weight", Dtype::i8, {w.rows, w.cols});
    expect_scale_float(st, key_prefix + ".weight_scale", w.rows);
    read_into(st, key_prefix + ".weight_scale", host_s8.data(), w.rows);
    uploader.upload(dev_i8, st.slice(wv), stream);
    CUDA_CHECK(cudaMemcpyAsync(dev_s8, host_s8.data(), std::size_t(w.rows) * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    linear::int8::dequantize_weight({.codes = dev_i8, .scale = dev_s8, .rows = w.rows, .cols = w.cols},
                                    dev_f32, stream);
    launch_quantize_weight_w4a4(dev_f32, w.rows, w.cols, w.group_size, dev_q4, dev_s4, stream);
    CUDA_CHECK(cudaMemcpyAsync(w.codes, dev_q4, elems / 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(const_cast<__half*>(w.w_scale), dev_s4,
                               std::size_t(w.cols / w.group_size) * w.rows * sizeof(__half),
                               cudaMemcpyDeviceToHost, stream));
    gpu::sync_setup(stream);
    uploader.drain();
  }
};

std::pair<int, int> decode_temporal_chunks(int z_len) {
  int pseudo = z_len + k_token_drop;
  int pad = (k_tokens_chunk_size - (pseudo % k_tokens_chunk_size)) % k_tokens_chunk_size;
  pseudo += pad;
  int num_chunks = pseudo / k_tokens_chunk_size - 1;
  if (num_chunks < 1) { pad += k_tokens_chunk_size; ++num_chunks; }
  return {pad, num_chunks};
}

int decode_temporal_pad_frames(int z_len_padded, int pad_tokens) {
  if (pad_tokens <= 0) return 0;
  const int intra_tail = k_clip_length % k_vae_ratio_t, z_before = z_len_padded - pad_tokens;
  int total = 0;
  for (int k = 0; k < pad_tokens; ++k)
    total += ((z_before + k) % k_tokens_chunk_size == 0) ? intra_tail : k_vae_ratio_t;
  return total;
}

struct ChunkFrames { int t0_lat = 0, t1_lat = 0, part0 = 0, part1 = 0; };

ChunkFrames chunk_frames(int ch, int z_t) {
  const int t0 = ch * k_tokens_chunk_size, t1 = std::min(t0 + k_tokens_chunk_size + k_token_overlap, z_t);
  const int cf = std::max(0, t1 - t0) * k_vae_ratio_t;
  auto part = [&](int j) {
    const int f0 = j * k_chunk_dec, f1 = std::min(f0 + k_chunk_dec, cf);
    return std::max(0, f1 - f0 - k_frame_pre_padding);
  };
  return {t0, t1, part(0), part(1)};
}

struct DecodePlan {
  bool single_tile = false, still = false, tileshare = false;
  int tileshare_k = 0, max_owned = 0;
  int t = 0, h_lat = 0, w_lat = 0, H = 0, W = 0;
  Tiles ty, tx;
  int ny = 1, nx = 1, total_tiles = 1, th = 0, tw = 0, th_lat = 0, tw_lat = 0;
  int B_max = 1, ff_slice = 1, tile_groups = 1, pad_tokens = 0, num_chunks = 1, z_t = 0, T_chunk = 0, kept_max = 0;
  int rows_per_tile = 0, total_rows = 0, ff_rows = 0, max_oy = 1, max_ox = 1;
  int n_unique = 0, n_shared = 0, proj_t_slice = 1, attn_batch = 1;
};

DecodePlan make_decode_plan(int t, int h_lat, int w_lat, bool single_tile = false,
                            int tile_batch_max = k_max_tile_batch, int ff_slice_max = k_ff_tile_slice,
                            bool tileshare = false, int proj_t_max = 0) {
  if (t <= 0 || h_lat <= 0 || w_lat <= 0) throw std::invalid_argument("vae decoder: invalid latent shape");
  DecodePlan p;
  p.single_tile = single_tile;
  p.t = t;
  p.h_lat = h_lat;
  p.w_lat = w_lat;
  p.H = h_lat * k_vae_ratio;
  p.W = w_lat * k_vae_ratio;
  if (single_tile) {
    p.th = p.H;
    p.tw = p.W;
    p.th_lat = h_lat;
    p.tw_lat = w_lat;
    p.z_t = t;
    p.T_chunk = t;
  } else {
    p.ty = split_tiles(p.H, k_tile_overlap, k_tile_size, k_vae_ratio);
    p.tx = split_tiles(p.W, k_tile_overlap, k_tile_size, k_vae_ratio);
    p.ny = int(p.ty.start.size());
    p.nx = int(p.tx.start.size());
    p.total_tiles = p.ny * p.nx;
    p.th = p.ty.length[0];
    p.tw = p.tx.length[0];
    p.th_lat = p.th / k_vae_ratio;
    p.tw_lat = p.tw / k_vae_ratio;
    p.B_max = std::min({std::max(1, tile_batch_max), k_max_tile_batch, p.total_tiles});
    p.tile_groups = div_up(p.total_tiles, p.B_max);
    p.still = (t == 1);
    if (p.still) {
      p.z_t = p.T_chunk = k_tokens_chunk_size;
      p.kept_max = 1;
    } else {
      const auto [pad, chunks] = decode_temporal_chunks(t);
      p.pad_tokens = pad;
      p.num_chunks = chunks;
      p.z_t = t + pad;
      p.T_chunk = std::min(p.z_t, k_tokens_chunk_size + k_token_overlap);
      p.kept_max = k_clip_length + k_frame_overlap;
    }
    p.max_oy = p.ty.overlap.empty() ? 1 : *std::max_element(p.ty.overlap.begin(), p.ty.overlap.end());
    p.max_ox = p.tx.overlap.empty() ? 1 : *std::max_element(p.tx.overlap.begin(), p.tx.overlap.end());
  }
  p.rows_per_tile = p.T_chunk * p.th_lat * p.tw_lat + k_dec_suffix_tokens;
  p.total_rows = p.B_max * p.rows_per_tile;
  p.ff_slice = std::min(std::max(1, ff_slice_max), p.B_max);
  p.ff_rows = p.ff_slice * p.rows_per_tile;
  p.tileshare = tileshare && !single_tile && p.total_tiles > 1;
  p.tileshare_k = p.tileshare ? k_tileshare_start : k_dec_layers;
  p.max_owned = p.th_lat * p.tw_lat;
  p.n_unique = p.T_chunk * p.h_lat * p.w_lat;
  p.n_shared = p.n_unique + p.total_tiles * k_dec_suffix_tokens;
  p.proj_t_slice = (proj_t_max > 0) ? std::min(proj_t_max, p.T_chunk) : p.T_chunk;
  p.attn_batch = tileshare ? attn_micro_batch(p.B_max) : p.B_max;
  return p;
}

struct PersistentDecode {
  std::byte *dev_static = nullptr, *dev_ring = nullptr, *dev_layers = nullptr;
  void* dev_blas_ws = nullptr;
  __half *dev_prev_overlap = nullptr, *dev_tiles_px = nullptr;
  nn::Tensor<__half> x_shared{};
  float2* buf_rope = nullptr;
  std::int32_t* buf_segs = nullptr;
  int *dev_kept = nullptr, *dev_tile_yx = nullptr, *dev_ts_offsets = nullptr;
  TileCover* dev_ts_covers = nullptr;
  int* dev_ts_owned_counts = nullptr;
  std::int16_t* dev_ts_owned_lyx = nullptr;
  float *dev_z = nullptr, *dev_latent = nullptr, *dev_mean = nullptr, *dev_std = nullptr;
};

struct BlendBuffers {
  nn::Tensor<__half> canvas{}, strip_a{}, strip_b{}, left{};
};

PersistentDecode carve_persistent(nn::Ctx& c, const DecodePlan& p, std::size_t static_bytes, std::size_t slot_bytes,
                                  bool resident_layers, bool is_int4) {
  PersistentDecode s;
  s.dev_static = static_cast<std::byte*>(c.alloc_ws(static_bytes).data);
  if (resident_layers) s.dev_layers = static_cast<std::byte*>(c.alloc_ws(std::size_t(k_dec_layers) * slot_bytes).data);
  else s.dev_ring = static_cast<std::byte*>(c.alloc_ws(std::size_t(k_ring_slots) * slot_bytes).data);
  s.dev_blas_ws = c.alloc_ws(k_blas_ws_bytes).data;
  if (!p.single_tile) s.dev_prev_overlap = c.alloc<__half>(k_frame_overlap * k_rgb_channels * p.H, p.W).data;
  const int rope_rows = (is_int4 || p.tileshare) ? p.rows_per_tile : p.total_rows;
  s.buf_rope = c.alloc<float2>(rope_rows, k_dec_rope_pairs).data;
  s.buf_segs = c.alloc<std::int32_t>(p.B_max + 1, 1).data;
  if (!p.single_tile) {
    s.dev_kept = c.alloc<int>(32, 1).data;
    s.dev_tile_yx = c.alloc<int>(p.total_tiles, 2).data;
    s.dev_mean = c.alloc<float>(k_latent_channels, 1).data;
    s.dev_std = c.alloc<float>(k_latent_channels, 1).data;
    s.dev_latent = c.alloc<float>(k_latent_channels * p.T_chunk, p.h_lat * p.w_lat).data;
  }
  s.dev_z = c.alloc<float>(p.B_max * k_latent_channels * p.T_chunk, p.th_lat * p.tw_lat).data;
  if (p.tileshare) {
    const int hw = p.h_lat * p.w_lat;
    s.dev_ts_offsets = c.alloc<int>(hw + 1, 1).data;
    s.dev_ts_covers = static_cast<TileCover*>(
        c.alloc_ws(std::size_t(p.total_tiles) * p.th_lat * p.tw_lat * sizeof(TileCover)).data);
    s.dev_ts_owned_counts = c.alloc<int>(p.total_tiles, 1).data;
    s.dev_ts_owned_lyx = c.alloc<std::int16_t>(p.total_tiles, p.th_lat * p.tw_lat).data;
    s.x_shared = c.alloc<__half>(p.n_shared, k_dec_dim);
  } else if (!p.single_tile) {
    s.dev_tiles_px = static_cast<__half*>(
        c.alloc_ws(std::size_t(p.total_tiles) * p.kept_max * k_rgb_channels * p.th * p.tw * sizeof(__half)).data);
  }
  return s;
}

BlendBuffers carve_blend_buffers(nn::Ctx& c, const DecodePlan& p) {
  return {.canvas = c.alloc<__half>(p.kept_max * k_rgb_channels * p.H, p.W),
          .strip_a = c.alloc<__half>(p.kept_max * k_rgb_channels * p.max_oy, p.W),
          .strip_b = c.alloc<__half>(p.kept_max * k_rgb_channels * p.max_oy, p.W),
          .left = c.alloc<__half>(p.kept_max * k_rgb_channels * p.th, p.max_ox)};
}

void proj_out(nn::Ctx& c, nn::Tensor<const __half> x, const __half* w, nn::Tensor<float> y, void* blas_ws) {
  nn::dense_gemm(c, {.w = w, .x = x.data, .y = y.data, .m = x.rows, .n = k_dec_proj_out_dim, .k = k_dec_dim,
                     .ab_type = CUDA_R_16F, .cd_type = CUDA_R_32F, .compute = CUBLAS_COMPUTE_32F,
                     .workspace = blas_ws, .workspace_bytes = k_blas_ws_bytes});
}

void project_tileshare_to_canvas(nn::Ctx& c, const DecodePlan& p, const PersistentDecode& pers,
                                 const StaticWeights& sw, int ct, int kept_count, nn::Tensor<__half> canvas) {
  auto ln_scope = c.scope();
  const int hw = p.h_lat * p.w_lat, n_unique = ct * hw;
  const nn::LayerNorm<__half, float> norm_out{sw.norm_out_w, sw.norm_out_b, k_dec_eps};
  auto ln_shared = norm_out(c, pers.x_shared.slice(0, n_unique));
  auto proj_shared = c.alloc<float>(p.proj_t_slice * hw, k_dec_proj_out_dim);
  for (int t0 = 0; t0 < ct; t0 += p.proj_t_slice) {
    const int tc = std::min(p.proj_t_slice, ct - t0);
    proj_out(c, ln_shared.slice(t0 * hw, tc * hw), sw.proj_out_w, proj_shared.slice(0, tc * hw), pers.dev_blas_ws);
    if (!c.is_measuring()) {
      launch_unpatchify_kept(proj_shared.data, sw.proj_out_b, pers.dev_kept, kept_count, 1, tc, p.h_lat, p.w_lat,
                             canvas.data, c.stream, t0, tc);
    }
  }
}

void build_tileshare_tables(DecodePlan& p, const PersistentDecode& pers, cudaStream_t stream) {
  const int hw = p.h_lat * p.w_lat, tile_hw = p.th_lat * p.tw_lat;
  std::vector<std::vector<TileCover>> buckets(static_cast<std::size_t>(hw));
  for (int ti = 0; ti < p.ny; ++ti) {
    const int y0 = p.ty.start[ti] / k_vae_ratio;
    const int oy_prev = ti > 0 ? p.ty.overlap[ti - 1] / k_vae_ratio : 0;
    const int oy_next = ti < p.ny - 1 ? p.ty.overlap[ti] / k_vae_ratio : 0;
    for (int tj = 0; tj < p.nx; ++tj) {
      const int x0 = p.tx.start[tj] / k_vae_ratio;
      const int ox_prev = tj > 0 ? p.tx.overlap[tj - 1] / k_vae_ratio : 0;
      const int ox_next = tj < p.nx - 1 ? p.tx.overlap[tj] / k_vae_ratio : 0;
      const int b_id = ti * p.nx + tj;
      for (int ly = 0; ly < p.th_lat; ++ly) {
        const float wy = tile_weight_1d(ti, p.ny, ly, p.th_lat, oy_prev, oy_next);
        for (int lx = 0; lx < p.tw_lat; ++lx) {
          const float wx = tile_weight_1d(tj, p.nx, lx, p.tw_lat, ox_prev, ox_next);
          buckets[std::size_t((y0 + ly) * p.w_lat + (x0 + lx))].push_back(
              TileCover{static_cast<std::int16_t>(b_id), static_cast<std::int16_t>(ly * p.tw_lat + lx), wy * wx});
        }
      }
    }
  }
  std::vector<int> offsets(std::size_t(hw + 1), 0), owned_counts(std::size_t(p.total_tiles), 0);
  std::vector<TileCover> covers;
  covers.reserve(std::size_t(p.total_tiles) * tile_hw);
  std::vector<std::int16_t> owned_lyx(std::size_t(p.total_tiles) * tile_hw, 0);
  int max_own = 0;
  for (int yx = 0; yx < hw; ++yx) {
    auto& vec = buckets[std::size_t(yx)];
    float wsum = 0.f;
    int best_idx = 0;
    for (int i = 0; i < int(vec.size()); ++i) {
      wsum += vec[i].weight;
      if (vec[i].weight > vec[best_idx].weight) best_idx = i;
    }
    const float inv = wsum > 0.f ? (1.f / wsum) : 0.f;
    for (TileCover& cov : vec) { cov.weight *= inv; covers.push_back(cov); }
    offsets[std::size_t(yx + 1)] = int(covers.size());
    const TileCover& best = vec[best_idx];
    int& cnt = owned_counts[std::size_t(best.tile)];
    owned_lyx[std::size_t(best.tile) * tile_hw + cnt] = best.local_yx;
    max_own = std::max(max_own, ++cnt);
  }
  p.max_owned = max_own;
  CUDA_CHECK(cudaMemcpyAsync(pers.dev_ts_offsets, offsets.data(), offsets.size() * sizeof(int),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(pers.dev_ts_covers, covers.data(), covers.size() * sizeof(TileCover),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(pers.dev_ts_owned_counts, owned_counts.data(), owned_counts.size() * sizeof(int),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(pers.dev_ts_owned_lyx, owned_lyx.data(), owned_lyx.size() * sizeof(std::int16_t),
                             cudaMemcpyHostToDevice, stream));
}

void run_layer_int4_tail(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, nn::Tensor<__half> x_buf,
                         const nn::CodedTensor& cur4, const nn::CodedTensor& out4, const nn::CodedTensor& alt4,
                         int rows, int raw_ff, const float* next_n1) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  if (!c.is_measuring()) {
    launch_dec_w4a4_res(static_cast<const std::uint8_t*>(out4.codes), out4.group_scale, out4.scale_stride,
                        static_cast<const std::uint8_t*>(lw.out.w.codes), lw.out.w.w_scale, lw.out.w.bias,
                        sw.scale1 + vec_off, rows, k_dec_dim, k_dec_dim, k_w4_out_group, x_buf.data, c.stream);
    launch_rms_norm_quant_int4(rows, k_w4_group, x_buf.data, sw.norm2 + vec_off,
                               static_cast<std::uint8_t*>(cur4.codes), cur4.group_scale, cur4.scale_stride, c.stream);
  }
  const int ff_cap = (raw_ff >= rows) ? rows : std::max(8, (raw_ff / 8) * 8);
  for (int r0 = 0; r0 < rows; r0 += ff_cap) {
    auto ff_scope = c.scope();
    const int sr = std::min(ff_cap, rows - r0);
    auto w2_ws = c.alloc_ws(coded_bytes(true, sr, k_dec_ff_dim, k_w4_group));
    if (c.is_measuring()) continue;
    const auto w2_in = coded_view(true, w2_ws.data, sr, k_dec_ff_dim, k_w4_group);
    const auto x1 = cur4.slice(r0, sr);
    launch_dec_w4a4_swiglu_quant(static_cast<const std::uint8_t*>(x1.codes), x1.group_scale, x1.scale_stride,
                                 static_cast<const std::uint8_t*>(lw.w1.w.codes), lw.w1.w.w_scale, lw.w1.w.bias,
                                 sr, k_dec_ff_dim, k_dec_dim,
                                 static_cast<std::uint8_t*>(w2_in.codes), w2_in.group_scale, w2_in.scale_stride,
                                 c.stream);
    launch_dec_w4a4_res(static_cast<const std::uint8_t*>(w2_in.codes), w2_in.group_scale, w2_in.scale_stride,
                        static_cast<const std::uint8_t*>(lw.w2.w.codes), lw.w2.w.w_scale, lw.w2.w.bias,
                        sw.scale2 + vec_off, sr, k_dec_dim, k_dec_ff_dim, k_w4_group, x_buf.row(r0), c.stream);
    if (next_n1) {
      const auto dst4 = alt4.slice(r0, sr);
      launch_rms_norm_quant_int4(sr, k_w4_group, x_buf.row(r0), next_n1,
                                 static_cast<std::uint8_t*>(dst4.codes), dst4.group_scale, dst4.scale_stride,
                                 c.stream);
    }
  }
}

void run_layer_int8_mlp(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, nn::Tensor<__half> x_buf,
                        const nn::CodedTensor& cur8, const nn::CodedTensor& alt8, int rows, int ff_cap,
                        const float* next_n1) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  for (int r0 = 0; r0 < rows; r0 += ff_cap) {
    auto ff_scope = c.scope();
    const int sr = std::min(ff_cap, rows - r0);
    auto w2_ws = c.alloc_ws(coded_bytes(false, sr, k_dec_ff_dim));
    const auto w2_in = coded_view(false, w2_ws.data, sr, k_dec_ff_dim);
    {
      auto h_scope = c.scope();
      auto h_ff = c.alloc<__nv_bfloat16>(sr, k_dec_ff_dim);
      if (!c.is_measuring()) {
        linear::int8::multiply_swiglu(cur8.slice(r0, sr).view(), lw.w1.w, h_ff.data, c.stream);
        linear::int8::quantize(linear::Input::plain, h_ff.data, sr, k_dec_ff_dim, w2_ws.data, c.stream);
      }
    }
    auto w2_y = c.alloc<__nv_bfloat16>(sr, k_dec_dim);
    lw.w2.forward_coded(c, w2_in, w2_y);
    if (!c.is_measuring()) {
      const auto dst8 = next_n1 ? alt8.slice(r0, sr) : nn::CodedTensor{};
      launch_add_scaled_norm_quant(sr, x_buf.row(r0), w2_y.data, sw.scale2 + vec_off, next_n1,
                                   next_n1 ? static_cast<std::int8_t*>(dst8.codes) : nullptr,
                                   next_n1 ? dst8.scale : nullptr, c.stream);
    }
  }
}

template <bool IsInt4, class LaunchAttn>
void run_transformer_layer(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, nn::Tensor<__half> x_buf,
                           void* buf_cur, void* buf_alt, int rows, int ff_cap, const float* next_n1,
                           std::size_t attn_ws_bytes, LaunchAttn&& launch_attn) {
  const auto cur = coded_view(IsInt4, buf_cur, rows, k_dec_dim, k_w4_group);
  const auto alt = coded_view(IsInt4, buf_alt, rows, k_dec_dim, k_w4_group);
  if constexpr (IsInt4) {
    const auto out4 = coded_view(true, buf_cur, rows, k_dec_dim, k_w4_out_group);
    {
      auto attn_scope = c.scope();
      auto qkv = c.alloc<__nv_bfloat16>(rows, k_dec_qkv_dim);
      auto attn_ws = c.alloc_ws(attn_ws_bytes);
      lw.qkv.forward_coded(c, cur, qkv);
      launch_attn(qkv, attn_ws, out4, nn::Tensor<__nv_bfloat16>{});
    }
    run_layer_int4_tail(c, l, sw, lw, x_buf, cur, out4, alt, rows, ff_cap, next_n1);
  } else {
    {
      auto attn_scope = c.scope();
      auto attn_out = c.alloc<__nv_bfloat16>(rows, k_dec_dim);
      {
        auto qkv_scope = c.scope();
        auto qkv = c.alloc<__nv_bfloat16>(rows, k_dec_qkv_dim);
        auto attn_ws = c.alloc_ws(attn_ws_bytes);
        lw.qkv.forward_coded(c, cur, qkv);
        launch_attn(qkv, attn_ws, nn::CodedTensor{}, attn_out);
      }
      auto out_y = lw.out(c, attn_out);
      if (!c.is_measuring()) {
        const std::size_t vec_off = std::size_t(l) * k_dec_dim;
        launch_add_scaled_norm_quant(rows, x_buf.data, out_y.data, sw.scale1 + vec_off, sw.norm2 + vec_off,
                                     static_cast<std::int8_t*>(cur.codes), cur.scale, c.stream);
      }
    }
    run_layer_int8_mlp(c, l, sw, lw, x_buf, cur, alt, rows, ff_cap, next_n1);
  }
}

template <bool IsInt4>
void run_layer(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, const PersistentDecode& pers,
               nn::Tensor<__half> x_buf, void* buf_cur, void* buf_alt, int B, int ff_slice, int rows_per_tile,
               int total_rows, bool quant_attn = false, bool quant_next = true, int attn_batch = 0) {
  const float* next_n1 = (quant_next && l + 1 < k_dec_layers) ? (sw.norm1 + std::size_t(l + 1) * k_dec_dim) : nullptr;
  const int ab = (attn_batch > 0) ? std::min(attn_batch, B) : B;
  const std::size_t ws_bytes = (IsInt4 || quant_attn) ? dec_attn_workspace_bytes(ab, rows_per_tile) : 0;
  run_transformer_layer<IsInt4>(
      c, l, sw, lw, x_buf, buf_cur, buf_alt, total_rows, std::min(ff_slice, B) * rows_per_tile, next_n1, ws_bytes,
      [&](nn::Tensor<__nv_bfloat16> qkv, nn::Workspace attn_ws, const nn::CodedTensor& out4,
          nn::Tensor<__nv_bfloat16> attn_out) {
        if constexpr (IsInt4) {
          if (c.is_measuring()) return;
          for (int t0 = 0; t0 < B; t0 += ab) {
            const int nb = std::min(ab, B - t0), r0 = t0 * rows_per_tile;
            launch_dec_attend_quant(qkv.row(r0), pers.buf_rope, nb, rows_per_tile, attn_ws.data,
                                    static_cast<std::uint8_t*>(out4.codes) + std::size_t(r0) * (k_dec_dim / 2),
                                    out4.group_scale + r0, out4.scale_stride, c.stream);
          }
        } else if (quant_attn) {
          if (c.is_measuring()) return;
          for (int t0 = 0; t0 < B; t0 += ab) {
            const int nb = std::min(ab, B - t0), r0 = t0 * rows_per_tile;
            launch_dec_attend_bf16(qkv.row(r0), pers.buf_rope, nb, rows_per_tile, attn_ws.data,
                                   attn_out.row(r0), c.stream);
          }
        } else {
          flash::Args a = nn::interleaved_qkv(qkv, attn_out, k_dec_heads, k_dec_head_dim,
                                              pers.buf_rope, k_dec_rope_pairs);
          a.norm = flash::Norm::rms;
          a.eps = k_dec_eps;
          a.segments = pers.buf_segs;
          a.segment_count = B;
          nn::attend(c, a);
        }
      });
}

template <bool IsInt4>
void run_layer_tileshare(nn::Ctx& c, int l, const StaticWeights& sw, const Layer& lw, const PersistentDecode& pers,
                         void* buf_cur, void* buf_alt, const DecodePlan& p, int ct, int rows_per_tile, int n_shared) {
  const float* next_n1 = (l + 1 < k_dec_layers) ? (sw.norm1 + std::size_t(l + 1) * k_dec_dim) : nullptr;
  const int tile_hw = p.th_lat * p.tw_lat;
  const int ab = std::max(1, std::min(p.attn_batch, p.B_max));
  const int raw_ff = std::min(p.ff_rows, std::max(p.total_rows, p.n_shared));
  const int ff_cap = (!IsInt4 && raw_ff < n_shared) ? std::max(8, (raw_ff / 8) * 8) : raw_ff;
  run_transformer_layer<IsInt4>(
      c, l, sw, lw, pers.x_shared.slice(0, n_shared), buf_cur, buf_alt, n_shared, ff_cap, next_n1,
      dec_attn_workspace_bytes(ab, rows_per_tile),
      [&](nn::Tensor<__nv_bfloat16> qkv, nn::Workspace attn_ws, const nn::CodedTensor& out4,
          nn::Tensor<__nv_bfloat16> attn_out) {
        if (c.is_measuring()) return;
        for (int tg = 0; tg < p.total_tiles; tg += ab) {
          const int B = std::min(ab, p.total_tiles - tg);
          const TileShareGather g{pers.dev_tile_yx + tg * 2, pers.dev_ts_owned_counts + tg,
                                  pers.dev_ts_owned_lyx + std::size_t(tg) * tile_hw,
                                  p.max_owned, tg, ct, p.h_lat, p.w_lat, p.th_lat, p.tw_lat};
          if constexpr (IsInt4) {
            launch_dec_attend_quant(qkv.data, pers.buf_rope, B, rows_per_tile, attn_ws.data,
                                    static_cast<std::uint8_t*>(out4.codes), out4.group_scale, out4.scale_stride,
                                    c.stream, g);
          } else {
            launch_dec_attend_bf16(qkv.data, pers.buf_rope, B, rows_per_tile, attn_ws.data, attn_out.data,
                                   c.stream, g);
          }
        }
      });
}

void embed_norm0_quant(bool is_int4, const float* dev_z, int B, int T, int H_lat, int W_lat,
                       bool apply_post_quant, const StaticWeights& sw, int total_rows, __half* x_out, void* coded_buf,
                       cudaStream_t stream) {
  const auto c0 = coded_view(is_int4, coded_buf, total_rows, k_dec_dim, k_w4_group);
  if (is_int4) {
    launch_embed_norm0_quant_int4(dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, k_w4_group, x_out,
                                  static_cast<std::uint8_t*>(c0.codes), c0.group_scale, c0.scale_stride, stream);
  } else {
    launch_embed_norm0_quant(dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, x_out,
                             static_cast<std::int8_t*>(c0.codes), c0.scale, stream);
  }
}

struct AcquiredLayer {
  Ring::Guard lease;
  Layer weights{};
};

AcquiredLayer acquire_layer(Ring* ring, const gpu::Event* layer_ready, std::byte* dev_layers, std::size_t slot_bytes,
                            bool is_int4, int l, int piece, bool wait_ready, cudaStream_t stream) {
  if (wait_ready && layer_ready) layer_ready[l].wait_on(stream);
  Ring::Guard lease = ring ? ring->lease(piece) : Ring::Guard{};
  std::byte* ptr = dev_layers ? (dev_layers + std::size_t(l) * slot_bytes) : const_cast<std::byte*>(lease.ptr);
  Bump lb = Bump::over(ptr, slot_bytes);
  return {std::move(lease), carve_layer(lb, is_int4)};
}

template <bool IsInt4>
void run_chunk_tileshare(nn::Ctx& c, Ring* ring, const gpu::Event* layer_ready, int ch, int& piece_idx,
                         const DecodePlan& p, const PersistentDecode& pers, std::size_t static_bytes,
                         std::size_t slot_bytes, int t_slice, int ct) {
  const int tile_hw = p.th_lat * p.tw_lat;
  const int rows_per_tile = ct * tile_hw + k_dec_suffix_tokens;
  const int n_shared = ct * p.h_lat * p.w_lat + p.total_tiles * k_dec_suffix_tokens;
  const int k_split = p.tileshare_k;

  StaticWeights sw{};
  if (!c.is_measuring()) {
    launch_build_rope(1, ct, p.th_lat, p.tw_lat, pers.buf_rope, pers.buf_segs, c.stream);
    Bump sb = Bump::over(pers.dev_static, static_bytes);
    sw = carve_static(sb);
  }

  auto layers_scope = c.scope();
  const int max_rows = std::max(p.total_rows, p.n_shared);
  const std::size_t coded_b = coded_bytes(IsInt4, max_rows, k_dec_dim, k_w4_out_group);
  auto coded_a = c.alloc_ws(coded_b);
  auto coded_b_ws = IsInt4 ? c.alloc_ws(coded_b) : coded_a;
  void *buf_cur = coded_a.data, *buf_alt = coded_b_ws.data;

  if (c.is_measuring()) {
    Bump lb = Bump::measure();
    const Layer lw = carve_layer(lb, IsInt4);
    {
      auto tile_scope = c.scope();
      auto x_tile = c.alloc<__half>(p.total_rows, k_dec_dim);
      if (p.B_max < p.total_tiles) c.alloc<float>(n_shared, k_dec_dim);
      run_layer<IsInt4>(c, 0, sw, lw, pers, x_tile, nullptr, nullptr, p.B_max, p.ff_slice, rows_per_tile,
                        p.total_rows, true, true, p.attn_batch);
    }
    run_layer_tileshare<IsInt4>(c, k_split, sw, lw, pers, nullptr, nullptr, p, ct, rows_per_tile, n_shared);
    return;
  }

  auto with_layer = [&](int l, bool wait_ready, auto&& fn) {
    auto acq = acquire_layer(ring, layer_ready, pers.dev_layers, slot_bytes, IsInt4, l, piece_idx++, wait_ready, c.stream);
    fn(acq.weights);
    std::swap(buf_cur, buf_alt);
  };

  {
    auto tile_scope = c.scope();
    auto x_tile = c.alloc<__half>(p.total_rows, k_dec_dim);
    auto x_accum = (p.B_max < p.total_tiles) ? c.alloc<float>(n_shared, k_dec_dim) : nn::Tensor<float>{};
    for (int tg = 0; tg < p.total_tiles; tg += p.B_max) {
      const int B = std::min(p.B_max, p.total_tiles - tg);
      const int total_rows = B * rows_per_tile;
      launch_denorm_pack_tiles(pers.dev_latent, pers.dev_mean, pers.dev_std, pers.dev_tile_yx + tg * 2, B, t_slice, 0,
                               ct, p.h_lat, p.w_lat, p.th_lat, p.tw_lat, pers.dev_z, c.stream);
      buf_cur = coded_a.data;
      buf_alt = coded_b_ws.data;
      embed_norm0_quant(IsInt4, pers.dev_z, B, ct, p.th_lat, p.tw_lat, true, sw, total_rows, x_tile.data, buf_cur,
                        c.stream);

      for (int l = 0; l < k_split; ++l) {
        with_layer(l, ch == 0 && tg == 0, [&](const Layer& lw) {
          run_layer<IsInt4>(c, l, sw, lw, pers, x_tile.slice(0, total_rows), buf_cur, buf_alt, B, p.ff_slice,
                            rows_per_tile, total_rows, true, l + 1 < k_split, p.attn_batch);
        });
      }

      const TileShareBlend blend{x_tile.data, pers.dev_ts_offsets, pers.dev_ts_covers, tg, B, ct, p.h_lat, p.w_lat,
                                 tile_hw, rows_per_tile, p.total_tiles,
                                 sw.norm1 + std::size_t(k_split) * k_dec_dim, x_accum.data, pers.x_shared.data};
      const auto cs = coded_view(IsInt4, buf_cur, n_shared, k_dec_dim, k_w4_group);
      if constexpr (IsInt4) {
        launch_tileshare_blend_norm_quant(blend, static_cast<std::uint8_t*>(cs.codes), cs.group_scale,
                                          cs.scale_stride, c.stream);
      } else {
        launch_tileshare_blend_norm_quant(blend, static_cast<std::int8_t*>(cs.codes), cs.scale, c.stream);
      }
    }
  }

  for (int l = k_split; l < k_dec_layers; ++l) {
    with_layer(l, ch == 0, [&](const Layer& lw) {
      run_layer_tileshare<IsInt4>(c, l, sw, lw, pers, buf_cur, buf_alt, p, ct, rows_per_tile, n_shared);
    });
  }
}

void run_vit_batch(nn::Ctx& c, Ring* ring, const gpu::Event* layer_ready, bool is_int4, int pass_idx,
                   const PersistentDecode& pers, std::size_t static_bytes, std::size_t slot_bytes, int B, int ff_slice,
                   int T, int H_lat, int W_lat, bool apply_post_quant, int kept_count, __half* out_tiles_fp16,
                   DecodeTap* tap) {
  const int num_patches = T * H_lat * W_lat, rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int total_rows = B * rows_per_tile;
  StaticWeights sw{};
  if (!c.is_measuring()) {
    launch_build_rope(is_int4 ? 1 : B, T, H_lat, W_lat, pers.buf_rope, pers.buf_segs, c.stream);
    Bump sb = Bump::over(pers.dev_static, static_bytes);
    sw = carve_static(sb);
  }

  auto batch_scope = c.scope();
  auto x = c.alloc<__half>(total_rows, k_dec_dim);

  {
    auto layers_scope = c.scope();
    const std::size_t coded_b = coded_bytes(is_int4, total_rows, k_dec_dim, k_w4_out_group);
    auto coded_a = c.alloc_ws(coded_b);
    auto coded_b_ws = is_int4 ? c.alloc_ws(coded_b) : coded_a;
    void *buf_cur = coded_a.data, *buf_alt = coded_b_ws.data;

    if (c.is_measuring()) {
      Bump lb = Bump::measure();
      const Layer lw = carve_layer(lb, is_int4);
      if (is_int4)
        run_layer<true>(c, 0, sw, lw, pers, x, nullptr, nullptr, B, ff_slice, rows_per_tile, total_rows);
      else
        run_layer<false>(c, 0, sw, lw, pers, x, nullptr, nullptr, B, ff_slice, rows_per_tile, total_rows);
    } else {
      embed_norm0_quant(is_int4, pers.dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, total_rows, x.data, buf_cur,
                        c.stream);

      std::vector<__half> tap_row_h;
      if (tap) {
        tap->blocks.resize(std::size_t(k_dec_layers) * rows_per_tile * k_dec_dim);
        tap_row_h.resize(std::size_t(rows_per_tile) * k_dec_dim);
      }

      for (int l = 0; l < k_dec_layers; ++l) {
        auto acq = acquire_layer(ring, layer_ready, pers.dev_layers, slot_bytes, is_int4, l,
                                 pass_idx * k_dec_layers + l, pass_idx == 0, c.stream);
        const Layer& lw = acq.weights;

        if (is_int4)
          run_layer<true>(c, l, sw, lw, pers, x, buf_cur, buf_alt, B, ff_slice, rows_per_tile, total_rows);
        else
          run_layer<false>(c, l, sw, lw, pers, x, buf_cur, buf_alt, B, ff_slice, rows_per_tile, total_rows);

        std::swap(buf_cur, buf_alt);

        if (tap) {
          CUDA_CHECK(cudaMemcpyAsync(tap_row_h.data(), x.data, tap_row_h.size() * sizeof(__half),
                                     cudaMemcpyDeviceToHost, c.stream));
          gpu::sync_diagnostic(c.stream);
          float* dst = tap->blocks.data() + std::size_t(l) * rows_per_tile * k_dec_dim;
          for (std::size_t i = 0; i < tap_row_h.size(); ++i) dst[i] = __half2float(tap_row_h[i]);
        }
      }
    }
  }

  const nn::LayerNorm<__half, float> norm_out{sw.norm_out_w, sw.norm_out_b, k_dec_eps};
  if (tap) {
    auto buf_proj = c.alloc<float>(num_patches, k_dec_proj_out_dim);
    {
      auto ln_scope = c.scope();
      auto buf_ln = norm_out(c, x.slice(0, num_patches));
      proj_out(c, buf_ln, sw.proj_out_w, buf_proj, pers.dev_blas_ws);
    }
    auto dev_px = c.alloc<float>(k_rgb_channels * (T * k_vae_ratio_t) * (H_lat * k_vae_ratio), W_lat * k_vae_ratio);
    if (!c.is_measuring()) {
      launch_unpatchify_tile_f32(buf_proj.data, sw.proj_out_b, T, H_lat, W_lat, dev_px.data, c.stream);
      tap->pixels.resize(dev_px.numel());
      CUDA_CHECK(cudaMemcpyAsync(tap->pixels.data(), dev_px.data, dev_px.bytes(), cudaMemcpyDeviceToHost, c.stream));
      gpu::sync_diagnostic(c.stream);
    }
    return;
  }

  auto buf_ln = c.alloc<__half>(B * num_patches, k_dec_dim);
  for (int bi = 0; bi < B; ++bi)
    norm_out.forward(c, x.slice(bi * rows_per_tile, num_patches), buf_ln.slice(bi * num_patches, num_patches));
  const int slice_tiles = std::min(ff_slice, B);
  auto buf_proj = c.alloc<float>(slice_tiles * num_patches, k_dec_proj_out_dim);
  const std::size_t tile_px_elems =
      std::size_t(kept_count) * k_rgb_channels * (H_lat * k_vae_ratio) * (W_lat * k_vae_ratio);
  for (int t0 = 0; t0 < B; t0 += slice_tiles) {
    const int nt = std::min(slice_tiles, B - t0);
    proj_out(c, buf_ln.slice(t0 * num_patches, nt * num_patches), sw.proj_out_w,
             buf_proj.slice(0, nt * num_patches), pers.dev_blas_ws);
    if (!c.is_measuring()) {
      launch_unpatchify_kept(buf_proj.data, sw.proj_out_b, pers.dev_kept, kept_count, nt, T, H_lat, W_lat,
                             out_tiles_fp16 + std::size_t(t0) * tile_px_elems, c.stream);
    }
  }
}

std::size_t measure_decode(const DecodePlan& p, std::size_t static_bytes, std::size_t slot_bytes, bool resident,
                           bool is_int4, bool need_f32) {
  nn::Ctx c = nn::Ctx::measure();
  const PersistentDecode pers = carve_persistent(c, p, static_bytes, slot_bytes, resident, is_int4);
  auto measure_emit = [&] {
    auto emit_scope = c.scope();
    c.alloc<std::uint8_t>(k_clip_length * p.H, p.W * k_rgb_channels);
    if (need_f32) c.alloc<float>(k_clip_length * p.H, p.W * k_rgb_channels);
  };
  if (p.tileshare) {
    int piece = 0;
    if (is_int4)
      run_chunk_tileshare<true>(c, nullptr, nullptr, 0, piece, p, pers, static_bytes, slot_bytes, p.T_chunk, p.T_chunk);
    else
      run_chunk_tileshare<false>(c, nullptr, nullptr, 0, piece, p, pers, static_bytes, slot_bytes, p.T_chunk, p.T_chunk);
    auto post_scope = c.scope();
    auto canvas = c.alloc<__half>(p.kept_max * k_rgb_channels * p.H, p.W);
    project_tileshare_to_canvas(c, p, pers, StaticWeights{}, p.T_chunk, p.kept_max, canvas);
    measure_emit();
  } else {
    DecodeTap dummy_tap;
    run_vit_batch(c, nullptr, nullptr, is_int4, 0, pers, static_bytes, slot_bytes, p.B_max, p.ff_slice,
                  p.T_chunk, p.th_lat, p.tw_lat, !p.single_tile, p.kept_max, nullptr,
                  p.single_tile ? &dummy_tap : nullptr);
    if (!p.single_tile) {
      auto blend_scope = c.scope();
      carve_blend_buffers(c, p);
      measure_emit();
    }
  }
  return c.total_bytes();
}

struct DecodeChoice {
  DecodePlan plan;
  bool resident = true;
  std::size_t bytes = 0;
};

DecodeChoice select_decode_choice(int t, int h_lat, int w_lat, std::size_t static_bytes, std::size_t slot_bytes,
                                  bool is_int4, std::size_t limit_bytes, bool need_f32) {
  const DecodePlan full = make_decode_plan(t, h_lat, w_lat, false, k_max_tile_batch, k_ff_tile_slice, true, 0);
  const std::size_t full_bytes = measure_decode(full, static_bytes, slot_bytes, true, is_int4, need_f32);
  if (limit_bytes == 0 || full_bytes <= limit_bytes) return {full, true, full_bytes};

  auto try_cfg = [&](bool resident, int b_lim, int ff_lim, bool ts, int proj_t, DecodeChoice& out) -> bool {
    const DecodePlan p = make_decode_plan(t, h_lat, w_lat, false, b_lim, ff_lim, ts, proj_t);
    const std::size_t bytes = measure_decode(p, static_bytes, slot_bytes, resident, is_int4, need_f32);
    if (bytes <= limit_bytes) { out = {p, resident, bytes}; return true; }
    return false;
  };

  DecodeChoice choice{};
  if (full.tileshare) {
    const std::size_t ts_cap_bytes =
        (limit_bytes <= (std::size_t(1024) << 20)) ? std::min(limit_bytes, std::size_t(800) << 20) : limit_bytes;
    auto try_ts = [&](bool resident, int b_lim, int ff_lim, int proj_t) -> bool {
      const DecodePlan p = make_decode_plan(t, h_lat, w_lat, false, b_lim, ff_lim, true, proj_t);
      const std::size_t bytes = measure_decode(p, static_bytes, slot_bytes, resident, is_int4, need_f32);
      if (bytes <= ts_cap_bytes) { choice = {p, resident, bytes}; return true; }
      return false;
    };
    for (int b_cand : {full.B_max, 8, 4}) {
      if (b_cand > full.B_max) continue;
      if (try_ts(true, b_cand, k_ff_tile_slice, 0)) return choice;
      if (try_ts(true, b_cand, std::min(b_cand, 4), 1)) return choice;
    }
    for (int b_cand : {full.B_max, 8, 4, 2, 1}) {
      if (b_cand > full.B_max) continue;
      if (try_ts(false, b_cand, std::min(b_cand, 4), 1)) return choice;
    }
  }

  for (int b_cand : {full.B_max, 8, 4}) {
    if (b_cand > full.B_max) continue;
    if (try_cfg(true, b_cand, k_ff_tile_slice, false, 0, choice)) return choice;
  }
  for (int b_cand : {full.B_max, 8, 4, 2, 1}) {
    if (b_cand > full.B_max) continue;
    const int ff_lim = (!is_int4 && b_cand > 4) ? 4 : k_ff_tile_slice;
    if (try_cfg(false, b_cand, ff_lim, false, 0, choice)) return choice;
    if (ff_lim > 4 && try_cfg(false, b_cand, 4, false, 0, choice)) return choice;
  }
  const DecodePlan min_p = make_decode_plan(t, h_lat, w_lat, false, 1, 1, false, 0);
  return {min_p, false, measure_decode(min_p, static_bytes, slot_bytes, false, is_int4, need_f32)};
}

class D2hStager {
 public:
  explicit D2hStager(std::byte* pinned_base) : base_(pinned_base) {
    for (auto& slot : slots_) slot.ev = gpu::Event::create();
  }
  D2hStager(const D2hStager&) = delete;
  D2hStager& operator=(const D2hStager&) = delete;

  void copy_async(std::uint8_t* dst, const std::uint8_t* dev_src, std::size_t bytes, cudaStream_t stream) {
    if (bytes > k_half_bytes) {
      CUDA_CHECK(cudaMemcpyAsync(dst, dev_src, bytes, cudaMemcpyDeviceToHost, stream));
      return;
    }
    flush(slot_);
    std::byte* stage = base_ + std::size_t(slot_) * k_half_bytes;
    CUDA_CHECK(cudaMemcpyAsync(stage, dev_src, bytes, cudaMemcpyDeviceToHost, stream));
    slots_[slot_].ev.record(stream);
    slots_[slot_].dst = dst;
    slots_[slot_].src = stage;
    slots_[slot_].bytes = bytes;
    slots_[slot_].active = true;
    slot_ ^= 1;
  }

  void flush_all() { flush(0); flush(1); }

 private:
  static constexpr std::size_t k_half_bytes = k_pinned_io_bytes / 2;
  struct Pending {
    gpu::Event ev{};
    std::uint8_t* dst = nullptr;
    const std::byte* src = nullptr;
    std::size_t bytes = 0;
    bool active = false;
  };
  void flush(int idx) {
    if (!slots_[idx].active) return;
    slots_[idx].ev.sync();
    std::memcpy(slots_[idx].dst, slots_[idx].src, slots_[idx].bytes);
    slots_[idx].active = false;
  }
  std::byte* base_ = nullptr;
  Pending slots_[2];
  int slot_ = 0;
};

struct DecodeChunkState {
  const DecodePlan& p;
  const PersistentDecode& pers;
  Ring* ring = nullptr;
  const gpu::Event* layer_ready = nullptr;
  D2hStager& stager;
  std::vector<std::uint8_t>& out_u8;
  std::vector<float>* frames_f32 = nullptr;
  int out_f = 0;
  std::vector<float> lat_stage{};
  bool has_prev_overlap = false;
  int pass_idx = 0, write_pos = 0, prev_overlap_frames = 0;

  void ensure_out_u8() {
    if (!out_u8.empty()) return;
    const std::size_t n = std::size_t(out_f) * p.H * p.W * k_rgb_channels;
    out_u8.resize(n);
    if (frames_f32) frames_f32->resize(n);
  }
};

void emit_decode_frames(nn::Ctx& c, DecodeChunkState& st, const __half* dev_frames, int n_frames) {
  const int copy_f = std::min(n_frames, std::max(0, st.out_f - st.write_pos));
  if (copy_f <= 0) return;
  auto emit_scope = c.scope();
  auto dev_out_u8 = c.alloc<std::uint8_t>(copy_f * st.p.H, st.p.W * k_rgb_channels);
  auto dev_out_f32 = st.frames_f32 ? c.alloc<float>(copy_f * st.p.H, st.p.W * k_rgb_channels) : nn::Tensor<float>{};
  launch_finalize_frames(dev_frames, copy_f, st.p.H, st.p.W, dev_out_u8.data, dev_out_f32.data, c.stream);
  st.ensure_out_u8();
  const std::size_t byte_off = std::size_t(st.write_pos) * st.p.H * st.p.W * k_rgb_channels;
  st.stager.copy_async(st.out_u8.data() + byte_off, dev_out_u8.data, dev_out_u8.bytes(), c.stream);
  if (st.frames_f32) {
    CUDA_CHECK(cudaMemcpyAsync(st.frames_f32->data() + byte_off, dev_out_f32.data, dev_out_f32.bytes(),
                               cudaMemcpyDeviceToHost, c.stream));
  }
  st.write_pos += copy_f;
}

}

void blend_tiles_2d(const Tiles& ty, const Tiles& tx, int th, int tw, int H, int W, int fc,
                    __half* canvas, __half* left, __half*& strip, __half*& new_strip,
                    int& out_y, int& out_x, __half* tiles_px, int first_tile, int batch_tiles,
                    cudaStream_t stream) {
  const int ny = int(ty.start.size()), nx = int(tx.start.size());
  const std::size_t tile_elems = std::size_t(fc) * th * tw;
  for (int bi = 0; bi < batch_tiles; ++bi) {
    const int t_idx = first_tile + bi, i = t_idx / nx, j = t_idx % nx;
    if (j == 0) out_x = 0;
    const int oy_prev = i > 0 ? ty.overlap[i - 1] : 0, oy_next = i < ny - 1 ? ty.overlap[i] : 0;
    const int ox_prev = j > 0 ? tx.overlap[j - 1] : 0, ox_next = j < nx - 1 ? tx.overlap[j] : 0;
    const int keep_h = th - oy_next, keep_w = tw - ox_next;
    __half* tile = tiles_px + std::size_t(bi) * tile_elems;
    if (i > 0) launch_blend_strip_y(strip, tile, fc, th, tw, oy_prev, W, tx.start[j], stream);
    if (j > 0) launch_blend_left_x(left, tile, fc, th, tw, ox_prev, stream);
    if (j < nx - 1) launch_copy_rect(tile, th, tw, 0, keep_w, left, th, ox_next, 0, 0, fc, th, ox_next, stream);
    if (i < ny - 1)
      launch_copy_rect(tile, th, tw, keep_h, 0, new_strip, oy_next, W, 0, out_x, fc, oy_next, keep_w, stream);
    launch_copy_rect(tile, th, tw, 0, 0, canvas, H, W, out_y, out_x, fc, keep_h, keep_w, stream);
    out_x += keep_w;
    if (j == nx - 1) { std::swap(strip, new_strip); out_y += keep_h; }
  }
}

struct Decoder::Impl {
  bool is_int4 = false;
  std::size_t vram_budget_bytes = 0;
  std::size_t static_bytes = static_weights_bytes(), slot_bytes = 0, layers_base_off_bytes = 0;
  std::array<float, k_latent_channels> latents_mean{}, latents_std{};
  std::unique_ptr<Pinned> pinned;
  mutable std::unique_ptr<Pinned> pinned_io;
  mutable PinnedUploader uploader;

  explicit Impl(int threads = PinnedUploader::k_default_threads)
      : uploader("vae_dec_uploader", k_upload_slot_bytes, threads) {}

  void ensure_gpu_ready(bool resident) const {
    if (!pinned_io) pinned_io = try_pin(k_pinned_io_bytes);
    if (!resident && pinned && !pinned->is_pinned()) {
      (void)pinned->pin(layers_base_off_bytes, std::size_t(k_dec_layers) * slot_bytes,
                        std::size_t(512) << 20, "vae_dec_pin");
    }
  }

  Pieces build_tileshare_pieces(int chunks, int tile_groups, int k_split) const {
    Pieces p;
    p.slot_bytes = slot_bytes;
    p.copies.reserve(std::size_t(chunks) * (std::size_t(tile_groups) * k_split + (k_dec_layers - k_split)));
    const std::byte* base = pinned->data() + layers_base_off_bytes;
    for (int ch = 0; ch < chunks; ++ch) {
      for (int tg = 0; tg < tile_groups; ++tg)
        for (int l = 0; l < k_split; ++l)
          p.copies.push_back({Copy{base + std::size_t(l) * slot_bytes, 0, slot_bytes}});
      for (int l = k_split; l < k_dec_layers; ++l)
        p.copies.push_back({Copy{base + std::size_t(l) * slot_bytes, 0, slot_bytes}});
    }
    return p;
  }

  void upload_decode_inputs(DecodePlan& p, const PersistentDecode& pers, bool resident, gpu::Stream& copy_stream,
                            gpu::Event& start_ev, std::array<gpu::Event, k_dec_layers>& layer_ready,
                            cudaStream_t stream) const {
    uploader.upload(pers.dev_static, pinned->data(), static_bytes, stream);
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_mean, latents_mean.data(), k_latent_channels * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_std, latents_std.data(), k_latent_channels * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    std::vector<int> tile_yx_host(std::size_t(p.total_tiles) * 2);
    for (int ti = 0; ti < p.ny; ++ti)
      for (int tj = 0; tj < p.nx; ++tj) {
        tile_yx_host[(ti * p.nx + tj) * 2] = p.ty.start[ti] / k_vae_ratio;
        tile_yx_host[(ti * p.nx + tj) * 2 + 1] = p.tx.start[tj] / k_vae_ratio;
      }
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_tile_yx, tile_yx_host.data(), tile_yx_host.size() * sizeof(int),
                               cudaMemcpyHostToDevice, stream));
    if (p.tileshare) build_tileshare_tables(p, pers, stream);
    if (!resident) return;
    copy_stream = gpu::Stream::create(true, true);
    start_ev = gpu::Event::create();
    start_ev.record(stream);
    start_ev.wait_on(copy_stream);
    const std::byte* host_layers = pinned->data() + layers_base_off_bytes;
    for (int l = 0; l < k_dec_layers; ++l) {
      layer_ready[l] = gpu::Event::create();
      uploader.upload(pers.dev_layers + std::size_t(l) * slot_bytes,
                      host_layers + std::size_t(l) * slot_bytes, slot_bytes, copy_stream);
      layer_ready[l].record(copy_stream);
    }
  }

  void emit_chunk_temporal(nn::Ctx& c, DecodeChunkState& st, int ch, const __half* canvas, int part0_len,
                           int part1_len) const {
    const DecodePlan& p = st.p;
    const PersistentDecode& pers = st.pers;
    const std::size_t frame_elems = std::size_t(k_rgb_channels) * p.H * p.W;
    if (p.still) { emit_decode_frames(c, st, canvas, 1); return; }
    if (part0_len > 0) {
      if (st.has_prev_overlap) {
        launch_blend_temporal(pers.dev_prev_overlap, const_cast<__half*>(canvas),
                              std::min({st.prev_overlap_frames, part0_len, k_frame_overlap}), int(frame_elems),
                              c.stream);
        st.has_prev_overlap = false;
      }
      emit_decode_frames(c, st, canvas, part0_len);
    }
    if (part1_len > 0) {
      CUDA_CHECK(cudaMemcpyAsync(pers.dev_prev_overlap, canvas + std::size_t(part0_len) * frame_elems,
                                 std::size_t(part1_len) * frame_elems * sizeof(__half), cudaMemcpyDeviceToDevice,
                                 c.stream));
      st.has_prev_overlap = true;
      st.prev_overlap_frames = part1_len;
    }
    if (ch == p.num_chunks - 1 && st.has_prev_overlap) {
      emit_decode_frames(c, st, pers.dev_prev_overlap, st.prev_overlap_frames);
      st.has_prev_overlap = false;
    }
  }

  void run_decode_chunk(nn::Ctx& c, DecodeChunkState& st, int ch, const float* latent, int t, int h_lat,
                        int w_lat) const {
    const DecodePlan& p = st.p;
    const PersistentDecode& pers = st.pers;
    int kept_host[32], kept_count = 0, t0_lat = 0, ct = p.T_chunk, part0_len = 1, part1_len = 0;
    if (p.still) {
      kept_host[kept_count++] = k_frame_pre_padding;
    } else {
      const ChunkFrames cf = chunk_frames(ch, p.z_t);
      t0_lat = cf.t0_lat;
      ct = cf.t1_lat - cf.t0_lat;
      part0_len = cf.part0;
      part1_len = cf.part1;
      for (int k = 0; k < cf.part0; ++k) kept_host[kept_count++] = k_frame_pre_padding + k;
      for (int k = 0; k < cf.part1; ++k) kept_host[kept_count++] = k_chunk_dec + k_frame_pre_padding + k;
    }

    const std::size_t lat_hw = std::size_t(h_lat) * w_lat;
    const int t_start = std::min(t0_lat, t - 1), t_slice = std::min(ct, t - t_start);
    CUDA_CHECK(cudaMemcpyAsync(pers.dev_kept, kept_host, std::size_t(kept_count) * sizeof(int),
                               cudaMemcpyHostToDevice, c.stream));
    const std::size_t slice_elems = std::size_t(t_slice) * lat_hw;
    st.lat_stage.resize(std::size_t(k_latent_channels) * slice_elems);
    for (int ch_c = 0; ch_c < k_latent_channels; ++ch_c) {
      std::memcpy(st.lat_stage.data() + std::size_t(ch_c) * slice_elems,
                  latent + (std::size_t(ch_c) * t + t_start) * lat_hw, slice_elems * sizeof(float));
    }
    uploader.upload(pers.dev_latent, st.lat_stage.data(), st.lat_stage.size() * sizeof(float), c.stream);

    if (p.tileshare) {
      if (is_int4)
        run_chunk_tileshare<true>(c, st.ring, st.layer_ready, ch, st.pass_idx, p, pers, static_bytes, slot_bytes,
                                  t_slice, ct);
      else
        run_chunk_tileshare<false>(c, st.ring, st.layer_ready, ch, st.pass_idx, p, pers, static_bytes, slot_bytes,
                                   t_slice, ct);
      Bump sb = Bump::over(pers.dev_static, static_bytes);
      const StaticWeights sw = carve_static(sb);
      auto post_scope = c.scope();
      auto canvas = c.alloc<__half>(p.kept_max * k_rgb_channels * p.H, p.W);
      project_tileshare_to_canvas(c, p, pers, sw, ct, kept_count, canvas);
      if (ch == 0) st.ensure_out_u8();
      emit_chunk_temporal(c, st, ch, canvas.data, part0_len, part1_len);
      return;
    }

    const std::size_t tile_px_elems = std::size_t(kept_count) * k_rgb_channels * p.th * p.tw;
    for (int tg = 0; tg < p.total_tiles; tg += p.B_max, ++st.pass_idx) {
      const int B = std::min(p.B_max, p.total_tiles - tg);
      launch_denorm_pack_tiles(pers.dev_latent, pers.dev_mean, pers.dev_std, pers.dev_tile_yx + tg * 2, B, t_slice, 0,
                               ct, h_lat, w_lat, p.th_lat, p.tw_lat, pers.dev_z, c.stream);
      run_vit_batch(c, st.ring, st.layer_ready, is_int4, st.pass_idx, pers, static_bytes, slot_bytes, B, p.ff_slice,
                    ct, p.th_lat, p.tw_lat, true, kept_count, pers.dev_tiles_px + std::size_t(tg) * tile_px_elems,
                    nullptr);
    }
    if (ch == 0) st.ensure_out_u8();
    auto blend_scope = c.scope();
    const BlendBuffers bb = carve_blend_buffers(c, p);
    __half *strip = bb.strip_a.data, *new_strip = bb.strip_b.data;
    int out_y = 0, out_x = 0;
    blend_tiles_2d(p.ty, p.tx, p.th, p.tw, p.H, p.W, kept_count * k_rgb_channels, bb.canvas.data, bb.left.data, strip,
                   new_strip, out_y, out_x, pers.dev_tiles_px, 0, p.total_tiles, c.stream);
    emit_chunk_temporal(c, st, ch, bb.canvas.data, part0_len, part1_len);
  }

  bool populate_host(const std::filesystem::path& checkpoint, DecodePrecision precision,
                     const std::atomic<bool>* cancel) {
    auto cancelled = [&] { return cancel && cancel->load(std::memory_order_acquire); };
    if (cancelled()) return false;
    is_int4 = (precision == DecodePrecision::int4);
    slot_bytes = layer_slot_bytes(is_int4);
    layers_base_off_bytes = round_up(static_bytes, std::size_t(256));
    const std::size_t total_bytes = layers_base_off_bytes + std::size_t(k_dec_layers) * slot_bytes;
    pinned = Pinned::unpinned(total_bytes);

    const Safetensors st(checkpoint);
    std::vector<HostCopy> batch;
    batch.reserve(96);
    queue_or_convert(st, "latents_mean", {k_latent_channels}, latents_mean.data(), k_latent_channels, batch);
    queue_or_convert(st, "latents_std", {k_latent_channels}, latents_std.data(), k_latent_channels, batch);

    Bump sb = Bump::over(pinned->data(), static_bytes);
    const StaticWeights sw = carve_static(sb);
    queue_or_convert(st, "post_quant_conv.weight", {k_latent_channels, k_latent_channels, 1, 1, 1}, sw.post_q_w,
                     std::size_t(k_latent_channels) * k_latent_channels, batch);
    queue_or_convert(st, "post_quant_conv.bias", {k_latent_channels}, sw.post_q_b, k_latent_channels, batch);
    std::vector<float> tmp_emb(std::size_t(k_dec_dim) * k_latent_channels);
    queue_or_convert(st, "decoder.x_embedder.weight", {k_dec_dim, k_latent_channels}, tmp_emb.data(), tmp_emb.size(),
                     batch);
    queue_or_convert(st, "decoder.x_embedder.bias", {k_dec_dim}, sw.x_emb_b, k_dec_dim, batch);
    queue_or_convert(st, "decoder.register_tokens", {1, k_dec_reg_tokens, k_dec_dim}, sw.reg_tokens,
                     std::size_t(k_dec_reg_tokens) * k_dec_dim, batch);
    queue_or_convert(st, "decoder.norm_out.weight", {k_dec_dim}, sw.norm_out_w, k_dec_dim, batch);
    queue_or_convert(st, "decoder.norm_out.bias", {k_dec_dim}, sw.norm_out_b, k_dec_dim, batch);
    queue_or_convert(st, "decoder.proj_out.weight", {k_dec_proj_out_dim, k_dec_dim}, sw.proj_out_w,
                     std::size_t(k_dec_proj_out_dim) * k_dec_dim, batch);
    queue_or_convert(st, "decoder.proj_out.bias", {k_dec_proj_out_dim}, sw.proj_out_b, k_dec_proj_out_dim, batch);
    if (!batch.empty()) {
      uploader.read_host_batch(batch);
      batch.clear();
    }
    for (int ch = 0; ch < k_dec_dim; ++ch)
      for (int c = 0; c < k_latent_channels; ++c)
        sw.x_emb_w[std::size_t(c) * k_dec_dim + ch] = tmp_emb[std::size_t(ch) * k_latent_channels + c];

    std::unique_ptr<W4WeightConverter> w4_conv;
    if (is_int4) w4_conv = std::make_unique<W4WeightConverter>();

    for (int l = 0; l < k_dec_layers; ++l) {
      if (cancelled()) return false;
      const std::string p = "decoder.transformer_blocks." + std::to_string(l);
      queue_or_convert(st, p + ".norm1.weight", {k_dec_dim}, sw.norm1 + std::size_t(l) * k_dec_dim, k_dec_dim, batch);
      queue_or_convert(st, p + ".norm2.weight", {k_dec_dim}, sw.norm2 + std::size_t(l) * k_dec_dim, k_dec_dim, batch);
      queue_or_convert(st, p + ".scale1", {k_dec_dim}, sw.scale1 + std::size_t(l) * k_dec_dim, k_dec_dim, batch);
      queue_or_convert(st, p + ".scale2", {k_dec_dim}, sw.scale2 + std::size_t(l) * k_dec_dim, k_dec_dim, batch);

      Bump lb = Bump::over(pinned->data() + layers_base_off_bytes + std::size_t(l) * slot_bytes, slot_bytes);
      const Layer lw = carve_layer(lb, is_int4);
      auto load_lin = [&](const char* sub, const nn::Linear& lin) {
        const linear::Weight& w = lin.w;
        const std::string key = p + sub;
        queue_or_convert(st, key + ".bias", {w.rows}, const_cast<__nv_bfloat16*>(w.bias),
                         static_cast<std::size_t>(w.rows), batch);
        if (w4_conv) {
          w4_conv->load(st, key, w, uploader);
        } else {
          const TensorView& wv = expect_tensor(st, key + ".weight", Dtype::i8, {w.rows, w.cols});
          expect_scale_float(st, key + ".weight_scale", w.rows);
          const TensorView& sv = st.at(key + ".weight_scale");
          batch.push_back({w.codes, st.slice(wv)});
          if (sv.dtype == Dtype::f32) batch.push_back({w.scale, st.slice(sv)});
          else read_into(st, key + ".weight_scale", w.scale, static_cast<std::size_t>(w.rows));
        }
      };
      load_lin(".attn.to_qkv", lw.qkv);
      load_lin(".attn.to_out", lw.out);
      load_lin(".ff.w1", lw.w1);
      load_lin(".ff.w2", lw.w2);
      if (!batch.empty() && ((l + 1) % 4 == 0 || l + 1 == k_dec_layers)) {
        uploader.read_host_batch(batch);
        batch.clear();
      }
    }
    return !cancelled();
  }
};

Decoder::Decoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

Decoder::Decoder(const std::filesystem::path& checkpoint, DecodePrecision precision)
    : impl_(std::make_unique<Impl>()) {
  (void)impl_->populate_host(checkpoint, precision, nullptr);
}

std::unique_ptr<Decoder> Decoder::load_host(const std::filesystem::path& checkpoint, DecodePrecision precision,
                                            int threads, const std::atomic<bool>* cancel) {
  if (precision == DecodePrecision::int4)
    throw std::invalid_argument("vae::Decoder::load_host: int4 conversion requires GPU");
  auto impl = std::make_unique<Impl>(threads);
  if (!impl->populate_host(checkpoint, precision, cancel)) return nullptr;
  return std::unique_ptr<Decoder>(new Decoder(std::move(impl)));
}

Decoder::~Decoder() = default;

void Decoder::set_vram_budget(std::size_t bytes) { impl_->vram_budget_bytes = bytes; }

int Decoder::output_frames(int latent_t) {
  if (latent_t <= 0) throw std::invalid_argument("vae decoder: latent_t must be positive");
  if (latent_t == 1) return 1;
  const auto [pad, num_chunks] = decode_temporal_chunks(latent_t);
  const int z_len = latent_t + pad;
  int total = 0, final_overlap = 0;
  for (int ch = 0; ch < num_chunks; ++ch) {
    const ChunkFrames cf = chunk_frames(ch, z_len);
    total += cf.part0;
    final_overlap = cf.part1;
  }
  return total + final_overlap - decode_temporal_pad_frames(z_len, pad);
}

std::size_t Decoder::host_bytes(DecodePrecision precision) noexcept {
  const bool is_int4 = (precision == DecodePrecision::int4);
  return round_up(static_weights_bytes(), std::size_t(256)) + std::size_t(k_dec_layers) * layer_slot_bytes(is_int4);
}

std::size_t Decoder::scratch_bytes(int t, int h, int w, DecodePrecision precision, std::size_t vram_budget) {
  const bool is_int4 = (precision == DecodePrecision::int4);
  return select_decode_choice(t, h, w, static_weights_bytes(), layer_slot_bytes(is_int4), is_int4, vram_budget, false)
      .bytes;
}

std::size_t Decoder::scratch_bytes(int t, int h, int w) const {
  return Decoder::scratch_bytes(t, h, w, impl_->is_int4 ? DecodePrecision::int4 : DecodePrecision::int8,
                                impl_->vram_budget_bytes);
}

DecodeTap Decoder::decode_tile(const float* post_quant_z, int t, int h, int w, void* scratch, std::size_t scratch_bytes,
                               cudaStream_t stream) const {
  const DecodePlan p = make_decode_plan(t, h, w, true);
  const std::size_t limit_bytes =
      impl_->vram_budget_bytes > 0 ? std::min(impl_->vram_budget_bytes, scratch_bytes) : scratch_bytes;
  const bool resident =
      limit_bytes >= measure_decode(p, impl_->static_bytes, impl_->slot_bytes, true, impl_->is_int4, false);
  impl_->ensure_gpu_ready(resident);
  gpu::StreamSyncGuard stream_guard{stream};
  struct DrainGuard {
    PinnedUploader* up;
    gpu::Stream* copy;
    ~DrainGuard() noexcept {
      if (up) up->drain();
      if (copy && *copy) gpu::drain_teardown(*copy);
    }
  } drain_guard{&impl_->uploader, nullptr};
  nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes, stream);
  const PersistentDecode pers =
      carve_persistent(c, p, impl_->static_bytes, impl_->slot_bytes, resident, impl_->is_int4);

  impl_->uploader.upload(pers.dev_static, impl_->pinned->data(), impl_->static_bytes, stream);
  if (resident) {
    impl_->uploader.upload(pers.dev_layers, impl_->pinned->data() + impl_->layers_base_off_bytes,
                           std::size_t(k_dec_layers) * impl_->slot_bytes, stream);
  }
  const std::size_t z_bytes = std::size_t(k_latent_channels) * t * h * w * sizeof(float);
  impl_->uploader.upload(pers.dev_z, post_quant_z, z_bytes, stream);

  Pieces ring_pieces;
  std::unique_ptr<Ring> ring;
  if (!resident) {
    ring_pieces = Pieces::uniform(impl_->pinned->data() + impl_->layers_base_off_bytes, impl_->slot_bytes,
                                  k_dec_layers, 1);
    ring = std::make_unique<Ring>(ring_pieces, k_ring_slots, pers.dev_ring, stream);
  }
  DecodeTap tap;
  run_vit_batch(c, ring.get(), nullptr, impl_->is_int4, 0, pers, impl_->static_bytes, impl_->slot_bytes, 1, 1, t, h, w,
                false, 0, nullptr, &tap);
  impl_->uploader.drain();
  stream_guard.dismiss();
  return tap;
}

std::vector<std::uint8_t> Decoder::decode(const float* latent, int t, int h_lat, int w_lat, void* scratch,
                                          std::size_t scratch_bytes, cudaStream_t stream,
                                          std::vector<float>* frames_f32) const {
  const bool need_f32 = (frames_f32 != nullptr);
  const std::size_t limit_bytes =
      impl_->vram_budget_bytes > 0 ? std::min(impl_->vram_budget_bytes, scratch_bytes) : scratch_bytes;
  DecodeChoice choice = select_decode_choice(t, h_lat, w_lat, impl_->static_bytes, impl_->slot_bytes, impl_->is_int4,
                                             limit_bytes, need_f32);
  DecodePlan& p = choice.plan;
  if (!p.tileshare && p.total_tiles > 1)
    log("[tela:perf]", "event=vae_tileshare_fallback reason=vram_budget impact=independent_tiles");
  const bool resident = choice.resident;
  impl_->ensure_gpu_ready(resident);

  nn::Ctx c = nn::Ctx::over(scratch, scratch_bytes, stream);
  const PersistentDecode pers =
      carve_persistent(c, p, impl_->static_bytes, impl_->slot_bytes, resident, impl_->is_int4);

  gpu::Event start_ev;
  std::array<gpu::Event, k_dec_layers> layer_ready;
  gpu::Stream copy_stream;
  Pieces ring_pieces;
  std::unique_ptr<Ring> ring;
  std::vector<std::uint8_t> out_u8;
  gpu::StreamSyncGuard stream_guard{stream};
  struct DecodeDrainGuard {
    PinnedUploader* up;
    gpu::Stream* copy;
    ~DecodeDrainGuard() noexcept {
      if (up) up->drain();
      if (copy && *copy) gpu::drain_teardown(*copy);
    }
  } drain_guard{&impl_->uploader, &copy_stream};
  impl_->upload_decode_inputs(p, pers, resident, copy_stream, start_ev, layer_ready, stream);

  if (!resident) {
    ring_pieces = p.tileshare
                      ? impl_->build_tileshare_pieces(p.num_chunks, p.tile_groups, p.tileshare_k)
                      : Pieces::uniform(impl_->pinned->data() + impl_->layers_base_off_bytes, impl_->slot_bytes,
                                        k_dec_layers, p.num_chunks * p.tile_groups);
    ring = std::make_unique<Ring>(ring_pieces, k_ring_slots, pers.dev_ring, stream);
  }
  D2hStager stager(impl_->pinned_io->data());
  DecodeChunkState state{.p = p, .pers = pers, .ring = ring.get(),
                         .layer_ready = resident ? layer_ready.data() : nullptr,
                         .stager = stager, .out_u8 = out_u8, .frames_f32 = frames_f32,
                         .out_f = output_frames(t)};
  for (int ch = 0; ch < p.num_chunks; ++ch) impl_->run_decode_chunk(c, state, ch, latent, t, h_lat, w_lat);

  stager.flush_all();
  gpu::sync_download(stream);
  impl_->uploader.drain();
  stream_guard.dismiss();
  if (copy_stream) gpu::sync_download(copy_stream);
  return out_u8;
}

}
