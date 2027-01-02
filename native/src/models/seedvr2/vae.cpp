#include "models/seedvr2/vae.h"

#include "core/bump.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/exec.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/ring.h"
#include "core/scope_guard.h"
#include "core/spill_file.h"
#include "gpu/memory_plan.h"
#include "gpu/pinned.h"
#include "kernels/conv/conv3d_bf16.h"
#include "models/common/tile.h"
#include "models/seedvr2/config.h"
#include "models/seedvr2/kernels/vae_ops.h"
#include "models/seedvr2/window.h"
#include "nn/ctx.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tela::models::seedvr2 {
namespace {

constexpr int k_enc_ch[4] = {128, 256, 512, 512};
constexpr int k_dec_ch[4] = {512, 512, 256, 128};
constexpr int k_enc_cache_slots = 32;
constexpr int k_dec_cache_slots = 48;

std::atomic<std::uint64_t> g_vae_enc_tiled_epoch{0};
std::atomic<std::uint64_t> g_vae_dec_tiled_epoch{0};
std::atomic<std::uint64_t> g_vae_dec_windowed_epoch{0};

template <class Fn>
void parallel_for_int(int count, Fn&& fn) {
  core::parallel_for(count, 0, std::forward<Fn>(fn));
}

enum class MemState : std::uint8_t { disabled, initializing, active };

struct CacheSlot {
  __nv_bfloat16* dev = nullptr;
  std::size_t elems = 0;
};

struct CausalCache {
  std::vector<CacheSlot> slots;
  int cursor = 0;
  Bump bump{};
  bool measuring = false;
  bool save = true;

  void reset(int num_slots) {
    slots.assign(static_cast<std::size_t>(num_slots), {});
    cursor = 0;
    bump = {};
    measuring = false;
    save = true;
  }
  void begin_slice() noexcept { cursor = 0; }
  CacheSlot& next() { return slots[static_cast<std::size_t>(cursor++)]; }
  void ensure_arena(Arena& arena) {
    if (bump.bytes() == 0) return;
    if (arena.capacity() < bump.bytes()) arena.resize(bump.bytes());
    Bump cb = Bump::over(arena.at(0), arena.capacity());
    for (CacheSlot& s : slots) {
      if (s.elems > 0) s.dev = cb.alloc<__nv_bfloat16>(s.elems);
    }
  }
};

void update_gpu_cache_slot(__nv_bfloat16* dst, const __nv_bfloat16* x, int frames_in, int cache_sz,
                           std::size_t frame_elems, bool has_prev, cudaStream_t stream) {
  const std::size_t frame_bytes = frame_elems * sizeof(__nv_bfloat16);
  const int from_x = std::min(frames_in, cache_sz);
  const int keep_prev = cache_sz - from_x;
  if (keep_prev > 0) {
    if (has_prev) {
      CUDA_CHECK(cudaMemcpyAsync(dst, dst + std::size_t(cache_sz - keep_prev) * frame_elems,
                                 std::size_t(keep_prev) * frame_bytes, cudaMemcpyDeviceToDevice, stream));
    } else {
      for (int k = 0; k < keep_prev; ++k) {
        CUDA_CHECK(cudaMemcpyAsync(dst + std::size_t(k) * frame_elems, x, frame_bytes, cudaMemcpyDeviceToDevice,
                                   stream));
      }
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(dst + std::size_t(keep_prev) * frame_elems,
                             x + std::size_t(frames_in - from_x) * frame_elems, std::size_t(from_x) * frame_bytes,
                             cudaMemcpyDeviceToDevice, stream));
}

int run_causal_conv(nn::Ctx& c, const VaeConvW& w, const __nv_bfloat16* x, int frames_in, int h_in, int w_in,
                    int stride_t, int stride_s, int pad_s, __nv_bfloat16* out, const __nv_bfloat16* residual,
                    MemState state, CausalCache& cache) {
  auto sc = c.scope();
  const int cache_sz = w.kt - stride_t;
  const bool use_cache = (cache_sz > 0 && state != MemState::disabled);
  const std::size_t frame_elems = std::size_t(h_in) * w_in * w.c_in;
  CacheSlot* slot = (use_cache && (cache.measuring || !c.is_measuring())) ? &cache.next() : nullptr;
  if (cache.measuring && slot != nullptr) {
    slot->elems = std::size_t(cache_sz) * frame_elems;
    (void)cache.bump.alloc<__nv_bfloat16>(slot->elems);
  }
  const bool has_prev = (state == MemState::active && cache_sz > 0);
  const int pad_t = (w.kt == 1) ? 0 : (has_prev ? cache_sz : 2);
  const int frames_out = (w.kt == 1) ? frames_in : ((frames_in + pad_t - w.kt) / stride_t + 1);
  const int h_out = (stride_s == 1) ? h_in : (h_in / stride_s);
  const int w_out = (stride_s == 1) ? w_in : (w_in / stride_s);

  const bool t1_collapse =
      (frames_in == 1 && state == MemState::disabled && w.kt == 3 && stride_t == 1 && !w.im2col_layout);
  nn::Tensor<__nv_bfloat16> w_t1{};
  if (t1_collapse) w_t1 = c.alloc<__nv_bfloat16>(w.c_out * 9, w.c_in);

  if (w.im2col_layout) {
    const int rows_out = frames_out * h_out * w_out;
    const int k_cols = w.kt * 9 * w.c_in;
    auto col = c.alloc<__nv_bfloat16>(rows_out, k_cols);
    if (!c.is_measuring()) {
      conv::im2col_3d(x, has_prev ? slot->dev : nullptr, col.data, frames_out, frames_in, has_prev ? cache_sz : 0, h_in,
                      w_in, w.c_in, w.kt, stride_t, pad_t, !has_prev && w.kt == 3, stride_s, pad_s, pad_s, h_out, w_out,
                      c.stream);
    }
    vae::run_linear_1x1(c, w.w, w.b_bf16, col.data, rows_out, w.c_out, k_cols, out, residual);
    if (c.is_measuring()) return frames_out;
  } else {
    if (c.is_measuring()) return frames_out;
    const __nv_bfloat16* w_ptr = w.w;
    int eff_kt = w.kt;
    int eff_pad_t = pad_t;
    bool eff_rep = (!has_prev && w.kt == 3);
    if (t1_collapse) {
      vae_ops::collapse_temporal_weights_t1(w.w, w_t1.data, std::size_t(w.c_out) * 9 * w.c_in, c.stream);
      w_ptr = w_t1.data;
      eff_kt = 1;
      eff_pad_t = 0;
      eff_rep = false;
    }
    conv::Conv3dParams cp{};
    cp.x = x;
    cp.cache = has_prev ? slot->dev : nullptr;
    cp.weight = w_ptr;
    cp.bias = w.b;
    cp.residual = residual;
    cp.out = out;
    cp.frames = frames_out;
    cp.c_len = has_prev ? cache_sz : 0;
    cp.h_in = h_in;
    cp.w_in = w_in;
    cp.h_out = h_out;
    cp.w_out = w_out;
    cp.c_in = w.c_in;
    cp.c_out = w.c_out;
    cp.kt = eff_kt;
    cp.stride = stride_s;
    cp.pad_top = pad_s;
    cp.pad_left = pad_s;
    cp.stride_t = stride_t;
    cp.frames_in = frames_in;
    cp.replicate_first_frame = eff_rep;
    cp.pad_t = eff_pad_t;
    conv::conv3d_bf16(cp, c.stream);
  }

  if (use_cache && cache.save && slot != nullptr && slot->dev != nullptr) {
    update_gpu_cache_slot(slot->dev, x, frames_in, cache_sz, frame_elems, has_prev, c.stream);
  }
  return frames_out;
}

void run_resnet(nn::Ctx& c, const VaeResnetW& r, __nv_bfloat16* x, __nv_bfloat16* out, int f, int h, int w_dim,
                MemState st, std::size_t act_elems, CausalCache& cache) {
  auto sc = c.scope();
  const std::size_t out_elems = round_up(std::size_t(f) * h * w_dim * r.norm2.channels, std::size_t(128));
  const bool reuse_h2 = (act_elems > 0) && (out_elems * 2 <= act_elems);
  __nv_bfloat16* h2_ptr =
      reuse_h2 ? (out + out_elems) : c.alloc<__nv_bfloat16>(f * h * w_dim, r.norm2.channels).data;
  const int hw = h * w_dim;
  if (r.has_shortcut) {
    vae::run_linear_1x1(c, r.shortcut.w, r.shortcut.b_bf16, x, f * hw, r.shortcut.c_out, r.shortcut.c_in, out);
    vae::run_group_norm(c, r.norm1.weight, r.norm1.bias, x, x, f, hw, r.norm1.channels, k_vae_groups, k_vae_norm_eps,
                        true);
    run_causal_conv(c, r.conv1, x, f, h, w_dim, 1, 1, 1, h2_ptr, nullptr, st, cache);
    vae::run_group_norm(c, r.norm2.weight, r.norm2.bias, h2_ptr, h2_ptr, f, hw, r.norm2.channels, k_vae_groups,
                        k_vae_norm_eps, true);
    run_causal_conv(c, r.conv2, h2_ptr, f, h, w_dim, 1, 1, 1, out, out, st, cache);
  } else {
    const std::size_t x_elems = round_up(std::size_t(f) * h * w_dim * r.norm1.channels, std::size_t(128));
    const bool reuse_h1 = (act_elems > 0) && (x_elems * 2 <= act_elems);
    {
      auto sc1 = c.scope();
      __nv_bfloat16* h1_ptr =
          reuse_h1 ? (x + x_elems) : c.alloc<__nv_bfloat16>(f * hw, r.norm1.channels).data;
      vae::run_group_norm(c, r.norm1.weight, r.norm1.bias, x, h1_ptr, f, hw, r.norm1.channels, k_vae_groups,
                          k_vae_norm_eps, true);
      run_causal_conv(c, r.conv1, h1_ptr, f, h, w_dim, 1, 1, 1, h2_ptr, nullptr, st, cache);
    }
    vae::run_group_norm(c, r.norm2.weight, r.norm2.bias, h2_ptr, h2_ptr, f, hw, r.norm2.channels, k_vae_groups,
                        k_vae_norm_eps, true);
    run_causal_conv(c, r.conv2, h2_ptr, f, h, w_dim, 1, 1, 1, out, x, st, cache);
  }
}

void crop_batch_to_tile(const std::uint8_t* src_rgb, int f_real, int src_h, int src_w, int y0, int x0, int tile_h,
                        int tile_w, std::vector<std::uint8_t>& tile_u8) {
  tile_u8.assign(std::size_t(f_real) * tile_h * tile_w * 3u, 0);
  parallel_for_int(f_real, [&](int f0, int f1) {
    for (int fi = f0; fi < f1; ++fi) {
      for (int y = 0; y < tile_h; ++y) {
        const int gy = y0 + y;
        if (gy >= src_h) break;
        const int copy_w = std::min(tile_w, src_w - x0);
        if (copy_w <= 0) continue;
        const std::uint8_t* src_row = src_rgb + ((std::size_t(fi) * src_h + gy) * src_w + x0) * 3u;
        std::uint8_t* dst_row = tile_u8.data() + ((std::size_t(fi) * tile_h + y) * tile_w) * 3u;
        std::memcpy(dst_row, src_row, std::size_t(copy_w) * 3u);
      }
    }
  });
}

}

void SeedVr2Vae::ensure_scratch(std::size_t bytes) {
  if (bytes > scratch_.capacity()) scratch_.resize(bytes);
}

int SeedVr2Vae::encode_tile_stream(int src_h, int src_w, int y0, int x0, int tile_h, int tile_w, int slice_latents,
                                   bool is_still, const std::uint8_t* prefix_u8, int prefix_count,
                                   FunctionRef<int(int max_frames, std::uint8_t* dst_rgb)> read_batch,
                                   FunctionRef<void(int lat_start, int lat_count, const float* slice_cthw)> on_slice,
                                   cudaStream_t stream) {
  const int h_lat = tile_h / 8;
  const int w_lat = tile_w / 8;
  const int split_pix = std::max(4, slice_latents * 4);
  const std::size_t src_frame_bytes = os::checked_rgb_bytes(1, src_h, src_w);
  const bool direct_copy = (y0 == 0 && x0 == 0 && tile_h == src_h && tile_w == src_w);

  CausalCache cache;
  cache.reset(k_enc_cache_slots);

  auto run_encode_slice = [&](nn::Ctx& c, const std::uint8_t* slice_u8, int f_in, int f_pad_slice, MemState st,
                              float* lat_slice_dev) {
    auto sc = c.scope();
    const std::size_t act_elems = std::size_t(f_pad_slice) * tile_h * tile_w * k_enc_ch[0];
    auto act_a = c.alloc<__nv_bfloat16>(static_cast<int>(act_elems / k_enc_ch[0]), k_enc_ch[0]);
    auto act_b = c.alloc<__nv_bfloat16>(static_cast<int>(act_elems / k_enc_ch[0]), k_enc_ch[0]);
    __nv_bfloat16* cur_ptr = act_a.data;
    __nv_bfloat16* nxt_ptr = act_b.data;

    int cur_f = f_pad_slice, cur_h = tile_h, cur_w = tile_w;
    {
      auto sc_in = c.scope();
      auto u8_dev = c.alloc<std::uint8_t>(f_in * tile_h * tile_w, 3);
      auto x_rgb = c.alloc<__nv_bfloat16>(f_pad_slice * tile_h * tile_w, 3);
      if (!c.is_measuring()) {
        gpu::StreamSyncGuard sg(c.stream);
        CUDA_CHECK(cudaMemcpyAsync(u8_dev.data, slice_u8, std::size_t(f_in) * tile_h * tile_w * 3u,
                                   cudaMemcpyHostToDevice, c.stream));
        vae_ops::rgb_u8_to_bf16_pad(u8_dev.data, x_rgb.data, f_in, tile_h, tile_w, f_pad_slice, tile_h, tile_w,
                                    c.stream);
      }
      run_causal_conv(c, enc_.conv_in, x_rgb.data, cur_f, cur_h, cur_w, 1, 1, 1, cur_ptr, nullptr, st, cache);
    }

    for (int bi = 0; bi < 4; ++bi) {
      const VaeDownBlockW& blk = enc_.down[bi];
      run_resnet(c, blk.resnets[0], cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, 0, cache);
      std::swap(cur_ptr, nxt_ptr);
      run_resnet(c, blk.resnets[1], cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, 0, cache);
      std::swap(cur_ptr, nxt_ptr);
      if (blk.has_downsample) {
        const int st_t = blk.temporal_down ? 2 : 1;
        const int pad_t = blk.temporal_down ? ((st == MemState::active) ? 1 : 2) : 0;
        const int next_f = blk.temporal_down ? ((cur_f + pad_t - 3) / 2 + 1) : cur_f;
        const int next_h = cur_h / 2;
        const int next_w = cur_w / 2;
        run_causal_conv(c, blk.downsample, cur_ptr, cur_f, cur_h, cur_w, st_t, 2, 0, nxt_ptr, nullptr, st, cache);
        std::swap(cur_ptr, nxt_ptr);
        cur_f = next_f;
        cur_h = next_h;
        cur_w = next_w;
      }
    }

    run_resnet(c, enc_.mid.resnet0, cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, 0, cache);
    std::swap(cur_ptr, nxt_ptr);
    vae::run_mid_attn(c,
                      {enc_.mid.attn.group_norm.weight, enc_.mid.attn.group_norm.bias, enc_.mid.attn.to_q.w,
                       enc_.mid.attn.to_q.b_bf16, enc_.mid.attn.to_k.w, enc_.mid.attn.to_k.b_bf16, enc_.mid.attn.to_v.w,
                       enc_.mid.attn.to_v.b_bf16, enc_.mid.attn.to_out.w, enc_.mid.attn.to_out.b_bf16,
                       enc_.mid.attn.group_norm.channels, k_vae_groups, k_vae_norm_eps},
                      cur_ptr, cur_f, cur_h * cur_w);
    run_resnet(c, enc_.mid.resnet1, cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, 0, cache);
    std::swap(cur_ptr, nxt_ptr);
    vae::run_group_norm(c, enc_.norm_out.weight, enc_.norm_out.bias, cur_ptr, cur_ptr, cur_f, cur_h * cur_w,
                        enc_.norm_out.channels, k_vae_groups, k_vae_norm_eps, true);

    run_causal_conv(c, enc_.conv_out, cur_ptr, cur_f, cur_h, cur_w, 1, 1, 1, nxt_ptr, nullptr, st, cache);
    if (!c.is_measuring()) {
      vae_ops::split_latent_mean_scale(nxt_ptr, lat_slice_dev, cur_f, cur_h, cur_w, k_vae_scale, c.stream);
    }
  };

  int prefix_pos = 0;
  bool source_eof = false;
  bool has_carry = false;
  std::vector<std::uint8_t> carry_frame(src_frame_bytes);

  auto pull_frames = [&](int want, std::uint8_t* dst) -> int {
    int got = 0;
    if (has_carry && got < want) {
      std::memcpy(dst, carry_frame.data(), src_frame_bytes);
      has_carry = false;
      ++got;
    }
    while (prefix_pos < prefix_count && got < want) {
      std::memcpy(dst + std::size_t(got) * src_frame_bytes,
                  prefix_u8 + std::size_t(prefix_pos) * src_frame_bytes, src_frame_bytes);
      ++prefix_pos;
      ++got;
    }
    while (!source_eof && got < want) {
      throw_if_cancelled(cancel_flag_);
      const int n = read_batch(want - got, dst + std::size_t(got) * src_frame_bytes);
      if (n <= 0) {
        source_eof = true;
        break;
      }
      got += n;
    }
    return got;
  };

  std::vector<std::uint8_t> batch_rgb(std::size_t(split_pix + 2) * src_frame_bytes);
  std::vector<std::uint8_t> tile_u8;
  std::vector<float> slice_lat;

  auto execute_slice = [&](const std::uint8_t* src_batch, int f_in, int f_pad, int lat_start, int lat_count,
                           MemState st, bool save_cache) {
    throw_if_cancelled(cancel_flag_);
    cache.begin_slice();
    cache.save = save_cache;
    const std::uint8_t* slice_ptr = src_batch;
    if (!direct_copy) {
      crop_batch_to_tile(src_batch, f_in, src_h, src_w, y0, x0, tile_h, tile_w, tile_u8);
      slice_ptr = tile_u8.data();
    }
    nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
    auto lat_dev = ctx.alloc<float>(k_latent_channels * lat_count * h_lat, w_lat);
    run_encode_slice(ctx, slice_ptr, f_in, f_pad, st, lat_dev.data);

    slice_lat.resize(std::size_t(k_latent_channels) * lat_count * h_lat * w_lat);
    {
      gpu::StreamSyncGuard sg(stream);
      CUDA_CHECK(cudaMemcpyAsync(slice_lat.data(), lat_dev.data, slice_lat.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream));
    }
    on_slice(lat_start, lat_count, slice_lat.data());
  };

  const int first_want = is_still ? 1 : (split_pix + 2);
  const int first_got = pull_frames(first_want, batch_rgb.data());
  if (first_got <= 0) throw parse::ValidationError("seedvr2: input video has 0 frames");

  if (is_still || first_got <= split_pix + 1) {
    const int f_pad = pad_temporal_frames(first_got);
    const int lat_count = (f_pad - 1) / 4 + 1;
    nn::Ctx measure = nn::Ctx::measure();
    cache.measuring = false;
    auto lat_dev = measure.alloc<float>(k_latent_channels * lat_count * h_lat, w_lat);
    run_encode_slice(measure, nullptr, first_got, f_pad, MemState::disabled, lat_dev.data);
    ensure_scratch(measure.total_bytes());
    execute_slice(batch_rgb.data(), first_got, f_pad, 0, lat_count, MemState::disabled, false);
    return first_got;
  }

  std::memcpy(carry_frame.data(), batch_rgb.data() + std::size_t(split_pix + 1) * src_frame_bytes, src_frame_bytes);
  has_carry = true;

  const int init_frames = split_pix + 1;
  const int init_lat = (init_frames - 1) / 4 + 1;
  const int active_lat = split_pix / 4;

  std::size_t max_scratch = 0;
  {
    nn::Ctx m0 = nn::Ctx::measure();
    cache.measuring = true;
    cache.begin_slice();
    auto lat0 = m0.alloc<float>(k_latent_channels * init_lat * h_lat, w_lat);
    run_encode_slice(m0, nullptr, init_frames, init_frames, MemState::initializing, lat0.data);
    cache.measuring = false;
    max_scratch = std::max(max_scratch, m0.total_bytes());
  }
  {
    nn::Ctx m1 = nn::Ctx::measure();
    cache.measuring = false;
    auto lat1 = m1.alloc<float>(k_latent_channels * active_lat * h_lat, w_lat);
    run_encode_slice(m1, nullptr, split_pix, split_pix, MemState::active, lat1.data);
    max_scratch = std::max(max_scratch, m1.total_bytes());
  }
  ensure_scratch(max_scratch);
  cache.ensure_arena(cache_arena_);

  execute_slice(batch_rgb.data(), init_frames, init_frames, 0, init_lat, MemState::initializing, true);
  int lat_pos = init_lat;
  int total_frames = init_frames;

  for (;;) {
    const int got = pull_frames(split_pix, batch_rgb.data());
    if (got <= 0) break;
    const int f_pad = static_cast<int>(round_up(std::size_t(got), std::size_t(4)));
    const int lat_count = f_pad / 4;
    execute_slice(batch_rgb.data(), got, f_pad, lat_pos, lat_count, MemState::active, got == split_pix);
    lat_pos += lat_count;
    total_frames += got;
    if (got < split_pix) break;
  }
  return total_frames;
}

int SeedVr2Vae::encode(const EncodeStreamConfig& config,
                       FunctionRef<int(int max_frames, std::uint8_t* dst_rgb)> read_batch,
                       FunctionRef<void()> reset_source, LatentStore& out_latents, cudaStream_t stream,
                       bool* used_tiling) {
  TELA_CHECK(has_enc_, "seedvr2 vae: encoder weights not loaded");
  TELA_CHECK(config.height > 0 && config.width > 0 && read_batch, "seedvr2 vae::encode: invalid inputs");
  gpu::DeviceGuard dg(device_);

  const auto [h_pad, w_pad] = pad_spatial_dims(config.height, config.width, 16);
  const int h_lat = h_pad / 8;
  const int w_lat = w_pad / 8;
  TELA_CHECK(out_latents.channels() == k_latent_channels && out_latents.h_lat() == h_lat &&
                 out_latents.w_lat() == w_lat,
             "seedvr2 vae::encode: LatentStore dimensions mismatch");

  const std::size_t frame_rgb_bytes = os::checked_rgb_bytes(1, config.height, config.width);
  std::vector<std::uint8_t> probe_buf;
  int probe_count = 0;
  bool is_still = false;
  if (config.frame_count_hint > 0) {
    is_still = (config.frame_count_hint == 1);
  } else {
    probe_buf.resize(2u * frame_rgb_bytes);
    while (probe_count < 2) {
      throw_if_cancelled(cancel_flag_);
      const int n = read_batch(2 - probe_count, probe_buf.data() + std::size_t(probe_count) * frame_rgb_bytes);
      if (n <= 0) break;
      probe_count += n;
    }
    if (probe_count <= 0) throw parse::ValidationError("seedvr2: input video has 0 frames");
    is_still = (probe_count == 1);
  }

  const int t_pad_hint = (config.frame_count_hint > 0) ? pad_temporal_frames(config.frame_count_hint) : 0;
  const std::size_t usable =
      vram::usable_bytes(device_, scratch_.capacity() + cache_arena_.capacity(), config.vram_budget_bytes);
  const std::size_t tile_budget = (usable * 88) / 100;
  auto exact_enc_bytes = [&](int th, int tw, int s_lat) noexcept -> std::size_t {
    int fp = 1;
    bool needs_cache = false;
    if (!is_still) {
      if (t_pad_hint > 0) {
        fp = std::min(t_pad_hint, s_lat * 4 + 1);
        needs_cache = (t_pad_hint > fp);
      } else {
        fp = s_lat * 4 + 1;
        needs_cache = true;
      }
    }
    const std::size_t hw = std::size_t(th) * std::size_t(tw);
    const std::size_t cache_b = needs_cache ? (hw * 972u * 4u) : 0u;
    const std::size_t scratch_b = std::size_t(fp) * hw * 512u * 2u + (std::size_t(128) << 20);
    return scratch_b + cache_b;
  };

  int slice_lat = (usable < (std::size_t(4) << 30)) ? 1 : 2;
  std::vector<TileRange> tiles;
  int ov = std::max(0, (config.tile_overlap_px / 8) * 8);
  if (config.tile_px > 0) {
    const int ti = std::max(64, (config.tile_px / 16) * 16);
    ov = std::min(ov, ti - 16);
    if (h_pad > ti || w_pad > ti) tiles = build_tile_ranges(h_pad, w_pad, ti, ti, ov, ov);
    else tiles = {{0, h_pad, 0, w_pad}};
  } else {
    if (!is_still && exact_enc_bytes(h_pad, w_pad, 2) > tile_budget) slice_lat = 1;
    tiles = pick_auto_tile_grid(h_pad, w_pad, ov, 16, tile_budget,
                                [&](int th, int tw) { return exact_enc_bytes(th, tw, slice_lat); });
  }

  const bool do_tile = (tiles.size() > 1);
  if (used_tiling) *used_tiling = do_tile;

  if (!do_tile) {
    auto on_slice = [&](int, int lat_count, const float* slice_cthw) {
      out_latents.append_slice_cthw(slice_cthw, lat_count);
    };
    return encode_tile_stream(config.height, config.width, 0, 0, h_pad, w_pad, slice_lat, is_still,
                              probe_count > 0 ? probe_buf.data() : nullptr, probe_count, read_batch, on_slice, stream);
  }

  TELA_CHECK(reset_source, "seedvr2 vae::encode: tiled encode requires reset_source");
  perf::state().note_once(g_vae_enc_tiled_epoch, "seedvr2_vae_tiled",
                          "SeedVR2 VAE encoder running with spatial tiling");

  const int blend_ov = ov / 8;
  std::vector<float> weight_acc(std::size_t(h_lat) * w_lat, 0.0f);
  std::vector<std::vector<float>> tile_wh(tiles.size());
  std::vector<std::vector<float>> tile_ww(tiles.size());
  for (std::size_t ti = 0; ti < tiles.size(); ++ti) {
    const TileRange& tr = tiles[ti];
    accumulate_tile_weights((tr.y1 - tr.y0) / 8, (tr.x1 - tr.x0) / 8, tr.y0 / 8, tr.x0 / 8, tr.y0 > 0, tr.y1 < h_pad,
                            tr.x0 > 0, tr.x1 < w_pad, w_lat, blend_ov, tile_wh[ti], tile_ww[ti], weight_acc);
  }

  const int est_t_lat = (t_pad_hint > 0) ? ((t_pad_hint - 1) / 4 + 1) : 0;
  const std::size_t est_bytes =
      (est_t_lat > 0) ? checked::mul(std::size_t(est_t_lat), out_latents.frame_bytes()) : 0u;
  const std::size_t in_ram_limit = std::min(config.latent_ram_budget_bytes, out_latents.ram_budget_bytes());
  const bool in_ram_accum = (!out_latents.is_spilled() && est_t_lat > 0 && est_bytes <= in_ram_limit);

  if (in_ram_accum) {
    out_latents.reserve_zeroed_ram(est_t_lat);
    int t_in_0 = 0;
    int t_lat_0 = 0;
    for (std::size_t ti = 0; ti < tiles.size(); ++ti) {
      throw_if_cancelled(cancel_flag_);
      if (ti > 0) reset_source();
      const TileRange& tr = tiles[ti];
      const int th = tr.y1 - tr.y0;
      const int tw = tr.x1 - tr.x0;
      const int th_l = th / 8;
      const int tw_l = tw / 8;
      const int ys = tr.y0 / 8;
      const int xs = tr.x0 / 8;
      const std::vector<float>& wh = tile_wh[ti];
      const std::vector<float>& ww = tile_ww[ti];
      int tile_lat_total = 0;

      auto on_slice = [&](int lat_start, int lat_count, const float* slice_cthw) {
        TELA_CHECK(lat_start + lat_count <= est_t_lat,
                   "seedvr2 vae::encode: source produced more frames than frame_count_hint");
        tile_lat_total = std::max(tile_lat_total, lat_start + lat_count);
        for (int fi = 0; fi < lat_count; ++fi) {
          float* dst_frame = out_latents.mutable_ram_frame_chw(lat_start + fi);
          for (int ch = 0; ch < k_latent_channels; ++ch) {
            for (int y = 0; y < th_l; ++y) {
              const float wy = wh[static_cast<std::size_t>(y)];
              const float* s_row = slice_cthw + ((std::size_t(ch) * lat_count + fi) * th_l + y) * tw_l;
              float* d_row = dst_frame + (std::size_t(ch) * h_lat + (ys + y)) * w_lat + xs;
              for (int x = 0; x < tw_l; ++x) d_row[x] += s_row[x] * (wy * ww[static_cast<std::size_t>(x)]);
            }
          }
        }
      };

      const int t_in_ti =
          encode_tile_stream(config.height, config.width, tr.y0, tr.x0, th, tw, slice_lat, is_still,
                             (ti == 0 && probe_count > 0) ? probe_buf.data() : nullptr, (ti == 0) ? probe_count : 0,
                             read_batch, on_slice, stream);
      if (ti == 0) {
        t_in_0 = t_in_ti;
        t_lat_0 = tile_lat_total;
      } else {
        TELA_CHECK(t_in_ti == t_in_0 && tile_lat_total == t_lat_0,
                   "seedvr2 vae::encode: source frame count mismatch across spatial tile passes");
      }
    }

    if (t_lat_0 < est_t_lat) out_latents.truncate_ram_frames(t_lat_0);
    for (int f = 0; f < t_lat_0; ++f) {
      float* dst_frame = out_latents.mutable_ram_frame_chw(f);
      for (int ch = 0; ch < k_latent_channels; ++ch) {
        for (int y = 0; y < h_lat; ++y) {
          const float* w_row = weight_acc.data() + std::size_t(y) * w_lat;
          float* d_row = dst_frame + (std::size_t(ch) * h_lat + y) * w_lat;
          for (int x = 0; x < w_lat; ++x) d_row[x] /= std::max(w_row[x], 1e-6f);
        }
      }
    }
    return t_in_0;
  }

  const std::filesystem::path spill_root = config.spill_dir.empty() ? parse::default_spill_dir() : config.spill_dir;
  auto temp_spill = std::make_shared<SpillSession>(spill_root);
  std::vector<LatentStore> tile_stores;
  tile_stores.reserve(tiles.size());
  ScopeGuard cleanup_temp_spill([&] {
    tile_stores.clear();
    temp_spill->unlink_all();
  });

  int t_in_0 = 0;
  int t_lat_0 = 0;
  for (std::size_t ti = 0; ti < tiles.size(); ++ti) {
    throw_if_cancelled(cancel_flag_);
    if (ti > 0) reset_source();
    const TileRange& tr = tiles[ti];
    const int th = tr.y1 - tr.y0;
    const int tw = tr.x1 - tr.x0;
    const int th_l = th / 8;
    const int tw_l = tw / 8;

    LatentStore tile_store(k_latent_channels, th_l, tw_l, 0, spill_root, temp_spill);
    auto on_slice = [&](int, int lat_count, const float* slice_cthw) {
      tile_store.append_slice_cthw(slice_cthw, lat_count);
    };
    const int t_in_ti =
        encode_tile_stream(config.height, config.width, tr.y0, tr.x0, th, tw, slice_lat, is_still,
                           (ti == 0 && probe_count > 0) ? probe_buf.data() : nullptr, (ti == 0) ? probe_count : 0,
                           read_batch, on_slice, stream);
    if (ti == 0) {
      t_in_0 = t_in_ti;
      t_lat_0 = tile_store.frame_count();
    } else {
      TELA_CHECK(t_in_ti == t_in_0 && tile_store.frame_count() == t_lat_0,
                 "seedvr2 vae::encode: source frame count mismatch across spatial tile passes");
    }
    tile_stores.push_back(std::move(tile_store));
  }

  std::vector<float> merged_frame(checked::mul(std::size_t(k_latent_channels), checked::mul(h_lat, w_lat)));
  std::vector<float> tile_frame;
  for (int f = 0; f < t_lat_0; ++f) {
    throw_if_cancelled(cancel_flag_);
    std::fill(merged_frame.begin(), merged_frame.end(), 0.0f);
    for (std::size_t ti = 0; ti < tiles.size(); ++ti) {
      const TileRange& tr = tiles[ti];
      const int th_l = (tr.y1 - tr.y0) / 8;
      const int tw_l = (tr.x1 - tr.x0) / 8;
      const int ys = tr.y0 / 8;
      const int xs = tr.x0 / 8;
      const std::vector<float>& wh = tile_wh[ti];
      const std::vector<float>& ww = tile_ww[ti];
      tile_frame.resize(tile_stores[ti].frame_elems());
      tile_stores[ti].read_frame_chw(f, tile_frame.data());
      for (int ch = 0; ch < k_latent_channels; ++ch) {
        for (int y = 0; y < th_l; ++y) {
          const float wy = wh[static_cast<std::size_t>(y)];
          const float* s_row = tile_frame.data() + (std::size_t(ch) * th_l + y) * tw_l;
          float* d_row = merged_frame.data() + (std::size_t(ch) * h_lat + (ys + y)) * w_lat + xs;
          for (int x = 0; x < tw_l; ++x) d_row[x] += s_row[x] * (wy * ww[static_cast<std::size_t>(x)]);
        }
      }
    }
    for (int ch = 0; ch < k_latent_channels; ++ch) {
      for (int y = 0; y < h_lat; ++y) {
        const float* w_row = weight_acc.data() + std::size_t(y) * w_lat;
        float* d_row = merged_frame.data() + (std::size_t(ch) * h_lat + y) * w_lat;
        for (int x = 0; x < w_lat; ++x) d_row[x] /= std::max(w_row[x], 1e-6f);
      }
    }
    out_latents.append_frame_chw(merged_frame.data());
  }

  return t_in_0;
}

void SeedVr2Vae::decode_tile_slices(int t_lat, int th_lat, int tw_lat, int out_h, int out_w, int slice_latents,
                                    bool emit_device,
                                    FunctionRef<void(int l_start, int l_count, float* dst_cthw)> read_tile_latents,
                                    FunctionRef<void(int f_start, int f_count, const float* slice_ptr)> on_slice,
                                    cudaStream_t stream) {
  const int t_pix_total = std::max(1, (t_lat - 1) * 4 + 1);
  const int th_pix = th_lat * 8;
  const int tw_pix = tw_lat * 8;

  struct SliceSpec {
    int l_start = 0;
    int l_count = 0;
    MemState state = MemState::disabled;
    int f_start = 0;
    int f_count = 0;
  };
  std::vector<SliceSpec> slices;
  const int split_l = std::max(1, slice_latents);
  if (t_lat == 1 || (t_lat - 1) <= split_l) {
    slices.push_back({0, t_lat, MemState::disabled, 0, t_pix_total});
  } else {
    int pos = 1;
    int f_pos = 0;
    while (pos < t_lat) {
      const int take = std::min(split_l, t_lat - pos);
      if (f_pos == 0) {
        const int l_cnt = take + 1;
        const int f_cnt = (l_cnt - 1) * 4 + 1;
        slices.push_back({0, l_cnt, MemState::initializing, 0, f_cnt});
        f_pos += f_cnt;
      } else {
        const int f_cnt = take * 4;
        slices.push_back({pos, take, MemState::active, f_pos, f_cnt});
        f_pos += f_cnt;
      }
      pos += take;
    }
  }

  CausalCache cache;
  cache.reset(k_dec_cache_slots);

  auto run_decode_slice = [&](nn::Ctx& c, const float* lat_slice_host, int l_cnt, int f_out, MemState st,
                              float* pix_slice_dev) {
    auto sc = c.scope();
    const std::size_t full_256 = std::size_t(f_out) * th_pix * tw_pix * 256u;
    const std::size_t lat_512 = std::size_t(l_cnt) * th_lat * tw_lat * 512u;
    const std::size_t act_elems = round_up(std::max(full_256, lat_512), std::size_t(256));
    auto act_a = c.alloc<__nv_bfloat16>(static_cast<int>(act_elems / 256u), 256);
    auto act_b = c.alloc<__nv_bfloat16>(static_cast<int>(act_elems / 256u), 256);
    __nv_bfloat16* cur_ptr = act_a.data;
    __nv_bfloat16* nxt_ptr = act_b.data;

    int cur_f = l_cnt, cur_h = th_lat, cur_w = tw_lat;
    {
      auto sc_in = c.scope();
      auto lat_f32 = c.alloc<float>(k_latent_channels * l_cnt * th_lat, tw_lat);
      auto z_bf16 = c.alloc<__nv_bfloat16>(l_cnt * th_lat * tw_lat, k_latent_channels);
      if (!c.is_measuring()) {
        gpu::StreamSyncGuard sg(c.stream);
        CUDA_CHECK(cudaMemcpyAsync(lat_f32.data, lat_slice_host,
                                   std::size_t(k_latent_channels) * l_cnt * th_lat * tw_lat * sizeof(float),
                                   cudaMemcpyHostToDevice, c.stream));
        vae_ops::unscale_latent_to_ndhwc(lat_f32.data, z_bf16.data, l_cnt, th_lat, tw_lat, 1.0f / k_vae_scale,
                                         c.stream);
      }
      run_causal_conv(c, dec_.conv_in, z_bf16.data, cur_f, cur_h, cur_w, 1, 1, 1, cur_ptr, nullptr, st, cache);
    }

    run_resnet(c, dec_.mid.resnet0, cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, act_elems, cache);
    std::swap(cur_ptr, nxt_ptr);
    vae::run_mid_attn(c,
                      {dec_.mid.attn.group_norm.weight, dec_.mid.attn.group_norm.bias, dec_.mid.attn.to_q.w,
                       dec_.mid.attn.to_q.b_bf16, dec_.mid.attn.to_k.w, dec_.mid.attn.to_k.b_bf16, dec_.mid.attn.to_v.w,
                       dec_.mid.attn.to_v.b_bf16, dec_.mid.attn.to_out.w, dec_.mid.attn.to_out.b_bf16,
                       dec_.mid.attn.group_norm.channels, k_vae_groups, k_vae_norm_eps},
                      cur_ptr, cur_f, cur_h * cur_w);
    run_resnet(c, dec_.mid.resnet1, cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, act_elems, cache);
    std::swap(cur_ptr, nxt_ptr);

    for (int bi = 0; bi < 4; ++bi) {
      const VaeUpBlockW& blk = dec_.up[bi];
      const int c_out = k_dec_ch[bi];
      for (int ri = 0; ri < 3; ++ri) {
        run_resnet(c, blk.resnets[ri], cur_ptr, nxt_ptr, cur_f, cur_h, cur_w, st, act_elems, cache);
        std::swap(cur_ptr, nxt_ptr);
      }
      if (blk.has_upsample) {
        const int tr = blk.temporal_up ? 2 : 1;
        const bool drop_head = blk.temporal_up && (st != MemState::active);
        const int next_f = cur_f * tr - (drop_head ? 1 : 0);
        const int next_h = cur_h * 2;
        const int next_w = cur_w * 2;
        const std::size_t exp_elems = std::size_t(cur_f) * cur_h * cur_w * c_out * 4 * tr;
        if (exp_elems <= act_elems) {
          vae::run_linear_1x1(c, blk.upscale_conv.w, blk.upscale_conv.b_bf16, cur_ptr, cur_f * cur_h * cur_w,
                              blk.upscale_conv.c_out, blk.upscale_conv.c_in, nxt_ptr);
          if (!c.is_measuring()) {
            vae_ops::pixel_shuffle_3d(nxt_ptr, cur_ptr, cur_f, cur_h, cur_w, c_out, tr, drop_head, c.stream);
          }
        } else {
          auto sc_up = c.scope();
          auto expanded = c.alloc<__nv_bfloat16>(cur_f * cur_h * cur_w, c_out * 4 * tr);
          vae::run_linear_1x1(c, blk.upscale_conv.w, blk.upscale_conv.b_bf16, cur_ptr, cur_f * cur_h * cur_w,
                              blk.upscale_conv.c_out, blk.upscale_conv.c_in, expanded.data);
          if (!c.is_measuring()) {
            vae_ops::pixel_shuffle_3d(expanded.data, nxt_ptr, cur_f, cur_h, cur_w, c_out, tr, drop_head, c.stream);
          }
          std::swap(cur_ptr, nxt_ptr);
        }
        run_causal_conv(c, blk.conv, cur_ptr, next_f, next_h, next_w, 1, 1, 1, nxt_ptr, nullptr, st, cache);
        std::swap(cur_ptr, nxt_ptr);
        cur_f = next_f;
        cur_h = next_h;
        cur_w = next_w;
      }
    }

    vae::run_group_norm(c, dec_.norm_out.weight, dec_.norm_out.bias, cur_ptr, cur_ptr, cur_f, cur_h * cur_w,
                        dec_.norm_out.channels, k_vae_groups, k_vae_norm_eps, true);
    run_causal_conv(c, dec_.conv_out, cur_ptr, cur_f, cur_h, cur_w, 1, 1, 1, nxt_ptr, nullptr, st, cache);
    if (!c.is_measuring()) {
      vae_ops::bf16_to_f32_crop(nxt_ptr, pix_slice_dev, f_out, cur_h, cur_w, out_h, out_w, c.stream);
    }
  };

  std::size_t max_scratch = 0;
  for (std::size_t si = 0; si < slices.size(); ++si) {
    const SliceSpec& sl = slices[si];
    nn::Ctx m = nn::Ctx::measure();
    cache.measuring = (si == 0 && sl.state != MemState::disabled);
    if (cache.measuring) cache.begin_slice();
    auto pix_dev = m.alloc<float>(sl.f_count * out_h * out_w, 3);
    run_decode_slice(m, nullptr, sl.l_count, sl.f_count, sl.state, pix_dev.data);
    cache.measuring = false;
    max_scratch = std::max(max_scratch, m.total_bytes());
  }
  ensure_scratch(max_scratch);
  cache.ensure_arena(cache_arena_);

  std::unique_ptr<Pinned> host_stage;
  if (!emit_device) {
    int max_f_count = 0;
    for (const SliceSpec& sl : slices) max_f_count = std::max(max_f_count, sl.f_count);
    const std::size_t max_slice_bytes = std::size_t(max_f_count) * out_h * out_w * 3u * sizeof(float);
    host_stage = gpu::pin_or_unpinned(max_slice_bytes, os::host_pin_headroom_bytes(), "seedvr2_vae_dec_stage");
  }

  std::vector<float> lat_slice;
  for (std::size_t si = 0; si < slices.size(); ++si) {
    const SliceSpec& sl = slices[si];
    throw_if_cancelled(cancel_flag_);
    cache.begin_slice();
    cache.save = (si + 1 < slices.size());
    lat_slice.resize(std::size_t(k_latent_channels) * sl.l_count * th_lat * tw_lat);
    read_tile_latents(sl.l_start, sl.l_count, lat_slice.data());

    nn::Ctx ctx = nn::Ctx::over(scratch_.at(0), scratch_.capacity(), stream);
    auto pix_dev = ctx.alloc<float>(sl.f_count * out_h * out_w, 3);
    run_decode_slice(ctx, lat_slice.data(), sl.l_count, sl.f_count, sl.state, pix_dev.data);

    if (emit_device) {
      on_slice(sl.f_start, sl.f_count, pix_dev.data);
    } else {
      const std::size_t slice_elems = std::size_t(sl.f_count) * out_h * out_w * 3u;
      auto* slice_host = reinterpret_cast<float*>(host_stage->data());
      {
        gpu::StreamSyncGuard sg(stream);
        CUDA_CHECK(cudaMemcpyAsync(slice_host, pix_dev.data, slice_elems * sizeof(float), cudaMemcpyDeviceToHost,
                                   stream));
      }
      on_slice(sl.f_start, sl.f_count, slice_host);
    }
  }
}

void SeedVr2Vae::decode(const DecodeStreamConfig& config,
                        FunctionRef<void(int lat_start, int lat_count, float* dst_cthw)> read_latents,
                        FunctionRef<void(int frame_idx, const DecodedFrameView&)> on_frame, cudaStream_t stream,
                        bool* used_tiling) {
  TELA_CHECK(has_dec_, "seedvr2 vae: decoder weights not loaded");
  TELA_CHECK(config.t_lat > 0 && config.h_lat > 0 && config.w_lat > 0 && config.t_out > 0 && config.target_h > 0 &&
                 config.target_w > 0 && read_latents && on_frame,
             "seedvr2 vae::decode: invalid inputs");
  gpu::DeviceGuard dg(device_);

  const int h_pad = config.h_lat * 8;
  const int w_pad = config.w_lat * 8;
  const int t_pix_pad = std::max(1, (config.t_lat - 1) * 4 + 1);
  TELA_CHECK(config.t_out <= t_pix_pad && config.target_h <= h_pad && config.target_w <= w_pad,
             "seedvr2 vae::decode: crop exceeds decoded size");

  const std::size_t usable =
      vram::usable_bytes(device_, scratch_.capacity() + cache_arena_.capacity(), config.vram_budget_bytes);
  const std::size_t tile_budget = (usable * 88) / 100;
  const int slice_lat = 1;
  const int f_peak = (config.t_lat == 1) ? 1 : std::min(t_pix_pad, slice_lat * 4 + 1);
  auto exact_dec_bytes = [&](int th_l, int tw_l) noexcept -> std::size_t {
    const std::size_t hw = std::size_t(th_l * 8) * std::size_t(tw_l * 8);
    const std::size_t cache_b = (config.t_lat > slice_lat) ? (hw * 2161u * 4u) : 0u;
    const std::size_t scratch_b = std::size_t(f_peak) * hw * 512u * 2u + (std::size_t(256) << 20);
    return scratch_b + cache_b;
  };

  std::vector<TileRange> tiles;
  int ov_l = std::max(0, config.tile_overlap_px / 8);
  if (config.tile_px > 0) {
    const int ti_l = std::max(8, config.tile_px / 8);
    ov_l = std::min(ov_l, ti_l - 2);
    if (config.h_lat > ti_l || config.w_lat > ti_l) tiles = build_tile_ranges(config.h_lat, config.w_lat, ti_l, ti_l, ov_l, ov_l);
    else tiles = {{0, config.h_lat, 0, config.w_lat}};
  } else {
    tiles = pick_auto_tile_grid(config.h_lat, config.w_lat, ov_l, 2, tile_budget, exact_dec_bytes);
  }
  const bool do_tile = (tiles.size() > 1);
  if (used_tiling) *used_tiling = do_tile;

  if (!do_tile) {
    const std::size_t frame_elems = std::size_t(config.target_h) * config.target_w * 3u;
    auto emit_device_slice = [&](int f_start, int f_count, const float* pix_dev) {
      for (int fi = 0; fi < f_count; ++fi) {
        const int g = f_start + fi;
        if (g >= config.t_out) break;
        on_frame(g, DecodedFrameView{pix_dev + std::size_t(fi) * frame_elems, config.target_w, config.target_h,
                                     config.target_w, true});
      }
    };
    decode_tile_slices(config.t_lat, config.h_lat, config.w_lat, config.target_h, config.target_w, slice_lat, true,
                       read_latents, emit_device_slice, stream);
    return;
  }

  perf::state().note_once(g_vae_dec_tiled_epoch, "seedvr2_vae_tiled",
                          "SeedVR2 VAE decoder running with spatial tiling");

  const StreamBudgetPlan budget = plan_stream_budget(StreamBudgetInput{
      .t_lat = config.t_lat,
      .t_out = config.t_out,
      .h_pad = h_pad,
      .w_pad = w_pad,
      .target_h = config.target_h,
      .target_w = config.target_w,
      .out_h = config.target_h,
      .out_w = config.target_w,
      .channels = k_latent_channels,
      .headroom_bytes = config.host_headroom_bytes,
      .is_tiled_decode = true,
      .is_streamed_sink = config.is_streamed_sink,
  });
  const std::vector<DecodeWindow> windows = plan_decode_windows(config.t_lat, config.t_out, budget.decode_win_lat);
  if (windows.size() > 1) {
    perf::state().note_once(g_vae_dec_windowed_epoch, "seedvr2_vae_decode_windowed",
                            "SeedVR2 tiled VAE decoder running with temporal decode windows");
  }

  int max_win_pix = 0;
  int max_tail_pix = 0;
  for (const DecodeWindow& w : windows) {
    max_win_pix = std::max(max_win_pix, std::max(1, (w.lat_count - 1) * 4 + 1));
    max_tail_pix = std::max(max_tail_pix, std::max(w.fade_pix, w.tail_pix_count));
  }
  const std::size_t frame_pad_elems = checked::mul(checked::mul(h_pad, w_pad), std::size_t(3));
  const std::size_t win_buf_bytes = checked::mul(checked::mul(max_win_pix, frame_pad_elems), sizeof(float));
  const std::size_t tail_buf_bytes = checked::mul(checked::mul(max_tail_pix, frame_pad_elems), sizeof(float));
  const std::size_t weight_acc_bytes = checked::mul(checked::mul(h_pad, w_pad), sizeof(float));
  gpu::require_host_memory(vram::sat_add(vram::sat_add(win_buf_bytes, tail_buf_bytes), weight_acc_bytes),
                           "seedvr2 tiled decode window");

  std::vector<float> weight_acc(std::size_t(h_pad) * w_pad, 0.0f);
  std::vector<std::vector<float>> tile_wh(tiles.size());
  std::vector<std::vector<float>> tile_ww(tiles.size());
  const int blend_ov = ov_l * 8;
  for (std::size_t ti = 0; ti < tiles.size(); ++ti) {
    const TileRange& tr = tiles[ti];
    accumulate_tile_weights((tr.y1 - tr.y0) * 8, (tr.x1 - tr.x0) * 8, tr.y0 * 8, tr.x0 * 8, tr.y0 > 0,
                            tr.y1 < config.h_lat, tr.x0 > 0, tr.x1 < config.w_lat, w_pad, blend_ov, tile_wh[ti],
                            tile_ww[ti], weight_acc);
  }

  std::vector<float> win_pad(std::size_t(max_win_pix) * frame_pad_elems);
  std::vector<float> tail_f32(std::size_t(max_tail_pix) * frame_pad_elems);
  std::vector<float> win_lat_buf;

  for (const DecodeWindow& win : windows) {
    throw_if_cancelled(cancel_flag_);
    const int win_pix = std::max(1, (win.lat_count - 1) * 4 + 1);
    win_lat_buf.resize(checked::mul(
        checked::mul(std::size_t(k_latent_channels), std::size_t(win.lat_count)),
        checked::mul(config.h_lat, config.w_lat)));
    read_latents(win.lat_start, win.lat_count, win_lat_buf.data());

    parallel_for_int(win_pix, [&](int f0, int f1) {
      std::fill(win_pad.data() + std::size_t(f0) * frame_pad_elems, win_pad.data() + std::size_t(f1) * frame_pad_elems,
                0.0f);
    });

    for (std::size_t ti = 0; ti < tiles.size(); ++ti) {
      throw_if_cancelled(cancel_flag_);
      const TileRange& tr = tiles[ti];
      const int th_l = tr.y1 - tr.y0;
      const int tw_l = tr.x1 - tr.x0;
      const int th = th_l * 8;
      const int tw = tw_l * 8;
      const int ys = tr.y0 * 8;
      const int xs = tr.x0 * 8;
      const float* wh = tile_wh[ti].data();
      const float* ww = tile_ww[ti].data();

      auto read_tile_lat = [&](int l_start, int l_count, float* dst_cthw) {
        for (int ch = 0; ch < k_latent_channels; ++ch) {
          for (int fi = 0; fi < l_count; ++fi) {
            for (int y = 0; y < th_l; ++y) {
              const float* s = win_lat_buf.data() +
                               ((std::size_t(ch) * win.lat_count + (l_start + fi)) * config.h_lat + (tr.y0 + y)) *
                                   config.w_lat +
                               tr.x0;
              float* d = dst_cthw + ((std::size_t(ch) * l_count + fi) * th_l + y) * tw_l;
              std::memcpy(d, s, std::size_t(tw_l) * sizeof(float));
            }
          }
        }
      };

      auto blend_slice = [&](int f_start, int f_count, const float* slice_host) {
        parallel_for_int(f_count, [&](int f0, int f1) {
          for (int fi = f0; fi < f1; ++fi) {
            const int f = f_start + fi;
            for (int y = 0; y < th; ++y) {
              const float wy = wh[y];
              const float* s_row = slice_host + (std::size_t(fi) * th + y) * tw * 3u;
              float* d_row = win_pad.data() + ((std::size_t(f) * h_pad + (ys + y)) * w_pad + xs) * 3u;
              for (int x = 0; x < tw; ++x) {
                const float w_val = wy * ww[x];
                d_row[x * 3 + 0] += s_row[x * 3 + 0] * w_val;
                d_row[x * 3 + 1] += s_row[x * 3 + 1] * w_val;
                d_row[x * 3 + 2] += s_row[x * 3 + 2] * w_val;
              }
            }
          }
        });
      };

      decode_tile_slices(win.lat_count, th_l, tw_l, th, tw, slice_lat, false, read_tile_lat, blend_slice, stream);
    }

    parallel_for_int(win_pix, [&](int f0, int f1) {
      for (int f = f0; f < f1; ++f) {
        for (int y = 0; y < h_pad; ++y) {
          const float* w_row = weight_acc.data() + std::size_t(y) * w_pad;
          float* d_row = win_pad.data() + (std::size_t(f) * h_pad + y) * w_pad * 3u;
          for (int x = 0; x < w_pad; ++x) {
            const float inv = 1.0f / std::max(w_row[x], 1e-6f);
            d_row[x * 3 + 0] *= inv;
            d_row[x * 3 + 1] *= inv;
            d_row[x * 3 + 2] *= inv;
          }
        }
      }
    });

    if (win.fade_pix > 0) {
      const std::vector<float> weights = decode_crossfade_weights(win.fade_pix);
      parallel_for_int(win.fade_pix, [&](int k0, int k1) {
        for (int k = k0; k < k1; ++k) {
          const float wp = weights[static_cast<std::size_t>(k)];
          const float wn = 1.0f - wp;
          const float* prev_f = tail_f32.data() + std::size_t(k) * frame_pad_elems;
          float* cur_f = win_pad.data() + std::size_t(win.drop_head_pix + k) * frame_pad_elems;
          for (std::size_t p = 0; p < frame_pad_elems; ++p) cur_f[p] = prev_f[p] * wp + cur_f[p] * wn;
        }
      });
    }

    for (int j = 0; j < win.emit_pix_count; ++j) {
      const int local_f = win.drop_head_pix + j;
      const int global_f = win.emit_pix_start + j;
      const float* frame_ptr = win_pad.data() + std::size_t(local_f) * frame_pad_elems;
      on_frame(global_f, DecodedFrameView{frame_ptr, config.target_w, config.target_h, w_pad, false});
    }

    if (win.tail_pix_count > 0) {
      const int tail_local_start = win.drop_head_pix + win.emit_pix_count;
      std::memcpy(tail_f32.data(), win_pad.data() + std::size_t(tail_local_start) * frame_pad_elems,
                  std::size_t(win.tail_pix_count) * frame_pad_elems * sizeof(float));
    }
  }
}

}
