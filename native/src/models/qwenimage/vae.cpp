#include "models/qwenimage/vae.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/qwenimage/kernels/qi_ops.h"
#include "models/wan_vae/wan_vae.h"
#include "nn/ctx.h"

#include <array>
#include <format>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace tela::models::qwenimage {
namespace {

using tela::dtype_name;
using tela::format_shape;
using tela::Arena;
using tela::Bump;
using tela::Dtype;
using tela::expect_tensor;
using tela::read_into;
using tela::Safetensors;
using tela::TensorView;
using tela::wan_vae::detail::run_attn_block;
using tela::wan_vae::detail::run_conv1x1;
using tela::wan_vae::detail::run_conv2d;
using tela::wan_vae::ops::rms_norm_3d;
using tela::wan_vae::ops::dup_up_3d;
using WanConv = tela::wan_vae::detail::ConvWeights;
using WanNorm = tela::wan_vae::detail::NormWeights;
using WanResBlock = tela::wan_vae::detail::ResBlockWeights;
using WanAttn = tela::wan_vae::detail::AttnWeights;

// Keys under this prefix belong to the encoder half of the same checkpoint file and are excluded
// from the decode-only universe by design (vae.h contract note). Nothing else is excused.
constexpr std::string_view k_excluded_prefix = "encoder.";

bool shape_eq(const TensorView& v, const std::vector<std::int64_t>& want) {
  if (v.shape.size() != want.size()) return false;
  for (std::size_t i = 0; i < want.size(); ++i)
    if (v.shape[i] != want[i]) return false;
  return true;
}

// ---- Expected universe -------------------------------------------------------------------

struct ExpectedKey {
  std::string key;
  std::vector<std::int64_t> shape;  // torch layout; dtype BF16 everywhere on this face
};

// Resblock inner stems measured off the shipped header (identical at every occurrence):
//   residual.0.gamma [in_c,1,1,1] / residual.2.{weight,bias} [out,in,1,3,3] /
//   residual.3.gamma [out,1,1,1] / residual.6.{weight,bias} [out,out,1,3,3] /
//   shortcut.{weight,bias} only where the stage width transitions (sub-index .0).
void add_resblock(std::vector<ExpectedKey>& out, const std::string& prefix, int in_c, int out_c) {
  const auto add = [&out, &prefix](const std::string& stem, std::initializer_list<std::int64_t> sh) {
    out.push_back(ExpectedKey{prefix + stem, sh});
  };
  add(".residual.0.gamma", {in_c, 1, 1, 1});
  add(".residual.2.weight", {out_c, in_c, 1, 3, 3});
  add(".residual.2.bias", {out_c});
  add(".residual.3.gamma", {out_c, 1, 1, 1});
  add(".residual.6.weight", {out_c, out_c, 1, 3, 3});
  add(".residual.6.bias", {out_c});
}

std::vector<ExpectedKey> build_universe(const QiVaeConfig& cfg) {
  std::vector<ExpectedKey> out;
  const auto add = [&out](std::string k, std::vector<std::int64_t> s) {
    out.push_back(ExpectedKey{std::move(k), std::move(s)});
  };
  const int z = cfg.z_dim;
  const int mid_c = cfg.mid_channels();

  // Root pair: conv1 belongs to the encoder-side post path (packed, accounted, decode-inert);
  // conv2 is the decoder input projection applied right after latent denormalization.
  add("conv1.weight", {128, 128, 1, 1, 1});
  add("conv1.bias", {128});
  add("conv2.weight", {z, z, 1, 1, 1});
  add("conv2.bias", {z});

  add("decoder.conv1.weight", {mid_c, z, 1, 3, 3});
  add("decoder.conv1.bias", {mid_c});

  add_resblock(out, "decoder.middle.0", mid_c, mid_c);
  add("decoder.middle.1.norm.gamma", {mid_c, 1, 1});
  add("decoder.middle.1.to_qkv.weight", {3 * mid_c, mid_c, 1, 1});
  add("decoder.middle.1.to_qkv.bias", {3 * mid_c});
  add("decoder.middle.1.proj.weight", {mid_c, mid_c, 1, 1});
  add("decoder.middle.1.proj.bias", {mid_c});
  add_resblock(out, "decoder.middle.2", mid_c, mid_c);

  for (int s = 0; s < cfg.levels; ++s) {
    const std::string sp = "decoder.upsamples." + std::to_string(s) + ".upsamples.";
    const int c_s = cfg.level_channels(s);
    const int prev_c = (s == 0) ? mid_c : cfg.level_channels(s - 1);
    add_resblock(out, sp + "0", prev_c, c_s);
    if (prev_c != c_s) {
      add(sp + "0.shortcut.weight", {c_s, prev_c, 1, 1, 1});
      add(sp + "0.shortcut.bias", {c_s});
    }
    add_resblock(out, sp + "1", c_s, c_s);
    add_resblock(out, sp + "2", c_s, c_s);
    if (cfg.has_resample[static_cast<std::size_t>(s)]) {
      add(sp + "3.resample.1.weight", {c_s, c_s, 3, 3});
      add(sp + "3.resample.1.bias", {c_s});
    }
    if (cfg.has_time_conv[static_cast<std::size_t>(s)]) {
      add(sp + "3.time_conv.weight", {2 * c_s, c_s, 1, 1, 1});
      add(sp + "3.time_conv.bias", {2 * c_s});
    }
  }

  const int head_c = cfg.level_channels(cfg.levels - 1);
  add("decoder.head.0.gamma", {head_c, 1, 1, 1});
  add("decoder.head.2.weight", {cfg.out_channels, head_c, 1, 3, 3});
  add("decoder.head.2.bias", {cfg.out_channels});
  return out;
}

// ---- Strict inventory (set equality with the documented exclusion) ------------------------

void validate_universe(const Safetensors& st, const std::vector<ExpectedKey>& expected) {
  std::vector<std::string> missing, bad;
  std::unordered_map<std::string, std::size_t> index;
  for (std::size_t i = 0; i < expected.size(); ++i) index[expected[i].key] = i;
  for (const ExpectedKey& e : expected) {
    if (!st.has(e.key)) {
      missing.push_back(e.key);
      continue;
    }
    const TensorView& v = st.at(e.key);
    if (v.dtype != Dtype::bf16) {
      bad.push_back(e.key + ": dtype " + dtype_name(v.dtype) + " != bf16");
      continue;
    }
    if (!shape_eq(v, e.shape))
      bad.push_back(e.key + ": shape mismatch got " + format_shape(v.shape) + ", want " + format_shape(e.shape));
  }
  std::vector<std::string> unexpected;
  for (const std::string& n : st.names()) {
    if (n.rfind(k_excluded_prefix, 0) == 0) continue;  // encoder half excluded by design
    if (index.find(n) == index.end()) unexpected.push_back(n);
  }
  if (!missing.empty() || !bad.empty() || !unexpected.empty()) {
    std::ostringstream os;
    os << "qwenimage VAE universe check failed (" << st.path().string() << "):";
    for (const std::string& m : missing) os << "\n  missing: " << m;
    for (const std::string& b : bad) os << "\n  bad: " << b;
    for (const std::string& u : unexpected) os << "\n  unexpected: " << u;
    throw std::runtime_error(os.str());
  }
}

// ---- Packer -------------------------------------------------------------------------------

// Two-pass walker in the wan_vae pack_and_upload_weights mould: pass one measures device sizes via
// Bump::measure(), pass two fills a host staging buffer through file reads -- BF16 conv weights
// transposed to runner order [co][kh][kw][ci], biases/gammas upcast to F32. No wan_vae code edited.
struct QiPacker {
  const Safetensors* st = nullptr;
  Bump bump{};
  std::byte* host_base = nullptr;  // null => measure pass (sizes only, no file I/O)
  std::vector<float> ftmp{};
  std::vector<__nv_bfloat16> wtmp{};

  template <class T>
  T* host_ptr(const T* dev_ptr) const noexcept {
    if (!host_base || !dev_ptr) return nullptr;
    const auto off = static_cast<std::size_t>(reinterpret_cast<const std::byte*>(dev_ptr) - bump.base);
    return reinterpret_cast<T*>(host_base + off);
  }

  void norm(const std::string& name, int c, bool rank4, WanNorm& out) {
    out.c = c;
    float* dev = bump.alloc<float>(std::size_t(c));
    out.gamma = dev;
    if (!host_base) return;
    expect_tensor(*st, name, Dtype::bf16,
                  rank4 ? std::vector<std::int64_t>{c, 1, 1, 1} : std::vector<std::int64_t>{c, 1, 1});
    ftmp.resize(std::size_t(c));
    read_into(*st, name, ftmp.data(), std::size_t(c));
    float* dst = host_ptr(dev);
    for (int i = 0; i < c; ++i) dst[i] = ftmp[static_cast<std::size_t>(i)];
  }

  // kt is fixed 1 across this family. Torch layout [co][ci][kh][kw] is packed into runner order
  // [co][kh][kw][ci]; unit kernels copy straight through.
  void conv(const std::string& prefix, int c_out, int c_in, int kh, int kw, bool rank5, WanConv& out) {
    out.c_out = c_out;
    out.c_in = c_in;
    out.kt = 1;
    out.kh = kh;
    out.kw = kw;
    const std::size_t w_elems = std::size_t(c_out) * c_in * kh * kw;
    __nv_bfloat16* dev_w = bump.alloc<__nv_bfloat16>(w_elems);
    float* dev_b = bump.alloc<float>(std::size_t(c_out));
    out.w = dev_w;
    out.b = dev_b;
    if (!host_base) return;
    const std::string w_name = prefix + ".weight";
    const std::string b_name = prefix + ".bias";
    expect_tensor(*st, w_name, Dtype::bf16,
                  rank5 ? std::vector<std::int64_t>{c_out, c_in, 1, kh, kw}
                        : std::vector<std::int64_t>{c_out, c_in, kh, kw});
    expect_tensor(*st, b_name, Dtype::bf16, std::vector<std::int64_t>{c_out});
    wtmp.resize(w_elems);
    read_into(*st, w_name, wtmp.data(), w_elems);
    __nv_bfloat16* dst = host_ptr(dev_w);
    if (kh == 1 && kw == 1) {
      for (std::size_t i = 0; i < w_elems; ++i) dst[i] = wtmp[i];
    } else {
      for (int co = 0; co < c_out; ++co) {
        for (int ci = 0; ci < c_in; ++ci) {
          for (int dh = 0; dh < kh; ++dh) {
            for (int dw = 0; dw < kw; ++dw) {
              const std::size_t src_i = (std::size_t(co) * c_in + ci) * kh * kw + dh * kw + dw;
              const std::size_t dst_i = ((std::size_t(co) * kh + dh) * kw + dw) * c_in + ci;
              dst[dst_i] = wtmp[src_i];
            }
          }
        }
      }
    }
    ftmp.resize(std::size_t(c_out));
    read_into(*st, b_name, ftmp.data(), std::size_t(c_out));
    float* db = host_ptr(dev_b);
    for (int i = 0; i < c_out; ++i) db[i] = ftmp[static_cast<std::size_t>(i)];
  }
};

struct QiStagePack {
  std::array<WanResBlock, 3> blocks{};
  WanConv resample{};   // spatial 3x3 where present
  WanConv time_conv{};  // packed for inventory completeness; the image path never consumes it
  bool has_resample = false;
  bool has_time = false;
};

struct QiVaePack {
  WanConv root_conv1{};  // encoder-side post tensor: loaded + accounted, decode-inert
  WanConv root_conv2{};
  WanConv conv_in{};
  WanConv conv_head{};
  WanResBlock mid0{};
  WanResBlock mid2{};
  WanAttn mid_attn{};
  std::array<QiStagePack, k_vae_levels> stages{};
  WanNorm head_norm{};
  float* mean_dev = nullptr;
  float* std_dev = nullptr;
};

void walk(QiPacker& p, const QiVaeConfig& cfg, QiVaePack& w) {
  const int z = cfg.z_dim;
  const int mid_c = cfg.mid_channels();
  p.conv("conv1", 128, 128, 1, 1, true, w.root_conv1);
  p.conv("conv2", z, z, 1, 1, true, w.root_conv2);
  p.conv("decoder.conv1", mid_c, z, 3, 3, true, w.conv_in);

  auto pack_rb = [&p](const std::string& prefix, int in_c, int out_c, WanResBlock& rb) {
    p.norm(prefix + ".residual.0.gamma", in_c, true, rb.norm1);
    p.conv(prefix + ".residual.2", out_c, in_c, 3, 3, true, rb.conv1);
    p.norm(prefix + ".residual.3.gamma", out_c, true, rb.norm2);
    p.conv(prefix + ".residual.6", out_c, out_c, 3, 3, true, rb.conv2);
  };

  pack_rb("decoder.middle.0", mid_c, mid_c, w.mid0);
  p.norm("decoder.middle.1.norm.gamma", mid_c, false, w.mid_attn.norm);
  p.conv("decoder.middle.1.to_qkv", 3 * mid_c, mid_c, 1, 1, false, w.mid_attn.to_qkv);
  p.conv("decoder.middle.1.proj", mid_c, mid_c, 1, 1, false, w.mid_attn.proj);
  pack_rb("decoder.middle.2", mid_c, mid_c, w.mid2);

  for (int s = 0; s < cfg.levels; ++s) {
    const std::string sp = "decoder.upsamples." + std::to_string(s) + ".upsamples.";
    const int c_s = cfg.level_channels(s);
    const int prev_c = (s == 0) ? mid_c : cfg.level_channels(s - 1);
    QiStagePack& stg = w.stages[static_cast<std::size_t>(s)];
    pack_rb(sp + "0", prev_c, c_s, stg.blocks[0]);
    if (prev_c != c_s) p.conv(sp + "0.shortcut", c_s, prev_c, 1, 1, true, stg.blocks[0].shortcut);
    pack_rb(sp + "1", c_s, c_s, stg.blocks[1]);
    pack_rb(sp + "2", c_s, c_s, stg.blocks[2]);
    stg.has_resample = cfg.has_resample[static_cast<std::size_t>(s)];
    stg.has_time = cfg.has_time_conv[static_cast<std::size_t>(s)];
    if (stg.has_resample) p.conv(sp + "3.resample.1", c_s, c_s, 3, 3, false, stg.resample);
    if (stg.has_time) p.conv(sp + "3.time_conv", 2 * c_s, c_s, 1, 1, true, stg.time_conv);
  }

  const int head_c = cfg.level_channels(cfg.levels - 1);
  p.norm("decoder.head.0.gamma", head_c, true, w.head_norm);
  p.conv("decoder.head.2", cfg.out_channels, head_c, 3, 3, true, w.conv_head);

  // Latent stats exist only in config.json; upload the pinned constants once into the arena.
  w.mean_dev = p.bump.alloc<float>(std::size_t(z));
  w.std_dev = p.bump.alloc<float>(std::size_t(z));
  if (p.host_base) {
    float* hm = p.host_ptr(w.mean_dev);
    float* hs = p.host_ptr(w.std_dev);
    for (int i = 0; i < z; ++i) {
      hm[i] = k_vae_latent_mean[static_cast<std::size_t>(i)];
      hs[i] = k_vae_latent_std[static_cast<std::size_t>(i)];
    }
  }
}

// ---- Decode chain (image degeneration: frames == 1 throughout, kt == 1 everywhere) ---------

// Fresh destination allocation per logical tensor: aliasing is structurally impossible and the
// measure-mode dry run reports exact cumulative scratch (an upper bound on live peak; documented).
void qi_res_block(nn::Ctx& c, const WanResBlock& b, const __nv_bfloat16* x, int h, int w_dim, __nv_bfloat16* out,
                  cudaStream_t stream) {
  auto sc = c.scope();
  const int rows = h * w_dim;
  const int in_c = b.norm1.c;
  const int out_c = b.norm2.c;
  auto norm_in = c.alloc<__nv_bfloat16>(rows, in_c);
  if (!c.is_measuring()) rms_norm_3d(x, b.norm1.gamma, norm_in.data, rows, in_c, true, stream);
  auto midv = c.alloc<__nv_bfloat16>(rows, out_c);
  run_conv2d(c, b.conv1, norm_in.data, 1, h, w_dim, 1, 1, 1, midv.data, stream);
  auto norm_mid = c.alloc<__nv_bfloat16>(rows, out_c);
  if (!c.is_measuring()) rms_norm_3d(midv.data, b.norm2.gamma, norm_mid.data, rows, out_c, true, stream);
  if (in_c == out_c) {
    auto conv_out = c.alloc<__nv_bfloat16>(rows, out_c);
    run_conv2d(c, b.conv2, norm_mid.data, 1, h, w_dim, 1, 1, 1, conv_out.data, stream);
    if (!c.is_measuring()) qi_ops::add_bf16(out, conv_out.data, x, std::size_t(rows) * out_c, stream);
  } else {
    run_conv2d(c, b.conv2, norm_mid.data, 1, h, w_dim, 1, 1, 1, out, stream);
    run_conv1x1(c, b.shortcut, x, rows, out, out, stream);  // out += shortcut(x), fused
  }
}

void decode_impl(const QiVaeConfig& cfg, const QiVaePack& w, nn::Ctx& c, const float* latent_chw, int lat_h, int lat_w,
                 float* rgb_chw, cudaStream_t stream) {
  TELA_CHECK(lat_h > 0 && lat_w > 0, "qwenimage VAE decoder: invalid latent dims");
  if (!c.is_measuring()) TELA_CHECK(latent_chw != nullptr && rgb_chw != nullptr, "qwenimage VAE decoder: null I/O");
  const int z = cfg.z_dim;
  const int mid_c = cfg.mid_channels();
  int h = lat_h, wd = lat_w;

  auto z_tile = c.alloc<__nv_bfloat16>(h * wd, z);
  if (!c.is_measuring()) qi_ops::denorm_hwc(latent_chw, w.mean_dev, w.std_dev, z_tile.data, h, wd, z, stream);
  auto x_c2 = c.alloc<__nv_bfloat16>(h * wd, z);
  run_conv1x1(c, w.root_conv2, z_tile.data, h * wd, x_c2.data, nullptr, stream);

  auto cur_buf = c.alloc<__nv_bfloat16>(h * wd, mid_c);
  run_conv2d(c, w.conv_in, x_c2.data, 1, h, wd, 1, 1, 1, cur_buf.data, stream);
  const __nv_bfloat16* cur = cur_buf.data;

  auto mid_rb = c.alloc<__nv_bfloat16>(h * wd, mid_c);
  qi_res_block(c, w.mid0, cur, h, wd, mid_rb.data, stream);
  auto attn_out = c.alloc<__nv_bfloat16>(h * wd, mid_c);
  run_attn_block(c, w.mid_attn, mid_rb.data, 1, h, wd, attn_out.data, stream);
  auto mid_rb2 = c.alloc<__nv_bfloat16>(h * wd, mid_c);
  qi_res_block(c, w.mid2, attn_out.data, h, wd, mid_rb2.data, stream);
  cur = mid_rb2.data;

  for (int s = 0; s < cfg.levels; ++s) {
    const QiStagePack& stg = w.stages[static_cast<std::size_t>(s)];
    const int c_s = cfg.level_channels(s);
    // Source-confirmed against diffusers autoencoder_kl_qwenimage21.py ResidualUpBlock.forward:
    // the skip source is the STAGE INPUT (x_copy, cloned before any resblock), never the
    // post-resnet output. Capture it here.
    const __nv_bfloat16* const stage_in = cur;
    for (int r = 0; r < 3; ++r) {
      auto dst = c.alloc<__nv_bfloat16>(h * wd, c_s);
      qi_res_block(c, stg.blocks[static_cast<std::size_t>(r)], cur, h, wd, dst.data, stream);
      cur = dst.data;
    }
    if (s + 1 < cfg.levels) {
      auto up = c.alloc<__nv_bfloat16>(h * 2 * wd * 2, c_s);
      run_conv2d(c, stg.resample, cur, 1, h, wd, 1, 1, 1, up.data, stream, true /*nearest_up_2x*/);
      // Reference DupUp3D(stage_input, first_chunk=True): factor_t mirrors the temperal flag of the
      // stage (observed fact: time_conv present exactly at stages 0..2 -> temperal upsample there),
      // factor_s = 2 spatially always; in_c is the stage INPUT width (prev level / mid) which may
      // differ from out_c at the width transitions (stages 2..3), and the shared op reproduces the
      // reference index math flat=((co*ft+dt)*fs+dh)*fs+dw; ci=flat/repeats verbatim. Single frame
      // keeps t_out = ft - (ft-1) = 1 after the first-chunk slice, matching the up-buffer extent.
      const int in_w = (s == 0) ? mid_c : cfg.level_channels(s - 1);
      const int factor_t = cfg.has_time_conv[static_cast<std::size_t>(s)] ? 2 : 1;
      if (!c.is_measuring())
        dup_up_3d(stage_in, up.data, 1, h, wd, in_w, c_s, factor_t, 2, true, true, stream);
      cur = up.data;
      h *= 2;
      wd *= 2;
    }
  }

  const int head_c = cfg.level_channels(cfg.levels - 1);
  auto head_normed = c.alloc<__nv_bfloat16>(h * wd, head_c);
  if (!c.is_measuring()) rms_norm_3d(cur, w.head_norm.gamma, head_normed.data, h * wd, head_c, true, stream);
  auto head_bf16 = c.alloc<__nv_bfloat16>(h * wd, cfg.out_channels);
  run_conv2d(c, w.conv_head, head_normed.data, 1, h, wd, 1, 1, 1, head_bf16.data, stream);
  if (!c.is_measuring()) qi_ops::head_chw(rgb_chw, head_bf16.data, h, wd, cfg.out_channels, stream);
}

}  // namespace

// ---- Public face -----------------------------------------------------------------------------

std::size_t vae_expected_key_count(const QiVaeConfig& cfg) noexcept { return build_universe(cfg).size(); }

struct VaeDecoder::Impl {
  QiVaeConfig cfg{};
  int device = -1;
  Arena weights_arena;
  QiVaePack pack{};
  std::size_t tensor_count = 0;
  bool loaded = false;

  ~Impl() noexcept {
    gpu::NothrowDeviceGuard dg(device);
    weights_arena.release();
  }
};

VaeDecoder::VaeDecoder(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
VaeDecoder::~VaeDecoder() noexcept = default;

std::unique_ptr<VaeDecoder> VaeDecoder::load(const std::filesystem::path& safetensors_file, cudaStream_t stream) {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  gpu::DeviceGuard dg(dev);
  const Safetensors st(safetensors_file);
  auto impl = std::make_unique<Impl>();
  impl->cfg = QiVaeConfig{};
  if (!impl->cfg.valid()) throw std::runtime_error("qwenimage VAE: config constants failed self-validation");

  validate_universe(st, build_universe(impl->cfg));

  QiPacker meas{.st = &st, .bump = Bump::measure()};
  QiVaePack sizes{};
  walk(meas, impl->cfg, sizes);
  const std::size_t total_bytes = meas.bump.bytes();
  impl->weights_arena.resize(total_bytes);
  std::vector<std::byte> staging(total_bytes, std::byte{0});
  QiPacker pack{.st = &st,
                .bump = Bump::over(static_cast<void*>(impl->weights_arena.at(0)), total_bytes),
                .host_base = staging.data()};
  walk(pack, impl->cfg, impl->pack);
  CUDA_CHECK(cudaMemcpyAsync(impl->weights_arena.at(0), staging.data(), total_bytes, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  st.advise_dontneed();
  tela::os::trim_working_set();

  impl->tensor_count = vae_expected_key_count(impl->cfg);
  impl->device = dev;
  impl->loaded = true;
  return std::unique_ptr<VaeDecoder>(new VaeDecoder(std::move(impl)));
}

bool VaeDecoder::is_loaded() const noexcept { return impl_ && impl_->loaded; }

const QiVaeConfig& VaeDecoder::config() const noexcept { return impl_->cfg; }

std::size_t VaeDecoder::weight_bytes() const noexcept { return impl_ ? impl_->weights_arena.capacity() : 0; }

std::size_t VaeDecoder::loaded_tensor_count() const noexcept { return impl_ ? impl_->tensor_count : 0; }

std::size_t VaeDecoder::scratch_bytes(int lat_h, int lat_w) const {
  TELA_CHECK(is_loaded(), "qwenimage VAE decoder: not loaded");
  nn::Ctx m = nn::Ctx::measure();
  decode_impl(impl_->cfg, impl_->pack, m, nullptr, lat_h, lat_w, nullptr, nullptr);
  return m.total_bytes();
}

void VaeDecoder::decode_z64(nn::Ctx& ctx, const float* latent_chw, int lat_h, int lat_w, float* rgb_chw,
                            cudaStream_t stream) const {
  TELA_CHECK(is_loaded(), "qwenimage VAE decoder: not loaded");
  gpu::DeviceGuard dg(impl_->device);
  const cudaStream_t s = stream ? stream : ctx.stream;
  decode_impl(impl_->cfg, impl_->pack, ctx, latent_chw, lat_h, lat_w, rgb_chw, s);
}

}  // namespace tela::models::qwenimage