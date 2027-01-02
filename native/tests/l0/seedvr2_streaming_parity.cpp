#include "common/bf16_support.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "core/spill_file.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "models/seedvr2/config.h"
#include "models/seedvr2/latents.h"
#include "models/seedvr2/options.h"
#include "models/seedvr2/pipeline.h"
#include "models/seedvr2/vae.h"
#include "models/seedvr2/window.h"

#include <nlohmann/json.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using namespace tela;
using namespace tela::models::seedvr2;

std::size_t count_entries(const fs::path& dir) {
  std::size_t n = 0;
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return 0;
  for (const auto& entry : fs::recursive_directory_iterator(dir, ec)) {
    (void)entry;
    ++n;
  }
  return n;
}

void build_mini_dit(const fs::path& path, int depth = 2) {
  constexpr int D = 256;
  constexpr int H_MLP = 256;
  constexpr int MM_LAYERS = 1;
  constexpr int FPA = 21;

  std::mt19937 rng(303);
  std::uniform_real_distribution<float> dist(-0.06f, 0.06f);
  std::vector<std::vector<__half>> storage_f16;
  std::vector<std::vector<float>> storage_f32;
  std::vector<std::pair<std::string, TensorView>> entries;

  auto add_f16 = [&](std::string name, std::vector<std::int64_t> shape, float fill = 999.0f) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<__half> buf(n);
    for (std::size_t i = 0; i < n; ++i) buf[i] = __float2half_rn(fill != 999.0f ? fill : dist(rng));
    storage_f16.push_back(std::move(buf));
    const auto& back = storage_f16.back();
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::f16, std::move(shape), reinterpret_cast<const std::byte*>(back.data()),
                                    back.size() * sizeof(__half)});
  };
  auto add_f32 = [&](std::string name, std::vector<std::int64_t> shape, std::vector<float> vals) {
    storage_f32.push_back(std::move(vals));
    const auto& back = storage_f32.back();
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(back.data()),
                                    back.size() * sizeof(float)});
  };
  auto add_lin = [&](const std::string& stem, int rows, int cols, bool with_bias) {
    add_f16(stem + ".weight", {rows, cols});
    if (with_bias) add_f16(stem + ".bias", {rows}, 0.0f);
  };

  add_f16("positive_conditioning", {4, k_txt_in_dim});
  add_f16("negative_conditioning", {3, k_txt_in_dim});
  add_lin("vid_in.proj", D, k_vid_in_patch_cols, true);
  add_lin("txt_in", D, k_txt_in_dim, true);
  add_lin("emb_in.proj_in", D, k_sinusoidal_dim, true);
  add_lin("emb_in.proj_hid", D, D, true);
  add_lin("emb_in.proj_out", 6 * D, D, true);
  add_lin("vid_out.proj", k_vid_out_patch_rows, D, true);
  add_f16("vid_out_norm.weight", {D}, 1.0f);
  add_f16("vid_out_ada.out_shift", {D}, 0.0f);
  add_f16("vid_out_ada.out_scale", {D}, 1.0f);

  std::vector<float> freqs(FPA);
  for (int k = 0; k < FPA; ++k) freqs[k] = static_cast<float>(1.0 / std::pow(10000.0, double(2 * k) / 42.0));

  for (int i = 0; i < depth; ++i) {
    const std::string bp = "blocks." + std::to_string(i) + ".";
    add_f32(bp + "attn.rope.rope.freqs", {FPA}, freqs);
    const bool shared = (i >= MM_LAYERS);
    const std::vector<const char*> branches = shared ? std::vector<const char*>{"all"}
                                                     : std::vector<const char*>{"vid", "txt"};
    for (const char* br : branches) {
      const std::string ap = bp + "ada." + br + ".";
      add_f16(ap + "attn_shift", {D}, 0.0f);
      add_f16(ap + "attn_scale", {D}, 1.0f);
      add_f16(ap + "attn_gate", {D}, 0.5f);
      add_f16(ap + "mlp_shift", {D}, 0.0f);
      add_f16(ap + "mlp_scale", {D}, 1.0f);
      add_f16(ap + "mlp_gate", {D}, 0.5f);
      add_f16(bp + "attn.norm_q." + br + ".weight", {128}, 1.0f);
      add_f16(bp + "attn.norm_k." + br + ".weight", {128}, 1.0f);
      add_lin(bp + "attn.proj_qkv." + br, 3 * D, D, false);
      add_lin(bp + "attn.proj_out." + br, D, D, true);
      const bool skip_mlp = (!shared && i == depth - 1 && std::string(br) == "txt");
      if (!skip_mlp) {
        const std::string mp = bp + "mlp." + br + ".";
        add_lin(mp + "proj_in_gate", H_MLP, D, false);
        add_lin(mp + "proj_in", H_MLP, D, false);
        add_lin(mp + "proj_out", D, H_MLP, false);
      }
    }
  }
  write_safetensors(path, entries);
}

void build_mini_vae(const fs::path& path, bool zero_temporal_taps = false) {
  std::mt19937 rng(zero_temporal_taps ? 2027 : 2026);
  std::uniform_real_distribution<float> dist(-0.04f, 0.04f);
  std::vector<std::vector<float>> storage;
  std::vector<std::pair<std::string, TensorView>> entries;

  auto add_vec = [&](std::string name, std::vector<std::int64_t> shape, std::vector<float> buf) {
    storage.push_back(std::move(buf));
    const auto& back = storage.back();
    entries.emplace_back(std::move(name),
                         TensorView{Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(back.data()),
                                    back.size() * sizeof(float)});
  };
  auto add_tensor = [&](std::string name, std::vector<std::int64_t> shape, float fill = 999.0f) {
    std::size_t n = 1;
    for (std::int64_t d : shape) n *= static_cast<std::size_t>(d);
    std::vector<float> buf(n);
    if (fill != 999.0f) std::fill(buf.begin(), buf.end(), fill);
    else for (float& v : buf) v = dist(rng);
    add_vec(std::move(name), std::move(shape), std::move(buf));
  };
  auto add_norm = [&](const std::string& p, int c) {
    add_tensor(p + ".weight", {c}, 1.0f);
    add_tensor(p + ".bias", {c}, 0.0f);
  };
  auto add_conv = [&](const std::string& p, int co, int ci, int kt, int kh, int kw) {
    if (zero_temporal_taps && kt == 3 && kh == 3 && kw == 3) {
      std::vector<float> buf(std::size_t(co) * ci * kt * kh * kw, 0.0f);
      for (int o = 0; o < co; ++o) {
        for (int i = 0; i < ci; ++i) {
          const std::size_t idx = (((std::size_t(o) * ci + i) * kt + 2) * kh + 1) * kw + 1;
          buf[idx] = dist(rng);
        }
      }
      add_vec(p + ".weight", {co, ci, kt, kh, kw}, std::move(buf));
    } else if (zero_temporal_taps && p.find("upscale_conv") != std::string::npos && (co % 8) == 0) {
      std::vector<float> buf(std::size_t(co) * ci * kt * kh * kw, 0.0f);
      const int ch = co / 8;
      for (int sp = 0; sp < 4; ++sp) {
        for (int c = 0; c < ch; ++c) {
          for (int i = 0; i < ci; ++i) {
            const float v = dist(rng);
            const int o0 = (sp * 2 + 0) * ch + c;
            const int o1 = (sp * 2 + 1) * ch + c;
            buf[std::size_t(o0) * ci + i] = v;
            buf[std::size_t(o1) * ci + i] = v;
          }
        }
      }
      add_vec(p + ".weight", {co, ci, kt, kh, kw}, std::move(buf));
    } else {
      add_tensor(p + ".weight", {co, ci, kt, kh, kw});
    }
    add_tensor(p + ".bias", {co}, 0.0f);
  };
  auto add_resnet = [&](const std::string& p, int ci, int co) {
    add_norm(p + ".norm1", ci);
    add_conv(p + ".conv1", co, ci, 3, 3, 3);
    add_norm(p + ".norm2", co);
    add_conv(p + ".conv2", co, co, 3, 3, 3);
    if (ci != co) add_conv(p + ".conv_shortcut", co, ci, 1, 1, 1);
  };
  auto add_mid = [&](const std::string& p, int c) {
    add_resnet(p + ".resnets.0", c, c);
    add_norm(p + ".attentions.0.group_norm", c);
    add_conv(p + ".attentions.0.to_q", c, c, 1, 1, 1);
    add_conv(p + ".attentions.0.to_k", c, c, 1, 1, 1);
    add_conv(p + ".attentions.0.to_v", c, c, 1, 1, 1);
    add_conv(p + ".attentions.0.to_out.0", c, c, 1, 1, 1);
    add_resnet(p + ".resnets.1", c, c);
  };

  constexpr int enc_ch[4] = {128, 256, 512, 512};
  add_conv("encoder.conv_in", enc_ch[0], 3, 3, 3, 3);
  int ci = enc_ch[0];
  for (int i = 0; i < 4; ++i) {
    const int co = enc_ch[i];
    const std::string bp = "encoder.down_blocks." + std::to_string(i);
    add_resnet(bp + ".resnets.0", ci, co);
    add_resnet(bp + ".resnets.1", co, co);
    if (i < 3) {
      const int kt = (i >= 1) ? 3 : 1;
      add_conv(bp + ".downsamplers.0.conv", co, co, kt, 3, 3);
    }
    ci = co;
  }
  add_mid("encoder.mid_block", enc_ch[3]);
  add_norm("encoder.conv_norm_out", enc_ch[3]);
  add_conv("encoder.conv_out", 2 * k_latent_channels, enc_ch[3], 3, 3, 3);

  constexpr int dec_ch[4] = {512, 512, 256, 128};
  add_conv("decoder.conv_in", dec_ch[0], k_latent_channels, 3, 3, 3);
  add_mid("decoder.mid_block", dec_ch[0]);
  ci = dec_ch[0];
  for (int i = 0; i < 4; ++i) {
    const int co = dec_ch[i];
    const std::string bp = "decoder.up_blocks." + std::to_string(i);
    add_resnet(bp + ".resnets.0", ci, co);
    add_resnet(bp + ".resnets.1", co, co);
    add_resnet(bp + ".resnets.2", co, co);
    if (i < 3) {
      const int tr = (i < 2) ? 2 : 1;
      add_conv(bp + ".upsamplers.0.upscale_conv", co * 4 * tr, co, 1, 1, 1);
      add_conv(bp + ".upsamplers.0.conv", co, co, 3, 3, 3);
    }
    ci = co;
  }
  add_norm("decoder.conv_norm_out", dec_ch[3]);
  add_conv("decoder.conv_out", 3, dec_ch[3], 3, 3, 3);

  write_safetensors(path, entries);
}

std::vector<std::uint8_t> make_clip(int frames, int h, int w) {
  std::vector<std::uint8_t> buf(os::checked_rgb_bytes(frames, h, w));
  for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<std::uint8_t>((i * 41u + 17u) & 0xFFu);
  return buf;
}

class CaptureSink final : public engine::FrameSink {
 public:
  void open(int width, int height, int expected, double fps, const engine::VideoAudioSource&, int fps_num,
            int fps_den) override {
    width_ = width;
    height_ = height;
    expected_ = expected;
    fps_ = fps;
    fps_num_ = fps_num;
    fps_den_ = fps_den;
    frame_bytes_ = os::checked_rgb_bytes(1, height, width);
    frames_.clear();
    count_ = 0;
    finished_ = false;
  }
  void write_frame(const std::uint8_t* rgb24) override {
    if (cancel_at_ >= 0 && count_ == cancel_at_ && cancel_flag_) cancel_flag_->store(true, std::memory_order_release);
    if (throw_at_ >= 0 && count_ == throw_at_) throw std::runtime_error("injected_sink_failure");
    frames_.insert(frames_.end(), rgb24, rgb24 + frame_bytes_);
    ++count_;
  }
  void finish() override { finished_ = true; }

  int throw_at_ = -1;
  int cancel_at_ = -1;
  std::atomic<bool>* cancel_flag_ = nullptr;
  int width_ = 0, height_ = 0, expected_ = 0, fps_num_ = 0, fps_den_ = 0;
  double fps_ = 0.0;
  std::size_t frame_bytes_ = 0;
  int count_ = 0;
  bool finished_ = false;
  std::vector<std::uint8_t> frames_;
};

class GpuCaptureSink final : public engine::FrameSink {
 public:
  void open(int width, int height, int expected, double, const engine::VideoAudioSource&, int, int) override {
    width_ = width;
    height_ = height;
    expected_ = expected;
    frame_bytes_ = os::checked_rgb_bytes(1, height, width);
    dev_frames_.resize(std::size_t(std::max(1, expected)) * frame_bytes_);
    count_ = 0;
    finished_ = false;
  }
  void write_frame(const std::uint8_t*) override { throw std::runtime_error("GpuCaptureSink expected GPU path"); }
  bool supports_gpu_frame() const noexcept override { return true; }
  void write_frame_gpu(const engine::GpuFrameView& view) override {
    if (throw_at_ >= 0 && count_ == throw_at_) throw std::runtime_error("injected_gpu_sink_failure");
    require(view.device_ptr != 0 && view.width == width_ && view.height == height_ && view.pitch_bytes == width_ * 3,
            "GpuFrameView contract");
    last_stream_ = view.stream;
    CUDA_CHECK(cudaMemcpyAsync(dev_frames_.at(std::size_t(count_) * frame_bytes_),
                               reinterpret_cast<const void*>(view.device_ptr), frame_bytes_, cudaMemcpyDeviceToDevice,
                               view.stream));
    ++count_;
  }
  void finish() override {
    if (last_stream_) gpu::sync_download(last_stream_);
    frames_.resize(std::size_t(count_) * frame_bytes_);
    if (!frames_.empty()) {
      CUDA_CHECK(cudaMemcpy(frames_.data(), dev_frames_.at(0), frames_.size(), cudaMemcpyDeviceToHost));
    }
    finished_ = true;
  }

  int throw_at_ = -1;
  int width_ = 0, height_ = 0, expected_ = 0;
  std::size_t frame_bytes_ = 0;
  int count_ = 0;
  bool finished_ = false;
  cudaStream_t last_stream_ = nullptr;
  Arena dev_frames_;
  std::vector<std::uint8_t> frames_;
};

class ScriptedSource final : public engine::FrameSource {
 public:
  ScriptedSource(const std::uint8_t* data, int total_frames, int w, int h, int advertised_count, double fps = 24.0,
                 int fps_num = 0, int fps_den = 0)
      : data_(data),
        total_(total_frames),
        advertised_(advertised_count),
        w_(w),
        h_(h),
        fps_(fps),
        fps_num_(fps_num),
        fps_den_(fps_den),
        fbytes_(os::checked_rgb_bytes(1, h, w)) {}

  int width() const noexcept override { return w_; }
  int height() const noexcept override { return h_; }
  int frame_count() const noexcept override { return advertised_; }
  double fps() const noexcept override { return fps_; }
  int fps_num() const noexcept override { return fps_num_; }
  int fps_den() const noexcept override { return fps_den_; }

  bool read_frame(std::uint8_t* dst) override {
    if (cancel_at_read_ >= 0 && total_reads_ == cancel_at_read_ && cancel_flag_) {
      cancel_flag_->store(true, std::memory_order_release);
    }
    if (throw_at_read_ >= 0 && total_reads_ == throw_at_read_) throw std::runtime_error("injected_read_failure");
    const int limit = (pass_ == 0) ? total_ : (pass_limit_ >= 0 ? pass_limit_ : total_);
    if (cursor_ >= limit) return false;
    std::memcpy(dst, data_ + std::size_t(cursor_) * fbytes_, fbytes_);
    ++cursor_;
    ++total_reads_;
    return true;
  }

  void reset() override {
    ++reset_calls_;
    if (forbid_reset_) throw std::runtime_error("injected_reset_failure");
    ++pass_;
    cursor_ = 0;
  }

  bool forbid_reset_ = false;
  int pass_limit_ = -1;
  int throw_at_read_ = -1;
  int cancel_at_read_ = -1;
  std::atomic<bool>* cancel_flag_ = nullptr;
  int reset_calls_ = 0;

 private:
  const std::uint8_t* data_;
  int total_;
  int advertised_;
  int w_, h_;
  double fps_;
  int fps_num_, fps_den_;
  std::size_t fbytes_;
  int pass_ = 0;
  int cursor_ = 0;
  int total_reads_ = 0;
};

engine::Options make_seedvr2_opts(const fs::path& root, const fs::path& dit_path, const fs::path& spill_dir,
                                  std::string_view spec, std::size_t vram_budget = 0) {
  engine::Options opts;
  opts.checkpoint = dit_path;
  opts.models = root;
  opts.has_explicit_models = true;
  opts.spill_dir = spill_dir;
  opts.has_explicit_spill_dir = true;
  opts.upscaler = engine::parse_upscaler_spec("upscaler", spec);
  opts.cuda_graph = plan::CudaGraph::off;
  opts.vram_budget_bytes = vram_budget;
  return opts;
}

void test_bit_exact_parity_and_gpu_sink(const fs::path& root, const fs::path& dit_path, const fs::path& spill_dir,
                                        bool fast) {
  gpu::Stream st = gpu::Stream::create();
  const engine::Family fam = family();
  const gpu::Profile prof = gpu::pick(gpu::read(0), {});

  const std::vector<std::string> color_fixes =
      fast ? std::vector<std::string>{"lab", "off"} : std::vector<std::string>{"lab", "wavelet", "adain", "off"};
  const std::vector<int> lengths = fast ? std::vector<int>{5} : std::vector<int>{1, 5, 9, 17};

  for (const std::string& cf : color_fixes) {
    std::unique_ptr<engine::Pipeline> pipe = fam.create();
    pipe->configure(make_seedvr2_opts(root, dit_path, spill_dir, "seedvr2:x2:color-fix=" + cf + ":seed=42"), prof,
                    st.get(), nullptr, nullptr);
    const engine::ModelSpec spec = pipe->spec();
    require(spec.supports_streaming_source && spec.supports_streaming_sink, "SeedVR2 advertises streaming");

    for (int t_in : lengths) {
      constexpr int h_in = 16, w_in = 16;
      const std::vector<std::uint8_t> clip = make_clip(t_in, h_in, w_in);

      tela_inputs in_mat{};
      in_mat.guide = clip.data();
      in_mat.guide_frames = t_in;
      in_mat.guide_width = w_in;
      in_mat.guide_height = h_in;
      in_mat.guide_fps = 24.0f;
      in_mat.seed = 42;
      const engine::RenderResult mat_res = pipe->render(in_mat, st.get(), nullptr, nullptr);

      tela_inputs in_str{};
      in_str.seed = 42;
      engine::MemoryFrameSource mem_src(clip.data(), t_in, w_in, h_in, 24.0);
      CaptureSink cap_sink;
      const engine::RenderResult str_res = pipe->render(in_str, {&mem_src, &cap_sink}, st.get(), nullptr, nullptr);
      require(str_res.streamed_output && cap_sink.finished_ && cap_sink.count_ == t_in, "streamed render finished");
      require(cap_sink.frames_ == mat_res.frames,
              "0-byte parity (!do_tile) cf=" + cf + " t=" + std::to_string(t_in));

      if (t_in == lengths.front() && (cf == "lab" || cf == "off")) {
        engine::MemoryFrameSource gpu_src(clip.data(), t_in, w_in, h_in, 24.0);
        GpuCaptureSink gpu_sink;
        const engine::RenderResult gpu_res = pipe->render(in_str, {&gpu_src, &gpu_sink}, st.get(), nullptr, nullptr);
        require(gpu_res.streamed_output && gpu_sink.finished_ && gpu_sink.frames_ == mat_res.frames,
                "0-byte parity on GpuCaptureSink (!do_tile) cf=" + cf);

        engine::MemoryFrameSource half_src(clip.data(), t_in, w_in, h_in, 24.0);
        const engine::RenderResult half_src_res = pipe->render(in_str, {&half_src, nullptr}, st.get(), nullptr, nullptr);
        require(!half_src_res.streamed_output && half_src_res.frames == mat_res.frames,
                "0-byte parity on half-streamed {&src, nullptr}");

        CaptureSink half_sink;
        const engine::RenderResult half_sink_res =
            pipe->render(in_mat, {nullptr, &half_sink}, st.get(), nullptr, nullptr);
        require(half_sink_res.streamed_output && half_sink.finished_ && half_sink.frames_ == mat_res.frames,
                "0-byte parity on half-streamed {nullptr, &sink}");
      }
    }
  }

  // Single-window do_tile + odd target dimensions + GpuCaptureSink staging race test
  {
    std::unique_ptr<engine::Pipeline> pipe = fam.create();
    pipe->configure(make_seedvr2_opts(root, dit_path, spill_dir, "seedvr2:x2:tile=64:tile-overlap=16:color-fix=lab:seed=42"),
                    prof, st.get(), nullptr, nullptr);
    constexpr int t_in = 5, h_in = 40, w_in = 40;
    const std::vector<std::uint8_t> clip = make_clip(t_in, h_in, w_in);

    for (const auto& [tw, th] : std::vector<std::pair<int, int>>{{80, 80}, {83, 85}}) {
      tela_inputs in_mat{};
      in_mat.guide = clip.data();
      in_mat.guide_frames = t_in;
      in_mat.guide_width = w_in;
      in_mat.guide_height = h_in;
      in_mat.guide_fps = 24.0f;
      in_mat.width = tw;
      in_mat.height = th;
      in_mat.seed = 42;
      const engine::RenderResult mat_res = pipe->render(in_mat, st.get(), nullptr, nullptr);

      tela_inputs in_str{};
      in_str.width = tw;
      in_str.height = th;
      in_str.seed = 42;
      engine::MemoryFrameSource src_cpu(clip.data(), t_in, w_in, h_in, 24.0);
      CaptureSink sink_cpu;
      const engine::RenderResult res_cpu = pipe->render(in_str, {&src_cpu, &sink_cpu}, st.get(), nullptr, nullptr);
      require(res_cpu.streamed_output && sink_cpu.finished_ && sink_cpu.frames_ == mat_res.frames,
              "0-byte parity (single-window do_tile) target=" + std::to_string(tw) + "x" + std::to_string(th));

      engine::MemoryFrameSource src_gpu(clip.data(), t_in, w_in, h_in, 24.0);
      GpuCaptureSink sink_gpu;
      const engine::RenderResult res_gpu = pipe->render(in_str, {&src_gpu, &sink_gpu}, st.get(), nullptr, nullptr);
      require(res_gpu.streamed_output && sink_gpu.finished_ && sink_gpu.frames_ == mat_res.frames,
              "0-byte parity GpuCaptureSink (do_tile, H2D race guard) target=" + std::to_string(tw) + "x" +
                  std::to_string(th));
    }
  }
}

void test_unknown_length_no_reset_and_ntsc(const fs::path& root, const fs::path& dit_path, const fs::path& spill_dir,
                                           bool fast) {
  gpu::Stream st = gpu::Stream::create();
  const engine::Family fam = family();
  const gpu::Profile prof = gpu::pick(gpu::read(0), {});

  std::unique_ptr<engine::Pipeline> pipe = fam.create();
  pipe->configure(make_seedvr2_opts(root, dit_path, spill_dir, "seedvr2:x2:color-fix=off:seed=42"), prof, st.get(),
                  nullptr, nullptr);

  const std::vector<int> lengths = fast ? std::vector<int>{1, 6, 10} : std::vector<int>{1, 2, 4, 5, 6, 9, 10, 17};
  for (int t_in : lengths) {
    constexpr int h_in = 16, w_in = 16;
    const std::vector<std::uint8_t> clip = make_clip(t_in, h_in, w_in);

    tela_inputs in_mat{};
    in_mat.guide = clip.data();
    in_mat.guide_frames = t_in;
    in_mat.guide_width = w_in;
    in_mat.guide_height = h_in;
    in_mat.guide_fps = 24.0f;
    in_mat.seed = 42;
    const engine::RenderResult mat_res = pipe->render(in_mat, st.get(), nullptr, nullptr);

    tela_inputs in_str{};
    in_str.seed = 42;
    ScriptedSource src(clip.data(), t_in, w_in, h_in, 0, 30000.0 / 1001.0, 30000, 1001);
    src.forbid_reset_ = true;
    CaptureSink sink;
    const engine::RenderResult str_res = pipe->render(in_str, {&src, &sink}, st.get(), nullptr, nullptr);
    require(src.reset_calls_ == 0, "NonResettableSource had 0 reset() calls when !do_tile && color_fix=off");
    require(str_res.streamed_output && sink.finished_ && sink.count_ == t_in, "unknown-length streamed finished");
    require(sink.fps_num_ == 30000 && sink.fps_den_ == 1001, "NTSC 30000/1001 fps_num/fps_den propagated");
    require(sink.frames_ == mat_res.frames,
            "0-byte diff for unknown-length frame_count()==0 at t_in=" + std::to_string(t_in));
  }
}

void test_multi_window_tiled_alignment_oracle(const fs::path& scratch_dir) {
  gpu::Stream st = gpu::Stream::create();
  const fs::path zero_tap_path = scratch_dir / "vae_zero_tap.safetensors";
  const fs::path causal_path = scratch_dir / "vae_causal.safetensors";
  build_mini_vae(zero_tap_path, true);
  build_mini_vae(causal_path, false);

  constexpr int t_lat = 7, h_lat = 10, w_lat = 10, t_out = 25, target_h = 80, target_w = 80;
  const std::size_t hw_l = std::size_t(h_lat) * w_lat;
  std::vector<float> lat_cthw(std::size_t(k_latent_channels) * t_lat * hw_l);
  for (int c = 0; c < k_latent_channels; ++c) {
    for (int f = 0; f < t_lat; ++f) {
      for (int y = 0; y < h_lat; ++y) {
        for (int x = 0; x < w_lat; ++x) {
          const double phase = 2.0 * std::numbers::pi * double((x + f) % 4) / 4.0 + 0.37 * double(c) +
                               0.21 * double(y);
          lat_cthw[(std::size_t(c) * t_lat + f) * hw_l + std::size_t(y) * w_lat + x] =
              static_cast<float>(0.25 * std::sin(phase));
        }
      }
    }
  }

  auto run_decode = [&](SeedVr2Vae& vae, std::size_t headroom_bytes) {
    auto read_lat = [&](int l_start, int l_count, float* dst) {
      for (int c = 0; c < k_latent_channels; ++c) {
        std::memcpy(dst + std::size_t(c) * l_count * hw_l,
                    lat_cthw.data() + (std::size_t(c) * t_lat + l_start) * hw_l,
                    std::size_t(l_count) * hw_l * sizeof(float));
      }
    };
    const std::size_t frame_elems = std::size_t(target_h) * target_w * 3u;
    std::vector<float> out(std::size_t(t_out) * frame_elems);
    int seen = 0;
    auto on_frame = [&](int frame_idx, const DecodedFrameView& view) {
      require(frame_idx == seen && !view.is_device, "tiled decode emits host views in order");
      float* dst = out.data() + std::size_t(frame_idx) * frame_elems;
      for (int y = 0; y < view.height; ++y) {
        std::memcpy(dst + std::size_t(y) * view.width * 3u,
                    view.rgb + std::size_t(y) * view.row_stride_pixels * 3u,
                    std::size_t(view.width) * 3u * sizeof(float));
      }
      ++seen;
    };
    bool tiled = false;
    vae.decode(
        DecodeStreamConfig{
            .t_lat = t_lat,
            .h_lat = h_lat,
            .w_lat = w_lat,
            .t_out = t_out,
            .target_h = target_h,
            .target_w = target_w,
            .tile_px = 64,
            .tile_overlap_px = 16,
            .vram_budget_bytes = 0,
            .host_headroom_bytes = headroom_bytes,
            .is_streamed_sink = true,
        },
        read_lat, on_frame, st.get(), &tiled);
    require(tiled && seen == t_out, "tiled decode emitted all frames");
    return out;
  };

  // Tight headroom forcing decode_win_lat == 3 (< t_lat == 7)
  const std::size_t frame_pad_bytes = std::size_t(target_h) * target_w * 3u * sizeof(float);
  const std::size_t tight_headroom = frame_pad_bytes * 18u;

  {
    const Safetensors zst(zero_tap_path);
    SeedVr2Vae vae;
    vae.set_device(0);
    vae.load_decoder(zst, st.get());
    const std::vector<float> single = run_decode(vae, std::size_t(8) << 30);
    const std::vector<float> multi = run_decode(vae, tight_headroom);
    const std::size_t frame_elems = std::size_t(target_h) * target_w * 3u;
    double max_abs = 0.0;
    double sum_abs = 0.0;
    double non_seam_max_abs = 0.0;
    for (int f = 0; f < t_out; ++f) {
      double f_max = 0.0;
      for (std::size_t i = 0; i < frame_elems; ++i) {
        const std::size_t idx = std::size_t(f) * frame_elems + i;
        require(std::isfinite(multi[idx]), "zero-tap multi-window finite");
        const double d = std::fabs(double(single[idx]) - double(multi[idx]));
        f_max = std::max(f_max, d);
        sum_abs += d;
      }
      max_abs = std::max(max_abs, f_max);
      if (f <= 4 || f >= 21) non_seam_max_abs = std::max(non_seam_max_abs, f_max);
    }
    const double mean_abs = sum_abs / double(single.size());
    require(non_seam_max_abs < 1e-6,
            "zero-temporal-tap non-seam frames exact 0.0, got=" + std::to_string(non_seam_max_abs));
    require(max_abs < 0.04 && mean_abs < 2e-3,
            "zero-temporal-tap multi-window alignment oracle max_abs=" + std::to_string(max_abs) +
                " mean_abs=" + std::to_string(mean_abs));
    double shift_diff = 0.0;
    for (std::size_t i = 0; i < frame_elems; ++i) {
      shift_diff = std::max(shift_diff, std::fabs(double(single[5 * frame_elems + i]) - double(multi[1 * frame_elems + i])));
    }
    require(shift_diff > 5.0 * max_abs && shift_diff > 0.1,
            "zero-temporal-tap oracle detects temporal shift (shift_diff=" + std::to_string(shift_diff) +
                ", max_abs=" + std::to_string(max_abs) + ")");
    vae.release_vram();
  }

  {
    perf::RunScope perf_scope;
    const Safetensors cst(causal_path);
    SeedVr2Vae vae;
    vae.set_device(0);
    vae.load_decoder(cst, st.get());
    const std::vector<float> single = run_decode(vae, std::size_t(8) << 30);
    const std::vector<float> multi = run_decode(vae, tight_headroom);
    require(perf::state().snapshot().note_count("seedvr2_vae_decode_windowed") == 1,
            "multi-window causal decode emitted seedvr2_vae_decode_windowed note once");
    const std::size_t frame_elems = std::size_t(target_h) * target_w * 3u;
    double win0_max_abs = 0.0;
    double max_abs = 0.0;
    double max_ref = 0.0;
    for (std::size_t i = 0; i < single.size(); ++i) {
      require(std::isfinite(single[i]) && std::isfinite(multi[i]), "causal multi-window finite");
      const double d = std::fabs(double(single[i]) - double(multi[i]));
      max_abs = std::max(max_abs, d);
      max_ref = std::max(max_ref, std::fabs(double(single[i])));
      if (i < 5u * frame_elems) win0_max_abs = std::max(win0_max_abs, d);
    }
    require(win0_max_abs == 0.0, "causal multi-window Window-0 frames bit-exact vs single-window");
    require(max_abs <= std::max(1.0, 2.0 * max_ref),
            "causal multi-window bounded parity max_abs=" + std::to_string(max_abs) +
                " max_ref=" + std::to_string(max_ref));
    vae.release_vram();
  }
}

void test_tight_ram_and_warm_tight_vram(const fs::path& root, const fs::path& dit_path, const fs::path& spill_dir) {
  gpu::Stream st = gpu::Stream::create();
  const engine::Family fam = family();
  const gpu::Profile prof = gpu::pick(gpu::read(0), {});

  // 1 MiB RAM budget fails fast upfront
  {
    std::unique_ptr<engine::Pipeline> pipe = fam.create();
    pipe->configure(make_seedvr2_opts(root, dit_path, spill_dir, "seedvr2:x2:color-fix=off:seed=42"), prof, st.get(),
                    nullptr, nullptr);
    const std::vector<std::uint8_t> clip = make_clip(5, 16, 16);
    engine::MemoryFrameSource src(clip.data(), 5, 16, 16, 24.0);
    CaptureSink sink;
    const os::ScopedRamBudget cap_1m(std::size_t(1) << 20);
    tela_inputs in{};
    in.seed = 42;
    const std::string err = error_of([&] { (void)pipe->render(in, {&src, &sink}, st.get(), nullptr, nullptr); });
    require(!err.empty() && !sink.finished_, "1 MiB RAM budget fails fast without finish(): " + err);
  }

  // 90f clip under tight ScopedRamBudget spills latents cleanly with 0 leftover files and delta_vram == 0
  {
    const fs::path tight_spill = spill_dir / "ram_90f";
    fs::create_directories(tight_spill);
    std::unique_ptr<engine::Pipeline> pipe = fam.create();
    pipe->configure(make_seedvr2_opts(root, dit_path, tight_spill, "seedvr2:x2:color-fix=off:batch=21:seed=42"), prof,
                    st.get(), nullptr, nullptr);
    constexpr int t_in = 90, h_in = 64, w_in = 64;
    const std::vector<std::uint8_t> clip = make_clip(t_in, h_in, w_in);

    auto make_tight_budget = [](std::size_t desired_headroom) {
      const std::size_t rss = os::process_private_rss_bytes();
      std::size_t budget = rss + desired_headroom;
      for (int iter = 0; iter < 6; ++iter) budget = rss + desired_headroom + os::host_reserve_bytes(budget);
      return budget;
    };

    std::size_t free_after_1 = 0, total_vram = 0;
    std::vector<std::uint8_t> first_90f_frames;
    for (int iter = 0; iter < 2; ++iter) {
      perf::RunScope perf_scope;
      const os::ScopedRamBudget cap_tight(make_tight_budget(std::size_t(2) << 20));
      engine::MemoryFrameSource src(clip.data(), t_in, w_in, h_in, 24.0);
      CaptureSink sink;
      tela_inputs in{};
      in.seed = 42;
      const engine::RenderResult res = pipe->render(in, {&src, &sink}, st.get(), nullptr, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::size_t free_now = 0;
      CUDA_CHECK(cudaMemGetInfo(&free_now, &total_vram));

      require(res.streamed_output && sink.finished_ && sink.count_ == t_in, "90f tight-RAM streamed render succeeded");
      require(perf::state().snapshot().note_count("seedvr2_latent_spilled") == 1,
              "90f tight-RAM triggered latent spill");
      require(count_entries(tight_spill) == 0, "0 leftover spill files after 90f tight-RAM render");
      if (iter == 0) {
        free_after_1 = free_now;
        first_90f_frames = std::move(sink.frames_);
      } else {
        require(sink.frames_ == first_90f_frames, "90f tight-RAM repeat render bit-exact");
        require(free_now == free_after_1, "delta_vram == 0 across repeat 90f tight-RAM renders");
      }
    }
  }

  // 3 consecutive warm render_stream requests under tight VRAM (resident_blocks == 0)
  {
    const fs::path warm_spill = spill_dir / "warm_vram";
    fs::create_directories(warm_spill);
    std::unique_ptr<engine::Pipeline> pipe = fam.create();
    pipe->configure(make_seedvr2_opts(root, dit_path, warm_spill, "seedvr2:x2:color-fix=lab:seed=42", std::size_t(1) << 20),
                    prof, st.get(), nullptr, nullptr);
    constexpr int t_in = 5, h_in = 16, w_in = 16;
    const std::vector<std::uint8_t> clip = make_clip(t_in, h_in, w_in);

    std::vector<std::uint8_t> req1_frames;
    std::size_t free_after_1 = 0, total_vram = 0;
    for (int req = 0; req < 3; ++req) {
      engine::MemoryFrameSource src(clip.data(), t_in, w_in, h_in, 24.0);
      CaptureSink sink;
      tela_inputs in{};
      in.seed = 42;
      const engine::RenderResult res = pipe->render(in, {&src, &sink}, st.get(), nullptr, nullptr);
      require(res.streamed_output && sink.finished_ && sink.count_ == t_in, "warm tight-VRAM req succeeded");
      CUDA_CHECK(cudaDeviceSynchronize());
      std::size_t free_now = 0;
      CUDA_CHECK(cudaMemGetInfo(&free_now, &total_vram));
      if (req == 0) {
        req1_frames = sink.frames_;
        free_after_1 = free_now;
      } else {
        require(sink.frames_ == req1_frames, "warm tight-VRAM req " + std::to_string(req + 1) + " bit-exact vs req 1");
        require(free_now == free_after_1, "warm tight-VRAM delta_vram == 0 across consecutive requests");
      }
    }
    require(count_entries(warm_spill) == 0, "0 leftover spill files after warm tight-VRAM requests");
  }
}

void test_unhappy_paths_and_3phase_cancel(const fs::path& root, const fs::path& dit_path, const fs::path& spill_dir) {
  gpu::Stream st = gpu::Stream::create();
  const engine::Family fam = family();
  const gpu::Profile prof = gpu::pick(gpu::read(0), {});
  const fs::path err_spill = spill_dir / "unhappy";
  fs::create_directories(err_spill);

  std::unique_ptr<engine::Pipeline> pipe = fam.create();
  pipe->configure(make_seedvr2_opts(root, dit_path, err_spill, "seedvr2:x2:color-fix=lab:seed=42"), prof, st.get(),
                  nullptr, nullptr);

  constexpr int t_in = 5, h_in = 16, w_in = 16;
  const std::vector<std::uint8_t> clip = make_clip(t_in, h_in, w_in);
  tela_inputs in{};
  in.seed = 42;

  CaptureSink base_sink;
  {
    engine::MemoryFrameSource src(clip.data(), t_in, w_in, h_in, 24.0);
    (void)pipe->render(in, {&src, &base_sink}, st.get(), nullptr, nullptr);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  std::size_t free_base = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_base, &total_vram));

  auto verify_recovery = [&](const char* label) {
    require(count_entries(err_spill) == 0, std::string(label) + ": 0 leftover spill files");
    engine::MemoryFrameSource src(clip.data(), t_in, w_in, h_in, 24.0);
    CaptureSink sink;
    const engine::RenderResult res = pipe->render(in, {&src, &sink}, st.get(), nullptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::size_t free_now = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_now, &total_vram));
    require(res.streamed_output && sink.finished_ && sink.frames_ == base_sink.frames_,
            std::string(label) + ": recovery render bit-exact");
    require(free_now == free_base, std::string(label) + ": delta_vram == 0 after recovery");
  };

  // 1. 0-frame source
  {
    ScriptedSource src(clip.data(), 0, w_in, h_in, 0);
    CaptureSink sink;
    require(!error_of([&] { (void)pipe->render(in, {&src, &sink}, st.get(), nullptr, nullptr); }).empty() &&
                !sink.finished_,
            "0-frame source throws without finish()");
    verify_recovery("zero_frame");
  }

  // 2. Pass-3 truncation (color_fix=lab)
  {
    ScriptedSource src(clip.data(), t_in, w_in, h_in, t_in);
    src.pass_limit_ = 2;
    CaptureSink sink;
    require(!error_of([&] { (void)pipe->render(in, {&src, &sink}, st.get(), nullptr, nullptr); }).empty() &&
                !sink.finished_,
            "Pass-3 truncation throws without finish()");
    verify_recovery("pass3_trunc");
  }

  // 3. Throwing read_frame, reset, write_frame, write_frame_gpu
  {
    ScriptedSource src(clip.data(), t_in, w_in, h_in, t_in);
    src.throw_at_read_ = 2;
    CaptureSink sink;
    require(error_of([&] { (void)pipe->render(in, {&src, &sink}, st.get(), nullptr, nullptr); })
                    .find("injected_read_failure") != std::string::npos &&
                !sink.finished_,
            "throwing read_frame propagates without finish()");
    verify_recovery("throw_read");
  }
  {
    ScriptedSource src(clip.data(), t_in, w_in, h_in, t_in);
    src.forbid_reset_ = true;
    CaptureSink sink;
    require(error_of([&] { (void)pipe->render(in, {&src, &sink}, st.get(), nullptr, nullptr); })
                    .find("injected_reset_failure") != std::string::npos &&
                !sink.finished_,
            "throwing reset propagates without finish()");
    verify_recovery("throw_reset");
  }
  {
    engine::MemoryFrameSource src(clip.data(), t_in, w_in, h_in, 24.0);
    CaptureSink sink;
    sink.throw_at_ = 2;
    require(error_of([&] { (void)pipe->render(in, {&src, &sink}, st.get(), nullptr, nullptr); })
                    .find("injected_sink_failure") != std::string::npos &&
                !sink.finished_,
            "throwing write_frame propagates without finish()");
    verify_recovery("throw_write");
  }
  {
    engine::MemoryFrameSource src(clip.data(), t_in, w_in, h_in, 24.0);
    GpuCaptureSink sink;
    sink.throw_at_ = 2;
    require(error_of([&] { (void)pipe->render(in, {&src, &sink}, st.get(), nullptr, nullptr); })
                    .find("injected_gpu_sink_failure") != std::string::npos &&
                !sink.finished_,
            "throwing write_frame_gpu propagates without finish()");
    verify_recovery("throw_write_gpu");
  }

  // 4. Pass-1 ti > 0 truncation under tiled encode
  {
    std::unique_ptr<engine::Pipeline> tile_pipe = fam.create();
    tile_pipe->configure(
        make_seedvr2_opts(root, dit_path, err_spill, "seedvr2:x2:tile=64:tile-overlap=16:color-fix=off:seed=42"), prof,
        st.get(), nullptr, nullptr);
    const std::vector<std::uint8_t> clip_t = make_clip(t_in, 40, 40);
    ScriptedSource src(clip_t.data(), t_in, 40, 40, 0);
    src.pass_limit_ = 2;
    CaptureSink sink;
    require(!error_of([&] { (void)tile_pipe->render(in, {&src, &sink}, st.get(), nullptr, nullptr); }).empty() &&
                !sink.finished_,
            "Pass-1 ti > 0 truncation throws without finish()");
    require(count_entries(err_spill) == 0, "Pass-1 truncation cleaned up temp tile spill");
  }

  // 5. 3-phase cancellation (Phase 1, Phase 2, Phase 3)
  std::atomic<bool> cancel_flag{false};
  pipe->set_cancel_flag(&cancel_flag);
  {
    cancel_flag.store(false, std::memory_order_release);
    ScriptedSource src(clip.data(), t_in, w_in, h_in, t_in);
    src.cancel_at_read_ = 2;
    src.cancel_flag_ = &cancel_flag;
    CaptureSink sink;
    const std::string err = error_of([&] { (void)pipe->render(in, {&src, &sink}, st.get(), nullptr, nullptr); });
    require(err.find("cancelled") != std::string::npos && !sink.finished_, "Phase-1 cancel");
    cancel_flag.store(false, std::memory_order_release);
    verify_recovery("cancel_phase1");
  }
  {
    cancel_flag.store(false, std::memory_order_release);
    engine::MemoryFrameSource src(clip.data(), t_in, w_in, h_in, 24.0);
    CaptureSink sink;
    auto on_prog = [](void* raw, const tela_progress_event* p) {
      if (p && p->stage == TELA_STAGE_SAMPLE_START) {
        static_cast<std::atomic<bool>*>(raw)->store(true, std::memory_order_release);
      }
    };
    const std::string err =
        error_of([&] { (void)pipe->render(in, {&src, &sink}, st.get(), +on_prog, &cancel_flag); });
    require(err.find("cancelled") != std::string::npos && !sink.finished_, "Phase-2 cancel");
    cancel_flag.store(false, std::memory_order_release);
    verify_recovery("cancel_phase2");
  }
  {
    cancel_flag.store(false, std::memory_order_release);
    engine::MemoryFrameSource src(clip.data(), t_in, w_in, h_in, 24.0);
    CaptureSink sink;
    sink.cancel_at_ = 1;
    sink.cancel_flag_ = &cancel_flag;
    const std::string err = error_of([&] { (void)pipe->render(in, {&src, &sink}, st.get(), nullptr, nullptr); });
    require(err.find("cancelled") != std::string::npos && !sink.finished_, "Phase-3 cancel");
    cancel_flag.store(false, std::memory_order_release);
    verify_recovery("cancel_phase3");
  }
  pipe->set_cancel_flag(nullptr);
}

void test_media_chain_and_cli(const fs::path& root, const fs::path& dit_path, const fs::path& spill_dir) {
  gpu::Stream st = gpu::Stream::create();
  const engine::Family fam = family();
  const gpu::Profile prof = gpu::pick(gpu::read(0), {});
  std::unique_ptr<engine::Pipeline> pipe = fam.create();
  pipe->configure(make_seedvr2_opts(root, dit_path, spill_dir, "seedvr2:x2:color-fix=lab:seed=42"), prof, st.get(),
                  nullptr, nullptr);

  constexpr int t_in = 5, h_in = 16, w_in = 16;
  const std::vector<std::uint8_t> clip = make_clip(t_in, h_in, w_in);
  std::vector<float> pcm(std::size_t(48000) * 2);
  for (int i = 0; i < 48000; ++i) {
    const float v = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * float(i) / 48000.0f);
    pcm[2 * std::size_t(i)] = v;
    pcm[2 * std::size_t(i) + 1] = -v;
  }

  // SpillFrameSource -> SeedVr2 -> AudioAttachSink
  {
    const fs::path chain_spill = spill_dir / "chain_src";
    fs::create_directories(chain_spill);
    auto session = std::make_shared<SpillSession>(chain_spill);
    std::vector<SpillRange> ranges;
    const std::size_t fbytes = os::checked_rgb_bytes(1, h_in, w_in);
    for (int f = 0; f < t_in; ++f) {
      ranges.push_back(session->write_host(reinterpret_cast<const std::byte*>(clip.data() + std::size_t(f) * fbytes),
                                           fbytes));
    }
    engine::SpillFrameSource spill_src(ranges, t_in, w_in, h_in, 24.0);
    engine::MemoryFrameSink inner_sink;
    engine::AudioAttachSink audio_sink(inner_sink, {pcm.data(), 48000, 48000});
    tela_inputs in{};
    in.seed = 42;
    const engine::RenderResult res = pipe->render(in, {&spill_src, &audio_sink}, st.get(), nullptr, nullptr);
    require(res.streamed_output && inner_sink.is_finished() && inner_sink.frame_count() == t_in &&
                inner_sink.audio_rate() == 48000 && inner_sink.audio().size() == pcm.size(),
            "SpillFrameSource -> SeedVr2 -> AudioAttachSink preserved frames and audio");
    ranges.clear();
    session->unlink_all();
  }

  if (engine::find_media_tool("ffmpeg").has_value() && engine::find_media_tool("ffprobe").has_value()) {
    const fs::path in_mp4 = root / "in_with_audio.mp4";
    const fs::path out_mp4 = root / "out_streamed.mp4";
    {
      engine::VideoWriter fixture_w(in_mp4, {{0, "yuv444p", "libx264", "ultrafast"}});
      fixture_w.open(w_in, h_in, t_in, 24.0,
                     {engine::AudioSourceKind::pcm_f32, {}, {}, {pcm.data(), 48000, 48000}}, 24, 1);
      const std::size_t fbytes = os::checked_rgb_bytes(1, h_in, w_in);
      for (int f = 0; f < t_in; ++f) fixture_w.write_frame(clip.data() + std::size_t(f) * fbytes);
      fixture_w.finish();
    }

    engine::VideoReader reader(in_mp4);
    engine::VideoWriterOptions wopts;
    wopts.encode = {0, "yuv444p", "libx264", "ultrafast"};
    wopts.default_audio = {engine::AudioSourceKind::copy_from_file, in_mp4, reader.probe().audio_codec, {}};
    engine::VideoWriter writer(out_mp4, std::move(wopts));
    tela_inputs in_file{};
    in_file.seed = 42;
    const engine::RenderResult r_file = pipe->render(in_file, {&reader, &writer}, st.get(), nullptr, nullptr);
    require(r_file.streamed_output && r_file.frame_count == t_in && r_file.width == w_in * 2 &&
                r_file.height == h_in * 2,
            "VideoReader -> SeedVr2 -> VideoWriter completed");

    const engine::Clip out_clip = engine::read_clip(out_mp4, 0, 0.0);
    require(out_clip.count == t_in && out_clip.width == w_in * 2 && out_clip.height == h_in * 2 &&
                out_clip.audio_samples > 0,
            "streamed SeedVr2 MP4 has exact frames, 2x dims, and preserved audio");

    const fs::path exe_dir = os::executable_dir();
    const fs::path tela_bin = fs::exists(exe_dir / "tela.exe") ? (exe_dir / "tela.exe") : (exe_dir / "tela");
    if (fs::exists(tela_bin)) {
      const fs::path cli_dir = root / "cli_out";
      fs::create_directories(cli_dir);
      const std::vector<std::string> argv = {
          parse::utf8_from_path(tela_bin),
          "render",
          "--upscaler",
          "seedvr2:x2",
          "-i",
          parse::utf8_from_path(in_mp4),
          "--models",
          parse::utf8_from_path(root),
          "--name",
          "up_%w%x%h%",
          "-o",
          parse::utf8_from_path(cli_dir),
          "--metadata",
          "embed",
          "--cuda-graph=off",
          "--seed",
          "42",
      };
      os::Process proc(argv, false, true, true);
      const std::vector<std::uint8_t> cli_log = proc.read_all();
      const int cli_rc = proc.finish();
      require(cli_rc == 0, "CLI streamed seedvr2 render exited 0: " + std::string(cli_log.begin(), cli_log.end()));
      const fs::path expected_mp4 = cli_dir / "up_32x32.mp4";
      require(fs::exists(expected_mp4), "CLI streamed output resolved %w%x%h% to 32x32 filename");
      const std::optional<std::string> comment = engine::read_media_comment(expected_mp4);
      require(comment.has_value(), "CLI streamed MP4 embedded metadata comment");
      const nlohmann::json meta_j = nlohmann::json::parse(*comment);
      require(meta_j.at("width").get<int>() == w_in * 2 && meta_j.at("height").get<int>() == h_in * 2 &&
                  meta_j.at("frames").get<int>() == t_in,
              "CLI streamed MP4 metadata has exact post-upscale dims/frames: " + *comment);
    }
  }
}

}

int main(int argc, char** argv) {
  const bool fast = argc > 1 && std::string_view(argv[1]) == "--fast";
  return check::run("seedvr2_streaming_parity", [fast] {
    check::ScratchDir scratch("seedvr2_streaming_l0");
    fs::create_directories(scratch.dir / "diffusion_models");
    fs::create_directories(scratch.dir / "vae");
    const fs::path spill_dir = scratch.dir / "spill";
    fs::create_directories(spill_dir);
    const fs::path dit_path = scratch.dir / "diffusion_models" / "seedvr2_ema_3b_fp16.safetensors";
    const fs::path vae_path = scratch.dir / "vae" / "seedvr2_ema_vae_fp16.safetensors";
    build_mini_dit(dit_path, 2);
    build_mini_vae(vae_path, false);

    test_bit_exact_parity_and_gpu_sink(scratch.dir, dit_path, spill_dir, fast);
    test_unknown_length_no_reset_and_ntsc(scratch.dir, dit_path, spill_dir, fast);
    if (!fast) {
      test_multi_window_tiled_alignment_oracle(scratch.dir);
      test_tight_ram_and_warm_tight_vram(scratch.dir, dit_path, spill_dir);
      test_unhappy_paths_and_3phase_cancel(scratch.dir, dit_path, spill_dir);
      test_media_chain_and_cli(scratch.dir, dit_path, spill_dir);
    }
  });
}
