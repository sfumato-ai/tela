#include "common/l0_harness.h"
#include "common/test_support.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/os.h"
#include "core/parse.h"
#include "engine/media.h"
#include "engine/nvenc.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;

namespace {

struct StreamTags {
  std::string pix_fmt;
  std::string color_range;
  std::string color_space;
  std::string color_transfer;
  std::string color_primaries;
  std::string r_frame_rate;
  std::string avg_frame_rate;
  int nb_read_frames = 0;
};

StreamTags probe_video_stream(const fs::path& mp4) {
  const std::string ffprobe = engine::require_media_tool("ffprobe", "probing NVENC output");
  os::Process proc({ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                    "stream=pix_fmt,color_range,color_space,color_transfer,color_primaries,r_frame_rate,avg_frame_rate,nb_read_frames",
                    "-of", "default=noprint_wrappers=1", parse::utf8_from_path(mp4)},
                   false, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  check::require(proc.finish() == 0, "ffprobe failed on " + parse::utf8_from_path(mp4));

  StreamTags out;
  std::istringstream in(std::string(raw.begin(), raw.end()));
  for (std::string line; std::getline(in, line);) {
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
    const std::size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string k = line.substr(0, eq);
    const std::string v = line.substr(eq + 1);
    if (k == "pix_fmt") out.pix_fmt = v;
    else if (k == "color_range") out.color_range = v;
    else if (k == "color_space") out.color_space = v;
    else if (k == "color_transfer") out.color_transfer = v;
    else if (k == "color_primaries") out.color_primaries = v;
    else if (k == "r_frame_rate") out.r_frame_rate = v;
    else if (k == "avg_frame_rate") out.avg_frame_rate = v;
    else if (k == "nb_read_frames") out.nb_read_frames = std::stoi(v);
  }
  return out;
}

void verify_monotonic_ippp_packets(const fs::path& mp4, int expected_frames) {
  const std::string ffprobe = engine::require_media_tool("ffprobe", "probing packet timestamps");
  os::Process proc({ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts,dts", "-of",
                    "csv=p=0", parse::utf8_from_path(mp4)},
                   false, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  check::require(proc.finish() == 0, "ffprobe packet probe failed");

  std::istringstream in(std::string(raw.begin(), raw.end()));
  int count = 0;
  std::int64_t prev_pts = -1;
  for (std::string line; std::getline(in, line);) {
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
    if (line.empty()) continue;
    const std::size_t comma = line.find(',');
    check::require(comma != std::string::npos, "unexpected packet CSV line: " + line);
    const std::int64_t pts = std::stoll(line.substr(0, comma));
    const std::int64_t dts = std::stoll(line.substr(comma + 1));
    check::require(pts == dts, "IPPP stream must have pts == dts (0 B-frames), got pts=" + std::to_string(pts) +
                                   " dts=" + std::to_string(dts));
    if (count > 0) {
      check::require(pts > prev_pts, "PTS must be strictly monotonic");
    }
    prev_pts = pts;
    ++count;
  }
  check::require(count == expected_frames,
                 "expected " + std::to_string(expected_frames) + " packets, got " + std::to_string(count));
}

std::vector<std::uint8_t> decode_bt709_tv_rgb(const fs::path& mp4, int width, int height, int frames) {
  const std::string ffmpeg = engine::require_media_tool("ffmpeg", "decoding BT.709 TV RGB");
  os::Process dec({ffmpeg, "-v", "error", "-nostdin", "-i", parse::utf8_from_path(mp4), "-vf",
                   "scale=in_color_matrix=bt709:in_range=tv:flags=accurate_rnd+full_chroma_int", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-"},
                  false, true);
  std::vector<std::uint8_t> rgb = dec.read_all();
  check::require(dec.finish() == 0, "ffmpeg forced BT.709 decode failed on " + parse::utf8_from_path(mp4));
  const std::size_t expected = os::checked_rgb_bytes(frames, height, width);
  check::require(rgb.size() == expected,
                 "decoded RGB byte mismatch: got " + std::to_string(rgb.size()) + ", want " + std::to_string(expected));
  return rgb;
}

double compute_psnr(const std::uint8_t* a, const std::uint8_t* b, std::size_t n) {
  double sse = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
    sse += d * d;
  }
  return 10.0 * std::log10((255.0 * 255.0 * static_cast<double>(n)) / std::max(sse, 1e-9));
}

std::vector<std::uint8_t> make_test_clip(int frames, int width, int height) {
  std::vector<std::uint8_t> rgb(os::checked_rgb_bytes(frames, height, width));
  for (int f = 0; f < frames; ++f) {
    const double phase = 0.25 * static_cast<double>(f);
    for (int y = 0; y < height; ++y) {
      const double fy = static_cast<double>(y) / std::max(1, height - 1);
      for (int x = 0; x < width; ++x) {
        const double fx = static_cast<double>(x) / std::max(1, width - 1);
        const std::size_t off = ((static_cast<std::size_t>(f) * height + y) * width + x) * 3u;
        const double r = 128.0 + 95.0 * std::sin(3.14159265 * fx + phase);
        const double g = 128.0 + 95.0 * std::cos(3.14159265 * fy + 0.5 * phase);
        const double b = 128.0 + 85.0 * std::sin(3.14159265 * (fx + fy) - 0.3 * phase);
        rgb[off + 0] = static_cast<std::uint8_t>(std::clamp(std::nearbyint(r), 0.0, 255.0));
        rgb[off + 1] = static_cast<std::uint8_t>(std::clamp(std::nearbyint(g), 0.0, 255.0));
        rgb[off + 2] = static_cast<std::uint8_t>(std::clamp(std::nearbyint(b), 0.0, 255.0));
      }
    }
  }
  return rgb;
}

std::vector<std::uint8_t> make_rgb_patch_clip(int frames, int width, int height) {
  std::vector<std::uint8_t> rgb(os::checked_rgb_bytes(frames, height, width));
  const int b1 = (width / 3) & ~15;
  const int b2 = ((2 * width) / 3) & ~15;
  for (int f = 0; f < frames; ++f) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const std::size_t off = ((static_cast<std::size_t>(f) * height + y) * width + x) * 3u;
        if (x < b1) {
          rgb[off + 0] = 255;
          rgb[off + 1] = 0;
          rgb[off + 2] = 0;
        } else if (x < b2) {
          rgb[off + 0] = 0;
          rgb[off + 1] = 255;
          rgb[off + 2] = 0;
        } else {
          rgb[off + 0] = 0;
          rgb[off + 1] = 0;
          rgb[off + 2] = 255;
        }
      }
    }
  }
  return rgb;
}

double probe_duration_s(const fs::path& mp4) {
  const std::string ffprobe = engine::require_media_tool("ffprobe", "probing duration");
  os::Process proc({ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                    parse::utf8_from_path(mp4)},
                   false, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  check::require(proc.finish() == 0, "ffprobe duration failed");
  return std::stod(std::string(raw.begin(), raw.end()));
}

void test_quality_bt709_vui_and_ntsc(const fs::path& dir) {
  constexpr int k_w = 512;
  constexpr int k_h = 384;
  constexpr int k_frames = 12;
  const std::vector<std::uint8_t> clip = make_test_clip(k_frames, k_w, k_h);
  const std::size_t frame_bytes = os::checked_rgb_bytes(1, k_h, k_w);

  const fs::path nvenc_mp4 = dir / "nvenc_crf16.mp4";
  const fs::path x264_mp4 = dir / "x264_crf16.mp4";

  // 1. Encode with native zero-copy NVENC via make_video_sink.
  {
    engine::VideoWriterOptions opts{};
    opts.encode = {16, "yuv420p", "h264_nvenc", "p4"};
    auto sink = nvenc::make_video_sink(nvenc_mp4, opts, 0);
    sink->open(k_w, k_h, k_frames, 30000.0 / 1001.0, {}, 30000, 1001);
    check::require(sink->supports_gpu_frame(), "native NVENC sink must report supports_gpu_frame()=true");

    Arena dev_buf;
    dev_buf.resize(frame_bytes);
    gpu::Stream stream = gpu::Stream::create(true);
    for (int f = 0; f < k_frames; ++f) {
      CUDA_CHECK(cudaMemcpyAsync(dev_buf.at(0), clip.data() + static_cast<std::size_t>(f) * frame_bytes, frame_bytes,
                                 cudaMemcpyHostToDevice, stream));
      const engine::GpuFrameView view{
          reinterpret_cast<std::uintptr_t>(dev_buf.at(0)), k_w, k_h, k_w * 3, 0, stream.get()};
      sink->write_frame_gpu(view);
    }
    sink->finish();
  }

  // 2. Encode identical frames with libx264 CRF 16.
  {
    engine::VideoWriterOptions opts{};
    opts.encode = {16, "yuv420p", "libx264", ""};
    engine::VideoWriter x264(x264_mp4, opts);
    x264.open(k_w, k_h, k_frames, 30000.0 / 1001.0, {}, 30000, 1001);
    for (int f = 0; f < k_frames; ++f) {
      x264.write_frame(clip.data() + static_cast<std::size_t>(f) * frame_bytes);
    }
    x264.finish();
  }

  const StreamTags tags = probe_video_stream(nvenc_mp4);
  check::require(tags.pix_fmt == "yuv420p", "expected yuv420p, got " + tags.pix_fmt);
  check::require(tags.color_range == "tv", "expected color_range=tv, got " + tags.color_range);
  check::require(tags.color_space == "bt709", "expected color_space=bt709, got " + tags.color_space);
  check::require(tags.color_transfer == "bt709", "expected color_transfer=bt709, got " + tags.color_transfer);
  check::require(tags.color_primaries == "bt709", "expected color_primaries=bt709, got " + tags.color_primaries);
  check::require(tags.nb_read_frames == k_frames, "expected 12 frames, got " + std::to_string(tags.nb_read_frames));
  check::require(tags.avg_frame_rate == "30000/1001" || tags.r_frame_rate == "30000/1001",
                 "expected NTSC 30000/1001 FPS, got avg=" + tags.avg_frame_rate + " r=" + tags.r_frame_rate);
  verify_monotonic_ippp_packets(nvenc_mp4, k_frames);

  const std::vector<std::uint8_t> dec_nvenc = decode_bt709_tv_rgb(nvenc_mp4, k_w, k_h, k_frames);
  const std::vector<std::uint8_t> dec_x264 = decode_bt709_tv_rgb(x264_mp4, k_w, k_h, k_frames);
  const double psnr_vs_x264 = compute_psnr(dec_nvenc.data(), dec_x264.data(), dec_nvenc.size());
  const double psnr_vs_src = compute_psnr(dec_nvenc.data(), clip.data(), dec_nvenc.size());
  const double psnr_x264_vs_src = compute_psnr(dec_x264.data(), clip.data(), dec_x264.size());

  // Separate pure R/G/B solid-patch clip to verify BT.709 matrix accuracy (bias <= 1.5).
  const fs::path patch_mp4 = dir / "nvenc_rgb_patches.mp4";
  const std::vector<std::uint8_t> patches = make_rgb_patch_clip(4, k_w, k_h);
  {
    engine::VideoWriterOptions opts{};
    opts.encode = {16, "yuv420p", "h264_nvenc", "p4"};
    auto sink = nvenc::make_video_sink(patch_mp4, opts, 0);
    sink->open(k_w, k_h, 4, 24.0);
    Arena dev_buf;
    dev_buf.resize(frame_bytes);
    gpu::Stream stream = gpu::Stream::create(true);
    for (int f = 0; f < 4; ++f) {
      CUDA_CHECK(cudaMemcpyAsync(dev_buf.at(0), patches.data() + static_cast<std::size_t>(f) * frame_bytes, frame_bytes,
                                 cudaMemcpyHostToDevice, stream));
      sink->write_frame_gpu({reinterpret_cast<std::uintptr_t>(dev_buf.at(0)), k_w, k_h, k_w * 3, 0, stream.get()});
    }
    sink->finish();
  }
  const std::vector<std::uint8_t> dec_patches = decode_bt709_tv_rgb(patch_mp4, k_w, k_h, 4);

  const int b1 = (k_w / 3) & ~15;
  const int b2 = ((2 * k_w) / 3) & ~15;
  auto patch_bias = [&](int x0, int x1, int y0, int y1, std::uint8_t tr, std::uint8_t tg, std::uint8_t tb) -> double {
    double sum = 0.0;
    int n = 0;
    for (int y = y0; y < y1; ++y) {
      for (int x = x0; x < x1; ++x) {
        const std::size_t off = (static_cast<std::size_t>(y) * k_w + x) * 3u;
        sum += std::abs(double(dec_patches[off + 0]) - tr) + std::abs(double(dec_patches[off + 1]) - tg) +
               std::abs(double(dec_patches[off + 2]) - tb);
        n += 3;
      }
    }
    return sum / std::max(1, n);
  };
  const double red_bias = patch_bias(8, b1 - 8, 8, k_h - 8, 255, 0, 0);
  const double green_bias = patch_bias(b1 + 8, b2 - 8, 8, k_h - 8, 0, 255, 0);
  const double blue_bias = patch_bias(b2 + 8, k_w - 8, 8, k_h - 8, 0, 0, 255);

  std::printf(
      "nvenc_mux quality: psnr_vs_x264=%.2f dB psnr_vs_src=%.2f dB x264_vs_src=%.2f dB patch_bias=(R:%.2f G:%.2f B:%.2f)\n",
      psnr_vs_x264, psnr_vs_src, psnr_x264_vs_src, red_bias, green_bias, blue_bias);
  check::require(psnr_vs_x264 >= 45.0, "NVENC PSNR vs libx264 too low: " + std::to_string(psnr_vs_x264));
  check::require(psnr_vs_src >= 44.0, "NVENC PSNR vs source too low: " + std::to_string(psnr_vs_src));
  check::require(red_bias <= 1.5 && green_bias <= 1.5 && blue_bias <= 1.5, "NVENC RGB patch bias exceeded 1.5");
}

void test_audio_mux_and_trim(const fs::path& dir) {
  constexpr int k_w = 192;
  constexpr int k_h = 128;
  constexpr int k_frames = 12;
  constexpr int k_rate = 48000;
  constexpr int k_pcm_samples = k_rate * 3;  // 3s PCM on 0.5s video must trim cleanly.
  const std::size_t frame_bytes = os::checked_rgb_bytes(1, k_h, k_w);
  const std::vector<std::uint8_t> clip = make_test_clip(k_frames, k_w, k_h);

  std::vector<float> pcm(static_cast<std::size_t>(k_pcm_samples) * 2u, 0.f);
  for (int i = 0; i < k_pcm_samples; ++i) {
    const float v = 0.25f * std::sin(2.f * 3.14159265f * 440.f * float(i) / float(k_rate));
    pcm[static_cast<std::size_t>(i) * 2u] = v;
    pcm[static_cast<std::size_t>(i) * 2u + 1u] = v;
  }

  const fs::path pcm_mp4 = dir / "nvenc_pcm_trim.mp4";
  {
    engine::VideoWriterOptions opts{};
    opts.encode = {16, "yuv420p", "h264_nvenc", "p4"};
    auto sink = nvenc::make_video_sink(pcm_mp4, opts, 0);
    engine::VideoAudioSource audio{};
    audio.kind = engine::AudioSourceKind::pcm_f32;
    audio.pcm = {pcm.data(), k_pcm_samples, k_rate};
    sink->open(k_w, k_h, k_frames, 24.0, audio);

    Arena dev_buf;
    dev_buf.resize(frame_bytes);
    gpu::Stream stream = gpu::Stream::create(true);
    for (int f = 0; f < k_frames; ++f) {
      CUDA_CHECK(cudaMemcpyAsync(dev_buf.at(0), clip.data() + static_cast<std::size_t>(f) * frame_bytes, frame_bytes,
                                 cudaMemcpyHostToDevice, stream));
      sink->write_frame_gpu({reinterpret_cast<std::uintptr_t>(dev_buf.at(0)), k_w, k_h, k_w * 3, 0, stream.get()});
    }
    sink->finish();
  }

  const engine::ClipProbe pcm_probe = engine::probe_clip(pcm_mp4);
  const double pcm_dur = probe_duration_s(pcm_mp4);
  check::require(pcm_probe.has_audio, "pcm_f32 muxed NVENC MP4 must contain audio");
  check::require(pcm_dur >= 0.45 && pcm_dur <= 0.60, "3s PCM on 0.5s video must trim, got " + std::to_string(pcm_dur));

  // copy_from_file audio mux from the just-created MP4.
  const fs::path copy_mp4 = dir / "nvenc_copy_audio.mp4";
  {
    engine::VideoWriterOptions opts{};
    opts.encode = {16, "yuv420p", "h264_nvenc", "p4"};
    auto sink = nvenc::make_video_sink(copy_mp4, opts, 0);
    engine::VideoAudioSource audio{};
    audio.kind = engine::AudioSourceKind::copy_from_file;
    audio.src_file = pcm_mp4;
    audio.src_codec = pcm_probe.audio_codec;
    sink->open(k_w, k_h, k_frames, 24.0, audio);

    Arena dev_buf;
    dev_buf.resize(frame_bytes);
    gpu::Stream stream = gpu::Stream::create(true);
    for (int f = 0; f < k_frames; ++f) {
      CUDA_CHECK(cudaMemcpyAsync(dev_buf.at(0), clip.data() + static_cast<std::size_t>(f) * frame_bytes, frame_bytes,
                                 cudaMemcpyHostToDevice, stream));
      sink->write_frame_gpu({reinterpret_cast<std::uintptr_t>(dev_buf.at(0)), k_w, k_h, k_w * 3, 0, stream.get()});
    }
    sink->finish();
  }
  const engine::ClipProbe copy_probe = engine::probe_clip(copy_mp4);
  check::require(copy_probe.has_audio, "copy_from_file muxed NVENC MP4 must contain audio");
}

void test_save_last_frame_png_and_dangling_caller_buf(const fs::path& dir) {
  constexpr int k_w = 192;
  constexpr int k_h = 128;
  constexpr int k_frames = 4;
  const std::size_t frame_bytes = os::checked_rgb_bytes(1, k_h, k_w);
  const std::vector<std::uint8_t> clip = make_test_clip(k_frames, k_w, k_h);
  const std::vector<std::uint8_t> want_last(clip.begin() + static_cast<std::ptrdiff_t>((k_frames - 1) * frame_bytes),
                                            clip.end());

  const fs::path mp4 = dir / "last_frame_test.mp4";
  const fs::path last_png = dir / "last_frame.png";

  engine::VideoWriterOptions opts{};
  opts.encode = {16, "yuv420p", "h264_nvenc", "p4"};
  opts.save_last_frame_png = last_png;
  auto sink = nvenc::make_video_sink(mp4, opts, 0);
  sink->open(k_w, k_h, 0, 24.0);  // expected_frames=0 exercises writer-owned Arena D2D slot!

  {
    Arena caller_buf;
    caller_buf.resize(frame_bytes);
    gpu::Stream caller_stream = gpu::Stream::create(true);
    for (int f = 0; f < k_frames; ++f) {
      CUDA_CHECK(cudaMemcpyAsync(caller_buf.at(0), clip.data() + static_cast<std::size_t>(f) * frame_bytes, frame_bytes,
                                 cudaMemcpyHostToDevice, caller_stream));
      sink->write_frame_gpu(
          {reinterpret_cast<std::uintptr_t>(caller_buf.at(0)), k_w, k_h, k_w * 3, 0, caller_stream.get()});
    }
    // Explicitly clobber caller GPU buffer AND free Arena + destroy Stream BEFORE finish()!
    CUDA_CHECK(cudaMemsetAsync(caller_buf.at(0), 0x00, frame_bytes, caller_stream));
    gpu::sync_setup(caller_stream);
    caller_buf.release();
  }

  sink->finish();
  const engine::Picture got = engine::read_picture(last_png);
  check::require(got.width == k_w && got.height == k_h && got.rgb == want_last,
                 "save_last_frame_png must match frame 3 bit-exact even after caller GPU buffer was overwritten and freed");
}

void test_abort_preserves_target_and_device_guard(const fs::path& dir) {
  const fs::path abort_dir = dir / "abort_sub";
  fs::create_directories(abort_dir);
  const fs::path target_mp4 = abort_dir / "existing.mp4";
  const std::string sentinel = "KEEP_EXISTING_TARGET_CONTENT";
  check::write_text(target_mp4, sentinel);

  constexpr int k_w = 192;
  constexpr int k_h = 128;
  const std::size_t frame_bytes = os::checked_rgb_bytes(1, k_h, k_w);
  Arena dev_buf;
  dev_buf.resize(frame_bytes);
  CUDA_CHECK(cudaMemset(dev_buf.at(0), 0x55, frame_bytes));

  {
    engine::VideoWriterOptions opts{};
    opts.encode = {16, "yuv420p", "h264_nvenc", "p4"};
    auto sink = nvenc::make_video_sink(target_mp4, opts, 0);
    sink->open(k_w, k_h, 4, 24.0);

    // Device mismatch guard must throw.
    const std::string dev_err = check::error_of([&] {
      sink->write_frame_gpu({reinterpret_cast<std::uintptr_t>(dev_buf.at(0)), k_w, k_h, k_w * 3, 99, nullptr});
    });
    check::require(dev_err.find("device mismatch") != std::string::npos,
                   "wrong view.device must throw device mismatch, got: " + dev_err);

    sink->write_frame_gpu({reinterpret_cast<std::uintptr_t>(dev_buf.at(0)), k_w, k_h, k_w * 3, 0, nullptr});
    // Destroy sink without finish() -> must abort cleanly.
  }

  std::ifstream in(target_mp4, std::ios::binary);
  const std::string got((std::istreambuf_iterator<char>(in)), {});
  check::require(got == sentinel, "abort must preserve pre-existing target file");

  int tmp_leftovers = 0;
  for (const auto& entry : fs::directory_iterator(abort_dir)) {
    const std::string name = parse::utf8_from_path(entry.path().filename());
    if (name.find(".tela.tmp.") != std::string::npos) ++tmp_leftovers;
  }
  check::require(tmp_leftovers == 0, "abort left " + std::to_string(tmp_leftovers) + " .tela.tmp.* files behind");
}

}  // namespace

int main() {
  return tela::test::l0::run_gpu("nvenc_mux_contracts", [] {
    if (!nvenc::is_available()) {
      std::printf("nvenc_mux_contracts: libnvidia-encode not available on this host, skipping (exit 77)\n");
      std::exit(77);
    }
    if (!engine::find_media_tool("ffmpeg") || !engine::find_media_tool("ffprobe")) {
      std::printf("nvenc_mux_contracts: ffmpeg/ffprobe not available, skipping (exit 77)\n");
      std::exit(77);
    }

    check::ScratchDir scratch("nvenc_mux");
    test_quality_bt709_vui_and_ntsc(scratch.dir);
    test_audio_mux_and_trim(scratch.dir);
    test_save_last_frame_png_and_dangling_caller_buf(scratch.dir);
    test_abort_preserves_target_and_device_guard(scratch.dir);
  });
}
