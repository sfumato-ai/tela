#include "check.h"
#include "core/os.h"
#include "engine/media.h"


#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

using namespace tela;
namespace fs = std::filesystem;

namespace {

void run_args(const std::vector<std::string>& args) {
  os::Process proc(args, false, true);
  (void)proc.read_all();
  check::require(proc.finish() == 0, "failed: " + args.front());
}

double psnr(const std::uint8_t* a, const std::uint8_t* b, std::size_t n) {
  double sum = 0;
  for (std::size_t i = 0; i < n; ++i) sum += (double(a[i]) - b[i]) * (double(a[i]) - b[i]);
  return 10 * std::log10(255.0 * 255.0 * double(n) / std::max(sum, 1e-9));
}

double rms(const float* x, std::size_t n) {
  double sum = 0;
  for (std::size_t i = 0; i < n; ++i) sum += double(x[i]) * x[i];
  return std::sqrt(sum / double(n));
}

std::string probe_pix_fmt(const fs::path& mp4) {
  os::Process proc({"ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=pix_fmt", "-of", "csv=p=0", mp4.string()},
                   false, true);
  const std::vector<std::uint8_t> out = proc.read_all();
  check::require(proc.finish() == 0, "ffprobe failed on " + mp4.string());
  std::string text(out.begin(), out.end());
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) text.pop_back();
  return text;
}

bool has_tool(const char* name) {
  try {
    os::Process proc({name, "-version"}, false, true);
    (void)proc.read_all();
    return proc.finish() == 0;
  } catch (...) {
    return false;
  }
}

}  // namespace

int main() {
  return check::run("engine_media", [] {
    check::ScratchDir scratch("media");
    const fs::path& dir = scratch.dir;

    {
      const engine::VideoEncodeOptions def{};
      check::require(def.crf == 16 && def.pix_fmt == "yuv420p", "default encode options are crf=16 yuv420p");

      {
        check::EnvGuard guard("TELA_CRF");
        check::require(engine::default_video_crf() == 16, "unset TELA_CRF defaults to 16");
        os::set_env("TELA_CRF", "0");
        check::require(engine::default_video_crf() == 0, "TELA_CRF=0");
        os::set_env("TELA_CRF", "12");
        check::require(engine::default_video_crf() == 12, "TELA_CRF=12");
        os::set_env("TELA_CRF", "51");
        check::require(engine::default_video_crf() == 51, "TELA_CRF=51");
        for (const char* bad : {"-1", "52", "16x", "abc"}) {
          os::set_env("TELA_CRF", bad);
          const std::string err = check::error_of([] { (void)engine::default_video_crf(); });
          check::require(err.find("TELA_CRF") != std::string::npos && err.find(bad) != std::string::npos,
                         std::string("bad TELA_CRF not rejected with value: ") + bad + " -> " + err);
        }
      }

      constexpr int sw = 64, sh = 48, sf = 4;
      std::vector<std::uint8_t> synth(std::size_t(sf) * sh * sw * 3);
      for (int f = 0; f < sf; ++f)
        for (int y = 0; y < sh; ++y)
          for (int x = 0; x < sw; ++x) {
            const std::size_t idx = ((std::size_t(f) * sh + y) * sw + x) * 3;
            synth[idx + 0] = static_cast<std::uint8_t>(20 + x * 3 + f * 4);
            synth[idx + 1] = static_cast<std::uint8_t>(20 + y * 4 + f * 2);
            synth[idx + 2] = static_cast<std::uint8_t>(30 + x + y * 2 + f * 3);
          }
      tela_outputs sout{};
      sout.frames = synth.data(), sout.frame_count = sf, sout.width = sw, sout.height = sh;

      check::require(check::error_of([&] { engine::write_clip(sout, dir / "bad1.mp4", {-1, "yuv420p"}); }).find("0..51") != std::string::npos,
                     "crf=-1 must be rejected");
      check::require(check::error_of([&] { engine::write_clip(sout, dir / "bad2.mp4", {52, "yuv420p"}); }).find("0..51") != std::string::npos,
                     "crf=52 must be rejected");
      for (const char* bad_fmt : {"rgb24", "yuv422p", "", "yuv420p;echo"}) {
        const std::string err = check::error_of([&] { engine::write_clip(sout, dir / "bad3.mp4", {16, bad_fmt}); });
        check::require(err.find("pix-fmt") != std::string::npos && err.find(std::string("'") + bad_fmt + "'") != std::string::npos,
                       std::string("bad pix_fmt not rejected with value: ") + bad_fmt + " -> " + err);
      }

      check::require(has_tool("ffmpeg") && has_tool("ffprobe"), "ffmpeg and ffprobe must be on PATH");

      const fs::path def_mp4 = dir / "default-crf16.mp4";
      engine::write_clip(sout, def_mp4);
      const std::string def_fmt = probe_pix_fmt(def_mp4);
      check::require(def_fmt == "yuv420p", "default write_clip must emit yuv420p");
      const engine::Clip def_back = engine::read_clip(def_mp4);
      check::require(def_back.count == sf && def_back.width == sw && def_back.height == sh,
                     "default crf=16 clip shape mismatch");
      check::require(psnr(synth.data(), def_back.frames.data(), synth.size()) > 35.0,
                     "default crf=16 PSNR too low");
      check::require(def_back.audio.empty(), "clip written without sound must have no audio track");

      const fs::path loss_mp4 = dir / "lossless-yuv444p.mp4";
      engine::write_clip(sout, loss_mp4, {0, "yuv444p"});
      check::require(probe_pix_fmt(loss_mp4) == "yuv444p", "custom write_clip must emit yuv444p");
      const engine::Clip loss_back = engine::read_clip(loss_mp4);
      const double loss_psnr = psnr(synth.data(), loss_back.frames.data(), synth.size());
      std::printf("synth encode: default=%s crf0/yuv444p PSNR=%.1f dB\n",
                  def_fmt.c_str(), loss_psnr);
      check::require(loss_back.count == sf && loss_psnr > 45.0, "crf=0 yuv444p PSNR too low");

      const struct {
        int w;
        int h;
        int mode;
      } png_cases[] = {{1, 1, 0}, {7, 5, 1}, {64, 48, 0}, {64, 48, 1}, {137, 93, 2}};
      for (const auto& c : png_cases) {
        std::vector<std::uint8_t> rgb(std::size_t(c.w) * c.h * 3);
        std::uint32_t rng = 0x12345678u ^ std::uint32_t(c.w * 131 + c.h * 17 + c.mode);
        for (int y = 0; y < c.h; ++y)
          for (int x = 0; x < c.w; ++x) {
            const std::size_t idx = (std::size_t(y) * c.w + x) * 3;
            if (c.mode == 0) {
              rgb[idx + 0] = 0x33;
              rgb[idx + 1] = 0x66;
              rgb[idx + 2] = 0x99;
            } else if (c.mode == 1) {
              rgb[idx + 0] = static_cast<std::uint8_t>((x * 7 + y * 3) & 0xff);
              rgb[idx + 1] = static_cast<std::uint8_t>((x * 2 + y * 11) & 0xff);
              rgb[idx + 2] = static_cast<std::uint8_t>((x * 5 ^ y * 9) & 0xff);
            } else {
              for (int ch = 0; ch < 3; ++ch) {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                rgb[idx + ch] = static_cast<std::uint8_t>(rng & 0xff);
              }
            }
          }
        tela_outputs pout{};
        pout.frames = rgb.data();
        pout.frame_count = 1;
        pout.width = c.w;
        pout.height = c.h;
        const fs::path png_path = dir / ("fast_" + std::to_string(c.w) + "x" + std::to_string(c.h) + "_" + std::to_string(c.mode) + ".png");
        engine::write_image(pout, png_path);
        const engine::Picture back_pic = engine::read_picture(png_path);
        check::require(back_pic.width == c.w && back_pic.height == c.h && back_pic.rgb == rgb,
                       "fast lossless PNG mismatch for " + png_path.filename().string());
      }

      const fs::path color_png = dir / "color.png";
      run_args({"ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x336699:s=64x48,format=rgb24",
                "-frames:v", "1", color_png.string()});
      const engine::Picture picture = engine::read_picture(color_png);
      bool is_exact = picture.width == 64 && picture.height == 48 && picture.rgb.size() == 64 * 48 * 3;
      for (std::size_t i = 0; is_exact && i < picture.rgb.size(); i += 3)
        is_exact = picture.rgb[i] == 0x33 && picture.rgb[i + 1] == 0x66 && picture.rgb[i + 2] == 0x99;
      check::require(is_exact, "a 64x48 picture of #336699 did not read back exact");

      const fs::path tone_wav = dir / "tone.wav";
      run_args({"ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
                "-ac", "1", tone_wav.string()});
      const engine::Pcm tone = engine::read_pcm(tone_wav);
      int crossings = 0;
      bool is_stereo = true;
      for (int i = 0; i < tone.count; ++i) {
        is_stereo = is_stereo && tone.samples[2 * i] == tone.samples[2 * i + 1];
        if (i && (tone.samples[2 * i - 2] < 0) != (tone.samples[2 * i] < 0)) ++crossings;
      }
      std::printf("tone: %d samples at %d Hz, %d zero crossings (%.1f Hz)\n",
                  tone.count, tone.rate, crossings, crossings / 2.0);
      check::require(std::abs(tone.count - 48000) <= 2 && tone.rate == 48000 && is_stereo &&
                         std::abs(crossings / 2.0 - 440) <= 2,
                     "the tone did not read back as 1 s of 440 Hz at 48 kHz, both channels equal");

      check::require(check::error_of([&] { engine::read_clip(dir / "missing.mp4"); }).find("missing.mp4") != std::string::npos,
                     "a missing file is not named");
      check::require(check::error_of([&] { engine::read_pcm(def_mp4); }).find("no audio") != std::string::npos,
                     "a file without sound is not refused as a sound");
      std::vector<std::uint8_t> odd_rgb(std::size_t(sf) * sh * 65 * 3, 128);
      tela_outputs odd_out{};
      odd_out.frames = odd_rgb.data(), odd_out.frame_count = sf, odd_out.width = 65, odd_out.height = sh;
      check::require(!check::error_of([&] { engine::write_clip(odd_out, dir / "odd.mp4"); }).empty(),
                     "an odd frame size was written as h264");
    }

    const fs::path data_root = check::data_root();
    const fs::path crush_mp4 = data_root.empty() ? fs::path{} : (data_root / "S1-01/input/crush-guide-3s.mp4");
    if (!crush_mp4.empty() && fs::exists(crush_mp4)) {
      const engine::Clip clip = engine::read_clip(crush_mp4);
      std::printf("clip: %d frames of %dx%d, %d sound samples at %d Hz (%.4f s)\n",
                  clip.count, clip.width, clip.height, clip.audio_samples, clip.audio_rate,
                  double(clip.audio_samples) / clip.audio_rate);
      check::require(clip.count == 74 && clip.width == 720 && clip.height == 1280,
                     "the crush clip is 74 frames of 720x1280");
      check::require(clip.audio_rate == 48000 && std::abs(double(clip.audio_samples) / clip.audio_rate - 3.0933) < 0.01,
                     "the crush clip's sound is 3.0933 s at 48 kHz");
      check::require(clip.frames.size() == std::size_t(74) * 720 * 1280 * 3 &&
                         clip.audio.size() == std::size_t(clip.audio_samples) * 2,
                     "the buffers do not match the counts");

      for (const char* name : {"crush", "aqm"}) {
        const fs::path ref_rgb = data_root / (std::string("r3sound/") + name + "-cv2.rgb");
        if (!fs::exists(ref_rgb)) continue;
        const engine::Clip ours =
            name == std::string("crush") ? clip : engine::read_clip(data_root / (std::string("S1-01/input/") + name + "-guide-3s.mp4"));
        std::ifstream in(ref_rgb, std::ios::binary);
        const std::vector<char> theirs((std::istreambuf_iterator<char>(in)), {});
        const bool is_same = theirs.size() == ours.frames.size() && std::memcmp(theirs.data(), ours.frames.data(), theirs.size()) == 0;
        std::printf("%s: %d frames, %zu bytes%s OpenCV's\n", name, ours.count, theirs.size(), is_same ? " equal" : " differ from");
        check::require(is_same, std::string(name) + ": the decoded frames differ from OpenCV's (sizes " +
                                    std::to_string(ours.frames.size()) + " and " + std::to_string(theirs.size()) + ")");
      }

      const std::size_t frame_bytes = std::size_t(clip.width) * clip.height * 3;
      tela_outputs out{};
      out.frames = clip.frames.data(), out.frame_count = 73, out.width = clip.width, out.height = clip.height;
      out.audio = clip.audio.data(), out.audio_samples = clip.audio_samples, out.audio_rate = clip.audio_rate;
      const fs::path mp4 = dir / "roundtrip.mp4";
      engine::write_clip(out, mp4);
      check::require(!fs::exists(fs::path(mp4).concat(".f32")), "the sound's temporary file was left behind");
      const engine::Clip back = engine::read_clip(mp4);
      double worst = 1e9, total = 0;
      for (int i = 0; i < 73; ++i) {
        const double p = psnr(clip.frames.data() + i * frame_bytes, back.frames.data() + i * frame_bytes, frame_bytes);
        worst = std::min(worst, p), total += p;
      }
      const double sound_ratio = rms(back.audio.data(), back.audio.size()) / rms(clip.audio.data(), clip.audio.size());
      std::printf("mp4: %d frames, PSNR mean %.1f dB worst %.1f dB; sound %d samples, rms ratio %.3f\n",
                  back.count, total / 73, worst, back.audio_samples, sound_ratio);
      check::require(back.count == 73 && back.width == clip.width && back.height == clip.height,
                     "the mp4 reads back as another clip");
      check::require(worst > 30.0, "an mp4 frame is " + std::to_string(worst) + " dB from the original");
      check::require(std::abs(back.audio_samples - clip.audio_samples) < 4800 && back.audio_rate == clip.audio_rate &&
                         std::abs(sound_ratio - 1) < 0.1,
                     "the sound changed in the mp4");
      out.audio_samples = 0;
      engine::write_clip(out, dir / "silent.mp4");
      check::require(engine::read_clip(dir / "silent.mp4").audio.empty(), "a clip written without sound has a track");
    }

    {
      constexpr int w = 64, h = 64, frames = 12, rate = 32000;
      const int samples = int(std::llround(double(frames) / 24.0 * rate));
      std::vector<std::uint8_t> rgb(std::size_t(frames) * w * h * 3);
      for (int f = 0; f < frames; ++f)
        for (int y = 0; y < h; ++y)
          for (int x = 0; x < w; ++x) {
            const std::size_t off = (std::size_t(f) * w * h + std::size_t(y) * w + x) * 3;
            rgb[off] = static_cast<std::uint8_t>((x * 3 + f * 17) & 0xFF);
            rgb[off + 1] = static_cast<std::uint8_t>((y * 3 + f * 9) & 0xFF);
            rgb[off + 2] = static_cast<std::uint8_t>(((x + y) * 2) & 0xFF);
          }
      tela_outputs src_out{};
      src_out.frames = rgb.data(), src_out.frame_count = frames, src_out.width = w, src_out.height = h;
      const fs::path src_mp4 = dir / "v2a_src.mp4";
      engine::write_clip(src_out, src_mp4);

      std::vector<float> sine(std::size_t(samples) * 2);
      for (int i = 0; i < samples; ++i) {
        const float v = 0.25f * std::sin(2.f * 3.14159265f * 440.f * float(i) / float(rate));
        sine[2 * std::size_t(i)] = v;
        sine[2 * std::size_t(i) + 1] = -v;
      }

      const fs::path remuxed_mp4 = dir / "v2a_remux.mp4";
      engine::remux_video_with_audio(src_mp4, sine.data(), samples, rate, remuxed_mp4);
      check::require(!fs::exists(fs::path(remuxed_mp4).concat(".f32")), "remux left behind temp .f32");
      const engine::Clip orig = engine::read_clip(src_mp4);
      const engine::Clip back = engine::read_clip(remuxed_mp4);
      check::require(back.count == orig.count && back.width == orig.width && back.height == orig.height,
                     "remuxed mp4 preserves exact video dimensions and frame count");
      check::require(back.frames == orig.frames, "lossless -c:v copy remux preserves identical decoded video frames");
      check::require(back.audio_samples > 0 && rms(back.audio.data(), back.audio.size()) > 0.05,
                     "remuxed mp4 carries non-silent generated audio track");

      const fs::path audio_wav = dir / "v2a_only.wav";
      engine::remux_video_with_audio({}, sine.data(), samples, rate, audio_wav);
      check::require(fs::exists(audio_wav) && fs::file_size(audio_wav) > 1024,
                     "audio-only remux writes standalone wav without source video");
      const engine::Pcm wav_back = engine::read_pcm(audio_wav);
      check::require(wav_back.count > 0 && rms(wav_back.samples.data(), wav_back.samples.size()) > 0.05,
                     "standalone wav reads back with matching non-silent audio");
    }
  });
}
