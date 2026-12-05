// The ffmpeg media code on real files: the crush clip decodes to the frames and sound the reference loader gives, an
// mp4 written from them reads back as the same clip, and a picture and a tone made with known values come back with those
// values. Each failure the CLI can meet (no file, no sound track, an odd frame size) throws naming it.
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

using namespace h3;
namespace fs = std::filesystem;

namespace {

void run(const std::string& command) {
  check::require(std::system(command.c_str()) == 0, "failed: " + command);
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

struct EnvGuard {
  const char* name;
  std::string prev;
  bool had;
  explicit EnvGuard(const char* n) : name(n), prev(os::env_var(n)), had(!prev.empty()) {}
  ~EnvGuard() {
    if (had) os::set_env(name, prev.c_str());
    else os::unset_env(name);
  }
  EnvGuard(const EnvGuard&) = delete;
  EnvGuard& operator=(const EnvGuard&) = delete;
};

}  // namespace

int main() {
  return check::run("engine_media", [] {
    const fs::path dir = check::scratch("media");
    fs::create_directories(dir);

    {
      const engine::VideoEncodeOptions def{};
      check::require(def.crf == 16 && def.pix_fmt == "yuv420p", "default encode options are crf=16 yuv420p");

      {
        EnvGuard guard("TELA_CRF");
        os::unset_env("TELA_CRF");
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
      h3_outputs sout{};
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

      if (!has_tool("ffmpeg") || !has_tool("ffprobe")) {
        fs::remove_all(dir);
        throw check::Skip{"ffmpeg/ffprobe not on PATH"};
      }

      const fs::path def_mp4 = dir / "default-crf16.mp4";
      engine::write_clip(sout, def_mp4);
      const std::string def_fmt = probe_pix_fmt(def_mp4);
      check::require(def_fmt == "yuv420p", "default write_clip must emit yuv420p");
      const engine::Clip def_back = engine::read_clip(def_mp4);
      check::require(def_back.count == sf && def_back.width == sw && def_back.height == sh,
                     "default crf=16 clip shape mismatch");
      check::require(psnr(synth.data(), def_back.frames.data(), synth.size()) > 35.0,
                     "default crf=16 PSNR too low");

      const fs::path loss_mp4 = dir / "lossless-yuv444p.mp4";
      engine::write_clip(sout, loss_mp4, {0, "yuv444p"});
      check::require(probe_pix_fmt(loss_mp4) == "yuv444p", "custom write_clip must emit yuv444p");
      const engine::Clip loss_back = engine::read_clip(loss_mp4);
      const double loss_psnr = psnr(synth.data(), loss_back.frames.data(), synth.size());
      std::printf("synth encode: default=%s crf0/yuv444p PSNR=%.1f dB\n",
                  def_fmt.c_str(), loss_psnr);
      check::require(loss_back.count == sf && loss_psnr > 45.0, "crf=0 yuv444p PSNR too low");
    }

    // The crush clip: 93 frames at 30 fps become int(93 / 30 * 24) = 74 at 24 fps (the reference loader's count), 3.09 s of stereo sound at its own 48 kHz.
    const engine::Clip clip = engine::read_clip(check::data("S1-01/input/crush-guide-3s.mp4"));
    std::printf("clip: %d frames of %dx%d, %d sound samples at %d Hz (%.4f s)\n", clip.count, clip.width, clip.height, clip.audio_samples, clip.audio_rate, double(clip.audio_samples) / clip.audio_rate);
    check::require(clip.count == 74 && clip.width == 720 && clip.height == 1280, "the crush clip is 74 frames of 720x1280");
    check::require(clip.audio_rate == 48000 && std::abs(double(clip.audio_samples) / clip.audio_rate - 3.0933) < 0.01, "the crush clip's sound is 3.0933 s at 48 kHz");
    check::require(clip.frames.size() == std::size_t(74) * 720 * 1280 * 3 && clip.audio.size() == std::size_t(clip.audio_samples) * 2, "the buffers do not match the counts");

    // The reference loads the guide with OpenCV, which on a 30 fps clip repeats and skips source frames in its own
    // pattern. The dumps are OpenCV's frames through VideoHelperSuite's loop (tools/capture/cv2_frames.py); ours must be the
    // same bytes, on both clip shapes, so the guide the VAE sees is the reference's.
    for (const char* name : {"crush", "aqm"}) {
      const engine::Clip ours = name == std::string("crush") ? clip : engine::read_clip(check::data(std::string("S1-01/input/") + name + "-guide-3s.mp4"));
      std::ifstream in(check::data(std::string("r3sound/") + name + "-cv2.rgb"), std::ios::binary);
      const std::vector<char> theirs((std::istreambuf_iterator<char>(in)), {});
      bool is_same = theirs.size() == ours.frames.size() && std::memcmp(theirs.data(), ours.frames.data(), theirs.size()) == 0;
      std::printf("%s: %d frames, %zu bytes%s OpenCV's\n", name, ours.count, theirs.size(), is_same ? " equal" : " differ from");
      check::require(is_same, std::string(name) + ": the decoded frames differ from OpenCV's (sizes " + std::to_string(ours.frames.size()) + " and " + std::to_string(theirs.size()) + ")");
    }

    // Written as an mp4 and read back: the same frames within the codec's loss, the same sound.
    const std::size_t frame_bytes = std::size_t(clip.width) * clip.height * 3;
    h3_outputs out{};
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
    std::printf("mp4: %d frames, PSNR mean %.1f dB worst %.1f dB; sound %d samples, rms ratio %.3f\n", back.count, total / 73, worst, back.audio_samples, sound_ratio);
    check::require(back.count == 73 && back.width == clip.width && back.height == clip.height, "the mp4 reads back as another clip");
    // A re-encode of a compressed clip at crf 16 keeps every frame above 30 dB; a shifted frame, swapped channels or a wrong colour range fall far under it.
    check::require(worst > 30.0, "an mp4 frame is " + std::to_string(worst) + " dB from the original");
    check::require(std::abs(back.audio_samples - clip.audio_samples) < 4800 && back.audio_rate == clip.audio_rate && std::abs(sound_ratio - 1) < 0.1, "the sound changed in the mp4");
    // Without sound, no audio track is written.
    out.audio_samples = 0;
    engine::write_clip(out, dir / "silent.mp4");
    check::require(engine::read_clip(dir / "silent.mp4").audio.empty(), "a clip written without sound has a track");

    // A picture of one known colour comes back exact, and the size is the picture's.
    run("ffmpeg -v error -y -f lavfi -i 'color=c=0x336699:s=64x48,format=rgb24' -frames:v 1 '" + (dir / "color.png").string() + "'");
    const engine::Picture picture = engine::read_picture(dir / "color.png");
    bool is_exact = picture.width == 64 && picture.height == 48 && picture.rgb.size() == 64 * 48 * 3;
    for (std::size_t i = 0; is_exact && i < picture.rgb.size(); i += 3) is_exact = picture.rgb[i] == 0x33 && picture.rgb[i + 1] == 0x66 && picture.rgb[i + 2] == 0x99;
    check::require(is_exact, "a 64x48 picture of #336699 did not read back exact");

    // A 440 Hz mono tone at 48 kHz for one second stays at 48 kHz: 48000 stereo samples, both channels equal, and 440 cycles.
    run("ffmpeg -v error -y -f lavfi -i 'sine=frequency=440:sample_rate=48000:duration=1' -ac 1 '" + (dir / "tone.wav").string() + "'");
    const engine::Pcm tone = engine::read_pcm(dir / "tone.wav");
    int crossings = 0;
    bool is_stereo = true;
    for (int i = 0; i < tone.count; ++i) {
      is_stereo = is_stereo && tone.samples[2 * i] == tone.samples[2 * i + 1];
      if (i && (tone.samples[2 * i - 2] < 0) != (tone.samples[2 * i] < 0)) ++crossings;
    }
    std::printf("tone: %d samples at %d Hz, %d zero crossings (%.1f Hz)\n", tone.count, tone.rate, crossings, crossings / 2.0);
    check::require(std::abs(tone.count - 48000) <= 2 && tone.rate == 48000 && is_stereo && std::abs(crossings / 2.0 - 440) <= 2, "the tone did not read back as 1 s of 440 Hz at 48 kHz, both channels equal");

    // The CLI's failures.
    check::require(check::error_of([&] { engine::read_clip(dir / "missing.mp4"); }).find("missing.mp4") != std::string::npos, "a missing file is not named");
    run("ffmpeg -v error -y -i '" + mp4.string() + "' -an -c:v copy '" + (dir / "video-only.mp4").string() + "'");
    check::require(check::error_of([&] { engine::read_pcm(dir / "video-only.mp4"); }).find("no audio") != std::string::npos, "a file without sound is not refused as a sound");
    out.audio_samples = 0, out.width = 721;
    check::require(!check::error_of([&] { engine::write_clip(out, dir / "odd.mp4"); }).empty(), "an odd frame size was written as h264");
    fs::remove_all(dir);
  });
}
