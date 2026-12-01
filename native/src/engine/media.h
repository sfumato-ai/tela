// Media files in and out through ffmpeg/ffprobe subprocesses on PATH: reads mp4/png/wav into raw inputs and writes
// rendered frames and sound to mp4 or png/jpg/webp.
#pragma once

#include "h3/engine.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace h3::engine {

// The frames the reference loader (VideoHelperSuite, OpenCV) gives at 24 fps and, when the file has a sound track, the
// sound at the file's own rate, stereo: the audio VAE's resample to 32 kHz belongs to the encoder, which runs it once.
struct Clip {
  std::vector<std::uint8_t> frames;  // RGB24 [count, height, width]
  int count = 0, width = 0, height = 0;
  std::vector<float> audio;          // PCM [audio_samples, 2]; empty without a sound track
  int audio_samples = 0, audio_rate = 0;
};
struct Picture {
  std::vector<std::uint8_t> rgb;  // RGB24 [height, width]
  int width = 0, height = 0;
};
struct Pcm {
  std::vector<float> samples;  // [count, 2] at the file's rate
  int count = 0, rate = 0;
};

Clip read_clip(const std::filesystem::path& video, int max_frames = 0);
Picture read_picture(const std::filesystem::path& image);
// A wav, or any file with audio, as stereo at its own rate; throws when it holds none.
Pcm read_pcm(const std::filesystem::path& file);
// An h3_outputs' frames and sound as an h264 + aac mp4 at 24 fps; audio_samples 0 writes no sound.
void write_clip(const h3_outputs& outputs, const std::filesystem::path& mp4);
// Frame 0 of an h3_outputs as PNG (.png), JPEG (.jpg/.jpeg), or WebP (.webp) via ffmpeg.
void write_image(const h3_outputs& outputs, const std::filesystem::path& image);

}  // namespace h3::engine
