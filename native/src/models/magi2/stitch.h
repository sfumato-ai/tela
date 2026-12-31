#pragma once

#include <span>
#include <vector>

namespace tela::models::magi2 {

inline constexpr int k_max_stitch_segments = 256;

struct LatentSegment {
  int video_channels = 0;
  int t = 0;
  int h = 0;
  int w = 0;
  int audio_channels = 0;
  int audio_t = 0;
  std::vector<float> video;
  std::vector<float> audio;
};

struct StitchedLatents {
  LatentSegment data;
  std::vector<int> video_overlaps;
};

StitchedLatents stitch_segments(std::span<const LatentSegment> segments, std::span<const int> join_overlaps,
                                double fps);

}  // namespace tela::models::magi2
