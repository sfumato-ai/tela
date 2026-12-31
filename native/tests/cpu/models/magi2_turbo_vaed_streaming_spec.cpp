#include "common/test_support.h"
#include "models/magi2/turbo_vaed_plan.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <type_traits>
#include <vector>

static_assert(std::is_trivially_copyable_v<tela::magi2::DecodeChunk>);

namespace {

namespace m2 = tela::magi2;

void test_chunk_partition_and_bounds() {
  struct ChunkConfig {
    int first = 7;
    int step = 7;
    int ratio = 4;
  };
  const std::array<ChunkConfig, 5> configs = {{
      {7, 7, 4},
      {2, 2, 4},
      {7, 3, 4},
      {3, 7, 4},
      {1, 1, 4},
  }};
  const std::array<int, 11> lat_ts = {1, 2, 5, 7, 8, 9, 14, 15, 17, 33, 65};

  for (const ChunkConfig& config : configs) {
    const int max_keep = m2::turbo_vaed_max_keep_frames(config.first, config.step, config.ratio);
    const int lat_t_probe = config.first + config.step + 1;
    const auto probe_chunks = m2::plan_turbo_vaed_chunks(lat_t_probe, config.first, config.step, config.ratio);
    check::require(probe_chunks.size() >= 2u, "probe must cover both is_first and mid chunks");
    check::require(probe_chunks[0].is_first && !probe_chunks[1].is_first, "probe chunk 0 first, chunk 1 mid");

    int probe_max_keep = 0;
    int probe_max_z = 0;
    int probe_max_raw = 0;
    for (const m2::TurboVAEDChunkPlan& cp : probe_chunks) {
      probe_max_keep = std::max(probe_max_keep, cp.keep_frames);
      probe_max_z = std::max(probe_max_z, cp.z_len);
      const int raw = cp.is_first ? (1 + (cp.z_len - 1) * config.ratio) : (cp.z_len * config.ratio);
      probe_max_raw = std::max(probe_max_raw, raw);
    }
    check::require(probe_max_keep == max_keep, "probe max_keep must match turbo_vaed_max_keep_frames");

    for (int lat_t : lat_ts) {
      const int total_out = m2::turbo_vaed_output_frames(lat_t, config.ratio);
      const auto chunks = m2::plan_turbo_vaed_chunks(lat_t, config.first, config.step, config.ratio);
      check::require(!chunks.empty(), "chunks must be non-empty");

      int covered = 0;
      for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
        const m2::TurboVAEDChunkPlan& cp = chunks[ci];
        check::require(cp.is_first == (ci == 0u), "only chunk 0 has is_first=true");
        check::require(cp.trim_front == (ci == 0u ? 0 : config.ratio), "trim_front invariant");
        check::require(cp.out_frame_off == covered, "contiguous chunk out_frame_off");
        check::require(cp.keep_frames > 0 && cp.keep_frames <= max_keep, "keep_frames within max_keep bound");
        check::require(cp.z_len <= probe_max_z, "z_len bounded by streaming probe");
        const int raw = cp.is_first ? (1 + (cp.z_len - 1) * config.ratio) : (cp.z_len * config.ratio);
        check::require(raw <= probe_max_raw, "raw_out_t bounded by streaming probe");
        check::require(cp.trim_front + cp.keep_frames <= raw, "trimmed keep fits within raw chunk output");
        covered += cp.keep_frames;
      }
      check::require(covered == total_out, "chunk keep_frames must partition [0, output_frames)");
    }
  }

  check::require(m2::turbo_vaed_output_frames(0) == 0, "output_frames(0) == 0");
  check::require(m2::turbo_vaed_output_frames(-1) == 0, "output_frames(-1) == 0");
  check::require(m2::turbo_vaed_max_keep_frames(0, 7, 4) == 0, "max_keep(first=0) == 0");
  check::require(m2::turbo_vaed_max_keep_frames(7, 0, 4) == 0, "max_keep(step=0) == 0");
  check::require(m2::turbo_vaed_max_keep_frames(7, 7, 0) == 0, "max_keep(ratio=0) == 0");
  check::require(!check::error_of([] { (void)m2::plan_turbo_vaed_chunks(0, 7, 7, 4); }).empty(),
                 "lat_t=0 must throw");
  check::require(!check::error_of([] { (void)m2::plan_turbo_vaed_chunks(5, 0, 7, 4); }).empty(),
                 "first=0 must throw");
  check::require(!check::error_of([] { (void)m2::plan_turbo_vaed_chunks(5, 7, 0, 4); }).empty(),
                 "step=0 must throw");
  check::require(!check::error_of([] { (void)m2::plan_turbo_vaed_chunks(5, 7, 7, 0); }).empty(),
                 "ratio=0 must throw");
  std::printf("PASS magi2_turbo_vaed_streaming_spec: DecodeChunk + partition-of-unity + O(1) probe bounds ok\n");
}

void test_sidecar_json_deterministic_sort() {
  namespace fs = std::filesystem;
  const check::ScratchDir tmp("turbo_vaed_sidecar_sort");
  auto touch = [&](const char* name) {
    std::ofstream ofs(tmp.dir / name);
    ofs << "{}";
  };
  touch("config.json");
  touch("TurboV3_z.json");
  touch("TurboV3_a.json");
  touch("TurboV3_m.json");
  const fs::path ckpt = tmp.dir / "model.safetensors";
  touch("model.safetensors");

  const fs::path picked = m2::find_turbo_sidecar_json(ckpt);
  check::require(picked.filename() == "TurboV3_a.json",
                 "find_turbo_sidecar_json must deterministically pick lexicographically first TurboV3*.json");
  check::require(m2::find_turbo_sidecar_json(tmp.dir).filename() == "TurboV3_a.json",
                 "find_turbo_sidecar_json accepts directory path directly");

  fs::remove(tmp.dir / "TurboV3_a.json");
  fs::remove(tmp.dir / "TurboV3_m.json");
  fs::remove(tmp.dir / "TurboV3_z.json");
  check::require(m2::find_turbo_sidecar_json(ckpt).filename() == "config.json",
                 "find_turbo_sidecar_json falls back to config.json when no TurboV3*.json exists");

  fs::remove(tmp.dir / "config.json");
  check::require(m2::find_turbo_sidecar_json(ckpt).empty(),
                 "find_turbo_sidecar_json returns empty path when directory has no sidecar");
  check::require(m2::find_turbo_sidecar_json(fs::path{}).empty(),
                 "find_turbo_sidecar_json returns empty path for empty input");
  std::printf("PASS magi2_turbo_vaed_streaming_spec: deterministic TurboV3*.json sidecar sort ok\n");
}

}  // namespace

int main() {
  return check::run("magi2_turbo_vaed_streaming_spec", [] {
    test_chunk_partition_and_bounds();
    test_sidecar_json_deterministic_sort();
  });
}
