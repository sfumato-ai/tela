#include "common/test_support.h"

#include "core/capacity_host.h"
#include "core/os.h"
#include "core/perf.h"
#include "models/seedvr2/latents.h"
#include "models/seedvr2/window.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <tuple>
#include <vector>

namespace {

namespace fs = std::filesystem;
using check::error_of;
using check::require;
using check::TempDir;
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

void test_round_half_to_even() {
  const int saved = std::fegetround();
  std::fesetround(FE_UPWARD);
  require(round_half_to_even(0.5) == 0, "0.5 -> 0 even under FE_UPWARD");
  require(round_half_to_even(1.5) == 2, "1.5 -> 2");
  require(round_half_to_even(2.5) == 2, "2.5 -> 2");
  require(round_half_to_even(3.5) == 4, "3.5 -> 4");
  require(round_half_to_even(4.5) == 4, "4.5 -> 4");
  std::fesetround(saved);
}

void test_padding_and_chunks() {
  require(pad_spatial_dims(720, 1280) == std::pair<int, int>(720, 1280), "720x1280 exact");
  require(pad_spatial_dims(721, 1281) == std::pair<int, int>(736, 1296), "721x1281 padded to 16");
  require(pad_temporal_frames(1) == 1, "T=1 stays 1");
  require(pad_temporal_frames(2) == 5, "T=2 -> 5");
  require(pad_temporal_frames(4) == 5, "T=4 -> 5");
  require(pad_temporal_frames(5) == 5, "T=5 -> 5");
  require(pad_temporal_frames(6) == 9, "T=6 -> 9");
  require(pad_temporal_frames(73) == 73, "T=73 -> 73");

  int eff_ov = -1;
  const auto single = make_temporal_chunks(6, 21, 2, eff_ov);
  require(single.size() == 1 && single[0] == TemporalChunk{0, 6} && eff_ov == 0, "fits in 1 chunk");

  const auto multi = make_temporal_chunks(19, 21, 2, eff_ov);
  require(eff_ov == 2 && multi.size() == 5, "19 latents with batch=21 (chunk=6), ov=2 -> step=4 -> 5 chunks");
  require(multi[0] == TemporalChunk{0, 6}, "chunk 0");
  require(multi[1] == TemporalChunk{4, 6}, "chunk 1");
  require(multi[2] == TemporalChunk{8, 6}, "chunk 2");
  require(multi[3] == TemporalChunk{12, 6}, "chunk 3");
  require(multi[4] == TemporalChunk{16, 3}, "runt final chunk 4");

  const auto w1 = hann_crossfade_weights(1);
  require(w1.size() == 1 && std::abs(w1[0] - 1.0f) < 1e-6f, "fade=1 -> [1.0]");
  const auto w4 = hann_crossfade_weights(4);
  require(w4.size() == 4 && std::abs(w4[0] - 1.0f) < 1e-6f && std::abs(w4[1] - 1.0f) < 1e-6f &&
              std::abs(w4[2] - 0.0f) < 1e-6f && std::abs(w4[3] - 0.0f) < 1e-6f,
          "fade=4 middle-third shoulders");
  const auto w7 = hann_crossfade_weights(7);
  require(std::abs(w7[0] - 1.0f) < 1e-6f && std::abs(w7[3] - 0.5f) < 1e-5f && std::abs(w7[6] - 0.0f) < 1e-6f,
          "fade=7 symmetric midpoint");

  for (int fade : {1, 2, 3, 4, 5, 8}) {
    const auto dw = decode_crossfade_weights(fade);
    require(static_cast<int>(dw.size()) == fade, "decode_crossfade_weights length");
    for (int i = 0; i < fade; ++i) {
      require(dw[static_cast<std::size_t>(i)] > 0.0f && dw[static_cast<std::size_t>(i)] < 1.0f,
              "decode_crossfade_weights interior range");
      const float sym = dw[static_cast<std::size_t>(i)] + dw[static_cast<std::size_t>(fade - 1 - i)];
      require(std::abs(sym - 1.0f) < 1e-5f, "decode_crossfade_weights symmetric");
      if (i > 0) require(dw[static_cast<std::size_t>(i)] < dw[static_cast<std::size_t>(i - 1)], "strictly decreasing");
    }
  }
}

void test_windows_and_extreme_aspect() {
  {
    const auto even = make_windows(19, 45, 80, false);
    require(even.size() == 36, "720p even window count == 36");
    const auto plan = build_window_plan(19, 45, 80, 58, false);
    require(plan.num_windows == 36, "plan num_windows");
    require(plan.total_rows == 19 * 45 * 80 + 36 * 58, "plan total_rows");
    require(plan.cu_seqlens.front() == 0 && plan.cu_seqlens.back() == plan.total_rows, "cu_seqlens bounds");
    for (int v : plan.vid_scatter_src) require(v >= 0 && v < plan.total_rows, "bijective vid scatter");
  }
  {
    const auto odd = make_windows(19, 45, 80, true);
    const auto plan = build_window_plan(19, 45, 80, 58, true);
    int sum_tok = 0;
    for (const auto& ws : odd) sum_tok += ws.tokens();
    require(sum_tok == 19 * 45 * 80, "shifted windows partition all video tokens");
    for (int v : plan.vid_scatter_src) require(v >= 0 && v < plan.total_rows, "shifted bijective scatter");
  }
  for (auto [t, h, w] : std::vector<std::tuple<int, int, int>>{{1, 1, 1}, {1, 1, 200}, {1, 200, 1}, {5, 2, 180}}) {
    for (bool shifted : {false, true}) {
      const auto wins = make_windows(t, h, w, shifted);
      require(!wins.empty(), "extreme aspect windows non-empty");
      int covered = 0;
      for (const auto& ws : wins) {
        require(ws.ft() > 0 && ws.fh() > 0 && ws.fw() > 0, "positive window dims");
        covered += ws.tokens();
      }
      require(covered == t * h * w, "extreme aspect exact partition");
    }
  }
}

void test_decode_window_planner_bounds_and_coverage() {
  constexpr std::size_t k_mib = std::size_t(1) << 20;
  constexpr std::size_t k_gib = std::size_t(1) << 30;
  const int frame_counts[] = {1, 2, 4, 5, 6, 9, 17, 18, 21, 90, 720, 1800, 10000};
  const std::pair<int, int> resolutions[] = {{720, 1280}, {1472, 2624}, {2160, 3840}, {4320, 7680}};
  const std::size_t headrooms[] = {0, 1 * k_mib, 64 * k_mib, 512 * k_mib, 2 * k_gib, 8 * k_gib, 64 * k_gib};

  for (int t_in : frame_counts) {
    const int t_pad = pad_temporal_frames(t_in);
    const int t_lat = (t_pad - 1) / 4 + 1;
    for (const auto& [h, w] : resolutions) {
      const auto [h_pad, w_pad] = pad_spatial_dims(h, w, 16);
      for (std::size_t headroom : headrooms) {
        const StreamBudgetPlan budget = plan_stream_budget(StreamBudgetInput{
            .t_lat = t_lat,
            .t_out = t_in,
            .h_pad = h_pad,
            .w_pad = w_pad,
            .target_h = h,
            .target_w = w,
            .out_h = h,
            .out_w = w,
            .channels = k_latent_channels,
            .headroom_bytes = headroom,
            .is_tiled_decode = true,
            .is_streamed_sink = true,
        });
        require(budget.decode_win_lat >= 1, "decode_win_lat positive");
        if (t_lat > budget.decode_win_lat) {
          require(budget.decode_win_lat >= 3, "multi-window enforces win_lat >= 3");
          require(budget.decode_overlap_lat <= budget.decode_win_lat - 1, "step >= 1 always");
        }
        const std::vector<DecodeWindow> wins = plan_decode_windows(t_lat, t_in, budget.decode_win_lat);
        require(!wins.empty(), "windows non-empty");
        int next_g = 0;
        for (std::size_t i = 0; i < wins.size(); ++i) {
          const DecodeWindow& dw = wins[i];
          require(dw.lat_start >= 0 && dw.lat_count > 0 && dw.lat_start + dw.lat_count <= t_lat, "lat bounds");
          const int win_pix = 4 * (dw.lat_count - 1) + 1;
          require(dw.drop_head_pix >= 0 && dw.fade_pix >= 0 && dw.emit_pix_count >= 0 && dw.tail_pix_count >= 0,
                  "non-negative pixel counts");
          require(dw.drop_head_pix + dw.emit_pix_count + dw.tail_pix_count <= win_pix, "local window bounds");
          require(dw.emit_pix_start == 4 * dw.lat_start + dw.drop_head_pix, "global pixel alignment");
          require(dw.emit_pix_start == next_g, "contiguous emission without gaps or overlaps");
          require(dw.emit_pix_start + dw.emit_pix_count <= t_in, "never emits >= t_out");
          if (i > 0) {
            require(dw.lat_start > wins[i - 1].lat_start, "strictly advancing step >= 1");
            require(dw.fade_pix == wins[i - 1].tail_pix_count, "fade matches previous tail");
          } else {
            require(dw.fade_pix == 0 && dw.drop_head_pix == 0, "first window has no head drop or fade");
          }
          next_g += dw.emit_pix_count;
        }
        require(next_g == t_in, "exact 1x coverage of [0, t_out)");
        require(wins.back().tail_pix_count == 0, "final window has zero tail");
      }
    }
  }

  require(!error_of([] { (void)plan_decode_windows(10, 37, 2); }).empty(), "win_lat < 3 multi-window must fail fast");
  require(!error_of([] { (void)plan_decode_windows(3, 15, 3); }).empty(), "t_out > 4*(t_lat-1)+1 must fail fast");
}

void test_stream_budget_ssot_and_ram_budget_cap() {
  constexpr std::size_t k_mib = std::size_t(1) << 20;
  constexpr std::size_t k_gib = std::size_t(1) << 30;

  const StreamBudgetPlan ws64 = plan_stream_budget(StreamBudgetInput{
      .t_lat = 24,
      .t_out = 90,
      .h_pad = 1472,
      .w_pad = 2624,
      .target_h = 1472,
      .target_w = 2624,
      .out_h = 1472,
      .out_w = 2624,
      .channels = k_latent_channels,
      .headroom_bytes = 50 * k_gib,
      .is_tiled_decode = true,
      .is_streamed_sink = true,
  });
  require(ws64.decode_win_lat == 24 && ws64.decode_overlap_lat == 0, "64 GB workstation decodes 90f in 1 window");
  const std::size_t two_stores_90f = std::size_t(2) * 24 * 16 * (1472 / 8) * (2624 / 8) * sizeof(float);
  require(ws64.latent_ram_budget_bytes >= two_stores_90f, "64 GB workstation keeps 90f latents in RAM (0 spill)");

  for (std::size_t cap_bytes : {512 * k_mib, 2 * k_gib, 8 * k_gib}) {
    const os::ScopedRamBudget ram_cap(cap_bytes);
    const os::HostCapacity cap = cuda::refresh_host_capacity();
    const std::size_t reserve_base =
        cap.budget_cap_bytes > 0 ? std::min(cap.memory.total_bytes, cap.budget_cap_bytes) : cap.memory.total_bytes;
    const std::size_t headroom =
        admission::available_ram_above_floor(&cuda::memory_ledger(), cap.memory, os::host_reserve_bytes(reserve_base));

    std::size_t peak_720 = 0;
    for (int t_out : {720, 1800, 10000}) {
      const int t_lat = (pad_temporal_frames(t_out) - 1) / 4 + 1;
      const StreamBudgetPlan plan = plan_stream_budget(StreamBudgetInput{
          .t_lat = t_lat,
          .t_out = t_out,
          .h_pad = 1472,
          .w_pad = 2624,
          .target_h = 1472,
          .target_w = 2624,
          .out_h = 1472,
          .out_w = 2624,
          .channels = k_latent_channels,
          .headroom_bytes = headroom,
          .is_tiled_decode = true,
          .is_streamed_sink = true,
      });
      if (t_out == 720) peak_720 = plan.peak_host_bytes;
      require(plan.peak_host_bytes == peak_720,
              "streamed peak_host_bytes must stay strictly flat across 720f..10000f");
    }
  }

  const int host_capped = plan_auto_batch_frames(200, 184, 328, 3072, 96 * k_gib, 256 * k_mib);
  require(host_capped > 0 && (host_capped - 1) % 4 == 0, "plan_auto_batch_frames caps on 96 GB VRAM + tight host RAM");
  const int chunk_lat = (host_capped - 1) / 4 + 1;
  const std::size_t chunk_host_bytes = std::size_t(2) * chunk_lat * 16 * 184 * 328 * sizeof(float);
  require(chunk_host_bytes <= 256 * k_mib, "auto batch host buffers fit within host_chunk_budget_bytes");
}

void test_latent_store_atomic_migration_and_unlink() {
  TempDir td("seedvr2_latents");
  constexpr int C = 16, H = 8, W = 8;
  constexpr std::size_t frame_elems = std::size_t(C) * H * W;
  constexpr std::size_t frame_bytes = frame_elems * sizeof(float);
  constexpr int total_frames = 9;

  std::vector<std::vector<float>> golden(total_frames, std::vector<float>(frame_elems));
  for (int f = 0; f < total_frames; ++f) {
    for (std::size_t i = 0; i < frame_elems; ++i) {
      golden[static_cast<std::size_t>(f)][i] = static_cast<float>(f * 1000 + int(i % 97)) * 0.01f;
    }
  }

  {
    perf::RunScope perf_scope;
    const fs::path spill_dir = td.dir / "mid_migrate";
    LatentStore store(C, H, W, frame_bytes * 4, spill_dir);
    for (int f = 0; f < 4; ++f) {
      store.append_frame_chw(golden[static_cast<std::size_t>(f)].data());
      require(!store.is_spilled(), "frames 0..3 stay in RAM");
    }
    require(perf::state().snapshot().note_count("seedvr2_latent_spilled") == 0, "no spill note while in RAM");

    store.append_frame_chw(golden[4].data());
    require(store.is_spilled() && store.ram_bytes() == 0 && store.spill_bytes() == 5 * frame_bytes,
            "frame 4 triggers atomic RAM->spill migration");
    require(perf::state().snapshot().note_count("seedvr2_latent_spilled") == 1, "spill note emitted once");

    for (int f = 5; f < total_frames; ++f) store.append_frame_chw(golden[static_cast<std::size_t>(f)].data());
    require(perf::state().snapshot().note_count("seedvr2_latent_spilled") == 1, "spill note latched once");

    std::vector<float> chunk(std::size_t(C) * 5 * H * W);
    store.read_chunk_cthw(2, 5, chunk.data());
    for (int fi = 0; fi < 5; ++fi) {
      const auto& ref = golden[static_cast<std::size_t>(2 + fi)];
      for (int c = 0; c < C; ++c) {
        const float* got = chunk.data() + (std::size_t(c) * 5 + fi) * (H * W);
        const float* exp = ref.data() + std::size_t(c) * (H * W);
        require(std::memcmp(got, exp, std::size_t(H) * W * sizeof(float)) == 0, "chunk straddling migration bit-exact");
      }
    }

    require(!error_of([&] { store.read_chunk_cthw(-1, 1, chunk.data()); }).empty(), "negative lat_start throws");
    require(!error_of([&] { store.read_chunk_cthw(total_frames, 1, chunk.data()); }).empty(), "OOB lat_start throws");
    require(!error_of([&] { store.read_chunk_cthw(7, 3, chunk.data()); }).empty(), "OOB lat_count throws");

    LatentStore moved = std::move(store);
    require(store.frame_count() == 0 && moved.frame_count() == total_frames, "move transfers ownership cleanly");
    std::vector<float> one(frame_elems);
    moved.read_frame_chw(8, one.data());
    require(std::memcmp(one.data(), golden[8].data(), frame_bytes) == 0, "moved store readable");
    moved.clear();
    require(count_entries(spill_dir) == 0, "clear unlinks all spill files cleanly");
  }

  {
    perf::RunScope perf_scope;
    const fs::path spill_zero = td.dir / "zero_cap";
    LatentStore store(C, H, W, 0, spill_zero);
    store.append_frame_chw(golden[0].data());
    require(store.is_spilled() && store.ram_bytes() == 0, "ram_cap == 0 spills immediately");
    require(perf::state().snapshot().note_count("seedvr2_latent_spilled") == 1, "zero-cap spill note emitted once");
    store.clear();
    require(count_entries(spill_zero) == 0, "zero-cap spill cleaned up");
  }

  {
    const fs::path file_blocker = td.dir / "not_a_dir";
    std::FILE* fp = os::open_file_write(file_blocker);
    require(fp != nullptr, "create blocker file");
    std::fclose(fp);

    LatentStore store(C, H, W, frame_bytes * 2, file_blocker);
    store.append_frame_chw(golden[0].data());
    store.append_frame_chw(golden[1].data());
    require(!error_of([&] { store.append_frame_chw(golden[2].data()); }).empty(),
            "failed spill migration must throw");
    require(!store.is_spilled() && store.frame_count() == 2, "failed migration leaves RAM state intact");
    std::vector<float> check_f0(frame_elems), check_f1(frame_elems);
    store.read_frame_chw(0, check_f0.data());
    store.read_frame_chw(1, check_f1.data());
    require(std::memcmp(check_f0.data(), golden[0].data(), frame_bytes) == 0 &&
                std::memcmp(check_f1.data(), golden[1].data(), frame_bytes) == 0,
            "existing RAM frames 100% preserved after failed migration");
  }
}

void test_overlap_tail_heavy_overlap() {
  constexpr int C = 4, H = 3, W = 5;
  constexpr std::size_t hw = std::size_t(H) * W;
  constexpr std::size_t frame_elems = std::size_t(C) * hw;

  struct Case {
    int t_lat;
    int batch_frames;
    int overlap;
  };
  const Case cases[] = {
      {10, 13, 0},
      {10, 13, 1},
      {10, 13, 2},
      {10, 13, 3},
      {19, 21, 2},
      {19, 21, 4},
      {6, 21, 2},
  };

  for (const Case& tc : cases) {
    int eff_ov = 0;
    const std::vector<TemporalChunk> chunks = make_temporal_chunks(tc.t_lat, tc.batch_frames, tc.overlap, eff_ov);

    std::vector<float> ref_merged(std::size_t(C) * tc.t_lat * hw, 0.0f);
    int ref_filled = 0;

    OverlapTail tail(C, H, W, eff_ov);
    std::vector<float> stream_merged(std::size_t(C) * tc.t_lat * hw, 0.0f);
    int emitted = 0;
    auto emit = [&](const float* frame_chw) {
      require(emitted < tc.t_lat, "OverlapTail emitted too many frames");
      for (int c = 0; c < C; ++c) {
        std::memcpy(stream_merged.data() + (std::size_t(c) * tc.t_lat + emitted) * hw,
                    frame_chw + std::size_t(c) * hw, hw * sizeof(float));
      }
      ++emitted;
    };

    for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
      const TemporalChunk& ch = chunks[ci];
      std::vector<float> chunk_cthw(std::size_t(C) * ch.len * hw);
      for (std::size_t i = 0; i < chunk_cthw.size(); ++i) {
        chunk_cthw[i] = std::sin(static_cast<float>(ci * 17 + i) * 0.13f);
      }

      if (ci == 0) {
        for (int c = 0; c < C; ++c) {
          std::memcpy(ref_merged.data() + std::size_t(c) * tc.t_lat * hw,
                      chunk_cthw.data() + std::size_t(c) * ch.len * hw, std::size_t(ch.len) * hw * sizeof(float));
        }
        ref_filled = ch.len;
      } else {
        const int fade = (eff_ov > 0) ? std::min(ref_filled - ch.start, ch.len) : 0;
        const std::vector<float> w_prev = hann_crossfade_weights(fade);
        for (int c = 0; c < C; ++c) {
          float* dst_c = ref_merged.data() + std::size_t(c) * tc.t_lat * hw;
          const float* src_c = chunk_cthw.data() + std::size_t(c) * ch.len * hw;
          for (int fi = 0; fi < fade; ++fi) {
            const float wp = w_prev[static_cast<std::size_t>(fi)];
            const float wn = 1.0f - wp;
            float* dm = dst_c + std::size_t(ch.start + fi) * hw;
            const float* sm = src_c + std::size_t(fi) * hw;
            for (std::size_t p = 0; p < hw; ++p) dm[p] = dm[p] * wp + sm[p] * wn;
          }
          if (ch.len > fade) {
            std::memcpy(dst_c + std::size_t(ch.start + fade) * hw, src_c + std::size_t(fade) * hw,
                        std::size_t(ch.len - fade) * hw * sizeof(float));
          }
        }
        ref_filled = ch.start + ch.len;
      }

      const int next_start = (ci + 1 < chunks.size()) ? chunks[ci + 1].start : (ch.start + ch.len);
      tail.push(ch, chunk_cthw.data(), next_start, emit);
      require(tail.buffered_frames() <= eff_ov, "OverlapTail retains <= eff_overlap frames");
    }
    tail.finish(emit);
    require(emitted == tc.t_lat && tail.buffered_frames() == 0, "OverlapTail emits exact t_lat frames");
    require(std::memcmp(stream_merged.data(), ref_merged.data(), ref_merged.size() * sizeof(float)) == 0,
            "OverlapTail bit-exact 0.0 diff vs full-array Hann merge");
  }

  OverlapTail bad_tail(C, H, W, 2);
  std::vector<float> dummy(frame_elems * 4, 1.0f);
  auto noop = [](const float*) {};
  bad_tail.push({0, 4}, dummy.data(), 2, noop);
  require(!error_of([&] { bad_tail.push({1, 4}, dummy.data(), 3, noop); }).empty(), "non-monotonic chunk throws");
  require(!error_of([&] { bad_tail.push({5, 4}, dummy.data(), 7, noop); }).empty(), "gapped chunk throws");
}

}

int main() {
  return check::run("seedvr2_window_and_chunk", [] {
    test_round_half_to_even();
    test_padding_and_chunks();
    test_windows_and_extreme_aspect();
    test_decode_window_planner_bounds_and_coverage();
    test_stream_budget_ssot_and_ram_budget_cap();
    test_latent_store_atomic_migration_and_unlink();
    test_overlap_tail_heavy_overlap();
  });
}
