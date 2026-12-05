// CPU unit test for native C++ CodecOPSD: bit-identical mask parity vs Python codecopsd_codec, VLM mapping,
// sparse pack/layout/Spark compatibility, and option parsing.
#include "check.h"
#include "engine/codecopsd.h"
#include "engine/options.h"
#include "engine/stages.h"
#include "layout/layout.h"
#include "plan/plan.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;
using namespace h3::engine;

namespace {

std::vector<std::uint8_t> read_bytes(const fs::path& p) {
  std::ifstream in(p, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot read " + p.string());
  const std::size_t n = std::size_t(in.tellg());
  in.seekg(0);
  std::vector<std::uint8_t> buf(n);
  in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(n));
  return buf;
}

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("FAIL: " + msg);
}

void test_options() {
  {
    const std::vector<std::string_view> args = {"ref-tokens=codec"};
    const Options o = parse(args);
    require(o.codec_opsd.is_enabled && o.codec_opsd.video_drop.has_value() && *o.codec_opsd.video_drop == 0.70f, "ref-tokens=codec");
    require(o.codec_opsd.is_vlm_drop, "default vlm_drop=true");
  }
  {
    const std::vector<std::string_view> args = {"ref-tokens=codec:0.5", "ref-vlm-drop=off", "lora=none"};
    const Options o = parse(args);
    require(o.codec_opsd.is_enabled && *o.codec_opsd.video_drop == 0.5f, "ref-tokens=codec:0.5");
    require(!o.codec_opsd.is_vlm_drop, "ref-vlm-drop=off");
    require(o.codec_opsd.lora.empty(), "lora=none");
  }
  {
    const std::vector<std::string_view> args = {"ref-tokens=codec:threshold"};
    const Options o = parse(args);
    require(o.codec_opsd.is_enabled && !o.codec_opsd.video_drop.has_value(), "ref-tokens=codec:threshold");
  }
  for (const std::string_view bad : {"ref-tokens=codec:1.5", "codec-opsd=on", "codec-opsd-vlm=off", "codec-opsd-lora=off"}) {
    const std::vector<std::string_view> arg = {bad};
    require(!check::error_of([&] { (void)parse(arg); }).empty(), std::string(bad) + " must throw");
  }
}

void test_sparse_pack_and_spark() {
  // Build a minimal synthetic Encoded (1 sheet 4x4 latent = 2x2 tokens, guide 7x4x4 = 7x2x2=28 tokens, 1 audio step)
  // and verify sparse pruning keeps exact RoPE coordinates, leaves target timestamps untouched, produces contiguous
  // [ref_video_begin, ref_video_end), and builds a valid Spark order.
  Encoded e;
  e.prompt.tags.assign(10, 1);
  e.prompt.states.resize(10 * model::text_dim);
  e.sheet = {std::vector<float>(24 * 1 * 4 * 4, 0.25f), 4, 4, {}};
  e.guide = {std::vector<float>(24 * 7 * 4 * 4, 0.5f), 7, 4, 4, {}};
  e.sound = {std::vector<float>(32 * 2 * 10, 0.1f), std::vector<float>(32 * 2 * 10, 0.1f), 10, 10};

  h3_inputs in{};
  in.guide_frames = 22;  // latent_frames(22) = 7
  in.guide_width = 64;
  in.guide_height = 64;
  in.guide_fps = 24.f;
  in.sheet_width = 64;
  in.sheet_height = 64;
  in.width = 64;
  in.height = 64;
  in.frames = 22;
  in.seed = 42;
  std::vector<float> dummy_audio(24000 * 2, 0.f);
  in.audio = dummy_audio.data();
  in.audio_samples = 24000;
  in.audio_rate = 24000;
  in.audio_channels = 2;

  PackSettings ps;
  ps.knots = {1.f, 0.5f, 0.f};

  const Geometry g = geometry(in, ps);
  // Adjust e sizes to match geometry(in, ps) exactly.
  const int sh = g.sheets[0].height / 16, sw = g.sheets[0].width / 16;
  const int gh = g.guide_height / 16, gw = g.guide_width / 16, gt = latent_frames(g.guide_frames);
  e.sheet = {std::vector<float>(std::size_t(24) * sh * sw, 0.25f), sh, sw, {}};
  e.guide = {std::vector<float>(std::size_t(24) * gt * gh * gw, 0.5f), gt, gh, gw, {}};
  e.sound = {std::vector<float>(std::size_t(32) * 2 * g.reference_t, 0.1f),
             std::vector<float>(std::size_t(32) * 2 * g.audio_t, 0.1f), g.reference_t, g.audio_t};

  const model::Request dense_req = pack(e, in, ps);

  // Now prune: keep odd sheet tokens and every 3rd guide token (prime count!).
  const int s_tok = (sh / 2) * (sw / 2);
  const int g_tok = gt * (gh / 2) * (gw / 2);
  e.sheet.keep.assign(s_tok, 0);
  int s_kept = 0;
  for (int i = 0; i < s_tok; ++i)
    if (i % 2 == 1 || i == 0) e.sheet.keep[i] = 1, ++s_kept;
  e.guide.keep.assign(g_tok, 0);
  int g_kept = 0;
  for (int i = 0; i < g_tok; ++i)
    if (i % 3 == 0) e.guide.keep[i] = 1, ++g_kept;

  const model::Request sparse_req = pack(e, in, ps);
  require(sparse_req.layout.rows == dense_req.layout.rows - (s_tok - s_kept) - (g_tok - g_kept), "sparse row count");
  require(sparse_req.layout.ref_video_end - sparse_req.layout.ref_video_begin == s_kept + g_kept,
          "contiguous ref_video span");
  require(sparse_req.cond_video.size() == std::size_t(s_kept + g_kept) * 96, "filtered cond_video size");

  // Target video RoPE timestamps must be 100% identical to dense!
  const auto find_video = [](const layout::Layout& l) {
    for (const auto& s : l.segments)
      if (s.kind == layout::Kind::video) return s;
    throw std::runtime_error("no video segment");
  };
  const auto dv = find_video(dense_req.layout), sv = find_video(sparse_req.layout);
  require(dv.end - dv.begin == sv.end - sv.begin, "target video row count unchanged");
  for (int i = 0; i < dv.end - dv.begin; ++i) {
    const int dr = dense_req.layout.engine_row[dv.begin + i];
    const int sr = sparse_req.layout.engine_row[sv.begin + i];
    for (int axis = 0; axis < 3; ++axis)
      require(dense_req.layout.positions[std::size_t(dr) * 3 + axis] ==
                  sparse_req.layout.positions[std::size_t(sr) * 3 + axis],
              "target video RoPE must stay unchanged");
  }

  // Verify Spark-H3 order builds cleanly on sparse layout!
  const plan::SparkOrder spark = plan::spark_order(sparse_req.layout);
  require(int(spark.rows.size()) == sparse_req.layout.rows, "spark order covers all rows");
  require(spark.sparse_rows == (sv.end - sv.begin) + g_kept, "spark sparse_rows = target video + kept guide");
}

void test_golden_parity() {
  fs::path golden_dir;
  if (const std::string env = h3::os::env_var("H3_CODECOPSD_GOLDEN"); !env.empty()) golden_dir = env;
  else if (const fs::path root = check::data_root(); !root.empty() && fs::exists(root / "S4-07/golden"))
    golden_dir = root / "S4-07/golden";

  if (golden_dir.empty() || !fs::exists(golden_dir / "synth_vid.rgb")) {
    std::printf("codecopsd golden dir not found; running synthetic self-check only\n");
    std::vector<std::uint8_t> rgb(std::size_t(17) * 64 * 64 * 3, 128);
    for (int f = 0; f < 17; ++f)
      for (int y = 0; y < 16; ++y)
        for (int x = 0; x < 16; ++x)
          rgb[((std::size_t(f) * 64 + y + (f % 4) * 8) * 64 + x + f * 2) * 3] = 250;
    const Gaze g = codec_gaze(rgb.data(), 17, 64, 64, 0.70f, true);
    require(g.t_tok == 5 && g.h_tok == 2 && g.w_tok == 2 && g.kept_count() >= 1, "synthetic gaze sanity");
    return;
  }

  // 1. Synthetic moving-square video + image
  {
    const auto rgb = read_bytes(golden_dir / "synth_vid.rgb");
    const auto ref_drop = read_bytes(golden_dir / "synth_vid_drop07.bin");
    const auto ref_th = read_bytes(golden_dir / "synth_vid_thresh.bin");
    const Gaze g_drop = codec_gaze(rgb.data(), 17, 128, 128, 0.70f, true);
    const Gaze g_th = codec_gaze(rgb.data(), 17, 128, 128, std::nullopt, true);
    require(g_drop.keep == ref_drop, "synth_vid drop=0.70 100% bit-parity");
    require(g_th.keep == ref_th, "synth_vid threshold 100% bit-parity");

    const auto ref_ik = read_bytes(golden_dir / "synth_img_keep.bin");
    const auto ref_iv = read_bytes(golden_dir / "synth_img_vlm.bin");
    const Gaze g_img = codec_gaze(rgb.data(), 1, 128, 128, std::nullopt, true);
    require(g_img.keep == ref_ik, "synth_img keep 100% bit-parity");
    require(g_img.vlm_keep == ref_iv, "synth_img vlm_keep 100% bit-parity");
  }

  // 2. Real reference sheet (1088x864)
  {
    const auto rgb = read_bytes(golden_dir / "soi_1088x864.rgb");
    const auto ref_k = read_bytes(golden_dir / "soi_keep.bin");
    const auto ref_v = read_bytes(golden_dir / "soi_vlm.bin");
    const Gaze g = codec_gaze(rgb.data(), 1, 1088, 864, std::nullopt, true);
    require(g.keep == ref_k, "ref-sheet keep 100% bit-parity");
    require(g.vlm_keep == ref_v, "ref-sheet vlm_keep 100% bit-parity");
    const auto mapped = sheet_vlm_keep(g, 34, 27);
    require(mapped == ref_v, "ref-sheet sheet_vlm_keep 100% bit-parity");
  }

  // 3. Real crush-guide-3s.mp4 (73x640x384)
  {
    const auto rgb = read_bytes(golden_dir / "crush_73x640x384.rgb");
    const auto ref_k = read_bytes(golden_dir / "crush_drop07.bin");
    const auto ref_vb = read_bytes(golden_dir / "crush_vlm_blocks.bin");
    const Gaze g = codec_gaze(rgb.data(), 73, 640, 384, 0.70f, true);
    require(g.keep == ref_k, "crush guide drop=0.70 100% bit-parity");
    const auto mapped = guide_vlm_keep(g, 73, 20, 12, 4, 24.0, 2.0);
    require(mapped == ref_vb, "crush guide vlm_blocks 100% bit-parity");
  }
  std::printf("PASS: engine_codecopsd 100.00%% bit-identical on synth + ref-sheet + crush-guide + vlm_drop!\n");
}


void test_pcrg_three_tier() {
  // 1. Synthetic [24, 3, 12, 12] latent -> 6x6 patch grid (four 3x3 blocks): left half static/smooth, right half moving/edged.
  const int lt = 7, lh = 12, lw = 12, ph = 6, pw = 6;
  std::vector<float> lat(std::size_t(24) * lt * lh * lw, 0.f);
  for (int c = 0; c < 24; ++c)
    for (int t = 0; t < lt; ++t)
      for (int y = 0; y < lh; ++y)
        for (int x = lw / 2; x < lw; ++x)
          lat[((std::size_t(c) * lt + t) * lh + y) * lw + x] = float((t + 1) * ((x + y) % 3));
  const std::vector<float> r_map = pcrg_redundancy_scores(lat, lt, lh, lw);
  require(int(r_map.size()) == ph * pw, "pcrg r_map size");
  const std::vector<std::uint8_t> red = pcrg_block_rank(r_map, ph, pw, 0.70f);
  // Every 3x3 block keeps at least 3 cells (floor(0.7*9) = 6 redundant -> 3 kept * 4 blocks = 12 KEEP).
  int red_sum = 0;
  for (std::uint8_t v : red) red_sum += v;
  require(red_sum == 24, "3x3 block rank marks 6/9 cells redundant per block (24/36)");

  // 2. General VLM saliency g_map + 1-cell geometric KEEP closing:
  // Put a salient VLM peak in the smooth left half (row 1, col 1) and verify both VLM-salient cells AND
  // smooth interior cells touching >= 2 active KEEP cells promote to CACHE-KV, while distant unsalient bg is PRUNE.
  std::vector<float> g_map(std::size_t(ph) * pw, 0.f);
  g_map[1 * pw + 1] = 0.85f;
  const PcrgAssignment asgn = pcrg_assign(r_map, g_map, ph, pw, 0.70f, 0.40f);
  require(asgn.keep_count == 12 && asgn.cache_count > 0 && asgn.prune_count > 0 &&
              asgn.keep_count + asgn.cache_count + asgn.prune_count == ph * pw,
          "pcrg 3-tier counts sum to ph*pw with all 3 tiers populated");
  require(asgn.keep_mask[1 * pw + 1] == 1, "VLM-salient cell (1,1) is KEEP or CACHE-KV, never PRUNE");
  require(asgn.tiers[0 * pw + 0] == PcrgTier::prune || !red[0 * pw + 0], "distant unsalient redundant corner is PRUNE");

  // 4. Pack + layout::regroup + plan::reusable_begin places KEEP before reusable_begin and CACHE-KV inside [reusable_begin, rows).
  Encoded enc;
  enc.prompt.tags.assign(16, 1);
  enc.prompt.states.resize(16 * model::text_dim);
  enc.sheet.h = lh; enc.sheet.w = lw; enc.sheet.latent.assign(std::size_t(24) * lh * lw, 0.1f);
  enc.guide.t = lt; enc.guide.h = lh; enc.guide.w = lw; enc.guide.latent = lat;
  enc.guide.keep.resize(std::size_t(lt) * ph * pw);
  enc.guide.cache.resize(std::size_t(lt) * ph * pw);
  for (int tf = 0; tf < lt; ++tf) {
    std::copy(asgn.keep_mask.begin(), asgn.keep_mask.end(), enc.guide.keep.begin() + std::size_t(tf) * ph * pw);
    std::copy(asgn.cache_mask.begin(), asgn.cache_mask.end(), enc.guide.cache.begin() + std::size_t(tf) * ph * pw);
  }
  h3_inputs in{};
  const int gh = ph * 32, gw = pw * 32;
  std::vector<std::uint8_t> dummy_sheet(std::size_t(gh) * gw * 3, 128);
  std::vector<std::uint8_t> dummy_guide(std::size_t(22) * gh * gw * 3, 128);
  in.sheet = dummy_sheet.data(); in.sheet_width = gw; in.sheet_height = gh;
  in.guide = dummy_guide.data(); in.guide_frames = 22; in.guide_width = gw; in.guide_height = gh; in.guide_fps = 24.0;
  in.prompt = "test";
  PackSettings ps;
  ps.knots = {1.0f, 0.5f, 0.0f};
  ps.audio_mode = AudioMode::none;
  ps.megapixels = double(gh) * gw / (1024.0 * 1024.0);
  ps.guide_megapixels = ps.megapixels;
  const model::Request req = pack(enc, in, ps);
  const int reuse_at = plan::reusable_begin(req.layout);
  require(reuse_at == req.layout.reusable_begin, "plan::reusable_begin preserves KEEP guide tokens before reusable tail");
  const int expected_tail = lt * asgn.cache_count + ph * pw;  // CACHE-KV guide + sheet
  require(req.layout.rows - reuse_at == expected_tail, "reusable tail holds exactly CACHE-KV guide + sheet");
  require(req.layout.ref_video_end - req.layout.ref_video_begin == lt * (asgn.keep_count + asgn.cache_count) + ph * pw,
          "ref_video span covers KEEP guide + CACHE-KV guide + sheet contiguously");
  // 5. Generic --ref-mask downsampling: pixel > 127 marks overlapping patch cell 1, dark pixels stay 0.
  std::vector<std::uint8_t> mask_rgb(std::size_t(64) * 64 * 3, 0);
  for (int y = 0; y < 16; ++y)
    for (int x = 0; x < 16; ++x)
      mask_rgb[(std::size_t(y) * 64 + x) * 3] = 255;
  const auto mgrid = ref_mask_from_rgb(mask_rgb.data(), 1, 64, 64, 2, 2, 2);
  require(mgrid.size() == 8 && mgrid[0] == 1 && mgrid[1] == 0 && mgrid[2] == 0 && mgrid[3] == 0 &&
              mgrid[4] == 1 && mgrid[5] == 0,
          "ref_mask_from_rgb downsamples and broadcasts image mask cleanly");
  std::printf("PASS: PCRG 3-tier redundancy, geometric closing, --ref-mask, and ReuseCache layout verified!\n");
}

}  // namespace

int main() {
  try {
    test_options();
    test_sparse_pack_and_spark();
    test_pcrg_three_tier();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "engine_codecopsd: %s\n", e.what());
    return 1;
  }
  try {
    test_golden_parity();
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    const bool no_gazer = msg.find("codec_gazer") != std::string::npos || msg.find("ffmpeg") != std::string::npos;
    const std::string req_gazer = h3::os::env_var("H3_REQUIRE_CODEC_GAZER");
    if (no_gazer && (req_gazer.empty() || req_gazer == "0")) {
      std::printf("codecopsd: skipping ffmpeg/codec_gazer test (%s)\n", e.what());
      return 77;
    }
    std::fprintf(stderr, "engine_codecopsd: %s\n", e.what());
    return 1;
  }
  return 0;
}
