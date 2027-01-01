#include "models/magi2/pipeline.h"

#include "core/arena.h"
#include "core/bf16.h"
#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/cuda_raii.h"
#include "core/device_mesh.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"
#include "core/scope_guard.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pipeline.h"
#include "kernels/attn/phases.h"
#include "lora/lora.h"
#include "models/common/checkpoint.h"
#include "models/common/fit.h"
#include "models/magi2/audio_vae.h"
#include "models/magi2/config.h"
#include "models/magi2/dit.h"
#include "models/magi2/kernels/ops.h"
#include "models/magi2/names.h"
#include "models/magi2/options.h"
#include "models/magi2/prompt.h"
#include "models/magi2/quant_policy.h"
#include "models/magi2/quantize.h"
#include "models/magi2/schedule.h"
#include "models/magi2/turbo_vaed.h"
#include "models/qwen35/qwen35.h"
#include "models/wan_vae/kernels/ops.h"
#include "models/wan_vae/wan_vae.h"
#include "nn/ctx.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <future>
#include <memory>
#include <numbers>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace tela::models::magi2 {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using engine::elapsed_ms;
using engine::emit_progress;


struct FamilyExtras {
  fs::path video_vae;
  fs::path turbo_vae;
  fs::path audio_vae;
  fs::path audio_latent_stats;
  fs::path dit_config;
  fs::path first_frame;
  float shift = 7.0f;
  float audio_shift = 3.0f;
  float fps = 25.0f;
  float seconds = 5.0f;
  std::string resolution;
  std::string aspect_ratio;
  bool has_explicit_fps = false;
  bool has_explicit_seconds = false;
  HostWeights host_weights = HostWeights::pinned;
  bool spark = false;
  float spark_topk = 0.25f;
  std::vector<int> devices;
};

constexpr std::array<engine::OptionDef, 16> k_family_options = {{
    {"video-vae", engine::OptionKind::model_asset, engine::HttpMode::allow, engine::OptionRole::none, "vae"},
    {"turbo-vae", engine::OptionKind::model_asset, engine::HttpMode::allow, engine::OptionRole::none, "vae"},
    {"audio-vae", engine::OptionKind::model_asset, engine::HttpMode::allow, engine::OptionRole::none, "vae"},
    {"audio-latent-stats", engine::OptionKind::model_asset, engine::HttpMode::allow, engine::OptionRole::none, "vae"},
    {"dit-config", engine::OptionKind::host_path, engine::HttpMode::deny},
    {"first-frame", engine::OptionKind::media_input, engine::HttpMode::upload_only, engine::OptionRole::first_frame},
    {"shift", engine::OptionKind::number, engine::HttpMode::allow},
    {"audio-shift", engine::OptionKind::number, engine::HttpMode::allow},
    {"fps", engine::OptionKind::number, engine::HttpMode::allow},
    {"seconds", engine::OptionKind::number, engine::HttpMode::allow},
    {"resolution", engine::OptionKind::text, engine::HttpMode::allow},
    {"aspect-ratio", engine::OptionKind::text, engine::HttpMode::allow},
    {"tier1", engine::OptionKind::flag, engine::HttpMode::allow},
    {"spark", engine::OptionKind::flag, engine::HttpMode::allow},
    {"spark-topk", engine::OptionKind::number, engine::HttpMode::allow},
    {"devices", engine::OptionKind::text, engine::HttpMode::allow},
}};

std::vector<int> parse_devices(std::string_view value) {
  if (value.empty()) throw parse::ValidationError("magi2: devices must be a comma-separated device list", "devices");
  std::vector<int> devices;
  std::size_t begin = 0;
  while (begin <= value.size()) {
    const std::size_t comma = value.find(',', begin);
    const std::string_view token =
        value.substr(begin, comma == std::string_view::npos ? std::string_view::npos : comma - begin);
    int device = -1;
    const auto [end, ec] = std::from_chars(token.data(), token.data() + token.size(), device);
    if (token.empty() || ec != std::errc{} || end != token.data() + token.size() || device < 0) {
      throw parse::ValidationError("magi2: invalid device list '" + std::string(value) + "'", "devices");
    }
    devices.push_back(device);
    if (comma == std::string_view::npos) break;
    begin = comma + 1;
  }
  return devices;
}

FamilyExtras parse_extras(const engine::Options& opts) {
  FamilyExtras ex{};
  for (const std::string& raw : opts.extra) {
    const parse::OptionPair pair = parse::split_pair(raw, true);
    const std::string_view key = parse::trim(pair.key);
    const std::string_view val = parse::trim(pair.value);
    if (key == "video-vae" || key == "vae") {
      ex.video_vae = parse::path_from_utf8(val);
    } else if (key == "turbo-vae" || key == "turbo-vaed") {
      ex.turbo_vae = parse::path_from_utf8(val);
    } else if (key == "audio-vae" || key == "ear-vae") {
      ex.audio_vae = parse::path_from_utf8(val);
    } else if (key == "audio-latent-stats" || key == "audio-stats") {
      ex.audio_latent_stats = parse::path_from_utf8(val);
    } else if (key == "dit-config") {
      ex.dit_config = parse::path_from_utf8(val);
    } else if (key == "first-frame") {
      parse_optional_media_path(key, val, ex.first_frame);
    } else if (key == "shift") {
      ex.shift = parse::number<float>("shift", val, val);
    } else if (key == "audio-shift") {
      ex.audio_shift = parse::number<float>("audio-shift", val, val);
    } else if (key == "fps") {
      ex.fps = parse::number<float>("fps", val, val);
      ex.has_explicit_fps = true;
    } else if (key == "seconds" || key == "duration") {
      ex.seconds = parse::number<float>("seconds", val, val);
      ex.has_explicit_seconds = true;
    } else if (key == "resolution") {
      ex.resolution = std::string(val);
    } else if (key == "aspect-ratio") {
      ex.aspect_ratio = std::string(val);
    } else if (key == "tier1") {
      ex.host_weights = parse_host_weights(val);
    } else if (key == "spark") {
      ex.spark = parse::toggle("spark", val);
    } else if (key == "spark-topk") {
      ex.spark_topk = parse::number<float>("spark-topk", val, val);
    } else if (key == "devices") {
      ex.devices = parse_devices(val);
    } else {
      throw parse::ValidationError("magi2: unknown option '" + std::string(key) + "'", std::string(key));
    }
  }
  if (!std::isfinite(ex.spark_topk) || ex.spark_topk <= 0.0f || ex.spark_topk > 1.0f) {
    throw parse::ValidationError("magi2: spark-topk must be in (0, 1]", "spark-topk");
  }
  if (!std::isfinite(ex.shift) || ex.shift <= 0.0f) {
    throw parse::ValidationError("magi2: shift must be positive and finite", "shift");
  }
  if (!std::isfinite(ex.audio_shift) || ex.audio_shift <= 0.0f) {
    throw parse::ValidationError("magi2: audio-shift must be positive and finite", "audio-shift");
  }
  if (ex.fps != 12.5f && ex.fps != 25.0f) {
    throw parse::ValidationError("magi2: fps must be 12.5 or 25.0", "fps");
  }
  if (!std::isfinite(ex.seconds) || ex.seconds <= 0.0f) {
    throw parse::ValidationError("magi2: seconds must be positive and finite", "seconds");
  }
  if (!ex.resolution.empty() || !ex.aspect_ratio.empty()) {
    const std::string res = ex.resolution.empty() ? "540p" : ex.resolution;
    const std::string asp = ex.aspect_ratio.empty() ? "16:9" : ex.aspect_ratio;
    if (!lookup_preset_size(res, asp).has_value()) {
      throw parse::ValidationError("magi2: unsupported resolution/aspect-ratio preset (" + res + ", " + asp + ")",
                                   "resolution");
    }
  }
  if (!ex.audio_latent_stats.empty()) {
    (void)validate_audio_latent_stats(ex.audio_latent_stats);
  }
  return ex;
}

struct MeshShard {
  int start = 0;
  int count = 0;
  std::array<int, 3> sizes{};
  int video_start = 0;
  int audio_start = 0;
  int text_start = 0;
};

std::vector<MeshShard> split_mesh_rows(std::array<int, 3> sizes, int ranks) {
  const int total = sizes[0] + sizes[1] + sizes[2];
  TELA_CHECK(ranks > 0 && total >= ranks, "magi2 mesh: not enough rows to shard");
  const int video_end = sizes[0];
  const int audio_end = video_end + sizes[1];
  std::vector<MeshShard> shards(static_cast<std::size_t>(ranks));
  auto assign = [&](int rank, int start, int count) {
    const int end = start + count;
    MeshShard& sh = shards[static_cast<std::size_t>(rank)];
    sh.start = start;
    sh.count = count;
    sh.sizes[0] = std::max(0, std::min(end, video_end) - start);
    sh.video_start = std::max(0, start);
    sh.sizes[1] = std::max(0, std::min(end, audio_end) - std::max(start, video_end));
    sh.audio_start = std::max(0, start - video_end);
    sh.sizes[2] = std::max(0, end - std::max(start, audio_end));
    sh.text_start = std::max(0, start - audio_end);
  };
  constexpr int k_chunk_rows = 4096;
  const int chunks = (total + k_chunk_rows - 1) / k_chunk_rows;
  if (chunks >= ranks) {
    const int base = chunks / ranks;
    const int rem = chunks % ranks;
    int cursor = 0;
    for (int rank = 0; rank < ranks; ++rank) {
      const int chunk_count = base + (rank < rem ? 1 : 0);
      const int count = std::min(chunk_count * k_chunk_rows, total - cursor);
      assign(rank, cursor, count);
      cursor += count;
    }
    return shards;
  }
  const int base = total / ranks;
  const int rem = total % ranks;
  int cursor = 0;
  for (int rank = 0; rank < ranks; ++rank) {
    const int count = base + (rank < rem ? 1 : 0);
    assign(rank, cursor, count);
    cursor += count;
  }
  return shards;
}

struct MeshIoLayout {
  std::size_t video_in = 0;
  std::size_t audio_in = 0;
  std::size_t text_in = 0;
  std::size_t coords = 0;
  std::size_t raw_t = 0;
  std::size_t perm = 0;
  std::size_t video_out = 0;
  std::size_t audio_out = 0;
  std::size_t total = 0;
};

MeshIoLayout mesh_io_layout(const MeshShard& sh, const Config& cfg) {
  MeshIoLayout layout{};
  std::size_t off = 0;
  auto take = [&](std::size_t bytes) {
    off = checked::round_up(off, 256u);
    const std::size_t cur = off;
    off = checked::add(off, bytes);
    return cur;
  };
  layout.video_in = take(std::size_t(sh.sizes[0]) * std::size_t(cfg.video_in_channels) * sizeof(float));
  layout.audio_in = take(std::size_t(sh.sizes[1]) * std::size_t(cfg.audio_in_channels) * sizeof(float));
  layout.text_in =
      take(std::size_t(sh.sizes[2]) * std::size_t(cfg.text_in_channels) * sizeof(__nv_bfloat16));
  layout.coords = take(std::size_t(sh.count) * sizeof(RopeCoord));
  layout.raw_t = take(std::size_t(sh.count) * sizeof(float));
  layout.perm = take(std::size_t(sh.count) * sizeof(std::int32_t));
  layout.video_out = take(std::size_t(sh.sizes[0]) * std::size_t(cfg.video_in_channels) * sizeof(float));
  layout.audio_out = take(std::size_t(sh.sizes[1]) * std::size_t(cfg.audio_in_channels) * sizeof(float));
  layout.total = checked::round_up(off, 256u);
  return layout;
}

struct MeshIoBuffers {
  float* video_in = nullptr;
  float* audio_in = nullptr;
  __nv_bfloat16* text_in = nullptr;
  float* coords = nullptr;
  float* raw_t = nullptr;
  std::int32_t* perm = nullptr;
  float* video_out = nullptr;
  float* audio_out = nullptr;
};

MeshIoBuffers mesh_io_buffers(Arena& arena, const MeshIoLayout& layout) {
  MeshIoBuffers out{};
  out.video_in = reinterpret_cast<float*>(arena.at(layout.video_in));
  out.audio_in = reinterpret_cast<float*>(arena.at(layout.audio_in));
  out.text_in = reinterpret_cast<__nv_bfloat16*>(arena.at(layout.text_in));
  out.coords = reinterpret_cast<float*>(arena.at(layout.coords));
  out.raw_t = reinterpret_cast<float*>(arena.at(layout.raw_t));
  out.perm = reinterpret_cast<std::int32_t*>(arena.at(layout.perm));
  out.video_out = reinterpret_cast<float*>(arena.at(layout.video_out));
  out.audio_out = reinterpret_cast<float*>(arena.at(layout.audio_out));
  return out;
}

struct MeshKvBuffers {
  __nv_bfloat16* k = nullptr;
  __nv_bfloat16* v = nullptr;
};

struct MeshHeadLayout {
  std::size_t big = 0;
  std::size_t small = 0;
  std::size_t anchor_partial = 0;
  std::size_t anchor_exchange = 0;
  std::size_t anchor = 0;
  std::size_t total = 0;
};

struct MeshHeadBuffers {
  __nv_bfloat16* buf0 = nullptr;
  __nv_bfloat16* buf1 = nullptr;
  __nv_bfloat16* buf2 = nullptr;
  __nv_bfloat16* buf3 = nullptr;
  __nv_bfloat16* k_pack = nullptr;
  __nv_bfloat16* v_pack = nullptr;
  __nv_bfloat16* k_full = nullptr;
  __nv_bfloat16* v_full = nullptr;
  float* anchor_partial = nullptr;
  float* anchor_exchange = nullptr;
  float* anchor = nullptr;
};

struct MeshP2pState {
  gpu::Stream stream;
  gpu::Stream stream2;
  gpu::Stream stream3;
  gpu::Stream stream4;
  std::array<gpu::Event, 32> input_ready;
  std::array<cudaEvent_t, 32> input_ready_handles{};
  gpu::Event pull_done;
  gpu::Event pack_done;
  gpu::Event output_join;
  gpu::Event output_done;
};

MeshHeadLayout mesh_head_layout(const Config& cfg, const std::vector<MeshShard>& shards) {
  int max_local_rows = 0;
  for (const MeshShard& sh : shards) max_local_rows = std::max(max_local_rows, sh.count);
  const int ranks = static_cast<int>(shards.size());
  const int q_heads_per_rank = cfg.q_heads / ranks;
  const int kv_heads_per_rank = cfg.kv_heads / ranks;
  const int max_local_tiles = (max_local_rows + 63) / 64;
  MeshHeadLayout out{};
  out.big = checked::round_up(
      std::size_t(max_local_rows) * std::size_t(cfg.q_dim()) * sizeof(__nv_bfloat16), 256u);
  out.small = checked::round_up(
      std::size_t(max_local_rows) * std::size_t(cfg.kv_dim()) * sizeof(__nv_bfloat16), 256u);
  const std::size_t anchor_partial_elems = checked::mul(
      checked::mul(std::size_t(ranks), std::size_t(max_local_tiles)),
      checked::mul(std::size_t(q_heads_per_rank), std::size_t(cfg.head_dim)));
  out.anchor_partial = checked::round_up(checked::mul(anchor_partial_elems, sizeof(float)), 256u);
  out.anchor_exchange = out.anchor_partial;
  out.anchor = checked::round_up(
      checked::mul(std::size_t(kv_heads_per_rank) * std::size_t(cfg.head_dim), sizeof(float)), 256u);
  out.total = checked::add(checked::mul(out.big, std::size_t(4)), checked::mul(out.small, std::size_t(4)));
  out.total = checked::add(out.total, checked::add(out.anchor_partial, out.anchor_exchange));
  out.total = checked::add(out.total, out.anchor);
  return out;
}

MeshHeadBuffers mesh_head_buffers(Arena& arena, const MeshHeadLayout& layout) {
  MeshHeadBuffers out{};
  std::size_t off = 0;
  auto take = [&](std::size_t bytes) -> std::byte* {
    std::byte* ptr = arena.at(off);
    off = checked::add(off, bytes);
    return ptr;
  };
  out.buf0 = reinterpret_cast<__nv_bfloat16*>(take(layout.big));
  out.buf1 = reinterpret_cast<__nv_bfloat16*>(take(layout.big));
  out.buf2 = reinterpret_cast<__nv_bfloat16*>(take(layout.big));
  out.buf3 = reinterpret_cast<__nv_bfloat16*>(take(layout.big));
  out.k_pack = reinterpret_cast<__nv_bfloat16*>(take(layout.small));
  out.v_pack = reinterpret_cast<__nv_bfloat16*>(take(layout.small));
  out.k_full = reinterpret_cast<__nv_bfloat16*>(take(layout.small));
  out.v_full = reinterpret_cast<__nv_bfloat16*>(take(layout.small));
  out.anchor_partial = reinterpret_cast<float*>(take(layout.anchor_partial));
  out.anchor_exchange = reinterpret_cast<float*>(take(layout.anchor_exchange));
  out.anchor = reinterpret_cast<float*>(take(layout.anchor));
  return out;
}

engine::ModelSpec make_model_spec(const Config& cfg) noexcept {
  engine::ModelSpec s{};
  s.family = "magi2";
  s.total_blocks = cfg.num_layers;
  s.spatial_multiple = k_vae_spatial_stride;
  s.latent_channels = cfg.video_in_channels;
  s.default_fps = 25.0f;
  s.supports_video = true;
  s.supports_audio = true;
  s.requires_prompt = true;
  s.is_upscaler = false;
  s.supports_image = true;
  s.supports_controlnet = false;
  s.supports_dials = false;
  s.supports_prompt_refs = true;
  s.supports_spectral_trace = false;
  return s;
}

std::optional<engine::ModelSpec> probe_st(const Safetensors& ckpt) {
  if (!is_magi2_checkpoint(ckpt)) return std::nullopt;
  const Config cfg = Config::load(ckpt);
  return make_model_spec(cfg);
}

std::optional<engine::ModelSpec> probe_any_meta(const checkpoint::Meta& meta) {
  if (const Safetensors* st = checkpoint::as_safetensors(meta)) {
    return probe_st(*st);
  }
  if (const auto* gm = std::get_if<checkpoint::GgufMeta>(&meta)) {
    const auto& f = gm->file;
    if (!f.contains("block.layers.0.mhc_attn.proj.weight") || !f.contains("pre_adapter.video_embedder.weight")) {
      return std::nullopt;
    }
    return make_model_spec(Config::magi2_482b());
  }
  return std::nullopt;
}

void validate_options(const engine::Options& opts) {
  (void)parse_extras(opts);
  if (opts.steps < 0) throw parse::ValidationError("magi2: steps must be >= 0", "steps");
  if (!opts.quantize_profile.empty() && !parse_quant_profile(opts.quantize_profile).has_value()) {
    throw parse::ValidationError("magi2: unknown quantize_profile '" + opts.quantize_profile + "'", "quantize_profile");
  }
}

void run_quantize(const engine::Options& opts, const fs::path& out, engine::StreamHandle stream,
                  tela_progress_fn, void*) {
  const FamilyExtras ex = parse_extras(opts);
  QuantizeOptions qopts{};
  qopts.device = opts.device;
  qopts.config_json = ex.dit_config;
  if (!opts.quantize_profile.empty()) {
    const auto parsed = parse_quant_profile(opts.quantize_profile);
    if (!parsed.has_value()) {
      throw parse::ValidationError("magi2 quantize: invalid profile '" + opts.quantize_profile + "'",
                                   "quantize_profile");
    }
    qopts.profile = *parsed;
  } else {
    qopts.profile =
        (opts.quantize_format == linear::Format::nvfp4) ? QuantProfile::dynamic_nvfp4 : QuantProfile::int8_convrot;
  }
  (void)quantize_checkpoint(opts.checkpoint, out, qopts, stream);
}

std::vector<float> sample_standard_normal(std::size_t count, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uni(1e-12, 1.0);
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; i += 2) {
    const double u1 = uni(rng);
    const double u2 = uni(rng);
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double theta = 2.0 * std::numbers::pi * u2;
    out[i] = static_cast<float>(r * std::cos(theta));
    if (i + 1 < count) out[i + 1] = static_cast<float>(r * std::sin(theta));
  }
  return out;
}

enum class WeightAction : std::uint8_t { keep, rebudget, reload };

struct ConfigurePlan {
  WeightAction action = WeightAction::reload;
  int device = 0;
  fs::path ckpt_path;
  fs::path text_encoder_path;
  fs::path tokenizer_path;
  FamilyExtras extras{};
  std::vector<lora::File> loras;
  std::optional<std::size_t> vram_budget;
  std::optional<std::size_t> host_pin_budget;
  plan::CudaGraph cuda_graph = plan::CudaGraph::auto_;
  bool strict_fastpath = false;
  bool is_decode = true;
  bool is_oneshot = false;
  int default_steps = 16;
  gpu::Profile profile{};
  Config cfg{};
};

void prepare_arena(Arena& arena, std::size_t bytes) {
  if (arena.capacity() < bytes) arena.resize(bytes);
}

class Magi2Pipeline final : public engine::Pipeline {
 public:
  Magi2Pipeline() = default;
  ~Magi2Pipeline() noexcept override { release_vram_impl(nullptr); }

  engine::ModelSpec spec() const override {
    engine::ModelSpec s = make_model_spec(cfg_);
    if (is_ready_) s.default_fps = extras_.fps;
    return s;
  }

  engine::RenderMeta meta() const override {
    engine::RenderMeta m;
    m.family = "magi2";
    m.model = ckpt_path_.empty() ? "magi2" : parse::utf8_from_path(ckpt_path_.filename());
    const Dit& primary = primary_dit();
    switch (primary.is_loaded() ? primary.weights().quant_summary().moe_w13_format : WeightFormat::bf16) {
      case WeightFormat::bf16: m.quant = "bf16"; break;
      case WeightFormat::int8_convrot: m.quant = "int8"; break;
      case WeightFormat::asym_w4a8_int8: m.quant = "w4a8"; break;
      case WeightFormat::nvfp4: m.quant = "nvfp4"; break;
      case WeightFormat::fp8_e4m3: m.quant = "fp8"; break;
      case WeightFormat::exl3: m.quant = "exl3"; break;
    }
    return m;
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override {
    cancel_flag_ = flag;
    dit_.set_cancel_flag(flag);
    for (Dit& d : mesh_dits_) d.set_cancel_flag(flag);
  }

  void set_progress_tracker(engine::ProgressBands* tracker) noexcept override { progress_bands_ = tracker; }

  std::size_t vram_mapped_bytes() const noexcept override {
    std::size_t total = step_arena_.capacity() + codec_arena_.capacity();
    if (mesh_active()) {
      for (const Dit& d : mesh_dits_) total += d.vram_bytes();
      for (const Arena& arena : mesh_kv_arenas_) total += arena.capacity();
      for (const Arena& arena : mesh_io_arenas_) total += arena.capacity();
    } else {
      total += dit_.vram_bytes();
    }
    if (text_enc_) total += text_enc_->vram_bytes();
    if (turbo_vae_) total += turbo_vae_->vram_bytes();
    if (audio_vae_) total += audio_vae_->vram_bytes();
    return total;
  }

  engine::ResidencyStatus residency_status() const noexcept override {
    engine::ResidencyStatus st{};
    const Dit& primary = primary_dit();
    if (!primary.is_loaded()) return st;
    const PieceSummary ps = primary.weights().summary();
    st.host_resident_bytes = ps.tier1_bytes;
    st.spill_bytes = ps.tier2_bytes;
    if (ps.tier1_partial_pin) st.degraded_reason = "magi2_tier1_partial_pin";
    return st;
  }

  void configure(const engine::Options& opts, const gpu::Profile& profile, cudaStream_t stream,
                 tela_progress_fn, void*) override {
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (opts.device < 0 || opts.device >= dev_count) {
      throw parse::ValidationError("magi2: invalid CUDA device index " + std::to_string(opts.device), "device");
    }

    ConfigurePlan plan{};
    plan.device = opts.device;
    plan.ckpt_path = opts.checkpoint;
    plan.text_encoder_path = opts.text_encoder;
    plan.tokenizer_path = opts.tokenizer;
    plan.extras = parse_extras(opts);
    if (plan.extras.devices.empty()) plan.extras.devices = {opts.device};
    for (std::size_t i = 0; i < plan.extras.devices.size(); ++i) {
      const int d = plan.extras.devices[i];
      if (d < 0 || d >= dev_count) {
        throw parse::ValidationError("magi2: invalid CUDA device index " + std::to_string(d), "devices");
      }
      for (std::size_t j = 0; j < i; ++j) {
        if (plan.extras.devices[j] == d) {
          throw parse::ValidationError("magi2: device " + std::to_string(d) + " appears twice", "devices");
        }
      }
    }
    if (plan.extras.devices.size() > 1 && plan.extras.host_weights != HostWeights::shared) {
      throw parse::ValidationError("magi2: --devices with more than one GPU requires --tier1 shared", "tier1");
    }
    plan.loras = opts.loras;
    if (opts.has_explicit_vram_budget) plan.vram_budget = opts.vram_budget_bytes;
    if (opts.has_explicit_ram_budget) plan.host_pin_budget = opts.ram_budget_bytes;
    plan.cuda_graph = opts.cuda_graph.value_or(plan::CudaGraph::auto_);
    plan.strict_fastpath = opts.is_strict_fastpath || perf::strict_fastpath();
    plan.is_decode = opts.is_decode;
    plan.is_oneshot = opts.is_oneshot;
    plan.default_steps = (opts.steps > 0) ? opts.steps : 16;
    plan.profile = profile;

    if (plan.ckpt_path.empty()) {
      throw parse::ValidationError("magi2: checkpoint path is required", "checkpoint");
    }

    const auto probed = std::make_shared<checkpoint::Meta>(checkpoint::probe(plan.ckpt_path));
    if (const Safetensors* st = checkpoint::as_safetensors(*probed)) {
      plan.cfg = Config::load(*st, nullptr, plan.extras.dit_config);
    } else {
      plan.cfg = plan.extras.dit_config.empty() ? Config::magi2_482b() : Config::load_json(plan.extras.dit_config);
      validate(plan.cfg);
    }
    if (plan.extras.devices.size() > 1) {
      const int ranks = static_cast<int>(plan.extras.devices.size());
      if (plan.cfg.q_heads % ranks != 0 || plan.cfg.kv_heads % ranks != 0 ||
          (plan.cfg.moe_experts > 0 && plan.cfg.moe_heads % ranks != 0)) {
        throw parse::ValidationError(
            "magi2: --devices count must divide q_heads, kv_heads, and moe_heads", "devices");
      }
    }

    if (!plan.loras.empty()) {
      std::vector<lora::File> check_loras = plan.loras;
      for (lora::File& f : check_loras) f.apply = lora::Apply::branch;
      (void)lora::open(check_loras, lora_linears(plan.cfg), lora_key_ops());
    }

    const bool same_ckpt =
        is_ready_ && plan.ckpt_path == ckpt_path_ && plan.device == device_ && plan.extras.dit_config == extras_.dit_config &&
        plan.extras.host_weights == extras_.host_weights && plan.host_pin_budget == host_pin_budget_ &&
        plan.extras.devices == devices_;
    const bool same_budget = plan.vram_budget == vram_budget_ && !is_parked_;

    if (!same_ckpt) {
      plan.action = WeightAction::reload;
    } else if (!same_budget) {
      plan.action = WeightAction::rebudget;
    } else {
      plan.action = WeightAction::keep;
    }

    const bool loras_changed = !is_ready_ || is_parked_ || plan.loras != loras_;

    if (plan.action == WeightAction::reload) {
      release_vram_impl(stream);
      is_ready_ = false;
      try {
        WeightLoadOptions base{};
        base.vram_budget_bytes = plan.vram_budget;
        base.vram_work_reserve_bytes = std::size_t(6) << 30;
        base.host_pin_budget_bytes = plan.host_pin_budget;
        base.host_weights = plan.extras.host_weights;
        base.config_json = plan.extras.dit_config;
        if (plan.extras.devices.size() > 1) {
          mesh_ = std::make_unique<gpu::DeviceMesh>(gpu::DeviceMesh::create(plan.extras.devices));
          mesh_dits_.clear();
          mesh_dits_.resize(static_cast<std::size_t>(mesh_->size()));
          if (plan.is_oneshot) {
            pending_checkpoint_meta_ = probed;
            deferred_dit_load_ = true;
          } else {
          auto resident_stage = std::make_unique<SharedResidentStage>(mesh_->size());
          std::vector<std::string> load_errors(static_cast<std::size_t>(mesh_->size()));
          std::vector<std::thread> loaders;
          loaders.reserve(static_cast<std::size_t>(mesh_->size()));
          for (int rank = 0; rank < mesh_->size(); ++rank) {
            loaders.emplace_back([&, rank] {
              try {
                SharedResidentStage::Participant participant(*resident_stage, rank);
                set_thread_checkpoint_meta(probed);
                const gpu::DeviceGuard rg(mesh_->device_of(rank));
                WeightLoadOptions lo = base;
                lo.device = mesh_->device_of(rank);
                lo.moe_shard_rank = rank;
                lo.moe_shard_count = mesh_->size();
                mesh_dits_[static_cast<std::size_t>(rank)].load(plan.ckpt_path, lo, plan.profile,
                                                                mesh_->stream_of(rank));
              } catch (const std::exception& e) {
                load_errors[static_cast<std::size_t>(rank)] = e.what();
              } catch (...) {
                load_errors[static_cast<std::size_t>(rank)] = "unknown error";
              }
            });
          }
          for (std::thread& loader : loaders) loader.join();
          resident_stage.reset();
          for (int rank = 0; rank < mesh_->size(); ++rank) {
            if (!load_errors[static_cast<std::size_t>(rank)].empty()) {
              throw std::runtime_error("magi2 mesh load rank " + std::to_string(rank) + ": " +
                                       load_errors[static_cast<std::size_t>(rank)]);
            }
            const gpu::DeviceGuard rg(mesh_->device_of(rank));
            if (plan.strict_fastpath &&
                mesh_dits_[static_cast<std::size_t>(rank)].weights().summary().tier1_partial_pin) {
              throw std::runtime_error(
                  "magi2: --strict-fastpath rejected Tier-1 partial-pin spillover to Tier-2 NVMe");
            }
            mesh_dits_[static_cast<std::size_t>(rank)].set_cuda_graph(plan.cuda_graph);
            mesh_dits_[static_cast<std::size_t>(rank)].set_cancel_flag(cancel_flag_);
            mesh_dits_[static_cast<std::size_t>(rank)].set_loras(plan.loras, mesh_->stream_of(rank));
          }
          }
        } else {
          const gpu::DeviceGuard dg(plan.device);
          WeightLoadOptions lo = base;
          lo.device = plan.device;
          dit_.load(plan.ckpt_path, lo, plan.profile, stream);
          if (plan.strict_fastpath && dit_.weights().summary().tier1_partial_pin) {
            throw std::runtime_error("magi2: --strict-fastpath rejected Tier-1 partial-pin spillover to Tier-2 NVMe");
          }
          dit_.set_cuda_graph(plan.cuda_graph);
          dit_.set_cancel_flag(cancel_flag_);
          dit_.set_loras(plan.loras, stream);
        }
      } catch (...) {
        release_vram_impl(stream);
        throw;
      }
    } else {
      const bool did_rebudget = (plan.action == WeightAction::rebudget);
      if (did_rebudget) {
        if (mesh_active()) {
          for (int rank = 0; rank < mesh_->size(); ++rank) {
            auto rs = mesh_->stream_of(rank);
            (void)mesh_dits_[static_cast<std::size_t>(rank)].rebudget(plan.vram_budget, rs);
            if (plan.strict_fastpath &&
                mesh_dits_[static_cast<std::size_t>(rank)].weights().summary().tier1_partial_pin) {
              (void)mesh_dits_[static_cast<std::size_t>(rank)].rebudget(vram_budget_, rs);
              throw std::runtime_error(
                  "magi2: --strict-fastpath rejected Tier-1 partial-pin spillover to Tier-2 NVMe");
            }
          }
        } else {
          (void)dit_.rebudget(plan.vram_budget, stream);
          if (plan.strict_fastpath && dit_.weights().summary().tier1_partial_pin) {
            (void)dit_.rebudget(vram_budget_, stream);
            throw std::runtime_error("magi2: --strict-fastpath rejected Tier-1 partial-pin spillover to Tier-2 NVMe");
          }
        }
      }
      if (loras_changed) {
        try {
          if (mesh_active()) {
            for (int rank = 0; rank < mesh_->size(); ++rank) {
              mesh_dits_[static_cast<std::size_t>(rank)].set_loras(plan.loras, mesh_->stream_of(rank));
            }
          } else {
            dit_.set_loras(plan.loras, stream);
          }
        } catch (...) {
          if (did_rebudget) {
            if (mesh_active()) {
              for (int rank = 0; rank < mesh_->size(); ++rank) {
                (void)mesh_dits_[static_cast<std::size_t>(rank)].rebudget(vram_budget_, mesh_->stream_of(rank));
              }
            } else {
              (void)dit_.rebudget(vram_budget_, stream);
            }
          }
          throw;
        }
      }
      if (plan.text_encoder_path != text_encoder_path_ || plan.tokenizer_path != tokenizer_path_ ||
          plan.device != device_ || plan.vram_budget != vram_budget_) {
        if (text_enc_) text_enc_->evict();
        text_enc_.reset();
      }
      if (mesh_active()) {
        for (int rank = 0; rank < mesh_->size(); ++rank) {
          mesh_dits_[static_cast<std::size_t>(rank)].set_cuda_graph(plan.cuda_graph);
          mesh_dits_[static_cast<std::size_t>(rank)].set_cancel_flag(cancel_flag_);
        }
      } else {
        dit_.set_cuda_graph(plan.cuda_graph);
        dit_.set_cancel_flag(cancel_flag_);
      }
    }

    device_ = plan.device;
    devices_ = plan.extras.devices;
    ckpt_path_ = std::move(plan.ckpt_path);
    text_encoder_path_ = std::move(plan.text_encoder_path);
    tokenizer_path_ = std::move(plan.tokenizer_path);
    extras_ = std::move(plan.extras);
    loras_ = std::move(plan.loras);
    vram_budget_ = plan.vram_budget;
    host_pin_budget_ = plan.host_pin_budget;
    cuda_graph_ = plan.cuda_graph;
    strict_fastpath_ = plan.strict_fastpath;
    is_decode_ = plan.is_decode;
    default_steps_ = plan.default_steps;
    profile_ = plan.profile;
    cfg_ = plan.cfg;
    is_parked_ = false;
    is_ready_ = true;
  }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override {
    TELA_CHECK(is_ready_ && (any_dit_loaded() || deferred_dit_load_), "magi2: render called before configure");
    throw_if_cancelled(cancel_flag_);
    const gpu::DeviceGuard dg(device_);
    const bool multi = mesh_active();
    const int ranks = multi ? mesh_->size() : 1;
    if (deferred_dit_load_) start_deferred_mesh_load();
    ScopeGuard deferred_load_guard{[this] { wait_deferred_mesh_load_noexcept(); }};

    const auto t_restore0 = Clock::now();
    if (is_parked_) {
      if (multi) {
        for (int rank = 0; rank < ranks; ++rank) {
          auto rs = mesh_->stream_of(rank);
          (void)mesh_dits_[static_cast<std::size_t>(rank)].rebudget(vram_budget_, rs);
          if (strict_fastpath_ &&
              mesh_dits_[static_cast<std::size_t>(rank)].weights().summary().tier1_partial_pin) {
            throw std::runtime_error("magi2: --strict-fastpath rejected Tier-1 partial-pin spillover on restore");
          }
          if (!loras_.empty()) mesh_dits_[static_cast<std::size_t>(rank)].set_loras(loras_, rs);
        }
      } else {
        (void)dit_.rebudget(vram_budget_, stream);
        if (strict_fastpath_ && dit_.weights().summary().tier1_partial_pin) {
          throw std::runtime_error("magi2: --strict-fastpath rejected Tier-1 partial-pin spillover on restore");
        }
        if (!loras_.empty()) dit_.set_loras(loras_, stream);
      }
      is_parked_ = false;
    }
    const double restore_ms = elapsed_ms(t_restore0);

    RequestOptions req{};
    req.fps = extras_.fps;
    req.seconds = extras_.seconds;
    req.shift = extras_.shift;
    req.audio_shift = extras_.audio_shift;
    req.steps = default_steps_;
    req.seed = in.seed;
    if (in.width > 0 && in.height > 0) {
      req.width = in.width;
      req.height = in.height;
    } else if (!extras_.resolution.empty() || !extras_.aspect_ratio.empty()) {
      const auto wh = lookup_preset_size(extras_.resolution.empty() ? "540p" : extras_.resolution,
                                         extras_.aspect_ratio.empty() ? "16:9" : extras_.aspect_ratio);
      req.width = wh->first;
      req.height = wh->second;
    } else {
      req.width = 896;
      req.height = 512;
    }
    if (in.frames > 0 && !extras_.has_explicit_seconds) {
      req.seconds = static_cast<float>(in.frames) / req.fps;
    }
    validate_request(req);

    const LatentLengths len = latent_lengths(req.seconds, req.fps);
    const int lat_t = len.video_t;
    const int lat_h = req.height / k_vae_spatial_stride;
    const int lat_w = req.width / k_vae_spatial_stride;
    const int n_video = lat_t * lat_h * lat_w;
    const int n_audio = len.audio_a;

    if (text_encoder_path_.empty()) {
      throw parse::ValidationError("magi2: --text-encoder is required for render", "text_encoder");
    }

    const auto t_enc0 = Clock::now();
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_START, 0, 1);

    constexpr int k_max_ref_images = 50;
    std::vector<tela_picture> ref_pics;
    if (in.sheets != nullptr && in.sheet_count > 0) {
      if (in.sheet_count > k_max_ref_images) {
        throw parse::ValidationError(
            "magi2: supports at most " + std::to_string(k_max_ref_images) + " reference images, got " +
                std::to_string(in.sheet_count),
            "ref");
      }
      ref_pics.reserve(static_cast<std::size_t>(in.sheet_count));
      for (int i = 0; i < in.sheet_count; ++i) {
        const tela_picture& pic = in.sheets[i];
        TELA_CHECK(pic.rgb != nullptr && pic.width > 0 && pic.height > 0,
                   "magi2: invalid reference image at slot " + std::to_string(i));
        ref_pics.push_back(pic);
      }
    }

    engine::Picture first_frame_file_pic{};
    const std::uint8_t* i2v_rgb = nullptr;
    int i2v_w = 0;
    int i2v_h = 0;
    const bool defer_first_frame_file = multi && !extras_.first_frame.empty();
    if (!extras_.first_frame.empty() && !defer_first_frame_file) {
      engine::check_file(extras_.first_frame, "first_frame");
      first_frame_file_pic = engine::read_picture(extras_.first_frame);
      i2v_rgb = first_frame_file_pic.rgb.data();
      i2v_w = first_frame_file_pic.width;
      i2v_h = first_frame_file_pic.height;
    } else if (in.sheet_count == 0 && in.sheet != nullptr && in.sheet_width > 0 && in.sheet_height > 0) {
      i2v_rgb = in.sheet;
      i2v_w = in.sheet_width;
      i2v_h = in.sheet_height;
    }
    const bool has_i2v = defer_first_frame_file || (i2v_rgb != nullptr && i2v_w > 0 && i2v_h > 0);
    const bool has_refs = !ref_pics.empty();
    if (multi && has_refs) {
      throw parse::ValidationError("magi2: --devices does not support --ref yet", "devices");
    }

    std::vector<float> first_frame_lat_h;
    std::vector<float> ref_vid_rows_h;
    RefCoordSpecs ref_specs{};

    auto run_vae_encode = [&](cudaStream_t vstream, int vdev, bool include_refs) {
      gpu::DeviceGuard vdg(vdev);
      if (extras_.video_vae.empty()) {
        throw parse::ValidationError(
            include_refs ? "magi2: R2V --ref requires --video-vae for reference image encoding"
                         : "magi2: I2V requires --video-vae for first-frame encoding");
      }
      auto enc_vae = wan_vae::Encoder::load(extras_.video_vae, vstream);
      struct VaeEncCleanup {
        wan_vae::Encoder* vae = nullptr;
        Arena* arena = nullptr;
        cudaStream_t stream = nullptr;
        ~VaeEncCleanup() noexcept {
          if (stream != nullptr) gpu::drain_teardown(stream);
          if (vae != nullptr) {
            try { vae->free_vram(stream); } catch (...) {}
          }
          if (arena != nullptr) arena->release();
        }
      } vae_cleanup{enc_vae.get(), &codec_arena_, vstream};
      std::optional<PinnedUploader> stage;
      stage.emplace("magi2_vae_enc_stage");

      auto encode_one_frame = [&](const std::vector<float>& rgb_chw, int h, int w) -> std::vector<float> {
        const int enc_tile = std::max(h, w);
        const std::size_t rgb_bytes = rgb_chw.size() * sizeof(float);
        const std::size_t lh = static_cast<std::size_t>(h / k_vae_spatial_stride);
        const std::size_t lw = static_cast<std::size_t>(w / k_vae_spatial_stride);
        const std::size_t lat1_elems = static_cast<std::size_t>(cfg_.video_in_channels) * lh * lw;
        const std::size_t lat1_bytes = lat1_elems * sizeof(float);
        const std::size_t vae_ws = enc_vae->frame_scratch_bytes(h, w, enc_tile);
        const std::size_t o_lat = checked::round_up(rgb_bytes, 256u);
        const std::size_t o_ws = checked::add(o_lat, checked::round_up(lat1_bytes, 256u));
        prepare_arena(codec_arena_, checked::add(o_ws, checked::round_up(vae_ws, 256u)));
        auto* d_rgb = reinterpret_cast<float*>(codec_arena_.at(0));
        auto* d_lat1 = reinterpret_cast<float*>(codec_arena_.at(o_lat));
        void* d_ws = codec_arena_.at(o_ws);
        stage->upload(d_rgb, rgb_chw.data(), rgb_bytes, vstream);
        nn::Ctx vctx = nn::Ctx::over(d_ws, vae_ws, vstream);
        enc_vae->encode_frame(vctx, d_rgb, h, w, d_lat1, vstream, enc_tile);
        std::vector<float> out(lat1_elems);
        stage->download(out.data(), d_lat1, lat1_bytes, vstream);
        return out;
      };

      if (has_i2v) {
        const std::vector<std::uint8_t> fitted = vae::fit_cover(i2v_rgb, i2v_w, i2v_h, req.width, req.height);
        const std::size_t hw = static_cast<std::size_t>(req.width) * static_cast<std::size_t>(req.height);
        std::vector<float> rgb_chw(3u * hw);
        for (std::size_t i = 0; i < hw; ++i) {
          for (int ch = 0; ch < 3; ++ch) {
            const float norm_v =
                2.0f * (static_cast<float>(fitted[i * 3u + static_cast<std::size_t>(ch)]) / 255.0f) - 1.0f;
            rgb_chw[static_cast<std::size_t>(ch) * hw + i] = bf16::to_f32(bf16::from_f32(norm_v));
          }
        }
        first_frame_lat_h = encode_one_frame(rgb_chw, req.height, req.width);
      }

      if (include_refs && has_refs) {
        ref_specs.image_hw.reserve(ref_pics.size());
        for (const tela_picture& pic : ref_pics) {
          const vae::PreparedRefImage prep = vae::prepare_reference_image(pic.rgb, pic.width, pic.height);
          const std::size_t hw = static_cast<std::size_t>(prep.width) * static_cast<std::size_t>(prep.height);
          std::vector<float> rgb_chw(3u * hw);
          for (std::size_t i = 0; i < hw; ++i) {
            for (int ch = 0; ch < 3; ++ch) {
              rgb_chw[static_cast<std::size_t>(ch) * hw + i] =
                  static_cast<float>(prep.rgb[i * 3u + static_cast<std::size_t>(ch)]) / 127.5f - 1.0f;
            }
          }
          const std::vector<float> lat_chw = encode_one_frame(rgb_chw, prep.height, prep.width);
          const int ref_h = prep.height / k_vae_spatial_stride;
          const int ref_w = prep.width / k_vae_spatial_stride;
          const std::size_t ref_hw = static_cast<std::size_t>(ref_h) * static_cast<std::size_t>(ref_w);
          const int c_dim = cfg_.video_in_channels;
          const std::size_t base_row = ref_vid_rows_h.size();
          ref_vid_rows_h.resize(base_row + ref_hw * static_cast<std::size_t>(c_dim));
          for (std::size_t p = 0; p < ref_hw; ++p) {
            float* dst_row = ref_vid_rows_h.data() + base_row + p * static_cast<std::size_t>(c_dim);
            for (int ch = 0; ch < c_dim; ++ch) {
              dst_row[ch] = lat_chw[static_cast<std::size_t>(ch) * ref_hw + p];
            }
          }
          ref_specs.image_hw.push_back({ref_h, ref_w});
        }
      }
      stage.reset();
    };

    const bool overlap_vae = multi && has_i2v;
    std::exception_ptr vae_error;
    struct VaeThreadJoin {
      std::thread thread;
      ~VaeThreadJoin() noexcept {
        if (thread.joinable()) thread.join();
      }
    } vae_thread;
    if (overlap_vae) {
      vae_thread.thread = std::thread([&] {
        try {
          if (defer_first_frame_file) {
            engine::check_file(extras_.first_frame, "first_frame");
            first_frame_file_pic = engine::read_picture(extras_.first_frame);
            i2v_rgb = first_frame_file_pic.rgb.data();
            i2v_w = first_frame_file_pic.width;
            i2v_h = first_frame_file_pic.height;
          }
          run_vae_encode(mesh_->stream_of(0), mesh_->device_of(0), false);
        } catch (...) {
          vae_error = std::current_exception();
        }
      });
    }

    std::vector<__nv_bfloat16> text_feats_h;
    std::size_t text_feat_offset = 0;
    int l_text = 0;
    {
      qwen35::Encoder* tokenizer_enc = text_enc_.get();
      std::vector<std::unique_ptr<qwen35::Encoder>> encoders;
      int tap_layer = 0;
      int qwen_rank_begin = 0;
      int qwen_stages = 0;
      if (multi) {
        if (!text_meta_) {
          text_meta_ = std::make_shared<const checkpoint::Meta>(checkpoint::probe(text_encoder_path_));
        }
        const qwen35::Config qcfg = qwen35::Config::probe(*text_meta_);
        tap_layer = std::min(k_qwen35_feature_layer, qcfg.default_feature_layer());
        const int layer_count = tap_layer + 1;
        qwen_rank_begin = overlap_vae ? 1 : 0;
        qwen_stages = std::min(ranks - qwen_rank_begin, layer_count);
        encoders.resize(static_cast<std::size_t>(qwen_stages));
        int cursor = 0;
        for (int i = 0; i < qwen_stages; ++i) {
          const int remaining = layer_count - cursor;
          const int left = qwen_stages - i;
          const int count = (remaining + left - 1) / left;
          qwen35::OpenOptions qopts{};
          qopts.device = mesh_->device_of(qwen_rank_begin + i);
          qopts.layer_begin = cursor;
          qopts.layer_end = cursor + count;
          qopts.load_tokenizer = (i == 0);
          qopts.force_resident = true;
          qopts.shared_meta = text_meta_;
          encoders[static_cast<std::size_t>(i)] =
              qwen35::Encoder::open(text_encoder_path_, tokenizer_path_, qopts);
          cursor += count;
        }
        tokenizer_enc = encoders.front().get();
      } else if (!text_enc_) {
        qwen35::OpenOptions qopts{};
        qopts.device = device_;
        if (vram_budget_.has_value()) qopts.vram_budget_bytes = *vram_budget_;
        text_enc_ = qwen35::Encoder::open(text_encoder_path_, tokenizer_path_, qopts);
        tokenizer_enc = text_enc_.get();
      }
      TELA_CHECK(tokenizer_enc != nullptr && tokenizer_enc->tokenizer() != nullptr,
                 "magi2: Qwen3.5 encoder has no tokenizer");
      const std::string raw_prompt = in.prompt ? std::string(in.prompt) : std::string{};
      const std::string formatted = format_text(raw_prompt);
      if (!multi) tap_layer = std::min(k_qwen35_feature_layer, tokenizer_enc->default_feature_layer());
      const std::array<int, 1> taps = {tap_layer};
      qwen35::EncodeRequest er{};
      er.tap_layers = taps;
      er.apply_final_norm = false;

      TokenizedPrompt tok{};
      std::vector<qwen35::ImageRef> qimgs;
      if (has_refs) {
        if (!tokenizer_enc->has_vision()) {
          throw parse::ValidationError(
              "magi2: --ref image references require a Qwen3.5 safetensors checkpoint containing model.visual.* "
              "weights (e.g. qwen3.5_27b_w4a8_int.safetensors); the loaded text encoder has no vision tower",
              "text_encoder");
        }
        const qwen35::VisionConfig& vc = tokenizer_enc->config().vision;
        std::vector<RefSlot> ref_slots;
        ref_slots.reserve(ref_pics.size());
        for (const tela_picture& pic : ref_pics) {
          const auto [hb, wb] = vae::smart_resize_pixels(pic.height, pic.width, vc.patch_size, vc.spatial_merge);
          ref_slots.push_back(RefSlot{RefKind::image, hb / vc.patch_size, wb / vc.patch_size});
        }
        tok = tokenize_multimodal_prompt(*tokenizer_enc->tokenizer(), formatted, ref_slots, vc.spatial_merge);
        qimgs.reserve(tok.vision_spans.size());
        for (const VisionSpan& sp : tok.vision_spans) {
          const tela_picture& pic = ref_pics[static_cast<std::size_t>(sp.image_index)];
          qimgs.push_back(qwen35::ImageRef{pic.rgb, pic.width, pic.height, sp.token_offset, sp.grid_h, sp.grid_w});
        }
        er.ids = tok.ids;
        er.images = qimgs;
        er.pos_t = tok.pos_t;
        er.pos_h = tok.pos_h;
        er.pos_w = tok.pos_w;
      } else {
        tok = tokenize_prompt(*tokenizer_enc->tokenizer(), formatted);
        er.ids = tok.ids;
      }

      qwen35::EncodeResult enc_res{};
      if (multi) {
        const int stages = qwen_stages;
        std::vector<std::string> prep_errors(static_cast<std::size_t>(stages));
        std::vector<std::thread> loaders;
        loaders.reserve(static_cast<std::size_t>(stages));
        for (int i = 0; i < stages; ++i) {
          loaders.emplace_back([&, i] {
            try {
              const int qwen_rank = qwen_rank_begin + i;
              encoders[static_cast<std::size_t>(i)]->prepare_weights(static_cast<int>(er.ids.size()),
                                                                      mesh_->stream_of(qwen_rank));
            } catch (const std::exception& e) {
              prep_errors[static_cast<std::size_t>(i)] = e.what();
            }
          });
        }
        for (std::thread& loader : loaders) loader.join();
        for (int i = 0; i < stages; ++i) {
          TELA_CHECK(prep_errors[static_cast<std::size_t>(i)].empty(),
                     "magi2 mesh text encoder rank " + std::to_string(i) + ": " +
                         prep_errors[static_cast<std::size_t>(i)]);
        }
        std::vector<__nv_bfloat16> hidden;
        for (int i = 0; i < stages; ++i) {
          const int qwen_rank = qwen_rank_begin + i;
          qwen35::EncodeResult stage_res =
              encoders[static_cast<std::size_t>(i)]->encode_stage(er, hidden, mesh_->stream_of(qwen_rank));
          hidden = std::move(stage_res.taps[0]);
          encoders[static_cast<std::size_t>(i)]->evict();
        }
        enc_res.tokens = static_cast<int>(er.ids.size());
        enc_res.hidden = tokenizer_enc->config().hidden;
        enc_res.taps.push_back(std::move(hidden));
      } else {
        enc_res = text_enc_->encode(er, stream);
        text_enc_->evict();
      }
      TELA_CHECK(!enc_res.taps.empty() && enc_res.hidden == cfg_.text_in_channels,
                 "magi2: unexpected Qwen3.5 feature hidden dimension");
      const std::size_t start = std::min(tok.prompt_start, static_cast<std::size_t>(enc_res.tokens));
      l_text = enc_res.tokens - static_cast<int>(start);
      text_feat_offset = start * static_cast<std::size_t>(enc_res.hidden);
      text_feats_h = std::move(enc_res.taps[0]);
    }

    if (vae_thread.thread.joinable()) {
      vae_thread.thread.join();
      if (vae_error) std::rethrow_exception(vae_error);
    } else if (has_i2v || has_refs) {
      run_vae_encode(stream, device_, true);
    }

    if (deferred_dit_load_) {
      wait_deferred_mesh_load();
      deferred_load_guard.dismiss();
    }

    const double encode_ms = elapsed_ms(t_enc0);
    emit_progress(fn, ctx, TELA_STAGE_ENCODE_DONE, 1, 1);

    std::future<tela::magi2::TurboVAEDHostWeights> turbo_host_future;
    std::future<tela::magi2::AudioVaeHostWeights> audio_host_future;
    if (multi && is_decode_) {
      if (!extras_.turbo_vae.empty()) {
        const fs::path path = extras_.turbo_vae;
        turbo_host_future =
            std::async(std::launch::async, [path] { return tela::magi2::TurboVAEDHostWeights::prepare(path); });
      }
      if (!extras_.audio_vae.empty() && !extras_.audio_latent_stats.empty()) {
        const fs::path weights = extras_.audio_vae;
        const fs::path stats = extras_.audio_latent_stats;
        audio_host_future = std::async(std::launch::async,
                                       [weights, stats] { return tela::magi2::AudioVaeHostWeights::prepare(weights, stats); });
      }
    }

    const auto t_sample0 = Clock::now();
    const int n_ref_video =
        static_cast<int>(ref_vid_rows_h.size() / static_cast<std::size_t>(cfg_.video_in_channels));
    const ModalityPerm mperm = build_modality_perm(n_video, n_audio, l_text, 0, n_ref_video);
    const int total_rows = mperm.total_rows;
    const std::array<int, 3> sizes = mperm.sizes;
    const std::vector<MeshShard> shards = multi ? split_mesh_rows(sizes, ranks) : std::vector<MeshShard>{};

    const std::vector<RopeCoord> coords_h =
        build_multimodal_coords({lat_t, lat_h, lat_w}, req.fps, n_audio, l_text, ref_specs);
    TELA_CHECK(static_cast<int>(coords_h.size()) == total_rows, "magi2: multimodal coords row count mismatch");

    const std::size_t vid_elems = static_cast<std::size_t>(cfg_.video_in_channels) * static_cast<std::size_t>(n_video);
    const std::size_t vid_all_elems =
        static_cast<std::size_t>(cfg_.video_in_channels) * static_cast<std::size_t>(n_video + n_ref_video);
    const std::size_t aud_elems = static_cast<std::size_t>(n_audio) * static_cast<std::size_t>(cfg_.audio_in_channels);
    const std::vector<float> init_vid_h = sample_standard_normal(vid_elems, stream_seed(req.seed, "base_video"));
    const std::vector<float> init_aud_h = sample_standard_normal(aud_elems, stream_seed(req.seed, "base_audio"));

    std::size_t off = 0;
    auto take = [&](std::size_t bytes) -> std::size_t {
      off = checked::round_up(off, 256u);
      const std::size_t cur = off;
      off = checked::add(off, bytes);
      return cur;
    };
    const std::size_t o_vid_lat = take(vid_elems * sizeof(float));
    const std::size_t o_vid_rows = take(vid_all_elems * sizeof(float));
    const std::size_t o_v_vid_rows = take(vid_all_elems * sizeof(float));
    const std::size_t o_v_vid_lat = take(vid_elems * sizeof(float));
    const std::size_t o_aud_lat = take(aud_elems * sizeof(float));
    const std::size_t o_v_aud = take(aud_elems * sizeof(float));
    const std::size_t text_feat_elems = static_cast<std::size_t>(l_text) * std::size_t(cfg_.text_in_channels);
    const std::size_t o_text = take(text_feat_elems * sizeof(__nv_bfloat16));
    const std::size_t o_coords = take(coords_h.size() * sizeof(RopeCoord));
    const std::size_t o_raw_t = take(static_cast<std::size_t>(total_rows) * sizeof(float));
    const std::size_t o_perm = take(mperm.perm.size() * sizeof(std::int32_t));
    const std::size_t o_inv_perm = take(mperm.inv_perm.size() * sizeof(std::int32_t));
    const std::size_t o_first = take(has_i2v ? (first_frame_lat_h.size() * sizeof(float)) : 0u);
    prepare_arena(step_arena_, checked::round_up(off, 256u));

    auto* d_vid_lat = reinterpret_cast<float*>(step_arena_.at(o_vid_lat));
    auto* d_vid_rows = reinterpret_cast<float*>(step_arena_.at(o_vid_rows));
    auto* d_v_vid_rows = reinterpret_cast<float*>(step_arena_.at(o_v_vid_rows));
    auto* d_v_vid_lat = reinterpret_cast<float*>(step_arena_.at(o_v_vid_lat));
    auto* d_aud_lat = reinterpret_cast<float*>(step_arena_.at(o_aud_lat));
    auto* d_v_aud = reinterpret_cast<float*>(step_arena_.at(o_v_aud));
    auto* d_text = reinterpret_cast<__nv_bfloat16*>(step_arena_.at(o_text));
    auto* d_coords = reinterpret_cast<float*>(step_arena_.at(o_coords));
    auto* d_raw_t = reinterpret_cast<float*>(step_arena_.at(o_raw_t));
    auto* d_perm = reinterpret_cast<std::int32_t*>(step_arena_.at(o_perm));
    auto* d_inv_perm = reinterpret_cast<std::int32_t*>(step_arena_.at(o_inv_perm));
    auto* d_first = has_i2v ? reinterpret_cast<float*>(step_arena_.at(o_first)) : nullptr;

    PinnedUploader stage("magi2_step_stage");
    stage.upload(d_vid_lat, init_vid_h.data(), vid_elems * sizeof(float), stream);
    stage.upload(d_aud_lat, init_aud_h.data(), aud_elems * sizeof(float), stream);
    if (!ref_vid_rows_h.empty()) {
      stage.upload(d_vid_rows + vid_elems, ref_vid_rows_h.data(), ref_vid_rows_h.size() * sizeof(float), stream);
    }
    if (text_feat_elems > 0) {
      stage.upload(d_text, text_feats_h.data() + text_feat_offset, text_feat_elems * sizeof(__nv_bfloat16), stream);
    }
    stage.upload(d_coords, coords_h.data(), coords_h.size() * sizeof(RopeCoord), stream);
    stage.upload(d_perm, mperm.perm.data(), mperm.perm.size() * sizeof(std::int32_t), stream);
    stage.upload(d_inv_perm, mperm.inv_perm.data(), mperm.inv_perm.size() * sizeof(std::int32_t), stream);
    if (has_i2v) {
      stage.upload(d_first, first_frame_lat_h.data(), first_frame_lat_h.size() * sizeof(float), stream);
    }

    auto hold_first_frame = [&] {
      if (!has_i2v) return;
      const std::size_t hw_elems = static_cast<std::size_t>(lat_h) * static_cast<std::size_t>(lat_w);
      const std::size_t ch_stride = static_cast<std::size_t>(lat_t) * hw_elems;
      for (int c = 0; c < cfg_.video_in_channels; ++c) {
        CUDA_CHECK(cudaMemcpyAsync(d_vid_lat + static_cast<std::size_t>(c) * ch_stride,
                                   d_first + static_cast<std::size_t>(c) * hw_elems, hw_elems * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
      }
    };

    const bool want_spark = extras_.spark && extras_.spark_topk > 0.0f && extras_.spark_topk < 1.0f;
    const int video_rows_full = std::min(n_video, sizes[0]);
    const int spark_rows_hint =
        want_spark ? ((video_rows_full >= 2 * attn::tile && video_rows_full <= total_rows) ? video_rows_full
                                                                                       : total_rows)
                   : 0;
    const int dense_rows_hint =
        want_spark ? total_rows - (spark_rows_hint / attn::tile) * attn::tile : 0;
    constexpr std::size_t k_work_headroom = std::size_t(512) << 20;
    for (int attempt = 0; attempt < 2; ++attempt) {
      bool changed = false;
      for (int rank = 0; rank < ranks; ++rank) {
        Dit& d = multi ? mesh_dits_[static_cast<std::size_t>(rank)] : dit_;
        const int rdevice = multi ? mesh_->device_of(rank) : device_;
        const int rrows = multi ? shards[static_cast<std::size_t>(rank)].count : total_rows;
        const std::array<int, 3> rsizes =
            multi ? shards[static_cast<std::size_t>(rank)].sizes : sizes;
        const int kv_rows = multi ? total_rows : 0;
        const std::size_t delta_need = d.workspace_growth_bytes(
            rrows, rrows, rsizes, want_spark, kv_rows, multi ? ranks : 1, rank, multi ? total_rows : 0,
            dense_rows_hint);
        if (delta_need == 0u) continue;
        const auto vinfo = cuda::try_device_vram_info(rdevice);
        const std::size_t cur_w = d.weights().summary().vram_bytes;
        if (!vinfo.has_value() || cur_w == 0u) continue;
        const std::size_t required_free = checked::add(delta_need, k_work_headroom);
        if (vinfo->free_bytes >= required_free) continue;
        const std::size_t deficit = required_free - vinfo->free_bytes;
        const std::size_t target = (cur_w > deficit) ? (cur_w - deficit) : 0u;
        cudaStream_t rstream = multi ? mesh_->stream_of(rank) : stream;
        if (!d.rebudget(target, rstream)) continue;
        changed = true;
        if (strict_fastpath_ && d.weights().summary().tier1_partial_pin) {
          (void)d.rebudget(vram_budget_, rstream);
          throw std::runtime_error(
              "magi2: --strict-fastpath rejected Tier-1 partial-pin spillover during workspace auto-rebudget");
        }
      }
      if (!changed) break;
    }

    if (multi) {
      for (int rank = 0; rank < ranks; ++rank) {
        mesh_dits_[static_cast<std::size_t>(rank)].prepare_workspace(
            shards[static_cast<std::size_t>(rank)].count, shards[static_cast<std::size_t>(rank)].count,
            shards[static_cast<std::size_t>(rank)].sizes, want_spark, total_rows, ranks, rank, total_rows,
            dense_rows_hint);
      }
    } else {
      dit_.prepare_workspace(total_rows, total_rows, sizes, want_spark, 0, 1, 0, 0, dense_rows_hint);
    }

    std::vector<MeshIoLayout> mesh_layouts;
    std::vector<MeshIoBuffers> mesh_io;
    std::vector<MeshHeadBuffers> mesh_head;
    std::vector<__nv_bfloat16*> head_buf0_ptrs;
    std::vector<__nv_bfloat16*> head_buf1_ptrs;
    std::vector<__nv_bfloat16*> head_buf2_ptrs;
    std::vector<__nv_bfloat16*> head_buf3_ptrs;
    std::vector<__nv_bfloat16*> head_k_pack_ptrs;
    std::vector<__nv_bfloat16*> head_v_pack_ptrs;
    std::vector<float*> head_anchor_partial_ptrs;
    if (multi) {
      if (mesh_arena_devices_ != devices_) {
        release_mesh_p2p_states();
        for (Arena& arena : mesh_kv_arenas_) arena.release();
        for (Arena& arena : mesh_io_arenas_) arena.release();
        mesh_kv_arenas_.clear();
        mesh_io_arenas_.clear();
        mesh_kv_arenas_.resize(static_cast<std::size_t>(ranks));
        mesh_io_arenas_.resize(static_cast<std::size_t>(ranks));
        mesh_arena_devices_ = devices_;
      }
      mesh_layouts.resize(static_cast<std::size_t>(ranks));
      mesh_io.resize(static_cast<std::size_t>(ranks));
      mesh_head.resize(static_cast<std::size_t>(ranks));
      if (mesh_p2p_states_.size() != static_cast<std::size_t>(ranks)) {
        mesh_p2p_states_.clear();
        mesh_p2p_states_.resize(static_cast<std::size_t>(ranks));
      }
      head_buf0_ptrs.reserve(static_cast<std::size_t>(ranks));
      head_buf1_ptrs.reserve(static_cast<std::size_t>(ranks));
      head_buf2_ptrs.reserve(static_cast<std::size_t>(ranks));
      head_buf3_ptrs.reserve(static_cast<std::size_t>(ranks));
      head_k_pack_ptrs.reserve(static_cast<std::size_t>(ranks));
      head_v_pack_ptrs.reserve(static_cast<std::size_t>(ranks));
      head_anchor_partial_ptrs.reserve(static_cast<std::size_t>(ranks));
      if (mesh_stage_.size() != static_cast<std::size_t>(ranks)) {
        release_mesh_stage();
        mesh_stage_.resize(static_cast<std::size_t>(ranks));
      }
      const MeshHeadLayout head_layout = mesh_head_layout(cfg_, shards);
      for (int rank = 0; rank < ranks; ++rank) {
        const int dev = mesh_->device_of(rank);
        const gpu::DeviceGuard rg(dev);
        MeshP2pState& p2p = mesh_p2p_states_[static_cast<std::size_t>(rank)];
        if (!p2p.stream) {
          p2p.stream = gpu::Stream::create(true, false, true);
          p2p.stream2 = gpu::Stream::create(true, false, true);
          p2p.stream3 = gpu::Stream::create(true, false, true);
          p2p.stream4 = gpu::Stream::create(true, false, true);
          for (std::size_t i = 0; i < p2p.input_ready.size(); ++i) {
            p2p.input_ready[i] = gpu::Event::create();
            p2p.input_ready_handles[i] = p2p.input_ready[i].get();
          }
          p2p.pull_done = gpu::Event::create();
          p2p.pack_done = gpu::Event::create();
          p2p.output_join = gpu::Event::create();
          p2p.output_done = gpu::Event::create();
        }
        auto& head_arena = mesh_kv_arenas_[static_cast<std::size_t>(rank)];
        prepare_arena(head_arena, head_layout.total);
        mesh_head[static_cast<std::size_t>(rank)] = mesh_head_buffers(head_arena, head_layout);
        head_buf0_ptrs.push_back(mesh_head[static_cast<std::size_t>(rank)].buf0);
        head_buf1_ptrs.push_back(mesh_head[static_cast<std::size_t>(rank)].buf1);
        head_buf2_ptrs.push_back(mesh_head[static_cast<std::size_t>(rank)].buf2);
        head_buf3_ptrs.push_back(mesh_head[static_cast<std::size_t>(rank)].buf3);
        head_k_pack_ptrs.push_back(mesh_head[static_cast<std::size_t>(rank)].k_pack);
        head_v_pack_ptrs.push_back(mesh_head[static_cast<std::size_t>(rank)].v_pack);
        head_anchor_partial_ptrs.push_back(mesh_head[static_cast<std::size_t>(rank)].anchor_partial);
        mesh_layouts[static_cast<std::size_t>(rank)] =
            mesh_io_layout(shards[static_cast<std::size_t>(rank)], cfg_);
        auto& io_arena = mesh_io_arenas_[static_cast<std::size_t>(rank)];
        prepare_arena(io_arena, mesh_layouts[static_cast<std::size_t>(rank)].total);
        mesh_io[static_cast<std::size_t>(rank)] =
            mesh_io_buffers(io_arena, mesh_layouts[static_cast<std::size_t>(rank)]);
        auto rs = mesh_->stream_of(rank);
        if (!mesh_stage_[static_cast<std::size_t>(rank)]) {
          mesh_stage_[static_cast<std::size_t>(rank)] = std::make_unique<PinnedUploader>("magi2_mesh_stage");
        }
        PinnedUploader& stage_rank = *mesh_stage_[static_cast<std::size_t>(rank)];
        const MeshShard& sh = shards[static_cast<std::size_t>(rank)];
        if (sh.count > 0) {
          stage_rank.upload(mesh_io[static_cast<std::size_t>(rank)].coords, coords_h.data() + sh.start,
                            std::size_t(sh.count) * sizeof(RopeCoord), rs);
        }
        if (sh.sizes[2] > 0) {
          const std::size_t text_off = std::size_t(sh.text_start) * std::size_t(cfg_.text_in_channels);
          stage_rank.upload(mesh_io[static_cast<std::size_t>(rank)].text_in,
                            text_feats_h.data() + text_feat_offset + text_off,
                            std::size_t(sh.sizes[2]) * std::size_t(cfg_.text_in_channels) *
                                sizeof(__nv_bfloat16),
                            rs);
        }
        if (sh.count > 0) {
          std::vector<std::int32_t> identity(static_cast<std::size_t>(sh.count));
          for (int i = 0; i < sh.count; ++i) identity[static_cast<std::size_t>(i)] = i;
          stage_rank.upload(mesh_io[static_cast<std::size_t>(rank)].perm, identity.data(),
                            identity.size() * sizeof(std::int32_t), rs);
          gpu::sync_setup(rs);
        }
      }
    }
    const Schedule sched = dual_shift_steps(req.steps, req.shift, req.audio_shift);
    std::vector<float> raw_t_h(static_cast<std::size_t>(total_rows), 0.0f);
    std::vector<double> step_ms;
    step_ms.reserve(static_cast<std::size_t>(req.steps));

    ForwardInput fwd{};
    fwd.video_rows_f32 = d_vid_rows;
    fwd.audio_rows_f32 = d_aud_lat;
    fwd.text_rows_bf16 = d_text;
    fwd.coords_f32 = d_coords;
    fwd.raw_t_f32 = d_raw_t;
    fwd.perm = d_perm;
    fwd.inv_perm = d_inv_perm;
    fwd.video_out_f32 = d_v_vid_rows;
    fwd.audio_out_f32 = d_v_aud;
    fwd.total_rows = total_rows;
    fwd.valid_rows = total_rows;
    fwd.main_video_rows = n_video;
    fwd.sizes = sizes;
    fwd.fps_mode = (req.fps == 25.0f) ? 25 : 12;
    fwd.spark_enabled = extras_.spark;
    fwd.spark_topk = extras_.spark_topk;
    fwd.dense_rows = dense_rows_hint;

    for (int step = 0; step < req.steps; ++step) {
      throw_if_cancelled(cancel_flag_);
      const auto ts0 = Clock::now();
      hold_first_frame();

      const std::vector<float> vt = step_video_times(sched.video_ts[static_cast<std::size_t>(step)], lat_t, has_i2v);
      const int hw = lat_h * lat_w;
      for (int t = 0; t < lat_t; ++t) {
        std::fill_n(raw_t_h.data() + static_cast<std::size_t>(t) * hw, hw, vt[static_cast<std::size_t>(t)]);
      }
      std::fill_n(raw_t_h.data() + n_video, n_audio, sched.audio_ts[static_cast<std::size_t>(step)]);
      std::fill_n(raw_t_h.data() + n_video + n_audio, total_rows - n_video - n_audio, 0.0f);
      if (!multi) stage.upload(d_raw_t, raw_t_h.data(), raw_t_h.size() * sizeof(float), stream);

      tela::magi2::ops::patchify_video(d_vid_lat, d_vid_rows, cfg_.video_in_channels, lat_t, lat_h, lat_w,
                                       cfg_.video_in_channels, stream);
      const float step_sigma = sched.video_ts[static_cast<std::size_t>(step)];
      fwd.sigma = step_sigma;
      if (multi) {
        gpu::sync_setup(stream);
        std::vector<ForwardInput> mfwd(static_cast<std::size_t>(ranks));
        std::vector<MeshForward> mforward(static_cast<std::size_t>(ranks));
        MeshBarrier barrier(ranks);
        std::vector<int> row_starts(static_cast<std::size_t>(ranks));
        std::vector<int> row_counts(static_cast<std::size_t>(ranks));
        std::vector<cudaEvent_t> pack_done_handles(static_cast<std::size_t>(ranks));
        std::vector<cudaEvent_t> output_done_handles(static_cast<std::size_t>(ranks));
        for (int rank = 0; rank < ranks; ++rank) {
          pack_done_handles[static_cast<std::size_t>(rank)] =
              mesh_p2p_states_[static_cast<std::size_t>(rank)].pack_done.get();
          output_done_handles[static_cast<std::size_t>(rank)] =
              mesh_p2p_states_[static_cast<std::size_t>(rank)].output_done.get();
        }
        for (int rank = 0; rank < ranks; ++rank) {
          const MeshShard& sh = shards[static_cast<std::size_t>(rank)];
          MeshIoBuffers& io = mesh_io[static_cast<std::size_t>(rank)];
          const int dev = mesh_->device_of(rank);
          auto rs = mesh_->stream_of(rank);
          row_starts[static_cast<std::size_t>(rank)] = sh.start;
          row_counts[static_cast<std::size_t>(rank)] = sh.count;
          {
            const gpu::DeviceGuard rg(dev);
            if (sh.sizes[0] > 0) {
              const float* src = d_vid_rows + std::size_t(sh.video_start) * std::size_t(cfg_.video_in_channels);
              const std::size_t bytes =
                  std::size_t(sh.sizes[0]) * std::size_t(cfg_.video_in_channels) * sizeof(float);
              if (dev == device_) {
                CUDA_CHECK(cudaMemcpyAsync(io.video_in, src, bytes, cudaMemcpyDeviceToDevice, rs));
              } else {
                CUDA_CHECK(cudaMemcpyPeerAsync(io.video_in, dev, src, device_, bytes, rs));
              }
            }
            if (sh.sizes[1] > 0) {
              const float* src = d_aud_lat + std::size_t(sh.audio_start) * std::size_t(cfg_.audio_in_channels);
              const std::size_t bytes =
                  std::size_t(sh.sizes[1]) * std::size_t(cfg_.audio_in_channels) * sizeof(float);
              if (dev == device_) {
                CUDA_CHECK(cudaMemcpyAsync(io.audio_in, src, bytes, cudaMemcpyDeviceToDevice, rs));
              } else {
                CUDA_CHECK(cudaMemcpyPeerAsync(io.audio_in, dev, src, device_, bytes, rs));
              }
            }
            if (sh.count > 0) {
              mesh_stage_[static_cast<std::size_t>(rank)]->upload(
                  io.raw_t, raw_t_h.data() + sh.start, std::size_t(sh.count) * sizeof(float), rs);
            }
          }
          ForwardInput& f = mfwd[static_cast<std::size_t>(rank)];
          f.video_rows_f32 = io.video_in;
          f.audio_rows_f32 = io.audio_in;
          f.text_rows_bf16 = io.text_in;
          f.coords_f32 = io.coords;
          f.raw_t_f32 = io.raw_t;
          f.perm = io.perm;
          f.inv_perm = io.perm;
          f.video_out_f32 = io.video_out;
          f.audio_out_f32 = io.audio_out;
          f.total_rows = sh.count;
          f.valid_rows = sh.count;
          f.main_video_rows = sh.sizes[0];
          f.sizes = sh.sizes;
          f.fps_mode = fwd.fps_mode;
          f.sigma = step_sigma;
          f.spark_enabled = want_spark;
          f.spark_topk = extras_.spark_topk;
          f.dense_rows = dense_rows_hint;
          f.kv_rows = total_rows;
          f.mesh_rank = rank;
          f.mesh_ranks = ranks;
          f.mesh_total_rows = total_rows;
          MeshForward& m = mforward[static_cast<std::size_t>(rank)];
          m.mesh = mesh_.get();
          m.rank = rank;
          m.total_rows = total_rows;
          m.full_sizes = sizes;
          m.full_main_video_rows = n_video;
          m.row_start = sh.start;
          m.row_count = sh.count;
          m.row_starts = &row_starts;
          m.row_counts = &row_counts;
          m.buf0 = mesh_head[static_cast<std::size_t>(rank)].buf0;
          m.buf1 = mesh_head[static_cast<std::size_t>(rank)].buf1;
          m.buf2 = mesh_head[static_cast<std::size_t>(rank)].buf2;
          m.buf3 = mesh_head[static_cast<std::size_t>(rank)].buf3;
          m.k_pack = mesh_head[static_cast<std::size_t>(rank)].k_pack;
          m.v_pack = mesh_head[static_cast<std::size_t>(rank)].v_pack;
          m.k_full = mesh_head[static_cast<std::size_t>(rank)].k_full;
          m.v_full = mesh_head[static_cast<std::size_t>(rank)].v_full;
          m.anchor_partial = mesh_head[static_cast<std::size_t>(rank)].anchor_partial;
          m.anchor_exchange = mesh_head[static_cast<std::size_t>(rank)].anchor_exchange;
          m.anchor = mesh_head[static_cast<std::size_t>(rank)].anchor;
          m.buf0_all = &head_buf0_ptrs;
          m.buf1_all = &head_buf1_ptrs;
          m.buf2_all = &head_buf2_ptrs;
          m.buf3_all = &head_buf3_ptrs;
          m.k_pack_all = &head_k_pack_ptrs;
          m.v_pack_all = &head_v_pack_ptrs;
          m.anchor_partial_all = &head_anchor_partial_ptrs;
          MeshP2pState& p2p = mesh_p2p_states_[static_cast<std::size_t>(rank)];
          m.p2p_stream = p2p.stream.get();
          m.p2p_stream2 = p2p.stream2.get();
          m.p2p_stream3 = p2p.stream3.get();
          m.p2p_stream4 = p2p.stream4.get();
          m.p2p_pull_done = p2p.pull_done.get();
          m.p2p_input_ready = p2p.input_ready_handles.data();
          m.p2p_pack_done = p2p.pack_done.get();
          m.p2p_pack_done_all = pack_done_handles.data();
          m.p2p_output_join = p2p.output_join.get();
          m.p2p_output_done = p2p.output_done.get();
          m.p2p_output_done_all = output_done_handles.data();
          m.barrier = &barrier;
          f.mesh = &m;
        }
        std::vector<std::thread> drivers;
        drivers.reserve(static_cast<std::size_t>(ranks));
        std::vector<std::string> failures(static_cast<std::size_t>(ranks));
        for (int rank = 0; rank < ranks; ++rank) {
          drivers.emplace_back([&, rank] {
            try {
              const gpu::DeviceGuard rg(mesh_->device_of(rank));
              mesh_dits_[static_cast<std::size_t>(rank)].forward(
                  mfwd[static_cast<std::size_t>(rank)], mesh_->stream_of(rank));
              mesh_->sync_rank(rank);
            } catch (const std::exception& e) {
              failures[static_cast<std::size_t>(rank)] = e.what();
              barrier.fail(failures[static_cast<std::size_t>(rank)]);
            } catch (...) {
              failures[static_cast<std::size_t>(rank)] = "unknown error";
              barrier.fail(failures[static_cast<std::size_t>(rank)]);
            }
          });
        }
        for (std::thread& driver : drivers) driver.join();
        for (int rank = 0; rank < ranks; ++rank) {
          if (!failures[static_cast<std::size_t>(rank)].empty()) {
            throw std::runtime_error("magi2 mesh rank " + std::to_string(rank) + ": " +
                                     failures[static_cast<std::size_t>(rank)]);
          }
        }
        for (int rank = 0; rank < ranks; ++rank) {
          const MeshShard& sh = shards[static_cast<std::size_t>(rank)];
          const MeshIoBuffers& io = mesh_io[static_cast<std::size_t>(rank)];
          const int dev = mesh_->device_of(rank);
          if (sh.sizes[0] > 0) {
            float* dst = d_v_vid_rows + std::size_t(sh.video_start) * std::size_t(cfg_.video_in_channels);
            const std::size_t bytes =
                std::size_t(sh.sizes[0]) * std::size_t(cfg_.video_in_channels) * sizeof(float);
            if (dev == device_) {
              CUDA_CHECK(cudaMemcpyAsync(dst, io.video_out, bytes, cudaMemcpyDeviceToDevice, stream));
            } else {
              CUDA_CHECK(cudaMemcpyPeerAsync(dst, device_, io.video_out, dev, bytes, stream));
            }
          }
          if (sh.sizes[1] > 0) {
            float* dst = d_v_aud + std::size_t(sh.audio_start) * std::size_t(cfg_.audio_in_channels);
            const std::size_t bytes =
                std::size_t(sh.sizes[1]) * std::size_t(cfg_.audio_in_channels) * sizeof(float);
            if (dev == device_) {
              CUDA_CHECK(cudaMemcpyAsync(dst, io.audio_out, bytes, cudaMemcpyDeviceToDevice, stream));
            } else {
              CUDA_CHECK(cudaMemcpyPeerAsync(dst, device_, io.audio_out, dev, bytes, stream));
            }
          }
        }
      } else {
        dit_.forward(fwd, stream);
      }
      tela::magi2::ops::unpatchify_video(d_v_vid_rows, d_v_vid_lat, cfg_.video_in_channels, lat_t, lat_h, lat_w,
                                         cfg_.video_in_channels, stream);

      const float dt_v = sched.video_ts[static_cast<std::size_t>(step)] - sched.video_ts[static_cast<std::size_t>(step + 1)];
      const float dt_a = sched.audio_ts[static_cast<std::size_t>(step)] - sched.audio_ts[static_cast<std::size_t>(step + 1)];
      tela::magi2::ops::euler_step_f32(d_vid_lat, d_v_vid_lat, dt_v, vid_elems, stream);
      tela::magi2::ops::euler_step_f32(d_aud_lat, d_v_aud, dt_a, aud_elems, stream);
      hold_first_frame();

      gpu::sync_setup(stream);
      step_ms.push_back(elapsed_ms(ts0));
      emit_progress(fn, ctx, TELA_STAGE_STEP_X0, step + 1, req.steps, cfg_.num_layers, cfg_.num_layers, req.width,
                    req.height, lat_t);
    }

    const double sample_ms = elapsed_ms(t_sample0);

    engine::RenderResult res{};
    res.width = req.width;
    res.height = req.height;
    res.fps = req.fps;
    res.latent_c = cfg_.video_in_channels;
    res.latent_t = lat_t;
    res.latent_h = lat_h;
    res.latent_w = lat_w;
    res.latent.resize(vid_elems);
    res.audio_latent.resize(aud_elems);
    res.audio_latent_shape = {1, n_audio, cfg_.audio_in_channels, 0};
    res.audio_latent_ndim = 3;
    stage.download(res.latent.data(), d_vid_lat, vid_elems * sizeof(float), stream);
    stage.download(res.audio_latent.data(), d_aud_lat, aud_elems * sizeof(float), stream);

    const auto t_dec0 = Clock::now();
    if (is_decode_) {
      emit_progress(fn, ctx, TELA_STAGE_DECODE_START, 0, 1);
      const bool need_video_dec = !extras_.turbo_vae.empty();
      const bool need_audio_dec = !extras_.audio_vae.empty() && !extras_.audio_latent_stats.empty();
      if (need_video_dec || need_audio_dec) {
        constexpr std::size_t k_decode_headroom_bytes = std::size_t(5) << 30;
        std::size_t decode_need = k_decode_headroom_bytes;
        if (need_video_dec) {
          const int dec_frames = tela::magi2::TurboVAED::output_frames(lat_t);
          const std::size_t est_out_bytes =
              checked::mul(checked::mul(static_cast<std::size_t>(dec_frames) * 3u,
                                        static_cast<std::size_t>(req.height) * static_cast<std::size_t>(req.width)),
                           sizeof(float));
          decode_need = std::max(decode_need, checked::mul(est_out_bytes, std::size_t(4)));
        }
        const auto vinfo = cuda::try_device_vram_info(device_);
        if (vram_budget_.has_value() || !vinfo.has_value() || vinfo->free_bytes < decode_need) {
          free_dit_vram(stream);
          is_parked_ = true;
        }
      }

      tela::magi2::TurboVAEDConfig mesh_vcfg{};
      std::vector<tela::magi2::TurboVAEDChunk> mesh_chunks;
      int mesh_nchunks = 0;
      bool mesh_chunks_eligible = false;
      std::optional<tela::magi2::TurboVAEDHostWeights> turbo_host;
      if (need_video_dec && multi) {
        if (turbo_host_future.valid()) {
          turbo_host.emplace(turbo_host_future.get());
        } else {
          turbo_host.emplace(tela::magi2::TurboVAEDHostWeights::prepare(extras_.turbo_vae));
        }
        mesh_vcfg = turbo_host->config();
        mesh_chunks = tela::magi2::TurboVAED::chunk_layout(mesh_vcfg, lat_t);
        mesh_nchunks = static_cast<int>(mesh_chunks.size());
        mesh_chunks_eligible = mesh_nchunks > 1 && mesh_nchunks <= ranks;
      }
      struct AudioDecodeResult {
        std::vector<float> planar;
        int samples = 0;
      };
      std::future<AudioDecodeResult> audio_future;
      bool audio_parallel = false;
      std::shared_ptr<std::promise<void>> audio_allocated;
      std::future<void> audio_allocated_future;
      std::optional<tela::magi2::AudioVaeHostWeights> audio_host;
      if (need_audio_dec && mesh_chunks_eligible && mesh_nchunks < ranks) {
        if (audio_host_future.valid()) {
          audio_host.emplace(audio_host_future.get());
        } else {
          audio_host.emplace(tela::magi2::AudioVaeHostWeights::prepare(extras_.audio_vae, extras_.audio_latent_stats));
        }
        audio_parallel = true;
        const int audio_rank = mesh_nchunks;
        const int audio_dev = mesh_->device_of(audio_rank);
        const cudaStream_t audio_stream = mesh_->stream_of(audio_rank);
        audio_allocated = std::make_shared<std::promise<void>>();
        audio_allocated_future = audio_allocated->get_future();
        audio_future = std::async(std::launch::async, [&, audio_dev, audio_stream, audio_allocated]() -> AudioDecodeResult {
          const gpu::DeviceGuard dg(audio_dev);
          std::unique_ptr<tela::magi2::AudioVae> avae = tela::magi2::AudioVae::load(*audio_host, audio_stream);
          const int samples = avae->config().output_samples(n_audio);
          const std::size_t out_bytes = static_cast<std::size_t>(2) * samples * sizeof(float);
          const std::size_t ws_bytes = avae->scratch_bytes(n_audio);
          const std::size_t lat_bytes = std::size_t(aud_elems) * sizeof(float);
          const std::size_t out_off = checked::round_up(lat_bytes, 256u);
          const std::size_t ws_off = checked::round_up(out_off + out_bytes, 256u);
          const std::size_t arena_bytes = checked::round_up(ws_off + ws_bytes, 256u);
          Arena arena;
          prepare_arena(arena, arena_bytes);
          auto* d_lat = reinterpret_cast<float*>(arena.at(0));
          auto* d_stereo = reinterpret_cast<float*>(arena.at(out_off));
          audio_allocated->set_value();
          CUDA_CHECK(cudaMemcpyPeerAsync(d_lat, audio_dev, d_aud_lat, device_, lat_bytes, audio_stream));
          nn::Ctx actx = nn::Ctx::over(arena.at(ws_off), ws_bytes, audio_stream);
          avae->decode(actx, d_lat, n_audio, d_stereo, audio_stream);
          AudioDecodeResult out{};
          out.samples = samples;
          out.planar.resize(static_cast<std::size_t>(2) * samples);
          CUDA_CHECK(cudaMemcpyAsync(out.planar.data(), d_stereo, out_bytes, cudaMemcpyDeviceToHost, audio_stream));
          gpu::sync_setup(audio_stream);
          avae->free_vram(audio_stream);
          arena.release();
          return out;
        });
        audio_allocated.reset();
      }

      if (need_video_dec) {
        const int dec_frames = tela::magi2::TurboVAED::output_frames(lat_t);
        const std::size_t frame_hw = static_cast<std::size_t>(req.height) * static_cast<std::size_t>(req.width);
        const std::size_t out_floats = static_cast<std::size_t>(dec_frames) * 3u * frame_hw;
        const std::size_t out_bytes = out_floats * sizeof(float);
        std::unique_ptr<float[]> rgb_tchw(new float[out_floats]);
        std::vector<std::unique_ptr<float[]>> mesh_decoded_frames;
        bool decoded_mesh = false;
        if (mesh_chunks_eligible) {
          const std::vector<tela::magi2::TurboVAEDChunk>& chunks = mesh_chunks;
          const int nchunks = mesh_nchunks;
          {
            decoded_mesh = true;
            std::vector<int> chunk_devices(static_cast<std::size_t>(nchunks));
            for (int i = 0; i < nchunks; ++i) chunk_devices[static_cast<std::size_t>(i)] = mesh_->device_of(i);
            TELA_CHECK(turbo_host.has_value(), "magi2: missing prepared TurboVAED host weights");
            std::vector<std::unique_ptr<tela::magi2::TurboVAED>> vaes =
                tela::magi2::TurboVAED::load_replicas(*turbo_host, chunk_devices);
            const std::size_t ws_bytes = vaes[0]->scratch_bytes(lat_t, lat_h, lat_w);
            const std::size_t vid_bytes = std::size_t(vid_elems) * sizeof(float);
            const std::size_t rgb_off = checked::round_up(vid_bytes, 256u);
            struct ChunkBuffers {
              float* latent = nullptr;
              float* rgb = nullptr;
              void* ws = nullptr;
            };
            std::vector<Arena> arenas(static_cast<std::size_t>(nchunks));
            std::vector<ChunkBuffers> buffers(static_cast<std::size_t>(nchunks));
            std::vector<std::unique_ptr<float[]>> chunk_host(static_cast<std::size_t>(nchunks));
            std::vector<std::string> errors(static_cast<std::size_t>(nchunks));
            for (int i = 0; i < nchunks; ++i) {
              const gpu::DeviceGuard dg(mesh_->device_of(i));
              const int frames = chunks[static_cast<std::size_t>(i)].keep_frames;
              const std::size_t rgb_bytes = std::size_t(frames) * 3u * frame_hw * sizeof(float);
              const std::size_t ws_off = checked::round_up(rgb_off + rgb_bytes, 256u);
              const std::size_t arena_bytes = checked::round_up(ws_off + ws_bytes, 256u);
              Arena& arena = arenas[static_cast<std::size_t>(i)];
              prepare_arena(arena, arena_bytes);
              ChunkBuffers& tb = buffers[static_cast<std::size_t>(i)];
              tb.latent = reinterpret_cast<float*>(arena.at(0));
              tb.rgb = reinterpret_cast<float*>(arena.at(rgb_off));
              tb.ws = arena.at(ws_off);
              chunk_host[static_cast<std::size_t>(i)] =
                  std::unique_ptr<float[]>(new float[std::size_t(frames) * 3u * frame_hw]);
            }
            if (audio_allocated_future.valid()) audio_allocated_future.wait();
            std::vector<std::thread> workers;
            workers.reserve(static_cast<std::size_t>(nchunks));
            for (int i = 0; i < nchunks; ++i) {
              workers.emplace_back([&, i] {
                try {
                  const int dev = mesh_->device_of(i);
                  const gpu::DeviceGuard dg(dev);
                  const cudaStream_t s = i == 0 ? stream : mesh_->stream_of(i);
                  ChunkBuffers& tb = buffers[static_cast<std::size_t>(i)];
                  if (dev == device_) {
                    CUDA_CHECK(cudaMemcpyAsync(tb.latent, d_vid_lat, vid_bytes, cudaMemcpyDeviceToDevice, s));
                  } else {
                    CUDA_CHECK(cudaMemcpyPeerAsync(tb.latent, dev, d_vid_lat, device_, vid_bytes, s));
                  }
                  nn::Ctx dctx = nn::Ctx::over(tb.ws, ws_bytes, s);
                  vaes[static_cast<std::size_t>(i)]->decode_chunk(dctx, tb.latent, lat_t, lat_h, lat_w, tb.rgb, i, s);
                  const int frames = chunks[static_cast<std::size_t>(i)].keep_frames;
                  const std::size_t rgb_bytes = std::size_t(frames) * 3u * frame_hw * sizeof(float);
                  CUDA_CHECK(cudaMemcpyAsync(chunk_host[static_cast<std::size_t>(i)].get(), tb.rgb, rgb_bytes,
                                             cudaMemcpyDeviceToHost, s));
                  gpu::sync_setup(s);
                } catch (const std::exception& e) {
                  errors[static_cast<std::size_t>(i)] = e.what();
                }
              });
            }
            for (std::thread& worker : workers) worker.join();
            for (int i = 0; i < nchunks; ++i) {
              TELA_CHECK(errors[static_cast<std::size_t>(i)].empty(),
                         "magi2 mesh decode chunk " + std::to_string(i) + ": " +
                             errors[static_cast<std::size_t>(i)]);
            }
            mesh_decoded_frames = std::move(chunk_host);
            for (int i = 0; i < nchunks; ++i) {
              const int dev = mesh_->device_of(i);
              const gpu::DeviceGuard dg(dev);
              arenas[static_cast<std::size_t>(i)].release();
            }
            vaes.clear();
          }
        }
        if (!decoded_mesh) {
          if (!turbo_vae_) {
            turbo_vae_ = turbo_host.has_value() ? tela::magi2::TurboVAED::load(*turbo_host, stream)
                                                : tela::magi2::TurboVAED::load(extras_.turbo_vae, stream);
          }
          const std::size_t ws_bytes = turbo_vae_->scratch_bytes(lat_t, lat_h, lat_w);
          prepare_arena(codec_arena_, checked::round_up(out_bytes, 256u) + checked::round_up(ws_bytes, 256u));
          auto* d_rgb_tchw = reinterpret_cast<float*>(codec_arena_.at(0));
          void* d_ws = codec_arena_.at(checked::round_up(out_bytes, 256u));
          nn::Ctx dctx = nn::Ctx::over(d_ws, ws_bytes, stream);
          turbo_vae_->decode(dctx, d_vid_lat, lat_t, lat_h, lat_w, d_rgb_tchw, stream);
          stage.download(rgb_tchw.get(), d_rgb_tchw, out_bytes, stream);
        }

        const int total_frames = dec_frames + len.tail;
        res.frame_count = total_frames;
        res.frames.resize(static_cast<std::size_t>(total_frames) * frame_hw * 3u);
        std::vector<const float*> frame_sources(static_cast<std::size_t>(dec_frames));
        if (decoded_mesh) {
          for (int i = 0; i < mesh_nchunks; ++i) {
            const tela::magi2::TurboVAEDChunk& chunk = mesh_chunks[static_cast<std::size_t>(i)];
            const float* src = mesh_decoded_frames[static_cast<std::size_t>(i)].get();
            for (int f = 0; f < chunk.keep_frames; ++f) {
              frame_sources[static_cast<std::size_t>(chunk.out_frame_off + f)] =
                  src + static_cast<std::size_t>(f) * 3u * frame_hw;
            }
          }
        } else {
          for (int f = 0; f < dec_frames; ++f) {
            frame_sources[static_cast<std::size_t>(f)] = rgb_tchw.get() + static_cast<std::size_t>(f) * 3u * frame_hw;
          }
        }
        constexpr int kFrameConvertWorkers = 16;
        const int convert_workers = std::min(kFrameConvertWorkers, dec_frames);
        auto convert_range = [&](int worker) {
          const int begin = dec_frames * worker / convert_workers;
          const int end = dec_frames * (worker + 1) / convert_workers;
          for (int f = begin; f < end; ++f) {
            const float* src_f = frame_sources[static_cast<std::size_t>(f)];
            std::uint8_t* dst_f = res.frames.data() + static_cast<std::size_t>(f) * frame_hw * 3u;
            for (std::size_t i = 0; i < frame_hw; ++i) {
              for (int c = 0; c < 3; ++c) {
                const float v = std::clamp(src_f[static_cast<std::size_t>(c) * frame_hw + i] * 0.5f + 0.5f, 0.0f, 1.0f);
                dst_f[i * 3u + static_cast<std::size_t>(c)] = static_cast<std::uint8_t>(std::lround(v * 255.0f));
              }
            }
          }
        };
        std::array<std::thread, kFrameConvertWorkers - 1> converters;
        for (int worker = 1; worker < convert_workers; ++worker) {
          converters[static_cast<std::size_t>(worker - 1)] = std::thread([&, worker] { convert_range(worker); });
        }
        convert_range(0);
        for (int worker = 1; worker < convert_workers; ++worker) {
          converters[static_cast<std::size_t>(worker - 1)].join();
        }
        for (int extra = 0; extra < len.tail; ++extra) {
          const std::byte* last = reinterpret_cast<const std::byte*>(res.frames.data() +
                                                                     static_cast<std::size_t>(dec_frames - 1) * frame_hw * 3u);
          std::byte* dst = reinterpret_cast<std::byte*>(res.frames.data() +
                                                        static_cast<std::size_t>(dec_frames + extra) * frame_hw * 3u);
          std::memcpy(dst, last, frame_hw * 3u);
        }
        if (!decoded_mesh) {
          turbo_vae_->free_vram(stream);
          turbo_vae_.reset();
          codec_arena_.release();
        }
      }

      if (audio_parallel) {
        AudioDecodeResult decoded_audio = audio_future.get();
        res.audio_rate = tela::magi2::AudioVae::k_sample_rate;
        res.audio.resize(static_cast<std::size_t>(2) * decoded_audio.samples);
        for (int i = 0; i < decoded_audio.samples; ++i) {
          res.audio[static_cast<std::size_t>(i) * 2u + 0u] = decoded_audio.planar[static_cast<std::size_t>(i)];
          res.audio[static_cast<std::size_t>(i) * 2u + 1u] =
              decoded_audio.planar[static_cast<std::size_t>(decoded_audio.samples + i)];
        }
      }
      if (need_audio_dec && !audio_parallel) {
        if (!audio_vae_) {
          audio_vae_ = tela::magi2::AudioVae::load(extras_.audio_vae, extras_.audio_latent_stats, stream);
        }
        const int samples = audio_vae_->config().output_samples(n_audio);
        const std::size_t out_bytes = static_cast<std::size_t>(2) * samples * sizeof(float);
        const std::size_t ws_bytes = audio_vae_->scratch_bytes(n_audio);
        prepare_arena(codec_arena_, checked::round_up(out_bytes, 256u) + checked::round_up(ws_bytes, 256u));
        auto* d_stereo = reinterpret_cast<float*>(codec_arena_.at(0));
        void* d_ws = codec_arena_.at(checked::round_up(out_bytes, 256u));
        nn::Ctx actx = nn::Ctx::over(d_ws, ws_bytes, stream);
        audio_vae_->decode(actx, d_aud_lat, n_audio, d_stereo, stream);
        std::vector<float> planar(static_cast<std::size_t>(2) * samples);
        stage.download(planar.data(), d_stereo, out_bytes, stream);
        res.audio_rate = tela::magi2::AudioVae::k_sample_rate;
        res.audio.resize(static_cast<std::size_t>(2) * samples);
        for (int i = 0; i < samples; ++i) {
          res.audio[static_cast<std::size_t>(i) * 2u + 0u] = planar[static_cast<std::size_t>(i)];
          res.audio[static_cast<std::size_t>(i) * 2u + 1u] = planar[static_cast<std::size_t>(samples + i)];
        }
        audio_vae_->free_vram(stream);
        audio_vae_.reset();
        codec_arena_.release();
      }
      emit_progress(fn, ctx, TELA_STAGE_DECODE_DONE, 1, 1);
    }

    res.encode_ms = encode_ms;
    res.sample_ms = sample_ms;
    res.decode_ms = elapsed_ms(t_dec0);
    res.restore_ms = restore_ms;
    res.step_ms = std::move(step_ms);
    return res;
  }

  void free_vram(cudaStream_t stream) override {
    const gpu::DeviceGuard dg(device_);
    if (stream) gpu::drain_teardown(stream);
    if (text_enc_) text_enc_->evict();
    if (turbo_vae_) {
      turbo_vae_->free_vram(stream);
      turbo_vae_.reset();
    }
    if (audio_vae_) {
      audio_vae_->free_vram(stream);
      audio_vae_.reset();
    }
    step_arena_.release();
    codec_arena_.release();
    if (any_dit_loaded()) {
      free_dit_vram(stream);
      is_parked_ = true;
    }
  }

  void release_vram(cudaStream_t stream) noexcept override { release_vram_impl(stream); }

 private:
  bool mesh_active() const noexcept { return !mesh_dits_.empty(); }
  const Dit& primary_dit() const noexcept { return mesh_active() ? mesh_dits_.front() : dit_; }
  bool any_dit_loaded() const noexcept { return primary_dit().is_loaded(); }

  void start_deferred_mesh_load() {
    if (!deferred_dit_load_ || deferred_load_.valid()) return;
    const std::shared_ptr<const checkpoint::Meta> meta = pending_checkpoint_meta_;
    deferred_load_ = std::async(std::launch::async, [this, meta] {
      const int ranks = mesh_->size();
      WeightLoadOptions base{};
      base.vram_budget_bytes = vram_budget_;
      base.vram_work_reserve_bytes = std::size_t(6) << 30;
      base.host_pin_budget_bytes = host_pin_budget_;
      base.host_weights = extras_.host_weights;
      base.config_json = extras_.dit_config;
      auto resident_stage = std::make_unique<SharedResidentStage>(ranks);
      std::vector<std::string> load_errors(static_cast<std::size_t>(ranks));
      std::vector<std::thread> loaders;
      loaders.reserve(static_cast<std::size_t>(ranks));
      for (int rank = 0; rank < ranks; ++rank) {
        loaders.emplace_back([&, rank] {
          try {
            SharedResidentStage::Participant participant(*resident_stage, rank);
            set_thread_checkpoint_meta(meta);
            const gpu::DeviceGuard rg(mesh_->device_of(rank));
            gpu::Stream load_stream = gpu::Stream::create(true, true);
            WeightLoadOptions lo = base;
            lo.device = mesh_->device_of(rank);
            lo.moe_shard_rank = rank;
            lo.moe_shard_count = ranks;
            mesh_dits_[static_cast<std::size_t>(rank)].load(ckpt_path_, lo, profile_, load_stream.get());
            if (strict_fastpath_ &&
                mesh_dits_[static_cast<std::size_t>(rank)].weights().summary().tier1_partial_pin) {
              throw std::runtime_error(
                  "magi2: --strict-fastpath rejected Tier-1 partial-pin spillover to Tier-2 NVMe");
            }
            mesh_dits_[static_cast<std::size_t>(rank)].set_cuda_graph(cuda_graph_);
            mesh_dits_[static_cast<std::size_t>(rank)].set_cancel_flag(cancel_flag_);
            mesh_dits_[static_cast<std::size_t>(rank)].set_loras(loras_, load_stream.get());
          } catch (const std::exception& e) {
            load_errors[static_cast<std::size_t>(rank)] = e.what();
          } catch (...) {
            load_errors[static_cast<std::size_t>(rank)] = "unknown error";
          }
        });
      }
      for (std::thread& loader : loaders) loader.join();
      resident_stage.reset();
      for (int rank = 0; rank < ranks; ++rank) {
        if (!load_errors[static_cast<std::size_t>(rank)].empty()) {
          throw std::runtime_error("magi2 mesh deferred load rank " + std::to_string(rank) + ": " +
                                   load_errors[static_cast<std::size_t>(rank)]);
        }
      }
    });
  }

  void wait_deferred_mesh_load() {
    if (deferred_load_.valid()) deferred_load_.get();
    deferred_dit_load_ = false;
    pending_checkpoint_meta_.reset();
  }

  void wait_deferred_mesh_load_noexcept() noexcept {
    if (deferred_load_.valid()) {
      try {
        deferred_load_.get();
      } catch (...) {
      }
    }
    deferred_dit_load_ = false;
    pending_checkpoint_meta_.reset();
  }

  void free_dit_vram(cudaStream_t stream) {
    if (mesh_active()) {
      const int n = mesh_->size();
      std::vector<std::exception_ptr> errors(static_cast<std::size_t>(n));
      std::vector<std::thread> workers;
      workers.reserve(static_cast<std::size_t>(n));
      for (int rank = 0; rank < n; ++rank) {
        workers.emplace_back([&, rank] {
          try {
            const gpu::DeviceGuard guard(mesh_->device_of(rank));
            mesh_->sync_rank(rank);
            mesh_dits_[static_cast<std::size_t>(rank)].free_vram(mesh_->stream_of(rank));
          } catch (...) {
            errors[static_cast<std::size_t>(rank)] = std::current_exception();
          }
        });
      }
      for (std::thread& worker : workers) worker.join();
      for (const std::exception_ptr& error : errors) {
        if (error) std::rethrow_exception(error);
      }
    } else {
      dit_.free_vram(stream);
    }
    release_mesh_arenas();
  }

  void release_dit_vram(cudaStream_t stream) noexcept {
    release_mesh_stage();
    if (mesh_) {
      const int n = static_cast<int>(mesh_dits_.size());
      std::vector<std::thread> closers;
      closers.reserve(static_cast<std::size_t>(n));
      for (int rank = 0; rank < n; ++rank) {
        closers.emplace_back([&, rank] {
          const gpu::NothrowDeviceGuard guard(mesh_->device_of(rank));
          Dit local = std::move(mesh_dits_[static_cast<std::size_t>(rank)]);
          try { mesh_->sync_rank(rank); } catch (...) {}
          local.release_vram(mesh_->stream_of(rank));
        });
      }
      for (std::thread& closer : closers) closer.join();
      mesh_dits_.clear();
      mesh_.reset();
    } else {
      dit_.release_vram(stream);
    }
    release_mesh_arenas();
    release_mesh_p2p_states();
    mesh_kv_arenas_.clear();
    mesh_io_arenas_.clear();
    mesh_arena_devices_.clear();
  }

  void release_mesh_stage() noexcept {
    const int n = static_cast<int>(mesh_stage_.size());
    std::vector<std::thread> closers;
    closers.reserve(static_cast<std::size_t>(n));
    for (int rank = 0; rank < n; ++rank) {
      if (!mesh_stage_[static_cast<std::size_t>(rank)]) continue;
      closers.emplace_back([&, rank] {
        const gpu::NothrowDeviceGuard guard(mesh_ ? mesh_->device_of(rank) : device_);
        mesh_stage_[static_cast<std::size_t>(rank)]->release_staging();
        mesh_stage_[static_cast<std::size_t>(rank)].reset();
      });
    }
    for (std::thread& closer : closers) closer.join();
    mesh_stage_.clear();
  }

  void release_mesh_p2p_states() noexcept {
    for (std::size_t i = 0; i < mesh_p2p_states_.size() && i < mesh_arena_devices_.size(); ++i) {
      const gpu::NothrowDeviceGuard guard(mesh_arena_devices_[i]);
      mesh_p2p_states_[i] = MeshP2pState{};
    }
    mesh_p2p_states_.clear();
  }

  void release_mesh_arenas() noexcept {
    std::vector<std::thread> closers;
    closers.reserve(mesh_kv_arenas_.size() + mesh_io_arenas_.size());
    for (std::size_t i = 0; i < mesh_kv_arenas_.size(); ++i) {
      closers.emplace_back([&, i] { mesh_kv_arenas_[i].release(); });
    }
    for (std::size_t i = 0; i < mesh_io_arenas_.size(); ++i) {
      closers.emplace_back([&, i] { mesh_io_arenas_[i].release(); });
    }
    for (std::thread& closer : closers) closer.join();
  }

  void release_vram_impl(cudaStream_t stream) noexcept {
    const gpu::NothrowDeviceGuard dg(device_);
    if (stream) gpu::drain_teardown(stream);
    if (text_enc_) {
      text_enc_->evict();
      text_enc_.reset();
    }
    if (turbo_vae_) {
      try { turbo_vae_->free_vram(stream); } catch (...) {}
      turbo_vae_.reset();
    }
    if (audio_vae_) {
      try { audio_vae_->free_vram(stream); } catch (...) {}
      audio_vae_.reset();
    }
    step_arena_.release();
    codec_arena_.release();
    release_dit_vram(stream);
    is_parked_ = false;
    is_ready_ = false;
  }

  int device_ = 0;
  std::vector<int> devices_;
  fs::path ckpt_path_;
  fs::path text_encoder_path_;
  fs::path tokenizer_path_;
  FamilyExtras extras_{};
  std::vector<lora::File> loras_;
  std::optional<std::size_t> vram_budget_;
  std::optional<std::size_t> host_pin_budget_;
  plan::CudaGraph cuda_graph_ = plan::CudaGraph::auto_;
  bool strict_fastpath_ = false;
  bool is_decode_ = true;
  int default_steps_ = 16;
  gpu::Profile profile_{};
  Config cfg_{};
  bool is_ready_ = false;
  bool is_parked_ = false;
  bool deferred_dit_load_ = false;
  std::shared_ptr<const checkpoint::Meta> pending_checkpoint_meta_;
  std::future<void> deferred_load_;

  Dit dit_;
  std::unique_ptr<gpu::DeviceMesh> mesh_;
  std::vector<Dit> mesh_dits_;
  std::vector<Arena> mesh_kv_arenas_;
  std::vector<Arena> mesh_io_arenas_;
  std::vector<int> mesh_arena_devices_;
  std::vector<MeshP2pState> mesh_p2p_states_;
  std::vector<std::unique_ptr<PinnedUploader>> mesh_stage_;
  Arena step_arena_;
  Arena codec_arena_;
  std::unique_ptr<qwen35::Encoder> text_enc_;
  std::shared_ptr<const checkpoint::Meta> text_meta_;
  std::unique_ptr<tela::magi2::TurboVAED> turbo_vae_;
  std::unique_ptr<tela::magi2::AudioVae> audio_vae_;
  const std::atomic<bool>* cancel_flag_ = nullptr;
  engine::ProgressBands* progress_bands_ = nullptr;
};

}  // namespace

engine::Family family() {
  engine::Family f{};
  f.name = "magi2";
  f.probe = &probe_st;
  f.probe_any = &probe_any_meta;
  f.options = +[]() noexcept -> std::span<const engine::OptionDef> { return k_family_options; };
  f.validate = &validate_options;
  f.create = +[]() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<Magi2Pipeline>(); };
  f.quantize = &run_quantize;
  return f;
}

}  // namespace tela::models::magi2
