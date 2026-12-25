#include "models/qwenimage/pipeline.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/common/cast.h"
#include "models/common/fit.h"
#include "models/common/noise.h"
#include "models/common/tokenizer.h"
#include "models/common/vram.h"
#include "models/common/sampler.h"
#include "models/qwenimage/config.h"
#include "models/qwenimage/dit.h"
#include "models/qwenimage/kernels/latent.h"
#include "models/qwenimage/layout.h"
#include "models/qwenimage/options.h"
#include "models/qwenimage/prompt_format.h"
#include "models/qwenimage/schedule.h"
#include "models/qwenimage/vae.h"
#include "models/qwenimage/weights.h"
#include "models/qwen3vl/qwen3vl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::models::qwenimage {

using namespace tela::qwenimage;

namespace vae = tela::qwenimage::vae;

namespace {
constexpr std::string_view k_tokenizer_dir = "qwen2-tokenizer";


constexpr int k_multiple = vae::k_spatial_ratio * 2;  // the 16x grid, times the 2x2 latent pairing
constexpr std::uint32_t k_noise_stream = 0;
constexpr std::size_t k_render_headroom_bytes = 8ull << 30;  // activations, both kv caches, decode scratch

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("tela qwen-image: " + what); }

double now_ms() {
  using clock = std::chrono::steady_clock;
  return double(std::chrono::duration_cast<std::chrono::microseconds>(clock::now().time_since_epoch()).count()) /
         1000.0;
}

int snap_down(int value) { return std::max(k_multiple, value / k_multiple * k_multiple); }

struct Device {
  Heap heap;
  Config cfg{};
  Weights weights{};
  vae::Config vae_cfg{};
  vae::Weights vae_weights{};
};

struct Condition {  // one reference, resized once for both the text encoder and the autoencoder
  std::vector<std::uint8_t> rgb;
  prompt_format::Ref size{};
  Extent extent{};
};

struct Pipe final : engine::Pipeline {
  Options opts;
  std::unique_ptr<Device> dev;
  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> encoder;
  std::filesystem::path dit_path, vae_path, text_path, tokenizer_path;
  bool keeps_encoder = true;  // false opens the encoder per render; both are 22 GB bf16, a 24 GB card is not enough

  engine::ModelSpec spec() const override {
    return {.family = "qwen-image",
            .total_blocks = dev ? dev->cfg.blocks : 0,
            .spatial_multiple = k_multiple,
            .latent_channels = dev ? dev->cfg.latent_channels : 64};
  }

  engine::RenderMeta meta() const override { return {.family = "qwen-image", .model = "tela", .quant = "bf16"}; }

  void configure(const engine::Options& base, const gpu::Profile&, cudaStream_t stream, tela_progress_fn,
                 void*) override {
    opts = resolve(base);
    const auto roots = parse::model_search_roots(opts.models);
    dit_path = opts.checkpoint.empty()
                   ? parse::resolve_model(k_dit_bf16_file, "diffusion_models", roots, "qwen-image transformer")
                   : parse::resolve_model(opts.checkpoint, "diffusion_models", roots, "qwen-image transformer");
    vae_path = parse::resolve_model(opts.vae, "vae", roots, "qwen-image autoencoder");
    text_path = parse::resolve_model(opts.text_encoder, "text_encoders", roots, "qwen-image text encoder");
    engine::resolve_loras(opts.loras, roots);
    tokenizer_path =
        text_encoder::find_tokenizer_dir(opts.tokenizer, opts.models, opts.has_explicit_models,
                                         k_tokenizer_dir);

    encoder.reset();  // a reconfigure may name another encoder, and the transformer wants the room
    auto next = std::make_unique<Device>();
    PinnedUploader uploader("qwenimage");
    {
      const Safetensors st(dit_path);
      next->cfg = Config::load(st);
      const lora::Stack stack = lora::open(opts.loras, linears(next->cfg));
      next->weights = qwenimage::load(st, next->cfg, stack, next->heap, uploader, stream);
    }
    {
      const Safetensors st(vae_path);
      next->vae_cfg = vae::Config::load(st);
      if (next->vae_cfg.z_dim != next->cfg.patch_elems())
        fail("the autoencoder writes " + std::to_string(next->vae_cfg.z_dim) + " latent channels and the " +
             "transformer reads " + std::to_string(next->cfg.patch_elems()) + "; " + vae_path.filename().string() +
             " does not belong to " + dit_path.filename().string());
      next->vae_weights = vae::load(st, next->vae_cfg, next->heap, stream);
    }
    uploader.drain();
    gpu::sync_setup(stream);

    {  // the encoder's metadata, so a mismatch is caught before nine gigabytes of it load
      const Safetensors st(text_path);
      const text_encoder::Config te = text_encoder::Config::load(st);
      if (te.hidden != next->cfg.context_dim)
        fail("the text encoder is " + std::to_string(te.hidden) + " wide but the transformer reads " +
             std::to_string(next->cfg.context_dim));
      if (!te.has_vision())
        fail("reference-image editing needs a text encoder with its vision tower, and this one has none");
    }
    dev = std::move(next);

    const std::size_t usable_bytes =
        vram::usable_bytes(dev->heap.device(), dev->heap.mapped(), opts.vram_budget_bytes, k_render_headroom_bytes);
    const std::size_t encoder_bytes = std::filesystem::file_size(text_path);
    keeps_encoder = usable_bytes > dev->heap.mapped() + encoder_bytes;
    if (!keeps_encoder)
      log("model", "qwen-image: " + std::to_string(usable_bytes >> 20) + " MiB usable for " +
                       std::to_string((dev->heap.mapped() + encoder_bytes) >> 20) +
                       " MiB of weights, so the text encoder loads per render");
    if (keeps_encoder) open_encoder();
  }

  void open_encoder() {
    if (encoder != nullptr) return;
    const text_encoder::OpenOptions te_opts{.allow_pin = true, .load_vision = true};
    encoder = text_encoder::open(text_path, tokenizer_path, te_opts);
  }

  void free_vram(cudaStream_t) override {
    encoder.reset();
    dev.reset();
  }

  void release_vram(cudaStream_t stream) noexcept override {
    gpu::NothrowDeviceGuard dg(dev ? dev->heap.device() : 0);
    gpu::drain_teardown(stream);
    encoder.reset();
    dev.reset();
  }

  void set_cancel_flag(const std::atomic<bool>* flag) noexcept override { cancel_flag_ = flag; }

  engine::RenderResult render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) override;

  const std::atomic<bool>* cancel_flag_ = nullptr;
};

std::vector<Condition> collect(const tela_inputs& in, int output_side) {
  std::vector<tela_picture> given;
  if (in.sheet_count > 0 && in.sheets != nullptr)
    given.assign(in.sheets, in.sheets + in.sheet_count);
  else if (in.sheet != nullptr && in.sheet_width > 0 && in.sheet_height > 0)
    given.push_back({in.sheet, in.sheet_width, in.sheet_height, 0.0});

  std::vector<Condition> out;
  out.reserve(given.size());
  for (const tela_picture& pic : given) {
    if (pic.rgb == nullptr || pic.width <= 0 || pic.height <= 0) fail("a reference picture has no pixels");
    Condition c{};
    const prompt_format::Size at = prompt_format::fit(output_side, pic.width, pic.height);
    c.size = {at.width, at.height};
    c.rgb = tela::vae::fit_sheet(pic.rgb, pic.width, pic.height, at.width, at.height);
    c.extent = {1, at.height / vae::k_spatial_ratio, at.width / vae::k_spatial_ratio};
    out.push_back(std::move(c));
  }
  return out;
}

struct Encoded {  // one prompt's hidden states, the system turn already dropped
  std::vector<__nv_bfloat16> states;
  std::vector<std::uint8_t> img_mask;
  int rows = 0;
};

Encoded encode_prompt(text_encoder::Encoder& encoder, std::string_view prompt,
                      std::span<const Condition> conditions, int target_slots, cudaStream_t stream) {
  const text_encoder::Config& te = text_encoder::config(encoder);
  std::vector<prompt_format::Ref> sizes;
  std::vector<text_encoder::Picture> pictures;
  sizes.reserve(conditions.size());
  pictures.reserve(conditions.size());
  for (const Condition& c : conditions) {
    sizes.push_back(c.size);
    pictures.push_back({c.rgb.data(), c.size.height, c.size.width, {}});
  }

  const prompt_format::Built built =
      prompt_format::build(text_encoder::tokenizer(encoder), te, prompt, sizes);
  const std::vector<__nv_bfloat16> all = text_encoder::encode(
      encoder,
      {.ids = built.tokens.ids,
       .positions = built.tokens.positions,
       .pictures = pictures,
       .grids = built.tokens.grids,
       .vision_spans = built.spans,
       .apply_final_norm = false},  // trained on the last decoder layer, before the encoder's own norm
      stream);

  const int rows = built.kept_rows();
  const std::size_t dropped = std::size_t(built.drop_rows) * std::size_t(te.hidden);
  if (all.size() != (std::size_t(rows) * std::size_t(te.hidden) + dropped))
    fail("the text encoder returned " + std::to_string(all.size()) + " values for " +
         std::to_string(built.tokens.ids.size()) + " rows of " + std::to_string(te.hidden));

  Encoded out{};
  out.rows = rows;
  out.states.assign(all.begin() + std::ptrdiff_t(dropped), all.end());
  out.img_mask = built.img_mask;
  out.img_mask.insert(out.img_mask.end(), std::size_t(target_slots), 1);  // after the prompt, one per 2x2 group
  return out;
}

engine::RenderResult Pipe::render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn, void* ctx) {
  if (dev == nullptr) fail("render before configure");
  open_encoder();
  if (in.guide != nullptr || in.guide_count > 0) fail("a guide video has no place in a still render");
  if (in.audio != nullptr) fail("this family renders no audio");
  if (in.frames > 1) fail("--frames " + std::to_string(in.frames) + " is more than a still image");
  if (in.request != nullptr) fail("--request is not supported yet");
  const Config& cfg = dev->cfg;
  const vae::Config& vcfg = dev->vae_cfg;

  const double megapixels = opts.megapixels;
  const int side = snap_down(int(std::lround(std::sqrt(megapixels * 1e6))));
  const int steps = opts.steps;
  const float cfg_scale = in.cfg_scale > 0.f ? in.cfg_scale : opts.cfg_scale;
  const std::string negative = in.prompt_neg != nullptr ? in.prompt_neg : opts.prompt_neg;
  const bool do_cfg = cfg_scale > 1.f && !negative.empty();
  if (cfg_scale > 1.f && negative.empty())
    fail("--cfg " + std::to_string(cfg_scale) + " needs a --prompt-neg to steer away from; with none, " +
         "guidance has nothing to subtract and the second pass would cost twice the time for nothing");

  int out_w = 0, out_h = 0;
  if (in.width > 0 && in.height > 0) {
    out_w = snap_down(in.width);
    out_h = snap_down(in.height);
  }
  const int ref_side = out_w > 0 ? int(std::lround(std::sqrt(double(out_w) * double(out_h)))) : side;  // refs fit the output's area, which --width/--height can move off --size
  const std::vector<Condition> conditions = collect(in, ref_side);
  if (out_w == 0) {
    if (!conditions.empty()) {
      out_w = conditions.back().size.width;
      out_h = conditions.back().size.height;
    } else {
      out_w = out_h = side;
    }
  }

  const Extent target{1, out_h / vae::k_spatial_ratio, out_w / vae::k_spatial_ratio};
  const int target_rows = target.tokens();
  if (target_rows % k_tokens_per_slot != 0)
    fail("a " + std::to_string(out_w) + "x" + std::to_string(out_h) +
         " output does not split into 2x2 latent groups");

  const auto relay = [&](tela_stage stage, auto&& fill) {
    if (fn == nullptr) return;
    tela_progress_event ev{};
    ev.stage = stage;
    ev.cuda_stream = stream;
    fill(ev);
    fn(ctx, &ev);
  };

  const double encode_start = now_ms();
  relay(TELA_STAGE_ENCODE_START, [&](tela_progress_event& ev) {
    ev.width = out_w, ev.height = out_h, ev.frames = 1;
  });

  Encoded cond = encode_prompt(*encoder, in.prompt != nullptr ? in.prompt : "", conditions,
                                     target_rows / k_tokens_per_slot, stream);
  Encoded uncond{};
  if (do_cfg)
    uncond = encode_prompt(*encoder, negative, conditions, target_rows / k_tokens_per_slot, stream);

  if (!keeps_encoder) encoder.reset();  // the transformer needs the room its weights are in

  std::vector<Extent> extents;
  extents.reserve(conditions.size() + 1);
  for (const Condition& c : conditions) extents.push_back(c.extent);
  extents.push_back(target);

  const Layout layout = Layout::plan(cond.img_mask, extents);
  Layout neg_layout = do_cfg ? Layout::plan(uncond.img_mask, extents) : Layout{};

  Heap work;  // scratch and state, released with the render
  int condition_rows = 0;
  for (const Condition& c : conditions) condition_rows += c.extent.tokens();
  const int latent_rows = condition_rows + target_rows;

  auto* latents_dev = static_cast<__nv_bfloat16*>(
      work.alloc(std::size_t(latent_rows) * std::size_t(cfg.patch_elems()) * sizeof(__nv_bfloat16), 256));

  {  // every reference's latents, in the order the prompt named them; one scratch block for the widest
    std::size_t vae_scratch = 0, rgb_bytes = 0, plane_floats = 0;
    for (const Condition& c : conditions) {
      vae_scratch = std::max(vae_scratch, vae::encode_scratch_bytes(vcfg, c.size.height, c.size.width));
      rgb_bytes = std::max(rgb_bytes, std::size_t(c.size.height) * std::size_t(c.size.width) * 3);
      plane_floats = std::max(plane_floats, std::size_t(c.extent.tokens()) * std::size_t(vcfg.z_dim));
    }
    void* scratch = conditions.empty() ? nullptr : work.alloc(vae_scratch, 256);
    auto* rgb_dev = conditions.empty() ? nullptr : static_cast<std::uint8_t*>(work.alloc(rgb_bytes, 256));
    auto* planar = conditions.empty() ? nullptr : static_cast<float*>(work.alloc(plane_floats * sizeof(float), 256));

    std::size_t at = 0;
    for (const Condition& c : conditions) {
      const int pixels = c.extent.tokens();
      CUDA_CHECK(cudaMemcpyAsync(rgb_dev, c.rgb.data(), c.rgb.size(), cudaMemcpyHostToDevice, stream));
      vae::encode(vcfg, dev->vae_weights, rgb_dev, c.size.height, c.size.width, scratch, vae_scratch, planar,
                  stream);
      latent::to_rows(planar, vcfg.z_dim, pixels, latents_dev + at * std::size_t(cfg.patch_elems()), stream);
      at += std::size_t(pixels);
    }
    TELA_CHECK(int(at) == condition_rows, "qwenimage render: the condition images do not fill their latent rows");
  }

  const double encode_ms = now_ms() - encode_start;
  relay(TELA_STAGE_ENCODE_DONE, [&](tela_progress_event& ev) { ev.stage_ms = ev.encode_ms = encode_ms; });

  const auto upload = [&](const void* host, std::size_t bytes) {
    void* at = work.alloc(bytes, 256);
    CUDA_CHECK(cudaMemcpyAsync(at, host, bytes, cudaMemcpyHostToDevice, stream));
    return at;
  };

  const std::size_t target_floats = std::size_t(target_rows) * std::size_t(cfg.patch_elems());
  const std::vector<float> seeded = noise::normal(target_floats, in.seed, k_noise_stream);
  auto* state = static_cast<float*>(upload(seeded.data(), target_floats * sizeof(float)));
  auto* velocity = static_cast<float*>(work.alloc(target_floats * sizeof(float), 256));

  struct Pass {  // the two prompts tokenize to different lengths, so each plans its own sequence
    Encoded text{};
    Layout plan{};
    const __nv_bfloat16* states = nullptr;
    const std::int32_t* source = nullptr;
    const float2* rope = nullptr;
    const norm::Range* ranges = nullptr;
    Cache cache{};
    float* velocity = nullptr;
  };

  std::vector<Pass> passes;
  passes.reserve(do_cfg ? 2 : 1);
  passes.push_back({std::move(cond), layout, nullptr, nullptr, nullptr, nullptr, {}, velocity});
  if (do_cfg)
    passes.push_back({std::move(uncond), std::move(neg_layout), nullptr, nullptr, nullptr, nullptr, {},
                      static_cast<float*>(work.alloc(target_floats * sizeof(float), 256))});

  int widest_rows = 0;
  std::vector<std::vector<float2>> rope_host(passes.size());  // alive for the render: the copies up are async
  for (std::size_t i = 0; i < passes.size(); ++i) {
    Pass& pass = passes[i];
    rope_host[i] = rope_table(cfg, pass.plan, extents);
    pass.rope = static_cast<const float2*>(upload(rope_host[i].data(), rope_host[i].size() * sizeof(float2)));
    pass.source = static_cast<const std::int32_t*>(
        upload(pass.plan.source.data(), pass.plan.source.size() * sizeof(std::int32_t)));
    pass.ranges = static_cast<const norm::Range*>(
        upload(pass.plan.mod_ranges.data(), pass.plan.mod_ranges.size() * sizeof(norm::Range)));
    pass.states = static_cast<const __nv_bfloat16*>(
        upload(pass.text.states.data(), pass.text.states.size() * sizeof(__nv_bfloat16)));
    pass.cache.rows = pass.plan.rows;
    pass.cache.prefix_rows = pass.plan.prefix_rows;
    pass.cache.kv = static_cast<__nv_bfloat16*>(
        work.alloc(kv::bytes(cfg.blocks, cfg.heads, cfg.head_dim, pass.plan.rows), 256));
    widest_rows = std::max(widest_rows, pass.plan.rows);
  }

  auto* joint_dev = static_cast<__nv_bfloat16*>(
      work.alloc(std::size_t(widest_rows) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16), 256));
  auto* out_dev = static_cast<__nv_bfloat16*>(
      work.alloc(std::size_t(widest_rows) * std::size_t(cfg.patch_elems()) * sizeof(__nv_bfloat16), 256));

  std::size_t pack_bytes = 0, prefill_bytes = 0, decode_bytes = 0;
  for (const Pass& pass : passes) {
    pack_bytes = std::max(pack_bytes, pack_scratch_bytes(cfg, dev->weights, pass.text.rows, latent_rows));
    prefill_bytes = std::max(prefill_bytes, scratch_bytes(cfg, dev->weights, pass.plan, false));
    decode_bytes = std::max(decode_bytes, scratch_bytes(cfg, dev->weights, pass.plan, true));
  }
  void* pack_mem = work.alloc(pack_bytes, 256);
  void* step_mem = work.alloc(std::max(prefill_bytes, decode_bytes), 256);

  const std::vector<float> sigmas =
      opts.knots.empty() ? plan_sigmas(steps, target_rows) : opts.knots;
  std::vector<__nv_bfloat16> time_host;
  const std::size_t time_elems = time_embedding(sigmas.front()).size();
  time_host.reserve(time_elems * std::size_t(steps));
  for (int step = 0; step < steps; ++step) {
    const std::vector<__nv_bfloat16> one = time_embedding(sigmas[std::size_t(step)]);
    time_host.insert(time_host.end(), one.begin(), one.end());
  }
  const auto* time_all = static_cast<const __nv_bfloat16*>(
      upload(time_host.data(), time_host.size() * sizeof(__nv_bfloat16)));

  engine::RenderResult result{};
  result.step_ms.reserve(std::size_t(steps));
  const double sample_start = now_ms();
  relay(TELA_STAGE_SAMPLE_START, [&](tela_progress_event& ev) {
    ev.steps = steps;
    ev.width = out_w, ev.height = out_h, ev.frames = 1;
    ev.video_t = 1, ev.video_h = target.height, ev.video_w = target.width;
    ev.packed_rows = layout.rows;
    ev.total_blocks = ev.resident_blocks = cfg.blocks;
  });

  __nv_bfloat16* target_latents = latents_dev + std::size_t(condition_rows) * std::size_t(cfg.patch_elems());

  const gpu::Event step_begin = gpu::Event::create(0), step_end = gpu::Event::create(0);

  for (int step = 0; step < steps; ++step) {
    if (cancel_flag_ != nullptr && cancel_flag_->load(std::memory_order_acquire)) fail("render cancelled");
    const bool prefill = step == 0;
    const __nv_bfloat16* time_dev = time_all + std::size_t(step) * time_elems;
    step_begin.record(stream);
    cast::narrow(state, target_floats, target_latents, stream);

    for (Pass& pass : passes) {
      const int rows = prefill ? pass.plan.rows : target_rows;
      nn::Ctx pc = nn::Ctx::over(pack_mem, pack_bytes, stream);
      pack(pc, cfg, dev->weights, pass.plan, {pass.states, pass.text.rows, cfg.context_dim},
           prefill ? nn::Tensor<const __nv_bfloat16>{latents_dev, latent_rows, cfg.patch_elems()}
                   : nn::Tensor<const __nv_bfloat16>{target_latents, target_rows, cfg.patch_elems()},
           pass.source, !prefill, {joint_dev, rows, cfg.hidden});
      nn::Ctx c = nn::Ctx::over(step_mem, prefill ? prefill_bytes : decode_bytes, stream);
      forward(c, cfg, dev->weights, pass.plan, time_dev, {joint_dev, rows, cfg.hidden}, pass.rope,
              prefill ? pass.ranges : nullptr, pass.cache, !prefill, {out_dev, rows, cfg.patch_elems()});
      const __nv_bfloat16* velocity_rows =  // prefill returns the joint sequence; only the target's rows are velocity
          prefill ? out_dev + std::size_t(pass.plan.prefix_rows) * std::size_t(cfg.patch_elems()) : out_dev;
      cast::widen(velocity_rows, target_floats, pass.velocity, stream);
    }
    if (do_cfg)
      tela::model::steps::cfg_combine(velocity, passes[1].velocity, cfg_scale, target_floats, stream);
    const float dt = sigmas[std::size_t(step) + 1] - sigmas[std::size_t(step)];  // -sigma at the last step
    tela::model::steps::linear(state, velocity, nullptr, nullptr, nullptr, target_floats,
                             {.c_x = 1.f, .w0 = dt}, stream);
    step_end.record(stream);
    gpu::sync_diagnostic(step_end);
    float step_ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&step_ms, step_begin, step_end));
    result.step_ms.push_back(double(step_ms));
    relay(TELA_STAGE_BLOCK, [&](tela_progress_event& ev) {
      ev.step = step, ev.steps = steps;
      ev.block = ev.blocks = cfg.blocks;
      ev.stage_ms = result.step_ms.back();
    });
  }
  result.sample_ms = now_ms() - sample_start;

  const double decode_start = now_ms();
  relay(TELA_STAGE_DECODE_START, [](tela_progress_event&) {});

  auto* planar = static_cast<float*>(work.alloc(target_floats * sizeof(float), 256));
  latent::to_planar(state, vcfg.z_dim, target_rows, planar, stream);
  const std::size_t decode_scratch = vae::decode_scratch_bytes(vcfg, out_h, out_w);
  void* decode_mem = work.alloc(decode_scratch, 256);
  const std::size_t rgb_bytes = std::size_t(out_h) * std::size_t(out_w) * 3;
  auto* rgb_dev = static_cast<std::uint8_t*>(work.alloc(rgb_bytes, 256));
  vae::decode(vcfg, dev->vae_weights, planar, out_h, out_w, decode_mem, decode_scratch, rgb_dev, stream);

  result.frames.resize(rgb_bytes);
  CUDA_CHECK(cudaMemcpyAsync(result.frames.data(), rgb_dev, rgb_bytes, cudaMemcpyDeviceToHost, stream));
  result.latent.resize(target_floats);
  CUDA_CHECK(cudaMemcpyAsync(result.latent.data(), planar, target_floats * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  result.frame_count = 1;
  result.width = out_w;
  result.height = out_h;
  result.latent_c = vcfg.z_dim;
  result.latent_t = 1;
  result.latent_h = target.height;
  result.latent_w = target.width;
  result.encode_ms = encode_ms;
  result.decode_ms = now_ms() - decode_start;
  result.peak_bytes = work.used();
  relay(TELA_STAGE_DECODE_DONE, [&](tela_progress_event& ev) { ev.stage_ms = ev.decode_ms = result.decode_ms; });
  relay(TELA_STAGE_DONE, [&](tela_progress_event& ev) {
    ev.stage_ms = result.encode_ms + result.sample_ms + result.decode_ms;
    ev.dit_ms = result.sample_ms;
    ev.encode_ms = result.encode_ms;
    ev.decode_ms = result.decode_ms;
  });
  return result;
}

void validate(const engine::Options& base) {
  const Options opts = resolve(base);
  if (opts.knots.empty() && base.steps == 1)
    fail("--steps 1 has no schedule to stretch; use two or more, or name the ladder with --knots");
  if (base.steps < 0) fail("--steps must not be negative");
  if (base.megapixels < 0.0) fail("--size must not be negative");
  if (!opts.knots.empty() && base.steps > 0 && base.steps != int(opts.knots.size()) - 1)
    fail("--knots names " + std::to_string(opts.knots.size() - 1) + " steps and --steps asks for " +
         std::to_string(base.steps) + "; drop one of them");

  if (base.has_explicit_sampler && !base.sampler_name.empty() && base.sampler_name != "euler")
    fail("--sampler " + base.sampler_name + " is not a sampler this family runs; it steps flow-matching Euler");
  if (base.has_explicit_text_quant && !base.text_quant.empty() && base.text_quant != "bf16")
    fail("--quant text=" + base.text_quant + " is not a precision this family loads yet; it reads bf16");
  if (base.overrides.weights.has_value() && *base.overrides.weights != linear::Format::bf16)
    fail("--quant dit= is not a precision this family loads yet; it reads bf16");
}

}

const engine::Family& family() {
  static const engine::Family k_family{
      .name = "qwen-image",
      .probe = [](const Safetensors& st) -> std::optional<engine::ModelSpec> {
        if (!is_qwenimage_checkpoint(st)) return std::nullopt;
        const Config cfg = Config::load(st);
        return engine::ModelSpec{"qwen-image", cfg.blocks, k_multiple, cfg.latent_channels, 0.f, false,
                                 false};
      },
      .options = &option_defs,
      .validate = &validate,
      .find_default_ckpt = [](std::span<const parse::ModelRoot> roots, bool) {
        return parse::resolve_model(k_dit_bf16_file, "diffusion_models", roots, "qwen-image transformer",
                                    false);
      },
      .create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<Pipe>(); },
      .quantize = nullptr,
  };
  return k_family;
}

}
