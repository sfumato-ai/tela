// Implementation: shared generation chain + MossPipeline engine face + family options.
// Provenance discipline: every block transcribed from tests/cpu/moss_e2e_image_probe.cpp keeps its
// operation order, constants and console lines verbatim; test-harness asserts (check::require) are
// replaced by equivalent loud throws because the product library must not depend on tests infra.
#include "models/moss/pipeline_impl.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/parse.h"
#include "nn/ctx.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace tela::models::moss {
namespace {

using namespace tela;

#define MOSS_CUDA_OK(call)                                                                         \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    if (err__ != cudaSuccess)                                                                      \
      throw std::runtime_error(std::string("CUDA: ") + #call + " -> " + cudaGetErrorString(err__)); \
  } while (0)

constexpr std::uint64_t k_default_seed = 0x5eed'abcd'0000ull;  // SampleRequest default (:37)

// Sampling arena provisioned generously for batch-1 1024^2, inherited from the E-MOSS-E2E sizing
// note: first live run measured need=6484283392 (~6.04 GiB) against a 6 GiB cap -> bumped to 8 GiB.
constexpr std::size_t k_sample_scratch = 8ull << 30;

// Asset layout facts: the released MOSS artifacts are HF
// tree layouts -- text_encoder/ is a SHARDED safetensors directory (model.safetensors.index.json +
// N shards), transformer/ likewise, vae/ carries one diffusion_pytorch_model.safetensors, tokenizer/
// holds tokenizer.json. Production-root naming beyond these folder conventions is unverified, so
// resolution stays deliberately narrow: explicit Options paths first, then the conventional
// subfolder names under each search root. Every candidate still passes the family fingerprint gate
// at load time (Config::load moss_hybrid check / probe_arch / packed-channel contract), so a wrong
// guess fails loudly instead of rendering garbage. Misses surface as an honest ValidationError that
// names the option to pass explicitly.
std::vector<parse::ModelRoot> search_roots(const engine::Options& opts) {
  return parse::model_search_roots(opts.has_explicit_models ? opts.models : std::filesystem::path{});
}

bool has_file(const std::filesystem::path& p) {
  std::error_code ec;
  return std::filesystem::is_regular_file(p, ec);
}

bool has_dir(const std::filesystem::path& p) {
  std::error_code ec;
  return std::filesystem::is_directory(p, ec);
}

}  // namespace

// ---- Sunk prompt/template faces ---------------------------------------------------------------------------

std::string chat_wrap(std::string_view prompt) {
  return std::string("<|im_start|>user\n") + std::string(prompt) + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
}

text_encoder::Tokens encode_chat(const text_encoder::Tokenizer& tok, std::string_view wrapped_text, int max_rows,
                                 const char* label) {
  text_encoder::Tokens t;
  for (const std::int32_t id : tok.encode(wrapped_text)) t.ids.push_back(id);
  if (t.ids.empty() || t.ids.size() > static_cast<std::size_t>(max_rows))
    throw std::invalid_argument(std::string(label) + ": chat token count out of range");
  t.positions.assign(t.ids.size() * 3, 0.0f);
  for (std::size_t i = 0; i < t.ids.size(); ++i) t.positions[i] = static_cast<float>(i);
  return t;
}

void maybe_dump_ctx(const char* dir, const char* label, std::span<const std::int32_t> ids,
                    const __nv_bfloat16* dev, int rows, int hidden, cudaStream_t stream) {
  std::vector<__nv_bfloat16> h(static_cast<std::size_t>(rows) * hidden);
  MOSS_CUDA_OK(cudaMemcpyAsync(h.data(), dev, h.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
  MOSS_CUDA_OK(cudaStreamSynchronize(stream));
  {
    std::FILE* f = nullptr;
    const std::string path = std::string(dir) + "/ctx_" + label + ".bin";
    if ((f = std::fopen(path.c_str(), "wb")) != nullptr) {
      std::fwrite(h.data(), sizeof(__nv_bfloat16), h.size(), f);
      std::fclose(f);
    }
  }
  {
    std::FILE* f = nullptr;
    const std::string path = std::string(dir) + "/ids_" + label + ".txt";
    if ((f = std::fopen(path.c_str(), "w")) != nullptr) {
      for (const std::int32_t id : ids) std::fprintf(f, "%d\n", id);
      std::fprintf(f, "%d\n", rows);
      std::fclose(f);
    }
  }
  std::printf("  [%s] ctx dumped to %s/ctx_%s.bin\n", label, dir, label);
  std::fflush(stdout);
}

void dump_ctx_stats(const char* label, const __nv_bfloat16* dev, int rows, int hidden, const __nv_bfloat16* other,
                    int other_rows, const char* pair_label, cudaStream_t stream) {
  if (!std::getenv("TELA_MOSS_E2E_CTX_STATS")) return;
  std::vector<__nv_bfloat16> h(static_cast<std::size_t>(rows) * hidden);
  MOSS_CUDA_OK(cudaMemcpyAsync(h.data(), dev, h.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
  std::vector<__nv_bfloat16> o;
  if (other && other_rows > 0) {
    o.resize(static_cast<std::size_t>(other_rows) * hidden);
    MOSS_CUDA_OK(cudaMemcpyAsync(o.data(), other, o.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
  }
  MOSS_CUDA_OK(cudaStreamSynchronize(stream));
  double sq = 0.0, mx = 0.0, rmin = 1e300, rmax = -1e300;
  for (int r = 0; r < rows; ++r) {
    double s = 0.0;
    for (int i = 0; i < hidden; ++i) {
      const float f = __bfloat162float(h[static_cast<std::size_t>(r) * hidden + static_cast<std::size_t>(i)]);
      s += double(f) * f;
      mx = std::max(mx, std::fabs(double(f)));
    }
    const double rr = std::sqrt(s / hidden);
    sq += s;
    rmin = std::min(rmin, rr);
    rmax = std::max(rmax, rr);
  }
  std::printf("  [%s ctx] rows=%d rms=%.5f absmax=%.4f row_rms=[%.4f..%.4f]\n", label, rows,
              std::sqrt(sq / static_cast<double>(h.size())), mx, rmin, rmax);
  if (!o.empty()) {
    const int n = std::min<int>(rows, other_rows);
    double d = 0.0;
    for (int r = 0; r < n; ++r)
      for (int i = 0; i < hidden; ++i) {
        const float a = __bfloat162float(h[static_cast<std::size_t>(r) * hidden + static_cast<std::size_t>(i)]);
        const float b = __bfloat162float(o[static_cast<std::size_t>(r) * hidden + static_cast<std::size_t>(i)]);
        d += double(a - b) * double(a - b);
      }
    std::printf("  [%s vs %s] overlap=%d diff_rms=%.5f\n", label, pair_label, n,
                std::sqrt(d / (static_cast<double>(n) * hidden)));
  }
  std::fflush(stdout);
}

// ---- MossTextEncoder -------------------------------------------------------------------------------------

MossTextEncoder::~MossTextEncoder() {
  // Destructor cleanup mirrors the probe teardown order; a null device context at process exit is
  // tolerated -- cudaFree on freed/null pointers is skipped by the guards inside close().
  try {
    close(nullptr);
  } catch (...) {
  }
}

void MossTextEncoder::close(cudaStream_t stream) {
  (void)stream;
  auto try_free = [](void* p) noexcept {
    if (p) (void)cudaFree(p);
  };
  try_free(d_slot_);
  try_free(d_work_);
  try_free(d_h_);
  try_free(d_rope_);
  try_free(d_fnorm_);
  d_slot_ = nullptr;
  d_work_ = nullptr;
  d_h_ = nullptr;
  d_rope_ = nullptr;
  d_fnorm_ = nullptr;
  slot_bytes_ = 0;
  work_bytes_ = 0;
  st_te_.reset();
  host_.reset();
  tok_.reset();
  cfg_.reset();
}

void MossTextEncoder::open(const std::filesystem::path& te, const std::filesystem::path& tokenizer_dir,
                           cudaStream_t stream) {
  if (cfg_) close(stream);
  st_te_ = std::make_shared<const Safetensors>(Safetensors::resolve_checkpoint_path(te));
  text_encoder::Config cfg = text_encoder::Config::load(*st_te_);
  if (!(cfg.moss_hybrid && cfg.layers == 32))
    throw std::invalid_argument("mossimage TE: expected the 32-layer MOSS hybrid tower");
  if (!cfg.has_final_norm)
    throw std::invalid_argument("mossimage TE: checkpoint must carry language_model.norm.weight");
  host_ = std::make_unique<text_encoder::Host>(text_encoder::load_bf16(*st_te_, cfg, /*load_vision=*/false,
                                                                       /*allow_pin=*/false));
  if (host_->final_norm.size() != static_cast<std::size_t>(cfg.hidden))
    throw std::invalid_argument("mossimage TE: final norm size mismatch");
  tok_.emplace(tokenizer_dir);

  // Work budget: both MOSS layer kinds measured exactly like production sizing does (probe pattern).
  std::size_t work = 0;
  {
    nn::Ctx mc = nn::Ctx::measure();
    const text_encoder::Rows big{.rows = k_te_max_rows};
    {
      text_encoder::Layer mf{};
      mf.attn_gate = {.rows = cfg.q_dim(), .cols = cfg.hidden};
      auto sc = mc.scope();
      text_encoder::forward_lm_layer_bf16(mc, 0, cfg, mf, big, nullptr, nullptr);
      work = std::max(work, mc.total_bytes());
    }
    {
      text_encoder::Layer mg{};
      mg.gdn.in_qkv = {.rows = 2 * cfg.gdn_k_heads * cfg.gdn_head_dim + cfg.gdn_v_heads * cfg.gdn_head_dim,
                       .cols = cfg.hidden};
      auto sc = mc.scope();
      text_encoder::forward_lm_layer_bf16(mc, 0, cfg, mg, big, nullptr, nullptr);
      work = std::max(work, mc.total_bytes());
    }
  }
  if (work == 0) throw std::runtime_error("mossimage TE: measurement produced an empty work budget");

  MOSS_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_slot_), host_->pieces.slot_bytes));
  MOSS_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_work_), work));
  MOSS_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_h_),
                          static_cast<std::size_t>(k_te_max_rows) * cfg.hidden * sizeof(float)));
  MOSS_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_rope_),
                          static_cast<std::size_t>(k_te_max_rows) * sizeof(float2)));
  MOSS_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&d_fnorm_), cfg.hidden * sizeof(__nv_bfloat16)));
  MOSS_CUDA_OK(cudaMemcpyAsync(d_fnorm_, host_->final_norm.data(), cfg.hidden * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));
  MOSS_CUDA_OK(cudaStreamSynchronize(stream));
  slot_bytes_ = host_->pieces.slot_bytes;
  work_bytes_ = work;
  cfg_ = cfg;
}

EncodedPrompt MossTextEncoder::encode(std::string_view user_text, const char* label, cudaStream_t stream) {
  if (!cfg_) throw std::invalid_argument("mossimage TE: encoder not opened");
  const text_encoder::Config& cfg = *cfg_;
  const text_encoder::Tokens tokens = encode_chat(*tok_, chat_wrap(user_text), k_te_max_rows, label);
  const int rows = static_cast<int>(tokens.ids.size());

  // One full tower pass on the public qwen3vl surfaces (transcription of the probe's te_forward):
  // rope table + embedding-gather seed + streamed cfg.layers.
  const std::vector<float2> rt = text_encoder::rope(tokens, cfg);
  if (rt.size() != static_cast<std::size_t>(rows) * cfg.rope_pair_count())
    throw std::invalid_argument("mossimage TE: rope element count mismatch");
  MOSS_CUDA_OK(cudaMemcpyAsync(d_rope_, rt.data(), rt.size() * sizeof(float2), cudaMemcpyHostToDevice, stream));

  const TensorView& emb = st_te_->at(std::string(cfg.lm_root()) + "embed_tokens.weight");
  const auto* emb_bf16 = reinterpret_cast<const __nv_bfloat16*>(emb.data);
  std::vector<float> h0(static_cast<std::size_t>(rows) * cfg.hidden);
  for (int t = 0; t < rows; ++t) {
    const std::int32_t id = tokens.ids[static_cast<std::size_t>(t)];
    if (id < 0 || id >= emb.shape[0]) throw std::invalid_argument("mossimage TE: token id out of vocab range");
    const auto* src = emb_bf16 + static_cast<std::size_t>(id) * cfg.hidden;
    float* dst = h0.data() + static_cast<std::size_t>(t) * cfg.hidden;
    for (int i = 0; i < cfg.hidden; ++i) dst[i] = __bfloat162float(src[i]);
  }
  MOSS_CUDA_OK(cudaMemcpyAsync(d_h_, h0.data(), h0.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

  const text_encoder::Rows r{.rows = rows,
                             .prefix_rows = 0,
                             .cached_rows = 0,
                             .segments = nullptr,
                             .clips = 0,
                             .rope = d_rope_};
  for (int layer = 0; layer < cfg.layers; ++layer) {
    const bool full = text_encoder::moss_layer_is_full(cfg, layer);
    for (const auto& c : host_->pieces.copies[static_cast<std::size_t>(layer)]) {
      if (c.offset + c.bytes > slot_bytes_) throw std::invalid_argument("mossimage TE: piece copy overruns slot buffer");
      MOSS_CUDA_OK(cudaMemcpyAsync(d_slot_ + c.offset, c.host, c.bytes, cudaMemcpyHostToDevice, stream));
    }
    const text_encoder::Layer lw = text_encoder::layer_moss_at(d_slot_, cfg, full);
    nn::Ctx ctx = nn::Ctx::over(d_work_, work_bytes_, stream);
    text_encoder::forward_lm_layer_bf16(ctx, layer, cfg, lw, r, d_h_, nullptr);
    MOSS_CUDA_OK(cudaStreamSynchronize(stream));
    // Triage face (probe-verbatim): per-layer post-block hidden snapshot when env points at a dir.
    const char* ldir = std::getenv("TELA_MOSS_E2E_DUMP_LAYERS");
    if (ldir && std::strcmp(ldir, "-") != 0) {
      std::vector<float> hbuf(static_cast<std::size_t>(rows) * cfg.hidden);
      cudaMemcpyAsync(hbuf.data(), d_h_, hbuf.size() * sizeof(float), cudaMemcpyDeviceToHost, stream);
      cudaStreamSynchronize(stream);
      FILE* f = fopen(
          (std::string(ldir) + "/layer_" + label + "_" + std::to_string(layer) + ".f32").c_str(), "wb");
      if (f) {
        fwrite(hbuf.data(), sizeof(float), hbuf.size(), f);
        fclose(f);
      }
    }
  }
  std::printf("  [%s] te tower %d/%d done (rows=%d)\n", label, cfg.layers, cfg.layers, rows);
  std::fflush(stdout);

  // Tower output -> production prompt features: RMSNorm final norm fp32->bf16 in one kernel into a
  // FRESH device buffer whose ownership moves to the caller (cudaFree after consumption).
  __nv_bfloat16* out = nullptr;
  MOSS_CUDA_OK(cudaMalloc(reinterpret_cast<void**>(&out), static_cast<std::size_t>(rows) * cfg.hidden *
                                                        sizeof(__nv_bfloat16)));
  text_encoder::rms_norm_f32_to_bf16(d_h_, d_fnorm_, rows, cfg.hidden, cfg.rms_eps, out, stream);
  MOSS_CUDA_OK(cudaStreamSynchronize(stream));
  return EncodedPrompt{.ctx_dev = out, .rows = rows, .ids = tokens.ids};
}

// ---- MossPipeline ------------------------------------------------------------------------------------------

engine::ModelSpec MossPipeline::spec() const {
  engine::ModelSpec s{};
  s.family = "mossimage";
  s.total_blocks = arch_.layers ? arch_.layers : k_default_layers;
  s.spatial_multiple = k_spatial_multiple;
  s.latent_channels = arch_.latent_channels ? arch_.latent_channels : k_default_latent_channels;
  s.default_fps = 0.f;
  s.requires_prompt = true;
  s.is_upscaler = false;
  s.supports_image = true;
  return s;
}

engine::RenderMeta MossPipeline::meta() const {
  return engine::RenderMeta{.family = "mossimage", .model = model_name_, .quant = "bf16"};
}

GuidanceResolution resolve_guidance(float cfg_scale) noexcept {
  if (std::isfinite(cfg_scale) && cfg_scale > 0.0f) {
    if (cfg_scale <= 1.0f) return {1.0f, false};              // 0 < cfg <= 1: single-pass collapse
    return {cfg_scale, true};                                 // cfg > 1: explicit guidance scale
  }
  return {k_guidance_scale, true};        // cfg <= 0 (unset/negative) or non-finite -> family default
}

void MossPipeline::configure(const engine::Options& opts, const gpu::Profile& profile, cudaStream_t stream,
                             tela_progress_fn fn, void* ctx) {
  (void)profile;
  progress_fn_ = fn;
  progress_ctx_ = ctx;
  device_ = opts.device;
  gpu::DeviceGuard dg(device_);
  stream_ = stream;
  validate(opts);

  steps_ = opts.steps > 0 ? opts.steps : k_default_steps;
  if (opts.has_explicit_cfg && !(std::isfinite(opts.cfg_scale) && opts.cfg_scale >= 0.0f))
    throw parse::ValidationError("mossimage: --cfg must be finite and >= 0", "cfg");
  if (steps_ < 1) throw parse::ValidationError("mossimage: --steps must be >= 1", "steps");

  namespace fs = std::filesystem;
  const auto roots = search_roots(opts);

  // ---- DiT trunk: explicit --model required (sharded HF tree directory or single file). ----
  if (opts.checkpoint.empty())
    throw parse::ValidationError("mossimage: --model <transformer tree|safetensors> is required", "checkpoint");
  auto st_tr = std::make_shared<const Safetensors>(Safetensors::resolve_checkpoint_path(opts.checkpoint));
  const auto arch = probe_arch(*st_tr);
  if (!arch)
    throw parse::ValidationError(
        std::string(opts.checkpoint.string()) + ": not a MOSSImage transformer checkpoint (fingerprint gate failed)",
        "checkpoint");
  arch_ = *arch;
  model_name_ = opts.checkpoint.filename().string();

  // ---- Text encoder + tokenizer resolution (narrow honest heuristics; fingerprint gates below). ----
  fs::path te_path;
  if (!opts.text_encoder.empty()) {
    te_path = opts.text_encoder;
  } else {
    for (const parse::ModelRoot& rt : roots) {
      for (const char* sub : {"text_encoder", "text_encoders"}) {
        const fs::path cand = rt.dir / sub;
        if (has_dir(cand) && has_file(cand / "config.json")) {
          te_path = cand;
          break;
        }
      }
      if (!te_path.empty()) break;
    }
  }
  if (te_path.empty())
    throw parse::ValidationError("mossimage: text encoder not found under the model roots; pass --text-encoder "
                                 "<MOSS TE tree|safetensors>",
                                 "text-encoder");

  fs::path tok_path;
  if (!opts.tokenizer.empty()) {
    tok_path = opts.tokenizer;
  } else {
    tok_path = te_path.parent_path() / "tokenizer";
    if (!(has_dir(tok_path) && has_file(tok_path / "tokenizer.json"))) {
      tok_path.clear();
      for (const parse::ModelRoot& rt : roots) {
        const fs::path cand = rt.dir / "tokenizer";
        if (has_dir(cand) && has_file(cand / "tokenizer.json")) {
          tok_path = cand;
          break;
        }
      }
    }
  }
  if (tok_path.empty() || !(has_dir(tok_path) && has_file(tok_path / "tokenizer.json")))
    throw parse::ValidationError("mossimage: tokenizer directory not found; pass an explicit tokenizer path",
                                 "tokenizer");

  // ---- VAE: family-owned "vae=" extra override first, then the conventional vae/ subfolder. ----
  fs::path vae_path;
  for (const std::string& e : opts.extra) {
    const auto kv = parse::split_pair(e, true);
    if (kv.has_eq && kv.key == "vae") vae_path = fs::path(std::string(kv.value));
  }
  if (vae_path.empty()) {
    for (const parse::ModelRoot& rt : roots) {
      const fs::path cand = rt.dir / "vae" / "diffusion_pytorch_model.safetensors";
      if (has_file(cand)) {
        vae_path = cand;
        break;
      }
    }
  }
  if (vae_path.empty() || !has_file(vae_path))
    throw parse::ValidationError("mossimage: Flux2 VAE safetensors not found; pass vae=<path>", "vae");

  // ---- Load order mirrors the E-MOSS-E2E posture: TE session -> DiT resident -> VAE decoder. ----
  te_.open(te_path, tok_path, stream_);
  // The reference chain feeds TE hidden states straight into the transformer's text embedder
  // (:381 -> :411): widths MUST agree or the released pipeline itself could not run.
  if (static_cast<int>(te_.config().hidden) != arch_.text_dim)
    throw parse::ValidationError("mossimage: TE hidden != transformer text_dim -- chain wiring assumption broken",
                                 "text-encoder");

  dit_.load(st_tr, arch_, device_, stream_);
  if (!dit_.loaded()) throw std::runtime_error("mossimage: DiT failed to load");

  const auto st_vae = std::make_shared<Safetensors>(vae_path);
  vae_.load(*st_vae, stream_);
  if (!vae_.loaded() || vae_.packed_channels() != arch_.latent_channels)
    throw parse::ValidationError("mossimage: VAE geometry unexpected (packed channels must equal the DiT latent "
                                 "width)",
                                 "vae");

  MOSS_CUDA_OK(cudaMalloc(&scratch_mem_, k_sample_scratch));
  scratch_bytes_ = k_sample_scratch;
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  ready_ = true;
}

engine::RenderResult MossPipeline::render(const tela_inputs& in, cudaStream_t stream, tela_progress_fn fn,
                                          void* ctx) {
  TELA_CHECK(ready_, "mossimage: pipeline not configured");
  progress_fn_ = fn;
  progress_ctx_ = ctx;
  stream_ = stream;
  gpu::DeviceGuard dg(device_);
  if (!in.prompt || !*in.prompt) throw parse::ValidationError("mossimage: prompt is required", "prompt");

  const int width = in.width > 0 ? in.width : 1024;
  const int height = in.height > 0 ? in.height : 1024;
  if (width <= 0 || height <= 0 || (width % k_spatial_multiple) != 0 || (height % k_spatial_multiple) != 0)
    throw parse::ValidationError(
        std::string("mossimage: output ") + std::to_string(width) + "x" + std::to_string(height) +
            " must be positive multiples of " + std::to_string(k_spatial_multiple),
        "size");

  const auto t_all_start = std::chrono::steady_clock::now();
  emit(fn, ctx, TELA_STAGE_ENCODE_START, 0, steps_);

  // Positive branch through the sunk tower face; label keeps console shape ("engine"/"engine-neg").
  EncodedPrompt pos = te_.encode(in.prompt, "engine", stream_);
  const std::string neg_text = in.prompt_neg ? std::string(in.prompt_neg) : std::string();
  if (!neg_ctx_.ctx_dev || neg_text != neg_text_) {
    if (neg_ctx_.ctx_dev) {
      (void)cudaFree(neg_ctx_.ctx_dev);
      neg_ctx_ = EncodedPrompt{};
    }
    neg_ctx_ = te_.encode(neg_text, "engine-neg", stream_);
    neg_text_ = neg_text;
  }
  dump_ctx_stats("engine", pos.ctx_dev, pos.rows, te_.config().hidden, neg_ctx_.ctx_dev, neg_ctx_.rows, "engine-neg",
                 stream_);
  const double encode_ms = engine::elapsed_ms(t_all_start);

  // Sample parameter mapping: see the resolve_guidance doc block for the three-way rule.
  const GuidanceResolution gres = resolve_guidance(in.cfg_scale);
  const float guidance = gres.guidance;

  SampleRequest req{};
  req.height = height;
  req.width = width;
  req.steps = steps_;
  req.guidance_scale = guidance;
  req.seed = in.seed != 0 ? in.seed : k_default_seed;
  req.max_sequence_length = max_sequence_length_;

  const auto t_sample_start = std::chrono::steady_clock::now();
  emit(fn, ctx, TELA_STAGE_SAMPLE_START, 0, steps_);
  nn::Ctx c = nn::Ctx::over(scratch_mem_, scratch_bytes_, stream_);
  std::vector<double> step_ms;
  auto t_step_prev = std::chrono::steady_clock::now();
  const StepTrace trace = [&](int i, double, const float*, const float*, const float*, std::size_t) {
    const auto now = std::chrono::steady_clock::now();
    step_ms.push_back(std::chrono::duration<double, std::milli>(now - t_step_prev).count());
    t_step_prev = now;
    emit(fn, ctx, TELA_STAGE_STEP_X0, i, steps_);
  };
  const moss::SampleResult res =
      sample_moss(c, dit_, req, {.ctx_dev = pos.ctx_dev, .text_len = pos.rows},
                  {.ctx_dev = neg_ctx_.ctx_dev, .text_len = neg_ctx_.rows}, stream_, trace);
  (void)cudaFree(pos.ctx_dev);
  const double sample_ms = engine::elapsed_ms(t_sample_start);

  const std::size_t expect_latents =
      static_cast<std::size_t>(arch_.latent_channels) * (static_cast<std::size_t>(height) / k_spatial_multiple) *
      (static_cast<std::size_t>(width) / k_spatial_multiple);
  if (res.latents_chw_f32.size() != expect_latents)
    throw std::runtime_error("mossimage: sample result latent geometry unexpected");
  for (const float v : res.latents_chw_f32)
    if (!std::isfinite(v)) throw std::runtime_error("mossimage: sampled latents carry non-finite values");

  // VAE decode: packed CHW fp32 device -> W*H interleaved RGB u8 (tela_outputs RGB24 contract).
  emit(fn, ctx, TELA_STAGE_DECODE_START, steps_, steps_);
  const auto t_decode_start = std::chrono::steady_clock::now();
  void* z_dev = nullptr;
  MOSS_CUDA_OK(cudaMalloc(&z_dev, res.latents_chw_f32.size() * sizeof(float)));
  std::vector<std::uint8_t> rgb;
  try {
    MOSS_CUDA_OK(cudaMemcpyAsync(z_dev, res.latents_chw_f32.data(), res.latents_chw_f32.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_));
    rgb = decode_flux2_rgb(vae_, static_cast<const float*>(z_dev), height / k_spatial_multiple,
                           width / k_spatial_multiple, arch_.latent_channels, stream_);
  } catch (...) {
    (void)cudaFree(z_dev);
    throw;
  }
  (void)cudaFree(z_dev);
  const double decode_ms = engine::elapsed_ms(t_decode_start);
  emit(fn, ctx, TELA_STAGE_DECODE_DONE, steps_, steps_);

  engine::RenderResult out;
  out.frames = std::move(rgb);
  out.frame_count = 1;
  out.width = width;
  out.height = height;
  out.fps = 0.f;
  out.latent = res.latents_chw_f32;  // host copy kept for path-alignment diffs (W1 face)
  out.latent_c = arch_.latent_channels;
  out.latent_t = 1;
  out.latent_h = height / k_spatial_multiple;
  out.latent_w = width / k_spatial_multiple;
  out.encode_ms = encode_ms;
  out.sample_ms = sample_ms;
  out.decode_ms = decode_ms;
  out.step_ms = std::move(step_ms);
  out.peak_bytes = c.peak_bytes;
  emit(fn, ctx, TELA_STAGE_DONE, steps_, steps_);
  return out;
}

void MossPipeline::free_vram(cudaStream_t stream) {
  gpu::DeviceGuard dg(device_);
  stream_ = stream;
  release_impl();
}

void MossPipeline::release_vram(cudaStream_t stream) noexcept {
  try {
    free_vram(stream);
  } catch (...) {
  }
}

MossPipeline::~MossPipeline() { release_impl(); }

void MossPipeline::emit(tela_progress_fn fn, void* ctx, tela_stage stage, int step, int steps) const {
  engine::ProgressMeta meta;
  meta.quant = "bf16";
  engine::emit_progress(fn, ctx, stage, step, steps, 0, 0, 0, 0, 1, meta);
}

void MossPipeline::release_impl() {
  if (scratch_mem_) {
    (void)cudaFree(scratch_mem_);
    scratch_mem_ = nullptr;
  }
  scratch_bytes_ = 0;
  if (neg_ctx_.ctx_dev) {
    (void)cudaFree(neg_ctx_.ctx_dev);
    neg_ctx_ = EncodedPrompt{};
  }
  neg_text_.clear();
  if (te_.opened()) te_.close(stream_);
  if (dit_.loaded()) dit_.release_vram(stream_);
  vae_.reset();
  ready_ = false;
}

// ---- Family option surface ---------------------------------------------------------------------------------

std::span<const engine::OptionDef> option_defs() noexcept {
  using engine::HttpPolicy;
  using engine::OptionDef;
  using engine::OptionKind;
  static constexpr OptionDef k_defs[] = {
      {.key = "vae", .kind = OptionKind::model_asset, .http = HttpPolicy::deny, .model_subdir = "vae"},
  };
  return k_defs;
}

void validate(const engine::Options& opts) {
  // Engine-core keys never reach extra (apply_option consumed them upstream); anything that lands
  // here except the family-owned "vae" override -- or engine-core's leaked quant sub-forms -- is an
  // unknown key and gets rejected loudly (negative contract asserted in tests).
  static constexpr std::array<std::string_view, 2> k_allowed_extra{"vae", "quant"};
  for (const std::string& e : opts.extra) {
    const auto kv = parse::split_pair(e, true);
    bool allowed = false;
    for (const std::string_view a : k_allowed_extra)
      if (kv.key == a) allowed = true;
    if (!allowed)
      throw parse::ValidationError("mossimage: unsupported option '" + kv.key +
                                       "' (family extras: vae=<path>)",
                                   kv.key);
  }
}

}  // namespace tela::models::moss