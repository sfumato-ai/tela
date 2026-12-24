#include "models/moss/pipeline.h"

#include "models/moss/pipeline_impl.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/moss/config.h"
#include "models/moss/kernels/ops.h"
#include "nn/ctx.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace tela::models::moss {
namespace {

struct DevBuf {
  void* ptr = nullptr;
  void alloc(std::size_t bytes) {
    CUDA_CHECK(cudaMalloc(&ptr, bytes));
  }
  template <class T>
  T* as() const {
    return static_cast<T*>(ptr);
  }
  ~DevBuf() {
    if (ptr) (void)cudaFree(ptr);
  }
};

template <class T>
void upload(T* dst, const T* src, std::size_t count, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src, count * sizeof(T), cudaMemcpyHostToDevice, stream));
}

}  // namespace

SampleResult sample_moss(nn::Ctx& c, MossDit& dit, const SampleRequest& req, const PromptFeatures& pos,
                         const PromptFeatures& neg, cudaStream_t stream, const StepTrace& trace) {
  // ---- Reference guard transcription (:272-273, :369-378) -------------------------------
  if (req.height <= 0 || req.width <= 0 || req.height % k_spatial_multiple || req.width % k_spatial_multiple)
    throw std::invalid_argument("moss sample: height/width must be positive multiples of 16");
  if (req.steps < 1) throw std::invalid_argument("moss sample: steps must be >= 1");
  if (!std::isfinite(req.guidance_scale) || req.guidance_scale < 0.0f)
    throw std::invalid_argument("moss sample: guidance_scale must be finite and >= 0");
  if (!(1 <= req.max_sequence_length && req.max_sequence_length <= 4096))
    throw std::invalid_argument("moss sample: max_sequence_length must be between 1 and 4096");
  if (!pos.ctx_dev || pos.text_len <= 0 || !neg.ctx_dev || neg.text_len <= 0)
    throw std::invalid_argument("moss sample: prompt features required (both CFG branches always run)");
  if (pos.text_len > req.max_sequence_length || neg.text_len > req.max_sequence_length)
    throw std::invalid_argument("moss sample: text length exceeds max_sequence_length");
  if (!dit.loaded()) throw std::invalid_argument("moss sample: dit not loaded");
  for (int idx : req.uncond_skip_layers)
    if (idx < 0 || idx >= dit.arch().layers)
      throw std::invalid_argument("moss sample: uncond_skip_layers index out of range");

  TELA_CHECK(stream, "moss sample: null stream");
  const MossArch& arch = dit.arch();
  const int d = arch.dim;
  const int lc = arch.latent_channels;
  const int H = req.height / k_spatial_multiple, W = req.width / k_spatial_multiple;  // token grid (:399)
  const int n_tok = H * W;
  const int seq_pos = n_tok + pos.text_len;
  const int seq_neg = n_tok + neg.text_len;
  const std::size_t z_count = std::size_t(lc) * n_tok;
  const bool do_cfg = req.guidance_scale != 1.0f;  // :391

  // ---- Schedule (pure CPU, anti-double-shift baked into FlowMatchSchedule) --------------
  FlowMatchSchedule sched;
  sched.set_timesteps(req.steps, req.schedule);
  const std::size_t n_steps = sched.step_count();

  // ---- Device workspace -----------------------------------------------------------------
  const std::vector<float> bands = rope_bands_f32(arch.num_bands(), arch.rope_base);
  std::vector<__nv_bfloat16> table_pos, table_neg;
  build_rope_table_bf16(H, W, pos.text_len, bands, table_pos);  // per-branch tables (:250)
  build_rope_table_bf16(H, W, neg.text_len, bands, table_neg);

  DevBuf z_dev, v_pos, v_neg, combined, mod_dev, head_dev;
  DevBuf rope_pos, rope_neg, h_pos, h_neg, txt_pos, txt_neg;
  z_dev.alloc(z_count * sizeof(float));
  v_pos.alloc(z_count * sizeof(float));
  v_neg.alloc(do_cfg ? z_count * sizeof(float) : 0);
  combined.alloc(z_count * sizeof(float));
  mod_dev.alloc(std::size_t(6) * d * sizeof(__nv_bfloat16));
  head_dev.alloc(std::size_t(2) * d * sizeof(__nv_bfloat16));
  rope_pos.alloc(table_pos.size() * sizeof(__nv_bfloat16));
  rope_neg.alloc(table_neg.size() * sizeof(__nv_bfloat16));
  h_pos.alloc(std::size_t(seq_pos) * d * sizeof(float));
  h_neg.alloc(std::size_t(seq_neg) * d * sizeof(float));
  txt_pos.alloc(std::size_t(pos.text_len) * d * sizeof(__nv_bfloat16));
  txt_neg.alloc(std::size_t(neg.text_len) * d * sizeof(__nv_bfloat16));

  // ctx_dev is const-qualified at the API boundary; the DiT text leg only ever READS it.
  __nv_bfloat16* ctx_pos_dev = const_cast<__nv_bfloat16*>(pos.ctx_dev);
  __nv_bfloat16* ctx_neg_dev = const_cast<__nv_bfloat16*>(neg.ctx_dev);
  BranchState br_pos{.h_dev = h_pos.as<float>(),
                     .rope_dev = rope_pos.as<__nv_bfloat16>(),
                     .ctx_in_dev = ctx_pos_dev,
                     .txt_dev = txt_pos.as<__nv_bfloat16>(),
                     .video_tokens = n_tok,
                     .text_len = pos.text_len};
  BranchState br_neg{};
  if (do_cfg) {
    br_neg.h_dev = h_neg.as<float>();
    br_neg.rope_dev = rope_neg.as<__nv_bfloat16>();
    br_neg.ctx_in_dev = ctx_neg_dev;
    br_neg.txt_dev = txt_neg.as<__nv_bfloat16>();
    br_neg.video_tokens = n_tok;
    br_neg.text_len = neg.text_len;
  }

  upload(rope_pos.as<__nv_bfloat16>(), table_pos.data(), table_pos.size(), stream);
  upload(rope_neg.as<__nv_bfloat16>(), table_neg.data(), table_neg.size(), stream);

  // NOTE: the text legs are NOT step-invariant. The joint main blocks
  // mutate ALL sequence rows of h -- text tail included -- via the gated residuals over
  // rows==seq_len (dit.cpp run_block_core), and the reference forward RE-EMBEDS text from the raw
  // context on EVERY call (pipeline_moss_image.py :247-252 inside forward(), invoked once per
  // denoise step). Both embed legs therefore run INSIDE the step loop below; hoisting them out
  // of the loop would cache a stale, residual-mutated text state (the loop-vs-reference
  // differential caught exactly that class of drift: final rel_l2 0.91 -> 3.15e-2 after the fix).

  // ---- Initial noise (:401-402): randn fp32 straight from philox -------------------------
  // Env-gated differential hook: when TELA_MOSS_LOOP_LATENT_NPY points at
  // an npy [C,H,W] fp32 file matching z_count, it OVERRIDES the philox draw so the native loop can be
  // replayed against an externally-generated trajectory on byte-identical inputs. Default unset ->
  // production behavior is the philox draw below, unchanged. The npy parser here is intentionally
  // minimal (magic + version-aware header_len + '<f4' shape tuple) and throws on anything else.
  {
    const char* lp = std::getenv("TELA_MOSS_LOOP_LATENT_NPY");
    bool injected = false;
    if (lp && *lp) {
      std::ifstream lf(lp, std::ios::binary);
      if (!lf) throw std::invalid_argument(std::string("moss sample: LOOP_LATENT_NPY cannot open ") + lp);
      char magic[6];
      lf.read(magic, 6);
      if (!lf || std::memcmp(magic, "\x93NUMPY", 6) != 0)
        throw std::invalid_argument("moss sample: LOOP_LATENT_NPY not an npy file");
      char ver[2];
      lf.read(ver, 2);
      std::uint32_t hlen = 0;
      if (ver[0] == 1) {
        char lb[2];
        lf.read(lb, 2);
        hlen = static_cast<unsigned char>(lb[0]) | (static_cast<unsigned char>(lb[1]) << 8);
      } else {
        char lb[4];
        lf.read(lb, 4);
        hlen = static_cast<unsigned char>(lb[0]) | (static_cast<unsigned char>(lb[1]) << 8) |
               (static_cast<unsigned char>(lb[2]) << 16) | (static_cast<unsigned char>(lb[3]) << 24);
      }
      std::string hdr(hlen, '\0');
      lf.read(hdr.data(), std::streamsize(hlen));
      if (hdr.find("'descr': '<f4'") == std::string::npos)
        throw std::invalid_argument("moss sample: LOOP_LATENT_NPY must be float32 ('<f4')");
      std::vector<float> buf(z_count);
      lf.read(reinterpret_cast<char*>(buf.data()), std::streamsize(z_count * sizeof(float)));
      if (!lf) throw std::invalid_argument("moss sample: LOOP_LATENT_NPY truncated payload");
      upload(static_cast<float*>(z_dev.ptr), buf.data(), z_count, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::printf("[moss loop-gt] initial latent INJECTED from %s (%zu elems)\n", lp, z_count);
      injected = true;
    }
    if (!injected) ops::fill_normal_f32(static_cast<float*>(z_dev.ptr), z_count, req.seed, stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  // Env-gated per-step trace (debug face; mirrors the zimage dump_stats pattern).
  const bool dbg_stats = std::getenv("TELA_MOSS_DEBUG_STATS") != nullptr;
  auto dump_stats = [&](const char* tag, const float* dev_ptr, std::size_t n) {
    if (!dbg_stats && !trace) return;
    std::vector<float> host(n);
    CUDA_CHECK(cudaMemcpyAsync(host.data(), dev_ptr, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double sum = 0.0, sq = 0.0, mx = 0.0;
    for (float v : host) {
      sum += v;
      sq += double(v) * v;
      mx = std::max(mx, double(std::fabs(v)));
    }
    std::printf("[moss %s] mean=%.6f rms=%.6f absmax=%.6f\n", tag, sum / double(n), std::sqrt(sq / double(n)), mx);
  };

  // ---- Sampling loop (:409-425) -----------------------------------------------------------
  SampleResult result;
  result.executed_steps = int(n_steps);
  result.sigmas_used.reserve(n_steps + 1);
  result.timesteps_used.reserve(n_steps);
  for (std::size_t i = 0; i < n_steps; ++i) {
    result.sigmas_used.push_back(double(sched.sigma(i)));
    result.timesteps_used.push_back(sched.timestep(i));
    const double timestep = sched.timestep(i);  // fp32-grid value widened losslessly (:232)

    // Time/modulation chain runs ONCE per step, shared by both CFG branches (:240-241).
    dit.compute_modulations(c, timestep, static_cast<__nv_bfloat16*>(mod_dev.ptr),
                            static_cast<__nv_bfloat16*>(head_dev.ptr), stream);

    // Video embed leg refreshes ONLY the video rows; both branches share latents (:413/:417).
    dit.embed_video(c, static_cast<const float*>(z_dev.ptr), H, W, br_pos.h_dev, stream);
    if (do_cfg) dit.embed_video(c, static_cast<const float*>(z_dev.ptr), H, W, br_neg.h_dev, stream);

    // Text legs rerun EVERY step (root-cause fix): fresh proj + _TextBlocks + widen into the h
    // text-tail rows, mirroring the reference's per-call re-embedding (:247-252). Without this the
    // blocks' full-row residual updates leave yesterday's mutated text rows behind for tomorrow's
    // step to consume. Cost is negligible: S<=16 tokens vs 42 main blocks over seq_len rows.
    dit.embed_text_branch(c, br_pos, stream);
    if (do_cfg) dit.embed_text_branch(c, br_neg, stream);

    for (int idx = 0; idx < arch.layers; ++idx) {
      const bool skip_neg = do_cfg &&
                            std::find(req.uncond_skip_layers.begin(), req.uncond_skip_layers.end(), idx) !=
                                req.uncond_skip_layers.end();
      if (do_cfg && !skip_neg)
        dit.run_main_block_pair(c, idx, br_pos, br_neg, static_cast<const __nv_bfloat16*>(mod_dev.ptr), stream);
      else
        dit.run_main_block_one(c, idx, br_pos, static_cast<const __nv_bfloat16*>(mod_dev.ptr), stream);
    }

    dit.run_head(c, br_pos, static_cast<const __nv_bfloat16*>(head_dev.ptr), H, W,
                 static_cast<float*>(v_pos.ptr), stream);
    if (do_cfg)
      dit.run_head(c, br_neg, static_cast<const __nv_bfloat16*>(head_dev.ptr), H, W,
                   static_cast<float*>(v_neg.ptr), stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Env-gated SELF-CONSISTENCY split: reconstruct the POST-update state
    // that this very iteration's euler rule will produce (z_pre + delta*v_pos, both already on
    // device), then replay ONE full native forward on it through a FRESH scratch arena and compare
    // element-wise against the v_pos just computed in-loop. Aligned => kernels deterministic and
    // arena-independent, divergence lives elsewhere; mismatched => in-loop state/pipeline differs
    // from the isolated replay domain. Debug face only: never touches the production path.
    if (const char* sp = std::getenv("TELA_MOSS_LOOP_SELFPLAY"); sp && *sp) {
      const float delta_i = static_cast<float>(sched.euler_delta(i));
      constexpr std::size_t k_self_bytes = 8ull << 30;
      void* d_self = nullptr;
      CUDA_CHECK(cudaMalloc(&d_self, k_self_bytes));
      nn::Ctx c_self = nn::Ctx::over(d_self, k_self_bytes, stream);
      DevBuf z_post, h_buf, txt_buf, mod_s, head_s, v_chk, rope_s;
      z_post.alloc(z_count * sizeof(float));
      h_buf.alloc(std::size_t(seq_pos) * d * sizeof(float));
      txt_buf.alloc(std::size_t(pos.text_len) * d * sizeof(__nv_bfloat16));
      mod_s.alloc(std::size_t(6) * d * sizeof(__nv_bfloat16));
      head_s.alloc(std::size_t(2) * d * sizeof(__nv_bfloat16));
      v_chk.alloc(z_count * sizeof(float));
      rope_s.alloc(table_pos.size() * sizeof(__nv_bfloat16));
      // z_post = z_pre + delta * v_pos, all on device (euler semantics without storing).
      ops::euler_step_f32(static_cast<float*>(z_post.ptr), static_cast<const float*>(v_pos.ptr), delta_i,
                          z_count, false, stream);
      upload(rope_s.as<__nv_bfloat16>(), table_pos.data(), table_pos.size(), stream);
      BranchState br_self{.h_dev = h_buf.as<float>(),
                          .rope_dev = rope_s.as<__nv_bfloat16>(),
                          .ctx_in_dev = ctx_pos_dev,
                          .txt_dev = txt_buf.as<__nv_bfloat16>(),
                          .video_tokens = n_tok,
                          .text_len = pos.text_len};
      dit.compute_modulations(c_self, timestep, static_cast<__nv_bfloat16*>(mod_s.ptr),
                              static_cast<__nv_bfloat16*>(head_s.ptr), stream);
      dit.embed_video(c_self, static_cast<const float*>(z_post.ptr), H, W, h_buf.as<float>(), stream);
      dit.embed_text_branch(c_self, br_self, stream);
      for (int idx2 = 0; idx2 < arch.layers; ++idx2)
        dit.run_main_block_one(c_self, idx2, br_self, static_cast<const __nv_bfloat16*>(mod_s.ptr), stream);
      dit.run_head(c_self, br_self, static_cast<const __nv_bfloat16*>(head_s.ptr), H, W,
                   static_cast<float*>(v_chk.ptr), stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<float> a(z_count), b(z_count);
      CUDA_CHECK(cudaMemcpyAsync(a.data(), v_chk.ptr, z_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(b.data(), v_pos.ptr, z_count * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      double se = 0, sr = 0, mx = 0;
      for (std::size_t j = 0; j < z_count; ++j) {
        const double dd = double(a[j]) - double(b[j]);
        se += dd * dd;
        sr += double(b[j]) * double(b[j]);
        if (std::fabs(dd) > mx) mx = std::fabs(dd);
      }
      std::printf("[moss selfplay] step %zu t=%.1f post-replay-vs-inloop rel_l2=%.6e max_abs=%.6e\n", i,
                  timestep, std::sqrt(se) / std::sqrt(std::max(sr, 1e-30)), mx);
      std::fflush(stdout);
    }
    dump_stats(("step" + std::to_string(i)).c_str(), static_cast<const float*>(z_dev.ptr), z_count);
    if (trace) trace(int(i), timestep, static_cast<const float*>(z_dev.ptr),
                     static_cast<const float*>(v_pos.ptr),
                     do_cfg ? static_cast<const float*>(v_neg.ptr) : nullptr, z_count);

    // CFG combine in fp32 (:411-418); guidance==1 collapses to plain conditional above.
    if (do_cfg)
      ops::cfg_combine_f32(static_cast<float*>(combined.ptr), static_cast<const float*>(v_pos.ptr),
                           static_cast<const float*>(v_neg.ptr), req.guidance_scale, z_count, stream);

    // Euler update (:425 via scheduler.step): prev = sample + (sigma_next - sigma) * v.
    // round_bf16 mirrors the reference's terminal `prev_sample.to(model_output.dtype)` cast (:526):
    // env TELA_MOSS_EULER_BF16=1 requantizes each stored latent onto the bf16 grid before it
    // re-enters the DiT; unset keeps the pure-fp32 integration (pre-FIX behavior, A/B face).
    const char* euler_bf16_env = std::getenv("TELA_MOSS_EULER_BF16");
    const bool euler_round_bf16 = euler_bf16_env && euler_bf16_env[0] == '1';
    const float delta = static_cast<float>(sched.euler_delta(i));
    ops::euler_step_f32(static_cast<float*>(z_dev.ptr),
                        do_cfg ? static_cast<const float*>(combined.ptr) : static_cast<const float*>(v_pos.ptr),
                        delta, z_count, euler_round_bf16, stream);
  }

  result.latents_chw_f32.resize(z_count);
  CUDA_CHECK(cudaMemcpyAsync(result.latents_chw_f32.data(), z_dev.ptr, z_count * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return result;
}

// ---- Family registration face --------------------------------------------------------------------

std::optional<engine::ModelSpec> probe_model_spec(const Safetensors& st) {
  // Fingerprint leg reuses the released-anchor contract from config.h/dit_weights.cpp verbatim:
  // video_embedder / layers.N.norm1 counting plus the optional companion anchors, cross-checked
  // against transformer/config.json when present. Foreign or contract-violating inputs stay nullopt.
  const std::optional<MossArch> arch = probe_arch(st);
  if (!arch.has_value()) return std::nullopt;
  engine::ModelSpec spec{};
  spec.family = "mossimage";
  spec.total_blocks = arch->layers;
  spec.spatial_multiple = k_spatial_multiple;   // height/width multiples of 16 (reference :369 guard)
  spec.latent_channels = arch->latent_channels; // DiT-side packed latent width (VAE 32ch x patch[2,2])
  spec.default_fps = 0.f;
  spec.supports_video = false;
  spec.requires_prompt = true;
  spec.is_upscaler = false;
  spec.supports_image = true;
  return spec;
}

engine::Family family() {
  // create/options/validate carry real implementations (MossPipeline + the shared generation
  // chain live in pipeline_impl.{h,cpp}).
  // find_default_ckpt HONESTLY STAYS nullptr: the released artifact is a sharded HF index layout
  // whose production-root naming is unverified -- no guessy resolver is fabricated. quantize /
  // resolve_alias remain nullptr likewise. The engine-side null-create fail-fast guard is kept as
  //-is for future families.
  engine::Family f{};
  f.name = "mossimage";
  f.probe = &probe_model_spec;
  f.options = &option_defs;
  f.validate = &validate;
  f.find_default_ckpt = nullptr;  // sharded index layout; production-root naming unverified (evidence registered)
  f.create = []() -> std::unique_ptr<engine::Pipeline> {
    return std::unique_ptr<engine::Pipeline>(new tela::models::moss::MossPipeline());
  };
  f.quantize = nullptr;
  f.resolve_alias = nullptr;
  return f;
}

}