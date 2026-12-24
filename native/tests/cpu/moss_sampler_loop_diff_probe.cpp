// Sampling-LOOP assembly differential vs EXTERNAL ground truth.
// Motivation: every stage kernel already passed its own external-truth differential (DiT blocks/head
// max rel_l2 ~1.8e-2, scheduler grid <=8.4e-7, VAE byte-exact after the identity-residual fix), yet
// the composed e2e image was pseudo-content texture with zero prompt correspondence. That failure
// pattern localizes to LOOP ASSEMBLY -- the one seam no external oracle had ever covered. This probe
// replays the native sampling loop on BYTE-IDENTICAL inputs to a real HF run (fixtures under
// sampler_gt.py): seed-1234 randn initial latent [128,8,8] fp32 injected through the env-gated
// TELA_MOSS_LOOP_LATENT_NPY hook, the exact HF TE ctx rows (hf_ctx_bf16.raw), guidance collapsed to
// 1.0 (single conditional branch == the reference's no-CFG path), 8x8 latents / 50 steps. Final
// latents are compared element-wise; per-step z_rms traces are printed for trajectory alignment.
#include "check.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/moss/dit.h"
#include "models/moss/pipeline.h"
#include "nn/ctx.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace moss = tela::models::moss;
namespace fs = std::filesystem;

#define CUDA_OK(call)                                                                              \
  do {                                                                                             \
    cudaError_t err__ = (call);                                                                    \
    check::require(err__ == cudaSuccess, std::string("CUDA: ") + #call + " -> " +                  \
                                                             cudaGetErrorString(err__));           \
  } while (0)

static std::size_t data_size(const std::vector<std::int64_t>& shape) {
  std::size_t n = 1;
  for (const auto s : shape) n *= std::size_t(s);
  return n;
}

// npy leading-dim sanity vs an expected count (shape[0] must match what we collected).
static bool ps_ok(std::int64_t got, std::size_t want) {
  return got >= 0 && static_cast<std::size_t>(got) == want;
}

bool read_npy_f32(const fs::path& p, std::vector<std::int64_t>& shape_out, std::vector<float>& out) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return false;
  char magic[6];
  f.read(magic, 6);
  if (!f || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
  char version[2];
  f.read(version, 2);
  if (!f) return false;
  std::uint32_t header_len = 0;
  if (version[0] == 1) {
    char len_bytes[2];
    f.read(len_bytes, 2);
    if (!f) return false;
    header_len = static_cast<unsigned char>(len_bytes[0]) | (static_cast<unsigned char>(len_bytes[1]) << 8);
  } else {
    char len_bytes[4];
    f.read(len_bytes, 4);
    if (!f) return false;
    header_len = static_cast<unsigned char>(len_bytes[0]) | (static_cast<unsigned char>(len_bytes[1]) << 8) |
                 (static_cast<unsigned char>(len_bytes[2]) << 16) |
                 (static_cast<unsigned char>(len_bytes[3]) << 24);
  }
  std::string header(header_len, '\0');
  f.read(header.data(), std::streamsize(header_len));
  if (!f) return false;
  const bool is_float32 = header.find("'descr': '<f4'") != std::string::npos;
  check::require(is_float32, p.string() + ": expected float32 npy");
  const std::size_t open = header.find('(');
  check::require(open != std::string::npos, p.string() + ": npy header missing '('");
  const std::size_t close = header.find(')', open + 1);
  check::require(close != std::string::npos, p.string() + ": unclosed ')'");
  const std::string inner = header.substr(open + 1, close - open - 1);
  std::stringstream ss(inner);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    size_t i = 0, j = tok.size();
    while (i < j && isspace(static_cast<unsigned char>(tok[i]))) ++i;
    while (j > i && isspace(static_cast<unsigned char>(tok[j - 1]))) --j;
    if (j > i) shape_out.push_back(std::stoll(tok.substr(i, j - i)));
  }
  const std::size_t n = data_size(shape_out);
  out.resize(n);
  f.read(reinterpret_cast<char*>(out.data()), std::streamsize(n * sizeof(float)));
  if (!f) throw std::runtime_error(p.string() + ": truncated payload");
  return true;
}

}  // namespace

int main() {
  return check::run("moss_sampler_loop_diff_probe", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};

    const fs::path gt_dir = check::repo(".scratch/T2C-FIX/sampler_gt");
    if (!fs::exists(gt_dir / "hf_initial_latent_f32.npy")) throw check::Skip{"missing HF sampler GT fixtures"};
    if (!fs::exists(gt_dir / "hf_ctx_bf16.raw")) throw check::Skip{"missing HF ctx bf16 raw dump"};

    // ---- byte-identical inputs ------------------------------------------------------------------
    std::vector<std::int64_t> z_shape;
    std::vector<float> hf_z_init;
    check::require(read_npy_f32(gt_dir / "hf_initial_latent_f32.npy", z_shape, hf_z_init),
                   "initial latent npy unreadable");
    check::require(z_shape.size() == 3 && z_shape[0] == 128 && z_shape[1] == 8 && z_shape[2] == 8,
                   "HF initial latent geometry unexpected");
    std::vector<std::int64_t> zf_shape;
    std::vector<float> hf_z_final;
    check::require(read_npy_f32(gt_dir / "hf_final_latent_f32.npy", zf_shape, hf_z_final),
                   "final latent npy unreadable");
    std::ifstream raw(gt_dir / "hf_ctx_bf16.raw", std::ios::binary);
    check::require(raw.good(), "ctx raw unreadable");
    std::vector<__nv_bfloat16> ctx_host;
    {
      std::uint16_t w;
      while (raw.read(reinterpret_cast<char*>(&w), 2)) ctx_host.push_back(*reinterpret_cast<const __nv_bfloat16*>(&w));
    }
    check::require(ctx_host.size() % 4096 == 0 && ctx_host.size() >= 4096, "ctx raw length not a multiple of text_dim");
    const int text_len = static_cast<int>(ctx_host.size() / 4096);
    std::printf("[loop-gt] inputs: latent=(128,8,8) ctx_rows=%d\n", text_len);

    // ---- DiT load through the released multi-shard face -----------------------------------------
    const fs::path tr_dir = check::repo(".scratch/T2A/moss/transformer");
    if (!fs::is_directory(tr_dir)) throw check::Skip{"missing transformer tree " + tr_dir.string()};
    const auto st_tr = std::make_shared<Safetensors>(Safetensors::resolve_checkpoint_path(tr_dir));
    auto arch = moss::probe_arch(*st_tr);
    check::require(arch.has_value(), "DiT arch probe failed");
    moss::MossDit dit;
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
      dit.load(st_tr, *arch, 0, stream);
      check::require(dit.loaded(), "DiT failed to load");

      // ctx upload exactly as PromptFeatures expects: [text_len, text_dim] bf16 on device.
      void* ctx_dev = nullptr;
      CUDA_OK(cudaMalloc(&ctx_dev, ctx_host.size() * sizeof(__nv_bfloat16)));
      CUDA_OK(cudaMemcpyAsync(ctx_dev, ctx_host.data(), ctx_host.size() * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice, stream));
      CUDA_OK(cudaStreamSynchronize(stream));

      // The injection hook reads this path inside sample_moss; export it for the child process env too.
      const fs::path init_npy = gt_dir / "hf_initial_latent_f32.npy";
      _putenv_s("TELA_MOSS_LOOP_LATENT_NPY", init_npy.string().c_str());

      constexpr std::size_t k_sample_scratch = 8ull << 30;  // same generous budget as the e2e probe
      void* d_scratch = nullptr;
      CUDA_OK(cudaMalloc(&d_scratch, k_sample_scratch));
      nn::Ctx ctx = nn::Ctx::over(d_scratch, k_sample_scratch, stream);

      moss::SampleRequest req{};
      req.height = 128;   // 8x8 latent grid (128/16=8) -- matches the HF run's spatial extent
      req.width = 128;
      req.steps = 50;
      req.guidance_scale = 1.0f;  // single conditional branch == reference no-CFG path (:391)
      req.uncond_skip_layers.clear();

      // Build the SAME schedule sample_moss will build internally, so the oracle-replay block below
      // can reproduce the exact euler delta applied at step 0 without re-running the loop.
      moss::FlowMatchSchedule sched;
      sched.set_timesteps(req.steps, req.schedule);

      // Per-step trace: capture BOTH the pre-update velocity and the pre-update latent state, so the
      // post-loop analysis can align each native step against the HF per-step stack and localize the
      // FIRST divergent euler update.
      std::vector<double> trace_vrms;
      std::vector<std::vector<float>> trace_z_pre;
      std::vector<std::vector<float>> trace_vel;  // full per-step velocity stack (element-wise diff feed)
      const moss::StepTrace trace = [&](int step_index, double timestep, const float* z_dev_ptr,
                                        const float* v_pos, const float* /*v_neg*/, std::size_t n) {
        std::vector<float> vb(n), zb(n);
        CUDA_OK(cudaMemcpyAsync(vb.data(), v_pos, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaMemcpyAsync(zb.data(), z_dev_ptr, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        double sq = 0;
        for (float v : vb) sq += double(v) * v;
        trace_vrms.push_back(std::sqrt(sq / double(n)));
        trace_z_pre.push_back(std::move(zb));
        trace_vel.push_back(std::move(vb));
        if (step_index < 2 || step_index >= 48)
          std::printf("[loop-gt native] step %d t=%.1f v_pos_rms=%.6f\n", step_index, timestep, trace_vrms.back());
      };

      const moss::SampleResult res = moss::sample_moss(ctx, dit, req, {.ctx_dev = static_cast<__nv_bfloat16*>(ctx_dev), .text_len = text_len},
                                                       {.ctx_dev = static_cast<__nv_bfloat16*>(ctx_dev), .text_len = text_len},
                                                       stream, trace);

      // ---- Kernel-vs-loop split test: replay EXACTLY ONE native forward on the injected initial
      // latent (bit-identical input domain to the HF run) and compare its step-0 velocity element-wise
      // against the real HF prediction dumped by sampler_gt.py. A large gap here indicts the DiT
      // kernel chain under production-domain propagation; a tiny gap indicts loop assembly instead.
      {
        std::vector<std::int64_t> vs_shape;
        std::vector<float> hf_v0;
        if (read_npy_f32(gt_dir / "hf_step0_velocity_f32.npy", vs_shape, hf_v0)) {
          check::require(vs_shape.size() == 3 && vs_shape[0] == 128 && vs_shape[1] == 8 && vs_shape[2] == 8,
                         "HF step0 velocity geometry unexpected");
          constexpr std::size_t k_split_bytes = 8ull << 30;  // same generous budget as the loop itself
          void* d_split = nullptr;
          CUDA_OK(cudaMalloc(&d_split, k_split_bytes));
          nn::Ctx c_split = nn::Ctx::over(d_split, k_split_bytes, stream);
          const int Hx = 8, Wx = 8;
          const int nt = Hx * Wx;
          const int seq_x = nt + text_len;
          const std::vector<float> bands = moss::rope_bands_f32(arch->num_bands(), arch->rope_base);
          std::vector<__nv_bfloat16> table_x;
          moss::build_rope_table_bf16(Hx, Wx, text_len, bands, table_x);
          void* d_rope = nullptr;
          void* d_h = nullptr;
          void* d_txt = nullptr;
          void* d_mod = nullptr;
          void* d_head = nullptr;
          void* d_v = nullptr;
          CUDA_OK(cudaMalloc(&d_rope, table_x.size() * sizeof(__nv_bfloat16)));
          CUDA_OK(cudaMemcpyAsync(d_rope, table_x.data(), table_x.size() * sizeof(__nv_bfloat16),
                                  cudaMemcpyHostToDevice, stream));
          CUDA_OK(cudaMalloc(&d_h, std::size_t(seq_x) * arch->dim * sizeof(float)));
          CUDA_OK(cudaMalloc(&d_txt, std::size_t(text_len) * arch->dim * sizeof(__nv_bfloat16)));
          CUDA_OK(cudaMalloc(&d_mod, std::size_t(6) * arch->dim * sizeof(__nv_bfloat16)));
          CUDA_OK(cudaMalloc(&d_head, std::size_t(2) * arch->dim * sizeof(__nv_bfloat16)));
          CUDA_OK(cudaMalloc(&d_v, std::size_t(128) * nt * sizeof(float)));
          moss::BranchState brx{.h_dev = static_cast<float*>(d_h),
                                .rope_dev = static_cast<__nv_bfloat16*>(d_rope),
                                .ctx_in_dev = static_cast<__nv_bfloat16*>(ctx_dev),
                                .txt_dev = static_cast<__nv_bfloat16*>(d_txt),
                                .video_tokens = nt,
                                .text_len = text_len};
          // The initial latent must live on DEVICE here: embed_video's chw_to_tokens leg reads a
          // device pointer (production feeds z_dev.ptr, pipeline.cpp:201). Passing the host-side
          // npy buffer directly caused an illegal memory access inside the split forward.
          void* d_z0 = nullptr;
          const std::size_t z0_bytes = hf_z_init.size() * sizeof(float);
          CUDA_OK(cudaMalloc(&d_z0, z0_bytes));
          CUDA_OK(cudaMemcpyAsync(d_z0, hf_z_init.data(), z0_bytes, cudaMemcpyHostToDevice, stream));
          CUDA_OK(cudaStreamSynchronize(stream));
          // Two-pass determinism probe: run the IDENTICAL single-step forward twice on the same
          // arena/inputs. pass1-vs-HF is the classic split number; pass1-vs-pass2 separates
          // deterministic kernel error from runtime nondeterminism/state pollution (the selfplay
          // hook reported 0.96 while split stayed at 1.5e-2 -- this experiment adjudicates which
          // side is the outlier).
          auto run_once = [&](std::vector<float>& out_v) {
            dit.compute_modulations(c_split, 1000.0, static_cast<__nv_bfloat16*>(d_mod),
                                    static_cast<__nv_bfloat16*>(d_head), stream);
            dit.embed_video(c_split, static_cast<const float*>(d_z0), Hx, Wx, static_cast<float*>(d_h), stream);
            dit.embed_text_branch(c_split, brx, stream);
            for (int idx = 0; idx < arch->layers; ++idx)
              dit.run_main_block_one(c_split, idx, brx, static_cast<const __nv_bfloat16*>(d_mod), stream);
            dit.run_head(c_split, brx, static_cast<const __nv_bfloat16*>(d_head), Hx, Wx,
                         static_cast<float*>(d_v), stream);
            CUDA_OK(cudaStreamSynchronize(stream));
            out_v.resize(std::size_t(128) * nt);
            CUDA_OK(cudaMemcpyAsync(out_v.data(), d_v, out_v.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                    stream));
            CUDA_OK(cudaStreamSynchronize(stream));
          };
          std::vector<float> nat_v1, nat_v2;
          run_once(nat_v1);
          run_once(nat_v2);
          auto rel_vs = [](const std::vector<float>& a, const std::vector<float>& b, double& mx_out) {
            double se = 0, sr = 0, mx = 0;
            for (std::size_t i = 0; i < a.size(); ++i) {
              const double dd = double(a[i]) - double(b[i]);
              se += dd * dd;
              sr += double(b[i]) * double(b[i]);
              if (std::fabs(dd) > mx) mx = std::fabs(dd);
            }
            mx_out = mx;
            return std::sqrt(se) / std::sqrt(std::max(sr, 1e-30));
          };
          double mx_a = 0, mx_b = 0;
          const double rl_hf = rel_vs(nat_v1, hf_v0, mx_a);
          const double rl_rep = rel_vs(nat_v1, nat_v2, mx_b);
          std::printf("[loop-gt split] step0 native-vs-HF velocity rel_l2=%.6e max_abs=%.6e\n", rl_hf, mx_a);
          std::printf("[loop-gt split] step0 repeat-vs-first rel_l2=%.6e max_abs=%.6e (%s)\n", rl_rep, mx_b,
                      rl_rep <= 1e-6 ? "DETERMINISTIC" : "NONDETERMINISTIC");
          std::fflush(stdout);
          CUDA_OK(cudaFree(d_split));
          CUDA_OK(cudaFree(d_z0));
          CUDA_OK(cudaFree(d_rope));
          CUDA_OK(cudaFree(d_h));
          CUDA_OK(cudaFree(d_txt));
          CUDA_OK(cudaFree(d_mod));
          CUDA_OK(cudaFree(d_head));
          CUDA_OK(cudaFree(d_v));
        } else {
          std::printf("[loop-gt split] hf_step0_velocity fixture absent -- skipped\n");
        }
      }

      // ---- Step-1 oracle split: replay ONE native forward on HF's OWN post-step-0 latent at t=996
      // and compare against the HF oracle prediction for that exact state. This separates the two
      // remaining hypotheses for the step-1 velocity blow-up (input off by only 6.4e-5 yet output off
      // by 0.355): (a) the native euler update injected a structured error -> feeding HF's clean
      // post-state through native still mismatches => DiT reacts anomalously to this input domain;
      // (b) native assembly of the update is fine but something else in the loop differs.
      if (!trace_z_pre.empty()) {
        std::vector<std::int64_t> o_shape;
        std::vector<float> hf_o1;
        const bool have_oracle = read_npy_f32(gt_dir / "hf_step1_oracle_velocity_f32.npy", o_shape, hf_o1);
        check::require(have_oracle && o_shape.size() == 3 && o_shape[0] == 128 && o_shape[1] == 8 && o_shape[2] == 8,
                       "HF step1 oracle velocity fixture unreadable/bad geometry");
        constexpr std::size_t k_split_bytes = 8ull << 30;
        void* d_split = nullptr;
        CUDA_OK(cudaMalloc(&d_split, k_split_bytes));
        nn::Ctx c_split = nn::Ctx::over(d_split, k_split_bytes, stream);
        const int Hx = 8, Wx = 8;
        const int nt = Hx * Wx;
        const int seq_x = nt + text_len;
        const std::vector<float> bands = moss::rope_bands_f32(arch->num_bands(), arch->rope_base);
        std::vector<__nv_bfloat16> table_x;
        moss::build_rope_table_bf16(Hx, Wx, text_len, bands, table_x);
        void* d_rope = nullptr;
        void* d_h = nullptr;
        void* d_txt = nullptr;
        void* d_mod = nullptr;
        void* d_head = nullptr;
        void* d_v = nullptr;
        CUDA_OK(cudaMalloc(&d_rope, table_x.size() * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMemcpyAsync(d_rope, table_x.data(), table_x.size() * sizeof(__nv_bfloat16),
                                cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMalloc(&d_h, std::size_t(seq_x) * arch->dim * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_txt, std::size_t(text_len) * arch->dim * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_mod, std::size_t(6) * arch->dim * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_head, std::size_t(2) * arch->dim * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_v, std::size_t(128) * nt * sizeof(float)));
        moss::BranchState brx{.h_dev = static_cast<float*>(d_h),
                              .rope_dev = static_cast<__nv_bfloat16*>(d_rope),
                              .ctx_in_dev = static_cast<__nv_bfloat16*>(ctx_dev),
                              .txt_dev = static_cast<__nv_bfloat16*>(d_txt),
                              .video_tokens = nt,
                              .text_len = text_len};
        // Input domain: HF's OWN post-step-0 latent (fixture stack row 0), so that input and target
        // are bit-matched. The earlier variant fed native's reconstructed post-state instead; since
        // velocity amplifies tiny input deltas by ~5500x in this model family, a 6.4e-5 input gap
        // alone would fabricate a ~1.5e-2 output residual -- indistinguishable from true kernel
        // noise. Bit-matching removes that confound entirely.
        std::vector<std::int64_t> ps_shape;
        std::vector<float> hf_ps;
        check::require(read_npy_f32(gt_dir / "hf_per_step_post_latent_f32.npy", ps_shape, hf_ps) &&
                           ps_shape.size() == 4 && ps_shape[0] >= 1 &&
                           hf_ps.size() / static_cast<std::size_t>(ps_shape[0]) == hf_z_init.size(),
                       "HF per-step post stack unreadable for oracle input");
        const std::size_t per = hf_ps.size() / static_cast<std::size_t>(ps_shape[0]);
        std::vector<float> z_post0(hf_ps.begin(), hf_ps.begin() + static_cast<long>(per));
        void* d_z1 = nullptr;
        const std::size_t z1_bytes = z_post0.size() * sizeof(float);
        CUDA_OK(cudaMalloc(&d_z1, z1_bytes));
        CUDA_OK(cudaMemcpyAsync(d_z1, z_post0.data(), z1_bytes, cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        dit.compute_modulations(c_split, 996.0, static_cast<__nv_bfloat16*>(d_mod),
                                static_cast<__nv_bfloat16*>(d_head), stream);
        dit.embed_video(c_split, static_cast<const float*>(d_z1), Hx, Wx, static_cast<float*>(d_h), stream);
        dit.embed_text_branch(c_split, brx, stream);
        for (int idx = 0; idx < arch->layers; ++idx)
          dit.run_main_block_one(c_split, idx, brx, static_cast<const __nv_bfloat16*>(d_mod), stream);
        dit.run_head(c_split, brx, static_cast<const __nv_bfloat16*>(d_head), Hx, Wx,
                     static_cast<float*>(d_v), stream);
        CUDA_OK(cudaStreamSynchronize(stream));
        std::vector<float> nat_o(std::size_t(128) * nt);
        CUDA_OK(cudaMemcpyAsync(nat_o.data(), d_v, nat_o.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        double se = 0, sr = 0, mx = 0;
        for (std::size_t i = 0; i < nat_o.size(); ++i) {
          const double dd = double(nat_o[i]) - double(hf_o1[i]);
          se += dd * dd;
          sr += double(hf_o1[i]) * double(hf_o1[i]);
          if (std::fabs(dd) > mx) mx = std::fabs(dd);
        }
        std::printf("[loop-gt split1] oracle-fed native step1 velocity rel_l2=%.6e max_abs=%.6e\n",
                    std::sqrt(se) / std::sqrt(std::max(sr, 1e-30)), mx);
        std::fflush(stdout);
        CUDA_OK(cudaFree(d_split));
        CUDA_OK(cudaFree(d_z1));
        CUDA_OK(cudaFree(d_rope));
        CUDA_OK(cudaFree(d_h));
        CUDA_OK(cudaFree(d_txt));
        CUDA_OK(cudaFree(d_mod));
        CUDA_OK(cudaFree(d_head));
        CUDA_OK(cudaFree(d_v));
      } else {
        std::printf("[loop-gt split1] no trace steps captured -- skipped\n");
      }

      CUDA_OK(cudaFree(d_scratch));
      CUDA_OK(cudaFree(ctx_dev));

      // ---- element-wise comparison vs HF final latent ------------------------------------------
      check::require(res.latents_chw_f32.size() == hf_z_final.size(), "native/HF latent size mismatch");
      double max_abs = 0, sq_err = 0, sq_ref = 0;
      std::size_t worst_i = 0;
      for (std::size_t i = 0; i < res.latents_chw_f32.size(); ++i) {
        const double d = double(res.latents_chw_f32[i]) - double(hf_z_final[i]);
        sq_err += d * d;
        sq_ref += double(hf_z_final[i]) * double(hf_z_final[i]);
        if (std::fabs(d) > max_abs) { max_abs = std::fabs(d); worst_i = i; }
      }
      const double rel_l2 = std::sqrt(sq_err) / std::sqrt(std::max(sq_ref, 1e-30));
      std::printf("[loop-gt result] rel_l2=%.6e max_abs=%.6e worst_idx=%zu/%zu steps=%d trace_pts=%zu\n", rel_l2,
                  max_abs, worst_i, res.latents_chw_f32.size(), res.executed_steps, trace_vrms.size());
      std::fflush(stdout);

      // Trajectory sanity: final native z rms should sit in the same band as the HF trace tail (~1.0).
      double nat_sq = 0;
      for (float v : res.latents_chw_f32) nat_sq += double(v) * v;
      const double nat_rms = std::sqrt(nat_sq / static_cast<double>(res.latents_chw_f32.size()));
      std::printf("[loop-gt result] native_final_rms=%.6f (HF tail ~1.036)\n", nat_rms);

      // ---- per-step divergence localization -----------------------------------------------
      // Native step k's PRE-update latent must equal HF's POST-step-(k-1) latent; at k==0 it equals
      // the injected initial latent. Compare every step to find the first euler update that departs.
      {
        std::vector<std::int64_t> ps_shape;
        std::vector<float> hf_ps;
        const bool have_stack = read_npy_f32(gt_dir / "hf_per_step_post_latent_f32.npy", ps_shape, hf_ps);
        if (have_stack && ps_shape.size() == 4 && ps_shape[0] == static_cast<std::int64_t>(trace_z_pre.size())) {
          const std::size_t per = hf_ps.size() / ps_shape[0];
          int first_bad = -1;
          for (std::size_t k = 0; k < trace_z_pre.size(); ++k) {
            const std::vector<float>& nat = trace_z_pre[k];
            // reference for step k: HF post of step k-1, or the initial latent when k==0
            std::vector<float> ref(per);
            if (k == 0) {
              std::copy(hf_z_init.begin(), hf_z_init.end(), ref.begin());
            } else {
              std::copy_n(hf_ps.begin() + static_cast<long>(k - 1) * per, per, ref.begin());
            }
            double se = 0, sr = 0;
            for (std::size_t i = 0; i < per && i < nat.size(); ++i) {
              const double d = double(nat[i]) - double(ref[i]);
              se += d * d;
              sr += double(ref[i]) * double(ref[i]);
            }
            const double rl = std::sqrt(se) / std::sqrt(std::max(sr, 1e-30));
            std::printf("[loop-gt trace] step %zu pre-vs-ref rel_l2=%.6e%s\n", k, rl, rl > 5e-2 ? "  <== DIVERGE" : "");
            if (rl > 5e-2 && first_bad < 0) first_bad = static_cast<int>(k);
          }
          if (first_bad >= 0)
            std::printf("[loop-gt] FIRST divergent step index = %d (pre-update state already off)\n", first_bad);
          else
            std::printf("[loop-gt] all %zu steps aligned with HF trajectory\n", trace_z_pre.size());
        } else {
          std::printf("[loop-gt trace] per-step stack absent/unreadable -- skipping localization\n");
        }
      }

      // ---- velocity-stack differential: native pre-update velocity vs HF prediction, element-wise,
      // step by step. If velocities track (~1e-2 kernel noise floor, cf. the split test) while latent
      // states diverge, the injection lives in the euler/schedule assembly; if a velocity departs at
      // some step, that step's forward domain is the culprit.
      {
        std::vector<std::int64_t> vs_shape;
        std::vector<float> hf_vel_stack;
        if (read_npy_f32(gt_dir / "hf_per_step_velocity_f32.npy", vs_shape, hf_vel_stack) &&
            vs_shape.size() == 4 && ps_ok(vs_shape[0], trace_vel.size())) {
          const std::size_t per = hf_vel_stack.size() / static_cast<std::size_t>(vs_shape[0]);
          int first_v_bad = -1;
          for (std::size_t k = 0; k < trace_vel.size(); ++k) {
            const std::vector<float>& nat = trace_vel[k];
            const float* ref = hf_vel_stack.data() + k * per;
            double se = 0, sr = 0, mx = 0;
            for (std::size_t i = 0; i < per && i < nat.size(); ++i) {
              const double d = double(nat[i]) - double(ref[i]);
              se += d * d;
              sr += double(ref[i]) * double(ref[i]);
              if (std::fabs(d) > mx) mx = std::fabs(d);
            }
            const double rl = std::sqrt(se) / std::sqrt(std::max(sr, 1e-30));
            std::printf("[loop-gt vel] step %zu nat-vs-HF rel_l2=%.6e max_abs=%.6e%s\n", k, rl, mx,
                        rl > 5e-2 ? "  <== DIVERGE" : "");
            if (rl > 5e-2 && first_v_bad < 0) first_v_bad = static_cast<int>(k);
          }
          if (first_v_bad >= 0)
            std::printf("[loop-gt] FIRST divergent VELOCITY step index = %d\n", first_v_bad);
          else
            std::printf("[loop-gt] all %zu velocity steps within tolerance -> loop assembly indicted\n",
                        trace_vel.size());
        } else {
          std::printf("[loop-gt vel] per-step velocity stack absent/unreadable -- skipping\n");
        }
      }

      check::require(rel_l2 <= 5e-2, "sampling loop diverges from external truth beyond tolerance");
      std::printf("moss_sampler_loop_diff_probe ok\n");
      return 0;
    } catch (...) {
      cudaStreamDestroy(stream);
      throw;
    }
  });
}