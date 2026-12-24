// QiFlowSchedule golden differential gate -- pure CPU leg.
//
// External truth: golden_sigmas.npy / golden_timesteps.npy are produced by
// running the RELEASED scheduler config (scheduler_config.json)
// through torch 2.8.0 + diffusers at image_seq_len=4096 (a 64x64 latent grid),
// num_inference_steps=40 -- the exact production defaults for 1024x1024 T2I. The native mirror must
// reproduce mu to 1e-12 and every sigma/timestep to fp32-grid agreement.
// Acceptance: bitwise-equal counts reported; hard gate max|diff| <= 1e-6 per element plus structural
// invariants (len 41/40, terminal zero, strict decrease, timesteps == sigmas[:-1]*1000).
#include "check.h"

#include "models/qwenimage/qi_sampler.h"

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

namespace fs = std::filesystem;
namespace qi = tela::models::qwenimage;

// Minimal npy reader (v1.0/v2.0 header, '<f4' payload only) -- pattern shared with
// moss_vae_decode_diff_probe.cpp's fixture reader.
std::vector<float> read_npy_f32(const fs::path& p) {
  std::ifstream f(p, std::ios::binary);
  check::require(static_cast<bool>(f), "missing npy: " + p.string());
  char magic[6];
  f.read(magic, 6);
  check::require(std::memcmp(magic, "\x93NUMPY", 6) == 0, p.string() + ": not an npy file");
  char version[2];
  f.read(version, 2);
  check::require(static_cast<bool>(f), p.string() + ": truncated header");
  std::uint32_t header_len = 0;
  if (version[0] == 1) {
    char b[2];
    f.read(b, 2);
    header_len = static_cast<unsigned char>(b[0]) | (static_cast<unsigned char>(b[1]) << 8);
  } else {
    char b[4];
    f.read(b, 4);
    header_len = static_cast<unsigned char>(b[0]) | (static_cast<unsigned char>(b[1]) << 8) |
                 (static_cast<unsigned char>(b[2]) << 16) | (static_cast<unsigned char>(b[3]) << 24);
  }
  std::string header(header_len, '\0');
  f.read(header.data(), std::streamsize(header_len));
  check::require(header.find("'descr': '<f4'") != std::string::npos ||
                     header.find("'descr':'<f4'") != std::string::npos,
                 p.string() + ": golden artifact must be little-endian float32");
  const std::size_t n = header_len;  // payload length not needed; file size pins it
  (void)n;
  std::vector<float> out;
  f.seekg(0, std::ios::end);
  const auto total = f.tellg();
  f.seekg(0, std::ios::beg);
  // Skip the header: recompute its absolute end by replaying the parse.
  f.clear();
  f.seekg(0, std::ios::beg);
  char skip_magic[6];
  f.read(skip_magic, 6);
  char skip_version[2];
  f.read(skip_version, 2);
  const std::streampos data_start = version[0] == 1 ? std::streampos(8 + 2 + header_len)
                                                     : std::streampos(8 + 4 + header_len);
  f.seekg(data_start, std::ios::beg);
  const auto remaining = total - std::streamoff(data_start);
  out.resize(static_cast<std::size_t>(remaining) / sizeof(float));
  f.read(reinterpret_cast<char*>(out.data()), std::streamsize(out.size() * sizeof(float)));
  check::require(static_cast<bool>(f) || f.eof(), p.string() + ": truncated payload");
  return out;
}

int ulp_distance(float a, float b) {
  std::int32_t ia, ib;
  std::memcpy(&ia, &a, 4);
  std::memcpy(&ib, &b, 4);
  return std::abs(ia - ib);
}

}  // namespace

int main() {
  return check::run("qwenimage_sampler_probe", [] {
    constexpr int k_seq = 4096;   // 64 x 64 latent tokens of the 1024^2 production geometry
    constexpr int k_steps = 40;   // pipeline default num_inference_steps

    qi::QiSchedulerConstants constants{};
    // Released scheduler_config.json values must equal the mirror defaults -- assert the pin.
    check::require(constants.base_image_seq_len == 256 && constants.max_image_seq_len == 8192 &&
                       constants.base_shift == 0.5 && constants.max_shift == 0.9 &&
                       constants.shift_terminal == 0.02,
                   "scheduler constants drifted from the released config pin");

    const double mu = qi::qi_calculate_shift(k_seq, constants);
    std::printf("[sampler] mu=%.16f (golden expectation 0.6935483870967742)\n", mu);
    check::require(std::fabs(mu - 0.6935483870967742) < 1e-12, "mu disagrees with the external golden value");

    const qi::QiFlowSchedule sched = qi::QiFlowSchedule::build(k_seq, k_steps, constants);

    // ---- structural invariants ---------------------------------------------------------------
    check::require(sched.steps() == k_steps, "step count mismatch");
    check::require(sched.sigmas().size() == std::size_t(k_steps) + 1, "sigmas must carry the appended terminal zero");
    check::require(sched.timesteps().size() == std::size_t(k_steps), "timesteps length must stay at n");
    check::require(sched.sigma(k_steps) == 0.0f, "terminal sigma must be exactly 0.0f");
    for (int i = 0; i < k_steps; ++i) {
      check::require(sched.sigma(i) > sched.sigma(i + 1), "sigma grid must strictly decrease");
      const float expect_ts = sched.sigma(i) * 1000.0f;
      check::require(sched.timesteps()[std::size_t(i)] == expect_ts, "timesteps[i] must equal sigmas[i]*1000 fp32");
    }
    // shift_terminal stretch lands the last pre-terminal sigma on exactly 0.02.
    std::printf("[sampler] sigma[n-1]=%.9f (stretch target 0.02)\n", sched.sigma(k_steps - 1));
    check::require(std::fabs(sched.sigma(k_steps - 1) - 0.02f) < 1e-6f, "terminal stretch missed 0.02");

    // ---- golden differential --------------------------------------------------------------------
    const fs::path golden_sigmas_p = check::repo(".scratch/T3C/tools/golden_sigmas.npy");
    const fs::path golden_ts_p = check::repo(".scratch/T3C/tools/golden_timesteps.npy");
    if (!fs::exists(golden_sigmas_p) || !fs::exists(golden_ts_p))
      throw check::Skip{"golden npy artifacts absent: " + golden_sigmas_p.string()};

    const std::vector<float> gs = read_npy_f32(golden_sigmas_p);
    const std::vector<float> gt = read_npy_f32(golden_ts_p);
    check::require(gs.size() == sched.sigmas().size(), "golden sigma length mismatch vs native");
    check::require(gt.size() == sched.timesteps().size(), "golden timestep length mismatch vs native");

    // Acceptance shape: ULP-level mirror divergence is tolerated (host float lib functions vs the
    // pygt runtime's elementwise kernels); the GATE is grid fidelity -- every element inside the
    // sigma-scale bound below (timesteps inherit the x1000 scale by construction).
    auto compare = [](const char* what, const std::vector<float>& golden, const std::vector<float>& native,
                      float tol) {
      std::size_t bitwise = 0;
      float max_abs = 0.f;
      int max_ulp = 0;
      for (std::size_t i = 0; i < golden.size(); ++i) {
        if (std::memcmp(&golden[i], &native[i], 4) == 0) ++bitwise;
        max_abs = std::max(max_abs, std::fabs(golden[i] - native[i]));
        max_ulp = std::max(max_ulp, ulp_distance(golden[i], native[i]));
      }
      std::printf("[sampler] %s: %zu/%zu bitwise-equal, max|diff|=%.3e, max ulp=%d, tol=%.1e\n", what, bitwise,
                  golden.size(), max_abs, max_ulp, tol);
      check::require(max_abs <= tol, std::string(what) + ": fp32-grid divergence beyond tolerance");
    };
    compare("sigmas", gs, sched.sigmas(), 1e-6f);
    compare("timesteps", gt, sched.timesteps(), 1e-3f);  // == sigma tol x num_train_timesteps

    std::printf("[sampler] head sigmas: %.6f %.6f ... tail: %.6f %.6f %.6f\n", sched.sigma(0), sched.sigma(1),
                sched.sigma(k_steps - 2), sched.sigma(k_steps - 1), sched.sigma(k_steps));
    return 0;
  });
}