// Scheduler differential against EXTERNAL ground truth (the real HF MOSSImageScheduler).
//
// Why: moss_dit_gt_diff_probe proved the DiT single-step forward matches the real module within
// 5e-2 everywhere -- so the residual e2e noise sits elsewhere. The sampling loop's next suspect is
// the schedule itself. The pre-existing moss_sampler_probe goldens were LOCAL transcriptions of the
// reference grid (regen_scheduler_golden.py, same-source pattern). This probe replaces them with an
// external source of truth: sched_gt/*.npy fixtures dumped from the REAL
// MOSSImageScheduler(50, shift=5.0, training_shift=1.0).sigmas/timesteps on CPU.
//
// Legs (all pure CPU; skips cleanly when fixtures are absent):
//   A  sigmas grid        vs hf_sigmas.npy    [n_steps+1 entries]
//   B  timesteps grid     vs hf_timesteps.npy [n_steps entries, == sigmas*1000 in fp32]
//   C  euler deltas       vs hf_euler_delta.npy [sigmas[i+1]-sigmas[i], n_steps entries]
// Prints rel_l2 / max_abs_diff per leg; throws only on infrastructure failures or hard mismatches
// (>= 1e-4 relative), mirroring the J2 precedent spirit without gating on bf16-scale noise.
#include "check.h"
#include "models/moss/config.h"
#include "models/moss/scheduler.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace tela;
namespace moss = tela::models::moss;
namespace fs = std::filesystem;

static std::size_t data_size(const std::vector<std::int64_t>& shape) {
  std::size_t n = 1;
  for (const auto s : shape) n *= std::size_t(s);
  return n;
}

// ---- npy reader (same minimal fixture parser as moss_dit_gt_diff_probe; float32 C-order) ----------
bool read_npy_f32(const fs::path& p, std::vector<std::int64_t>& shape_out, std::vector<float>& data_out) {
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
  const std::size_t open = header.find('(');
  check::require(open != std::string::npos, p.string() + ": npy header missing '(' character");
  const std::size_t close = header.find(')', open + 1);
  check::require(close != std::string::npos, p.string() + ": unclosed ')' after '('");
  const std::string inner = header.substr(open + 1, close - open - 1);
  std::stringstream ss(inner);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    std::size_t i = 0, j = tok.size();
    while (i < j && isspace(static_cast<unsigned char>(tok[i]))) ++i;
    while (j > i && isspace(static_cast<unsigned char>(tok[j - 1]))) --j;
    if (j > i) shape_out.push_back(std::stoll(tok.substr(i, j - i)));
  }
  check::require(!shape_out.empty(), p.string() + ": parsed zero dimensions from shape tuple");
  const std::size_t n = data_size(shape_out);
  data_out.resize(n);
  f.read(reinterpret_cast<char*>(data_out.data()), std::streamsize(n * sizeof(float)));
  if (!f) throw std::runtime_error(p.string() + ": truncated npy payload");
  return true;
}

std::vector<float> load_npy_or_throw(const fs::path& dir, const std::string& name) {
  const fs::path p = dir / name;
  std::vector<std::int64_t> shape;
  std::vector<float> data;
  check::require(fs::exists(p), "missing GT fixture " + p.string());
  if (!read_npy_f32(p, shape, data)) throw std::runtime_error("npy parse failed: " + p.string());
  return data;
}

struct GridDiff {
  std::size_t n = 0;
  double rel_l2 = 0.0;
  double max_abs = 0.0;
  int worst_idx = -1;
};

GridDiff diff_grid(const std::vector<float>& got, const std::vector<float>& want) {
  check::require(got.size() == want.size(), "grid size mismatch vs GT");
  GridDiff g;
  g.n = got.size();
  double sq = 0, norm = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = std::fabs(double(got[i]) - double(want[i]));
    const double dd = double(got[i]) - double(want[i]);
    sq += dd * dd;
    norm += double(want[i]) * double(want[i]);
    if (d > g.max_abs) {
      g.max_abs = d;
      g.worst_idx = int(i);
    }
  }
  g.rel_l2 = norm > 0 ? std::sqrt(sq / norm) : std::sqrt(sq);
  return g;
}

void print_leg(const char* tag, const GridDiff& g) {
  std::printf("[sched-gt %s] n=%zu rel_l2=%.4e max_abs=%.4e worst_idx=%d\n", tag, g.n, g.rel_l2, g.max_abs,
              g.worst_idx);
  std::fflush(stdout);
}

constexpr int k_steps = 50;  // released default steps (:339-340)

}  // namespace

int main() {
  return check::run("moss_sched_gt_diff_probe", [] {
    const fs::path gt_dir = check::repo(".scratch/T2C-FIX/sched_gt");
    if (!fs::is_directory(gt_dir)) throw check::Skip{"missing scheduler GT fixtures " + gt_dir.string()};

    const std::vector<float> hf_sigmas = load_npy_or_throw(gt_dir, "hf_sigmas.npy");        // [51]
    const std::vector<float> hf_timesteps = load_npy_or_throw(gt_dir, "hf_timesteps.npy");  // [50]
    const std::vector<float> hf_delta = load_npy_or_throw(gt_dir, "hf_euler_delta.npy");    // [50]
    check::require(hf_sigmas.size() == std::size_t(k_steps) + 1, "hf sigmas length unexpected");
    check::require(hf_timesteps.size() == std::size_t(k_steps), "hf timesteps length unexpected");
    check::require(hf_delta.size() == std::size_t(k_steps), "hf delta length unexpected");

    moss::FlowMatchScheduleConfig cfg{};  // defaults == released scheduler config (num_train=1000, shift=5, training_shift=1)
    moss::FlowMatchSchedule s;
    s.set_timesteps(k_steps, cfg);
    check::require(s.step_count() == hf_timesteps.size(),
                   std::to_string(s.step_count()) + ": native step_count != HF len(timesteps)=" +
                       std::to_string(hf_timesteps.size()));

    // Leg A: sigma grid (native sigmas_ has step_count()+1 entries incl. terminal 0).
    {
      const auto& nat = s.sigmas();
      std::vector<float> nat_v(nat.begin(), nat.end());
      const GridDiff g = diff_grid(nat_v, hf_sigmas);
      print_leg("A/sigmas", g);
      check::require(g.rel_l2 < 1e-4, "sigma grid diverged from HF ground truth");
    }
    // Leg B: timestep grid (== sigmas_pre * 1000 in fp32 per :88).
    {
      const auto& ts = s.timesteps();
      std::vector<float> ts_v(ts.begin(), ts.end());
      const GridDiff g = diff_grid(ts_v, hf_timesteps);
      print_leg("B/timesteps", g);
      check::require(g.rel_l2 < 1e-4, "timestep grid diverged from HF ground truth");
    }
    // Leg C: euler deltas used by the sampling loop (sigmas[i+1]-sigmas[i], i < step_count()).
    {
      std::vector<float> nat_delta(k_steps);
      for (int i = 0; i < k_steps; ++i) nat_delta[static_cast<std::size_t>(i)] = float(s.euler_delta(std::size_t(i)));
      const GridDiff g = diff_grid(nat_delta, hf_delta);
      print_leg("C/euler_delta", g);
      check::require(g.rel_l2 < 1e-4, "euler delta grid diverged from HF ground truth");
    }
    std::printf("moss_sched_gt_diff_probe ok\n");
    return 0;
  });
}