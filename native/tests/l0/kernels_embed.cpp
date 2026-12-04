// L0: every embed kernel on tools/capture/embed_cases.py's inputs. Each output's error against the FP64 oracle must not
// exceed the reference's own error (torch's ops on the same inputs); the data-movement kernels must equal the reference
// bit for bit; denoise(patchify(L), 0, 1) must be bf16(L); and the outputs' hash must equal the recorded one.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "check.h"
#include "embed_test.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/h3/kernels/dit_embed.h"

namespace {

using check::require;
using embed_test::Device;
using embed_test::max_abs;
using embed_test::rel_l2;
using embed_test::scalar;
using embed_test::values;
using h3::TensorView;
namespace embed = h3::embed;

constexpr std::uint64_t locked_hash = 0x450fe47d9cdd9a22ull;

struct Run {
  std::vector<unsigned char> raw;  // every output, for the hash
  int failures = 0;
};

// Our error must not exceed the reference's error on the same inputs. A kernel that is exact (a permutation, a
// rounding) must also equal the reference's output bit for bit, which a smaller error alone would not show: dropping
// the reference's BF16 rounding lowers the error against the oracle.
void judge(Run& run, const char* name, const std::vector<double>& got, const TensorView& ref_view, const TensorView& oracle_view,
           bool is_exact) {
  const auto ref = values(ref_view), oracle = values(oracle_view);
  require(got.size() == oracle.size() && ref.size() == oracle.size(), std::string(name) + ": output size differs from the oracle's");
  std::size_t different = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) different += got[i] != ref[i];
  const double ours = rel_l2(got, oracle), theirs = rel_l2(ref, oracle);
  const bool is_ok = ours <= theirs && (!is_exact || different == 0);
  std::printf("%-10s rel L2 vs FP64: ours %.3e, reference %.3e; max abs: ours %.3e, reference %.3e; differs from the reference in %zu of %zu%s\n",
              name, ours, theirs, max_abs(got, oracle), max_abs(ref, oracle), different, ref.size(), is_ok ? "" : "  FAIL");
  run.failures += !is_ok;
}

void test_patchify(Run& run, const h3::Safetensors& cases) {
  for (int i = 0; i < 2; ++i) {
    const std::string name = "patchify" + std::to_string(i);
    const TensorView& in = cases.at(name + ".in");
    const int t = int(in.shape[1]), h = int(in.shape[2]), w = int(in.shape[3]);
    const Device<float> latent(in), rows(std::size_t(t) * (h / 2) * (w / 2) * 96);
    embed::patchify(latent.ptr, t, h, w, rows.ptr, nullptr);
    judge(run, name.c_str(), rows.download(run.raw), cases.at(name + ".ref"), cases.at(name + ".oracle"), true);
  }
}

void test_pack_audio(Run& run, const h3::Safetensors& cases) {
  for (int i = 0; i < 3; ++i) {
    const std::string name = "pack" + std::to_string(i);
    const TensorView& in = cases.at(name + ".in");
    const int a = int(in.shape[2]);
    const Device<float> latent(in), rows(std::size_t(2) * a * 32);
    embed::pack_audio(latent.ptr, a, scalar(cases.at(name + ".scale")), rows.ptr, nullptr);
    judge(run, name.c_str(), rows.download(run.raw), cases.at(name + ".ref"), cases.at(name + ".oracle"), true);
  }
}

void test_project(Run& run, const h3::Safetensors& cases) {
  for (int i = 0; i < 2; ++i) {
    const std::string name = "project" + std::to_string(i);
    const TensorView& rows_view = cases.at(name + ".rows");
    const int n = int(rows_view.shape[0]), k = int(rows_view.shape[1]);
    const Device<float> rows(rows_view), bias(cases.at(name + ".b"));
    const Device<__nv_bfloat16> w(cases.at(name + ".w")), y(std::size_t(n) * 5376);
    embed::project(rows.ptr, n, k, w.ptr, bias.ptr, y.ptr, nullptr);
    judge(run, name.c_str(), y.download(run.raw), cases.at(name + ".ref"), cases.at(name + ".oracle"), false);
  }
}

void test_curve(Run& run, const h3::Safetensors& cases) {
  const TensorView& t_view = cases.at("curve.t");
  const int n = int(t_view.shape[0]);
  const Device<float> table(cases.at("curve.table")), t(t_view), out(std::size_t(n) * 8);
  embed::sample_curve(table.ptr, t.ptr, n, out.ptr, nullptr);
  judge(run, "curve", out.download(run.raw), cases.at("curve.ref"), cases.at("curve.oracle"), false);
}

void test_rope(Run& run, const h3::Safetensors& cases) {
  const TensorView& positions_view = cases.at("rope.positions");
  const int rows = int(positions_view.shape[0]);
  const Device<double> positions(positions_view);
  const Device<float> inv_freq(cases.at("rope.inv_freq"));
  const Device<__nv_bfloat16> out(std::size_t(rows) * 48 * 4);
  embed::build_rope(positions.ptr, rows, inv_freq.ptr, out.ptr, nullptr);
  judge(run, "rope", out.download(run.raw), cases.at("rope.ref"), cases.at("rope.oracle"), false);
}

void test_head(Run& run, const h3::Safetensors& cases) {
  const TensorView& x_view = cases.at("head.x");
  const int n = int(x_view.shape[0]);
  const Device<__nv_bfloat16> x(x_view), norm_weight(cases.at("head.norm_weight")), w(cases.at("head.w"));
  const Device<float> shift(cases.at("head.shift")), scale(cases.at("head.scale")), bias(cases.at("head.b")), y(std::size_t(n) * 96);
  embed::run_head(x.ptr, n, norm_weight.ptr, scalar(cases.at("head.eps")), shift.ptr, scale.ptr, w.ptr, bias.ptr, 96, y.ptr, nullptr);
  judge(run, "head", y.download(run.raw), cases.at("head.ref"), cases.at("head.oracle"), false);
}

void test_denoise(Run& run, const h3::Safetensors& cases) {
  const TensorView& x_view = cases.at("denoise.x");
  const int t = int(x_view.shape[1]), h = int(x_view.shape[2]), w = int(x_view.shape[3]);
  const Device<float> rows(cases.at("denoise.rows")), x(x_view), out(x.count);
  embed::denoise(rows.ptr, t, h, w, x.ptr, scalar(cases.at("denoise.sigma")), out.ptr, nullptr);
  judge(run, "denoise", out.download(run.raw), cases.at("denoise.ref"), cases.at("denoise.oracle"), true);
}

// With x = 0 and sigma = 1 the update is 1 * bf16(rows) + 0, so a latent that goes through patchify and denoise
// comes back as its own BF16 rounding: this fails if either kernel moves an element to the wrong place.
void test_round_trip(const h3::Safetensors& cases) {
  const TensorView& in = cases.at("patchify1.in");
  const int t = int(in.shape[1]), h = int(in.shape[2]), w = int(in.shape[3]);
  const Device<float> latent(in), rows(std::size_t(t) * (h / 2) * (w / 2) * 96), zero(latent.count), out(latent.count);
  CUDA_CHECK(cudaMemset(zero.ptr, 0, zero.count * sizeof(float)));
  embed::patchify(latent.ptr, t, h, w, rows.ptr, nullptr);
  embed::denoise(rows.ptr, t, h, w, zero.ptr, 1.f, out.ptr, nullptr);
  std::vector<unsigned char> unused;
  const auto got = out.download(unused);
  const auto want = values(in);
  for (std::size_t i = 0; i < want.size(); ++i)
    require(got[i] == double(__bfloat162float(__float2bfloat16(float(want[i])))), "round trip differs from bf16(L) at element " + std::to_string(i));
}

std::uint64_t fnv1a(const std::vector<unsigned char>& bytes) {
  std::uint64_t hash = 1469598103934665603ull;
  for (const unsigned char b : bytes) hash = (hash ^ b) * 1099511628211ull;
  return hash;
}

}  // namespace

int main() {
  return check::run("kernels_embed", [] {
    const h3::Safetensors cases(check::data("p07/cases.safetensors"));
    Run run;
    test_patchify(run, cases);
    test_pack_audio(run, cases);
    test_project(run, cases);
    test_curve(run, cases);
    test_rope(run, cases);
    test_head(run, cases);
    test_denoise(run, cases);
    require(run.failures == 0, std::to_string(run.failures) + " outputs worse than the reference or not equal to it");
    test_round_trip(cases);
    const std::uint64_t hash = fnv1a(run.raw);
    std::printf("bit-lock hash 0x%016llx\n", static_cast<unsigned long long>(hash));
    require(hash == locked_hash, "outputs changed since the recorded build: hash differs from the locked one");
  });
}
