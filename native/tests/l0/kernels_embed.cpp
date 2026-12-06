#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "test_gpu_utils.h"
#include "embed_test.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/h3/kernels/dit_embed.h"

namespace {

using check::rel_l2;
using check::require;
using embed_test::download_f64;
using embed_test::max_abs;
using embed_test::scalar;
using embed_test::upload;
using embed_test::values;
using h3::TensorView;
using test_gpu::DeviceBuf;
namespace embed = h3::embed;

constexpr std::uint64_t locked_hash = 0x450fe47d9cdd9a22ull;

struct Run {
  std::vector<unsigned char> raw;  // every output, for the hash
  int failures = 0;
};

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
    const auto latent = upload<float>(in);
    const DeviceBuf<float> rows(std::size_t(t) * (h / 2) * (w / 2) * 96);
    embed::patchify(latent.ptr, t, h, w, rows.ptr, nullptr);
    judge(run, name.c_str(), download_f64(rows, run.raw), cases.at(name + ".ref"), cases.at(name + ".oracle"), true);
  }
}

void test_pack_audio(Run& run, const h3::Safetensors& cases) {
  for (int i = 0; i < 3; ++i) {
    const std::string name = "pack" + std::to_string(i);
    const TensorView& in = cases.at(name + ".in");
    const int a = int(in.shape[2]);
    const auto latent = upload<float>(in);
    const DeviceBuf<float> rows(std::size_t(2) * a * 32);
    embed::pack_audio(latent.ptr, a, scalar(cases.at(name + ".scale")), rows.ptr, nullptr);
    judge(run, name.c_str(), download_f64(rows, run.raw), cases.at(name + ".ref"), cases.at(name + ".oracle"), true);
  }
}

void test_project(Run& run, const h3::Safetensors& cases) {
  for (int i = 0; i < 2; ++i) {
    const std::string name = "project" + std::to_string(i);
    const TensorView& rows_view = cases.at(name + ".rows");
    const int n = int(rows_view.shape[0]), k = int(rows_view.shape[1]);
    const auto rows = upload<float>(rows_view), bias = upload<float>(cases.at(name + ".b"));
    const auto w = upload<__nv_bfloat16>(cases.at(name + ".w"));
    const DeviceBuf<__nv_bfloat16> y(std::size_t(n) * 5376);
    embed::project(rows.ptr, n, k, w.ptr, bias.ptr, y.ptr, nullptr);
    judge(run, name.c_str(), download_f64(y, run.raw), cases.at(name + ".ref"), cases.at(name + ".oracle"), false);
  }
}

void test_curve(Run& run, const h3::Safetensors& cases) {
  const TensorView& t_view = cases.at("curve.t");
  const int n = int(t_view.shape[0]);
  const auto table = upload<float>(cases.at("curve.table")), t = upload<float>(t_view);
  const DeviceBuf<float> out(std::size_t(n) * 8);
  embed::sample_curve(table.ptr, t.ptr, n, out.ptr, nullptr);
  judge(run, "curve", download_f64(out, run.raw), cases.at("curve.ref"), cases.at("curve.oracle"), false);
}

void test_rope(Run& run, const h3::Safetensors& cases) {
  const TensorView& positions_view = cases.at("rope.positions");
  const int rows = int(positions_view.shape[0]);
  const auto positions = upload<double>(positions_view);
  const auto inv_freq = upload<float>(cases.at("rope.inv_freq"));
  const DeviceBuf<__nv_bfloat16> out(std::size_t(rows) * 48 * 4);
  embed::build_rope(positions.ptr, rows, inv_freq.ptr, out.ptr, nullptr);
  judge(run, "rope", download_f64(out, run.raw), cases.at("rope.ref"), cases.at("rope.oracle"), false);
}

void test_head(Run& run, const h3::Safetensors& cases) {
  const TensorView& x_view = cases.at("head.x");
  const int n = int(x_view.shape[0]);
  const auto x = upload<__nv_bfloat16>(x_view), norm_weight = upload<__nv_bfloat16>(cases.at("head.norm_weight")),
             w = upload<__nv_bfloat16>(cases.at("head.w"));
  const auto shift = upload<float>(cases.at("head.shift")), scale = upload<float>(cases.at("head.scale")),
             bias = upload<float>(cases.at("head.b"));
  const DeviceBuf<float> y(std::size_t(n) * 96);
  embed::run_head(x.ptr, n, norm_weight.ptr, scalar(cases.at("head.eps")), shift.ptr, scale.ptr, w.ptr, bias.ptr, 96, y.ptr, nullptr);
  judge(run, "head", download_f64(y, run.raw), cases.at("head.ref"), cases.at("head.oracle"), false);
}

void test_denoise(Run& run, const h3::Safetensors& cases) {
  const TensorView& x_view = cases.at("denoise.x");
  const int t = int(x_view.shape[1]), h = int(x_view.shape[2]), w = int(x_view.shape[3]);
  const auto rows = upload<float>(cases.at("denoise.rows")), x = upload<float>(x_view);
  const DeviceBuf<float> out(x.count);
  embed::denoise(rows.ptr, t, h, w, x.ptr, scalar(cases.at("denoise.sigma")), out.ptr, nullptr);
  judge(run, "denoise", download_f64(out, run.raw), cases.at("denoise.ref"), cases.at("denoise.oracle"), true);
}

void test_round_trip(const h3::Safetensors& cases) {
  const TensorView& in = cases.at("patchify1.in");
  const int t = int(in.shape[1]), h = int(in.shape[2]), w = int(in.shape[3]);
  const auto latent = upload<float>(in);
  DeviceBuf<float> rows(std::size_t(t) * (h / 2) * (w / 2) * 96), zero(latent.count), out(latent.count);
  zero.zero();
  embed::patchify(latent.ptr, t, h, w, rows.ptr, nullptr);
  embed::denoise(rows.ptr, t, h, w, zero.ptr, 1.f, out.ptr, nullptr);
  std::vector<unsigned char> unused;
  const auto got = download_f64(out, unused);
  const auto want = values(in);
  for (std::size_t i = 0; i < want.size(); ++i)
    require(got[i] == double(__bfloat162float(__float2bfloat16(float(want[i])))), "round trip differs from bf16(L) at element " + std::to_string(i));
}

std::uint64_t fnv1a(const std::vector<unsigned char>& bytes) {
  std::uint64_t hash = 1469598103934665603ull;
  for (const unsigned char b : bytes) hash = (hash ^ b) * 1099511628211ull;
  return hash;
}

void test_inpaint_embed() {
  constexpr int k_n = 37;
  constexpr int k_dim = 5376;
  constexpr int k_out = 96;
  std::vector<__nv_bfloat16> hx(std::size_t(k_n) * k_dim), hnw(k_dim), hw(std::size_t(k_out) * k_dim);
  std::vector<float> hbias(k_out), htbl(2 * 2 * k_dim);
  for (std::size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16(std::sin(float(i) * 0.013f));
  for (int c = 0; c < k_dim; ++c) {
    hnw[c] = __float2bfloat16(1.f + 0.1f * std::cos(float(c) * 0.01f));
    htbl[c] = 0.05f * std::sin(float(c) * 0.02f);
    htbl[k_dim + c] = 0.15f * std::cos(float(c) * 0.03f);
    htbl[2 * k_dim + c] = -0.08f * std::cos(float(c) * 0.015f);
    htbl[3 * k_dim + c] = -0.12f * std::sin(float(c) * 0.025f);
  }
  for (std::size_t i = 0; i < hw.size(); ++i) hw[i] = __float2bfloat16(0.02f * std::sin(float(i) * 0.007f));
  for (int c = 0; c < k_out; ++c) hbias[c] = 0.01f * float(c - 48);
  std::vector<std::int32_t> hrt(k_n);
  for (int r = 0; r < k_n; ++r) hrt[r] = (r % 3 == 0) ? 1 : 0;

  DeviceBuf<__nv_bfloat16> dx(hx.size()), dnw(hnw.size()), dw(hw.size());
  DeviceBuf<float> dbias(hbias.size()), dtbl(htbl.size()), y0(std::size_t(k_n) * k_out), y1(std::size_t(k_n) * k_out),
      yr(std::size_t(k_n) * k_out);
  DeviceBuf<std::int32_t> drt(hrt.size());
  CUDA_CHECK(cudaMemcpy(dx.ptr, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dnw.ptr, hnw.data(), hnw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dw.ptr, hw.data(), hw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dbias.ptr, hbias.data(), hbias.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dtbl.ptr, htbl.data(), htbl.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(drt.ptr, hrt.data(), hrt.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));

  embed::run_head(dx.ptr, k_n, dnw.ptr, 1e-6f, dtbl.ptr, dtbl.ptr + k_dim, dw.ptr, dbias.ptr, k_out, y0.ptr, nullptr);
  embed::run_head(dx.ptr, k_n, dnw.ptr, 1e-6f, dtbl.ptr + 2 * k_dim, dtbl.ptr + 3 * k_dim, dw.ptr, dbias.ptr, k_out, y1.ptr, nullptr);
  embed::run_head(dx.ptr, k_n, dnw.ptr, 1e-6f, dtbl.ptr, dtbl.ptr + k_dim, dw.ptr, dbias.ptr, k_out, yr.ptr, nullptr, drt.ptr);
  std::vector<unsigned char> unused;
  const auto g0 = download_f64(y0, unused), g1 = download_f64(y1, unused), gr = download_f64(yr, unused);
  for (int r = 0; r < k_n; ++r)
    for (int c = 0; c < k_out; ++c)
      require(gr[std::size_t(r) * k_out + c] == (hrt[r] ? g1[std::size_t(r) * k_out + c] : g0[std::size_t(r) * k_out + c]),
              "per-row head_adaln bit-identical to uniform row selection");

  constexpr int dt = 2, dh = 8, dw_sz = 8;
  constexpr std::size_t k_lat = std::size_t(24) * dt * dh * dw_sz;
  std::vector<float> hrows(k_lat), hlat(k_lat), hmask(k_lat);
  for (std::size_t i = 0; i < k_lat; ++i) {
    hrows[i] = std::sin(float(i) * 0.011f);
    hlat[i] = std::cos(float(i) * 0.017f);
    hmask[i] = (i % 3 == 0) ? 0.5f : ((i % 3 == 1) ? 0.f : 1.f);
  }
  DeviceBuf<float> drows(k_lat), dlat(k_lat), dmask(k_lat), dfull(k_lat), dhalf(k_lat), dzero(k_lat), dmasked(k_lat);
  CUDA_CHECK(cudaMemcpy(drows.ptr, hrows.data(), k_lat * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dlat.ptr, hlat.data(), k_lat * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dmask.ptr, hmask.data(), k_lat * sizeof(float), cudaMemcpyHostToDevice));
  constexpr float k_sig = 0.625f;
  embed::denoise(drows.ptr, dt, dh, dw_sz, dlat.ptr, k_sig, dfull.ptr, nullptr);
  embed::denoise(drows.ptr, dt, dh, dw_sz, dlat.ptr, k_sig * 0.5f, dhalf.ptr, nullptr);
  embed::denoise(drows.ptr, dt, dh, dw_sz, dlat.ptr, 0.f, dzero.ptr, nullptr);
  embed::denoise(drows.ptr, dt, dh, dw_sz, dlat.ptr, k_sig, dmasked.ptr, nullptr, dmask.ptr);
  const auto of = download_f64(dfull, unused), oh = download_f64(dhalf, unused), oz = download_f64(dzero, unused),
             om = download_f64(dmasked, unused);
  for (std::size_t i = 0; i < k_lat; ++i) {
    const double want = (i % 3 == 0) ? oh[i] : ((i % 3 == 1) ? oz[i] : of[i]);
    require(std::abs(om[i] - want) <= 1e-5, "feathered velocity scaling matches sigma*m");
  }
  std::printf("inpaint_embed (per-row head_adaln + feathered denoise) ok\n");
}

}  // namespace

int main() {
  return test_gpu::run("kernels_embed", [] {
    test_inpaint_embed();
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
