#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "models/h3/edit_ops.h"
#include "models/h3/kernels/edit_ops.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
namespace edit = tela::model::edit;
namespace k = tela::model::edit::kernels;

double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite value");
    worst = std::max(worst, std::abs(double(a[i]) - double(b[i])));
  }
  return worst;
}

void run_edit_kernel_suite() {
  gpu::Stream stream = gpu::Stream::create(cudaStreamNonBlocking);

  {
    constexpr int c = 4, t = 2, h = 8, w = 8;
    const std::size_t thw = std::size_t(t) * h * w;
    const std::size_t elems = std::size_t(c) * thw;
    std::vector<float> x_euler(elems), clean(elems), noise(elems), em(elems), mb(thw), pc(elems), pn(elems);
    std::vector<std::uint8_t> pm(thw, 0u);
    for (std::size_t i = 0; i < elems; ++i) {
      x_euler[i] = std::sin(0.11f * float(i));
      clean[i] = std::cos(0.17f * float(i));
      noise[i] = std::sin(0.29f * float(i));
      em[i] = (i % 3 == 0) ? 1.f : 0.f;
      pc[i] = 0.5f * std::cos(0.07f * float(i));
      pn[i] = -0.3f * std::sin(0.19f * float(i));
    }
    for (std::size_t p = 0; p < thw; ++p) {
      mb[p] = (p % 5 == 0) ? 0.5f : 0.f;
      pm[p] = (p % 7 == 0) ? 1u : 0u;
    }
    const DeviceBuf<float> d_xe(x_euler), d_cl(clean), d_ns(noise), d_em(em), d_mb(mb), d_pc(pc), d_pn(pn);
    const DeviceBuf<std::uint8_t> d_pm(pm);
    DeviceBuf<float> d_out(elems);
    constexpr float sigma_next = 0.35f, mw = 0.6f;
    k::blend_step(d_xe.ptr, d_cl.ptr, d_ns.ptr, d_em.ptr, d_mb.ptr, mw, d_pc.ptr, d_pn.ptr, d_pm.ptr, sigma_next, elems,
                  c, thw, d_out.ptr, stream);
    const std::vector<float> got = d_out.download(stream);
    std::vector<float> ref(elems);
    for (std::size_t i = 0; i < elems; ++i) {
      const std::size_t sp = i % thw;
      const float m = std::clamp(em[i] + mw * mb[sp], 0.f, 1.f);
      const float cr = pm[sp] ? pc[i] : clean[i];
      const float nr = pm[sp] ? pn[i] : noise[i];
      const float src_next = (1.f - sigma_next) * cr + sigma_next * nr;
      ref[i] = m * x_euler[i] + (1.f - m) * src_next;
    }
    require(max_abs_diff(got, ref) < 1e-5, "blend_step GPU matches CPU oracle");
  }

  {
    constexpr int c = 4, t = 2, h = 10, w = 12;
    const std::size_t elems = std::size_t(c) * t * h * w;
    std::vector<float> x0(elems), ref_x0(elems), em(elems);
    for (std::size_t i = 0; i < elems; ++i) {
      x0[i] = std::sin(0.13f * float(i)) + 0.4f * std::cos(0.31f * float(i));
      ref_x0[i] = std::cos(0.09f * float(i)) - 0.2f * std::sin(0.27f * float(i));
      em[i] = (i % 4 == 0) ? 0.f : 1.f;
    }
    std::vector<float> low_ref_cpu, low_cur_cpu;
    edit::box_blur_2d_cpu(ref_x0, low_ref_cpu, c, t, h, w, 2);
    edit::box_blur_2d_cpu(x0, low_cur_cpu, c, t, h, w, 2);
    std::vector<float> x0_cpu(elems);
    for (std::size_t i = 0; i < elems; ++i) x0_cpu[i] = x0[i] + em[i] * (low_ref_cpu[i] - low_cur_cpu[i]);

    const DeviceBuf<float> d_ref(ref_x0), d_em(em);
    DeviceBuf<float> d_x0(x0), d_low_ref(elems), d_tmp(elems), d_low_cur(elems);
    k::box_blur_2d(d_ref.ptr, d_tmp.ptr, d_low_ref.ptr, c, t, h, w, 2, stream);
    k::coarse_lock_apply(d_x0.ptr, d_low_ref.ptr, d_em.ptr, d_tmp.ptr, d_low_cur.ptr, c, t, h, w, 2, true, stream);
    require(max_abs_diff(d_low_ref.download(stream), low_ref_cpu) < 1e-5, "box_blur_2d GPU matches CPU");
    require(max_abs_diff(d_x0.download(stream), x0_cpu) < 1e-5, "coarse_lock_apply GPU matches CPU");
  }

  {
    constexpr std::size_t v_n = 2048, a_n = 256, tot = v_n + a_n;
    std::vector<float> z_clean(tot), x0_t(v_n), x0_s(v_n), mask_w(v_n), d_host(v_n, 0.1f);
    for (std::size_t i = 0; i < tot; ++i) z_clean[i] = std::sin(0.07f * float(i));
    for (std::size_t i = 0; i < v_n; ++i) {
      x0_t[i] = std::cos(0.11f * float(i));
      x0_s[i] = std::sin(0.19f * float(i));
      mask_w[i] = (i % 3 == 0) ? 0.f : 1.f;
    }
    const DeviceBuf<float> d_zc(z_clean), d_xt(x0_t), d_xs(x0_s), d_mw(mask_w);
    DeviceBuf<float> d_eps(v_n), d_d(d_host), d_zs(tot), d_xtgt(tot), d_comp(v_n);
    k::philox_normal(d_eps.ptr, v_n, 42ull, 1ull, stream);
    const std::vector<float> eps_h = d_eps.download(stream);
    double sum = 0.0, sum2 = 0.0;
    for (float v : eps_h) {
      require(std::isfinite(v), "philox_normal finite");
      sum += double(v);
      sum2 += double(v) * double(v);
    }
    const double mean = sum / double(v_n);
    const double sd = std::sqrt(sum2 / double(v_n) - mean * mean);
    require(std::abs(mean) < 0.1 && std::abs(sd - 1.0) < 0.1, "philox_normal has near-N(0,1) statistics");

    k::flowedit_prepare_zs(d_zc.ptr, d_eps.ptr, d_d.ptr, 0.6f, v_n, tot, d_zs.ptr, d_xtgt.ptr, stream);
    const std::vector<float> got_zs = d_zs.download(stream);
    const std::vector<float> got_xtgt = d_xtgt.download(stream);
    for (std::size_t i = 0; i < v_n; ++i) {
      const float wz = 0.4f * z_clean[i] + 0.6f * eps_h[i];
      require(std::abs(got_zs[i] - wz) < 1e-5f && std::abs(got_xtgt[i] - (wz + d_host[i])) < 1e-5f,
              "flowedit_prepare_zs video matches oracle");
    }
    for (std::size_t i = v_n; i < tot; ++i)
      require(got_zs[i] == z_clean[i] && got_xtgt[i] == z_clean[i], "flowedit_prepare_zs locks audio");

    k::flowedit_update_d(d_xt.ptr, d_xs.ptr, d_mw.ptr, 0.6f, 0.3f, v_n, d_d.ptr, stream);
    std::vector<float> d_cpu = d_host;
    const double one_m_r = 1.0 - 0.3 / 0.6;
    for (std::size_t i = 0; i < v_n; ++i)
      d_cpu[i] = float(double(d_cpu[i]) + double(mask_w[i]) * one_m_r * ((double(x0_t[i]) - double(x0_s[i])) - double(d_cpu[i])));
    require(max_abs_diff(d_d.download(stream), d_cpu) < 1e-5, "flowedit_update_d GPU matches CPU oracle");

    k::flowedit_compose_x0(d_zc.ptr, d_d.ptr, v_n, d_comp.ptr, stream);
    const std::vector<float> got_comp = d_comp.download(stream);
    for (std::size_t i = 0; i < v_n; ++i)
      require(std::abs(got_comp[i] - (z_clean[i] + d_cpu[i])) < 1e-5f, "flowedit_compose_x0 matches z_clean + d");
  }

  {
    constexpr int c = 24, t = 1, h = 16, w = 16;
    const std::size_t hw = std::size_t(h) * w;
    std::vector<float> z(std::size_t(c) * hw, 0.f);
    std::vector<std::uint8_t> hole(hw, 0u), excl(hw, 0u);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const std::size_t p = std::size_t(y) * w + x;
        for (int ch = 0; ch < c; ++ch)
          z[std::size_t(ch) * hw + p] = std::sin(0.21f * float(y) + 0.13f * float(x) + 0.07f * float(ch));
        if (y >= 4 && y < 10 && x >= 5 && x < 11) hole[p] = 1u;
        if (y == 1 && x == 1) excl[p] = 1u;
      }
    }
    std::vector<float> z_cpu = z;
    edit::knn_fill_rings_cpu(z_cpu, hole, excl, c, t, h, w, 0.5f, 16);

    DeviceBuf<float> d_z(z);
    const DeviceBuf<std::uint8_t> d_hole(hole), d_excl(excl);
    const std::size_t sc_bytes = k::knn_scratch_bytes(c, h, w);
    DeviceBuf<std::uint8_t> d_scratch(sc_bytes);
    k::knn_fill_rings_gpu(d_z.ptr, d_hole.ptr, d_excl.ptr, c, t, h, w, 0.5f, 16, d_scratch.ptr, sc_bytes, stream);
    const std::vector<float> z_gpu = d_z.download(stream);
    require(max_abs_diff(z_gpu, z_cpu) < 1e-4, "knn_fill_rings_gpu matches CPU oracle");
  }
}

}  // namespace

int main() {
  return test_gpu::run("h3_edit_kernels", [] {
    run_edit_kernel_suite();
    CUDA_CHECK(cudaDeviceSynchronize());
    test_gpu::VramScope vram;
    run_edit_kernel_suite();
    CUDA_CHECK(cudaDeviceSynchronize());
    vram.check_clean("h3_edit_kernels");
    std::cout << "PASS: h3_edit_kernels (blend_step, CoarseLock, FlowEdit, Philox, tiled kNN parity + 0B VRAM leak)\n";
  });
}
