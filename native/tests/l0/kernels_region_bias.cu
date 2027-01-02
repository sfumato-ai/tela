#include "common/gpu_support.h"
#include "common/test_support.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "kernels/attn/region_bias.h"
#include "kernels/common/launch.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;

constexpr int k_dim = 128;
constexpr double k_log2_e = 1.4426950408889634;

struct CpuOracleResult {
  std::vector<float> out;
  std::vector<float> record_mass;
};

CpuOracleResult attention_fp64_oracle(const std::vector<__nv_bfloat16>& q_h, const std::vector<__nv_bfloat16>& k_h,
                                      const std::vector<__nv_bfloat16>& v_h, int q_rows, int kv_rows, int q_heads,
                                      int kv_heads, int text_rows, int video_begin, int video_rows,
                                      const std::vector<float>& text_bias_nat,
                                      const std::vector<std::int32_t>& text_col_to_slot,
                                      const std::vector<float>& bias_table_nat, int active_text_count,
                                      const std::vector<std::int32_t>& record_col_to_rec, int num_records) {
  const double scale = 1.0 / std::sqrt(double(k_dim));
  const int gqa = q_heads / kv_heads;
  CpuOracleResult res;
  res.out.assign(std::size_t(q_rows) * std::size_t(q_heads) * k_dim, 0.f);
  if (num_records > 0 && video_rows > 0)
    res.record_mass.assign(std::size_t(num_records) * std::size_t(video_rows), 0.f);

  std::vector<double> logits(std::size_t(kv_rows), 0.0);
  for (int h = 0; h < q_heads; ++h) {
    const int kvh = h / gqa;
    for (int qr = 0; qr < q_rows; ++qr) {
      const bool is_vid = (qr >= video_begin && qr < video_begin + video_rows);
      const int v_idx = is_vid ? (qr - video_begin) : -1;
      const __nv_bfloat16* qp = q_h.data() + (std::size_t(qr) * q_heads + h) * k_dim;

      double max_l = -std::numeric_limits<double>::infinity();
      for (int kr = 0; kr < kv_rows; ++kr) {
        const __nv_bfloat16* kp = k_h.data() + (std::size_t(kr) * kv_heads + kvh) * k_dim;
        double dot = 0.0;
        for (int d = 0; d < k_dim; ++d) dot += double(__bfloat162float(qp[d])) * double(__bfloat162float(kp[d]));
        double lg = dot * scale;
        if (is_vid && kr < text_rows) {
          if (!text_bias_nat.empty()) lg += double(text_bias_nat[std::size_t(kr)]);
          if (active_text_count > 0 && !text_col_to_slot.empty() && !bias_table_nat.empty()) {
            const int sl = text_col_to_slot[std::size_t(kr)];
            if (sl >= 0) lg += double(bias_table_nat[std::size_t(v_idx) * std::size_t(active_text_count) + sl]);
          }
        }
        logits[std::size_t(kr)] = lg;
        max_l = std::max(max_l, lg);
      }

      double denom = 0.0;
      for (int kr = 0; kr < kv_rows; ++kr) {
        logits[std::size_t(kr)] = std::exp(logits[std::size_t(kr)] - max_l);
        denom += logits[std::size_t(kr)];
      }
      const double inv = denom > 0.0 ? (1.0 / denom) : 0.0;
      for (int kr = 0; kr < kv_rows; ++kr) logits[std::size_t(kr)] *= inv;

      if (is_vid && num_records > 0 && !record_col_to_rec.empty()) {
        for (int kr = 0; kr < text_rows; ++kr) {
          const int rec = record_col_to_rec[std::size_t(kr)];
          if (rec >= 0 && rec < num_records) {
            res.record_mass[std::size_t(rec) * std::size_t(video_rows) + std::size_t(v_idx)] +=
                float(logits[std::size_t(kr)] / double(q_heads));
          }
        }
      }

      float* op = res.out.data() + (std::size_t(qr) * q_heads + h) * k_dim;
      for (int d = 0; d < k_dim; ++d) {
        double acc = 0.0;
        for (int kr = 0; kr < kv_rows; ++kr) {
          const __nv_bfloat16* vp = v_h.data() + (std::size_t(kr) * kv_heads + kvh) * k_dim;
          acc += logits[std::size_t(kr)] * double(__bfloat162float(vp[d]));
        }
        op[d] = float(acc);
      }
    }
  }
  return res;
}

double max_abs_bf16_diff(const std::vector<__nv_bfloat16>& got, const std::vector<float>& ref) {
  require(got.size() == ref.size(), "output size mismatch");
  double worst = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const float gv = __bfloat162float(got[i]);
    require(std::isfinite(gv) && std::isfinite(ref[i]), "non-finite attention output");
    worst = std::max(worst, std::abs(double(gv) - double(ref[i])));
  }
  return worst;
}

void run_suite() {
  gpu::Stream stream = gpu::Stream::create(cudaStreamNonBlocking);
  test_gpu::Rng rng(20270102ull);

  {
    constexpr int q_rows = 193, kv_rows = 193, q_heads = 4, kv_heads = 2;
    constexpr int text_rows = 37, video_begin = 53, video_rows = 140;
    const auto q_h = test_gpu::rand_bf16(rng, std::size_t(q_rows) * q_heads * k_dim, 0.7);
    const auto k_h = test_gpu::rand_bf16(rng, std::size_t(kv_rows) * kv_heads * k_dim, 0.7);
    const auto v_h = test_gpu::rand_bf16(rng, std::size_t(kv_rows) * kv_heads * k_dim, 0.5);

    std::vector<float> text_bias_nat(text_rows, 0.f), text_bias_l2(text_rows, 0.f);
    text_bias_nat[5] = 1.5f;
    text_bias_nat[19] = -2.5f;
    for (int i = 0; i < text_rows; ++i) text_bias_l2[i] = float(double(text_bias_nat[i]) * k_log2_e);

    constexpr int active_cols = 7;
    std::vector<std::int32_t> col_to_slot(text_rows, -1);
    const int chosen[active_cols] = {2, 3, 11, 17, 23, 31, 36};
    for (int s = 0; s < active_cols; ++s) col_to_slot[chosen[s]] = s;

    std::vector<float> table_nat(std::size_t(video_rows) * active_cols, 0.f);
    std::vector<float> table_l2(std::size_t(video_rows) * active_cols, 0.f);
    for (int v = 0; v < video_rows; ++v) {
      for (int s = 0; s < active_cols; ++s) {
        const float b = ((v + s) % 3 == 0) ? 4.0f : (((v + s) % 3 == 1) ? -8.0f : 0.0f);
        table_nat[std::size_t(v) * active_cols + s] = b;
        table_l2[std::size_t(v) * active_cols + s] = float(double(b) * k_log2_e);
      }
    }

    constexpr int num_records = 2;
    std::vector<std::int32_t> rec_col(text_rows, -1);
    rec_col[2] = rec_col[3] = rec_col[11] = 0;
    rec_col[19] = rec_col[23] = rec_col[36] = 1;

    const CpuOracleResult ref =
        attention_fp64_oracle(q_h, k_h, v_h, q_rows, kv_rows, q_heads, kv_heads, text_rows, video_begin, video_rows,
                              text_bias_nat, col_to_slot, table_nat, active_cols, rec_col, num_records);

    const DeviceBuf<__nv_bfloat16> d_q(q_h), d_k(k_h), d_v(v_h);
    DeviceBuf<__nv_bfloat16> d_out(q_h.size());
    const DeviceBuf<float> d_tb(text_bias_l2), d_tbl(table_l2);
    const DeviceBuf<std::int32_t> d_slot(col_to_slot), d_rec_col(rec_col);
    DeviceBuf<float> d_rec_mass(std::size_t(num_records) * video_rows);
    d_rec_mass.zero(stream);

    attn::RegionBiasArgs args{};
    args.q = d_q.ptr;
    args.k = d_k.ptr;
    args.v = d_v.ptr;
    args.out = d_out.ptr;
    args.q_rows = q_rows;
    args.kv_rows = kv_rows;
    args.q_heads = q_heads;
    args.kv_heads = kv_heads;
    args.plan.text_rows = text_rows;
    args.plan.video_begin = video_begin;
    args.plan.video_rows = video_rows;
    args.plan.text_bias_log2 = d_tb.ptr;
    args.plan.text_col_to_slot = d_slot.ptr;
    args.plan.bias_table_log2 = d_tbl.ptr;
    args.plan.active_text_count = active_cols;
    args.plan.record_mass = d_rec_mass.ptr;
    args.plan.record_col_to_rec = d_rec_col.ptr;
    args.plan.num_records = num_records;

    attn::region_bias(args, stream);
    const auto got_out = d_out.download(stream);
    const auto got_rec = d_rec_mass.download(stream);

    const double out_err = max_abs_bf16_diff(got_out, ref.out);
    require(out_err < 3e-3, "region_bias (+4.0/-8.0 + GQA + non-64-aligned) max_abs_diff = " + std::to_string(out_err));

    double rec_err = 0.0;
    for (std::size_t i = 0; i < got_rec.size(); ++i) {
      require(std::isfinite(got_rec[i]), "non-finite record_mass");
      rec_err = std::max(rec_err, std::abs(double(got_rec[i]) - double(ref.record_mass[i])));
    }
    require(rec_err < 2.5e-3, "on-device record_mass matches FP64 oracle, diff = " + std::to_string(rec_err));
  }

  {
    constexpr int rows = 73, q_heads = 4;
    const auto q_h = test_gpu::rand_bf16(rng, std::size_t(rows) * q_heads * k_dim, 0.6);
    const auto k_h = test_gpu::rand_bf16(rng, std::size_t(rows) * q_heads * k_dim, 0.6);
    const auto v_h = test_gpu::rand_bf16(rng, std::size_t(rows) * q_heads * k_dim, 0.5);
    std::vector<std::int32_t> all_rec(rows, 0);

    const DeviceBuf<__nv_bfloat16> d_q(q_h), d_k(k_h), d_v(v_h);
    DeviceBuf<__nv_bfloat16> d_out(q_h.size());
    const DeviceBuf<std::int32_t> d_rec_col(all_rec);
    DeviceBuf<float> d_rec_mass(rows);
    d_rec_mass.zero(stream);

    attn::RegionBiasArgs args{};
    args.q = d_q.ptr;
    args.k = d_k.ptr;
    args.v = d_v.ptr;
    args.out = d_out.ptr;
    args.q_rows = rows;
    args.kv_rows = rows;
    args.q_heads = q_heads;
    args.kv_heads = q_heads;
    args.plan.text_rows = rows;
    args.plan.video_begin = 0;
    args.plan.video_rows = rows;
    args.plan.record_mass = d_rec_mass.ptr;
    args.plan.record_col_to_rec = d_rec_col.ptr;
    args.plan.num_records = 1;

    attn::region_bias(args, stream);
    const auto got_mass = d_rec_mass.download(stream);
    for (int v = 0; v < rows; ++v) {
      require(std::abs(double(got_mass[std::size_t(v)]) - 1.0) < 2e-3,
              "record_mass conserves total attention mass == 1.0 when covering all keys");
    }
  }
}

}  // namespace

int main() {
  return test_gpu::run("kernels_region_bias", [] {
    if (tela::kernels::device_cc() < 80) throw check::Skip{"requires sm_80+ for BF16 MMA"};
    run_suite();
    CUDA_CHECK(cudaDeviceSynchronize());
    test_gpu::VramScope vram;
    run_suite();
    CUDA_CHECK(cudaDeviceSynchronize());
    vram.check_clean("kernels_region_bias");
    std::cout << "PASS: kernels_region_bias (FP64 +4.0/-8.0 parity, GQA, Record mass conservation, 0B VRAM leak)\n";
  });
}
