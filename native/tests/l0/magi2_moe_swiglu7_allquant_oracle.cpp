#include "common/l0_harness.h"
#include "common/magi2_oracle.h"
#include "core/capacity_host.h"
#include "kernels/moe/moe.h"

#include <seppia_shim/dense.h>
#include <seppia_shim/moe.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using namespace tela::test::l0;
using namespace tela::test::magi2;
using check::error_of;
using check::require;

namespace kmoe = tela::kernels::moe;
namespace smoe = seppia::kernels::moe;
namespace sdense = seppia::kernels::dense;
namespace sw = seppia::weights;

constexpr int k_hidden = 512;
constexpr int k_inter = 2048;
constexpr int k_experts = 256;
constexpr int k_topk = 8;
constexpr float k_route_scale = 5.16f;
constexpr int k_unique_templates = 16;

enum class MoeFmt : std::uint8_t {
  bf16,
  fp8,
  int8,
  nvfp4,
  mxfp4,
  q4_k,
  q2_k,
  iq2_s,
  w4a8_convrot,
  exl3_2b,
  exl3_3b,
  exl3_4b,
};

const char* fmt_name(MoeFmt f) noexcept {
  switch (f) {
    case MoeFmt::bf16: return "BF16";
    case MoeFmt::fp8: return "FP8";
    case MoeFmt::int8: return "INT8";
    case MoeFmt::nvfp4: return "NVFP4";
    case MoeFmt::mxfp4: return "MXFP4";
    case MoeFmt::q4_k: return "Q4_K";
    case MoeFmt::q2_k: return "Q2_K";
    case MoeFmt::iq2_s: return "IQ2_S";
    case MoeFmt::w4a8_convrot: return "W4A8-ConvRot";
    case MoeFmt::exl3_2b: return "EXL3_2b";
    case MoeFmt::exl3_3b: return "EXL3_3b";
    case MoeFmt::exl3_4b: return "EXL3_4b";
  }
  return "?";
}

double fmt_tol(MoeFmt f) noexcept {
  switch (f) {
    case MoeFmt::bf16:
    case MoeFmt::fp8:
    case MoeFmt::int8:
    case MoeFmt::w4a8_convrot:
      return 5e-3;
    case MoeFmt::nvfp4:
    case MoeFmt::mxfp4:
    case MoeFmt::q4_k:
    case MoeFmt::exl3_4b:
      return 1.2e-2;
    case MoeFmt::exl3_2b:
    case MoeFmt::exl3_3b:
    case MoeFmt::q2_k:
    case MoeFmt::iq2_s:
      return 1.5e-2;
  }
  return 0.0;
}

bool is_exl3_fmt(MoeFmt f) noexcept {
  return f == MoeFmt::exl3_2b || f == MoeFmt::exl3_3b || f == MoeFmt::exl3_4b;
}

std::uint8_t exl3_bits_of(MoeFmt f) noexcept {
  if (f == MoeFmt::exl3_2b) return 2;
  if (f == MoeFmt::exl3_3b) return 3;
  if (f == MoeFmt::exl3_4b) return 4;
  return 0;
}

sw::QuantFormat seppia_fmt_of(MoeFmt f) noexcept {
  switch (f) {
    case MoeFmt::bf16: return sw::QuantFormat::bf16;
    case MoeFmt::fp8: return sw::QuantFormat::fp8_e4m3;
    case MoeFmt::int8: return sw::QuantFormat::int8;
    case MoeFmt::nvfp4: return sw::QuantFormat::nvfp4;
    case MoeFmt::mxfp4: return sw::QuantFormat::mxfp4;
    case MoeFmt::q4_k: return sw::QuantFormat::q4_k;
    case MoeFmt::q2_k: return sw::QuantFormat::q2_k;
    case MoeFmt::iq2_s: return sw::QuantFormat::iq2_s;
    case MoeFmt::exl3_2b:
    case MoeFmt::exl3_3b:
    case MoeFmt::exl3_4b:
      return sw::QuantFormat::exl3;
    case MoeFmt::w4a8_convrot:
      return sw::QuantFormat::bf16;
  }
  return sw::QuantFormat::bf16;
}

struct MoeCell {
  MoeFmt w13;
  MoeFmt w2;
  sw::GateUpLayout layout;
  int s_tier = 0;  // 0: {33} all256, 1: {1, 17, 33}, 2: {1, 17, 31, 65, 129}
  bool test_graph = false;
  bool test_mutations = false;
  bool exl3_shared_gu_suh = false;
};

// Explicit hardware/format capability predicate (Zero-Skip Test Loop Law).
bool expect_supported(const tela::gpu::Facts& facts, const MoeCell& cell) noexcept {
  if (is_exl3_fmt(cell.w13) != is_exl3_fmt(cell.w2)) return false;
  if (facts.cc < 80) return false;
  return true;
}

struct ExpertMatrixBuf {
  DeviceArray<std::uint8_t> codes;
  DeviceArray<std::uint8_t> scales;
  DeviceArray<std::uint8_t> svh;
  DeviceArray<float> factor;
  DeviceArray<float> codebook;
  std::vector<std::vector<double>> dequant_templates;
};

ExpertMatrixBuf build_expert_matrix(MoeFmt fmt, int rows, int cols, bool is_up, sw::GateUpLayout layout,
                                    Rng& rng, cudaStream_t stream, bool exl3_shared_gu_suh = false) {
  ExpertMatrixBuf b;
  b.dequant_templates.resize(k_unique_templates);

  if (fmt == MoeFmt::w4a8_convrot) {
    const std::size_t code_e = sz(rows, cols / 2);
    const std::size_t srel_e = sz(rows, cols / 16);
    const std::size_t sch_e = static_cast<std::size_t>(rows);
    std::vector<std::uint8_t> codes_all(static_cast<std::size_t>(k_experts) * code_e);
    std::vector<std::uint8_t> srel_all(static_cast<std::size_t>(k_experts) * srel_e);
    std::vector<float> sch_all(static_cast<std::size_t>(k_experts) * sch_e);
    std::vector<float> codebook;
    for (int t = 0; t < k_unique_templates; ++t) {
      const AsymW4A8Host h = make_asym_w4a8_host(rng, rows, cols, 256, is_up ? 1.1 : 0.45, 16, is_up);
      if (t == 0) codebook = h.codebook;
      b.dequant_templates[static_cast<std::size_t>(t)] = dequant_asym_w4a8_f64(h);
      for (int e = t; e < k_experts; e += k_unique_templates) {
        std::memcpy(codes_all.data() + static_cast<std::size_t>(e) * code_e, h.codes.data(), code_e);
        std::memcpy(srel_all.data() + static_cast<std::size_t>(e) * srel_e, h.s_rel.data(), srel_e);
        std::memcpy(sch_all.data() + static_cast<std::size_t>(e) * sch_e, h.s_channel.data(),
                    sch_e * sizeof(float));
      }
    }
    b.codes = DeviceArray<std::uint8_t>(codes_all);
    b.scales = DeviceArray<std::uint8_t>(srel_all);
    b.factor = DeviceArray<float>(sch_all);
    b.codebook = DeviceArray<float>(codebook);
    return b;
  }

  if (is_exl3_fmt(fmt)) {
    const int bits = exl3_bits_of(fmt);
    const int sub_mats = is_up ? 2 : 1;
    const int suh_mats = (is_up && !exl3_shared_gu_suh) ? 2 : 1;
    const int sub_rows = is_up ? (rows / 2) : rows;
    const std::size_t mat_words = (sz(sub_rows, cols) / 32u) * static_cast<std::size_t>(bits);
    const std::size_t e_words = static_cast<std::size_t>(sub_mats) * mat_words;
    std::vector<std::uint32_t> raw_tmpl(static_cast<std::size_t>(k_unique_templates) * e_words);
    std::vector<__half> suh_all(static_cast<std::size_t>(k_experts) * static_cast<std::size_t>(suh_mats) *
                                static_cast<std::size_t>(cols));
    std::vector<__half> svh_all(static_cast<std::size_t>(k_experts) * static_cast<std::size_t>(sub_mats) *
                                static_cast<std::size_t>(sub_rows));

    const double base_sc = (is_up ? 0.55 : 0.25) / std::sqrt(static_cast<double>(cols));
    for (int t = 0; t < k_unique_templates; ++t) {
      for (std::size_t i = 0; i < e_words; ++i) {
        raw_tmpl[static_cast<std::size_t>(t) * e_words + i] = static_cast<std::uint32_t>(rng.next());
      }
      std::vector<__half> suh_t(static_cast<std::size_t>(suh_mats) * static_cast<std::size_t>(cols));
      std::vector<__half> svh_t(static_cast<std::size_t>(sub_mats) * static_cast<std::size_t>(sub_rows));
      for (__half& v : suh_t) v = __float2half_rn(static_cast<float>((rng.next() & 1u) ? 1.0 : -1.0));
      for (int m = 0; m < sub_mats; ++m) {
        const double asym = (is_up && m == 1) ? 1.8 : 0.7;
        for (int r = 0; r < sub_rows; ++r) {
          svh_t[sz(m, sub_rows) + static_cast<std::size_t>(r)] =
              __float2half_rn(static_cast<float>((0.45 + 0.7 * rng.uniform()) * base_sc * asym));
        }
      }
      for (int e = t; e < k_experts; e += k_unique_templates) {
        std::memcpy(suh_all.data() + static_cast<std::size_t>(e) * suh_t.size(), suh_t.data(),
                    suh_t.size() * sizeof(__half));
        std::memcpy(svh_all.data() + static_cast<std::size_t>(e) * svh_t.size(), svh_t.data(),
                    svh_t.size() * sizeof(__half));
      }
    }

    const DeviceArray<std::uint32_t> raw_tmpl_d(raw_tmpl);
    auto repacked_tmpl_d = DeviceArray<std::uint32_t>::uninit(raw_tmpl.size());
    sdense::exl3_repack_strips_batched(raw_tmpl_d.get(), repacked_tmpl_d.get(),
                                       k_unique_templates * sub_mats, sub_rows, cols, bits, stream);
    b.scales = DeviceArray<std::uint8_t>(suh_all.size() * sizeof(__half));
    CUDA_CHECK(cudaMemcpy(b.scales.get(), suh_all.data(), b.scales.bytes(), cudaMemcpyHostToDevice));
    b.svh = DeviceArray<std::uint8_t>(svh_all.size() * sizeof(__half));
    CUDA_CHECK(cudaMemcpy(b.svh.get(), svh_all.data(), b.svh.bytes(), cudaMemcpyHostToDevice));

    // Replicate repacked templates across all 256 experts on GPU.
    b.codes = DeviceArray<std::uint8_t>::uninit(static_cast<std::size_t>(k_experts) * e_words *
                                                sizeof(std::uint32_t));
    const std::size_t e_bytes = e_words * sizeof(std::uint32_t);
    for (int e = 0; e < k_experts; ++e) {
      const int t = e % k_unique_templates;
      CUDA_CHECK(cudaMemcpyAsync(b.codes.get() + static_cast<std::size_t>(e) * e_bytes,
                                 reinterpret_cast<const std::uint8_t*>(repacked_tmpl_d.get()) +
                                     static_cast<std::size_t>(t) * e_bytes,
                                 e_bytes, cudaMemcpyDeviceToDevice, stream));
    }

    // Dequantize the 16 templates via exl3_dequant_rows_f32 for exact FP64 reference.
    auto dq_f32 = DeviceArray<float>::uninit(sz(sub_rows, cols));
    for (int t = 0; t < k_unique_templates; ++t) {
      b.dequant_templates[static_cast<std::size_t>(t)].resize(sz(rows, cols));
      for (int m = 0; m < sub_mats; ++m) {
        sw::Dense d{};
        d.data = repacked_tmpl_d.get() + (static_cast<std::size_t>(t) * sub_mats + m) * mat_words;
        const int suh_m = (suh_mats == 1) ? 0 : m;
        d.scales = reinterpret_cast<const __half*>(b.scales.get()) +
                   (static_cast<std::size_t>(t) * suh_mats + suh_m) * static_cast<std::size_t>(cols);
        d.zeros = reinterpret_cast<const __half*>(b.svh.get()) +
                  (static_cast<std::size_t>(t) * sub_mats + m) * static_cast<std::size_t>(sub_rows);
        d.rows = sub_rows;
        d.cols = cols;
        d.format = sw::QuantFormat::exl3;
        d.exl3_bits = static_cast<std::uint8_t>(bits);
        d.exl3_codebook = static_cast<std::uint8_t>(sw::Exl3Codebook::mcg);
        d.exl3_flags = sw::k_exl3_flag_strips;
        sdense::exl3_dequant_rows_f32(d, dq_f32.get(), stream);
        gpu::sync_download(stream);
        const std::vector<float> h = dq_f32.download();
        double* dst = b.dequant_templates[static_cast<std::size_t>(t)].data() + sz(m * sub_rows, cols);
        for (std::size_t i = 0; i < h.size(); ++i) dst[i] = static_cast<double>(h[i]);
      }
    }
    return b;
  }

  const sw::QuantFormat sfmt = seppia_fmt_of(fmt);
  auto dq_bf16 = DeviceArray<__nv_bfloat16>::uninit(sz(rows, cols));

  auto build_bf16_template = [&](int t_idx) -> std::vector<__nv_bfloat16> {
    (void)t_idx;
    const double base_sc = (is_up ? 1.0 : 0.35) / std::sqrt(static_cast<double>(cols));
    std::vector<__nv_bfloat16> h(sz(rows, cols));
    for (int r = 0; r < rows; ++r) {
      bool is_up_half = false;
      if (is_up) {
        is_up_half = (layout == sw::GateUpLayout::split) ? (r >= rows / 2) : ((r & 1) != 0);
      }
      const double asym = is_up ? (is_up_half ? 1.85 : 0.65) : 1.0;
      const double bias = is_up ? (is_up_half ? 0.04 * base_sc : -0.03 * base_sc) : 0.0;
      for (int c = 0; c < cols; ++c) {
        h[sz(r, cols) + static_cast<std::size_t>(c)] =
            __float2bfloat16_rn(static_cast<float>(rng.normal() * base_sc * asym + bias));
      }
    }
    return h;
  };

  if (fmt == MoeFmt::bf16) {
    const std::size_t e_bytes = sz(rows, cols) * sizeof(__nv_bfloat16);
    b.codes = DeviceArray<std::uint8_t>::uninit(static_cast<std::size_t>(k_experts) * e_bytes);
    for (int t = 0; t < k_unique_templates; ++t) {
      const std::vector<__nv_bfloat16> h = build_bf16_template(t);
      b.dequant_templates[static_cast<std::size_t>(t)].resize(h.size());
      for (std::size_t i = 0; i < h.size(); ++i) {
        b.dequant_templates[static_cast<std::size_t>(t)][i] = to_f64(h[i]);
      }
      const DeviceArray<__nv_bfloat16> td(h);
      for (int e = t; e < k_experts; e += k_unique_templates) {
        CUDA_CHECK(cudaMemcpyAsync(b.codes.get() + static_cast<std::size_t>(e) * e_bytes, td.get(), e_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
      }
    }
    gpu::sync_download(stream);
    return b;
  }

  if (fmt == MoeFmt::fp8 || fmt == MoeFmt::int8) {
    const std::size_t e_bytes = sz(rows, cols);
    const std::size_t s_bytes = static_cast<std::size_t>(rows) * sizeof(float);
    b.codes = DeviceArray<std::uint8_t>::uninit(static_cast<std::size_t>(k_experts) * e_bytes);
    b.scales = DeviceArray<std::uint8_t>::uninit(static_cast<std::size_t>(k_experts) * s_bytes);
    for (int t = 0; t < k_unique_templates; ++t) {
      const std::vector<__nv_bfloat16> h = build_bf16_template(t);
      const DeviceArray<__nv_bfloat16> src_d(h);
      auto q_d = DeviceArray<std::uint8_t>::uninit(e_bytes);
      auto sc_d = DeviceArray<float>::uninit(static_cast<std::size_t>(rows));
      if (fmt == MoeFmt::fp8) {
        sdense::quantize_fp8_rows(src_d.get(), rows, cols, q_d.get(), sc_d.get(), stream);
        sw::Dense d{};
        d.data = q_d.get();
        d.scales = sc_d.get();
        d.rows = rows;
        d.cols = cols;
        d.format = sfmt;
        sdense::dequant_rows(d, dq_bf16.get(), stream);
        gpu::sync_download(stream);
        const std::vector<__nv_bfloat16> dqh = dq_bf16.download();
        b.dequant_templates[static_cast<std::size_t>(t)].resize(dqh.size());
        for (std::size_t i = 0; i < dqh.size(); ++i) {
          b.dequant_templates[static_cast<std::size_t>(t)][i] = to_f64(dqh[i]);
        }
      } else {
        smoe::quantize_int8(reinterpret_cast<const std::uint16_t*>(src_d.get()), rows, cols,
                            reinterpret_cast<std::int8_t*>(q_d.get()), sc_d.get(), stream);
        gpu::sync_download(stream);
        const std::vector<std::uint8_t> qh = q_d.download();
        const std::vector<float> sch = sc_d.download();
        b.dequant_templates[static_cast<std::size_t>(t)].resize(sz(rows, cols));
        for (int r = 0; r < rows; ++r) {
          const double sc = static_cast<double>(sch[static_cast<std::size_t>(r)]);
          for (int c = 0; c < cols; ++c) {
            const auto qi = static_cast<std::int8_t>(qh[sz(r, cols) + static_cast<std::size_t>(c)]);
            b.dequant_templates[static_cast<std::size_t>(t)][sz(r, cols) + static_cast<std::size_t>(c)] =
                static_cast<double>(qi) * sc;
          }
        }
      }
      for (int e = t; e < k_experts; e += k_unique_templates) {
        CUDA_CHECK(cudaMemcpyAsync(b.codes.get() + static_cast<std::size_t>(e) * e_bytes, q_d.get(), e_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(b.scales.get() + static_cast<std::size_t>(e) * s_bytes, sc_d.get(), s_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
      }
    }
    gpu::sync_download(stream);
    return b;
  }

  if (fmt == MoeFmt::nvfp4) {
    static constexpr std::array<std::uint8_t, 8> k_e4m3_lo = {0x24u, 0x28u, 0x2Cu, 0x30u, 0x32u, 0x34u, 0x36u, 0x38u};
    static constexpr std::array<std::uint8_t, 8> k_e4m3_hi = {0x38u, 0x3Au, 0x3Cu, 0x3Eu, 0x40u, 0x42u, 0x44u, 0x46u};
    const std::size_t c_bytes = sz(rows, cols / 2);
    const std::size_t s_bytes = sz(rows, cols / 16);
    b.codes = DeviceArray<std::uint8_t>::uninit(static_cast<std::size_t>(k_experts) * c_bytes);
    b.scales = DeviceArray<std::uint8_t>::uninit(static_cast<std::size_t>(k_experts) * s_bytes);
    std::vector<float> factors(static_cast<std::size_t>(k_experts));
    const float f_base = static_cast<float>((is_up ? 0.32 : 0.14) / std::sqrt(static_cast<double>(cols)));

    for (int t = 0; t < k_unique_templates; ++t) {
      std::vector<std::uint8_t> ch(c_bytes);
      std::vector<std::uint8_t> sh(s_bytes);
      for (std::uint8_t& v : ch) v = static_cast<std::uint8_t>(rng.next() & 0xFFu);
      const int n_grp = cols / 16;
      for (int r = 0; r < rows; ++r) {
        const bool is_up_half =
            is_up && ((layout == sw::GateUpLayout::split) ? (r >= rows / 2) : ((r & 1) != 0));
        const auto& tbl = is_up_half ? k_e4m3_hi : k_e4m3_lo;
        for (int g = 0; g < n_grp; ++g) {
          sh[sz(r, n_grp) + static_cast<std::size_t>(g)] = tbl[rng.next() % tbl.size()];
        }
      }
      const float fac = f_base * static_cast<float>(0.7 + 0.6 * rng.uniform());
      const DeviceArray<std::uint8_t> cd(ch), sd(sh);
      auto& tmpl = b.dequant_templates[static_cast<std::size_t>(t)];
      tmpl.resize(sz(rows, cols));
      for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < n_grp; ++g) {
          const double sc = decode_ue4m3_host(sh[sz(r, n_grp) + static_cast<std::size_t>(g)]) * static_cast<double>(fac);
          for (int j = 0; j < 16; j += 2) {
            const std::uint8_t byte = ch[sz(r, cols / 2) + static_cast<std::size_t>((g * 16 + j) / 2)];
            tmpl[sz(r, cols) + static_cast<std::size_t>(g * 16 + j)] = decode_e2m1_host(byte & 0x0Fu) * sc;
            tmpl[sz(r, cols) + static_cast<std::size_t>(g * 16 + j + 1)] = decode_e2m1_host(byte >> 4) * sc;
          }
        }
      }
      for (int e = t; e < k_experts; e += k_unique_templates) {
        factors[static_cast<std::size_t>(e)] = fac;
        CUDA_CHECK(cudaMemcpyAsync(b.codes.get() + static_cast<std::size_t>(e) * c_bytes, cd.get(), c_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(b.scales.get() + static_cast<std::size_t>(e) * s_bytes, sd.get(), s_bytes,
                                   cudaMemcpyDeviceToDevice, stream));
      }
    }
    b.factor = DeviceArray<float>(factors);
    gpu::sync_download(stream);
    return b;
  }

  // Block-quant formats: MXFP4, Q4_K, Q2_K, IQ2_S.
  const sw::FormatSpec spec = sw::format_spec(sfmt);
  const std::size_t n_blks_row = static_cast<std::size_t>(cols / spec.qk);
  const std::size_t e_bytes = static_cast<std::size_t>(rows) * n_blks_row * spec.block_bytes;
  b.codes = DeviceArray<std::uint8_t>::uninit(static_cast<std::size_t>(k_experts) * e_bytes);
  const float f_base = static_cast<float>((is_up ? 0.025 : 0.010) / std::sqrt(static_cast<double>(cols)));

  for (int t = 0; t < k_unique_templates; ++t) {
    std::vector<std::uint8_t> raw(e_bytes, 0);
    for (int r = 0; r < rows; ++r) {
      const bool is_up_half =
          is_up && ((layout == sw::GateUpLayout::split) ? (r >= rows / 2) : ((r & 1) != 0));
      const float r_mult = is_up_half ? 1.85f : 0.7f;
      for (std::size_t bi = 0; bi < n_blks_row; ++bi) {
        std::uint8_t* dst = raw.data() + (static_cast<std::size_t>(r) * n_blks_row + bi) * spec.block_bytes;
        if (fmt == MoeFmt::mxfp4) {
          WireBlockMXFP4 blk{};
          blk.e = static_cast<std::uint8_t>(is_up_half ? (123u + (rng.next() % 3u)) : (121u + (rng.next() % 3u)));
          for (std::uint8_t& q : blk.qs) q = static_cast<std::uint8_t>(rng.next() & 0xFFu);
          std::memcpy(dst, &blk, sizeof(blk));
        } else if (fmt == MoeFmt::q4_k) {
          WireBlockQ4_K blk{};
          blk.d = f32_to_f16_bits_host(f_base * r_mult * static_cast<float>(0.6 + 0.8 * rng.uniform()));
          blk.dmin = f32_to_f16_bits_host(f_base * r_mult * static_cast<float>(0.2 + 0.4 * rng.uniform()));
          for (std::uint8_t& sc : blk.scales) sc = static_cast<std::uint8_t>(1u + (rng.next() % 23u));
          for (std::uint8_t& q : blk.qs) q = static_cast<std::uint8_t>(rng.next() & 0xFFu);
          std::memcpy(dst, &blk, sizeof(blk));
        } else if (fmt == MoeFmt::q2_k) {
          WireBlockQ2_K blk{};
          blk.d = f32_to_f16_bits_host(f_base * r_mult * static_cast<float>(0.6 + 0.8 * rng.uniform()));
          blk.dmin = f32_to_f16_bits_host(f_base * r_mult * static_cast<float>(0.2 + 0.4 * rng.uniform()));
          for (std::uint8_t& sc : blk.scales) {
            const std::uint8_t lo = static_cast<std::uint8_t>(1u + (rng.next() % 11u));
            const std::uint8_t hi = static_cast<std::uint8_t>(1u + (rng.next() % 7u));
            sc = static_cast<std::uint8_t>(lo | (hi << 4));
          }
          for (std::uint8_t& q : blk.qs) q = static_cast<std::uint8_t>(rng.next() & 0xFFu);
          std::memcpy(dst, &blk, sizeof(blk));
        } else if (fmt == MoeFmt::iq2_s) {
          WireBlockIQ2_S blk{};
          blk.d = f32_to_f16_bits_host(f_base * r_mult * static_cast<float>(0.6 + 0.8 * rng.uniform()));
          for (std::uint8_t& q : blk.qs) q = static_cast<std::uint8_t>(rng.next() & 0xFFu);
          for (std::uint8_t& q : blk.qh) q = static_cast<std::uint8_t>(rng.next() & 0xFFu);
          for (std::uint8_t& sc : blk.scales) sc = static_cast<std::uint8_t>(rng.next() & 0xFFu);
          std::memcpy(dst, &blk, sizeof(blk));
        }
      }
    }
    const DeviceArray<std::uint8_t> rd(raw);
    sw::Dense d{};
    d.data = rd.get();
    d.rows = rows;
    d.cols = cols;
    d.format = sfmt;
    sdense::dequant_rows(d, dq_bf16.get(), stream);
    gpu::sync_download(stream);
    const std::vector<__nv_bfloat16> dqh = dq_bf16.download();
    b.dequant_templates[static_cast<std::size_t>(t)].resize(dqh.size());
    for (std::size_t i = 0; i < dqh.size(); ++i) {
      b.dequant_templates[static_cast<std::size_t>(t)][i] = to_f64(dqh[i]);
    }
    for (int e = t; e < k_experts; e += k_unique_templates) {
      CUDA_CHECK(cudaMemcpyAsync(b.codes.get() + static_cast<std::size_t>(e) * e_bytes, rd.get(), e_bytes,
                                 cudaMemcpyDeviceToDevice, stream));
    }
  }
  gpu::sync_download(stream);
  return b;
}

kmoe::AllQuantExpert make_expert_view(const MoeCell& cell, const ExpertMatrixBuf& w13, const ExpertMatrixBuf& w2) {
  kmoe::AllQuantExpert ex{};
  ex.w13_is_asym_w4a8 = (cell.w13 == MoeFmt::w4a8_convrot);
  ex.w2_is_asym_w4a8 = (cell.w2 == MoeFmt::w4a8_convrot);

  if (ex.w13_is_asym_w4a8) {
    ex.asym.w13_codes = w13.codes.get();
    ex.asym.w13_codebook = w13.codebook.get();
    ex.asym.w13_s_channel = w13.factor.get();
    ex.asym.w13_s_rel = w13.scales.get();
    ex.asym.gate_up = cell.layout;
    ex.asym.group_size = 16;
    ex.asym.convrot_groupsize = 256;
  } else {
    ex.seppia.w13 = w13.codes.get();
    ex.seppia.w13_scale = w13.scales.count() > 0 ? w13.scales.get() : nullptr;
    ex.seppia.w13_factor = w13.factor.count() > 0 ? w13.factor.get() : nullptr;
    ex.seppia.w13_svh = w13.svh.count() > 0 ? w13.svh.get() : nullptr;
    ex.seppia.w13_format = seppia_fmt_of(cell.w13);
    ex.seppia.gate_up = cell.layout;
    ex.seppia.w13_layout = sw::ExpertLayout::row_major;
    if (is_exl3_fmt(cell.w13)) {
      ex.seppia.exl3_w13_bits = exl3_bits_of(cell.w13);
      ex.seppia.exl3_codebook = static_cast<std::uint8_t>(sw::Exl3Codebook::mcg);
      ex.seppia.exl3_flags =
          sw::k_exl3_flag_moe_strips | (cell.exl3_shared_gu_suh ? sw::k_exl3_flag_shared_gu_suh : 0u);
    }
  }

  if (ex.w2_is_asym_w4a8) {
    ex.asym.w2_codes = w2.codes.get();
    ex.asym.w2_codebook = w2.codebook.get();
    ex.asym.w2_s_channel = w2.factor.get();
    ex.asym.w2_s_rel = w2.scales.get();
    ex.asym.group_size = 16;
    ex.asym.convrot_groupsize = 256;
  } else {
    ex.seppia.w2 = w2.codes.get();
    ex.seppia.w2_scale = w2.scales.count() > 0 ? w2.scales.get() : nullptr;
    ex.seppia.w2_factor = w2.factor.count() > 0 ? w2.factor.get() : nullptr;
    ex.seppia.w2_svh = w2.svh.count() > 0 ? w2.svh.get() : nullptr;
    ex.seppia.w2_format = seppia_fmt_of(cell.w2);
    ex.seppia.w2_layout = sw::ExpertLayout::row_major;
    if (is_exl3_fmt(cell.w2)) {
      ex.seppia.exl3_w2_bits = exl3_bits_of(cell.w2);
      ex.seppia.exl3_codebook = static_cast<std::uint8_t>(sw::Exl3Codebook::mcg);
      ex.seppia.exl3_flags |= sw::k_exl3_flag_moe_strips;
    }
  }
  return ex;
}

void test_router_topk_and_validate(const smoe::LaunchConfig& cfg, Rng& rng, cudaStream_t stream) {
  const sw::MoeShape sshape{.hidden = k_hidden, .inter = k_inter, .experts = k_experts, .top_k = k_topk,
                            .act = seppia::Activation::swiglu7};
  const kmoe::Shape tshape{.hidden = k_hidden, .inter = k_inter, .experts = k_experts, .top_k = k_topk,
                           .fmt = kmoe::Format::bf16, .act = kmoe::ActKind::swiglu7};

  // Validate fail-closed on mismatched EXL3 pairing.
  kmoe::AllQuantExpert bad_exl3{};
  bad_exl3.seppia.w13_format = sw::QuantFormat::exl3;
  bad_exl3.seppia.w2_format = sw::QuantFormat::bf16;
  bad_exl3.seppia.exl3_w13_bits = 4;
  bad_exl3.seppia.exl3_codebook = static_cast<std::uint8_t>(sw::Exl3Codebook::mcg);
  bad_exl3.seppia.exl3_flags = sw::k_exl3_flag_moe_strips;
  require(!kmoe::supports_all_quant(cfg, bad_exl3, sshape), "mismatched EXL3/BF16 unsupported");
  require(!error_of([&] { kmoe::validate(cfg, bad_exl3, sshape); }).empty(),
          "validate rejects mismatched EXL3 pairing");

  // Router topk with non-zero expert_bias flipping top-8 vs raw logits.
  constexpr int k_toks = 33;
  std::vector<float> logits(sz(k_toks, k_experts));
  std::vector<float> bias(k_experts);
  for (float& v : logits) v = static_cast<float>(rng.normal() * 0.4);
  for (int e = 0; e < k_experts; ++e) {
    // Strong positive bias on experts 200..207 flips selection away from raw top-8.
    bias[static_cast<std::size_t>(e)] = (e >= 200 && e < 208) ? 0.65f : (-0.05f + 0.0005f * float(e));
  }
  const DeviceArray<float> logits_d(logits), bias_d(bias);
  auto idx_d = DeviceArray<std::int32_t>::guarded(sz(k_toks, k_topk));
  auto wts_d = DeviceArray<float>::guarded(sz(k_toks, k_topk));
  auto counts_d = DeviceArray<std::int32_t>::zeroed(k_experts);

  kmoe::topk(logits_d.get(), bias_d.get(), k_toks, idx_d.get(), wts_d.get(), counts_d.get(), stream, tshape,
             k_route_scale);
  gpu::sync_download(stream);
  idx_d.check_guards("topk_idx");
  wts_d.check_guards("topk_wts");

  const auto got_idx = idx_d.download();
  const auto got_wts = wts_d.download();
  const TopkOracle ref = fp64_moe_topk(logits, &bias, k_toks, k_experts, k_topk, k_route_scale, false);
  const TopkOracle raw_no_bias = fp64_moe_topk(logits, nullptr, k_toks, k_experts, k_topk, k_route_scale, false);
  require(got_idx == ref.idx, "topk idx matches FP64 exact");
  require(got_idx != raw_no_bias.idx, "expert_bias actually flipped top-8 selection");
  const double err = max_abs(got_wts, ref.probs);
  require(err <= 1e-5, "topk probs max_abs=" + std::to_string(err) + " > 1e-5");

  // Mutation kill-proof: adding expert_bias into output probs must diverge massively.
  const TopkOracle bad_probs = fp64_moe_topk(logits, &bias, k_toks, k_experts, k_topk, k_route_scale, true);
  const double bad_err = max_abs(got_wts, bad_probs.probs);
  require(bad_err > 0.1, "mutation kill-proof: adding bias to probs must diverge (max_abs=" +
                             std::to_string(bad_err) + ")");

  // All-zero / extreme negative logits (-80) eps=1e-12 safety check (no NaN/Inf).
  const std::vector<float> neg_logits(sz(4, k_experts), -80.0f);
  const DeviceArray<float> neg_logits_d(neg_logits);
  auto neg_idx = DeviceArray<std::int32_t>::guarded(sz(4, k_topk));
  auto neg_wts = DeviceArray<float>::guarded(sz(4, k_topk));
  auto neg_cnt = DeviceArray<std::int32_t>::zeroed(k_experts);
  kmoe::topk(neg_logits_d.get(), nullptr, 4, neg_idx.get(), neg_wts.get(), neg_cnt.get(), stream, tshape,
             k_route_scale);
  gpu::sync_download(stream);
  for (float w : neg_wts.download()) require(std::isfinite(w) && w >= 0.0f, "all-underflow topk finite");
}

struct RouteSetup {
  std::vector<std::int32_t> idx;
  std::vector<float> wts;
};

RouteSetup make_routing(int tokens, bool uniform_all_256, Rng& rng, cudaStream_t stream) {
  const kmoe::Shape tshape{.hidden = k_hidden, .inter = k_inter, .experts = k_experts, .top_k = k_topk,
                           .fmt = kmoe::Format::bf16, .act = kmoe::ActKind::swiglu7};
  std::vector<float> logits(sz(tokens, k_experts), -3.0f);
  std::vector<float> bias(k_experts, 0.0f);
  if (uniform_all_256) {
    for (int t = 0; t < tokens; ++t) {
      for (int k = 0; k < k_topk; ++k) {
        const int e = (t * k_topk + k) % k_experts;
        logits[sz(t, k_experts) + static_cast<std::size_t>(e)] = 2.0f + 0.1f * float(k) + float(rng.uniform(0.0, 0.05));
      }
    }
  } else {
    // Skewed hot-8 routing with bias steering.
    for (int t = 0; t < tokens; ++t) {
      for (int e = 0; e < k_experts; ++e) {
        logits[sz(t, k_experts) + static_cast<std::size_t>(e)] = static_cast<float>(rng.normal() * 0.35);
      }
    }
    for (int e = 0; e < 8; ++e) bias[static_cast<std::size_t>(e)] = 1.5f;
  }

  const DeviceArray<float> logits_d(logits), bias_d(bias);
  auto idx_d = DeviceArray<std::int32_t>::uninit(sz(tokens, k_topk));
  auto wts_d = DeviceArray<float>::uninit(sz(tokens, k_topk));
  auto cnt_d = DeviceArray<std::int32_t>::zeroed(k_experts);
  kmoe::topk(logits_d.get(), bias_d.get(), tokens, idx_d.get(), wts_d.get(), cnt_d.get(), stream, tshape,
             k_route_scale);
  gpu::sync_download(stream);

  if (uniform_all_256 && tokens * k_topk >= k_experts) {
    const auto cnts = cnt_d.download();
    for (int e = 0; e < k_experts; ++e) {
      require(cnts[static_cast<std::size_t>(e)] > 0, "uniform all-256 routing activates every expert");
    }
  }
  return RouteSetup{idx_d.download(), wts_d.download()};
}

std::vector<__nv_bfloat16> make_x_with_extremes(Rng& rng, int tokens, int hidden) {
  std::vector<__nv_bfloat16> x = randn_bf16(rng, sz(tokens, hidden), 1.4);
  // Fill a full 32-element block with +/-50 on token 0 & last token to stress swiglu7 clamp/underflow cleanly.
  for (int c = 0; c < 32; ++c) {
    const float v = (c & 1) ? 50.0f : -50.0f;
    x[static_cast<std::size_t>(c)] = __float2bfloat16_rn(v);
    if (tokens > 1) {
      x[sz(tokens - 1, hidden) + static_cast<std::size_t>(c)] = __float2bfloat16_rn(-v);
    }
  }
  return x;
}

ActQuantMode act_quant_of(kmoe::MoePath path) noexcept {
  switch (path) {
    case kmoe::MoePath::nvfp4_120a: return ActQuantMode::nvfp4;
    case kmoe::MoePath::mxfp4_120a: return ActQuantMode::mxfp4;
    case kmoe::MoePath::q8: return ActQuantMode::q8_32;
    case kmoe::MoePath::int8:
    case kmoe::MoePath::asym_w4a8: return ActQuantMode::int8;
    default: return ActQuantMode::none;
  }
}

double check_sampled_moe_rel_l2(const std::vector<__nv_bfloat16>& got, const std::vector<__nv_bfloat16>& x_h,
                                const std::vector<std::int32_t>& idx, const std::vector<float>& wts,
                                const std::vector<std::vector<double>>& w13_tmpl,
                                const std::vector<std::vector<double>>& w2_tmpl, sw::GateUpLayout layout,
                                int convrot_gs, const std::vector<int>& sample_toks,
                                bool mutate_swap_gate_up = false, bool mutate_drop_u_plus_1 = false,
                                bool mutate_drop_clamp = false, ActQuantMode up_act_quant = ActQuantMode::none,
                                ActQuantMode down_act_quant = ActQuantMode::none) {
  const int m_s = static_cast<int>(sample_toks.size());
  std::vector<__nv_bfloat16> x_sub(sz(m_s, k_hidden));
  std::vector<std::int32_t> idx_sub(sz(m_s, k_topk));
  std::vector<float> wts_sub(sz(m_s, k_topk));
  std::vector<__nv_bfloat16> got_sub(sz(m_s, k_hidden));

  for (int i = 0; i < m_s; ++i) {
    const int t = sample_toks[static_cast<std::size_t>(i)];
    std::memcpy(x_sub.data() + sz(i, k_hidden), x_h.data() + sz(t, k_hidden), k_hidden * sizeof(__nv_bfloat16));
    std::memcpy(got_sub.data() + sz(i, k_hidden), got.data() + sz(t, k_hidden), k_hidden * sizeof(__nv_bfloat16));
    for (int k = 0; k < k_topk; ++k) {
      idx_sub[sz(i, k_topk) + static_cast<std::size_t>(k)] =
          idx[sz(t, k_topk) + static_cast<std::size_t>(k)] % k_unique_templates;
      wts_sub[sz(i, k_topk) + static_cast<std::size_t>(k)] = wts[sz(t, k_topk) + static_cast<std::size_t>(k)];
    }
  }
  const std::vector<double> ref =
      fp64_moe_oracle(x_sub, idx_sub, wts_sub, m_s, k_hidden, k_inter, k_topk, w13_tmpl, w2_tmpl, layout,
                      convrot_gs, mutate_swap_gate_up, mutate_drop_u_plus_1, mutate_drop_clamp, up_act_quant,
                      down_act_quant);
  return rel_l2(got_sub, ref);
}

void run_moe_cell(const tela::gpu::Facts& facts, const smoe::LaunchConfig& cfg, const MoeCell& cell, Rng& rng,
                  cudaStream_t stream) {
  const sw::MoeShape sshape{.hidden = k_hidden, .inter = k_inter, .experts = k_experts, .top_k = k_topk,
                            .act = seppia::Activation::swiglu7};
  const bool expected = expect_supported(facts, cell);

  const ExpertMatrixBuf w13 =
      build_expert_matrix(cell.w13, 2 * k_inter, k_hidden, true, cell.layout, rng, stream, cell.exl3_shared_gu_suh);
  const ExpertMatrixBuf w2 =
      build_expert_matrix(cell.w2, k_hidden, k_inter, false, sw::GateUpLayout::split, rng, stream);
  const kmoe::AllQuantExpert expert = make_expert_view(cell, w13, w2);

  const kmoe::MoePath up_path = kmoe::pick_up_path(cfg, expert, sshape);
  const kmoe::MoePath dn_path = kmoe::pick_down_path(cfg, expert, sshape);
  const bool actual = kmoe::supports_all_quant(cfg, expert, sshape);
  require(actual == expected, std::string("capability mismatch on (") + fmt_name(cell.w13) + ", " +
                                  fmt_name(cell.w2) + ")");
  if (!expected) {
    std::printf("  [UNSUPPORTED-VERIFIED] (%s, %s) layout=%d\n", fmt_name(cell.w13), fmt_name(cell.w2),
                int(cell.layout));
    return;
  }
  kmoe::validate(cfg, expert, sshape);
  if (cfg.block_scaled_mma && cell.w13 == MoeFmt::nvfp4 && cell.w2 == MoeFmt::nvfp4 &&
      cell.layout == sw::GateUpLayout::interleaved) {
    require(up_path == kmoe::MoePath::nvfp4_120a && dn_path == kmoe::MoePath::nvfp4_120a,
            "sm_120a interleaved NVFP4 MoE must dispatch native nvfp4_120a for both up and down");
  }
  if (cfg.block_scaled_mma && cell.w13 == MoeFmt::mxfp4 && cell.w2 == MoeFmt::mxfp4) {
    require(up_path == kmoe::MoePath::mxfp4_120a && dn_path == kmoe::MoePath::mxfp4_120a,
            "sm_120a MXFP4 MoE must dispatch native mxfp4_120a for both up and down");
  }

  const std::vector<int> s_list =
      (cell.s_tier == 4)
          ? std::vector<int>{1, 17, 31, 65, 129, 513}
          : ((cell.s_tier == 2)
                 ? std::vector<int>{1, 17, 31, 65, 129}
                 : ((cell.s_tier == 1) ? std::vector<int>{1, 17, 33}
                                       : ((cell.s_tier == 3) ? std::vector<int>{17, 33} : std::vector<int>{17})));
  const double tol = std::max(fmt_tol(cell.w13), fmt_tol(cell.w2));
  const int convrot_gs = (cell.w13 == MoeFmt::w4a8_convrot) ? 256 : 0;

  for (int tokens : s_list) {
    const bool uniform_256 = (tokens == 33 || tokens == 65);
    const RouteSetup rt = make_routing(tokens, uniform_256, rng, stream);
    const std::vector<__nv_bfloat16> x_h = make_x_with_extremes(rng, tokens, k_hidden);

    const DeviceArray<__nv_bfloat16> x_d(x_h);
    const DeviceArray<std::int32_t> idx_d(rt.idx);
    const DeviceArray<float> wts_d(rt.wts);

    const int max_t = smoe::tiles_capacity(tokens, sshape);
    auto counts_d = DeviceArray<std::int32_t>::zeroed(k_experts);
    auto tiles_n_d = DeviceArray<std::int32_t>::zeroed(1);
    auto tiles_d = DeviceArray<smoe::TileArgs>::uninit(static_cast<std::size_t>(max_t));
    auto pair_tok_d = DeviceArray<std::int32_t>::uninit(sz(tokens, k_topk));
    auto pair_dst_d = DeviceArray<std::int32_t>::uninit(sz(tokens, k_topk));

    smoe::RouteWork work{};
    work.counts = counts_d.get();
    work.tiles_n = tiles_n_d.get();
    work.tiles = tiles_d.get();
    work.pair_token = pair_tok_d.get();
    work.pair_dst = pair_dst_d.get();
    work.max_tiles = max_t;
    work.tile_rows = smoe::tile_rows(tokens);
    work.shape = sshape;

    auto act_d = DeviceArray<__nv_bfloat16>::guarded(sz(tokens * k_topk, k_inter));
    auto down_d = DeviceArray<__nv_bfloat16>::guarded(sz(tokens * k_topk, k_hidden));
    auto out_d = DeviceArray<__nv_bfloat16>::guarded(sz(tokens, k_hidden));

    const std::size_t up_ws_b = kmoe::all_quant_up_workspace_bytes(cfg, expert, sshape, tokens);
    const std::size_t dn_ws_b = kmoe::all_quant_down_workspace_bytes(cfg, expert, sshape, tokens);
    auto up_ws = DeviceArray<std::byte>::uninit(std::max<std::size_t>(up_ws_b, 16u));
    auto dn_ws = DeviceArray<std::byte>::uninit(std::max<std::size_t>(dn_ws_b, 16u));

    auto run_moe = [&] {
      smoe::route(idx_d.get(), tokens, work, stream);
      kmoe::wgemm_up_all_quant(cfg, expert, x_d.get(), tokens, work, act_d.get(), up_ws.get(), up_ws_b, stream);
      kmoe::wgemm_down_all_quant(cfg, expert, act_d.get(), tokens, work, down_d.get(), dn_ws.get(), dn_ws_b, stream);
      smoe::combine(reinterpret_cast<const std::uint16_t*>(down_d.get()), wts_d.get(), tokens,
                    reinterpret_cast<std::uint16_t*>(out_d.get()), stream, sshape);
    };

    act_d.poison_nan(stream);
    down_d.poison_nan(stream);
    out_d.poison_nan(stream);
    run_moe();
    gpu::sync_download(stream);
    act_d.check_guards("moe_act");
    down_d.check_guards("moe_down");
    out_d.check_guards("moe_out");

    const std::vector<__nv_bfloat16> got = out_d.download();
    for (__nv_bfloat16 v : got) require(std::isfinite(__bfloat162float(v)), "moe output finite");

    std::vector<int> sample_toks;
    if (tokens <= 17) {
      for (int i = 0; i < tokens; ++i) sample_toks.push_back(i);
    } else {
      const int cand[] = {0, 1, 7, 16, tokens / 2, tokens - 2, tokens - 1};
      for (int t : cand) {
        if (t < tokens && std::find(sample_toks.begin(), sample_toks.end(), t) == sample_toks.end()) {
          sample_toks.push_back(t);
        }
      }
    }

    const bool is_w4a8 = (cell.w13 == MoeFmt::w4a8_convrot && cell.w2 == MoeFmt::w4a8_convrot);
    const ActQuantMode up_aq = act_quant_of(up_path);
    const ActQuantMode dn_aq = act_quant_of(dn_path);
    const bool has_fp4_act = (up_aq == ActQuantMode::nvfp4 || dn_aq == ActQuantMode::nvfp4 ||
                              up_aq == ActQuantMode::mxfp4 || dn_aq == ActQuantMode::mxfp4);
    if (has_fp4_act) {
      const std::vector<__nv_bfloat16> act_got = act_d.download();
      const std::vector<std::int32_t> pt_h = pair_tok_d.download();
      const std::vector<std::int32_t> pd_h = pair_dst_d.download();
      const StagedMoeErr staged =
          fp64_moe_staged_oracle(x_h, act_got, got, rt.idx, rt.wts, pt_h, pd_h, tokens, k_hidden, k_inter, k_topk,
                                 k_unique_templates, w13.dequant_templates, w2.dequant_templates, cell.layout,
                                 sample_toks, up_aq, dn_aq);
      const double err_unquant = check_sampled_moe_rel_l2(got, x_h, rt.idx, rt.wts, w13.dequant_templates,
                                                          w2.dequant_templates, cell.layout, convrot_gs, sample_toks);
      const double max_stage = std::max(staged.up_rel_l2, staged.down_rel_l2);
      constexpr double k_staged_fp4_tol = 5e-3;
      const double unquant_tol = (up_aq == ActQuantMode::mxfp4 || dn_aq == ActQuantMode::mxfp4) ? 0.28 : 0.15;
      const bool ok = (max_stage <= k_staged_fp4_tol && err_unquant <= unquant_tol);
      std::printf(
          "  [%s] moe (%-12s, %-12s) layout=%d up=%d dn=%d S=%3d (%s) up_rel_l2=%.6f dn_rel_l2=%.6f unq=%.4f (tol=%.4f)\n",
          ok ? "PASS" : "FAIL", fmt_name(cell.w13), fmt_name(cell.w2), int(cell.layout), int(up_path), int(dn_path),
          tokens, uniform_256 ? "all256" : "hot8  ", staged.up_rel_l2, staged.down_rel_l2, err_unquant,
          k_staged_fp4_tol);
      require(max_stage <= k_staged_fp4_tol,
              std::string("MoE staged FP4 oracle failed (") + fmt_name(cell.w13) + ", " + fmt_name(cell.w2) +
                  ") S=" + std::to_string(tokens) + " up_rel_l2=" + std::to_string(staged.up_rel_l2) +
                  " dn_rel_l2=" + std::to_string(staged.down_rel_l2));
      require(err_unquant <= unquant_tol,
              "FP4 W4A4 unquantized-act drift S=" + std::to_string(tokens) + " rel_l2=" + std::to_string(err_unquant));
    } else {
      const double err = check_sampled_moe_rel_l2(got, x_h, rt.idx, rt.wts, w13.dequant_templates,
                                                  w2.dequant_templates, cell.layout, convrot_gs, sample_toks,
                                                  false, false, false, up_aq, dn_aq);
      std::printf("  [%s] moe (%-12s, %-12s) layout=%d up=%d dn=%d S=%3d (%s) rel_l2=%.6f (tol=%.4f)\n",
                  err <= tol ? "PASS" : "FAIL", fmt_name(cell.w13), fmt_name(cell.w2), int(cell.layout), int(up_path),
                  int(dn_path), tokens, uniform_256 ? "all256" : "hot8  ", err, tol);
      require(err <= tol, std::string("MoE oracle failed (") + fmt_name(cell.w13) + ", " + fmt_name(cell.w2) +
                              ") S=" + std::to_string(tokens) + " rel_l2=" + std::to_string(err));
    }
    if (is_w4a8) {
      const double err_fp64 = check_sampled_moe_rel_l2(got, x_h, rt.idx, rt.wts, w13.dequant_templates,
                                                       w2.dequant_templates, cell.layout, convrot_gs, sample_toks);
      require(err_fp64 <= 1.5e-2,
              "W4A8 unquantized-act drift S=" + std::to_string(tokens) + " rel_l2=" + std::to_string(err_fp64));
      if (tokens == 513) {
        require(work.tile_rows == 128, "S=513 must exercise tr=128 (kTm=64 fast path)");
        const std::size_t q_up_b = kmoe::asym_w4a8_up_act_workspace_bytes(sshape, tokens);
        const std::size_t q_dn_b = kmoe::asym_w4a8_down_act_workspace_bytes(sshape, tokens);
        auto* w13_u = reinterpret_cast<std::int8_t*>(up_ws.get() + q_up_b);
        auto* w2_u = reinterpret_cast<std::int8_t*>(dn_ws.get() + q_dn_b);
        auto out_pre = DeviceArray<__nv_bfloat16>::guarded(sz(tokens, k_hidden));
        act_d.poison_nan(stream);
        down_d.poison_nan(stream);
        out_pre.poison_nan(stream);
        up_ws.poison(0xCD, stream);
        dn_ws.poison(0xCD, stream);
        kmoe::unpack_up_asym_w4a8(expert.asym, sshape, w13_u, stream);
        kmoe::unpack_down_asym_w4a8(expert.asym, sshape, w2_u, stream);
        smoe::route(idx_d.get(), tokens, work, stream);
        kmoe::wgemm_up_asym_w4a8_preunpacked(expert.asym, w13_u, x_d.get(), tokens, work, act_d.get(), up_ws.get(),
                                            q_up_b, stream);
        kmoe::wgemm_down_asym_w4a8_preunpacked(expert.asym, w2_u, act_d.get(), tokens, work, down_d.get(), dn_ws.get(),
                                              q_dn_b, stream);
        smoe::combine(reinterpret_cast<const std::uint16_t*>(down_d.get()), wts_d.get(), tokens,
                      reinterpret_cast<std::uint16_t*>(out_pre.get()), stream, sshape);
        gpu::sync_download(stream);
        out_pre.check_guards("moe_out_preunpacked");
        const std::vector<__nv_bfloat16> got_pre = out_pre.download();
        require(got_pre.size() == got.size() &&
                    std::memcmp(got_pre.data(), got.data(), got.size() * sizeof(__nv_bfloat16)) == 0,
                "W4A8 preunpacked hoisted path must be bit-exact with all_quant path");
      }
    }

    if (cell.test_graph && tokens == 17) {
      verify_graph_capture_parity(stream, run_moe, out_d, [&] {
        act_d.poison_nan(stream);
        down_d.poison_nan(stream);
        up_ws.poison(0xCD, stream);
        dn_ws.poison(0xCD, stream);
      });
    }

    if (cell.test_mutations && tokens == 17) {
      const double swap_err = check_sampled_moe_rel_l2(got, x_h, rt.idx, rt.wts, w13.dequant_templates,
                                                       w2.dequant_templates, cell.layout, convrot_gs, sample_toks,
                                                       true, false, false);
      const double no_u1_err = check_sampled_moe_rel_l2(got, x_h, rt.idx, rt.wts, w13.dequant_templates,
                                                        w2.dequant_templates, cell.layout, convrot_gs, sample_toks,
                                                        false, true, false);
      const double no_clamp_err = check_sampled_moe_rel_l2(got, x_h, rt.idx, rt.wts, w13.dequant_templates,
                                                           w2.dequant_templates, cell.layout, convrot_gs, sample_toks,
                                                           false, false, true);
      require(swap_err > 0.2,
              "mutation kill-proof: swap gate/up must diverge (rel_l2=" + std::to_string(swap_err) + ")");
      require(no_u1_err > 0.1,
              "mutation kill-proof: drop u+1 must diverge (rel_l2=" + std::to_string(no_u1_err) + ")");
      require(no_clamp_err > 0.1,
              "mutation kill-proof: drop +/-7 clamp must diverge (rel_l2=" + std::to_string(no_clamp_err) + ")");
    }
  }

  // Asymmetric format mutation kill-proof: forcing w2 to use w13's format on (NVFP4, INT8) must diverge.
  if (cell.w13 == MoeFmt::nvfp4 && cell.w2 == MoeFmt::int8) {
    kmoe::AllQuantExpert wrong_ex = expert;
    wrong_ex.seppia.w2_format = sw::QuantFormat::nvfp4;
    wrong_ex.seppia.w2_scale = w13.scales.get();
    wrong_ex.seppia.w2_factor = w13.factor.get();
    const RouteSetup rt = make_routing(17, false, rng, stream);
    const auto x_h = make_x_with_extremes(rng, 17, k_hidden);
    const DeviceArray<__nv_bfloat16> x_d(x_h);
    const DeviceArray<std::int32_t> idx_d(rt.idx);
    const DeviceArray<float> wts_d(rt.wts);
    const int max_t = smoe::tiles_capacity(17, sshape);
    auto counts_d = DeviceArray<std::int32_t>::zeroed(k_experts);
    auto tiles_n_d = DeviceArray<std::int32_t>::zeroed(1);
    auto tiles_d = DeviceArray<smoe::TileArgs>::uninit(static_cast<std::size_t>(max_t));
    auto pair_tok_d = DeviceArray<std::int32_t>::uninit(sz(17, k_topk));
    auto pair_dst_d = DeviceArray<std::int32_t>::uninit(sz(17, k_topk));
    smoe::RouteWork work{counts_d.get(), tiles_n_d.get(), tiles_d.get(), pair_tok_d.get(), pair_dst_d.get(),
                         max_t, smoe::tile_rows(17), sshape};
    auto act_d = DeviceArray<__nv_bfloat16>::uninit(sz(17 * k_topk, k_inter));
    auto down_d = DeviceArray<__nv_bfloat16>::uninit(sz(17 * k_topk, k_hidden));
    auto out_d = DeviceArray<__nv_bfloat16>::guarded(sz(17, k_hidden));
    const std::size_t up_ws_b = kmoe::all_quant_up_workspace_bytes(cfg, wrong_ex, sshape, 17);
    const std::size_t dn_ws_b = kmoe::all_quant_down_workspace_bytes(cfg, wrong_ex, sshape, 17);
    auto up_ws = DeviceArray<std::byte>::uninit(std::max<std::size_t>(up_ws_b, 16u));
    auto dn_ws = DeviceArray<std::byte>::uninit(std::max<std::size_t>(dn_ws_b, 16u));
    smoe::route(idx_d.get(), 17, work, stream);
    kmoe::wgemm_up_all_quant(cfg, wrong_ex, x_d.get(), 17, work, act_d.get(), up_ws.get(), up_ws_b, stream);
    kmoe::wgemm_down_all_quant(cfg, wrong_ex, act_d.get(), 17, work, down_d.get(), dn_ws.get(), dn_ws_b, stream);
    smoe::combine(reinterpret_cast<const std::uint16_t*>(down_d.get()), wts_d.get(), 17,
                  reinterpret_cast<std::uint16_t*>(out_d.get()), stream, sshape);
    gpu::sync_download(stream);
    std::vector<int> all_17(17);
    for (int i = 0; i < 17; ++i) all_17[static_cast<std::size_t>(i)] = i;
    const double wrong_err = check_sampled_moe_rel_l2(out_d.download(), x_h, rt.idx, rt.wts, w13.dequant_templates,
                                                      w2.dequant_templates, cell.layout, 0, all_17);
    require(wrong_err > 0.5,
            "mutation kill-proof: forcing w2_format=w13_format must diverge (rel_l2=" + std::to_string(wrong_err) +
                ")");
  }
}

void test_all_quant_moe_matrix(const tela::gpu::Facts& facts, const smoe::LaunchConfig& cfg, Rng& rng,
                               cudaStream_t stream) {
  const MoeCell cells[] = {
      // Symmetric cells
      {MoeFmt::bf16, MoeFmt::bf16, sw::GateUpLayout::split, 2, true, true},
      {MoeFmt::fp8, MoeFmt::fp8, sw::GateUpLayout::split, 0, false, false},
      {MoeFmt::int8, MoeFmt::int8, sw::GateUpLayout::split, 0, false, false},
      {MoeFmt::nvfp4, MoeFmt::nvfp4, sw::GateUpLayout::split, 1, false, false},
      {MoeFmt::nvfp4, MoeFmt::nvfp4, sw::GateUpLayout::interleaved, 1, true, false},
      {MoeFmt::mxfp4, MoeFmt::mxfp4, sw::GateUpLayout::split, 0, false, false},
      {MoeFmt::q4_k, MoeFmt::q4_k, sw::GateUpLayout::split, 3, false, false},
      {MoeFmt::q2_k, MoeFmt::q2_k, sw::GateUpLayout::split, 0, false, false},
      {MoeFmt::iq2_s, MoeFmt::iq2_s, sw::GateUpLayout::split, 0, false, false},
      {MoeFmt::w4a8_convrot, MoeFmt::w4a8_convrot, sw::GateUpLayout::split, 4, true, true},
      // Asymmetric (w13_format, w2_format) cells
      {MoeFmt::exl3_2b, MoeFmt::exl3_3b, sw::GateUpLayout::split, 4, true, false, true},
      {MoeFmt::exl3_2b, MoeFmt::exl3_3b, sw::GateUpLayout::split, 1, true, false, false},
      {MoeFmt::exl3_2b, MoeFmt::exl3_4b, sw::GateUpLayout::split, 0, false, false, true},
      {MoeFmt::exl3_3b, MoeFmt::exl3_4b, sw::GateUpLayout::split, 0, false, false, false},
      {MoeFmt::nvfp4, MoeFmt::int8, sw::GateUpLayout::split, 0, false, false},
      {MoeFmt::q4_k, MoeFmt::bf16, sw::GateUpLayout::split, 0, false, false},
      {MoeFmt::mxfp4, MoeFmt::fp8, sw::GateUpLayout::split, 0, false, false},
  };

  for (const MoeCell& cell : cells) {
    run_moe_cell(facts, cfg, cell, rng, stream);
  }
}

}  // namespace

int main() {
  return run_gpu("magi2_moe_swiglu7_allquant_oracle", [] {
    auto stream = gpu::Stream::create();
    const tela::gpu::Facts facts = gpu::read(0);
    const smoe::LaunchConfig cfg = to_moe_config(facts);
    Rng rng(0x50E57167ULL);
    test_router_topk_and_validate(cfg, rng, stream);
    test_all_quant_moe_matrix(facts, cfg, rng, stream);
    // Steady-state VramScope verifying zero VRAM/pinned leaks across routing & validation after one-time init.
    VramScope vram;
    test_router_topk_and_validate(cfg, rng, stream);
    stream.reset();
    vram.check_clean("magi2_moe_swiglu7_allquant_oracle");
    cuda::memory_ledger().verify();
    require(cuda::memory_ledger().snapshot().healthy, "memory ledger healthy");
  });
}
