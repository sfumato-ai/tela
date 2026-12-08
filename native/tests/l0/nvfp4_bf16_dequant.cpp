#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/linear/nvfp4_format.h"
#include "models/qwen3vl/qwen3vl.h"
#include "nn/ctx.h"
#include "nvfp4_oracle.h"
#include "test_gpu_utils.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace h3;
using check::require;
namespace fs = std::filesystem;
namespace te = h3::text_encoder;
namespace nv = h3::linear::nvfp4;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

struct TempDir {
  fs::path path;
  explicit TempDir(const char* name) : path(fs::temp_directory_path() / name) {
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

std::uint8_t swap_nibbles_byte(std::uint8_t b) {
  return static_cast<std::uint8_t>((b >> 4) | ((b & 0xFu) << 4));
}

std::vector<std::uint8_t> swizzle_32_4_4_host(const std::uint8_t* linear, int rows, int cols) {
  const int blocks = cols / nv::k_block_elems;
  const int k64 = cols / nv::k_mma_k;
  const int row_blocks = (rows + 127) / 128;
  std::vector<std::uint8_t> out(std::size_t(row_blocks) * k64 * 512, 0u);
  for (int rb = 0; rb < row_blocks; ++rb) {
    const int r_base = rb * 128;
    for (int k4 = 0; k4 < k64; ++k4) {
      std::uint8_t* tile = out.data() + (std::size_t(rb) * k64 + k4) * 512;
      for (int r32 = 0; r32 < 32; ++r32) {
        for (int g = 0; g < 4; ++g) {
          const int r = r_base + g * 32 + r32;
          for (int j = 0; j < 4; ++j) {
            tile[r32 * 16 + g * 4 + j] = (r < rows) ? linear[std::size_t(r) * blocks + k4 * 4 + j] : 0u;
          }
        }
      }
    }
  }
  return out;
}

double cosine_sim(const std::vector<double>& a, const std::vector<double>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

void test_dequant_bf16_fp64_oracle() {
  Rng rng(20260417ull);
  struct Case {
    int rows, cols, hadamard;
    bool smoothed, zero_pre;
  };
  const Case cases[] = {
      {128, 256, 0, false, false},
      {130, 192, 0, false, false},
      {128, 256, 16, false, false},
      {130, 256, 0, true, false},
      {128, 256, 0, true, true},
      {128, 256, 16, true, false},
  };

  for (const Case& tc : cases) {
    const auto w_src = test_gpu::rand_uniform_f32(rng, sz(tc.rows, tc.cols), 1.5);
    std::vector<std::uint8_t> codes(sz(tc.rows, tc.cols / 2));
    std::vector<std::uint8_t> linear_sf(sz(tc.rows, tc.cols / nv::k_block_elems));
    float s2 = 0.0f;
    nv::quantize_host(w_src.data(), tc.rows, tc.cols, codes.data(), linear_sf.data(), &s2, tc.hadamard == 16, true);

    std::vector<std::uint8_t> packed_sf(sz(nv::scale_k64_count(tc.cols), nv::scale_row_stride(tc.rows)) * 4u);
    nv::pack_scales_host(linear_sf.data(), packed_sf.data(), tc.rows, tc.cols);

    std::vector<float> ref_f32(sz(tc.rows, tc.cols));
    nv::dequantize_host(codes.data(), linear_sf.data(), s2, tc.rows, tc.cols, ref_f32.data(), tc.hadamard == 16);

    std::vector<__nv_bfloat16> smooth_bf16(sz(tc.cols));
    if (tc.smoothed) {
      std::vector<__nv_bfloat16> pre_bf16(sz(tc.cols));
      for (int c = 0; c < tc.cols; ++c) {
        const float p = (tc.zero_pre && (c % 17 == 0)) ? 0.0f : float(0.25 + 3.5 * rng.uniform());
        pre_bf16[sz(c)] = te::detail::f32_to_bf16(p);
      }
      te::detail::invert_pre_quant_scale(pre_bf16.data(), smooth_bf16.data(), tc.cols);
    }

    DeviceBuf<std::uint8_t> d_codes(codes);
    DeviceBuf<std::uint8_t> d_sf(packed_sf);
    DeviceBuf<float> d_s2(std::vector<float>{s2});
    DeviceBuf<__nv_bfloat16> d_smooth(tc.smoothed ? smooth_bf16 : std::vector<__nv_bfloat16>{});
    DeviceBuf<__nv_bfloat16> d_out(sz(tc.rows, tc.cols));

    linear::Weight w{.codes = d_codes.ptr,
                     .scale = d_s2.ptr,
                     .rows = tc.rows,
                     .cols = tc.cols,
                     .smooth_scale = tc.smoothed ? d_smooth.ptr : nullptr,
                     .group_size = nv::k_block_elems,
                     .block_scale = d_sf.ptr,
                     .hadamard = tc.hadamard};
    nv::dequantize_weight(w, d_out.ptr, 0, true);
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto got = d_out.download();
    int max_ulp = 0;
    double max_abs = 0.0;
    for (int r = 0; r < tc.rows; ++r) {
      for (int c = 0; c < tc.cols; ++c) {
        const std::size_t idx = sz(r, tc.cols) + sz(c);
        double want_f64 = double(ref_f32[idx]);
        if (tc.smoothed) want_f64 /= double(te::detail::bf16_to_f32(smooth_bf16[sz(c)]));
        const __nv_bfloat16 want_bf = te::detail::f32_to_bf16(float(want_f64));
        const float got_f = te::detail::bf16_to_f32(got[idx]);
        require(std::isfinite(got_f), "dequantize_weight(bf16) emitted non-finite value");
        const float want_f = te::detail::bf16_to_f32(want_bf);
        auto ordered = [](std::uint16_t bits) -> std::int32_t {
          return (bits & 0x8000u) ? -std::int32_t(bits & 0x7FFFu) : std::int32_t(bits);
        };
        const double abs_vs_f64 = std::fabs(double(got_f) - want_f64);
        const int ulp =
            (abs_vs_f64 < 1e-5)
                ? 0
                : std::abs(ordered(static_cast<__nv_bfloat16_raw>(got[idx]).x) -
                           ordered(static_cast<__nv_bfloat16_raw>(want_bf).x));
        max_ulp = std::max(max_ulp, ulp);
        max_abs = std::max(max_abs, std::fabs(double(got_f) - double(want_f)));
        if (tc.zero_pre && (c % 17 == 0)) require(got_f == 0.0f, "zero pre_quant_scale must dequantize to 0.0");
      }
    }
    std::printf("  [PASS] dequant_bf16_oracle (%dx%d h=%d sm=%d z=%d): max_ulp=%d max_abs_vs_bf16=%.3e\n", tc.rows,
                tc.cols, tc.hadamard, int(tc.smoothed), int(tc.zero_pre), max_ulp, max_abs);
    require(max_ulp <= 1, "dequantize_weight(bf16) exceeded 1 BF16 ULP vs FP64 oracle");
  }
}

void test_comfy_awq_dequant_gemm_fp64() {
  Rng rng(20260418ull);
  constexpr int m = 37;
  constexpr int rows_a = 128, rows_b = 128, n = rows_a + rows_b;
  constexpr int k = 512;

  const auto wa_src = test_gpu::rand_uniform_f32(rng, sz(rows_a, k), 0.35);
  const auto wb_src = test_gpu::rand_uniform_f32(rng, sz(rows_b, k), 0.20);
  std::vector<std::uint8_t> ca(sz(rows_a, k / 2)), cb(sz(rows_b, k / 2));
  std::vector<std::uint8_t> sa(sz(rows_a, k / nv::k_block_elems)), sb(sz(rows_b, k / nv::k_block_elems));
  float s2a = 0.0f, s2b = 0.0f;
  nv::quantize_host(wa_src.data(), rows_a, k, ca.data(), sa.data(), &s2a, false, true);
  nv::quantize_host(wb_src.data(), rows_b, k, cb.data(), sb.data(), &s2b, false, true);

  std::vector<std::uint8_t> ca_comfy(ca.size()), cb_comfy(cb.size());
  for (std::size_t i = 0; i < ca.size(); ++i) ca_comfy[i] = swap_nibbles_byte(ca[i]);
  for (std::size_t i = 0; i < cb.size(); ++i) cb_comfy[i] = swap_nibbles_byte(cb[i]);
  const auto sa_swiz = swizzle_32_4_4_host(sa.data(), rows_a, k);
  const auto sb_swiz = swizzle_32_4_4_host(sb.data(), rows_b, k);

  std::vector<__nv_bfloat16> pre_bf(sz(k)), smooth_bf(sz(k));
  for (int c = 0; c < k; ++c) pre_bf[sz(c)] = te::detail::f32_to_bf16(float(0.5 + 1.5 * rng.uniform()));
  te::detail::invert_pre_quant_scale(pre_bf.data(), smooth_bf.data(), k);

  const float s2_common = std::max(s2a, s2b);
  std::vector<std::uint8_t> codes_fused(sz(n, k / 2));
  te::detail::swap_fp4_nibbles(ca_comfy.data(), codes_fused.data(), ca_comfy.size());
  te::detail::swap_fp4_nibbles(cb_comfy.data(), codes_fused.data() + ca_comfy.size(), cb_comfy.size());

  std::vector<std::uint32_t> packed_sf(sz(k / nv::k_mma_k, n), 0u);
  te::detail::repack_swizzled_nvfp4_scales(sa_swiz.data(), packed_sf.data(), rows_a, k, 0, n, s2a / s2_common);
  te::detail::repack_swizzled_nvfp4_scales(sb_swiz.data(), packed_sf.data(), rows_b, k, rows_a, n, s2b / s2_common);

  std::vector<std::uint8_t> unpacked_sf(sz(n, k / nv::k_block_elems));
  nv::unpack_scales_host(reinterpret_cast<const std::uint8_t*>(packed_sf.data()), unpacked_sf.data(), n, k);
  std::vector<float> w_deq(sz(n, k));
  nv::dequantize_host(codes_fused.data(), unpacked_sf.data(), s2_common, n, k, w_deq.data(), false);

  std::vector<__nv_bfloat16> x_host(sz(m, k));
  for (std::size_t i = 0; i < x_host.size(); ++i)
    x_host[i] = te::detail::f32_to_bf16(float((rng.uniform() * 2.0 - 1.0) * 0.25));

  std::vector<double> y_ref_f64(sz(m, n), 0.0), y_ref_bf_f64(sz(m, n), 0.0);
  for (int mi = 0; mi < m; ++mi) {
    for (int ni = 0; ni < n; ++ni) {
      double acc_f64 = 0.0, acc_bf = 0.0;
      for (int ci = 0; ci < k; ++ci) {
        const double xv = double(te::detail::bf16_to_f32(x_host[sz(mi, k) + sz(ci)]));
        const double wv = double(w_deq[sz(ni, k) + sz(ci)]) / double(te::detail::bf16_to_f32(smooth_bf[sz(ci)]));
        const double wv_bf = double(te::detail::bf16_to_f32(te::detail::f32_to_bf16(float(wv))));
        acc_f64 += xv * wv;
        acc_bf += xv * wv_bf;
      }
      y_ref_f64[sz(mi, n) + sz(ni)] = acc_f64;
      y_ref_bf_f64[sz(mi, n) + sz(ni)] = double(te::detail::bf16_to_f32(te::detail::f32_to_bf16(float(acc_bf))));
    }
  }

  DeviceBuf<std::uint8_t> d_codes(codes_fused);
  DeviceBuf<std::uint32_t> d_sf(packed_sf);
  DeviceBuf<float> d_s2(std::vector<float>{s2_common});
  DeviceBuf<__nv_bfloat16> d_smooth(smooth_bf);
  DeviceBuf<__nv_bfloat16> d_w_bf16(sz(n, k));
  DeviceBuf<__nv_bfloat16> d_x(x_host);
  DeviceBuf<__nv_bfloat16> d_y(sz(m, n));

  const linear::Weight w_nv{.codes = d_codes.ptr,
                            .scale = d_s2.ptr,
                            .rows = n,
                            .cols = k,
                            .smooth_scale = d_smooth.ptr,
                            .group_size = nv::k_block_elems,
                            .block_scale = reinterpret_cast<const std::uint8_t*>(d_sf.ptr),
                            .hadamard = 0};
  nv::dequantize_weight(w_nv, d_w_bf16.ptr, 0, true);
  linear::bf16::multiply({d_x.ptr, nullptr, m, k}, {.codes = d_w_bf16.ptr, .rows = n, .cols = k}, d_y.ptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  const auto y_gpu = d_y.download();
  std::vector<double> y_got(sz(m, n));
  double diff_sq_bf = 0.0, ref_sq_bf = 0.0, max_abs_bf = 0.0;
  for (std::size_t i = 0; i < y_got.size(); ++i) {
    y_got[i] = double(te::detail::bf16_to_f32(y_gpu[i]));
    const double d = y_got[i] - y_ref_bf_f64[i];
    diff_sq_bf += d * d;
    ref_sq_bf += y_ref_bf_f64[i] * y_ref_bf_f64[i];
    max_abs_bf = std::max(max_abs_bf, std::fabs(d));
  }
  const double rel_l2_bf = std::sqrt(diff_sq_bf / std::max(ref_sq_bf, 1e-30));
  const double cos_f64 = cosine_sim(y_got, y_ref_f64);
  std::printf("  [PASS] comfy_awq_dequant_gemm (%dx%dx%d): rel_l2_vs_bf16_fp64=%.4e max_abs_vs_bf16_fp64=%.4e cos_vs_fp64=%.6f\n",
              m, n, k, rel_l2_bf, max_abs_bf, cos_f64);
  require(rel_l2_bf < 1e-3 && max_abs_bf < 1e-3, "ComfyUI NVFP4-AWQ dequant+BF16 GEMM exceeded 1e-3 error vs FP64 oracle");
  require(cos_f64 > 0.99999, "ComfyUI NVFP4-AWQ dequant+BF16 GEMM cosine similarity < 0.99999 vs unrounded FP64");
}

void test_comfy_safetensors_e2e() {
  const gpu::Facts facts = gpu::read(0);
  if (facts.has_fp4) {
    std::printf("  [SKIP] comfy_safetensors_e2e BF16 fallback check (Blackwell sm_%d uses native FP4)\n", facts.cc);
    return;
  }

  TempDir dir("tela_test_comfy_nvfp4_e2e");
  const fs::path p_nvfp4 = dir.path / "mini_comfy_nvfp4_awq.safetensors";
  const fs::path p_bf16 = dir.path / "mini_bf16.safetensors";

  constexpr int hidden = 256, q_heads = 4, kv_heads = 2, head_dim = 128, ffn = 512, vocab = 64, layers = 2;
  constexpr int q_dim = q_heads * head_dim, kv_dim = kv_heads * head_dim;
  Rng rng(20260419ull);

  struct OwnedBuf {
    std::vector<std::byte> bytes;
  };
  std::vector<OwnedBuf> nv_bufs, bf_bufs;
  nv_bufs.reserve(128);
  bf_bufs.reserve(128);
  std::vector<std::pair<std::string, TensorView>> nv_views, bf_views;

  auto add_raw = [](std::vector<OwnedBuf>& bufs, std::vector<std::pair<std::string, TensorView>>& views,
                    const std::string& name, Dtype dt, std::vector<std::int64_t> shape, const void* src,
                    std::size_t nbytes) {
    OwnedBuf b;
    b.bytes.resize(nbytes);
    std::memcpy(b.bytes.data(), src, nbytes);
    bufs.push_back(std::move(b));
    const std::byte* ptr = bufs.back().bytes.data();
    views.push_back({name, TensorView{dt, std::move(shape), ptr, nbytes}});
  };

  auto make_bf16_vec = [&](std::size_t n, double scale) {
    std::vector<__nv_bfloat16> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = te::detail::f32_to_bf16(float((rng.uniform() * 2.0 - 1.0) * scale));
    return v;
  };

  const auto embed = make_bf16_vec(sz(vocab, hidden), 0.25);
  add_raw(nv_bufs, nv_views, "model.embed_tokens.weight", Dtype::bf16, {vocab, hidden}, embed.data(),
          embed.size() * sizeof(__nv_bfloat16));
  add_raw(bf_bufs, bf_views, "model.embed_tokens.weight", Dtype::bf16, {vocab, hidden}, embed.data(),
          embed.size() * sizeof(__nv_bfloat16));

  auto emit_proj = [&](const std::string& name, int rows, int cols, bool with_pre_scale) {
    const auto w_src = test_gpu::rand_uniform_f32(rng, sz(rows, cols), 0.15);
    std::vector<std::uint8_t> codes(sz(rows, cols / 2));
    std::vector<std::uint8_t> lin_sf(sz(rows, cols / nv::k_block_elems));
    float s2 = 0.0f;
    nv::quantize_host(w_src.data(), rows, cols, codes.data(), lin_sf.data(), &s2, false, true);

    std::vector<std::uint8_t> comfy_codes(codes.size());
    for (std::size_t i = 0; i < codes.size(); ++i) comfy_codes[i] = swap_nibbles_byte(codes[i]);
    const auto swiz_sf = swizzle_32_4_4_host(lin_sf.data(), rows, cols);

    add_raw(nv_bufs, nv_views, name + ".weight", Dtype::u8, {rows, cols / 2}, comfy_codes.data(), comfy_codes.size());
    add_raw(nv_bufs, nv_views, name + ".weight_scale", Dtype::f8_e4m3, {rows, cols / nv::k_block_elems},
            swiz_sf.data(), swiz_sf.size());
    add_raw(nv_bufs, nv_views, name + ".weight_scale_2", Dtype::f32, {}, &s2, sizeof(float));

    std::vector<float> deq(sz(rows, cols));
    nv::dequantize_host(codes.data(), lin_sf.data(), s2, rows, cols, deq.data(), false);
    std::vector<__nv_bfloat16> bf_w(sz(rows, cols));
    if (with_pre_scale) {
      std::vector<__nv_bfloat16> pre(sz(cols)), smooth(sz(cols));
      for (int c = 0; c < cols; ++c) pre[sz(c)] = te::detail::f32_to_bf16(float(0.6 + 1.2 * rng.uniform()));
      add_raw(nv_bufs, nv_views, name + ".pre_quant_scale", Dtype::bf16, {cols}, pre.data(),
              pre.size() * sizeof(__nv_bfloat16));
      te::detail::invert_pre_quant_scale(pre.data(), smooth.data(), cols);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          bf_w[sz(r, cols) + sz(c)] =
              te::detail::f32_to_bf16(deq[sz(r, cols) + sz(c)] / te::detail::bf16_to_f32(smooth[sz(c)]));
        }
      }
    } else {
      for (std::size_t i = 0; i < deq.size(); ++i) bf_w[i] = te::detail::f32_to_bf16(deq[i]);
    }
    add_raw(bf_bufs, bf_views, name + ".weight", Dtype::bf16, {rows, cols}, bf_w.data(),
            bf_w.size() * sizeof(__nv_bfloat16));
  };

  for (int l = 0; l < layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    for (const auto& [suf, dim] : std::vector<std::pair<std::string, int>>{
             {"input_layernorm.weight", hidden},
             {"post_attention_layernorm.weight", hidden},
             {"self_attn.q_norm.weight", head_dim},
             {"self_attn.k_norm.weight", head_dim}}) {
      std::vector<__nv_bfloat16> nw(sz(dim), te::detail::f32_to_bf16(1.0f));
      add_raw(nv_bufs, nv_views, p + suf, Dtype::bf16, {dim}, nw.data(), nw.size() * sizeof(__nv_bfloat16));
      add_raw(bf_bufs, bf_views, p + suf, Dtype::bf16, {dim}, nw.data(), nw.size() * sizeof(__nv_bfloat16));
    }
    emit_proj(p + "self_attn.q_proj", q_dim, hidden, false);
    emit_proj(p + "self_attn.k_proj", kv_dim, hidden, false);
    emit_proj(p + "self_attn.v_proj", kv_dim, hidden, false);
    emit_proj(p + "self_attn.o_proj", hidden, q_dim, true);
    emit_proj(p + "mlp.gate_proj", ffn, hidden, false);
    emit_proj(p + "mlp.up_proj", ffn, hidden, false);
    emit_proj(p + "mlp.down_proj", hidden, ffn, true);
  }

  write_safetensors(p_nvfp4, nv_views);
  write_safetensors(p_bf16, bf_views);

  const fs::path tok_dir = check::repo("native/assets/qwen2-tokenizer");
  auto enc_bf = te::open(p_bf16, tok_dir, {.precision = te::WeightPrecision::bf16, .load_vision = false});
  const std::vector<std::int32_t> ids = {1, 5, 12, 3, 27, 41, 8, 19, 33, 60, 2, 14};
  const te::TokenBatch batch{.ids = ids, .apply_final_norm = false};
  const auto out_bf = te::encode(*enc_bf, batch, 0);

  for (const bool allow_pin : {true, false}) {
    auto enc_nv = te::open(p_nvfp4, tok_dir,
                           {.precision = te::WeightPrecision::nvfp4, .allow_pin = allow_pin, .load_vision = false});
    const auto out_nv = te::encode(*enc_nv, batch, 0);
    require(out_nv.size() == out_bf.size() && !out_nv.empty(), "e2e output size mismatch");

    std::vector<double> a(out_nv.size()), b(out_bf.size());
    double max_abs = 0.0, ref_max = 0.0;
    for (std::size_t i = 0; i < out_nv.size(); ++i) {
      a[i] = double(te::detail::bf16_to_f32(out_nv[i]));
      b[i] = double(te::detail::bf16_to_f32(out_bf[i]));
      max_abs = std::max(max_abs, std::fabs(a[i] - b[i]));
      ref_max = std::max(ref_max, std::fabs(b[i]));
    }
    const double rel_max = max_abs / std::max(ref_max, 1e-12);
    const double cos = cosine_sim(a, b);
    std::printf("  [PASS] comfy_safetensors_e2e (2L sm_%d pin=%d): max_abs=%.4e rel_max=%.4e cos=%.6f\n", facts.cc,
                int(allow_pin), max_abs, rel_max, cos);
    require(max_abs < 1e-3 && cos > 0.99999, "ComfyUI NVFP4-AWQ e2e encode diverged from BF16 twin");
  }
}

void run_bench() {
  struct Shape {
    const char* name;
    int m, n, k;
    bool smooth;
  };
  constexpr int m = 256;
  const Shape shapes[] = {
      {"qkv", m, 10240, 5120, false},
      {"o", m, 5120, 8192, true},
      {"gate_up", m, 51200, 5120, false},
      {"down", m, 5120, 25600, true},
  };
  double total_deq_ms = 0.0, total_gemm_ms = 0.0;
  for (const Shape& s : shapes) {
    DeviceBuf<std::uint8_t> d_codes(sz(s.n, s.k / 2));
    DeviceBuf<std::uint8_t> d_sf(sz(nv::scale_k64_count(s.k), nv::scale_row_stride(s.n)) * 4u);
    DeviceBuf<float> d_s2(std::vector<float>{0.01f});
    DeviceBuf<__nv_bfloat16> d_sm(s.smooth ? std::vector<__nv_bfloat16>(sz(s.k), te::detail::f32_to_bf16(1.0f))
                                           : std::vector<__nv_bfloat16>{});
    DeviceBuf<__nv_bfloat16> d_w_bf16(sz(s.n, s.k));
    DeviceBuf<__nv_bfloat16> d_x(std::vector<__nv_bfloat16>(sz(s.m, s.k), te::detail::f32_to_bf16(0.25f)));
    DeviceBuf<__nv_bfloat16> d_y(sz(s.m, s.n));
    const linear::Weight w_nv{.codes = d_codes.ptr,
                              .scale = d_s2.ptr,
                              .rows = s.n,
                              .cols = s.k,
                              .smooth_scale = s.smooth ? d_sm.ptr : nullptr,
                              .group_size = nv::k_block_elems,
                              .block_scale = d_sf.ptr,
                              .hadamard = 0};
    const linear::Weight w_bf{.codes = d_w_bf16.ptr, .rows = s.n, .cols = s.k};
    const double deq_ms = test_gpu::bench_ms([&] { nv::dequantize_weight(w_nv, d_w_bf16.ptr, 0, true); });
    const double gemm_ms = test_gpu::bench_ms([&] { linear::bf16::multiply({d_x.ptr, nullptr, s.m, s.k}, w_bf, d_y.ptr, 0); });
    total_deq_ms += deq_ms;
    total_gemm_ms += gemm_ms;
    const double bw_gbps = (double(s.n) * s.k * (2.0 + 0.5625)) / (deq_ms * 1e6);
    std::printf("  [bench %-7s] m=%d n=%-5d k=%-5d deq=%.3fms (%.0f GB/s) gemm=%.3fms\n", s.name, s.m, s.n, s.k, deq_ms,
                bw_gbps, gemm_ms);
  }
  std::printf("  [bench 50-layer proj est] deq=%.1fms gemm=%.1fms total=%.1fms\n", total_deq_ms * 50.0,
              total_gemm_ms * 50.0, (total_deq_ms + total_gemm_ms) * 50.0);
}

}

int main(int argc, char** argv) {
  return test_gpu::run("nvfp4_bf16_dequant", [&] {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
      if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    test_dequant_bf16_fp64_oracle();
    test_comfy_awq_dequant_gemm_fp64();
    test_comfy_safetensors_e2e();
    if (bench) run_bench();
  });
}
