#include "check.h"
#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/safetensors.h"
#include "models/common/horizon_basis.h"
#include "models/h3/config.h"
#include "models/h3/step_head.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <vector>

using namespace h3;
namespace fs = std::filesystem;

namespace {

float det_val(std::uint32_t& s, float scale) {
  s = s * 1664525u + 1013904223u;
  return (float(int(s >> 8) - (1 << 23)) / float(1 << 23)) * scale;
}

std::vector<__nv_bfloat16> make_bf16(std::size_t n, std::uint32_t seed, float scale = 0.25f) {
  std::vector<__nv_bfloat16> out(n);
  std::uint32_t s = seed;
  for (std::size_t i = 0; i < n; ++i) out[i] = __float2bfloat16_rn(det_val(s, scale));
  return out;
}

void verify_materialize(int out_dim, int in_dim, int basis_count, int rank, float scale, float base_scale,
                        std::uint32_t seed, cudaStream_t stream, const char* tag) {
  const auto base_h = make_bf16(std::size_t(out_dim) * in_dim, seed + 1);
  const auto a_h = make_bf16(std::size_t(rank) * in_dim, seed + 2);
  const auto b_h = make_bf16(std::size_t(basis_count) * out_dim * rank, seed + 3);
  std::vector<float> c_h(static_cast<std::size_t>(basis_count), 0.f);
  std::uint32_t cs = seed + 4;
  double csum = 0.0;
  for (int k = 0; k < basis_count; ++k) {
    c_h[std::size_t(k)] = std::fabs(det_val(cs, 1.f));
    csum += c_h[std::size_t(k)];
  }
  for (float& v : c_h) v = float(double(v) / csum);

  const std::size_t sc_bytes = basis::scratch_bytes(out_dim, rank, basis_count);
  Arena dev;
  dev.resize(sc_bytes + (std::size_t(base_h.size()) * 2 + a_h.size() + b_h.size()) * sizeof(__nv_bfloat16) + 4096);
  Bump b = Bump::over(dev.at(0), dev.capacity());
  auto* d_base = b.alloc<__nv_bfloat16>(base_h.size(), 256);
  auto* d_out = b.alloc<__nv_bfloat16>(base_h.size(), 256);
  auto* d_a = b.alloc<__nv_bfloat16>(a_h.size(), 256);
  auto* d_b = b.alloc<__nv_bfloat16>(b_h.size(), 256);
  void* d_sc = b.alloc(sc_bytes, 256);

  CUDA_CHECK(cudaMemcpyAsync(d_base, base_h.data(), base_h.size() * 2, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_a, a_h.data(), a_h.size() * 2, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_b, b_h.data(), b_h.size() * 2, cudaMemcpyHostToDevice, stream));

  const basis::Factors f{d_a, d_b, basis_count, out_dim, in_dim, rank, scale};
  basis::materialize(d_base, f, c_h, base_scale, d_out, d_sc, sc_bytes, stream);

  std::vector<__nv_bfloat16> got(base_h.size());
  CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  const std::size_t b_elems = std::size_t(out_dim) * rank;
  std::vector<double> b_eff(b_elems, 0.0);
  for (std::size_t i = 0; i < b_elems; ++i) {
    double acc = 0.0;
    for (int k = 0; k < basis_count; ++k)
      acc += double(c_h[std::size_t(k)]) * double(__bfloat162float(b_h[std::size_t(k) * b_elems + i]));
    b_eff[i] = acc;
  }

  double diff_sq = 0.0, ref_sq = 0.0;
  for (int o = 0; o < out_dim; ++o) {
    for (int j = 0; j < in_dim; ++j) {
      double dot = 0.0;
      if (scale != 0.f) {
        for (int r = 0; r < rank; ++r)
          dot += b_eff[std::size_t(o) * rank + r] * double(__bfloat162float(a_h[std::size_t(r) * in_dim + j]));
      }
      const double want =
          double(base_scale) * double(__bfloat162float(base_h[std::size_t(o) * in_dim + j])) + double(scale) * dot;
      const double g = double(__bfloat162float(got[std::size_t(o) * in_dim + j]));
      diff_sq += (g - want) * (g - want);
      ref_sq += want * want;
    }
  }
  const double rel = std::sqrt(diff_sq / std::max(ref_sq, 1e-12));
  check::require(rel < 5e-3, std::string(tag) + ": rel_l2=" + std::to_string(rel));
}

void test_load_f32_and_select_head(cudaStream_t stream) {
  const check::ScratchDir tmp("basis_head_l0");
  const fs::path f32_path = tmp.dir / "af2_f32_ref2va.safetensors";
  constexpr int k_rank = 8, k_basis = 4;
  std::uint32_t s = 9001u;
  std::vector<float> va(std::size_t(k_rank) * model::hidden), vb(std::size_t(k_basis) * model::video_in * k_rank);
  std::vector<__half> aa(std::size_t(k_rank) * model::hidden), ab(std::size_t(k_basis) * model::audio_in * k_rank);
  for (float& x : va) x = det_val(s, 0.1f);
  for (float& x : vb) x = det_val(s, 0.1f);
  for (__half& x : aa) x = __float2half(det_val(s, 0.1f));
  for (__half& x : ab) x = __float2half(det_val(s, 0.1f));

  const std::vector<std::pair<std::string, TensorView>> views = {
      {"proj_out.basis_proj.lora_A.weight",
       {Dtype::f32, {k_rank, model::hidden}, reinterpret_cast<const std::byte*>(va.data()), va.size() * 4, 0}},
      {"proj_out.basis_proj.lora_B.weight",
       {Dtype::f32, {k_basis * model::video_in, k_rank}, reinterpret_cast<const std::byte*>(vb.data()), vb.size() * 4, 0}},
      {"audio_proj_out.basis_proj.lora_A.weight",
       {Dtype::f16, {k_rank, model::hidden}, reinterpret_cast<const std::byte*>(aa.data()), aa.size() * 2, 0}},
      {"audio_proj_out.basis_proj.lora_B.weight",
       {Dtype::f16, {k_basis * model::audio_in, k_rank}, reinterpret_cast<const std::byte*>(ab.data()), ab.size() * 2, 0}},
  };
  const std::vector<std::pair<std::string, std::string>> meta = {
      {"horizon_basis", "triangular"}, {"horizon_final_step_scale", "0.6"}};
  write_safetensors(f32_path, views, meta);

  const Safetensors st(f32_path);
  Heap heap;
  model::StepHead head{};
  const auto vw = make_bf16(std::size_t(model::video_in) * model::hidden, 51);
  const auto aw = make_bf16(std::size_t(model::audio_in) * model::hidden, 52);
  auto* d_vw = static_cast<__nv_bfloat16*>(heap.alloc(vw.size() * 2, 256));
  auto* d_aw = static_cast<__nv_bfloat16*>(heap.alloc(aw.size() * 2, 256));
  auto* d_vb = static_cast<float*>(heap.alloc(model::video_in * 4, 256));
  auto* d_ab = static_cast<float*>(heap.alloc(model::audio_in * 4, 256));
  CUDA_CHECK(cudaMemcpyAsync(d_vw, vw.data(), vw.size() * 2, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_aw, aw.data(), aw.size() * 2, cudaMemcpyHostToDevice, stream));
  head.video_w = d_vw;
  head.audio_w = d_aw;
  head.video_b = d_vb;
  head.audio_b = d_ab;

  const model::BasisSource src{&st, f32_path, 0.8f};
  model::load_basis_head(src, heap, true, head, true, stream, nullptr);
  check::require(head.kind == model::HeadKind::horizon_basis && head.basis_in_main_heap, "head loaded into main heap");
  check::require(head.dyn_bias_elems() == 0 && head.scratch_bytes() > 0, "horizon_basis allocates 0 bias scratch");

  Arena sc_arena;
  sc_arena.resize(head.dyn_weight_elems() * 2 + head.scratch_bytes() + 4096);
  Bump sb = Bump::over(sc_arena.at(0), sc_arena.capacity());
  model::HeadScratch hs{};
  hs.dyn_w = sb.alloc<__nv_bfloat16>(head.dyn_weight_elems(), 256);
  hs.scratch = sb.alloc(head.scratch_bytes(), 256);
  hs.scratch_bytes = head.scratch_bytes();

  const model::HeadView a_unshifted =
      model::select_head(head, true, {0.9f, 0.5f, 12.f, 12.f}, hs, stream);
  std::vector<__nv_bfloat16> out_unshifted(aw.size());
  CUDA_CHECK(cudaMemcpyAsync(out_unshifted.data(), a_unshifted.weight, aw.size() * 2, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  const model::HeadView a_shifted =
      model::select_head(head, true, {0.9f, 0.5f, 12.f, 3.f}, hs, stream);
  std::vector<__nv_bfloat16> out_shifted(aw.size());
  CUDA_CHECK(cudaMemcpyAsync(out_shifted.data(), a_shifted.weight, aw.size() * 2, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  check::require(a_shifted.bias == head.audio_b, "bias pointer unchanged");
  double max_d = 0.0;
  for (std::size_t i = 0; i < aw.size(); ++i)
    max_d = std::max(max_d, std::abs(double(__bfloat162float(out_unshifted[i])) - double(__bfloat162float(out_shifted[i]))));
  check::require(max_d > 1e-4, "audio shift_to=3 diverges from shift_to=12");

  const auto streams = model::h3_basis_streams(true);
  const basis::ExportData exp = basis::prepare_export(st, f32_path, streams, 0.8f, "model.diffusion_model.");
  const fs::path rt_path = tmp.dir / "rt_export.safetensors";
  SafetensorsStreamWriter writer(rt_path, exp.specs, exp.metadata);
  for (const auto& p : exp.payloads) writer.write_host(p.data(), p.size());
  writer.finish();
  const Safetensors rt_st(rt_path);
  Heap rt_heap;
  model::StepHead rt_head = head;
  rt_head.kind = model::HeadKind::plain;
  model::load_basis_head(model::BasisSource{&rt_st, rt_path, 1.f}, rt_heap, true, rt_head, true, stream, nullptr);
  check::require(std::fabs(rt_head.video_basis.scale - 0.8f) < 1e-6f &&
                     std::fabs(rt_head.audio_basis.scale - 0.8f) < 1e-6f,
                 "export + reload preserves exact scale=0.8");
}

}

int main() {
  return test_gpu::run("basis_head", [] {
    auto stream = gpu::Stream::create();
    verify_materialize(96, 5376, 128, 256, 1.0f, 1.0f, 100u, stream, "video_96x5376_K128_r256");
    verify_materialize(32, 5376, 128, 256, 0.75f, 1.0f, 200u, stream, "audio_32x5376_K128_r256");
    verify_materialize(16, 32, 8, 8, 0.5f, 1.0f, 300u, stream, "small_16x32_K8_r8");
    verify_materialize(16, 32, 300, 8, 0.75f, 1.0f, 400u, stream, "multi_tile_K300");
    verify_materialize(16, 32, 8, 8, 0.5f, 0.85f, 500u, stream, "non_unit_base_scale");
    verify_materialize(16, 32, 8, 8, 0.0f, 1.0f, 600u, stream, "scale_zero_fast_path");

    {
      Arena dev;
      dev.resize(16ull << 20);
      auto* p = reinterpret_cast<__nv_bfloat16*>(dev.at(0));
      const basis::Factors f{p + 1024, p + 2048, 4, 16, 32, 8, 1.f};
      const std::array<float, 4> c{0.25f, 0.25f, 0.25f, 0.25f};
      check::require(!check::error_of([&] {
                       basis::materialize(p, f, c, 1.f, p, dev.at(4096), 8ull << 20, stream);
                     }).empty(),
                     "aliased out_w == base_w throws");
    }

    {
      const std::string err = check::error_of([&] {
        verify_materialize(13, 37, 4, 5, 0.5f, 1.0f, 700u, stream, "odd_13x37_r5");
      });
      if (!err.empty()) {
        check::require(err.find("dense_gemm") != std::string::npos || err.find("cublasLt") != std::string::npos,
                       "odd dim failure must come cleanly from cuBLASLt: " + err);
      }
    }

    test_load_f32_and_select_head(stream);
  });
}
