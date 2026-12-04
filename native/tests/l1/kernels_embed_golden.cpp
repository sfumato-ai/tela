// L1: the embed kernels on the captured render (crush 0.5 MP), steps 0 and 2, fed the reference's own inputs. Embedded rows,
// the RoPE table, the curve rows and the final-layer rows must each be within the same-quality spread of ComfyUI's (block
// 0's output spread: both spread arms embed identically, so block 0 is the first place they differ); denoise on the
// reference's own head rows must reproduce its denoised latent to the bit.
#include <cuda_bf16.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "embed_test.h"
#include "layout/layout.h"
#include "models/h3/dit.h"
#include "models/h3/kernels/dit_embed.h"
#include "nlohmann/json.hpp"

namespace {

using check::require;
using embed_test::Device;
using embed_test::rel_l2;
using embed_test::scalar;
using embed_test::values;
using h3::Safetensors;
using h3::TensorView;
namespace embed = h3::embed;
namespace layout = h3::layout;


constexpr std::string_view prefix = "model.diffusion_model.";
constexpr int hidden = 5376, video_in = 96, audio_in = 32;
constexpr float eps = 1e-5f;

double spread_bar() {
  std::ifstream file(check::data("S1-01/published/spread-3090.json"));
  return nlohmann::json::parse(file)["kernel_only"]["data"]["L1_blocks"]["step0/block0"]["x_out_rel_l2"];
}

// Whether ours is within the bar of the reference's tensor; prints the distance and the share of equal elements.
bool within(const std::string& what, const std::vector<double>& ours, const TensorView& reference, double bar) {
  const auto want = values(reference);
  require(ours.size() == want.size(), what + ": size differs from the reference's");
  std::size_t equal = 0;
  for (std::size_t i = 0; i < want.size(); ++i) equal += ours[i] == want[i];
  const double distance = rel_l2(ours, want);
  std::printf("  %-24s rel L2 %.3e (bar %.3e), %.2f%% of elements equal\n", what.c_str(), distance, bar, 100.0 * double(equal) / double(want.size()));
  return distance <= bar;
}

// The rows [begin, begin + n) of a BF16 tensor [rows, hidden], as a view of the same memory.
TensorView rows_of(const TensorView& view, int begin, int n) {
  TensorView out = view;
  out.data += std::size_t(begin) * hidden * 2;
  out.shape = {n, hidden};
  out.bytes = std::size_t(n) * hidden * 2;
  return out;
}

// The AdaLN projection of the head's modulation row, prepared on the host in FP64: it belongs to the norm
// package, and this test judges the final layer, so it takes the reference's own curve row (its t_emb) as given.
std::vector<float> head_modulation(const Safetensors& model, const TensorView& curve, int row) {
  const auto w = values(model.at(std::string(prefix) + "final_layer.adaln_proj.linear.weight"));
  const auto bias = values(model.at(std::string(prefix) + "final_layer.adaln_proj.linear.bias"));
  const auto t = values(curve);
  std::vector<float> out(2 * hidden);
  for (int o = 0; o < 2 * hidden; ++o) {
    double sum = bias[o];
    for (int k = 0; k < 8; ++k) sum += t[std::size_t(row) * 8 + k] * w[std::size_t(o) * 8 + k];
    out[o] = float(sum);
  }
  return out;
}

int test_step(const Safetensors& request, const Safetensors& steps, const Safetensors& ops, const Safetensors& model, int step, double bar) {
  std::printf("step %d\n", step);
  const std::string name = "step" + std::to_string(step);
  const auto weight = [&](const char* tensor) { return std::string(prefix) + tensor; };
  const auto segments = values(request.at("segments"));
  const float sigma = float(values(request.at("sigmas"))[step]);
  const TensorView& x_view = steps.at(name + ".x_in_video");
  const int t = int(x_view.shape[1]), lat_h = int(x_view.shape[2]), lat_w = int(x_view.shape[3]);
  const int audio_t = int(steps.at(name + ".x_in_audio").shape[2]);
  std::vector<unsigned char> unused;
  int failures = 0;

  // Embedded rows: each segment's projection against ComfyUI's h at the segment's rows. The target video is the step's
  // latent through patchify, the target audio goes through pack_audio with the carry, the conditions are the request's.
  const Device<__nv_bfloat16> video_w(model.at(weight("video_patch_proj.weight"))), audio_w(model.at(weight("audio_patch_proj.weight")));
  const Device<float> video_b(model.at(weight("video_patch_proj.bias"))), audio_b(model.at(weight("audio_patch_proj.bias")));
  const Device<float> latent(x_view), audio(steps.at(name + ".x_in_audio")), cond_video(request.at("cond_video")), cond_audio(request.at("cond_audio"));
  const Device<float> video_rows(std::size_t(t) * (lat_h / 2) * (lat_w / 2) * video_in), audio_rows(std::size_t(2) * audio_t * audio_in);
  const float sigma_v = std::fmax(sigma, 1e-6f);
  const float audio_scale = scalar(request.at("audio_scale"));
  const float carry = audio_scale == 1.f
                          ? 1.f
                          : h3::model::shift_sigma(sigma_v, scalar(request.at("shift_video")), scalar(request.at("shift_audio"))) / sigma_v;
  embed::patchify(latent.ptr, t, lat_h, lat_w, video_rows.ptr, nullptr);
  embed::pack_audio(audio.ptr, audio_t, carry, audio_rows.ptr, nullptr);

  int cond_video_next = 0, cond_audio_next = 0;
  for (std::size_t s = 0; s < segments.size() / 6; ++s) {
    const int begin = int(segments[s * 6]), n = int(segments[s * 6 + 1]) - begin;
    const auto kind = static_cast<layout::Kind>(int(segments[s * 6 + 2]));
    if (kind == layout::Kind::text) continue;
    const bool is_audio = kind == layout::Kind::audio || kind == layout::Kind::cond_audio || kind == layout::Kind::ref_audio;
    const float* rows = nullptr;
    if (kind == layout::Kind::video) rows = video_rows.ptr;
    else if (kind == layout::Kind::audio) rows = audio_rows.ptr;
    else if (is_audio) rows = cond_audio.ptr + std::size_t(std::exchange(cond_audio_next, cond_audio_next + n)) * audio_in;
    else rows = cond_video.ptr + std::size_t(std::exchange(cond_video_next, cond_video_next + n)) * video_in;
    const Device<__nv_bfloat16> y(std::size_t(n) * hidden);
    embed::project(rows, n, is_audio ? audio_in : video_in, is_audio ? audio_w.ptr : video_w.ptr, is_audio ? audio_b.ptr : video_b.ptr, y.ptr, nullptr);
    failures += !within("rows " + std::to_string(begin) + ".." + std::to_string(begin + n), y.download(unused), rows_of(ops.at("h"), begin, n), bar);
  }

  // The RoPE table from the request's positions, and the curve rows from the step's timesteps.
  const TensorView& positions_view = request.at("positions");
  const int rope_rows = int(positions_view.shape[0]);
  const Device<double> positions(positions_view);
  const Device<float> inv_freq(model.at(weight("rope.inv_freq"))), table(model.at(weight("adaln_t_table")));
  const Device<__nv_bfloat16> rope(std::size_t(rope_rows) * 48 * 4);
  embed::build_rope(positions.ptr, rope_rows, inv_freq.ptr, rope.ptr, nullptr);
  failures += !within("rope table", rope.download(unused), ops.at("rope_table"), bar);

  const auto unique_t = values(steps.at(name + ".unique_t"));
  const std::vector<float> t_floats(unique_t.begin(), unique_t.end());
  const Device<float> curve_t(t_floats.size()), curve(t_floats.size() * 8);
  CUDA_CHECK(cudaMemcpy(curve_t.ptr, t_floats.data(), t_floats.size() * sizeof(float), cudaMemcpyHostToDevice));
  embed::sample_curve(table.ptr, curve_t.ptr, int(t_floats.size()), curve.ptr, nullptr);
  failures += !within("curve rows", curve.download(unused), ops.at("t_emb"), bar);

  // The final layer on the video rows of ComfyUI's last block output, read with the video segment's modulation row.
  const auto mod_segments = values(steps.at(name + ".mod_segments"));
  const int video_mod_row = int(mod_segments.back()) / 3;
  const int video_begin = int(segments[segments.size() - 6]), n = int(segments[segments.size() - 5]) - video_begin;
  const auto shift_scale = head_modulation(model, ops.at("t_emb"), video_mod_row);
  const Device<float> shift(hidden), scale(hidden), head_b(model.at(weight("final_layer.video_out.bias"))), head_rows(std::size_t(n) * video_in);
  CUDA_CHECK(cudaMemcpy(shift.ptr, shift_scale.data(), hidden * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(scale.ptr, shift_scale.data() + hidden, hidden * sizeof(float), cudaMemcpyHostToDevice));
  const Device<__nv_bfloat16> norm_weight(model.at(weight("final_layer.norm.weight"))), head_w(model.at(weight("final_layer.video_out.weight")));
  const TensorView x_out = rows_of(ops.at("block49.x_out"), video_begin, n);
  const Device<__nv_bfloat16> x(x_out);
  embed::run_head(x.ptr, n, norm_weight.ptr, eps, shift.ptr, scale.ptr, head_w.ptr, head_b.ptr, video_in, head_rows.ptr, nullptr);
  failures += !within("final layer rows", head_rows.download(unused), ops.at("final_video"), bar);

  // denoise on the reference's own head rows: the same two roundings, so the same bits as its denoised latent.
  const Device<float> gold_rows(ops.at("final_video")), denoised(latent.count);
  embed::denoise(gold_rows.ptr, t, lat_h, lat_w, latent.ptr, sigma, denoised.ptr, nullptr);
  failures += !within("denoised (golden rows)", denoised.download(unused), steps.at(name + ".denoised_video"), 0.0);
  embed::denoise(head_rows.ptr, t, lat_h, lat_w, latent.ptr, sigma, denoised.ptr, nullptr);
  failures += !within("denoised (our head)", denoised.download(unused), steps.at(name + ".denoised_video"), bar);
  return failures;
}

}  // namespace

int main() {
  return check::run("kernels_embed_golden", [] {
    const double bar = spread_bar();
    const std::filesystem::path checkpoint = check::checkpoint();
    const Safetensors request(check::data("p01/crush-05mp/request.safetensors")), steps(check::data("p01/crush-05mp/steps.safetensors")),
        model(checkpoint);
    int failures = 0;
    for (const int step : {0, 2}) {
      const Safetensors ops(check::data("p01/crush-05mp/ops-step" + std::to_string(step) + ".safetensors"));
      failures += test_step(request, steps, ops, model, step, bar);
    }
    require(failures == 0, std::to_string(failures) + " tensors outside the bar");
  });
}
