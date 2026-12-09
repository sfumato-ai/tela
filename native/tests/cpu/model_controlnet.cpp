#include "check.h"
#include "synth_safetensors.h"
#include "core/safetensors.h"
#include "models/common/sampler.h"
#include "models/h3/controlnet.h"
#include "models/h3/options.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace h3;
namespace fs = std::filesystem;
using check::require;

namespace {

constexpr int k_adaln_rows = 6 * model::modalities * model::hidden;

void expect_error(auto&& call, std::string_view part, const std::string& what) {
  const std::string message = check::error_of(call);
  require(message.find(part) != std::string::npos, what + ": expected an error with \"" + std::string(part) +
                                                        "\", got \"" + message + "\"");
}

void test_parse_spec() {
  using model::controlnet::parse_spec;
  const model::ControlSpec bare = parse_spec("controlnet", "union.safetensors");
  require(bare.path == "union.safetensors" && bare.schedule == model::ControlSchedule{}, "bare file keeps the defaults");
  const model::ControlSpec full = parse_spec("controlnet", "union.safetensors:1.5:0.1:0.75");
  require(full.schedule == model::ControlSchedule{1.5f, 0.1f, 0.75f}, "strength, start and end parse in order");
  const model::ControlSpec gap = parse_spec("controlnet", "union.safetensors:1.5::0.6");
  require(gap.schedule == model::ControlSchedule{1.5f, 0.f, 0.6f}, "an empty field keeps its default");
  const model::ControlSpec win = parse_spec("controlnet", "C:\\models\\model_patches\\union.safetensors:2");
  require(win.path == "C:\\models\\model_patches\\union.safetensors" && win.schedule.strength == 2.f,
          "a Windows drive colon is part of the path");
  const model::ControlSpec kept = parse_spec("controlnet", "union.safetensors", {1.25f, 0.f, 0.5f});
  require(kept.schedule == model::ControlSchedule{1.25f, 0.f, 0.5f}, "fields without a suffix keep the base schedule");
  expect_error([] { parse_spec("controlnet", "union.safetensors:strong"); }, "not a number", "non-numeric strength");
  expect_error([] { parse_spec("controlnet", "union.safetensors:-1"); }, "0 or more", "negative strength");
  expect_error([] { parse_spec("controlnet", "union.safetensors:1:0:1.5"); }, "[0, 1]", "end above 1");
  expect_error([] { parse_spec("controlnet", "union.safetensors:1:0:1:9"); }, "file[:strength", "five fields");
  expect_error([] { parse_spec("controlnet", ":1.5"); }, "file[:strength", "empty file");
  expect_error([] { model::controlnet::check_schedule({1.f, 0.8f, 0.2f}); }, "start <= end", "start after end");
}

void test_options() {
  const std::string_view pairs[] = {"controlnet=union.safetensors:1.5:0:0.75", "control-video=depth.mp4",
                                    "control-strength=2"};
  const model::Options opts = model::parse(pairs);
  require(opts.controlnet.path == "union.safetensors" && opts.control_video == "depth.mp4", "controlnet options parse");
  require(opts.controlnet.schedule == model::ControlSchedule{2.f, 0.f, 0.75f}, "a later --control-strength wins");
  const std::string_view reorder[] = {"control-end=0.5", "controlnet=union.safetensors"};
  require(model::parse(reorder).controlnet.schedule.end == 0.5f, "--controlnet without a suffix keeps an earlier --control-end");
  const std::string_view off[] = {"controlnet=union.safetensors:2", "controlnet=off"};
  require(model::parse(off).controlnet == model::ControlSpec{}, "controlnet=off clears the spec");
  const std::string_view bad_start[] = {"control-start=1.5"};
  expect_error([&] { model::parse(bad_start); }, "[0, 1]", "--control-start above 1");
  const std::string_view bad_strength[] = {"control-strength=-0.5"};
  expect_error([&] { model::parse(bad_strength); }, "0 or more", "negative --control-strength");
  for (const std::string_view key : {"controlnet", "control-video", "control-strength", "control-start", "control-end"}) {
    bool found = false;
    for (const engine::OptionDef& def : model::option_defs()) found = found || def.key == key;
    require(found, std::string(key) + " is a registered h3 option (CLI, serve and C ABI share the table)");
  }
}

struct FakeNet {
  int blocks = 10;
  int proj_cols = 4 * 49;
  int adaln_cols = model::curve_dim;
  std::vector<std::pair<std::string, std::string>> metadata = {
      {"minimax_h3_fun_controlnet", "adaln_basis"},
      {"control_blocks_places", "[0, 5, 10, 15, 20, 25, 30, 35, 40, 45]"},
      {"inpaint_masked_pixel_mode", "post_norm"}};
  std::vector<std::string> drop;
};

fs::path write_net(const fs::path& dir, const std::string& name, const FakeNet& net) {
  test_synth::StBuilder st;
  const std::vector<float> one(1, 0.f);
  st.add_zeros("control_proj_in.weight", Dtype::f32, {model::hidden, net.proj_cols});
  st.add_zeros("control_blocks.0.adaln_proj.linear.weight", Dtype::f32, {k_adaln_rows, net.adaln_cols});
  for (const char* key : {"control_blocks.0.before_proj.weight", "control_blocks.0.attn.qkv_proj.weight",
                          "control_blocks.0.attn.q_norm.weight", "control_blocks.0.mlp.fc1.weight"})
    st.add_f32(key, {1}, one);
  for (int n = 0; n < net.blocks; ++n)
    st.add_f32("control_blocks." + std::to_string(n) + ".after_proj.weight", {1}, one);
  test_synth::StBuilder kept;
  for (auto& [key, view] : st.views)
    if (std::find(net.drop.begin(), net.drop.end(), key) == net.drop.end()) kept.views.emplace_back(key, view);
  const fs::path path = dir / name;
  kept.write(path, net.metadata);
  return path;
}

model::ControlHeader probe(const fs::path& path) { return model::controlnet::probe(Safetensors(path), path); }

void test_probe(const fs::path& dir) {
  const model::ControlHeader v2 = probe(write_net(dir, "v2.safetensors", {}));
  require(v2.blocks == 10 && v2.in_channels == 49 && v2.inpaint_post_norm, "v2: 10 blocks, 49 channels, post_norm");
  require(v2.injection_layers == std::vector<int>{0, 5, 10, 15, 20, 25, 30, 35, 40, 45}, "v2: layers from metadata");

  FakeNet v1;
  v1.blocks = 5, v1.metadata = {{"minimax_h3_fun_controlnet", "adaln_basis"}};
  const model::ControlHeader h1 = probe(write_net(dir, "v1.safetensors", v1));
  require(h1.blocks == 5 && !h1.inpaint_post_norm && h1.injection_layers == std::vector<int>{0, 10, 20, 30, 40},
          "v1: 5 blocks spread every 10 layers without places metadata, no post_norm");

  FakeNet custom;
  custom.blocks = 3, custom.metadata = {{"control_blocks_places", "[0, 2, 7]"}};
  require(probe(write_net(dir, "custom.safetensors", custom)).injection_layers == std::vector<int>{0, 2, 7},
          "custom places are honoured");

  const std::pair<std::string, std::string> bad_places[] = {
      {"[0, 5, 10]", "injection layers"}, {"[1, 5, 10, 15, 20, 25, 30, 35, 40, 45]", "start at 0"},
      {"[0, 5, 5, 15, 20, 25, 30, 35, 40, 45]", "strictly increase"}, {"[0, 5, 10, 15, 20, 25, 30, 35, 40, 50]", "below"},
      {"{\"a\": 1}", "JSON array"}};
  for (const auto& [places, part] : bad_places) {
    FakeNet net;
    net.metadata = {{"control_blocks_places", places}};
    const fs::path path = write_net(dir, "bad_places.safetensors", net);
    expect_error([&] { probe(path); }, part, "places " + places);
  }

  FakeNet wide;
  wide.adaln_cols = 16;
  const fs::path wide_path = write_net(dir, "wide_adaln.safetensors", wide);
  expect_error([&] { probe(wide_path); }, "adaln_basis", "an AdaLN that is not the 8-wide curve basis");
  FakeNet other_form;
  other_form.metadata = {{"minimax_h3_fun_controlnet", "time_embedder"}};
  const fs::path other_path = write_net(dir, "other_form.safetensors", other_form);
  expect_error([&] { probe(other_path); }, "adaln_basis", "a non-basis AdaLN metadata form");

  FakeNet narrow;
  narrow.proj_cols = 4 * 16;
  const fs::path narrow_path = write_net(dir, "narrow.safetensors", narrow);
  expect_error([&] { probe(narrow_path); }, "control_proj_in", "fewer input channels than the latent");

  FakeNet many;
  many.blocks = 11, many.metadata = {};
  const fs::path many_path = write_net(dir, "many.safetensors", many);
  expect_error([&] { probe(many_path); }, "at most", "more control blocks than supported");

  for (const std::string key : {"control_proj_in.weight", "control_blocks.0.mlp.fc1.weight",
                                "control_blocks.0.attn.q_norm.weight"}) {
    FakeNet missing;
    missing.drop = {key};
    const fs::path path = write_net(dir, "missing.safetensors", missing);
    expect_error([&] { probe(path); }, "missing " + key, "missing " + key);
  }
}

model::Request scheduled(model::ControlSchedule schedule, int steps, float shift) {
  model::Request r;
  r.control_latent.assign(1, 0.f);
  r.control = schedule;
  r.shift_video = shift;
  for (int i = 0; i < steps; ++i) {
    const float t = 1.f - float(i) / float(steps);
    r.sigmas.push_back(shift * t / (1.f + (shift - 1.f) * t));
  }
  r.sigmas.push_back(0.f);
  return r;
}

std::vector<int> active_steps(const model::Request& r) {
  std::vector<int> out;
  for (int s = 0; s + 1 < int(r.sigmas.size()); ++s)
    if (model::controlnet::is_on(r, r.sigmas[std::size_t(s)])) out.push_back(s);
  return out;
}

std::vector<int> range(int begin, int end) {
  std::vector<int> out;
  for (int i = begin; i < end; ++i) out.push_back(i);
  return out;
}

void test_schedule() {
  require(active_steps(scheduled({1.5f, 0.f, 1.f}, 20, 12.f)) == range(0, 20), "start 0 end 1: every step");
  require(active_steps(scheduled({1.5f, 0.f, 0.75f}, 20, 12.f)) == range(0, 16),
          "end 0.75 on 20 Euler steps (shift 12): the first 16 steps, the boundary step included");
  require(active_steps(scheduled({1.5f, 0.25f, 1.f}, 20, 12.f)) == range(5, 20), "start 0.25: from step 5");
  require(active_steps(scheduled({1.5f, 0.3f, 0.3f}, 10, 12.f)) == std::vector<int>{3},
          "start == end picks the single step whose sigma sits on that percent");
  require(active_steps(scheduled({0.f, 0.f, 1.f}, 20, 12.f)).empty(), "strength 0 never runs the control branch");
  model::Request none = scheduled({1.f, 0.f, 1.f}, 20, 12.f);
  none.control_latent.clear();
  require(active_steps(none).empty(), "no control latent, no control branch");
  for (int steps : {4, 6, 8, 20, 30}) {
    for (const float end : {0.1f, 0.5f, 0.6f, 0.9f}) {
      const model::Request r = scheduled({1.f, 0.f, end}, steps, 12.f);
      const std::vector<int> got = active_steps(r);
      const float lo = model::shift_sigma(1.f - end, 1.f, 12.f);
      require(!got.empty() && got == range(0, int(got.size())) && r.sigmas[got.size() - 1] >= lo - 1e-5f &&
                  r.sigmas[got.size()] < lo,
              "end " + std::to_string(end) + " on " + std::to_string(steps) +
                  " steps runs exactly the prefix of steps whose sigma is at or above shift(1 - end)");
    }
  }
}

void test_skip_rows() {
  using model::controlnet::receives_skip;
  using layout::Kind;
  for (const Kind kind : {Kind::audio, Kind::cond_audio, Kind::ref_audio})
    require(!receives_skip(kind), "audio rows never receive the control skip");
  for (const Kind kind : {Kind::text, Kind::cond, Kind::ref_img, Kind::video})
    require(receives_skip(kind), "text, reference and video rows receive the control skip");
}

}  // namespace

int main() {
  return check::run("model_controlnet", [] {
    check::ScratchDir scratch("model_controlnet");
    test_parse_spec();
    test_options();
    test_probe(scratch.dir);
    test_schedule();
    test_skip_rows();
  });
}
