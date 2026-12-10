#include "test_gpu_utils.h"
#include "controlnet_synth.h"
#include "h3/engine.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr const char* k_controlnet = "model_patches/minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors";

int set_opts(h3_engine* engine, std::initializer_list<std::string> kvs) {
  std::vector<const char*> ptrs;
  for (const std::string& kv : kvs) ptrs.push_back(kv.c_str());
  return h3_set(engine, ptrs.data(), int(ptrs.size()));
}

// A missing request file fails right after the readiness check, so no render runs.
std::string render_error(h3_engine* engine, const fs::path& missing_request) {
  const std::string request = missing_request.string();
  h3_inputs in{};
  in.request = request.c_str();
  h3_outputs out{};
  return h3_render(engine, &in, &out) ? std::string(h3_error(engine)) : std::string();
}

}  // namespace

int main() {
  return test_gpu::run("controlnet_reload", [] {
    const fs::path ckpt = check::checkpoint();
    const fs::path net = check::model(k_controlnet);
    check::ScratchDir scratch("controlnet_reload");
    const fs::path broken = test_controlnet::write_net(scratch.dir, "probe_ok_load_fails.safetensors", {});
    const fs::path missing = scratch.dir / "missing_request.safetensors";
    const fs::path control = scratch.dir / "control.png";
    std::ofstream(control) << "never decoded: no render runs";

    const std::string opt_ckpt = "checkpoint=" + ckpt.string(), opt_net = "controlnet=" + net.string(),
                      opt_control = "control-video=" + control.string();
    const char* opts[] = {opt_ckpt.c_str(), "quant=dit=int8", opt_net.c_str(), opt_control.c_str()};
    h3_engine* engine = h3_open(opts, 4);
    if (!engine) throw std::runtime_error(h3_error(nullptr));
    struct Guard {
      h3_engine* e;
      ~Guard() { h3_close(e); }
    } guard{engine};
    check::require(render_error(engine, missing).find("no weights loaded") == std::string::npos,
                   "a configured engine with a ControlNet must be ready");

    check::require(set_opts(engine, {"controlnet=" + broken.string()}) == 1,
                   "a ControlNet that passes probe but fails to load must fail h3_set");
    const std::string after_fail = render_error(engine, missing);
    check::require(after_fail.find("no weights loaded") != std::string::npos,
                   "after a failed ControlNet reload the engine must not render (got \"" + after_fail + "\")");

    check::require(set_opts(engine, {opt_net}) == 0, std::string("reloading the good ControlNet: ") + h3_error(engine));
    check::require(render_error(engine, missing).find("no weights loaded") == std::string::npos,
                   "a successful ControlNet reload must make the engine ready again");
    std::printf("failed reload clears readiness, good reload restores it\n");
  });
}
