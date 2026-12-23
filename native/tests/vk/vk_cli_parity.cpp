#include "core/os.h"
#include "core/safetensors.h"
#include "engine/banner.h"
#include "engine/preview_options.h"
#include "models/common/tokenizer.h"
#include "vk/flags.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace vf = tela::cli::vk_flags;

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

template <class Fn>
std::string error_of(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

void require_contains(const std::string& label, const std::string& text, std::string_view needle) {
  require(text.find(needle) != std::string::npos,
          label + ": expected '" + std::string(needle) + "' in:\n" + text);
}

std::pair<int, std::string> run_tela(const fs::path& bin, const std::vector<std::string>& args) {
  std::vector<std::string> argv;
  argv.reserve(args.size() + 1);
  argv.push_back(bin.string());
  argv.insert(argv.end(), args.begin(), args.end());
  tela::os::Process proc(argv, false, true, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  const int code = proc.finish();
  return {code, std::string(raw.begin(), raw.end())};
}

void test_unit_parsers() {
  require(vf::normalize_key("Spark_Warmup") == "spark-warmup", "normalize_key lowercases and maps _ to -");

  const auto q_dit = vf::parse_quant_spec("dit=w4a8");
  require(q_dit.part == "dit" && q_dit.format == tela::vk_nn::WeightFormat::int4, "dit=w4a8");
  const auto q_text = vf::parse_quant_spec("text=bf16");
  require(q_text.part == "text" && q_text.format == tela::vk_nn::WeightFormat::bf16, "text=bf16");
  const auto q_bare = vf::parse_quant_spec("int8");
  require(q_bare.part == "dit" && q_bare.format == tela::vk_nn::WeightFormat::int8, "bare int8");
  require_contains("attn quant unsupported",
                   error_of([] { (void)vf::parse_quant_spec("attn=fp8"); }),
                   "not yet supported on the Vulkan backend");
  require_contains("bogus quant part",
                   error_of([] { (void)vf::parse_quant_spec("bogus=int8"); }),
                   "unknown part");

  const auto sh_pair = vf::parse_shift_spec("5.0/2.5");
  require(std::fabs(sh_pair.video - 5.0f) < 1e-6f && std::fabs(sh_pair.audio - 2.5f) < 1e-6f, "shift pair");
  const auto sh_single = vf::parse_shift_spec("4.0");
  require(std::fabs(sh_single.video - 4.0f) < 1e-6f && std::fabs(sh_single.audio - 3.0f) < 1e-6f, "shift single");
  require(!error_of([] { (void)vf::parse_shift_spec("1/2/3"); }).empty(), "shift triple rejected");

  require(vf::parse_seed_spec("42") == 42ULL, "seed integer");
  require(vf::parse_seed_spec("-1") > 0ULL, "seed -1 randomizes");
  require(vf::parse_seed_spec("random") > 0ULL, "seed random randomizes");
  require(!error_of([] { (void)vf::parse_seed_spec("-2"); }).empty(), "seed -2 rejected");

  const auto [sw, sh] = vf::parse_size_spec("640x384");
  require(sw == 640 && sh == 384, "size WxH");
  const auto [mw, mh] = vf::parse_size_spec("0.25mp");
  require(mw == 512 && mh == 512, "size mp");
  require(!error_of([] { (void)vf::parse_size_spec("bad"); }).empty(), "size bad rejected");

  const auto [lh1, lp1] = vf::parse_listen_addr("[::1]:9000");
  require(lh1 == "::1" && lp1 == 9000, "listen IPv6");
  const auto [lh2, lp2] = vf::parse_listen_addr(":0");
  require(lh2 == "0.0.0.0" && lp2 == 0, "listen empty host and port 0");
  require(!error_of([] { (void)vf::parse_listen_addr("127.0.0.1:70000"); }).empty(), "listen port out of range");

  require(std::fabs(vf::parse_retention_spec("fully_preserved") - 1.0f) < 1e-6f, "retention preset fully_preserved");
  require(std::fabs(vf::parse_retention_spec("attribute_transfer") - 0.4f) < 1e-6f, "retention preset attribute_transfer");
  require(std::fabs(vf::parse_retention_spec("0.25") - 0.25f) < 1e-6f, "retention float");
  require(!error_of([] { (void)vf::parse_retention_spec("1.5"); }).empty(), "retention > 1 rejected");

  require(vf::strip_refmod_ref_modifiers("foo.safetensors:match") == "foo.safetensors", "refmod strip :match");
  require_contains("refmod :prompt rejected",
                   error_of([] { (void)vf::strip_refmod_ref_modifiers("foo.safetensors:prompt"); }),
                   ":prompt");
  require_contains("refmod :w0 rejected",
                   error_of([] { (void)vf::strip_refmod_ref_modifiers("foo.safetensors:w0"); }),
                   ":w<spec>");

  {
    namespace eng = tela::engine;
    const auto p_auto = eng::parse_preview_spec("preview", "auto");
    require(p_auto.hud == eng::PreviewMode::auto_ && p_auto.vae.mode == eng::PreviewVaeMode::auto_ &&
                p_auto.vae.fps == 0.f,
            "preview=auto");
    const auto p_on = eng::parse_preview_spec("preview", "");
    require(p_on.hud == eng::PreviewMode::on && p_on.vae.mode == eng::PreviewVaeMode::auto_, "bare preview=on");
    const auto p_off = eng::parse_preview_spec("preview", "off");
    require(p_off.hud == eng::PreviewMode::off && p_off.vae.mode == eng::PreviewVaeMode::off, "preview=off");
    const auto p_lin = eng::parse_preview_spec("preview", "linear");
    require(p_lin.hud == eng::PreviewMode::on && p_lin.vae.mode == eng::PreviewVaeMode::off, "preview=linear");
    const auto p_vae = eng::parse_preview_spec("preview", "vae:fps=6");
    require(p_vae.hud == eng::PreviewMode::on && p_vae.vae.mode == eng::PreviewVaeMode::required &&
                std::fabs(p_vae.vae.fps - 6.0f) < 1e-6f,
            "preview=vae:fps=6");
    const auto p_path = eng::parse_preview_spec("preview", "/models/taeh3.safetensors:fps=12");
    require(p_path.hud == eng::PreviewMode::on && p_path.vae.mode == eng::PreviewVaeMode::explicit_path &&
                std::fabs(p_path.vae.fps - 12.0f) < 1e-6f,
            "preview=path:fps=12");
    require(!error_of([] { (void)eng::parse_preview_spec("preview", "off:fps=6"); }).empty(), "off:fps rejected");
    require(!error_of([] { (void)eng::parse_preview_spec("preview", "linear:fps=6"); }).empty(), "linear:fps rejected");
    require(!error_of([] { (void)eng::parse_preview_spec("preview", "vae:fps=30"); }).empty(), "fps>24 rejected");
    require(!error_of([] { (void)eng::parse_preview_spec("preview", "bogus"); }).empty(), "bogus preview rejected");
  }
  {
    namespace eng = tela::engine;
    constexpr std::size_t gib = 1024ull * 1024 * 1024;
    eng::BannerSpec spec;
    spec.model = "minimax-h3-fl2va-int4";
    spec.ready_s = 0.4;
    spec.gpu = "AMD Radeon 780M Graphics (RADV PHOENIX)";
    spec.arch_tag = "vulkan";
    spec.precision = "w4a4.coop_fp16";
    spec.residency = "resident (50/50)";
    spec.loras = {{"style_v1", 1.0, false}, {"detail", 0.5, true}};
    spec.is_spark = true;
    spec.spark_topk = 0.2f;
    spec.dense_steps = 2;
    spec.weights_bytes = 11 * gib;
    spec.arena_bytes = 0;
    spec.peak_bytes = 2 * gib;
    spec.vram_bytes = 24 * gib;
    spec.is_colour = false;

    const std::string plain = eng::banner(spec);
    require_contains("banner plain header", plain, "  . : = +###   sfumato - tela v");
    require_contains("banner plain gpu", plain, "   : = +####   gpu        AMD Radeon 780M Graphics (RADV PHOENIX) (vulkan, 24.0 GiB) | w4a4.coop_fp16");
    require_contains("banner plain weights", plain, "  . : = +###   weights    minimax-h3-fl2va-int4 | 11.0 GiB resident (50/50)");
    require_contains("banner plain loras", plain, "   : = +####   LoRAs      style_v1 1.0 fold | detail 0.5 branch");
    require_contains("banner plain attention", plain, "  . : = +###   attention  Spark fidelity | top-k 20 % | 2 dense steps");
    require_contains("banner plain memory", plain, "               memory     2.0 GiB of 24.0 GiB in use | arena 0.0 GiB");
    require_contains("banner plain license", plain, "               license    BUSL-1.1 (free < $1M) | enterprise@scrapegraphai.com");
    for (unsigned char c : plain) {
      require(c < 128, "plain non-TTY banner must be 7-bit ASCII");
    }

    spec.is_colour = true;
    spec.preset = "default.txt";
    spec.loras.clear();
    spec.is_spark = false;
    const std::string coloured = eng::banner(spec);
    require_contains("banner colour bayer dot", coloured, "\x1b[38;2;89;84;80m\xc2\xb7");
    require_contains("banner colour bayer solid", coloured, "\x1b[38;2;244;239;231m\xe2\x96\x88\xe2\x96\x88\xe2\x96\x88");
    require_contains("banner colour header", coloured, "sfumato \xc2\xb7 tela v");
    require_contains("banner colour preset", coloured, "preset");
    require_contains("banner colour loras none", coloured, "none");
    require_contains("banner colour dense", coloured, "dense");
  }
}

void test_cli_binary(const fs::path& bin) {
  {
    const auto [code, out] = run_tela(bin, {});
    require(code == 1, "missing subcommand must exit 1 (CUDA parity), got " + std::to_string(code));
    require_contains("missing subcommand usage", out, "render");
  }
  {
    const auto [code, out] = run_tela(bin, {"no-such-cmd"});
    require(code == 1, "unknown subcommand must exit 1 (CUDA parity), got " + std::to_string(code));
    require_contains("unknown subcommand msg", out, "unknown command");
  }
  for (const char* sub : {"pull", "quantize", "refmod", "render", "serve"}) {
    const auto [code, out] = run_tela(bin, {sub, "--help"});
    require(code == 0, std::string("tela ") + sub + " --help failed: " + out);
  }
  {
    const auto [code, out] = run_tela(bin, {"doctor", "--device", "999999999999999999999"});
    require(code == 1, "doctor overflow device must fail");
    require_contains("doctor device error", out, "--device");
  }
  {
    const auto [code, out] = run_tela(bin, {"pull", "--yes=false", "ref2va"});
    require(code == 1, "pull --yes=false must fail (CUDA parity)");
    require_contains("pull --yes=false msg", out, "takes no value");
  }
  {
    const auto [code, out] = run_tela(bin, {"pull", "--list", "ref2va"});
    require(code == 1, "pull --list <recipe> must fail (CUDA parity)");
    require_contains("pull --list recipe msg", out, "--list takes no recipe");
  }
  {
    const auto [code, out] = run_tela(bin, {"pull", "-y", "ref2va"});
    require(code == 1, "pull -y must fail (CUDA parity)");
  }
  {
    const auto [code, out] = run_tela(bin, {"render", "--width", "64", "--checkpoint", "missing.safetensors"});
    require(code == 1, "render --width without --height must fail");
    require_contains("width requires height", out, "--width requires --height");
  }
  const fs::path empty_models =
      fs::temp_directory_path() / ("tela_vk_empty_models_" + std::to_string(tela::os::process_id()));
  fs::create_directories(empty_models);
  {
    const auto [code, out] = run_tela(bin, {"render", "--models", empty_models.string(), "--spark", "off",
                                            "--spark-reblock-reuse", "off", "--shift", "3.0/3.0", "--seed", "-1",
                                            "--quant", "dit=w4a8", "--quant", "text=bf16", "--size", "64x64",
                                            "--video-vae", "v.safetensors"});
    require(code == 1, "render without checkpoint must fail after parsing flags");
    require_contains("all aligned render flags parsed cleanly", out, "--checkpoint");
  }
  {
    std::error_code ec;
    fs::remove_all(empty_models, ec);
  }
  {
    const auto [code, out] = run_tela(bin, {"render", "--controlnet", "cn.safetensors"});
    require(code == 1, "render CUDA-only flag must fail clearly");
    require_contains("render CUDA-only msg", out, "not yet supported on the Vulkan backend");
  }
  {
    const auto [code, out] = run_tela(bin, {"render", "--totally-bogus-flag", "1"});
    require(code == 1, "render bogus flag must fail");
    require_contains("render bogus msg", out, "unknown flag");
  }
  {
    const auto [code, out] = run_tela(bin, {"quantize", "--hessians", "/tmp/h"});
    require(code == 1, "quantize CUDA-only flag must fail clearly");
    require_contains("quantize CUDA-only msg", out, "not yet supported on the Vulkan backend");
  }
  {
    const auto [code, out] = run_tela(bin, {"refmod", "--controlnet", "cn.safetensors"});
    require(code == 1, "refmod CUDA-only flag must fail clearly");
    require_contains("refmod CUDA-only msg", out, "not yet supported on the Vulkan backend");
  }
  {
    const auto [code, out] = run_tela(bin, {"serve", "--cuda-graph", "on"});
    require(code == 1, "serve CUDA-only flag must fail clearly");
    require_contains("serve CUDA-only msg", out, "not yet supported on the Vulkan backend");
  }
  {
    const auto [code, out] = run_tela(bin, {"serve", "--api-key", "abc", "--api-key-file", "k.txt"});
    require(code == 1, "serve both api-key and api-key-file must fail (CUDA parity)");
    require_contains("serve api-key mutual exclusion", out, "not both");
  }
  {
    const auto [code, out] = run_tela(bin, {"serve", "--strict-fastpath"});
    require(code == 1, "serve --strict-fastpath must fail loudly on Vulkan");
    require_contains("serve strict-fastpath msg", out, "not yet supported");
  }
  {
    const auto [code, out] = run_tela(bin, {"render", "--strict-fastpath"});
    require(code == 1, "render --strict-fastpath must fail loudly on Vulkan");
    require_contains("render strict-fastpath msg", out, "not yet supported");
  }
  {
    const auto [code, out] = run_tela(bin, {"render", "--first-frame", "a.png"});
    require(code == 1, "render --first-frame must fail loudly on Vulkan");
    require_contains("render first-frame msg", out, "not yet supported");
  }

  const fs::path scratch = fs::temp_directory_path() / ("tela_vk_cli_parity_" + std::to_string(tela::os::process_id()));
  fs::create_directories(scratch);
  try {
    const fs::path in_ckpt = scratch / "tiny.safetensors";
    const fs::path out_ckpt = scratch / "tiny_q.safetensors";
    const fs::path out_rm = scratch / "rm.safetensors";
    std::vector<float> w(32 * 32, 0.25f);
    const std::vector<std::pair<std::string, tela::TensorView>> tensors = {
        {"layer.weight",
         {tela::Dtype::f32, {32, 32}, reinterpret_cast<const std::byte*>(w.data()), w.size() * sizeof(float), 0}},
    };
    tela::write_safetensors(in_ckpt, tensors, {});
    {
      const auto [code, out] = run_tela(bin, {"quantize", "--in", in_ckpt.string(), "-o", out_ckpt.string(),
                                              "--keep-int8-blocks", "0", "--av-lambda", "0.25", "--hadamard", "16",
                                              "--device", "0", "--offline"});
      require(code == 0, "quantize default format + new parity flags failed: " + out);
      require_contains("quantize default format is int4 (CUDA parity)", out, "format=int4");
      tela::Safetensors qst(out_ckpt);
      require(qst.metadata().count("tela_quant_method") && qst.metadata().at("tela_quant_method") == "rtn_absmax",
              "quantize emits honest rtn_absmax method metadata");
      require(!qst.metadata().count("tela_av_lambda"), "quantize does not fabricate tela_av_lambda");
      require(qst.metadata().count("tela_hadamard") && qst.metadata().at("tela_hadamard") == "16",
              "quantize records hadamard=16 for int4");

      const fs::path out_no_had = scratch / "tiny_q_nohad.safetensors";
      const auto [c2, o2] = run_tela(bin, {"quantize", "--in", in_ckpt.string(), "-o", out_no_had.string(),
                                           "--hadamard", "off", "--offline"});
      require(c2 == 0, "quantize --hadamard off failed: " + o2);
      tela::Safetensors qst2(out_no_had);
      const auto& tv1 = qst.at("layer.weight");
      const auto& tv2 = qst2.at("layer.weight");
      require(tv1.bytes == tv2.bytes && std::memcmp(tv1.data, tv2.data, tv1.bytes) != 0,
              "quantize --hadamard 16 must apply real FWHT-16 rotation (not no-op)");

      const fs::path odd_in = scratch / "odd_cols.safetensors";
      const fs::path odd_i4 = scratch / "odd_i4.safetensors";
      const fs::path odd_fp4 = scratch / "odd_fp4.safetensors";
      std::vector<float> odd_w(3 * 10, 0.5f);
      const std::vector<std::pair<std::string, tela::TensorView>> odd_ts = {
          {"proj.weight", {tela::Dtype::f32, {3, 10}, reinterpret_cast<const std::byte*>(odd_w.data()),
                           odd_w.size() * sizeof(float), 0}},
      };
      tela::write_safetensors(odd_in, odd_ts, {});
      const auto [c3, o3] = run_tela(bin, {"quantize", "--in", odd_in.string(), "-o", odd_i4.string(), "--format",
                                           "int4", "--group-size", "4", "--offline"});
      require(c3 == 0, "quantize odd cols int4 failed: " + o3);
      tela::Safetensors st_i4(odd_i4);
      require(st_i4.at("proj.weight").shape == std::vector<std::int64_t>({3, 8}) &&
                  st_i4.at("proj.weight").bytes == 24,
              "quantize int4 non-multiple-of-8 cols pads rows cleanly to [3,8]");
      const auto [c4, o4] = run_tela(bin, {"quantize", "--in", odd_in.string(), "-o", odd_fp4.string(), "--format",
                                           "nvfp4", "--offline"});
      require(c4 == 0, "quantize odd cols nvfp4 failed: " + o4);
      tela::Safetensors st_fp4(odd_fp4);
      require(st_fp4.at("proj.weight").shape == std::vector<std::int64_t>({3, 8}) &&
                  st_fp4.at("proj.weight").bytes == 24,
              "quantize nvfp4 non-multiple-of-8 cols pads rows cleanly to [3,8]");
    }
    {
      const auto [code, out] = run_tela(bin, {"doctor", "--json", "--models", scratch.string()});
      require(code == 0 || code == 1, "doctor --json executed");
      const auto j = nlohmann::json::parse(out);
      require(j.contains("samplers") && j["samplers"].size() == 10, "doctor --json lists all 10 samplers");
      require(j.contains("media") && j.contains("presets"), "doctor --json reports media & presets");
    }
    {
      const auto [code, out] = run_tela(bin, {"refmod", "--ref", in_ckpt.string() + ":match", "-o", out_rm.string(),
                                              "--retention", "attribute_transfer", "--device", "0", "--offline"});
      require(code == 0, "refmod preset retention + :match failed: " + out);
      require_contains("refmod saved", out, "saved ");
    }

    const fs::path h3_root = scratch / "models_root";
    const fs::path h3_dm = h3_root / "diffusion_models";
    const fs::path h3_vae_dir = h3_root / "vae";
    const fs::path h3_te_dir = h3_root / "text_encoders";
    fs::create_directories(h3_dm);
    fs::create_directories(h3_vae_dir);
    fs::create_directories(h3_te_dir);
    const fs::path empty_dir = scratch / "empty_models";
    fs::create_directories(empty_dir);

    const fs::path h3_ckpt = h3_dm / "minimax-h3-test-int4.safetensors";
    {
      std::vector<float> curve(1025 * 8, 0.0f);
      std::vector<float> inv_f(16, 0.1f);
      std::vector<tela::BF16> vp(64 * 96, tela::BF16(0));
      std::vector<tela::BF16> vo(96 * 64, tela::BF16(0));
      std::vector<tela::BF16> ao(32 * 64, tela::BF16(0));
      std::vector<tela::BF16> qn(32, tela::BF16(0));
      std::vector<tela::BF16> qkv(192 * 64, tela::BF16(0));
      std::vector<tela::BF16> fc1(128 * 64, tela::BF16(0));
      const std::vector<std::pair<std::string, tela::TensorView>> h3_t = {
          {"model.diffusion_model.adaln_t_table",
           {tela::Dtype::f32, {1025, 8}, reinterpret_cast<const std::byte*>(curve.data()), curve.size() * 4, 0}},
          {"model.diffusion_model.rope.inv_freq",
           {tela::Dtype::f32, {16}, reinterpret_cast<const std::byte*>(inv_f.data()), inv_f.size() * 4, 0}},
          {"model.diffusion_model.video_patch_proj.weight",
           {tela::Dtype::bf16, {64, 96}, reinterpret_cast<const std::byte*>(vp.data()), vp.size() * 2, 0}},
          {"model.diffusion_model.final_layer.video_out.weight",
           {tela::Dtype::bf16, {96, 64}, reinterpret_cast<const std::byte*>(vo.data()), vo.size() * 2, 0}},
          {"model.diffusion_model.final_layer.audio_out.weight",
           {tela::Dtype::bf16, {32, 64}, reinterpret_cast<const std::byte*>(ao.data()), ao.size() * 2, 0}},
          {"model.diffusion_model.blocks.0.attn.q_norm.weight",
           {tela::Dtype::bf16, {32}, reinterpret_cast<const std::byte*>(qn.data()), qn.size() * 2, 0}},
          {"model.diffusion_model.blocks.0.attn.qkv_proj.weight",
           {tela::Dtype::bf16, {192, 64}, reinterpret_cast<const std::byte*>(qkv.data()), qkv.size() * 2, 0}},
          {"model.diffusion_model.blocks.0.mlp.fc1.weight",
           {tela::Dtype::bf16, {128, 64}, reinterpret_cast<const std::byte*>(fc1.data()), fc1.size() * 2, 0}},
      };
      tela::write_safetensors(h3_ckpt, h3_t, {});
    }

    {
      const fs::path bad_mp4 = scratch / "no_vae.mp4";
      const auto [code, out] = run_tela(
          bin, {"render", "--checkpoint", h3_ckpt.string(), "--models", empty_dir.string(), "--audio", "none",
                "-o", bad_mp4.string()});
      require(code == 1, "H3 .mp4 without VAE must fail upfront before loading DiT");
      require_contains("upfront vae error", out, "requires --vae");
      require(!fs::exists(bad_mp4), "failed .mp4 render must not create corrupt output file");
    }
    {
      const fs::path bad_mpv = scratch / "bad_ext.mpv";
      const auto [code, out] = run_tela(
          bin, {"render", "--checkpoint", h3_ckpt.string(), "--models", empty_dir.string(), "--audio", "none",
                "-o", bad_mpv.string()});
      require(code == 1, "H3 unsupported video extension must fail instead of silently writing safetensors");
      require_contains("unsupported extension error", out, "unsupported output extension");
      require(!fs::exists(bad_mpv), "unsupported extension must not write safetensors to video filename");
    }
    {
      const fs::path bad_png = scratch / "no_vae.png";
      const auto [code, out] = run_tela(
          bin, {"render", "--checkpoint", h3_ckpt.string(), "--models", empty_dir.string(), "--audio", "none",
                "-o", bad_png.string()});
      require(code == 1, "H3 .png without VAE must fail upfront instead of writing safetensors");
      require_contains("upfront png vae error", out, "requires --vae");
      require(!fs::exists(bad_png), "failed .png render must not write safetensors to .png");
    }
    {
      const fs::path prompt_out = scratch / "prompt_no_te.safetensors";
      const auto [code, out] = run_tela(
          bin, {"render", "--checkpoint", h3_ckpt.string(), "--models", empty_dir.string(), "--audio", "none",
                "--prompt", "a beaver flapping its flipper", "-o", prompt_out.string()});
      require(code == 1, "H3 --prompt without text encoder must fail upfront (not silently drop prompt)");
      require_contains("prompt requires text encoder", out, "requires a text encoder");
      require(out.find("not yet wired") == std::string::npos, "--prompt must no longer emit not-yet-wired warning");
    }
    {
      const fs::path vae_stub = h3_vae_dir / "minimax_h3_video_vae_int8_convrot.safetensors";
      std::ofstream(vae_stub, std::ios::binary) << "stub";
      const fs::path auto_mp4 = scratch / "auto_discover.mp4";
      const auto [code, out] = run_tela(
          bin, {"render", "--checkpoint", h3_ckpt.string(), "--audio", "none", "--prompt", "beaver",
                "-o", auto_mp4.string()});
      require(code == 1, "auto-discovered VAE stub with missing TE should fail on TE, not VAE");
      require_contains("auto-discovered sibling VAE passed VAE check and reached TE check", out,
                       "requires a text encoder");
    }
    {
      const auto [code, out] = run_tela(
          bin, {"render", "--checkpoint", h3_ckpt.string(), "--models", empty_dir.string(), "--dry-run", "--explain",
                "--sampler", "dpmpp_2m", "--seconds", "2", "--guidance", "zero-star,tcfg", "--slg",
                "0:scale=2.0:range=0.1..0.5", "--step-cache", "tea", "--crf", "18", "--video-codec", "libx264",
                "--window-frames", "16", "--window-blend", "pin", "--prefix-noise-aug", "0.05", "--metadata", "sidecar",
                "--preview", "vae:fps=6", "--preview-scale", "1.5"});
      require(code == 0, "render --dry-run --explain with full parity flags must succeed: " + out);
      require_contains("dry-run reports sampler", out, "dpmpp_2m");
      require_contains("dry-run reports codec", out, "libx264");
      require_contains("dry-run reports preview", out, "hud=on decoder=vae fps=6.0 scale=1.50");
    }
    {
      const auto [code, out] = run_tela(bin, {"render", "--preview", "bogus"});
      require(code == 1, "render --preview bogus must fail");
    }
    {
      const auto [code, out] = run_tela(bin, {"render", "--preview-scale", "9.0"});
      require(code == 1, "render --preview-scale 9.0 must fail");
      require_contains("preview-scale range error", out, "[0.5, 4]");
    }
    {
      const fs::path offline_out = scratch / "offline_vae.safetensors";
      const auto [code, out] = run_tela(
          bin, {"render", "--offline", "--checkpoint", h3_ckpt.string(), "--models", empty_dir.string(),
                "--audio", "none", "--preview", "vae", "-o", offline_out.string()});
      require(code == 1, "offline --preview vae without cached TAEH3 must fail upfront");
      require_contains("offline preview=vae actionable error", out, "--preview linear");
    }
    {
      const auto [code, out] = run_tela(bin, {"decode", "--help"});
      require(code == 0, "decode --help succeeded");
      require_contains("decode help lists overlap", out, "--overlap");
    }
    {
      const fs::path lat1 = scratch / "seg1.safetensors";
      const fs::path lat2 = scratch / "seg2.safetensors";
      const fs::path still_lat = scratch / "still.safetensors";
      const fs::path stitched = scratch / "stitched.safetensors";
      const int c_dim = 24, t_seg = 7, lh = 2, lw = 2;
      const std::size_t hw = std::size_t(lh) * lw;
      std::vector<float> v1(std::size_t(c_dim) * t_seg * hw, 0.0f);
      std::vector<float> v2(std::size_t(c_dim) * t_seg * hw, 0.0f);
      for (int c = 0; c < c_dim; ++c) {
        for (int ti = 0; ti < t_seg; ++ti) {
          for (std::size_t p = 0; p < hw; ++p) {
            v1[(std::size_t(c) * t_seg + ti) * hw + p] = 0.25f * float(ti) + 0.01f * float(c + int(p));
            v2[(std::size_t(c) * t_seg + ti) * hw + p] = 3.0f + 0.25f * float(ti) + 0.01f * float(c + int(p));
          }
        }
      }
      for (int c = 0; c < c_dim; ++c) {
        std::copy_n(v1.data() + (std::size_t(c) * t_seg + (t_seg - 2)) * hw, 2 * hw,
                    v2.data() + std::size_t(c) * t_seg * hw);
      }
      std::vector<float> vs(std::size_t(c_dim) * 1 * hw, 0.5f);
      auto save_lat = [](const fs::path& p, const std::vector<float>& v, int t) {
        const std::vector<std::pair<std::string, tela::TensorView>> ts = {
            {"video", {tela::Dtype::f32, {24, t, 2, 2}, reinterpret_cast<const std::byte*>(v.data()),
                       v.size() * sizeof(float), 0}},
        };
        const std::vector<std::pair<std::string, std::string>> meta = {
            {"format", "tela_av_latent_v1"},
            {"family", "h3"},
        };
        tela::write_safetensors(p, ts, meta);
      };
      save_lat(lat1, v1, t_seg);
      save_lat(lat2, v2, t_seg);
      save_lat(still_lat, vs, 1);

      {
        const auto [code, out] = run_tela(bin, {"decode", lat1.string(), lat2.string(), "-o", stitched.string()});
        require(code == 0, "decode auto-overlap stitch failed: " + out);
        require_contains("decode reports 39f", out, "39f");
        require_contains("decode reports overlaps=[5]", out, "overlaps=[5]");
        tela::Safetensors st_out(stitched);
        require(st_out.at("video").shape == std::vector<std::int64_t>({24, 12, 2, 2}),
                "stitched latent shape is [24,12,2,2]");
      }
      {
        const auto [code, out] =
            run_tela(bin, {"decode", lat1.string(), lat2.string() + ":overlap=5", "-o", stitched.string()});
        require(code == 0, "decode explicit :overlap=5 failed: " + out);
      }
      {
        const auto [code, out] =
            run_tela(bin, {"decode", lat1.string() + ":overlap=5", lat2.string(), "-o", stitched.string()});
        require(code == 1, "decode :overlap= on first segment must fail");
      }
      {
        const auto [code, out] = run_tela(bin, {"decode", still_lat.string(), "-o", (scratch / "bad.mp4").string()});
        require(code == 1, "decode still latent to .mp4 must fail");
      }
      {
        const auto [code, out] = run_tela(bin, {"decode", lat1.string(), "-o", (scratch / "bad.png").string()});
        require(code == 1, "decode video latent to .png must fail");
      }
      {
        const auto [code, out] = run_tela(bin, {"decode", lat1.string(), "--models", empty_dir.string(), "-o",
                                                (scratch / "anim.webp").string()});
        require(code == 1, "decode video latent to .webp without VAE fails on missing VAE");
        require_contains("decode accepts multi-frame .webp (reaches VAE check)", out, "VAE checkpoint");
      }
      {
        const auto [code, out] = run_tela(bin, {"decode", still_lat.string(), "--models", empty_dir.string(), "-o",
                                                (scratch / "still.webp").string()});
        require(code == 1, "decode still latent to .webp without VAE fails on missing VAE");
        require_contains("decode accepts still .webp (reaches VAE check)", out, "VAE checkpoint");
      }
      {
        const auto [code, out] = run_tela(
            bin, {"render", "--checkpoint", h3_ckpt.string(), "--models", empty_dir.string(), "--frames", "5", "-o",
                  (scratch / "no_vae_anim.webp").string()});
        require(code == 1, "H3 animated .webp without VAE must fail on missing VAE");
        require_contains("animated .webp upfront VAE check", out, "requires --vae");
      }
      {
        const auto [code, out] = run_tela(
            bin, {"render", "--checkpoint", h3_ckpt.string(), "--models", empty_dir.string(), "--dry-run", "--explain",
                  "--extend", lat1.string() + ":5", "--frames", "22", "--audio", "none"});
        require(code == 0, "render --dry-run --extend latent with inherited size failed: " + out);
        require_contains("dry-run inherited 32x32 from latent extend", out, "32x32");
        require_contains("dry-run reports extend=1", out, "extend=1");
      }
      {
        const auto [code, out] = run_tela(
            bin, {"render", "--checkpoint", h3_ckpt.string(), "--models", empty_dir.string(), "--dry-run", "--explain",
                  "--extend", lat1.string() + ":5", "--size", "64x64", "--frames", "22", "--audio", "none"});
        require(code == 1, "render --extend latent with mismatched --size must fail");
        require_contains("mismatched size error mentions cannot rescale", out, "cannot rescale");
      }
    }
    {
      // Live HTTP parity test for tela serve (/livez, /readyz, /metrics, /health, /v1/models, /v1/refmods, /v1/videos, /render, /free).
      const fs::path serve_models = scratch / "serve_models";
      fs::create_directories(serve_models / "diffusion_models");
      fs::create_directories(serve_models / "refmods");
      fs::copy_file(h3_ckpt, serve_models / "diffusion_models" / "demo_h3.safetensors", fs::copy_options::overwrite_existing);
      fs::copy_file(out_rm, serve_models / "refmods" / "hero.safetensors", fs::copy_options::overwrite_existing);
      const int test_port = 18765 + static_cast<int>(tela::os::process_id() % 1000);
      const std::string listen_arg = "127.0.0.1:" + std::to_string(test_port);
      tela::os::Process srv({bin.string(), "serve", "--listen", listen_arg, "--models", serve_models.string(),
                             "--start-free", "--allow-legacy-render", "--cors-origin", "*"},
                            false, true, true);
      httplib::Client cli("127.0.0.1", test_port);
      cli.set_connection_timeout(2, 0);
      cli.set_read_timeout(5, 0);
      bool up = false;
      for (int attempt = 0; attempt < 40; ++attempt) {
        if (auto r = cli.Get("/livez"); r && r->status == 200) {
          up = true;
          break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      require(up, "tela serve failed to start on " + listen_arg);
      {
        auto r = cli.Get("/readyz");
        require(r && r->status == 200, "/readyz 200");
        require(r->get_header_value("Access-Control-Allow-Origin") == "*", "CORS header set");
      }
      {
        auto r = cli.Get("/metrics");
        require(r && r->status == 200 && r->body.find("tela_ready 1") != std::string::npos, "/metrics Prometheus");
      }
      {
        auto r = cli.Get("/v1/models");
        require(r && r->status == 200, "/v1/models 200");
        const auto mj = nlohmann::json::parse(r->body);
        require(mj["object"] == "list" && mj["data"].size() == 1 && mj["data"][0]["family"] == "h3",
                "/v1/models lists probed h3 checkpoint");
        auto r1 = cli.Get("/v1/models/demo_h3");
        require(r1 && r1->status == 200, "/v1/models/:id resolves by stem");
      }
      {
        auto r = cli.Get("/v1/refmods");
        require(r && r->status == 200, "/v1/refmods 200");
        const auto rj = nlohmann::json::parse(r->body);
        require(rj["data"].size() == 1 && rj["data"][0]["id"] == "hero", "/v1/refmods lists hero");
      }
      {
        auto r = cli.Post("/v1/images/generations", R"({"prompt":"hi","quant":"int8"})", "application/json");
        require(r && r->status == 400, "/v1/images/generations rejects quant over HTTP");
      }
      {
        auto r = cli.Post("/v1/videos", R"({"prompt":"test","frames":1,"steps":1})", "application/json");
        require(r && r->status == 202, "/v1/videos returns 202 Accepted");
        const auto vj = nlohmann::json::parse(r->body);
        const std::string jid = vj.at("id").get<std::string>();
        auto rl = cli.Get("/v1/videos?limit=5&order=desc");
        require(rl && rl->status == 200 && rl->body.find(jid) != std::string::npos, "GET /v1/videos lists job");
        auto re = cli.Get(("/v1/videos/" + jid + "/events").c_str());
        require(re && re->status == 200 && re->body.find("event:") != std::string::npos, "GET /v1/videos/:id/events SSE");
        auto rd = cli.Delete(("/v1/videos/" + jid).c_str());
        require(rd && rd->status == 200, "DELETE /v1/videos/:id");
      }
      {
        auto r = cli.Post("/render", "{}", "application/json");
        require(r && r->status == 400 && r->get_header_value("Deprecation") == "true",
                "POST /render enabled with --allow-legacy-render & Deprecation header");
      }
      {
        auto r = cli.Get("/v1/videos?limit=abc");
        require(r && r->status == 400, "GET /v1/videos?limit=abc returns 400 instead of crashing");
      }
      {
        auto r1 = cli.Post("/v1/encode", R"({"tokens":[1,2],"checkpoint":"/etc/passwd"})", "application/json");
        require(r1 && r1->status == 403, "POST /v1/encode rejects local checkpoint without --allow-local-paths");
        auto r2 = cli.Post("/v1/quantize", R"({"in":"/etc/passwd","out":"/tmp/x.safetensors"})", "application/json");
        require(r2 && r2->status == 403, "POST /v1/quantize rejects local paths without --allow-local-paths");
        auto r3 = cli.Post("/v1/render", R"({"checkpoint":"/etc/passwd","output":"/tmp/x.png"})", "application/json");
        require(r3 && r3->status == 403, "POST /v1/render rejects local paths without --allow-local-paths");
        auto r4 = cli.Post("/v1/images/generations", R"({"prompt":"hi","model":"/etc/passwd"})", "application/json");
        require(r4 && (r4->status == 400 || r4->status == 403),
                "POST /v1/images/generations rejects local model path without --allow-local-paths");
        auto r5 = cli.Post("/v1/images/generations", R"({"prompt":"hi","model":"https://example.com/a.safetensors"})",
                           "application/json");
        require(r5 && (r5->status == 400 || r5->status == 403),
                "POST /v1/images/generations rejects remote URL in model field");
        auto r6 = cli.Post("/v1/videos", R"({"prompt":"hi","model":"/etc/passwd"})", "application/json");
        require(r6 && (r6->status == 400 || r6->status == 403),
                "POST /v1/videos rejects local model path without --allow-local-paths");
        auto r7 = cli.Post("/v1/videos", R"({"prompt":"hi","preview":"/etc/passwd"})", "application/json");
        require(r7 && r7->status == 400, "POST /v1/videos rejects file path in preview over HTTP");
        auto r8 = cli.Post("/v1/videos", R"({"prompt":"hi","preview":"https://example.com/t.safetensors"})",
                           "application/json");
        require(r8 && r8->status == 400, "POST /v1/videos rejects URL in preview over HTTP");
        auto r9 = cli.Post("/v1/videos", R"({"prompt":"hi","preview":"linear","frames":1,"steps":1})",
                           "application/json");
        require(r9 && r9->status == 202, "POST /v1/videos accepts preview=linear over HTTP");
        auto r10 = cli.Post("/v1/videos", R"({"prompt":"hi","preview":true,"frames":1,"steps":1})", "application/json");
        require(r10 && r10->status == 202, "POST /v1/videos accepts boolean preview=true over HTTP");
        auto r11 =
            cli.Post("/v1/videos", R"({"prompt":"hi","preview":false,"frames":1,"steps":1})", "application/json");
        require(r11 && r11->status == 202, "POST /v1/videos accepts boolean preview=false over HTTP");
      }
      {
        auto r = cli.Post("/free", "", "application/json");
        require(r && r->status == 200, "POST /free 200");
      }
      srv.terminate();
      (void)srv.finish();
    }
#ifdef TELA_ASSETS_DIR
    {
      const fs::path tok_dir = fs::path(TELA_ASSETS_DIR) / "qwen2-tokenizer";
      if (fs::is_directory(tok_dir)) {
        const tela::text_encoder::Tokenizer tok(tok_dir);
        const auto ids = tok.encode("a beaver laying on its back flapping its right flipper");
        require(ids.size() >= 8, "qwen2-tokenizer should produce prompt token IDs");
      }
    }
#endif
  } catch (...) {
    std::error_code ec;
    fs::remove_all(scratch, ec);
    throw;
  }
  std::error_code ec;
  fs::remove_all(scratch, ec);
}

}

int main(int argc, char** argv) {
  try {
    test_unit_parsers();
    require(argc >= 2 && argv[1] && argv[1][0] != '\0', "usage: test_vk_cli_parity <path-to-tela-binary>");
    test_cli_binary(fs::path(argv[1]));
    std::printf("vk_cli_parity: PASS\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vk_cli_parity: FAIL: %s\n", e.what());
    return 1;
  }
}
