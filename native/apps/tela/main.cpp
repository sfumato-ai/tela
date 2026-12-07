#include "cli.h"
#include "doctor.h"
#include "h3/engine.h"
#include "preview.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::cli {

std::string usage_text() {
  return
      "usage: tela render [--ref <path>[:<size>][:w<spec>] ...] [--refmod <name|path>[:strength[:copies]] ...] [--shots <@storyboard.json>]\n"
      "                   [--first-frame <path>] [--last-frame <path>] --prompt <text|@file> [--prompt-neg <text|@file>]\n"
      "                   [--size <0.92mp|WxH> | --width <w> --height <h>] [--frames <n>] [--seed <n|-1>]\n"
      "                   [--sampler <lcm|euler|piflow|res_multistep|er_sde|euler_ancestral|dpmpp_2m|dpmpp_2m_sde|dpmpp_3m_sde>] [--steps <n>] [--knots <csv>] [--cfg <float>] [--shift <vid/aud>]\n"
      "                   [--audio forced|generate|none|<path>]\n"
      "                   [--lora none|file[:s[:fold|branch|ref]]]\n"
      "                   [--quant <part>=<type> ...] [--dwd-adapter <path>] [--image-vae auto|off|<path>]\n"
      "                   [--preset <name|path>] [--remake [on|off]] [--pins <\"\"|f0,f1,...>] [--keyframe-until <0..1>]\n"
      "                   [--canvas <path>] [--mask <path>[:invert|:grow=<px>|:feather=<px>]] [--denoise <0..1>] [--diff-diffusion auto|on|off] [--facefix]\n"
      "                   [--cuda-graph off|on|auto] [--capture-hessians <dir>] [--crf <0..51>] [--pix-fmt yuv420p|yuv444p]\n"
      "                   [-o out.mp4|out.png|folder/] [--name <template>]\n"
      "       tela render --request request.safetensors -o latent.safetensors [--quant <part>=<type> ...] [--key value ...]\n"
      "       tela refmod --ref <path>[:<size>] ... -o <name|path> [--name <label>] [--mask <path>] [--concept <type>] [--description <text>] [--retention <0..1|preset>] [--dtype f32|f16|bf16] [--models <dir>] [--device <n>]\n"
      "       tela serve [--models <dir>] [--checkpoint <file> | --preset <file>] [--port 8765 | --listen 127.0.0.1:8765] [--crf <0..51>] [--pix-fmt yuv420p|yuv444p] [--key value ...]\n"
      "       tela doctor [--json] [--device <n>] [--models <dir>]\n"
      "       tela quantize --in <checkpoint> -o <out.safetensors> [--format int4|nvfp4] [--act-scales <file>] [--hessians <dir>] [--hadamard none|16] [--lora ...] [--models <dir>] [--device <n>]\n"
      "       tela --version\n"
      "quant: repeatable --quant <part>=<type>:\n"
      "       dit=bf16|int8|w4a4|w4a8|nvfp4|nvfp4a8  (default: int8; w4a8 for INT4 ckpts; nvfp4 for NVFP4 ckpts)\n"
      "       attn=fp4|fp8|int8  attn-dense=f16|fp4|fp8|int8  attn-sparse=fp4|fp8|int8\n"
      "       vae-video-enc=int8|fp16  vae-video-dec=int8|int8:bf16|int4  text=auto|int8|int4|w4a8|nvfp4|nvfp4a8  (default: auto)\n"
      "ref:   --ref-tokens full|codec[:drop]|pcrg[:drop[:sigma]] [--ref-mask <path|off>] [--ref-vlm-drop on|off] [--ref-cache off|auto|dna|dna:<steps>]\n"
      "       --refmod <name|path>[:strength[:copies]] (bare names search model roots; writes go to $TELA_MODELS/refmods/)\n"
      "vram:  --vram-budget <auto|6gb|8gb|12gb|16gb|24gb|<MiB>mb|<GiB>gb> [--gpu-limit <10..100[%]|off|auto>] [--qkv-chunk <auto|off|N>] [--preload-codecs on|off]\n"
      "       [--window-frames <0|n>] [--window-overlap <0|n>] [--window-rope local|global] [--window-blend auto|average|pin[:carry]|warmup[:steps[:carry]]]\n"
      "output: omit -o (or pass a folder) to auto-name inside $TELA_OUTPUT_DIR (default: ~/tela-output/) using --name / $TELA_OUTPUT_NAME; never overwrites unless TELA_OVERWRITE=1\n"
      "hud:   --preview <auto|on|off> (default auto: live monochrome Sfumato preview HUD on TTY stderr)\n"
      "env:   TELA_MODELS (primary/write root, default ~/.tela/models), COMFYUI_MODELS (read-only fallback, default ~/ComfyUI/models, set off to disable), TELA_CACHE (default ~/.cache/h3), TELA_OUTPUT_DIR (default ~/tela-output), TELA_OUTPUT_NAME, TELA_OVERWRITE, TELA_CRF (default 16), TELA_VRAM_BUDGET, TELA_GPU_LIMIT, TELA_PRELOAD_CODECS, TELA_PREVIEW_PROTO";
}

}

int main(int argc, char** argv) {
  h3::cli::install_cli_signal_handlers();
  try {
    if (argc < 2) h3::cli::usage("the command is `render`, `refmod`, `serve`, `doctor`, or `quantize`");
    const std::string cmd(argv[1]);
    if (cmd == "--version" || cmd == "-V" || cmd == "version") {
      std::printf("sfumato tela %s (abi v%u)\n", H3_VERSION, h3_abi_version());
      return 0;
    }
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      std::printf("sfumato tela %s (abi v%u)\n%s\n", H3_VERSION, h3_abi_version(), h3::cli::usage_text().c_str());
      return 0;
    }
    const std::vector<std::string> rest(argv + 2, argv + argc);
    if (cmd == "render") return h3::cli::render::run(rest);
    if (cmd == "refmod") return h3::cli::refmod::run(rest);
    if (cmd == "serve") return h3::cli::http::run(rest);
    if (cmd == "doctor") return h3::cli::doctor::run(rest);
    if (cmd == "quantize") return h3::cli::quantize::run(rest);
    h3::cli::usage("the command is `render`, `refmod`, `serve`, `doctor`, or `quantize`");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "tela: %s\n", error.what());
    return 1;
  }
}
