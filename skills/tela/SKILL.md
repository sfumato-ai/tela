---
name: tela
version: 0.5.5
description: Run bare-metal MiniMax-H3 and Viggle Remake video, audio, and 16.82 MP image generation with sfumato-ai/tela (Ref2VA, Multi-Ref, Multi-Speaker <Audio 1..N>, RefMod, --shots storyboards, localized inpainting/--facefix, FL2VA T2V+Speech, MiniMax-H3-Image, FastH3 Omni 32-bin PDD, pi-H3 DWD, 9 flow-matching samplers, long-video context windows + :w<spec> scoping, partial --pins, 6-24 GB VRAM streaming, LoRAs, tela quantize for INT4/W4A8 and Blackwell NVFP4, and OpenAI-compatible tela serve + ComfyUI nodes). Use when checking tela readiness, fetching weights, picking precision, composing CLI renders, building RefMods, or driving tela serve over HTTP.
---

# `tela` — Bare-Metal MiniMax-H3 Inference Skill

Zero-Python C++20/CUDA engine ([`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)) for **MiniMax-H3** (`Ref2VA`, `FL2VA`, `MiniMax-H3-Image`, `FastH3 Omni`, `pi-H3`) and **Viggle Remake**.

- **Supported GPUs (ONLY):** NVIDIA RTX 30 / 40 / 50 series — Ampere (`sm_86`), Ada (`sm_89`), and Blackwell (`sm_120` RTX 5090 / RTX PRO 6000, `sm_121` DGX Spark). Linux & Windows, `6–96 GB` VRAM, CUDA 12.8+ driver, `ffmpeg`, `ffprobe`.

## 1. Setup, Multi-Root Models & Auto-Selection

```bash
# One-line install (multi-arch sm_86/sm_89/sm_120 fatbin + automatic tela doctor; override via TELA_VERSION / TELA_INSTALL_DIR)
curl -fsSL https://raw.githubusercontent.com/sfumato-ai/tela/main/install.sh | sh          # Linux x86_64
# PowerShell (Windows x86_64): irm https://raw.githubusercontent.com/sfumato-ai/tela/main/install.ps1 | iex

tela --version       # prints version and C ABI
tela doctor --json   # GPU, compute arch, VRAM, 6-24 GB streaming plan, model roots, cache, ffmpeg
```

Manual archives live on [GitHub Releases](https://github.com/sfumato-ai/tela/releases).

**Multi-root model lookup (zero symlinks needed):** `tela` never auto-downloads weights. Bare filenames search in order: `--models <dir>` (strict single-root isolation, disables fallback) → `$TELA_MODELS` (default `~/.tela/models`, primary root & only write target for `tela refmod`) → `$COMFYUI_MODELS` (read-only fallback; auto-discovers `~/ComfyUI/models`, plus `%USERPROFILE%\Documents\ComfyUI\models` on Windows; accepts a `models/` dir, ComfyUI root, or Windows Portable root; set `COMFYUI_MODELS=off` to disable). Explicit paths (`/abs/...`, `./...`) load directly with zero search.

```bash
export TELA_MODELS="${TELA_MODELS:-$HOME/.tela/models}"
mkdir -p "$TELA_MODELS"/{diffusion_models,text_encoders,vae,loras,refmods}

# Base VAEs (INT8 convrot Video VAE includes full encoder, saving 5.2 GB vs FP16) + 2D Image VAE (for stills)
huggingface-cli download Comfy-Org/MiniMax-H3 \
  vae/minimax_h3_video_vae_int8_convrot.safetensors vae/minimax_h3_audio_vae_fp32.safetensors --local-dir "$TELA_MODELS"
huggingface-cli download ostris/ostris_h3_image_vae ostris_h3_image_vae_fp16.safetensors --local-dir "$TELA_MODELS/vae"

# Qwen3-VL 32B Text Encoder — universal INT4 W4A8 (14.73 GB, 0.49-0.58 s pinned encode on 3090/4090, lower is faster; auto-selected)
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors --local-dir "$TELA_MODELS"
# Blackwell-only (sm_120/sm_121): zero-conversion NVFP4 AWQ (15.69 GB, 0.260 s encode, 1.74x vs INT8; auto-selected)
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors --local-dir "$TELA_MODELS"

# Calibrated 11.8 GB INT4/W4A8 DiT trio (universal RTX 30/40/50); for Blackwell NVFP4 (12.83 GB), use sfumato-ai/MiniMax-H3-NVFP4
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  dit/minimax-h3-ref2va-int4.safetensors dit/minimax-h3-fl2va-int4.safetensors dit/minimax-h3-image-int4.safetensors --local-dir /tmp/h3-dl
mv /tmp/h3-dl/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"

# Optional: Viggle Remake INT4 (11.8 GB, universal); for Blackwell NVFP4 (12.83 GB), use sfumato-ai/Viggle-Remake-NVFP4
huggingface-cli download sfumato-ai/Viggle-Remake-INT4 \
  dit/viggle-remake-swap-int4.safetensors dit/viggle-remake-edit-int4.safetensors --local-dir /tmp/viggle-int4
mv /tmp/viggle-int4/dit/viggle-remake-*.safetensors "$TELA_MODELS/diffusion_models/"

# Optional: FL2VA INT8 base + 8-step Turbo LoRA + Stanford pi-H3 1.5 adapters
huggingface-cli download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors --local-dir "$TELA_MODELS"
huggingface-cli download Lakonik/pi-H3 \
  pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors --local-dir "$TELA_MODELS/loras"

# Optional: NVIDIA AnyFlow 2.0 4-step Apache-2.0 basis LoRAs (ready-to-use .safetensors; upstream .pt from dc-ai/AnyFlow2-LoRA-Collections converts via scripts/convert_anyflow2.py)
huggingface-cli download sfumato-ai/AnyFlow2-H3-safetensors \
  anyflow2_h3_ref2va_33b_4step_bf16.safetensors anyflow2_h3_t2va_33b_4step_bf16.safetensors --local-dir "$TELA_MODELS/loras"

# Optional: CodecOPSD reference-row LoRA (2.62 GB; Ref2VA, needed only for --ref-tokens codec)
huggingface-cli download HikariDawn/CodecOPSD-H3-Ref2VA \
  codecopsd_minimax_h3_ref2va.safetensors --local-dir "$TELA_MODELS/loras"
```

Put `pika_h3_flex_ref2va_v1_bf16.safetensors` in `$TELA_MODELS/loras/` for 6-step Ref2VA/I2V (else use 25-step `--sampler euler --steps 25 --shift 6/3`).

### Precision Auto-Selection & Non-Negotiable Rules

- **DiT & Attention precision:** Auto-selects `dit=w4a8` (4-bit weights, 8-bit activations) for INT4 checkpoints, `dit=nvfp4` (Blackwell 4-bit FP weights) for NVFP4 checkpoints, and `dit=int8` for INT8 checkpoints. On Blackwell (`sm_120`/`sm_121`), pass `--quant dit=nvfp4a8` on the same `12.83 GB` NVFP4 file for 8-bit MXFP8 activations (higher quality than 4-bit), or `--quant attn=fp4` for 4-bit Dense + Spark attention. Never use `dit=w4a4` or `vae-video-dec=int4` (rejected on Blackwell). Attention defaults to `fp8` on Ada/Blackwell and `int8` on Ampere; Video VAE defaults to `int8` (`vae-video-dec=int8:bf16` for BF16 FlashAttention).
- **Text encoder auto-selection (`--quant text=auto`):** Picks `nvfp4_awq` (`text=nvfp4a8`) → `nvfp4` → `int4` (`text=w4a8`) → `int8` → `bf16` on Blackwell, and `int4` (`text=w4a8`) → `int8` → `bf16` on Ampere/Ada.
- **Spark (`--spark on`):** Block-sparse top-k attention that skips low-weight blocks for speed; shared-memory-derived `197,632`-row ceiling keeps single-pass sparse video active up to `651 f` (`27.1 s`) before dense fallback. Passing `--checkpoint` skips `presets/default.txt` and leaves attention dense; always add `--spark on` for video and `>= 8 MP` stills.
- **LoRA rules:** Passing `--checkpoint` skips default preset LoRAs, so **never write redundant `--lora none --lora <file>`** on CLI; use `--lora none` only for zero LoRAs, to drop `--preset default`'s LoRA, or in `tela serve` `"options"` before replacing a startup `--lora`. Modes: `file[:strength[:fold|branch|ref]]` — `:fold` (default, 0 ms overhead, INT8/BF16 only), `:branch` (required on pre-quantized INT4/NVFP4 checkpoints), `:ref` (pruning-only branch). Diffusers and Civitai Kohya LoRAs load natively.
- **9 Flow-Matching samplers & schedules:** 0-history samplers (`lcm`, `euler`, `piflow`, `euler_ancestral`) work in single-pass and all windowing modes (`pin`, `average`, `warmup`). Multistep history samplers (`res_multistep`, `dpmpp_2m`, `dpmpp_2m_sde` = 1-step; `er_sde`, `dpmpp_3m_sde` = 2-step) work in single-pass and `--window-blend pin` only (rejected with blended `average`/`warmup`). Never run 6-step `lcm` with `--lora none`. For 25-step base H3, pass `--sampler euler --steps 25 --shift 6/3` (video) or `--shift 3/3` (stills) instead of hardcoded 26-number `--knots`. `--shift` requires `video/audio` format (`6/3`, `3/3`, `12/3`); explicit `--knots` overrides `--shift` for video while `--shift` still maps `video -> audio` sigmas.
- **Geometry, output & HUD:** `--frames` is `1` (stills) or `17k + 5` (Video VAE temporal stride: `5, 22, 39, 56, 73, 90, 124, 141, 243, 362...`; values `> 1` round up). Explicit `WxH` must be positive multiples of 32. Omit `-o` to auto-save in `$TELA_OUTPUT_DIR` (`~/tela-output/`, never overwrites unless `TELA_OVERWRITE=1`). `.mp4` encodes with `libx264` at `--crf 16` (quality factor, lower = sharper/larger, `0` = lossless) and `--pix-fmt yuv420p`. **Never pass `--preview off`** (leave default `--preview auto` or `--preview on`).

### Official Turbo / Distiller Knots

| Model / Distiller | Steps | Sampler | CFG | `--knots` / Schedule |
|---|---:|---|---:|---|
| **AnyFlow 2.0 Ref2VA** (`--preset anyflow2-ref2va`) | `4` | `euler` | `1.0` | `1.0,0.968944,0.905660,0.705882,0.0` (auto; `--steps 6`/`8` supported) |
| **AnyFlow 2.0 T2VA** (`--preset anyflow2-t2va`) | `4` | `euler` | `1.0` | `1.0,0.967742,0.900000,0.666667,0.0` (auto; `--steps 6`/`8` supported) |
| **Pika H3 Flex** (`Ref2VA` default) | `6` | `lcm` | `1.0` | `1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0` |
| **FastH3 Omni** (32-bin PDD) | `8` | `euler` | `1.0` | auto from checkpoint (`pdd_sigmas`) |
| **pi-H3 1.5** (DWD / Video VAE) | `4` | `piflow` | `1.0` | auto from `--steps 4` (`--shift 12/3`) |
| **Viggle Remake** (`--preset viggle-remake`) | `6` | `euler` | `1.0` | `1.0,0.990476,0.965243,0.923077,0.8,0.631579,0.0` |
| **Base MiniMax-H3** (undistilled) | `32` | `euler` | `4.5–5.0` | auto from `--steps 32` (`--shift 6/3` video, `3/3` stills) |

> **Warning (`default.txt` + `--lora`):** Omitting both `--checkpoint` and `--preset` auto-loads `presets/default.txt` (Singularity + Pika 6-step LoRA + Pika 6-step `--knots`). Passing `--lora <style>` stacks cleanly on Pika, **but passing another turbo/distilled LoRA without `--checkpoint` or `--preset` stacks two turbo LoRAs and inherits Pika's knots.** Always pass `--checkpoint <base>` or `--preset <name>` (or `--lora none` first) when switching turbo/distilled LoRAs.

## 2. Prompting & Canonical Evaluation Assets

Read the official MiniMax-H3 prompting guides before drafting prompts: [Ref2VA guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md), [Base T2VA/FL2VA guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md), and [h3-prompt-writing SKILL.md](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/skills/h3-prompt-writing/SKILL.md).

Never send a one-sentence prompt for `Ref2VA` swaps or multi-reference edits (at `cfg=1.0`, classifier-free guidance off, short prompts often copy `<Video 1>` unchanged). Write the six-section structure to a file and pass `--prompt @/abs/prompt.txt` (image `--ref` maps to `<Picture 1..N>`, video `--ref` maps to `<Video 1..K>`, soundtracks to `<Audio 1..J>`, spoken dialogue in `<d>[English] ...</d>`):

```text
subject_definitions:
<Subject 1>: The woman from <Picture 1>, keeping her exact face, skin tone, hair, and outfit.
summary:
[reference generation] Casual handheld vertical smartphone video of <Subject 1> speaking quietly to camera.
retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, and hair fully_preserved from <Picture 1>.
detailed_description:
[Shot 1] Live-action handheld smartphone footage in soft daylight. <Subject 1> (S1) looks directly into the lens and whispers: <d>[English] You know... I do not exist.</d>
overall_soundscape: Quiet room tone, natural breath, close phone-mic voice.
non_diegetic_music: N/A
```

**Canonical eval assets & benchmark suite:** For A/B benchmarks, quantization parity, and showcase renders, always reuse the locked scenes, prompts, and seeds in [`docs/calibration/canonical_scenes.md`](../../docs/calibration/canonical_scenes.md) (`sfumato-ai/tela-showcase`): **La Dama** turnaround sheet (`dama_sheet_final.png`), **`2 · crush`** (`guide-crush-3s.mp4`, seed `1489`), **`3 · Night Car`** (`drive-car-night-3s.mp4`, seed `1490`), **La Dama Milan Café** (`dama_4mp_milan_cafe.png`, seed `1494`), **La Dama Brooklyn Bridge** (`dama_bridge_source_90f.mp4`, Viggle Remake), and **La Dama Café Base** (`dama_cafe_1mp_base.mp4`, Inpaint canvas). Reproducible benchmark and 300-DPI plotting scripts live in `scripts/plots/` (`plot_common.py`, `bench_speedup_vs_comfyui.py`, `bench_ref2va_scaling.py`, `bench_blackwell_nvfp4.py`, `bench_text_encoder_4bit.py`).

## 3. Core Render Recipes

### Ref2VA Character Swap, Multi-Ref, I2V & Blackwell NVFP4

```bash
# Character swap (universal INT4/W4A8; add --ref-cache auto for DnA source-KV reuse on 1:1 guides)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/sheet.png:0.92mp --ref /abs/guide.mp4 --audio forced --size 0.92mp --seed 1489 \
  --prompt @/abs/swap_prompt.txt -o /abs/swap.mp4

# Multi-Ref / I2V + 32 kHz stereo audio (omit second --ref for single-image I2V)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/character.png:0.92mp --ref /abs/prop.png:512x512 \
  --size 736x1024 --frames 73 --audio generate --seed -1 \
  --prompt @/abs/multiref_prompt.txt -o /abs/multiref.mp4

# Multi-Video Ref2VA (<Picture 1> + <Video 1> + <Video 2>; defaults to --audio generate; pass --guides list.txt for batch)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/sheet.png:0.92mp --ref /abs/v1.mp4 --ref /abs/v2.mp4:0.23mp --frames 73 --seed 1489 \
  --prompt @/abs/multi_video_prompt.txt -o /abs/multi_video.mp4

# Multi-Speaker Discrete Audio Refs (<Audio 1..N> up to 16 tracks; N >= 2 auto-switches to --audio generate, composes with --window-blend warmup:4:5)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/spk1.png:0.92mp --ref /abs/spk2.png:0.92mp --ref /abs/voice1.wav --ref /abs/voice2.wav \
  --size 736x1024 --frames 107 --seed 1489 --prompt @/abs/dialogue.txt -o /abs/dialogue.mp4
```

- **Blackwell NVFP4:** Swap `--checkpoint` to `minimax-h3-ref2va-nvfp4.safetensors` (auto `dit=nvfp4`), plus `--quant attn=fp4` for max speed or `--quant dit=nvfp4a8` for higher fidelity.
- **Audio & token speedups:** Separate audio via `--ref /abs/guide.wav`; silent guide via `--audio generate|none`. Opt-in [DnA](https://arxiv.org/abs/2612.06310) (caches unchanged reference attention keys/values): `--ref-cache auto` (active when ref tokens `>= 35%`), `dna`, or `dna:0,3`. Optional [CodecOPSD](https://arxiv.org/abs/2611.31184) reference-token reduction (off by default, `--ref-tokens full`): reference tokens are the latent tokens of the `--ref` pictures and videos; `--ref-tokens codec` drops the redundant ones, chosen by an H.264 codec (by default at least 70% of each reference video's tokens), and the CodecOPSD `:ref` LoRA, applied only to the kept reference rows, keeps the output close to full references. Always pass both: `--ref-tokens codec --lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref` (download above; [model](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA), [demo Space](https://huggingface.co/spaces/HikariDawn/CodecOPSD-H3-Ref2VA)); codec mode stops with an error without the LoRA.

### Viggle Remake (`--preset viggle-remake`)

`--preset viggle-remake` sets `remake=on`, `lora=none`, `euler`, `cfg=1.0`, 6-step swap knots, `audio=forced`, `megapixels=0.38`, `keyframe-until=0.9`, and `spark=on`. Swap in `viggle-remake-*-nvfp4.safetensors` on Blackwell.

```bash
# Character-sheet swap (lower-res guide :0.28mp cuts 0.57 MP wall time by 27.5% on RTX 3090)
# For 0 raw PNG sheets, replace --ref /abs/sheet.png with --refmod dama (visual RefMods map to <Picture 1>)
tela render --preset viggle-remake --checkpoint viggle-remake-swap-int4.safetensors \
  --ref /abs/source.mp4:0.28mp --ref /abs/sheet.png --size 0.57mp --frames 90 --seed 104 \
  --prompt @/abs/prompt_sheet_swap.txt -o /abs/remake_swap.mp4

# Pinned keyframe edit (for partial pins, use none/off/-/x per entry, e.g. --ref sheet.png --ref frame0.png --pins none,0)
tela render --preset viggle-remake --checkpoint viggle-remake-edit-int4.safetensors \
  --knots 1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0 \
  --ref /abs/edit_source.mp4 --ref /abs/ref1.png --ref /abs/ref2.png --pins 12,190 --frames 226 --seed 0 \
  --prompt @/abs/prompt_edit.txt -o /abs/remake_edit.mp4
```

### T2V, Talking-Head Speech, Keyframes (`FL2VA`), `FastH3 Omni` & `pi-H3 1.5`

```bash
# 25-step base FL2VA + speech (Spark + TeaCache skips redundant denoising steps; never hand-copy shift=3 knots)
tela render \
  --checkpoint minimax-h3-fl2va-int4.safetensors --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 --sampler euler --cfg 1.0 --steps 25 --shift 6/3 \
  --size 736x1312 --frames 362 --audio generate --seed -1 \
  --prompt @/abs/speech_15s_prompt.txt -o /abs/t2v_speech_15s.mp4

# 8-step Turbo FL2VA first/last-frame transition (same file on both = seamless loop; omit both for T2V)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --spark on \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --first-frame /abs/start.png --last-frame /abs/end.png --frames 124 --audio generate --seed -1 \
  --prompt "Smooth handheld camera move from the opening keyframe to the closing keyframe." -o /abs/transition.mp4

# 4-step pi-H3 1.5 DWD (decoder-free pixel output, bypasses Video VAE; for Video VAE mode, pass this same file via --lora)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --spark on \
  --sampler piflow --steps 4 --shift 12/3 --cfg 1.0 \
  --dwd-adapter pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors \
  --width 1280 --height 736 --frames 73 --audio generate --seed 3003 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio." -o /abs/pih3_dwd.mp4

# FastH3 Omni (32-bin PDD audio_out + video_out heads auto-detected; sets euler + cfg=1.0, stays full video+audio)
tela render \
  --checkpoint fasth3_omniref_8step_pruned_int8_convrot.safetensors --spark on \
  --ref /abs/sheet.png:0.92mp --size 736x1312 --frames 73 --steps 8 --shift 6/3 --audio generate --seed 42 \
  --prompt @/abs/omni_prompt.txt -o /abs/fasth3_omni.mp4

# NVIDIA AnyFlow 2.0 4-step continuous-horizon basis (Apache-2.0; sfumato-ai/AnyFlow2-H3-safetensors)
# Auto-configures 4-step euler, cfg=1.0, shift=12/3; pass --steps 6 or 8 to override, :branch on INT4/NVFP4, or bake via tela quantize
tela render --preset anyflow2-ref2va --quant dit=int8 --quant text=int8 \
  --ref /abs/cara-face.png --size 736x1312 --frames 107 --audio generate --seed 42 \
  --prompt @/abs/prompt.txt -o /abs/anyflow2_4step.mp4
```

### Native 16.82 MP Stills (`MiniMax-H3-Image`) & 4–8 MP Stills

Image extensions (`.png`/`.jpg`/`.jpeg`/`.webp`) auto-set `--frames 1` (disabling audio and using the default `--image-vae auto`, which prefers `ostris_h3_image_vae_fp16.safetensors` to avoid 16-pixel patch-grid seams from the Video VAE). `minimax-h3-image-int4` / `-nvfp4` auto-sets the distilled 6-step Euler schedule (`cfg=1.0`, `16mp`).

```bash
# Native 16.82 MP still (omit --ref for pure T2I; swap -nvfp4 on Blackwell)
tela render \
  --checkpoint minimax-h3-image-int4.safetensors --spark on \
  --ref /abs/face.png:640x768 --size 3552x4736 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan." -o /abs/portrait_16mp.png
```

For zero-shot 4–8 MP base Ref2VA stills, swap to `minimax-h3-ref2va-int4.safetensors --sampler euler --steps 25 --shift 3/3 --size 2432x3328`.

### Long Video (`10–60 s+`), `:w<spec>` Scoping & `--window-blend`

Single-pass runs by default whenever VRAM fits (Spark's `197,632`-row ceiling stays sparse up to `651 f` / `27.1 s` single-pass before dense fallback). For explicit multi-window renders (`--window-frames` + `--window-overlap`), pick `--window-blend`:
- `warmup[:steps[:carry]]`: runs `steps` sequential carry-over warmup steps (`auto` = `n - max(1, n/3)`; `carry` >= `5` frames, default `5`), then switches to parallel MultiDiffusion (blended overlapping windows) — **recommend `warmup:4:5` for 10–30 s multi-window videos** to prevent subject ghosting at 0 extra DiT steps (same speed as `average`; works with multi-speaker `--ref voice1.wav --ref voice2.wav`; 0-history samplers only).
- `pin[:carry]`: freezes carried overlap video+audio latents as clean history (`mask=0`, `carry`: `full|auto` or `>= 5` frames; best for unguided speech; supports all 9 samplers including multistep `res_multistep`, `er_sde`, `dpmpp_2m*`, `dpmpp_3m_sde`).
- `average`: parallel MultiDiffusion overlap averaging (best for guided `--ref guide.mp4` swaps; 0-history samplers only). `auto`: `pin` for T2V/I2V, `average` for guided V2V. Split per-window beats with ` || ` (multiline safe) or ` | `; `--window-rope` sets positional time clock (`local` resets per window, `global` stays continuous).
- **Per-window ref scoping (`:w<spec>`) & multi-video windows:** Append `:w0`, `:w0-2`, or `:w0,2` (combinable with `:size` in either order, e.g. `--ref clip.mp4:0.23mp:w0`) to attach an image or video ref and its soundtrack only to those 0-based windows while preserving `<Video K>` / `<Audio K>` / `<Picture K>` indices across beats.

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/sheet.png:0.92mp --ref /abs/intro.mp4:0.23mp:w0 --size 736x1312 --frames 209 --audio generate \
  --window-frames 124 --window-overlap 22 --window-blend warmup:4:5 --window-rope local \
  --prompt "Beat 0 matching <Video 1> || Beat 1 continuation of <Picture 1>" -o /abs/long_scoped.mp4
```

### Native `RefMod` (`tela refmod`, `--refmod`) & Multi-Shot Storyboards (`--shots`)

Pre-encode any `--ref` image, video, or audio once into a reusable `.safetensors` latent module (`ComfyUI-MiniMaxH3Mod` `v1–v5` compatible; `tela refmod` writes `v4` single-item or `v5` 2..256-item bundles to `$TELA_MODELS/refmods/<name>.safetensors`). Reuse at any aspect ratio at `0 ms` VAE ref-encode time; stack multiple `--refmod <name|path>[:strength[:copies]]` (`strength` in `[0, 1]`, `copies` in `1..10`).

```bash
tela refmod --ref /abs/face.png:1mp --concept character --retention fully_preserved \
  --description "Young woman with dark brown hair" -o dama

tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --refmod dama:1.0:1 --size 736x1024 --audio generate --seed 42 \
  --shots @/abs/storyboard.json -o /abs/story.mp4
```

`storyboard.json` accepts a JSON array or `{"shots": [...]}` rendered on one warm engine and concatenated into `-o`. Per-shot keys: `prompt` (required), `prompt_neg`, `frames` or `seconds`, `seed`, `cfg`, `refmod` (string/array), `ref` (string/array), `first_frame` (`"prev"|"chain"|path|"none"`), `last_frame`, `chain` (bool, auto-chains previous shot's last frame when no raw visual ref is set).

### Localized Video & Image Inpainting + `--facefix`

**Exact `--mask` contract:** Standard black-and-white / grayscale image (`.png`/`.jpg`/`.webp`/`.bmp`) or video (`.mp4`/`.mov`/`.mkv`/`.webm`/`.avi`). Read from **RGB luminance (`0.299R + 0.587G + 0.114B`) — NOT PNG alpha**. **White (`255`) = edit**, **Black (`0`) = keep original pixels**, **Gray (`1..254`) = soft transition** that auto-enables Differential Diffusion (`--diff-diffusion auto|on|off`). Inline modifiers: `:invert` (`:inv`), `:grow=<px>`, `:feather=<px>`. Pass **`--audio <canvas.mp4>`** on video inpainting to preserve original audio. Add **`--facefix`** to crop tightly around the mask bounding box, render at full detail (`>= 0.26 MP` or `--size <X>mp`), and blend back into `--canvas`.

```bash
# Masked video inpainting preserving original audio
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --canvas /abs/scene.mp4 --mask /abs/jacket_mask.mp4:grow=8:feather=12 \
  --denoise 0.85 --diff-diffusion auto --audio /abs/scene.mp4 --seed 42 \
  --prompt "Replace the jacket with a tailored crimson velvet coat matching scene lighting." -o /abs/inpaint.mp4

# FaceFix high-detail crop-and-paste on a still
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --canvas /abs/portrait.png --mask /abs/face_mask.png:grow=16:feather=12 --facefix \
  --denoise 0.65 --ref /abs/face_sheet.png:0.92mp --seed 42 \
  --prompt "Sharp natural skin texture and eyes matching <Picture 1>." -o /abs/portrait_facefix.png
```

### Low-VRAM Streaming (`6–16 GB`) & `tela quantize`

- **VRAM streaming (`--vram-budget`):** `auto` keeps all 50/50 DiT blocks in VRAM on `>= 16 GB` cards and adapts on smaller GPUs; `12gb` (`36/50` resident), `8gb` (`17–20/50`), and `6gb` (`0–9/50`, micro-batched VAE, `5.5 GiB` peak, 0 OOM) stream remaining blocks asynchronously from host RAM (`6–8 GB` requires INT4 `w4a8` + `32–64 GB` host RAM).
- **`tela quantize`:** Exports self-contained INT4 (`w4a8`) or Blackwell NVFP4 checkpoints for **DiT** (with `0 ms` folded `--lora`; optional `--act-scales`, `--hessians`, `--hadamard 16` calibration stats/rotation to reduce quantization loss) and **Qwen3-VL 32B text encoders** (auto-detected, no `--lora`; **must pass an explicit `--in` path**, since bare names search `diffusion_models/` only).

```bash
# DiT + folded LoRA -> INT4 (universal) or NVFP4 (Blackwell)
tela quantize --format int4 --in minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 -o /abs/fl2va-turbo-int4.safetensors

# Qwen3-VL 32B INT8/BF16 text encoder -> INT4 W4A8 or Blackwell NVFP4 (explicit --in path required)
tela quantize --format nvfp4 --in "$TELA_MODELS/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors" \
  -o "$TELA_MODELS/text_encoders/qwen3vl_32b_minimax_h3_nvfp4.safetensors"
```

## 4. OpenAI-Compatible `tela serve` & ComfyUI Nodes

Start once for 2+ renders to keep weights, codecs (`preload_codecs=on`), and Qwen3-VL KV prefix cache warm:

```bash
tela serve --checkpoint minimax-h3-ref2va-int4.safetensors --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch --listen 127.0.0.1:8765

curl -fsS http://127.0.0.1:8765/health                       # poll until {"ok":true,"ready":true,...}
curl -fsS http://127.0.0.1:8765/v1/models                     # list checkpoints (GET /v1/models/{id} for one)

# Sync image generation (response_format: b64_json | url -> GET /v1/images/{id}/content)
curl -fsS -X POST http://127.0.0.1:8765/v1/images/generations -H "Content-Type: application/json" \
  -d '{"prompt":"Editorial portrait in Milan","size":"1216x1664","seed":42,"response_format":"url"}'

# Sync image edit (multipart or JSON with image/images/ref; `mask` sets ref_mask; use options canvas/mask for inpainting)
curl -fsS -X POST http://127.0.0.1:8765/v1/images/edits \
  -F "image=@/abs/face.png" -F "prompt=Golden-hour studio portrait of <Picture 1>" -F "size=736x1024"

# Async video lifecycle: POST (JSON "refs" or multipart repeatable video/ref[]) -> poll GET -> download /content -> DELETE
VID=$(curl -fsS -X POST http://127.0.0.1:8765/v1/videos -H "Content-Type: application/json" \
  -d '{"prompt":"Combine <Picture 1>, <Video 1>, and <Video 2>","refs":["/abs/sheet.png:0.92mp","/abs/v1.mp4","/abs/v2.mp4"],"frames":73,"seed":1489}' | jq -r .id)
curl -fsS "http://127.0.0.1:8765/v1/videos/$VID"              # poll until status == "completed"
curl -fsS "http://127.0.0.1:8765/v1/videos/$VID/content" -o /abs/out.mp4
curl -fsS -X DELETE "http://127.0.0.1:8765/v1/videos/$VID"

curl -fsS -X POST http://127.0.0.1:8765/free                  # reclaim VRAM without stopping (~0.5 s restore)
```

- **HTTP contract:** Literal `"prompt"` text only (never `@file`); explicit `Content-Length` required (no chunked transfer); `"seed"` integer (`-1` random); `"options"` array accepts engine `key=value` overrides (`reset`, `device`, `models` rejected). Deprecated `POST /render` (`prompt` + `out`) remains as a compatibility shim.
- **ComfyUI thin nodes (`comfyui/`):** Zero-dependency (`urllib` only, no `pip install`): `ln -s /path/to/tela/comfyui /path/to/ComfyUI/custom_nodes/tela-comfyui`. Provides `TelaImageRender` (`/v1/images/*`) and `TelaVideoRender` (`/v1/videos/*`).

## 5. Upfront Incompatible Flags Matrix

All guards fail fast before weight load or sampling:

- **Hard Model / Physics Limits:**
  - `H3-Image` (`!has_audio`) + `--frames > 1` (image-only; must be `--frames 1`).
  - `--frames 1` (or `.png`/`.jpg`/`.webp`) + `--ref <video>`, `--first-frame`/`--last-frame`, or `--pins`.
  - `--audio forced` + silent input (outside `--remake`) or `>= 2` standalone `--ref <audio>` tracks.
  - `--facefix` + `--first-frame`/`--last-frame` or `--pins` (`--facefix` requires `--canvas` + `--mask`; `--mask` / `--denoise < 1.0` require `--canvas`).
  - `--remake` + `> 1` guide video, `0` guides, `0` ref images/RefMods, `--frames 1`, or `--first-frame`/`--last-frame` (use `--pins`; explicit `--checkpoint` required).
  - Windowed render + `--dwd-adapter` (DWD decodes single-pass only).
  - Blended windowing (`--window-blend average` or `warmup`) + multistep samplers (`res_multistep`, `er_sde`, `dpmpp_2m`, `dpmpp_2m_sde`, `dpmpp_3m_sde` — use `--window-blend pin` or a 0-history sampler `lcm`, `euler`, `piflow`, `euler_ancestral`).
- **Current `tela` Limits:**
  - Windowed render + `--cfg > 1.0`, or `--keyframe-until > 0` (with active keyframes/pins), or guide with `--ref-tokens codec`/`pcrg` or `--ref-mask` (`--ref-cache` and `--step-cache` auto-disable in windowed mode).
  - Multi-video (`>= 2` `--ref <video>`) + `--ref-tokens pcrg` or `--ref-mask`.
  - `--first-frame`/`--last-frame` + raw `--ref` image/video (or `--pins`); `--guides <list.txt>` + `--ref <video>`.

## 6. Compact Flag & Environment Quick-Reference

**Subcommands:** `tela render [flags]` (`--request req.safetensors -o latent.safetensors`) | `tela refmod --ref path[:size] ... -o name|path [--name] [--mask] [--concept] [--description] [--retention] [--max-seconds] [--frames] [--dtype f32|f16|bf16] [--size]` | `tela serve [--listen host:port | --port N] [flags]` | `tela doctor [--json] [--device N] [--models dir]` | `tela quantize --in ckpt -o out.safetensors [--format int4|nvfp4] [--act-scales path] [--hessians dir] [--hadamard none|16] [--lora ...]` | `tela --version`

| Flag | Default | Verified Values & Notes |
|---|---|---|
| `--models`, `--preset`, `--checkpoint` | multi-root, `default`, auto | `--models` isolates one root; named presets include `anyflow2-ref2va`, `anyflow2-t2va`, `viggle-remake`; setting `--checkpoint` or `--preset` skips `default.txt` (add `--spark on`) |
| `--ref <path[:size][:w<spec>]>` | none (repeatable) | Image (`<Picture 1..N>`, `:WxH` or `:Xmp`), video (`<Video 1..K>`, `:Xmp`, up to 16), audio (`.wav`/`.mp3`/`.flac`/`.ogg`/`.m4a`, up to 16 discrete `<Audio 1..N>`, `N>=2` auto `--audio generate`); `:w0`/`:w0-2`/`:w0,2` scopes to 0-based windows |
| `--refmod <spec>`, `--shots <@file>` | none, off | `--refmod name\|path[:strength[:copies]]` (`none`/`off` clears); `--shots @storyboard.json` |
| `--canvas`, `--mask`, `--denoise`, `--diff-diffusion`, `--facefix` | off, off, `1.0`, `auto`, `off` | `--mask path[:invert\|:grow=N\|:feather=N]` (RGB luma, white=edit); `--denoise (0..1]`; `--diff-diffusion auto\|on\|off` |
| `--first-frame`, `--last-frame` | off | FL2VA keyframes (`--frames >= 5`, mutually exclusive with `--ref` images/video) |
| `--remake`, `--pins`, `--keyframe-until` | `off`, empty, `0.0` | Viggle Remake (`--preset viggle-remake` sets `on`, `0.9`); `--pins 12,184` pins `--ref` images (`none`/`off`/`-`/`x` leaves entry unpinned, e.g. `--pins none,0`) |
| `--prompt`, `--prompt-neg`, `-o`, `--name` | required, empty, auto | `@file` CLI-only; `--prompt-neg` active when `--cfg > 1.0`; `--crf 0..51` (`16`), `--pix-fmt yuv420p\|yuv444p` |
| `--size`, `--width`/`--height`, `--frames`, `--seed` | `0.92mp`, auto, `73`/guide/`1`, `0` | Multiples of 32; `--frames`: `1` (stills) or `17k+5`; `--seed -1` random |
| `--audio`, `--sampler`, `--steps`, `--knots`, `--cfg`, `--shift` | `forced`/`generate`/`none`, `lcm`, sched, Pika, `1.0`, `12/3` | `--audio forced\|generate\|none\|<path>`; 9 samplers: 0-history `lcm\|euler\|piflow\|euler_ancestral` + multistep `res_multistep\|er_sde\|dpmpp_2m\|dpmpp_2m_sde\|dpmpp_3m_sde`; `--shift V/A` (`6/3` FL2VA, `3/3` stills) |
| `--quant <part>=<type>` | auto per ckpt | `dit=bf16\|int8\|w4a4\|w4a8\|nvfp4\|nvfp4a8`, `attn=fp4\|fp8\|int8`, `attn-dense=f16\|fp4\|fp8\|int8`, `attn-sparse=fp4\|fp8\|int8`, `vae-video-enc=int8\|fp16`, `vae-video-dec=int8\|int8:bf16\|int4`, `text=auto\|int8\|int4\|w4a8\|nvfp4\|nvfp4a8` |
| `--lora`, `--dwd-adapter`, `--image-vae` | `none*`, off, `auto` | `--lora file[:s[:fold\|branch\|ref]]\|none`; `--dwd-adapter` (`pi-H3`); `--image-vae auto\|off\|path` |
| `--spark`, `--step-cache`, `--cuda-graph` | `off*`, `off`, `off` | Spark (`197,632`-row / `651 f` ceiling): `--spark-topk` (`0.2`), `--spark-warmup` (`0.2`), `--spark-min-rows` (`12288`), `--spark-tau` (`1.0`); `--step-cache off\|reuse\|tea\|taylor\|reuse+tea\|reuse+taylor` (`--step-cache-thresh 0.22`); `--cuda-graph off\|on\|auto` |
| `--ref-tokens`, `--ref-mask`, `--ref-vlm-drop`, `--ref-cache` | `full`, off, `on`, `off` | `full\|codec[:drop\|threshold]\|pcrg[:drop[:sigma]]` (`codec` = CodecOPSD, needs its `:ref` LoRA); `--ref-cache off\|auto\|dna\|dna:<steps>` |
| `--vram-budget`, `--gpu-limit`, `--qkv-chunk`, `--window-*` | `auto`, `100`, `auto`, `0/0/auto/local` | `--vram-budget auto\|6gb..24gb\|<N>mb\|<N>gb`; `--gpu-limit <10..100[%]\|off\|auto>` (closed-loop duty pacing); `--qkv-chunk auto\|off\|<mult-64>`; `--window-blend auto\|average\|pin[:carry]\|warmup[:steps[:carry]]`; `--window-rope local\|global` |
| `--encode-cache`, `--preload-codecs`, `--preview`, `--device` | `on`, `off` (`on` serve), `auto`, `0` | Never pass `--preview off`; `--text-encoder`, `--video-vae`, `--video-vae-decode`, `--audio-vae`, `--tokenizer`, `--capture-hessians` |

`*` Omitting both `--checkpoint` and `--preset` loads `presets/default.txt` (`spark=on`, Pika 6-step LoRA, 6-step knots).

**Env vars** (CLI flags override env): `TELA_MODELS` (`~/.tela/models`), `COMFYUI_MODELS` (`~/ComfyUI/models`, `off` disables), `TELA_CACHE` (`~/.cache/h3`), `TELA_OUTPUT_DIR` (`~/tela-output`), `TELA_OUTPUT_NAME`, `TELA_OVERWRITE`, `TELA_CRF` (`16`), `TELA_VRAM_BUDGET` (`auto`), `TELA_GPU_LIMIT` (`100`), `TELA_PRELOAD_CODECS` (`off`), `TELA_PREVIEW_PROTO` (`auto|kitty|ansi`), `NO_COLOR`.

**Prompt & Speech Gate (mandatory):** Never ask MiniMax-H3 to speak/talk/sing in a language without exact verbatim lines inside `<d>[Language] ...</d>` with `(S1)` (otherwise H3 generates gibberish audio). Always use the 6-section H3 template (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description` with `[Shot 1]`, `overall_soundscape`, `non_diegetic_music`). For photorealistic human video, avoid golden-hour glow, shallow bokeh, and fake freckles; use flat/cool overcast daylight, deep phone focus, matte exposure, and optional `MMH3-RealismSlider-V1.safetensors:0.5`.
