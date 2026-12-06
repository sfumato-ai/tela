---
name: tela
description: Run bare-metal MiniMax-H3 and Viggle Remake video, audio, and 16.82 MP image generation with the sfumato-ai/tela C++20/CUDA engine (Ref2VA, Multi-Ref, RefMod, --shots storyboards, localized inpainting/--facefix, I2V+Audio, FL2VA T2V+Speech, MiniMax-H3-Image, pi-H3 DWD, MultiDiffusion long video, 6-24 GB VRAM streaming, LoRAs, tela quantize for INT4/W4A8 and Blackwell NVFP4, and persistent tela serve HTTP daemon). Use whenever checking tela readiness, fetching MiniMax-H3 or Viggle Remake weights, choosing INT8 vs W4A8 vs Blackwell NVFP4 precision, composing CLI renders, building RefMods, or driving tela serve over HTTP.
---

# `tela` — Bare-Metal MiniMax-H3 Inference Skill

Zero-Python C++20/CUDA engine ([`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)) for **MiniMax-H3** (`Ref2VA`, `FL2VA`, `MiniMax-H3-Image`, `pi-H3`) on NVIDIA GPUs (**6–96 GB VRAM**, `sm_86` / `sm_89` / `sm_120` / `sm_121`, Linux & Windows).

## Quick Orientation & Defaults

### Readiness, Install & Weights

```bash
tela --version       # sfumato tela 0.4.27 (abi v2)
tela doctor --json   # GPU, sm_arch, VRAM, 6-24 GB residency, models, cache, ffmpeg/ffprobe
```

Prebuilt releases (`https://github.com/sfumato-ai/tela/releases`, needs NVIDIA CUDA 12.8+ driver, `ffmpeg`, `ffprobe`): `tar -xzf tela-linux-x86_64.tar.gz -C ~/.local && export PATH="$HOME/.local/bin:$PATH"`.

`tela` never auto-downloads weights. Model root order: `--models <dir>` -> `$TELA_MODELS` -> `~/.tela/models` -> `~/ComfyUI/models` (ComfyUI symlink: `mkdir -p ~/.tela && ln -s ~/ComfyUI/models ~/.tela/models`).

```bash
export TELA_MODELS="${TELA_MODELS:-$HOME/.tela/models}"
mkdir -p "$TELA_MODELS"/{diffusion_models,text_encoders,vae,loras,refmods}

# Base stack (Qwen3-VL 32B + Video VAE INT8 convrot + BigVGAN Audio VAE)
# minimax_h3_video_vae_fp16.safetensors is optional (5.2 GB saved): int8_convrot includes full encoder weights
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors --local-dir "$TELA_MODELS"

# Calibrated 11.8 GB Sfumato INT4/W4A8 DiT checkpoints (universal sm_86/sm_89/sm_120/sm_121, ~1.1 s load)
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  dit/minimax-h3-ref2va-int4.safetensors dit/minimax-h3-fl2va-int4.safetensors \
  dit/minimax-h3-image-int4.safetensors --local-dir /tmp/h3-dl
mv /tmp/h3-dl/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"

# Optional: Blackwell-only (sm_120 RTX 5090 / RTX PRO 6000 & sm_121 DGX Spark) 12.83 GB NVFP4 checkpoints
huggingface-cli download sfumato-ai/MiniMax-H3-NVFP4 \
  dit/minimax-h3-ref2va-nvfp4.safetensors dit/minimax-h3-fl2va-nvfp4.safetensors \
  dit/minimax-h3-image-nvfp4.safetensors --local-dir /tmp/h3-nvfp4
mv /tmp/h3-nvfp4/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"

# 2D Image VAE (required for H3-Image, auto-preferred for all stills)
huggingface-cli download ostris/ostris_h3_image_vae ostris_h3_image_vae_fp16.safetensors --local-dir "$TELA_MODELS/vae"
# Optional official fallback: Comfy-Org/MiniMax-H3-Image vae/minimax_h3_image_vae_fp16.safetensors -> $TELA_MODELS/vae/

# Optional: FL2VA INT8 oracle + 8-step Turbo LoRA + Stanford pi-H3 1.5 DWD adapters
huggingface-cli download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors --local-dir "$TELA_MODELS"
huggingface-cli download Lakonik/pi-H3 \
  pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors \
  pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors \
  --local-dir "$TELA_MODELS/loras"

# Optional: Viggle Remake calibrated INT4/W4A8 (11.78 GB, universal) & Blackwell NVFP4 (12.83 GB) checkpoints
huggingface-cli download sfumato-ai/Viggle-Remake-INT4 \
  dit/viggle-remake-swap-int4.safetensors \
  dit/viggle-remake-edit-int4.safetensors --local-dir /tmp/viggle-int4
mv /tmp/viggle-int4/dit/viggle-remake-*.safetensors "$TELA_MODELS/diffusion_models/"

# Optional Blackwell-only (sm_120/sm_121) 12.83 GB Viggle Remake NVFP4 checkpoints
huggingface-cli download sfumato-ai/Viggle-Remake-NVFP4 \
  dit/viggle-remake-swap-nvfp4.safetensors \
  dit/viggle-remake-edit-nvfp4.safetensors --local-dir /tmp/viggle-nvfp4
mv /tmp/viggle-nvfp4/dit/viggle-remake-*.safetensors "$TELA_MODELS/diffusion_models/"

# Optional 21 GB Viggle Remake INT8 oracle checkpoints
huggingface-cli download Viggle/Viggle-Remake \
  int8/viggle_remake_swap_pruned_int8_convrot.safetensors \
  int8/viggle_remake_edit_pruned_int8_convrot.safetensors --local-dir /tmp/viggle-dl
mv /tmp/viggle-dl/int8/viggle_remake_*.safetensors "$TELA_MODELS/diffusion_models/"
```

Put `pika_h3_flex_ref2va_v1_bf16.safetensors` in `$TELA_MODELS/loras/` for 6-step Ref2VA/I2V (else use 25-step `--sampler euler --lora none`). Optional 21 GB Ref2VA oracle (`Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors`) goes in `$TELA_MODELS/diffusion_models/`.

### Defaults & Rules (Verified Against `main`)

- **Precision & checkpoint auto-selection:** `dit=int8` for INT8 checkpoints, **`dit=w4a8` automatically** for self-contained INT4 checkpoints (`minimax-h3-*-int4.safetensors`), and **`dit=nvfp4` automatically** on Blackwell (`sm_120` RTX 5090 / RTX PRO 6000, `sm_121` DGX Spark) for NVFP4 checkpoints (`minimax-h3-*-nvfp4.safetensors`, `12.83 GB`). Pass **`--quant dit=nvfp4a8`** on the same `12.83 GB` NVFP4 checkpoint for 8-bit MXFP8 activations (`W4A8-FP`, higher fidelity), or **`--quant attn=fp4`** (or `attn-dense=fp4` / `attn-sparse=fp4`) on Blackwell for micro-scaled NVFP4 Dense + Spark attention. On Blackwell you can also pass `--quant dit=nvfp4` or `dit=nvfp4a8` with an INT8/BF16 checkpoint to fold `:fold` LoRAs and quantize on the fly at load time. Loading an NVFP4 checkpoint or passing `dit=nvfp4`/`dit=nvfp4a8`/`attn=fp4` outside `sm_120`/`sm_121` fails fast with an actionable error. `vae-video-dec=int8` (INT8 linear + INT8 self-attention, default; pass `vae-video-dec=int8:bf16` for BF16 FlashAttention), `vae-video-enc=int8`, `text=int8`; `attn-dense`/`attn-sparse`=`fp8` on `sm_89+` (`int8` on `sm_86`, or set both via `attn=fp4|fp8|int8`). Do not use or recommend `dit=w4a4`: `dit=w4a4` and `vae-video-dec=int4` (`s4x4` MMA) are rejected on `sm_90+`.
- **Spark (`--spark on`):** Enabled in `presets/default.txt` only when `--checkpoint` and `--preset` are omitted. Passing `--checkpoint` skips `presets/default.txt` and leaves attention **dense**; always pass `--spark on` for video and `>= 8 MP` stills.
- **Stills VAE (`--image-vae auto`):** On `--frames 1` stills, prefers `ostris_h3_image_vae_fp16.safetensors` (cuts 16 px ViT seams at 0 ms extra decode cost), falling back to `minimax_h3_image_vae_fp16.safetensors`, then 3D Video VAE. Video always uses 3D Video VAE with seam-free 2D pixel-feathered tile blending.
- **Frame grid & size:** Valid `--frames` are `1` (stills) or `17k + 5` (`5`, `22`, `39`, `56`, `73`, `90`, `124`, `141`, `243`, `362`, `481`, `597`; values `> 1` round up). Explicit `WxH` must be positive multiples of 32.
- **MP4 encoding & other defaults:** `.mp4` encodes with `libx264` at `--crf 16` (`$TELA_CRF`, `0..51`, `0` = lossless) and `--pix-fmt yuv420p` (`yuv420p|yuv444p`), settable on both `tela render` and `tela serve` (and per request via JSON `crf` / `pix_fmt`). `--step-cache off`, `--window-blend auto`, `--qkv-chunk auto`, `--vram-budget auto`, `--seed 0` (`-1` random). Image `--ref` maps to `<Picture 1..N>`, guide video `--ref` to `<Video 1>`.
- **Agent hygiene:** Omit `-o` to auto-save in `$TELA_OUTPUT_DIR` (`~/tela-output/`) using `--name` / `TELA_OUTPUT_NAME` (default `%date:yyyy-MM-dd%_%counter%_%guide%_%prompt%_s%seed%`, never overwrites unless `TELA_OVERWRITE=1`). Logs write to `stderr` (only `doctor`, `--version`, `--help` use `stdout`). `@/abs/file.txt` works on CLI only. Clean exit on `SIGINT` (130) / `SIGTERM` (143).

### Prompting Rules (Read Official Guides First)

Read the official MiniMax-H3 prompting guides before drafting prompts:
- Ref2VA full-reference guide: `https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md`
- Base T2VA / I2VA / FL2VA guide: `https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md`
- Official prompt-writing skill: `https://github.com/MiniMax-AI/MiniMax-H3/blob/main/skills/h3-prompt-writing/SKILL.md`

Never send a one-sentence prompt for `Ref2VA` swaps or multi-reference edits. At `cfg=1.0` with distilled LoRAs, short prompts often collapse into copying `<Video 1>` unchanged. Write the six-section structure to a file and pass `--prompt @/abs/prompt.txt`:

```text
subject_definitions:
<Subject 1>: The young woman from <Picture 1>, keeping her exact face, eyes, eyebrows, nose, lips, skin tone, and dark brown hair.

summary:
[reference generation] Casual handheld vertical front-facing iPhone video of <Subject 1> lying on an unmade bed in a normal apartment bedroom, leaning close to the phone camera to whisper.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, natural skin, and hair fully_preserved from <Picture 1>.

detailed_description:
[Shot 1] Live-action, casual unedited vertical front-facing iPhone selfie video. <Subject 1> (S1), wearing a plain dark grey cotton t-shirt, lies on her stomach propped on her elbows on an unmade white bed in a slightly cluttered ordinary bedroom lit by flat overcast daylight from a window off to the side. The front camera has deep focus so the plain wall, nightstand, and messy sheets remain clearly visible, with slight natural handheld shake and matte, low-contrast phone exposure. She looks straight into the lens with a relaxed, neutral expression, then shifts slightly forward on the bed so her face comes close to the phone. (S1), speaking in a quiet, natural, breathy whisper close to the phone mic says: <d>[English] You know... I do not exist.</d> She stays still for a brief moment looking calmly at the camera.

overall_soundscape: Quiet apartment room tone, soft rustle of bedsheets, natural breath before speaking, close phone-mic voice proximity.

non_diegetic_music: N/A
```

For multi-ref video swaps (`<Picture 1>` + `<Picture 2>` + `<Video 1>`), add explicit `retention_analysis` lines for every reference (`fully_preserved` for identity, `attribute_transfer` or `reference` for `<Video 1>` motion, `fully_copy` for `<Audio 1>`).

## Task 1: Ref2VA Character Swap (Video + Face Sheet)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/sheet.png:0.92mp --ref /abs/guide.mp4 --audio forced --size 0.92mp --seed 1489 \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, preserving her facial structure, clothing, motion, and lighting." \
  -o /abs/swap.mp4
```

- Separate audio: `--ref /abs/guide.wav`. Silent guide video: use `--audio generate` or `--audio none`.
- Opt-in reference-token pruning: add `--ref-tokens codec` and `--lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref`.
- Opt-in [DnA](https://arxiv.org/abs/2612.06310) source-KV caching ([project page](https://cornell-vailab.github.io/DnA/)): add `--ref-cache auto` (activates when reusable ref tokens are `>= 35%`, e.g. 1:1 `--ref guide.mp4:0.92mp`), `--ref-cache dna` (`{0}` for `<= 8` steps, `{0, steps/2}` for `> 8` steps), or `--ref-cache dna:0,3`. Stacks with `--spark on` (`1.17×` DiT on 21% ref Crush, `1.45×–1.47×` DiT on 45–46% full-res Ref2VA on RTX 3090).
- [Viggle Remake](https://huggingface.co/Viggle/Viggle-Remake) 6-step swap & edit: use calibrated `sfumato-ai/Viggle-Remake-INT4` (`viggle-remake-swap-int4.safetensors` / `viggle-remake-edit-int4.safetensors`, `11.78 GB`, `--quant dit=w4a8`) universally, `sfumato-ai/Viggle-Remake-NVFP4` (`12.83 GB`, auto `dit=nvfp4`) on Blackwell (`sm_120`/`sm_121`), or the `21 GB` INT8 oracle. `--preset viggle-remake` sets `remake=on`, `euler`, `cfg=1.0`, 6-step swap knots, `audio=forced`, `megapixels=0.38`, `keyframe-until=0.9`, and `spark=on`. Omit `--pins` for character-sheet swaps, pass `--ref /abs/guide.mp4:0.28mp --size 0.57mp` to cut `0.57 MP` wall time by `27.5%` on RTX 3090 vs a 1:1 guide, or pass `--pins 12,184` for painted keyframes (`--keyframe-until 0.9` releases keyframes at step 4; JSON `/render` fields: `preset`, `remake`, `pins`, `keyframe_until`).

```bash
# 1a. Viggle Remake character-sheet swap at 0.57 MP with lower-res guide (11.78 GB W4A8; -27.5% wall time)
tela render --preset viggle-remake \
  --checkpoint viggle-remake-swap-int4.safetensors --quant dit=w4a8 \
  --ref /abs/source.mp4:0.28mp --ref /abs/sheet.png --size 0.57mp --frames 90 --seed 104 \
  --prompt @/abs/prompt_sheet_swap.txt -o /abs/remake_swap.mp4

# 1b. Viggle Remake pinned keyframe swap (preset sets --keyframe-until 0.9)
tela render --preset viggle-remake \
  --checkpoint viggle-remake-swap-int4.safetensors --quant dit=w4a8 \
  --ref /abs/source.mp4 --ref /abs/ref1.png --ref /abs/ref2.png --pins 12,184 --frames 226 --seed 0 \
  --prompt @/abs/prompt_pinned.txt -o /abs/remake_pinned.mp4

# 1c. Viggle Remake video editing (viggle-remake-edit-int4 + official edit sigma knots)
tela render --preset viggle-remake \
  --checkpoint viggle-remake-edit-int4.safetensors --quant dit=w4a8 \
  --knots 1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0 \
  --ref /abs/edit_source.mp4 --ref /abs/edit_ref1.png --ref /abs/edit_ref2.png --pins 12,190 --frames 226 --seed 0 \
  --prompt @/abs/prompt_edit.txt -o /abs/remake_edit.mp4
```

## Task 2: Multi-Ref Compositional Video (`<Picture 1>`, `<Picture 2>`, ...)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/character.png:0.92mp --ref /abs/prop.png:512x512 \
  --size 736x1024 --frames 73 --audio generate --seed -1 \
  --prompt "The woman from <Picture 1> holds the prop from <Picture 2> at a sunlit cafe." \
  -o /abs/multiref.mp4
```

## Task 3: Image-to-Video + 32 kHz Stereo Audio

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/start_frame.png:736x1024 --size 736x1024 --frames 73 --audio generate --seed -1 \
  --prompt "Animate <Picture 1>: subtle natural smile and gentle breeze in her hair, soft street ambience." \
  -o /abs/i2v.mp4
```

## Task 4: Text-to-Video & Synchronized Talking-Head Speech

Use `FL2VA` for zero-ref T2V and speech (reserve `Ref2VA` for `--ref` inputs). Wrap spoken dialogue in `<d>[English] ...</d>`.

```bash
# 4a. 8-Step Turbo T2V + Audio (FL2VA INT8 + LightX2V LoRA)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant vae-video-dec=int8 --spark on \
  --lora none --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --size 1280x704 --frames 73 --audio generate --seed -1 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio." \
  -o /abs/t2v_turbo.mp4

# 4b. 25-Step Base FL2VA + Speech (11.78 GB W4A8, 50/50 resident up to 25 s on 24 GB + Spark + TeaCache)
# Use --steps 25 --shift 6/3 (never hand-copied shift=3 --knots, which mismatches --shift 6/3 audio mapping)
# TeaCache activates on steps >= 12 (protects 24% warmup + 20% cooldown for lip-sync, 0 extra VRAM)
tela render \
  --checkpoint minimax-h3-fl2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 --step-cache tea --step-cache-thresh 0.30 \
  --lora none --sampler euler --cfg 1.0 --steps 25 --shift 6/3 \
  --size 736x1312 --frames 362 --audio generate --seed -1 \
  --prompt @/abs/speech_15s_prompt.txt -o /abs/t2v_speech_15s.mp4
# 4c. FL2VA First/Last-Frame Keyframe Conditioning (first+last, seamless loop, first-only, or last-only)
# Requires an FL2VA checkpoint and --frames >= 5; mutually exclusive with --ref images/video; infers canvas when --size is omitted.
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant vae-video-dec=int8 --spark on \
  --lora none --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --first-frame /abs/start.png --last-frame /abs/end.png --frames 124 --audio generate --seed -1 \
  --prompt "Smooth handheld camera move from the opening keyframe to the closing keyframe." \
  -o /abs/fl2va_transition.mp4
```

Pass the same image to `--first-frame` and `--last-frame` for a seamless loop (encoded once), omit `--last-frame` for first-frame I2V, or omit `--first-frame` for last-frame arrival.

## Task 5: Native 16.82 MP Stills (`MiniMax-H3-Image`) & 4–8 MP Stills

Image extensions (`.png`/`.jpg`/`.jpeg`/`.webp`) auto-set `--frames 1 --audio none` and `--image-vae auto`. `minimax-h3-image-int4.safetensors` auto-sets 6-step PDD knots, `euler`, `cfg=1.0`, `16mp` (`13.1 GiB` peak VRAM, ~4× faster than 25-step video checkpoints).

```bash
# 5a. Native 16.82 MP still with MiniMax-H3-Image (omit --ref for pure T2I)
tela render \
  --checkpoint minimax-h3-image-int4.safetensors --quant dit=w4a8 --spark on --lora none --image-vae auto \
  --ref /abs/face.png:640x768 --size 3552x4736 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan." \
  -o /abs/portrait_16mp.png

# 5b. 4-8 MP Zero-Shot Ref-to-Image (Ref2VA INT8 25-step Euler: 1728x2368 = 4 MP, 2432x3328 = 8 MP)
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --spark on --frames 1 --audio none --image-vae auto \
  --lora none --sampler euler --cfg 1.0 --steps 25 --shift 3/3 \
  --ref /abs/face.png:640x768 --size 2432x3328 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> at a Milanese sidewalk cafe." \
  -o /abs/portrait_8mp.png

# 5c. Fast 6-step 2-4 MP T2I (W4A8 + Pika LoRA)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --frames 1 --audio none --image-vae auto \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --size 1216x1664 --seed -1 --prompt "Editorial monochrome portrait, soft north window light, 50mm f/1.8" \
  -o /abs/fast_2mp.png
```

Pass `--image-vae minimax_h3_image_vae_fp16.safetensors` for official VAE parity, or `--image-vae off` for 3D Video VAE.

## Task 6: Long Video (10 s–60 s+) with Context Windows

- Single-pass runs by default whenever VRAM fits (up to ~15–25 s on 24 GB GPUs); auto-windowing triggers only on VRAM overflow.
- `--window-blend auto` selects **`pin`** (sequential `mask=0` overlap + 75 ms audio crossfade, no speech ghosting) for unguided T2V/I2V, and **`average`** (MultiDiffusion pyramid blending) for guided `--ref <guide.mp4>` V2V swaps.
- Split per-window beats with **` || `** (multiline safe, works in `@script.txt`) or **` | `** (single-paragraph); prompts without delimiters repeat unchanged across windows.

```bash
# Guided 10s-60s+ V2V swap (auto -> average)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --window-frames 141 --window-overlap 39 --window-blend auto --window-rope local \
  --ref /abs/sheet.png:0.92mp --ref /abs/guide_10s.mp4 --audio forced \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, preserving motion and lighting." \
  -o /abs/long_swap.mp4

# Unguided talking-head with per-window " || " beats (auto -> pin)
tela render \
  --checkpoint minimax-h3-fl2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora none --sampler euler --cfg 1.0 --steps 25 --shift 6/3 \
  --size 576x1024 --frames 141 --audio generate \
  --window-frames 90 --window-overlap 22 --window-blend pin \
  --prompt "Beat 1 visual + <d>[English] First line of speech.</d> || Beat 2 visual + <d>[English] Second line of speech.</d>" \
  -o /abs/long_talking.mp4
```

## Task 6b: RefMod (`tela refmod`, `--refmod`) & Multi-Shot Storyboards (`--shots`)

Pre-encode any `--ref` image, video, or audio into a reusable `.safetensors` RefMod latent module (`v4` single item, `v5` bundle up to 256 items). Bare names save to and resolve from `$TELA_MODELS/refmods/<name>.safetensors`.

```bash
# Build a RefMod (saves to $TELA_MODELS/refmods/dama.safetensors)
tela refmod \
  --ref /abs/face.png:1mp --concept character --retention fully_preserved \
  --description "Young woman with dark brown hair" -o dama

# Render with --refmod <name|path>[:strength[:copies]] (strength in [0, 1], copies in 1..10)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --refmod dama:1.0:1 --size 736x1024 --frames 73 --audio generate --seed -1 \
  --prompt "Handheld video of the woman walking through a sunlit courtyard." \
  -o /abs/dama_walk.mp4

# Viggle Remake swap using --refmod directly (visual RefMods count as <Picture 1>, 0 raw PNG sheets needed)
tela render --preset viggle-remake \
  --checkpoint viggle-remake-swap-int4.safetensors --quant dit=w4a8 \
  --ref /abs/source.mp4:0.28mp --refmod dama --size 0.57mp --seed 104 \
  --prompt @/abs/prompt_sheet_swap.txt -o /abs/remake_refmod_swap.mp4

# Multi-shot storyboard (--shots @storyboard.json keeps engine warm and concats shots)
# JSON array or {"shots":[...]} with per-shot: prompt, prompt_neg, frames|seconds, seed, cfg, refmod, ref, first_frame ("prev"|"chain"|path|"none"), last_frame, chain (bool)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --refmod dama --size 736x1024 --audio generate --seed 42 \
  --shots @/abs/storyboard.json -o /abs/story.mp4
```

## Task 6c: Localized Inpainting & FaceFix (`--canvas`, `--mask`, `--denoise`, `--diff-diffusion`, `--facefix`)

Edit an existing image or video with `--canvas <path>` and an optional white-is-edit `--mask <path>[:invert|:grow=<px>|:feather=<px>]`. Lower `--denoise` (`0 < d <= 1`, default `1.0`) to keep more structure; soft/feathered masks auto-enable Differential Diffusion (`--diff-diffusion auto|on|off`). Add `--facefix` to crop tightly around the mask bbox, render at full detail (`>= 0.26 MP` or `--size`), and blend back into the original canvas.

```bash
# Masked video inpainting with feathered mask + Differential Diffusion
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --canvas /abs/scene.mp4 --mask /abs/jacket_mask.mp4:grow=8:feather=12 \
  --denoise 0.85 --diff-diffusion auto --audio forced --seed 42 \
  --prompt "Replace the jacket with a tailored crimson velvet coat matching scene lighting." \
  -o /abs/inpaint_jacket.mp4

# FaceFix high-detail crop-and-paste on a still portrait
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --image-vae auto \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --canvas /abs/portrait.png --mask /abs/face_mask.png:grow=16:feather=12 --facefix \
  --denoise 0.65 --ref /abs/face_sheet.png:0.92mp --frames 1 --seed 42 \
  --prompt "Sharp natural skin texture and eyes matching <Picture 1>." \
  -o /abs/portrait_facefix.png
```

## Task 7: Fast Video (`pi-H3 1.5` DWD & Video VAE)

[`pi-H3 1.5`](https://huggingface.co/Lakonik/pi-H3) runs on `minimax_h3_fl2va_pruned_int8_convrot.safetensors` in two modes with `--sampler piflow --shift 12/3`:

- **DWD mode (decoder-free):** `--dwd-adapter` loads all 544 adapter tensors and `SolH3DWDHead`, bypassing the Video VAE while generating 32 kHz stereo audio. Use `--steps 4` (recommended), `--steps 8` (sharpest), or `--steps 2` with the 2-step adapter.
- **Video VAE mode:** omit `--dwd-adapter` and pass `pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors` (or reuse `pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors`) via `--lora`. `tela` folds both LoRAs and DiT weight overrides, skips `SolH3DWDHead`, and decodes with the Video VAE.

```bash
# 7a. Decoder-free DWD mode (0 Video VAE)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --sampler piflow --steps 4 --shift 12/3 --spark on --lora none \
  --dwd-adapter pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors \
  --width 1280 --height 736 --frames 73 --cfg 1.0 --audio generate --seed 3003 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio." \
  -o /abs/pih3_dwd_4step.mp4

# 7b. Full Video VAE mode (standalone Diffusers adapter, or swap in the DWD adapter file via --lora)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant vae-video-dec=int8 --sampler piflow --steps 4 --shift 12/3 --spark on \
  --lora none --lora pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors \
  --width 1280 --height 736 --frames 73 --cfg 1.0 --audio generate --seed 3003 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio." \
  -o /abs/pih3_vae_4step.mp4
```

## Task 8: Low-VRAM GPUs (`--vram-budget 6gb|8gb|12gb|16gb`)

| Free VRAM | Flag | Behavior |
|---|---|---|
| `>= 16 GB` | `--vram-budget auto` | `50/50` blocks resident (auto-adapts on smaller cards) |
| `12 GB` | `--vram-budget 12gb` | `36/50` resident, async 2 MiB hugepage ring |
| `8 GB` | `--vram-budget 8gb` | `17–20/50` resident |
| `6 GB` | `--vram-budget 6gb` | `0–9/50` resident, micro-batched VAE (`5.5 GiB` peak, 0 OOM) |

6–8 GB streaming requires an 11.8 GB INT4 checkpoint (`dit=w4a8`) plus **32–64 GB host RAM**. `--qkv-chunk auto` (default) chunks QKV scratch to `4096` rows above `32,768` tokens automatically.

```bash
tela render --vram-budget 6gb \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/sheet.png:0.92mp --ref /abs/guide.mp4 --audio forced \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, preserving motion and lighting." \
  -o /abs/swap_6gb.mp4
```

## Task 9: Persistent HTTP Server for Agents (`tela serve`)

Start once for 2+ renders to keep weights, codecs (`preload_codecs=on` by default), and Qwen3-VL `<Picture 1..N>` KV prefix cache warm (0 MiB drift):

```bash
tela serve \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --listen 127.0.0.1:8765

curl -fsS http://127.0.0.1:8765/health   # poll until {"ok":true,"ready":true,...}

curl -fsS -X POST http://127.0.0.1:8765/render -H "Content-Type: application/json" -d '{
  "refs": ["/abs/sheet.png:0.92mp", "/abs/guide.mp4"],
  "prompt": "Replace the person in <Video 1> with the woman from <Picture 1>, preserving motion and lighting.",
  "prompt_neg": "", "cfg": 1.0, "sampler": "lcm", "size": "0.92mp",
  "seed": -1, "audio": "forced", "vram_budget": "auto",
  "options": ["spark=on"], "out": "/abs/out.mp4"
}'

curl -fsS -X POST http://127.0.0.1:8765/free   # reclaim VRAM without stopping (~0.5 s restore)
```

**HTTP contract:**
- **Required:** `"prompt"` (literal text only; never `@file`) and `"out"`. Explicit `Content-Length` required (no chunked transfer).
- **Types:** `"seed"` must be integer (`-1` for random). Image `"out"` extensions auto-set `frames=1` and `audio=none`. Put `.wav`/`.mp3`/`.flac` in `"refs"`; `"audio"` only accepts `"forced"`, `"generate"`, or `"none"`.
- **Optional top-level JSON fields:** `refs`, `first_frame`, `last_frame`, `prompt_neg`, `cfg`, `sampler`, `steps`, `size`, `width`, `height`, `frames`, `seed`, `audio`, `crf`, `pix_fmt`, `vram_budget`, `image_vae`, `dwd_adapter`, `ref_mask`, `ref_cache`, `window_frames`, `window_overlap`, `window_rope`, `window_blend`, `options` (`checkpoint`, `quant`, `spark`, `lora`, `knots`, `shift`, `step_cache`, etc.; `reset` and `device` rejected).
- **Responses:** `200` returns `{"ok": true, "out", "wall_ms", "dit_ms", "encode_ms", "pack_ms", "restore_ms", "sample_ms", "decode_ms", "io_ms", "cache_hit", "frames", "width", "height", "audio_samples", "audio_rate"}`; errors (`400`/`404`/`500`/`503`) return `{"ok": false, "error": "..."}`.

## Task 9b: Blackwell Native `NVFP4` & `NVFP4A8` (`sm_120` / `sm_121`)

Use `sfumato-ai/MiniMax-H3-NVFP4` on RTX 5090, RTX PRO 6000 (`sm_120`), or DGX Spark (`sm_121`). Omit `-o` to auto-save with `--name` (`%date:yyyy-MM-dd%_%counter%_%guide%_%prompt%_s%seed%`, never overwrites).

```bash
# 1. Fastest Blackwell 16.82 MP still (auto-selects dit=nvfp4, 14.0 GiB VRAM)
tela render \
  --checkpoint minimax-h3-image-nvfp4.safetensors --lora none --image-vae auto \
  --ref /abs/face.png:640x768 --size 3552x4736 --seed 303 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan."

# 2. Fastest Blackwell Ref2VA swap with NVFP4 DiT + micro-scaled NVFP4 Dense & Spark attention
tela render \
  --checkpoint minimax-h3-ref2va-nvfp4.safetensors --quant attn=fp4 --quant vae-video-dec=int8 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/sheet.png:0.92mp --ref /abs/guide.mp4 --audio forced --seed 1489 \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, matching motion and lighting."

# 3. Higher-fidelity Blackwell Ref2VA swap with 8-bit MXFP8 activations (dit=nvfp4a8, same 12.83 GB file)
tela render \
  --checkpoint minimax-h3-ref2va-nvfp4.safetensors --quant dit=nvfp4a8 --quant vae-video-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/sheet.png:0.92mp --ref /abs/guide.mp4 --audio forced --seed 1489 \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, matching motion and lighting."
```

## Task 10: LoRAs (`:fold`, `:branch`, `:ref`, `--lora none`) & `tela quantize`

- **Never run 6-step `lcm` with `--lora none`:** 6-step `lcm` requires a distilled 6-step LoRA; undistilled base runs need `--sampler euler --steps 25 --shift 6/3` (or `--shift 3/3` for stills). Do not pair hand-copied `shift=3` `--knots` with `--shift 6/3`: `--knots` overrides `--shift` for video while `--shift` still maps `video -> audio` sigmas.
- **Clear defaults first:** Pass `--lora none` before custom `--lora` flags. Both Diffusers (`.lora_A/.lora_B`) and Civitai Kohya (`lora_unet_*.lora_down/.lora_up`) load natively.
- **Modes (`file[:strength[:fold|branch|ref]]`):** `:fold` (default, 0 ms cost, INT8/BF16 only; rejected on pre-quantized INT4/NVFP4 checkpoints), `:branch` (runtime BF16 branch, required on pre-quantized INT4/NVFP4 checkpoints), `:ref` (CodecOPSD ref-token-only branch).

Bake a custom LoRA into a self-contained INT4/W4A8 (`11.77 GB`, universal) or Blackwell NVFP4 (`12.83 GB`, `sm_120`/`sm_121`) checkpoint with `0 ms` runtime LoRA cost. `tela quantize --format nvfp4` runs **SmoothQuant + AWQ joint W4A4 alpha/clip search + rank-32 BF16 SVDQuant + weighted 4/6** calibration using bundled `h3-act-scales.safetensors` (add `--hessians <dir>` for Full-Hessian Schur-Replay GPTQ, or override scales via `--act-scales <path>`) and stores `.smooth_scale`, `.lora_up`, `.lora_down` alongside `.weight`, `.weight_scale`, and `.weight_scale_2`:

```bash
# Universal INT4/W4A8 export
tela quantize \
  --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  -o /abs/custom-int4.safetensors

# Blackwell sm_120/sm_121 NVFP4 export (SmoothQuant + AWQ W4A4 + diag-Hessian 4/6; --act-scales <path> to override, --hadamard 16 opt-in)
tela quantize --format nvfp4 \
  --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  -o /abs/custom-nvfp4.safetensors
```

## Compact Flag & Env Quick-Reference

**Subcommands:** `tela render [flags]` (or `--request req.safetensors -o latent.safetensors`) | `tela refmod --ref path[:size] ... -o name|path [--name] [--mask] [--concept] [--description] [--retention] [--max-seconds] [--frames] [--dtype f32|f16|bf16] [--size]` | `tela serve [--listen host:port | --port N] [flags]` | `tela doctor [--json] [--device N] [--models dir]` | `tela quantize --in ckpt [--format int4|nvfp4] [--act-scales path] [--hessians dir] [--hadamard none|16] -o out.safetensors [--lora ...]` | `tela --version` | `tela --help`

| Flag | Default | Verified Values & Notes |
|---|---|---|
| `--models <dir>` | auto-resolved | Root containing `diffusion_models/`, `text_encoders/`, `vae/`, `loras/`, `refmods/` |
| `--checkpoint <file>`, `--preset <file>` | `presets/default.txt` | Setting either skips `presets/default.txt` (attention becomes dense unless `--spark on`) |
| `--ref <path[:size]>` | none (repeatable) | Image (`:WxH` or `:Xmp`), video (`:Xmp`, e.g. `--ref guide.mp4:0.28mp` cuts `0.57 MP` Viggle Remake wall time by `27.5%`), audio (`.wav`/`.mp3`/`.flac`/`.ogg`/`.m4a`); legacy `--guide`, `--guides`, `--sheet` |
| `--refmod <name\|path>[:strength[:copies]]` | none (repeatable) | Pre-encoded RefMod `.safetensors` (`strength` in `[0, 1]`, `copies` in `1..10`); bare names resolve in `$TELA_MODELS/refmods/`; `none`/`off` clears |
| `--shots <@storyboard.json>` | off | Multi-shot JSON storyboard rendered on one warm engine and concatenated into `-o` |
| `--canvas`, `--mask`, `--denoise`, `--diff-diffusion`, `--facefix` | off, off, `1.0`, `auto`, `off` | Localized inpainting: `--canvas <img\|vid>`, `--mask <path>[:invert\|:grow=<px>\|:feather=<px>]`, `--denoise (0..1]`, `--diff-diffusion auto\|on\|off`, `--facefix [on\|off]` |
| `--first-frame <path>`, `--last-frame <path>` | off | FL2VA opening (`0`) and/or closing (`frames - 1`) keyframe images; requires `--frames >= 5`, mutually exclusive with `--ref` images/video; infers canvas when `--size` omitted |
| `--remake <on\|off>` | `off` (`on` in `viggle-remake`) | Enable [Viggle Remake](https://huggingface.co/Viggle/Viggle-Remake) pipeline (`--preset viggle-remake`); requires explicit `--checkpoint` |
| `--pins <csv>`, `--keyframe-until <float>` | empty, `0.0` (`0.9` in `viggle-remake`) | Pin `--ref` images to output frame indices (e.g. `12,184`; omit for unpinned sheets); `--keyframe-until` drops pinned keyframes when `sigma < value` |
| `--prompt <text\|@file>`, `--prompt-neg <text\|@file>` | required, empty | `@file` CLI-only; `--prompt-neg` active when `--cfg > 1.0` |
| `-o <path>` | `$TELA_OUTPUT_DIR` | Output `.mp4`, `.png`, `.jpg`, `.webp`, or directory |
| `--crf <0..51>`, `--pix-fmt <fmt>` | `16` (`$TELA_CRF`), `yuv420p` | `.mp4` `libx264` CRF (`0` = lossless) and pixel format (`yuv420p\|yuv444p`) |
| `--size <WxH\|Xmp>`, `--width`, `--height` | `0.92mp` (`16mp` H3-Image) | Explicit `W`/`H` must be positive multiples of 32 |
| `--frames <N>` | `1` (image ext) / guide / `73` | `1` for stills; video rounds up to `17k + 5` |
| `--seed <N>` | `0` | Deterministic RNG seed; `-1` (or CLI `random`) for random |
| `--audio <mode\|path>` | `forced` (guide) / `generate` | `forced`, `generate`, `none`, or audio file (`none` on stills/H3-Image) |
| `--sampler`, `--steps`, `--knots`, `--cfg`, `--shift` | `lcm`, schedule, Pika 6-step, `1.0`, `12/3` | Samplers: `lcm\|euler\|piflow`; `--steps <N>` auto-generates shifted sigmas from `--shift` for `euler`, `lcm`, and `piflow` (prefer over hand-copied `--knots`); explicit `--knots` overrides `--shift` for video while `--shift` still maps `video -> audio` sigmas (`6/3` FL2VA, `3/3` stills) |
| `--quant <part>=<type>` | `dit=int8` (`w4a8` INT4 ckpt, `nvfp4` NVFP4 ckpt), `vae-video-dec=int8`, `vae-video-enc=int8`, `text=int8` | Repeatable: `dit=bf16\|int8\|w4a4\|w4a8\|nvfp4\|nvfp4a8`, `attn=fp4\|fp8\|int8`, `attn-dense=f16\|fp4\|fp8\|int8`, `attn-sparse=fp4\|fp8\|int8`, `vae-video-enc=int8\|fp16`, `vae-video-dec=int8\|int8:bf16\|int4`, `text=int8\|int4` (`int8` uses INT8 self-attention, `int8:bf16` uses BF16 FlashAttention; `nvfp4`, `nvfp4a8`, and `attn*=fp4` require `sm_120`/`sm_121`; `w4a4` and `vae-video-dec=int4` rejected on `sm_90+`) |
| `--act-scales <path>` | bundled `h3-act-scales.safetensors` | Per-channel activation RMS scales for `tela quantize` (INT4/NVFP4) and auto-calibration |
| `--lora <spec>` | preset default | Repeatable `file[:strength[:fold\|branch\|ref]]`; auto-folds `pi-H3` DiT overrides in Video VAE mode; `--lora none` clears preset |
| `--dwd-adapter <path\|off>` | off | LakonLab [`pi-H3 1.5`](https://huggingface.co/Lakonik/pi-H3) 544-tensor adapter (bypasses Video VAE Decoder) |
| `--image-vae <auto\|off\|path>` | `auto` | Stills-only 2D FP16 VAE (`auto`: Ostris -> Official -> 3D Video VAE) |
| `--spark <on\|off>` | `on` (default preset), `off` (explicit ckpt) | Tuning: `--spark-topk` (`0.2`), `--spark-warmup` (`0.2`), `--spark-min-rows` (`12288`), `--spark-tau` (`1.0`) |
| `--step-cache <mode>` | `off` | `off\|reuse\|tea\|taylor\|reuse+tea\|reuse+taylor`; `--step-cache-thresh` (`0.22`), `--step-cache-alpha` (`-0.15`); `--reuse`, `--reuse-blocks`, `--reuse-anchor`, `--reuse-schedule <adaptive\|flat>` |
| `--ref-tokens <spec>`, `--ref-mask <path\|off>`, `--ref-vlm-drop <on\|off>` | `full`, off, `on` | `full`, `codec[:drop\|threshold]`, `pcrg[:drop[:sigma]]`; optional keep-mask and VLM drop toggle |
| `--ref-cache <mode>` | `off` | [DnA](https://arxiv.org/abs/2612.06310) source-KV cache: `off\|auto\|dna\|dna:<steps>` (`auto` activates at `>= 35%` ref tokens; `dna` refreshes `{0}` for `<= 8` steps, `{0, steps/2}` for `> 8` steps) |
| `--vram-budget <tier>`, `--qkv-chunk <mode>` | `auto`, `auto` | Budget: `auto\|6gb\|8gb\|12gb\|16gb\|24gb\|<N>mb\|<N>gb`; QKV: `auto\|off\|<mult-of-64>` |
| `--window-frames`, `--window-overlap`, `--window-blend`, `--window-rope` | `0`, `0`, `auto`, `local` | Blend: `auto\|pin\|average`; RoPE: `local\|global` |
| `--encode-cache`, `--preload-codecs`, `--preview`, `--device` | `on`, `off` (`on` serve), `auto`, `0` | `--preview auto\|on\|off`; `--device` CUDA GPU index |
| `--text-encoder`, `--video-vae`, `--video-vae-decode`, `--audio-vae`, `--tokenizer` | standard names | Explicit file overrides; `--megapixels`, `--guide-megapixels`, `--sheet-megapixels` |

**Environment variables** (CLI flags override env):
`TELA_MODELS` (`~/.tela/models` -> `~/ComfyUI/models`), `TELA_CACHE` (`~/.cache/h3`), `TELA_OUTPUT_DIR` (`~/tela-output`), `TELA_OUTPUT_NAME`, `TELA_OVERWRITE`, `TELA_CRF` (`16`), `TELA_VRAM_BUDGET` (`auto`), `TELA_PRELOAD_CODECS` (`off`), `TELA_PREVIEW_PROTO` (`auto|kitty|ansi`), `NO_COLOR`.
