# `tela` CLI, Server & Context-Window Reference

This document covers full model layout, CLI recipes across every modality, multi-window long-video scripting, persistent HTTP server usage, and every CLI flag and environment variable.

---

## Model Directory & Weights

`tela` resolves bare model filenames across ordered model roots with zero symlinks:

1. `$TELA_MODELS` (default `~/.tela/models`) is the primary root and the only default write target (`tela refmod` writes here, never into ComfyUI).
2. `$COMFYUI_MODELS` is an optional read-only fallback. When unset, `tela` auto-discovers `~/ComfyUI/models` (and `%USERPROFILE%\Documents\ComfyUI\models` on Windows). Set `COMFYUI_MODELS` to a `models/` directory, a ComfyUI root (`~/ComfyUI`), or a Windows Portable root (`D:\ComfyUI_windows_portable`), or set `COMFYUI_MODELS=off` to disable fallback.
3. Passing `--models <dir>` enforces strict single-root isolation with no ComfyUI fallback.
4. Explicit paths (`/abs/file.safetensors`, `./local.safetensors`, `../file.safetensors`, `C:\file.safetensors`) bypass root search and load directly with zero fallback. Bare filenames (`--checkpoint foo.safetensors`, `--lora bar.safetensors`, `--refmod hero`) search the active roots in order and log the winning path and source.

```text
~/.tela/models/
├── diffusion_models/
│   ├── minimax-h3-ref2va-int4.safetensors                         # 11.77 GB Sfumato INT4 Ref2VA (use with dit=w4a8)
│   ├── minimax-h3-fl2va-int4.safetensors                          # 11.78 GB Sfumato INT4 FL2VA Audio+Video balanced
│   ├── minimax-h3-image-int4.safetensors                          # 11.79 GB Sfumato INT4 MiniMax-H3-Image 16 MP
│   ├── viggle-remake-swap-int4.safetensors                        # 11.78 GB Sfumato INT4 Viggle Remake swap (--preset viggle-remake)
│   ├── viggle-remake-edit-int4.safetensors                        # 11.78 GB Sfumato INT4 Viggle Remake edit (--preset viggle-remake)
│   ├── minimax_h3_fl2va_pruned_int8_convrot.safetensors           # optional 21 GB FL2VA INT8 base (pure T2V & pi-H3)
│   ├── Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors # optional 21 GB Ref2VA INT8 oracle
│   ├── viggle_remake_swap_pruned_int8_convrot.safetensors         # optional 21 GB Viggle Remake swap INT8 oracle
│   └── viggle_remake_edit_pruned_int8_convrot.safetensors         # optional 21 GB Viggle Remake edit INT8 oracle
├── text_encoders/
│   ├── qwen3vl_32b_minimax_h3_int4.safetensors                    # 14.73 GB universal W4A8 Qwen3-VL 32B (default on sm_86/89/120)
│   ├── qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors               # 15.69 GB Comfy-Org NVFP4-AWQ Qwen3-VL 32B (auto on Blackwell)
│   └── qwen3vl_32b_minimax_h3_int8_convrot.safetensors            # optional 27.14 GB INT8 Qwen3-VL 32B oracle
├── vae/
│   ├── minimax_h3_video_vae_int8_convrot.safetensors              # 2.4B ViT3D Video VAE (full F16/F32 encoder + INT8 decoder)
│   ├── minimax_h3_video_vae_fp16.safetensors                      # optional 5.2 GB FP16-only Video VAE encoder override
│   ├── ostris_h3_image_vae_fp16.safetensors                       # recommended 1.11 GB 2D Image VAE (default for stills)
│   ├── minimax_h3_image_vae_fp16.safetensors                      # official 1.11 GB 2D Image VAE (automatic fallback)
│   └── minimax_h3_audio_vae_fp32.safetensors                      # BigVGAN Audio VAE
├── refmods/
│   └── <name>.safetensors                                         # reusable pre-encoded RefMod latents (`tela refmod`)
└── loras/
    ├── pika_h3_flex_ref2va_v1_bf16.safetensors                    # 6-step Ref2VA LoRA
    ├── minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors
    ├── pi_h3_1_5_{2,4}step_dwd_adapter_int8_convrot.safetensors   # optional Stanford pi-H3 1.5 DWD adapters
    ├── pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors # optional standalone pi-H3 1.5 Video VAE adapter
    └── codecopsd_minimax_h3_ref2va.safetensors                    # optional CodecOPSD reference-row LoRA (`--ref-tokens codec`)
```

`minimax_h3_video_vae_fp16.safetensors` is optional and saves 5.2 GB. `minimax_h3_video_vae_int8_convrot.safetensors` already bundles full F16/F32 encoder weights, so `tela` falls back to it automatically whenever the FP16 file is absent. Pure text-to-video with `--dwd-adapter` requires no Video VAE file at all.

Download the base stack, calibrated 11.8 GB checkpoints, 2D Image VAE, and optional adapters with `huggingface-cli`:

```bash
export TELA_MODELS="${TELA_MODELS:-$HOME/.tela/models}"
mkdir -p "$TELA_MODELS"/{diffusion_models,text_encoders,vae,loras,refmods}

# 1. Base stack: Video VAE (INT8 convrot includes full encoder weights) + BigVGAN Audio VAE
huggingface-cli download Comfy-Org/MiniMax-H3 \
  vae/minimax_h3_video_vae_int8_convrot.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  --local-dir "$TELA_MODELS"

# 1a. Universal 4-bit Qwen3-VL 32B text encoder (14.73 GB, auto-selected as text=w4a8 on all GPUs)
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors \
  --local-dir "$TELA_MODELS"

# 1b. Optional Blackwell-only (sm_120/sm_121) 15.69 GB NVFP4-AWQ text encoder (auto-selected as text=nvfp4a8)
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --local-dir "$TELA_MODELS"

# 2. Calibrated 11.8 GB Sfumato INT4/W4A8 DiT checkpoints (universal sm_86/sm_89/sm_120/sm_121, 1.37 s load)
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  dit/minimax-h3-ref2va-int4.safetensors \
  dit/minimax-h3-fl2va-int4.safetensors \
  dit/minimax-h3-image-int4.safetensors \
  --local-dir /tmp/h3-dl
mv /tmp/h3-dl/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"

# 2a. Optional Blackwell-only (sm_120 RTX 5090 / RTX PRO 6000 & sm_121 DGX Spark) 12.83 GB NVFP4 checkpoints
huggingface-cli download sfumato-ai/MiniMax-H3-NVFP4 \
  dit/minimax-h3-ref2va-nvfp4.safetensors \
  dit/minimax-h3-fl2va-nvfp4.safetensors \
  dit/minimax-h3-image-nvfp4.safetensors \
  --local-dir /tmp/h3-nvfp4
mv /tmp/h3-nvfp4/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"

# 2b. Optional 21 GB FL2VA INT8 oracle & LightX2V 8-step LoRA (also used as base for pi-H3)
huggingface-cli download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors \
  --local-dir "$TELA_MODELS"

# 3. 2D Image VAE (1.11 GB; required for MiniMax-H3-Image, auto-preferred for all stills)
huggingface-cli download ostris/ostris_h3_image_vae \
  ostris_h3_image_vae_fp16.safetensors \
  --local-dir "$TELA_MODELS/vae"
# Optional official MiniMax 2D Image VAE fallback
huggingface-cli download Comfy-Org/MiniMax-H3-Image \
  vae/minimax_h3_image_vae_fp16.safetensors \
  --local-dir "$TELA_MODELS"

# 4. Optional Stanford pi-H3 1.5 adapters (DWD and standalone Video VAE; uses FL2VA INT8 from step 2b)
huggingface-cli download Lakonik/pi-H3 \
  pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors \
  pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors \
  pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors \
  --local-dir "$TELA_MODELS/loras"

# 4a. Optional CodecOPSD reference-row LoRA (2.62 GB; Ref2VA, needed only for --ref-tokens codec)
huggingface-cli download HikariDawn/CodecOPSD-H3-Ref2VA \
  codecopsd_minimax_h3_ref2va.safetensors \
  --local-dir "$TELA_MODELS/loras"

# 4b. Optional Viggle Remake calibrated INT4/W4A8 (11.78 GB, universal) and Blackwell NVFP4 (12.83 GB) checkpoints
huggingface-cli download sfumato-ai/Viggle-Remake-INT4 \
  dit/viggle-remake-swap-int4.safetensors \
  dit/viggle-remake-edit-int4.safetensors \
  --local-dir /tmp/viggle-int4
mv /tmp/viggle-int4/dit/viggle-remake-*.safetensors "$TELA_MODELS/diffusion_models/"

# Optional Blackwell-only (sm_120/sm_121) 12.83 GB Viggle Remake NVFP4 checkpoints
huggingface-cli download sfumato-ai/Viggle-Remake-NVFP4 \
  dit/viggle-remake-swap-nvfp4.safetensors \
  dit/viggle-remake-edit-nvfp4.safetensors \
  --local-dir /tmp/viggle-nvfp4
mv /tmp/viggle-nvfp4/dit/viggle-remake-*.safetensors "$TELA_MODELS/diffusion_models/"

# Optional 21 GB Viggle Remake INT8 oracle checkpoints
huggingface-cli download Viggle/Viggle-Remake \
  int8/viggle_remake_swap_pruned_int8_convrot.safetensors \
  int8/viggle_remake_edit_pruned_int8_convrot.safetensors \
  --local-dir /tmp/viggle-dl
mv /tmp/viggle-dl/int8/viggle_remake_*.safetensors "$TELA_MODELS/diffusion_models/"

# 5. Verify GPU, residency plan, models, cache, and ffmpeg
tela doctor
```

---

## Prompting MiniMax-H3

Read the official MiniMax-H3 prompting guides before writing prompts:

- [Official Full-Reference Video Prompting Guide (`Ref2VA`)](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md)
- [Official Base Video Prompting Guide (`T2VA` / `I2VA` / `FL2VA`)](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md)
- [Official MiniMax-H3 Prompt-Writing Skill (`SKILL.md`)](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/skills/h3-prompt-writing/SKILL.md)

Short one-sentence prompts on `Ref2VA` frequently collapse into copying `<Video 1>` unchanged, especially at `cfg=1.0` with distilled 6-step LoRAs or multi-reference swaps. `Ref2VA` expects the six-section structured format (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`). Save the prompt to a plain text file and pass it with `--prompt @prompt.txt`.

### Example A: Identity-Locked Ref2VA Selfie with Whispered Speech

Save this six-section prompt as `whisper_prompt.txt`:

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

Render with `--prompt @whisper_prompt.txt`:

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref face.png:0.92mp --size 736x1024 --frames 124 --audio generate --seed 42 \
  --prompt @whisper_prompt.txt -o whisper.mp4
```

### Example B: Multi-Ref Character Swap + Background Replacement

Save this six-section prompt as `swap_prompt.txt` when passing `--ref subject.png` (`<Picture 1>`), `--ref background.png` (`<Picture 2>`), and `--ref guide.mp4` (`<Video 1>` + `<Audio 1>`):

```text
subject_definitions:
<Subject 1>: The woman from <Picture 1>, keeping her exact face, hairstyle, build, and outfit.
<Scene 1>: The indoor studio setting from <Picture 2>, keeping its architecture, furniture, and lighting direction.

summary:
[reference generation] Replace the person in <Video 1> with <Subject 1> inside <Scene 1>, preserving the camera framing, body choreography, and facial timing from <Video 1> while keeping the original soundtrack from <Audio 1>.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, hair, and clothing fully_preserved from <Picture 1>.
<Scene 1> (throughout [Shot 1]): environment layout and lighting reference from <Picture 2>.
<Video 1> (throughout [Shot 1]): body motion, head turns, and camera trajectory attribute_transfer from <Video 1>.
<Audio 1> (throughout [Shot 1]): speech and timing fully_copy from <Audio 1>.

detailed_description:
[Shot 1] Live-action medium shot matching the exact lens perspective and handheld motion of <Video 1>. <Subject 1> performs the same gestures, posture shifts, and lip-synced speech timing as the performer in <Video 1>, lit naturally to match <Scene 1> from <Picture 2>. Background details from <Video 1> are replaced cleanly by <Scene 1> with consistent perspective parallax and shadows.

overall_soundscape: Matches <Audio 1> verbatim with synchronized lip motion.

non_diegetic_music: N/A
```

Render with `--prompt @swap_prompt.txt`:

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref subject.png:0.92mp --ref background.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt @swap_prompt.txt -o swap_bg.mp4
```

---

## CLI Recipes

Omit `-o` to auto-save into `$TELA_OUTPUT_DIR` (`~/tela-output/`) using the ComfyUI-style template `%date:yyyy-MM-dd%_%counter%_%guide%_%prompt%_s%seed%` (never overwrites existing files — explicit `-o name.png` auto-bumps to `name_00001.png` if it already exists unless `TELA_OVERWRITE=1`). Customize naming with one flag: `--name "<template>"` (or `TELA_OUTPUT_NAME`), supporting `%date:yyyy-MM-dd%`, `%time:HHmmss%`, `%counter%`, `%prompt%`, `%guide%`, `%ref%`, `%seed%`, `%model%`, `%quant%`, `%w%`, `%h%`, `%frames%`, and `/` subfolders. `.mp4` output encodes with `libx264` at `--crf 16` (`yuv420p`) by default; tune quality with `--crf 0..51` (`0` = lossless, or `TELA_CRF`) and `--pix-fmt yuv444p` for full chroma. Pass `--seed -1` for a clean 32-bit random seed, and `--preview on` for the live terminal HUD.

```bash
# 1. Ref2VA Character Swap (W4A8 HQ, 11.9 GB DiT, forced guide audio)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, matching exact camera motion, lighting, and lip-sync." \
  -o swap.mp4

# 2. Multi-Ref Compositional Video (<Picture 1> character + <Picture 2> prop + stereo audio)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref character.png:0.92mp --ref prop.png:512x512 --size 736x1024 --frames 73 --audio generate \
  --prompt "The woman from <Picture 1> wears the sunglasses and lifts the espresso cup from <Picture 2> at a sunlit Milanese cafe." \
  -o multiref.mp4

# 2b. Multi-Reference Videos (<Picture 1> subject + <Video 1> performance + <Video 2> scene/camera)
# Repeatable --ref <video>[:Xmp] passes multiple guide videos into one Ref2VA render.
# Multi-video renders default to --audio generate (each video's soundtrack enters as <Audio j> before <Video k>).
# Pass --guides <list.txt> for batch rendering one output per clip.
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref motion.mp4 --ref camera_scene.mp4:0.23mp --frames 73 --seed 1489 \
  --prompt @multi_video_prompt.txt -o multi_video.mp4

# 2c. Multi-Speaker Discrete Voice Refs (<Audio 1..N> in CLI order, up to 16 tracks)
# Repeatable --ref <audio.wav|mp3|flac|ogg|m4a> binds discrete speaker voice references with --audio generate.
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref speaker1.png:0.92mp --ref speaker2.png:0.92mp --ref voice1.wav --ref voice2.wav \
  --size 736x1024 --frames 73 --audio generate --seed 1489 \
  --prompt @two_speakers_prompt.txt -o two_speakers.mp4

# 3. Image-to-Video + BigVGAN Stereo Audio (W4A8 HQ, 21.0-22.2 s warm on RTX 4090)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref start_frame.png:736x1024 --size 736x1024 --frames 73 --audio generate \
  --prompt "Animate <Picture 1>: gentle breeze moves her hair as she takes a slow sip of espresso, soft street chatter and porcelain clink." \
  -o i2v.mp4

# 4. Text-to-Video + BigVGAN Stereo Audio (FL2VA + LightX2V 8-step)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant vae-video-dec=int8 \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --size 1280x704 --frames 73 --audio generate \
  --prompt @t2v_prompt.txt -o t2v.mp4

# 4b. 25-Step Base FL2VA T2V + Synchronized Speech (11.78 GB W4A8, 50/50 resident up to 25 s)
tela render \
  --checkpoint minimax-h3-fl2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 \
  --lora none --sampler euler --cfg 1.0 --steps 25 --shift 6/3 \
  --size 736x1312 --frames 362 --audio generate --seed 2026 \
  --prompt @speech_15s_prompt.txt -o t2v_15s_fast.mp4

# 4c. FL2VA First/Last-Frame Keyframe Conditioning (first+last transition, seamless loop, first-only I2V, or last-only)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant vae-video-dec=int8 --spark on \
  --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --first-frame start.png --last-frame end.png --frames 124 --audio generate --seed 42 \
  --prompt "Smooth handheld camera move between the opening and closing keyframes." \
  -o fl2va_transition.mp4
# Pass the same image to --first-frame and --last-frame for a seamless loop (encoded once),
# omit --last-frame for first-frame I2V, or omit --first-frame for end-frame arrival.

# 5. Native 16.82 MP Stills with MiniMax-H3-Image (auto 6-step PDD, euler, cfg=1.0, 16 MP, Ostris VAE)
tela render \
  --checkpoint minimax-h3-image-int4.safetensors --quant dit=w4a8 --lora none --image-vae auto \
  --ref face.png:640x768 --size 3552x4736 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan." \
  -o portrait_16mp.png

# 5b. Zero-Shot Ref-to-Image at 4 MP / 8.09 MP with Ref2VA INT8 (25-step Euler, --image-vae auto)
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --image-vae auto --lora none --sampler euler --cfg 1.0 --steps 25 --shift 3/3 \
  --ref face.png:640x768 --size 2432x3328 --frames 1 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan." \
  -o portrait_8mp.png

# 6. Fast Text-to-Image (auto --frames 1 on .png/.jpg/.webp; 4.6 s at 2 MP, 7.1 s at 4 MP)
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --quant vae-video-dec=int8 \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --size 1216x1664 --seed -1 --prompt "Candid sunlit Milanese sidewalk cafe portrait, 24mm f/1.8" -o cafe.png

# 7a. Stanford pi-H3 1.5 DWD — decoder-free (2 / 4 / 8 steps + 32 kHz stereo audio, 0 Video VAE)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --sampler piflow --steps 4 --shift 12/3 --spark on --lora none \
  --dwd-adapter pi_h3_1_5_4step_dwd_adapter_int8_convrot.safetensors \
  --width 1280 --height 736 --frames 73 --cfg 1.0 --audio generate --seed 3003 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio" -o amalfi_dwd_4step.mp4

# 7b. Stanford pi-H3 1.5 Video VAE — pass the standalone adapter or DWD adapter via --lora (no --dwd-adapter)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant vae-video-dec=int8 --sampler piflow --steps 4 --shift 12/3 --spark on \
  --lora pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors \
  --width 1280 --height 736 --frames 73 --cfg 1.0 --audio generate --seed 3003 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio" -o amalfi_vae_4step.mp4

# 8. 6 GB GPU Zero-OOM Streaming (5.5 GiB net peak VRAM, +0.0% DiT overhead vs resident W4A8)
tela render --vram-budget 6gb \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --prompt @prompt.txt -o swap_6gb.mp4

# 9. 15 s to 60 s+ Long Video with Explicit MultiDiffusion Context Windows
tela render --window-frames 141 --window-overlap 39 --window-blend auto --window-rope local \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide_10s.mp4 --audio forced --prompt @prompt.txt -o long_10s.mp4

# 10a. Viggle Remake 6-Step Character-Sheet Swap at 0.57 MP (11.78 GB W4A8; --ref guide.mp4:0.28mp cuts wall time by 27.5% vs 1:1 guide)
tela render --preset viggle-remake \
  --checkpoint viggle-remake-swap-int4.safetensors --quant dit=w4a8 \
  --ref source.mp4:0.28mp --ref Musk_sheet.png --size 0.57mp --frames 90 --seed 104 \
  --prompt @prompt_sheet_swap.txt -o remake_sheet_swap.mp4

# 10b. Viggle Remake Pinned Keyframe Swap (--pins locks frames 12 & 184; preset sets keyframe-until=0.9 to release at step 4)
tela render --preset viggle-remake \
  --checkpoint viggle-remake-swap-int4.safetensors --quant dit=w4a8 \
  --ref source.mp4 --ref ref1.png --ref ref2.png --pins 12,184 --frames 226 --seed 0 \
  --prompt @prompt_pineapple.txt -o remake_pinned_swap.mp4

# 10c. Viggle Remake Video Editing (viggle-remake-edit-int4 with official edit sigma knots and --pins)
tela render --preset viggle-remake \
  --checkpoint viggle-remake-edit-int4.safetensors --quant dit=w4a8 \
  --knots 1.0,0.983607,0.96,0.923077,0.857143,0.705882,0.0 \
  --ref edit_source.mp4 --ref edit_ref1.png --ref edit_ref2.png --pins 12,190 --frames 226 --seed 0 \
  --prompt @prompt_edit_remove_turbines.txt -o remake_edit.mp4

# 11a. Build a Reusable RefMod (bare -o name saves to $TELA_MODELS/refmods/dama.safetensors)
tela refmod \
  --ref face.png:1mp --concept character --retention fully_preserved \
  --description "Young woman with dark brown hair" -o dama

# 11b. Render with --refmod (accepts bare name or path, optional :strength[:copies])
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --refmod dama:1.0:1 --size 736x1024 --frames 73 --audio generate --seed 42 \
  --prompt "Handheld video of the woman walking through a sunlit Milanese courtyard." \
  -o dama_walk.mp4

# 11c. Viggle Remake Character Swap with a Reusable RefMod (0 raw PNG sheets needed; skips sheet VAE encode)
tela render --preset viggle-remake \
  --checkpoint viggle-remake-swap-int4.safetensors --quant dit=w4a8 \
  --ref source.mp4:0.28mp --refmod dama --size 0.57mp --seed 104 \
  --prompt @prompt_sheet_swap.txt -o remake_refmod_swap.mp4

# 12. Multi-Shot Storyboard (--shots @storyboard.json keeps the engine warm and concats shots)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --refmod dama --size 736x1024 --audio generate --seed 42 \
  --shots @storyboard.json -o story.mp4

# 13a. Localized Video Inpainting with Feathered Mask & Differential Diffusion
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --canvas scene.mp4 --mask jacket_mask.mp4:grow=8:feather=12 \
  --denoise 0.85 --diff-diffusion auto --audio scene.mp4 --seed 42 \
  --prompt "Replace the jacket with a tailored dark crimson velvet coat matching the scene lighting." \
  -o inpaint_jacket.mp4

# 13b. Real-Video High-Detail FaceFix Crop-and-Paste (preserves background & original audio)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 --spark on \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --canvas base_swap.mp4 --mask face_mask_bw.mp4:feather=12 --facefix \
  --denoise 0.65 --refmod la_dama_1mp --audio base_swap.mp4 --seed 42 \
  --prompt "Sharp natural eyes, lips, and skin texture matching her exact likeness." \
  -o base_swap_facefix.mp4

# 13c. Still Image FaceFix Crop-and-Paste
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --image-vae auto \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --canvas portrait.png --mask face_mask.png:grow=16:feather=12 --facefix \
  --denoise 0.65 --ref face_sheet.png:0.92mp --frames 1 --seed 42 \
  --prompt "Sharp natural skin texture and eyes matching <Picture 1>." \
  -o portrait_facefix.png
```

---

## RefMod, Storyboards & Localized Inpainting

### Reusable Latent Modules (`tela refmod` & `--refmod`)

`tela refmod` pre-encodes one or more `--ref` images, videos, or audio files through the Video or Audio VAE into a portable `.safetensors` latent file (`v4` for a single item, `v5` bundle for up to 256 items). Passing a bare name to `-o` saves under `$TELA_MODELS/refmods/<name>.safetensors`; passing `--refmod <name>` resolves the same directory automatically.

- **Build flags (`tela refmod`):** `--ref <path>[:<size>]` (repeatable), `-o <name|path>`, `--name <label>`, `--concept <type>` (`--concept-type`), `--description <text>`, `--mask <path>` (attenuates background tokens), `--retention <0..1|fully_preserved|partially_preserved|attribute_transfer|weak_reference>`, `--max-seconds <float>` (default `30.0` for audio), `--frames <N>` (video cap), `--dtype <f32|f16|bf16>` (default `f32`), `--size <WxH|Xmp>`, `--models <dir>`, `--device <n>`.
- **Render syntax (`--refmod`):** Repeatable `--refmod <name|path>[:strength[:copies]]`, where `strength` is in `[0, 1]` (latent blur weakening, default `1.0`) and `copies` is in `1..10` (default `1`). Pass `--refmod none` or `off` to clear active RefMods. Visual RefMods also count as reference images in `--preset viggle-remake`, so `--ref guide.mp4:0.28mp --refmod <name>` runs directly with zero raw PNG sheets.

### Multi-Shot Storyboards (`--shots @storyboard.json`)

`--shots` accepts a JSON array (or `{"shots": [...]}`) and renders each shot sequentially on one warm engine instance, concatenating all shots into `-o`. Each shot object supports:

| Field | Required | Meaning |
|---|---|---|
| `prompt` | yes | Positive prompt text for this shot |
| `prompt_neg` | no | Per-shot negative prompt override |
| `frames` / `seconds` | no | Per-shot length (`seconds` snaps to `17k + 5` at 24 fps) |
| `seed`, `cfg` | no | Per-shot RNG seed (`-1` random; defaults to `cli.seed + i`) and CFG scale |
| `refmod` | no | String or array overriding CLI `--refmod` (`"none"`/`"off"` clears) |
| `ref` | no | String or array of per-shot image (`<Picture 1..N>`), video (`<Video 1..K>`), or audio (`<Audio 1..N>`) references |
| `first_frame`, `last_frame` | no | Keyframe paths (`"prev"`/`"chain"` chains from the previous shot's last frame; `"none"`/`"off"` disables) |
| `chain` (`continue`) | no | Boolean; defaults to `true` after shot 1 when the shot has no raw visual `ref` |

### Localized Inpainting & FaceFix (`--canvas`, `--mask`, `--denoise`, `--diff-diffusion`, `--facefix`)

Pass `--canvas <image|video>` to edit an existing still or video in latent space while locking untouched tokens at clean anchor `0.999`. Pass `--audio <canvas.mp4>` on video edits to preserve the original audio track cleanly.

- **`--mask` format contract:** Standard black-and-white or grayscale PNG or MP4. `tela` computes RGB luminance (`0.299 R + 0.587 G + 0.114 B`, scaled `0..1`) and ignores the PNG alpha channel:
  - **White (`255` / `1.0`)** regenerates / edits that region.
  - **Black (`0` / `0.0`)** locks / keeps that region untouched (`> 41–43 dB` PSNR on H.264 video, pixel-exact outside the feather band on stills).
  - **Gray (`1..254`)** creates a soft feathered blend and automatically activates Differential Diffusion (`--diff-diffusion auto`, or force `on`/`off`).
  - **Inline modifiers:** `--mask <path>[:invert|:grow=<px>|:feather=<px>]` flips black and white (`:invert` / `:inv`), dilates the white mask by `<px>` pixels (`:grow=<px>`), and blurs edges by `<px>` pixels (`:feather=<px>`).
- **`--denoise <0..1>`:** Denoising strength (default `1.0`). Lower values (`0.55–0.75`) keep more underlying structure from the canvas.
- **`--facefix`:** Computes the union bounding box of active mask pixels across all frames, crops with context padding, upscales and renders only that crop at high detail (`--size` or at least `0.26 MP`, `3–7×` faster DiT than full-frame), and feathers it back seamlessly onto `--canvas`.

---

## Long Videos & Context Windows

- **Single-pass by default:** `tela` fits the full clip in one pass whenever the DiT and attention arena fit inside your VRAM budget, with no arbitrary duration cap. On 24 GB GPUs, 15.1 s at `736×1312` runs single-pass automatically. Auto-windowing only activates if single-pass would overflow VRAM, logging why to `stderr`. Pass `--window-frames N` to force constant-VRAM windows at any length.
- **Overlap blend modes via `--window-blend`:**
  - `auto` is the default. It selects `pin` for unguided T2V and I2V to avoid speech or mouth ghosting across seams, and `average` for guided `--ref <guide.mp4>` V2V swaps where the guide already locks timing.
  - `warmup[:steps[:carry]]` (e.g., `warmup:4:5`) runs `steps` sequential warm-up steps carrying only the last `carry` frames on GPU (`cudaMemcpy2DAsync`) so every window agrees on subjects and lighting, then finishes the remaining steps with joint MultiDiffusion averaging to smooth seams — zero extra DiT forward passes and `−52%` lower join-frame pixel jumps vs `average`.
  - `pin[:carry]` runs all steps sequentially, freezing overlap frames (or the last `carry` frames) from Window `k-1` with `mask = 0` as clean history while denoising only new frames, with a 75 ms linear audio seam crossfade.
  - `average` runs joint MultiDiffusion pyramid-weighted averaging across overlapping windows for guided V2V swaps.
- **Per-window prompt splitting & ref scoping (`:w<spec>`):** Separate per-window beats with ` || ` for any prompt including multi-line text, or ` | ` for single-paragraph prompts (works both with and without `--ref <video>`). Extra windows repeat the last segment; prompts without a delimiter reuse the same prompt across windows. Append `:w0`, `:w0-2`, or `:w0,2` to any `--ref` image or video (combinable with `:size`, e.g. `--ref tail3s.mp4:0.23mp:w0` or `--ref a.mp4:w0 --ref b.mp4:w1`) to attach that reference and its soundtrack only to the listed 0-based windows while preserving stable `<Video K>` / `<Picture K>` indices across beats. Omitting `:w...` keeps the reference active on all windows.

```bash
# Example A: Explicit per-window beats using " || " with pinned seams
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --lora none \
  --sampler euler --cfg 1.0 --shift 6/3 --size 576x1024 --frames 141 --audio generate \
  --window-frames 90 --window-overlap 22 --window-blend pin \
  --prompt "Handheld iPhone selfie in a sunlit room, woman speaking warmly: <d>[English] Today we finally closed our first deal.</d> || Handheld iPhone selfie in the same sunlit room, woman smiling excitedly: <d>[English] Two thousand dollars a month, all from cold outreach.</d>" \
  -o talking_2win.mp4

# Example B: Multi-window script file (@script_15s.txt with " || " delimiters) over 15 s
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --lora none \
  --sampler euler --cfg 1.0 --shift 6/3 --size 736x1312 --frames 362 --audio generate \
  --window-frames 141 --window-overlap 39 --window-blend auto \
  --prompt @script_15s.txt -o timed_15s.mp4
```

---

## Swapping Weights, Precision & LoRAs

| Goal | Exact Flags | Notes |
|---|---|---|
| **Flagship Ref2VA · W4A8** | `--checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8` | 11.77 GB · `1.13 s` load · `−31.6%` flicker vs W4A4 |
| **Native 16.82 MP Stills · W4A8** | `--checkpoint minimax-h3-image-int4.safetensors --quant dit=w4a8 --lora none --image-vae auto` | 11.79 GB · auto 6-step PDD · `13.1 GiB` peak VRAM |
| **FL2VA Base T2V / Speech · W4A8** | `--checkpoint minimax-h3-fl2va-int4.safetensors --quant dit=w4a8` | 11.78 GB Audio+Video balanced · 50/50 resident up to 25 s |
| **Viggle Remake · W4A8** | `--preset viggle-remake --checkpoint viggle-remake-swap-int4.safetensors --quant dit=w4a8` | 11.78 GB calibrated swap/edit INT4 (`sfumato-ai/Viggle-Remake-INT4`); universal `sm_86`/`sm_89`/`sm_120`/`sm_121` |
| **Viggle Remake · NVFP4** | `--preset viggle-remake --checkpoint viggle-remake-swap-nvfp4.safetensors` | 12.83 GB Blackwell-only (`sm_120`/`sm_121`) swap/edit (`sfumato-ai/Viggle-Remake-NVFP4`); auto-selects `dit=nvfp4` |
| **Full INT8 Oracle** | `--checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors --quant dit=int8 --quant vae-video-dec=int8` | 21.0 GB DiT; use `minimax_h3_fl2va_pruned_int8_convrot.safetensors` for FL2VA and `pi-H3` |
| **LoRA on INT4 · `:branch`** | `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch` | Runtime BF16 branch with no re-quantization; passing `--lora <file>` replaces preset defaults automatically |
| **LoRA on INT8 · `:fold`** | `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0` | `0 ms` runtime cost; pass `--lora none` only when running with zero LoRAs |
| **4-Bit Qwen3-VL 32B · W4A8** | `--quant text=w4a8` *(auto-selected if present)* | `14.73 GB` (`sfumato-ai/MiniMax-H3-INT4`); universal `sm_86`/`sm_89`/`sm_120`; `0.48–0.50 s` pinned encode, `0.999951` cos |
| **4-Bit Qwen3-VL 32B · NVFP4** | `--quant text=nvfp4a8` *(auto-selected on Blackwell)* | `15.69 GB` (`Comfy-Org/MiniMax-H3` `nvfp4_awq`); Blackwell `sm_120`/`sm_121`; `0.246 s` encode (`+77.4%`), `0.999904` cos |
| **Ref-Only CodecOPSD LoRA** | `--lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref --ref-tokens codec` | Optional. Prunes reference tokens to `18.9 s` DiT on RTX 4090. `--ref-tokens codec` stops with an error unless this `:ref` LoRA is given ([HikariDawn/CodecOPSD-H3-Ref2VA](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA), download step 4a). Linux release builds and `tela doctor`'s `codec_gazer=ok` carry the codec gazer; other builds need `scripts/build_codec_gazer.sh` (`docs/DEVELOPMENT.md`) |
| **Blackwell NVFP4 (`sm_120`/`sm_121`)** | `--checkpoint minimax-h3-ref2va-nvfp4.safetensors` | 12.83 GB · Full-Hessian Schur-Replay GPTQ + rank-32 SVDQuant · auto-selects `dit=nvfp4` (`W4A4-FP`, max speed) on Blackwell; add `--quant attn=fp4` for micro-scaled NVFP4 Dense + Spark attention, or `--quant dit=nvfp4a8` (`W4A8-FP`, 8-bit MXFP8 activations) for higher fidelity (`25.43 dB` mean Ref2VA); passing `--quant dit=nvfp4` or `dit=nvfp4a8` on an INT8/BF16 checkpoint auto-calibrates and caches under `$TELA_CACHE/nvfp4/` |
| **Bake Custom Folded INT4** | `tela quantize --in base_int8.safetensors --lora pika.safetensors:1.0 -o my_int4.safetensors` | ~30 s on RTX 4090; `0 ms` LoRA cost and `1.02 s` load |
| **Bake Custom Folded NVFP4** | `tela quantize --format nvfp4 --in base_int8.safetensors --lora pika.safetensors:1.0 -o my_nvfp4.safetensors` | SmoothQuant + AWQ alpha/clip search + coupled `T=2` rank-32 BF16 SVDQuant + weighted `{6, 5, 4, 3.5}` scale search; stores `.weight`, `.weight_scale`, `.weight_scale_2`, `.smooth_scale`, `.lora_up`, and `.lora_down`; add `--hessians <dir>` for Full-Hessian Schur-Replay GPTQ or `--hadamard 16` opt-in |

---

## Persistent Server · `tela serve`

`tela serve` keeps DiT weights, codecs, and the Qwen3-VL `<Picture 1..N>` KV prefix cache warm across requests with `0 MiB` VRAM drift over 10 renders. It exposes an OpenAI-compatible `/v1/*` HTTP API alongside `/health` and `/free` (`POST /free` reclaims `12.69 GiB` on demand and restores in `473 ms`). All endpoints route through one internal render handler and serialize GPU execution cleanly.

| Method & Path | Mode | Purpose |
|---|---|---|
| `GET /health` | sync | Server status (`status: "ok"`, `version`, GPU, VRAM, render & video queue counts) |
| `POST /free` | sync | Unload/park VRAM on demand while keeping the process alive |
| `GET /v1/models` | sync | List installed H3/Viggle `.safetensors` checkpoints in `$TELA_MODELS/diffusion_models/` |
| `GET /v1/models/{id}` | sync | Inspect a single installed checkpoint card |
| `POST /v1/images/generations` | sync | OpenAI image generation (`prompt`, `size`, `model`, `response_format` `b64_json`/`url`, `seed`, `steps`, `cfg`, `quant`) |
| `POST /v1/images/edits` | sync | Multipart or JSON (`image`/`ref` data URI or file) reference-conditioned image edit |
| `POST /v1/videos` | async (`202`) | Enqueue video render job (JSON or multipart); returns `{"id":"vid_...","object":"video","status":"queued",...}` |
| `GET /v1/videos/{id}` | sync | Poll async video job `status`, live `progress` (`0..100`), `elapsed_s`, and `error` |
| `GET /v1/videos/{id}/content` | sync | Stream completed `video/mp4` bytes |
| `DELETE /v1/videos/{id}` | sync | Remove a completed, failed, or queued video job and delete its temporary MP4 |
| `POST /render` *(deprecated)* | sync | 1-release compatibility shim forwarding into the same handler (`Deprecation: true` header) |

```bash
tela serve \
  --checkpoint minimax-h3-ref2va-int4.safetensors \
  --quant dit=w4a8 --quant vae-video-dec=int8 \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --listen 127.0.0.1:8765

curl -s http://127.0.0.1:8765/health
curl -s http://127.0.0.1:8765/v1/models

# Synchronous image generation (b64_json)
curl -s -X POST http://127.0.0.1:8765/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Sunlit Milanese cafe portrait, 35mm f/1.8","size":"736x1024","seed":42,"response_format":"b64_json"}'

# Multipart image edit
curl -s -X POST http://127.0.0.1:8765/v1/images/edits \
  -F "image=@face.png" -F "prompt=Golden-hour studio portrait of <Picture 1>" -F "size=736x1024"

# Async multi-video Ref2VA via JSON "refs" (or repeatable multipart -F "video=@v1.mp4" -F "video=@v2.mp4")
JOB_ID=$(curl -s -X POST http://127.0.0.1:8765/v1/videos \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Combine <Picture 1>, <Video 1>, and <Video 2>","refs":["/abs/sheet.png:0.92mp","/abs/v1.mp4","/abs/v2.mp4:0.23mp"],"frames":73,"seed":1489}' | jq -r .id)
curl -s "http://127.0.0.1:8765/v1/videos/$JOB_ID"
curl -s "http://127.0.0.1:8765/v1/videos/$JOB_ID/content" -o out.mp4
curl -s -X DELETE "http://127.0.0.1:8765/v1/videos/$JOB_ID"

curl -s -X POST http://127.0.0.1:8765/free
```

`tela serve` accepts `--crf <0..51>` and `--pix-fmt <yuv420p|yuv444p>` as server-wide `.mp4` defaults (falling back to `$TELA_CRF` / `16` and `yuv420p`), overridable per request via JSON `"crf"` and `"pix_fmt"`. A thin zero-dependency ComfyUI custom node pack talking to `/v1/*` lives in [`comfyui/`](../comfyui/README.md).

---

## Subcommands

- `tela render [flags]`: Run a single image, video, or `--shots @storyboard.json` render.
- `tela refmod --ref <path>[:<size>] ... -o <name|path> [flags]`: Pre-encode one or more image, video, or audio references into a reusable RefMod `.safetensors` latent module (bare names save to `$TELA_MODELS/refmods/`).
- `tela serve [--listen host:port] [flags]`: Persistent HTTP/JSON server keeping weights and Qwen KV prefix cache warm.
- `tela doctor [--json]`: Inspect GPU, `sm_arch`, 6 to 24 GB residency plan, model paths, cache, and `ffmpeg`.
- `tela quantize --in <int8.safetensors> [--format int4|nvfp4] [--act-scales <path>] [--hessians <dir>] [--hadamard none|16] [--lora <spec>] -o <out.safetensors>`: Bake a self-contained INT4 or Blackwell NVFP4 checkpoint natively in C++ and CUDA. Without `--hessians`, INT4 runs Tikhonov-damped HSVD, 10-point clip search, and Diagonal Hadamard-256 GPTQ, while NVFP4 runs SmoothQuant, AWQ, coupled `T=2` rank-32 SVDQuant, and weighted `{6, 5, 4, 3.5}` scale search. With `--hessians <dir>`, both formats run native Full-Hessian GPU FP64 Cholesky and Group-ActOrder GPTQ. Bundled `h3-act-scales.safetensors` and `h3-image-act-scales.safetensors` are selected automatically by checkpoint modality.

---

## Core Flags

| Flag | Default | Values & Purpose |
|---|---|---|
| `--models <dir>` | `$TELA_MODELS` → `$COMFYUI_MODELS` / `~/ComfyUI/models` | Strict single-root model directory override (disables ComfyUI fallback); expects `diffusion_models/`, `text_encoders/`, `vae/`, `loras/`, `refmods/` |
| `--preset <name\|path>` | `default` | Named preset in `presets/` (e.g. `viggle-remake`) or path to a `key=value` preset file |
| `--checkpoint <file>` | preset default | DiT `.safetensors` checkpoint, INT4, NVFP4, or INT8 |
| `--ref <path[:size][:w<spec>]>` | none, repeatable | Reference image `<Picture 1..N>` (`:WxH` or `:Xmp`), reference video `<Video 1..K>` (`:Xmp`, up to 16 videos in one Ref2VA render; each keeps its own aspect ratio and soundtrack `<Audio j>`), or standalone audio `<Audio 1..N>` (up to 16 discrete voice tracks with `--audio generate`; `--audio forced` accepts one soundtrack); optional `:w0`, `:w0-2`, or `:w0,2` scopes an image or video ref to specific 0-based context windows (default: all windows) |
| `--refmod <name\|path>[:strength[:copies]]` | none, repeatable | Pre-encoded RefMod `.safetensors` module (`strength` in `[0, 1]`, `copies` in `1..10`); bare names resolve inside `$TELA_MODELS/refmods/`; pass `none`/`off` to clear |
| `--shots <@storyboard.json>` | off | Render a multi-shot JSON storyboard on one warm engine instance and concatenate the shots into `-o` |
| `--canvas <path\|off>` | off | Base image or video canvas for localized inpainting or partial re-denoising |
| `--mask <path>[:invert\|:grow=<px>\|:feather=<px>]` | off | Inpainting mask PNG or MP4 — reads RGB luminance (`0.299 R + 0.587 G + 0.114 B`, ignores alpha; white = edit, black = keep, gray = soft feather + auto Differential Diffusion); optional `:invert` (`:inv`), `:grow=<px>`, `:feather=<px>`; requires `--canvas` |
| `--denoise <0..1>` | `1.0` | Denoising strength (`0 < d <= 1`); values `< 1.0` require `--canvas` |
| `--diff-diffusion <auto\|on\|off>` | `auto` | Differential Diffusion per-token schedule for soft/feathered masks (`auto` activates when mask has intermediate grayscale values) |
| `--facefix [on\|off]` | `off` | Crop tightly around the `--mask` bounding box, render at high detail, and blend seamlessly back into `--canvas`; requires `--canvas` and `--mask` |
| `--first-frame <path>` | off | FL2VA opening keyframe image (`frame_index = 0`); requires video (`--frames >= 5`); infers canvas when `--size` is omitted; mutually exclusive with `--ref` images/video |
| `--last-frame <path>` | off | FL2VA closing keyframe image (`frame_index = frames - 1`), center-cropped to canvas aspect; pass same file as `--first-frame` for a seamless loop; mutually exclusive with `--ref` images/video |
| `--remake <on\|off>` | `off` (`on` in `--preset viggle-remake`) | Enable [Viggle Remake](https://huggingface.co/Viggle/Viggle-Remake) pipeline (text-only 2 fps Qwen3-VL conditioning, 1:1 cover-cropped guide unless `:Xmp` is specified on `--ref`, `[guide, sheets]` ref order, held clean target audio); requires explicit `--checkpoint` |
| `--pins <csv>` | empty | Pin each `--ref` image as a keyframe at the given output frame indices (e.g. `0` or `12,184`); one entry per `--ref` image, where `none` (also `off`, `-`, `x`) leaves that image a plain character sheet (e.g. `--pins none,0` pins only the second); omit or pass `""`/`off` for unpinned character-sheet swaps; mutually exclusive with `--first-frame`/`--last-frame` |
| `--keyframe-until <float>` | `0.0` (`0.9` in `--preset viggle-remake`) | Drop pinned keyframes on steps where `sigma < keyframe-until` (`0.0` keeps keyframes for all steps; `0.9` keeps steps 0..3 and releases steps 4..5) |
| `--prompt <text\|@file>` | required | Positive prompt string or `@path/to/prompt.txt` |
| `--prompt-neg <text\|@file>` | empty | Negative prompt, used when `--cfg > 1.0` |
| `-o <path>` | auto in `$TELA_OUTPUT_DIR` | Output `.mp4`, `.png`, `.jpg`, `.webp`, or directory |
| `--crf <0..51>` | `16` (or `$TELA_CRF`) | H.264 `libx264` CRF quality for `.mp4` output; `0` = lossless |
| `--pix-fmt <fmt>` | `yuv420p` | H.264 pixel format for `.mp4` output: `yuv420p` or `yuv444p` |
| `--size <WxH\|Xmp>` | `0.92mp`, or `16mp` for `MiniMax-H3-Image` | Output resolution such as `1280x704`, `1728x2368`, `2432x3328`, `0.92mp`, `16mp` |
| `--width <px>`, `--height <px>` | from `--size` | Explicit width and height in pixels, multiples of 32 |
| `--frames <N>` | auto: `1` for image ext, guide length for guided video, `73` otherwise | Frame count: `1` for stills, `17k+5` such as `73`, `124`, `209`, `243` for video |
| `--seed <N>` | `0` | Deterministic RNG seed; `-1` picks a cryptographic random seed |
| `--sampler <name>` | `lcm` | `lcm`, `euler`, `piflow`, or `res_multistep` (`piflow` defaults to the `pi-H3 1.5` schedule: `max_raw_t=1.0`, `final_step_size_scale=0.5`; `res_multistep` is ComfyUI's second-order exponential integrator and enables distilled LoRAs trained against `res_multistep`) |
| `--steps <N>` | schedule length | Step count for `euler`, `lcm`, `piflow`, and `res_multistep` (e.g. `25` for base models, `4` for `pi-H3`); automatically generates the shifted sigma schedule from `--shift` (preferred over hand-copied `--knots` for standard base-model runs) |
| `--knots <csv>` | Pika 6-step ladder | Comma-separated sigma schedule ending in `0.0`; overrides `--shift` for the **video** schedule while `--shift` still controls the `video -> audio` sigma mapping (use for custom distilled ladders like LightX2V 8-step, Viggle Remake, or legacy `pi-H3 1.0`) |
| `--cfg <float>` | `1.0` | Classifier-free guidance scale; `>1.0` enables `--prompt-neg` |
| `--shift <V/A>` | `12/3` | Dual-clock video/audio flow shift; `12/3` for default and `pi-H3`, `6/3` for LightX2V 8-step FL2VA |
| `--dwd-adapter <path>` | off | Full LakonLab [`pi-H3 1.5`](https://huggingface.co/Lakonik/pi-H3) `.safetensors`; loads all 544 tensors and bypasses the 2.4B Video VAE |
| `--image-vae <mode\|path>` | `auto` | 2D FP16 `MiniMaxH3ImageVAE` for `--frames 1` stills only; `auto` prefers `ostris_h3_image_vae_fp16` and falls back to `minimax_h3_image_vae_fp16`; `off` forces 3D Video VAE |
| `--quant <part>=<type>` | `dit=int8` (`w4a8` for INT4 ckpts, `nvfp4` for NVFP4 ckpts), `vae-video-dec=int8`, `vae-video-enc=int8`, `text=auto` | Repeatable: `dit=bf16\|int8\|w4a4\|w4a8\|nvfp4\|nvfp4a8`, `attn=fp4\|fp8\|int8`, `attn-dense=f16\|fp4\|fp8\|int8`, `attn-sparse=fp4\|fp8\|int8`, `vae-video-enc=int8\|fp16`, `vae-video-dec=int8\|int8:bf16\|int4`, `text=auto\|int8\|int4\|w4a8\|nvfp4\|nvfp4a8` (`text=auto` prefers `nvfp4_awq` as `nvfp4a8` on Blackwell, then `qwen3vl_32b_minimax_h3_int4` as `w4a8`, then INT8; `nvfp4`, `nvfp4a8`, and `attn*=fp4` require `sm_120`/`sm_121`; `w4a4` and `vae-video-dec=int4` require `sm_86`/`sm_89`) |
| `--act-scales <path>` | auto: bundled `h3-act-scales.safetensors` / `h3-image-act-scales.safetensors` | Per-channel activation RMS scales `.safetensors` for `tela quantize` (INT4 and NVFP4) and on-the-fly auto-calibration |
| `--hessians <dir>` | off | Empirical Hessian directory (`block_00.bin`..`block_49.bin` + `manifest.json`, or `video/` + optional `audio/`) for native Full-Hessian GPTQ in `tela quantize` |
| `--capture-hessians <dir>` | off | Stream empirical `[K × K]` DiT Hessians (`< 1 GB` extra VRAM, multi-run accumulative) to `<dir>` during `tela render` |
| `--cuda-graph <mode>` | `off` | Opt-in static-shape DiT CUDA Graph capture: `off`, `on`, or `auto` (`<= 16,384` tokens); bit-exact with eager mode |
| `--lora <spec>` | preset default | Repeatable `file[:strength[:fold\|branch\|ref]]`; supports Diffusers `.lora_A/.lora_B`, Civitai Kohya `lora_unet_*.lora_down/.lora_up`, and `pi-H3` adapters in Video VAE mode (auto-folds DiT overrides without DWD); passing `--lora <file>` automatically replaces preset defaults — pass `--lora none` only to run with zero LoRAs |
| `--audio <mode\|path>` | `forced` with single guide or single audio, else `generate` | `forced`, `generate`, `none`, or path to external audio file; multiple audio refs default to `generate` and reject `forced` |
| `--spark <on\|off>` | `on` via the default preset when neither `--preset` nor `--checkpoint` is given, else `off`; `min_rows = 12288` | Toggle Spark-H3 block-sparse attention; tune with `--spark-topk`, `--spark-warmup`, `--spark-min-rows` |
| `--ref-tokens <spec>` | `full` | Optional reference-token pruning (reference tokens = the latent tokens of the `--ref` pictures and videos): `full` keeps all of them; `codec[:drop]` is [CodecOPSD](https://arxiv.org/abs/2611.31184), which drops redundant reference tokens chosen by an H.264 codec (motion vectors and residuals; by default at least 70% of each reference video's tokens, `drop=0.70`) and requires the CodecOPSD `:ref` LoRA ([HikariDawn/CodecOPSD-H3-Ref2VA](https://huggingface.co/HikariDawn/CodecOPSD-H3-Ref2VA)); `pcrg[:drop[:sigma]]` is training-free |
| `--ref-mask <path>` | off | Optional foreground keep-mask video or image for reference pruning |
| `--ref-vlm-drop <on\|off>` | `on` | Toggle VLM-side reference token pruning when `--ref-tokens codec` is active |
| `--ref-cache <mode>` | `off` | [DnA](https://arxiv.org/abs/2612.06310) source-KV caching ([project page](https://cornell-vailab.github.io/DnA/)): `off`, `auto` (enables at `>= 35%` reusable ref tokens), `dna` (`{0}` for `<= 8` steps, `{0, steps/2}` for `> 8` steps), or `dna:<steps>` such as `dna:0,3`; stacks with Spark-H3 |
| `--step-cache <mode>` | `off` | Opt-in step caching: `off`, `reuse`, `tea`, or `taylor`; use `--step-cache-thresh 0.30` for 25-step Euler |
| `--vram-budget <tier>` | `auto` | Hard VRAM cap: `auto`, or `<amount>mb`/`<amount>mib` (MiB) or `<amount>gb`/`<amount>gib` (GiB) such as `6gb`, `8gb`, `12gb`, `16gb`, `7230mb`, up to `1024 GiB` |
| `--qkv-chunk <mode>` | `auto` | Chunked QKV single-pass producer: `auto` uses `4096` above `32,768` tokens and `off` on short clips, or pass `off` or an explicit multiple of 64 |
| `--window-frames <N>` | `0` | Temporal context window length such as `141`; `0` runs single-pass whenever VRAM allows |
| `--window-overlap <N>` | `0` | Context window overlap frames such as `39` |
| `--window-blend <mode>` | `auto` | Overlap blend mode: `auto` (picks `pin` for T2V/I2V and `average` for guided V2V), `warmup[:steps[:carry]]` (e.g. `warmup:4:5` sequential warm-up + joint MultiDiffusion polish), `pin[:carry]`, or `average` |
| `--window-rope <mode>` | `local` | Window RoPE mode: `local` or `global` |
| `--preview <mode>` | `auto` | Live CLI HUD: `auto` on TTY, `on`, or `off` |
| `--device <idx>` | `0` | CUDA GPU index |

---

## Environment Variables

Explicit CLI flags override environment variables.

### Core Runtime & CLI

| Variable | Default | Description |
|---|---|---|
| `TELA_MODELS` | `~/.tela/models` | Primary model root and default write target (`refmods/`). Bare filenames search here first. Overridden by `--models`. |
| `COMFYUI_MODELS` | `~/ComfyUI/models` (plus `%USERPROFILE%\Documents\ComfyUI\models` on Windows) | Optional read-only fallback root for ComfyUI weights. Accepts a `models/` folder, a ComfyUI root, or a Windows Portable root; set `off` or `none` to disable. Ignored when `--models` is passed. |
| `TELA_CACHE` | `~/.cache/h3`, fallback `<tmp>/h3` | Cache root for auto-calibrated DiT weights in `w4a4/` and `nvfp4/`, and packed W4A16 text encoder weights in `text-w4a16/`. |
| `TELA_OUTPUT_DIR` | `~/tela-output` | Output folder used when `-o` is omitted on `tela render`. |
| `TELA_OUTPUT_NAME` | `%date:yyyy-MM-dd%_%counter%_%guide%_%prompt%_s%seed%` | Default ComfyUI-style filename template when `-o` is omitted or a directory. Overridden by `--name`. |
| `TELA_OVERWRITE` | `0` | Set `1` to overwrite explicit `-o <file>` targets instead of auto-bumping (`file_00001.ext`). |
| `TELA_CRF` | `16` | Default H.264 `libx264` CRF (`0..51`, `0` = lossless) for `.mp4` encoding. Overridden by `--crf`. |
| `TELA_VRAM_BUDGET` | `auto` | VRAM ceiling for DiT, text encoder, and VAEs such as `6gb`, `8gb`, `12gb`, `16gb`, `7230mb`. Overridden by `--vram-budget`. |
| `TELA_PRELOAD_CODECS` | `off` | Set `1`, `true`, or `on` to keep Qwen3-VL and VAEs resident in host RAM when host RAM exceeds 40 GB with `--quant text=int4` (36 GB with `text=int8`) and VRAM budget exceeds 12 GB. Overridden by `--preload-codecs`. |
| `TELA_PREVIEW_PROTO` | `auto` | Force terminal preview protocol: `auto`, `kitty`, or `ansi`. |
| `NO_COLOR` | unset | Any non-empty value disables ANSI color and Kitty Graphics, falling back to 7-bit monochrome ASCII. |
| `TERM`, `TERM_PROGRAM`, `KITTY_WINDOW_ID`, `TMUX`, `STY` | OS terminal | Terminal capability probes used by `--preview auto` and Kitty Graphics detection. |
| `TMPDIR` | OS temp dir | Temp directory for transient CodecOPSD MP4 motion-vector extraction. |

### Runtime Safety & Testing Overrides

| Variable | Default | Description |
|---|---|---|
| `H3_HOST_RAM_MB` | physical RAM | Override reported host RAM in MiB to test low-RAM streaming paths on larger machines. |
| `H3_HOST_PIN_LIMIT_MB` | `min(75% RAM, RAM - 4 GB)` on Linux, `min(50% RAM, RAM - 4 GB)` on Windows, `50% RAM` when RAM is `4 GB` or less | Override pinned host-memory ceiling in MiB for Qwen3-VL weights and host-pinned rings. |
| `H3_CODEC_FFMPEG` | `$H3_DATA/tools/ffmpeg-7.0.2` → `ffmpeg` | Explicit path to pinned FFmpeg 7.0.2 binary for reproducible CodecOPSD x264 motion vectors. |
| `H3_DATA` | unset | Optional auxiliary tools and test fixtures root. |
