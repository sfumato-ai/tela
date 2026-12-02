---
name: tela
description: Run bare-metal MiniMax-H3 video and image generation with the sfumato-ai/tela C++20/CUDA engine (Ref2VA, Multi-Ref, 1.5-16.15 MP Zero-Shot Ref-to-Image, T2I, FL2VA T2V+Audio, I2V+Audio, Euler+CFG, native 544-tensor pi-H3 DWD 2/4/8-step+Audio, 6-24 GB VRAM streaming, 60s+ MultiDiffusion, tela quantize, and persistent tela serve HTTP daemon). Use whenever installing tela, running tela doctor, downloading MiniMax-H3 weights, choosing W4A4 vs W4A8 vs INT8 precision, composing CLI renders, or driving tela serve over HTTP.
---

# `tela` — Bare-Metal MiniMax-H3 Inference Skill

`tela` (`https://github.com/sfumato-ai/tela`) is a zero-Python, zero-PyTorch C++20/CUDA inference engine for **MiniMax-H3** on consumer NVIDIA GPUs (**6–24 GB VRAM**, `sm_86` / `sm_89` / `sm_120`, Linux & Windows).

---

## 1. Install, Inspect & Fetch Weights

### Check Readiness First

```bash
tela --version          # expected: sfumato tela 0.3.0 (abi v2)
tela doctor --json      # checks GPU, sm_arch, VRAM, 6-24 GB residency, models, cache, ffmpeg
```

### Install Prebuilt Binary (Fastest)

Download from `https://github.com/sfumato-ai/tela/releases` (requires NVIDIA driver + CUDA 12.x `libcublasLt`, plus `ffmpeg` and `ffprobe` on `PATH` for MP4 muxing):

```bash
# Linux (built on Ubuntu 22.04 with static libstdc++ + bundled libcudart.so.12)
tar -xzf tela-linux-x86_64.tar.gz -C ~/.local
export PATH="$HOME/.local/bin:$PATH"
```

On Windows, extract `tela-windows-x86_64.zip` and add its `bin/` folder to `PATH`.

Or build from source (CUDA Toolkit 12.8+, CMake 3.28+, Ninja, `g++-13`/`g++-15` on Linux or MSVC 2022 on Windows):

```bash
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --parallel && cmake --install build --prefix ~/.local
```

### Model Directory Layout & Weight Downloads

`tela` never auto-downloads weights. It resolves models in order: `--models <dir>` → `$TELA_MODELS` → `$H3_MODELS` → **`~/.tela/models`** (default) → **`~/ComfyUI/models`** (auto-fallback). Existing ComfyUI users can share their folder automatically or symlink `mkdir -p ~/.tela && ln -s ~/ComfyUI/models ~/.tela/models`:

```text
~/.tela/models/          # or $TELA_MODELS / ~/ComfyUI/models
├── diffusion_models/    # DiT checkpoints (11.77-11.78 GB INT4, 21 GB INT8 Ref2VA / FL2VA / H3-Image)
├── text_encoders/       # qwen3vl_32b_minimax_h3_int8_convrot.safetensors
├── vae/                 # Video VAE FP16+INT8, BigVGAN Audio VAE, 2D Image VAEs
└── loras/               # Ref2VA 6-step LoRA, FL2VA 8-step Turbo LoRA, Kohya/Diffusers LoRAs, pi-H3 DWD adapters
```

```bash
export TELA_MODELS="${TELA_MODELS:-${H3_MODELS:-$HOME/.tela/models}}"
mkdir -p "$TELA_MODELS"/{diffusion_models,text_encoders,vae,loras}

# 1. Required base stack (Qwen3-VL 32B + Video VAE FP16/INT8 + BigVGAN Audio VAE)
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  vae/minimax_h3_video_vae_fp16.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  --local-dir "$TELA_MODELS"

# 2. Flagship Sfumato INT4/W4A8 DiT checkpoints (each drives BOTH --quant dit=w4a8 & dit=int4; ~1 s load, 0 s calib)
#    - Ref2VA 6-step (11.77 GB): dit/minimax-h3-ref2va-int4.safetensors
#    - FL2VA 25-step base T2V/I2V/Speech, Audio+Video balanced (11.78 GB, 50/50 resident at 15-25 s): dit/minimax-h3-fl2va-int4.safetensors
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  dit/minimax-h3-ref2va-int4.safetensors \
  dit/minimax-h3-fl2va-int4.safetensors \
  --local-dir /tmp/h3-dl
mv /tmp/h3-dl/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"

# 3. 2D Image VAE (1.11 GB — required for MiniMax-H3-Image & strongly recommended for --frames 1 stills: 8x faster decode)
huggingface-cli download Comfy-Org/MiniMax-H3-Image \
  vae/minimax_h3_image_vae_fp16.safetensors --local-dir "$TELA_MODELS"
# Optional Ostris 2D Image VAE (lowest 16 px grid on Ref2VA --frames 1 stills):
huggingface-cli download ostris/ostris_h3_image_vae \
  ostris_h3_image_vae_fp16.safetensors --local-dir "$TELA_MODELS/vae"

# 4. Optional: FL2VA base + 8-step Turbo LoRA (pure T2V) and Stanford pi-H3 DWD adapters (2/4/8-step)
huggingface-cli download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors \
  --local-dir "$TELA_MODELS"
huggingface-cli download Lakonik/pi-H3 \
  pi_h3_4step_dwd_adapter_int8_convrot.safetensors \
  pi_h3_2step_dwd_adapter_int8_convrot.safetensors \
  --local-dir "$TELA_MODELS/loras"
```

Place community Ref2VA LoRA `pika_h3_flex_ref2va_v1_bf16.safetensors` in `$TELA_MODELS/loras/` for 6-step Ref2VA/I2V/T2I (if absent, run undistilled 25-step Euler with `--lora none --sampler euler` per Recipe 6). Optional 21 GB INT8 oracle (`Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors`) goes in `$TELA_MODELS/diffusion_models/`. *(ComfyUI drop-in node `ComfyUI-Tela` is coming soon.)*

---

## 2. Defaults, Precision & Critical Rules

### Important Engine Defaults (Do Not Guess)

- **Quantization default:** `--quant dit=int8` (automatically `--quant dit=w4a8` for self-contained INT4 checkpoints), `--quant vae-dec=int8`, `--quant vae-enc=int8`, `--quant text=int8`. Explicit `--quant dit=int4` / `--quant vae-dec=int4` (`W4A4`) require `sm_86`/`sm_89` and are rejected cleanly on `sm_90+` (Hopper/Blackwell).
- **Seed default:** `--seed 0` (deterministic). Pass `--seed -1` for a random seed.
- **Spark sparse attention (`--spark on`):** Passing `--checkpoint` or `--preset` skips `presets/default.txt`, leaving attention **dense** unless you pass `--spark on`. Always add `--spark on` for video and `≥ 8 MP` stills.
- **Reference prompt tags:** Image `--ref` files map in order to `<Picture 1>`, `<Picture 2>`, …; a guide video `--ref` maps to `<Video 1>`.

### Choosing `--quant dit=...`

| Need | Flag | Checkpoint | VRAM | Tradeoff |
|---|---|---|---:|---|
| **Fastest Ref2VA (`W4A4`)** | `--quant dit=int4` | `minimax-h3-ref2va-int4.safetensors` | `11.9 GB` | Fastest DiT (`26.7 s` warm 3 s `0.92 MP` on 4090) |
| **★ Best skin / lowest flicker Ref2VA (`W4A8`)** | `--quant dit=w4a8 --quant vae-dec=int8` | **Same** `minimax-h3-ref2va-int4.safetensors` | `11.9 GB` | Highest INT4 quality (`−31.6%` flicker); also works for 25-step 4–16 MP stills & 6–16 GB GPUs |
| **★ FL2VA Base T2V / Speech (`W4A8` / `W4A4`)** | `--quant dit=w4a8` (or `dit=int4`) | `minimax-h3-fl2va-int4.safetensors` | `11.9 GB` | Per-modality Audio+Video balanced (`−68.7%` audio error); **50/50 resident on 24 GB even at 15–25 s** |
| **INT8 oracle / 25-step stills** | `--quant dit=int8 --quant vae-dec=int8` | `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors` | `21.0 GB` | Reference quality on 24 GB+ GPUs |
| **FL2VA INT8 & `pi-H3` DWD** | `--quant dit=int8` | `minimax_h3_fl2va_pruned_int8_convrot.safetensors` | `21.0 GB` | Required base for `pi-H3` DWD and INT8 FL2VA oracle |

### Critical LoRA & Sampler Rules

- **NEVER run 6-step `lcm` with `--lora none`!** 6-step `lcm` requires a distilled 6-step LoRA (`pika_h3_flex_ref2va_v1_bf16.safetensors:1.0`). With `--lora none` (undistilled base), always use `--sampler euler` with 25-step knots.
- **Always pass `--lora none` first** before adding explicit `--lora` flags to clear preset LoRAs.
- **Pre-quantized INT4 (`minimax-h3-ref2va-int4.safetensors`) requires `:branch` LoRAs** (`:fold` is rejected):
  ```bash
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch
  ```
- **Base INT8/BF16 checkpoints** accept `:fold` (default, 0 ms runtime cost) or pre-baking via `tela quantize`. Both Diffusers (`.lora_A/.lora_B`) and Civitai Kohya (`lora_unet_*.lora_down/.lora_up`) LoRA `.safetensors` files load natively.

### Choosing `--image-vae` (Stills Only · `--frames 1`)

- **`--image-vae auto` (default):** Automatically picks `~/.tela/models/vae/ostris_h3_image_vae_fp16.safetensors` first for all `--frames 1` stills (`MiniMax-H3-Image`, `Ref2VA`, `FL2VA`) — cutting the `16×16` ViT patch-boundary grid by **−85% to −100%** on smooth skin/bokeh at **0 ms** extra decode time (`0.80 s` at 16.82 MP on 4090) — falling back to `minimax_h3_image_vae_fp16.safetensors` (or the 3D Video VAE on video checkpoints). Pass `--image-vae minimax_h3_image_vae_fp16.safetensors` for strict upstream official parity.
- Pass `--image-vae <filename>` to pick a specific file, or `--image-vae off` to force the 3D Video VAE.
- Video (`--frames > 1`) always uses the 3D Video VAE.

### Choosing `--vram-budget`

| Free VRAM | Flag | Behavior |
|---|---|---|
| `>= 16 GB` | `--vram-budget auto` | `50/50` blocks resident (also auto-adapts on smaller cards) |
| `12 GB` | `--vram-budget 12gb` | `36/50` resident, async 2 MiB hugepage Ring |
| `8 GB` | `--vram-budget 8gb` | `17–20/50` resident |
| `6 GB` | `--vram-budget 6gb` | `0–9/50` resident, micro-batched VAE (`5.5 GiB` peak, 0 OOM) |

- **`--qkv-chunk <auto|off|N>`:** Defaults to `auto` (`4096` rows on long renders `> 32,768` tokens, `off` on short clips), shrinking the `[S, 12288]` QKV scratch to 96 MiB chunks (`-3.86 GiB` peak VRAM and `-6.5 s` DiT on 15.1 s FL2VA). Pass `--qkv-chunk off` to materialize the full `[S, 12288]` buffer or `--qkv-chunk <N>` (multiple of 64) to override.

> **6–8 GB streaming prerequisites:** Use the 11.77 GB INT4 checkpoint (`dit=int4` or `dit=w4a8`) on a host with **32–64 GB system RAM** for double-buffered hugepage streaming.

---

## 3. Exact Verified CLI Recipes

> **CLI conventions:** Negative prompts use `--prompt-neg` (`prompt_neg` in HTTP JSON). `@/abs/prompt.txt` works on CLI only (not HTTP). Omit `-o` to auto-save into `$TELA_OUTPUT_DIR` (`~/tela-output/`). Add `--preview on` for the live TTY HUD + Kitty Graphics final image.

### 1. Ref2VA Character Swap (Video + Guide Audio · `W4A8 HQ` or `W4A4 Fast`)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors \
  --quant dit=w4a8 --quant vae-dec=int8 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/sheet.png:0.92mp \
  --ref /abs/guide.mp4 \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, preserving her exact facial structure, clothing, motion, and lighting." \
  --audio forced --size 0.92mp --seed 1489 \
  -o /abs/swap.mp4
```

*(For `--prompt @/abs/prompt.txt`, reference the image sheet as `<Picture 1>` and the guide video as `<Video 1>`. For a separate guide audio file `.wav`/`.mp3`, pass `--ref /abs/guide.wav`; if the guide `.mp4` has no audio track, use `--audio generate` or `--audio none` since `--audio forced` requires an audio track.)*

### 2. Multi-Ref Compositional Video (`<Picture 1..N>` + Generated Stereo Audio)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors \
  --quant dit=w4a8 --quant vae-dec=int8 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/character.png:0.92mp --ref /abs/prop.png:512x512 \
  --size 736x1024 --frames 73 --audio generate --seed -1 \
  --prompt "The woman from <Picture 1> holds the prop from <Picture 2> at a sunlit cafe." \
  -o /abs/multiref.mp4
```

### 3. Image-to-Video (`I2V` + 32 kHz Stereo BigVGAN Audio)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors \
  --quant dit=int4 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref /abs/start_frame.png:736x1024 \
  --size 736x1024 --frames 73 --audio generate --seed -1 \
  --prompt "Animate <Picture 1>: subtle natural smile and gentle breeze in her hair, soft street ambience." \
  -o /abs/i2v.mp4
```

### 4. Pure Text-to-Video + Synchronized Speech/Audio (`FL2VA` INT4/W4A8 or INT8)

```bash
# 4a. 25-step Base FL2VA T2V + Speech (11.78 GB Audio+Video balanced, 50/50 resident on 24 GB at 15-25 s!)
#     Use --quant dit=w4a8 (HQ) or --quant dit=int4 (fastest W4A4) on minimax-h3-fl2va-int4.safetensors
tela render \
  --checkpoint minimax-h3-fl2va-int4.safetensors \
  --quant dit=w4a8 --quant vae-dec=int8 \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 \
  --lora none --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.986,0.972,0.957,0.940,0.923,0.905,0.885,0.864,0.842,0.818,0.792,0.765,0.735,0.702,0.667,0.628,0.585,0.538,0.486,0.429,0.364,0.290,0.207,0.111,0.0 \
  --size 736x1312 --frames 362 --audio generate --seed -1 \
  --prompt @/abs/speech_15s_prompt.txt \
  -o /abs/t2v_fl2va_15s.mp4

# 4b. FL2VA INT8 + LightX2V 8-Step Turbo
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --quant vae-dec=int8 --spark on \
  --lora none --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --size 1280x704 --frames 73 --audio generate --seed -1 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio." \
  -o /abs/t2v_fl2va.mp4
```

### 5. Stanford `pi-H3` Decoding Without a Decoder (`2 / 4 / 8 Steps` + 32 kHz Audio)

`--dwd-adapter` loads all 544 adapter tensors + `SolH3DWDHead` (0 Video VAE Decoder) on top of `minimax_h3_fl2va_pruned_int8_convrot.safetensors`:
- **4-step (recommended):** `--steps 4 --dwd-adapter pi_h3_4step_dwd_adapter_int8_convrot.safetensors`
- **8-step (sharpest):** `--steps 8 --dwd-adapter pi_h3_4step_dwd_adapter_int8_convrot.safetensors`
- **2-step (fastest draft):** `--steps 2 --dwd-adapter pi_h3_2step_dwd_adapter_int8_convrot.safetensors`

```bash
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --sampler piflow --steps 4 --shift 12/3 --spark on --lora none \
  --dwd-adapter pi_h3_4step_dwd_adapter_int8_convrot.safetensors \
  --width 1280 --height 736 --frames 73 --cfg 1.0 --audio generate --seed 3003 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio." \
  -o /abs/pih3_4step.mp4
```

### 6. Native `4 MP / 8.09 MP / 16.15 MP` Stills (25-Step Base Euler · Zero Upscaler)

Omit `--ref` for pure T2I, or pass `--ref /abs/face.png:640x768` for zero-shot identity lock (`1728x2368` = 4 MP). Image extensions (`.png`, `.jpg`, `.webp`) auto-set `--frames 1 --audio none` and automatically use `MiniMaxH3ImageVAE` FP16 if present in `~/.tela/models/vae/` (or `$TELA_MODELS`/`$H3_MODELS`/`~/ComfyUI/models`). For native **16 MP** stills (`3552x4736` / `4096x4096`), dedicated `MiniMax-H3-Image` (`minimax-h3-image-int4.safetensors` / `minimax_h3_image_pruned_int8_convrot.safetensors`) is **~4× faster** and defaults to 16 MP + 6-step PDD automatically:

```bash
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --spark on --frames 1 --audio none --image-vae auto \
  --lora none --sampler euler --cfg 1.0 \
  --knots 1.0,0.986,0.972,0.957,0.940,0.923,0.905,0.885,0.864,0.842,0.818,0.792,0.765,0.735,0.702,0.667,0.628,0.585,0.538,0.486,0.429,0.364,0.290,0.207,0.111,0.0 \
  --ref /abs/face.png:640x768 --size 2432x3328 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> at a Milanese sidewalk cafe." \
  -o /abs/portrait_8mp.png
```

### 7. Fast 6-Step Text-to-Image (`2–4 MP`)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors \
  --quant dit=w4a8 --quant vae-dec=int8 --frames 1 --audio none --image-vae auto \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --size 1216x1664 --seed -1 \
  --prompt "Editorial monochrome portrait, soft north window light, 50mm f/1.8" \
  -o /abs/fast_2mp.png
```

### 8. Long-Video Context Windows & Per-Window Prompt Splitting (`15 s–60 s+`)

- **Single-pass by default:** Omit `--window-frames` for clips up to ~15 s on 24 GB GPUs — `tela` computes single-pass VRAM fit directly (no artificial `10.8 s` cap) and only auto-windows if the single-pass arena would overflow VRAM (logging why + suggesting `--quant dit=w4a8` to `stderr`).
- **Explicit windowing & blend mode (`--window-blend auto|average|pin`):**
  - `auto` *(default)*: uses **`pin`** (sequential `mask=0` overlap pinning + 75 ms audio crossfade, zero speech/mouth ghosting) for unguided T2V/I2V, and **`average`** (MultiDiffusion pyramid averaging) for `--ref <guide.mp4>` V2V swaps.
  - Override explicitly with `--window-blend pin` or `--window-blend average`.
- **Per-window prompt splitting (prevents repeating dialogue/actions in Window 2+):**
  - Use **` || `** (anywhere, including multiline prompts) or **` | `** (single-paragraph prompts) to pass explicit per-window prompts directly. Prompts without a delimiter are reused as-is across windows (never silently rewritten).

```bash
# Guided V2V long swap (auto selects average)
--window-frames 141 --window-overlap 39 --window-blend auto --window-rope local

# Unguided T2V talking-head with explicit per-window split (auto selects pin)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --lora none \
  --sampler euler --cfg 1.0 --shift 6/3 --size 576x1024 --frames 141 --audio generate \
  --window-frames 90 --window-overlap 22 --window-blend pin \
  --prompt "Beat 1 visual + <d>[English] First line of speech.</d> || Beat 2 visual + <d>[English] Second line of speech.</d>" \
  -o /abs/long_talking.mp4
```

### 9. 6–8 GB VRAM Zero-OOM Streaming

Add `--vram-budget 6gb` (or `8gb`) to any INT4 recipe (requires 32–64 GB host RAM):

```bash
--vram-budget 6gb --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8
```

### 10. Bake a Custom Self-Contained INT4 Checkpoint (`tela quantize`)

```bash
tela quantize \
  --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  -o /abs/custom-int4.safetensors
```

---

## 4. Driving Persistent `tela serve` (Preferred for Multi-Render Batches)

Start `tela serve` once for 2+ renders to keep weights, codecs, and the Qwen3-VL `<Picture 1..N>` KV prefix cache warm:

```bash
tela serve \
  --checkpoint minimax-h3-ref2va-int4.safetensors \
  --quant dit=w4a8 --quant vae-dec=int8 --spark on \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --listen 127.0.0.1:8765
```

### HTTP Contract & Examples

- **Startup readiness:** Poll `GET /health` until `{"ok": true, "ready": true}`.
- **Required fields in `POST /render`:** `"prompt"` and `"out"` (omitting either returns `400`).
- **Prompts are ALWAYS literal text:** Do **not** pass `"@/abs/prompt.txt"` over HTTP (`@file` is CLI-only; HTTP renders the literal string).
- **Integer seed:** Use JSON integer `"seed": -1` for random (`"random"` returns `400`).
- **Stills over HTTP:** Image `"out"` paths (`.png`/`.jpg`/`.jpeg`/`.webp`) auto-set `"frames": 1` (when `"frames"` is omitted or `0`) and `"audio": "none"`; `"image_vae"` inherits the server default (`"auto"` unless started with `--image-vae off`, or pass `"image_vae": "auto"` explicitly).
- **Separate guide audio over HTTP:** Put `.wav`/`.mp3` files inside `"refs": [..., "/abs/guide.wav"]` (`"audio"` only accepts `"forced"`, `"generate"`, or `"none"`).
- **Non-top-level options:** Pass `knots`, `shift`, `lora`, `checkpoint`, `quant`, and `spark` inside `"options": [...]` (`reset` and `device` are rejected).
- **Framing:** Send an explicit `Content-Length` header (`Transfer-Encoding: chunked` is rejected).

```bash
# 1. Wait until ready
curl -fsS http://127.0.0.1:8765/health

# 2. Render (literal prompt, explicit out)
curl -fsS -X POST http://127.0.0.1:8765/render \
  -H "Content-Type: application/json" \
  -d '{
    "refs": ["/abs/sheet.png:0.92mp", "/abs/guide.mp4"],
    "prompt": "Replace the person in <Video 1> with the woman from <Picture 1>, preserving motion and lighting.",
    "prompt_neg": "",
    "cfg": 1.0,
    "sampler": "lcm",
    "size": "0.92mp",
    "seed": 1489,
    "audio": "forced",
    "vram_budget": "auto",
    "options": ["spark=on"],
    "out": "/abs/out.mp4"
  }'

# 3. Reclaim VRAM on demand without stopping the daemon (restores in ~0.5 s on next render)
curl -fsS -X POST http://127.0.0.1:8765/free
```

**Optional top-level JSON fields:** `refs`, `prompt_neg`, `cfg`, `sampler`, `steps`, `size`, `width`, `height`, `frames`, `seed`, `audio`, `vram_budget`, `image_vae` (`"auto"` | `"off"` | path, stills only), `dwd_adapter`, `ref_mask`, `window_frames`, `window_overlap`, `window_rope` (`"local"` | `"global"`), `window_blend` (`"auto"` | `"average"` | `"pin"`), `options` (`["quant=dit=int4", "spark=on", "lora=none", "knots=...", "shift=..."]`).

**Responses:**
- `200 OK`: `{"ok": true, "out", "wall_ms", "dit_ms", "encode_ms", "pack_ms", "restore_ms", "sample_ms", "decode_ms", "io_ms", "cache_hit", "frames", "width", "height", "audio_samples", "audio_rate"}`
- `400` / `404` / `500` / `503`: `{"ok": false, "error": "..."}`

---

## 5. Agent Operational Tips & Guardrails

- **Non-interactive runs:** Pass `--preview off` (or rely on non-TTY auto-disable) and read structured `stages`/`clip` logs from **`stderr`** (only `tela doctor`, `--version`, and `--help` write to `stdout`).
- **Dimensions:** Explicit `WxH` dimensions must be multiples of 32 (prefer `--size 0.92mp` to preserve input aspect ratio).
- **Frame counts:** Valid counts are `1` (stills) or `17k + 5` (`22`, `39`, `56`, `73`, `90`, `124`, `141`, `243`).
- **Interrupts:** `tela render` exits cleanly in `< 100 ms` on `SIGINT` (exit `130`) and `SIGTERM` (exit `143` on POSIX); `tela serve` drains cleanly on `SIGINT` / `SIGTERM`.
- **Checkpoint choice:** Use `minimax-h3-fl2va-int4.safetensors` (`--quant dit=w4a8` or `dit=int4`) or `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (`--quant dit=int8`) for pure zero-ref T2V / talking-head (`--audio generate`); reserve `minimax-h3-ref2va-int4.safetensors` / `ref2va` checkpoints for `--ref` identity/character swaps; use `minimax-h3-image-int4.safetensors` / `minimax_h3_image_pruned_int8_convrot.safetensors` for native 16 MP stills.
- **Fast 25-step Euler `FL2VA` speedup (`0` extra VRAM):** Add `--step-cache tea --step-cache-thresh 0.30 --spark-topk 0.15 --spark-warmup 0.12` on 25-step Euler renders (`steps >= 12`). Protects 24% warmup + 20% cooldown (A/V lip-sync lock) and gates both video & audio `rel_l1` (`~1.60×–1.65×` faster W4A8 at `26–28 dB` PSNR; `~2.0×–2.5×` faster with `--quant dit=int4`).
- **Fast failure diagnosis:** Always run `tela doctor --json` first to verify `~/.tela/models` (`$TELA_MODELS` / `$H3_MODELS` / `~/ComfyUI/models` fallback), free VRAM, and `ffmpeg`.
