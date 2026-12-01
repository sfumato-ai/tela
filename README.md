<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/tela-banner-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/tela-banner-light.png">
    <img alt="sfumato · tela — Bare-metal C++20/CUDA inference engine for MiniMax-H3" src="docs/assets/tela-banner-dark.png" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/sfumato-ai/tela/releases"><strong>Release v0.3.1</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/sfumato-ai/MiniMax-H3-INT4"><strong>Weights (Ref2VA · FL2VA · H3-Image INT4/W4A8)</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/sfumato-ai/tela-showcase"><strong>Full-HD Showcase &amp; Metrics</strong></a>
  &nbsp;·&nbsp;
  <strong>ComfyUI-Tela (coming soon)</strong>
  &nbsp;·&nbsp;
  <a href="docs/calibration.md"><strong>Calibration</strong></a>
  &nbsp;·&nbsp;
  <a href="docs/tricks.md"><strong>88 Engineering Tricks</strong></a>
  &nbsp;·&nbsp;
  <a href="skills/tela/SKILL.md"><strong>Agent Skill</strong></a>
</p>

# tela

**Bare-metal C++20/CUDA inference engine for the entire MiniMax-H3 family (`Ref2VA`, `FL2VA`, `MiniMax-H3-Image`, and `pi-H3`) — zero Python, zero PyTorch, zero `libtorch`.**
Beats ComfyUI 0.45 (`SageAttention` + `comfy-aimdo`) on every modality in 100% measured apples-to-apples dense benchmarks, cuts VRAM by **27%–43%** with calibrated **11.8 GB INT4/W4A8** checkpoints, and streams the full ~54B stack cleanly down to **6 GB VRAM** with zero OOMs.

| Live RTX 4090 CLI HUD · Still (35mm Flash · 411 TOPS) | Live RTX 4090 CLI HUD · Video (`W4A4` 11.9 GB) |
|:---:|:---:|
| <img src="docs/assets/cli-hud-live.gif" width="400" alt="RTX 4090 still Kitty HUD"> | <img src="docs/assets/cli-hud-crush-video.gif" width="400" alt="RTX 4090 video mini-GIF Kitty HUD"> |
| 25-step base Euler (`DiT 6.7 s · dec 0.8 s`) snapping to sharp Kitty photo | 94-frame live mini-GIF during steps `1/6→6/6` snapping to sharp Kitty frame (`dec 1.4 s`) |

- **100% measured apples-to-apples vs ComfyUI 0.45 (RTX 4090, `n=5` warm runs ± `1σ`, Dense `--spark off` on both, zero estimates):** `tela` `INT8` beats ComfyUI 0.45 on every single workload (**`1.22×`** 16.82 MP `H3-Image`, **`1.24×`** Ref2VA 3 s, **`1.28×`** I2V 3 s, **`1.36×`** T2V 3 s, **`2.44×–3.23×`** faster cold boot), while flagship calibrated **`W4A8`** stays faster than ComfyUI INT8 at **`−27%` to `−43%` peak VRAM** (`13.3–17.2 GiB` vs `23.3–23.5 GiB` — fits comfortably on **16 GB GPUs**). Enabling `--spark on` adds another `1.25–1.5×` on video & 16 MP stills.
- **Three canonical `11.8 GB` Full-Hessian INT4 checkpoints (`Ref2VA`, `FL2VA`, `H3-Image`) on [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4):** Each loads in `1.37 s` (0 s runtime calibration) and drives both **`--quant dit=w4a8`** (flagship quality, 8-bit activations) and **`--quant dit=int4`** (`W4A4`, fastest). `FL2VA` uses Audio+Video balanced Hessians (`−68.7%` audio error); `H3-Image` uses native `8–16 MP` T2I+`--ref` Hessians (`−59.7%` Hessian error vs uncalibrated, 4/4 held-out 16.82 MP wins).
- **Native `MiniMax-H3-Image` 16.82 MP (`3552×4736`) stills + Ostris default 2D Image VAE:** Auto-detects 6-step PDD sigmas, `euler`, `cfg=1.0`, and `16 MP` default (`16.0 s` DiT in W4A8 / `12.4 s` INT8 / `10.3 s` W4A4 + **`0.80 s`** decode on RTX 4090, `13.1 GiB` peak VRAM). `--image-vae auto` prefers `ostris_h3_image_vae_fp16` (`−85%` to `−100%` `16 px` ViT patch-seam excess at `0.00 s` extra decode) with automatic fallback to official `minimax_h3_image_vae_fp16`.
- **`--qkv-chunk auto` (`−3.86 GiB` VRAM @ 15.1 s FL2VA), 6 GB streaming, 60 s+ MultiDiffusion & Civitai Kohya LoRAs:** Single-pass chunked QKV trims peak VRAM from `20.96 → 17.10 GiB` on 15.1 s video with faster DiT (`−6.5 s`), MultiDiffusion holds flat O(1) VRAM to 60 s (`1,433 f`), native `lora/stack.cpp` loads both ComfyUI and Civitai Kohya (`lora_unet_*`) LoRAs, and `~/.tela/models` works out of the box with zero env vars.
- **Zero-leak production hardened (RTX 4090 `sm_89` + RTX 3090 `sm_86`):** 0 compiler warnings across all 252 targets, **31/31** CPU CTests PASS under ASan+UBSan+LSan, `h3-validate` 3/3 PASS (`INT8` / `W4A8` / `W4A4`), `compute-sanitizer` 0 errors / 0 hazards, 0 register spills across all CUDA kernels, and inline **Kitty Graphics Protocol** final preview.

<p align="center">
  <img src="docs/assets/fig_speedup_vs_comfyui.png" alt="ComfyUI 0.45 vs tela v0.3.0 Speed and Peak VRAM Across Modalities (INT8 and Calibrated W4A8, RTX 4090)" width="100%">
</p>

<p align="center">
  <img src="docs/assets/fig_ref2va_scaling.png" alt="Ref2VA Duration Scaling 3s 5s 10s on RTX 4090 (ComfyUI 0.45 INT8 vs tela INT8 vs tela Calibrated W4A8)" width="100%">
</p>

---

## Visual Proof of Work — The *La Dama* Stress-Test Story

> **Pre-Calibrated Checkpoints (`Ref2VA`, `FL2VA` & `MiniMax-H3-Image` — Zero Subject LoRA Training):**
> - **`Ref2VA` INT4 (`W4A8` / `W4A4` / `6 GB`):** [`sfumato-ai/MiniMax-H3-INT4/dit/minimax-h3-ref2va-int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-ref2va-int4.safetensors) (`11.77 GB` Full-Hessian HSVDQuant + Hadamard-GPTQ quant of `Singularity v1.3`; drives both `--quant dit=w4a8` and `--quant dit=int4`)
> - **`FL2VA` INT4 (`W4A8` / `W4A4` · 25-Step Base T2V/I2V/Speech):** [`sfumato-ai/MiniMax-H3-INT4/dit/minimax-h3-fl2va-int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-fl2va-int4.safetensors) (`11.78 GB` **per-modality Audio+Video balanced** Full-Hessian quant of `minimax_h3_fl2va_pruned_int8_convrot`; 50/50 resident on 24 GB even at 15–25 s; drives both `--quant dit=w4a8` and `--quant dit=int4`)
> - **`MiniMax-H3-Image` INT4 (`W4A8` / `W4A4` · Native 16.82 MP Stills):** [`sfumato-ai/MiniMax-H3-INT4/dit/minimax-h3-image-int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-image-int4.safetensors) (`11.79 GB` **native `8–16 MP` T2I + `--ref` Full-Hessian** quant — `−59.7%` Hessian error vs uncalibrated, 6-step PDD auto-detected, **`13.1 GiB`** peak VRAM at 16.82 MP; drives both `--quant dit=w4a8` and `--quant dit=int4`)
> - **`FL2VA` INT8 Oracle (Pure `T2V` + Audio & `pi-H3`):** [`Comfy-Org/MiniMax-H3`](https://huggingface.co/Comfy-Org/MiniMax-H3) (`minimax_h3_fl2va_pruned_int8_convrot.safetensors`, 21.0 GB) + optional `minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors` or `pi_h3_{2,4}step_dwd_adapter_int8_convrot.safetensors` (544 tensors loaded natively, **0 Video VAE Decoder**)
> - **`Ref2VA` INT8 Oracle (`Ref2VA`, `I2V`, `1.5–16.15 MP` Stills):** `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors` (21.0 GB)
> - **Why per-modality calibration matters for `FL2VA`:** In MiniMax-H3's unified joint DiT, `Kind::audio` is only `~1%` of tokens — video-only calibration (`0.59–0.74` cos sim to audio `x_rms`) misses `25×–52×` SwiGLU outliers in `blocks.41..49.mlp.fc2`, causing `3×` higher audio Hessian error and lip-sync collapse. Our trace-normalized joint Hessian `H_bal = H_v/tr(H_v) + 0.15·H_a/tr(H_a)` + ratio-capped `av15_c4` scales ([`calibration/h3-act-scales.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/calibration/h3-act-scales.safetensors)) cuts audio Hessian error by **`−68.7%` (`3.19×`)** at only `+3.2%` video delta — restoring INT8-grade lip-sync in `11.78 GB` (see [`docs/calibration.md`](docs/calibration.md)).
>
> *Sfumato* ("in the manner of smoke") is Leonardo da Vinci's painting technique. We pull his public-domain *Lady with an Ermine* (c. 1489) out of her painting into one studio character sheet (`dama_sheet_final.png`, front + back + close-up) and pass that single `<Picture 1>` into every swap, animation, and ultra-high-res still below — **zero subject LoRA training**. **Click any GIF or preview for the full HD MP4 (with audio) or lossless PNG on [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase).**

| Source Painting · Leonardo da Vinci (c. 1489) | Input Character Sheet (`<Picture 1>` · `dama_sheet_final.png`) |
|:---:|:---:|
| <img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_painting_1489.jpg" height="230" alt="Leonardo da Vinci Lady with an Ermine 1489"> | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_sheet_final.jpg" height="230" alt="La Dama studio character sheet front back and close-up">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_sheet_final.png) |
| Public-domain oil on walnut panel (Czartoryski Museum) | Single `<Picture 1>` passed to every `Ref2VA` swap & `1.5–16.15 MP` still below |

> **Reading the Fidelity Metrics (`dB` & `SSIM`):** Every quantized run (`W4A8`, `W4A4`, `6 GB Stream`) is compared pixel-for-pixel against the full **21 GB INT8 Oracle** at the exact same seed.
> - **PSNR (`dB`, Peak Signal-to-Noise Ratio, higher is closer to INT8):** Logarithmic pixel-accuracy scale — every **`+6 dB` cuts pixel error in half**. On stochastic diffusion video, **`> 20 dB`** is a strong visual match, **`23–26 dB`** is nearly indistinguishable side-by-side, and **`> 28 dB`** is virtually identical.
> - **SSIM (`0.0–1.0`, Structural Similarity, higher is better):** Measures perceived structure, edges, and facial alignment rather than raw pixel MSE (`> 0.85` tight structural lock).

### Chapter 1 · `Ref2VA` Character Swap — Full-Body 5.17 s & 3 s Swaps From 21 GB Down to 6 GB VRAM

Every row uses the exact same `dama_sheet_final.png` (`<Picture 1>`), motion guide (`<Video 1>`), prompt, seed, and forced 48 kHz guide audio on RTX 4090. Across close-up, driving, mountain, and **full head-to-toe 5.17 s (124-frame) body swaps**, **11.77 GB INT4 (`W4A8` / `W4A4`)** and **6 GB VRAM streaming** preserve *La Dama*'s face, Renaissance bodice, sleeves, and pleated skirt where ComfyUI OOMs.
*ComfyUI INT8 baseline on `crush` (3 s · 0.92 MP): **48.3 s** (RTX 4090) / **117.4 s** (RTX 3090) · ComfyUI at 6 GB: **OOM**.*

| Input Guide (`<Video 1>`) | INT8 Oracle (21 GB) | ★ W4A8 (11.9 GB) | W4A4 (11.9 GB) | 6 GB Stream |
|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-steps-5s.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-steps-5s.mp4)<br>**1 · Full-Body Steps (5.17 s · 124 f)** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_int8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_int8.mp4)<br>DiT 55.9 s · Dec 4.7 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_w4a8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_w4a8.mp4)<br>DiT 73.8 s · **24.46 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_w4a4.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_w4a4.mp4)<br>DiT **58.7 s** · Dec **2.4 s** · 22.57 dB | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_steps5s_6gb.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_steps5s_6gb.mp4)<br>3-win global · **21.50 dB** · 0 OOM |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-crush-3s.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-crush-3s.mp4)<br>**2 · `crush` (3 s · 73 f)** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_int8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_int8.mp4)<br>DiT 27.5 s · Dec 2.7 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_w4a8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_w4a8.mp4)<br>DiT 33.6 s · **20.85 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_w4a4.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_w4a4.mp4)<br>DiT **24.1 s** · Dec **1.4 s** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_6gb.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_6gb.mp4)<br>DiT 33.6 s (**+0.0%**) · 20.56 dB |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/drive-car-night-3s.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/drive-car-night-3s.mp4)<br>**3 · Night Car (3 s · 73 f)** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_int8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_int8.mp4)<br>DiT 28.0 s · Wall 35.3 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_w4a8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_w4a8.mp4)<br>DiT 34.4 s · **26.16 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_w4a4.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_w4a4.mp4)<br>DiT **24.7 s** · **27.80 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_car_6gb.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_car_6gb.mp4)<br>DiT 34.3 s · **26.15 dB** (0.930) |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-mountain-3s.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-mountain-3s.mp4)<br>**4 · Alpine Ridge (3 s · 73 f)** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_int8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_int8.mp4)<br>DiT 27.0 s · Dec 2.8 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_w4a8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_w4a8.mp4)<br>DiT 41.7 s · **23.65 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_w4a4.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_w4a4.mp4)<br>DiT **23.7 s** · Dec **1.4 s** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_mountain_6gb.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_mountain_6gb.mp4)<br>DiT 33.0 s · **23.60 dB** |

*Need even faster Ref2VA?* Opt-in [CodecOPSD (`dama_crush_codecopsd.mp4`)](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_codecopsd.mp4) prunes reference tokens down to **18.9 s DiT / 25.0 s wall** (1.94× vs ComfyUI). Additional pure-Ref2VA scenes (no motion guide, generated 32 kHz BigVGAN audio): [Candlelit Palazzo + Live Ermine (24.5 s)](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_palazzo_ermine_w4a8.mp4) · [Rainy Shinjuku Walk (26.4 s)](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_tokyo_walk_w4a8.mp4).

---

### Chapter 2 · Breaking the Memory Wall — `MultiDiffusion` Long-Video Windowing (`3 s → 10 s → 60 s`)

What happens when a shot stretches past 3 seconds? Naive full-sequence attention explodes quadratically in VRAM and OOMs. `tela` implements **per-step MultiDiffusion temporal context windows** (`--window-frames 141 --window-overlap 39 --window-rope local`) on MiniMax-H3's `5k+2` latent grid with pyramid blending — locking peak VRAM strictly flat at **O(1)** from 6 s all the way to **60 s (1,433 frames)** with **zero seam pops** (`ΔY_seam / ΔY_intra = 0.959×`).

| Real 10.1 s Motion Guide (`243 f` · 48 kHz Audio) | ★ `tela` MultiDiffusion 2-Window Output (`W4A8` · `243 f` · 0 Seam Pop) | Flat-VRAM Scaling (W4A4 Folded · 0.92 MP · RTX 4090) |
|:---:|:---:|:---|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/guide-crush-10s-real.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/guide-crush-10s-real.mp4)<br>Full `crush-source.mp4` (`10.125 s`) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_crush_10s_windowed_w4a8.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_crush_10s_windowed_w4a8.mp4)<br>**2 windows** · DiT 171.5 s · Dec 9.3 s · 20.4 GB | **5.9 s (1 win):** 17,425 MiB · 61.4 s DiT<br>**10.1 s (2 win):** 17,423 MiB · **123.6 s DiT** *(−18.3 s faster than full-seq!)*<br>**20.0 s (5 win):** 17,423 MiB (**−0.01%**) · 311.5 s DiT<br>**60.0 s (14 win · 1,433 f):** **17,423 MiB (−0.01% O(1))** · **1.001× linear** · seam `0.959×` |

---

### Chapter 3 · Two Ways to Generate Images (`MiniMax-H3-Image` 16.82 MP vs `Ref2VA --frames 1` 4 MP) & `I2V + Audio`

`tela` gives you **two clean paths** for zero-shot character photography — zero subject LoRA, zero upscaler:

| Path | Best Resolution | Steps | RTX 4090 `W4A8` DiT / Dec / VRAM | When to Use |
|---|---|---|---|---|
| **1 · ★ `MiniMax-H3-Image` (Recommended)** | **Native 16.82 MP** (`3552×4736`) | **6** (PDD auto) | **`16.0 s`** / **`0.80 s`** / **`13.1 GiB`** | **Default for all still photography** — **4.1× more pixels** and **41% faster DiT** than `Ref2VA --frames 1` at 4 MP (`INT8`: `12.4 s` DiT · `W4A4`: `10.3 s` DiT). |
| **2 · `Ref2VA` / `FL2VA --frames 1`** | **4.09 MP** (`1728×2368`) | **25** (Euler) | `27.1 s` / `1.6 s` / `13.1 GiB` | Convenient single-checkpoint workflow when you already have a video model loaded and want a quick 4 MP frame (e.g. first frame for I2V). |

> **Why `--image-vae auto` defaults to `ostris_h3_image_vae_fp16.safetensors`:**
> MiniMax’s official `minimax_h3_image_vae_fp16` is a 24-layer `16×16`-patch 2D ViT whose non-overlapping linear unpatchify leaves a faint `16×16` micro-grid on smooth skin and bokeh (mean smooth seam ratio `1.151`). Drop `ostris_h3_image_vae_fp16.safetensors` (`1.11 GB`) into `~/.tela/models/vae/` and `tela` picks it up automatically for all `--frames 1` stills — cutting that `16×16` seam excess by **`−85%` to `−100%`** (mean ratio `0.995`) at **`0.00 s`** extra decode time (`0.80 s` at 16.82 MP on RTX 4090), while falling back automatically to official `minimax_h3_image_vae_fp16` if Ostris is absent.

<p align="center">
  <img src="docs/assets/fig_ostris_vs_official_1to1.png" alt="1:1 Cheek Zoom Proof: Official 2D Image VAE (16x16 patch seams visible) vs Ostris 2D Image VAE default (clean organic skin at 0.00 s extra decode)" width="100%">
</p>

#### 3A · 4-Scene Zero-Shot Instagram Showcase (`cara-face.png` + T2I · All `H3-Image` at 16.82 MP vs `Ref2VA` at 4 MP · RTX 4090)

Every row passes one raw face crop ([`cara-face.png`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/cara-face.png)) as `--ref <Picture 1>` with zero LoRA (**click any image for the full lossless 16.82 MP / 4 MP PNG on `sfumato-ai/tela-showcase`**):

| Scene | `Ref2VA --frames 1` · 4 MP W4A8 (`27.1 s` DiT) | `H3-Image` 16.82 MP · INT8 (`12.4 s` DiT · `21.6 GiB`) | ★ `H3-Image` 16.82 MP · Calib W4A8 (`16.0 s` DiT · `13.1 GiB`) | `H3-Image` 16.82 MP · Calib W4A4 (`10.3 s` DiT · `13.1 GiB`) |
|:---:|:---:|:---:|:---:|:---:|
| **1 · Retro Diner**<br>*(Cara ref)* | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_ref2va_w4a8_4mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_ref2va_w4a8_4mp.png)<br>4.09 MP · `30.4 s` wall | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_int8_16mp.png)<br>16.82 MP · [Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_w4a8_16mp.png)<br>**16.82 MP** · `22.0 s` · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_01_diner_cara_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_01_diner_cara_h3image_w4a4_16mp.png)<br>16.82 MP · `16.4 s` wall |
| **2 · Matcha Café**<br>*(Cara ref)* | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_ref2va_w4a8_4mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_ref2va_w4a8_4mp.png)<br>4.09 MP · `29.8 s` wall | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_int8_16mp.png)<br>16.82 MP · [Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_w4a8_16mp.png)<br>**16.82 MP** · `22.3 s` · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_02_matcha_cafe_cara_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_02_matcha_cafe_cara_h3image_w4a4_16mp.png)<br>16.82 MP · `16.6 s` wall |
| **3 · Golden Hallway**<br>*(Cara ref)* | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_ref2va_w4a8_4mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_ref2va_w4a8_4mp.png)<br>4.09 MP · `29.6 s` wall | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_int8_16mp.png)<br>16.82 MP · [Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_w4a8_16mp.png)<br>**16.82 MP** · `22.1 s` · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_cara_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_cara_h3image_w4a4_16mp.png)<br>16.82 MP · `16.4 s` wall |
| **4 · Boutique Flash**<br>*(Cara ref)* | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_ref2va_w4a8_4mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_ref2va_w4a8_4mp.png)<br>4.09 MP · `29.9 s` wall | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_int8_16mp.png)<br>16.82 MP · [Official VAE](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_w4a8_16mp.png)<br>**16.82 MP** · `22.0 s` · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_w4a8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_04_boutique_flash_cara_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_04_boutique_flash_cara_h3image_w4a4_16mp.png)<br>16.82 MP · `16.1 s` wall |
| **5 · Golden Hallway**<br>*(Pure T2I, no ref)* | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_ref2va_w4a8_4mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_ref2va_w4a8_4mp.png)<br>4.09 MP · `14.3 s` DiT | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_h3image_int8_16mp.png)<br>16.82 MP · `11.3 s` DiT | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_h3image_w4a8_16mp.png)<br>**16.82 MP** · `14.8 s` DiT | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/ig_03_golden_hallway_t2i_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/ig_03_golden_hallway_t2i_h3image_w4a4_16mp.png)<br>16.82 MP · `9.4 s` DiT |

#### 3B · *La Dama* (`dama_sheet_final.png`, Zero-Shot) — 4 MP `Ref2VA --frames 1` vs Native 16.82 MP `MiniMax-H3-Image`

| Scene (`--ref dama_sheet_final.png`) | `Ref2VA --frames 1` · 4 MP W4A8 | `H3-Image` 16.82 MP · INT8 (Ostris) | ★ `H3-Image` 16.82 MP · Calib W4A8 (Ostris) | `H3-Image` 16.82 MP · Calib W4A4 (Ostris) |
|:---:|:---:|:---:|:---:|:---:|
| **1 · Milan Sidewalk Café** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_milan_cafe_w4a8.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_milan_cafe_w4a8.png)<br>4.09 MP · `23.3 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_milan_cafe_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_milan_cafe_h3image_int8_16mp.png)<br>16.82 MP · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_milan_cafe_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_milan_cafe_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_milan_cafe_h3image_w4a8_16mp.png)<br>**16.82 MP** · `13.1 GiB` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_milan_cafe_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_milan_cafe_h3image_w4a4_16mp.png)<br>16.82 MP · `10.7 s` DiT |
| **2 · Tokyo Shinjuku Neon** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_tokyo_neon_w4a8.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_tokyo_neon_w4a8.png)<br>4.09 MP · `21.9 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_tokyo_neon_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_tokyo_neon_h3image_int8_16mp.png)<br>16.82 MP · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_tokyo_neon_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_tokyo_neon_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_tokyo_neon_h3image_w4a8_16mp.png)<br>**16.82 MP** · `13.1 GiB` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_tokyo_neon_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_tokyo_neon_h3image_w4a4_16mp.png)<br>16.82 MP · `10.7 s` DiT |
| **3 · Milan Art Gallery Flash** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_gallery_flash_w4a8.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_gallery_flash_w4a8.png)<br>4.09 MP · `22.1 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_gallery_flash_h3image_int8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_gallery_flash_h3image_int8_16mp.png)<br>16.82 MP · [Official](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_gallery_flash_h3image_int8_official_16mp.png) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_gallery_flash_h3image_w4a8_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_gallery_flash_h3image_w4a8_16mp.png)<br>**16.82 MP** · `13.1 GiB` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_gallery_flash_h3image_w4a4_16mp.jpg" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_gallery_flash_h3image_w4a4_16mp.png)<br>16.82 MP · `10.7 s` DiT |

#### 3C · Image-to-Video Matrix (`I2V + BigVGAN Stereo Audio` · `736×1024` · 73 f · RTX 4090)

Animating all three 4 MP *La Dama* stills with synchronized 32 kHz stereo BigVGAN audio.
*Measured ComfyUI 0.45 INT8 baseline (Dense, `n=5`): **`26.64 ± 1.96 s`** (`23.3 GiB`) → `tela` `INT8`: **`20.78 ± 0.06 s`** (**`1.28×`**) · `tela` `W4A8`: **`23.28 ± 0.03 s`** (**`1.14×`**, **`15.1 GiB` −35% VRAM**) · `tela` `W4A4`: **`16.46 ± 0.01 s`** (**`1.62×`**).*

| Input 4 MP Frame | INT8 Oracle (21 GB) | ★ W4A8 (11.9 GB) | W4A4 (11.9 GB) |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_milan_cafe.jpg" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_milan_cafe.png)<br>**1 · Milan Café** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_int8.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_milan_int8.mp4)<br>Wall 19.6 s · DiT 13.4 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_w4a8.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_milan_w4a8.mp4)<br>Wall 22.0 s · **21.64 dB** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_milan_w4a4.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_milan_w4a4.mp4)<br>Wall **15.1 s** · Dec **1.12 s** |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_tokyo_neon.jpg" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_tokyo_neon.png)<br>**2 · Tokyo Neon** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_tokyo_int8.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_tokyo_int8.mp4)<br>Wall 24.8 s · DiT 13.4 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_tokyo_w4a8.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_tokyo_w4a8.mp4)<br>Wall 22.2 s · 19.15 dB | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_tokyo_w4a4.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_tokyo_w4a4.mp4)<br>Wall **15.7 s** · **20.06 dB** |
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/previews/dama_4mp_gallery_flash.jpg" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/stills/dama_4mp_gallery_flash.png)<br>**3 · Art Gallery Flash** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_gallery_int8.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_gallery_int8.mp4)<br>Wall 18.5 s · DiT 13.4 s | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_gallery_w4a8.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_gallery_w4a8.mp4)<br>Wall 21.0 s · **24.73 dB** (0.873) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/dama_i2v_gallery_w4a4.gif" width="185">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/dama_i2v_gallery_w4a4.mp4)<br>Wall **14.5 s** · **25.47 dB** (0.888) |

---

### Chapter 4 · Pure Creation — `FL2VA` T2V + Audio vs Decoder-Free Stanford `pi-H3` DWD (2 / 4 / 8 Steps)

Drop every reference image — and then drop the entire **2.4B Video VAE Decoder** via native full-adapter Stanford **`pi-H3` DWD** (`--dwd-adapter` automatically applies all 544 tensors: 97 full DiT overrides + 276 rank-64 LoRAs + 171 `SolH3DWDHead` pixel-refiner weights, plus synchronized **32 kHz stereo BigVGAN audio**).
*Reference PyTorch `Lakonik/ComfyUI-piFlow` 4-step on RTX 3090: **56.9 s** → `tela pi-H3` 4-step on RTX 3090: **33.1 s (1.73× faster)** · 2-step draft: **22.1 s** · 8-step HQ (4-step adapter at `--steps 8`): **58.3 s** — all with **0 Video VAE Decoder** and deep cinema contrast (`p01 = 0–6`, `p99 = 230–252`).*

| Scene (`73 f` · 3 s · Audio) | FL2VA + LightX2V 8-Step (3090) | pi-H3 2-Step DWD (22–24 s · 3090) | ★ pi-H3 4-Step DWD (33 s · 1.73×) | ★ pi-H3 8-Step DWD (58 s · Sharpest) |
|:---:|:---:|:---:|:---:|:---:|
| **1 · Tokyo Alley** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_tokyo_neon_fl2va.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_tokyo_neon_fl2va.mp4)<br>DiT 65.9 s · 32 kHz audio | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_tokyo_2step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_tokyo_2step.mp4)<br>DiT **13.9 s** · 0 VAE · Audio | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_tokyo_4step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_tokyo_4step.mp4)<br>DiT **25.1 s** · 0 VAE · Audio | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_tokyo_8step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_tokyo_8step.mp4)<br>DiT **50.4 s** · 0 VAE · Audio |
| **2 · Espresso** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_espresso_macro_fl2va.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_espresso_macro_fl2va.mp4)<br>DiT 65.9 s · 32 kHz audio | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_espresso_2step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_espresso_2step.mp4)<br>DiT **13.9 s** + DWD **5.0 s** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_espresso_4step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_espresso_4step.mp4)<br>DiT **24.9 s** + DWD **5.1 s** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_espresso_8step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_espresso_8step.mp4)<br>DiT **50.5 s** + DWD **5.1 s** |
| **3 · Amalfi Cliffs** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/t2v_amalfi_cliffs_fl2va.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/t2v_amalfi_cliffs_fl2va.mp4)<br>DiT 65.9 s · 32 kHz audio | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_amalfi_2step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_amalfi_2step.mp4)<br>DiT **14.2 s** + DWD **5.2 s** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_amalfi_4step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_amalfi_4step.mp4)<br>DiT **25.3 s** + DWD **5.1 s** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/2687e70958b9824daa314cb2d9acd38a8ea95b07/gifs/pih3_amalfi_8step.gif" width="160">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/2687e70958b9824daa314cb2d9acd38a8ea95b07/videos/pih3_amalfi_8step.mp4)<br>DiT **50.5 s** + DWD **5.1 s** |

#### 4B · Synchronized Talking-Head UGC Speech (`3 s`, `15.1 s`, `20 s` & `25 s` Single-Pass · Kohya Realism LoRA · RTX 4090)

`--step-cache tea --step-cache-thresh 0.30` (audio-safe `x0`-space step skipping: protects 24% warmup + 20% cooldown and gates both video & audio `rel_l1`, skipping 8–9/25 steps with **0 extra VRAM**) and `--spark-topk 0.15 --spark-warmup 0.12` work across **BF16, INT8 (`dit=int8`), W4A8 (`dit=w4a8`), and W4A4 (`dit=int4`)**. Click any GIF below for the full MP4 with synchronized **32 kHz stereo BigVGAN speech**:

**15.1 s Single-Pass UGC Speech (`736×1312` · `0.97 MP` · 362 frames · 50/50 Resident in `11.78 GB` `FL2VA` · includes Kohya `RealismSlider 0.8` LoRA before/after & 4-step `pi-H3` DWD):**

| `W4A8` 25-Step Base (`11m 56s`) | ★ `W4A8` + Spark + Tea (`7m 21s` · `1.62×`) | `W4A4` + Spark + Tea (`6m 05s` · `1.96×`) | ★ + `RealismSlider 0.8` LoRA (`7m 37s`) | ★ 4-Step `pi-H3` DWD (`1m 40s` · `5.4×`) |
|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_avbal_w4a8_base.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_avbal_w4a8_base.mp4)<br>DiT `678.6 s` · `51/51` words | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_avbal_w4a8_spark_tea.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_avbal_w4a8_spark_tea.mp4)<br>DiT `410.4 s` · **`27.85 dB`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_avbal_w4a4_spark_tea.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_avbal_w4a4_spark_tea.mp4)<br>DiT **`337.6 s`** · `51/51` words | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_realism08_w4a8_fast.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_realism08_w4a8_fast.mp4)<br>Kohya LoRA on `W4A8 Fast` · natural skin pores | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/s15_pih3_4step_dwd.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/s15_pih3_4step_dwd.mp4)<br>DiT `98.8 s` + DWD `1.2 s` · 0 Video VAE |

| Config (`15.1 s · 736×1312 · 362 f · RTX 4090`) | Skips | End-to-End Time | Breakdown (DiT / Enc / Dec) | End-to-End Speedup | Quality (`audit_video`) |
|---|---:|---:|---|---:|---|
| `W4A8` baseline (`dit=w4a8`) | `0/25` | `11m 56s` (`715.7 s`) | `678.6 s / 21.2 s / 14.1 s` | `1.00×` | `51/51` words · `0` repeats · Sharp `88.6` |
| `W4A8` + Spark `0.15/0.12` + `tea 0.30` | `9/25` | **`7m 21s`** (`441.3 s`) | `410.4 s / 14.5 s / 14.1 s` | **`1.62×`** | **`27.85 dB`** PSNR · `51/51` words · Sharp `86.5` |
| `W4A4 (dit=int4)` + Spark `0.15/0.12` + `tea 0.30` | `8/25` | **`6m 05s`** (`365.7 s`) | `337.6 s / 12.8 s / 14.1 s` | **`1.96×`** | `51/51` words · `0` repeats · AV corr `0.378` |
| `W4A8` Fast + Kohya `RealismSlider` (`0.8`) | `9/25` | **`7m 37s`** | native `lora_unet_*` branch | `1.57×` | `51/51` words · natural skin texture & pores |
| 4-Step `pi-H3` DWD (`--steps 4`, 0 Video VAE) | `4 st` | **`~1m 51s`** (`1m 40s` DiT+Dec) | `98.8 s DiT / 1.2 s DWD` | **`~5.4×`** | Clean face & hands · high-contrast cinema grade |

**20.0 s & 25.0 s Continuous Single-Pass Speech (`576×1024` · `481 f` / `597 f` · 50/50 Resident `11.78 GB` `FL2VA` W4A8 · Zero Seams):**

| `20.0 s` Single-Pass Stock (`481 f`) | `20.0 s` Single-Pass + RIFLEx `j=8` | ★ `25.0 s` Single-Pass Stock (`597 f`) | ★ `25.0 s` Single-Pass + RIFLEx `j=8` |
|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1a_20s_stock.gif" width="165">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1a_20s_stock.mp4)<br>`531 s` · `62/62` words (`0` rep) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1b_20s_riflex.gif" width="165">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1b_20s_riflex.mp4)<br>`531 s` · `62/62` words · corr `0.489` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1c_25s_stock.gif" width="165">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1c_25s_stock.mp4)<br>`729 s` · **`78/78` words** (`0` rep) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/b1d_25s_riflex.gif" width="165">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/b1d_25s_riflex.mp4)<br>`725 s` · `78/78` words · lag `−35.9 ms` |

**3.0 s UGC Speech Comparison (`736×1312` · `0.92 MP` · 73 frames · 25-step Euler · RTX 4090):**

| `INT8` Oracle (`21.0 GB`) | `W4A8` Base (`11.8 GB`) | `W4A8` + `tea 0.30` | ★ `W4A8` + Spark + `tea` | ★ `W4A4` + Spark + `tea` |
|:---:|:---:|:---:|:---:|:---:|
| [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/h01_ugc__int8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/h01_ugc__int8.mp4)<br>`~82 s` · DiT `63.8 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/c0_base_w4a8.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/c0_base_w4a8.mp4)<br>`~102 s` · DiT `82.8 s` | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/c3d_tea_c2_t30_a10.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/c3d_tea_c2_t30_a10.mp4)<br>**`74.4 s`** · **`31.6 dB`** | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/h01_w4a8_spark_tea.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/h01_w4a8_spark_tea.mp4)<br>**`75.7 s`** · DiT **`51.9 s`** (`26.2 dB`) | [<img src="https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/gifs/h01_w4a4_spark_tea.gif" width="150">](https://huggingface.co/datasets/sfumato-ai/tela-showcase/blob/main/videos/h01_w4a4_spark_tea.mp4)<br>**`55.5 s`** (`1.48×` vs INT8) |

| Config | Model Size | End-to-End Time | Breakdown (DiT / Enc / Dec) | vs W4A8 Base | vs INT8 Base |
|---|---:|---:|---|---:|---:|
| `INT8` baseline (`dit=int8`) | `21.0 GB` | `~82 s` | `63.8 s / ~15 s / 2.8 s` | `1.24×` | `1.00×` |
| `W4A8` baseline (`dit=w4a8`) | `11.8 GB` | `~102 s` | `82.8 s / ~15 s / 2.8 s` | `1.00×` | `0.80×` |
| `W4A8` + `tea 0.30` (default Spark `0.20`) | `11.8 GB` | **`74.4 s`** | `55.3 s / 14.5 s / 2.8 s` | `1.37×` | `1.10×` (`31.6 dB`) |
| `W4A8` + Spark `0.15/0.12` + `tea 0.30` | `11.8 GB` | **`75.7 s`** | **`51.9 s`** `/ 18.5 s / 2.8 s` | **`1.35×`** | **`1.08×`** (`26.2 dB`) |
| `W4A4 (dit=int4)` + Spark `0.15/0.12` + `tea 0.30` | `11.8 GB` | **`55.5 s`** | **`35.5 s`** `/ 15.7 s / 2.8 s` | **`1.84×`** | **`1.48×`** |

*(Why is raw `W4A8` slower than `INT8` on a 3 s clip? At 3 s, `21 GB` INT8 still fits in VRAM while `W4A8` unpacks 4-bit weights to INT8 per step. On longer 15–25 s renders, `21 GB` INT8 must stream blocks over PCIe whereas `11.8 GB` W4A8/W4A4 stays 50/50 resident.)*

---

## Installation

### 1. Install the Binary

**Prebuilt release** (Linux & Windows · fatbin `sm_86;sm_89;sm_120` · requires NVIDIA driver supporting CUDA 12.8+ and `ffmpeg` in `PATH`):

```bash
# Download tela-linux-x86_64.tar.gz (or tela-windows-x86_64.zip) from GitHub Releases
tar -xzf tela-linux-x86_64.tar.gz -C ~/.local
export PATH="$HOME/.local/bin:$PATH"
tela --version   # sfumato tela 0.3.0 (abi v2)
```

**Runtime requirements (prebuilt binaries):**
- **GPU:** NVIDIA Ampere / Ada / Blackwell (`sm_86`, `sm_89`, `sm_120`; 6 GB–24+ GB VRAM) with NVIDIA driver + CUDA 12.x `libcublasLt` (already present if you have CUDA Toolkit 12.x or PyTorch/ComfyUI `cu12*`).
- **OS:** Linux x86_64 binaries are compiled on Ubuntu 22.04 with static `libstdc++` and bundled `libcudart.so.12` so they run across Ubuntu 22.04/24.04, Debian 12+, Arch, Fedora, Pop!_OS, RunPod, and Vast.ai. Windows x86_64 binaries target Windows 10/11.
- **Media:** `ffmpeg` and `ffprobe` on `PATH` for MP4 video/audio muxing (`tela doctor` verifies everything in one command).

**Or build from source** (CUDA Toolkit 12.8+, CMake 3.28+, Ninja, `g++-13`/`g++-15` on Linux or MSVC 2022 on Windows):

```bash
git clone https://github.com/sfumato-ai/tela.git && cd tela

# Fast single-GPU local build (auto-detects your GPU arch; on Ubuntu 22.04 pass -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13)
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --parallel && cmake --install build --prefix ~/.local

# Optional: verify CPU unit tests (zero GPU required)
ctest --test-dir build -L cpu --output-on-failure
```
> For portable multi-GPU release fatbins, replace `-DCMAKE_CUDA_ARCHITECTURES=native` with `-DCMAKE_CUDA_ARCHITECTURES="86;89;120"`. On Windows, run the same `cmake` commands from an **x64 Native Tools Command Prompt for VS 2022**.

### 2. Model Directory & Weights

`tela` uses **`~/.tela/models`** as its canonical default model directory — and automatically falls back to **`~/ComfyUI/models`** if `~/.tela/models` does not exist yet (full resolution order: `--models <dir>` → `$TELA_MODELS` → `$H3_MODELS` → `~/.tela/models` → `~/ComfyUI/models`). Existing ComfyUI users can also symlink zero-copy (`mkdir -p ~/.tela && ln -s ~/ComfyUI/models ~/.tela/models`):

```text
~/.tela/models/
├── diffusion_models/
│   ├── minimax-h3-ref2va-int4.safetensors                    # 11.77 GB Sfumato INT4 Ref2VA (W4A8 + W4A4)
│   ├── minimax-h3-fl2va-int4.safetensors                     # 11.78 GB Sfumato INT4 FL2VA Audio+Video balanced (W4A8 + W4A4)
│   ├── minimax-h3-image-int4.safetensors                     # 11.79 GB Sfumato INT4 MiniMax-H3-Image 16 MP (W4A8 + W4A4)
│   ├── minimax_h3_fl2va_pruned_int8_convrot.safetensors           # optional 21 GB FL2VA INT8 base (pure T2V & pi-H3)
│   └── Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors # optional 21 GB Ref2VA INT8 oracle
├── text_encoders/
│   └── qwen3vl_32b_minimax_h3_int8_convrot.safetensors            # Qwen3-VL 32B multimodal encoder
├── vae/
│   ├── minimax_h3_video_vae_fp16.safetensors                      # 2.4B ViT3D Video VAE (encode & fallback)
│   ├── minimax_h3_video_vae_int8_convrot.safetensors              # 2.4B ViT3D Video VAE INT8/INT4 decoder
│   ├── ostris_h3_image_vae_fp16.safetensors                       # recommended 1.11 GB 2D Image VAE (default for all stills: −85% to −100% 16px grid)
│   ├── minimax_h3_image_vae_fp16.safetensors                      # official 1.11 GB 2D Image VAE (automatic fallback)
│   └── minimax_h3_audio_vae_fp32.safetensors                      # BigVGAN Audio VAE
└── loras/
    ├── pika_h3_flex_ref2va_v1_bf16.safetensors                    # 6-step Ref2VA LoRA
    ├── minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors
    └── pi_h3_{2,4}step_dwd_adapter_int8_convrot.safetensors       # optional Stanford pi-H3 DWD adapters
```

**Download Weights** (`tela` does **not** auto-download weights — share your existing ComfyUI folder or populate `~/.tela/models` with these verified Hugging Face commands):

```bash
export TELA_MODELS="${TELA_MODELS:-$HOME/.tela/models}"
mkdir -p "$TELA_MODELS"/{diffusion_models,text_encoders,vae,loras}

# 1. Required base stack (Qwen3-VL 32B + Video VAE + BigVGAN Audio VAE)
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors \
  vae/minimax_h3_video_vae_fp16.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  --local-dir "$TELA_MODELS"

# 2. Flagship Sfumato INT4/W4A8 DiT checkpoints (each drives BOTH --quant dit=w4a8 & dit=int4; 0 s calib, 1.37 s load)
#    - Ref2VA 6-step (11.77 GB): dit/minimax-h3-ref2va-int4.safetensors
#    - FL2VA 25-step base T2V/I2V/Speech, Audio+Video balanced (11.78 GB): dit/minimax-h3-fl2va-int4.safetensors
#    - MiniMax-H3-Image 6-step PDD native 16 MP stills (11.79 GB): dit/minimax-h3-image-int4.safetensors
huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
  dit/minimax-h3-ref2va-int4.safetensors \
  dit/minimax-h3-fl2va-int4.safetensors \
  dit/minimax-h3-image-int4.safetensors \
  --local-dir /tmp/h3-dl
mv /tmp/h3-dl/dit/minimax-h3-*.safetensors "$TELA_MODELS/diffusion_models/"

# 2b. Optional 21 GB FL2VA INT8 oracle & LightX2V 8-step LoRA (also used as base for decoder-free pi-H3)
huggingface-cli download Comfy-Org/MiniMax-H3 \
  diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  loras/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors \
  --local-dir "$TELA_MODELS"

# 3. 2D Image VAE (1.11 GB — required for MiniMax-H3-Image & recommended for all stills; Ostris is auto-preferred for 0-grid skin)
huggingface-cli download ostris/ostris_h3_image_vae \
  ostris_h3_image_vae_fp16.safetensors \
  --local-dir "$TELA_MODELS/vae"
# Optional official MiniMax 2D Image VAE (automatic fallback):
huggingface-cli download Comfy-Org/MiniMax-H3-Image \
  vae/minimax_h3_image_vae_fp16.safetensors \
  --local-dir "$TELA_MODELS"

# 4. Optional decoder-free Stanford pi-H3 DWD adapters (uses FL2VA INT8 from step 2b)
huggingface-cli download Lakonik/pi-H3 \
  pi_h3_4step_dwd_adapter_int8_convrot.safetensors \
  pi_h3_2step_dwd_adapter_int8_convrot.safetensors \
  --local-dir "$TELA_MODELS/loras"

# 5. Verify GPU, sm_arch, 6-24 GB residency plan, models, cache, and ffmpeg
tela doctor
```

---

## How to use it

### CLI

One copy-paste command per task. Omit `-o` to auto-save timestamped files into `$TELA_OUTPUT_DIR` (`~/tela-output/`); pass `--seed -1` for a random seed; add `--preview on` for the live HUD + sharp Kitty Graphics final photo.

```bash
# 1. Ref2VA Character Swap (W4A8 HQ · 11.9 GB DiT · forced guide audio)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --seed 1489 \
  --prompt "Replace the person in <Video 1> with the woman from <Picture 1>, matching exact camera motion, lighting, and lip-sync." \
  -o swap.mp4

# 2. Multi-Ref Compositional Video (<Picture 1> character + <Picture 2> prop + generated stereo audio)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref character.png:0.92mp --ref prop.png:512x512 --size 736x1024 --frames 73 --audio generate \
  --prompt "The woman from <Picture 1> wears the sunglasses and lifts the espresso cup from <Picture 2> at a sunlit Milanese cafe." \
  -o multiref.mp4

# 3. Image-to-Video (I2V + BigVGAN stereo audio · 14.5–15.7 s warm in W4A4 on RTX 4090)
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=int4 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref start_frame.png:736x1024 --size 736x1024 --frames 73 --audio generate \
  --prompt "Animate <Picture 1>: gentle breeze moves her hair as she takes a slow sip of espresso, soft street chatter and porcelain clink." \
  -o i2v.mp4

# 4. Text-to-Video + BigVGAN Stereo Audio (FL2VA + LightX2V 8-step · clean cinema texture)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --quant vae-dec=int8 \
  --lora none --lora minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors:1.0 \
  --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0 \
  --size 1280x704 --frames 73 --audio generate \
  --prompt @t2v_prompt.txt -o t2v.mp4

# 4b. Fast 25-Step Base FL2VA T2V + Synchronized Speech (11.78 GB Audio+Video balanced, 50/50 resident at 15-25 s!)
#     1.62× with --quant dit=w4a8 (HQ) or 1.96× with --quant dit=int4 (W4A4 fast) on minimax-h3-fl2va-int4.safetensors;
#     also works on minimax_h3_fl2va_pruned_int8_convrot.safetensors with --quant dit=int8.
tela render \
  --checkpoint minimax-h3-fl2va-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 \
  --lora none --sampler euler --cfg 1.0 --shift 6/3 \
  --knots 1.0,0.986,0.972,0.957,0.940,0.923,0.905,0.885,0.864,0.842,0.818,0.792,0.765,0.735,0.702,0.667,0.628,0.585,0.538,0.486,0.429,0.364,0.290,0.207,0.111,0.0 \
  --size 736x1312 --frames 362 --audio generate --seed 2026 \
  --prompt @speech_15s_prompt.txt -o t2v_15s_fast.mp4

# 5. Zero-Shot Ref-to-Image at Native 4 MP, 8.09 MP, or 16.15 MP (zero LoRA · 25 steps · --image-vae auto)
#    29.6 s warm at 8.09 MP (0.38 s decode) / 54.8 s at 16.15 MP (0.73 s decode) on RTX 4090
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --image-vae auto --lora none --sampler euler --cfg 1.0 \
  --knots 1.0,0.986,0.972,0.957,0.940,0.923,0.905,0.885,0.864,0.842,0.818,0.792,0.765,0.735,0.702,0.667,0.628,0.585,0.538,0.486,0.429,0.364,0.290,0.207,0.111,0.0 \
  --ref face.png:640x768 --size 2432x3328 --frames 1 --seed -1 \
  --prompt "Candid 35mm direct-flash portrait of the woman from <Picture 1> in Milan." \
  -o portrait_8mp.png

# 6. Fast Text-to-Image (auto --frames 1 on .png/.jpg/.webp · 4.6 s at 2 MP / 7.1 s at 4 MP)
tela render \
  --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --quant dit=int8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --size 1216x1664 --seed -1 --prompt "Candid sunlit Milanese sidewalk cafe portrait, 24mm f/1.8" -o cafe.png

# 7. Stanford pi-H3 Decoding Without a Decoder (2 / 4 / 8 steps + 32 kHz Stereo Audio · 0 Video VAE!)
#    --dwd-adapter loads all 544 tensors automatically (97 DiT overrides + 276 LoRAs + 171 SolH3DWDHead)
#    Use --steps 4 (or --steps 8 for sharpest detail) with the 4-step adapter, or --steps 2 with the 2-step adapter.
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --quant dit=int8 --sampler piflow --steps 4 --shift 12/3 --spark on --lora none \
  --dwd-adapter pi_h3_4step_dwd_adapter_int8_convrot.safetensors \
  --width 1280 --height 736 --frames 73 --cfg 1.0 --audio generate --seed 3003 \
  --prompt "Golden-hour Amalfi Coast villas above turquoise Mediterranean swells, ocean surf audio" -o amalfi_dwd_4step.mp4

# 8. 6 GB GPU Zero-OOM Streaming (5.5 GiB net peak VRAM · +0.0% DiT overhead vs resident W4A8)
tela render --vram-budget 6gb \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --audio forced --prompt @prompt.txt -o swap_6gb.mp4

# 9. 15 s–60 s+ Long Video (Single-Pass by Default; MultiDiffusion Context Windows on Overflow or Explicit --window-frames)
tela render --window-frames 141 --window-overlap 39 --window-blend auto --window-rope local \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide_10s.mp4 --audio forced --prompt @prompt.txt -o long_10s.mp4
```

### Long Videos & Context Windows (`--window-frames`, `--window-blend`)

- **Single-pass by default (no arbitrary duration cap):** `tela` fits the full clip in one pass whenever the attention + DiT arena fits inside your VRAM budget (for example, 15.1 s / 362 frames at `736×1312` runs single-pass automatically on a 24 GB GPU with zero seam boundaries). Auto-windowing activates only when single-pass would exceed VRAM, logging the reason to `stderr` (and suggesting `--quant dit=w4a8` if you are not already on INT4/W4A8). Pass `--window-frames N` explicitly to force constant-VRAM context windows at any length.
- **Overlap blend mode (`--window-blend auto|average|pin`):**
  - `auto` *(default)*: picks **`pin`** for unguided T2V / I2V (zero speech/mouth mashing or ghosting across seams) and **`average`** for `--ref <guide.mp4>` V2V swaps (where the guide video already locks timing across windows).
  - `pin`: runs windows sequentially; Window `k` freezes (`mask = 0`) the overlap frames already generated by Window `k-1` as clean history and denoises only the new frames, with a 75 ms linear audio seam crossfade.
  - `average`: runs MultiDiffusion pyramid-weighted averaging across overlapping windows (best for guided V2V swaps).
- **Per-window prompt splitting** *(prevents later windows from repeating early dialogue or actions)*:
  - Separate per-window prompts explicitly with **` || `** (works on any prompt, including multi-line prompts) or **` | `** (single-paragraph prompts). Extra windows repeat the last segment; prompts without a delimiter reuse the same prompt across windows without rewriting it.

```bash
# Example A: Explicit per-window beats using " || " (talking head / multi-beat T2V, pinned seams)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --lora none \
  --sampler euler --cfg 1.0 --shift 6/3 --size 576x1024 --frames 141 --audio generate \
  --window-frames 90 --window-overlap 22 --window-blend pin \
  --prompt "Handheld iPhone selfie in a sunlit room, woman speaking warmly: <d>[English] Today we finally closed our first deal.</d> || Handheld iPhone selfie in the same sunlit room, woman smiling excitedly: <d>[English] Two thousand dollars a month, all from cold outreach.</d>" \
  -o talking_2win.mp4

# Example B: Multi-window script file (@script_15s.txt with " || " delimiters) over 15 s (362 f)
tela render \
  --checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors --quant dit=int8 --lora none \
  --sampler euler --cfg 1.0 --shift 6/3 --size 736x1312 --frames 362 --audio generate \
  --window-frames 141 --window-overlap 39 --window-blend auto \
  --prompt @script_15s.txt -o timed_15s.mp4
```

### Swapping Weights, Precision & LoRAs

| Goal | Exact Flags | Notes |
|---|---|---|
| **Fastest Ref2VA (`W4A4`)** | `--checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=int4` | 11.77 GB · 1.02 s load · 0 s calib |
| **HQ Ref2VA / Low Flicker (`W4A8`)** | `--checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-dec=int8` | Same 11.77 GB file · −31.6% flicker |
| **FL2VA Base T2V / Speech (`W4A8` / `W4A4`)** | `--checkpoint minimax-h3-fl2va-int4.safetensors --quant dit=w4a8` (or `dit=int4`) | 11.78 GB Audio+Video balanced · 50/50 resident 15–25 s |
| **Full INT8 Oracle** | `--checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors --quant dit=int8 --quant vae-dec=int8` | 21.0 GB DiT · best for 25-step 4–8 MP stills (or `minimax_h3_fl2va_pruned_int8_convrot.safetensors` for FL2VA/pi-H3) |
| **LoRA on INT4 (`:branch`)** | `--lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch` | Runtime BF16 branch — no re-quantization |
| **LoRA on INT8 (`:fold`)** | `--lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0` | 0 ms runtime cost (`--lora none` clears preset) |
| **Ref-Only CodecOPSD LoRA** | `--lora codecopsd_minimax_h3_ref2va.safetensors:1.0:ref --ref-tokens codec` | Prunes reference tokens (18.9 s DiT on 4090) |
| **Bake Custom Folded INT4** | `tela quantize --in base_int8.safetensors --lora pika.safetensors:1.0 -o my_int4.safetensors` | ~22 s on 4090 → 0 ms LoRA cost + 1.02 s load |

### Server (`tela serve`)

Keep DiT weights, codecs, and the Qwen3-VL `<Picture 1..N>` KV prefix cache warm across requests (**0 MiB VRAM drift** over 10 renders; `POST /free` reclaims **12.69 GiB** on demand and restores in 473 ms). Requests execute serially on the bound GPU and return synchronous JSON.

```bash
tela serve \
  --checkpoint minimax-h3-ref2va-int4.safetensors \
  --quant dit=w4a8 --quant vae-dec=int8 \
  --lora none --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --listen 127.0.0.1:8765

curl -s http://127.0.0.1:8765/health
# -> {"ok":true,"ready":true,"abi_version":2,"gpu":"NVIDIA GeForce RTX 4090","vram_free_mb":12379,"vram_total_mb":24564,"preload_codecs":true,"renders":0}

curl -s -X POST http://127.0.0.1:8765/render -H "Content-Type: application/json" -d '{
  "refs": ["/abs/sheet.png:0.92mp", "/abs/guide.mp4"],
  "prompt": "Replace the person in <Video 1> with the woman from <Picture 1>, preserving motion and lighting.", "size": "0.92mp", "seed": -1, "audio": "forced", "out": "/abs/out.mp4"
}'
# -> {"ok":true,"out":"/abs/out.mp4","wall_ms":38940.0,"dit_ms":33560.0,"encode_ms":1820.0,"pack_ms":12.4,"restore_ms":0.0,"sample_ms":33560.0,"decode_ms":2730.0,"io_ms":818.0,"cache_hit":false,"frames":73,"width":736,"height":1312,"audio_samples":144000,"audio_rate":48000}

curl -s -X POST http://127.0.0.1:8765/free
# -> {"ok":true,"vram_free_mb":24100,"vram_total_mb":24564}
```

---

## Quantitative Benchmarks & Systems Plates

The hero plots at the top of this README report conservative **Dense (`--spark off`)** `v0.3.0` apples-to-apples comparisons against ComfyUI 0.45 across all four modalities (`n=5` warm runs ± `1σ`, zero estimates). The systems plates below show **Spark-ON (`2d/20%`) Ref2VA throughput** across RTX 4090 (`sm_89`, 400 W) and RTX 3090 (`sm_86`, 300 W), **6–24 GB VRAM budget streaming**, and **custom zero-spill CUDA Tensor Core GEMM throughput** — all real wall-clock measurements with zero step-cache cheat.

<p align="center">
  <img src="docs/assets/fig1_pareto_ref2va.png" alt="Figure 1: Ref2VA Speed-VRAM Pareto Frontier (Spark 2d/20%) and Single-File Precision Retention" width="100%">
</p>

| Mode (`--quant` · Spark `2d/20%` · RTX 4090) | DiT VRAM | `crush-092mp` DiT (3 s · 0.92 MP) | Free-Run `rel_l2` ↓ | `swap_00270` DiT (8.71 s · 209 f) | Wall Flicker ↓ | Cold Load (4090 / 3090) |
|---|---:|---:|---:|---:|---:|---:|
| **ComfyUI 0.45 Baseline (INT8 Dense)** | 21.0 GB (23.3 GiB peak) | 34.6 s (48.5 s E2E) | — | 248.6 s *(10 s dense)* | — | 4.41 s *(aimdo)* |
| **`tela` `dit=int4` (W4A4 Fast)** | **11.9 GB (−43.9%)** | **23.92 s** (26.67 s E2E, **1.81×**) | 0.2855 | **107.0 s** | 0.687 | **1.02 s** / **1.24 s** |
| **★ `tela` `dit=w4a8` (W4A8 HQ)** | **11.9 GB (−43.9%)** | 33.43 s *(folded)* / 39.97 s *(`:branch`)* | **0.2772** | 132.5 s | **0.470 (−31.6%)** | **1.13 s** / **1.24 s** |
| **`tela` `dit=int8` (INT8 Oracle)** | 21.0 GB | 27.89 s (34.60 s E2E, 1.40×) | 0.1795 | 116.6 s | 0.599 | **1.81 s** *(fresh load)* |

#### `v0.3.1` (Round 16) Zero-Contention RTX 4090 Measurements (`INT8` & `W4A8` · `736×1312` `0.92 MP` · 6-step Pika LoRA + Stereo Audio)

Measured apples-to-apples on an idle RTX 4090 (24 GB) comparing `v0.3.0` vs `v0.3.1` (`Round 16` — unified 3-stage `W4A8` GEMM, zero-copy `mmap` text weights, preserved DiT fusions under `:branch` LoRA, cached cuBLASLt plans):

| Workload (`736×1312` · 6-step + Audio) | Precision / Mode | `v0.3.0` DiT | `v0.3.1` DiT | `v0.3.0` Encode | `v0.3.1` Encode | Peak VRAM (`v0.3.0` → `v0.3.1`) | End-to-End Wall (`v0.3.0` → `v0.3.1`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **3 s (`73 f`) T2V + Audio** | `INT8` Dense (`:fold`) | 19.5 s | **19.2 s** | 62.2 s | **3.5 s** *(17.8×)* | 21.87 → 23.11 GiB | 104.8 s → **94.9 s** *(bit-exact `PSNR = ∞`)* |
| **3 s (`73 f`) T2V + Audio** | `INT8` Spark (`:fold`) | — | **15.1 s** | — | **6.2 s** | 23.12 GiB | **51.2 s** |
| **3 s (`73 f`) T2V + Audio** | `W4A8` Dense (`:branch`) | — | **24.3 s** | — | **3.6 s** | **17.12 GiB** | **39.3 s** |
| **3 s (`73 f`) T2V + Audio** | `W4A8` Spark (`:branch`) | — | **20.3 s** | — | **2.8 s** | **17.13 GiB** | **31.2 s** |
| **5 s (`124 f`) T2V + Audio** | `INT8` Spark (`:fold`) | — | **30.6 s** | — | **2.8 s** | 23.12 GiB | 104.4 s |
| **5 s (`124 f`) T2V + Audio** | `W4A8` Spark (`:branch`) | 44.0 s | **39.1 s (−11.1%)** | 23.4 s | **7.9 s** *(3.0×)* | **17.13 GiB** *(unchanged)* | 80.9 s → **59.8 s (−26.1%)** |
| **10 s (`243 f`) T2V + Audio** | `INT8` Spark (`:fold`) | — | **81.8 s** | — | **3.4 s** | 22.80 GiB *(5/50 streamed)* | 151.6 s |
| **10 s (`243 f`) T2V + Audio** | `W4A8` Spark (`:branch`) | 108.8 s | **98.8 s (−9.2%)** | 16.2 s | **4.0 s** *(4.0×)* | 19.76 → **17.24 GiB (−2.52 GiB)** | 139.7 s → **123.0 s (−12.0%)** |

> *Notes: `DiT` is denoising compute time; `Encode` is Qwen3-VL 32B prompt encoding time; `End-to-End Wall` includes cold CLI launch, weight load, prompt encode, denoising, Video+Audio VAE decode, and MP4 muxing. On `10 s` `W4A8` with `:branch` LoRA, keeping `qkv_chunk`, `attn_gate`, and `mlp_gate` fused cuts peak VRAM by **2.52 GiB** (`0/50` streamed blocks, `0` heap parks).*

<p align="center">
  <img src="docs/assets/fig_v031_speedup.png" alt="tela v0.3.0 vs v0.3.1 End-to-End Wall Time and Qwen3-VL Prompt Encode Speedup on RTX 4090" width="100%">
</p>

<p align="center">
  <img src="docs/assets/fig_vae_4090_vs_5090.png" alt="MiniMax-H3 Video VAE 1344x768 129-frame Encode and Decode: tela on RTX 4090 vs ComfyUI on RTX 5090" width="100%">
</p>

<p align="center">
  <img src="docs/assets/fig2_memory_streaming.png" alt="Figure 2: Zero-OOM VRAM Budget Streaming (6-24 GB), 10-Render 0 MiB Soak, and Cold-Load Breakdown" width="100%">
</p>

<p align="center">
  <img src="docs/assets/fig3_kernels_architecture.png" alt="Figure 3: Custom W4A4/W4A8 CUDA Tensor Core GEMM Throughput and End-to-End Stage Breakdown" width="100%">
</p>

<details>
<summary><strong>Historical Reference: <code>Ref2VA --frames 1</code> 2 MP &amp; 4 MP Video-VAE Still Benchmark vs Krea 2 Turbo</strong> <em>(superseded for general stills by native 16.82 MP <code>MiniMax-H3-Image</code> + Ostris 2D VAE in Chapter 3)</em></summary>

<p align="center">
  <img src="docs/assets/fig4_still_4mp_benchmark.png" alt="Historical Figure 4: Native 2 MP and 4 MP Ref2VA Video-VAE Still-Image Latency, Detail Sharpness, and 8px ViT3D VAE Grid 2D FFT Analysis" width="100%">
</p>

</details>

---

## ComfyUI Drop-In Node (`ComfyUI-Tela` · coming soon)

Want **11.77 GB** MiniMax-H3 `W4A4` & `W4A8` inside ComfyUI with **zero `nvcc` and zero `libtorch`**? `ComfyUI-Tela` (coming soon) — ships prebuilt pure-CUDA `libtela_w4a4.so` / `tela_w4a4.dll` (8 C ABI symbols, 0 register spills across 161 kernels) with a drop-in **`Load MiniMax-H3 INT4 (Tela)`** node and full native `LoraLoader` / `rgthree` support (208/208 LoRA keys bit-exact).

| ComfyUI Loader (RTX 4090 · 3 s 73 f 0.50 MP + Pika LoRA) | Model VRAM | Peak VRAM | PSNR vs INT8 | Unload Leak |
|---|---:|---:|---:|---:|
| ComfyUI `UNETLoader` INT8 (`Singularity v1.3`) | 20.97 GB | 23.76 GB | baseline | — |
| **`ComfyUI-Tela` `W4A4 (Fast)`** | **11.77 GB (−43.9%)** | **17.49 GB (−6.27 GB)** | **26.80 dB** | **0 B** |
| **★ `ComfyUI-Tela` `W4A8 (High Quality)`** | **11.77 GB (−43.9%)** | **17.48 GB (−6.29 GB)** | **28.55 dB** | **0 B** |

---

## What's Under the Hood — Engineering Tricks

Everything engineered from scratch in bare-metal C++20/CUDA inside `tela`.  
👉 **[Read the full code-verified catalog of all 88 engineering tricks (`docs/tricks.md`)](docs/tricks.md)** — every single kernel, memory/PCIe, quantization, attention, caching, VAE, text-encoder, and HUD technique linked directly to exact `file:line` in the codebase.

### 1. Memory, PCIe, VMM & Zero-OOM Streaming
- **2 MiB Hugepage-Aligned Pinned RAM + Async Double-Buffered `Ring` Streaming:** Over-maps and trims anonymous memory to 2 MiB boundaries with `MADV_HUGEPAGE` (Linux) / 2 MiB `VirtualAlloc` (Windows) + `cudaHostRegisterPortable` to eliminate 4 KiB IOTLB thrashing; streams DiT blocks (`0/50` to `50/50` resident), Qwen3-VL, Video VAE, and `:ref` LoRAs over a dedicated `cudaStreamNonBlocking` copy stream (`26.9 GB/s` 4090 / `24.0 GB/s` 3090) using pointer-rebasing (`rebase_block`) and direct-to-host unmapped tail loading — fitting the full ~54B stack inside **6 GB VRAM** (`5.44–5.56 GiB` net peak, `+0.0–0.6%` DiT overhead, `R=0/50` floor at `3.61 GiB`).
- **CUDA Driver VMM Virtual-Address Heap (`cuMemAddressReserve`) & Instant `POST /free`:** Maps/unmaps physical VRAM pages at fixed virtual addresses so zero pointers ever rebuild on `park()`/`restore()`, snapshots read-only weights to pinned RAM only once (`host_valid_`), auto-parks DiT heaps during heavy encode/decode/DWD, and reclaims **12.69 GiB** on demand (`POST /free`) with 473 ms restore and **0 MiB drift** over 10 renders.
- **Lifetime-Aware Interval-Coloring VRAM Arena & Disjoint-Tail Buffer Aliasing:** Packs all 7 DiT phases into one `cudaMalloc` via greedy interval coloring (`place`), aliases `b.h1` / `b.codes_qkv` / reblock / Spark scratch in `attn_workspace`'s prefix while keeping `b.qkv` disjoint in the tail, shrinks `b.y` & `b.h2` to text-only width on fused paths, reuses the idle `stream_ring` for offloaded BF16 `token_refiner` (0 MiB extra VRAM), and uses dual-mode `Bump::measure()`/`over()` so sizing and runtime layout can never diverge.
- **Cold-Load & OS Hygiene:** 4-thread double-buffered `2×64 MiB` `PinnedUploader` (~1.02 s cold load for 11.77 GB), zero-copy `mmap` safetensors with `MADV_SEQUENTIAL`/`MADV_DONTNEED`, `posix_spawnp` (avoiding `fork()` COW stalls over pinned CUDA pages), and hardware-fact-driven GPU dispatch (`cc`, `sms`, `l2`, `has_fp8` — never GPU names).

### 2. Quantization, Calibration & Tri-Mode LoRA
- **Full-Hessian Coupled HSVDQuant + Hadamard-Domain GPTQ + Group-ActOrder (`tools/calibrate_full_hessian.py`):** 200 empirical `[K, K]` Hessians `H = E[XᵀX]` across 18 multi-domain clips × 6 timesteps (295.3M token evaluations), coupled alternating deflation (`g=256, r=32, T=3`) with Group-ActOrder — cuts Hessian error by **−56.69%**, free-run `rel_l2` by **−29.6%**, and boosts held-out OOD PSNR by **+3.13 dB** (+0.096 SSIM).
- **Per-Modality Audio+Video Balanced Calibration (`native/assets/h3-act-scales.safetensors`):** Balances trace-normalized video + pure-audio Hessians (`lam = 0.15`) and ratio-capped `av15_c4` activation scales to eliminate 25×–52× audio SwiGLU blind spots in `blocks.41..49` — cuts `FL2VA` audio Hessian error by **−68.7% (3.19×)** and keeps 11.78 GB `FL2VA` **50/50 resident** up to 25 s single-pass on 24 GB GPUs.
- **Single Self-Contained `11.77–11.78 GB` Format & Zero-Python On-GPU Calibrator (`tela quantize`):** Drives **both** `W4A4` and `W4A8` with zero conversion (1.02 s load), pre-folds `1/smooth_scale` into `lora_down`, embeds a standalone FP64 Cyclic Jacobi SVD (zero `cuSOLVER`/Python) + FIPS 180-4 SHA-256 disk cache + `<200 MB` RAM atomic streaming writer.
- **Tri-Mode LoRA Engine (`:fold`, `:branch`, `:ref`):** Zero-scratch tiled BF16-exact `:fold` with deterministic CRC-32 stochastic rounding, runtime `:branch` with a dedicated rank-1 slider fast-path & strip-mined 2048-row SwiGLU (`56 MiB` cap), and 0-VRAM-persistent 2-slot hugepage-streamed `:ref` with slice-only RMSNorm.

### 3. Custom Zero-Spill CUDA Kernels (0 Spills across 161 Kernels on `sm_86` & `sm_89`)
- **1,004-TOPS Hand-Tuned PTX `W4A4` GEMM (`mma.m16n8k64.s32.s4.s4`):** `BM=256, BN=128, BK=256` inside aliased `99.8 KB` SMEM, **`1/64`-scaled `__half2` accumulators** (halving register pressure to cache full `fa`/`fb` with 0 spills), zero-instruction `ptxas` barrier preventing register hoisting, and fused rank-32 BF16 SVD residual + DualSwiGLU + bias + gated residual add (`multiply_gate`).
- **Native PTX `W4A8` GEMM (`mma.m16n8k32.s32.s8.s8`):** 9-instruction SWAR signed `s4→s8` unpack hidden between `ks=0`/`ks=1` MMA bursts in a 4-stage A / 2-stage unpacked B SMEM ring (408–424 TOPS on 4090, 146–158 TOPS on 3090).
- **Mega-Fused Quantization, SwiGLU & L2-Adaptive Swizzling:** Single-launch `AdaLN + Residual + Smooth + H_256 + Quant + r=32 lora_down` (split-K HMMA, 4 CTAs/SM), CVT-free IEEE-754 `+1.5 × 2²³` rounding, zero-HBM-roundtrip fused `FC1 → DualSwiGLU → FC2 INT4 Quant`, custom INT8 CUTLASS EVT `VisitorGateGather`, persistent resident-block AdaLN/RMSNorm, and L2-adaptive CTA swizzling (`sm_86` N-serpentine vs `sm_89` M-grouped).
- **Custom 3D Conv & BF16 FlashAttention-2:** Full-rate FP16-acc 3D implicit-GEMM conv fusing online GroupNorm moment emission (`EmitMoments`), Welford+Chan two-stage GroupNorm + 4× strided peak scan, and custom BF16 FlashAttention-2 (`D=64, 72, 128`) with 176 B bank-free ViT stride and reverse causal tile scheduling.

### 4. Attention, Token Pruning & Step/Encode Caching
- **SageAttention FP8 (`sm_89`) & Tile-Median INT8 (`sm_86`):** Signed `H_128` Q/K rotation (4× lower worst-head error), softmax-shift-invariant 31-tile K-centering, single-pass K+V quantize + bank-free `V^T`, reverse KV traversal settling softmax `m` on tile 0, SpargeAttn Stage-2 PV-Skip, CVT-free `0x4B400000` `int32→float`, `__dp4a` softmax sums, and 12-warp fused QK+EX2+pack CTAs.
- **Spark-H3 Block-Sparse Attention (`2d/20%`) & `ReblockCache`:** Fused `quantize_qkv_fast` + `quantize_summarize_kv` (`fuse_pool`, SMEM `e_row`), zero-alloc score→index aliasing + 2-pass parallel radix top-k + unrouted bitmap, split sparse/dense-sink exact kernels with direct engine-order scatter, native GPU Landmark-Tree Reblock (`18.4 KB` packed Cholesky + warp-shuffle bitonic sort), async cross-step `ReblockCache` (halving reblock calls `4×→2×`), and `min_rows = 12,288` auto-dense gate keeping `1.5–8.09 MP` stills lossless dense.
- **Contiguous-Tail Layout, Reference Pruning & Caching:** Stable `layout::regroup` making skipped ref rows a zero-gather `M = active_rows` slice; single-slot `176 MiB` `ReuseCache` + warp-ballot query compaction; native C++ H.264 **CodecOPSD** (`--ref-tokens codec`) & training-free 3-tier **PCRG** with 8-neighbor foreground closing (`--ref-tokens pcrg`); audio-safe multi-step **TeaCache** (split video+audio `rel_l1`, warmup/cooldown) & MMSE-damped **TaylorSeer** (`α = −0.15`); zero-copy shared-key encode disk cache + subsample-before-resize (`24→2 fps`) + concurrent high-priority Qwen3-VL / main-stream VAE GPU overlap.

### 5. Video VAE, 2D Image VAE, `pi-H3` DWD, Audio VAE & Qwen3-VL
- **TileShare (`k=6`) ViT3D Video VAE Decoder & Outlier-Aware Encoder:** Deduplicates overlapping spatial tokens in layers 6–35 (~38.5% fewer linear tokens) with Voronoi-Q compaction and zero-extra-VRAM tail-aliased FP32 blending (bit-exact 1 GiB vs 24 GB), ~25 ms load-time ConvRot→W4A4 converter (6-ratio register MSE clip search), fused W4A4 `DualSwiGLU+H_128+Quant` & attention `H_64+Quant` with direct FP16 PV, and L2-adaptive 4-tile micro-batching; encoder keeps outlier layer `down0.block0.conv1` in FP16 while running remaining 3×3×3 convs in ConvRot INT8 with chained GroupNorm moments.
- **Native 2D `MiniMaxH3ImageVAE` (`--image-vae auto`, Stills Only):** 24L × 1024d FP16 decoder (`1.11 GB`, **60.05–61.74 dB** vs PyTorch FP16; `386 MiB` Ring mode), 0 persistent VRAM, in-place `f16↔bf16` FlashAttention bridge — **8.2–8.7× faster** than 3D Video VAE (`0.38 s` at 8.09 MP, **`0.80 s` at 16.82 MP** on RTX 4090), auto-preferring `ostris_h3_image_vae_fp16` (**`−85%` to `−100%`** `16 px` ViT seam excess at `0.00 s` extra decode) with automatic fallback to official `minimax_h3_image_vae_fp16`.
- **Decoder-Free Stanford `pi-H3` + `SolH3DWDHead` (`--dwd-adapter`):** Applies all 544 adapter tensors (97 full-rank DiT overrides + 276 rank-64 LoRAs + 171 `SolH3DWDHead` weights, **51.72 dB PSNR**) and decodes straight to pixels via a 2-slot temporal ring (`k_ring=2`) + unified 4-warp indexed FlashAttention-2 kernel, bypassing the 2.4B Video VAE completely (**1.73× faster** than PyTorch `ComfyUI-piFlow`).
- **Exact-RF Halo-Chunked Audio VAE & Streamed 50-Layer Qwen3-VL 32B:** Exact-receptive-field halo chunking keeps BigVGAN decode `≤ 421 MiB` and DAC encode `≤ 550 MiB` at 60 s with 0 persistent VRAM and `[taps, out, in]` GEMM repacking; Qwen3-VL truncates at layer 50, gathers embeds directly from host `mmap`, skips vision on T2I/T2V, splits W4 vision into 5 balanced pieces (`≤ 241 MiB`), packs `w4g32` with per-32 MiB `MADV_DONTNEED` caching, guards host pinning at 60% RAM with a 2-slot pinned bounce fallback, aliases 3-phase `lm_work`, offloads `ds1`/`ds2` on 20–60 s clips, caches `<Picture 1..N>` KV prefixes, and runs a zero-dependency C++ SAX+NFC+FSM Qwen2 tokenizer.

### 6. Long Video, CLI UX, Warm Daemon & Verification
- **O(1)-VRAM Temporal Context Windowing (`pin` & MultiDiffusion `average`):** Analytically estimates VRAM (running single-pass whenever it fits — up to 25 s resident on 24 GB in INT4/W4A8), enforces MiniMax-H3's `5k+2` latent grid & exact `85/170` audio tick strides, shares leading `<Picture 1..N>` uploads across windows (`shared_prefix_len`), isolates per-window `ReblockCache`s, and splits explicit `||` / `|` per-window prompts; paired with OpenCV-exact 24 fps frame clock, concurrent audio/video `ffmpeg` decode, and Pillow-exact 22-bit fixed-point Lanczos.
- **Zero-Overhead `cudaLaunchHostFunc` Live HUD, Looping Mini-GIF & Kitty Graphics Sharp Preview:** Copies up to 8 keyframe latents via double-buffered pinned `cudaMemcpy2DAsync` to animate a 4.5 fps 24-bit TrueColor half-block mini-GIF during video denoising, then downsamples in linear light and overlays a crisp inline **Kitty Graphics (`a=T,f=24`)** photo (`<3 ms`, 0 disk reads) via a dup'd unbuffered TTY fd with signal-safe cursor restore; plus 3-stage async batch media pipelining, raw-socket POSIX+Winsock2 `tela serve`, 1-second `tela doctor [--json]`, 14-symbol `libh3` + 8-symbol `libtela_w4a4` C ABIs, and ASan+UBSan+LSan / `compute-sanitizer` verification gates.

→ **Browse all 88 tricks with exact `file:line` source links in [`docs/tricks.md`](docs/tricks.md).**

---

## CLI & HTTP Quick Reference

<details>
<summary><strong>Full CLI Subcommands, Flags, Defaults &amp; Environment Variables</strong></summary>

### Subcommands
- `tela render [flags]` — Run a single image or video render.
- `tela serve [--listen host:port] [flags]` — Persistent HTTP/JSON server keeping weights & Qwen KV prefix cache warm.
- `tela doctor [--json]` — Inspect GPU, `sm_arch`, 6–24 GB residency plan, model paths, W4A4 cache, and `ffmpeg`.
- `tela quantize --in <int8.safetensors> [--lora <spec>] -o <int4.safetensors>` — Bake a custom folded 11.77 GB INT4 checkpoint.

### Core Flags (One Per Row)

| Flag | Default | Values / Purpose |
|---|---|---|
| `--models <dir>` | `$TELA_MODELS` → `$H3_MODELS` → `~/.tela/models` → `~/ComfyUI/models` | Model root (`diffusion_models/`, `text_encoders/`, `vae/`, `loras/`) |
| `--checkpoint <file>` | preset default | DiT `.safetensors` checkpoint (INT4 or INT8) |
| `--ref <path[:size]>` | none (repeatable) | Reference image `<Picture 1..N>` (`:WxH` or `:Xmp`), guide `<Video 1>`, or audio |
| `--prompt <text\|@file>` | required | Positive prompt string or `@path/to/prompt.txt` |
| `--prompt-neg <text\|@file>` | empty | Negative prompt (used when `--cfg > 1.0`) |
| `-o <path>` | auto in `$TELA_OUTPUT_DIR` | Output `.mp4`, `.png`, `.jpg`, `.webp`, or directory |
| `--size <WxH\|Xmp>` | `0.92mp` (`16mp` for `MiniMax-H3-Image`) | Output resolution (e.g. `1280x704`, `1728x2368`, `2432x3328`, `0.92mp`, `16mp`) |
| `--width <px>`, `--height <px>` | from `--size` | Explicit output width / height in pixels (multiples of 32; alternative to `--size WxH`) |
| `--frames <N>` | auto (`1` for image ext, guide len for video) | Frame count (`1` for stills, `17k+5` e.g. `73`, `124`, `209`, `243` for video) |
| `--seed <N>` | `0` | Deterministic RNG seed (`-1` for cryptographic random seed) |
| `--sampler <name>` | `lcm` | `lcm`, `euler`, or `piflow` |
| `--steps <N>` | schedule len | Step count for `piflow` (e.g. `2`, `4`, or `8` — generates exact `piflow_sigmas`) |
| `--knots <csv>` | Pika 6-step ladder | Comma-separated sigma schedule ending in `0.0` |
| `--cfg <float>` | `1.0` | Classifier-free guidance scale (`1.0` for distilled H3; `>1.0` enables `--prompt-neg`) |
| `--shift <V/A>` | `12/3` | Dual-clock video/audio flow shift (`12/3` default & `pi-H3`; `6/3` for LightX2V 8-step FL2VA) |
| `--dwd-adapter <path>` | off | Full LakonLab `pi-H3` `.safetensors` (loads all 544 DiT + `SolH3DWDHead` tensors; bypasses 2.4B Video VAE) |
| `--image-vae <mode\|path>` | `auto` | 2D FP16 `MiniMaxH3ImageVAE` for `--frames 1` stills only (`auto` prefers `ostris_h3_image_vae_fp16` — eliminates the `16×16` ViT patch-boundary grid by −85% to −100% at 0 ms decode overhead — and falls back to official `minimax_h3_image_vae_fp16`; `off` forces 3D Video VAE; never used on video) |
| `--quant <part>=<type>` | `dit=int4, vae-dec=int4, vae-enc=int8, text=int8` | Repeatable: `dit=bf16\|int8\|int4\|w4a8`, `dense=f16\|fp8\|int8`, `sparse=fp8\|int8`, `vae-enc=int8\|fp16`, `vae-dec=int4\|int8`, `text=int8\|int4` |
| `--lora <spec>` | preset default | Repeatable: `file[:strength[:fold\|branch\|ref]]` (supports Diffusers `.lora_A/.lora_B` and Civitai Kohya `lora_unet_*.lora_down/.lora_up`); pass `--lora none` first to clear preset |
| `--audio <mode\|path>` | `forced` (if guide) / `generate` | `forced`, `generate`, `none`, or path to external audio file |
| `--spark <on\|off>` | `on` (`min_rows = 12288`) | Toggle Spark-H3 block-sparse attention (`--spark-topk 0.15`, `--spark-warmup 0.12`, `--spark-min-rows 0`) |
| `--ref-tokens <spec>` | `full` | `full`, `codec[:drop]`, or `pcrg[:drop[:sigma]]` reference-token pruning |
| `--ref-mask <path>` | off | Optional foreground keep-mask video/image for reference pruning |
| `--step-cache <mode>` | `off` | Opt-in step caching: `off`, `reuse`, `tea`, or `taylor` (`--step-cache-thresh 0.30` for 25-step Euler) |
| `--vram-budget <tier>` | `auto` | Hard VRAM cap: `auto`, `6gb`, `8gb`, `12gb`, `16gb` |
| `--qkv-chunk <mode>` | `auto` | Chunked QKV single-pass producer: `auto` (`4096` for long renders `> 32,768` tokens, `off` on short clips), `off` (full `[S, 12288]`), or explicit multiple of 64 (saves ~3.86 GiB peak VRAM and ~6.5 s DiT on 15.1 s renders) |
| `--window-frames <N>` | `0` (auto VRAM fit) | Temporal context window length (e.g. `141`; `0` runs single-pass whenever VRAM allows) |
| `--window-overlap <N>` | `0` (auto) | Context window overlap frames (e.g. `39`) |
| `--window-blend <mode>` | `auto` | Overlap blend mode: `auto` (`pin` for T2V/I2V, `average` for guided V2V), `pin`, or `average` |
| `--window-rope <mode>` | `local` | Window RoPE mode (`local` or `global`) |
| `--preview <mode>` | `auto` | Live CLI HUD: `auto` (TTY only), `on`, or `off` |
| `--device <idx>` | `0` | CUDA GPU index |

### Environment Variables

All `TELA_*` variables take precedence over their legacy `H3_*` aliases; explicit CLI flags always override environment variables.

#### Core Runtime & CLI
| Variable | Legacy Alias | Default | Description |
|---|---|---|---|
| `TELA_MODELS` | `H3_MODELS` | `~/.tela/models` (fallback `~/ComfyUI/models`) | Model root containing `diffusion_models/`, `text_encoders/`, `vae/`, `loras/`. Overridden by `--models`. |
| `TELA_CACHE` | `H3_CACHE` | `~/.cache/h3` (fallback `<tmp>/h3`) | Cache root for auto-calibrated W4A4 DiT (`w4a4/`) and packed W4A16 text encoder (`text-w4a16/`) weights. |
| `TELA_OUTPUT_DIR` | — | `~/tela-output` | Output folder used when `-o` is omitted on `tela render`. |
| `TELA_VRAM_BUDGET` | `H3_VRAM_BUDGET` | `auto` (`0`) | VRAM ceiling for DiT, text encoder, and VAEs (e.g. `6gb`, `8gb`, `12gb`, `16gb`, `7230mb`). Overridden by `--vram-budget`. |
| `TELA_PRELOAD_CODECS` | `H3_PRELOAD_CODECS` | `off` (`0`) | Set `1`/`true`/`on` to eagerly load and keep Qwen3-VL + VAEs resident in host RAM (when host RAM `> 40 GB` and VRAM budget `> 12 GB`). Overridden by `--preload-codecs`. |
| `TELA_ENCODE_OVERLAP` | `H3_ENCODE_OVERLAP` | `on` (auto) | Set `0`/`false`/`off` to disable concurrent Qwen3-VL + VAE encode overlap on >= 18 GB GPUs. |
| `TELA_PREVIEW_PROTO` | — | `auto` | Force terminal preview protocol: `auto`, `kitty` (Kitty Graphics Protocol), or `ansi` (TrueColor half-blocks). |
| `NO_COLOR` | — | unset | Any non-empty value disables ANSI color and Kitty Graphics (7-bit monochrome ASCII HUD fallback). |
| `TERM`, `TERM_PROGRAM`, `KITTY_WINDOW_ID`, `TMUX`, `STY` | — | OS terminal | Standard terminal capability probes used by `--preview auto` and Kitty Graphics detection. |
| `TMPDIR` | — | OS temp dir | Temp directory for transient CodecOPSD MP4 motion-vector extraction. |

#### Advanced Kernel, Calibration & Testing Overrides
| Variable | Legacy Alias | Default | Description |
|---|---|---|---|
| `TELA_TEXT_QUANT` | `H3_TEXT_QUANT` | `int8` | Default standalone Qwen3-VL precision (`int8`, `int4`/`w4`/`w4a16`); CLI uses `--quant text=...`. |
| `H3_TEXT_RING_SLOTS` | — | auto (`2` or `3`) | Force Qwen3-VL H2D weight-streaming ring slots (`2..3`; auto uses `2` for W4 or `<= 12 GB` VRAM, else `3`). |
| `H3_HOST_RAM_MB` | — | physical RAM | Override reported host RAM (in MiB) to test low-RAM streaming paths on larger machines. |
| `H3_HOST_PIN_LIMIT_MB` | — | 60% RAM (`>= 2 GB` free) | Override pinned host-memory ceiling (in MiB) for Qwen3-VL weights. |
| `H3_CODEC_FFMPEG` | — | `$H3_DATA/tools/ffmpeg-7.0.2` → `ffmpeg` | Explicit path to pinned FFmpeg 7.0.2 binary for reproducible CodecOPSD x264 motion vectors. |
| `H3_DATA` | — | unset | Optional auxiliary tools/fixtures root (`$H3_DATA/tools/ffmpeg-7.0.2` and test suites). |
| `H3_ATTN_PV_TAU` | — | `-11.0` (Spark/FP8/INT8) | Stage-2 online-softmax PV-skip `log2` threshold in dense & Spark attention kernels. |
| `H3_SPARK_FP8` | — | `1` (`sm_89+`), `0` (`sm_86`) | Force Spark attention MMA path (`1` = FP8, `0` = INT8). |
| `H3_SPARK_GROUP` | — | all heads | Head-group chunk size for Spark attention dispatch. |
| `H3_REBLOCK_GROUP` | — | all heads | Head-group chunk size for Spark spatial reblock tree. |
| `H3_HSVD_RANK`, `H3_HSVD_BOUNDARY_RANK`, `H3_HSVD_BOUNDARY_BLOCKS`, `H3_HSVD_GAMMA`, `H3_HSVD_ITERS`, `H3_HSVD_CLIP`, `H3_HSVD_GROUP` | — | `32`, `rank`, `4`, `0.0`, `0`, `0.90`, `256` | W4A4 SVDQuant / H-SVD calibration hyperparameters used by `tela quantize` and auto-calibration. |

</details>

---

## Sources

Every paper, algorithm, model, and open-source reference implemented or used in `tela`:

| Paper / Project | Reference | What `tela` Implements / Uses |
|---|---|---|
| **MiniMax-H3** | [MiniMaxAI / MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | 50-block 20B Ref2VA/FL2VA DiT, 2.4B ViT3D Video VAE, BigVGAN Audio VAE, `<Picture N>` / `<Video 1>` prompt spec |
| **HSVDQuant** | [`arXiv:2610.11315`](https://arxiv.org/abs/2610.11315) | Coupled Hadamard + low-rank SVD quantization (`g=256, r=32, T=3` alternating deflation) |
| **SVDQuant / Nunchaku** | [`arXiv:2411.05007`](https://arxiv.org/abs/2411.05007) | Rank-32 BF16 residual branch absorbing activation outliers alongside INT4 Tensor Core GEMMs |
| **GPTQ** | [`arXiv:2210.17323`](https://arxiv.org/abs/2210.17323) | Empirical Hessian `H = E[XᵀX]` Hadamard-domain block-wise error compensation with Group-ActOrder |
| **QuaRot & SpinQuant** | [`arXiv:2404.00456`](https://arxiv.org/abs/2404.00456) · [`arXiv:2405.16406`](https://arxiv.org/abs/2405.16406) | Online Walsh-Hadamard `H_256` & ConvRot channel rotations suppressing outliers before INT4/INT8 quantization |
| **SageAttention & SageAttention2** | [`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367) · [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958) | Full-rate FP8 `mma.m16n8k32.f16.e4m3` P·V on Ada (`sm_89`) and tile-median-centered INT8 P·V on Ampere (`sm_86`) |
| **FlashAttention-2** | [`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691) | `<48 KB` SMEM online-softmax tiled dense attention and Spark-H3 block-sparse Stage-2 PV-Skip |
| **TileShare** | [`arXiv:2610.32233`](https://arxiv.org/abs/2610.32233) | `k=6` spatial tile token sharing inside the resident ViT3D Video VAE Decoder (1.41× speedup, −334 MiB scratch) |
| **Decoding Without a Decoder (`pi-H3`)** | [`arXiv:2611.22287`](https://arxiv.org/abs/2611.22287) · [Lakonik/ComfyUI-piFlow](https://github.com/Lakonik/ComfyUI-piFlow) | Native C++/CUDA 8-block `SolH3DWDHead` (51.72 dB vs PyTorch) + `piflow` schedule bypassing the 2.4B Video VAE |
| **MultiDiffusion** | [`arXiv:2302.08113`](https://arxiv.org/abs/2302.08113) | Overlapping temporal context windows with pyramid blending for 10 s–60 s+ constant-VRAM video |
| **LCM & Rectified Flow / FlowMatch** | [`arXiv:2310.04378`](https://arxiv.org/abs/2310.04378) · [`arXiv:2209.03003`](https://arxiv.org/abs/2209.03003) | Distilled 6/8-step LCM sampler, 25-step FlowMatch Euler + CFG, dual-clock shifted sigma schedules |
| **Qwen3-VL 32B** | [Qwen / Qwen3-VL](https://huggingface.co/Qwen) | Bare-metal C++/CUDA streaming multimodal text/vision encoder with `<Picture 1..N>` KV prefix cache |
| **BigVGAN** | [`arXiv:2206.04658`](https://arxiv.org/abs/2206.04658) | Chunked native C++/CUDA audio neural vocoder (32 kHz stereo AAC output) |
| **Kitty Graphics Protocol** | [sw.kovidgoyal.net/kitty/graphics-protocol](https://sw.kovidgoyal.net/kitty/graphics-protocol/) | Zero-dependency inline RGB24 terminal rendering (`a=T,f=24`) for Ghostty, Kitty, WezTerm & Konsole |
| **Pika Flex & LightX2V Turbo LoRAs** | [Pika Flex](https://huggingface.co/pika-art) · [lightx2v/Minimax-h3-Turbo](https://huggingface.co/lightx2v/Minimax-h3-Turbo) | 6-step Pika Ref2VA and 8-step LightX2V FL2VA distilled LoRAs evaluated in video & still benchmarks |
| **Sfumato INT4 Weights & Showcase** | [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) · [`sfumato-ai/tela-showcase`](https://huggingface.co/datasets/sfumato-ai/tela-showcase) | Pre-calibrated Full-Hessian INT4/W4A8 checkpoints (`Ref2VA` 11.77 GB + Audio+Video balanced `FL2VA` 11.78 GB + native 16 MP `MiniMax-H3-Image` 11.79 GB) and full-HD showcase dataset |
| ***Lady with an Ermine* (c. 1489)** | Leonardo da Vinci (Public Domain · Wikimedia Commons) | Reference painting for zero-shot *Sfumato / Tela* multi-modality verification |

---

## License

Licensed under the **Sfumato Source-Available Community License v1.0** — see [`LICENSE`](LICENSE). Free for personal use, academic/non-profit research, and organizations with less than **$1,000,000 USD** in annual gross revenue and less than **$1,000,000 USD** in total external funding. Commercial entities at or above `$1M` require a commercial license — contact **francesco@sfumato.ai**. Built by **Sfumato AI** ([`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)). MiniMax-H3 base weights remain subject to the MiniMax-H3 Community License Agreement.
