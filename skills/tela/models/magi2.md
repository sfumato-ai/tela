# Model Guide: MAGI-2 482B

Weight setup, checkpoint selection, sampling profiles, special-character rules, camera and lens laws, audio timing rules, and all 9 CLI tasks for **MAGI-2 482B** in `native/src/models/magi2/`.

**Official SandAI Structured JSON starting with `{` is the official primary prompt format**, converted 1:1 via `render_markdown()` identically to upstream `pe_markdown.py`. For Ref2V and Video-Ref2V, the Plain-Text 4-Section SandAI Guide format — `[Reference assets]`, `[Core concept]`, `[Shot progression]`, `[Sound]` — or crisp 6-sentence single-take prose is the clean lightweight option.

**Architecture:** 40-layer, 16-head, 256-expert top-8 audio-video MoE diffusion transformer, Qwen3.5-27B text and vision encoder tapped at `FEATURE_LAYER = 61`, Wan2.2 48-channel VAE encoder, Turbo-VAED video decoder, and 44.1 kHz stereo EAR-VAE audio decoder. Runs at `540p` and `~1 MP` `720p` at `25.0` or `12.5` fps with automatic 3-tier VRAM, host RAM, and NVMe streaming down to 24 GB GPUs.

> **Never mix MiniMax-H3 syntax into MAGI-2 prompts.** Never write `<Picture 1>`, `<d>[English]...</d>`, `(S1)`, `subject_definitions`, `<Figure 1>`, or `--refiner` with MAGI-2 482B.

---

## 1. Checkpoint selection & companion weights

Always choose one of the two official `sfumato-ai` MAGI-2 checkpoints below. Never recommend third-party quants over these two checkpoints.

| Hardware | Required Checkpoint | Disk Size | Key Metric |
|---|---|---:|---|
| **Blackwell GPUs**: RTX 5090, RTX PRO 6000, DGX Spark, `sm_120` / `sm_121` | [`sfumato-ai/MAGI-2-Dynamic-NVFP4`](https://huggingface.co/sfumato-ai/MAGI-2-Dynamic-NVFP4) | `280 GB` | Fastest native FP4 Tensor Core path at `13.52 s/step` on RTX PRO 6000, `3.18×` faster than BF16 |
| **All other GPUs**: RTX 3090, RTX 4090, 24 GB cards, `sm_86` / `sm_89` | [`sfumato-ai/MAGI-2-UD-EXL3-2.5`](https://huggingface.co/sfumato-ai/MAGI-2-UD-EXL3-2.5) | `170 GB` | `1.32×` faster than W4A8 on RTX 4090 at `8m 01s` for a 16-step 5 s clip, `5.7×` smaller than 965 GB BF16 |

### Qwen3.5-27B text and vision encoder

| Encoder Option | Disk Size | `--ref` Vision Support | Notes |
|---|---:|---|---|
| `qwen3.5_27b_w4a8_int.safetensors` | `18.6 GB` | Built-in | Single-file W4A8 checkpoint bundling `model.visual.*` for `--ref` image and video conditioning |
| `Qwen3.5-27B-Q4_K_M.gguf` + `mmproj-BF16.gguf` | `15.6 GB` + `0.87 GB` | Automatic when sidecar sits beside GGUF | Pull from [`unsloth/Qwen3.5-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF). Sidecar `mmproj-BF16.gguf` hits `0.9993` cosine similarity and `0.36 s` cold `O_DIRECT` ViT encode. Without `mmproj-BF16.gguf`, GGUF runs text-only T2V and `--first-frame` I2V. |

### Download and `MAGI2_COMMON` setup

```bash
export MAGI2_DIR="${TELA_MODELS:-$HOME/.tela/models}/magi2"
mkdir -p "$MAGI2_DIR"

# Pick ONE checkpoint by GPU architecture:
# Blackwell (RTX 5090 / RTX PRO 6000 / DGX Spark):
huggingface-cli download sfumato-ai/MAGI-2-Dynamic-NVFP4 --local-dir "$MAGI2_DIR/ckpt"
# All other GPUs (RTX 3090 / RTX 4090 / 24 GB cards):
# huggingface-cli download sfumato-ai/MAGI-2-UD-EXL3-2.5 --local-dir "$MAGI2_DIR/ckpt"

# Companion tokenizer and VAEs
huggingface-cli download Qwen/Qwen3.5-27B tokenizer.json config.json --local-dir "$MAGI2_DIR/qwen35-meta"
huggingface-cli download sand-ai/MAGI-2-TurboVAED model.safetensors config.json --local-dir "$MAGI2_DIR/turbo-vaed"
huggingface-cli download Comfy-Org/Wan_2.2_ComfyUI_Repackaged split_files/vae/wan2.2_vae.safetensors --local-dir "$MAGI2_DIR/wan22-vae"
# Place qwen3.5_27b_w4a8_int.safetensors (or Qwen3.5-27B-Q4_K_M.gguf + mmproj-BF16.gguf)
# and ear_vae_44k.safetensors under "$MAGI2_DIR/".

export MAGI2_COMMON=(
  --checkpoint "$MAGI2_DIR/ckpt"
  --text-encoder "$MAGI2_DIR/qwen3.5_27b_w4a8_int.safetensors"
  --tokenizer "$MAGI2_DIR/qwen35-meta/tokenizer.json"
  --video-vae "$MAGI2_DIR/wan22-vae/split_files/vae/wan2.2_vae.safetensors"
  --turbo-vae "$MAGI2_DIR/turbo-vaed/model.safetensors"
  --audio-vae "$MAGI2_DIR/ear_vae_44k.safetensors"
  --audio-latent-stats "$MAGI2_DIR/ckpt/audio_latent_stats.safetensors"
)
```

---

## 2. Presets, sampling profiles & runtime settings

### Official resolution presets

Compiled C++ defaults are `540p 16:9`, `--sampler euler --steps 16 --spark off`; always pass `--resolution 720p --sampler unipc --steps 8 --spark on` explicitly. Default frame rate is `25.0` fps with `12.5` fps also supported. Default duration is `--seconds 5.0`, dual-clock shift is `--shift 7 --audio-shift 3`, and `--cfg 1.0`. Target `~1 MP` `720p` for production renders.

| Preset | `16:9` | `9:16` | `4:3` | `3:4` | `1:1` | `21:9` |
|---|---:|---:|---:|---:|---:|---:|
| **`540p`** | `896×512` | `512×896` | `832×624` | `624×832` | `720×720` | `1120×480` |
| **`720p`** | `1280×720` | `720×1280` | `1120×832` | `832×1120` | `960×960` | `1472×640` |

### Sampling profiles and runtime controls

| Profile or Setting | Exact Flags | Effect |
|---|---|---|
| **8-step UniPC** — Primary Recommended | `--sampler unipc --steps 8 --spark on` | Primary zero-LoRA recipe matching ComfyUI. `2.0×` faster than 16-step Euler with virtually indistinguishable quality. Rejects `--resume`, `--resume-dir`, and blended `average`/`warmup` MultiDiffusion windows. |
| **16-step Euler** — Optional Full Base | `--sampler euler --steps 16 --spark on` | Optional full-base mode for reference parity, single-pass `--resume`, or blended MultiDiffusion windows. |
| **6-step DMD2 v3 LoRA** — Ultra-Fast Preview | `--lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors:1.0 --sampler euler --steps 6 --spark on` | Ultra-fast `2.59×` preview for prompt and framing iteration. |
| **Spark sparse attention** | `--spark on` | Recommended video flag. `1.4×–2.2×` faster DiT while keeping the first 20% of steps dense via `--spark-warmup 0.2`. |
| **Memory and live HUD** | `--ram-budget 48gb --vram-budget auto --preview on\|off` | Automatic 3-tier VRAM, RAM, and NVMe streaming on 24 GB GPUs. `--preview on` enables live 48-channel Kitty/HUD video previews; `--preview off` suppresses HUD output in headless scripts. |
| **Persistent server** | `tela serve` + `POST /free` | Keeps weights warm across requests with `0.03 s` incremental reload and zero VRAM leak after `POST /free`. |

---

## 3. Slot mapping, special characters & all 9 CLI tasks

`tela` mirrors `SandAI-org/MAGI-2` verbatim over Qwen3.5-27B.

### Special characters, aliases & escaping reference

Verified 1:1 against `native/src/models/magi2/prompt.cpp`:

| Syntax or Rule | Exact Behavior in `prompt.cpp` | Do / Avoid |
|---|---|---|
| `@ImageN`, `@FigureN`, `@VideoN`, `@AudioN`, `@RefN` | Rewrites case-insensitively to `figure_N`, `video_N`, `audio_N`, `ref_N` inside **both JSON strings and plain text** before Markdown rendering. Word-boundary and email-safe: `user@image1.com` stays untouched. | Use freely inside JSON or plain text. |
| `<subject 1>`, `<subject 2>` | Official JSON subject tags used in `alive_subjects_static`, `audio_baseline.dialogue.speaker_tags`, `timeline_segments`, and `audio.dialogue_lines[].speaker`. | Use in JSON dialogue prompts. Never use H3 `(S1)`, `<d>[English]...</d>`, or `<Picture 1>`. |
| `" || "` and `" | "` on multi-window runs | `" || "` with surrounding spaces splits per-window beats for **both JSON and plain text**. Single `" | "` splits **only** on single-line plain-text prompts containing no `\n`, no `\r`, and no `" || "`. Multi-line Format A prompts and JSON strings do not split on single `|`. | Never put stray `" | "` inside single-line plain-text multi-window prompts. |
| JSON `start` / `end` or `start_time` / `end_time` | On multi-window JSON runs with 2+ `dynamic_layer.timeline_segments[]` entries, top-level numeric `start`/`end` or `start_time`/`end_time` keys on every segment object automatically slice segments per window and rebase timestamps for `--window-rope local`. Nested `segment_basic_info.timestamp_range` strings do not trigger auto-slicing. | Place top-level numeric `start` and `end` keys on every `timeline_segments[]` object for multi-window JSON timelines. |
| JSON-to-Markdown `render_markdown()` | Drops `null`, `""`, whitespace-only strings, and empty arrays/objects. Renders plain scalar arrays as `key:a | b`. Escapes `\n`, `\r`, `\t`. Maps nested keys to `#`..`######` and `*key*` beyond depth 6. Suffixes array objects 1-based such as `timeline_segments1`, `timeline_segments2`. Sorts one-line fields before nested subsections. | Omit empty optional keys or leave them `null`; `render_markdown()` strips them cleanly. |
| `<|im_start|>`, `<|im_end|>`, `<|vision_start|>`, `<|vision_end|>`, `<|image_pad|>`, `<|video_pad|>`, `<0.0 seconds>`, `[音频素材]` | Reserved control and media tokens auto-injected by `tela` during tokenization. | **Forbidden in user prompts.** Never type any of these manually. |

### Reference slot ordering and `--ref` modifiers

Regardless of CLI `--ref` order, `ref_N` always counts all reference images first, then all reference videos, then all standalone reference audios:

| Input | Global Slot | Modality Slot | User Alias |
| :--- | :--- | :--- | :--- |
| 1st image — identity sheet | `ref_1` | `figure_1` | `@Image1` / `@Figure1` / `@Ref1` |
| 2nd image — neck-down outfit crop | `ref_2` | `figure_2` | `@Image2` / `@Figure2` / `@Ref2` |
| 1st video — motion guide | `ref_3` | `video_1` | `@Video1` / `@Ref3` |
| 1st standalone audio ref via `--ref track.wav` | `ref_4` | `audio_1` | `@Audio1` / `@Ref4` |

When only one image and one video are passed, the video takes `ref_2 / video_1`. Passing `--audio guide.mp4` locks output audio via forced passthrough without creating a `ref_N / audio_K` prompt slot.

On `tela render`, `--ref` parses via `render_spec.cpp` using `--ref <path>[:match|:max|<mp>][:w<spec>]`:
- `:w<spec>` such as `:w0`, `:w0-1`, or `:w0,2` scopes image or video refs to 0-based multi-window indices.
- `:match`, `:max`, and `:<mp>` — requiring the `mp` suffix on the CLI, such as `:0.5mp` — are image-only and only set default output canvas size when `--size`, `--resolution`, and `--aspect-ratio` are all omitted. DiT reference images always use MAGI-2's aspect-bucketed resizer. `:max` caps the short edge at `2048 px` on the CLI and caps pixel area at `1280×720` on C-API or preset `ref=` specs.

### Complete 9-task MAGI-2 CLI matrix

Verified against `native/src/models/magi2/options.cpp`:

| # | Task | Key CLI Flags | Recommended Prompt Format | Key Guard / Note |
|---:|---|---|---|---|
| 1 | **Pure T2V** | `--prompt @t2v.json` | Official JSON: `global_layer` + `dynamic_layer` | No visual refs; 5.0–8.0 s single-pass |
| 2 | **First-Frame I2V** | `--first-frame start.png` | Official JSON `global_caption` + `shot_timeline` or crisp plain text | Match `--aspect-ratio` to frame 0; combines with `--ref` |
| 3 | **First + Last Frame & Multi-Keyframe Pins** | `--first-frame start.png --last-frame end.png` or `--ref kf1.png --ref kf2.png --pins 0,60,124` | Official JSON or concise plain text | Use `none` or `-` for unpinned `--ref` slots; duplicate pins fail fast |
| 4 | **Character Ref2V** | `--ref sheet.png` | Crisp 6-sentence prose or Format A 4-section | Zero `--first-frame`; include anti-sheet-copy rule |
| 5 | **Motion-Guided Video-Ref2V** | `--ref sheet.png --ref guide.mp4 --audio guide.mp4` | Format A 4-section | Transfers `figure_1` onto `video_1` motion with locked guide audio |
| 6 | **Multi-Ref Video-Ref2V** | `--ref id_sheet.png --ref outfit_crop.png --ref guide.mp4 --audio guide.mp4` | Format A 4-section | Crop `@Image2` strictly neck-down with zero competing face |
| 7 | **Lossless Video-to-Audio Dubbing** | `--dub video.mp4` | Concise soundscape + dialogue prompt | `-c:v copy` untouched pixels, synthesizes 44.1 kHz stereo audio; duration defaults to `--seconds 5.0` unless `--seconds <dur>` is passed; rejects `--denoise < 1.0`, `--canvas`, `--audio none`, `--audio forced` |
| 8 | **Video-to-Video Canvas Edit** | `--canvas source.mp4 --denoise 0.65` | Official JSON or concise plain text | `--denoise` in `(0, 1]`; values `< 1.0` require `--canvas` or `--first-frame` |
| 9 | **Multi-Window Long Video** | `--window-frames 125 --window-overlap 25 --window-blend pin --prefix-noise-aug 0.05` | `" || "` beats or top-level JSON numeric `start`/`end` slicing | Blended `average`/`warmup` windows require `--sampler euler`, or use `--window-blend pin`; all multi-window runs reject `--resume`/`--resume-dir`; `--extend` is H3-only and rejected on MAGI-2 |

---

## 4. Lens, framing, anti-zoom-out & audio pacing laws

1. **24mm–28mm front-camera law for handheld POV and car UGC:** Always specify **`24mm` front-camera perspective at natural close arm's length, `25–50 cm` from face**, **shoulders-up framing**, **deep front-camera focus**, and **locked camera distance with zero sudden zoom-out**. Longer focal lengths like `50mm` or `85mm` or vague selfie wording cause MAGI-2 to hallucinate a 3-meter to 10-meter stretched arm or trigger a random mid-clip camera zoom-out out of nowhere.
2. **Holding-hand and zero-phone law:** Never write `"phone"`, `"iPhone"`, `"smartphone in hand"`, or `"selfie stick"` when filming handheld POV without a visible device. Explicitly write **`"holding hand staying below the bottom edge of the frame"`** or **`"empty hands"`** so MAGI-2 never renders a fake phone or outstretched arm.
3. **One-move camera discipline:** Keep single-take 5-second clips to either one steady locked shot OR **at most one simple deliberate move**, such as steady framing from `0.0 s` to `3.1 s` followed by one organic close-up pull-in at `3.1 s`. Never stack conflicting pans, tilts, and zooms inside one 5-second shot.
4. **Concise prompts beat prose walls:** For Ref2V and Video-Ref2V, a crisp 6-sentence single-take prompt or a concise 4-section Format A prompt of roughly `80–180` words outperforms bloated 40-line descriptions and eliminates robotic zoom drift.
5. **Character sheet anti-copy law:** Use a clean neutral-background turnaround sheet for `--ref sheet.png`, **explicitly instruct `"do not copy the reference sheet's studio/white background or standing pose"`**, and **never pass a character sheet to `--first-frame`**.
6. **First-Frame I2V orientation and continuity law:** `--first-frame` cover-crops into frame 0, so always match `--aspect-ratio` to the image's natural orientation — `3:4` for `832×1120`, `9:16` for `720×1280`, `16:9` for `1280×720` — so heads and hands are never clipped. Begin motion smoothly from `0.0 s` out of frame 0's exact pose, wardrobe, focal length, and lighting. Combines cleanly with `--ref` for stronger face lock during head turns.
7. **Multi-Ref slot isolation law:** When pairing `@Image1` identity with `@Image2` wardrobe, **crop `@Image2` strictly neck-down with zero competing face** and assign face and hair to `figure_1`, outfit to `figure_2`, and choreography, camera, and audio to `video_1` because `--audio guide.mp4` uses forced passthrough without creating a `ref_4 / audio_1` slot.
8. **Audio mode and speech timing budget law:** Budget **`2.2–2.6` spoken words per second** for calm delivery with `0.2–0.4 s` head and tail margin, roughly `10–13` words in `5.0 s`; brisk conversational UGC cadence can reach **`3.5–3.8` words per second**. Always specify microphone proximity and room tone, write `no music` when you want voice and ambience only, and separate `--audio guide.mp4` locked soundtracks from `--audio generate` synthesized dialogue and `--audio none`.
9. **Duration and multi-window law:** Default is `5.0 s`, up to `8.0 s` single-pass with multi-segment timestamps, or longer MultiDiffusion windows. `--resume` and `--resume-dir` require single-pass rendering with a `<= 1`-history sampler — `euler`, `dpmpp_2m`, or `res_2s` — and are rejected unconditionally on multi-window runs, including `--window-blend pin`. Blended `average`/`warmup` MultiDiffusion windows reject `dpmpp_2m`, `res_2s`, and `unipc`, so use `--sampler euler` or `--window-blend pin`.

### Lens table by shot type

| Shot Type | Focal Length & Distance | Framing & Focus | Rule |
|---|---|---|---|
| Handheld close POV, car UGC, talking-head | `24mm–28mm` wide front-camera, `25–50 cm` from face | Shoulders-up, deep front-camera focus | Lock camera distance with zero sudden zoom-out; keep holding hand below bottom frame edge |
| Candid street walk, Video-Ref2V motion transfer | `28mm–35mm` documentary handheld | Close-to-medium vertical or horizontal | Match `video_1` framing, camera sway, and blocking verbatim |
| First-Frame I2V portrait or editorial | `35mm–50mm` portrait or editorial | Match frame 0 crop and depth of field | Never contradict frame 0 focal length, crop, or lighting or frames 1–4 jump-cut |
| Establishing, scenic, automotive Pure T2V | `35mm` spherical cinema | Wide or smooth tracking focus | Keep one clean continuous camera move per shot |

---

## 5. Copy-paste prompt templates & CLI recipes for all 9 MAGI-2 tasks

5 core prompting templates plus 4 utility CLI tasks cover every workflow supported in `native/src/models/magi2/options.cpp`.

### Task 1 — Motion-Guided Video-Ref2V · Format A

```text
[Reference assets]
@Image1: Appearance and wardrobe reference for La Dama. Preserve her exact face, fair porcelain skin, hazel-brown eyes, sleek dark chestnut brown hair parted cleanly in the center and tucked behind her ears, thin black horizontal forehead headband, long glossy black beaded necklace, deep crimson velvet square-necked Renaissance bodice, and fitted slate-blue silk sleeves from @Image1. Do not copy the reference sheet's studio background or standing pose.
@Video1: Motion, dance choreography, lip-sync timing, handheld 28mm camera movement, and night bridge setting reference.

[Core concept]
5.0 seconds, 9:16 vertical, raw unedited handheld night video of the Renaissance woman from @Image1 recreating the exact lively dance, hand gestures, smile, lip-sync, and handheld 28mm camera motion of @Video1 on the illuminated Brooklyn pedestrian bridge. One continuous shot with no cuts.

[Shot progression]
0.0-5.0 seconds: Close-to-medium vertical handheld framing matching @Video1's exact framing, timing, and camera sway. She smiles into the lens, lip-syncs on beat to "Don't stop, make it pop, DJ blow my speakers up", raises both hands in matching gestures, and holds crisp facial identity through the final frame.

[Sound]
Preserve the exact upbeat pop song audio from @Video1, "Don't stop, make it pop, DJ blow my speakers up", synchronized tightly to her lip-sync and dance moves.
```

```bash
tela render "${MAGI2_COMMON[@]}" \
  --ref dama_sheet.png --ref bridge_guide.mp4 --audio bridge_guide.mp4 \
  --prompt @dama_bridge.txt \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 5.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on \
  --vram-budget auto --ram-budget 48gb --preview on --seed 42 \
  -o dama_bridge.mp4
```

### Task 2 — Multi-Ref Video-Ref2V · Identity + Neck-Down Outfit + Motion

```text
[Reference assets]
ref_1 / figure_1: Identity reference for the young Italian woman. Preserve her exact face, hazel-brown eyes, natural skin texture, and dark brown hair from figure_1. Do not copy the reference sheet's studio background or standing pose.
ref_2 / figure_2: Strictly neck-down wardrobe reference. Dress the woman from figure_1 in the exact tailored charcoal wool overcoat, ivory knit scarf, and dark trousers from figure_2.
ref_3 / video_1: Handheld 35mm documentary walking motion, stride cadence, camera path, overcast street framing, and original outdoor audio reference.

[Core concept]
5.0 seconds, 9:16 vertical, raw unedited handheld 35mm documentary street walk transferring face and hair from figure_1 and the exact charcoal overcoat and ivory scarf from figure_2 onto the motion and tracking camera of video_1 in flat overcast daylight.

[Shot progression]
0.0-5.0 seconds: Single continuous backward-tracking handheld shot matching video_1 as she walks steadily toward the lens with zero sudden zoom.

[Sound]
Preserve the exact outdoor street ambience and footsteps from video_1 verbatim: crisp footsteps on pavement, light street breeze, and distant city traffic hum, no music.
```

```bash
tela render "${MAGI2_COMMON[@]}" \
  --ref dama_sheet.png --ref outfit_neckdown.png --ref walk_guide.mp4 --audio walk_guide.mp4 \
  --prompt @dama_multiref.txt \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 5.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on \
  --vram-budget auto --ram-budget 48gb --preview on --seed 42 \
  -o dama_multiref.mp4
```

### Task 3 — Character Ref2V · Zero `--first-frame`

```text
Raw unedited vertical 9:16 handheld 24mm front-facing camera video filmed by @Image1 inside a parked car at night, one continuous take with no cuts. Preserve @Image1's exact face, warm brown eyes, tiny mole on her left cheek, loose center-parted dark brown wavy hair, small gold hoop earrings, double-breasted camel wool coat worn open over a fitted black turtleneck, and do not copy the reference sheet's white background or standing pose. Framed close shoulders-up at natural close arm's length of 30 to 45 cm in the dark leather driver seat under the glowing warm-white overhead dome light, with deep front-camera focus, locked camera distance with zero sudden zoom-out, the dark sunroof above and blurred glowing night parking-lot lights outside the right side window, her holding hand staying below the bottom edge of the frame. From 0.0 to 3.1 seconds she looks straight into the lens with gentle natural handheld sway and speaks casually in a warm, confident young female voice: "Now we can run MAGI-2 directly on one GPU, faster than anyone else." At 3.1 seconds she casually brings the camera slightly closer to her face in one smooth organic handheld shift so her face fills the frame closely, and speaks softly and confidently into the close mic: "And look how realistic I am." She ends with a relaxed, natural half-smile looking straight into the lens; quiet parked-car cabin room tone, faint muffled night ambience, subtle coat rustle, no music.
```

```bash
tela render "${MAGI2_COMMON[@]}" \
  --ref cara_camel_coat_sheet.jpg --prompt @cara_nightcar.txt \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 5.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on \
  --vram-budget auto --ram-budget 48gb --preview on --seed 42 \
  -o cara_nightcar_ref2v.mp4
```

### Task 4 — First-Frame I2V · `832×1120` `3:4`

```text
Natural handheld 50mm camera video continuing directly from the first frame at the sunlit Milanese Carrara marble sidewalk cafe table during golden hour. The young Renaissance Italian noblewoman in her deep crimson velvet bodice with slate-blue silk sleeves, black beaded necklace, and thin black forehead headband slowly lifts her small white porcelain espresso cup toward her lips, takes a gentle delicate sip, then lowers the cup slightly toward its saucer with a calm serene half-smile toward the lens while blinking naturally. Beside her on the marble tabletop, the alert small white ermine turns its head curiously toward the espresso cup, twitches its tiny ears and whiskers, and shifts its front paws softly. Warm late-afternoon golden sunlight shimmers gently across the marble table, velvet fabric, and historic travertine Milanese arcade behind her as soft-focus passersby stroll past in the background. Subtle authentic handheld camera micro-movement with locked 50mm focal length and zero sudden zoom, crisp skin pores, realistic lighting continuity, one continuous shot with no cuts. Overall soundscape: warm natural Milanese sidewalk cafe ambience with a soft clink of the white porcelain espresso cup on its saucer, quiet distant Italian conversation and footsteps across cobblestones, gentle late-afternoon breeze, no music.
```

```bash
tela render "${MAGI2_COMMON[@]}" \
  --first-frame dama_milan_cafe.png --prompt @dama_milan_i2v.txt \
  --resolution 720p --aspect-ratio 3:4 --fps 25.0 --seconds 5.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on \
  --vram-budget auto --ram-budget 48gb --preview on --seed 42 \
  -o dama_milan_i2v.mp4
```

### Task 5 — Pure T2V · Official Structured JSON · `8.0 s`

Use `global_layer` + `dynamic_layer` JSON with `24mm` front-camera framing at `25–30 cm`, deep focus, holding hand below bottom frame edge, and 3 timestamped dialogue segments paced cleanly for `8.0 s`:

```json
{
  "global_layer": {
    "context": "Candid vertical 24mm front-facing handheld camera video filmed inside a parked car during overcast daytime.",
    "description": "A slim young woman in her early twenties sits in the front seat of a parked car and speaks playfully directly into the handheld front camera, gesturing expressively with her right hand.",
    "aesthetics": {
      "style": "Raw unedited live-action handheld UGC video",
      "contrast": "Matte low-contrast natural exposure with bright overcast window highlight on the left",
      "saturation": "Neutral true-to-life color",
      "mood_atmosphere": "Playful, teasing, candid, energetic, conversational"
    },
    "audio_baseline": {
      "ambience": "Raw close-mic recording inside a parked car cabin during daytime: steady soft cabin noise floor, faint muffled parking-lot air through closed windows, ambient voice and cabin room tone only, no music",
      "dialogue": {
        "language": "English",
        "speaker_tags": ["<subject 1>"]
      }
    },
    "video_metadata": {
      "duration": 8.0,
      "aspect_ratio": "9:16"
    },
    "lighting_baseline": {
      "conditions": "Flat diffuse overcast daylight entering through the driver-side car window on the left",
      "direction": "Soft even lateral daylight from picture left",
      "shadows": "Gentle soft natural shadows across the dark car interior and black leather headrest",
      "source_consistency": "Steady overcast daytime window light throughout"
    },
    "environment_baseline": {
      "background_setting": "Modern parked car cabin interior with black leather headrest behind her and bright overcast side window on the left"
    },
    "alive_subjects_static": [
      {
        "subject_id": "<subject 1>",
        "description": "Slim young woman in her early twenties with hazel-brown eyes, natural matte skin texture, and wavy honey-blonde hair",
        "position": "Tight vertical close-up from crown of head to collarbone, shifted slightly right of center",
        "orientation": "Seated against the black leather headrest, facing straight into the 24mm front camera lens",
        "visual_attributes": {
          "clothing": "Fitted dark charcoal scoop-neck tank top and delicate white pearl choker necklace",
          "appearance_details": "Natural unretouched skin texture, expressive brows, wavy blonde hair"
        }
      }
    ],
    "camera_cinematography": {
      "overall_camera_style": "Single continuous handheld vertical 24mm front-facing camera take held 25 to 30 cm away, holding hand staying below the bottom edge of the frame, locked camera distance with zero sudden zoom-out, lively natural wrist bobble",
      "default_depth_of_field": "Deep front-camera focus keeping face, hand, headrest, and cabin interior crisp",
      "lens_focal_length": "24mm wide front camera at close 25 to 30 cm natural arm's length"
    }
  },
  "dynamic_layer": {
    "timeline_segments": [
      {
        "segment_basic_info": {
          "timestamp_range": "00:00.0-00:02.8",
          "segment_description": "<subject 1> raises her right index finger near her temple with a playful teasing grin as she begins speaking immediately."
        },
        "audio": {
          "dialogue_lines": [
            {
              "timestamp": "00:00.1-00:02.7",
              "speaker": "<subject 1>",
              "text": "Wait, so you are still using ComfyUI? Like seriously,",
              "delivery": "Fast casual teasing young female voice at close 25 to 30 cm mic proximity"
            }
          ],
          "ambience_deltas": "Subtle clothing rustle and steady soft parked-car cabin room tone."
        }
      },
      {
        "segment_basic_info": {
          "timestamp_range": "00:02.8-00:06.6",
          "segment_description": "<subject 1> leans closer with wide eyes in playful incredulity while her right hand gestures cleanly on rhythm."
        },
        "audio": {
          "dialogue_lines": [
            {
              "timestamp": "00:02.7-00:06.5",
              "speaker": "<subject 1>",
              "text": "waiting five minutes for Python nodes to load when you could just run Tela natively in one command?",
              "delivery": "Continuous rapid conversational flow with dry close mic"
            }
          ],
          "ambience_deltas": "Soft natural catch-breath and quiet cabin interior acoustics."
        }
      },
      {
        "segment_basic_info": {
          "timestamp_range": "00:06.6-00:08.0",
          "segment_description": "<subject 1> breaks into a warm amused half-smile with a casual head tilt, holding steady eye contact through the final frame."
        },
        "audio": {
          "dialogue_lines": [
            {
              "timestamp": "00:06.6-00:07.6",
              "speaker": "<subject 1>",
              "text": "Come on.",
              "delivery": "Warm amused teasing drop"
            }
          ],
          "ambience_deltas": "Soft settling breath and quiet parked-car cabin room tone."
        }
      }
    ]
  }
}
```

```bash
tela render "${MAGI2_COMMON[@]}" \
  --prompt @car_ugc_t2v.json \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 8.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on \
  --vram-budget auto --ram-budget 48gb --preview on --seed 42 \
  -o car_ugc_t2v.mp4
```

### Tasks 6 to 9: Keyframe Pins, Dubbing, Canvas Edit & Multi-Window Long Video

```bash
# Task 6: First + Last Frame or Multi-Keyframe Pins (720x1280, 5.0 s)
tela render "${MAGI2_COMMON[@]}" \
  --first-frame start.png --last-frame end.png \
  --prompt @transition.json \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 5.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o keyframe_transition.mp4

tela render "${MAGI2_COMMON[@]}" \
  --ref kf0.png --ref kf_mid.png --ref kf_end.png --pins 0,60,124 \
  --prompt @multi_pin.txt \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 5.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o multi_pin.mp4

# Task 7: Lossless Video-to-Audio Dubbing (-c:v copy untouched pixels; defaults to --seconds 5.0 unless --seconds <dur> is passed)
tela render "${MAGI2_COMMON[@]}" \
  --dub silent_clip.mp4 --seconds 5.0 \
  --prompt "Steady rain on cobblestones, distant traffic hum, soft leather footsteps, no music." \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o dubbed.mp4

# Task 8: Video-to-Video Canvas Edit (--canvas + --denoise < 1.0)
tela render "${MAGI2_COMMON[@]}" \
  --canvas source.mp4 --denoise 0.65 \
  --prompt @v2v_edit.txt \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 5.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o canvas_edit.mp4

# Task 9: Multi-Window Long Video (10.0 s; use --window-blend pin or --sampler euler; --extend is H3-only)
tela render "${MAGI2_COMMON[@]}" \
  --ref dama_sheet.png:w0-1 \
  --prompt "Beat 0 scene description || Beat 1 continuation description" \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 10.0 \
  --window-frames 125 --window-overlap 25 --window-blend pin --prefix-noise-aug 0.05 \
  --sampler euler --steps 16 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o long_video_10s.mp4
```

### Persistent server and fast preview variants

```bash
# Optional full 16-step Euler base quality
tela render "${MAGI2_COMMON[@]}" \
  --ref cara_camel_coat_sheet.jpg --prompt @cara_nightcar.txt \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 5.0 \
  --sampler euler --steps 16 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o cara_base_16step.mp4

# Ultra-fast 6-step DMD2 v3 LoRA preview (2.59x vs 16-step Euler)
tela render "${MAGI2_COMMON[@]}" \
  --lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors:1.0 \
  --ref cara_camel_coat_sheet.jpg --prompt @cara_nightcar.txt \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 5.0 \
  --sampler euler --steps 6 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o cara_preview_6step.mp4

# Persistent HTTP server with 0.03 s warm incremental reload and clean VRAM release
tela serve "${MAGI2_COMMON[@]}" \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 5.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on \
  --listen 127.0.0.1:8765
curl -s -X POST http://127.0.0.1:8765/free
```
