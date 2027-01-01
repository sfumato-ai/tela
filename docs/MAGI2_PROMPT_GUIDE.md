# MAGI-2 482B Prompting Guide

This guide documents the exact prompting contract, special-character rules, camera and lens laws, audio timing rules, and all 9 MAGI-2 CLI tasks implemented by `tela` in `native/src/models/magi2/prompt.{h,cpp}` and `options.cpp` for the 482B **`sand-ai/MAGI-2`** audio-video diffusion transformer.

**Official SandAI Structured JSON starting with `{` is the official primary prompt format**, converted 1:1 via `tela::models::magi2::render_markdown()` identically to upstream `pe_markdown.py`. For Ref2V and Video-Ref2V, the **Plain-Text 4-Section SandAI Guide format** — `[Reference assets]`, `[Core concept]`, `[Shot progression]`, `[Sound]` — or crisp 6-sentence single-take prose is the clean lightweight alternative.

> **Never mix MiniMax-H3 syntax into MAGI-2 prompts.** Do not use `<Picture 1>`, `<d>[English]...</d>`, `(S1)`, `subject_definitions`, or legacy preview tokens such as `<Figure 1>` or `--refiner` with MAGI-2 482B.

---

## 1. Conditioning Pipeline, Special Characters & Escaping

`tela` mirrors `SandAI-org/MAGI-2/inference/model/text_encoder.py` verbatim over `seppia::text::Tokenizer` for Qwen3.5-27B:

1. **Alias normalization runs first:** `format_text()` runs `normalize_prompt_aliases()` across both JSON strings and plain text before Markdown rendering.
2. **Official Structured JSON to Markdown:** When the trimmed prompt begins with `{`, `render_markdown()` converts it identically to `SandAI-org/MAGI-2/inference/prompt_enhancement/pe_markdown.py`. Plain-text prompts pass through untouched.
3. **Verbatim Chinese reference header and BPE-split suffix:** Qwen3.5-27B receives the verbatim Chinese `RULES` header, one auto-injected slot line per reference asset, then `User Prompt:`, then `"\n"` encoded separately from the prompt body so BPE never merges `\n` with the opening token, terminated by `<|im_end|>\n`.
4. **Feature tap:** `tela` taps **`FEATURE_LAYER = 61`** — `hidden_states[-3]`, `5120`-dim BF16 with zero final norm — and slices `hidden[prompt_start:]` including `<|im_end|>\n`, up to `16,384` tokens.

### Special Characters, Aliases & Escaping Reference

Verified 1:1 against `native/src/models/magi2/prompt.cpp`:

| Syntax or Rule | Exact Behavior in `prompt.cpp` | Do / Avoid |
|---|---|---|
| `@ImageN`, `@FigureN`, `@VideoN`, `@AudioN`, `@RefN` | Rewrites case-insensitively to `figure_N`, `video_N`, `audio_N`, `ref_N` inside **both JSON strings and plain text** before Markdown rendering. Word-boundary and email-safe: `user@image1.com` stays untouched. | Use freely inside JSON or plain text. |
| `<subject 1>`, `<subject 2>` | Official JSON subject tags used in `alive_subjects_static`, `audio_baseline.dialogue.speaker_tags`, `timeline_segments`, and `audio.dialogue_lines[].speaker`. | Use in JSON dialogue prompts. Never use H3 `(S1)`, `<d>[English]...</d>`, or `<Picture 1>`. |
| `" || "` and `" | "` on multi-window runs | `" || "` with surrounding spaces splits per-window beats for **both JSON and plain text**. Single `" | "` splits **only** on single-line plain-text prompts containing no `\n`, no `\r`, and no `" || "`. Multi-line Format A prompts and JSON strings do not split on single `|`. | Never put stray `" | "` inside single-line plain-text multi-window prompts. |
| JSON `start` / `end` or `start_time` / `end_time` | On multi-window JSON runs with 2+ `dynamic_layer.timeline_segments[]` entries, top-level numeric `start`/`end` or `start_time`/`end_time` keys on every segment object automatically slice segments per window and rebase timestamps for `--window-rope local`. Nested `segment_basic_info.timestamp_range` strings do not trigger auto-slicing. | Place top-level numeric `start` and `end` keys on every `timeline_segments[]` object for multi-window JSON timelines. |
| JSON-to-Markdown `render_markdown()` | Drops `null`, `""`, whitespace-only strings, and empty arrays/objects. Renders plain scalar arrays as `key:a | b`. Escapes `\n`, `\r`, `\t`. Maps nested keys to `#`..`######` and `*key*` beyond depth 6. Suffixes array objects 1-based such as `timeline_segments1`, `timeline_segments2`. Sorts one-line fields before nested subsections. | Omit empty optional keys or leave them `null`; `render_markdown()` strips them cleanly. |
| `<|im_start|>`, `<|im_end|>`, `<|vision_start|>`, `<|vision_end|>`, `<|image_pad|>`, `<|video_pad|>`, `<0.0 seconds>`, `[音频素材]` | Reserved control and media tokens auto-injected by `tela` during tokenization. | **Forbidden in user prompts.** Never type any of these manually. |

---

## 2. Reference Slot Mapping, Modifiers & All 9 CLI Tasks

Reference media are numbered globally as `ref_1`, `ref_2`, and per modality as `figure_1`, `video_1`, `audio_1`. Regardless of `--ref` flag order on the command line, `ref_N` always counts all reference images first, then all reference videos, then all standalone reference audios:

| Input | Global Slot | Modality Slot | User Alias |
| :--- | :--- | :--- | :--- |
| 1st image — identity sheet | `ref_1` | `figure_1` | `@Image1` / `@Figure1` / `@Ref1` |
| 2nd image — neck-down outfit crop | `ref_2` | `figure_2` | `@Image2` / `@Figure2` / `@Ref2` |
| 1st video — motion guide | `ref_3` | `video_1` | `@Video1` / `@Ref3` |
| 1st standalone audio ref via `--ref track.wav` | `ref_4` | `audio_1` | `@Audio1` / `@Ref4` |

When only one image and one video are passed, the video takes `ref_2 / video_1`. Passing `--audio guide.mp4` locks output audio via forced passthrough without creating a `ref_N / audio_K` prompt slot.

### `--ref` Fit & Window Modifiers

On `tela render`, `--ref` parses via `render_spec.cpp` using `--ref <path>[:match|:max|<mp>][:w<spec>]`:

- `:w<spec>` such as `:w0`, `:w0-1`, or `:w0,2` scopes image or video refs to listed 0-based multi-window indices while preserving global slot numbers.
- `:match`, `:max`, and `:<mp>` — which must include the `mp` suffix on the CLI, such as `:0.5mp` — are image-only and only set default output canvas size when `--size`, `--resolution`, and `--aspect-ratio` are all omitted. DiT reference images always use MAGI-2's aspect-bucketed resizer. `:max` caps the short edge at `2048 px` on the CLI and caps pixel area at `1280×720` on C-API or preset `ref=` specs.

### Complete 9-Task MAGI-2 CLI Matrix

Verified against `native/src/models/magi2/options.cpp`:

| # | Task | Key CLI Flags | Recommended Prompt Format | Key Guard / Note |
|---:|---|---|---|---|
| 1 | **Pure T2V** | `--prompt @t2v.json` | Official JSON: `global_layer` + `dynamic_layer` | No visual refs; supports 5.0–8.0 s single-pass |
| 2 | **First-Frame I2V** | `--first-frame start.png` | Official JSON `global_caption` + `shot_timeline` or crisp plain text | Match `--aspect-ratio` to frame 0; combines with `--ref`; pass `off` or `none` to clear |
| 3 | **First + Last Frame & Multi-Keyframe Pins** | `--first-frame start.png --last-frame end.png` or `--ref kf1.png --ref kf2.png --pins 0,60,124` | Official JSON or concise plain text | Use `none` or `-` for unpinned `--ref` slots; duplicate or colliding frame pins fail fast |
| 4 | **Character Ref2V** | `--ref sheet.png` | Crisp 6-sentence prose or Format A 4-section | Zero `--first-frame`; include anti-sheet-copy rule; needs W4A8 or GGUF + `mmproj-BF16.gguf` |
| 5 | **Motion-Guided Video-Ref2V** | `--ref sheet.png --ref guide.mp4 --audio guide.mp4` | Format A 4-section | Transfers `figure_1` onto `video_1` motion while locking guide audio |
| 6 | **Multi-Ref Video-Ref2V** | `--ref id_sheet.png --ref outfit_crop.png --ref guide.mp4 --audio guide.mp4` | Format A 4-section | Crop `@Image2` strictly neck-down with zero competing face |
| 7 | **Lossless Video-to-Audio Dubbing** | `--dub video.mp4` | Concise soundscape + dialogue prompt | `-c:v copy` untouched pixels, synthesizes 44.1 kHz stereo audio; duration defaults to `--seconds 5.0` unless `--seconds <dur>` is passed; rejects `--denoise < 1.0`, `--canvas`, `--audio none`, `--audio forced` |
| 8 | **Video-to-Video Canvas Edit** | `--canvas source.mp4 --denoise 0.65` | Official JSON or concise plain text | `--denoise` in `(0, 1]`; values `< 1.0` require `--canvas` or `--first-frame` |
| 9 | **Multi-Window Long Video** | `--window-frames 125 --window-overlap 25 --window-blend pin --prefix-noise-aug 0.05` | `" || "` beats or top-level JSON numeric `start`/`end` slicing | Blended `average`/`warmup` windows require `--sampler euler`, or use `--window-blend pin`; all multi-window runs reject `--resume`/`--resume-dir`; `--extend` is H3-only and rejected on MAGI-2 |

---

## 3. Presets & Recommended Sampling Profiles

### Supported Presets & Frame Rates

Compiled C++ defaults are `540p 16:9`, `--sampler euler --steps 16 --spark off`; always pass `--resolution 720p --sampler unipc --steps 8 --spark on` explicitly.

- **Frame rates:** `25.0` fps or `12.5` fps. Default duration is `--seconds 5.0`.
- **Dual-clock shift:** `--shift 7 --audio-shift 3` or `--shift 7/3`, with `--cfg 1.0`.
- **Spark sparse attention:** `--spark on` is the recommended video flag. It delivers `1.4×–2.2×` faster DiT while keeping the first 20% of steps dense via `--spark-warmup 0.2`.

| Preset | `16:9` | `9:16` | `4:3` | `3:4` | `1:1` | `21:9` |
|---|---:|---:|---:|---:|---:|---:|
| **`540p`** | `896×512` | `512×896` | `832×624` | `624×832` | `720×720` | `1120×480` |
| **`720p`** | `1280×720` | `720×1280` | `1120×832` | `832×1120` | `960×960` | `1472×640` |

### Recommended Sampling Table

| Profile | Exact Flags | Speed vs 16-Step Euler | When to Use |
|---|---|---:|---|
| **8-step UniPC** — Primary Recommended | `--sampler unipc --steps 8 --spark on` | **`2.0×`** | Primary zero-LoRA recipe matching ComfyUI. Virtually indistinguishable from 16-step base quality. |
| **16-step Euler** — Optional Full Base | `--sampler euler --steps 16 --spark on` | `1.0×` | Optional full-base mode for reference parity, single-pass `--resume`, or blended MultiDiffusion windows. |
| **6-step DMD2 v3 LoRA** — Ultra-Fast Preview | `--lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors:1.0 --sampler euler --steps 6 --spark on` | **`2.59×`** | Ultra-fast preview for prompt, framing, and motion iteration. |

> **Solver compatibility rules:** `--resume` and `--resume-dir` require single-pass rendering with a `<= 1`-history sampler — `euler`, `dpmpp_2m`, or `res_2s`; multi-window runs reject `--resume` and `--resume-dir` unconditionally, including `--window-blend pin`. Blended MultiDiffusion windows — `average` and `warmup` — reject stateful or multistage samplers `dpmpp_2m`, `res_2s`, and `unipc`, so use `--sampler euler` or `--window-blend pin`.

---

## 4. Lens, Framing, Anti-Zoom-Out & Audio Pacing Laws

These rules come directly from production MAGI-2 renders and prevent the most common failure modes across all five tasks.

### 1. 24mm–28mm Front-Camera Law for Handheld POV & Car UGC

Always specify a **`24mm` front-camera perspective at natural close arm's length, `25–50 cm` from the face**, **shoulders-up framing**, **deep front-camera focus**, and **locked camera distance with zero sudden zoom-out**. Longer focal lengths like `50mm` or `85mm` paired with vague selfie wording cause MAGI-2 to hallucinate a 3-meter to 10-meter stretched arm or trigger a random mid-clip camera zoom-out out of nowhere.

### 2. Holding-Hand & Zero-Phone Law

Never write `"phone"`, `"iPhone"`, `"smartphone in hand"`, or `"selfie stick"` when you want handheld POV framing without a physical device visible in the subject's hand. Explicitly write **`"holding hand staying below the bottom edge of the frame"`** or **`"empty hands"`** so MAGI-2 never renders a fake phone or outstretched arm.

### 3. One-Move Camera Discipline

Keep single-take 5-second clips to either one steady locked shot OR **at most one simple deliberate camera move** — for example steady framing from `0.0 s` to `3.1 s` followed by one organic close-up pull-in at `3.1 s`. Never stack conflicting pans, tilts, and zooms inside a single 5-second shot.

### 4. Concise Prompts Beat Prose Walls

Per SandAI's official prompting guidance and production testing, a crisp 6-sentence single-take prompt or a tight 4-section Format A prompt of roughly **`80–180` words** outperforms bloated 40-line descriptions on Ref2V and Video-Ref2V and eliminates robotic zoom drift.

### 5. Lens Table by Shot Type

| Shot Type | Focal Length & Distance | Framing & Focus | Rule |
|---|---|---|---|
| Handheld close POV, car UGC, talking-head | `24mm–28mm` wide front-camera, `25–50 cm` from face | Shoulders-up, deep front-camera focus | Lock camera distance with zero sudden zoom-out; keep holding hand below bottom frame edge |
| Candid street walk, Video-Ref2V motion transfer | `28mm–35mm` documentary handheld | Close-to-medium vertical or horizontal | Match `video_1` framing, camera sway, and blocking verbatim |
| First-Frame I2V portrait or editorial | `35mm–50mm` portrait or editorial | Match frame 0 crop and depth of field | Never contradict frame 0 focal length, crop, or lighting or frames 1–4 jump-cut |
| Establishing, scenic, automotive Pure T2V | `35mm` spherical cinema | Wide or smooth tracking focus | Keep one clean continuous camera move per shot |

### 6. Character Sheet Anti-Copy Law

For `--ref sheet.png`, always use a clean neutral-background turnaround sheet, **explicitly instruct `"do not copy the reference sheet's studio/white background or standing pose"`**, and **never pass a character sheet to `--first-frame`**.

### 7. First-Frame I2V Orientation & Continuity Law

`--first-frame` applies an aspect-preserving cover-crop into frame 0. Always match `--aspect-ratio` to the image's natural orientation — `3:4` for `832×1120`, `9:16` for `720×1280`, `16:9` for `1280×720` — so heads and hands are never clipped. Start motion smoothly from `0.0 s` out of frame 0's exact pose, wardrobe, and lighting. First-Frame I2V works cleanly with both crisp plain-text prompts and `global_caption` + `shot_timeline` JSON, and combines with `--ref` for stronger face and wardrobe lock during head turns.

### 8. Multi-Ref Slot Isolation Law

When combining identity, wardrobe, motion, and audio via `--ref sheet.png --ref outfit_neckdown.png --ref guide.mp4 --audio guide.mp4`, **crop `@Image2` strictly neck-down with zero competing face**. Assign every attribute explicitly to its slot: face and hair to `ref_1 / figure_1`, wardrobe to `ref_2 / figure_2`, and choreography, camera path, and soundtrack to `ref_3 / video_1` because `--audio guide.mp4` locks output audio via forced passthrough without creating a `ref_4 / audio_1` slot.

### 9. Audio Mode & Speech Timing Budget Law

- **Speech budget:** Target **`2.2–2.6` words per second** for calm delivery with `0.2–0.4 s` head and tail margin, roughly `10–13` words in `5.0 s`; brisk conversational UGC cadence can reach **`3.5–3.8` words per second**. Overstuffing rushes delivery or clips the final word.
- **Acoustic floor and music control:** Always state microphone proximity and room tone — such as `quiet parked-car cabin room tone`, `dry close mic`, or `warm Milanese sidewalk café ambience` — and explicitly write `no music` when you want voice and ambience only.
- **Audio modes:** Use `--audio guide.mp4` for locked soundtracks, songs, or field ambience and quote the lyric hook or lip-sync rhythm in `[Sound]`. Use `--audio generate` for synthesized dialogue and soundscape. Use `--audio none` for silent video.

### 10. Duration & Multi-Window Law

Default duration is `5.0 s`, extending up to `8.0 s` single-pass with multi-segment timestamps, or longer clips via MultiDiffusion context windows. `--resume` and `--resume-dir` require single-pass rendering with a `<= 1`-history sampler — `euler`, `dpmpp_2m`, or `res_2s` — and are rejected unconditionally on multi-window runs, including `--window-blend pin`. Blended MultiDiffusion windows — `average` and `warmup` — reject stateful or multistage samplers `dpmpp_2m`, `res_2s`, and `unipc`, so use `--sampler euler` or `--window-blend pin`.

### 11. Positive-State & Zero-H3-Syntax Law

State desired visual and acoustic properties affirmatively instead of listing defects to avoid. Never mix MiniMax-H3 syntax such as `<Picture 1>`, `<d>[English]...</d>`, `(S1)`, or `subject_definitions` into MAGI-2 prompts.

---

## 5. Battle-Tested Canonical Examples

**Official SandAI Structured JSON** starting with `{` is the official primary format, using `global_layer` + `dynamic_layer` for T2V and `global_caption` + `shot_timeline` for I2V. **Format A** — Plain-Text 4-Section SandAI Guide or crisp 6-sentence single-take prose — is the clean lightweight option for Ref2V and Video-Ref2V.

### Task 1 — Motion-Guided Video-Ref2V · Format A: La Dama Brooklyn Bridge

`720×1280` `9:16`, `5.0 s`, `--ref dama_sheet.png --ref bridge_guide.mp4 --audio bridge_guide.mp4`.

```text
[Reference assets]
@Image1: Appearance and wardrobe reference for La Dama. Preserve her exact face, fair porcelain skin, hazel-brown eyes, sleek dark chestnut brown hair parted cleanly in the center and tucked behind her ears, thin black horizontal forehead headband, long glossy black beaded necklace, deep crimson velvet square-necked Renaissance bodice with dark brown embroidered trim, and fitted slate-blue silk and crimson-gold brocade sleeves from @Image1. Do not copy the reference sheet's studio background or standing pose.
@Video1: Motion, dance choreography, lip-sync timing, handheld 28mm camera movement, and night bridge setting reference. Follow @Video1's exact energetic dance moves, hand gestures, head tilts, smile, lip-sync rhythm, and illuminated Brooklyn pedestrian suspension bridge background with glowing cables and city traffic lights behind her.

[Core concept]
5.0 seconds, 9:16 vertical, raw unedited handheld night video of the Renaissance Italian noblewoman from @Image1 wearing her exact deep crimson velvet bodice, slate-blue silk sleeves, black beaded necklace, and thin black forehead headband, recreating the exact lively dance, hand gestures, playful smile, lip-sync, and handheld 28mm camera motion of @Video1 on the illuminated night pedestrian bridge. One continuous shot with no cuts, realistic low-light night camera grain, warm streetlights and bridge cables glowing behind her.

[Shot progression]
0.0-5.0 seconds: Close-to-medium vertical handheld framing on the illuminated night bridge matching @Video1's exact framing, timing, and camera sway. The young Renaissance woman from @Image1 smiles into the lens, lip-syncs on beat to the upbeat pop track "Don't stop, make it pop, DJ blow my speakers up", raises both hands in matching gestures, sways her shoulders to the beat, and keeps crisp facial identity, black headband, beaded necklace, and velvet Renaissance sleeves through the final frame.

[Sound]
Preserve the exact upbeat pop song audio from @Video1, "Don't stop, make it pop, DJ blow my speakers up", synchronized tightly to her lip-sync and dance moves.
```

### Task 2 — Multi-Ref Video-Ref2V · Format A: Identity + Neck-Down Outfit + Motion

`720×1280` `9:16`, `5.0 s`, `--ref dama_sheet.png --ref outfit_neckdown.png --ref walk_guide.mp4 --audio walk_guide.mp4`. `@Image2` is strictly cropped below the neck with zero competing face.

```text
[Reference assets]
ref_1 / figure_1: Identity reference for the young Italian woman. Preserve her exact face, hazel-brown eyes, natural skin texture, and sleek dark brown hair from figure_1. Do not copy the reference sheet's studio background or standing pose.
ref_2 / figure_2: Strictly neck-down wardrobe reference. Dress the woman from figure_1 in the exact tailored charcoal wool overcoat, ivory knit scarf, and dark trousers from figure_2.
ref_3 / video_1: Handheld 35mm documentary walking motion, stride cadence, camera path, overcast city street framing, and original outdoor audio reference.

[Core concept]
5.0 seconds, 9:16 vertical, raw unedited handheld 35mm documentary street walk transferring the face and hair of figure_1 and the exact charcoal overcoat and ivory scarf from figure_2 onto the walking motion and camera tracking path of video_1. Flat overcast afternoon daylight, deep documentary focus keeping cobblestones, storefronts, and coat wool texture crisp.

[Shot progression]
0.0-5.0 seconds: Single continuous backward-tracking handheld shot matching video_1's exact framing and pace as the woman from figure_1 walks steadily toward the lens in the charcoal overcoat and ivory scarf from figure_2. Her coat lapels and scarf sway naturally in the breeze while she holds calm eye contact with zero sudden zoom.

[Sound]
Preserve the exact outdoor street ambience and footsteps from video_1 verbatim: crisp footsteps on pavement, light street breeze, and distant city traffic hum, no music.
```

### Task 3 — Character Ref2V · Zero `--first-frame`: Cara Camel-Coat Night Car

`720×1280` `9:16`, `5.0 s`, `--ref cara_camel_coat_sheet.jpg`, zero `--first-frame`.

**Option 3A — Crisp 6-Sentence Single-Take Prose · Battle-Tested Production Winner:**

This concise `~155`-word single-take prompt follows every camera law: `24mm` front-camera perspective at natural arm's length, explicit anti-sheet-copy instruction, holding hand kept below the bottom edge of the frame, steady framing through `3.1 s`, and one single deliberate pull-in at `3.1 s`.

```text
Raw unedited vertical 9:16 handheld 24mm front-facing camera video filmed by @Image1 inside a parked car at night, one continuous take with no cuts. Preserve @Image1's exact face, warm brown eyes, tiny mole on her left cheek, loose center-parted dark brown wavy hair, small gold hoop earrings, double-breasted camel wool coat worn open over a fitted black turtleneck, and do not copy the reference sheet's white background or standing pose. Framed close shoulders-up at natural close arm's length of 30 to 45 cm in the dark leather driver seat under the glowing warm-white overhead dome light, with deep front-camera focus, locked camera distance with zero sudden zoom-out, the dark sunroof above and blurred glowing night parking-lot lights outside the right side window, her holding hand staying below the bottom edge of the frame. From 0.0 to 3.1 seconds she looks straight into the lens with gentle natural handheld sway and speaks casually in a warm, confident young female voice: "Now we can run MAGI-2 directly on one GPU, faster than anyone else." At 3.1 seconds she casually brings the camera slightly closer to her face in one smooth organic handheld shift so her face fills the frame closely, and speaks softly and confidently into the close mic: "And look how realistic I am." She ends with a relaxed, natural half-smile looking straight into the lens; quiet parked-car cabin room tone, faint muffled night ambience, subtle coat rustle, no music.
```

**Option 3B — Same Scene in Format A 4-Section Structure:**

```text
[Reference assets]
@Image1: Identity and wardrobe reference for the young woman. Preserve her exact face, warm brown eyes, tiny mole on her left cheek, loose center-parted dark brown wavy hair, small gold hoop earrings, and double-breasted camel wool coat worn open over a fitted black turtleneck. Do not copy the reference sheet's white background or standing pose.

[Core concept]
5.0 seconds, 9:16 vertical, raw unedited handheld 24mm front-camera night video filmed by @Image1 inside a parked car driver seat under a warm-white overhead dome light. Close shoulders-up framing at natural arm's length of 30 to 45 cm, deep front-camera focus, locked camera distance with zero sudden zoom-out, holding hand staying below the bottom edge of the frame, dark sunroof above and glowing night parking-lot lights outside the right window.

[Shot progression]
0.0-3.1 seconds: Steady eye-level close shoulders-up framing with gentle handheld sway as she looks straight into the lens and speaks warmly.
3.1-5.0 seconds: One organic handheld pull-in bringing her face closer to the lens as she finishes her line softly and ends on a relaxed natural half-smile.

[Sound]
Quiet parked-car cabin room tone, faint muffled night exterior ambience, subtle coat fabric rustle, no music. From 0.0 to 3.1 seconds in a warm confident close-mic voice: "Now we can run MAGI-2 directly on one GPU, faster than anyone else." From 3.1 to 4.7 seconds softly into the close mic: "And look how realistic I am."
```

### Task 4 — First-Frame I2V: La Dama Milan Café

`832×1120` `3:4`, `5.0 s`, `--first-frame dama_milan_cafe.png`. Match `--aspect-ratio 3:4` to frame 0's portrait framing and match its `50mm` focal length.

**Option 4A — Crisp Plain-Text Single-Take I2V · Battle-Tested Production Prompt:**

```text
Natural handheld 50mm camera video continuing directly from the first frame at the sunlit Milanese Carrara marble sidewalk cafe table during golden hour. The young Renaissance Italian noblewoman in her deep crimson velvet bodice with slate-blue silk sleeves, black beaded necklace, and thin black forehead headband slowly lifts her small white porcelain espresso cup toward her lips, takes a gentle delicate sip, then lowers the cup slightly toward its saucer with a calm serene half-smile toward the lens while blinking naturally. Beside her on the marble tabletop, the alert small white ermine turns its head curiously toward the espresso cup, twitches its tiny ears and whiskers, and shifts its front paws softly. Warm late-afternoon golden sunlight shimmers gently across the marble table, velvet fabric, and historic travertine Milanese arcade behind her as soft-focus passersby stroll past in the background. Subtle authentic handheld camera micro-movement with locked 50mm focal length and zero sudden zoom, crisp skin pores, realistic lighting continuity, one continuous shot with no cuts. Overall soundscape: warm natural Milanese sidewalk cafe ambience with a soft clink of the white porcelain espresso cup on its saucer, quiet distant Italian conversation and footsteps across cobblestones, gentle late-afternoon breeze, no music.
```

**Option 4B — Official Structured JSON · `global_caption` + `shot_timeline`:**

```json
{
  "global_caption": {
    "core_caption": "Continuous handheld 50mm I2V continuation starting directly from frame 0 at a sunlit Milanese Carrara marble sidewalk cafe table during golden hour.",
    "format_and_structure": "Single continuous 5.0-second vertical 3:4 take with zero cuts.",
    "narrative_and_emotional_design": "Serene afternoon pause with unhurried natural gesture and a curious white ermine beside her cup.",
    "visual_design": "Warm late-afternoon golden sunlight across Carrara marble, deep crimson velvet, slate-blue silk sleeves, and historic travertine Milanese arcade, preserving frame 0's exact 50mm framing and natural depth of field.",
    "audio_design": "Warm outdoor Milanese sidewalk cafe ambience, soft porcelain espresso cup clink on its saucer, quiet distant Italian chatter and cobblestone footsteps, gentle breeze, no music.",
    "continuity_requirements": [
      "Start directly from the exact frame-0 seated pose, face, dark chestnut hair, thin black forehead headband, beaded necklace, and crimson velvet bodice.",
      "Preserve the white ermine on the marble tabletop, 50mm framing, and late-afternoon golden hour lighting throughout."
    ]
  },
  "reference_bank": [
    {
      "reference_identifier": "ref_1",
      "reference_type": "subject",
      "label": "La Dama",
      "role": "Primary seated subject from frame 0",
      "description": "Young Renaissance Italian noblewoman seated at a Carrara marble sidewalk cafe table in Milan with a small white ermine beside her",
      "appearance_or_design": "Fair skin with natural pores, hazel-brown eyes, sleek dark chestnut hair, thin black headband, glossy black beaded necklace, deep crimson velvet bodice with slate-blue silk sleeves"
    }
  ],
  "shot_timeline": [
    {
      "shot_identifier": "shot_1",
      "time_range_seconds": [0.0, 5.0],
      "scene_reference_identifier": "ref_1",
      "shot_caption": "Starting directly from frame 0, she slowly lifts the small white porcelain espresso cup toward her lips, takes a gentle delicate sip around 1.8 s, and lowers the cup toward its saucer at 3.4 s with a serene half-smile while the alert white ermine turns its head curiously toward the cup, twitches its tiny ears and whiskers, and shifts its front paws softly.",
      "camera_lighting_and_composition": "Locked 50mm handheld framing matching frame 0 with subtle natural micro-movement, zero sudden zoom, warm golden-hour sunlight shimmering across marble and velvet, soft-focus passersby under the Milanese arcade.",
      "motion_and_physical_logic": "Unhurried smooth wrist lift, natural blinking, realistic liquid cup weight, and organic ermine head turn and paw shift.",
      "reference_identifiers": ["ref_1"],
      "audio_event_identifiers": ["audio_1"]
    }
  ],
  "audio_event_timeline": [
    {
      "audio_event_identifier": "audio_1",
      "event_type": "ambience",
      "time_range_seconds": [0.0, 5.0],
      "source_reference_identifier": "ref_1",
      "audio_caption": "Warm Milanese sidewalk cafe ambience, distant Italian conversation and footsteps on cobblestones, light late-afternoon breeze, and a soft porcelain cup clink on its saucer at 3.7 s, no music.",
      "synchronization_note": "Porcelain clink aligns cleanly as she sets the espresso cup back toward its saucer"
    }
  ],
  "visible_text": [],
  "generation_requirements": [
    "Single continuous steady 50mm shot continuing directly from the exact first-frame pose, crop, and lighting."
  ]
}
```

### Task 5 — Pure T2V · Official Structured JSON · `global_layer` + `dynamic_layer`: Car UGC Talk

`720×1280` `9:16`, `8.0 s`, prompt only with zero `--ref` and zero `--first-frame`. Notice the `24mm` front-camera spec at `25–30 cm`, deep front-camera focus, 3 timestamped dialogue segments paced cleanly for `8.0 s`, and zero mention of a physical phone in hand.

```json
{
  "global_layer": {
    "context": "Candid vertical 24mm front-facing handheld camera video filmed inside a parked car during overcast daytime.",
    "description": "A slim young woman in her early twenties sits in the front seat of a parked car and speaks playfully directly into the handheld front camera, gesturing expressively with her right hand while teasing the viewer about still using ComfyUI instead of running Tela natively.",
    "aesthetics": {
      "style": "Raw unedited live-action handheld UGC video",
      "contrast": "Matte low-contrast natural exposure with bright blown-out overcast window highlight on the left",
      "saturation": "Neutral true-to-life color",
      "mood_atmosphere": "Playful, teasing, candid, energetic, conversational"
    },
    "audio_baseline": {
      "ambience": "Raw close-mic recording inside a parked car cabin during daytime: steady soft cabin noise floor with faint muffled parking-lot air through closed windows, light car-cabin resonance, ambient voice and cabin room tone only, no music",
      "dialogue": {
        "language": "English",
        "speaker_tags": [
          "<subject 1>"
        ]
      }
    },
    "video_metadata": {
      "duration": 8.0,
      "aspect_ratio": "9:16"
    },
    "lighting_baseline": {
      "conditions": "Flat diffuse overcast daylight entering through the bright driver-side car window on the left",
      "direction": "Soft even lateral daylight from picture left with subtle hair rim glow against the bright window",
      "shadows": "Gentle soft natural shadows across the dark car interior and black leather headrest",
      "source_consistency": "Steady overcast daytime window light throughout the entire single take"
    },
    "environment_baseline": {
      "background_setting": "Modern parked car cabin interior: black leather seat and headrest behind her, bright blown-out overcast side window showing a hazy washed-out outdoor parking lot along the left third of the frame, and a solid dark car pillar framing the narrow right edge"
    },
    "alive_subjects_static": [
      {
        "subject_id": "<subject 1>",
        "description": "Slim young woman in her early twenties with expressive hazel-brown eyes, natural light brows, soft matte unretouched skin with fine natural pores, and long wavy honey-blonde hair parted near the center",
        "position": "Tight casual vertical close-up from crown of head to collarbone, shifted slightly right of center",
        "orientation": "Seated against the black leather headrest, facing straight into the 24mm front camera lens",
        "visual_attributes": {
          "clothing": "Fitted dark charcoal scoop-neck tank top and delicate white pearl choker necklace",
          "appearance_details": "Natural unretouched skin texture, lively expressive eyebrows and eyes, wavy blonde strands moving organically around her shoulders and pearl choker"
        }
      }
    ],
    "camera_cinematography": {
      "overall_camera_style": "Single continuous handheld vertical 24mm front-facing camera take held 25 to 30 cm away off to picture left near the left dashboard and steering wheel, angled slightly right so her face sits shifted right of center, holding hand staying below the bottom edge of the frame, locked camera distance with zero sudden zoom-out, lively wrist bobble, subtle 2 to 3 degree horizon roll, visible parallax between the black leather headrest and bright left window as she leans forward and rocks back, and natural indoor shutter blur on fast foreground hand gestures",
      "default_depth_of_field": "Deep front-camera focus keeping face, hand, headrest, and cabin interior crisp",
      "lens_focal_length": "24mm wide front camera at close 25 to 30 cm natural arm's length"
    }
  },
  "dynamic_layer": {
    "timeline_segments": [
      {
        "segment_basic_info": {
          "timestamp_range": "00:00.0-00:02.8",
          "segment_description": "<subject 1> raises her right index finger near her temple inside the open left third, lifts her right shoulder, and tilts her head with a playful teasing grin as she begins speaking immediately. At 00:01.3 her pointing finger curls into a loose pulsing gesture beside her temple as she bobs her head with amused disbelief and leans slightly forward toward the lens, her wavy blonde hair swinging gently around her pearl choker."
        },
        "audio": {
          "dialogue_lines": [
            {
              "timestamp": "00:00.1-00:02.7",
              "speaker": "<subject 1>",
              "text": "Wait, so you are still using ComfyUI? Like seriously,",
              "delivery": "Fast, casual, slightly husky teasing young female voice at close 25 to 30 cm mic proximity with brisk natural conversational cadence"
            }
          ],
          "ambience_deltas": "Subtle clothing fabric rustle as her right arm lifts and steady soft parked-car cabin room tone."
        }
      },
      {
        "segment_basic_info": {
          "timestamp_range": "00:02.8-00:06.6",
          "segment_description": "<subject 1> leans noticeably closer to the camera with wide eyes and lightly furrowed brows in playful incredulity while her right hand sweeps open with natural motion-blurred fingers in the left third as the handheld camera bobs with her shift. At 00:04.6 she rocks briefly back toward the leather headrest with a quick glance upper-right, then snaps her gaze straight back into the lens leaning forward again as three splayed fingers chop lightly on rhythm."
        },
        "audio": {
          "dialogue_lines": [
            {
              "timestamp": "00:02.7-00:06.5",
              "speaker": "<subject 1>",
              "text": "waiting five minutes for Python nodes to load when you could just run Tela natively in one command?",
              "delivery": "Continuous rapid run-on conversational flow with tiny quick catch-breath, incredulous playful emphasis, dry close mic"
            }
          ],
          "ambience_deltas": "Soft natural catch-breath and gentle cabin interior acoustics."
        }
      },
      {
        "segment_basic_info": {
          "timestamp_range": "00:06.6-00:08.0",
          "segment_description": "<subject 1> pinches her right fingers lightly near her temple and breaks into a warm amused half-smile with a casual head tilt, holding lively candid eye contact straight into the lens through the final frame."
        },
        "audio": {
          "dialogue_lines": [
            {
              "timestamp": "00:06.6-00:07.6",
              "speaker": "<subject 1>",
              "text": "Come on.",
              "delivery": "Warm amused teasing drop with natural smiling vocal inflection"
            }
          ],
          "ambience_deltas": "Soft settling breath and quiet parked-car cabin room tone through 00:08.0."
        }
      }
    ]
  }
}
```

---

## 6. Copy-Paste CLI Commands for All 9 MAGI-2 Tasks

Pick `sfumato-ai/MAGI-2-Dynamic-NVFP4` on Blackwell GPUs — RTX 5090, RTX PRO 6000, and DGX Spark — or `sfumato-ai/MAGI-2-UD-EXL3-2.5` on all other GPUs including RTX 3090, RTX 4090, and 24 GB cards. Export `MAGI2_COMMON` first so every command loads MAGI-2 instead of falling back to MiniMax-H3 `presets/default.txt`. All recipes target `~1 MP` `720p` using `--resolution 720p --sampler unipc --steps 8 --spark on`. Switch to `--sampler euler --steps 16 --spark on` for optional full-base mode, or add `--lora magi2_dmd2_v3_4-6step_WIP_g0042.safetensors:1.0 --sampler euler --steps 6 --spark on` for ultra-fast `2.59×` previews.

```bash
export MAGI2_DIR="${TELA_MODELS:-$HOME/.tela/models}/magi2"
# Download ONE checkpoint into "$MAGI2_DIR/ckpt":
#   Blackwell (RTX 5090 / RTX PRO 6000 / DGX Spark): sfumato-ai/MAGI-2-Dynamic-NVFP4
#   All other GPUs (RTX 3090 / RTX 4090 / 24 GB):    sfumato-ai/MAGI-2-UD-EXL3-2.5
export MAGI2_COMMON=(
  --checkpoint "$MAGI2_DIR/ckpt"
  --text-encoder "$MAGI2_DIR/qwen3.5_27b_w4a8_int.safetensors"
  --tokenizer "$MAGI2_DIR/qwen35-meta/tokenizer.json"
  --video-vae "$MAGI2_DIR/wan22-vae/split_files/vae/wan2.2_vae.safetensors"
  --turbo-vae "$MAGI2_DIR/turbo-vaed/model.safetensors"
  --audio-vae "$MAGI2_DIR/ear_vae_44k.safetensors"
  --audio-latent-stats "$MAGI2_DIR/ckpt/audio_latent_stats.safetensors"
)

# 1. Motion-Guided Video-Ref2V: La Dama Brooklyn Bridge (720x1280, 5.0 s)
tela render "${MAGI2_COMMON[@]}" \
  --ref dama_sheet.png --ref bridge_guide.mp4 --audio bridge_guide.mp4 \
  --prompt @dama_bridge.txt \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 5.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o dama_bridge.mp4

# 2. Multi-Ref Video-Ref2V: Identity + Neck-Down Outfit + Motion (720x1280, 5.0 s)
tela render "${MAGI2_COMMON[@]}" \
  --ref dama_sheet.png --ref outfit_neckdown.png --ref walk_guide.mp4 --audio walk_guide.mp4 \
  --prompt @dama_multiref.txt \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 5.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o dama_multiref.mp4

# 3. Character Ref2V: Cara Camel-Coat Night Car (720x1280, 5.0 s, zero --first-frame)
tela render "${MAGI2_COMMON[@]}" \
  --ref cara_camel_coat_sheet.jpg --prompt @cara_nightcar.txt \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 5.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o cara_nightcar_ref2v.mp4

# 4. First-Frame I2V: La Dama Milan Cafe (832x1120 3:4, 5.0 s)
tela render "${MAGI2_COMMON[@]}" \
  --first-frame dama_milan_cafe.png --prompt @dama_milan_i2v.txt \
  --resolution 720p --aspect-ratio 3:4 --fps 25.0 --seconds 5.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o dama_milan_i2v.mp4

# 5. Pure T2V: Car UGC Talk (720x1280 9:16, 8.0 s JSON)
tela render "${MAGI2_COMMON[@]}" \
  --prompt @car_ugc_t2v.json \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 8.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o car_ugc_t2v.mp4

# 6. First + Last Frame & Multi-Keyframe Pins (720x1280, 5.0 s)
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

# 7. Lossless Video-to-Audio Dubbing (-c:v copy untouched pixels; defaults to --seconds 5.0 unless --seconds <dur> is passed)
tela render "${MAGI2_COMMON[@]}" \
  --dub silent_clip.mp4 --seconds 5.0 \
  --prompt "Steady rain on cobblestones, distant traffic hum, soft leather footsteps, no music." \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o dubbed.mp4

# 8. Video-to-Video Canvas Edit (--canvas + --denoise < 1.0)
tela render "${MAGI2_COMMON[@]}" \
  --canvas source.mp4 --denoise 0.65 \
  --prompt @v2v_edit.txt \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 5.0 \
  --sampler unipc --steps 8 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o canvas_edit.mp4

# 9. Multi-Window Long Video (10.0 s; use --window-blend pin or --sampler euler; --extend is H3-only)
tela render "${MAGI2_COMMON[@]}" \
  --ref dama_sheet.png:w0-1 \
  --prompt "Beat 0 scene description || Beat 1 continuation description" \
  --resolution 720p --aspect-ratio 9:16 --fps 25.0 --seconds 10.0 \
  --window-frames 125 --window-overlap 25 --window-blend pin --prefix-noise-aug 0.05 \
  --sampler euler --steps 16 --shift 7 --audio-shift 3 --spark on --seed 42 \
  -o long_video_10s.mp4
```
