# MAGI-2 (482B) Prompting Guide

This guide documents the exact prompting contract implemented by `tela` for the official 482B **`sand-ai/MAGI-2`** audio-video diffusion transformer (`models/magi2/prompt.{h,cpp}`).

> **Do NOT use MiniMax-H3 syntax** (`(S1) <d>[English]...</d>`, `<Picture 1>`, `subject_definitions`) or legacy preview syntax (`<Figure 1>`, `--refiner`) with 482B MAGI-2.

---

## 1. Conditioning Pipeline & Tokenization Contract

`tela` mirrors `SandAI-org/MAGI-2/inference/model/text_encoder.py` verbatim over `seppia::text::Tokenizer` (Qwen3.5-27B):

1. **Alias normalization:** Optional user aliases (`@ImageN`, `@FigureN`, `@VideoN`, `@AudioN`, `@RefN`, case-insensitive, email-safe) are rewritten to MAGI-2 slot labels (`figure_N`, `video_N`, `audio_N`, `ref_N`).
2. **Structured JSON → Markdown:** If the trimmed prompt begins with `{`, `tela::models::magi2::render_markdown()` renders it identically to `SandAI-org/MAGI-2/inference/prompt_enhancement/pe_markdown.py` (dropping null/blank/empty fields, placing one-line `key:value` and `key:a | b` fields before subsection headings `#`..`######` / `*key*`, escaping `\n`/`\r`/`\t`). Plain-text prompts pass through untouched.
3. **Verbatim Chinese Reference Header + BPE-Split Suffix:**
   - Qwen3.5-27B receives the verbatim Chinese `RULES` header, followed by one slot line per reference asset:
     - Image: `ref_N / figure_K: <image>\n`
     - Video: `ref_N / video_K: <video>\n`
     - Audio: `ref_N / audio_K: [音频素材]\n`
   - Followed by `User Prompt:`, then `"\n"` encoded **separately** from `<prompt>` so BPE never merges `\n` with the opening prompt token, and terminated by `<|im_end|>\n`.
   - `tela` taps **`FEATURE_LAYER = 61`** (`hidden_states[-3]`, `5120`-dim BF16, zero final norm) and slices `hidden[prompt_start:]` **including** the trailing `<|im_end|>\n`. Maximum prompt length is `16,384` tokens.

---

## 2. Reference Slot Mapping

Reference media are numbered globally (`ref_1`, `ref_2`, ...) and per modality (`figure_1`, `video_1`, `audio_1`). Regardless of the order `--ref` flags appear on the command line, `ref_N` always counts all reference images first, then all reference videos, then all standalone reference audios:

| Input | Global Slot | Modality Slot | User Alias |
| :--- | :--- | :--- | :--- |
| 1st image | `ref_1` | `figure_1` | `@Image1` / `@Figure1` / `@Ref1` |
| 1st video | `ref_2` | `video_1` | `@Video1` / `@Ref2` |
| 1st audio | `ref_3` | `audio_1` | `@Audio1` / `@Ref3` |

Always refer to subjects/assets inside your prompt using `ref_1` / `figure_1` (or `@Image1`, which `tela` normalizes to `figure_1`).

### CLI Input Modes (`--ref` vs `--first-frame`)

- **`--ref <image>` (R2V — Reference-to-Video):** Passes one or more reference images (`figure_1`, `figure_2`, ...) through both the Qwen3.5-27B vision tower (3D M-RoPE `<|image_pad|>` tokens; requires a Qwen3.5 safetensors checkpoint containing `model.visual.*`) and the Wan2.2 VAE (aspect-bucketed 16px-padded DiT reference visual tokens at `t = 0`). Use `--ref` when generating a new scene featuring a reference subject/object.
- **`--first-frame <image>` (I2V — Image-to-Video):** Aspect-preserving cover-crops the image to the target resolution and pins it as frame 0 in latent space via Wan2.2 VAE (pass `--first-frame off` or `--first-frame none` to clear an inherited first frame). `--first-frame` and `--ref` can be combined in the same render.

---

## 3. Positive-State & Continuity Laws

1. **Positive-State Law:** State target visual and acoustic properties affirmatively instead of using negation. Write `"flat diffuse overcast daylight, moderate deep front-camera focus, natural skin pores, dry close smartphone mic"` rather than listing defects to avoid.
2. **Verbatim Spoken Dialogue:** Quote exact spoken lines verbatim with explicit speaker, timestamp range, and vocal delivery (`whisper`, `conversational`, `calm`).
3. **Supported Resolutions & Frame Rates:**
   - Frame rates: **`25.0` fps** (`tail_frames = 1`) or **`12.5` fps** (`tail_frames = 0`).
   - Official `540p` presets: `16:9` (`896×512`), `9:16` (`512×896`), `4:3` (`832×624`), `3:4` (`624×832`), `1:1` (`720×720`), `21:9` (`1120×480`).
   - Official `720p` presets: `16:9` (`1280×720`), `9:16` (`720×1280`), `4:3` (`1120×832`), `3:4` (`832×1120`), `1:1` (`960×960`), `21:9` (`1472×640`).
   - Sampling defaults: `--steps 16` (or `4–6` with DMD2 LoRA), Pure Euler dual-shift `--shift 7.0` (video) / `--audio-shift 3.0` (audio), `--resolution 540p --aspect-ratio 9:16`, `--turbo-vae`, `--video-vae`, `--audio-vae`, `--audio-latent-stats`, `--dit-config`, zero CFG.

---

## 4. Official Structured JSON Schemas

### A. Text-to-Video (`global_layer` + `dynamic_layer`)

```json
{
  "global_layer": {
    "context": "Casual vertical smartphone selfie video in an apartment bedroom.",
    "description": "A young woman lying on an unmade bed leans close to the front camera and whispers directly into the microphone.",
    "aesthetics": {
      "style": "Unedited live-action smartphone UGC video",
      "contrast": "Matte low-contrast phone exposure",
      "saturation": "Neutral true-to-life color",
      "mood_atmosphere": "Quiet, intimate, candid"
    },
    "audio_baseline": {
      "ambience": "Quiet apartment room tone with faint bedsheet rustle",
      "dialogue": {
        "language": "English",
        "speaker_tags": ["<subject 1>"]
      }
    },
    "video_metadata": {
      "duration": 5.0,
      "aspect_ratio": "9:16"
    },
    "lighting_baseline": {
      "conditions": "Flat diffuse overcast daylight from a side window",
      "direction": "Soft even side fill",
      "shadows": "Gentle soft shadows across sheets and plain wall",
      "source_consistency": "Steady overcast window daylight throughout"
    },
    "environment_baseline": {
      "background_setting": "Ordinary apartment bedroom with plain painted wall, nightstand, and rumpled white bedsheets"
    },
    "alive_subjects_static": [
      {
        "subject_id": "<subject 1>",
        "description": "Young woman matching figure_1",
        "position": "Center frame lying on stomach propped on elbows",
        "orientation": "Facing straight into the front camera lens",
        "visual_attributes": {
          "clothing": "Plain dark grey cotton t-shirt",
          "appearance_details": "Natural skin texture, relaxed neutral expression"
        }
      }
    ],
    "camera_cinematography": {
      "overall_camera_style": "Handheld vertical front-facing smartphone camera with slight natural micro-shake",
      "default_depth_of_field": "Deep smartphone focus keeping wall, nightstand, and sheets clearly visible",
      "lens_focal_length": "24mm equivalent front phone lens"
    }
  },
  "dynamic_layer": {
    "timeline_segments": [
      {
        "segment_basic_info": {
          "timestamp_range": "00:00.0-00:05.0",
          "segment_description": "Single continuous shot as <subject 1> shifts closer to the lens and whispers."
        },
        "audio": {
          "dialogue_lines": [
            {
              "timestamp": "00:00.6-00:02.6",
              "speaker": "<subject 1>",
              "text": "You know... I do not exist.",
              "delivery": "Quiet, natural, breathy close-mic whisper"
            }
          ],
          "ambience_deltas": "Soft cotton sheet rustle at 00:00.3 as she shifts forward, then steady quiet room tone."
        }
      }
    ]
  }
}
```

### B. Image-to-Video (`global_caption` + `shot_timeline`)

```json
{
  "global_caption": {
    "core_caption": "Continuous handheld smartphone I2V continuation preserving figure_1 identity, wardrobe, and overcast bedroom lighting.",
    "format_and_structure": "Single continuous 5.0-second vertical 9:16 take.",
    "narrative_and_emotional_design": "Calm, candid eye contact shifting closer for a quiet whispered confession.",
    "visual_design": "Flat diffuse overcast window daylight, matte neutral phone exposure, deep front-camera focus.",
    "audio_design": "Quiet apartment room tone, soft fabric rustle, dry close-mic breathy whisper.",
    "continuity_requirements": [
      "Preserve exact facial identity, hair, and dark grey cotton t-shirt from the first frame.",
      "Maintain steady overcast daylight and plain bedroom background throughout."
    ]
  },
  "reference_bank": [
    {
      "reference_identifier": "ref_1",
      "reference_type": "subject",
      "label": "Young woman",
      "role": "Primary subject from figure_1",
      "description": "Young woman lying on stomach propped on elbows in an apartment bedroom",
      "appearance_or_design": "Natural skin texture, dark brown hair, plain dark grey cotton t-shirt"
    }
  ],
  "shot_timeline": [
    {
      "shot_identifier": "shot_1",
      "time_range_seconds": [0.0, 5.0],
      "scene_reference_identifier": "ref_1",
      "shot_caption": "She looks calmly into the lens, shifts slightly forward on her elbows at 0.4 s so her face moves closer to the phone, whispers cleanly, and holds steady eye contact through 5.0 s.",
      "camera_lighting_and_composition": "Handheld vertical 9:16 front-facing phone framing, flat diffuse overcast window daylight, deep smartphone focus.",
      "motion_and_physical_logic": "Small forward weight shift on elbows with subtle natural breathing and handheld micro-shake.",
      "reference_identifiers": ["ref_1"],
      "audio_event_identifiers": ["audio_1"]
    }
  ],
  "audio_event_timeline": [
    {
      "audio_event_identifier": "audio_1",
      "event_type": "dialogue",
      "time_range_seconds": [0.6, 2.6],
      "source_reference_identifier": "ref_1",
      "audio_caption": "Quiet, breathy close smartphone-mic whisper over soft room tone",
      "spoken_text": "You know... I do not exist.",
      "synchronization_note": "Begins immediately after she leans closer to the front camera at 0.6 s"
    }
  ],
  "visible_text": [],
  "generation_requirements": [
    "Single continuous handheld shot with subtle natural breathing motion."
  ]
}
```

---

## 5. Canonical Scene — Cara Bed Whisper (*"You know... I do not exist."*)

- **Reference:** `cara-face.png` (`ref_1 / figure_1`)
- **Geometry & Sampling:** `--resolution 540p --aspect-ratio 9:16` (`512×896`), `--fps 12.5` or `--fps 25.0`, `--seconds 5.0`, `--seed 42`, `--shift 7.0`, `--audio-shift 3.0`

**Plain-Text Variant (Passed Direct to `User Prompt:\n`):**

```text
Live-action, casual unedited vertical front-facing smartphone selfie video. The young woman from figure_1, keeping her exact face, eyes, eyebrows, nose, lips, natural skin texture, and dark brown hair, wears a plain dark grey cotton t-shirt and lies on her stomach propped on her elbows on an unmade white bed in a slightly cluttered ordinary apartment bedroom lit by flat diffuse overcast daylight from a side window. The front camera has deep focus so the plain wall, nightstand, and messy sheets remain clearly visible, with subtle natural handheld shake and matte neutral phone exposure. She looks straight into the lens with a relaxed expression, shifts slightly forward on her elbows so her face comes close to the phone, and from 00:00.6 to 00:02.6 whispers softly and breathily into the close phone microphone: "You know... I do not exist." She holds calm, steady eye contact with the lens for the remainder of the clip. Quiet apartment room tone, soft rustle of bedsheets, natural breath before speaking, dry close smartphone-mic vocal proximity.
```
