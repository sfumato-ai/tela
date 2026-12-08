# `tela` Agent Instructions

## Single Source of Truth (Read First)

Before touching a single line in `native/src/` or `native/apps/`, read:
1. **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — **THE single source of truth** for all C++20/CUDA architecture, structural Code Judo (`< 1,000`-line soft ceiling, zero scattered `if`s, zero hidden `this` pointers, atomic plan-then-commit, canonical helper reuse), layer boundaries, zero-stutter naming, RAII, assertions, comments, and Windows invariants.
2. **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — `[tela:perf]` telemetry, `scripts/perf_lint.py`, and `scripts/profile_nsys.sh` profiling.

## House Agents & Verification Gates

Every House persona reads `docs/CODING_STYLE.md` first (never external skills) and uses repo-local scripts:
- **[FUCKING_BIG_DICK_BUILDER](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md)** — first-try production C++20/CUDA implementation standard.
- **[BIG_CHIEF_UNSLOP](docs/HOUSE/BIG_CHIEF_UNSLOP.md)** — structural & code-hygiene PR auditor against `docs/CODING_STYLE.md`. **Run on big, architectural, multi-file, or external PRs; skip spawning a separate auditor subagent on small `< 250`-line PRs where CI covers it.**
- **[GENERAL_OF_PRS](docs/HOUSE/GENERAL_OF_PRS.md)** — external PR gatekeeper (`0–10` score + `< 9.0` redesign).
- **4 House Code Auditors** — [Simplicity](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md), [Maintainability](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md), [Extensibility](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md), [Test Rigor](docs/HOUSE/AUDITOR_TEST_RIGOR.md).
- **[ROOFLINE_WARLORD](docs/HOUSE/ROOFLINE_WARLORD.md)** (silicon SOL ceilings) · **[THE_SEGFAULT_BUTCHER](docs/HOUSE/THE_SEGFAULT_BUTCHER.md)** (proof-backed adversarial bug hunter & live profiler).

```bash
python3 scripts/style_scan.py . --include-tests --strict   # coding style & duplicate scan
python3 scripts/perf_lint.py --strict                      # hot-path sync/alloc/fallback lint
python3 scripts/check_spills.py build --strict-hot         # 0 hot register spills on .cu/.cuh edits
ctest --test-dir build --output-on-failure -L cpu          # CPU unit & concurrency suites (-L l0 for GPU)
```

## Pre-Code, Test & Benchmark Discipline

- **Cold pre-code audit:** Read actual current code paths, defaults, and callers before editing — never trust stale summaries.
- **Production shapes & failure paths:** Register-audit and benchmark at full production shapes (`0` hot spills), test wide-dynamic-range / partial-warp inputs, corrupt caches, concurrent writers, live reloads, and unsupported-hardware errors from a clean build tree.
- **Apples-to-apples benchmarks only:** Identical task, inputs, resolution, frame count, attention/quant mode, cache state, and measured hardware — zero mixed workloads, zero unmeasured bars.

## Canonical Showcase & Benchmark Assets (HARD ZERO-INVENTION RULE)

- **NEVER invent a prompt, seed, ref, or resolution** for ANY health check, regression check, A/B benchmark, or showcase render.
- **EVERY render MUST use an EXACT verbatim scene** (ref + prompt + resolution + seed) from **[docs/calibration/canonical_scenes.md](docs/calibration/canonical_scenes.md)** (1:1 with `README.md`) — including `H3-Image` (`ig_01_diner_cara`, `ig_02_matcha_cafe_cara`, `ig_03_golden_hallway_cara`, `ig_04_boutique_flash_cara`, `ig_03_golden_hallway_t2i`, `dama_milan_cafe` at `3552×4736` 16.82 MP), `Ref2VA` (`1 · Full-Body Steps`, `2 · crush`, `3 · Night Car`, `4 · Cara Bed Whisper`), and `Viggle Remake` (`Brooklyn Bridge`).

**Permanent HuggingFace canonical folder:** [`https://huggingface.co/datasets/sfumato-ai/tela-showcase/tree/main/canonical`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/tree/main/canonical)

| Asset | HuggingFace Download URL (`canonical/`) | RTX 3090 (`workstation`) | RTX 4090 (`workstation-4090-remote`) |
| --- | --- | --- | --- |
| `refs/dama_sheet_final.png` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/refs/dama_sheet_final.png` | `/media/zuppif/Cancro/tela-assets/canonical/dama_sheet_final.png` | `~/h3-engine-data/showcase/sheets/dama_sheet_final.png` |
| `refs/dama_4mp_milan_cafe.png` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/refs/dama_4mp_milan_cafe.png` | — | `~/h3-engine-data/showcase/4090/dama_4mp_milan_cafe.png` |
| `refs/cara-face.png` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/refs/cara-face.png` | `/media/zuppif/Cancro/tela-assets/canonical/cara-face.png` | `~/h3-engine-data/showcase/sheets/cara-face.png` |
| `guides/guide-crush-3s.mp4` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/guides/guide-crush-3s.mp4` | `/media/zuppif/Cancro/tela-assets/canonical/guide-crush-3s.mp4` | `~/h3-engine-data/r5-opsd05-viz/guide-crush-3s.mp4` |
| `guides/drive-car-night-3s.mp4` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/guides/drive-car-night-3s.mp4` | `/media/zuppif/Cancro/tela-assets/canonical/drive-car-night-3s.mp4` | `~/h3-engine-data/r5-night-car/drive-car-night-3s.mp4` |
| `guides/dama_bridge_source_90f.mp4` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/guides/dama_bridge_source_90f.mp4` | — | — |
| `guides/dama_cafe_1mp_base.mp4` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/guides/dama_cafe_1mp_base.mp4` | — | — |
| `guides/small_face_2_src.mp4` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/guides/small_face_2_src.mp4` | — | — |
| `guides/face_small_src.mp4` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/guides/face_small_src.mp4` | — | — |
| `prompts/01_dama_crush_ref2va.txt` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/01_dama_crush_ref2va.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/01_dama_crush_ref2va.txt` | `~/h3-engine-data/showcase/canonical/prompts/01_dama_crush_ref2va.txt` |
| `prompts/02_dama_night_car_ref2va.txt` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/02_dama_night_car_ref2va.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/02_dama_night_car_ref2va.txt` | `~/h3-engine-data/showcase/canonical/prompts/02_dama_night_car_ref2va.txt` |
| `prompts/03_dama_milan_cafe_i2v.txt` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/03_dama_milan_cafe_i2v.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/03_dama_milan_cafe_i2v.txt` | `~/h3-engine-data/showcase/canonical/prompts/03_dama_milan_cafe_i2v.txt` |
| `prompts/04_cara_bed_whisper_ugc.txt` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/04_cara_bed_whisper_ugc.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/04_cara_bed_whisper_ugc.txt` | `~/h3-engine-data/showcase/canonical/prompts/04_cara_bed_whisper_ugc.txt` |
| `prompts/05_ig_01_diner_cara_h3image.txt` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/05_ig_01_diner_cara_h3image.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/05_ig_01_diner_cara_h3image.txt` | `~/h3-engine-data/showcase/canonical/prompts/05_ig_01_diner_cara_h3image.txt` |
| `prompts/06_ig_02_matcha_cafe_cara_h3image.txt` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/06_ig_02_matcha_cafe_cara_h3image.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/06_ig_02_matcha_cafe_cara_h3image.txt` | `~/h3-engine-data/showcase/canonical/prompts/06_ig_02_matcha_cafe_cara_h3image.txt` |
| `prompts/07_ig_03_golden_hallway_cara_h3image.txt` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/07_ig_03_golden_hallway_cara_h3image.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/07_ig_03_golden_hallway_cara_h3image.txt` | `~/h3-engine-data/showcase/canonical/prompts/07_ig_03_golden_hallway_cara_h3image.txt` |
| `prompts/08_ig_04_boutique_flash_cara_h3image.txt` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/08_ig_04_boutique_flash_cara_h3image.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/08_ig_04_boutique_flash_cara_h3image.txt` | `~/h3-engine-data/showcase/canonical/prompts/08_ig_04_boutique_flash_cara_h3image.txt` |
| `prompts/09_ig_03_golden_hallway_t2i_h3image.txt` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/09_ig_03_golden_hallway_t2i_h3image.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/09_ig_03_golden_hallway_t2i_h3image.txt` | `~/h3-engine-data/showcase/canonical/prompts/09_ig_03_golden_hallway_t2i_h3image.txt` |
| `prompts/10_dama_milan_cafe_h3image.txt` | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/10_dama_milan_cafe_h3image.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/10_dama_milan_cafe_h3image.txt` | `~/h3-engine-data/showcase/canonical/prompts/10_dama_milan_cafe_h3image.txt` |

- **Primary Ref2VA Benchmarks (`1 · Full-Body Steps`, `2 · crush`, `3 · Night Car`):** La Dama (`dama_sheet_final.png`, NEVER `dama_sheet_dressed_2x.png`) with `guide-steps-5s.mp4` (`seed 1489`, `124 f`), `guide-crush-3s.mp4` (`seed 1489`, `73 f`), and `drive-car-night-3s.mp4` (`seed 1490`, `73 f`).
- **Photorealistic UGC Speech / Quant Parity (`4 · Cara Bed Whisper`):** `cara-face.png`, `MMH3-RealismSlider-V1.safetensors:1.0`, `seed 42`, `736×1312`, optional `7200K` Apple Neutral curve.
- **H3-Image Stills (`3552×4736` 16.82 MP):** `ig_01_diner_cara` (`101`), `ig_02_matcha_cafe_cara` (`202`), `ig_03_golden_hallway_cara` (`303`), `ig_04_boutique_flash_cara` (`404`) with `--ref cara-face.png:640x768`, Pure T2I `ig_03_golden_hallway_t2i` (`303`, no `--ref`), or `dama_milan_cafe` (`1491`, `--ref dama_sheet_final.png:640x768`) — `--image-vae auto`, `--lora none`, `--spark on`, `--frames 1`.
- **RefMod / Storyboard / Inpainting / FaceFix / Viggle / T2V:** Use canonical La Dama / Cara / Viggle assets and `docs/calibration/{video_audio_prompts.txt,image_prompts.txt}` from `docs/calibration/canonical_scenes.md`.
- **Mandatory MiniMax-H3 Prompt Gate:** Always wrap spoken dialogue verbatim inside `<d>[Language] ... </d>` with `(S1)` (La Dama speaks `<d>[Italian] ...</d>`, Cara speaks `<d>[English] ...</d>`), use the 6-section H3 structure (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`), and keep photorealistic UGC flat/overcast daylight with deep front-camera focus (no golden-hour glow, shallow bokeh, or fake freckles).
