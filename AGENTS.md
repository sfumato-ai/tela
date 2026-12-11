# `tela` Agent Instructions

## Read First (Single Source of Truth)

Before editing `native/src/` or `native/apps/`, read:
1. **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — single source of truth for all C++20/CUDA architecture, structural Code Judo (Seam Test, zero scattered `if`s, zero hidden `this` pointers, atomic plan-then-commit, canonical helper reuse), layer boundaries, zero-stutter naming, RAII, assertions, comments, and Windows invariants.
2. **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — `[tela:perf]` telemetry, `scripts/perf_lint.py`, and `scripts/profile_nsys.sh`.

## Which House Agent to Use When

Every House persona reads `docs/CODING_STYLE.md` first (never external `~/.agents/skills/...`) and runs repo-local scripts.

| Agent | Use When | Notes / Skip Rule |
| :--- | :--- | :--- |
| **[FUCKING_BIG_DICK_BUILDER](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md)** | Writing or refactoring C++20/CUDA features, kernels, or structural splits. | Default implementation standard for all code tasks. |
| **[BIG_CHIEF_UNSLOP](docs/HOUSE/BIG_CHIEF_UNSLOP.md)** | Pre-merge structural & hygiene audit on big (`>= 250` L), architectural, multi-file, or external PRs. | Skip separate auditor subagent on small `< 250`-line internal PRs covered by CI. |
| **[GENERAL_OF_PRS](docs/HOUSE/GENERAL_OF_PRS.md)** | Reviewing, scoring (`0–10`), or redesigning external contributor PRs. | Any PR scoring `< 9.0` gets a clean redesign before merge. |
| **[THE_ISSUE_SURGEON](docs/HOUSE/THE_ISSUE_SURGEON.md)** | Triaging, reproducing, classifying, and fixing GitHub issues. | 6-step protocol + 4-way Anti-Band-Aid gate; run the 3 auditors when unsure. |
| **[AUDITOR_CODE_SIMPLICITY](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md)** | Locking a new spec, major refactor, or multi-module architecture. | Run in parallel with Maintainability + Extensibility ("the 3 auditors"). |
| **[AUDITOR_CODE_MAINTAINABILITY](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md)** | Checking single source of truth, RAII, atomic commits, CUDA/thread safety. | Part of the 3-auditor spec/PR panel. |
| **[AUDITOR_CODE_EXTENSIBILITY](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md)** | Checking multi-model boundaries, Rule of Two, C ABI, Windows portability. | Part of the 3-auditor spec/PR panel. |
| **[ROOFLINE_WARLORD](docs/HOUSE/ROOFLINE_WARLORD.md)** | CUDA/PTX kernel optimization, register-spill audits, or silicon SOL ceilings. | Always verify `0` hot spills and apples-to-apples timings. |
| **[THE_SEGFAULT_BUTCHER](docs/HOUSE/THE_SEGFAULT_BUTCHER.md)** | Adversarial bug hunts, live `nsys`/`perf`/`compute-sanitizer` profiling, OOM/race/security audits. | Isolated worktree off `origin/main`; Iron Proof Law (zero speculation). |

## Autonomous GitHub Loop & `/gh-check`

- **Zero-token delta polling:** Run `python3 docs/HOUSE/gh_poll.py check --exit-code` (ETag-cached; state in `~/.cache/tela/gh_loop_state.json`, never in the repo). Exit `0` (`NOOP`) burns zero tokens; exit `10` returns only new/changed PRs, issues, or external comments.
- **Routing:** External PRs -> **`GENERAL_OF_PRS`**; GitHub issues -> **`THE_ISSUE_SURGEON`**. Record completed work with `mark-pr`, `mark-issue`, or `ignore-pr` so parked or already-triaged items never re-trigger.
- **`/gh-check` escalations:** Only escalate to Francesco / `/gh-check` when human judgment or a visual A/B pick is needed — always written in plain **first-year CS English** (what broke, why, what was tested, and the exact decision needed).

## Clear Technical Explanations

Every update, PR summary, bug report, or architecture note for Francesco must be understandable cold on the first read by a general software engineer (knows RAM, GPU memory, latency, caching, trees, pixels, and compression — **zero** ML, transformer, diffusion, or CUDA background).

- **Proactive by default (never wait to be asked):** Whenever you introduce a new feature, PR, bug, fix, or progress update, include the plain-English explanation automatically so someone dropping into the chat cold immediately understands what is happening and why — without having to ask follow-up questions.
- **Always cover four beats, in order:**
  1. **What works today** — state the shipped baseline so new work is never confused with existing features.
  2. **The problem** — what is slow, blurry, broken, or missing, and why it matters.
  3. **What this changes** — plain-English system behavior only; skip math/kernel internals.
  4. **What it buys & tradeoffs** — concrete numbers (runtime, GPU/host memory, quality, reliability) and caveats.
- **Translate by purpose, never leak jargon or mystery numbers:**
  - Never assume ML/CUDA terms are common knowledge (`attention`, `Q/K/V`, `tokens`, `latent`, `denoising`, `sigma`, `covariance`, `whitening`, `dense sink`, `PSNR/dB`, `3D-conv`, `register spills`). Explain what the step *accomplishes* in plain engineering terms — don't just parenthesize jargon or do awkward word-for-word swaps.
  - Only keep a proper name (`Spark`, `GQA`, `Refiner`) or CLI flag when the reader needs it to distinguish features or run a command — define it in one plain phrase on first use.
  - Never leave uninterpretable shorthand or bare metric numbers (`2+1`, `split=0.72`, `18.59 -> 18.87`, `std=0.94`). Either decode them inline (`2+1` = 2 low-res passes then 1 high-res pass; `~40%` wider spread) or state the direction/impact in plain English (e.g., "small fidelity gain vs. exact reference").
  - Drop raw math/tensor notation (`Σ_Q`, `Q == KV`, `lat_t=0`, `z_prev`), internal filenames, kernel names, scene IDs, and low-level tuning constants (tree arity, landmark counts, on-chip memory bytes) unless explicitly asked for code-level detail.
- **Dead-clean, adult, scannable prose:** Target ~150–250 words for a single-topic update (short bullets or tight 1–2 sentence paragraphs). Direct engineering tone — zero walls of text, zero filler, zero childish analogies ("imagine a...", "think of it like...").

## Fast Local Build & Host Resource Discipline

- **Shared cross-worktree C++/CUDA `ccache` (`/mnt/stash4t/ccache`, `50 GB`):** `/home/lurenss/.local/bin/ccache` (`4.10.2`) caches both `g++` and `nvcc` `.cu.o` objects across all worktrees (`CCACHE_DIR=/mnt/stash4t/ccache`, `CCACHE_NOHASHDIR=1`, `CCACHE_BASEDIR=/mnt/stash4t/tmp-tela`). `sfumato-guard build` exports these automatically; always pass `-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache` at `cmake` configure so new worktrees reuse unchanged objects in seconds instead of cold-recompiling. Delete finished worktrees and build dirs immediately after merge.
- **Render-first narrow targets + mandatory all-owned-GPU CUDA check:** For fast local iteration/renders, build **only** `--target tela` plus the 1–2 test targets you touched (`--target test_...`) rather than bare `cmake --build` across 500+ unrelated targets. Before merging **any `.cu`/`.cuh` change**, you MUST compile and spill-audit across all supported arches (`86;89;120;120f`, `check_spills.py --strict-hot`) and verify on **every GPU we own** (`sm_86` RTX 3090 via `ssh 3090` + `sm_89` RTX 4090 locally); let GitHub CI run the full CPU/sanitizer/Windows matrix.
- **Physical host guard (`sfumato-guard`) & zero `/tmp` RAM waste:** Wrap every local build (`sfumato-guard build`) and heavy GPU/RAM run (`sfumato-guard gpu`) in `/home/lurenss/.local/bin/sfumato-guard` (one shared exclusive lock, hard `14 GiB`/`38 GiB` memory cap, `0` swap, `-j4` max, NVMe `TMPDIR`). Never place worktrees, build directories, `TELA_CACHE`, or `--spill-dir` in `/tmp` (`tmpfs` = RAM).
- **Targeted `compute-sanitizer` only:** Run `--tool racecheck` only on focused L0 kernel tests (`test_kernels_*`) — never on full multi-block lifecycle tests (`~100×` slowdown, starves GPU renders). Use `memcheck` for lifecycle tests.
- **Clean per-video `/gh-check` publishing:** Never batch 4 renders silently and never put ugly debug/diagnostic crops on `/gh-check`. Publish each verified playable `yuv420p +faststart` `.mp4` individually as soon as it finishes, with exact measured wall-clock seconds, stage breakdown / speedup ratio (`1.XX×`), and config (`Spark ON · INT8`) in the title and badges.

## Pre-Merge Verification Gates

```bash
python3 scripts/style_scan.py . --include-tests --strict   # coding style & duplicate scan
python3 scripts/perf_lint.py --strict                      # hot-path sync/alloc/fallback lint
python3 scripts/check_spills.py build --strict-hot         # 0 hot register spills on .cu/.cuh edits
bash scripts/racecheck.sh build                            # 0 synccheck/racecheck hazards on GPU edits
python3 scripts/profile_mem.py --repeat 2 -- <cmd>         # host RAM, page faults, warm SSD writes, VRAM leak
ctest --test-dir build --output-on-failure -L cpu          # 0-skip CPU suites (-L l0 for GPU)
```

## Code, Test & Benchmark Discipline

- **When in doubt, check prior art:** Before inventing a custom pattern for model architecture, tokenization, quantization, LoRA, memory/KV layout, or serving, check how **Hugging Face `transformers`**, **`llama.cpp`**, **`vLLM`**, or **ComfyUI** solve the same problem.
- **Every issue gets a general regression test + hardware proof gate (`docs/CODING_STYLE.md` §6):** No bug fix merges without a general test covering the full failure class, and no optimization/kernel/memory PR merges without passing its matching gate (`test_model_cuda_graph`, `racecheck.sh`, `check_spills.py --strict-hot`, `profile_mem.py`, and dual-GPU `sm_86`+`sm_89` canonical A/B renders).
- **Cold pre-code audit:** Read actual current code paths, defaults, and callers before editing — never trust stale summaries.
- **Production shapes & unhappy paths:** Register-audit and benchmark at full production shapes (`0` hot spills); test wide-dynamic-range / partial-warp inputs, corrupt caches, concurrent writers, live reloads, and unsupported-hardware errors from a clean build.
- **Apples-to-apples benchmarks only:** Identical task, inputs, resolution, frame count, attention/quant mode, cache state, and measured hardware — zero mixed workloads or unmeasured bars.

## Canonical Renders & MiniMax-H3 Prompt Gate

- **Zero-invention rule:** Never invent a prompt, seed, ref, or resolution for any health check, regression check, A/B benchmark, or showcase render. Always use an exact verbatim scene (ref + prompt + resolution + seed) from **[docs/calibration/canonical_scenes.md](docs/calibration/canonical_scenes.md)** (mirrored at [`sfumato-ai/tela-showcase/canonical`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/tree/main/canonical)).
- **Default showcase quant:** Pass both `--quant dit=int8 --quant text=int8` unless explicitly testing 4-bit quantization (omitting `text=int8` auto-picks INT4 when present on disk).
- **Mandatory speech & photorealism gate:** Wrap all spoken or sung lines verbatim inside `<d>[Language] ... </d>` with `(S1)` (e.g., `<d>[Italian] ...</d>`, `<d>[English] ...</d>`), use the 6-section H3 structure (`subject_definitions`, `summary`, `retention_analysis`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`), and keep photorealistic UGC flat/overcast daylight with deep front-camera focus (no golden-hour glow, shallow bokeh, or fake freckles).
- **Mandatory Watch-the-MP4 + Multi-Frame Face-Crop Gate:** **NEVER** evaluate, approve, or publish any video render from 5-frame PNG strips alone. Before declaring any video render `PASS` or publishing to `/gh-check`, PRs, or `README`, you **MUST**:
  1. **Watch the playable `.mp4` directly** (e.g., via `read_file`) to inspect real temporal motion, frame ordering, audio/lip-sync, and temporal artifacts.
  2. **Inspect 1:1 native face crops across early (`f0`), mid, and final frames**, explicitly checking for zombie/dead/smeared eyes, waxy/melted skin, floating head/body blobs, blocky mosaics, or speckle glitches.
  3. **HOLD and bisect on ANY defect:** If any defect appears in any frame, stop immediately and bisect against the baseline or PyTorch ground truth — never ship or polish over broken visuals.

- **Live Overview & Immediate Page-Push Rule:**
  - Whenever reporting status across multiple workstreams, start with one short **Live Overview Table** listing *only* currently open/active work (Item, Exact Config/Quant/Resolution, Current State, Next Step).
  - **Flush `/gh-check` continuously:** remove merged, closed, or superseded items immediately so the page only ever shows live open work.
  - **Golden Video Feature Verification Gate (1 s Fail-Fast → All 4 Canonical Videos):** When finishing any video feature or optimization:
    1. **1-second fail-fast smoke check first:** Render 1 second (`--frames 25`) on a canonical scene, inspect its `.mp4` + multi-frame face crops + stats against the existing cached INT8 baseline (reuse cached baselines on disk — do not re-render baselines that already exist), and **stop immediately** if anything explodes, drifts, washes out, or regresses.
    2. **Full 4-scene canonical showcase:** Only after the 1-second check passes cleanly, render **all 4 canonical video scenes** from `docs/calibration/canonical_scenes.md` (`Scene 1: 2 · crush`, `Scene 2: 3 · Night Car`, `Scene 3: La Dama Milan Café`, `Scene 4: Cara Bed Whisper`), pass the **Watch-the-MP4 + Multi-Frame Face-Crop Gate** on every render, and publish playable `.mp4`s directly onto `/gh-check`.
  - **Immediate Render Publish:** the moment any render finishes and passes the **Watch-the-MP4 + Multi-Frame Face-Crop Gate** (or 1:1 crop check for still images), publish it straight onto `/gh-check` (playable `.mp4` for videos, never static `.gif`) *before* replying.
