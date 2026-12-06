# `tela` Agent Instructions

## Coding Style & Performance Engineering

Before editing `native/src/` or `native/apps/`, follow both core engineering guides:
- **[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)** — five-layer architecture, adding a new model under `models/<family>/`, and build/test/sanitizer commands.
- **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — C++20/CUDA architecture, zero-stutter naming (`namespace = noun`, 1–2 word verb), RAII GPU resources, three-tier assertions, and comment/unslop discipline.
- **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — runtime `[tela:perf]` telemetry, static `perf_lint` CI rules, and Nsight Systems profiling.
- **[docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md](docs/HOUSE/FUCKING_BIG_DICK_BUILDER.md)** — first-try implementation standard for all production C++20/CUDA work (rewrite never wrap, one parameterized engine, PyTorch clarity + silicon speed, style hygiene from line 1, hostile self-review).
- **[docs/HOUSE/BIG_CHIEF_UNSLOP.md](docs/HOUSE/BIG_CHIEF_UNSLOP.md)** — mandatory persona for `unslop` audits and refactors. **Unless specified otherwise, every `unslop` pass (audit or refactor) MUST be run by the `BIG_CHIEF_UNSLOP` agent defined in `docs/HOUSE/BIG_CHIEF_UNSLOP.md`.**
- **[docs/HOUSE/GENERAL_OF_PRS.md](docs/HOUSE/GENERAL_OF_PRS.md)** — mandatory persona for PR reviews (verifies real problem/value, hunts code debt and `if/else` sprawl, scores `0–10`, and proposes a cleaner `CODING_STYLE.md` design for any PR below `9.0`).

## Canonical `native/src/` Layout

Keep the five-layer dependency DAG strictly acyclic (`core/ -> kernels/ -> lora/ -> nn/ -> models/{common,<family>}/ -> engine/`):

```text
native/src/
├── core/              # OS, GPU RAII, Arena/Bump/Heap/Ring, Safetensors, PinnedUploader
├── layout/            # Token layouts and regrouping
├── kernels/           # Hand-tuned CUDA/PTX kernels (linear/, flash/, attn/, norm/, conv/, embed/)
├── gpu/               # Hardware facts and precision/path selection
├── plan/              # Attention/reuse scheduling and Spark reblock cache
├── lora/              # LoRA folding and :branch fusion kernels
├── nn/                # One primitive per file pair (tensor.h, ctx.h, norm, linear, mlp, flash.h)
├── models/
│   ├── common/        # 100% model-agnostic runtime (graph, sampler, quantize, hessian, tokenizer, fit, tile, resample)
│   ├── h3/            # MiniMax-H3 family (dit*, dwd_head, video_vae*, image_vae, audio_vae*, kernels/)
│   └── qwen3vl/       # Qwen3-VL 32B family (qwen3vl*, kernels/)
└── engine/            # Pipeline, codecs, CLI options, cache, and C ABI
```

## Performance Engineering & Verification Tools

Every PR touching `native/src/` or `native/apps/` must verify runtime telemetry and pass static perf-lint.

### 1. Static Perf-Lint (`scripts/perf_lint.py`)

```bash
# CI gate (default & --strict) — fails (exit 1) on ANY unannotated violation (zero exemptions)
python3 scripts/perf_lint.py

# Full breakdown by rule and file (exits 0)
python3 scripts/perf_lint.py --report
```

**Red flags (blocked unless refactored or justified inline with `// perf-lint-ok: <reason>`):**
- `cudaDeviceSynchronize()` anywhere in `native/src/` or `native/apps/`.
- Hot-loop `cudaStreamSynchronize()`, `cudaMalloc()`, or `cudaFree()` in `models/`, `kernels/`, `lora/`, `plan/`, or `nn/`.
- Uncached `cublasLtMatmulAlgoGetHeuristic()` outside `kernels/linear/blas.cpp`.
- Uncached `std::getenv()` inside hot kernel/model paths.
- Unbounded `Pinned(` / `make_unique<Pinned>(` / `cudaHostRegister(` allocations without checking `host_mem_available_bytes()`.
- Unlogged `branch[i].empty()` / `can_swiglu` / `can_fuse_*` fusion bypasses in `models/h3/dit*`, `models/common/`, or `nn/`.
- Hardcoded magic eviction thresholds (e.g. `guide_frames > 80`) or per-encode codec evictions (`codecs.cpp`).
- Unguarded optional-vector `.data()` reads (`base.noise_video.data()`, `base.clean_audio.data()`, etc.) without `.empty()`/`.size()` checks.

### 2. Runtime Fast-Path Telemetry (`[tela:perf]`)

Printed automatically to `stderr` at the end of every `tela render` run:

```text
[tela:perf] qkv_chunk=OFF(rows<=32k) quant_norm=ON attn_gate=ON swiglu_quant=ON mlp_gate=ON cuda_graph=OFF(disabled) text_evictions=0 heap_parks=0 streamed_blocks=0/50 overlap_encode=ON enc=1.42s dit=0.85s vae=0.21s total=2.55s
```

**Red flags to investigate immediately:**
- Any fusion (`qkv_chunk`, `quant_norm`, `attn_gate`, `swiglu_quant`, `mlp_gate`) showing `OFF(<reason>)` unexpectedly (especially `branch_lora`, `group_rank`, `mode`, `ref_lora`).
- `cuda_graph=OFF(capture_failed)` when `--cuda-graph on` or `--cuda-graph auto` is enabled on a static-shape workload.
- `text_evictions > 0` (25.9 GB text encoder evicted after `encode_prompt`, causing cold reloads on CFG/multi-beat prompts).
- `heap_parks > 0` (mid-render DiT weight eviction to host RAM).
- `streamed_blocks > 0/50` on a GPU where the model should fit resident.
- Any `[tela:perf:warn]` line (including `perf::state().note(...)` fallback alerts such as `w4a8_unfused_quant`, `lora_scalar_gemm`, or `text_pageable`).

### 3. 1-Command Nsight Systems Profiler (`scripts/profile_nsys.sh`)

```bash
./scripts/profile_nsys.sh -o /tmp/tela_profile -- \
  ./build/tela render --prompt "a red apple on a wooden table" --frames 1 --steps 1 -o /tmp/out.png
```

**Red flags in `nsys stats` / GUI timeline:**
- GPU idle gaps **> 50 ms** between kernels (CPU sync stalls, pageable H2D/D2H transfers, or `cudaStreamSynchronize` barriers).
- `nvtx_sum`: `dit_step` significantly larger than `attention + linear`, or unexpected spikes in `encode` / `vae_decode`.
- `cuda_gpu_kern_sum`: naive/unfused fallback kernels (`small_gemm_bf16_kernel`, generic `quantize_act_*`) appearing near the top.
- `cuda_gpu_mem_time_sum`: large unexpected `Host-to-Device` or `Device-to-Host` copy stalls during DiT steps.

## Pre-Code & Test Discipline

- **Cold pre-code audit:** Before implementing or tuning a subsystem, inspect its actual current code paths, default values, metadata, and callers from a clean read rather than trusting prior summaries.
- **Production shapes, not toy sizes:** Benchmark and register-audit every kernel at full production tensor shapes, batch/token lengths, and target architectures (`ptxas -v` zero spills), never extrapolating solely from small unit-test shapes.
- **Wide dynamic-range test data & zero untested knobs:** Exercise quantization, math, and calibration code on heavy-tailed, wide-dynamic-range, rank-deficient, and partial-warp inputs; every user-visible option or default must be covered by an automated test and verified end-to-end.
- **Test failure, cache, and reload paths:** Explicitly test missing/unreadable files, corrupt or stale cache entries, concurrent writers, live option reloads, and unsupported-hardware skip/error paths rather than only the happy path.
- **Clean-checkout reproducibility:** Verify builds, linters, tests, and CLI workflows from a clean build tree with no hidden local scripts, private machine paths, or stale build artifacts.

## Apples-to-Apples Benchmarks

- Every benchmark or comparison MUST be strictly apples-to-apples (identical task, inputs, resolution, frame count, attention/quant mode, and measured hardware — zero mixed workloads, zero unmeasured bars).

## Canonical Showcase & Benchmark Assets (Never Invent Random Scenes)

Do **not** invent one-off random prompts or subjects (random clockmakers, random cyberpunk alleys, random mugs) for A/B benchmarks, visual parity checks, or README showcases when a canonical `tela` README asset fits. Reusing the same canonical subjects makes visual regressions immediately obvious side-by-side.

**Single source of truth for locked prompts, seeds, HF URLs, and local paths:** **[docs/calibration/canonical_scenes.md](docs/calibration/canonical_scenes.md)**.

- **Primary Ref2VA Benchmarks (`2 · crush` & `3 · Night Car`):** Always use **La Dama** (`dama_sheet_dressed_2x.png`) with `guide-crush-3s.mp4` (`seed 1489`, `73 f`) and `drive-car-night-3s.mp4` (`seed 1490`, `73 f`) using the exact verbatim prompts in `docs/calibration/canonical_scenes.md`.
- **RefMod / Storyboard / Inpainting / FaceFix / Long Talking-Head:** Use **La Dama** (`dama_sheet_dressed_2x.png`, `dama_4mp_milan_cafe.png`, `~/.tela/models/refmods/la_dama_1mp.safetensors`) paired with `dama_cafe_1mp_base.mp4` or `dama_bridge_source_90f.mp4`.
- **H3-Image Stills:** Use **La Dama Milan Café** (`dama_4mp_milan_cafe.png`) or **Cara** (`cara-face.png` / README Section 2 stills).
- **Viggle Remake:** Use the official author clips (`pineapple_source_226f.mp4`, `edit_turbines_source_226f.mp4`) or **La Dama · Brooklyn Bridge** (`dama_bridge_source_90f.mp4`).
- **T2V / FL2VA:** Reuse the canonical prompts in `docs/calibration/video_audio_prompts.txt`, `docs/calibration/image_prompts.txt`, or `README.md` (and match `1.0 MP` resolution whenever showcasing video quality).
