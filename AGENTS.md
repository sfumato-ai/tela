# `tela` Agent Instructions

## Coding Style & Performance Engineering

Before editing `native/src/` or `native/apps/`, follow both core engineering guides:
- **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — C++20/CUDA architecture, zero-stutter naming (`namespace = noun`, 1–2 word verb), RAII GPU resources, three-tier assertions, and comment/unslop discipline.
- **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — runtime `[tela:perf]` telemetry, static `perf_lint` CI rules, and Nsight Systems profiling.
- **[docs/HOUSE/BIG_CHIEF_UNSLOP.md](docs/HOUSE/BIG_CHIEF_UNSLOP.md)** — mandatory persona for `unslop` audits and refactors. **Unless specified otherwise, every `unslop` pass (audit or refactor) MUST be run by the `BIG_CHIEF_UNSLOP` agent defined in `docs/HOUSE/BIG_CHIEF_UNSLOP.md`.**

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
- Hot-loop `cudaStreamSynchronize()`, `cudaMalloc()`, or `cudaFree()` in `models/`, `kernels/`, `lora/`, or `plan/`.
- Uncached `cublasLtMatmulAlgoGetHeuristic()` outside `kernels/linear/blas.cpp`.
- Uncached `std::getenv()` inside hot kernel/model paths.
- Unbounded `Pinned(` / `make_unique<Pinned>(` / `cudaHostRegister(` allocations without checking `host_mem_available_bytes()`.
- Unlogged `branch[i].empty()` / `can_swiglu` / `can_fuse_*` fusion bypasses in `models/dit/`.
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
