# Contributing to Tela

Thank you for your interest in contributing to **Tela**!

## Read First (Humans & AI Agents)

Before writing or reviewing a single line of code, **both human contributors and AI coding agents** must read:
1. **[docs/CODING_STYLE.md](docs/CODING_STYLE.md)** — the single source of truth for C++20/CUDA architecture, structural Code Judo (`< 1,000`-line soft ceiling, zero scattered `if`s, explicit typed boundaries, canonical helper reuse, atomic plan-then-commit updates), zero-stutter naming, RAII, comments, and Windows invariants.
2. **[docs/PERF_ENGINEERING.md](docs/PERF_ENGINEERING.md)** — required for any kernel, memory, or performance change (`[tela:perf]` telemetry, `perf_lint.py`, Nsight Systems profiling).
3. **[AGENTS.md](AGENTS.md)** — repository agent rules, House personas, and canonical benchmark assets.

## Contributor License Agreement (CLA)

Because Tela is dual-licensed under the **Business Source License 1.1** ([LICENSE](LICENSE)) and paid Commercial Licenses, all external contributors must sign the [Sfumato AI (ScrapeGraphAI Inc.) Contributor License Agreement](CLA.md) before their pull request can be merged.

When you open a pull request, the CLA Assistant bot will comment automatically. To sign, simply reply on the PR with:

```text
I have read the CLA Document and I hereby sign the CLA
```

You only need to sign once; the CLA covers present and future contributions across `sfumato-ai` repositories, and signing on one PR automatically rechecks any other open PRs you have in this repository.

## Building from Source & Pre-PR Gates

Run all applicable repo-local gates before opening a PR:

```bash
# 1. Static coding-style and performance linters (must exit 0 with 0 issues)
python3 scripts/style_scan.py . --include-tests --strict
python3 scripts/perf_lint.py --strict

# 2. Configure, build Release, and run CPU unit + concurrency tests
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DH3_TESTS=ON
cmake --build build --parallel
ctest --test-dir build -L cpu --output-on-failure

# 3. GPU test tiers & memory check (for CUDA / precision / pipeline changes)
ctest --test-dir build -L l0 --output-on-failure
compute-sanitizer --tool memcheck --leak-check full ./build/test_nn_primitives

# 4. Register-spill gate (mandatory for any .cu / .cuh kernel change)
python3 scripts/check_spills.py build --strict-hot

# 5. Optional: CodecOPSD codec gazer (patched LGPL-2.1+ FFmpeg 5.1 for --ref-tokens codec)
scripts/build_codec_gazer.sh "$HOME/.cache/tela/codec_gazer"
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DH3_CODEC_GAZER_ROOT="$HOME/.cache/tela/codec_gazer"
H3_REQUIRE_CODEC_GAZER=1 ctest --test-dir build -L cpu --output-on-failure
```

- **`BIG_CHIEF_UNSLOP` audit:** Run [BIG_CHIEF_UNSLOP](docs/HOUSE/BIG_CHIEF_UNSLOP.md) against [docs/CODING_STYLE.md](docs/CODING_STYLE.md) on big, architectural, multi-file, or external PRs (small `< 250`-line PRs are covered by automated CI above).
- **Architectural specs and multi-file PRs:** Review with the 3 House Code Auditors: [Simplicity](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md), [Maintainability](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md), and [Extensibility](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md).

## Writing Model-Agnostic Features (Where Code Goes)

`tela` is a multi-model engine; never hardcode a general capability inside `models/h3/` when other model families can share its core. Place code in the layer that owns the concept (see [docs/CODING_STYLE.md](docs/CODING_STYLE.md) §2 for the full dependency graph):

| Directory | Owns | Boundary Rule |
| :--- | :--- | :--- |
| `native/src/core/` | OS quarantine, CUDA RAII, allocators (`Arena`/`Bump`/`Heap`/`Ring`), `Safetensors`, `Perf` | Zero ML or tensor concepts. |
| `native/src/kernels/` | Hand-tuned CUDA/PTX math primitives | Never includes `nn/` or `models/`. |
| `native/src/lora/` | LoRA factor math & `:branch` fusion kernels | Zero hardcoded model dimensions. |
| `native/src/models/common/` | Model-agnostic runtime (samplers, CUDA graph cache, quantizer, tokenizer, VRAM/fit planners, shared feature math & loaders) | Never includes `models/<family>/`. |
| `native/src/engine/` | Family-agnostic runtime facade (`ModelSpec`, `Pipeline`, `Options`, C ABI, media/inpaint) | Only `engine/registry.cpp` includes `models/<family>/`. |
| `native/src/models/<family>/` | Self-contained per-family architecture, config, options, prompt format, and thin feature adapters | Family-only wiring (e.g., `models/h3/`, `models/seedvr2/`, `models/relayvsr/`). |
| `native/apps/tela/` | Thin CLI & HTTP server (`render`, `serve`, `quantize`) | Zero `models/<family>/` includes; passes plain value structs / C ABI into `engine/`. |

**Checklist for adding a cross-model capability** (steering/dials, LoRA, ControlNet, caching, samplers, token/spectral acceleration):
1. **Shared core first:** Put the math, kernels, and file/config loader in `native/src/models/common/`, `native/src/kernels/`, or `native/src/lora/` parameterized by explicit dimensions — never hardcoded H3 constants.
2. **Capability flag on `ModelSpec`:** Expose a narrow boolean in `native/src/engine/pipeline.h` (e.g., `supports_controlnet`, `supports_dials`), defaulting to `false`, and opt in per family.
3. **Fail fast upfront:** Check `ModelSpec` before loading weights and throw a clear `std::runtime_error` when an unsupported model receives the option — never silently ignore flags.
4. **Tiny per-family adapter:** Keep `native/src/models/<family>/` limited to checkpoint-specific hook points, tensor names, and layout bindings.
5. **Model-agnostic CPU unit test:** Add a `-L cpu` test in `native/tests/` exercising the shared core with a synthetic or second schema so it passes without H3 weights or GPU assumptions.

## Required PR Shape

Every pull request must include three sections:

1. **Summary & linked issue:** State what changed, why, and link the tracking issue (`Fixes #...` or `Refs #...`).
2. **Reproducible CLI command & parameters:** Paste the exact `tela render` or `tela serve` command, including `--checkpoint`, `--quant`, `--lora`, `--size`, `--frames`, `--seed`, and GPU model.
3. **Apples-to-apples proof:** Compare Before vs After using identical seed, size, frames, quant mode, and GPU.
   - **Visual or feature PRs:** Attach Before vs After renders (image, GIF, or MP4) and a timing table with `Total`, `DiT`, `Encode`, and `Decode`.
   - **Kernel or precision PRs:** Include an L0 GPU numerical parity table (`rel_l2`, max abs error, cosine similarity, or PSNR) alongside wall-time and VRAM numbers.

Example PR body:

````markdown
## Summary
Fixes #123. Fuse final FC1 Kronecker update into SwiGLU to remove one intermediate buffer pass.

## Reproducible CLI & Parameters
GPU: RTX 4090 (24 GB)

```bash
tela render \
  --checkpoint minimax-h3-ref2va-int4.safetensors --quant dit=w4a8 --quant vae-video-dec=int8 \
  --lora adapter_lokr.safetensors:1.0:branch \
  --ref sheet.png:0.92mp --ref guide.mp4 --size 736x1024 --frames 73 --seed 1489 \
  --prompt @prompt.txt -o out.mp4
```

## Before vs After Proof
| Metric | Before (`main`) | After (PR) | Delta |
|---|---:|---:|---:|
| Total | 24.8 s | 22.1 s | -10.9% |
| DiT | 19.4 s | 16.7 s | -13.9% |
| Encode | 2.1 s | 2.1 s | 0.0% |
| Decode | 3.3 s | 3.3 s | 0.0% |

(Attach Before vs After MP4/GIF renders here, or an L0 GPU parity table for kernel PRs.)
````

## Third-Party Dependencies

Do not statically link GPL/LGPL code or vendor non-commercial code. Any new third-party dependency must be permissively licensed (MIT, BSD, or Apache-2.0) and documented in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
