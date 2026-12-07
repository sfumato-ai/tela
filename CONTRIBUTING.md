# Contributing to Tela

Thank you for your interest in contributing to **Tela**!

## Contributor License Agreement (CLA)

Because Tela is dual-licensed under the **Business Source License 1.1** ([LICENSE](LICENSE)) and paid Commercial Licenses, all external contributors must sign the [Sfumato AI (ScrapeGraphAI Inc.) Contributor License Agreement](CLA.md) before their pull request can be merged.

When you open a pull request, the CLA Assistant bot will comment automatically. To sign, simply reply on the PR with:

```text
I have read the CLA Document and I hereby sign the CLA
```

You only need to sign once; the CLA covers present and future contributions across `sfumato-ai` repositories, and signing on one PR automatically rechecks any other open PRs you have in this repository.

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

## Pre-PR Gates & `BIG_CHIEF_UNSLOP`

Run all applicable gates before opening a PR:

```bash
# 1. Static performance and coding-style linters (must report 0 issues)
python3 scripts/perf_lint.py --strict
python3 scripts/style_scan.py . --strict

# 2. Build and run CPU unit tests
cmake -S native -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DH3_TESTS=ON
cmake --build build --parallel
ctest --test-dir build -L cpu --output-on-failure

# 3. Register-spill gate (mandatory for any .cu / .cuh kernel change)
python3 scripts/check_spills.py build --strict-hot
```

- **GPU tests:** Run the relevant L0 GPU tests in `ctest --test-dir build` for any CUDA or precision change.
- **`BIG_CHIEF_UNSLOP` audit:** Run [BIG_CHIEF_UNSLOP](docs/HOUSE/BIG_CHIEF_UNSLOP.md) against [docs/CODING_STYLE.md](docs/CODING_STYLE.md) before opening your PR. Verify zero prose or stale comments, crisp zero-stutter names, zero dead wrappers or copy-pasted boilerplate, and a clean git file tree.
- **Architectural specs and multi-file PRs:** Review with the three House Code Auditors:
  - [AUDITOR_CODE_SIMPLICITY.md](docs/HOUSE/AUDITOR_CODE_SIMPLICITY.md)
  - [AUDITOR_CODE_MAINTAINABILITY.md](docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md)
  - [AUDITOR_CODE_EXTENSIBILITY.md](docs/HOUSE/AUDITOR_CODE_EXTENSIBILITY.md)
- **Engine guidelines:** Read [AGENTS.md](AGENTS.md) before modifying core kernels or engine pipelines.

## Third-Party Dependencies

Do not statically link GPL/LGPL code or vendor non-commercial code. Any new third-party dependency must be permissively licensed (MIT, BSD, or Apache-2.0) and documented in [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).
