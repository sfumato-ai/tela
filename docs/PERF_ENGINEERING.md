# Performance Engineering & Observability

`tela` ships four lightweight tools so silent fusion fallbacks, GPU pipeline stalls, kernel bottlenecks, and host-RAM evictions never go unnoticed:

1. **Runtime `[tela:perf]` telemetry + NVTX3 ranges** — printed automatically on every render.
2. **Static `scripts/perf_lint.py`** — sub-second CI/local analyzer catching hot-path syncs, allocs, fallbacks, PDL races, and empty-vector traps.
3. **1-command `scripts/profile_nsys.sh`** — NVIDIA Nsight Systems timeline capture + plain-English summary tables.
4. **1-command `scripts/profile_ncu.sh`** — NVIDIA Nsight Compute single-pass kernel roofline & warp-stall table.

---

## 1. Runtime Fast-Path Telemetry (`[tela:perf]`)

Every generation run writes one structured summary line to `stderr` right after the render line:

```text
[tela:perf] qkv_chunk=OFF(rows<=32k) quant_norm=ON attn_gate=ON swiglu_quant=ON mlp_gate=ON cuda_graph=ON(nodes=412,replays=5) pdl=ON(launches=250) l2_pin=ON(48.0/72.0MiB) ref_cache=OFF text_evictions=1 heap_parks=0 streamed_blocks=0/50 overlap_encode=OFF enc=1.42s dit=0.85s vae=0.21s total=2.55s vram_plan=resident=50/50
[tela:perf:warn] text_evictions=1 (text_encoder evicted after encode_prompt)
```

### Fields

| Field | Meaning |
|---|---|
| `qkv_chunk`, `quant_norm`, `attn_gate`, `swiglu_quant`, `mlp_gate` | Status of the 5 DiT block fusions: `ON`, `OFF(<reason>)` (e.g. `user`, `branch_lora`, `ref_lora`, `bf16`, `mode`, `small_l2`, `group_rank`, `rows<=32k`), or `N/A`. |
| `cuda_graph` | CUDA Graph capture/replay status: `ON(nodes=<N>,replays=<M>)`, `ON(nodes=<N>,replays=<M>,partial=<reason>)`, `OFF(<reason>)` (e.g. `user`, `disabled`, `tokens_above_auto`, `streamed_branch`, `spark_reblock`, `capture_failed`, `not_applicable`), or `N/A`. |
| `pdl` | Programmatic Dependent Launch (PDL) status: `ON(launches=<N>)`, `OFF(<reason>)` (e.g. `sm<90`, `not_enabled`, `user`, `unsupported_driver`), or `N/A`. |
| `l2_pin` | L2 cache persistence pinning status: `ON(<MiB>/<l2_MiB>MiB)`, `OFF(<reason>)` (e.g. `small_l2`, `not_enabled`, `user`, `unsupported`, `not_applicable`), or `N/A`. |
| `ref_cache` | Reference token KV cache status: `ON(steps=<list>,ref=<pct>%)` or `OFF`. |
| `text_evictions` | Number of times `text_encoder` was evicted after `encode_prompt()` (`0` is ideal; `> 0` reloads 25.9 GB on repeat/CFG/windowed prompts). |
| `heap_parks` | Mid-render DiT weight evictions to host RAM (`0` is ideal; `> 0` triggers a multi-second D2H/H2D roundtrip). |
| `streamed_blocks` | DiT blocks streamed over PCIe per step (`0/50` = all 50 blocks resident in VRAM). |
| `overlap_encode` | `ON` when prompt encoding overlapped with Video/Audio VAE encoding on a separate CUDA stream. |
| `gpu_limit` | Active GPU duty-cycle ceiling percentage (printed when `< 100%`, e.g., `gpu_limit=60%`). |
| `enc`, `dit`, `vae`, `total` | Wall-clock stage durations in seconds (lower is better). |
| `vram_plan` | Active VRAM residency plan summary selected by the planner (omitted when unset). |

### Automatic `[tela:perf:warn]` Triggers

`tela` emits a `[tela:perf:warn]` line automatically whenever any of the following occur:

- Any DiT fusion (`qkv_chunk`, `quant_norm`, `attn_gate`, `swiglu_quant`, `mlp_gate`) unexpectedly drops to `OFF`.
- `cuda_graph` unexpectedly drops to `OFF` (or partially falls back via `cuda_graph=ON(partial=<reason>)`) for any reason other than `user`, `not_applicable`, `disabled`, `single_step`, `gpu_limit`, or `hessian_capture`.
- `pdl` is `OFF` on `sm >= 90` (any reason other than `sm<90` or `user`).
- `l2_pin` unexpectedly fails or stays disabled when hardware supports persisting L2 (`persistingL2CacheMaxSize > 0`; any reason other than `unsupported`, `small_l2`, `not_applicable`, or `user`).
- `text_evictions > 0`, `heap_parks > 0`, or any `perf::state().note(...)` fallback fires.

### Adding a New Fallback Hook

Include `"core/perf.h"` and add one line on the slow path (zero cost on the fast path; guard with `#ifndef TELA_W4A4_BUILDING_SHARED` inside files compiled into standalone `libtela_w4a4`):

```cpp
#include "core/perf.h"

perf::state().note("my_fallback_tag", "plain-English reason this slow path ran");
```

### NVTX3 Ranges

When `<nvtx3/nvToolsExt.h>` is present at build time (standard CUDA Toolkit, header-only), `perf::Range` automatically labels `encode`, `dit_step`, `attention`, `linear`, and `vae_decode` in Nsight Systems timelines with zero overhead when no profiler is attached.

---

## 2. Static Perf-Lint (`scripts/perf_lint.py`)

Stdlib-only Python static analyzer scanning `native/src/` and `native/apps/` in < 1 s with **zero file-level exemptions**.

```bash
# CI gate (default & --strict): fail (exit 1) on ANY unannotated violation
python3 scripts/perf_lint.py

# Full breakdown by rule and file (exits 0)
python3 scripts/perf_lint.py --report
```

### Rules Checked

- `device-sync`: `cudaDeviceSynchronize()` anywhere in `native/src/` or `native/apps/`.
- `hot-path-sync-alloc`: `cudaStreamSynchronize()`, `cudaMalloc()`, or `cudaFree()` in runtime hot-path directories (`models/`, `kernels/`, `lora/`, `plan/`, `nn/`).
- `hot-event-sync`: raw `cudaEventSynchronize()` or host-side value-member `.sync()` / `.sync_nothrow()` in `HOT_DIRS` (`models/`, `kernels/`, `lora/`, `plan/`, `nn/`) outside `__global__`/`__device__` bodies — route justified cold/staging barriers through `gpu::sync_*` / `gpu::drain_teardown` (`core/check.h` for stream overloads, `core/cuda_raii.h` for `Event` overloads) or annotate irreducible barriers with `// perf-lint-ok: <reason>`.
- `pdl-missing-wait`: `pdl_launch(kernel, ..., enable_pdl)` where `enable_pdl` is not literal `false`/`0` and the target `__global__` kernel (including transitive `__device__` helpers) never calls `pdl_wait()`, `pdl_wait_fenced()`, or `griddepcontrol.wait` — prevents `sm_90`/`sm_120` PDL read-before-write races.
- `uncached-lt-heuristic`: `cublasLtMatmulAlgoGetHeuristic()` outside `blas.cpp`.
- `hot-getenv`: uncached `std::getenv()` in kernel/model hot paths.
- `unbounded-pin`: `Pinned` / `cudaHostRegister` without a nearby `host_mem_available_bytes()` check.
- `silent-fusion-bypass` / `branch-fusion-fallback`: DiT fusion gates (`branch[i].empty()`, `can_swiglu`, `can_fuse_*`, `can_chunk_qkv`) missing telemetry or still bypassing fusions.
- `magic-eviction-heuristic` / `per-encode-eviction`: hardcoded frame thresholds (e.g. `guide_frames > 80`) and per-encode codec evictions (`codecs.cpp`).
- `unguarded-optional-data`: passing `.data()` of optional request vectors (`noise_video`, `clean_audio`, etc.) to `slice_*` / `memcpy` without checking `.empty()` / `.size()`.

### Annotating Justified Exceptions

Route routine cold-path downloads/barriers through `gpu::sync_download(stream)` (`core/check.h`) / `gpu::sync_download(event)` (`core/cuda_raii.h`) and refactor allocations to RAII `Arena`/`Bump`. Reserve `// perf-lint-ok: <reason>` strictly for irreducible raw barriers (e.g. VMM unmap teardown `cudaDeviceSynchronize()` or benchmark timing fences), inline on the same line or directly above it:

```cpp
gpu::sync_download(stream);  // routine cold-path host download (core/check.h; Event overload in core/cuda_raii.h)
CUDA_CHECK(cudaDeviceSynchronize());  // perf-lint-ok: VMM unmap teardown barrier before cuMemAddressFree
```

GitHub Actions runs `python3 scripts/perf_lint.py --strict` automatically on every PR touching `native/src/` or `native/apps/` via `.github/workflows/perf-lint.yml`.

---

## 3. 1-Command Nsight Systems Profiler (`scripts/profile_nsys.sh`)

Wraps any `tela` command with `nsys profile` (`--trace=cuda,nvtx,osrt --cuda-graph-trace=node --cuda-memory-usage=true`), prints summary tables for GPU kernels, H2D/D2H memory copy stalls, CUDA API calls, and NVTX stages, and runs an automatic **CUDA Graph & Sync Sanity Check**:

```bash
# Install Nsight Systems CLI on Debian/Ubuntu if not present
sudo apt install nsight-systems-cli

# Use an NVMe scratch dir (not RAM-backed /tmp on workstations) and a verbatim prompt from docs/calibration/canonical_scenes.md
# Profile a quick 1-step still
scripts/profile_nsys.sh -o <scratch>/tela_still -- \
  ./build/tela render --prompt @<canonical_prompt.txt> --frames 1 --steps 1 -o <scratch>/out.png

# Profile a video render
scripts/profile_nsys.sh -o <scratch>/tela_video -- \
  tela render --prompt @<canonical_prompt.txt> --frames 22 --steps 4 -o <scratch>/out.mp4
```

### Reading the Output

1. **`nvtx_sum`** — Wall time spent in `encode`, `dit_step`, `attention`, `linear`, and `vae_decode`. Look for unexpected gaps where `dit_step` is much larger than `attention + linear`.
2. **`cuda_gpu_kern_sum`** — Top GPU kernels by total time (`%`). Watch for naive/unfused fallback kernels (`small_gemm_bf16_kernel`, generic `quantize_act_*`) climbing into the top 10.
3. **`cuda_gpu_mem_time_sum`** — Host↔Device copy stalls (`HtoD`, `DtoH`). Unexpected large transfers point to block streaming, pageable RAM copies, or `heap_parks`.
4. **`cuda_api_sum`** — Host-side CUDA runtime API call counts and durations (`cudaGraphLaunch`, `cudaLaunchKernel`, `cudaLaunchKernelExC`, `cudaStreamSynchronize`, `cudaDeviceSynchronize`).
5. **CUDA Graph & Sync Sanity Check** — Concise post-summary block parsed from `cuda_api_sum` CSV reporting `cudaGraphLaunch` calls, eager `cudaLaunchKernel` / `cudaLaunchKernelExC` counts, and top sync calls (`cudaStreamSynchronize`, `cudaDeviceSynchronize`). Automatically flags when `cudaGraphLaunch == 0` while eager kernel launches dominate or when any `cudaDeviceSynchronize` stall occurs.
6. Open `<output>.nsys-rep` in the Nsight Systems GUI to inspect GPU idle bubbles and stream concurrency visually.

---

## 4. 1-Command Nsight Compute Kernel Profiler (`scripts/profile_ncu.sh`)

Wraps any GPU binary or benchmark with a single-pass `ncu` capture (`--target-processes all --graph-profiling node --replay-mode kernel` across 21 verified roofline, pipe-utilization, occupancy, register, and warp-stall metrics) and prints a plain-English summary table:

```bash
# Use an NVMe scratch dir (not RAM-backed /tmp on workstations)
# Profile a specific kernel regex inside a benchmark or render
scripts/profile_ncu.sh -o <scratch>/ncu_gemm -k "nvfp4_gemm|lora_down" -n 10 -s 2 -- \
  ./build/test_kernels_roofline --filter nvfp4

# Profile top kernels from a short render (use a verbatim prompt from docs/calibration/canonical_scenes.md)
scripts/profile_ncu.sh -o <scratch>/ncu_still -n 20 -- \
  ./build/tela render --prompt @<canonical_prompt.txt> --frames 1 --steps 1 -o <scratch>/out.png
```

### Reading the Output

The summary table reports `Kernel | Time(us) | SM% | DRAM% | L2% | L1% | TC% | FMA% | XU% | LSU% | Occ% | Regs | Top-2 Stalls | Bottleneck` (`MEM-BOUND` / `COMPUTE-BOUND` / `STALL-BOUND`):

- **`MEM-BOUND`** (`max(DRAM%, L2%, L1%, LSU%) >= 60%`): DRAM/cache/LSU bandwidth saturated — delete HBM traffic by fusing producer/consumer passes or tightening cache eviction policies.
- **`COMPUTE-BOUND`** (`max(SM%, TC%, FMA%, XU%) >= 60%`): Math/Tensor Core pipe saturated — look at `TC%` vs `FMA%`/`XU%` to verify math lives on Tensor Cores rather than scalar ALU/SFU.
- **`STALL-BOUND`**: Neither memory nor compute pipes are saturated — inspect **Top-2 Stalls** (`long_sb`, `short_sb`, `barrier`, `mio`, `lg`, `math_pipe`, `not_sel`) and `Occ%`/`Regs` to remove dependency chains, bank conflicts, or occupancy cliffs.
- If `/proc/driver/nvidia/params` reports `RmProfilingAdminOnly != 0` for non-root users, the script stops immediately with the exact `NVreg_RestrictProfilingToAdminUsers=0` modprobe fix.
