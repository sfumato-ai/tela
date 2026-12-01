# Tela C++20 / CUDA Coding Style

Tela is a pure C++20/CUDA inference engine (`core/`, `gpu/`, `layout/`, `kernels/`, `models/`, `plan/`, `engine/`, `lora/`).
This guide distills proven systems discipline from **TigerBeetle `TIGER_STYLE`** (explicit bounds, assertions, units), **Go / Rust / Abseil** (zero-stutter naming), and **FlashInfer / llama.cpp / vLLM** (RAII GPU resources, zero hot-loop stalls).

---

## 1. Architecture, Headers & Control Flow

- **Flat, data-oriented structs.** Prefer plain value structs (`gpu::Facts`, `Slot`, `DenseGemm`, `Bump`) over class hierarchies. Zero virtual dispatch or RTTI on inference paths.
- **No wrapper classes, no `utils/` dumps.** Put shared helpers in the owning module (`core/`, `kernels/attn/common/ptx.cuh`, `kernels/linear/int4_common.cuh`, `kernels/linear/blas.h`). Deduplicate before adding a second copy.
- **Keep `.h` NVCC-free.** Put host interfaces in `.h` (compiled by `g++`/`clang++`) and `__device__` / PTX templates in `.cuh` (included only by `.cu`).
- **Explicit bounds everywhere.** Every arena, ring, cache, and loop carries an explicit byte or count bound (`Bump::limit`, `slot_bytes`, `k_max_*`). Zero unbounded host or VRAM allocations inside render loops.
- **Short functions (~60 lines max).** Split by execution phase (validate → plan → launch), not arbitrary one-line wrappers.
- **Runtime hardware dispatch, device-only ISA guards.** Select kernels, tiles, and precision at runtime from `gpu::Facts` (`cc`, `sms`, `l2`, `smem`, `vram`, `has_fp8`) — never `#ifdef` per GPU model in host code. `#if __CUDA_ARCH__ >= 890` is allowed **only** inside low-level `.cu`/`.cuh` PTX/intrinsic leaves to gate instructions an older SM cannot assemble.

## 2. Naming, Types & Units (Zero Stutter)

- **Namespace = noun, function = 1–2 word verb.** Never repeat the module or type name, never use vague verbs (`put`, `place`, `do_work`), and never write opaque booleans (`fast_lagged`).
- **Avoid `std::` / C collisions.** Keep 1-word verbs as methods (`heap.trim()`, `ring.acquire()`) or sub-namespace-qualified calls (`lora::fold()`, `geometry::fit_mp()`). Never put bare `move`, `swap`, `copy`, `open`, `close`, or `free` in root namespace. `extern "C"` ABI symbols always keep the flat prefix (`tela_*` / `h3_*`).
- **Units last, descending significance (`TIGER_STYLE`).** Attach `_bytes`, `_ms`, `_rows`, `_elems`, `_mb` when units are non-obvious, qualifiers last (`vram_bytes_max`, `step_ms`, `slot_stride_bytes`, `workspace_bytes`).
- **Signed dims, 64-bit byte math.** Use `int` for tensor dimensions and loop indices (`rows`, `cols`, `heads`, `step`); promote to `std::size_t` before multiplying for byte offsets (`std::size_t(rows) * cols * sizeof(T)`) to prevent 32-bit overflow on high-MP / long-clip tensors.
- **Casing:** `PascalCase` types/enums, `snake_case` functions/variables/enum values, `member_` trailing underscore for private fields, `k_...` for `constexpr` constants.

```cpp
// BAD (real patterns to eliminate)
bool fast_lagged = false;                        // chunked.h: needs a comment to decode
Placement place(std::span<const Slot> slots);    // arena.h: vague verb in root namespace
void ResidencyManagerEnsureVramBudget(size_t s); // Java stutter + unitless `s`

// GOOD (zero stutter, explicit units, self-documenting)
bool reuse_kv_stats = false;
Placement arena::pack_slots(std::span<const Slot> slots, std::size_t align_bytes = 256);
void residency::ensure_vram(std::size_t need_bytes, cudaStream_t stream);
```

## 3. CUDA & Hot-Loop Discipline

- **RAII owns every GPU resource.** Use `Heap`, `Arena`, `Bump`, `Pinned`, `Ring`, or local RAII descriptor guards (`linear::Descs`) with deleted copy and explicit move. No paired raw `cudaMalloc` / `cudaFree` in engine or kernel code.
- **Zero stalls or allocations in hot loops.** Never call `cudaDeviceSynchronize`, `cudaMalloc`, `cudaFree`, `std::vector` reallocations, or uncached `cublasLtMatmulAlgoGetHeuristic` per block or per step. Pass non-owning views (`std::span<const T>`, raw pointers + counts).
- **Cache cuBLASLt plans.** Never recreate descriptors and re-query heuristics inside per-step GEMMs:
  ```cpp
  // BAD (kernels/linear/blas.cpp: re-runs heuristic on every GEMM call)
  cublasLtMatmulAlgoGetHeuristic(blas_handle(), d.op, d.w, d.x, d.y, d.y, d.pref, 1, &pick, &found);

  // GOOD (keyed cache by {m, n, k, dtype, bias, batches}; O(1) lookup on hot path)
  const BlasPlan& plan = blas_plan_cache().get_or_build(g);
  check_blas(cublasLtMatmul(blas_handle(), plan.op, &alpha, g.w, plan.w, g.x, plan.x,
                            &g.beta, g.y, plan.y, g.y, plan.y, &plan.algo, g.workspace, g.workspace_bytes, stream),
             "cublasLtMatmul");
  ```
- **Check every CUDA call and kernel launch.** Wrap CUDA runtime APIs in `CUDA_CHECK(...)` and cuBLASLt calls in `check_blas(...)`. After `<<<...>>>` launches, call `CUDA_CHECK(cudaGetLastError())` — it is asynchronous (zero GPU sync) and catches invalid grid/SMEM configs immediately. Never swallow `cudaGetLastError()`.
- **Explicit `// perf-lint-ok:` guards.** `perf_lint` enforces every rule strictly across `native/src/` and `native/apps/` with zero file-level exemptions (`native/tests/` and `tools/` are not scanned). Any unavoidable cold-path sync/alloc (VMM teardown, init, offline calibration) must either be refactored to RAII `Arena`/`Bump` or state why inline:
  ```cpp
  // BAD (core/heap.cu: unchecked sync, invisible to audit)
  cudaDeviceSynchronize();

  // GOOD (checked + auditable cold-path guard)
  CUDA_CHECK(cudaDeviceSynchronize());  // perf-lint-ok: cold VMM teardown before cuMemUnmap
  ```
- **Zero silent fallbacks — emit `[tela:perf]` once.** Every degraded path (VRAM staging skip, INT8 fallback on FP8 GPU, cuBLASLt fallback) must emit one structured `[tela:perf]` line stating reason and impact. Latch per render (`bool` flag) or per process (`std::call_once`) so inner loops never spam stderr:
  ```cpp
  // BAD (plan/cache.cu: silent OOM swallow)
  if (cudaMalloc(&dev_stage_, perm_bytes_) != cudaSuccess) {
    cudaGetLastError();
  }

  // GOOD (RAII buffer + latched telemetry)
  if (!try_alloc_stage(perm_bytes_)) {
    if (!logged_stage_oom_) {
      logged_stage_oom_ = true;
      log("[tela:perf]", "event=reblock_stage_fallback reason=vram_oom impact=direct_h2d");
    }
  }
  ```
- **Pack scratch with `Arena` + `Bump`, not raw `cudaMalloc` lists:**
  ```cpp
  // BAD (calibrate_int4.cu: 14 raw cudaMalloc calls + manual destructor frees)
  CUDA_CHECK(cudaMalloc(&d_r_, std::size_t(max_nk) * q_ * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_y_, std::size_t(max_n_) * q_ * sizeof(float)));

  // GOOD (single RAII Arena + Bump::over layout, zero leaks, exact peak bytes)
  Bump b = Bump::over(arena_.at(0), arena_.capacity());
  d_r_ = b.alloc<float>(std::size_t(max_nk) * q_);
  d_y_ = b.alloc<float>(std::size_t(max_n_) * q_);
  ```
- **Device kernel hygiene.** Mark non-aliasing pointers `__restrict__`, pass tile/head dims as `template <int ...>` constants, use vectorized loads (`float4`, `uint4`), and never use STL containers on device.

## 4. Safety, Assertions & Error Contract

- **Three-tier assertions (strict on host, zero overhead in release kernels):**
  1. **Compile-time (`static_assert`):** Struct sizes, alignments, tile divisibility, and warp counts — host and device.
  2. **Host boundaries (always on):** Check non-null pointers, positive dims, alignment, and non-overlapping workspaces *before* kernel launch (assert both expected positive range and negative boundary space). Costs nanoseconds on CPU, zero GPU registers.
  3. **Device hot loops:** **Zero** runtime `assert()` in Release `__global__`/`__device__` kernels (injects `__assertfail` branches, register spills, and occupancy drops). Gate device-side invariant traps strictly behind `#ifndef NDEBUG`.
- **Error propagation:**
  - Runtime / CUDA / I/O / invalid-input errors throw `std::runtime_error`; never throw from destructors (`noexcept`) or across `extern "C"`.
  - `engine/c_api.cpp::guarded` catches every exception at the C ABI boundary and populates `h3_error()` / `tela_error()`.
  - Corrupted internal engine invariants fail fast immediately — never proceed with dangling or overlapping device memory.
- **Test oracle discipline:** Derive numeric tolerances from measured FP64/FP32 oracles (never loosen bars to pass), and prove every new test once by breaking the code it guards.

## 5. Comments & Pre-Merge Unslop

- **Delete every comment that restates C++ or drifts from code.** Names and types explain *what*.
- **Keep ONLY three categories of comments (1–3 lines, verified against the code below):**
  1. **Mandatory hardware / PTX / compiler invariants:** Every `asm volatile`, MMA fragment lane map (`m16n8k32`/`m16n8k64`), SMEM bank-conflict swizzle, and `cp.async` pipeline depth **must** state the invariant and what breaks if removed:
     ```cpp
     // KEEP (int4_gemm.cu: verified ptxas spill barrier)
     // Zero-instruction dependency stops ptxas hoisting all 4 ni2 fb[4][4] sets (0 spills).
     asm volatile("" : "+r"(br) : "r"(dep));

     // KEEP (attn/common/ptx.cuh: MMA m16n8k32 fragment layout)
     // d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a[0..3] = 4x s8x4.
     asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 ...");
     ```
  2. **Non-obvious math or model contracts:** e.g., ComfyUI BF16 LoRA rounding order, cuBLASLt column-major transpose identity, or `17n + 5` latent frame stride.
  3. **Lint guards:** `// perf-lint-ok: <reason>`.
- **Pre-merge `unslop` checklist:** Before merging, audit your diff for: (1) stale/restating comments, (2) vague or stuttering names, (3) unchecked CUDA/cuBLAS calls or unguarded sync/allocs, (4) silent fallbacks missing `[tela:perf]`, (5) duplicated kernel/host boilerplate, and (6) net LOC reduction where possible.
