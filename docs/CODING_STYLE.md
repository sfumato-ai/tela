# Tela C++20 / CUDA Coding Style

Tela is a pure C++20/CUDA inference engine (`core/`, `kernels/`, `gpu/`, `plan/`, `lora/`, `nn/`, `models/`, `engine/`) with a thin subcommand CLI (`apps/tela/`).
This guide distills proven systems discipline from **TigerBeetle `TIGER_STYLE`** (explicit bounds, assertions, units), **Go / Rust / Abseil** (zero-stutter naming), and **FlashInfer / llama.cpp / vLLM** (RAII GPU resources, zero hot-loop stalls).

---

## 1. Architecture & File Layout

**Acyclic five-layer dependency graph (`native/src/`):**

```text
core/ -> kernels/ -> lora/ -> nn/ -> models/{common,<family>}/ -> engine/ -> apps/tela/
  |         |                  ^
  +-> plan/ -------------------+ (via models/common)
  +-> gpu/ --------------------+
```

- **Strict layer boundaries:**
  1. `core/` — OS, GPU RAII (`cuda_raii.h`, `PinnedUploader`), `Arena`, `Bump`, `Heap`, `Ring`, `Safetensors`, `Perf`. Zero ML or tensor concepts.
  2. `kernels/` — Hand-tuned CUDA/PTX primitives (`linear/`, `flash/`, `attn/`, `norm/`, `conv/`, `embed/`). Never includes `nn/` or `models/`.
  3. `lora/` — LoRA factor math and `:branch` fusion kernels. Never hardcodes model dimensions.
  4. `nn/` — Model-agnostic PyTorch-style building blocks. **One primitive per file pair** (`tensor.h`, `ctx.h`, `norm.{h,cpp}`, `linear.{h,cpp}`, `mlp.{h,cpp}`, `flash.h`) — never dump primitives into a kitchen-sink `nn.cpp`. Keep headers NVCC-free and zero-`virtual`.
  5. `models/` (**Rule of Two:** code used by 1 model lives inside `models/<family>/`; once 2+ models need it, promote it to `models/common/` or a shared encoder folder `models/<encoder>/`):
     - `models/common/` — Shared, 100% model-agnostic runtime (`graph`, `sampler`, `quantize`, `hessian`, `tokenizer` with `Tokenizer::special_id()`, `fit`, `tile`, `resample`). **Never** includes `models/<family>/`.
     - `models/<encoder>/` — Shared encoders reused across families (e.g. `models/qwen3vl/` with `Config::load(const Safetensors&)` deriving layer counts, dims, and prefixes directly from the checkpoint).
     - `models/<family>/` — **One self-contained folder per model family, one file per component** (`models/h3/{pipeline,options,prompt_format,layout,dit,dwd_head,video_vae,image_vae,audio_vae,refmod,refmod_build}.cpp`). Family-specific `.cu`/`.cuh` kernels live inside `models/<family>/kernels/`.
  6. `engine/` — Family-agnostic runtime facade: `pipeline.h` (`Family`, `Pipeline`, `ModelSpec`), `options.{h,cpp}` (shared `engine::Options` base + flat config structs like `RefModBuild`), `c_api.cpp`, `media.{h,cpp}`, `inpaint.{h,cpp}`, `banner.{h,cpp}`. **Only `engine/registry.cpp` includes `models/<family>/` headers.** **Zero `argc`/`argv` parsing anywhere in `native/src/`.**
  7. `apps/tela/` — Thin CLI & warm HTTP server, **one file per subcommand** (`main.cpp` dispatcher, `render.cpp`, `quantize.cpp`, `refmod.cpp`, `serve.{h,cpp}`, `doctor.h`, `preview.{h,cpp}`, `output_name.h`, `cli.h`). Zero `models/<family>/` includes; passes plain value structs or C ABI options into `engine/`.
- **Single source of truth for model definitions — zero hardcoded dimensions:**
  - Every model family owns ONE config header (`models/<family>/config.h`) or `Config::load(const Safetensors&)` probe (like `qwen3vl::Config::load`) as its single source of truth for layer counts, dims, heads, channels, and defaults.
  - Family-specific options live in `models/<family>/options.{h,cpp}` extending `engine::Options` via `extra`; prompt templates live in per-family `models/<family>/prompt_format.{h,cpp}` calling `Tokenizer::special_id()`.
  - Shared layers (`core/`, `kernels/`, `nn/`, `lora/`, `plan/`, `models/common/`, `engine/`, `apps/tela/`) NEVER hardcode model dimensions or include a family's config — pass dims via small value structs or explicit parameters (`heads`, `blocks`, `Dims`), query `ModelSpec`, and derive byte budgets from `Placer` / `nn::Ctx::measure()` / `Slots` instead of magic byte literals.
  ```cpp
  // BAD (real violations: model dimensions leaked into shared layers & magic byte literals)
  // core/config.h:          constexpr int block_count = 50, hidden = 5376;
  // plan/make.cpp:          begin_block(int heads, ...) { ... model::heads ... }
  // lora/ref_branch.h:      constexpr int k_ffn = model::ffn;
  // models/common/hessian.h: constexpr int k_max_dim = 14336;
  // apps/tela/doctor.h:     constexpr int64_t block_bytes = 212ll * mib; // 50 blocks hardcoded
  // models/qwen3vl/qwen3vl.cpp: constexpr size_t k_w4_layer_slot_bytes = 274600000ULL;

  // GOOD (single source of truth via Config::load / dit.h, ModelSpec, explicit dims, dry-run bytes)
  // models/h3/dit.h:        inline constexpr plan::ModelDims k_plan_dims{block_count, heads, head_dim, hidden};
  // models/qwen3vl/:        Config cfg = Config::load(st); // shapes probed from safetensors
  // plan/make.cpp:          begin_block(int heads, ...) { ... heads ... }
  // lora/ref_branch.h:      struct Dims { int hidden, ffn; }; // passed by caller
  // models/common/hessian.h: size buffers from layer.cols at init (no hardcoded k_max_dim)
  // models/qwen3vl/:        const std::size_t slot_bytes = layer_slot_bytes(precision, cfg); // dry Placer walk
  ```
- **Explicit per-model CMake targets:** List sources explicitly for `h3_nn`, `h3_common`, and each model target (`h3_dit`, `h3_video_vae`, `h3_audio_vae`, `h3_qwen3vl`) — zero `GLOB_RECURSE` on `models/`. Keep standalone `tela_w4a4` isolated.
- **Move-only RAII, `nn::Ctx`, and convergent state mutators:**
  - Every GPU/host resource (`gpu::Stream`, `gpu::Event`, `gpu::DeviceGuard`, `Ring::Guard`, `Ring::DualGuard`, `Heap`, `Arena`, `Pinned`) is move-only (`= delete` copy) with `noexcept` teardown. Use `Ring::lease_pair(p0, p1)` (`DualGuard`) whenever two ring pieces are live simultaneously so destruction and partial-failure rollback stay strictly FIFO.
  - Size every scratch arena through `nn::Ctx::measure()` and execute through `nn::Ctx::over(ptr, bytes, stream)` with scoped `c.scope()` lifetimes. Never pass a fake 0-byte `Ctx::over(ptr, 0, stream)` or leave legacy raw scratch structs behind.
  - Memory and residency mutators must be **bidirectional and convergent** (`Heap::pin_host_tail(from_bytes)`, `set_vram_budget(bytes)`), handling grow, shrink, and reset cleanly — never one-way `shrink_X()` hacks.
  - **Single-source VRAM planning (`models/common/vram.{h,cpp}`):** Route every stage's VRAM budget and residency selection through `vram::usable_bytes()`, `vram::fit_resident()`, and `vram::pick()`. Keep `vram::` 100% model-agnostic (zero H3/Qwen/VAE fields or callbacks); models supply candidate `vram::Option` structs and stay responsible for applying the picked mode.
  - **Complete CUDA Graph keys (`GraphKey` / `WarmShapeKey`):** Every execution-mode knob that changes kernel launch topology or tensor shapes (`device`, `qkv_chunk`, `head_groups`, `swiglu_chunk`, precision) MUST be a member of both `GraphKey` and `WarmShapeKey`, and any residency/shape transition must clear `graph_cache`.

## 2. Structs, Headers & Control Flow

- **Flat, data-oriented structs.** Prefer plain value structs (`gpu::Facts`, `Slot`, `DenseGemm`, `Bump`) over class hierarchies. Zero virtual dispatch or RTTI on inference paths.
- **The 3-Question Wrapper Bar (no `utils/` dumps).** A wrapper earns its existence **only** if it does at least one of:
  1. **Enforces a resource lifetime or invariant (RAII):** `DeviceBuf`, `PinnedUploader`, `Bump` — move/destructor semantics make leaks, dangling host buffers, or out-of-bounds writes impossible.
  2. **Isolates a hard OS / ABI / compiler boundary:** `os::Process` (Win32 vs POSIX), `extern "C"` C ABI, or an NVCC-free `.h` bridging an NVCC-only `.cu` (`l2.{h,cu}`).
  3. **Consolidates duplicated invariants into a narrower, safer contract:** e.g. `ptx::rescale_o16` collapsing five error-prone MMA quad-overflow sites into one verified primitive.
  - **Kill on sight:** 1-line pass-through forwarders (`spark::rescale_o16` calling `ptx::rescale_o16`), speculative virtual hierarchies (`IHeadAdapter` / `Manager` / `Factory`) for 2–3 closed variants (use `enum class` + value `struct` + exhaustive `switch`), and splitting a linear 40-line `validate -> plan -> launch` sequence into single-caller methods. Put shared helpers in the owning module (`core/`, `kernels/attn/common/ptx.cuh`, `kernels/linear/int4_common.cuh`, `kernels/linear/blas.h`).
- **Keep `.h` NVCC-free.** Put host interfaces in `.h` (compiled by `g++`/`clang++`) and `__device__` / PTX templates in `.cuh` (included only by `.cu`).
- **Explicit bounds everywhere.** Every arena, ring, cache, and loop carries an explicit byte or count bound (`Bump::limit`, `slot_bytes`, `k_max_*`). Zero unbounded host or VRAM allocations inside render loops.
- **Short functions (~60 lines max).** Split by execution phase (validate → plan → launch), not arbitrary one-line wrappers.
- **Runtime hardware dispatch, device-only ISA guards.** Select kernels, tiles, and precision at runtime from `gpu::Facts` (`cc`, `sms`, `l2`, `smem`, `vram`, `has_fp8`) — never `#ifdef` per GPU model in host code. `#if __CUDA_ARCH__ >= 890` is allowed **only** inside low-level `.cu`/`.cuh` PTX/intrinsic leaves to gate instructions an older SM cannot assemble.

```cpp
// BAD: speculative virtual hierarchy + 1-line pass-through forwarder
struct IHeadAdapter { virtual ~IHeadAdapter() = default; virtual void apply(float* o) = 0; };
struct AdapterManager { std::unique_ptr<IHeadAdapter> head; };
__device__ void rescale_o16(uint32_t (&o)[4], float s) { ptx::rescale_o16(o, s); }

// GOOD: flat value struct + exhaustive switch + RAII lifetime wrapper + direct primitive
enum class HeadKind { standard, pdd, dwd };
struct StepHead { HeadKind kind; const void* weights; int pdd_steps; };

void launch_head(const StepHead& h, DeviceBuf& scratch, cudaStream_t s) { // DeviceBuf enforces cudaFree RAII
  switch (h.kind) {
    case HeadKind::standard: launch_linear(h.weights, scratch.ptr(), s); break;
    case HeadKind::pdd:      launch_pdd(h.weights, h.pdd_steps, scratch.ptr(), s); break;
    case HeadKind::dwd:      launch_dwd(h.weights, scratch.ptr(), s); break;
  }
}
// Inside device kernels: call ptx::rescale_o16(o, s) directly — zero pass-through wrapper.
```

## 3. Naming, Types & Units (Zero Stutter)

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
void text_encoder::set_vram_budget(Encoder& encoder, std::size_t bytes);
```

### Model Pipeline Verbs

Keep lifecycle and execution entry points uniform across every model family (`h3`, `qwen3vl`, future `krea` / `wan` / `flux` / `t5` / `clip`). Use the namespace or class for the noun and one verb for the action; overload on distinct parameter types instead of adding `_tokens`, `_multimodal`, `_host`, `_sheet`, or `_guide` suffixes.

| Role | Namespace / Class | Canonical Verbs | Contract |
| --- | --- | --- | --- |
| **Diffusion / DiT** | `models/<family>/dit.h` (`model::`) | `load`, `prepare`, `evaluate`, `render` | `load` weights; `prepare` scratch & layouts; `evaluate` one denoise step; `render` full sampling loop. |
| **Text / VLM Encoder** | `models/<encoder>/` (`text_encoder::`) | `open`, `load`, `encode` | `open` lazy handle + tokenizer; `load` eager host weights; overloaded `encode(...)` across input shapes (`TokenBatch`, multimodal batch). |
| **Codecs / VAEs** | `vae::Encoder`, `vae::Decoder`, `vae::ImageDecoder`, `audio_vae::*`, `SolH3DWDHead` | `load`, `encode`, `decode` | Static `T::load(...)` returns `std::unique_ptr<T>` (optional `threads` / `cancel` for background host loads); overloaded `encode(...)` / `decode(...)` on distinct input types. |
| **Layers** | `nn::` | `forward` (`operator()`) | Stateless layer compute over `nn::Ctx` (`RmsNorm`, `LayerNorm`, `Linear`, `Mlp`). |

## 4. CUDA & Hot-Loop Discipline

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
- **Cold-Path Primitives Over Inline Linter Pragmas.** `perf_lint` enforces every rule strictly across `native/src/` and `native/apps/` with zero file-level exemptions (`native/tests/` and `tools/` are not scanned). Never sprinkle `// perf-lint-ok:` or `// NOLINT` tags in hot model, kernel, plan, or LoRA files for routine cold-path operations. Instead, route legitimate cold-path operations through explicit semantic helpers in `core/`:
  - **Cold-path stream drains:** `h3::gpu::sync_download(stream)` (host D2H readback), `h3::gpu::sync_setup(stream)` (weight load / resize / reset), `h3::gpu::sync_diagnostic(stream)` (diagnostic tap), and `h3::gpu::drain_teardown(stream)` (`noexcept` RAII destructor drain) in `core/check.h`.
  - **Bounded host/device allocations:** `h3::Arena` + `h3::Bump` for device scratch and `h3::try_pin(bytes)` after an explicit host-RAM budget check (`core/ring.h`).
  - **Irreducible raw barriers only:** Reserve inline `// perf-lint-ok: <reason>` strictly for genuinely irreducible raw device barriers (`cudaDeviceSynchronize()` in VMM unmap teardown `core/heap.cpp` or standalone microbenchmark timing fences in `native/apps/bench/`).
  ```cpp
  // BAD (raw sync + pragma clutter in hot model file)
  CUDA_CHECK(cudaStreamSynchronize(stream));  // perf-lint-ok: final D2H readback

  // GOOD (self-documenting semantic cold-path primitive, zero pragma)
  gpu::sync_download(stream);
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
- **CUDA Graph & cache-key completeness.** Every parameter that alters launch topology, strides, or base addresses (`rows`, `qkv_chunk`, `swiglu_chunk`, buffer pointers, `weights_hash`) must live in `GraphKey`. Gate non-capturable paths (streamed weights, dynamic branches) upfront via `check_graph_gate` before `cudaStreamBeginCapture`.
- **Device kernel hygiene.** Mark non-aliasing pointers `__restrict__`, pass tile/head dims as `template <int ...>` constants, use vectorized loads (`float4`, `uint4`), and never use STL containers on device.

## 5. Safety, Assertions & Error Contract

- **Three-tier assertions (strict on host, zero overhead in release kernels):**
  1. **Compile-time (`static_assert`):** Struct sizes, alignments, tile divisibility, and warp counts — host and device.
  2. **Host boundaries (always on):** Check non-null pointers, positive dims, alignment, and non-overlapping workspaces *before* kernel launch (assert both expected positive range and negative boundary space). Costs nanoseconds on CPU, zero GPU registers.
  3. **Device hot loops:** **Zero** runtime `assert()` in Release `__global__`/`__device__` kernels (injects `__assertfail` branches, register spills, and occupancy drops). Gate device-side invariant traps strictly behind `#ifndef NDEBUG`.
- **Error propagation:**
  - Runtime / CUDA / I/O / invalid-input errors throw `std::runtime_error`; never throw from destructors (`noexcept`) or across `extern "C"`.
  - `engine/c_api.cpp::guarded` catches every exception at the C ABI boundary and populates `h3_error()` / `tela_error()`.
  - Corrupted internal engine invariants fail fast immediately — never proceed with dangling or overlapping device memory.
- **Test oracle discipline:** Derive numeric tolerances from measured FP64/FP32 oracles (never loosen bars to pass), and prove every new test once by breaking the code it guards.

## 6. Comments & Pre-Merge Unslop

- **Zero explanatory prose comments.** Code must be self-documenting via crisp names (`namespace::verb`) and types. Delete every comment that narrates C++ or drifts from code.
- **Keep ONLY rare, verified non-obvious invariants (1–2 lines, verified against the code below):**
  1. **Super-cryptic hardware / PTX / MMA / compiler-spill invariants:** Every `asm volatile`, MMA fragment lane map (`m16n8k32`/`m16n8k64`), SMEM bank-conflict swizzle, and `cp.async` pipeline depth states the invariant and what breaks if removed:
     ```cpp
     // KEEP (int4_gemm.cu: verified ptxas spill barrier)
     // Zero-instruction dependency stops ptxas hoisting all 4 ni2 fb[4][4] sets (0 spills).
     asm volatile("" : "+r"(br) : "r"(dep));

     // KEEP (attn/common/ptx.cuh: MMA m16n8k32 fragment layout)
     // d[0..3] = 2x2 s32 output per lane (rows t/4, t/4+8; cols (t%4)*2+{0,1}); a[0..3] = 4x s8x4.
     asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 ...");
     ```
  2. **Irreducible raw barrier guards:** `// perf-lint-ok: <reason>` strictly for `cudaDeviceSynchronize()` in VMM unmap teardown (`core/heap.cpp`) or benchmark timing fences (`native/apps/bench/`).
- **Pre-merge `unslop` checklist:** Before merging, audit your diff for: (1) stale/restating comments, (2) vague or stuttering names, (3) unchecked CUDA/cuBLAS calls or raw sync/allocs outside `core/` helpers, (4) silent fallbacks missing `[tela:perf]`, (5) duplicated kernel/host boilerplate, and (6) net LOC reduction where possible.

## 7. Windows & Host Memory Invariants

1. **OS Quarantine (`core/os.{h,cpp}` only):** Zero `#ifdef _WIN32` outside `core/os.{h,cpp}` (and `core/check.cpp` signal/stack helpers). Route all file writes (`os::open_file_write`, `os::sync_file`, `os::atomic_replace`), dynamic library loading (`os::load_library`, `os::load_symbol`), host VA management (`reserve_host` / `commit_host` / `decommit_host` / `release_host`), and memory queries (`os::host_mem_info`) through `core/os.h`.
2. **Single-Source Pin Budget & Default Headroom:** Never hardcode `H3_HOST_PIN_LIMIT_MB` parsing in model/plan code. `Pinned(bytes)` with default `headroom_bytes = 0` already resolves to `os::host_pin_headroom_bytes()` inside `Pinned::pin()` (matching `seppia` 1:1), so callers only pass an explicit override when they need a *different* headroom. `Pinned::pin()` enforces both `os::host_pin_limit_bytes()` (aggregate across all `Pinned` buffers) and `os::host_mem_info()`.
3. **Commit-Charge Awareness:** Bound host allocations and residency caches by `std::min(mem.available_bytes, mem.commit_available_bytes)` so Windows `ullAvailPageFile` exhaustion is prevented before `VirtualAlloc` fails. Use lazy-commit VA (`Pinned::reserved` + `commit`/`decommit`) for sparse or partially GPU-resident host shadows (`Heap`).
4. **Zero Working-Set Bloat on Warm Reads:** On Windows, stream warm file reads through `MappedFile::read_cached()` (`FILE_FLAG_OVERLAPPED | FILE_FLAG_SEQUENTIAL_SCAN` with a `thread_local` event) rather than faulting gigabytes of `MapViewOfFile` pages into Tela's Working Set. Always pair `advise_dontneed()` with guarded `os::trim_working_set(min_reclaimable_bytes)`.
5. **Stage-Scoped Pin Lifetimes:** Never keep dead stage weights pinned across stages on tight hosts (`16–32 GiB`). Defer DiT tail pinning until `commit_resident()`, unpin non-resident VAE decoders on decode exit, release plan caches and DiT pins via `release_dit_host_pins()` when `host_ram_tight_for()` triggers, and park heaps with `HostPin::unpinned` on `POST /free` or eviction.
6. **Zero Pin Retry Storms & Idempotent Tail Pinning:** Latch failed tail-pin attempts in `Heap` so `alloc_unmapped()` never retries `cudaHostRegister` per tensor. Check pin-range idempotency *before* calling `unpin()`, and tolerate `<= granularity_` tail slack in `Heap::pin_host_tail()`.
7. **Unicode-Safe & Atomic File I/O:** Never call narrow `std::fopen(..., "wb")` or bare `std::filesystem::rename` on cache/checkpoint outputs (Windows `fs::rename` fails when overwriting an existing file and narrow `fopen` breaks non-ASCII paths). Always use `os::open_file_write()`, `os::sync_file()`, and `os::atomic_replace()`.
