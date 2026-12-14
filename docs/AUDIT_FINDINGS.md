# `tela` Engineering Audit Findings (`7adeef8`)

Exhaustive 5-pass cold-read audit across `origin/main` (`7adeef8`), converged to `0` new findings in Pass 5 (`23 → 16 → 11 → 3 → 0` = **53 verified items**).

**Bar:** Only real bugs (crashes, UB, CUDA/thread races, silent corruption, OOMs, leaks) or verified `≥ 5%` / multi-hundred-MB wall-time/memory/PCIe wastes — zero style or naming nits.

**3-Auditor Verdict (`Simplicity` + `Maintainability/Test Rigor` + `Extensibility`):**
- **6 `CLEAN REWRITE` clusters** (`20` items, estimated **`−220` to `−300 LOC` net** — patching these individually is a band-aid trap)
- **33 `SURGICAL FIX` items** (`1–40` lines each on sound abstractions)
- **Zero C ABI v5 (`TELA_ABI_VERSION 5u`) breaks** (subject to the 6 guardrails below)
- **Iron Proof Gate:** Every PR MUST include a deterministic test proven to **FAIL** on `origin/main` (`7adeef8`) and **PASS** after the fix, plus sanitizers (`ASan+UBSan`, `5× TSan`, `compute-sanitizer`), `0` hot spills, and canonical RTX 4090/3090 metrics.

---

## Clean Rewrite vs. Surgical Fix Split (6 Mandatory Rewrites)

| Batch | Cluster (Items) | Clean Rewrite Seam | Net LOC | Why Patching Individually Is a Band-Aid Trap |
| :---: | :--- | :--- | :---: | :--- |
| **B5** | **DiT Residency (`#40, #41, #42, #47, #48`)** | Promote ONE flat, zero-`virtual` `quant::BlockResidency` in `models/common/block_residency.{h,cpp}` for `ideogram4`, `seedvr2`, `relayvsr` (3 models = Rule of Two): always `align_granularity()` per block, always `set_resident()` (never `heap_.restore()`), cast FP16 over `[was_parked ? 0 : old_res, target)` without ever clearing borrowed `f16_ranges`, honor `max(1, ring_slots)`. Keep `h3` separate. | `−180 to −240` | Copy-pasted 3× with 3 different residency bug subsets; patching 3 copies guarantees the 4th DiT repeats them. |
| **B3** | **`tela serve` Job / Cancel / SSE State Machine (`#20, #21, #22, #23`)** | Rewrite `serve/{internal.h,jobs.cpp,http.cpp}` around ONE `stopping` flag, ONE `active_render_job_id` published only while holding `render_mu` (lock order `render_mu → jobs_mu`), unified `fail_job_locked()` for queued+active deletes, and 1 s SSE `: keepalive\n\n` liveness probe. | `−20 to +15` | 4 unsynchronized booleans (`draining`, `worker_stop`, `rec->cancelled`, `e.cancelled`) + inverted teardown (`http.stop()` deadlocks on SSE waiting for `worker_stop`). |
| **B4** | **H3 Plan-Then-Evict Encode & `qwen3vl` VRAM Cache (`#26, #27, #28, #30b, #32`)** | Plan all prompts upfront (pos / `N` window beats / CFG neg) → probe disk `prompt_store` BEFORE calling `ensure_vram()` → batch misses into ONE `qwen3vl` multi-clip pass + ONE pinned `token_refiner` pass; hoist `ensure_lm_vram()` inside `qwen3vl.cpp` (shared by `h3` + `ideogram4`); defer CLI `is_oneshot` H3 DiT load post-encode. | `−40 to +20` | Patching around `Cache::refresh()` adds flag soup; plan-then-evict deletes all 5 wastes together. |
| **B4** | **Persistent `Ring` + Block-First CFG/SLG (`#31, #33`)** | Persistent `Ring` (`copy_`, events, `RingFeeder`, fallback `PinnedUploader`) + lightweight `begin_pass(pieces, compute, skip_mask)`; invert H3 `dit_sampler` loop to `span<BranchEval>` so each streamed block is leased ONCE per step across cond/uncond/SLG, skipping `skip_blk`. | `+10 to +40` | Rebuilds stream + 401 events + `jthread` + hard-syncs every NFE; cannot stop 2×–3× PCIe streaming without inverting `branch → block` to `block → branch`. |
| **B3** | **`O(1)` RAM Audio Resampler (`#24`)** | Rewrite `models/common/resample.cpp` in-place to evaluate windowed sinc directly (or fixed 256-phase `16 KB` LUT) with `int64_t` overflow guard + `in_rate == out_rate` fast path. **Keep file** (public C ABI accepts raw in-memory PCM without FFmpeg). | `~0` (`~55 LOC`) | Patching the `[neu × (2*width+orig)]` table still OOMs on coprime rates (`192001 Hz → 24.6 GB`). |
| **B2** | **Single Reuse Depth Policy (`#9`, + `#8` surgical)** | Extract ONE `effective_reuse_depth(settings, at, cache, ab)` in `plan/make.cpp` shared by `decide_rows`, `begin_block`, and `plan::make`; copy `h_tail` on `compute` stream in `cache.cu` (deletes `h_ready_`/`h_done_`). | `−26` | Depth policy is duplicated 3× with `plan::make` forgetting `!have_ab` promotion. |

*All remaining **33 findings** (including Batch 1 H3 Quant where `build_av_act_scales`, `search_smooth_alpha`, and Schur-Replay GPTQ already exist) are true **`SURGICAL FIX`** items.*

### Mandatory Architectural Guardrails Before Implementation
1. **C ABI v5 Lifetime (`#19`):** Deep-copy `tela_outputs::frames` + `audio` into a request-local buffer **before** releasing `st.render_mu` in `serve/http.cpp`.
2. **Multi-Block Quant Probe (`#6`):** Scan `blocks.0..49.attn.qkv_proj` (never `blocks.0`-only) and infer `Block::format` strictly from tensor keys (metadata informational only); dispatch kept-INT8 blocks with `Path::base` under `nvfp4a8`/`w4a8`.
3. **Zero CLI Flag Bloat (`#1–#6, #19`):** Zero new `tela render` flags for mixed-precision quant; at most 2 offline `tela quantize` flags (`--keep-int8-blocks`, `--av-lambda`, `HttpPolicy::deny`) and 2 orthogonal media flags (`--video-codec`, `--video-preset`, zero colon-soup).
4. **Windows MSVC Commit-Charge Trap (`#46`):** After in-place `std::memmove` compaction + `resize()` in `SeedVr2Vae::decode()`, **never call `shrink_to_fit()`** (MSVC allocates a second `6.95 GiB` buffer before freeing).
5. **Win32 `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` (`#51`):** Deduplicate `hStdOutput == hStdError` when `merge_stderr == true`, skip attribute list when empty, guard with RAII + spawn mutex, and keep all `#ifdef _WIN32` strictly inside `core/os*`.
6. **Batch 1 `dit_quantize.cpp` Size:** Already `1,021 LOC` — delete the stale `act_file` branch under `--hessians` instead of stacking another `if`.

---

## Reproducible Proof Gate (Every Batch PR = `BLOCK` Until Proven)

Every PR fixing a batch MUST add and run its deterministic failing-before / passing-after tests + hardware metrics:
- **Global Harness:** `style_scan.py . --include-tests --strict` (`0`), `perf_lint.py --strict` (`0`), `check_spills.py build --strict-hot` (`0`), `ctest -L cpu` Release + ASan/UBSan + `5×` TSan (`test_concurrency`, `test_engine_serve`), `ctest -L l0` (`delta_free == 0`) + `compute-sanitizer --tool memcheck|racecheck|synccheck`.
- **Batch 1 (`#1–#6`):** `l0` `test_kernels_hessian_gptq` (50× audio channel AV `act_scales`, clamped outlier `alpha*`, post-SVD `s2`, stratified `128v+128a` reservoir, 22-cand Schur-Replay, `rows=65536` under `memcheck`), `cpu` `test_model_w4a4_checkpoint` + `l0` `test_model_cuda_graph` (mixed `NVFP4+INT8`), + canonical Scene 4 (`Cara`) `ΔdBFS ≤ ±1.0 dB` vs INT8 ref.
- **Batch 2 (`#7–#17`):** `compute-sanitizer` on `test_text_encoder_kernels` (`prefix_kv` multi-clip OOB), `test_plan_cache_war` (`store_boundary` 50× overwrite), `test_kernels_linear_nvfp4` (`hadamard=16` `racecheck` on `sm_120` + non-`sm_120` `norm_out=nullptr`), `test_kernels_linear_{bf16,int4,w4a8,nvfp4}` (`Input::gelu_tanh`), `test_guidance_kernels` (`cfg_zero_star` fixed point `1.0` & `init_zero == x`), `test_preview_defer_sync` (ASan null-stream UAF), `test_plan_make` (`have_ab=false`), `test_engine_failfast_guards` (`--latent-upscaler` × `--canvas`/`--mask`/`--controlnet`), `test_cli_combinations` (`--shots` 3-shot isolation).
- **Batch 3 (`#18–#25`):** `5×` TSan on `test_engine_serve` + `test_concurrency` (unlocked MP4 mux barrier, `stop()` starts `0` queued jobs, `DELETE` never cross-cancels sync image render & runs `0` GPU steps, queued `DELETE` closes SSE + unlinks temps, 40 closed SSE sockets never exhaust 32-worker pool, `stop()` with open SSE never deadlocks), `test_engine_switch_cpu` (cancel during `tela_set` + `needs_reconfigure`), ASan+UBSan `test_audio_vae_resample` (`44100→32000` `< 15 ms`, `192001 Hz` `< 4 MiB`, `in_rate=1, count=100k` throws), multi-process `test_core_fetch` (8 concurrent downloaders, `0` `.part` corruption).
- **Batch 4 (`#26–#39`):** `l0` + canonical RTX 4090/3090 `[tela:perf]` & `nsys` (`pass_count == 1` CFG/windowed, `heap_parks == 0` on prompt cache hit & `is_oneshot`, `lm_vram_layers > 0`, `prep_calls == 2`/layer, BF16 vision + 1 pinned refiner upload, `≤ 0.5×` CFG/SLG streaming H2D, persistent `Ring`, `0` Step-1 Spark captures, `WeightAction::rebudget` `0` disk reads + GPU AdaLN `< 0.3 s`, 1080p `D2hStager` `0` pageable copies, H3-Image `-2 GiB` RSS & `copy_stream`, Video VAE enc `prepare_count == 1`).
- **Batch 5 (`#40–#48`):** `l0` `test_seedvr2_dit_and_graph`, `test_relayvsr_dit_and_flash_vae`, `test_ideogram4` (partial-resident `park`→`ensure_restored`, parked `rebudget` FP16 cast, per-block VMM alignment, `ring_slots == 1`, nested scratch `-870 MiB`), `SeedVr2Vae` (tile coords `% 8 == 0`, tight-budget fallback never jumps to `ti=256`, in-place crop RSS `-7 GiB`).
- **Batch 6 (`#49–#53`):** Windows MSVC CI `test_core_os` + `test_engine_media` (CJK/Cyrillic/accented UTF-8 paths, VT console mode, 8-thread concurrent `os::Process` EOF `< 500 ms` alongside 5 s sibling), `scripts/test_style_scan.py` (checkout under `/builds/tela` + `build_*.sh`), `check_spills.py --strict-hot` (`0` spills on NVFP4 `swiglu_quant` & INT8 `:branch`).

---

## Batch 1 — Final H3 Quantization & Audio Quality (`6` items — Issue `#101`)

- [ ] **1. Dead `hessian::build_av_act_scales()`** — `native/src/models/h3/dit_quantize.cpp:539`, `native/src/models/common/hessian.cu:377`
  - **Issue:** Production quantization loads video-only `h3-act-scales.safetensors` instead of calling the already-implemented `build_av_act_scales()`. Audio-dominant SwiGLU channels are underestimated by `25–52×`, causing `x / smooth_scale` spikes on audio tokens that blow up per-token NVFP4 `row_scale_2` and crush audio volume (`-15.8 dB`).
  - **Fix:** Wire `build_av_act_scales()` into `dit_quantize.cpp` whenever audio Hessians exist.
- [ ] **2. Dead `Engine::search_smooth_alpha()` & unclamped `alpha = 0.5`** — `native/src/models/h3/dit_quantize.cpp:497`, `native/src/kernels/linear/hessian_gptq.cu:558,1905`
  - **Issue:** Hardcoded `smooth_alpha = 0.5` with `[1e-3, 1e3]` pushes extreme outliers (`blocks.49.mlp.fc2` has a `150.9×` spike / `33,792` RMS) into weights `W * s`, inflating NVFP4 global `weight_scale_2` and flushing small audio/detail blocks into E4M3 subnormals.
  - **Fix:** Enable `search_smooth_alpha()` and clamp `smooth_scale` safely.
- [ ] **3. NVFP4 global scale `s2` computed before subtracting SVDQuant residual** — `native/src/kernels/linear/hessian_gptq.cu:1789,1810`
  - **Issue:** `s2 = global_scale_from_amax(w_amax * 1.05f)` is measured from raw `W` instead of `W - U V`, throwing away the dynamic-range compression from rank-32 SVDQuant.
  - **Fix:** Compute `s2` after subtracting the rank-32 residual.
- [ ] **4. Audio-starved 256-token reservoir & weak hardcoded `λ = 0.15`** — `native/src/models/common/hessian.cu:491`, `native/src/models/h3/dit_quantize.cpp:818`
  - **Issue:** Uniform sampling draws ~98.5% video tokens (2–4 audio tokens out of 256), and `λ = 0.15` gives audio only ~13% Hessian share.
  - **Fix:** Stratify reservoir sampling (e.g., `128` video + `128` audio) and raise/calibrate audio Hessian weight.
- [ ] **5. GPU heap buffer overflow in `hessian::Capture::sample_reservoir`** — `native/src/models/common/hessian.cu:249,255-256,322-349`
  - **Issue:** `d_row_idx_` holds `cap = 256` `int`s (immediately followed by `d_blas_ws_`), but `src_rows` grows to `~cap * (1 + ln(rows / cap)) ≈ 966–1,400` and `max_batch` isn't clamped to `cap`, overflowing `cudaMemcpyAsync` straight into `d_blas_ws_`.
  - **Fix:** Track only final slot winners (`≤ cap` rows) and clamp `max_batch` to `cap`.
- [ ] **6. Narrow 7-code Schur-Replay sweep & all-or-nothing 50-block precision** — `native/src/kernels/linear/hessian_gptq.cu:925`, `native/src/models/h3/dit.h:111`, `native/src/models/h3/dit.cpp:1034`
  - **Issue:** Schur-Replay sweeps only 7 FP8 codes instead of 22 (`[sf6-18, sf6+2]`), and `struct Block` lacks a per-block `linear::Format`, preventing keeping sensitive blocks (e.g., NVIDIA ModelOpt's `blocks 1, 31–37`) in ConvRot-256 `INT8` (`+163 MB/block`).
  - **Fix:** Widen Schur-Replay sweep and store per-block `linear::Format` on `Block`.

---

## Batch 2 — Critical CUDA Races, Crashes, Overflows & Wrong Math (`11` items)

- [ ] **7. 50× GPU arena buffer overflow uploading cached `prefix_kv`** — `native/src/models/qwen3vl/qwen3vl.cpp:1279-1292,2039`
  - **Issue:** When `clips.size() > 1`, `save_prefix == false`, and a cached prefix exists, `make_pass_plan(..., clips_count=1, save_prefix=false)` allocates a 1-layer `Layout::prefix_kv`, then `upload(prefix_kv, ...)` copies all **50 layers** into that 1-layer arena slot (49× OOB GPU write).
  - **Fix:** Allocate full `num_layers` `prefix_kv` whenever uploading a multi-layer cached prefix.
- [ ] **8. Cross-stream CUDA WAR data race in `ReuseCache::store_boundary`** — `native/src/plan/cache.cu:174-180`, `native/src/plan/make.cpp:371`
  - **Issue:** `store_boundary` copies `h_tail` D2H on the separate `copy_` stream and returns without making `compute` wait on `h_done_`. Block `eff_max` immediately mutates `h` in-place on `compute` concurrently with `copy_` reading `h_tail`, silently corrupting `host_h()`.
  - **Fix:** Issue boundary D2H on `compute` stream or wait `h_done_` on `compute` before returning.
- [ ] **9. Broken `AdaptiveBoundary` fallback corrupts `h_tail` & KV prefetch** — `native/src/plan/make.cpp:341-355,375-380,395-401`
  - **Issue:** When `reuse_adaptive` declines pinned allocation (`have_ab == false`) on steps with `reuse_blocks_for_step < eff_max`, `begin_block` promotes `depth = eff_max` *after* `decide_rows` already ran (leaving intermediate blocks reading stale block-0 `h_tail`), and `plan::make` omits the promotion so KV prefetch stops early.
  - **Fix:** Share one helper for effective `depth` across `begin_block` and `plan::make`, and derive `rows` from it.
- [ ] **10. Missing `__syncwarp()` intra-warp RAW race in `fused_nvfp4_lora_down_r32_120a_kernel` (`hadamard == 16`)** — `native/src/kernels/linear/nvfp4_quant_120a.cu:344-348,363-370`
  - **Issue:** Lanes `0..31` write `sRow[... + lane] = raw`, then lanes `0..15` immediately read cross-lane `sRow[... + lane*2]` / `lane*2 + 1` without `__syncwarp()`. Under `sm_120` Independent Thread Scheduling, this is a `racecheck` RAW hazard corrupting `row_max` / `s2`.
  - **Fix:** Add `__syncwarp();` right after `sRow[...] = raw;` (line 348).
- [ ] **11. Null-pointer dereference on non-`sm_120` path in `nvfp4::quantize_norm`** — `native/src/kernels/linear/nvfp4_quant.cu:804-807,833-856`
  - **Issue:** `fused_r32` omits checking `kernels::device_has_fp4()` / `TELA_HAVE_SM120_ARCH`, allowing `norm_out == nullptr` on non-Blackwell GPUs/builds, which then calls `project_lora_down(nullptr, ...)`.
  - **Fix:** Gate `fused_r32` on `kernels::device_has_fp4()` and `#if defined(TELA_HAVE_SM120_ARCH)`.
- [ ] **12. Public `linear::quantize(..., Input::gelu_tanh)` causes 2× OOB read in BF16 & silent drop in INT4/W4A8/NVFP4** — `native/src/kernels/linear/bf16.cu:69-88`, `int4_quant.cu:1145-1156`, `nvfp4_quant.cu:624,762-779`, `nvfp4_quant_120a.cu:481,510-534`
  - **Issue:** `bf16::quantize` routes `Input::gelu_tanh` into `swiglu_kernel` (reading `2 * cols` elements = 2× OOB); `int4`/`w4a8`/`nvfp4` silently run `Input::plain` or pass pre-GeLU `x` to `lora_down`.
  - **Fix:** Reject unsupported `Input::gelu_tanh` explicitly with `std::invalid_argument` or implement it consistently.
- [ ] **13. Wrong math in `cfg_zero_star` + `init_zero` zeroes `x_0` instead of velocity** — `native/src/models/common/guidance.cu:99-106,240-248`
  - **Issue:** `zero_star_apply_kernel` computes `s * cond + (1 - s) * alpha * uncond`, dropping the `(1 - s)(1 - alpha) * x` term required for $x_0 = x - \sigma v$ (at fixed point `x = cond = uncond = 1, alpha = 0`, outputs `s = 5.0` instead of `1.0`). And `init_zero` calls `cudaMemsetAsync(cond_io, 0)` ($\hat{x}_0 = 0 \Rightarrow v = x / \sigma$) instead of copying `x` ($\hat{x}_0 = x \Rightarrow v = 0$).
  - **Fix:** Pass `x` into `zero_star_apply_kernel` and compute `xi - (s * (xi - ci) + (1 - s) * alpha * (xi - ui))`; copy `x` for `init_zero`.
- [ ] **14. Use-After-Free & per-block default-stream serialization in `PreviewHud` on `seedvr2` / `relayvsr`** — `native/src/engine/pipeline.h:164-188`, `native/apps/tela/preview.cpp:123-131,641-644,1012-1023`
  - **Issue:** `seedvr2`/`relayvsr` emit `TELA_STAGE_BLOCK` with `cuda_stream == nullptr`. `preview.cpp` enqueues `cudaLaunchHostFunc(nullptr, trampoline, {this, ...})` on legacy stream 0 (serializing against blocking `e.stream` on every block) and sets `last_stream_ = nullptr`. On teardown, `sync_stream()` skips sync when `last_stream_ == nullptr`, letting CUDA's callback thread dereference destroyed `PreviewHud* this`.
  - **Fix:** Invoke `on_block_host` directly on host when `ev.cuda_stream == nullptr` and never clobber a non-null `last_stream_`.
- [ ] **15. `--latent-upscaler` + `--canvas` + `--mask`/`--facefix` heap over-read/segfault (`upscale_only`) & silent mask wipe (`split`/`refine`)** — `native/src/models/h3/pipeline/upscale.cpp:69-119,270-277,298-303`, `inpaint.cpp:240-251`, `engine/media.cpp:778,794`
  - **Issue:** In `upscale_only`, `composite_full` returns a 4× smaller Stage-1 buffer while `decoded.width/height` remain 2×, causing a 4× heap buffer over-read/segfault in `write_image`/`write_clip`. In `split`/`refine`, `s.canvas = {}` silently wipes `--mask` and `--facefix`.
  - **Fix:** Reject unsupported combinations upfront in `check_latent_upscaler_guards` or rescale/preserve canvas metadata cleanly.
- [ ] **16. `--controlnet` + two-stage `--latent-upscaler` (`split`/`refine`) silently disables ControlNet on Stage 2 (+ VRAM omission)** — `native/src/models/h3/pipeline/encode.cpp:335-351,455`, `upscale.cpp:205-219,236-240,324-344`, `pipeline.cpp:986`
  - **Issue:** Stage 1 moves `s.control_latent` out; `run_latent_upscale_handoff` never re-encodes ControlNet for Stage 2, so `controlnet::is_on()` returns `false` on all Stage-2 steps. Also omits `controlnet::mapped_bytes(model)` from eviction VRAM math and skips Stage-2 auto-windowing checks.
  - **Fix:** Re-encode ControlNet at Stage-2 resolution, include `controlnet::mapped_bytes` in `mapped`, and mirror Stage-1 upfront checks.
- [ ] **17. `--shots` leaks & accumulates per-shot options across subsequent shots** — `native/apps/tela/render.cpp:869-880,912-923`, `native/src/engine/engine.cpp:392-394`
  - **Issue:** `detail::set` applies options cumulatively, yet `run_shots()` passes only `sh.spec.options` without resetting back to `cli.spec.options`. Non-repeatable options persist permanently into later shots, and repeatable options (`lora`, `refmod`, `extend`, `pin`) accumulate across shots.
  - **Fix:** Reset to `cli.spec.options` + `sh.spec.options` on each shot (preserving fast-path weight residency when unchanged).

---

## Batch 3 — Engine, `tela serve`, Audio Resampler & Fetch Concurrency (`8` items)

- [ ] **18. Sticky `e.cancelled` permanently bricks `tela_engine*` after cancel during `tela_set()` or `needs_reconfigure`** — `native/src/engine/c_api.cpp:92-94`, `native/src/engine/engine.cpp:475-483,515-526,541-557`
  - **Issue:** `detail::set()` never clears `e.cancelled`, and `detail::render()` runs `if (e.needs_reconfigure)` before clearing `e.cancelled` (`:549`). Cancelling during model switch or post-upscaler reconfigure bricks the handle permanently until restart.
  - **Fix:** Clear `e.cancelled` and install `CancelReset` at the start of both `detail::set()` and `detail::render()` (above `needs_reconfigure`).
- [ ] **19. Hardcoded slow CPU `libx264` (`medium`) + `tela serve` holds `render_mu` across entire CPU encode** — `native/src/engine/media.cpp:656-703`, `native/apps/tela/serve/http.cpp:163,186`, `native/apps/tela/render.cpp:943`
  - **Issue:** Burns `3–8 s` (`15–35%` wall time) on fast 1080p clips while holding `st.render_mu`, leaving the GPU idle between server jobs; no codec/preset/NVENC/audio bitrate knobs.
  - **Fix:** Release `st.render_mu` before CPU MP4 encoding and expose optional preset/NVENC/codec settings.
- [ ] **20. `tela serve` shutdown starts new uncancelled GPU renders after `SIGTERM`/`SIGINT`** — `native/apps/tela/serve/http.cpp:240-251`, `native/apps/tela/serve/jobs.cpp:232-248,301-308`
  - **Issue:** `ServerCore::stop()` cancels the active render before setting `worker_stop = true`, letting the worker dequeue the next queued job (whose `tela_render()` clears `e.cancelled = false`) and hang `worker.join()`.
  - **Fix:** Set `worker_stop = true` and notify CVs *before* cancelling and stopping HTTP.
- [ ] **21. `DELETE /v1/videos/{id}` cross-cancels unrelated concurrent renders & still runs the cancelled job on GPU** — `native/apps/tela/serve/jobs.cpp:160-178,246-248`, `native/apps/tela/serve/http.cpp:163-182`
  - **Issue:** `run_video_worker()` marks `in_progress` before acquiring `render_mu`, and `delete_video()` calls global `tela_cancel(st.engine)` unconditionally — aborting unrelated sync HTTP renders, after which the cancelled video job acquires `render_mu` and runs in full only to discard its output.
  - **Fix:** Track the active engine job ID under a mutex and check `rec->cancelled` after acquiring `render_mu`.
- [ ] **22. `DELETE /v1/videos/{id}` on `queued` job hangs SSE subscribers forever** — `native/apps/tela/serve/jobs.cpp:160-178,194-213`
  - **Issue:** Erases `id` without transitioning `rec->status = failed` or bumping `rec->version`, leaving SSE subscribers waiting forever and pinning temp files on disk.
  - **Fix:** Transition `rec->status = failed`, `cancelled = true`, bump `version`, clear `temp_inputs`, and notify `events_cv` before erasing.
- [ ] **23. `tela serve` SSE 32-worker DoS (undetected closed sockets) + deterministic shutdown deadlock** — `native/apps/tela/serve/jobs.cpp:194-213,301-308`, `native/apps/tela/serve/http.cpp:240-250`, `native/apps/tela/serve/internal.h:80`
  - **Issue:** On 1 s idle timeout, `sink.write()` is never called so TCP disconnects go undetected (32 hung SSE streams exhaust all 32 `httplib::ThreadPool` workers). Also `http.stop()` / `listen_thread.join()` runs before `stop_worker()` sets `worker_stop = true`, while `handle_video_events` ignores `draining`, deadlocking shutdown.
  - **Fix:** Emit SSE keepalive comments on idle timeout, check `draining` in `handle_video_events`, and set `worker_stop = true` before `http.stop()`.
- [ ] **24. Audio polyphase resampler: 27× CPU waste, 5.6–24.6 GB remote OOM, & signed 32-bit `int` overflow** — `native/src/models/common/resample.cpp:20-58`, `native/src/engine/media.cpp:127,162`
  - **Issue:** Pads filter with `orig` exact zeros (`442/459` taps are `0.0` for `44.1→32 kHz` = 27× CPU waste). A <100 B WAV uploaded to `POST /v1/videos` with coprime rate (`44101 Hz` → `5.65 GB`, `192001 Hz` → `24.6 GB`) causes remote OOM, and `out.count = int(div_up(...))` (`:41`) overflows signed `int` on extreme ratios (`~18 EB` sign-extension).
  - **Fix:** Resample via `ffmpeg -ar 32000` (or evaluate polyphase windowed-sinc compactly with bounds checks on `out.count`).
- [ ] **25. Concurrent download race & silent cache corruption on shared `<dst>.part`** — `native/src/core/fetch.cpp:112-129,144,277-291,322,333-345`
  - **Issue:** Concurrent `fetch::resolve_url()` processes write/resume (`curl -C -`) and delete the same unlocked `<dst>.part` file; because HF URLs have no SHA-256 verification, an interleaved corrupt file can be atomically promoted and permanently cached at `dst_path`.
  - **Fix:** Download to per-process temp file `<dst>.part.<pid>.<seq>` or guard with an exclusive lockfile.

---

## Batch 4 — H3 End-to-End Speed & Memory (`14` items)

- [ ] **26. CFG streams all 50 Qwen3-VL layers 2×; windowed beats (`||`) encode & discard full prompt then stream N×** — `native/src/models/h3/pipeline/encode.cpp:264-283,325-328`, `native/src/models/h3/pack.cpp:994`
  - **Impact:** `+0.5–1.0 s` wasted per CFG render; `+2–4 s` & `+73–98 GB` PCIe wasted on 4-window prompts.
  - **Fix:** Batch `[pos, neg]` and window prompts in one multi-clip Qwen3-VL pass; skip unused full-prompt encode when windowed.
- [ ] **27. H3 evicts 3–5 GiB DiT VRAM & unpins host RAM before checking prompt disk cache** — `native/src/models/h3/pipeline/encode.cpp:195-198,233-236,715-719`, `native/src/models/h3/cache.cpp:301-302`
  - **Impact:** Pays `200–400 ms` (`restore_ms`) re-uploading DiT blocks even on a 2 ms prompt cache hit.
  - **Fix:** Check prompt disk cache before evicting/unpinning DiT.
- [ ] **28. `allow_vram_cache` trapped inside Ideogram 4.6's local lambda (H3 never caches Qwen3-VL in VRAM)** — `native/src/models/qwen3vl/qwen3vl.cpp:1820-1883`, `native/src/models/h3/codecs.cpp:415-427`
  - **Impact:** Re-streams 5–9.5 GB over PCIe on every uncached warm H3 render (`+0.5–1.0 s`) even on 32–128 GB GPUs.
  - **Fix:** Wire `allow_vram_cache` into `run_pass()` and `h3/codecs.cpp` when VRAM headroom exists.
- [ ] **29. MLP `prep(w.gate_up)` / `prep(w.down)` sits inside the token-chunk loop** — `native/src/models/qwen3vl/qwen3vl.cpp:418-431`
  - **Impact:** Re-unpacks full MLP weights once per chunk on prompts `> 2048` tokens (`+30.7–50 GB` redundant HBM/unpack per extra chunk).
  - **Fix:** Hoist `prep()` above the chunk loop (matching `qkv`/`o`).
- [ ] **30. Qwen3-VL vision tower widens BF16→FP32/TF32 + offloaded `token_refiner` pageable H2D 2×–N×** — `native/src/models/qwen3vl/qwen3vl.cpp:241-299`, `native/src/models/h3/dit_weights.cpp:161`, `dit.cpp:1165-1171`, `dit_sampler.cpp:1360-1365`
  - **Impact:** `+65–80 ms` on 5s Ref2VA vision tower; `~280–560 ms` synchronous pageable H2D on offloaded refiner.
  - **Fix:** Run BF16 Tensor Core GEMMs in vision tower; pin & batch refiner upload.
- [ ] **31. Streaming CFG & SLG cross PCIe 2×–3× per step and lease SLG-skipped blocks just to discard them** — `native/src/models/h3/dit_sampler.cpp:1163-1195`, `native/src/models/h3/dit.cpp:453-495`
  - **Impact:** `325–650 GB` wasted PCIe (`13–27 s` over 25 steps); `CfgGraphGuard` also evicts branch-1 graphs every render.
  - **Fix:** Skip `ring->lease()` when `skip_blk == true`, pair cond/uncond per streamed block, and retain branch-1 graphs.
- [ ] **32. CLI `is_oneshot` eagerly loads 20–46 GB H3 DiT before text/VAE encode, then evicts & re-uploads GBs** — `native/src/models/h3/pipeline.cpp:831,1128-1138`, `native/src/models/h3/dit_weights.cpp:962`
  - **Impact:** Multi-GB Disk→VRAM→D2H→H2D round-trips on every CLI render on 16–32 GB GPUs (Ideogram 4.6 already defers load).
  - **Fix:** Defer `is_oneshot` H3 DiT load until after text/VAE encode.
- [ ] **33. `Ring` falls back to blocking pageable `cudaMemcpyAsync` + rebuilds stream/401 events/thread & hard-syncs every NFE** — `native/src/core/ring.cpp:200-236,260-264`, `native/src/models/h3/dit.cpp:453-463`
  - **Impact:** Destroys H2D/compute overlap (`20–50%+` streaming hit) and defeats `defer_sync`.
  - **Fix:** Keep persistent ring feeder/events across NFEs and bounce through pinned staging when `pin_host_tail` declines.
- [ ] **34. Spark captures a throwaway CUDA graph on Step 1 for 0 replays** — `native/src/models/h3/dit_graph.cpp:177,242-252`
  - **Impact:** Default 6–8 step Spark (`warmup_steps = 2`) pays `150–400 ms` + `~100 MB` VRAM capturing a dense graph on the final dense step that is never replayed.
  - **Fix:** Skip graph capture when no subsequent step will share the dense graph key.
- [ ] **35. Full 20–46 GB DiT reload on `--vram-budget`/`--ram-budget` change + 117B scalar CPU FP64 FMAs for unpruned AdaLN** — `native/src/models/h3/pipeline.cpp:1224`, `native/src/models/h3/adaln_prune.cpp:35-46,444-471`
  - **Impact:** `10–30 s` wasted reload on budget change; `10–25 s` CPU stall loading unpruned checkpoints.
  - **Fix:** Add `WeightAction::rebudget` and project unpruned AdaLN on GPU (or BLAS GEMM).
- [ ] **36. 1080p+ Video VAE `D2hStager` allocates 128 MiB pinned RAM and silently bypasses it** — `native/src/models/h3/video_vae.cpp:52,717-736`
  - **Impact:** At 1080p, 17-frame chunk = `106.5 MiB > 64 MiB` (`k_half_bytes`), falling back to synchronous pageable D2H (`~150–300 ms` wasted; 6-line fix).
  - **Fix:** Chunk D2H copies into `k_half_bytes` slices or size `k_half_bytes` for 1080p chunks.
- [ ] **37. `tela serve` preloads unused 3D VAEs on H3-Image, tears down pinned stagers every render, & re-parses Image VAE safetensors 3×** — `native/src/models/h3/codecs.cpp:507-547,676,742-755,1330`, `native/src/models/h3/image_vae.cpp:388-400`
  - **Impact:** Wastes `~2 GiB` RAM on H3-Image, reallocates `128+64+16 MiB` pinned buffers every warm request, and re-parses Image VAE headers 3× per render.
  - **Fix:** Preload only active family codecs, retain pinned stagers across warm requests, and cache parsed Image VAE metadata.
- [ ] **38. H3 Image VAE serially uploads `768–1,024 MiB` unpinned weights through `8 MiB` bounce slots + pageable 4K D2H** — `native/src/models/h3/image_vae.cpp:39,127-136,213,435-438`
  - **Impact:** `~1.5–2×` slower Image VAE decode on `tela serve` vs Video VAE's `copy_stream` + `32 MiB` slots.
  - **Fix:** Mirror Video VAE's async `copy_stream` + `32 MiB` pinned uploader & pinned D2H.
- [ ] **39. H3 Video VAE encoder re-uploads & re-quantizes `343.9 MiB` weights on every `encode()` call + copies 3× too much on single frames** — `native/src/models/h3/video_vae_encode.cpp:332-361`, `native/src/models/h3/codecs.cpp:950-1045`
  - **Impact:** 4 refs + 2 keyframes + 1 guide repeats `344 MiB` upload + Hadamard/INT8 prep 7 times (`2.4 GB` redundant PCIe).
  - **Fix:** Retain encoded/prepared conv weights across calls within one render's encode phase and copy exact single-frame slices.

---

## Batch 5 — SeedVR2, RelayVSR & Ideogram 4.6 Correctness & Memory (`9` items)

- [ ] **40. `SeedVr2Dit` & `RelayDit` `ensure_restored()` calls `heap_.restore()` instead of `set_resident(keep_bytes)` (OOM + unconditional `std::logic_error`)** — `native/src/models/seedvr2/dit.cpp:127-141`, `native/src/models/relayvsr/dit.cpp:93-107`
  - **Issue:** Maps 100% of DiT blocks into VRAM (OOM on partial residency) and clears `host_valid_from_`, causing `quant::build_block_ring_pieces` 9 lines later to throw `std::logic_error("Heap: host_copies requires a valid host range")`.
  - **Fix:** Track `bool parked_` and restore only `resident_blocks_` via `heap_.set_resident(keep_bytes, stream, ...)`.
- [ ] **41. `SeedVr2Dit` & `RelayDit` `rebudget()` throws `std::logic_error` due to missing per-block VMM granularity alignment in `load()`** — `native/src/models/seedvr2/dit_weights.cpp:308,347-350,377-380,449-464`, `native/src/models/relayvsr/dit_weights.cpp:258,296-299,333-336,395-410`
  - **Issue:** Only calls `heap_.align_granularity()` once at `i == resident_blocks_` instead of after every block. Any `rebudget()` to `target_res != initial_resident_blocks` rounds `target_mapped` past `blocks_[target_res].heap_offset`, throwing `std::logic_error` in `Heap::host_copies` and leaving the DiT corrupted.
  - **Fix:** Call `heap_.align_granularity()` after every block (matching `Ideogram4Dit::load()`).
- [ ] **42. `SeedVr2Dit` & `RelayDit` `rebudget()` skips `cast_f16_ranges` on blocks `0..old_res-1` when called while parked** — `native/src/models/seedvr2/dit_weights.cpp:446-459`, `native/src/models/relayvsr/dit_weights.cpp:392-405`
  - **Issue:** Restored borrowed FP16 blocks retain raw IEEE FP16 bits in VRAM and run through BF16 GEMMs, silently corrupting outputs.
  - **Fix:** Capture `was_parked = heap_.is_parked()` before `set_resident()` and cast from `was_parked ? 0 : old_res`.
- [ ] **43. `SeedVr2Dit::run_block` holds `~870 MiB–1.3+ GiB` of dead attention scratch live through `mlp_v`** — `native/src/models/seedvr2/dit.cpp:206-295`
  - **Impact:** Single outer `ctx.scope()` keeps `vid_qkv` + `qkv_win` + `out_win` + `vid_attn_out` live simultaneously (`3.97 GiB` vs `3.09 GiB` at `1472×2624×21f`).
  - **Fix:** Split into nested LIFO scopes (`attn_out` → `win` → `qkv_in`).
- [ ] **44. `SeedVr2Vae::encode()` unaligned `eff_ov` shifts interior tiles by up to 7 px (ghosting seams)** — `native/src/models/seedvr2/window.cpp:206-218`, `native/src/models/seedvr2/vae.cpp:497-535`
  - **Issue:** `len / (n + 1)` isn't aligned to `align` (`16`) or `8`, so `tr.y0 / 8` / `tr.x0 / 8` integer truncation shifts interior tiles by up to 7 px.
  - **Fix:** Align `eff_ov` down to `align`: `(std::min(ov, std::max(0, len / (n + 1))) / align) * align`.
- [ ] **45. `pick_auto_tile_grid()` fallback hardcodes `ti = 256` (pixel units), meaning `2048×2048 px` in `SeedVr2Vae::decode()` latent units** — `native/src/models/seedvr2/window.cpp:292-293`, `native/src/models/seedvr2/vae.cpp:749`
  - **Issue:** Under tight VRAM when even `8×8` exceeds budget, fallback jumps UP to `256×256` latents (~18× more VRAM on 4K, untiled 1080p) → guaranteed CUDA OOM.
  - **Fix:** Fall back to the smallest-VRAM grid candidate in caller units.
- [ ] **46. `SeedVr2Vae::decode()` duplicates entire decoded FP32 video (`2–7+ GiB` host RAM) solely to crop padding** — `native/src/models/seedvr2/vae.cpp:753,830-841`
  - **Impact:** Allocates `cropped` (`6.95 GiB`) while `full_pad` (`7.09 GiB`) is still alive on 150f `1472×2624` (`14.0 GiB` peak just to trim 3 frames).
  - **Fix:** Resize in-place when `h_out == h_pad && w_out == w_pad`, or compact forward in-place inside `full_pad`.
- [ ] **47. `Ideogram4Dit` `ensure_restored()` & `set_resident()` clear `blk.f16_ranges` on permanently borrowed FP16 blocks + missing `parked_ = false`** — `native/src/models/ideogram4/dit.cpp:190-196`, `native/src/models/ideogram4/dit_weights.cpp:716-743`
  - **Issue:** Subsequent park/restore or residency shrink/grow skips `cast_f16_ranges` (executing BF16 GEMMs on raw FP16 bits) or double-casts resident blocks.
  - **Fix:** Preserve `blk.f16_ranges` on borrowed blocks, cast from `was_parked ? 0 : old_res`, and clear `parked_ = false` in `set_resident()`.
- [ ] **48. `Ideogram4Dit::load()` overrides `vram::pick_ring_plan` single-slot fallback with `std::max(2, rplan.ring_slots)`** — `native/src/models/ideogram4/dit_weights.cpp:515`
  - **Impact:** Forces `+150–300+ MiB` VRAM oversubscription on tight-VRAM GPUs when `pick_ring_plan` returned `1` (already supported by `set_resident()` at `:733`).
  - **Fix:** Use `std::max(1, rplan.ring_slots)`.

---

## Batch 6 — Windows Portability, CI Lint & Niche Kernel Fusion (`5` items)

- [ ] **49. `tela.dll` calls `.string()` (`CP_ACP`) instead of `parse::utf8_from_path()` for FFmpeg, `opts.history`, & cache paths** — `native/src/engine/media.cpp:95-879`, `native/src/engine/engine.cpp:63,65,344`, `native/src/models/qwen3vl/qwen3vl_weights.cpp:672,684`
  - **Issue:** Under non-UTF-8-manifest Windows hosts (Python/ComfyUI/Node/C#), `.string()` throws `std::system_error` on CJK/Cyrillic paths and passes CP-1252 bytes to `os::Process` (which decodes UTF-8), breaking `ffmpeg`/`ffprobe` on accented paths.
  - **Fix:** Use `parse::utf8_from_path(...)` / `.native()` consistently.
- [ ] **50. Windows `conhost.exe` dumps raw ANSI escape garbage (`ENABLE_VIRTUAL_TERMINAL_PROCESSING` never enabled)** — `native/src/core/os/term.cpp:27-32`, `native/apps/tela/preview.cpp:135-144`
  - **Fix:** Enable `ENABLE_VIRTUAL_TERMINAL_PROCESSING` via `SetConsoleMode` in `init_console_utf8()`.
- [ ] **51. Windows `os::Process` uses `bInheritHandles = TRUE` without `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` or spawn mutex** — `native/src/core/os/proc.cpp:130-159,293-310`, `native/src/engine/media.cpp:600-607`
  - **Issue:** `media.cpp:600-607` (`read_clip`) spawns two `ffmpeg` processes concurrently (`std::async` audio + main-thread RGB). Inheriting sibling pipe ends prevents EOF/`ERROR_BROKEN_PIPE`, causing hangs or spurious timeout errors on Windows.
  - **Fix:** Use `STARTUPINFOEXW` + `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` (or serialize `CreatePipe` + `CreateProcessW` + `CloseHandle` under a spawn mutex).
- [ ] **52. `scripts/style_scan.py` filters `build*`/`.git*`/`.agents` on full resolved `p.parts`** — `scripts/style_scan.py:419-424`
  - **Issue:** Breaks CI under `/builds/...` or `C:\build\...` (`SELF-CHECK FAILED: scanned 0 files`) and silently skips tracked files starting with `build` (`scripts/build_codec_gazer*.sh`).
  - **Fix:** Filter only relative parent directories `p.relative_to(root).parts[:-1]`.
- [ ] **53. Niche DiT kernel gaps: RTX 5090 NVFP4 missing fused `swiglu_quant` & INT8 `:branch` LoRA drops `quant_norm`/`swiglu_quant`** — `native/src/kernels/linear/linear.cpp:159-161`, `native/src/nn/mlp.cpp:85-86,201-223`, `native/src/nn/linear.cpp:95-97`
  - **Impact:** `~5–10%` DiT tax on 5090 NVFP4 (`~43 GB/step` extra HBM); `~15–25%` slowdown on INT8 + dynamic `:branch` LoRAs (`~612 GB/step` extra HBM).
  - **Fix:** Fuse NVFP4 SwiGLU+quant epilogue on `sm_120a` and support fused `quant_norm`/`swiglu_quant` with INT8 `:branch` LoRAs.
