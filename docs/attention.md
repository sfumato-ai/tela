# Attention · design (S1-03, round 1; round 2 builds it)

One job: H3's self-attention per DiT block, `o = softmax(q kᵀ / √128) v` over the packed sequence (56 heads × 128,
S rows: text | references | audio | video), in the two numerics the default render uses today, plus the plans
S1-04 adds. Numbers marked **E1** come from `results/S1-03/e1-*.json` (RTX 3090, real dumps).

## 1. What runs today (the contract we must match)

| steps (of 6) | ComfyUI path | numerics |
|---|---|---|
| 1–2 (Spark's dense warm-up) | Lean Attention → `sageattn_qk_int8_pv_fp16_triton` (3090) · Sage CUDA `qk_int8_pv_fp8` (4090) | **sage**: k − mean(k) over all rows; Q int8, one scale per 128 rows (× sm_scale·log₂e); K int8, one scale per 64 rows; P fp16, P·V fp16-accumulated per 64-key tile then added to an fp32 accumulator; l starts at 1.0 |
| 3–6 | Spark-H3 `spark_attn` (Sol-Attn kernels, comfy-kitchen v0.2.39 + Spark patch) | **sol**: per-head reblock permutation (landmark tree on K, Q reuses it); Q and K int8 one scale per row (K mean-centred); V int8 one scale per channel; route = int8 block-centroid scores, top 20 % of video key blocks + every conditioning key block; exact tiles u8 P × s8 V with a per-tile max (P ∈ 0..255); query tail = every query row against anchor-weighted pooled K/V of its unrouted blocks |

Spark's sparse call is 9 launches plus a Python planner per layer (E1 table "kernels"):
planner (≈ eager PyTorch/Triton, every layer) → `prep_reduce_kv` → `prep_pooled_stats/quant` → `prep_q` → `prep_k`
→ (aux stream) `spark_anchor/summary_quant` → `vquant_transpose` → `sol_route` (+ `topk_select`) → `sol_exact`
→ `index_select` back to H3's order.

## 2. The kernel: one tile engine, format policies, a plan as input

Entry: S1-02's `attn::attend(Args, plan::Plan, stream)`: raw qkv rows in, attention rows out in packed
order; q/k RMSNorm + RoPE + quantization happen inside (phase A of SR-1). Two facts from E1/the source that the seam must carry:
- **Spark's reblock needs post-RoPE K.** `plan::spark()` runs before `attend()`, so the planner reads raw k (all rows) and raw q
  (the metric's sampled rows only) and applies RMSNorm + RoPE on the fly with the same device function the producer uses
  (one implementation, `kernels/norm`), no extra pass.
- **The default render does not carry statistics across steps.** With `chunk_path=none` (the workflow's setting) Spark computes
  the K mean and V scales from the current step's K/V; only the chunked path uses last step's. `Plan::stats` is therefore
  unused by the default render, and reading it would change bits.

**Contract review (`plan.h`): signed off with three changes.**
1. `Plan::order` must be **per head**: Spark's reblock permutation is `[heads, sparse rows]`, a different order per head. Make it
   `[heads, rows]` int32 = the composed index (packed row ← layout gather ← reblock), with `inverse` the same shape; the exact
   kernel's epilogue then writes straight into packed order (SR-1, phase E).
2. `Plan::sparse` cannot be one `Span`: under `joint-video` the sparse rows are the guide **and** the target video, with the target's
   audio rows between them (packed rows 2,112–6,952 and 7,196–27,942 at 0.92 MP). Replace it by `int sparse_rows`: the first
   `sparse_rows` kernel rows of `order` are sparse, the rest exact (Spark's own convention: video first, then conditioning).
3. `Plan::stats` is not read by the default render (above); keep it only for a chunked variant, never on the default path.
Raw qkv in, with RMSNorm + RoPE + quantization inside `attend()`, fits SR-1: it is phase A, and phases C–E stay inside the kernel module.

**S1-02 revision 18:39, items 6, 7, 13 (S1-03 sign-off):**
- **Item 6, row order.** The kernel works in **kernel row order, defined only by `order`**, so the engine may pack rows in any order
  (S1-04's `[text | audio | video | ref_img | ref_audio]` included). For Spark parity, `order` must reproduce Spark's layout exactly:
  sparse rows first as `[guide video in grid order | target video in grid order]` (the planner's landmark midpoints and Hilbert samples
  are taken by index over this prefix), then every exact row in ComfyUI's packed order (text, sheet, ref audio, audio). Exact rows are keys
  in shared 64-row tiles, so their order sets each tile's max and P quantization: a different order changes bits. Then the per-head
  reblock permutes the sparse prefix. No segment list reaches the kernel; `sparse_rows` says where the sparse prefix ends.
- **Item 6, mixed tiles.** Rule: **compute whole, store masked.** A query tile with at least one computed row runs whole. Rows the plan
  skips are not written (`order` entry −1 for "no store"). Keys are never skipped. Padding by `order` is not allowed inside the Spark
  region, because it moves tile boundaries and changes bits; a non-Spark variant may pad.
- **Item 6, note for S1-04's reuse cache:** Spark quantizes K with the **current step's** mean over all keys, and V with the current
  step's per-channel max. A reference K/V cache stored in the kernel's int8 operand format would bake in the anchor step's statistics.
  Store cached rows as bf16 (post-RoPE) and quantize them with the live statistics.
- **Item 7:** OK. `tile/Keys/Plan` in `kernels/attn/attn.h` with the three changes above (`order`/`inverse` `[heads, rows]`, `sparse_rows`,
  `stats` off the default path). `plan::spark()` reads `Args.qkv`, the norm weights and `rope` raw, as SR-1 phase B needs.
- **Item 13, paths** (named by the P·V instruction; QK is INT8 in all three):
  - `mma_int8_f16`: INT8 QK + FP16 P·V MMA: the dense parity path where Sage runs Triton (no `has_fp8`);
  - `mma_fp8`: INT8 QK + e4m3 P·V MMA (FP16 accumulate per tile): the dense parity path on `has_fp8` (Sage's sm_89 kernel);
  - `mma_int8`: INT8 QK + u8 × s8 P·V: Spark on every GPU, and the precision-class dense option if the owner takes it.
  Dense and Spark pick `mma_fp8` if `has_fp8`, else `mma_int8` (`mma_int8_f16` for dense through `--quant attn-dense=f16`); `--quant attn=fp4` selects `mma_fp4` for both on `sm_120`/`sm_121`.

**Dense parity route (3090):** load Triton's compiled Sage cubin on day 1 (S1-02's proposal) — the right route. Byte identity with a
Triton kernel depends on its codegen (the lane-reduction tree of `tl.sum`, how `exp2` and the final division lower, the fp16 HMMA chain
order), which a hand-written kernel can match only after reading those off the SASS. The cubin gives parity on day 1 and stays the
golden generator; our CUDA `sage` kernel (`attn-2`) replaces it once byte-identical on attn-1's goldens. Conditions: capture the cubin
for the exact specialisation Lean's call produces (BLOCK_M 128, BLOCK_N 64, HEAD_DIM 128, its warps/stages, and stride divisibility
of the strided HND views), and reproduce torch's key-mean reduction (Lean's broadcast trick) and Sage's quantizer kernel with it. The
same-math dense kernel is worth ≤ 7–9 % on the dense steps (round 1 `attnk`), so its value is parity and no Triton in the engine, not speed.
One templated kernel, ingine's `attn_lb.cu` + `kv_format.h` pattern:

- **Warp tile:** 16 query rows × 64 keys × 128 dims (Sage's and Sol's tile; attnk's 32-row design 2 bought nothing at the cap).
- **CTA:** 4 warps = one 64-row Spark block (sol) · 8 warps = one 128-row Sage Q-scale block (sage).
- **Operands:** cp.async into XOR-swizzled shared memory, 2 stages (Sol) / 3 (Sage's Triton schedule); `ldmatrix` for K and Vᵀ (Sol today issues 76 `LDS` per tile, E1 census).
- **Policies (compile-time):**
  - `QkSage` / `QkSol`: where the Q/K scales live (per block / per row) and how scores are formed (`float(acc) * (qs*ks)` vs `fma(i2f(acc), qs*ks, bias)`), in the exact op order of each reference.
  - `PvSage16` (fp16 P, fp16 per-tile accumulation + fp32 add) · `PvSol8` (u8 P × s8 V → int32 → fp32) · `PvFp8` (sm_89 only: e4m3 P × e4m3 V with FP16 accumulation per tile, SageAttention2++, then fp32 add; P scaled by a fixed 2⁸ before the cast, P-Cast 2606.06521, so sink rows cannot underflow the other keys).
  - **One P·V format per GPU and mode**, never per block (DraftAttention2 2609.32628 gained nothing from per-block precision on few-step H3).
  - `SoftSage` (running max, rescale every tile, l₀ = 1) · `SoftSol` (per-tile max with the m−20 floor, P offset 7.994 so P ≤ 255).
  - Tile list: dense range · routed list + virtual tail (bitmap groups of 64 summaries).
- **Epilogue:** `o / l`, cast, and the scatter through **one composed index table** (H3 order ← layout permutation ← reblock permutation), so no `index_select` pass after attention.

Same-math rule: `sage` mode is bit-identical to the Triton kernel on the 3090 (and to Sage's CUDA FP8 kernel on the 4090);
`sol` mode is bit-identical to `sol_exact_kernel` at Spark's plan. Bit-identity is held by copying each reference's float
op order (from its source and SASS), not by tolerance.

## 3. The Spark rewrite (SR): Spark's semantics, our kernels

Owner: "we will also have to rewrite and optimize the Spark kernel". The rewrite keeps Spark's plan (reblock permutation,
top-k route, anchor-weighted tail) and its numerics; what changes is how many passes, launches and instructions it takes.
**Semantics contract:** at the same plan the output is bit-identical to Spark's `spark_attn`, except where a row below
names a reorder tolerance (measured on the dumps against Spark's kernel; rel L2 ≤ 1e-3 and max abs ≤ 2 bf16 ulps of the
row's scale, else the bit-identical variant ships).

E1 (0.92 MP, synthetic, 3090): one Spark call = 85 ms = exact kernel 65.9 + planner 11.1 + 8 other kernels 7.7 + gather 1.0.

### SR-1 · producer: reblock, routing, summaries, anchor and tail fused
Dependencies decide the passes. Row-local work (RMSNorm+RoPE, per-row int8 scales) does not depend on the permutation;
the K mean, the V channel scales and the anchor are global sums; centroids, pooled K/V and summaries depend on the
permutation, which depends on all of K.

| phase | reads | writes | replaces (E1 ms at 0.92 MP) |
|---|---|---|---|
| A · QKV GEMM epilogue | GEMM accumulators | q, k, v bf16 in H3 order | `rms_rope` + layout gather (GEMM line) |
| B · planner, native | K (+ Q on the metric's sampled rows) | permutation per head | eager planner, ~40 launches (11.1) |
| C · quantize + pool, one CTA per (64-block, head) in permuted order | q, k, v bf16 | Q int8 + qs, K int8 + (ks, bias), Vᵀ int8, centroids, pooled K/V, anchor-weighted summaries (rki, rksb, rv) | `prep_reduce_kv`, `prep_q`, `prep_k`, `vquant_transpose`, `spark_summary_quant`, anchor (5.0) |
| D · route, one CTA per (query block, head) | block tables only | routed lists + tail bitmaps, top-k in registers | `sol_route`, `sol_topk_select` (0.9 + 1.3) |
| E · exact (SR-2) | int8 tiles | o written straight into H3 order (layout ∘ reblock index composed) | `sol_exact` + `index_select` (65.9 + 1.0) |

- **K mean and V scales** come before phase C (one tiny reduction of phase A's per-CTA partials, in Spark's summation order: per-block sums, then blocks in index order).
- **Anchor:** Spark forms it from phase C's per-block Q means, and the summaries need it. Two variants, chosen on the dumps:
  - **SR-1a, bit-identical:** phase C1 (Q, K, V → int8, block means) then C2 (K, V again → summaries): 5 tensor reads instead of Spark's 8.
  - **SR-1b, reorder:** anchor from phase A's column sums (same sum, different order): 3 reads. Ships only inside the tolerance above.
- **Planner:** a native port of landmark-tree v2 with `q_reuse_k`, judged on plan identity: the permutation must be bit-identical on the dumps (its scores are fp32 sums whose order we copy; a tie flipped by rounding is a failed test, not a tolerance).
- **Bar:** phases B–D ≤ 7.2 % of the sparse call (Sol³ 2611.32562's routing share); floor ≈ 1.4 ms for phase C (1.2 GB of q, k, v at ~850 GB/s) + ~1 ms planner. Target ≤ 4 ms against today's 19.8 ms (planner 11.1 + 8 kernels 7.7 + gather 1.0).

### SR-2 · exact kernel: from 118 toward the 151 TOPS-eq of dense INT8
Spark's `sol_exact_kernel` on sm_86 (SASS census of the installed wheel): **949 instructions per 16 × 64 warp tile** for 64 IMMA (133 IMAD, 90 LOP3, 68 IADD3 of addressing; 76 LDS; 98 I2FP), **216 registers → 2 CTAs = 8 warps per SM**. At the 300 W cap it spends 2.6 pJ per int8 op (int8 GEMM: 1.45), so the waste is in issue and latency, not the tensor cores.
- **Occupancy:** ≤ 168 registers → 3 CTAs per SM (12 warps). Prototype P1 (`__launch_bounds__(128, 3)`, 4 B spill): see § 4.
- **Operand loads:** `ldmatrix.x4` for K and Vᵀ instead of 32 + 32 per-lane `LDS.64` (same bytes, ¼ of the instructions).
- **Addressing:** each thread's 4 cp.async source/destination offsets per stage are fixed; only the routed block's base changes, so they are computed once per CTA and the per-tile cost is one IMAD.
- **Unchanged on purpose:** the per-tile max (Spark's P precision), the int32 → fp32 convert and the fp32 rescale order. Every change is schedule or addressing, so the output stays **bit-identical**.
- **Target:** ≥ 151 TOPS-eq (comfy-kitchen's dense int8 kernel on the same card and shape), exact 65.9 → ≤ 51 ms at 0.92 MP.
- **Result (S2-06, `spark/exact.cu`, same kernel on both GPUs):** 540 instructions per warp tile (949 before), bit-identical to the dumps on 9 of 9 cases on the 3090 and the 4090. 0.92 MP block 0, whole Spark call, 3090 95.5 → 83.1 ms and 28.0 → 24.2 J; 4090 38.2 → 33.0 ms and 13.5 → 11.8 J (−13 % time and energy on both). Exact kernel alone under ncu: 82.6 → 71.7 ms (3090), 14.5 → 12.1 ms at 0.5 MP (4090); tensor pipe 55 → 66 %. Not reached: the 66 ms target. What stays: `ldmatrix` for K and V^T (V^T and the summaries' V now sit in natural key order, `quantize.cu` and `summarize.cu` changed one line each; Q is loaded in K's word order), per-lane addresses hoisted, one barrier per tile, K's (scale, bias) pairs staged with the tile, loop kept rolled. What lost: 3 CTAs per SM (168 registers spill, +3 to +8 %), unrolling by 2 or 4 (+3 to +15 %), the add-2²³ int→float and u8 packing off the conversion unit (+2 to +5 % on both), `cp.async.ca` (+11 %), the L2 128 B hint (0 %). The kernel is now tensor-pipe 66 % active, 35 % issue slots busy, shared memory 72 % busy: each warp reads a whole K and V tile per 16 query rows, which only a 32-row warp would halve (needs more than 255 registers).

### SR-3 · launch shapes per GPU
- Grid (query blocks, heads), query blocks fastest: the co-resident CTAs share one head's int8 K/V (2 × S × 128 B ≈ 7.8 MB at 30K rows).
- **3090** (82 SMs, 6 MB L2, 100 KB smem/SM): 3 CTAs × 32 KB, 2 stages (3 stages would cost a CTA).
- **4090** (128 SMs, 72 MB L2): the same shape; nine heads' K/V fit in L2, so an access-policy window over the current heads is the 4090-only lever, measured with ncu's L2 hit rate.
- Phase C/D launch shapes swept by the `attn-3` package; no one-wave rounding (10⁴+ CTAs per call).

### SR-4 · the FP8 path where the 4090 wants it
- Spark's P·V is u8 × s8 INT8, which runs at the FP8-with-FP16-accumulate rate on Ada, so FP8 gives Spark no rate gain over INT8 (DraftAttention2). The code default is `mma_fp8` where `has_fp8` and `mma_int8` elsewhere; `--quant attn=fp4` selects `mma_fp4` on `sm_120`/`sm_121`.
- The 4090's FP8 is its **dense mode** (warm-up steps): its ComfyUI baseline is Sage's FP8 P·V, so `PvFp8` is the parity path, with SageAttention2++'s FP16 accumulation and P-Cast's fixed 2⁸ scale.
- Spark on FP8 only if S1-01's rate test shows INT8 IMMA slower than FP8 MMA on the 4090.

## 4. Price (E1, RTX 3090)

Hold 1, synthetic q/k/v at the workflow's 0.92 MP layout (27,942 rows; S1-01 counts 30,312 real rows), per call, one block:

| | ms | J | TOPS-eq |
|---|---|---|---|
| Sage dense (steps 1–2) | 195.4 | 57.2 | 114.5 |
| Spark call (steps 3–6) | 85.1 | 25.6 | |
| · exact kernel | 65.9 | | 118 |
| · 8 other kernels / planner / gather | 7.7 / 11.1 / 1.0 | | |
| comfy-kitchen dense int8 P·V | 148.4 | 44.9 | 151 |
| Spark all-exact int8 P·V | 178.8 | 54.9 | 125 |

Per render (2 dense + 4 Spark steps × 50 blocks): attention ≈ 36.6 s.

| lever | same math? | saving per render | share |
|---|---|---|---|
| SR-1 producer (planner + 8 kernels + gather: 19.8 → ~4 ms per call) | bit-identical (SR-1a) | −3.2 s | 8.6 % |
| SR-2 exact kernel → 151 TOPS-eq (→ 180) | bit-identical | −2.9 s (−4.5 s) | 7.9 % (12 %) |
| **SR total** | | **−6.1 to −7.7 s** | **17–21 %** |
| dense `sage` kernel (attnk A1 class) | reorder, fp32 P·V accumulate | ≤ −0.6 s | ≤ 2 % |
| dense steps on int8 P·V (owner's call, L3) | precision class | −4.7 s (kitchen kernel) | 13 % |

Kill bar (< 10 %): does not fire. Prototype P1 (3 CTAs/SM by launch bounds, 168 registers) gained 1.4 %: occupancy alone is not the
gap; the instruction mix is (Sol 949 per warp tile with 76 `LDS` and 133 `IMAD` vs comfy-kitchen's 713 with 36 `LDSM` and 9 `IMAD`).

Bars this section is priced against:
- **Routing/producer:** Sol³ (2611.32562) measures routing at 7.2 % of attention; our fused producer (phases B–D, planner included) must cost ≤ 7.2 % of the sparse call.
- **Fully-INT8 P·V on the 3090** (INT-FlashAttention 2409.16997 class), priced two ways on the same dumps: Spark's all-exact endpoint and comfy-kitchen's dense `int8_attention`, against Sage's INT8 QK + FP16 P·V, with error vs fp32 exact attention.

## 4b. Oracles (every kernel, `attn-1`)
- FP64 reference per mode on dumped rows and on synthetic shapes.
- **Long rows:** one head at ≥ 170K rows (ComfyUI issue 15263: Sage's FP8 P·V corrupts at ≥ 167K tokens), for every P·V policy.
- **Sink test:** a few keys with logits ≫ the rest (H3's text and guide rows behave this way); `PvFp8` must stay within its bar with and without the 2⁸ scale (the scale is the fix, the test proves it is needed).

## 5. Per GPU

- **sm_86 (3090, 82 SMs, 6 MB L2, 300 W):** int8 QK; dense P·V fp16 (the parity path); Spark P·V int8. Power-bound:
  time = joules / 300 W, so a lever counts only if it removes energy (operand traffic, passes, wasted tiles), not issue slots.
- **sm_89 (4090, 128 SMs, 72 MB L2, 400 W):** the same kernel; separate only where it measures a different winner:
  - dense parity path is Sage's FP8 P·V (the 4090's ComfyUI baseline), so `PvFp8` is the 4090's dense policy by device fact (FP8 MMA);
  - the 4090's FP8 candidate is SageAttention2++'s FP16-accumulate FP8 MMA (≈ 2× the FP32-accumulate instruction); S1-01's rate test decides it;
  - Spark stays int8 (INT8 = FP8-with-fp16-accumulate rate on Ada);
  - L2: K/V of one head (2 × S × 128 B int8 ≈ 5–10 MB) fits in 72 MB, so query blocks of the same head are launched together (head-major grid order) and an access-policy window is a 4090-only lever (ingine: L2 hints barely matter on the 3090).
- **Launch shapes:** grid (query blocks, heads), head-major; CTAs per SM and stages by measurement (`attn-3` package); one-wave rounding is irrelevant at 10⁴+ CTAs per call.

## Status (S2-02 handoff, 2026-11-27, branch `S2-02` at the commit of this note)
**Shipped** (`native/src/kernels/attn/`, `native/src/plan/`):
- One dense tile engine (`dense.cu`) with P·V format policies: `PvF16` (`mma_int8_f16`, 3090 default), `PvFp8` (`mma_fp8`, 4090 default), `PvInt8` (`mma_int8`, opt-in). Phase A in `prepare.cu`. Key commits: `61ea162` per-row K scale + bias, `d309919` 12-warp V-copy fix, `c771047` FP8 two-level accumulation, `cdd0798` INT8 policy, `9a154e0` signed H128 rotation of q/k, `854f4ac` head.
- Spark: native port `spark/` (pS2-02-2, bit-identical to `spark_attn` on 9/9 dumps), planner `plan/reblock.cu` (pS2-02-3), glue `46580ba` (`make_spark`, attend: gather → `run_spark` → scatter). Spark's row order = the dumped permutation (CPU test).
- Plan keys: `spark`, `spark-topk`, `spark-tau`, `spark-warmup`, `spark-min-rows`, `reuse-blocks`; `warmup_steps()`.
- L0 test `tests/l0/kernels_attn_dense.cpp`: per-head bar = reference error + BF16 floor, every launch shape bit-checked against the picked one (that check caught the 12-warp bug).

**Measured, 0.92 MP block 0** (ms / J per call; L0 on 4 dumped blocks + 3 stress inputs):
| GPU | Sage (ref) | `mma_int8_f16` | `mma_fp8` | `mma_int8` (opt-in) |
|---|---|---|---|---|
| 3090 (300 W cap) | 228-233 / 64.5 | 213-216 / 61.6, L0 7/7 | n/a | 197.6-204.5 / 57.1, L0 6/7 (b49 head 29) |
| 4090 | 61.3 / 19.5 (sm_89 FP8) | 81.2, L0 7/7 | 66.3 / 26.5, L0 7/7 | 73.0, L0 6/7 (b49 head 30) |

**Learned:**
- The 3090 is power-bound: time = J / 300 W. Our joules are ~2 % under Sage's. Fewer instructions (−34 %) and pipe overlap (lookahead) did not pay. FP16 per-tile accumulation was dead on the 3090 (66.2 vs 63.7 J).
- sm_89's E4M3 MMA keeps ~22 bits in its "FP32" accumulator: each tile sums fresh, then FP32 into o.
- The H128 rotation is the big quality lever (block 49 worst head 0.284 → 0.069).
- Per-tile K scales after rotation: dead.

**Open:**
- **SR-2:** done, see § 3 (540 instructions per tile, −13 % time and energy per Spark call on both GPUs). Open inside it: a 32-row warp (registers), a 4090 L2 access-policy window (L2 is not the limit there: DRAM 6 %).
- **4090 FP8 gap:** 66.3 vs 61.3 ms. It is not bound by the MMA rate: FP16 accumulation (2× rate) was slower, 69.3 ms. ncu the kernel on the 4090 next.
- **`mma_int8` Q·K limit:** one block-49 head per GPU stays over comfy-kitchen's bar. Emulation: K-only quantization gives 4.70e-2 vs the bar's 4.59e-2. Try comfy-kitchen's idea: subtract a sampled representative key only when it shrinks the range. Then L1/L2/L4 (opt-in until the owner watches renders).

**Next 3 steps:**
1. SR-2 follow-ups (above), or SR-1 (producer fusion: planner + 8 launches = 19.8 ms of the 3090 call).
2. ncu of `mma_fp8` on the 4090; fix the gap to Sage.
3. The representative-key test for `mma_int8`, then its L1/L2 with S2-01's harness.

