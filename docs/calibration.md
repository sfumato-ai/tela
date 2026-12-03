# Full-Hessian Coupled HSVDQuant + Hadamard-Domain GPTQ & Per-Modality Audio-Video Calibration

This document details the quantization mathematics, empirical activation/Hessian capture, **per-modality Audio+Video balancing**, ablation studies, and reproducible calibration recipes behind the pre-calibrated INT4/W4A8 checkpoints and activation scales published at [**`sfumato-ai/MiniMax-H3-INT4`**](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4):

| Published Artifact (`sfumato-ai/MiniMax-H3-INT4`) | Size | Base / Role | Calibration |
|---|---:|---|---|
| [**`dit/minimax-h3-ref2va-int4.safetensors`**](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-ref2va-int4.safetensors) | `11.77 GB` | `Ref2VA` 6-step (`Singularity v1.3`) | 18-clip Full-Hessian HSVDQuant + Hadamard-GPTQ (`g=256, r=32, T=3`) |
| [**`dit/minimax-h3-fl2va-int4.safetensors`**](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-fl2va-int4.safetensors) | `11.78 GB` | `FL2VA` 25-step base T2V/I2V/Speech (`minimax_h3_fl2va_pruned_int8_convrot`) | **Per-modality Audio+Video balanced** Full-Hessian (`λ=0.15`, `av15_c4`); **50/50 resident on 24 GB even at 15–25 s** |
| [**`calibration/h3-act-scales.safetensors`**](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/calibration/h3-act-scales.safetensors) | `3.24 MB` | Bundled default (`native/assets/h3-act-scales.safetensors`) | Audio+Video modality-balanced RMS scales (`av15_c4`, cap `≤ 4×`; prior video-only revision in HF Git history) |

Each quantized weight file (`group_size = 256`, Walsh-Hadamard `H_256`, rank `r = 32`, signed INT4 `[-8, +7]`) runs **both** native `tela` kernels with zero conversion and `1.02–1.24 s` load time:

- **`--quant dit=w4a8` (`W4A8` High Quality):** `s8×s4→s32` Tensor Core GEMM (`408–424 TOPS` on RTX 4090, `0` spills), closing **73–74%** of the remaining Step 5–6 fine-detail gap vs `INT8` and cutting static background temporal flicker by **`−31.6%`**
- **`--quant dit=w4a4` (`W4A4` Fast):** `s4×s4→s32` Tensor Core GEMM (`1,003.8 TOPS` isolated on RTX 4090, `0` spills)

---

## 1. Why Diagonal Activation Scales Alone Fail on MiniMax-H3

Early W4A4 SmoothQuant + SVDQuant pipelines calibrated diagonal per-channel activation scales (`x_rms`) from a narrow set of indoor Ref2VA clips and quantized the post-SVD residual via round-to-nearest (RTN). Auditing all **200 linear layers** (`1,621,504` input channels) across a broad **18-clip multi-domain calibration suite** exposed two major failure modes:

1. **Extreme SwiGLU (`mlp.fc2`) Outlier Blind Spots (up to `73.63×`):**
   Comparing diverse 18-clip FP64 activation RMS (`v2`) against narrow single-domain scales (`v1`) showed that **84 / 200 layers** contained channels where true activation RMS exceeded `v1` by **> 2×**, concentrated in `mlp.fc2` after DualSwiGLU:

   | Layer Family (50 Layers Each) | Mean Cos Sim (`v2` vs `v1`) | Median `v2/v1` | Mean p99 Sym Ratio | Max `v2/v1` Spike |
   |---|---:|---:|---:|---:|
   | `attn.qkv_proj` (`21504 × 5376`) | `0.99777` | `0.974` | `1.246×` | `3.20×` |
   | `attn.out_proj` (`5376 × 7168`) | `0.99248` | `0.986` | `1.559×` | `3.34×` |
   | `mlp.fc1` (`28672 × 5376`) | `0.99741` | `0.976` | `1.243×` | `2.22×` |
   | **`mlp.fc2` (`5376 × 14336`, post-SwiGLU)** | **`0.97196`** | `0.986` | **`2.321×`** | **`73.63×`** |
   | **All 200 Layers (`1.62M` channels)** | **`0.98991`** | `1.087×` (sym p50) | **`1.930×`** (p99.9: `3.815×`) | **`73.63×`** |

   Top uncovered SwiGLU blind spots in `v1`:
   - `blocks.1.mlp.fc2` ch `1756`: `0.1006 → 7.4062` (**`73.63×`**)
   - `blocks.3.mlp.fc2` ch `9399`: `0.3301 → 18.6250` (**`56.43×`**)
   - `blocks.5.mlp.fc2` ch `4233`: `0.1543 → 7.2812` (**`47.19×`**)
   - `blocks.23.mlp.fc2` ch `5844`: `1.5156 → 43.0000` (**`28.37×`**)
   - `blocks.19.mlp.fc2` ch `13879`: `0.5312 → 14.6875` (**`27.65×`**)

   Those missed channels caused severe out-of-distribution collapse on dark/high-contrast scenes (e.g., `ood02_tokyo_neon` dropped to `13.81 dB` PSNR with `v1`, jumping **`+4.57 dB`** to `18.38 dB` simply by upgrading to multi-domain `v2` scales; `calibration/h3-act-scales.safetensors` / `native/assets/h3-act-scales.safetensors` further extends `v2` with Audio+Video balancing — see Section 5).

2. **Cross-Channel Covariance & Uncoupled SVD+RTN Error:**
   Diagonal `x_rms` ignores off-diagonal feature correlations in `H = E[X^T X]`, and unweighted SVD spends its 32 BF16 low-rank components reconstructing weight directions that carry low activation energy while leaving high-energy correlated residuals quantized by naive RTN.

### Base Scales vs. LoRA-Folded Scales Finding

We also measured `x_rms` with `Pika 1.0 + RealismSlider 1.5` active. While 44 of 50 blocks agreed closely (`mean cos_sim = 0.99723`), the final 6 blocks (`blocks.44..49.mlp.fc2`) exhibited **3.4–4.5×** SwiGLU spikes (`blocks.46.mlp.fc2 ch=13126: 61.0 → 272.0`; `blocks.47.mlp.fc2 ch=5586: 86.5 → 304.0`). Migrating those `300+` late-block spikes directly into `smooth_scale` inflated `w_scale` (`> 7.3`) and degraded `crush-092mp` free-run error (`0.3853` vs **`0.2855`** using base `v2` scales). Consequently, **one single base `h3-act-scales.safetensors` (`diverse-v2`) is strictly optimal for both base weights and LoRA-folded/branched stacks.**

---

## 2. Calibration Dataset & Held-Out Evaluation Split

> **Note:** The raw 18-clip calibration inputs, packed `30 GB` FP32 upper-triangle Hessians, and manifests are archived privately in `sfumato-ai/tela-calibration-suite`. The derived `3.24 MB` modality-balanced activation scales ship directly in `native/assets/h3-act-scales.safetensors` ([`calibration/h3-act-scales.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/calibration/h3-act-scales.safetensors)) alongside both `11.77–11.78 GB` checkpoints (`dit/minimax-h3-ref2va-int4.safetensors` + `dit/minimax-h3-fl2va-int4.safetensors`) at [`sfumato-ai/MiniMax-H3-INT4`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4).

### 18-Clip Multi-Domain Calibration Suite (`295.3M` Token Evaluations)

All 18 calibration clips were encoded with `quant=text=int8` (Qwen3-VL 32B) and sampled across all **6 denoising timesteps** (`knots = [1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0]`, Spark `2d/20%`, `dit=int8`):

- **10 Real Ref2VA clips (`0.50 MP`, 73 frames each):** indoor portraits, bright daylight cafe/hand motion, high-contrast dark outfits, reflective car interiors, low-light night dashboard, alpine mountain daylight, macro specular beauty, fast handheld action, and rapid occlusion/reframing.
- **8 Extreme-Domain clips (`5–22` frames):** dark neon cyberpunk midnight street, high-luminance sunlit snow glacier, studio macro wire-glasses portrait, 2D cel-shaded anime sunset, sharp-line architectural interior, coastal ocean caustics, high-frequency crisp typography/marquee signs, and 5-frame fast outdoor pan.
- **Total captured statistics:** **`1,476,690` tokens per linear layer × 200 layers = `295,338,000` token evaluations**, accumulating exact FP64 per-channel `sum_sq[j]` alongside full `[K, K]` empirical Gram matrices `H = (1/N_tok) X^T X` (`max |sqrt(H[j,j]) - x_rms_fp64[j]| / x_rms_fp64[j] = 6.68 × 10⁻⁵`).

### 3 Strictly Held-Out OOD Evaluation Clips (Never Seen During Calibration)

| Eval ID | Clip | Domain | Resolution / Frames | Role |
|---|---|---|---|---|
| `E0` | `crush-092mp` | Official `h3-validate` gate (`default.txt`) | `0.92 MP` (73 f) | In-distribution 6-step teacher-forced + free-run gate vs BF16 oracle |
| `E1` | `ood01_aqm` | Held-out real Ref2VA riverboat clip | `0.50 MP` (73 f) | Pure-base OOD latent `rel_l2` + decoded RGB PSNR/SSIM vs `dit=int8` |
| `E2` | `ood02_tokyo_neon` | Held-out dark rainy Tokyo neon alley | `960×544` (39 f) | Extreme low-light / neon OOD stress test |
| `E3` | `ood03_clip2` | Held-out unseen subject + outdoor action | `0.50 MP` (73 f) | Unseen identity + unseen motion generalization |

---

## 3. Mathematical Formulation (`native/src/kernels/linear/hessian_gptq.cu`)

For each of the 200 DiT linear projections $W \in \mathbb{R}^{N \times K}$ with empirical Hessian $H = \frac{1}{N_{\text{tok}}} X^T X \in \mathbb{R}^{K \times K}$ and BF16 activation RMS $x_{\text{rms}} \in \mathbb{R}^K$:

1. **Exact ConvRot-256 Unrotation & Optional LoRA Folding:**
   Base INT8 checkpoints store weights pre-rotated by $H_{\text{conv}} = (H_4 / 2)^{\otimes 4}$ (`convrot_groupsize=256`). We dequantize $W = (W_{\text{i8}} \cdot \text{scale}) H_{\text{conv}}$ and optionally fold BF16 LoRAs via $W \leftarrow W + (\text{strength} \cdot \alpha / r) B A$ (verified to $\le 1$ BF16 ULP against the C++ runtime).

2. **RMS SmoothQuant ($\alpha = 0.5$, Runtime-Exact BF16 $s$):**
   $$w_{\text{rms}}[j] = \max\!\left(\sqrt{\frac{1}{N}\sum_{i=1}^{N} W_{ij}^2},\; 10^{-5}\right), \qquad s = \operatorname{bf16}\!\left(\operatorname{clamp}\!\left(\frac{\sqrt{\max(x_{\text{rms}}, 10^{-5})}}{\sqrt{w_{\text{rms}}}},\; 10^{-3},\; 10^{3}\right)\right)$$
   Transform weight and Hessian into smoothed coordinates:
   $$W_s = W \operatorname{diag}(s), \qquad H_s = \operatorname{diag}(s^{-1})\, H\, \operatorname{diag}(s^{-1}).$$

3. **Damped Cholesky Square-Root Factor:**
   $$H_d = H_s + \lambda \cdot \overline{\operatorname{diag}(H_s)}\, I \quad (\lambda = 0.01), \qquad H_d = L L^T$$
   The exact expected output MSE is then the Frobenius norm in $L$-whitened coordinates:
   $$\mathbb{E}\!\left[\|(W_s - \widehat{W}_s)\, x_s\|_2^2\right] = \operatorname{tr}\!\left((W_s - \widehat{W}_s)\, H_d\, (W_s - \widehat{W}_s)^T\right) = \|(W_s - \widehat{W}_s)\, L\|_F^2.$$

4. **Hadamard-Domain Hessian & Group-ActOrder ($G = 256$):**
   Let $H_G$ be the block-diagonal normalized Walsh-Hadamard transform ($H_G^T = H_G,\; H_G^2 = I$). Form $H_{\text{rot}} = H_G^T H_d H_G$. Because $H_G$ is orthogonal, minimizing $\operatorname{tr}((R_{\text{rot}} - Q_{\text{rot}}) H_{\text{rot}} (R_{\text{rot}} - Q_{\text{rot}})^T)$ in Hadamard space is **exact** in output space. We permute the $K / 256$ groups by descending group Hessian energy $\sum_{j \in g} (H_{\text{rot}})_{jj}$ (**Group-ActOrder**), compute $H_{\text{inv}} = \operatorname{cholesky}(H_{\text{rot}}^{-1},\, \text{upper=True})$, and un-permute after quantization (zero runtime cost).

5. **Coupled Alternating Full-Hessian HSVDQuant + Hadamard-GPTQ ($r = 32,\; T = 3$):**
   Following HSVDQuant ([`arXiv:2610.11315`](https://arxiv.org/abs/2610.11315)):
   - Initialize $(L_1^{(0)}, L_2^{(0)}) = \operatorname{HSVD}_r(W_s, L)$ via randomized SVD ($q = r + 32 = 64$, `niter = 6`, FP64 Gram eigensolver) on $W_s L$, triangular back-solve $L_2 L = \sqrt{S}\, V^T$, rank-1 norm balancing, and exact BF16 round-trip.
   - For $t = 0, \dots, T - 1$:
     1. Rotate residual: $R_{\text{rot}} = \bigl(W_s - \operatorname{bf16}(L_1^{(t)})\operatorname{bf16}(L_2^{(t)})\bigr) H_G$.
     2. For each group $g = 0, \dots, K/256 - 1$ in Group-ActOrder:
        - **Per-(row, group) optimal `clip_w` search:** 10-point grid $c \in \{0.76, 0.80, 0.84, 0.87, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00\}$ choosing exact FP16 `w_scale` minimizing $\sum_{j \in g} (H_{\text{rot}})_{jj} (R_{\text{rot},j} - Q_j)^2$.
        - **Block-wise GPTQ (`blocksize = 256`):** sequential quantization to signed `[-8, +7]` with intra-group Cholesky error compensation, followed by a single lazy GEMM batch update to all remaining groups.
     3. Inverse rotate $Q^{(t)} = Q_{\text{rot}}^{(t)} H_G$ and **refit exact Hessian-weighted rank-32 BF16 factors** $(L_1^{(t+1)}, L_2^{(t+1)}) = \operatorname{HSVD}_r(W_s - Q^{(t)}, L)$ so the low-rank branch absorbs the exact remaining Hessian-weighted quantization error.

### 16-Layer Ablation (`blocks 0, 15, 30, 49`, RTX 4090)

| Configuration | Mean Baseline RTN Error ↓ | Mean Final Error ↓ | Error Reduction | Wall Time (16 L) |
|---|---:|---:|---:|---:|
| Natural order, `T = 1` | `0.09244` | `0.03716` | `−59.80%` | `15.1 s` |
| Natural order, `T = 2` | `0.09244` | `0.03710` | `−59.86%` | `22.5 s` |
| Group-ActOrder, `T = 2` | `0.09244` | `0.03640` | `−60.63%` | `22.5 s` |
| **Group-ActOrder, `T = 3` (Selected)** | `0.09244` | **`0.03635`** | **`−60.68%`** | `30.1 s` (`6.7 min` for all 200 L) |

---

## 4. Quantitative A / B / C Gate Results

All three variants below execute on the **identical `g=256, r=32` W4A4 runtime kernel** on RTX 4090 (`0.1%` runtime difference — pure mathematical accuracy gain):

### Headline Summary

| Benchmark / Metric | (A) Old `v1` Scales + Fast C++ | (B) Diverse `v2` Scales + Fast C++ | **(C) GOLD: Diverse `v2` + Full-Hessian HSVD + Hadamard-GPTQ** | (C) vs (A) | (C) vs (B) |
|---|---:|---:|---:|---:|---:|
| **200-Layer Mean Hessian Error** `‖(W−Ŵ)L‖_F / ‖WL‖_F` ↓ | — | `0.07872` (base RTN) | **`0.03410`** | — | **`−56.69%` (`2.31×`)** |
| **In-Dist `crush-092mp` Free-Run `rel_l2`** ↓ | `0.405515` | `0.302185` | **`0.285478`** | **`−29.6%`** | **`−5.5%`** |
| **In-Dist `crush-092mp` TF Step 1–6 Mean `rel_l2`** ↓ | `0.057429` | `0.057727` | **`0.050029`** | **`−12.9%`** | **`−13.3%`** |
| **3-Clip Held-Out OOD Mean Latent `rel_l2`** ↓ | `0.4740` | `0.4134` | **`0.3714`** | **`−21.6%`** | **`−10.2%`** |
| **3-Clip Held-Out OOD Mean RGB PSNR** ↑ | `17.39 dB` | `18.35 dB` | **`20.52 dB`** | **`+3.13 dB`** | **`+2.17 dB`** |
| **3-Clip Held-Out OOD Mean RGB SSIM** ↑ | `0.5962` | `0.6239` | **`0.6918`** | **`+0.0956`** | **`+0.0679`** |
| **DiT 6-Step Runtime (`crush-092mp`, 4090)** | `24.46 s` | `24.53 s` | **`24.56 s`** | `+0.4%` | `+0.1%` |

### Per-Family 200-Layer Hessian Error (Pure Base MiniMax-H3)

| Layer Family (50 Layers Each) | Unweighted SVD + RTN (`clip=0.90`) ↓ | **Full-Hessian HSVD + Hadamard-GPTQ** ↓ | Reduction |
|---|---:|---:|---:|
| `attn.qkv_proj` (`21504 × 5376`) | `0.06237` | **`0.02482`** | **`−60.20%` (`2.51×`)** |
| `attn.out_proj` (`5376 × 7168`) | `0.09039` | **`0.03360`** | **`−62.82%` (`2.69×`)** |
| `mlp.fc1` (`28672 × 5376`) | `0.08241` | **`0.03299`** | **`−59.96%` (`2.50×`)** |
| `mlp.fc2` (`5376 × 14336`) | `0.07970` | **`0.04496`** | **`−43.58%` (`1.77×`)** |
| **All 200 Layers Mean** | **`0.07872`** | **`0.03410`** | **`−56.69%` (`2.31×`)** |

### Per-Clip Held-Out OOD Breakdown (Pure Base vs `dit=int8` Oracle)

| Held-Out Clip | Variant | Latent `rel_l2` ↓ | Decoded RGB PSNR ↑ | Decoded RGB SSIM ↑ |
|---|---|---:|---:|---:|
| **`ood01_aqm`** (real Ref2VA, 73 f) | (A) Old `v1` + Fast C++ | `0.2952` | `22.85 dB` | `0.7623` |
| | (B) Diverse `v2` + Fast C++ | `0.3235` | `21.57 dB` | `0.7547` |
| | **(C) GOLD Full-Hessian GPTQ** | **`0.2646`** | **`23.60 dB`** | **`0.7926`** |
| **`ood02_tokyo_neon`** (dark neon, 39 f) | (A) Old `v1` + Fast C++ | `0.5700` | `13.81 dB` | `0.4683` |
| | (B) Diverse `v2` + Fast C++ | **`0.3483`** | **`18.38 dB`** | `0.5780` |
| | **(C) GOLD Full-Hessian GPTQ** | `0.4558` | `17.33 dB` | **`0.6097`** |
| **`ood03_clip2`** (unseen subject, 73 f) | (A) Old `v1` + Fast C++ | `0.5569` | `15.52 dB` | `0.5580` |
| | (B) Diverse `v2` + Fast C++ | `0.5684` | `15.09 dB` | `0.5389` |
| | **(C) GOLD Full-Hessian GPTQ** | **`0.3938`** | **`20.63 dB`** | **`0.6731`** |

---

## 5. Per-Modality Audio-Video Calibration (`FL2VA` INT4 / W4A8)

In MiniMax-H3's unified joint audio-video DiT, video and audio tokens share all **200 linear layers** (`50 blocks × {qkv_proj, out_proj, fc1, fc2}`), yet `Kind::audio` represents only **`~1%`** of total sequence tokens (`~17,568` tokens/layer across 6 diverse speech + SFX clips vs. `1.48M` video tokens). As a result, standard video-only calibration (`v2` / `H_v`) severely starves audio channels:

- **Severe modality mismatch & late-block SwiGLU blind spots:** Cosine similarity between pure audio `x_rms` and video-only `v2` `x_rms` is only **`0.59–0.74`** across all 200 linear layers, with **`25×–52×` SwiGLU blind spots** in `blocks.41..49.mlp.fc2` (up to `2,589.5` vs. `68.0` on `blocks.49.mlp.fc2 ch=6861`).
- **Lip-sync collapse under video-only `H_v`:** In full-Hessian `FL2VA` quantization (`g=256, r=32, T=3`), video-only `H_v` yields **`3.0×` higher audio Hessian error** (`0.10454` vs. `0.03511` video) and causes lip-sync collapse on held-out speech (`+416.7 ms` lag, `4` audio bursts on `d02_male`).
- **Per-modality balanced recipe (`av15_c4`):** We combine trace-normalized video and pure-audio Hessians at the **`λ = 0.15` Pareto knee**:
  $$H_{\text{bal}} = \frac{H_v}{\operatorname{tr}(H_v)} + 0.15\,\frac{H_a}{\operatorname{tr}(H_a)}$$
  paired with ratio-capped audio-balanced diagonal SmoothQuant scales (`av15_c4`, ratio capped `≤ 4×` to prevent `w_scale` inflation; published at [`calibration/h3-act-scales.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/calibration/h3-act-scales.safetensors) and bundled as `native/assets/h3-act-scales.safetensors`).

| `FL2VA` Full-Hessian Calibration (`g=256, r=32, T=3`) | Video Hessian Error ↓ | Audio Hessian Error ↓ | Held-Out Speech (`d02_male`) | Footprint & Residency |
|---|---:|---:|---|---|
| Video-only Hessian `H_v` (`v2` scales) | `0.03511` | `0.10454` (`3.0×` worse) | Collapse (`+416.7 ms` lag, `4` bursts) | `11.78 GB` |
| **Per-Modality Balanced `H_bal` (`λ = 0.15`, `av15_c4`)** | **`0.03622`** (`+3.2%`) | **`0.03272` (`−68.7%` / `3.19×`)** | **INT8-grade (`−32.8 ms` lag, `0` bursts, `+16%` FaceSharp)** | **`11.78 GB` (50/50 resident on 24 GB at 15–25 s)** |

The resulting **`11.78 GB`** checkpoint ([`dit/minimax-h3-fl2va-int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/blob/main/dit/minimax-h3-fl2va-int4.safetensors)) drives **both** `--quant dit=w4a8` and `--quant dit=w4a4` with zero conversion, and the bundled `avbal` scales also improve `crush-05mp` Ref2VA W4A8 free-run `rel_l2` (`0.4859 → 0.4562`).

---

## 6. How `W4A8` Closes 73–74% of the Remaining Detail Gap (Zero Re-Calibration)

Even with optimal Full-Hessian 4-bit weights, 4-bit dynamic activation quantization (`A4`, 16 levels per `H_256` group) dominates fine-detail error during the final low-noise denoising steps (`Step 5` and `Step 6`).

Passing `--quant dit=w4a8` executes the **exact same `11.77–11.78 GB` INT4 checkpoint** through `tela`'s native `s8×s4→s32` Tensor Core path (`int4_quant.cu` + `w4a8_gemm.cu`), quantizing post-Hadamard activations to symmetric **INT8 (`[-127, +127]`)** while keeping weights 4-bit in HBM:

| Mode (`crush-092mp`, RTX 4090) | DiT VRAM | Free-Run `rel_l2` ↓ | TF Step 1 ↓ | TF Step 5 ↓ | TF Step 6 ↓ | `sample_ms` |
|---|---:|---:|---:|---:|---:|---:|
| `dit=int8` (Oracle) | `21.0 GB` | `0.1795` | `0.00346` | `0.05045` | `0.03276` | `28.06 s` |
| **`dit=w4a8` (Folded Gold)** | **`11.9 GB`** | **`0.2772`** | **`0.00581`** | **`0.05732`** | **`0.03881`** | `33.43 s` |
| `dit=w4a4` (Folded Gold) | `11.9 GB` | `0.3111` | `0.00810` | `0.07565` | `0.05617` | `24.23 s` |

On Step 5 and Step 6, `W4A8` eliminates **73–74%** of the gap between `W4A4` and `INT8` at the **identical `11.9 GB` VRAM footprint**, and on the `8.71 s` `swap_00270` Ref2VA benchmark it cuts static background temporal flicker by **`−31.6%`** (`0.470` vs `0.687` L1).

---

## 7. Reproducible Calibration Commands

### Fast Local Self-Contained Export (`tela quantize`)

Produces a ready-to-load `11.77–11.78 GB` self-contained INT4 checkpoint in roughly 25 s on an RTX 4090 using the bundled Audio+Video balanced `avbal` activation scales (`native/assets/h3-act-scales.safetensors`), Tikhonov-damped HSVD, 10-point weighted clip search, and Diagonal Hadamard-256 GPTQ, with optional LoRA folding:

```bash
# Pure base export (works with runtime :branch LoRAs)
tela quantize \
  --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  -o minimax-h3-ref2va-int4.safetensors

# Custom LoRA-folded export
tela quantize \
  --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 \
  --lora MMH3-RealismSlider-V1.safetensors:1.5 \
  -o minimax-h3-pika-int4.safetensors
```

### Native C++ Full-Hessian Capture & Calibration (`--capture-hessians` + `--hessians`)

Capture empirical `[K, K]` Hessians (`block_00.bin .. block_49.bin`, `manifest.json`, and `h3-act-scales.safetensors`) directly during `tela render` runs with zero Python dependencies. Capture uses less than 1 GB of extra VRAM, writes `20–30 GB` of packed FP32 upper triangles to disk, accumulates across runs, and separates video and audio streams automatically:

```bash
# Capture Hessians across calibration prompts (accumulates if directory exists)
while IFS= read -r p; do
  [[ -z "$p" || "$p" == \#* ]] && continue
  tela render --checkpoint Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
    --quant dit=int8 --capture-hessians ./calib_hessians \
    --prompt "$p" -o /tmp/calib_sample.mp4
done < docs/calibration/video_audio_prompts.txt

# Native C++ Full-Hessian INT4 export (~60 s compute / ~98 s wall on RTX 4090, zero Python)
tela quantize \
  --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --format int4 --hessians ./calib_hessians \
  -o minimax-h3-ref2va-int4.safetensors

# Native C++ Full-Hessian NVFP4 v2 (+r=32 SVDQuant) export (Blackwell sm_120)
tela quantize \
  --in Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors \
  --format nvfp4 --hessians ./calib_hessians \
  -o minimax-h3-ref2va-nvfp4.safetensors
```

To fold LoRAs during native Full-Hessian calibration, pass repeatable `--lora path:strength:fold` flags.

### Running the Calibrated Checkpoints in `tela`

```bash
# FL2VA 25-step Base T2V + Synchronized Speech (11.78 GB Audio+Video balanced; 50/50 resident at 15-25 s)
# Use --quant dit=w4a8 (HQ) or --quant dit=w4a4 (W4A4 fast) on the exact same file!
tela render --checkpoint minimax-h3-fl2va-int4.safetensors \
  --quant dit=w4a8 --quant vae-video-dec=int8 \
  --spark on --spark-topk 0.15 --spark-warmup 0.12 \
  --step-cache tea --step-cache-thresh 0.30 \
  --lora none --sampler euler --cfg 1.0 --shift 6/3 \
  --size 736x1312 --frames 362 --audio generate \
  --prompt @speech_15s_prompt.txt -o fl2va_w4a8.mp4

# Ref2VA Fast W4A4
tela render --checkpoint minimax-h3-ref2va-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --lora MMH3-RealismSlider-V1.safetensors:1.5:branch \
  --ref face.png --ref guide.mp4 --prompt @prompt.txt \
  --quant dit=w4a4 -o out_w4a4.mp4

# Ref2VA High-Quality W4A8 (exact same checkpoint file!)
tela render --checkpoint minimax-h3-ref2va-int4.safetensors \
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch \
  --lora MMH3-RealismSlider-V1.safetensors:1.5:branch \
  --ref face.png --ref guide.mp4 --prompt @prompt.txt \
  --quant dit=w4a8 -o out_w4a8.mp4
```
