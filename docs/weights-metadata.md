# Weight metadata: the `tela.*` schema

Every `tela quantize` export writes two metadata layers into `__metadata__` of the `.safetensors` file:

- the **legacy un-namespaced keys** (`format`, `group_size`, `rank`, `calibrator`, …) that every `0.5.x` reader and every published `sfumato-ai` checkpoint already uses, and
- the **namespaced `tela.*` layer**, schema version `1`, written beside them and derived from the same values.

Keys are flat dotted strings in the `general.*` / `<arch>.*` style of [GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md): no nested JSON-in-JSON strings, no escaping, no extra parse step in C++. The goal is one self-describing file that a reader can trust without consulting a sibling `config.json`, and without inheriting any Comfy-Org repackaging dialect.

> Status: the writer ([#430](https://github.com/sfumato-ai/tela/pull/430)) and the CPU schema-pinning test are in. Readers keep treating the legacy keys as authoritative through `0.9.x` and switch preference to `tela.*` at `1.0.0`, per [#99](https://github.com/sfumato-ai/tela/issues/99).

---

## 1. Keys Written on Every Export

| Key | Value | Source |
|---|---|---|
| `tela.schema` | `"1"` | `quant_schema.h` |
| `tela.version` | build version, e.g. `0.5.23` | `TELA_VERSION` macro |
| `tela.family` | `"h3"` for the MiniMax-H3 DiT | `quant_schema.h` |
| `tela.role` | `"dit"` | `quant_schema.h` |
| `tela.quant.format` | `nvfp4` \| `tela_w4a4_v1` \| `h3_svdquant_w4a4_v1` | resolved quant format |
| `tela.quant.hadamard` | `none` \| `walsh` \| `16` | `nvfp4` label, or `walsh` for INT4 |
| `tela.quant.rank` | SVD rank, `0` when unused | `QuantConfig::max_rank` |

`tela.version` and every `tela.arch.*` value are read from the build macro and `models/h3/config.h`; nothing is a hardcoded literal, so a schema cannot drift away from the binary that wrote it.

### Architecture (`tela.arch.*`)

| Key | Meaning |
|---|---|
| `tela.arch.blocks` | transformer blocks |
| `tela.arch.refiner_blocks` | refiner blocks (`0` when the family has none) |
| `tela.arch.hidden` | hidden width |
| `tela.arch.heads` | attention heads |
| `tela.arch.head_dim` | per-head width |
| `tela.arch.ffn` | FFN width |
| `tela.arch.text_dim` | text conditioning width |
| `tela.arch.latent_channels` | VAE latent channels |
| `tela.arch.patch` | spatial patch size |
| `tela.arch.audio_streams` | audio streams |

### Quant-specific keys

| Key | When | Meaning |
|---|---|---|
| `tela.quant.group_size` | INT4 only | weight group size (`256`) |
| `tela.quant.calibrator` | INT4 only | `native_full_hessian_gptq` \| `native_hsvd_diag_gptq` \| `native_hsvd_rtn` |
| `tela.quant.block_size` | NVFP4 only | block elements per scale (`16`) |
| `tela.quant.svd_rank` | NVFP4 only | SVD rank (same value as `tela.quant.rank`) |
| `tela.quant.calibration` | NVFP4 only | calibration set name |
| `tela.quant.av_lambda` | only with `--hessians` | audio/video Hessian balance |
| `tela.quant.keep_int8_blocks` | only with `--keep-int8-blocks` | block ranges kept in ConvRot-256 INT8 |

`tela.source` and `tela.license` are **not** emitted today. There is no explicit input for them on `tela quantize`, and guessing an upstream repo or an SPDX tag would poison the very field that is supposed to be authoritative; they stay absent until a flag supplies them.

---

## 2. The Legacy Layer Stays Byte-Compat

The un-namespaced keys keep their exact positions and values, so a `0.5.x` reader loading a freshly quantized file behaves exactly as before, and the published `sfumato-ai/MiniMax-H3-INT4`, `-NVFP4` and `Viggle-Remake-*` checkpoints stay compatible without a re-download.

| INT4 legacy key | Mirrored by |
|---|---|
| `format` (`tela_w4a4_v1` / `h3_svdquant_w4a4_v1`) | `tela.quant.format` |
| `hadamard` (`walsh`) | `tela.quant.hadamard` |
| `rank` | `tela.quant.rank` |
| `group_size` | `tela.quant.group_size` |
| `calibrator` | `tela.quant.calibrator` |
| `av_lambda` | `tela.quant.av_lambda` |
| `keep_int8_blocks` | `tela.quant.keep_int8_blocks` |

| NVFP4 legacy key | Mirrored by |
|---|---|
| `format` (`nvfp4`) | `tela.quant.format` |
| `hadamard` | `tela.quant.hadamard` |
| `svd_rank` | `tela.quant.svd_rank` |
| `block_size` | `tela.quant.block_size` |
| `calibration` | `tela.quant.calibration` |
| `av_lambda`, `keep_int8_blocks` | same keys under `tela.quant.*` |

Keys with no `tela.*` counterpart stay legacy-only on purpose: `self_contained`, `scale_dtype`, `cache_tag`, `weight_scale_search`, `act_scales`, `group_actorder`, and the INT4 solver knobs (`clip_w`, `damping`, `diag_gptq`, `gamma`, `iters`, `smooth_alpha`, `smooth_stat`, `symmetric_7`). They describe *how* the file was produced, not *what* it is.

`native/tests/cpu/quant_metadata.cpp` pins the exact key set for both formats with a sorted comparison, asserts every added key is `tela.`-prefixed so the legacy set can never be displaced, and checks `tela.version` / `tela.arch.*` against the build macro and the config constants.

---

## 3. Which Weight Dialects Load

`tela` loads official upstream BF16/INT8 checkpoints, canonical `tela` quantized exports, and a small, explicitly verified set of Comfy-Org repackagings. Everything outside that set fails at load with a named error; nothing is silently dequantized into garbage.

| Dialect | Behaviour |
|---|---|
| INT8 embeddings with ConvRot-256 | `comfy_quant` on `embed_tokens` must be `convrot: true` with `convrot_groupsize: 256`; `quant::verify_convrot_256()` re-checks the file, and the rotation is undone at dequant. Rejected when `hidden % 256 != 0` or the JSON is malformed / `convrot` is not a boolean |
| INT4 / NVFP4 text encoder (`w4a8`) | `w_scale` group size `64`, `128` or `256`; anything else throws |
| Tensor prefixes | `model.*` and `model.language_model.*` both resolve; hybrid files that keep `model.visual.*` load under `model.` |
| 16-entry LUT codebooks (`weight_codebook`, `weight_s_channel`) | no reader; re-export through `tela quantize` instead of loading them |
| Comfy-Org JSON sidecar blobs (`comfy_attention.config` and friends) | ignored by the loader; they carry node wiring, not weight semantics |

---

## 4. Migration Window

1. **Now (`0.5.x`–`0.9.x`):** legacy keys are authoritative. `tela.*` is additive and informational.
2. **`1.0.0`:** readers prefer `tela.*`, legacy keys are dropped from the writer, and Comfy-Org weight dialects stop being carried — canonical `sfumato-ai` weights, fetched by hardware-aware `tela pull` ([#66](https://github.com/sfumato-ai/tela/issues/66)), become the only supported input.

Until then, keep both layers in any tooling that writes `.safetensors` for `tela`, and treat a missing `tela.*` layer as "legacy file", not as a schema violation.
